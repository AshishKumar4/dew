//! Aeneas-extractable pure safe solver-boundary validator (`CheckedDag`) for extracted DAGs.
//!
//! Treats external e-graph saturation (`egglog`) and external MILP solvers (`HiGHS`) as untrusted
//! oracles: before ANY extracted `ExtractedTermArena` leaves `rime-algebra` (main, stable,
//! variants, per-root variants, MILP exact/checked/chunk, scan token/affine, scan chunk, traced
//! baseline, or session default), `CheckedDag` converts the untrusted string-tag/child-index
//! arena into a closed-opcode flat-CSR representation and independently checks:
//! - CSR structural integrity & strict topological acyclicity (`child < node`, `root < len`),
//! - Closed opcode enum & exact arity + sort discipline (`Term`, `Token`, `Affine`, `Chunk`,
//!   `i64`, `f64`, `String`, `I64Vec`, `TermVec`, `TermBundle`),
//! - Valid input `TermLeaf`, `TermLiteral`, and parameter references strictly against the frozen
//!   input contract captured BEFORE `egglog` runs (zero reliance on `egglog`'s own fact tables),
//! - Exact operand rank, paired batch/contracted axis bounds & dimensions (`TermDot`), reduction
//!   axis bounds & uniqueness (`TermReduce`), shape-op invariants (`broadcast_in_dim`,
//!   `transpose`, `reshape`, `squeeze`), broadcast compatibility (`TermBinary`/`TermCompare`/
//!   `TermSelect`/`TermClamp`), dtype propagation, and frozen output root shape/dtype preservation.
//!
//! Architecture for Lean 4 extraction:
//! - The certifying core (`validate_checked_term_dag`, `validate_checked_token_dag`,
//!   `validate_checked_chunk_dag`, `validate_checked_structural_dag`, and all shape/axis helpers)
//!   uses `#![forbid(unsafe_code)]`, closed `Copy` opcodes, flat CSR slices, plain `while` loops,
//!   zero `HashMap`/`BTreeMap`/`String` parsing, zero closures, zero nested-loop `break`, and
//!   zero floating-point arithmetic so Charon + Aeneas can extract it directly to Lean 4.

use thiserror::Error;

use crate::extract::ExtractedTermArena;
use crate::pricing::{RegionPriceSpec, ShapedParamKind};

/// Closed shape-op classification matching `dew.algebra.terms` (`broadcast_in_dim`, `transpose`,
/// `reshape`, `squeeze`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapedOpKind {
    BroadcastInDim,
    Transpose,
    Reshape,
    Squeeze,
    Other,
}

/// Trusted `dot_general` dimension-number contract for one parameter index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DotContract {
    pub lhs_contracted: Vec<usize>,
    pub rhs_contracted: Vec<usize>,
    pub lhs_batch: Vec<usize>,
    pub rhs_batch: Vec<usize>,
    pub made_dtype_id: Option<u32>,
}

/// Trusted per-parameter contract frozen from `Region.params` before `egglog` runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamContract {
    pub product: Option<DotContract>,
    pub reduce_axes: Vec<usize>,
    pub convert_dtype_id: Option<u32>,
    pub is_bool_unary: bool,
    pub shaped_kind: ShapedOpKind,
    pub shaped_dims: Vec<usize>,
    pub shaped_axes: Vec<usize>,
}

/// Trusted input leaf contract (`TermLeaf(leaf_index)`), frozen before `egglog` runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafContract {
    pub leaf_index: i64,
    pub shape: Vec<usize>,
    pub dtype_id: u32,
}

/// Trusted input literal contract (`TermLiteral(index)`), frozen before `egglog` runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiteralContract {
    pub shape: Vec<usize>,
    pub dtype_id: u32,
}

/// Frozen expected output root contract (shape and/or dtype) captured before `egglog` runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedRoot {
    pub shape: Option<Vec<usize>>,
    pub dtype_id: Option<u32>,
}

/// Closed `Copy` opcode enum covering EVERY extractable constructor across `Term`, `Token`/`Affine`,
/// and `Chunk` languages plus atoms and vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckedOp {
    // Atoms & vectors
    IntLit(i64),
    FloatLit,
    StrLit,
    VecEmpty,
    VecOf,
    // Term language (17 constructors)
    TermLeaf,
    TermLiteral,
    TermBinary,
    TermCompare,
    TermUnary,
    TermSelect,
    TermClamp,
    TermConvert,
    TermShaped,
    TermReduce,
    TermDot,
    TermState,
    TermHeld,
    TermStepped,
    TermMerged,
    TermFinished,
    TermBundle,
    // Token language (15 constructors)
    TokenState,
    TokenSecond,
    TokenPair,
    TokenValue,
    TokenLiteral,
    TokenZero,
    TokenScalar,
    TokenColumn,
    TokenRow,
    TokenTimes,
    TokenPlus,
    TokenRead,
    TokenApplied,
    TokenExp,
    TokenExp2,
    // Affine language (8 constructors)
    AffineDecayed,
    AffineDecayedAcross,
    AffineCorrected,
    AffineErasedBefore,
    AffineCorrectedBefore,
    AffineCoupled,
    AffineReadout,
    AffineApplied,
    // Chunk language (26 constructors)
    ChunkToken,
    ChunkEntering,
    ChunkPrefix,
    ChunkDecay,
    ChunkAcrossPrefix,
    ChunkAcross,
    ChunkLoop,
    ChunkPlain,
    ChunkPair,
    ChunkOutputs,
    ChunkState,
    ChunkGram,
    ChunkRows,
    ChunkTimes,
    ChunkMatmul,
    ChunkPlus,
    ChunkMinus,
    ChunkSpread,
    ChunkWeighed,
    ChunkColumns,
    ChunkApplied,
    ChunkDecayed,
    ChunkWritten,
    ChunkSolve,
    ChunkDoubled,
    ChunkSubstituted,
}

/// Flat-CSR Aeneas-friendly representation of a proposed extracted DAG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedDag {
    pub ops: Vec<CheckedOp>,
    /// Length `ops.len() + 1`; children of node `i` are `&child_indices[child_indptr[i]..child_indptr[i+1]]`.
    pub child_indptr: Vec<usize>,
    pub child_indices: Vec<usize>,
    pub root: usize,
}

/// Independently derived sort, shape, and dtype of one validated DAG node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeType {
    Int(i64),
    Float,
    Str,
    EmptyVec,
    IntVec(Vec<i64>),
    TermVec(Vec<(Option<Vec<usize>>, Option<u32>)>),
    Term {
        shape: Option<Vec<usize>>,
        dtype_id: Option<u32>,
    },
    Bundle(Vec<(Option<Vec<usize>>, Option<u32>)>),
    Token,
    Affine,
    Chunk,
}

/// Concrete validation error naming the exact violated solver-boundary invariant.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ValidationError {
    #[error("extracted DAG has empty node arena")]
    EmptyArena,
    #[error("extracted DAG has malformed CSR child indptr table")]
    MalformedCsr,
    #[error("extracted DAG root {root} out of bounds for {len} nodes")]
    RootOutOfBounds { root: usize, len: usize },
    #[error("extracted node {node} child {child} violates topological acyclicity (must be < {node})")]
    NonTopologicalChild { node: usize, child: usize },
    #[error("extracted node {node} has unsupported op {op:?} with arity {arity}")]
    UnknownOrMalformedOp {
        node: usize,
        op: String,
        arity: usize,
    },
    #[error("extracted node {node} has wrong arity {got} (expected {expected})")]
    ArityMismatch {
        node: usize,
        got: usize,
        expected: usize,
    },
    #[error("extracted node {node} expected sort {expected} for child {child}")]
    SortMismatch {
        node: usize,
        child: usize,
        expected: &'static str,
    },
    #[error("extracted node {node} opcode belongs to disallowed language for this boundary")]
    DisallowedLanguageOp { node: usize },
    #[error("extracted node {node} references unknown TermLeaf({leaf_index})")]
    UnknownLeaf { node: usize, leaf_index: i64 },
    #[error("extracted node {node} references invalid TermLiteral({lit_index}) (count={count})")]
    InvalidLiteral {
        node: usize,
        lit_index: i64,
        count: usize,
    },
    #[error("extracted node {node} references invalid param index {param_index} (count={count})")]
    InvalidParamIndex {
        node: usize,
        param_index: i64,
        count: usize,
    },
    #[error("extracted TermDot node {node} param {param_index} has no dot_general product spec")]
    DotMissingProductSpec { node: usize, param_index: usize },
    #[error("extracted TermDot node {node} mismatched batch/contracted axis counts")]
    DotAxisCountMismatch { node: usize },
    #[error("extracted TermDot node {node} {side} axis {axis} out of bounds for rank {rank}")]
    DotAxisOutOfRange {
        node: usize,
        side: &'static str,
        axis: usize,
        rank: usize,
    },
    #[error("extracted TermDot node {node} duplicates {side} axis {axis}")]
    DotDuplicateAxis {
        node: usize,
        side: &'static str,
        axis: usize,
    },
    #[error("extracted TermDot node {node} {kind} dim mismatch: lhs={lhs_dim} != rhs={rhs_dim}")]
    DotDimMismatch {
        node: usize,
        kind: &'static str,
        lhs_dim: usize,
        rhs_dim: usize,
    },
    #[error("extracted node {node} operands have incompatible broadcast shapes")]
    IncompatibleBroadcast { node: usize },
    #[error("extracted TermReduce node {node} axis {axis} invalid for rank {rank}")]
    ReduceAxisInvalid {
        node: usize,
        axis: i64,
        rank: usize,
    },
    #[error("extracted TermReduce node {node} duplicates axis {axis}")]
    ReduceDuplicateAxis { node: usize, axis: usize },
    #[error("extracted TermShaped node {node} violated {kind} shape contract")]
    InvalidShapedOp { node: usize, kind: &'static str },
    #[error("extracted root bundle arity {got} != expected {expected}")]
    RootCountMismatch { got: usize, expected: usize },
    #[error("extracted root {index} shape mismatch")]
    RootShapeMismatch { index: usize },
    #[error("extracted root {index} dtype mismatch")]
    RootDtypeMismatch { index: usize },
    #[error("extracted node {node} integer element-count overflow")]
    ShapeProductOverflow { node: usize },
}

fn validate_csr_and_topology(dag: &CheckedDag) -> Result<(), ValidationError> {
    let n = dag.ops.len();
    if n == 0 {
        return Err(ValidationError::EmptyArena);
    }
    if dag.root >= n {
        return Err(ValidationError::RootOutOfBounds {
            root: dag.root,
            len: n,
        });
    }
    if dag.child_indptr.len() != n + 1 {
        return Err(ValidationError::MalformedCsr);
    }
    if dag.child_indptr[0] != 0 || dag.child_indptr[n] != dag.child_indices.len() {
        return Err(ValidationError::MalformedCsr);
    }
    let mut idx = 0usize;
    while idx < n {
        let start = dag.child_indptr[idx];
        let end = dag.child_indptr[idx + 1];
        if start > end || end > dag.child_indices.len() {
            return Err(ValidationError::MalformedCsr);
        }
        let mut k = start;
        while k < end {
            let ch = dag.child_indices[k];
            if ch >= idx {
                return Err(ValidationError::NonTopologicalChild {
                    node: idx,
                    child: ch,
                });
            }
            k += 1;
        }
        idx += 1;
    }
    Ok(())
}

fn expect_arity(node: usize, children: &[usize], expected: usize) -> Result<(), ValidationError> {
    if children.len() != expected {
        return Err(ValidationError::ArityMismatch {
            node,
            got: children.len(),
            expected,
        });
    }
    Ok(())
}

fn expect_int(types: &[NodeType], node: usize, child: usize) -> Result<i64, ValidationError> {
    match &types[child] {
        NodeType::Int(v) => Ok(*v),
        _ => Err(ValidationError::SortMismatch {
            node,
            child,
            expected: "i64",
        }),
    }
}

fn expect_float(types: &[NodeType], node: usize, child: usize) -> Result<(), ValidationError> {
    match &types[child] {
        NodeType::Float | NodeType::Int(_) => Ok(()),
        _ => Err(ValidationError::SortMismatch {
            node,
            child,
            expected: "f64",
        }),
    }
}

fn expect_str(types: &[NodeType], node: usize, child: usize) -> Result<(), ValidationError> {
    match &types[child] {
        NodeType::Str => Ok(()),
        _ => Err(ValidationError::SortMismatch {
            node,
            child,
            expected: "String",
        }),
    }
}

fn expect_term(
    types: &[NodeType],
    node: usize,
    child: usize,
) -> Result<(&Option<Vec<usize>>, Option<u32>), ValidationError> {
    match &types[child] {
        NodeType::Term { shape, dtype_id } => Ok((shape, *dtype_id)),
        _ => Err(ValidationError::SortMismatch {
            node,
            child,
            expected: "Term",
        }),
    }
}

fn expect_token(types: &[NodeType], node: usize, child: usize) -> Result<(), ValidationError> {
    match &types[child] {
        NodeType::Token => Ok(()),
        _ => Err(ValidationError::SortMismatch {
            node,
            child,
            expected: "Token",
        }),
    }
}

fn expect_chunk(types: &[NodeType], node: usize, child: usize) -> Result<(), ValidationError> {
    match &types[child] {
        NodeType::Chunk => Ok(()),
        _ => Err(ValidationError::SortMismatch {
            node,
            child,
            expected: "Chunk",
        }),
    }
}

fn expect_param_idx(
    types: &[NodeType],
    node: usize,
    child: usize,
    param_count: usize,
) -> Result<usize, ValidationError> {
    let raw = expect_int(types, node, child)?;
    if raw < 0 {
        return Err(ValidationError::InvalidParamIndex {
            node,
            param_index: raw,
            count: param_count,
        });
    }
    let idx = raw as usize;
    if idx >= param_count {
        return Err(ValidationError::InvalidParamIndex {
            node,
            param_index: raw,
            count: param_count,
        });
    }
    Ok(idx)
}

fn lookup_leaf(leaves: &[LeafContract], leaf_index: i64) -> Option<usize> {
    let mut i = 0usize;
    while i < leaves.len() {
        if leaves[i].leaf_index == leaf_index {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn broadcast_two_shapes(lhs: &[usize], rhs: &[usize]) -> Option<Vec<usize>> {
    let max_rank = if lhs.len() >= rhs.len() {
        lhs.len()
    } else {
        rhs.len()
    };
    let lhs_off = max_rank - lhs.len();
    let rhs_off = max_rank - rhs.len();
    let mut out = Vec::with_capacity(max_rank);
    let mut i = 0usize;
    while i < max_rank {
        let ld = if i >= lhs_off { lhs[i - lhs_off] } else { 1 };
        let rd = if i >= rhs_off { rhs[i - rhs_off] } else { 1 };
        if ld == rd {
            out.push(ld);
        } else if ld == 1 {
            out.push(rd);
        } else if rd == 1 {
            out.push(ld);
        } else {
            return None;
        }
        i += 1;
    }
    Some(out)
}

fn broadcast_opt_two(
    node: usize,
    lhs: &Option<Vec<usize>>,
    rhs: &Option<Vec<usize>>,
) -> Result<Option<Vec<usize>>, ValidationError> {
    match (lhs, rhs) {
        (Some(ls), Some(rs)) => match broadcast_two_shapes(ls, rs) {
            Some(out) => Ok(Some(out)),
            None => Err(ValidationError::IncompatibleBroadcast { node }),
        },
        _ => Ok(None),
    }
}

fn checked_shape_product(node: usize, shape: &[usize]) -> Result<u128, ValidationError> {
    let mut prod: u128 = 1;
    let mut i = 0usize;
    while i < shape.len() {
        match prod.checked_mul(shape[i] as u128) {
            Some(next) => prod = next,
            None => return Err(ValidationError::ShapeProductOverflow { node }),
        }
        i += 1;
    }
    Ok(prod)
}

fn validate_permutation(perm: &[usize], rank: usize) -> bool {
    if perm.len() != rank {
        return false;
    }
    let mut seen = vec![false; rank];
    let mut i = 0usize;
    while i < rank {
        let ax = perm[i];
        if ax >= rank || seen[ax] {
            return false;
        }
        seen[ax] = true;
        i += 1;
    }
    true
}

fn check_dot_side_axes(
    node: usize,
    side: &'static str,
    rank: usize,
    batch: &[usize],
    contracted: &[usize],
) -> Result<Vec<bool>, ValidationError> {
    let mut used = vec![false; rank];
    let mut i = 0usize;
    while i < batch.len() {
        let ax = batch[i];
        if ax >= rank {
            return Err(ValidationError::DotAxisOutOfRange {
                node,
                side,
                axis: ax,
                rank,
            });
        }
        if used[ax] {
            return Err(ValidationError::DotDuplicateAxis {
                node,
                side,
                axis: ax,
            });
        }
        used[ax] = true;
        i += 1;
    }
    let mut j = 0usize;
    while j < contracted.len() {
        let ax = contracted[j];
        if ax >= rank {
            return Err(ValidationError::DotAxisOutOfRange {
                node,
                side,
                axis: ax,
                rank,
            });
        }
        if used[ax] {
            return Err(ValidationError::DotDuplicateAxis {
                node,
                side,
                axis: ax,
            });
        }
        used[ax] = true;
        j += 1;
    }
    Ok(used)
}

fn validate_dot_shapes(
    node: usize,
    dot: &DotContract,
    lhs_shape: &Option<Vec<usize>>,
    rhs_shape: &Option<Vec<usize>>,
) -> Result<Option<Vec<usize>>, ValidationError> {
    if dot.lhs_batch.len() != dot.rhs_batch.len()
        || dot.lhs_contracted.len() != dot.rhs_contracted.len()
    {
        return Err(ValidationError::DotAxisCountMismatch { node });
    }
    let lhs_used = match lhs_shape {
        Some(ls) => Some(check_dot_side_axes(
            node,
            "lhs",
            ls.len(),
            &dot.lhs_batch,
            &dot.lhs_contracted,
        )?),
        None => None,
    };
    let rhs_used = match rhs_shape {
        Some(rs) => Some(check_dot_side_axes(
            node,
            "rhs",
            rs.len(),
            &dot.rhs_batch,
            &dot.rhs_contracted,
        )?),
        None => None,
    };
    match (lhs_shape, rhs_shape, lhs_used, rhs_used) {
        (Some(ls), Some(rs), Some(lu), Some(ru)) => {
            let mut bi = 0usize;
            while bi < dot.lhs_batch.len() {
                let ld = ls[dot.lhs_batch[bi]];
                let rd = rs[dot.rhs_batch[bi]];
                if ld != rd {
                    return Err(ValidationError::DotDimMismatch {
                        node,
                        kind: "batch",
                        lhs_dim: ld,
                        rhs_dim: rd,
                    });
                }
                bi += 1;
            }
            let mut ci = 0usize;
            while ci < dot.lhs_contracted.len() {
                let ld = ls[dot.lhs_contracted[ci]];
                let rd = rs[dot.rhs_contracted[ci]];
                if ld != rd {
                    return Err(ValidationError::DotDimMismatch {
                        node,
                        kind: "contracted",
                        lhs_dim: ld,
                        rhs_dim: rd,
                    });
                }
                ci += 1;
            }
            let mut out = Vec::new();
            let mut k = 0usize;
            while k < dot.lhs_batch.len() {
                out.push(ls[dot.lhs_batch[k]]);
                k += 1;
            }
            let mut la = 0usize;
            while la < ls.len() {
                if !lu[la] {
                    out.push(ls[la]);
                }
                la += 1;
            }
            let mut ra = 0usize;
            while ra < rs.len() {
                if !ru[ra] {
                    out.push(rs[ra]);
                }
                ra += 1;
            }
            Ok(Some(out))
        }
        _ => Ok(None),
    }
}

fn validate_reduce_shape(
    node: usize,
    xs: &[usize],
    axes: &[i64],
) -> Result<Vec<usize>, ValidationError> {
    let rank = xs.len();
    let mut reduced = vec![false; rank];
    let mut i = 0usize;
    while i < axes.len() {
        let raw = axes[i];
        if raw < 0 || (raw as usize) >= rank {
            return Err(ValidationError::ReduceAxisInvalid {
                node,
                axis: raw,
                rank,
            });
        }
        let ax = raw as usize;
        if reduced[ax] {
            return Err(ValidationError::ReduceDuplicateAxis { node, axis: ax });
        }
        reduced[ax] = true;
        i += 1;
    }
    let mut out = Vec::with_capacity(rank - axes.len());
    let mut a = 0usize;
    while a < rank {
        if !reduced[a] {
            out.push(xs[a]);
        }
        a += 1;
    }
    Ok(out)
}

fn validate_shaped_op(
    node: usize,
    param: &ParamContract,
    xs: &[usize],
) -> Result<Option<Vec<usize>>, ValidationError> {
    match param.shaped_kind {
        ShapedOpKind::BroadcastInDim => {
            let target = &param.shaped_dims;
            let dims = &param.shaped_axes;
            if dims.len() != xs.len() {
                return Err(ValidationError::InvalidShapedOp {
                    node,
                    kind: "broadcast_in_dim",
                });
            }
            let mut used = vec![false; target.len()];
            let mut i = 0usize;
            while i < dims.len() {
                let dst = dims[i];
                if dst >= target.len() || used[dst] {
                    return Err(ValidationError::InvalidShapedOp {
                        node,
                        kind: "broadcast_in_dim",
                    });
                }
                used[dst] = true;
                if xs[i] != 1 && xs[i] != target[dst] {
                    return Err(ValidationError::InvalidShapedOp {
                        node,
                        kind: "broadcast_in_dim",
                    });
                }
                i += 1;
            }
            Ok(Some(target.clone()))
        }
        ShapedOpKind::Transpose => {
            let perm = &param.shaped_axes;
            if !validate_permutation(perm, xs.len()) {
                return Err(ValidationError::InvalidShapedOp {
                    node,
                    kind: "transpose",
                });
            }
            let mut out = Vec::with_capacity(xs.len());
            let mut i = 0usize;
            while i < perm.len() {
                out.push(xs[perm[i]]);
                i += 1;
            }
            Ok(Some(out))
        }
        ShapedOpKind::Reshape => {
            if !param.shaped_axes.is_empty() && !validate_permutation(&param.shaped_axes, xs.len())
            {
                return Err(ValidationError::InvalidShapedOp {
                    node,
                    kind: "reshape",
                });
            }
            let in_prod = checked_shape_product(node, xs)?;
            let out_prod = checked_shape_product(node, &param.shaped_dims)?;
            if in_prod != out_prod {
                return Err(ValidationError::InvalidShapedOp {
                    node,
                    kind: "reshape",
                });
            }
            Ok(Some(param.shaped_dims.clone()))
        }
        ShapedOpKind::Squeeze => {
            let dims = &param.shaped_axes;
            let mut dropped = vec![false; xs.len()];
            let mut i = 0usize;
            while i < dims.len() {
                let ax = dims[i];
                if ax >= xs.len() || dropped[ax] || xs[ax] != 1 {
                    return Err(ValidationError::InvalidShapedOp {
                        node,
                        kind: "squeeze",
                    });
                }
                dropped[ax] = true;
                i += 1;
            }
            let mut out = Vec::with_capacity(xs.len() - dims.len());
            let mut a = 0usize;
            while a < xs.len() {
                if !dropped[a] {
                    out.push(xs[a]);
                }
                a += 1;
            }
            Ok(Some(out))
        }
        ShapedOpKind::Other => Ok(None),
    }
}

fn validate_vec_of(
    types: &[NodeType],
    node: usize,
    children: &[usize],
) -> Result<NodeType, ValidationError> {
    if children.is_empty() {
        return Ok(NodeType::EmptyVec);
    }
    let first = children[0];
    match &types[first] {
        NodeType::Int(_) => {
            let mut vals = Vec::with_capacity(children.len());
            let mut i = 0usize;
            while i < children.len() {
                let v = expect_int(types, node, children[i])?;
                vals.push(v);
                i += 1;
            }
            Ok(NodeType::IntVec(vals))
        }
        NodeType::Term { .. } => {
            let mut elems = Vec::with_capacity(children.len());
            let mut i = 0usize;
            while i < children.len() {
                let (sh, dt) = expect_term(types, node, children[i])?;
                elems.push((sh.clone(), dt));
                i += 1;
            }
            Ok(NodeType::TermVec(elems))
        }
        _ => Err(ValidationError::SortMismatch {
            node,
            child: first,
            expected: "i64 or Term",
        }),
    }
}

fn check_expected_roots(
    root_node: usize,
    root_type: &NodeType,
    expected_roots: &[ExpectedRoot],
) -> Result<(), ValidationError> {
    match root_type {
        NodeType::Bundle(got_roots) => {
            if got_roots.len() != expected_roots.len() {
                return Err(ValidationError::RootCountMismatch {
                    got: got_roots.len(),
                    expected: expected_roots.len(),
                });
            }
            let mut ri = 0usize;
            while ri < expected_roots.len() {
                let (got_sh, got_dt) = &got_roots[ri];
                let exp = &expected_roots[ri];
                if let (Some(g), Some(e)) = (got_sh, &exp.shape)
                    && g != e
                {
                    return Err(ValidationError::RootShapeMismatch { index: ri });
                }
                if let (Some(g), Some(e)) = (*got_dt, exp.dtype_id)
                    && g != e
                {
                    return Err(ValidationError::RootDtypeMismatch { index: ri });
                }
                ri += 1;
            }
            Ok(())
        }
        NodeType::Term { shape, dtype_id } => {
            if expected_roots.len() != 1 {
                return Err(ValidationError::RootCountMismatch {
                    got: 1,
                    expected: expected_roots.len(),
                });
            }
            let exp = &expected_roots[0];
            if let (Some(g), Some(e)) = (shape, &exp.shape)
                && g != e
            {
                return Err(ValidationError::RootShapeMismatch { index: 0 });
            }
            if let (Some(g), Some(e)) = (*dtype_id, exp.dtype_id)
                && g != e
            {
                return Err(ValidationError::RootDtypeMismatch { index: 0 });
            }
            Ok(())
        }
        _ => Err(ValidationError::SortMismatch {
            node: root_node,
            child: root_node,
            expected: "TermBundle or Term",
        }),
    }
}

/// Pure Aeneas-extractable certifying validator for one extracted `Term` `CheckedDag` against the
/// frozen input contract (`leaves`, `params`, `literals`, `bool_dtype_id`, `expected_roots`).
pub fn validate_checked_term_dag(
    dag: &CheckedDag,
    leaves: &[LeafContract],
    params: &[ParamContract],
    literals: &[LiteralContract],
    bool_dtype_id: u32,
    expected_roots: Option<&[ExpectedRoot]>,
) -> Result<Vec<NodeType>, ValidationError> {
    validate_csr_and_topology(dag)?;
    let n = dag.ops.len();
    let mut types: Vec<NodeType> = Vec::with_capacity(n);
    let mut idx = 0usize;
    while idx < n {
        let start = dag.child_indptr[idx];
        let end = dag.child_indptr[idx + 1];
        let ch = &dag.child_indices[start..end];
        let nt = match dag.ops[idx] {
            CheckedOp::IntLit(v) => {
                expect_arity(idx, ch, 0)?;
                NodeType::Int(v)
            }
            CheckedOp::FloatLit => {
                expect_arity(idx, ch, 0)?;
                NodeType::Float
            }
            CheckedOp::StrLit => {
                expect_arity(idx, ch, 0)?;
                NodeType::Str
            }
            CheckedOp::VecEmpty => {
                expect_arity(idx, ch, 0)?;
                NodeType::EmptyVec
            }
            CheckedOp::VecOf => validate_vec_of(&types, idx, ch)?,
            CheckedOp::TermLeaf => {
                expect_arity(idx, ch, 1)?;
                let leaf_index = expect_int(&types, idx, ch[0])?;
                match lookup_leaf(leaves, leaf_index) {
                    Some(li) => NodeType::Term {
                        shape: Some(leaves[li].shape.clone()),
                        dtype_id: Some(leaves[li].dtype_id),
                    },
                    None => {
                        return Err(ValidationError::UnknownLeaf {
                            node: idx,
                            leaf_index,
                        });
                    }
                }
            }
            CheckedOp::TermLiteral => {
                expect_arity(idx, ch, 1)?;
                let raw = expect_int(&types, idx, ch[0])?;
                if raw < 0 {
                    return Err(ValidationError::InvalidLiteral {
                        node: idx,
                        lit_index: raw,
                        count: literals.len(),
                    });
                }
                if !literals.is_empty() {
                    let li = raw as usize;
                    if li >= literals.len() {
                        return Err(ValidationError::InvalidLiteral {
                            node: idx,
                            lit_index: raw,
                            count: literals.len(),
                        });
                    }
                    NodeType::Term {
                        shape: Some(literals[li].shape.clone()),
                        dtype_id: Some(literals[li].dtype_id),
                    }
                } else {
                    NodeType::Term {
                        shape: None,
                        dtype_id: None,
                    }
                }
            }
            CheckedOp::TermBinary => {
                expect_arity(idx, ch, 4)?;
                expect_str(&types, idx, ch[1])?;
                let _ = expect_param_idx(&types, idx, ch[3], params.len())?;
                let (ls, ldt) = expect_term(&types, idx, ch[0])?;
                let (rs, rdt) = expect_term(&types, idx, ch[2])?;
                let shape = broadcast_opt_two(idx, ls, rs)?;
                let dtype_id = if ldt == rdt { ldt } else { None };
                NodeType::Term { shape, dtype_id }
            }
            CheckedOp::TermCompare => {
                expect_arity(idx, ch, 4)?;
                expect_str(&types, idx, ch[1])?;
                let _ = expect_param_idx(&types, idx, ch[3], params.len())?;
                let (ls, _) = expect_term(&types, idx, ch[0])?;
                let (rs, _) = expect_term(&types, idx, ch[2])?;
                let shape = broadcast_opt_two(idx, ls, rs)?;
                NodeType::Term {
                    shape,
                    dtype_id: Some(bool_dtype_id),
                }
            }
            CheckedOp::TermUnary => {
                expect_arity(idx, ch, 3)?;
                expect_str(&types, idx, ch[1])?;
                let p_idx = expect_param_idx(&types, idx, ch[2], params.len())?;
                let (xs, dt) = expect_term(&types, idx, ch[0])?;
                let p = &params[p_idx];
                let dtype_id = if p.is_bool_unary {
                    Some(bool_dtype_id)
                } else if p.convert_dtype_id.is_some() {
                    p.convert_dtype_id
                } else {
                    dt
                };
                NodeType::Term {
                    shape: xs.clone(),
                    dtype_id,
                }
            }
            CheckedOp::TermSelect => {
                expect_arity(idx, ch, 3)?;
                let (cs, _) = expect_term(&types, idx, ch[0])?;
                let (xs, xdt) = expect_term(&types, idx, ch[1])?;
                let (ys, ydt) = expect_term(&types, idx, ch[2])?;
                let xy = broadcast_opt_two(idx, xs, ys)?;
                let shape = broadcast_opt_two(idx, cs, &xy)?;
                let dtype_id = if xdt == ydt { xdt } else { None };
                NodeType::Term { shape, dtype_id }
            }
            CheckedOp::TermClamp => {
                expect_arity(idx, ch, 3)?;
                let (los, _) = expect_term(&types, idx, ch[0])?;
                let (xs, xdt) = expect_term(&types, idx, ch[1])?;
                let (his, _) = expect_term(&types, idx, ch[2])?;
                let lox = broadcast_opt_two(idx, los, xs)?;
                let shape = broadcast_opt_two(idx, &lox, his)?;
                NodeType::Term {
                    shape,
                    dtype_id: xdt,
                }
            }
            CheckedOp::TermConvert => {
                expect_arity(idx, ch, 2)?;
                let p_idx = expect_param_idx(&types, idx, ch[1], params.len())?;
                let (xs, xdt) = expect_term(&types, idx, ch[0])?;
                let dtype_id = match params[p_idx].convert_dtype_id {
                    Some(new_dt) => Some(new_dt),
                    None => xdt,
                };
                NodeType::Term {
                    shape: xs.clone(),
                    dtype_id,
                }
            }
            CheckedOp::TermShaped => {
                expect_arity(idx, ch, 3)?;
                expect_str(&types, idx, ch[1])?;
                let p_idx = expect_param_idx(&types, idx, ch[2], params.len())?;
                let (xs_opt, dt) = expect_term(&types, idx, ch[0])?;
                let shape = match xs_opt {
                    Some(xs) => validate_shaped_op(idx, &params[p_idx], xs)?,
                    None => None,
                };
                NodeType::Term {
                    shape,
                    dtype_id: dt,
                }
            }
            CheckedOp::TermReduce => {
                expect_arity(idx, ch, 4)?;
                expect_str(&types, idx, ch[1])?;
                let _ = expect_param_idx(&types, idx, ch[3], params.len())?;
                let (xs_opt, dt) = expect_term(&types, idx, ch[0])?;
                let shape = match &types[ch[2]] {
                    NodeType::EmptyVec => xs_opt.clone(),
                    NodeType::IntVec(axes) => match xs_opt {
                        Some(xs) => Some(validate_reduce_shape(idx, xs, axes)?),
                        None => None,
                    },
                    _ => {
                        return Err(ValidationError::SortMismatch {
                            node: idx,
                            child: ch[2],
                            expected: "I64Vec",
                        });
                    }
                };
                NodeType::Term {
                    shape,
                    dtype_id: dt,
                }
            }
            CheckedOp::TermDot => {
                expect_arity(idx, ch, 3)?;
                let p_idx = expect_param_idx(&types, idx, ch[2], params.len())?;
                let (ls, _) = expect_term(&types, idx, ch[0])?;
                let (rs, _) = expect_term(&types, idx, ch[1])?;
                match &params[p_idx].product {
                    Some(dot) => {
                        let shape = validate_dot_shapes(idx, dot, ls, rs)?;
                        NodeType::Term {
                            shape,
                            dtype_id: dot.made_dtype_id,
                        }
                    }
                    None => {
                        return Err(ValidationError::DotMissingProductSpec {
                            node: idx,
                            param_index: p_idx,
                        });
                    }
                }
            }
            CheckedOp::TermState => {
                expect_arity(idx, ch, 2)?;
                let _ = expect_int(&types, idx, ch[0])?;
                let _ = expect_int(&types, idx, ch[1])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                }
            }
            CheckedOp::TermHeld => {
                expect_arity(idx, ch, 2)?;
                let _ = expect_int(&types, idx, ch[1])?;
                let (xs, dt) = expect_term(&types, idx, ch[0])?;
                NodeType::Term {
                    shape: xs.clone(),
                    dtype_id: dt,
                }
            }
            CheckedOp::TermStepped | CheckedOp::TermMerged | CheckedOp::TermFinished => {
                expect_arity(idx, ch, 1)?;
                let (xs, dt) = expect_term(&types, idx, ch[0])?;
                NodeType::Term {
                    shape: xs.clone(),
                    dtype_id: dt,
                }
            }
            CheckedOp::TermBundle => {
                expect_arity(idx, ch, 1)?;
                match &types[ch[0]] {
                    NodeType::EmptyVec => NodeType::Bundle(Vec::new()),
                    NodeType::TermVec(elems) => NodeType::Bundle(elems.clone()),
                    _ => {
                        return Err(ValidationError::SortMismatch {
                            node: idx,
                            child: ch[0],
                            expected: "TermVec",
                        });
                    }
                }
            }
            _ => return Err(ValidationError::DisallowedLanguageOp { node: idx }),
        };
        types.push(nt);
        idx += 1;
    }

    if let Some(exp) = expected_roots {
        check_expected_roots(dag.root, &types[dag.root], exp)?;
    }
    Ok(types)
}

fn validate_token_affine_op(
    types: &[NodeType],
    idx: usize,
    op: CheckedOp,
    ch: &[usize],
) -> Result<NodeType, ValidationError> {
    match op {
        CheckedOp::IntLit(v) => {
            expect_arity(idx, ch, 0)?;
            Ok(NodeType::Int(v))
        }
        CheckedOp::FloatLit => {
            expect_arity(idx, ch, 0)?;
            Ok(NodeType::Float)
        }
        CheckedOp::TokenState | CheckedOp::TokenSecond | CheckedOp::TokenZero => {
            expect_arity(idx, ch, 0)?;
            Ok(NodeType::Token)
        }
        CheckedOp::TokenValue => {
            expect_arity(idx, ch, 1)?;
            let _ = expect_int(types, idx, ch[0])?;
            Ok(NodeType::Token)
        }
        CheckedOp::TokenLiteral => {
            expect_arity(idx, ch, 1)?;
            expect_float(types, idx, ch[0])?;
            Ok(NodeType::Token)
        }
        CheckedOp::TokenScalar
        | CheckedOp::TokenColumn
        | CheckedOp::TokenRow
        | CheckedOp::TokenExp
        | CheckedOp::TokenExp2 => {
            expect_arity(idx, ch, 1)?;
            expect_token(types, idx, ch[0])?;
            Ok(NodeType::Token)
        }
        CheckedOp::TokenPair
        | CheckedOp::TokenTimes
        | CheckedOp::TokenPlus
        | CheckedOp::TokenRead
        | CheckedOp::TokenApplied => {
            expect_arity(idx, ch, 2)?;
            expect_token(types, idx, ch[0])?;
            expect_token(types, idx, ch[1])?;
            Ok(NodeType::Token)
        }
        CheckedOp::AffineDecayed => {
            expect_arity(idx, ch, 5)?;
            let _ = expect_int(types, idx, ch[0])?;
            let _ = expect_int(types, idx, ch[1])?;
            expect_token(types, idx, ch[2])?;
            expect_token(types, idx, ch[3])?;
            expect_token(types, idx, ch[4])?;
            Ok(NodeType::Affine)
        }
        CheckedOp::AffineDecayedAcross
        | CheckedOp::AffineCorrected
        | CheckedOp::AffineCorrectedBefore => {
            expect_arity(idx, ch, 6)?;
            let _ = expect_int(types, idx, ch[0])?;
            let _ = expect_int(types, idx, ch[1])?;
            expect_token(types, idx, ch[2])?;
            expect_token(types, idx, ch[3])?;
            expect_token(types, idx, ch[4])?;
            expect_token(types, idx, ch[5])?;
            Ok(NodeType::Affine)
        }
        CheckedOp::AffineErasedBefore => {
            expect_arity(idx, ch, 7)?;
            let _ = expect_int(types, idx, ch[0])?;
            let _ = expect_int(types, idx, ch[1])?;
            expect_token(types, idx, ch[2])?;
            expect_token(types, idx, ch[3])?;
            expect_token(types, idx, ch[4])?;
            expect_token(types, idx, ch[5])?;
            expect_token(types, idx, ch[6])?;
            Ok(NodeType::Affine)
        }
        CheckedOp::AffineCoupled => {
            expect_arity(idx, ch, 7)?;
            let _ = expect_int(types, idx, ch[0])?;
            expect_token(types, idx, ch[1])?;
            expect_token(types, idx, ch[2])?;
            expect_token(types, idx, ch[3])?;
            expect_token(types, idx, ch[4])?;
            expect_token(types, idx, ch[5])?;
            expect_token(types, idx, ch[6])?;
            Ok(NodeType::Affine)
        }
        CheckedOp::AffineReadout | CheckedOp::AffineApplied => {
            expect_arity(idx, ch, 2)?;
            expect_token(types, idx, ch[0])?;
            expect_token(types, idx, ch[1])?;
            Ok(NodeType::Affine)
        }
        _ => Err(ValidationError::DisallowedLanguageOp { node: idx }),
    }
}

/// Pure Aeneas-extractable certifying validator for `Token`/`Affine` extracted DAGs.
pub fn validate_checked_token_dag(dag: &CheckedDag) -> Result<Vec<NodeType>, ValidationError> {
    validate_csr_and_topology(dag)?;
    let n = dag.ops.len();
    let mut types = Vec::with_capacity(n);
    let mut idx = 0usize;
    while idx < n {
        let ch = &dag.child_indices[dag.child_indptr[idx]..dag.child_indptr[idx + 1]];
        let nt = validate_token_affine_op(&types, idx, dag.ops[idx], ch)?;
        types.push(nt);
        idx += 1;
    }
    match types[dag.root] {
        NodeType::Affine | NodeType::Token => Ok(types),
        _ => Err(ValidationError::SortMismatch {
            node: dag.root,
            child: dag.root,
            expected: "Affine or Token",
        }),
    }
}

fn validate_chunk_op(
    types: &[NodeType],
    idx: usize,
    op: CheckedOp,
    ch: &[usize],
) -> Result<NodeType, ValidationError> {
    match op {
        CheckedOp::IntLit(v) => {
            expect_arity(idx, ch, 0)?;
            Ok(NodeType::Int(v))
        }
        CheckedOp::StrLit => {
            expect_arity(idx, ch, 0)?;
            Ok(NodeType::Str)
        }
        CheckedOp::ChunkEntering | CheckedOp::ChunkPrefix | CheckedOp::ChunkAcrossPrefix => {
            expect_arity(idx, ch, 0)?;
            Ok(NodeType::Chunk)
        }
        CheckedOp::ChunkToken => {
            expect_arity(idx, ch, 1)?;
            expect_str(types, idx, ch[0])?;
            Ok(NodeType::Chunk)
        }
        CheckedOp::ChunkDecay | CheckedOp::ChunkAcross => {
            expect_arity(idx, ch, 2)?;
            expect_str(types, idx, ch[0])?;
            expect_chunk(types, idx, ch[1])?;
            Ok(NodeType::Chunk)
        }
        CheckedOp::ChunkLoop
        | CheckedOp::ChunkPlain
        | CheckedOp::ChunkOutputs
        | CheckedOp::ChunkState
        | CheckedOp::ChunkDoubled => {
            expect_arity(idx, ch, 1)?;
            expect_chunk(types, idx, ch[0])?;
            Ok(NodeType::Chunk)
        }
        CheckedOp::ChunkPair
        | CheckedOp::ChunkRows
        | CheckedOp::ChunkTimes
        | CheckedOp::ChunkMatmul
        | CheckedOp::ChunkPlus
        | CheckedOp::ChunkMinus
        | CheckedOp::ChunkColumns
        | CheckedOp::ChunkApplied
        | CheckedOp::ChunkDecayed
        | CheckedOp::ChunkSolve
        | CheckedOp::ChunkSubstituted => {
            expect_arity(idx, ch, 2)?;
            expect_chunk(types, idx, ch[0])?;
            expect_chunk(types, idx, ch[1])?;
            Ok(NodeType::Chunk)
        }
        CheckedOp::ChunkWeighed | CheckedOp::ChunkWritten => {
            expect_arity(idx, ch, 3)?;
            expect_chunk(types, idx, ch[0])?;
            expect_chunk(types, idx, ch[1])?;
            expect_chunk(types, idx, ch[2])?;
            Ok(NodeType::Chunk)
        }
        CheckedOp::ChunkGram => {
            expect_arity(idx, ch, 4)?;
            expect_chunk(types, idx, ch[0])?;
            expect_chunk(types, idx, ch[1])?;
            let _ = expect_int(types, idx, ch[2])?;
            expect_chunk(types, idx, ch[3])?;
            Ok(NodeType::Chunk)
        }
        CheckedOp::ChunkSpread => {
            expect_arity(idx, ch, 4)?;
            expect_chunk(types, idx, ch[0])?;
            expect_chunk(types, idx, ch[1])?;
            expect_chunk(types, idx, ch[2])?;
            expect_chunk(types, idx, ch[3])?;
            Ok(NodeType::Chunk)
        }
        _ => Err(ValidationError::DisallowedLanguageOp { node: idx }),
    }
}

/// Pure Aeneas-extractable certifying validator for `Chunk` extracted DAGs.
pub fn validate_checked_chunk_dag(dag: &CheckedDag) -> Result<Vec<NodeType>, ValidationError> {
    validate_csr_and_topology(dag)?;
    let n = dag.ops.len();
    let mut types = Vec::with_capacity(n);
    let mut idx = 0usize;
    while idx < n {
        let ch = &dag.child_indices[dag.child_indptr[idx]..dag.child_indptr[idx + 1]];
        let nt = validate_chunk_op(&types, idx, dag.ops[idx], ch)?;
        types.push(nt);
        idx += 1;
    }
    match types[dag.root] {
        NodeType::Chunk => Ok(types),
        _ => Err(ValidationError::SortMismatch {
            node: dag.root,
            child: dag.root,
            expected: "Chunk",
        }),
    }
}

/// Pure Aeneas-extractable structural + sort validator for unpriced `EGraphSession::extract_default`
/// across all closed Rime algebra languages (`Term`, `Token`/`Affine`, `Chunk`).
pub fn validate_checked_structural_dag(dag: &CheckedDag) -> Result<Vec<NodeType>, ValidationError> {
    validate_csr_and_topology(dag)?;
    let n = dag.ops.len();
    let mut types = Vec::with_capacity(n);
    let mut idx = 0usize;
    while idx < n {
        let ch = &dag.child_indices[dag.child_indptr[idx]..dag.child_indptr[idx + 1]];
        let op = dag.ops[idx];
        let nt = match op {
            CheckedOp::IntLit(v) => {
                expect_arity(idx, ch, 0)?;
                NodeType::Int(v)
            }
            CheckedOp::FloatLit => {
                expect_arity(idx, ch, 0)?;
                NodeType::Float
            }
            CheckedOp::StrLit => {
                expect_arity(idx, ch, 0)?;
                NodeType::Str
            }
            CheckedOp::VecEmpty => {
                expect_arity(idx, ch, 0)?;
                NodeType::EmptyVec
            }
            CheckedOp::VecOf => validate_vec_of(&types, idx, ch)?,
            CheckedOp::TermLeaf | CheckedOp::TermLiteral => {
                expect_arity(idx, ch, 1)?;
                let _ = expect_int(&types, idx, ch[0])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                }
            }
            CheckedOp::TermBinary | CheckedOp::TermCompare => {
                expect_arity(idx, ch, 4)?;
                let _ = expect_term(&types, idx, ch[0])?;
                expect_str(&types, idx, ch[1])?;
                let _ = expect_term(&types, idx, ch[2])?;
                let _ = expect_int(&types, idx, ch[3])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                }
            }
            CheckedOp::TermUnary | CheckedOp::TermShaped => {
                expect_arity(idx, ch, 3)?;
                let _ = expect_term(&types, idx, ch[0])?;
                expect_str(&types, idx, ch[1])?;
                let _ = expect_int(&types, idx, ch[2])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                }
            }
            CheckedOp::TermSelect | CheckedOp::TermClamp => {
                expect_arity(idx, ch, 3)?;
                let _ = expect_term(&types, idx, ch[0])?;
                let _ = expect_term(&types, idx, ch[1])?;
                let _ = expect_term(&types, idx, ch[2])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                }
            }
            CheckedOp::TermConvert | CheckedOp::TermHeld => {
                expect_arity(idx, ch, 2)?;
                let _ = expect_term(&types, idx, ch[0])?;
                let _ = expect_int(&types, idx, ch[1])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                }
            }
            CheckedOp::TermReduce => {
                expect_arity(idx, ch, 4)?;
                let _ = expect_term(&types, idx, ch[0])?;
                expect_str(&types, idx, ch[1])?;
                match &types[ch[2]] {
                    NodeType::EmptyVec | NodeType::IntVec(_) => {}
                    _ => {
                        return Err(ValidationError::SortMismatch {
                            node: idx,
                            child: ch[2],
                            expected: "I64Vec",
                        });
                    }
                }
                let _ = expect_int(&types, idx, ch[3])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                }
            }
            CheckedOp::TermDot => {
                expect_arity(idx, ch, 3)?;
                let _ = expect_term(&types, idx, ch[0])?;
                let _ = expect_term(&types, idx, ch[1])?;
                let _ = expect_int(&types, idx, ch[2])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                }
            }
            CheckedOp::TermState => {
                expect_arity(idx, ch, 2)?;
                let _ = expect_int(&types, idx, ch[0])?;
                let _ = expect_int(&types, idx, ch[1])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                }
            }
            CheckedOp::TermStepped | CheckedOp::TermMerged | CheckedOp::TermFinished => {
                expect_arity(idx, ch, 1)?;
                let _ = expect_term(&types, idx, ch[0])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                }
            }
            CheckedOp::TermBundle => {
                expect_arity(idx, ch, 1)?;
                match &types[ch[0]] {
                    NodeType::EmptyVec => NodeType::Bundle(Vec::new()),
                    NodeType::TermVec(elems) => NodeType::Bundle(elems.clone()),
                    _ => {
                        return Err(ValidationError::SortMismatch {
                            node: idx,
                            child: ch[0],
                            expected: "TermVec",
                        });
                    }
                }
            }
            CheckedOp::TokenState
            | CheckedOp::TokenSecond
            | CheckedOp::TokenPair
            | CheckedOp::TokenValue
            | CheckedOp::TokenLiteral
            | CheckedOp::TokenZero
            | CheckedOp::TokenScalar
            | CheckedOp::TokenColumn
            | CheckedOp::TokenRow
            | CheckedOp::TokenTimes
            | CheckedOp::TokenPlus
            | CheckedOp::TokenRead
            | CheckedOp::TokenApplied
            | CheckedOp::TokenExp
            | CheckedOp::TokenExp2
            | CheckedOp::AffineDecayed
            | CheckedOp::AffineDecayedAcross
            | CheckedOp::AffineCorrected
            | CheckedOp::AffineErasedBefore
            | CheckedOp::AffineCorrectedBefore
            | CheckedOp::AffineCoupled
            | CheckedOp::AffineReadout
            | CheckedOp::AffineApplied => validate_token_affine_op(&types, idx, op, ch)?,
            CheckedOp::ChunkToken
            | CheckedOp::ChunkEntering
            | CheckedOp::ChunkPrefix
            | CheckedOp::ChunkDecay
            | CheckedOp::ChunkAcrossPrefix
            | CheckedOp::ChunkAcross
            | CheckedOp::ChunkLoop
            | CheckedOp::ChunkPlain
            | CheckedOp::ChunkPair
            | CheckedOp::ChunkOutputs
            | CheckedOp::ChunkState
            | CheckedOp::ChunkGram
            | CheckedOp::ChunkRows
            | CheckedOp::ChunkTimes
            | CheckedOp::ChunkMatmul
            | CheckedOp::ChunkPlus
            | CheckedOp::ChunkMinus
            | CheckedOp::ChunkSpread
            | CheckedOp::ChunkWeighed
            | CheckedOp::ChunkColumns
            | CheckedOp::ChunkApplied
            | CheckedOp::ChunkDecayed
            | CheckedOp::ChunkWritten
            | CheckedOp::ChunkSolve
            | CheckedOp::ChunkDoubled
            | CheckedOp::ChunkSubstituted => validate_chunk_op(&types, idx, op, ch)?,
        };
        types.push(nt);
        idx += 1;
    }
    Ok(types)
}

fn parse_checked_op(idx: usize, op: &str, arity: usize) -> Result<CheckedOp, ValidationError> {
    let known = match op {
        "vec-empty" => Some(CheckedOp::VecEmpty),
        "vec-of" => Some(CheckedOp::VecOf),
        "TermLeaf" => Some(CheckedOp::TermLeaf),
        "TermLiteral" => Some(CheckedOp::TermLiteral),
        "TermBinary" => Some(CheckedOp::TermBinary),
        "TermCompare" => Some(CheckedOp::TermCompare),
        "TermUnary" => Some(CheckedOp::TermUnary),
        "TermSelect" => Some(CheckedOp::TermSelect),
        "TermClamp" => Some(CheckedOp::TermClamp),
        "TermConvert" => Some(CheckedOp::TermConvert),
        "TermShaped" => Some(CheckedOp::TermShaped),
        "TermReduce" => Some(CheckedOp::TermReduce),
        "TermDot" => Some(CheckedOp::TermDot),
        "TermState" => Some(CheckedOp::TermState),
        "TermHeld" => Some(CheckedOp::TermHeld),
        "TermStepped" => Some(CheckedOp::TermStepped),
        "TermMerged" => Some(CheckedOp::TermMerged),
        "TermFinished" => Some(CheckedOp::TermFinished),
        "TermBundle" => Some(CheckedOp::TermBundle),
        "TokenState" => Some(CheckedOp::TokenState),
        "TokenSecond" => Some(CheckedOp::TokenSecond),
        "TokenPair" => Some(CheckedOp::TokenPair),
        "TokenValue" => Some(CheckedOp::TokenValue),
        "TokenLiteral" => Some(CheckedOp::TokenLiteral),
        "TokenZero" => Some(CheckedOp::TokenZero),
        "TokenScalar" => Some(CheckedOp::TokenScalar),
        "TokenColumn" => Some(CheckedOp::TokenColumn),
        "TokenRow" => Some(CheckedOp::TokenRow),
        "TokenTimes" => Some(CheckedOp::TokenTimes),
        "TokenPlus" => Some(CheckedOp::TokenPlus),
        "TokenRead" => Some(CheckedOp::TokenRead),
        "TokenApplied" => Some(CheckedOp::TokenApplied),
        "TokenExp" => Some(CheckedOp::TokenExp),
        "TokenExp2" => Some(CheckedOp::TokenExp2),
        "AffineDecayed" => Some(CheckedOp::AffineDecayed),
        "AffineDecayedAcross" => Some(CheckedOp::AffineDecayedAcross),
        "AffineCorrected" => Some(CheckedOp::AffineCorrected),
        "AffineErasedBefore" => Some(CheckedOp::AffineErasedBefore),
        "AffineCorrectedBefore" => Some(CheckedOp::AffineCorrectedBefore),
        "AffineCoupled" => Some(CheckedOp::AffineCoupled),
        "AffineReadout" => Some(CheckedOp::AffineReadout),
        "AffineApplied" => Some(CheckedOp::AffineApplied),
        "ChunkToken" => Some(CheckedOp::ChunkToken),
        "ChunkEntering" => Some(CheckedOp::ChunkEntering),
        "ChunkPrefix" => Some(CheckedOp::ChunkPrefix),
        "ChunkDecay" => Some(CheckedOp::ChunkDecay),
        "ChunkAcrossPrefix" => Some(CheckedOp::ChunkAcrossPrefix),
        "ChunkAcross" => Some(CheckedOp::ChunkAcross),
        "ChunkLoop" => Some(CheckedOp::ChunkLoop),
        "ChunkPlain" => Some(CheckedOp::ChunkPlain),
        "ChunkPair" => Some(CheckedOp::ChunkPair),
        "ChunkOutputs" => Some(CheckedOp::ChunkOutputs),
        "ChunkState" => Some(CheckedOp::ChunkState),
        "ChunkGram" => Some(CheckedOp::ChunkGram),
        "ChunkRows" => Some(CheckedOp::ChunkRows),
        "ChunkTimes" => Some(CheckedOp::ChunkTimes),
        "ChunkMatmul" => Some(CheckedOp::ChunkMatmul),
        "ChunkPlus" => Some(CheckedOp::ChunkPlus),
        "ChunkMinus" => Some(CheckedOp::ChunkMinus),
        "ChunkSpread" => Some(CheckedOp::ChunkSpread),
        "ChunkWeighed" => Some(CheckedOp::ChunkWeighed),
        "ChunkColumns" => Some(CheckedOp::ChunkColumns),
        "ChunkApplied" => Some(CheckedOp::ChunkApplied),
        "ChunkDecayed" => Some(CheckedOp::ChunkDecayed),
        "ChunkWritten" => Some(CheckedOp::ChunkWritten),
        "ChunkSolve" => Some(CheckedOp::ChunkSolve),
        "ChunkDoubled" => Some(CheckedOp::ChunkDoubled),
        "ChunkSubstituted" => Some(CheckedOp::ChunkSubstituted),
        _ => None,
    };
    if let Some(parsed) = known {
        return Ok(parsed);
    }
    if arity == 0 {
        let trimmed = op.trim();
        if let Ok(v) = trimmed.parse::<i64>() {
            return Ok(CheckedOp::IntLit(v));
        }
        if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
            return Ok(CheckedOp::StrLit);
        }
        if trimmed.parse::<f64>().is_ok() {
            return Ok(CheckedOp::FloatLit);
        }
    }
    Err(ValidationError::UnknownOrMalformedOp {
        node: idx,
        op: op.to_owned(),
        arity,
    })
}

/// Converts a raw untrusted `ExtractedTermArena` into a flat-CSR `CheckedDag`.
pub fn arena_to_checked_dag(arena: &ExtractedTermArena) -> Result<CheckedDag, ValidationError> {
    let n = arena.nodes.len();
    let mut ops = Vec::with_capacity(n);
    let mut child_indptr = Vec::with_capacity(n + 1);
    let mut child_indices = Vec::new();
    child_indptr.push(0);
    let mut i = 0usize;
    while i < n {
        let node = &arena.nodes[i];
        ops.push(parse_checked_op(i, &node.op, node.children.len())?);
        let mut k = 0usize;
        while k < node.children.len() {
            child_indices.push(node.children[k] as usize);
            k += 1;
        }
        child_indptr.push(child_indices.len());
        i += 1;
    }
    Ok(CheckedDag {
        ops,
        child_indptr,
        child_indices,
        root: arena.root as usize,
    })
}

fn intern_dtype(table: &mut Vec<String>, dt: &str) -> u32 {
    let mut i = 0usize;
    while i < table.len() {
        if table[i] == dt {
            return i as u32;
        }
        i += 1;
    }
    let id = table.len() as u32;
    table.push(dt.to_owned());
    id
}

/// Validates an extracted `Term` `ExtractedTermArena` against the frozen input `RegionPriceSpec`
/// (and optional per-root expected `(shape, dtype)` overrides for single-root variant extraction).
pub fn validate_extracted_term_arena(
    arena: &ExtractedTermArena,
    spec: &RegionPriceSpec,
    expected_root_override: Option<&[(Option<Vec<usize>>, Option<String>)]>,
) -> Result<CheckedDag, ValidationError> {
    let dag = arena_to_checked_dag(arena)?;
    let mut dtypes: Vec<String> = Vec::new();
    let bool_dtype_id = intern_dtype(&mut dtypes, "bool");

    let mut leaves: Vec<LeafContract> = Vec::with_capacity(spec.leaves.len());
    for (&leaf_index, info) in &spec.leaves {
        let dtype_id = intern_dtype(&mut dtypes, &info.dtype);
        leaves.push(LeafContract {
            leaf_index,
            shape: info.shape.clone(),
            dtype_id,
        });
    }

    let mut params: Vec<ParamContract> = Vec::with_capacity(spec.params.len());
    for p in &spec.params {
        let product = p.product.as_ref().map(|prod| DotContract {
            lhs_contracted: prod.lhs_contracted.clone(),
            rhs_contracted: prod.rhs_contracted.clone(),
            lhs_batch: prod.lhs_batch.clone(),
            rhs_batch: prod.rhs_batch.clone(),
            made_dtype_id: Some(intern_dtype(&mut dtypes, &prod.made_dtype)),
        });
        let convert_dtype_id = p
            .convert_new_dtype
            .as_deref()
            .map(|dt| intern_dtype(&mut dtypes, dt));
        let shaped_kind = match p.shaped_kind {
            ShapedParamKind::BroadcastInDim => ShapedOpKind::BroadcastInDim,
            ShapedParamKind::Transpose => ShapedOpKind::Transpose,
            ShapedParamKind::Reshape => ShapedOpKind::Reshape,
            ShapedParamKind::Squeeze => ShapedOpKind::Squeeze,
            ShapedParamKind::Other => ShapedOpKind::Other,
        };
        params.push(ParamContract {
            product,
            reduce_axes: p.reduce_axes.clone(),
            convert_dtype_id,
            is_bool_unary: p.prim_name == "is_finite",
            shaped_kind,
            shaped_dims: p.shaped_dims.clone(),
            shaped_axes: p.shaped_axes.clone(),
        });
    }

    let mut literals: Vec<LiteralContract> = Vec::with_capacity(spec.literals.len());
    for (sh, dt) in &spec.literals {
        let dtype_id = intern_dtype(&mut dtypes, dt);
        literals.push(LiteralContract {
            shape: sh.clone(),
            dtype_id,
        });
    }

    let expected_slice_raw = expected_root_override.or(spec.expected_roots.as_deref());
    let expected_vec: Option<Vec<ExpectedRoot>> = expected_slice_raw.map(|slice| {
        slice
            .iter()
            .map(|(sh, dt)| ExpectedRoot {
                shape: sh.clone(),
                dtype_id: dt.as_deref().map(|s| intern_dtype(&mut dtypes, s)),
            })
            .collect()
    });

    let _ = validate_checked_term_dag(
        &dag,
        &leaves,
        &params,
        &literals,
        bool_dtype_id,
        expected_vec.as_deref(),
    )?;
    Ok(dag)
}

/// Validates an extracted `Token`/`Affine` `ExtractedTermArena` before returning it to Python.
pub fn validate_extracted_token_arena(
    arena: &ExtractedTermArena,
) -> Result<CheckedDag, ValidationError> {
    let dag = arena_to_checked_dag(arena)?;
    let _ = validate_checked_token_dag(&dag)?;
    Ok(dag)
}

/// Validates an extracted `Chunk` `ExtractedTermArena` before returning it to Python.
pub fn validate_extracted_chunk_arena(
    arena: &ExtractedTermArena,
) -> Result<CheckedDag, ValidationError> {
    let dag = arena_to_checked_dag(arena)?;
    let _ = validate_checked_chunk_dag(&dag)?;
    Ok(dag)
}

/// Validates an unpriced `EGraphSession::extract_default` arena across all closed languages.
pub fn validate_extracted_structural_arena(
    arena: &ExtractedTermArena,
) -> Result<CheckedDag, ValidationError> {
    let dag = arena_to_checked_dag(arena)?;
    let _ = validate_checked_structural_dag(&dag)?;
    Ok(dag)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_csr(entries: Vec<(CheckedOp, Vec<usize>)>, root: usize) -> CheckedDag {
        let mut ops = Vec::with_capacity(entries.len());
        let mut child_indptr = Vec::with_capacity(entries.len() + 1);
        let mut child_indices = Vec::new();
        child_indptr.push(0);
        for (op, ch) in entries {
            ops.push(op);
            child_indices.extend(ch);
            child_indptr.push(child_indices.len());
        }
        CheckedDag {
            ops,
            child_indptr,
            child_indices,
            root,
        }
    }

    #[test]
    fn rejects_rank2_dot_with_axis2_contraction_witness() {
        // Witness of a malformed TermDot contracting lhs axis 2 on a rank-2 operand:
        // TermDot(TermLeaf(6), TermLeaf(6), 0) where TermLeaf(6) is rank-2 [16, 8]
        // and param 0 contracts lhs axis 2 against rhs axis 0!
        let leaves = vec![LeafContract {
            leaf_index: 6,
            shape: vec![16, 8],
            dtype_id: 1,
        }];
        let params = vec![ParamContract {
            product: Some(DotContract {
                lhs_contracted: vec![2],
                rhs_contracted: vec![0],
                lhs_batch: vec![],
                rhs_batch: vec![],
                made_dtype_id: Some(1),
            }),
            reduce_axes: vec![],
            convert_dtype_id: None,
            is_bool_unary: false,
            shaped_kind: ShapedOpKind::Other,
            shaped_dims: vec![],
            shaped_axes: vec![],
        }];
        let dag = build_csr(
            vec![
                (CheckedOp::IntLit(6), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermDot, vec![1, 1, 2]),
                (CheckedOp::VecOf, vec![3]),
                (CheckedOp::TermBundle, vec![4]),
            ],
            5,
        );
        assert_eq!(
            validate_checked_term_dag(&dag, &leaves, &params, &[], 0, None),
            Err(ValidationError::DotAxisOutOfRange {
                node: 3,
                side: "lhs",
                axis: 2,
                rank: 2,
            })
        );
    }

    #[test]
    fn accepts_valid_rank3_by_rank2_dot_and_checks_expected_root_shape_and_dtype() {
        let leaves = vec![
            LeafContract {
                leaf_index: 1,
                shape: vec![8, 6, 16],
                dtype_id: 1,
            },
            LeafContract {
                leaf_index: 6,
                shape: vec![16, 8],
                dtype_id: 1,
            },
        ];
        let params = vec![ParamContract {
            product: Some(DotContract {
                lhs_contracted: vec![2],
                rhs_contracted: vec![0],
                lhs_batch: vec![],
                rhs_batch: vec![],
                made_dtype_id: Some(1),
            }),
            reduce_axes: vec![],
            convert_dtype_id: None,
            is_bool_unary: false,
            shaped_kind: ShapedOpKind::Other,
            shaped_dims: vec![],
            shaped_axes: vec![],
        }];
        let dag = build_csr(
            vec![
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::IntLit(6), vec![]),
                (CheckedOp::TermLeaf, vec![2]),
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermDot, vec![1, 3, 4]),
                (CheckedOp::VecOf, vec![5]),
                (CheckedOp::TermBundle, vec![6]),
            ],
            7,
        );
        let expected_ok = [ExpectedRoot {
            shape: Some(vec![8, 6, 8]),
            dtype_id: Some(1),
        }];
        let types =
            validate_checked_term_dag(&dag, &leaves, &params, &[], 0, Some(&expected_ok)).unwrap();
        assert_eq!(
            types[5],
            NodeType::Term {
                shape: Some(vec![8, 6, 8]),
                dtype_id: Some(1),
            }
        );
        let wrong_shape = [ExpectedRoot {
            shape: Some(vec![8, 6, 16]),
            dtype_id: Some(1),
        }];
        assert_eq!(
            validate_checked_term_dag(&dag, &leaves, &params, &[], 0, Some(&wrong_shape)),
            Err(ValidationError::RootShapeMismatch { index: 0 })
        );
        let wrong_dtype = [ExpectedRoot {
            shape: Some(vec![8, 6, 8]),
            dtype_id: Some(2),
        }];
        assert_eq!(
            validate_checked_term_dag(&dag, &leaves, &params, &[], 0, Some(&wrong_dtype)),
            Err(ValidationError::RootDtypeMismatch { index: 0 })
        );
    }

    #[test]
    fn validates_token_chunk_and_rejects_malformed_csr_cycles_and_cross_language() {
        let token_dag = build_csr(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TokenState, vec![]),
                (CheckedOp::TokenValue, vec![0]),
                (CheckedOp::TokenZero, vec![]),
                (CheckedOp::AffineDecayed, vec![0, 1, 2, 3, 4]),
            ],
            5,
        );
        assert!(validate_checked_token_dag(&token_dag).is_ok());
        assert_eq!(
            validate_checked_chunk_dag(&token_dag),
            Err(ValidationError::DisallowedLanguageOp { node: 2 })
        );

        let chunk_dag = build_csr(
            vec![
                (CheckedOp::StrLit, vec![]),
                (CheckedOp::ChunkToken, vec![0]),
                (CheckedOp::ChunkPlain, vec![1]),
            ],
            2,
        );
        assert!(validate_checked_chunk_dag(&chunk_dag).is_ok());

        let cyclic = build_csr(vec![(CheckedOp::TermStepped, vec![0])], 0);
        assert_eq!(
            validate_checked_structural_dag(&cyclic),
            Err(ValidationError::NonTopologicalChild { node: 0, child: 0 })
        );
    }
}
