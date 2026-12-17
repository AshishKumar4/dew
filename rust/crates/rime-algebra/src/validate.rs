//! Pure safe sequential Rust solver-boundary validator (`CheckedDag`) for extracted DAGs.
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
//! - Exact operand rank, paired batch/contracted axis bounds & dimensions and operand dtypes
//!   (`TermDot`), reduction axis bounds & uniqueness (`TermReduce`), shape-op invariants
//!   (`broadcast_in_dim`, `transpose`, `reshape`, `squeeze`), JAX broadcast compatibility
//!   (`TermBinary`/`TermCompare`), exact JAX `select_n`/`clamp` shape rules (`TermSelect`/
//!   `TermClamp`), dtype propagation, and frozen output root shape/dtype preservation.
//!
//! Structured with `#![forbid(unsafe_code)]`, closed `Copy` opcodes, flat CSR slices, plain
//! `while` loops, and zero floating-point arithmetic as the reference semantics for Lean 4
//! verification.

use thiserror::Error;

use crate::extract::ExtractedTermArena;
use crate::pricing::{RegionPriceSpec, ShapedParamKind, parse_string_op};

/// Closed dtype family classification matching JAX's `lax` typing rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DtypeKind {
    Bool,
    Int,
    Float,
    Complex,
    Other,
}

/// Classifies an interned JAX/Dew dtype string into its `DtypeKind`.
pub fn classify_dtype_kind(dt: &str) -> DtypeKind {
    if dt == "bool" {
        DtypeKind::Bool
    } else if dt.starts_with("int") || dt.starts_with("uint") {
        DtypeKind::Int
    } else if dt == "float0" {
        DtypeKind::Other
    } else if dt.starts_with("float")
        || dt == "bfloat16"
        || dt.starts_with("e4m3")
        || dt.starts_with("e5m2")
        || dt.starts_with("e2m1")
        || dt.starts_with("e8m0")
    {
        DtypeKind::Float
    } else if dt.starts_with("complex") {
        DtypeKind::Complex
    } else {
        DtypeKind::Other
    }
}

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

impl ShapedOpKind {
    pub fn from_bytes(sym: &[u8]) -> Option<Self> {
        match sym {
            b"broadcast_in_dim" => Some(Self::BroadcastInDim),
            b"transpose" => Some(Self::Transpose),
            b"reshape" => Some(Self::Reshape),
            b"squeeze" => Some(Self::Squeeze),
            _ => None,
        }
    }
}

/// Closed binary operation symbols admitted by `dew.algebra.terms.OPERATIONS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    Atan2,
    Rem,
    Nextafter,
    Pow,
    And,
    Or,
    Xor,
}

impl BinaryOp {
    /// Parses a canonical binary symbol or contracted FMA alias (`rules.BOUND_AS`).
    pub fn from_bound_bytes(sym: &[u8]) -> Option<Self> {
        match sym {
            b"add" | b"fadd" => Some(Self::Add),
            b"sub" | b"fsub" => Some(Self::Sub),
            b"mul" | b"fmul" => Some(Self::Mul),
            b"div" => Some(Self::Div),
            b"max" => Some(Self::Max),
            b"min" => Some(Self::Min),
            b"atan2" => Some(Self::Atan2),
            b"rem" => Some(Self::Rem),
            b"nextafter" => Some(Self::Nextafter),
            b"pow" => Some(Self::Pow),
            b"and" => Some(Self::And),
            b"or" => Some(Self::Or),
            b"xor" => Some(Self::Xor),
            _ => None,
        }
    }

    fn from_canonical_str(sym: &str) -> Option<Self> {
        match sym {
            "add" => Some(Self::Add),
            "sub" => Some(Self::Sub),
            "mul" => Some(Self::Mul),
            "div" => Some(Self::Div),
            "max" => Some(Self::Max),
            "min" => Some(Self::Min),
            "atan2" => Some(Self::Atan2),
            "rem" => Some(Self::Rem),
            "nextafter" => Some(Self::Nextafter),
            "pow" => Some(Self::Pow),
            "and" => Some(Self::And),
            "or" => Some(Self::Or),
            "xor" => Some(Self::Xor),
            _ => None,
        }
    }
}

/// Closed comparison operation symbols admitted by `dew.algebra.terms.OPERATIONS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOp {
    Lt,
    Le,
    Eq,
    Ne,
    Ge,
    Gt,
}

impl CompareOp {
    pub fn from_bytes(sym: &[u8]) -> Option<Self> {
        match sym {
            b"lt" => Some(Self::Lt),
            b"le" => Some(Self::Le),
            b"eq" => Some(Self::Eq),
            b"ne" => Some(Self::Ne),
            b"ge" => Some(Self::Ge),
            b"gt" => Some(Self::Gt),
            _ => None,
        }
    }
}

/// Closed unary operation symbols admitted by `dew.algebra.terms.OPERATIONS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Sign,
    IntegerPow,
    Square,
    ErfInv,
    IsFinite,
    OptimizationBarrier,
    BitcastConvertType,
    Neg,
    Abs,
    Exp,
    Exp2,
    Log,
    Log2,
    Log1p,
    Expm1,
    Sqrt,
    Rsqrt,
    Tanh,
    Logistic,
    Sin,
    Cos,
    Erf,
    Floor,
    Ceil,
    Round,
    Not,
}

impl UnaryOp {
    pub fn from_bytes(sym: &[u8]) -> Option<Self> {
        match sym {
            b"sign" => Some(Self::Sign),
            b"integer_pow" => Some(Self::IntegerPow),
            b"square" => Some(Self::Square),
            b"erf_inv" => Some(Self::ErfInv),
            b"is_finite" => Some(Self::IsFinite),
            b"optimization_barrier" => Some(Self::OptimizationBarrier),
            b"bitcast_convert_type" => Some(Self::BitcastConvertType),
            b"neg" => Some(Self::Neg),
            b"abs" => Some(Self::Abs),
            b"exp" => Some(Self::Exp),
            b"exp2" => Some(Self::Exp2),
            b"log" => Some(Self::Log),
            b"log2" => Some(Self::Log2),
            b"log1p" => Some(Self::Log1p),
            b"expm1" => Some(Self::Expm1),
            b"sqrt" => Some(Self::Sqrt),
            b"rsqrt" => Some(Self::Rsqrt),
            b"tanh" => Some(Self::Tanh),
            b"logistic" => Some(Self::Logistic),
            b"sin" => Some(Self::Sin),
            b"cos" => Some(Self::Cos),
            b"erf" => Some(Self::Erf),
            b"floor" => Some(Self::Floor),
            b"ceil" => Some(Self::Ceil),
            b"round" => Some(Self::Round),
            b"not" => Some(Self::Not),
            _ => None,
        }
    }
}

/// Closed reduction monoids admitted by `dew.algebra.terms.OPERATIONS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceMonoid {
    Sum,
    Max,
    Min,
}

impl ReduceMonoid {
    pub fn from_bytes(sym: &[u8]) -> Option<Self> {
        match sym {
            b"sum" => Some(Self::Sum),
            b"max" => Some(Self::Max),
            b"min" => Some(Self::Min),
            _ => None,
        }
    }
}

/// Closed operation identity frozen for one `Region.params` slot before `egglog` runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamOp {
    Binary(BinaryOp),
    Compare(CompareOp),
    Unary(UnaryOp),
    Shaped(ShapedOpKind),
    Reduce(ReduceMonoid),
    Convert,
    Dot,
    Other,
}

impl ParamOp {
    /// Resolves `(kind, symbol_or_monoid)` frozen from `dew.algebra.terms.OPERATIONS` by identity.
    pub fn from_kind_and_symbol(kind: &str, sym: &str) -> Self {
        match kind {
            "binary" => BinaryOp::from_canonical_str(sym)
                .map(Self::Binary)
                .unwrap_or(Self::Other),
            "comparison" => CompareOp::from_bytes(sym.as_bytes())
                .map(Self::Compare)
                .unwrap_or(Self::Other),
            "unary" => UnaryOp::from_bytes(sym.as_bytes())
                .map(Self::Unary)
                .unwrap_or(Self::Other),
            "shape" => ShapedOpKind::from_bytes(sym.as_bytes())
                .map(Self::Shaped)
                .unwrap_or(Self::Other),
            "reduction" => ReduceMonoid::from_bytes(sym.as_bytes())
                .map(Self::Reduce)
                .unwrap_or(Self::Other),
            "cast" if sym == "convert_element_type" => Self::Convert,
            "product" if sym == "dot_general" => Self::Dot,
            _ => Self::Other,
        }
    }

    /// Closed JAX primitive-name fallback for synthetic test payloads without `prim_kind`.
    pub fn from_prim_name(name: &str) -> Self {
        if name == "add_any" {
            return Self::Binary(BinaryOp::Add);
        }
        if let Some(op) = BinaryOp::from_canonical_str(name) {
            return Self::Binary(op);
        }
        if let Some(op) = CompareOp::from_bytes(name.as_bytes()) {
            return Self::Compare(op);
        }
        if let Some(op) = UnaryOp::from_bytes(name.as_bytes()) {
            return Self::Unary(op);
        }
        if let Some(kind) = ShapedOpKind::from_bytes(name.as_bytes()) {
            return Self::Shaped(kind);
        }
        match name {
            "reduce_sum" => Self::Reduce(ReduceMonoid::Sum),
            "reduce_max" => Self::Reduce(ReduceMonoid::Max),
            "reduce_min" => Self::Reduce(ReduceMonoid::Min),
            "convert_element_type" => Self::Convert,
            "dot_general" => Self::Dot,
            _ => Self::Other,
        }
    }
}

/// Bitmask flags for `TermBinary(..., "rescale", ..., p)` exponentials permitted in derivation.
pub const RESCALED_EXP: u8 = 0b01;
pub const RESCALED_EXP2: u8 = 0b10;

/// Frozen `(shape, dtype_id)` contract for one derivation `TermState(slot, side)` slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateContract {
    pub shape: Vec<usize>,
    pub dtype_id: u32,
}

/// Derivation- and rescale-scoping policy frozen before `egglog` runs.
#[derive(Debug, Clone, Copy)]
pub struct TermValidationPolicy<'a> {
    /// Frozen state slots (`TermState(slot, side)` is rejected outright when empty).
    pub states: &'a [StateContract],
    /// Optional per-root allowed state-side bitmasks (`0b01` = side 0, `0b11` = sides 0 & 1).
    pub allowed_state_sides: Option<&'a [u8]>,
    /// Bitmask of `RESCALED_EXP` / `RESCALED_EXP2` exponentials permitted on `"rescale"`.
    pub rescaled_mask: u8,
    /// Whether derivation markers (`TermHeld`/`TermStepped`/`TermMerged`/`TermFinished`) may appear.
    pub allow_derivation_markers: bool,
}

impl<'a> TermValidationPolicy<'a> {
    pub const ORDINARY: Self = Self {
        states: &[],
        allowed_state_sides: None,
        rescaled_mask: 0,
        allow_derivation_markers: false,
    };
}

/// Trusted `dot_general` dimension-number and dtype contract for one parameter index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DotContract {
    pub lhs_contracted: Vec<usize>,
    pub rhs_contracted: Vec<usize>,
    pub lhs_batch: Vec<usize>,
    pub rhs_batch: Vec<usize>,
    pub lhs_dtype_id: Option<u32>,
    pub rhs_dtype_id: Option<u32>,
    pub made_dtype_id: Option<u32>,
}

/// Interned dtype IDs needed by pure `CheckedDag` type propagation (`bool`, complex/float `abs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DtypeIds {
    pub bool_id: u32,
    pub complex64_id: u32,
    pub complex128_id: u32,
    pub float32_id: u32,
    pub float64_id: u32,
}

/// Trusted per-parameter contract frozen from `Region.params` before `egglog` runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamContract {
    pub op: ParamOp,
    pub product: Option<DotContract>,
    pub reduce_axes: Vec<usize>,
    pub convert_dtype_id: Option<u32>,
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
    StrLit(u32),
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

/// Flat-CSR representation of a proposed extracted DAG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedDag {
    pub ops: Vec<CheckedOp>,
    /// Length `ops.len() + 1`; children of node `i` are `&child_indices[child_indptr[i]..child_indptr[i+1]]`.
    pub child_indptr: Vec<usize>,
    pub child_indices: Vec<usize>,
    /// Unescaped UTF-8 bytes of all `CheckedOp::StrLit(id)` nodes, indexed by `str_indptr`.
    pub str_bytes: Vec<u8>,
    /// Length `str_count + 1`; string `id` is `&str_bytes[str_indptr[id]..str_indptr[id+1]]`.
    pub str_indptr: Vec<usize>,
    pub root: usize,
}

/// Independently derived sort, shape, dtype, and state-side mask of one validated DAG node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeType {
    Int(i64),
    Float,
    Str(u32),
    EmptyVec,
    IntVec(Vec<i64>),
    TermVec(Vec<(Option<Vec<usize>>, Option<u32>, u8)>),
    Term {
        shape: Option<Vec<usize>>,
        dtype_id: Option<u32>,
        used_sides: u8,
    },
    Bundle(Vec<(Option<Vec<usize>>, Option<u32>, u8)>),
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
    #[error("extracted node {node} operands have mismatched dtypes")]
    OperandDtypeMismatch { node: usize },
    #[error("extracted TermConvert node {node} param {param_index} has no target dtype")]
    ConvertMissingDtype { node: usize, param_index: usize },
    #[error("extracted TermReduce node {node} axes disagree with param {param_index}")]
    ReduceParamAxesMismatch { node: usize, param_index: usize },
    #[error("extracted node {node} constructor/symbol disagrees with frozen param {param_index}")]
    ParamOpMismatch { node: usize, param_index: usize },
    #[error("extracted TermSelect node {node} predicate must have bool or integer dtype")]
    InvalidSelectPredicateDtype { node: usize },
    #[error("extracted TermState node {node} invalid slot {slot} or side {side} (states={state_count})")]
    InvalidState {
        node: usize,
        slot: i64,
        side: i64,
        state_count: usize,
    },
    #[error("extracted node {node} uses derivation marker outside derivation mode")]
    DisallowedDerivationMarker { node: usize },
    #[error("extracted root {root} reads state sides {used_sides:#b} outside allowed {allowed:#b}")]
    DisallowedStateSide {
        root: usize,
        used_sides: u8,
        allowed: u8,
    },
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
    if dag.str_indptr.is_empty()
        || dag.str_indptr[0] != 0
        || dag.str_indptr[dag.str_indptr.len() - 1] != dag.str_bytes.len()
    {
        return Err(ValidationError::MalformedCsr);
    }
    let str_count = dag.str_indptr.len() - 1;
    let mut sidx = 0usize;
    while sidx < str_count {
        if dag.str_indptr[sidx] > dag.str_indptr[sidx + 1] {
            return Err(ValidationError::MalformedCsr);
        }
        sidx += 1;
    }
    let mut idx = 0usize;
    while idx < n {
        if let CheckedOp::StrLit(sid) = dag.ops[idx]
            && (sid as usize) >= str_count
        {
            return Err(ValidationError::MalformedCsr);
        }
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

fn expect_str(types: &[NodeType], node: usize, child: usize) -> Result<u32, ValidationError> {
    match &types[child] {
        NodeType::Str(sid) => Ok(*sid),
        _ => Err(ValidationError::SortMismatch {
            node,
            child,
            expected: "String",
        }),
    }
}

fn expect_str_bytes<'a>(
    dag: &'a CheckedDag,
    types: &[NodeType],
    node: usize,
    child: usize,
) -> Result<&'a [u8], ValidationError> {
    let sid = expect_str(types, node, child)? as usize;
    Ok(&dag.str_bytes[dag.str_indptr[sid]..dag.str_indptr[sid + 1]])
}

fn expect_term(
    types: &[NodeType],
    node: usize,
    child: usize,
) -> Result<(&Option<Vec<usize>>, Option<u32>, u8), ValidationError> {
    match &types[child] {
        NodeType::Term {
            shape,
            dtype_id,
            used_sides,
        } => Ok((shape, *dtype_id, *used_sides)),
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
    let Ok(idx) = usize::try_from(raw) else {
        return Err(ValidationError::InvalidParamIndex {
            node,
            param_index: raw,
            count: param_count,
        });
    };
    if idx >= param_count {
        return Err(ValidationError::InvalidParamIndex {
            node,
            param_index: raw,
            count: param_count,
        });
    }
    Ok(idx)
}

fn check_matching_dtypes(
    node: usize,
    a: Option<u32>,
    b: Option<u32>,
) -> Result<(), ValidationError> {
    if let (Some(x), Some(y)) = (a, b)
        && x != y
    {
        return Err(ValidationError::OperandDtypeMismatch { node });
    }
    Ok(())
}

fn dtype_kind_of(dtype_kinds: &[DtypeKind], id: u32) -> DtypeKind {
    dtype_kinds
        .get(id as usize)
        .copied()
        .unwrap_or(DtypeKind::Other)
}

/// JAX `lax.pow` dtype rule (`_pow_dtype_rule`): inexact (`Float`/`Complex`) base with either
/// identical dtype or any integer (`Int`) exponent, returning the base's dtype.
fn check_pow_dtypes(
    node: usize,
    dtype_kinds: &[DtypeKind],
    lhs: Option<u32>,
    rhs: Option<u32>,
) -> Result<Option<u32>, ValidationError> {
    match (lhs, rhs) {
        (Some(l), Some(r)) => {
            let lk = dtype_kind_of(dtype_kinds, l);
            let rk = dtype_kind_of(dtype_kinds, r);
            if !matches!(lk, DtypeKind::Float | DtypeKind::Complex) {
                return Err(ValidationError::OperandDtypeMismatch { node });
            }
            if l == r || rk == DtypeKind::Int {
                Ok(Some(l))
            } else {
                Err(ValidationError::OperandDtypeMismatch { node })
            }
        }
        (Some(l), None) => {
            let lk = dtype_kind_of(dtype_kinds, l);
            if matches!(lk, DtypeKind::Float | DtypeKind::Complex) {
                Ok(Some(l))
            } else {
                Err(ValidationError::OperandDtypeMismatch { node })
            }
        }
        (None, Some(r)) => {
            let rk = dtype_kind_of(dtype_kinds, r);
            if matches!(rk, DtypeKind::Int | DtypeKind::Float | DtypeKind::Complex) {
                Ok(None)
            } else {
                Err(ValidationError::OperandDtypeMismatch { node })
            }
        }
        (None, None) => Ok(None),
    }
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
    if !lhs.is_empty() && !rhs.is_empty() && lhs.len() != rhs.len() {
        return None;
    }
    let max_rank = if lhs.len() >= rhs.len() {
        lhs.len()
    } else {
        rhs.len()
    };
    let lhs_off = max_rank - lhs.len();
    let rhs_off = max_rank - rhs.len();
    let mut out = vec![0usize; max_rank];
    let mut i = 0usize;
    while i < max_rank {
        let ld = if i >= lhs_off { lhs[i - lhs_off] } else { 1 };
        let rd = if i >= rhs_off { rhs[i - rhs_off] } else { 1 };
        if ld == rd {
            out[i] = ld;
        } else if ld == 1 {
            out[i] = rd;
        } else if rd == 1 {
            out[i] = ld;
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

fn checked_shape_product(node: usize, shape: &[usize]) -> Result<u64, ValidationError> {
    let mut prod: u64 = 1;
    let mut i = 0usize;
    while i < shape.len() {
        let Ok(dim) = u64::try_from(shape[i]) else {
            return Err(ValidationError::ShapeProductOverflow { node });
        };
        match prod.checked_mul(dim) {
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
            let lhs_free = ls.len() - dot.lhs_batch.len() - dot.lhs_contracted.len();
            let rhs_free = rs.len() - dot.rhs_batch.len() - dot.rhs_contracted.len();
            let mut out = vec![0usize; dot.lhs_batch.len() + lhs_free + rhs_free];
            let mut pos = 0usize;
            let mut k = 0usize;
            while k < dot.lhs_batch.len() {
                out[pos] = ls[dot.lhs_batch[k]];
                pos += 1;
                k += 1;
            }
            let mut la = 0usize;
            while la < ls.len() {
                if !lu[la] {
                    out[pos] = ls[la];
                    pos += 1;
                }
                la += 1;
            }
            let mut ra = 0usize;
            while ra < rs.len() {
                if !ru[ra] {
                    out[pos] = rs[ra];
                    pos += 1;
                }
                ra += 1;
            }
            Ok(Some(out))
        }
        _ => Ok(None),
    }
}

fn check_reduce_param_axes(
    node: usize,
    param_index: usize,
    got: &[i64],
    expected: &[usize],
) -> Result<(), ValidationError> {
    if got.len() != expected.len() {
        return Err(ValidationError::ReduceParamAxesMismatch { node, param_index });
    }
    let mut i = 0usize;
    while i < got.len() {
        match usize::try_from(got[i]) {
            Ok(ax) if ax == expected[i] => {}
            _ => return Err(ValidationError::ReduceParamAxesMismatch { node, param_index }),
        }
        i += 1;
    }
    Ok(())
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
        let Ok(ax) = usize::try_from(raw) else {
            return Err(ValidationError::ReduceAxisInvalid {
                node,
                axis: raw,
                rank,
            });
        };
        if ax >= rank {
            return Err(ValidationError::ReduceAxisInvalid {
                node,
                axis: raw,
                rank,
            });
        }
        if reduced[ax] {
            return Err(ValidationError::ReduceDuplicateAxis { node, axis: ax });
        }
        reduced[ax] = true;
        i += 1;
    }
    let mut out = vec![0usize; rank - axes.len()];
    let mut pos = 0usize;
    let mut a = 0usize;
    while a < rank {
        if !reduced[a] {
            out[pos] = xs[a];
            pos += 1;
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
            let mut out = vec![0usize; xs.len()];
            let mut i = 0usize;
            while i < perm.len() {
                out[i] = xs[perm[i]];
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
            let mut out = vec![0usize; xs.len() - dims.len()];
            let mut pos = 0usize;
            let mut a = 0usize;
            while a < xs.len() {
                if !dropped[a] {
                    out[pos] = xs[a];
                    pos += 1;
                }
                a += 1;
            }
            Ok(Some(out))
        }
        ShapedOpKind::Other => Err(ValidationError::InvalidShapedOp {
            node,
            kind: "unknown",
        }),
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
                let (sh, dt, sides) = expect_term(types, node, children[i])?;
                elems.push((sh.clone(), dt, sides));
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
                let (got_sh, got_dt, _) = &got_roots[ri];
                let exp = &expected_roots[ri];
                if let Some(e) = &exp.shape {
                    match got_sh {
                        Some(g) if g == e => {}
                        _ => return Err(ValidationError::RootShapeMismatch { index: ri }),
                    }
                }
                if let Some(e) = exp.dtype_id {
                    match *got_dt {
                        Some(g) if g == e => {}
                        _ => return Err(ValidationError::RootDtypeMismatch { index: ri }),
                    }
                }
                ri += 1;
            }
            Ok(())
        }
        NodeType::Term {
            shape, dtype_id, ..
        } => {
            if expected_roots.len() != 1 {
                return Err(ValidationError::RootCountMismatch {
                    got: 1,
                    expected: expected_roots.len(),
                });
            }
            let exp = &expected_roots[0];
            if let Some(e) = &exp.shape {
                match shape {
                    Some(g) if g == e => {}
                    _ => return Err(ValidationError::RootShapeMismatch { index: 0 }),
                }
            }
            if let Some(e) = exp.dtype_id {
                match *dtype_id {
                    Some(g) if g == e => {}
                    _ => return Err(ValidationError::RootDtypeMismatch { index: 0 }),
                }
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

fn check_allowed_state_sides(
    root_node: usize,
    root_type: &NodeType,
    allowed_sides: &[u8],
) -> Result<(), ValidationError> {
    match root_type {
        NodeType::Bundle(got_roots) => {
            if got_roots.len() != allowed_sides.len() {
                return Err(ValidationError::RootCountMismatch {
                    got: got_roots.len(),
                    expected: allowed_sides.len(),
                });
            }
            let mut ri = 0usize;
            while ri < allowed_sides.len() {
                let used_sides = got_roots[ri].2;
                let allowed = allowed_sides[ri];
                if (used_sides & !allowed) != 0 {
                    return Err(ValidationError::DisallowedStateSide {
                        root: ri,
                        used_sides,
                        allowed,
                    });
                }
                ri += 1;
            }
            Ok(())
        }
        NodeType::Term { used_sides, .. } => {
            if allowed_sides.len() != 1 {
                return Err(ValidationError::RootCountMismatch {
                    got: 1,
                    expected: allowed_sides.len(),
                });
            }
            let allowed = allowed_sides[0];
            if (*used_sides & !allowed) != 0 {
                return Err(ValidationError::DisallowedStateSide {
                    root: 0,
                    used_sides: *used_sides,
                    allowed,
                });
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

/// Pure safe sequential validator for one extracted `Term` `CheckedDag` against the
/// frozen input contract (`leaves`, `params`, `literals`, `dtypes`, `dtype_kinds`,
/// `expected_roots`, and `policy`).
pub fn validate_checked_term_dag(
    dag: &CheckedDag,
    leaves: &[LeafContract],
    params: &[ParamContract],
    literals: Option<&[LiteralContract]>,
    dtypes: DtypeIds,
    dtype_kinds: &[DtypeKind],
    expected_roots: Option<&[ExpectedRoot]>,
    policy: TermValidationPolicy<'_>,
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
            CheckedOp::StrLit(sid) => {
                expect_arity(idx, ch, 0)?;
                NodeType::Str(sid)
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
                        used_sides: 0,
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
                let lit_count = match literals {
                    Some(lits) => lits.len(),
                    None => 0,
                };
                let Ok(li) = usize::try_from(raw) else {
                    return Err(ValidationError::InvalidLiteral {
                        node: idx,
                        lit_index: raw,
                        count: lit_count,
                    });
                };
                match literals {
                    Some(lits) => {
                        if li >= lits.len() {
                            return Err(ValidationError::InvalidLiteral {
                                node: idx,
                                lit_index: raw,
                                count: lits.len(),
                            });
                        }
                        NodeType::Term {
                            shape: Some(lits[li].shape.clone()),
                            dtype_id: Some(lits[li].dtype_id),
                            used_sides: 0,
                        }
                    }
                    None => NodeType::Term {
                        shape: None,
                        dtype_id: None,
                        used_sides: 0,
                    },
                }
            }
            CheckedOp::TermBinary => {
                expect_arity(idx, ch, 4)?;
                let sym = expect_str_bytes(dag, &types, idx, ch[1])?;
                let p_idx = expect_param_idx(&types, idx, ch[3], params.len())?;
                let (ls, ldt, lsides) = expect_term(&types, idx, ch[0])?;
                let (rs, rdt, rsides) = expect_term(&types, idx, ch[2])?;
                let dtype_id = if sym == b"rescale" {
                    let allowed = match params[p_idx].op {
                        ParamOp::Unary(UnaryOp::Exp) => (policy.rescaled_mask & RESCALED_EXP) != 0,
                        ParamOp::Unary(UnaryOp::Exp2) => {
                            (policy.rescaled_mask & RESCALED_EXP2) != 0
                        }
                        _ => false,
                    };
                    if !allowed {
                        return Err(ValidationError::ParamOpMismatch {
                            node: idx,
                            param_index: p_idx,
                        });
                    }
                    check_matching_dtypes(idx, ldt, rdt)?;
                    if params[p_idx].convert_dtype_id.is_some() {
                        params[p_idx].convert_dtype_id
                    } else if ldt.is_some() {
                        ldt
                    } else {
                        rdt
                    }
                } else {
                    let Some(expected_bin) = BinaryOp::from_bound_bytes(sym) else {
                        return Err(ValidationError::ParamOpMismatch {
                            node: idx,
                            param_index: p_idx,
                        });
                    };
                    if params[p_idx].op != ParamOp::Binary(expected_bin) {
                        return Err(ValidationError::ParamOpMismatch {
                            node: idx,
                            param_index: p_idx,
                        });
                    }
                    if expected_bin == BinaryOp::Pow {
                        let pow_dt = check_pow_dtypes(idx, dtype_kinds, ldt, rdt)?;
                        if params[p_idx].convert_dtype_id.is_some() {
                            params[p_idx].convert_dtype_id
                        } else {
                            pow_dt
                        }
                    } else {
                        check_matching_dtypes(idx, ldt, rdt)?;
                        if params[p_idx].convert_dtype_id.is_some() {
                            params[p_idx].convert_dtype_id
                        } else if ldt.is_some() {
                            ldt
                        } else {
                            rdt
                        }
                    }
                };
                let shape = broadcast_opt_two(idx, ls, rs)?;
                NodeType::Term {
                    shape,
                    dtype_id,
                    used_sides: lsides | rsides,
                }
            }
            CheckedOp::TermCompare => {
                expect_arity(idx, ch, 4)?;
                let sym = expect_str_bytes(dag, &types, idx, ch[1])?;
                let p_idx = expect_param_idx(&types, idx, ch[3], params.len())?;
                let Some(expected_cmp) = CompareOp::from_bytes(sym) else {
                    return Err(ValidationError::ParamOpMismatch {
                        node: idx,
                        param_index: p_idx,
                    });
                };
                if params[p_idx].op != ParamOp::Compare(expected_cmp) {
                    return Err(ValidationError::ParamOpMismatch {
                        node: idx,
                        param_index: p_idx,
                    });
                }
                let (ls, ldt, lsides) = expect_term(&types, idx, ch[0])?;
                let (rs, rdt, rsides) = expect_term(&types, idx, ch[2])?;
                check_matching_dtypes(idx, ldt, rdt)?;
                let shape = broadcast_opt_two(idx, ls, rs)?;
                NodeType::Term {
                    shape,
                    dtype_id: Some(dtypes.bool_id),
                    used_sides: lsides | rsides,
                }
            }
            CheckedOp::TermUnary => {
                expect_arity(idx, ch, 3)?;
                let sym = expect_str_bytes(dag, &types, idx, ch[1])?;
                let p_idx = expect_param_idx(&types, idx, ch[2], params.len())?;
                let Some(expected_unary) = UnaryOp::from_bytes(sym) else {
                    return Err(ValidationError::ParamOpMismatch {
                        node: idx,
                        param_index: p_idx,
                    });
                };
                if params[p_idx].op != ParamOp::Unary(expected_unary) {
                    return Err(ValidationError::ParamOpMismatch {
                        node: idx,
                        param_index: p_idx,
                    });
                }
                let (xs, dt, used_sides) = expect_term(&types, idx, ch[0])?;
                let p = &params[p_idx];
                let dtype_id = if expected_unary == UnaryOp::IsFinite {
                    Some(dtypes.bool_id)
                } else if p.convert_dtype_id.is_some() {
                    p.convert_dtype_id
                } else if expected_unary == UnaryOp::Abs {
                    match dt {
                        Some(id) if id == dtypes.complex64_id => Some(dtypes.float32_id),
                        Some(id) if id == dtypes.complex128_id => Some(dtypes.float64_id),
                        other => other,
                    }
                } else {
                    dt
                };
                NodeType::Term {
                    shape: xs.clone(),
                    dtype_id,
                    used_sides,
                }
            }
            CheckedOp::TermSelect => {
                expect_arity(idx, ch, 3)?;
                let (cs, cdt, csides) = expect_term(&types, idx, ch[0])?;
                let (xs, xdt, xsides) = expect_term(&types, idx, ch[1])?;
                let (ys, ydt, ysides) = expect_term(&types, idx, ch[2])?;
                if let Some(cid) = cdt {
                    let ck = dtype_kind_of(dtype_kinds, cid);
                    if !matches!(ck, DtypeKind::Bool | DtypeKind::Int) {
                        return Err(ValidationError::InvalidSelectPredicateDtype { node: idx });
                    }
                }
                check_matching_dtypes(idx, xdt, ydt)?;
                // JAX `select_n` (`_select_shape_rule`): cases must have equal shapes, and `which`
                // must be scalar `()` or equal to the case shape (no numpy broadcasting).
                let case_shape = match (xs, ys) {
                    (Some(x_sh), Some(y_sh)) => {
                        if x_sh != y_sh {
                            return Err(ValidationError::IncompatibleBroadcast { node: idx });
                        }
                        Some(x_sh)
                    }
                    (Some(x_sh), None) => Some(x_sh),
                    (None, Some(y_sh)) => Some(y_sh),
                    (None, None) => None,
                };
                if let (Some(c_sh), Some(t_sh)) = (cs, case_shape)
                    && !c_sh.is_empty()
                    && c_sh != t_sh
                {
                    return Err(ValidationError::IncompatibleBroadcast { node: idx });
                }
                let shape = case_shape.cloned();
                let dtype_id = if xdt.is_some() { xdt } else { ydt };
                NodeType::Term {
                    shape,
                    dtype_id,
                    used_sides: csides | xsides | ysides,
                }
            }
            CheckedOp::TermClamp => {
                expect_arity(idx, ch, 3)?;
                let (los, lodt, losides) = expect_term(&types, idx, ch[0])?;
                let (xs, xdt, xsides) = expect_term(&types, idx, ch[1])?;
                let (his, hidt, hisides) = expect_term(&types, idx, ch[2])?;
                check_matching_dtypes(idx, lodt, xdt)?;
                check_matching_dtypes(idx, xdt, hidt)?;
                check_matching_dtypes(idx, lodt, hidt)?;
                // JAX `clamp` (`_clamp_shape_rule`): `min` and `max` must each be scalar `()` or
                // equal to `operand.shape` (no numpy broadcasting).
                if let Some(x_sh) = xs {
                    if let Some(lo_sh) = los
                        && !lo_sh.is_empty()
                        && lo_sh != x_sh
                    {
                        return Err(ValidationError::IncompatibleBroadcast { node: idx });
                    }
                    if let Some(hi_sh) = his
                        && !hi_sh.is_empty()
                        && hi_sh != x_sh
                    {
                        return Err(ValidationError::IncompatibleBroadcast { node: idx });
                    }
                } else if let (Some(lo_sh), Some(hi_sh)) = (los, his)
                    && !lo_sh.is_empty()
                    && !hi_sh.is_empty()
                    && lo_sh != hi_sh
                {
                    return Err(ValidationError::IncompatibleBroadcast { node: idx });
                }
                let shape = xs.clone();
                let dtype_id = if xdt.is_some() {
                    xdt
                } else if lodt.is_some() {
                    lodt
                } else {
                    hidt
                };
                NodeType::Term {
                    shape,
                    dtype_id,
                    used_sides: losides | xsides | hisides,
                }
            }
            CheckedOp::TermConvert => {
                expect_arity(idx, ch, 2)?;
                let p_idx = expect_param_idx(&types, idx, ch[1], params.len())?;
                if params[p_idx].op != ParamOp::Convert {
                    return Err(ValidationError::ParamOpMismatch {
                        node: idx,
                        param_index: p_idx,
                    });
                }
                let (xs, _, used_sides) = expect_term(&types, idx, ch[0])?;
                let Some(new_dt) = params[p_idx].convert_dtype_id else {
                    return Err(ValidationError::ConvertMissingDtype {
                        node: idx,
                        param_index: p_idx,
                    });
                };
                NodeType::Term {
                    shape: xs.clone(),
                    dtype_id: Some(new_dt),
                    used_sides,
                }
            }
            CheckedOp::TermShaped => {
                expect_arity(idx, ch, 3)?;
                let sym = expect_str_bytes(dag, &types, idx, ch[1])?;
                let p_idx = expect_param_idx(&types, idx, ch[2], params.len())?;
                let Some(expected_shaped) = ShapedOpKind::from_bytes(sym) else {
                    return Err(ValidationError::ParamOpMismatch {
                        node: idx,
                        param_index: p_idx,
                    });
                };
                if params[p_idx].op != ParamOp::Shaped(expected_shaped) {
                    return Err(ValidationError::ParamOpMismatch {
                        node: idx,
                        param_index: p_idx,
                    });
                }
                let (xs_opt, dt, used_sides) = expect_term(&types, idx, ch[0])?;
                if params[p_idx].shaped_kind != expected_shaped {
                    return Err(ValidationError::InvalidShapedOp {
                        node: idx,
                        kind: "unknown",
                    });
                }
                let shape = match xs_opt {
                    Some(xs) => validate_shaped_op(idx, &params[p_idx], xs)?,
                    None => None,
                };
                NodeType::Term {
                    shape,
                    dtype_id: dt,
                    used_sides,
                }
            }
            CheckedOp::TermReduce => {
                expect_arity(idx, ch, 4)?;
                let monoid = expect_str_bytes(dag, &types, idx, ch[1])?;
                let p_idx = expect_param_idx(&types, idx, ch[3], params.len())?;
                let Some(expected_red) = ReduceMonoid::from_bytes(monoid) else {
                    return Err(ValidationError::ParamOpMismatch {
                        node: idx,
                        param_index: p_idx,
                    });
                };
                if params[p_idx].op != ParamOp::Reduce(expected_red) {
                    return Err(ValidationError::ParamOpMismatch {
                        node: idx,
                        param_index: p_idx,
                    });
                }
                let (xs_opt, dt, used_sides) = expect_term(&types, idx, ch[0])?;
                let shape = match &types[ch[2]] {
                    NodeType::EmptyVec => {
                        check_reduce_param_axes(idx, p_idx, &[], &params[p_idx].reduce_axes)?;
                        xs_opt.clone()
                    }
                    NodeType::IntVec(axes) => {
                        check_reduce_param_axes(idx, p_idx, axes, &params[p_idx].reduce_axes)?;
                        match xs_opt {
                            Some(xs) => Some(validate_reduce_shape(idx, xs, axes)?),
                            None => None,
                        }
                    }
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
                    used_sides,
                }
            }
            CheckedOp::TermDot => {
                expect_arity(idx, ch, 3)?;
                let p_idx = expect_param_idx(&types, idx, ch[2], params.len())?;
                if params[p_idx].op != ParamOp::Dot {
                    return Err(ValidationError::ParamOpMismatch {
                        node: idx,
                        param_index: p_idx,
                    });
                }
                let (ls, ldt, lsides) = expect_term(&types, idx, ch[0])?;
                let (rs, rdt, rsides) = expect_term(&types, idx, ch[1])?;
                match &params[p_idx].product {
                    Some(dot) => {
                        check_matching_dtypes(idx, ldt, dot.lhs_dtype_id)?;
                        check_matching_dtypes(idx, rdt, dot.rhs_dtype_id)?;
                        let shape = validate_dot_shapes(idx, dot, ls, rs)?;
                        NodeType::Term {
                            shape,
                            dtype_id: dot.made_dtype_id,
                            used_sides: lsides | rsides,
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
                let slot_raw = expect_int(&types, idx, ch[0])?;
                let side_raw = expect_int(&types, idx, ch[1])?;
                let Ok(slot) = usize::try_from(slot_raw) else {
                    return Err(ValidationError::InvalidState {
                        node: idx,
                        slot: slot_raw,
                        side: side_raw,
                        state_count: policy.states.len(),
                    });
                };
                if slot >= policy.states.len() || (side_raw != 0 && side_raw != 1) {
                    return Err(ValidationError::InvalidState {
                        node: idx,
                        slot: slot_raw,
                        side: side_raw,
                        state_count: policy.states.len(),
                    });
                }
                let st = &policy.states[slot];
                NodeType::Term {
                    shape: Some(st.shape.clone()),
                    dtype_id: Some(st.dtype_id),
                    used_sides: 1u8 << (side_raw as u8),
                }
            }
            CheckedOp::TermHeld => {
                expect_arity(idx, ch, 2)?;
                if !policy.allow_derivation_markers {
                    return Err(ValidationError::DisallowedDerivationMarker { node: idx });
                }
                let side_raw = expect_int(&types, idx, ch[1])?;
                if side_raw != 0 && side_raw != 1 {
                    return Err(ValidationError::InvalidState {
                        node: idx,
                        slot: 0,
                        side: side_raw,
                        state_count: policy.states.len(),
                    });
                }
                let (xs, dt, used_sides) = expect_term(&types, idx, ch[0])?;
                NodeType::Term {
                    shape: xs.clone(),
                    dtype_id: dt,
                    used_sides: used_sides | (1u8 << (side_raw as u8)),
                }
            }
            CheckedOp::TermStepped | CheckedOp::TermMerged | CheckedOp::TermFinished => {
                expect_arity(idx, ch, 1)?;
                if !policy.allow_derivation_markers {
                    return Err(ValidationError::DisallowedDerivationMarker { node: idx });
                }
                let (xs, dt, used_sides) = expect_term(&types, idx, ch[0])?;
                NodeType::Term {
                    shape: xs.clone(),
                    dtype_id: dt,
                    used_sides,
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

    match &types[dag.root] {
        NodeType::Bundle(_) | NodeType::Term { .. } => {}
        _ => {
            return Err(ValidationError::SortMismatch {
                node: dag.root,
                child: dag.root,
                expected: "TermBundle or Term",
            });
        }
    }
    if let Some(exp) = expected_roots {
        check_expected_roots(dag.root, &types[dag.root], exp)?;
    }
    if let Some(allowed) = policy.allowed_state_sides {
        check_allowed_state_sides(dag.root, &types[dag.root], allowed)?;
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

/// Pure safe sequential validator for `Token`/`Affine` extracted DAGs.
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
        CheckedOp::StrLit(sid) => {
            expect_arity(idx, ch, 0)?;
            Ok(NodeType::Str(sid))
        }
        CheckedOp::ChunkEntering | CheckedOp::ChunkPrefix | CheckedOp::ChunkAcrossPrefix => {
            expect_arity(idx, ch, 0)?;
            Ok(NodeType::Chunk)
        }
        CheckedOp::ChunkToken => {
            expect_arity(idx, ch, 1)?;
            let _ = expect_str(types, idx, ch[0])?;
            Ok(NodeType::Chunk)
        }
        CheckedOp::ChunkDecay | CheckedOp::ChunkAcross => {
            expect_arity(idx, ch, 2)?;
            let _ = expect_str(types, idx, ch[0])?;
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

/// Pure safe sequential validator for `Chunk` extracted DAGs.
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

/// Pure safe structural + sort validator for unpriced `EGraphSession::extract_default`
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
            CheckedOp::StrLit(sid) => {
                expect_arity(idx, ch, 0)?;
                NodeType::Str(sid)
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
                    used_sides: 0,
                }
            }
            CheckedOp::TermBinary | CheckedOp::TermCompare => {
                expect_arity(idx, ch, 4)?;
                let _ = expect_term(&types, idx, ch[0])?;
                let _ = expect_str(&types, idx, ch[1])?;
                let _ = expect_term(&types, idx, ch[2])?;
                let _ = expect_int(&types, idx, ch[3])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                    used_sides: 0,
                }
            }
            CheckedOp::TermUnary | CheckedOp::TermShaped => {
                expect_arity(idx, ch, 3)?;
                let _ = expect_term(&types, idx, ch[0])?;
                let _ = expect_str(&types, idx, ch[1])?;
                let _ = expect_int(&types, idx, ch[2])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                    used_sides: 0,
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
                    used_sides: 0,
                }
            }
            CheckedOp::TermConvert | CheckedOp::TermHeld => {
                expect_arity(idx, ch, 2)?;
                let _ = expect_term(&types, idx, ch[0])?;
                let _ = expect_int(&types, idx, ch[1])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                    used_sides: 0,
                }
            }
            CheckedOp::TermReduce => {
                expect_arity(idx, ch, 4)?;
                let _ = expect_term(&types, idx, ch[0])?;
                let _ = expect_str(&types, idx, ch[1])?;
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
                    used_sides: 0,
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
                    used_sides: 0,
                }
            }
            CheckedOp::TermState => {
                expect_arity(idx, ch, 2)?;
                let _ = expect_int(&types, idx, ch[0])?;
                let _ = expect_int(&types, idx, ch[1])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                    used_sides: 0,
                }
            }
            CheckedOp::TermStepped | CheckedOp::TermMerged | CheckedOp::TermFinished => {
                expect_arity(idx, ch, 1)?;
                let _ = expect_term(&types, idx, ch[0])?;
                NodeType::Term {
                    shape: None,
                    dtype_id: None,
                    used_sides: 0,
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

fn parse_checked_op(
    idx: usize,
    op: &str,
    arity: usize,
    str_bytes: &mut Vec<u8>,
    str_indptr: &mut Vec<usize>,
) -> Result<CheckedOp, ValidationError> {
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
        if let Some(unescaped) = parse_string_op(trimmed) {
            let sid = u32::try_from(str_indptr.len().saturating_sub(1)).map_err(|_| {
                ValidationError::MalformedCsr
            })?;
            str_bytes.extend_from_slice(unescaped.as_bytes());
            str_indptr.push(str_bytes.len());
            return Ok(CheckedOp::StrLit(sid));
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
    let mut str_bytes = Vec::new();
    let mut str_indptr = vec![0usize];
    child_indptr.push(0);
    let mut i = 0usize;
    while i < n {
        let node = &arena.nodes[i];
        ops.push(parse_checked_op(
            i,
            &node.op,
            node.children.len(),
            &mut str_bytes,
            &mut str_indptr,
        )?);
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
        str_bytes,
        str_indptr,
        root: arena.root as usize,
    })
}

fn intern_dtype(table: &mut Vec<String>, kinds: &mut Vec<DtypeKind>, dt: &str) -> u32 {
    let mut i = 0usize;
    while i < table.len() {
        if table[i] == dt {
            return i as u32;
        }
        i += 1;
    }
    let id = table.len() as u32;
    table.push(dt.to_owned());
    kinds.push(classify_dtype_kind(dt));
    id
}

/// Validates an extracted `Term` `ExtractedTermArena` against the frozen input `RegionPriceSpec`
/// (and optional per-root expected `(shape, dtype)` overrides for single-root variant extraction).
/// Validates a `CheckedDag` directly against a frozen [`RegionPriceSpec`] without going through
/// `ExtractedTermArena` string parsing.
pub fn validate_checked_term_dag_with_spec(
    dag: &CheckedDag,
    spec: &RegionPriceSpec,
    expected_root_override: Option<&[(Option<Vec<usize>>, Option<String>)]>,
) -> Result<Vec<NodeType>, ValidationError> {
    let mut dtypes: Vec<String> = Vec::new();
    let mut dtype_kinds: Vec<DtypeKind> = Vec::new();
    let dtype_ids = DtypeIds {
        bool_id: intern_dtype(&mut dtypes, &mut dtype_kinds, "bool"),
        complex64_id: intern_dtype(&mut dtypes, &mut dtype_kinds, "complex64"),
        complex128_id: intern_dtype(&mut dtypes, &mut dtype_kinds, "complex128"),
        float32_id: intern_dtype(&mut dtypes, &mut dtype_kinds, "float32"),
        float64_id: intern_dtype(&mut dtypes, &mut dtype_kinds, "float64"),
    };

    let mut leaves: Vec<LeafContract> = Vec::with_capacity(spec.leaves.len());
    for (&leaf_index, info) in &spec.leaves {
        let dtype_id = intern_dtype(&mut dtypes, &mut dtype_kinds, &info.dtype);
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
            lhs_dtype_id: Some(intern_dtype(&mut dtypes, &mut dtype_kinds, &prod.lhs_dtype)),
            rhs_dtype_id: Some(intern_dtype(&mut dtypes, &mut dtype_kinds, &prod.rhs_dtype)),
            made_dtype_id: Some(intern_dtype(&mut dtypes, &mut dtype_kinds, &prod.made_dtype)),
        });
        let convert_dtype_id = p
            .convert_new_dtype
            .as_deref()
            .map(|dt| intern_dtype(&mut dtypes, &mut dtype_kinds, dt));
        let shaped_kind = match p.shaped_kind {
            ShapedParamKind::BroadcastInDim => ShapedOpKind::BroadcastInDim,
            ShapedParamKind::Transpose => ShapedOpKind::Transpose,
            ShapedParamKind::Reshape => ShapedOpKind::Reshape,
            ShapedParamKind::Squeeze => ShapedOpKind::Squeeze,
            ShapedParamKind::Other => ShapedOpKind::Other,
        };
        let op = if p.op_checked {
            match &p.registered_op {
                Some((kind, sym)) => ParamOp::from_kind_and_symbol(kind, sym),
                None => ParamOp::Other,
            }
        } else {
            ParamOp::from_prim_name(&p.prim_name)
        };
        params.push(ParamContract {
            op,
            product,
            reduce_axes: p.reduce_axes.clone(),
            convert_dtype_id,
            shaped_kind,
            shaped_dims: p.shaped_dims.clone(),
            shaped_axes: p.shaped_axes.clone(),
        });
    }

    let literals_vec: Option<Vec<LiteralContract>> = spec.literals.as_ref().map(|raw_lits| {
        let mut out = Vec::with_capacity(raw_lits.len());
        for (sh, dt) in raw_lits {
            let dtype_id = intern_dtype(&mut dtypes, &mut dtype_kinds, dt);
            out.push(LiteralContract {
                shape: sh.clone(),
                dtype_id,
            });
        }
        out
    });

    let mut states_vec: Vec<StateContract> = Vec::with_capacity(spec.states.len());
    for (sh, dt) in &spec.states {
        let dtype_id = intern_dtype(&mut dtypes, &mut dtype_kinds, dt);
        states_vec.push(StateContract {
            shape: sh.clone(),
            dtype_id,
        });
    }

    let mut rescaled_mask = 0u8;
    for op in &spec.rescaled_ops {
        match op.as_str() {
            "exp" => rescaled_mask |= RESCALED_EXP,
            "exp2" => rescaled_mask |= RESCALED_EXP2,
            _ => {}
        }
    }

    let expected_slice_raw = expected_root_override.or(spec.expected_roots.as_deref());
    let expected_vec: Option<Vec<ExpectedRoot>> = expected_slice_raw.map(|slice| {
        slice
            .iter()
            .map(|(sh, dt)| ExpectedRoot {
                shape: sh.clone(),
                dtype_id: dt
                    .as_deref()
                    .map(|s| intern_dtype(&mut dtypes, &mut dtype_kinds, s)),
            })
            .collect()
    });

    let policy = TermValidationPolicy {
        states: &states_vec,
        allowed_state_sides: spec.allowed_state_sides.as_deref(),
        rescaled_mask,
        allow_derivation_markers: spec.forbid_derivation_markers,
    };

    validate_checked_term_dag(
        dag,
        &leaves,
        &params,
        literals_vec.as_deref(),
        dtype_ids,
        &dtype_kinds,
        expected_vec.as_deref(),
        policy,
    )
}

pub fn validate_extracted_term_arena(
    arena: &ExtractedTermArena,
    spec: &RegionPriceSpec,
    expected_root_override: Option<&[(Option<Vec<usize>>, Option<String>)]>,
) -> Result<CheckedDag, ValidationError> {
    let dag = arena_to_checked_dag(arena)?;
    let _ = validate_checked_term_dag_with_spec(&dag, spec, expected_root_override)?;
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

    const TEST_DTYPES: DtypeIds = DtypeIds {
        bool_id: 0,
        complex64_id: 1,
        complex128_id: 2,
        float32_id: 3,
        float64_id: 4,
    };

    const TEST_INT32_ID: u32 = 5;

    const TEST_DTYPE_KINDS: [DtypeKind; 6] = [
        DtypeKind::Bool,
        DtypeKind::Complex,
        DtypeKind::Complex,
        DtypeKind::Float,
        DtypeKind::Float,
        DtypeKind::Int,
    ];

    fn param_with_op(op: ParamOp) -> ParamContract {
        ParamContract {
            op,
            product: None,
            reduce_axes: vec![],
            convert_dtype_id: None,
            shaped_kind: match op {
                ParamOp::Shaped(k) => k,
                _ => ShapedOpKind::Other,
            },
            shaped_dims: vec![],
            shaped_axes: vec![],
        }
    }

    fn build_csr(entries: Vec<(CheckedOp, Vec<usize>)>, root: usize) -> CheckedDag {
        build_csr_with_strs(entries, &[], root)
    }

    fn build_csr_with_strs(
        entries: Vec<(CheckedOp, Vec<usize>)>,
        strs: &[&str],
        root: usize,
    ) -> CheckedDag {
        let mut ops = Vec::with_capacity(entries.len());
        let mut child_indptr = Vec::with_capacity(entries.len() + 1);
        let mut child_indices = Vec::new();
        child_indptr.push(0);
        for (op, ch) in entries {
            ops.push(op);
            child_indices.extend(ch);
            child_indptr.push(child_indices.len());
        }
        let mut str_bytes = Vec::new();
        let mut str_indptr = vec![0usize];
        for s in strs {
            str_bytes.extend_from_slice(s.as_bytes());
            str_indptr.push(str_bytes.len());
        }
        CheckedDag {
            ops,
            child_indptr,
            child_indices,
            str_bytes,
            str_indptr,
            root,
        }
    }

    #[test]
    fn rejects_rank2_dot_with_axis2_contraction_witness() {
        // Witness of a malformed TermDot contracting lhs axis 2 on a rank-2 operand:
        // TermDot(TermLeaf(6), TermLeaf(6), 0) where TermLeaf(6) is rank-2 [16, 8]
        // and param 0 contracts lhs axis 2 against rhs axis 0.
        let leaves = vec![LeafContract {
            leaf_index: 6,
            shape: vec![16, 8],
            dtype_id: TEST_DTYPES.float32_id,
        }];
        let mut p0 = param_with_op(ParamOp::Dot);
        p0.product = Some(DotContract {
            lhs_contracted: vec![2],
            rhs_contracted: vec![0],
            lhs_batch: vec![],
            rhs_batch: vec![],
            lhs_dtype_id: Some(TEST_DTYPES.float32_id),
            rhs_dtype_id: Some(TEST_DTYPES.float32_id),
            made_dtype_id: Some(TEST_DTYPES.float32_id),
        });
        let params = vec![p0];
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
            validate_checked_term_dag(
                &dag,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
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
                dtype_id: TEST_DTYPES.float32_id,
            },
            LeafContract {
                leaf_index: 6,
                shape: vec![16, 8],
                dtype_id: TEST_DTYPES.float32_id,
            },
        ];
        let mut p0 = param_with_op(ParamOp::Dot);
        p0.product = Some(DotContract {
            lhs_contracted: vec![2],
            rhs_contracted: vec![0],
            lhs_batch: vec![],
            rhs_batch: vec![],
            lhs_dtype_id: Some(TEST_DTYPES.float32_id),
            rhs_dtype_id: Some(TEST_DTYPES.float32_id),
            made_dtype_id: Some(TEST_DTYPES.float32_id),
        });
        let params = vec![p0];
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
            dtype_id: Some(TEST_DTYPES.float32_id),
        }];
        let types = validate_checked_term_dag(
            &dag,
            &leaves,
            &params,
            Some(&[]),
            TEST_DTYPES,
            &TEST_DTYPE_KINDS,
            Some(&expected_ok),
            TermValidationPolicy::ORDINARY,
        )
        .unwrap();
        assert_eq!(
            types[5],
            NodeType::Term {
                shape: Some(vec![8, 6, 8]),
                dtype_id: Some(TEST_DTYPES.float32_id),
                used_sides: 0,
            }
        );
        let wrong_shape = [ExpectedRoot {
            shape: Some(vec![8, 6, 16]),
            dtype_id: Some(TEST_DTYPES.float32_id),
        }];
        assert_eq!(
            validate_checked_term_dag(
                &dag,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                Some(&wrong_shape),
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::RootShapeMismatch { index: 0 })
        );
        let wrong_dtype = [ExpectedRoot {
            shape: Some(vec![8, 6, 8]),
            dtype_id: Some(TEST_DTYPES.float64_id),
        }];
        assert_eq!(
            validate_checked_term_dag(
                &dag,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                Some(&wrong_dtype),
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::RootDtypeMismatch { index: 0 })
        );
    }

    #[test]
    fn enforces_zero_literals_root_sort_jax_broadcast_complex_abs_and_param_contracts() {
        let leaves = vec![
            LeafContract {
                leaf_index: 0,
                shape: vec![4, 8],
                dtype_id: TEST_DTYPES.float32_id,
            },
            LeafContract {
                leaf_index: 1,
                shape: vec![8],
                dtype_id: TEST_DTYPES.float32_id,
            },
            LeafContract {
                leaf_index: 2,
                shape: vec![4, 8],
                dtype_id: TEST_DTYPES.complex64_id,
            },
            LeafContract {
                leaf_index: 3,
                shape: vec![4, 8],
                dtype_id: TEST_INT32_ID,
            },
        ];
        let p_add = param_with_op(ParamOp::Binary(BinaryOp::Add));
        let p_abs = param_with_op(ParamOp::Unary(UnaryOp::Abs));
        let mut p_red = param_with_op(ParamOp::Reduce(ReduceMonoid::Sum));
        p_red.reduce_axes = vec![1];
        let p_pow = param_with_op(ParamOp::Binary(BinaryOp::Pow));
        let p_exp = param_with_op(ParamOp::Unary(UnaryOp::Exp));
        let params = vec![p_add, p_abs, p_red, p_pow, p_exp];

        // 1. Frozen 0-literal contract rejects TermLiteral(0).
        let lit_dag = build_csr(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermLiteral, vec![0]),
            ],
            1,
        );
        assert_eq!(
            validate_checked_term_dag(
                &lit_dag,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::InvalidLiteral {
                node: 1,
                lit_index: 0,
                count: 0,
            })
        );

        // 2. Non-Term root rejected even when expected_roots is None.
        let int_root = build_csr(vec![(CheckedOp::IntLit(7), vec![])], 0);
        assert_eq!(
            validate_checked_term_dag(
                &int_root,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::SortMismatch {
                node: 0,
                child: 0,
                expected: "TermBundle or Term",
            })
        );

        // 3. JAX lax binary rejects differing non-zero ranks ([4, 8] vs [8]).
        let bad_bcast = build_csr_with_strs(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TermLeaf, vec![2]),
                (CheckedOp::StrLit(0), vec![]),
                (CheckedOp::TermBinary, vec![1, 4, 3, 0]),
            ],
            &["add"],
            5,
        );
        assert_eq!(
            validate_checked_term_dag(
                &bad_bcast,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::IncompatibleBroadcast { node: 5 })
        );

        // 4. TermBinary rejects mismatched operand dtypes (float32 vs complex64) on add,
        //    while accepting JAX mixed-dtype lax.pow(f32, i32) -> f32 and rejecting pow(i32, i32).
        let bad_dtype = build_csr_with_strs(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::IntLit(2), vec![]),
                (CheckedOp::TermLeaf, vec![2]),
                (CheckedOp::StrLit(0), vec![]),
                (CheckedOp::TermBinary, vec![1, 4, 3, 0]),
            ],
            &["add"],
            5,
        );
        assert_eq!(
            validate_checked_term_dag(
                &bad_dtype,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::OperandDtypeMismatch { node: 5 })
        );

        let ok_pow_mixed = build_csr_with_strs(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::IntLit(3), vec![]),
                (CheckedOp::TermLeaf, vec![2]),
                (CheckedOp::StrLit(0), vec![]),
                (CheckedOp::IntLit(3), vec![]),
                (CheckedOp::TermBinary, vec![1, 4, 3, 5]),
            ],
            &["pow"],
            6,
        );
        let exp_f32 = [ExpectedRoot {
            shape: Some(vec![4, 8]),
            dtype_id: Some(TEST_DTYPES.float32_id),
        }];
        assert!(
            validate_checked_term_dag(
                &ok_pow_mixed,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                Some(&exp_f32),
                TermValidationPolicy::ORDINARY,
            )
            .is_ok()
        );

        let bad_pow_int_base = build_csr_with_strs(
            vec![
                (CheckedOp::IntLit(3), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::StrLit(0), vec![]),
                (CheckedOp::IntLit(3), vec![]),
                (CheckedOp::TermBinary, vec![1, 2, 1, 3]),
            ],
            &["pow"],
            4,
        );
        assert_eq!(
            validate_checked_term_dag(
                &bad_pow_int_base,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::OperandDtypeMismatch { node: 4 })
        );

        // 5. TermUnary("abs") maps complex64 -> float32 and matches expected root.
        let abs_dag = build_csr_with_strs(
            vec![
                (CheckedOp::IntLit(2), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::StrLit(0), vec![]),
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TermUnary, vec![1, 2, 3]),
            ],
            &["abs"],
            4,
        );
        assert!(
            validate_checked_term_dag(
                &abs_dag,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                Some(&exp_f32),
                TermValidationPolicy::ORDINARY,
            )
            .is_ok()
        );

        // 6. Param/op-identity mismatches rejected across TermCompare, TermShaped, TermConvert,
        //    TermReduce, and unscoped TermBinary("rescale").
        let bad_cmp_with_add = build_csr_with_strs(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::StrLit(0), vec![]),
                (CheckedOp::TermCompare, vec![1, 2, 1, 0]),
            ],
            &["lt"],
            3,
        );
        assert_eq!(
            validate_checked_term_dag(
                &bad_cmp_with_add,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::ParamOpMismatch {
                node: 3,
                param_index: 0,
            })
        );

        let bad_shaped = build_csr_with_strs(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::StrLit(0), vec![]),
                (CheckedOp::TermShaped, vec![1, 2, 0]),
            ],
            &["transpose"],
            3,
        );
        assert_eq!(
            validate_checked_term_dag(
                &bad_shaped,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::ParamOpMismatch {
                node: 3,
                param_index: 0,
            })
        );

        let bad_conv = build_csr(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::TermConvert, vec![1, 0]),
            ],
            2,
        );
        assert_eq!(
            validate_checked_term_dag(
                &bad_conv,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::ParamOpMismatch {
                node: 2,
                param_index: 0,
            })
        );

        let bad_red = build_csr_with_strs(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::StrLit(0), vec![]),
                (CheckedOp::VecOf, vec![0]),
                (CheckedOp::IntLit(2), vec![]),
                (CheckedOp::TermReduce, vec![1, 2, 3, 4]),
            ],
            &["sum"],
            5,
        );
        assert_eq!(
            validate_checked_term_dag(
                &bad_red,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::ReduceParamAxesMismatch {
                node: 5,
                param_index: 2,
            })
        );

        // Rescale rejected outside rescaled derivation, accepted when RESCALED_EXP is enabled.
        let rescale_dag = build_csr_with_strs(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::StrLit(0), vec![]),
                (CheckedOp::IntLit(4), vec![]),
                (CheckedOp::TermBinary, vec![1, 2, 1, 3]),
            ],
            &["rescale"],
            4,
        );
        assert_eq!(
            validate_checked_term_dag(
                &rescale_dag,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::ParamOpMismatch {
                node: 4,
                param_index: 4,
            })
        );
        let rescale_policy = TermValidationPolicy {
            rescaled_mask: RESCALED_EXP,
            ..TermValidationPolicy::ORDINARY
        };
        assert!(
            validate_checked_term_dag(
                &rescale_dag,
                &leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                Some(&exp_f32),
                rescale_policy,
            )
            .is_ok()
        );

        // 7. Unbound TermState rejected even when nested inside TermSelect with known sibling,
        //    and derivation enforces state slot bounds + per-root allowed state sides.
        let state_leaves = vec![
            LeafContract {
                leaf_index: 0,
                shape: vec![4, 8],
                dtype_id: TEST_DTYPES.bool_id,
            },
            LeafContract {
                leaf_index: 1,
                shape: vec![4, 8],
                dtype_id: TEST_DTYPES.float32_id,
            },
        ];
        let nested_bad_state = build_csr(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::IntLit(999), vec![]),
                (CheckedOp::IntLit(7), vec![]),
                (CheckedOp::TermState, vec![2, 3]),
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TermLeaf, vec![5]),
                (CheckedOp::TermSelect, vec![1, 4, 6]),
            ],
            7,
        );
        assert_eq!(
            validate_checked_term_dag(
                &nested_bad_state,
                &state_leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                Some(&exp_f32),
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::InvalidState {
                node: 4,
                slot: 999,
                side: 7,
                state_count: 0,
            })
        );
        let deriv_states = [StateContract {
            shape: vec![4, 8],
            dtype_id: TEST_DTYPES.float32_id,
        }];
        let side1_state = build_csr(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TermState, vec![0, 1]),
            ],
            2,
        );
        let step_only = TermValidationPolicy {
            states: &deriv_states,
            allowed_state_sides: Some(&[0b01]),
            rescaled_mask: 0,
            allow_derivation_markers: true,
        };
        assert_eq!(
            validate_checked_term_dag(
                &side1_state,
                &state_leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                Some(&exp_f32),
                step_only,
            ),
            Err(ValidationError::DisallowedStateSide {
                root: 0,
                used_sides: 0b10,
                allowed: 0b01,
            })
        );
        let merge_both = TermValidationPolicy {
            states: &deriv_states,
            allowed_state_sides: Some(&[0b11]),
            rescaled_mask: 0,
            allow_derivation_markers: true,
        };
        assert!(
            validate_checked_term_dag(
                &side1_state,
                &state_leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                Some(&exp_f32),
                merge_both,
            )
            .is_ok()
        );

        // 8. JAX exact select_n/clamp shape + selector dtype rules (bool/int accepted, f32 rejected)
        //    and TermDot operand dtype check against frozen DotContract.
        let jax_leaves = vec![
            LeafContract {
                leaf_index: 0,
                shape: vec![4, 1],
                dtype_id: TEST_DTYPES.bool_id,
            },
            LeafContract {
                leaf_index: 1,
                shape: vec![4, 3],
                dtype_id: TEST_DTYPES.float32_id,
            },
            LeafContract {
                leaf_index: 2,
                shape: vec![4, 1],
                dtype_id: TEST_DTYPES.float32_id,
            },
            LeafContract {
                leaf_index: 3,
                shape: vec![],
                dtype_id: TEST_DTYPES.bool_id,
            },
            LeafContract {
                leaf_index: 4,
                shape: vec![],
                dtype_id: TEST_DTYPES.float32_id,
            },
            LeafContract {
                leaf_index: 5,
                shape: vec![4, 3],
                dtype_id: TEST_DTYPES.float64_id,
            },
            LeafContract {
                leaf_index: 6,
                shape: vec![4, 3],
                dtype_id: TEST_INT32_ID,
            },
        ];
        let bad_sel = build_csr(
            vec![
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TermLeaf, vec![2]),
                (CheckedOp::TermSelect, vec![1, 3, 3]),
            ],
            4,
        );
        assert_eq!(
            validate_checked_term_dag(
                &bad_sel,
                &jax_leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::IncompatibleBroadcast { node: 4 })
        );
        let bad_sel_f32_pred = build_csr(
            vec![
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::TermSelect, vec![1, 1, 1]),
            ],
            2,
        );
        assert_eq!(
            validate_checked_term_dag(
                &bad_sel_f32_pred,
                &jax_leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::InvalidSelectPredicateDtype { node: 2 })
        );
        let ok_sel_int_pred = build_csr(
            vec![
                (CheckedOp::IntLit(6), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TermLeaf, vec![2]),
                (CheckedOp::TermSelect, vec![1, 3, 3]),
            ],
            4,
        );
        assert!(
            validate_checked_term_dag(
                &ok_sel_int_pred,
                &jax_leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            )
            .is_ok()
        );
        let ok_sel = build_csr(
            vec![
                (CheckedOp::IntLit(3), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TermLeaf, vec![2]),
                (CheckedOp::TermSelect, vec![1, 3, 3]),
            ],
            4,
        );
        assert!(
            validate_checked_term_dag(
                &ok_sel,
                &jax_leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            )
            .is_ok()
        );
        let bad_clamp = build_csr(
            vec![
                (CheckedOp::IntLit(2), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TermLeaf, vec![2]),
                (CheckedOp::IntLit(4), vec![]),
                (CheckedOp::TermLeaf, vec![4]),
                (CheckedOp::TermClamp, vec![1, 3, 5]),
            ],
            6,
        );
        assert_eq!(
            validate_checked_term_dag(
                &bad_clamp,
                &jax_leaves,
                &params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::IncompatibleBroadcast { node: 6 })
        );
        let mut dot_p = param_with_op(ParamOp::Dot);
        dot_p.product = Some(DotContract {
            lhs_contracted: vec![1],
            rhs_contracted: vec![1],
            lhs_batch: vec![],
            rhs_batch: vec![],
            lhs_dtype_id: Some(TEST_DTYPES.float32_id),
            rhs_dtype_id: Some(TEST_DTYPES.float32_id),
            made_dtype_id: Some(TEST_DTYPES.float32_id),
        });
        let dot_params = vec![dot_p];
        let bad_dot_dt = build_csr(
            vec![
                (CheckedOp::IntLit(1), vec![]),
                (CheckedOp::TermLeaf, vec![0]),
                (CheckedOp::IntLit(5), vec![]),
                (CheckedOp::TermLeaf, vec![2]),
                (CheckedOp::IntLit(0), vec![]),
                (CheckedOp::TermDot, vec![1, 3, 4]),
            ],
            5,
        );
        assert_eq!(
            validate_checked_term_dag(
                &bad_dot_dt,
                &jax_leaves,
                &dot_params,
                Some(&[]),
                TEST_DTYPES,
                &TEST_DTYPE_KINDS,
                None,
                TermValidationPolicy::ORDINARY,
            ),
            Err(ValidationError::OperandDtypeMismatch { node: 5 })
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

        let chunk_dag = build_csr_with_strs(
            vec![
                (CheckedOp::StrLit(0), vec![]),
                (CheckedOp::ChunkToken, vec![0]),
                (CheckedOp::ChunkPlain, vec![1]),
            ],
            &["k"],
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

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_validate_csr_and_topology_sound_and_panic_free() {
        let n: usize = kani::any();
        kani::assume(n <= 3);
        let m: usize = kani::any();
        kani::assume(m <= 4);
        let ops = vec![CheckedOp::IntLit(0); n];
        let p0: usize = kani::any();
        let p1: usize = kani::any();
        let p2: usize = kani::any();
        let p3: usize = kani::any();
        kani::assume(p0 <= 5 && p1 <= 5 && p2 <= 5 && p3 <= 5);
        let indptr = match n {
            0 => vec![p0],
            1 => vec![p0, p1],
            2 => vec![p0, p1, p2],
            _ => vec![p0, p1, p2, p3],
        };
        let c0: usize = kani::any();
        let c1: usize = kani::any();
        let c2: usize = kani::any();
        let c3: usize = kani::any();
        kani::assume(c0 <= 4 && c1 <= 4 && c2 <= 4 && c3 <= 4);
        let indices = match m {
            0 => vec![],
            1 => vec![c0],
            2 => vec![c0, c1],
            3 => vec![c0, c1, c2],
            _ => vec![c0, c1, c2, c3],
        };
        let root: usize = kani::any();
        kani::assume(root <= 4);
        let dag = CheckedDag {
            ops,
            child_indptr: indptr,
            child_indices: indices,
            str_bytes: vec![],
            str_indptr: vec![0],
            root,
        };
        if validate_csr_and_topology(&dag).is_ok() {
            assert!(dag.root < n);
            assert!(dag.child_indptr[0] == 0);
            assert!(dag.child_indptr[n] == dag.child_indices.len());
            let mut u = 0usize;
            while u < n {
                let s = dag.child_indptr[u];
                let e = dag.child_indptr[u + 1];
                assert!(s <= e && e <= dag.child_indices.len());
                let mut eidx = s;
                while eidx < e {
                    assert!(dag.child_indices[eidx] < u);
                    eidx += 1;
                }
                u += 1;
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn kani_broadcast_two_shapes_jax_rank_and_dim_invariants() {
        let lr: usize = kani::any();
        let rr: usize = kani::any();
        kani::assume(lr <= 3 && rr <= 3);
        let l0: usize = kani::any();
        let l1: usize = kani::any();
        let l2: usize = kani::any();
        kani::assume(l0 <= 8 && l1 <= 8 && l2 <= 8);
        let r0: usize = kani::any();
        let r1: usize = kani::any();
        let r2: usize = kani::any();
        kani::assume(r0 <= 8 && r1 <= 8 && r2 <= 8);
        let lhs_arr = [l0, l1, l2];
        let rhs_arr = [r0, r1, r2];
        let lhs = &lhs_arr[..lr];
        let rhs = &rhs_arr[..rr];
        if let Some(out) = broadcast_two_shapes(lhs, rhs) {
            assert!(lhs.is_empty() || rhs.is_empty() || lhs.len() == rhs.len());
            let expected_rank = if lr >= rr { lr } else { rr };
            assert!(out.len() == expected_rank);
            if lr == rr {
                let mut a = 0usize;
                while a < lr {
                    assert!(
                        (lhs[a] == rhs[a] && out[a] == lhs[a])
                            || (lhs[a] == 1 && out[a] == rhs[a])
                            || (rhs[a] == 1 && out[a] == lhs[a])
                    );
                    a += 1;
                }
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_validate_dot_shapes_sound_and_panic_free() {
        let lr: usize = kani::any();
        let rr: usize = kani::any();
        kani::assume(lr <= 3 && rr <= 3);
        let l0: usize = kani::any();
        let l1: usize = kani::any();
        let l2: usize = kani::any();
        kani::assume(l0 <= 8 && l1 <= 8 && l2 <= 8);
        let r0: usize = kani::any();
        let r1: usize = kani::any();
        let r2: usize = kani::any();
        kani::assume(r0 <= 8 && r1 <= 8 && r2 <= 8);
        let ls = match lr {
            0 => vec![],
            1 => vec![l0],
            2 => vec![l0, l1],
            _ => vec![l0, l1, l2],
        };
        let rs = match rr {
            0 => vec![],
            1 => vec![r0],
            2 => vec![r0, r1],
            _ => vec![r0, r1, r2],
        };
        let lc: usize = kani::any();
        let rc: usize = kani::any();
        let lb: usize = kani::any();
        let rb: usize = kani::any();
        kani::assume(lc <= 3 && rc <= 3 && lb <= 3 && rb <= 3);
        let has_b: bool = kani::any();
        let dot = DotContract {
            lhs_contracted: vec![lc],
            rhs_contracted: vec![rc],
            lhs_batch: if has_b { vec![lb] } else { vec![] },
            rhs_batch: if has_b { vec![rb] } else { vec![] },
            lhs_dtype_id: Some(1),
            rhs_dtype_id: Some(1),
            made_dtype_id: Some(1),
        };
        let lhs_opt = Some(ls);
        let rhs_opt = Some(rs);
        let res = validate_dot_shapes(0, &dot, &lhs_opt, &rhs_opt);
        if let (Ok(Some(out)), Some(ls), Some(rs)) = (res, &lhs_opt, &rhs_opt) {
            assert!(lc < lr && rc < rr);
            assert!(ls[lc] == rs[rc]);
            if has_b {
                assert!(lb < lr && rb < rr);
                assert!(lb != lc && rb != rc);
                assert!(ls[lb] == rs[rb]);
                assert!(out.len() == lr + rr - 3);
            } else {
                assert!(out.len() == lr + rr - 2);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_validate_reduce_shape_sound_and_panic_free() {
        let rank: usize = kani::any();
        kani::assume(rank <= 3);
        let d0: usize = kani::any();
        let d1: usize = kani::any();
        let d2: usize = kani::any();
        kani::assume(d0 <= 8 && d1 <= 8 && d2 <= 8);
        let xs_arr = [d0, d1, d2];
        let xs = &xs_arr[..rank];
        let ax0: i64 = kani::any();
        let ax1: i64 = kani::any();
        kani::assume((-1..=4).contains(&ax0) && (-1..=4).contains(&ax1));
        let two: bool = kani::any();
        let axes_arr = [ax0, ax1];
        let axes = if two { &axes_arr[..2] } else { &axes_arr[..1] };
        if let Ok(out) = validate_reduce_shape(0, xs, axes) {
            assert!(out.len() == rank - axes.len());
            assert!(ax0 >= 0 && (ax0 as usize) < rank);
            if two {
                assert!(ax1 >= 0 && (ax1 as usize) < rank && ax0 != ax1);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_validate_shaped_op_sound_and_panic_free() {
        let rank: usize = kani::any();
        kani::assume(rank <= 2);
        let x0: usize = kani::any();
        let x1: usize = kani::any();
        kani::assume(x0 <= 4 && x1 <= 4);
        let xs_arr = [x0, x1];
        let xs = &xs_arr[..rank];
        let kind_tag: u8 = kani::any();
        kani::assume(kind_tag <= 4);
        let shaped_kind = match kind_tag {
            0 => ShapedOpKind::BroadcastInDim,
            1 => ShapedOpKind::Transpose,
            2 => ShapedOpKind::Reshape,
            3 => ShapedOpKind::Squeeze,
            _ => ShapedOpKind::Other,
        };
        let d0: usize = kani::any();
        let d1: usize = kani::any();
        kani::assume(d0 <= 4 && d1 <= 4);
        let a0: usize = kani::any();
        let a1: usize = kani::any();
        kani::assume(a0 <= 3 && a1 <= 3);
        let dims_len: usize = kani::any();
        let axes_len: usize = kani::any();
        kani::assume(dims_len <= 2 && axes_len <= 2);
        let shaped_dims = match dims_len {
            0 => vec![],
            1 => vec![d0],
            _ => vec![d0, d1],
        };
        let shaped_axes = match axes_len {
            0 => vec![],
            1 => vec![a0],
            _ => vec![a0, a1],
        };
        let param = ParamContract {
            op: ParamOp::Shaped(shaped_kind),
            product: None,
            reduce_axes: vec![],
            convert_dtype_id: None,
            shaped_kind,
            shaped_dims,
            shaped_axes,
        };
        let res = validate_shaped_op(0, &param, xs);
        if shaped_kind == ShapedOpKind::Other {
            assert!(res.is_err());
        } else if let Ok(Some(out)) = res
            && shaped_kind == ShapedOpKind::Reshape
        {
            assert!(out.len() == param.shaped_dims.len());
            let mut k = 0usize;
            while k < out.len() {
                assert!(out[k] == param.shaped_dims[k]);
                k += 1;
            }
            match (checked_shape_product(0, xs), checked_shape_product(0, &out)) {
                (Ok(a), Ok(b)) => {
                    assert!(a == b);
                }
                _ => unreachable!("small reshape dimensions cannot overflow u64"),
            }
        }
    }
}
