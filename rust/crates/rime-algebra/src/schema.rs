//! Single closed compile-time schema for Rime's native typed relational e-graph (`rime-algebra`).
//!
//! Single source of truth for all:
//! - 9 sorts (4 EQ-sorts: `Term`, `Token`, `Affine`, `Chunk`; 5 value sorts: `I64`, `F64`, `Str`,
//!   `I64Vec`, `TermVec`),
//! - 67 closed constructors (`CtorId`: 66 extractable + 1 search/proof-only `FormOf`),
//! - 51 `:merge old` functions (`FuncId`: 25 term + 21 derive + 5 scan),
//! - 63 finite relations (`RelId`: 14 term + 48 derive + 1 scan),
//! - 9 pure partial primitives (`PrimId`: `+`, `-`, `max`, `<=`, `vec-empty`, `vec-of`,
//!   `vec-length`, `vec-get`, `vec-remove`).
//!
//! Replaces all `declare_*_language()` s-expression strings, `parse_checked_op`, `is_extractable_op`,
//! and string-keyed `EGraphFactTables` parsing with one compile-time table.

use crate::validate::{
    CheckedOp, binary_prim_str, compare_prim_str, parse_binary_prim, parse_compare_prim,
    parse_reduce_prim, parse_shaped_prim, parse_unary_prim, reduce_prim_str, shaped_prim_str,
    unary_prim_str,
};

/// Closed value and equivalence-class sort system of Dew's algebra languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Sort {
    // Equivalence-class sorts (backed by sort-typed dense u32 union-finds).
    Term = 0,
    Token = 1,
    Affine = 2,
    Chunk = 3,
    // Value / container sorts.
    I64 = 4,
    F64 = 5,
    Str = 6,
    I64Vec = 7,
    TermVec = 8,
}

impl Sort {
    #[inline]
    pub const fn is_eq_sort(self) -> bool {
        matches!(self, Self::Term | Self::Token | Self::Affine | Self::Chunk)
    }

    #[inline]
    pub const fn is_vec_sort(self) -> bool {
        matches!(self, Self::I64Vec | Self::TermVec)
    }

    #[inline]
    pub const fn eq_sort_index(self) -> Option<usize> {
        match self {
            Self::Term => Some(0),
            Self::Token => Some(1),
            Self::Affine => Some(2),
            Self::Chunk => Some(3),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Term => "Term",
            Self::Token => "Token",
            Self::Affine => "Affine",
            Self::Chunk => "Chunk",
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::Str => "String",
            Self::I64Vec => "I64Vec",
            Self::TermVec => "TermVec",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "Term" => Some(Self::Term),
            "Token" => Some(Self::Token),
            "Affine" => Some(Self::Affine),
            "Chunk" => Some(Self::Chunk),
            "i64" | "int" => Some(Self::I64),
            "f64" | "float" => Some(Self::F64),
            "String" | "str" => Some(Self::Str),
            "I64Vec" => Some(Self::I64Vec),
            "TermVec" => Some(Self::TermVec),
            _ => None,
        }
    }
}

/// Static signature + extraction metadata for one constructor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CtorSig {
    pub name: &'static str,
    pub args: &'static [Sort],
    pub ret: Sort,
    pub default_cost: u64,
    pub extractable: bool,
}

/// Static signature for one `:merge old` function table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuncSig {
    pub name: &'static str,
    pub args: &'static [Sort],
    pub ret: Sort,
}

/// Static signature for one finite relation table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelSig {
    pub name: &'static str,
    pub args: &'static [Sort],
}

/// All 67 closed e-graph constructors (`66` extractable + `FormOf` search/proof-only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum CtorId {
    // Term language (17 extractable)
    TermLeaf = 0,
    TermLiteral = 1,
    TermBinary = 2,
    TermCompare = 3,
    TermUnary = 4,
    TermSelect = 5,
    TermClamp = 6,
    TermConvert = 7,
    TermShaped = 8,
    TermReduce = 9,
    TermDot = 10,
    TermState = 11,
    TermHeld = 12,
    TermStepped = 13,
    TermMerged = 14,
    TermFinished = 15,
    TermBundle = 16,
    // Token language (15 extractable)
    TokenState = 17,
    TokenSecond = 18,
    TokenPair = 19,
    TokenValue = 20,
    TokenLiteral = 21,
    TokenZero = 22,
    TokenScalar = 23,
    TokenColumn = 24,
    TokenRow = 25,
    TokenTimes = 26,
    TokenPlus = 27,
    TokenRead = 28,
    TokenApplied = 29,
    TokenExp = 30,
    TokenExp2 = 31,
    // Affine language (8 extractable + 1 non-extractable FormOf)
    AffineDecayed = 32,
    AffineDecayedAcross = 33,
    AffineCorrected = 34,
    AffineErasedBefore = 35,
    AffineCorrectedBefore = 36,
    AffineCoupled = 37,
    AffineReadout = 38,
    AffineApplied = 39,
    FormOf = 40,
    // Chunk language (26 extractable)
    ChunkToken = 41,
    ChunkEntering = 42,
    ChunkPrefix = 43,
    ChunkDecay = 44,
    ChunkAcrossPrefix = 45,
    ChunkAcross = 46,
    ChunkLoop = 47,
    ChunkPlain = 48,
    ChunkPair = 49,
    ChunkOutputs = 50,
    ChunkState = 51,
    ChunkGram = 52,
    ChunkRows = 53,
    ChunkTimes = 54,
    ChunkMatmul = 55,
    ChunkPlus = 56,
    ChunkMinus = 57,
    ChunkSpread = 58,
    ChunkWeighed = 59,
    ChunkColumns = 60,
    ChunkApplied = 61,
    ChunkDecayed = 62,
    ChunkWritten = 63,
    ChunkSolve = 64,
    ChunkDoubled = 65,
    ChunkSubstituted = 66,
}

pub const CTOR_COUNT: usize = 67;
pub const EXTRACTABLE_CTOR_COUNT: usize = 66;

const CTOR_SIGS: [CtorSig; CTOR_COUNT] = [
    // Term (17)
    CtorSig { name: "TermLeaf", args: &[Sort::I64], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermLiteral", args: &[Sort::I64], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermBinary", args: &[Sort::Term, Sort::Str, Sort::Term, Sort::I64], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermCompare", args: &[Sort::Term, Sort::Str, Sort::Term, Sort::I64], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermUnary", args: &[Sort::Term, Sort::Str, Sort::I64], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermSelect", args: &[Sort::Term, Sort::Term, Sort::Term], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermClamp", args: &[Sort::Term, Sort::Term, Sort::Term], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermConvert", args: &[Sort::Term, Sort::I64], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermShaped", args: &[Sort::Term, Sort::Str, Sort::I64], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermReduce", args: &[Sort::Term, Sort::Str, Sort::I64Vec, Sort::I64], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermDot", args: &[Sort::Term, Sort::Term, Sort::I64], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermState", args: &[Sort::I64, Sort::I64], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermHeld", args: &[Sort::Term, Sort::I64], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermStepped", args: &[Sort::Term], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermMerged", args: &[Sort::Term], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermFinished", args: &[Sort::Term], ret: Sort::Term, default_cost: 1, extractable: true },
    CtorSig { name: "TermBundle", args: &[Sort::TermVec], ret: Sort::Term, default_cost: 1, extractable: true },
    // Token (15)
    CtorSig { name: "TokenState", args: &[], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenSecond", args: &[], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenPair", args: &[Sort::Token, Sort::Token], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenValue", args: &[Sort::I64], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenLiteral", args: &[Sort::F64], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenZero", args: &[], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenScalar", args: &[Sort::Token], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenColumn", args: &[Sort::Token], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenRow", args: &[Sort::Token], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenTimes", args: &[Sort::Token, Sort::Token], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenPlus", args: &[Sort::Token, Sort::Token], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenRead", args: &[Sort::Token, Sort::Token], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenApplied", args: &[Sort::Token, Sort::Token], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenExp", args: &[Sort::Token], ret: Sort::Token, default_cost: 1, extractable: true },
    CtorSig { name: "TokenExp2", args: &[Sort::Token], ret: Sort::Token, default_cost: 1, extractable: true },
    // Affine (8 + FormOf)
    CtorSig { name: "AffineDecayed", args: &[Sort::I64, Sort::I64, Sort::Token, Sort::Token, Sort::Token], ret: Sort::Affine, default_cost: 1, extractable: true },
    CtorSig { name: "AffineDecayedAcross", args: &[Sort::I64, Sort::I64, Sort::Token, Sort::Token, Sort::Token, Sort::Token], ret: Sort::Affine, default_cost: 1, extractable: true },
    CtorSig { name: "AffineCorrected", args: &[Sort::I64, Sort::I64, Sort::Token, Sort::Token, Sort::Token, Sort::Token], ret: Sort::Affine, default_cost: 1, extractable: true },
    CtorSig { name: "AffineErasedBefore", args: &[Sort::I64, Sort::I64, Sort::Token, Sort::Token, Sort::Token, Sort::Token, Sort::Token], ret: Sort::Affine, default_cost: 3, extractable: true },
    CtorSig { name: "AffineCorrectedBefore", args: &[Sort::I64, Sort::I64, Sort::Token, Sort::Token, Sort::Token, Sort::Token], ret: Sort::Affine, default_cost: 2, extractable: true },
    CtorSig { name: "AffineCoupled", args: &[Sort::I64, Sort::Token, Sort::Token, Sort::Token, Sort::Token, Sort::Token, Sort::Token], ret: Sort::Affine, default_cost: 1, extractable: true },
    CtorSig { name: "AffineReadout", args: &[Sort::Token, Sort::Token], ret: Sort::Affine, default_cost: 1, extractable: true },
    CtorSig { name: "AffineApplied", args: &[Sort::Token, Sort::Token], ret: Sort::Affine, default_cost: 1, extractable: true },
    CtorSig { name: "form_of", args: &[Sort::Token], ret: Sort::Affine, default_cost: 1u64 << 40, extractable: false },
    // Chunk (26)
    CtorSig { name: "ChunkToken", args: &[Sort::Str], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkEntering", args: &[], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkPrefix", args: &[], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkDecay", args: &[Sort::Str, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkAcrossPrefix", args: &[], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkAcross", args: &[Sort::Str, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkLoop", args: &[Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkPlain", args: &[Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkPair", args: &[Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkOutputs", args: &[Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkState", args: &[Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkGram", args: &[Sort::Chunk, Sort::Chunk, Sort::I64, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkRows", args: &[Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkTimes", args: &[Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkMatmul", args: &[Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkPlus", args: &[Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkMinus", args: &[Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkSpread", args: &[Sort::Chunk, Sort::Chunk, Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkWeighed", args: &[Sort::Chunk, Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkColumns", args: &[Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkApplied", args: &[Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkDecayed", args: &[Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkWritten", args: &[Sort::Chunk, Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkSolve", args: &[Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkDoubled", args: &[Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
    CtorSig { name: "ChunkSubstituted", args: &[Sort::Chunk, Sort::Chunk], ret: Sort::Chunk, default_cost: 1, extractable: true },
];

impl CtorId {
    #[inline]
    pub const fn sig(self) -> &'static CtorSig {
        &CTOR_SIGS[self as usize]
    }

    /// Whether this constructor carries its primitive/monoid symbol at e-graph arg index 1, which
    /// is lifted into the closed `CheckedOp` enum in `validate::kernel::CheckedDag`.
    #[inline]
    pub const fn has_embedded_prim(self) -> bool {
        matches!(
            self,
            Self::TermBinary
                | Self::TermCompare
                | Self::TermUnary
                | Self::TermShaped
                | Self::TermReduce
        )
    }

    /// Maps an extractable constructor (and its primitive/monoid symbol for the 5 prim-bearing
    /// term ops) to its closed Lean-proved [`CheckedOp`] (returns `None` for non-extractable
    /// `CtorId::FormOf` or an unrecognized primitive symbol).
    pub fn to_checked_op_with_prim(self, prim: Option<&str>) -> Option<CheckedOp> {
        match self {
            Self::TermLeaf => Some(CheckedOp::TermLeaf),
            Self::TermLiteral => Some(CheckedOp::TermLiteral),
            Self::TermBinary => prim.and_then(parse_binary_prim).map(CheckedOp::TermBinary),
            Self::TermCompare => prim.and_then(parse_compare_prim).map(CheckedOp::TermCompare),
            Self::TermUnary => prim.and_then(parse_unary_prim).map(CheckedOp::TermUnary),
            Self::TermSelect => Some(CheckedOp::TermSelect),
            Self::TermClamp => Some(CheckedOp::TermClamp),
            Self::TermConvert => Some(CheckedOp::TermConvert),
            Self::TermShaped => prim.and_then(parse_shaped_prim).map(CheckedOp::TermShaped),
            Self::TermReduce => prim.and_then(parse_reduce_prim).map(CheckedOp::TermReduce),
            Self::TermDot => Some(CheckedOp::TermDot),
            Self::TermState => Some(CheckedOp::TermState),
            Self::TermHeld => Some(CheckedOp::TermHeld),
            Self::TermStepped => Some(CheckedOp::TermStepped),
            Self::TermMerged => Some(CheckedOp::TermMerged),
            Self::TermFinished => Some(CheckedOp::TermFinished),
            Self::TermBundle => Some(CheckedOp::TermBundle),
            Self::TokenState => Some(CheckedOp::TokenState),
            Self::TokenSecond => Some(CheckedOp::TokenSecond),
            Self::TokenPair => Some(CheckedOp::TokenPair),
            Self::TokenValue => Some(CheckedOp::TokenValue),
            Self::TokenLiteral => Some(CheckedOp::TokenLiteral),
            Self::TokenZero => Some(CheckedOp::TokenZero),
            Self::TokenScalar => Some(CheckedOp::TokenScalar),
            Self::TokenColumn => Some(CheckedOp::TokenColumn),
            Self::TokenRow => Some(CheckedOp::TokenRow),
            Self::TokenTimes => Some(CheckedOp::TokenTimes),
            Self::TokenPlus => Some(CheckedOp::TokenPlus),
            Self::TokenRead => Some(CheckedOp::TokenRead),
            Self::TokenApplied => Some(CheckedOp::TokenApplied),
            Self::TokenExp => Some(CheckedOp::TokenExp),
            Self::TokenExp2 => Some(CheckedOp::TokenExp2),
            Self::AffineDecayed => Some(CheckedOp::AffineDecayed),
            Self::AffineDecayedAcross => Some(CheckedOp::AffineDecayedAcross),
            Self::AffineCorrected => Some(CheckedOp::AffineCorrected),
            Self::AffineErasedBefore => Some(CheckedOp::AffineErasedBefore),
            Self::AffineCorrectedBefore => Some(CheckedOp::AffineCorrectedBefore),
            Self::AffineCoupled => Some(CheckedOp::AffineCoupled),
            Self::AffineReadout => Some(CheckedOp::AffineReadout),
            Self::AffineApplied => Some(CheckedOp::AffineApplied),
            Self::FormOf => None,
            Self::ChunkToken => Some(CheckedOp::ChunkToken),
            Self::ChunkEntering => Some(CheckedOp::ChunkEntering),
            Self::ChunkPrefix => Some(CheckedOp::ChunkPrefix),
            Self::ChunkDecay => Some(CheckedOp::ChunkDecay),
            Self::ChunkAcrossPrefix => Some(CheckedOp::ChunkAcrossPrefix),
            Self::ChunkAcross => Some(CheckedOp::ChunkAcross),
            Self::ChunkLoop => Some(CheckedOp::ChunkLoop),
            Self::ChunkPlain => Some(CheckedOp::ChunkPlain),
            Self::ChunkPair => Some(CheckedOp::ChunkPair),
            Self::ChunkOutputs => Some(CheckedOp::ChunkOutputs),
            Self::ChunkState => Some(CheckedOp::ChunkState),
            Self::ChunkGram => Some(CheckedOp::ChunkGram),
            Self::ChunkRows => Some(CheckedOp::ChunkRows),
            Self::ChunkTimes => Some(CheckedOp::ChunkTimes),
            Self::ChunkMatmul => Some(CheckedOp::ChunkMatmul),
            Self::ChunkPlus => Some(CheckedOp::ChunkPlus),
            Self::ChunkMinus => Some(CheckedOp::ChunkMinus),
            Self::ChunkSpread => Some(CheckedOp::ChunkSpread),
            Self::ChunkWeighed => Some(CheckedOp::ChunkWeighed),
            Self::ChunkColumns => Some(CheckedOp::ChunkColumns),
            Self::ChunkApplied => Some(CheckedOp::ChunkApplied),
            Self::ChunkDecayed => Some(CheckedOp::ChunkDecayed),
            Self::ChunkWritten => Some(CheckedOp::ChunkWritten),
            Self::ChunkSolve => Some(CheckedOp::ChunkSolve),
            Self::ChunkDoubled => Some(CheckedOp::ChunkDoubled),
            Self::ChunkSubstituted => Some(CheckedOp::ChunkSubstituted),
        }
    }

    /// Maps a closed [`CheckedOp`] back to its [`CtorId`] and optional embedded primitive/monoid
    /// string (returns `None` for atoms and vectors).
    #[inline]
    pub const fn from_checked_op(op: CheckedOp) -> Option<(Self, Option<&'static str>)> {
        match op {
            CheckedOp::TermLeaf => Some((Self::TermLeaf, None)),
            CheckedOp::TermLiteral => Some((Self::TermLiteral, None)),
            CheckedOp::TermBinary(p) => Some((Self::TermBinary, Some(binary_prim_str(p)))),
            CheckedOp::TermCompare(p) => Some((Self::TermCompare, Some(compare_prim_str(p)))),
            CheckedOp::TermUnary(p) => Some((Self::TermUnary, Some(unary_prim_str(p)))),
            CheckedOp::TermSelect => Some((Self::TermSelect, None)),
            CheckedOp::TermClamp => Some((Self::TermClamp, None)),
            CheckedOp::TermConvert => Some((Self::TermConvert, None)),
            CheckedOp::TermShaped(p) => Some((Self::TermShaped, Some(shaped_prim_str(p)))),
            CheckedOp::TermReduce(p) => Some((Self::TermReduce, Some(reduce_prim_str(p)))),
            CheckedOp::TermDot => Some((Self::TermDot, None)),
            CheckedOp::TermState => Some((Self::TermState, None)),
            CheckedOp::TermHeld => Some((Self::TermHeld, None)),
            CheckedOp::TermStepped => Some((Self::TermStepped, None)),
            CheckedOp::TermMerged => Some((Self::TermMerged, None)),
            CheckedOp::TermFinished => Some((Self::TermFinished, None)),
            CheckedOp::TermBundle => Some((Self::TermBundle, None)),
            CheckedOp::TokenState => Some((Self::TokenState, None)),
            CheckedOp::TokenSecond => Some((Self::TokenSecond, None)),
            CheckedOp::TokenPair => Some((Self::TokenPair, None)),
            CheckedOp::TokenValue => Some((Self::TokenValue, None)),
            CheckedOp::TokenLiteral => Some((Self::TokenLiteral, None)),
            CheckedOp::TokenZero => Some((Self::TokenZero, None)),
            CheckedOp::TokenScalar => Some((Self::TokenScalar, None)),
            CheckedOp::TokenColumn => Some((Self::TokenColumn, None)),
            CheckedOp::TokenRow => Some((Self::TokenRow, None)),
            CheckedOp::TokenTimes => Some((Self::TokenTimes, None)),
            CheckedOp::TokenPlus => Some((Self::TokenPlus, None)),
            CheckedOp::TokenRead => Some((Self::TokenRead, None)),
            CheckedOp::TokenApplied => Some((Self::TokenApplied, None)),
            CheckedOp::TokenExp => Some((Self::TokenExp, None)),
            CheckedOp::TokenExp2 => Some((Self::TokenExp2, None)),
            CheckedOp::AffineDecayed => Some((Self::AffineDecayed, None)),
            CheckedOp::AffineDecayedAcross => Some((Self::AffineDecayedAcross, None)),
            CheckedOp::AffineCorrected => Some((Self::AffineCorrected, None)),
            CheckedOp::AffineErasedBefore => Some((Self::AffineErasedBefore, None)),
            CheckedOp::AffineCorrectedBefore => Some((Self::AffineCorrectedBefore, None)),
            CheckedOp::AffineCoupled => Some((Self::AffineCoupled, None)),
            CheckedOp::AffineReadout => Some((Self::AffineReadout, None)),
            CheckedOp::AffineApplied => Some((Self::AffineApplied, None)),
            CheckedOp::ChunkToken => Some((Self::ChunkToken, None)),
            CheckedOp::ChunkEntering => Some((Self::ChunkEntering, None)),
            CheckedOp::ChunkPrefix => Some((Self::ChunkPrefix, None)),
            CheckedOp::ChunkDecay => Some((Self::ChunkDecay, None)),
            CheckedOp::ChunkAcrossPrefix => Some((Self::ChunkAcrossPrefix, None)),
            CheckedOp::ChunkAcross => Some((Self::ChunkAcross, None)),
            CheckedOp::ChunkLoop => Some((Self::ChunkLoop, None)),
            CheckedOp::ChunkPlain => Some((Self::ChunkPlain, None)),
            CheckedOp::ChunkPair => Some((Self::ChunkPair, None)),
            CheckedOp::ChunkOutputs => Some((Self::ChunkOutputs, None)),
            CheckedOp::ChunkState => Some((Self::ChunkState, None)),
            CheckedOp::ChunkGram => Some((Self::ChunkGram, None)),
            CheckedOp::ChunkRows => Some((Self::ChunkRows, None)),
            CheckedOp::ChunkTimes => Some((Self::ChunkTimes, None)),
            CheckedOp::ChunkMatmul => Some((Self::ChunkMatmul, None)),
            CheckedOp::ChunkPlus => Some((Self::ChunkPlus, None)),
            CheckedOp::ChunkMinus => Some((Self::ChunkMinus, None)),
            CheckedOp::ChunkSpread => Some((Self::ChunkSpread, None)),
            CheckedOp::ChunkWeighed => Some((Self::ChunkWeighed, None)),
            CheckedOp::ChunkColumns => Some((Self::ChunkColumns, None)),
            CheckedOp::ChunkApplied => Some((Self::ChunkApplied, None)),
            CheckedOp::ChunkDecayed => Some((Self::ChunkDecayed, None)),
            CheckedOp::ChunkWritten => Some((Self::ChunkWritten, None)),
            CheckedOp::ChunkSolve => Some((Self::ChunkSolve, None)),
            CheckedOp::ChunkDoubled => Some((Self::ChunkDoubled, None)),
            CheckedOp::ChunkSubstituted => Some((Self::ChunkSubstituted, None)),
            CheckedOp::IntLit(_)
            | CheckedOp::FloatLit(_)
            | CheckedOp::StrLit(_)
            | CheckedOp::VecEmpty
            | CheckedOp::VecOf => None,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        let mut i = 0usize;
        while i < CTOR_COUNT {
            if CTOR_SIGS[i].name == name {
                // SAFETY-free exhaustive index conversion.
                return ALL_CTORS.get(i).copied();
            }
            i += 1;
        }
        None
    }
}

pub const ALL_CTORS: [CtorId; CTOR_COUNT] = [
    CtorId::TermLeaf, CtorId::TermLiteral, CtorId::TermBinary, CtorId::TermCompare,
    CtorId::TermUnary, CtorId::TermSelect, CtorId::TermClamp, CtorId::TermConvert,
    CtorId::TermShaped, CtorId::TermReduce, CtorId::TermDot, CtorId::TermState,
    CtorId::TermHeld, CtorId::TermStepped, CtorId::TermMerged, CtorId::TermFinished,
    CtorId::TermBundle,
    CtorId::TokenState, CtorId::TokenSecond, CtorId::TokenPair, CtorId::TokenValue,
    CtorId::TokenLiteral, CtorId::TokenZero, CtorId::TokenScalar, CtorId::TokenColumn,
    CtorId::TokenRow, CtorId::TokenTimes, CtorId::TokenPlus, CtorId::TokenRead,
    CtorId::TokenApplied, CtorId::TokenExp, CtorId::TokenExp2,
    CtorId::AffineDecayed, CtorId::AffineDecayedAcross, CtorId::AffineCorrected,
    CtorId::AffineErasedBefore, CtorId::AffineCorrectedBefore, CtorId::AffineCoupled,
    CtorId::AffineReadout, CtorId::AffineApplied, CtorId::FormOf,
    CtorId::ChunkToken, CtorId::ChunkEntering, CtorId::ChunkPrefix, CtorId::ChunkDecay,
    CtorId::ChunkAcrossPrefix, CtorId::ChunkAcross, CtorId::ChunkLoop, CtorId::ChunkPlain,
    CtorId::ChunkPair, CtorId::ChunkOutputs, CtorId::ChunkState, CtorId::ChunkGram,
    CtorId::ChunkRows, CtorId::ChunkTimes, CtorId::ChunkMatmul, CtorId::ChunkPlus,
    CtorId::ChunkMinus, CtorId::ChunkSpread, CtorId::ChunkWeighed, CtorId::ChunkColumns,
    CtorId::ChunkApplied, CtorId::ChunkDecayed, CtorId::ChunkWritten, CtorId::ChunkSolve,
    CtorId::ChunkDoubled, CtorId::ChunkSubstituted,
];

/// All 51 closed `:merge old` function tables (`25` term + `21` derive + `5` scan).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum FuncId {
    // Term & carry (25)
    Shape = 0,
    Dtype = 1,
    ParamDtype = 2,
    MatrixProduct = 3,
    Lifted = 4,
    SummedExtent = 5,
    SummedAxes = 6,
    SummedSum = 7,
    SummedSpread = 8,
    SummedLaid = 9,
    SummedLaidExtent = 10,
    Stock = 11,
    Log2Bound = 12,
    Log2Floor = 13,
    Least = 14,
    Narrowed = 15,
    Reach = 16,
    Log2Of = 17,
    ModePower = 18,
    ContractedLength = 19,
    SumLength = 20,
    Reads = 21,
    PlainOf = 22,
    SwapOf = 23,
    RimeRoot = 24,
    // Derive & moments (21)
    Walked = 25,
    Anchored = 26,
    Lifts = 27,
    Retype = 28,
    LeastAnchor = 29,
    RescaledBy = 30,
    Weighed = 31,
    Weighted = 32,
    Summand = 33,
    MergeFactors = 34,
    MergeSecond = 35,
    SummedTerms = 36,
    Slot = 37,
    AtLeast = 38,
    FloorOf = 39,
    Lagging = 40,
    ZeroOf = 41,
    OneOf = 42,
    Filled = 43,
    Unreduced = 44,
    CompGt = 45,
    // Scan Token/Chunk (5)
    RimeTokenRoot = 46,
    RowsOf = 47,
    ColumnsOf = 48,
    Stateful = 49,
    RimeChunkRoot = 50,
}

pub const FUNC_COUNT: usize = 51;

const FUNC_SIGS: [FuncSig; FUNC_COUNT] = [
    // Term & carry (25)
    FuncSig { name: "shape", args: &[Sort::Term], ret: Sort::I64Vec },
    FuncSig { name: "dtype", args: &[Sort::Term], ret: Sort::Str },
    FuncSig { name: "param_dtype", args: &[Sort::I64], ret: Sort::Str },
    FuncSig { name: "matrix_product", args: &[Sort::I64], ret: Sort::I64 },
    FuncSig { name: "lifted", args: &[Sort::I64Vec, Sort::I64], ret: Sort::I64 },
    FuncSig { name: "summed_extent", args: &[Sort::I64, Sort::I64Vec, Sort::I64Vec], ret: Sort::I64Vec },
    FuncSig { name: "summed_axes", args: &[Sort::I64, Sort::I64Vec, Sort::I64Vec], ret: Sort::I64Vec },
    FuncSig { name: "summed_sum", args: &[Sort::I64, Sort::I64Vec, Sort::I64Vec], ret: Sort::I64 },
    FuncSig { name: "summed_spread", args: &[Sort::I64, Sort::I64Vec, Sort::I64Vec, Sort::I64], ret: Sort::I64 },
    FuncSig { name: "summed_laid", args: &[Sort::I64, Sort::I64Vec, Sort::I64Vec, Sort::I64], ret: Sort::I64 },
    FuncSig { name: "summed_laid_extent", args: &[Sort::I64, Sort::I64Vec, Sort::I64Vec, Sort::I64], ret: Sort::I64Vec },
    FuncSig { name: "stock", args: &[Sort::Str], ret: Sort::I64 },
    FuncSig { name: "log2_bound", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "log2_floor", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "least", args: &[], ret: Sort::I64 },
    FuncSig { name: "narrowed", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "reach", args: &[], ret: Sort::I64 },
    FuncSig { name: "log2_of", args: &[Sort::I64], ret: Sort::I64 },
    FuncSig { name: "mode_power", args: &[Sort::I64], ret: Sort::I64 },
    FuncSig { name: "contracted_length", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "sum_length", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "reads", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "plain_of", args: &[Sort::I64], ret: Sort::I64 },
    FuncSig { name: "swap_of", args: &[Sort::I64], ret: Sort::I64 },
    FuncSig { name: "rime_root", args: &[Sort::Str], ret: Sort::Term },
    // Derive & moments (21)
    FuncSig { name: "walked", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "anchored", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "lifts", args: &[Sort::I64Vec, Sort::I64Vec, Sort::I64], ret: Sort::I64 },
    FuncSig { name: "retype", args: &[Sort::I64], ret: Sort::I64 },
    FuncSig { name: "least_anchor", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "rescaled_by", args: &[Sort::Term], ret: Sort::Term },
    FuncSig { name: "weighed", args: &[Sort::Term], ret: Sort::Term },
    FuncSig { name: "weighted", args: &[Sort::Term], ret: Sort::Term },
    FuncSig { name: "summand", args: &[Sort::Term], ret: Sort::Term },
    FuncSig { name: "merge_factors", args: &[Sort::Term], ret: Sort::Term },
    FuncSig { name: "merge_second", args: &[Sort::Term], ret: Sort::Term },
    FuncSig { name: "summed_terms", args: &[Sort::Term], ret: Sort::Term },
    FuncSig { name: "slot", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "at_least", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "floor_of", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "lagging", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "zero_of", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "one_of", args: &[Sort::Term], ret: Sort::I64 },
    FuncSig { name: "filled", args: &[Sort::I64Vec], ret: Sort::I64 },
    FuncSig { name: "unreduced", args: &[Sort::I64Vec, Sort::I64], ret: Sort::I64 },
    FuncSig { name: "comp_gt", args: &[], ret: Sort::I64 },
    // Scan (5)
    FuncSig { name: "rime_token_root", args: &[Sort::Str], ret: Sort::Affine },
    FuncSig { name: "rows_of", args: &[Sort::Chunk], ret: Sort::I64 },
    FuncSig { name: "columns_of", args: &[Sort::Chunk], ret: Sort::I64 },
    FuncSig { name: "stateful", args: &[Sort::Chunk], ret: Sort::I64 },
    FuncSig { name: "rime_chunk_root", args: &[Sort::Str], ret: Sort::Chunk },
];

pub const ALL_FUNCS: [FuncId; FUNC_COUNT] = [
    FuncId::Shape, FuncId::Dtype, FuncId::ParamDtype, FuncId::MatrixProduct,
    FuncId::Lifted, FuncId::SummedExtent, FuncId::SummedAxes, FuncId::SummedSum,
    FuncId::SummedSpread, FuncId::SummedLaid, FuncId::SummedLaidExtent, FuncId::Stock,
    FuncId::Log2Bound, FuncId::Log2Floor, FuncId::Least, FuncId::Narrowed,
    FuncId::Reach, FuncId::Log2Of, FuncId::ModePower, FuncId::ContractedLength,
    FuncId::SumLength, FuncId::Reads, FuncId::PlainOf, FuncId::SwapOf, FuncId::RimeRoot,
    FuncId::Walked, FuncId::Anchored, FuncId::Lifts, FuncId::Retype, FuncId::LeastAnchor,
    FuncId::RescaledBy, FuncId::Weighed, FuncId::Weighted, FuncId::Summand,
    FuncId::MergeFactors, FuncId::MergeSecond, FuncId::SummedTerms, FuncId::Slot,
    FuncId::AtLeast, FuncId::FloorOf, FuncId::Lagging, FuncId::ZeroOf, FuncId::OneOf,
    FuncId::Filled, FuncId::Unreduced, FuncId::CompGt,
    FuncId::RimeTokenRoot, FuncId::RowsOf, FuncId::ColumnsOf, FuncId::Stateful,
    FuncId::RimeChunkRoot,
];

impl FuncId {
    #[inline]
    pub const fn sig(self) -> &'static FuncSig {
        &FUNC_SIGS[self as usize]
    }

    pub fn from_name(name: &str) -> Option<Self> {
        let mut i = 0usize;
        while i < FUNC_COUNT {
            if FUNC_SIGS[i].name == name {
                return ALL_FUNCS.get(i).copied();
            }
            i += 1;
        }
        None
    }
}

/// All 63 closed finite relation tables (`14` term + `48` derive + `1` scan).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum RelId {
    // Term (14)
    SameDtype = 0,
    Along = 1,
    ExactInt8Product = 2,
    Int8Values = 3,
    ExactRoundtrip = 4,
    DyadicScale = 5,
    Matrix = 6,
    SummedDirect = 7,
    Plain = 8,
    Unit = 9,
    PositiveScale = 10,
    NormalScale = 11,
    CountingSum = 12,
    Positive = 13,
    // Derive & moments (48)
    Keeps = 14,
    Lays = 15,
    Reduces = 16,
    LeftOf = 17,
    RightOf = 18,
    ContractsLeft = 19,
    ContractsRight = 20,
    Local = 21,
    Unwalked = 22,
    Summed = 23,
    Peaked = 24,
    Anchor = 25,
    Scales = 26,
    Zero = 27,
    LocalOf = 28,
    Prompt = 29,
    UnitArray = 30,
    Boolean = 31,
    Nonnegative = 32,
    IsSquare = 33,
    InsertsAxis = 34,
    IdentityBroadcast = 35,
    PositiveGuard = 36,
    Indicator = 37,
    Counts = 38,
    MaskedCounts = 39,
    FirstSum = 40,
    MaskedFirstSum = 41,
    SafeCount = 42,
    GuardedCount = 43,
    CountLifted = 44,
    SafeCountLifted = 45,
    GuardedCountLifted = 46,
    FirstLifted = 47,
    MaskedFirstLifted = 48,
    MeanOf = 49,
    MaskedMeanOf = 50,
    MeanLifted = 51,
    MaskedMeanLifted = 52,
    Centered = 53,
    MaskedCentered = 54,
    CenteredPair = 55,
    MaskedCenteredPair = 56,
    WeightedCentral = 57,
    MaskedWeightedCentral = 58,
    CentralMoment = 59,
    MaskedCentralMoment = 60,
    MomentSecondOf = 61,
    // Scan (1)
    Free = 62,
}

pub const REL_COUNT: usize = 63;

const REL_SIGS: [RelSig; REL_COUNT] = [
    // Term (14)
    RelSig { name: "same_dtype", args: &[Sort::I64] },
    RelSig { name: "along", args: &[Sort::I64, Sort::I64] },
    RelSig { name: "exact_int8_product", args: &[Sort::Term] },
    RelSig { name: "int8_values", args: &[Sort::Term] },
    RelSig { name: "exact_roundtrip", args: &[Sort::Term, Sort::Term] },
    RelSig { name: "dyadic_scale", args: &[Sort::Term] },
    RelSig { name: "matrix", args: &[Sort::Term] },
    RelSig { name: "summed_direct", args: &[Sort::I64, Sort::I64Vec, Sort::I64Vec] },
    RelSig { name: "plain", args: &[Sort::I64] },
    RelSig { name: "unit", args: &[Sort::Term] },
    RelSig { name: "positive_scale", args: &[Sort::Term] },
    RelSig { name: "normal_scale", args: &[Sort::Term] },
    RelSig { name: "counting_sum", args: &[Sort::Term] },
    RelSig { name: "positive", args: &[Sort::Term] },
    // Derive & moments (48)
    RelSig { name: "keeps", args: &[Sort::I64] },
    RelSig { name: "lays", args: &[Sort::I64, Sort::I64, Sort::I64] },
    RelSig { name: "reduces", args: &[Sort::I64, Sort::I64, Sort::I64] },
    RelSig { name: "left_of", args: &[Sort::I64, Sort::I64, Sort::I64] },
    RelSig { name: "right_of", args: &[Sort::I64, Sort::I64, Sort::I64] },
    RelSig { name: "contracts_left", args: &[Sort::I64, Sort::I64] },
    RelSig { name: "contracts_right", args: &[Sort::I64, Sort::I64] },
    RelSig { name: "local", args: &[Sort::Term] },
    RelSig { name: "unwalked", args: &[Sort::Term] },
    RelSig { name: "summed", args: &[Sort::Term] },
    RelSig { name: "peaked", args: &[Sort::Term] },
    RelSig { name: "anchor", args: &[Sort::Term] },
    RelSig { name: "scales", args: &[Sort::Term, Sort::Term, Sort::Str, Sort::I64, Sort::I64, Sort::I64] },
    RelSig { name: "zero", args: &[Sort::Term] },
    RelSig { name: "local_of", args: &[Sort::Term] },
    RelSig { name: "prompt", args: &[Sort::Term] },
    RelSig { name: "unit_array", args: &[Sort::Term] },
    RelSig { name: "boolean", args: &[Sort::Term] },
    RelSig { name: "nonnegative", args: &[Sort::Term] },
    RelSig { name: "is_square", args: &[Sort::I64] },
    RelSig { name: "inserts_axis", args: &[Sort::I64, Sort::I64] },
    RelSig { name: "identity_broadcast", args: &[Sort::I64] },
    RelSig { name: "positive_guard", args: &[Sort::Term] },
    RelSig { name: "indicator", args: &[Sort::Term, Sort::Term] },
    RelSig { name: "counts", args: &[Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "masked_counts", args: &[Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "first_sum", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "masked_first_sum", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "safe_count", args: &[Sort::Term, Sort::Term] },
    RelSig { name: "guarded_count", args: &[Sort::Term, Sort::Term] },
    RelSig { name: "count_lifted", args: &[Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "safe_count_lifted", args: &[Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "guarded_count_lifted", args: &[Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "first_lifted", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "masked_first_lifted", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "mean_of", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "masked_mean_of", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "mean_lifted", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "masked_mean_lifted", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64] },
    RelSig { name: "centered", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64] },
    RelSig { name: "masked_centered", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64] },
    RelSig { name: "centered_pair", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64] },
    RelSig { name: "masked_centered_pair", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64] },
    RelSig { name: "weighted_central", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64] },
    RelSig { name: "masked_weighted_central", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64] },
    RelSig { name: "central_moment", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64] },
    RelSig { name: "masked_central_moment", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64] },
    RelSig { name: "moment_second_of", args: &[Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64] },
    // Scan (1)
    RelSig { name: "free", args: &[Sort::Token] },
];

pub const ALL_RELS: [RelId; REL_COUNT] = [
    RelId::SameDtype, RelId::Along, RelId::ExactInt8Product, RelId::Int8Values,
    RelId::ExactRoundtrip, RelId::DyadicScale, RelId::Matrix, RelId::SummedDirect,
    RelId::Plain, RelId::Unit, RelId::PositiveScale, RelId::NormalScale,
    RelId::CountingSum, RelId::Positive,
    RelId::Keeps, RelId::Lays, RelId::Reduces, RelId::LeftOf, RelId::RightOf,
    RelId::ContractsLeft, RelId::ContractsRight, RelId::Local, RelId::Unwalked,
    RelId::Summed, RelId::Peaked, RelId::Anchor, RelId::Scales, RelId::Zero,
    RelId::LocalOf, RelId::Prompt, RelId::UnitArray, RelId::Boolean, RelId::Nonnegative,
    RelId::IsSquare, RelId::InsertsAxis, RelId::IdentityBroadcast, RelId::PositiveGuard,
    RelId::Indicator, RelId::Counts, RelId::MaskedCounts, RelId::FirstSum,
    RelId::MaskedFirstSum, RelId::SafeCount, RelId::GuardedCount, RelId::CountLifted,
    RelId::SafeCountLifted, RelId::GuardedCountLifted, RelId::FirstLifted,
    RelId::MaskedFirstLifted, RelId::MeanOf, RelId::MaskedMeanOf, RelId::MeanLifted,
    RelId::MaskedMeanLifted, RelId::Centered, RelId::MaskedCentered, RelId::CenteredPair,
    RelId::MaskedCenteredPair, RelId::WeightedCentral, RelId::MaskedWeightedCentral,
    RelId::CentralMoment, RelId::MaskedCentralMoment, RelId::MomentSecondOf,
    RelId::Free,
];

impl RelId {
    #[inline]
    pub const fn sig(self) -> &'static RelSig {
        &REL_SIGS[self as usize]
    }

    pub fn from_name(name: &str) -> Option<Self> {
        let mut i = 0usize;
        while i < REL_COUNT {
            if REL_SIGS[i].name == name {
                return ALL_RELS.get(i).copied();
            }
            i += 1;
        }
        None
    }
}

/// All 9 built-in partial primitive operations (`<=` is a predicate, never a Boolean value).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PrimId {
    AddI64 = 0,
    SubI64 = 1,
    MaxI64 = 2,
    LeI64 = 3,
    VecEmpty = 4,
    VecOf = 5,
    VecLength = 6,
    VecGet = 7,
    VecRemove = 8,
}

impl PrimId {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "+" => Some(Self::AddI64),
            "-" => Some(Self::SubI64),
            "max" => Some(Self::MaxI64),
            "<=" => Some(Self::LeI64),
            "vec-empty" => Some(Self::VecEmpty),
            "vec-of" => Some(Self::VecOf),
            "vec-length" => Some(Self::VecLength),
            "vec-get" => Some(Self::VecGet),
            "vec-remove" => Some(Self::VecRemove),
            _ => None,
        }
    }
}

/// Closed lookup across constructors, `:merge old` functions, finite relations, and primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Symbol {
    Ctor(CtorId),
    Func(FuncId),
    Rel(RelId),
    Prim(PrimId),
}

impl Symbol {
    pub fn from_name(name: &str) -> Option<Self> {
        if let Some(c) = CtorId::from_name(name) {
            return Some(Self::Ctor(c));
        }
        if let Some(f) = FuncId::from_name(name) {
            return Some(Self::Func(f));
        }
        if let Some(r) = RelId::from_name(name) {
            return Some(Self::Rel(r));
        }
        PrimId::from_name(name).map(Self::Prim)
    }
}
