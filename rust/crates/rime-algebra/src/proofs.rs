//! Native magnitude, sign, floor, and structural provenance proofs for Rime's algebra engine.
//!
//! Replaces Python's `dew.algebra._proofs` and `terms.py` arithmetic proof transfer with an
//! Aeneas-extractable pure safe sequential Rust certifying core (plain structs, enums,
//! slices/`Vec`, dense SSA-ID tables, structured loops — zero `HashMap`/`BTreeMap`/closures)
//! ready for direct Lean 4 extraction via Charon + Aeneas.

use thiserror::Error;

/// Explicit domain, arity, shape, or arithmetic validation error returned to PyO3 (`ValueError`).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProofError {
    #[error("invalid proof domain: {0}")]
    InvalidDomain(&'static str),
    #[error("invalid operand arity for {op}: expected {expected}, got {got}")]
    InvalidArity {
        op: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("mismatched operand/bound slice lengths: {left} vs {right}")]
    LengthMismatch { left: usize, right: usize },
    #[error("invalid shape or axis: {0}")]
    InvalidShape(&'static str),
    #[error("invalid broadcast dimensions: {0}")]
    InvalidBroadcastDims(&'static str),
    #[error("unknown dtype: {0}")]
    UnknownDtype(String),
    #[error("unknown proof op tag: {0}")]
    InvalidOpTag(u8),
    #[error("arithmetic or capacity overflow")]
    ArithmeticOverflow,
}

/// Closed native tag for verified `jax.lax` non-language equations whose fact transfer is known
/// (classified strictly by `jax.lax` primitive identity at the Python boundary, never by name).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NonLangProofOp {
    Slice = 1,
    DynamicSlice = 2,
    StopGradient = 3,
    Concatenate = 4,
}

impl NonLangProofOp {
    pub const fn from_tag(tag: u8) -> Result<Self, ProofError> {
        match tag {
            1 => Ok(Self::Slice),
            2 => Ok(Self::DynamicSlice),
            3 => Ok(Self::StopGradient),
            4 => Ok(Self::Concatenate),
            _ => Err(ProofError::InvalidOpTag(tag)),
        }
    }
}

/// Closed native tag for deep equation proof refinement (classified strictly by `jax.lax`
/// primitive identity at the Python boundary, never by primitive string name).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefineProofOp {
    Other = 0,
    ConvertElementType = 1,
    SelectN = 2,
    Log = 3,
}

impl RefineProofOp {
    pub const fn from_tag(tag: u8) -> Result<Self, ProofError> {
        match tag {
            0 => Ok(Self::Other),
            1 => Ok(Self::ConvertElementType),
            2 => Ok(Self::SelectN),
            3 => Ok(Self::Log),
            _ => Err(ProofError::InvalidOpTag(tag)),
        }
    }
}

/// Power-of-two magnitude bound `|x| <= 2^bound` (`NOTHING` for exact 0).
pub type Magnitude = i64;

/// Zero's magnitude: strictly below every finite nonzero power of two.
pub const NOTHING: Magnitude = -(1 << 20);

/// Power of two for `2^0 = 1`.
pub const UNIT: Magnitude = 0;

/// Exact floating-point and integer dtype facts needed by range and sign proofs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DtypeInfo {
    pub is_floating: bool,
    pub is_integer: bool,
    pub is_signed: bool,
    pub is_bool: bool,
    pub itemsize: u8,
    pub bits: u16,
    /// `jnp.finfo(dtype).minexp` (least normal exponent; 0 for non-floats).
    pub minexp: i32,
    /// `jnp.finfo(dtype).maxexp` (one past max normal exponent; 0 for non-floats).
    pub maxexp: i32,
    /// `jnp.finfo(dtype).nmant` (explicit significand bits; 0 for non-floats).
    pub nmant: u16,
}

impl DtypeInfo {
    pub const BOOL: Self = Self {
        is_floating: false,
        is_integer: false,
        is_signed: false,
        is_bool: true,
        itemsize: 1,
        bits: 8,
        minexp: 0,
        maxexp: 0,
        nmant: 0,
    };

    pub const F16: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 2,
        bits: 16,
        minexp: -14,
        maxexp: 16,
        nmant: 10,
    };

    pub const BF16: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 2,
        bits: 16,
        minexp: -126,
        maxexp: 128,
        nmant: 7,
    };

    pub const F32: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 4,
        bits: 32,
        minexp: -126,
        maxexp: 128,
        nmant: 23,
    };

    pub const F64: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 8,
        bits: 64,
        minexp: -1022,
        maxexp: 1024,
        nmant: 52,
    };

    pub const F8_E4M3FN: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -6,
        maxexp: 9,
        nmant: 3,
    };

    pub const F8_E5M2: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -14,
        maxexp: 16,
        nmant: 2,
    };

    pub const F8_E4M3FNUZ: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -7,
        maxexp: 8,
        nmant: 3,
    };

    pub const F8_E5M2FNUZ: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -15,
        maxexp: 16,
        nmant: 2,
    };

    pub const F4_E2M1FN: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 4,
        minexp: 0,
        maxexp: 3,
        nmant: 1,
    };

    pub const F8_E8M0FNU: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: false,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -127,
        maxexp: 128,
        nmant: 0,
    };

    pub const F8_E4M3B11FNUZ: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -10,
        maxexp: 5,
        nmant: 3,
    };

    pub const F8_E3M4: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -2,
        maxexp: 4,
        nmant: 4,
    };

    pub const COMPLEX64: Self = Self {
        is_floating: false,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 8,
        bits: 64,
        minexp: 0,
        maxexp: 0,
        nmant: 0,
    };

    pub const COMPLEX128: Self = Self {
        is_floating: false,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 16,
        bits: 128,
        minexp: 0,
        maxexp: 0,
        nmant: 0,
    };

    /// Non-real/opaque dtype (e.g. typed PRNG `key<fry>`, token): proves `NOWHERE`.
    pub const OPAQUE: Self = Self {
        is_floating: false,
        is_integer: false,
        is_signed: false,
        is_bool: false,
        itemsize: 0,
        bits: 0,
        minexp: 0,
        maxexp: 0,
        nmant: 0,
    };

    pub const fn signed_int(bits: u16) -> Self {
        Self {
            is_floating: false,
            is_integer: true,
            is_signed: true,
            is_bool: false,
            itemsize: bits.div_ceil(8) as u8,
            bits,
            minexp: 0,
            maxexp: 0,
            nmant: 0,
        }
    }

    pub const fn unsigned_int(bits: u16) -> Self {
        Self {
            is_floating: false,
            is_integer: true,
            is_signed: false,
            is_bool: false,
            itemsize: bits.div_ceil(8) as u8,
            bits,
            minexp: 0,
            maxexp: 0,
            nmant: 0,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "bool" | "bool_" => Some(Self::BOOL),
            "float16" => Some(Self::F16),
            "bfloat16" => Some(Self::BF16),
            "float32" => Some(Self::F32),
            "float64" => Some(Self::F64),
            "float8_e4m3fn" => Some(Self::F8_E4M3FN),
            "float8_e5m2" => Some(Self::F8_E5M2),
            "float8_e4m3fnuz" => Some(Self::F8_E4M3FNUZ),
            "float8_e5m2fnuz" => Some(Self::F8_E5M2FNUZ),
            "float8_e8m0fnu" => Some(Self::F8_E8M0FNU),
            "float8_e4m3b11fnuz" => Some(Self::F8_E4M3B11FNUZ),
            "float8_e3m4" => Some(Self::F8_E3M4),
            "float4_e2m1fn" => Some(Self::F4_E2M1FN),
            "complex64" => Some(Self::COMPLEX64),
            "complex128" => Some(Self::COMPLEX128),
            "int2" => Some(Self::signed_int(2)),
            "int4" => Some(Self::signed_int(4)),
            "int8" => Some(Self::signed_int(8)),
            "int16" => Some(Self::signed_int(16)),
            "int32" => Some(Self::signed_int(32)),
            "int64" => Some(Self::signed_int(64)),
            "uint2" => Some(Self::unsigned_int(2)),
            "uint4" => Some(Self::unsigned_int(4)),
            "uint8" => Some(Self::unsigned_int(8)),
            "uint16" => Some(Self::unsigned_int(16)),
            "uint32" => Some(Self::unsigned_int(32)),
            "uint64" => Some(Self::unsigned_int(64)),
            "float0" | "void" | "token" => Some(Self::OPAQUE),
            other if other.starts_with("key<") || other.starts_with("prng_key") => {
                Some(Self::OPAQUE)
            }
            _ => None,
        }
    }

    #[inline]
    pub const fn is_complex(&self) -> bool {
        !self.is_floating && !self.is_integer && !self.is_bool && self.is_signed && self.bits >= 64
    }

    #[inline]
    pub const fn is_opaque(&self) -> bool {
        !self.is_floating && !self.is_integer && !self.is_bool && !self.is_complex()
    }

    /// Largest power of two strictly under `finfo.max`, matching `engine.reach_of`.
    pub const fn reach(&self) -> Option<i64> {
        if self.is_floating {
            Some(self.maxexp as i64 - 1)
        } else {
            None
        }
    }

    /// Exact finite maximum value (`jnp.finfo(dtype).max`) for floating dtypes.
    pub const fn finfo_max(&self) -> Option<f64> {
        if !self.is_floating {
            return None;
        }
        // Match every declared floating DtypeInfo constant exactly against JAX/ml_dtypes finfo.max.
        if self.bits == 64 && self.maxexp == 1024 {
            Some(f64::MAX)
        } else if self.bits == 32 && self.maxexp == 128 {
            Some(f32::MAX as f64)
        } else if self.bits == 16 && self.maxexp == 128 && self.nmant == 7 {
            // bfloat16: (2 - 2^-7) * 2^127 = 0x7f7f_0000 as f32
            Some(3.389_531_389_251_535_5e38)
        } else if self.bits == 16 && self.maxexp == 16 && self.nmant == 10 {
            Some(65_504.0)
        } else if self.bits == 8 && self.maxexp == 16 && self.nmant == 2 {
            Some(57_344.0)
        } else if self.bits == 8 && self.maxexp == 9 && self.nmant == 3 {
            Some(448.0)
        } else if self.bits == 8 && self.maxexp == 8 && self.nmant == 3 {
            Some(240.0)
        } else if self.bits == 8 && self.maxexp == 5 && self.nmant == 3 {
            Some(30.0)
        } else if self.bits == 8 && self.maxexp == 4 && self.nmant == 4 {
            Some(15.5)
        } else if self.bits == 8 && self.maxexp == 128 && self.nmant == 0 {
            // float8_e8m0fnu: 2^127
            Some(1.701_411_834_604_692_3e38)
        } else if self.bits == 4 && self.maxexp == 3 && self.nmant == 1 {
            Some(6.0)
        } else {
            None
        }
    }

    /// Power of two bounding every integer of this dtype (`2^(bits - 1)` signed, `2^bits` unsigned).
    pub const fn integer_range(&self) -> Magnitude {
        self.bits as i64 - if self.is_signed { 1 } else { 0 }
    }

    /// Whether converting from `self` to `target` preserves every finite floating value losslessly.
    pub const fn lossless_float_in(&self, target: &Self) -> bool {
        self.is_floating
            && target.is_floating
            && (!self.is_signed || target.is_signed)
            && target.nmant >= self.nmant
            && target.minexp <= self.minexp
            && target.maxexp >= self.maxexp
    }
}

/// What a value is proven to hold beside its magnitude bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Apart {
    /// Power of two with `2^floor <= |x|` everywhere (floats only).
    pub floor: Option<i64>,
    /// `1` if `x >= 0`, `-1` if `x <= 0`, `0` if either sign is possible.
    pub sign: i8,
    /// Value is proven not NaN.
    pub number: bool,
    /// Value is proven finite and bounded by its magnitude bound as computed.
    pub finite: bool,
    /// Proven unit L2 norm along the last axis.
    pub unit_norm: bool,
    /// Float32 positive power of two in `[2^-100, 2^100]`.
    pub dyadic_scale: bool,
    /// Magnitude floor for nonzero elements only (does not exclude zero).
    pub nonzero_floor: Option<i64>,
}

/// Nothing proven of a value (unknown equation or complex/opaque value).
pub const NOWHERE: Apart = Apart {
    floor: None,
    sign: 0,
    number: false,
    finite: false,
    unit_norm: false,
    dyadic_scale: false,
    nonzero_floor: None,
};

/// Finite number of unknown sign.
pub const WHOLE: Apart = Apart {
    floor: None,
    sign: 0,
    number: true,
    finite: true,
    unit_norm: false,
    dyadic_scale: false,
    nonzero_floor: None,
};

/// Validates that an untrusted `Apart.sign` is strictly in `{-1, 0, 1}`.
pub const fn validate_sign(sign: i8) -> Result<i8, ProofError> {
    match sign {
        -1 | 0 | 1 => Ok(sign),
        _ => Err(ProofError::InvalidDomain("Apart.sign must be -1, 0, or 1")),
    }
}

/// Normalizes a sign into `{-1, 0, 1}` so internal negation/multiplication can never overflow `i8`.
#[inline]
pub const fn normalize_sign(sign: i8) -> i8 {
    if sign > 0 {
        1
    } else if sign < 0 {
        -1
    } else {
        0
    }
}

impl Apart {
    /// Validates `self.sign ∈ {-1, 0, 1}`.
    pub fn validated(self) -> Result<Self, ProofError> {
        validate_sign(self.sign)?;
        Ok(self)
    }

    /// Floor where `x >= 2^floor > 0`, else `None`.
    pub const fn above(&self) -> Option<i64> {
        if self.sign > 0 {
            self.floor
        } else {
            None
        }
    }

    /// Whether `x >= 2^floor` strictly above zero.
    pub const fn positive(&self) -> bool {
        self.above().is_some()
    }
}

/// An input's proven magnitude bound and `Apart` facts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Proven {
    pub bound: Option<f64>,
    pub apart: Apart,
}

/// Exact IEEE-754 `frexp(x)` returning `(mantissa_in_[0.5, 1.0), exponent)` for finite `x > 0`.
/// Returns `None` for non-positive, NaN, or infinite inputs (zero panics, zero infinite recursion).
fn frexp_pos(x: f64) -> Option<(f64, i32)> {
    if !(x > 0.0 && x.is_finite()) {
        return None;
    }
    let bits = x.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    if exp_bits == 0 {
        // Subnormal positive value: one scaling by 2^54 always normalizes IEEE-754 f64.
        let scaled = x * f64::from_bits((1023 + 54) << 52);
        let sbits = scaled.to_bits();
        let sexp_bits = ((sbits >> 52) & 0x7ff) as i32;
        if sexp_bits == 0 || sexp_bits == 0x7ff {
            return None;
        }
        let exp = sexp_bits - 1022 - 54;
        let mant_bits = (sbits & 0x000f_ffff_ffff_ffff) | (1022u64 << 52);
        return Some((f64::from_bits(mant_bits), exp));
    }
    if exp_bits == 0x7ff {
        return None;
    }
    let exp = exp_bits - 1022;
    let mant_bits = (bits & 0x000f_ffff_ffff_ffff) | (1022u64 << 52);
    Some((f64::from_bits(mant_bits), exp))
}

/// Checked exact `ceil(log2(value))`, returning `NOTHING` for `0.0` and `Err` for negative or non-finite values.
pub fn log2_ceil_checked(value: f64) -> Result<Magnitude, ProofError> {
    if !value.is_finite() || value < 0.0 {
        return Err(ProofError::InvalidDomain(
            "log2_ceil requires non-negative finite value",
        ));
    }
    if value == 0.0 {
        return Ok(NOTHING);
    }
    let (mantissa, exponent) = frexp_pos(value).ok_or(ProofError::InvalidDomain(
        "log2_ceil requires non-negative finite value",
    ))?;
    Ok(if mantissa == 0.5 {
        exponent as i64 - 1
    } else {
        exponent as i64
    })
}

/// Exact `ceil(log2(value))`, returning `NOTHING` for `0.0` (caller ensures finite `value`).
pub fn log2_ceil(value: f64) -> Magnitude {
    log2_ceil_checked(value).unwrap_or(NOTHING)
}

/// Checked exact `floor(log2(value))` for strictly positive finite `value`.
pub fn floor_log2_checked(value: f64) -> Result<i64, ProofError> {
    let (_, exponent) = frexp_pos(value)
        .ok_or(ProofError::InvalidDomain("floor_log2 requires positive finite value"))?;
    Ok(exponent as i64 - 1)
}

/// Exact `floor(log2(value))` for positive finite `value`.
pub fn floor_log2(value: f64) -> i64 {
    floor_log2_checked(value).unwrap_or(NOTHING)
}

/// `ceil(log2(n))` for positive integer count `n` (`0` for `n <= 1`).
pub const fn count_log2_ceil(n: u64) -> i64 {
    if n <= 1 {
        0
    } else {
        (64 - (n - 1).leading_zeros()) as i64
    }
}

/// Whether a float of `dtype` bounded by `2^bound` in the reals is finite as computed.
pub const fn within(bound: Option<Magnitude>, dtype: &DtypeInfo) -> bool {
    if !dtype.is_floating {
        return false;
    }
    match bound {
        Some(b) => b == NOTHING || b < dtype.maxexp as i64,
        None => false,
    }
}

/// Clamps `apart` to what `dtype` actually holds.
pub fn held_apart(apart: Apart, dtype: Option<DtypeInfo>) -> Apart {
    let Some(dt) = dtype else {
        return NOWHERE;
    };
    if dt.is_integer || dt.is_bool {
        return Apart {
            floor: None,
            sign: if apart.number { apart.sign } else { 0 },
            number: true,
            finite: apart.finite || dt.is_bool,
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
    }
    if !dt.is_floating || !apart.number {
        return NOWHERE;
    }
    let unit_norm = apart.unit_norm && dt.itemsize >= 2;
    let minexp = dt.minexp as i64;
    let maxexp = dt.maxexp as i64;
    let floor = apart.floor.filter(|&f| f >= minexp && f < maxexp);
    let nonzero_floor = apart.nonzero_floor.filter(|&f| f >= minexp && f < maxexp);
    let dyadic_scale = apart.dyadic_scale && dt == DtypeInfo::F32;
    Apart {
        floor,
        sign: apart.sign,
        number: apart.number,
        finite: apart.finite,
        unit_norm,
        dyadic_scale,
        nonzero_floor,
    }
}

/// `Apart` for a declared real interval `(low, high)` or scalar bound.
pub fn declared_interval_apart(low: f64, high: f64) -> Apart {
    let nearest = if low > 0.0 {
        low
    } else if high < 0.0 {
        -high
    } else {
        0.0
    };
    let floor = if nearest > 0.0 && nearest.is_finite() {
        Some(floor_log2(nearest))
    } else {
        None
    };
    let sign = if low >= 0.0 {
        1
    } else if high <= 0.0 {
        -1
    } else {
        0
    };
    Apart {
        floor,
        sign,
        number: true,
        finite: low.is_finite() && high.is_finite(),
        unit_norm: false,
        dyadic_scale: false,
        nonzero_floor: None,
    }
}

/// `Apart` for a constant host float slice (along with whether it is a 0-d float32 scalar).
pub fn constant_float_apart(values: &[f64], is_scalar_f32: bool) -> Apart {
    if values.is_empty() {
        return NOWHERE;
    }
    let mut all_nonneg = true;
    let mut all_nonpos = true;
    let mut all_finite = true;
    let mut least = f64::INFINITY;
    for &v in values {
        if v.is_nan() {
            return NOWHERE;
        }
        if !v.is_finite() {
            all_finite = false;
        }
        if v < 0.0 {
            all_nonneg = false;
        }
        if v > 0.0 {
            all_nonpos = false;
        }
        let abs_v = v.abs();
        if abs_v < least {
            least = abs_v;
        }
    }
    let sign = if all_nonneg {
        1
    } else if all_nonpos {
        -1
    } else {
        0
    };
    let dyadic_scale = if is_scalar_f32 && values.len() == 1 {
        if let Some((frac, exp)) = frexp_pos(values[0]) {
            frac == 0.5 && (-100..=100).contains(&(exp - 1))
        } else {
            false
        }
    } else {
        false
    };
    let floor = floor_log2_checked(least).ok();
    Apart {
        floor,
        sign,
        number: true,
        finite: all_finite,
        unit_norm: false,
        dyadic_scale,
        nonzero_floor: None,
    }
}

/// Whether `(bound, held)` lies on `side` (`>= 0` for `1`, `<= 0` for `-1`), honoring exact zero.
pub const fn side_matches(held: Apart, bound: Option<Magnitude>, side: i8) -> bool {
    held.sign == side || (held.number && matches!(bound, Some(NOTHING)))
}

/// Common sign (`1` if all `>= 0`, `-1` if all `<= 0`, else `0`).
pub fn shared_sign_checked(
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
) -> Result<i8, ProofError> {
    if operands.len() != bounds.len() {
        return Err(ProofError::LengthMismatch {
            left: operands.len(),
            right: bounds.len(),
        });
    }
    for op in operands {
        validate_sign(op.sign)?;
    }
    Ok(shared_sign(operands, bounds))
}

/// Common sign (`1` if all `>= 0`, `-1` if all `<= 0`, else `0`).
pub fn shared_sign(operands: &[Apart], bounds: &[Option<Magnitude>]) -> i8 {
    let n = operands.len().min(bounds.len());
    if (0..n).all(|i| side_matches(operands[i], bounds[i], 1)) {
        1
    } else if (0..n).all(|i| side_matches(operands[i], bounds[i], -1)) {
        -1
    } else {
        0
    }
}

/// Whether converting from `given` to `made` preserves every nonpositive value's sign.
pub const fn keeps_sign(given: &DtypeInfo, made: &DtypeInfo) -> bool {
    if made.is_floating {
        made.is_signed && ((given.is_floating && given.is_signed) || (given.is_integer && given.is_signed))
    } else {
        given.is_integer
            && given.is_signed
            && made.is_integer
            && made.is_signed
            && made.bits >= given.bits
    }
}

/// `Apart` for maximum (`side = 1`) or minimum (`side = -1`).
pub fn extreme(side: i8, operands: &[Apart], bounds: &[Option<Magnitude>]) -> Apart {
    let n = operands.len().min(bounds.len());
    let ops = &operands[..n];
    let bds = &bounds[..n];
    let sign = if ops
        .iter()
        .zip(bds.iter())
        .any(|(&h, &b)| side_matches(h, b, side))
    {
        side
    } else if ops
        .iter()
        .zip(bds.iter())
        .all(|(&h, &b)| side_matches(h, b, 1))
    {
        1
    } else if ops
        .iter()
        .zip(bds.iter())
        .all(|(&h, &b)| side_matches(h, b, -1))
    {
        -1
    } else {
        0
    };
    let beyond = ops
        .iter()
        .filter(|h| h.sign == side)
        .filter_map(|h| h.floor)
        .max();
    let all_have_floor = !ops.is_empty() && ops.iter().all(|h| h.floor.is_some());
    let least = if all_have_floor {
        ops.iter().filter_map(|h| h.floor).min()
    } else {
        None
    };
    Apart {
        floor: beyond.or(least),
        sign,
        number: !ops.is_empty() && ops.iter().all(|h| h.number),
        finite: !ops.is_empty() && ops.iter().all(|h| h.finite),
        unit_norm: false,
        dyadic_scale: false,
        nonzero_floor: None,
    }
}

/// Checked `Apart` for `max`, `min`, or `clamp(lower, operand, upper)` (panic-free).
pub fn extremes_checked(
    name: &str,
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
) -> Result<Apart, ProofError> {
    if operands.len() != bounds.len() {
        return Err(ProofError::LengthMismatch {
            left: operands.len(),
            right: bounds.len(),
        });
    }
    for op in operands {
        validate_sign(op.sign)?;
    }
    match name {
        "clamp" => {
            if operands.len() != 3 {
                return Err(ProofError::InvalidArity {
                    op: "clamp",
                    expected: 3,
                    got: operands.len(),
                });
            }
            let lower = operands[0];
            let operand = operands[1];
            let upper = operands[2];
            let lb = bounds[0];
            let ob = bounds[1];
            let ub = bounds[2];
            let raised = extreme(1, &[operand, lower], &[ob, lb]);
            let mut clamped = extreme(-1, &[raised, upper], &[None, ub]);
            clamped.finite = clamped.number && lower.finite && upper.finite;
            Ok(clamped)
        }
        "max" => {
            if operands.is_empty() {
                return Err(ProofError::InvalidArity {
                    op: "max",
                    expected: 2,
                    got: 0,
                });
            }
            Ok(extreme(1, operands, bounds))
        }
        "min" => {
            if operands.is_empty() {
                return Err(ProofError::InvalidArity {
                    op: "min",
                    expected: 2,
                    got: 0,
                });
            }
            Ok(extreme(-1, operands, bounds))
        }
        _ => Err(ProofError::InvalidDomain(
            "extremes expects 'max', 'min', or 'clamp'",
        )),
    }
}

/// `Apart` for `max`, `min`, or `clamp(lower, operand, upper)`.
pub fn extremes(name: &str, operands: &[Apart], bounds: &[Option<Magnitude>]) -> Apart {
    extremes_checked(name, operands, bounds).unwrap_or(NOWHERE)
}

/// Bit-exact `2^e` for any IEEE-754 binary64 exponent `e in -1074..=1023` (zero `powif64`
/// libm/LLVM intrinsic, Aeneas/Kani-exact).
#[inline]
const fn pow2_f64(exp: i32) -> f64 {
    if exp >= -1022 {
        f64::from_bits(((exp + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (exp + 1074))
    }
}

/// `Apart` for elementary unary transcendentals and roots.
pub fn transcendental_apart(name: &str, first: Apart, bound: Option<Magnitude>) -> Apart {
    match name {
        "exp" | "exp2" => {
            let floor = match bound {
                Some(b) if first.finite && b <= 6 => {
                    let scale = if name == "exp" {
                        std::f64::consts::LOG2_E
                    } else {
                        1.0
                    };
                    let exp_val = pow2_f64(b.clamp(-1074, 6) as i32) * scale;
                    Some(-(exp_val.floor() as i64 + 2))
                }
                _ => None,
            };
            Apart {
                floor,
                sign: 1,
                number: first.number,
                finite: first.finite || (first.number && first.sign < 0),
                ..NOWHERE
            }
        }
        "sqrt" => {
            let real = first.number && first.sign > 0;
            Apart {
                floor: first.above().map(|a| a.div_euclid(2)),
                sign: 1,
                number: real,
                finite: real && first.finite,
                ..NOWHERE
            }
        }
        "rsqrt" => {
            let real = first.number && first.sign > 0;
            let floor = match bound {
                Some(b) if real && first.finite && b != NOTHING => {
                    let wide = (-(b as i128)).div_euclid(2) - 1;
                    Some(wide.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
                }
                _ => None,
            };
            Apart {
                floor,
                sign: if first.positive() { 1 } else { 0 },
                number: real,
                finite: first.positive(),
                ..NOWHERE
            }
        }
        "logistic" => Apart {
            floor: None,
            sign: 1,
            number: first.number,
            finite: first.number,
            ..NOWHERE
        },
        "log" | "log2" => Apart {
            floor: None,
            sign: 0,
            number: first.number && first.sign > 0,
            finite: first.positive() && first.finite,
            ..NOWHERE
        },
        _ => {
            let nonneg = side_matches(first, bound, 1);
            Apart {
                floor: None,
                sign: if nonneg { 1 } else { 0 },
                number: first.number && nonneg,
                finite: first.finite && nonneg,
                ..NOWHERE
            }
        }
    }
}

/// `Apart` for `square` or `integer_pow(x, y)`.
pub fn power_apart(power: i64, operand: Apart, bound: Option<Magnitude>, dtype: &DtypeInfo) -> Apart {
    if power == 0 {
        return Apart {
            floor: Some(0),
            sign: 1,
            number: true,
            finite: true,
            ..NOWHERE
        };
    }
    let sign = if power.rem_euclid(2) == 0 {
        1
    } else if power > 0 || operand.floor.is_some() {
        normalize_sign(operand.sign)
    } else {
        0
    };
    if power >= 1 {
        return Apart {
            floor: operand.floor.map(|f| power.saturating_mul(f)),
            sign,
            number: operand.number,
            finite: operand.finite,
            ..NOWHERE
        };
    }
    let reach = dtype.maxexp as i128;
    let floor = match bound {
        Some(b) if operand.finite && b != NOTHING => {
            let neg_prod = (-(power as i128)) * (b as i128);
            if neg_prod < reach {
                let prod = (power as i128) * (b as i128);
                Some(prod.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
            } else {
                None
            }
        }
        _ => None,
    };
    Apart {
        floor,
        sign,
        number: operand.number,
        finite: operand.number && operand.floor.is_some(),
        ..NOWHERE
    }
}

/// Checked magnitude bound for floor-dependent float ops (`div`, `sqrt`, `rsqrt`, `log`, `log2`,
/// `pow`, and negative `integer_pow`) — validates lengths and arity before indexing.
pub fn apart_bound_checked(
    name: &str,
    operands: &[Option<Magnitude>],
    apart: &[Apart],
    dtype: &DtypeInfo,
    int_power: Option<i64>,
) -> Result<Option<Magnitude>, ProofError> {
    if operands.len() != apart.len() {
        return Err(ProofError::LengthMismatch {
            left: operands.len(),
            right: apart.len(),
        });
    }
    for op in apart {
        validate_sign(op.sign)?;
    }
    let required_arity = match name {
        "div" | "pow" => 2usize,
        "sqrt" | "rsqrt" | "log" | "log2" | "integer_pow" => 1usize,
        _ => {
            return Err(ProofError::InvalidDomain(
                "apart_bound expects div, pow, sqrt, rsqrt, log, log2, or integer_pow",
            ));
        }
    };
    if operands.len() < required_arity {
        return Err(ProofError::InvalidArity {
            op: match name {
                "div" => "div",
                "pow" => "pow",
                "sqrt" => "sqrt",
                "rsqrt" => "rsqrt",
                "log" => "log",
                "log2" => "log2",
                _ => "integer_pow",
            },
            expected: required_arity,
            got: operands.len(),
        });
    }
    if !dtype.is_floating {
        return Ok(None);
    }
    let upper = operands[0];
    let held = apart[0];
    let above = held.above();
    let res = match name {
        "div" => {
            let Some(floor) = apart[1].floor else {
                return Ok(None);
            };
            let Some(u) = upper else {
                return Ok(None);
            };
            if !held.finite {
                return Ok(None);
            }
            Some(if u == NOTHING {
                NOTHING
            } else {
                u.saturating_sub(floor)
            })
        }
        "sqrt" => {
            let Some(u) = upper else {
                return Ok(None);
            };
            if !held.finite || held.sign <= 0 {
                return Ok(None);
            }
            Some(if u == NOTHING {
                NOTHING
            } else {
                let wide = -((-(u as i128)).div_euclid(2));
                wide.clamp(i64::MIN as i128, i64::MAX as i128) as i64
            })
        }
        "rsqrt" => above.map(|a| {
            let wide = -(a as i128).div_euclid(2) + 1;
            wide.clamp(i64::MIN as i128, i64::MAX as i128) as i64
        }),
        "log" | "log2" => {
            let (Some(a), Some(u)) = (above, upper) else {
                return Ok(None);
            };
            if !held.finite || u == NOTHING {
                return Ok(None);
            }
            let mag = a.saturating_abs().max(u.saturating_abs()).max(1) as f64;
            Some(log2_ceil_checked(mag)?.saturating_add(1))
        }
        "pow" => {
            let (Some(a), Some(u), Some(exp)) = (above, upper, operands[1]) else {
                return Ok(None);
            };
            if !held.finite || !apart[1].finite || u == NOTHING || exp > 6 {
                return Ok(None);
            }
            let factor = pow2_f64(exp.max(-64) as i32);
            let span = a.saturating_abs().max(u.saturating_abs()) as f64;
            let prod = factor * span;
            if !prod.is_finite() {
                return Ok(None);
            }
            Some((prod.ceil() as i64).saturating_add(1))
        }
        _ => {
            let Some(power) = int_power else {
                return Ok(None);
            };
            if power == 0 {
                return Ok(Some(UNIT));
            }
            let Some(floor) = held.floor else {
                return Ok(None);
            };
            let neg_prod = (-(power as i128)) * (floor as i128);
            if neg_prod < dtype.minexp as i128 {
                return Ok(None);
            }
            let prod = (power as i128) * (floor as i128);
            Some(prod.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
        }
    };
    Ok(res)
}

/// Magnitude bound for floor-dependent float ops (`div`, `sqrt`, `rsqrt`, `log`, `log2`, `pow`,
/// and negative `integer_pow`).
pub fn apart_bound(
    name: &str,
    operands: &[Option<Magnitude>],
    apart: &[Apart],
    dtype: &DtypeInfo,
    int_power: Option<i64>,
) -> Option<Magnitude> {
    apart_bound_checked(name, operands, apart, dtype, int_power).unwrap_or(None)
}

/// Intersects sign, floor, finiteness, unit-norm, and magnitude bounds across `concatenate`.
pub fn concat_facts(
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
    dtype: Option<DtypeInfo>,
    keep_unit: bool,
) -> (Option<Magnitude>, Apart) {
    if operands.is_empty() {
        return (None, NOWHERE);
    }
    let sign = shared_sign(operands, bounds);
    let floor = if operands.iter().all(|h| h.floor.is_some()) {
        operands.iter().filter_map(|h| h.floor).min()
    } else {
        None
    };
    let bound = if bounds.iter().all(|b| b.is_some()) {
        bounds.iter().filter_map(|&b| b).max()
    } else {
        None
    };
    let finite = operands.iter().all(|h| h.finite)
        && match dtype {
            Some(dt) if dt.is_floating => within(bound, &dt),
            _ => true,
        };
    let unit_norm = keep_unit && operands.iter().all(|h| h.unit_norm);
    let proved = held_apart(
        Apart {
            floor,
            sign,
            number: operands.iter().all(|h| h.number),
            finite,
            unit_norm,
            dyadic_scale: false,
            nonzero_floor: None,
        },
        dtype,
    );
    (if proved.finite { bound } else { None }, proved)
}

/// Checked `reshape_kept` validating `kept.len() == in_shape.len()` and non-negative shapes.
pub fn reshape_kept_checked(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
) -> Result<Option<Vec<Option<usize>>>, ProofError> {
    if kept.len() != in_shape.len() {
        return Err(ProofError::InvalidShape(
            "reshape_kept requires kept.len() == in_shape.len()",
        ));
    }
    if in_shape.iter().any(|&d| d < 0) || out_shape.iter().any(|&d| d < 0) {
        return Err(ProofError::InvalidShape(
            "reshape_kept requires non-negative shape extents",
        ));
    }
    let in_non1: Vec<(usize, i64)> = in_shape
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, s)| s != 1)
        .collect();
    let out_non1: Vec<(usize, i64)> = out_shape
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, s)| s != 1)
        .collect();
    if in_non1.len() != out_non1.len()
        || in_non1
            .iter()
            .zip(out_non1.iter())
            .any(|((_, a), (_, b))| a != b)
    {
        return Ok(None);
    }
    let mut mapped = vec![None; out_shape.len()];
    for ((in_ax, _), (out_ax, _)) in in_non1.into_iter().zip(out_non1.into_iter()) {
        mapped[out_ax] = kept[in_ax];
    }
    Ok(Some(mapped))
}

/// Propagates tracked source axes across a reshape that only inserts or drops size-1 axes.
pub fn reshape_kept(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
) -> Option<Vec<Option<usize>>> {
    reshape_kept_checked(kept, in_shape, out_shape).ok().flatten()
}

/// Checked `broadcast_kept` validating lengths, non-negative shapes, bounds, and distinct target dims.
pub fn broadcast_kept_checked(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
    dims: &[usize],
) -> Result<Vec<Option<usize>>, ProofError> {
    if kept.len() != in_shape.len() || dims.len() != in_shape.len() {
        return Err(ProofError::InvalidBroadcastDims(
            "broadcast_kept requires kept.len() == in_shape.len() == dims.len()",
        ));
    }
    if in_shape.iter().any(|&d| d < 0) || out_shape.iter().any(|&d| d < 0) {
        return Err(ProofError::InvalidShape(
            "broadcast_kept requires non-negative shape extents",
        ));
    }
    let mut seen = vec![false; out_shape.len()];
    let mut mapped = vec![None; out_shape.len()];
    for (in_ax, &out_ax) in dims.iter().enumerate() {
        if out_ax >= out_shape.len() {
            return Err(ProofError::InvalidBroadcastDims(
                "broadcast dimension index out of range for out_shape",
            ));
        }
        if seen[out_ax] {
            return Err(ProofError::InvalidBroadcastDims(
                "duplicate output axis in broadcast dimensions",
            ));
        }
        seen[out_ax] = true;
        if in_shape[in_ax] == out_shape[out_ax] {
            mapped[out_ax] = kept[in_ax];
        }
    }
    Ok(mapped)
}

/// Propagates tracked source axes across `broadcast_in_dim`.
pub fn broadcast_kept(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
    dims: &[usize],
) -> Vec<Option<usize>> {
    broadcast_kept_checked(kept, in_shape, out_shape, dims)
        .unwrap_or_else(|_| vec![None; out_shape.len()])
}

/// Whether `kept` aligns 1-to-1 with every non-reduced axis and reduces at least one axis.
pub fn aligned_unit_axes(kept: &[Option<usize>], rank: usize) -> bool {
    if kept.len() != rank {
        return false;
    }
    let mut has_reduced = false;
    let mut axis = 0usize;
    while axis < rank {
        match kept[axis] {
            None => has_reduced = true,
            Some(a) if a == axis => {}
            Some(_) => return false,
        }
        axis += 1;
    }
    has_reduced
}

fn move_kept_checked(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
    broadcast_dims: Option<&[usize]>,
) -> Result<Option<Vec<Option<usize>>>, ProofError> {
    match broadcast_dims {
        Some(dims) => Ok(Some(broadcast_kept_checked(kept, in_shape, out_shape, dims)?)),
        None => reshape_kept_checked(kept, in_shape, out_shape),
    }
}

/// Sound transfer for `select_n(ne(u - v, u - v), false_val, true_val)` where `true_val` is
/// `u`, `v`, or `u + v`.
///
/// `u - v` is provably never NaN ONLY when BOTH `u` and `v` are proven numbers AND cannot be
/// matching infinities (at least one is bounded finite, or their signs are strictly opposite).
/// Otherwise the guard may fire, so `None` is returned to keep `select_n`'s conservative arm join.
pub fn nan_guard_apart(
    left_apart: Apart,
    left_bound: Option<Magnitude>,
    right_apart: Apart,
    right_bound: Option<Magnitude>,
    false_apart: Apart,
    true_matches_sub_operand_or_sum: bool,
) -> Option<Apart> {
    if !true_matches_sub_operand_or_sum {
        return None;
    }
    if !(left_apart.number && right_apart.number) {
        return None;
    }
    let one_bounded_finite = (left_apart.finite && left_bound.is_some())
        || (right_apart.finite && right_bound.is_some());
    let opposite_signs =
        left_apart.sign != 0 && right_apart.sign != 0 && left_apart.sign != right_apart.sign;
    if !(one_bounded_finite || opposite_signs) {
        return None;
    }
    Some(false_apart)
}

/// Joins an equation's locally proven `(bound, apart)` with an enclosing program's proven entry.
pub fn merge_proven(
    out_dtype: DtypeInfo,
    local_bound: Option<Magnitude>,
    local_apart: Apart,
    ext_bound: Option<Magnitude>,
    ext_raw_apart: Apart,
) -> (Option<Magnitude>, Apart) {
    let ext_apart = held_apart(ext_raw_apart, Some(out_dtype));
    let floor = match (local_apart.floor, ext_apart.floor) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let nonzero_floor = match (local_apart.nonzero_floor, ext_apart.nonzero_floor) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let sign = if local_apart.sign != 0 {
        local_apart.sign
    } else {
        ext_apart.sign
    };
    let merged = held_apart(
        Apart {
            floor,
            sign,
            number: local_apart.number || ext_apart.number,
            finite: local_apart.finite || ext_apart.finite,
            unit_norm: local_apart.unit_norm || ext_apart.unit_norm,
            dyadic_scale: local_apart.dyadic_scale || ext_apart.dyadic_scale,
            nonzero_floor,
        },
        Some(out_dtype),
    );
    let lb = if local_apart.finite { local_bound } else { None };
    let eb = if ext_apart.finite { ext_bound } else { None };
    let best = match (lb, eb) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    (if merged.finite { best } else { None }, merged)
}

fn is_bounded_op(name: &str) -> bool {
    matches!(name, "tanh" | "logistic" | "sin" | "cos" | "erf")
}

fn is_integral_op(name: &str) -> bool {
    matches!(name, "floor" | "ceil" | "round")
}

fn is_bitwise_op(name: &str) -> bool {
    matches!(name, "and" | "or" | "xor" | "not")
}

fn is_comparison_op(name: &str) -> bool {
    matches!(name, "lt" | "le" | "eq" | "ne" | "ge" | "gt")
}

fn is_apart_bounded_op(name: &str) -> bool {
    matches!(name, "div" | "sqrt" | "rsqrt" | "log" | "log2" | "pow")
}

fn keeps_magnitude_op(name: &str) -> bool {
    matches!(
        name,
        "neg"
            | "abs"
            | "broadcast_in_dim"
            | "reshape"
            | "transpose"
            | "squeeze"
            | "reduce_max"
            | "reduce_min"
            | "convert_element_type"
    )
}

fn keeps_sign_op(name: &str) -> bool {
    matches!(
        name,
        "broadcast_in_dim"
            | "reshape"
            | "transpose"
            | "squeeze"
            | "reduce_max"
            | "reduce_min"
            | "convert_element_type"
    )
}

/// Optional NaN-guard subtraction metadata for `select_n(ne(u - v, u - v), false_val, true_val)`.
#[derive(Debug, Clone, Copy)]
pub struct NanGuardContext {
    pub left_apart: Apart,
    pub left_bound: Option<Magnitude>,
    pub right_apart: Apart,
    pub right_bound: Option<Magnitude>,
    pub true_matches_sub_operand_or_sum: bool,
}

/// Native Rust non-language equation fact transfer (`Slice`, `DynamicSlice`, `StopGradient`,
/// `Concatenate`), taking a closed `NonLangProofOp` tag classified strictly by `jax.lax`
/// primitive identity (never by arbitrary string name).
pub fn transfer_nonlang_proof(
    op: NonLangProofOp,
    out_dtype: Option<DtypeInfo>,
    out_rank: usize,
    concat_dim: Option<usize>,
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
) -> Result<(Option<Magnitude>, Apart), ProofError> {
    if operands.len() != bounds.len() {
        return Err(ProofError::LengthMismatch {
            left: operands.len(),
            right: bounds.len(),
        });
    }
    for operand in operands {
        validate_sign(operand.sign)?;
    }
    match op {
        NonLangProofOp::Slice | NonLangProofOp::DynamicSlice | NonLangProofOp::StopGradient => {
            if operands.is_empty() {
                return Err(ProofError::InvalidArity {
                    op: match op {
                        NonLangProofOp::Slice => "slice",
                        NonLangProofOp::DynamicSlice => "dynamic_slice",
                        NonLangProofOp::StopGradient => "stop_gradient",
                        NonLangProofOp::Concatenate => "concatenate",
                    },
                    expected: 1,
                    got: 0,
                });
            }
            Ok((bounds[0], operands[0]))
        }
        NonLangProofOp::Concatenate => {
            if out_dtype.is_none_or(|dt| dt.is_opaque()) {
                return Ok((None, NOWHERE));
            }
            let keep_unit = out_rank > 0 && concat_dim != Some(out_rank - 1);
            Ok(concat_facts(operands, bounds, out_dtype, keep_unit))
        }
    }
}

/// Complete native Rust equation proof transfer (`(bound, apart)`), replacing Python
/// `_prove_equation`, `_bounded`, `_real_bound`, `_apart`, and `_float_apart`.
#[allow(clippy::too_many_arguments)]
pub fn transfer_equation_proof(
    name: &str,
    out_dtype: DtypeInfo,
    src_dtype: Option<DtypeInfo>,
    any_complex_input: bool,
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
    reduced_count: Option<u64>,
    int_power: Option<i64>,
    dot_contracted_len: Option<u64>,
    dot_slack: Option<i64>,
) -> Result<(Option<Magnitude>, Apart), ProofError> {
    if operands.len() != bounds.len() {
        return Err(ProofError::LengthMismatch {
            left: operands.len(),
            right: bounds.len(),
        });
    }
    for op in operands {
        validate_sign(op.sign)?;
    }
    if out_dtype.is_opaque() {
        return Ok((None, NOWHERE));
    }

    // 1. Magnitude bound (`_prove_equation`'s exp-of-nonpositive shortcut + `_bounded` + `_real_bound`).
    let exponentiated = matches!(name, "exp" | "exp2") && !operands.is_empty() && operands[0].sign < 0;
    let bound = if exponentiated {
        Some(UNIT + 1)
    } else if out_dtype.is_bool {
        Some(UNIT)
    } else {
        let real_bound = compute_real_bound(
            name,
            out_dtype,
            !any_complex_input,
            operands,
            bounds,
            reduced_count,
            int_power,
            dot_contracted_len,
            dot_slack,
        )?;
        if out_dtype.is_integer {
            let full = out_dtype.integer_range();
            let from_unsigned = src_dtype.is_some_and(|dt| dt.is_integer && !dt.is_signed);
            let wraps = !out_dtype.is_signed
                && (matches!(name, "neg" | "sub")
                    || (name == "convert_element_type" && !from_unsigned));
            if is_bitwise_op(name) || wraps {
                Some(full)
            } else {
                real_bound.map(|r| r.min(full))
            }
        } else {
            real_bound
        }
    };

    // 2. Apart fact (`_apart` + `_float_apart`).
    let proved = if !out_dtype.is_floating {
        let kept = keeps_sign_op(name)
            && !operands.is_empty()
            && (name != "convert_element_type"
                || src_dtype.is_some_and(|src| keeps_sign(&src, &out_dtype)))
            && !(name.starts_with("reduce_") && reduced_count.unwrap_or(0) < 1);
        let all_finite = operands.iter().all(|h| h.finite);
        let mut base = if kept { operands[0] } else { WHOLE };
        base.finite = all_finite;
        held_apart(base, Some(out_dtype))
    } else if operands.is_empty() {
        NOWHERE
    } else {
        let raw = compute_float_apart(
            name,
            out_dtype,
            src_dtype,
            operands,
            bounds,
            reduced_count,
            int_power,
        )?;
        let preserves_finiteness = matches!(
            name,
            "neg"
                | "abs"
                | "broadcast_in_dim"
                | "reshape"
                | "transpose"
                | "squeeze"
                | "reduce_max"
                | "reduce_min"
                | "max"
                | "min"
                | "clamp"
                | "select_n"
        ) || (name == "convert_element_type"
            && src_dtype.is_some_and(|src| {
                src.is_floating
                    && (src.maxexp < out_dtype.maxexp
                        || (src.maxexp == out_dtype.maxexp && src.nmant <= out_dtype.nmant))
            }));
        let finite = raw.finite && (within(bound, &out_dtype) || preserves_finiteness);
        let dyadic_scale = (name == "broadcast_in_dim" && operands[0].dyadic_scale)
            || (name == "select_n"
                && operands.len() > 1
                && operands[1..].iter().all(|h| h.dyadic_scale));
        let updated = Apart {
            number: raw.number || finite,
            finite,
            dyadic_scale,
            ..raw
        };
        held_apart(updated, Some(out_dtype))
    };

    Ok((if proved.finite { bound } else { None }, proved))
}

/// Deep equation proof refinement replacing Python `_deep_refine` + `_nan_guard_apart`,
/// dispatched on closed `RefineProofOp` tags classified by `jax.lax` primitive identity.
#[allow(clippy::too_many_arguments)]
pub fn refine_equation_proof(
    op: RefineProofOp,
    out_dtype: Option<DtypeInfo>,
    src_apart: Option<Apart>,
    select_false_apart: Option<Apart>,
    bound: Option<Magnitude>,
    mut proved: Apart,
    nan_guard: Option<NanGuardContext>,
    src_is_logistic: bool,
) -> (Option<Magnitude>, Apart) {
    if op == RefineProofOp::ConvertElementType
        && proved.finite
        && src_apart.is_some_and(|a| a.unit_norm)
        && out_dtype.is_some_and(|dt| dt.is_floating && dt.itemsize >= 2)
    {
        proved.unit_norm = true;
    }
    if op == RefineProofOp::SelectN
        && let (Some(false_apart), Some(ng)) = (select_false_apart, nan_guard)
        && let Some(guarded) = nan_guard_apart(
            ng.left_apart,
            ng.left_bound,
            ng.right_apart,
            ng.right_bound,
            false_apart,
            ng.true_matches_sub_operand_or_sum,
        )
    {
        proved = if out_dtype.is_some() {
            held_apart(guarded, out_dtype)
        } else {
            guarded
        };
    }
    if op == RefineProofOp::Log && src_is_logistic {
        proved.sign = -1;
    }
    (bound, proved)
}

#[allow(clippy::too_many_arguments)]
fn compute_real_bound(
    name: &str,
    out_dtype: DtypeInfo,
    is_real: bool,
    apart: &[Apart],
    operands: &[Option<Magnitude>],
    reduced_count: Option<u64>,
    int_power: Option<i64>,
    dot_contracted_len: Option<u64>,
    dot_slack: Option<i64>,
) -> Result<Option<Magnitude>, ProofError> {
    if is_bitwise_op(name) {
        return Ok(None);
    }
    if is_comparison_op(name) || matches!(name, "is_finite" | "sign") {
        return Ok(Some(UNIT));
    }
    if is_bounded_op(name) && is_real {
        return Ok(Some(UNIT + 1));
    }
    if is_apart_bounded_op(name)
        || (name == "integer_pow" && int_power.is_some_and(|p| p < 1))
    {
        return if is_real {
            apart_bound_checked(name, operands, apart, &out_dtype, int_power)
        } else {
            Ok(None)
        };
    }
    if name == "clamp" {
        if operands.len() != 3 {
            return Err(ProofError::InvalidArity {
                op: "clamp",
                expected: 3,
                got: operands.len(),
            });
        }
        return Ok(match (operands[0], operands[2]) {
            (Some(lo), Some(hi)) => Some(lo.max(hi)),
            _ => None,
        });
    }
    if name == "select_n" {
        if operands.len() < 2 {
            return Ok(None);
        }
        let cases = &operands[1..];
        let mut max_b: Option<Magnitude> = None;
        for &c in cases {
            let Some(v) = c else {
                return Ok(None);
            };
            max_b = Some(match max_b {
                Some(m) => m.max(v),
                None => v,
            });
        }
        return Ok(max_b);
    }
    if operands.is_empty() || operands.iter().any(Option::is_none) {
        return Ok(None);
    }
    let given: Vec<Magnitude> = operands.iter().filter_map(|&b| b).collect();
    match name {
        "add" | "sub" => {
            let m = given.iter().copied().max().unwrap_or(NOTHING);
            Ok(Some(m.saturating_add(1)))
        }
        "mul" => {
            if given.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: "mul",
                    expected: 2,
                    got: given.len(),
                });
            }
            Ok(Some(given[0].saturating_add(given[1])))
        }
        "max" | "min" => {
            let losing: i8 = if name == "min" { 1 } else { -1 };
            let mut best = given.iter().copied().max().unwrap_or(NOTHING);
            if given.len() == 2 {
                for at in 0..2 {
                    if apart[at].sign == losing {
                        best = best.min(given[1 - at]);
                    }
                }
            }
            Ok(Some(best))
        }
        "reduce_max" | "reduce_min" => {
            if reduced_count.unwrap_or(0) < 1 {
                Ok(None)
            } else {
                Ok(Some(given[0]))
            }
        }
        n if keeps_magnitude_op(n) => Ok(Some(given[0])),
        n if is_integral_op(n) => Ok(Some(given[0].max(UNIT))),
        "square" => Ok(Some(given[0].saturating_mul(2))),
        "integer_pow" => {
            if let Some(p) = int_power
                && p >= 1
            {
                Ok(Some(p.saturating_mul(given[0])))
            } else {
                Ok(None)
            }
        }
        "exp" | "exp2" => {
            if given[0] <= 6 {
                let scale = if name == "exp" {
                    std::f64::consts::LOG2_E
                } else {
                    1.0
                };
                let exp_val = pow2_f64(given[0].clamp(-1074, 6) as i32) * scale;
                Ok(Some((exp_val.floor() as i64).saturating_add(1)))
            } else {
                Ok(None)
            }
        }
        "log1p" => {
            if side_matches(apart[0], Some(given[0]), 1) {
                Ok(Some(if given[0] == NOTHING {
                    NOTHING
                } else {
                    given[0].saturating_add(1)
                }))
            } else {
                Ok(None)
            }
        }
        "reduce_sum" => {
            let n = reduced_count.unwrap_or(1);
            Ok(Some(given[0].saturating_add(count_log2_ceil(n))))
        }
        "dot_general" => {
            if given.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: "dot_general",
                    expected: 2,
                    got: given.len(),
                });
            }
            let (Some(clen), Some(slack)) = (dot_contracted_len, dot_slack) else {
                return Ok(None);
            };
            Ok(Some(
                given[0]
                    .saturating_add(given[1])
                    .saturating_add(count_log2_ceil(clen))
                    .saturating_add(slack),
            ))
        }
        _ => Ok(None),
    }
}

fn compute_float_apart(
    name: &str,
    out_dtype: DtypeInfo,
    src_dtype: Option<DtypeInfo>,
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
    reduced_count: Option<u64>,
    int_power: Option<i64>,
) -> Result<Apart, ProofError> {
    let first = operands[0];
    let numbers = operands.iter().all(|h| h.number);
    let finite = operands.iter().all(|h| h.finite);
    let all_floors = operands.iter().all(|h| h.floor.is_some());
    match name {
        "add" | "sub" => {
            if operands.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: if name == "add" { "add" } else { "sub" },
                    expected: 2,
                    got: operands.len(),
                });
            }
            let shifted = if name == "add" {
                [operands[0], operands[1]]
            } else {
                let mut rhs = operands[1];
                rhs.sign = -normalize_sign(rhs.sign);
                [operands[0], rhs]
            };
            let sign = shared_sign(&shifted, &bounds[..2]);
            let floor = if sign != 0 {
                operands[..2].iter().filter_map(|h| h.floor).max()
            } else {
                None
            };
            Ok(Apart {
                floor,
                sign,
                number: numbers && (finite || sign != 0),
                finite,
                ..NOWHERE
            })
        }
        "mul" => {
            let floor = if all_floors {
                Some(
                    operands
                        .iter()
                        .filter_map(|h| h.floor)
                        .fold(0i64, i64::saturating_add),
                )
            } else {
                None
            };
            let sign = operands
                .iter()
                .fold(1i8, |acc, h| acc * normalize_sign(h.sign));
            Ok(Apart {
                floor,
                sign,
                number: numbers && (finite || all_floors),
                finite,
                ..NOWHERE
            })
        }
        "div" => {
            if operands.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: "div",
                    expected: 2,
                    got: operands.len(),
                });
            }
            let (dividend, divisor) = (operands[0], operands[1]);
            let apart = divisor.floor.is_some();
            let floor = match (dividend.floor, bounds[1]) {
                (Some(f0), Some(b1)) if divisor.finite && b1 != NOTHING => {
                    Some(f0.saturating_sub(b1))
                }
                _ => None,
            };
            Ok(Apart {
                floor,
                sign: if apart {
                    normalize_sign(dividend.sign) * normalize_sign(divisor.sign)
                } else {
                    0
                },
                number: numbers
                    && (apart || dividend.floor.is_some())
                    && (dividend.finite || divisor.finite),
                finite: dividend.finite && divisor.number && apart,
                ..NOWHERE
            })
        }
        "pow" => {
            if operands.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: "pow",
                    expected: 2,
                    got: operands.len(),
                });
            }
            let (base, exponent) = (operands[0], operands[1]);
            let held = base.positive() && base.finite && exponent.finite;
            Ok(Apart {
                floor: None,
                sign: if base.positive() { 1 } else { 0 },
                number: held,
                finite: held,
                ..NOWHERE
            })
        }
        "max" | "min" | "clamp" => extremes_checked(name, operands, bounds),
        "select_n" => {
            if operands.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: "select_n",
                    expected: 2,
                    got: operands.len(),
                });
            }
            let cases = &operands[1..];
            let case_bounds = &bounds[1..];
            let floor = if cases.iter().all(|h| h.floor.is_some()) {
                cases.iter().filter_map(|h| h.floor).min()
            } else {
                None
            };
            let mut nz_count = 0usize;
            let mut nz_found = 0usize;
            let mut nz_min: Option<Magnitude> = None;
            for (&h, &b) in cases.iter().zip(case_bounds.iter()) {
                if b != Some(NOTHING) {
                    nz_count += 1;
                    if let Some(f) = h.floor.or(h.nonzero_floor) {
                        nz_found += 1;
                        nz_min = Some(match nz_min {
                            Some(cur) => cur.min(f),
                            None => f,
                        });
                    }
                }
            }
            let nonzero_floor = if nz_found == nz_count { nz_min } else { None };
            Ok(Apart {
                floor,
                sign: shared_sign(cases, case_bounds),
                number: cases.iter().all(|h| h.number),
                finite: cases.iter().all(|h| h.finite),
                unit_norm: false,
                dyadic_scale: false,
                nonzero_floor,
            })
        }
        "neg" => Ok(Apart {
            sign: -normalize_sign(first.sign),
            ..first
        }),
        "sign" => Ok(Apart {
            floor: if first.floor.is_some() { Some(0) } else { None },
            sign: first.sign,
            number: first.number,
            finite: first.number,
            ..NOWHERE
        }),
        "abs" => Ok(Apart { sign: 1, ..first }),
        "square" => Ok(power_apart(2, first, bounds[0], &out_dtype)),
        "integer_pow" => {
            let p = int_power.ok_or(ProofError::InvalidDomain(
                "integer_pow requires int_power parameter",
            ))?;
            Ok(power_apart(p, first, bounds[0], &out_dtype))
        }
        "exp" | "exp2" | "sqrt" | "rsqrt" | "logistic" | "log" | "log2" | "log1p" => {
            Ok(transcendental_apart(name, first, bounds[0]))
        }
        "dot_general" => Ok(Apart {
            floor: None,
            sign: 0,
            number: false,
            finite,
            ..NOWHERE
        }),
        n if is_bounded_op(n) => {
            let held = if matches!(n, "tanh" | "erf") {
                first.number
            } else {
                first.finite
            };
            Ok(Apart {
                floor: None,
                sign: 0,
                number: held,
                finite: held,
                ..NOWHERE
            })
        }
        n if is_integral_op(n) => Ok(Apart {
            floor: None,
            sign: 0,
            number: first.number,
            finite: first.finite,
            ..NOWHERE
        }),
        n if keeps_sign_op(n) => {
            if n.starts_with("reduce_") && reduced_count.unwrap_or(0) < 1 {
                return Ok(NOWHERE);
            }
            if n == "convert_element_type"
                && !src_dtype.is_some_and(|src| keeps_sign(&src, &out_dtype))
            {
                return Ok(Apart {
                    floor: None,
                    sign: 0,
                    unit_norm: false,
                    ..first
                });
            }
            let src_floating = src_dtype.is_some_and(|src| src.is_floating);
            Ok(if src_floating {
                Apart {
                    unit_norm: false,
                    ..first
                }
            } else {
                Apart {
                    floor: None,
                    unit_norm: false,
                    ..first
                }
            })
        }
        "reduce_sum" => {
            if reduced_count.unwrap_or(0) < 1 {
                return Ok(WHOLE);
            }
            Ok(Apart {
                floor: if first.sign != 0 { first.floor } else { None },
                sign: first.sign,
                number: first.number && first.sign != 0,
                finite: first.finite,
                ..NOWHERE
            })
        }
        _ => Ok(NOWHERE),
    }
}

fn contains_axis(axes: &[usize], axis: usize) -> bool {
    for &ax in axes {
        if ax == axis {
            return true;
        }
    }
    false
}

fn is_axis_subset(sub: &[usize], sup: &[usize]) -> bool {
    for &ax in sub {
        if !contains_axis(sup, ax) {
            return false;
        }
    }
    true
}

fn ensure_slot<T: Clone>(slots: &mut Vec<Option<T>>, idx: usize) -> Result<(), ProofError> {
    let needed = idx.checked_add(1).ok_or(ProofError::ArithmeticOverflow)?;
    if needed > slots.len() {
        slots
            .try_reserve(needed - slots.len())
            .map_err(|_| ProofError::ArithmeticOverflow)?;
        slots.resize(needed, None);
    }
    Ok(())
}

fn validate_axes(in_rank: usize, axes: &[usize]) -> Result<(), ProofError> {
    for &ax in axes {
        if ax >= in_rank {
            return Err(ProofError::InvalidShape("reduction axis out of range for rank"));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeptRef {
    Inline { axes: [Option<usize>; 8], len: u8 },
    Spill { start: usize, len: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SqSumEntry {
    root: usize,
    kept: KeptRef,
    floored: bool,
    minexp: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NormEntry {
    root: usize,
    kept: KeptRef,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SoftmaxMaxEntry {
    root: usize,
    kept: Vec<Option<usize>>,
}

/// Verified L2-norm denominator tracker (`sum(x^2, axes) + eps`, `eps > 0`) using dense
/// SSA-var-indexed tables and inline stack-allocated kept-axis arrays for rank <= 8 (with
/// automatic spill pool for rank > 8; pure safe sequential Rust, Aeneas-extractable).
#[derive(Debug, Clone, Default)]
pub struct NormTrack {
    origin: Vec<Option<usize>>,
    squared: Vec<Option<(usize, i64)>>,
    sq_sum: Vec<Option<SqSumEntry>>,
    inv_norm: Vec<Option<NormEntry>>,
    pos_norm: Vec<Option<NormEntry>>,
    kept_pool: Vec<Option<usize>>,
}

fn slices_eq_i64(a: &[i64], b: &[i64]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0usize;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn broadcast_kept_inline(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
    dims: &[usize],
    out: &mut [Option<usize>; 8],
) -> Result<(), ProofError> {
    let out_rank = out_shape.len();
    if kept.len() != in_shape.len() || dims.len() != in_shape.len() {
        return Err(ProofError::InvalidBroadcastDims(
            "broadcast_kept requires kept.len() == in_shape.len() == dims.len()",
        ));
    }
    let mut i = 0usize;
    while i < in_shape.len() {
        if in_shape[i] < 0 {
            return Err(ProofError::InvalidShape(
                "broadcast_kept requires non-negative shape extents",
            ));
        }
        i += 1;
    }
    let mut j = 0usize;
    while j < out_rank {
        if out_shape[j] < 0 {
            return Err(ProofError::InvalidShape(
                "broadcast_kept requires non-negative shape extents",
            ));
        }
        out[j] = None;
        j += 1;
    }
    let mut seen = [false; 8];
    let mut in_ax = 0usize;
    while in_ax < dims.len() {
        let out_ax = dims[in_ax];
        if out_ax >= out_rank {
            return Err(ProofError::InvalidBroadcastDims(
                "broadcast dimension index out of range for out_shape",
            ));
        }
        if seen[out_ax] {
            return Err(ProofError::InvalidBroadcastDims(
                "duplicate output axis in broadcast dimensions",
            ));
        }
        seen[out_ax] = true;
        if in_shape[in_ax] == out_shape[out_ax] {
            out[out_ax] = kept[in_ax];
        }
        in_ax += 1;
    }
    Ok(())
}

impl NormTrack {
    /// Pre-sizes all SSA-var tables for `num_vars` slots so repeated provenance recording avoids
    /// incremental reallocation.
    pub fn with_capacity(num_vars: usize) -> Self {
        Self {
            origin: vec![None; num_vars],
            squared: vec![None; num_vars],
            sq_sum: vec![None; num_vars],
            inv_norm: vec![None; num_vars],
            pos_norm: vec![None; num_vars],
            kept_pool: Vec::new(),
        }
    }

    fn canon(&self, var: usize) -> usize {
        if let Some(Some(root)) = self.origin.get(var) {
            *root
        } else {
            var
        }
    }

    fn kept_slice<'a>(&'a self, kept: &'a KeptRef) -> &'a [Option<usize>] {
        match kept {
            KeptRef::Inline { axes, len } => &axes[..(*len as usize)],
            KeptRef::Spill { start, len } => &self.kept_pool[*start..*start + *len],
        }
    }

    fn store_kept(&mut self, slice: &[Option<usize>]) -> KeptRef {
        if slice.len() <= 8 {
            let mut axes = [None; 8];
            let mut i = 0usize;
            while i < slice.len() {
                axes[i] = slice[i];
                i += 1;
            }
            KeptRef::Inline {
                axes,
                len: slice.len() as u8,
            }
        } else {
            let start = self.kept_pool.len();
            self.kept_pool.extend_from_slice(slice);
            KeptRef::Spill {
                start,
                len: slice.len(),
            }
        }
    }

    fn copy_kept_from(&mut self, src: &Self, kept: KeptRef) -> KeptRef {
        match kept {
            KeptRef::Inline { .. } => kept,
            KeptRef::Spill { start, len } => {
                let dst_start = self.kept_pool.len();
                self.kept_pool
                    .extend_from_slice(&src.kept_pool[start..start + len]);
                KeptRef::Spill {
                    start: dst_start,
                    len,
                }
            }
        }
    }

    fn move_kept_ref(
        &mut self,
        kept: KeptRef,
        in_shape: &[i64],
        out_shape: &[i64],
        broadcast_dims: Option<&[usize]>,
    ) -> Result<Option<KeptRef>, ProofError> {
        let kept_len = match kept {
            KeptRef::Inline { len, .. } => len as usize,
            KeptRef::Spill { len, .. } => len,
        };
        if kept_len != in_shape.len() {
            return Ok(None);
        }
        if let Some(dims) = broadcast_dims
            && out_shape.len() <= 8
        {
            let mut buf = [None; 8];
            let src_slice: &[Option<usize>] = match &kept {
                KeptRef::Inline { axes, len } => &axes[..(*len as usize)],
                KeptRef::Spill { start, len } => &self.kept_pool[*start..*start + *len],
            };
            broadcast_kept_inline(src_slice, in_shape, out_shape, dims, &mut buf)?;
            return Ok(Some(KeptRef::Inline {
                axes: buf,
                len: out_shape.len() as u8,
            }));
        }
        let moved = {
            let src_slice = self.kept_slice(&kept);
            move_kept_checked(src_slice, in_shape, out_shape, broadcast_dims)?
        };
        Ok(moved.map(|v| self.store_kept(&v)))
    }

    pub fn record_lossless_cast(&mut self, src: usize, out: usize) -> Result<(), ProofError> {
        let root = self.canon(src);
        ensure_slot(&mut self.origin, out)?;
        self.origin[out] = Some(root);
        if let Some(Some(entry)) = self.sq_sum.get(src).copied() {
            ensure_slot(&mut self.sq_sum, out)?;
            self.sq_sum[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.inv_norm.get(src).copied() {
            ensure_slot(&mut self.inv_norm, out)?;
            self.inv_norm[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.pos_norm.get(src).copied() {
            ensure_slot(&mut self.pos_norm, out)?;
            self.pos_norm[out] = Some(entry);
        }
        Ok(())
    }

    pub fn record_square(
        &mut self,
        src: usize,
        out: usize,
        minexp: i64,
        src_finite: bool,
    ) -> Result<(), ProofError> {
        if !src_finite {
            return Ok(());
        }
        let root = self.canon(src);
        ensure_slot(&mut self.squared, out)?;
        self.squared[out] = Some((root, minexp));
        Ok(())
    }

    pub fn record_reduce_sum(
        &mut self,
        src: usize,
        out: usize,
        in_rank: usize,
        axes: &[usize],
        out_minexp: i64,
    ) -> Result<(), ProofError> {
        validate_axes(in_rank, axes)?;
        if let Some(Some((root, sq_minexp))) = self.squared.get(src).copied() {
            let kept = if in_rank <= 8 {
                let mut buf = [None; 8];
                let mut kept_len = 0usize;
                let mut ax = 0usize;
                while ax < in_rank {
                    if !contains_axis(axes, ax) {
                        buf[kept_len] = Some(ax);
                        kept_len += 1;
                    }
                    ax += 1;
                }
                KeptRef::Inline {
                    axes: buf,
                    len: kept_len as u8,
                }
            } else {
                let start = self.kept_pool.len();
                let mut kept_len = 0usize;
                for ax in 0..in_rank {
                    if !contains_axis(axes, ax) {
                        self.kept_pool.push(Some(ax));
                        kept_len += 1;
                    }
                }
                KeptRef::Spill {
                    start,
                    len: kept_len,
                }
            };
            ensure_slot(&mut self.sq_sum, out)?;
            self.sq_sum[out] = Some(SqSumEntry {
                root,
                kept,
                floored: false,
                minexp: if sq_minexp > out_minexp {
                    sq_minexp
                } else {
                    out_minexp
                },
            });
        }
        Ok(())
    }

    pub fn propagate_layout(
        &mut self,
        src: usize,
        out: usize,
        in_shape: &[i64],
        out_shape: &[i64],
        broadcast_dims: Option<&[usize]>,
    ) -> Result<(), ProofError> {
        if in_shape.iter().any(|&d| d < 0) || out_shape.iter().any(|&d| d < 0) {
            return Err(ProofError::InvalidShape("negative shape extent"));
        }
        if let Some(dims) = broadcast_dims {
            if dims.len() != in_shape.len() {
                return Err(ProofError::InvalidBroadcastDims(
                    "broadcast_dims length must match in_shape",
                ));
            }
            for &ax in dims {
                if ax >= out_shape.len() {
                    return Err(ProofError::InvalidBroadcastDims(
                        "broadcast dimension out of range",
                    ));
                }
            }
        }
        if let Some(Some(entry)) = self.sq_sum.get(src).copied()
            && let Some(kept) = self.move_kept_ref(entry.kept, in_shape, out_shape, broadcast_dims)?
        {
            ensure_slot(&mut self.sq_sum, out)?;
            self.sq_sum[out] = Some(SqSumEntry {
                root: entry.root,
                kept,
                floored: entry.floored,
                minexp: entry.minexp,
            });
        }
        if let Some(Some(entry)) = self.inv_norm.get(src).copied()
            && let Some(kept) = self.move_kept_ref(entry.kept, in_shape, out_shape, broadcast_dims)?
        {
            ensure_slot(&mut self.inv_norm, out)?;
            self.inv_norm[out] = Some(NormEntry {
                root: entry.root,
                kept,
            });
        }
        if let Some(Some(entry)) = self.pos_norm.get(src).copied()
            && let Some(kept) = self.move_kept_ref(entry.kept, in_shape, out_shape, broadcast_dims)?
        {
            ensure_slot(&mut self.pos_norm, out)?;
            self.pos_norm[out] = Some(NormEntry {
                root: entry.root,
                kept,
            });
        }
        Ok(())
    }

    pub fn record_add_or_max(
        &mut self,
        is_max: bool,
        cand: usize,
        other_apart: Apart,
        out: usize,
    ) -> Result<(), ProofError> {
        other_apart.validated()?;
        if !other_apart.number || other_apart.sign <= 0 {
            return Ok(());
        }
        if let Some(Some(entry)) = self.sq_sum.get(cand).copied() {
            let above_ok = match other_apart.above() {
                Some(a) => a >= entry.minexp,
                None => false,
            };
            ensure_slot(&mut self.sq_sum, out)?;
            self.sq_sum[out] = Some(SqSumEntry {
                floored: entry.floored || above_ok,
                ..entry
            });
        }
        if is_max && let Some(Some(pos)) = self.pos_norm.get(cand).copied() {
            ensure_slot(&mut self.pos_norm, out)?;
            self.pos_norm[out] = Some(pos);
        }
        Ok(())
    }

    pub fn record_root(&mut self, is_rsqrt: bool, src: usize, out: usize) -> Result<(), ProofError> {
        if let Some(Some(entry)) = self.sq_sum.get(src).copied()
            && entry.floored
        {
            let norm = NormEntry {
                root: entry.root,
                kept: entry.kept,
            };
            if is_rsqrt {
                ensure_slot(&mut self.inv_norm, out)?;
                self.inv_norm[out] = Some(norm);
            } else {
                ensure_slot(&mut self.pos_norm, out)?;
                self.pos_norm[out] = Some(norm);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn check_unit_scale(
        &self,
        is_mul: bool,
        scaled: usize,
        scaled_shape: &[i64],
        scaled_finite: bool,
        divisor: usize,
        out_shape: &[i64],
        out_dtype: DtypeInfo,
    ) -> Option<(Magnitude, Apart)> {
        if !scaled_finite {
            return None;
        }
        let entry = if is_mul {
            self.inv_norm.get(divisor)?.as_ref()?
        } else {
            self.pos_norm.get(divisor)?.as_ref()?
        };
        let kept = self.kept_slice(&entry.kept);
        if self.canon(scaled) != entry.root
            || !slices_eq_i64(scaled_shape, out_shape)
            || !aligned_unit_axes(kept, out_shape.len())
        {
            return None;
        }
        let last = matches!(kept.last(), Some(None));
        Some((
            UNIT + 1,
            held_apart(
                Apart {
                    floor: None,
                    sign: 0,
                    number: true,
                    finite: true,
                    unit_norm: last,
                    dyadic_scale: false,
                    nonzero_floor: None,
                },
                Some(out_dtype),
            ),
        ))
    }

    /// Maps tracked norm provenance into a peeled call body (`_NormTrack.child`).
    pub fn child(&self, pairs: &[(usize, usize)]) -> Result<Self, ProofError> {
        let mut by_origin: Vec<(usize, usize)> = Vec::new();
        for &(outer, inner) in pairs {
            let root = self.canon(outer);
            let mut found = false;
            for &(r, _) in &by_origin {
                if r == root {
                    found = true;
                    break;
                }
            }
            if !found {
                by_origin.push((root, inner));
            }
        }
        let lookup_origin = |root: usize| -> Option<usize> {
            for &(r, inner) in &by_origin {
                if r == root {
                    return Some(inner);
                }
            }
            None
        };
        let mut out = Self::default();
        for &(outer, inner) in pairs {
            if let Some(Some((root, minexp))) = self.squared.get(outer).copied()
                && let Some(mapped_root) = lookup_origin(root)
            {
                ensure_slot(&mut out.squared, inner)?;
                out.squared[inner] = Some((mapped_root, minexp));
            }
            if let Some(Some(entry)) = self.sq_sum.get(outer).copied()
                && let Some(mapped_root) = lookup_origin(entry.root)
            {
                let kept = out.copy_kept_from(self, entry.kept);
                ensure_slot(&mut out.sq_sum, inner)?;
                out.sq_sum[inner] = Some(SqSumEntry {
                    root: mapped_root,
                    kept,
                    ..entry
                });
            }
            if let Some(Some(entry)) = self.inv_norm.get(outer).copied()
                && let Some(mapped_root) = lookup_origin(entry.root)
            {
                let kept = out.copy_kept_from(self, entry.kept);
                ensure_slot(&mut out.inv_norm, inner)?;
                out.inv_norm[inner] = Some(NormEntry {
                    root: mapped_root,
                    kept,
                });
            }
            if let Some(Some(entry)) = self.pos_norm.get(outer).copied()
                && let Some(mapped_root) = lookup_origin(entry.root)
            {
                let kept = out.copy_kept_from(self, entry.kept);
                ensure_slot(&mut out.pos_norm, inner)?;
                out.pos_norm[inner] = Some(NormEntry {
                    root: mapped_root,
                    kept,
                });
            }
        }
        Ok(out)
    }
}

/// Verified max-shifted softmax tracker (`reduce_max -> sub -> exp/exp2 -> reduce_sum`) using
/// dense SSA-var-indexed tables (pure safe sequential Rust, Aeneas-extractable).
#[derive(Debug, Clone, Default)]
pub struct SoftmaxTrack {
    origin: Vec<Option<usize>>,
    max_of: Vec<Option<SoftmaxMaxEntry>>,
    nonpos_max: Vec<Option<Vec<usize>>>,
    unit_exp: Vec<Option<Vec<usize>>>,
    neg_inf: Vec<bool>,
}

impl SoftmaxTrack {
    fn canon(&self, var: usize) -> usize {
        if let Some(Some(root)) = self.origin.get(var) {
            *root
        } else {
            var
        }
    }

    pub fn mark_neg_inf(&mut self, var: usize) -> Result<(), ProofError> {
        let needed = var.checked_add(1).ok_or(ProofError::ArithmeticOverflow)?;
        if needed > self.neg_inf.len() {
            self.neg_inf
                .try_reserve(needed - self.neg_inf.len())
                .map_err(|_| ProofError::ArithmeticOverflow)?;
            self.neg_inf.resize(needed, false);
        }
        self.neg_inf[var] = true;
        Ok(())
    }

    pub fn is_neg_inf(&self, var: usize) -> bool {
        self.neg_inf.get(var).copied().unwrap_or(false)
    }

    pub fn passthrough(&mut self, src: usize, out: usize) -> Result<(), ProofError> {
        let root = self.canon(src);
        ensure_slot(&mut self.origin, out)?;
        self.origin[out] = Some(root);
        if let Some(Some(entry)) = self.max_of.get(src).cloned() {
            ensure_slot(&mut self.max_of, out)?;
            self.max_of[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.nonpos_max.get(src).cloned() {
            ensure_slot(&mut self.nonpos_max, out)?;
            self.nonpos_max[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.unit_exp.get(src).cloned() {
            ensure_slot(&mut self.unit_exp, out)?;
            self.unit_exp[out] = Some(entry);
        }
        if self.is_neg_inf(src) {
            self.mark_neg_inf(out)?;
        }
        Ok(())
    }

    pub fn record_reduce_max(
        &mut self,
        src: usize,
        out: usize,
        in_rank: usize,
        axes: &[usize],
    ) -> Result<(), ProofError> {
        validate_axes(in_rank, axes)?;
        let mut kept = Vec::new();
        for ax in 0..in_rank {
            if !contains_axis(axes, ax) {
                kept.push(Some(ax));
            }
        }
        let root = self.canon(src);
        ensure_slot(&mut self.max_of, out)?;
        self.max_of[out] = Some(SoftmaxMaxEntry { root, kept });
        Ok(())
    }

    pub fn record_max_with_neg_inf(&mut self, cand: usize, out: usize) -> Result<(), ProofError> {
        if let Some(Some(entry)) = self.max_of.get(cand).cloned() {
            ensure_slot(&mut self.max_of, out)?;
            self.max_of[out] = Some(entry);
        }
        Ok(())
    }

    pub fn propagate_layout(
        &mut self,
        src: usize,
        out: usize,
        in_shape: &[i64],
        out_shape: &[i64],
        broadcast_dims: Option<&[usize]>,
    ) -> Result<(), ProofError> {
        if in_shape.iter().any(|&d| d < 0) || out_shape.iter().any(|&d| d < 0) {
            return Err(ProofError::InvalidShape("negative shape extent"));
        }
        if let Some(dims) = broadcast_dims {
            if dims.len() != in_shape.len() {
                return Err(ProofError::InvalidBroadcastDims(
                    "broadcast_dims length must match in_shape",
                ));
            }
            for &ax in dims {
                if ax >= out_shape.len() {
                    return Err(ProofError::InvalidBroadcastDims(
                        "broadcast dimension out of range",
                    ));
                }
            }
        }
        if let Some(Some(entry)) = self.max_of.get(src).cloned()
            && entry.kept.len() == in_shape.len()
            && let Some(moved) = move_kept_checked(&entry.kept, in_shape, out_shape, broadcast_dims)?
        {
            ensure_slot(&mut self.max_of, out)?;
            self.max_of[out] = Some(SoftmaxMaxEntry {
                root: entry.root,
                kept: moved,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_sub(
        &mut self,
        left: usize,
        left_shape: &[i64],
        right: usize,
        out: usize,
        out_shape: &[i64],
        out_dtype: DtypeInfo,
        bound: Option<Magnitude>,
        proved: Apart,
    ) -> Result<(Option<Magnitude>, Apart), ProofError> {
        if let Some(Some(entry)) = self.max_of.get(right).cloned()
            && self.canon(left) == entry.root
            && left_shape == out_shape
            && aligned_unit_axes(&entry.kept, out_shape.len())
        {
            let mut red = Vec::new();
            for (ax, k) in entry.kept.iter().enumerate() {
                if k.is_none() {
                    red.push(ax);
                }
            }
            ensure_slot(&mut self.nonpos_max, out)?;
            self.nonpos_max[out] = Some(red);
            let refined = held_apart(
                Apart {
                    floor: proved.floor,
                    sign: -1,
                    number: true,
                    finite: proved.finite,
                    ..NOWHERE
                },
                Some(out_dtype),
            );
            return Ok((if refined.finite { bound } else { None }, refined));
        }
        Ok((bound, proved))
    }

    pub fn record_exp(&mut self, src: usize, out: usize) -> Result<(), ProofError> {
        if let Some(Some(red)) = self.nonpos_max.get(src).cloned() {
            ensure_slot(&mut self.unit_exp, out)?;
            self.unit_exp[out] = Some(red);
        }
        Ok(())
    }

    pub fn step_reduce_sum(
        &self,
        src: usize,
        axes: &[usize],
        out_dtype: DtypeInfo,
        bound: Option<Magnitude>,
        proved: Apart,
    ) -> (Option<Magnitude>, Apart) {
        if let Some(Some(red)) = self.unit_exp.get(src)
            && is_axis_subset(red, axes)
        {
            let floor = match proved.floor {
                Some(f) if f > 0 => Some(f),
                _ => Some(0),
            };
            let refined = held_apart(
                Apart {
                    floor,
                    sign: 1,
                    number: true,
                    finite: proved.finite,
                    ..NOWHERE
                },
                Some(out_dtype),
            );
            return (if refined.finite { bound } else { None }, refined);
        }
        (bound, proved)
    }

    /// Maps tracked softmax provenance into a peeled call body (`_SoftmaxTrack.child`).
    pub fn child(&self, pairs: &[(usize, usize)]) -> Result<Self, ProofError> {
        let mut by_origin: Vec<(usize, usize)> = Vec::new();
        for &(outer, inner) in pairs {
            let root = self.canon(outer);
            let mut found = false;
            for &(r, _) in &by_origin {
                if r == root {
                    found = true;
                    break;
                }
            }
            if !found {
                by_origin.push((root, inner));
            }
        }
        let lookup_origin = |root: usize| -> Option<usize> {
            for &(r, inner) in &by_origin {
                if r == root {
                    return Some(inner);
                }
            }
            None
        };
        let mut out = Self::default();
        for &(outer, inner) in pairs {
            if let Some(Some(entry)) = self.max_of.get(outer).cloned()
                && let Some(mapped_root) = lookup_origin(entry.root)
            {
                ensure_slot(&mut out.max_of, inner)?;
                out.max_of[inner] = Some(SoftmaxMaxEntry {
                    root: mapped_root,
                    ..entry
                });
            }
            if let Some(Some(entry)) = self.nonpos_max.get(outer).cloned() {
                ensure_slot(&mut out.nonpos_max, inner)?;
                out.nonpos_max[inner] = Some(entry);
            }
            if let Some(Some(entry)) = self.unit_exp.get(outer).cloned() {
                ensure_slot(&mut out.unit_exp, inner)?;
                out.unit_exp[inner] = Some(entry);
            }
            if self.is_neg_inf(outer) {
                out.mark_neg_inf(inner)?;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_log2_and_floor_log2() {
        assert_eq!(log2_ceil(0.0), NOTHING);
        assert_eq!(log2_ceil(1.0), 0);
        assert_eq!(log2_ceil(2.0), 1);
        assert_eq!(log2_ceil(2.0001), 2);
        assert_eq!(log2_ceil(8.0), 3);
        assert_eq!(log2_ceil(7.999_999_999_999), 3);
        assert_eq!(log2_ceil(0.5), -1);
        assert_eq!(log2_ceil(0.25), -2);
        assert_eq!(floor_log2(1.0), 0);
        assert_eq!(floor_log2(1.999), 0);
        assert_eq!(floor_log2(2.0), 1);
        assert_eq!(floor_log2(0.5), -1);
        assert_eq!(floor_log2(0.75), -1);
        assert_eq!(floor_log2(1e-3), -10);
    }

    #[test]
    fn softmax_track_proves_unit_floor_denominator() {
        let mut sm = SoftmaxTrack::default();
        // v0: [4, 16], v1 = reduce_max(v0, [1]) -> [4], v2 = broadcast(v1) -> [4, 16]
        sm.record_reduce_max(0, 1, 2, &[1]).unwrap();
        sm.propagate_layout(1, 2, &[4], &[4, 16], Some(&[0])).unwrap();
        let (_, sub_apart) = sm
            .step_sub(0, &[4, 16], 2, 3, &[4, 16], DtypeInfo::F32, Some(4), WHOLE)
            .unwrap();
        assert_eq!(sub_apart.sign, -1);
        assert!(sub_apart.finite);
        sm.record_exp(3, 4).unwrap();
        let (_, sum_apart) = sm.step_reduce_sum(4, &[1], DtypeInfo::F32, Some(5), WHOLE);
        assert_eq!(sum_apart.floor, Some(0));
        assert!(sum_apart.positive());
        assert!(sum_apart.finite);
    }

    #[test]
    fn norm_track_proves_unit_norm_last_axis() {
        let mut nt = NormTrack::default();
        nt.record_square(0, 1, DtypeInfo::F32.minexp as i64, true)
            .unwrap();
        nt.record_reduce_sum(1, 2, 2, &[1], DtypeInfo::F32.minexp as i64)
            .unwrap();
        nt.propagate_layout(2, 3, &[8], &[8, 64], Some(&[0])).unwrap();
        let eps_apart = constant_float_apart(&[1e-6], true);
        nt.record_add_or_max(false, 3, eps_apart, 4).unwrap();
        nt.record_root(true, 4, 5).unwrap();
        let res = nt
            .check_unit_scale(true, 0, &[8, 64], true, 5, &[8, 64], DtypeInfo::F32)
            .expect("unit norm must be proven");
        assert_eq!(res.0, UNIT + 1);
        assert!(res.1.unit_norm);
        assert!(res.1.finite);

        // Negative witness: unproven non-finite source (e.g. `t = sqrt(x)` with negative x) MUST
        // NOT receive `number=true, finite=true, unit_norm=true`.
        let mut bad = NormTrack::default();
        bad.record_square(0, 1, DtypeInfo::F32.minexp as i64, false)
            .unwrap();
        bad.record_reduce_sum(1, 2, 2, &[1], DtypeInfo::F32.minexp as i64)
            .unwrap();
        bad.propagate_layout(2, 3, &[8], &[8, 64], Some(&[0])).unwrap();
        bad.record_add_or_max(false, 3, eps_apart, 4).unwrap();
        bad.record_root(true, 4, 5).unwrap();
        assert!(
            bad.check_unit_scale(true, 0, &[8, 64], false, 5, &[8, 64], DtypeInfo::F32)
                .is_none()
        );
    }

    #[test]
    fn checked_ingress_rejects_bad_domains_and_arities_without_panic() {
        assert!(floor_log2_checked(0.0).is_err());
        assert!(floor_log2_checked(-1.0).is_err());
        assert!(floor_log2_checked(f64::NAN).is_err());
        assert!(floor_log2_checked(f64::INFINITY).is_err());
        assert!(log2_ceil_checked(f64::NAN).is_err());
        assert!(log2_ceil_checked(f64::NEG_INFINITY).is_err());
        assert!(extremes_checked("clamp", &[WHOLE], &[Some(0)]).is_err());
        assert!(apart_bound_checked("div", &[Some(1)], &[WHOLE], &DtypeInfo::F32, None).is_err());
        assert!(reshape_kept_checked(&[], &[2, 2], &[4]).is_err());
        assert!(broadcast_kept_checked(&[None], &[4], &[4], &[2]).is_err());
        assert_eq!(DtypeInfo::from_name("float0"), Some(DtypeInfo::OPAQUE));
        assert_eq!(DtypeInfo::from_name("prng_key:threefry2x32"), Some(DtypeInfo::OPAQUE));

        // Boundary arithmetic: i64::MIN negation/div_euclid and invalid i8 signs must NEVER panic!
        let pos_fin = Apart {
            floor: Some(0),
            sign: 1,
            number: true,
            finite: true,
            ..NOWHERE
        };
        assert_eq!(
            apart_bound_checked("sqrt", &[Some(i64::MIN)], &[pos_fin], &DtypeInfo::F32, None)
                .unwrap(),
            Some(-(1i64 << 62))
        );
        let rsqrt_min = transcendental_apart("rsqrt", pos_fin, Some(i64::MIN));
        assert_eq!(rsqrt_min.floor, Some((1i64 << 62) - 1));
        assert!(validate_sign(-128).is_err());
        assert!(validate_sign(2).is_err());
        let bad_sign = Apart {
            sign: -128,
            ..WHOLE
        };
        assert!(transfer_equation_proof(
            "neg",
            DtypeInfo::F32,
            Some(DtypeInfo::F32),
            false,
            &[bad_sign],
            &[Some(0)],
            None,
            None,
            None,
            None,
        )
        .is_err());
        assert!(!within(Some(NOTHING), &DtypeInfo::OPAQUE));
        assert_eq!(held_apart(WHOLE, Some(DtypeInfo::OPAQUE)), NOWHERE);
    }

    #[test]
    fn nan_guard_rejects_unproven_sqrt_operand_and_accepts_proven_numbers() {
        // Counterexample: t = sqrt(x) (unproven number!), d = t - 1, select(d != d, 1, t).
        let one = constant_float_apart(&[1.0], true);
        let sqrt_unknown = Apart {
            floor: None,
            sign: 1,
            number: false,
            finite: false,
            ..NOWHERE
        };
        assert_eq!(
            nan_guard_apart(sqrt_unknown, None, one, Some(0), one, true),
            None
        );
        // When both operands are proven numbers and one is bounded finite, u - v cannot be NaN.
        let num_only = Apart {
            floor: None,
            sign: 0,
            number: true,
            finite: false,
            ..NOWHERE
        };
        assert_eq!(
            nan_guard_apart(num_only, None, one, Some(0), one, true),
            Some(one)
        );
    }

    #[test]
    fn apart_bounds_and_transcendentals_match_contract() {
        let exp_a = transcendental_apart("exp", WHOLE, Some(3));
        assert_eq!(exp_a.sign, 1);
        assert!(exp_a.finite);
        assert!(exp_a.floor.is_some());

        let div_b = apart_bound(
            "div",
            &[Some(5), Some(2)],
            &[WHOLE, Apart { floor: Some(-3), sign: 1, number: true, finite: true, ..NOWHERE }],
            &DtypeInfo::F32,
            None,
        );
        assert_eq!(div_b, Some(8));

        let clamp_a = extremes(
            "clamp",
            &[
                Apart { floor: Some(-2), sign: 1, number: true, finite: true, ..NOWHERE },
                Apart { floor: None, sign: 0, number: true, finite: false, ..NOWHERE },
                Apart { floor: Some(3), sign: 1, number: true, finite: true, ..NOWHERE },
            ],
            &[Some(-2), None, Some(3)],
        );
        assert!(clamp_a.finite);
        assert_eq!(clamp_a.sign, 1);
    }

    #[test]
    fn widening_float_cast_preserves_finiteness_while_narrowing_and_nan_do_not() {
        // Finite unbounded bf16 -> f32 widening preserves finiteness (enabling L2 norm of bf16 inputs).
        let (b_widen, a_widen) = transfer_equation_proof(
            "convert_element_type",
            DtypeInfo::F32,
            Some(DtypeInfo::BF16),
            false,
            &[WHOLE],
            &[None],
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(b_widen, None);
        assert!(a_widen.number && a_widen.finite);

        // Narrowing f32 -> bf16 (`nmant 23 > 7`) or f32 -> f16 (`maxexp 128 > 16`) can overflow to inf.
        for dst in [DtypeInfo::BF16, DtypeInfo::F16] {
            let (_, a_narrow) = transfer_equation_proof(
                "convert_element_type",
                dst,
                Some(DtypeInfo::F32),
                false,
                &[WHOLE],
                &[None],
                None,
                None,
                None,
                None,
            )
            .unwrap();
            assert!(!a_narrow.finite);
        }

        // Possibly-NaN `sqrt(x)` widened to f64 stays non-finite and never passes `NormTrack`.
        let t_apart = transcendental_apart("sqrt", WHOLE, None);
        assert!(!t_apart.finite);
        let (_, wide_bad) = transfer_equation_proof(
            "convert_element_type",
            DtypeInfo::F64,
            Some(DtypeInfo::F32),
            false,
            &[t_apart],
            &[None],
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!wide_bad.finite);
    }

    #[test]
    fn pow2_f64_matches_std_powi_all_exponents() {
        for e in -1074..=1023i32 {
            assert_eq!(
                pow2_f64(e).to_bits(),
                2.0_f64.powf(e as f64).to_bits(),
                "e={e}"
            );
            if e >= -1022 {
                assert_eq!(pow2_f64(e).to_bits(), 2.0_f64.powi(e).to_bits(), "e={e}");
            }
        }
        assert_eq!(pow2_f64(-1074).to_bits(), 1);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves `count_log2_ceil` satisfies `2^(k-1) < n <= 2^k` for all `n >= 2`
    /// and returns `0` for `n <= 1`, with zero overflow or panic.
    #[kani::proof]
    fn kani_count_log2_ceil_bounds() {
        let n: u64 = kani::any();
        let k = count_log2_ceil(n);
        if n <= 1 {
            assert_eq!(k, 0);
        } else {
            assert!(k >= 1 && k <= 64);
            let low = 1u64 << ((k - 1) as u32);
            assert!(n > low);
            if k < 64 {
                let high = 1u64 << (k as u32);
                assert!(n <= high);
            }
        }
    }

    /// Proves `within` and `power_apart` never overflow or panic for any exponent and dtype.
    #[kani::proof]
    fn kani_power_apart_no_overflow() {
        let power: i64 = kani::any();
        let floor_val: i64 = kani::any();
        let has_floor: bool = kani::any();
        let bound_val: i64 = kani::any();
        let has_bound: bool = kani::any();
        let sign_sel: u8 = kani::any();
        kani::assume(sign_sel <= 2);
        let sign = match sign_sel {
            0 => -1i8,
            1 => 0i8,
            _ => 1i8,
        };
        let operand = Apart {
            floor: if has_floor { Some(floor_val) } else { None },
            sign,
            number: kani::any(),
            finite: kani::any(),
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
        let bound = if has_bound { Some(bound_val) } else { None };
        let res = power_apart(power, operand, bound, &DtypeInfo::F32);
        if power == 0 {
            assert_eq!(res.floor, Some(0));
            assert_eq!(res.sign, 1);
            assert!(res.finite);
        } else if power.rem_euclid(2) == 0 {
            assert_eq!(res.sign, 1);
        }
        // `within` must always accept `NOTHING` for any floating dtype.
        assert!(within(Some(NOTHING), &DtypeInfo::F32));
        assert!(within(Some(NOTHING), &DtypeInfo::BF16));
        assert!(within(Some(NOTHING), &DtypeInfo::F16));
    }

    /// Proves `held_apart` clamps floors inside `[minexp, maxexp)` and clears `unit_norm` on 1-byte floats.
    #[kani::proof]
    fn kani_held_apart_clamps_to_dtype() {
        let floor: Option<i64> = if kani::any() { Some(kani::any()) } else { None };
        let nz_floor: Option<i64> = if kani::any() { Some(kani::any()) } else { None };
        let raw = Apart {
            floor,
            sign: if kani::any() { 1 } else { -1 },
            number: kani::any(),
            finite: kani::any(),
            unit_norm: kani::any(),
            dyadic_scale: kani::any(),
            nonzero_floor: nz_floor,
        };
        let dt_sel: u8 = kani::any();
        kani::assume(dt_sel < 4);
        let dt = match dt_sel {
            0 => DtypeInfo::F32,
            1 => DtypeInfo::BF16,
            2 => DtypeInfo::F8_E4M3FN,
            _ => DtypeInfo::signed_int(32),
        };
        let clamped = held_apart(raw, Some(dt));
        if dt.is_floating && raw.number {
            if let Some(f) = clamped.floor {
                assert!(f >= dt.minexp as i64 && f < dt.maxexp as i64);
            }
            if dt.itemsize < 2 {
                assert!(!clamped.unit_norm);
            }
            if dt != DtypeInfo::F32 {
                assert!(!clamped.dyadic_scale);
            }
        } else if dt.is_integer {
            assert!(clamped.floor.is_none());
            assert!(!clamped.unit_norm);
            assert!(!clamped.dyadic_scale);
        }
    }

    /// Proves `nan_guard_apart` NEVER transfers `false_apart` unless both subtraction operands
    /// are proven numbers and cannot be matching infinities.
    #[kani::proof]
    fn kani_nan_guard_requires_proven_non_nan_diff() {
        let left_sign: i8 = match kani::any::<u8>() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        };
        let right_sign: i8 = match kani::any::<u8>() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        };
        let left = Apart {
            floor: None,
            sign: left_sign,
            number: kani::any(),
            finite: kani::any(),
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
        let right = Apart {
            floor: None,
            sign: right_sign,
            number: kani::any(),
            finite: kani::any(),
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
        let lb: Option<Magnitude> = if kani::any() { Some(0) } else { None };
        let rb: Option<Magnitude> = if kani::any() { Some(0) } else { None };
        let matches_sub: bool = kani::any();
        if let Some(res) = nan_guard_apart(left, lb, right, rb, WHOLE, matches_sub) {
            assert!(matches_sub);
            assert!(left.number && right.number);
            let safe = (left.finite && lb.is_some())
                || (right.finite && rb.is_some())
                || (left.sign != 0 && right.sign != 0 && left.sign != right.sign);
            assert!(safe);
            assert_eq!(res, WHOLE);
        }
    }

    /// Proves `floor_log2_checked` and `log2_ceil_checked` never panic or loop for any f64 bit pattern.
    #[kani::proof]
    fn kani_log2_checked_panic_free_on_all_bits() {
        let bits: u64 = kani::any();
        let x = f64::from_bits(bits);
        let f_res = floor_log2_checked(x);
        if x > 0.0 && x.is_finite() {
            assert!(f_res.is_ok());
        } else {
            assert!(f_res.is_err());
        }
        let c_res = log2_ceil_checked(x);
        if x.is_finite() && x >= 0.0 {
            assert!(c_res.is_ok());
        } else {
            assert!(c_res.is_err());
        }
    }

    /// Proves that EVERY arithmetic/sign boundary (`i64::MIN`..=`i64::MAX` bounds, arbitrary `i8`
    /// signs) across `transcendental_apart`, `apart_bound_checked`, and `transfer_equation_proof`
    /// never panics or overflows, and invalid signs outside `{-1, 0, 1}` are rejected loudly.
    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(16)]
    fn kani_boundary_arithmetic_and_sign_validation_no_panic() {
        let raw_sign: i8 = kani::any();
        let b0: i64 = kani::any();
        let b1: i64 = kani::any();
        let fl: i64 = kani::any();
        let has_fl: bool = kani::any();
        let num: bool = kani::any();
        let fin: bool = kani::any();
        let a = Apart {
            floor: if has_fl { Some(fl) } else { None },
            sign: raw_sign,
            number: num,
            finite: fin,
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
        let valid_sign = matches!(raw_sign, -1 | 0 | 1);
        assert_eq!(validate_sign(raw_sign).is_ok(), valid_sign);

        // `transcendental_apart` must never overflow even at `i64::MIN` for rsqrt / exp.
        let _ = transcendental_apart("rsqrt", a, Some(b0));
        let _ = transcendental_apart("sqrt", a, Some(b0));
        let _ = transcendental_apart("exp", a, Some(b0));

        // Checked PyO3 entry points MUST reject invalid signs and NEVER panic at `i64::MIN`.
        let sqrt_b = apart_bound_checked("sqrt", &[Some(b0)], &[a], &DtypeInfo::F32, None);
        assert_eq!(sqrt_b.is_ok(), valid_sign);
        let rsqrt_b = apart_bound_checked("rsqrt", &[Some(b0)], &[a], &DtypeInfo::F32, None);
        assert_eq!(rsqrt_b.is_ok(), valid_sign);
        let pow_b = apart_bound_checked("integer_pow", &[Some(b0)], &[a], &DtypeInfo::F32, Some(b1));
        assert_eq!(pow_b.is_ok(), valid_sign);

        let neg_res = transfer_equation_proof(
            "neg",
            DtypeInfo::F32,
            Some(DtypeInfo::F32),
            false,
            &[a],
            &[Some(b0)],
            None,
            None,
            None,
            None,
        );
        assert_eq!(neg_res.is_ok(), valid_sign);
        let mul_res = transfer_equation_proof(
            "mul",
            DtypeInfo::F32,
            Some(DtypeInfo::F32),
            false,
            &[a, a],
            &[Some(b0), Some(b1)],
            None,
            None,
            None,
            None,
        );
        assert_eq!(mul_res.is_ok(), valid_sign);
    }

    /// Composed soundness proof: `t = sqrt(x); y = t * rsqrt(sum(t^2) + 1); select(d != d, 1, y)`.
    /// Proves that whenever `x` is NOT proven non-negative finite (so `t` can be NaN/inf),
    /// `NormTrack` NEVER grants `number`/`finite`/`unit_norm` and `nan_guard_apart` NEVER promotes
    /// `y`; AND proves non-vacuity when `x` IS proven non-negative finite!
    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(6)]
    fn kani_norm_track_and_nan_guard_composed_soundness() {
        let x_sign: i8 = match kani::any::<u8>() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        };
        let x_apart = Apart {
            floor: None,
            sign: x_sign,
            number: kani::any(),
            finite: kani::any(),
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
        let t_apart = transcendental_apart("sqrt", x_apart, Some(4));

        let mut track = NormTrack::with_capacity(6);
        track.record_square(0, 1, DtypeInfo::F32.minexp as i64, t_apart.finite).unwrap();
        track.record_reduce_sum(1, 2, 2, &[1], DtypeInfo::F32.minexp as i64).unwrap();
        let one = Apart {
            floor: Some(0),
            sign: 1,
            number: true,
            finite: true,
            ..NOWHERE
        };
        track.record_add_or_max(false, 2, one, 3).unwrap();
        track.record_root(true, 3, 4).unwrap();
        track.propagate_layout(4, 5, &[4], &[4, 1], Some(&[0])).unwrap();
        let hit = track.check_unit_scale(true, 0, &[4, 8], t_apart.finite, 5, &[4, 8], DtypeInfo::F32);

        if !(x_apart.number && x_apart.finite && x_apart.sign > 0) {
            // `t = sqrt(x)` is NOT proven finite (may be NaN for negative x or +inf).
            assert!(!t_apart.finite);
            assert!(hit.is_none());
            // Downstream `nan_guard_apart` on `y` (which stays unproven `NOWHERE`) MUST return None.
            assert!(nan_guard_apart(NOWHERE, None, one, Some(0), one, true).is_none());
        } else {
            // Non-vacuity witness: when `x >= 0` is proven finite, unit-norm proof DOES fire!
            assert!(t_apart.finite);
            let (_, unit_apart) = hit.expect("finite non-negative sqrt must prove unit_norm");
            assert!(unit_apart.number && unit_apart.finite && unit_apart.unit_norm);
        }
    }
}
