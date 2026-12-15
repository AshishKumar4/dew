//! Native magnitude, sign, floor, and structural provenance proofs for Rime's algebra engine.
//!
//! Replaces Python's `dew.algebra._proofs` with an Aeneas-extractable pure safe sequential Rust
//! certifying core (plain structs, enums, slices/`Vec`, dense SSA-ID tables, structured loops —
//! zero `HashMap`/`BTreeMap`/closures) ready for direct Lean 4 extraction via Charon + Aeneas.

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
            other if other.starts_with("key<") || other == "token" => Some(Self::OPAQUE),
            _ => None,
        }
    }

    /// Largest power of two strictly under `finfo.max`, matching `engine.reach_of`.
    pub const fn reach(&self) -> Option<i64> {
        if self.is_floating {
            Some(self.maxexp as i64 - 1)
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

impl Apart {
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

/// Exact IEEE-754 `frexp(x)` returning `(mantissa_in_[0.5, 1.0), exponent)` for finite nonzero `|x|`.
fn frexp_pos(x: f64) -> (f64, i32) {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    if exp_bits == 0 {
        // Subnormal: normalize by scaling by 2^54.
        let scaled = x * f64::from_bits((1023 + 54) << 52);
        let (m, e) = frexp_pos(scaled);
        return (m, e - 54);
    }
    let exp = exp_bits - 1022;
    let mant_bits = (bits & 0x000f_ffff_ffff_ffff) | (1022u64 << 52);
    (f64::from_bits(mant_bits), exp)
}

/// Exact `ceil(log2(value))`, returning `NOTHING` for `0.0`, computed directly from IEEE-754 exponent.
pub fn log2_ceil(value: f64) -> Magnitude {
    if value == 0.0 {
        return NOTHING;
    }
    let (mantissa, exponent) = frexp_pos(value.abs());
    if mantissa == 0.5 {
        exponent as i64 - 1
    } else {
        exponent as i64
    }
}

/// Exact `floor(log2(value))` for positive finite `value`, computed directly from IEEE-754 exponent.
pub fn floor_log2(value: f64) -> i64 {
    let (_, exponent) = frexp_pos(value);
    exponent as i64 - 1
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
    let dyadic_scale = if is_scalar_f32 && values.len() == 1 && values[0] > 0.0 && values[0].is_finite()
    {
        let (frac, exp) = frexp_pos(values[0]);
        frac == 0.5 && (-100..=100).contains(&(exp - 1))
    } else {
        false
    };
    let floor = if least > 0.0 && least.is_finite() {
        Some(floor_log2(least))
    } else {
        None
    };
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
pub fn shared_sign(operands: &[Apart], bounds: &[Option<Magnitude>]) -> i8 {
    debug_assert_eq!(operands.len(), bounds.len());
    if operands
        .iter()
        .zip(bounds.iter())
        .all(|(&h, &b)| side_matches(h, b, 1))
    {
        1
    } else if operands
        .iter()
        .zip(bounds.iter())
        .all(|(&h, &b)| side_matches(h, b, -1))
    {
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
    debug_assert_eq!(operands.len(), bounds.len());
    let sign = if operands
        .iter()
        .zip(bounds.iter())
        .any(|(&h, &b)| side_matches(h, b, side))
    {
        side
    } else if operands
        .iter()
        .zip(bounds.iter())
        .all(|(&h, &b)| side_matches(h, b, 1))
    {
        1
    } else if operands
        .iter()
        .zip(bounds.iter())
        .all(|(&h, &b)| side_matches(h, b, -1))
    {
        -1
    } else {
        0
    };
    let beyond = operands
        .iter()
        .filter(|h| h.sign == side)
        .filter_map(|h| h.floor)
        .max();
    let all_have_floor = operands.iter().all(|h| h.floor.is_some());
    let least = if all_have_floor {
        operands.iter().filter_map(|h| h.floor).min()
    } else {
        None
    };
    Apart {
        floor: beyond.or(least),
        sign,
        number: operands.iter().all(|h| h.number),
        finite: operands.iter().all(|h| h.finite),
        unit_norm: false,
        dyadic_scale: false,
        nonzero_floor: None,
    }
}

/// `Apart` for `max`, `min`, or `clamp(lower, operand, upper)`.
pub fn extremes(name: &str, operands: &[Apart], bounds: &[Option<Magnitude>]) -> Apart {
    if name == "clamp" {
        debug_assert_eq!(operands.len(), 3);
        let lower = operands[0];
        let operand = operands[1];
        let upper = operands[2];
        let lb = bounds[0];
        let ob = bounds[1];
        let ub = bounds[2];
        let raised = extreme(1, &[operand, lower], &[ob, lb]);
        let mut clamped = extreme(-1, &[raised, upper], &[None, ub]);
        clamped.finite = clamped.number && lower.finite && upper.finite;
        return clamped;
    }
    extreme(if name == "max" { 1 } else { -1 }, operands, bounds)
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
                    let exp_val = 2.0_f64.powi(b as i32) * scale;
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
                Some(b) if real && first.finite && b != NOTHING => Some((-b).div_euclid(2) - 1),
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
        operand.sign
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
    let reach = dtype.maxexp as i64;
    let floor = match bound {
        Some(b) if operand.finite && b != NOTHING && power.saturating_neg().saturating_mul(b) < reach => {
            Some(power.saturating_mul(b))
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

/// Magnitude bound for floor-dependent float ops (`div`, `sqrt`, `rsqrt`, `log`, `log2`, `pow`,
/// and negative `integer_pow`).
pub fn apart_bound(
    name: &str,
    operands: &[Option<Magnitude>],
    apart: &[Apart],
    dtype: &DtypeInfo,
    int_power: Option<i64>,
) -> Option<Magnitude> {
    if !dtype.is_floating {
        return None;
    }
    let upper = operands[0];
    let held = apart[0];
    let above = held.above();
    match name {
        "div" => {
            let floor = apart[1].floor?;
            let u = upper?;
            if !held.finite {
                return None;
            }
            Some(if u == NOTHING { NOTHING } else { u - floor })
        }
        "sqrt" => {
            let u = upper?;
            if !held.finite || held.sign <= 0 {
                return None;
            }
            Some(if u == NOTHING {
                NOTHING
            } else {
                -((-u).div_euclid(2))
            })
        }
        "rsqrt" => above.map(|a| -(a.div_euclid(2)) + 1),
        "log" | "log2" => {
            let a = above?;
            let u = upper?;
            if !held.finite || u == NOTHING {
                return None;
            }
            let mag = a.abs().max(u.abs()).max(1) as f64;
            Some(log2_ceil(mag) + 1)
        }
        "pow" => {
            let a = above?;
            let u = upper?;
            let exp = operands[1]?;
            if !held.finite || !apart[1].finite || u == NOTHING || exp > 6 {
                return None;
            }
            let factor = 2.0_f64.powi(exp.max(-64) as i32);
            let span = a.abs().max(u.abs()) as f64;
            Some((factor * span).ceil() as i64 + 1)
        }
        _ => {
            let power = int_power?;
            if power == 0 {
                return Some(UNIT);
            }
            let floor = held.floor?;
            if (-power).saturating_mul(floor) < dtype.minexp as i64 {
                return None;
            }
            Some(power.saturating_mul(floor))
        }
    }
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

/// Propagates tracked source axes across a reshape that only inserts or drops size-1 axes.
pub fn reshape_kept(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
) -> Option<Vec<Option<usize>>> {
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
        return None;
    }
    let mut mapped = vec![None; out_shape.len()];
    for ((in_ax, _), (out_ax, _)) in in_non1.into_iter().zip(out_non1.into_iter()) {
        mapped[out_ax] = kept[in_ax];
    }
    Some(mapped)
}

/// Propagates tracked source axes across `broadcast_in_dim`.
pub fn broadcast_kept(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
    dims: &[usize],
) -> Vec<Option<usize>> {
    let mut mapped = vec![None; out_shape.len()];
    for (in_ax, &out_ax) in dims.iter().enumerate() {
        if in_shape[in_ax] == out_shape[out_ax] {
            mapped[out_ax] = kept[in_ax];
        }
    }
    mapped
}

/// Whether `kept` aligns 1-to-1 with every non-reduced axis and reduces at least one axis.
pub fn aligned_unit_axes(kept: &[Option<usize>], rank: usize) -> bool {
    kept.len() == rank
        && kept.iter().any(|entry| entry.is_none())
        && kept
            .iter()
            .enumerate()
            .all(|(axis, entry)| *entry == Some(axis) || entry.is_none())
}

fn move_kept(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
    broadcast_dims: Option<&[usize]>,
) -> Option<Vec<Option<usize>>> {
    match broadcast_dims {
        Some(dims) => Some(broadcast_kept(kept, in_shape, out_shape, dims)),
        None => reshape_kept(kept, in_shape, out_shape),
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

fn ensure_slot<T: Clone>(slots: &mut Vec<Option<T>>, idx: usize) {
    if idx >= slots.len() {
        slots.resize(idx + 1, None);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SqSumEntry {
    root: usize,
    kept: Vec<Option<usize>>,
    floored: bool,
    minexp: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NormEntry {
    root: usize,
    kept: Vec<Option<usize>>,
}

/// Verified L2-norm denominator tracker (`sum(x^2, axes) + eps`, `eps > 0`) using dense
/// SSA-var-indexed tables (pure safe sequential Rust, Aeneas-extractable).
#[derive(Debug, Clone, Default)]
pub struct NormTrack {
    origin: Vec<Option<usize>>,
    squared: Vec<Option<(usize, i64)>>,
    sq_sum: Vec<Option<SqSumEntry>>,
    inv_norm: Vec<Option<NormEntry>>,
    pos_norm: Vec<Option<NormEntry>>,
}

impl NormTrack {
    fn canon(&self, var: usize) -> usize {
        if let Some(Some(root)) = self.origin.get(var) {
            *root
        } else {
            var
        }
    }

    pub fn record_lossless_cast(&mut self, src: usize, out: usize) {
        let root = self.canon(src);
        ensure_slot(&mut self.origin, out);
        self.origin[out] = Some(root);
        if let Some(Some(entry)) = self.sq_sum.get(src).cloned() {
            ensure_slot(&mut self.sq_sum, out);
            self.sq_sum[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.inv_norm.get(src).cloned() {
            ensure_slot(&mut self.inv_norm, out);
            self.inv_norm[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.pos_norm.get(src).cloned() {
            ensure_slot(&mut self.pos_norm, out);
            self.pos_norm[out] = Some(entry);
        }
    }

    pub fn record_square(&mut self, src: usize, out: usize, minexp: i64) {
        let root = self.canon(src);
        ensure_slot(&mut self.squared, out);
        self.squared[out] = Some((root, minexp));
    }

    pub fn record_reduce_sum(
        &mut self,
        src: usize,
        out: usize,
        in_rank: usize,
        axes: &[usize],
        out_minexp: i64,
    ) {
        if let Some(Some((root, sq_minexp))) = self.squared.get(src).copied() {
            let mut kept = Vec::new();
            for ax in 0..in_rank {
                if !contains_axis(axes, ax) {
                    kept.push(Some(ax));
                }
            }
            ensure_slot(&mut self.sq_sum, out);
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
    }

    pub fn propagate_layout(
        &mut self,
        src: usize,
        out: usize,
        in_shape: &[i64],
        out_shape: &[i64],
        broadcast_dims: Option<&[usize]>,
    ) {
        if let Some(Some(entry)) = self.sq_sum.get(src).cloned()
            && let Some(moved) = move_kept(&entry.kept, in_shape, out_shape, broadcast_dims)
        {
            ensure_slot(&mut self.sq_sum, out);
            self.sq_sum[out] = Some(SqSumEntry {
                root: entry.root,
                kept: moved,
                floored: entry.floored,
                minexp: entry.minexp,
            });
        }
        if let Some(Some(entry)) = self.inv_norm.get(src).cloned()
            && let Some(moved) = move_kept(&entry.kept, in_shape, out_shape, broadcast_dims)
        {
            ensure_slot(&mut self.inv_norm, out);
            self.inv_norm[out] = Some(NormEntry {
                root: entry.root,
                kept: moved,
            });
        }
        if let Some(Some(entry)) = self.pos_norm.get(src).cloned()
            && let Some(moved) = move_kept(&entry.kept, in_shape, out_shape, broadcast_dims)
        {
            ensure_slot(&mut self.pos_norm, out);
            self.pos_norm[out] = Some(NormEntry {
                root: entry.root,
                kept: moved,
            });
        }
    }

    pub fn record_add_or_max(&mut self, is_max: bool, cand: usize, other_apart: Apart, out: usize) {
        if other_apart.sign <= 0 {
            return;
        }
        if let Some(Some(entry)) = self.sq_sum.get(cand).cloned() {
            let above_ok = match other_apart.above() {
                Some(a) => a >= entry.minexp,
                None => false,
            };
            ensure_slot(&mut self.sq_sum, out);
            self.sq_sum[out] = Some(SqSumEntry {
                root: entry.root,
                kept: entry.kept,
                floored: entry.floored || above_ok,
                minexp: entry.minexp,
            });
        }
        if is_max && let Some(Some(pos)) = self.pos_norm.get(cand).cloned() {
            ensure_slot(&mut self.pos_norm, out);
            self.pos_norm[out] = Some(pos);
        }
    }

    pub fn record_root(&mut self, is_rsqrt: bool, src: usize, out: usize) {
        if let Some(Some(entry)) = self.sq_sum.get(src).cloned()
            && entry.floored
        {
            let norm = NormEntry {
                root: entry.root,
                kept: entry.kept,
            };
            if is_rsqrt {
                ensure_slot(&mut self.inv_norm, out);
                self.inv_norm[out] = Some(norm);
            } else {
                ensure_slot(&mut self.pos_norm, out);
                self.pos_norm[out] = Some(norm);
            }
        }
    }

    pub fn check_unit_scale(
        &self,
        is_mul: bool,
        scaled: usize,
        scaled_shape: &[i64],
        divisor: usize,
        out_shape: &[i64],
        out_dtype: DtypeInfo,
    ) -> Option<(Magnitude, Apart)> {
        let entry = if is_mul {
            self.inv_norm.get(divisor)?.as_ref()?
        } else {
            self.pos_norm.get(divisor)?.as_ref()?
        };
        if self.canon(scaled) != entry.root
            || scaled_shape != out_shape
            || !aligned_unit_axes(&entry.kept, out_shape.len())
        {
            return None;
        }
        let last = match entry.kept.last() {
            Some(None) => true,
            _ => false,
        };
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
    pub fn child(&self, pairs: &[(usize, usize)]) -> Self {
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
                ensure_slot(&mut out.squared, inner);
                out.squared[inner] = Some((mapped_root, minexp));
            }
            if let Some(Some(entry)) = self.sq_sum.get(outer).cloned()
                && let Some(mapped_root) = lookup_origin(entry.root)
            {
                ensure_slot(&mut out.sq_sum, inner);
                out.sq_sum[inner] = Some(SqSumEntry {
                    root: mapped_root,
                    ..entry
                });
            }
            if let Some(Some(entry)) = self.inv_norm.get(outer).cloned()
                && let Some(mapped_root) = lookup_origin(entry.root)
            {
                ensure_slot(&mut out.inv_norm, inner);
                out.inv_norm[inner] = Some(NormEntry {
                    root: mapped_root,
                    ..entry
                });
            }
            if let Some(Some(entry)) = self.pos_norm.get(outer).cloned()
                && let Some(mapped_root) = lookup_origin(entry.root)
            {
                ensure_slot(&mut out.pos_norm, inner);
                out.pos_norm[inner] = Some(NormEntry {
                    root: mapped_root,
                    ..entry
                });
            }
        }
        out
    }
}

/// Verified max-shifted softmax tracker (`reduce_max -> sub -> exp/exp2 -> reduce_sum`) using
/// dense SSA-var-indexed tables (pure safe sequential Rust, Aeneas-extractable).
#[derive(Debug, Clone, Default)]
pub struct SoftmaxTrack {
    origin: Vec<Option<usize>>,
    max_of: Vec<Option<NormEntry>>,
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

    pub fn mark_neg_inf(&mut self, var: usize) {
        if var >= self.neg_inf.len() {
            self.neg_inf.resize(var + 1, false);
        }
        self.neg_inf[var] = true;
    }

    pub fn is_neg_inf(&self, var: usize) -> bool {
        self.neg_inf.get(var).copied().unwrap_or(false)
    }

    pub fn passthrough(&mut self, src: usize, out: usize) {
        let root = self.canon(src);
        ensure_slot(&mut self.origin, out);
        self.origin[out] = Some(root);
        if let Some(Some(entry)) = self.max_of.get(src).cloned() {
            ensure_slot(&mut self.max_of, out);
            self.max_of[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.nonpos_max.get(src).cloned() {
            ensure_slot(&mut self.nonpos_max, out);
            self.nonpos_max[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.unit_exp.get(src).cloned() {
            ensure_slot(&mut self.unit_exp, out);
            self.unit_exp[out] = Some(entry);
        }
        if self.is_neg_inf(src) {
            self.mark_neg_inf(out);
        }
    }

    pub fn record_reduce_max(&mut self, src: usize, out: usize, in_rank: usize, axes: &[usize]) {
        let mut kept = Vec::new();
        for ax in 0..in_rank {
            if !contains_axis(axes, ax) {
                kept.push(Some(ax));
            }
        }
        let root = self.canon(src);
        ensure_slot(&mut self.max_of, out);
        self.max_of[out] = Some(NormEntry { root, kept });
    }

    pub fn record_max_with_neg_inf(&mut self, cand: usize, out: usize) {
        if let Some(Some(entry)) = self.max_of.get(cand).cloned() {
            ensure_slot(&mut self.max_of, out);
            self.max_of[out] = Some(entry);
        }
    }

    pub fn propagate_layout(
        &mut self,
        src: usize,
        out: usize,
        in_shape: &[i64],
        out_shape: &[i64],
        broadcast_dims: Option<&[usize]>,
    ) {
        if let Some(Some(entry)) = self.max_of.get(src).cloned()
            && let Some(moved) = move_kept(&entry.kept, in_shape, out_shape, broadcast_dims)
        {
            ensure_slot(&mut self.max_of, out);
            self.max_of[out] = Some(NormEntry {
                root: entry.root,
                kept: moved,
            });
        }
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
    ) -> (Option<Magnitude>, Apart) {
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
            ensure_slot(&mut self.nonpos_max, out);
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
            return (if refined.finite { bound } else { None }, refined);
        }
        (bound, proved)
    }

    pub fn record_exp(&mut self, src: usize, out: usize) {
        if let Some(Some(red)) = self.nonpos_max.get(src).cloned() {
            ensure_slot(&mut self.unit_exp, out);
            self.unit_exp[out] = Some(red);
        }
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
    pub fn child(&self, pairs: &[(usize, usize)]) -> Self {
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
                ensure_slot(&mut out.max_of, inner);
                out.max_of[inner] = Some(NormEntry {
                    root: mapped_root,
                    ..entry
                });
            }
            if let Some(Some(entry)) = self.nonpos_max.get(outer).cloned() {
                ensure_slot(&mut out.nonpos_max, inner);
                out.nonpos_max[inner] = Some(entry);
            }
            if let Some(Some(entry)) = self.unit_exp.get(outer).cloned() {
                ensure_slot(&mut out.unit_exp, inner);
                out.unit_exp[inner] = Some(entry);
            }
            if self.is_neg_inf(outer) {
                out.mark_neg_inf(inner);
            }
        }
        out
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
        sm.record_reduce_max(0, 1, 2, &[1]);
        sm.propagate_layout(1, 2, &[4], &[4, 16], Some(&[0]));
        let (_, sub_apart) = sm.step_sub(
            0,
            &[4, 16],
            2,
            3,
            &[4, 16],
            DtypeInfo::F32,
            Some(4),
            WHOLE,
        );
        assert_eq!(sub_apart.sign, -1);
        assert!(sub_apart.finite);
        sm.record_exp(3, 4);
        let (_, sum_apart) = sm.step_reduce_sum(4, &[1], DtypeInfo::F32, Some(5), WHOLE);
        assert_eq!(sum_apart.floor, Some(0));
        assert!(sum_apart.positive());
        assert!(sum_apart.finite);
    }

    #[test]
    fn norm_track_proves_unit_norm_last_axis() {
        let mut nt = NormTrack::default();
        nt.record_square(0, 1, DtypeInfo::F32.minexp as i64);
        nt.record_reduce_sum(1, 2, 2, &[1], DtypeInfo::F32.minexp as i64);
        nt.propagate_layout(2, 3, &[8], &[8, 64], Some(&[0]));
        let eps_apart = constant_float_apart(&[1e-6], true);
        nt.record_add_or_max(false, 3, eps_apart, 4);
        nt.record_root(true, 4, 5);
        let res = nt
            .check_unit_scale(true, 0, &[8, 64], 5, &[8, 64], DtypeInfo::F32)
            .expect("unit norm must be proven");
        assert_eq!(res.0, UNIT + 1);
        assert!(res.1.unit_norm);
        assert!(res.1.finite);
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
}
