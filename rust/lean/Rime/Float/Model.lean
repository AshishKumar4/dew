module
public import Aeneas
public import Mathlib.Data.Int.Log
public import Mathlib.Data.Rat.Floor
@[expose] public section

/-!
# IEEE 754 binary floating point, as Rust's `f32` and `f64` compute it

A datum is its bit pattern (`IEEEFloat.bits`). Every operation is defined from its exact result:
a finite datum denotes a rational (`toRat`), an exact rational result is rounded to the nearest
datum with ties to even (`round`, overflowing to infinity and underflowing to a signed zero), and
infinities, signed zeros and NaN follow IEEE 754-2019 §6 and §7, with Rust's `max`/`min`
returning the operand that is not NaN.

Rust leaves two things unspecified, and this model leaves them to opaque functions about which
nothing is known, so a theorem proved here holds for every choice a compiled program makes:
the sign and payload of a NaN an operation produces (RFC 3514; `nanChoice`), and which of `+0` and
`-0` `max` and `min` return when both are zero (`zeroChoice`).

The assumption this model carries is that rustc, LLVM and the target implement binary32 and
binary64 arithmetic in round-to-nearest-even without flushing subnormals, as Rust documents for
every target Rime builds on.
-/

namespace Aeneas.Std

set_option linter.dupNamespace false

/-- An IEEE 754 binary interchange format: `e` exponent bits and `m` trailing significand bits. -/
structure FloatFormat where
  e : ℕ
  m : ℕ

abbrev binary32 : FloatFormat := ⟨8, 23⟩
abbrev binary64 : FloatFormat := ⟨11, 52⟩

namespace FloatFormat

variable (f : FloatFormat)

/-- The width of a datum in bits. -/
abbrev width : ℕ := f.e + f.m + 1

/-- The biased exponent of infinities and NaNs: all ones. -/
def top : ℕ := 2 ^ f.e - 1

/-- The exponent bias. -/
def bias : ℕ := 2 ^ (f.e - 1) - 1

/-- The exponent of the unit of a subnormal's (and the smallest normal binade's) significand. -/
def qmin : ℤ := 1 - (f.bias : ℤ) - f.m

end FloatFormat

/-- A datum of format `f`. -/
structure IEEEFloat (f : FloatFormat) where
  bits : BitVec f.width

abbrev F32 := IEEEFloat binary32
abbrev F64 := IEEEFloat binary64

def F32.ofBits (b : BitVec 32) : F32 := ⟨b⟩
def F64.ofBits (b : BitVec 64) : F64 := ⟨b⟩

namespace IEEEFloat

variable {f : FloatFormat}

/-- The biased exponent field. -/
def expField (x : IEEEFloat f) : ℕ := x.bits.toNat / 2 ^ f.m % 2 ^ f.e

/-- The trailing significand field. -/
def fracField (x : IEEEFloat f) : ℕ := x.bits.toNat % 2 ^ f.m

/-- The sign bit. -/
def sign (x : IEEEFloat f) : Bool := decide (2 ^ (f.e + f.m) ≤ x.bits.toNat)

def isNaN (x : IEEEFloat f) : Bool := x.expField == f.top && x.fracField != 0
def isInf (x : IEEEFloat f) : Bool := x.expField == f.top && x.fracField == 0
def isFinite (x : IEEEFloat f) : Bool := x.expField != f.top
def isZero (x : IEEEFloat f) : Bool := x.expField == 0 && x.fracField == 0

/-- The significand of a finite datum, its hidden bit included where it is normal. -/
def mant (x : IEEEFloat f) : ℕ := if x.expField = 0 then x.fracField else x.fracField + 2 ^ f.m

/-- The exponent of the unit of a finite datum's significand. -/
def expo (x : IEEEFloat f) : ℤ := (if x.expField = 0 then 1 else (x.expField : ℤ)) + f.qmin - 1

/-- The exact value of a finite datum; both zeros are `0`. -/
def toRat (x : IEEEFloat f) : ℚ := (if x.sign then -1 else 1) * (x.mant : ℚ) * (2 : ℚ) ^ x.expo

/-- The datum of sign `s`, biased exponent `e` and trailing significand `t`. -/
def ofFields (s : Bool) (e t : ℕ) : IEEEFloat f :=
  ⟨BitVec.ofNat _ ((if s then 2 ^ (f.e + f.m) else 0) + e % 2 ^ f.e * 2 ^ f.m + t % 2 ^ f.m)⟩

def zero (s : Bool) : IEEEFloat f := ofFields s 0 0
def inf (s : Bool) : IEEEFloat f := ofFields s f.top 0

/-- Which quiet NaN an operation on `x` and `y` returns: its sign and payload. Rust leaves both
unspecified (RFC 3514), so nothing is known of this choice. -/
opaque nanChoice (f : FloatFormat) : IEEEFloat f → IEEEFloat f → Bool × ℕ

/-- The quiet NaN an operation on `x` and `y` returns. -/
def nan (x y : IEEEFloat f) : IEEEFloat f :=
  let c := nanChoice f x y
  ofFields c.1 f.top (2 ^ (f.m - 1) + c.2 % 2 ^ (f.m - 1))

/-- `q` rounded to the nearest natural number, ties to even (`0 ≤ q`). -/
def rne (q : ℚ) : ℕ :=
  let n := ⌊q⌋₊
  if q - n < 1 / 2 then n else if 1 / 2 < q - n then n + 1 else if n % 2 = 0 then n else n + 1

/-- The exponent of the quantum of the binade holding the positive magnitude `a`, never below the
subnormals'. -/
def quantum (f : FloatFormat) (a : ℚ) : ℤ := max (Int.log 2 a - f.m) f.qmin

/-- The datum `±m · 2^q`, for a significand `m ≤ 2^(f.m+1)` rounded at quantum `q ≥ qmin`: a
significand carried to `2^(f.m+1)` renormalises, and a biased exponent reaching `top` overflows to
infinity. -/
def encode (s : Bool) (m : ℕ) (q : ℤ) : IEEEFloat f :=
  if m = 0 then zero s
  else
    let m' := if m = 2 ^ (f.m + 1) then 2 ^ f.m else m
    let q' := if m = 2 ^ (f.m + 1) then q + 1 else q
    if m' < 2 ^ f.m then ofFields s 0 m'
    else
      let e := q' - f.qmin + 1
      if (f.top : ℤ) ≤ e then inf s else ofFields s e.toNat (m' - 2 ^ f.m)

/-- The datum nearest the rational `q`, ties to even, overflowing to infinity and underflowing to
a zero of `q`'s sign; an exact `0` is `zero z`. -/
def round (q : ℚ) (z : Bool) : IEEEFloat f :=
  if q = 0 then zero z
  else
    let a := |q|
    let e := quantum f a
    encode (decide (q < 0)) (rne (a / 2 ^ e)) e

def neg (x : IEEEFloat f) : IEEEFloat f := ofFields (!x.sign) x.expField x.fracField
def abs (x : IEEEFloat f) : IEEEFloat f := ofFields false x.expField x.fracField

def add (x y : IEEEFloat f) : IEEEFloat f :=
  if x.isNaN || y.isNaN then nan x y
  else if x.isInf then (if y.isInf && x.sign != y.sign then nan x y else x)
  else if y.isInf then y
  else
    let r := x.toRat + y.toRat
    if r = 0 then zero (x.isZero && y.isZero && x.sign && y.sign) else round r false

def sub (x y : IEEEFloat f) : IEEEFloat f := add x (neg y)

def mul (x y : IEEEFloat f) : IEEEFloat f :=
  let s := x.sign != y.sign
  if x.isNaN || y.isNaN then nan x y
  else if x.isInf || y.isInf then (if x.isZero || y.isZero then nan x y else inf s)
  else
    let r := x.toRat * y.toRat
    if r = 0 then zero s else round r false

def div (x y : IEEEFloat f) : IEEEFloat f :=
  let s := x.sign != y.sign
  if x.isNaN || y.isNaN then nan x y
  else if x.isInf then (if y.isInf then nan x y else inf s)
  else if y.isInf then zero s
  else if y.isZero then (if x.isZero then nan x y else inf s)
  else
    let r := x.toRat / y.toRat
    if r = 0 then zero s else round r false

/-- The quotient of a rational, truncated toward zero. -/
def truncRat (q : ℚ) : ℤ := if 0 ≤ q then ⌊q⌋ else ⌈q⌉

/-- Rust's `%`: `x - trunc(x / y) * y`, exact, with `x`'s sign where it is zero. -/
def rem (x y : IEEEFloat f) : IEEEFloat f :=
  if x.isNaN || y.isNaN || x.isInf || y.isZero then nan x y
  else if y.isInf then x
  else
    let r := x.toRat - truncRat (x.toRat / y.toRat) * y.toRat
    if r = 0 then zero x.sign else round r false

/-- `x < y`, ordering data that are not NaN as extended reals (`-0 = +0`); false where either is
NaN. -/
def lt (x y : IEEEFloat f) : Bool :=
  if x.isNaN || y.isNaN then false
  else if x.isInf then x.sign && !(y.isInf && y.sign)
  else if y.isInf then !y.sign
  else decide (x.toRat < y.toRat)

def le (x y : IEEEFloat f) : Bool := !(x.isNaN || y.isNaN) && !(lt y x)

/-- IEEE equality: false where either is NaN, true between `+0` and `-0`. -/
def eq (x y : IEEEFloat f) : Bool := le x y && le y x

instance : LT (IEEEFloat f) := ⟨fun x y => x.lt y = true⟩
instance : LE (IEEEFloat f) := ⟨fun x y => x.le y = true⟩
instance (x y : IEEEFloat f) : Decidable (x < y) := inferInstanceAs (Decidable (x.lt y = true))
instance (x y : IEEEFloat f) : Decidable (x ≤ y) := inferInstanceAs (Decidable (x.le y = true))
instance : BEq (IEEEFloat f) := ⟨eq⟩

/-- Which of `+0` and `-0` (`x` or `y`) Rust's `max` or `min` returns, which it leaves
unspecified, so nothing is known of this choice. -/
opaque zeroChoice (f : FloatFormat) : IEEEFloat f → IEEEFloat f → Bool

/-- Rust's `max`: the operand that is not NaN where one is, the greater otherwise. -/
def max (x y : IEEEFloat f) : IEEEFloat f :=
  if x.isNaN then (if y.isNaN then nan x y else y)
  else if y.isNaN then x
  else if lt x y then y
  else if lt y x then x
  else if x.sign != y.sign then (if zeroChoice f x y then x else y)
  else x

/-- Rust's `min`: the operand that is not NaN where one is, the lesser otherwise. -/
def min (x y : IEEEFloat f) : IEEEFloat f :=
  if x.isNaN then (if y.isNaN then nan x y else y)
  else if y.isNaN then x
  else if lt x y then x
  else if lt y x then y
  else if x.sign != y.sign then (if zeroChoice f x y then x else y)
  else x

/-- `n as` a float of format `f`. -/
def ofInt (f : FloatFormat) (n : ℤ) : IEEEFloat f := round n false

def ofIScalar (f : FloatFormat) {ty : IScalarTy} (x : IScalar ty) : IEEEFloat f := ofInt f x.val
def ofUScalar (f : FloatFormat) {ty : UScalarTy} (x : UScalar ty) : IEEEFloat f := ofInt f x.val

/-- Rust's float-to-integer `as` into `[lo, hi]`: toward zero, saturating, NaN to zero. -/
def toIntSat (lo hi : ℤ) (x : IEEEFloat f) : ℤ :=
  if x.isNaN then 0
  else if x.isInf then (if x.sign then lo else hi)
  else Max.max lo (Min.min hi (truncRat x.toRat))

def toIScalar (ty : IScalarTy) (x : IEEEFloat f) : IScalar ty :=
  ⟨BitVec.ofInt _ (toIntSat (IScalar.min ty) (IScalar.max ty) x)⟩

def toUScalar (ty : UScalarTy) (x : IEEEFloat f) : UScalar ty :=
  ⟨BitVec.ofNat _ (toIntSat 0 (UScalar.max ty) x).toNat⟩

/-- Which quiet NaN converting the NaN `x` to format `g` returns, unspecified like `nanChoice`. -/
opaque convertNanChoice (f g : FloatFormat) : IEEEFloat f → Bool × ℕ

/-- Rust's `as` between float formats: a NaN stays a NaN, every other datum rounds its value. -/
def convert (g : FloatFormat) (x : IEEEFloat f) : IEEEFloat g :=
  if x.isNaN then
    let c := convertNanChoice f g x
    ofFields c.1 g.top (2 ^ (g.m - 1) + c.2 % 2 ^ (g.m - 1))
  else if x.isInf then inf x.sign
  else round x.toRat x.sign

end IEEEFloat

/-! Rust's `f64` methods and trait impls, as the extraction names them. -/

def core.f64.max (x y : F64) : F64 := IEEEFloat.max x y
def core.f64.min (x y : F64) : F64 := IEEEFloat.min x y
def core.f64.abs (x : F64) : F64 := IEEEFloat.abs x
def core.f64.is_nan (x : F64) : Bool := x.isNaN
def core.f64.is_infinite (x : F64) : Bool := x.isInf
def core.f64.is_finite (x : F64) : Bool := x.isFinite
def core.f64.to_bits (x : F64) : U64 := ⟨x.bits⟩
def core.f64.from_bits (b : U64) : F64 := ⟨b.bv⟩

def core.clone.impls.CloneF64.clone (x : F64) : F64 := x

@[reducible] def core.clone.CloneF64 : core.clone.Clone F64 := {
  clone := fun x => .ok x
  clone_from := fun _ x => .ok x
}

@[reducible] def core.marker.CopyF64 : core.marker.Copy F64 := {
  cloneInst := core.clone.CloneF64
}

def core.cmp.impls.PartialEqF64.eq (x y : F64) : Result Bool := .ok (x == y)

@[reducible] def core.cmp.PartialEqF64 : core.cmp.PartialEq F64 F64 := {
  eq := core.cmp.impls.PartialEqF64.eq
}

end Aeneas.Std
