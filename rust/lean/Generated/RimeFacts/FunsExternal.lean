-- The models of the external functions `rime_facts`'s extracted chain calls (FunsExternal.template):
-- each the function core documents, or an uninterpreted one where no theorem reads its result.
module
public import Aeneas
public import RimeFacts.Types
@[expose] public section
open Aeneas Aeneas.Std Result rime_facts

def core.num.nonzero.NonZeroU64NonZeroU64Inner.Insts.CoreConvertFromNonZeroU32NonZeroU32Inner.from
    (x : core.num.nonzero.NonZero Std.U32 core.num.niche_types.NonZeroU32Inner) :
    Result (core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) :=
  ok (UScalar.cast .U64 x)

/-- `str`'s `Display`, which only error messages call. -/
opaque Str.Insts.CoreFmtDisplay.fmt :
    Str → core.fmt.Formatter → Result ((core.result.Result Unit core.fmt.Error) × core.fmt.Formatter)

/-- `i64::saturating_mul`: the product, clamped to `i64`'s range. -/
def core.num.I64.saturating_mul (x y : Std.I64) : Result Std.I64 :=
  ok ⟨BitVec.ofInt _ (Max.max (IScalar.min .I64) (Min.min (IScalar.max .I64) (x.val * y.val)))⟩

/-- `i64::unsigned_abs`: the magnitude, as `u64`. -/
def core.num.I64.unsigned_abs (x : Std.I64) : Result Std.U64 :=
  ok ⟨BitVec.ofNat _ x.val.natAbs⟩

def core.num.niche_types.NonZeroU64Inner.Insts.CoreCloneClone.clone
    (x : core.num.niche_types.NonZeroU64Inner) : Result core.num.niche_types.NonZeroU64Inner :=
  ok x

/-- `NonZero::get`: the value. -/
def core.num.nonzero.NonZero.get {T : Type} {Inner : Type}
    (_ : core.num.nonzero.ZeroablePrimitive T Inner) (x : core.num.nonzero.NonZero T Inner) :
    Result T :=
  ok x

/-- `NonZero<u64>::saturating_mul`: the product, clamped to `u64`'s range. -/
def core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_mul
    (x y : core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) :
    Result (core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) :=
  ok ⟨BitVec.ofNat _ (Min.min (UScalar.max .U64) (x.val * y.val))⟩

/-- `NonZero<u64>::MIN`: one. -/
def core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN :
    Result (core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) :=
  ok 1#u64

/-- `NonZero<u64>::saturating_add`: the sum, clamped to `u64`'s range. -/
def core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add
    (x : core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) (y : Std.U64) :
    Result (core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) :=
  ok (UScalar.saturating_add x y)

/-- `str == str`: equality of their bytes. -/
def Str.Insts.CoreCmpPartialEqStr.eq (a b : Str) : Result Bool :=
  ok (decide ((a : Slice Std.U8) = b))

/-- `ToString::to_string`, which only error messages call. -/
opaque alloc.string.ToString.Blanket.to_string {T : Type} :
    core.fmt.Display T → T → Result String
