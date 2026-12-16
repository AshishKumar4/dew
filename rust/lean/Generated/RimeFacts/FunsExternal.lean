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

/-- `f64::from(u32)`: the integer, exactly. -/
def F64.Insts.CoreConvertFromU32.from (x : Std.U32) : Result F64 :=
  ok (IEEEFloat.ofUScalar binary64 x)

/-- `f64::default()`: `+0.0`. -/
def F64.Insts.CoreDefaultDefault.default : Result F64 := ok (IEEEFloat.zero false)

/-- `f64::INFINITY` and `f64::NEG_INFINITY`. -/
def core.f64.F64.INFINITY : Result F64 := ok (IEEEFloat.inf false)
def core.f64.F64.NEG_INFINITY : Result F64 := ok (IEEEFloat.inf true)

def core.num.niche_types.NonZeroU32Inner.Insts.CoreCloneClone.clone
    (x : core.num.niche_types.NonZeroU32Inner) : Result core.num.niche_types.NonZeroU32Inner :=
  ok x

/-- `Option::or`: the first that is `Some`. -/
def core.option.Option.or {T : Type} (a b : Option T) : Result (Option T) := ok (a.or b)

/-- `Vec::truncate`: the first `len` elements, all of them where there are fewer. -/
def alloc.vec.Vec.truncate {T : Type} (_A : Type) (v : alloc.vec.Vec T) (len : Std.Usize) :
    Result (alloc.vec.Vec T) :=
  ok (alloc.vec.Vec.from (v.val.take len.val)
    (by simp only [List.length_take]; exact le_trans (Nat.min_le_right _ _) v.property))

/-- `Vec::default()`: empty. -/
def alloc.vec.Vec.Insts.CoreDefaultDefault.default (T : Type) : Result (alloc.vec.Vec T) :=
  ok (alloc.vec.Vec.new T)

-- The facts an accessor's reading returns are data like any other.
deriving instance Inhabited for catalog.Multiprocessor, catalog.Control, catalog.IsaLegality,
  catalog.ArchitectureRates, catalog.Architecture, catalog.Measured, catalog.Clocked

/-! `TargetSpec`'s accessors, which read the target facts' tables (maps and strings no theorem
inspects): each returns a value about which nothing is known (`<accessor>.read`), so what is proved of
the pricing holds for whatever facts a target states. That each returns, never panicking, is read off
its Rust: none indexes, unwraps or does arithmetic that can overflow (catalog.rs, `impl TargetSpec`). -/

opaque catalog.TargetSpec.is_tpu.read : catalog.TargetSpec → Bool
def catalog.TargetSpec.is_tpu (a0 : catalog.TargetSpec) : Result Bool := ok (catalog.TargetSpec.is_tpu.read a0)
opaque catalog.TargetSpec.architecture.read : catalog.TargetSpec → catalog.Architecture
def catalog.TargetSpec.architecture (a0 : catalog.TargetSpec) : Result catalog.Architecture := ok (catalog.TargetSpec.architecture.read a0)
opaque catalog.TargetSpec.bf16_peak.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.bf16_peak (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.bf16_peak.read a0)
opaque catalog.TargetSpec.fp8_peak.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.fp8_peak (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.fp8_peak.read a0)
opaque catalog.TargetSpec.clocks.read : catalog.TargetSpec → catalog.Clocked
def catalog.TargetSpec.clocks (a0 : catalog.TargetSpec) : Result catalog.Clocked := ok (catalog.TargetSpec.clocks.read a0)
opaque catalog.TargetSpec.memory_rate.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.memory_rate (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.memory_rate.read a0)
opaque catalog.TargetSpec.loaded_clock_hz.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.loaded_clock_hz (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.loaded_clock_hz.read a0)
opaque catalog.TargetSpec.step_seconds.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.step_seconds (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.step_seconds.read a0)
opaque catalog.TargetSpec.kernel_step_seconds.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.kernel_step_seconds (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.kernel_step_seconds.read a0)
opaque catalog.TargetSpec.product_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.product_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.product_latency.read a0)
opaque catalog.TargetSpec.mma_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.mma_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.mma_latency.read a0)
opaque catalog.TargetSpec.store_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.store_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.store_latency.read a0)
opaque catalog.TargetSpec.store_reduce_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.store_reduce_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.store_reduce_latency.read a0)
opaque catalog.TargetSpec.fence_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.fence_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.fence_latency.read a0)
opaque catalog.TargetSpec.barrier_seconds.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.barrier_seconds (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.barrier_seconds.read a0)
opaque catalog.TargetSpec.l2_rate.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.l2_rate (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.l2_rate.read a0)
opaque catalog.TargetSpec.copy_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.copy_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.copy_latency.read a0)
opaque catalog.TargetSpec.fixed_seconds.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.fixed_seconds (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.fixed_seconds.read a0)
opaque catalog.TargetSpec.launch_seconds.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.launch_seconds (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.launch_seconds.read a0)
opaque catalog.TargetSpec.tensor_rate.read : catalog.TargetSpec → Str → (Option F64)
def catalog.TargetSpec.tensor_rate (a0 : catalog.TargetSpec) (a1 : Str) : Result (Option F64) := ok (catalog.TargetSpec.tensor_rate.read a0 a1)
