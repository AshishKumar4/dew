import RimeFacts.Funs

/-!
# Waves of a launch (`rime_facts::work`, `rime_facts::catalog`)

`spread` is the exact ceiling of a quotient for every `i64`; `wave`, `busiest_programs` and
`waved_spans` compute their counts exactly wherever the result fits, saturate at their type's
bound beyond it, and never fail: no division by zero (every divisor is a `NonZero`) and no
overflow (every product saturates). `waved_spans` returns the fewest splits of least price, its
loop bounded by the splits left to try.
-/

open Aeneas Aeneas.Std Result rime_facts

namespace Rime.Facts

/-- A nonzero count of `u64`, as the extraction names `NonZero<u64>`. -/
abbrev NZ64 := core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner
/-- A nonzero count of `u32`, as the extraction names `NonZero<u32>`. -/
abbrev NZ32 := core.num.nonzero.NonZero Std.U32 core.num.niche_types.NonZeroU32Inner

/-- Rust's truncating remainder by a positive `o` has the dividend's sign and is smaller than `o`. -/
theorem tmod_bounds (p o : ℤ) (ho : 0 < o) :
    (0 ≤ p → 0 ≤ Int.tmod p o ∧ Int.tmod p o < o) ∧ (p < 0 → -o < Int.tmod p o ∧ Int.tmod p o ≤ 0) := by
  refine ⟨fun hp => ⟨Int.tmod_nonneg o hp, Int.tmod_lt_of_pos p ho⟩, fun hp => ?_⟩
  have h1 := Int.tmod_lt_of_pos (-p) ho
  have h2 := Int.tmod_nonneg o (show 0 ≤ -p by omega)
  rw [Int.neg_tmod] at h1 h2
  omega

/-- The ceiling of `p / o` from Rust's truncating quotient and remainder, for a positive `o`. -/
theorem ceil_div_eq_tdiv (p o : ℤ) (ho : 0 < o) :
    ⌈(p : ℚ) / o⌉ = Int.tdiv p o + if 0 < Int.tmod p o then 1 else 0 := by
  have hdm := Int.mul_tdiv_add_tmod p o
  have hlt := Int.tmod_lt_of_pos p ho
  obtain ⟨hnn, hnp⟩ := tmod_bounds p o ho
  have hoq : (0 : ℚ) < o := by exact_mod_cast ho
  rw [Int.ceil_eq_iff, lt_div_iff₀ hoq, div_le_iff₀ hoq]
  have hp : (p : ℚ) = o * Int.tdiv p o + Int.tmod p o := by exact_mod_cast hdm.symm
  have hr : ((Int.tmod p o : ℤ) : ℚ) < o := by exact_mod_cast hlt
  rw [hp]
  split
  · rename_i hpos
    have : ((Int.tmod p o : ℤ) : ℚ) > 0 := by exact_mod_cast hpos
    constructor <;> push_cast <;> nlinarith
  · rename_i hpos
    have hle : Int.tmod p o ≤ 0 := by omega
    have hle' : ((Int.tmod p o : ℤ) : ℚ) ≤ 0 := by exact_mod_cast hle
    have hgt : ((Int.tmod p o : ℤ) : ℚ) > -o := by
      by_cases hp0 : 0 ≤ p
      · have := (hnn hp0).1
        have h0 : Int.tmod p o = 0 := by omega
        rw [h0]; push_cast; linarith
      · exact_mod_cast (hnp (by omega)).1
    constructor <;> push_cast <;> nlinarith

/-- The ceiling of a quotient by a positive count lies between the dividend and zero (or one). -/
theorem ceil_div_bounds (p o : ℤ) (ho : 0 < o) :
    min p 0 ≤ ⌈(p : ℚ) / o⌉ ∧ ⌈(p : ℚ) / o⌉ ≤ max p 1 := by
  have hoq : (0 : ℚ) < o := by exact_mod_cast ho
  have ho1 : (1 : ℚ) ≤ o := by exact_mod_cast ho
  constructor
  · rw [Int.le_ceil_iff]
    rcases le_total p 0 with hp | hp
    · rw [min_eq_left hp]
      have : (p : ℚ) ≤ 0 := by exact_mod_cast hp
      rw [lt_div_iff₀ hoq]; nlinarith
    · rw [min_eq_right hp]
      have : (0 : ℚ) ≤ p := by exact_mod_cast hp
      push_cast
      have : (0 : ℚ) ≤ p / o := div_nonneg this hoq.le
      linarith
  · rw [Int.ceil_le, div_le_iff₀ hoq]
    rcases le_total p 1 with hp | hp
    · rw [max_eq_right hp]
      rcases le_total p 0 with hp0 | hp0
      · have : (p : ℚ) ≤ 0 := by exact_mod_cast hp0
        push_cast; nlinarith
      · have : p = 0 ∨ p = 1 := by omega
        rcases this with h | h <;> subst h <;> push_cast <;> linarith
    · rw [max_eq_left hp]
      have : (1 : ℚ) ≤ p := by exact_mod_cast hp
      nlinarith


/-- The bounds of an `i64`, as numbers. -/
theorem i64_bounds (x : Std.I64) : -2 ^ 63 ≤ x.val ∧ x.val < 2 ^ 63 := by
  simpa using x.hBounds

/-- Widening an `i64` keeps its value. -/
theorem i64_cast_i128 (x : Std.I64) : ((IScalar.cast .I128 x : Std.I128) : ℤ) = x.val := by
  apply IScalar.val_mod_pow_greater_numBits; decide

/-- Narrowing an `i128` within `i64`'s range keeps its value. -/
theorem i128_cast_i64 (x : Std.I128) (h1 : -2 ^ 63 ≤ x.val) (h2 : x.val < 2 ^ 63) :
    ((IScalar.cast .I64 x : Std.I64) : ℤ) = x.val := by
  apply IScalar.val_mod_pow_inBounds <;> simpa using ‹_›

/-- A `u64` within a signed type's range keeps its value cast into it. -/
theorem u64_hcast_val (ty : IScalarTy) (x : Std.U64) (h : (x.val : ℤ) ≤ IScalar.max ty) :
    ((UScalar.hcast ty x : IScalar ty) : ℤ) = x.val := by
  simpa [lift, WP.spec_ok] using UScalar.hcast_inBounds_spec ty x h

/-- `i64::unsigned_abs`: the magnitude, as `u64`. -/
@[step]
theorem unsigned_abs_spec (x : Std.I64) :
    core.num.I64.unsigned_abs x ⦃ r => r.val = x.val.natAbs ⦄ := by
  have := i64_bounds x
  simp only [core.num.I64.unsigned_abs, WP.spec_ok, UScalar.val, BitVec.toNat_ofNat,
    UScalarTy.U64_numBits_eq]
  apply Nat.mod_eq_of_lt; omega

theorem u64_saturating_add_val (x y : Std.U64) :
    ((UScalar.saturating_add x y : Std.U64) : ℕ) = min U64.max (x.val + y.val) := by
  have h : U64.max < 2 ^ 64 := by simp [U64.max_eq]
  simp only [UScalar.saturating_add, UScalar.val, BitVec.toNat_ofNat, UScalar.max_UScalarTy_U64_eq,
    UScalarTy.U64_numBits_eq]
  apply Nat.mod_eq_of_lt
  omega

/-- `NonZero<u64>::saturating_add`: the sum, clamped to `u64`'s range. -/
@[step]
theorem nz64_saturating_add_spec (x : NZ64) (y : Std.U64) :
    core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add x y
      ⦃ r => r.val = min U64.max (x.val + y.val) ⦄ := by
  simp only [core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add, WP.spec_ok,
    u64_saturating_add_val]

/-- `NonZero<u64>::saturating_mul`: the product, clamped to `u64`'s range. -/
@[step]
theorem nz64_saturating_mul_spec (x y : NZ64) :
    core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_mul x y
      ⦃ r => r.val = min U64.max (x.val * y.val) ⦄ := by
  have h : U64.max < 2 ^ 64 := by simp [U64.max_eq]
  simp only [core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_mul, WP.spec_ok, UScalar.val,
    BitVec.toNat_ofNat, UScalar.max_UScalarTy_U64_eq, UScalarTy.U64_numBits_eq]
  apply Nat.mod_eq_of_lt
  omega

/-- `i64::saturating_mul`: the product, clamped to `i64`'s range. -/
@[step]
theorem i64_saturating_mul_spec (x y : Std.I64) :
    core.num.I64.saturating_mul x y ⦃ r => r.val = max I64.min (min I64.max (x.val * y.val)) ⦄ := by
  have h1 : I64.min = -2 ^ 63 := by simp [I64.min_eq]
  have h2 : I64.max = 2 ^ 63 - 1 := by simp [I64.max_eq]
  simp only [core.num.I64.saturating_mul, WP.spec_ok, IScalar.val, BitVec.toInt_ofInt,
    IScalar.min_IScalarTy_I64_eq, IScalar.max_IScalarTy_I64_eq, IScalarTy.I64_numBits_eq]
  apply Int.bmod_eq_of_le <;> omega

/-- A positive product saturated into `i64` meets only its upper bound. -/
theorem i64_saturate_pos (x : ℤ) (h : 0 < x) : max I64.min (min I64.max x) = min I64.max x := by
  have h1 : I64.min = -2 ^ 63 := by simp [I64.min_eq]
  have h2 : I64.max = 2 ^ 63 - 1 := by simp [I64.max_eq]
  omega

/-- `spread(programs, over)` is `⌈programs / over⌉` for every `programs`, and never fails. -/
@[step]
theorem spread_spec (programs : Std.I64) (over : NZ64) (h : over.val ≠ 0) :
    work.spread programs over ⦃ r => (r.val : ℤ) = ⌈(programs.val : ℚ) / (over.val : ℤ)⌉ ⦄ := by
  have ho : (0 : ℤ) < over.val := by omega
  have hceil := ceil_div_eq_tdiv programs.val over.val ho
  have hb := ceil_div_bounds programs.val over.val ho
  have hp := i64_bounds programs
  have hu := u64_hcast_val .I128 over (by scalar_tac)
  have hi := i64_cast_i128 programs
  unfold work.spread core.num.nonzero.NonZero.get
  step*
  subst_vars
  rw [hi, hu] at whole_post rest_post
  split <;> rename_i hrest
  · have hr : (0 : ℤ) < rest.val := by scalar_tac
    have hc : whole.val + 1 = ⌈(programs.val : ℚ) / (over.val : ℤ)⌉ := by
      have := hceil; split at this <;> omega
    step as ⟨w1, hw1⟩
    · scalar_tac
    · rw [i128_cast_i64 w1 (by omega) (by omega)]; omega
  · have hr : ¬ (0 : ℤ) < rest.val := by scalar_tac
    have hc : whole.val = ⌈(programs.val : ℚ) / (over.val : ℤ)⌉ := by
      have := hceil; split at this <;> omega
    step*
    rw [i128_cast_i64 whole (by omega) (by omega)]; omega

/-- `at_least_one(count)` is `count`, or one where `count` is below one, and never fails. -/
@[step]
theorem at_least_one_spec (count : Std.I64) :
    work.at_least_one count ⦃ r => (r.val : ℤ) = max count.val 1 ⦄ := by
  have hc := i64_bounds count
  have hm : U64.max = 2 ^ 64 - 1 := by simp [U64.max_eq]
  unfold work.at_least_one core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN
  split <;> rename_i hgt
  · have hgt' : 1 < count.val := by scalar_tac
    have habs : (count.val.natAbs : ℤ) = count.val := Int.natAbs_of_nonneg (by omega)
    step*
    rw [hm] at r_post
    omega
  · have hgt' : ¬ 1 < count.val := by scalar_tac
    step*
    rw [hm] at r_post
    omega

/-- `wave(multiprocessors, resident)` is `resident` (at least one) times the multiprocessors (one
where the target states none), saturating at `u64::MAX`, nonzero, and never fails. -/
theorem wave_spec (multiprocessors : Option NZ32) (resident : Std.I64)
    (h : ∀ m, multiprocessors = some m → m.val ≠ 0) :
    work.wave multiprocessors resident ⦃ w =>
      (w.val : ℤ) = min (U64.max : ℤ) ((multiprocessors.elim 1 fun m => (m.val : ℤ)) * max resident.val 1)
      ∧ w.val ≠ 0 ⦄ := by
  have hr := i64_bounds resident
  have hm : U64.max = 2 ^ 64 - 1 := by simp [U64.max_eq]
  unfold work.wave
  step with at_least_one_spec as ⟨held, hheld⟩
  split
  · simp only [WP.spec_ok, Option.elim]
    omega
  · rename_i m
    have hm0 := h m rfl
    unfold core.num.nonzero.NonZeroU64NonZeroU64Inner.Insts.CoreConvertFromNonZeroU32NonZeroU32Inner.from
    step with nz64_saturating_mul_spec as ⟨w, hw⟩
    simp only [Option.elim, U32.cast_U64_val_eq] at hw ⊢
    have hh1 : 1 ≤ held.val := by omega
    have hprod : 1 ≤ held.val * m.val := Nat.one_le_iff_ne_zero.mpr (Nat.mul_ne_zero (by omega) hm0)
    constructor
    · rw [hw]; push_cast; rw [hheld, mul_comm]
    · rw [hw]; omega

/-- `busiest_programs(programs, wave_size, multiprocessors)`: the waves of `programs` (at least one)
times the first wave's programs on each multiprocessor, saturating at `i64::MAX`, and never fails. -/
theorem busiest_programs_spec (programs : Std.I64) (wave_size : NZ64) (multiprocessors : NZ32)
    (hw : wave_size.val ≠ 0) (hm : multiprocessors.val ≠ 0) :
    work.busiest_programs programs wave_size multiprocessors ⦃ r =>
      (r.val : ℤ) = min I64.max
        (⌈((max programs.val 1 : ℤ) : ℚ) / ((wave_size.val : ℤ) : ℚ)⌉
          * ⌈((min (max programs.val 1) (wave_size.val : ℤ) : ℤ) : ℚ)
              / ((multiprocessors.val : ℤ) : ℚ)⌉) ⦄ := by
  have hp := i64_bounds programs
  have hmax : I64.max = 2 ^ 63 - 1 := by simp [I64.max_eq]
  have hcm : ((UScalar.cast .U64 multiprocessors : Std.U64) : ℕ) = multiprocessors.val := by simp
  have hwb := wave_size.hBounds
  have hcq : (0 : ℚ) < ((max programs.val 1 : ℤ) : ℚ) := by
    exact_mod_cast (show (0 : ℤ) < max programs.val 1 by omega)
  have hwq : (0 : ℚ) < ((wave_size.val : ℤ) : ℚ) := by
    exact_mod_cast (show (0 : ℤ) < wave_size.val by omega)
  have hmq : (0 : ℚ) < ((multiprocessors.val : ℤ) : ℚ) := by
    exact_mod_cast (show (0 : ℤ) < multiprocessors.val by omega)
  have h2 : 0 < ⌈((max programs.val 1 : ℤ) : ℚ) / ((wave_size.val : ℤ) : ℚ)⌉ :=
    Int.ceil_pos.mpr (div_pos hcq hwq)
  unfold work.busiest_programs core.num.nonzero.NonZero.get
    core.num.nonzero.NonZeroU64NonZeroU64Inner.Insts.CoreConvertFromNonZeroU32NonZeroU32Inner.from
  step*
  have hc : (count : ℤ) = max programs.val 1 := by rw [count_post]; simp
  have habs : (count.val.natAbs : ℤ) = count.val := Int.natAbs_of_nonneg (by omega)
  split <;> rename_i hlt
  · have hlt' : count.val.natAbs < wave_size.val := by scalar_tac
    have hm' : min (max programs.val 1) (wave_size.val : ℤ) = max programs.val 1 :=
      min_eq_left (by omega)
    have h3 : 0 < ⌈((max programs.val 1 : ℤ) : ℚ) / ((multiprocessors.val : ℤ) : ℚ)⌉ :=
      Int.ceil_pos.mpr (div_pos hcq hmq)
    step*
    rw [r_post, i2_post, i3_post, hcm, hc, hm']
    exact i64_saturate_pos _ (mul_pos h2 h3)
  · have hlt' : ¬ count.val.natAbs < wave_size.val := by scalar_tac
    have hwc := u64_hcast_val .I64 wave_size (by scalar_tac)
    have hm' : min (max programs.val 1) (wave_size.val : ℤ) = wave_size.val :=
      min_eq_right (by omega)
    have h3 : 0 < ⌈((wave_size.val : ℤ) : ℚ) / ((multiprocessors.val : ℤ) : ℚ)⌉ :=
      Int.ceil_pos.mpr (div_pos hwq hmq)
    step*
    rw [r_post, i2_post, i3_post, hcm, hc, hwc, hm']
    exact i64_saturate_pos _ (mul_pos h2 h3)

/-- The price `waved_spans` minimises over its splits `count`, saturating at `i64`'s bounds. -/
def spansPrice (blocks programs : ℤ) (waveSize count : ℕ) : ℤ :=
  max I64.min (min I64.max (⌈((max I64.min (min I64.max (programs * count)) : ℤ) : ℚ) / ((waveSize : ℤ) : ℚ)⌉
    * ⌈(blocks : ℚ) / ((count : ℤ) : ℚ)⌉))

@[step]
theorem spans_price_spec (blocks programs : Std.I64) (wave_size count : NZ64)
    (hw : wave_size.val ≠ 0) (hc : count.val ≠ 0) (hcm : (count.val : ℤ) ≤ I64.max) :
    work.spans_price blocks programs wave_size count
      ⦃ r => r.val = spansPrice blocks.val programs.val wave_size.val count.val ⦄ := by
  have hcast := u64_hcast_val .I64 count (by scalar_tac)
  unfold work.spans_price core.num.nonzero.NonZero.get
  step*
  unfold spansPrice
  rw [r_post, i2_post, i3_post, i1_post, split_post, hcast]

/-- The invariant of `waved_spans`'s loop at split `count`, its least split so far `best` priced
`price`: every split from `lo` to `count` costs at least `best`'s, and every split below `best`
costs more. -/
def WavedInv (blocks programs : ℤ) (w : ℕ) (lo : ℤ) (count best : ℕ) (price : ℤ) : Prop :=
  lo ≤ count ∧ (count : ℤ) ≤ max lo blocks ∧ lo ≤ best ∧ best ≤ count ∧
  price = spansPrice blocks programs w best ∧
  (∀ c : ℕ, lo ≤ c → c ≤ count → spansPrice blocks programs w best ≤ spansPrice blocks programs w c) ∧
  (∀ c : ℕ, lo ≤ c → c < best → spansPrice blocks programs w best < spansPrice blocks programs w c)

/-- One more turn of `waved_spans`'s loop keeps its invariant, and brings its split closer to the
last one. -/
theorem wavedInv_advance {blocks programs lo price fresh : ℤ} {w count best : ℕ}
    (hinv : WavedInv blocks programs w lo count best price) (hc : (count : ℤ) < blocks)
    (hfresh : fresh = spansPrice blocks programs w (count + 1)) :
    (fresh < price → WavedInv blocks programs w lo (count + 1) (count + 1) fresh) ∧
    (¬ fresh < price → WavedInv blocks programs w lo (count + 1) best price) ∧
    (max lo blocks - ((count + 1 : ℕ) : ℤ)).toNat < (max lo blocks - count).toNat := by
  obtain ⟨hl, hh, hbl, hbc, hp, hle, hlt⟩ := hinv
  refine ⟨fun hbetter => ⟨by omega, by omega, by omega, le_refl _, hfresh, ?_, ?_⟩,
    fun hworse => ⟨by omega, by omega, hbl, by omega, hp, ?_, hlt⟩, by omega⟩
  · intro c hcl hcc
    rcases Nat.lt_or_ge c (count + 1) with h | h
    · have := hle c hcl (by omega); rw [← hfresh]; omega
    · rw [show c = count + 1 by omega, ← hfresh]
  · intro c hcl hcc
    have := hle c hcl (by omega); rw [← hfresh]; omega
  · intro c hcl hcc
    rcases Nat.lt_or_ge c (count + 1) with h | h
    · exact hle c hcl (by omega)
    · rw [show c = count + 1 by omega, ← hfresh, ← hp]; omega

/-- The loop of `waved_spans` stops at its last split. -/
theorem wavedInv_done {blocks programs lo price : ℤ} {w count best : ℕ}
    (hinv : WavedInv blocks programs w lo count best price) (hc : ¬ (count : ℤ) < blocks) :
    WavedInv blocks programs w lo (max lo blocks).toNat best price := by
  have hend : (max lo blocks).toNat = count := by
    obtain ⟨hl, hh, -⟩ := hinv; omega
  rw [hend]; exact hinv

theorem waved_spans_loop_spec (blocks programs : Std.I64) (wave_size : NZ64) (lo : ℤ)
    (hw : wave_size.val ≠ 0) (hlo : 1 ≤ lo) (hlom : lo ≤ I64.max)
    (count best : NZ64) (price : Std.I64)
    (hinv : WavedInv blocks.val programs.val wave_size.val lo count.val best.val price.val) :
    work.waved_spans_loop blocks programs wave_size count best price ⦃ r =>
      WavedInv blocks.val programs.val wave_size.val lo (max lo blocks.val).toNat r.val
        (spansPrice blocks.val programs.val wave_size.val r.val) ⦄ := by
  have hmax : I64.max = 2 ^ 63 - 1 := by simp [I64.max_eq]
  have hm64 : U64.max = 2 ^ 64 - 1 := by simp [U64.max_eq]
  have hb := i64_bounds blocks
  unfold work.waved_spans_loop
  apply loop.spec_decr_nat
    (fun (s : NZ64 × NZ64 × Std.I64) => ((max lo blocks.val) - s.1.val).toNat)
    (fun s => WavedInv blocks.val programs.val wave_size.val lo s.1.val s.2.1.val s.2.2.val)
  · rintro ⟨count, best, old⟩ hinv
    simp only at hinv
    have hlo' : (count.val : ℤ) ≤ max lo blocks.val := hinv.2.1
    have hcv := u64_hcast_val .I64 count (by scalar_tac)
    unfold work.waved_spans_loop.body core.num.nonzero.NonZero.get
    step*
    · have hlt : i1.val < blocks.val := ‹i1 < blocks›
      have hbetter : price.val < old.val := ‹price < old›
      rw [i1_post, hcv] at hlt
      have hsat : count1.val = count.val + 1 := by rw [count1_post, hm64]; omega
      rw [hsat] at price_post ⊢
      have := wavedInv_advance hinv hlt price_post
      exact ⟨this.1 hbetter, this.2.2⟩
    · have hlt : i1.val < blocks.val := ‹i1 < blocks›
      have hworse : ¬ price.val < old.val := ‹¬ price < old›
      rw [i1_post, hcv] at hlt
      have hsat : count1.val = count.val + 1 := by rw [count1_post, hm64]; omega
      rw [hsat] at price_post ⊢
      have := wavedInv_advance hinv hlt price_post
      exact ⟨this.2.1 hworse, this.2.2⟩
    · have hge : ¬ i1.val < blocks.val := ‹¬ i1 < blocks›
      rw [i1_post, hcv] at hge
      have := wavedInv_done hinv hge
      rwa [hinv.2.2.2.2.1] at this
  · exact hinv

/-- `waved_spans(blocks, programs, wave_size, fewest)` returns the fewest splits whose price is
least among the splits from `fewest` (and one) to `blocks`, and never fails: its loop tries one
split more each turn, so it ends after at most `blocks` turns. -/
theorem waved_spans_spec (blocks programs fewest : Std.I64) (wave_size : NZ64)
    (hw : wave_size.val ≠ 0) :
    work.waved_spans blocks programs wave_size fewest ⦃ r =>
      max fewest.val 1 ≤ r.val ∧ r.val ≤ max (max fewest.val 1) blocks.val ∧
      (∀ c : ℕ, max fewest.val 1 ≤ c → (c : ℤ) ≤ max (max fewest.val 1) blocks.val →
        spansPrice blocks.val programs.val wave_size.val r.val.toNat
          ≤ spansPrice blocks.val programs.val wave_size.val c) ∧
      (∀ c : ℕ, max fewest.val 1 ≤ c → (c : ℤ) < r.val →
        spansPrice blocks.val programs.val wave_size.val r.val.toNat
          < spansPrice blocks.val programs.val wave_size.val c) ⦄ := by
  have hmax : I64.max = 2 ^ 63 - 1 := by simp [I64.max_eq]
  have hb := i64_bounds blocks
  have hf := i64_bounds fewest
  unfold work.waved_spans core.num.nonzero.NonZero.get
  step as ⟨first, hfirst⟩
  step as ⟨price, hprice⟩
  · omega
  · omega
  step with waved_spans_loop_spec blocks programs wave_size (max fewest.val 1) hw (by omega)
    (by omega) as ⟨best, hbest⟩
  · refine ⟨by omega, by omega, by omega, le_refl _, hprice, ?_, ?_⟩
    · intro c hcl hcc
      rw [show c = first.val by omega]
    · intro c hcl hcc
      omega
  · obtain ⟨hl, hh, hbl, hbc, -, hle, hlt⟩ := hbest
    have hcv := u64_hcast_val .I64 best (by scalar_tac)
    simp only [hcv, Int.toNat_natCast]
    refine ⟨by omega, by omega, fun c hcl hcc => hle c hcl (by omega),
      fun c hcl hcc => hlt c hcl (by omega)⟩

/-- `SETMAXNREG.below(registers)`: the multiple of 8 at or below `registers` (truncating toward zero),
at most 256, and never fails. -/
theorem setmaxnreg_below_spec (registers : Std.I64) :
    catalog.RegisterRaises.below catalog.SETMAXNREG registers
      ⦃ v => (v.val : ℤ) = Int.tdiv (min registers.val 256) 8 * 8 ⦄ := by
  unfold catalog.RegisterRaises.below catalog.SETMAXNREG
  have hr := i64_bounds registers
  split <;> rename_i hlt
  · have hlt' : registers.val < 256 := by scalar_tac
    have hdm := Int.mul_tdiv_add_tmod registers.val 8
    have hmod := tmod_bounds registers.val 8 (by decide)
    have h8 : ((8#i64 : Std.I64) : ℤ) = 8 := by simp
    have hmin : I64.min = -2 ^ 63 := by simp [I64.min_eq]
    have hmax : I64.max = 2 ^ 63 - 1 := by simp [I64.max_eq]
    step*
    rw [v_post, i_post, min_eq_left (by omega)]
  · have hlt' : ¬ registers.val < 256 := by scalar_tac
    step*

end Rime.Facts
