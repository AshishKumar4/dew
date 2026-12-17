import Rime.Algebra.Pass

/-!
# A replayed certificate's claims hold in every model of its rules and seeds

An equational certificate says each source term agrees with the term extracted for it. Its steps
cite the rows of one static rule table and the certificate's seeds; `check_cert` recomputes every
step's conclusion. `check_cert_sound`: whatever a model of agreement makes of the certificate's
terms — a relation per level that is an equivalence, coarser at each looser level and a congruence,
and facts that survive agreement up to the level the table gives them — if every row of the table
is sound in it and every seed holds in it, every claim `check_cert` accepts holds in it at the level
it reports.
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')
open Rime.Facts (branch_ok branch_err from_residual_err)

namespace Rime.Algebra

open validate.kernel validate.replay

/-! ## Levels -/

/-- A level's place in the order of looseness. -/
def rankL : Level → ℕ
  | .Exact => 0
  | .Reorders => 1
  | .Bounded => 2
  | .TokenSymbolic => 3
  | .ChunkAlgebraic => 4

/-- The looser of two levels. -/
def joinL (a b : Level) : Level := if rankL a < rankL b then b else a

instance : Inhabited Level := ⟨.Exact⟩
instance : Inhabited Guard := ⟨.Eq⟩
instance : Inhabited Pat := ⟨.Var⟩
instance : Inhabited Head := ⟨.Union⟩
instance : Inhabited Seed := ⟨.Union⟩

theorem rankL_join_left (a b : Level) : rankL a ≤ rankL (joinL a b) := by
  unfold joinL; split <;> omega

theorem rankL_join_right (a b : Level) : rankL b ≤ rankL (joinL a b) := by
  unfold joinL; split <;> omega

theorem rankL_join_le {a b c : Level} (ha : rankL a ≤ rankL c) (hb : rankL b ≤ rankL c) :
    rankL (joinL a b) ≤ rankL c := by
  unfold joinL; split <;> omega

/-! ## The table, as lists -/

/-- Span `r` of the entries `xs` under the index array `ip`. -/
def spanOf {α : Type} (ip : alloc.vec.Vec Std.Usize) (xs : List α) (r : ℕ) : List α :=
  (xs.drop (ip.val[r]!.val)).take (ip.val[r + 1]!.val - ip.val[r]!.val)

/-- Row `r`'s pattern nodes. -/
def rowPats (t : RuleTable) (r : ℕ) : List Pat := spanOf t.pat_rows t.pats.val r

/-- Pattern node `g`'s children (row numbers). -/
def patKids (t : RuleTable) (g : ℕ) : List ℕ :=
  (spanOf t.pat_indptr t.pat_children.val g).map (·.val)

/-- Row `r`'s guards, each with its arguments (row numbers). -/
def rowGuards (t : RuleTable) (r : ℕ) : List (Guard × List ℕ) :=
  (List.range (t.guard_rows.val[r + 1]!.val - t.guard_rows.val[r]!.val)).map fun j =>
    let g := t.guard_rows.val[r]!.val + j
    (t.guards.val[g]!, (spanOf t.guard_indptr t.guard_args.val g).map (·.val))

/-- Row `r`'s head arguments (row numbers). -/
def rowHeads (t : RuleTable) (r : ℕ) : List ℕ :=
  (spanOf t.head_indptr t.head_args.val r).map (·.val)

/-- String `s` of a string table. -/
def strOf (bytes : alloc.vec.Vec Std.U8) (ip : alloc.vec.Vec Std.Usize) (s : ℕ) : List ℕ :=
  (spanOf ip bytes.val s).map (·.val)

/-- Whether a term's operator is a pattern's: a string by its bytes (each in its own table), any
other by its value. -/
def opMatches (cert : EquationalCert) (t : RuleTable) (got want : CheckedOp) : Prop :=
  match got, want with
  | .StrLit a, .StrLit b =>
    strOf cert.terms.str_bytes cert.terms.str_indptr a.val = strOf t.str_bytes t.str_indptr b.val
  | _, _ => got = want

/-- The nodes `bound` bind row `r`'s pattern nodes: one node each, an operator node's node that
operator over the nodes its pattern children are bound to. -/
def Binds (cert : EquationalCert) (t : RuleTable) (r : ℕ) (bound : List ℕ) : Prop :=
  bound.length = (rowPats t r).length ∧ ∀ p < bound.length, bound[p]! < cert.terms.ops.length ∧
    match (rowPats t r)[p]! with
    | .Var => True
    | .Op op => (∃ got, cert.terms.ops.val[bound[p]!]? = some got ∧ opMatches cert t got op) ∧
      childrenOf cert.terms bound[p]! = (patKids t (t.pat_rows.val[r]!.val + p)).map (bound[·]!)

/-- An integer atom's value. -/
def intAt (cert : EquationalCert) (m : ℕ) : Option ℤ :=
  match cert.terms.ops.val[m]? with
  | some (.IntLit v) => some v.val
  | _ => none

/-- A vector of integer atoms' values. -/
def intsAt (cert : EquationalCert) (m : ℕ) : Option (List ℤ) :=
  match cert.terms.ops.val[m]? with
  | some .VecEmpty => some []
  | some .VecOf => (childrenOf cert.terms m).mapM (intAt cert)
  | _ => none

/-- Whether a primitive holds of the atoms at `args` (egglog's `i64` arithmetic, exact). -/
def PrimHolds (cert : EquationalCert) : PrimId → List ℕ → Prop
  | .Add, [a, b, c] => ∃ x y z, intAt cert a = some x ∧ intAt cert b = some y ∧
      intAt cert c = some z ∧ z = x + y ∧ Std.I64.min ≤ x + y ∧ x + y ≤ Std.I64.max
  | .Sub, [a, b, c] => ∃ x y z, intAt cert a = some x ∧ intAt cert b = some y ∧
      intAt cert c = some z ∧ z = x - y ∧ Std.I64.min ≤ x - y ∧ x - y ≤ Std.I64.max
  | .Max, [a, b, c] => ∃ x y, intAt cert a = some x ∧ intAt cert b = some y ∧
      intAt cert c = some (max x y)
  | .Le, [a, b] => ∃ x y, intAt cert a = some x ∧ intAt cert b = some y ∧ x ≤ y
  | .VecLength, [v, n] => ∃ xs, intsAt cert v = some xs ∧ intAt cert n = some xs.length
  | .VecRemove, [v, i, out] => ∃ xs k, intsAt cert v = some xs ∧ intAt cert i = some k ∧
      0 ≤ k ∧ k < xs.length ∧ intsAt cert out = some (xs.eraseIdx k.toNat)
  | .VecGet, [v, i, out] => ∃ xs k, intsAt cert v = some xs ∧ intAt cert i = some k ∧
      0 ≤ k ∧ k < xs.length ∧ intAt cert out = some xs[k.toNat]!
  | _, _ => False

/-! ## Models -/

/-- What a certificate's agreements and facts mean: a relation between its terms at each level —
an equivalence, coarser at each looser level, a congruence — and the facts of each kind, each
surviving agreement up to the level the table gives it. -/
structure Model (cert : EquationalCert) (t : RuleTable) where
  agree : Level → ℕ → ℕ → Prop
  holds : ℕ → List ℕ → Prop
  refl : ∀ a, agree .Exact a a
  symm : ∀ l a b, agree l a b → agree l b a
  trans : ∀ l m a b c, agree l a b → agree m b c → agree (joinL l m) a c
  mono : ∀ l m a b, rankL l ≤ rankL m → agree l a b → agree m a b
  cong : ∀ l a b, cert.terms.ops.val[a]? = cert.terms.ops.val[b]? →
    List.Forall₂ (agree l) (childrenOf cert.terms a) (childrenOf cert.terms b) → agree l a b
  moves : ∀ k l xs ys, rankL l ≤ rankL t.facts.val[k]! → List.Forall₂ (agree l) xs ys →
    holds k xs → holds k ys

namespace Model

variable {cert : EquationalCert} {t : RuleTable} (M : Model cert t)

/-- Agreement at a level holds at every looser one, the join with any other among them. -/
theorem agree_join_left {l m : Level} {a b : ℕ} (h : M.agree l a b) : M.agree (joinL l m) a b :=
  M.mono l _ a b (rankL_join_left l m) h

theorem agree_join_right {l m : Level} {a b : ℕ} (h : M.agree m a b) : M.agree (joinL l m) a b :=
  M.mono m _ a b (rankL_join_right l m) h

end Model

/-- Row `r` is sound in a model: wherever its pattern nodes are bound, its equality guards hold at
a level `l`, its facts hold and its primitives evaluate, a union row's sides agree at the join of
its level and `l`, and a fact row's fact holds where it survives `l`. -/
def RowSound {cert : EquationalCert} {t : RuleTable} (M : Model cert t) (r : ℕ) : Prop :=
  ∀ bound l, Binds cert t r bound →
    (∀ ga ∈ rowGuards t r, match ga with
      | (.Eq, [p, q]) => M.agree l bound[p]! bound[q]!
      | (.Eq, _) => False
      | (.Fact k, args) => M.holds k.val (args.map (bound[·]!))
      | (.Prim p, args) => PrimHolds cert p (args.map (bound[·]!))) →
    match t.heads.val[r]!, rowHeads t r with
    | .Union, [a, b] => M.agree (joinL t.levels.val[r]! l) bound[a]! bound[b]!
    | .Union, _ => True
    | .Fact k, args => rankL l ≤ rankL t.facts.val[k.val]! → M.holds k.val (args.map (bound[·]!))

/-- Every seed holds in a model: a declared union exactly, a fact as stated. -/
def SeedsHold {cert : EquationalCert} {t : RuleTable} (M : Model cert t) : Prop :=
  ∀ f < cert.seeds.length,
    match cert.seeds.val[f]!, (spanOf cert.seed_indptr cert.seed_args.val f).map (·.val) with
    | .Union, [a, b] => M.agree .Exact a b
    | .Union, _ => True
    | .Fact k, args => M.holds k.val args

/-! ## The checker's small functions -/

/-- `rank`'s value. -/
def rankU : Level → Std.U8
  | .Exact => 0#u8
  | .Reorders => 1#u8
  | .Bounded => 2#u8
  | .TokenSymbolic => 3#u8
  | .ChunkAlgebraic => 4#u8

theorem rank_eq (l : Level) : rank l = ok (rankU l) := by cases l <;> rfl

theorem rankU_val (l : Level) : (rankU l).val = rankL l := by cases l <;> rfl

theorem join_eq (a b : Level) : join a b = ok (joinL a b) := by
  unfold join joinL
  simp only [rank_eq, bind_ok]
  by_cases h : rankL a < rankL b
  · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [rankU_val, rankU_val]; exact h)), if_pos' h]
  · rw [if_neg' (fun e => h (by have := (UScalar.lt_equiv _ _).mp e; rwa [rankU_val, rankU_val]
      at this)), if_neg' h]

/-- `same`'s loop: the entries before `j` agree. -/
def SameUpTo (a b : Slice Std.Usize) (j : Std.Usize) : Prop :=
  j.val ≤ a.length ∧ ∀ k < j.val, a.val[k]! = b.val[k]!

theorem same_spec (a b : Slice Std.Usize) : same a b ⦃ r => (r = true ↔ a.val = b.val) ⦄ := by
  unfold same
  have hal : a.length = a.val.length := rfl
  have hbl : b.length = b.val.length := rfl
  by_cases hn : a.length = b.length
  swap
  · rw [if_pos' (by rw [bne_iff_ne, ne_eq, len_eq_iff]; exact hn)]
    simp only [WP.spec_ok, Bool.false_eq_true, false_iff]
    exact fun h => hn (by rw [hal, hbl, h])
  rw [if_neg' (by rw [bne_iff_ne, ne_eq, not_not, len_eq_iff]; exact hn)]
  apply WP.spec_bind (Pₘ := fun (j : Std.Usize) => SameUpTo a b j ∧
    (j.val < a.length → a.val[j.val]! ≠ b.val[j.val]!))
  · unfold same_loop
    apply loop.spec_decr_nat (fun (j : Std.Usize) => a.length - j.val) (SameUpTo a b)
    · rintro j ⟨hj, hall⟩
      unfold same_loop.body
      by_cases hlt : j.val < a.length
      · rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step with Slice.index_usize_spec as ⟨x, hx⟩
        step with Slice.index_usize_spec as ⟨y, hy⟩
        have hxa : a.val[j.val]! = x := by rw [getElem!_pos a.val j.val (by omega), hx]
        have hyb : b.val[j.val]! = y := by rw [getElem!_pos b.val j.val (by omega), hy]
        by_cases hxy : x = y
        · rw [if_pos' hxy]
          step as ⟨j1, hj1⟩
          have hinv : SameUpTo a b j1 := by
            refine ⟨by omega, fun k hk => ?_⟩
            by_cases hkj : k = j.val
            · rw [hkj, hxa, hyb, hxy]
            · exact hall k (by omega)
          exact ⟨hinv, by omega⟩
        · rw [if_neg' hxy]
          simp only [WP.spec_ok]
          exact ⟨⟨hj, hall⟩, fun _ => by rw [hxa, hyb]; exact hxy⟩
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        exact ⟨⟨hj, hall⟩, fun h => absurd h hlt⟩
    · exact ⟨by simp, fun k hk => absurd hk (by simp)⟩
  · rintro j ⟨⟨hj, hall⟩, hstop⟩
    simp only [WP.spec_ok, decide_eq_true_iff]
    rw [usize_eq_iff, Slice.len_val]
    constructor
    · intro hja
      apply List.ext_getElem (by omega)
      intro k hk1 hk2
      have := hall k (by omega)
      rwa [getElem!_pos a.val k hk1, getElem!_pos b.val k hk2] at this
    · intro hab
      by_contra hne
      exact hstop (by omega) (by rw [hab])

/-! ## What a conclusion says -/

instance : Inhabited Concl := ⟨.Eq 0#usize 0#usize .Exact⟩

/-- What a conclusion says in a model, over the terms its facts' arguments are drawn from. -/
def ConclOk {cert : EquationalCert} {t : RuleTable} (M : Model cert t) (args : List ℕ) :
    Concl → Prop
  | .Eq a b l => M.agree l a.val b.val
  | .Holds k s e => s.val ≤ e.val ∧ e.val ≤ args.length ∧
    M.holds k.val ((args.drop s.val).take (e.val - s.val))

/-- Every conclusion so far holds. -/
def Valid {cert : EquationalCert} {t : RuleTable} (M : Model cert t) (rp : Replay) : Prop :=
  ∀ j < rp.concls.length, ConclOk M (rp.concl_args.val.map (·.val)) rp.concls.val[j]!

/-- A conclusion keeps holding as more fact arguments are appended. -/
theorem conclOk_append {cert : EquationalCert} {t : RuleTable} (M : Model cert t)
    (args more : List ℕ) (c : Concl) (h : ConclOk M args c) : ConclOk M (args ++ more) c := by
  cases c with
  | Eq a b l => exact h
  | Holds k s e =>
    obtain ⟨hse, he, hk⟩ := h
    refine ⟨hse, by simp; omega, ?_⟩
    rw [List.drop_append_of_le_length (by omega), List.take_append_of_le_length (by simp; omega)]
    exact hk

theorem agreement_spec {cert : EquationalCert} {t : RuleTable} (M : Model cert t) (rp : Replay)
    (i s : Std.Usize) (hlen : rp.concls.length = i.val) (hv : Valid M rp) :
    agreement rp i s ⦃ r => ∀ a b l, r = .Ok (a, b, l) → M.agree l a.val b.val ⦄ := by
  unfold agreement
  by_cases hs : s.val < i.val
  · rw [if_neg' (fun h => by have := (UScalar.le_equiv _ _).mp h; omega)]
    have hsl : s.val < rp.concls.val.length := by
      have : rp.concls.length = rp.concls.val.length := rfl
      omega
    step with alloc.vec.Vec.index_usize_spec as ⟨c, hc⟩
    have hok := hv s.val (by omega)
    rw [getElem!_pos rp.concls.val s.val hsl, ← hc] at hok
    cases c with
    | Eq a b l =>
      simp only [WP.spec_ok]
      intro a' b' l' h
      cases h
      exact hok
    | Holds k s' e =>
      simp only [WP.spec_ok]
      intro a' b' l' h
      cases h
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega))]
    simp only [WP.spec_ok]
    intro a b l h
    cases h

/-- A loop step's measure dropped: a failure ends the attempt, a success moves on. -/
macro "drop_tac" : tactic => `(tactic|
  (simp only [Option.isNone_some, Option.isNone_none, Bool.false_eq_true, ↓reduceIte]; omega))

/-- `cong_level`'s loop: unless it failed, the children before `j` agree at the level so far. -/
def CongUpTo {cert : EquationalCert} {t : RuleTable} (M : Model cert t)
    (left right : Slice Std.Usize) : Level × Option CertFault × Std.Usize → Prop
  | (level, fault, j) => fault = none → j.val ≤ left.length ∧
    ∀ k < j.val, M.agree level left.val[k]!.val right.val[k]!.val

theorem cong_level_spec {cert : EquationalCert} {t : RuleTable} (M : Model cert t) (rp : Replay)
    (i : Std.Usize) (left right args : Slice Std.Usize) (hlen : rp.concls.length = i.val)
    (hv : Valid M rp) (hl : args.length = left.length) (hr : args.length = right.length) :
    cong_level rp i left right args ⦃ r => ∀ l, r = .Ok l →
      ∀ k < args.length, M.agree l left.val[k]!.val right.val[k]!.val ⦄ := by
  unfold cong_level
  have hll : left.length = left.val.length := rfl
  have hrl : right.length = right.val.length := rfl
  have hal : args.length = args.val.length := rfl
  apply WP.spec_bind (Pₘ := fun (lf : Level × Option CertFault) => lf.2 = none →
    ∀ k < args.length, M.agree lf.1 left.val[k]!.val right.val[k]!.val)
  · unfold cong_level_loop
    apply loop.spec_decr_nat
      (fun (st : Level × Option CertFault × Std.Usize) =>
        (if st.2.1.isNone then 1 else 0) + (args.length - st.2.2.val))
      (CongUpTo M left right)
    · rintro ⟨level, fault, j⟩ hinv
      unfold cong_level_loop.body
      cases fault with
      | some f =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true,
          ↓reduceIte, WP.spec_ok]
        intro h
        cases h
      | none =>
        obtain ⟨hj, hall⟩ := hinv rfl
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        by_cases hlt : j.val < args.length
        swap
        · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
          simp only [WP.spec_ok]
          intro _ k hk
          exact hall k (by omega)
        rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step with Slice.index_usize_spec as ⟨s, hs⟩
        step with agreement_spec M rp i s hlen hv as ⟨r, hr⟩
        rcases r with ⟨x, y, l⟩ | f
        · have hxy := hr x y l rfl
          simp only
          step with Slice.index_usize_spec as ⟨lx, hlx⟩
          by_cases hx : x = lx
          · rw [if_pos' hx]
            step with Slice.index_usize_spec as ⟨ry, hry⟩
            by_cases hy : y = ry
            · rw [if_pos' hy, join_eq]
              simp only [bind_ok]
              step as ⟨j1, hj1⟩
              refine ⟨fun _ => ⟨by omega, fun k hk => ?_⟩, by drop_tac⟩
              by_cases hkj : k = j.val
              · rw [hkj, getElem!_pos left.val j.val (by omega),
                  getElem!_pos right.val j.val (by omega), ← hlx, ← hry, ← hx, ← hy]
                exact M.agree_join_right hxy
              · exact M.agree_join_left (hall k (by omega))
            · rw [if_neg' hy, WP.spec_ok]
              exact ⟨(fun h => by cases h), by drop_tac⟩
          · rw [if_neg' hx, WP.spec_ok]
            exact ⟨(fun h => by cases h), by drop_tac⟩
        · simp only [WP.spec_ok]
          exact ⟨(fun h => by cases h), by drop_tac⟩
    · exact fun _ => ⟨by simp, fun k hk => absurd hk (by simp)⟩
  · rintro ⟨level, fault⟩ h
    show (match fault with
      | none => ok (core.result.Result.Ok level)
      | some f => ok (core.result.Result.Err f)) ⦃ _ ⦄
    cases fault with
    | none =>
      simp only [WP.spec_ok]
      intro l hl'
      cases hl'
      exact h rfl
    | some f =>
      simp only [WP.spec_ok]
      intro l hl'
      cases hl'

/-! ## Operators -/

/-- `op_code`'s value. -/
def opCodeU : CheckedOp → Std.U8
  | .IntLit _ => 0#u8
  | .FloatLit _ => 1#u8
  | .StrLit _ => 2#u8
  | .VecEmpty => 3#u8
  | .VecOf => 4#u8
  | .TermLeaf => 5#u8
  | .TermLiteral => 6#u8
  | .TermBinary _ => 7#u8
  | .TermCompare _ => 8#u8
  | .TermUnary _ => 9#u8
  | .TermSelect => 10#u8
  | .TermClamp => 11#u8
  | .TermConvert => 12#u8
  | .TermShaped _ => 13#u8
  | .TermReduce _ => 14#u8
  | .TermDot => 15#u8
  | .TermState => 16#u8
  | .TermHeld => 17#u8
  | .TermStepped => 18#u8
  | .TermMerged => 19#u8
  | .TermFinished => 20#u8
  | .TermBundle => 21#u8
  | .TokenState => 22#u8
  | .TokenSecond => 23#u8
  | .TokenPair => 24#u8
  | .TokenValue => 25#u8
  | .TokenLiteral => 26#u8
  | .TokenZero => 27#u8
  | .TokenScalar => 28#u8
  | .TokenColumn => 29#u8
  | .TokenRow => 30#u8
  | .TokenTimes => 31#u8
  | .TokenPlus => 32#u8
  | .TokenRead => 33#u8
  | .TokenApplied => 34#u8
  | .TokenExp => 35#u8
  | .TokenExp2 => 36#u8
  | .AffineDecayed => 37#u8
  | .AffineDecayedAcross => 38#u8
  | .AffineCorrected => 39#u8
  | .AffineErasedBefore => 40#u8
  | .AffineCorrectedBefore => 41#u8
  | .AffineCoupled => 42#u8
  | .AffineReadout => 43#u8
  | .AffineApplied => 44#u8
  | .ChunkToken => 45#u8
  | .ChunkEntering => 46#u8
  | .ChunkPrefix => 47#u8
  | .ChunkDecay => 48#u8
  | .ChunkAcrossPrefix => 49#u8
  | .ChunkAcross => 50#u8
  | .ChunkLoop => 51#u8
  | .ChunkPlain => 52#u8
  | .ChunkPair => 53#u8
  | .ChunkOutputs => 54#u8
  | .ChunkState => 55#u8
  | .ChunkGram => 56#u8
  | .ChunkRows => 57#u8
  | .ChunkTimes => 58#u8
  | .ChunkMatmul => 59#u8
  | .ChunkPlus => 60#u8
  | .ChunkMinus => 61#u8
  | .ChunkSpread => 62#u8
  | .ChunkWeighed => 63#u8
  | .ChunkColumns => 64#u8
  | .ChunkApplied => 65#u8
  | .ChunkDecayed => 66#u8
  | .ChunkWritten => 67#u8
  | .ChunkSolve => 68#u8
  | .ChunkDoubled => 69#u8
  | .ChunkSubstituted => 70#u8

theorem op_code_eq (op : CheckedOp) : op_code op = ok (opCodeU op) := by
  cases op <;> rfl

/-- `op_prim`'s value. -/
def opPrimU : CheckedOp → Std.U8
  | .TermBinary p => bcode p
  | .TermCompare p => ccode p
  | .TermUnary p => ucode p
  | .TermShaped p => scode p
  | .TermReduce p => rcode p
  | _ => 0#u8

theorem op_prim_eq (op : CheckedOp) : op_prim op = ok (opPrimU op) := by
  cases op <;> simp only [op_prim, opPrimU, binary_code_eq, compare_code_eq, unary_code_eq,
    shaped_code_eq, reduce_code_eq]

/-- The operator a constructor code and a primitive code name, past the three atoms' codes. -/
def opOf (c p : ℕ) : CheckedOp :=
  match c with
  | 3 => .VecEmpty
  | 4 => .VecOf
  | 5 => .TermLeaf
  | 6 => .TermLiteral
  | 7 => .TermBinary (binaryOfCode p)
  | 8 => .TermCompare (compareOfCode p)
  | 9 => .TermUnary (unaryOfCode p)
  | 10 => .TermSelect
  | 11 => .TermClamp
  | 12 => .TermConvert
  | 13 => .TermShaped (shapedOfCode p)
  | 14 => .TermReduce (reduceOfCode p)
  | 15 => .TermDot
  | 16 => .TermState
  | 17 => .TermHeld
  | 18 => .TermStepped
  | 19 => .TermMerged
  | 20 => .TermFinished
  | 21 => .TermBundle
  | 22 => .TokenState
  | 23 => .TokenSecond
  | 24 => .TokenPair
  | 25 => .TokenValue
  | 26 => .TokenLiteral
  | 27 => .TokenZero
  | 28 => .TokenScalar
  | 29 => .TokenColumn
  | 30 => .TokenRow
  | 31 => .TokenTimes
  | 32 => .TokenPlus
  | 33 => .TokenRead
  | 34 => .TokenApplied
  | 35 => .TokenExp
  | 36 => .TokenExp2
  | 37 => .AffineDecayed
  | 38 => .AffineDecayedAcross
  | 39 => .AffineCorrected
  | 40 => .AffineErasedBefore
  | 41 => .AffineCorrectedBefore
  | 42 => .AffineCoupled
  | 43 => .AffineReadout
  | 44 => .AffineApplied
  | 45 => .ChunkToken
  | 46 => .ChunkEntering
  | 47 => .ChunkPrefix
  | 48 => .ChunkDecay
  | 49 => .ChunkAcrossPrefix
  | 50 => .ChunkAcross
  | 51 => .ChunkLoop
  | 52 => .ChunkPlain
  | 53 => .ChunkPair
  | 54 => .ChunkOutputs
  | 55 => .ChunkState
  | 56 => .ChunkGram
  | 57 => .ChunkRows
  | 58 => .ChunkTimes
  | 59 => .ChunkMatmul
  | 60 => .ChunkPlus
  | 61 => .ChunkMinus
  | 62 => .ChunkSpread
  | 63 => .ChunkWeighed
  | 64 => .ChunkColumns
  | 65 => .ChunkApplied
  | 66 => .ChunkDecayed
  | 67 => .ChunkWritten
  | 68 => .ChunkSolve
  | 69 => .ChunkDoubled
  | 70 => .ChunkSubstituted
  | _ => .VecEmpty

/-- An operator past the atoms is the one its codes name. -/
theorem opOf_codes (op : CheckedOp) (h : 3 ≤ (opCodeU op).val) :
    opOf (opCodeU op).val (opPrimU op).val = op := by
  cases op
  case IntLit => exact absurd h (by simp only [opCodeU]; decide)
  case FloatLit => exact absurd h (by simp only [opCodeU]; decide)
  case StrLit => exact absurd h (by simp only [opCodeU]; decide)
  case TermBinary p => exact congrArg CheckedOp.TermBinary (binaryOfCode_bcode p)
  case TermCompare p => exact congrArg CheckedOp.TermCompare (compareOfCode_ccode p)
  case TermUnary p => exact congrArg CheckedOp.TermUnary (unaryOfCode_ucode p)
  case TermShaped p => exact congrArg CheckedOp.TermShaped (shapedOfCode_scode p)
  case TermReduce p => exact congrArg CheckedOp.TermReduce (reduceOfCode_rcode p)
  all_goals rfl

/-- Two operators past the atoms with one constructor code and one primitive code are one. -/
theorem codes_inj {a b : CheckedOp} (ha : 3 ≤ (opCodeU a).val) (hc : opCodeU a = opCodeU b)
    (hp : opPrimU a = opPrimU b) : a = b := by
  have hb : 3 ≤ (opCodeU b).val := hc ▸ ha
  rw [← opOf_codes a ha, ← opOf_codes b hb, hc, hp]

set_option hygiene false in
/-- A comparison past the atoms: one constructor code and one primitive code make one operator. -/
macro "codes_arm" : tactic => `(tactic| (
  simp only [op_code_eq, op_prim_eq, bind_ok]
  split_ifs with hc
  · simp only [WP.spec_ok, decide_eq_true_eq]
    exact codes_inj (by simp only [opCodeU]; decide) hc
  · simp only [WP.spec_ok, Bool.false_eq_true, false_implies]))

set_option hygiene false in
/-- An atom against an operator of another constructor: their constructor codes differ. -/
macro "differ_arm" : tactic => `(tactic| (
  simp only [op_code_eq, opCodeU, bind_ok]
  rw [if_neg' (by decide)]
  simp only [WP.spec_ok, Bool.false_eq_true, false_implies]))

set_option hygiene false in
/-- Two atoms of one constructor: one value. -/
macro "atoms_arm" : tactic => `(tactic| (
  simp only [WP.spec_ok, decide_eq_true_eq]
  intro h
  rw [h]))

/-- `same_ops(a, b)` holds only of one operator. -/
theorem same_ops_sound (a b : CheckedOp) : same_ops a b ⦃ r => r = true → a = b ⦄ := by
  unfold same_ops
  cases a
  case IntLit x => cases b <;> first | atoms_arm | differ_arm
  case FloatLit x => cases b <;> first | atoms_arm | differ_arm
  case StrLit x => cases b <;> first | atoms_arm | differ_arm
  all_goals codes_arm

/-- `children(dag, n)`: node `n`'s children. -/
theorem children_spec (dag : CheckedDag) (hlay : Layout dag) (n : Std.Usize)
    (hn : n.val < dag.ops.length) :
    children dag n ⦃ ch => dims ch = childrenOf dag n.val ⦄ := by
  unfold children
  exact span_spec dag hlay n hn

/-- The certificate's step spans are well formed. -/
def StepsLaid (cert : EquationalCert) : Prop :=
  cert.step_indptr.length = cert.steps.length + 1 ∧
    SpansOk (vdims cert.step_indptr) cert.step_args.length

theorem step_args_spec (cert : EquationalCert) (h : StepsLaid cert) (i : Std.Usize)
    (hi : i.val < cert.steps.length) :
    step_args cert i ⦃ s => s.val = cert.step_args.val.slice (vdims cert.step_indptr)[i.val]!
      (vdims cert.step_indptr)[i.val + 1]! ⦄ := by
  unfold step_args
  exact spanned_spec cert.step_indptr cert.step_args h.2 i (by have := h.1; omega)

/-- `Cong(a, b)` at step `i`: where it concludes, `a` and `b` agree at its level. -/
theorem cong_spec {t : RuleTable} (cert : EquationalCert) (M : Model cert t) (rp : Replay)
    (i a b : Std.Usize) (hlay : Layout cert.terms) (hsteps : StepsLaid cert)
    (hi : i.val < cert.steps.length) (hlen : rp.concls.length = i.val) (hv : Valid M rp) :
    cong cert rp i a b ⦃ r => ∀ c, r = .Ok c → ConclOk M (rp.concl_args.val.map (·.val)) c ⦄ := by
  unfold cong
  dsimp only
  have hopl : cert.terms.ops.length = cert.terms.ops.val.length := rfl
  split_ifs with hna hnb
  · simp only [WP.spec_ok]
    intro c h
    cases h
  · simp only [WP.spec_ok]
    intro c h
    cases h
  have ha : a.val < cert.terms.ops.length := by
    rw [ge_iff_le, UScalar.le_equiv, alloc.vec.Vec.len_val] at hna; omega
  have hb : b.val < cert.terms.ops.length := by
    rw [ge_iff_le, UScalar.le_equiv, alloc.vec.Vec.len_val] at hnb; omega
  step with children_spec cert.terms hlay a ha as ⟨left, hleft⟩
  step with children_spec cert.terms hlay b hb as ⟨right, hright⟩
  step with step_args_spec cert hsteps i hi as ⟨args, _⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨co, hco⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨co1, hco1⟩
  step with same_ops_sound as ⟨same, hsame⟩
  by_cases hs : same = true
  swap
  · rw [if_neg' hs, WP.spec_ok]
    intro c h
    cases h
  rw [if_pos' hs]
  have hab : co = co1 := hsame hs
  have hll : left.length = left.val.length := rfl
  have hrl : right.length = right.val.length := rfl
  have hal : args.length = args.val.length := rfl
  by_cases hlr : left.length = right.length
  swap
  · rw [if_pos' ((len_bne_iff' left right).mpr hlr), WP.spec_ok]
    intro c h
    cases h
  rw [if_neg' (fun h => (len_bne_iff' left right).mp h hlr)]
  by_cases hal' : args.length = left.length
  swap
  · rw [if_pos' ((len_bne_iff' args left).mpr hal'), WP.spec_ok]
    intro c h
    cases h
  rw [if_neg' (fun h => (len_bne_iff' args left).mp h hal')]
  step with cong_level_spec M rp i left right args hlen hv hal' (by omega) as ⟨r, hr⟩
  rcases r with level | f
  · simp only [branch_ok, bind_ok, WP.spec_ok]
    intro c h
    cases h
    apply M.cong
    · rw [List.getElem?_eq_getElem (show a.val < cert.terms.ops.val.length by omega),
        List.getElem?_eq_getElem (show b.val < cert.terms.ops.val.length by omega), ← hco, ← hco1,
        hab]
    · rw [← hleft, ← hright]
      apply List.forall₂_iff_get.mpr
      refine ⟨by simp [dims]; omega, fun k hk1 hk2 => ?_⟩
      have := hr level rfl k (by simp [dims] at hk1; omega)
      simpa [dims, getElem!_pos left.val k (by simp [dims] at hk1; omega),
        getElem!_pos right.val k (by simp [dims] at hk2; omega)] using this
  · simp [branch_err, from_residual_err]

/-- A step's outcome is sound: the conclusions are kept, the replay stays valid, and a concluded
step's conclusion holds over the replay's arguments. -/
def StepOk {cert : EquationalCert} {t : RuleTable} (M : Model cert t) (rp : Replay)
    (out : core.result.Result Concl CertFault × Replay) : Prop :=
  out.2.concls = rp.concls ∧ Valid M out.2 ∧
    ∀ c, out.1 = .Ok c → ConclOk M (out.2.concl_args.val.map (·.val)) c

/-- Appending arguments keeps a replay valid. -/
theorem valid_append {cert : EquationalCert} {t : RuleTable} (M : Model cert t) (rp : Replay)
    (v : alloc.vec.Vec Std.Usize) (ys : List Std.Usize) (hv : Valid M rp)
    (hvy : v.val = rp.concl_args.val ++ ys) : Valid M { rp with concl_args := v } := by
  intro j hj
  simp only [hvy, List.map_append]
  exact conclOk_append M _ _ _ (hv j hj)

/-- A fact concluded over arguments `ys` appended to the replay's holds where its kind holds of
them. -/
theorem conclOk_appended {cert : EquationalCert} {t : RuleTable} (M : Model cert t)
    (old v : alloc.vec.Vec Std.Usize) (ys : List Std.Usize) (k : Std.U16)
    (hvy : v.val = old.val ++ ys) (hk : M.holds k.val (ys.map (·.val))) :
    ConclOk M (v.val.map (·.val)) (.Holds k (alloc.vec.Vec.len old) (alloc.vec.Vec.len v)) := by
  have hvl : v.val.length = old.val.length + ys.length := by rw [hvy, List.length_append]
  have h1 : old.length = old.val.length := rfl
  have h2 : v.length = v.val.length := rfl
  simp only [ConclOk, alloc.vec.Vec.len_val]
  refine ⟨by omega, by simp, ?_⟩
  rw [h1, h2, hvl, Nat.add_sub_cancel_left, hvy, List.map_append, List.drop_left' (by simp),
    List.take_of_length_le (by simp)]
  exact hk

/-! ## Seeds -/

/-- The certificate's seed spans are well formed. -/
def SeedsLaid (cert : EquationalCert) : Prop :=
  cert.seed_indptr.length = cert.seeds.length + 1 ∧
    SpansOk (vdims cert.seed_indptr) cert.seed_args.length

/-- Span `r` of `xs` under `ip`, as `spanOf` and as the checker slices it. -/
theorem spanOf_eq {α : Type} [Inhabited α] (ip : alloc.vec.Vec Std.Usize) (xs : List α) (r : ℕ)
    (hr : r + 1 < ip.length) :
    spanOf ip xs r = xs.slice (vdims ip)[r]! (vdims ip)[r + 1]! := by
  have hl : (vdims ip).length = ip.val.length := by simp [vdims]
  have hipl : ip.length = ip.val.length := rfl
  rw [getElem!_pos (vdims ip) r (by omega), getElem!_pos (vdims ip) (r + 1) (by omega)]
  unfold spanOf
  rw [getElem!_pos ip.val r (by omega), getElem!_pos ip.val (r + 1) (by omega)]
  simp [vdims, List.slice]

/-- `seed`'s first loop ends. -/
theorem seed_loop0_spec (args : Slice Std.Usize) (n j : Std.Usize) (hj : j.val ≤ args.length) :
    seed_loop0 args n j ⦃ _ => True ⦄ := by
  unfold seed_loop0
  apply loop.spec_decr_nat (fun j1 : Std.Usize => args.length - j1.val)
    (fun j1 : Std.Usize => j1.val ≤ args.length)
  · intro j1 hj1
    unfold seed_loop0.body
    dsimp only
    have hcap : args.val.length ≤ Usize.max := args.property
    have hal : args.length = args.val.length := rfl
    split
    · rename_i hlt
      have hlt' : j1.val < args.length := (lt_len_iff _ _).mp hlt
      step with Slice.index_usize_spec as ⟨a, _⟩
      split
      · step with Usize.add_spec as ⟨j2, hj2⟩
        exact ⟨by omega, by omega⟩
      · simp only [WP.spec_ok]
    · simp only [WP.spec_ok]
  · exact hj

/-- `seed`'s second loop appends the arguments. -/
theorem seed_loop1_spec (v : alloc.vec.Vec Std.Usize) (args : Slice Std.Usize)
    (hroom : v.length + args.length ≤ Usize.max) :
    seed_loop1 v args 0#usize ⦃ w => w.val = v.val ++ args.val ⦄ := by
  unfold seed_loop1
  have hal : args.length = args.val.length := rfl
  have hvl : v.length = v.val.length := rfl
  have hcap : args.val.length ≤ Usize.max := args.property
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Std.Usize × Std.Usize) => args.length - st.2.val)
    (fun st => st.2.val ≤ args.length ∧ st.1.val = v.val ++ args.val.take st.2.val)
  · rintro ⟨w, k⟩ ⟨hk, hw⟩
    dsimp only at hk hw ⊢
    unfold seed_loop1.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : k.val < args.length := (lt_len_iff _ _).mp hlt
      step with Slice.index_usize_spec as ⟨a, ha⟩
      have hwl : w.val.length = v.val.length + k.val := by
        rw [hw, List.length_append, List.length_take]; omega
      have hpush : w.val.length < Usize.max := by omega
      step with alloc.vec.Vec.push_spec as ⟨w1, hw1⟩
      step with Usize.add_spec as ⟨k1, hk1⟩
      refine ⟨by omega, ?_, by omega⟩
      rw [hw1, hk1, take_succ_of_lt _ _ (by omega), hw, List.append_assoc, ha]
    · rename_i hge
      have hle : args.length ≤ k.val := not_lt.mp (fun h => hge ((lt_len_iff _ _).mpr h))
      simp only [WP.spec_ok]
      rw [hw, List.take_of_length_le (by omega)]
  · exact ⟨by simp, by simp⟩

/-- `seed(f)`: a seed's conclusion holds; a fact's arguments are appended to the replay's. -/
theorem seed_spec {t : RuleTable} (cert : EquationalCert) (M : Model cert t) (rp : Replay)
    (f : Std.Usize) (hseeds : SeedsHold M) (hlaid : SeedsLaid cert) (hv : Valid M rp)
    (hroom : rp.concl_args.length + cert.seed_args.length ≤ Usize.max) :
    seed cert rp f ⦃ StepOk M rp ⦄ := by
  unfold seed StepOk
  dsimp only
  split_ifs with hnf
  · simp [hv]
  have hf : f.val < cert.seeds.length := by
    rw [ge_iff_le, UScalar.le_equiv, alloc.vec.Vec.len_val] at hnf; omega
  have hipl := hlaid.1
  refine spanned_bind_spec cert.seed_indptr cert.seed_args hlaid.2 f (by omega) _ _ ?_
  intro args hargs
  have hspan : spanOf cert.seed_indptr cert.seed_args.val f.val = args.val := by
    rw [hargs, spanOf_eq _ _ _ (by omega)]
  have hal : args.length = args.val.length := rfl
  have hsl : args.length ≤ cert.seed_args.length := by
    have : args.val.length ≤ cert.seed_args.val.length := by rw [hargs]; simp [List.slice]
    exact this
  step with seed_loop0_spec args _ 0#usize (by simp) as ⟨j⟩
  by_cases hj : j < Slice.len args
  · rw [if_pos' hj]
    simp [hv]
  rw [if_neg' hj]
  step with alloc.vec.Vec.index_usize_spec as ⟨s, hs⟩
  have hseed := hseeds f.val hf
  have hsl' : cert.seeds.length = cert.seeds.val.length := rfl
  rw [getElem!_pos cert.seeds.val f.val (by omega), ← hs, hspan] at hseed
  cases s with
  | Fact kind =>
    step with seed_loop1_spec rp.concl_args args (by omega) as ⟨v, hvv⟩
    refine ⟨fun j hj => ?_, fun c hc => ?_⟩
    · rw [hvv, List.map_append]
      exact conclOk_append M _ _ _ (hv j hj)
    · cases hc
      exact conclOk_appended M rp.concl_args v args.val kind hvv hseed
  | Union =>
    split_ifs with h2
    · have h2' : args.val.length = 2 := by
        have := congrArg UScalar.val h2; rw [Slice.len_val] at this; exact this
      step with Slice.index_usize_spec as ⟨a, ha⟩
      step with Slice.index_usize_spec as ⟨b, hb⟩
      refine ⟨hv, fun c hc => ?_⟩
      cases hc
      have hx : args.val = [args.val[0]'(by omega), args.val[1]'(by omega)] := by
        apply List.ext_getElem (by simp; omega)
        intro n h1 h2
        match n, h2 with
        | 0, _ => rfl
        | 1, _ => rfl
      rw [hx] at hseed
      rw [ha, hb]
      exact hseed
    · simp [hv]

/-! ## Congruence of facts -/

/-- `survives(t, k, l)`: a fact of kind `k` survives agreement at `l`. -/
theorem survives_spec (t : RuleTable) (k : Std.U16) (l : Level) :
    survives t k l ⦃ b => b = true → rankL l ≤ rankL t.facts.val[k.val]! ⦄ := by
  unfold survives
  simp only [lift, bind_ok]
  have hk : (UScalar.cast .Usize k).val = k.val := by
    rw [UScalar.cast_val_eq]
    apply Nat.mod_eq_of_lt
    have := k.hBounds
    rcases Usize.bounds_eq with e | e <;> scalar_tac
  by_cases hlt : k.val < t.facts.length
  · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val, hk]; exact hlt))]
    simp only [rank_eq, bind_ok]
    step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
    simp only [decide_eq_true_eq]
    intro h
    have hl : k.val < t.facts.val.length := hlt
    simp only [hk] at hm
    rw [getElem!_pos t.facts.val k.val hl, ← hm, ← rankU_val, ← rankU_val]
    exact (UScalar.le_equiv _ _).mp h
  · rw [if_neg' (fun e => hlt (by
      have := (UScalar.lt_equiv _ _).mp e; rwa [alloc.vec.Vec.len_val, hk] at this))]
    simp only [WP.spec_ok, Bool.false_eq_true, false_implies]

/-- `fact_cong`'s loop: the arguments so far follow the replay's, and unless it failed, each
agrees, at the level so far, with the fact argument it replaces. -/
def FactUpTo {cert : EquationalCert} {t : RuleTable} (M : Model cert t) (rp : Replay) (a : ℕ)
    (args : Slice Std.Usize) :
    alloc.vec.Vec Std.Usize × Level × Option CertFault × Std.Usize → Prop
  | (v, level, fault, j) => ∃ ys : List Std.Usize, v.val = rp.concl_args.val ++ ys ∧
    (fault = none → ys.length = j.val ∧ j.val ≤ args.length ∧
      ∀ k < j.val, M.agree level rp.concl_args.val[a + k]!.val ys[k]!.val)

theorem fact_cong_loop_spec {cert : EquationalCert} {t : RuleTable} (M : Model cert t)
    (rp : Replay) (i a : Std.Usize) (args : Slice Std.Usize) (hlen : rp.concls.length = i.val)
    (hv : Valid M rp) (ha : a.val + args.length ≤ rp.concl_args.length)
    (hroom : rp.concl_args.length + args.length ≤ Usize.max) :
    fact_cong_loop rp.concls rp.concl_args i a args .Exact none 0#usize ⦃ r =>
      ∃ ys : List Std.Usize, r.1.val = rp.concl_args.val ++ ys ∧ (r.2.2 = none →
        ys.length = args.length ∧
        ∀ k < args.length, M.agree r.2.1 rp.concl_args.val[a.val + k]!.val ys[k]!.val) ⦄ := by
  unfold fact_cong_loop
  have hal : args.length = args.val.length := rfl
  have hcl : rp.concl_args.length = rp.concl_args.val.length := rfl
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Std.Usize × Level × Option CertFault × Std.Usize) =>
      (if st.2.2.1.isNone then 1 else 0) + (args.length - st.2.2.2.val))
    (FactUpTo M rp a.val args)
  · rintro ⟨v, level, fault, j⟩ ⟨ys, hvy, hinv⟩
    unfold fact_cong_loop.body
    cases fault with
    | some f =>
      simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true,
        ↓reduceIte, WP.spec_ok]
      exact ⟨ys, hvy, fun h => by cases h⟩
    | none =>
      obtain ⟨hyl, hj, hall⟩ := hinv rfl
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      by_cases hlt : j.val < args.length
      swap
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        exact ⟨ys, hvy, fun _ => ⟨by omega, fun k hk => hall k (by omega)⟩⟩
      rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
      have hvl : v.val.length = rp.concl_args.val.length + j.val := by
        rw [hvy, List.length_append, hyl]
      have hv' : Valid M { concls := rp.concls, concl_args := v } :=
        valid_append M rp v ys hv hvy
      step with Slice.index_usize_spec as ⟨s, hs⟩
      step with agreement_spec M { concls := rp.concls, concl_args := v } i s hlen hv' as ⟨r, hr⟩
      rcases r with ⟨x, y, l⟩ | f
      · have hxy := hr x y l rfl
        simp only
        step with Usize.add_spec as ⟨i3, hi3⟩
        step with alloc.vec.Vec.index_usize_spec as ⟨x', hx'⟩
        have hpre : v.val[i3.val]! = rp.concl_args.val[a.val + j.val]! := by
          rw [hi3, hvy, List.getElem!_append_left _ _ _ (by omega)]
        by_cases hx : x = x'
        · rw [if_pos' hx]
          have hpush : v.val.length < Usize.max := by omega
          step with alloc.vec.Vec.push_spec as ⟨v1, hv1⟩
          rw [join_eq]
          simp only [bind_ok]
          step with Usize.add_spec as ⟨j1, hj1⟩
          refine ⟨⟨ys ++ [y], by rw [hv1, hvy, List.append_assoc], fun _ => ⟨by simp; omega,
            by omega, fun k hk => ?_⟩⟩, by drop_tac⟩
          by_cases hkj : k = j.val
          · rw [hkj, List.getElem!_append_right _ _ _ (by omega), show j.val - ys.length = 0 by
              omega]
            have hx'' : x' = v.val[i3.val]! := by
              rw [hx', getElem!_pos v.val i3.val (by omega)]
            rw [← hpre, ← hx'', ← hx]
            exact M.agree_join_right hxy
          · rw [List.getElem!_append_left _ _ _ (by omega)]
            exact M.agree_join_left (hall k (by omega))
        · rw [if_neg' hx, WP.spec_ok]
          exact ⟨⟨ys, hvy, fun h => by cases h⟩, by drop_tac⟩
      · simp only [WP.spec_ok]
        exact ⟨⟨ys, hvy, fun h => by cases h⟩, by drop_tac⟩
  · exact ⟨[], by simp, fun _ => ⟨rfl, by simp, fun k hk => absurd hk (by simp)⟩⟩

/-- `FactCong(s)` at step `i`: a fact argument by argument in agreement with fact `s`, at a level
the fact survives, holds; its arguments are appended to the replay's. -/
theorem fact_cong_spec {t : RuleTable} (cert : EquationalCert) (M : Model cert t) (rp : Replay)
    (i s : Std.Usize) (hsteps : StepsLaid cert) (hi : i.val < cert.steps.length)
    (hlen : rp.concls.length = i.val) (hv : Valid M rp)
    (hroom : rp.concl_args.length + cert.step_args.length ≤ Usize.max) :
    fact_cong cert t rp i s ⦃ StepOk M rp ⦄ := by
  unfold fact_cong StepOk
  have hcl : rp.concl_args.length = rp.concl_args.val.length := rfl
  by_cases hsi : s.val < i.val
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega))]
    simp [hv]
  rw [if_neg' (fun h => by have := (UScalar.le_equiv _ _).mp h; omega)]
  have hsl : s.val < rp.concls.val.length := by
    have : rp.concls.length = rp.concls.val.length := rfl
    omega
  step with alloc.vec.Vec.index_usize_spec as ⟨c, hc⟩
  have hok := hv s.val (by omega)
  rw [getElem!_pos rp.concls.val s.val hsl, ← hc] at hok
  cases c with
  | Eq _ _ _ => simp [hv]
  | Holds k a b =>
    obtain ⟨hab, hb, hk⟩ := hok
    simp only [List.length_map] at hb
    step with step_args_spec cert hsteps i hi as ⟨args, hargs⟩
    have hal : args.length = args.val.length := rfl
    have hasl : args.length ≤ cert.step_args.length := by
      have : args.val.length ≤ cert.step_args.val.length := by rw [hargs]; simp [List.slice]
      exact this
    step with Usize.sub_spec as ⟨d, hd⟩
    by_cases hne : args.length = d.val
    swap
    · rw [if_pos' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, Slice.len_val]; exact hne)]
      simp [hv]
    rw [if_neg' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, Slice.len_val, not_not]; exact hne)]
    step with fact_cong_loop_spec M rp i a args hlen hv (by omega) (by omega) as
      ⟨v, level, fault, ys, hvy, hys⟩
    have hv' : Valid M { rp with concl_args := v } := valid_append M rp v ys hv hvy
    cases fault with
    | some f => simp [hv']
    | none =>
      obtain ⟨hyl, hagree⟩ := hys rfl
      step with survives_spec t k level as ⟨b1, hb1⟩
      by_cases hsv : b1 = true
      swap
      · rw [if_neg' hsv]
        simp [hv']
      rw [if_pos' hsv, WP.spec_ok]
      refine ⟨rfl, hv', fun c hc => ?_⟩
      cases hc
      refine conclOk_appended M rp.concl_args v ys k hvy ?_
      apply M.moves k.val level _ _ (hb1 hsv) _ hk
      apply List.forall₂_iff_get.mpr
      refine ⟨by simp; omega, fun n h1 h2 => ?_⟩
      simp only [List.length_take, List.length_drop, List.length_map] at h1
      have := hagree n (by omega)
      simp only [List.get_eq_getElem, List.getElem_take, List.getElem_drop, List.getElem_map]
      rw [getElem!_pos rp.concl_args.val (a.val + n) (by omega),
        getElem!_pos ys n (by simp at h2; omega)] at this
      exact this

/-! ## Operators against patterns -/

/-- `same_bytes`' loop: the bytes before `j` are the same. -/
theorem same_bytes_loop_spec (x y : Slice Std.U8) :
    same_bytes_loop x y 0#usize ⦃ j => j.val ≤ x.length ∧ j.val ≤ y.length ∧
      x.val.take j.val = y.val.take j.val ∧
      (j.val < x.length → j.val < y.length → x.val[j.val]! ≠ y.val[j.val]!) ⦄ := by
  unfold same_bytes_loop
  have hxl : x.length = x.val.length := rfl
  have hyl : y.length = y.val.length := rfl
  have hcap : x.val.length ≤ Usize.max := x.property
  apply loop.spec_decr_nat (fun j : Std.Usize => x.length - j.val)
    (fun j : Std.Usize => j.val ≤ x.length ∧ j.val ≤ y.length ∧
      x.val.take j.val = y.val.take j.val)
  · rintro j ⟨hjx, hjy, htake⟩
    unfold same_bytes_loop.body
    dsimp only
    by_cases hx : j.val < x.length
    swap
    · rw [if_neg' (fun h => hx ((lt_len_iff _ _).mp h))]
      simp only [WP.spec_ok]
      exact ⟨hjx, hjy, htake, fun h => absurd h hx⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hx)]
    by_cases hy : j.val < y.length
    swap
    · rw [if_neg' (fun h => hy ((lt_len_iff _ _).mp h))]
      simp only [WP.spec_ok]
      exact ⟨hjx, hjy, htake, fun _ h => absurd h hy⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hy)]
    step with Slice.index_usize_spec as ⟨a, ha⟩
    step with Slice.index_usize_spec as ⟨b, hb⟩
    by_cases hab : a = b
    · rw [if_pos' hab]
      step with Usize.add_spec as ⟨j1, hj1⟩
      refine ⟨by omega, by omega, ?_, by omega⟩
      rw [hj1, take_succ_of_lt _ _ (by omega), take_succ_of_lt _ _ (by omega), htake, ← ha,
        ← hb, hab]
    · rw [if_neg' hab]
      simp only [WP.spec_ok]
      refine ⟨hjx, hjy, htake, fun _ _ => ?_⟩
      rw [getElem!_pos x.val j.val (by omega), getElem!_pos y.val j.val (by omega), ← ha, ← hb]
      exact hab
  · exact ⟨by simp, by simp, by simp⟩

/-- `same_bytes(x, y)` holds only of the same bytes. -/
theorem same_bytes_spec (x y : Slice Std.U8) :
    same_bytes x y ⦃ r => r = true → x.val = y.val ⦄ := by
  unfold same_bytes
  have hxl : x.length = x.val.length := rfl
  have hyl : y.length = y.val.length := rfl
  step with same_bytes_loop_spec as ⟨j, hjx, hjy, htake, _⟩
  by_cases hjx' : j = Slice.len x
  · rw [if_pos' hjx']
    simp only [WP.spec_ok, decide_eq_true_eq]
    intro hjy'
    have h1 : j.val = x.length := by rw [hjx', Slice.len_val]
    have h2 : j.val = y.length := by rw [hjy', Slice.len_val]
    rw [← List.take_of_length_le (show x.val.length ≤ j.val by omega),
      ← List.take_of_length_le (l := y.val) (show y.val.length ≤ j.val by omega), htake]
  · rw [if_neg' hjx']
    simp only [WP.spec_ok, Bool.false_eq_true, false_implies]

/-- String `s` of `bytes` under well formed spans `indptr`, sliced. -/
theorem str_at_spec (bytes : Slice Std.U8) (indptr : Slice Std.Usize) (s : Std.U32)
    (hsp : SpansOk (indptr.val.map (·.val)) bytes.length) (hs : s.val + 1 < indptr.length) :
    str_at bytes indptr s ⦃ r => r.val =
      bytes.val.slice (indptr.val.map (·.val))[s.val]! (indptr.val.map (·.val))[s.val + 1]! ⦄ := by
  unfold str_at
  simp only [lift, bind_ok]
  have hc : (UScalar.cast .Usize s).val = s.val := u32_usize s
  have hil : indptr.length = indptr.val.length := rfl
  have hml : (indptr.val.map (·.val)).length = indptr.length := by simp
  have hget : ∀ k, k < indptr.length → (indptr.val[k]!).val = (indptr.val.map (·.val))[k]! := by
    intro k hk
    rw [getElem!_pos indptr.val k hk, getElem!_pos _ k (by rw [hml]; omega)]
    simp
  step with Slice.index_usize_spec as ⟨i1, hi1⟩
  step with Usize.add_spec as ⟨i3, hi3⟩
  step with Slice.index_usize_spec as ⟨i4, hi4⟩
  have h1 : i1.val = (indptr.val.map (·.val))[s.val]! := by
    rw [← hget s.val (by omega), getElem!_pos indptr.val s.val (by omega)]
    simp only [hi1, hc]
  have h4 : i4.val = (indptr.val.map (·.val))[s.val + 1]! := by
    rw [← hget (s.val + 1) (by omega), getElem!_pos indptr.val (s.val + 1) (by omega)]
    simp only [hi4, hi3, hc]
  have hle : i1.val ≤ i4.val := by
    rw [h1, h4]; exact spans_mono hsp _ (by rw [hml]; omega)
  have hend : i4.val ≤ bytes.length := by
    rw [h4]; exact spans_le_last hsp _ (by rw [hml]; omega)
  step as ⟨r, hr, _⟩
  rw [hr, h1, h4]

/-- An operator equal to a pattern's that is no string atom matches it. -/
theorem opMatches_of_eq (cert : EquationalCert) (t : RuleTable) {got want : CheckedOp}
    (h : got = want) (hs : ∀ a, got ≠ .StrLit a) : opMatches cert t got want := by
  subst h
  cases got <;> first | exact absurd rfl (hs _) | simp [opMatches]

/-- `same_op(dag, t, got, want)`: a term's operator matches a pattern's, a string atom by its
bytes. -/
theorem same_op_spec (cert : EquationalCert) (t : RuleTable) (got want : CheckedOp)
    (hd : SpansOk (vdims cert.terms.str_indptr) cert.terms.str_bytes.length)
    (ht : SpansOk (vdims t.str_indptr) t.str_bytes.length)
    (hw : ∀ b, want = .StrLit b → b.val + 1 < t.str_indptr.length) :
    same_op cert.terms t got want ⦃ r => r = true → opMatches cert t got want ⦄ := by
  unfold same_op
  cases got
  case StrLit a =>
    cases want
    case StrLit b =>
      have hne := hd.1
      have hpos : 0 < cert.terms.str_indptr.length := by
        have : (vdims cert.terms.str_indptr).length = cert.terms.str_indptr.length := by
          simp [vdims]
        rw [← this]; exact List.length_pos_iff.mpr hne
      step with names_str_spec cert.terms a hpos as ⟨n, hn⟩
      by_cases hlt : a.val < cert.terms.str_indptr.length - 1
      swap
      · simp [hn, hlt]
      rw [hn, decide_eq_true hlt, if_pos' rfl]
      have hb := hw b rfl
      have hdl : cert.terms.str_indptr.length = cert.terms.str_indptr.val.length := rfl
      have htl : t.str_indptr.length = t.str_indptr.val.length := rfl
      step with str_at_spec (alloc.vec.Vec.deref cert.terms.str_bytes)
        (alloc.vec.Vec.deref cert.terms.str_indptr) a (by simpa [alloc.vec.Vec.deref] using hd)
        (by simp [alloc.vec.Vec.deref]; omega) as ⟨x, hx⟩
      step with str_at_spec (alloc.vec.Vec.deref t.str_bytes) (alloc.vec.Vec.deref t.str_indptr) b
        (by simpa [alloc.vec.Vec.deref] using ht) (by simp [alloc.vec.Vec.deref]; omega) as ⟨y, hy⟩
      apply WP.spec_mono (same_bytes_spec x y)
      intro r h hr
      have hxy := h hr
      simp only [opMatches, strOf]
      rw [spanOf_eq _ _ _ (by omega), spanOf_eq _ _ _ (by omega)]
      simp only [alloc.vec.Vec.deref, Slice.from_val] at hx hy
      rw [← hx, ← hy, hxy]
    all_goals
      apply WP.spec_mono (same_ops_sound _ _)
      intro r h hr
      cases h hr
  all_goals
    apply WP.spec_mono (same_ops_sound _ _)
    intro r h hr
    exact opMatches_of_eq cert t (h hr) (by intro a e; cases e)


/-! ## Patterns -/

theorem getElem!_map_val {l : List Std.Usize} {n : ℕ} (h : n < l.length) :
    (l.map (·.val))[n]! = l[n]!.val := by
  rw [getElem!_pos _ n (by simp; exact h), getElem!_pos l n h, List.getElem_map]

/-- The table's patterns are well laid out: each row's pattern nodes a span of `pats`, each
pattern node's children a span of `pat_children`, each pattern string a table string. -/
def PatsLaid (t : RuleTable) : Prop :=
  t.pat_rows.length = t.levels.length + 1 ∧ SpansOk (vdims t.pat_rows) t.pats.length ∧
    t.pat_indptr.length = t.pats.length + 1 ∧
    SpansOk (vdims t.pat_indptr) t.pat_children.length ∧
    SpansOk (vdims t.str_indptr) t.str_bytes.length ∧
    ∀ g < t.pats.length, ∀ b, t.pats.val[g]! = .Op (.StrLit b) → b.val + 1 < t.str_indptr.length

/-- Pattern node `p` of the row at `base` binds `bound`'s node `p`: any node for a variable, an
operator's node that operator over the nodes its pattern children are bound to. -/
def BindsAt (cert : EquationalCert) (t : RuleTable) (base p : ℕ) (bound : List ℕ) : Prop :=
  match t.pats.val[base + p]! with
  | .Var => True
  | .Op op => (∃ got, cert.terms.ops.val[bound[p]!]? = some got ∧ opMatches cert t got op) ∧
    childrenOf cert.terms bound[p]! = (patKids t (base + p)).map (bound[·]!)

/-- `pattern_node_binds`' loop: each child before `j` is the node its pattern child is bound to. -/
theorem pattern_node_binds_loop_spec (bound kids pats : Slice Std.Usize)
    (hl : kids.length = pats.length) :
    pattern_node_binds_loop bound kids pats 0#usize ⦃ j => j.val ≤ kids.length ∧
      ∀ k < j.val, pats.val[k]!.val < bound.length ∧
        kids.val[k]! = bound.val[pats.val[k]!.val]! ⦄ := by
  unfold pattern_node_binds_loop
  have hkl : kids.length = kids.val.length := rfl
  have hpl : pats.length = pats.val.length := rfl
  have hbl : bound.length = bound.val.length := rfl
  have hcap : kids.val.length ≤ Usize.max := kids.property
  apply loop.spec_decr_nat (fun j : Std.Usize => kids.length - j.val)
    (fun j : Std.Usize => j.val ≤ kids.length ∧ ∀ k < j.val, pats.val[k]!.val < bound.length ∧
      kids.val[k]! = bound.val[pats.val[k]!.val]!)
  · rintro j ⟨hj, hall⟩
    unfold pattern_node_binds_loop.body
    dsimp only
    by_cases hlt : j.val < kids.length
    swap
    · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
      simp only [WP.spec_ok]
      exact ⟨hj, hall⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
    step with Slice.index_usize_spec as ⟨q, hq⟩
    by_cases hqb : q.val < bound.length
    swap
    · rw [if_neg' (fun h => hqb ((lt_len_iff _ _).mp h))]
      simp only [WP.spec_ok]
      exact ⟨hj, hall⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hqb)]
    step with Slice.index_usize_spec as ⟨c, hc⟩
    step with Slice.index_usize_spec as ⟨m, hm⟩
    by_cases hcm : c = m
    · rw [if_pos' hcm]
      step with Usize.add_spec as ⟨j1, hj1⟩
      refine ⟨by omega, fun k hk => ?_, by omega⟩
      by_cases hkj : k = j.val
      · rw [hkj, getElem!_pos pats.val j.val (by omega), ← hq,
          getElem!_pos kids.val j.val (by omega), ← hc, hcm, hm,
          getElem!_pos bound.val q.val (by omega)]
        exact ⟨hqb, rfl⟩
      · exact hall k (by omega)
    · rw [if_neg' hcm]
      simp only [WP.spec_ok]
      exact ⟨hj, hall⟩
  · exact ⟨by simp, fun k hk => absurd hk (by simp)⟩

/-- `pattern_node_binds(dag, t, base, p, bound)`: pattern node `p` of the row at `base` binds. -/
theorem pattern_node_binds_spec (cert : EquationalCert) (t : RuleTable) (hlay : Layout cert.terms)
    (hpats : PatsLaid t) (base p : Std.Usize) (bound : Slice Std.Usize)
    (hg : base.val + p.val < t.pats.length) (hp : p.val < bound.length)
    (hm : bound.val[p.val]!.val < cert.terms.ops.length) :
    pattern_node_binds cert.terms t base p bound ⦃ b => b = true →
      BindsAt cert t base.val p.val (bound.val.map (·.val)) ⦄ := by
  obtain ⟨-, -, hipl, hisp, hstr, hpstr⟩ := hpats
  have hbl : bound.length = bound.val.length := rfl
  have hpl : t.pats.length = t.pats.val.length := rfl
  unfold pattern_node_binds BindsAt
  step with Usize.add_spec as ⟨g, hgv⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨pat, hpat⟩
  rw [← hgv, getElem!_pos t.pats.val g.val (by omega), ← hpat]
  cases pat with
  | Var => simp only [WP.spec_ok, implies_true]
  | Op op =>
    step with Slice.index_usize_spec as ⟨m, hmv⟩
    have hm' : m.val < cert.terms.ops.length := by
      rw [hmv, ← getElem!_pos bound.val p.val (by omega)]; exact hm
    step with children_spec cert.terms hlay m hm' as ⟨kids, hkids⟩
    refine spanned_bind_spec t.pat_indptr t.pat_children hisp g (by omega) _ _ ?_
    intro pats hpats'
    step with alloc.vec.Vec.index_usize_spec as ⟨co, hco⟩
    have hd := hlay.2.2.2.1
    step with same_op_spec cert t co op hd hstr (fun b hb => hpstr g.val (by omega) b
      (by rw [getElem!_pos t.pats.val g.val (by omega), ← hpat, hb])) as ⟨same, hsame⟩
    by_cases hs : same = true
    swap
    · rw [if_neg' hs]
      simp only [WP.spec_ok, Bool.false_eq_true, false_implies]
    rw [if_pos' hs]
    have hkl : kids.length = kids.val.length := rfl
    have hpl' : pats.length = pats.val.length := rfl
    by_cases hlen : kids.length = pats.length
    swap
    · rw [if_pos' ((len_bne_iff' kids pats).mpr hlen)]
      simp only [WP.spec_ok, Bool.false_eq_true, false_implies]
    rw [if_neg' (fun h => (len_bne_iff' kids pats).mp h hlen)]
    step with pattern_node_binds_loop_spec bound kids pats hlen as ⟨j, hj, hall⟩
    simp only [decide_eq_true_eq]
    intro hjk
    have hjk' : j.val = kids.length := by rw [hjk, Slice.len_val]
    have hmb : bound.val[p.val]! = m := by
      rw [getElem!_pos bound.val p.val (by omega), hmv]
    refine ⟨⟨co, ?_, hsame hs⟩, ?_⟩
    · rw [getElem!_map_val (by omega), hmb, hco,
        List.getElem?_eq_getElem (show m.val < cert.terms.ops.val.length from hm')]
    · rw [getElem!_map_val (by omega), hmb, ← hkids]
      unfold patKids
      rw [spanOf_eq _ _ _ (by omega), ← hpats']
      apply List.ext_getElem (by simp [dims]; omega)
      intro k h1 h2
      simp only [dims, List.length_map] at h1
      have hk := hall k (by omega)
      simp only [dims, List.getElem_map]
      rw [getElem!_pos kids.val k (by omega)] at hk
      have h1' : (pats.val[k]'(by omega)).val < bound.val.length := by
        have := hk.1; rwa [getElem!_pos pats.val k (by omega)] at this
      rw [hk.2, getElem!_pos pats.val k (by omega), getElem!_map_val h1']

/-- `binds(dag, t, base, bound)`: every pattern node of the row at `base` binds `bound`. -/
theorem binds_spec (cert : EquationalCert) (t : RuleTable) (hlay : Layout cert.terms)
    (hpats : PatsLaid t) (base : Std.Usize) (bound : Slice Std.Usize)
    (hg : base.val + bound.length ≤ t.pats.length) :
    binds cert.terms t base bound ⦃ b => b = true → ∀ p < bound.length,
      bound.val[p]!.val < cert.terms.ops.length ∧
      BindsAt cert t base.val p (bound.val.map (·.val)) ⦄ := by
  unfold binds binds_loop
  have hbl : bound.length = bound.val.length := rfl
  have hcap : bound.val.length ≤ Usize.max := bound.property
  apply loop.spec_decr_nat
    (fun (st : Bool × Std.Usize) => (if st.1 then 1 else 0) + (bound.length - st.2.val))
    (fun (st : Bool × Std.Usize) => st.2.val ≤ bound.length ∧ (st.1 = true → ∀ p < st.2.val,
      bound.val[p]!.val < cert.terms.ops.length ∧
      BindsAt cert t base.val p (bound.val.map (·.val))))
  · rintro ⟨ok1, p⟩ ⟨hp, hall⟩
    dsimp only at hp hall
    unfold binds_loop.body
    dsimp only
    cases ok1 with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, false_implies]
    | true =>
      rw [if_pos' rfl]
      by_cases hlt : p.val < bound.length
      swap
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        intro _ q hq
        exact hall rfl q (by omega)
      rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
      step with Slice.index_usize_spec as ⟨m, hmv⟩
      have hmb : bound.val[p.val]! = m := by rw [getElem!_pos bound.val p.val (by omega), hmv]
      by_cases hmo : m.val < cert.terms.ops.length
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; exact hmo))]
        step with pattern_node_binds_spec cert t hlay hpats base p bound (by omega) hlt
          (by rw [hmb]; exact hmo) as ⟨b, hb⟩
        step with Usize.add_spec as ⟨p1, hp1⟩
        refine ⟨by omega, fun h q hq => ?_, ?_⟩
        · by_cases hqp : q = p.val
          · rw [hqp, hmb]; exact ⟨hmo, hb h⟩
          · exact hall rfl q (by omega)
        · cases b <;> simp <;> omega
      · rw [if_neg' (fun e => hmo (by
          have := (UScalar.lt_equiv _ _).mp e; rwa [alloc.vec.Vec.len_val] at this))]
        simp only [bind_ok]
        step with Usize.add_spec as ⟨p1, hp1⟩
        exact ⟨by omega, (fun h => by cases h), by simp; omega⟩
  · exact ⟨by simp, fun _ p hp => absurd hp (by simp)⟩


/-! ## Guards -/

/-- Whether a guard cites a premise: an equality or a fact does, a primitive does not. -/
def citesG : Guard → Bool
  | .Prim _ => false
  | _ => true

theorem cites_eq (g : Guard) : cites g = ok (citesG g) := by cases g <;> simp [cites, citesG]

/-- What guard `g` asserts of its argument nodes `xs` at level `l`. -/
def GuardWant {cert : EquationalCert} {t : RuleTable} (M : Model cert t) (l : Level) :
    Guard → List ℕ → Prop
  | .Eq, [x, y] => M.agree l x y
  | .Eq, _ => False
  | .Fact k, xs => M.holds k.val xs
  | .Prim p, xs => PrimHolds cert p xs

/-- What a guard asserts at a level holds at every looser one. -/
theorem guardWant_mono {cert : EquationalCert} {t : RuleTable} (M : Model cert t)
    {l m : Level} (h : rankL l ≤ rankL m) (g : Guard) (xs : List ℕ)
    (hg : GuardWant M l g xs) : GuardWant M m g xs := by
  cases g with
  | Eq =>
    match xs, hg with
    | [x, y], hg => exact M.mono l m x y h hg
  | Fact k => exact hg
  | Prim p => exact hg

/-- `fact_premise(s, kind, want)`: conclusion `s`, before step `i`, states fact `kind` of `want`. -/
theorem fact_premise_spec {cert : EquationalCert} {t : RuleTable} (M : Model cert t)
    (rp : Replay) (i s : Std.Usize) (kind : Std.U16) (want : Slice Std.Usize)
    (hlen : rp.concls.length = i.val) (hv : Valid M rp) :
    fact_premise rp i s kind want ⦃ r => ∀ l, r = .Ok l →
      M.holds kind.val (want.val.map (·.val)) ⦄ := by
  unfold fact_premise
  by_cases hsi : s.val < i.val
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega))]
    simp
  rw [if_neg' (fun h => by have := (UScalar.le_equiv _ _).mp h; omega)]
  have hsl : s.val < rp.concls.val.length := by
    have : rp.concls.length = rp.concls.val.length := rfl
    omega
  step with alloc.vec.Vec.index_usize_spec as ⟨c, hc⟩
  have hok := hv s.val (by omega)
  rw [getElem!_pos rp.concls.val s.val hsl, ← hc] at hok
  cases c with
  | Eq _ _ _ => simp
  | Holds k a b =>
    obtain ⟨hab, hb, hk⟩ := hok
    simp only [List.length_map] at hb
    simp only
    by_cases hkk : k = kind
    swap
    · rw [if_neg' hkk]
      simp
    rw [if_pos' hkk]
    step with alloc.vec.Vec.index_Range_spec as ⟨s1, hs1, _⟩
    step with same_spec as ⟨b1, hb1⟩
    by_cases hsame : b1 = true
    swap
    · rw [if_neg' hsame]
      simp
    rw [if_pos' hsame, WP.spec_ok]
    intro l _
    rw [← hkk, ← (hb1.mp hsame), hs1]
    simpa [List.slice, List.map_take, List.map_drop] using hk

/-- `guard_nodes(t, g, bound)`: guard `g`'s argument nodes, its arguments' bound nodes. -/
theorem guard_nodes_spec (t : RuleTable) (g : Std.Usize) (bound : Slice Std.Usize)
    (hg : g.val + 1 < t.guard_indptr.length)
    (hsp : SpansOk (vdims t.guard_indptr) t.guard_args.length)
    (hargs : ∀ a ∈ spanOf t.guard_indptr t.guard_args.val g.val, a.val < bound.length) :
    guard_nodes t g bound ⦃ want =>
      want.val = (spanOf t.guard_indptr t.guard_args.val g.val).map (bound.val[·.val]!) ⦄ := by
  unfold guard_nodes guard_nodes_loop
  have hipl : t.guard_indptr.length = t.guard_indptr.val.length := rfl
  have hal : t.guard_args.length = t.guard_args.val.length := rfl
  have hipv : (vdims t.guard_indptr).length = t.guard_indptr.length := by simp [vdims]
  have hget : ∀ k, k < t.guard_indptr.length →
      (t.guard_indptr.val[k]!).val = (vdims t.guard_indptr)[k]! := by
    intro k hk
    rw [getElem!_pos t.guard_indptr.val k hk, getElem!_pos (vdims t.guard_indptr) k (by omega)]
    simp [vdims]
  have hk1le : (vdims t.guard_indptr)[g.val + 1]! ≤ t.guard_args.length :=
    spans_le_last hsp _ (by omega)
  have hk01 : (vdims t.guard_indptr)[g.val]! ≤ (vdims t.guard_indptr)[g.val + 1]! :=
    spans_mono hsp _ (by omega)
  have hspan : spanOf t.guard_indptr t.guard_args.val g.val =
      (t.guard_args.val.drop (vdims t.guard_indptr)[g.val]!).take
        ((vdims t.guard_indptr)[g.val + 1]! - (vdims t.guard_indptr)[g.val]!) := by
    rw [spanOf_eq _ _ _ (by omega)]; simp [List.slice]
  step with alloc.vec.Vec.index_usize_spec as ⟨k0, hk0⟩
  have hk0v : k0.val = (vdims t.guard_indptr)[g.val]! := by
    rw [← hget g.val (by omega), getElem!_pos t.guard_indptr.val g.val (by omega), hk0]
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Std.Usize × Std.Usize) => t.guard_args.length - st.2.val)
    (fun st => k0.val ≤ st.2.val ∧ st.2.val ≤ (vdims t.guard_indptr)[g.val + 1]! ∧
      st.1.val = ((t.guard_args.val.drop k0.val).take (st.2.val - k0.val)).map
        (bound.val[·.val]!))
  · rintro ⟨want, k⟩ ⟨hk0k, hkk1, hw⟩
    dsimp only at hk0k hkk1 hw ⊢
    unfold guard_nodes_loop.body
    step with Usize.add_spec as ⟨g1, hg1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨k1, hk1⟩
    have hk1v : k1.val = (vdims t.guard_indptr)[g.val + 1]! := by
      rw [← hg1, ← hget g1.val (by omega), getElem!_pos t.guard_indptr.val g1.val (by omega),
        hk1]
    by_cases hlt : k.val < k1.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
      step with alloc.vec.Vec.index_usize_spec as ⟨a, ha⟩
      have hamem : a ∈ spanOf t.guard_indptr t.guard_args.val g.val := by
        rw [hspan, ha, ← hk0v]
        apply List.mem_iff_getElem.mpr
        refine ⟨k.val - k0.val, by rw [List.length_take, List.length_drop]; omega, ?_⟩
        simp only [List.getElem_take, List.getElem_drop]
        congr 1; omega
      have hab := hargs a hamem
      step with Slice.index_usize_spec as ⟨m, hm⟩
      have hwl : want.val.length = k.val - k0.val := by rw [hw]; simp; omega
      have hpush : want.val.length < Usize.max := by
        have := t.guard_args.property; omega
      step with alloc.vec.Vec.push_spec as ⟨want1, hw1⟩
      step with Usize.add_spec as ⟨k2, hk2⟩
      refine ⟨by omega, by omega, ?_, by omega⟩
      rw [hw1, hk2, hw, show k.val + 1 - k0.val = (k.val - k0.val) + 1 by omega,
        take_succ_of_lt _ _ (by simp; omega), List.map_append]
      have hkk0 : k0.val + (k.val - k0.val) = k.val := by omega
      simp only [List.getElem_drop, List.map_cons, List.map_nil, hkk0]
      rw [← ha, getElem!_pos bound.val a.val (by omega), ← hm]
    · rw [if_neg' (fun e => hlt ((UScalar.lt_equiv _ _).mp e))]
      simp only [WP.spec_ok]
      rw [hw, hspan, ← hk0v, show k.val = (vdims t.guard_indptr)[g.val + 1]! by omega]
  · exact ⟨le_refl _, by show k0.val ≤ _; omega, by simp⟩

/-- `guard_level(guard, want, premises, next)` at step `i`: where it gives a level, the guard
holds of `want` at it, citing premise `next` where the guard cites one. -/
theorem guard_level_spec {t : RuleTable} (cert : EquationalCert) (M : Model cert t) (rp : Replay)
    (i : Std.Usize) (hlen : rp.concls.length = i.val) (hv : Valid M rp) (guard : Guard)
    (want premises : Slice Std.Usize) (next : Std.Usize)
    (hnext : citesG guard = true → next.val < premises.length)
    (hprim : ∀ p, prim_holds cert.terms p want ⦃ b => b = true →
      PrimHolds cert p (want.val.map (·.val)) ⦄) :
    guard_level cert.terms rp i guard want premises next ⦃ r => ∀ l, r = .Ok l →
      GuardWant M l guard (want.val.map (·.val)) ⦄ := by
  unfold guard_level
  have hwl : want.length = want.val.length := rfl
  cases guard with
  | Eq =>
    have hn := hnext rfl
    step with Slice.index_usize_spec as ⟨s, _⟩
    step with agreement_spec M rp i s hlen hv as ⟨r, hr⟩
    rcases r with ⟨x, y, l⟩ | f
    · have hxy := hr x y l rfl
      simp only [branch_ok, bind_ok]
      split_ifs with h2
      swap
      · simp
      have h2' : want.length = 2 := by
        have := congrArg UScalar.val h2; rwa [Slice.len_val] at this
      step with Slice.index_usize_spec as ⟨w0, hw0⟩
      by_cases hx : x = w0
      swap
      · rw [if_neg' hx]; simp
      rw [if_pos' hx]
      step with Slice.index_usize_spec as ⟨w1, hw1⟩
      by_cases hy : y = w1
      swap
      · rw [if_neg' hy]; simp
      rw [if_pos' hy, WP.spec_ok]
      intro l' hl
      cases hl
      have hx2 : want.val = [want.val[0]'(by omega), want.val[1]'(by omega)] := by
        apply List.ext_getElem (by simp; omega)
        intro n h1 h2
        match n, h2 with
        | 0, _ => rfl
        | 1, _ => rfl
      rw [hx2]
      show M.agree l (want.val[0]'(by omega)).val (want.val[1]'(by omega)).val
      rw [← hw0, ← hw1, ← hx, ← hy]
      exact hxy
    · simp [branch_err, from_residual_err]
  | Fact kind =>
    have hn := hnext rfl
    step with Slice.index_usize_spec as ⟨s, _⟩
    exact fact_premise_spec M rp i s kind want hlen hv
  | Prim p =>
    step with hprim p as ⟨b, hb⟩
    by_cases hbt : b = true
    · rw [if_pos' hbt, WP.spec_ok]
      intro l _
      exact hb hbt
    · rw [if_neg' hbt]; simp


/-- The table's guards are well laid out: each row's guards a span of `guards`, each guard's
arguments a span of `guard_args`. -/
def GuardsLaid (t : RuleTable) : Prop :=
  t.guard_rows.length = t.levels.length + 1 ∧ SpansOk (vdims t.guard_rows) t.guards.length ∧
    t.guard_indptr.length = t.guards.length + 1 ∧
    SpansOk (vdims t.guard_indptr) t.guard_args.length

/-- How many of the `n` guards from `g0` cite a premise. -/
def citesUpTo (t : RuleTable) (g0 : ℕ) : ℕ → ℕ
  | 0 => 0
  | n + 1 => citesUpTo t g0 n + if citesG t.guards.val[g0 + n]! then 1 else 0

theorem citesUpTo_mono (t : RuleTable) (g0 : ℕ) {m n : ℕ} (h : m ≤ n) :
    citesUpTo t g0 m ≤ citesUpTo t g0 n := by
  induction n with
  | zero => simp_all
  | succ n ih =>
    rcases Nat.lt_or_eq_of_le h with h | h
    · have := ih (by omega); simp only [citesUpTo]; split <;> omega
    · rw [h]

/-- `premise_count(t, r)`: how many of row `r`'s guards cite a premise. -/
theorem premise_count_spec (t : RuleTable) (hg : GuardsLaid t) (r : Std.Usize)
    (hr : r.val < t.levels.length) :
    premise_count t r ⦃ c => c.val = citesUpTo t (vdims t.guard_rows)[r.val]!
      ((vdims t.guard_rows)[r.val + 1]! - (vdims t.guard_rows)[r.val]!) ⦄ := by
  obtain ⟨hgl, hgsp, -, -⟩ := hg
  unfold premise_count premise_count_loop
  have hipl : t.guard_rows.length = t.guard_rows.val.length := rfl
  have hipv : (vdims t.guard_rows).length = t.guard_rows.length := by simp [vdims]
  have hget : ∀ k, k < t.guard_rows.length →
      (t.guard_rows.val[k]!).val = (vdims t.guard_rows)[k]! := by
    intro k hk
    rw [getElem!_pos t.guard_rows.val k hk, getElem!_pos (vdims t.guard_rows) k (by omega)]
    simp [vdims]
  have h01 : (vdims t.guard_rows)[r.val]! ≤ (vdims t.guard_rows)[r.val + 1]! :=
    spans_mono hgsp _ (by omega)
  have h1le : (vdims t.guard_rows)[r.val + 1]! ≤ t.guards.length := spans_le_last hgsp _ (by omega)
  have hcap : t.guards.val.length ≤ Usize.max := t.guards.property
  have hgl' : t.guards.length = t.guards.val.length := rfl
  step with alloc.vec.Vec.index_usize_spec as ⟨g0, hg0⟩
  have hg0v : g0.val = (vdims t.guard_rows)[r.val]! := by
    rw [← hget r.val (by omega), getElem!_pos t.guard_rows.val r.val (by omega), hg0]
  rw [← hg0v]
  apply loop.spec_decr_nat
    (fun (st : Std.Usize × Std.Usize) => t.guards.length - st.2.val)
    (fun st => g0.val ≤ st.2.val ∧ st.2.val ≤ (vdims t.guard_rows)[r.val + 1]! ∧
      st.1.val = citesUpTo t g0.val (st.2.val - g0.val))
  · rintro ⟨count, g⟩ ⟨hgg, hg1, hc⟩
    dsimp only at hgg hg1 hc ⊢
    unfold premise_count_loop.body
    step with Usize.add_spec as ⟨r1, hr1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
    have hev : e.val = (vdims t.guard_rows)[r.val + 1]! := by
      rw [← hr1, ← hget r1.val (by omega), getElem!_pos t.guard_rows.val r1.val (by omega), he]
    by_cases hlt : g.val < e.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
      step with alloc.vec.Vec.index_usize_spec as ⟨gd, hgd⟩
      rw [cites_eq]
      simp only [bind_ok]
      have hcount : (if citesG gd then count.val + 1 else count.val) ≤ Usize.max := by
        have : count.val ≤ g.val - g0.val := by
          rw [hc]
          exact le_trans (citesUpTo_mono t g0.val (le_refl _)) (by
            clear hc; induction (g.val - g0.val) with
            | zero => simp [citesUpTo]
            | succ n ih => simp only [citesUpTo]; split <;> omega)
        split <;> omega
      split
      · rename_i hcg
        step with Usize.add_spec as ⟨c1, hc1⟩
        step with Usize.add_spec as ⟨g2, hg2⟩
        refine ⟨by omega, by omega, ?_, by omega⟩
        rw [hc1, hg2, show g.val + 1 - g0.val = (g.val - g0.val) + 1 by omega, citesUpTo,
          show g0.val + (g.val - g0.val) = g.val by omega,
          getElem!_pos t.guards.val g.val (by omega), ← hgd, if_pos' hcg, hc]
      · rename_i hcg
        simp only [bind_ok]
        step with Usize.add_spec as ⟨g2, hg2⟩
        refine ⟨by omega, by omega, ?_, by omega⟩
        rw [hg2, show g.val + 1 - g0.val = (g.val - g0.val) + 1 by omega, citesUpTo,
          show g0.val + (g.val - g0.val) = g.val by omega,
          getElem!_pos t.guards.val g.val (by omega), ← hgd, if_neg' hcg, Nat.add_zero, hc]
    · rw [if_neg' (fun e' => hlt ((UScalar.lt_equiv _ _).mp e'))]
      simp only [WP.spec_ok]
      rw [hc, show g.val = (vdims t.guard_rows)[r.val + 1]! by omega]
  · exact ⟨le_refl _, by show g0.val ≤ _; omega, by simp [citesUpTo]⟩


/-- `guards_level`'s loop: unless it failed, the guards of row `r` before `g` hold at the level
so far, `next` counting the premises they cited. -/
def GuardsUpTo {cert : EquationalCert} {t : RuleTable} (M : Model cert t) (g0 g1 : ℕ)
    (bound : Slice Std.Usize) :
    Level × Option CertFault × Std.Usize × Std.Usize → Prop
  | (level, fault, next, g) => fault = none → g0 ≤ g.val ∧ g.val ≤ g1 ∧
    next.val = citesUpTo t g0 (g.val - g0) ∧ ∀ g', g0 ≤ g' → g' < g.val →
      GuardWant M level t.guards.val[g']!
        ((spanOf t.guard_indptr t.guard_args.val g').map (fun a => (bound.val[a.val]!).val))

/-- `guards_level(r, bound, premises)` at step `i`: where it gives a level, each of row `r`'s
guards holds of the nodes `bound` binds its arguments to, at that level. -/
theorem guards_level_spec {t : RuleTable} (cert : EquationalCert) (M : Model cert t)
    (rp : Replay) (i r : Std.Usize) (bound premises : Slice Std.Usize)
    (hlen : rp.concls.length = i.val) (hv : Valid M rp) (hgl : GuardsLaid t)
    (hr : r.val < t.levels.length)
    (hargs : ∀ g, (vdims t.guard_rows)[r.val]! ≤ g → g < (vdims t.guard_rows)[r.val + 1]! →
      ∀ a ∈ spanOf t.guard_indptr t.guard_args.val g, a.val < bound.length)
    (hprem : premises.length = citesUpTo t (vdims t.guard_rows)[r.val]!
      ((vdims t.guard_rows)[r.val + 1]! - (vdims t.guard_rows)[r.val]!))
    (hprim : ∀ p (want : Slice Std.Usize), prim_holds cert.terms p want ⦃ b => b = true →
      PrimHolds cert p (want.val.map (·.val)) ⦄) :
    guards_level cert.terms t rp i r bound premises ⦃ res => ∀ l, res = .Ok l →
      ∀ g, (vdims t.guard_rows)[r.val]! ≤ g → g < (vdims t.guard_rows)[r.val + 1]! →
        GuardWant M l t.guards.val[g]!
          ((spanOf t.guard_indptr t.guard_args.val g).map (fun a => (bound.val[a.val]!).val))
      ⦄ := by
  obtain ⟨hgrl, hgsp, hgil, hgisp⟩ := hgl
  unfold guards_level guards_level_loop
  have hipl : t.guard_rows.length = t.guard_rows.val.length := rfl
  have hipv : (vdims t.guard_rows).length = t.guard_rows.length := by simp [vdims]
  have hget : ∀ k, k < t.guard_rows.length →
      (t.guard_rows.val[k]!).val = (vdims t.guard_rows)[k]! := by
    intro k hk
    rw [getElem!_pos t.guard_rows.val k hk, getElem!_pos (vdims t.guard_rows) k (by omega)]
    simp [vdims]
  have h01 : (vdims t.guard_rows)[r.val]! ≤ (vdims t.guard_rows)[r.val + 1]! :=
    spans_mono hgsp _ (by omega)
  have h1le : (vdims t.guard_rows)[r.val + 1]! ≤ t.guards.length :=
    spans_le_last hgsp _ (by omega)
  have hgl' : t.guards.length = t.guards.val.length := rfl
  have hcap : t.guards.val.length ≤ Usize.max := t.guards.property
  have hpl : premises.length = premises.val.length := rfl
  have hpcap : premises.val.length ≤ Usize.max := premises.property
  step with alloc.vec.Vec.index_usize_spec as ⟨g0, hg0⟩
  have hg0v : g0.val = (vdims t.guard_rows)[r.val]! := by
    rw [← hget r.val (by omega), getElem!_pos t.guard_rows.val r.val (by omega), hg0]
  rw [← hg0v] at hargs hprem ⊢
  apply WP.spec_bind (Pₘ := fun (lf : Level × Option CertFault) => lf.2 = none →
    ∀ g, g0.val ≤ g → g < (vdims t.guard_rows)[r.val + 1]! →
      GuardWant M lf.1 t.guards.val[g]!
        ((spanOf t.guard_indptr t.guard_args.val g).map (fun a => (bound.val[a.val]!).val)))
  · apply loop.spec_decr_nat
      (fun (st : Level × Option CertFault × Std.Usize × Std.Usize) =>
        (if st.2.1.isNone then 1 else 0) + (t.guards.length - st.2.2.2.val))
      (GuardsUpTo M g0.val (vdims t.guard_rows)[r.val + 1]! bound)
    · rintro ⟨level, fault, next, g⟩ hinv
      unfold guards_level_loop.body
      cases fault with
      | some f =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true,
          ↓reduceIte, WP.spec_ok]
        intro h
        cases h
      | none =>
        obtain ⟨hgg, hg1, hnext, hall⟩ := hinv rfl
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        step with Usize.add_spec as ⟨r1, hr1⟩
        step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
        have hev : e.val = (vdims t.guard_rows)[r.val + 1]! := by
          rw [← hr1, ← hget r1.val (by omega), getElem!_pos t.guard_rows.val r1.val (by omega),
            he]
        by_cases hlt : g.val < e.val
        swap
        · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h))]
          simp only [WP.spec_ok]
          intro _ g' h0 h1
          exact hall g' h0 (by omega)
        rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
        step with guard_nodes_spec t g bound (by omega) hgisp (hargs g.val hgg (by omega)) as
          ⟨want, hwant⟩
        step with alloc.vec.Vec.index_usize_spec as ⟨gd, hgd⟩
        have hgd' : t.guards.val[g.val]! = gd := by
          rw [getElem!_pos t.guards.val g.val (by omega), hgd]
        have hcites : citesG gd = true → next.val < premises.length := by
          intro hc
          rw [hnext, hprem]
          have h1 : citesUpTo t g0.val (g.val - g0.val) <
              citesUpTo t g0.val (g.val - g0.val + 1) := by
            simp only [citesUpTo, show g0.val + (g.val - g0.val) = g.val by omega, hgd', hc]
            simp
          exact lt_of_lt_of_le h1 (citesUpTo_mono t g0.val (by omega))
        step with guard_level_spec cert M rp i hlen hv gd (alloc.vec.Vec.deref want) premises next
          hcites (fun p => hprim p _) as ⟨got, hgot⟩
        rcases got with l | f
        · have hl := hgot l rfl
          simp only [join_eq, cites_eq, bind_ok]
          split
          · rename_i hc
            have hn1 : next.val + 1 ≤ Usize.max := by have := hcites hc; omega
            step with Usize.add_spec as ⟨n1, hn1'⟩
            step with Usize.add_spec as ⟨g2, hg2⟩
            refine ⟨fun _ => ⟨by omega, by omega, ?_, fun g' h0 h1 => ?_⟩, by drop_tac⟩
            · rw [hn1', hg2, show g.val + 1 - g0.val = (g.val - g0.val) + 1 by omega, citesUpTo,
                show g0.val + (g.val - g0.val) = g.val by omega, hgd', if_pos' hc, hnext]
            · by_cases hgg' : g' = g.val
              · rw [hgg', hgd']
                apply guardWant_mono M (rankL_join_right level l)
                simpa [alloc.vec.Vec.deref, hwant, List.map_map, Function.comp_def] using hl
              · exact guardWant_mono M (rankL_join_left level l) _ _ (hall g' h0 (by omega))
          · rename_i hc
            simp only [bind_ok]
            step with Usize.add_spec as ⟨g2, hg2⟩
            refine ⟨fun _ => ⟨by omega, by omega, ?_, fun g' h0 h1 => ?_⟩, by drop_tac⟩
            · rw [hg2, show g.val + 1 - g0.val = (g.val - g0.val) + 1 by omega, citesUpTo,
                show g0.val + (g.val - g0.val) = g.val by omega, hgd', if_neg' hc, Nat.add_zero,
                hnext]
            · by_cases hgg' : g' = g.val
              · rw [hgg', hgd']
                apply guardWant_mono M (rankL_join_right level l)
                simpa [alloc.vec.Vec.deref, hwant, List.map_map, Function.comp_def] using hl
              · exact guardWant_mono M (rankL_join_left level l) _ _ (hall g' h0 (by omega))
        · simp only [WP.spec_ok]
          exact ⟨(fun h => by cases h), by drop_tac⟩
    · exact fun _ => ⟨le_refl _, by rw [hg0v]; exact h01, by simp [citesUpTo],
        fun g' h0 h1 => absurd h1 (by omega)⟩
  · rintro ⟨level, fault⟩ h
    show (match fault with
      | none => ok (core.result.Result.Ok level)
      | some f => ok (core.result.Result.Err f)) ⦃ _ ⦄
    cases fault with
    | none =>
      simp only [WP.spec_ok]
      intro l hl
      cases hl
      exact h rfl
    | some f =>
      simp only [WP.spec_ok]
      intro l hl
      cases hl

end Rime.Algebra
