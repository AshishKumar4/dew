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

end Rime.Algebra
