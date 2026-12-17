import RimeCanon.Funs
import Rime.Facts.Walk
import Rime.Canon.Slices

/-!
# The heapsort (`rime_canon::cert::heapsort`)

`heapsort` sorts any slice of sort keys whose comparison returns and counts one, never reading past
the slice and making at most `heapCost d` comparisons on `d` keys: each sift-down walks from a node
to a child at least twice as deep, at most `log₂ end` steps of two comparisons.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- A sort key's comparison returns, counting one comparison. -/
def Counts {K : Type} (inst : cert.SortKey K) : Prop :=
  ∀ a b (c : Std.Usize), c.val + 1 ≤ Usize.max → inst.less a b c ⦃ r => r.2.val = c.val + 1 ⦄

/-- The comparisons a sift-down below `fin` makes, at most. -/
def siftCost (fin : ℕ) : ℕ := 2 * Nat.log 2 fin + 2

/-- The comparisons a heapsort of `d` keys makes, at most. -/
def heapCost (d : ℕ) : ℕ := (d / 2 + d) * siftCost d

theorem log_step {r l : ℕ} (h : 2 * r + 1 ≤ l) : Nat.log 2 (r + 1) + 1 ≤ Nat.log 2 (l + 1) := by
  have h1 : Nat.log 2 ((r + 1) * 2) = Nat.log 2 (r + 1) + 1 :=
    Nat.log_mul_base (by norm_num) (by omega)
  have h2 : Nat.log 2 ((r + 1) * 2) ≤ Nat.log 2 (l + 1) := Nat.log_mono_right (by omega)
  omega

/-- `sift_down`'s loop: while sifting, the comparisons so far at most two a level descended; once
done, two more. -/
def Sifting {K : Type} [Inhabited K] (a0 : Slice K) (fin start : Std.Usize) (c0 : Std.Usize) :
    Slice K × Std.Usize × Std.Usize × Bool → Prop
  | (arr, c, root, more) => arr.length = a0.length ∧ start.val ≤ root.val ∧ root.val < fin.val ∧
    c.val + 2 * Nat.log 2 (start.val + 1) ≤
      c0.val + 2 * Nat.log 2 (root.val + 1) + (if more then 0 else 2) ∧ EntriesOf arr a0

set_option linter.unusedTactic false in
/-- `sift_down(arr, start, fin, c)`: at most `siftCost fin` comparisons, the slice's length and
entries kept. -/
@[step]
theorem sift_down_spec {K : Type} [Inhabited K] (inst : cert.SortKey K) (hk : Counts inst)
    (arr : Slice K) (start fin c : Std.Usize) (hs : start.val < fin.val)
    (hf : fin.val ≤ arr.length) (hc : c.val + siftCost fin.val ≤ Usize.max) :
    cert.sift_down inst arr start fin c ⦃ r =>
      r.1.length = arr.length ∧ r.2.val ≤ c.val + siftCost fin.val ∧ EntriesOf r.1 arr ⦄ := by
  unfold cert.sift_down cert.sift_down_loop
  have hlog : ∀ x, x < fin.val → Nat.log 2 (x + 1) ≤ Nat.log 2 fin.val :=
    fun x hx => Nat.log_mono_right (by omega)
  apply loop.spec_decr_nat
    (fun (s : Slice K × Std.Usize × Std.Usize × Bool) =>
      2 * (fin.val - s.2.2.1.val) + (if s.2.2.2 then 1 else 0))
    (Sifting arr fin start c)
  · rintro ⟨a, cc, root, more⟩ ⟨hal, hsr, hrf, hcc, hent⟩
    dsimp only at hal hsr hrf hcc hent ⊢
    unfold cert.sift_down_loop.body
    have hlr := hlog root.val hrf
    rcases more with _ | _
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      refine ⟨by omega, ?_, hent⟩
      simp only [siftCost]
      have := hlog start.val hs
      simp only [Bool.false_eq_true, ↓reduceIte] at hcc
      omega
    simp only [↓reduceIte] at hcc ⊢
    step as ⟨half, hhalf⟩
    split
    · rename_i hlt
      have hlt' : root.val < fin.val / 2 := by scalar_tac
      step as ⟨i1, hi1⟩
      step as ⟨left, hleft⟩
      step as ⟨t, ht⟩
      step as ⟨t1, ht1⟩
      have hc1 : cc.val + 1 ≤ Usize.max := by
        have := hlog start.val hs
        simp only [siftCost] at hc
        omega
      apply WP.spec_bind (hk t t1 cc hc1)
      rintro ⟨b, cc1⟩ hcc1
      dsimp only at hcc1
      simp only [Std.uncurry_apply_pair]
      have hl1 : (if b = true then ok left else ok root : Result Std.Usize) =
          ok (if b = true then left else root) := by split <;> rfl
      rw [hl1, bind_ok]
      have hlg : (if b = true then left else root) = left ∨ (if b = true then left else root) = root :=
        by split <;> simp
      generalize hg : (if b = true then left else root) = lg at hlg ⊢
      have hlgf : lg.val < fin.val := by rcases hlg with rfl | rfl <;> scalar_tac
      step as ⟨right, hright⟩
      apply WP.spec_bind (Pₘ := fun (p : Std.Usize × Std.Usize) => p.1.val ≤ cc1.val + 1 ∧
        (p.2 = lg ∨ p.2 = right) ∧ (p.2 = right → right.val < fin.val))
      · split
        · rename_i hrf'
          step as ⟨t2, ht2⟩
          step as ⟨t3, ht3⟩
          have hc2 : cc1.val + 1 ≤ Usize.max := by
            have := hlog start.val hs
            simp only [siftCost] at hc
            omega
          apply WP.spec_bind (hk t2 t3 cc1 hc2)
          rintro ⟨b1, cc3⟩ hcc3
          dsimp only at hcc3
          simp only [Std.uncurry_apply_pair]
          have hl2 : (if b1 = true then ok right else ok lg : Result Std.Usize) =
              ok (if b1 = true then right else lg) := by split <;> rfl
          rw [hl2, bind_ok, WP.spec_ok]
          refine ⟨by first | omega | (dsimp only; omega), ?_, ?_⟩
          · split <;> simp
          · intro _; scalar_tac
        · simp only [WP.spec_ok]
          exact ⟨by omega, by simp, fun h => by rw [← h]; exact hlgf⟩
      rintro ⟨cc2, lg1⟩ ⟨hcc2, hlg1, hlgr⟩
      dsimp only at hcc2 hlg1 hlgr
      simp only [Std.uncurry_apply_pair]
      have hlg1f : lg1.val < fin.val := by
        rcases hlg1 with rfl | rfl
        · exact hlgf
        · exact hlgr rfl
      split
      · rename_i heq
        simp only [WP.spec_ok]
        refine ⟨⟨hal, hsr, hrf, ?_, hent⟩, by simp⟩
        simp only [Bool.false_eq_true, ↓reduceIte]
        omega
      · rename_i hne
        have hdeep : 2 * root.val + 1 ≤ lg1.val := by
          rcases hlg1 with rfl | rfl
          · rcases hlg with rfl | rfl
            · scalar_tac
            · exact absurd rfl hne
          · scalar_tac
        have hls := log_step hdeep
        step as ⟨a1, ha1, ha2, ha3, ha4⟩
        have hent1 : EntriesOf a1 arr :=
          (entriesOf_swap (by omega) (by omega) ha1 ha2 ha3 ha4).trans hent
        refine ⟨⟨by omega, by omega, hlg1f, ?_, hent1⟩, by simp; omega⟩
        simp only [↓reduceIte]
        omega
    · rename_i hge
      simp only [WP.spec_ok]
      refine ⟨by omega, ?_, hent⟩
      simp only [siftCost]
      have := hlog start.val hs
      omega
  · refine ⟨rfl, le_refl _, hs, ?_, EntriesOf.refl _⟩
    simp

theorem siftCost_mono {a b : ℕ} (h : a ≤ b) : siftCost a ≤ siftCost b := by
  have := Nat.log_mono_right (b := 2) h
  simp only [siftCost]
  omega

/-- The heap-building loop: the sift-downs from `len / 2` down to `s.2.2` done. -/
def Building {K : Type} [Inhabited K] (a0 : Slice K) (c0 : Std.Usize) :
    Slice K × Std.Usize × Std.Usize → Prop
  | (arr, c, start) => arr.length = a0.length ∧ start.val ≤ a0.length / 2 ∧
    c.val ≤ c0.val + (a0.length / 2 - start.val) * siftCost a0.length ∧ EntriesOf arr a0

/-- The sorting loop: the sift-downs below `len` down to `s.2.2` done. -/
def Sorting {K : Type} [Inhabited K] (a0 : Slice K) (c0 : Std.Usize) :
    Slice K × Std.Usize × Std.Usize → Prop
  | (arr, c, fin) => arr.length = a0.length ∧ 1 ≤ fin.val ∧ fin.val ≤ a0.length ∧
    c.val ≤ c0.val + (a0.length - fin.val) * siftCost a0.length ∧ EntriesOf arr a0

/-- `heapsort(arr, c)`: the slice's length and entries kept, at most `heapCost` comparisons. -/
@[step]
theorem heapsort_spec {K : Type} [Inhabited K] (inst : cert.SortKey K) (hk : Counts inst)
    (arr : Slice K) (c : Std.Usize) (hc : c.val + heapCost arr.length ≤ Usize.max) :
    cert.heapsort inst arr c ⦃ r =>
      r.1.length = arr.length ∧ r.2.val ≤ c.val + heapCost arr.length ∧ EntriesOf r.1 arr ⦄ := by
  unfold cert.heapsort
  dsimp only
  split
  · simp only [WP.spec_ok]
    exact ⟨by simp, by simp, EntriesOf.refl _⟩
  rename_i h2
  have hsl : (Slice.len arr).val = arr.length := by simp [Slice.len, Slice.length]
  have hlen : 2 ≤ arr.length := by rw [← hsl]; scalar_tac
  -- the comparisons the sift-downs make, `S` each at most
  have hsplit : ∀ a b : ℕ, a + b ≤ arr.length / 2 + arr.length →
      a * siftCost arr.length + b * siftCost arr.length ≤ heapCost arr.length := by
    intro a b hab
    rw [← Nat.add_mul]
    exact Nat.mul_le_mul_right _ hab
  step as ⟨start, hstart⟩
  have hstart' : start.val = arr.length / 2 := by rw [hstart, hsl]
  unfold cert.heapsort_loop0
  apply WP.spec_bind (loop.spec_decr_nat
    (fun (s : Slice K × Std.Usize × Std.Usize) => s.2.2.val)
    (Building arr c)
    (fun (r : Slice K × Std.Usize) => r.1.length = arr.length ∧
      r.2.val ≤ c.val + (arr.length / 2) * siftCost arr.length ∧ EntriesOf r.1 arr)
    _ _ ?_ ?_)
  · rintro ⟨a1, c1⟩ ⟨ha1, hc1, hent1⟩
    dsimp only at ha1 hc1 hent1 ⊢
    unfold cert.heapsort_loop1
    have hfin : (arr.length / 2) * siftCost arr.length + (arr.length - 1) * siftCost arr.length ≤
        heapCost arr.length := hsplit _ _ (by omega)
    apply WP.spec_mono (loop.spec_decr_nat
      (fun (s : Slice K × Std.Usize × Std.Usize) => s.2.2.val)
      (Sorting arr c1)
      (fun (r : Slice K × Std.Usize) => r.1.length = arr.length ∧
        r.2.val ≤ c1.val + (arr.length - 1) * siftCost arr.length ∧ EntriesOf r.1 arr)
      _ _ ?_ ?_)
    · rintro ⟨a2, c2⟩ ⟨ha2, hc2, hent2⟩
      dsimp only at ha2 hc2 hent2
      refine ⟨ha2, ?_, hent2⟩
      calc c2.val ≤ c1.val + (arr.length - 1) * siftCost arr.length := hc2
        _ ≤ c.val + arr.length / 2 * siftCost arr.length + (arr.length - 1) * siftCost arr.length :=
          Nat.add_le_add_right hc1 _
        _ ≤ c.val + heapCost arr.length := by rw [Nat.add_assoc]; exact Nat.add_le_add_left hfin _
    · rintro ⟨a, cc, fin⟩ ⟨hal, hf1, hfl, hcc, hent⟩
      dsimp only at hal hf1 hfl hcc hent ⊢
      unfold cert.heapsort_loop1.body
      split
      · rename_i hgt
        have hgt' : 1 < fin.val := by scalar_tac
        step as ⟨fin1, hfin1⟩
        have hal' : a.val.length = arr.length := hal
        step as ⟨a1, hs1, hs2, hs3, hs4⟩
        have hentS : EntriesOf a1 arr :=
          (entriesOf_swap (by omega) (by omega) hs1 hs2 hs3 hs4).trans hent
        have hS := siftCost_mono (show fin1.val ≤ arr.length by omega)
        have hstep : (arr.length - fin1.val) * siftCost arr.length =
            (arr.length - fin.val) * siftCost arr.length + siftCost arr.length := by
          rw [show arr.length - fin1.val = (arr.length - fin.val) + 1 by omega, Nat.succ_mul]
        have hbound := hsplit (arr.length / 2) (arr.length - fin1.val) (by omega)
        rw [hstep] at hbound
        have hpre : cc.val + siftCost fin1.val ≤ Usize.max := by
          generalize (arr.length / 2) * siftCost arr.length = A at hbound hc1
          generalize (arr.length - fin.val) * siftCost arr.length = B at hbound hcc
          omega
        apply WP.spec_bind (sift_down_spec inst hk a1 0#usize fin1 cc (by simp; omega)
          (by omega) hpre)
        rintro ⟨a2, cc2⟩ ⟨ha2l, hcc2, hent2⟩
        dsimp only at ha2l hcc2 hent2
        simp only [Std.uncurry_apply_pair, WP.spec_ok]
        refine ⟨⟨by omega, by omega, by omega, ?_, hent2.trans hentS⟩, by omega⟩
        rw [hstep]
        generalize (arr.length - fin.val) * siftCost arr.length = B at hcc ⊢
        omega
      · rename_i hle
        simp only [WP.spec_ok]
        refine ⟨hal, ?_, hent⟩
        have : fin.val = 1 := by scalar_tac
        rw [this] at hcc
        exact hcc
    · exact ⟨ha1, by rw [hsl]; omega, by rw [hsl], by rw [hsl]; simp, hent1⟩
  · rintro ⟨a, cc, st⟩ ⟨hal, hst, hcc, hent⟩
    dsimp only at hal hst hcc hent ⊢
    unfold cert.heapsort_loop0.body
    split
    · rename_i hgt
      have hgt' : 0 < st.val := by scalar_tac
      step as ⟨st1, hst1⟩
      have hstep : (arr.length / 2 - st1.val) * siftCost arr.length =
          (arr.length / 2 - st.val) * siftCost arr.length + siftCost arr.length := by
        rw [show arr.length / 2 - st1.val = (arr.length / 2 - st.val) + 1 by omega, Nat.succ_mul]
      have hbound := hsplit (arr.length / 2 - st1.val) 0 (by omega)
      rw [hstep] at hbound
      have hpre : cc.val + siftCost arr.length ≤ Usize.max := by
        simp only [Nat.zero_mul, Nat.add_zero] at hbound
        generalize (arr.length / 2 - st.val) * siftCost arr.length = X at hbound hcc
        omega
      apply WP.spec_bind (sift_down_spec inst hk a st1 (Slice.len arr) cc
        (by rw [hsl]; omega) (by rw [hsl, hal]) (by rw [hsl]; exact hpre))
      rintro ⟨a1, cc1⟩ ⟨ha1l, hcc1, hent1⟩
      dsimp only at ha1l hcc1 hent1
      rw [hsl] at hcc1
      simp only [Std.uncurry_apply_pair, WP.spec_ok]
      refine ⟨⟨by omega, by omega, ?_, hent1.trans hent⟩, by omega⟩
      rw [hstep]
      generalize (arr.length / 2 - st.val) * siftCost arr.length = X at hcc ⊢
      omega
    · rename_i hle
      simp only [WP.spec_ok]
      refine ⟨hal, ?_, hent⟩
      have : st.val = 0 := by scalar_tac
      rw [this] at hcc
      simpa using hcc
  · exact ⟨rfl, by omega, by rw [hstart']; simp, EntriesOf.refl _⟩

/-! ## The two sort keys -/

@[step]
theorem words4_cmp_spec (a0 a1 a2 a3 b0 b1 b2 b3 : Std.U64) :
    cert.words4_cmp a0 a1 a2 a3 b0 b1 b2 b3 ⦃ _ => True ⦄ := by
  unfold cert.words4_cmp
  split_ifs <;> simp

@[step]
theorem bytes32_to_be_words_spec (a : Std.Array Std.U8 32#usize) :
    cert.bytes32_to_be_words a ⦃ _ => True ⦄ := by
  unfold cert.bytes32_to_be_words
  step*

@[step]
theorem bytes32_cmp_spec (a b : Std.Array Std.U8 32#usize) :
    cert.bytes32_cmp a b ⦃ _ => True ⦄ := by
  unfold cert.bytes32_cmp
  step*

/-- Digests compare by `bytes32_cmp`, one comparison counted. -/
theorem digest_counts : Counts ArrayU832.Insts.Rime_canonCertSortKey := by
  intro a b c hc
  simp only [ArrayU832.Insts.Rime_canonCertSortKey.less]
  step*

/-- Sort keys compare by `edge_key_less`, one comparison counted. -/
theorem edge_key_counts : Counts cert.EdgeSortKey.Insts.Rime_canonCertSortKey := by
  intro a b c hc
  simp only [cert.EdgeSortKey.Insts.Rime_canonCertSortKey.less]
  unfold cert.edge_key_less
  step*

end Rime.Canon
