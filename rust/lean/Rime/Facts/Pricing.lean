import Rime.Facts.Wave

/-!
# The pricing never fails (`rime_facts::work`)

Every pricing function returns for every input in its domain: no index past an end, no integer
overflow, no `Vec` past `usize::MAX` elements, every loop ends. Float arithmetic cannot fail; the
domains bound only the lengths of the chain lists the composition of works multiplies and adds.
-/

open Aeneas Aeneas.Std Result rime_facts

namespace Rime.Facts

/-- Closes `e ⦃ _ => True ⦄` for code built of `ok` steps, branches and tuple bindings, which returns
on every path. -/
macro "returns" : tactic => `(tactic|
  (repeat' (first
     | (guard_target =ₛ True; exact True.intro)
     | (dsimp (config := { failIfUnchanged := false }) only
        simp only [lift, bind_tc_ok, bind_ok, WP.spec_ok])
     | split
     | simp [WP.spec_ok])))

open Lean Meta Elab Tactic in
/-- The program of a goal `m ⦃ p ⦄`, and whether it branches at its head. -/
def specProgram? (goal : Expr) : MetaM (Option Expr) := do
  let goal ← instantiateMVars goal
  return if goal.isAppOfArity ``Aeneas.Std.WP.spec 3 then some (goal.getArg! 1) else none

open Lean Meta in
/-- Whether a program branches at its head: an `if` or a `match`. -/
def branches (e : Expr) : MetaM Bool := do
  return e.isAppOf ``ite || e.isAppOf ``dite || (← isMatcherApp e)

open Lean Meta Elab Tactic in
/-- Splits a goal whose program branches at its head. -/
elab "split_head" : tactic => do
  let some e ← specProgram? (← getMainTarget) | throwError "split_head: not a program's spec"
  unless ← branches e do throwError "split_head: the program does not branch"
  if e.isAppOf ``ite || e.isAppOf ``dite then
    -- Cases on the condition, simplifying the branch away: the condition and its `Decidable`
    -- instance can name one function two ways (`Option::is_some` and `Option.isSome`), which
    -- neither `split` nor `rw` sees through.
    let c ← Term.exprToSyntax (e.getArg! 1)
    evalTactic (← `(tactic|
      by_cases hc : $c <;> simp only [hc, ↓reduceIte, ↓reduceDIte, Bool.false_eq_true]))
  else
    evalTactic (← `(tactic| split))

open Lean Meta Elab Tactic in
/-- Fails unless the goal's program binds a branch's result: `let x ← (if .. | match ..); k x`. -/
elab "guard_bound_branch" : tactic => do
  let some e ← specProgram? (← getMainTarget) | throwError "not a program's spec"
  let bound? := if e.isAppOfArity ``Aeneas.Std.bind 4 then some (e.getArg! 2)
    else if e.isAppOfArity ``Bind.bind 6 then some (e.getArg! 4) else none
  let some m := bound? | throwError "the program does not bind"
  unless ← branches m do throwError "the program does not bind a branch"

/-- Walks code that returns on every path: each call by its spec, each branch, each `ok` binding,
and the library functions modelled as `ok` of a value. -/
macro "walk" : tactic => `(tactic|
  (repeat' (first
     | (guard_target =ₛ True; exact True.intro)
     | step
     | simp only [lift, core.num.nonzero.NonZero.get, F64.Insts.CoreConvertFromU32.from,
         core.f64.F64.INFINITY, core.f64.F64.NEG_INFINITY, core.option.Option.or,
         F64.Insts.CoreDefaultDefault.default]
     | split_head
     | split
     | simp [WP.spec_ok])))

/-- `walk` for long code whose every step returns whatever the steps before it returned: a branch
bound to a name (or names) is walked on its own, and what follows it once, for any value, rather
than once a path. -/
macro "flow" : tactic => `(tactic|
  (repeat' (first
     | (guard_target =ₛ True; exact True.intro)
     | (guard_bound_branch
        refine WP.spec_bind (Pₘ := fun _ => True) ?_ ?_
        · walk
        intro _ _
        beta_reduce)
     | step
     | split_head
     | simp only [lift, bind_ok, uncurry, core.num.nonzero.NonZero.get, F64.Insts.CoreConvertFromU32.from,
         core.f64.F64.INFINITY, core.f64.F64.NEG_INFINITY, core.option.Option.or,
         F64.Insts.CoreDefaultDefault.default, core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN,
         core.num.nonzero.NonZeroU64NonZeroU64Inner.Insts.CoreConvertFromNonZeroU32NonZeroU32Inner.from]
     | simp only [WP.spec_ok])))

/-! ## The settled `max` and `min`, and a chain's own arithmetic -/

@[step]
theorem larger_spec (a b : F64) : F64.Insts.Rime_factsWorkSettled.larger a b ⦃ _ => True ⦄ := by
  unfold F64.Insts.Rime_factsWorkSettled.larger
  returns

@[step]
theorem smaller_spec (a b : F64) : F64.Insts.Rime_factsWorkSettled.smaller a b ⦃ _ => True ⦄ := by
  unfold F64.Insts.Rime_factsWorkSettled.smaller
  returns

@[step]
theorem copied_spec (c : work.Chain) : work.Chain.copied c ⦃ _ => True ⦄ := by
  unfold work.Chain.copied
  step*

@[step]
theorem chain_then_spec (c d : work.Chain) : work.Chain.then c d ⦃ _ => True ⦄ := by
  unfold work.Chain.then work.Chain.copied
  returns

@[step]
theorem chain_times_spec (c : work.Chain) (n : F64) : work.Chain.times c n ⦃ _ => True ⦄ := by
  unfold work.Chain.times
  step*

@[step]
theorem outlasts_spec (c d : work.Chain) : work.Chain.outlasts c d ⦃ _ => True ⦄ := by
  unfold work.Chain.outlasts
  step*

/-! ## Chain lists -/

@[step]
theorem outlasted_loop_spec (kept : Slice work.Chain) (chain : work.Chain) (found : Bool)
    (i : Std.Usize) : work.outlasted_loop kept chain found i ⦃ _ => True ⦄ := by
  unfold work.outlasted_loop
  apply loop.spec_decr_nat (fun (s : Bool × Std.Usize) => kept.length - s.2.val) (fun _ => True)
  · rintro ⟨found, i⟩ -
    unfold work.outlasted_loop.body
    step*
  · trivial

@[step]
theorem truncate_spec {T : Type} (A : Type) (v : alloc.vec.Vec T) (n : Std.Usize) :
    alloc.vec.Vec.truncate A v n ⦃ r => r.length ≤ v.length ⦄ := by
  simp only [alloc.vec.Vec.truncate, WP.spec_ok, alloc.vec.Vec.length, alloc.vec.Vec.from_val,
    List.length_take]
  omega

@[step]
theorem without_outlasted_loop_spec (kept : alloc.vec.Vec work.Chain) (chain : work.Chain)
    (held i : Std.Usize) (h : held.val ≤ i.val) (hi : i.val ≤ kept.length) :
    work.without_outlasted_loop kept chain held i
      ⦃ r => r.1.length = kept.length ∧ r.2.val ≤ kept.length ⦄ := by
  unfold work.without_outlasted_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec work.Chain × Std.Usize × Std.Usize) => kept.length - s.2.2.val)
    (fun s => s.1.length = kept.length ∧ s.2.1.val ≤ s.2.2.val ∧ s.2.2.val ≤ kept.length)
  · rintro ⟨kept', held', i'⟩ ⟨hl, hh, hi'⟩
    simp only at hl hh hi'
    unfold work.without_outlasted_loop.body
    step*
    split
    · step*
    · step*
      obtain ⟨y, back⟩ := x
      simp only at x_post1
      subst x_post1
      step*
  · exact ⟨rfl, h, hi⟩

/-- `without_outlasted(kept, chain)` keeps at most `kept`'s chains. -/
@[step]
theorem without_outlasted_spec (kept : alloc.vec.Vec work.Chain) (chain : work.Chain) :
    work.without_outlasted kept chain ⦃ r => r.length ≤ kept.length ⦄ := by
  unfold work.without_outlasted
  step*

/-- `kept_chains(chains)` keeps at most `chains`'s chains. -/
@[step]
theorem kept_chains_spec (chains : Slice work.Chain) :
    work.kept_chains chains ⦃ r => r.length ≤ chains.length ⦄ := by
  unfold work.kept_chains work.kept_chains_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec work.Chain × Std.Usize) => chains.length - s.2.val)
    (fun s => s.1.length ≤ s.2.val ∧ s.2.val ≤ chains.length)
  · rintro ⟨kept, c⟩ ⟨hk, hc⟩
    simp only at hk hc
    unfold work.kept_chains_loop.body
    step*
    split
    · step*
    · step*
      simp only [alloc.vec.Vec.length, kept1_post, List.length_append, List.length_singleton] at *
      scalar_tac
  · simp; rfl

@[simp]
theorem with_capacity_length {T : Type} (n : Std.Usize) :
    (alloc.vec.Vec.with_capacity T n).length = 0 := rfl

@[simp]
theorem deref_length {T : Type} (v : alloc.vec.Vec T) : v.deref.length = v.length := by
  simp [alloc.vec.Vec.deref, alloc.vec.Vec.length]

/-- Appending a slice of chains, where both fit a `Vec`. -/
@[step]
theorem extend_chains_spec (v : alloc.vec.Vec work.Chain) (s : Slice work.Chain)
    (h : v.length + s.length ≤ Usize.max) :
    alloc.vec.Vec.extend_from_slice work.Chain.Insts.CoreCloneClone v s
      ⦃ r => r.length = v.length + s.length ⦄ := by
  unfold alloc.vec.Vec.extend_from_slice
  simp only [h, ↓reduceDIte]
  step*
  intro x _
  rfl

/-- `parallel_chains(left, right)`: at most both lists' chains, where both fit a `Vec`. -/
@[step]
theorem parallel_chains_spec (left right : Slice work.Chain)
    (h : left.length + right.length ≤ Usize.max) :
    work.parallel_chains left right ⦃ r => r.length ≤ left.length + right.length ⦄ := by
  have hclone : ∀ (l : Slice work.Chain), ∀ x ∈ l.val, work.Chain.Insts.CoreCloneClone.clone x = ok x :=
    fun _ _ _ => rfl
  unfold work.parallel_chains
  step*
  · exact hclone right
  · rw [right_post]; simp [alloc.vec.Vec.length, alloc.vec.Vec.val]
  · exact hclone left
  · rw [left_post]; simp [alloc.vec.Vec.length, alloc.vec.Vec.val]
  · simp only [with_capacity_length]; omega
  · simp only [combined1_post, with_capacity_length]; omega
  · simp only [deref_length, combined2_post, combined1_post, with_capacity_length] at r_post; omega

/-- The inner loop of `followed_chains`: `then`'s chains after `first`'s `i`th, appended. -/
@[step]
theorem followed_chains_inner_spec (first then_ : Slice work.Chain)
    (product : alloc.vec.Vec work.Chain) (i j : Std.Usize)
    (hi : i.val < first.length) (hj : j.val ≤ then_.length)
    (hp : product.length = i.val * then_.length + j.val)
    (h : first.length * then_.length ≤ Usize.max) :
    work.followed_chains_loop0_loop0 first then_ product i j
      ⦃ r => r.length = (i.val + 1) * then_.length ⦄ := by
  have hfull : (i.val + 1) * then_.length ≤ first.length * then_.length :=
    Nat.mul_le_mul_right _ (by omega)
  unfold work.followed_chains_loop0_loop0
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec work.Chain × Std.Usize) => then_.length - s.2.val)
    (fun s => s.1.length = i.val * then_.length + s.2.val ∧ s.2.val ≤ then_.length)
  · rintro ⟨product', j'⟩ ⟨hp', hj'⟩
    simp only at hp' hj'
    unfold work.followed_chains_loop0_loop0.body
    step*
    simp only [alloc.vec.Vec.length, product1_post, List.length_append, List.length_singleton] at *
    scalar_tac
  · exact ⟨hp, hj⟩

/-- The outer loop of `followed_chains`: every pair of `first`'s and `then`'s chains, in order. -/
@[step]
theorem followed_chains_outer_spec (first then_ : Slice work.Chain)
    (product : alloc.vec.Vec work.Chain) (i : Std.Usize)
    (hi : i.val ≤ first.length) (hp : product.length = i.val * then_.length)
    (h : first.length * then_.length ≤ Usize.max) :
    work.followed_chains_loop0 first then_ product i
      ⦃ r => r.length = first.length * then_.length ⦄ := by
  unfold work.followed_chains_loop0
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec work.Chain × Std.Usize) => first.length - s.2.val)
    (fun s => s.1.length = s.2.val * then_.length ∧ s.2.val ≤ first.length)
  · rintro ⟨product', i'⟩ ⟨hp', hi'⟩
    simp only at hp' hi'
    unfold work.followed_chains_loop0.body
    step*
  · exact ⟨hp, hi⟩

/-- `followed_chains(first, then)`: the chains of `first` followed by `then`'s, where every pair of
them fits a `Vec`. -/
@[step]
theorem followed_chains_spec (first then_ : Slice work.Chain)
    (h : first.length * then_.length ≤ Usize.max) :
    work.followed_chains first then_
      ⦃ r => r.length ≤ first.length * then_.length + first.length + then_.length ⦄ := by
  have hclone : ∀ (l : Slice work.Chain), ∀ x ∈ l.val, work.Chain.Insts.CoreCloneClone.clone x = ok x :=
    fun _ _ _ => rfl
  unfold work.followed_chains
  step*
  · exact hclone _
  · rw [then__post]; simp [alloc.vec.Vec.length, alloc.vec.Vec.val]
  · exact hclone _
  · rw [first_post]; simp only [alloc.vec.Vec.length, alloc.vec.Vec.val, Slice.length]; omega
  · simp
  · rw [deref_length, product1_post] at r_post; omega

/-! ## Buffer reads -/

@[step]
theorem read_at_spec (reads : Slice F64) (i : Std.Usize) : work.read_at reads i ⦃ _ => True ⦄ := by
  unfold work.read_at
  step*

@[step]
theorem by_buffer_add_loop_spec (left right : Slice F64) (len : Std.Usize)
    (out : alloc.vec.Vec F64) (i : Std.Usize) (hi : i.val ≤ len.val) (ho : out.length = i.val) :
    work.by_buffer_add_loop left right len out i ⦃ r => r.length = len.val ⦄ := by
  unfold work.by_buffer_add_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec F64 × Std.Usize) => len.val - s.2.val)
    (fun s => s.1.length = s.2.val ∧ s.2.val ≤ len.val)
  · rintro ⟨out', i'⟩ ⟨ho', hi'⟩
    simp only at ho' hi'
    unfold work.by_buffer_add_loop.body
    step*
    simp only [alloc.vec.Vec.length, out1_post, List.length_append, List.length_singleton] at *
    scalar_tac
  · exact ⟨ho, hi⟩

@[step]
theorem by_buffer_add_spec (left right : Slice F64) :
    work.by_buffer_add left right ⦃ r => r.length = max left.length right.length ⦄ := by
  have hclone : ∀ (l : Slice F64), ∀ x ∈ l.val, core.clone.CloneF64.clone x = ok x :=
    fun _ _ _ => rfl
  unfold work.by_buffer_add
  step*
  · have hl : left.length = 0 := Eq.mp b_post ‹b = true›
    rw [right_post] at *; simp_all [alloc.vec.Vec.length, alloc.vec.Vec.val]
  · have hr : right.length = 0 := Eq.mp b1_post ‹b1 = true›
    rw [left_post] at *; simp_all [alloc.vec.Vec.length, alloc.vec.Vec.val]
  · simp

@[step]
theorem read_maximum_loop_spec (works : Slice work.Work) (i : Std.Usize) (best : F64)
    (w : Std.Usize) : work.read_maximum_loop works i best w ⦃ _ => True ⦄ := by
  unfold work.read_maximum_loop
  apply loop.spec_decr_nat (fun (s : F64 × Std.Usize) => works.length - s.2.val) (fun _ => True)
  · rintro ⟨best', w'⟩ -
    unfold work.read_maximum_loop.body
    step*
  · trivial

@[step]
theorem read_maximum_spec (works : Slice work.Work) (i : Std.Usize) (h : 0 < works.length) :
    work.read_maximum works i ⦃ _ => True ⦄ := by
  unfold work.read_maximum
  step*

@[step]
theorem read_maxima_loop0_spec (works : Slice work.Work) (len w : Std.Usize)
    (h : 0 < len.val → 0 < w.val) (hw : w.val ≤ works.length) :
    work.read_maxima_loop0 works len w ⦃ r => 0 < r.val → 0 < works.length ⦄ := by
  unfold work.read_maxima_loop0
  apply loop.spec_decr_nat (fun (s : Std.Usize × Std.Usize) => works.length - s.2.val)
    (fun s => (0 < s.1.val → 0 < s.2.val) ∧ s.2.val ≤ works.length)
  · rintro ⟨len', w'⟩ ⟨h', hw'⟩
    simp only at h' hw'
    unfold work.read_maxima_loop0.body
    step*
    refine ⟨fun _ => by scalar_tac, by scalar_tac, by scalar_tac⟩
  · exact ⟨h, hw⟩

@[step]
theorem read_maxima_loop1_spec (works : Slice work.Work) (len : Std.Usize)
    (out : alloc.vec.Vec F64) (i : Std.Usize) (hl : 0 < len.val → 0 < works.length)
    (hi : i.val ≤ len.val) (ho : out.length = i.val) :
    work.read_maxima_loop1 works len out i ⦃ r => r.length = len.val ⦄ := by
  unfold work.read_maxima_loop1
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec F64 × Std.Usize) => len.val - s.2.val)
    (fun s => s.1.length = s.2.val ∧ s.2.val ≤ len.val)
  · rintro ⟨out', i'⟩ ⟨ho', hi'⟩
    simp only at ho' hi'
    unfold work.read_maxima_loop1.body
    step*
    simp only [alloc.vec.Vec.length, out1_post, List.length_append, List.length_singleton] at *
    scalar_tac
  · exact ⟨ho, hi⟩

@[step]
theorem read_maxima_spec (works : Slice work.Work) : work.read_maxima works ⦃ _ => True ⦄ := by
  unfold work.read_maxima
  step*
  simp

@[step]
theorem repeated_reads_spec (reads : Slice F64) (count : F64) :
    work.repeated_reads reads count ⦃ r => r.length = reads.length ⦄ := by
  unfold work.repeated_reads work.repeated_reads_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec F64 × Std.Usize) => reads.length - s.2.val)
    (fun s => s.1.length = s.2.val ∧ s.2.val ≤ reads.length)
  · rintro ⟨out, i⟩ ⟨ho, hi⟩
    simp only at ho hi
    unfold work.repeated_reads_loop.body
    step*
    simp only [alloc.vec.Vec.length, out1_post, List.length_append, List.length_singleton] at *
    scalar_tac
  · simp

@[step]
theorem repeated_chains_spec (chains : Slice work.Chain) (count : F64) :
    work.repeated_chains chains count ⦃ r => r.length = chains.length ⦄ := by
  unfold work.repeated_chains work.repeated_chains_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec work.Chain × Std.Usize) => chains.length - s.2.val)
    (fun s => s.1.length = s.2.val ∧ s.2.val ≤ chains.length)
  · rintro ⟨out, i⟩ ⟨ho, hi⟩
    simp only at ho hi
    unfold work.repeated_chains_loop.body
    step*
    simp only [alloc.vec.Vec.length, out1_post, List.length_append, List.length_singleton] at *
    scalar_tac
  · simp

/-! ## Works -/

@[step]
theorem clone_chains_spec (v : alloc.vec.Vec work.Chain) :
    alloc.vec.CloneVec.clone work.Chain.Insts.CoreCloneClone v ⦃ r => r.length = v.length ⦄ := by
  unfold alloc.vec.CloneVec.clone
  step*
  · intro x _; rfl
  · rw [← s_post]

@[step]
theorem clone_reads_spec (v : alloc.vec.Vec F64) :
    alloc.vec.CloneVec.clone core.clone.CloneF64 v ⦃ r => r.length = v.length ⦄ := by
  unfold alloc.vec.CloneVec.clone
  step*
  rw [← s_post]

@[step]
theorem work_default_spec : work.Work.Insts.CoreDefaultDefault.default ⦃ _ => True ⦄ := by
  unfold work.Work.Insts.CoreDefaultDefault.default F64.Insts.CoreDefaultDefault.default
    alloc.vec.Vec.Insts.CoreDefaultDefault.default
  returns

@[step]
theorem work_clone_spec (w : work.Work) :
    work.Work.Insts.CoreCloneClone.clone w ⦃ r => r.chains.length = w.chains.length ⦄ := by
  unfold work.Work.Insts.CoreCloneClone.clone
  simp only [core.clone.impls.CloneF64.clone, lift, bind_ok]
  step with clone_reads_spec as ⟨v, hv⟩
  step with clone_chains_spec as ⟨v1, hv1⟩
  simpa using hv1

@[step]
theorem joined_spec (a b : work.Work) (chains : alloc.vec.Vec work.Chain) :
    work.Work.joined a b chains ⦃ r => r.chains = chains ⦄ := by
  unfold work.Work.joined
  step*

/-- `Work::add_parallel`: never fails where both works' chains fit a `Vec`. -/
@[step]
theorem add_parallel_spec (a b : work.Work) (h : a.chains.length + b.chains.length ≤ Usize.max) :
    work.Work.add_parallel a b ⦃ r => r.chains.length ≤ a.chains.length + b.chains.length ⦄ := by
  unfold work.Work.add_parallel
  step*
  · simpa only [deref_length] using h
  · rw [v_post]
    simpa only [deref_length] using ‹v.length ≤ a.chains.deref.length + b.chains.deref.length›

/-- `Work::then`: never fails where every pair of the works' chains fits a `Vec`. -/
@[step]
theorem work_then_spec (a b : work.Work) (h : a.chains.length * b.chains.length ≤ Usize.max) :
    work.Work.then a b ⦃ _ => True ⦄ := by
  unfold work.Work.then
  step*
  simpa only [deref_length] using h

@[step]
theorem work_repeated_spec (w : work.Work) (count : F64) :
    work.Work.repeated w count ⦃ r => r.chains.length = w.chains.length ⦄ := by
  unfold work.Work.repeated
  step*
  simpa only [deref_length] using v1_post

@[step]
theorem issued_spec (w : work.Work) : work.Work.issued w ⦃ _ => True ⦄ := by
  unfold work.Work.issued
  step*

@[step]
theorem scaled_per_program_spec (w : work.Work) (count : F64) :
    work.Work.scaled_per_program w count ⦃ r => r.chains.length = w.chains.length ⦄ := by
  unfold work.Work.scaled_per_program
  step*

/-- The chains of the first `n` works. -/
def chainsUpTo (works : List work.Work) (n : ℕ) : ℕ :=
  ((works.take n).map fun w => w.chains.length).sum

theorem chainsUpTo_succ (l : List work.Work) (n : ℕ) (hn : n < l.length) :
    chainsUpTo l (n + 1) = chainsUpTo l n + l[n].chains.length := by
  simp only [chainsUpTo, List.map_take]
  rw [List.sum_take_succ _ _ (by simpa using hn)]
  simp

theorem chainsUpTo_mono (l : List work.Work) {n m : ℕ} (h : n ≤ m) :
    chainsUpTo l n ≤ chainsUpTo l m := by
  unfold chainsUpTo
  exact ((List.take_sublist_take_left h).map _).sum_le_sum (fun _ _ => Nat.zero_le _)

/-- `most_works`'s loop: every work's chains joined to those kept, where all fit a `Vec`. -/
@[step]
theorem most_works_loop_spec (works : Slice work.Work) (f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 f11 f12 f13 f14 f15 f16 f17 f18 f19 f20 f21 f22 f23 f24 f25 : F64)
    (v : alloc.vec.Vec work.Chain) (most : F64) (next : Std.Usize)
    (hn : next.val ≤ works.length) (hv : v.length ≤ chainsUpTo works.val next.val)
    (h : chainsUpTo works.val works.length ≤ Usize.max) :
    work.most_works_loop works f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 f11 f12 f13 f14 f15 f16 f17 f18 f19 f20 f21 f22 f23 f24 f25 v most next ⦃ _ => True ⦄ := by
  unfold work.most_works_loop
  apply loop.spec_decr_nat
    (fun (s : F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × F64 × alloc.vec.Vec work.Chain × F64 × Std.Usize) => match s with | (_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, next) => works.length - next.val)
    (fun s => match s with
      | (_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, v, _, next) => next.val ≤ works.length ∧ v.length ≤ chainsUpTo works.val next.val)
  · rintro ⟨f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, v', most', next'⟩ ⟨hn', hv'⟩
    unfold work.most_works_loop.body
    step*
    all_goals have hlt : next'.val < works.length := by scalar_tac
    all_goals have hmono := chainsUpTo_mono works.val (show next'.val + 1 ≤ works.length by omega)
    all_goals have key : v'.length + w.chains.length ≤ chainsUpTo works.val (next'.val + 1) := by rw [chainsUpTo_succ works.val next'.val hlt, w_post]; exact Nat.add_le_add_right hv' _
    · simp only [deref_length]; exact le_trans key (le_trans hmono h)
    · refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [next1_post]
      exact le_trans (by simpa only [deref_length] using v1_post) key
  · exact ⟨hn, hv⟩

/-- `most_works(works)` never fails where all the works' chains fit a `Vec`. -/
@[step]
theorem most_works_spec (works : Slice work.Work)
    (h : chainsUpTo works.val works.length ≤ Usize.max) :
    work.most_works works ⦃ _ => True ⦄ := by
  unfold work.most_works
  step*
  have hne : 0 < works.length := by
    have := ‹¬b = true›; rw [b_post] at this; omega
  have h1 := chainsUpTo_succ works.val 0 hne
  have h0 : chainsUpTo works.val 0 = 0 := by simp [chainsUpTo]
  have hone : ((1#usize : Std.Usize) : ℕ) = 1 := by simp
  rw [hone, v_post, first_post, h1, h0]
  simp

/-! ## The target facts, and the rates and seconds read from them -/

@[step]
theorem target_is_tpu_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.is_tpu t ⦃ r => r = catalog.TargetSpec.is_tpu.read t ⦄ := by
  simp [catalog.TargetSpec.is_tpu, WP.spec_ok]

@[step]
theorem target_architecture_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.architecture t ⦃ r => r = catalog.TargetSpec.architecture.read t ⦄ := by
  simp [catalog.TargetSpec.architecture, WP.spec_ok]

@[step]
theorem target_bf16_peak_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.bf16_peak t ⦃ r => r = catalog.TargetSpec.bf16_peak.read t ⦄ := by
  simp [catalog.TargetSpec.bf16_peak, WP.spec_ok]

@[step]
theorem target_fp8_peak_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.fp8_peak t ⦃ r => r = catalog.TargetSpec.fp8_peak.read t ⦄ := by
  simp [catalog.TargetSpec.fp8_peak, WP.spec_ok]

@[step]
theorem target_clocks_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.clocks t ⦃ r => r = catalog.TargetSpec.clocks.read t ⦄ := by
  simp [catalog.TargetSpec.clocks, WP.spec_ok]

@[step]
theorem target_memory_rate_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.memory_rate t ⦃ r => r = catalog.TargetSpec.memory_rate.read t ⦄ := by
  simp [catalog.TargetSpec.memory_rate, WP.spec_ok]

@[step]
theorem target_loaded_clock_hz_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.loaded_clock_hz t ⦃ r => r = catalog.TargetSpec.loaded_clock_hz.read t ⦄ := by
  simp [catalog.TargetSpec.loaded_clock_hz, WP.spec_ok]

@[step]
theorem target_step_seconds_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.step_seconds t ⦃ r => r = catalog.TargetSpec.step_seconds.read t ⦄ := by
  simp [catalog.TargetSpec.step_seconds, WP.spec_ok]

@[step]
theorem target_kernel_step_seconds_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.kernel_step_seconds t ⦃ r => r = catalog.TargetSpec.kernel_step_seconds.read t ⦄ := by
  simp [catalog.TargetSpec.kernel_step_seconds, WP.spec_ok]

@[step]
theorem target_product_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.product_latency t ⦃ r => r = catalog.TargetSpec.product_latency.read t ⦄ := by
  simp [catalog.TargetSpec.product_latency, WP.spec_ok]

@[step]
theorem target_mma_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.mma_latency t ⦃ r => r = catalog.TargetSpec.mma_latency.read t ⦄ := by
  simp [catalog.TargetSpec.mma_latency, WP.spec_ok]

@[step]
theorem target_store_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.store_latency t ⦃ r => r = catalog.TargetSpec.store_latency.read t ⦄ := by
  simp [catalog.TargetSpec.store_latency, WP.spec_ok]

@[step]
theorem target_store_reduce_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.store_reduce_latency t ⦃ r => r = catalog.TargetSpec.store_reduce_latency.read t ⦄ := by
  simp [catalog.TargetSpec.store_reduce_latency, WP.spec_ok]

@[step]
theorem target_fence_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.fence_latency t ⦃ r => r = catalog.TargetSpec.fence_latency.read t ⦄ := by
  simp [catalog.TargetSpec.fence_latency, WP.spec_ok]

@[step]
theorem target_barrier_seconds_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.barrier_seconds t ⦃ r => r = catalog.TargetSpec.barrier_seconds.read t ⦄ := by
  simp [catalog.TargetSpec.barrier_seconds, WP.spec_ok]

@[step]
theorem target_l2_rate_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.l2_rate t ⦃ r => r = catalog.TargetSpec.l2_rate.read t ⦄ := by
  simp [catalog.TargetSpec.l2_rate, WP.spec_ok]

@[step]
theorem target_copy_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.copy_latency t ⦃ r => r = catalog.TargetSpec.copy_latency.read t ⦄ := by
  simp [catalog.TargetSpec.copy_latency, WP.spec_ok]

@[step]
theorem target_fixed_seconds_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.fixed_seconds t ⦃ r => r = catalog.TargetSpec.fixed_seconds.read t ⦄ := by
  simp [catalog.TargetSpec.fixed_seconds, WP.spec_ok]

@[step]
theorem target_launch_seconds_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.launch_seconds t ⦃ r => r = catalog.TargetSpec.launch_seconds.read t ⦄ := by
  simp [catalog.TargetSpec.launch_seconds, WP.spec_ok]

@[step]
theorem target_tensor_rate_spec (t : catalog.TargetSpec) (k : Str) :
    catalog.TargetSpec.tensor_rate t k ⦃ r => r = catalog.TargetSpec.tensor_rate.read t k ⦄ := by
  simp [catalog.TargetSpec.tensor_rate, WP.spec_ok]

@[step]
theorem nonzero_or_spec (a b : Option F64) : work.nonzero_or a b ⦃ _ => True ⦄ := by
  unfold work.nonzero_or
  walk

@[step]
theorem per_second_spec (a b : Option F64) : work.per_second a b ⦃ _ => True ⦄ := by
  unfold work.per_second
  walk

@[step]
theorem residual_spec (a : Option F64) (f : F64) (b : Option F64) : work.residual a f b ⦃ _ => True ⦄ := by
  unfold work.residual
  walk

@[step]
theorem rates_spec (t : catalog.TargetSpec) (device : Bool) : work.rates t device ⦃ _ => True ⦄ := by
  unfold work.rates
  flow

@[step]
theorem core_rates_spec (t : catalog.TargetSpec) : work.core_rates t ⦃ _ => True ⦄ := by
  unfold work.core_rates
  walk

@[step]
theorem unit_sum_spec (u : work.UnitSeconds) : work.UnitSeconds.sum u ⦃ _ => True ⦄ := by
  unfold work.UnitSeconds.sum
  walk

@[step]
theorem max_unit_spec (u : work.UnitSeconds) : work.UnitSeconds.max_unit u ⦃ _ => True ⦄ := by
  unfold work.UnitSeconds.max_unit core.f64.F64.NEG_INFINITY
  walk

@[step]
theorem latency_bound_spec (w : work.Work) (r : work.Rates) (t : catalog.TargetSpec) (held : F64) : work.latency_bound w r t held ⦃ _ => True ⦄ := by
  unfold work.latency_bound
  walk

@[step]
theorem spanned_spec (w : work.Work) (l : Option F64) : work.spanned w l ⦃ _ => True ⦄ := by
  unfold work.spanned
  walk

@[step]
theorem step_latency_spec (t : catalog.TargetSpec) (device : Bool) : work.step_latency t device ⦃ _ => True ⦄ := by
  unfold work.step_latency
  walk

@[step]
theorem latencies_of_spec (t : catalog.TargetSpec) : work.Latencies.of t ⦃ _ => True ⦄ := by
  unfold work.Latencies.of
  walk

@[step]
theorem latencies_waited_spec (l : work.Latencies) (c : work.Chain) : work.Latencies.waited l c ⦃ _ => True ⦄ := by
  unfold work.Latencies.waited
  walk

/-- `price_group`'s loop: one unpriced amount pushed for each item, where they fit a `Vec`. -/
@[step]
theorem price_group_loop_spec (items : Slice (F64 × Option F64)) (out : alloc.vec.Vec F64)
    (sum : F64) (i : Std.Usize) (hi : i.val ≤ items.length)
    (h : out.length + (items.length - i.val) ≤ Usize.max) :
    work.price_group_loop items out sum i
      ⦃ r => r.2.length = out.length + (items.length - i.val) ⦄ := by
  unfold work.price_group_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec F64 × F64 × Std.Usize) => items.length - s.2.2.val)
    (fun s => s.2.2.val ≤ items.length ∧ s.1.length + (items.length - s.2.2.val) = out.length + (items.length - i.val))
  · rintro ⟨out', sum', i'⟩ ⟨hi', ho'⟩
    simp only at hi' ho'
    unfold work.price_group_loop.body
    step*
    obtain ⟨amount, rate⟩ := p
    simp
    split
    · step*
      simp only [alloc.vec.Vec.length, Slice.length] at ho' hi'
      simp only [x_post, List.length_append, List.length_singleton]
      scalar_tac
    · split <;> step* <;>
        (simp_all only [alloc.vec.Vec.length, Slice.length, List.length_append, List.length_singleton]
         scalar_tac)
  · exact ⟨hi, rfl⟩

@[step]
theorem units_spec (w : work.Work) (r : work.Rates) : work.units w r ⦃ _ => True ⦄ := by
  unfold work.units
  walk
  all_goals
    simp only [Array.to_slice, Array.make, Slice.length, alloc.vec.Vec.length, with_capacity_length] at *
    simp_all
    scalar_tac

attribute [step] wave_spec busiest_programs_spec

/-- A target's stated multiprocessors are a count, as `NonZero<u32>` makes every Rust value. -/
def CountsSms (t : catalog.TargetSpec) : Prop := ∀ m, t.multiprocessors = some m → m.val ≠ 0

@[step]
theorem grouped_spec (u : work.UnitSeconds) (t : catalog.TargetSpec) :
    work.grouped u t ⦃ _ => True ⦄ := by
  unfold work.grouped
  walk

@[step]
theorem overlapped_spec (u : work.UnitSeconds) (t : catalog.TargetSpec) (waited : F64) :
    work.overlapped u t waited ⦃ _ => True ⦄ := by
  unfold work.overlapped
  walk

@[step]
theorem chained_loop_spec (w : work.Work) (l : work.Latencies) (longest : F64) (i : Std.Usize) :
    work.chained_loop w l longest i ⦃ _ => True ⦄ := by
  unfold work.chained_loop
  apply loop.spec_decr_nat (fun (s : F64 × Std.Usize) => w.chains.length - s.2.val) (fun _ => True)
  · rintro ⟨longest', i'⟩ -
    unfold work.chained_loop.body
    step*
  · trivial

@[step]
theorem chained_spec (w : work.Work) (t : catalog.TargetSpec) : work.chained w t ⦃ _ => True ⦄ := by
  unfold work.chained
  step*

@[step]
theorem path_spec (w : work.Work) (t : catalog.TargetSpec) : work.path w t ⦃ _ => True ⦄ := by
  unfold work.path
  flow

@[step]
theorem waited_whole_loop_spec (w : work.Work) (copied per_byte longest : F64) (i : Std.Usize) :
    work.waited_whole_loop w copied per_byte longest i ⦃ _ => True ⦄ := by
  unfold work.waited_whole_loop
  apply loop.spec_decr_nat (fun (s : F64 × Std.Usize) => w.chains.length - s.2.val) (fun _ => True)
  · rintro ⟨longest', i'⟩ -
    unfold work.waited_whole_loop.body
    step*
  · trivial

@[step]
theorem waited_whole_spec (w : work.Work) (t : catalog.TargetSpec) :
    work.waited_whole w t ⦃ _ => True ⦄ := by
  unfold work.waited_whole
  flow

/-- `walked(work, target)`: a work's seconds walked on a multiprocessor, for every work and target. -/
@[step]
theorem walked_spec (w : work.Work) (t : catalog.TargetSpec) : work.walked w t ⦃ _ => True ⦄ := by
  unfold work.walked
  flow

/-- `seconds(work, target)`: a work's seconds on the device, for every work and target. -/
@[step]
theorem seconds_spec (w : work.Work) (t : catalog.TargetSpec) : work.seconds w t ⦃ _ => True ⦄ := by
  unfold work.seconds
  flow

/-- `sharing(programs, resident, target)`, for every count and every target whose multiprocessors
are a count. -/
@[step]
theorem sharing_spec (programs resident : Std.I64) (t : catalog.TargetSpec) (h : CountsSms t) :
    work.sharing programs resident t ⦃ _ => True ⦄ := by
  unfold work.sharing
  split
  · flow
  · rename_i m heq
    have hm := h m heq
    flow

@[step]
theorem streamed_spec (bytes : F64) (busiest : Std.I64) (bandwidth : F64) (m : NZ32) :
    work.streamed bytes busiest bandwidth m ⦃ _ => True ⦄ := by
  unfold work.streamed
  flow

@[step]
theorem hidden_spec (s : work.Serial) (tensor issue : F64) :
    work.Serial.hidden s tensor issue ⦃ _ => True ⦄ := by
  unfold work.Serial.hidden
  flow

@[step]
theorem resident_wave_seconds_spec (w : work.ResidentWave) (held : Std.I64) (h : 1 ≤ held.val) :
    work.ResidentWave.seconds w held ⦃ _ => True ⦄ := by
  unfold work.ResidentWave.seconds
  flow

@[step]
theorem streamed_busiest_spec (w : work.Work) (programs resident : Std.I64) (t : catalog.TargetSpec)
    (h : CountsSms t) : work.streamed_busiest w programs resident t ⦃ _ => True ⦄ := by
  unfold work.streamed_busiest
  flow
  all_goals first
    | exact h
    | exact h _ ‹_›

/-- `launch_seconds(work, programs, target, resident, warps, serial)`: a launch's seconds, for every
work, count, warps and serial schedule, and every target whose multiprocessors are a count. -/
theorem launch_seconds_spec (w : work.Work) (programs : Std.I64) (t : catalog.TargetSpec)
    (resident : Std.I64) (warps : F64) (serial : Option work.Serial) (h : CountsSms t) :
    work.launch_seconds w programs t resident warps serial ⦃ _ => True ⦄ := by
  unfold work.launch_seconds
  simp only [lift, bind_ok]
  step
  refine WP.spec_bind (Pₘ := fun p => p.2.val ≠ 0 ∧ CountsSms { t with multiprocessors := p.1 })
    ?_ ?_
  · split
    · simp only [core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN, bind_ok, WP.spec_ok, CountsSms]
      simp
    · rename_i m heq
      simp only [core.num.nonzero.NonZeroU64NonZeroU64Inner.Insts.CoreConvertFromNonZeroU32NonZeroU32Inner.from,
        bind_ok, WP.spec_ok, CountsSms]
      have := h m heq
      exact ⟨by scalar_tac, h⟩
  rintro ⟨o, sms⟩ ⟨hsms, ho⟩
  simp only [CountsSms] at hsms ho
  flow
  all_goals first
    | exact ho
    | scalar_tac

@[step]
theorem fused_pieces_spec (f : work.FusedSchedule) (w : work.Work) :
    work.FusedSchedule.pieces f w ⦃ _ => True ⦄ := by
  unfold work.FusedSchedule.pieces
  flow

@[step]
theorem fused_spanned_spec (f : work.FusedSchedule) (w : work.Work) :
    work.FusedSchedule.spanned f w ⦃ _ => True ⦄ := by
  unfold work.FusedSchedule.spanned
  flow

@[step]
theorem fused_price_loop_spec (pieces : alloc.vec.Vec F64) (price : F64) (i : Std.Usize) :
    work.FusedSchedule.price_loop pieces price i ⦃ _ => True ⦄ := by
  unfold work.FusedSchedule.price_loop
  apply loop.spec_decr_nat (fun (s : F64 × Std.Usize) => pieces.length - s.2.val) (fun _ => True)
  · rintro ⟨price', i'⟩ -
    unfold work.FusedSchedule.price_loop.body
    step*
  · trivial

/-- `FusedSchedule::price(done)`, for every schedule and work. -/
theorem fused_price_spec (f : work.FusedSchedule) (w : work.Work) :
    work.FusedSchedule.price f w ⦃ _ => True ⦄ := by
  unfold work.FusedSchedule.price
  step*

/-- `WalkSchedule::price(done)`, for every schedule and work. -/
theorem walk_price_spec (f : work.WalkSchedule) (w : work.Work) :
    work.WalkSchedule.price f w ⦃ _ => True ⦄ := by
  unfold work.WalkSchedule.price
  step*

@[step]
theorem cheaper_values_loop_spec (a b : Slice F64) (within : Bool) (i : Std.Usize)
    (h : a.length = b.length) : work.cheaper_values_loop a b within i ⦃ _ => True ⦄ := by
  unfold work.cheaper_values_loop
  apply loop.spec_decr_nat (fun (s : Bool × Std.Usize) => a.length - s.2.val) (fun _ => True)
  · rintro ⟨within', i'⟩ -
    unfold work.cheaper_values_loop.body
    step*
  · trivial

/-- `cheaper_values(form, form_unpriced, than, than_unpriced)`, for every input. -/
theorem cheaper_values_spec (a : F64) (au : Slice F64) (b : F64) (bu : Slice F64) :
    work.cheaper_values a au b bu ⦃ _ => True ⦄ := by
  unfold work.cheaper_values
  step*

end Rime.Facts
