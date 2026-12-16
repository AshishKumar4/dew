import RimeCanon.Funs
import Rime.Facts.Walk
import Rime.Canon.Valid

/-!
# Tarjan's strongly connected components (`rime_canon::cert::tarjan_multi_root`)

`tarjan_multi_root` visits every node reachable from its roots once, depth first, and numbers their
strongly connected components in the order it closes them: never an index past an end, never a
counter past its type (the graph valid, `ValidCsr`, and its counts fitting, `CountsFit`).
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-! ## Closing a component (`pop_scc`) -/

/-- Whether `v` is among `stack[from..to]`. -/
def Among (stack : Slice Std.Usize) (lo hi v : ℕ) : Prop := ∃ i, lo ≤ i ∧ i < hi ∧ at! stack i = v

instance (stack : Slice Std.Usize) (lo hi v : ℕ) : Decidable (Among stack lo hi v) := by
  unfold Among
  exact decidable_of_iff (∃ i ∈ List.range hi, lo ≤ i ∧ at! stack i = v)
    ⟨fun ⟨i, hi, h1, h2⟩ => ⟨i, h1, List.mem_range.mp hi, h2⟩,
      fun ⟨i, h1, h2, h3⟩ => ⟨i, List.mem_range.mpr h2, h1, h3⟩⟩

/-- What `pop_scc` has popped from `stack[t..top]` into `members[len0..]` as component `id`. -/
structure Popped (root : ℕ) (id : Std.U32) (stack : Slice Std.Usize) (top : ℕ)
    (on0 : Slice Bool) (scc0 : Slice Std.U32) (mem0 : Slice Std.Usize) (len0 : ℕ)
    (t : ℕ) (on : Slice Bool) (scc : Slice Std.U32) (mem : Slice Std.Usize) (len : ℕ) : Prop where
  t_le : t ≤ top
  len_eq : len = len0 + (top - t)
  on_len : on.length = on0.length
  scc_len : scc.length = scc0.length
  mem_len : mem.length = mem0.length
  on_eq : ∀ v, get! on v = if Among stack t top v then false else get! on0 v
  scc_eq : ∀ v, at! scc v = if Among stack t top v then id.val else at! scc0 v
  mem_eq : ∀ j, at! mem j =
    if len0 ≤ j ∧ j < len then at! stack (top - 1 - (j - len0)) else at! mem0 j

theorem among_empty (stack : Slice Std.Usize) (t v : ℕ) : ¬ Among stack t t v := by
  rintro ⟨i, h1, h2, -⟩; omega

theorem among_pred (stack : Slice Std.Usize) {t hi : ℕ} (ht : t < hi) (v : ℕ) :
    Among stack t hi v ↔ at! stack t = v ∨ Among stack (t + 1) hi v := by
  constructor
  · rintro ⟨i, h1, h2, h3⟩
    by_cases hi : i = t
    · subst hi; exact Or.inl h3
    · exact Or.inr ⟨i, by omega, h2, h3⟩
  · rintro (h | ⟨i, h1, h2, h3⟩)
    · exact ⟨t, le_refl _, ht, h⟩
    · exact ⟨i, by omega, h2, h3⟩

/-- `pop_scc`'s loop: popped down to `s.1` (and `root` found there where `done`), `root` nowhere
above. -/
def Popping (root : Std.Usize) (id : Std.U32) (stack : Slice Std.Usize) (top : Std.Usize)
    (on0 : Slice Bool) (scc0 : Slice Std.U32) (mem0 : Slice Std.Usize) (len0 : Std.Usize)
    : Std.Usize × Slice Bool × Slice Std.U32 × Slice Std.Usize × Std.Usize × Bool → Prop
  | (t, on, scc, mem, len, done) =>
    Popped root.val id stack top.val on0 scc0 mem0 len0.val t.val on scc mem len.val ∧
    (done = true → t.val < top.val ∧ at! stack t.val = root.val) ∧
    ¬ Among stack (t.val + if done then 1 else 0) top.val root.val

/-- `pop_scc(root, id, …)`: pops `stack[..top]` down to `root`'s last place (all of it where `root`
is not there, and at least one entry where there is one), marking each popped node off the stack
and in component `id`, and appending the popped nodes, top first, to `members[len0..]`. -/
@[step]
theorem pop_scc_spec (root : Std.Usize) (id : Std.U32) (stack : Slice Std.Usize)
    (top : Std.Usize) (on0 : Slice Bool) (scc0 : Slice Std.U32) (mem0 : Slice Std.Usize)
    (len0 : Std.Usize) (htop : top.val ≤ stack.length)
    (hin : ∀ i < top.val, at! stack i < on0.length ∧ at! stack i < scc0.length)
    (hlen : len0.val + top.val ≤ mem0.length) :
    cert.pop_scc root id stack top on0 scc0 mem0 len0 ⦃ r =>
      Popped root.val id stack top.val on0 scc0 mem0 len0.val r.1.1.val r.2.1 r.2.2.1 r.2.2.2
        r.1.2.val ∧
      (0 < top.val → r.1.1.val < top.val) ∧
      (Among stack 0 top.val root.val →
        at! stack r.1.1.val = root.val ∧ ¬ Among stack (r.1.1.val + 1) top.val root.val) ∧
      (¬ Among stack 0 top.val root.val → r.1.1.val = 0) ⦄ := by
  unfold cert.pop_scc cert.pop_scc_loop
  apply WP.spec_bind (loop.spec_decr_nat
    (fun (s : Std.Usize × Slice Bool × Slice Std.U32 × Slice Std.Usize × Std.Usize × Bool) =>
      2 * s.1.val + (if s.2.2.2.2.2 then 0 else 1))
    (Popping root id stack top on0 scc0 mem0 len0)
    (fun r => Popped root.val id stack top.val on0 scc0 mem0 len0.val r.1.val r.2.1 r.2.2.1
        r.2.2.2.1 r.2.2.2.2.val ∧
      (0 < top.val → r.1.val < top.val) ∧
      (Among stack 0 top.val root.val →
        at! stack r.1.val = root.val ∧ ¬ Among stack (r.1.val + 1) top.val root.val) ∧
      (¬ Among stack 0 top.val root.val → r.1.val = 0)) _ _ ?_ ?_)
  · rintro ⟨t, on, scc, mem, len⟩ ⟨hp, hpos, hroot, hnone⟩
    simp only [Std.uncurry_apply_pair, WP.spec_ok]
    exact ⟨hp, hpos, hroot, hnone⟩
  · rintro ⟨t, on, scc, mem, len, done⟩ ⟨hp, hdone, hnot⟩
    dsimp only at hp hdone hnot ⊢
    unfold cert.pop_scc_loop.body
    rcases done with _ | _
    · simp only [Bool.false_eq_true, ↓reduceIte, add_zero] at hnot ⊢
      split
      · rename_i ht
        have ht' : 0 < t.val := by scalar_tac
        obtain ⟨hle, hlen', hol, hsl, hml, hon, hscc, hmem⟩ := hp
        have hlt : t.val - 1 < top.val := by omega
        have hw := hin (t.val - 1) hlt
        step as ⟨t1, ht1⟩
        step as ⟨w, hw_⟩
        have hw' : at! stack (t.val - 1) = w.val := by
          rw [← at!_eq stack _ (by scalar_tac)]; simp [hw_, ht1]
        have hwo : w.val < on.length := by omega
        have hws : w.val < scc.length := by omega
        have hm : len.val < mem.length := by omega
        step as ⟨on1, hon1⟩
        step as ⟨scc1, hscc1⟩
        step as ⟨mem1, hmem1⟩
        step as ⟨len1, hlen1⟩
        subst hon1 hscc1 hmem1
        have hamong : ∀ v, Among stack t1.val top.val v ↔ w.val = v ∨ Among stack t.val top.val v := by
          intro v
          rw [among_pred stack (show t1.val < top.val by omega), ← hw', show t1.val + 1 = t.val by omega,
            ht1]
        refine ⟨⟨⟨by omega, by omega, by simp [hol], by simp [hsl], by simp [hml], ?_, ?_, ?_⟩,
          ?_, ?_⟩, ?_⟩
        · intro v
          rw [get!_set _ _ _ _ hwo, hon v]
          by_cases hv : v = w.val
          · subst hv; simp [hamong]
          · simp only [hv, ↓reduceIte, hamong, show ¬ w.val = v from fun h => hv h.symm, false_or]
        · intro v
          rw [at!_set _ _ _ _ hws, hscc v]
          by_cases hv : v = w.val
          · subst hv; simp [hamong]
          · simp only [hv, ↓reduceIte, hamong, show ¬ w.val = v from fun h => hv h.symm, false_or]
        · intro j
          rw [at!_set _ _ _ _ hm, hmem j]
          by_cases hj : j = len.val
          · subst hj
            simp only [↓reduceIte]
            rw [ite_eq_left (by omega), ← hw']
            congr 1
            omega
          · simp only [hj, ↓reduceIte]
            congr 1
            apply propext
            omega
        · intro hd
          simp only [decide_eq_true_eq] at hd
          exact ⟨by omega, by rw [ht1, hw', hd]⟩
        · by_cases hwr : w = root
          · simp only [hwr, decide_true, ↓reduceIte]
            rw [show t1.val + 1 = t.val by omega]
            exact hnot
          · simp only [hwr, decide_false, Bool.false_eq_true, ↓reduceIte, add_zero, hamong,
              not_or]
            exact ⟨fun h => hwr (by scalar_tac), hnot⟩
        · split <;> omega
      · rename_i ht
        have ht0 : t.val = 0 := by scalar_tac
        simp only [WP.spec_ok]
        refine ⟨hp, fun h0 => by rw [ht0]; exact h0, fun hr => absurd hr (by simpa [ht0] using hnot),
          fun _ => ht0⟩
    · simp only [↓reduceIte, WP.spec_ok]
      obtain ⟨hlt, hat⟩ := hdone rfl
      exact ⟨hp, fun _ => hlt, fun _ => ⟨hat, hnot⟩, fun hr => absurd ⟨t.val, by omega, hlt, hat⟩ hr⟩
  · exact ⟨⟨le_refl _, by simp, rfl, rfl, rfl, fun v => by simp [among_empty],
      fun v => by simp [among_empty], fun j => by simp⟩, by simp, by simp [among_empty]⟩

/-! ## The depth-first walk -/

/-- Node `v` is numbered: visited. -/
abbrev Visited (index : Slice Std.U32) (v : ℕ) : Prop := at! index v ≠ U32.max

/-- The edges of frame `k` not yet walked. -/
def remaining (g : cert.GraphView) (call_node call_edge : Slice Std.Usize) (k : ℕ) : ℕ :=
  at! g.edge_ends (at! call_node k) - at! call_edge k

/-- The children of the visited nodes. -/
def visitedEdges (g : cert.GraphView) (index : Slice Std.U32) (n : ℕ) : ℕ :=
  sumUpTo (fun v => if Visited index v then degree g v else 0) n

/-- The Tarjan core's state between steps (`n` nodes).

Bounds: every buffer `n` long (`offsets` `n + 1`); `next` the nodes numbered, each below `next`,
`len + top` of them closed or on the stack; the stack distinct numbered nodes; each call frame a
stack node, deeper frames deeper in the stack, the first at its bottom, its cursor within its node's
edges; at most one component a closed node; and the edges walked, beside those the frames have left,
at most the numbered nodes' children.

Tarjan's: numbers rise up the stack; each stack node's low link at most its number and some stack
node's number; `on_stack` marks the stack's nodes; each numbered node off the stack closed in a
component already counted; the children a frame has walked, and every child of a numbered node no
frame holds, numbered; the components' offsets rising from `0` to `len`, over closed nodes. -/
structure Walk (g : cert.GraphView) (index lowlink : Slice Std.U32) (on_stack : Slice Bool)
    (stack call_node call_edge offsets members : Slice Std.Usize) (node_scc : Slice Std.U32)
    (top count len next walked frames : ℕ) : Prop where
  index_length : index.length = g.kinds.length
  lowlink_length : lowlink.length = g.kinds.length
  on_length : on_stack.length = g.kinds.length
  stack_length : stack.length = g.kinds.length
  call_node_length : call_node.length = g.kinds.length
  call_edge_length : call_edge.length = g.kinds.length
  offsets_length : offsets.length = g.kinds.length + 1
  members_length : members.length = g.kinds.length
  node_scc_length : node_scc.length = g.kinds.length
  numbered : next = countUpTo (Visited index) g.kinds.length
  index_lt : ∀ v < g.kinds.length, Visited index v → at! index v < next
  split : len + top = next
  stack_node : ∀ i < top, at! stack i < g.kinds.length ∧ Visited index (at! stack i)
  stack_nodup : ∀ i < top, ∀ j < top, at! stack i = at! stack j → i = j
  frame_pos : ∃ P : ℕ → ℕ, (∀ k < frames, P k < top ∧ at! stack (P k) = at! call_node k) ∧
    (∀ k k', k < k' → k' < frames → P k < P k') ∧ (0 < frames → P 0 = 0)
  empty : frames = 0 → top = 0
  cursor : ∀ k < frames, at! g.edge_starts (at! call_node k) ≤ at! call_edge k ∧
    at! call_edge k ≤ at! g.edge_ends (at! call_node k)
  closed : count ≤ len
  walked_le : walked + sumUpTo (remaining g call_node call_edge) frames ≤
    visitedEdges g index g.kinds.length
  stack_order : ∀ i j, i < j → j < top → at! index (at! stack i) < at! index (at! stack j)
  low_le : ∀ i < top, at! lowlink (at! stack i) ≤ at! index (at! stack i)
  low_on : ∀ i < top, ∃ j < top, at! lowlink (at! stack i) = at! index (at! stack j)
  on : ∀ v < g.kinds.length, (get! on_stack v = true ↔ Among stack 0 top v)
  closed_scc : ∀ v < g.kinds.length, Visited index v → ¬ Among stack 0 top v →
    at! node_scc v < count
  frame_targets : ∀ k < frames, ∀ e, at! g.edge_starts (at! call_node k) ≤ e → e < at! call_edge k →
    Visited index (at! g.edges e)
  done_targets : ∀ v < g.kinds.length, Visited index v → (∀ k < frames, at! call_node k ≠ v) →
    ∀ e, at! g.edge_starts v ≤ e → e < at! g.edge_ends v → Visited index (at! g.edges e)
  offsets_zero : at! offsets 0 = 0
  offsets_lt : ∀ i < count, at! offsets i < at! offsets (i + 1)
  offsets_count : at! offsets count = len
  members_node : ∀ j < len, at! members j < g.kinds.length ∧ Visited index (at! members j)
  scc_visited : ∀ v < g.kinds.length, at! node_scc v ≠ U32.max →
    Visited index v ∧ at! node_scc v < count
  stack_free : ∀ i < top, at! node_scc (at! stack i) = U32.max
  members_lt : ∀ j < len, at! node_scc (at! members j) < count
  members_scc : ∀ i < count, ∀ j, at! offsets i ≤ j → j < at! offsets (i + 1) →
    at! node_scc (at! members j) = i
  members_nodup : ∀ j < len, ∀ j' < len, at! members j = at! members j' → j = j'
  scc_members : ∀ v < g.kinds.length, at! node_scc v ≠ U32.max → ∃ j < len, at! members j = v

/-- The components' offsets rise. -/
theorem offsets_mono {offsets : Slice Std.Usize} {count : ℕ}
    (h : ∀ i < count, at! offsets i < at! offsets (i + 1)) {i k : ℕ} (hik : i ≤ k)
    (hk : k ≤ count) : at! offsets i ≤ at! offsets k := by
  induction hik with
  | refl => exact le_refl _
  | @step m hle ih => exact le_trans (ih (by omega)) (le_of_lt (h m (by omega)))

theorem frames_le_top {stack call_node : Slice Std.Usize} {top frames : ℕ} {P : ℕ → ℕ}
    (hP : ∀ k < frames, P k < top ∧ at! stack (P k) = at! call_node k)
    (hmono : ∀ k k', k < k' → k' < frames → P k < P k') : frames ≤ top := by
  have : ∀ k < frames, k ≤ P k := by
    intro k hk
    induction k with
    | zero => omega
    | succ k ih => have := hmono k (k + 1) (by omega) hk; have := ih (by omega); omega
  rcases Nat.eq_zero_or_pos frames with h | h
  · omega
  · have := this (frames - 1) (by omega)
    have := (hP (frames - 1) (by omega)).1
    omega

theorem visitedEdges_le (g : cert.GraphView) (index : Slice Std.U32) :
    visitedEdges g index g.kinds.length ≤ edgesUpTo g g.kinds.length :=
  sumUpTo_mono _ fun v _ => by split <;> omega

theorem among_set_top {stack : Slice Std.Usize} {top : Std.Usize} {x : Std.Usize} {v : ℕ}
    (h : top.val < stack.length) :
    Among (stack.set top x) 0 (top.val + 1) v ↔ x.val = v ∨ Among stack 0 top.val v := by
  constructor
  · rintro ⟨i, -, hi, hv⟩
    rw [at!_set _ _ _ _ h] at hv
    split at hv
    · exact Or.inl hv
    · exact Or.inr ⟨i, Nat.zero_le _, by omega, hv⟩
  · rintro (hv | ⟨i, -, hi, hv⟩)
    · exact ⟨top.val, Nat.zero_le _, by omega, by rw [at!_set _ _ _ _ h]; simp [hv]⟩
    · exact ⟨i, Nat.zero_le _, by omega, by rw [at!_set _ _ _ _ h]; simp [show i ≠ top.val by omega, hv]⟩

/-- Walking a frame's next edge to a node not yet numbered: number it, push it, and open its frame. -/
theorem walk_push {g : cert.GraphView} (hg : ValidCsr g)
    {index lowlink : Slice Std.U32} {on_stack : Slice Bool}
    {stack call_node call_edge offsets members : Slice Std.Usize} {node_scc : Slice Std.U32}
    {count len walked : ℕ} {top frames : Std.Usize} {next : Std.U32}
    (w : Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc top.val
      count len next.val walked frames.val)
    (hf : 0 < frames.val) (last : Std.Usize) (hlast : last.val = frames.val - 1)
    (edge : Std.Usize) (hedge : edge.val = at! call_edge (frames.val - 1))
    (hlt : edge.val < at! g.edge_ends (at! call_node (frames.val - 1)))
    (v : Std.Usize) (hv : v.val = at! g.edges edge.val) (hnew : ¬ Visited index v.val)
    (edge1 : Std.Usize) (hedge1 : edge1.val = edge.val + 1)
    (start : Std.Usize) (hstart : start.val = at! g.edge_starts v.val) :
    Walk g (index.set v next) (lowlink.set v next) (on_stack.set v true) (stack.set top v)
      (call_node.set frames v) ((call_edge.set last edge1).set frames start) offsets members
      node_scc (top.val + 1) count len (next.val + 1) (walked + 1) (frames.val + 1) := by
  obtain ⟨P, hPpos, hPmono, hP0⟩ := w.frame_pos
  have hn := hg.nodes
  have hframes := frames_le_top hPpos hPmono
  -- the frame's node `u`, its cursor, and the child `v`
  have hu := hPpos (frames.val - 1) (by omega)
  have hun : at! call_node (frames.val - 1) < g.kinds.length := by
    rw [← hu.2]; exact (w.stack_node _ hu.1).1
  have hcur := w.cursor (frames.val - 1) (by omega)
  have hok := hg.node _ hun
  have hvn : v.val < g.kinds.length := by
    rw [hv]; exact hok.2.2.2.2 edge.val (by omega) (by omega)
  have hvok := hg.node _ hvn
  have hnext : next.val < g.kinds.length := by
    rw [w.numbered]; exact countUpTo_lt hvn hnew
  have hnext' : next.val ≠ U32.max := by omega
  have htop : top.val < g.kinds.length := by have := w.split; omega
  -- the updated buffers, read as functions
  have hI : ∀ x, at! (index.set v next) x = if x = v.val then next.val else at! index x :=
    fun x => at!_set _ _ _ _ (by rw [w.index_length]; exact hvn)
  have hL : ∀ x, at! (lowlink.set v next) x = if x = v.val then next.val else at! lowlink x :=
    fun x => at!_set _ _ _ _ (by rw [w.lowlink_length]; exact hvn)
  have hO : ∀ x, get! (on_stack.set v true) x = if x = v.val then true else get! on_stack x :=
    fun x => get!_set _ _ _ _ (by rw [w.on_length]; exact hvn)
  have hS : ∀ i, at! (stack.set top v) i = if i = top.val then v.val else at! stack i :=
    fun i => at!_set _ _ _ _ (by rw [w.stack_length]; exact htop)
  have hCN : ∀ k, at! (call_node.set frames v) k = if k = frames.val then v.val else at! call_node k :=
    fun k => at!_set _ _ _ _ (by rw [w.call_node_length]; omega)
  have hCE : ∀ k, at! ((call_edge.set last edge1).set frames start) k =
      if k = frames.val then start.val else if k = frames.val - 1 then edge.val + 1
      else at! call_edge k := by
    intro k
    rw [at!_set (call_edge.set last edge1) frames start k
        (by rw [set_length', w.call_edge_length]; omega),
      at!_set call_edge last edge1 k (by rw [w.call_edge_length]; omega), hlast, hedge1]
  have hV : ∀ x, Visited (index.set v next) x ↔ x = v.val ∨ Visited index x := by
    intro x
    simp only [Visited, hI]
    by_cases hx : x = v.val
    · simp [hx, hnext']
    · simp [hx]
  have hVv : ∀ x, Visited index x → x ≠ v.val := fun x hx h => hnew (h ▸ hx)
  have hstack_ne : ∀ i < top.val, at! stack i ≠ v.val := fun i hi => hVv _ (w.stack_node i hi).2
  have hframe_ne : ∀ k < frames.val, at! call_node k ≠ v.val := by
    intro k hk
    rw [← (hPpos k hk).2]
    exact hstack_ne _ (hPpos k hk).1
  constructor
  · simp [w.index_length]
  · simp [w.lowlink_length]
  · simp [w.on_length]
  · simp [w.stack_length]
  · simp [w.call_node_length]
  · simp [w.call_edge_length]
  · exact w.offsets_length
  · exact w.members_length
  · exact w.node_scc_length
  · -- numbered
    rw [w.numbered]
    exact (countUpTo_update hvn hnew ((hV _).mpr (Or.inl rfl))
      fun x _ hx => by rw [hV]; simp [hx]).symm
  · -- index_lt
    intro x hx hvis
    rw [hI]
    split
    · omega
    · have := w.index_lt x hx (((hV x).mp hvis).resolve_left (by assumption)); omega
  · have := w.split; omega
  · -- stack_node
    intro i hi
    rw [hS]
    split
    · exact ⟨hvn, (hV _).mpr (Or.inl rfl)⟩
    · have := w.stack_node i (by omega)
      exact ⟨this.1, (hV _).mpr (Or.inr this.2)⟩
  · -- stack_nodup
    intro i hi j hj hij
    rw [hS, hS] at hij
    split at hij <;> split at hij
    · omega
    · exact absurd hij.symm (hstack_ne j (by omega))
    · exact absurd hij (hstack_ne i (by omega))
    · exact w.stack_nodup i (by omega) j (by omega) hij
  · -- frame_pos
    refine ⟨fun k => if k = frames.val then top.val else P k, ?_, ?_, ?_⟩
    · intro k hk
      by_cases hkf : k = frames.val
      · simp [hkf, hS, hCN]
      · have := hPpos k (by omega)
        simp only [hkf, ↓reduceIte, hS, hCN, show P k ≠ top.val by omega]
        exact ⟨by omega, this.2⟩
    · intro k k' hkk hk'
      by_cases hk'f : k' = frames.val
      · simp only [hk'f, ↓reduceIte, show k ≠ frames.val by omega]
        exact (hPpos k (by omega)).1
      · simp only [hk'f, ↓reduceIte, show k ≠ frames.val by omega]
        exact hPmono k k' hkk (by omega)
    · intro _
      simp only [show (0 : ℕ) ≠ frames.val by omega, ↓reduceIte]
      exact hP0 hf
  · intro h; omega
  · -- cursor
    intro k hk
    rw [hCN, hCE]
    split_ifs with hkf hkl
    · rw [hstart]
      exact ⟨le_refl _, hvok.2.2.1⟩
    · subst hkl
      constructor <;> omega
    · exact w.cursor k (by omega)
  · exact w.closed
  · -- walked_le
    have hrem : sumUpTo (remaining g call_node call_edge) frames.val =
        sumUpTo (remaining g (call_node.set frames v) ((call_edge.set last edge1).set frames start))
          frames.val + 1 := by
      apply sumUpTo_update (v := frames.val - 1) (by omega)
      · simp only [remaining, hCN, hCE, show frames.val - 1 ≠ frames.val by omega, ↓reduceIte]
        omega
      · intro k hk hkl
        simp only [remaining, hCN, hCE, show k ≠ frames.val by omega, hkl, ↓reduceIte]
    have hvis : visitedEdges g (index.set v next) g.kinds.length =
        visitedEdges g index g.kinds.length + degree g v.val := by
      apply sumUpTo_update hvn
      · simp only [hV, true_or, ↓reduceIte, hnew, ↓reduceIte, zero_add]
      · intro x _ hx
        simp only [hV, hx, false_or]
    have hnewrem : remaining g (call_node.set frames v) ((call_edge.set last edge1).set frames start)
        frames.val = degree g v.val := by
      simp only [remaining, hCN, hCE, ↓reduceIte, hstart, degree]
    rw [sumUpTo_succ, hnewrem, hvis]
    have := w.walked_le
    omega
  · -- stack_order
    intro i j hij hj
    rw [hS, hS, hI, hI]
    by_cases hjt : j = top.val
    · simp only [hjt, show i ≠ top.val by omega, ↓reduceIte, hstack_ne i (by omega)]
      exact w.index_lt _ (w.stack_node i (by omega)).1 (w.stack_node i (by omega)).2
    · simp only [hjt, show i ≠ top.val by omega, ↓reduceIte, hstack_ne i (by omega),
        hstack_ne j (by omega)]
      exact w.stack_order i j hij (by omega)
  · -- low_le
    intro i hi
    rw [hS, hL, hI]
    by_cases hit : i = top.val
    · simp [hit]
    · simp only [hit, ↓reduceIte, hstack_ne i (by omega)]
      exact w.low_le i (by omega)
  · -- low_on
    intro i hi
    by_cases hit : i = top.val
    · exact ⟨top.val, by omega, by simp [hS, hL, hI, hit]⟩
    · obtain ⟨j, hj, hlj⟩ := w.low_on i (by omega)
      refine ⟨j, by omega, ?_⟩
      simp only [hS, hL, hI, hit, show j ≠ top.val by omega, ↓reduceIte, hstack_ne i (by omega),
        hstack_ne j hj]
      exact hlj
  · -- on
    intro x hx
    rw [hO, among_set_top (by rw [w.stack_length]; exact htop)]
    by_cases hxv : x = v.val
    · simp [hxv]
    · simp only [hxv, ↓reduceIte, show ¬ v.val = x from fun h => hxv h.symm, false_or]
      exact w.on x hx
  · -- closed_scc
    intro x hx hvis hoff
    rw [among_set_top (by rw [w.stack_length]; exact htop), not_or] at hoff
    exact w.closed_scc x hx (((hV x).mp hvis).resolve_left (fun h => hoff.1 h.symm)) hoff.2
  · -- frame_targets
    intro k hk e he1 he2
    rw [hV]
    rw [hCN] at he1
    rw [hCE] at he2
    by_cases hkf : k = frames.val
    · simp only [hkf, ↓reduceIte, hstart] at he1 he2; omega
    · simp only [hkf, ↓reduceIte] at he1 he2
      by_cases hkl : k = frames.val - 1
      · simp only [hkl, ↓reduceIte] at he1 he2
        by_cases hee : e = edge.val
        · exact Or.inl (by rw [hv, hee])
        · exact Or.inr (w.frame_targets (frames.val - 1) (by omega) e he1 (by omega))
      · simp only [hkl, ↓reduceIte] at he2
        exact Or.inr (w.frame_targets k (by omega) e he1 he2)
  · -- done_targets
    intro x hx hvis hnot e he1 he2
    have hxv : x ≠ v.val := by
      have := hnot frames.val (by omega)
      rw [hCN] at this
      simpa [eq_comm] using this
    have hvis' := ((hV x).mp hvis).resolve_left hxv
    refine (hV _).mpr (Or.inr (w.done_targets x hx hvis' (fun k hk => ?_) e he1 he2))
    have := hnot k (by omega)
    rwa [hCN, ite_eq_right (by omega)] at this
  · exact w.offsets_zero
  · exact w.offsets_lt
  · exact w.offsets_count
  · intro j hj
    have := w.members_node j hj
    exact ⟨this.1, (hV _).mpr (Or.inr this.2)⟩
  · intro x hx hne
    have := w.scc_visited x hx hne
    exact ⟨(hV x).mpr (Or.inr this.1), this.2⟩
  · intro i hi
    rw [hS]
    split
    · by_contra h
      exact hnew (w.scc_visited _ hvn h).1
    · exact w.stack_free i (by omega)
  · exact w.members_lt
  · exact w.members_scc
  · exact w.members_nodup
  · exact w.scc_members

/-- Walking a frame's next edge to a numbered node: lowering the frame node's low link to the
child's number where the child is on the stack below it. -/
theorem walk_seen {g : cert.GraphView}
    {index lowlink : Slice Std.U32} {on_stack : Slice Bool}
    {stack call_node call_edge offsets members : Slice Std.Usize} {node_scc : Slice Std.U32}
    {top count len next walked : ℕ} {frames : Std.Usize}
    (w : Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc top
      count len next walked frames.val)
    (hf : 0 < frames.val) (last : Std.Usize) (hlast : last.val = frames.val - 1)
    (edge : Std.Usize) (hedge : edge.val = at! call_edge (frames.val - 1))
    (hlt : edge.val < at! g.edge_ends (at! call_node (frames.val - 1)))
    (v : ℕ) (hv : v = at! g.edges edge.val) (hseen : Visited index v) (hvn : v < g.kinds.length)
    (edge1 : Std.Usize) (hedge1 : edge1.val = edge.val + 1) (low : Slice Std.U32)
    (hlow : low = lowlink ∨ ∃ u : Std.Usize, ∃ iv : Std.U32, u.val = at! call_node (frames.val - 1) ∧
      iv.val = at! index v ∧ get! on_stack v = true ∧ iv.val < at! lowlink u.val ∧
      low = lowlink.set u iv) :
    Walk g index low on_stack stack call_node (call_edge.set last edge1) offsets members node_scc
      top count len next (walked + 1) frames.val := by
  obtain ⟨P, hPpos, hPmono, hP0⟩ := w.frame_pos
  have hu := hPpos (frames.val - 1) (by omega)
  have hun : at! call_node (frames.val - 1) < g.kinds.length := by
    rw [← hu.2]; exact (w.stack_node _ hu.1).1
  have hcur := w.cursor (frames.val - 1) (by omega)
  have hfn : frames.val ≤ g.kinds.length := by
    have h1 := frames_le_top hPpos hPmono
    have h2 := w.split
    have h3 := countUpTo_le (Visited index) g.kinds.length
    rw [← w.numbered] at h3
    omega
  have hCE : ∀ k, at! (call_edge.set last edge1) k =
      if k = frames.val - 1 then edge.val + 1 else at! call_edge k := by
    intro k
    rw [at!_set call_edge last edge1 k (by rw [w.call_edge_length]; omega), hlast, hedge1]
  -- the low links: every stack node's still at most its number and some stack node's number
  have hlow' : (∀ i < top, at! low (at! stack i) ≤ at! index (at! stack i)) ∧
      (∀ i < top, ∃ j < top, at! low (at! stack i) = at! index (at! stack j)) := by
    rcases hlow with rfl | ⟨uN, iv, huN, hiv, hon, hlt', rfl⟩
    · exact ⟨w.low_le, w.low_on⟩
    have hL : ∀ x, at! (lowlink.set uN iv) x = if x = uN.val then iv.val else at! lowlink x :=
      fun x => at!_set _ _ _ _ (by rw [w.lowlink_length, huN]; exact hun)
    obtain ⟨j, -, hj, hjv⟩ := (w.on v hvn).mp hon
    constructor
    · intro i hi
      rw [hL]
      split
      · rename_i h
        have := w.low_le i hi
        rw [h] at this ⊢
        omega
      · exact w.low_le i hi
    · intro i hi
      rw [hL]
      split
      · exact ⟨j, hj, by rw [hiv, hjv]⟩
      · exact w.low_on i hi
  have hlen : low.length = g.kinds.length := by
    rcases hlow with rfl | ⟨uN, iv, -, -, -, -, rfl⟩
    · exact w.lowlink_length
    · simp [w.lowlink_length]
  exact {
    index_length := w.index_length, lowlink_length := hlen, on_length := w.on_length,
    stack_length := w.stack_length, call_node_length := w.call_node_length,
    call_edge_length := by simp [w.call_edge_length], offsets_length := w.offsets_length,
    members_length := w.members_length, node_scc_length := w.node_scc_length,
    numbered := w.numbered, index_lt := w.index_lt, split := w.split,
    stack_node := w.stack_node, stack_nodup := w.stack_nodup,
    frame_pos := ⟨P, hPpos, hPmono, hP0⟩, empty := w.empty,
    cursor := by
      intro k hk
      rw [hCE]
      split
      · rename_i h; subst h; constructor <;> omega
      · exact w.cursor k hk,
    closed := w.closed,
    walked_le := by
      have hrem : sumUpTo (remaining g call_node call_edge) frames.val =
          sumUpTo (remaining g call_node (call_edge.set last edge1)) frames.val + 1 := by
        apply sumUpTo_update (v := frames.val - 1) (by omega)
        · simp only [remaining, hCE, ↓reduceIte]
          omega
        · intro k hk hkl
          simp only [remaining, hCE, hkl, ↓reduceIte]
      have := w.walked_le
      omega,
    stack_order := w.stack_order, low_le := hlow'.1, low_on := hlow'.2, on := w.on,
    closed_scc := w.closed_scc,
    frame_targets := by
      intro k hk e he1 he2
      rw [hCE] at he2
      split at he2
      · rename_i h
        subst h
        by_cases hee : e = edge.val
        · rw [hee, ← hv]; exact hseen
        · exact w.frame_targets _ hk e he1 (by omega)
      · exact w.frame_targets k hk e he1 he2,
    done_targets := w.done_targets, offsets_zero := w.offsets_zero, offsets_lt := w.offsets_lt,
    offsets_count := w.offsets_count, members_node := w.members_node,
    scc_visited := w.scc_visited, stack_free := w.stack_free, members_lt := w.members_lt,
    members_scc := w.members_scc, members_nodup := w.members_nodup,
    scc_members := w.scc_members }

theorem among_prefix {stack : Slice Std.Usize} {t top : ℕ}
    (nodup : ∀ i < top, ∀ j < top, at! stack i = at! stack j → i = j) (ht : t ≤ top) (x : ℕ) :
    Among stack 0 t x ↔ Among stack 0 top x ∧ ¬ Among stack t top x := by
  constructor
  · rintro ⟨i, -, hi, hx⟩
    refine ⟨⟨i, Nat.zero_le _, by omega, hx⟩, ?_⟩
    rintro ⟨j, hj1, hj2, hjx⟩
    have := nodup i (by omega) j hj2 (hx.trans hjx.symm)
    omega
  · rintro ⟨⟨i, -, hi, hx⟩, hnot⟩
    refine ⟨i, Nat.zero_le _, ?_, hx⟩
    by_contra h
    exact hnot ⟨i, by omega, hi, hx⟩

/-- Returning from a frame whose node's low link is its number: its component, the stack down to
it, closes as the next one. -/
theorem walk_close {g : cert.GraphView}
    {index lowlink : Slice Std.U32} {on_stack : Slice Bool}
    {stack call_node call_edge offsets members : Slice Std.Usize} {node_scc : Slice Std.U32}
    {top count len next walked frames : ℕ}
    (w : Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc top
      count len next walked frames)
    (hf : 0 < frames) (hend : at! g.edge_ends (at! call_node (frames - 1)) ≤ at! call_edge (frames - 1))
    (id : Std.U32) (hid : id.val = count)
    (t : ℕ) (on' : Slice Bool) (scc' : Slice Std.U32) (mem' : Slice Std.Usize) (len' : ℕ)
    (hpop : Popped (at! call_node (frames - 1)) id stack top on_stack node_scc members len t on'
      scc' mem' len')
    (hlast : at! stack t = at! call_node (frames - 1)) (htop : t < top)
    (c1 : Std.Usize) (hc1 : c1.val = count + 1) (L : Std.Usize) (hL : L.val = len') :
    Walk g index lowlink on' stack call_node call_edge (offsets.set c1 L) mem' scc' t (count + 1)
      len' next walked (frames - 1) := by
  obtain ⟨P, hPpos, hPmono, hP0⟩ := w.frame_pos
  have hu := hPpos (frames - 1) (by omega)
  have ht : t = P (frames - 1) := w.stack_nodup t htop _ hu.1 (hlast.trans hu.2.symm)
  have hcur := w.cursor (frames - 1) (by omega)
  have hn : len + top ≤ g.kinds.length := by
    have h3 := countUpTo_le (Visited index) g.kinds.length
    rw [← w.numbered] at h3
    have := w.split
    omega
  have hlen' := hpop.len_eq
  have hcl := w.closed
  have hO : ∀ k, at! (offsets.set c1 L) k = if k = count + 1 then len' else at! offsets k := by
    intro k
    rw [at!_set offsets c1 L k (by rw [w.offsets_length]; omega), hc1, hL]
  have hpre := among_prefix w.stack_nodup (show t ≤ top by omega)
  have hcU : count ≤ U32.max := by rw [← hid]; scalar_tac
  -- the popped nodes, `stack[t..top]`, are in no component yet; the members are
  have hpopped : ∀ x, Among stack t top x → at! node_scc x = U32.max := by
    rintro x ⟨k, -, hk2, rfl⟩; exact w.stack_free k hk2
  have hmem_out : ∀ j < len, ¬ Among stack t top (at! members j) := fun j hj h => by
    have := hpopped _ h; have := w.members_lt j hj; omega
  have hnew_in : ∀ j, len ≤ j → j < len' → Among stack t top (at! stack (top - 1 - (j - len))) :=
    fun j h1 h2 => ⟨top - 1 - (j - len), by omega, by omega, rfl⟩
  have hoff_le : ∀ i ≤ count, at! offsets i ≤ len := fun i hi => by
    rw [← w.offsets_count]; exact offsets_mono w.offsets_lt hi (le_refl _)
  exact {
    index_length := w.index_length, lowlink_length := w.lowlink_length,
    on_length := by rw [hpop.on_len, w.on_length],
    stack_length := w.stack_length, call_node_length := w.call_node_length,
    call_edge_length := w.call_edge_length,
    offsets_length := by simp [w.offsets_length],
    members_length := by rw [hpop.mem_len, w.members_length],
    node_scc_length := by rw [hpop.scc_len, w.node_scc_length],
    numbered := w.numbered, index_lt := w.index_lt,
    split := by have := w.split; omega,
    stack_node := fun i hi => w.stack_node i (by omega),
    stack_nodup := fun i hi j hj => w.stack_nodup i (by omega) j (by omega),
    frame_pos := ⟨P, fun k hk => ⟨by have := hPmono k (frames - 1) (by omega) (by omega); omega,
        (hPpos k (by omega)).2⟩,
      fun k k' hkk hk' => hPmono k k' hkk (by omega), fun h => hP0 (by omega)⟩,
    empty := fun h => by rw [ht, show frames - 1 = 0 by omega]; exact hP0 hf,
    cursor := fun k hk => w.cursor k (by omega),
    closed := by have := w.closed; omega,
    walked_le := by
      have h := w.walked_le
      have hs : sumUpTo (remaining g call_node call_edge) frames =
          sumUpTo (remaining g call_node call_edge) (frames - 1) := by
        conv_lhs => rw [show frames = frames - 1 + 1 by omega]
        rw [sumUpTo_succ]
        simp only [remaining]
        omega
      omega,
    stack_order := fun i j hij hj => w.stack_order i j hij (by omega),
    low_le := fun i hi => w.low_le i (by omega),
    low_on := by
      intro i hi
      obtain ⟨j, hj, hij⟩ := w.low_on i (by omega)
      refine ⟨j, ?_, hij⟩
      by_contra hjt
      have h1 := w.stack_order i j (by omega) hj
      have h2 := w.low_le i (by omega)
      omega,
    on := by
      intro x hx
      rw [hpop.on_eq x, hpre x]
      split
      · simp only [Bool.false_eq_true, false_iff, not_and, not_not]
        exact fun _ => by assumption
      · rw [w.on x hx]
        simp only [iff_self_and]
        exact fun _ => by assumption,
    closed_scc := by
      intro x hx hvis hoff
      rw [hpop.scc_eq x]
      split
      · omega
      · rw [hpre x, not_and, not_not] at hoff
        have : ¬ Among stack 0 top x := fun h => by
          have := hoff h
          contradiction
        have := w.closed_scc x hx hvis this
        omega,
    frame_targets := fun k hk => w.frame_targets k (by omega),
    done_targets := by
      intro x hx hvis hnot e he1 he2
      by_cases hxu : at! call_node (frames - 1) = x
      · subst hxu
        exact w.frame_targets (frames - 1) (by omega) e he1 (by omega)
      · refine w.done_targets x hx hvis (fun k hk => ?_) e he1 he2
        by_cases hkf : k = frames - 1
        · rw [hkf]; exact hxu
        · exact hnot k (by omega),
    offsets_zero := by rw [hO]; simp [w.offsets_zero],
    offsets_lt := by
      intro i hi
      rw [hO, hO]
      by_cases hic : i = count
      · simp only [hic, show count ≠ count + 1 by omega, ↓reduceIte, w.offsets_count]
        omega
      · simp only [show i ≠ count + 1 by omega, show i + 1 ≠ count + 1 by omega, ↓reduceIte]
        exact w.offsets_lt i (by omega),
    offsets_count := by rw [hO]; simp,
    members_node := by
      intro j hj
      rw [hpop.mem_eq j]
      split
      · exact w.stack_node _ (by omega)
      · exact w.members_node j (by omega),
    scc_visited := by
      intro x hx hne
      rw [hpop.scc_eq x] at hne ⊢
      split
      · rename_i ham
        obtain ⟨i, -, hi, hxi⟩ := ham
        rw [← hxi]
        exact ⟨(w.stack_node i (by omega)).2, by omega⟩
      · rename_i ham
        rw [ite_eq_right ham] at hne
        have := w.scc_visited x hx hne
        exact ⟨this.1, by omega⟩,
    stack_free := by
      intro i hi
      have hnot : ¬ Among stack t top (at! stack i) := by
        rintro ⟨k, hk1, hk2, hk3⟩
        have := w.stack_nodup k hk2 i (by omega) hk3
        omega
      rw [hpop.scc_eq, if_neg' hnot]
      exact w.stack_free i (by omega),
    members_lt := by
      intro j hj
      rw [hpop.mem_eq j]
      by_cases hjn : len ≤ j ∧ j < len'
      · rw [if_pos' hjn, hpop.scc_eq, if_pos' (hnew_in j hjn.1 hjn.2), hid]
        omega
      · rw [if_neg' hjn, hpop.scc_eq, if_neg' (hmem_out j (by omega))]
        have := w.members_lt j (by omega)
        omega,
    members_scc := by
      intro i hi j hj1 hj2
      rw [hO] at hj1 hj2
      by_cases hic : i = count
      · subst hic
        rw [if_neg' (by omega), w.offsets_count] at hj1
        rw [if_pos' rfl] at hj2
        rw [hpop.mem_eq j, if_pos' ⟨hj1, hj2⟩, hpop.scc_eq, if_pos' (hnew_in j hj1 hj2), hid]
      · rw [if_neg' (by omega)] at hj1
        rw [if_neg' (by omega)] at hj2
        have hjl : j < len := lt_of_lt_of_le hj2 (hoff_le (i + 1) (by omega))
        rw [hpop.mem_eq j, if_neg' (by omega), hpop.scc_eq, if_neg' (hmem_out j hjl)]
        exact w.members_scc i (by omega) j hj1 hj2,
    members_nodup := by
      intro j hj j' hj' heq
      by_cases hjn : len ≤ j ∧ j < len'
      · rw [hpop.mem_eq j, if_pos' hjn] at heq
        by_cases hjn' : len ≤ j' ∧ j' < len'
        · rw [hpop.mem_eq j', if_pos' hjn'] at heq
          have := w.stack_nodup _ (by omega) _ (by omega) heq
          omega
        · rw [hpop.mem_eq j', if_neg' hjn'] at heq
          have h1 := w.stack_free (top - 1 - (j - len)) (by omega)
          have h2 := w.members_lt j' (by omega)
          rw [heq] at h1
          omega
      · rw [hpop.mem_eq j, if_neg' hjn] at heq
        by_cases hjn' : len ≤ j' ∧ j' < len'
        · rw [hpop.mem_eq j', if_pos' hjn'] at heq
          have h1 := w.stack_free (top - 1 - (j' - len)) (by omega)
          have h2 := w.members_lt j (by omega)
          rw [← heq] at h1
          omega
        · rw [hpop.mem_eq j', if_neg' hjn'] at heq
          exact w.members_nodup j (by omega) j' (by omega) heq,
    scc_members := by
      intro x hx hne
      rw [hpop.scc_eq x] at hne
      by_cases ham : Among stack t top x
      · obtain ⟨k, hk1, hk2, hkx⟩ := ham
        refine ⟨len + (top - 1 - k), by omega, ?_⟩
        rw [hpop.mem_eq, if_pos' ⟨by omega, by omega⟩,
          show top - 1 - (len + (top - 1 - k) - len) = k by omega, hkx]
      · rw [if_neg' ham] at hne
        obtain ⟨j, hj, hjx⟩ := w.scc_members x hx hne
        refine ⟨j, by omega, ?_⟩
        rw [hpop.mem_eq, if_neg' (by omega), hjx] }

/-- The bottom frame's node, at the stack's bottom, has its own number as its low link. -/
theorem walk_bottom_low {g : cert.GraphView}
    {index lowlink : Slice Std.U32} {on_stack : Slice Bool}
    {stack call_node call_edge offsets members : Slice Std.Usize} {node_scc : Slice Std.U32}
    {top count len next walked frames : ℕ}
    (w : Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc top
      count len next walked frames) (hf : 0 < frames) :
    at! lowlink (at! call_node 0) = at! index (at! call_node 0) := by
  obtain ⟨P, hPpos, -, hP0⟩ := w.frame_pos
  have h0 := hPpos 0 hf
  rw [hP0 hf] at h0
  rw [← h0.2]
  obtain ⟨j, hj, hlj⟩ := w.low_on 0 h0.1
  have := w.low_le 0 h0.1
  rcases Nat.eq_zero_or_pos j with rfl | hj0
  · exact hlj
  · have := w.stack_order 0 j hj0 hj
    omega

/-- Returning from a frame whose node's low link is below its number: it stays on the stack. -/
theorem walk_keep {g : cert.GraphView}
    {index lowlink : Slice Std.U32} {on_stack : Slice Bool}
    {stack call_node call_edge offsets members : Slice Std.Usize} {node_scc : Slice Std.U32}
    {top count len next walked frames : ℕ}
    (w : Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc top
      count len next walked frames)
    (hf : 0 < frames) (hend : at! g.edge_ends (at! call_node (frames - 1)) ≤ at! call_edge (frames - 1))
    (hne : at! lowlink (at! call_node (frames - 1)) ≠ at! index (at! call_node (frames - 1))) :
    1 < frames ∧ Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc
      top count len next walked (frames - 1) := by
  have h1 : 1 < frames := by
    by_contra h
    have := walk_bottom_low w hf
    rw [show frames - 1 = 0 by omega] at hne
    exact hne this
  obtain ⟨P, hPpos, hPmono, hP0⟩ := w.frame_pos
  have hcur := w.cursor (frames - 1) (by omega)
  refine ⟨h1, { w with
    frame_pos := ⟨P, fun k hk => hPpos k (by omega), fun k k' hkk hk' => hPmono k k' hkk (by omega),
      fun h => hP0 (by omega)⟩,
    empty := fun h => by omega,
    cursor := fun k hk => w.cursor k (by omega),
    walked_le := ?_,
    frame_targets := fun k hk => w.frame_targets k (by omega),
    done_targets := ?_ }⟩
  · have h := w.walked_le
    have hs : sumUpTo (remaining g call_node call_edge) frames =
        sumUpTo (remaining g call_node call_edge) (frames - 1) := by
      conv_lhs => rw [show frames = frames - 1 + 1 by omega]
      rw [sumUpTo_succ]
      simp only [remaining]
      omega
    omega
  · intro x hx hvis hnot e he1 he2
    by_cases hxu : at! call_node (frames - 1) = x
    · subst hxu
      exact w.frame_targets (frames - 1) (by omega) e he1 (by omega)
    · refine w.done_targets x hx hvis (fun k hk => ?_) e he1 he2
      by_cases hkf : k = frames - 1
      · rw [hkf]; exact hxu
      · exact hnot k (by omega)

/-- Lowering the parent frame's node's low link to a returning child's, where that is some stack
node's number. -/
theorem walk_lower {g : cert.GraphView}
    {index lowlink : Slice Std.U32} {on_stack : Slice Bool}
    {stack call_node call_edge offsets members : Slice Std.Usize} {node_scc : Slice Std.U32}
    {top count len next walked frames : ℕ}
    (w : Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc top
      count len next walked frames)
    (hf : 0 < frames) (parent : Std.Usize) (hparent : parent.val = at! call_node (frames - 1))
    (x : Std.U32) (hx : x.val < at! lowlink parent.val) (hon : ∃ j < top, x.val = at! index (at! stack j)) :
    Walk g index (lowlink.set parent x) on_stack stack call_node call_edge offsets members node_scc
      top count len next walked frames := by
  obtain ⟨P, hPpos, hPmono, hP0⟩ := w.frame_pos
  have hp := hPpos (frames - 1) (by omega)
  have hpn : parent.val < g.kinds.length := by
    rw [hparent, ← hp.2]; exact (w.stack_node _ hp.1).1
  have hL : ∀ y, at! (lowlink.set parent x) y = if y = parent.val then x.val else at! lowlink y :=
    fun y => at!_set _ _ _ _ (by rw [w.lowlink_length]; exact hpn)
  exact { w with
    lowlink_length := by simp [w.lowlink_length],
    low_le := by
      intro i hi
      rw [hL]
      split
      · rename_i h
        have := w.low_le i hi
        rw [h] at this ⊢
        omega
      · exact w.low_le i hi,
    low_on := by
      intro i hi
      rw [hL]
      split
      · exact hon
      · exact w.low_on i hi }

/-- Starting the walk from a root not yet numbered: number it, push it, and open its frame. -/
theorem walk_root {g : cert.GraphView} (hg : ValidCsr g)
    {index lowlink : Slice Std.U32} {on_stack : Slice Bool}
    {stack call_node call_edge offsets members : Slice Std.Usize} {node_scc : Slice Std.U32}
    {count len walked : ℕ} {top frames : Std.Usize} {next : Std.U32}
    (w : Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc top.val
      count len next.val walked frames.val)
    (hf : frames.val = 0) (root : Std.Usize) (hrn : root.val < g.kinds.length)
    (hnew : ¬ Visited index root.val) (start : Std.Usize) (hstart : start.val = at! g.edge_starts root.val) :
    Walk g (index.set root next) (lowlink.set root next) (on_stack.set root true)
      (stack.set top root) (call_node.set frames root) (call_edge.set frames start) offsets members
      node_scc (top.val + 1) count len (next.val + 1) walked (frames.val + 1) := by
  have ht : top.val = 0 := w.empty hf
  have hn := hg.nodes
  have hrok := hg.node _ hrn
  have hnext : next.val < g.kinds.length := by
    rw [w.numbered]; exact countUpTo_lt hrn hnew
  have hnext' : next.val ≠ U32.max := by omega
  have hI : ∀ x, at! (index.set root next) x = if x = root.val then next.val else at! index x :=
    fun x => at!_set _ _ _ _ (by rw [w.index_length]; exact hrn)
  have hL : ∀ x, at! (lowlink.set root next) x = if x = root.val then next.val else at! lowlink x :=
    fun x => at!_set _ _ _ _ (by rw [w.lowlink_length]; exact hrn)
  have hO : ∀ x, get! (on_stack.set root true) x = if x = root.val then true else get! on_stack x :=
    fun x => get!_set _ _ _ _ (by rw [w.on_length]; exact hrn)
  have hS : ∀ i, at! (stack.set top root) i = if i = 0 then root.val else at! stack i := by
    intro i; rw [at!_set stack top root i (by rw [w.stack_length]; omega), ht]
  have hCN : ∀ k, at! (call_node.set frames root) k = if k = 0 then root.val else at! call_node k := by
    intro k; rw [at!_set call_node frames root k (by rw [w.call_node_length]; omega), hf]
  have hCE : ∀ k, at! (call_edge.set frames start) k = if k = 0 then start.val else at! call_edge k := by
    intro k; rw [at!_set call_edge frames start k (by rw [w.call_edge_length]; omega), hf]
  have hV : ∀ x, Visited (index.set root next) x ↔ x = root.val ∨ Visited index x := by
    intro x
    simp only [Visited, hI]
    by_cases hx : x = root.val
    · simp [hx, hnext']
    · simp [hx]
  have hamong : ∀ x, Among (stack.set top root) 0 1 x ↔ x = root.val := by
    intro x
    constructor
    · rintro ⟨i, -, hi, hx⟩
      rw [hS, ite_eq_left (by omega)] at hx
      exact hx.symm
    · intro hx
      exact ⟨0, le_refl _, by omega, by rw [hS]; simp [hx]⟩
  rw [ht, hf]
  constructor
  · simp [w.index_length]
  · simp [w.lowlink_length]
  · simp [w.on_length]
  · simp [w.stack_length]
  · simp [w.call_node_length]
  · simp [w.call_edge_length]
  · exact w.offsets_length
  · exact w.members_length
  · exact w.node_scc_length
  · rw [w.numbered]
    exact (countUpTo_update hrn hnew ((hV _).mpr (Or.inl rfl))
      fun x _ hx => by rw [hV]; simp [hx]).symm
  · intro x hx hvis
    rw [hI]
    split
    · omega
    · have := w.index_lt x hx (((hV x).mp hvis).resolve_left (by assumption)); omega
  · have := w.split; omega
  · intro i hi
    rw [hS, ite_eq_left (by omega)]
    exact ⟨hrn, (hV _).mpr (Or.inl rfl)⟩
  · intro i hi j hj _; omega
  · refine ⟨fun _ => 0, fun k hk => ⟨by simp, ?_⟩, fun k k' hkk hk' => by omega, fun _ => rfl⟩
    obtain rfl : k = 0 := by omega
    simp [hS, hCN]
  · intro h; omega
  · intro k hk
    rw [hCN, hCE, ite_eq_left (by omega), ite_eq_left (by omega), hstart]
    exact ⟨le_refl _, hrok.2.2.1⟩
  · exact w.closed
  · have h := w.walked_le
    rw [hf] at h
    have hvis : visitedEdges g (index.set root next) g.kinds.length =
        visitedEdges g index g.kinds.length + degree g root.val := by
      apply sumUpTo_update hrn
      · simp only [hV, true_or, ↓reduceIte, hnew, zero_add]
      · intro x _ hx
        simp only [hV, hx, false_or]
    simp only [sumUpTo_zero, add_zero, zero_add, sumUpTo_one] at h ⊢
    rw [hvis]
    simp only [remaining, hCN, hCE, ↓reduceIte, hstart, degree]
    omega
  · intro i j hij hj; omega
  · intro i hi
    obtain rfl : i = 0 := by omega
    simp [hS, hL, hI]
  · intro i hi
    obtain rfl : i = 0 := by omega
    exact ⟨0, by omega, by simp [hS, hL, hI]⟩
  · intro x hx
    rw [hO, hamong]
    by_cases hxr : x = root.val
    · simp [hxr]
    · simp only [hxr, ↓reduceIte, iff_false]
      rw [w.on x hx, ht]
      exact among_empty stack 0 x
  · intro x hx hvis hoff
    rw [hamong] at hoff
    exact w.closed_scc x hx (((hV x).mp hvis).resolve_left hoff) (by rw [ht]; exact among_empty _ _ _)
  · intro k hk e he1 he2
    rw [hCN, ite_eq_left (by omega)] at he1
    rw [hCE, ite_eq_left (by omega), hstart] at he2
    omega
  · intro x hx hvis hnot e he1 he2
    have hxr : x ≠ root.val := by
      have := hnot 0 (by omega)
      rw [hCN, ite_eq_left rfl] at this
      exact fun h => this h.symm
    exact (hV _).mpr (Or.inr (w.done_targets x hx (((hV x).mp hvis).resolve_left hxr)
      (fun k hk => by omega) e he1 he2))
  · exact w.offsets_zero
  · exact w.offsets_lt
  · exact w.offsets_count
  · intro j hj
    have := w.members_node j hj
    exact ⟨this.1, (hV _).mpr (Or.inr this.2)⟩
  · intro x hx hne
    have := w.scc_visited x hx hne
    exact ⟨(hV x).mpr (Or.inr this.1), this.2⟩
  · intro i hi
    rw [hS]
    split
    · by_contra h
      exact hnew (w.scc_visited _ hrn h).1
    · omega
  · exact w.members_lt
  · exact w.members_scc
  · exact w.members_nodup
  · exact w.scc_members

/-! ## The core's loops -/

/-- The core's loop state: its buffers and counters, as the extraction threads them. -/
abbrev TState := Slice Std.U32 × Slice Std.U32 × Slice Bool × Slice Std.Usize × Slice Std.Usize ×
  Slice Std.Usize × Slice Std.Usize × Slice Std.Usize × Slice Std.U32 × Std.Usize × Std.Usize ×
  Std.Usize × Std.U32 × Std.Usize × Std.Usize

/-- `Walk` over a loop state. -/
def WalkS (g : cert.GraphView) : TState → Prop
  | (index, lowlink, on_stack, stack, call_node, call_edge, offsets, members, node_scc, top, count,
      len, next, walked, frames) =>
    Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc top.val
      count.val len.val next.val walked.val frames.val

/-- What the walk has left: twice the nodes not numbered, the edges not walked, and the frames. -/
def walkLeft (g : cert.GraphView) : TState → ℕ
  | (_, _, _, _, _, _, _, _, _, _, _, _, next, walked, frames) =>
    2 * (g.kinds.length - next.val) + (edgesUpTo g g.kinds.length - walked.val) + frames.val

/-- The walk's numbers (`index`). -/
def indexOf : TState → Slice Std.U32
  | (index, _, _, _, _, _, _, _, _, _, _, _, _, _, _) => index

/-- The frames of the walk the extraction ends when none is left (`frames` the last component). -/
def framesOf : TState → ℕ
  | (_, _, _, _, _, _, _, _, _, _, _, _, _, _, frames) => frames.val

/-- A cast of a `usize` that `u32` holds keeps its value. -/
theorem cast_u32_val (x : Std.Usize) (h : x.val ≤ U32.max) : (UScalar.cast .U32 x).val = x.val := by
  have := UScalar.cast_inBounds_spec .U32 x (by rw [UScalar.max_UScalarTy_U32_eq]; exact h)
  simpa [lift, WP.spec_ok] using this

/-- The walk loop's invariant: a valid walk, every node numbered at its start still numbered. -/
def WalkFrom (g : cert.GraphView) (index0 : Slice Std.U32) (s : TState) : Prop :=
  WalkS g s ∧ ∀ v < g.kinds.length, Visited index0 v → Visited (indexOf s) v

set_option maxHeartbeats 4000000 in
/-- The depth-first walk from one root: from a valid state, it ends (with no frame left, so an
empty stack) in one, every node numbered before still numbered. -/
@[step]
theorem walk_loop_spec (g : cert.GraphView) (hg : ValidCsr g) (hc : CountsFit g)
    (index0 lowlink0 : Slice Std.U32) (on_stack0 : Slice Bool)
    (stack0 call_node0 call_edge0 offsets0 members0 : Slice Std.Usize) (node_scc0 : Slice Std.U32)
    (top0 count0 len0 : Std.Usize) (next0 : Std.U32) (walked0 frames0 : Std.Usize)
    (hs : Walk g index0 lowlink0 on_stack0 stack0 call_node0 call_edge0 offsets0 members0 node_scc0
      top0.val count0.val len0.val next0.val walked0.val frames0.val) :
    cert.tarjan_multi_root_core_loop0_loop0 g.edge_starts g.edge_ends g.edges index0 lowlink0
      on_stack0 stack0 call_node0 call_edge0 offsets0 members0 node_scc0 top0 count0 len0 next0
      walked0 frames0
      ⦃ r => WalkS g r ∧ framesOf r = 0 ∧
        ∀ v < g.kinds.length, Visited index0 v → Visited (indexOf r) v ⦄ := by
  unfold cert.tarjan_multi_root_core_loop0_loop0
  apply loop.spec_decr_nat (walkLeft g) (WalkFrom g index0)
    (fun r => WalkS g r ∧ framesOf r = 0 ∧
      ∀ v < g.kinds.length, Visited index0 v → Visited (indexOf r) v)
  · rintro ⟨index, lowlink, on_stack, stack, call_node, call_edge, offsets, members, node_scc, top,
      count, len, next, walked, frames⟩ ⟨w, hmono⟩
    dsimp only [WalkS, indexOf] at w hmono ⊢
    have hn := hg.nodes
    obtain ⟨hdeg, -, hn4, hedges, -⟩ := hc
    have hEn : edgesUpTo g g.kinds.length ≤ Usize.max := by
      have : 1 ≤ 8 * System.Platform.numBits := by
        rcases System.Platform.numBits_eq with h | h <;> simp [h]
      have := Nat.le_mul_of_pos_right (edgesUpTo g g.kinds.length) this
      omega
    have hnext := countUpTo_le (Visited index) g.kinds.length
    rw [← w.numbered] at hnext
    have hsplit := w.split
    obtain ⟨P, hPpos, hPmono, hP0⟩ := w.frame_pos
    have hft := frames_le_top hPpos hPmono
    have hwl := w.walked_le
    have hve := visitedEdges_le g index
    have hIl := w.index_length
    have hLl := w.lowlink_length
    have hOl := w.on_length
    have hSl := w.stack_length
    have hCNl := w.call_node_length
    have hCEl := w.call_edge_length
    have hOffl := w.offsets_length
    have hMl := w.members_length
    have hSccl := w.node_scc_length
    have hcl := w.closed
    unfold cert.tarjan_multi_root_core_loop0_loop0.body
    split
    · rename_i hf
      have hf' : 0 < frames.val := by scalar_tac
      have hu := hPpos (frames.val - 1) (by omega)
      have hun : at! call_node (frames.val - 1) < g.kinds.length := by
        rw [← hu.2]; exact (w.stack_node _ hu.1).1
      have hcur := w.cursor (frames.val - 1) (by omega)
      have hok := hg.node _ hun
      have hEl : at! g.edge_ends (at! call_node (frames.val - 1)) ≤ g.edges.length := hok.2.2.2.1
      step as ⟨last, hlast⟩
      step as ⟨u, hu_⟩
      have hu' : u.val = at! call_node (frames.val - 1) := by
        rw [hu_, at!_eq _ _ (by omega), hlast]
      step as ⟨edge, hedge_⟩
      have hedge : edge.val = at! call_edge (frames.val - 1) := by
        rw [hedge_, at!_eq _ _ (by omega), hlast]
      have hue : u.val < g.edge_ends.length := by rw [hg.edge_ends, hu']; exact hun
      step as ⟨eu, heu_⟩
      have heu : eu.val = at! g.edge_ends (at! call_node (frames.val - 1)) := by
        rw [heu_, at!_eq _ _ (by rw [hg.edge_ends]; omega), hu']
      have hlastv : last.val = frames.val - 1 := by scalar_tac
      split
      · -- walk the frame's next edge
        rename_i hlt
        have hlt' : edge.val < at! g.edge_ends (at! call_node (frames.val - 1)) := by scalar_tac
        have hvn : at! g.edges edge.val < g.kinds.length := hok.2.2.2.2 _ (by omega) hlt'
        have hrem : 1 ≤ sumUpTo (remaining g call_node call_edge) frames.val := by
          have := sumUpTo_ge (remaining g call_node call_edge)
            (show frames.val - 1 < frames.val by omega)
          simp only [remaining] at this
          omega
        have hwalk : walked.val + 1 ≤ edgesUpTo g g.kinds.length := by omega
        step as ⟨i1, hi1⟩
        step as ⟨v, hv0⟩
        have hv : v.val = at! g.edges edge.val := by
          rw [hv0, cast_u32_usize, hi1, at!_eq _ _ (by omega)]
        step as ⟨edge1, hedge1⟩
        step as ⟨cur, back, hcur_, hback⟩
        subst hback
        step as ⟨walked1, hwalked1⟩
        step as ⟨iv, hiv_⟩
        have hiv : iv.val = at! index v.val := by
          rw [hiv_, at!_eq _ _ (by omega)]
        split
        · -- a node not yet numbered: push it
          rename_i hmax
          have hnew : ¬ Visited index v.val := by
            simp only [Visited, ne_eq, not_not, ← hiv]
            rw [hmax]; exact u32_max_val
          have hnext' : next.val < g.kinds.length := by
            rw [w.numbered]; exact countUpTo_lt (by omega) hnew
          step as ⟨index1, hindex1⟩
          step as ⟨low1, hlow1⟩
          step as ⟨next1, hnext1⟩
          step as ⟨stack1, hstack1⟩
          step as ⟨top1, htop1⟩
          step as ⟨on1, hon1⟩
          step as ⟨cn1, hcn1⟩
          have hvs : v.val < g.edge_starts.length := by rw [hg.edge_starts]; omega
          step as ⟨start, hstart_⟩
          have hstart : start.val = at! g.edge_starts v.val := by
            rw [hstart_, at!_eq _ _ (by rw [hg.edge_starts]; omega)]
          step as ⟨ce1, hce1⟩
          step as ⟨frames1, hframes1⟩
          have w1 := walk_push hg w hf' last hlast edge hedge hlt' v hv hnew edge1 hedge1 start hstart
          rw [← hindex1, ← hlow1, ← hon1, ← hstack1, ← hcn1, ← hce1, ← htop1, ← hnext1,
            ← hframes1, ← hwalked1] at w1
          refine ⟨⟨w1, ?_⟩, ?_⟩
          · intro x hx h0
            have := hmono x hx h0
            simp only [Visited, indexOf] at this ⊢
            rw [hindex1, at!_set index v next x (by omega)]
            split
            · rename_i hxv
              subst hxv
              exact absurd this hnew
            · exact this
          · simp only [walkLeft]
            omega
        · -- a numbered node: lower the frame node's low link where the node is on the stack below
          rename_i hseen
          have hseen' : Visited index v.val := by
            simp only [Visited, ← hiv]
            intro h
            apply hseen
            exact scalar_eq_of_val (by rw [h, u32_max_val])
          step as ⟨b, hb_⟩
          have hb : b = get! on_stack v.val := by
            rw [hb_, get!_eq _ _ (by omega)]
          split
          · step as ⟨lu, hlu_⟩
            have hlu : lu.val = at! lowlink u.val := by
              rw [hlu_, at!_eq _ _ (by omega)]
            split
            · rename_i hless
              step as ⟨low, hlow⟩
              have w1 := walk_seen w hf' last hlast edge hedge hlt' v.val hv hseen' (by omega) edge1
                hedge1 low (Or.inr ⟨u, iv, hu', hiv, by rwa [← hb],
                  by scalar_tac, hlow⟩)
              rw [← hwalked1] at w1
              exact ⟨⟨w1, hmono⟩, by simp only [walkLeft]; omega⟩
            · simp only [WP.spec_ok]
              have w1 := walk_seen w hf' last hlast edge hedge hlt' v.val hv hseen' (by omega) edge1
                hedge1 lowlink (Or.inl rfl)
              rw [← hwalked1] at w1
              exact ⟨⟨w1, hmono⟩, by simp only [walkLeft]; omega⟩
          · simp only [WP.spec_ok]
            have w1 := walk_seen w hf' last hlast edge hedge hlt' v.val hv hseen' (by omega) edge1
              hedge1 lowlink (Or.inl rfl)
            rw [← hwalked1] at w1
            exact ⟨⟨w1, hmono⟩, by simp only [walkLeft]; omega⟩
      · -- return from the frame
        rename_i hge
        have hend : at! g.edge_ends (at! call_node (frames.val - 1)) ≤ at! call_edge (frames.val - 1) := by
          scalar_tac
        step as ⟨lu, hlu_⟩
        have hlu : lu.val = at! lowlink (at! call_node (frames.val - 1)) := by
          rw [hlu_, at!_eq _ _ (by omega), hu']
        step as ⟨iu, hiu_⟩
        have hiu : iu.val = at! index (at! call_node (frames.val - 1)) := by
          rw [hiu_, at!_eq _ _ (by omega), hu']
        -- the parent frame's node sits below, with a lower number
        have hparent : 1 < frames.val → at! lowlink (at! call_node (frames.val - 2)) <
            at! index (at! call_node (frames.val - 1)) := by
          intro h1
          have hp := hPpos (frames.val - 2) (by omega)
          have hlt := hPmono (frames.val - 2) (frames.val - 1) (by omega) (by omega)
          have h1' := w.stack_order _ _ hlt hu.1
          have h2' := w.low_le _ hp.1
          rw [hp.2, hu.2] at h1'
          rw [hp.2] at h2'
          omega
        have hpn : 1 < frames.val → at! call_node (frames.val - 2) < g.kinds.length := by
          intro h1
          have hp := hPpos (frames.val - 2) (by omega)
          rw [← hp.2]
          exact (w.stack_node _ hp.1).1
        split
        · -- the frame node's low link is its number: its component closes
          rename_i heq
          have heq' : at! lowlink (at! call_node (frames.val - 1)) =
              at! index (at! call_node (frames.val - 1)) := by
            rw [← hlu, ← hiu, heq]
          have hcount : count.val ≤ U32.max := by omega
          simp only [lift, bind_ok, Std.bind_assoc]
          have hid : (UScalar.cast .U32 count).val = count.val := cast_u32_val count hcount
          have hin : ∀ i < top.val, at! stack i < on_stack.length ∧ at! stack i < node_scc.length := by
            intro i hi
            have := (w.stack_node i hi).1
            omega
          have hamong : Among stack 0 top.val u.val := ⟨_, Nat.zero_le _, hu.1, by rw [hu.2, hu']⟩
          apply WP.spec_bind (pop_scc_spec u (UScalar.cast .U32 count) stack top on_stack node_scc
            members len (by omega) hin (by omega))
          rintro ⟨⟨t2, l2⟩, on2, scc2, mem2⟩ ⟨hpop, hpos, hroot, -⟩
          dsimp only at hpop hpos hroot ⊢
          obtain ⟨hlastu, -⟩ := hroot hamong
          have ht2 : t2.val < top.val := hpos (by have := hu.1; omega)
          have hl2 := hpop.len_eq
          step as ⟨c1, hc1⟩
          have hoffpre : c1.val < offsets.length := by omega
          step with Slice.update_spec offsets c1 l2 hoffpre as ⟨offs, hoffs⟩
          have w' := walk_close w hf' hend (UScalar.cast .U32 count) hid t2.val on2 scc2 mem2 l2.val
            (by rw [← hu']; exact hpop) (by rw [hlastu, hu']) ht2 c1 hc1 l2 rfl
          rw [← hoffs, ← hc1, ← hlastv] at w'
          split
          · rename_i hlast0
            step as ⟨pk, hpk⟩
            step as ⟨parent, hparent_⟩
            have hpv : parent.val = at! call_node (frames.val - 2) := by
              rw [hparent_, at!_eq _ _ (by omega), hpk, hlastv]
              congr 1
            step as ⟨lp, hlp_⟩
            have hlp : lp.val = at! lowlink parent.val := by
              rw [hlp_, at!_eq _ _ (by rw [hpv]; have := hpn (by omega); omega)]
            split
            · rename_i hless
              exfalso
              have := hparent (by omega)
              rw [← hpv, ← hlp] at this
              have h1 : lu.val = at! index (at! call_node (frames.val - 1)) := by rw [hlu, heq']
              scalar_tac
            · simp only [WP.spec_ok]
              exact ⟨⟨w', hmono⟩, by simp only [walkLeft]; omega⟩
          · simp only [WP.spec_ok]
            exact ⟨⟨w', hmono⟩, by simp only [walkLeft]; omega⟩
        · -- below its number: it stays on the stack
          rename_i hne
          have hne' : at! lowlink (at! call_node (frames.val - 1)) ≠
              at! index (at! call_node (frames.val - 1)) := by
            rw [← hlu, ← hiu]
            intro h
            apply hne
            exact scalar_eq_of_val h
          obtain ⟨h1, w'⟩ := walk_keep w hf' hend hne'
          rw [← hlastv] at w'
          simp only [bind_ok]
          split
          · rename_i hlast0
            step as ⟨pk, hpk⟩
            step as ⟨parent, hparent_⟩
            have hpv : parent.val = at! call_node (last.val - 1) := by
              rw [hparent_, at!_eq _ _ (by omega), hpk]
            step as ⟨lp, hlp_⟩
            have hlp : lp.val = at! lowlink parent.val := by
              rw [hlp_, at!_eq _ _ (by
                rw [hpv, hlastv]; have := hpn (by omega); rw [show frames.val - 1 - 1 =
                  frames.val - 2 by omega]; omega)]
            split
            · rename_i hless
              step as ⟨low, hlow⟩
              have hon : ∃ j < top.val, lu.val = at! index (at! stack j) := by
                obtain ⟨j, hj, hlj⟩ := w.low_on _ hu.1
                exact ⟨j, hj, by rw [hlu, ← hu.2, hlj]⟩
              have w'' := walk_lower w' (by omega) parent hpv lu (by scalar_tac) hon
              rw [← hlow] at w''
              exact ⟨⟨w'', hmono⟩, by simp only [walkLeft]; omega⟩
            · simp only [WP.spec_ok]
              exact ⟨⟨w', hmono⟩, by simp only [walkLeft]; omega⟩
          · rename_i hlast0
            exfalso
            scalar_tac
    · rename_i hf
      simp only [WP.spec_ok, framesOf]
      exact ⟨w, by scalar_tac, hmono⟩
  · exact ⟨hs, fun v _ h => h⟩

/-- The roots' loop state: the walk's and the next root's place. -/
abbrev RState := Slice Std.U32 × Slice Std.U32 × Slice Bool × Slice Std.Usize × Slice Std.Usize ×
  Slice Std.Usize × Slice Std.Usize × Slice Std.Usize × Slice Std.U32 × Std.Usize × Std.Usize ×
  Std.Usize × Std.U32 × Std.Usize × Std.Usize × Std.Usize

/-- Between roots: a walk with no frame, every root before `ri` numbered. -/
def RootsS (g : cert.GraphView) (roots : Slice Std.Usize) : RState → Prop
  | (index, lowlink, on_stack, stack, call_node, call_edge, offsets, members, node_scc, top, count,
      len, next, walked, frames, ri) =>
    Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc top.val
      count.val len.val next.val walked.val frames.val ∧ frames.val = 0 ∧ ri.val ≤ roots.length ∧
    ∀ i < ri.val, Visited index (at! roots i)

/-- The roots' loop result: the buffers and counters, the stack and frames empty. -/
abbrev DState := Slice Std.U32 × Slice Std.U32 × Slice Bool × Slice Std.Usize × Slice Std.Usize ×
  Slice Std.Usize × Slice Std.Usize × Slice Std.Usize × Slice Std.U32 × Std.Usize × Std.Usize ×
  Std.U32 × Std.Usize

/-- After every root: a walk with an empty stack and no frame, every root numbered. -/
def DoneS (g : cert.GraphView) (roots : Slice Std.Usize) : DState → Prop
  | (index, lowlink, on_stack, stack, call_node, call_edge, offsets, members, node_scc, count, len,
      next, walked) =>
    Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc 0 count.val
      len.val next.val walked.val 0 ∧ ∀ i < roots.length, Visited index (at! roots i)

/-- The roots' loop: a walk from every root not yet numbered. -/
@[step]
theorem roots_loop_spec (g : cert.GraphView) (hg : ValidCsr g) (hc : CountsFit g)
    (roots : Slice Std.Usize) (hroots : ∀ i < roots.length, at! roots i < g.kinds.length)
    (index lowlink : Slice Std.U32) (on_stack : Slice Bool)
    (stack call_node call_edge offsets members : Slice Std.Usize) (node_scc : Slice Std.U32)
    (top count len : Std.Usize) (next : Std.U32) (walked frames ri : Std.Usize)
    (hs : RootsS g roots (index, lowlink, on_stack, stack, call_node, call_edge, offsets, members,
      node_scc, top, count, len, next, walked, frames, ri)) :
    cert.tarjan_multi_root_core_loop0 g.edge_starts g.edge_ends g.edges roots index lowlink
      on_stack stack call_node call_edge offsets members node_scc top count len next walked frames
      ri ⦃ r => DoneS g roots r ⦄ := by
  unfold cert.tarjan_multi_root_core_loop0
  apply loop.spec_decr_nat
    (fun (s : RState) => match s with
      | (_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, ri) => roots.length - ri.val)
    (RootsS g roots)
  · rintro ⟨index, lowlink, on_stack, stack, call_node, call_edge, offsets, members, node_scc, top,
      count, len, next, walked, frames, ri⟩ ⟨w, hf, hri, hvis⟩
    unfold cert.tarjan_multi_root_core_loop0.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : ri.val < roots.length := by scalar_tac
      step as ⟨root, hroot_⟩
      have hroot : root.val = at! roots ri.val := by rw [hroot_, at!_eq _ _ hlt']
      have hIl := w.index_length
      have hrn : root.val < g.kinds.length := by rw [hroot]; exact hroots _ hlt'
      step as ⟨ri1, hri1⟩
      step as ⟨ir, hir_⟩
      have hir : ir.val = at! index root.val := by
        rw [hir_, at!_eq _ _ (by rw [w.index_length]; exact hrn)]
      split
      · rename_i hmax
        have hnew : ¬ Visited index root.val := by
          simp only [Visited, ne_eq, not_not, ← hir]
          rw [hmax]; exact u32_max_val
        have hnext : next.val < g.kinds.length := by
          rw [w.numbered]; exact countUpTo_lt hrn hnew
        have ht : top.val = 0 := w.empty hf
        have hn := hg.nodes
        have hIl := w.index_length
        have hLl := w.lowlink_length
        have hSl := w.stack_length
        have hOl := w.on_length
        have hCNl := w.call_node_length
        have hCEl := w.call_edge_length
        have hsplit := w.split
        step with Slice.update_spec as ⟨index1, hindex1⟩
        step with Slice.update_spec as ⟨low1, hlow1⟩
        step with U32.add_spec as ⟨next1, hnext1⟩
        step with Slice.update_spec as ⟨stack1, hstack1⟩
        step with Usize.add_spec as ⟨top1, htop1⟩
        step with Slice.update_spec as ⟨on1, hon1⟩
        step with Slice.update_spec as ⟨cn1, hcn1⟩
        have hrs : root.val < g.edge_starts.length := by rw [hg.edge_starts]; exact hrn
        step with Slice.index_usize_spec as ⟨start, hstart_⟩
        have hstart : start.val = at! g.edge_starts root.val := by
          rw [hstart_, at!_eq _ _ (by rw [hg.edge_starts]; exact hrn)]
        step with Slice.update_spec as ⟨ce1, hce1⟩
        step with Usize.add_spec as ⟨frames1, hframes1⟩
        have w1 := walk_root hg w hf root hrn hnew start hstart
        rw [← hindex1, ← hlow1, ← hon1, ← hstack1, ← hcn1, ← hce1, ← htop1, ← hnext1,
          ← hframes1] at w1
        apply WP.spec_bind (walk_loop_spec g hg hc _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ w1)
        rintro ⟨index2, low2, on2, stack2, cn2, ce2, offsets2, members2, scc2, top2, count2, len2,
          next2, walked2, frames2⟩ ⟨hr, hr0, hrmono⟩
        dsimp only [WalkS, framesOf, indexOf] at hr hr0 hrmono
        simp only [Std.uncurry_apply_pair, WP.spec_ok]
        have hroot1 : Visited index1 root.val := by
          simp only [Visited, hindex1]
          rw [at!_set index root next root.val (by rw [w.index_length]; exact hrn), ite_eq_left rfl]
          omega
        refine ⟨⟨hr, hr0, by scalar_tac, ?_⟩, by scalar_tac⟩
        intro i hi
        by_cases hir' : i = ri.val
        · subst hir'
          rw [← hroot]
          exact hrmono _ hrn hroot1
        · have hv := hvis i (by scalar_tac)
          have hin : at! roots i < g.kinds.length := hroots i (by scalar_tac)
          apply hrmono _ hin
          simp only [Visited, hindex1] at hv ⊢
          rw [at!_set index root next (at! roots i) (by rw [w.index_length]; exact hrn)]
          split
          · omega
          · exact hv
      · rename_i hseen
        simp only [WP.spec_ok, RootsS]
        refine ⟨⟨w, hf, by scalar_tac, ?_⟩, by scalar_tac⟩
        intro i hi
        by_cases hir' : i = ri.val
        · subst hir'
          rw [← hroot]
          simp only [Visited, ← hir]
          intro h
          apply hseen
          exact scalar_eq_of_val (by rw [h, u32_max_val])
        · exact hvis i (by scalar_tac)
    · rename_i hge
      simp only [WP.spec_ok, DoneS]
      have ht : top.val = 0 := w.empty hf
      rw [ht, hf] at w
      exact ⟨w, fun i hi => hvis i (by scalar_tac)⟩
  · exact hs

theorem countUpTo_none {p : ℕ → Prop} [DecidablePred p] {n : ℕ} (h : ∀ v < n, ¬ p v) :
    countUpTo p n = 0 := by
  have := sumUpTo_le_mul (f := fun v => if p v then 1 else 0) (n := n) (b := 0)
    (fun v hv => by simp [h v hv])
  simp only [countUpTo]
  omega

/-- The walk before any root: nothing numbered, on the stack, closed or walked. -/
theorem walk_init {g : cert.GraphView}
    {index lowlink : Slice Std.U32} {on_stack : Slice Bool}
    {stack call_node call_edge offsets members : Slice Std.Usize} {node_scc : Slice Std.U32}
    (hindex : index.length = g.kinds.length) (hlowlink : lowlink.length = g.kinds.length)
    (hon : on_stack.length = g.kinds.length) (hstack : stack.length = g.kinds.length)
    (hcn : call_node.length = g.kinds.length) (hce : call_edge.length = g.kinds.length)
    (hoffsets : offsets.length = g.kinds.length + 1) (hmembers : members.length = g.kinds.length)
    (hscc : node_scc.length = g.kinds.length)
    (hnone : ∀ v < g.kinds.length, at! index v = U32.max)
    (hoff : ∀ v < g.kinds.length, get! on_stack v = false)
    (hscc_none : ∀ v < g.kinds.length, at! node_scc v = U32.max) :
    Walk g index lowlink on_stack stack call_node call_edge (offsets.set 0#usize 0#usize) members
      node_scc 0 0 0 0 0 0 := by
  have hV : ∀ v < g.kinds.length, ¬ Visited index v := fun v hv h => h (hnone v hv)
  have hO : ∀ k, at! (offsets.set 0#usize 0#usize) k = if k = 0 then 0 else at! offsets k := by
    intro k
    rw [at!_set offsets 0#usize 0#usize k (by rw [hoffsets]; simp)]
    simp
  exact {
    index_length := hindex, lowlink_length := hlowlink, on_length := hon, stack_length := hstack,
    call_node_length := hcn, call_edge_length := hce,
    offsets_length := by simp [hoffsets], members_length := hmembers, node_scc_length := hscc,
    numbered := (countUpTo_none hV).symm,
    index_lt := fun v hv h => absurd h (hV v hv),
    split := rfl,
    stack_node := fun i hi => absurd hi (Nat.not_lt_zero _),
    stack_nodup := fun i hi => absurd hi (Nat.not_lt_zero _),
    frame_pos := ⟨id, fun k hk => absurd hk (Nat.not_lt_zero _),
      fun k k' _ hk' => absurd hk' (Nat.not_lt_zero _), fun h => absurd h (Nat.lt_irrefl _)⟩,
    empty := fun _ => rfl,
    cursor := fun k hk => absurd hk (Nat.not_lt_zero _),
    closed := le_refl _,
    walked_le := by simp,
    stack_order := fun i j _ hj => absurd hj (Nat.not_lt_zero _),
    low_le := fun i hi => absurd hi (Nat.not_lt_zero _),
    low_on := fun i hi => absurd hi (Nat.not_lt_zero _),
    on := fun v hv => by simp [hoff v hv, among_empty],
    closed_scc := fun v hv h => absurd h (hV v hv),
    frame_targets := fun k hk => absurd hk (Nat.not_lt_zero _),
    done_targets := fun v hv h => absurd h (hV v hv),
    offsets_zero := by rw [hO]; simp,
    offsets_lt := fun i hi => absurd hi (Nat.not_lt_zero _),
    offsets_count := by rw [hO]; simp,
    members_node := fun j hj => absurd hj (Nat.not_lt_zero _),
    scc_visited := fun v hv h => absurd (hscc_none v hv) h,
    stack_free := fun i hi => absurd hi (Nat.not_lt_zero _),
    members_lt := fun j hj => absurd hj (Nat.not_lt_zero _),
    members_scc := fun i hi => absurd hi (Nat.not_lt_zero _),
    members_nodup := fun j hj => absurd hj (Nat.not_lt_zero _),
    scc_members := fun v hv h => absurd (hscc_none v hv) h }

/-- The core's result: its counts and buffers. -/
abbrev CState := (Std.Usize × Std.Usize × Std.Usize × Std.Usize) × Slice Std.U32 × Slice Std.U32 ×
  Slice Bool × Slice Std.Usize × Slice Std.Usize × Slice Std.Usize × Slice Std.Usize ×
  Slice Std.Usize × Slice Std.U32

/-- After every root (the core's result): a walk with an empty stack and no frame, every root
numbered. -/
def CoreS (g : cert.GraphView) (roots : Slice Std.Usize) : CState → Prop
  | ((count, len, next, walked), index, lowlink, on_stack, stack, call_node, call_edge, offsets,
      members, node_scc) =>
    Walk g index lowlink on_stack stack call_node call_edge offsets members node_scc 0 count.val
      len.val next.val walked.val 0 ∧ ∀ i < roots.length, Visited index (at! roots i)

/-- `tarjan_multi_root_core(g, roots, …)` from fresh buffers (nothing numbered, nothing on the
stack): every root walked, the stack empty. -/
@[step]
theorem tarjan_core_spec (g : cert.GraphView) (hg : ValidCsr g) (hc : CountsFit g)
    (roots : Slice Std.Usize) (hroots : ∀ i < roots.length, at! roots i < g.kinds.length)
    (index lowlink : Slice Std.U32) (on_stack : Slice Bool)
    (stack call_node call_edge offsets members : Slice Std.Usize) (node_scc : Slice Std.U32)
    (hindex : index.length = g.kinds.length) (hlowlink : lowlink.length = g.kinds.length)
    (hon : on_stack.length = g.kinds.length) (hstack : stack.length = g.kinds.length)
    (hcn : call_node.length = g.kinds.length) (hce : call_edge.length = g.kinds.length)
    (hoffsets : offsets.length = g.kinds.length + 1) (hmembers : members.length = g.kinds.length)
    (hscc : node_scc.length = g.kinds.length)
    (hnone : ∀ v < g.kinds.length, at! index v = U32.max)
    (hoff : ∀ v < g.kinds.length, get! on_stack v = false)
    (hscc_none : ∀ v < g.kinds.length, at! node_scc v = U32.max) :
    cert.tarjan_multi_root_core g roots index lowlink on_stack stack call_node call_edge offsets
      members node_scc ⦃ r => CoreS g roots r ⦄ := by
  unfold cert.tarjan_multi_root_core
  step as ⟨offsets1, hoffsets1⟩
  have w := walk_init (g := g) (lowlink := lowlink) (stack := stack) (call_node := call_node)
    (call_edge := call_edge) (members := members) (node_scc := node_scc) hindex hlowlink hon
    hstack hcn hce hoffsets hmembers hscc hnone hoff hscc_none
  rw [← hoffsets1] at w
  have hs : RootsS g roots (index, lowlink, on_stack, stack, call_node, call_edge, offsets1, members,
      node_scc, 0#usize, 0#usize, 0#usize, 0#u32, 0#usize, 0#usize, 0#usize) :=
    ⟨w, rfl, by simp, fun i hi => absurd hi (Nat.not_lt_zero _)⟩
  apply WP.spec_bind (roots_loop_spec g hg hc roots hroots _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hs)
  rintro ⟨index1, low1, on1, stack1, cn1, ce1, off1, mem1, scc1, count1, len1, next1, walked1⟩ hr
  dsimp only [DoneS] at hr
  simp only [Std.uncurry_apply_pair, lift, bind_ok, WP.spec_ok]
  dsimp only [CoreS]
  rw [cast_u32_usize]
  exact hr

/-! ## The result (`tarjan_multi_root`) -/

/-- The `i`th entry of a vector of integers, as a number. -/
abbrev atv! {ty : UScalarTy} (v : alloc.vec.Vec (UScalar ty)) (i : ℕ) : ℕ := (v.val[i]!).val

/-- What `tarjan_of(g, roots)` returns: `count` components (`scc_offsets` one longer), their
offsets rising from `0` to the members' count, at most `n`; each member a node in a counted
component; every root in one, and every child of a node in one in one too; and at most `n` nodes
and the graph's edge positions visited. -/
structure TarjanOk (g : cert.GraphView) (roots : Slice Std.Usize) (t : cert.TarjanResult) : Prop where
  offsets_length : 1 ≤ t.scc_offsets.length ∧ t.scc_offsets.length ≤ g.kinds.length + 1
  offsets_zero : atv! t.scc_offsets 0 = 0
  offsets_lt : ∀ i < t.scc_offsets.length - 1, atv! t.scc_offsets i < atv! t.scc_offsets (i + 1)
  offsets_count : atv! t.scc_offsets (t.scc_offsets.length - 1) = t.scc_members.length
  members_length : t.scc_members.length ≤ g.kinds.length
  node_scc_length : t.node_scc.length = g.kinds.length
  members : ∀ j < t.scc_members.length, atv! t.scc_members j < g.kinds.length ∧
    atv! t.node_scc (atv! t.scc_members j) < t.scc_offsets.length - 1
  reach : ∀ v < g.kinds.length, atv! t.node_scc v < t.scc_offsets.length - 1 →
    ∀ e, at! g.edge_starts v ≤ e → e < at! g.edge_ends v → atv! t.node_scc (at! g.edges e) < t.scc_offsets.length - 1
  roots : ∀ i < roots.length, atv! t.node_scc (at! roots i) < t.scc_offsets.length - 1
  visited_nodes : t.visited_nodes.val ≤ g.kinds.length
  visited_edges : t.visited_edges.val ≤ edgesUpTo g g.kinds.length
  members_scc : ∀ i < t.scc_offsets.length - 1, ∀ j, atv! t.scc_offsets i ≤ j →
    j < atv! t.scc_offsets (i + 1) → atv! t.node_scc (atv! t.scc_members j) = i
  members_nodup : ∀ j < t.scc_members.length, ∀ j' < t.scc_members.length,
    atv! t.scc_members j = atv! t.scc_members j' → j = j'
  scc_members : ∀ v < g.kinds.length, atv! t.node_scc v < t.scc_offsets.length - 1 →
    ∃ j < t.scc_members.length, atv! t.scc_members j = v

theorem getElem!_take {α : Type} [Inhabited α] (l : List α) {k i : ℕ} (h : i < k) :
    (l.take k)[i]! = l[i]! := by
  by_cases hi : i < l.length
  · rw [getElem!_pos (l.take k) i (by simp; omega), getElem!_pos l i hi, List.getElem_take]
  · rw [getElem!_neg (l.take k) i (by simp; omega), getElem!_neg l i hi]

theorem replicate_at! {ty : UScalarTy} (s : Slice (UScalar ty)) {n : ℕ} {x : UScalar ty}
    (h : s.val = List.replicate n x) (v : ℕ) (hv : v < n) : at! s v = x.val := by
  simp only [at!, h]
  rw [getElem!_pos _ v (by simp; omega), List.getElem_replicate]

set_option maxHeartbeats 1000000 in
/-- `tarjan_of(g, roots)` (`tarjan_multi_root`): Tarjan's walk from every root, panic-free on a
valid graph whose counts fit (`TarjanOk`). -/
@[step]
theorem tarjan_of_spec (g : cert.GraphView) (hg : ValidCsr g) (hc : CountsFit g)
    (roots : Slice Std.Usize) (hroots : ∀ i < roots.length, at! roots i < g.kinds.length) :
    cert.tarjan_of g roots ⦃ t => TarjanOk g roots t ⦄ := by
  have hn4 := hc.2.2.1
  have hn := hg.nodes
  have hnlen : (Slice.len g.kinds).val = g.kinds.length := by simp [Slice.len]
  unfold cert.tarjan_of cert.GraphView.node_count
  step as ⟨index, hindex, hindexl⟩
  step as ⟨lowlink, hlow, hlowl⟩
  step as ⟨on_stack, hon, honl⟩
  step as ⟨stack, hst, hstl⟩
  have hn1 : (Slice.len g.kinds).val + 1 ≤ Usize.max := by
    rw [hnlen]; have := u32_le_usize; scalar_tac
  step as ⟨n1, hn1'⟩
  step as ⟨offsets, hoff, hoffl⟩
  simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
  have hvl : ∀ {T : Type} (v : alloc.vec.Vec T), v.slice.length = v.length := fun _ => rfl
  have hI : index.slice.val = List.replicate g.kinds.length core.num.U32.MAX := by
    rw [← hnlen]; exact hindex
  have hO : on_stack.slice.val = List.replicate g.kinds.length false := by
    rw [← hnlen]; exact hon
  have hnone : ∀ v < g.kinds.length, at! index.slice v = U32.max := fun v hv => by
    rw [replicate_at! _ hI v hv, u32_max_val]
  have hoffv : ∀ v < g.kinds.length, get! on_stack.slice v = false := fun v hv => by
    simp only [get!, hO]
    rw [getElem!_pos _ v (by simp; omega), List.getElem_replicate]
  apply WP.spec_bind (tarjan_core_spec g hg hc roots hroots index.slice lowlink.slice
    on_stack.slice stack.slice stack.slice stack.slice offsets.slice stack.slice index.slice
    (by rw [hvl, hindexl, hnlen]) (by rw [hvl, hlowl, hnlen]) (by rw [hvl, honl, hnlen])
    (by rw [hvl, hstl, hnlen]) (by rw [hvl, hstl, hnlen]) (by rw [hvl, hstl, hnlen])
    (by rw [hvl, hoffl, hn1', hnlen]) (by rw [hvl, hstl, hnlen]) (by rw [hvl, hindexl, hnlen])
    hnone hoffv hnone)
  rintro ⟨⟨count, len, nx, walked⟩, idx', low', on', st', cn', ce', off', mem', scc'⟩ ⟨w, hrv⟩
  simp only [Std.uncurry_apply_pair]
  have hcl := w.closed
  have hsplit := w.split
  have hnext := countUpTo_le (Visited idx') g.kinds.length
  rw [← w.numbered] at hnext
  have hOffl := w.offsets_length
  have hMl := w.members_length
  have hSccl := w.node_scc_length
  step as ⟨c1, hc1⟩
  simp only [alloc.vec.Vec.truncate, bind_ok, WP.spec_ok]
  have hOff' : off'.val.length = g.kinds.length + 1 := hOffl
  have hMem' : mem'.val.length = g.kinds.length := hMl
  have hcount : count.val ≤ g.kinds.length := by omega
  have hvl : ∀ (l : List Std.Usize) h, (alloc.vec.Vec.from l h).val = l := fun l h => by
    simp [alloc.vec.Vec.from_val]
  have hslv : ∀ (x : Slice Std.Usize), (({ slice := x } : alloc.vec.Vec Std.Usize)).val = x.val :=
    fun _ => rfl
  have hslv32 : ∀ (x : Slice Std.U32), (({ slice := x } : alloc.vec.Vec Std.U32)).val = x.val :=
    fun _ => rfl
  have hc1' : c1.val = count.val + 1 := by omega
  -- every numbered node is closed, its children numbered and closed too
  have hclosed : ∀ x < g.kinds.length, Visited idx' x → at! scc' x < count.val :=
    fun x hx hvis => w.closed_scc x hx hvis (among_empty st' 0 x)
  have hsccvis : ∀ x < g.kinds.length, at! scc' x < count.val → Visited idx' x := by
    intro x hx hlt
    exact (w.scc_visited x hx (by have := hg.nodes; omega)).1
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [alloc.vec.Vec.length, hvl, hslv, List.length_take, hOff', hc1']
    omega
  · simp only [atv!, hvl, hslv]
    rw [getElem!_take _ (by omega)]
    exact w.offsets_zero
  · intro i hi
    simp only [alloc.vec.Vec.length, hvl, hslv, List.length_take, hOff', hc1'] at hi
    simp only [atv!, hvl, hslv]
    rw [getElem!_take _ (by omega), getElem!_take _ (by omega)]
    exact w.offsets_lt i (by omega)
  · simp only [atv!, alloc.vec.Vec.length, hvl, hslv, List.length_take, hOff', hc1', hMem']
    rw [getElem!_take _ (by omega)]
    rw [show min (count.val + 1) (g.kinds.length + 1) - 1 = count.val by omega]
    have hoc := w.offsets_count
    simp only [at!] at hoc
    rw [hoc]
    omega
  · simp only [alloc.vec.Vec.length, hvl, hslv, List.length_take, hMem']
    omega
  · simp only [alloc.vec.Vec.length, hslv32]
    exact hSccl
  · intro j hj
    simp only [alloc.vec.Vec.length, hvl, hslv, List.length_take, hMem'] at hj
    simp only [atv!, alloc.vec.Vec.length, hvl, hslv, hslv32, List.length_take, hOff', hc1']
    rw [getElem!_take _ (by omega)]
    have hm := w.members_node j (by omega)
    refine ⟨hm.1, ?_⟩
    have := hclosed _ hm.1 hm.2
    simp only [at!] at this
    omega
  · intro v hv hlt e h1 h2
    simp only [atv!, alloc.vec.Vec.length, hvl, hslv, hslv32, List.length_take, hOff',
      hc1'] at hlt
    simp only [atv!, at!, alloc.vec.Vec.length, hvl, hslv, hslv32, List.length_take, hOff',
      hc1']
    have hlt' : at! scc' v < count.val := by simp only [at!]; omega
    have hvis := hsccvis v hv hlt'
    have hok := hg.node v hv
    have htn : at! g.edges e < g.kinds.length := hok.2.2.2.2 e h1 h2
    have := hclosed _ htn (w.done_targets v hv hvis (fun k hk => absurd hk (by simp)) e h1 h2)
    simp only [at!] at this
    omega
  · intro i hi
    simp only [atv!, at!, alloc.vec.Vec.length, hvl, hslv, hslv32, List.length_take, hOff', hc1']
    have := hclosed _ (hroots i hi) (hrv i hi)
    simp only [at!] at this
    omega
  · simpa using hnext
  · have h := w.walked_le
    simp only [sumUpTo_zero, add_zero] at h
    exact le_trans h (visitedEdges_le g idx')
  · intro i hi j hj1 hj2
    simp only [alloc.vec.Vec.length, hvl, hslv, List.length_take, hOff', hc1'] at hi
    simp only [atv!, hvl, hslv, hslv32] at hj1 hj2 ⊢
    have hi1 : i < c1.val := by omega
    have hi2 : i + 1 < c1.val := by omega
    rw [getElem!_take _ hi1] at hj1
    rw [getElem!_take _ hi2] at hj2
    have hjl : j < len.val := by
      have := offsets_mono w.offsets_lt (show i + 1 ≤ count.val by omega) (le_refl _)
      have hoc := w.offsets_count
      simp only [at!] at this hoc
      omega
    rw [getElem!_take _ hjl]
    have := w.members_scc i (by omega) j hj1 hj2
    simp only [at!] at this
    exact this
  · intro j hj j' hj' heq
    simp only [alloc.vec.Vec.length, hvl, hslv, List.length_take, hMem'] at hj hj'
    simp only [atv!, hvl, hslv] at heq
    have hj1 : j < len.val := by omega
    have hj2 : j' < len.val := by omega
    rw [getElem!_take _ hj1, getElem!_take _ hj2] at heq
    exact w.members_nodup j (by omega) j' (by omega) heq
  · intro v hv hlt
    simp only [atv!, alloc.vec.Vec.length, hvl, hslv, hslv32, List.length_take, hOff',
      hc1'] at hlt
    have hne : at! scc' v ≠ U32.max := by
      have := hg.nodes; simp only [at!]; omega
    obtain ⟨j, hj, hjv⟩ := w.scc_members v hv hne
    refine ⟨j, ?_, ?_⟩
    · simp only [alloc.vec.Vec.length, hvl, hslv, List.length_take, hMem']; omega
    · simp only [atv!, hvl, hslv]
      rw [getElem!_take _ hj]
      exact hjv

end Rime.Canon
