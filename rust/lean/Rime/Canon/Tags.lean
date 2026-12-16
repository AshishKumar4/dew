import RimeCanon.Funs
import Rime.Facts.Walk
import Rime.Canon.Valid
import Rime.Canon.Digest
import Rime.Canon.Heap

/-!
# Child tags and discriminators (`rime_canon::cert`)

The canonicalization memoizes, a node at a time, each child's shallow tag (`shallow_node_tag`) and
each cyclic-reaching node's discriminator (`get_cyclic_discriminator`): each is encoded once, at a
cost in encoded bytes, edges walked and comparisons bounded by the node's payload and children. What
the memo flags do not mark is what may still be spent (`unspent`): each counter plus it stays within
its type.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- What the nodes `flags` does not mark may still cost, a node's cost `cost v`. -/
def unspent (flags : Slice Bool) (cost : ℕ → ℕ) (n : ℕ) : ℕ :=
  sumUpTo (fun v => if get! flags v = true then 0 else cost v) n

/-- Marking node `v` (not yet marked) spends its cost. -/
theorem unspent_mark {flags : Slice Bool} {cost : ℕ → ℕ} {n : ℕ} {v : Std.Usize}
    (hv : v.val < n) (hl : v.val < flags.length) (hnot : get! flags v.val = false) :
    unspent (flags.set v true) cost n + cost v.val = unspent flags cost n := by
  unfold unspent
  symm
  apply sumUpTo_update hv
  · simp [get!_set _ _ _ _ hl, hnot]
  · intro w _ hw
    simp [get!_set _ _ _ _ hl, hw]

/-- An unmarked node's cost is yet to be spent. -/
theorem cost_le_unspent {flags : Slice Bool} {cost : ℕ → ℕ} {n v : ℕ} (hv : v < n)
    (hnot : get! flags v = false) : cost v ≤ unspent flags cost n := by
  have := sumUpTo_ge (fun v => if get! flags v = true then 0 else cost v) hv
  simp only [hnot, Bool.false_eq_true, ↓reduceIte] at this
  exact this

/-- Marking more spends more. -/
theorem unspent_anti {f f' : Slice Bool} (cost : ℕ → ℕ) (n : ℕ)
    (h : ∀ v, get! f v = true → get! f' v = true) : unspent f' cost n ≤ unspent f cost n :=
  sumUpTo_mono n fun v _ => by
    by_cases hf : get! f v = true
    · simp [hf, h v hf]
    · simp only [hf, Bool.false_eq_true, ↓reduceIte]; split <;> omega

/-- The memo flags `f'` mark at least what `f` does. -/
def Grows (f f' : Slice Bool) : Prop :=
  f'.length = f.length ∧ ∀ v, get! f v = true → get! f' v = true

theorem Grows.refl (f : Slice Bool) : Grows f f := ⟨rfl, fun _ h => h⟩

theorem Grows.trans {f f' f'' : Slice Bool} (h1 : Grows f f') (h2 : Grows f' f'') :
    Grows f f'' := ⟨h2.1.trans h1.1, fun v h => h2.2 v (h1.2 v h)⟩

/-- The components `node_scc` numbers below `count` (those Tarjan reached) are closed under edges. -/
def Closed (g : cert.GraphView) (node_scc : Slice Std.U32) (count : ℕ) : Prop :=
  ∀ v < g.kinds.length, at! node_scc v < count →
    ∀ e, at! g.edge_starts v ≤ e → e < at! g.edge_ends v → at! node_scc (at! g.edges e) < count

/-- The bytes `shallow_node_tag` encodes for node `v`, at most. -/
def shallowCost (g : cert.GraphView) (v : ℕ) : ℕ := 63 + payloadLen g v

theorem domain_child_tag_length : cert.DOMAIN_CHILD_TAG_V4.length = 22 := by
  simp [cert.DOMAIN_CHILD_TAG_V4, Std.Array.to_slice, Slice.length]

/-- `shallow_node_tag(g, ch, …)`: the tag of child `ch`, encoded once (its flag then set) at most
`shallowCost` bytes. -/
@[step]
theorem shallow_node_tag_spec (g : cert.GraphView) (hg : ValidCsr g) (ch : Std.Usize)
    (hch : ch.val < g.kinds.length) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (sc : Slice Bool)
    (cache : Slice (Std.Array Std.U8 32#usize)) (enc : Std.U64)
    (hscc : node_scc.length = g.kinds.length) (hm : at! node_scc ch.val < marked.length)
    (hdag : dag_hashes.length = g.kinds.length) (hsc : sc.length = g.kinds.length)
    (hcache : cache.length = g.kinds.length)
    (henc : enc.val + unspent sc (shallowCost g) g.kinds.length ≤ U64.max) :
    cert.shallow_node_tag g ch node_scc marked dag_hashes sc cache enc ⦃ r =>
      r.2.1.length = g.kinds.length ∧ r.2.2.1.length = g.kinds.length ∧
      (∀ v, get! r.2.1 v = true ↔ v = ch.val ∨ get! sc v = true) ∧
      r.2.2.2.val + unspent r.2.1 (shallowCost g) g.kinds.length ≤
        enc.val + unspent sc (shallowCost g) g.kinds.length ⦄ := by
  have hok := hg.node _ hch
  have hPS := hg.payload_starts
  have hPE := hg.payload_ends
  have hES := hg.edge_starts
  have hEE := hg.edge_ends
  unfold cert.shallow_node_tag
  step with Slice.index_usize_spec as ⟨b, hb_⟩
  have hb : b = get! sc ch.val := by rw [hb_, get!_eq _ _ (by omega)]
  split
  · rename_i hbt
    step with Slice.index_usize_spec as ⟨h, hh⟩
    refine ⟨hsc, hcache, fun v => ?_, le_refl _⟩
    constructor
    · exact Or.inr
    · rintro (rfl | h)
      · rw [← hb]; exact hbt
      · exact h
  rename_i hbf
  have hbf' : get! sc ch.val = false := by rw [← hb]; simpa using hbf
  have hmark := unspent_mark (cost := shallowCost g) hch (by omega) hbf'
  have hdl := domain_child_tag_length
  have hpre0 : 8 + cert.DOMAIN_CHILD_TAG_V4.length ≤ U64.max := by rw [hdl, U64.max_eq]; omega
  have hplen : payloadLen g ch.val ≤ g.payloads.length := by
    simp only [payloadLen]; have := hok.2.1; omega
  have henc' : enc.val + shallowCost g ch.val ≤ U64.max :=
    le_trans (Nat.add_le_add_left (cost_le_unspent hch hbf') _) henc
  step with new_spec as ⟨w, hw, hwn⟩
  rw [hdl] at hwn
  step with Slice.index_usize_spec as ⟨i, hi⟩
  simp only [lift, bind_ok]
  have hiv : (UScalar.cast .Usize i).val = at! node_scc ch.val := by
    rw [cast_u32_usize, hi, at!_eq _ _ (by omega)]
  have hmi : (UScalar.cast .Usize i).val < marked.length := by rw [hiv]; exact hm
  step with Slice.index_usize_spec as ⟨b1, hb1⟩
  -- what the tag encodes, at most `shallowCost` bytes
  have hfinish : ∀ (h : Std.Array Std.U8 32#usize) (bytes : Std.U64),
      bytes.val ≤ shallowCost g ch.val →
      (do
        let encoded_bytes1 ← enc + bytes
        let shallow_cache1 ← Slice.update cache ch h
        let shallow_computed1 ← Slice.update sc ch true
        ok (h, shallow_computed1, shallow_cache1, encoded_bytes1)) ⦃ r =>
          r.2.1.length = g.kinds.length ∧ r.2.2.1.length = g.kinds.length ∧
          (∀ v, get! r.2.1 v = true ↔ v = ch.val ∨ get! sc v = true) ∧
          r.2.2.2.val + unspent r.2.1 (shallowCost g) g.kinds.length ≤
            enc.val + unspent sc (shallowCost g) g.kinds.length ⦄ := by
    intro h bytes hbytes
    have hpe : enc.val + bytes.val ≤ U64.max := by omega
    step with U64.add_spec as ⟨e₁, he1⟩
    step with Slice.update_spec as ⟨cache1, hcache1⟩
    step with Slice.update_spec as ⟨sc1, hsc1⟩
    refine ⟨by rw [hsc1]; simp [hsc], by rw [hcache1]; simp [hcache], fun v => ?_, ?_⟩
    · rw [hsc1, get!_set _ _ _ _ (by omega)]
      by_cases hv : v = ch.val <;> simp [hv]
    · rw [hsc1]
      omega
  split
  · -- a cyclic-reaching child: its kind, payload and child count
    step with write_u8_spec as ⟨w1, hw1, hw1n⟩
    step with Slice.index_usize_spec as ⟨k, hk⟩
    step with write_u8_spec as ⟨w2, hw2, hw2n⟩
    step with Slice.index_usize_spec as ⟨ps, hps⟩
    step with Slice.index_usize_spec as ⟨pe, hpe⟩
    have hps' : ps.val = at! g.payload_starts ch.val := by
      rw [hps, at!_eq _ _ (by rw [hg.payload_starts]; exact hch)]
    have hpe' : pe.val = at! g.payload_ends ch.val := by
      rw [hpe, at!_eq _ _ (by rw [hg.payload_ends]; exact hch)]
    have hrange : ps.val ≤ pe.val ∧ pe.val ≤ g.payloads.length := by
      rw [hps', hpe']; exact ⟨hok.1, hok.2.1⟩
    have hpl : pe.val - ps.val = payloadLen g ch.val := by rw [hps', hpe']; rfl
    have hpre3 : w2.bytes_written.val + 8 + (pe.val - ps.val) ≤ U64.max := by
      rw [hpl, hw2n, hw1n, hwn]; simp only [shallowCost] at henc'; omega
    step with write_range_spec as ⟨w3, hw3, hw3n⟩
    step with Slice.index_usize_spec as ⟨ee, hee⟩
    step with Slice.index_usize_spec as ⟨es, hes⟩
    have hee' : ee.val = at! g.edge_ends ch.val := by
      rw [hee, at!_eq _ _ (by rw [hg.edge_ends]; exact hch)]
    have hes' : es.val = at! g.edge_starts ch.val := by
      rw [hes, at!_eq _ _ (by rw [hg.edge_starts]; exact hch)]
    have hesee : es.val ≤ ee.val := by rw [hes', hee']; exact hok.2.2.1
    step with Usize.sub_spec as ⟨d, hd⟩
    have hd64 := cast_usize_u64 d
    have hpre4 : w3.bytes_written.val + 8 ≤ U64.max := by
      rw [hw3n, hpl, hw2n, hw1n, hwn]; simp only [shallowCost] at henc'; omega
    step with write_u64_spec as ⟨w4, hw4, hw4n⟩
    step with finalize_spec as ⟨fh, fb, hfh, hfb⟩
    apply hfinish
    rw [hfb, hw4n, hw3n, hpl, hw2n, hw1n, hwn]
    simp only [shallowCost]
    omega
  · -- an acyclic child: its bottom-up hash
    step with write_u8_spec as ⟨w1, hw1, hw1n⟩
    step with Slice.index_usize_spec as ⟨a, ha⟩
    step with write_hash32_spec as ⟨w2, hw2, hw2n⟩
    step with finalize_spec as ⟨fh, fb, hfh, hfb⟩
    apply hfinish
    rw [hfb, hw2n, hw1n, hwn]
    simp only [shallowCost]
    omega

/-- `unordered_child_tag(g, kind, ch, …)`: a map entry's tag from its key's and value's shallow tags
(95 bytes and two edges beside them), any other child's its own. -/
@[step]
theorem unordered_child_tag_spec (g : cert.GraphView) (hg : ValidCsr g) (kind : Std.U8)
    (ch : Std.Usize) (hch : ch.val < g.kinds.length) (node_scc : Slice Std.U32)
    (marked : Slice Bool) (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (sc : Slice Bool)
    (cache : Slice (Std.Array Std.U8 32#usize)) (we : Std.Usize) (enc : Std.U64)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hm : at! node_scc ch.val < marked.length) (hdag : dag_hashes.length = g.kinds.length)
    (hsc : sc.length = g.kinds.length) (hcache : cache.length = g.kinds.length)
    (hwe : we.val + 2 ≤ Usize.max)
    (henc : enc.val + unspent sc (shallowCost g) g.kinds.length + 95 ≤ U64.max) :
    cert.unordered_child_tag g kind ch node_scc marked dag_hashes sc cache we enc ⦃ r =>
      Grows sc r.2.1 ∧ r.2.2.1.length = g.kinds.length ∧ r.2.2.2.1.val ≤ we.val + 2 ∧
      r.2.2.2.2.val + unspent r.2.1 (shallowCost g) g.kinds.length ≤
        enc.val + unspent sc (shallowCost g) g.kinds.length + 95 ⦄ := by
  have hok := hg.node _ hch
  have hES := hg.edge_starts
  have hEE := hg.edge_ends
  have hpre0 : enc.val + unspent sc (shallowCost g) g.kinds.length ≤ U64.max := by omega
  unfold cert.unordered_child_tag
  split
  · step with Slice.index_usize_spec as ⟨k, hk⟩
    split
    · step with Slice.index_usize_spec as ⟨ee, hee_⟩
      step with Slice.index_usize_spec as ⟨es, hes_⟩
      have hee : ee.val = at! g.edge_ends ch.val := by rw [hee_, at!_eq _ _ (by omega)]
      have hes : es.val = at! g.edge_starts ch.val := by rw [hes_, at!_eq _ _ (by omega)]
      have hesee : es.val ≤ ee.val := by rw [hes, hee]; exact hok.2.2.1
      step with Usize.sub_spec as ⟨d, hd⟩
      split
      · -- a map entry of two children: its key's and value's tags
        rename_i hd2
        have hd2' : d.val = 2 := by rw [hd2]; rfl
        have hel := hok.2.2.2.1
        step with Usize.add_spec as ⟨we1, hwe1⟩
        have hkey : es.val < g.edges.length := by omega
        step with Slice.index_usize_spec as ⟨k0, hk0⟩
        simp only [lift, bind_ok]
        have hk0v : (UScalar.cast .Usize k0).val = at! g.edges es.val := by
          rw [cast_u32_usize, hk0, at!_eq _ _ hkey]
        have hk0n : (UScalar.cast .Usize k0).val < g.kinds.length := by
          rw [hk0v]; exact hok.2.2.2.2 _ (by omega) (by omega)
        have hk0m : at! node_scc (UScalar.cast .Usize k0).val < marked.length := by
          rw [hk0v]; exact hcl _ hch hm _ (by omega) (by omega)
        step with shallow_node_tag_spec g hg _ hk0n node_scc marked dag_hashes sc cache enc hscc
          hk0m hdag hsc hcache hpre0 as ⟨kt, sc1, cache1, enc1, h1, h2, h3, h4⟩
        step with Usize.add_spec as ⟨i6, hi6⟩
        have hval : i6.val < g.edges.length := by omega
        step with Slice.index_usize_spec as ⟨k1, hk1⟩
        have hk1v : (UScalar.cast .Usize k1).val = at! g.edges i6.val := by
          rw [cast_u32_usize, hk1, at!_eq _ _ hval]
        have hk1n : (UScalar.cast .Usize k1).val < g.kinds.length := by
          rw [hk1v]; exact hok.2.2.2.2 _ (by omega) (by omega)
        have hk1m : at! node_scc (UScalar.cast .Usize k1).val < marked.length := by
          rw [hk1v]; exact hcl _ hch hm _ (by omega) (by omega)
        have hpre1 : enc1.val + unspent sc1 (shallowCost g) g.kinds.length ≤ U64.max := by omega
        step with shallow_node_tag_spec g hg _ hk1n node_scc marked dag_hashes sc1 cache1 enc1
          hscc hk1m hdag h1 h2 hpre1 as ⟨vt, sc2, cache2, enc2, h1', h2', h3', h4'⟩
        have hdl := domain_child_tag_length
        step with new_spec as ⟨pw, hpw, hpwn⟩
        rw [hdl] at hpwn
        step with write_u8_spec as ⟨pw1, hpw1, hpw1n⟩
        step with write_hash32_spec as ⟨pw2, hpw2, hpw2n⟩
        step with write_hash32_spec as ⟨pw3, hpw3, hpw3n⟩
        step with finalize_spec as ⟨ph, pb, hph, hpb⟩
        have hpre3 : enc2.val + pb.val ≤ U64.max := by
          rw [hpb, hpw3n, hpw2n, hpw1n, hpwn]; omega
        step with U64.add_spec as ⟨enc3, henc3⟩
        refine ⟨⟨by rw [h1', hsc], fun v hv => (h3' v).mpr (Or.inr ((h3 v).mpr (Or.inr hv)))⟩,
          h2', by omega, ?_⟩
        rw [henc3, hpb, hpw3n, hpw2n, hpw1n, hpwn]
        omega
      · step with shallow_node_tag_spec g hg ch hch node_scc marked dag_hashes sc cache enc hscc
          hm hdag hsc hcache hpre0 as ⟨ph, sc1, cache1, enc1, h1, h2, h3, h4⟩
        exact ⟨⟨by rw [h1, hsc], fun v hv => (h3 v).mpr (Or.inr hv)⟩, h2, by omega, by omega⟩
    · step with shallow_node_tag_spec g hg ch hch node_scc marked dag_hashes sc cache enc hscc hm
        hdag hsc hcache hpre0 as ⟨ph, sc1, cache1, enc1, h1, h2, h3, h4⟩
      exact ⟨⟨by rw [h1, hsc], fun v hv => (h3 v).mpr (Or.inr hv)⟩, h2, by omega, by omega⟩
  · step with shallow_node_tag_spec g hg ch hch node_scc marked dag_hashes sc cache enc hscc hm
      hdag hsc hcache hpre0 as ⟨ph, sc1, cache1, enc1, h1, h2, h3, h4⟩
    exact ⟨⟨by rw [h1, hsc], fun v hv => (h3 v).mpr (Or.inr hv)⟩, h2, by omega, by omega⟩

/-- `unordered_child_tags`' loop: the tags of the children at edges `[from, ei)` gathered. -/
def TagsGathered (g : cert.GraphView) (sc0 : Slice Bool) (we0 : Std.Usize) (enc0 : Std.U64)
    (lo hi : ℕ) : Slice Bool × Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 ×
      alloc.vec.Vec (Std.Array Std.U8 32#usize) × Std.Usize → Prop
  | (sc, cache, we, enc, tags, ei) => lo ≤ ei.val ∧ ei.val ≤ hi ∧ tags.length = ei.val - lo ∧
    Grows sc0 sc ∧ cache.length = g.kinds.length ∧
    we.val + 3 * (hi - ei.val) ≤ we0.val + 3 * (hi - lo) ∧
    enc.val + unspent sc (shallowCost g) g.kinds.length + 95 * (hi - ei.val) ≤
      enc0.val + unspent sc0 (shallowCost g) g.kinds.length + 95 * (hi - lo)

/-- The children at edges `[lo, hi)`: nodes Tarjan reached. -/
def ChildrenIn (g : cert.GraphView) (node_scc : Slice Std.U32) (count lo hi : ℕ) : Prop :=
  hi ≤ g.edges.length ∧ ∀ e, lo ≤ e → e < hi →
    at! g.edges e < g.kinds.length ∧ at! node_scc (at! g.edges e) < count

/-- `unordered_child_tags(g, kind, from, to, …)`: one tag a child at edges `[from, to)`, at most 95
bytes and 3 edges each beside the shallow tags' budget. -/
@[step]
theorem unordered_child_tags_spec (g : cert.GraphView) (hg : ValidCsr g) (kind : Std.U8)
    (lo hi : Std.Usize) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (sc : Slice Bool)
    (cache : Slice (Std.Array Std.U8 32#usize)) (we : Std.Usize) (enc : Std.U64)
    (hlh : lo.val ≤ hi.val) (hkids : ChildrenIn g node_scc marked.length lo.val hi.val)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hdag : dag_hashes.length = g.kinds.length) (hsc : sc.length = g.kinds.length)
    (hcache : cache.length = g.kinds.length)
    (hwe : we.val + 3 * (hi.val - lo.val) ≤ Usize.max)
    (henc : enc.val + unspent sc (shallowCost g) g.kinds.length + 95 * (hi.val - lo.val) ≤
      U64.max) :
    cert.unordered_child_tags g kind lo hi node_scc marked dag_hashes sc cache we enc ⦃ r =>
      r.1.length = hi.val - lo.val ∧ Grows sc r.2.1 ∧ r.2.2.1.length = g.kinds.length ∧
      r.2.2.2.1.val ≤ we.val + 3 * (hi.val - lo.val) ∧
      r.2.2.2.2.val + unspent r.2.1 (shallowCost g) g.kinds.length ≤
        enc.val + unspent sc (shallowCost g) g.kinds.length + 95 * (hi.val - lo.val) ⦄ := by
  unfold cert.unordered_child_tags cert.unordered_child_tags_loop
  step with Usize.sub_spec as ⟨d, hd⟩
  apply loop.spec_decr_nat
    (fun (s : Slice Bool × Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 ×
      alloc.vec.Vec (Std.Array Std.U8 32#usize) × Std.Usize) => hi.val - s.2.2.2.2.2.val)
    (TagsGathered g sc we enc lo.val hi.val)
  · rintro ⟨sc1, cache1, we1, enc1, tags, ei⟩ ⟨hlo, hhi, htl, hgr, hcl1, hwe1, henc1⟩
    dsimp only at hlo hhi htl hgr hcl1 hwe1 henc1 ⊢
    unfold cert.unordered_child_tags_loop.body
    split
    · rename_i hlt
      have hlt' : ei.val < hi.val := by scalar_tac
      obtain ⟨hhe, hkid⟩ := hkids
      obtain ⟨hcn, hcm⟩ := hkid ei.val hlo hlt'
      step with Usize.add_spec as ⟨we2, hwe2⟩
      step with Slice.index_usize_spec as ⟨c, hc⟩
      simp only [lift, bind_ok]
      have hcv : (UScalar.cast .Usize c).val = at! g.edges ei.val := by
        rw [cast_u32_usize, hc, at!_eq _ _ (by omega)]
      have hsc1 : sc1.length = g.kinds.length := by rw [hgr.1, hsc]
      have hpre : enc1.val + unspent sc1 (shallowCost g) g.kinds.length + 95 ≤ U64.max := by
        have : 95 ≤ 95 * (hi.val - ei.val) := by omega
        omega
      step with unordered_child_tag_spec g hg kind _ (by rw [hcv]; exact hcn) node_scc marked
        dag_hashes sc1 cache1 we2 enc1 hscc hcl (by rw [hcv]; exact hcm) hdag hsc1 hcl1
        (by omega) hpre as ⟨tag, sc2, cache2, we3, enc2, h1, h2, h3, h4⟩
      have hpush : tags.val.length < Usize.max := by
        have h1 : g.edges.val.length ≤ Usize.max := g.edges.property
        have h2 : tags.val.length = ei.val - lo.val := htl
        have h3 : hi.val ≤ g.edges.val.length := hhe
        omega
      step with alloc.vec.Vec.push_spec as ⟨tags1, htags1⟩
      step with Usize.add_spec as ⟨ei1, hei1⟩
      refine ⟨⟨by omega, by omega, ?_, hgr.trans h1, h2, by omega, by omega⟩, by omega⟩
      simp only [alloc.vec.Vec.length, htags1, List.length_append, List.length_singleton]
      simp only [alloc.vec.Vec.length] at htl
      omega
    · rename_i hge
      have hei : ei.val = hi.val := by scalar_tac
      simp only [WP.spec_ok]
      refine ⟨by omega, hgr, hcl1, by omega, by omega⟩
  · exact ⟨le_refl _, hlh, by rw [Nat.sub_self]; rfl, Grows.refl _, hcache, le_refl _, le_refl _⟩

/-- `write_child_tags`' loop: the tags of the children at edges `[from, ei)` written. -/
def TagsWritten (g : cert.GraphView) (w0 : framing.DigestWriter) (sc0 : Slice Bool)
    (we0 : Std.Usize) (enc0 : Std.U64) (lo hi : ℕ) : framing.DigestWriter × Slice Bool ×
      Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 × Std.Usize → Prop
  | (w, sc, cache, we, enc, ei) => lo ≤ ei.val ∧ ei.val ≤ hi ∧
    w.bytes_written.val = w0.bytes_written.val + 32 * (ei.val - lo) ∧
    Grows sc0 sc ∧ cache.length = g.kinds.length ∧ we.val = we0.val + (ei.val - lo) ∧
    enc.val + unspent sc (shallowCost g) g.kinds.length ≤
      enc0.val + unspent sc0 (shallowCost g) g.kinds.length

/-- `write_child_tags(w, g, from, to, …)`: the shallow tag of each child at edges `[from, to)`
written, 32 bytes and an edge each. -/
@[step]
theorem write_child_tags_spec (w : framing.DigestWriter) (g : cert.GraphView) (hg : ValidCsr g)
    (lo hi : Std.Usize) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (sc : Slice Bool)
    (cache : Slice (Std.Array Std.U8 32#usize)) (we : Std.Usize) (enc : Std.U64)
    (hlh : lo.val ≤ hi.val) (hkids : ChildrenIn g node_scc marked.length lo.val hi.val)
    (hscc : node_scc.length = g.kinds.length)
    (hdag : dag_hashes.length = g.kinds.length) (hsc : sc.length = g.kinds.length)
    (hcache : cache.length = g.kinds.length)
    (hw : w.bytes_written.val + 32 * (hi.val - lo.val) ≤ U64.max)
    (hwe : we.val + (hi.val - lo.val) ≤ Usize.max)
    (henc : enc.val + unspent sc (shallowCost g) g.kinds.length ≤ U64.max) :
    cert.write_child_tags w g lo hi node_scc marked dag_hashes sc cache we enc ⦃ r =>
      r.1.bytes_written.val = w.bytes_written.val + 32 * (hi.val - lo.val) ∧ Grows sc r.2.1 ∧
      r.2.2.1.length = g.kinds.length ∧ r.2.2.2.1.val = we.val + (hi.val - lo.val) ∧
      r.2.2.2.2.val + unspent r.2.1 (shallowCost g) g.kinds.length ≤
        enc.val + unspent sc (shallowCost g) g.kinds.length ⦄ := by
  unfold cert.write_child_tags cert.write_child_tags_loop
  apply loop.spec_decr_nat
    (fun (s : framing.DigestWriter × Slice Bool × Slice (Std.Array Std.U8 32#usize) × Std.Usize ×
      Std.U64 × Std.Usize) => hi.val - s.2.2.2.2.2.val)
    (TagsWritten g w sc we enc lo.val hi.val)
  · rintro ⟨w1, sc1, cache1, we1, enc1, ei⟩ ⟨hlo, hhi, hw1, hgr, hcl1, hwe1, henc1⟩
    dsimp only at hlo hw1 hgr hcl1 hwe1 henc1 hhi ⊢
    unfold cert.write_child_tags_loop.body
    split
    · rename_i hlt
      have hlt' : ei.val < hi.val := by scalar_tac
      obtain ⟨hhe, hkid⟩ := hkids
      obtain ⟨hcn, hcm⟩ := hkid ei.val hlo hlt'
      step with Usize.add_spec as ⟨we2, hwe2⟩
      step with Slice.index_usize_spec as ⟨c, hc⟩
      simp only [lift, bind_ok]
      have hcv : (UScalar.cast .Usize c).val = at! g.edges ei.val := by
        rw [cast_u32_usize, hc, at!_eq _ _ (by omega)]
      have hsc1 : sc1.length = g.kinds.length := by rw [hgr.1, hsc]
      have hpre : enc1.val + unspent sc1 (shallowCost g) g.kinds.length ≤ U64.max := by omega
      step with shallow_node_tag_spec g hg _ (by rw [hcv]; exact hcn) node_scc marked dag_hashes
        sc1 cache1 enc1 hscc (by rw [hcv]; exact hcm) hdag hsc1 hcl1 hpre
        as ⟨tag, sc2, cache2, enc2, h1, h2, h3, h4⟩
      have hpw : w1.bytes_written.val + 32 ≤ U64.max := by
        have : 32 * (ei.val - lo.val) + 32 ≤ 32 * (hi.val - lo.val) := by omega
        omega
      step with write_hash32_spec as ⟨w2, hw2, hw2n⟩
      step with Usize.add_spec as ⟨ei1, hei1⟩
      refine ⟨⟨by omega, by omega, by rw [hw2n, hw1, hei1]; omega,
        hgr.trans ⟨by rw [h1, hsc1], fun v hv => (h3 v).mpr (Or.inr hv)⟩, h2, by omega,
        by omega⟩, by omega⟩
    · rename_i hge
      have hei : ei.val = hi.val := by scalar_tac
      simp only [WP.spec_ok]
      rw [← hei]
      exact ⟨hw1, hgr, hcl1, hwe1, henc1⟩
  · exact ⟨le_refl _, hlh, by simp, Grows.refl _, hcache, by simp, le_refl _⟩

/-- `write_hashes`' loop: the hashes before `s.2` written. -/
def HashesWritten (w0 : framing.DigestWriter) (len : ℕ) : framing.DigestWriter × Std.Usize → Prop
  | (w, i) => i.val ≤ len ∧ w.bytes_written.val = w0.bytes_written.val + 32 * i.val

/-- `write_hashes(w, hashes)`: each hash written, 32 bytes each. -/
@[step]
theorem write_hashes_spec (w : framing.DigestWriter) (hashes : Slice (Std.Array Std.U8 32#usize))
    (hw : w.bytes_written.val + 32 * hashes.length ≤ U64.max) :
    cert.write_hashes w hashes ⦃ w' =>
      w'.bytes_written.val = w.bytes_written.val + 32 * hashes.length ⦄ := by
  unfold cert.write_hashes cert.write_hashes_loop
  apply loop.spec_decr_nat (fun (s : framing.DigestWriter × Std.Usize) => hashes.length - s.2.val)
    (HashesWritten w hashes.length)
  · rintro ⟨w1, i⟩ ⟨hi, hw1⟩
    dsimp only at hi hw1 ⊢
    unfold cert.write_hashes_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : i.val < hashes.length := by simpa [Slice.len] using hlt
      step with Slice.index_usize_spec as ⟨a, ha⟩
      have hpw : w1.bytes_written.val + 32 ≤ U64.max := by
        have : 32 * i.val + 32 ≤ 32 * hashes.length := by omega
        omega
      step with write_hash32_spec as ⟨w2, hw2, hw2n⟩
      step with Usize.add_spec as ⟨i1, hi1⟩
      refine ⟨⟨by omega, by rw [hw2n, hw1, hi1]; omega⟩, by omega⟩
    · rename_i hge
      have : i.val = hashes.length := by simp only [Slice.len] at hge; scalar_tac
      simp only [WP.spec_ok]
      rw [hw1, this]
  · exact ⟨by simp, by simp⟩

/-- `is_unordered_kind(kind)`: an unordered set or map. -/
@[step]
theorem is_unordered_kind_spec (kind : Std.U8) :
    cert.is_unordered_kind kind ⦃ b =>
      b = true ↔ (kind = cert.KIND_UNORDERED_SET ∨ kind = cert.KIND_UNORDERED_MAP) ⦄ := by
  unfold cert.is_unordered_kind
  split <;> simp_all

end Rime.Canon
