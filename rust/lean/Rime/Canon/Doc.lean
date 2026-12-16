import RimeCanon.Funs
import Rime.Canon.Hash
import Rime.Canon.Schema

/-!
# The cyclic document (`document_digest`, `cyclic_root_digest`)

The nodes that reach a cycle, numbered in preorder (`order`), are written once each: an ordinal,
kind, payload and its children (an unordered container's in the order cached for it), a child
reaching a cycle by its ordinal and any other by its bottom-up hash. Each node costs at most
`21 + payload + 33 · degree` bytes, one node and an edge a child; the document `36` bytes beside;
a cyclic root's digest `69`.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- The bytes a node's entry in the cyclic document encodes, at most. -/
def docBytes (g : cert.GraphView) (v : ℕ) : ℕ := 21 + payloadLen g v + 33 * degree g v

theorem domain_cyc_doc_length : cert.DOMAIN_CYC_DOC_V4.length = 20 := by
  simp [cert.DOMAIN_CYC_DOC_V4, Std.Array.to_slice, Slice.length]

theorem domain_cyc_doc_root_length : cert.DOMAIN_CYC_DOC_ROOT_V4.length = 25 := by
  simp [cert.DOMAIN_CYC_DOC_ROOT_V4, Std.Array.to_slice, Slice.length]

/-- `write_document_children`' loop: the children at `[from, ci)` written. -/
def KidsWritten (w0 : framing.DigestWriter) (we0 : Std.Usize) (lo hi : ℕ) :
    framing.DigestWriter × Std.Usize × Std.Usize → Prop
  | (w, we, ci) => lo ≤ ci.val ∧ ci.val ≤ hi ∧
    w.bytes_written.val ≤ w0.bytes_written.val + 33 * (ci.val - lo) ∧
    we.val = we0.val + (ci.val - lo)

/-- `write_document_children(w, children, from, to, …)` over children Tarjan reached: their count
and each one, at most `8 + 33` bytes a child and an edge each. -/
@[step]
theorem write_document_children_spec (g : cert.GraphView) (w : framing.DigestWriter)
    (children : Slice Std.U32) (lo hi : Std.Usize) (node_scc : Slice Std.U32)
    (marked : Slice Bool) (local_ord : Slice Std.U32)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (we : Std.Usize)
    (hlh : lo.val ≤ hi.val) (hhi : hi.val ≤ children.length)
    (hkids : ∀ ci, lo.val ≤ ci → ci < hi.val → at! children ci < g.kinds.length ∧
      at! node_scc (at! children ci) < marked.length)
    (hscc : node_scc.length = g.kinds.length) (hlo : local_ord.length = g.kinds.length)
    (hdag : dag_hashes.length = g.kinds.length)
    (hw : w.bytes_written.val + 8 + 33 * (hi.val - lo.val) ≤ U64.max)
    (hwe : we.val + (hi.val - lo.val) ≤ Usize.max) :
    cert.write_document_children w children lo hi node_scc marked local_ord dag_hashes we
      ⦃ w' we' => w'.bytes_written.val ≤ w.bytes_written.val + 8 + 33 * (hi.val - lo.val) ∧
        we'.val = we.val + (hi.val - lo.val) ⦄ := by
  unfold cert.write_document_children cert.write_document_children_loop
  step with Usize.sub_spec as ⟨d, hd⟩
  simp only [lift, bind_ok]
  have hd64 := cast_usize_u64 d
  have hpre : w.bytes_written.val + 8 ≤ U64.max := by omega
  step with write_u64_spec as ⟨w1, hw1, hw1n⟩
  apply loop.spec_decr_nat
    (fun (s : framing.DigestWriter × Std.Usize × Std.Usize) => hi.val - s.2.2.val)
    (KidsWritten w1 we lo.val hi.val)
  · rintro ⟨w2, we2, ci⟩ ⟨hlo, hci, hw2, hwe2⟩
    dsimp only at hlo hci hw2 hwe2 ⊢
    unfold cert.write_document_children_loop.body
    split
    · rename_i hlt
      have hlt' : ci.val < hi.val := by scalar_tac
      obtain ⟨hcn, hcm⟩ := hkids ci.val hlo hlt'
      step with Usize.add_spec as ⟨we3, hwe3⟩
      step with Slice.index_usize_spec as ⟨c, hc⟩
      simp only [lift, bind_ok]
      have hcv : (UScalar.cast .Usize c).val = at! children ci.val := by
        rw [cast_u32_usize, hc, at!_eq _ _ (by omega)]
      have hcS : (UScalar.cast .Usize c).val < node_scc.length := by rw [hcv, hscc]; exact hcn
      step with Slice.index_usize_spec as ⟨k, hk⟩
      have hkm : (UScalar.cast .Usize k).val < marked.length := by
        rw [cast_u32_usize, hk, at!_eq _ _ hcS, hcv]; exact hcm
      step with Slice.index_usize_spec as ⟨b, hb⟩
      have hroom : w2.bytes_written.val + 33 ≤ U64.max := by
        have : 33 * (ci.val - lo.val) + 33 ≤ 33 * (hi.val - lo.val) := by omega
        omega
      apply WP.spec_bind (Pₘ := fun (w' : framing.DigestWriter) =>
        w'.bytes_written.val ≤ w2.bytes_written.val + 33)
      · split
        · step with write_u8_spec as ⟨w3, hw3, hw3n⟩
          step with Slice.index_usize_spec as ⟨o, ho⟩
          step with write_u32_spec as ⟨w4, hw4, hw4n⟩
          omega
        · step with write_u8_spec as ⟨w3, hw3, hw3n⟩
          step with Slice.index_usize_spec as ⟨a, ha⟩
          step with write_hash32_spec as ⟨w4, hw4, hw4n⟩
          omega
      intro w3 hw3
      step with Usize.add_spec as ⟨ci1, hci1⟩
      refine ⟨⟨by omega, by omega, by rw [hci1]; omega, by omega⟩, by omega⟩
    · rename_i hge
      have : ci.val = hi.val := by scalar_tac
      simp only [WP.spec_ok]
      show w2.bytes_written.val ≤ _ ∧ we2.val = _
      rw [← this]
      exact ⟨by omega, hwe2⟩
  · exact ⟨le_refl _, hlh, by simp, by simp⟩

/-- What the document's nodes need: `order[k]` a node Tarjan reached, and an unordered
container's cached children as many as it has, each one of them. -/
def DocOk (g : cert.GraphView) (order : Slice Std.Usize)
    (cached : Slice (alloc.vec.Vec Std.U32)) (node_scc : Slice Std.U32) (count : ℕ) : Prop :=
  order.length ≤ cached.length ∧
  ∀ k < order.length, at! order k < g.kinds.length ∧ at! node_scc (at! order k) < count ∧
    ((g.kinds.val[at! order k]! = cert.KIND_UNORDERED_SET ∨
      g.kinds.val[at! order k]! = cert.KIND_UNORDERED_MAP) →
      (get! cached k).length = degree g (at! order k) ∧
      ∀ i < (get! cached k).length, ∃ e, at! g.edge_starts (at! order k) ≤ e ∧
        e < at! g.edge_ends (at! order k) ∧ ((get! cached k).val[i]!).val = at! g.edges e)

/-- `write_document`'s loop: the nodes before `ord` written. -/
def DocWritten (g : cert.GraphView) (order : Slice Std.Usize) (w0 : framing.DigestWriter)
    (wn0 we0 : Std.Usize) : framing.DigestWriter × Std.Usize × Std.Usize × Std.Usize → Prop
  | (w, wn, we, ord) => ord.val ≤ order.length ∧
    w.bytes_written.val ≤ w0.bytes_written.val +
      sumUpTo (fun k => docBytes g (at! order k)) ord.val ∧
    wn.val = wn0.val + ord.val ∧
    we.val = we0.val + sumUpTo (fun k => degree g (at! order k)) ord.val

/-- `write_document(w, g, order, cached, …)`: each node of the order written, at most `docBytes`
bytes, a node and its edges each. -/
@[step]
theorem write_document_spec (w : framing.DigestWriter) (g : cert.GraphView) (hg : ValidCsr g)
    (order : Slice Std.Usize) (cached : Slice (alloc.vec.Vec Std.U32)) (node_scc : Slice Std.U32)
    (marked : Slice Bool) (local_ord : Slice Std.U32)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (wn we : Std.Usize)
    (hdoc : DocOk g order cached node_scc marked.length) (hcl : Closed g node_scc marked.length)
    (hscc : node_scc.length = g.kinds.length) (hlo : local_ord.length = g.kinds.length)
    (hdag : dag_hashes.length = g.kinds.length)
    (hw : w.bytes_written.val + sumUpTo (fun k => docBytes g (at! order k)) order.length ≤ U64.max)
    (hwn : wn.val + order.length ≤ Usize.max)
    (hwe : we.val + sumUpTo (fun k => degree g (at! order k)) order.length ≤ Usize.max) :
    cert.write_document w g order cached node_scc marked local_ord dag_hashes wn we ⦃ r =>
      r.1.bytes_written.val ≤ w.bytes_written.val +
        sumUpTo (fun k => docBytes g (at! order k)) order.length ∧
      r.2.1.val = wn.val + order.length ∧
      r.2.2.val = we.val + sumUpTo (fun k => degree g (at! order k)) order.length ⦄ := by
  have hPS := hg.payload_starts
  have hPE := hg.payload_ends
  have hES := hg.edge_starts
  have hEE := hg.edge_ends
  unfold cert.write_document cert.write_document_loop
  apply loop.spec_decr_nat
    (fun (s : framing.DigestWriter × Std.Usize × Std.Usize × Std.Usize) =>
      order.length - s.2.2.2.val)
    (DocWritten g order w wn we)
  · rintro ⟨w1, wn1, we1, ord⟩ ⟨hord, hw1, hwn1, hwe1⟩
    dsimp only at hord hw1 hwn1 hwe1 ⊢
    unfold cert.write_document_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : ord.val < order.length := by simpa [Slice.len] using hlt
      obtain ⟨hcl0, hdk⟩ := hdoc
      obtain ⟨hun, hum, hkids⟩ := hdk ord.val hlt'
      have hok := hg.node _ hun
      have hsumB := sumUpTo_mono_right (fun k => docBytes g (at! order k))
        (show ord.val + 1 ≤ order.length by omega)
      have hsumE := sumUpTo_mono_right (fun k => degree g (at! order k))
        (show ord.val + 1 ≤ order.length by omega)
      rw [sumUpTo_succ] at hsumB hsumE
      step with Slice.index_usize_spec as ⟨u, hu_⟩
      have hu : u.val = at! order ord.val := by rw [hu_, at!_eq _ _ hlt']
      have hun' : u.val < g.kinds.length := by rw [hu]; exact hun
      rw [← hu] at hsumB hsumE
      have hdB : docBytes g u.val = 21 + payloadLen g u.val + 33 * degree g u.val := rfl
      step with Usize.add_spec as ⟨wn2, hwn2⟩
      simp only [lift, bind_ok]
      have hpre1 : w1.bytes_written.val + 4 ≤ U64.max := by omega
      step with write_u32_spec as ⟨w2, hw2, hw2n⟩
      step with Slice.index_usize_spec as ⟨kind, hkind⟩
      step with write_u8_spec as ⟨w3, hw3, hw3n⟩
      step with Slice.index_usize_spec as ⟨ps, hps_⟩
      step with Slice.index_usize_spec as ⟨pe, hpe_⟩
      have hps : ps.val = at! g.payload_starts u.val := by rw [hps_, at!_eq _ _ (by omega)]
      have hpe : pe.val = at! g.payload_ends u.val := by rw [hpe_, at!_eq _ _ (by omega)]
      have hpl : pe.val - ps.val = payloadLen g u.val := by rw [hps, hpe]; rfl
      have hpspe : ps.val ≤ pe.val := by rw [hps, hpe, hu]; exact hok.1
      have hpeb : pe.val ≤ g.payloads.length := by rw [hpe, hu]; exact hok.2.1
      have hpre2 : w3.bytes_written.val + 8 + (pe.val - ps.val) ≤ U64.max := by
        rw [hpl, hw3n, hw2n]; omega
      step with write_range_spec as ⟨w4, hw4, hw4n⟩
      step with is_unordered_kind_spec as ⟨b, hb⟩
      have hw4v : w4.bytes_written.val = w1.bytes_written.val + 13 + payloadLen g u.val := by
        rw [hw4n, hpl, hw3n, hw2n]
      -- the node's children, written
      apply WP.spec_bind (Pₘ := fun (r : framing.DigestWriter × Std.Usize) =>
        r.1.bytes_written.val ≤ w4.bytes_written.val + 8 + 33 * degree g u.val ∧
        r.2.val = we1.val + degree g u.val)
      · split
        · rename_i hbt
          have hkind' : kind = g.kinds.val[at! order ord.val]! := by
            rw [hkind, ← hu]; exact (getElem!_pos g.kinds.val u.val (by omega)).symm
          have hunord : (g.kinds.val[at! order ord.val]! = cert.KIND_UNORDERED_SET ∨
              g.kinds.val[at! order ord.val]! = cert.KIND_UNORDERED_MAP) := by
            rw [← hkind']; exact hb.mp hbt
          obtain ⟨hcl1, hcv⟩ := hkids hunord
          step with Slice.index_usize_spec as ⟨sorted, hsorted_⟩
          have hsorted : sorted = get! cached ord.val := by
            rw [hsorted_, get!_eq _ _ (by omega)]
          subst hsorted
          rw [← hu] at hcl1 hcv
          have hlenv : (alloc.vec.Vec.len (get! cached ord.val)).val = degree g u.val := by
            rw [alloc.vec.Vec.len_val]; exact hcl1
          have hk : ∀ ci, (0#usize : Std.Usize).val ≤ ci →
              ci < (alloc.vec.Vec.len (get! cached ord.val)).val →
              at! (alloc.vec.Vec.deref (get! cached ord.val)) ci < g.kinds.length ∧
              at! node_scc (at! (alloc.vec.Vec.deref (get! cached ord.val)) ci) <
                marked.length := by
            intro ci _ hci
            rw [hlenv, ← hcl1] at hci
            obtain ⟨e, h1, h2, h3⟩ := hcv ci hci
            simp only [at!, deref_val]
            rw [h3]
            exact ⟨hok.2.2.2.2 e (by rw [← hu]; exact h1) (by rw [← hu]; exact h2),
              hcl _ hun' (by rw [hu]; exact hum) e h1 h2⟩
          have hpre3 : w4.bytes_written.val + 8 +
              33 * ((alloc.vec.Vec.len (get! cached ord.val)).val - 0) ≤ U64.max := by
            rw [hlenv, hw4v]; omega
          have hpre4 : we1.val + ((alloc.vec.Vec.len (get! cached ord.val)).val - 0) ≤
              Usize.max := by
            rw [hlenv]; omega
          apply WP.spec_mono (write_document_children_spec g w4
            (alloc.vec.Vec.deref (get! cached ord.val)) 0#usize
            (alloc.vec.Vec.len (get! cached ord.val)) node_scc marked local_ord dag_hashes we1
            (by simp) (by rw [deref_length, hlenv, ← hcl1]) hk hscc hlo hdag
            (by simpa using hpre3) (by simpa using hpre4))
          rintro ⟨w5, we5⟩ ⟨hw5, hwe5⟩
          rw [hlenv] at hw5 hwe5
          exact ⟨by simpa using hw5, by simpa using hwe5⟩
        · step with Slice.index_usize_spec as ⟨es, hes_⟩
          step with Slice.index_usize_spec as ⟨ee, hee_⟩
          have hes : es.val = at! g.edge_starts u.val := by rw [hes_, at!_eq _ _ (by omega)]
          have hee : ee.val = at! g.edge_ends u.val := by rw [hee_, at!_eq _ _ (by omega)]
          have hokU := hg.node _ hun'
          have hdeg : ee.val - es.val = degree g u.val := by rw [hes, hee]; rfl
          have hk : ∀ ci, es.val ≤ ci → ci < ee.val → at! g.edges ci < g.kinds.length ∧
              at! node_scc (at! g.edges ci) < marked.length := fun ci h1 h2 =>
            ⟨hokU.2.2.2.2 ci (by rw [← hes]; exact h1) (by rw [← hee]; exact h2),
              hcl _ hun' (by rw [hu]; exact hum) ci (by rw [← hes]; exact h1)
                (by rw [← hee]; exact h2)⟩
          have hpre3 : w4.bytes_written.val + 8 + 33 * (ee.val - es.val) ≤ U64.max := by
            rw [hdeg, hw4v]; omega
          have hpre4 : we1.val + (ee.val - es.val) ≤ Usize.max := by
            rw [hdeg]; omega
          apply WP.spec_mono (write_document_children_spec g w4 g.edges es ee node_scc marked
            local_ord dag_hashes we1 (by rw [hes, hee]; exact hokU.2.2.1)
            (by rw [hee]; exact hokU.2.2.2.1) hk hscc hlo hdag hpre3 hpre4)
          rintro ⟨w5, we5⟩ ⟨hw5, hwe5⟩
          rw [hdeg] at hw5 hwe5
          exact ⟨hw5, hwe5⟩
      rintro ⟨w5, we5⟩ ⟨hw5, hwe5⟩
      dsimp only at hw5 hwe5 ⊢
      step with Usize.add_spec as ⟨ord1, hord1⟩
      refine ⟨⟨by omega, ?_, by omega, ?_⟩, by omega⟩
      · rw [hord1, sumUpTo_succ, ← hu]
        have : docBytes g u.val = 21 + payloadLen g u.val + 33 * degree g u.val := rfl
        omega
      · rw [hord1, sumUpTo_succ, ← hu]
        omega
    · rename_i hge
      have : ord.val = order.length := by simp only [Slice.len] at hge; scalar_tac
      simp only [WP.spec_ok]
      rw [← this]
      exact ⟨hw1, hwn1, hwe1⟩
  · exact ⟨by simp, by simp, by simp, by simp⟩

/-- `document_digest(g, order, cached, …)`: the document's digest and bytes, at most `36` beside
its nodes'. -/
@[step]
theorem document_digest_spec (g : cert.GraphView) (hg : ValidCsr g) (order : Slice Std.Usize)
    (cached : Slice (alloc.vec.Vec Std.U32)) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (local_ord : Slice Std.U32) (dag_hashes : Slice (Std.Array Std.U8 32#usize))
    (wn we : Std.Usize)
    (hdoc : DocOk g order cached node_scc marked.length) (hcl : Closed g node_scc marked.length)
    (hscc : node_scc.length = g.kinds.length) (hlo : local_ord.length = g.kinds.length)
    (hdag : dag_hashes.length = g.kinds.length)
    (hw : 36 + sumUpTo (fun k => docBytes g (at! order k)) order.length ≤ U64.max)
    (hwn : wn.val + order.length ≤ Usize.max)
    (hwe : we.val + sumUpTo (fun k => degree g (at! order k)) order.length ≤ Usize.max) :
    cert.document_digest g order cached node_scc marked local_ord dag_hashes wn we ⦃ r =>
      r.1.2.val ≤ 36 + sumUpTo (fun k => docBytes g (at! order k)) order.length ∧
      r.2.1.val = wn.val + order.length ∧
      r.2.2.val = we.val + sumUpTo (fun k => degree g (at! order k)) order.length ⦄ := by
  have hdl := domain_cyc_doc_length
  unfold cert.document_digest
  step with new_spec as ⟨w, hw0, hwn0⟩
  rw [hdl] at hwn0
  simp only [lift, bind_ok]
  have hl64 := cast_usize_u64 (Slice.len order)
  step with write_u64_spec as ⟨w1, hw1, hw1n⟩
  step with write_document_spec w1 g hg order cached node_scc marked local_ord dag_hashes wn we
    hdoc hcl hscc hlo hdag (by rw [hw1n, hwn0]; omega) hwn hwe as ⟨w2, wn2, we2, h1, h2, h3⟩
  step with finalize_spec as ⟨p, hh, hb⟩
  refine ⟨by rw [hb]; rw [hw1n, hwn0] at h1; omega, h2, h3⟩

/-- `cyclic_root_digest(doc, ordinal)`: the digest of the cyclic root schema (`rootBody`) after its
domain, 69 bytes. -/
@[step]
theorem cyclic_root_digest_spec (doc : Std.Array Std.U8 32#usize) (ordinal : Std.U32) :
    cert.cyclic_root_digest doc ordinal ⦃ h b => b.val = 69 ∧ ∃ w : framing.DigestWriter,
      h = blake3.digest w.hasher ∧ stream w = framed (cert.DOMAIN_CYC_DOC_ROOT_V4.val.map (·.val))
        (rootBody (doc.val.map (·.val)) ordinal.val) ⦄ := by
  have hdl := domain_cyc_doc_root_length
  unfold cert.cyclic_root_digest
  step with new_spec as ⟨w, hw0, hwn0⟩
  rw [hdl] at hwn0
  step with write_hash32_spec as ⟨w1, hw1, hw1n⟩
  step with write_u32_spec as ⟨w2, hw2, hw2n⟩
  step with finalize_spec as ⟨h, b, hh, hb⟩
  refine ⟨by rw [hb, hw2n, hw1n, hwn0], w2, hh, ?_⟩
  rw [hw2, hw1, hw0, framed, rootBody, List.append_assoc]

end Rime.Canon
