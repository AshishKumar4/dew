import Lean
import Rime.Facts.Wave
import Rime.Facts.Target

/-!
# Rime's guarantees, and the audit every build runs over them

Each public guarantee names the extracted production function it covers, the theorem proving it, the
domain it holds on and the assumptions it rests on beyond Lean's logic. The build fails where a
guarantee's theorem is missing, states nothing of its function, or rests on an axiom other than Lean's
own three, and where an extracted crate declares an axiom (a body Aeneas could not translate, or an
external function modelled by assumption rather than by definition).
-/

open Lean Elab Command

namespace Rime.Audit

structure Guarantee where
  /-- The extracted production function (its Lean name). -/
  entry : Name
  /-- The theorem. -/
  proof : Name
  /-- Where it holds. -/
  domain : String
  /-- What it assumes beyond Lean's logic: the models of external functions it calls. -/
  assumptions : List String := []

/-- The modules Aeneas extracts, which may declare no axiom. -/
def extracted : List Name := [`RimeFacts]

/-- Lean's own axioms: the only ones a guarantee may rest on. -/
def leanAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

def guarantees : List Guarantee := [
  { entry := `rime_facts.work.spread, proof := `Rime.Facts.spread_spec
    domain := "every programs: i64 and over: NonZeroU64"
    assumptions := ["NonZero<u64>::get returns a nonzero value (core's type invariant)"] },
  { entry := `rime_facts.work.at_least_one, proof := `Rime.Facts.at_least_one_spec
    domain := "every count: i64"
    assumptions := ["NonZero<u64> methods as core documents them"] },
  { entry := `rime_facts.work.wave, proof := `Rime.Facts.wave_spec
    domain := "every multiprocessors: Option<NonZeroU32> and resident: i64"
    assumptions := ["NonZero<u32>/NonZero<u64> methods as core documents them"] },
  { entry := `rime_facts.work.busiest_programs, proof := `Rime.Facts.busiest_programs_spec
    domain := "every programs: i64, wave_size: NonZeroU64, multiprocessors: NonZeroU32"
    assumptions := ["NonZero<u32>/NonZero<u64> methods as core documents them"] },
  { entry := `rime_facts.work.spans_price, proof := `Rime.Facts.spans_price_spec
    domain := "every blocks, programs: i64, wave_size: NonZeroU64 and count: NonZeroU64 up to i64::MAX"
    assumptions := ["NonZero<u64>::get returns a nonzero value (core's type invariant)"] },
  { entry := `rime_facts.work.waved_spans, proof := `Rime.Facts.waved_spans_spec
    domain := "every blocks, programs, fewest: i64 and wave_size: NonZeroU64"
    assumptions := ["NonZero<u64> methods as core documents them"] },
  { entry := `rime_facts.catalog.RegisterRaises.below, proof := `Rime.Facts.setmaxnreg_below_spec
    domain := "SETMAXNREG and every registers: i64" },
  { entry := `rime_facts.TargetSm.from_u16, proof := `Rime.Facts.from_u16_as_u16
    domain := "every TargetSm" },
  { entry := `rime_facts.TargetSm.from_u16, proof := `Rime.Facts.as_u16_from_u16
    domain := "every code: u16" },
  { entry := `rime_facts.TargetSm.elf_sm_number, proof := `Rime.Facts.elf_sm_number_spec
    domain := "every TargetSm" }
]

run_cmd do
  let env ← getEnv
  for (mod, data) in env.header.moduleNames.zip env.header.moduleData do
    if extracted.any (·.isPrefixOf mod) then
      for c in data.constants do
        if c matches .axiomInfo _ then
          throwError "{mod} declares the axiom {c.name}"
  for g in guarantees do
    let some (.thmInfo thm) := env.find? g.proof
      | throwError "{g.entry}: its guarantee's theorem {g.proof} does not exist"
    unless thm.type.getUsedConstants.contains g.entry do
      throwError "{g.entry}: {g.proof} states nothing of it"
    for a in ← collectAxioms g.proof do
      unless leanAxioms.contains a do
        throwError "{g.entry}: {g.proof} rests on the axiom {a}"
  logInfo m!"{guarantees.length} guarantees audited"

end Rime.Audit
