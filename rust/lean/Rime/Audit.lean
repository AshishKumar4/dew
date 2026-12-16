import Lean
import Rime.Facts.Wave
import Rime.Facts.Target

/-!
# Rime's guarantees, and the audit every build runs over them

Each public guarantee names the extracted production function it covers, the theorem proving it, and
the external models it trusts: the handwritten definitions (`Generated/<Crate>/FunsExternal.lean`,
`TypesExternal.lean`) standing for the library functions and types Aeneas does not translate. The
build fails where a guarantee's theorem is missing, states nothing of its function, or rests on an
axiom other than Lean's own three; where an extracted crate declares an axiom (a body Aeneas could not
translate, or an external function assumed rather than defined); and where the external models a
function reaches through the extraction are not exactly the ones its guarantee trusts. Aeneas's own
library (`Aeneas.Std`) and the float model (`Rime.Float.Model`) are the translation's shared base,
trusted by every guarantee alike. A guarantee's `domain` says in words where its theorem holds; the
theorem's statement is what is checked.
-/

open Lean Elab Command

namespace Rime.Audit

structure Guarantee where
  /-- The extracted production function (its Lean name). -/
  entry : Name
  /-- The theorem. -/
  proof : Name
  /-- Where it holds, in words (the theorem states it). -/
  domain : String
  /-- The external models the function reaches. -/
  trusts : List Name := []

/-- The modules Aeneas extracts, which may declare no axiom. -/
def extracted : List Name := [`RimeFacts]

/-- The extracted crates' handwritten external models. -/
def externalModels : List Name := [`RimeFacts.FunsExternal, `RimeFacts.TypesExternal]

/-- Lean's own axioms: the only ones a guarantee may rest on. -/
def leanAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- `NonZero<u64>` and the niche behind it. -/
def nonZeroU64 : List Name := [`core.num.nonzero.NonZero, `core.num.niche_types.NonZeroU64Inner]

/-- Reading a `NonZero<u64>` (`get`, through `ZeroablePrimitive`'s `Clone` of the niche). -/
def readsNonZeroU64 : List Name :=
  nonZeroU64 ++ [`core.num.nonzero.NonZero.get, `core.num.niche_types.NonZeroU64Inner.Insts.CoreCloneClone.clone]

/-- `at_least_one`'s: `NonZero<u64>::MIN`, its `saturating_add` and `i64::unsigned_abs`. -/
def atLeastOne : List Name :=
  nonZeroU64 ++ [`core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN,
    `core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add, `core.num.I64.unsigned_abs]

/-- Widening a `NonZero<u32>` into a `NonZero<u64>`. -/
def widensNonZeroU32 : List Name :=
  [`core.num.niche_types.NonZeroU32Inner,
    `core.num.nonzero.NonZeroU64NonZeroU64Inner.Insts.CoreConvertFromNonZeroU32NonZeroU32Inner.from]

def guarantees : List Guarantee := [
  { entry := `rime_facts.work.spread, proof := `Rime.Facts.spread_spec
    domain := "every programs: i64 and over: NonZeroU64", trusts := readsNonZeroU64 },
  { entry := `rime_facts.work.at_least_one, proof := `Rime.Facts.at_least_one_spec
    domain := "every count: i64", trusts := atLeastOne },
  { entry := `rime_facts.work.wave, proof := `Rime.Facts.wave_spec
    domain := "every multiprocessors: Option<NonZeroU32> and resident: i64"
    trusts := atLeastOne ++ widensNonZeroU32 ++ [`core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_mul] },
  { entry := `rime_facts.work.busiest_programs, proof := `Rime.Facts.busiest_programs_spec
    domain := "every programs: i64, wave_size: NonZeroU64, multiprocessors: NonZeroU32"
    trusts := readsNonZeroU64 ++ widensNonZeroU32 ++ [`core.num.I64.saturating_mul, `core.num.I64.unsigned_abs] },
  { entry := `rime_facts.work.spans_price, proof := `Rime.Facts.spans_price_spec
    domain := "every blocks, programs: u64 and wave_size, count: NonZeroU64", trusts := readsNonZeroU64 },
  { entry := `rime_facts.work.waved_spans, proof := `Rime.Facts.waved_spans_spec
    domain := "every blocks, programs, fewest: u64 and wave_size: NonZeroU64"
    trusts := readsNonZeroU64 ++ [`core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN,
      `core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add] },
  { entry := `rime_facts.catalog.RegisterRaises.below, proof := `Rime.Facts.setmaxnreg_below_spec
    domain := "SETMAXNREG and every registers: i64" },
  { entry := `rime_facts.TargetSm.from_u16, proof := `Rime.Facts.from_u16_as_u16
    domain := "every TargetSm" },
  { entry := `rime_facts.TargetSm.from_u16, proof := `Rime.Facts.as_u16_from_u16
    domain := "every code: u16" },
  { entry := `rime_facts.TargetSm.elf_sm_number, proof := `Rime.Facts.elf_sm_number_spec
    domain := "every TargetSm" }
]

/-- The module that declares `n`, where it is an extracted one. -/
def extractedModule? (env : Environment) (n : Name) : Option Name := do
  let idx ← env.getModuleIdxFor? n
  let mod ← env.header.moduleNames[idx.toNat]?
  guard (extracted.any (·.isPrefixOf mod))
  pure mod

/-- The constants a declaration names: its type's, its value's, and an inductive's constructors. -/
def named (ci : ConstantInfo) : Array Name :=
  let inner := match ci with
    | .defnInfo v => v.value.getUsedConstants
    | .thmInfo v => v.value.getUsedConstants
    | .opaqueInfo v => v.value.getUsedConstants
    | .inductInfo v => v.ctors.toArray
    | _ => #[]
  ci.type.getUsedConstants ++ inner

/-- The external models `entry` reaches, following the extraction's own declarations only. -/
def reachedModels (env : Environment) (entry : Name) : NameSet := Id.run do
  let mut seen : NameSet := {}
  let mut reached : NameSet := {}
  let mut todo := #[entry]
  while h : 0 < todo.size do
    let n := todo[todo.size - 1]
    todo := todo.pop
    if seen.contains n then continue
    seen := seen.insert n
    let some mod := extractedModule? env n | continue
    if externalModels.contains mod && !n.isInternal then reached := reached.insert n
    if let some ci := env.find? n then todo := todo ++ named ci
  return reached

run_cmd do
  let env ← getEnv
  let mut failures : Array MessageData := #[]
  for (mod, data) in env.header.moduleNames.zip env.header.moduleData do
    if extracted.any (·.isPrefixOf mod) then
      for c in data.constants do
        if c matches .axiomInfo _ then
          failures := failures.push m!"{mod} declares the axiom {c.name}"
  for g in guarantees do
    let some (.thmInfo thm) := env.find? g.proof
      | failures := failures.push m!"{g.entry}: its guarantee's theorem {g.proof} does not exist"
    unless thm.type.getUsedConstants.contains g.entry do
      failures := failures.push m!"{g.entry}: {g.proof} states nothing of it"
    for a in ← collectAxioms g.proof do
      unless leanAxioms.contains a do
        failures := failures.push m!"{g.entry}: {g.proof} rests on the axiom {a}"
    let reached := reachedModels env g.entry
    let unlisted := reached.toList.filter (!g.trusts.contains ·)
    let unreached := g.trusts.filter (!reached.contains ·)
    unless unlisted.isEmpty && unreached.isEmpty do
      failures := failures.push m!"{g.entry}: reaches the external models {reached.toList}, but its \
        guarantee trusts {g.trusts} (unlisted {unlisted}, unreached {unreached})"
  unless failures.isEmpty do
    throwError MessageData.joinSep failures.toList "\n"
  logInfo m!"{guarantees.length} guarantees audited"

end Rime.Audit
