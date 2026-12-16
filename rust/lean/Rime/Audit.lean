import Lean
import Rime.Facts.Wave
import Rime.Facts.Target
import Rime.Facts.Pricing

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

/-- What every function given a target reaches through its type: the catalog's maps and its
`Option<NonZeroU32>` multiprocessor count. -/
def targetTypes : List Name :=
  [`alloc.collections.btree.map.BTreeMap, `core.num.niche_types.NonZeroU32Inner,
    `core.num.nonzero.NonZero]

/-- The derived `Default`s of an architecture's records, which its accessor's model needs. -/
def inhabitedArchitecture : List Name :=
  [`instInhabitedArchitecture, `instInhabitedArchitecture.default, `instInhabitedArchitectureRates,
    `instInhabitedArchitectureRates.default, `instInhabitedIsaLegality,
    `instInhabitedIsaLegality.default]

/-- Reading a `NonZero<u32>` (`get`, through `ZeroablePrimitive`'s `Clone` of the niche). -/
def readsNonZeroU32 : List Name :=
  [`core.num.nonzero.NonZero, `core.num.niche_types.NonZeroU32Inner, `core.num.nonzero.NonZero.get,
    `core.num.niche_types.NonZeroU32Inner.Insts.CoreCloneClone.clone]

/-- A target's facts, each read through its uninterpreted accessor: `TargetSpec::<fact>` and the
`read` its model returns. -/
def reads (facts : List String) : List Name :=
  facts.flatMap fun f => [.str `catalog.TargetSpec f, .str (.str `catalog.TargetSpec f) "read"]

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
    domain := "every TargetSm" },
  { entry := `rime_facts.work.Chain.copied, proof := `Rime.Facts.copied_spec
    domain := "every chain" },
  { entry := `rime_facts.work.Chain.then, proof := `Rime.Facts.chain_then_spec
    domain := "every two chains" },
  { entry := `rime_facts.work.Chain.times, proof := `Rime.Facts.chain_times_spec
    domain := "every chain and count: f64" },
  { entry := `rime_facts.work.Chain.outlasts, proof := `Rime.Facts.outlasts_spec
    domain := "every two chains" },
  { entry := `rime_facts.work.kept_chains, proof := `Rime.Facts.kept_chains_spec
    domain := "every chains"
    trusts := [`alloc.vec.Vec.truncate] },
  { entry := `rime_facts.work.parallel_chains, proof := `Rime.Facts.parallel_chains_spec
    domain := "every left and right chains with left.len() + right.len() ≤ usize::MAX"
    trusts := [`alloc.vec.Vec.truncate] },
  { entry := `rime_facts.work.followed_chains, proof := `Rime.Facts.followed_chains_spec
    domain := "every first and then chains with first.len() * then.len() ≤ usize::MAX"
    trusts := [`alloc.vec.Vec.truncate] },
  { entry := `rime_facts.work.by_buffer_add, proof := `Rime.Facts.by_buffer_add_spec
    domain := "every left and right" },
  { entry := `rime_facts.work.Work.add_parallel, proof := `Rime.Facts.add_parallel_spec
    domain := "every two works with at most usize::MAX chains together"
    trusts := [`alloc.vec.Vec.truncate] },
  { entry := `rime_facts.work.Work.then, proof := `Rime.Facts.work_then_spec
    domain := "every two works whose chain counts multiply to at most usize::MAX"
    trusts := [`alloc.vec.Vec.truncate] },
  { entry := `rime_facts.work.Work.repeated, proof := `Rime.Facts.work_repeated_spec
    domain := "every work and count: f64" },
  { entry := `rime_facts.work.Work.issued, proof := `Rime.Facts.issued_spec
    domain := "every work" },
  { entry := `rime_facts.work.Work.scaled_per_program, proof := `Rime.Facts.scaled_per_program_spec
    domain := "every work and count: f64" },
  { entry := `rime_facts.work.most_works, proof := `Rime.Facts.most_works_spec
    domain := "every works with at most usize::MAX chains together"
    trusts := [`F64.Insts.CoreDefaultDefault.default,
      `alloc.vec.Vec.Insts.CoreDefaultDefault.default, `alloc.vec.Vec.truncate] },
  { entry := `rime_facts.work.rates, proof := `Rime.Facts.rates_spec
    domain := "every target and device: bool"
    trusts := targetTypes ++ inhabitedArchitecture ++ readsNonZeroU32 ++ reads ["architecture",
      "bf16_peak", "fp8_peak", "is_tpu", "l2_rate", "loaded_clock_hz", "memory_rate", "tensor_rate"]
      ++ [`F64.Insts.CoreConvertFromU32.from, `core.f64.F64.INFINITY, `core.option.Option.or] },
  { entry := `rime_facts.work.core_rates, proof := `Rime.Facts.core_rates_spec
    domain := "every target"
    trusts := targetTypes ++ inhabitedArchitecture ++ readsNonZeroU32 ++ reads ["architecture",
      "bf16_peak", "fp8_peak", "is_tpu", "l2_rate", "loaded_clock_hz", "memory_rate", "tensor_rate"]
      ++ [`F64.Insts.CoreConvertFromU32.from, `core.f64.F64.INFINITY, `core.option.Option.or] },
  { entry := `rime_facts.work.UnitSeconds.sum, proof := `Rime.Facts.unit_sum_spec
    domain := "every unit seconds" },
  { entry := `rime_facts.work.UnitSeconds.max_unit, proof := `Rime.Facts.max_unit_spec
    domain := "every unit seconds"
    trusts := [`core.f64.F64.NEG_INFINITY] },
  { entry := `rime_facts.work.units, proof := `Rime.Facts.units_spec
    domain := "every work and rates" },
  { entry := `rime_facts.work.latency_bound, proof := `Rime.Facts.latency_bound_spec
    domain := "every work, rates, target and held: f64"
    trusts := targetTypes ++ inhabitedArchitecture ++ reads ["architecture"] },
  { entry := `rime_facts.work.spanned, proof := `Rime.Facts.spanned_spec
    domain := "every work and latency: Option<f64>" },
  { entry := `rime_facts.work.step_latency, proof := `Rime.Facts.step_latency_spec
    domain := "every target and device: bool"
    trusts := targetTypes ++ reads ["kernel_step_seconds", "step_seconds"] },
  { entry := `rime_facts.work.chained, proof := `Rime.Facts.chained_spec
    domain := "every work and target"
    trusts := targetTypes ++ reads ["barrier_seconds", "copy_latency", "fence_latency",
      "kernel_step_seconds", "mma_latency", "product_latency", "store_latency",
      "store_reduce_latency"] },
  { entry := `rime_facts.work.path, proof := `Rime.Facts.path_spec
    domain := "every work and target"
    trusts := targetTypes ++ reads ["barrier_seconds", "copy_latency", "fence_latency",
      "kernel_step_seconds", "mma_latency", "product_latency", "step_seconds", "store_latency",
      "store_reduce_latency"] },
  { entry := `rime_facts.work.waited_whole, proof := `Rime.Facts.waited_whole_spec
    domain := "every work and target"
    trusts := targetTypes ++ reads ["copy_latency"] },
  { entry := `rime_facts.work.grouped, proof := `Rime.Facts.grouped_spec
    domain := "every unit seconds and target"
    trusts := targetTypes ++ inhabitedArchitecture ++ reads ["architecture", "is_tpu"] },
  { entry := `rime_facts.work.overlapped, proof := `Rime.Facts.overlapped_spec
    domain := "every unit seconds, target and waited: f64"
    trusts := targetTypes ++ inhabitedArchitecture ++ reads ["architecture", "is_tpu"] ++
      [`core.f64.F64.NEG_INFINITY] },
  { entry := `rime_facts.work.walked, proof := `Rime.Facts.walked_spec
    domain := "every work and target"
    trusts := targetTypes ++ inhabitedArchitecture ++ readsNonZeroU32 ++ reads ["architecture",
      "barrier_seconds", "bf16_peak", "copy_latency", "fence_latency", "fp8_peak", "is_tpu",
      "kernel_step_seconds", "l2_rate", "loaded_clock_hz", "memory_rate", "mma_latency",
      "product_latency", "step_seconds", "store_latency", "store_reduce_latency", "tensor_rate"] ++
      [`F64.Insts.CoreConvertFromU32.from, `core.f64.F64.INFINITY, `core.f64.F64.NEG_INFINITY,
      `core.option.Option.or] },
  { entry := `rime_facts.work.seconds, proof := `Rime.Facts.seconds_spec
    domain := "every work and target"
    trusts := targetTypes ++ inhabitedArchitecture ++ readsNonZeroU32 ++ reads ["architecture",
      "barrier_seconds", "bf16_peak", "copy_latency", "fence_latency", "fp8_peak", "is_tpu",
      "kernel_step_seconds", "l2_rate", "launch_seconds", "loaded_clock_hz", "memory_rate",
      "mma_latency", "product_latency", "step_seconds", "store_latency", "store_reduce_latency",
      "tensor_rate"] ++ [`F64.Insts.CoreConvertFromU32.from, `core.f64.F64.INFINITY,
      `core.f64.F64.NEG_INFINITY, `core.option.Option.or] },
  { entry := `rime_facts.work.sharing, proof := `Rime.Facts.sharing_spec
    domain := "every programs, resident: i64 and target whose multiprocessors are nonzero, as \
      NonZeroU32 makes them"
    trusts := readsNonZeroU64 ++ widensNonZeroU32 ++ targetTypes },
  { entry := `rime_facts.work.streamed, proof := `Rime.Facts.streamed_spec
    domain := "every bytes, bandwidth: f64, busiest: i64 and multiprocessors: NonZeroU32"
    trusts := readsNonZeroU32 ++ [`F64.Insts.CoreConvertFromU32.from] },
  { entry := `rime_facts.work.Serial.hidden, proof := `Rime.Facts.hidden_spec
    domain := "every serial schedule and tensor, issue: f64" },
  { entry := `rime_facts.work.launch_seconds, proof := `Rime.Facts.launch_seconds_spec
    domain := "every work, programs, resident: i64, warps: f64, serial schedule and target whose \
      multiprocessors are nonzero, as NonZeroU32 makes them"
    trusts := readsNonZeroU64 ++ atLeastOne ++ widensNonZeroU32 ++ targetTypes ++
      inhabitedArchitecture ++ readsNonZeroU32 ++ reads ["architecture", "barrier_seconds",
      "bf16_peak", "clocks", "copy_latency", "fence_latency", "fp8_peak", "is_tpu",
      "kernel_step_seconds", "l2_rate", "launch_seconds", "loaded_clock_hz", "memory_rate",
      "mma_latency", "product_latency", "step_seconds", "store_latency", "store_reduce_latency",
      "tensor_rate"] ++ [`F64.Insts.CoreConvertFromU32.from, `core.f64.F64.INFINITY,
      `core.f64.F64.NEG_INFINITY, `core.num.I64.saturating_mul,
      `core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_mul, `core.option.Option.or,
      `instInhabitedClocked, `instInhabitedClocked.default] },
  { entry := `rime_facts.work.FusedSchedule.pieces, proof := `Rime.Facts.fused_pieces_spec
    domain := "every fused schedule and work"
    trusts := targetTypes ++ inhabitedArchitecture ++ readsNonZeroU32 ++ reads ["architecture",
      "bf16_peak", "fixed_seconds", "fp8_peak", "is_tpu", "l2_rate", "loaded_clock_hz",
      "memory_rate", "tensor_rate"] ++ [`F64.Insts.CoreConvertFromU32.from, `core.f64.F64.INFINITY,
      `core.option.Option.or] },
  { entry := `rime_facts.work.FusedSchedule.spanned, proof := `Rime.Facts.fused_spanned_spec
    domain := "every fused schedule and work"
    trusts := targetTypes ++ reads ["kernel_step_seconds", "step_seconds"] },
  { entry := `rime_facts.work.FusedSchedule.price, proof := `Rime.Facts.fused_price_spec
    domain := "every fused schedule and work"
    trusts := targetTypes ++ inhabitedArchitecture ++ readsNonZeroU32 ++ reads ["architecture",
      "bf16_peak", "fixed_seconds", "fp8_peak", "is_tpu", "kernel_step_seconds", "l2_rate",
      "loaded_clock_hz", "memory_rate", "step_seconds", "tensor_rate"] ++
      [`F64.Insts.CoreConvertFromU32.from, `core.f64.F64.INFINITY, `core.option.Option.or] },
  { entry := `rime_facts.work.WalkSchedule.price, proof := `Rime.Facts.walk_price_spec
    domain := "every walk schedule and work"
    trusts := targetTypes ++ inhabitedArchitecture ++ readsNonZeroU32 ++ reads ["architecture",
      "barrier_seconds", "bf16_peak", "copy_latency", "fence_latency", "fp8_peak", "is_tpu",
      "kernel_step_seconds", "l2_rate", "loaded_clock_hz", "memory_rate", "mma_latency",
      "product_latency", "step_seconds", "store_latency", "store_reduce_latency", "tensor_rate"] ++
      [`F64.Insts.CoreConvertFromU32.from, `core.f64.F64.INFINITY, `core.f64.F64.NEG_INFINITY,
      `core.option.Option.or] },
  { entry := `rime_facts.work.cheaper_values, proof := `Rime.Facts.cheaper_values_spec
    domain := "every two values and their unpriced slices" }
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
