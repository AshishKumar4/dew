-- The models of the external types `rime_facts`'s extracted chain names (TypesExternal.template).
module
public import Aeneas
public import Rime.Float.Model
@[expose] public section
open Aeneas Aeneas.Std Result

/-- `core::num::NonZero<T>`: a value of `T`. That it is nonzero is the core library's type invariant,
which theorems take as a hypothesis on the values they are given. -/
abbrev core.num.nonzero.NonZero (T : Type) (_Inner : Type) : Type := T

/-- The niches behind `NonZero<u32>` and `NonZero<u64>`, which no extracted code inspects. -/
abbrev core.num.niche_types.NonZeroU32Inner : Type := Unit
abbrev core.num.niche_types.NonZeroU64Inner : Type := Unit

/-- `BTreeMap<K, V>`: its entries in key order. The target facts' tables are maps, which only
`TargetSpec`'s accessors read (`FunsExternal.lean`): no extracted code inspects one. -/
abbrev alloc.collections.btree.map.BTreeMap (K : Type) (V : Type) (_A : Type) : Type := List (K × V)
