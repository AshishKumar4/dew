"""The slices of a stacked leaf an adapter trains whole (`dew.lora`, `LoRA.trained` naming a tensor a source
writes one slice of the leaf in: one expert of a bank, one shard of a table), the leaf frozen and never
written: a module holding such a leaf (`StackedLeaf`) hands its reader the slices beside it (`Kept`).

An expert layer multiplies by its bank with those rows set into it (`KeptSite.composed`), the bank a merge
writes (`with_slices`), so its derivatives, its dropout and a recipe's scales and statistics are the merged
layer's by construction, at a copy of the bank a layer. A draw (a server's step, a generation:
`BankReads`) takes none of those, and there the copy was every token's: its rows part by their experts
before any product, those of the kept experts through those experts' own matrices and every other through the
bank where it lies (`beside_kept`), each row projected once, in its place before any combine. Each run is
the layer's plain one: its paired launch, its fused product, its recipe's, its routed vectors. An adapter
set's kept experts are each adapter's own (`expert_routes.Variants`), which no one bank holds: its rows
always part."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, ClassVar, NamedTuple, Protocol, Self, overload, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import Dtype, PrecisionLike

from dew import _cache, quantization
from dew.mesh import LogicalAxes

from .copies import WideCopy
from .expert_low_rank import Factor, LowRank, LowRankSite
from .expert_parameters import Layered, recipe_takes_experts
from .expert_routes import Gathered, Groups, RowRun, Variants, _rows_at, _scattered
from .expert_rules import served_bank
from .kernels import formats, projections
from .kernels.combined import Combined
from .numerics import recipe_role

if TYPE_CHECKING:
    from qwix._src.core.qarray import HowToQuantize


class Kept(NamedTuple):
    """A stacked leaf's slices an adapter trains whole: their `indices`, in order, and their `values`
    `[selected, ...]` as the adapter stores them (a trainer's master), each reader rounding them to the
    leaf's dtype where it reads them, as a merge holds them (`with_slices`; `BankReads`, a table's rows
    once gathered), so their gradient sums at the master's width; an adapter set's of an expert bank, the
    groups of its dispatch each adapter trains (`expert_routes.Variants`)."""

    indices: tuple[int, ...]
    values: jax.Array


@runtime_checkable
class StackedLeaf(Protocol):
    """A module holding one leaf a source writes a slice of its leading axis at a time (`stacked`: an expert
    bank's experts, a table's shards), whose reader takes the slices an adapter trains whole from `kept`:
    None where none does. The slices' own leaf is declared over `slice_axes`, as its reader reads them: an
    expert bank's a batch of matrices no mesh axis splits (`groups`), which its dispatch reads each device
    whole; a table's laid as a table of their `count` shards is (`vocab` rows: on the shards where several,
    on one shard's rows where one), which an optimizer steps and a gathered region reads as a lookup's table
    (`dew.optim`, `sharding.looked_up`). None where the leaf declares no axes."""

    def stacked(self) -> jax.Array | formats.PackedBank | Layered: ...

    def slice_axes(self, count: int) -> LogicalAxes | None: ...

    def kept(self) -> Kept | None: ...


@runtime_checkable
class ExpertBank(StackedLeaf, Protocol):
    """A bank of one matrix an expert (`moe.ExpertLinear`), `[num_experts, in_features, features]` over its
    `kernel_axes`, as an adapter binds to it (`dew.lora`) and its layer's dispatch reads what the adapter adds
    (`BankReads`): its update (`low_rank`), each row's own adapter's over a set (`variants`), None where none
    does, and the experts it trains whole (`StackedLeaf`); `dispatch` its mixture's, which every leaf
    declared of its experts names (`sharding.ExpertBox`); its kernel stored quantized where it is declared, as
    a serving rule over its layer's products stores it (`served`, `expert_rules.served_bank`)."""

    num_experts: int
    in_features: int
    features: int
    kernel_axes: LogicalAxes | None
    dispatch: str

    def low_rank(self) -> LowRank | None: ...

    def variants(self) -> Variants | None: ...

    def served(self, kernel: jax.Array, how: HowToQuantize) -> quantization.Annotated: ...


@overload
def with_slices(stack: Factor, rows, values: Factor) -> jax.Array: ...


@overload
def with_slices(stack: quantization.Annotated, rows, values: Factor) -> quantization.Annotated: ...


def with_slices(stack, rows, values):
    """`stack` with `values` its slices at `rows`, in its dtype, a row past its last set nowhere: a frozen
    leaf composed with the slices an adapter trains of it, as a layer multiplies by it and a merge writes
    it. A bank stored quantized (a served one, `quantization.Annotated`) takes them as it holds its own
    (`held_like`), its codes and scales set at `rows`: the composed bank quantized whole, each expert's matrix
    by its own columns (row 21803: its slices were set into its annotation as into an array), a host's
    codes and scales too (row 21834: `quantize_for_serving` over host arrays)."""
    updates = values.read_wide() if isinstance(values, WideCopy) else values
    at = jnp.asarray(rows)
    if isinstance(stack, quantization.Annotated):
        return jax.tree.map(lambda base, new: jnp.asarray(base).at[at].set(new, mode='drop'), stack,
                            held_like(updates, stack))
    base = stack.read_wide() if isinstance(stack, WideCopy) else stack
    return jnp.asarray(base).at[at].set(jnp.asarray(updates, base.dtype), mode='drop')


def held_like(values: Factor, bank) -> jax.Array | quantization.Annotated:
    """`values`, matrices of some of `bank`'s experts, as `bank` holds its own (a read of a stack at its
    layer, `Layered`, as its stack does): quantized by its own recipe where it is stored quantized
    (`quantization.quantized_like`), else in its dtype."""
    held = bank.stack if isinstance(bank, Layered) else bank
    wide = jnp.asarray(values.read_wide() if isinstance(values, WideCopy) else values)
    if isinstance(held, quantization.Annotated):
        return quantization.quantized_like(wide, held)
    return wide.astype(held.dtype)


@dataclasses.dataclass(frozen=True)
class KeptSite:
    """A layer's `experts`, of its `count`, an adapter trains whole in some projection, and each projection's
    own of them (`trained`), in order; over an adapter set, whose dispatch counts each expert's `variants`
    apart (`expert_routes.Variants`), the groups each adapter trains, of its `count`."""

    experts: tuple[int, ...]
    trained: tuple[tuple[int, ...], ...]
    count: int
    variants: int = 1

    @classmethod
    def of(cls, kept: Sequence[Kept | None], count: int, variants: int = 1) -> KeptSite | None:
        """What a layer of `count` experts states of its projections' `kept`; None where none keeps any."""
        trained = tuple(() if own is None else own.indices for own in kept)
        experts = tuple(sorted({expert for own in trained for expert in own}))
        return cls(experts, trained, count * variants, variants) if experts else None

    @property
    def groups(self) -> Groups:
        """The dispatch's groups the adapter's own matrices take."""
        return Groups(self.experts, self.count)

    @property
    def matrices(self) -> int:
        """How many of a dispatch's parameters, its last, are the adapter's own: a leaf each projection it
        trains some of."""
        return sum(map(bool, self.trained))

    def selected(self, bank, own: int):
        """The kept groups' matrices of `bank` (in place in its stack or packed), of whose dispatch the
        caller holds `own` groups: an exchange's device those it owns, another's any matrix, no row of the
        dispatch routed to it there."""
        local = (np.asarray(self.experts) if own == self.count else self.groups.local(own)[0])
        expert = local // self.variants
        if isinstance(bank, Layered):
            return jax.tree.map(lambda stack: stack[bank.layer, expert], bank.stack)
        return jax.tree.map(lambda stack: stack[expert], bank)

    def composed(self, banks: Sequence, matrices: Sequence[Factor], own: int) -> tuple:
        """Each projection's bank (of `own` experts) with the adapter's `matrices` its rows for the experts
        it trains: the layer's whole bank, one read in place taken out of its stack."""
        def whole(bank, trained: tuple[int, ...], values: Factor | None):
            if isinstance(bank, Layered):
                bank = jax.tree.map(lambda stack: stack[bank.layer], bank.stack)
            if values is None:
                return bank
            # An exchange's device sets the rows it owns: another's, before or past them, drop.
            local, here = Groups(trained, self.count).local(own)
            return with_slices(bank, jnp.where(here, local, own), values)

        return self._each(whole, banks, matrices)

    def banks(self, banks: Sequence, matrices: Sequence[Factor], own: int) -> tuple:
        """Each projection's matrices of `experts` in its bank's dtype: `matrices`, the adapter's own, and
        its bank's (of the caller's `own` groups' experts) where the adapter trains none."""
        def alone(bank, trained: tuple[int, ...], values: Factor | None):
            if values is not None and trained == self.experts:
                return held_like(values, bank)
            frozen = self.selected(bank, own)
            return frozen if values is None else with_slices(
                frozen, np.asarray([*map(self.experts.index, trained)]), values)

        return self._each(alone, banks, matrices)

    def variant_banks(self, banks: Sequence, matrices: Sequence[Factor], own: int, variant: int) -> tuple:
        """Each projection's bank (of the caller's `own` groups' experts) as an adapter set's `variant` holds
        it: the rows of the experts that adapter trains its own matrices, in its bank's dtype, the bank's
        every other row, each adapter's bank whole as a merge of it alone writes it."""
        def held(bank, trained: tuple[int, ...], values: Factor | None):
            if isinstance(bank, Layered):
                bank = jax.tree.map(lambda stack: stack[bank.layer], bank.stack)
            mine = [index for index, group in enumerate(trained) if group % self.variants == variant]
            if values is None or not mine:
                return bank
            # An exchange's device sets the rows of the experts it owns: another's, before or past them, drop.
            local, here = Groups(tuple(trained[index] for index in mine), self.count).local(own)
            return with_slices(bank, jnp.where(here, local // self.variants, own), values[np.asarray(mine)])

        return self._each(held, banks, matrices)

    def _each(self, made: Callable, banks: Sequence, matrices: Sequence[Factor]) -> tuple:
        """`made` of each projection's bank, its trained experts and their matrices (None where it trains
        none), each of `matrices` its next such projection's."""
        held = iter(matrices)
        return tuple(made(bank, trained, next(held) if trained else None)
                     for bank, trained in zip(banks, self.trained, strict=True))

    def routes(self, ids: jax.Array) -> tuple[jax.Array, jax.Array]:
        """The routes `ids` through the banks, each its expert's, and through the kept groups' own matrices,
        each route a real matrix's in one of the two and past its last in the other (a dropped route, in
        both)."""
        table = np.full((self.count + 1,), len(self.experts), np.int32)
        table[list(self.experts)] = np.arange(len(self.experts))
        own = jnp.asarray(table)[jnp.minimum(ids, self.count)]
        return (jnp.where(own < len(self.experts), self.count, ids) // self.variants), own


@dataclasses.dataclass(frozen=True)
class BankProjection:
    """An expert layer's projection of its dispatched rows (`moe.expert_dispatch`'s `project`), as a record of
    what it reads: its grouped products' implementation and precision, the compute dtype, and which of its
    banks hold a delayed-scaling NVFP4 history (`ExpertLinear.history`, row 12721), whose tensor scales the
    parameters it is handed hold after its banks. A record is its program's statement, so the dispatch's span
    (`_stored_primal`) keys every layer's alike; a method of the layer bound to its variables stated none, and
    each call, derivative, rung and plan traced every expert layer afresh (row 16953)."""

    implementation: str
    precision: PrecisionLike
    dtype: Dtype
    delayed: tuple[bool, ...]
    updates: tuple[LowRankSite | None, ...] = ()
    """Each bank's adapter update (`ExpertLinear.low_rank`), its factors past the scales; () for none
    (`stated_updates`)."""
    kept: KeptSite | None = None
    """The experts an adapter trains whole (`ExpertLinear.kept`), their matrices last."""
    variants: int = 1
    """The groups an expert its dispatch counts: an adapter set's, one an adapter (`Variants`)."""
    accepts_mxfp8: ClassVar[bool] = True
    accepts_wide_copy: ClassVar[bool] = True

    def __call__(self, tokens, sizes: jax.Array, expert_ids: jax.Array, parameters: tuple
                 ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        raise NotImplementedError

    def plain(self) -> Self:
        """The projection of rows no adapter's own experts take (`beside_kept`)."""
        return dataclasses.replace(self, kept=None)

    def alone(self, updates: tuple[LowRankSite | None, ...]) -> Self:
        """The projection of rows an adapter's own experts take, a matrix a group in the layer's own layout,
        with those groups' `updates`."""
        return dataclasses.replace(self, kept=None, variants=1, updates=stated_updates(updates))


def beside_kept(project: BankProjection, kept: KeptSite, tokens: jax.Array | Gathered | formats.MxFp8,
                sizes: jax.Array, ids: jax.Array, parameters: tuple
                ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """`project`'s projection of dispatched rows (`moe.Projected`) in a draw or over an adapter set: those
    routed to the groups an adapter trains whole through their own matrices, every other through the banks,
    each row by one run (`Groups.parted`), landed where it stands and zero in the other's, the two summed
    before any combine (`Combined`). `parameters` are `project`'s, its banks, its scales and its updates'
    leaves, then the adapter's matrices. A derivative taken within a draw (the dispatch's meaning, traced as
    no draw) is the composed bank's."""
    kernels, cut, own = len(project.delayed), len(parameters) - kept.matrices, sizes.shape[0]
    banks, rest, matrices = parameters[:kernels], parameters[kernels:cut], parameters[cut:]
    plain = project.plain()
    if kept.variants == 1 and not _cache.EXPERT_WIRE.value:
        return plain(tokens, sizes, ids, (*kept.composed(banks, matrices, own), *rest))
    slots = tokens.slots if isinstance(tokens, Gathered) else None
    landed = None if isinstance(slots, Combined) else slots

    def projected(run: RowRun, through: BankProjection, held: tuple) -> tuple:
        at = run.order if landed is None else landed[run.order]
        out, observed = through(_rows_at(tokens, run.order, at), run.sizes, ids[run.order], held)
        return _scattered(out, at) if isinstance(tokens, formats.MxFp8) else out, observed

    if kept.variants > 1 and any(_scaled_whole(bank.stack if isinstance(bank, Layered) else bank)
                                 for bank in banks):
        # A recipe scaling a bank and its rows as one tensor each (`_scaled_whole`): each adapter's rows run
        # by its own bank, its experts' matrices in their places, under that bank's scale and its rows' own,
        # as it serves alone (row 19395: the bank's run and the kept experts' each took a scale of its own,
        # every adapter's rows the same).
        def run(variant: int) -> tuple:
            # A variant's rows, counted as the dispatch counts its groups, every other variant's empty.
            others = Groups(tuple(group for group in range(kept.count) if group % kept.variants != variant),
                            kept.count)
            return projected(others.parted(sizes, ids.shape[0])[0], plain,
                             (*kept.variant_banks(banks, matrices, own, variant), *rest))

        def added(variant: int, held: tuple) -> tuple:
            out, observed = run(variant)
            return held[0] + out, tuple(map(jnp.maximum, held[1], observed))

        # Only a variant some of this call's rows route to runs (a request's adapter alone, not every adapter
        # the set loads), by the call's own rows: a variant's product takes no collective, its scales its
        # rows' and its bank's, so no device need take the branch another does.
        routed = (sizes.reshape(-1, kept.variants) > 0).any(0)
        held = jax.tree.map(lambda shape: jnp.zeros(shape.shape, shape.dtype), jax.eval_shape(lambda: run(0)))
        for variant in range(kept.variants):
            held = jax.lax.cond(routed[variant], functools.partial(added, variant), lambda held: held, held)
        out, observed = held
        return _scattered(out, slots) if isinstance(slots, Combined) else out, observed

    scales, factors = rest[:sum(project.delayed)], iter(rest[sum(project.delayed):])
    updates = [None if site is None else site.bound(factors) for site in project.updates]
    among = [None if update is None else update.among(kept.groups, own) for update in updates]
    others, theirs = kept.groups.parted(sizes, ids.shape[0])
    out, observed = projected(others, plain, (*banks, *rest))
    trained, noted = projected(
        theirs, project.alone(tuple(None if update is None else update.site for update in among)),
        (*kept.banks(banks, matrices, own), *scales,
         *(leaf for update in among if update is not None for leaf in update.leaves())))
    out = out + trained
    return (_scattered(out, slots) if isinstance(slots, Combined) else out,
            tuple(map(jnp.maximum, observed, noted)))


def _kept_apart(kernels: tuple, kept: tuple[Kept | None, ...], updates: Iterable[LowRank | None],
               count: int, variants: int = 1) -> tuple[tuple, tuple[Kept | None, ...]]:
    """An expert layer's banks (`count` experts') and those of the experts an adapter trains whole (`kept`, a
    projection each, rounded to its bank's dtype as a merge holds them) that run apart from them
    (`beside_kept`): in a draw, whose bits are the composed bank's where no recipe scales a bank
    and its rows as one tensor (`_scaled_whole`; a block's scales are its own expert's) and no update drops
    its rows; and an adapter set's (`variants`), whose adapters' own experts no one bank holds. Anywhere else
    none does, the banks holding them (`KeptSite.composed`). A bank stored quantized takes them as it holds
    its own where it reads them (`held_like`), their values kept as the adapter stores them until then."""
    banks = [kernel.stack if isinstance(kernel, Layered) else kernel for kernel in kernels]
    kept = tuple(own if own is None or isinstance(bank, quantization.Annotated)
                 else own._replace(values=own.values.astype(bank.dtype))
                 for own, bank in zip(kept, banks, strict=True))
    site = KeptSite.of(kept, count, variants)
    if site is None or variants > 1 or (_cache.EXPERT_WIRE.value and not any(map(_scaled_whole, banks))
                                        and all(update is None or update.key is None for update in updates)):
        return kernels, kept
    return site.composed(kernels, [own.values for own in kept if own is not None], count), (None,) * len(kept)


def stated_updates(sites: tuple[LowRankSite | None, ...]) -> tuple[LowRankSite | None, ...]:
    """A projection's record of its banks' update `sites` (`moe.ExpertProjection.updates`,
    `value_experts.ValueProjection.updates`): () where no bank has one, so its fused paths read it as none."""
    return sites if any(site is not None for site in sites) else ()


def _scaled_whole(matrix: Factor | formats.PackedBank) -> bool:
    """Whether the run's recipe takes experts of `matrix`'s widths under one scale a tensor
    (`projections.Recipe.tensor_scaled`: NVFP4's), which every expert's values and every row's share."""
    held = recipe_role()
    return (held is not None and projections.RECIPES[held[0].recipe].tensor_scaled
            and recipe_takes_experts(matrix))


def bank_variants(banks: Iterable[ExpertBank]) -> Variants | None:
    """The adapters a layer's rows run under, of an adapter set over any of its `banks`; None for none."""
    return next((found for bank in banks if (found := bank.variants()) is not None), None)


@dataclasses.dataclass(frozen=True)
class BankReads:
    """What an expert layer's dispatch reads of its banks (`ExpertBank`, its projections in order) past
    their kernels, `ExpertMLP`'s and `value_experts.RoutedValues`' one wiring of them: the `kernels` as it
    reads them (`_kept_apart`), each bank's adapter update (`ExpertLinear.low_rank`), the experts an adapter
    trains whole that run apart (`ExpertLinear.kept`) over their axes (`ExpertLinear.slice_axes`), and the
    adapters its rows run under (`ExpertLinear.variants`), of a layer of `count` experts."""

    kernels: tuple
    updates: tuple[LowRank | None, ...]
    kept: tuple[Kept | None, ...]
    slice_axes: tuple[LogicalAxes | None, ...]
    variants: Variants | None
    count: int

    @classmethod
    def of(cls, banks: Sequence[ExpertBank], kernels: tuple, count: int) -> Self:
        """The reads of `banks`, `kernels` their kernels as the layer hands them to its dispatch, each stored
        quantized where a serving rule over the layer's products quantizes them (`expert_rules.served_bank`,
        row 21493), read here, in the layer calling them."""
        kernels = tuple(served_bank(kernel, bank.served) for bank, kernel in zip(banks, kernels, strict=True))
        updates = tuple(bank.low_rank() for bank in banks)
        variants = bank_variants(banks)
        kernels, kept = _kept_apart(kernels, tuple(bank.kept() for bank in banks), updates, count,
                                   1 if variants is None else variants.count)
        axes = tuple(bank.slice_axes(0 if own is None else len(own.indices))
                     for bank, own in zip(banks, kept, strict=True))
        return cls(kernels, updates, kept, axes, variants, count)

    @property
    def each(self) -> int:
        """The groups an expert its dispatch counts: an adapter set's, one an adapter (`Variants`)."""
        return 1 if self.variants is None else self.variants.count

    @property
    def sites(self) -> tuple[LowRankSite | None, ...]:
        """The projection's record of the updates (`stated_updates`)."""
        return stated_updates(tuple(None if update is None else update.site for update in self.updates))

    @property
    def site(self) -> KeptSite | None:
        """The experts kept apart and each projection's own of them (`KeptSite.of`); None for none."""
        return KeptSite.of(self.kept, self.count, self.each)

    def leaves(self) -> tuple[Factor, ...]:
        """The dispatch's parameters after the kernels and their scales: each update's factors, then the kept
        experts' matrices."""
        return (*(leaf for update in self.updates if update is not None for leaf in update.leaves()),
                *(own.values for own in self.kept if own is not None))

    def axes(self, banks: Sequence[LogicalAxes]) -> tuple[LogicalAxes, ...]:
        """`leaves`' logical axes, `banks` each bank's kernel's; a kept matrix of a bank naming none whole."""
        return (*(axes for update, bank in zip(self.updates, banks, strict=True) if update is not None
                  for axes in update.axes(bank)),
                *(axes or () for own, axes in zip(self.kept, self.slice_axes, strict=True)
                  if own is not None))


__all__ = ["BankProjection", "BankReads", "ExpertBank", "Kept", "KeptSite", "StackedLeaf", "beside_kept",
           "stated_updates", "with_slices"]
