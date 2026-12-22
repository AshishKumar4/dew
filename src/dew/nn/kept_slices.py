"""The slices of a stacked leaf an adapter trains whole (`dew.lora`, `LoRA.trained` naming a tensor a source
writes one slice of the leaf in: one expert of a bank, one shard of a table), the leaf frozen and never
written: a module holding such a leaf (`StackedLeaf`) hands its reader the slices beside it (`Kept`).

An expert layer multiplies by its bank with those rows set into it (`KeptSite.composed`), the bank a merge
writes (`with_slices`), so its derivatives, its dropout and a recipe's scales and statistics are the merged
layer's by construction, at a copy of the bank a layer. A draw (a server's step, a generation:
`moe.kept_apart`) takes none of those, and there the copy was every token's: its rows part by their experts
before any product, those of the kept experts through those experts' own matrices and every other through the
bank where it lies (`beside_kept`), each row projected once, in its place before any combine. Each run is
the layer's plain one: its paired launch, its fused product, its recipe's, its routed vectors. An adapter
set's kept experts are each adapter's own (`expert_routes.Variants`), which no one bank holds: its rows
always part."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import NamedTuple, Protocol, Self, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np

from dew import _cache
from dew.mesh import LogicalAxes

from .expert_low_rank import LowRankSite
from .expert_parameters import Layered
from .expert_routes import Gathered, Groups, RowRun, _rows_at, _scattered
from .kernels import formats
from .kernels.combined import Combined


class Kept(NamedTuple):
    """A stacked leaf's slices an adapter trains whole: their `indices`, in order, and their `values`
    `[selected, ...]` as the adapter stores them (a trainer's master), each reader rounding them to the
    leaf's dtype where it reads them, as a merge holds them (`with_slices`; `moe.kept_apart`, a table's rows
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
    whole; a table's the table's own (`vocab` rows), which an optimizer steps and a gathered region reads
    as a lookup's table (`dew.optim`, `sharding.looked_up`). None where the leaf declares no axes."""

    def stacked(self) -> jax.Array | formats.NvFp4 | Layered: ...

    def slice_axes(self) -> LogicalAxes | None: ...

    def kept(self) -> Kept | None: ...


def with_slices(stack: jax.Array, rows, values: jax.Array) -> jax.Array:
    """`stack` with `values` its slices at `rows`, in its dtype, a row past its last set nowhere: a frozen
    leaf composed with the slices an adapter trains of it, as a layer multiplies by it and a merge writes
    it."""
    return stack.at[jnp.asarray(rows)].set(jnp.asarray(values, stack.dtype), mode='drop')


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

    def composed(self, banks: Sequence, matrices: Sequence[jax.Array], own: int) -> tuple:
        """Each projection's bank (of `own` experts) with the adapter's `matrices` its rows for the experts
        it trains: the layer's whole bank, one read in place taken out of its stack."""
        def whole(bank, trained: tuple[int, ...], values: jax.Array | None):
            if isinstance(bank, Layered):
                bank = jax.tree.map(lambda stack: stack[bank.layer], bank.stack)
            if values is None:
                return bank
            # An exchange's device sets the rows it owns: another's, before or past them, drop.
            local, here = Groups(trained, self.count).local(own)
            return with_slices(bank, jnp.where(here, local, own), values)

        return self._each(whole, banks, matrices)

    def banks(self, banks: Sequence, matrices: Sequence[jax.Array], own: int) -> tuple:
        """Each projection's matrices of `experts` in its bank's dtype: `matrices`, the adapter's own, and
        its bank's (of the caller's `own` groups' experts) where the adapter trains none."""
        def alone(bank, trained: tuple[int, ...], values: jax.Array | None):
            if values is not None and trained == self.experts:
                return values.astype(bank.dtype)
            frozen = self.selected(bank, own)
            return frozen if values is None else with_slices(
                frozen, np.asarray([*map(self.experts.index, trained)]), values)

        return self._each(alone, banks, matrices)

    def _each(self, made: Callable, banks: Sequence, matrices: Sequence[jax.Array]) -> tuple:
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


class KeepsExperts(Protocol):
    """An expert layer's projection (`moe.ExpertProjection`, `value_experts.ValueProjection`) as the runs of
    its rows read it: which of its banks hold a delayed-scaling history, each bank's update, and the
    projection of a dispatch of some groups alone (`alone`), its updates `updates`."""

    @property
    def delayed(self) -> tuple[bool, ...]: ...

    @property
    def updates(self) -> tuple[LowRankSite | None, ...]: ...

    @property
    def kept(self) -> KeptSite | None: ...

    def __call__(self, tokens, sizes: jax.Array, expert_ids: jax.Array, parameters: tuple
                 ) -> tuple[jax.Array, tuple[jax.Array, ...]]: ...

    def plain(self) -> Self: ...

    def alone(self, updates: tuple[LowRankSite | None, ...]) -> Self: ...


def beside_kept(project: KeepsExperts, kept: KeptSite, tokens: jax.Array | Gathered | formats.MxFp8,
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

    def projected(run: RowRun, through: KeepsExperts, held: tuple) -> tuple:
        at = run.order if landed is None else landed[run.order]
        out, observed = through(_rows_at(tokens, run.order, at), run.sizes, ids[run.order], held)
        return _scattered(out, at) if isinstance(tokens, formats.MxFp8) else out, observed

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


__all__ = ["Kept", "KeepsExperts", "KeptSite", "StackedLeaf", "beside_kept", "with_slices"]
