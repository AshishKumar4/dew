"""The slices of a stacked leaf an adapter trains whole (`dew.lora`, `LoRA.trained` naming a tensor a source
writes one slice of the leaf in: one expert of a bank, one shard of a table), the leaf frozen and never
written: a module holding such a leaf (`StackedLeaf`) hands its reader the slices beside it (`Kept`).

An expert layer multiplies by its bank with those rows set into it (`KeptSite.composed`), the bank a merge
writes, so its derivatives, its dropout and a recipe's scales and statistics are the merged layer's by
construction, at a copy of the bank a layer. A draw (a server's step, a generation: `moe.kept_apart`) takes
none of those, and there the copy was every token's: it projects its rows through the bank where it lies, as
without the adapter, and the rows routed to the kept experts once more through those experts' own matrices
(`beside_kept`), in the bank's rows' places before any combine. Each run is the layer's plain one: its
paired launch, its fused product, its routed vectors."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from dew import _cache
from dew.mesh import EXPERT_AXIS, LogicalAxes

from .expert_parameters import Layered
from .expert_routes import Gathered, _rows_at, _scattered
from .kernels import formats
from .kernels.combined import Combined


class Kept(NamedTuple):
    """A stacked leaf's slices an adapter trains whole: their `indices`, in order, and their `values`
    `[selected, ...]` in the leaf's dtype."""

    indices: tuple[int, ...]
    values: jax.Array


@runtime_checkable
class StackedLeaf(Protocol):
    """A module holding one leaf a source writes a slice of its leading axis at a time (`stacked`, with its
    logical axes: an expert bank's experts, a table's shards), whose reader takes the slices an adapter
    trains whole from `kept`: None where none does."""

    def stacked(self) -> tuple[jax.Array | formats.NvFp4 | Layered, LogicalAxes | None]: ...

    def kept(self) -> Kept | None: ...


def selected_axes(leaf: LogicalAxes) -> LogicalAxes:
    """The logical axes of the slices an adapter keeps of a leaf declared `leaf`: each slice the leaf's own,
    the slices a batch no mesh axis splits, so a device holding a share of the leaf's reads its own's."""
    return ('groups', *leaf[1:])


class KeptRows(NamedTuple):
    """The rows a dispatch routes to a layer's kept experts, sorted by expert: `rows`, each one's place among
    the dispatch's own (their count, past every one, for a place past the last), and `sizes`, each kept
    expert's count of them."""

    rows: jax.Array
    sizes: jax.Array

    def placed(self, out: jax.Array, own: jax.Array, scatter: jax.Array | None) -> jax.Array:
        """`out`, the banks' projection a row, with `own`, the kept experts' of `rows`, in those rows'
        places, each where `scatter` places the banks' (a permutation of its rows)."""
        count = out.shape[0]
        at = self.rows if scatter is None else jnp.where(
            self.rows < count, scatter[jnp.minimum(self.rows, count - 1)], count)
        return out.at[at].set(own, mode='drop')


@dataclasses.dataclass(frozen=True)
class KeptSite:
    """A layer's `experts`, of its `count`, an adapter trains whole in some projection, and each projection's
    own of them (`trained`), in order."""

    experts: tuple[int, ...]
    trained: tuple[tuple[int, ...], ...]
    count: int

    @classmethod
    def of(cls, kept: Sequence[Kept | None], count: int) -> KeptSite | None:
        """What a layer of `count` experts states of its projections' `kept`; None where none keeps any."""
        trained = tuple(() if own is None else own.indices for own in kept)
        experts = tuple(sorted({expert for own in trained for expert in own}))
        return cls(experts, trained, count) if experts else None

    @property
    def matrices(self) -> int:
        """How many of a dispatch's parameters, its last, are the adapter's own: a leaf each projection it
        trains some of."""
        return sum(map(bool, self.trained))

    def selected(self, leaf, own: int):
        """The kept experts' rows of `leaf` (a bank, in place in its stack or packed, or a factor), of whose
        experts the caller holds `own`: an exchange's device those it owns, another's any row, no row of the
        dispatch routed to it there."""
        local = (np.asarray(self.experts) if own == self.count else
                 jnp.clip(jnp.asarray(self.experts, jnp.int32) - self._first(own), 0, own - 1))
        if isinstance(leaf, Layered):
            return jax.tree.map(lambda stack: stack[leaf.layer, local], leaf.stack)
        return jax.tree.map(lambda stack: stack[local], leaf)

    def composed(self, banks: Sequence, matrices: Sequence[jax.Array], own: int) -> tuple:
        """Each projection's bank (of `own` experts) with the adapter's `matrices` its rows for the experts
        it trains, in the bank's dtype: the layer's whole bank, one read in place taken out of its stack."""
        def whole(bank, trained: tuple[int, ...], values: jax.Array | None):
            if isinstance(bank, Layered):
                bank = jax.tree.map(lambda stack: stack[bank.layer], bank.stack)
            if values is None:
                return bank
            local = jnp.asarray(trained, jnp.int32) - (0 if own == self.count else self._first(own))
            # An exchange's device sets the rows it owns: another's, before or past them, drop.
            return bank.at[jnp.where(local < 0, own, local)].set(values, mode='drop')

        return self._each(whole, banks, matrices)

    def banks(self, banks: Sequence, matrices: Sequence[jax.Array], own: int) -> tuple:
        """Each projection's matrices of `experts` in its bank's dtype: `matrices`, the adapter's own, and
        its bank's (of `own` experts) where the adapter trains none."""
        def alone(bank, trained: tuple[int, ...], values: jax.Array | None):
            if values is None or trained == self.experts:
                return self.selected(bank, own) if values is None else values
            return self.selected(bank, own).at[np.asarray([*map(self.experts.index, trained)])].set(values)

        return self._each(alone, banks, matrices)

    def _each(self, made: Callable, banks: Sequence, matrices: Sequence[jax.Array]) -> tuple:
        """`made` of each projection's bank, its trained experts and their matrices in the bank's dtype (None
        where it trains none), each of `matrices` its next such projection's."""
        held = iter(matrices)
        return tuple(made(bank, trained, next(held).astype(bank.dtype) if trained else None)
                     for bank, trained in zip(banks, self.trained, strict=True))

    def _first(self, own: int) -> jax.Array:
        """An exchange's device's first expert, of the `own` it holds."""
        return lax.axis_index(EXPERT_AXIS) * own

    def routed(self, sizes: jax.Array, count: int) -> KeptRows:
        """The rows of a dispatch's `count`, sorted by expert as `sizes` counts them, that are the kept
        experts': of an exchange's shard (`sizes` its own experts'), those it owns."""
        own = sizes.shape[0]
        first = 0 if own == self.count else self._first(own)
        local = jnp.asarray(self.experts, jnp.int32) - first
        held = jnp.clip(local, 0, own - 1)
        counts = jnp.where(local == held, sizes[held], 0)
        starts, ends = (jnp.cumsum(sizes) - sizes)[held], jnp.cumsum(counts)
        place = jnp.arange(count, dtype=jnp.int32)
        expert = jnp.searchsorted(ends, place, side='right', method='scan_unrolled')
        within = jnp.minimum(expert, len(self.experts) - 1)
        rows = jnp.where(expert < len(self.experts), place - (ends - counts)[within] + starts[within], count)
        return KeptRows(rows.astype(jnp.int32), counts)

    def routes(self, ids: jax.Array) -> tuple[jax.Array, jax.Array]:
        """The routes `ids` through the banks and through the kept experts' own matrices, each route a real
        expert's in one of the two and past its last in the other (a dropped route, in both)."""
        table = np.full((self.count + 1,), len(self.experts), np.int32)
        table[list(self.experts)] = np.arange(len(self.experts))
        own = jnp.asarray(table)[jnp.minimum(ids, self.count)]
        return jnp.where(own < len(self.experts), self.count, ids), own


def beside_kept(project: Callable, own_project: Callable, kept: KeptSite, kernels: int,
                tokens: jax.Array | Gathered | formats.MxFp8, sizes: jax.Array, ids: jax.Array,
                parameters: tuple) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """`project`'s projection of dispatched rows (`moe.Projected`) in a draw, those routed to the experts an
    adapter trains whole `own_project`'s through their own matrices, in their places before any combine
    (`Combined`). `parameters` are `project`'s, its first `kernels` its banks, then the adapter's matrices;
    `own_project` reads the kept experts' rows of each, a scalar as it is. A derivative taken within the draw
    (the dispatch's meaning, traced as no draw) is the composed bank's."""
    cut, own = len(parameters) - kept.matrices, sizes.shape[0]
    plain, matrices = parameters[:cut], parameters[cut:]
    if not _cache.EXPERT_WIRE.value:
        return project(tokens, sizes, ids, (*kept.composed(plain[:kernels], matrices, own), *plain[kernels:]))
    slots = tokens.slots if isinstance(tokens, Gathered) else None
    landed = None if isinstance(slots, Combined) else slots
    out, observed = project(tokens._replace(slots=landed) if isinstance(tokens, Gathered) else tokens,
                            sizes, ids, plain)
    rows = kept.routed(sizes, out.shape[0])
    selected = (*kept.banks(plain[:kernels], matrices, own),
                *(kept.selected(leaf, own) if leaf.ndim else leaf for leaf in plain[kernels:]))
    trained, _ = own_project(_rows_at(tokens, jnp.minimum(rows.rows, out.shape[0] - 1)), rows.sizes, ids,
                             selected)
    out = rows.placed(out, trained, landed)
    return _scattered(out, slots) if isinstance(slots, Combined) else out, observed


__all__ = ["Kept", "KeptRows", "KeptSite", "StackedLeaf", "beside_kept", "selected_axes"]
