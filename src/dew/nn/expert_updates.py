"""An adapter's updates of an expert bank's grouped products (`dew.lora` over an `ExpertLinear`), each joined
to the rows the layer's dispatch hands its experts, the bank read where it lies and never written.

A low-rank update (`LowRank`): an expert layer's projection through its bank `W` `[experts, in, out]` adds,
for each row its dispatch hands an expert `e`, `scale * (x A[e]) B[e]` with `A` `[experts, in, r]` and `B`
`[experts, r, out]`: each expert its own LoRA, as PEFT adapts each expert's own linear layer, run as two more
grouped products of the dispatch's own rows and group sizes, so the update reads no expert's factors for
another's rows and moves over an expert mesh as the bank does (each factor split over the experts' axis,
`sharding.factor_axes`).
Its input's dropout, where the branch draws one in a training forward, is each row's own: one key a call,
held whole in the dispatch's parameters beside the factors, which each device's local product folds by its
place over the dispatch's manual axes, so every device draws its own rows' masks.

Experts trained whole (`Kept`): the rows the dispatch routes to them go through their own matrices, one more
grouped product over those rows alone, in place of the bank's product of them. So no bank is copied to hold
them: a stack is still read in place a layer at a time (`expert_parameters.Layered`), and a gate's and an
up's products still pair."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from dew.mesh import EXPERT_AXIS, LogicalAxes
from dew.nn.dropout import kept
from dew.nn.sharding import LOW_RANK_FACTORS, factor_axes

type Product = Callable[..., jax.Array]
"""The dispatch's grouped product of rows through a bank, `product(rows, bank, scatter=None)`: the rows its
group sizes count each expert's, each output row at its slot where `scatter` is given."""


@dataclasses.dataclass(frozen=True)
class LowRankSite:
    """What an expert projection states of the update an adapter adds to it, its program's own: the update's
    scale and the dropout rate of its input (zero, none drawn)."""

    scale: float
    rate: float = 0.0

    def bound(self, held: Iterator[jax.Array]) -> LowRank:
        """The update over its next leaves of the dispatch's parameters (`LowRank.leaves`)."""
        a, b = next(held), next(held)
        return LowRank(self, a, b, next(held) if self.rate else None)


@dataclasses.dataclass(frozen=True)
class LowRank:
    """One expert projection's update (`ExpertLinear.updates`): each expert's factors `a` and `b` at
    `site`'s scale, its input dropped at its rate from `key` (a typed key, the call's) where given."""

    site: LowRankSite
    a: jax.Array
    b: jax.Array
    key: jax.Array | None = None

    def leaves(self) -> tuple[jax.Array, ...]:
        """What the dispatch carries of it among its parameters, in `LowRankSite.bound`'s order."""
        return (self.a, self.b) if self.key is None else (self.a, self.b, self.key)

    def axes(self, kernel: LogicalAxes | None) -> tuple[LogicalAxes, ...]:
        """Each of `leaves`' logical axes under a bank declared `kernel`: each factor the bank's on its side
        of the rank (`factor_axes`), the key whole."""
        a, b = (factor_axes(kernel or (), factor, 3, batch=1) or () for factor in LOW_RANK_FACTORS)
        return (a, b) if self.key is None else (a, b, ())

    def added(self, out: jax.Array, x, product: Product, scatter: jax.Array | None = None) -> jax.Array:
        """`out`, the bank's product of the rows `x`, with the update of the same rows added, each output row
        where `scatter` places the product's (a permutation of its rows: a combine into their tokens sums
        the updated rows after, `moe.adapted_rows`)."""
        rows = x if self.key is None else self._dropped(x, self.key)
        delta = product(product(rows, self.a), self.b, scatter)
        return out + (jnp.asarray(self.site.scale, delta.dtype) * delta).astype(out.dtype)

    def _dropped(self, rows: jax.Array, key: jax.Array) -> jax.Array:
        """`rows` (whole, `[rows, in]`) dropped at the site's rate, as `dropout.Dropout` drops a layer's
        input, the mask drawn from `key` folded by the device's place over the manual axes it runs in (the
        dispatch's map), so each device's local product draws its own rows' mask."""
        keep = 1.0 - self.site.rate
        manual = tuple(jax.sharding.get_abstract_mesh().manual_axes)
        local = jax.random.fold_in(key, jax.lax.axis_index(manual)) if manual else key
        return lax.select(kept(local, keep, rows.shape), rows / jnp.asarray(keep, rows.dtype),
                          jnp.zeros_like(rows))


@dataclasses.dataclass(frozen=True)
class KeptSite:
    """The `experts` of its bank of `count` an adapter trains whole, in the order their matrices lie."""

    experts: tuple[int, ...]
    count: int

    def bound(self, held: Iterator[jax.Array]) -> Kept:
        """The experts over the next leaf of the dispatch's parameters (`Kept.leaves`)."""
        return Kept(self, next(held))


class KeptRows(NamedTuple):
    """The rows a dispatch routes to a bank's kept experts, sorted by expert: `rows`, each one's place among
    the dispatch's own (their count, past every one, for a place past the last), and `sizes`, each kept
    expert's count of them."""

    rows: jax.Array
    sizes: jax.Array

    def placed(self, out: jax.Array, own: jax.Array, scatter: jax.Array | None = None) -> jax.Array:
        """`out`, the bank's product a row, with `own`, the kept experts' product of `rows`, in those rows'
        places, each where `scatter` places the bank's (a permutation of its rows)."""
        count = out.shape[0]
        at = self.rows if scatter is None else jnp.where(
            self.rows < count, scatter[jnp.minimum(self.rows, count - 1)], count)
        return out.at[at].set(own, mode='drop')


@dataclasses.dataclass(frozen=True)
class Kept:
    """One expert projection's experts an adapter trains whole (`ExpertLinear.updates`), their `matrices`
    `[selected, in, out]` in the bank's dtype."""

    site: KeptSite
    matrices: jax.Array

    def leaves(self) -> tuple[jax.Array, ...]:
        """What the dispatch carries of it among its parameters, in `KeptSite.bound`'s order."""
        return (self.matrices,)

    def axes(self, kernel: LogicalAxes | None) -> tuple[LogicalAxes, ...]:
        """`leaves`' logical axes under a bank declared `kernel`: each matrix the bank's, the experts a batch
        no mesh axis splits, so a device holding a share of the bank's experts reads its own's among them."""
        return (selected_axes(kernel or (None,) * 3),)

    def routed(self, sizes: jax.Array, count: int) -> KeptRows:
        """The rows of a dispatch's `count`, sorted by expert as `sizes` counts them, that are the kept
        experts': of an exchange's shard (`sizes` its own experts'), those it owns."""
        own = sizes.shape[0]
        first = 0 if own == self.site.count else lax.axis_index(EXPERT_AXIS) * own
        local = jnp.asarray(self.site.experts, jnp.int32) - first
        held = jnp.clip(local, 0, own - 1)
        counts = jnp.where(local == held, sizes[held], 0)
        starts, ends = (jnp.cumsum(sizes) - sizes)[held], jnp.cumsum(counts)
        place = jnp.arange(count, dtype=jnp.int32)
        expert = jnp.searchsorted(ends, place, side='right', method='scan_unrolled')
        within = jnp.minimum(expert, len(self.site.experts) - 1)
        rows = jnp.where(expert < len(self.site.experts), place - (ends - counts)[within] + starts[within],
                         count)
        return KeptRows(rows.astype(jnp.int32), counts)


def selected_axes(kernel: LogicalAxes) -> LogicalAxes:
    """The logical axes of the matrices an adapter keeps of a bank declared `kernel` (`Kept.axes`)."""
    return ('groups', *kernel[1:])


__all__ = ["Kept", "KeptRows", "KeptSite", "LowRank", "LowRankSite", "selected_axes"]
