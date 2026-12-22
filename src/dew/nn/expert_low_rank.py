"""An adapter's low-rank update of an expert bank's grouped products (`dew.lora` over an `ExpertLinear`).

An expert layer's projection through its bank `W` `[experts, in, out]` adds, for each row its dispatch hands
an expert `e`, `scale * (x A[e]) B[e]` with `A` `[experts, in, r]` and `B` `[experts, r, out]`: each expert
its own LoRA, as PEFT adapts each expert's own linear layer, run as two more grouped products of the
dispatch's own rows and group sizes, so the update reads no expert's factors for another's rows and moves
over an expert mesh as the bank does (each factor split over the experts' axis, `sharding.factor_axes`).
Its input's dropout, where the branch draws one in a training forward, is each row's own: one key a call,
held whole in the dispatch's parameters beside the factors, which each device's local product folds by its
place over the dispatch's manual axes, so every device draws its own rows' masks."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
from jax import lax

from dew.mesh import LogicalAxes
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
    """One expert projection's update (`ExpertLinear.low_rank`): each expert's factors `a` and `b` at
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

    def added(self, out: jax.Array, x, product: Product, scatter: jax.Array | None = None,
              places: jax.Array | None = None) -> jax.Array:
        """`out`, the bank's product of the rows `x`, with the update of the same rows added, each output row
        where `scatter` places the product's (a permutation of its rows: a combine into their tokens sums
        the updated rows after, `moe.adapted_rows`). `places`, each row's among the dispatch's, where `x`
        holds some of them alone (`kept_slices.Arm`)."""
        rows = x if self.key is None else self._dropped(x, self.key, places)
        delta = product(product(rows, self.a), self.b, scatter)
        return out + (jnp.asarray(self.site.scale, delta.dtype) * delta).astype(out.dtype)

    def _dropped(self, rows: jax.Array, key: jax.Array, places: jax.Array | None) -> jax.Array:
        """`rows` (whole, `[rows, in]`) dropped at the site's rate, as `dropout.Dropout` drops a layer's
        input, the mask drawn from `key` folded by the device's place over the manual axes it runs in (the
        dispatch's map), so each device's local product draws its own rows' mask, a row's the one its place
        among them draws (`places`)."""
        keep = 1.0 - self.site.rate
        manual = tuple(jax.sharding.get_abstract_mesh().manual_axes)
        local = jax.random.fold_in(key, jax.lax.axis_index(manual)) if manual else key
        mask = kept(local, keep, rows.shape)
        return lax.select(mask if places is None else mask[places], rows / jnp.asarray(keep, rows.dtype),
                          jnp.zeros_like(rows))


__all__ = ["LowRank", "LowRankSite"]
