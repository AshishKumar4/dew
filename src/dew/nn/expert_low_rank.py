"""An adapter's low-rank update of an expert bank's grouped products (`dew.lora` over an `ExpertLinear`).

An expert layer's projection through its bank `W` `[experts, in, out]` adds, for each row its dispatch hands
an expert `e`, `scale * (x A[e]) B[e]` with `A` `[experts, in, r]` and `B` `[experts, r, out]`: each expert
its own LoRA, as PEFT adapts each expert's own linear layer, run as two more grouped products of the
dispatch's own rows and group sizes, so the update reads no expert's factors for another's rows and moves
over an expert mesh as the bank does (each factor split over the experts' axis, `sharding.factor_axes`).
Its input's dropout, where the branch draws one in a training forward, is each row's own: one stream an
expert, its uniform draw held in the dispatch's parameters beside the factors (floats, which a reverse rule
carries as it carries every parameter), a device's rows drawn from its first expert's."""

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
    `site`'s scale, its input dropped at its rate from `seeds` (`[experts]` uniform draws, one stream an
    expert) where given."""

    site: LowRankSite
    a: jax.Array
    b: jax.Array
    seeds: jax.Array | None = None

    def leaves(self) -> tuple[jax.Array, ...]:
        """What the dispatch carries of it among its parameters, in `LowRankSite.bound`'s order."""
        return (self.a, self.b) if self.seeds is None else (self.a, self.b, self.seeds)

    def axes(self, kernel: LogicalAxes | None) -> tuple[LogicalAxes, ...]:
        """Each of `leaves`' logical axes under a bank declared `kernel`: each factor the bank's on its side
        of the rank (`factor_axes`), the seeds its experts'."""
        a, b = (factor_axes(kernel or (), factor, 3, batch=1) or () for factor in LOW_RANK_FACTORS)
        return (a, b) if self.seeds is None else (a, b, (kernel or (None,))[:1])

    def added(self, out: jax.Array, x, product: Product, scatter=None) -> jax.Array:
        """`out`, the bank's product of the rows `x`, with the update of the same rows added, each output row
        where `scatter` places the product's."""
        rows = x if self.seeds is None else self._dropped(x, self.seeds)
        delta = product(product(rows, self.a), self.b, scatter)
        return out + (jnp.asarray(self.site.scale, delta.dtype) * delta).astype(out.dtype)

    def _dropped(self, rows: jax.Array, seeds: jax.Array) -> jax.Array:
        """`rows` (whole, `[rows, in]`) dropped at the site's rate, as `dropout.Dropout` drops a layer's
        input, the mask drawn from the first of the seeds the device holds."""
        keep = 1.0 - self.site.rate
        key = jax.random.key(lax.convert_element_type(
            lax.stop_gradient(seeds[0]) * jnp.float32(2 ** 24), jnp.uint32))
        return lax.select(kept(key, keep, rows.shape), rows / jnp.asarray(keep, rows.dtype),
                          jnp.zeros_like(rows))


__all__ = ["LowRank", "LowRankSite"]
