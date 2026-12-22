"""An adapter's low-rank update of an expert bank's grouped products (`dew.lora` over an `ExpertLinear`).

An expert layer's projection through its bank `W` `[experts, in, out]` adds, for each row its dispatch hands
an expert `e`, `scale * (x A[e]) B[e]` with `A` `[experts, in, r]` and `B` `[experts, r, out]`: each expert
its own LoRA, as PEFT adapts each expert's own linear layer, run as two more grouped products of the
dispatch's own rows and group sizes, so the update reads no expert's factors for another's rows and moves
over an expert mesh as the bank does (each factor split over the experts' axis, `sharding.factor_axes`).
An adapter of some experts alone holds those experts' factors, which only the rows routed to them multiply
by (`LowRankSite.groups`); an adapter set's hold each expert's adapters in turn, `[experts, variants, ...]`,
a row's group its expert and its adapter (`expert_routes.Variants`).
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
from dew.nn.expert_routes import Gathered, Groups, _rows_at
from dew.nn.sharding import LOW_RANK_FACTORS, factor_axes

type Product = Callable[..., jax.Array]
"""A grouped product of rows through a bank, `product(rows, bank, sizes, scatter=None)`: the rows `sizes`
count each group's, each output row at its slot where `scatter` is given."""


def bank_axes(kernel: LogicalAxes, factor: str, ndim: int, *, whole: bool) -> LogicalAxes:
    """The logical axes of a bank's low-rank `factor` of `ndim` dimensions under its kernel's `kernel`
    (`factor_axes`), () under a kernel that names none: of its every expert where `whole`, else of some
    alone, a batch no mesh splits, as a set's variants after them are."""
    axes = factor_axes(kernel, factor, 3, batch=1)
    if not axes:
        return ()
    return (axes[0] if whole else 'groups', *('groups',) * (ndim - 3), *axes[1:])


@dataclasses.dataclass(frozen=True)
class LowRankSite:
    """What an expert projection states of the update an adapter adds to it, its program's own: the update's
    scale, or one a group's where they differ (an adapter set's, group `g`'s the `g % len(scale)`-th); the
    dropout rate of its input (zero, none drawn); and the dispatch's `groups` its factors are of, None every
    one in turn."""

    scale: float | tuple[float, ...]
    rate: float = 0.0
    groups: Groups | None = None

    def bound(self, held: Iterator[jax.Array]) -> LowRank:
        """The update over its next leaves of the dispatch's parameters (`LowRank.leaves`)."""
        a, b = next(held), next(held)
        return LowRank(self, a, b, next(held) if self.rate else None)


@dataclasses.dataclass(frozen=True)
class LowRank:
    """One expert projection's update (`ExpertLinear.low_rank`): each group's factors `a` and `b` (an
    expert's, or its variants' on an axis after it) at `site`'s scale, its input dropped at its rate from
    `key` (a typed key, the call's) where given."""

    site: LowRankSite
    a: jax.Array
    b: jax.Array
    key: jax.Array | None = None

    def leaves(self) -> tuple[jax.Array, ...]:
        """What the dispatch carries of it among its parameters, in `LowRankSite.bound`'s order."""
        return (self.a, self.b) if self.key is None else (self.a, self.b, self.key)

    def axes(self, kernel: LogicalAxes | None) -> tuple[LogicalAxes, ...]:
        """Each of `leaves`' logical axes under a bank declared `kernel`: each factor the bank's on its side
        of the rank (`factor_axes`), its variants and some experts' alone (`LowRankSite.groups`) axes no mesh
        splits, the key whole."""
        a, b = (bank_axes(kernel or (), factor, leaf.ndim, whole=self.site.groups is None)
                for factor, leaf in zip(LOW_RANK_FACTORS, (self.a, self.b), strict=True))
        return (a, b) if self.key is None else (a, b, ())

    @property
    def banks(self) -> tuple[jax.Array, jax.Array]:
        """The factors a group each, `[groups, in, r]` and `[groups, r, out]`."""
        a, b = (leaf.reshape(-1, *leaf.shape[-2:]) for leaf in (self.a, self.b))
        return a, b

    def among(self, groups: Groups, own: int) -> LowRank | None:
        """The update over a dispatch of `groups` alone, one of `ids` a group, of whose dispatch the caller
        holds `own` groups: their factors where this holds them, None where it holds none of theirs."""
        held = self.site.groups
        reached = [at for at, group in enumerate(groups.ids) if held is None or group in held.ids]
        if not reached:
            return None
        rows = (groups.local(own)[0] if held is None else
                jnp.asarray([held.ids.index(groups.ids[at]) for at in reached], jnp.int32))
        scale = self.site.scale
        site = LowRankSite(
            tuple(scale[group % len(scale)] for group in groups.ids) if isinstance(scale, tuple) else scale,
            self.site.rate,
            None if len(reached) == len(groups.ids) else Groups(tuple(reached), len(groups.ids)))
        a, b = self.banks
        return LowRank(site, a[rows], b[rows], self.key)

    def added(self, out: jax.Array, x, product: Product, sizes: jax.Array,
              scatter: jax.Array | None = None) -> jax.Array:
        """`out`, the bank's product of the rows `x`, `sizes` counting each of the dispatch's groups', with
        the update of the same rows added, each output row where `scatter` places the product's (a
        permutation of its rows: a combine into their tokens sums the updated rows after,
        `moe.adapted_rows`). An update of some groups alone multiplies their rows alone, every other row's
        delta zero (a product's row past its groups)."""
        rows = x if self.key is None else self._dropped(x, self.key)
        (a, b), landed = self.banks, scatter
        counts = sizes
        if self.site.groups is not None:
            count = (rows.rows if isinstance(rows, Gathered) else out).shape[0]
            order, counts = self.site.groups.parted(sizes, count)[1]
            rows, landed = _rows_at(rows, order), order if scatter is None else scatter[order]
        delta = product(product(rows, a, counts), b, counts, landed)
        return out + (self._scale(delta, sizes, scatter) * delta).astype(out.dtype)

    def _scale(self, delta: jax.Array, sizes: jax.Array, scatter: jax.Array | None) -> jax.Array:
        """The update's scale, or each row's of `delta` where its groups' differ (`LowRankSite.scale`)."""
        if not isinstance(self.site.scale, tuple):
            return jnp.asarray(self.site.scale, delta.dtype)
        group = jnp.searchsorted(jnp.cumsum(sizes), jnp.arange(delta.shape[0]), side='right',
                                 method='scan_unrolled')
        scales = jnp.asarray(self.site.scale, delta.dtype)[group % len(self.site.scale)]
        if scatter is not None:
            scales = jnp.zeros_like(scales).at[scatter].set(scales, unique_indices=True)
        return scales[:, None]

    def _dropped(self, rows: jax.Array, key: jax.Array) -> jax.Array:
        """`rows` (whole, `[rows, in]`) dropped at the site's rate, as `dropout.Dropout` drops a layer's
        input, the mask drawn from `key` folded by the device's place over the manual axes it runs in (the
        dispatch's map), so each device's local product draws its own rows' mask."""
        keep = 1.0 - self.site.rate
        manual = tuple(jax.sharding.get_abstract_mesh().manual_axes)
        local = jax.random.fold_in(key, jax.lax.axis_index(manual)) if manual else key
        return lax.select(kept(local, keep, rows.shape), rows / jnp.asarray(keep, rows.dtype),
                          jnp.zeros_like(rows))


__all__ = ["LowRank", "LowRankSite", "bank_axes"]
