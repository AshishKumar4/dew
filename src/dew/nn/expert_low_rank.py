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
from dew.nn.copies import WideCopy
from dew.nn.dropout import kept
from dew.nn.expert_routes import (
    Gathered,
    Groups,
    _combined_with,
    _inverted,
    _permute,
    _rows_at,
    exchanged,
    gathered,
    row_placement,
)
from dew.nn.kernels import formats
from dew.nn.kernels.combined import Combined
from dew.nn.sharding import LOW_RANK_FACTORS, factor_axes, varying

type Product = Callable[..., jax.Array]
"""A grouped product of rows through a bank, `product(rows, bank, sizes, scatter=None)`: the rows `sizes`
count each group's, each output row at its slot where `scatter` is given, or weighed and summed into its
token after the combine's `initial` (`Combined`)."""

type Rows = jax.Array | Gathered | formats.MxFp8
"""A dispatch's expert-sorted rows as a product reads them: whole, gathered where they lie, or quantized."""

type Factor = jax.Array | WideCopy
"""A low-rank factor bank: a plain array, or a `WideCopy` pair during multi-round overflowing exchanges."""

type Take = Callable[[Factor], Factor]
"""The factor rows a device's dispatch reads of a bank (`LowRank._read`): a grouped bank's slice, or all."""


def bank_axes(kernel: LogicalAxes, factor: str, ndim: int, *, whole: bool,
              grouped: bool = False) -> LogicalAxes:
    """The logical axes of a bank's low-rank `factor` of `ndim` dimensions under its kernel's `kernel`
    (`factor_axes`), () under a kernel that names none: of its every expert where `whole`; when `grouped`
    (shared factors across contiguous expert blocks, `group_size > 1`), kept replicated `('groups', None,
    None)` so FSDP does not all-gather compact grouped factor banks before local slicing; else of some
    experts alone (`'groups'` leading axis). Any adapter-set variant dimension (`ndim` past three) stays
    unnamed across whole, grouped and subset banks so no axis names an array twice."""
    axes = factor_axes(kernel, factor, 3, batch=1)
    if not axes:
        return ()
    return (axes[0] if whole and not grouped else 'groups', *(None,) * (ndim - 3),
            *((None, None) if grouped else axes[1:]))


@dataclasses.dataclass(frozen=True)
class LowRankSite:
    """What an expert projection states of the update an adapter adds to it, its program's own: the update's
    scale, or one a group's where they differ (an adapter set's, group `g`'s the `g % len(scale)`-th); the
    dropout rate of its input (zero, none drawn); and the dispatch's `groups` its factors are of, None every
    one in turn."""

    scale: float | tuple[float, ...]
    rate: float = 0.0
    groups: Groups | None = None
    group_size: int = 1
    """Contiguous experts sharing each adapter pair (`LoRA.expert_groups`): 1 for per-expert LoRA,
    `num_experts // expert_groups` for grouped expert LoRA."""
    variants: int = 1
    """An adapter set's variants a group (`dew.lora.AdapterSet`, its adapters and the base's): the dispatch's
    group `id` an expert's variant, `expert * variants + variant`, its factor row of a grouped bank
    `(id // variants // group_size) * variants + id % variants`."""

    def row(self, group):
        """The factor row a grouped bank holds the dispatch's `group` at (`variants`)."""
        return (group // self.variants // self.group_size) * self.variants + group % self.variants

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
    a: Factor
    b: Factor
    key: jax.Array | None = None

    def leaves(self) -> tuple[Factor, ...]:
        """What the dispatch carries of it among its parameters, in `LowRankSite.bound`'s order."""
        return (self.a, self.b) if self.key is None else (self.a, self.b, self.key)

    def axes(self, kernel: LogicalAxes | None) -> tuple[LogicalAxes, ...]:
        """Each of `leaves`' logical axes under a bank declared `kernel`: each factor the bank's on its side
        of the rank (`factor_axes`), grouped shared factors (`group_size > 1`) replicated whole to avoid
        per-layer FSDP factor gathers, and subset/variant axes unsharded, the key whole."""
        grouped = self.site.group_size > 1
        whole = self.site.groups is None and not grouped
        a, b = (bank_axes(kernel or (), factor, leaf.ndim, whole=whole, grouped=grouped)
                for factor, leaf in zip(LOW_RANK_FACTORS, (self.a, self.b), strict=True))
        return (a, b) if self.key is None else (a, b, ())

    @property
    def banks(self) -> tuple[Factor, Factor]:
        """The factors a group each, `[groups, in, r]` and `[groups, r, out]` (preserving `WideCopy`)."""
        a, b = (leaf if leaf.ndim == 3 else jax.tree.map(lambda x: x.reshape(-1, *x.shape[-2:]), leaf)
                for leaf in (self.a, self.b))
        return a, b

    def among(self, groups: Groups, own: int) -> LowRank | None:
        """The update over a dispatch of `groups` alone, one of `ids` a group, of whose dispatch the caller
        holds `own` groups: their factors where this holds them, None where it holds none of theirs."""
        held = self.site.groups
        group_size = self.site.group_size
        reached = [at for at, group in enumerate(groups.ids) if held is None or group in held.ids]
        if not reached:
            return None
        if group_size > 1:
            rows = jnp.asarray([self.site.row(groups.ids[at]) for at in reached], jnp.int32)
        else:
            rows = (groups.local(own)[0] if held is None else
                    jnp.asarray([held.ids.index(groups.ids[at]) for at in reached], jnp.int32))
        scale = self.site.scale
        site = LowRankSite(
            tuple(scale[group % len(scale)] for group in groups.ids) if isinstance(scale, tuple) else scale,
            self.site.rate,
            None if len(reached) == len(groups.ids) else Groups(tuple(reached), len(groups.ids)),
            group_size=1)
        a, b = self.banks
        return LowRank(site, jax.tree.map(lambda x: x[rows], a), jax.tree.map(lambda x: x[rows], b), self.key)

    def added(self, out: jax.Array, x, product: Product, sizes: jax.Array,
              scatter: jax.Array | Combined | None = None,
              partial: tuple[str, ...] = ()) -> jax.Array:
        """`out`, the bank's product of the rows `x`, `sizes` counting each of the dispatch's groups', with
        the update of the same rows added, each output row where `scatter` places the product's: a
        permutation of its rows, or a combine into their tokens (`Combined`, `out` then the tokens' sums).
        The rows' product through `a` (`_read`), narrow (`[rows, r]`), takes the scale (`_scaled`) before
        `b`, whose product adds into `out` as it lands (`_landed_on`). When `partial` names tensor-parallel
        hidden-shard axes, `a` contracts each local hidden shard in fp32 and sums its `[rows, r]` partials
        over `partial` before scaling and `b`. Under grouped expert LoRA (`group_size > 1`), contiguous
        expert counts collapse into group counts with zero row permutation."""
        rows, order, counts, take = self._read(x, sizes)
        a, b = self.banks
        mid = _project_a(rows, take(a), counts, product, partial=partial)
        mid = self._scaled(mid, sizes, order, counts)
        return self._landed_on(out, mid, take(b), counts, product, order, scatter)

    def paired(self, other: LowRank, outs: tuple[jax.Array, jax.Array], x, product: Product,
               sizes: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Two updates of one dispatch's rows `x` (a gated MLP's gate and up projections'), each added to
        its own of `outs` (`added`): where they read the rows alike (`packs`), through one product of
        their `a` side by side (`[groups, in, r + r']`), the rows read once; each its own else."""
        if not self.packs(other):
            return self.added(outs[0], x, product, sizes), other.added(outs[1], x, product, sizes)
        rows, order, counts, take = self._read(x, sizes)
        first_a, second_a = take(self.banks[0]), take(other.banks[0])
        cat_a = (jax.tree.map(lambda left, right: jnp.concatenate([left, right], axis=-1), first_a, second_a)
                 if type(first_a) is type(second_a) else
                 jnp.concatenate([jnp.asarray(first_a), jnp.asarray(second_a)], axis=-1))
        mid = _project_a(rows, cat_a, counts, product)
        rank = self.a.shape[-1]
        first, second = (
            update._landed_on(out, update._scaled(part, sizes, order, counts), take(update.banks[1]), counts,
                              product, order, None)
            for update, out, part in zip((self, other), outs, (mid[:, :rank], mid[:, rank:]), strict=True))
        return first, second

    def packs(self, other: LowRank) -> bool:
        """Whether `other` reads its rows as this does, so one product through both `a` serves them
        (`paired`): neither drops its input (each draws a mask of its own), and its site, but for its
        scale, and its factors' groups, depth and dtype this one's."""
        return (self.key is None and other.key is None and self.a.shape[:-1] == other.a.shape[:-1]
                and self.a.dtype == other.a.dtype
                and dataclasses.replace(self.site, scale=0.0) == dataclasses.replace(other.site, scale=0.0))

    def _read(self, x, sizes: jax.Array) -> tuple[Rows, jax.Array | None, jax.Array, Take]:
        """The rows `x` as the update's products read them (dropped at its rate where it draws a mask), the
        order they are read in (a permutation of the dispatch's, None for its own), each factor group's
        count of them and the factor rows the device reads (`Take`)."""
        rows = x if self.key is None else self._dropped(x, self.key)
        count = (rows.rows if isinstance(rows, Gathered) else
                 rows.codes if isinstance(rows, formats.MxFp8) else rows).shape[0]
        if self.site.groups is not None:
            order, counts = self.site.groups.parted(sizes, count)[1]
            return _rows_at(rows, order), order, counts, _every
        if self.site.group_size > 1 and self.site.variants > 1:
            # A set's grouped banks: each row multiplied by its group and variant's factor row, the rows of
            # one sorted together, every row past the dispatch's groups after them.
            order, counts = self._compacted(sizes, count, self.banks[0].shape[0])
            return _rows_at(rows, order), order, counts, _every
        if self.site.group_size == 1:
            return rows, None, sizes, _every
        group_size, own, total_groups = self.site.group_size, sizes.shape[0], self.banks[0].shape[0]
        axes = exchanged()
        first_local = jnp.int32(0) if not axes else jax.lax.axis_index(axes) * own
        if own % group_size == 0:
            k, g0 = own // group_size, first_local // group_size
            counts = sizes.reshape(k, group_size).sum(axis=1)
        elif group_size % own == 0:
            k, g0 = 1, first_local // group_size
            counts = jnp.sum(sizes, keepdims=True)
        else:
            k = min(total_groups, (own - 1) // group_size + 2)
            g0 = jnp.minimum(first_local // group_size, total_groups - k)
            rel_g = (first_local + jnp.arange(own, dtype=jnp.int32)) // group_size - g0
            counts = jnp.zeros((k,), sizes.dtype).at[rel_g].add(sizes)
        if k >= total_groups:
            return rows, None, counts, _every
        return rows, None, counts, lambda bank: jax.tree.map(
            lambda leaf: jax.lax.dynamic_slice_in_dim(leaf, g0, k, axis=0), bank)

    def _scaled(self, mid: jax.Array, sizes: jax.Array, order: jax.Array | None,
                counts: jax.Array) -> jax.Array:
        """The rows' narrow product through `a` (`[rows, r]`, in `order` where read so) times the update's
        scale, or each row's where its groups' differ (`LowRankSite.scale`): scaled before `b`, at `r`
        columns a row where after it the scale read every output column. When `counts` holds one group
        (`k == 1` dense path), zeroes padded tail rows past `counts[0]` so they contribute zero forward and
        back."""
        scale = self.site.scale
        if isinstance(scale, tuple):
            group = jnp.searchsorted(jnp.cumsum(sizes), jnp.arange(mid.shape[0]), side='right',
                                     method='scan_unrolled')
            group = group if order is None else group[order]
            mid = mid * jnp.asarray(scale, mid.dtype)[group % len(scale)][:, None]
        else:
            mid = mid * jnp.asarray(scale, mid.dtype)
        if counts.shape[0] != 1:
            return mid
        active = jnp.arange(mid.shape[0], dtype=jnp.int32) < counts[0]
        return jnp.where(active[:, None], mid, jnp.zeros((), mid.dtype))

    @staticmethod
    def _landed_on(out: jax.Array, mid: jax.Array, b: Factor, counts: jax.Array, product: Product,
                   order: jax.Array | None, scatter: jax.Array | Combined | None) -> jax.Array:
        """`out` with the scaled rows `mid`'s product through `b` added as it lands: a combine's weighed
        and summed into its tokens after `out` (its `initial`, so a mixture's shared output, already in
        `out`, adds once), its rows' order and table where `order` reads them anew (`_reordered`); when
        `counts` holds one group (`k == 1`), combines or permutes the narrow `[rows, r]` rows before one
        dense product through `b[0]` added directly into `out`; any other's rows at their slots, added to
        `out`'s."""
        dense = counts.shape[0] == 1
        if isinstance(scatter, Combined):
            placed = scatter if order is None else _reordered(scatter, order)
            if dense:
                combined_mid = _combined_with(mid, dataclasses.replace(placed, initial=None, wide=True))
                return product(combined_mid, _first(b), None, prior=out)
            return product(mid, b, counts, dataclasses.replace(placed, initial=out))
        landed = scatter if order is None else order if scatter is None else scatter[order]
        if dense:
            if landed is not None:
                mid = _permute(mid, _inverted(landed), landed)
            return product(mid, _first(b), None, prior=out)
        if landed is None:
            return product(mid, b, counts, prior=out)
        return out + product(mid, b, counts, landed).astype(out.dtype)

    def _compacted(self, sizes: jax.Array, count: int, held: int) -> tuple[jax.Array, jax.Array]:
        """A dispatch's `count` rows, `sizes` each of its groups' (an exchange's device's own, from its
        first), in the order of the factor rows of a grouped bank of `held` rows they read
        (`LowRankSite.row`), and each factor row's count of them: derived directly from each contiguous
        `(expert, variant)` run's source offset and destination prefix, with no per-slot sort."""
        axes = exchanged()
        own = sizes.shape[0]
        first = jnp.int32(0) if not axes else jax.lax.axis_index(axes) * own
        group_size, variants = self.site.group_size, self.site.variants
        block = group_size * variants
        compact = self.site.row(first + jnp.arange(own, dtype=jnp.int32))
        counts = jax.ops.segment_sum(sizes, compact, num_segments=held)
        sizes_i32 = sizes.astype(jnp.int32)
        src_start = jnp.cumsum(sizes_i32) - sizes_i32
        if own % block == 0:
            blocks, total_runs = own // block, own
            blk_sizes, blk_starts = sizes_i32, src_start
        else:
            blocks = (own + block - 1) // block if not axes else (own + 2 * block - 2) // block
            total_runs = blocks * block
            pad = jnp.int32(0) if not axes else first % block
            zeros = jnp.zeros((total_runs,), jnp.int32)
            blk_sizes = lax.dynamic_update_slice(zeros, sizes_i32, (pad,))
            blk_starts = lax.dynamic_update_slice(zeros, src_start, (pad,))
        dst_sizes = blk_sizes.reshape(blocks, group_size, variants).transpose(0, 2, 1).reshape(total_runs)
        dst_src = blk_starts.reshape(blocks, group_size, variants).transpose(0, 2, 1).reshape(total_runs)
        dst_end = jnp.cumsum(dst_sizes)
        dst_start = dst_end - dst_sizes
        pos = jnp.arange(count, dtype=jnp.int32)
        run = jnp.searchsorted(dst_end, pos, side='right', method='scan_unrolled')
        safe = jnp.minimum(run, total_runs - 1)
        order = jnp.where(run < total_runs, dst_src[safe] + (pos - dst_start[safe]), pos)
        return order.astype(jnp.int32), counts.astype(sizes.dtype)

    def _dropped(self, rows: jax.Array, key: jax.Array) -> jax.Array:
        """`rows` (whole, `[rows, in]`) dropped at the site's rate, as `dropout.Dropout` drops a layer's
        input, the mask drawn from `key` folded only over the manual axes `rows` varies along (read from
        `sharding.varying` when checked or inherited, and carried by `expert_routes.row_placement` across
        unchecked maps)."""
        keep = 1.0 - self.site.rate
        manual = tuple(jax.sharding.get_abstract_mesh().manual_axes)
        inherited = (varying(rows) | frozenset(row_placement().varying)) if manual else frozenset()
        axes = tuple(axis for axis in manual if axis in inherited)
        local = jax.random.fold_in(key, jax.lax.axis_index(axes)) if axes else key
        return lax.select(kept(local, keep, rows.shape), rows / jnp.asarray(keep, rows.dtype),
                          jnp.zeros_like(rows))


def _first(bank: Factor) -> Factor:
    """First matrix `[in, out]` of a single-group factor bank, preserving `WideCopy` leaves."""
    return jax.tree.map(lambda leaf: leaf[0], bank)


def _project_a(rows: Rows, a: Factor, counts: jax.Array, product: Product, *,
               partial: tuple[str, ...] = ()) -> jax.Array:
    """`rows` through factor `a` (`[k, in, r]`): when `k == 1`, runs a dense product through `a[0]`
    (factoring out `Gathered` onto unique tokens before gathering `[rows, r]` only when `rows.scales` is
    None so Llama 4 input scaling stays before the contraction), else a grouped product. When `partial`
    names tensor-parallel depth-shard axes, contracts each shard wide and reduces the `[rows, r]` partials."""
    extra = {"partial": partial} if partial else {}
    if counts.shape[0] != 1:
        return product(rows, a, counts, **extra)
    if isinstance(rows, Gathered):
        if rows.scales is None:
            return gathered(rows._replace(tokens=product(rows.tokens, _first(a), None, **extra)))
        return product(rows, a, counts, **extra)
    return product(rows, _first(a), None, **extra)


def _every(bank: Factor) -> Factor:
    """Every factor row of `bank` (`Take`)."""
    return bank


def _reordered(combined: Combined, order: jax.Array) -> Combined:
    """`combined` over its product's rows read in `order` (a permutation of them): each row's route and
    weight as before, each token's slots where its rows now lie."""
    return dataclasses.replace(combined, order=combined.order[order], table=_inverted(order)[combined.table],
                               scales=combined.scales[order])


__all__ = ["LowRank", "LowRankSite", "bank_axes"]
