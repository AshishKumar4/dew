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
from typing import Protocol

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
from dew.nn.kernels import formats, gemm
from dew.nn.kernels._gemm.hooks import ColumnLocal
from dew.nn.kernels.combined import Combined, deferred_wide
from dew.nn.kernels.hooks import Hook, Side
from dew.nn.kernels.low_rank import plus_prior, prior_hook
from dew.nn.precision import at_least_fp32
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

    @property
    def uses_prior(self) -> bool:
        """Whether `_landed_on(..., scatter=None)` adds into `out` via `prior=out` with no row permutation."""
        return self.site.groups is None and not (self.site.group_size > 1 and self.site.variants > 1)

    def prior_groups(self, own: int) -> int:
        """Local factor-group count read by `_read` when `uses_prior` holds over `own` expert slots."""
        group_size = self.site.group_size
        if group_size == 1:
            return own
        if own % group_size == 0:
            return own // group_size
        if group_size % own == 0:
            return 1
        return min(self.banks[0].shape[0], (own - 1) // group_size + 2)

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

    def added_gated(self, out: jax.Array, x, product: Product, sizes: jax.Array,
                    land_gated: Callable[[jax.Array, Factor, jax.Array | None, jax.Array],
                                         tuple[jax.Array, jax.Array]]) -> tuple[jax.Array, jax.Array]:
        """`added` when `uses_prior` and `scatter is None`, handing `(mid, b, counts_or_none, out)` to
        `land_gated` so `b`'s `prior=` store epilogue also forms the gated activation."""
        rows, order, counts, take = self._read(x, sizes)
        assert order is None
        a, b = self.banks
        mid = self._scaled(_project_a(rows, take(a), counts, product), sizes, None, counts)
        b_taken = take(b)
        if counts.shape[0] == 1:
            return land_gated(mid, _first(b_taken), None, out)
        return land_gated(mid, b_taken, counts, out)

    def _paired_projected(self, other: LowRank, x, product: Product, sizes: jax.Array):
        """Packed A-projection shared by `paired` and `paired_gated` when `self.packs(other)` holds."""
        rows, order, counts, take = self._read(x, sizes)
        first_a, second_a = take(self.banks[0]), take(other.banks[0])
        cat_a = (jax.tree.map(lambda left, right: jnp.concatenate([left, right], axis=-1), first_a, second_a)
                 if type(first_a) is type(second_a) else
                 jnp.concatenate([jnp.asarray(first_a), jnp.asarray(second_a)], axis=-1))
        mid = _project_a(rows, cat_a, counts, product)
        rank = self.a.shape[-1]
        return (self._scaled(mid[:, :rank], sizes, order, counts),
                other._scaled(mid[:, rank:], sizes, order, counts),
                order, counts, take)

    def paired(self, other: LowRank, outs: tuple[jax.Array, jax.Array], x, product: Product,
               sizes: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Two updates of one dispatch's rows `x` (a gated MLP's gate and up projections'), each added to
        its own of `outs` (`added`): where they read the rows alike (`packs`), through one product of
        their `a` side by side (`[groups, in, r + r']`), the rows read once; each its own else."""
        if not self.packs(other):
            return self.added(outs[0], x, product, sizes), other.added(outs[1], x, product, sizes)
        first_mid, second_mid, order, counts, take = self._paired_projected(other, x, product, sizes)
        return (self._landed_on(outs[0], first_mid, take(self.banks[1]), counts, product, order, None),
                other._landed_on(outs[1], second_mid, take(other.banks[1]), counts, product, order, None))

    def paired_gated(
        self, other: LowRank, outs: tuple[jax.Array, jax.Array], x, product: Product, sizes: jax.Array,
        land_gated: Callable[[jax.Array, Factor, jax.Array | None, jax.Array, jax.Array],
                             tuple[jax.Array, jax.Array]],
    ) -> tuple[jax.Array, jax.Array, jax.Array | None]:
        """`paired` fusing the gated activation into `other`'s `prior=` store epilogue when `other.uses_prior`
        holds, returning `(first, second, hidden_or_none)`."""
        if not self.packs(other):
            first = self.added(outs[0], x, product, sizes)
            if other.uses_prior:
                second, hidden = other.added_gated(
                    outs[1], x, product, sizes,
                    lambda mid, b, group_counts, prior: land_gated(mid, b, group_counts, prior, first))
                return first, second, hidden
            return first, other.added(outs[1], x, product, sizes), None
        first_mid, second_mid, order, counts, take = self._paired_projected(other, x, product, sizes)
        first = self._landed_on(outs[0], first_mid, take(self.banks[1]), counts, product, order, None)
        b_taken = take(other.banks[1])
        if order is None:
            dense = counts.shape[0] == 1
            second, hidden = land_gated(second_mid, _first(b_taken) if dense else b_taken,
                                        None if dense else counts, outs[1], first)
            return first, second, hidden
        return first, other._landed_on(outs[1], second_mid, b_taken, counts, product, order, None), None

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
        k = self.prior_groups(own)
        axes = exchanged()
        first_local = jnp.int32(0) if not axes else jax.lax.axis_index(axes) * own
        if own % group_size == 0:
            g0 = first_local // group_size
            counts = sizes.reshape(k, group_size).sum(axis=1)
        elif group_size % own == 0:
            g0 = first_local // group_size
            counts = jnp.sum(sizes, keepdims=True)
        else:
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
                return product(combined_mid, _first(b), None, prior=out, deferred=placed.deferred)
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
            return gathered(dataclasses.replace(rows, tokens=product(rows.tokens, _first(a), None, **extra)))
        return product(rows, a, counts, **extra)
    return product(rows, _first(a), None, **extra)


def _every(bank: Factor) -> Factor:
    """Every factor row of `bank` (`Take`)."""
    return bank


def _reordered(combined: Combined, order: jax.Array) -> Combined:
    """`combined` over its product's rows read in `order` (a permutation of them): each row's route and
    weight as before, each token's slots where its rows now lie; where its rows lie among the routes in an
    order of their own (`Combined.places`, a device's own experts' rows), each row's route and each route's
    row taken through `order`, the routes' own order and table kept."""
    back = _inverted(order)
    if combined.places is not None:
        source, place = combined.places
        held = place < order.shape[0]
        return dataclasses.replace(combined, places=(source[order],
                                                     jnp.where(held, back[jnp.where(held, place, 0)], place)))
    return dataclasses.replace(combined, order=combined.order[order], table=back[combined.table],
                               scales=combined.scales[order])


@dataclasses.dataclass(frozen=True)
class PriorGated:
    """Adapter `b` store epilogue composing `plus_prior`, rounding to `dtype`, and evaluating the gated
    activation `hook` against the sibling branch (`other`) in one launch."""

    hook: Callable[[jax.Array, jax.Array], jax.Array]
    dtype: jnp.dtype
    other_is_gate: bool

    def __call__(self, acc: jax.Array, prior: jax.Array, other: jax.Array) -> tuple[jax.Array, jax.Array]:
        summed = plus_prior(acc, prior).astype(self.dtype)
        activated = self.hook(other, summed) if self.other_is_gate else self.hook(summed, other)
        return summed, activated.astype(self.dtype)


def _prior_operands(rows: jax.Array, factor: Factor, compute) -> tuple[jax.Array, Factor]:
    """Prepare `(rows, factor)` for a `prior=` GEMM: decompose wide (`fp32`) weighted rank sums into three
    exact `compute` (`bf16`) limbs against `[B; B; B]` so `d_rows` stays in `fp32`."""
    if jnp.dtype(rows.dtype).itemsize > jnp.dtype(compute).itemsize:
        hi = jax.lax.stop_gradient(rows.astype(compute).astype(rows.dtype))
        rem = rows - hi
        mid_s = jax.lax.stop_gradient(rem.astype(compute).astype(rows.dtype))
        lo = rem - mid_s
        return (jnp.concatenate([hi, mid_s, lo], axis=-1),
                jax.tree.map(lambda m: jnp.concatenate([m, m, m], axis=-2), factor))
    return jnp.asarray(rows, compute), factor


def prior_product(rows: jax.Array, factor: Factor, counts: jax.Array | None, prior: jax.Array, *,
                  compute, precision, deferred: bool = True) -> jax.Array:
    """`rows @ factor + prior` in one GEMM store epilogue (`prior_hook`), stored in `prior`'s dtype: a wide
    combine's accumulator (`Combined.wide`) kept, its caller's one rounding after every term (the devices'
    own experts' sums), whose cotangent its reverse reads in `compute` where that caller rounds it
    (`deferred`, `Combined.deferred`), as a wide combine's (`gemm`'s `read_as`), else at its own width (a
    dispatch's wide output). Rows wider than the product's sums hold (float64 routing weights' rank sums,
    past the limbs of `_prior_operands`) multiply at their own width."""
    if jnp.finfo(rows.dtype).bits > jnp.finfo(at_least_fp32(compute)).bits:
        compute = rows.dtype
    rows_in, factor_in = _prior_operands(rows, factor, compute)
    return jnp.asarray(gemm.gemm(
        rows_in, factor_in, counts, compute=compute, out_dtype=prior.dtype, precision=precision,
        epilogue=prior_hook(prior), read_as=compute if deferred else None))


def prior_gated_product(rows: jax.Array, factor: Factor, counts: jax.Array | None, prior: jax.Array,
                        other: jax.Array, *, hook: Callable, other_is_gate: bool, compute,
                        precision) -> tuple[jax.Array, jax.Array]:
    """`summed = rows @ factor + prior` and `hook(other, summed)` (or `hook(summed, other)`) in one GEMM."""
    rows_in, factor_in = _prior_operands(rows, factor, compute)
    epilogue = Hook(ColumnLocal(PriorGated(hook, jnp.dtype(compute), other_is_gate), rows_local=True),
                    (Side(prior, ('rows', 'columns')), Side(other, ('rows', 'columns'))))
    out, hidden = gemm.gemm(
        rows_in, factor_in, counts, compute=compute, out_dtype=compute,
        out_dtypes=(compute, compute), precision=precision, epilogue=epilogue)
    return jnp.asarray(out), jnp.asarray(hidden)


def _gated_branch(first: LowRank | None, second: LowRank | None) -> tuple[LowRank, bool] | None:
    """Single source of truth for which adapter owns the `PriorGated` epilogue: `(chosen, other_is_gate)`
    picking `second` (`up`, `other_is_gate=True`) when it uses `prior=`, else `first` (`gate`,
    `other_is_gate=False`) when it uses `prior=`, else None."""
    if second is not None and second.uses_prior:
        return second, True
    if first is not None and first.uses_prior:
        return first, False
    return None


class _LandGated(Protocol):
    def __call__(self, rows: jax.Array, factor: Factor, counts: jax.Array | None, prior: jax.Array,
                 other: jax.Array, *, other_is_gate: bool) -> tuple[jax.Array, jax.Array]: ...


def paired_gated_updates(
    first: LowRank | None, second: LowRank | None, outs: tuple[jax.Array, jax.Array],
    rows_for: Callable[..., Rows], product: Product, sizes: jax.Array, land_gated: _LandGated,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Apply `first`/`second` updates over `outs`, fusing the gated activation into the branch selected by
    `_gated_branch` (matching `gated_b_spec` 1:1): when `first` (`gate`) owns the epilogue beside a non-prior
    `second` (`up`), applies `second` normally first and fuses `first` against `up_out`."""
    branch = _gated_branch(first, second)
    if branch is None:
        gate_out = outs[0] if first is None else first.added(outs[0], rows_for(first), product, sizes)
        up_out = outs[1] if second is None else second.added(outs[1], rows_for(second), product, sizes)
        return gate_out, up_out, None
    _, other_is_gate = branch
    if other_is_gate:
        assert second is not None
        if first is not None:
            return first.paired_gated(
                second, outs, rows_for(first, second), product, sizes,
                lambda mid, b, group_counts, prior, gate: land_gated(
                    mid, b, group_counts, prior, gate, other_is_gate=True))
        up_out, hidden = second.added_gated(
            outs[1], rows_for(second), product, sizes,
            lambda mid, b, group_counts, prior: land_gated(
                mid, b, group_counts, prior, outs[0], other_is_gate=True))
        return outs[0], up_out, hidden
    assert first is not None
    up_out = outs[1] if second is None else second.added(outs[1], rows_for(second), product, sizes)
    gate_out, hidden = first.added_gated(
        outs[0], rows_for(first), product, sizes,
        lambda mid, b, group_counts, prior: land_gated(
            mid, b, group_counts, prior, up_out, other_is_gate=False))
    return gate_out, up_out, hidden


def wide_combine(scatter: Combined, dtype) -> Combined:
    """`scatter` holding its token combine accumulator in at least fp32 so base, initial, and linear adapter
    updates sum in one wide accumulator before one final round to `dtype`, a wider initial kept whole, that
    rounding its caller's (`combined.deferred_wide`)."""
    init = (None if scatter.initial is None
            else scatter.initial.astype(at_least_fp32(dtype, scatter.initial.dtype)))
    return deferred_wide(scatter, init)


def gated_b_spec(
    first: LowRank | None, second: LowRank | None, sizes: jax.Array, compute,
) -> tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct | None, bool] | None:
    """Abstract `(b_spec, counts_spec_or_none, other_is_gate)` launch geometry for the adapter `b` epilogue
    fusing the gated activation (`PriorGated`, chosen by `_gated_branch`), or None when ineligible."""
    branch = _gated_branch(first, second)
    if branch is None:
        return None
    chosen, other_is_gate = branch
    dtype = jnp.dtype(compute)
    rank, width = chosen.b.shape[-2], chosen.b.shape[-1]
    groups = chosen.prior_groups(sizes.shape[0])
    if groups == 1:
        return jax.ShapeDtypeStruct((rank, width), dtype), None, other_is_gate
    return (jax.ShapeDtypeStruct((groups, rank, width), dtype),
            jax.ShapeDtypeStruct((groups,), jnp.int32), other_is_gate)


def share_extra(updates: tuple[LowRank | None, ...], sizes: jax.Array, hidden_axes: tuple[str, ...],
                width_axes: tuple[str, ...]) -> tuple[tuple, tuple]:
    """Pack `(values, specs)` for expert LoRA factors carried into `expert_shares.on_shares`: gate/up
    replicate `a` and shard `b` along `hidden_axes`; down shards `a` along `hidden_axes` and `b` along
    `width_axes`."""
    from jax.sharding import PartitionSpec as P

    values: list = []
    specs: list = []
    for index, update in enumerate(updates):
        if update is None:
            continue
        if index < 2:
            a_spec = P()
            b_spec = P(*(None,) * (update.b.ndim - 1), hidden_axes or None)
        else:
            a_spec = P(*(None,) * (update.a.ndim - 2), hidden_axes or None, None)
            b_spec = P(*(None,) * (update.b.ndim - 1), width_axes or None)
        values.extend((update.a, update.b, update.key))
        specs.extend((jax.tree.map(lambda _, sp=a_spec: sp, update.a),
                      jax.tree.map(lambda _, sp=b_spec: sp, update.b),
                      None if update.key is None else P()))
    values.append(sizes)
    specs.append(P())
    return tuple(values), tuple(specs)


def unpack_share_updates(updates: tuple[LowRank | None, ...], rest: tuple
                         ) -> tuple[tuple[LowRank | None, ...], jax.Array]:
    """Rebuild local `LowRank` updates and `sizes` from the packed `share_extra` operands."""
    cursor = iter(rest)
    local_updates = tuple(
        None if update is None else LowRank(update.site, next(cursor), next(cursor), next(cursor))
        for update in updates)
    return local_updates, next(cursor)


__all__ = ["LowRank", "LowRankSite", "PriorGated", "bank_axes", "gated_b_spec", "paired_gated_updates",
           "prior_gated_product", "prior_product", "share_extra", "unpack_share_updates", "wide_combine"]
