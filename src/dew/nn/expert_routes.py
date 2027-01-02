"""Dew: a mixture of experts' slot routing, each a rule bound with its own reverse: the slots sorted into the
experts' order (`expert_order`) and back (`_permute`, `_inverted`), each slot's token row read in that
order (`_routes`), each token's routed rows weighed and summed back into it (`_combined_routes`), and each
row's slots so (`_slot_sums`, a combined exchange's pairs'), no scatter of rows either way (`dew.nn.moe`'s
dispatch reads them); the rows a dispatch hands its projections, read where they lie (`Gathered`); and the
rows of some of its groups apart from the others' (`Groups`), a group an expert or, over an adapter set, an
expert and an adapter (`Variants`)."""

import contextlib
import contextvars
import dataclasses
import functools
import math
from collections.abc import Callable, Iterable, Iterator
from typing import NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from flax.typing import Dtype
from jax.custom_derivatives import zero_from_primal

from dew import _cache
from dew._records import scoped
from dew.mesh import STAGE_AXIS, logical_spec, mesh_axes, spec_axes

from .derivatives import Realization, Statement, bind
from .kernels import formats
from .kernels.combined import Combined, combined_dtype, summed_routes, weighted
from .kernels.grouped_rows import Gather, gather_rows, rows_taken_oob
from .kernels.routed import ROUTED, gather_dot, gather_sum, routed_kernel, routes_summed
from .kernels.selection import portable
from .precision import at_least_fp32, rounded_operand, widened
from .sharding import (
    checked,
    explicit_placement,
    launched_whole,
    mapped_part,
    spec_partitions,
    varying,
    with_partitions,
)


def _permutation(*, padded: bool):
    """Sort orders are bijections. Block layouts have holes in either
    direction, named by the row count and filled with zero."""
    mode = "fill" if padded else "promise_in_bounds"

    def meaning(x, permutation, inverse):
        del inverse
        if not x.shape[0]:
            return jnp.zeros((*permutation.shape, *x.shape[1:]), x.dtype)
        return x.at[permutation].get(mode=mode, fill_value=0, wrap_negative_indices=False)

    def rows(x, permutation, inverse):
        del inverse
        if not x.shape[0]:
            return jnp.zeros((*permutation.shape, *x.shape[1:]), x.dtype)
        if padded and x.ndim == 2 and x.shape[1] > 0 and permutation.ndim == 1 and permutation.shape[0] > 0:
            table = permutation[:, None]
            if routed_kernel(x, table) == 'rime':
                return gather_sum(x, table)
        return x.at[permutation].get(mode=mode, fill_value=0, wrap_negative_indices=False)

    def pulled(saved, operands, cotangent, live):
        del saved
        return tuple(rows(cotangent, operands[2], operands[1]) if index == 0
                     else zero_from_primal(operands[index]) for index in live)

    return bind(Statement("test_an_expert_permutation_holds_every_order", meaning=meaning),
                Realization(rows, pulled=pulled))


_permute = _permutation(padded=False)
padded_rows = _permutation(padded=True)


class ExpertOrder(NamedTuple):
    """Slots in their experts' order (`expert_order`), with the edges and inverse a fused launch found beside
    it (`routed_order`), which the order otherwise finds where a caller reads them (`edges`, `inverse`)."""

    slots: jax.Array
    """The slot at each place, int32."""
    ids: jax.Array
    """Its expert, as the sort leaves the ids it ordered: no gather of them by `slots`."""
    found_edges: jax.Array | None = None
    """`edges` as a fused launch found them, None where none did."""
    found_inverse: jax.Array | None = None
    """`inverse` as a fused launch found it, None where none did."""

    def edges(self, experts: int) -> jax.Array:
        """Where each of the first `experts` experts' slots start in the order, and their end, `[experts + 1]`
        int32: found in the sorted ids by one search of the edges `0..experts`, an expert's end its
        successor's start, in int32, which holds the last edge whatever the ids' dtype: a count of them
        (`jnp.bincount`) adds one atomically for each slot, into zeros a GPU writes or copies for each count.
        The one edges primitive of an expert order (`runs`, the native order's meaning)."""
        if self.found_edges is not None:
            return self.found_edges
        return jnp.searchsorted(self.ids.astype(jnp.int32), jnp.arange(experts + 1, dtype=jnp.int32),
                                method="scan_unrolled").astype(jnp.int32)

    def runs(self, experts: int) -> tuple[jax.Array, jax.Array]:
        """Where each of the first `experts` experts' slots start in the order and how many it has,
        `[experts]` int32 (`edges`)."""
        edges = self.edges(experts)
        return edges[:-1], edges[1:] - edges[:-1]

    def inverse(self) -> jax.Array:
        """The slots back in their own order (`_inverted` of `slots`)."""
        return _inverted(self.slots) if self.found_inverse is None else self.found_inverse


def expert_order(ids: jax.Array, bound: int) -> ExpertOrder:
    """The slots of `ids`, expert ids in `[0, bound]` (a dropped slot's sentinel `bound` among them), sorted
    by expert and each expert's by slot, keyed as the unsigned integers of the fewest of 16 and 32 bits that
    hold them: XLA's GPU sort runs an unsigned or 32-bit key beside its order as one radix sort (CUB's) and a
    signed 16-bit one, a router's int16 ids, as a bitonic network of stages over every element."""
    keys = ids.astype(jnp.uint16 if bound <= jnp.iinfo(jnp.uint16).max else jnp.uint32)
    ordered, slots = jax.lax.sort((keys, jnp.arange(ids.size, dtype=jnp.int32)), num_keys=1)
    return ExpertOrder(slots, ordered.astype(ids.dtype))


def routed_order(ids: jax.Array, bound: int) -> ExpertOrder:
    """`ids` in expert order (`expert_order`), its edges and inverse found beside it by one fused
    `rime.expert_order` launch where the installed Rime's schema has it and its target planner admits it,
    else found where a caller reads them (`ExpertOrder.edges`, `inverse`)."""
    from dew._rime import rows_dispatch as _rows_dispatch
    from dew._rime.composites import common as rime_common, rows as rime_rows
    from dew.nn.kernels import generation

    if (rime_rows.EXPERT_ORDER and ids.ndim == 1 and ids.size > 0 and bound > 0
            and generation.rime_at_least(8, 0) and launched_whole(ids)):
        launch = rime_common.launch(rime_rows.expert_order, ids, experts=bound)
        if _rows_dispatch.rime_planned(launch, lambda op, sm: op.declined(sm)):
            slots, sorted_ids, bounds, inverse = rime_rows.expert_order(ids, experts=bound)
            return ExpertOrder(slots, sorted_ids.astype(ids.dtype), bounds, inverse)
    return expert_order(ids, bound)


def slot_tokens(order: jax.Array, top_k: int) -> jax.Array:
    """The token of each slot of `order`, `top_k` slots a token. A slot is no negative number, whose floor XLA
    would find by a comparison launched on its own."""
    return jax.lax.div(order, jnp.asarray(top_k, order.dtype))


def _landed(rows: jax.Array, slots: jax.Array) -> jax.Array:
    """Scatter a permutation of the rows, writing each destination exactly once."""
    return jnp.empty_like(rows).at[slots].set(rows, unique_indices=True, wrap_negative_indices=False)


def _inverted(order: jax.Array) -> jax.Array:
    """The inverse of the permutation `order` (`inverted[order] == arange`), each place written once and none
    read as a negative one."""
    return _landed(jnp.arange(order.size, dtype=order.dtype), order)


def _local_capacity_positions(indices: jax.Array, num_experts: int) -> tuple[jax.Array, jax.Array]:
    local_len, top_k = indices.shape[-2], indices.shape[-1]
    flat = indices.reshape(-1, local_len * top_k)

    def queued(ids: jax.Array) -> tuple[ExpertOrder, jax.Array, jax.Array]:
        order = expert_order(ids, num_experts)
        return order, *order.runs(num_experts)

    order, starts, counts = jax.vmap(queued)(flat)
    places = jnp.arange(local_len * top_k) - jnp.take_along_axis(starts, order.ids, axis=-1)
    positions = jax.vmap(_landed)(places, order.slots)
    return positions.reshape(indices.shape), counts


def capacity_positions(indices: jax.Array, num_experts: int,
                       capacity_factor: float) -> tuple[jax.Array, int]:
    """Each routed slot's place in its expert's queue, and how many places a
    queue keeps.

    `indices` is `[..., length, top_k]`, each leading row one sequence. A
    sequence queues its slots at each expert in token order (a token's choices
    are distinct experts). A queue keeps MaxText's `expert_capacity_per_batch`
    (`layers/moe.py` `generate_masks`): `max(ceil(length * top_k / num_experts)
    * capacity_factor, capacity_factor)`, truncated. Counting within a sequence
    makes the dropped slots a property of the batch and not of its placement;
    under Explicit sequence sharding, each shard walks locally and adds exact
    earlier-shard count prefixes so no full `[..., length, top_k]` index gather
    is needed (row 17826).
    """
    *_, length, top_k = indices.shape
    capacity = int(max(math.ceil(length * top_k / num_experts) * capacity_factor, capacity_factor))
    placed = explicit_placement(jax.typeof(indices))
    if placed is None:
        return _local_capacity_positions(indices, num_experts)[0], capacity
    parts = spec_partitions(placed.spec, indices.ndim)
    explicit = set(placed.mesh.explicit_axes)
    topk_axes = tuple(name for name in mesh_axes(parts[-1]) if name in explicit)
    work_spec = with_partitions(placed.spec, (*parts[:-1], None)) if topk_axes else placed.spec
    work = (jax.sharding.reshard(indices, jax.sharding.NamedSharding(placed.mesh, work_spec))
            if topk_axes else indices)
    manual = frozenset(name for name in spec_axes(work_spec) if name in explicit)
    if not manual:
        positions = _local_capacity_positions(work, num_experts)[0]
    else:
        seq_axes = tuple(name for name in mesh_axes(parts[-2]) if name in explicit)
        shards = math.prod(placed.mesh.shape[name] for name in seq_axes)
        map_spec = mapped_part(work_spec, manual)

        def per_shard(local_indices: jax.Array) -> jax.Array:
            local_pos, counts = _local_capacity_positions(local_indices, num_experts)
            if not seq_axes:
                return local_pos
            totals = counts[None]
            for seq_axis in reversed(seq_axes):
                totals = jax.lax.all_gather(totals, seq_axis, axis=0, tiled=True)
            index = jnp.asarray(0, jnp.int32)
            for seq_axis in seq_axes:
                index = index * placed.mesh.shape[seq_axis] + jax.lax.axis_index(seq_axis)
            earlier = (jnp.arange(shards, dtype=jnp.int32) < index)[:, None, None]
            offset = jnp.sum(jnp.where(earlier, totals, 0), axis=0, dtype=local_pos.dtype)
            local_flat = local_indices.reshape(-1, local_indices.shape[-2] * top_k)
            return local_pos + jnp.take_along_axis(offset, local_flat, axis=-1).reshape(local_indices.shape)

        positions = jax.shard_map(per_shard, mesh=placed.mesh, in_specs=map_spec, out_specs=map_spec,
                                  axis_names=manual, check_vma=False)(work)
    if topk_axes:
        positions = jax.sharding.reshard(positions, jax.sharding.NamedSharding(placed.mesh, placed.spec))
    return positions, capacity


def _routes(tokens: jax.Array, rows: jax.Array, table: jax.Array) -> jax.Array:
    """Each slot's token row (`tokens[rows]`: `rows` the slots' tokens in the experts' order (`slot_tokens`
    of the sorted slots `order`), and `table` each token's `top_k` slots, `[tokens, top_k]`, the order's
    inverse), bound with a reverse that reads each route's cotangent at its slot (`table`) and sums a
    token's `top_k` in at least fp32, rounded once: no scatter, where JAX's transpose of the gather adds
    every route's row into its token atomically."""
    return _routed(tokens, rows, table)


def _routes_value(tokens: jax.Array, rows: jax.Array, table: jax.Array) -> jax.Array:
    """`_routes`' value: the rows as they are."""
    del table
    return tokens[rows]


def _routes_meaning(tokens: jax.Array, rows: jax.Array, table: jax.Array) -> jax.Array:
    """`_routes`' meaning: the gather of the rows widened (exact either way), whose transpose sums each
    token's routes wide (`gemm.rows_gathered_wide`'s)."""
    return _routes_value(widened(tokens), rows, table).astype(tokens.dtype)


def _routes_pulled(saved, operands, cotangent, live) -> tuple:
    """`_routes`' reverse: the cotangent's rows at their slots, a token's `top_k` summed wide."""
    del saved
    tokens, _, table = operands

    def cotangent_of(index: int):
        if index:
            return zero_from_primal(operands[index])
        return routes_summed(cotangent, table, tokens.dtype)

    return tuple(cotangent_of(index) for index in live)


_routed = bind(Statement("test_an_expert_routes_gather_holds_every_order", meaning=_routes_meaning),
               Realization(_routes_value, pulled=_routes_pulled))


def _combined_routes(projected: jax.Array, weights: jax.Array, order: jax.Array, inverse: jax.Array,
                     initial: jax.Array | None = None, *, wide: bool = False) -> jax.Array:
    """Each token's routes' rows weighed and summed (`[tokens, width]`): `projected` the routes' rows in the
    experts' order (`[tokens * top_k, width]`), `weights` each token's routes' (`[tokens, top_k]`), `order`
    the sorted slots and `inverse` its inverse; after `initial` (`[tokens, width]`, a mixture's shared
    experts' output) where given, the sum's first term; at least fp32, rounded once to the rows' dtype (or
    kept wide when `wide` defers the final round until another linear term joins). Its rows are read at their
    slots where it sums them, no `[tokens, top_k, width]` copy of them in slot order made, and its reverse
    reads the token's cotangent at each sorted row (`order`), no scatter of them either, the initial's
    cotangent the token's own."""
    combine = _combined_wide if wide else _combined
    return combine(projected, weights, order, inverse, *(() if initial is None else (initial,)))


def _sums_after(scatter, refused: bool) -> bool:
    """Whether a down projection given `scatter` sums a `combined.Combined` after its product
    (`_combined_with`): where its product takes none in its call (`refused`: a packed or recipe's bank, a
    stacked layer, a bias's epilogue), or its rows lie in an order of their own (`Combined.places`)."""
    return isinstance(scatter, Combined) and (refused or scatter.places is not None)


def _combined_with(projected: jax.Array, combine: Combined) -> jax.Array:
    """`projected`'s rows weighed and summed into their tokens as `combine` states them (`_combined_routes`),
    after its `initial`, each read at its place where they lie in an order of their own (`Combined.places`,
    `_combined_padded_with`): a down projection's that takes no `combined.Combined` in its own call."""
    if combine.places is not None:
        return _combined_padded_with(projected, combine, *combine.places)
    return _combined_routes(projected, combine.weights, combine.order, combine.table.ravel(),
                            combine.initial, wide=combine.wide)


def _combined_table(projected: jax.Array, inverse: jax.Array, shape: tuple[int, ...],
                    place: jax.Array | None) -> jax.Array:
    """Each token's route slots in `projected`: plain `inverse`, or mapped through padded `place`."""
    table = inverse.reshape(shape)
    if place is None:
        return table
    return place.at[table].get(mode="fill", fill_value=projected.shape[0], wrap_negative_indices=False)


def _combined_meaning(projected: jax.Array, weights: jax.Array, order: jax.Array, inverse: jax.Array,
                      *rest: jax.Array, wide: bool = False, padded: bool = False) -> jax.Array:
    """`_combined_routes`' meaning: the routes' rows at their slots, weighed and summed wide after the
    `initial` term where given (with OOB zero-fill when `padded` maps slots through block layout), kept in
    that accumulator where `wide`."""
    del order
    place, initial = (rest[1], rest[2:]) if padded else (None, rest)
    table = _combined_table(projected, inverse, weights.shape, place)
    out_dtype = (combined_dtype(projected.dtype, weights.dtype, *(each.dtype for each in initial)) if wide
                 else None)
    return weighted(projected, table, weights, *initial, out_dtype=out_dtype, oob_fill=padded)


def _combined_value(projected: jax.Array, weights: jax.Array, order: jax.Array, inverse: jax.Array,
                    *rest: jax.Array, wide: bool = False, padded: bool = False) -> jax.Array:
    """`_combined_routes`' value: delegates forward combine routing to `kernels.combined.summed_routes`."""
    del order
    place, initial = (rest[1], rest[2:]) if padded else (None, rest)
    table = _combined_table(projected, inverse, weights.shape, place)
    return summed_routes(projected, table, weights, next(iter(initial), None), wide=wide, oob_fill=padded)


def _combined_pulled(saved, operands, cotangent, live, *, padded: bool = False) -> tuple:
    """`_combined_routes`' reverse: each sorted (or block-padded) row's cotangent its token's times its
    weight, and each weight's its token's cotangent against its route's row, both wide and rounded once."""
    del saved
    projected, weights, order, inverse, *rest = operands
    rows, top_k = weights.shape
    # The forward's accumulator, a wide sum's cotangent read whole.
    wide = at_least_fp32(projected.dtype, weights.dtype, cotangent.dtype)
    summed = cotangent.astype(wide)
    init_index = 6 if padded else 4

    def cotangent_of(index: int):
        if index == 0:
            if padded:
                source = rest[0]
                valid = source < order.shape[0]
                slot = order[jnp.where(valid, source, 0)]
                weighted_ct = summed[slot_tokens(slot, top_k)] * weights.astype(wide).ravel()[slot][:, None]
                return jnp.where(valid[:, None], weighted_ct, jnp.zeros((), wide)).astype(projected.dtype)
            return (summed[slot_tokens(order, top_k)] * weights.astype(wide).ravel()[order][:, None]).astype(
                projected.dtype)
        if index == 1:
            table = _combined_table(projected, inverse, (rows, top_k), rest[1] if padded else None)
            if routed_kernel(projected, table, against=cotangent, output=weights.dtype) == 'rime':
                return gather_dot(projected, table, cotangent, dtype=weights.dtype)

            def dotted(projected, summed):
                slots = (rows_taken_oob(projected, table.ravel()) if padded
                         else projected[inverse]).reshape(rows, top_k, projected.shape[-1]).astype(wide)
                return jnp.sum(slots * summed[:, None, :], axis=-1).astype(weights.dtype)

            return portable(ROUTED, dotted, projected, summed)
        if index == init_index:
            # The initial term's, the token's own.
            return cotangent.astype(operands[init_index].dtype)
        return zero_from_primal(operands[index])

    return tuple(cotangent_of(index) for index in live)


_combined = bind(Statement("test_an_expert_routes_combine_holds_every_order", meaning=_combined_meaning),
                 Realization(_combined_value, pulled=_combined_pulled))
_combined_wide = bind(
    Statement("test_an_expert_routes_combine_holds_every_order",
              meaning=functools.partial(_combined_meaning, wide=True)),
    Realization(functools.partial(_combined_value, wide=True), pulled=_combined_pulled),
)
_combined_padded = bind(
    Statement("test_an_expert_routes_combine_holds_every_order",
              meaning=functools.partial(_combined_meaning, padded=True)),
    Realization(functools.partial(_combined_value, padded=True),
                pulled=functools.partial(_combined_pulled, padded=True)),
)
_combined_padded_wide = bind(
    Statement("test_an_expert_routes_combine_holds_every_order",
              meaning=functools.partial(_combined_meaning, wide=True, padded=True)),
    Realization(functools.partial(_combined_value, wide=True, padded=True),
                pulled=functools.partial(_combined_pulled, padded=True)),
)


def _combined_padded_with(projected: jax.Array, combine: Combined,
                          source: jax.Array, place: jax.Array) -> jax.Array:
    """`projected`'s rows, each at its sorted route `source` (the routes' count for a row of none), weighed
    and summed into their tokens, each route read at its row `place` (the rows' count for a route of none,
    read as zeros), no `[slots, width]` copy of them in the routes' order made (`Combined.places`)."""
    fn = _combined_padded_wide if combine.wide else _combined_padded
    return fn(projected, combine.weights, combine.order, combine.table.ravel(), source, place,
              *(() if combine.initial is None else (combine.initial,)))


def _slot_sums(projected: jax.Array, weights: jax.Array, rows: jax.Array, table: jax.Array) -> jax.Array:
    """Each row's slots' `projected` rows (`[slots, width]`) weighed by their `weights` (`[slots]`) and
    summed, `[rows, width]`, in at least fp32 and rounded once to the slots' dtype: `table` each row's slots
    (`[rows, k]`, the slots' count past a row's last), `rows` each slot's row (`[slots]`, the rows' count for
    a slot of none), each slot of one row at most. Bound with a reverse that reads each slot's cotangent and
    its weight's at its row, no scatter, where JAX's transpose of the table's gather adds each entry's row
    into its slot atomically: a combined exchange's pairs' sums (`moe._exchange_combined`), a landed row's
    slots of its pair."""
    return _slot_summed(projected, weights, rows, table)


def _slot_sums_value(projected: jax.Array, weights: jax.Array, rows: jax.Array, table: jax.Array
                     ) -> jax.Array:
    """`_slot_sums`' value: delegates to `rime.gather_row` (`gather_sum`, whose built-in bounds check drops
    sentinel slots >= `projected.shape[0]` without copying a zero row) when `ROUTED` chooses `'rime'`, else
    its meaning, the routed sum's portable arm."""
    slot_weights = jnp.append(weights, jnp.zeros((), weights.dtype))[table]
    if routed_kernel(projected, table, slot_weights, output=projected.dtype) == 'rime':
        return gather_sum(projected, table, slot_weights, dtype=projected.dtype)
    return portable(ROUTED, _slot_sums_meaning, projected, weights, rows, table)


def _slot_sums_meaning(projected: jax.Array, weights: jax.Array, rows: jax.Array, table: jax.Array
                       ) -> jax.Array:
    """`_slot_sums`' meaning: the table's slots' rows weighed and summed, a place past the slots none."""
    del rows
    held = jnp.concatenate([projected, jnp.zeros((1, projected.shape[-1]), projected.dtype)])
    return weighted(held, table, jnp.append(weights, jnp.zeros((), weights.dtype))[table])


def _slot_sums_pulled(saved, operands, cotangent, live) -> tuple:
    """`_slot_sums`' reverse: each slot's cotangent its row's times its weight, and its weight's its row's
    against its own row, both wide and rounded once; a slot of no row's none."""
    del saved
    projected, weights, rows, _ = operands
    wide = jnp.result_type(at_least_fp32(projected.dtype), weights.dtype)
    summed = jnp.concatenate([cotangent.astype(wide), jnp.zeros((1, cotangent.shape[-1]), wide)])[rows]

    def cotangent_of(index: int):
        if index == 0:
            return (summed * weights.astype(wide)[:, None]).astype(projected.dtype)
        if index == 1:
            return jnp.sum(projected.astype(wide) * summed, axis=-1).astype(weights.dtype)
        return zero_from_primal(operands[index])

    return tuple(cotangent_of(index) for index in live)


_slot_summed = bind(Statement("test_an_exchanges_slot_sums_hold_every_order", meaning=_slot_sums_meaning),
                    Realization(_slot_sums_value, pulled=_slot_sums_pulled))


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=("tokens", "rows", "slots", "scales", "by_token", "weights"),
    meta_fields=("token_dtype",),
)
@dataclasses.dataclass(frozen=True)
class Gathered:
    """Expert-sorted rows read where they lie: row `i` is `tokens[rows[i]]`, slot `slots[i]`, times
    `scales[i]` where a dispatch scales its input (Llama 4's `scale_inputs`: each slot's routing weight)
    (`_sorted_locally`'s slots, for a project that takes them: `expert_dispatch`'s `gathered_project`). The
    expert projections multiply them through the template's gathered rows (`gemm.gemm`'s `gather`: each
    slot's token read where it lies, no sorted copy of the tokens made, row 1376), a
    scale in the product's prologue on the rows so read (row 12306), any other use reading them gathered
    (`gathered`); the last projection writes each row at its slot (`gemm.gemm`'s `scatter`), the slots in
    token order, or, with no `slots`, its rows in the experts' order as they lie (a dropping combined
    dispatch's, which sums them at their slots), or, `slots` a `combined.Combined`, its rows weighed and
    summed into their tokens in its own call (a combined dispatch's). `by_token`, `[tokens, top_k]`, each
    token's rows (the gather's inverse), where the dispatch states it: the rows' cotangent read at them and
    summed back into each token wide (`gemm.gemm`'s `gathered`, `routed.routes_summed`), no scatter of its
    routes' rows into it (row 16705). `weights` are the rows' routing weights where the projection takes them
    into its hidden rows (`WeighsHidden`). `token_dtype`, when set, records the original narrow token dtype
    after `expert_shares.widened_rows` widens `tokens` for fp32 gradient reduction across shards."""

    tokens: jax.Array
    rows: jax.Array | Gather
    slots: jax.Array | Combined | None
    scales: jax.Array | None = None
    by_token: jax.Array | None = None
    weights: jax.Array | None = None
    token_dtype: jnp.dtype | None = None


@runtime_checkable
class WeighsHidden[Parameters](Protocol):
    """An expert projection that multiplies each row's routing weight (`Gathered.weights`) into its hidden
    row, where `weighs_hidden`: one that rounds the hidden rows after, at scales no weight passes through."""

    @property
    def weighs_hidden(self) -> bool: ...

    def __call__(self, tokens: jax.Array | Gathered, sizes: jax.Array, expert_ids: jax.Array,
                 parameters: Parameters) -> tuple[jax.Array, tuple[jax.Array, ...]]: ...


def weighs_hidden(project: Callable) -> bool:
    """Whether `project` takes its rows' routing weights into its hidden rows (`WeighsHidden`)."""
    return isinstance(project, WeighsHidden) and project.weighs_hidden


@runtime_checkable
class ZeroesUngrouped(Protocol):
    """An expert projection whose rows in no group come back zeros, where `zeroes_ungrouped` (each device's
    own rows laid among zeros, `own_experts.OwnExperts`): a combine reading a dropped slot's row (its id past
    every expert's, a capacity's) adds nothing of it."""

    @property
    def zeroes_ungrouped(self) -> bool: ...


def zeroes_ungrouped(project: Callable) -> bool:
    """Whether `project`'s rows in no group come back zeros (`ZeroesUngrouped`)."""
    return isinstance(project, ZeroesUngrouped) and project.zeroes_ungrouped


def weighed_by(project: Callable, weights: jax.Array) -> tuple[jax.Array | None, jax.Array]:
    """The routing `weights` a dispatch hands `project` with its rows, None where it takes none, and those its
    combine sums the projected rows by: ones where the projection weighed them (`WeighsHidden`)."""
    if weighs_hidden(project):
        return weights, jnp.ones_like(weights)
    return None, weights


def gathered(x: jax.Array | Gathered) -> jax.Array:
    """`x`'s rows, gathered where they are `Gathered`, each times its scale rounded in the original token
    dtype (preserving straight-through fp32 gradients when widened for sharded reduction)."""
    if not isinstance(x, Gathered):
        return x
    # Rows stating each token's routes (`Gathered.by_token`) gathered with their reverse (`_routes`): no
    # scatter of the rows' cotangent into the tokens.
    row_idx = gather_rows(x.rows)
    rows = x.tokens[row_idx] if x.by_token is None else _routes(x.tokens, row_idx, x.by_token)
    if x.scales is None:
        return rows
    orig_dt = jnp.dtype(rows.dtype) if x.token_dtype is None else x.token_dtype
    scales = x.scales if jnp.can_cast(x.scales.dtype, orig_dt) else rounded_operand(x.scales, orig_dt)
    scaled = rows * scales[:, None].astype(rows.dtype)
    return scaled if jnp.can_cast(scaled.dtype, orig_dt) else rounded_operand(scaled, orig_dt)


def _whole_rows(x: jax.Array | Gathered | formats.MxFp8, compute: Dtype) -> jax.Array:
    """`x`'s rows whole in `compute`: gathered where read where they lie, decoded where quantized."""
    return x.decoded(compute) if isinstance(x, formats.MxFp8) else jnp.asarray(gathered(x), compute)


def _rows_at(x: jax.Array | Gathered | formats.MxFp8, order: jax.Array, slots: jax.Array | None = None
             ) -> Gathered | formats.MxFp8:
    """`x`'s rows in `order` (a permutation of them), read where `x`'s lie, each landing at its entry of
    `slots` where given (`Gathered`); a quantized exchange's as their codes and scales."""
    if isinstance(x, formats.MxFp8):
        return formats.MxFp8(x.codes[order], x.scales[order])
    placed = _inverted(order)
    if not isinstance(x, Gathered):
        return Gathered(x, order, slots, by_token=placed[:, None])
    reordered = gather_rows(x.rows)[order]
    next_rows = (Gather(reordered, 1, in_range=True)
                 if isinstance(x.rows, Gather) and x.rows.in_range else reordered)
    return Gathered(x.tokens, next_rows, slots,
                    None if x.scales is None else x.scales[order],
                    None if x.by_token is None else placed[x.by_token],
                    None if x.weights is None else x.weights[order], token_dtype=x.token_dtype)


def expert_axes(experts: int, mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None
                ) -> tuple[str, ...]:
    """The mesh axes a bank of `experts` experts splits them over, as the rules place its `exp` dimension on
    `mesh` (the one in context by default; `dew.mesh.DEFAULT_RULES`: the expert axis and fsdp together where
    both divide them, else either), in their order: an exchange of its rows runs over them, each device
    holding the contiguous run of experts its linear index over them names (`exchanged`, `Groups.first`), so
    a bank split over fsdp is never gathered whole for a use (rows 16442, 16509)."""
    return mesh_axes(spec_partitions(logical_spec(('exp',), (experts,), mesh=mesh), 1)[0])


EXPERT_DISPATCHES = ('auto', 'global', 'exchange')
"""The dispatches a mixture states (`dew.nn.moe.expert_dispatch`): 'auto' resolved by its placement
(`resolved_dispatch`), the global dispatch, or the exchange."""


def exchanges(num_experts: int, shards: int) -> bool:
    """Whether `num_experts` experts over `shards` expert shards exchange their tokens: the devices of the
    axes the rules split them over (`expert_axes`: the expert axis, fsdp, or both), more than one and
    dividing them, each shard holding whole experts."""
    return shards > 1 and not num_experts % shards


def resolved_dispatch(dispatch: str, num_experts: int, shards: int) -> str:
    """The dispatch `dispatch` names for `num_experts` experts over `shards` expert shards: 'auto' the
    exchange where they exchange (`exchanges`), the global dispatch anywhere else, either other as named."""
    if dispatch == 'auto':
        return 'exchange' if exchanges(num_experts, shards) else 'global'
    return dispatch


def exchange_axes(dispatch: str, experts: int, placed: tuple[str, ...],
                  mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh) -> tuple[str, ...]:
    """The mesh axes a bank of `experts` experts whose mixture states `dispatch` (`sharding.ExpertBox`),
    its experts placed over `placed`, has its rows exchanged over on `mesh`: the leading part of the axes the
    rules split its experts over (`expert_axes`) it is placed over, where the dispatch resolves to the
    exchange there (`resolved_dispatch`), each device reading its own experts where they lie; none where it
    resolves to the global dispatch, which gathers the bank whole for each use (row 19577: a run's memory
    counted a globally dispatched bank as exchanged). The one decision `dew.nn.moe.expert_dispatch` takes,
    which a run's memory (`dew.training.memory`) and its placement read for a placed bank."""
    axes = expert_axes(experts, mesh)
    held = placed if placed == axes[:len(placed)] else ()
    shards = math.prod(mesh.shape[axis] for axis in held)
    return held if resolved_dispatch(dispatch, experts, shards) == 'exchange' else ()


def exchanged() -> tuple[str, ...]:
    """The mesh axes the expert exchange tracing runs over (`expert_axes`), none outside one: what
    `dew.nn.moe`'s map of it binds (`_cache.EXCHANGED`)."""
    return _cache.EXCHANGED.value


def rows_split() -> tuple[str, ...]:
    """The mesh axes the expert dispatch tracing splits the routed rows over, none outside one: what
    `dew.nn.moe`'s map binds (`_cache.ROWS_SPLIT`)."""
    return _cache.ROWS_SPLIT.value


def rows_over() -> tuple[str, ...]:
    """The manual mesh axes an expert's routed rows lie split over where a product of them is traced, over
    which a statistic of its rows is one, as a Dense's over its batch: those an enclosing map splits the rows
    over (`row_placement`'s varying ones, a checked map's exactly), then those the dispatch's own map splits
    them over, in its order (`rows_split`); neither a pipeline's stage, whose devices run other layers, nor
    the exchange's (`exchanged`), whose devices hold other experts (row 21633)."""
    split = rows_split()
    outer = tuple(axis for axis in row_placement().varying if axis not in split)
    return tuple(axis for axis in (*outer, *split) if axis != STAGE_AXIS and axis not in exchanged())


def row_order(spec: jax.sharding.PartitionSpec, shape: tuple[int, ...],
              mesh: jax.sharding.AbstractMesh) -> tuple[str, ...] | None:
    """The mesh axes `spec` splits routed positions of `shape` over, in the order whose devices' row-major
    index orders their slices of the positions' row-major order, where each device's slice is one run of it:
    no dimension before the outermost split one holds more than one position, and none after the innermost
    one is split. None where a slice is several runs (a sequence split under several batch rows each device
    holds)."""
    axes = [mesh_axes(entry) for entry in spec_partitions(spec, len(shape))]
    held = [size // math.prod(mesh.shape[axis] for axis in each)
            for size, each in zip(shape, axes, strict=True)]
    runs = any(all(held[at] == 1 for at in range(outer))
               and all(held[at] == shape[at] for at in range(outer + 1, len(shape)))
               for outer in range(len(shape)))
    return tuple(axis for each in axes for axis in each) if runs else None


class RowPlacement(NamedTuple):
    """Manual mesh axes classified as input-varying or input-replicated in the enclosing expert scope."""

    varying: tuple[str, ...] = ()
    replicated: tuple[str, ...] = ()


_ROW_PLACEMENT: contextvars.ContextVar[RowPlacement | None] = _cache.outside_pricing(
    contextvars.ContextVar("dew_expert_row_placement", default=None))
"""Manual mesh axes along which the enclosing expert dispatch or share map varies or replicates its input
rows (`row_placement`, `with_row_axes`), carried across unchecked maps so adapter dropout folds only over
input-varying axes and never over replicated output-column splits."""


def input_operands(x: jax.Array | Gathered | formats.MxFp8) -> tuple:
    """The input-side tensors of `x`, excluding `Gathered.slots` output landing metadata (`Combined.initial`)
    so VMA inspection reads only input variance."""
    return (x.tokens, x.rows, x.scales) if isinstance(x, Gathered) else (x,)


def row_placement() -> RowPlacement:
    """Manual mesh axes classified as input-varying or input-replicated in the enclosing expert scope."""
    held = _ROW_PLACEMENT.get()
    return RowPlacement() if held is None else held


def entered_rows(operands: tuple, mesh: jax.sharding.AbstractMesh) -> RowPlacement:
    """The placement of an expert map's input rows over the manual axes enclosing it (`mesh`'s), its
    `operands` their input tensors (`input_operands`): exact from `sharding.varying` where the map is checked,
    an axis they vary along varying and the rest replicated; else the enclosing expert scope's
    (`row_placement`), no unchecked axis guessed. The one classification every expert map's entry reads: the
    dispatch's and a map over shares of a bank's (`expert_shares.on_shares`), each declaring beside it only
    the placement it changes."""
    outer = frozenset(mesh.manual_axes)
    if not outer:
        return RowPlacement()
    if checked():
        var = varying(*operands) & outer
        return RowPlacement(tuple(sorted(var)), tuple(sorted(outer - var)))
    return row_placement()


@contextlib.contextmanager
def with_row_axes(varying: Iterable[str] = (), *, replicated: Iterable[str] = (),
                  over: Iterable[str] = ()) -> Iterator[None]:
    """Record input-varying and input-replicated manual axes for the enclosing expert scope."""
    cur = row_placement()
    add_var = frozenset(varying)
    add_rep = (frozenset(replicated) | frozenset(over)) - add_var
    merged = RowPlacement(tuple(sorted((frozenset(cur.varying) - add_rep) | add_var)),
                          tuple(sorted((frozenset(cur.replicated) - add_var) | add_rep)))
    if merged == cur:
        yield
        return
    with scoped(_ROW_PLACEMENT, merged):
        yield


@contextlib.contextmanager
def rows_placed(positions: jax.sharding.PartitionSpec) -> Iterator[None]:
    """Within the block, the placement over the manual axes of the map enclosing it of every expert layer's
    routed positions (its input's leading dimensions: `P("data", "sequence")` for rows `[batch, sequence,
    width]` a map splits so), as the map's `in_specs` lay its input, an entry past them unread: what a
    quantization rule tiling each expert's rows in their positions' order reads (`global_positions`), which a
    map that splits the positions into several runs a device states, as it alone knows them (row 21633). A
    context JAX keys its traces on (`_cache.ROWS_PLACED`): a step traced under one placement, or none, is
    traced again under another."""
    with _cache.ROWS_PLACED(new_value=positions):
        yield


def global_positions(shape: tuple[int, ...], varying: tuple[str, ...]) -> jax.Array:
    """Each routed position's place (`shape`, the positions an enclosing map varying over `varying` hands this
    device) in the row-major order of every position of the map's (int32 `shape`): as its stated placement
    lays them (`rows_placed`); stated none, where one axis splits them and every dimension but the last holds
    one position here, its devices in their order, each one run of the positions whichever dimension it
    splits; their own order where no axis does. Refused where the map splits them otherwise and states
    nothing: the order its devices' runs stand in is no device order's (row 21633)."""
    from dew.mesh import LayoutRefused

    split = tuple(axis for axis in varying if axis != STAGE_AXIS)
    held, stated = math.prod(shape), _cache.ROWS_PLACED.value
    if stated is None:
        if not split:
            return jnp.arange(held, dtype=jnp.int32).reshape(shape)
        if len(split) == 1 and all(size == 1 for size in shape[:-1]):
            first = jax.lax.axis_index(split[0]) * held
            return (first + jnp.arange(held, dtype=jnp.int32)).reshape(shape)
        raise LayoutRefused(f"a quantization rule tiles each expert's rows in their positions' order, and an "
                            f"enclosing map splits the positions {shape} over {split}, in an order no device "
                            "order tells: state it, dew.nn.moe.rows_placed(P(...)) as the map's in_specs lay "
                            "them")
    sizes = jax.sharding.get_abstract_mesh().shape
    places = jnp.zeros((), jnp.int32)
    entries = spec_partitions(stated, len(shape))[:len(shape)]
    for at, (size, entry) in enumerate(zip(shape, entries, strict=True)):
        axes = mesh_axes(entry)
        start = jax.lax.axis_index(axes) * size if axes else 0
        coordinate = (start + jnp.arange(size, dtype=jnp.int32)).reshape(
            [size if each == at else 1 for each in range(len(shape))])
        places = places * size * math.prod(sizes[axis] for axis in axes) + coordinate
    return jnp.broadcast_to(places, shape).astype(jnp.int32)


class RowRun(NamedTuple):
    """Some groups' rows of a dispatch's, first and contiguous in `order` (a permutation of every row, so a
    product lands each at its place by it), `sizes` each group's count of them."""

    order: jax.Array
    sizes: jax.Array


@dataclasses.dataclass(frozen=True)
class Groups:
    """Some of a dispatch's `count` groups, by their `ids` in order."""

    ids: tuple[int, ...]
    count: int

    def first(self, own: int) -> jax.Array | int:
        """The first group of a caller holding `own` of them: an exchange's device its own experts', at its
        linear index over the exchange's axes (`exchanged`)."""
        return 0 if own == self.count else jax.lax.axis_index(exchanged()) * own

    def local(self, own: int) -> tuple[jax.Array, jax.Array]:
        """Each of `ids` among a caller's `own` groups, clipped into them, and whether it holds it."""
        ids = jnp.asarray(self.ids, jnp.int32) - self.first(own)
        held = jnp.clip(ids, 0, own - 1)
        return held, ids == held

    def parted(self, sizes: jax.Array, rows: int) -> tuple[RowRun, RowRun]:
        """A dispatch's `rows`, sorted by group as `sizes` counts them, in two runs: the other groups',
        counted as the dispatch counts its groups with these empty, and these groups' (those of an
        exchange's device's own), counted one of `ids` each. Each row is of one of the two, or past every
        group of both."""
        held, here = self.local(sizes.shape[0])
        counts = jnp.where(here, sizes[held], 0).astype(jnp.int32)
        ends = jnp.cumsum(sizes).astype(jnp.int32)
        total = ends[-1]
        # A group another device owns counts no row, and starts where this one's rows do or end.
        below = jnp.asarray(self.ids, jnp.int32) < self.first(sizes.shape[0])
        starts = jnp.where(here, ends[held] - counts, jnp.where(below, 0, total))
        done = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(counts).astype(jnp.int32)])
        place = jnp.arange(rows, dtype=jnp.int32)
        find = functools.partial(jnp.searchsorted, side='right', method='scan_unrolled')
        # The others' rows close over these groups' before them; these groups' follow, then every row of none.
        others = place + done[find(starts - done[:-1], place)]
        apart = total - done[-1]
        at = place - apart
        group = jnp.minimum(find(done[1:], at), len(self.ids) - 1)
        order = jnp.where(place < apart, others,
                          jnp.where(place < total, at - done[group] + starts[group], place))
        rest = sizes.at[jnp.where(here, held, sizes.shape[0])].set(0, mode='drop')
        return RowRun(order, rest), RowRun(jnp.roll(order, -apart), counts)


@dataclasses.dataclass(frozen=True)
class Variants:
    """An adapter set's rows over an expert layer: `count` variants of each expert, its adapters in turn and
    then the base alone, and the variant of each row of the call (`rows`, `[batch]`, -1 the base's)."""

    count: int
    rows: jax.Array

    def groups(self, indices: jax.Array, experts: int) -> jax.Array:
        """The group of each slot of `indices` (`[batch, ..., top_k]`, `experts` a dropped one's): its
        expert's variant its row names, an expert's variants contiguous, so a device holding some experts
        holds their every variant."""
        if indices.shape[0] != self.rows.shape[0]:
            raise ValueError(f"an expert layer routes {indices.shape[0]} rows, not the {self.rows.shape[0]} "
                             "the call's adapters name, so its rows' adapters are unknown")
        named = jnp.where(self.rows < 0, self.count - 1, self.rows).astype(jnp.int32)
        slots = indices.astype(jnp.int32)
        return jnp.where(slots < experts,
                         slots * self.count + named.reshape(-1, *(1,) * (indices.ndim - 1)),
                         experts * self.count)


def expert_sizes(sizes: jax.Array, variants: int) -> jax.Array:
    """Each expert's rows, of groups' `sizes` counting its `variants` apart (`Variants.groups`)."""
    return sizes if variants == 1 else sizes.reshape(-1, variants).sum(-1)


def _scattered(rows: jax.Array, scatter: jax.Array | Combined | None) -> jax.Array:
    """A recipe's output `rows` landed as `expert_projection`'s `scatter` says: each at its entry's row (a
    permutation), weighed and summed into its token (`Combined`), or as they are."""
    if isinstance(scatter, Combined):
        return _combined_with(rows, scatter)
    return rows if scatter is None else _landed(rows, scatter)
