"""A global expert dispatch's rows every device of some axes holds whole, the experts' banks split over them:
each device projects the rows its own experts are routed (`OwnExperts`), over the axes `own_axes` finds."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Collection, Sequence

import jax
import jax.numpy as jnp
from flax.typing import Dtype
from jax.sharding import PartitionSpec as P

from dew import _cache
from dew.mesh import LogicalAxes

from .expert_parameters import _parameter_specs, _read_parameters, banks_placed_over
from .expert_routes import (
    Gathered,
    _combined_with,
    _scattered,
    expert_axes,
    gathered,
    weighs_hidden,
    with_row_axes,
)
from .expert_rules import placed_rows, row_places
from .kernels.combined import Combined
from .precision import at_least_fp32
from .sharding import held_manual, placed_for_map


def own_axes(parameters, parameter_axes: Sequence[LogicalAxes], num_experts: int,
              mesh: jax.sharding.AbstractMesh, held: Collection[str] = ()) -> tuple[str, ...]:
    """The axes splitting a global dispatch's banks by their experts (`expert_axes`, `banks_placed_over`)
    past those a map over its rows holds (`held`, over which it reads them whole), which split none of the
    rows it projects: each device of them projects its own experts' (`OwnExperts`); none where the banks
    hold their experts whole over them."""
    left = tuple(axis for axis in expert_axes(num_experts, mesh) if axis not in held)
    return banks_placed_over(parameters, parameter_axes, left, mesh, held)


def own_projects(project: Callable, gathered_project: Callable | None, parameters,
                 parameter_axes: Sequence[LogicalAxes], num_experts: int, groups: int, output_dtype: Dtype,
                 mesh: jax.sharding.AbstractMesh, held: Collection[str] = ()
                 ) -> tuple[Callable, Callable | None]:
    """A global dispatch's `project` and `gathered_project` over its rows, past the axes a map over them holds
    (`held`): each device's own experts' (`OwnExperts`) over the axes `own_axes` finds, both, the rows a
    gathered project is handed gathered before the map, so their landing (a combine into their tokens) is
    its; as they are where it finds none."""
    own = own_axes(parameters, parameter_axes, num_experts, mesh, held)
    if not own:
        return project, gathered_project
    owned = OwnExperts(project, own, parameter_axes, num_experts, groups, output_dtype)
    return owned, None if gathered_project is None else owned


@dataclasses.dataclass(frozen=True)
class OwnExperts:
    """`project` over expert-sorted rows every device of `axes` holds whole, the experts' banks split over
    them (`own_axes`: a global dispatch's rows no axis splits, or a device's own rows over the axes its map
    leaves): a map over them, each device projecting the run of rows its own experts are
    routed, from the group sizes of the experts before them on, under their own sizes and ids and its banks
    where they lie (read as an exchange's device reads them, `_read_parameters`), each row's output laid at
    its row, the rest zeros, and the devices' summed once, each row one device's, then landed at their
    slots (`_scattered`); rows weighed and summed into their tokens (`Combined`) are summed into them on
    each device first where that moves fewer bytes (`_summed_first`), so the devices add a token's
    accumulator where they would its routes' rows, the tokens' first term after them, rounded once.

    The rows enter the map gathered (`expert_routes.gathered`: a token's routes read with their reverse,
    summed wide once), so each route's cotangent is one device's: a device summing the routes it holds would
    round its part before the devices' were added. Their routing weights, where `project` weighs its hidden
    rows by them (`WeighsHidden`, as this projection does where `project` does), enter beside them as data,
    each device's own rows' handed `project` with them. Every axis but `axes` is left to the products, a
    tensor axis's shares each product's own (`expert_shares.on_shares`)."""

    project: Callable[..., tuple[jax.Array, tuple[jax.Array, ...]]]
    axes: tuple[str, ...]
    parameter_axes: Sequence[LogicalAxes]
    num_experts: int
    groups: int
    output_dtype: Dtype

    @property
    def weighs_hidden(self) -> bool:
        return weighs_hidden(self.project)

    def __call__(self, tokens: jax.Array | Gathered, sizes: jax.Array, ids: jax.Array,
                 parameters) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        landing, weights = (tokens.slots, tokens.weights) if isinstance(tokens, Gathered) else (None, None)
        rows = gathered(tokens)
        mesh = jax.sharding.get_abstract_mesh()
        own = math.prod(mesh.shape[axis] for axis in self.axes)
        groups, manual = self.groups // own, held_manual(self.axes)
        stored, _ = _parameter_specs(parameters, self.parameter_axes, manual,
                                     explicit=manual <= set(mesh.explicit_axes))
        held = jax.tree.unflatten(jax.tree.structure(parameters), stored)

        def body(rows, weights, places, sizes, ids, parameters, summed):
            first = jax.lax.axis_index(self.axes) * groups
            local = jax.lax.dynamic_slice_in_dim(sizes, first, groups)
            count = jnp.arange(rows.shape[0])
            at = jnp.sum(jnp.where(jnp.arange(self.groups) < first, sizes, 0)) + count
            taken = count < jnp.sum(local)
            # Past its own rows a device reads the first row and drops its product.
            read = jnp.where(taken, at, 0)
            mine = rows[read] if weights is None else Gathered(
                rows[read], count.astype(jnp.int32), None, weights=weights[read])
            banks = _read_parameters(parameters, held, self.parameter_axes, self.output_dtype,
                                     self.num_experts // own, self.axes)
            # Each device's rows its own experts', varying over the axes: an adapter's dropout draws each
            # device's own mask (`expert_low_rank`'s, folded over the axes its rows vary along), and a rule's
            # product reads its own rows' places (`expert_rules.placed_rows`).
            with (_cache.EXCHANGED(new_value=self.axes), with_row_axes(self.axes),
                  placed_rows(None if places is None else places[read])):
                out, observed = self.project(mine, local, (ids[read] - first).astype(ids.dtype), banks)
            laid = jnp.zeros_like(out).at[jnp.where(taken, at, rows.shape[0])].set(out, mode='drop')
            if summed is not None:
                # The combine is linear: each device sums its own routes into their tokens, wide, and the
                # devices' sums are added, a token's row a device where a route's would be.
                laid = _combined_with(laid, summed)
            return jax.lax.psum(laid, self.axes), jax.lax.pmax(observed, self.axes)

        places = row_places()
        combined = landing if isinstance(landing, Combined) else None
        summed = None if combined is None else _summed_first(combined, rows.shape[0], self.output_dtype)
        specs = (P(), None if weights is None else P(), None if places is None else P(), P(), P(), held,
                 None if summed is None else P())
        # Placed as the map takes them where an axis it holds is Explicit (`sharding.placed_for_map`).
        operands = placed_for_map(specs, (rows, weights, places, sizes, ids, parameters, summed), manual)
        out, observed = jax.shard_map(body, mesh=mesh, axis_names=manual, in_specs=specs,
                                      out_specs=(P(), P()), check_vma=False)(*operands)
        if combined is None or summed is None:
            return _scattered(out, landing), observed
        # The tokens' first term, then their one rounding (`combined.weighted_slots`).
        out = out if combined.initial is None else combined.initial.astype(out.dtype) + out
        return out if combined.wide else out.astype(self.output_dtype), observed


def _summed_first(landing: Combined, slots: int, dtype: Dtype) -> Combined | None:
    """`landing`'s tokens as each device of `OwnExperts` sums its own routes into them, where a token's
    accumulator moves fewer bytes across the devices than its routes' rows would (`slots` of them, of the
    product's `dtype`): in the whole sum's accumulator (`combined.weighted_slots`'), the weights widened to
    it, a wider first term's width kept, and that term left out, added once after the devices' sums. None
    where the rows move no more (a route a token, or two of a half-width product's), which the devices then
    add, the tokens summed from them after."""
    first = () if landing.initial is None else (landing.initial.dtype,)
    wide = at_least_fp32(dtype, landing.weights.dtype, *first)
    if landing.table.shape[0] * wide.itemsize >= slots * jnp.dtype(dtype).itemsize:
        return None
    return dataclasses.replace(landing, weights=landing.weights.astype(wide), initial=None, wide=True)
