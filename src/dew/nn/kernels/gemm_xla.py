"""Dew: `gemm`'s arithmetic in XLA, the template's portable mainloop (docs/design/kernel-templates.md's
`xla_mainloop`): the program a call runs where no launch takes it, and every derivative's tangent."""

import dataclasses
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax.typing import PrecisionLike

from dew.nn.kernels import xla_products
from dew.nn.kernels._gemm import hooks, quantized, sides
from dew.nn.kernels.grouped_rows import gather_rows, routed_rows, scattered
from dew.nn.precision import at_least_fp32
from dew.nn.precision_values import effective_precision, precision_names
from dew.nn.sharding import explicit_spec, rows_taken

if TYPE_CHECKING:
    from dew.mesh import MeshAxes


@dataclasses.dataclass(frozen=True)
class XlaConfig:
    """The plain-JAX mainloop's config (`xla_mainloop`): whether the matrices lie `[groups, width, depth]`
    (`transpose_rhs`), the products' `precision`, the dtype the operands round to before them (`compute`,
    None for their own), whether the call is `dense` (one group of every row), and whether a primal-only
    CUDA XLA fallback may emit a direct bf16 dot (`direct_bf16`, never set on a differentiated `portable`
    program so JVPs still sum in fp32 before rounding)."""

    transpose_rhs: bool
    precision: PrecisionLike
    compute: jnp.dtype | None = None
    dense: bool = False
    direct_bf16: bool = False
    unreduced: frozenset[str] = frozenset()


_PLAIN_PRECISIONS = frozenset({'DEFAULT', 'HIGH', 'HIGHEST'})
"""Precision levels (`precision_names`) naming no explicit dot algorithm (`direct_dtype`)."""


def _local_contraction(lhs, lhs_axis: int, rhs, rhs_axis: int) -> bool:
    """Whether a dense contraction of `lhs` along `lhs_axis` against `rhs` along `rhs_axis` runs whole on
    each device, with no SPMD partial reduction across devices: neither the context mesh nor either operand's
    sharding carries an automatic axis larger than one device (`auto_axes`), no Explicit axis splits either
    operand's contracting dimension (`explicit_spec`)."""
    meshes = [jax.sharding.get_abstract_mesh()]
    for operand, axis in ((lhs, lhs_axis), (rhs, rhs_axis)):
        meshes.append(jax.typeof(operand).sharding.mesh)
        placed = explicit_spec(operand)
        if placed is not None and axis < len(placed.spec) and placed.spec.partitions[axis] is not None:
            return False
    return not any(mesh.shape[axis] > 1 for mesh in meshes for axis in mesh.auto_axes)


def _local_extent(operand, contracted: int, batch: tuple[int, ...] = ()) -> int:
    """The non-batch, non-contracted elements of `operand` each device holds: its extents over the mesh axes
    an explicit placement splits each by (`explicit_spec`), as XLA's partitioner leaves the dot each device
    runs."""
    placed = explicit_spec(operand)
    mesh = jax.typeof(operand).sharding.mesh
    extent = 1
    for axis, size in enumerate(operand.shape):
        if axis == contracted or axis in batch:
            continue
        entry = None if placed is None or axis >= len(placed.spec) else placed.spec.partitions[axis]
        names = () if entry is None else (entry,) if isinstance(entry, str) else tuple(entry)
        extent *= size // math.prod(mesh.shape[name] for name in names)
    return extent


def direct_dtype(lhs, lhs_axis: int, rhs, rhs_axis: int, out_dtype, precision: jax.lax.PrecisionLike, wide,
                 *, batch: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())):
    """Output dtype for a primal-only CUDA dense XLA dot (`xla_mainloop`, `_gemm_t`, row 12898): bfloat16
    directly, XLA's own dense bf16 dot (Dense's, the reference's arithmetic), where both operands
    and the output are bfloat16, neither the call nor `jax_default_matmul_precision` asks for an explicit dot
    algorithm (`_PLAIN_PRECISIONS`), and no partitioning the trace sees splits the contraction
    (`_local_contraction`): cuBLASLt then accumulates in fp32 and stores bf16, no fp32 temporary or trailing
    convert breaking a downstream reduction's fusion, with whatever the reference's own dot does past that (a
    split only lowering applies, cuBLASLt's split-K reduction). A product of one row or column a device
    (`_local_extent`, excluding `batch` axes) stays `wide`: XLA reduces it as a vector, its products rounded
    to the dot's dtype before their sum. Every derivative's tangent (`portable`) keeps the fp32 product and
    its one rounding; `wide` otherwise."""
    if (jnp.dtype(lhs.dtype) == jnp.bfloat16 and jnp.dtype(rhs.dtype) == jnp.bfloat16
            and jnp.dtype(out_dtype) == jnp.bfloat16
            and _local_extent(lhs, lhs_axis, batch[0]) > 1 and _local_extent(rhs, rhs_axis, batch[1]) > 1
            and precision_names(effective_precision(precision)) <= _PLAIN_PRECISIONS
            and _local_contraction(lhs, lhs_axis, rhs, rhs_axis)):
        return jnp.bfloat16
    return wide


def xla_mainloop(config: XlaConfig, lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue,
                 epilogue_arrays, epilogue_axes, dtypes, several: bool, *, paired: jax.Array | None = None,
                 first: jax.Array | None = None, beside: tuple = (), scatter=None):
    """The template's portable mainloop at `config` (docs/design/kernel-templates.md's `xla_mainloop`):
    `gemm`'s arithmetic in XLA, the kernels' products of `lhs`'s dtype summed in at least fp32 (an fp64
    product's in fp64, which no kernel takes), one rounding, a dense call's as XLA's own dot
    (`xla_products.xla_dot`: one group of every row, nothing to mask, no ragged dot to trace); with
    `config.compute`, the products of the operands rounded to it, its tangent the MoE projection's
    (`xla_products.portable_projection`, whose sum, at least fp32, it reads); with `paired`, both matrices'
    products, the epilogue's two accumulators; with `first`, the groups' matrices of a stacked `rhs` from that
    one (`_grouped`), sliced out, as XLA's ragged dot reads a matrix a group, a pair's second stack's alike;
    with `beside`, each of those matrices' products too, an output each. Groups sharing one matrix
    (`shares_matrix`) multiply it as one group of their routed rows, their sides each group's still."""
    from dew.nn.kernels.grouped_rows import routed_group, shares_matrix

    transpose_rhs, precision, compute, dense = (config.transpose_rhs, config.precision, config.compute,
                                                config.dense)
    one_matrix = not dense and shares_matrix(rhs.shape[0], group_sizes.shape[0], stacked=first is not None)
    if first is not None:
        def layer_of(stack: jax.Array) -> jax.Array:
            return jax.lax.dynamic_slice_in_dim(stack, first, group_sizes.shape[0])
        rhs = layer_of(rhs)
        paired = None if paired is None else layer_of(paired)
    # A transposed read's matrices as given, `[groups, width, depth]`, each product contracting the depth
    # where it lies (`xla_ragged_dot`'s and `xla_dot`'s `transposed`), the portable projection's too.
    matrices = (rhs, *(() if paired is None else (paired,)), *beside)
    rows = (lhs,) * len(matrices)
    prologue_arrays = sides.rows(prologue_arrays, prologue_axes, group_sizes, lhs.shape[0])
    epilogue_arrays = sides.rows(epilogue_arrays, epilogue_axes, group_sizes, lhs.shape[0])
    if one_matrix:
        group_sizes = jnp.asarray(routed_group(group_sizes))
    if compute is not None:
        # Summed and kept at least fp32 (an fp64 product's in fp64), the accumulator the epilogue reads.
        wide = at_least_fp32(compute)
        if isinstance(prologue, hooks.ScaledRows):
            products = tuple(prologue.wide(row, *prologue_arrays) for row in rows)
        else:
            products = tuple(row if prologue is None
                             else prologue(row.astype(compute), *prologue_arrays).astype(compute)
                             for row in rows)
        accs = tuple(xla_products.portable_projection(product, matrix, group_sizes, compute, precision, wide,
                                                      transpose_rhs)
                     for product, matrix in zip(products, matrices, strict=True))
    else:
        products = tuple(row if prologue is None else prologue(row, *prologue_arrays).astype(lhs.dtype)
                         for row in rows)
        wide = at_least_fp32(lhs.dtype)
        direct = config.direct_bf16 and dense and epilogue is None and len(products) == len(dtypes)
        accs = []
        for index, (product, each) in enumerate(zip(products, matrices, strict=True)):
            if dense:
                # A transposed read's matrix as given (`[width, depth]`), contracted along the depth it holds.
                matrix = each[0].astype(lhs.dtype)
                target = (direct_dtype(product, 1, matrix, int(transpose_rhs), dtypes[index], precision, wide)
                          if direct else wide)
                accs.append(xla_products.xla_dot(product, matrix, transposed=transpose_rhs,
                                                 precision=precision, preferred_element_type=target,
                                                 unreduced=config.unreduced))
            else:
                accs.append(xla_products.xla_ragged_dot(product, each.astype(lhs.dtype), group_sizes,
                                                        precision=precision, preferred_element_type=wide,
                                                        transposed=transpose_rhs,
                                                        unreduced=config.unreduced))
        accs = tuple(accs)
    outs = accs if epilogue is None else as_tuple(epilogue(*accs, *epilogue_arrays))
    return stored_products(outs, dtypes, epilogue, several=several, scatter=scatter)


def stored_products(values, dtypes, epilogue, *, several: bool, scatter):
    """Store whole-program results as their launch does, including block sums and packed codes."""
    forms = hooks.stated_forms(epilogue) if several else None
    typed = tuple(out.astype(dtype) for out, dtype in zip(values, dtypes, strict=True))
    if not several:
        return scattered(typed[0], scatter)
    return quantized.stored_all(scattered(typed, scatter), forms)


def as_tuple(outs) -> tuple:
    """`outs`, one array or a tuple of them, as a tuple."""
    return outs if isinstance(outs, tuple) else (outs,)


def gathered(operands: tuple, tables: tuple) -> tuple:
    """Each of `operands`' rows at its table's entries (`gemm._gemm_t`'s `gather`; None, the operand as it
    is), by XLA."""
    return tuple(operand if table is None else rows_taken(operand, gather_rows(table))
                 for operand, table in zip(operands, tables, strict=True))


def stored_through(epilogue, sums: jax.Array, dtype, epilogue_sides: tuple = ((), ())) -> jax.Array:
    """A kernel gradient's `sums` through its `epilogue` where given, in `dtype` (`gemm.gemm_t`'s): each
    group's matrix and its side operands (`epilogue_sides`, their arrays and axes) as a launch hands its
    tiles' (`sides.gradient_epilogue`), so the epilogue is one function of one tile signature on every route
    (row 17735)."""
    if epilogue is None:
        return sums.astype(dtype)
    arrays, axes_of = epilogue_sides
    return sides.gradient_epilogue(epilogue, sums, arrays, axes_of).astype(dtype)


@dataclasses.dataclass(frozen=True)
class Transposed:
    """A kernel gradient's call as XLA's program runs it (`transposed_mainloop`, `gemm._gemm_t`'s): its
    prologue and its sides' axes, its epilogue and its sides' axes, the dtype its products take (`compute`),
    whether it is `dense` (one group of every row), its products' `precision` and its output's dtype."""

    prologue: Callable | None
    prologue_axes: tuple
    epilogue: Callable | None
    epilogue_axes: tuple
    compute: jnp.dtype
    dense: bool
    precision: PrecisionLike
    out_dtype: object
    unreduced: frozenset[str] = frozenset()
    mapped_splits: tuple["MeshAxes", "MeshAxes"] | None = None
    cell_units: tuple[int, int] | None = None


def _topo_axes(claims: Sequence[tuple[str, ...]]) -> tuple[str, ...] | None:
    """Derive one stable topological axis order from all surviving `claims`, or None on an order cycle."""
    nodes: list[str] = []
    edges: dict[str, list[str]] = {}
    indegree: dict[str, int] = {}
    for claim in claims:
        for axis in claim:
            if axis not in indegree:
                nodes.append(axis)
                edges[axis] = []
                indegree[axis] = 0
        for prev, nxt in itertools.pairwise(claim):
            if nxt not in edges[prev]:
                edges[prev].append(nxt)
                indegree[nxt] += 1
    rank = {axis: idx for idx, axis in enumerate(nodes)}
    ready = [axis for axis in nodes if indegree[axis] == 0]
    order: list[str] = []
    while ready:
        ready.sort(key=rank.__getitem__)
        axis = ready.pop(0)
        order.append(axis)
        for nxt in edges[axis]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    return tuple(order) if len(order) == len(nodes) else None


def _kept_shard_prod(claim: tuple[str, ...], cand_pos: dict[str, int], mesh) -> int:
    """Maximum shard factor of an ordered subsequence of `claim` appearing in order inside `cand_pos`."""
    if mesh is None:
        return 1
    best = 1
    # `claim` is bounded by mesh rank (typically 1-4 axes).
    for r in range(len(claim), 0, -1):
        for sub in itertools.combinations(claim, r):
            pos = [cand_pos.get(a, -1) for a in sub]
            if pos[0] >= 0 and all(p < q for p, q in itertools.pairwise(pos)):
                best = max(best, math.prod(mesh.shape[a] for a in sub))
    return best


def _reconcile_side_splits(base_axes: tuple[str, ...], entries: dict["MeshAxes", int], forbid: set[str],
                           dim_size: int, mesh, *, unit: int = 1) -> tuple[str, ...] | None:
    """Combine compatible, divisible side axis claims extending `base_axes`. When all claims cannot
    coexist due to divisibility (including any hook cell `unit`) or order cycles, search unique legal axis
    placements extending `base_axes` in order against the full side byte scores to avoid the most side
    gather traffic."""
    from dew.mesh import mesh_axes

    if unit <= 0:
        return None
    base_set = set(base_axes)
    other_forbid = forbid - base_set

    def shard_prod(axes: tuple[str, ...]) -> int:
        return 1 if mesh is None else math.prod(mesh.shape[a] for a in axes)

    def fits(axes: tuple[str, ...]) -> bool:
        return dim_size % (shard_prod(axes) * unit) == 0

    side_weights: dict[tuple[str, ...], int] = {}
    cand_axes: list[str] = []
    for entry, nbytes in entries.items():
        clean = tuple(a for a in mesh_axes(entry) if a not in other_forbid)
        if not clean or set(clean) <= base_set:
            continue
        side_weights[clean] = side_weights.get(clean, 0) + nbytes
        for axis in clean:
            if axis not in base_set and axis not in cand_axes:
                cand_axes.append(axis)
    base_prod = shard_prod(base_axes)
    if not cand_axes or dim_size % (base_prod * unit) != 0:
        return None
    fitting_axes = [a for a in cand_axes if dim_size % (base_prod * shard_prod((a,)) * unit) == 0]
    if not fitting_axes:
        return None
    all_claims = [base_axes, *side_weights] if base_axes else list(side_weights)
    ordered = _topo_axes(all_claims)
    if ordered is not None and fits(ordered):
        return ordered

    rank = {axis: pos for pos, axis in enumerate((*base_axes, *fitting_axes))}
    axis_size = {axis: shard_prod((axis,)) for axis in fitting_axes}
    best_order: tuple[str, ...] | None = None
    best_key: tuple[int, int, bool, tuple[int, ...]] | None = None

    def score(cand: tuple[str, ...]) -> tuple[int, int, bool, tuple[int, ...]]:
        cand_pos = {axis: pos for pos, axis in enumerate(cand)}
        saved = sum(
            nbytes - nbytes // _kept_shard_prod(claim, cand_pos, mesh)
            for claim, nbytes in side_weights.items()
        )
        return (
            saved,
            shard_prod(cand),
            cand[:len(base_axes)] == base_axes,
            tuple(-rank[axis] for axis in cand),
        )

    def search(cur: list[str], base_idx: int, used_mask: int, cur_prod: int) -> None:
        nonlocal best_order, best_key
        if base_idx == len(base_axes) and used_mask:
            cand = tuple(cur)
            key = score(cand)
            if best_key is None or key > best_key:
                best_key, best_order = key, cand
        if base_idx < len(base_axes):
            cur.append(base_axes[base_idx])
            search(cur, base_idx + 1, used_mask, cur_prod)
            cur.pop()
        for axis_pos, axis in enumerate(fitting_axes):
            bit = 1 << axis_pos
            if used_mask & bit:
                continue
            nxt_prod = cur_prod * axis_size[axis]
            if dim_size % (nxt_prod * unit) == 0:
                cur.append(axis)
                search(cur, base_idx, used_mask | bit, nxt_prod)
                cur.pop()

    search([], 0, 0, base_prod)
    return best_order


def gradient_cell_splits(
    operands: tuple, prologue_axes: tuple, head: int, epilogue_axes: tuple, *,
    cell_only: bool = False, reserved=(), dim_reserved: dict | None = None, mesh=None,
    cell_units: Mapping[str, int] | None = None,
) -> tuple | None:
    """Derive one Explicit `(rows, columns)` cell split for a kernel gradient (`gemm_route._kept_splits` and
    `transposed_mainloop` alike, rows 17944, 20945): product operands (`lhs`, `rhs`) place their dimensions
    first (`placed_once`), then hook sides (`prologue` `'depth'`, `epilogue` `'rows'`/`'columns'`) place any
    dimension left whole or extend existing free splits with compatible, divisible axes, rows before columns.
    With `cell_only=True`, returns None when any non-cell dimension is split, sides conflict, or no split
    applies."""
    from dew.mesh import MeshAxes, mesh_axes, placed_once

    prologued = {3 + place: axes.index('depth') for place, axes in enumerate(prologue_axes)
                 if 'depth' in axes}
    kept = {name: {own: 1, **(prologued if name == 'rows' else {}),
                   **{head + place: axes.index(name) for place, axes in enumerate(epilogue_axes)
                      if name in axes}}
            for name, own in (('rows', 0), ('columns', 1))}
    product: dict[str, dict] = {'rows': {}, 'columns': {}}
    sided_ops: dict[str, dict] = {'rows': {}, 'columns': {}}
    sided_bytes: dict[str, dict[MeshAxes, int]] = {'rows': {}, 'columns': {}}
    for place, operand in enumerate(operands):
        spec = None if operand is None else explicit_spec(operand)
        entries = () if spec is None else spec.spec.partitions
        dims = {at[place]: name for name, at in kept.items() if place in at}
        if cell_only and any(entry is not None for at, entry in enumerate(entries) if at not in dims):
            return None
        for at, name in dims.items():
            if at < len(entries) and entries[at] is not None:
                if place < 2:
                    product[name].setdefault(entries[at], operand)
                else:
                    sided_ops[name].setdefault(entries[at], operand)
                    nbytes = operand.size * operand.dtype.itemsize
                    sided_bytes[name][entries[at]] = sided_bytes[name].get(entries[at], 0) + nbytes
    names = ('rows', 'columns')
    if cell_only and any(len(product[name]) > 1 for name in names):
        return None
    mesh = mesh or next((s.mesh for op in operands
                         if op is not None and (s := explicit_spec(op)) is not None), None)
    # Apply hook feasibility to each operand's own product claim before cross-dimension `placed_once`, so an
    # axis rejected by a hook on rows (e.g. a 48-wide shard cutting a 32-wide block-local prologue) is never
    # stripped from columns; any non-pinned original claim remains eligible for legal-subset scoring.
    raw_product = {
        name: placed_once((next(iter(product[name]), None),),
                          reserved if dim_reserved is None else (*reserved, *dim_reserved.get(name, ())))[0]
        for name in names
    }
    feasible: dict[str, MeshAxes] = {}
    for name, op_idx in (('rows', 0), ('columns', 1)):
        entry = raw_product[name]
        unit = 1 if cell_units is None else cell_units.get(name, 1)
        prod = 1 if mesh is None else math.prod(mesh.shape[a] for a in mesh_axes(entry))
        feasible[name] = (entry if entry is not None and unit > 0
                          and operands[op_idx].shape[1] % (prod * unit) == 0 else None)
    splits: dict[str, MeshAxes] = dict(zip(
        names, placed_once((feasible['rows'], feasible['columns']), reserved), strict=True))
    claims: dict[str, dict[MeshAxes, int]] = {name: dict(sided_bytes[name]) for name in names}
    for name, op_idx in (('rows', 0), ('columns', 1)):
        entry = raw_product[name]
        unit = 1 if cell_units is None else cell_units.get(name, 1)
        if unit > 0 and entry is not None and splits[name] != entry:
            op = operands[op_idx]
            claims[name][entry] = claims[name].get(entry, 0) + op.size * op.dtype.itemsize
    used = set(reserved) | {axis for entry in splits.values() for axis in mesh_axes(entry)}
    for name, op_idx in (('rows', 0), ('columns', 1)):
        forbid = used if dim_reserved is None else used | set(dim_reserved.get(name, ()))
        unit = 1 if cell_units is None else cell_units.get(name, 1)
        merged = _reconcile_side_splits(
            mesh_axes(splits[name]), claims[name], forbid, operands[op_idx].shape[1], mesh,
            unit=unit,
        )
        if merged is not None:
            splits[name] = merged[0] if len(merged) == 1 else merged
            used |= set(merged)
    splitting = next((operand for name in names for entry, operand in (*product[name].items(),
                                                                         *sided_ops[name].items())
                      if set(mesh_axes(entry)) & set(mesh_axes(splits[name]))), None)
    if cell_only and splitting is None:
        return None
    return kept, splits, splitting


def _place_transposed(orig_lhs, orig_rhs, left, right, group_sizes, prologue_arrays: tuple,
                      prologue_axes: tuple, epilogue_arrays: tuple, epilogue_axes: tuple, *,
                      cell_units: Mapping[str, int] | None = None,
                      fixed_splits: Mapping[str, "MeshAxes"] | None = None):
    """Derive one Explicit `(rows, columns)` cell placement from the original `gemm_t` operands (matching
    `gemm_route._kept_splits`) constrained against the formed `(left, right)` contraction operands, or bind
    the exact `fixed_splits` already chosen by `gemm_route.cells_mapped`, then align `(left, right)`'s free
    dimension so no duplicate-axis `PartitionSpec` is ever formed."""
    from dew.mesh import explicit_placement, mesh_axes, spec_partitions, with_partitions

    operands = (orig_lhs, orig_rhs, group_sizes, *prologue_arrays, *epilogue_arrays)
    mesh = next((p.mesh for op in (left, right, *operands)
                 if op is not None and (p := explicit_placement(jax.typeof(op))) is not None), None)
    if mesh is None:
        context = jax.sharding.get_abstract_mesh()
        if context.empty or not context.explicit_axes:
            return left, right, None
        return left, right, jax.sharding.NamedSharding(context, jax.sharding.PartitionSpec())

    explicit = set(mesh.explicit_axes)

    def _formed_axes(operand):
        current = explicit_placement(jax.typeof(operand))
        if current is None:
            return None, frozenset(), frozenset()
        dim0 = frozenset(
            a for a in mesh_axes(spec_partitions(current.spec, operand.ndim)[0]) if a in explicit
        )
        return current, dim0, frozenset(current.spec.unreduced) | frozenset(current.spec.reduced)

    l_cur, l_dim0, l_aux = _formed_axes(left)
    r_cur, r_dim0, r_aux = _formed_axes(right)
    if fixed_splits is not None:
        splits = fixed_splits
    else:
        # Only both-sided contracted axes remain contracted across devices; a one-sided dim-0 axis is
        # gathered off dim 0 before contraction anyway, so free dimensions may claim it directly.
        found = gradient_cell_splits(
            operands, prologue_axes, 3 + len(prologue_arrays), epilogue_axes,
            reserved=l_dim0 & r_dim0,
            dim_reserved={'rows': l_aux, 'columns': r_aux},
            mesh=mesh,
            cell_units=cell_units,
        )
        assert found is not None
        _, splits, _ = found

    # When bound to an admitted `manual_map`, drop pending `reduced`/`unreduced` over the axes the map took
    # manual so resharding matches `placed_for_map` even when formed operands carry auxiliary sums.
    clear_aux = explicit - set(mesh.manual_axes) if fixed_splits is not None else frozenset()

    def _align_free(operand, current, split):
        if split is not None:
            shards = math.prod(mesh.shape[axis] for axis in mesh_axes(split))
            if operand.shape[1] % shards != 0:
                split = None
        orig_entries = (tuple(spec_partitions(current.spec, operand.ndim))
                        if current is not None else (None,) * operand.ndim)
        entries = list(orig_entries)
        split_axes = mesh_axes(split)
        split_set = set(split_axes)
        if split_set and (set(mesh_axes(entries[0])) & split_set):
            kept_dim0 = tuple(a for a in mesh_axes(entries[0]) if a not in split_set)
            entries[0] = None if not kept_dim0 else kept_dim0[0] if len(kept_dim0) == 1 else kept_dim0
        cur_exp = tuple(a for a in mesh_axes(entries[1]) if a in explicit)
        if cur_exp != split_axes:
            kept_non_exp = tuple(a for a in mesh_axes(entries[1]) if a not in explicit)
            merged = (*kept_non_exp, *split_axes)
            entries[1] = None if not merged else merged[0] if len(merged) == 1 else merged
        cur_aux = frozenset() if current is None else (current.spec.reduced | current.spec.unreduced)
        drop_aux = bool(cur_aux & clear_aux)
        if tuple(entries) == orig_entries and not drop_aux:
            return operand, split
        if current is None:
            spec = jax.sharding.PartitionSpec(*entries)
        elif drop_aux:
            spec = with_partitions(current.spec, tuple(entries), over=cur_aux - clear_aux)
        else:
            spec = with_partitions(current.spec, tuple(entries))
        return jax.sharding.reshard(operand, jax.sharding.NamedSharding(mesh, spec)), split

    left, row_split = _align_free(left, l_cur, splits['rows'])
    right, col_split = _align_free(right, r_cur, splits['columns'])
    return left, right, jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(None, row_split, col_split))


def transposed_mainloop(call: Transposed, lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays,
                        *, direct_bf16: bool = False) -> jax.Array:
    """`gemm.gemm_t`'s value in XLA at `call`: each group's rows of `prologue(lhs)` (at its gather `tables`'
    entries) transposed times its rows of `rhs`, through the epilogue beside `epilogue_arrays`; a primal-only
    call's dense product a direct bf16 dot where its target takes one (`direct_bf16`, `direct_dtype`)."""
    from dew.mesh import spec_partitions, sums_taken

    orig_lhs, orig_rhs = lhs, rhs
    if call.mapped_splits is not None:
        from dew.nn.sharding import reductions_dropped

        if tables is not None:
            lhs = lhs if tables[0] is None else reductions_dropped(sums_taken(lhs))
            rhs = rhs if tables[1] is None else reductions_dropped(sums_taken(rhs))
        if call.prologue is not None:
            lhs, prologue_arrays = reductions_dropped(sums_taken((lhs, prologue_arrays)))
        if epilogue_arrays:
            epilogue_arrays = reductions_dropped(sums_taken(epilogue_arrays))
    lhs, rhs = gathered((lhs, rhs), (None, None) if tables is None else tables)
    sizes = None if group_sizes is None else group_sizes.astype(jnp.int32)
    if call.prologue is not None:
        read = sides.rows(prologue_arrays, call.prologue_axes, sizes, lhs.shape[0])
        lhs = call.prologue(lhs, *read).astype(lhs.dtype)
    if not call.dense:
        assert sizes is not None
        group_sizes = sizes
        # A row past the routed ones multiplies nothing. A dense call routes every row, and its mask
        # was a select XLA kept, the rows read and written again before the product.
        from ..contracted import select_placed

        lhs = select_placed(routed_rows(group_sizes, lhs.shape[0])[:, None], lhs)
    compute, precision, stored = call.compute, call.precision, (epilogue_arrays, call.epilogue_axes)
    wide = at_least_fp32(compute)  # an fp64 product's sum in fp64
    # Each group's rows contracted, XLA's ragged dot's own weight gradient (its transpose's form) on the
    # operands as they are: a pullback from a matrix made here would hand a vmapped call (a pipeline
    # stage's) an unbatched operand, which ragged_dot's batching rule refuses. Summed in `wide` in their
    # own dtype: operands widened first made an sm120's 4096-token gate_up weight gradient an fp32
    # product, slower than the bf16 one exact in fp32. A sum over rows an Explicit axis splits lands whole
    # (`_place_transposed`), using the exact splits bound by `cells_mapped` when admitted or the whole
    # solver with pre-computed hook `cell_units` on fallback. A dense call's is XLA's own dot, as the
    # forward's (`xla_products.xla_dot`: one group's ragged dot ran an A100's gate_up weight gradient far
    # behind the template's), each summed as `precision.accumulated` sums a contraction (XLA's own on a
    # CPU, row 5448).
    fixed_splits = (None if call.mapped_splits is None
                    else {'rows': call.mapped_splits[0], 'columns': call.mapped_splits[1]})
    cell_units = (None if call.cell_units is None
                  else {'rows': call.cell_units[0], 'columns': call.cell_units[1]})
    left, right, placed = _place_transposed(
        orig_lhs, orig_rhs, lhs.astype(compute), rhs.astype(compute),
        None if call.dense else group_sizes,
        prologue_arrays, call.prologue_axes, epilogue_arrays, call.epilogue_axes,
        cell_units=cell_units, fixed_splits=fixed_splits,
    )
    if call.dense:
        target = (direct_dtype(left, 0, right, 0, call.out_dtype, precision, wide)
                  if direct_bf16 and call.epilogue is None else wide)
        placed_2d = (None if placed is None else jax.sharding.NamedSharding(
            placed.mesh, jax.sharding.PartitionSpec(*spec_partitions(placed.spec, 3)[1:])))
        out = xla_products.xla_contracted_dot(
            left, right, dimension_numbers=(((0,), (0,)), ((), ())), precision=precision,
            preferred_element_type=target, placed=placed_2d, unreduced=call.unreduced)[None]
        return stored_through(call.epilogue, out, call.out_dtype, stored)
    summed = xla_products.contracted_rows(left, right, group_sizes,
                                          precision=precision, placed=placed, preferred_element_type=wide,
                                          unreduced=call.unreduced)
    return stored_through(call.epilogue, summed, call.out_dtype, stored)
