"""Which launch and route a dense or grouped product's call takes (`gemm`'s): whether its pieces run as one
launch (`_keeps_launch`, `_prologue_launch`), the route Rime's GEMMs take it by (`rime_route`), and its bf16
parts' counts (`part_counts`). A launch-side module: it reads the grouped selector (`grouped_matmul`), which
`gemm`'s callers import where a call decides, so a model's import of the product's front door loads no launch
machinery (row 5556)."""

from __future__ import annotations

import contextlib
import enum
import functools
import math
from collections.abc import Callable
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import PrecisionLike

from dew import _cache
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import generation, grouped_matmul, selection, xla_products
from dew.nn.kernels._gemm import sides as hook_sides
from dew.nn.kernels._gemm.hooks import (
    NO_HOOKS,
    ColumnLocal,
    Hooks,
    PulledPrologue,
    column_local,
    launch_parts,
)
from dew.nn.kernels.call_scope import one_call
from dew.nn.kernels.gemm import _gemm, _gemm_call, _gemm_t, _meaning_of, _pulled_by, _summed_dtype
from dew.nn.kernels.grouped_rows import Gather, routed_rows
from dew.nn.kernels.product import bf16_part_count, declared
from dew.nn.precision import exact_products
from dew.nn.precision_values import asks_default_precision, dtype_lossless_in
from dew.nn.sharding import launched_whole


class Consumer(enum.Enum):
    PRIOR_ADD = enum.auto()


type ConsumerPlan = Consumer


DENSE_SIZES = jax.ShapeDtypeStruct((1,), jnp.int32)
"""A dense call's one group's size as a route's question binds it (`_keeps_launch`, `side_by_side`): abstract,
as its operands are, no array made (a compile-only GPU's client makes none: a composed step's fit search
priced a dense launch)."""


def rime_route(case: grouped_matmul.GroupedCase) -> generation.Route | Literal[False]:
    """The route `grouped_matmul.GROUPED` selects Rime's GEMMs for the call as `case` states it
    (`_gemm_call`'s, `tgmm_call`'s: products in one launch, kernel gradients side by side) by, decided and
    reported nowhere (`selection.decided`: the dispatch that runs it publishes it), else False: XLA's program,
    products apart, or a named kernel's refusal, each the products' decision to run apart."""
    try:
        route = grouped_matmul._chosen(case, selected=None)
    except selection.KernelRefused:
        return False
    return route if route.kernel == grouped_matmul.RIME.name else False


def _keeps_launch(lhs, rhs, group_sizes, hook, sides: tuple, outs: tuple, summed_as: tuple,
                  options: dict, *, side_axes: tuple | None = None, consumer: ConsumerPlan | None = None
                  ) -> bool:
    """Whether `lhs @ rhs` with `hook` its epilogue over `sides` (`_added`'s prior product, a prologue's
    pulled-back tiles) runs on the launch its plain product runs on (`grouped_matmul.GROUPED`'s choice, read
    without reporting it: `selection.selected`), each the call `_gemm` makes of it (`_gemm_call`), its outputs
    `outs` (the plain product's the first alone); options as `_gemm`'s (`_input_cotangents`'). A hooked call a
    chosen kernel refuses keeps nothing (its plain products run apart, its hook in XLA)."""
    # The separate path materializes an accumulator before adding the previous product.
    plain = (sides[0].dtype,) if consumer is Consumer.PRIOR_ADD else outs[:1]
    found = _launched(lhs, rhs, group_sizes, hook, sides, (plain, outs), summed_as, options,
                      side_axes=side_axes)
    return found is not None and found[0][0] == found[0][1]


def cells_mapped(gradient: Callable, lhs, rhs, group_sizes, prologue: tuple, gather,
                 epilogue: Callable | None, epilogue_sides: tuple, *, out_dtype,
                 meaning_for: Callable[[tuple], Callable] | None = None
                 ) -> tuple[jax.Array | None, tuple[int, int] | None]:
    """`gradient` (a kernel gradient's `gemm._gemm_t`, its other arguments bound) of `lhs`'s rows transposed
    times `rhs`'s through `epilogue`, mapped over each device's cells of the gradient (`sharding.manual_map`)
    where a mesh splits its rows (`lhs`'s columns: a feature split of the rows, an FSDP axis's), its columns
    (`rhs`'s: a column-parallel projection's cotangent, a tensor axis's), or both, each by one set of mesh
    axes (`_kept_splits`), on the context's mesh or, outside any, the one the operand splitting them is placed
    on (`sharding.typed_mesh`): every epilogue side spanning them split alike (the momentum its update reads,
    on both, a depth row's scale on the rows), and the rows' every other dimension, their prologue's sides,
    their tables (`gather`'s), the group sizes and every other side whole. Each device's cells are its own
    launch over the rows whole, its gradient's cells split as theirs are (each cell its own: no sum across
    them, row 17944), its epilogue translated once on the call's whole logical domain (`_bound_whole`,
    `LogicalProgram`), so a hook reading its domain (an update scaled by the gradient's width, or by its
    depth: a prologue's ranges' one) reads the call's, not a device's; `prologue`, the call's prologue, its
    sides and their axes. The split read from the operands' types, the Explicit axes': a mesh's Auto axes the
    map holds manual too, every operand replicated over them (a data axis beside an Explicit tensor one, row
    17871). A mesh axis splitting both, the rows' alone (`ragged_placement`'s rule: an axis places the first
    dimension it splits), the columns gathered along it. The rows' columns split under a prologue only
    where it computes each device's share of them from that share alone (`_prologue_follows`: a cast, a
    scale a column, declared column-local), its sides along them split alike. None where no such
    split holds (the call whole, its contracted rows or tables split, another split; a prologue reading the
    rows' columns whole) or no cell computes the translated logical hook, or a device's columns hold no whole
    cells of it (`locality.resolve_local_hook`: a hook needing its whole output, or one reading 32-column
    blocks split at 48 columns, keeps its whole-output path, row 17897): the call placed as its operands lie
    (`launched_whole`)."""
    from dew.nn.sharding import explicit_spec, typed_mesh

    prologue, prologue_arrays, prologue_axes = prologue
    tables, structure = jax.tree.flatten(gather)
    operands = (lhs, rhs, group_sizes, *prologue_arrays, *tables, *epilogue_sides[0])
    prepared = None
    if ((prologue is not None or epilogue is not None)
            and any(explicit_spec(op) is not None for op in operands if op is not None)):
        prepared = _prepare_hooks(lhs, rhs, (prologue, prologue_arrays, prologue_axes),
                                  epilogue, epilogue_sides, out_dtype=out_dtype)
    fallback_units = (None if prepared is None
                      else (prepared.cell_units['rows'] or 1, prepared.cell_units['columns'] or 1))
    found = _kept_splits(operands, prologue_axes, 3 + len(prologue_arrays) + len(tables), epilogue_sides[1],
                         cell_units=None if prepared is None else prepared.cell_units)
    if found is None:
        return None, fallback_units
    kept, splits, splitting = found
    with typed_mesh(splitting):
        mapped = _cells_mapped(gradient, operands, (prologue, prologue_arrays, prologue_axes),
                               (tables, structure), epilogue, epilogue_sides, kept, splits,
                               out_dtype=out_dtype, meaning_for=meaning_for, gather_orig=gather,
                               prepared=prepared)
    return mapped, fallback_units


class _PreparedHooks(NamedTuple):
    """Whole-domain translated prologue/epilogue hooks and their per-axis cell units, computed once before
    split selection and reused by `_cells_mapped` without re-tracing."""

    held: Hooks
    summed: jnp.dtype
    pro_basis: object
    ep_basis: object
    cell_units: dict[str, int]


def _prepare_hooks(lhs, rhs, prologue: tuple, epilogue: Callable | None, epilogue_sides: tuple, *,
                   out_dtype) -> _PreparedHooks:
    """Translate `prologue` and `epilogue` once on the whole logical domain and derive per-axis cell units
    `{'rows': ..., 'columns': ...}` (`0` for any axis the hook is not shard-local along) for Explicit
    placement scoring (`gemm_xla`)."""
    from dew.nn.kernels._gemm.locality import basis_axis_units, local_basis

    prologue_fn, prologue_arrays, prologue_axes = prologue
    epilogue_arrays, epilogue_axes = epilogue_sides
    held, summed = _bound_whole(lhs, rhs, prologue, epilogue, epilogue_sides, out_dtype=out_dtype)
    row_unit, col_unit = 1, 1
    pro_basis = None
    if prologue_fn is not None:
        if held.ranges == 1 and held.prologue is not None:
            pro_sides, pro_axes, _ = hook_sides.launchable(prologue_arrays, prologue_axes)
            pro_basis = local_basis(
                held.prologue, pro_sides, pro_axes, ('rows', 'depth'),
                lhs.dtype, product_dtype(lhs.dtype, rhs.dtype), (lhs.shape[0], lhs.shape[-1]),
            )
            _, depth_unit = basis_axis_units(pro_basis)
            row_unit = 0 if depth_unit is None else math.lcm(row_unit, depth_unit)
        else:
            row_unit = 0
    ep_basis = None
    if epilogue is not None:
        if held.epilogue is not None:
            ep_basis = local_basis(
                held.epilogue, epilogue_arrays, epilogue_axes, ('rows', 'columns'),
                jnp.float32, out_dtype, (lhs.shape[-1], rhs.shape[-1]),
            )
            ep_row, ep_col = basis_axis_units(ep_basis)
            if ep_row is None:
                row_unit = 0
            elif row_unit > 0:
                row_unit = math.lcm(row_unit, ep_row)
            col_unit = 0 if ep_col is None else math.lcm(col_unit, ep_col)
        else:
            row_unit, col_unit = 0, 0
    return _PreparedHooks(held, summed, pro_basis, ep_basis, {'rows': row_unit, 'columns': col_unit})


def _kept_splits(operands: tuple, prologue_axes: tuple, head: int, epilogue_axes: tuple, *,
                 cell_units: dict[str, int] | None = None) -> tuple | None:
    """`cells_mapped`'s split of a kernel gradient's `operands`, delegated to `gemm_xla.gradient_cell_splits`
    so mapped primal and portable derivatives derive one identical Explicit cell placement."""
    from dew.nn.kernels.gemm_xla import gradient_cell_splits

    return gradient_cell_splits(operands, prologue_axes, head, epilogue_axes, cell_only=True,
                                cell_units=cell_units)


def _cells_mapped(gradient: Callable, operands: tuple, prologue: tuple, gather: tuple, epilogue,
                  epilogue_sides, kept: dict, splits: dict, *, out_dtype,
                  meaning_for: Callable[[tuple], Callable] | None = None, gather_orig=None,
                  prepared: _PreparedHooks | None = None) -> jax.Array | None:
    """`cells_mapped`'s map over its `splits`' devices' cells on the mesh in context, each operand split along
    its `kept` dimensions: None where their axes are not the mesh's or held manual already, or no cell
    computes the translated logical hook, or a device's shard holds no whole cells of it."""
    from dew.mesh import mesh_axes
    from dew.nn.kernels._gemm.locality import resolve_local_hook
    from dew.nn.sharding import manual_map

    lhs, rhs, group_sizes = operands[:3]
    prologue, prologue_arrays, prologue_axes = prologue
    tables, structure = gather
    epilogue_arrays, epilogue_axes = epilogue_sides
    mesh = jax.sharding.get_abstract_mesh()
    held_axes = [axis for split in splits.values() for axis in mesh_axes(split)]
    if not all(axis in mesh.axis_names and axis not in mesh.manual_axes for axis in held_axes):
        return None
    prologued = splits['rows'] is not None and prologue is not None
    bound, formed = None, prologue
    summed = out_dtype
    if epilogue is not None or prologued:
        # Reuse the whole-domain translation already computed before split selection (zero re-trace).
        if prepared is None:
            prepared = _prepare_hooks(lhs, rhs, (prologue, prologue_arrays, prologue_axes), epilogue,
                                      epilogue_sides, out_dtype=out_dtype)
        held, summed = prepared.held, prepared.summed
        shards = {name: math.prod(mesh.shape[axis] for axis in mesh_axes(split))
                  for name, split in splits.items()}
        if prologued:
            if held.ranges != 1 or held.prologue is None:
                return None
            found_pro = resolve_local_hook(prepared.pro_basis, product_dtype(lhs.dtype, rhs.dtype),
                                           split_cols=True)
            if found_pro is None:
                return None
            formed, _, depth_unit = found_pro
            if lhs.shape[-1] % (shards['rows'] * depth_unit):
                return None
        if epilogue is not None:
            if held.epilogue is None:
                return None
            found_ep = resolve_local_hook(
                prepared.ep_basis, out_dtype,
                split_rows=splits['rows'] is not None, split_cols=splits['columns'] is not None,
            )
            if found_ep is None:
                return None
            bound, row_unit, col_unit = found_ep
            if ((splits['rows'] is not None and lhs.shape[-1] % (shards['rows'] * row_unit))
                    or (splits['columns'] is not None and rhs.shape[-1] % (shards['columns'] * col_unit))):
                return None
    prologues = len(prologue_arrays)

    def local(lhs, rhs, group_sizes, *rest):
        held = rest[prologues:prologues + len(tables)]
        sides, axes_of, _ = (hook_sides.launchable(rest[:prologues], prologue_axes) if formed is not prologue
                             else (rest[:prologues], prologue_axes, ()))
        return gradient(lhs, rhs, group_sizes, prologue=formed, prologue_arrays=sides, prologue_axes=axes_of,
                        gather=jax.tree.unflatten(structure, held), epilogue=bound, summed_as=summed,
                        epilogue_sides=(rest[prologues + len(tables):], epilogue_axes))

    def placed(place: int, operand) -> jax.sharding.PartitionSpec:
        # A dimension of one (a row factor `[1]` the hook broadcasts, `sides._whole`) replicated, broadcast
        # on each device's cells as on the whole call's.
        entries = [None] * operand.ndim
        for name, split in splits.items():
            dim = kept[name].get(place)
            if dim is not None and split is not None and operand.shape[dim] > 1:
                entries[dim] = split
        return jax.sharding.PartitionSpec(*entries)

    specs = tuple(None if operand is None else placed(place, operand)
                  for place, operand in enumerate(operands))
    out_spec = jax.sharding.PartitionSpec(None, splits['rows'], splits['columns'])
    if meaning_for is not None and (formed is not prologue or bound is not epilogue):
        # Primal runs per-shard with translated `LogicalProgram` (zero all-gather, whole-domain
        # constants baked in); bind the exact chosen splits into the whole-domain `meaning` so
        # derivatives share one placement without re-translating hooks or re-solving splits.
        meaning = meaning_for((splits['rows'], splits['columns']))

        def mapped_primal(l_arg, r_arg, g_arg, pro_arg, tbl_arg, ep_arg):
            flat_tbls, _ = jax.tree.flatten(tbl_arg)
            return manual_map(local, specs, out_spec)(l_arg, r_arg, g_arg, *pro_arg, *flat_tbls, *ep_arg)

        bound_call = bind(
            Statement("test_a_grouped_gemm_holds_every_order", meaning=meaning),
            Realization(mapped_primal, launch=True, pulled=_pulled_by(meaning)),
        )
        return bound_call(lhs, rhs, group_sizes, prologue_arrays, gather_orig, epilogue_arrays)
    return manual_map(local, specs, out_spec)(*operands)


def transposed_hooks(prologue, lhs, prologue_arrays: tuple, prologue_axes: tuple, epilogue,
                     epilogue_axes: tuple, compute) -> tuple:
    """A kernel gradient's (`gemm._gemm_t`'s) launch's hooks of its `prologue` on `lhs`'s rows and its
    `epilogue`: the prologue's launchable parts (`hooks.launch_parts`: its rows in column ranges, `ranges`)
    and its sides laid as a launch takes them, the rows widened to the product's dtype after the prologue,
    which reads and rounds them in their own (as the portable program's: `prologue(lhs).astype(lhs.dtype)`,
    then the product). `(hooks, prologue sides, (function, axes, broadcast, ranges))`."""
    from dew.nn.kernels._gemm.hooks import launch_parts
    from dew.nn.kernels.gemm import _in_dtype

    fn, ops, along, parts = launch_parts(prologue, lhs, prologue_arrays, prologue_axes)
    sides, axes, broadcast = hook_sides.launchable(ops, along)
    rewrite = (fn if fn is None or compute == jnp.dtype(lhs.dtype)
               else functools.partial(_in_dtype, fn, jnp.dtype(lhs.dtype)))
    hooks = Hooks(rewrite, axes, epilogue, epilogue_axes, prologue_broadcast=broadcast, ranges=parts)
    return hooks, sides, (fn, axes, broadcast, parts)


def _bound_whole(lhs, rhs, prologue: tuple, epilogue: Callable | None, epilogue_sides: tuple, *,
                 out_dtype) -> tuple[Hooks, jnp.dtype]:
    """A kernel gradient's hooks and summation dtype before restricting them to a device's cells (its
    `grouped_matmul.tgmm_call`'s hooks: `transposed_hooks`, its prologue's ranges the gradient's depth), every
    operand abstract (its shape and dtype alone: nothing formed to bind them)."""
    def abstract(value, dtype=None):
        return None if value is None else jax.ShapeDtypeStruct(value.shape, dtype or value.dtype)

    prologue, prologue_arrays, prologue_axes = prologue
    epilogue_arrays, epilogue_axes = epilogue_sides
    compute = product_dtype(lhs.dtype, rhs.dtype)
    hooks, _, _ = transposed_hooks(prologue, abstract(lhs), tuple(map(abstract, prologue_arrays)),
                                       prologue_axes, epilogue, epilogue_axes, compute)
    summed = _summed_dtype(epilogue, out_dtype, lhs, rhs, epilogue_arrays, epilogue_axes, hooks.ranges)
    return hooks, summed


def device_rows(run: Callable, lhs, matrix, group_sizes, sides: tuple, side_axes: tuple, *, dense: bool,
                extra: tuple = (), out_specs=None):
    """`run(lhs, matrix, sizes, *sides, *extra)` on each device's rows where a mesh splits `lhs`'s rows alone
    (`projections.rows_split`): each device's call its own (`sharding.on_shards`) over its share of each
    group (`projections.local_sizes`: a group crossing a device's edge its rows on each side, an empty group
    none; a dense product's one group its rows), its matrix, the sizes, `extra` and each side spanning no
    rows whole there, and each side whose `'rows'` axis is non-leading split along that declared coordinate,
    no exchange made of a matrix every device holds. None where no mesh splits the rows alone."""
    from dew.mesh import mesh_axes
    from dew.nn.kernels.projections import local_sizes, rows_split
    from dew.nn.sharding import on_shards

    split = rows_split(lhs)
    if split is None:
        return None
    # A dense product's one group a device's rows, known as it traces; a grouped one's its share of each.
    table = () if dense else (group_sizes,)

    def local(lhs, matrix, *rest):
        sizes = (np.full((1,), lhs.shape[0], np.int32) if dense
                 else local_sizes(rest[0], lhs.shape[0], mesh_axes(split[0])))
        return run(lhs, matrix, sizes, *rest[len(table):])

    start = 2 + len(table)
    rowless = tuple(at for at, axes in enumerate(side_axes, start=start) if 'rows' not in axes)
    heads = {at: axes.index('rows') for at, axes in enumerate(side_axes, start=start)
             if 'rows' in axes and axes.index('rows') > 0}
    extras = tuple(range(start + len(sides), start + len(sides) + len(extra)))
    return on_shards(local, split, (lhs, matrix, *table, *sides, *extra),
                     whole=(1, *range(2, start), *rowless, *heads, *extras),
                     heads=heads, split=split[0], out_specs=out_specs)


def _launched(lhs, rhs, group_sizes, hook, sides: tuple, outs: tuple[tuple, tuple], summed_as: tuple,
              options: dict, *, side_axes: tuple | None = None,
              plain: tuple = (None, (), ())) -> tuple | None:
    """The kernels `grouped_matmul.GROUPED` chooses for `lhs @ rhs` plain and with `hook` its epilogue over
    `sides` (`outs`, each one's outputs), read without reporting them (`selection.selected`), and their
    cases (`_keeps_launch`'s); None where a chosen kernel refuses the hooked one."""
    # A question its call's launches answer, which no program emits as traced: they certify nothing
    # (`_cache.trial`), the call `_gemm` makes after it certifying its own.
    side_axes = (('rows', 'columns'),) * len(sides) if side_axes is None else side_axes
    found = []
    with _cache.trial():
        for hooks in ((*plain, outs[0]), (hook, sides, side_axes, outs[1])):
            try:
                case = _case(lhs, rhs, group_sizes, hooks, summed_as, options)
                found.append((grouped_matmul._chosen(case, selected=None).kernel, case))
            except selection.KernelRefused:
                if not found:
                    raise
                return None
    return tuple(kernel for kernel, _ in found), tuple(case for _, case in found)


def _case(lhs, rhs, group_sizes, hooks: tuple, summed_as: tuple, options: dict, *,
          stages: tuple[generation.Choice, ...] = ()) -> grouped_matmul.GroupedCase:
    """The case of the stated call as `_gemm` makes it, in the role its options carry (`derived`, a reverse
    pass's)."""
    group_sizes = DENSE_SIZES if group_sizes is None else group_sizes
    called = {'transpose_rhs': options['transpose_rhs'], 'precision': options['precision'],
              'interpret': xla_products.interpreted(options['interpret_on_cpu']),
              'dense': options['dense'], 'paired': None, 'first': options['first'],
              'gather': options['gather'], 'scatter': None, 'summed_as': summed_as}
    dtypes = hooks[-1]
    before = options.get("before", (None, (), ()))
    whole = launched_whole(lhs, rhs, group_sizes, before[1], hooks[1], options['first'], options['gather'])
    call, product = _gemm_call(lhs, rhs, group_sizes, *before, *hooks, several=len(dtypes) > 1, **called)
    return grouped_matmul.grouped_case(*call, product=product, whole=whole, stages=stages,
                                       derived=options.get('derived', False))


def prologue_pulled(prologue, lhs, arrays: tuple, d, matrix, group_sizes, prior, compute, options: dict, *,
                    emit_operand: bool):
    """`lhs`'s and an entrywise prologue's side operands' cotangents (`gemm._entrywise`) as the epilogue of
    the product forming the operand's (`d @ matrix`, plus a paired product's `prior` where given): each
    entry's sum rounded to `compute` as the operand's cotangent, then the VJP of the prologue rounded to it,
    traced by JAX on the hook's tiles of `lhs` and the sides, one output each, and the prologue's operand
    the VJP formed (the kernel gradient's rows, `gemm._pulled`); None where a block names the prologue's
    pullback apart or that hook would move the product off the launch its plain product runs on
    (`_pulled_launch`), whose caller then pulls the cotangent back apart (`gemm._prologue_cotangents`)."""
    dtype = jnp.dtype(compute)
    pulled = PulledPrologue(_meaning_of(prologue), dtype, prior is not None, not options['dense'],
                            emit_operand)
    sides = (*(() if prior is None else (prior,)), lhs, *arrays)
    outs = (jnp.dtype(lhs.dtype), *(jnp.dtype(array.dtype) for array in arrays),
            *((dtype,) if emit_operand else ()))
    found = _pulled_launch(prologue, pulled, sides, (('rows', 'columns'),) * len(sides), d, matrix,
                           group_sizes, outs, options)
    if found is None:
        return None
    d_lhs, *found = found
    if emit_operand:
        return d_lhs, tuple(found[:-1]), found[-1]
    return d_lhs, tuple(found), None


def _pulled_launch(prologue, pulled, sides: tuple, axes: tuple, d, matrix, group_sizes, outs: tuple,
                   options: dict) -> list | None:
    """`d @ matrix` with `pulled` its epilogue over `sides` (each laid on `axes`) and, a grouped call's, its
    row mask (`routed_rows`), its outputs `outs`: `_gemm`'s, where it runs on the launch its plain product
    runs on (`_keeps_launch`), else None; None too where a block names the prologue's pullback
    (`generation.Choice.PROLOGUE_PULLBACK`: a standalone launch or XLA's), which then runs apart as named, a
    product's pullback and a combined one's alike. `pulled` declared as the prologue is: column-local, each
    row its own where the prologue's is (a grouped call's, `gemm._entrywise`)."""
    if generation.kernel_named(generation.Choice.PROLOGUE_PULLBACK) is not None:
        return None
    rows_local = isinstance(prologue, ColumnLocal) and prologue.rows_local
    hook = ColumnLocal(pulled, rows_local=rows_local) if column_local(prologue) else pulled
    if not options['dense']:
        active = routed_rows(group_sizes, sides[0].shape[0]).astype(jnp.int32)
        sides, axes = (*sides, active), (*axes, ('rows',))
    if not _keeps_launch(d, matrix, group_sizes, hook, sides, outs, (pulled.dtype,), options,
                         side_axes=axes):
        return None
    return list(_gemm(d, matrix, group_sizes, None, (), (), hook, sides, axes, outs, several=True,
                      summed_as=(pulled.dtype,), **options))


def _stored_call(rows, matrix, epilogue, *, precision, interpret_on_cpu, prologue, applied) -> tuple:
    """A dense projection storing a consumer as `stored_launch` and `plain_on_rime` ask of it: its rows (an
    already formed operand, the launch's input), its matrix as a bank, its epilogue sides and axes, and its
    call's options, both arms loading the prologue's side tiles."""
    before = (prologue.fn, *hook_sides.split(prologue.sides, "prologue", None))
    if applied is not None:
        rows, before = applied, (None, (), ())
    sides, axes = hook_sides.split(epilogue.sides, "epilogue", None)
    options = {"transpose_rhs": False, "precision": precision, "interpret_on_cpu": interpret_on_cpu,
               "dense": True, "first": None, "gather": None, "before": before}
    return rows, jax.ShapeDtypeStruct((1, *matrix.shape), matrix.dtype), sides, axes, options


def stored_launch(rows, matrix, epilogue, after, outputs, **call) -> selection.Refusal | None:
    """The refusal the products' selection gives a dense projection storing its consumer `after` in its
    launch (`fused_gemm.StoredLaunch.launch`): the stage's own requirement, raised there where the epilogue
    is named (`grouped_matmul._chosen`), else any launch but Rime's GEMM; None where Rime's GEMM takes it."""
    rows, bank, sides, axes, options = _stored_call(rows, matrix, epilogue, **call)
    with _cache.trial():
        case = _case(rows, bank, None, (after, sides, axes, outputs), (rows.dtype,), options,
                     stages=(generation.Choice.GEMM_EPILOGUE,))
        try:
            route = grouped_matmul._chosen(case, selected=None)
        except selection.KernelRefused as refused:
            return refused.first
    if route.kernel == grouped_matmul.RIME.name:
        return None
    return route.refusal or selection.Refusal(
        'launch', f"the products' selection runs {route.kernel}, not Rime's GEMM", row=generation.INHERENT)


def plain_on_rime(rows, matrix, epilogue, **call) -> bool:
    """Whether the plain projection, its own epilogue alone, runs Rime's GEMM as the one storing its consumer
    does (`fused_gemm.StoredLaunch.plain_on_rime`): the unhooked projection may be a measured XLA cell with
    no comparable tile."""
    rows, bank, sides, axes, options = _stored_call(rows, matrix, epilogue, **call)
    with _cache.trial():
        case = _case(rows, bank, None, (epilogue.fn, sides, axes, (rows.dtype,)), (rows.dtype,), options)
        return grouped_matmul._chosen(case, selected=None).kernel == grouped_matmul.RIME.name


def _prologue_launch(lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, out_dtype,
                     options: dict) -> str | None:
    """The kernel a kernel gradient with `prologue` on its rows runs on, where it is the launch its plain
    product runs on (`grouped_matmul.GROUPED`'s choice, read without reporting it: `selection.selected`),
    each the call `_gemm_t` makes of it (`grouped_matmul.tgmm_call`), and forms them once there: its tile one
    column tile of the gradient (`_formed_once`). Elsewhere (a launch taking no prologue on its kernel
    gradient; a gradient wider than its tile) the rows are formed by XLA and the product is the plain one's
    (`_kernel_gradient`), never XLA's program of the whole product: None."""
    interpret = xla_products.interpreted(options['interpret_on_cpu'])
    dense = group_sizes is None
    sizes = DENSE_SIZES if dense else group_sizes.astype(jnp.int32)
    product = declared(lhs.dtype, options['precision'], outputs=(out_dtype,), operands=(lhs.dtype, rhs.dtype))
    # A parted prologue's rows' further ranges its first sides (`launch_parts`), as `_gemm_t` launches it.
    fn, ops, along, parts = launch_parts(prologue, lhs, prologue_arrays, prologue_axes)
    sides, axes, broadcast = hook_sides.launchable(ops, along)
    kernels = []
    for hooks, after in ((NO_HOOKS, ()),
                         (Hooks(fn, axes, prologue_broadcast=broadcast, ranges=parts), sides)):
        call = grouped_matmul.tgmm_call(lhs, rhs.astype(lhs.dtype), sizes, after, options['gather'],
                                        out_dtype=out_dtype, hooks=hooks, interpret=interpret,
                                        promoted=product.promoted, dense=dense)
        case = grouped_matmul.grouped_case(*call, product=product,
                                           whole=launched_whole(lhs, rhs, sizes, after, options['gather']),
                                           derived=True)
        try:
            kernels.append(selection.selected(grouped_matmul.GROUPED, case).name)
        except selection.KernelRefused:
            if hooks is NO_HOOKS:
                raise
            return None
    return kernels[1] if kernels[0] == kernels[1] else None


def product_dtype(lhs_dtype, rhs_dtype) -> jnp.dtype:
    """The dtype a product of `lhs_dtype` and `rhs_dtype` values computes in: the one whose values hold the
    other's every value (`dtype_lossless_in`: bf16 or an 8-bit float into fp32), else JAX's promotion of the
    two, which promotes no 8-bit float implicitly and is asked of none it holds."""
    lhs_dtype, rhs_dtype = jnp.dtype(lhs_dtype), jnp.dtype(rhs_dtype)
    if dtype_lossless_in(rhs_dtype, lhs_dtype):
        return lhs_dtype
    return rhs_dtype if dtype_lossless_in(lhs_dtype, rhs_dtype) else jnp.promote_types(lhs_dtype, rhs_dtype)


def part_counts(lhs_dtype, rhs_dtype, precision) -> tuple[int, int] | None:
    """The bf16 parts each operand of a product is multiplied as on a family's launch, its operands' values
    `lhs_dtype`'s and `rhs_dtype`'s: where the product is fp32's and asked whole above the default precision,
    which the families' tensor cores multiply only in TF32, each operand's bf16 parts
    (`product.bf16_part_count`: derived via `error.product_precision` for fp32, `product.parts` for 16-bit),
    each pair's product exact and their sums fp32's (`TermPlan`); None where the product is the operands'
    own (a 16-bit one's, an fp32 one at the default precision TF32's, a declared algorithm's a portable
    route's)."""
    if (product_dtype(lhs_dtype, rhs_dtype) != jnp.float32
            or asks_default_precision(precision, configured=True)
            or not exact_products(precision, jnp.float32)):
        return None
    return bf16_part_count(lhs_dtype), bf16_part_count(rhs_dtype)


class Beside(NamedTuple):
    """`rows` (`[rows, depth]`) by `matrices` side by side (`gemm`'s `beside`, each `[depth, width]`, one
    output each in `out_dtype`) as `gemm` binds them, a dense call's (`beside`): its grouped case
    (`grouped_matmul.grouped_case`), the one candidate `side_by_side`'s route, its pin's check and
    `beside_pays`' price read.
    The operands abstract (`jax.ShapeDtypeStruct`) or arrays, `whole` whether a launch sees them whole (no
    automatic mesh axis splits them; a device's own rows where the caller maps them per shard)."""

    rows: Any
    matrices: tuple
    out_dtype: Any
    precision: PrecisionLike
    whole: bool
    case: Any


def beside(rows, matrices: tuple, out_dtype, precision: PrecisionLike, *, whole: bool) -> Beside:
    """`rows` by `matrices` side by side as `gemm` binds them (`Beside`)."""
    grouped = tuple(jax.ShapeDtypeStruct((1, *matrix.shape), matrix.dtype) for matrix in matrices)
    dtypes = (jnp.dtype(out_dtype),) * len(matrices)
    call, product = _gemm_call(rows, grouped[0], DENSE_SIZES, None, (), (), None, (), (), dtypes,
                               several=True, transpose_rhs=False, interpret=False, precision=precision,
                               dense=True, paired=None, first=None, gather=None, scatter=None, summed_as=(),
                               beside=grouped[1:])
    return Beside(rows, matrices, out_dtype, precision, whole,
                  grouped_matmul.grouped_case(*call, product=product, whole=whole))


def side_by_side(candidate: Beside) -> generation.Route | None:
    """The forward's route where a launch takes `candidate`'s matrices side by side (Rime's GEMMs'), else
    None, decided unreported (`selection.decided`), a named kernel's refusal raised
    (`selection.KernelRefused`, as `gemm` would raise it): the route the call runs and reports where its
    caller hands it on (`gemm`'s `selected`), the call selected once: a layer's choice of the side-by-side
    product over its projections apart (`dew.nn.joined.side_by_side`)."""
    forward = selection.decided(grouped_matmul.GROUPED, candidate.case)
    return forward if forward.kernel == grouped_matmul.RIME.name else None


def kernel_gradients_beside(lhs, cotangents: tuple, group_sizes, table: jax.Array | Gather | None = None, *,
                            out_dtype, precision: PrecisionLike, interpret_on_cpu: bool) -> tuple:
    """`gemm_t` of `lhs` with each of `cotangents` (one dtype and count of rows): their kernel gradients from
    one launch over the cotangents side by side where Rime's takes it (`tgmm_call`'s `beside`: a gated
    MLP's gate and up kernel gradients), else each its own (`_gemm_t`), the meaning it is bound by
    (`derivatives.bind`), which a vmapped call and every reverse order run. The rows are `lhs`'s at
    `table`'s entries where given (`gemm_t`'s `gather` of the rows: a mixture's tokens where they lie), read
    there by the one launch."""
    first, dense = cotangents[0], group_sizes is None
    sizes = jnp.full((1,), lhs.shape[0], jnp.int32) if dense else group_sizes.astype(jnp.int32)

    def apart(lhs, sizes, table, *cotangents):
        if (len(cotangents) >= 2 and not dense and table is not None and not interpret_on_cpu
                and jnp.dtype(lhs.dtype) == jnp.dtype(cotangents[0].dtype)
                and (pre := grouped_matmul.gather_for_tgmm(lhs, table)) is not None):
            lhs, table = pre, None
        tables = None if table is None else (table, None)
        return tuple(_gemm_t(lhs, each, None if dense else sizes, None, (), (), out_dtype=out_dtype,
                             precision=precision, interpret_on_cpu=interpret_on_cpu, gather=tables,
                             derived=True)
                     for each in cotangents)

    if (part_counts(lhs.dtype, first.dtype, precision) is not None
            or any(each.dtype != first.dtype or each.shape[0] != first.shape[0] for each in cotangents)):
        return apart(lhs, sizes, table, *cotangents)
    compute = product_dtype(lhs.dtype, first.dtype)
    product = declared(compute, precision, outputs=(out_dtype,), operands=(lhs.dtype, first.dtype))

    def together(lhs, sizes, table, *cotangents, interpret):
        # Their one launch's call made once (`grouped_matmul.grouped_case`, its operands' placement read), its
        # route (`rime_route`: False where Rime's GEMMs take them apart), its admission and its launch read
        # in this context; Rime's GEMMs refusing the cotangents side by side, or another route chosen, runs
        # them apart.
        tables = None if table is None else (table, None)
        call = grouped_matmul.tgmm_call(
            lhs.astype(compute), cotangents[0].astype(compute), sizes, (), tables, out_dtype=out_dtype,
            hooks=NO_HOOKS, interpret=interpret, promoted=product.promoted, dense=dense,
            beside=tuple(each.astype(compute) for each in cotangents[1:]))
        case = grouped_matmul.grouped_case(*call, product=product,
                                           whole=launched_whole(lhs, sizes, table, *cotangents), derived=True)
        route = rime_route(case)
        launched = route and grouped_matmul.case_launch(case, selected=route)
        if callable(launched):
            return tuple(launched())
        return apart(lhs, sizes, table, *cotangents)

    # The groups and the table operands of the call (a vmapped grouped pullback's, each batch's own), never
    # constants it closes over (`custom_vmap` lifts none batched).
    @jax.custom_batching.custom_vmap
    def dispatched(lhs, sizes, table, *cotangents):
        return xla_products.dispatched(one_call(together), apart, interpret_on_cpu, lhs, sizes, table,
                                       *cotangents)

    @dispatched.def_vmap
    def batched(axis_size, in_batched, lhs, sizes, table, *cotangents):
        del axis_size
        if not any(jax.tree.leaves(in_batched)):
            return dispatched(lhs, sizes, table, *cotangents), (False,) * len(cotangents)
        axes = tuple(jax.tree.map(lambda batched: 0 if batched else None, each) for each in in_batched)
        return jax.vmap(apart, in_axes=axes)(lhs, sizes, table, *cotangents), (True,) * len(cotangents)

    differentiable = bind(
        Statement("test_a_paired_products_kernel_gradients_hold_every_order", meaning=apart),
        Realization(dispatched, launch=True, pulled=_pulled_by(apart)))
    return differentiable(lhs, sizes, table, *cotangents)


def _joined_contraction_axes(
    d_placed: jax.sharding.NamedSharding | None, m_placed: jax.sharding.NamedSharding | None,
    m_ndim: int, mat_k_axis: int, first, group_sizes,
) -> tuple[str, ...] | None:
    """Matching Explicit axes splitting the contracted axis of `d` and `m` (empty when unsharded, None when
    mismatched or incompatible with local joining inside `shard_map`)."""
    from dew.mesh import explicit_placement, mesh_axes
    from dew.nn.sharding import spec_partitions

    d_parts = None if d_placed is None else spec_partitions(d_placed.spec, 2)
    m_parts = None if m_placed is None else spec_partitions(m_placed.spec, m_ndim)
    if first is not None and m_parts is not None and m_parts[0] is not None:
        return None
    d_k = () if d_parts is None else mesh_axes(d_parts[1])
    m_k = () if m_parts is None else mesh_axes(m_parts[mat_k_axis])
    if d_k != m_k:
        return None
    if not d_k:
        return ()
    assert d_placed is not None and m_placed is not None and d_parts is not None and m_parts is not None
    if (d_placed.mesh != m_placed.mesh or d_placed.spec.reduced or d_placed.spec.unreduced
            or m_placed.spec.reduced or m_placed.spec.unreduced):
        return None
    k_set = frozenset(d_k)
    if not k_set.isdisjoint(mesh_axes(d_parts[0])):
        return None
    k_idx = m_ndim + mat_k_axis if mat_k_axis < 0 else mat_k_axis
    if any(not k_set.isdisjoint(mesh_axes(p)) for i, p in enumerate(m_parts) if i != k_idx):
        return None
    if (group_sizes is not None and (sz_p := explicit_placement(jax.typeof(group_sizes))) is not None
            and not k_set.isdisjoint(mesh_axes(spec_partitions(sz_p.spec, 1)[0]))):
        return None
    return d_k


def _manual_k_mesh(mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh, k_set: frozenset[str]
                   ) -> jax.sharding.AbstractMesh:
    """Abstract mesh identical to `mesh` with `k_set` marked Manual for local route probing."""
    axis_types = tuple(jax.sharding.AxisType.Manual if a in k_set else t
                       for a, t in zip(mesh.axis_names, mesh.axis_types, strict=True))
    return jax.sharding.AbstractMesh(mesh.axis_sizes, mesh.axis_names, axis_types=axis_types,
                                     abstract_device=mesh.abstract_mesh.abstract_device)


def _joined_local_plan(
    d0: jax.Array, m0: jax.Array, d_placed: jax.sharding.NamedSharding | None,
    m_placed: jax.sharding.NamedSharding | None, k_axes: tuple[str, ...], group_sizes,
    joined_m_shape: list[int], total_k: int, groups: int, mat_k_axis: int, mat_n_axis: int,
    compute: jnp.dtype, stored: jnp.dtype, wide: jnp.dtype, unreduced: frozenset[str],
    options: dict,
) -> tuple:
    """Build per-device probe shapes, byte dimensions, and contraction-axis reduction plan for
    `joined_input_cotangent`."""
    from dew.mesh import kept_axes
    from dew.nn.contracted import kept_partial
    from dew.nn.kernels.projections import device_rows as rows_held, rows_split
    from dew.nn.sharding import spec_partitions

    rows, out_cols, first = d0.shape[0], m0.shape[mat_n_axis], options['first']
    if not k_axes:
        d_sds = jax.ShapeDtypeStruct((rows, total_k), compute, sharding=d_placed)
        m_sds = jax.ShapeDtypeStruct(tuple(joined_m_shape), compute, sharding=m_placed)
        whole = launched_whole(d0, m0, group_sizes, (), (), None, first, None, None, ())
        split0 = None if whole else rows_split(d0)
        local_rows = rows if split0 is None else rows_held(d0, split0).shape[0]
        return (d0, m0, d_sds, m_sds, group_sizes, None, stored,
                local_rows, out_cols, groups, total_k, contextlib.nullcontext())
    assert d_placed is not None and m_placed is not None
    mesh, k_set = d_placed.mesh, frozenset(k_axes)
    k_shards = math.prod(mesh.shape[a] for a in k_axes)
    manual_mesh = _manual_k_mesh(mesh, k_set)
    d_local_spec = kept_axes(d_placed.spec, lambda a: a not in k_set)
    m_local_spec = kept_axes(m_placed.spec, lambda a: a not in k_set)
    d_local_sh = jax.sharding.NamedSharding(manual_mesh, d_local_spec)
    m_local_sh = jax.sharding.NamedSharding(manual_mesh, m_local_spec)
    m0_local_shape = list(m0.shape)
    m0_local_shape[mat_k_axis] //= k_shards
    mj_local_shape = list(joined_m_shape)
    mj_local_shape[mat_k_axis] = total_k // k_shards
    d0_probe = jax.ShapeDtypeStruct((rows, d0.shape[1] // k_shards), compute, sharding=d_local_sh)
    m0_probe = jax.ShapeDtypeStruct(tuple(m0_local_shape), compute, sharding=m_local_sh)
    d_sds = jax.ShapeDtypeStruct((rows, total_k // k_shards), compute, sharding=d_local_sh)
    m_sds = jax.ShapeDtypeStruct(tuple(mj_local_shape), compute, sharding=m_local_sh)
    sz_probe = (None if group_sizes is None else jax.ShapeDtypeStruct(
        group_sizes.shape, group_sizes.dtype,
        sharding=jax.sharding.NamedSharding(manual_mesh, jax.sharding.PartitionSpec())))
    out_free = jax.sharding.PartitionSpec(
        spec_partitions(d_local_spec, 2)[0], spec_partitions(m_local_spec, m0.ndim)[mat_n_axis])
    out_sharding = jax.sharding.NamedSharding(mesh, out_free)
    kept_u = kept_partial(unreduced, k_axes, out_sharding)
    local_out_dtype = wide if any(axis not in kept_u for axis in k_axes) else stored
    local_rows = d_local_sh.shard_shape(d0_probe.shape)[0]
    m_shard = m_local_sh.shard_shape(tuple(m0_local_shape))
    local_groups = (1 if options['dense'] or group_sizes is None
                    else (groups if first is not None else m_shard[0]))
    return (d0_probe, m0_probe, d_sds, m_sds, sz_probe, out_sharding, local_out_dtype,
            local_rows, m_shard[mat_n_axis], local_groups, total_k // k_shards,
            jax.sharding.use_abstract_mesh(manual_mesh))


def _joined_route_choice(
    d0_probe, m0_probe, d_sds, m_sds, sz_probe, first, operand_dtype, wide, local_out_dtype,
    prior_bytes: int, concat_bytes: int, can_k_part: bool, options: dict, joined_options: dict, probe_ctx,
) -> tuple[Callable | None, bool]:
    """Select `(kp_launch, can_concat)` for `joined_input_cotangent`: return `(None, False)` with zero
    probes when neither concatenation nor `k_parts=2` is eligible; otherwise check the separate route once,
    carry its quote directly to compete against `k_parts=2`, and gate concatenation on traffic parity."""
    from dew.nn.kernels.gemm import _local_rime_row_case
    from dew.nn.kernels.projections import device_rows as device_rows_spec, rows_split
    from dew.nn.programs import on_each_device

    concat_fits = concat_bytes < prior_bytes
    if not concat_fits and not can_k_part:
        return None, False

    def route_of(lhs_arg, rhs_arg, out_dtype, first_arg, opts, *, need_quote: bool = False
                 ) -> tuple[str, selection.Refusal | None, float | None, jax.sharding.PartitionSpec | None]:
        w = launched_whole(lhs_arg, rhs_arg, sz_probe, (), (), None, first_arg, None, None, ())
        sp = None if w else rows_split(lhs_arg)
        if sp is not None:
            local_case = _local_rime_row_case(
                sp, lhs_arg, rhs_arg, sz_probe, None, (), (), None, (), (), (out_dtype,), first_arg,
                several=False, transpose_rhs=opts['transpose_rhs'], precision=opts['precision'],
                dense=opts['dense'], summed_as=(operand_dtype,), stages=(), derived=opts['derived'])
            if grouped_matmul.row_programs(local_case, lhs_arg.shape[0]) is not None:
                secs = (local_case.rime.quote.seconds
                        if (need_quote and isinstance(local_case.rime, grouped_matmul.RimeLaunch)) else None)
                return grouped_matmul.RIME.name, None, secs, sp
        case = _case(lhs_arg, rhs_arg, sz_probe, (None, (), (), (out_dtype,)), (operand_dtype,), opts)
        route = selection.decided(grouped_matmul.GROUPED, case)
        secs = (case.rime.quote.seconds
                if (need_quote and route.kernel == grouped_matmul.RIME.name
                    and isinstance(case.rime, grouped_matmul.RimeLaunch)) else None)
        return route.kernel, route.refusal, secs, None

    with probe_ctx, _cache.trial():
        sep_kernel, sep_refusal, sep_s, sep_split = route_of(
            d0_probe, m0_probe, wide, first, options, need_quote=can_k_part)
        can_concat = False
        if concat_fits:
            join_kernel, join_refusal, _, _ = route_of(
                d_sds, m_sds, local_out_dtype, None, joined_options)
            can_concat = join_kernel == sep_kernel and not (sep_refusal is None and join_refusal is not None)
        kp_launch: Callable | None = None
        if can_k_part and sep_kernel == grouped_matmul.RIME.name and sep_s is not None:
            if sep_split is None:
                planned = grouped_matmul.k_parted_plan(
                    d0_probe, m0_probe, d0_probe, m0_probe, sz_probe, out_dtype=local_out_dtype,
                    first=first, precision=options['precision'], summed_as=(operand_dtype,))
            else:
                a_kp = device_rows_spec(d0_probe, sep_split)
                m_kp = jax.ShapeDtypeStruct(m0_probe.shape, m0_probe.dtype)
                s_kp = jax.ShapeDtypeStruct(sz_probe.shape, jnp.int32)
                f_kp = None if first is None else jax.ShapeDtypeStruct(first.shape, first.dtype)
                planned = on_each_device(lambda: grouped_matmul.k_parted_plan(
                    a_kp, m_kp, a_kp, m_kp, s_kp, out_dtype=local_out_dtype, first=f_kp,
                    precision=options['precision'], summed_as=(operand_dtype,)))
            if (planned is not None and planned.quote.seconds is not None
                    and planned.quote.seconds <= 2.0 * sep_s):
                if sep_split is None:
                    kp_launch = planned.launch
                else:
                    raw_launch = planned.launch

                    def _mapped_kp(a0, w0, a1, w1, sizes, first_in):
                        return device_rows(
                            lambda a0_s, w0_s, sz_s, a1_s, w1_s, f_s: raw_launch(
                                a0_s, w0_s, a1_s, w1_s, sz_s, f_s),
                            a0, w0, sizes, (a1,), (('rows', None),), dense=False, extra=(w1, first_in))

                    kp_launch = _mapped_kp
    return kp_launch, can_concat


def joined_input_cotangent(
    reached: list[tuple[jax.Array, jax.Array]], group_sizes, compute: jnp.dtype, operand_dtype: jnp.dtype,
    stored: jnp.dtype, wide: jnp.dtype, unreduced: frozenset[str], options: dict,
) -> jax.Array | None:
    """Sum `reached`'s `d @ matrix` input gradients along a joined contraction axis in one `_gemm` when
    concatenating `(d, matrix)` moves strictly fewer per-device bytes than materializing `(len(reached) - 1)`
    wide prior intermediates and the joined launch preserves the separate product's placement and kernel.
    Supports both unsharded contractions and Explicit contraction-axis sharding (e.g. Explicit TP, row 21621)
    through `contracted.partial_contraction`, preserving requested `unreduced` axes and summing the rest once
    in `wide` before rounding to `stored`."""
    from dew.mesh import explicit_placement
    from dew.nn import programs
    from dew.nn.contracted import partial_contraction
    from dew.nn.precision_values import effective_precision

    if options['gather'] is not None:
        return None
    # Joining `[d_gate, d_up] @ [W_gate^T; W_up^T]` merges separate contractions' sums into one
    # accumulation; decline when the declared dot algorithm accumulates narrower than `wide` (e.g.
    # `F16_F16_F16`) or permits imprecise accumulation so regrouping cannot erase small terms.
    algo = programs.dot_arithmetic(effective_precision(options['precision']), compute, compute)
    if algo is not None and (algo.accumulation_bits < jnp.finfo(wide).bits or algo.imprecise):
        return None
    d0, m0 = reached[0]
    mat_k_axis = -1 if options['transpose_rhs'] else -2
    mat_n_axis = -2 if options['transpose_rhs'] else -1
    if (d0.ndim != 2 or m0.ndim < 2 or d0.dtype != compute
            or any(d.ndim != 2 or d.shape[0] != d0.shape[0] or d.dtype != compute for d, _ in reached)
            or any(m.ndim != m0.ndim or m.shape[:-2] != m0.shape[:-2]
                   or m.shape[mat_n_axis] != m0.shape[mat_n_axis] for _, m in reached)):
        return None
    d_placed = explicit_placement(jax.typeof(d0))
    m_placed = explicit_placement(jax.typeof(m0))
    if (any(explicit_placement(jax.typeof(d)) != d_placed for d, _ in reached)
            or any(explicit_placement(jax.typeof(m)) != m_placed for _, m in reached)):
        return None
    first = options['first']
    k_axes = _joined_contraction_axes(d_placed, m_placed, m0.ndim, mat_k_axis, first, group_sizes)
    if k_axes is None:
        return None
    rows, out_cols = d0.shape[0], m0.shape[mat_n_axis]
    total_k = sum(d.shape[1] for d, _ in reached)
    groups = 1 if options['dense'] or group_sizes is None else group_sizes.shape[0]
    if rows <= 0 or out_cols <= 0 or total_k <= 0:
        return None
    joined_m_shape = list(m0.shape)
    joined_m_shape[mat_k_axis] = total_k
    if first is not None:
        joined_m_shape[0] = groups
    joined_options = {**options, 'first': None}
    (d0_probe, m0_probe, d_sds, m_sds, sz_probe, out_sharding, local_out_dtype,
     local_rows, local_out_cols, local_groups, local_total_k, probe_ctx) = _joined_local_plan(
        d0, m0, d_placed, m_placed, k_axes, group_sizes, joined_m_shape, total_k, groups,
        mat_k_axis, mat_n_axis, compute, stored, wide, unreduced, options)
    k_set = frozenset(k_axes)
    prior_bytes = (len(reached) - 1) * 2 * local_rows * local_out_cols * wide.itemsize
    concat_bytes = 2 * (local_rows + local_groups * local_out_cols) * local_total_k * compute.itemsize
    can_k_part = (len(reached) == 2 and sz_probe is not None and options['transpose_rhs']
                  and not options['dense'] and not options['interpret_on_cpu']
                  and not (unreduced - k_set) and grouped_matmul.k_parts_eligible()
                  and reached[1][0].shape == d0.shape and reached[1][1].shape == m0.shape)
    kp_launch, can_concat = _joined_route_choice(
        d0_probe, m0_probe, d_sds, m_sds, sz_probe, first, operand_dtype, wide, local_out_dtype,
        prior_bytes, concat_bytes, can_k_part, options, joined_options, probe_ctx)
    if kp_launch is None and not can_concat:
        return None

    def run_local(ds, ms, sz_local, first_local, out_dt, unred):
        if kp_launch is not None:
            return jnp.asarray(kp_launch(ds[0], ms[0], ds[1], ms[1], sz_local, first_local))
        jd = jnp.concatenate(ds, axis=1)
        sl = ([jax.lax.dynamic_slice_in_dim(m, first_local, groups, axis=0) for m in ms]
              if first_local is not None else list(ms))
        jm = jnp.concatenate(sl, axis=mat_k_axis)
        return jnp.asarray(_gemm(
            jd, jm, sz_local, None, (), (), None, (), (), (out_dt,), several=False,
            summed_as=(operand_dtype,), unreduced=unred, **joined_options))

    ds_all, ms_all = tuple(d for d, _ in reached), tuple(m for _, m in reached)
    if k_axes:
        assert out_sharding is not None
        return partial_contraction(
            lambda ds, ms, sz_local, first_local: run_local(
                ds, ms, sz_local, first_local, local_out_dtype, unreduced - k_set),
            (ds_all, ms_all, group_sizes, first),
            summed=k_axes, out=out_sharding, requested=unreduced, always=True, reduced_dtype=stored)
    return run_local(ds_all, ms_all, group_sizes, first, stored, unreduced)
