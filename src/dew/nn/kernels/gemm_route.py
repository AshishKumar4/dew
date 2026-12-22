"""Which launch and route a dense or grouped product's call takes (`gemm`'s): whether its pieces run as one
launch (`_one_launch`, `_keeps_launch`, `_prologue_launch`), the route Mosaic GPU's grouped launch takes
it by (`_launch_route`, `_mosaic_route`, a pin's refusal its binding's), and whether its bf16 parts are
launched (`part_counts`, `_parts_launched`). A launch-side module: it reads the grouped launches
(`grouped_matmul`), which `gemm`'s callers import where a call decides, so a model's import of the product's
front door loads no launch machinery (row 5556)."""

from __future__ import annotations

import dataclasses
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
from dew.nn.kernels import combined, generation, grouped_matmul, selection, tuning, xla_products
from dew.nn.kernels.gemm import (
    _UNBUILT,
    _added,
    _bf16_parts,
    _entrywise,
    _gemm,
    _gemm_call,
    _gemm_t,
    _matrix_refused,
    _meaning_of,
    _pulled_by,
    _summed_dtype,
)
from dew.nn.kernels.templates.gemm import Gather, launched_whole, routed_rows, sides as hook_sides
from dew.nn.kernels.templates.gemm.hooks import (
    NO_HOOKS,
    ColumnLocal,
    Hooks,
    PulledCombined,
    PulledPrologue,
    StatedEpilogue,
    column_local,
    formation_pairs,
    given_hook,
    launch_parts,
    stated_forms,
)
from dew.nn.kernels.templates.gemm.locality import RowProgram
from dew.nn.kernels.templates.product import bf16_part_count, declared
from dew.nn.norms import RmsRead
from dew.nn.precision import exact_products, stated_algorithm
from dew.nn.precision_values import asks_default_precision, dtype_lossless_in, half


class Consumer(enum.Enum):
    PRIOR_ADD = enum.auto()


class RoutePull(NamedTuple):
    """The passes that run if the product does not pull back its route weights."""
    reverse: RowProgram[PulledPrologue]
    generic: bool
    weights_dtype: jnp.dtype
    retained: jax.Array | None
    matrix_live: bool
    in_kernel: bool


type ConsumerPlan = Consumer | RmsRead | Callable[[], RoutePull]


def _one_launch(reached: list, group_sizes, dtype, options: dict, *, whole: bool) -> tuple | None:
    """The one launch an input gradient's products (`reached`'s `(cotangent, matrix)` pairs) take whole over
    their joined depths, as `_input_cotangents` calls it: `(cotangent, matrix, form, route)`, `_gemm`'s first
    product, its `form` and the route Mosaic GPU's launch takes it by (`_mosaic_route`, found unreported:
    `_gemm` runs and reports it, the call selected once, row 8735), else None. Its forms, in turn: every
    product of some depth (a product of none adds nothing, and its operand has no extent a TMA descriptor
    takes, c3b97e20f F4), in the portable program's transpose order (`chained`: one accumulator and two
    operand streams over joined depths, guarded overflow replay, row 8282), its derivation refusing depths of
    no whole steps (`mosaic_gpu.chained_refusal`); else a paired product's two, each matrix and each
    cotangent of one shape (`joined`, the matrix `paired`: two accumulators and four operand streams, row
    6783), where `chained` refuses (e.g. unaligned depth, banked layers, or a family without runtime source
    selection). Cotangents of one dtype and no gathered rows; elsewhere each product runs as before, the next
    adding it in its epilogue. `whole`, whether a launch sees the operands whole (no automatic mesh axis
    splits them). Its sum stored in `dtype`, as a prologue's VJP reads it too (`_input_cotangents`)."""
    if options['gather'] is not None or len({d.dtype for d, _ in reached}) > 1:
        return None
    forms = []
    nonempty = [(d, matrix) for d, matrix in reached if d.shape[1]]
    if len(nonempty) > 1:
        (d, matrix), *rest = nonempty[::-1]
        forms.append((d, matrix, {'chained': tuple(rest)}))
    if len(reached) == 2 and len({d.shape for d, _ in reached}) == len({w.shape for _, w in reached}) == 1:
        (d, matrix), (d_paired, paired) = reached
        forms.append((d, matrix, {'paired': paired, 'joined': d_paired}))
    for d, matrix, form in forms:
        route = _launch_route(d, matrix, form, group_sizes, dtype, options, whole)
        if route:
            return d, matrix, form, route
    return None


DENSE_SIZES = jax.ShapeDtypeStruct((1,), jnp.int32)
"""A dense call's one group's size as a route's question binds it (`_launch_route`, `_keeps_launch`,
`side_by_side`, `fused_gemm.launch_seconds`): abstract, as its operands are, no array made (a
compile-only GPU's client makes none: a composed step's fit search priced a dense launch)."""


def _launch_route(d, matrix, form: dict, group_sizes, dtype, options: dict, whole: bool):
    """The route Mosaic GPU's launch takes `d @ matrix` in `form` (`_one_launch`'s) by, as `_gemm` binds it
    (`_mosaic_route`), else False."""
    interpret = xla_products.interpreted(options['interpret_on_cpu'])
    sizes = DENSE_SIZES if group_sizes is None else group_sizes
    out = jnp.dtype(dtype)
    call, product = _gemm_call(d, matrix, sizes, None, (), (), None, (), (), (out,), several=False,
                               transpose_rhs=options['transpose_rhs'], interpret=interpret,
                               precision=options['precision'], dense=options['dense'],
                               paired=form.get('paired'), first=options['first'], gather=None, scatter=None,
                               summed_as=(dtype,), joined=form.get('joined'), chained=form.get('chained', ()))
    return _mosaic_route(grouped_matmul.grouped_case(*call, product=product, whole=whole,
                                                     derived=options.get('derived', False)))


def _mosaic_route(case: grouped_matmul.GroupedCase,
                  launch: type = grouped_matmul.MosaicGmm) -> generation.Route | Literal[False]:
    """The route `grouped_matmul.GROUPED` selects Mosaic GPU's launch for the call bound as `case`
    (`grouped_matmul.grouped_case` of `_gemm_call`'s: products in one launch, `_one_launch`'s; of
    `grouped_matmul.tgmm_call`'s kernel gradients side by side, `launch` its `MosaicTgmm`) by, decided and
    reported nowhere (`selection.decided`: the dispatch that runs it publishes it), else False: another
    kernel's, a refusal of a named kernel, or a pin the launch's own binding refuses for the call
    (`tuning.KernelOp.pin_refuses`: a chain narrowing a 64-column pin to 16), as `side_by_side` reads its
    candidate's. Each is the products' decision to run apart, as before."""
    try:
        route = grouped_matmul._chosen(case, selected=None)
    except selection.KernelRefused:
        # A named kernel refusing the products in one launch: they run apart, each through its own call,
        # where that refusal is reported if it refuses one.
        return False
    if route.kernel != launch.name:
        return False
    implementation, bound = case.call.bound[route.kernel]
    return False if implementation.pin_refuses(bound) else route


def beside_pays(candidate: Beside) -> bool:
    """Whether `candidate`'s matrices side by side (`side_by_side`'s launch, each matrix padded to its own
    whole column tiles, `MosaicGmm._priced`) price no slower than one product of them concatenated (their
    widths together, padded once) and its output split into each one's, read and written apart: the choice of
    a caller whose alternative is that concatenation (`joined.concatenated_dense`), each launch's walk at the
    tile it derives and the copies at its boundaries. Keep the separate matrices where either walk
    has no quote."""
    rows, matrices, out_dtype, precision, whole, case = candidate
    target = generation.gpu_target()
    beside = _projection_seconds(case, target, concatenated=False)
    width = sum(matrix.shape[-1] for matrix in matrices)
    joined = jax.ShapeDtypeStruct((1, matrices[0].shape[0], width), matrices[0].dtype)
    call, product = _gemm_call(rows, joined, DENSE_SIZES, None, (), (), None, (), (), (jnp.dtype(out_dtype),),
                               several=False, transpose_rhs=False, interpret=False, precision=precision,
                               dense=True, paired=None, first=None, gather=None, scatter=None, summed_as=())
    single = grouped_matmul.grouped_case(*call, product=product, whole=whole)
    concatenated = _projection_seconds(single, target, concatenated=True)
    return beside is None or concatenated is None or beside <= concatenated


def _projection_seconds(case, target, *, concatenated: bool) -> float | None:
    """Time the launch and each matrix packed before it and output sliced after it.
    Concatenating the weights and splitting the result can include their padding. Separate
    matrices need those copies only on the widths their tile pads."""
    implementation, bound = case.call.bound[grouped_matmul.MosaicGmm.name]
    if not target.memory_rate or (tile := implementation.eligible_tile(bound, target)) is None:
        return None
    seconds = implementation._walk_seconds(bound, tile, target)
    family = implementation.launch_family(bound, tile, target)
    original, padded = implementation._aligned_extents(bound, family, target, config=tile)
    args = bound.arguments
    matrix, rows = args['kernel'], args['tokens']
    per_column = (matrix.shape[1] * matrix.dtype.itemsize
                  + rows.shape[0] * jnp.dtype(args['out_dtype']).itemsize)
    for axis, width in original.items():
        if axis != 'depth' and (concatenated or width != padded[axis]):
            seconds += (width + padded[axis]) * per_column / target.memory_rate + 2 * (
                target.launch_seconds or 0.0)
    return seconds


def _keeps_launch(lhs, rhs, group_sizes, hook, sides: tuple, outs: tuple, summed_as: tuple,
                  options: dict, *, side_axes: tuple | None = None, consumer: ConsumerPlan | None = None
                  ) -> bool:
    """Whether `lhs @ rhs` with `hook` its epilogue over `sides` (`_added`'s prior product, a prologue's
    pulled-back tiles) runs on the launch its plain product runs on (`grouped_matmul.GROUPED`'s choice, read
    without reporting it: `selection.selected`) without shrinking a Mosaic launch's derived residency, output
    tile area, or ring depth (`_keeps_tile`), each the call `_gemm` makes of it (`_gemm_call`), its outputs
    `outs` (the plain product's the first alone); options as `_gemm`'s (`_input_cotangents`'). A hooked call a
    chosen kernel refuses keeps nothing (its plain products run apart, its hook in XLA). Each is asked as
    `_gemm` runs it (`parts_route`): an fp32 product above the default precision one launch forming its bf16
    parts, or its parts' launches, the hook the last part's (`TermPlan`; a wide cotangent's chained
    input gradient, `_input_cotangents`)."""
    # The separate paths materialize an accumulator before adding the previous
    # product or differentiating the route weights. Only the final store rounds.
    plain = ((sides[0].dtype,) if consumer is Consumer.PRIOR_ADD else
             (jnp.dtype(jnp.float32),) if callable(consumer) else outs[:1])
    found = _launched(lhs, rhs, group_sizes, hook, sides, (plain, outs), summed_as, options,
                      side_axes=side_axes)
    if found is None or found[0][0] != found[0][1]:
        return False
    return found[0][0] != grouped_matmul.MOSAIC.name or _keeps_tile(*found[1], consumer=consumer)


def cells_mapped(gradient: Callable, lhs, rhs, group_sizes, prologue: tuple, gather,
                 epilogue: Callable | None, epilogue_sides: tuple, *, out_dtype) -> jax.Array | None:
    """`gradient` (a kernel gradient's `gemm._gemm_t`, its other arguments bound) of `lhs`'s rows transposed
    times `rhs`'s through `epilogue`, mapped over each device's cells of the gradient (`sharding.manual_map`)
    where a mesh splits its rows (`lhs`'s columns: a feature split of the rows, an FSDP axis's), its columns
    (`rhs`'s: a column-parallel projection's cotangent, a tensor axis's), or both, each by one set of mesh
    axes (`_kept_splits`), on the context's mesh or, outside any, the one the operand splitting them is placed
    on (`sharding.typed_mesh`): every epilogue side spanning them split alike (the momentum its update reads,
    on both, a depth row's scale on the rows), and the rows' every other dimension, their prologue's sides,
    their tables (`gather`'s), the group sizes and every other side whole. Each device's cells are its own
    launch over the rows whole, its gradient's cells split as theirs are (each cell its own: no sum across
    them, row 17944), its epilogue bound first on the call's whole logical domain as Mosaic GPU's launch binds
    it (`_bound_whole`), so a hook reading its domain (an update scaled by the gradient's width, or by its
    depth: a prologue's ranges' one) reads the call's, not a device's; `prologue`, the call's prologue, its
    sides and their axes. The split read from the operands' types, the Explicit axes': a mesh's Auto axes the
    map holds manual too, every operand replicated over them (a data axis beside an Explicit tensor one, row
    17871). A mesh axis splitting both, the rows' alone (`ragged_placement`'s rule: an axis places the first
    dimension it splits), the columns gathered along it. The rows' columns split under a prologue only
    where it computes each device's share of them from that share alone (`_prologue_follows`: a cast, a
    scale a column, declared column-local), its sides along them split alike. None where no such
    split holds (the call whole, its contracted rows or tables split, another split; a prologue reading the
    rows' columns whole) or no cell computes the bound epilogue, or a device's columns hold no whole cells
    of it (`locality.cell_columns`: a hook needing its whole output, or one reading 32-column blocks split at
    48 columns, keeps its whole-output path, row 17897): the call placed as its operands lie
    (`launched_whole`)."""
    from dew.nn.sharding import typed_mesh

    prologue, prologue_arrays, prologue_axes = prologue
    tables, structure = jax.tree.flatten(gather)
    operands = (lhs, rhs, group_sizes, *prologue_arrays, *tables, *epilogue_sides[0])
    found = _kept_splits(operands, prologue_axes, 3 + len(prologue_arrays) + len(tables), epilogue_sides[1])
    if found is None:
        return None
    kept, splits, splitting = found
    with typed_mesh(splitting):
        return _cells_mapped(gradient, operands, (prologue, prologue_arrays, prologue_axes),
                             (tables, structure), epilogue, epilogue_sides, kept, splits, out_dtype=out_dtype)


def _kept_splits(operands: tuple, prologue_axes: tuple, head: int, epilogue_axes: tuple) -> tuple | None:
    """`cells_mapped`'s split of a kernel gradient's `operands` (its rows, cotangent and group sizes, then its
    prologue's sides on `prologue_axes` and its tables, then its epilogue's sides from `head`, on
    `epilogue_axes`): each operand's dimension following the gradient's rows and its columns (`kept`: a
    prologue side's along the rows' columns, its 'depth'), the one set of mesh axes splitting each (None where
    none does), and an operand splitting one. The product's operands place their dimension; a hook's side
    another way resharded to it (a gain split on `(fsdp, tensor)` beside features on `fsdp`), its split
    placing a dimension the product's operands leave whole (or shadow) on the axes no earlier claim holds,
    the rows' before the columns'. None where another dimension is split, a side's kept one by two sets of
    the axes left it, or none."""
    from dew.mesh import mesh_axes, placed_once
    from dew.nn.sharding import explicit_spec

    # The rows' columns are the gradient's rows; the cotangent's its columns.
    prologued = {3 + place: axes.index('depth') for place, axes in enumerate(prologue_axes)
                 if 'depth' in axes}
    kept = {name: {own: 1, **(prologued if name == 'rows' else {}),
                   **{head + place: axes.index(name) for place, axes in enumerate(epilogue_axes)
                      if name in axes}}
            for name, own in (('rows', 0), ('columns', 1))}
    # Each dimension's splits: the product's operands' (its rows and cotangent, first), and its sides'.
    product: dict[str, dict] = {'rows': {}, 'columns': {}}
    sided: dict[str, dict] = {'rows': {}, 'columns': {}}
    for place, operand in enumerate(operands):
        spec = None if operand is None else explicit_spec(operand)
        entries = () if spec is None else spec.spec.partitions
        dims = {at[place]: name for name, at in kept.items() if place in at}
        if any(entry is not None for at, entry in enumerate(entries) if at not in dims):
            return None
        for at, name in dims.items():
            if at < len(entries) and entries[at] is not None:
                (product if place < 2 else sided)[name].setdefault(entries[at], operand)
    names = ('rows', 'columns')
    if any(len(product[name]) > 1 for name in names):
        return None
    # The product's operands place their dimensions first, the rows' before the columns' (`placed_once`);
    # then, in the same order, its sides' splits place a dimension the product's leave whole (or shadowed,
    # its own split's axes an earlier dimension's), each on the axes no earlier claim holds, the sides
    # resharded: sides' splits alike on those axes one split, two that differ none.
    splits = dict(zip(names, placed_once(tuple(next(iter(product[name]), None) for name in names)),
                      strict=True))
    reserved = {axis for entry in splits.values() for axis in mesh_axes(entry)}
    for name in names:
        if splits[name] is None:
            free = {placed_once((entry,), reserved)[0] for entry in sided[name]} - {None}
            if len(free) > 1:
                return None
            splits[name] = next(iter(free), None)
            reserved |= set(mesh_axes(splits[name]))
    splitting = next((operand for name in names for entry, operand in (*product[name].items(),
                                                                         *sided[name].items())
                      if set(mesh_axes(entry)) & set(mesh_axes(splits[name]))), None)
    return None if splitting is None else (kept, splits, splitting)


def _cells_mapped(gradient: Callable, operands: tuple, prologue: tuple, gather: tuple, epilogue,
                  epilogue_sides, kept: dict, splits: dict, *, out_dtype) -> jax.Array | None:
    """`cells_mapped`'s map over its `splits`' devices' cells on the mesh in context, each operand split along
    its `kept` dimensions: None where their axes are not the mesh's or held manual already, or no cell
    computes the bound epilogue, or a device's columns hold no whole cells of it."""
    from dew.mesh import mesh_axes
    from dew.nn.kernels.templates.gemm.locality import cell_columns
    from dew.nn.sharding import manual_map

    lhs, rhs, group_sizes = operands[:3]
    prologue, prologue_arrays, prologue_axes = prologue
    tables, structure = gather
    epilogue_axes = epilogue_sides[1]
    mesh = jax.sharding.get_abstract_mesh()
    held = [axis for split in splits.values() for axis in mesh_axes(split)]
    if not all(axis in mesh.axis_names and axis not in mesh.manual_axes for axis in held):
        return None
    prologued = splits['rows'] is not None and prologue is not None
    bound, formed = None, prologue
    summed = out_dtype
    if epilogue is not None or prologued:
        # Both hooks as the whole call's launch binds them, each run as bound on each device's cells: its
        # whole program's restriction to a fragment of the whole call's domain, never retraced at a device's
        # share of it (a prologue scaling by its rows' width, which a share's would halve).
        held, summed = _bound_whole(lhs, rhs, group_sizes, (prologue, prologue_arrays, prologue_axes),
                                    jax.tree.unflatten(structure, tables), epilogue, epilogue_sides,
                                    out_dtype=out_dtype)
        shards = {name: math.prod(mesh.shape[axis] for axis in mesh_axes(split))
                  for name, split in splits.items()}
        if prologued and not _prologue_follows(held, lhs.shape[-1], shards['rows']):
            return None
        formed = held.prologue if prologued else prologue
        bound = None if held.handed is not None else held.epilogue
        unit = None if bound is None else cell_columns(bound)
        if epilogue is not None and (unit is None or rhs.shape[-1] % (shards['columns'] * unit)):
            return None
    prologues = len(prologue_arrays)

    def local(lhs, rhs, group_sizes, *rest):
        held = rest[prologues:prologues + len(tables)]
        # A bound prologue's sides as its launch hands them, their dimensions of one squeezed out, which its
        # restriction restores itself (`RowProgram`), never expanded across a tile's rows again.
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
    return manual_map(local, specs, jax.sharding.PartitionSpec(None, splits['rows'], splits['columns']))(
        *operands)


def _prologue_follows(held: Hooks, depth: int, shards: int) -> bool:
    """Whether a kernel gradient's prologue as its whole call's launch binds it (`held`, `locality.bound`'s
    hooks) computes each of `shards` devices' share of its rows' `depth` columns from that share alone: its
    maker declares it so or its whole program's restriction proves it (`locality.prologue_unit`: a cast, a
    scale a column), at a unit dividing each share, its rows in one range (a parted prologue's ranges lie
    across the shares, `Hooks.ranges`)."""
    from dew.nn.kernels.templates.gemm.locality import prologue_unit

    unit = prologue_unit(held.prologue)
    return held.ranges == 1 and unit is not None and depth % (shards * unit) == 0


def transposed_hooks(prologue, lhs, prologue_arrays: tuple, prologue_axes: tuple, epilogue,
                     epilogue_axes: tuple, compute) -> tuple:
    """A kernel gradient's (`gemm._gemm_t`'s) launch's hooks of its `prologue` on `lhs`'s rows and its
    `epilogue`: the prologue's launchable parts (`hooks.launch_parts`: its rows in column ranges, `ranges`)
    and its sides laid as a launch takes them, the rows widened to the product's dtype after the prologue,
    which reads and rounds them in their own (as the portable program's: `prologue(lhs).astype(lhs.dtype)`,
    then the product). `(hooks, prologue sides, (function, axes, broadcast, ranges))`."""
    from dew.nn.kernels.gemm import _in_dtype
    from dew.nn.kernels.templates.gemm.hooks import launch_parts

    fn, ops, along, parts = launch_parts(prologue, lhs, prologue_arrays, prologue_axes)
    sides, axes, broadcast = hook_sides.launchable(ops, along)
    rewrite = (fn if fn is None or compute == jnp.dtype(lhs.dtype)
               else functools.partial(_in_dtype, fn, jnp.dtype(lhs.dtype)))
    hooks = Hooks(rewrite, axes, epilogue, epilogue_axes, prologue_broadcast=broadcast, ranges=parts)
    return hooks, sides, (fn, axes, broadcast, parts)


def _bound_whole(lhs, rhs, group_sizes, prologue: tuple, gather, epilogue: Callable | None,
                 epilogue_sides: tuple, *, out_dtype) -> tuple[Hooks, jnp.dtype]:
    """A kernel gradient's hooks and summation dtype before restricting them to a device's cells (its
    `grouped_matmul.tgmm_call`'s bound hooks, `grouped_launch._hooks_stated`: `transposed_hooks`, its
    prologue's ranges the gradient's depth), every operand abstract (its shape and dtype alone: nothing
    formed to bind them): each its whole program's restriction to a fragment unless declared local
    (`locality.bound`), the epilogue handed off whole (`Hooks.handed`) where no fragment computes it."""
    def abstract(value, dtype=None):
        return None if value is None else jax.ShapeDtypeStruct(value.shape, dtype or value.dtype)

    prologue, prologue_arrays, prologue_axes = prologue
    epilogue_arrays, epilogue_axes = epilogue_sides
    dense, compute = group_sizes is None, product_dtype(lhs.dtype, rhs.dtype)
    sizes = DENSE_SIZES if dense else jax.ShapeDtypeStruct(group_sizes.shape, jnp.int32)
    hooks, sides, _ = transposed_hooks(prologue, abstract(lhs), tuple(map(abstract, prologue_arrays)),
                                       prologue_axes, epilogue, epilogue_axes, compute)
    summed = _summed_dtype(epilogue, out_dtype, lhs, rhs, epilogue_arrays, epilogue_axes, hooks.ranges)
    tables = None if gather is None else jax.tree.map(abstract, tuple(gather))
    binding = grouped_matmul.MosaicTgmm().bind_hooks(
        abstract(lhs, compute), abstract(rhs, compute), sizes, sides, tables,
        out_dtype=jnp.dtype(out_dtype).name, hooks=hooks, interpret=False, dense=dense,
        epilogue_operands=tuple(map(abstract, epilogue_arrays)))
    return binding.arguments['hooks'], summed


def consumed(consumers: tuple, d, matrix, group_sizes, stored, summed, options: dict) -> tuple:
    """`d @ matrix` (an input gradient: stored in `stored`, summed as `summed`, as its plain product is)
    with a rows' cotangent's consumers its epilogue (`consumers`, `gemm._pulled`'s: the hook, its sides, their
    axes and its outputs' dtypes): their results, where the plain product runs on one template's launch and
    the hooked one keeps it (`_keeps_tile`), both asked as `_gemm` emits them (`_launched`, its parts' route
    `parts_route`'s: an fp32 product above the default precision one launch forming its bf16 parts), at the
    rows a launch reads: on each device where a mesh splits them (`projections.rows_split`), each device's
    call its own (`sharding.on_shards`) over its share of each group (`projections.local_sizes`: a group
    crossing a device's edge its rows on each side, an empty group none), its matrix, the sizes and each
    side spanning no rows whole there; else refused (`KernelRefused`), the program kept as written (a
    product XLA runs gains nothing of a hook)."""
    from dew.mesh import mesh_axes
    from dew.nn.kernels.projections import local_sizes, rows_split
    from dew.nn.sharding import on_shards

    hook, sides, axes, dtypes = consumers
    if launched_whole(d, matrix, *sides):
        return _consumed(consumers, d, matrix, group_sizes, stored, summed, options)
    split = rows_split(d)
    if split is None:
        raise _unconsumed("where a mesh splits its rows alone")
    # A dense product's one group a device's rows, known as it traces; a grouped one's its share of each.
    table = () if options['dense'] else (group_sizes,)

    def local(d, matrix, *rest):
        sizes = (np.full((1,), d.shape[0], np.int32) if options['dense']
                 else local_sizes(rest[0], d.shape[0], mesh_axes(split[0])))
        return _consumed((hook, rest[len(table):], axes, dtypes), d, matrix, sizes, stored, summed, options)

    rowless = tuple(place for place, side_axes in enumerate(axes, start=2 + len(table))
                    if 'rows' not in side_axes)
    whole = (1, *range(2, 2 + len(table)), *rowless)
    return on_shards(local, split, (d, matrix, *table, *sides), whole=whole)


def _consumed(consumers: tuple, d, matrix, group_sizes, stored, summed, options: dict) -> tuple:
    """`consumed`'s launch at the rows it reads whole: the plain and the hooked input gradient asked of the
    selector as `_gemm` emits them (`_launched`), the hooked one emitted where both are a template's launch,
    its tile kept (`_keeps_tile`), else refused."""
    hook, sides, axes, dtypes = consumers
    found = _launched(d, matrix, group_sizes, hook, sides, ((stored,), dtypes), (summed,), options,
                      side_axes=axes)
    if found is None or found[0] != (grouped_matmul.MOSAIC.name,) * 2 or not _keeps_tile(*found[1]):
        raise _unconsumed("both on a template's launch, its tile kept")
    made = _gemm(d, matrix, group_sizes, None, (), (), hook, sides, axes, dtypes, several=len(dtypes) > 1,
                 summed_as=(summed,), **options)
    return tuple(made) if len(dtypes) > 1 else (made,)


def _unconsumed(where: str) -> selection.KernelRefused:
    """A rows' cotangent's consumers refused as an input gradient's epilogue but `where` they fuse
    (`consumed`): the program kept as written."""
    return selection.KernelRefused(generation.Choice.GROUPED_MATMUL.value, "mosaic", selection.Refusal(
        "cotangent_side", f"a rows' cotangent's consumers fuse in a plain call's input gradient {where}"),
        iter(()))


def _launched(lhs, rhs, group_sizes, hook, sides: tuple, outs: tuple[tuple, tuple], summed_as: tuple,
              options: dict, *, side_axes: tuple | None = None,
              plain: tuple = (None, (), ())) -> tuple | None:
    """The kernels `grouped_matmul.GROUPED` chooses for `lhs @ rhs` plain and with `hook` its epilogue over
    `sides` (`outs`, each one's outputs), read without reporting them (`selection.selected`), and their
    cases (`_keeps_launch`'s, `consumed`'s); None where a chosen kernel refuses the hooked one."""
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
    """Bind the stated epilogue as `_gemm` runs it, including a product formed in bf16 parts, in the role its
    options carry (`derived`, a reverse pass's)."""
    group_sizes = DENSE_SIZES if group_sizes is None else group_sizes
    called = {'transpose_rhs': options['transpose_rhs'], 'precision': options['precision'],
              'interpret': xla_products.interpreted(options['interpret_on_cpu']),
              'dense': options['dense'], 'paired': None, 'first': options['first'],
              'gather': options['gather'], 'scatter': None, 'summed_as': summed_as}
    dtypes = hooks[-1]
    before = options.get("before", (None, (), ()))
    whole = launched_whole(lhs, rhs, group_sizes, before[1], hooks[1], options['first'], options['gather'])
    counts = product_parts(lhs, rhs, options["precision"])
    own = functools.partial(_gemm_call, lhs, rhs, group_sizes, *before, *hooks, several=len(dtypes) > 1,
                            formation=counts, **called)
    parts = None if before[0] is not None or len(dtypes) > 1 else functools.partial(
        in_bf16, lhs, rhs, group_sizes, *before, *hooks, several=False, stages=stages, **called)
    derived = options.get('derived', False)
    formed, plan = parts_route(own, counts, whole, parts, stages=stages, epilogue=hooks[0], derived=derived)
    if plan is None or parts is None:
        call, product = own(formed=formed)
    else:
        call, product, _ = tuple(parts(plan=plan))[-1]
    return grouped_matmul.grouped_case(*call, product=product, whole=whole, stages=stages, derived=derived)


def _weight_block(d, matrix, group_sizes, width: int, stored, summed, options: dict) -> int | None:
    """The columns a combined input gradient's epilogue sums its routes' weights' partial sums over
    (`combined_pulled`, a block a row stored: `PulledCombined`): the block its plain product's Mosaic launch
    stages and reads out whole numbers of at its tile (`pricing.summed_block`: every chunk its staging and its
    hook's read-out take, as the hooked launch's planner refuses any other, `stores._packed_refusal`),
    dividing the rows' `width`; None where the plain product (stored in `stored`, summed as `summed`) runs on
    no Mosaic launch's tile, or no such block divides the width."""
    from dew.nn.kernels.templates.gemm import pricing, tiling

    with _cache.trial():
        case = _case(d, matrix, group_sizes, (None, (), (), (stored,)), (summed,), options)
        kernel = grouped_matmul._chosen(case, selected=None).kernel
    if kernel != grouped_matmul.MOSAIC.name:
        return None
    template, ba = case.call.bound[kernel]
    with generation.as_target(case.call.target):
        try:
            tile = template.taken(ba)
        except tuning.Unpinnable:
            # A pin the call refuses: no tile its hooked launch keeps (`_keeps_tile`), so no block.
            tile = None
    if not isinstance(tile, tiling.Tiles):
        return None
    family = pricing.family_of(tile, ba.arguments['tokens'].dtype, case.call.target)
    block = pricing.summed_block(tile, family, stored)
    return block if width % block == 0 else None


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


def combined_pulled(prologue, lhs, arrays: tuple, axes_of: tuple, d, matrices: tuple, group_sizes, compute,
                    options: dict, combine: combined.Combined, *, matrix_live: bool, retained
                    ) -> tuple | None:
    """A combined product's (`combined.Combined`) reverse through its input gradient's epilogue
    (`PulledCombined`): `d` (each slot's token's cotangent, read through `options`' table) times the one
    matrix, each slot's row times its weight pulled back through the entrywise prologue (`gemm._entrywise`) to
    `lhs` and its side operands, its operand weighed (the kernel gradient's rows), and each route's weight's
    cotangent summed from its slot's block sums: `(d_lhs, d_sides, weighed rows, d_weights)`, as
    `combined.pulled` and `gemm._prologue_cotangents` give them, its weights' sums in another order; no
    `[slots, depth]` wide product stored; `options`, the forward's call options (`gemm._pulled`'s, its
    rows read at the slots' table). None where the call is no plain product's in `compute` (a pair or
    matrices beside, rows or a cotangent of another dtype), its plain launch sums no block dividing the rows'
    width (`_weight_block`), or the hook would not run (`_pulled_launch`)."""
    dtype = jnp.dtype(compute)
    if (len(matrices) != 1 or {jnp.dtype(lhs.dtype), jnp.dtype(d.dtype)} != {dtype}
            or not _entrywise(lhs, prologue, arrays, axes_of, {**options, 'gather': None})):
        return None
    outs = (jnp.dtype(lhs.dtype), *(jnp.dtype(array.dtype) for array in arrays),
            *((dtype,) if matrix_live else ()), jnp.dtype(jnp.float32))
    meaning = _meaning_of(prologue)

    def separate() -> RoutePull:
        from dew.nn.kernels.templates.gemm import pulled

        # As in _made_kernel_gradient, a single column tile can form the
        # weighted rows in the kernel. A longer walk reads them formed once.
        in_kernel = False
        if matrix_live:
            inputs = ((lhs, prologue, arrays, axes_of) if retained is None else (retained, None, (), ()))
            source, weighing, sides, axes = combined.scaled_operand(inputs, combine)
            with _cache.trial():
                # The kernel gradient's own decision (`gemm._made_kernel_gradient`): rows formed in a
                # template's launch alone; XLA's program forms them first.
                in_kernel = _prologue_launch(
                    source, d, group_sizes, weighing, sides, axes, matrices[0].dtype,
                    {**options, 'gather': (None, options['gather'])}) not in (None, 'xla')
        # The operand cotangent has the input's shape and compute dtype.
        case, _ = pulled.plan(meaning, dtype, (lhs, lhs, *arrays), group_sizes)
        reverse = selection.selected(pulled.PULLED, case)
        return RoutePull(case.program, reverse.generic, combine.weights.dtype, retained,
                         matrix_live, in_kernel)

    # The input gradient's product: `d` times the matrix the forward multiplied, its orientation turned.
    options = {**options, 'transpose_rhs': not options['transpose_rhs']}
    block = _weight_block(d, matrices[0], group_sizes, lhs.shape[1], outs[0], dtype, options)
    found = None if block is None else _pulled_launch(
        prologue, PulledCombined(meaning, dtype, prior=False, grouped=not options['dense'],
                                 emit_operand=matrix_live, gradients=1 + len(arrays), block=block),
        (lhs, *arrays, combine.scales), (('rows', 'columns'),) * (1 + len(arrays)) + (('rows',),), d,
        matrices[0], group_sizes, outs, options, separate=separate)
    if found is None:
        return None
    d_lhs, *found = found
    sums = found.pop()
    weighed = found.pop() if matrix_live else None
    return d_lhs, tuple(found), weighed, combined.routed_weights(jnp.sum(sums, axis=0), combine)


def _pulled_launch(prologue, pulled, sides: tuple, axes: tuple, d, matrix, group_sizes, outs: tuple,
                   options: dict, *, separate: Callable[[], RoutePull] | None = None) -> list | None:
    """`d @ matrix` with `pulled` its epilogue over `sides` (each laid on `axes`) and, a grouped call's, its
    row mask (`routed_rows`), its outputs `outs`: `_gemm`'s, where it runs on the launch its plain product
    runs on (`_keeps_launch`), else None; None too where a block names the prologue's pullback
    (`generation.Choice.PROLOGUE_PULLBACK`: a standalone launch or XLA's), which then runs apart as named, a
    product's pullback and a combined one's alike. `pulled` declared as the prologue is: column-local, each
    row its own where the prologue's is (a grouped call's, `gemm._entrywise`), so a launch binds it on its
    tiles whole (`locality.bound`), never handed off."""
    if generation.kernel_named(generation.Choice.PROLOGUE_PULLBACK) is not None:
        return None
    rows_local = isinstance(prologue, ColumnLocal) and prologue.rows_local
    hook = ColumnLocal(pulled, rows_local=rows_local) if column_local(prologue) else pulled
    if not options['dense']:
        active = routed_rows(group_sizes, sides[0].shape[0]).astype(jnp.int32)
        sides, axes = (*sides, active), (*axes, ('rows',))
    if not _keeps_launch(d, matrix, group_sizes, hook, sides, outs, (pulled.dtype,), options,
                         side_axes=axes, consumer=separate):
        return None
    return list(_gemm(d, matrix, group_sizes, None, (), (), hook, sides, axes, outs, several=True,
                      summed_as=(pulled.dtype,), **options))


def stores_consumer(rows, matrix, epilogue, after, outputs, consumer, *, precision, interpret_on_cpu,
                    prologue, applied):
    """Compare a dense projection and the same projection storing a consumer.
    An already formed operand is the launch's input. Otherwise both arms
    load the prologue's side tiles. The epilogue sides are common to both."""
    from dew.nn.kernels import fused_gemm

    stage = fused_gemm.stage_route(fused_gemm.EPILOGUE, (after,))
    if stage.kernel != 'fused':
        return False
    before = (prologue.fn, *hook_sides.split(prologue.sides, "prologue", None))
    if applied is not None:
        rows, before = applied, (None, (), ())
    sides, axes = hook_sides.split(epilogue.sides, "epilogue", None)
    options = {"transpose_rhs": False, "precision": precision, "interpret_on_cpu": interpret_on_cpu,
               "dense": True, "first": None, "gather": None, "before": before}
    bank = jax.ShapeDtypeStruct((1, *matrix.shape), matrix.dtype)
    if stage.forced is not None:
        # A named epilogue needs only the hooked launch. The unhooked
        # projection may be a measured XLA cell with no comparable tile.
        with _cache.trial():
            case = _case(rows, bank, None, (after, sides, axes, outputs), (rows.dtype,), options,
                         stages=(stage.choice,))
            route = _mosaic_route(case)
            return bool(route and grouped_matmul.takes_launch(case, selected=route))
    plain = (epilogue.fn, sides, axes)
    found = _launched(rows, bank, None, after, sides, ((rows.dtype,), outputs), (rows.dtype,), options,
                      side_axes=axes, plain=plain)
    return (found is not None and found[0] == (grouped_matmul.MOSAIC.name,) * 2
            and _keeps_tile(*found[1], consumer=consumer))


def _keeps_tile(plain: grouped_matmul.GroupedCase, hooked: grouped_matmul.GroupedCase, *,
                consumer: ConsumerPlan | None = None) -> bool:
    """Whether `hooked`'s Mosaic launch keeps `plain`'s family, decode orientation/splits and scheduled wave
    count, and on multi-wave calls its residency and ring depth: pulling a multi-side epilogue into a
    compute-bound GEMM collapses Hopper's 128x256 s4 tile to 128x64 or 128x128 s3, multiplying waves and
    cutting tensor activity to 41-47% (M-NG-48d, M-NG-56b, M-FS-55). A call of one wave runs every tile at
    once at either residency, so fewer programs a multiprocessor cost it nothing (an A100's paired input
    gradient's `_added` epilogue: 64x64x32 s4 at four programs plain, two hooked, a dozen tiles), nor
    another family its hooked call's own derivation prices below its plain family's with the hook (a B200's
    136-row gated MLP's input gradient through its SwiGLU's pullback: tcgen05's 128 x 64 plain, mma.sync's
    64 x 64 hooked, both one wave), where refusing it ran the pullback as a launch of its own."""
    from dew.nn.kernels.templates.gemm import derivation, pricing, tiling

    mosaic = grouped_matmul.MOSAIC.name
    if mosaic not in plain.call.bound or mosaic not in hooked.call.bound:
        return True
    p_template, p_ba = plain.call.bound[mosaic]
    h_template, h_ba = hooked.call.bound[mosaic]
    if not (isinstance(p_template, grouped_matmul.MosaicGmm)
            and isinstance(h_template, grouped_matmul.MosaicGmm)):
        return True
    with generation.as_target(plain.call.target):
        try:
            p_tile = p_template.taken(p_ba)
            h_tile = h_template.taken(h_ba)
        except tuning.Unpinnable:
            return False
    if not (isinstance(p_tile, tiling.Tiles) and isinstance(h_tile, tiling.Tiles)):
        return False
    if consumer is not None:
        from dew.nn.kernels import fused_gemm

        with generation.as_target(plain.call.target):
            region = fused_gemm.consumer_region(hooked, h_tile, plain, p_tile, consumer)
            if all(each is not None for each in region.launches):
                return fused_gemm.priced(region, plain.call.target)[2]
            if isinstance(consumer, RmsRead):
                return False
    if h_tile.splits < p_tile.splits:
        return False
    p_waves, p_area = _tile_waves(plain, p_ba, p_tile)
    h_waves, h_area = _tile_waves(hooked, h_ba, h_tile)
    if h_waves > p_waves:
        return False
    if p_waves <= 1:
        return True
    if h_tile.family != p_tile.family or h_tile.swapped != p_tile.swapped:
        return False
    # A ring as deep as the plain one's, or as its family keeps busy (`derivation.busy_stages`), feeds its
    # products as the plain one's does.
    family = pricing.family_of(h_tile, h_ba.arguments['tokens'].dtype, hooked.call.target)
    deep = h_tile.stages >= min(p_tile.stages, derivation.busy_stages(family))
    return h_tile.programs >= p_tile.programs and (deep or h_area > p_area)


def _tile_waves(case: grouped_matmul.GroupedCase, ba, tile) -> tuple[int, int]:
    """Scheduled wave count and per-CTA output area for `tile` on `case`'s `pricing.gmm_walk` grid
    (group boundaries, clusters, splits, and swapped axes)."""
    from dew._rime import facts as unit_cost
    from dew.nn.kernels.templates.gemm import pricing

    target = case.call.target
    unswapped = dataclasses.replace(tile, swapped=False)
    family = pricing.family_of(unswapped, ba.arguments['tokens'].dtype, target)
    rows, depth, width = case.extents
    if tile.swapped:
        walk = pricing.gmm_walk(unswapped, family, rows=width, called=None, width=rows, depth=depth,
                                groups=None)
    else:
        groups = None if bool(ba.arguments.get('dense')) else ba.arguments['sizes'].shape[0]
        walk = pricing.gmm_walk(unswapped, family, rows=rows, called=rows, width=width, depth=depth,
                                groups=groups)
    ctas = unswapped.cluster * walk.slots
    mps = target.multiprocessors or 1
    waves = unit_cost.spread(ctas, unit_cost.wave(mps, unswapped.programs))
    cta_area = (pricing.tile_rows(unswapped, family) * pricing.tile_columns(unswapped, family)
                // unswapped.cluster)
    return waves, cta_area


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
    kernels, cases = [], []
    for hooks, after in ((NO_HOOKS, ()),
                         (Hooks(fn, axes, prologue_broadcast=broadcast, ranges=parts), sides)):
        call = grouped_matmul.tgmm_call(lhs, rhs.astype(lhs.dtype), sizes, after, options['gather'],
                                        out_dtype=out_dtype, hooks=hooks, interpret=interpret,
                                        promoted=product.promoted, dense=dense)
        case = grouped_matmul.grouped_case(*call, product=product,
                                           whole=launched_whole(lhs, rhs, sizes, after, options['gather']))
        try:
            kernels.append(selection.selected(grouped_matmul.GROUPED, case).name)
        except selection.KernelRefused:
            if hooks is NO_HOOKS:
                raise
            return None
        cases.append(case)
    held = kernels[0] == kernels[1] and _formed_once(cases[1], kernels[1], rhs.shape[-1])
    return kernels[1] if held else None


def _formed_once(case, kernel: str, width: int) -> bool:
    """Whether a kernel gradient's launch `kernel` of `case` forms its prologue's rows once: the tile it runs
    at (`taken`: a legal pin's, a measured pick's, else its derived one, as `_keeps_tile` resolves it; none
    where a pin is refused) one column tile of the gradient's `width`. Each column tile forms the rows it
    multiplies again, reading the prologue's sides each time, where XLA forms them once and the plain launch
    reads them: an H100's mixture's down projection's kernel gradient, 2048 columns over 256-column tiles,
    its SwiGLU formed in its prologue from the gate's and up's products, ran 1752 us, the plain launch of
    the rows XLA formed 1079. XLA's own program forms them as its fusion does."""
    from dew.nn.kernels.templates.gemm.tiling import Tiles, TilesTemplate

    implementation, bound = case.call.bound.get(kernel, (None, None))
    if not isinstance(implementation, TilesTemplate):
        return True
    with generation.as_target(case.call.target):
        try:
            tile = implementation.taken(bound)
        except tuning.Unpinnable:
            return False
    return isinstance(tile, Tiles) and width <= tile.block_n


def product_dtype(lhs_dtype, rhs_dtype) -> jnp.dtype:
    """The dtype a product of `lhs_dtype` and `rhs_dtype` values computes in: the one whose values hold the
    other's every value (`dtype_lossless_in`: bf16 or an 8-bit float into fp32), else JAX's promotion of the
    two, which promotes no 8-bit float implicitly and is asked of none it holds."""
    lhs_dtype, rhs_dtype = jnp.dtype(lhs_dtype), jnp.dtype(rhs_dtype)
    if dtype_lossless_in(rhs_dtype, lhs_dtype):
        return lhs_dtype
    return rhs_dtype if dtype_lossless_in(lhs_dtype, rhs_dtype) else jnp.promote_types(lhs_dtype, rhs_dtype)


_FP32 = (jnp.dtype(jnp.float32),)


@dataclasses.dataclass(frozen=True)
class TermPlan:
    """Plan for explicit BF16 terms.
    Every term accumulates in FP32. Only the final store uses the requested output dtype."""
    rows: int
    banks: tuple[int, ...]
    tf32: bool = False
    direct: bool = False
    separate: bool = False
    derived: bool = False
    """Whether a reverse pass asks for the product its terms form (`GroupedCase.derived`), each term alike."""

    @staticmethod
    def operands(left, right):
        """The BF16 operands a forward or gradient term reads, typed without allocating them."""
        return tuple(jax.ShapeDtypeStruct(tuple(shape), jnp.bfloat16) for shape in (left, right))

    @functools.cached_property
    def pairs(self):
        return formation_pairs((self.rows, max(self.banks)))

    @functools.cached_property
    def steps(self):
        """A short bank participates only in products that read one of its parts."""
        return tuple((a, b, tuple(i for i, count in enumerate(self.banks) if b < count))
                     for a, b in self.pairs)

    def layout(self, lhs, rhs, transpose_rhs, gather):
        """Result shape and, if repeating BF16 inputs saves traffic, the join axis."""
        depth = 2 if transpose_rhs else 1
        rows = lhs.shape[0] if gather is None else gather.shape[0]
        width = rhs.shape[3 - depth]
        m, n = self.rows, max(self.banks)
        count = len(self.pairs)
        copies = (count - (m if m > 1 else 0)) * lhs.size + (count - (n if n > 1 else 0)) * rhs.size
        join = not self.direct and 2 * copies < 8 * (count - 1) * rows * width
        return (rows, width), depth if join else None

    def store(self, hook, arrays, axes, dtypes, stages):
        """A consumer evaluated on the full result needs the completed sum from the last term."""
        if self.separate:
            producers = tuple(s for s in stages if s == generation.Choice.GEMM_PROLOGUE)
            return None, (), (), _FP32 * len(self.banks), producers
        return hook, arrays, axes, dtypes, stages

    def previews(self, shape, hook, arrays, axes, dtypes, stages, *, join=None,
                 prior_axes=('rows', 'columns')):
        """Distinct launch contracts in the order issued. Intermediate sums share a binding."""
        store = self.store(hook, arrays, axes, dtypes, stages)
        pending = {}
        seen = set()
        steps = self.steps if join is None else self.steps[-1:]
        for position, (_, _, active) in enumerate(steps):
            final = position == len(steps) - 1
            key = final, tuple(i in pending for i in active)
            if key not in seen:
                seen.add(key)
                priors = tuple(pending.get(i) for i in active)
                yield _term(priors, prior_axes, *store, final=final)
            for i in active:
                pending[i] = jax.ShapeDtypeStruct(shape, jnp.float32)

    def forward(self, lhs, rhs, sizes, finish, arrays, axes, outputs, *, several, first, gather, scatter,
                stages, dense, precision, transpose_rhs, interpret_on_cpu, visible_epilogue, paired=None):
        def product(left, right, term):
            matrix, other = right if isinstance(right, tuple) else (right, None)
            return _gemm(left, matrix, sizes, None, (), (), term.hook, term.sides, term.axes, term.outputs,
                         several=several if term.final else other is not None, paired=other,
                         transpose_rhs=transpose_rhs, precision=precision, interpret_on_cpu=interpret_on_cpu,
                         dense=dense, first=first, gather=gather, scatter=scatter if term.final else None,
                         summed_as=_FP32, visible_epilogue=term.final and visible_epilogue,
                         stages=term.stages, derived=self.derived)

        if self.direct and generation.Choice.GEMM_EPILOGUE in grouped_matmul.required(stages):
            # A direct read bypasses the ordinary formation probe. Check
            # its bound consumer before issuing any smaller terms.
            whole = launched_whole(lhs, rhs, sizes, arrays, first, gather, scatter, paired)
            probes = in_bf16(lhs, rhs, sizes, None, (), (), finish, arrays, axes, outputs,
                             plan=self, stages=stages, several=several, precision=precision, first=first,
                             dense=dense, transpose_rhs=transpose_rhs, gather=gather, scatter=scatter,
                             interpret=xla_products.interpreted(interpret_on_cpu))
            _terms_admitted(probes, whole, self.derived)
        _, join = self.layout(lhs, rhs, transpose_rhs, gather)
        sums = self.issue(product, lhs, rhs, finish, arrays, axes, outputs, stages=stages,
                          depth_axis=join, paired=paired)
        if not self.separate:
            return sums
        sides = hook_sides.rows(arrays, axes, sizes, sums.shape[0])
        return finish(sums, *sides).astype(outputs[0])

    def issue(self, product, lhs, rhs, epilogue, epilogue_arrays, epilogue_axes, dtypes, *, stages,
              depth_axis=None, prior_axes=('rows', 'columns'), paired=None):
        """Issue smaller terms first. Keep both accumulators of a paired product until the final store."""
        left = _bf16_parts(lhs, self.rows)
        store = self.store(epilogue, epilogue_arrays, epilogue_axes, dtypes, stages)

        def matrix_parts(matrix, count):
            value = _tf32(matrix) if self.tf32 and matrix.dtype == jnp.float32 else matrix
            return _bf16_parts(value, count)

        matrices = (rhs,) if paired is None else (rhs, paired)
        right = tuple(matrix_parts(matrix, width) for matrix, width in zip(matrices, self.banks, strict=True))
        if depth_axis is not None:
            return product(jnp.concatenate([left[a] for a, _ in self.pairs], axis=1),
                           jnp.concatenate([right[0][b] for _, b in self.pairs], axis=depth_axis),
                           Term(*store))
        totals = [None] * len(matrices)

        def issue_one(a, b, active, *, final):
            prior = tuple(totals[i] for i in active)
            operands = tuple(right[i][b] for i in active)
            binding = _term(prior, prior_axes, *store, final=final)
            return product(left[a], operands[0] if len(active) == 1 else operands, binding)

        *earlier, last = self.steps
        for a, b, active in earlier:
            partial = issue_one(a, b, active, final=False)
            for i, summed in zip(active, (partial,) if len(active) == 1 else partial, strict=True):
                totals[i] = summed
        return issue_one(*last, final=True)


class Term(NamedTuple):
    hook: Callable | None
    sides: tuple
    axes: tuple
    outputs: tuple
    stages: tuple
    accumulators: int = 1
    final: bool = True


def _term(priors, prior_axes, hook, arrays, axes, dtypes, stages, *, final):
    """The consumer and operands of one term, shared by admission and emission."""
    previous = tuple(value for value in priors if value is not None)
    if not final:
        # The first term has no store computation. Later additions belong
        # to the requested epilogue even before the user's final consumer.
        if not previous:
            stages = tuple(stage for stage in stages if stage == generation.Choice.GEMM_PROLOGUE)
        hook, arrays, axes, dtypes = None, (), (), _FP32 * len(priors)
    if not previous:
        return Term(hook, arrays, axes, dtypes, stages, len(priors), final)
    source = given_hook(hook)
    if hook is None and len(priors) == 1:
        finish = ColumnLocal(_added, rows_local=True)
    else:
        held = tuple(value is not None for value in priors)
        finish = StatedEpilogue(functools.partial(_summed_then, hook, held), (), stated_forms(hook))
        if hook is None:
            finish = ColumnLocal(finish, rows_local=True)
        elif isinstance(source, ColumnLocal):
            finish = dataclasses.replace(source, hook=finish)
    return Term(finish, (*previous, *arrays), (prior_axes,) * len(previous) + axes, dtypes, stages,
                len(priors), final)


def _summed_then(epilogue, held, *values):
    """Add the corresponding prior to each accumulator before applying the consumer once."""
    rest = iter(values[len(held):])
    sums = tuple(x + next(rest) if use else x for x, use in zip(values[:len(held)], held, strict=True))
    return sums if epilogue is None else epilogue(*sums, *rest)


def _tf32(value):
    """Round to nearest with ties away from zero as in cvt.rna.tf32.f32. TF32 has FP16's
    significand and FP32's exponent. Two BF16 terms hold the rounded value exactly."""
    unit = 1 << (jnp.finfo(jnp.float32).nmant - jnp.finfo(jnp.float16).nmant)
    words = jax.lax.bitcast_convert_type(value, jnp.uint32)
    rounded = (words + jnp.uint32(unit // 2)) & ~jnp.uint32(unit - 1)
    return jnp.where(jnp.isfinite(value), jax.lax.bitcast_convert_type(rounded, jnp.float32), value)


def widened_read(lhs, rhs, compute, precision, *, paired=None) -> tuple[jnp.dtype, TermPlan | None]:
    """Use matched native operands directly, otherwise form terms for each significand."""
    if compute == jnp.float32 and stated_algorithm(precision) is None:
        matrices = (rhs,) if paired is None else (rhs, paired)
        if half(lhs.dtype) and all(lhs.dtype == matrix.dtype for matrix in matrices):
            return lhs.dtype, None
        if half(lhs.dtype):
            tf32 = asks_default_precision(precision, configured=True)
            widths = tuple(bf16_part_count(jnp.float16 if tf32 and m.dtype == jnp.float32 else m.dtype)
                           for m in matrices)
            return lhs.dtype, TermPlan(bf16_part_count(lhs.dtype), widths, tf32=tf32, direct=True)
    reason = selection.Refusal('widened_load', f"no {compute} product reads {lhs.dtype} rows at {precision}")
    raise selection.KernelRefused(generation.Choice.GEMM_PROLOGUE, 'fused', reason, iter(()))


def parts_route(own: Callable, counts: tuple[int, int] | None, whole: bool,
                parts: Callable | None, *, stages=(), epilogue=None,
                derived: bool = False) -> tuple[bool, TermPlan | None]:
    """Use the same formation and partial-launch probes in discovery and both product directions, each asked
    in the role its dispatch carries (`derived`, a reverse pass's)."""
    if counts is not None:
        if _parts_launched(*own(formed=True), whole=whole, stages=stages, derived=derived):
            return True, None
        if parts is not None:
            plan = TermPlan(counts[0], (counts[1],), derived=derived)
            if _terms_admitted(parts(plan=plan), whole, derived):
                return False, plan
            if (epilogue is not None
                    and generation.Choice.GEMM_EPILOGUE not in grouped_matmul.required(stages)):
                bare = dataclasses.replace(plan, separate=True)
                if _terms_admitted(parts(plan=bare), whole, derived):
                    return False, bare
    return False, None


def _terms_admitted(probes, whole, derived: bool = False):
    for call, product, stages in probes:
        case = grouped_matmul.grouped_case(*call, product=product, whole=whole, stages=stages,
                                           derived=derived)
        if not grouped_matmul.takes_launch(case):
            return False
    return True


def in_bf16(lhs, rhs, groups, before, sides, layout, finish, arrays, axes, dtypes, *, plan, stages=(),
            **options):
    """Bind every distinct term that emission uses, without allocating inputs or partials."""
    shape, join = plan.layout(lhs, rhs, options['transpose_rhs'], options['gather'])
    left, right = list(lhs.shape), list(rhs.shape)
    if join is not None:
        left[1] *= len(plan.pairs)
        right[join] *= len(plan.pairs)
    rows, matrix = plan.operands(left, right)
    options['summed_as'] = _FP32
    several, scatter = options['several'], options['scatter']
    for term in plan.previews(shape, finish, arrays, axes, dtypes, stages, join=join):
        options['paired'] = matrix if term.accumulators > 1 else None
        options['several'] = several if term.final else term.accumulators > 1
        options['scatter'] = scatter if term.final else None
        call, product = _gemm_call(rows, matrix, groups, before, sides, layout, term.hook, term.sides,
                                   term.axes, term.outputs, **options)
        yield call, product, term.stages


def product_parts(lhs, rhs, precision, arrived=None) -> tuple[int, int] | None:
    """The bf16 part counts `_gemm` multiplies `lhs @ rhs` as (`_parts_counted`, its rows' values `arrived`
    in), its matrix's values `rhs`'s where the rows' dtype holds them, else rounded to it; None where it
    multiplies them as one product."""
    holds = product_dtype(rhs.dtype, lhs.dtype) == jnp.dtype(lhs.dtype)
    return _parts_counted(arrived, lhs.dtype, rhs.dtype if holds else lhs.dtype, precision)


def _parts_counted(arrived, lhs_dtype, rhs_dtype, precision) -> tuple[int, int] | None:
    """An fp32 product's operands' bf16 part counts (`part_counts`): whether it splits at all its operands'
    as it multiplies them (`lhs_dtype`, its rows widened to its compute dtype, and `rhs_dtype`), its rows'
    count then the float dtype's their values `arrived` in where the widened rows hold it (a bf16 row one
    part: with a bf16 matrix one bf16 product, with an fp32 one three; no zero parts stored)."""
    counts = part_counts(lhs_dtype, rhs_dtype, precision)
    if counts is None or arrived is None or not dtype_lossless_in(arrived, lhs_dtype):
        return counts
    return bf16_part_count(arrived), counts[1]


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


def _parts_launched(call: tuple, product, *, whole: bool, stages=(), derived: bool = False) -> bool:
    """Whether a launch (the template's, CUTLASS's) takes a call of an fp32 product's bf16 parts (`call`, a
    part's or the whole product's its launch forms them of, and its `product`) as the grouped selector
    chooses (`selection.selected`, unreported: each part's own call reports its route): where XLA's program
    would run it instead, or a chosen kernel refuses it (a B200's, which forms none), the fp32 product runs
    otherwise."""
    case = grouped_matmul.grouped_case(*call, product=product, whole=whole, stages=stages, derived=derived)
    try:
        return grouped_matmul.takes_launch(case)
    except selection.KernelRefused:
        return False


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
    """The forward's route where a launch takes `candidate`'s matrices side by side, else None: their
    forward, or their input gradient whole (`_one_launch`, of cotangents in its `out_dtype`), Mosaic GPU's
    launch read unreported: the forward and the input gradient independent choices, but a forward that would
    not run (a pin's refusal of it) none, a named kernel's refusal raised (`selection.KernelRefused`, as
    `gemm` would raise it). The route, decided unreported (`selection.decided`), is the one the call runs and
    reports where its caller hands it on (`gemm`'s `selected`), the call selected once: a layer's choice of
    the side-by-side product over its projections apart (`dew.nn.joined.side_by_side`)."""
    rows, matrices, out_dtype, precision, whole, case = candidate
    forward = selection.decided(grouped_matmul.GROUPED, case)
    if forward.kernel == grouped_matmul.MosaicGmm.name:
        # Its forward a launch's, which runs where its pin does (a forward the pin refused raised where its
        # input gradient alone was asked): the candidate's own binding of it (`tuning.KernelOp.pin_refuses`).
        implementation, bound = case.call.bound[forward.kernel]
        return None if implementation.pin_refuses(bound) else forward
    reached = [(jax.ShapeDtypeStruct((rows.shape[0], matrix.shape[-1]), out_dtype),
                jax.ShapeDtypeStruct((1, *matrix.shape), matrix.dtype)) for matrix in matrices]
    options = {'interpret_on_cpu': False, 'precision': precision, 'transpose_rhs': True, 'dense': True,
               'first': None, 'gather': None}
    return None if _one_launch(reached, None, rows.dtype, options, whole=whole) is None else forward


def kernel_gradients_beside(lhs, cotangents: tuple, group_sizes, table: jax.Array | Gather | None = None, *,
                            out_dtype, precision: PrecisionLike, interpret_on_cpu: bool,
                            epilogue: Callable | None = None) -> tuple:
    """`gemm_t` of `lhs` with each of `cotangents` (one dtype and count of rows): their kernel gradients from
    one launch over the cotangents side by side where Mosaic GPU's takes it (`tgmm_call`'s `beside`: a gated
    MLP's gate and up kernel gradients), else each its own (`_gemm_t`), the meaning it is bound by
    (`derivatives.bind`), which a vmapped call and every reverse order run. The rows are `lhs`'s at
    `table`'s entries where given (`gemm_t`'s `gather` of the rows: a mixture's tokens where they lie), read
    there by the one launch. Each gradient stored through `epilogue` where given (one hook of every
    cotangent's, `_matrix_hooked`'s), which only the one launch takes: refused (`KernelRefused`) where Mosaic
    GPU's takes the cotangents apart, never a hook run on each apart (`gemm._gradients_together`'s)."""
    first, dense = cotangents[0], group_sizes is None
    sizes = jnp.full((1,), lhs.shape[0], jnp.int32) if dense else group_sizes.astype(jnp.int32)

    def apart(lhs, sizes, table, *cotangents):
        tables = None if table is None else (table, None)
        return tuple(_gemm_t(lhs, each, None if dense else sizes, None, (), (), out_dtype=out_dtype,
                             precision=precision, interpret_on_cpu=interpret_on_cpu, gather=tables,
                             epilogue=epilogue) for each in cotangents)

    if (part_counts(lhs.dtype, first.dtype, precision) is not None
            or any(each.dtype != first.dtype or each.shape[0] != first.shape[0] for each in cotangents)):
        if epilogue is not None:
            raise _matrix_refused()
        return apart(lhs, sizes, table, *cotangents)
    compute = product_dtype(lhs.dtype, first.dtype)
    summed = _summed_dtype(epilogue, out_dtype, lhs, first)
    product = declared(compute, precision, outputs=(summed,), operands=(lhs.dtype, first.dtype))

    def routed(lhs, sizes, table, *cotangents, interpret):
        # Their one launch's call bound once (`grouped_matmul.grouped_case`, its operands' placement read),
        # the one binding its route (`_mosaic_route`: an optional form, as matrices side by side are; False
        # where Mosaic GPU's takes them apart), its pin, its admission and its launch read in this context
        # (the admission's, and each `together`'s), as the forward's candidate is (`beside_candidate`).
        tables = None if table is None else (table, None)
        call = grouped_matmul.tgmm_call(
            lhs.astype(compute), cotangents[0].astype(compute), sizes, (), tables, out_dtype=out_dtype,
            hooks=NO_HOOKS if epilogue is None else Hooks(None, (), epilogue, ()), interpret=interpret,
            promoted=product.promoted, dense=dense, summed_as=None if epilogue is None else summed,
            beside=tuple(each.astype(compute) for each in cotangents[1:]))
        case = grouped_matmul.grouped_case(*call, product=product,
                                           whole=launched_whole(lhs, sizes, table, *cotangents))
        return case, _mosaic_route(case, grouped_matmul.MosaicTgmm)

    # Hooked, admitted only where the launch each item runs takes it (`together`), as it decides, unreported
    # (`grouped_matmul.takes_launch`: the call counted where it runs alone).
    if epilogue is not None:
        case, route = routed(lhs, sizes, table, *cotangents, interpret=False)
        if not (route and grouped_matmul.takes_launch(case, selected=route)):
            raise _matrix_refused()

    def together(lhs, sizes, table, *cotangents, interpret):
        # Mosaic GPU's launch refusing the cotangents side by side, or another route chosen, runs them apart
        # unhooked; a hooked one (admitted by the same decision) never runs its hook on each apart, the
        # portable pair a stand-in for its launch only where weighed unbuilt.
        case, route = routed(lhs, sizes, table, *cotangents, interpret=interpret)
        launched = route and grouped_matmul.case_launch(case, selected=route)
        if callable(launched) and not _UNBUILT.get():
            return tuple(launched())
        if epilogue is not None and not callable(launched):
            raise _matrix_refused()
        return apart(lhs, sizes, table, *cotangents)

    # The groups and the table operands of the call (a vmapped grouped pullback's, each batch's own), never
    # constants it closes over (`custom_vmap` lifts none batched).
    @jax.custom_batching.custom_vmap
    def dispatched(lhs, sizes, table, *cotangents):
        return xla_products.dispatched(tuning.one_call(together), apart, interpret_on_cpu, lhs, sizes, table,
                                       *cotangents)

    @dispatched.def_vmap
    def batched(axis_size, in_batched, lhs, sizes, table, *cotangents):
        if not any(jax.tree.leaves(in_batched)):
            return dispatched(lhs, sizes, table, *cotangents), (False,) * len(cotangents)
        if epilogue is None:
            axes = tuple(jax.tree.map(lambda batched: 0 if batched else None, each) for each in in_batched)
            return jax.vmap(apart, in_axes=axes)(lhs, sizes, table, *cotangents), (True,) * len(cotangents)
        # Hooked: each item its own one launch (`together`, as admitted), never the hook run on each apart.
        stacked = jax.tree.map(lambda value, batched: value if batched else jnp.broadcast_to(
            value, (axis_size, *jnp.shape(value))), (lhs, sizes, table, *cotangents), tuple(in_batched))
        return jax.lax.map(lambda operands: dispatched(*operands), stacked), (True,) * len(cotangents)

    differentiable = bind(
        Statement("test_a_paired_products_kernel_gradients_hold_every_order", meaning=apart),
        Realization(dispatched, launch=True, pulled=_pulled_by(apart)))
    return differentiable(lhs, sizes, table, *cotangents)
