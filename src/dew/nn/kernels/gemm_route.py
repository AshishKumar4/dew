"""Which launch and route a dense or grouped product's call takes (`gemm`'s): whether its pieces run as one
launch (`_one_launch`, `_keeps_launch`, `_prologue_launch`), the route Rime's GEMMs take it by
(`_launch_route`, `_rime_route`), and its bf16 parts' counts (`part_counts`). A launch-side module: it reads
the grouped selector (`grouped_matmul`), which `gemm`'s callers import where a call decides, so a model's
import of the product's front door loads no launch machinery (row 5556)."""

from __future__ import annotations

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
from dew.nn.kernels import generation, grouped_matmul, selection, tuning, xla_products
from dew.nn.kernels.gemm import (
    _UNBUILT,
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
    PulledPrologue,
    column_local,
    launch_parts,
)
from dew.nn.kernels.templates.gemm.locality import RowProgram
from dew.nn.kernels.templates.product import bf16_part_count, declared
from dew.nn.norms import RmsRead
from dew.nn.precision import exact_products
from dew.nn.precision_values import asks_default_precision, dtype_lossless_in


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
    product, its `form` and the route Rime's GEMMs take it by (`_rime_route`, found unreported: `_gemm` runs
    and reports it, the call selected once, row 8735), else None. Its forms, in turn: every product of some
    depth (a product of none adds nothing), in the portable program's transpose order (`chained`: one
    accumulator over joined depths, row 8282); else a paired product's two, each matrix and each cotangent of
    one shape (`joined`, the matrix `paired`, row 6783). Cotangents of one dtype and no gathered rows;
    elsewhere each product runs as before, the next adding it in its epilogue. `whole`, whether a launch sees
    the operands whole (no automatic mesh axis splits them). Its sum stored in `dtype`, as a prologue's VJP
    reads it too (`_input_cotangents`)."""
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
    """The route Rime's GEMMs take `d @ matrix` in `form` (`_one_launch`'s) by, as `_gemm` makes it
    (`_rime_route`), else False."""
    interpret = xla_products.interpreted(options['interpret_on_cpu'])
    sizes = DENSE_SIZES if group_sizes is None else group_sizes
    out = jnp.dtype(dtype)
    call, product = _gemm_call(d, matrix, sizes, None, (), (), None, (), (), (out,), several=False,
                               transpose_rhs=options['transpose_rhs'], interpret=interpret,
                               precision=options['precision'], dense=options['dense'],
                               paired=form.get('paired'), first=options['first'], gather=None, scatter=None,
                               summed_as=(dtype,), joined=form.get('joined'), chained=form.get('chained', ()))
    return _rime_route(grouped_matmul.grouped_case(*call, product=product, whole=whole,
                                                     derived=options.get('derived', False)))


def _rime_route(case: grouped_matmul.GroupedCase) -> generation.Route | Literal[False]:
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
    # The separate paths materialize an accumulator before adding the previous
    # product or differentiating the route weights. Only the final store rounds.
    plain = ((sides[0].dtype,) if consumer is Consumer.PRIOR_ADD else
             (jnp.dtype(jnp.float32),) if callable(consumer) else outs[:1])
    found = _launched(lhs, rhs, group_sizes, hook, sides, (plain, outs), summed_as, options,
                      side_axes=side_axes)
    return found is not None and found[0][0] == found[0][1]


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
    `grouped_matmul.tgmm_call`'s hooks: `transposed_hooks`, its prologue's ranges the gradient's depth), every
    operand abstract (its shape and dtype alone: nothing formed to bind them)."""
    def abstract(value, dtype=None):
        return None if value is None else jax.ShapeDtypeStruct(value.shape, dtype or value.dtype)

    del gather
    prologue, prologue_arrays, prologue_axes = prologue
    epilogue_arrays, epilogue_axes = epilogue_sides
    compute = product_dtype(lhs.dtype, rhs.dtype)
    hooks, _, _ = transposed_hooks(prologue, abstract(lhs), tuple(map(abstract, prologue_arrays)),
                                       prologue_axes, epilogue, epilogue_axes, compute)
    summed = _summed_dtype(epilogue, out_dtype, lhs, rhs, epilogue_arrays, epilogue_axes, hooks.ranges)
    return hooks, summed


def consumed(consumers: tuple, d, matrix, group_sizes, stored, summed, options: dict) -> tuple:
    """`d @ matrix` (an input gradient: stored in `stored`, summed as `summed`, as its plain product is) with
    a rows' cotangent's consumers its epilogue (`consumers`, `gemm._pulled`'s: the hook, its sides, their axes
    and its outputs' dtypes): their results, where the plain product runs on Rime's GEMMs and the hooked one
    runs there too, both asked as `_gemm` emits them (`_launched`), at the rows a launch reads: on each device
    where a mesh splits them (`projections.rows_split`), each device's call its own (`sharding.on_shards`)
    over its share of each group (`projections.local_sizes`: a group crossing a device's edge its rows on each
    side, an empty group none), its matrix, the sizes and each side spanning no rows whole there; else refused
    (`KernelRefused`), the program kept as written (a product XLA runs gains nothing of a hook)."""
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
    selector as `_gemm` emits them (`_launched`), the hooked one emitted where both are Rime's GEMMs', else
    refused."""
    hook, sides, axes, dtypes = consumers
    found = _launched(d, matrix, group_sizes, hook, sides, ((stored,), dtypes), (summed,), options,
                      side_axes=axes)
    if found is None or found[0] != (grouped_matmul.RIME.name,) * 2:
        raise _unconsumed("both on Rime's GEMMs")
    made = _gemm(d, matrix, group_sizes, None, (), (), hook, sides, axes, dtypes, several=len(dtypes) > 1,
                 summed_as=(summed,), **options)
    return tuple(made) if len(dtypes) > 1 else (made,)


def _unconsumed(where: str) -> selection.KernelRefused:
    """A rows' cotangent's consumers refused as an input gradient's epilogue but `where` they fuse
    (`consumed`): the program kept as written."""
    return selection.KernelRefused(generation.Choice.GROUPED_MATMUL.value, "rime", selection.Refusal(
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


def stores_consumer(rows, matrix, epilogue, after, outputs, *, precision, interpret_on_cpu,
                    prologue, applied):
    """Whether a dense projection stores a consumer in its launch: the projection and the same projection
    storing it both on Rime's GEMMs, the consumer its epilogue program. An already formed operand is the
    launch's input. Otherwise both arms load the prologue's side tiles. The epilogue sides are common to both.
    """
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
            return bool(_rime_route(case))
    plain = (epilogue.fn, sides, axes)
    found = _launched(rows, bank, None, after, sides, ((rows.dtype,), outputs), (rows.dtype,), options,
                      side_axes=axes, plain=plain)
    return found is not None and found[0] == (grouped_matmul.RIME.name,) * 2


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
                                           whole=launched_whole(lhs, rhs, sizes, after, options['gather']))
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
        # Their one launch's call made once (`grouped_matmul.grouped_case`, its operands' placement read), its
        # route (`_rime_route`: False where Rime's GEMMs take them apart), its admission and its launch read
        # in this context (the admission's, and each `together`'s).
        tables = None if table is None else (table, None)
        call = grouped_matmul.tgmm_call(
            lhs.astype(compute), cotangents[0].astype(compute), sizes, (), tables, out_dtype=out_dtype,
            hooks=NO_HOOKS if epilogue is None else Hooks(None, (), epilogue, ()), interpret=interpret,
            promoted=product.promoted, dense=dense, summed_as=None if epilogue is None else summed,
            beside=tuple(each.astype(compute) for each in cotangents[1:]))
        case = grouped_matmul.grouped_case(*call, product=product,
                                           whole=launched_whole(lhs, sizes, table, *cotangents))
        return case, _rime_route(case)

    # Hooked, admitted only where Rime's GEMMs take it (`together`), as it decides, unreported.
    if epilogue is not None and not routed(lhs, sizes, table, *cotangents, interpret=False)[1]:
        raise _matrix_refused()

    def together(lhs, sizes, table, *cotangents, interpret):
        # Rime's GEMMs refusing the cotangents side by side, or another route chosen, runs them apart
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
