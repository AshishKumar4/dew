"""Product regions the algebra pass weighs and writes on each device's own rows: where a mesh axis the
context does not hold manual splits a region's rows alone, no launch reads its operands whole
(`gemm.launched_whole`: the template's `placement` refused), so a step-level product under fully sharded
data parallelism (a hyper-connection's mixes and their input gradient) stayed XLA's, each consumer a fusion
of its own beside it. Such a region runs as each device's own call over its own rows (`sharding.on_shards`),
its matrix and its rowless sides whole on every device, as a model's projection runs per shard
(`projections.rows_split`, `mapped_shards`): weighed at a device's rows with the mesh's axes manual
(`weighed`), as the launch then sees them, and replayed there (`fusion.LaidRows.local`)."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
from jax.extend import core as jcore

from dew.algebra import forms
from dew.nn.programs import ordered_reshape, shape_of

if TYPE_CHECKING:
    from dew.algebra.fusion import LaidRows, Region


class Shards(NamedTuple):
    """How a region runs on each device's rows (`of`): its flattened rows' split (`spec`), the places among
    its inputs each device reads whole (`whole`: its matrix, a column's or a scalar side), and its row plan
    there (`plan`, `fusion.LaidRows`: the axes its product holds its rows in, the inputs it reads along them
    and their flat extent on one device), the region's own where its rows are held in several axes, whether
    they are held in one or several."""

    spec: jax.sharding.PartitionSpec
    whole: tuple[int, ...]
    plan: LaidRows


def of(jaxpr: jcore.Jaxpr, region: Region) -> Shards | None:
    """How `region` of `jaxpr` runs on each device's rows (`Shards`), where the program lowers as rewritten
    (`fusion.LOWERED_AS_REWRITTEN`: no derivative of the map is taken, whose transpose would round a whole
    matrix's gradient on each device before pooling them, where the program as written pools them first)
    and the axes the context does not hold manual split its product's rows along their first axis alone
    (`projections.rows_split`: as they lie on Explicit and Auto axes alike, a mesh of both too, on the mesh
    its values are typed on, `forms.meshed`), whether they are held in one axis or several
    (`fusion.LaidRows`), each input by how the region reads it (`fusion.along_rows`); None where none does
    (a launch reads them whole already), where its rows are contracted (a kernel gradient's, whose sums a
    split leaves partial) or grouped (group sizes counted over every device's rows), for a narrowed read
    (its own call), where a value of it is held reduced, and where its matrix is laid onto its rows."""
    from dew.algebra.fusion import LOWERED_AS_REWRITTEN, LaidRows, along_rows
    from dew.nn.kernels.projections import rows_split
    from dew.nn.sharding import automatic_axes, shard_shapes

    form = region.form
    if not LOWERED_AS_REWRITTEN.get() or form.transpose_lhs or form.grouped or region.narrowed is not None:
        return None
    with forms.meshed((*region.inputs, *region.outputs)):
        if not automatic_axes():
            return None
        lhs, matrix = jaxpr.eqns[region.product].invars[:2]
        split = rows_split(forms.typed(lhs, placed=True))
        if split is None or not split or any(entry is not None for entry in split[1:]):
            return None
        rows = shape_of(lhs)[:-1]
        spec = jax.sharding.PartitionSpec(split[0])
        (first,) = shard_shapes((jax.ShapeDtypeStruct(rows[:1], forms.aval(lhs).dtype),), (spec,))
    held = [forms.aval(var).sharding.spec for var in (*region.inputs, *region.outputs)]
    if any(spec.reduced or spec.unreduced for spec in held):
        return None
    if not all(shape_of(var)[:len(rows)] == rows for var in region.outputs):
        return None
    devices = rows[0] // first.shape[0]
    rowed = _rowed(jaxpr, region, rows)
    # The region's own plan where its rows are held in several axes (`fusion._planned`), else one of them.
    along = None if region.laid is not None else along_rows(jaxpr, region, rows)
    plan = region.laid or (None if along is None else LaidRows(rows, along))
    if rowed is None or plan is None or matrix in rowed:
        return None
    # Each input by how the region reads it (`fusion.along_rows`): along the rows, led by every row axis,
    # or laid onto them by a reshape of its own (`_rowed`), split as the rows are; any other whole on every
    # device: one read as written (the matrix, a scalar, a column's vector a broadcast spreads over the
    # rows) whatever its extents (a column bias as wide as a row axis is long), and one unit row read along
    # them (`[1, C]`), which each device's rows read alike, laid as it is (`fusion.LaidRows.shape`).
    whole = []
    for place, var in enumerate(region.inputs):
        shape = shape_of(var)
        if var in rowed:
            if shape[0] % devices:
                return None
        elif var not in plan.flat or shape[:len(rows)] != rows:
            whole.append(place)
    return Shards(spec, tuple(whole), plan._replace(local=first.shape[0] * math.prod(rows[1:])))


def _rowed(jaxpr: jcore.Jaxpr, region: Region, rows: tuple[int, ...]) -> set[jcore.Var] | None:
    """The inputs of `region` a reshape of it lays onto its rows in their own row-major order (a term
    `[R * N]` read as `[*rows, N]`): split along their first axis as the rows are (`of`); None where a
    reshape onto them permutes its operand first (`dimensions`), whose rows no split of its first axis
    holds."""
    laid = set()
    for place in region.replayed:
        equation = jaxpr.eqns[place]
        if equation.primitive is jax.lax.reshape_p and shape_of(equation.outvars[0])[:len(rows)] == rows:
            if not ordered_reshape(equation):
                return None
            laid.update(var for var in equation.invars if isinstance(var, jcore.Var))
    return laid & set(region.inputs)


@contextlib.contextmanager
def weighed(shards: Shards | None, shapes: Sequence[jax.ShapeDtypeStruct]
            ) -> Iterator[list[jax.ShapeDtypeStruct]]:
    """Within the block, `shapes` (a region's inputs as its replay reads them, `fusion._shapes`) as each
    device's call reads them (`sharding.shard_shapes`), the context mesh's axes manual as within that call's
    map, so a launch is weighed as it runs there (a launch's certification on its map's axes alike,
    `templates.recurrence`); as they are where `shards` is None."""
    if shards is None:
        yield list(shapes)
        return
    from dew.nn.sharding import shard_shapes

    specs = [jax.sharding.PartitionSpec() if place in shards.whole else shards.spec
             for place in range(len(shapes))]
    local = list(shard_shapes(shapes, specs))
    mesh = jax.sharding.get_abstract_mesh()
    manual = mesh.update(axis_types=(jax.sharding.AxisType.Manual,) * len(mesh.axis_names))
    with jax.sharding.use_abstract_mesh(manual):
        yield local


def mapped(shards: Shards | None, call: Callable) -> Callable:
    """`call`, a region's over its flattened inputs, run as each device's own call over its rows
    (`sharding.on_shards`, the inputs at `shards.whole` whole on every device) where `shards` maps it;
    `call` itself elsewhere."""
    if shards is None:
        return call
    from dew.nn.sharding import on_shards

    def on_rows(*inputs):
        return on_shards(lambda *own: tuple(call(*own)), shards.spec, inputs, whole=shards.whole)

    return on_rows
