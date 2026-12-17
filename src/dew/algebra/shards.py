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
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
from jax.extend import core as jcore

from dew.algebra import forms
from dew.nn.programs import shape_of

if TYPE_CHECKING:
    from dew.algebra.fusion import LaidRows, Region


class Shards(NamedTuple):
    """How a region runs on each device's rows (`of`): its rows' split (`spec`, an entry for each axis
    holding them, as `sharding.on_shards` places each input led by them), the places among its inputs each
    device reads whole (`whole`: its matrix, a column's or a scalar side), and its row plan there (`plan`,
    the region's own, `fusion.LaidRows`, at one device's rows: its call lays them flat within the map)."""

    spec: jax.sharding.PartitionSpec
    whole: tuple[int, ...]
    plan: LaidRows


def split(product: jcore.JaxprEqn) -> jax.sharding.PartitionSpec | None:
    """The split of `product`'s rows each device's call runs on (`of`), where the program lowers as rewritten
    (`fusion.LOWERED_AS_REWRITTEN`: no derivative of the map is taken, whose transpose would round a whole
    matrix's gradient on each device before pooling them, where the program as written pools them first)
    and the axes the context does not hold manual split its rows, along any of the axes holding them
    (`projections.rows_split`: as they lie on Explicit and Auto axes alike, a mesh of both too, on the mesh
    its values are typed on, `forms.meshed`); None elsewhere (a launch reads them whole already). Discovery
    reads it too (`fusion._placeable`): rows a map holds lie flat on each device whatever their placement."""
    from dew.algebra.fusion import LOWERED_AS_REWRITTEN
    from dew.nn.kernels.projections import rows_split
    from dew.nn.sharding import automatic_axes

    if not LOWERED_AS_REWRITTEN.get():
        return None
    with forms.meshed((*product.invars, *product.outvars)):
        if not automatic_axes():
            return None
        found = rows_split(forms.typed(product.invars[0], placed=True))
    return None if found is None else jax.sharding.PartitionSpec(*found)


def of(jaxpr: jcore.Jaxpr, region: Region) -> Shards | None:
    """How `region` of `jaxpr` runs on each device's rows (`Shards`), where its product's rows are split
    (`split`), each input by how the region reads it (its plan, `Region.laid`); None where they are not,
    where it has no plan (its rows contracted, a kernel gradient's, whose sums a split leaves partial, or
    grouped, group sizes counted over every device's rows, or read both ways), for a narrowed read (its own
    call), and where a value of it is held reduced."""
    from dew.nn.sharding import shard_shapes

    plan = region.laid
    if plan is None or region.narrowed is not None:
        return None
    product = jaxpr.eqns[region.product]
    if (spec := split(product)) is None:
        return None
    rows = plan.rows
    with forms.meshed((*region.inputs, *region.outputs)):
        (local,) = shard_shapes((jax.ShapeDtypeStruct(rows, forms.aval(product.invars[0]).dtype),), (spec,))
    held = [forms.aval(var).sharding.spec for var in (*region.inputs, *region.outputs)]
    if any(spec.reduced or spec.unreduced for spec in held):
        return None
    if not all(shape_of(var)[:len(rows)] == rows for var in region.outputs):
        return None
    # Each input by how the region reads it (`fusion.along_rows`): along the rows, led by every row axis,
    # split as they are (a term a reshape laid onto them among them, the reshape left outside the region,
    # `fusion._row_forming`); any other whole on every device: one read as written (the matrix, a scalar, a
    # column's vector a broadcast spreads over the rows) whatever its extents (a column bias as wide as a
    # row axis is long), and one unit row read along them (`[1, C]`), which each device's rows read alike,
    # laid as it is (`fusion.LaidRows.shape`).
    whole = tuple(place for place, var in enumerate(region.inputs)
                  if var not in plan.flat or shape_of(var)[:len(rows)] != rows)
    return Shards(spec, whole, plan._replace(local=local.shape))


@contextlib.contextmanager
def weighed(shards: Shards | None, shapes: Sequence[jax.ShapeDtypeStruct]
            ) -> Iterator[list[jax.ShapeDtypeStruct]]:
    """Within the block, `shapes` (a region's inputs as its replay reads them over its whole rows laid flat,
    `fusion._shapes`) as each device's call reads them (`sharding.shard_shapes`): each but a whole one split
    along its first axis over every axis splitting the rows, as each device's plan lays its own rows flat
    (`fusion.LaidRows.local`), the context mesh's axes manual as within that call's map, so a launch is
    weighed as it runs there (a launch's certification on its map's axes alike, `templates.recurrence`); as
    they are where `shards` is None."""
    if shards is None:
        yield list(shapes)
        return
    from dew.mesh import mesh_axes
    from dew.nn.sharding import shard_shapes

    split = jax.sharding.PartitionSpec(tuple(axis for entry in shards.spec for axis in mesh_axes(entry)))
    specs = [jax.sharding.PartitionSpec() if place in shards.whole else split for place in range(len(shapes))]
    local = list(shard_shapes(shapes, specs))
    mesh = jax.sharding.get_abstract_mesh()
    manual = mesh.update(axis_types=(jax.sharding.AxisType.Manual,) * len(mesh.axis_names))
    with jax.sharding.use_abstract_mesh(manual):
        yield local


def mapped(shards: Shards | None, call: Callable) -> Callable:
    """`call`, a region's over its inputs as held (`called`), run as each device's own call over its rows
    (`sharding.on_shards`: each input led by them split as `shards.spec`, those at `shards.whole` whole on
    every device) where `shards` maps it; `call` itself elsewhere."""
    if shards is None:
        return call
    from dew.nn.sharding import on_shards

    def on_rows(*inputs):
        return on_shards(lambda *own: tuple(call(*own)), shards.spec, inputs, whole=shards.whole)

    return on_rows


def plan_of(region: Region, shards: Shards | None) -> LaidRows | None:
    """The layout plan `region` runs by: its map's at each device's rows (`Shards.plan`), else its own."""
    return region.laid if shards is None else shards.plan


def called(region: Region, shards: Shards | None, call: Callable) -> Callable:
    """`call`, `region` replayed over its rows flattened by its plan (`plan_of`), as a function of the
    region's inputs and outputs as held, on each device's rows where `shards` maps it (`mapped`), each
    device laying its own: each input its plan lays flat (`fusion.LaidRows.flat`) laid so before it and each
    output laid back after it (`fusion.LaidRows.held`), outside any launch it fuses, whose tiles no reshape
    enters; rows in one axis lie flat already."""
    plan = plan_of(region, shards)
    if plan is None or len(plan.rows) < 2:
        return mapped(shards, call)

    def flattened(*inputs):
        made = call(*(value.reshape(plan.shape(shape_of(var))) if var in plan.flat else value
                      for var, value in zip(region.inputs, inputs, strict=True)))
        return tuple(value.reshape(plan.held(shape_of(var)))
                     for var, value in zip(region.outputs, made, strict=True))

    return mapped(shards, flattened)
