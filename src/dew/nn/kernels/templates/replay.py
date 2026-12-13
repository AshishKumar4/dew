"""A launch certified aside replayed from its program's own call of it (`report.capture`): the mesh it is
replayed on and its replay lowered alone, as its program traced it, and compiled (row 8720)."""

from __future__ import annotations

import jax
import numpy as np

from dew.nn.kernels import generation
from dew.nn.kernels.templates import report


def replay_mesh(closed, device) -> jax.sharding.Mesh | None:
    """The mesh a captured launch (`capture`) is replayed on: the one its abstract values are placed on, as
    the trace's concrete mesh (`jax.set_mesh`) or its target run (`targeting`) holds it, else as compile-only
    GPUs of `device`'s generation do (a trace under an abstract mesh alone, `jax.sharding.use_abstract_mesh`),
    `device` itself for a mesh of one; `device` alone for a launch placed on no mesh. Each axis is of the
    type its values were placed under, whatever the mesh held types it: `Explicit` where any value is placed
    on it so (beside another's `Auto` placement). None where its values are placed on meshes of two shapes."""
    from jax._src import mesh as mesh_lib
    from jax.sharding import AxisType

    meshes = [aval.sharding.mesh for aval in _avals(closed)
              if getattr(aval, "sharding", None) is not None and not aval.sharding.mesh.empty]
    shapes = {tuple(mesh.shape.items()) for mesh in meshes}
    if not shapes:
        return jax.sharding.Mesh([device], ("launch",))
    if len(shapes) > 1:
        return None
    (shape,), abstract = shapes, meshes[0]
    held = (mesh_lib.get_concrete_mesh(), report._TARGETED.get())
    found = next((mesh for mesh in held if mesh is not None and not mesh.empty
                  and tuple(mesh.shape.items()) == shape), None)
    # A shard_map's axes are manual within it alone: the replay's own shard_map makes them so again, over
    # axes of the mesh held's type, or `Auto`.
    unmapped = (AxisType.Auto,) * len(abstract.axis_types) if found is None else found.axis_types
    placed = zip(*(mesh.axis_types for mesh in meshes), strict=True)
    kinds = tuple(AxisType.Explicit if AxisType.Explicit in types else given if AxisType.Manual in types
                  else AxisType.Auto for types, given in zip(placed, unmapped, strict=True))
    if found is not None:
        return found if found.axis_types == kinds else jax.sharding.Mesh(
            found.devices, found.axis_names, axis_types=kinds)
    devices = ([device] if abstract.size == 1 else
               generation.compile_only_gpus(generation.device_target(device).generation, abstract.size))
    return jax.sharding.Mesh(np.array(devices).reshape(abstract.axis_sizes), abstract.axis_names,
                             axis_types=kinds)


def _avals(closed) -> list:
    """A captured launch's abstract values: its constants' (a hook's closed-over operand), its arguments'
    and its outputs'."""
    return [*map(jax.typeof, closed.consts), *closed.in_avals, *closed.out_avals]


def _varying(aval) -> tuple[str, ...]:
    """The manual axes `aval` varies over inside a shard_map (its checked type), none outside one."""
    return tuple(sorted(aval.manual_axis_type.varying))


def replayed(closed, mesh: jax.sharding.Mesh, reverse: bool, name: str) -> jax.stages.Lowered:
    """A captured launch (`capture`) lowered alone on `mesh` as its program traced it, inside a shard_map of
    its manual axes if traced in one (each operand cast to the axes it varied over, each output summed over
    its), as a gradient-free call runs it or, `reverse`, as reverse mode does (forward plus pullback of
    a unit cotangent), named `name`."""
    from jax._src.interpreters import partial_eval as pe
    from jax.extend import core as jax_core
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.kernels.options import owned_program
    from dew.nn.programs import meshless

    # Its constants (a hook's closed-over operand) its arguments, a closed program of none (`type(closed)`).
    launch = jax_core.jaxpr_as_fun(type(closed)(pe.convert_constvars_jaxpr(closed.jaxpr), ()))
    operands = [*map(jax.typeof, closed.consts), *closed.in_avals]
    manual = frozenset(axis for aval in _avals(closed) if getattr(aval, "sharding", None) is not None
                       for axis in aval.sharding.mesh.manual_axes)
    checked = any(_varying(aval) for aval in _avals(closed))

    def varied(value, aval):
        # A value cast to the axes `aval` varies over, as its program's checked shard_map typed it.
        axes = _varying(aval) if checked else ()
        return jax.lax.pcast(value, axes, to="varying") if axes else value

    def replayed(*values):
        values = [varied(value, aval) for value, aval in zip(values, operands, strict=True)]
        if not reverse:
            outputs = launch(*values)
        else:
            outputs, pullback = jax.vjp(launch, *values)
            ones = [each if isinstance(each, np.ndarray) else varied(each, jax.typeof(output))
                    for each, output in ((report._unit_cotangent(output), output) for output in outputs)]
            outputs = [*outputs, *(cotangent for cotangent in pullback(ones)
                                   if cotangent.dtype != jax.dtypes.float0)]
        # Each output summed over the axes it varies over: a shard_map's outputs stated whole.
        return [jax.lax.psum(each, axes) if (axes := _varying(jax.typeof(each)) if checked else ()) else each
                for each in outputs]

    certified = replayed
    if manual:
        certified = jax.shard_map(replayed, mesh=mesh, in_specs=tuple(PartitionSpec() for _ in operands),
                                  out_specs=PartitionSpec(), axis_names=manual, check_vma=checked)
    certified.__name__ = certified.__qualname__ = name
    specs = [jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=NamedSharding(
        mesh, PartitionSpec() if manual or getattr(aval, "sharding", None) is None else aval.sharding.spec))
        for aval in operands]
    # Trace under the caller's settings. During lowering Triton may query the architecture with
    # no active mesh, so bind the launch target even on hosts whose default backend is CPU.
    with meshless(mesh):
        traced = owned_program(certified).trace(*specs)
        with jax.default_device(mesh.devices.flat[0]):
            return traced.lower()
