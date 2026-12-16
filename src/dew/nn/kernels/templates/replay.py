"""A launch certified aside replayed from its program's own call of it (`report.capture`): the mesh it is
replayed on and its replay lowered alone, as its program traced it, and compiled (row 8720)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np
from jax._src.core import ManualAxisType
from jax.sharding import PartitionSpec, UnreducedKind

from dew.nn.kernels import generation
from dew.nn.kernels.templates import report

if TYPE_CHECKING:
    from dew.nn.kernels.templates.lowering_workers import Certifying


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


class Mapped(NamedTuple):
    """A launch as a certification's own map runs it (`as_mapped`): its run, each operand's spec at the map's
    boundary, and whether the map checks variance."""

    run: Callable
    specs: tuple[PartitionSpec, ...]
    checked: bool


_FINISHED = {None: jax.lax.psum, UnreducedKind.sum: jax.lax.psum, UnreducedKind.max: jax.lax.pmax,
             UnreducedKind.min: jax.lax.pmin}
"""The collective that states an output unreduced along an axis whole, by its reduction's kind."""


def as_mapped(run, typed: Sequence[ManualAxisType], checked: bool) -> Mapped:
    """`run` as its program's map ran it, each operand of its manual axis type there (`typed`, each its
    `ManualAxisType`, whole on each device as certification holds it): reduced and unreduced along their
    axes, of their reduction's kind, by its spec at the map's boundary, varying by JAX's cast; each output
    stated whole (a reduced one cast to vary, a varying one summed, an unreduced one finished by its kind's
    collective). Its map checks variance where its call's trace recorded a check (`checked`) or any operand
    is of a type, which no unchecked map states (a checked map's variance an unchecked one within it keeps),
    so the certification types its operands as the program did and its kernels are named and keyed as the
    program's (`report._named`); `run` itself where it checks none. The one contract both certifications
    of a launch in a map lower (`report.lowered_launch`, `replayed`)."""
    specs = tuple(PartitionSpec(reduced=each.reduced, unreduced=each.unreduced,
                                unreduced_kind=each.unreduced_kind) for each in typed)
    if not (checked or any(not each.empty for each in typed)):
        return Mapped(run, specs, checked=False)

    def whole(each):
        manual = jax.typeof(each).mat
        if manual.reduced:
            each = jax.lax.pcast(each, tuple(sorted(manual.reduced)), to="varying")
        if varies := tuple(sorted(jax.typeof(each).mat.varying)):
            each = jax.lax.psum(each, varies)
        if manual.unreduced:
            each = _FINISHED[manual.unreduced_kind](each, tuple(sorted(manual.unreduced)))
        return each

    def mapped(*values):
        varied = (jax.lax.pcast(value, tuple(sorted(each.varying)), to="varying") if each.varying else value
                  for value, each in zip(values, typed, strict=True))
        return jax.tree.map(whole, run(*varied))
    return Mapped(mapped, specs, checked=True)


def replayed(closed, placed: Certifying, reverse: bool, name: str) -> jax.stages.Lowered:
    """A captured launch (`capture`) lowered alone where its call was taken (`placed`: on its mesh, JAX's
    concrete one only where its call's trace held it so, checking variance as its call's map recorded it),
    inside a shard_map of the manual axes its program typed it over, each operand of its type there
    (`as_mapped`), as a gradient-free call runs it or, `reverse`, as reverse mode does (forward plus pullback
    of a unit cotangent), named `name`."""
    from jax._src.interpreters import partial_eval as pe
    from jax.extend import core as jax_core
    from jax.sharding import NamedSharding

    from dew.nn.kernels.options import owned_program
    from dew.nn.programs import meshless
    from dew.nn.sharding import varying_like

    # Its constants (a hook's closed-over operand) its arguments, a closed program of none (`type(closed)`).
    launch = jax_core.jaxpr_as_fun(type(closed)(pe.convert_constvars_jaxpr(closed.jaxpr), ()))
    operands = [*map(jax.typeof, closed.consts), *closed.in_avals]
    mesh = placed.mesh
    manual = frozenset(axis for aval in _avals(closed) if getattr(aval, "sharding", None) is not None
                       for axis in aval.sharding.mesh.manual_axes)

    def replayed(*values):
        if not reverse:
            return list(launch(*values))
        outputs, pullback = jax.vjp(launch, *values)
        # A unit cotangent varying as its output does, as the program's checked map typed it.
        ones = [each if isinstance(each, np.ndarray) else varying_like(each, output)
                for each, output in ((report._unit_cotangent(output), output) for output in outputs)]
        return [*outputs, *(each for each in pullback(ones) if each.dtype != jax.dtypes.float0)]

    certified, boundary = replayed, [PartitionSpec()] * len(operands)
    if manual:
        mapped = as_mapped(replayed, [aval.mat for aval in operands], placed.checked)
        certified = jax.shard_map(mapped.run, mesh=mesh, in_specs=mapped.specs, out_specs=PartitionSpec(),
                                  axis_names=manual, check_vma=mapped.checked)
        boundary = mapped.specs
    certified.__name__ = certified.__qualname__ = name
    specs = [jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=NamedSharding(
        mesh, spec if manual or getattr(aval, "sharding", None) is None else aval.sharding.spec))
        for aval, spec in zip(operands, boundary, strict=True)]
    # Trace under the caller's settings. During lowering Triton may query the architecture with
    # no active mesh, so bind the launch target even on hosts whose default backend is CPU.
    with meshless(mesh if placed.concrete else None):
        traced = owned_program(certified).trace(*specs)
        with jax.default_device(mesh.devices.flat[0]):
            return traced.lower()
