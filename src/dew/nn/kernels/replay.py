"""A launch certified aside replayed from its program's own call of it (`report.capture`): the mesh it is
replayed on and its replay lowered alone, as its program traced it, and compiled (row 8720)."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np
from jax._src import config as jax_config
from jax.sharding import AxisType, NamedSharding, PartitionSpec, UnreducedKind

from dew._coordination import interrupts_let_within
from dew.nn.kernels import refusals

if TYPE_CHECKING:
    from jaxlib._jax import Device

    from dew.nn.kernels.lowering_workers import Certifying


def replay_mesh(closed, device) -> jax.sharding.Mesh | None:
    """The mesh a captured launch (`capture`) is replayed on: the one its abstract values are placed on, as
    the trace's concrete mesh (`jax.set_mesh`) or its target run (`targeting`) holds it, else as compile-only
    GPUs of `device`'s generation do (a trace under an abstract mesh alone, `jax.sharding.use_abstract_mesh`),
    `device` itself for a mesh of one; `device` alone for a launch placed on no mesh. Each axis is of the
    type its values were placed under, whatever the mesh held types it: `Explicit` where any value is placed
    on it so (beside another's `Auto` placement). None where its values are placed on meshes of two shapes.
    Compile-only GPUs are `device`'s own, its kind and multiprocessors kept (`Placement.mapped`, as a
    lowering worker rebuilds them): a kernel's name states its abstract device, never the generation's
    canonical one in its place."""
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
    held = (mesh_lib.get_concrete_mesh(), refusals._TARGETED.get())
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
    from dew.nn.kernels.lowering_workers import Placement

    devices = (np.array([device]) if abstract.size == 1 else
               Placement.mapped(device, abstract, checked=False).mesh().devices)
    return jax.sharding.Mesh(devices.reshape(abstract.axis_sizes), abstract.axis_names,
                             axis_types=kinds)


def _avals(closed) -> list:
    """A captured launch's abstract values: its constants' (a hook's closed-over operand), its arguments'
    and its outputs'."""
    return [*map(jax.typeof, closed.consts), *closed.in_avals, *closed.out_avals]


class TypedMap(NamedTuple):
    """A launch as certification lowers it in its call's map (`typed_map`): the program it traces, the
    abstract arguments it traces it at, and the mesh and check its call's map held, which its identity reads
    (`report.lowered_launch`)."""

    program: Callable
    arguments: list[jax.ShapeDtypeStruct]
    mesh: jax.sharding.Mesh
    checked: bool


_FINISHED = {None: jax.lax.psum, UnreducedKind.sum: jax.lax.psum, UnreducedKind.max: jax.lax.pmax,
             UnreducedKind.min: jax.lax.pmin}
"""The collective that states an output unreduced along an axis whole, by its reduction's kind."""


def typed_map(run, avals: Sequence, mesh: jax.sharding.Mesh, manual: frozenset, checked: bool) -> TypedMap:
    """`run`, over operands of `avals` (each at its call's shape, dtype and manual axis type), as its call's
    map holding `manual` ran it on `mesh`: each operand, whole on each device as certification holds it, of
    its type at the map's boundary (reduced and unreduced along their axes, of their reduction's kind, by its
    spec, on axes the map's mesh then states Explicit, as JAX states those only on; varying by JAX's cast);
    the boundary checking variance where the call's map did (`checked`, as its trace recorded it) or any
    operand is of a type (a checked map's variance an unchecked one within it keeps), the launch itself traced
    under the call's own check, so its kernels are named and keyed as the program's (`launch_names._named`);
    each output stated whole (reduced cast to vary, varying summed, unreduced finished by its kind's
    collective). The one construction both certifications of a launch in a map lower (`report.lowered_launch`,
    `replayed`)."""
    typed = [aval.mat for aval in avals]
    along = frozenset().union(*(each.reduced | each.unreduced for each in typed))
    if along:
        kinds = zip(mesh.axis_names, mesh.axis_types, strict=True)
        mesh = jax.sharding.Mesh(mesh.devices, mesh.axis_names, axis_types=tuple(
            AxisType.Explicit if name in along else kind for name, kind in kinds))
    specs = tuple(PartitionSpec(reduced=each.reduced, unreduced=each.unreduced,
                                unreduced_kind=each.unreduced_kind) for each in typed)
    seeded = checked or any(not each.empty for each in typed)

    def whole(each):
        manual_type = jax.typeof(each).mat
        if manual_type.reduced:
            each = jax.lax.pcast(each, tuple(sorted(manual_type.reduced)), to="varying")
        if varies := tuple(sorted(jax.typeof(each).mat.varying)):
            each = jax.lax.psum(each, varies)
        if manual_type.unreduced:
            each = _FINISHED[manual_type.unreduced_kind](each, tuple(sorted(manual_type.unreduced)))
        return each

    def mapped(*values):
        varied = [jax.lax.pcast(value, tuple(sorted(each.varying)), to="varying") if each.varying else value
                  for value, each in zip(values, typed, strict=True)]
        with jax_config._check_vma(checked):
            outputs = run(*varied)
        return jax.tree.map(whole, outputs) if seeded else outputs

    program = jax.shard_map(mapped, mesh=mesh, in_specs=specs, out_specs=PartitionSpec(), axis_names=manual,
                            check_vma=seeded)
    arguments = [jax.ShapeDtypeStruct(aval.shape, aval.dtype, weak_type=aval.weak_type,
                                      sharding=NamedSharding(mesh, spec))
                 for aval, spec in zip(avals, specs, strict=True)]
    return TypedMap(program, arguments, mesh, checked)


def replayed(closed, placed: Certifying, name: str) -> jax.stages.Lowered:
    """A captured launch (`capture`) lowered alone where its call was taken (`placed`: on its mesh, JAX's
    concrete one only where its call's trace held it so, checking variance as its call's map recorded it),
    inside a shard_map of the manual axes its program typed it over, each operand of its type there
    (`typed_map`), as the worker builds it (`report.lowered_launch`)."""
    from jax._src.interpreters import partial_eval as pe
    from jax.extend import core as jax_core

    from dew.nn.kernels.options import owned_program
    from dew.nn.programs import meshless

    # Its constants (a hook's closed-over operand) its arguments, a closed program of none (`type(closed)`).
    launch = jax_core.jaxpr_as_fun(type(closed)(pe.convert_constvars_jaxpr(closed.jaxpr), ()))
    operands = [*map(jax.typeof, closed.consts), *closed.in_avals]
    mesh = placed.mesh
    manual = frozenset(axis for aval in _avals(closed) if getattr(aval, "sharding", None) is not None
                       for axis in aval.sharding.mesh.manual_axes)

    if manual:
        typed = typed_map(launch, operands, mesh, manual, placed.checked)
        program, specs = typed.program, typed.arguments
    else:
        program = launch
        specs = [jax.ShapeDtypeStruct(
            aval.shape, aval.dtype, weak_type=aval.weak_type, sharding=NamedSharding(
                mesh, PartitionSpec() if getattr(aval, "sharding", None) is None else aval.sharding.spec))
            for aval in operands]

    def certified(*values):
        return program(*values)

    certified.__name__ = certified.__qualname__ = name

    # Trace under the caller's settings. During lowering Triton may query the architecture with
    # no active mesh, so bind the launch target even on hosts whose default backend is CPU.
    return meshless(lambda: lowered_on(owned_program(certified).trace(*specs), mesh.devices.flat[0]),
                    mesh if placed.concrete else None)


def lowered_on(traced: jax.stages.Traced, device: Device | None) -> jax.stages.Lowered:
    """`traced` lowered with `device` JAX's default where given (a certification's program, lowered for the
    device its placement names), set and put back with interrupts held
    (`dew._coordination.interrupts_let_within`): a block entered as a call, past which an interrupt lands
    before its exit is armed, would leave this thread's default device a compile-only GPU's."""
    return interrupts_let_within(contextlib.nullcontext() if device is None else jax.default_device(device),
                                 traced.lower)
