"""Shared compile-gate helpers for recurrence resource and forked-gate ladders.

Intermediate ladder rungs that only adjust spilling launches' producer, residency or key caps keep every
other launch's kernel unchanged (`template.Mosaic.emitted`). `probed_case` isolates only the spilling
launches' native Pallas equations so intermediate rungs lower, compile and disassemble only those kernels
through `kernel_compile.compile_mosaic_kernels` (reusing `compile_evidence`). Callers always verify the
settled configuration with a full-program compile before asserting gate checks."""

from collections.abc import Iterable, Set

import jax

from dew.nn import programs
from dew.nn.kernels.templates import assembled


def probed_case(case, target: str, owners: Set[str]):
    """A `KernelCase` running only `case`'s native Pallas equations whose kernel names belong to `owners`,
    or None where `case` is sharded or tracing yields none or a non-array invar."""
    if getattr(case, "expected", None) is not None:
        return None
    from fla_gdn_support import KernelCase
    from jax._src import core as jax_core
    from jax._src.pallas import mpmd
    from kernel_compile import _device, compiling_for

    fn, args = case.call()
    mesh = _device(target)
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    placed = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=replicated)
        if isinstance(leaf, jax.ShapeDtypeStruct) else leaf, args)
    with compiling_for(target, mesh):
        closed = jax.jit(fn).trace(*placed).jaxpr
    matched = []

    def walk(jaxpr) -> None:
        for eqn in jaxpr.eqns:
            if programs.opaque(eqn):
                meshes = eqn.params.get("meshes") if eqn.primitive is mpmd.mpmd_map_p else None
                name = meshes[0].kernel_name if meshes else eqn.params.get("name")
                if isinstance(name, str) and assembled.kernel_of(name)[0] in owners:
                    matched.append((eqn, name))
                continue
            for inner in programs.bodies(eqn):
                walk(inner.jaxpr if hasattr(inner, "jaxpr") else inner)

    walk(closed.jaxpr if hasattr(closed, "jaxpr") else closed)
    if not matched:
        return None
    specs: list[jax.ShapeDtypeStruct] = []
    groups = []
    for eqn, name in matched:
        slots = []
        for var in eqn.invars:
            if isinstance(var, jax_core.Literal):
                slots.append((False, var.val))
            elif isinstance(var.aval, jax_core.ShapedArray):
                slots.append((True, len(specs)))
                specs.append(jax.ShapeDtypeStruct(var.aval.shape, var.aval.dtype,
                                                  weak_type=var.aval.weak_type))
            else:
                return None
        groups.append((eqn, name, slots))

    def call():
        def probe(*operands):
            results = []
            for eqn, name, slots in groups:
                given = [operands[value] if dynamic else value for dynamic, value in slots]
                with jax.named_scope(name):
                    results.append(eqn.primitive.bind(*given, **eqn.params))
            return tuple(results)

        return probe, tuple(specs)

    return KernelCase(case.name, call, required=case.required)


def renamed_records(found: Iterable[dict], label: str) -> list[dict]:
    """Shallow copy of `compile_mosaic_kernels` records relabelled to `label`."""
    return [{**record, "name": label,
             "builds": {key: {**other, "name": f"{label} under {key}"}
                        for key, other in record.get("builds", {}).items()}}
            for record in found]
