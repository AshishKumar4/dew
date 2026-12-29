"""How a row kernel's map over a mesh places its operands (`norm_swiglu`'s, `mixed_sources`'s and
`gated_read`'s): the spec a split mesh places its first operand by (`shard_spec`), and that operand with
its trailing dimensions whole on every device and the rows each shard holds (`whole_rows`), planned from its
type alone before any operand moves (`whole_rows_plan`), which a launch is sized by before it is chosen."""

from __future__ import annotations

import math

import jax

from dew.mesh import explicit_placement, mesh_axes, whole_along_placement
from dew.nn.sharding import (
    explicit_spec,
    merged_partitions,
    placed_on_mesh,
    spec_partitions,
    split_axes,
    typed_mesh,
)

type PeerOperand = tuple[jax.Array | jax.ShapeDtypeStruct | None, int]


def mesh_anchor(*operands):
    """First non-None operand carrying an Explicit mesh placement, else `operands[0]`."""
    return next((op for op in operands if op is not None and explicit_spec(op) is not None), operands[0])


def _joint_explicit(first, peers: tuple[PeerOperand, ...]) -> jax.sharding.NamedSharding | None:
    """Compatible joint Explicit `NamedSharding` of `first` and tokenwise `(operand, offset)` peers:
    dimensions replicated on `first` inherit compatible Explicit splits from peers (`swiglu(repl_gate,
    seq_up)` -> `seq_up`'s spec; `memory_blend(seq_lanes, ..., repl_total)` -> `lanes`'s row spec), while
    conflicting splits on one dimension or duplicate axes across dimensions stay replicated (`None`)."""
    mesh = jax.sharding.get_abstract_mesh()
    explicit = set(mesh.explicit_axes)
    if not explicit:
        return None
    ndim = first.ndim
    all_entries: list[tuple[tuple[str, ...], ...]] = []
    any_explicit = False
    for op, offset in ((first, 0), *peers):
        if op is None:
            continue
        placed = explicit_placement(jax.typeof(op))
        if placed is None:
            all_entries.append(((),) * ndim)
            continue
        raw = spec_partitions(placed.spec, op.ndim)
        row_part = raw[offset:offset + ndim]
        aligned = tuple(
            tuple(axis for axis in mesh_axes(entry) if axis in explicit)
            if (offset + dim < op.ndim and op.shape[offset + dim] == first.shape[dim]) else ()
            for dim, entry in enumerate((*row_part, *(None,) * ndim)[:ndim])
        )
        any_explicit = any_explicit or any(aligned)
        all_entries.append(aligned)
    if not any_explicit:
        return None
    return jax.sharding.NamedSharding(mesh, merged_partitions(all_entries))


def shard_spec(axes, first, *others,
               peers: tuple[PeerOperand, ...] = ()) -> jax.sharding.PartitionSpec | None:
    """How a split mesh places the `first` operand when any of `(first, *others)` requires a per-shard map
    (`split_axes`), inheriting compatible Explicit row placements from tokenwise `peers` so a replicated
    primary operand never vetoes a secondary operand's split."""
    with typed_mesh(mesh_anchor(first, *others)):
        split = split_axes(first, *others)
        if not split:
            return None
        joint = _joint_explicit(first, peers) if peers else None
        source = (first if joint is None
                  else jax.ShapeDtypeStruct(first.shape, first.dtype, sharding=joint))
        mesh = jax.sharding.get_abstract_mesh()
        if all(mesh.axis_types[mesh.axis_names.index(name)] == jax.sharding.AxisType.Explicit
               for name in split):
            return jax.typeof(source).sharding.spec
        if axes is not None:
            return placed_on_mesh(source, axes)
        typed = explicit_placement(jax.typeof(source))
        return None if typed is None else typed.spec


def whole_rows(first, axes, whole: int, *others, peers: tuple[PeerOperand, ...] = ()) -> tuple:
    """`(first, entries, placed)`: `first` with its last `whole` dimensions whole on every device and its
    leading rows placed jointly with tokenwise `peers`, the spec entries of its leading ones each shard of a
    map holds, and its joint Explicit output placement."""
    typed, entries, placed = whole_rows_plan(first, axes, whole, *others, peers=peers)
    target = jax.typeof(typed).sharding
    if target != jax.typeof(first).sharding:
        first = jax.sharding.reshard(first, target)
    return first, entries, placed


def whole_rows_plan(first, axes, whole: int, *others, peers: tuple[PeerOperand, ...] = ()) -> tuple:
    """`(typed, entries, placed)`, read from `first` and tokenwise `peers` without moving operands: computes
    the joint Explicit placement across `(first, *peers)`, moves or gathers any whole-dimension Explicit split
    into leading row dims, and keeps any gathered or secondary unit Explicit axis in `carried` so replicated
    rows remain planned for `manual_map`."""
    lead = first.ndim - whole
    carried = (first, *others)
    with typed_mesh(mesh_anchor(*carried)):
        joint = _joint_explicit(first, peers) if peers else explicit_spec(first)
    placed = joint
    typed = jax.ShapeDtypeStruct(first.shape, first.dtype,
                                 sharding=jax.typeof(first).sharding if joint is None else joint)
    if placed is not None:
        for axis in reversed(range(lead, first.ndim)):
            now = spec_partitions(jax.typeof(typed).sharding.spec, first.ndim)
            moving = mesh_axes(now[axis])
            if moving:
                layout = shard_spec(axes, typed, *carried)
                held = spec_partitions(layout, first.ndim) if layout is not None else now
                onto = next((dim for spec in (held, now) for dim in reversed(range(lead))
                             if first.shape[dim] % math.prod(placed.mesh.shape[name]
                                 for name in (*mesh_axes(spec[dim]), *moving)) == 0), None)
                if (target := whole_along_placement(typed, axis, onto=onto)) is not None:
                    typed = jax.ShapeDtypeStruct(first.shape, first.dtype, sharding=target)
    spec = shard_spec(axes, typed, *carried)
    if spec is None:
        raise ValueError(f"a mesh splits a row kernel's operand {first.shape} that no named logical axes or "
                         f"explicit placement states")
    return typed, spec_partitions(spec, first.ndim)[:lead], placed
