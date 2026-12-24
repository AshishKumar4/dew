"""How a row kernel's map over a mesh places its operands (`norm_swiglu`'s, `mixed_sources`'s, `gated_read`'s
and `stream_map`'s): the spec a split mesh places its first operand by (`shard_spec`), and that operand with
its trailing dimensions whole on every device and the rows each shard holds (`whole_rows`), planned from its
type alone before any operand moves (`whole_rows_plan`), which a launch is sized by before it is chosen."""

from __future__ import annotations

import math

import jax

from dew.mesh import explicit_placement, mesh_axes, whole_along_placement

from ..sharding import automatic_axes, explicit_spec, placed_on_mesh, spec_partitions, typed_mesh


def shard_spec(axes, first) -> jax.sharding.PartitionSpec | None:
    """How a split mesh places the `first` operand: as its own type states where every axis splitting it is
    explicit (`jax.typeof(first).sharding`), else as the logical `axes` the caller names, else, no axes
    named beside an automatic axis, as its type places it by its Explicit axes, each automatic one whole in
    a map (row 17873: an Explicit data split beside an Auto tensor axis); None where no mesh splits it or
    neither places it (an automatic mesh's, no axes named). Its mesh the context's, else the one `first`'s
    type places it on (`sharding.typed_mesh`, row 17924)."""
    with typed_mesh(first):
        split = automatic_axes()
        if not split:
            return None
        mesh = jax.sharding.get_abstract_mesh()
        if all(mesh.axis_types[mesh.axis_names.index(name)] == jax.sharding.AxisType.Explicit
               for name in split):
            return jax.typeof(first).sharding.spec
        if axes is not None:
            return placed_on_mesh(first, axes)
        typed = explicit_placement(jax.typeof(first))
        return None if typed is None else typed.spec


def whole_rows(first, axes, whole: int) -> tuple:
    """`(first, entries, placed)`: `first` with its last `whole` dimensions whole on every device (a row's
    features its mean square reads, a token's streams, a matrix of Sinkhorn's), the spec entries of its
    leading ones (its rows) each shard of a map holds, and its own Explicit placement (None where no Explicit
    axis splits it): `whole_rows_plan`'s placement, taken in one reshard where it moves anything."""
    typed, entries, placed = whole_rows_plan(first, axes, whole)
    target = jax.typeof(typed).sharding
    if target != jax.typeof(first).sharding:
        first = jax.sharding.reshard(first, target)
    return first, entries, placed


def whole_rows_plan(first, axes, whole: int) -> tuple:
    """`(typed, entries, placed)`, read from `first`'s type alone, no operand moved: its abstract value as
    `whole_rows` places it (`jax.ShapeDtypeStruct`), the spec entries of its leading dimensions (its rows)
    each shard of a map holds, and its own Explicit placement (None where no Explicit axis splits it), what
    a map's launch is sized by (`mixed_sources.shard_rows`) before any is chosen. An Explicit split of a
    whole dimension moves, the last first, onto the last leading dimension it divides beside the Explicit
    axes already splitting it, else gathers (`dew.mesh.whole_along_placement`). Auto axes then take the
    remaining space in logical order, one axis at a time (`sharding.placed_on_mesh`, rows 17036 and 17940).
    With no `axes` beside an Auto axis, its rows as its type places them, each Auto axis whole in a map
    (`shard_spec`, row 17873); refused (ValueError) where neither places it (an Auto mesh's, no axes
    named)."""
    lead, placed = first.ndim - whole, explicit_spec(first)
    typed = jax.ShapeDtypeStruct(first.shape, first.dtype, sharding=jax.typeof(first).sharding)
    if placed is not None:
        for axis in reversed(range(lead, first.ndim)):
            now = spec_partitions(jax.typeof(typed).sharding.spec, first.ndim)
            moving = mesh_axes(now[axis])
            if moving:
                # Prefer a destination preserving every split in the current
                # layout before making room for the Explicit axes alone.
                layout = shard_spec(axes, typed)
                held = spec_partitions(layout, first.ndim) if layout is not None else now
                onto = next((dim for spec in (held, now) for dim in reversed(range(lead))
                             if first.shape[dim] % math.prod(placed.mesh.shape[name]
                                 for name in (*mesh_axes(spec[dim]), *moving)) == 0), None)
                if (target := whole_along_placement(typed, axis, onto=onto)) is not None:
                    typed = jax.ShapeDtypeStruct(first.shape, first.dtype, sharding=target)
    spec = shard_spec(axes, typed)
    if spec is None:
        raise ValueError(f"a mesh splits a row kernel's operand {first.shape} that no named logical axes or "
                         f"explicit placement states")
    return typed, spec_partitions(spec, first.ndim)[:lead], placed
