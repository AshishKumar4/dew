"""A row operation of rows and the weights every row reads whole (a norm's scale): in an Explicit region
splitting its rows' tokens over axes its weights lie whole over (a gathered loop's passes,
`dew.nn.backbones.loop_gathering`), it runs on each device's rows in one checked map, a weight typed
`reduced` keeping its reduction there, so each call's gradient of it stays each device's partial, summed
once where it was typed (row 19914); traced for a gathered loop's reads analysis, one marked call naming its
weights (`dew.nn.derivative_kinds.RowWeights`)."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

import jax

from dew import _cache
from dew.mesh import (
    explicit_placement,
    kept_axes,
    mesh_axes,
    over_arrays,
    spec_axes,
    spec_partitions,
    sums_taken,
)

from .sharding import placed_for_map, reductions_shared, typed_mesh


def rows_weighed_first[**Arguments, Result](operation: Callable[Arguments, Result]
                                            ) -> Callable[Arguments, Result]:
    """A public row operation of rows and the weights every row reads whole (a norm's scale), its results its
    rows' (`sums_first`'s ingress otherwise): in an Explicit region splitting its rows over axes a weight lies
    whole over, one typed `reduced` over them (`rows_beside_whole`: a gathered loop's vector,
    `sharding.gathered_over`, in its passes, `dew.nn.backbones.loop_gathering`), it runs on each device's rows
    (`on_own_rows`), every implementation it chooses, kernel and XLA program alike, inside one checked map
    over those axes, the weight keeping its reduction there, so each call's gradient of it stays each
    device's partial, summed once where it was typed, not once a call: a loop's every pass all-reduced each
    norm's scale (row 19914). Elsewhere it runs as XLA places it. Traced for a gathered loop's reads
    analysis (`_cache.READS_TRACED`), it is one marked call naming its weights (`weights_marked`), whose
    reads the analysis takes as mixing nothing."""
    @functools.wraps(operation)
    def taken(*args: Arguments.args, **kwargs: Arguments.kwargs) -> Result:
        args, kwargs = sums_taken((args, kwargs))
        if _cache.READS_TRACED.value:
            return weights_marked(operation, args, kwargs)
        tokens = rows_beside_whole((args, kwargs))
        if tokens is not None:
            return on_own_rows(operation, tokens, args, kwargs)
        args, kwargs = reductions_shared((args, kwargs))
        return operation(*args, **kwargs)

    return taken


def weights_marked[Result](operation: Callable[..., Result], args: tuple, kwargs: dict) -> Result:
    """`operation(*args, **kwargs)` as one marked call over its arrays (`derivatives.marked`), its weights
    named (`derivative_kinds.RowWeights`): each array of fewer dimensions than its first, a row's, that every
    row of it reads whole (its shape the rows' trailing one), as `rows_beside_whole` finds them placed."""
    from dew.nn import derivatives
    from dew.nn.derivative_kinds import RowWeights

    call, arrays = over_arrays(operation, args, kwargs)
    return derivatives.marked(RowWeights(tuple(sorted(_row_weights(arrays)))), call)(*arrays)


def _row_weights(arrays: Sequence[jax.Array]) -> frozenset[int]:
    """The positions of a row operation's weights among its `arrays`: each of fewer dimensions than its first,
    a row's, that every row reads whole, its shape the rows' trailing one (a norm's scale)."""
    rows = arrays[0].shape
    return frozenset(position for position, array in enumerate(arrays)
                     if 0 < array.ndim < len(rows) and array.shape == rows[-array.ndim:])


def rows_beside_whole(tree) -> jax.sharding.PartitionSpec | None:
    """Where a row operation's row operands (`tree`'s arrays but its weights, `_row_weights`) split their
    tokens over Explicit axes, alike on each (their leading dimensions before the last of the one of fewest),
    its weights whole over those axes, one typed `reduced` over one of them (a gathered loop's vector, its
    gradient to keep each device's partial), and no array splitting another dimension over one: that
    placement of the tokens, which `on_own_rows` maps; None otherwise, the operation run as XLA places it
    (no weight reduced there: its map would reduce each call's gradient as XLA's program does)."""
    arrays = [leaf for leaf in jax.tree.leaves(tree) if isinstance(leaf, jax.Array) and leaf.ndim]
    weights = _row_weights(arrays) if arrays else frozenset()
    rows = [array for position, array in enumerate(arrays) if position not in weights]
    if not weights or not rows:
        return None
    tokens = min(array.ndim for array in rows) - 1

    def parts(array: jax.Array) -> tuple:
        placed = explicit_placement(jax.typeof(array))
        return (None,) * array.ndim if placed is None else spec_partitions(placed.spec, array.ndim)

    leading = {tuple(map(mesh_axes, parts(array)[:tokens])) for array in rows}
    axes = frozenset(axis for entry in next(iter(leading)) for axis in entry)
    reduced = frozenset().union(*(placed.spec.reduced for position, array in enumerate(arrays)
                                  if position in weights
                                  and (placed := explicit_placement(jax.typeof(array))) is not None))
    if len(leading) != 1 or not axes & reduced or any(
            axes & set(mesh_axes(entry)) for position, array in enumerate(arrays)
            for entry in parts(array)[0 if position in weights else tokens:]):
        return None
    return jax.sharding.PartitionSpec(*(entry or None for entry in next(iter(leading))))


def on_own_rows[Result](operation: Callable[..., Result], tokens: jax.sharding.PartitionSpec, args: tuple,
                        kwargs: dict) -> Result:
    """`operation(*args, **kwargs)` on each device's rows: in a checked map over the axes `tokens` places a
    row operation's tokens on (`rows_beside_whole`), each array as its type places it over them, its
    reduction over them kept (a weight typed `reduced`, read whole, its gradient each device's partial, as
    JAX's checked map types it), the rest as given; its results' tokens placed as `tokens`; on the context's
    mesh, else its rows' (`sharding.typed_mesh`). A weight reduced over some of those axes is reduced over
    every one first, its gradient summed over the others at the call; in the map it is cast to each device's
    own (`jax.lax.pcast` to varying, whose transpose leaves the gradient unreduced), so every implementation
    reads it as any value its rows' arithmetic meets (`1 + w`, a kernel's operands made to vary alike)."""
    axes = frozenset(spec_axes(tokens))
    call, arrays = over_arrays(operation, args, kwargs)

    def reduced(array: jax.Array) -> jax.Array:
        placed = explicit_placement(jax.typeof(array))
        if placed is None or not placed.spec.reduced & axes or axes <= placed.spec.reduced:
            return array
        return jax.sharding.reshard(array, jax.sharding.NamedSharding(
            placed.mesh, placed.spec.update(reduced=placed.spec.reduced | axes)))

    arrays = list(map(reduced, arrays))

    def spec(array: jax.Array) -> jax.sharding.PartitionSpec:
        placed = explicit_placement(jax.typeof(array))
        if placed is None:
            return jax.sharding.PartitionSpec()
        return kept_axes(placed.spec, axes.__contains__).update(reduced=placed.spec.reduced & axes,
                                                                unreduced=frozenset())

    specs = tuple(map(spec, arrays))

    def owned(*held: jax.Array) -> Result:
        return call(*(jax.lax.pcast(array, tuple(sorted(each.reduced)), to="varying") if each.reduced
                      else array for array, each in zip(held, specs, strict=True)))

    # On the context's mesh, else the one its rows' type places them on, as a kernel's map runs.
    with typed_mesh(arrays[0]):
        return jax.shard_map(owned, in_specs=specs, out_specs=tokens, axis_names=set(axes))(
            *placed_for_map(specs, tuple(arrays), axes))
