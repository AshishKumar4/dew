"""Batch-dimension folding for `gemm._gemm` and `gemm._gemm_t` via `jax.custom_batching.custom_vmap`
(kernel-templates.md Appendix C, row 6104):
- `[B, M, K] @ [K, N]` folds into one dense product of `[B * M, K] @ [K, N]` rows.
- `[B, M, K] @ [B, K, N]` (or `[M, K] @ [B, K, N]`) folds into one grouped product with `group_sizes=[M] * B`.
- Unfoldable cases preserve named batched dispatch (`cutlass`, `xla`), raise `selection.KernelRefused` when a
  non-batchable Pallas kernel (`mosaic`) is explicitly forced, and vmap `portable_fn` under auto."""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import tuning, xla_products


def _with_committed(fn: Callable, *operands):
    """Resolve concrete committed placement before `custom_vmap` traces operands into an abstract jaxpr."""
    with xla_products.committed_context(operands):
        return fn(*operands)


def _broadcast_rows(array: jax.Array, axis_size: int, rows_each: int, is_batched: bool) -> jax.Array:
    """Fold a `[B, M, ...]` or `[M, ...]` row-leading array into `[B * M, ...]`."""
    if is_batched:
        return array.reshape(axis_size * rows_each, *array.shape[2:])
    expanded = jnp.broadcast_to(array[None], (axis_size, *array.shape))
    return expanded.reshape(axis_size * rows_each, *array.shape[1:])


def _folded_hook(hook: Callable | None, arrays: tuple, axes_of: tuple, batched: tuple, axis_size: int,
                 rows_each: int) -> tuple | None:
    """`hook`'s sides as a launch folding `axis_size` calls of `rows_each` rows each into one takes them,
    where the hook may be called at the folded rows: none, or one its maker declares row- and column-local
    (`ColumnLocal(rows_local=True)`), which reads no extent and computes each row from that row alone (row
    15226), each side of the call's own rows, folding its calls' rows together. None where the call cannot
    fold so: another hook (called only at each call's own signature, so the call runs unfolded), a side of
    no rows (a folded grouped launch would hand it back spread across a tile), of the groups', or whose rows
    are not the call's (a row of one, broadcast)."""
    from .hooks import ColumnLocal

    if hook is None:
        return arrays
    source = hook.source if isinstance(hook, tuning.Prepared) else hook
    if not (isinstance(source, ColumnLocal) and source.rows_local):
        return None
    folded = []
    for array, axes, mapped in zip(arrays, axes_of, batched, strict=True):
        if 'groups' in axes:
            return None
        if 'rows' not in axes:
            return None
        at = axes.index('rows')
        if array.shape[at + int(bool(mapped))] != rows_each:
            return None
        each = array if mapped else jnp.broadcast_to(array, (axis_size, *array.shape))
        beside = jnp.moveaxis(each, 0, at)
        folded.append(beside.reshape(*beside.shape[:at], axis_size * rows_each, *beside.shape[at + 2:]))
    return tuple(folded)


def _unfolded_vmap(dispatch_fn: Callable, portable_fn: Callable, in_batched, args: tuple, *,
                   element_fn: Callable | None = None, named: bool = False, dense: bool = True):
    """Execute an unfoldable vmapped GEMM preserving named dispatch:
    - Named `xla` runs through `dispatch_fn` so route selection stays active (raising `KernelRefused` when
      the named route refuses the call).
    - Non-batchable forced kernels (`mosaic`) run the named kernel once a batch
      element (`lax.map` of `element_fn`, the batched call itself where given, so an enclosing vmap batches
      each element's call by this rule again: a nested vmap over a side alone), as the unmapped calls run,
      never silently XLA's; a call whose route was selected for it (`named`) likewise, its route kept
      before any kernel the context names (as `grouped_matmul.launched` ranks them), and a grouped call
      (not `dense`), whose ragged dot JAX does not batch over one operand alone.
    - Auto selection (`forced is None`) maps `portable_fn` cleanly."""
    from dew.nn.kernels import generation, selection

    in_axes = jax.tree.map(lambda batched: 0 if batched else None, tuple(in_batched))
    chosen = selection.forced(generation.Choice.GROUPED_MATMUL)
    batchable = dense and not named and chosen == 'xla'
    if batchable:
        mapped = jax.vmap(dispatch_fn, in_axes=in_axes)(*args)
    elif chosen is not None or named or not dense:
        leaves, structure = jax.tree.flatten(args)
        mapped_along = jax.tree.leaves(tuple(in_batched))
        mapped_leaves = [leaf for leaf, mapped in zip(leaves, mapped_along, strict=True) if mapped]
        # The arrays read whole by every element, operands of the map where it is a device's own.
        fixed = [leaf for leaf, mapped in zip(leaves, mapped_along, strict=True)
                 if not mapped and isinstance(leaf, jax.Array)]

        def one(sliced, whole):
            taken, kept = iter(sliced), iter(whole)
            each = [next(taken) if mapped else next(kept) if isinstance(leaf, jax.Array) else leaf
                    for leaf, mapped in zip(leaves, mapped_along, strict=True)]
            return (element_fn or dispatch_fn)(*jax.tree.unflatten(structure, each))

        mapped = _each_element(one, mapped_leaves, fixed)
    else:
        mapped = jax.vmap(portable_fn, in_axes=in_axes)(*args)
    return mapped, jax.tree.map(lambda _: True, mapped)


def _each_element(one: Callable, mapped: list, fixed: list):
    """`one` of each element along `mapped`'s leading axis and the `fixed` arrays every element reads
    (`lax.map`): where an Explicit mesh axis splits that axis, each device maps the elements it holds
    (`manual_map`, the fixed arrays whole on each), as no scan runs over a split axis; its outputs split as
    the elements were."""
    from jax.sharding import PartitionSpec as P

    from dew.mesh import explicit_placement
    from dew.nn.sharding import manual_map

    placed = explicit_placement(jax.typeof(mapped[0]))
    split = None if placed is None or not len(placed.spec) else placed.spec[0]
    if split is None:
        return jax.lax.map(lambda sliced: one(sliced, fixed), mapped)
    local = manual_map(lambda sliced, whole: jax.lax.map(lambda each: one(each, whole), sliced),
                       ([P(split)] * len(mapped), [P()] * len(fixed)), P(split))
    return local(mapped, fixed)


def batched_gemm(dispatch_fn: Callable, run_gemm: Callable, portable_fn: Callable, *, dense: bool,
                 hooks: tuple = (None, (), None, ()), named: bool = False,
                 required: bool = False) -> Callable:
    """Wrap `_gemm`'s dispatched call with `custom_vmap` so a dense `vmap` folds into one dense or grouped
    GEMM launch (row 6104) where its `hooks` (prologue and its sides' axes, epilogue and its sides' axes) may
    be called at the folded rows (`_folded_hook`); any other runs unfolded, its hooks at each call's own
    signature (row 15226), as does a call whose route was selected for it (`named`), which keeps that route
    (`_unfolded_vmap`)."""
    def called(*args):
        # Imported where it is read: a dense layer's import loads no launch body (Mosaic GPU's among them).
        from dew.nn import derivatives

        # Its body traced with the call's settled arrays settled again (`derivatives.settled_through`):
        # `custom_vmap` traces it with fresh tracers of them.
        settled = derivatives.settled_through(dispatch_fn, args)
        return _with_committed(_vmapped_gemm(settled, run_gemm, portable_fn, dense=dense, hooks=hooks,
                                             named=named, required=required), *args)

    return called


def _vmapped_gemm(dispatch_fn: Callable, run_gemm: Callable, portable_fn: Callable, *, dense: bool,
                  hooks: tuple, named: bool, required: bool) -> Callable:
    """`batched_gemm`'s `custom_vmap` of `dispatch_fn` and its batching rule."""
    prologue, prologue_axes, epilogue, epilogue_axes = hooks
    @jax.custom_batching.custom_vmap
    def dispatched(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                   beside):
        return dispatch_fn(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather,
                           scatter, beside)

    @dispatched.def_vmap
    def vmap_rule(axis_size: int, in_batched, lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays,
                  paired, first, gather, scatter, beside):
        args = (lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                beside)
        if not any(jax.tree.leaves(in_batched)):
            plain_out = dispatch_fn(*args)
            return plain_out, jax.tree.map(lambda _: False, plain_out)
        lhs_b, rhs_b, sizes_b, pro_b, epi_b, *_ = in_batched
        from dew.nn.kernels import generation, selection

        forced_xla = selection.forced(generation.Choice.GROUPED_MATMUL) == 'xla'
        if (dense and not sizes_b and not named and paired is None and first is None and gather is None
                and scatter is None and not beside and not (rhs_b and forced_xla)):
            rows_each = lhs.shape[1] if lhs_b else lhs.shape[0]
            fold = functools.partial(_folded_hook, axis_size=axis_size, rows_each=rows_each)
            before = fold(prologue, prologue_arrays, prologue_axes, tuple(pro_b))
            after = fold(epilogue, epilogue_arrays, epilogue_axes, tuple(epi_b))
            if before is not None and after is not None:
                lhs_flat = _broadcast_rows(lhs, axis_size, rows_each, bool(lhs_b))
                if rhs_b:
                    rhs_in, sizes_in = rhs[:, 0], np.full((axis_size,), rows_each, np.int32)
                else:
                    rhs_in, sizes_in = rhs, jnp.asarray([axis_size * rows_each], jnp.int32)
                flat_out = run_gemm(lhs_flat, rhs_in, sizes_in, before, after, dense=not rhs_b)
                batched_out = jax.tree.map(lambda y: y.reshape(axis_size, rows_each, *y.shape[1:]), flat_out)
                return batched_out, jax.tree.map(lambda _: True, batched_out)
        return _unfolded_vmap(dispatch_fn, portable_fn, in_batched, args, element_fn=dispatched,
                              named=named or required, dense=dense)

    return dispatched


def _folded_sides(arrays: tuple, axes_of: tuple, mapped: tuple) -> tuple[tuple, tuple]:
    """A vmapped dense kernel gradient's epilogue's side operands as the grouped launch its fold runs takes
    them (`batched_gemm_t`): each a mapped matrix's (`mapped`, its batch axis leading) on the folded
    gradient's groups, its axes led by 'groups' (its own one group, where it states it, its batch's), which
    its launch reads at each tile's one group (`Hooks.group_tiles`), so its hook takes it at the rank the
    matrix's own call hands it (a column a column, row 17738); each shared one whole, as it is."""
    folded, laid = [], []
    for array, axes, held in zip(arrays, axes_of, mapped, strict=True):
        if held and 'groups' in axes:
            array = array.reshape(-1, *array.shape[2:])
        folded.append(array)
        laid.append(('groups', *axes) if held and 'groups' not in axes else tuple(axes))
    return tuple(folded), tuple(laid)


def batched_gemm_t(dispatch_fn: Callable, run_gemm_t: Callable, portable_fn: Callable, *, dense: bool,
                   prologue: tuple = (None, ()), epilogue_axes: tuple = (),
                   required: bool = False) -> Callable:
    """Wrap `_gemm_t`'s dispatched call with `custom_vmap` so vmapped dense kernel gradients fold into one
    grouped `gemm_t` launch (row 6104) where its `prologue` (and its sides' axes) may be called at the
    folded rows (`_folded_hook`, `batched_gemm`'s rule), its epilogue's sides (`epilogue_axes`) folded too:
    one a mapped matrix's each group's, one shared whole (`_folded_sides`, row 17738); unfolded otherwise."""
    hook, hook_axes = prologue
    @jax.custom_batching.custom_vmap
    def dispatched(lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays):
        return dispatch_fn(lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays)

    @dispatched.def_vmap
    def vmap_rule(axis_size: int, in_batched, lhs, rhs, group_sizes, prologue_arrays, tables,
                  epilogue_arrays):
        args = (lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays)
        if not any(jax.tree.leaves(in_batched)):
            return dispatch_fn(*args), False
        lhs_b, rhs_b, sizes_b, pro_b, _, epilogue_b = in_batched
        from dew.nn.kernels import generation, selection

        forced_xla = selection.forced(generation.Choice.GROUPED_MATMUL) == 'xla'
        if dense and not sizes_b and all(table is None for table in tables) and not forced_xla:
            rows_each = lhs.shape[1] if lhs_b else lhs.shape[0]
            before = _folded_hook(hook, prologue_arrays, hook_axes, tuple(pro_b), axis_size, rows_each)
            if before is not None:
                lhs_flat = _broadcast_rows(lhs, axis_size, rows_each, bool(lhs_b))
                rhs_flat = _broadcast_rows(rhs, axis_size, rows_each, bool(rhs_b))
                sizes_in = np.full((axis_size,), rows_each, np.int32)
                after = _folded_sides(epilogue_arrays, epilogue_axes, tuple(epilogue_b))
                return run_gemm_t(lhs_flat, rhs_flat, sizes_in, before, after,
                                  dense=False)[:, None, :, :], True
        return _unfolded_vmap(dispatch_fn, portable_fn, in_batched, args, element_fn=dispatched,
                              named=required, dense=dense)

    return lambda *args: _with_committed(dispatched, *args)
