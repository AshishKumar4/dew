"""Batch-dimension folding for `gemm._gemm` and `gemm._gemm_t` via `jax.custom_batching.custom_vmap`
(kernel-templates.md Appendix C, row 6104):
- `[B, M, K] @ [K, N]` folds into one dense product of `[B * M, K] @ [K, N]` rows.
- `[B, M, K] @ [B, K, N]` (or `[M, K] @ [B, K, N]`) folds into one grouped product with `group_sizes=[M] * B`.
- Unfoldable cases preserve named batched dispatch (`cutlass`, `xla`), raise `selection.KernelRefused` when a
  non-batchable Pallas kernel (`mosaic`) is explicitly forced, and vmap `portable_fn` under auto."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import tuning, xla_products
from dew.nn.kernels._gemm.hooks import LogicalTraced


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


@dataclasses.dataclass(frozen=True)
class _FoldedLogicalHook(LogicalTraced):
    """Evaluates a `ColumnLocal(rows_local=True)` hook over a batch-folded `[B * M, N]` product while
    preserving its logical `(M, N)` domain both on XLA (`jax.vmap` over `B`) and inside Rime's element
    program tracer (`logical_trace`), so lifted closures (`_LiftedCall`) and mapped non-row sides folded
    onto `'groups'` never replay fixed-shape broadcasts against flattened rows."""

    inner: Callable
    axis_size: int
    rows_each: int
    expanded: tuple[bool, ...]
    folded_axes: tuple[tuple, ...]
    lanes: int

    def logical_trace(
        self, tile: tuple[int, ...], side_tiles: list
    ) -> tuple[Callable, tuple[int, ...], list]:
        logical_tile = (self.rows_each, *tile[1:]) if tile else tile
        logical_sides = []
        for st, exp, ax in zip(side_tiles, self.expanded, self.folded_axes, strict=True):
            if exp and isinstance(st, jax.ShapeDtypeStruct) and st.ndim > 0:
                logical_sides.append(jax.ShapeDtypeStruct(st.shape[1:], st.dtype))
            elif not exp and 'rows' in ax and isinstance(st, jax.ShapeDtypeStruct):
                at = ax.index('rows')
                shape = (*st.shape[:at], self.rows_each, *st.shape[at + 1:])
                logical_sides.append(jax.ShapeDtypeStruct(shape, st.dtype))
            else:
                logical_sides.append(st)
        return self.inner, logical_tile, logical_sides

    def __call__(self, *flat_args):
        b, m = self.axis_size, self.rows_each
        batched_lanes = tuple(a.reshape(b, m, *a.shape[1:]) for a in flat_args[:self.lanes])
        batched_sides = []
        side_in_axes = []
        for s, exp, ax in zip(flat_args[self.lanes:], self.expanded, self.folded_axes, strict=True):
            if exp:
                # `sides.rows` repeats each group's slice `m` times along axis 0; recover `(b, ...)`.
                batched_sides.append(s.reshape(b, m, *s.shape[1:])[:, 0])
                side_in_axes.append(0)
            elif 'rows' in ax:
                at = ax.index('rows')
                split = s.reshape(*s.shape[:at], b, m, *s.shape[at + 1:])
                batched_sides.append(jnp.moveaxis(split, at, 0))
                side_in_axes.append(0)
            else:
                batched_sides.append(s)
                side_in_axes.append(None)
        out = jax.vmap(self.inner, in_axes=(0,) * self.lanes + tuple(side_in_axes))(
            *batched_lanes, *batched_sides
        )
        return jax.tree.map(lambda leaf: leaf.reshape(b * m, *leaf.shape[2:]), out)


def _wrap_folded_domain(hook: Callable, expanded: tuple[bool, ...], folded_axes: tuple[tuple, ...],
                        axis_size: int, rows_each: int, lanes: int) -> Callable | None:
    """Wrap a `ColumnLocal(rows_local=True)` hook in `_FoldedLogicalHook` so mapped non-row sides folded
    onto `'groups'` and lifted captures (`_LiftedCall`) keep their logical `(rows_each, ...)` domain on both
    XLA and Rime. Hooks declaring non-None `out_forms` (e.g. `SUMMED`) stay unfolded."""
    from .hooks import ColumnLocal, StatedEpilogue, StatedPrologue, stated_forms

    if any(form is not None for form in (stated_forms(hook) or ())):
        return None
    inner = hook.source if isinstance(hook, tuning.Prepared) else hook
    stated = inner if isinstance(inner, (StatedEpilogue, StatedPrologue)) else None
    col_local = stated.fn if stated is not None else inner
    if not (isinstance(col_local, ColumnLocal) and col_local.rows_local):
        return None
    folded = _FoldedLogicalHook(col_local.hook, axis_size, rows_each, expanded, folded_axes, lanes)
    wrapped = ColumnLocal(folded, rows_local=True, unit=col_local.unit)
    return dataclasses.replace(stated, fn=wrapped) if stated is not None else wrapped


def _folded_hook(hook: Callable | None, arrays: tuple, axes_of: tuple, batched: tuple, axis_size: int,
                 rows_each: int, *, grouped: bool = False,
                 lanes: int = 1) -> tuple[Callable | None, tuple, tuple] | None:
    """`hook`'s folded callable, sides and axes as a launch folding `axis_size` calls of `rows_each` rows
    each into one takes them, where the hook may be called at the folded rows: none, or one its maker
    declares row- and column-local (`ColumnLocal(rows_local=True)`). Unbatched column-only sides stay
    shared; mapped non-row sides fold onto `'groups'` when `grouped` (`rhs` is batched), keeping all
    original dimensions and wrapping the hook row-by-row to preserve each side's original rank."""
    from dew.nn.kernels.axes import RUNS, is_whole, run_of

    from .hooks import ColumnLocal, StatedEpilogue, StatedPrologue

    if hook is None:
        return None, arrays, axes_of
    source = hook.source if isinstance(hook, tuning.Prepared) else hook
    if isinstance(source, (StatedEpilogue, StatedPrologue)):
        source = source.fn
    if not (isinstance(source, ColumnLocal) and source.rows_local):
        return None
    folded, folded_axes, expanded = [], [], []
    for array, axes, mapped in zip(arrays, axes_of, batched, strict=True):
        if 'groups' in axes:
            return None
        if 'rows' not in axes:
            if mapped:
                if not grouped:
                    return None
                folded.append(array)
                folded_axes.append(('groups', *axes))
                expanded.append(True)
                continue
            folded.append(array)
            folded_axes.append(tuple(axes))
            expanded.append(False)
            continue
        at = axes.index('rows')
        if array.shape[at + int(bool(mapped))] != rows_each:
            return None
        each = array if mapped else jnp.broadcast_to(array, (axis_size, *array.shape))
        beside = jnp.moveaxis(each, 0, at)
        folded.append(beside.reshape(*beside.shape[:at], axis_size * rows_each, *beside.shape[at + 2:]))
        folded_axes.append(tuple(axes))
        expanded.append(False)
    folded_ax_tuple = tuple(folded_axes)
    from dew._rime.hooks import _LiftedCall

    needs_logical = any(expanded) or isinstance(source.hook, (_LiftedCall, _FoldedLogicalHook))
    if needs_logical:
        if any(axis == RUNS or run_of(axis) is not None or is_whole(axis)
               for ax in folded_ax_tuple for axis in ax):
            return None
        wrapped = _wrap_folded_domain(hook, tuple(expanded), folded_ax_tuple, axis_size, rows_each, lanes)
        if wrapped is None:
            return None
        return wrapped, tuple(folded), folded_ax_tuple
    return hook, tuple(folded), folded_ax_tuple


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


def _unfold_output(y: jax.Array, form, axis_size: int, rows_each: int) -> jax.Array:
    """Restore the batch axis of a folded GEMM output according to its declared form."""
    from . import quantized

    if form is not None and quantized._form(form).transposed:
        return jnp.moveaxis(y.reshape(*y.shape[:-1], axis_size, rows_each), -2, 0)
    return y.reshape(axis_size, rows_each, *y.shape[1:])


def batched_gemm(dispatch_fn: Callable, run_gemm: Callable, portable_fn: Callable, *, dense: bool,
                 hooks: tuple = (None, (), None, ()), named: bool = False,
                 required: bool = False, native_batched: Callable | None = None,
                 out_forms: tuple | None = None) -> Callable:
    """Wrap `_gemm`'s dispatched call with `custom_vmap` so a dense `vmap` runs native `rime.batched_gemm`
    (`native_batched`) or folds into one dense or grouped GEMM launch (row 6104) where its `hooks` (prologue
    and its sides' axes, epilogue and its sides' axes) may be called at the folded rows (`_folded_hook`); any
    other runs unfolded, its hooks at each call's own signature (row 15226), as does a call whose route was
    selected for it (`named`), which keeps that route (`_unfolded_vmap`)."""
    from dew.nn.kernels import grouped_matmul

    @grouped_matmul.GROUPED.bound
    def called(*args):
        return _with_committed(_vmapped_gemm(dispatch_fn, run_gemm, portable_fn, dense=dense, hooks=hooks,
                                             named=named, required=required,
                                             native_batched=native_batched, out_forms=out_forms), *args)

    return called


def _vmapped_gemm(dispatch_fn: Callable, run_gemm: Callable, portable_fn: Callable, *, dense: bool,
                  hooks: tuple, named: bool, required: bool,
                  native_batched: Callable | None = None, out_forms: tuple | None = None) -> Callable:
    """`batched_gemm`'s `custom_vmap` of `dispatch_fn` and its batching rule."""
    from dew.nn.kernels import grouped_matmul

    prologue, prologue_axes, epilogue, epilogue_axes = hooks
    @jax.custom_batching.custom_vmap
    @grouped_matmul.GROUPED.bound
    def dispatched(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                   beside):
        return dispatch_fn(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather,
                           scatter, beside)

    @dispatched.def_vmap
    @grouped_matmul.GROUPED.bound
    def vmap_rule(axis_size: int, in_batched, lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays,
                  paired, first, gather, scatter, beside):
        args = (lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                beside)
        if not any(jax.tree.leaves(in_batched)):
            plain_out = dispatch_fn(*args)
            return plain_out, jax.tree.map(lambda _: False, plain_out)
        lhs_b, rhs_b, sizes_b, pro_b, epi_b, paired_b, *_ = in_batched
        from dew.nn.kernels import generation, selection

        portable_only = selection.forced(generation.Choice.GROUPED_MATMUL) == 'xla' or generation.draws()
        batched_w = bool(rhs_b) or (paired is not None and bool(paired_b))
        if (dense and not sizes_b and not named and first is None and gather is None
                and scatter is None and not beside and not (batched_w and portable_only)):
            if (native_batched is not None and rhs_b and paired is None
                    and prologue is None and epilogue is None):
                lhs_3d = lhs if lhs_b else jnp.broadcast_to(lhs[None], (axis_size, *lhs.shape))
                native = native_batched(lhs_3d, rhs[:, 0])
                if native is not None:
                    return native, True
            rows_each = lhs.shape[1] if lhs_b else lhs.shape[0]
            fold = functools.partial(_folded_hook, axis_size=axis_size, rows_each=rows_each,
                                     grouped=batched_w)
            before = fold(prologue, prologue_arrays, prologue_axes, tuple(pro_b), lanes=1)
            after = fold(epilogue, epilogue_arrays, epilogue_axes, tuple(epi_b),
                         lanes=2 if paired is not None else 1)
            if before is not None and after is not None:
                before_hook, before_arrs, before_ax = before
                after_hook, after_arrs, after_ax = after
                lhs_flat = _broadcast_rows(lhs, axis_size, rows_each, bool(lhs_b))
                if batched_w:
                    rhs_in = (rhs[:, 0] if rhs_b
                              else jnp.broadcast_to(rhs[0][None], (axis_size, *rhs.shape[1:])))
                    paired_in = (None if paired is None
                                 else paired[:, 0] if paired_b
                                 else jnp.broadcast_to(paired[0][None], (axis_size, *paired.shape[1:])))
                    sizes_in = np.full((axis_size,), rows_each, np.int32)
                else:
                    rhs_in, paired_in = rhs, paired
                    sizes_in = jnp.asarray([axis_size * rows_each], jnp.int32)
                flat_out = run_gemm(lhs_flat, rhs_in, sizes_in, before_arrs, after_arrs,
                                    dense=not batched_w, prologue=before_hook, prologue_axes=before_ax,
                                    epilogue=after_hook, epilogue_axes=after_ax, paired=paired_in)
                if isinstance(flat_out, tuple):
                    forms = out_forms if out_forms is not None else (None,) * len(flat_out)
                    batched_out = tuple(
                        _unfold_output(y, form, axis_size, rows_each)
                        for y, form in zip(flat_out, forms, strict=True)
                    )
                else:
                    form0 = out_forms[0] if out_forms else None
                    batched_out = _unfold_output(flat_out, form0, axis_size, rows_each)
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
    from dew.nn.kernels import grouped_matmul

    hook, hook_axes = prologue
    @jax.custom_batching.custom_vmap
    @grouped_matmul.GROUPED.bound
    def dispatched(lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays):
        return dispatch_fn(lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays)

    @dispatched.def_vmap
    @grouped_matmul.GROUPED.bound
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
            before = _folded_hook(hook, prologue_arrays, hook_axes, tuple(pro_b), axis_size, rows_each,
                                  grouped=True, lanes=1)
            if before is not None:
                before_hook, before_arrs, before_ax = before
                lhs_flat = _broadcast_rows(lhs, axis_size, rows_each, bool(lhs_b))
                rhs_flat = _broadcast_rows(rhs, axis_size, rows_each, bool(rhs_b))
                sizes_in = np.full((axis_size,), rows_each, np.int32)
                after = _folded_sides(epilogue_arrays, epilogue_axes, tuple(epilogue_b))
                grad = run_gemm_t(lhs_flat, rhs_flat, sizes_in, before_arrs, after,
                                  dense=False, prologue=before_hook, prologue_axes=before_ax)
                return grad[:, None, :, :], True
        return _unfolded_vmap(dispatch_fn, portable_fn, in_batched, args, element_fn=dispatched,
                              named=required, dense=dense)

    return lambda *args: _with_committed(dispatched, *args)
