"""Batch-dimension folding for `gemm._gemm` and `gemm._gemm_t` via `jax.custom_batching.custom_vmap`
(kernel-templates.md Appendix C, row 6104):
- `[B, M, K] @ [K, N]` folds into one dense product of `[B * M, K] @ [K, N]` rows.
- `[B, M, K] @ [B, K, N]` (or `[M, K] @ [B, K, N]`) folds into one grouped product with `group_sizes=[M] * B`.
- Unfoldable cases preserve named batched dispatch (`cutlass`, `xla`), raise `selection.KernelRefused` when a
  non-batchable Pallas kernel (`mosaic`, `triton`) is explicitly forced, and vmap `portable_fn` under auto."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp

from dew.nn.kernels import xla_products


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


def _unfolded_vmap(dispatch_fn: Callable, portable_fn: Callable, in_batched, args: tuple, *,
                   interpret_on_cpu: bool = False, element_fn: Callable | None = None, named: bool = False):
    """Execute an unfoldable vmapped GEMM preserving named dispatch:
    - Named `cutlass` / `xla` and native (non-interpreted) `triton` run through `dispatch_fn` so CUTLASS FFI
      sequential batching (row 4389), Triton `pallas_call` batching, and route selection stay active
      (raising `KernelRefused` when the named route refuses the call).
    - Non-batchable forced kernels (`mosaic`, or CPU-interpreted `triton`) run the named kernel once a batch
      element (`lax.map` of `element_fn`, the batched call itself where given, so an enclosing vmap batches
      each element's call by this rule again: a nested vmap over a side alone), as the unmapped calls run,
      never silently XLA's; a call whose route was selected for it (`named`) likewise, its route kept
      before any kernel the context names (as `grouped_matmul.launched` ranks them).
    - Auto selection (`forced is None`) maps `portable_fn` cleanly."""
    from dew.nn.kernels import generation, selection, xla_products

    in_axes = jax.tree.map(lambda batched: 0 if batched else None, tuple(in_batched))
    chosen = selection.forced(generation.Choice.GROUPED_MATMUL)
    batchable = not named and (chosen in ('cutlass', 'xla')
                               or (chosen == 'triton' and not xla_products.interpreted(interpret_on_cpu)))
    if batchable:
        mapped = jax.vmap(dispatch_fn, in_axes=in_axes)(*args)
    elif chosen is not None or named:
        leaves, structure = jax.tree.flatten(args)
        mapped_along = jax.tree.leaves(tuple(in_batched))
        mapped_leaves = [leaf for leaf, mapped in zip(leaves, mapped_along, strict=True) if mapped]

        def one(sliced):
            taken = iter(sliced)
            each = [next(taken) if mapped else leaf
                    for leaf, mapped in zip(leaves, mapped_along, strict=True)]
            return (element_fn or dispatch_fn)(*jax.tree.unflatten(structure, each))

        mapped = jax.lax.map(one, mapped_leaves)
    else:
        mapped = jax.vmap(portable_fn, in_axes=in_axes)(*args)
    return mapped, jax.tree.map(lambda _: True, mapped)


def batched_gemm(dispatch_fn: Callable, run_gemm: Callable, portable_fn: Callable, *, dense: bool,
                 interpret_on_cpu: bool = False, hooked: bool = False, named: bool = False) -> Callable:
    """Wrap `_gemm`'s dispatched call with `custom_vmap` so a hook-free dense `vmap` folds into one dense or
    grouped GEMM launch over its operands alone (row 6104). A call with a user's hook (`hooked`) is never
    folded, its hook called at its own signature alone, as JAX maps a function (row 15226), nor is one whose
    route was selected for it (`named`), which keeps that route (`_unfolded_vmap`)."""
    @jax.custom_batching.custom_vmap
    def dispatched(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                   joined, beside, chained):
        return dispatch_fn(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather,
                           scatter, joined, beside, chained)

    @dispatched.def_vmap
    def vmap_rule(axis_size: int, in_batched, lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays,
                  paired, first, gather, scatter, joined, beside, chained):
        args = (lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                joined, beside, chained)
        if not any(jax.tree.leaves(in_batched)):
            plain_out = dispatch_fn(*args)
            return plain_out, jax.tree.map(lambda _: False, plain_out)
        lhs_b, rhs_b, sizes_b, *_ = in_batched
        if (dense and not sizes_b and not hooked and not named and paired is None and first is None
                and gather is None and scatter is None and joined is None and not beside and not chained):
            rows_each = lhs.shape[1] if lhs_b else lhs.shape[0]
            lhs_flat = _broadcast_rows(lhs, axis_size, rows_each, bool(lhs_b))
            if rhs_b:
                rhs_in, sizes_in = rhs[:, 0], jnp.full((axis_size,), rows_each, jnp.int32)
            else:
                rhs_in, sizes_in = rhs, jnp.asarray([axis_size * rows_each], jnp.int32)
            flat_out = run_gemm(lhs_flat, rhs_in, sizes_in, dense=not rhs_b)
            batched_out = jax.tree.map(lambda y: y.reshape(axis_size, rows_each, *y.shape[1:]), flat_out)
            return batched_out, jax.tree.map(lambda _: True, batched_out)
        return _unfolded_vmap(dispatch_fn, portable_fn, in_batched, args, interpret_on_cpu=interpret_on_cpu,
                              element_fn=dispatched, named=named)

    return lambda *args: _with_committed(dispatched, *args)


def batched_gemm_t(dispatch_fn: Callable, run_gemm_t: Callable, portable_fn: Callable, *, dense: bool,
                   interpret_on_cpu: bool = False, hooked: bool = False) -> Callable:
    """Wrap `_gemm_t`'s dispatched call with `custom_vmap` so hook-free vmapped dense kernel gradients fold
    into one grouped `gemm_t` launch (row 6104); a call with a user's prologue (`hooked`) is never folded
    (`batched_gemm`'s rule)."""
    @jax.custom_batching.custom_vmap
    def dispatched(lhs, rhs, group_sizes, prologue_arrays, tables):
        return dispatch_fn(lhs, rhs, group_sizes, prologue_arrays, tables)

    @dispatched.def_vmap
    def vmap_rule(axis_size: int, in_batched, lhs, rhs, group_sizes, prologue_arrays, tables):
        args = (lhs, rhs, group_sizes, prologue_arrays, tables)
        if not any(jax.tree.leaves(in_batched)):
            return dispatch_fn(*args), False
        lhs_b, rhs_b, sizes_b, *_ = in_batched
        if dense and not sizes_b and all(table is None for table in tables) and not hooked:
            rows_each = lhs.shape[1] if lhs_b else lhs.shape[0]
            lhs_flat = _broadcast_rows(lhs, axis_size, rows_each, bool(lhs_b))
            rhs_flat = _broadcast_rows(rhs, axis_size, rows_each, bool(rhs_b))
            sizes_in = jnp.full((axis_size,), rows_each, jnp.int32)
            return run_gemm_t(lhs_flat, rhs_flat, sizes_in, dense=False)[:, None, :, :], True
        return _unfolded_vmap(dispatch_fn, portable_fn, in_batched, args, interpret_on_cpu=interpret_on_cpu,
                              element_fn=dispatched)

    return lambda *args: _with_committed(dispatched, *args)
