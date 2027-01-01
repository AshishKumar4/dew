"""Dew: Muon's symmetric products, `X @ X^T` (`symmetric_gram`) and `c0 I + c1 A + c2 A @ A`
(`symmetric_polynomial`), their squares Rime's symmetric product (`composites.gemm.syrk`, a tile on and below
the diagonal formed once and mirrored) where the product is the default one its kernels multiply, else XLA's,
with their reverse modes (rows 11941, 12485)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import PrecisionLike

from dew.nn.precision import at_least_fp32
from dew.nn.sharding import explicit_spec

CHUNKED_FROM = 1 << 26
"""The bytes of a narrow polynomial's wide square (its batch's, `_syrk_portable`) from which XLA's program
forms it a part at a time, so its wide temporaries stay within the narrow batch. Below, they are immaterial
beside any device's memory and the parts' loops are not: Muon's Newton-Schulz over a two-layer model's
stacks of 5 x 256 x 256 and smaller each mapped a matrix at a time, cut into row strips, 25 while loops and
some 200 product launches an H100 step (row 16711), for a square of 1.3 MB."""


def _chunked_from() -> int:
    """Byte threshold above which a narrow symmetric polynomial chunks its wide FP32 square: `CHUNKED_FROM`
    on CPU or targets without a known HBM size, or `memory // 256` (< 0.4% of HBM) on large-memory GPUs so
    expert-bank squares do not emit unnecessary `while`/`dynamic_update_slice` loops."""
    from dew.nn.kernels.generation import gpu_target

    memory = gpu_target().memory
    return CHUNKED_FROM if memory is None else max(CHUNKED_FROM, memory // 256)


def _on_rime(dtype, precision: PrecisionLike, out_dtype) -> bool:
    """Whether a real symmetric square of `dtype` operands into `out_dtype` is the product Rime's symmetric
    kernel multiplies: 16-bit or fp32 operands (TF32 products, the default precision's), its fp32 sums
    neither promoted above the default precision nor refused (`product.declared`)."""
    from dew.nn.kernels.product import declared

    if jnp.dtype(dtype) not in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32)):
        return False
    product = declared(dtype, precision, outputs=(out_dtype,))
    return product.refusal is None and not product.promoted


def _symmetric_square(operand: jax.Array, out_dtype) -> jax.Array:
    """Each of `operand`'s matrices (`[..., m, k]`) times its transpose, `[..., m, m]`, its fp32 sums rounded
    once to `out_dtype`: Rime's symmetric product (`composites.gemm.syrk`), a stack's matrices mapped over."""
    from dew._rime.composites import gemm as rime_gemm

    def square(matrix: jax.Array) -> jax.Array:
        return rime_gemm.syrk(matrix, output_dtype=jnp.dtype(out_dtype))

    for _ in range(operand.ndim - 2):
        square = jax.vmap(square)
    return square(operand)


def _syrk_portable(operand: jax.Array, poly: jax.Array | None, *, transpose: bool, conjugate: bool,
                   precision: PrecisionLike, out_dtype) -> jax.Array:
    """Portable XLA Gram (`x @ x^H` / `x^H @ x` / `x @ x^T` / `x^T @ x`) or symmetric polynomial
    `c0 * I + c1 * a + c2 * (a @ a)`. Polynomials accumulate in `at_least_fp32` and round once to
    `out_dtype`, matching native SYRK (row 12025; bit-equal for fp32/complex64). A narrow output whose
    batch's wide square reaches `CHUNKED_FROM` forms it in parts, over the batch axis or a matrix's rows,
    so widening keeps peak temporary memory within the narrow batch (Muon's grouped Newton-Schulz,
    `test_plan.py`); a smaller one is one batched product."""
    out_dtype = jnp.dtype(out_dtype)
    last = operand.ndim - 1
    batch = tuple(range(operand.ndim - 2))
    wide = at_least_fp32(operand.dtype)
    if poly is None:
        if _on_rime(operand.dtype, precision, out_dtype):
            return _symmetric_square(jnp.swapaxes(operand, -1, -2) if transpose else operand, out_dtype)
        axis = last - 1 if transpose else last
        gram_dims = (((axis,), (axis,)), (batch, batch))
        held = operand.conj() if (conjugate and jnp.iscomplexobj(operand)) else operand
        left, right = (held, operand) if transpose else (operand, held)
        if out_dtype == operand.dtype:
            return jax.lax.dot_general(left, right, gram_dims, precision=precision)
        return jax.lax.dot_general(left, right, gram_dims, precision=precision,
                                   preferred_element_type=wide).astype(out_dtype)
    c = poly if poly.dtype == wide else poly.astype(wide)
    side = operand.shape[-1]

    def _poly_whole(block: jax.Array) -> jax.Array:
        b_last = block.ndim - 1
        b_batch = tuple(range(block.ndim - 2))
        sq_dims = (((b_last,), (b_last - 1,)), (b_batch, b_batch))
        # A symmetric block's square is its Gram (`symmetric_polynomial`'s contract).
        sq = (_symmetric_square(block, wide) if _on_rime(block.dtype, precision, wide)
              else jax.lax.dot_general(block, block, sq_dims, precision=precision)
              if block.dtype == wide
              else jax.lax.dot_general(block, block, sq_dims, precision=precision,
                                       preferred_element_type=wide))
        eye = jnp.eye(side, dtype=wide)
        op_wide = block if block.dtype == wide else block.astype(wide)
        summed = c[0] * eye + c[1] * op_wide + c[2] * sq
        return summed if out_dtype == wide else summed.astype(out_dtype)

    def _poly_rows(block: jax.Array) -> jax.Array:
        b_last = block.ndim - 1
        b_row = b_last - 1
        b_batch = tuple(range(block.ndim - 2))
        sq_dims = (((b_last,), (b_row,)), (b_batch, b_batch))
        rows = max(1, side * out_dtype.itemsize // (2 * wide.itemsize))
        b_placed = explicit_spec(block)
        row_sharded = (b_placed is not None and b_row < len(b_placed.spec)
                       and b_placed.spec.partitions[b_row] is not None)
        if rows >= side or row_sharded:
            return _poly_whole(block)
        parts = []
        for start in range(0, side, rows):
            stop = min(start + rows, side)
            strip = jax.lax.slice_in_dim(block, start, stop, axis=b_row)
            sq = jax.lax.dot_general(strip, block, sq_dims, precision=precision, preferred_element_type=wide)
            eye = (jnp.arange(start, stop)[:, None] == jnp.arange(side)[None, :]).astype(wide)
            summed = c[0] * eye + c[1] * strip.astype(wide) + c[2] * sq
            parts.append(summed.astype(out_dtype))
        return jnp.concatenate(parts, axis=b_row)

    count = int(np.prod(operand.shape[:-2], dtype=np.int64)) if batch else 1
    if out_dtype.itemsize >= wide.itemsize or count * side * side * wide.itemsize < _chunked_from():
        return _poly_whole(operand)
    placed = explicit_spec(operand)
    batch_sharded = placed is not None and any(entry is not None
                                               for entry in placed.spec.partitions[:len(batch)])
    if count > 1 and not batch_sharded:
        batch_size = max(1, count * out_dtype.itemsize // (2 * wide.itemsize))
        step_fn = _poly_rows if batch_size == 1 else _poly_whole
        return jax.lax.map(
            step_fn, operand.reshape(count, side, side),
            batch_size=None if batch_size == 1 else batch_size,
        ).reshape(operand.shape)
    return _poly_rows(operand)


def symmetric_gram(x: jax.Array, *, transpose: bool = False, conjugate: bool = True,
                   precision: PrecisionLike = None, out_dtype=None) -> jax.Array:
    """Symmetric/Hermitian Gram product `x @ x^H` (`transpose=False`, `[..., m, k] -> [..., m, m]`) or
    `x^H @ x` (`transpose=True`, `[..., k, m] -> [..., m, m]`), XLA's at `precision` (rows 11941, 11981)."""
    out = x.dtype if out_dtype is None else jnp.dtype(out_dtype)
    return _syrk_portable(x, None, transpose=transpose, conjugate=conjugate, precision=precision,
                          out_dtype=out)


def symmetric_polynomial(a: jax.Array, coeffs, *, precision: PrecisionLike = None,
                         out_dtype=None) -> jax.Array:
    """Symmetric matrix polynomial `c0 * I + c1 * a + c2 * (a @ a)` for square `[..., m, m]` and 3-element
    `coeffs` `(c0, c1, c2)`, XLA's at `precision`, its reverse mode XLA's of the same formula."""
    if a.ndim < 2 or a.shape[-2] != a.shape[-1]:
        raise ValueError(f"symmetric_polynomial expects square [..., m, m], got {a.shape}")
    out = a.dtype if out_dtype is None else jnp.dtype(out_dtype)
    c = jnp.asarray(coeffs).reshape(3)
    return _syrk_portable(a, c, transpose=False, conjugate=False, precision=precision, out_dtype=out)
