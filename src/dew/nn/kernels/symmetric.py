"""Dew: Muon's symmetric products, `X @ X^T` (`symmetric_gram`) and `c0 I + c1 A + c2 A @ A`
(`symmetric_polynomial`), routed between the template's SYRK launch (`templates.gemm.syrk`: an upper
triangle computed and mirrored) and XLA's dot by their own choice (`SYRK`, `generation.Choice.SYRK`,
rows 11941, 12485), each with its reverse mode."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import PrecisionLike

from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import contracted
from dew.nn.kernels import generation, selection, xla_products
from dew.nn.kernels.templates.gemm import launched_whole
from dew.nn.precision import at_least_fp32, exact_products
from dew.nn.sharding import explicit_spec

if TYPE_CHECKING:
    from .templates import base


SYRK_ROW = 'ledger 11941'


@dataclasses.dataclass(frozen=True)
class SyrkCase:
    """A symmetric Gram or polynomial product as `SYRK` reads it: operand/output dtypes, bound `Template`
    call, and trace flags (`no_x64`, `no_auto`, `precision_ok`)."""

    dtype: jnp.dtype
    out_dtype: jnp.dtype
    call: base.Call
    no_x64: bool = True
    no_auto: bool = True
    precision_ok: bool = True
    measured: bool = False

SYRK: selection.Op[SyrkCase] = selection.Op(generation.Choice.SYRK, (
    selection.Kernel('mosaic', (
        selection.Requirement(
            'dtype', lambda case: case.dtype in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16)),
            lambda case: f"a symmetric product of {case.dtype} operands, where Mosaic SYRK takes 16-bit "
            "real operands (complex or wider keeps XLA's dot)", SYRK_ROW),
        selection.Requirement(
            'out_dtype',
            lambda case: jnp.issubdtype(case.out_dtype, jnp.floating) and case.out_dtype.itemsize in (2, 4),
            lambda case: f"a symmetric product storing {case.out_dtype}, where Mosaic SYRK stores 16-bit or "
            "32-bit floats alone", SYRK_ROW),
        selection.Requirement(
            'precision', lambda case: case.no_x64 and case.precision_ok,
            "float64 mode or an explicit non-matching dot algorithm keeps XLA's dot", SYRK_ROW),
        selection.Requirement(
            'sharding', lambda case: case.no_auto,
            "automatic mesh axes keep XLA's dot outside per-shard launch", SYRK_ROW),
        selection.Requirement(
            'measured', lambda case: case.measured, "no receipt has Mosaic SYRK beat XLA's batched dot at "
            "this product's generation, dtype and shape class (`syrk.measured`: M-NG-45 and M-NG-5 admit "
            "whole-tile bf16 Grams and polynomials on sm80 and sm90)", SYRK_ROW, kind='measured'),
        selection.Requirement(
            'launch', lambda case: case.call.eligible('mosaic'),
            "no legal square super-tile holds this symmetric product on the target", SYRK_ROW))),
    selection.Kernel('xla', (), generic=True)))
"""Symmetric Gram/polynomial selector (`symmetric_gram`, `symmetric_polynomial`), its own choice (`syrk`, row
12485): Mosaic SYRK once measured or when chosen by name (`generation.chosen(syrk='mosaic')`), else XLA;
naming the grouped products' kernel (`grouped_matmul`) leaves Muon's products alone."""


def _syrk_portable(operand: jax.Array, poly: jax.Array | None, *, transpose: bool, conjugate: bool,
                   precision: PrecisionLike, out_dtype) -> jax.Array:
    """Portable XLA Gram (`x @ x^H` / `x^H @ x` / `x @ x^T` / `x^T @ x`) or symmetric polynomial
    `c0 * I + c1 * a + c2 * (a @ a)`. Polynomials accumulate in `at_least_fp32` and round once to
    `out_dtype`, matching native SYRK (row 12025; bit-equal for fp32/complex64). Narrow batched outputs
    chunk the fp32 square over the batch axis so widening keeps peak temporary memory within the narrow
    batch (Muon's grouped Newton-Schulz, `test_plan.py`)."""
    out_dtype = jnp.dtype(out_dtype)
    last = operand.ndim - 1
    batch = tuple(range(operand.ndim - 2))
    wide = at_least_fp32(operand.dtype)
    if poly is None:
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
        sq = (jax.lax.dot_general(block, block, sq_dims, precision=precision)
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
        row_sharded = b_placed is not None and b_row < len(b_placed.spec) and b_placed.spec[b_row] is not None
        if out_dtype.itemsize >= wide.itemsize or rows >= side or row_sharded:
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
    placed = explicit_spec(operand)
    batch_sharded = placed is not None and any(entry is not None for entry in placed.spec[:len(batch)])
    if out_dtype.itemsize < wide.itemsize and count > 1 and not batch_sharded:
        batch_size = max(1, count * out_dtype.itemsize // (2 * wide.itemsize))
        step_fn = _poly_rows if batch_size == 1 else _poly_whole
        return jax.lax.map(
            step_fn, operand.reshape(count, side, side),
            batch_size=None if batch_size == 1 else batch_size,
        ).reshape(operand.shape)
    return _poly_rows(operand)


def _syrk_select(operand: jax.Array, coeffs: jax.Array | None = None, *, transpose: bool,
                 precision: PrecisionLike, out_dtype, interpret_on_cpu: bool, symmetric: bool = True) -> bool:
    """Run `SYRK` kernel selection once without emitting jaxpr equations, resolving committed operand
    placement first so CUDA-committed inputs under `default_device(cpu)` see their device (row 12026); a
    polynomial's (its `coeffs`) admitted unnamed only where its caller states its operand `symmetric`, a
    Gram always; whole where its launch reads the operand and the coefficients whole (`launched_whole`,
    train 1407's review)."""
    has_poly = coeffs is not None
    from .templates import base
    from .templates.gemm import syrk as syrk_mod

    out_dtype = jnp.dtype(out_dtype)
    *batches, d0, d1 = operand.shape
    count = int(np.prod(batches, dtype=np.int64))
    op_dtype = jnp.dtype(operand.dtype)
    flat = jax.ShapeDtypeStruct((count, d0, d1), op_dtype)
    poly_spec = jax.ShapeDtypeStruct((3,), at_least_fp32(op_dtype)) if has_poly else None
    launched = (operand,) if coeffs is None else (operand, coeffs)
    with xla_products.committed_context(launched), xla_products.interpreted_context(interpret_on_cpu):
        interpreting = xla_products.interpreted(interpret_on_cpu)
        call = base.call((syrk_mod.MOSAIC_SYRK,), flat, poly_spec, transpose=transpose,
                         out_dtype=out_dtype.name, interpret=interpreting)
        admitted = (not interpreting and symmetric
                    and syrk_mod.measured(generation.gpu_target(), flat.shape, op_dtype, transpose=transpose,
                                          out_dtype=out_dtype, polynomial=has_poly))
        case = SyrkCase(op_dtype, out_dtype, call, no_x64=not jax.config.jax_enable_x64,
                        no_auto=launched_whole(*launched),
                        precision_ok=exact_products(precision, op_dtype),
                        measured=admitted)
        return selection.select(SYRK, case).kernel == 'mosaic'


def _syrk_run(x: jax.Array, coeffs: jax.Array | None, *, transpose: bool, conjugate: bool,
              precision: PrecisionLike, out_dtype, interpret_on_cpu: bool) -> jax.Array:
    """Execute certified `MosaicSyrk` on GPU/TPU or interpreted on CPU, with XLA fallback elsewhere."""
    out_dtype = jnp.dtype(out_dtype)

    def portable(operand, poly):
        return _syrk_portable(operand, poly, transpose=transpose, conjugate=conjugate,
                              precision=precision, out_dtype=out_dtype)

    def kernel(operand, poly, *, interpret: bool):
        from .templates.gemm import syrk as syrk_mod

        *batches, d0, d1 = operand.shape
        m = d1 if transpose else d0
        count = int(np.prod(batches, dtype=np.int64))
        flat = operand.reshape(count, d0, d1)
        with xla_products.interpreted_context(interpret):
            out = syrk_mod.MOSAIC_SYRK(flat, poly, transpose=transpose, out_dtype=out_dtype.name,
                                       interpret=interpret)
            return out.reshape(*batches, m, m)

    with xla_products.interpreted_context(interpret_on_cpu):
        if coeffs is None:
            return xla_products.dispatched(lambda a, *, interpret: kernel(a, None, interpret=interpret),
                                           lambda a: portable(a, None), interpret_on_cpu, x)
        return xla_products.dispatched(kernel, portable, interpret_on_cpu, x, coeffs)


def _symmetric_gram_value(x: jax.Array, transpose: bool, conjugate: bool, precision: PrecisionLike,
                          out_dtype, interpret_on_cpu: bool) -> jax.Array:
    return _syrk_run(x, None, transpose=transpose, conjugate=conjugate, precision=precision,
                     out_dtype=out_dtype, interpret_on_cpu=interpret_on_cpu)


def _symmetric_gram_bwd(transpose: bool, conjugate: bool, precision: PrecisionLike, operand: jax.Array,
                        dy: jax.Array) -> jax.Array:
    """The Gram's pullback at `operand`: `dy @ x + dy^H @ x` (its transposed form's mirror), summed wide."""
    x = operand
    last, batch = x.ndim - 1, tuple(range(x.ndim - 2))
    wide = at_least_fp32(x.dtype)
    dyw, xw = dy.astype(wide), x.astype(wide)
    hermitian = conjugate and jnp.iscomplexobj(xw)
    held = xw.conj() if hermitian else xw
    dyt = jnp.swapaxes(dyw, -1, -2)
    if hermitian:
        dyt = dyt.conj()
    dims = (((last,), (last - 1,)), (batch, batch))
    dx = (jax.lax.dot_general(held, dyw, dims, precision=precision)
          + jax.lax.dot_general(held, dyt, dims, precision=precision) if transpose
          else jax.lax.dot_general(dyw, held, dims, precision=precision)
          + jax.lax.dot_general(dyt, held, dims, precision=precision))
    return dx.astype(x.dtype)


def _symmetric_gram_rule(transpose: bool, conjugate: bool, precision: PrecisionLike, out_dtype,
                         interpret_on_cpu: bool):
    """The native Gram as one function of its operand differentiated at every order through its portable
    formula (`generation.linear_tangent`): the kernel's forward, its pullback the first reverse order's, and
    every higher order XLA's, which moves the cotangent a nonlinear loss makes of the output with it (row
    15563: a forward that held its operand still made that cotangent a constant, and a second derivative of
    `sum(gram**2)` read a third of its value)."""
    def forward(x):
        return _symmetric_gram_value(x, transpose, conjugate, precision, out_dtype, interpret_on_cpu), ()

    def backward(saved, operands, cotangent):
        del saved
        (x,) = operands
        return (_symmetric_gram_bwd(transpose, conjugate, precision, x, cotangent),)

    def portable(x):
        # Over the operand widened, so a derivative sums its two products' contributions wide and narrows
        # once, as the pullback does: a 16-bit product's transpose formed each in 16 bits, whose cancelling
        # halves overflowed apart.
        return _syrk_portable(x.astype(at_least_fp32(x.dtype)), None, transpose=transpose,
                              conjugate=conjugate, precision=precision, out_dtype=out_dtype)

    return contracted("test_a_symmetric_gram_and_polynomial_hold_every_reverse_order")(
        generation.linear_tangent(forward, backward, portable, kind=KernelGlue()))


def symmetric_gram(x: jax.Array, *, transpose: bool = False, conjugate: bool = True,
                   precision: PrecisionLike = None, out_dtype=None,
                   interpret_on_cpu: bool = False) -> jax.Array:
    """Symmetric/Hermitian Gram product `x @ x^H` (`transpose=False`, `[..., m, k] -> [..., m, m]`) or
    `x^H @ x` (`transpose=True`, `[..., k, m] -> [..., m, m]`): upper-triangle Mosaic SYRK + mirror when
    selected on real 16-bit inputs, else XLA at `precision` (rows 11941, 11981)."""
    out = x.dtype if out_dtype is None else jnp.dtype(out_dtype)
    if not _syrk_select(x, transpose=transpose, precision=precision, out_dtype=out,
                        interpret_on_cpu=interpret_on_cpu):
        return _syrk_portable(x, None, transpose=transpose, conjugate=conjugate, precision=precision,
                              out_dtype=out)
    return _symmetric_gram_rule(transpose, conjugate, precision, out, interpret_on_cpu)(x)


def _symmetric_poly_value(a: jax.Array, coeffs: jax.Array, precision: PrecisionLike, out_dtype,
                          interpret_on_cpu: bool) -> jax.Array:
    return _syrk_run(a, coeffs, transpose=False, conjugate=False, precision=precision,
                     out_dtype=out_dtype, interpret_on_cpu=interpret_on_cpu)


def _symmetric_poly_bwd(precision: PrecisionLike, a: jax.Array, coeffs: jax.Array,
                        dy: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The polynomial's pullback at `(a, coeffs)`: the matrix's and the coefficients' cotangents, summed
    wide."""
    last, batch = a.ndim - 1, tuple(range(a.ndim - 2))
    wide = at_least_fp32(a.dtype)
    aw, dpw, cw = a.astype(wide), dy.astype(wide), coeffs.astype(wide)
    dims = (((last,), (last - 1,)), (batch, batch))
    sq = jax.lax.dot_general(aw, aw, dims, precision=precision)
    dc0 = jnp.sum(jnp.diagonal(dpw, axis1=-2, axis2=-1))
    dc1 = jnp.sum(dpw * aw)
    dc2 = jnp.sum(dpw * sq)
    at = jnp.swapaxes(aw, -1, -2)
    da = cw[1] * dpw + cw[2] * (jax.lax.dot_general(dpw, at, dims, precision=precision)
                                + jax.lax.dot_general(at, dpw, dims, precision=precision))
    return da.astype(a.dtype), jnp.stack([dc0, dc1, dc2]).astype(coeffs.dtype)


def _symmetric_poly_rule(precision: PrecisionLike, out_dtype, interpret_on_cpu: bool):
    """The native polynomial as one function of its operands differentiated at every order through its
    portable formula, as the Gram's is (`_symmetric_gram_rule`, row 15563)."""
    def forward(a, coeffs):
        return _symmetric_poly_value(a, coeffs, precision, out_dtype, interpret_on_cpu), ()

    def backward(saved, operands, cotangent):
        del saved
        a, coeffs = operands
        return _symmetric_poly_bwd(precision, a, coeffs, cotangent)

    def portable(a, coeffs):
        # Over the matrix widened, its derivative's contributions summed wide, as the Gram's are.
        return _syrk_portable(a.astype(at_least_fp32(a.dtype)), coeffs, transpose=False, conjugate=False,
                              precision=precision, out_dtype=out_dtype)

    return contracted("test_a_symmetric_gram_and_polynomial_hold_every_reverse_order")(
        generation.linear_tangent(forward, backward, portable, kind=KernelGlue()))


def symmetric_polynomial(a: jax.Array, coeffs, *, precision: PrecisionLike = None, out_dtype=None,
                         interpret_on_cpu: bool = False, symmetric: bool = False) -> jax.Array:
    """Symmetric matrix polynomial `c0 * I + c1 * a + c2 * (a @ a)` for square `[..., m, m]` and 3-element
    `coeffs` `(c0, c1, c2)`. Both the portable XLA path and the reverse-mode pullback differentiate
    `c0 * I + c1 * a + c2 * (a @ a)` at `precision`; the native Mosaic SYRK launch assumes symmetric real
    16-bit `a == a^T` so `a @ a^T == a @ a` and upper-triangle mirror stores match `a` (rows 11941,
    11981). `symmetric`: the caller states `a == a^T` (a Gram's, Newton-Schulz's), which the launch's
    unnamed admission needs (`syrk.measured`); unstated, only a call naming the kernel takes it."""
    if a.ndim < 2 or a.shape[-2] != a.shape[-1]:
        raise ValueError(f"symmetric_polynomial expects square [..., m, m], got {a.shape}")
    out = a.dtype if out_dtype is None else jnp.dtype(out_dtype)
    c = jnp.asarray(coeffs).reshape(3)
    if not _syrk_select(a, c, transpose=False, precision=precision, out_dtype=out,
                        interpret_on_cpu=interpret_on_cpu, symmetric=symmetric):
        return _syrk_portable(a, c, transpose=False, conjugate=False, precision=precision, out_dtype=out)
    return _symmetric_poly_rule(precision, out, interpret_on_cpu)(a, c.astype(at_least_fp32(a.dtype)))
