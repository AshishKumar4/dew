"""Dew: Muon's symmetric products, `X @ X^T` (`symmetric_gram`) and `c0 I + c1 A + c2 A @ A`
(`symmetric_polynomial`), routed between the template's SYRK launch (`templates.gemm.syrk`: an upper
triangle computed and mirrored) and XLA's dot by their own choice (`SYRK`, `generation.Choice.SYRK`,
rows 11941, 12485), each with its reverse mode."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import PrecisionLike

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import generation, selection, xla_products
from dew.nn.kernels.templates.gemm import launched_whole
from dew.nn.precision import at_least_fp32, exact_products
from dew.nn.sharding import explicit_spec

SYRK_ROW = 'ledger 11941'

CHUNKED_FROM = 1 << 26
"""The bytes of a narrow polynomial's wide square (its batch's, `_syrk_portable`) from which XLA's program
forms it a part at a time, so its wide temporaries stay within the narrow batch. Below, they are immaterial
beside any device's memory and the parts' loops are not: Muon's Newton-Schulz over a two-layer model's
stacks of 5 x 256 x 256 and smaller each mapped a matrix at a time, cut into row strips, 25 while loops and
some 200 product launches an H100 step (row 16711), for a square of 1.3 MB."""


@dataclasses.dataclass(frozen=True)
class SyrkCase:
    """A symmetric Gram or polynomial product as `SYRK` reads it: operand/output dtypes, trace flags
    (`no_x64`, `no_auto`, `precision_ok`), and its launch's two questions over one derived tile: whether the
    measured rule admits it (`measured`, `syrk.measured`: the selector's preference, its dtypes asked
    first) and whether the launch certifies it (`certified`, `MosaicSyrk.holding`, asked only once the
    requirements before it take the call)."""

    dtype: jnp.dtype
    out_dtype: jnp.dtype
    measured: Callable[[], bool]
    certified: Callable[[], bool]
    no_x64: bool = True
    no_auto: bool = True
    precision_ok: bool = True
    empty: bool = False
    """Whether the product's batch, side or depth is empty: XLA's zeros, its launch walking no step."""

SYRK: selection.Op[SyrkCase] = selection.Op(generation.Choice.SYRK, (
    selection.Kernel('mosaic', (
        selection.Requirement(
            'extent', lambda case: not case.empty,
            "an empty symmetric product is XLA's zeros: a launch of no steps would store its accumulators "
            "unwritten", SYRK_ROW, kind='handoff'),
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
            'launch', lambda case: case.certified(),
            "no legal square super-tile holds this symmetric product on the target", SYRK_ROW))),
    selection.Kernel('xla', (), generic=True, portable=True)),
    preferred=lambda case: 'mosaic' if not case.empty and case.measured() else 'xla')
"""Symmetric Gram/polynomial selector (`symmetric_gram`, `symmetric_polynomial`), its own choice (`syrk`, row
12485): its preference Mosaic SYRK where the shape rule its receipts timed it ahead of XLA's batched dot by
admits the product (`syrk.measured`: whole-tile bf16 Grams and polynomials), XLA's dot elsewhere (an empty
one's zeros among them), the faster measured, not a refusal of the launch; Mosaic SYRK too when chosen by
name (`generation.chosen(syrk='mosaic')`); naming the grouped products' kernel (`grouped_matmul`) leaves
Muon's products alone."""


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
    if out_dtype.itemsize >= wide.itemsize or count * side * side * wide.itemsize < CHUNKED_FROM:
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


def _syrk_select(operand: jax.Array, coeffs: jax.Array | None = None, *, transpose: bool,
                 precision: PrecisionLike, out_dtype, interpret_on_cpu: bool, symmetric: bool = True) -> bool:
    """Run `SYRK` kernel selection once without emitting jaxpr equations, resolving committed operand
    placement first so CUDA-committed inputs under `default_device(cpu)` see their device (row 12026); a
    polynomial's (its `coeffs`) admitted unnamed only where its caller states its operand `symmetric`, a
    Gram always; whole where its launch reads the operand and the coefficients whole (`launched_whole`)."""
    has_poly = coeffs is not None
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
        target = generation.gpu_target()
        bound = syrk_mod.MOSAIC_SYRK.bind(flat, poly_spec, transpose=transpose, out_dtype=out_dtype.name,
                                          interpret=interpreting)

        # The launch's tile, derived once for both questions (`derivable`), and only where one is asked.
        @functools.cache
        def plan():
            return syrk_mod.MOSAIC_SYRK.derivable(bound, target)

        def measured() -> bool:
            return (not interpreting and symmetric
                    and syrk_mod.measured(target, flat.shape, op_dtype, plan, transpose=transpose,
                                          out_dtype=out_dtype))

        def certified() -> bool:
            return syrk_mod.MOSAIC_SYRK.holding(bound, target, plan()) is not None

        case = SyrkCase(op_dtype, out_dtype, measured, certified, no_x64=not jax.config.jax_enable_x64,
                        no_auto=launched_whole(*launched), precision_ok=exact_products(precision, op_dtype),
                        empty=0 in operand.shape)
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


def _launched_gram(transpose: bool, conjugate: bool, precision: PrecisionLike, out_dtype,
                   interpret_on_cpu: bool):
    """The native Gram, its value the SYRK launch's and its every derivative XLA's of its portable formula
    over its operand widened (the binder's launch, `derivatives.bind`): a derivative sums its two products'
    contributions wide and narrows once, where a 16-bit product's transpose formed each in 16 bits, whose
    cancelling halves overflowed apart, and a nonlinear loss's cotangent moves with the operand at every
    order (row 15563: a forward that held its operand still made it a constant)."""
    def portable(x):
        return _syrk_portable(x.astype(at_least_fp32(x.dtype)), None, transpose=transpose,
                              conjugate=conjugate, precision=precision, out_dtype=out_dtype)

    def value(x):
        return _syrk_run(x, None, transpose=transpose, conjugate=conjugate, precision=precision,
                         out_dtype=out_dtype, interpret_on_cpu=interpret_on_cpu)

    return bind(Statement("test_a_symmetric_gram_and_polynomial_hold_every_order", meaning=portable),
                Realization(value, launch=True))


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
    return _launched_gram(transpose, conjugate, precision, out, interpret_on_cpu)(x)


def _symmetric_poly_bwd(precision: PrecisionLike, a: jax.Array, coeffs: jax.Array,
                        dy: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The polynomial's pullback at `(a, coeffs)`: the matrix's and the coefficients' cotangents, summed
    wide, the square's in whichever order keeps its sums finite (`_scaled_square_pullback`)."""
    last, batch = a.ndim - 1, tuple(range(a.ndim - 2))
    wide = at_least_fp32(a.dtype)
    aw, dpw, cw = a.astype(wide), dy.astype(wide), coeffs.astype(wide)
    dims = (((last,), (last - 1,)), (batch, batch))
    sq = jax.lax.dot_general(aw, aw, dims, precision=precision)
    dc0 = jnp.sum(jnp.diagonal(dpw, axis1=-2, axis2=-1))
    dc1 = jnp.sum(dpw * aw)
    dc2 = jnp.sum(dpw * sq)
    da = cw[1] * dpw + _scaled_square_pullback(cw[2], dpw, aw, dims, precision)
    return da.astype(a.dtype), jnp.stack([dc0, dc1, dc2]).astype(coeffs.dtype)


def _scaled_square_pullback(scale: jax.Array, dy: jax.Array, a: jax.Array, dims: tuple,
                            precision: PrecisionLike) -> jax.Array:
    """`scale (dy a^T + a^T dy)`, the square's term of the pullback, each entry the products formed first and
    then scaled, which keeps a large scale off the cotangent (`2^100` under a `2^40` cotangent), but where
    those sums overflow and the products of the cotangent the scale brought into range first are finite: a
    `2^100` cotangent against a `2^40` matrix scaled by `2^-100`. So the pullback stays finite wherever one
    order of it is (the template's finiteness at adversarial inputs). The comparisons hold no derivative:
    each higher order is the meaning's (`_launched_polynomial`)."""
    at = jnp.swapaxes(a, -1, -2)

    def summed(cotangent):
        return (jax.lax.dot_general(cotangent, at, dims, precision=precision)
                + jax.lax.dot_general(at, cotangent, dims, precision=precision))

    products, rescued = summed(dy), summed(scale * dy)
    return jnp.where((jnp.abs(products) < np.inf) | ~(jnp.abs(rescued) < np.inf), scale * products, rescued)


def _launched_polynomial(precision: PrecisionLike, out_dtype, interpret_on_cpu: bool):
    """The native polynomial, its value the SYRK launch's, bound by its meaning, its portable formula over its
    matrix widened (`derivatives.bind`), its launch stating its own first reverse order
    (`_symmetric_poly_bwd`, `Realization.pulled`), every other order XLA's of the meaning: the pullback
    orders the square's products and its coefficient so its sums stay finite (`_scaled_square_pullback`),
    where the meaning's own reverse mode scales the cotangent first (`c2 (A @ A)`: `c2 = 2^100` under a
    cotangent of `2^40 I` made `2^140`, the gradient `2^81 I`)."""
    def value(a, coeffs):
        return _syrk_run(a, coeffs, transpose=False, conjugate=False, precision=precision,
                         out_dtype=out_dtype, interpret_on_cpu=interpret_on_cpu)

    def pulled(saved, operands, cotangent, live):
        del saved
        a, coeffs = operands
        gradients = _symmetric_poly_bwd(precision, a, coeffs, cotangent)
        return tuple(gradients[index] for index in live)

    def portable(a, coeffs):
        return _syrk_portable(a.astype(at_least_fp32(a.dtype)), coeffs, transpose=False, conjugate=False,
                              precision=precision, out_dtype=out_dtype)

    return bind(Statement("test_a_symmetric_gram_and_polynomial_hold_every_order", meaning=portable),
                Realization(value, launch=True, pulled=pulled))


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
    return _launched_polynomial(precision, out, interpret_on_cpu)(a, c.astype(at_least_fp32(a.dtype)))
