"""FP8 codes' product on a GPU whose tensor cores multiply no FP8 (sm80, sm86; row 8548): Rime's GEMM reads
the matrix's codes where they lie, a byte each, each its exact bfloat16 value as its products read it
(`FP8_READ`), so a frozen FP8 site's weights move one byte a parameter where XLA widens them into a bfloat16
copy first; its rows, the codes of a step's tokens, widen in XLA. The products are the codes' exact bfloat16
values summed in fp32, XLA's arm's arithmetic (`xla_products.as_multiplied`), so check 1 holds the same
reference."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from dew.nn.derivatives import contracted, surrogate
from dew.nn.kernels import gemm, gemm_words, generation, selection, targets, xla_products
from dew.nn.precision import exact_float32
from dew.nn.sharding import launched_whole

FP8_CODES_ROW = "ledger 8548"

_CODES = (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float8_e5m2))
"""The FP8 codes Rime's GEMM reads as its elements (`hooks::Dtype`'s)."""


@functools.cache
def _widened(*, grouped: bool) -> str:
    """The program Rime's GEMM reads FP8 codes through: each code (its lane, widened exactly) its value, in
    bfloat16, exact."""
    from dew._rime import hooks as rime_hooks

    del grouped
    return rime_hooks.program(lambda code: code, 1, [], ('rows', 'depth'), jnp.float32,
                              (jnp.bfloat16,)).text


FP8_READ = gemm_words.RimeRead(None, _widened)
"""How Rime's GEMM reads a matrix of FP8 codes where it lies: its own elements, each widened."""

FP8_CODES = gemm_words.word_packed_op("XLA's widened product", FP8_CODES_ROW)
"""An FP8 codes product's selector on a GPU of no FP8 products (`fp8_codes_product`): Rime's read of the
codes where it takes the call, else XLA's widened product."""


def fp8_codes_product(lhs: jax.Array, rhs: jax.Array, *, out_dtype, interpret_on_cpu: bool = False
                      ) -> jax.Array:
    """`lhs @ rhs.T` of FP8 codes, `[rows, depth]` and K-major `[width, depth]` (a frozen FP8 site's,
    `quantization._fp8_rows`), in `out_dtype`: `gemm.gemm`'s FP8 product where the target's tensor cores
    multiply FP8 (the promoted walk); on a CUDA GPU whose do not, each code's exact bfloat16 value, the
    products summed in fp32, through the template's converting launch where its selector takes it
    (`FP8_CODES`), else `gemm.gemm`'s XLA arm, which widens both. One derivative on every route: the rows'
    tangent times the matrix's exact values; the matrix, a frozen site's, takes none."""
    if lhs.ndim != 2 or rhs.ndim != 2 or lhs.shape[1] != rhs.shape[1]:
        raise ValueError(f"an FP8 codes product is [rows, depth] by [width, depth], not {lhs.shape} by "
                         f"{rhs.shape}")
    options = {'dtype': rhs.dtype, 'out_dtype': jnp.dtype(out_dtype)}
    value = functools.partial(_valued, interpret=interpret_on_cpu, **options)
    product = contracted("test_an_fp8_codes_product_holds_every_order")(
        surrogate(value, functools.partial(_tangent, **options)))
    # The matrix as its bytes: an integer operand, which takes no tangent.
    return product(lhs, jax.lax.bitcast_convert_type(rhs, jnp.uint8))


def _valued(lhs: jax.Array, matrix: jax.Array, *, dtype, out_dtype, interpret: bool) -> jax.Array:
    """`fp8_codes_product`'s value, `matrix` its codes' bytes."""
    rhs = jax.lax.bitcast_convert_type(matrix, dtype)
    converted = _converted(lhs, rhs, interpret)
    if converted is None:
        return gemm.gemm(lhs, rhs, transpose_rhs=True, out_dtype=out_dtype, interpret_on_cpu=interpret)
    return converted.astype(out_dtype)


def _tangent(primals, tangents, value, *, dtype, out_dtype) -> jax.Array:
    """`fp8_codes_product`'s tangent: the rows' tangent times the matrix's exact values, an fp32 product at
    an exact boundary, whatever route the value took."""
    del value
    (_, matrix), (d_lhs, _) = primals, tangents
    rhs = jax.lax.bitcast_convert_type(matrix, dtype).astype(jnp.float32)
    return jax.lax.dot_general(d_lhs.astype(jnp.float32), rhs, (((1,), (1,)), ((), ())),
                               precision=exact_float32(None), preferred_element_type=jnp.float32
                               ).astype(out_dtype)


def _converted(lhs: jax.Array, rhs: jax.Array, interpret: bool) -> jax.Array | None:
    """Rime's fp32 sums of `lhs @ rhs.T`, the codes read where they lie (`FP8_READ`), where the target is a
    CUDA GPU of no FP8 products and the selector takes it (`FP8_CODES`); None elsewhere."""
    target = generation.gpu_target().generation
    if (targets.capability(target) is None or generation.fp8_tensor_cores(target)
            or lhs.dtype != rhs.dtype or jnp.dtype(rhs.dtype) not in _CODES):
        return None
    rows = lhs.shape[0]
    widened, sizes = lhs.astype(jnp.bfloat16), jnp.asarray([rows], jnp.int32)
    operands = (jax.ShapeDtypeStruct(lhs.shape, jnp.bfloat16),
                jax.ShapeDtypeStruct((1, *rhs.shape), rhs.dtype), jax.ShapeDtypeStruct((1,), jnp.int32))
    with xla_products.interpreted_context(interpret):
        case = gemm_words.WordPackedCase(FP8_READ, operands, dense=True, whole=launched_whole(lhs, rhs))
        if selection.select(FP8_CODES, case).kernel != 'rime':
            return None

    def kernel(rows_of, codes, sizes, *, interpret: bool):
        del interpret  # Rime's composite lowers its decomposition where no GPU takes it
        return gemm_words.rime_read(rows_of, codes, sizes, read=FP8_READ, dense=True)

    def portable(rows_of, codes, sizes):
        del sizes
        return jax.lax.dot_general(rows_of, codes.astype(jnp.bfloat16), (((1,), (1,)), ((), ())),
                                   preferred_element_type=jnp.float32)

    with xla_products.interpreted_context(interpret):
        return xla_products.dispatched(kernel, portable, interpret, widened, rhs, sizes)
