"""The block-scaled product's check-1 matrix (tests/kernel_matrix.py): MXFP8 rows times each group's MXFP8
matrix (`gemm.mxfp8_product`, row 4519), each 32 depths of each scaled by its E8M0 scale, or NVFP4's
(`gemm.nvfp4_block_product`), each 16 depths by its E4M3 scale under a tensor scale, in Rime's block-scaled
grouped GEMM on Blackwell's tensor cores, on par with the decoded operands' product in XLA.

Each cell runs the product's forward alone: a recipe's gradients are their own MX products of requantized
operands (row 2513). It is held to the product with the selector's other kernel named, `xla`
(`generation.chosen`, check 1), from the decoded operands' product in float64.

The kernel under test is Rime's, named where the cells run it, on its epilogue's kernel as the blockwise
product's cells name it (`blockwise_matrix.EPILOGUES`): the cells' `CHOICES` are `mxfp8` and `nvfp4_block`, a
cell's its format's (`FORMATS`).

What the route serves is read from the product's own selector: the product traced for its shapes as the
case's generation with Rime named, the route its choice reports Rime.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from blockwise_matrix import EPILOGUES, epilogued, grouped
from generation_support import cublas_compiled
from kernel_matrix import AXES, matrix_cell, ran_alone, traced_routes
from low_precision_support import spread
from reference_error import assert_as_exact

from dew.nn.kernels import formats, gemm, generation, mx_quantize
from dew.nn.kernels.templates import product
from dew.nn.kernels.templates.hooks import Hook
from dew.nn.precision import at_least_fp32, twice_scaled

DEPTH = 256
"""The product's depth: eight 32-deep scale blocks."""
SEEDS = 8
CHOICES = frozenset({"mxfp8", "nvfp4_block", "mx_quantize", "nvfp4_quantize"})
"""The `generation.CHOICES` entries the cells run: each cell asserts that the routes it records run its
format's choice on its epilogue's kernel (`EPILOGUES`) and every choice outside `CHOICES` at XLA; a cell's
operands quantized by its format's launch where its selector defaults to it (`mx_quantize.takes_launch`)."""
KERNELS = {"mxfp8": frozenset({"rime", "rime_sums"}), "nvfp4_block": frozenset({"rime", "rime_sums"}),
           "mx_quantize": frozenset({"rime"}), "nvfp4_quantize": frozenset({"rime"})}
"""The kernels under test of each choice the cells run: Rime's block-scaled products, their epilogues in
their launches or in XLA on their fp32 sums, and each format's quantization's one launch."""
FORMATS = {"mxfp8": ("mxfp8", formats.MxFp8, gemm.mxfp8_product, product.MXFP8.depth),
           "nvfp4": ("nvfp4_block", formats.NvFp4Block, gemm.nvfp4_block_product, product.NVFP4.depth)}
"""Each format's choice, operand form, product and the depths a scale covers."""


def _blocks(groups: int) -> np.ndarray:
    """`groups` groups' 128-row blocks, an empty group among several: NumPy's, formed on no device (a GPU
    tier's prepare computes on none, its default a compile-only GPU's)."""
    return np.asarray([2] if groups == 1 else [1, 0, 2, 1], np.int32)


def _operands(case: dict[str, str], seed: int) -> tuple:
    """`case`'s rows and matrices, each block of its format's depths spread over magnitudes 2^-6 to 2^6."""
    groups, width = int(case["groups"]), int(case["width"])
    block = FORMATS[case["format"]][3]
    rows = 128 * int(_blocks(groups).sum())
    rng = np.random.default_rng(seed)
    return spread(rng, (rows, DEPTH), block), spread(rng, (groups, width, DEPTH), block)


def supported(case: dict[str, str]) -> bool:
    """Whether the route serves `case` (tests/kernel_matrix.py): its product traced for its shapes as its
    generation within an abstract mesh of one of its devices, Rime named, reports Rime for its format's
    choice."""
    rows, matrices = (jax.ShapeDtypeStruct(array.shape, array.dtype) for array in _operands(case, 0))
    choice, kernel = FORMATS[case["format"]][0], EPILOGUES[case["epilogue"]][1]
    product = _product(case["format"], int(case["groups"]), case["out_dtype"], kernel, case["epilogue"])
    routes = traced_routes(case["generation"], product, rows, matrices)
    return [route.kernel for route in routes if route.choice == choice] == [kernel]


CASES = (
    ('sm100', 'mxfp8', '128', '1', 'float32', 'none'),
    ('sm100', 'nvfp4', '256', '4', 'bfloat16', 'whole-sums'),
    ('sm103', 'mxfp8', '128', '4', 'bfloat16', 'whole-sums'),
    ('sm103', 'nvfp4', '256', '1', 'float32', 'none'),
    ('sm100', 'mxfp8', '256', '1', 'bfloat16', 'whole-sums'),
    ('sm100', 'nvfp4', '128', '4', 'float32', 'whole-sums'),
    ('sm103', 'nvfp4', '128', '4', 'bfloat16', 'none'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the route serves
(`kernel_matrix.covering("mxfp8")`'s pairs)."""


def _product(format_: str, groups: int, out_dtype: str, kernel: str, epilogue: str = "none"):
    """The product of `format_` through `epilogue` (`EPILOGUES`) as `run(rows, matrices)`, its choice named
    `kernel`."""
    choice, form, product, _ = FORMATS[format_]
    function = EPILOGUES[epilogue][0]

    decoded = {"decoded": jnp.bfloat16} if format_ == "mxfp8" else {}

    def run(rows, matrices):
        with generation.chosen(**{choice: kernel}):
            operands = (form.quantized(rows), form.quantized(matrices), _blocks(groups))
            if function is None:
                return product(*operands, out_dtype=out_dtype, **decoded)
            (out,) = gemm.scaled_plan(*operands, dtypes=(out_dtype,), epilogue=Hook(function),
                                      **decoded)()
            return out
    return run


def _truth(format_: str, groups: int, epilogue: str):
    """The decoded operands' grouped product in float64 through `epilogue` (`epilogued`)."""
    summed = values_product(mx_values if format_ == "mxfp8" else nvfp4_values, 128 * _blocks(groups),
                            jnp.float64)
    return lambda rows, matrices: epilogued(summed(rows, matrices), epilogue, jnp.float64)


def _reference(case: tuple[str, ...]):
    """A case's reference arm: cuBLASLt's bfloat16->fp32 tensor-core product (`__cublas$lt$matmul`) over the
    decoded block-scaled operands (each 2^-6..2^6 MXFP8/NVFP4 value exact in bfloat16, matching Blackwell
    hardware tensor-core truncation rather than XLA's SIMT fp32 fallback) through its epilogue at its output
    dtype."""
    combination = dict(zip(AXES["mxfp8"], case, strict=True))
    format_, groups, out_dtype = combination["format"], int(combination["groups"]), combination["out_dtype"]
    epilogue = combination["epilogue"]
    form = FORMATS[format_][1]
    starts = np.cumsum([0, *(128 * _blocks(groups))])

    def run(rows, matrices):
        with generation.chosen(mx_quantize="xla", nvfp4_quantize="xla"):
            lhs, rhs = form.quantized(rows), form.quantized(matrices)
            x_val, w_val = lhs.decoded(jnp.bfloat16), rhs.decoded(jnp.bfloat16)
        parts = [
            jnp.dot(x_val[first:last], w_val[group].T, precision=jax.lax.Precision.DEFAULT,
                    preferred_element_type=jnp.float32)
            for group, (first, last) in enumerate(itertools.pairwise(starts)) if last > first
        ]
        summed = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
        if format_ == "nvfp4":
            summed = twice_scaled(summed, lhs.scale, rhs.scale)
        return epilogued(summed, epilogue, jnp.dtype(out_dtype))

    return cublas_compiled(run, "__cublas$lt$matmul")


def values_product(values, sizes, wide=jnp.float32):
    """`run(rows, matrices)`: each group's rows (`sizes` of them) times its matrix, each operand quantized
    to its format's values (`values`: `mx_values`, `nvfp4_values`), summed in `wide` at the highest
    precision (the reference's float32, or a truth's float64)."""
    def run(rows, matrices):
        x, w = values(rows), values(matrices)
        return jax.lax.ragged_dot(x.astype(wide), jnp.swapaxes(w, 1, 2).astype(wide), sizes,
                                  precision=jax.lax.Precision.HIGHEST, preferred_element_type=wide)
    return run


@matrix_cell("mxfp8", CASES)
def an_mxfp8_product_is_on_par(case: tuple[str, ...]) -> None:
    """The block-scaled product of `case` through its epilogue on its GPU through Rime's on par with the
    decoded operands' product in XLA (check 1), from float64. The routes it records run its format's choice
    on its epilogue's kernel (`EPILOGUES`) and every other choice at XLA."""
    combination = dict(zip(AXES["mxfp8"], case, strict=True))
    format_, groups, out_dtype = combination["format"], int(combination["groups"]), combination["out_dtype"]
    epilogue = combination["epilogue"]
    kernel = EPILOGUES[epilogue][1]
    with generation.routes() as routes:
        assert_as_exact(jax.jit(_product(format_, groups, out_dtype, kernel, epilogue)),
                        _reference(case), lambda seed: _operands(combination, seed), "-".join(case),
                        seeds=SEEDS, truth_fn=_truth(format_, groups, epilogue))
    ran_alone(routes, (FORMATS[format_][0], kernel), CHOICES)
    if mx_quantize.takes_launch(combination["generation"]):
        codec = "mx_quantize" if format_ == "mxfp8" else "nvfp4_quantize"
        assert (codec, "rime") in {(found.choice, found.kernel) for found in routes}, routes


def mx_values(x: jax.Array) -> jax.Array:
    """`x` quantized to MXFP8 along its last axis (`formats.MxFp8`) by XLA's arithmetic, apart from any
    launch the product under test quantizes by, its values at `x`'s width (a float64 truth's, or float32)."""
    with generation.chosen(mx_quantize="xla"):
        return formats.MxFp8.quantized(x).decoded(at_least_fp32(x.dtype))


def nvfp4_values(x: jax.Array) -> jax.Array:
    """`x` quantized to NVFP4 along its last axis (`formats.NvFp4Block`), its values, the tensor scale too, at
    `x`'s width: a float64 truth's exact, float32's rounded once."""
    with generation.chosen(nvfp4_quantize="xla"):
        operand, wide = formats.NvFp4Block.quantized(x), at_least_fp32(x.dtype)
    return operand.decoded(wide) * operand.scale.astype(wide)


def nvfp4_slices(x):
    """Quantize the operand and its residual separately at the same tensor scale."""
    with generation.chosen(nvfp4_quantize="xla"):
        first = formats.NvFp4Block.quantized(x)
        wide = at_least_fp32(x.dtype)
        value = first.decoded(wide) * first.scale.astype(wide)
        residual = formats.NvFp4Block.quantized(x.astype(wide) - value, first.scale)
    return value, residual.decoded(wide) * residual.scale.astype(wide)


QUANTIZERS = {"mxfp8": mx_values, "nvfp4": nvfp4_values, "nvfp4_sliced": nvfp4_slices}


def recipe_truth(group_blocks, wide=jnp.float64, quantized=mx_values) -> callable:
    """A block-scaled recipe's training step summed in `wide` (float64: `projections.mxfp8_projection`'s
    truth, or `projections.nvfp4_projection`'s with `quantized` `nvfp4_values`): `run(x, w)` quantizing as the
    recipe does (`quantized` along each product's contraction), each group's product of the values, its
    gradients the recipe's: the cotangent and the matrices quantized along the width for the input's, the rows
    and the cotangent along the tokens for the matrices'."""
    starts = np.cumsum([0, *(128 * np.asarray(group_blocks))])

    def product(op, lhs, rhs):
        left, right = quantized(lhs), quantized(rhs)

        def apply(x, w):
            return op(x.astype(wide), jnp.swapaxes(w, -1, -2).astype(wide))

        if isinstance(left, tuple):
            a, b = left
            c, d = right
            return apply(a, c) + apply(a, d) + apply(b, c)
        return apply(left, right)

    def by_group(x, w):
        return grouped(group_blocks, x, w)

    def matrices(rows, cotangents):
        return jnp.stack([rows[:, first:last] @ cotangents[first:last]
                          for first, last in itertools.pairwise(starts)])

    @jax.custom_vjp
    def run(x, w):
        return product(by_group, x, jnp.swapaxes(w, 1, 2))

    def forward(x, w):
        return run(x, w), (x, w)

    def backward(residuals, cotangent):
        x, w = residuals
        d_x = product(by_group, cotangent, w)
        d_w = product(matrices, x.T, cotangent.T)
        return d_x.astype(x.dtype), d_w.astype(w.dtype)

    run.defvjp(forward, backward)
    return run
