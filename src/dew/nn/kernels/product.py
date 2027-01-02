"""A product's declaration (design §3), the same for every product of every template: what its operands
multiply in, whether each depth step's partial is promoted into the fp32 accumulator apart, and why the
kernels do not compute it where they do not. A template declares a product once, from the precision its
caller asked for, and keeps the declaration through every mainloop and its VJP's products."""

import dataclasses
import functools
import itertools
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import Dtype

from dew._rime.op_work import eight
from dew.nn import programs
from dew.nn.kernels import generation, selection
from dew.nn.precision import accumulated, exact_products, float64_sum, products_dtype, stated_algorithm
from dew.nn.precision_values import asks_default_precision, half


@dataclasses.dataclass(frozen=True)
class Product:
    """One declared product. `compute` is the operands' dtype at the multiply: a 16-bit one's products are
    exact, fp32's are TF32 on the tensor cores. `promoted` adds each depth step's partial into the fp32
    accumulator apart, the IEEE sums a precision above the default asks of an fp32 output, since the tensor
    cores truncate each add within a step; a 16-bit output's one rounding hides the difference.
    `refusal` says why the kernels do not compute the product, None where they do. An FP8 product
    (`eight`) is always promoted, each 128-deep step's partial added into the fp32 accumulator apart: the
    FP8 contract's budget is met so (testing.md, FP8 products)."""
    compute: jnp.dtype
    promoted: bool
    refusal: str | None
    precision: jax.lax.PrecisionLike = None
    declared_alone: bool = False
    """Whether `refusal` is the declaration's alone (`NARROWED`, `TF32`): a dot algorithm narrowing or
    widening the products, or fp32 products asked above the default precision, which the portable product
    computes as declared. An unforced call hands such a product there; a forced one is refused
    (`grouped_matmul`'s 'declaration')."""


class BlockFormat(NamedTuple):
    """A block-scaled product's operand format (row 4519): its scales' dtype and the depths one scale
    covers, which its operands' quantization, their values and the native products' scale streams all read
    (`formats.MxFp8`, `formats.NvFp4Block`)."""

    scale: np.dtype
    depth: int


MXFP8 = BlockFormat(np.dtype(jnp.float8_e8m0fnu), 32)
"""OCP MX's FP8: an E8M0 scale every 32 depths (tcgen05's block-scaled MMA's `scale_vec::1X`)."""

NVFP4 = BlockFormat(np.dtype(jnp.float8_e4m3fn), 16)
"""NVFP4: an E4M3 scale every 16 depths (tcgen05's `scale_vec::4X`, `kind::mxf4nvf4`)."""


def block_format(dtype) -> BlockFormat:
    """The block format of a block-scaled product of `dtype` operands: NVFP4's for 4-bit floats (E2M1),
    MXFP8's for 8-bit ones."""
    return NVFP4 if jnp.finfo(dtype).bits == 4 else MXFP8


SCALE_DEPTH = 128
"""The depth one block scale of a blockwise-scaled FP8 product covers: DeepSeek-V3's 1 x 128 activation and
128 x 128 weight blocks (row 4518), each block's fp32 partial times its scales before its add. The portable
product sums it a block at a time (`xla_products.step_scaled`)."""

def declared(compute: Dtype, precision: jax.lax.PrecisionLike, *, outputs: tuple = (),
             operands: tuple = (), formed: bool = False) -> Product:
    """The product a caller asks for with `precision` (explicitly or through
    `jax_default_matmul_precision`), multiplying in `compute` into `outputs`' dtypes from operands (or
    masters) of `operands`' dtypes. The kernels sum in fp32 and offset groups in int32, so x64 is
    refused, and an operand fp32 does not hold (a complex master), whose gradient they cannot write;
    their fp32 products are TF32, which only the default precision asks for. A declared dot algorithm
    whose products are not `compute`'s whole ones (TF32's, bf16 parts of an fp32 product, F64's:
    `precision.exact_products`) is refused too, forward and gradient alike: the kernels multiply
    `compute` whole and sum in fp32, so a portable route computes it. `formed`, an fp32 product above the
    default precision a launch multiplies as its operands' bf16 parts: exact, each step promoted, as those
    launches tell it from a TF32 product."""
    compute = jnp.dtype(compute)
    above = not asks_default_precision(precision, configured=True, dtype=compute)
    structural = _structural_refusal(compute, operands)
    taken = fp8_products(precision) if eight(compute) else exact_products(precision, compute)
    algorithm = None if taken else NARROWED
    whole = TF32 if above and not formed and compute == jnp.dtype(jnp.float32) else None
    refusal = algorithm or structural or whole
    return Product(compute, formed or eight(compute) or promoted(above=above, outputs=outputs), refusal,
                   precision, declared_alone=refusal is not None and structural is None)


def fp8_products(precision: jax.lax.PrecisionLike) -> bool:
    """Whether an FP8 product declared with `precision` is the kernels' FP8 product, each code's products
    exact and summed in fp32 (`promoted`): no dot algorithm stated (`stated_algorithm`), or one that sums in
    fp32 precisely (`programs.dot_arithmetic`), every operand type it names holding each code whole; one
    accumulating otherwise (a fast accumulation, a 16- or 64-bit sum) is the portable product's, which
    passes it to XLA as stated (`xla_products.as_multiplied`)."""
    arithmetic = programs.dot_arithmetic(stated_algorithm(precision), jnp.float8_e4m3fn, jnp.float8_e4m3fn)
    return arithmetic is None or (arithmetic.accumulation_bits == 32 and not arithmetic.imprecise)


def promoted(*, above: bool, outputs: tuple) -> bool:
    """Whether a product promotes each depth step's partial apart (`exact_sums`): where an output is fp32,
    whose sums a 16-bit output's one rounding hides, and the product is asked above the default precision
    (`above`). At the default precision a 16-bit product's fp32 sums stay in the tensor cores, as cuBLAS's
    do, matching cuBLAS's accumulation error relative to float64 without the speed and tile-size overhead of
    `exact_sums` (row 4331). An underfilled wave's split of the contraction
    shortens each sum as cuBLAS's split-K does. An FP8 product promotes apart whatever its outputs
    (`declared`)."""
    return above and jnp.dtype(jnp.float32) in {jnp.dtype(dtype) for dtype in outputs}


def packed_declared(precision: jax.lax.PrecisionLike, out_dtype) -> str | None:
    """Why a packed bank's own product (its rows times its values, each product exact and summed in fp32:
    an NVFP4 matrix's, an FP8 release's codes', a coded expert layer's launches') computes no product a call
    declaring `precision` asks (`declared`), None where it does: the declaration's refusal, or the dot
    algorithm it states."""
    asked = declared(jnp.bfloat16, precision, outputs=(jnp.dtype(out_dtype),))
    if asked.refusal is not None:
        return str(asked.refusal)
    if (algorithm := stated_algorithm(precision)) is not None:
        return f"the call states the dot algorithm {algorithm}, which the packed product does not compute"
    return None


class Declaring(Protocol):
    """A product's case stating why its own launch computes no product its call declares, None where it does
    (`packed_declared`)."""

    @property
    def declared(self) -> str | None: ...


DECLARED = selection.Requirement[Declaring](
    'precision', lambda case: case.declared is None, lambda case: str(case.declared), generation.INHERENT)
"""A packed or scaled product's own launch computes the product its call declares (`packed_declared`, its
case's `declared` why not): a launch named for it refuses it, and its selector's other kernels take it."""


def _structural_refusal(compute: jnp.dtype, operands: tuple) -> str | None:
    """Why the kernels compute no product of these operands at any declaration: an operand fp32 does not
    hold, or a `compute` dtype they do not multiply in."""
    # An operand fp32 holds is no complex one and none wider (8-bit floats promote implicitly to nothing).
    if any(jnp.issubdtype(dtype, jnp.complexfloating) or jnp.dtype(dtype).itemsize > 4
           for dtype in (compute, *operands)):
        return "an operand fp32 does not hold, and the kernels sum gradients in fp32"
    if half(compute) or eight(compute) or compute == jnp.dtype(jnp.float32):
        return None
    return f"the kernels do not multiply in {compute.name}"


NARROWED = ("a declared dot algorithm narrows or widens the products, which the kernels multiply whole with "
            "fp32 sums")
"""A declaration the kernels do not compute (`declared`): an algorithm whose products are not the operands'
whole ones (`precision.exact_products`)."""

TF32 = "fp32 products above the default precision, and the kernels multiply in TF32"
"""A declaration the kernels do not compute (`declared`): fp32 products asked whole."""


def interpreted(product: Product, lhs: jax.Array, rhs: jax.Array, dimension_numbers) -> jax.Array:
    """The declared `product` of `lhs` and `rhs` as an interpreted or portable mainloop issues it off a GPU,
    an fp32 result. A promoted fp32 product (one asked above the default precision) accumulates in float64
    and rounds once to fp32: each fp32 product is exact in float64 and the sum rounds in float64, so the
    result is within half an fp32 ulp of the float64 sum, which is within gamma_n (float64's) times the
    sum of its terms' magnitudes of the exact one (adding 2^60, 1 and -2^60 in that order loses the 1).
    That bound holds at every tiling: XLA's CPU dot picks its fp32 accumulation by shape and instruction
    set (an fp32 [128, 128] by [128, N] product is 2.32e-6 from float64 at N a multiple of 128, 1.25e-6
    at N = 300), which a tile's shape would otherwise choose. float64 runs on this path alone, under
    `jax.enable_x64` for its own ops; the kernels' refusal of x64 (`declared`) is their int32 offsets'.
    An FP8 product is its codes' in bfloat16, each exact there, accumulated in fp32: the FP8 contract's
    reference arm, the dequantized product with fp32 sums (testing.md, FP8 products). Any other product is
    `jax.lax.dot_general`'s, accumulated in fp32: a 16-bit one's products are exact, and a float32 one's
    summed as every float32 contraction is (`precision.accumulated`: in float64 under Dew's wide test
    arithmetic, else as XLA sums it), so a mainloop's sums and the fp32 references they
    are held to sum alike."""
    if eight(product.compute):
        return jax.lax.dot_general(lhs.astype(jnp.bfloat16), rhs.astype(jnp.bfloat16), dimension_numbers,
                                   preferred_element_type=jnp.float32)
    contraction = functools.partial(jax.lax.dot_general, dimension_numbers=dimension_numbers)
    if product.compute == jnp.dtype(jnp.float32) and product.promoted:
        # In float64 at HIGHEST, whatever fp32 algorithm the caller bound (`precision.float64_sum`): under
        # check 1's `FP32_SUMS` a float64 dot stating none narrowed its operands back to fp32.
        return float64_sum(contraction, lhs, rhs, dtype=jnp.float32)
    if products_dtype(lhs, rhs) == jnp.dtype(jnp.float32):
        return accumulated(contraction, lhs, rhs, preferred_element_type=jnp.float32)
    return jax.lax.dot_general(lhs, rhs, dimension_numbers, preferred_element_type=jnp.float32)


BF16_LARGEST = float(jnp.finfo(jnp.bfloat16).max)


def parts(dtype) -> int:
    """The bf16 parts that hold `dtype`'s whole significand (`formed`), 8 bits each: one of bf16's, two of
    fp16's 11, three of fp32's 24 (fp16's and fp32's exponents within bf16's)."""
    return -(-(jnp.finfo(dtype).nmant + 1) // (jnp.finfo(jnp.bfloat16).nmant + 1))


_BF16_PARTS: dict[tuple[str, bool], int] = {}


def bf16_part_count(dtype=jnp.float32, *, accurate: bool = True) -> int:
    """bf16 parts for `dtype` operands via `dot_precisions.product_precision` (rows 5473, 11943).

    Non-fp32 operands return `parts(dtype)`. For fp32, resolves the cheapest bf16-split dot algorithm on
    the active target (`stated=programs.dot_algorithms(operand)` so GPU and TPU targets both resolve
    cleanly) and returns `DotArithmetic.parts` (3 when `accurate=True`, 1 when `accurate=False`)."""
    operand = jnp.dtype(dtype)
    if operand != jnp.float32:
        return parts(operand)
    from dew.nn.kernels.dot_precisions import product_precision

    target = generation.gpu_target()
    key = (target.generation or generation.placed_platform(), accurate)
    if key not in _BF16_PARTS:
        chosen = product_precision(
            64, 64, 64, operand,
            stated=programs.dot_algorithms(operand),
            admits=lambda p: (a := programs.dot_arithmetic(p, operand, operand)) is not None
            and a.operand_bits == (16, 16) and not a.tf32 and a.accumulation_bits == 32
            and not a.imprecise and a.operations >= (6 if accurate else 1))
        arith = programs.dot_arithmetic(chosen, operand, operand)
        assert arith is not None, chosen
        _BF16_PARTS[key] = arith.parts
    return _BF16_PARTS[key]


def formed(x: jax.Array, count: int) -> tuple[jax.Array, ...]:
    """Return the leading bf16 parts of an fp32 operand, largest first. Saturate each part
    before subtraction so a finite operand above bf16's range has a finite remainder."""
    parts = []
    for index in range(count):
        part = jnp.clip(x, -BF16_LARGEST, BF16_LARGEST).astype(jnp.bfloat16)
        parts.append(part)
        if index + 1 < count:
            x = x - part.astype(jnp.float32)
    return tuple(parts)


def terms(left: int, right: int) -> list[tuple[int, int]]:
    """The pairs `(i, j)` of two operands' parts (`formed`, `left` and `right` of them) a product of them
    issues, smallest first: those whose orders sum under the larger count, each part's bits beside the
    other's leading ones (three parts each, 24 bits of each operand's significand)."""
    count = max(left, right)
    return sorted(((i, j) for i, j in itertools.product(range(left), range(right)) if i + j < count),
                  key=lambda term: -sum(term))
