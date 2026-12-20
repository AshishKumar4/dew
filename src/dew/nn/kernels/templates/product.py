"""A product's declaration (design §3), the same for every product of every template: what its operands
multiply in, whether each depth step's partial is promoted into the fp32 accumulator apart, and why the
kernels do not compute it where they do not. A template declares a product once, from the precision its
caller asked for, and keeps the declaration through every mainloop and its VJP's products."""

import dataclasses
import functools
import itertools
from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple, Protocol, overload

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import Dtype

from dew import _facts
from dew._rime.op_work import eight
from dew.nn import programs
from dew.nn.float_bits import widened_exactly
from dew.nn.kernels import generation
from dew.nn.nested import nested
from dew.nn.precision import accumulated, exact_products, float64_sum, products_dtype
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


class BlockFormat(NamedTuple):
    """A block-scaled product's operand format (row 4519): its scales' dtype and the depths one scale
    covers, which its operands' quantization, their values and the native products' scale streams all read
    (`formats.MxFp8`, `formats.NvFp4Block`, `gemm.mosaic_gpu.gmm`'s `mx_scales`)."""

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
128 x 128 weight blocks (row 4518), each block's fp32 partial times its scales before its add. The template's
step-scaled launches step it whole (`gemm.mosaic_gpu.gmm`'s and `tgmm`'s `step_scales`), and the portable
product sums it a block at a time (`xla_products.step_scaled`)."""

SUMMED_DEPTH = 128
"""The depth an exactly summed partial covers on a family whose accumulator carries across steps
(`mosaic.Issuer.summed_window`): DeepSeek-V3's promotion interval for FP8 sums, 128."""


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
    default precision a launch multiplies as its operands' bf16 parts (`mosaic_gpu.formed_count`): exact,
    each step promoted, as those launches tell it from a TF32 product."""
    compute = jnp.dtype(compute)
    above = not asks_default_precision(precision, configured=True, dtype=compute)
    return Product(compute, formed or eight(compute) or promoted(above=above, outputs=outputs),
                   _refusal(compute, operands, above and not formed, precision), precision)


def promoted(*, above: bool, outputs: tuple) -> bool:
    """Whether a product promotes each depth step's partial apart (`exact_sums`): where an output is fp32,
    whose sums a 16-bit output's one rounding hides, and the product is asked above the default precision
    (`above`). At the default precision a 16-bit product's fp32 sums stay in the tensor cores, as cuBLAS's
    do, matching cuBLAS's accumulation error relative to float64 without the speed and tile-size overhead of
    `exact_sums` (row 4331). An underfilled wave's split of the contraction (`gemm.pricing.best_splits`)
    shortens each sum as cuBLAS's split-K does. An FP8 product promotes apart whatever its outputs
    (`declared`)."""
    return above and jnp.dtype(jnp.float32) in {jnp.dtype(dtype) for dtype in outputs}


def _refusal(compute: jnp.dtype, operands: tuple, above: bool, precision: jax.lax.PrecisionLike = None
             ) -> str | None:
    if _facts.x64():
        return "x64 widens the kernels' int32 group offsets"
    if not eight(compute) and not exact_products(precision, compute):
        return ("a declared dot algorithm narrows or widens the products, which the kernels multiply whole "
                "with fp32 sums")
    # An operand fp32 holds is no complex one and none wider (8-bit floats promote implicitly to nothing).
    if any(jnp.issubdtype(dtype, jnp.complexfloating) or jnp.dtype(dtype).itemsize > 4
           for dtype in (compute, *operands)):
        return "an operand fp32 does not hold, and the kernels sum gradients in fp32"
    if half(compute) or eight(compute):
        return None
    if compute != jnp.dtype(jnp.float32):
        return f"the kernels do not multiply in {compute.name}"
    return "fp32 products above the default precision, and the kernels multiply in TF32" if above else None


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


STEP_BYTES = 32
"""The contraction one tensor core instruction takes, in bytes of its operands: 16 of a 16-bit operand's
depth, 8 of TF32's and 32 of FP8's, at every generation the families issue (wgmma's, mma.sync's and tcgen05's
k)."""


@nested
def stepped_sum(lhs: jax.Array, rhs: jax.Array, acc: jax.Array | None = None) -> jax.Array:
    """`acc + lhs @ rhs` (`[M, K]` by `[K, N]`, fp32; `lhs @ rhs` where `acc` is None) as a tensor core's
    instructions sum it, the product an interpreted launch's register families issue in their place
    (`mosaic.Issuer.products` off a GPU): its contraction in the instruction's steps of `STEP_BYTES` of the
    wider operand, each step's products summed in float64 (exactly, of 8- and 16-bit operands) and rounded
    once to fp32 (the instruction's own sum), the steps added into the accumulator in order, an fp32 add each.
    XLA:CPU's dot sums in an order it chooses by shape, instruction set and flags: the recurrence template's
    initial memory's gradient, its products' sums over a chunk's tokens, read 2.32 times the portable math's
    distance from float64 under XLA's own dot (`import dew`'s policy, JAX 0.12.1.post6) and 1.41 times under
    YNNPACK's, 0.93 times so stated (scratch jsf10-probe3, the pin's last red). A nested program
    (`dew.nn.nested.nested`): within a staged kernel one program a shape, traced and lowered once, not inline
    at every product of an interpreted kernel (about 1,700 of an sm80 backward's 18k equations); it reads no
    context, so its jit keys hold every fact its sum depends on."""
    rows, depth = lhs.shape
    step = STEP_BYTES // max(jnp.dtype(lhs.dtype).itemsize, jnp.dtype(rhs.dtype).itemsize)
    steps = -(-depth // step)
    pad = steps * step - depth
    # Each operand widened exactly to fp32 (an 8-bit code, a 16-bit value, a subnormal included), padded
    # with zeros to whole steps, which add nothing.
    left = jnp.pad(widened_exactly(lhs, jnp.float32), ((0, 0), (0, pad))).reshape(rows, steps, step)
    right = jnp.pad(widened_exactly(rhs, jnp.float32), ((0, pad), (0, 0))).reshape(steps, step, -1)
    by_step = functools.partial(jax.lax.dot_general, dimension_numbers=(((2,), (1,)), ((1,), (0,))))
    sums = float64_sum(by_step, left, right, dtype=jnp.float32)
    return functools.reduce(jnp.add, (sums[index] for index in range(steps)),
                            *(() if acc is None else (acc,)))


BF16_LARGEST = float(jnp.finfo(jnp.bfloat16).max)
"""bf16's largest finite value, `(2 - 2^-7) 2^127`, an fp32 value."""

def parts(dtype) -> int:
    """The bf16 parts that hold `dtype`'s whole significand (`formed`), 8 bits each: one of bf16's, two of
    fp16's 11, three of fp32's 24 (fp16's and fp32's exponents within bf16's)."""
    return -(-(jnp.finfo(dtype).nmant + 1) // (jnp.finfo(jnp.bfloat16).nmant + 1))


_BF16_PARTS: dict[tuple[str, bool], int] = {}


def bf16_part_count(dtype=jnp.float32, *, accurate: bool = True) -> int:
    """bf16 parts for `dtype` operands via `dew.algebra.error.product_precision` (rows 5473, 11943).

    Non-fp32 operands return `parts(dtype)`. For fp32, resolves the cheapest bf16-split dot algorithm on
    the active target (`stated=programs.dot_algorithms(operand)` so GPU and TPU targets both resolve
    cleanly) and returns `DotArithmetic.parts` (3 when `accurate=True`, 1 when `accurate=False`)."""
    operand = jnp.dtype(dtype)
    if operand != jnp.float32:
        return parts(operand)
    from dew.algebra.error import product_precision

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


def bf16_parts(x: jax.Array, count: int, *, saturating: int,
               narrowed: Callable[[jax.Array], jax.Array] | None = None) -> Iterator[jax.Array]:
    """fp32 `x` as `count` bf16 parts, largest first, each the last's remainder rounded (exact) and formed
    only as it is taken, so a mainloop retiring each part's product before the next holds one part's
    registers: three sum to `x` exactly, two to 16 of its significand's bits. The first `saturating`
    saturate at bf16's largest (an fp32 value past it rounds to infinity in bf16, its remainder then NaN),
    the next parts taking the difference; on a finite `x` the later ones never reach it, so only a
    nonfinite one tells them apart. A saturating part is clipped then rounded, or `narrowed` where given:
    the same bits in one step (a kernel's one instruction a pair, `mosaic.Family.formed`)."""
    rest = x
    for index in range(count):
        if index >= saturating:
            part = rest.astype(jnp.bfloat16)
        elif narrowed is None:
            part = jnp.clip(rest, -BF16_LARGEST, BF16_LARGEST).astype(jnp.bfloat16)
        else:
            part = narrowed(rest)
        yield part
        if index + 1 < count:
            rest = rest - part.astype(jnp.float32)


def formed(x: jax.Array, count: int,
           narrowed: Callable[[jax.Array], jax.Array] | None = None) -> tuple[jax.Array, ...]:
    """`bf16_parts` of `x`, every part saturating (through `narrowed` where given), all formed at once."""
    return tuple(bf16_parts(x, count, saturating=count, narrowed=narrowed))


def whole(parts: Sequence[jax.Array]) -> jax.Array:
    """The value `parts` (a value's parts, largest first, `formed`'s) sum to, fp32, summed from the smallest
    up: each part the last's remainder, the sum is exact. Summed largest first, a finite value past bf16's
    largest by `2^120 - 2^111` or more took its leading two parts past fp32's, to infinity, before the third's
    negative remainder brought it back (rows 6842, 6866)."""
    found = parts[-1].astype(jnp.float32)
    for part in reversed(parts[:-1]):
        found = part.astype(jnp.float32) + found
    return found


@overload
def stacked(x: jax.Array, count: int) -> jax.Array: ...


@overload
def stacked(x: jax.ShapeDtypeStruct, count: int) -> jax.ShapeDtypeStruct: ...


def stacked(x: jax.Array | jax.ShapeDtypeStruct, count: int) -> jax.Array | jax.ShapeDtypeStruct:
    """fp32 `x` `[rows, ...]` as its `count` bf16 parts (`formed`) stacked along its first axis `[count *
    rows, ...]`, the largest first: an operand as a launch reads its parts (or its abstract spec)."""
    if isinstance(x, jax.ShapeDtypeStruct):
        return jax.ShapeDtypeStruct((count * x.shape[0], *x.shape[1:]), jnp.bfloat16, sharding=x.sharding)
    return jnp.concatenate(formed(x.astype(jnp.float32), count), 0)


def joined(x: jax.Array, count: int) -> jax.Array:
    """`stacked`'s inverse: the value `[rows, ...]` its `count` stacked parts sum to (`whole`)."""
    parts = x.astype(jnp.float32).reshape(count, x.shape[0] // count, *x.shape[1:])
    return whole(list(parts))


def orders(left: int, right: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """`terms` grouped by order, the sum of their parts' orders (terms of one magnitude), smallest first:
    what an order-grouped product (`Family.apart`'s `grouped`) accumulates together."""
    return tuple(tuple(group) for _, group in itertools.groupby(terms(left, right), key=sum))


def accumulators(left: int, right: int, *, grouped: bool) -> int:
    """The fresh accumulators a product of `left` and `right` parts takes apart (`Family.apart`): a term
    each, or an order each where `grouped`."""
    return len(orders(left, right)) if grouped else len(terms(left, right))


def terms(left: int, right: int) -> list[tuple[int, int]]:
    """The pairs `(i, j)` of two operands' parts (`formed`, `left` and `right` of them) a product of them
    issues, smallest first: those whose orders sum under the larger count, each part's bits beside the
    other's leading ones (three parts each, 24 bits of each operand's significand)."""
    count = max(left, right)
    return sorted(((i, j) for i, j in itertools.product(range(left), range(right)) if i + j < count),
                  key=lambda term: -sum(term))


class Transposed:
    """A register operand a product takes transposed, `value^T`: a mainloop stages it and reads the tile
    transposed, where a transpose of registers would move every element between threads."""

    def __init__(self, value: jax.Array):
        self.value = value

    @property
    def shape(self) -> tuple:
        return (*self.value.shape[:-2], self.value.shape[-1], self.value.shape[-2])


class Exact:
    """A register operand exact in a 16-bit dtype (a mask of zeros and ones): a mainloop stages it as one
    part, where an fp32 operand takes three."""

    def __init__(self, value: jax.Array):
        self.value = value

    @property
    def shape(self) -> tuple:
        return self.value.shape


@jax.tree_util.register_pytree_node_class
class Scaled:
    """A register operand stored scaled, its product taken back by `2**exponent` (traced: an fp16 part held
    at its tile's, or each row's, largest magnitude's scale; or a static number: a scaled walk's small
    weights, `attention_algebra.small_parts`): a mainloop issues its product into an accumulator of its own,
    which no unscaled product shares, and restores it. A pytree of both, so a branch's parts leave it
    (`lax.cond`)."""

    def __init__(self, value: jax.Array, exponent: jax.Array | float):
        self.value, self.exponent = value, exponent

    def tree_flatten(self):
        return (self.value, self.exponent), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        del aux
        return cls(*children)

    @property
    def shape(self) -> tuple:
        return self.value.shape


@dataclasses.dataclass(frozen=True, eq=False)
class Support:
    """Where a product's terms may be nonzero, as its caller states them statically: `left[r, k]` where its
    left operand's entries may be, `right[k, c]` its right's, `kept[r, c]` the outputs it reads (numpy bool,
    each its operand's shape). Its other terms are zero, so a product issued of its support alone
    (`mosaic.Issuer.products`' `support`) skips each instruction none of whose terms it holds: its kept
    outputs the whole product's bit for bit where every operand an instruction reads is finite as it reads
    it (staged and converted: a skipped zero times an infinity or a NaN was a NaN in the whole, and an
    earlier product's overflow is such an operand), up to the sign of a zero (an accumulator at -0 a skipped
    +0 left -0), its other outputs anything."""

    left: np.ndarray
    right: np.ndarray
    kept: np.ndarray
    _tiles: dict = dataclasses.field(default_factory=dict, init=False, repr=False)
    """`tiles`' masks by their geometry, each formed once however many parts' products read it."""

    def divides(self, rows: int, columns: int, depth: int) -> bool:
        """Whether tiles of `rows` by `columns` of its outputs and `depth` of its terms tile its product."""
        (m, k), n = self.left.shape, self.right.shape[1]
        return not (m % rows or n % columns or k % depth)

    def tiles(self, rows: int, columns: int, depth: int) -> np.ndarray:
        """`[M / rows, N / columns, K / depth]` bool: whether the instruction a product issues on a tile of
        `rows` by `columns` of its outputs and `depth` of its terms holds one of its support's; refused where
        those tiles do not tile it (`divides`)."""
        if not self.divides(rows, columns, depth):
            raise ValueError(f"tiles of {rows} x {columns} by {depth} do not tile a {self.left.shape[0]} x "
                             f"{self.right.shape[1]} product of depth {self.left.shape[1]}")
        geometry = (rows, columns, depth)
        if geometry not in self._tiles:
            terms = self.left[:, None, :] & self.right.T[None, :, :] & self.kept[:, :, None]
            m, n, k = terms.shape
            tiles = terms.reshape(m // rows, rows, n // columns, columns, k // depth, depth).any(
                axis=(1, 3, 5))
            tiles.setflags(write=False)
            self._tiles[geometry] = tiles
        return self._tiles[geometry]


class Shaped(Protocol):
    """An operand a product reads, its shape stated: a value, a tile in memory or a view of one."""

    @property
    def shape(self) -> tuple[int, ...]: ...


class Descending(NamedTuple):
    """The product `lhs @ rhs` named `name`, its contraction summed from its last depths to its first
    (`Issuer.descending`): over the tokens at and past a pair's own, a chunk's scores' gradient against its
    queries (`recurrence_algebra.memory_gradients`' keys' product), whose terms fall with their token's
    decay from the pair's own, so the smallest meet first. Summed from the first, each later term rounds
    onto the pair's own at its size: a Mamba-2 rated scan's keys' gradient, trained under the accurate forms
    over 128-token chunks, lay 1.82 times the recurrence's distance from float64, 0.94 times summed from
    the last of its 16-row steps (private/rec-ratedqk-6, ledger 17126)."""

    name: str
    lhs: Shaped
    rhs: Shaped


class Blocks:
    """`count` products named `name` to sum, `left(j) @ right(j)` a block `j` (tiles in memory): one a
    block, which a mainloop may issue as a loop over `j`, its operands' fragments loaded a block at a time
    (`operands.Issuer.summed`), where unrolled ptxas held every block's at once. `count` an int, or a
    traced count (a looped walk's, its blocks to a traced row's diagonal): a traced count always loops
    (`Issuer._entries`). `descending`: the blocks summed from the last to the first, each block's a
    `Descending` product."""

    def __init__(self, name: str, left: Callable, right: Callable, count: int | jax.Array, *,
                 descending: bool = False):
        self.name, self.left, self.right, self.count = name, left, right, count
        self.descending = descending
