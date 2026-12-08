"""The convolution Dew's models build on: `flax.linen.Conv` with its input,
output and kernel placed so that XLA partitions it correctly.

XLA's SPMD partitioner (jax 0.11.2) scales a convolution's kernel gradient by
a power of two where a mesh axis holds the input or output replicated: it
splits the gradient over one axis and all-reduces over every device, so the
replicas add the same partial again (a batch over data with output rows over
sequence doubles it). The gradient is right when input and output are split
over every mesh axis or none; 1x1 convolutions, dot_generals and the input
and bias gradients are right throughout. The same partitioner computes the
output wrong where one axis splits the image rows or columns (a halo) and
another the kernel's input features (23.9 off on an 8x8 3x3 over a 2x2 CPU
mesh), so a kernel is used whole, as FSDP gathers a layer's weights. Both
are https://github.com/openxla/xla/issues/49382 and
https://github.com/AshishKumar4/dew/issues/4.

On TPU, XLA's space-to-batch rewrite corrupts a convolution feeding a strided
2D convolution at small batches (Dew issue #5), so a barrier sits at the
strided convolution's input, whatever the global batch, since a shard's may
be small; its derivative and batching rules are identities.

A dilated 3x3 depthwise convolution runs on CUDA in the form measured faster
for its dtype, since cuDNN's dilated grouped kernels are slow: in bf16 as an
undilated one over its interleaved grids (`_polyphase_depthwise_3x3`), whose
forward and VJP on the RTX 4080 at 16x16x768, batch 16, take 0.097 ms at
dilation 2 against 0.31 ms as nine shifted products, the 176M hybrid DiT's
bf16 step 70.2 ms against 75.3; in fp32 as those nine products held in memory
(`_materialized_depthwise_3x3`), where cuDNN's grouped direct kernels make the
polyphase form slower (docs/performance.md, `tools/benchmark_depthwise.py`).
Accumulation stays fp32 and ordinary JAX differentiation keeps higher-order
derivatives; other backends use lax, as does a convolution a Qwix rule
quantizes (`dew.quantization`).
"""

import functools
import math
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.linen.dtypes import promote_dtype
from flax.linen.linear import PromoteDtypeFn, canonicalize_padding
from flax.typing import ConvGeneralDilatedT
from jax.extend import core
from jax.interpreters import ad, batching, mlir
from jax.sharding import PartitionSpec as P
from jax.typing import DTypeLike

from dew.mesh import SEQUENCE_AXIS, logical_spec, mesh_axes

from . import programs
from .derivatives import Realization, Statement, bind
from .flops import conv_flops
from .precision import at_least_fp32, biased, exact_products
from .sharding import auto_part, constrained, placed_axes

# A linear boundary must survive in tangents and cotangents too: dropping it
# from either leaves the same convolution chain open to the faulty rewrite.
_barrier_p = core.Primitive("dew_conv_barrier")
_barrier_p.def_impl(lambda x: x)
_barrier_p.def_abstract_eval(lambda x: x)
mlir.register_lowering(
    _barrier_p, mlir.lower_fun(jax.lax.optimization_barrier, multiple_results=False))
ad.deflinear(_barrier_p, lambda cotangent: (_barrier_p.bind(cotangent),))
batching.defvectorized(_barrier_p)
# Each position its own, as its batching states: what the analyses of a program's positions read.
programs.register_positionwise(_barrier_p)


def _per_axis(value: int | Sequence[int] | None, rank: int) -> tuple[int, ...]:
    """A convolution's per-axis option (its strides or a dilation) over `rank` spatial axes: one value for
    every axis, each axis's own, or None for one."""
    value = 1 if value is None else value
    return (value,) * rank if isinstance(value, int) else tuple(value)


def _barrier(x: jax.Array) -> jax.Array:
    return _barrier_p.bind(x)


def _whole(kernel: jax.Array) -> jax.Array:
    """`kernel` placed whole on every device (the module docstring's second
    bug), where a constraint places anything (`sharding.constrained`). Outside a
    pipeline's stage, a convolution runs on every stage, and the stage axis
    replicating its input and output doubled its kernel gradient as the first
    bug does (a JEPA's patch embedding over stage 2 and sequence 2,
    tests/test_stage_blocks.py), so the stage axis counts like any other there."""
    return constrained(kernel, P())


def _promoted_whole(*arrays: jax.Array | None, dtype: DTypeLike | None = None,
                    inexact: bool = True) -> list[jax.Array | None]:
    """flax's dtype promotion of a convolution's input, kernel and bias,
    with the kernel then placed whole (`_whole`)."""
    inputs, kernel, bias = promote_dtype(*arrays, dtype=dtype, inexact=inexact)
    return [inputs, _whole(kernel), bias]


def _unreplicated(x: jax.Array, spatial: int) -> jax.Array:
    """`x` `[*batch, *spatial, features]` constrained so that every mesh
    axis above size one splits it: the first batch dimension as
    `activation_batch` splits rows, then every other automatic axis the first
    later dimension it divides, the sequence axis first (a patch embedding's
    rows already sit where its tokens go) and the features last; an axis that
    divides nothing replicates. Inside a pipeline's stage the stage axis is
    left to its vmap, and with no automatic axis above one `x` is left as it is."""
    mesh = jax.sharding.get_abstract_mesh()
    automatic = [] if mesh.empty else placed_axes(mesh)
    if not automatic:
        return x
    batched = x.ndim > spatial + 1
    rows = auto_part(logical_spec(("activation_batch",), x.shape[:1]), mesh) if batched else P()
    entries: list[list[str]] = [list(mesh_axes(rows[0])) if rows else []]
    entries += [[] for _ in x.shape[1:]]
    for axis in sorted(automatic, key=lambda axis: axis != SEQUENCE_AXIS):
        if axis in entries[0]:
            continue
        for dimension in range(1 if batched else 0, x.ndim):
            held = math.prod(mesh.shape[other] for other in entries[dimension])
            if x.shape[dimension] % (held * mesh.shape[axis]) == 0:
                entries[dimension].append(axis)
                break
        else:
            return constrained(x, P())
    return constrained(x, P(*(tuple(entry) if entry else None for entry in entries)))


def _polyphase_depthwise_3x3(lhs: jax.Array, rhs: jax.Array, dilation: int, precision=None) -> jax.Array:
    """The dilated depthwise convolution as an undilated one over its
    `dilation ** 2` interleaved grids.

    A pixel's dilated taps are its neighbours in the grid of pixels that
    share its row and column residues modulo `dilation`, so the image splits
    into those grids along the batch, each grid takes the dilation-1
    convolution with its own zero border, and the grids interleave back.
    The image is padded with zeros to a multiple of `dilation` first, which
    are the zeros 'SAME' padding reads there anyway. The convolution sums in
    at least fp32 at the layer's `precision`, or the run's where it states
    none (`Numerics.matmul`: `ACCURATE`'s exact float32), so bf16 rounds once,
    from fp32 (row 12920)."""
    batch, height, width, features = lhs.shape
    rows, columns = -(-height // dilation), -(-width // dilation)
    padded = jnp.pad(lhs, ((0, 0), (0, rows * dilation - height), (0, columns * dilation - width), (0, 0)))
    grids = padded.reshape(batch, rows, dilation, columns, dilation, features).transpose(0, 2, 4, 1, 3, 5)
    output = jax.lax.conv_general_dilated(
        grids.reshape(batch * dilation * dilation, rows, columns, features), rhs, (1, 1), 'SAME',
        dimension_numbers=('NHWC', 'HWIO', 'NHWC'), feature_group_count=features, precision=precision,
        preferred_element_type=at_least_fp32(lhs.dtype)).astype(lhs.dtype)
    output = output.reshape(batch, dilation, dilation, rows, columns, features).transpose(0, 3, 1, 4, 2, 5)
    return output.reshape(batch, rows * dilation, columns * dilation, features)[:, :height, :width]


def _taps(padded: jax.Array, kernel: jax.Array, dilation: int, height: int, width: int) -> list[jax.Array]:
    """The depthwise convolution's nine fp32 products, in the kernel's row-major order: each tap of the
    padded input, shifted by its row and column times `dilation`, times the kernel's weight there, which
    `_materialized_depthwise_3x3` sums as it rounds."""
    return [padded[:, row * dilation:row * dilation + height, column * dilation:column * dilation + width, :]
            * kernel[row, column, 0] for row in range(3) for column in range(3)]


def _accumulated(total: jax.Array, products: Sequence[jax.Array]) -> jax.Array:
    """`total` plus each of `products` in order, one fp32 add at a time: the materialized depthwise
    form's accumulation onto its seed."""
    for product in products:
        total = total + product
    return total


def _materialized_depthwise_3x3(lhs: jax.Array, rhs: jax.Array, dilation: int) -> jax.Array:
    """The depthwise convolution's taps (`_taps`) summed onto zeros, its fp32 input, kernel and output
    held in memory (`_barrier`, in the cotangents too), so XLA fuses the products and their weight
    reductions into kernels of their own rather than into a neighbour's.

    CUDA runs a dilated one in this form in fp32 and in the polyphase form
    in bf16: the 176M hybrid DiT's training step on an RTX 4080, ms, with
    each form for its dilation-2 and -3 layers (docs/performance.md):

        dtype   batch   polyphase   this form
        bf16      16       60.1        65.4
        bf16      32      100.6       107.0
        fp32      16      105.9       101.6
        fp32      32      265.6       254.5

    In fp32 cuDNN runs the polyphase convolutions with its grouped direct
    kernels, 3.8 ms of the 5.2 ms a b16 step spent in those layers, and the
    interleaving transposes 1.3 ms more."""
    height, width = lhs.shape[1:3]
    border = ((0, 0), (dilation, dilation), (dilation, dilation), (0, 0))
    padded = jnp.pad(_barrier(lhs.astype(jnp.float32)), border)
    # Onto a positive zero, as the form has summed: XLA:CUDA, where this form runs, drops it (A100 and
    # H100), so an output whose nine taps are all negative zero is the sum's negative zero.
    products = _taps(padded, _barrier(rhs.astype(jnp.float32)), dilation, height, width)
    return _barrier(_accumulated(jnp.zeros(lhs.shape, jnp.float32), products)).astype(lhs.dtype)


def _conv_general_dilated(
        lhs: jax.Array, rhs: jax.Array, window_strides: Sequence[int],
        padding: str | Sequence[tuple[int, int]], lhs_dilation: Sequence[int] | None = None,
        rhs_dilation: Sequence[int] | None = None,
        dimension_numbers: jax.lax.ConvGeneralDilatedDimensionNumbers = None,
        feature_group_count: int = 1, batch_group_count: int = 1,
        precision: jax.lax.PrecisionLike = None,
        preferred_element_type: DTypeLike | None = None,
        out_sharding: jax.sharding.NamedSharding | None = None, *,
        dilated: Callable[[jax.Array, jax.Array, int], jax.Array] | None = None) -> jax.Array:
    """`lax.conv_general_dilated` with Dew's depthwise forms. A dilated 3x3
    depthwise one runs on CUDA as `dilated(x, kernel, dilation)`, by default
    the form measured faster for its dtype; `tools/benchmark_depthwise.py`
    passes lax's own to time against it."""

    def convolve(x: jax.Array, w: jax.Array) -> jax.Array:
        return jax.lax.conv_general_dilated(
            x, w, window_strides, padding, lhs_dilation=lhs_dilation, rhs_dilation=rhs_dilation,
            dimension_numbers=dimension_numbers, feature_group_count=feature_group_count,
            batch_group_count=batch_group_count, precision=precision,
            preferred_element_type=preferred_element_type, out_sharding=out_sharding)

    dilation = (1, 1) if rhs_dilation is None else tuple(rhs_dilation)
    if (lhs.ndim == rhs.ndim == 4 and rhs.shape[:3] == (3, 3, 1)
            and lhs.shape[-1] == rhs.shape[-1] == feature_group_count
            and tuple(window_strides) == (1, 1)
            and (lhs_dilation is None or tuple(lhs_dilation) == (1, 1))
            and dilation in ((1, 1), (2, 2), (3, 3))
            and (padding == 'SAME' or padding == ((dilation[0], dilation[0]),) * 2)
            and batch_group_count == 1 and preferred_element_type is None and out_sharding is None
            and lhs.dtype == rhs.dtype and lhs.dtype in (jnp.float32, jnp.bfloat16)
            # The forms multiply exactly and sum in fp32: a declaration narrowing the operands goes to lax.
            and exact_products(precision, lhs.dtype)
            and jax.lax.conv_dimension_numbers(lhs.shape, rhs.shape, dimension_numbers)
            == jax.lax.ConvDimensionNumbers((0, 3, 1, 2), (3, 2, 0, 1), (0, 3, 1, 2))):
        # bf16 is faster polyphase, fp32 materialized (`_materialized_depthwise_3x3`).
        if dilated is None:
            # The layer's own precision rides with the polyphase form; the materialized one is exact.
            dilated = (functools.partial(_polyphase_depthwise_3x3, precision=precision)
                       if lhs.dtype == jnp.bfloat16 else _materialized_depthwise_3x3)
        return jax.lax.platform_dependent(
            lhs, rhs, cuda=convolve if dilation[0] == 1 else lambda x, w: dilated(x, w, dilation[0]),
            default=convolve)
    numbers = jax.lax.conv_dimension_numbers(lhs.shape, rhs.shape, dimension_numbers)
    # Float32 operands and results alone, the route measured: a 16-bit convolution's partials would round to
    # its dtype before the tree sums them, where its one convolution sums the whole contraction wide first.
    # An empty convolution (no channels on either side, or none to read) has no contraction to split.
    if (feature_group_count == 1 and batch_group_count == 1 and out_sharding is None
            and lhs.dtype == rhs.dtype == jnp.float32
            and preferred_element_type in (None, jnp.float32) and lhs.size and rhs.size
            and max(_channel_blocks(rhs, numbers.rhs_spec[1], numbers.rhs_spec[2:]),
                    _channel_blocks(rhs, numbers.rhs_spec[0], numbers.rhs_spec[2:])) > 1):
        return jax.lax.platform_dependent(
            lhs, rhs, cpu=lambda x, w: _channel_blocked(convolve, x, w, numbers), default=convolve)
    return convolve(lhs, rhs)


CHANNEL_BLOCK_TERMS = 64
"""The terms of a convolution's contraction a CPU sums in one partial (`_channel_blocks`): its channel blocks
are the power of two that holds each partial nearest this many terms, which on a Zen 3 EPYC held a VAE
encoder's convolutions' outputs, input gradients and weight gradients at or below torch's error from float64,
where XLA:CPU's one in-order sum sat past check 1's bound (rows 15316, 15317)."""


def _channel_blocks(rhs: jax.Array, channels: int, window: Sequence[int]) -> int:
    """How many blocks a CPU splits a convolution's `channels` axis of its kernel `rhs` into: the power of two
    nearest the axis's contraction length (its channels times the `window`'s positions) over
    `CHANNEL_BLOCK_TERMS`, at least one and at most the largest power of two no greater than the channels (a
    count the tree sums whole; `_channel_blocked` pads uneven blocks); the input channels' length is the
    output's contraction, the output channels' the input gradient's."""
    terms = rhs.shape[channels] * math.prod(rhs.shape[axis] for axis in window)
    blocks = 2 ** max(0, round(math.log2(max(terms / CHANNEL_BLOCK_TERMS, 1))))
    return min(blocks, 1 << (rhs.shape[channels].bit_length() - 1))


def _tree_summed(count: int, partial: Callable[[jax.Array], jax.Array]) -> jax.Array:
    """The pairwise tree sum of `partial(block)` over the `count` blocks (a power of two, every block summed),
    `((0 + 1) + (2 + 3)) + ...`, in one scan whose body is one partial, so a program compiles two partials
    whatever the count (the first block's, which types the stack, and the body's): the sums still waiting for
    their right halves stand on a stack as a binary counter carries (level l holding a sum of 2^l blocks),
    and each block's partial takes, as their right half, the sums of the levels its trailing ones name,
    lowest first, and waits at the level above them; the whole sum lands on the stack's last level at the
    last block. The stack is typed as the first block's partial (its shape, its sharding under an explicit
    mesh, its varying axes in a shard map), its levels above the first zeros no block reads before one writes
    them."""
    first = partial(jnp.int32(0))
    if count == 1:
        return first
    levels = count.bit_length() - 1
    zero = jnp.where(jnp.zeros((), bool), first, 0)

    def step(waiting: jax.Array, block: jax.Array) -> tuple[jax.Array, None]:
        # The trailing ones of `block`: the lowest clear bit's power of two, less one, counted.
        ones = jax.lax.population_count((~block & (block + 1)) - 1)
        value = jax.lax.fori_loop(0, ones, lambda level, value: waiting[level] + value, partial(block))
        return waiting.at[ones].set(value), None

    waiting, _ = jax.lax.scan(step, jnp.stack([first, *(zero,) * levels]),
                              jnp.arange(1, count, dtype=jnp.int32))
    return waiting[levels]


def _channel_blocked(convolve: Callable[[jax.Array, jax.Array], jax.Array], x: jax.Array, w: jax.Array,
                     numbers: jax.lax.ConvDimensionNumbers) -> jax.Array:
    """`convolve(x, w)` as a CPU sums it accurately: XLA:CPU accumulates a convolution's whole channel
    contraction in order, which on a Zen 3 EPYC sat past check 1's bound from torch's error from float64 in
    Diffusers' VAE encoder (rows 15316, 15317). Here the result is the tree sum (`_tree_summed`) of the
    partial convolutions of the input channels' blocks (`_channel_blocks` of the input channels), each an
    in-order sum of about `CHANNEL_BLOCK_TERMS` terms. Its reverse mode sums the input gradient alike, the
    tree sum of each output block's own (`_channel_blocks` of the output channels, the input gradient's
    contraction), and takes the kernel gradient as the one convolution's, whose contraction (the batch and
    the positions) the channels do not block. Each sum is one scan over its blocks, so the program compiles
    two partial convolutions a sum, not one a block. A launch bound to the one convolution as its meaning
    (`derivatives.bind`: its forward mode and every order above the first the meaning's): a result, or a
    reverse pass's cotangents, its partials take past float32's range where the one convolution's terms
    cancel in its own order is the one convolution's, which runs then alone."""
    inputs, outputs = numbers.rhs_spec[1], numbers.rhs_spec[0]
    window = numbers.rhs_spec[2:]

    def blocks(count: int, *placed: tuple[jax.Array, int]) -> Callable[[jax.Array], tuple[jax.Array, ...]]:
        """Each of `placed`'s arrays' `count` equal blocks along its axis, by block index: a channel count
        `count` does not divide padded with zero channels at its end, which add exact zeros (a padded input
        channel meets a padded kernel row)."""
        width = -(-placed[0][0].shape[placed[0][1]] // count)
        padded = [(jnp.pad(array, [(0, width * count - array.shape[axis]) if index == axis else (0, 0)
                                   for index in range(array.ndim)]), axis) for array, axis in placed]
        return lambda block: tuple(jax.lax.dynamic_slice_in_dim(array, block * width, width, axis)
                                   for array, axis in padded)

    def summed(x: jax.Array, w: jax.Array) -> jax.Array:
        count = _channel_blocks(w, inputs, window)
        block = blocks(count, (x, numbers.lhs_spec[1]), (w, inputs))
        return _tree_summed(count, lambda index: convolve(*block(index)))

    def input_cotangent(x: jax.Array, w: jax.Array, arrived: jax.Array) -> jax.Array:
        count = _channel_blocks(w, outputs, window)
        block = blocks(count, (w, outputs), (arrived, numbers.out_spec[1]))

        def partial(index: jax.Array) -> jax.Array:
            kernel, cotangent = block(index)
            return jax.vjp(lambda value: convolve(value, kernel), x)[1](cotangent)[0]

        return _tree_summed(count, partial)

    def forward(x: jax.Array, w: jax.Array) -> tuple[jax.Array, tuple[jax.Array]]:
        # The blocked sum where every entry is finite, saved as the reverse pass's choice too.
        blocked = summed(x, w)
        finite = jnp.all(jnp.isfinite(blocked))
        return jax.lax.cond(finite, lambda: blocked, lambda: convolve(x, w)), (finite,)

    def pulled(saved: tuple[jax.Array], operands: tuple[jax.Array, jax.Array], cotangent,
               live: tuple[int, ...]) -> tuple[jax.Array, ...]:
        # The live operands' cotangents: the blocked sums' where the forward kept its own and every one of
        # them is finite, else the one convolution's, as the forward took it where it fell back.
        (finite,) = saved
        (arrived,) = jax.tree.leaves(cotangent)
        x, w = operands
        # The live operands alone moving, the others held: no frozen operand's cotangent is formed.
        moving, fill = programs.holes(operands, [index in live for index in range(len(operands))])

        def whole() -> tuple[jax.Array, ...]:
            return tuple(jax.vjp(lambda *values: convolve(*fill(values)), *moving)[1](arrived))

        def blocked() -> tuple[jax.Array, ...]:
            kept = tuple(input_cotangent(x, w, arrived) if index == 0
                         else jax.vjp(lambda kernel: convolve(x, kernel), w)[1](arrived)[0]
                         for index in range(len(operands)) if index in live)
            held = jnp.ones((), bool)
            for each in kept:
                held = held & jnp.all(jnp.isfinite(each))
            return jax.lax.cond(held, lambda: kept, whole)

        return jax.lax.cond(finite, blocked, whole)

    return bind(Statement("test_a_cpu_channel_blocked_convolution_holds_every_order", meaning=convolve),
                Realization(lambda x, w: forward(x, w)[0], launch=True, pulled=pulled, forward=forward))(x, w)


def _placed(inputs: jax.Array, spatial: int, strides: Sequence[int],
            convolve: Callable[[jax.Array], jax.Array]) -> jax.Array:
    """`convolve(inputs)` with its input and output split over every mesh
    axis (the module docstring's first bug) and, on TPU, a barrier at a
    strided 2D convolution's input (its third)."""
    inputs = _unreplicated(inputs, spatial)
    if spatial == 2 and any(stride > 1 for stride in strides):
        inputs = jax.lax.platform_dependent(inputs, tpu=_barrier, default=lambda x: x)
    return _unreplicated(convolve(inputs), spatial)


def convolution(inputs: jax.Array, kernel: jax.Array, padding: Sequence[tuple[int, int]],
                out_dtype: DTypeLike | None = None) -> jax.Array:
    """`Conv`'s stride-1 convolution of `inputs` `[batch, *spatial, features]`
    by a `[*spatial, in, out]` kernel of the inputs' dtype that the caller
    holds, placed and dispatched as `Conv` places and dispatches its own:
    the product of a layer that transforms its kernel first
    (`dew.nn.mp.MPConv`). `out_dtype` is the dtype it sums and returns in,
    the inputs' where None (a model's output head: `output_dtype`)."""
    spatial = kernel.ndim - 2
    letters = "HWD"[:spatial]
    return _placed(inputs, spatial, (1,) * spatial, lambda x: _conv_general_dilated(
        x, _whole(kernel), (1,) * spatial, padding,
        dimension_numbers=(f"N{letters}C", f"{letters}IO", f"N{letters}C"), preferred_element_type=out_dtype))


class Conv(nn.Conv):
    """Flax's convolution with safe placement, backend-specific depthwise work
    and its bias gradient summed at fp32.

    The kernel is placed where Flax reads its promoted operands, through
    `promote_dtype`. Parameters and names remain Flax's, so checkpoints do
    not change. Other grouped and ordinary convolutions remain lax calls.

    The call is flax 0.12's, its padding, batch flattening, mask and
    promotion alike, with the bias added by `biased`: flax adds it in its
    storage dtype after the product, so JAX sums a bfloat16 bias's gradient
    over every output position in bfloat16 (jax-ml/jax#30310), where torch's
    convolution sums it in float32 (`dew.nn.dense` says the same of a dense
    layer's).
    """

    promote_dtype: PromoteDtypeFn = _promoted_whole
    conv_general_dilated: ConvGeneralDilatedT | None = _conv_general_dilated

    @nn.nowrap
    def spatial_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        """The native convolution's output geometry, without allocating its arrays, as `__call__` computes
        it: an input padded by wrapping, reflecting or causally first, or as stated or as 'SAME' pads it,
        and read by the dilated kernel at its strides; an input dilated (`input_dilation`, its extent
        `(size - 1) * rate + 1`) padded by the amounts stated, and refused padded by name, as
        `lax.conv_general_dilated` computes none so (ledger 4399)."""
        kernel = (self.kernel_size,) if isinstance(self.kernel_size, int) else tuple(self.kernel_size)
        strides, rates = _per_axis(self.strides, len(kernel)), _per_axis(self.input_dilation, len(kernel))
        effective = tuple((tap - 1) * rate + 1 for tap, rate in zip(
            kernel, _per_axis(self.kernel_dilation, len(kernel)), strict=True))
        padding = canonicalize_padding(self.padding, len(kernel))
        if isinstance(padding, str) and any(rate != 1 for rate in rates):
            raise ValueError(f"a convolution over an input dilated by {rates} pads it by amounts stated, "
                             f"not {padding!r}, as lax.conv_general_dilated pads it")
        spatial = shape[:-1]
        if padding in ('CIRCULAR', 'REFLECT', 'CAUSAL'):
            # `__call__` pads the undilated input by the dilated kernel's extent less one, then reads it
            # VALID.
            spatial = tuple(size + tap - 1 for size, tap in zip(spatial, effective, strict=True))
            padding = 'VALID'
        extents = tuple((size - 1) * rate + 1 for size, rate in zip(spatial, rates, strict=True))
        if padding == 'SAME':
            sizes = tuple((size + step - 1) // step for size, step in zip(spatial, strides, strict=True))
            return (*sizes, self.features)
        if padding == 'VALID':
            padding = ((0, 0),) * len(kernel)
        if isinstance(padding, str):
            raise ValueError(f"padding {padding!r} is none a convolution reads")
        sizes = tuple((extent + sum(pad) - tap) // step + 1
                      for extent, tap, step, pad in zip(extents, effective, strides, padding, strict=True))
        return (*sizes, self.features)

    @nn.nowrap
    def model_flops(self, lengths, input_channels: int) -> float:
        """Learned convolution products at the caller's real output positions."""
        taps = self.kernel_size if isinstance(self.kernel_size, int) else math.prod(self.kernel_size)
        return conv_flops(lengths, input_channels, self.features, taps, groups=self.feature_group_count)

    @nn.compact
    def __call__(self, inputs: jax.Array) -> jax.Array:
        kernel_size = (self.kernel_size,) if isinstance(self.kernel_size, int) else tuple(self.kernel_size)
        spatial = len(kernel_size)
        strides = 1 if self.strides is None else self.strides
        strides = (strides,) * spatial if isinstance(strides, int) else tuple(strides)
        return _placed(inputs, spatial, strides, lambda placed: self._convolved(placed, kernel_size))

    @nn.nowrap
    def _convolved(self, inputs: jax.Array, kernel_size: tuple[int, ...]) -> jax.Array:
        """Flax's shared-weight convolution of `inputs`, its bias added by `biased`: `flax.linen.linear._Conv
        .__call__` at flax v0.12.10 (google/flax d1f0d69b49a4f208e0a854039d7914c1c7c431e3, Apache License
        2.0, Copyright 2024 The Flax Authors), its unshared-weight path dropped and its bias added at fp32
        (`biased`: a bf16 cotangent's bias gradient summed in fp32, where JAX's broadcast-add transpose sums
        it in its dtype). Flax's own extension point (`conv_general_dilated`, `conv_general_dilated_cls`)
        replaces the convolution alone, its `__call__` adding the bias after it, so the call is copied here
        (ledger 5625); delete it for `nn.Conv`'s own call once a Flax release Dew pins adds the bias through
        a hook of its own."""
        # Every batch dimension in one, as flax convolves them.
        batch_dims = inputs.ndim - len(kernel_size) - 1
        batch_shape = inputs.shape[:batch_dims]
        if batch_dims != 1:
            inputs = jnp.reshape(inputs, (-1, *inputs.shape[batch_dims:]))
        strides, input_dilation, kernel_dilation = (
            _per_axis(option, len(kernel_size))
            for option in (self.strides, self.input_dilation, self.kernel_dilation))
        padding = canonicalize_padding(self.padding, len(kernel_size))
        if padding in ('CIRCULAR', 'REFLECT'):
            dilated = [(size - 1) * rate + 1 for size, rate in zip(kernel_size, kernel_dilation, strict=True)]
            pads = [(0, 0), *(((size - 1) // 2, size // 2) for size in dilated), (0, 0)]
            inputs = jnp.pad(inputs, pads, mode='wrap' if padding == 'CIRCULAR' else 'reflect')
            padding = 'VALID'
        elif padding == 'CAUSAL':
            if len(kernel_size) != 1:
                raise ValueError('Causal padding is only implemented for 1D convolutions.')
            inputs = jnp.pad(inputs, [(0, 0), (kernel_dilation[0] * (kernel_size[0] - 1), 0), (0, 0)])
            padding = 'VALID'
        width = inputs.shape[-1]
        if width % self.feature_group_count:
            raise ValueError(f"{width} input features do not split into {self.feature_group_count} groups")
        kernel_shape = (*kernel_size, width // self.feature_group_count, self.features)
        if self.mask is not None and self.mask.shape != kernel_shape:
            raise ValueError('Mask needs to have the same shape as weights. '
                             f'Shapes are: {self.mask.shape}, {kernel_shape}')
        kernel = self.param('kernel', self.kernel_init, kernel_shape, self.param_dtype)
        if self.mask is not None:
            kernel *= self.mask
        bias = (self.param('bias', self.bias_init, (self.features,), self.param_dtype)
                if self.use_bias else None)
        promoted, kernel, bias = self.promote_dtype(inputs, kernel, bias, dtype=self.dtype)
        if promoted is None or kernel is None:
            raise ValueError("a convolution's promotion must return its input and kernel")
        if self.conv_general_dilated_cls is not None:
            convolve = self.conv_general_dilated_cls()
        elif self.conv_general_dilated is not None:
            convolve = self.conv_general_dilated
        else:
            convolve = jax.lax.conv_general_dilated
        # Channels last, as flax lays them out: [N, *spatial, C] and a [*spatial, I, O] kernel.
        ndim = promoted.ndim
        lhs = (0, ndim - 1, *range(1, ndim - 1))
        dimensions = jax.lax.ConvDimensionNumbers(lhs, (ndim - 1, ndim - 2, *range(ndim - 2)), lhs)
        y = convolve(promoted, kernel, strides, padding, lhs_dilation=input_dilation,
                     rhs_dilation=kernel_dilation, dimension_numbers=dimensions,
                     feature_group_count=self.feature_group_count, precision=self.precision)
        if bias is not None:
            # The convolution rounds to its dtype and the bias adds as flax's do; its gradient sums at
            # fp32 (`biased`).
            y = biased(y, bias)
        return y if batch_dims == 1 else jnp.reshape(y, (*batch_shape, *y.shape[1:]))
