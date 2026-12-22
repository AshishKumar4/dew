"""Dew: `gemm`'s arithmetic in XLA, the template's portable mainloop (docs/design/kernel-templates.md's
`xla_mainloop`): the program a call runs where no launch takes it, and every derivative's tangent."""

import dataclasses
import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax.typing import PrecisionLike

from dew.nn.kernels import xla_products
from dew.nn.kernels.templates.gemm import gather_rows, hooks, quantized, routed_rows, scattered, sides
from dew.nn.precision import accumulated, at_least_fp32
from dew.nn.precision_values import effective_precision, precision_names
from dew.nn.sharding import explicit_spec


@dataclasses.dataclass(frozen=True)
class XlaConfig:
    """The plain-JAX mainloop's config (`xla_mainloop`): whether the matrices lie `[groups, width, depth]`
    (`transpose_rhs`), the products' `precision`, the dtype the operands round to before them (`compute`,
    None for their own), whether the call is `dense` (one group of every row), and whether a primal-only
    CUDA XLA fallback may emit a direct bf16 dot (`direct_bf16`, never set on a differentiated `portable`
    program so JVPs still sum in fp32 before rounding)."""

    transpose_rhs: bool
    precision: PrecisionLike
    compute: jnp.dtype | None = None
    dense: bool = False
    direct_bf16: bool = False


_PLAIN_PRECISIONS = frozenset({'DEFAULT', 'HIGH', 'HIGHEST'})
"""Precision levels (`precision_names`) naming no explicit dot algorithm (`direct_dtype`)."""


def _local_contraction(lhs, lhs_axis: int, rhs, rhs_axis: int) -> bool:
    """Whether a dense contraction of `lhs` along `lhs_axis` against `rhs` along `rhs_axis` runs whole on
    each device, with no SPMD partial reduction across devices: neither the context mesh nor either operand's
    sharding carries an automatic axis larger than one device (`auto_axes`), no Explicit axis splits either
    operand's contracting dimension (`explicit_spec`)."""
    meshes = [jax.sharding.get_abstract_mesh()]
    for operand, axis in ((lhs, lhs_axis), (rhs, rhs_axis)):
        meshes.append(jax.typeof(operand).sharding.mesh)
        placed = explicit_spec(operand)
        if placed is not None and axis < len(placed.spec) and placed.spec.partitions[axis] is not None:
            return False
    return not any(mesh.shape[axis] > 1 for mesh in meshes for axis in mesh.auto_axes)


def _local_extent(operand, contracted: int) -> int:
    """The elements of `operand` along its axes but `contracted` each device holds: its extents over the
    mesh axes an explicit placement splits each by (`explicit_spec`), as XLA's partitioner leaves the dot
    each device runs."""
    placed = explicit_spec(operand)
    mesh = jax.typeof(operand).sharding.mesh
    extent = 1
    for axis, size in enumerate(operand.shape):
        if axis == contracted:
            continue
        entry = None if placed is None or axis >= len(placed.spec) else placed.spec.partitions[axis]
        names = () if entry is None else (entry,) if isinstance(entry, str) else tuple(entry)
        extent *= size // math.prod(mesh.shape[name] for name in names)
    return extent


def direct_dtype(lhs, lhs_axis: int, rhs, rhs_axis: int, out_dtype, precision: jax.lax.PrecisionLike, wide):
    """Output dtype for a primal-only CUDA dense XLA dot (`xla_mainloop`, `_gemm_t`, row 12898): bfloat16
    directly, XLA's own dense bf16 dot (Dense's, the reference's arithmetic), where both operands
    and the output are bfloat16, neither the call nor `jax_default_matmul_precision` asks for an explicit dot
    algorithm (`_PLAIN_PRECISIONS`), and no partitioning the trace sees splits the contraction
    (`_local_contraction`): cuBLASLt then accumulates in fp32 and stores bf16, no fp32 temporary or trailing
    convert breaking a downstream reduction's fusion, with whatever the reference's own dot does past that (a
    split only lowering applies, cuBLASLt's split-K reduction). A product of one row or column a device
    (`_local_extent`) stays `wide`: XLA reduces it as a vector, its products rounded to the dot's dtype
    before their sum. Every derivative's tangent (`portable`) keeps the fp32 product and its one rounding;
    `wide` otherwise."""
    if (jnp.dtype(lhs.dtype) == jnp.bfloat16 and jnp.dtype(rhs.dtype) == jnp.bfloat16
            and jnp.dtype(out_dtype) == jnp.bfloat16
            and _local_extent(lhs, lhs_axis) > 1 and _local_extent(rhs, rhs_axis) > 1
            and precision_names(effective_precision(precision)) <= _PLAIN_PRECISIONS
            and _local_contraction(lhs, lhs_axis, rhs, rhs_axis)):
        return jnp.bfloat16
    return wide


def xla_mainloop(config: XlaConfig, lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue,
                 epilogue_arrays, epilogue_axes, dtypes, several: bool, *, paired: jax.Array | None = None,
                 first: jax.Array | None = None, joined: jax.Array | None = None, beside: tuple = (),
                 chained: tuple = (), scatter=None):
    """The template's portable mainloop at `config` (docs/design/kernel-templates.md's `xla_mainloop`):
    `gemm`'s arithmetic in XLA, the kernels' products of `lhs`'s dtype summed in at least fp32 (an fp64
    product's in fp64, which no kernel takes), one rounding, a dense call's as XLA's own dot
    (`xla_products.xla_dot`: one group of every row, nothing to mask, no ragged dot to trace);
    with `config.compute`, the products of the operands rounded to it, its tangent the MoE projection's
    (`xla_products.portable_projection`, whose sum, at least fp32, it reads); with `paired`, both matrices'
    products, the epilogue's two accumulators; with `first`, the groups' matrices of a stacked `rhs` from
    that one (`_grouped`), sliced out, as XLA's ragged dot reads a matrix a group, a pair's second stack's
    alike; with `joined` too, the paired matrix multiplies those rows, the two accumulators added once
    (`mosaic_gpu.joined_sum`, the launch's own finish) where no epilogue is given; with `beside`, each of
    those matrices' products too, an output each; with `chained`, each `(rows, matrix)` product too, each
    summed apart and added in order into the one output (the plain program's sum). Groups sharing one matrix
    (`shares_matrix`) multiply it as one group of their routed rows, their sides each group's still."""
    from dew.nn.kernels.templates.gemm import mosaic_gpu, routed_group, shares_matrix

    transpose_rhs, precision, compute, dense = (config.transpose_rhs, config.precision, config.compute,
                                                config.dense)
    one_matrix = not dense and shares_matrix(rhs.shape[0], group_sizes.shape[0], stacked=first is not None)
    if first is not None:
        def layer_of(stack: jax.Array) -> jax.Array:
            return jax.lax.dynamic_slice_in_dim(stack, first, group_sizes.shape[0])
        rhs = layer_of(rhs)
        paired = None if paired is None else layer_of(paired)
    given = (rhs, *(() if paired is None else (paired,)), *beside, *(matrix for _, matrix in chained))
    # A transposed read's matrices as given, `[groups, width, depth]`, each ragged dot contracting the depth
    # where it lies (`xla_ragged_dot`'s `transposed`); the portable projection's swapped first.
    matrices = tuple(jnp.swapaxes(each, 1, 2) if transpose_rhs and compute is not None else each
                     for each in given)
    rows = ((lhs, *(each for each, _ in chained)) if chained else (lhs,) * len(matrices) if joined is None
            else (lhs, joined))
    epilogue = mosaic_gpu.joined_sum if joined is not None else epilogue
    prologue_arrays = sides.rows(prologue_arrays, prologue_axes, group_sizes, lhs.shape[0])
    epilogue_arrays = sides.rows(epilogue_arrays, epilogue_axes, group_sizes, lhs.shape[0])
    if one_matrix:
        group_sizes = jnp.asarray(routed_group(group_sizes))
    if compute is not None:
        # Summed and kept at least fp32 (an fp64 product's in fp64), the accumulator the epilogue reads.
        wide = at_least_fp32(compute)
        products = tuple(row if prologue is None
                         else prologue(row.astype(compute), *prologue_arrays).astype(compute)
                         for row in rows)
        accs = tuple(xla_products.portable_projection(product, matrix, group_sizes, compute, precision, wide)
                     for product, matrix in zip(products, matrices, strict=True))
    else:
        products = tuple(row if prologue is None else prologue(row, *prologue_arrays).astype(lhs.dtype)
                         for row in rows)
        wide = at_least_fp32(lhs.dtype)
        direct = (config.direct_bf16 and dense and epilogue is None and not chained
                  and len(products) == len(dtypes))
        accs = []
        for index, (product, each) in enumerate(zip(products, matrices, strict=True)):
            if dense:
                # A transposed read's matrix as given (`[width, depth]`), contracted along the depth it holds.
                matrix = given[index][0].astype(lhs.dtype)
                target = (direct_dtype(product, 1, matrix, int(transpose_rhs), dtypes[index], precision, wide)
                          if direct else wide)
                accs.append(xla_products.xla_dot(product, matrix, transposed=transpose_rhs,
                                                 precision=precision, preferred_element_type=target))
            else:
                accs.append(xla_products.xla_ragged_dot(product, each.astype(lhs.dtype), group_sizes,
                                                        precision=precision, preferred_element_type=wide,
                                                        transposed=transpose_rhs))
        accs = tuple(accs)
    accs = (functools.reduce(jnp.add, accs),) if chained else accs
    outs = accs if epilogue is None else as_tuple(epilogue(*accs, *epilogue_arrays))
    return stored_products(outs, dtypes, epilogue, several=several, scatter=scatter)


def stored_products(values, dtypes, epilogue, *, several: bool, scatter):
    """Store whole-program results as their launch does, including block sums and packed codes."""
    forms = hooks.stated_forms(epilogue) if several else None
    typed = tuple(out.astype(dtype) for out, dtype in zip(values, dtypes, strict=True))
    if not several:
        return scattered(typed[0], scatter)
    return quantized.stored_all(scattered(typed, scatter), forms)


def as_tuple(outs) -> tuple:
    """`outs`, one array or a tuple of them, as a tuple."""
    return outs if isinstance(outs, tuple) else (outs,)


CONTRACTED_ROWS = jax.lax.RaggedDotDimensionNumbers(
    dot_dimension_numbers=(([0], [0]), ([], [])), lhs_ragged_dimensions=[0], rhs_group_dimensions=[])
"""A ragged dot over its rows, each group's rows of both operands contracted into the group's matrix: a
grouped GEMM's weight gradient, `[rows, depth]` and `[rows, width]` to `[groups, depth, width]`."""


def gathered(operands: tuple, tables: tuple) -> tuple:
    """Each of `operands`' rows at its table's entries (`gemm._gemm_t`'s `gather`; None, the operand as it
    is), by XLA."""
    return tuple(operand if table is None else operand[gather_rows(table)]
                 for operand, table in zip(operands, tables, strict=True))


def stored_through(epilogue, sums: jax.Array, dtype, epilogue_sides: tuple = ((), ())) -> jax.Array:
    """A kernel gradient's `sums` through its `epilogue` where given, in `dtype` (`gemm.gemm_t`'s): each
    group's matrix and its side operands (`epilogue_sides`, their arrays and axes) as a launch hands its
    tiles' (`sides.gradient_epilogue`), so the epilogue is one function of one tile signature on every route
    (row 17735)."""
    if epilogue is None:
        return sums.astype(dtype)
    arrays, axes_of = epilogue_sides
    return sides.gradient_epilogue(epilogue, sums, arrays, axes_of).astype(dtype)


@dataclasses.dataclass(frozen=True)
class Transposed:
    """A kernel gradient's call as XLA's program runs it (`transposed_mainloop`, `gemm._gemm_t`'s): its
    prologue and its sides' axes, its epilogue and its sides' axes, the dtype its products take (`compute`),
    whether it is `dense` (one group of every row), its products' `precision` and its output's dtype."""

    prologue: Callable | None
    prologue_axes: tuple
    epilogue: Callable | None
    epilogue_axes: tuple
    compute: jnp.dtype
    dense: bool
    precision: PrecisionLike
    out_dtype: object


def transposed_mainloop(call: Transposed, lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays,
                        *, direct_bf16: bool = False) -> jax.Array:
    """`gemm.gemm_t`'s value in XLA at `call`: each group's rows of `prologue(lhs)` (at its gather `tables`'
    entries) transposed times its rows of `rhs`, through the epilogue beside `epilogue_arrays`; a primal-only
    call's dense product a direct bf16 dot where its target takes one (`direct_bf16`, `direct_dtype`)."""
    lhs, rhs = gathered((lhs, rhs), tables)
    if call.prologue is not None:
        read = sides.rows(prologue_arrays, call.prologue_axes, group_sizes, lhs.shape[0])
        lhs = call.prologue(lhs, *read).astype(lhs.dtype)
    if not call.dense:
        # A row past the routed ones multiplies nothing. A dense call routes every row, and its mask
        # was a select XLA kept, the rows read and written again before the product.
        lhs = jnp.where(routed_rows(group_sizes, lhs.shape[0])[:, None], lhs, 0)
    compute, precision, stored = call.compute, call.precision, (epilogue_arrays, call.epilogue_axes)
    wide = at_least_fp32(compute)  # an fp64 product's sum in fp64
    # Each group's rows contracted, XLA's ragged dot's own weight gradient (its transpose's form) on the
    # operands as they are: a pullback from a matrix made here would hand a vmapped call (a pipeline
    # stage's) an unbatched operand, which ragged_dot's batching rule refuses. Summed in `wide` in their
    # own dtype: operands widened first made an sm120's 4096-token gate_up weight gradient an fp32
    # product, slower than the bf16 one exact in fp32. A sum over rows an Explicit axis splits lands whole
    # (`ragged_placement`), the depth and width placed as the rows' and cotangent's columns are. A dense
    # call's is XLA's own dot, as the forward's (`xla_products.xla_dot`: one group's ragged dot ran an
    # A100's gate_up weight gradient far behind the template's), each summed as `precision.accumulated`
    # sums a contraction (XLA's own on a CPU, row 5448).
    if call.dense:
        left, right = lhs.astype(compute), rhs.astype(compute)
        product = functools.partial(jax.lax.dot_general, dimension_numbers=(((0,), (0,)), ((), ())),
                                    precision=precision,
                                    out_sharding=xla_products.ragged_placement(((lhs, 1), (rhs, 1))))
        target = (direct_dtype(left, 0, right, 0, call.out_dtype, precision, wide)
                  if direct_bf16 and call.epilogue is None else wide)
        out = accumulated(product, left, right, preferred_element_type=target)[None]
        return stored_through(call.epilogue, out, call.out_dtype, stored)
    # Its operands and precision are XLA's ragged dot's as every one of its products takes them
    # (`xla_products.as_multiplied`): XLA's TPU kernel refuses 16-bit operands at HIGHEST, which a v5e's
    # grouped weight gradient met under a highest default (row 7064, "Bad lhs type").
    rows, columns, multiplied = xla_products.as_multiplied(lhs.astype(compute), rhs.astype(compute),
                                                           precision)
    product = functools.partial(
        jax.lax.ragged_dot_general, ragged_dot_dimension_numbers=CONTRACTED_ROWS, precision=multiplied,
        out_sharding=xla_products.ragged_placement((None, (rows, 1), (columns, 1)), group_sizes))
    return stored_through(call.epilogue, accumulated(product, rows, columns, group_sizes,
                                                     preferred_element_type=wide), call.out_dtype, stored)
