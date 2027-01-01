"""The GEMM template's derivation at degenerate edges, on each GPU family `generation.assumed` routes:
outputs and gradients XLA's (`grouped_matmul='xla'`), on small integers every route sums exactly."""

import contextlib
import itertools
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import runnable
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from reference_error import assert_fp32_reduction_bound

from dew.nn import precision
from dew.nn.kernels import gemm, generation
from dew.nn.kernels.hooks import Hook, Side

EDGES = {
    "no rows": (0, 64, 64),
    "one row": (1, 64, 64),
    "odd rows": (7, 64, 64),
    "rows no tile divides": (72, 64, 64),
    "depth no step divides": (64, 72, 64),
    "shallow depth": (64, 16, 64),
    "width no tile divides": (64, 64, 72),
    "narrow width": (64, 64, 8),
    "one column": (64, 64, 1),
}
"""Each degenerate input of the derivation: its rows, depth and width."""

GPUS = ("sm80", "sm90", "sm100")
"""The GPUs whose derivations a cell runs: an A100's, an H100's and a B200's."""

RUNS = tuple(name for name in GPUS if runnable(name))
"""Those this process can run (`generation_support.runnable`)."""

FORMS = ("plain", "beside", "paired", "hooked")
"""Forms of call a cell takes through its input: a product, matrices side by side, a pair into two
outputs, and a prologue on the depth with an epilogue on the rows and columns."""

EMPTY = ("no rows",)
"""The edge of an empty operand (a shard or an expert no row reaches), whose outputs each form makes its own
way (side by side, a pair, hooked)."""

CELLS = [(edge, form, (e + f + i) % 2 == 0, GPUS[i % len(GPUS)])
         for i, (e, edge, f, form) in enumerate(
             (e, edge, f, form) for e, edge in enumerate(EDGES) for f, form in enumerate(FORMS)
             if edge in EMPTY or f == (e + 2) % len(FORMS))]
"""Non-empty edges in one form only, the launch masking a tail of rows, depth or columns alike
whatever it forms; every pair of a form, a layout and a GPU meets in some cell."""


def _scaled(x, scale):
    return x * scale[None, :]


def _biased(acc, bias, row_scale):
    return (acc + bias[None, :]) * row_scale[:, None]


def _groups(rows: int, dense: bool):
    """A grouped call's sizes over `rows`: three groups, the middle one empty and the first a third (every
    group empty where there are no rows); a dense call's none."""
    if dense:
        return None
    first = rows // 3
    return jnp.asarray([first, 0, rows - first], jnp.int32)


def _operands(rows: int, depth: int, width: int, groups: int, form: str, seed: int) -> dict:
    """Small integers in bf16 (rows, matrices, their sides and the outputs' cotangents), exact in every
    product and sum a route makes."""
    rng = np.random.default_rng(seed)

    def ints(*shape, low=-2, high=3):
        return jnp.asarray(rng.integers(low, high, size=shape), jnp.float32)

    widths = (width, max(width // 2, 1)) if form in ("beside", "paired") else (width,)
    if form == "paired":
        widths = (width, width)
    matrices = tuple(ints(groups, depth, each).astype(jnp.bfloat16) for each in widths)
    return {"rows": ints(rows, depth).astype(jnp.bfloat16), "matrices": matrices,
            "scale": ints(depth, low=1, high=3), "bias": ints(width), "row_scale": ints(rows, low=1, high=3),
            "cotangents": tuple(ints(rows, each) for each in widths)}


def _call(form: str, sizes, dense: bool):
    """The cell's call of `form`: its outputs from the rows, the matrices and the sides."""
    def call(rows, matrices, scale, bias, row_scale):
        held = tuple(matrix[0] for matrix in matrices) if dense else matrices
        options = {"out_dtype": jnp.float32, "interpret_on_cpu": True}
        if form == "plain":
            return (gemm.gemm(rows, held[0], sizes, **options),)
        if form == "beside":
            return tuple(gemm.gemm(rows, held[0], sizes, beside=held[1:], **options))
        if form == "paired":
            return tuple(gemm.gemm(rows, held[0], sizes, paired=held[1], out_dtypes=(jnp.float32,) * 2,
                                   **options))
        return (gemm.gemm(rows, held[0], sizes, prologue=Hook(_scaled, (Side(scale, ("depth",)),)),
                          epilogue=Hook(_biased, (Side(bias, ("columns",)), Side(row_scale, ("rows",)))),
                          **options),)

    return call


def _run(form: str, operands: dict, sizes, dense: bool, kernel: str | None, gpu: str):
    """The call's outputs and operands' gradients, on `gpu` as `kernel` routes it (None: as derived);
    one compiled program: an interpreted kernel's body run whole, not an operation at a time."""
    call = _call(form, sizes, dense)
    differentiated = (operands["rows"], operands["matrices"], operands["scale"], operands["bias"],
                      operands["row_scale"])
    chosen = {} if kernel is None else {"grouped_matmul": kernel}

    def pulled(*differentiated):
        outs, pull = jax.vjp(call, *differentiated)
        return outs, pull(operands["cotangents"][:len(outs)])

    with generation.assumed(gpu), generation.chosen(**chosen):
        return jax.jit(pulled)(*differentiated)


@pytest.mark.parametrize(("edge", "form", "dense", "gpu"), CELLS,
                         ids=[f"{edge}-{form}-{'dense' if dense else 'grouped'}-{gpu}"
                              for edge, form, dense, gpu in CELLS])
def test_a_degenerate_call_is_xlas(edge, form, dense, gpu):
    """Outputs and gradients alike, by the route `gpu`'s derivation (`CELLS`) gives: a tile, or none
    and the next route."""
    if gpu not in RUNS:
        pytest.skip(f"this process runs no {gpu} derivation")
    rows, depth, width = EDGES[edge]
    sizes = _groups(rows, dense)
    label = f"{edge} {form} {'dense' if dense else 'grouped'}"
    operands = _operands(rows, depth, width, 1 if dense else 3, form, seed=zlib.crc32(label.encode()))
    reference = _run(form, operands, sizes, dense, "xla", "sm90")
    derived = _run(form, operands, sizes, dense, None, gpu)
    for got, expected in zip(jax.tree.leaves(derived), jax.tree.leaves(reference), strict=True):
        assert (got.shape, got.dtype) == (expected.shape, expected.dtype), f"{label} on {gpu}"
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(expected, np.float32),
                                      err_msg=f"{label} on {gpu}")


@pytest.mark.mesh(devices=2)
def test_a_split_transposed_stacks_second_derivative_is_formed_where_the_stack_lies():
    """A grouped GEMM over a `[groups, width, depth]` stack an Explicit axis splits along its width, its
    reference route's reverse derivative of its forward one (`xla_products.xla_ragged_dot`'s transposed read,
    alone or in its protected projection, `portable_projection`), its products summed as an accelerator sums
    them (`precision.FP32_SUMS`: the read's own transposes, which form the stack's gradient in its own order,
    row 19496) or as a CPU summing wide does (the float64 sum's): the stack's gradient placed as the stack is,
    a depth of 3 its axis does not divide, both gradients each bit the swapped stack's read gives, and the
    stack's the unsplit stack's read within fp32's bound on its sums (each device's width its own sum over the
    rows, in the order the processor's blocks of that width take)."""
    mesh = jax.make_mesh((2,), ("tensor",), (AxisType.Explicit,), devices=jax.devices()[:2])
    sizes = jnp.asarray([5, 0, 7], jnp.int32)
    rng = np.random.default_rng(19496)
    rows, stack = (jnp.asarray(rng.normal(size=shape), jnp.float32) for shape in ((12, 3), (3, 6, 3)))

    def second(matrix, compute, *, transposed: bool):
        def product(x, matrix):
            with generation.chosen(grouped_matmul="xla"):
                return gemm.gemm(x, matrix, sizes, transpose_rhs=transposed, out_dtype=jnp.float32,
                                 compute=compute)

        return jax.jit(jax.grad(lambda x, matrix: jnp.sum(jax.jvp(product, (x, matrix), (x, matrix))[1] ** 2),
                                argnums=(0, 1)))(rows, matrix)

    def placed(matrix, *spec):
        return jax.device_put(matrix, NamedSharding(mesh, PartitionSpec(*spec)))

    groups = np.repeat(np.arange(3), np.asarray(sizes))
    x = np.asarray(rows, np.float64)
    products = np.abs(np.einsum("rd,rwd->rw", x, np.asarray(stack, np.float64)[groups]))
    magnitudes = np.stack([8 * products[groups == g].T @ np.abs(x[groups == g]) for g in range(3)])

    for summed, compute in itertools.product((precision.FP32_SUMS, None), (None, jnp.bfloat16)):
        def stated(summed=summed):
            return contextlib.nullcontext() if summed is None else jax.default_matmul_precision(summed)

        with jax.set_mesh(mesh), stated():
            split = placed(stack, None, "tensor", None)
            d_rows, d_stack = second(split, compute, transposed=True)
            by_width = placed(jnp.swapaxes(stack, 1, 2), None, None, "tensor")
            swapped = second(by_width, compute, transposed=False)
        with stated():
            whole = second(stack, compute, transposed=True)
        assert d_stack.sharding.is_equivalent_to(split.sharding, 3), d_stack.sharding
        np.testing.assert_array_equal(d_rows, swapped[0], err_msg=f"{summed} {compute}")
        np.testing.assert_array_equal(d_stack, jnp.swapaxes(swapped[1], 1, 2), err_msg=f"{summed} {compute}")
        # Each device's width its own sum over the rows: the stack's gradient the unsplit stack's within
        # fp32's bound on two orders of its sums (a CPU's blocks, so its sums' order, follow a product's
        # width), the gradient 8 (x m^T)^T x of each group's rows x.
        assert_fp32_reduction_bound(d_stack, whole[1], magnitudes, terms=sum(rows.shape))
