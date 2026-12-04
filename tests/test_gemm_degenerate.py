"""The GEMM template's derivation at its edges: each degenerate input (no, one or odd rows, rows, a depth or a
width no tile or step divides, a shallow depth, a narrow width, one column, no depth or width) a cell in each
form of call through it (a plain product, matrices side by side, a pair, a prologue and an epilogue on their
sides), dense and grouped, on each GPU family's derivation as `generation.assumed` routes it (interpreted),
its outputs and its forward's, input's and matrices' gradients bitwise XLA's (`grouped_matmul='xla'`) over
small integers, whose sums every route makes exactly."""


import zlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import runnable

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side

EDGES = {
    "no rows": (0, 64, 64),
    "one row": (1, 64, 64),
    "odd rows": (7, 64, 64),
    "rows no tile divides": (72, 64, 64),
    "depth no step divides": (64, 72, 64),
    "shallow depth": (64, 16, 64),
    "no depth": (64, 0, 64),
    "width no tile divides": (64, 64, 72),
    "narrow width": (64, 64, 8),
    "one column": (64, 64, 1),
    "no width": (64, 64, 0),
}
"""Each degenerate input of the derivation: its rows, depth and width."""


GPUS = ("sm80", "sm90", "sm100")
"""The GPUs whose derivations a cell runs: an A100's, an H100's and a B200's."""


RUNS = tuple(name for name in GPUS if runnable(name))
"""Those this process can run (`generation_support.runnable`)."""


FORMS = ("plain", "beside", "paired", "hooked")
"""The forms of call a cell takes through its input: a product, matrices side by side (a second of half the
width, at least one column), a pair into two outputs, and a prologue on the depth with an epilogue on the
rows and the columns."""


CELLS = [(edge, form, (e + f) % 2 == 0, GPUS[(2 * e + f) % 3])
         for e, edge in enumerate(EDGES) for f, form in enumerate(FORMS)]
"""Each edge in each form, dense or grouped and on one GPU's derivation by turns, so that every pair of an
edge, a form, a layout and a GPU meets in some cell (a covering of their pairs): 44 cells of one GPU each,
where every edge, form and layout on all three GPUs took 88 cells of three."""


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
    """The call's outputs and every operand's gradient under the outputs' cotangents, on `gpu` as `kernel`
    routes it (None: as derived), as one compiled program (an interpreted kernel's body run whole, not an
    operation at a time)."""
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
    """`edge`'s rows, depth and width in `form` (`FORMS`), dense or grouped (`_groups`), on `gpu`'s
    derivation (`CELLS`): the outputs and every gradient bitwise XLA's program's, the call taken by whichever
    route the GPU's derivation gives (a tile, or none and the next route)."""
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


def _no_groups_derivatives(how, rows, bank, sizes):
    """A ragged product of no groups' value and derivative taken eagerly by `how`: a JVP in both operands
    (`jvp`; under `jax.disable_jit`, `jvp unjitted`) or a batch of two of its rows (`vmap`): `(value,
    derivative)`."""
    from dew.nn.kernels import xla_products

    def product(rows, bank):
        return xla_products.placed_ragged_dot(rows, bank, sizes, preferred_element_type=jnp.float32)

    if how.startswith("jvp"):
        moves = (jnp.ones_like(rows), jnp.ones_like(bank))
        with jax.disable_jit(how == "jvp unjitted"):
            return jax.jvp(product, (rows, bank), moves)
    batched = jax.vmap(lambda rows: product(rows, bank))(jnp.stack([rows, rows]))
    return batched[0], batched


DERIVATIVES = ("jvp", "jvp unjitted", "vmap")
"""Each eager transformation `_no_groups_derivatives` takes a product of no groups through."""


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("how", DERIVATIVES)
def test_an_eager_derivative_of_a_product_of_no_groups_lands_on_its_operands_device(how):
    """A ragged product of no groups over operands committed to the second of two devices, the first the
    default, transformed eagerly (`xla_products.placed_ragged_dot`): its value and its derivative committed
    to its operands' device, where JAX places a product of them (train 1493's review K-F1: under an eager
    transformation its zeros were made uncommitted on the default device)."""
    device = jax.devices()[1]
    rows, bank, sizes = jax.device_put((jnp.ones((8, 4), jnp.float32), jnp.ones((0, 4, 128), jnp.float32),
                                        jnp.zeros((0,), jnp.int32)), device)
    value, derivative = _no_groups_derivatives(how, rows, bank, sizes)
    for each in (value, *jax.tree.leaves(derivative)):
        assert each.devices() == {device} and each.committed
        np.testing.assert_array_equal(np.asarray(each), np.zeros(each.shape, np.float32))


@pytest.mark.mesh(devices=2)
def test_an_eager_product_of_no_groups_on_an_auto_mesh_lands_on_its_devices():
    """A ragged product of no groups called eagerly outside any mesh context over operands placed on a mesh
    of two Auto devices: its zeros made on both, as a product of them would be (`sharding.placed_zeros`'s
    review: an Auto mesh's operands' zeros were made on the default device alone)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.kernels import xla_products

    mesh = jax.make_mesh((2,), ("tensor",), (AxisType.Auto,), devices=jax.devices()[:2])
    rows, bank, sizes = (jax.device_put(operand, NamedSharding(mesh, PartitionSpec()))
                         for operand in (jnp.ones((8, 4), jnp.float32), jnp.ones((0, 4, 128), jnp.float32),
                                         jnp.zeros((0,), jnp.int32)))
    out = xla_products.placed_ragged_dot(rows, bank, sizes, preferred_element_type=jnp.float32)
    assert out.devices() == set(mesh.devices.flat)
    np.testing.assert_array_equal(np.asarray(out), np.zeros((8, 128), np.float32))


@pytest.mark.mesh(devices=2)
def test_an_eager_product_of_no_groups_lands_on_its_operands_device():
    """A ragged product of no groups called eagerly over operands committed to the second of two devices,
    the first the default (`xla_products.placed_ragged_dot`): its zeros committed to its operands' device,
    where JAX places a product of them (row 14112's second review: they were made on the default device;
    its third: uncommitted there)."""
    from dew.nn.kernels import xla_products

    device = jax.devices()[1]
    rows, bank, sizes = jax.device_put((jnp.ones((8, 4), jnp.float32), jnp.ones((0, 4, 128), jnp.float32),
                                        jnp.zeros((0,), jnp.int32)), device)
    out = xla_products.placed_ragged_dot(rows, bank, sizes, preferred_element_type=jnp.float32)
    assert out.devices() == {device} and out.committed
    np.testing.assert_array_equal(np.asarray(out), np.zeros((8, 128), np.float32))


STACKED = {"no depth": (0, 8), "no width": (8, 0), "a layer's first groups": (64, 128)}
"""A stacked bank's depth and width: none of either, and whole tiles'."""


@pytest.mark.parametrize("on", [
    "host",
    pytest.param("gpu", marks=[
        pytest.mark.gpu(reason="XLA's GPU lowering of a ragged dot, its RaggedDotRewriter"),
        pytest.mark.compiles_at_run(reason="an eager grouped product, its programs compiled where it reaches "
                                           "them")])])
def test_a_grouped_products_non_finite_weight_stays_in_its_own_groups_rows(on):
    """A grouped product on XLA's route (`grouped_matmul='xla'`: jax.lax.ragged_dot) of two groups, the
    second group's matrix infinite in one column: the first group's rows read their own matrix alone, so
    their outputs and their rows' cotangents are finite, the second group's infinite or NaN only where its
    own column is (row 13562: XLA's ragged dot read every group's matrix for every row, 0 x inf a NaN in the
    first group's rows of that column, on CPU and on an A100's RaggedDotRewriter, PK-RAGGED-13562-a100), on
    the host's devices and on a GPU's (`on`), each its own lowering of the ragged dot."""
    rows = jnp.ones((4, 16), jnp.float32)
    matrices = jnp.ones((2, 16, 8), jnp.float32).at[1, :, 3].set(jnp.inf)
    sizes = jnp.asarray([2, 2], jnp.int32)

    def product(rows, matrices):
        with generation.chosen(grouped_matmul="xla"):
            return gemm.gemm(rows, matrices, sizes, out_dtype=jnp.float32)

    out, pull = jax.vjp(product, rows, matrices)
    np.testing.assert_array_equal(np.asarray(out[:2]), np.full((2, 8), 16.0, np.float32))
    np.testing.assert_array_equal(np.isinf(np.asarray(out[2:])), np.arange(8)[None, :].repeat(2, 0) == 3)
    cotangent = jnp.zeros((4, 8), jnp.float32).at[:2].set(1.0)
    d_rows, _ = pull(cotangent)
    np.testing.assert_array_equal(np.asarray(d_rows[:2]), np.full((2, 16), 8.0, np.float32))
