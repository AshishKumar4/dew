"""A declared cell's route holds no more of a training step's memory than its receipt states (row 5972's P0:
the B200's and GH200's kernel-gradient cells sent the 4B's dW to XLA's dot, which XLA deferred to the
backward's end, every layer's cotangents held, a four-row step's temporaries 22.25 GB against 11.06 GB on
the template). Each generation's dense products in a stack of layers, forward and reverse, on a compile-only
device: their temporaries under the declared cells no more than the template's named in their place."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from generation_support import COMPILES_ON_CPU
from kernel_compile import lowered_for

from dew.distributed.placement import Layout
from dew.mesh import DEFAULT_RULES, MESH_AXES
from dew.nn import activations
from dew.nn.dense import Dense
from dew.nn.kernels import gemm, generation, targets
from dew.nn.sharding import placing

FAMILIES = {family: name for name in reversed(targets.TARGETS)
            if (family := targets.family(name)) is not None and family != "tpu"}
"""Each instruction family a GPU target claims (`targets.TARGETS`, `targets.family`), at its first
generation in the table: a family added there is a family the contract's tests run on."""


GATED_ROWS, GATED_WIDTH, HIDDEN = 4096, 1024, 2048

GATED = {"one device": (1, False), "two devices under a layout": (2, True), "two devices": (2, False)}
"""The gated stack's configurations: its devices (a data axis splitting its rows), and whether its program
traces under a layout (`placing`, as a trainer's step does), which maps its projections onto each device's
rows where a launch takes them (`dew.nn.kernels.projections.mapped_shards`)."""


class _GatedLayer(nn.Module):
    """A gated MLP's layer as a model's is (Dew's `Dense` projections, declared axes, the generation's SwiGLU
    product, `activations.gated_product`) with its residual added: the 4B's MLP at a smaller width."""

    @nn.compact
    def __call__(self, x):
        product = activations.gated_product("swiglu")
        dense = functools.partial(Dense, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_bias=False)
        hidden = product(dense(HIDDEN, kernel_axes=("embed", "mlp"), name="gate_proj")(x),
                         dense(HIDDEN, kernel_axes=("embed", "mlp"), name="up_proj")(x))
        return x + dense(GATED_WIDTH, kernel_axes=("mlp", "embed"), name="down_proj")(hidden)


def _gated_temp(generation_name: str, layers: int, configuration: str) -> int:
    """The temporaries a device's share of a `layers`-deep gated stack takes, forward and reverse, under the
    generation's declared cells, on compile-only devices of `generation_name` (`GATED`'s configuration),
    each layer rematerialized (`jax.checkpoint`, as a model's `remat` keeps its input alone)."""
    from jax.sharding import PartitionSpec
    from kernel_compile import _device

    devices, layout = GATED[configuration]
    module = _GatedLayer()
    rows = (GATED_ROWS // 8, 8, GATED_WIDTH)  # sequences of eight tokens
    params = jax.eval_shape(lambda: module.init(jax.random.key(0), jnp.zeros(rows, jnp.bfloat16)))

    def loss(x, stack):
        for variables in stack:
            x = jax.checkpoint(module.apply)(variables, x)
        return jnp.sum(x.astype(jnp.float32))

    # Dew's role axes, the rules' (`DEFAULT_RULES`), each of one device but the data axis splitting the rows.
    mesh = _device(generation_name, tuple((name, devices if name == "data" else 1) for name in MESH_AXES))

    placed = functools.partial(_placed, mesh)
    stack = tuple(jax.tree.map(placed, params) for _ in range(layers))
    x = placed(jax.ShapeDtypeStruct(rows, jnp.bfloat16), PartitionSpec("data"))
    with (generation.assumed(generation_name), jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES),
          placing(Layout() if layout else None)):
        return jax.jit(jax.grad(loss, argnums=(0, 1))).lower(x, stack).compile(
            ).memory_analysis().temp_size_in_bytes


@pytest.mark.parametrize("configuration", list(GATED))
@pytest.mark.parametrize("generation_name", sorted(FAMILIES.values()))
def test_a_gated_stacks_backward_holds_no_layers_outputs_past_its_layer(generation_name, configuration):
    """A rematerialized gated stack (the 4B's MLP) forward and reverse under its generation's declared cells,
    on one device and two, with and without a layout: a device's temporaries grow by no more than a layer's
    input rows and weight gradients a layer from two layers to four (row 6027: XLA put a kernel gradient off
    to the step's end, holding every layer's SwiGLU backward pair)."""
    devices = GATED[configuration][0]
    residual, hidden = GATED_ROWS // devices * GATED_WIDTH * 2, GATED_ROWS // devices * HIDDEN * 2
    weights = 3 * GATED_WIDTH * HIDDEN * 2
    grown = _gated_temp(generation_name, 4, configuration) - _gated_temp(generation_name, 2, configuration)
    assert grown <= 2 * (residual + weights) + hidden, (grown, residual, weights, hidden)


def _placed(mesh, leaf, spec=None):
    """`leaf`'s shape and dtype placed on `mesh` by `spec`, whole where None."""
    from jax.sharding import NamedSharding, PartitionSpec

    spec = PartitionSpec() if spec is None else spec
    return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=NamedSharding(mesh, spec))


def _cublas_dtypes(compiled) -> list[str]:
    """The output element type of each cuBLAS product of `compiled`, read from its module's schema
    (`hlo_instructions`)."""
    from dew.telemetry.instrumentation import hlo_instructions

    return [instruction.arrays[0] for instruction in hlo_instructions(compiled).values()
            if "cublas" in instruction.target]


def _dot_dtypes(lowered) -> list[str]:
    """The result element type of each dot of `lowered`'s program, read from its operations."""
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import read_operations

    return read_operations(lowered, lambda operation: str(ir.RankedTensorType(
        operation.results[0].type).element_type) if operation.name == "stablehlo.dot_general" else None)


def test_a_primal_dense_bf16_xla_fallback_stores_bf16_as_xlas_own_dot_does():
    """A dense bf16 product the template leaves to XLA, lowered for an H100 with no derivative taken
    (`gemm_xla.direct_dtype`, row 12898): its cuBLAS product stores bfloat16, as XLA's own dense dot (Dense's)
    does, no fp32 temporary beside it; a product of one row, an explicit dot algorithm, and a contraction a
    mesh axis splits keep the fp32 product and its one rounding."""
    from generation_support import CUBLAS
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    x, w = jax.ShapeDtypeStruct((2048, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 2048), jnp.bfloat16)
    one_row = jax.ShapeDtypeStruct((1, 512), jnp.bfloat16)

    def product(x, w):
        return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16)

    def gradient(a, b):
        return gemm.gemm_t(a, b, None, out_dtype=jnp.bfloat16)

    def stored(fn, *shapes) -> list[str]:
        return _cublas_dtypes(lowered_for(fn, shapes, "sm90").compile(compiler_options=CUBLAS))

    with generation.chosen(grouped_matmul="xla"):
        assert set(stored(product, x, w)) == {"bf16"}
        assert set(stored(gradient, x, x)) == {"bf16"}
        # A one-row product XLA reduces as a vector: its dot's own dtype, not cuBLAS's store.
        assert set(_dot_dtypes(lowered_for(product, (one_row, w), "sm90"))) == {"f32"}
        with jax.default_matmul_precision("F32_F32_F32"):
            assert set(stored(gradient, x, x)) == {"f32"}
    devices = generation.compile_only_gpus("sm90", 2, 2**36)
    mesh = Mesh(devices, ("tp",))
    split = (jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=NamedSharding(mesh, PartitionSpec(None, "tp"))),
             jax.ShapeDtypeStruct(w.shape, w.dtype, sharding=NamedSharding(mesh, PartitionSpec("tp", None))))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"), jax.set_mesh(mesh):
        compiled = jax.jit(product).lower(*split).compile(compiler_options=CUBLAS)
    assert set(_cublas_dtypes(compiled)) == {"f32"}
    # Two rows an explicit data axis splits: each device's product is one row's, a vector's, kept wide.
    rows = Mesh(devices, ("data",), axis_types=(AxisType.Explicit,))
    pair = (jax.ShapeDtypeStruct((2, 512), jnp.bfloat16, sharding=NamedSharding(rows, PartitionSpec("data"))),
            jax.ShapeDtypeStruct(w.shape, w.dtype, sharding=NamedSharding(rows, PartitionSpec())))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"), jax.set_mesh(rows):
        assert set(_dot_dtypes(jax.jit(product).trace(*pair).lower())) == {"f32"}


@COMPILES_ON_CPU
@pytest.mark.parametrize("sm", ["sm86", "sm103"])
def test_a_plain_product_rime_leaves_to_xla_stores_bf16_in_one_launch(sm):
    """A bf16 product alone, its kernel unnamed, compiled for an A10 and a B300 by Rime's passes and XLA's
    library products: the one launch, cuBLAS's, stores bf16. One storing its fp32 sums, and their conversion
    after it, ran a B300's 512 rows by 4096x4096 in 15.7 us, against 12.1."""
    shapes = [jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in ((512, 4096), (4096, 4096))]
    compiled = lowered_for(lambda x, w: gemm.gemm(x, w, None, out_dtype=jnp.bfloat16), shapes, sm).compile(
        compiler_options={"xla_gpu_enable_triton_gemm": False})
    assert _cublas_dtypes(compiled) == ["bf16"]


@COMPILES_ON_CPU
def test_a_plain_products_tangent_sums_its_terms_before_rounding_wherever_its_value_is_stored():
    """`rime.gemm` differentiated where Rime leaves its value to XLA (a B300), and run on a CPU: each entry's
    two terms, x = 129/128 by dw = -255/256 and dx = 1 by w = 1, cancel to -127/32768 below a bf16 ulp of
    either, so they are fp32 products, rounded once after their sum."""
    from dew._rime.composites import gemm as rime_gemm

    def tangent(x, w, dx, dw):
        return jax.jvp(lambda x, w: rime_gemm.gemm(x, w, output_dtype=jnp.bfloat16), (x, w), (dx, dw))[1]

    def rows(value):
        return jnp.zeros((4, 2), jnp.bfloat16).at[:, 0].set(value)

    operands = [rows(value) for value in (129 / 128, 1, 1, -255 / 256)]
    np.testing.assert_array_equal(np.asarray(jax.jit(tangent)(*operands), np.float32), -127 / 32768)
    with generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]):
        lowered = jax.jit(tangent).lower(*(jax.ShapeDtypeStruct(each.shape, each.dtype) for each in operands))
    assert _dot_dtypes(lowered).count("f32") >= 2, _dot_dtypes(lowered)


def a_dense_bf16_products_tangent_sums_its_terms_before_rounding(product: str) -> None:
    """`jax.jvp` of a dense bf16 product (`gemm` or `gemm_t`, 4 x 2 by 2 x 4, no extent of one: a shape the
    XLA fallback stores bf16 directly where no derivative is taken) whose two tangent terms cancel to below a
    bf16 ulp of either (x = 129/128, w = 1, dx = 1, dw = -255/256 in each entry's one live term): every entry
    of the tangent is -127/32768, both terms summed in fp32 and rounded once (`gemm`'s portable program,
    every derivative's), never a bf16 rounding a term."""
    bf16 = jnp.bfloat16
    left, right = np.zeros((4, 2), np.float32), np.zeros((2, 4), np.float32)
    left[:, 0], right[0] = 129 / 128, 1.0
    d_left, d_right = np.zeros((4, 2), np.float32), np.zeros((2, 4), np.float32)
    d_left[:, 0], d_right[0] = 1.0, -255 / 256
    if product == "gemm":
        def fn(x, w):
            return gemm.gemm(x, w, None, out_dtype=bf16)
        operands, tangents = (left, right), (d_left, d_right)
    else:
        def fn(x, w):
            return gemm.gemm_t(x, w, None, out_dtype=bf16)[0]
        operands, tangents = (left.T, right), (d_left.T, d_right)

    def tangent(*arrays):
        with generation.chosen(grouped_matmul="xla"):
            return jax.jvp(fn, arrays[:2], arrays[2:])[1]

    found = jax.jit(tangent)(*(jnp.asarray(each, bf16) for each in (*operands, *tangents)))
    np.testing.assert_array_equal(np.asarray(found, np.float32), np.full((4, 4), -127 / 32768, np.float32))
