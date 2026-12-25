"""A projection over rows a mesh splits runs per shard where a launch takes a device's rows' product
(`dew.nn.kernels.projections.mapped_shards`, rows 1306 and 1923): each device's rows its own product, each
weight entering where the traced program's layout places it (`placing`, `Layout.leaf_spec`) and gathered
whole in the map, its gradient reduce-scattered back to that placement; a joined projection's kernels
entering apart, each one's gradient summed at its own shape. A mesh that splits more than the rows, an
Explicit axis, no layout traced under, or a product no launch takes leaves the product to the partitioner."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from jax.sharding import Mesh, PartitionSpec
from reference_error import equations, with_gradients
from sharded import collectives

from dew.distributed.placement import Layout
from dew.mesh import DEFAULT_RULES
from dew.nn.dense import Dense
from dew.nn.joined import joined_dense
from dew.nn.kernels import generation
from dew.nn.sharding import boxed, placing

LAYOUT = Layout(min_shard=1)
"""The layout the cases' programs trace under: Dew's own, every leaf split however small (its least share
one element), so the cases' small kernels are placed as a model's are."""

KERNEL_AXES = ("embed", "mlp")
"""The projections' kernels' logical axes, as a model's projections declare them (tests/test_mesh_axes.py)."""

def _declared():
    """The table a trainer's step traces under (`Trainer._declared`): the axes the projections declare."""
    return boxed({("params", name, leaf): KERNEL_AXES if leaf == "kernel" else KERNEL_AXES[-1:]
                  for name in ("first", "second") for leaf in ("kernel", "bias")})

SEEDS = 8
ROWS, LENGTH, FEATURES, WIDTH = 4, 8, 64, 64

CASES = {
    "dense-data": {"axis": "data"},
    "dense-fsdp": {"axis": "fsdp"},
    "joined-data": {"axis": "data", "join": -1},
    "joined-fsdp": {"axis": "fsdp", "join": -1},
    "joined-stacked-fsdp": {"axis": "fsdp", "join": -2},
    "rank2-fsdp": {"axis": "fsdp", "rank": 2},
    "fp32-stored-fsdp": {"axis": "fsdp", "stored": jnp.float32},
    "joined-fp32-stored-fsdp": {"axis": "fsdp", "join": -1, "stored": jnp.float32},
    "indivisible-fsdp": {"axis": "fsdp", "features": 63},
    "tensor": {"axis": "tensor"},
}
"""Each case's mesh axis (two devices), its projections joined on that output axis where `join` names one,
its input of rank 2 where `rank` says so, its parameters stored at `stored` (fp32: the layer's bf16 product
and fp32 bias rounded once, `dense._rounds_once`), and its input width (`features`, one fsdp cannot split)."""


class _Projections(nn.Module):
    """A bf16 Dense of `width`, or two joined (`joined_dense`) on output axis `join`, its parameters stored
    at `stored`."""

    width: int
    join: int | None = None
    stored: jnp.dtype = jnp.bfloat16

    @nn.compact
    def __call__(self, x):
        dense = [Dense(self.width, dtype=jnp.bfloat16, param_dtype=self.stored, kernel_axes=KERNEL_AXES,
                       name=name)
                 for name in (("first", "second") if self.join else ("first",))]
        if self.join is None:
            return dense[0](x)
        if self.is_initializing():
            # Each projection's parameters made; an apply runs the joined product alone.
            for projection in dense:
                projection(x)
        return joined_dense(x, dense, axis=self.join)


def _call(case: dict):
    """`case`'s projections as a function of its input, kernels and biases."""
    names = ("first", "second") if case.get("join") else ("first",)

    def call(x, *parameters):
        module = _Projections(parameters[0].shape[1], case.get("join"), case.get("stored", jnp.bfloat16))
        half = len(parameters) // 2
        params = {name: {"kernel": kernel, "bias": bias}
                  for name, kernel, bias in zip(names, parameters[:half], parameters[half:], strict=True)}
        return module.apply({"params": params}, x)

    return call


def _exact(join: int | None):
    """The projections' float64 arithmetic: each kernel's product with the input plus its bias, stacked on
    output axis `join` where joined."""
    def exact(x, *parameters):
        half = len(parameters) // 2
        outs = [x @ kernel + bias for kernel, bias in zip(parameters[:half], parameters[half:], strict=True)]
        return outs[0] if join is None else jnp.stack(outs, axis=join)

    def truth(*arguments):
        return with_gradients(exact)(*(argument.astype(jnp.float64) for argument in arguments))

    return truth


def _shapes(case: dict) -> tuple[tuple, tuple, tuple]:
    """`case`'s input, output and kernel shapes."""
    features = case.get("features", FEATURES)
    rows = (ROWS * LENGTH,) if case.get("rank") == 2 else (ROWS, LENGTH)
    join = case.get("join")
    out = (*rows, WIDTH) if join is None else (*rows, *((2, WIDTH) if join == -2 else (WIDTH, 2)))
    return (*rows, features), out, (features, WIDTH)


def _draw(case: dict):
    x_shape, out_shape, kernel_shape = _shapes(case)
    kernels = 2 if case.get("join") else 1
    stored = case.get("stored", jnp.bfloat16)

    def draw(seed):
        rng = np.random.default_rng(seed)
        x = jnp.asarray(rng.normal(size=x_shape), jnp.bfloat16)
        weights = [jnp.asarray(rng.normal(size=kernel_shape) / 8, stored) for _ in range(kernels)]
        biases = [jnp.asarray(rng.normal(size=(WIDTH,)), stored) for _ in range(kernels)]
        return (x, *weights, *biases, jnp.asarray(rng.normal(size=out_shape), jnp.bfloat16))

    return draw


def _kernel(name: str, shape: tuple, dtype) -> PartitionSpec:
    """Where `LAYOUT` places the projection `name`'s kernel of `shape` on the context's mesh."""
    path = tuple(jax.tree_util.DictKey(key) for key in ("params", name, "kernel"))
    return LAYOUT.leaf_spec(jax.sharding.get_abstract_mesh(), path, jax.ShapeDtypeStruct(shape, dtype))


def _placed(axis, shapes, *, memory=2**30, target="sm90"):
    """The compiled Dense step's operands, with whole bias and the kernel at its declared placement."""
    from kernel_compile import _device

    mesh = _device(target, ((axis, 2),), memory=memory)
    with (jax.sharding.use_abstract_mesh(mesh.abstract_mesh), nn.logical_axis_rules(DEFAULT_RULES),
          _declared()):
        weight = _kernel("first", shapes[1], jnp.bfloat16)
    specs = (PartitionSpec(axis), weight, PartitionSpec(), PartitionSpec(axis))
    placed = [jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=jax.sharding.NamedSharding(mesh, spec))
              for shape, spec in zip(shapes, specs, strict=True)]
    return mesh, placed


def _specs(case: dict, mesh: Mesh) -> list:
    """Where `case`'s arguments live on `mesh`: the rows on a data or fsdp axis, each kernel where the
    layout places it, the biases whole; on a tensor axis, the kernels' outputs and the cotangent's."""
    axis, names = case["axis"], ("first", "second") if case.get("join") else ("first",)
    _, out_shape, kernel_shape = _shapes(case)
    if axis == "tensor":
        return [PartitionSpec(), *(PartitionSpec(None, axis),) * len(names), *(PartitionSpec(),) * len(names),
                PartitionSpec(*(None,) * (len(out_shape) - 1), axis)]
    with (jax.sharding.use_abstract_mesh(mesh.abstract_mesh), nn.logical_axis_rules(DEFAULT_RULES),
          _declared()):
        kernels = [_kernel(name, kernel_shape, case.get("stored", jnp.bfloat16)) for name in names]
    return [PartitionSpec(axis), *kernels, *(PartitionSpec(),) * len(names), PartitionSpec(axis)]


@pytest.mark.mesh(devices=2)
def test_each_pass_uses_local_rows_and_leaves_its_reduced_matrix_gradient_partial():
    """An exact two-pass product with an already gathered FSDP matrix. Both contributions
    leave the map as partial sums. Only the transpose of the gather reduces them."""
    from dew.nn.kernels.projections import shard_placement
    from dew.nn.precision import biased
    from dew.nn.sharding import gathered_over, on_shards

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("fsdp",), axis_types=(jax.sharding.AxisType.Explicit,))
    split = PartitionSpec("fsdp")
    x, w, dy = (np.arange(64, dtype=np.float32).reshape(8, 8) % modulus - 2 for modulus in (5, 7, 3))

    bias = np.arange(8, dtype=np.float32)

    def step(x, matrix, bias):
        held = gathered_over(matrix, split, {"fsdp"})
        # An ordinary FSDP matrix keeps its Explicit partition, which the map gathers (row 17369).
        ordinary = shard_placement(x, (matrix,), ((),))
        assert ordinary is not None and ordinary[1][1] == PartitionSpec(*split, None), ordinary
        assert shard_placement(x.T, (held,), ((),)) is None
        placement = shard_placement(x, (held,), ((),))
        assert placement is not None
        rows, weights, local = placement
        assert local.shape == (4, 8)

        def project(v):
            return biased(on_shards(jnp.matmul, rows, (v, held), gathered=weights), bias)

        return project(x) + project(x + 1)

    with jax.set_mesh(mesh), placing(LAYOUT):
        inputs = [jax.device_put(value, split if value.ndim == 2 else PartitionSpec())
                  for value in (x, w, bias, dy)]
        out, dx, dw, db = jax.jit(with_gradients(step))(*inputs)
    np.testing.assert_array_equal(out, (2 * x + 1) @ w + 2 * bias)
    np.testing.assert_array_equal(db, 2 * dy.sum(axis=0))
    np.testing.assert_array_equal(dx, 2 * dy @ w.T)
    np.testing.assert_array_equal(dw, (2 * x + 1).T @ dy)


def _transfers(compiled):
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective

    return [(kind, op) for op in hlo_instructions(compiled).values()
            if (kind := collective(op.op)) and not op.op.endswith("-start")]


@pytest.mark.mesh(devices=2)
def test_a_gathered_bf16_projection_prices_the_products_its_shards_run():
    """Each local contraction stores BF16 but the kernel gradient's per-device partial, whose few output tiles
    Rime sums in parts as FP32 that XLA rounds once before the reduce-scatter (`composites.tgmm_parts`): all
    three products Rime's local GEMMs (a dense product is the grouped route's one group), which the gathered
    price reads as the map's launch (`_Placement.LAUNCH`: a gather, then each device's launch on its rows).
    Named on Rime's GEMMs where the runtime lowers them, the map's product of each device's rows is Rime's."""
    from dew._rime import composites
    from dew.nn import programs
    from dew.nn.kernels import gemm_xla, projections
    from dew.nn.sharding import tied_at_layer

    shapes = ((4, 1024, 256), (256, 12), (12,), (4, 1024, 12))
    mesh, (x, w, _, dy) = _placed("fsdp", shapes, target="sm103")
    layer = Dense(12, use_bias=False, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, kernel_axes=KERNEL_AXES)

    def project(x, w):
        return layer.apply({"params": {"kernel": w}}, x)

    with (jax.set_mesh(mesh), generation.assumed("sm103"), nn.logical_axis_rules(DEFAULT_RULES),
          placing(LAYOUT), boxed({("params", "kernel"): KERNEL_AXES}),
          jax.default_matmul_precision("default")):
        # Outside the gather, Auto may still split the contraction. The
        # gathered preview should agree with all three dots in the map.
        local = jax.ShapeDtypeStruct((2048, 256), x.dtype)
        assert gemm_xla.direct_dtype(local, 1, w, 0, x.dtype, None, jnp.float32) == jnp.float32
        preview = projections._gathered_projection(local, (w,), x.dtype, None)
        step = jax.jit(with_gradients(project)).trace(x, w, dy)
        compiled = step.lower().compile()
        if composites.rime_composites_supported():
            with generation.chosen(grouped_matmul="rime"), generation.routes() as routes:
                jax.jit(project).trace(x, w).lower()
                named = {route.kernel for route in routes if route.choice is generation.Choice.GROUPED_MATMUL}
            assert named == {"rime"}, named
    # What CUDA runs (`platform`), a launch's body its own (`opaque`). A retained primal can occur in more
    # than one differentiated body.
    run = list(equations(step.jaxpr.jaxpr, platform="cuda", prune=programs.opaque))
    products = {(math.prod(eq.outvars[0].aval.shape), eq.outvars[0].aval.dtype) for eq in run
                if programs.is_rime_composite(eq)}
    stored = {(dy.size // 2, jnp.dtype(jnp.bfloat16)), (x.size // 2, jnp.dtype(jnp.bfloat16)),
              (w.size, jnp.dtype(jnp.float32))}
    assert products == stored, products
    assert not any(eq.primitive is jax.lax.dot_general_p for eq in run)
    assert preview is projections._Placement.LAUNCH
    assert {kind for kind, _ in _transfers(compiled)} == {"all-gather", "reduce-scatter"}
    assert compiled.memory_analysis().temp_size_in_bytes < x.size * jnp.dtype(jnp.float32).itemsize // 2

    # Execute the same row split with exact integer sums on both shards.
    host = Mesh(np.asarray(jax.devices()[:2]), ("fsdp",))
    rng = np.random.default_rng(19170)
    rows, weight, cot = (rng.integers(-1, 2, shape).astype(np.float32)
                         for shape in ((4, 8, 256), (256, 12), (4, 8, 12)))
    with (jax.set_mesh(host), placing(LAYOUT), boxed({("params", "kernel"): KERNEL_AXES}),
          nn.logical_axis_rules(DEFAULT_RULES), tied_at_layer(), generation.chosen(grouped_matmul="xla")):
        operands = [jax.device_put(jnp.asarray(value, jnp.bfloat16), jax.sharding.NamedSharding(host, spec))
                    for value, spec in ((rows, PartitionSpec("fsdp")), (weight, w.sharding.spec),
                                        (cot, PartitionSpec("fsdp")))]
        actual = jax.jit(with_gradients(project))(*operands)
    expected = rows @ weight, cot @ weight.T, rows.reshape(-1, 256).T @ cot.reshape(-1, 12)
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference)


def _unlaunched(*, tied=False, split=True):
    """Count maps in the differentiated program and read the transfers left by the compiler."""
    import contextlib

    from dew.nn.sharding import tied_at_layer

    mesh, placed = _placed("fsdp", ((8, 256, 512), (512, 1024), (1024,), (8, 256, 1024)))
    assert any(placed[1].sharding.spec)
    if not split:
        placed[1] = placed[1].update(sharding=jax.sharding.NamedSharding(mesh, PartitionSpec()))
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"), jax.set_mesh(mesh),
          nn.logical_axis_rules(DEFAULT_RULES), placing(LAYOUT if split else Layout(min_shard=2**40)),
          _declared(), jax.numpy_dtype_promotion("strict"),
          tied_at_layer() if tied else contextlib.nullcontext()):
        step = jax.jit(with_gradients(_call({"axis": "fsdp"}))).trace(*placed)
        maps = sum(eq.primitive.name == "shard_map" for eq in equations(step.jaxpr.jaxpr))
        return maps, collectives(step.lower().compile()), placed[1].size


@pytest.fixture(scope="module")
def untied():
    return _unlaunched()


def test_a_projection_no_launch_takes_reduce_scatters_its_weight_gradient_to_its_placement(untied):
    """A full sum before slicing would hold every layer's weight gradient (row 15877)."""
    _, found, weight = untied
    assert "reduce-scatter" in {op for op, _ in found}, found
    assert all(math.prod(shape) < weight for op, arrays in found if op == "all-reduce" for shape in arrays)


def test_a_projection_no_launch_takes_in_a_tied_layer_runs_per_shard(untied):
    """Only a tied layer with a split weight defers a reduce-scatter (rows 15471, 15881 and 15908)."""
    tied = _unlaunched(tied=True)
    for _, transfers, _ in (tied, untied):
        assert "reduce-scatter" in {op for op, _ in transfers}, transfers
    assert tied[0] > 0 == untied[0] == _unlaunched(tied=True, split=False)[0]
