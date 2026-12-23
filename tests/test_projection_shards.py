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
from sharded import MOVES, collectives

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


class _LoopProjection(nn.Module):
    form: str

    @nn.compact
    def __call__(self, x):
        from dew.nn.gated_mlp import gated_mlp
        from dew.nn.joined import beside_dense, side_by_side

        def dense(name, width):
            return Dense(width, use_bias=self.form == "biased", dtype=jnp.bfloat16,
                         param_dtype=jnp.bfloat16, name=name)

        layers = [dense(name, entry["kernel"].shape[1]) for name, entry in self.variables["params"].items()]
        if self.form in ("dense", "biased"):
            return layers[0](x)
        if self.form == "qkv":
            plan = side_by_side(layers, x)
            assert plan is not None
            return jnp.concatenate(beside_dense(plan), axis=-1)
        out = gated_mlp(x, layers, "swiglu")
        assert out is not None
        return out


def test_a_manual_gather_keeps_the_weight_gradient_narrow_until_reduce_scatter():
    from kernel_compile import _device, compiling_for

    import dew
    from dew.nn.kernels import gemm
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.sharding import on_shards

    mesh = _device("sm103", (("fsdp", 2),))
    split = PartitionSpec("fsdp")
    layout = jax.sharding.NamedSharding(mesh, split)
    rows = jax.ShapeDtypeStruct((512, 128), jnp.bfloat16, sharding=layout)
    weight = jax.ShapeDtypeStruct((128, 128), jnp.float32, sharding=layout)

    def local(x, w):
        return gemm.gemm(x, w.astype(x.dtype), out_dtype=x.dtype)

    def project(x, w):
        return on_shards(local, split, (x, w), gathered={1: split})

    with compiling_for("sm103", mesh), generation.chosen(grouped_matmul="mosaic"):
        lowered = dew.jit(with_gradients(project)).trace(rows, weight, rows).lower()
        compiled = lowered.compile()
    stores = [entry for c in kernel_calls(lowered) if c.name.startswith("dew_tgmm")
              for entry in c.signature[1] if entry[0] == (1, *weight.shape)]
    assert stores == [((1, *weight.shape), "bf16")]
    assert {kind for kind, _ in _transfers(compiled)} == {"all-gather", "reduce-scatter"}


def _transfers(compiled):
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective

    return [(kind, op) for op in hlo_instructions(compiled).values()
            if (kind := collective(op.op)) and not op.op.endswith("-start")]


@pytest.mark.parametrize("form", ["dense", "biased", "qkv", "gated_mlp"])
def test_a_gathered_projection_launches_without_per_pass_weight_collectives(form):
    """Two passes on sm103. Read the emitted calls and count the compiled transfers per weight."""
    from collections import Counter

    from kernel_compile import _device

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.sharding import gathered_over

    mesh = _device("sm103", (("fsdp", 2),))
    mesh = Mesh(mesh.devices, mesh.axis_names, axis_types=(jax.sharding.AxisType.Explicit,))
    split = PartitionSpec("fsdp")
    shapes = {"qkv": [(256, 256), (256, 128), (256, 128)],
              "gated_mlp": [(256, 512), (256, 512), (512, 256)]}.get(form, [(256, 512)])
    layer = _LoopProjection(form)

    def step(x, *weights):
        params = {f"p{i}": {"kernel": gathered_over(w, split, {"fsdp"})}
                  for i, w in enumerate(weights[:len(shapes)])}
        if form == "biased":
            params["p0"]["bias"] = weights[-1]
        return layer.apply({"params": params}, x) + layer.apply({"params": params}, x + 1)

    def operand(shape):
        return jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=jax.sharding.NamedSharding(mesh, split))

    width = 256 if form == "gated_mlp" else 512
    given = [operand((512, 256)), *map(operand, shapes), operand((512, width))]
    if form == "biased":
        given.insert(-1, jax.ShapeDtypeStruct((width,), jnp.bfloat16,
                                              sharding=jax.sharding.NamedSharding(mesh, PartitionSpec())))
    with (jax.set_mesh(mesh), generation.assumed("sm103"), placing(LAYOUT), generation.routes() as routes,
          generation.chosen(grouped_matmul="mosaic", qkv="joined", gated_mlp="fused")):
        lowered = jax.jit(with_gradients(step)).lower(*given)
        compiled = lowered.compile()
    assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in routes), routes
    assert {"dew_gmm", "dew_tgmm"} <= {call.name for call in kernel_calls(lowered, unrun=True)}
    transfers = Counter((kind, math.prod(shape), dtype) for kind, op in _transfers(compiled)
                        for shape, dtype in zip(op.shapes, op.arrays or (op.element,), strict=True))
    if form == "biased":
        # XLA may combine the two passes' fp32 column sums in one collective.
        vectors = transfers.pop(("all-reduce", width, "f32"), 0)
        vectors += 2 * transfers.pop(("all-reduce", 2 * width, "f32"), 0)
        assert vectors in (1, 2), transfers
    expected = Counter((kind, math.prod(s) // divisor, "bf16") for s in shapes
                       for kind, divisor in (("all-gather", 1), ("reduce-scatter", 2)))
    assert transfers == expected


@pytest.mark.parametrize("axis", ["data", "fsdp"])
def test_a_projections_weight_gradient_leaves_its_map_as_its_placement_states(axis):
    """An up projection on two compile-only H100s. Its weight travels only where split, its rows
    stay local and its bias gradient sums in fp32. The small device memory makes both routes minimize
    temporary storage, exposing a separate output-sized bias add."""
    shapes = ((8, 4096, 2560), (2560, 9728), (9728,), (8, 4096, 9728))
    mesh, placed = _placed(axis, shapes, memory=2**27)
    dense = _call({"axis": axis})

    def compiled(fn, arguments):
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), jax.set_mesh(mesh),
              nn.logical_axis_rules(DEFAULT_RULES), placing(LAYOUT), _declared()):
            return jax.jit(fn).lower(*arguments).compile()

    def partitioned(x, kernel, bias):
        return (jnp.dot(x, kernel) + bias).astype(jnp.bfloat16)

    split = any(placed[1].sharding.spec)
    forward = collectives(compiled(dense, placed[:3]))
    assert {op for op, _ in forward} == ({"all-gather"} if split else set())
    step = compiled(with_gradients(dense), placed)
    transfers = _transfers(step)
    expected = {"all-gather", "reduce-scatter", "all-reduce"} if split else {"all-reduce"}
    assert {kind for kind, _ in transfers} == expected
    # The bias's gradient is summed across the devices once in fp32, before its final rounding.
    reductions = [dtype for kind, op in transfers if kind == "all-reduce"
                  for shape, dtype in zip(op.shapes, op.arrays or (op.element,), strict=True)
                  if math.prod(shape) == shapes[2][0]]
    assert reductions == ["f32"]
    moved = [(kind, op.shapes) for kind, op in transfers if kind in MOVES]
    # The weight's gather alone, whatever dimension XLA gathers it on: its whole elements.
    assert all(op == "all-gather" and [math.prod(each) for each in found] == [math.prod(shapes[1])]
               for op, found in moved), moved
    partitioner = compiled(with_gradients(partitioned), placed).memory_analysis().temp_size_in_bytes
    assert step.memory_analysis().temp_size_in_bytes <= partitioner


@pytest.mark.mesh(devices=2)
def test_a_gathered_bf16_projection_prices_the_dots_its_shards_run():
    """Each local contraction stores BF16, including the per-device partial before reduce-scatter: all three
    products XLA's local dots, which the gathered price reads. Its kernel lying depth-contiguous (a one-row
    server's, its prompt rows split) and Rime's GEMMs named where the runtime lowers them, the map's price
    reads it as the map's launch does (`presented`), Rime's GEMM taking each device's rows."""
    from dew import _cache
    from dew._rime import composites
    from dew.nn import programs
    from dew.nn.kernels import gemm_xla, projections
    from dew.nn.sharding import tied_at_layer

    native = composites.rime_composites_supported()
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
        preview = projections._gathered_projection(local, (w,), (None,), x.dtype, None)
        step = jax.jit(with_gradients(project)).trace(x, w, dy)
        compiled = step.lower().compile()
        if native:
            with (_cache.DEPTH_CONTIGUOUS(new_value=frozenset({("params", "kernel")})),
                  generation.chosen(grouped_matmul="rime"), generation.routes() as routes):
                jax.jit(project).trace(x, w).lower()
                laid = {route.kernel for route in routes if route.choice is generation.Choice.GROUPED_MATMUL}
            assert laid == {"rime"}, laid
    # What CUDA runs (`platform`), a launch's body its own (`opaque`). A retained primal can occur in more
    # than one differentiated body.
    run = list(equations(step.jaxpr.jaxpr, platform="cuda", prune=programs.opaque))
    dots = {(math.prod(eq.outvars[0].aval.shape), eq.outvars[0].aval.dtype) for eq in run
            if eq.primitive is jax.lax.dot_general_p}
    assert dots == {(size, jnp.dtype(jnp.bfloat16)) for size in (dy.size // 2, x.size // 2, w.size)}, dots
    assert not any(programs.is_rime_composite(eq) for eq in run)
    assert preview is projections._Placement.LOCAL_DOT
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


def test_a_projection_on_an_explicit_data_axis_beside_an_auto_fsdp_one_runs_per_shard():
    """Row 17369: an up projection on four compile-only H100s, an Explicit data axis beside an Auto fsdp one
    (`MeshSpec(fsdp=2, explicit=("data",))`'s), its rows on both and its weight replicated over data and split
    over fsdp where the layout places it (no gathered loop's reduction): it runs per shard
    (`projections.shard_placement`: each Explicit axis its type's, partition and sums kept, each Auto axis the
    layout's), its trace mapping its rows' shards and its gradients typed as its operands, where any Explicit
    axis demanded a gathered loop's reduced weight and the product fell to the partitioner. An Explicit fsdp
    axis the layout's rules name holds no parameter (`Layout.leaf_spec` refuses it); an ordinary FSDP
    matrix's Explicit partition, kept, is the gathered loop's test's (its local rows' passes)."""
    from jax.sharding import AxisType, NamedSharding

    from dew.nn.kernels.generation import compile_only_gpus

    shapes = ((8, 4096, 2560), (2560, 9728), (9728,))
    mesh = Mesh(np.asarray(compile_only_gpus("sm90", count=4)).reshape(2, 2), ("data", "fsdp"),
                axis_types=(AxisType.Explicit, AxisType.Auto))
    with (jax.sharding.use_abstract_mesh(mesh.abstract_mesh), nn.logical_axis_rules(DEFAULT_RULES),
          _declared()):
        weight = _kernel("first", shapes[1], jnp.bfloat16)
    specs = (PartitionSpec("data"), weight, PartitionSpec())
    placed = [jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=NamedSharding(mesh, spec))
              for shape, spec in zip(shapes, specs, strict=True)]
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          jax.sharding.use_abstract_mesh(mesh.abstract_mesh), nn.logical_axis_rules(DEFAULT_RULES),
          placing(LAYOUT), _declared()):
        traced = jax.jit(_call({"axis": "data"})).trace(*placed)
        # Its gradients typed as its operands are (the map's transpose: the weight's summed over data).
        jax.jit(with_gradients(_call({"axis": "data"}))).trace(
            *placed, jax.ShapeDtypeStruct((8, 4096, 9728), jnp.bfloat16, sharding=placed[0].sharding))
    assert any(eq.primitive.name == "shard_map" for eq in equations(traced.jaxpr.jaxpr)), weight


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
