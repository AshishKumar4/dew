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
from reference_error import with_gradients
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


@pytest.mark.parametrize("axis", ["data", "fsdp"])
def test_a_projections_weight_gradient_leaves_its_map_as_its_placement_states(axis):
    """A bf16 Dense's step at a 4B model's up projection (8 sequences of 4,096 tokens, 2,560 by 9,728) over
    rows a two-device mesh splits, under `LAYOUT` with the GEMM template named, lowered for two compile-only
    H100s: its forward gathers the weight where the layout splits it and moves nothing on a data axis; its
    step reduce-scatters the weight's gradient back on fsdp and sums it whole on a data axis, moving no
    activation between devices (the template's kernel an opaque call the partitioner would read whole);
    and its temporaries are no more than the partitioner's step of the same product (`jnp.dot`, no map),
    each compiled for H100s stating 128 MiB, below the step's need, so XLA's scheduler holds the least it can
    and the temporaries are the route's alone (an H100's 80 GB lets it hold the step's twice over, 99.6 MB
    against the partitioner's 49.8 MB; a compile-only GPU stated 0 bytes before row 8768)."""
    from kernel_compile import _device

    mesh = _device("sm90", ((axis, 2),), memory=2**27)
    shapes = ((8, 4096, 2560), (2560, 9728), (9728,), (8, 4096, 9728))
    with (jax.sharding.use_abstract_mesh(mesh.abstract_mesh), nn.logical_axis_rules(DEFAULT_RULES),
          _declared()):
        weight = _kernel("first", shapes[1], jnp.bfloat16)
    specs = (PartitionSpec(axis), weight, PartitionSpec(), PartitionSpec(axis))
    placed = [jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=jax.sharding.NamedSharding(mesh, spec))
              for shape, spec in zip(shapes, specs, strict=True)]
    dense = _call({"axis": axis})

    def compiled(fn, arguments):
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), jax.set_mesh(mesh),
              nn.logical_axis_rules(DEFAULT_RULES), placing(LAYOUT), _declared()):
            return jax.jit(fn).lower(*arguments).compile()

    def ops(executable):
        return {op for op, _ in collectives(executable)}

    def partitioned(x, kernel, bias):
        return (jnp.dot(x, kernel) + bias).astype(jnp.bfloat16)

    split = any(weight)
    assert ops(compiled(dense, placed[:3])) == ({"all-gather"} if split else set())
    summed = {"all-gather", "reduce-scatter"} if split else {"all-reduce"}
    step = compiled(with_gradients(dense), placed)
    assert summed <= ops(step) <= summed | {"all-reduce"}, ops(step)
    moved = [(op, shapes) for op, shapes in collectives(step) if op in MOVES]
    # The weight's gather alone, whatever dimension XLA gathers it on: its whole elements.
    assert all(op == "all-gather" and [math.prod(each) for each in found] == [math.prod(shapes[1])]
               for op, found in moved), moved
    partitioner = compiled(with_gradients(partitioned), placed).memory_analysis().temp_size_in_bytes
    assert step.memory_analysis().temp_size_in_bytes <= partitioner




def test_a_projection_no_launch_takes_reduce_scatters_its_weight_gradient_to_its_placement():
    """A bf16 Dense's step over rows a two-device fsdp mesh splits, its product one no launch takes (XLA's
    own, as every product of a GH200's is): the partitioner's product, its kernel's gradient formed where the
    layout places the kernel (`Realization.placed`, `projections._in_layer_product`), so the step
    reduce-scatters it there and sums no weight-shaped value whole on every device, where a gradient formed
    unconstrained before its formation tie was all-reduced whole and sliced past it (row 15877)."""
    from kernel_compile import _device

    mesh = _device("sm90", (("fsdp", 2),), memory=2**30)
    shapes = ((8, 256, 512), (512, 1024), (1024,), (8, 256, 1024))
    with (jax.sharding.use_abstract_mesh(mesh.abstract_mesh), nn.logical_axis_rules(DEFAULT_RULES),
          _declared()):
        weight = _kernel("first", shapes[1], jnp.bfloat16)
    assert any(weight), weight
    specs = (PartitionSpec("fsdp"), weight, PartitionSpec(), PartitionSpec("fsdp"))
    placed = [jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=jax.sharding.NamedSharding(mesh, spec))
              for shape, spec in zip(shapes, specs, strict=True)]
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"), jax.set_mesh(mesh),
          nn.logical_axis_rules(DEFAULT_RULES), placing(LAYOUT), _declared()):
        step = jax.jit(with_gradients(_call({"axis": "fsdp"}))).lower(*placed).compile()
    found = collectives(step)
    assert "reduce-scatter" in {op for op, _ in found}, found
    assert all(math.prod(each) < math.prod(shapes[1]) for op, values in found if op == "all-reduce"
               for each in values), found


def test_a_projection_no_launch_takes_in_a_tied_layer_runs_per_shard():
    """A bf16 Dense's step over rows a two-device fsdp mesh splits, its product one no launch takes (XLA's
    own), traced in a layer its decoder stack tied a layer early (`sharding.tied_at_layer`, row 15471): it
    runs per shard as a launch's does (`mapped_shards`), its kernel gathered whole in the map and its partial
    gradient formed there, the reduce-scatter the gather's transpose past it, which the stack's boundary
    binds a layer behind; outside a tied layer it is the partitioner's, no map (row 15881), and so is a
    kernel its layout replicates in a tied layer, which has no gather to defer (row 15908)."""
    import contextlib

    from kernel_compile import _device
    from reference_error import equations

    from dew.nn.sharding import tied_at_layer

    mesh = _device("sm90", (("fsdp", 2),), memory=2**30)
    shapes = ((8, 256, 512), (512, 1024), (1024,), (8, 256, 1024))
    with (jax.sharding.use_abstract_mesh(mesh.abstract_mesh), nn.logical_axis_rules(DEFAULT_RULES),
          _declared()):
        weight = _kernel("first", shapes[1], jnp.bfloat16)
    specs = (PartitionSpec("fsdp"), weight, PartitionSpec(), PartitionSpec("fsdp"))
    placed = [jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=jax.sharding.NamedSharding(mesh, spec))
              for shape, spec in zip(shapes, specs, strict=True)]

    def traced(tied: bool, layout=LAYOUT, operands=placed):
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"), jax.set_mesh(mesh),
              nn.logical_axis_rules(DEFAULT_RULES), placing(layout), _declared(),
              tied_at_layer() if tied else contextlib.nullcontext()):
            step = with_gradients(_call({"axis": "fsdp"}))
            return jax.make_jaxpr(step)(*operands), jax.jit(step).lower(*operands).compile()

    def mapped(closed) -> int:
        return sum(equation.primitive.name == "shard_map" for equation in equations(closed.jaxpr))

    maps = {}
    for tied in (True, False):
        closed, compiled = traced(tied)
        maps[tied] = mapped(closed)
        assert "reduce-scatter" in {op for op, _ in collectives(compiled)}, (tied, collectives(compiled))
    assert maps[True] > 0 == maps[False], maps
    # Its kernel replicated by a layout that splits no leaf of its size: the partitioner's, tied or not.
    whole = [jax.ShapeDtypeStruct(each.shape, each.dtype, sharding=jax.sharding.NamedSharding(
        mesh, PartitionSpec() if index == 1 else each.sharding.spec)) for index, each in enumerate(placed)]
    assert mapped(traced(tied=True, layout=Layout(min_shard=2**40), operands=whole)[0]) == 0
