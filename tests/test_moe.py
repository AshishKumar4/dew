"""Mixture of experts: router parity, the grouped matmul and the balancing
bias. The decoder that grows experts and the expert mesh axis are in
tests/test_moe_decoder.py.

The parity fixtures come from transformers 5.16.1 through
tools/moe_reference.py: `MixtralSparseMoeBlock` for softmax routing and the
block output, `DeepseekV3MoE` for sigmoid scores, the selection bias, the
group limit and the shared expert, and DeepSeek V4's router and experts for
sqrt(softplus) scores and the swiglu limit. Everything runs at fp32 on CPU,
and each parity test states its tolerance and the largest difference
observed.

Slot order inside a token's top-k carries no meaning: the reference calls
`torch.topk(sorted=False)` and both implementations sum over the k slots, so
the comparisons sort each token's slots by expert id first.
"""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.kernel


# --------------------------------------------------------------------------
# The grouped matmul
# --------------------------------------------------------------------------


@pytest.mark.mesh(devices=2)
def test_a_decode_steps_router_reads_each_devices_tokens():
    """A router's logits over a decode step's 16 tokens that an Explicit data axis splits into two devices'
    8, fewer than a warp's product's rows each (`targets.WARP_PRODUCT_ROWS`), stay their reduction, a plain
    pass's change of the kernel too (`moe.pass_kernel`), where the step's 16 made them a padded product (row
    19845), and so do two rows of 8 an Auto data axis splits by their logical axes (row 19859)."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn import programs
    from dew.nn.kernels import generation
    from dew.nn.moe import Router, passed_with

    router = Router(num_experts=4, in_features=8, top_k=2, pass_rows=2)
    x = jnp.ones((16, 8), jnp.float32)
    params = nn.unbox(router.init(jax.random.key(0), x))["params"]

    def products(x, weights=None) -> int:
        """The dots its logits take, a plain pass's `weights` (`[rows]`) changing its kernel where given."""
        with passed_with(weights):
            traced = jax.make_jaxpr(lambda x: router.apply({"params": params}, x, method=Router.logits))(x)
        return sum(eq.primitive.name == "dot_general" for eq in programs.equations(traced.jaxpr))

    mesh = Mesh(np.array(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh), generation.assumed("sm80"):
        placed = jax.device_put(x, NamedSharding(mesh, PartitionSpec("data")))
        assert not products(placed) and not products(placed, jnp.asarray([0.25, 0.75]))
        assert products(x)
    # An Auto data axis splits a batch's tokens by their logical axes, typed by none (row 19859).
    automatic = Mesh(np.array(jax.devices()[:2]), ("data",), axis_types=(AxisType.Auto,))
    with jax.set_mesh(automatic), nn.logical_axis_rules(DEFAULT_RULES), generation.assumed("sm80"):
        assert not products(x.reshape(2, 8, 8)) and products(jnp.ones((2, 16, 8), jnp.float32))


def test_a_router_placed_on_a_default_gpu_takes_that_gpus_reduction():
    """A router's logits over a decode step's 8 tokens placed on a GPU by `jax.default_device` alone, no mesh
    and no assumption, in a process whose default backend is a CPU: the placed compile-only A100 is their
    target (`generation.device_generation`, the placed device's own), whose tensor cores issue mma.sync, so
    the logits are their reduction, no product padded to a warp's rows (row 19844), where on the CPU they are
    a product."""
    from flax import linen as nn

    from dew.nn import programs
    from dew.nn.kernels import generation
    from dew.nn.moe import Router

    router = Router(num_experts=4, in_features=8, top_k=2)
    params = nn.unbox(router.init(jax.random.key(0), jnp.ones((8, 8), jnp.float32)))["params"]

    def products() -> int:
        traced = jax.make_jaxpr(lambda x: router.apply({"params": params}, x, method=Router.logits))(
            jax.ShapeDtypeStruct((8, 8), jnp.float32))
        return sum(eq.primitive.name == "dot_general" for eq in programs.equations(traced.jaxpr))

    with jax.default_device(generation.compile_only_gpus("sm80")[0]):
        assert generation.device_generation() == "sm80" and not products()
    assert products()


@pytest.mark.parametrize("product", ["router", "loop read"])
def test_a_reduction_of_each_devices_tokens_compiles_over_two_gpus_moving_none(product):
    """A decode step's 16 tokens an Auto data axis splits over two GPUs, 8 a device, fewer than a warp's
    product's rows, whose small products are their reduction (`xla_products.small_product`): a router's
    logits over 256 experts and a loop read's mix of its three knots' tables (`portable_departure`), 4096
    wide. Compiled for two compile-only A100s, each device's program reads its own tokens and the weights
    whole, moving none between them (no collective), and forms no cuBLAS product; its temporaries hold its own
    tokens' work alone: the router's under the broadcast of its rows by every expert's weights, which its
    reduction never writes, and the read's under its sources stacked over the whole batch's tokens (row
    19907)."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import generation, mixed_sources
    from dew.nn.moe import Router
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import compiled_memory
    from dew.telemetry.trace import collective

    width, experts, knots = 4096, 256, 3
    mesh = Mesh(np.array(generation.compile_only_gpus("sm80", 2)), ("data",), axis_types=(AxisType.Auto,))
    tokens = jax.ShapeDtypeStruct((2, 8, width), jnp.float32,
                                  sharding=NamedSharding(mesh, PartitionSpec("data")))

    def whole(shape) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, jnp.float32, sharding=NamedSharding(mesh, PartitionSpec()))

    router = Router(num_experts=experts, in_features=width, top_k=8)

    def routed(params, x):
        return router.apply({"params": params}, x, method=Router.logits)

    def read(values, at, queries, bias):
        return mixed_sources.portable_departure(values, (1.0, 0.5, 0.5), at, queries, bias=bias,
                                                norm_eps=1e-6, scaled=True)[0]

    if product == "router":
        params = jax.tree.map(lambda leaf: whole(leaf.shape), nn.unbox(
            jax.eval_shape(router.init, jax.random.key(0), jnp.ones((16, width), jnp.float32)))["params"])
        # The broadcast of a device's 8 rows by every expert's weights, which its reduction never writes.
        step, args, bound = routed, (params, tokens), 8 * width * experts * 4
    else:
        # Its three sources stacked over the whole batch's 16 tokens, where a device holds its own 8.
        step, args = read, ((tokens,) * 3, whole((knots,)), whole((knots, width)), whole((knots, 3, width)))
        bound = 3 * 16 * width * 4
    with compiling_for("sm80", mesh), nn.logical_axis_rules(DEFAULT_RULES):
        compiled = jax.jit(step).lower(*args).compile()
    (module,) = hlo.compiled_modules(compiled)
    operations = list(hlo.instructions(module))
    moved = [each.opcode for each in operations if collective(each.opcode)]
    products = [each.custom_call_target for each in operations
                if (each.custom_call_target or "").startswith("__cublas")]
    memory = compiled_memory(compiled)
    assert not moved and not products, (moved, products)
    assert memory is not None and memory.temp < bound, (memory, bound)

def _expert_layer(kind: str):
    """A layer of `kind`'s routed experts, three of them over 40-wide rows (widths no other test draws, so
    no span another test traced holds its program), and the inputs a call takes."""
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.gpt_oss import GptOssExperts
    from dew.nn.moe import ExpertMLP
    from dew.nn.value_experts import RoutedValues, ValueExperts

    rng = np.random.default_rng(16953)
    x = jnp.asarray(rng.normal(size=(10, 40)), jnp.float32)
    if kind == "values":
        return RoutedValues(ValueExperts(experts=3, top_k=2), in_features=40, features=24,
                            mixture=Mixture(experts=3, top_k=2)), (x,)
    indices = jnp.asarray(np.stack([rng.permutation(3)[:2] for _ in range(10)]), jnp.int32)
    weights = jnp.asarray(rng.uniform(0.1, 1.0, (10, 2)), jnp.float32)
    if kind == "gpt-oss":
        return GptOssExperts(hidden_size=40, intermediate_size=24, num_local_experts=3), (x, weights, indices)
    return ExpertMLP(num_experts=3, hidden_features=24, out_features=40), (x, weights, indices)


@pytest.mark.parametrize("kind, projects", [("experts", "dew.nn.moe.gated_experts"),
                                            ("gpt-oss", "dew.nn.gpt_oss.expert_projection"),
                                            ("values", "dew.nn.value_experts.expert_projection")],
                         ids=["experts", "gpt-oss", "values"])
def test_an_expert_layers_dispatch_traced_again_is_the_program_its_first_trace_made(
        kind, projects, monkeypatch):
    """An expert layer's dispatch span (`moe._stored_primal`, and its derivative's) is keyed by what its
    projections read, a record (`moe.ExpertProjection`, `gpt_oss.GptOssProjection`,
    `value_experts.ValueProjection`): a second trace of the layer's training step takes the programs its first
    traced, its projections (`projects`) traced by the first alone, where a projection bound to the layer's
    variables stated no key, and every call, derivative, rung and plan traced each expert layer afresh (row
    16953)."""
    import importlib

    layer, inputs = _expert_layer(kind)
    params = layer.init(jax.random.key(0), *inputs)["params"]
    where, name = projects.rsplit(".", 1)
    module = importlib.import_module(where)
    projected, calls = getattr(module, name), []

    def counted(*args, **kwargs):
        calls.append(name)
        return projected(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)

    def loss(params):
        return jnp.sum(jnp.square(layer.apply({"params": params}, *inputs)))

    jax.make_jaxpr(jax.grad(loss))(params)
    first = len(calls)
    jax.make_jaxpr(jax.grad(loss))(params)
    assert first and len(calls) == first, (first, len(calls))


@pytest.mark.parametrize(("activation", "width", "hidden"), [
    ("swiglu", 95, 73), ("geglu", 95, 73), ("relu2", 95, 73), ("swiglu", 129, 131),
    ("swiglu", 31, 59), ("geglu", 31, 59)])
def test_decode_reads_only_the_routed_expert_matrices_and_rounds_before_the_combine(
        activation, width, hidden):
    from reference_error import FEWEST_SEEDS, assert_as_exact

    from dew.nn import activations, moe
    from dew.nn.expert_parameters import BANKED_EXPERTS, at_iteration
    from dew.nn.kernels import combined, generation

    # Ragged on both axes, including projections with no depth split.
    output = width
    experts, tokens, slots = 8, 2, 3
    gated = activation != 'relu2'
    names = ('gate_proj', 'up_proj', 'down_proj') if gated else ('up_proj', 'down_proj')
    limit = 0.75 if activation == 'swiglu' else None
    layer = moe.ExpertMLP(experts, hidden, output, activation=activation, swiglu_limit=limit,
                          capacity_factor=1.0 if not gated else None, dtype=jnp.bfloat16)
    ids = jnp.array([[6, 1, 3], [5, 3, 1]], jnp.int32)

    def draw(seed):
        rng = np.random.default_rng(seed)
        banks = tuple(jnp.asarray(rng.normal(size=(2, experts, k, n)) / np.sqrt(k), jnp.bfloat16)
                      for k, n in ([(width, hidden)] * (len(names) - 1) + [(hidden, output)]))
        return (jnp.asarray(rng.normal(size=(tokens, width)), jnp.bfloat16), banks,
                jnp.asarray(rng.uniform(size=(tokens, slots)), jnp.float32),
                jnp.asarray(rng.normal(size=(tokens, output)), jnp.bfloat16))

    def decode(x, banks, weights, prior):
        params = {name: {'kernel': bank}
                  for name, bank in zip(names, banks, strict=True)}
        variables = at_iteration({BANKED_EXPERTS: params}, jnp.int32(1))
        with moe.inference_exchanges():
            return layer.apply(variables, x, weights, ids, initial=prior)

    def reference(x, banks, weights, prior):
        def dot(rows, bank):
            return jnp.einsum('mkd,mkdh->mkh', rows, bank[1, ids],
                              preferred_element_type=jnp.promote_types(x.dtype, jnp.float32)).astype(x.dtype)

        rows = jnp.broadcast_to(x[:, None, :], (*ids.shape, width))
        inputs = [dot(rows, bank) for bank in banks[:-1]]
        if gated:
            gate, up = activations.swiglu_clamped(*inputs, limit)
            active = activations.silu(gate) if activation == 'swiglu' else activations.gelu_tanh(gate)
            mid = active * up
        else:
            mid = activations.relu2(inputs[0])
        projected = dot(mid, banks[-1])
        if not gated:
            # One slot per expert at this capacity. The second token
            # repeats experts 3 and 1 after the first token took them.
            projected = projected.at[1, 1:].set(0)
        return combined.weighted_slots(projected, weights, prior)

    with generation.assumed('sm103', interpreted=True):
        assert_as_exact(jax.jit(decode), jax.jit(reference), draw,
                        f'active expert rows, banked {activation}', seeds=FEWEST_SEEDS)


def test_decode_selects_active_routes_before_sort_and_preserves_the_grouped_derivative():
    """A decode step's expert layer on a B300 runs its active routes' products on Rime's grouped GEMM and its
    gated activation's launch, and its derivative the grouped kernel gradient; serving under the run's
    stage mesh, the whole stack on each device, runs its products on Rime's grouped GEMM too."""
    from kernel_compile import compiling_for

    import dew
    from dew.mesh import STAGE_AXIS
    from dew.nn import moe, sharding
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_launches

    shape, bf = jax.ShapeDtypeStruct, jnp.bfloat16
    layer = moe.ExpertMLP(256, 512, 2048, dtype=bf)
    x, w, ids = shape((1, 2048), bf), shape((1, 8), jnp.float32), shape((1, 8), jnp.int32)
    p = jax.eval_shape(layer.init, jax.random.key(0), x, w, ids)['params']

    def step(p, x, w, ids):
        with moe.inference_exchanges():
            return layer.apply({'params': p}, x, w, ids)

    def trained(p, x, w, ids):
        return jax.vjp(lambda p: step(p, x, w, ids), p)[1](x)

    mesh = jax.sharding.Mesh(generation.compile_only_gpus('sm103'), ('data',))
    with compiling_for('sm103', mesh):
        lowered = dew.jit(step).trace(p, x, w, ids).lower()
        grad = dew.jit(trained).trace(p, x, w, ids).lower()
    names = {'grouped_gmm', 'swiglu'}
    assert {c.name for c, _ in kernel_launches(lowered)} == names
    assert any(c.name == 'grouped_tgmm' for c, _ in kernel_launches(grad))

    # Serving retains the run's mesh but executes the whole stack, its products each device's own.
    stages = jax.sharding.Mesh(generation.compile_only_gpus('sm103', 2), (STAGE_AXIS,))
    replicated = jax.sharding.NamedSharding(stages, jax.sharding.PartitionSpec())
    args = jax.tree.map(lambda a: a.update(sharding=replicated), (p, x, w, ids))
    with compiling_for('sm103', stages), sharding.whole():
        served = dew.jit(step).trace(*args).lower()
    assert any(c.name == 'grouped_gmm' for c, _ in kernel_launches(served))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("axes", [{"tensor": 2}, {"fsdp": 2, "tensor": 2}], ids=["tensor", "fsdp and tensor"])
def test_experts_a_tensor_axis_splits_compute_as_one_device_does_forward_and_back(axes):
    """Routed experts whose hidden features a tensor axis splits, alone and beside an axis splitting the
    tokens: each device multiplies by its own share of every bank (`dew.nn.expert_shares`), the down
    projection's partial sums added before their one rounding, so the layer's output and every gradient are
    one device's. A bias added to partial sums is added once."""
    from flax import linen as nn
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn import expert_parameters, moe
    from dew.training import MeshSpec

    experts, width, hidden, tokens = 8, 64, 128, 32
    rng = np.random.default_rng(0x7E)
    layer = moe.ExpertMLP(experts, hidden, width, dtype=jnp.bfloat16)
    x = jnp.asarray(rng.normal(size=(tokens, width)), jnp.bfloat16)
    ids = jnp.asarray(np.stack([rng.permutation(experts)[:2] for _ in range(tokens)]), jnp.int32)
    weights = jnp.asarray(rng.uniform(size=(tokens, 2)), jnp.float32)
    params = nn.unbox(layer.init(jax.random.key(0), x, weights, ids))["params"]

    def pulled(params, x):
        out, pull = jax.vjp(lambda params, x: layer.apply({"params": params}, x, weights, ids), params, x)
        return out, pull(out)

    sizes = jnp.asarray([3, 0, 2, 1], jnp.int32)
    rows, bank, bias = (jnp.asarray(rng.integers(-3, 4, shape), jnp.bfloat16)
                        for shape in ((6, 128), (4, 128, 32), (4, 32)))

    def biased(rows, bank, bias):
        return moe.expert_projection(rows, bank, sizes, jnp.bfloat16, "auto", None, bias=bias,
                                     weight_axes=expert_parameters.EXPERT_AXES["down_proj"])

    whole, summed = jax.jit(pulled)(params, x), jax.jit(biased)(rows, bank, bias)
    mesh = MeshSpec(**axes).build(jax.devices()[:int(np.prod(list(axes.values())))])
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        split = jax.jit(pulled)(params, x)
        np.testing.assert_array_equal(np.asarray(jax.jit(biased)(rows, bank, bias), np.float32),
                                      np.asarray(summed, np.float32))
    for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(split), jax.tree.leaves(whole),
                                 strict=True):
        assert_rows_near(np.asarray(got, np.float32).reshape(-1, got.shape[-1]),
                         np.asarray(want, np.float32).reshape(-1, want.shape[-1]),
                         jax.tree_util.keystr(path), scaled=2e-2)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("stacked", [False, True], ids=["a layer's own", "a run's stack"])
def test_experts_a_tensor_axis_splits_launch_rimes_grouped_products(stacked):
    """A draw's routed experts over two H100s of a tensor axis: each grouped product Rime's grouped GEMM over
    one device's half of the hidden features, a layer's own banks or a scanned run's stack read at its
    layer, none XLA's ragged dot, which multiplied a layer's experts one after another."""
    from flax import linen as nn

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.expert_parameters import BANKED_EXPERTS, at_iteration
    from dew.nn.kernels import generation
    from dew.training import MeshSpec

    experts, width, hidden, tokens, shape = 8, 256, 256, 128, jax.ShapeDtypeStruct
    layer = moe.ExpertMLP(experts, hidden, width, dtype=jnp.bfloat16)
    names = ("gate_proj", "up_proj", "down_proj")
    banks = {name: {"kernel": shape((*((2,) if stacked else ()), experts, *(
        (hidden, width) if name == "down_proj" else (width, hidden))), jnp.bfloat16)} for name in names}

    def drawn(banks, x, weights, ids):
        variables = at_iteration({BANKED_EXPERTS: banks}, jnp.int32(1)) if stacked else {"params": banks}
        with moe.inference_exchanges():
            return layer.apply(variables, x, weights, ids)

    mesh = generation.gpu_mesh(MeshSpec(tensor=2).build(jax.devices()[:2]), "sm90")
    # A draw's default precision: its partial sums are fp32 in one rounding, not a promoted product's.
    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
          jax.default_matmul_precision("default"), nn.logical_axis_rules(DEFAULT_RULES),
          generation.routes() as routes):
        jax.jit(drawn).trace(
            banks, shape((tokens, width), jnp.bfloat16), shape((tokens, 2), jnp.float32),
            shape((tokens, 2), jnp.int32)).lower(lowering_platforms=("cuda",))
    grouped = {route.kernel for route in routes if route.choice is generation.Choice.GROUPED_MATMUL}
    assert "rime" in grouped and "xla" not in grouped, grouped


@pytest.mark.parametrize("past", [0, 32], ids=["whole", "padded hidden"])
def test_experts_a_tensor_axis_splits_read_their_packed_nvfp4_shares_where_they_lie(past):
    """A decode's routed experts over two H100s of a tensor axis, their banks a served checkpoint's NVFP4
    codes: each device holds its half of every bank's codes, block scales and tensor scales, each leaf split
    as its matrix lies (`expert_shares.bank_shares`, `NvFp4.leaf_axes`), so each product reads its share's
    codes where they lie (`gemm.NVFP4`'s packed kernel), none decoded whole to bfloat16, which a bank split
    by the partitioner was, at a decode's few rows a matrix; a down bank whose codes hold its hidden depth
    `past` its own (`NvFp4.depth`, gpt-oss's 2880 held as 3072) split along their whole depth, its rows zero
    past theirs (`expert_shares._laid_depth`)."""
    from flax import linen as nn

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.dense import QUANTIZATION
    from dew.nn.kernels import formats, gemm, generation
    from dew.training import MeshSpec

    experts, width, hidden, tokens, shape = 8, 256, 256 - past, 16, jax.ShapeDtypeStruct
    layer = moe.ExpertMLP(experts, hidden, width, dtype=jnp.bfloat16)

    def bank(depth: int, out: int) -> formats.NvFp4:
        held = depth + past if depth == hidden else depth
        return formats.NvFp4(shape((experts, out, held // 8), jnp.uint32),
                             shape((experts, out, held // 16), jnp.float8_e4m3fn),
                             shape((experts,), jnp.float32), depth=depth if held != depth else None)

    banks = {name: {"kernel": bank(*((hidden, width) if name == "down_proj" else (width, hidden)))}
             for name in ("gate_proj", "up_proj", "down_proj")}

    def drawn(banks, x, weights, ids):
        with moe.inference_exchanges():
            return layer.apply({QUANTIZATION: banks}, x, weights, ids)

    mesh = generation.gpu_mesh(MeshSpec(tensor=2).build(jax.devices()[:2]), "sm90")
    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
          jax.default_matmul_precision("default"), nn.logical_axis_rules(DEFAULT_RULES),
          generation.routes() as routes):
        jax.jit(drawn).trace(
            banks, shape((tokens, width), jnp.bfloat16), shape((tokens, 2), jnp.float32),
            shape((tokens, 2), jnp.int32)).lower(lowering_platforms=("cuda",))
    packed = {route.kernel for route in routes if route.choice is generation.Choice.NVFP4}
    assert packed == {gemm.PACKED.name}, packed
