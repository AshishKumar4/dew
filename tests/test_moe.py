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


def test_a_router_stored_in_bf16_multiplies_its_states_as_they_lie():
    """Bf16 states over a bf16 kernel, as a server holds a checkpoint's, score each expert on par with the
    product of both widened first (check 1), fp32 holding each of their products whole; on a GPU the product
    reads both as they are stored, past a tile of tokens."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact, equations

    from dew.nn.kernels import generation
    from dew.nn.moe import Router

    tokens, width, experts = 512, 64, 16
    router = Router(num_experts=experts, in_features=width, top_k=2)

    def scored(x, kernel):
        return router.apply({"params": {"kernel": kernel}}, x, method="logits")

    def widened(x, kernel):
        return jnp.matmul(*(each.astype(jnp.promote_types(each.dtype, jnp.float32)) for each in (x, kernel)))

    draw = normal_drawn(0x90F7, (1, tokens, width), (width, experts), dtype=jnp.bfloat16)
    assert_as_exact(jax.jit(scored), jax.jit(widened), draw, "a bf16 router's logits", seeds=16)
    with generation.assumed("sm103"):
        traced = jax.make_jaxpr(scored)(*draw(0))
    read = {var.aval.dtype for each in equations(traced, platform="cuda")
            if each.primitive.name == "dot_general" for var in each.invars}
    assert read == {jnp.dtype(jnp.bfloat16)}


@pytest.mark.mesh(devices=2)
def test_a_decode_steps_router_reads_each_devices_tokens():
    """A router's logits over a decode step's 16 tokens that an Explicit data axis splits into two devices'
    8, fewer than a warp's product's rows each (`targets.WARP_PRODUCT_ROWS`), stay their reduction, a plain
    pass's change of the kernel too (`xla_products.weighed_small_product`), where the step's 16 made them a
    padded product (row 19845), and so do two rows of 8 an Auto data axis splits by their logical axes (row
    19859)."""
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
    names = {'grouped_gmm'}
    assert {c.name for c, _ in kernel_launches(lowered)} == names
    assert any(c.name == 'grouped_tgmm' for c, _ in kernel_launches(grad))

    # Serving retains the run's mesh but executes the whole stack, its products each device's own.
    stages = jax.sharding.Mesh(generation.compile_only_gpus('sm103', 2), (STAGE_AXIS,))
    replicated = jax.sharding.NamedSharding(stages, jax.sharding.PartitionSpec())
    args = jax.tree.map(lambda a: a.update(sharding=replicated), (p, x, w, ids))
    with compiling_for('sm103', stages), sharding.whole():
        served = dew.jit(step).trace(*args).lower()
    assert any(c.name == 'grouped_gmm' for c, _ in kernel_launches(served))


def _abstract_banks(form: str, experts: int, width: int, hidden: int) -> dict:
    """An `ExpertMLP`'s three banks as shapes under the collection its call reads them from: bfloat16
    matrices ('bf16') or a served checkpoint's NVFP4 codes ('nvfp4')."""
    from dew.nn.dense import QUANTIZATION
    from dew.nn.kernels import formats

    shape = jax.ShapeDtypeStruct

    def bank(depth: int, out: int) -> dict:
        if form == "bf16":
            return {"kernel": shape((experts, depth, out), jnp.bfloat16)}
        return {"kernel": formats.NvFp4(shape((experts, out, depth // 8), jnp.uint32),
                                        shape((experts, out, depth // 16), jnp.float8_e4m3fn),
                                        shape((experts,), jnp.float32))}

    banks = {name: bank(*((hidden, width) if name == "down_proj" else (width, hidden)))
             for name in ("gate_proj", "up_proj", "down_proj")}
    return {"params" if form == "bf16" else QUANTIZATION: banks}


def _layer_pulled(layer, weights, ids):
    """`layer`'s output at its routes `weights` and `ids`, and its gradients of its parameters and input at
    that output as their cotangent."""
    def pulled(params, x):
        out, pull = jax.vjp(lambda params, x: layer.apply({"params": params}, x, weights, ids), params, x)
        return out, pull(out)

    return pulled


@pytest.mark.parametrize("axes", [
    pytest.param({"tensor": 2}, marks=pytest.mark.mesh(devices=2)),
    pytest.param({"expert": 2, "tensor": 2}, marks=pytest.mark.mesh(devices=4))],
    ids=["tensor", "expert and tensor"])
@pytest.mark.parametrize("top_k", [1, 4])
@pytest.mark.parametrize("form", ["bf16", "nvfp4"])
def test_experts_a_tensor_axis_adds_its_shares_sums_a_row_a_token(form, top_k, axes):
    """Routed experts whose hidden features a tensor axis splits under a combined dispatch: each device's
    share of the down projection's fp32 sums is summed into its tokens first (the combine is linear,
    `expert_shares.summed_landed`), so the devices add a row a token where they would a row a route (four
    routes a token), the rows as before where a route a token is as many, over dense banks and a served
    checkpoint's NVFP4 ones; beside an expert axis whose devices each project their own experts' rows too
    (a global dispatch's, `own_experts.OwnExperts`), each device's rows read where they lie among every
    device's (`Combined.places`)."""
    from flax import linen as nn
    from reference_error import equations

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.training import MeshSpec

    experts, width, hidden, tokens, shape = 8, 256, 256, 16, jax.ShapeDtypeStruct
    layer = moe.ExpertMLP(experts, hidden, width, dtype=jnp.bfloat16,
                          dispatch="global" if "expert" in axes else "auto")

    def drawn(banks, x, weights, ids):
        with moe.inference_exchanges():
            return layer.apply(banks, x, weights, ids)

    mesh = MeshSpec(**axes).build(jax.devices()[:int(np.prod(list(axes.values())))])
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh), nn.logical_axis_rules(DEFAULT_RULES):
        program = jax.make_jaxpr(drawn)(_abstract_banks(form, experts, width, hidden),
                                        shape((tokens, width), jnp.bfloat16),
                                        shape((tokens, top_k), jnp.float32),
                                        shape((tokens, top_k), jnp.int32))
    summed = [each.aval.size * each.aval.dtype.itemsize for equation in equations(program)
              if equation.primitive.name.startswith("psum") and "tensor" in equation.params["axes"]
              for each in equation.invars]
    assert summed and max(summed) <= tokens * width * 4, (summed, tokens * width * 4)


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

    pulled = _layer_pulled(layer, weights, ids)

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


OWN_EXPERTS = pytest.mark.parametrize("axes", [
    pytest.param({"expert": 2}, marks=pytest.mark.mesh(devices=2)),
    pytest.param({"expert": 2, "tensor": 2}, marks=pytest.mark.mesh(devices=4)),
    pytest.param({"expert": 2, "fsdp": 2}, marks=pytest.mark.mesh(devices=4))],
    ids=["expert", "expert and tensor", "expert and fsdp"])
"""An expert axis splitting the experts' banks, alone, beside a tensor axis splitting their hidden
features, or beside an fsdp axis splitting them too, over rows its devices divide and no more: the
rows split over the expert axis, each device's own over fsdp."""


def _own_rows(axes: dict, odd: int) -> int:
    """`odd` rows, which no batch axis divides, or one fewer beside fsdp, which the expert axis alone does."""
    return odd - 1 if "fsdp" in axes else odd


@OWN_EXPERTS
@pytest.mark.parametrize("form", ["bf16", "nvfp4"])
def test_experts_an_expert_axis_splits_launch_their_products_over_rows_every_device_holds(form, axes):
    """A global dispatch over rows the axes splitting its banks by their experts leave whole (`OWN_EXPERTS`):
    each device projects its own experts' rows (`own_experts.OwnExperts`), every product Rime's
    grouped GEMM or the packed NVFP4 launch over its own banks or its share of them, none a placement's
    refusal handed to XLA, which multiplied the banks the partitioner split."""
    from flax import linen as nn

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.kernels import gemm, generation
    from dew.training import MeshSpec

    experts, width, hidden, tokens, shape = 8, 256, 256, _own_rows(axes, 15), jax.ShapeDtypeStruct
    layer = moe.ExpertMLP(experts, hidden, width, dtype=jnp.bfloat16, dispatch="global")
    banks = _abstract_banks(form, experts, width, hidden)

    def drawn(banks, x, weights, ids):
        def call(x):
            return layer.apply(banks, x, weights, ids)

        with moe.inference_exchanges():
            out = call(x)
        return out, jax.vjp(call, x)[1](out) if form == "bf16" else ()

    devices = int(np.prod(list(axes.values())))
    mesh = generation.gpu_mesh(MeshSpec(**axes).build(jax.devices()[:devices]), "sm90")
    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
          jax.default_matmul_precision("default"), nn.logical_axis_rules(DEFAULT_RULES),
          generation.routes() as routes):
        jax.jit(drawn).trace(
            banks, shape((tokens, width), jnp.bfloat16), shape((tokens, 2), jnp.float32),
            shape((tokens, 2), jnp.int32)).lower(lowering_platforms=("cuda",))
    placed = [route for route in routes if route.refusal is not None and route.refusal.code == "placement"]
    products = {route.kernel for route in routes
                if route.choice in (generation.Choice.GROUPED_MATMUL, generation.Choice.NVFP4)}
    assert not placed and products == ({"rime"} if form == "bf16" else {gemm.PACKED.name}), (placed, products)


@OWN_EXPERTS
@pytest.mark.parametrize("top_k", [2, 4])
def test_experts_an_expert_axis_splits_compute_over_rows_every_device_holds_as_one_device_does(top_k, axes):
    """A global dispatch over rows the axes splitting its banks by their experts leave whole (`OWN_EXPERTS`):
    each device projects its own experts' rows, and the layer's output and every gradient are one
    device's, the devices adding their routes' rows (two a token) or each token's sum of them (four)."""
    from flax import linen as nn
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.training import MeshSpec

    experts, width, hidden, tokens = 8, 64, 128, _own_rows(axes, 31)
    rng = np.random.default_rng(0x7F)
    layer = moe.ExpertMLP(experts, hidden, width, dtype=jnp.bfloat16, dispatch="global")
    x = jnp.asarray(rng.normal(size=(tokens, width)), jnp.bfloat16)
    ids = jnp.asarray(np.stack([rng.permutation(experts)[:top_k] for _ in range(tokens)]), jnp.int32)
    weights = jnp.asarray(rng.uniform(size=(tokens, top_k)), jnp.float32)
    params = nn.unbox(layer.init(jax.random.key(0), x, weights, ids))["params"]

    pulled = _layer_pulled(layer, weights, ids)

    whole = jax.jit(pulled)(params, x)
    mesh = MeshSpec(**axes).build(jax.devices()[:int(np.prod(list(axes.values())))])
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        split = jax.jit(pulled)(params, x)
    for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(split), jax.tree.leaves(whole),
                                 strict=True):
        assert_rows_near(np.asarray(got, np.float32).reshape(-1, got.shape[-1]),
                         np.asarray(want, np.float32).reshape(-1, want.shape[-1]),
                         jax.tree_util.keystr(path), scaled=2e-2)


@OWN_EXPERTS
def test_experts_scaling_their_inputs_over_rows_every_device_holds_sum_a_tokens_routes_wide(axes):
    """A global dispatch scaling its inputs by their routing weights (`scale_inputs`), four routes a token,
    run on each device's own experts (`own_experts.OwnExperts`): a token's routes' cotangents are summed
    into it wide (`expert_routes._routes`), as one device's product sums them, never scattered into it in
    bfloat16, which loses its three routes through experts a 2**-9 of its first's (row 21733), alone, beside
    a tensor axis or beside fsdp."""
    from flax import linen as nn
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.training import MeshSpec

    experts, width, hidden, tokens = 8, 64, 128, _own_rows(axes, 31)
    rng = np.random.default_rng(0x733)
    layer = moe.ExpertMLP(experts, hidden, width, dtype=jnp.bfloat16, dispatch="global", scale_inputs=True)
    x = jnp.asarray(rng.normal(size=(tokens, width)), jnp.bfloat16)
    # Each token's first route on the first device, its other three on the second.
    ids = jnp.asarray(np.tile([0, 4, 5, 6], (tokens, 1)), jnp.int32)
    weights = jnp.ones((tokens, 4), jnp.float32)
    params = nn.unbox(layer.init(jax.random.key(0), x, weights, ids))["params"]
    # Experts 4 to 6 expert 0's, their outputs a 2**-9 of its.
    params = {name: {"kernel": bank["kernel"].at[4:7].set(
        bank["kernel"][0] * (2.0**-9 if name == "down_proj" else 1.0))} for name, bank in params.items()}

    def pulled(params, x):
        out, pull = jax.vjp(lambda x: layer.apply({"params": params}, x, weights, ids), x)
        return pull(out * 2.0**6)[0]

    whole = jax.jit(pulled)(params, x)
    mesh = MeshSpec(**axes).build(jax.devices()[:int(np.prod(list(axes.values())))])
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        split = jax.jit(pulled)(params, x)
    # A tensor axis's shares add their sums in another order, a bfloat16 step of an entry their cancellation
    # leaves small, far within the step of a row's largest that a token's lost routes take.
    assert_rows_near(np.asarray(split, np.float32), np.asarray(whole, np.float32), "the input's gradient",
                     scaled=2.0**-12)


@OWN_EXPERTS
@pytest.mark.parametrize("routed", ["experts", "experts past a capacity", "GPT-OSS's experts"])
@pytest.mark.parametrize("top_k", [1, 4])
def test_experts_over_rows_every_device_holds_add_the_fewest_bytes_across_their_owners(top_k, routed, axes):
    """A global dispatch's own experts (`own_experts.OwnExperts`) under a combined dispatch, forward and
    back: the devices add each token's fp32 accumulator, each device's own routes summed into it first, and
    each token's fp32 cotangent, each device's own routes' summed into it first, where that is fewer bytes
    than its routes' bf16 rows (four routes a token), and the rows where it is not (one), so no sum over
    the experts' owners carries more, alone, beside a tensor axis or beside fsdp: an `ExpertMLP`'s, one
    dropping routes past a capacity, a dropped route's row the zeros its owners lay (`ZeroesUngrouped`), and
    GPT-OSS's, whose routes the dispatch weighs (row 21757)."""
    from flax import linen as nn
    from reference_error import equations

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.gpt_oss import GptOssExperts
    from dew.training import MeshSpec

    experts, width, hidden, shape = 8, 256, 256, jax.ShapeDtypeStruct
    tokens = _own_rows(axes, 15)
    layer = (GptOssExperts(width, hidden, experts, dispatch="global", dtype=jnp.bfloat16)
             if routed.startswith("GPT") else
             moe.ExpertMLP(experts, hidden, width, dtype=jnp.bfloat16, dispatch="global",
                           capacity_factor=2.0 if "capacity" in routed else None))
    call = (shape((tokens, width), jnp.bfloat16), shape((tokens, top_k), jnp.float32),
            shape((tokens, top_k), jnp.int32))
    banks = jax.tree.map(lambda leaf: shape(leaf.shape, jnp.bfloat16), jax.eval_shape(
        lambda *call: nn.unbox(layer.init(jax.random.key(0), *call))["params"], *call))
    mesh = MeshSpec(**axes).build(jax.devices()[:int(np.prod(list(axes.values())))])
    def pulled(banks, x, weights, ids):
        out, pull = jax.vjp(lambda x: layer.apply({"params": banks}, x, weights, ids), x)
        return pull(out)

    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh), nn.logical_axis_rules(DEFAULT_RULES):
        program = jax.make_jaxpr(pulled)(banks, *call)
    # The owners' axis: the expert axis, or fsdp beside rows the expert axis splits.
    owners, local = ("fsdp", tokens // 2) if "fsdp" in axes else ("expert", tokens)
    summed = [each.aval.size * each.aval.dtype.itemsize for equation in equations(program)
              if equation.primitive.name.startswith("psum") and owners in equation.params["axes"]
              for each in equation.invars]
    least = local * width * min(4, 2 * top_k)
    assert summed and max(summed) <= least, (summed, least)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("adapted", [False, True], ids=["plain", "adapted"])
def test_experts_over_rows_every_device_holds_sum_their_tokens_in_the_whole_sums_accumulator(adapted):
    """A combined dispatch's own experts (`own_experts.OwnExperts`) under float64 routing weights, eight
    routes a token: each device's sum of its own routes into their tokens is kept in the whole sum's float64
    accumulator until the devices' are added, so two alike experts on two devices, weighed 1 + 2**-40 and
    -1, leave each token the residual a float32 sum would lose, as one device does; and so under an adapter
    whose one pair of factors every expert shares (`LoRA`'s `expert_groups` of one), its update one dense
    product added to each device's sum (`expert_low_rank.prior_product`) in that accumulator."""
    from flax import linen as nn
    from reference_error import assert_rows_near

    from dew.lora import LoRA
    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.sharding import LOW_RANK_FACTORS
    from dew.training import MeshSpec

    experts, width, hidden, tokens, residual = 8, 64, 64, 15, 2.0**-40
    rng = np.random.default_rng(0x666)

    class Routed(nn.Module):
        # The expert layer as a mixture holds it (`experts`), whose banks an adapter finds by that name.
        @nn.compact
        def __call__(self, x, weights, ids):
            return moe.ExpertMLP(experts, hidden, width, dtype=jnp.bfloat16, dispatch="global",
                                 name="experts")(x, weights, ids)

    def alike(path, leaf):
        # Expert 4, the other device's, as expert 0; the adapter's B drawn, the one every expert shares.
        name = getattr(path[-1], "key", None)
        if name == LOW_RANK_FACTORS[1]:
            return jnp.asarray(rng.standard_normal(leaf.shape), leaf.dtype)
        return leaf.at[4].set(leaf[0]) if name == "kernel" else leaf

    with jax.enable_x64(new_val=True):
        layer = Routed()
        x = jnp.asarray(rng.standard_normal((tokens, width)), jnp.bfloat16)
        ids = jnp.asarray(np.tile([0, 4, 1, 2, 3, 5, 6, 7], (tokens, 1)), jnp.int32)
        weights = jnp.asarray(np.tile([1 + residual, -1, 0, 0, 0, 0, 0, 0], (tokens, 1)), jnp.float64)
        variables = nn.unbox(layer.init(jax.random.key(0), x, weights, ids))
        if adapted:
            adapter = LoRA(rank=2, modules=("down_proj",), expert_groups=1).apply(layer, variables, key=1)
            layer, variables = adapter.model, adapter.variables
        variables = jax.tree_util.tree_map_with_path(alike, variables)
        apply = jax.jit(lambda variables, x: layer.apply(variables, x, weights, ids))
        whole = apply(variables, x)
        mesh = MeshSpec(expert=2).build(jax.devices()[:2])
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
            split = apply(variables, x)
    # The residuals at their rows' own magnitude (a power of two's scaling, exact).
    found, wanted = (np.asarray(each, np.float64) / residual for each in (split, whole))
    assert np.abs(wanted).max() > 0
    assert_rows_near(found, wanted, "tokens", scaled=2e-2)


def test_a_devices_own_rows_read_in_an_adapters_order_weigh_and_sum_into_their_tokens_as_before():
    """A combine whose rows lie in an order of their own (`Combined.places`: a device's own experts' rows
    among every device's routes, `own_experts.OwnExperts`), its rows read again in another order (an
    adapter's, each of its factor groups' rows together, `expert_low_rank._reordered`), weighs and sums each
    row into its token at its own route's weight as before, forward and back."""
    from dew.nn.expert_low_rank import _reordered
    from dew.nn.expert_routes import _combined_with
    from dew.nn.kernels.combined import Combined

    tokens, top_k, width, held = 6, 2, 8, 7
    rng = np.random.default_rng(0x5A7)
    order = jnp.asarray(rng.permutation(tokens * top_k), jnp.int32)
    weights = jnp.asarray(rng.uniform(0.5, 2.0, (tokens, top_k)), jnp.float32)
    # This device's rows: seven of the twelve sorted routes, each route's row the rows' count for none.
    mine = np.sort(rng.choice(tokens * top_k, held, replace=False))
    place = np.full(tokens * top_k, held, np.int32)
    place[mine] = np.arange(held)
    combine = Combined(order, jnp.argsort(order).astype(jnp.int32).reshape(tokens, top_k), weights,
                       jax.lax.stop_gradient(weights.ravel()[order]),
                       places=(jnp.asarray(mine, jnp.int32), jnp.asarray(place)))
    rows = jnp.asarray(rng.standard_normal((held, width)), jnp.float32)
    moved = jnp.asarray(rng.standard_normal((tokens, width)), jnp.float32)
    read = jnp.asarray(rng.permutation(held), jnp.int32)

    def summed(rows, combine):
        out, pull = jax.vjp(lambda rows: _combined_with(rows, combine), rows)
        return out, pull(moved)[0]

    out, back = summed(rows, combine)
    assert np.abs(np.asarray(out)).max() > 0
    again, back_again = summed(rows[read], _reordered(combine, read))
    np.testing.assert_array_equal(np.asarray(again), np.asarray(out))
    np.testing.assert_array_equal(np.asarray(back_again), np.asarray(back)[np.asarray(read)])


@pytest.mark.mesh(devices=2)
def test_each_devices_own_experts_hand_their_landing_to_the_gathered_projection_the_dispatch_names():
    """A combined global dispatch over rows every device holds, each device projecting its own experts
    (`own_experts.OwnExperts`): each device's rows and their landing are the projection's the dispatch names
    for them (`gathered_project`), its `project` a plain grouped product of sorted rows alone, and the
    tokens' sums are one device's."""
    from flax import linen as nn
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.expert_parameters import EXPERT_AXES
    from dew.training import MeshSpec

    experts, width, tokens = 4, 64, 15
    rng = np.random.default_rng(0x6A7)
    bank = jnp.asarray(rng.standard_normal((experts, width, width)) / 8, jnp.bfloat16)
    x = jnp.asarray(rng.standard_normal((tokens, width)), jnp.bfloat16)
    # Four routes a token, so each device sums its own into their tokens first (`combined.summed_first`).
    ids = jnp.asarray(np.stack([rng.permutation(experts) for _ in range(tokens)]), jnp.int32)
    weights = jnp.asarray(rng.dirichlet(np.ones(experts), tokens), jnp.float32)

    def project(rows, sizes, experts, kernel):
        return jax.lax.ragged_dot(rows, kernel, sizes), ()

    def gathered_project(rows, sizes, experts, kernel):
        return moe.expert_projection(rows, kernel, sizes, jnp.bfloat16, "auto", None, scatter=rows.slots), ()

    def dispatched(x, weights, bank):
        out, _ = moe.expert_dispatch(project, x, ids, bank, [EXPERT_AXES["gate_proj"]], num_experts=experts,
                                     dispatch="global", output_dtype=jnp.bfloat16, input_weights=weights,
                                     gathered_project=gathered_project, combined=True)
        return out

    whole = jax.jit(dispatched)(x, weights, bank)
    with jax.set_mesh(MeshSpec(expert=2).build(jax.devices()[:2])), nn.logical_axis_rules(DEFAULT_RULES):
        split = jax.jit(dispatched)(x, weights, bank)
    assert_rows_near(np.asarray(split, np.float32), np.asarray(whole, np.float32), "tokens", scaled=2.0**-7)


@pytest.mark.mesh(devices=2)
def test_a_dispatch_refuses_a_bank_of_other_experts_than_it_routes():
    """An expert dispatch of four experts whose gate bank holds two, held whole beside an up bank its
    expert axis splits, over rows every device holds, is refused before any device reads its own experts
    (`expert_parameters.admitted_banks`), where each device's read of its own two would clamp into the two
    the bank holds, the second device's routes to experts 2 and 3 taking experts 0 and 1's gate."""
    from flax import linen as nn
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.expert_parameters import EXPERT_AXES

    experts, width, tokens = 4, 32, 7
    rng = np.random.default_rng(0x6A8)
    bank = jnp.asarray(rng.standard_normal((experts, width, width)), jnp.float32)
    ids = jnp.asarray(np.stack([rng.permutation(experts)[:2] for _ in range(tokens)]), jnp.int32)

    def project(rows, sizes, experts, banks):
        gate, up = (moe.expert_projection(rows, each, sizes, jnp.float32, "auto", None) for each in banks)
        return gate * up, ()

    mesh = jax.make_mesh((2,), ("expert",), devices=jax.devices()[:2], axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        banks = (jax.device_put(bank[:2], NamedSharding(mesh, P())),
                 jax.device_put(bank, NamedSharding(mesh, P("expert"))))
        x = jax.device_put(jnp.asarray(rng.standard_normal((tokens, width)), jnp.float32),
                           NamedSharding(mesh, P()))
        with pytest.raises(ValueError):
            moe.expert_dispatch(project, x, ids, banks, [EXPERT_AXES["gate_proj"], EXPERT_AXES["up_proj"]],
                                num_experts=experts, dispatch="global", output_dtype=jnp.float32)


@pytest.mark.mesh(devices=2)
def test_a_stacks_packed_planes_its_experts_axis_splits_apart_compute_as_one_device_does():
    """A scanned load's stacked NVFP4 bank read in place (`Layered`) whose words an expert axis splits by
    their experts and whose block scales another axis does: each plane's experts' placement is read
    (`expert_parameters._parameter_specs`), so no device projects its own experts' words through scales it
    holds none of its own, and the dispatch computes what one device does."""
    import dataclasses

    from flax import linen as nn
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.expert_parameters import EXPERT_AXES, Layered
    from dew.nn.kernels import formats

    layers, experts, width, tokens = 2, 4, 64, 7
    rng = np.random.default_rng(0x6A9)
    bank = formats.NvFp4.quantized(jnp.asarray(rng.standard_normal((layers * experts, width, width)),
                                               jnp.float32))
    stack = jax.tree.map(lambda plane: plane.reshape(layers, experts, *plane.shape[1:]), bank)
    x = jnp.asarray(rng.standard_normal((tokens, width)), jnp.bfloat16)
    ids = jnp.asarray(np.stack([rng.permutation(experts)[:2] for _ in range(tokens)]), jnp.int32)

    def project(rows, sizes, experts, kernel):
        return moe.expert_projection(rows, kernel, sizes, jnp.bfloat16, "auto", None), ()

    def dispatched(x, stack):
        out, _ = moe.expert_dispatch(project, x, ids, Layered(stack, jnp.int32(1)),
                                     [EXPERT_AXES["gate_proj"]], num_experts=experts, dispatch="auto",
                                     output_dtype=jnp.bfloat16)
        return out

    whole = jax.jit(dispatched)(x, stack)
    mesh = jax.make_mesh((2, 1), ("expert", "fsdp"), devices=jax.devices()[:2],
                         axis_types=(AxisType.Explicit,) * 2)
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        placed = dataclasses.replace(
            stack, words=jax.device_put(stack.words, NamedSharding(mesh, P(None, "expert"))),
            scales=jax.device_put(stack.scales, NamedSharding(mesh, P(None, "fsdp"))),
            scale=jax.device_put(stack.scale, NamedSharding(mesh, P(None, "expert"))))
        split = jax.jit(dispatched)(jax.device_put(x, NamedSharding(mesh, P())), placed)
    assert_rows_near(np.asarray(split, np.float32), np.asarray(whole, np.float32), "tokens", scaled=1e-6)


@pytest.mark.parametrize("routed", ["one device", *(pytest.param(routed, marks=pytest.mark.mesh(devices=2))
                                                    for routed in ("exchange", "own experts"))])
def test_gpt_oss_experts_sum_their_routes_in_their_weights_width(routed):
    """GPT-OSS's bf16 experts under float32 routing weights weigh and sum each token's routes in the
    weights' width and return that sum, as a layer weighing its routes' rows itself does, on one device,
    over an exchange or each device's own experts (`expert_dispatch`'s `summed_dtype`): a token's routes
    to two alike experts, on two devices where the experts split, weighed 1 and 2**-12, leave it 2**-12 of
    the one route's row beyond that row, which a bf16 sum rounds away; and a capacity admitting none of a
    token's routes returns zeros of that width."""
    import contextlib

    from flax import linen as nn
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn.gpt_oss import GptOssExperts
    from dew.training import MeshSpec

    experts, hidden, inner, tokens, small = 4, 64, 32, 15, 2.0**-12
    dispatch = "exchange" if routed == "exchange" else "global"
    layer = GptOssExperts(hidden, inner, experts, dispatch=dispatch, dtype=jnp.bfloat16)
    rng = np.random.default_rng(0x6F55)
    x = jnp.asarray(rng.standard_normal((tokens, hidden)), jnp.bfloat16)
    ids = jnp.asarray(np.tile([0, 2], (tokens, 1)), jnp.int32)
    weights = jnp.asarray(np.tile([1.0, small], (tokens, 1)), jnp.float32)
    params = nn.unbox(layer.init(jax.random.key(0), x, weights, ids))["params"]
    # Its biases drawn, and expert 2, the other device's where the experts split, as expert 0.
    params = {name: leaf + jnp.asarray(rng.standard_normal(leaf.shape), leaf.dtype) * 0.1
              for name, leaf in params.items()}
    params = {name: leaf.at[2].set(leaf[0]) for name, leaf in params.items()}
    empty = GptOssExperts(hidden, inner, experts, dispatch=dispatch, capacity_factor=0.5, dtype=jnp.bfloat16)

    def run(layer):
        return jax.jit(lambda x, weights, ids: layer.apply({"params": params}, x, weights, ids))

    mesh = MeshSpec(expert=2).build(jax.devices()[:2]) if routed != "one device" else None
    with jax.set_mesh(mesh) if mesh else contextlib.nullcontext(), nn.logical_axis_rules(DEFAULT_RULES):
        both, one = run(layer)(x, weights, ids), run(layer)(x, weights[:, :1], ids[:, :1])
        none = run(empty)(x[:1], weights[:1], ids[:1])
    found = (np.asarray(both, np.float64) - np.asarray(one, np.float64)) / small
    assert_rows_near(found, np.asarray(one, np.float64), "the second route's row", scaled=2.0**-8)
    assert none.dtype == both.dtype
    np.testing.assert_array_equal(np.asarray(none), np.zeros((1, hidden), np.float32))


@pytest.mark.parametrize("gathered", [False, True], ids=["projected", "gathered"])
def test_a_combined_dispatch_rounds_its_sums_once_to_the_dtype_asked_of_them(gathered):
    """A combined dispatch over bf16 products and float64 routing weights, asked its sums in float32
    (`expert_dispatch`'s `summed_dtype`): each token's routes summed in their float64 accumulator, as asked
    in float64, and rounded once to float32, its projection summing them or a gathered one."""
    from dew.nn import moe
    from dew.nn.expert_parameters import EXPERT_AXES

    rng = np.random.default_rng(0x5F32)
    with jax.enable_x64(new_val=True):
        bank = jnp.asarray(rng.standard_normal((4, 16, 8)), jnp.bfloat16)
        x = jnp.asarray(rng.standard_normal((5, 16)), jnp.bfloat16)
        ids = jnp.asarray(np.stack([rng.permutation(4)[:2] for _ in range(5)]), jnp.int32)
        weights = jnp.asarray(rng.uniform(0.1, 1.0, (5, 2)) / 3, jnp.float64)

        def project(rows, sizes, experts, kernel):
            return moe.expert_projection(rows, kernel, sizes, jnp.bfloat16, "auto", None), ()

        def gathered_project(rows, sizes, experts, kernel):
            out = moe.expert_projection(rows, kernel, sizes, jnp.bfloat16, "auto", None, scatter=rows.slots)
            return out, ()

        def summed(dtype):
            return moe.expert_dispatch(project, x, ids, bank, [EXPERT_AXES["gate_proj"]], num_experts=4,
                                       dispatch="global", output_dtype=jnp.bfloat16, input_weights=weights,
                                       combined=True, summed_dtype=dtype,
                                       gathered_project=gathered_project if gathered else None)[0]

        narrow, wide = summed(jnp.float32), summed(jnp.float64)
    assert narrow.dtype == jnp.float32 and wide.dtype == jnp.float64, (narrow.dtype, wide.dtype)
    np.testing.assert_array_equal(np.asarray(narrow), np.asarray(wide).astype(np.float32))


def test_a_wide_combined_dispatchs_gradients_read_its_cotangent_at_its_width():
    """A combined dispatch over bf16 products asked its sums in float32 (`summed_dtype`), those sums its own
    output, which no caller rounds (`Combined.deferred`): its rows' and its bank's gradients read the
    output's float32 cotangent whole (`combined.read`, row 21855). Two tokens of one row routed to one
    identity expert, their cotangents 1 + 2**-8 and -1, leave the bank 2**-8 of the row, where the
    cotangents rounded to bf16 first cancel to none, and the first token's row 1 + 2**-8."""
    from dew.nn import moe
    from dew.nn.expert_parameters import EXPERT_AXES

    experts, width = 2, 8
    bank = jnp.broadcast_to(jnp.eye(width, dtype=jnp.bfloat16), (experts, width, width))
    ids, weights = jnp.zeros((2, 1), jnp.int32), jnp.ones((2, 1), jnp.float32)
    moved = jnp.asarray([[1 + 2.0**-8] * width, [-1.0] * width], jnp.float32)

    def project(rows, sizes, experts, kernel):
        return moe.expert_projection(rows, kernel, sizes, jnp.bfloat16, "auto", None), ()

    def gathered_project(rows, sizes, experts, kernel):
        out = moe.expert_projection(rows, kernel, sizes, jnp.bfloat16, "auto", None, scatter=rows.slots)
        return out, ()

    def dispatched(x, bank):
        return moe.expert_dispatch(project, x, ids, bank, [EXPERT_AXES["gate_proj"]], num_experts=experts,
                                   dispatch="global", output_dtype=jnp.bfloat16, input_weights=weights,
                                   combined=True, summed_dtype=jnp.float32,
                                   gathered_project=gathered_project)[0]

    out, pull = jax.vjp(dispatched, jnp.ones((2, width), jnp.float32), bank)
    assert out.dtype == jnp.float32, out.dtype
    d_x, d_bank = pull(moved)
    np.testing.assert_array_equal(np.asarray(d_bank[0], np.float32), np.full((width, width), 2.0**-8))
    np.testing.assert_array_equal(np.asarray(d_x[0]), np.full((width,), 1 + 2.0**-8, np.float32))


def test_an_adapted_expert_layers_routes_weights_take_no_grouped_product_of_their_own():
    """An expert layer adapting its down projections (`LoRA`) in bf16, its tokens' routes combined in one
    wide accumulator its caller rounds (`combined.deferred_wide`): the routes' weights take their gradient
    from the down projection's input-gradient product, whose cotangent the compute dtype holds whole, no
    grouped product of their own beside it (`gemm._pulled`): the gradient's grouped products are those of
    the same gradient taken of the rows and parameters alone."""
    from flax import linen as nn
    from reference_error import equations

    from dew.lora import LoRA
    from dew.nn import moe

    class Routed(nn.Module):
        # The expert layer as a mixture holds it (`experts`), whose banks an adapter finds by that name.
        @nn.compact
        def __call__(self, x, weights, ids):
            return moe.ExpertMLP(4, 32, 32, dtype=jnp.bfloat16, dispatch="global", name="experts")(
                x, weights, ids)

    rng = np.random.default_rng(0x1A4D)
    layer = Routed()
    x = jnp.asarray(rng.standard_normal((8, 32)), jnp.bfloat16)
    ids = jnp.asarray(np.stack([rng.permutation(4)[:2] for _ in range(8)]), jnp.int32)
    weights = jnp.asarray(rng.dirichlet(np.ones(2), 8), jnp.float32)
    adapter = LoRA(rank=2, modules=("down_proj",)).apply(
        layer, nn.unbox(layer.init(jax.random.key(0), x, weights, ids)), key=1)

    def loss(params, x, weights):
        out = adapter.model.apply({**adapter.variables, "params": params}, x, weights, ids)
        return jnp.sum(jnp.square(jnp.asarray(out, jnp.float32)))

    def products(argnums: tuple[int, ...]) -> int:
        program = jax.make_jaxpr(jax.grad(loss, argnums=argnums))(adapter.variables["params"], x, weights)
        return sum(equation.primitive.name == "ragged_dot_general"
                   for equation in equations(program, platform="cpu"))

    assert products((0, 1, 2)) == products((0, 1)), (products((0, 1, 2)), products((0, 1)))


@pytest.mark.mesh(devices=2)
def test_experts_beside_replicated_biases_run_on_each_devices_own_experts():
    """GPT-OSS's experts on an Explicit expert axis, their banks split over it and their biases held whole on
    every device: rows no batch axis divides still run on each device's own experts
    (`own_experts.OwnExperts`, its rows' outputs added over the experts' axis), each reading its own
    experts' biases, where the partitioner would gather every bank whole for each product, and the layer
    computes and learns, its biases' gradients too, as one device does."""
    from flax import linen as nn
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near, equations

    from dew.mesh import DEFAULT_RULES
    from dew.nn.gpt_oss import GptOssExperts

    experts, hidden, inner, tokens = 4, 64, 32, 15
    layer = GptOssExperts(hidden_size=hidden, intermediate_size=inner, num_local_experts=experts,
                          dispatch="global", dtype=jnp.float32)
    rng = np.random.default_rng(0x665)
    x = jnp.asarray(rng.standard_normal((tokens, hidden)), jnp.float32)
    ids = jnp.asarray(np.stack([rng.permutation(experts)[:2] for _ in range(tokens)]), jnp.int32)
    weights = jnp.asarray(rng.uniform(size=(tokens, 2)), jnp.float32)
    params = nn.unbox(layer.init(jax.random.key(0), x, weights, ids))["params"]
    # Biases of their own, which a device reading another's experts' would show.
    params = {name: leaf + jnp.asarray(rng.standard_normal(leaf.shape), leaf.dtype) * 0.1
              for name, leaf in params.items()}

    def loss(params, x):
        out = layer.apply({"params": params}, x, weights, ids)
        return jnp.sum(jnp.square(out)), out

    learned = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)
    whole = jax.jit(learned)(params, x)
    mesh = jax.make_mesh((2,), ("expert",), devices=jax.devices()[:2], axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        placed = {name: jax.device_put(leaf, NamedSharding(mesh, P("expert") if leaf.ndim == 3 else P()))
                  for name, leaf in params.items()}
        rows = jax.device_put(x, NamedSharding(mesh, P()))
        program = jax.make_jaxpr(loss)(placed, rows)
        split = jax.jit(learned)(placed, rows)
    owned = [equation for equation in equations(program)
             if equation.primitive.name.startswith("psum") and "expert" in equation.params["axes"]]
    assert owned, "no device ran its own experts"
    for (path, found), wanted in zip(jax.tree_util.tree_leaves_with_path(split), jax.tree.leaves(whole),
                                     strict=True):
        found, wanted = (np.asarray(each, np.float32).reshape(-1, np.shape(each)[-1] if np.ndim(each) else 1)
                         for each in (found, wanted))
        assert_rows_near(found, wanted, jax.tree_util.keystr(path), scaled=1e-5)


@pytest.mark.mesh(devices=2)
def test_an_adapters_dropout_over_each_devices_own_experts_draws_each_devices_own_mask():
    """A global dispatch's own experts (`own_experts.OwnExperts`) under an adapter's dropout over their down
    projections: a token every device holds routed to an expert of each of two devices, its experts and
    their adapters alike and its routes weighed 1 and -1, so that the two cancel where their masks agree.
    Each device draws its own mask over the rows it holds, at the same offsets as the other's, so the output
    is the masks' difference; and the pullback reads the masks the forward drew: the output, linear in the
    adapter's B, is its gradient's product with B."""
    from flax import linen as nn
    from reference_error import assert_rows_near

    from dew.lora import LoRA
    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.sharding import LOW_RANK_FACTORS
    from dew.training import MeshSpec

    width, rng = 32, np.random.default_rng(0x5EED)

    class Routed(nn.Module):
        # The expert layer as a mixture holds it (`experts`), whose banks an adapter finds by that name.
        @nn.compact
        def __call__(self, x, weights, ids):
            return moe.ExpertMLP(4, width, width, dtype=jnp.float32, dispatch="global", implementation="xla",
                                 name="experts")(x, weights, ids)

    layer = Routed()
    x = jnp.asarray(rng.standard_normal((1, width)), jnp.float32)
    ids, weights = jnp.asarray([[0, 2]], jnp.int32), jnp.asarray([[1.0, -1.0]], jnp.float32)
    adapter = LoRA(rank=2, modules=("down_proj",), dropout=0.5).apply(
        layer, nn.unbox(layer.init(jax.random.key(0), x, weights, ids)), key=1)

    def alike(path, leaf):
        # Every expert's matrices its first's, the bank's and the adapter's, the adapter's B drawn whole.
        name = getattr(path[-1], "key", None)
        if name == LOW_RANK_FACTORS[1]:
            leaf = jnp.asarray(rng.standard_normal(leaf.shape), leaf.dtype)
        return jnp.broadcast_to(leaf[:1], leaf.shape) if name in ("kernel", *LOW_RANK_FACTORS) else leaf

    variables = jax.tree_util.tree_map_with_path(alike, adapter.variables)
    moved = jnp.asarray(rng.standard_normal((1, width)), jnp.float32)

    def run(params):
        return adapter.model.apply({**variables, "params": params}, x, weights, ids,
                                   rngs={"dropout": jax.random.key(2)})

    def unadapted(params):
        # The adapter's B zero: the layer's own routes, which cancel.
        return jax.tree_util.tree_map_with_path(lambda path, leaf: jnp.zeros_like(leaf) if getattr(
            path[-1], "key", None) == LOW_RANK_FACTORS[1] else leaf, params)

    params = variables["params"]
    with jax.set_mesh(MeshSpec(expert=2).build(jax.devices()[:2])), nn.logical_axis_rules(DEFAULT_RULES):
        out, base = jax.jit(run)(params), jax.jit(run)(unadapted(params))
        pulled = jax.jit(jax.grad(lambda params: jnp.sum(run(params) * moved)))(params)
    np.testing.assert_array_equal(np.asarray(base), np.zeros_like(base))
    assert np.abs(np.asarray(out)).max() > 0, out
    b = [(leaf, grad) for (path, leaf), grad in zip(
        jax.tree_util.tree_leaves_with_path(params), jax.tree.leaves(pulled), strict=True)
        if getattr(path[-1], "key", None) == LOW_RANK_FACTORS[1]]
    assert b
    assert_rows_near(np.asarray([[sum(float(jnp.sum(leaf * grad)) for leaf, grad in b)]]),
                     np.asarray([[float(jnp.sum(out * moved))]]), "the output by B's gradient", scaled=1e-5)


@pytest.mark.mesh(devices=2)
def test_a_tokens_routes_to_two_devices_own_experts_add_their_gradient_before_it_rounds():
    """A global dispatch over a row every device holds, its experts split over an expert axis: a token's
    routes to experts of two devices each give its gradient a part, added before their one rounding, so
    where two large parts cancel, the small one beside them is the gradient, which a device's part rounded
    to bf16 by itself has lost."""
    from flax import linen as nn

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.expert_parameters import EXPERT_AXES
    from dew.training import MeshSpec

    bank = jnp.broadcast_to(jnp.eye(128, dtype=jnp.bfloat16), (4, 128, 128))
    ids = jnp.asarray([[0, 1, 2]], jnp.int32)
    moved = jnp.zeros((1, 3, 128), jnp.bfloat16).at[0, :, 0].set(jnp.asarray([1, 2.0**-12, -1], jnp.bfloat16))

    def project(rows, sizes, experts, kernel):
        return moe.expert_projection(rows, kernel, sizes, jnp.bfloat16, "auto", None), ()

    def dispatched(x):
        out, _ = moe.expert_dispatch(project, x, ids, bank, [EXPERT_AXES["gate_proj"]], num_experts=4,
                                     dispatch="global", output_dtype=jnp.bfloat16)
        return out

    with jax.set_mesh(MeshSpec(expert=2).build(jax.devices()[:2])), nn.logical_axis_rules(DEFAULT_RULES):
        back = jax.jit(lambda x: jax.vjp(dispatched, x)[1](moved)[0])(jnp.ones((1, 128), jnp.bfloat16))
    np.testing.assert_array_equal(np.asarray(back, np.float32)[0],
                                  np.eye(128, dtype=np.float32)[0] * 2.0**-12)


def test_router_pass_change_sm103_hlo_eliminates_knot_buffers_and_extra_gemms() -> None:
    """Verify production `sm103` HLO: batch-row `[B, 1, r]` `Router.logits` keeps 1x router GEMM FLOPs and
    zero `[B, S, r, E]` FP32 live buffers, and per-token `[B, S, r]` `pass_change` emits zero batched `k=r`
    `dot_general`."""
    import math

    from cold_compiles import uncached
    from kernel_compile import lowered_for

    from dew.nn import moe
    from dew.nn.precision import exact_float32
    from dew.telemetry.instrumentation import hlo_flops, hlo_instructions
    from dew.training.live_buffers import assignment_of

    batch_p, seq_p, width_p, experts_p, rows_p = 4, 2048, 2048, 256, 5
    big_router = moe.Router(num_experts=experts_p, in_features=width_p, top_k=8, pass_rows=rows_p)
    x_spec = jax.ShapeDtypeStruct((batch_p, seq_p, width_p), jnp.bfloat16)
    kernel_spec = jax.ShapeDtypeStruct((width_p, experts_p), jnp.float32)
    delta_spec = jax.ShapeDtypeStruct((rows_p, width_p, experts_p), jnp.float32)
    batch_w_spec = jax.ShapeDtypeStruct((batch_p, 1, rows_p), jnp.float32)
    token_w_spec = jax.ShapeDtypeStruct((batch_p, seq_p, rows_p), jnp.float32)

    def big_loss(x_in, kernel_in, delta_in, weight_in):
        with moe.passed_with(weight_in):
            out = big_router.apply({"params": {"kernel": kernel_in, "pass_delta": delta_in}}, x_in,
                                   method=moe.Router.logits)
        assert isinstance(out, jax.Array)
        return jnp.sum(jnp.sin(out))

    with uncached():
        comp_batch = lowered_for(jax.value_and_grad(big_loss, argnums=(0, 1, 2, 3)),
                                 (x_spec, kernel_spec, delta_spec, batch_w_spec), "sm103").compile()
        comp_tok = lowered_for(
            lambda x_in, delta_in, weight_in: moe.pass_change(
                x_in.astype(jnp.float32), delta_in, weight_in, precision=exact_float32(None)),
            (x_spec, delta_spec, token_w_spec), "sm103").compile()
    intervals = assignment_of(comp_batch).intervals()
    assert intervals is not None
    expanded_elems = batch_p * seq_p * rows_p * experts_p
    huge_knot_bufs = [iv for iv in intervals if iv.dtype == "f32" and math.prod(iv.shape) == expanded_elems]
    assert not huge_knot_bufs, huge_knot_bufs
    batch_flops = hlo_flops(comp_batch)
    assert batch_flops is not None and not batch_flops.unsized
    single_vg_flops = 3 * 2 * batch_p * seq_p * width_p * experts_p
    assert batch_flops.hardware < 1.5 * single_vg_flops, (batch_flops.hardware, single_vg_flops)
    tok_dots = [(name, inst.target or inst.op) for name, inst in hlo_instructions(comp_tok).items()
                if inst.op == "dot" or "cublas" in inst.target]
    assert len(tok_dots) == 1, tok_dots


def _check_router_pass_change_precision_and_promotion(
    router, x_np, kernel_np, delta_np, cot_np, rng, ref_logits, router_loss, f64,
) -> None:
    """Verify narrowing `DotAlgorithmPreset.BF16_BF16_F32` preserves the separate-product rounding boundary
    (against canonical `float32_einsum`), fast `Precision.HIGH` batch-row matches 1D per-row folding, and
    mixed `float64` weights with `float32` activations/parameters promote to `float64`."""
    from reference_error import assert_rows_near

    from dew.nn import moe
    from dew.nn.precision import exact_float32, float32_einsum

    batch, seq, width = x_np.shape
    experts, rows = kernel_np.shape[1], delta_np.shape[0]
    bf16_preset = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
    bf16_router = moe.Router(num_experts=experts, in_features=width, top_k=2, pass_rows=rows,
                             precision=bf16_preset)
    unit_x = jnp.ones((batch, seq, width), jnp.float32)
    unit_k = jnp.ones((width, experts), jnp.float32)
    tiny_d = jnp.full((rows, width, experts), 1.0 / 256.0, jnp.float32)

    def _bf16_got(x_in, k_in, d_in, w_in):
        with moe.passed_with(w_in):
            out = bf16_router.apply({"params": {"kernel": k_in, "pass_delta": d_in}}, x_in,
                                    method=moe.Router.logits)
        assert isinstance(out, jax.Array)
        return jnp.sum(out * jnp.asarray(cot_np, jnp.float32)), out

    def _bf16_ref(x_in, k_in, d_in, w_in):
        base_o = float32_einsum('...d,de->...e', x_in, k_in, precision=bf16_preset)
        ch_o = float32_einsum('...d,rde->...re', x_in, d_in, precision=bf16_preset)
        out = base_o + jnp.sum(ch_o * w_in[..., None], axis=-2)
        return jnp.sum(out * jnp.asarray(cot_np, jnp.float32)), out

    for w_shape in ((1, 1, rows), (batch, 1, rows)):
        sel_w = jnp.zeros(w_shape, jnp.float32).at[..., 0].set(1.0)
        (got_v, got_o), got_g = jax.value_and_grad(_bf16_got, argnums=(0, 1, 2, 3), has_aux=True)(
            unit_x, unit_k, tiny_d, sel_w)
        (ref_v, ref_o), ref_g = jax.value_and_grad(_bf16_ref, argnums=(0, 1, 2, 3), has_aux=True)(
            unit_x, unit_k, tiny_d, sel_w)
        assert_rows_near(np.asarray(got_o, np.float64).reshape(-1, experts),
                         np.asarray(ref_o, np.float64).reshape(-1, experts),
                         f"bf16_preset out {w_shape}", scaled=1e-6)
        assert np.all(np.asarray(got_o) > width), (w_shape, np.asarray(got_o).min())
        for g_leaf, r_leaf in zip((got_v, *got_g), (ref_v, *ref_g), strict=True):
            assert_rows_near(np.asarray(g_leaf, np.float64).reshape(-1, 1),
                             np.asarray(r_leaf, np.float64).reshape(-1, 1),
                             f"bf16_preset {w_shape}", scaled=1e-5)

    # Fast GPU default precision (`Precision.HIGH`): batch-row `[B, 1, r]` matches per-row 1D `[r]` folding.
    fast_router = moe.Router(num_experts=experts, in_features=width, top_k=2, pass_rows=rows,
                             precision=jax.lax.Precision.HIGH)
    w_batch = jnp.asarray(rng.uniform(size=(batch, 1, rows)).astype(np.float32))
    params = {"params": {"kernel": jnp.asarray(kernel_np), "pass_delta": jnp.asarray(delta_np)}}
    with moe.passed_with(w_batch):
        fast_batch = fast_router.apply(params, jnp.asarray(x_np), method=moe.Router.logits)
    assert isinstance(fast_batch, jax.Array)
    for row_idx in range(batch):
        with moe.passed_with(w_batch[row_idx, 0]):
            fast_one = fast_router.apply(params, jnp.asarray(x_np[row_idx:row_idx + 1]),
                                         method=moe.Router.logits)
        assert isinstance(fast_one, jax.Array)
        assert_rows_near(np.asarray(fast_batch[row_idx], np.float64),
                         np.asarray(fast_one[0], np.float64),
                         f"fast Precision.HIGH row={row_idx}", scaled=1e-6)

    with jax.enable_x64(new_val=True):
        x32, k32, d32 = jnp.asarray(x_np), jnp.asarray(kernel_np), jnp.asarray(delta_np)
        for w_shape in ((1, 1, rows), (batch, 1, rows), (batch, seq, rows)):
            w64 = jnp.asarray(rng.uniform(size=w_shape), jnp.float64)
            with moe.passed_with(w64):
                out_r = router.apply({"params": {"kernel": k32, "pass_delta": d32}}, x32,
                                     method=moe.Router.logits)
            assert isinstance(out_r, jax.Array) and out_r.dtype == jnp.float64
            out_c = moe.pass_change(x32, d32, w64, precision=exact_float32(None))
            assert out_c.dtype == jnp.float64
            got_m = jax.value_and_grad(router_loss, argnums=(0, 1, 2, 3))(x32, k32, d32, w64)
            ref_m = jax.value_and_grad(
                lambda x_in, k_in, d_in, w_in: jnp.sum(ref_logits(x_in, k_in, d_in, w_in) * f64(cot_np)),
                argnums=(0, 1, 2, 3),
            )(x32, k32, d32, w64)
            for g_leaf, r_leaf in zip(jax.tree.leaves(got_m), jax.tree.leaves(ref_m), strict=True):
                assert_rows_near(np.asarray(g_leaf, np.float64).reshape(-1, 1),
                                 np.asarray(r_leaf, np.float64).reshape(-1, 1),
                                 f"mixed f64 weights {w_shape}", scaled=1e-5)


def _check_router_pass_change_explicit_ep_sm80(rows: int) -> None:
    """Compile-only 2x2 sm80 verification of routed `Router(..., precision=HIGH)` on Explicit
    `('data', 'expert')` at model widths (row 21295): `<16` local rows fuses `fp32_sum` with zero cuBLAS
    dots or materialized `[B_local, S, D, E_local]` buffer; `>=16` local rows lowers a batched TF32 dot."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from kernel_compile import compiling_for

    from dew.nn import moe
    from dew.nn.kernels import generation
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import compiled_memory
    from dew.telemetry.trace import collective
    from dew.training.live_buffers import assignment_of

    width_g, experts_g = 2048, 128
    gpu_mesh = Mesh(np.array(generation.compile_only_gpus("sm80", 4)).reshape(2, 2), ("data", "expert"),
                    axis_types=(AxisType.Explicit, AxisType.Explicit))
    gpu_router = moe.Router(num_experts=experts_g, in_features=width_g, top_k=4, pass_rows=rows,
                            precision=jax.lax.Precision.HIGH)

    def gpu_routed(x_in, k_in, d_in, w_in):
        with moe.passed_with(w_in):
            return gpu_router.apply({"params": {"kernel": k_in, "pass_delta": d_in}}, x_in,
                                    method=moe.Router.logits)

    k_s = jax.ShapeDtypeStruct((width_g, experts_g), jnp.float32,
                               sharding=NamedSharding(gpu_mesh, P(None, "expert")))
    d_s = jax.ShapeDtypeStruct((rows, width_g, experts_g), jnp.float32,
                               sharding=NamedSharding(gpu_mesh, P(None, None, "expert")))
    w_s = jax.ShapeDtypeStruct((4, 1, rows), jnp.float32,
                               sharding=NamedSharding(gpu_mesh, P("data", None, None)))
    with compiling_for("sm80", gpu_mesh), jax.set_mesh(gpu_mesh):
        dec_x_s = jax.ShapeDtypeStruct((4, 2, width_g), jnp.float32,
                                       sharding=NamedSharding(gpu_mesh, P("data", None, None)))
        tile_x_s = jax.ShapeDtypeStruct((4, 32, width_g), jnp.float32,
                                        sharding=NamedSharding(gpu_mesh, P("data", None, None)))
        dec_comp = jax.jit(gpu_routed).lower(dec_x_s, k_s, d_s, w_s).compile()
        tile_comp = jax.jit(gpu_routed).lower(tile_x_s, k_s, d_s, w_s).compile()

    (dec_mod,) = hlo.compiled_modules(dec_comp)
    dec_ops = list(hlo.instructions(dec_mod))
    assert not [op.opcode for op in dec_ops if collective(op.opcode)]
    assert not [op.custom_call_target for op in dec_ops
                if op.opcode == "dot" or (op.custom_call_target or "").startswith("__cublas")]
    dec_mem = compiled_memory(dec_comp)
    dec_bcast_shape = sorted((2, 2, width_g, experts_g // 2))
    assert dec_mem is not None and dec_mem.temp < 2 * 2 * width_g * (experts_g // 2) * 4, dec_mem
    dec_ivs = assignment_of(dec_comp).intervals()
    assert dec_ivs is not None
    assert not [iv for iv in dec_ivs if iv.dtype == "f32" and sorted(iv.shape) == dec_bcast_shape]

    (tile_mod,) = hlo.compiled_modules(tile_comp)
    tile_ops = list(hlo.instructions(tile_mod))
    assert not [op.opcode for op in tile_ops if collective(op.opcode)]
    tile_hlo_dots = [op.custom_call_target or op.opcode for op in tile_ops
                     if op.opcode == "dot" or (op.custom_call_target or "").startswith("__cublas")]
    assert tile_hlo_dots, "expected batched TF32 dot on local_rows >= 16"


def _check_router_pass_change_explicit_ep_decode(
    kernel_np, delta_np, cot_np, rng, ref_logits, f64,
) -> None:
    """Verify routed `Router(..., precision=HIGH)` on Explicit `('data', 'expert')` 2x2 `sm80`: under-a-tile
    decode (`local_rows < 16`) keeps both reductions shard-local matching `small_product`, while at/above a
    tile (`local_rows >= 16`) emits a batched TF32 `Precision.HIGH` `dot_general` (row 21295), with exact
    float64 value-and-gradient parity on both regimes."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.nn import moe, programs
    from dew.nn.kernels import generation
    from dew.nn.precision import FP32_SUMS

    width, experts, rows = kernel_np.shape[0], kernel_np.shape[1], delta_np.shape[0]
    fast_router = moe.Router(num_experts=experts, in_features=width, top_k=2, pass_rows=rows,
                             precision=jax.lax.Precision.HIGH)
    explicit_ep = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("data", "expert"),
                       axis_types=(AxisType.Explicit, AxisType.Explicit))
    x_ep_np = rng.normal(size=(4, 2, width)).astype(np.float32)
    w_ep_np = rng.uniform(size=(4, 1, rows)).astype(np.float32)
    x_tile_np = rng.normal(size=(4, 20, width)).astype(np.float32)
    cot_tile_np = rng.normal(size=(4, 20, experts)).astype(np.float32)
    with jax.set_mesh(explicit_ep), generation.assumed("sm80"):
        x_dec = jax.device_put(jnp.asarray(x_ep_np), NamedSharding(explicit_ep, P("data", None, None)))
        x_tile = jax.device_put(jnp.asarray(x_tile_np), NamedSharding(explicit_ep, P("data", None, None)))
        w_dec = jax.device_put(jnp.asarray(w_ep_np), NamedSharding(explicit_ep, P("data", None, None)))
        k_dec = jax.device_put(jnp.asarray(kernel_np), NamedSharding(explicit_ep, P(None, "expert")))
        d_dec = jax.device_put(jnp.asarray(delta_np), NamedSharding(explicit_ep, P(None, None, "expert")))

        def dec_fn(x_in, k_in, d_in, w_in):
            with moe.passed_with(w_in):
                out = fast_router.apply({"params": {"kernel": k_in, "pass_delta": d_in}}, x_in,
                                        method=moe.Router.logits)
            assert isinstance(out, jax.Array)
            return out

        with jax.default_matmul_precision(FP32_SUMS):
            traced_dec = jax.make_jaxpr(dec_fn)(x_dec, k_dec, d_dec, w_dec)
            traced_tile = jax.make_jaxpr(dec_fn)(x_tile, k_dec, d_dec, w_dec)
        got_ep = jax.jit(jax.value_and_grad(
            lambda x_in, k_in, d_in, w_in: jnp.sum(dec_fn(x_in, k_in, d_in, w_in) * jnp.asarray(
                cot_np[:, :2, :])),
            argnums=(0, 1, 2, 3),
        ))(x_dec, k_dec, d_dec, w_dec)
        got_tile = jax.jit(jax.value_and_grad(
            lambda x_in, k_in, d_in, w_in: jnp.sum(dec_fn(x_in, k_in, d_in, w_in) * jnp.asarray(
                cot_tile_np)),
            argnums=(0, 1, 2, 3),
        ))(x_tile, k_dec, d_dec, w_dec)
    assert not any(eq.primitive.name == "dot_general" for eq in programs.equations(traced_dec.jaxpr))
    tile_dots = [eq for eq in programs.equations(traced_tile.jaxpr) if eq.primitive.name == "dot_general"]
    router_dots = [eq for eq in tile_dots if programs.shape_of(eq.outvars[0]) == (4, 20, experts)]
    assert len(router_dots) == 1, tile_dots
    assert router_dots[0].params.get("precision") in (
        jax.lax.Precision.HIGH, (jax.lax.Precision.HIGH, jax.lax.Precision.HIGH)), router_dots[0].params
    with jax.enable_x64(new_val=True):
        ref_ep = jax.value_and_grad(
            lambda x_in, k_in, d_in, w_in: jnp.sum(ref_logits(x_in, k_in, d_in, w_in)
                                                   * f64(cot_np[:, :2, :])),
            argnums=(0, 1, 2, 3),
        )(f64(x_ep_np), f64(kernel_np), f64(delta_np), f64(w_ep_np))
        ref_tile = jax.value_and_grad(
            lambda x_in, k_in, d_in, w_in: jnp.sum(ref_logits(x_in, k_in, d_in, w_in)
                                                   * f64(cot_tile_np)),
            argnums=(0, 1, 2, 3),
        )(f64(x_tile_np), f64(kernel_np), f64(delta_np), f64(w_ep_np))
    for label, got_v, ref_v in (("explicit EP under_a_tile decode", got_ep, ref_ep),
                                ("explicit EP tiled TF32", got_tile, ref_tile)):
        for g_leaf, r_leaf in zip(jax.tree.leaves(got_v), jax.tree.leaves(ref_v), strict=True):
            assert_rows_near(np.asarray(g_leaf, np.float64).reshape(-1, 1),
                             np.asarray(r_leaf, np.float64).reshape(-1, 1), label, scaled=1e-4)
    _check_router_pass_change_explicit_ep_sm80(rows)


@pytest.mark.mesh(devices=4)
def test_router_pass_change_factors_batch_kernels_and_avoids_batched_knot_dots():
    """MFU03: `Router.logits` and `moe.pass_change` fold per-batch `[B, 1, r]` and singleton `[1, 1, r]`
    weights into the router kernel before the token GEMM (1 batched GEMM instead of `1 + r` and zero
    `[B, S, r, E]` FP32 buffer on `sm103`), reduce per-token `[B, S, r]` weights elementwise without a
    batched `k=r` `dot_general`, keep decode `under_a_tile` reductions, and preserve float64/Explicit/Auto/
    mixed-mesh value-and-gradient parity."""
    import functools

    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.precision import exact_float32
    from dew.training import MeshSpec

    rng = np.random.default_rng(20922)
    batch, seq, width, experts, rows = 4, 6, 16, 8, 5
    router = moe.Router(num_experts=experts, in_features=width, top_k=2, pass_rows=rows)
    x_np = rng.normal(size=(batch, seq, width)).astype(np.float32)
    kernel_np = rng.normal(size=(width, experts)).astype(np.float32) * 0.2
    delta_np = rng.normal(size=(rows, width, experts)).astype(np.float32) * 0.1
    cot_np = rng.normal(size=(batch, seq, experts)).astype(np.float32)

    def ref_logits(x, kernel, delta, weights):
        base = jnp.einsum('...d,de->...e', x, kernel)
        if weights.ndim == 1:
            return base + jnp.einsum('...d,de->...e', x, jnp.einsum('r,rde->de', weights, delta))
        changes = jnp.einsum('...d,rde->...re', x, delta)
        w_full = jnp.broadcast_to(weights, (*changes.shape[:-2], weights.shape[-1]))
        return base + jnp.einsum('...r,...re->...e', w_full, changes)

    def router_loss(x, kernel, delta, weights):
        with moe.passed_with(weights):
            out = router.apply({"params": {"kernel": kernel, "pass_delta": delta}}, x,
                               method=moe.Router.logits)
        assert isinstance(out, jax.Array)
        return jnp.sum(out * jnp.asarray(cot_np, out.dtype))

    def change_loss(x, delta, weights):
        out = moe.pass_change(x, delta, weights, precision=exact_float32(None))
        return jnp.sum(out * jnp.asarray(cot_np, out.dtype))

    explicit_data = Mesh(np.array(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    auto_fsdp = MeshSpec(fsdp=2).build(jax.devices()[:2])
    mixed_mesh = MeshSpec(fsdp=2, explicit=("data",)).build(jax.devices()[:4])
    f64 = functools.partial(jnp.asarray, dtype=jnp.float64)

    for mode, w_shape in (("1d", (rows,)), ("singleton", (1, 1, rows)),
                          ("batch", (batch, 1, rows)), ("token", (batch, seq, rows))):
        w_np = rng.uniform(size=w_shape).astype(np.float32)
        with jax.enable_x64(new_val=True):
            ref_vg = jax.value_and_grad(
                lambda x, k, d, w: jnp.sum(ref_logits(x, k, d, w) * f64(cot_np)), argnums=(0, 1, 2, 3)
            )(f64(x_np), f64(kernel_np), f64(delta_np), f64(w_np))
            got_f64 = jax.value_and_grad(router_loss, argnums=(0, 1, 2, 3))(
                f64(x_np), f64(kernel_np), f64(delta_np), f64(w_np))
            ref_ch = jax.value_and_grad(
                lambda x, d, w: jnp.sum((ref_logits(x, jnp.zeros((width, experts), jnp.float64), d, w))
                                        * f64(cot_np)),
                argnums=(0, 1, 2),
            )(f64(x_np), f64(delta_np), f64(w_np))
            got_ch = jax.value_and_grad(change_loss, argnums=(0, 1, 2))(f64(x_np), f64(delta_np), f64(w_np))
        for got_leaf, ref_leaf in zip(jax.tree.leaves(got_f64), jax.tree.leaves(ref_vg), strict=True):
            assert_rows_near(np.asarray(got_leaf, np.float64).reshape(-1, 1),
                             np.asarray(ref_leaf, np.float64).reshape(-1, 1),
                             f"router logits f64 {mode}", scaled=1e-11)
        for got_leaf, ref_leaf in zip(jax.tree.leaves(got_ch), jax.tree.leaves(ref_ch), strict=True):
            assert_rows_near(np.asarray(got_leaf, np.float64).reshape(-1, 1),
                             np.asarray(ref_leaf, np.float64).reshape(-1, 1),
                             f"pass_change f64 {mode}", scaled=1e-11)

        mesh_cases = [
            ("explicit_sharded", explicit_data, P("data"), P() if mode in ("1d", "singleton") else P("data")),
            ("explicit_rep_w", explicit_data, P("data"), P()),
            ("auto_fsdp", auto_fsdp, P("fsdp"), P() if mode in ("1d", "singleton") else P("fsdp")),
            ("mixed", mixed_mesh, P("data"), P() if mode in ("1d", "singleton") else P("data")),
        ]
        for label, mesh, x_spec, w_spec in mesh_cases:
            with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
                got_sh = jax.jit(jax.value_and_grad(router_loss, argnums=(0, 1, 2, 3)))(
                    jax.device_put(jnp.asarray(x_np), NamedSharding(mesh, x_spec)),
                    jax.device_put(jnp.asarray(kernel_np), NamedSharding(mesh, P())),
                    jax.device_put(jnp.asarray(delta_np), NamedSharding(mesh, P())),
                    jax.device_put(jnp.asarray(w_np), NamedSharding(mesh, w_spec)),
                )
            for got_leaf, ref_leaf in zip(jax.tree.leaves(got_sh), jax.tree.leaves(ref_vg), strict=True):
                assert_rows_near(np.asarray(got_leaf, np.float64).reshape(-1, 1),
                                 np.asarray(ref_leaf, np.float64).reshape(-1, 1),
                                 f"router {label} {mode}", scaled=1e-4)

    _check_router_pass_change_explicit_ep_decode(kernel_np, delta_np, cot_np, rng, ref_logits, f64)
    _check_router_pass_change_precision_and_promotion(
        router, x_np, kernel_np, delta_np, cot_np, rng, ref_logits, router_loss, f64)


def _tf32_rna(x: jax.Array) -> jax.Array:
    """Round fp32 values to hardware TF32 (`cvt.rna.tf32.f32`: 10-bit mantissa, ties away from zero)."""
    bits = jax.lax.bitcast_convert_type(x.astype(jnp.float32), jnp.uint32)
    rounded = (bits + jnp.uint32(0x1000)) & jnp.uint32(0xFFFFE000)
    return jnp.where(jnp.isfinite(x), jax.lax.bitcast_convert_type(rounded, jnp.float32), x)


@jax.custom_vjp
def _tf32_matmul(lhs: jax.Array, rhs: jax.Array) -> jax.Array:
    """FP32 matmul whose forward and backward operands round to TF32 (`_tf32_rna`) as Tensor Cores do."""
    return jnp.matmul(_tf32_rna(lhs), _tf32_rna(rhs))


def _tf32_matmul_fwd(lhs: jax.Array, rhs: jax.Array):
    return _tf32_matmul(lhs, rhs), (lhs, rhs)


def _tf32_matmul_bwd(saved, d_out: jax.Array):
    lhs, rhs = saved
    dl = jnp.matmul(_tf32_rna(d_out), _tf32_rna(jnp.swapaxes(rhs, -1, -2)))
    dr = jnp.matmul(_tf32_rna(jnp.swapaxes(lhs, -1, -2)), _tf32_rna(d_out))
    return dl, dr


_tf32_matmul.defvjp(_tf32_matmul_fwd, _tf32_matmul_bwd)


def test_router_pass_change_holds_check_1_under_fast_precision():
    """Check 1 (`assert_as_exact`) for batch-row `[B, 1, r]` `Router.logits` under fast `Precision.HIGH`
    and hardware-exact TF32 operand rounding (`op_certificates.tf32_operand` / `cvt.rna.tf32.f32`) against
    the independent separate-product reference and float64 truth across forward logits, all four gradients,
    and top-k routing selection at `selection_margins.NARROW_MARGIN`."""
    import op_certificates
    import selection_margins
    from reference_error import assert_as_exact

    from dew.nn import moe

    batch, seq, width, experts, rows, top_k = 4, 32, 256, 32, 5, 4
    fast_router = moe.Router(num_experts=experts, in_features=width, top_k=top_k, pass_rows=rows,
                             precision=jax.lax.Precision.HIGH)

    def draw(seed: int):
        rng = np.random.default_rng(20922 + seed)
        scale = width ** -0.5
        return (
            jnp.asarray(rng.normal(size=(batch, seq, width)).astype(np.float32)),
            jnp.asarray((rng.normal(size=(width, experts)) * scale).astype(np.float32)),
            jnp.asarray((rng.normal(size=(rows, width, experts)) * (0.5 * scale)).astype(np.float32)),
            jnp.asarray(rng.uniform(0.1, 1.0, size=(batch, 1, rows)).astype(np.float32)),
            jnp.asarray(rng.normal(size=(batch, seq, experts)).astype(np.float32)),
        )

    def _dew_high(x_in, k_in, d_in, w_in, cot_in):
        def loss(x_a, k_a, d_a, w_a):
            with moe.passed_with(w_a):
                out = fast_router.apply({"params": {"kernel": k_a, "pass_delta": d_a}}, x_a,
                                        method=moe.Router.logits)
            assert isinstance(out, jax.Array)
            return jnp.sum(out * cot_in), out

        (_, out), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(x_in, k_in, d_in, w_in)
        return (out, *grads)

    def _sep_high(x_in, k_in, d_in, w_in, cot_in):
        def loss(x_a, k_a, d_a, w_a):
            base = jnp.einsum('...d,de->...e', x_a, k_a, precision=jax.lax.Precision.HIGH)
            changes = jnp.einsum('...d,rde->...re', x_a, d_a, precision=jax.lax.Precision.HIGH)
            out = base + jnp.sum(changes * w_a[..., None], axis=-2)
            return jnp.sum(out * cot_in), out

        (_, out), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(x_in, k_in, d_in, w_in)
        return (out, *grads)

    def _truth_f64(x_in, k_in, d_in, w_in, cot_in):
        def loss(x_a, k_a, d_a, w_a):
            base = jnp.einsum('...d,de->...e', x_a, k_a)
            changes = jnp.einsum('...d,rde->...re', x_a, d_a)
            out = base + jnp.sum(changes * w_a[..., None], axis=-2)
            return jnp.sum(out * cot_in.astype(jnp.float64)), out

        (_, out), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(
            x_in.astype(jnp.float64), k_in.astype(jnp.float64), d_in.astype(jnp.float64),
            w_in.astype(jnp.float64))
        return (out, *grads)

    assert_as_exact(jax.jit(_dew_high), jax.jit(_sep_high), draw,
                    "router batch-row Precision.HIGH vs separate products", seeds=8,
                    truth_fn=jax.jit(_truth_f64))

    probe = draw(0)[0][:1, :4, :]
    np.testing.assert_array_equal(np.asarray(_tf32_rna(probe)),
                                  op_certificates.tf32_operand(np.asarray(probe)).astype(np.float32))
    assert float(_tf32_rna(jnp.asarray(1.0 + 1.0 / 4096.0, jnp.float32))) == 1.0

    def _folded_tf32(x_in, k_in, d_in, w_in, cot_in):
        def loss(x_a, k_a, d_a, w_a):
            kernel_b = k_a[None, ...] + jnp.einsum('br,rde->bde', w_a[:, 0, :], d_a)
            out = _tf32_matmul(x_a, kernel_b)
            return jnp.sum(out * cot_in), out

        (_, out), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(x_in, k_in, d_in, w_in)
        return (out, *grads)

    def _sep_tf32(x_in, k_in, d_in, w_in, cot_in):
        def loss(x_a, k_a, d_a, w_a):
            base = _tf32_matmul(x_a.reshape(-1, width), k_a).reshape(batch, seq, experts)
            changes = _tf32_matmul(
                x_a.reshape(-1, width), jnp.swapaxes(d_a, 0, 1).reshape(width, rows * experts),
            ).reshape(batch, seq, rows, experts)
            out = base + jnp.sum(changes * w_a[..., None], axis=-2)
            return jnp.sum(out * cot_in), out

        (_, out), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(x_in, k_in, d_in, w_in)
        return (out, *grads)

    assert_as_exact(jax.jit(_folded_tf32), jax.jit(_sep_tf32), draw,
                    "router batch-row TF32 folded vs separate products", seeds=8,
                    truth_fn=jax.jit(_truth_f64))

    with jax.enable_x64(new_val=True):
        truth_jitted = jax.jit(_truth_f64)
        folded_jitted = jax.jit(_folded_tf32)
        for seed in range(4):
            sample = draw(seed)
            truth_out = np.asarray(truth_jitted(*sample)[0])
            got_out = np.asarray(folded_jitted(*sample)[0])
            clear = selection_margins.top_margin(truth_out, top_k) > selection_margins.NARROW_MARGIN
            assert np.any(clear)
            top_t = np.sort(np.argsort(-truth_out, axis=-1)[..., :top_k], axis=-1)
            top_g = np.sort(np.argsort(-got_out, axis=-1)[..., :top_k], axis=-1)
            np.testing.assert_array_equal(top_g[clear], top_t[clear])
