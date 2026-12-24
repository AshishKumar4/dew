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

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.kernel


# --------------------------------------------------------------------------
# The grouped matmul
# --------------------------------------------------------------------------


@pytest.mark.parametrize("part", [
    pytest.param("values", id="values"),
    pytest.param("gradients", id="gradients", marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
])
def test_a_layers_paired_and_scaled_expert_products_are_one_launch_as_exact_as_apart(part, request):
    """A stack's layer's gate and up projections over a scaled stream (`Gathered.scales`, Llama 4's scaled
    input) are, on an H100's routes, one paired launch (`paired_projections`) taking both whole stacks, the
    layer's offset into them, the rows' table and the scale in its prologue: no copy of the rows gathered or
    scaled, nor of the layer's matrices sliced (`grouped_matmul.weighed`, its route the template's). Its
    outputs and its gradients of the tokens, both stacks and the scales are as exact as the products of the
    rows gathered and scaled and the layer's matrices sliced, each multiplied apart, both from float64
    truth (check 1; row 12306). The kernels run interpreted on this CPU, as the H100's: the binding and the
    values one case (16 s), the gradients another, their draws in map tasks of two (128 s a task of four).
    """
    from generation_support import here
    from map_judge import marked_seeds
    from reference_error import as_given, assert_as_exact, dew_path, with_gradients

    from dew.nn import moe
    from dew.nn.kernels import gemm, generation, grouped_matmul

    layers, experts, depth, width, tokens, top_k = 2, 2, 128, 256, 68, 2
    slots = tokens * top_k
    sizes = jnp.asarray([70, 66], jnp.int32)
    order = np.random.default_rng(12306).permutation(slots).astype(np.int32)
    rows, where = jnp.asarray(order // top_k), jnp.arange(slots, dtype=jnp.int32)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(tokens, depth)), jnp.bfloat16),
                *(jnp.asarray(rng.normal(size=(layers, experts, depth, width)) / 8, jnp.bfloat16)
                  for _ in range(2)),
                jnp.asarray(rng.uniform(0.25, 1.0, size=slots), jnp.float32),
                tuple(jnp.asarray(rng.normal(size=(slots, width)), jnp.bfloat16) for _ in range(2)))

    def dew(x, gate, up, scales):
        layer = jnp.asarray(1, jnp.int32)
        return moe.paired_projections(moe.Gathered(x, rows, where, scales), moe.Layered(gate, layer),
                                      moe.Layered(up, layer), sizes, jnp.bfloat16, "auto", None)

    # This process's own platform, read before `generation.assumed` states another.
    on_a_cpu = here() == "cpu"

    def launched(x, gate, up, scales):
        # The paired call `dew` makes (its binding asserted below) run as the H100's launch: on a GPU the
        # projections themselves; on this CPU the template's interpreter over the same hand-off
        # (`moe._streamed`), which product code never asks for (`interpret_on_cpu`).
        if not on_a_cpu:
            return dew(x, gate, up, scales)
        tokens, gather, prologue = moe._streamed(moe.Gathered(x, rows, where, scales), jnp.bfloat16)
        return gemm.gemm(tokens, gate, sizes, compute=jnp.bfloat16, out_dtype=jnp.bfloat16,
                         out_dtypes=(jnp.bfloat16, jnp.bfloat16), paired=up, layer=jnp.asarray(1, jnp.int32),
                         gather=gather, **prologue, interpret_on_cpu=True)

    def plain(x, gate, up, scales, wide=jnp.float32, out=jnp.bfloat16):
        # The rows scaled as the prologue scales them, in the products' dtype; float64 truth rounds nothing.
        scaled = (x[rows] * scales.astype(x.dtype)[:, None] if wide == jnp.float32
                  else x[rows].astype(wide) * scales.astype(wide)[:, None]).astype(wide)

        def projected(stack):
            return jnp.concatenate([scaled[:70] @ stack[1, 0].astype(wide),
                                    scaled[70:] @ stack[1, 1].astype(wide)]).astype(out)
        return projected(gate), projected(up)

    def valued(f):
        """`f` of the drawn inputs but the cotangent."""
        return lambda x, gate, up, scales, cotangent: f(x, gate, up, scales)

    truth = functools.partial(plain, wide=jnp.float64, out=jnp.float64)
    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        with grouped_matmul.weighed() as calls:
            jax.eval_shape(dew, *draw(0)[:4])
        paired = [(next(iter(call.bound.values()))[1].arguments, kernel) for call, kernel in calls
                  if next(iter(call.bound.values()))[1].arguments["paired"] is not None]
        assert paired, [kernel for _, kernel in calls]
        for arguments, kernel in paired:
            assert kernel == "mosaic", kernel
            assert arguments["kernel"].shape == arguments["paired"].shape == (layers * experts, depth, width)
            assert arguments["first"] is not None and arguments["gather"].shape == (slots,)
            assert arguments["tokens"].shape == (tokens, depth) and arguments["hooks"].prologue is not None
        label = "a layer's paired experts over scaled rows"
        if part == "gradients":
            # The gradients eagerly, as the Mosaic interpreters' ordered callbacks need (`as_given`).
            assert_as_exact(as_given(with_gradients(launched)), dew_path(jax.jit(with_gradients(plain))),
                            draw,
                            f"{label}, gradients", seeds=marked_seeds(request),
                            truth_fn=with_gradients(truth))
            return
        with generation.routes() as routes:
            assert_as_exact(jax.jit(valued(launched)), dew_path(jax.jit(valued(plain))), draw, label, seeds=8,
                            truth_fn=valued(truth))
        assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}

    # Stacks read at two indices are each read at its own: no pair, the second stack at its layer.
    with grouped_matmul.weighed() as calls:
        jax.eval_shape(lambda x, gate, up, scales: moe.paired_projections(
            moe.Gathered(x, rows, where, scales), moe.Layered(gate, jnp.asarray(0, jnp.int32)),
            moe.Layered(up, jnp.asarray(1, jnp.int32)), sizes, jnp.bfloat16, "auto", None), *draw(0)[:4])
    assert all(next(iter(call.bound.values()))[1].arguments["paired"] is None for call, _ in calls)
    x, gate, up, scales, _ = draw(0)
    _, apart = moe.paired_projections(moe.Gathered(x, rows, where, scales), moe.Layered(gate, jnp.asarray(0)),
                                      moe.Layered(up, jnp.asarray(1)), sizes, jnp.bfloat16, "xla", None)
    # The second stack read at its own layer is that layer's projection through the same route: an fp32 dot
    # of the widened operands sums in another order (one element of 34,816 a bf16 ulp apart under JAX
    # 0.12.1's CPU, train 1533).
    layer = moe.expert_projection(moe.Gathered(x, rows, where, scales), up[1], sizes, jnp.bfloat16, "xla",
                                  None)
    np.testing.assert_array_equal(np.asarray(apart), np.asarray(layer))


def _gated_case():
    """A gated expert layer's rows, routing and three kernel stacks (two layers of two experts each) for
    `moe.gated_experts`, the layer index each projection reads: [slots, depth] rows of 68 tokens at top 2,
    sorted by expert, [layers, experts, depth, width] gate and up stacks and a [layers, experts, width,
    depth] down stack."""
    from dew.nn import moe

    layers, experts, depth, width, tokens, top_k = 2, 2, 128, 256, 68, 2
    slots = tokens * top_k
    order = np.random.default_rng(1376).permutation(slots).astype(np.int32)
    rows, where = jnp.asarray(order // top_k), jnp.arange(slots, dtype=jnp.int32)
    sizes = jnp.asarray([70, 66], jnp.int32)
    layer = jnp.asarray(1, jnp.int32)

    def draw(seed: int, dtype=jnp.bfloat16):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(tokens, depth)), dtype),
                *(jnp.asarray(rng.normal(size=shape) / 8, dtype)
                  for shape in ((layers, experts, depth, width),) * 2 + ((layers, experts, width, depth),)))

    def gated(x, gate, up, down, limit=None, activation="swiglu", *, scatter=None):
        kernels = (moe.Layered(kernel, layer) for kernel in (gate, up, down))
        return moe.gated_experts(moe.Gathered(x, rows, where), *kernels, sizes, x.dtype, "auto", None,
                                 activation, limit, scatter=scatter)

    def apart(x, gate, up, down, limit=None):
        # Each projection on its own, the gated product between them, as before the fused form.
        stream = moe.Gathered(x, rows, where)
        gate_rows, up_rows = (moe.expert_projection(stream, moe.Layered(kernel, layer), sizes, x.dtype,
                                                    "auto", None) for kernel in (gate, up))
        hidden = moe.gated_product("swiglu")(*moe.swiglu_clamped(gate_rows, up_rows, limit))
        return moe.expert_projection(hidden, moe.Layered(down, layer), sizes, x.dtype, "auto", None)

    return draw, gated, apart, (slots, depth, width)


@pytest.mark.mesh(devices=2)
def test_a_routers_own_rows_route_each_token_as_its_rows_held_over_every_token_do():
    """A looped router's change by pass (`Router.pass_delta`, `Loop.router_deltas`): its logits under each
    token's own rows (`[..., rows]` weights, a refined query's times, a product of the changes), or each row's
    over its tokens (`[B, 1, rows]`, a refined query's row times), are, token by token, its logits under that
    token's rows held over every token (a walk's pass, one change of the kernel), exactly on integer
    operands (row 16812), and so are a GPU's of fewer tokens than a launch's tile holds, a decode step's
    (`xla_products.small_product`), which forms no product but for a router stating an algorithm that rounds
    it, or one an Explicit axis splits as it does the rows: on any GPU issuing a warp's product, whatever
    kernel its run names for its grouped products."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn import programs
    from dew.nn.kernels import generation
    from dew.nn.moe import Router, passed_with

    rng = np.random.default_rng(0x16812)
    router = Router(num_experts=4, in_features=8, top_k=2, pass_rows=3)
    x = jnp.asarray(rng.integers(-2, 3, (2, 5, 8)), jnp.float32)
    params = nn.unbox(router.init(jax.random.key(0), x))["params"]
    params = {**params, "kernel": jnp.asarray(rng.integers(-2, 3, (8, 4)), jnp.float32),
              "pass_delta": jnp.asarray(rng.integers(-2, 3, (3, 8, 4)), jnp.float32)}

    def logits(weights, target=None, tokens=5):
        with passed_with(weights), generation.assumed(target):
            return np.asarray(router.apply({"params": params}, x[:, :tokens], method=Router.logits))

    chosen, by_row = rng.integers(0, 3, (2, 5)), rng.integers(0, 3, (2,))
    own, rowed = logits(jax.nn.one_hot(chosen, 3)), logits(jax.nn.one_hot(by_row, 3)[:, None])
    np.testing.assert_array_equal(logits(jax.nn.one_hot(chosen[:, :3], 3), "sm103", 3), own[:, :3])
    for row in range(3):
        held = logits(jax.nn.one_hot(row, 3))
        np.testing.assert_array_equal(logits(jax.nn.one_hot(row, 3), "sm103", 3), held[:, :3])
        np.testing.assert_array_equal(own[chosen == row], held[chosen == row])
        np.testing.assert_array_equal(rowed[by_row == row], held[by_row == row])

    def products(precision, target="sm103", **named) -> int:
        """The dots a decode step's logits take of a router stating `precision` on `target`, its run naming
        the kernels `named` names."""
        with generation.assumed(target), generation.chosen(**named):
            traced = jax.make_jaxpr(lambda x: router.clone(precision=precision).apply(
                {"params": params}, x, method=Router.logits))(x[:, :3])
        return sum(eq.primitive.name == "dot_general" for eq in programs.equations(traced.jaxpr))

    assert not products(None) and products(jax.lax.DotAlgorithmPreset.BF16_BF16_F32)
    # A grouped products' kernel named is theirs alone, and an A100's warp product is a B300's height: the
    # logits stay their reduction (row 19789).
    assert not products(None, grouped_matmul="mosaic") and not products(None, "sm80")

    @jax.jit
    def routed(x, kernel, pass_delta, weights):
        with passed_with(weights):
            return router.clone(in_features=x.shape[-1]).apply(
                {"params": {"kernel": kernel, "pass_delta": pass_delta}}, x, method=Router.logits)

    mesh = Mesh(np.array(jax.devices()[:2]), ("fsdp",), axis_types=(AxisType.Explicit,))
    for width in (8, 24):  # A few terms, and as many as a reduction sums.
        given = [*(jnp.asarray(rng.integers(-2, 3, shape), jnp.float32) for shape in (
            (2, 3, width), (width, 4), (3, width, 4))), jax.nn.one_hot(chosen[:, :3], 3)]
        with jax.set_mesh(mesh), generation.assumed("sm103"):
            parted = routed(*(jax.device_put(each, NamedSharding(mesh, PartitionSpec(*spec))) for each, spec
                              in zip(given, (("fsdp",), ("fsdp",), (None, "fsdp"), ("fsdp",)), strict=True)))
        np.testing.assert_array_equal(parted, routed(*given))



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
    from kernel_compile import compiling_for

    import dew
    from dew.mesh import STAGE_AXIS
    from dew.nn import moe, sharding
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.kernels.templates import assembled
    from dew.telemetry import hlo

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
        with generation.chosen(gated_mlp='apart'):
            apart = dew.jit(step).trace(p, x, w, ids).lower()
        grad = dew.jit(trained).trace(p, x, w, ids).lower()
        compiled = lowered.compile()
    names = ('expert_vectors_in', 'expert_vectors_out')
    calls = [c for c, _ in kernel_launches(lowered)]
    assert {c.name for c in calls} == set(names)
    # Enough independent columns to reduce each route in its producer.
    # Only the activated hidden row and the down projection cross launches.
    stores = sorted(entry for c in calls for entry in c.signature[1])
    assert stores == [((8, 512), "bf16"), ((8, 2048), "bf16")]
    # A single route has too few columns to occupy the same device.
    # Both projections retain FP32 partials until the depth reduction.
    with compiling_for('sm103', mesh):
        single = dew.jit(step).trace(p, x, w.update(shape=(1, 1)), ids.update(shape=(1, 1))).lower()
    banks = [entry for c, _ in kernel_launches(single) if c.name in names for entry in c.signature[1]]
    assert sorted((shape[0], shape[-1]) for shape, _ in banks) == [(1, 512), (1, 512), (1, 2048)]
    assert all(len(shape) == 3 and shape[1] > 1 and dtype == "f32" for shape, dtype in banks)
    assert not any(c.name in names for program in (apart, grad) for c, _ in kernel_launches(program))
    assert any(c.name == 'dew_tgmm' for c, _ in kernel_launches(grad))
    binaries = assembled.binaries(compiled, named=names, spills=True)
    assert {b.kernel for b in binaries} == set(names) and not any(b.spills or b.frame for b in binaries)

    # A token's sum's first term (a mixture's shared experts' output) joins the reduction that sums its
    # routes: no launch of its own, nor the terms written out beside it.
    def started(p, x, w, ids, initial):
        with moe.inference_exchanges():
            return layer.apply({'params': p}, x, w, ids, initial=initial)

    def launched(compiled):
        return sum(each.entry and each.opcode in ("fusion", "custom-call")
                   for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module))

    with compiling_for('sm103', mesh):
        joined = dew.jit(started).trace(p, x, w, ids, x).lower().compile()
    assert launched(joined) == launched(compiled)

    # Serving retains the run's mesh but executes the whole stack.
    stages = jax.sharding.Mesh(generation.compile_only_gpus('sm103', 2), (STAGE_AXIS,))
    replicated = jax.sharding.NamedSharding(stages, jax.sharding.PartitionSpec())
    args = jax.tree.map(lambda a: a.update(sharding=replicated), (p, x, w, ids))
    with compiling_for('sm103', stages), sharding.whole():
        served = dew.jit(step).trace(*args).lower()
    assert {c.name for c, _ in kernel_launches(served)} == set(names)


def test_decode_prices_the_dense_vector_against_the_issued_tile_and_respects_pins():
    """A draw's rows through a dense matrix: a decode row's vector, a prompt's rows the template's tile,
    a pin taken as named. A matrix laid depth-contiguous (`trans_rhs`) is read where it lies: a decode row
    reduced along that depth (XLA), or by Rime's GEMV where a call names Rime and the runtime lowers its
    composites, and a prompt's rows on the template's tile; and a named vector reads such a matrix where it
    lies."""
    from dew._rime import composites
    from dew.nn.kernels import gemm, generation, grouped_matmul, selection, tuning
    from dew.nn.kernels.templates.product import declared
    from dew.nn.moe import inference_exchanges

    shape, dtype = jax.ShapeDtypeStruct, jnp.bfloat16
    cases = ((1, False, 'vector'), (16, False, 'vector'), (64, False, 'mosaic'), (1, True, 'xla'),
             (64, True, 'mosaic'))
    for rows, transposed, route in cases:
        with generation.assumed('sm103'), inference_exchanges():
            weight = shape((1, 256, 2048) if transposed else (1, 2048, 256), dtype)
            binding = grouped_matmul.gmm_call(shape((rows, 2048), dtype), weight, shape((1,), jnp.int32),
                                               out_dtype=dtype, trans_rhs=transposed, interpret=False,
                                               dense=True)
            case = grouped_matmul.grouped_case(*binding, product=declared(dtype, None), whole=True)
            assert selection.decided(grouped_matmul.GROUPED, case).kernel == route, (rows, transposed)
            if composites.rime_composites_supported():
                with generation.chosen(grouped_matmul="rime"):
                    assert selection.decided(grouped_matmul.GROUPED, case).kernel == 'rime', rows
            op, ba = case.call.bound[grouped_matmul.MosaicGmm.name]
            pin = op.derived(ba, case.call.target)
            assert pin is not None
            with tuning.pinned({type(op): pin}):
                assert selection.decided(grouped_matmul.GROUPED, case).kernel == 'mosaic'

    rng = np.random.default_rng(310)
    x, w = (jnp.asarray(rng.integers(-2, 3, dims), dtype) for dims in ((13, 173), (173, 113)))
    with generation.assumed("sm103", interpreted=True), generation.chosen(grouped_matmul="vector"):
        for rows in (x[:1], x):
            found = gemm.gemm(rows, w, None, out_dtype=dtype, interpret_on_cpu=True)
            np.testing.assert_array_equal(found, rows @ w)
        with inference_exchanges(), generation.routes() as routes:
            found = gemm.gemm(x[:1], w.T, None, transpose_rhs=True, out_dtype=dtype, interpret_on_cpu=True)
    grouped = {route.kernel for route in routes if route.choice is generation.Choice.GROUPED_MATMUL}
    assert grouped == {'vector'}
    np.testing.assert_array_equal(found, x[:1] @ w)


@pytest.mark.parametrize("mode", ["shared", "banked", "pullback"])
def test_named_vector_projects_vmapped_banks_and_differentiates_both_operands(mode):
    from dew.nn.kernels import gemm, generation

    rng = np.random.default_rng(48)
    x, w, dy = (jnp.asarray(rng.integers(-2, 3, dims), jnp.bfloat16)
                for dims in ((32, 1, 32), (32, 32, 32), (1, 32)))

    def dot(a, b):
        return gemm.gemm(a, b, None, out_dtype=a.dtype, interpret_on_cpu=True)

    with generation.assumed("sm103", interpreted=True), generation.chosen(grouped_matmul="vector"):
        if mode != "pullback":
            matrix, axis = (w, 0) if mode == "banked" else (w[0], None)
            values = jax.vmap(dot, in_axes=(0, axis))(x, matrix)
            np.testing.assert_array_equal(values, x @ matrix)
            return
        _, pull = jax.vjp(dot, x[0], w[0])
        dx, dw = pull(dy)
        np.testing.assert_array_equal(dx, dy @ w[0].T)
        np.testing.assert_array_equal(dw, x[0].T @ dy)


def test_decode_only_yields_to_the_expert_projections_own_pin():
    from kernel_compile import compiling_for

    from dew.nn import moe
    from dew.nn.kernels import gemm, generation, grouped_matmul, tuning
    from dew.nn.kernels.lowered import kernel_launches

    shape, bf = jax.ShapeDtypeStruct, jnp.bfloat16
    model = moe.ExpertMLP(8, 128, 256, dtype=bf)
    x, w, ids = shape((1, 256), bf), shape((1, 2), jnp.float32), shape((1, 2), jnp.int32)
    variables = jax.eval_shape(model.init, jax.random.key(0), x, w, ids)

    def pin(fn, *args):
        with tuning.seen() as seen:
            jax.eval_shape(fn, *args)
        call = next(c for c in seen if isinstance(c.op, grouped_matmul.MosaicGmm)
                    and c.arguments.arguments.get("paired") is None
                    and c.op.pinnable(c.arguments, c.config))
        return {(call.op, call.keyed.autotuning_cache_key): call.config}

    def launches():
        with moe.inference_exchanges():
            built = jax.jit(model.apply).lower(variables, x, w, ids)
        return {c.name for c, _ in kernel_launches(built)}

    mesh = jax.sharding.Mesh(generation.compile_only_gpus("sm103"), ("data",))
    with compiling_for("sm103", mesh):
        own = pin(model.apply, variables, x, w, ids)
        other = pin(lambda a, b: gemm.gemm(a, b, None, out_dtype=bf), x, shape((256, 128), bf))
        with tuning.pinned(other), tuning.reading():
            assert "expert_vectors_in" in launches()
        with tuning.pinned(own):
            assert "dew_gmm" in launches()
        with generation.chosen(gated_mlp="fused"):
            selected = launches()
            assert "dew_gmm" in selected and "expert_vectors_in" not in selected


def _check_mxfp8_ep_and_sm103(rng, gate_bank, up_bank, down_bank, experts: int, depth: int) -> None:
    """Verify 2-device EP (`dispatch='exchange'` + `capacity_factor` dropping routes) and scanned
    `Layered(MxFp8Bank)` per-plane spec/read dtypes on `MxFp8Bank` against decoded parameters, plus
    compile-only `sm103` typed-FP8 build with zero spills."""
    from fla_gdn_support import KernelCase
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from kernel_compile import compile_kernels, failures
    from reference_error import assert_rows_near

    from dew import quantization
    from dew.mesh import DEFAULT_RULES
    from dew.nn import expert_parameters, moe
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.kernels import formats, generation, mxfp8_grouped
    from dew.training import MeshSpec

    mesh = Mesh(np.array(jax.devices()[:2]), ("expert",), axis_types=(AxisType.Explicit,))
    model = CausalTransformer(
        vocab_size=32, emb_features=64, num_layers=2, num_heads=2, num_kv_heads=2, head_dim=32,
        mlp_features=64, max_seq_len=16, dtype="bfloat16",
        mixture=Mixture(experts=4, top_k=2, dispatch="exchange", capacity_factor=0.5),
    )
    toks = jnp.asarray(rng.integers(0, 32, size=(2, 4)), jnp.int32)
    raw_vars = nn.unbox(jax.jit(model.init)(jax.random.key(0), toks))
    mxfp8_vars = quantization.mxfp8_experts(raw_vars)
    decoded_vars = quantization.decoded_packed(mxfp8_vars)

    def place_tree(tree):
        def put(path, leaf):
            names = tuple(k.key for k in path if isinstance(k, jax.tree_util.DictKey))
            is_exp = "experts" in names and any(n in names for n in ("gate_proj", "up_proj", "down_proj"))
            ndim = jnp.ndim(leaf)
            spec = (P(None, "expert") if ndim == 4 else P("expert")) if is_exp and ndim >= 3 else P()
            return jax.device_put(leaf, NamedSharding(mesh, spec))
        return jax.tree_util.tree_map_with_path(put, tree)

    toks_s = jax.device_put(toks, NamedSharding(mesh, P("expert", None)))
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), moe.inference_exchanges():
        out_mx = jax.jit(lambda v, t: model.apply(v, t, train=False))(place_tree(mxfp8_vars), toks_s)
        out_ref = jax.jit(lambda v, t: model.apply(v, t, train=False))(place_tree(decoded_vars), toks_s)
    assert bool(jnp.all(jnp.isfinite(out_mx)))
    assert_rows_near(np.asarray(out_mx, np.float32).reshape(-1, out_mx.shape[-1]),
                     np.asarray(out_ref, np.float32).reshape(-1, out_ref.shape[-1]),
                     "mxfp8 ep exchange decode", scaled=2e-2)

    # Scanned + sharded `Layered(MxFp8Bank)` plane spec expansion & EP read preserve storage dtypes.
    layered_mx = expert_parameters.Layered(gate_bank, jnp.int32(1))
    ep_mesh = MeshSpec(expert=2).build(jax.devices()[:2])
    with jax.set_mesh(ep_mesh), nn.logical_axis_rules(DEFAULT_RULES):
        stored_specs, exp_specs = expert_parameters._parameter_specs(
            (layered_mx,), (expert_parameters.EXPERT_AXES["gate_proj"],), {"expert"}, explicit=False)
        assert len(stored_specs) == 3 and len(exp_specs) == 1 and exp_specs[0].partitions[0] == "expert"
        red_spec = expert_parameters.Layered(
            formats.MxFp8Bank(P(None, None, None, None, reduced={"expert"}),
                              P(None, None, None, None, reduced={"expert"})), P())
        read_fn = jax.shard_map(
            lambda p: expert_parameters._read_parameter(p, red_spec, jnp.bfloat16, experts // 2),
            mesh=ep_mesh, in_specs=(expert_parameters.Layered(formats.MxFp8Bank(P(), P()), P()),),
            out_specs=formats.MxFp8Bank(P("expert"), P("expert")), check_vma=False)
        read_mx = read_fn(layered_mx)
        assert isinstance(read_mx, formats.MxFp8Bank)
        assert read_mx.codes.dtype == jnp.float8_e4m3fn and read_mx.scales.dtype == jnp.float8_e8m0fnu

    s_x = jax.ShapeDtypeStruct((16, depth), jnp.bfloat16)
    s_sizes = jax.ShapeDtypeStruct((experts,), jnp.int32)
    s_layer = jax.ShapeDtypeStruct((), jnp.int32)
    s_bank, s_up, s_down = (
        jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), b)
        for b in (gate_bank, up_bank, down_bank))

    def compiled_mx(x_in, gb, ub, db, sz, ly):
        hid = mxfp8_grouped.mxfp8_grouped_gated(
            x_in, gb, ub, sz, activation="swiglu", compute=jnp.bfloat16, layer=ly, out_dtype=jnp.bfloat16)
        return mxfp8_grouped.mxfp8_grouped_gemm(
            hid, db, sz, compute=jnp.bfloat16, layer=ly, out_dtype=jnp.bfloat16)

    with generation.assumed("sm103"):
        records = compile_kernels(
            [KernelCase("mxfp8_grouped_sm103", lambda: (compiled_mx, (s_x, s_bank, s_up, s_down,
                                                                      s_sizes, s_layer)))],
            "sm103")
    assert not (failed := failures(records)), "\n".join(failed)
    launches = records[0]["launches"]
    assert launches.get("mxfp8_grouped_gated", 0) >= 1 and launches.get("mxfp8_grouped_gemm", 0) >= 1, (
        records)


@pytest.mark.mesh(devices=2)
def test_mxfp8_expert_bank_serving_ep_dropped_and_sm103_compile():
    """Row 19342: persistent prepacked `MxFp8Bank` serving bank (`quantization.mxfp8_experts`,
    `formats.MxFp8Bank`, `mxfp8_grouped`): canonical `expert_kernel` discovery ignores dense 3D banks,
    `placement_leaf` + checkpoint round-trip work across all packed formats, interpreted Triton
    `mxfp8_grouped_gemm`/`mxfp8_grouped_gated` match decoded XLA (including stacked `Layered` banks and
    zero-initialized dropped/padding rows), 2-device EP (`dispatch='exchange'` + `capacity_factor`) and
    scanned banked decode match decoded parameters, and `sm103` compiles cleanly."""
    from reference_error import assert_rows_near

    from dew import quantization
    from dew.checkpoints import _packed
    from dew.nn import expert_parameters
    from dew.nn.backbones.decoder_stack import _apart
    from dew.nn.dense import QUANTIZATION
    from dew.nn.kernels import formats, generation, mxfp8_grouped

    rng = np.random.default_rng(19342)
    layers, experts, depth, width = 2, 4, 64, 64
    gate_w = jnp.asarray(rng.normal(size=(layers, experts, depth, width)) * 0.2, jnp.bfloat16)
    up_w = jnp.asarray(rng.normal(size=(layers, experts, depth, width)) * 0.2, jnp.bfloat16)
    down_w = jnp.asarray(rng.normal(size=(layers, experts, width, depth)) * 0.2, jnp.bfloat16)
    dense_3d = jnp.asarray(rng.normal(size=(layers, depth, width)) * 0.2, jnp.bfloat16)

    fake_vars = {
        "params": {
            "layers": {
                "attn": {"q_proj": {"kernel": dense_3d}},
                "mlp": {
                    "shared_experts": {"gate_proj": {"kernel": dense_3d}},
                    "experts": {
                        "gate_proj": {"kernel": gate_w},
                        "up_proj": {"kernel": up_w},
                        "down_proj": {"kernel": down_w},
                    },
                },
            }
        }
    }
    packed_vars = quantization.mxfp8_experts(fake_vars)
    assert QUANTIZATION in packed_vars
    assert "q_proj" in packed_vars["params"]["layers"]["attn"]
    assert "shared_experts" in packed_vars["params"]["layers"]["mlp"]
    q_exp = packed_vars[QUANTIZATION]["layers"]["mlp"]["experts"]
    assert all(isinstance(q_exp[k]["kernel"], formats.MxFp8Bank)
               for k in ("gate_proj", "up_proj", "down_proj"))
    assert "experts" not in packed_vars["params"]["layers"]["mlp"]
    _, in_place = _apart(packed_vars)
    assert expert_parameters.BANKED_EXPERTS in in_place
    assert isinstance(in_place[expert_parameters.BANKED_EXPERTS]["layers"]["mlp"]["experts"][
        "gate_proj"]["kernel"], formats.MxFp8Bank)

    gate_bank, up_bank, down_bank = (q_exp[k]["kernel"] for k in ("gate_proj", "up_proj", "down_proj"))
    nv_mat = formats.NvFp4.quantized(jnp.asarray(rng.normal(size=(128, 128)) * 0.2, jnp.bfloat16))
    win_mat = formats.Bf16Window.of(jnp.asarray(rng.normal(size=(128, 128)) * 0.2, jnp.bfloat16))
    assert formats.placement_leaf(gate_bank) is gate_bank.codes
    assert formats.placement_leaf(nv_mat) is nv_mat.words
    assert formats.placement_leaf(win_mat) is win_mat.words
    rec = formats.stored(gate_bank)
    assert formats.placement_leaf(rec) is rec.codes
    restored = formats.restored(gate_bank, rec)
    np.testing.assert_array_equal(np.asarray(restored.codes), np.asarray(gate_bank.codes))
    tpl = _packed._stored_template({"k": gate_bank}, {"k": {"form": rec.form}})
    assert tpl["k"].form.shape == rec.form.shape
    with pytest.raises(ValueError):
        formats.MxFp8Bank(gate_bank.codes.astype(jnp.uint8), gate_bank.scales).checked()

    total_rows = 10
    x_rows = jnp.asarray(rng.normal(size=(total_rows, depth)) * 0.25, jnp.bfloat16)
    sizes = jnp.asarray([3, 0, 2, 1], jnp.int32)
    gather = jnp.asarray([9, 1, 4, 0, 7, 2, 3, 5, 6, 8], jnp.int32)
    scatter = jnp.asarray([5, 0, 8, 2, 9, 1, 3, 4, 6, 7], jnp.int32)
    bias = jnp.asarray(rng.normal(size=(experts, width)) * 0.1, jnp.bfloat16)
    layer_idx = jnp.asarray(1, jnp.int32)

    got_gemm = mxfp8_grouped.mxfp8_grouped_gemm(
        x_rows, gate_bank, sizes, compute=jnp.bfloat16, layer=layer_idx, gather=gather, bias=bias,
        out_dtype=jnp.bfloat16, interpret=True)
    with generation.chosen(grouped_matmul="xla"):
        ref_gemm = mxfp8_grouped.mxfp8_grouped_gemm(
            x_rows, gate_bank, sizes, compute=jnp.bfloat16, layer=layer_idx, gather=gather, bias=bias,
            out_dtype=jnp.bfloat16)
    assert_rows_near(got_gemm, ref_gemm, "mxfp8_grouped_gemm gather+bias", scaled=2e-2)
    assert np.all(np.asarray(got_gemm[6:], np.float32) == 0.0)

    got_scat = mxfp8_grouped.mxfp8_grouped_gemm(
        x_rows, gate_bank, sizes, compute=jnp.bfloat16, layer=layer_idx, scatter=scatter,
        out_dtype=jnp.bfloat16, interpret=True)
    with generation.chosen(grouped_matmul="xla"):
        ref_scat = mxfp8_grouped.mxfp8_grouped_gemm(
            x_rows, gate_bank, sizes, compute=jnp.bfloat16, layer=layer_idx, scatter=scatter,
            out_dtype=jnp.bfloat16)
    assert_rows_near(got_scat, ref_scat, "mxfp8_grouped_gemm scatter+dropped", scaled=2e-2)
    for unwritten in (3, 4, 6, 7):
        assert np.all(np.asarray(got_scat[unwritten], np.float32) == 0.0)

    got_gated = mxfp8_grouped.mxfp8_grouped_gated(
        x_rows, gate_bank, up_bank, sizes, activation="swiglu", compute=jnp.bfloat16, layer=layer_idx,
        gather=gather, out_dtype=jnp.bfloat16, interpret=True)
    with generation.chosen(grouped_matmul="xla"):
        ref_gated = mxfp8_grouped.mxfp8_grouped_gated(
            x_rows, gate_bank, up_bank, sizes, activation="swiglu", compute=jnp.bfloat16, layer=layer_idx,
            gather=gather, out_dtype=jnp.bfloat16)
    assert_rows_near(got_gated, ref_gated, "mxfp8_grouped_gated swiglu", scaled=2e-2)
    assert np.all(np.asarray(got_gated[6:], np.float32) == 0.0)

    _check_mxfp8_ep_and_sm103(rng, gate_bank, up_bank, down_bank, experts, depth)
    _check_mxfp8_tp_gating_t4_and_dense(rng, depth, width)


def _check_mxfp8_tp_gating_t4_and_dense(rng, depth: int, width: int) -> None:
    """Verify `MxFp8Bank` sharding, gating, target, and dense/gemm contracts: `MeshSpec(tensor=2)` +
    `dispatch='global'` does not crash `per_shard`, `gated_mlp='apart'` is honored and reported by
    `GATED_MLP`, T4 (`sm75`) routes to XLA and refuses forced `vector`, and 2D `MxFp8Bank` in `Dense`/`gemm`
    decodes cleanly instead of falling into NVFP4/Ternary paths."""
    from flax import linen as nn
    from reference_error import assert_rows_near

    from dew import quantization
    from dew.mesh import DEFAULT_RULES
    from dew.nn import expert_parameters
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.kernels import formats, generation, mxfp8_grouped
    from dew.nn.kernels.lowered import kernel_calls
    from dew.training import MeshSpec

    tp_mesh = MeshSpec(tensor=2).build(jax.devices()[:2])
    tp_model = CausalTransformer(
        vocab_size=32, emb_features=64, num_layers=1, num_heads=2, num_kv_heads=2, head_dim=32,
        mlp_features=64, max_seq_len=16, dtype="bfloat16",
        mixture=Mixture(experts=4, top_k=2, dispatch="global"),
    )
    toks = jnp.asarray(rng.integers(0, 32, size=(2, 4)), jnp.int32)
    tp_raw = nn.unbox(jax.jit(tp_model.init)(jax.random.key(1), toks))
    tp_mx = quantization.mxfp8_experts(tp_raw)
    tp_dec = quantization.decoded_packed(tp_mx)
    b3_real = tuple(
        formats.MxFp8Bank.of(jnp.asarray(rng.normal(size=(4, depth, width)) * 0.2, jnp.bfloat16))
        for _ in range(3))
    x_tp = jnp.asarray(rng.normal(size=(8, depth)) * 0.25, jnp.bfloat16)
    sz_tp = jnp.asarray([3, 0, 2, 1], jnp.int32)
    b_tp = jnp.asarray(rng.normal(size=(4, width)) * 0.1, jnp.bfloat16)
    with jax.set_mesh(tp_mesh), nn.logical_axis_rules(DEFAULT_RULES):
        out_tp_mx = jax.jit(lambda v, t: tp_model.apply(v, t, train=False))(tp_mx, toks)
        out_tp_ref = jax.jit(lambda v, t: tp_model.apply(v, t, train=False))(tp_dec, toks)
        assert_rows_near(np.asarray(out_tp_mx, np.float32).reshape(-1, out_tp_mx.shape[-1]),
                         np.asarray(out_tp_ref, np.float32).reshape(-1, out_tp_ref.shape[-1]),
                         "mxfp8 tp global decode", scaled=2e-2)
        got_tp = jax.jit(lambda x_, g_, u_, d_, sz_, bi_: mxfp8_grouped.mxfp8_grouped_gemm(
            mxfp8_grouped.mxfp8_grouped_gated(
                x_, g_, u_, sz_, activation="swiglu", compute=jnp.bfloat16, out_dtype=jnp.bfloat16,
                interpret=True, weight_axes=expert_parameters.EXPERT_AXES["gate_proj"]),
            d_, sz_, compute=jnp.bfloat16, bias=bi_, out_dtype=jnp.bfloat16, interpret=True,
            weight_axes=expert_parameters.EXPERT_AXES["down_proj"]))(x_tp, *b3_real, sz_tp, b_tp)
        with generation.chosen(grouped_matmul="xla"):
            ref_tp = jax.jit(lambda x_, g_, u_, d_, sz_, bi_: mxfp8_grouped.mxfp8_grouped_gemm(
                mxfp8_grouped.mxfp8_grouped_gated(
                    x_, g_, u_, sz_, activation="swiglu", compute=jnp.bfloat16, out_dtype=jnp.bfloat16),
                d_, sz_, compute=jnp.bfloat16, bias=bi_, out_dtype=jnp.bfloat16))(
                x_tp, *b3_real, sz_tp, b_tp)
        assert_rows_near(got_tp, ref_tp, "mxfp8 tp packed shard_map+psum", scaled=2e-2)
    tp_gpu = generation.gpu_mesh(tp_mesh, "sm103")
    tp_mx_s = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), tp_mx)
    toks_s = jax.ShapeDtypeStruct(toks.shape, toks.dtype)
    with (generation.assumed("sm103"), jax.sharding.use_abstract_mesh(tp_gpu),
          nn.logical_axis_rules(DEFAULT_RULES)):
        tp_lowered = jax.jit(lambda v, t: tp_model.apply(v, t, train=False)).trace(
            tp_mx_s, toks_s).lower(lowering_platforms=("cuda",))
    tp_calls = kernel_calls(tp_lowered, unrun=True)
    tp_by_name = {c.name.split("__")[0]: c for c in tp_calls}
    assert "mxfp8_grouped_gated" in tp_by_name and "mxfp8_grouped_gemm" in tp_by_name, list(tp_by_name)
    assert (4, 32, 64) in [s for s, _ in tp_by_name["mxfp8_grouped_gated"].signature[0]]
    assert (4, 64, 32) in [s for s, _ in tp_by_name["mxfp8_grouped_gemm"].signature[0]]
    _check_mxfp8_explicit_xla_fallback(x_tp, sz_tp, b3_real, b_tp, ref_tp)
    _check_mxfp8_gating_t4_and_dense(rng, x_tp, sz_tp, b3_real, depth, width)


def _check_mxfp8_explicit_xla_fallback(x_tp, sz_tp, b3_real, b_tp, ref_tp) -> None:
    """Rows 19527 & 19595: aligned Explicit tensor-parallel `MxFp8Bank` MoE calls run packed Triton on local
    shards (both fused gated and ordinary/apart projections, preserving Explicit `PartitionSpec`s without
    decoding weights), while named `grouped_matmul='xla'` and declined splits (such as depth-split gated
    banks) route cleanly through `xla_products.xla_ragged_dot`."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES, spec_partitions
    from dew.nn import moe
    from dew.nn.kernels import formats, generation, mxfp8_grouped

    exp_mesh = Mesh(np.array(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    rep = NamedSharding(exp_mesh, P())
    col_sh = NamedSharding(exp_mesh, P(None, "tensor", None))
    dep_sh = NamedSharding(exp_mesh, P(None, None, "tensor"))
    b_col = NamedSharding(exp_mesh, P(None, "tensor"))
    with jax.set_mesh(exp_mesh), nn.logical_axis_rules(DEFAULT_RULES):
        g_exp = formats.MxFp8Bank(jax.device_put(b3_real[0].codes, col_sh),
                                  jax.device_put(b3_real[0].scales, col_sh))
        u_exp = formats.MxFp8Bank(jax.device_put(b3_real[1].codes, col_sh),
                                  jax.device_put(b3_real[1].scales, col_sh))
        d_exp = formats.MxFp8Bank(jax.device_put(b3_real[2].codes, dep_sh),
                                  jax.device_put(b3_real[2].scales, dep_sh))
        x_exp, sz_exp, bi_exp = (jax.device_put(a, rep) for a in (x_tp, sz_tp, b_tp))
        bi_col = jax.device_put(b_tp, b_col)
        # Aligned Explicit packed Triton execution (CPU interpret=True) preserves exact output specs & values.
        hid_packed = jax.jit(lambda x_, g_, u_, sz_: mxfp8_grouped.mxfp8_grouped_gated(
            x_, g_, u_, sz_, activation="swiglu", compute=jnp.bfloat16, out_dtype=jnp.bfloat16,
            interpret=True))(x_exp, g_exp, u_exp, sz_exp)
        assert spec_partitions(jax.typeof(hid_packed).sharding.spec, 2) == (None, "tensor"), (
            jax.typeof(hid_packed).sharding)
        out_packed = jax.jit(lambda h_, d_, sz_, bi_: mxfp8_grouped.mxfp8_grouped_gemm(
            h_, d_, sz_, compute=jnp.bfloat16, bias=bi_, out_dtype=jnp.bfloat16, interpret=True))(
            hid_packed, d_exp, sz_exp, bi_exp)
        assert jax.typeof(out_packed).sharding.is_fully_replicated, jax.typeof(out_packed).sharding
        assert_rows_near(out_packed, ref_tp, "mxfp8 explicit packed shard_map+psum", scaled=2e-2)
        col_packed = jax.jit(lambda x_, g_, sz_, bi_: mxfp8_grouped.mxfp8_grouped_gemm(
            x_, g_, sz_, compute=jnp.bfloat16, bias=bi_, out_dtype=jnp.bfloat16, interpret=True))(
            x_exp, g_exp, sz_exp, bi_col)
        assert spec_partitions(jax.typeof(col_packed).sharding.spec, 2) == (None, "tensor"), (
            jax.typeof(col_packed).sharding)
        with generation.chosen(grouped_matmul="xla"):
            col_ref = jax.jit(lambda x_, g_, sz_, bi_: mxfp8_grouped.mxfp8_grouped_gemm(
                x_, g_, sz_, compute=jnp.bfloat16, bias=bi_, out_dtype=jnp.bfloat16))(
                x_exp, g_exp, sz_exp, bi_col)
        assert_rows_near(col_packed, col_ref, "mxfp8 explicit packed column+bias", scaled=2e-2)
        # Declined Explicit split (depth-split gated pair) + named XLA route run via xla_ragged_dot.
        x_dep = jax.device_put(x_tp, b_col)
        g_dep = formats.MxFp8Bank(jax.device_put(b3_real[0].codes, dep_sh),
                                  jax.device_put(b3_real[0].scales, dep_sh))
        u_dep = formats.MxFp8Bank(jax.device_put(b3_real[1].codes, dep_sh),
                                  jax.device_put(b3_real[1].scales, dep_sh))
        assert not mxfp8_grouped.admits_sharding(x_dep, (g_dep, u_dep), sz_exp, None, None, None, None, None)
        declined_out = jax.jit(lambda x_, g_, u_, sz_: mxfp8_grouped.mxfp8_grouped_gated(
            x_, g_, u_, sz_, activation="swiglu", compute=jnp.bfloat16, out_dtype=jnp.bfloat16,
            interpret=True))(x_dep, g_dep, u_dep, sz_exp)
        with generation.chosen(grouped_matmul="xla"):
            declined_ref = jax.jit(lambda x_, g_, u_, sz_: mxfp8_grouped.mxfp8_grouped_gated(
                x_, g_, u_, sz_, activation="swiglu", compute=jnp.bfloat16, out_dtype=jnp.bfloat16))(
                x_dep, g_dep, u_dep, sz_exp)
        assert_rows_near(declined_out, declined_ref, "mxfp8 explicit declined depth-gated xla", scaled=2e-2)
        for pin in ({"grouped_matmul": "xla"}, {"grouped_matmul": "xla", "gated_mlp": "apart"}):
            with generation.chosen(**pin):
                out_exp = jax.jit(lambda x_, g_, u_, d_, sz_, bi_: mxfp8_grouped.mxfp8_grouped_gemm(
                    mxfp8_grouped.mxfp8_grouped_gated(
                        x_, g_, u_, sz_, activation="swiglu", compute=jnp.bfloat16,
                        out_dtype=jnp.bfloat16),
                    d_, sz_, compute=jnp.bfloat16, bias=bi_, out_dtype=jnp.bfloat16))(
                    x_exp, g_exp, u_exp, d_exp, sz_exp, bi_exp)
                assert_rows_near(out_exp, ref_tp, f"mxfp8 explicit xla {pin}", scaled=2e-2)
        for gated_mode in ("fused", "apart"):
            with generation.chosen(grouped_matmul="xla", gated_mlp=gated_mode):
                moe_exp = jax.jit(lambda x_, g_, u_, d_, sz_: moe.gated_experts(
                    x_, g_, u_, d_, sz_, jnp.bfloat16, "auto", None, "swiglu", None))(
                    x_exp, g_exp, u_exp, d_exp, sz_exp)
                moe_ref = jax.jit(lambda x_, g_, u_, d_, sz_: moe.gated_experts(
                    x_, g_.decoded(jnp.bfloat16), u_.decoded(jnp.bfloat16),
                    d_.decoded(jnp.bfloat16), sz_, jnp.bfloat16, "auto", None, "swiglu", None))(
                    x_exp, g_exp, u_exp, d_exp, sz_exp)
                assert_rows_near(moe_exp, moe_ref, f"moe.gated_experts explicit {gated_mode}", scaled=2e-2)
    _check_mxfp8_explicit_asymmetric_and_numpy(exp_mesh, x_exp, sz_exp, b3_real, g_exp, hid_packed)
    _check_mxfp8_explicit_sm103(x_tp, sz_tp, b3_real, b_tp)


def _check_mxfp8_explicit_asymmetric_and_numpy(exp_mesh, x_exp, sz_exp, b3_real, g_exp, hid_packed) -> None:
    """Host NumPy banks, asymmetric codes/scales splits, and asymmetric paired banks all merge cleanly
    into packed Triton launches on Explicit meshes (row 19595)."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES, spec_partitions
    from dew.nn.kernels import formats, generation, mxfp8_grouped

    rep = NamedSharding(exp_mesh, P())
    col_sh = NamedSharding(exp_mesh, P(None, "tensor", None))
    with jax.set_mesh(exp_mesh), nn.logical_axis_rules(DEFAULT_RULES):
        np_bank = formats.MxFp8Bank(np.asarray(b3_real[0].codes), np.asarray(b3_real[0].scales))
        with generation.chosen(grouped_matmul="xla"):
            np_ref = jax.jit(lambda x_, g_, sz_: mxfp8_grouped.mxfp8_grouped_gemm(
                x_, g_, sz_, compute=jnp.bfloat16, out_dtype=jnp.bfloat16))(x_exp, g_exp, sz_exp)
        with generation.chosen(grouped_matmul="vector"):
            np_out = jax.jit(lambda x_, sz_: mxfp8_grouped.mxfp8_grouped_gemm(
                x_, np_bank, sz_, compute=jnp.bfloat16, out_dtype=jnp.bfloat16, interpret=True))(
                x_exp, sz_exp)
            assert_rows_near(np_out, np_ref, "mxfp8 explicit numpy host bank", scaled=2e-2)
            asym_plane = formats.MxFp8Bank(jax.device_put(b3_real[0].codes, col_sh),
                                           jax.device_put(b3_real[0].scales, rep))
            asym_out = jax.jit(lambda x_, g_, sz_: mxfp8_grouped.mxfp8_grouped_gemm(
                x_, g_, sz_, compute=jnp.bfloat16, out_dtype=jnp.bfloat16, interpret=True))(
                x_exp, asym_plane, sz_exp)
            assert spec_partitions(jax.typeof(asym_out).sharding.spec, 2) == (None, "tensor")
            assert_rows_near(asym_out, np_ref, "mxfp8 explicit asymmetric codes/scales", scaled=2e-2)
            u_rep = formats.MxFp8Bank(jax.device_put(b3_real[1].codes, rep),
                                      jax.device_put(b3_real[1].scales, rep))
            asym_gated = jax.jit(lambda x_, g_, u_, sz_: mxfp8_grouped.mxfp8_grouped_gated(
                x_, g_, u_, sz_, activation="swiglu", compute=jnp.bfloat16, out_dtype=jnp.bfloat16,
                interpret=True))(x_exp, g_exp, u_rep, sz_exp)
            assert spec_partitions(jax.typeof(asym_gated).sharding.spec, 2) == (None, "tensor")
            assert_rows_near(asym_gated, hid_packed, "mxfp8 explicit asymmetric paired banks", scaled=2e-2)


def _check_mxfp8_explicit_sm103(x_tp, sz_tp, b3_real, b_tp) -> None:
    """Compile-only `sm103` Explicit & hybrid mesh witness: packed Triton launches directly on local shards
    (fused gated, apart, ordinary + bias, outside ambient mesh, hybrid data=Auto/tensor=Explicit, and
    `ordered_axes` preserving logical axis order) with zero decode."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.mesh import DEFAULT_RULES
    from dew.nn import moe
    from dew.nn.kernels import generation, mxfp8_grouped
    from dew.nn.kernels.lowered import kernel_calls

    exp_gpu = Mesh(generation.compile_only_gpus("sm103", 2), ("tensor",), axis_types=(AxisType.Explicit,))
    rep_g = NamedSharding(exp_gpu, P())
    col_g = NamedSharding(exp_gpu, P(None, "tensor", None))
    dep_g = NamedSharding(exp_gpu, P(None, None, "tensor"))
    b_col_g = NamedSharding(exp_gpu, P(None, "tensor"))
    x_s = jax.ShapeDtypeStruct(x_tp.shape, x_tp.dtype, sharding=rep_g)
    sz_s = jax.ShapeDtypeStruct(sz_tp.shape, sz_tp.dtype, sharding=rep_g)
    g_s = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=col_g), b3_real[0])
    u_s = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=col_g), b3_real[1])
    d_s = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=dep_g), b3_real[2])
    bi_s = jax.ShapeDtypeStruct(b_tp.shape, b_tp.dtype, sharding=b_col_g)
    with (generation.assumed("sm103"), jax.set_mesh(exp_gpu),
          nn.logical_axis_rules(DEFAULT_RULES)):
        low_fused = jax.jit(lambda x_, g_, u_, d_, sz_: moe.gated_experts(
            x_, g_, u_, d_, sz_, jnp.bfloat16, "auto", None, "swiglu", None)).trace(
            x_s, g_s, u_s, d_s, sz_s).lower(lowering_platforms=("cuda",))
        fused_by_name = {c.name.split("__")[0]: c for c in kernel_calls(low_fused, unrun=True)}
        assert "mxfp8_grouped_gated" in fused_by_name and "mxfp8_grouped_gemm" in fused_by_name, fused_by_name
        assert (4, 32, 64) in [s for s, _ in fused_by_name["mxfp8_grouped_gated"].signature[0]]
        assert (4, 64, 32) in [s for s, _ in fused_by_name["mxfp8_grouped_gemm"].signature[0]]
        with generation.chosen(gated_mlp="apart"):
            low_apart = jax.jit(lambda x_, g_, u_, d_, sz_: moe.gated_experts(
                x_, g_, u_, d_, sz_, jnp.bfloat16, "auto", None, "swiglu", None)).trace(
                x_s, g_s, u_s, d_s, sz_s).lower(lowering_platforms=("cuda",))
        apart_calls = kernel_calls(low_apart, unrun=True)
        apart_names = {c.name.split("__")[0] for c in apart_calls}
        assert "mxfp8_grouped_gated" not in apart_names and "mxfp8_grouped_gemm" in apart_names, apart_names
        apart_shapes = {s for c in apart_calls if c.name.startswith("mxfp8_grouped_gemm")
                        for s, _ in c.signature[0]}
        assert {(4, 32, 64), (4, 64, 32)} <= apart_shapes, apart_shapes
        low_ord = jax.jit(lambda x_, g_, sz_, bi_: mxfp8_grouped.mxfp8_grouped_gemm(
            x_, g_, sz_, compute=jnp.bfloat16, bias=bi_, out_dtype=jnp.bfloat16)).trace(
            x_s, g_s, sz_s, bi_s).lower(lowering_platforms=("cuda",))
        ord_calls = kernel_calls(low_ord, unrun=True)
        assert any(c.name.startswith("mxfp8_grouped_gemm") and (4, 32, 64) in [s for s, _ in c.signature[0]]
                   for c in ord_calls), ord_calls
    with generation.assumed("sm103"), nn.logical_axis_rules(DEFAULT_RULES):
        low_outside = jax.jit(lambda x_, g_, sz_, bi_: mxfp8_grouped.mxfp8_grouped_gemm(
            x_, g_, sz_, compute=jnp.bfloat16, bias=bi_, out_dtype=jnp.bfloat16)).trace(
            x_s, g_s, sz_s, bi_s).lower(lowering_platforms=("cuda",))
    out_calls = kernel_calls(low_outside, unrun=True)
    assert any(c.name.startswith("mxfp8_grouped_gemm") and (4, 32, 64) in [s for s, _ in c.signature[0]]
               for c in out_calls), out_calls
    _check_mxfp8_hybrid_sm103(x_tp, sz_tp, b3_real)
    _check_mxfp8_joint_depth_sm103()


def _check_mxfp8_joint_depth_sm103() -> None:
    """An activation's depth split and its banks' on `sm103` Explicit meshes run packed on the banks' split
    refined by the activation's fitting axes (row 19618): on another axis, each device takes a quarter of the
    depth, the activation alone moved; refining the bank's, nothing moves but the partial sums; in the other
    order, the bank's first and the activation moved; where the activation's axis would cut an MX block
    (depth 128, the bank on 2 tensor shards, the rows on 4 data shards), or is the one the bank's width owns,
    the bank's split alone, the activation resharded to it; a gated pair, whose launch splits no depth, its
    banks' width split and the rows' depth gathered. No packed plane (`[experts, ...]`) ever crosses devices
    (the compiled program's collectives), where every case declined to decoded XLA."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from sharded import MOVES, collectives

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import formats, generation, mxfp8_grouped
    from dew.nn.kernels.lowered import kernel_calls

    def single(x_, banks, sz_):
        return mxfp8_grouped.mxfp8_grouped_gemm(x_, *banks, sz_, compute=jnp.bfloat16, out_dtype=jnp.bfloat16)

    def gated(x_, banks, sz_):
        return mxfp8_grouped.mxfp8_grouped_gated(x_, *banks, sz_, activation="swiglu", compute=jnp.bfloat16,
                                                 out_dtype=jnp.bfloat16)

    width = 64
    for call, shape, depth, bank_spec, x_depth, local, activation_moves in (
        (single, (2, 2), 256, (None, "tensor"), "data", (width, 64), True),
        (single, (2, 2), 256, (None, "tensor"), ("tensor", "data"), (width, 64), False),
        (single, (2, 2), 256, (None, "tensor"), ("data", "tensor"), (width, 64), True),
        (single, (4, 2), 128, (None, "tensor"), "data", (width, 64), True),
        (single, (2, 2), 256, ("tensor", "data"), "tensor", (width // 2, 128), True),
        (gated, (2, 2), 256, ("tensor", None), "data", (width // 2, 256), True),
    ):
        gpus = generation.compile_only_gpus("sm103", int(np.prod(shape)))
        mesh = Mesh(np.array(gpus).reshape(shape), ("data", "tensor"),
                    axis_types=(AxisType.Explicit, AxisType.Explicit))
        bank = formats.MxFp8Bank.of(jnp.zeros((4, depth, width), jnp.bfloat16))
        planes = NamedSharding(mesh, P(None, *bank_spec))
        banked = jax.tree.map(lambda a, s=planes: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=s), bank)
        banks = (banked, banked) if call is gated else (banked,)
        x_s = jax.ShapeDtypeStruct((8, depth), jnp.bfloat16, sharding=NamedSharding(mesh, P(None, x_depth)))
        sz_s = jax.ShapeDtypeStruct((4,), jnp.int32, sharding=NamedSharding(mesh, P()))
        with generation.assumed("sm103"), jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
            lowered = jax.jit(call).trace(x_s, banks, sz_s).lower(lowering_platforms=("cuda",))
            moved = collectives(lowered.compile())
        calls = kernel_calls(lowered, unrun=True)
        case = (call.__name__, shape, depth, bank_spec, x_depth)
        assert any(c.name.startswith("mxfp8_grouped")
                   and (4, *local) in [s for s, _ in c.signature[0]] for c in calls), (case, calls)
        # A depth split's partial sums reduced; a gated pair's whole.
        assert any(kind == "all-reduce" for kind, _ in moved) == (local[1] < depth), (case, moved)
        assert not any(kind in MOVES and len(s) == 3 and s[0] == 4
                       for kind, shapes in moved for s in shapes), (case, moved)
        assert any(kind in MOVES for kind, _ in moved) == activation_moves, (case, moved)
    # Auto fsdp beside Explicit tensor, the bank resident as its layout lays it (`weight_axes`' width on
    # `("fsdp", "tensor")`, which its type shows as tensor alone): the plan keeps the layout's order, each
    # device's quarter of the width the one it holds, and no packed plane moves.
    mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 4)).reshape(2, 2), ("fsdp", "tensor"),
                axis_types=(AxisType.Auto, AxisType.Explicit))
    laid = NamedSharding(mesh, P(None, ("fsdp", "tensor"), None))
    bank = formats.MxFp8Bank.of(jnp.zeros((4, 256, width), jnp.bfloat16))
    banked = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=laid), bank)
    x_s = jax.ShapeDtypeStruct((8, 256), jnp.bfloat16, sharding=NamedSharding(mesh, P()))
    sz_s = jax.ShapeDtypeStruct((4,), jnp.int32, sharding=NamedSharding(mesh, P()))
    with (generation.assumed("sm103"), jax.set_mesh(mesh),
          nn.logical_axis_rules((("mlp", ("fsdp", "tensor")), ("embed", None)))):
        lowered = jax.jit(lambda x_, b_, sz_: mxfp8_grouped.mxfp8_grouped_gemm(
            x_, b_, sz_, compute=jnp.bfloat16, out_dtype=jnp.bfloat16, weight_axes=("exp", "embed", "mlp"))
        ).trace(x_s, banked, sz_s).lower(lowering_platforms=("cuda",))
        compiled = lowered.compile()
        moved = collectives(compiled)
    # The executable takes the bank at that residency: none negotiated at its entry.
    entry = jax.tree.leaves(compiled.input_shardings[0][1])
    assert entry and all(s.is_equivalent_to(laid, 3) for s in entry), entry
    assert any(c.name.startswith("mxfp8_grouped_gemm")
               and (4, width // 4, 256) in [s for s, _ in c.signature[0]]
               for c in kernel_calls(lowered, unrun=True))
    assert not any(kind in MOVES and len(s) == 3 and s[0] == 4
                   for kind, shapes in moved for s in shapes), moved


def _check_mxfp8_hybrid_sm103(x_tp, sz_tp, b3_real) -> None:
    """Hybrid Auto+Explicit `sm103` witness: unassigned Auto axes stay packed via `manual_map` replication,
    and combined Auto+Explicit weight axes preserve logical `ordered_axes` ordering."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import generation, mxfp8_grouped
    from dew.nn.kernels.lowered import kernel_calls

    hyb_gpu = Mesh(np.array(generation.compile_only_gpus("sm103", 4)).reshape(2, 2), ("data", "tensor"),
                   axis_types=(AxisType.Auto, AxisType.Explicit))
    h_rep, h_col = NamedSharding(hyb_gpu, P()), NamedSharding(hyb_gpu, P(None, "tensor", None))
    hx_s = jax.ShapeDtypeStruct(x_tp.shape, x_tp.dtype, sharding=h_rep)
    hsz_s = jax.ShapeDtypeStruct(sz_tp.shape, sz_tp.dtype, sharding=h_rep)
    hg_s = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=h_col), b3_real[0])
    hu_s = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=h_col), b3_real[1])
    with generation.assumed("sm103"), jax.set_mesh(hyb_gpu), nn.logical_axis_rules(DEFAULT_RULES):
        low_hyb = jax.jit(lambda x_, g_, u_, sz_: mxfp8_grouped.mxfp8_grouped_gated(
            x_, g_, u_, sz_, activation="swiglu", compute=jnp.bfloat16, out_dtype=jnp.bfloat16)).trace(
            hx_s, hg_s, hu_s, hsz_s).lower(lowering_platforms=("cuda",))
    hyb_calls = kernel_calls(low_hyb, unrun=True)
    assert any(c.name.startswith("mxfp8_grouped_gated") and (4, 32, 64) in [s for s, _ in c.signature[0]]
               for c in hyb_calls), hyb_calls
    ord_gpu = Mesh(np.array(generation.compile_only_gpus("sm103", 4)).reshape(2, 2), ("fsdp", "tensor"),
                   axis_types=(AxisType.Auto, AxisType.Explicit))
    o_col = NamedSharding(ord_gpu, P(None, "tensor", None))
    ox_s = jax.ShapeDtypeStruct(x_tp.shape, x_tp.dtype, sharding=NamedSharding(ord_gpu, P()))
    osz_s = jax.ShapeDtypeStruct(sz_tp.shape, sz_tp.dtype, sharding=NamedSharding(ord_gpu, P()))
    og_s = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=o_col), b3_real[0])
    seen_specs: list = []

    def check_ordered(x_, g_, sz_):
        plan, whole = mxfp8_grouped._shard_plan(
            x_, (g_,), sz_, None, None, None, None, x_.shape[-1], g_.shape[-1], ("exp", "embed", "mlp"))
        seen_specs.append((whole, None if plan is None else plan.width_spec))
        return mxfp8_grouped.mxfp8_grouped_gemm(
            x_, g_, sz_, compute=jnp.bfloat16, out_dtype=jnp.bfloat16, weight_axes=("exp", "embed", "mlp"))

    with (generation.assumed("sm103"), jax.set_mesh(ord_gpu),
          nn.logical_axis_rules((("mlp", ("fsdp", "tensor")), ("embed", None)))):
        low_ord = jax.jit(check_ordered).trace(ox_s, og_s, osz_s).lower(lowering_platforms=("cuda",))
    assert seen_specs == [(True, ("fsdp", "tensor"))], seen_specs
    assert any(c.name.startswith("mxfp8_grouped_gemm") and (4, 16, 64) in [s for s, _ in c.signature[0]]
               for c in kernel_calls(low_ord, unrun=True))
    # D=64 with Explicit tensor=2 leaves 1 complete MX_GROUP=32 block; Auto fsdp=2 on the same logical depth
    # rule cannot divide 1 block and stays replicated so the packed launch still runs on (4, 64, 32).
    o_dep = NamedSharding(ord_gpu, P(None, None, "tensor"))
    od_s = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=o_dep), b3_real[2])
    ox_dep = jax.ShapeDtypeStruct(x_tp.shape, x_tp.dtype, sharding=NamedSharding(ord_gpu, P(None, "tensor")))
    with (generation.assumed("sm103"), jax.set_mesh(ord_gpu),
          nn.logical_axis_rules((("mlp", ("fsdp", "tensor")), ("embed", None)))):
        low_rem = jax.jit(lambda x_, d_, sz_: mxfp8_grouped.mxfp8_grouped_gemm(
            x_, d_, sz_, compute=jnp.bfloat16, out_dtype=jnp.bfloat16,
            weight_axes=("exp", "mlp", "embed"))).trace(
            ox_dep, od_s, osz_s).lower(lowering_platforms=("cuda",))
    rem_calls = kernel_calls(low_rem, unrun=True)
    assert any(c.name.startswith("mxfp8_grouped_gemm") and (4, 64, 32) in [s for s, _ in c.signature[0]]
               for c in rem_calls), rem_calls


def _check_mxfp8_gating_t4_and_dense(rng, x_tp, sz_tp, b3_real, depth: int, width: int) -> None:
    """Verify `gemm` `Gather`/named-kernel handoff, `gated_mlp='apart'`/`fused`, T4 `sm75` routing/refusal,
    and 2D `MxFp8Bank` in `Dense`/`gemm`."""
    from jax.sharding import Mesh
    from reference_error import assert_rows_near

    from dew.nn import dense, moe
    from dew.nn.kernels import formats, gemm, generation, mxfp8_grouped, selection
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates.gemm import Gather

    x_s = jax.ShapeDtypeStruct((8, depth), jnp.bfloat16)
    sz_s = jax.ShapeDtypeStruct((4,), jnp.int32)
    b3_s = tuple(jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), b) for b in b3_real)
    g_tbl = jnp.asarray([7, 1, 4, 0, 5, 2, 3, 6], jnp.int32)
    got_g = gemm.gemm(x_tp, b3_real[0], sz_tp, gather=Gather(g_tbl), compute=jnp.bfloat16,
                      precision=jax.lax.Precision.DEFAULT, out_dtype=jnp.bfloat16, interpret_on_cpu=True)
    with generation.chosen(grouped_matmul="xla"):
        ref_g = gemm.gemm(x_tp, b3_real[0], sz_tp, gather=Gather(g_tbl), compute=jnp.bfloat16,
                          precision=jax.lax.Precision.DEFAULT, out_dtype=jnp.bfloat16)
    assert_rows_near(got_g, ref_g, "gemm grouped Gather(mx_bank)", scaled=2e-2)
    one_gpu = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm103")
    g_s = jax.ShapeDtypeStruct(g_tbl.shape, g_tbl.dtype)
    with generation.assumed("sm103"), jax.sharding.use_abstract_mesh(one_gpu):
        with generation.chosen(grouped_matmul="mosaic"):
            low_mos = jax.jit(lambda x_, b_, sz_, gt_: gemm.gemm(
                x_, b_, sz_, gather=Gather(gt_), compute=jnp.bfloat16, out_dtype=jnp.bfloat16)).trace(
                x_s, b3_s[0], sz_s, g_s).lower(lowering_platforms=("cuda",))
        mos_names = {c.name.split("__")[0] for c in kernel_calls(low_mos, unrun=True)}
        assert "mxfp8_grouped_gemm" not in mos_names and any("gmm" in n for n in mos_names), mos_names
        with generation.chosen(gated_mlp="apart"), generation.routes() as apart_routes:
            low_apart = jax.jit(lambda x_, g_, u_, d_, sz_: moe.gated_experts(
                x_, g_, u_, d_, sz_, jnp.bfloat16, "auto", None, "swiglu", None)).trace(
                x_s, *b3_s, sz_s).lower(lowering_platforms=("cuda",))
        apart_names = {c.name.split("__")[0] for c in kernel_calls(low_apart, unrun=True)}
        assert "mxfp8_grouped_gated" not in apart_names and "mxfp8_grouped_gemm" in apart_names, apart_names
        assert any(r.choice is generation.Choice.GATED_MLP and r.kernel == "apart"
                   for r in apart_routes), apart_routes

        with generation.routes() as fused_routes:
            low_fused = jax.jit(lambda x_, g_, u_, d_, sz_: moe.gated_experts(
                x_, g_, u_, d_, sz_, jnp.bfloat16, "auto", None, "swiglu", None)).trace(
                x_s, *b3_s, sz_s).lower(lowering_platforms=("cuda",))
        fused_names = {c.name.split("__")[0] for c in kernel_calls(low_fused, unrun=True)}
        assert "mxfp8_grouped_gated" in fused_names, fused_names
        assert any(r.choice is generation.Choice.GATED_MLP and r.kernel == "fused"
                   for r in fused_routes), fused_routes

    with generation.assumed("sm75"):
        t4_case = mxfp8_grouped.MxFp8GroupedCase(jnp.dtype(jnp.bfloat16), None, whole=True, interpret=False)
        assert selection.select(mxfp8_grouped.MXFP8_GROUPED, t4_case).kernel == "xla"
        with generation.chosen(grouped_matmul="vector"), pytest.raises(selection.KernelRefused):
            selection.select(mxfp8_grouped.MXFP8_GROUPED, t4_case)

    w_2d = jnp.asarray(rng.normal(size=(depth, width)) * 0.2, jnp.bfloat16)
    mx_2d = formats.MxFp8Bank.of(w_2d)
    x_2d = jnp.asarray(rng.normal(size=(4, depth)) * 0.25, jnp.bfloat16)
    ref_2d = (x_2d.astype(jnp.float32) @ mx_2d.decoded(jnp.bfloat16).astype(jnp.float32)).astype(jnp.bfloat16)
    got_dense = dense.Dense(width, use_bias=False, dtype=jnp.bfloat16).apply(
        {"params": {}, dense.QUANTIZATION: {"kernel": mx_2d}}, x_2d)
    got_gemm = gemm.gemm(x_2d, mx_2d, out_dtype=jnp.bfloat16)
    assert_rows_near(np.asarray(got_dense, np.float32), np.asarray(ref_2d, np.float32),
                     "dense 2d mxfp8", scaled=2e-2)
    assert_rows_near(np.asarray(got_gemm, np.float32), np.asarray(ref_2d, np.float32),
                     "gemm 2d mxfp8", scaled=2e-2)
    # Row 19578: E8M0 scale byte 0xFF decodes to OCP NaN (not inf) and 0x00 to 2^-127 in mxfp8_grouped.
    edge_codes = jnp.ones((1, 2, 64), jnp.float8_e4m3fn)
    edge_u8 = jnp.asarray([[[0x00, 0x7F], [0xFF, 0x80]]], jnp.uint8)
    edge_bank = formats.MxFp8Bank(edge_codes, jax.lax.bitcast_convert_type(edge_u8, jnp.float8_e8m0fnu))
    edge_x = jnp.ones((1, 64), jnp.bfloat16)
    edge_out = np.asarray(mxfp8_grouped.mxfp8_grouped_gemm(
        edge_x, edge_bank, jnp.asarray([1], jnp.int32), out_dtype=jnp.bfloat16, interpret=True))
    edge_ref = np.asarray((edge_x.astype(jnp.float32)
                           @ edge_bank.decoded(jnp.bfloat16)[0].astype(jnp.float32)).astype(jnp.bfloat16))
    np.testing.assert_array_equal(np.isnan(edge_out), np.isnan(edge_ref))
    assert not np.any(np.isinf(edge_out)), edge_out
    np.testing.assert_array_equal(edge_out[~np.isnan(edge_ref)], edge_ref[~np.isnan(edge_ref)])
