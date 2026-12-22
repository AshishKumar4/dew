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


def test_a_routers_own_rows_route_each_token_as_its_rows_held_over_every_token_do():
    """A looped router's change by pass (`Router.pass_delta`, `Loop.router_deltas`): its logits under each
    token's own rows (`[..., rows]` weights, a refined query's times, a product of the changes), or each row's
    over its tokens (`[B, 1, rows]`, a refined query's row times), are, token by token, its logits under that
    token's rows held over every token (a walk's pass, one change of the kernel), exactly on integer
    operands (row 16812)."""
    from flax import linen as nn

    from dew.nn.moe import Router, passed_with

    rng = np.random.default_rng(0x16812)
    router = Router(num_experts=4, in_features=8, top_k=2, pass_rows=3)
    x = jnp.asarray(rng.integers(-2, 3, (2, 5, 8)), jnp.float32)
    params = nn.unbox(router.init(jax.random.key(0), x))["params"]
    params = {**params, "kernel": jnp.asarray(rng.integers(-2, 3, (8, 4)), jnp.float32),
              "pass_delta": jnp.asarray(rng.integers(-2, 3, (3, 8, 4)), jnp.float32)}

    def logits(weights):
        with passed_with(weights):
            return np.asarray(router.apply({"params": params}, x, method=Router.logits))

    chosen, by_row = rng.integers(0, 3, (2, 5)), rng.integers(0, 3, (2,))
    own, rowed = logits(jax.nn.one_hot(chosen, 3)), logits(jax.nn.one_hot(by_row, 3)[:, None])
    for row in range(3):
        held = logits(jax.nn.one_hot(row, 3))
        np.testing.assert_array_equal(own[chosen == row], held[chosen == row])
        np.testing.assert_array_equal(rowed[by_row == row], held[by_row == row])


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


@pytest.mark.parametrize(("activation", "width", "hidden", "contiguous"), [
    ("swiglu", 95, 73, False), ("geglu", 95, 73, False), ("relu2", 95, 73, False),
    ("swiglu", 31, 59, True), ("geglu", 31, 59, True), ("swiglu", 129, 131, True)])
def test_decode_reads_only_the_routed_expert_matrices_and_rounds_before_the_combine(
        activation, width, hidden, contiguous):
    from reference_error import FEWEST_SEEDS, assert_as_exact

    from dew import _cache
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
        # A server's banks laid with each expert's depth contiguous, read where they lie.
        laid = frozenset(('params', name, 'kernel') for name in names) if contiguous else frozenset()
        with moe.inference_exchanges(), _cache.DEPTH_CONTIGUOUS(new_value=laid):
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
    a pin taken as named. A matrix laid depth-contiguous (`trans_rhs`, a one-row server's) is read where it
    lies: a decode row by Rime's GEMV where the runtime lowers its composites, else reduced along that depth
    (XLA), and a prompt's rows on the template's tile; another matrix of the same program keeps its vector,
    and a named vector reads a laid matrix where it lies."""
    from dew import _cache
    from dew._rime import composites
    from dew.nn.kernels import gemm, generation, grouped_matmul, selection, tuning
    from dew.nn.kernels.templates.product import declared
    from dew.nn.moe import inference_exchanges

    shape, dtype = jax.ShapeDtypeStruct, jnp.bfloat16
    native = composites.rime_composites_supported()
    cases = ((1, False, (), 'vector'), (16, False, (), 'vector'), (64, False, (), 'mosaic'),
             (1, True, (), 'rime' if native else 'xla'), (64, True, (), 'mosaic'),
             (1, False, (('params', 'kernel'),), 'vector'))
    for rows, transposed, laid, route in cases:
        held = _cache.DEPTH_CONTIGUOUS(new_value=frozenset(laid))
        with generation.assumed('sm103'), inference_exchanges(), held:
            weight = shape((1, 256, 2048) if transposed else (1, 2048, 256), dtype)
            binding = grouped_matmul.gmm_call(shape((rows, 2048), dtype), weight, shape((1,), jnp.int32),
                                               out_dtype=dtype, trans_rhs=transposed, interpret=False,
                                               dense=True)
            case = grouped_matmul.grouped_case(*binding, product=declared(dtype, None), whole=True)
            assert selection.decided(grouped_matmul.GROUPED, case).kernel == route, (rows, transposed)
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
