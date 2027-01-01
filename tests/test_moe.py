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


def _layer_pulled(layer, weights, ids):
    """`layer`'s output at its routes `weights` and `ids`, and its gradients of its parameters and input at
    that output as their cotangent."""
    def pulled(params, x):
        out, pull = jax.vjp(lambda params, x: layer.apply({"params": params}, x, weights, ids), params, x)
        return out, pull(out)

    return pulled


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
