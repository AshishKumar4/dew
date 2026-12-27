"""The MoE router's launch (`dew.nn.kernels.router`, row 14176): a router's choice and weights by its form
(`RouterForm`) in one Rime launch (`rime.router`), as `moe.Router` takes it where its selector or a block
names it. Its counts as its dispatch would count them and its ties broken as XLA's top-k breaks them."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, RIME_LAUNCHES, interprets

from dew.nn.kernels import generation
from dew.nn.kernels.router import ROUTER
from dew.nn.moe import Router

INTERPRETED = interprets()
"""Off a GPU the launch's composite runs its own arithmetic, as an H100's would."""


COUNTED = {"normalized, ties": (8, 3, True, [0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 0.0, 0.0]),
           "scored, 60 experts": (60, 8, False, list(np.random.default_rng(14176).standard_normal(60))),
           "nan row": (60, 2, True, [np.inf] + [0.0] * 59)}
"""One token's gate logits over its experts, its top-k and whether it renormalizes: ties among the best, a
row of 60 experts, and a row of NaN scores."""


@RIME_LAUNCHES
@pytest.mark.parametrize(("experts", "top_k", "normalized", "logits"), COUNTED.values(), ids=COUNTED)
def test_a_routers_launch_counts_one_rows_slots_as_its_dispatch_would(experts, top_k, normalized, logits):
    """The router's histogram agrees with binning its actual choices, including ties."""
    module = Router(num_experts=experts, in_features=1, top_k=top_k, normalize_weights=normalized)
    variables = {"params": {"kernel": jnp.asarray([logits], jnp.float32)}}
    x = jnp.ones((1, 1), jnp.float32)
    with (generation.assumed("sm90" if INTERPRETED else None), generation.chosen(router="rime"),
          generation.routes() as found):
        weights, indices, sizes = module.apply(variables, x, method=Router.counted)
        plain_weights, plain_indices = module.apply(variables, x)
    assert (ROUTER.choice, "rime") in {(route.choice, route.kernel) for route in found}
    assert sizes is not None and sizes.dtype == jnp.int32 and sizes.shape == (experts,)
    np.testing.assert_array_equal(sizes, np.bincount(np.ravel(indices), minlength=experts)[:experts])
    np.testing.assert_array_equal(indices, plain_indices)
    np.testing.assert_array_equal(weights, plain_weights)


@RIME_LAUNCHES
def test_a_router_counts_across_token_rows_only_on_its_launch():
    module = Router(num_experts=8, in_features=4, top_k=2)
    x = jnp.asarray(np.random.default_rng(14177).standard_normal((2, 3, 4)), jnp.float32)
    variables = module.init(jax.random.key(0), x)
    with generation.assumed("sm90" if INTERPRETED else None):
        with generation.chosen(router="rime"):
            _, indices, sizes = module.apply(variables, x, method=Router.counted)
        with generation.chosen(router="xla"):
            _, expected, separate = module.apply(variables, x, method=Router.counted)
    assert separate is None
    np.testing.assert_array_equal(indices, expected)
    np.testing.assert_array_equal(sizes, np.bincount(np.ravel(expected), minlength=8))


FORMS = {
    "deepseek v3": {"score_function": "sigmoid", "expert_groups": 4, "groups_per_token": 2},
    "deepseek v4": {"score_function": "sqrtsoftplus", "bias_in_weights": True, "expert_groups": 4,
                    "groups_per_token": 2, "group_score": "max", "weight_sum_min": 0.25},
    "kimi k2": {"score_function": "sigmoid"},
    "a.x k2": {"score_function": "sigmoid", "expert_groups": 4, "groups_per_token": 2,
               "excluded_group_score": 0.0},
}


@RIME_LAUNCHES
@pytest.mark.parametrize("form", list(FORMS))
def test_a_router_of_each_form_takes_rimes_launch_as_its_xla_route_routes(form):
    """Compare biased, grouped choices and weights against the router's XLA implementation."""
    from model_support import under_kernels
    from reference_error import FEWEST_SEEDS, assert_as_exact, dew_path
    from selection_margins import capturing

    from dew.nn.moe import EXPERT_BIAS, EXPERT_BIAS_COLLECTION

    module = Router(num_experts=32, in_features=16, top_k=6, expert_bias=True, **FORMS[form])

    def draw(seed):
        return (jnp.asarray(np.random.default_rng(20264 + seed).standard_normal((5, 16)), jnp.float32),)

    (x,) = draw(0)
    variables = module.init(jax.random.key(0), x)
    # A bias that moves the choice: the experts' scores' own spread.
    variables = {**variables, EXPERT_BIAS_COLLECTION: {EXPERT_BIAS: jnp.linspace(-0.1, 0.1, 32)}}

    def run(kernel):
        with (generation.assumed("sm90" if INTERPRETED else None),
              generation.chosen(router=kernel), generation.routes() as found):
            (_, indices), picked = capturing(module, variables, x)
        groups = picked["intermediates"]["group_mask"] if module.expert_groups > 1 else ()
        return indices, groups, {route.kernel for route in found if route.choice == ROUTER.choice}

    indices, groups, kernels = run("rime")
    plain_indices, plain_groups, plain = run("xla")
    assert kernels == {"rime"} and plain == {"xla"}, (kernels, plain)
    np.testing.assert_array_equal(groups, plain_groups)
    np.testing.assert_array_equal(indices, plain_indices)

    def weights(inputs):
        return module.apply(variables, inputs)[0]

    with generation.assumed("sm90" if INTERPRETED else None):
        candidate = jax.jit(under_kernels(router="rime")(weights))
        reference = jax.jit(under_kernels(router="xla")(weights))
        assert_as_exact(candidate, dew_path(reference), draw, f"{form} router weights", seeds=FEWEST_SEEDS,
                        truth_fn=reference)


@RIME_LAUNCHES
@COMPILES_ON_CPU
def test_an_expert_gate_and_indexer_keep_complete_token_rows_on_each_device(monkeypatch):
    """The gate is planned once with two local sequences and the entire bias, then launched on those rows."""
    import rime
    from flax import linen as nn
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for
    from sharded import collectives

    from dew._rime.composites import common
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.qsa import QSA, QSAIndexer

    router = Router(num_experts=256, in_features=2048, top_k=8, normalize_weights=True, expert_bias=True)
    indexer = QSAIndexer(QSA(4, 128, 2048, 4), dtype=jnp.bfloat16)

    def heads(module, x):
        query, key = module(x)
        return query, module.pooled(key)

    def layer(x, gate, params):
        weights, slots, counts = router.apply(gate, x, method=Router.counted)
        assert counts is None
        return (weights, slots), indexer.apply(params, x, method=heads)

    x = jax.ShapeDtypeStruct((16, 1536, 2048), jnp.bfloat16)
    key = jax.random.key(0)
    gate = jax.eval_shape(lambda x: nn.unbox(router.init(key, x)), x)
    params = jax.eval_shape(lambda x: indexer.init(key, x, method=heads), x)
    placement = Expected((("fsdp", 8),), (PartitionSpec("fsdp"), None, None), frozenset())
    native = rime.codegen_plan_xla_composite
    planned = []

    def plan(sm, name, operands, *args, **kwargs):
        if name == "rime.router":
            planned.append(tuple(operand.shape for operand in operands))
        return native(sm, name, operands, *args, **kwargs)

    # Start both admission and native planning cold, even after another
    # test has lowered the same expert geometry.
    common._VERDICTS.clear()
    common._plan_of.cache_clear()
    monkeypatch.setattr(rime, "codegen_plan_xla_composite", plan)
    with nn.logical_axis_rules(DEFAULT_RULES), generation.routes() as routes:
        lowered = lowered_for(layer, (x, gate, params), "sm103", placement)
    assert not collectives(lowered.compile())
    calls = kernel_calls(lowered)
    [router_call] = [call for call in calls if call.name == "router"]
    assert router_call.operands == ((3072, 256), (256,)), routes
    assert planned == [router_call.operands]


@RIME_LAUNCHES
@COMPILES_ON_CPU
@pytest.mark.parametrize(("tokens", "capacity"), [(1, None), (32, None), (32, 0.5)])
def test_a_moe_step_reads_its_routers_counts_and_counts_no_slots_again(tokens, capacity):
    """Count once. Only a capped dispatch must search for fresh run boundaries after dropping slots."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import assembled
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.moe import SparseMLP
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import element_type

    layer = SparseMLP(num_experts=128, top_k=8, hidden_features=64, out_features=256, dtype=jnp.bfloat16,
                      capacity_factor=capacity)
    x = jax.ShapeDtypeStruct((1, tokens, 256), jnp.bfloat16)
    variables = jax.eval_shape(lambda x: layer.init(jax.random.key(0), x), x)

    def step(variables, x):
        with generation.chosen(router="rime"):
            return layer.apply(variables, x)

    lowered = lowered_for(step, (variables, x), "sm90")
    router, = [call for call in kernel_calls(lowered) if call.name == "router"]
    assert any(shape == (128,) for shape, _ in router.signature[1]) == (capacity is None)
    compiled = lowered.compile()
    assert any("router" in binary.kernel for binary in assembled.binaries(compiled))
    # The dispatch is the only reader of the histogram. A fresh search of the sorted IDs
    # would leave the router's fourth result dead in the optimized executable.
    module, = hlo.compiled_modules(compiled)
    entry = {op.name: op for op in hlo.instructions(module) if op.entry}
    histograms = {op.name for op in entry.values() if op.opcode == "get-tuple-element"
                  and op.proto.tuple_index == 3 and tuple(op.proto.shape.dimensions) == (128,)
                  and element_type(op.proto.shape) == "s32"
                  and entry[op.operands[0]].custom_call_target == "__rime$kernel"}
    assert any(histograms.intersection(op.operands) for op in entry.values()) == (capacity is None)
