"""The MoE router's launch (`dew.nn.kernels.router`, row 14176): a router's choice and weights by its form
(`RouterForm`) in one Rime launch (`rime.router`), as `moe.Router` takes it where its selector or a block
names it. Its counts as its dispatch would count them and its ties broken as XLA's top-k breaks them."""


import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, RIME_LAUNCHES, interprets

from dew.nn.kernels import generation
from dew.nn.kernels.router import ROUTER, RouterForm
from dew.nn.moe import Router

INTERPRETED = interprets()
"""Off a GPU the launch's composite runs its own arithmetic, as an H100's would."""


S32 = 4
"""XLA's `PrimitiveType` of a signed 32-bit integer, as an HLO shape's `element_type` holds it."""


COUNTED = {"normalized, ties": (8, 3, True, [0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 0.0, 0.0]),
           "scored, 60 experts": (60, 8, False, list(np.random.default_rng(14176).standard_normal(60))),
           "nan row": (60, 2, True, [np.inf] + [0.0] * 59)}
"""One token's gate logits over its experts, its top-k and whether it renormalizes: ties among the best, a
row of 60 experts, and a row of NaN scores."""


@RIME_LAUNCHES
@pytest.mark.parametrize(("experts", "top_k", "normalized", "logits"), COUNTED.values(), ids=COUNTED)
def test_a_routers_launch_counts_one_rows_slots_as_its_dispatch_would(experts, top_k, normalized, logits):
    """One token row's router launch, asked to count (`counted`), writes each expert's count of the row's
    chosen slots in its launch, the sizes the dispatch counts of those slots (`jnp.bincount`, which a
    dispatch sorting them where they are no longer runs: row 14176); its choice and weights as it gives them
    uncounted."""
    module = Router(num_experts=experts, in_features=1, top_k=top_k, normalize_weights=normalized)
    variables = {"params": {"kernel": jnp.asarray([logits], jnp.float32)}}
    x = jnp.ones((1, 1), jnp.float32)
    assumed = generation.assumed("sm90") if INTERPRETED else contextlib.nullcontext()
    with assumed, generation.chosen(router="rime"), generation.routes() as found:
        weights, indices, sizes = module.apply(variables, x, method=Router.counted)
        plain_weights, plain_indices = module.apply(variables, x)
    assert (ROUTER.choice, "rime") in {(route.choice, route.kernel) for route in found}
    assert sizes is not None and sizes.dtype == jnp.int32 and sizes.shape == (experts,)
    np.testing.assert_array_equal(sizes, np.bincount(np.ravel(indices), minlength=experts)[:experts])
    np.testing.assert_array_equal(indices, plain_indices)
    np.testing.assert_array_equal(weights, plain_weights)


@RIME_LAUNCHES
def test_a_router_counts_no_slots_of_several_rows_or_off_its_launch():
    """A router asked to count over several token rows, or on XLA's route, hands no counts on (None): its
    dispatch counts its slots itself, as before (no [T, E] counts of rows); the launch itself refuses a count
    of several rows."""
    from dew.nn.kernels.router import routed as launched

    module = Router(num_experts=8, in_features=4, top_k=2)
    x = jnp.asarray(np.random.default_rng(14177).standard_normal((3, 4)), jnp.float32)
    variables = module.init(jax.random.key(0), x)
    def assumed():
        return generation.assumed("sm90") if INTERPRETED else contextlib.nullcontext()

    for kernel, rows in (("rime", x), ("xla", x[:1])):
        with assumed(), generation.chosen(router=kernel):
            *_, sizes = module.apply(variables, rows, method=Router.counted)
        assert sizes is None, kernel
    with assumed(), pytest.raises(ValueError):
        launched(jnp.zeros((3, 8), jnp.float32), form=RouterForm(2), counted=True)


FORMS = {
    "deepseek v3": {"score_function": "sigmoid", "expert_groups": 4, "groups_per_token": 2},
    "deepseek v4": {"score_function": "sqrtsoftplus", "bias_in_weights": True, "expert_groups": 4,
                    "groups_per_token": 2, "group_score": "max", "weight_sum_min": 0.25},
    "kimi k2": {"score_function": "sigmoid"},
    "a.x k2": {"score_function": "sigmoid", "expert_groups": 4, "groups_per_token": 2,
               "excluded_group_score": 0.0},
}
"""Routers of the forms Rime's launch takes beside a softmax's top-k (`RouterForm`): DeepSeek V3's sigmoid
chosen on its balancing bias inside its best two of four groups by their best two experts, V4's
sqrt-softplus weighed by its bias too, its groups by their best expert and a floor on its weights' sum, Kimi
K2's biased sigmoid ungrouped, and A.X K2's excluded groups' experts scored zero."""


@RIME_LAUNCHES
@pytest.mark.parametrize("form", list(FORMS))
def test_a_router_of_each_form_takes_rimes_launch_as_its_xla_route_routes(form):
    """A router of each form (`FORMS`) takes Rime's launch (`rime.router`), each having taken XLA's launches
    a layer for its scores, bias, groups, top-k and weights, its choices and weights its XLA route's: its
    balancing bias handed to the launch beside its logits, its form's attributes stated to it."""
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
        with (generation.assumed("sm90") if INTERPRETED else contextlib.nullcontext(),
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
def test_an_expert_gate_and_indexer_keep_complete_token_rows_on_each_device():
    """FSDP training geometry. Only the 2 local sequences enter each device's launches."""
    from flax import linen as nn
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for
    from sharded import collectives

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.qsa import QSA, QSAIndexer

    router = Router(num_experts=256, in_features=2048, top_k=8, normalize_weights=True)
    indexer = QSAIndexer(QSA(4, 128, 2048, 4), dtype=jnp.bfloat16)

    def heads(module, x):
        query, key = module(x)
        return query, module.pooled(key)

    def layer(x, gate, params):
        return router.apply(gate, x), indexer.apply(params, x, method=heads)

    x = jax.ShapeDtypeStruct((16, 1536, 2048), jnp.bfloat16)
    key = jax.random.key(0)
    gate = jax.eval_shape(router.init, key, x)
    params = jax.eval_shape(lambda x: indexer.init(key, x, method=heads), x)
    placement = Expected((("fsdp", 8),), (PartitionSpec("fsdp"), None, None), frozenset())
    with nn.logical_axis_rules(DEFAULT_RULES), generation.routes() as routes:
        lowered = lowered_for(layer, (x, gate, params), "sm103", placement)
    assert not collectives(lowered.compile())
    calls = kernel_calls(lowered)
    assert any(call.name == "router" and (3072, 256) in call.operands for call in calls), routes


@RIME_LAUNCHES
@COMPILES_ON_CPU
def test_a_b1_moe_step_reads_its_routers_counts_and_counts_no_slots_again():
    """An MoE layer's one-token decode step compiled for a compile-only H100 (`kernel_compile.lowered_for`),
    its router Rime's launch: the dispatch's group sizes are the router's counts (row 14176), so the step's
    optimized module scatters no histogram of the slots (the `bincount` the dispatch ran, a scatter-add
    fusion a layer), and the router's own launch is its one."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import assembled
    from dew.nn.moe import SparseMLP

    layer = SparseMLP(num_experts=128, top_k=8, hidden_features=64, out_features=256, dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((1, 1, 256), jnp.bfloat16)
    variables = jax.eval_shape(lambda x: layer.init(jax.random.key(0), x), x)

    def step(variables, x):
        with generation.chosen(router="rime"):
            return layer.apply(variables, x)

    from dew.telemetry import hlo

    compiled = lowered_for(step, (variables, x), "sm90").compile()
    # Each scatter of the optimized module into an [experts] int32 array: a histogram of the slots.
    histograms = [op.name for module in compiled.runtime_executable().hlo_modules()
                  for op in hlo.instructions(module) if op.opcode == "scatter"
                  and tuple(op.proto.shape.dimensions) == (128,) and op.proto.shape.element_type == S32]
    assert not histograms, histograms
    assert any("router" in binary.kernel for binary in assembled.binaries(compiled))
