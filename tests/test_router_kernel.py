"""The MoE router's fused kernel (`dew.nn.kernels.router`, row 14176): a softmax router's choice and weights
in one Mosaic GPU launch, as `moe.Router` takes it where its selector or a block names it. Its routing on
par with XLA's router (the matrix's cases, interpreted as their GPUs), its ties broken as XLA's top-k breaks
them, its refusal of a router that chooses or weighs otherwise, and its one launch compiled for an H100 and
an A100 without a spill."""


import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, interprets

from dew.nn.kernels import generation
from dew.nn.kernels.router import ROUTER
from dew.nn.moe import Router

INTERPRETED = interprets()
"""The kernel interprets off a GPU, as an H100."""


S32 = 4
"""XLA's `PrimitiveType` of a signed 32-bit integer, as an HLO shape's `element_type` holds it."""


COUNTED = {"normalized, ties": (8, 3, True, [0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 0.0, 0.0]),
           "scored, 60 padded": (60, 8, False, list(np.random.default_rng(14176).standard_normal(60))),
           "nan row": (60, 2, True, [np.inf] + [0.0] * 59)}
"""One token's gate logits over its experts, its top-k and whether it renormalizes: ties among the best, a
row padded past its 60 experts to a warpgroup, and a row of NaN scores."""


@pytest.mark.parametrize(("experts", "top_k", "normalized", "logits"), COUNTED.values(), ids=COUNTED)
def test_a_fused_router_counts_one_rows_slots_as_its_dispatch_would(experts, top_k, normalized, logits):
    """One token row's fused router, asked to count (`counted`), writes each expert's count of the row's
    chosen slots in its launch, the sizes the dispatch counts of those slots (`jnp.bincount`, which a
    dispatch sorting them where they are no longer runs: row 14176), a padded expert none; its choice and
    weights as it gives them uncounted."""
    module = Router(num_experts=experts, in_features=1, top_k=top_k, normalize_weights=normalized)
    variables = {"params": {"kernel": jnp.asarray([logits], jnp.float32)}}
    x = jnp.ones((1, 1), jnp.float32)
    assumed = generation.assumed("sm90", interpreted=True) if INTERPRETED else contextlib.nullcontext()
    with assumed, generation.chosen(router="fused"), generation.routes() as found:
        weights, indices, sizes = module.apply(variables, x, method=Router.counted)
        plain_weights, plain_indices = module.apply(variables, x)
    assert (ROUTER.choice, "fused") in {(route.choice, route.kernel) for route in found}
    assert sizes is not None and sizes.dtype == jnp.int32 and sizes.shape == (experts,)
    np.testing.assert_array_equal(sizes, np.bincount(np.ravel(indices), minlength=experts)[:experts])
    np.testing.assert_array_equal(indices, plain_indices)
    np.testing.assert_array_equal(weights, plain_weights)


def test_a_router_counts_no_slots_of_several_rows_or_off_its_fused_launch():
    """A router asked to count over several token rows, or on XLA's route, hands no counts on (None): its
    dispatch counts its slots itself, as before (no [T, E] counts of rows); the fused kernel itself refuses
    a count of several rows."""
    from dew.nn.kernels.router import routed as fused

    module = Router(num_experts=8, in_features=4, top_k=2)
    x = jnp.asarray(np.random.default_rng(14177).standard_normal((3, 4)), jnp.float32)
    variables = module.init(jax.random.key(0), x)
    def assumed():
        return generation.assumed("sm90", interpreted=True) if INTERPRETED else contextlib.nullcontext()

    for kernel, rows in (("fused", x), ("xla", x[:1])):
        with assumed(), generation.chosen(router=kernel):
            *_, sizes = module.apply(variables, rows, method=Router.counted)
        assert sizes is None, kernel
    with assumed(), pytest.raises(ValueError):
        fused(jnp.zeros((3, 8), jnp.float32), top_k=2, normalized=True, counted=True)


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


@COMPILES_ON_CPU
def test_a_b1_moe_step_reads_its_routers_counts_and_counts_no_slots_again():
    """An MoE layer's one-token decode step compiled for a compile-only H100 (`kernel_compile.lowered_for`),
    its router fused: the dispatch's group sizes are the router's counts (row 14176), so the step's
    optimized module scatters no histogram of the slots (the `bincount` the dispatch ran, a scatter-add
    fusion a layer), and the router's own launch is its one."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import assembled
    from dew.nn.moe import SparseMLP

    layer = SparseMLP(num_experts=128, top_k=8, hidden_features=64, out_features=256, dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((1, 1, 256), jnp.bfloat16)
    variables = jax.eval_shape(lambda x: layer.init(jax.random.key(0), x), x)

    def step(variables, x):
        with generation.chosen(router="fused"):
            return layer.apply(variables, x)

    from dew.telemetry import hlo

    compiled = lowered_for(step, (variables, x), "sm90").compile()
    # Each scatter of the optimized module into an [experts] int32 array: a histogram of the slots.
    histograms = [op.name for module in compiled.runtime_executable().hlo_modules()
                  for op in hlo.instructions(module) if op.opcode == "scatter"
                  and tuple(op.proto.shape.dimensions) == (128,) and op.proto.shape.element_type == S32]
    assert not histograms, histograms
    assert any("router" in binary.kernel for binary in assembled.binaries(compiled))


@COMPILES_ON_CPU
def test_a_router_of_4096_experts_compiles_for_an_h100_unspilled():
    """A router over 4096 experts, 32 a thread, and its top-8 (`router.fits`: its experts' rows and its slots'
    within a thread's registers) compiled for a compile-only H100 is the fused launch, spilling nothing; at
    8192 experts Mosaic refuses (`not router.fits`) while streaming Rime still compiles unspilled."""
    from kernel_compile import lowered_for

    from dew._rime import composites
    from dew.nn.kernels import router, selection
    from dew.nn.kernels.templates import assembled

    def case(experts):
        return router.RouterCase(whole=True, plain=True, experts=experts, top_k=8, dtype=np.dtype(np.float32))

    def routed(logits):
        return router.routed(logits, top_k=8, normalized=True)

    with generation.assumed("sm90"):
        chosen = [selection.select(ROUTER, case(experts)).kernel for experts in (4096, 8192)]
        with generation.chosen(router="fused"):
            named = selection.select(ROUTER, case(4096)).kernel
    want_default = "rime" if composites.rime_composites_supported() else "fused"
    want_wide = "rime" if composites.rime_composites_supported() else "xla"
    assert chosen == [want_default, want_wide], chosen
    assert named == "fused" and not router.fits(case(8192)), named
    widths = (4096, 8192) if want_wide == "rime" else (4096,)
    for experts in widths:
        compiled = lowered_for(routed, (jax.ShapeDtypeStruct((4, experts), jnp.float32),), "sm90").compile()
        found = [binary for binary in assembled.binaries(compiled) if "router" in binary.kernel]
        assert found and all(binary.spills == 0 for binary in found), (experts, found)
