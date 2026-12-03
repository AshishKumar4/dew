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
import router_matrix
from generation_support import COMPILES_ON_CPU, interprets

from dew.nn.kernels import generation
from dew.nn.kernels.router import ROUTER
from dew.nn.kernels.selection import KernelRefused
from dew.nn.moe import Router

INTERPRETED = interprets()
"""The kernel interprets off a GPU, as an H100."""


@pytest.mark.parametrize("case", router_matrix.CASES, ids="-".join)
def test_a_routers_choice_on_the_fused_kernel_is_on_par_with_xlas(case):
    """`router_matrix.on_par` with each case interpreted as its GPU: a decode step's gates, scores and the
    gradients of the router's kernel and its input on the kernel, on par with XLA's router from float64."""
    router_matrix.on_par(case)


def routed(module: Router, variables, x, kernel: str):
    """`module`'s weights and experts for `x` with the router choice named `kernel`, interpreted off a GPU as
    an H100, and the routes the call took."""
    assumed = generation.assumed("sm90", interpreted=True) if INTERPRETED else contextlib.nullcontext()
    with assumed, generation.chosen(router=kernel), generation.routes() as found:
        weights, indices = module.apply(variables, x)
    return np.asarray(weights), np.asarray(indices), {(route.choice, route.kernel) for route in found}


TIES = {
    "among equal best logits": (8, 3, [0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 0.0, 0.0], [1, 2, 4]),
    "among every expert": (128, 8, [0.25] * 128, list(range(8))),
    "among scores past zero": (60, 8, [0.0, 0.0, 0.0] + [-1e4] * 57, list(range(8))),
}
"""Logits of one token over its experts, its top-k and the experts XLA's top-k gives it, lower first among
equals: three equal best logits; every expert tied; and three experts holding every score's mass, the others'
underflowing to zero beside the padding the kernel adds past 60 experts, which scores zero too."""


@pytest.mark.parametrize("normalized", [True, False], ids=["normalized", "scored"])
@pytest.mark.parametrize(("experts", "top_k", "logits", "expected"), TIES.values(), ids=TIES)
def test_tied_experts_go_to_the_lower_one_as_xlas_top_k_takes_them(experts, top_k, logits, expected,
                                                                   normalized):
    """A token whose experts tie is routed by the fused kernel to the lower experts first, as XLA's router
    (`lax.top_k`) routes it, the padding past a row's experts never among them."""
    module = Router(num_experts=experts, in_features=1, top_k=top_k, normalize_weights=normalized)
    # One feature of one: the token's logits are the kernel's row as given.
    variables = {"params": {"kernel": jnp.asarray([logits], jnp.float32)}}
    x = jnp.ones((1, 1), jnp.float32)
    _, fused, taken = routed(module, variables, x, "fused")
    _, plain, _ = routed(module, variables, x, "xla")
    assert (ROUTER.choice, "fused") in taken
    assert fused.tolist() == plain.tolist() == [expected]


@pytest.mark.parametrize("normalized", [True, False], ids=["normalized", "scored"])
def test_a_row_of_nan_scores_routes_to_the_experts_xlas_top_k_takes(normalized):
    """A token whose largest gate logit is infinite scores NaN throughout, the padding past its 60 experts
    too; the fused kernel routes it to the experts XLA's router (`lax.top_k`) gives it, none past its own,
    where every slot took the padding's index and the experts' dispatch dropped the token."""
    module = Router(num_experts=60, in_features=1, top_k=2, normalize_weights=normalized)
    variables = {"params": {"kernel": jnp.asarray([[np.inf] + [0.0] * 59], jnp.float32)}}
    x = jnp.ones((1, 1), jnp.float32)
    _, fused, taken = routed(module, variables, x, "fused")
    _, plain, _ = routed(module, variables, x, "xla")
    assert (ROUTER.choice, "fused") in taken
    assert fused.tolist() == plain.tolist() and fused.max() < 60, (fused, plain)


def test_a_fused_routers_choice_is_captured_as_it_chose():
    """The scores a fused router chooses by are captured as an unfused router's are (`selection_margins`'
    `capturing`, which reads a Router's `selection`): their top-k is the experts it routed each token to, so
    a site's draw holds its margin on either route (train 1536's review: the fused route returned before
    its selection, and a capture found none)."""
    from selection_margins import capturing

    module = Router(num_experts=8, in_features=4, top_k=2)
    x = jnp.asarray(np.random.default_rng(14338).standard_normal((3, 4)), jnp.float32)
    variables = module.init(jax.random.key(0), x)
    for kernel in ("fused", "xla"):
        assumed = generation.assumed("sm90", interpreted=True) if INTERPRETED else contextlib.nullcontext()
        with assumed, generation.chosen(router=kernel), generation.routes() as found:
            (_, indices), held = capturing(module, variables, x)
        assert (ROUTER.choice, kernel) in {(route.choice, route.kernel) for route in found}
        [selection] = held["intermediates"]["selection"]
        chosen = np.sort(np.argsort(-np.asarray(selection), axis=-1)[..., :2], axis=-1)
        np.testing.assert_array_equal(chosen, np.sort(np.asarray(indices), axis=-1), err_msg=kernel)


@pytest.mark.mesh(devices=2)
def test_the_fused_routers_derivative_types_its_experts_as_its_rows_under_a_checked_map():
    """The fused router's forward derivative over token rows a checked map splits between two devices
    (`jax.shard_map(check_vma=True)`, the kernel interpreted off a GPU as an H100): its experts' zero tangent
    is typed as the rows it was chosen for vary, a float0 the map takes, where a host array's float0 varied
    over no axis and JAX refused the derivative."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.kernels.router import routed as fused

    mesh = jax.make_mesh((2,), ("data",), devices=jax.devices()[:2])
    # Placed as the map splits them: an explicit mesh's map takes its operands as they are split.
    logits, direction = (jax.device_put(jax.random.normal(jax.random.key(seed), (4, 128)),
                                        NamedSharding(mesh, PartitionSpec("data")))
                         for seed in (0, 1))

    def chosen(logits):
        with generation.assumed("sm90", interpreted=True) if INTERPRETED else contextlib.nullcontext():
            weights, indices, _ = fused(logits, top_k=2, normalized=True)
        return weights, indices

    rows = PartitionSpec("data")
    split = jax.shard_map(chosen, mesh=mesh, in_specs=rows, out_specs=(rows, rows), check_vma=True)
    with jax.set_mesh(mesh):
        _, (_, experts_tangent) = jax.jvp(split, (logits,), (direction,))
    assert experts_tangent.dtype == jax.dtypes.float0 and experts_tangent.shape == (4, 2)


REFUSED = {
    "a balancing bias": {"expert_bias": True},
    "sigmoid scores": {"score_function": "sigmoid"},
    "expert groups": {"expert_groups": 2},
    "a floor on the renormalization": {"weight_sum_min": 0.5},
}
"""A router's fields, each one changed from a softmax router's, that choose or weigh otherwise than its top-k
over its own scores."""


@pytest.mark.parametrize("changed", REFUSED.values(), ids=REFUSED)
def test_a_router_choosing_otherwise_refuses_the_fused_kernel_it_is_named_onto(changed):
    """A router named onto the fused kernel whose choice or weights are not a softmax's top-k over its own
    scores raises, its first refusal the kernel's routing requirement, where the same router without the
    change takes the kernel."""
    x = jnp.ones((2, 16), jnp.float32)

    def named(**fields):
        module = Router(num_experts=8, in_features=16, top_k=2, **fields)
        return routed(module, module.init(jax.random.key(0), x), x, "fused")[2]

    assert (ROUTER.choice, "fused") in named()
    with pytest.raises(KernelRefused) as refused:
        named(**changed)
    assert refused.value.first.code == "routing"


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm90", "sm80"])
@pytest.mark.parametrize(("experts", "top_k", "normalized"),
                         [(60, 8, True), (128, 8, False), (512, 10, True), (2048, 8, False)],
                         ids=["60 experts padded", "128 scored", "512", "2048 scored"])
def test_a_routers_step_compiles_its_one_fused_launch_without_a_spill(target, experts, top_k, normalized):
    """A router's forward and backward named onto the fused kernel, lowered and compiled for a compile-only
    GPU (`kernel_compile.lowered_for`): the executable carries the kernel's one Mosaic launch
    (`assembled.binaries`), its backward XLA's arithmetic, and the launch spills nothing, from 60 experts
    padded to a warpgroup's 128 to the 2048 it holds, sixteen a thread."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import assembled

    module = Router(num_experts=experts, in_features=64, top_k=top_k, normalize_weights=normalized)

    def step(weight, x, cotangent):
        def weighed(weight, x):
            with generation.chosen(router="fused"):
                return module.apply({"params": {"kernel": weight}}, x)[0]

        weights, pullback = jax.vjp(weighed, weight, x)
        return weights, pullback(cotangent)

    arguments = (jax.ShapeDtypeStruct((64, experts), jnp.float32), jax.ShapeDtypeStruct((8, 64), jnp.float32),
                 jax.ShapeDtypeStruct((8, top_k), jnp.float32))
    found = assembled.binaries(lowered_for(step, arguments, target).compile())
    assert len(found) == 1 and found[0].spills == 0, found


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
