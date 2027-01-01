"""The MoE router's launch (`dew.nn.kernels.router`, row 14176): a router's choice and weights by its form
(`RouterForm`) in one Rime launch (`rime.router`), as `moe.Router` takes it where its selector or a block
names it. Its counts as its dispatch would count them and its ties broken as XLA's top-k breaks them."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import interprets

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


FORMS = {
    "deepseek v3": {"score_function": "sigmoid", "expert_groups": 4, "groups_per_token": 2},
    "deepseek v4": {"score_function": "sqrtsoftplus", "bias_in_weights": True, "expert_groups": 4,
                    "groups_per_token": 2, "group_score": "max", "weight_sum_min": 0.25},
    "kimi k2": {"score_function": "sigmoid"},
    "a.x k2": {"score_function": "sigmoid", "expert_groups": 4, "groups_per_token": 2,
               "excluded_group_score": 0.0},
}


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
