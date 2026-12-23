"""The MoE router's check-1 matrix (tests/kernel_matrix.py): a softmax router's choice and weights over a
decode step's tokens on Rime's launch on par with XLA's router.

Its cells run generation.CHOICES' `router` (`kernels.router.ROUTER`): `moe.Router` as an MoE layer calls it,
its kernel named (`generation.chosen`, 'rime'), its chosen experts weighed by their logits' softmax or by
their scores as they are, scaled. The gates its tokens' experts take (each chosen expert's weight at its place
among the experts, zero elsewhere: what the layer combines its experts by), every expert's score (the
router's sown statistics, which a balance loss reads), the gradients of the router's kernel and its input
and the kernel's gradient's derivative are held to the same router on XLA's ('xla', check 1), the router in
float64 the truth. Off a GPU its composite runs its own arithmetic, as the case's GPU's would. What it
serves is its selector's (`ROUTER`, as the router asks it).
"""

import contextlib
import functools

import generation_support
import jax
import jax.numpy as jnp
import numpy as np
import selection_margins
from kernel_matrix import AXES, matrix_cell
from reference_error import FEWEST_SEEDS, assert_as_exact
from scipy.special import softmax

from dew._rime import composites
from dew.nn.kernels import generation
from dew.nn.kernels.router import ROUTER
from dew.nn.kernels.selection import KernelRefused
from dew.nn.moe import ROUTER_COLLECTION, ROUTER_SCORES, Router

CHOICES = frozenset({ROUTER.choice})
"""The generation.CHOICES entries the family's cells run (row 184): the router selector's."""

KERNELS = {ROUTER.choice: frozenset(kernel.name for kernel in ROUTER.kernels if not kernel.generic)}
"""The kernels each choice's cells run under test (row 4513), its selector's every kernel but the generic
one each is held to: Rime's router."""

KERNEL = "rime"
assert KERNEL in KERNELS[ROUTER.choice]
"""The router's launch each cell holds to XLA's (`kernels.router.routed`)."""

FEATURES = 64
"""The width of the tokens a cell routes."""

TOKENS = (3, 2)
"""A cell's tokens: a decode step's three rows of two tokens each (a speculative step's)."""

SCALING = 2.5
"""The routed scaling factor the chosen weights are multiplied by (DeepSeek's `routed_scaling_factor`)."""

INTERPRETED = generation_support.interprets()
"""Off a GPU the launch's composite runs its own arithmetic, as the case's GPU's would."""


def _router(case: dict[str, str]) -> Router:
    """`case`'s router: its experts, its top-k and its weights' form."""
    return Router(num_experts=int(case["experts"]), in_features=FEATURES, top_k=int(case["top_k"]),
                  normalize_weights=case["weights"] == "normalized", routed_scaling_factor=SCALING)


def _step(case: dict[str, str], kernel: str):
    """`case`'s router on `kernel` (off a GPU, the case's GPU assumed): the gates its tokens' experts
    take, every expert's score, the gradients of its kernel and its input along the gates' and the scores'
    cotangents, and the kernel's gradient's derivative along `direction`."""
    module = _router(case)
    experts = int(case["experts"])

    def routed(weight, x):
        # Natively the target in effect stays, a GPU tier part's prepare's among them; off a GPU the case's
        # GPU's, for which the launch's composite lowers its own arithmetic.
        assumed = generation.assumed(case["generation"]) if INTERPRETED else contextlib.nullcontext()
        with assumed, generation.chosen(router=kernel):
            (weights, indices), sown = module.apply({"params": {"kernel": weight}}, x,
                                                    mutable=[ROUTER_COLLECTION])
        (scores,) = sown[ROUTER_COLLECTION][ROUTER_SCORES]
        gates = jnp.sum(jax.nn.one_hot(indices, experts, dtype=weights.dtype) * weights[..., None], axis=-2)
        return gates, scores

    def step(weight, x, gate_cotangent, score_cotangent, direction):
        (gates, scores), pullback = jax.vjp(routed, weight, x)

        def kernel_gradient(weight):
            return jax.vjp(lambda weight: routed(weight, x), weight)[1]((gate_cotangent, score_cotangent))[0]

        # The kernel's gradient's derivative along `direction`, a second order of the router's.
        second = jax.jvp(kernel_gradient, (weight,), (direction,))[1]
        return gates, scores, pullback((gate_cotangent, score_cotangent)), second

    return step


def _drawn(case: dict[str, str]):
    """A draw of `case`'s router kernel (its logits of unit scale), its tokens, each drawn until its choice
    clears the selection margin every site's draws clear (`selection_margins`: float32's router and the
    float64 truth choose its experts alike, so check 1 charges no expert one arm chose and the other did not
    to arithmetic), the gates' and the scores' cotangents and a direction of the kernel by seed."""
    experts = int(case["experts"])

    top_k = int(case["top_k"])

    def draw(seed: int):
        # Host arrays, which the gate places: a GPU tier part's prepare holds a compile-only default device.
        rng = np.random.default_rng([14176, seed])
        weight = (rng.standard_normal((FEATURES, experts)) / np.sqrt(FEATURES)).astype(np.float32)
        tokens = []
        while len(tokens) < np.prod(TOKENS):
            token = rng.standard_normal(FEATURES).astype(np.float32)
            scores = softmax(token.astype(np.float64) @ weight.astype(np.float64))
            if selection_margins.top_margin(scores, top_k, relative=False) >= selection_margins.MARGIN:
                tokens.append(token)
        drawn = (rng.standard_normal((*TOKENS, experts)), rng.standard_normal((*TOKENS, experts)),
                 rng.standard_normal((FEATURES, experts)))
        return (weight, np.stack(tokens).reshape(*TOKENS, FEATURES),
                *(values.astype(np.float32) for values in drawn))

    return draw


@functools.cache
def _taken(case: tuple[tuple[str, str], ...]) -> bool:
    """Whether the router selector gives `case`'s router the kernel, named as the cell names it, traced
    (`jax.eval_shape`)."""
    named = dict(case)
    with generation.routes() as found:
        try:
            jax.eval_shape(_step(named, KERNEL), *_drawn(named)(0))
        except KernelRefused:
            return False
    return (ROUTER.choice, KERNEL) in {(route.choice, route.kernel) for route in found}


def supported(case: dict[str, str]) -> bool:
    """Whether the router selector serves `case` on its GPU (tests/kernel_matrix.py, `_taken`)."""
    return _taken(tuple(case.items()))


# None where this jaxlib lowers no Rime composite, the launch under test (an aarch64 host's).
CASES = (
    ('sm90', '60', '2', 'normalized'),
    ('sm80', '60', '8', 'scored'),
    ('sm80', '128', '2', 'scored'),
    ('sm90', '128', '8', 'normalized'),
    ('sm90', '512', '2', 'scored'),
    ('sm80', '512', '8', 'normalized'),
    # 8192 experts, a width only Rime's router launch takes (row 19671).
    ('sm90', '8192', '8', 'normalized'),
    ('sm80', '8192', '2', 'scored'),
) if composites.rime_composites_supported() else ()
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the selector serves
(`kernel_matrix.covering("router")`, regenerated where the axes or the selector's support change)."""

SEEDS = {"sm80-60-8-scored": 64, "sm80-128-2-scored": 128, "sm80-512-8-normalized": 32}
"""Check 1's declared seeds of the cells an A100 sized natively, paired by `seeds_for` under
DEW_CHECK1_QUALIFY over the GPU tier's own test: the input gradient's ratio, 384 values a draw, resolves
there only over these (row 14618); every other cell its `FEWEST_SEEDS`."""


@matrix_cell("router", CASES)
def a_routers_choice_is_on_par(case: tuple[str, ...]) -> None:
    """`on_par` of a GPU's case."""
    on_par(case)


def on_par(case: tuple[str, ...]) -> None:
    """`case`'s router over a decode step's tokens on the kernel, on par with XLA's router (check 1, the
    router in float64 the truth): the gates its tokens' experts take, every expert's score, the gradients
    of its kernel and its input, and a second order of the kernel's; its routes, read from one draw's trace,
    the kernel's at the router, and its step lowered to Rime's router launch."""
    from dew.nn.kernels.lowered import kernel_calls

    named = dict(zip(AXES["router"], case, strict=True))
    draw = _drawn(named)
    with generation.routes() as found:
        lowered = jax.jit(_step(named, KERNEL)).lower(*draw(0))
    assert {route.kernel for route in found if route.choice == ROUTER.choice} == {KERNEL}, found
    label = "-".join(case)
    assert "router" in {call.name for call in kernel_calls(lowered) if call.kind == "rime"}, label
    assert_as_exact(_step(named, KERNEL), _step(named, "xla"), draw, label,
                    seeds=SEEDS.get(label, FEWEST_SEEDS))
