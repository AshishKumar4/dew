"""The MoE routed sums' check-1 matrix, a family of the kernels' matrices: a token's routes gathered into the
experts' order and their rows weighed and summed back to it, on the rows' launches on par with XLA's.

Its cells run generation.CHOICES' `routed_sum` (`moe.ROUTED`), its kernel named (`generation.chosen`,
'pallas'): `moe._routes`, each slot's token row in the experts' order, whose reverse sums a token's routes'
cotangents (`rows.gather_sum`); or `moe._combined_routes`, each token's routes' rows weighed and summed
(`rows.gather_sum` weighted), whose weights' reverse dots each route's row with its token's cotangent
(`rows.gather_dot`). Each site's value and its operands' gradients are held to the same site on XLA's
('xla', check 1), the site in float64 the truth. Interpreted off a GPU, as the case's GPU. What it serves is
its selector's (`moe.ROUTED`, as the dispatch asks it).
"""

import contextlib
import functools

import generation_support
import jax
import jax.numpy as jnp
import numpy as np
from kernel_matrix import AXES, matrix_cell
from reference_error import FEWEST_SEEDS, assert_as_exact

from dew.nn import moe
from dew.nn.kernels import generation

CHOICES = frozenset({moe.ROUTED.choice})
"""The generation.CHOICES entries the family's cells run (row 184): the routed sums' selector's."""

KERNELS = {moe.ROUTED.choice: frozenset(kernel.name for kernel in moe.ROUTED.kernels if not kernel.generic)}
"""The kernels each choice's cells run under test (row 4513), its selector's every kernel but the generic
one each is held to: the rows' launches."""

(KERNEL,) = KERNELS[moe.ROUTED.choice]
"""The routed sums' kernel each cell holds to XLA's (`rows.gather_sum`, `rows.gather_dot`)."""

TOKENS = 96
"""The tokens a cell routes."""

FEATURES = 128
"""The width of the rows a cell routes."""

EXPERTS = 16
"""The experts a cell's tokens route among."""

INTERPRETED = generation_support.interprets()
"""The launches interpret off a GPU, as the case's GPU."""


def _site(case: dict[str, str], kernel: str):
    """`case`'s routed sum on `kernel` (interpreted off a GPU as the case's GPU): its value and its float
    operands' gradients along `cotangent`, the routes (`order`, `inverse`) as drawn."""
    def taken(function):
        # Natively the target in effect stays, a GPU tier part's prepare's among them.
        assumed = (generation.assumed(case["generation"], interpreted=True) if INTERPRETED
                   else contextlib.nullcontext())
        with assumed, generation.chosen(routed_sum=kernel):
            return function()

    if case["site"] == "routes":
        def routes(tokens, order, inverse, cotangent):
            out, pull = taken(lambda: jax.vjp(lambda tokens: moe._routes(tokens, order, inverse), tokens))
            return out, taken(lambda: pull(cotangent))

        return routes

    def combine(projected, weights, order, inverse, cotangent):
        out, pull = taken(lambda: jax.vjp(
            lambda projected, weights: moe._combined_routes(projected, weights, order, inverse),
            projected, weights))
        return out, taken(lambda: pull(cotangent))

    return combine


def _drawn(case: dict[str, str]):
    """A draw of `case`'s site by seed, host arrays, which the gate places (a GPU tier part's prepare holds a
    compile-only default device, which runs nothing): its rows in the case's dtype (a token's, or each
    route's in the experts' order), the routes' weights where it combines them, each token's `top_k` distinct
    experts sorted stably into the experts' order (`moe.expert_order`'s) and its inverse, and its output's
    cotangent."""
    top_k, dtype = int(case["top_k"]), jnp.dtype(case["dtype"])

    def draw(seed: int):
        rng = np.random.default_rng([16852, seed])
        chosen = np.stack([rng.choice(EXPERTS, top_k, replace=False) for _ in range(TOKENS)])
        order = np.argsort(chosen.ravel(), kind="stable").astype(np.int32)
        inverse = np.argsort(order, kind="stable").astype(np.int32)
        slots = TOKENS * top_k

        def rows(count: int) -> np.ndarray:
            return rng.standard_normal((count, FEATURES)).astype(dtype)

        if case["site"] == "routes":
            return rows(TOKENS), order, inverse, rows(slots)
        weights = rng.uniform(0.1, 0.9, (TOKENS, top_k)).astype(np.float32)
        return rows(slots), weights, order, inverse, rows(TOKENS)

    return draw


@functools.cache
def _taken(case: tuple[tuple[str, str], ...]) -> bool:
    """Whether the routed sums' selector gives `case`'s site the kernel, named as the cell names it, traced
    (`jax.eval_shape`)."""
    named = dict(case)
    with generation.routes() as found:
        jax.eval_shape(_site(named, KERNEL), *_drawn(named)(0))
    return (moe.ROUTED.choice, KERNEL) in {(route.choice, route.kernel) for route in found}


def supported(case: dict[str, str]) -> bool:
    """Whether the routed sums' selector serves `case` on its GPU (`_taken`)."""
    return _taken(tuple(case.items()))


CASES = (
    ('sm90', 'routes', 'bfloat16', '2'),
    ('sm90', 'combine', 'float32', '8'),
    ('sm80', 'routes', 'float32', '8'),
    ('sm80', 'combine', 'bfloat16', '8'),
    ('sm80', 'combine', 'float32', '2'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the selector serves
(the matrices' covering of the family, regenerated where the axes or the selector's support change)."""


@matrix_cell("routed_sum", CASES)
def a_routed_sum_is_on_par(case: tuple[str, ...]) -> None:
    """`on_par` of a GPU's case."""
    on_par(case)


def on_par(case: tuple[str, ...]) -> None:
    """`case`'s routed sum on the rows' launches, on par with XLA's (check 1, the site in float64 the truth):
    its value and its operands' gradients; its routes, read from one draw's trace, the launches'."""
    named = dict(zip(AXES["routed_sum"], case, strict=True))
    draw = _drawn(named)
    with generation.routes() as found:
        jax.eval_shape(_site(named, KERNEL), *draw(0))
    assert {route.kernel for route in found if route.choice == moe.ROUTED.choice} == {KERNEL}, found
    assert_as_exact(_site(named, KERNEL), _site(named, "xla"), draw, "-".join(case), seeds=FEWEST_SEEDS)
