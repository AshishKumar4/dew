"""The prologue pullback's check-1 matrix, a family of the kernels' matrices: a product's prologue pulled back
on the rows' launch, on par with XLA's fusion of the same VJP.

Its cells run generation.CHOICES' `prologue_pullback` (`pulled.PULLED`), its kernel named
(`generation.chosen`, 'pallas'): a mixture's down projection whose rows a gated product forms in its prologue
(`activations.gated_hook`, the up its side), its rows weighed and summed into their tokens
(`combined.Combined`, whose reverse pulls the prologue back apart, `gemm._prologue_cotangents`). Its value and
the gradients of its gate, up, matrices and weights are held to the same site on XLA's pullback ('xla', check
1), the site in float64 the truth. Interpreted off a GPU, as the case's GPU. What it serves is its selector's
(`pulled.PULLED`, as the product's reverse asks it).
"""

import contextlib
import functools

import generation_support
import jax
import jax.numpy as jnp
import numpy as np
from kernel_matrix import AXES, matrix_cell
from reference_error import FEWEST_SEEDS, assert_as_exact

from dew.nn.activations import gated_hook
from dew.nn.kernels import gemm, generation
from dew.nn.kernels.combined import Combined
from dew.nn.kernels.templates.gemm.pulled import PULLED
from dew.nn.kernels.templates.hooks import Hook, Side

CHOICES = frozenset({PULLED.choice})
"""The generation.CHOICES entries the family's cells run (row 184): the pullback selector's."""

KERNELS = {PULLED.choice: frozenset(kernel.name for kernel in PULLED.kernels if not kernel.generic)}
"""The kernels each choice's cells run under test (row 4513), its selector's every kernel but the generic
one each is held to: the rows' launch."""

(KERNEL,) = KERNELS[PULLED.choice]
"""The pullback's kernel each cell holds to XLA's (`pulled.launched`)."""

TOKENS, TOP_K, HIDDEN, WIDTH = 32, 2, 128, 64
"""The tokens a cell routes, the experts each chooses, the product's depth (the gated product's width) and its
width."""

SIZES = (20, 24, 20)
"""Each expert's routed rows, `TOKENS * TOP_K` together."""

INTERPRETED = generation_support.interprets()
"""The launches interpret off a GPU, as the case's GPU."""


def _site(case: dict[str, str], kernel: str):
    """`case`'s down projection with the pullback on `kernel` (interpreted off a GPU as the case's GPU): its
    value and its gate's, up's, matrices' and weights' gradients along `cotangent`, the routes (`order`,
    `table`) as drawn."""
    activation = case["activation"]

    def site(gate, up, down, weights, order, table, cotangent):
        def projected(gate, up, down, weights):
            scales = jax.lax.stop_gradient(weights.ravel()[order])
            prologue = Hook(gated_hook(activation), (Side(up, ("rows", "depth")),))
            return gemm.gemm(gate, down, jnp.asarray(SIZES, jnp.int32), prologue=prologue,
                             out_dtype=gate.dtype, scatter=Combined(order, table, weights, scales))

        # Natively the target in effect stays, a GPU tier part's prepare's among them.
        assumed = (generation.assumed(case["generation"], interpreted=True) if INTERPRETED
                   else contextlib.nullcontext())
        with assumed, generation.chosen(prologue_pullback=kernel):
            out, pull = jax.vjp(projected, gate, up, down, weights)
            return out, pull(cotangent)

    return site


def _drawn(case: dict[str, str]):
    """A draw of `case`'s site by seed, host arrays, which the gate places: its gate and up rows and its
    experts' matrices in the case's dtype, the routes' weights, each slot's token in the experts' order and
    its inverse table, and its output's cotangent."""
    dtype = jnp.dtype(case["dtype"])

    def draw(seed: int):
        rng = np.random.default_rng([17309, seed])
        order = rng.permutation(TOKENS * TOP_K).astype(np.int32)
        table = np.argsort(order, kind="stable").astype(np.int32).reshape(TOKENS, TOP_K)
        gate, up = (rng.standard_normal((TOKENS * TOP_K, HIDDEN)).astype(dtype) for _ in range(2))
        down = (rng.standard_normal((len(SIZES), HIDDEN, WIDTH)) / 8).astype(dtype)
        weights = rng.uniform(0.1, 0.9, (TOKENS, TOP_K)).astype(np.float32)
        return gate, up, down, weights, order, table, rng.standard_normal((TOKENS, WIDTH)).astype(dtype)

    return draw


@functools.cache
def _taken(case: tuple[tuple[str, str], ...]) -> bool:
    """Whether the pullback's selector gives `case`'s site the kernel, named as the cell names it, traced
    (`jax.eval_shape`)."""
    named = dict(case)
    with generation.routes() as found:
        jax.eval_shape(_site(named, KERNEL), *_drawn(named)(0))
    return (PULLED.choice, KERNEL) in {(route.choice, route.kernel) for route in found}


def supported(case: dict[str, str]) -> bool:
    """Whether the pullback's selector serves `case` on its GPU (`_taken`)."""
    return _taken(tuple(case.items()))


CASES = (
    ('sm90', 'swiglu', 'bfloat16'),
    ('sm90', 'geglu', 'float32'),
    ('sm80', 'swiglu', 'float32'),
    ('sm80', 'geglu', 'bfloat16'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the selector serves
(the matrices' covering of the family, regenerated where the axes or the selector's support change)."""


@matrix_cell("prologue_pullback", CASES)
def a_prologue_pullback_is_on_par(case: tuple[str, ...]) -> None:
    """`case`'s pullback on the rows' launch, on par with XLA's (check 1, the site in float64 the truth): its
    value and its operands' gradients; its route, read from one draw's trace, the launch's."""
    named = dict(zip(AXES["prologue_pullback"], case, strict=True))
    draw = _drawn(named)
    with generation.routes() as found:
        jax.eval_shape(_site(named, KERNEL), *draw(0))
    assert {route.kernel for route in found if route.choice == PULLED.choice} == {KERNEL}, found
    assert_as_exact(_site(named, KERNEL), _site(named, "xla"), draw, "-".join(case), seeds=FEWEST_SEEDS)
