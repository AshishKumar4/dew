"""The MoE router's choice and weights in one Mosaic GPU launch a layer (`ROUTER`): a token's gate logits,
XLA's float32 product (`dew.nn.moe.Router.logits`), through the experts' softmax (`moe.expert_softmax`: the
largest logit off, each exponential over their sum rounded once, divided by IEEE division), its `top_k` on the
scores, ties going to the lower expert as `lax.top_k` takes them, and the chosen experts' renormalized softmax
(`moe.renormalized_softmax`), scaled. XLA's router spent 13 launches a layer on these at an MoE decode step
(row 14176: the softmax's compensated sum and fenced divide, the gather, the top-k's sort and slice), 27.4% of
an MoE B1 decode step's glue.

A program a token row, one warpgroup, the experts spread over its threads (`scan.blocked`): the max and each
choice are the warpgroup's reductions; a compensated sum's pairs are added a value at a time from shared
memory, each thread the whole row in order (`_total`), the one sum every thread holds, rounded once as
`precision.compensated_sum`'s is; interpreted, it is that sum. Differentiated through XLA's arithmetic at the
chosen experts (`moe.renormalized_softmax`, `moe.expert_softmax`), whatever order asks.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.derivatives import KernelGlue, contracted, declared_tangent
from dew.nn.precision import compensated_sum, renormalized_sum

from . import generation
from .generation import INHERENT, Choice
from .selection import Kernel, Op, Requirement

LANES = 128
"""A warpgroup's threads, over which a row's experts spread (`scan.THREADS`)."""

WIDEST = 2048
"""The most experts a program holds: sixteen a thread."""

SLOTS = 128
"""The slots a row's chosen experts and weights are written in, the first `top_k` read: one a thread."""


@dataclasses.dataclass(frozen=True)
class RouterCase:
    """A router as the router selector reads it (`ROUTER`): whether the kernel runs here (`placed`), whether
    no mesh axis splits its logits (`whole`), whether it chooses and weighs as a normalized softmax's top-k
    over its own scores (`plain`), its `experts`, its `top_k` and its logits' `dtype`."""

    placed: bool
    whole: bool
    plain: bool
    experts: int
    top_k: int
    dtype: np.dtype


SUPPORTS: tuple[Requirement[RouterCase], ...] = (
    Requirement('capability', lambda case: case.placed,
                "no GPU a Mosaic GPU bundle claims (`mainloop.family_of`): off one the kernel interprets, as "
                "the CPU suite runs it where a call names it", row=INHERENT, kind='measured'),
    Requirement('placement', lambda case: case.whole,
                "a mesh axis splits the router's logits, and the kernel sees whole rows", row='ledger 1306'),
    Requirement('routing', lambda case: case.plain,
                "the router chooses or weighs otherwise than a normalized softmax's top-k over its own "
                "scores (a balancing bias, expert groups, a hash table, routing blocks, a weight floor, "
                "replayed choices, sigmoid scores)", row=INHERENT),
    Requirement('dtype', lambda case: case.dtype == np.dtype(np.float32),
                lambda case: f"{case.dtype} logits; the kernel reads the router's float32", row=INHERENT),
    Requirement('experts', lambda case: case.experts % LANES == 0 and case.experts <= WIDEST,
                lambda case: f"{case.experts} experts; the kernel spreads whole warpgroups of {LANES}, at "
                             f"most {WIDEST}", row='14176'),
    Requirement('top_k', lambda case: case.top_k <= SLOTS,
                lambda case: f"top-{case.top_k}; the kernel writes {SLOTS} slots a row", row=INHERENT),
)
"""What the kernel needs of a router: a GPU it compiles for, whole rows, the plain softmax router's
arithmetic, float32 logits, and the experts and choices it holds."""

ROUTER: Op[RouterCase] = Op(Choice.ROUTER, (Kernel('fused', SUPPORTS), Kernel('xla', (), generic=True)),
                            lambda case: 'fused' if generation.backend() == 'gpu' else 'xla')
"""The router selector: the kernel on a GPU where its requirements hold, else XLA's router."""


def routed(logits: jax.Array, *, top_k: int, scaling: float) -> tuple[jax.Array, jax.Array, jax.Array]:
    """A plain softmax router's choice over its gate `logits` `[..., E]` float32 on the kernel: the chosen
    experts' weights `[..., top_k]`, renormalized and scaled by `scaling`, the experts `[..., top_k]` int32,
    best first, and every expert's score `[..., E]` (`moe.softmax_routed`'s, its XLA route)."""
    *leading, experts = logits.shape
    weights, indices, scores = _differentiated(top_k, float(scaling))(logits.reshape(-1, experts))
    return (weights.reshape(*leading, top_k), indices.reshape(*leading, top_k),
            scores.reshape(*leading, experts))


@functools.cache
def _differentiated(top_k: int, scaling: float):
    """`_launch` over `[T, E]` logits, its outputs cut to `top_k`, with XLA's tangent at the experts it chose:
    the chosen logits' renormalized softmax and the scores' softmax (`moe.renormalized_softmax`,
    `moe.expert_softmax`), the experts' integers none."""
    def value(logits):
        weights, indices, scores = _launch(logits, top_k, scaling)
        return weights[:, :top_k], indices[:, :top_k], scores

    def tangent(primals, tangents):
        from dew.nn.moe import expert_softmax, renormalized_softmax

        (logits,), (direction,) = primals, tangents
        weights, indices, scores = value(logits)
        _, weights_tangent = jax.jvp(lambda logits: renormalized_softmax(logits, indices) * scaling,
                                     (logits,), (direction,))
        _, scores_tangent = jax.jvp(expert_softmax, (logits,), (direction,))
        return (weights, indices, scores), (weights_tangent, np.zeros(indices.shape, jax.dtypes.float0),
                                            scores_tangent)

    rule = declared_tangent(KernelGlue(), value, tangent)
    return contracted("test_the_fused_router_holds_every_order")(rule)


def _launch(logits: jax.Array, top_k: int, scaling: float):
    """The kernel over `[T, E]` float32 `logits`, a program a row: `(weights, indices, scores)`, the first two
    `[T, SLOTS]` (the first `top_k` slots read), the scores `[T, E]`."""
    from dew.nn.kernels.templates import mosaic, outputs, scan
    from dew.nn.kernels.templates.recurrence import mainloop

    family, interpret = mainloop.issued(jnp.float32)
    rows, experts = logits.shape

    def entry(logits_ref, weights_ref, indices_ref, scores_ref, held):
        row = lax.axis_index("rows")
        x = plgpu.load(logits_ref.at[row], layout=scan.blocked(experts), optimized=False)
        shifted = jnp.exp(x - jnp.max(x))
        scores = shifted / _total(shifted, held, experts, interpret)
        plgpu.store(scores_ref.at[row], scores, optimized=False)
        experts_at = lax.broadcasted_iota(jnp.int32, (experts,), 0)
        slots = lax.broadcasted_iota(jnp.int32, (SLOTS,), 0)
        chosen = jnp.zeros((SLOTS,), jnp.int32)
        chosen_logits = jnp.full((SLOTS,), -jnp.inf, jnp.float32)
        open_scores = scores
        for slot in range(top_k):
            # The best open score, the lowest expert holding it (`lax.top_k`'s order), and its logit.
            best = jnp.max(open_scores)
            expert = jnp.min(jnp.where(open_scores == best, experts_at, experts))
            logit = jnp.max(jnp.where(experts_at == expert, x, -jnp.inf))
            chosen = jnp.where(slots == slot, expert, chosen)
            chosen_logits = jnp.where(slots == slot, logit, chosen_logits)
            open_scores = jnp.where(experts_at == expert, -jnp.inf, open_scores)
        # The chosen logits' softmax (`moe.renormalized_softmax`), the unused slots' exponentials none.
        exponentials = jnp.exp(chosen_logits - jnp.max(chosen_logits))
        weights = exponentials / _total(exponentials, held, top_k, interpret) * scaling
        plgpu.store(weights_ref.at[row], weights, optimized=False)
        plgpu.store(indices_ref.at[row], chosen, optimized=False)

    out_type = (outputs.output(jnp.float32, outputs.axis(logits, 0), SLOTS),
                outputs.output(jnp.int32, outputs.axis(logits, 0), SLOTS),
                outputs.output(jnp.float32, outputs.axis(logits, 0), outputs.axis(logits, 1)))
    launched = mosaic.kernel(entry, out_type=out_type, grid=(rows,), grid_names=("rows",), warpgroups=1,
                             interpret=interpret, family=family.name,
                             compiled=mosaic.compiler_params(reduction_scratch=4 * LANES), name="router",
                             scratch=(plgpu.SMEM((experts,), jnp.float32),))
    return tuple(launched(logits))


def _total(values: jax.Array, held, count: int, interpret: bool) -> jax.Array:
    """The sum of `values`' first `count`, a warpgroup's fp32 `[N]` (`scan.blocked`), rounded once as
    `precision.compensated_sum`'s is: stored to `held` (shared memory) and added a value at a time in order as
    double-float pairs (`precision.renormalized_sum`, the arithmetic a compensated sum's pairs combine by),
    every thread the whole row, so each holds the one sum; the warpgroup meets before the store, which an
    earlier sum's reads precede, and after it. Interpreted, `compensated_sum` itself."""
    from dew.nn.kernels.templates import mosaic

    if interpret:
        return compensated_sum(values[:count], (0,))
    mosaic.synced(interpret)
    held[pl.ds(0, values.shape[0])] = values
    mosaic.synced(interpret)
    zero = jnp.float32(0)

    def added(index, pair):
        return renormalized_sum(pair, (held[index], zero))

    hi, lo = lax.fori_loop(0, count, added, (zero, zero))
    return hi + lo

