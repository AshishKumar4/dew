"""The MoE router's choice and weights in one launch a layer (`ROUTER`), Rime's (`rime.router`): a token's
gate logits, XLA's float32 product (`dew.nn.moe.Router.logits`), through the experts' softmax
(`moe.expert_softmax`: the largest logit off, each exponential over their sum), its `top_k` on the scores,
ties going to the lower expert as `lax.top_k` takes them, and the chosen experts' weights: their logits' own
softmax (`moe.renormalized_softmax`), or their scores as they are where the router does not renormalize.
XLA's router spent 13 launches a layer on these at an MoE decode step (row 14176: the softmax's sum and its
division, the gather, the top-k's sort and slice), 27.4% of an MoE B1 decode step's glue. Differentiated as
XLA's router is, at the kernel's own choices: the scores' and the chosen weights' a softmax's
(`categorical.probabilities`), whatever order asks.
"""

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from dew._rime import composites as _rime_composites, rows_dispatch as _rime_rows
from dew.nn import categorical
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind

from . import generation
from .generation import INHERENT, Choice
from .selection import Kernel, Op, Requirement


@dataclasses.dataclass(frozen=True)
class RouterCase:
    """A router as the router selector reads it (`ROUTER`): whether each shard sees complete rows (`whole`),
    whether it chooses as a softmax's top-k over its own scores and weighs them as they are or renormalized
    over the chosen (`plain`), its `experts`, its `top_k`, its logits' `dtype`, and its launch as Rime's
    planner is asked of it (`launch`, `routed`'s)."""

    whole: bool
    plain: bool
    experts: int
    top_k: int
    dtype: np.dtype
    launch: _rime_composites.Launch | None = dataclasses.field(default=None, compare=False, repr=False)


SUPPORTS: tuple[Requirement[RouterCase], ...] = (
    Requirement('placement', lambda case: case.whole,
                "the router needs a complete row of expert scores on each device", row='ledger 1306'),
    Requirement('routing', lambda case: case.plain,
                "the router chooses or weighs otherwise than a softmax's top-k over its own scores (a "
                "balancing bias, expert groups, a hash table, routing blocks, a weight floor, replayed "
                "choices, sigmoid scores)", row=INHERENT),
    Requirement('dtype', lambda case: case.dtype == np.dtype(np.float32),
                lambda case: f"{case.dtype} logits; the kernel reads the router's float32", row=INHERENT),
    Requirement('choices', lambda case: 0 < case.top_k <= case.experts,
                lambda case: f"top-{case.top_k} of {case.experts} experts chooses none or more than there "
                             "are", row=INHERENT),
)
"""What the kernel needs of a router: whole rows, the softmax router's arithmetic, float32 logits and at most
its experts chosen; Rime's planner the rest (`RouterCase.launch`)."""


RIME_ROUTER = _rime_rows.rime_kernel(SUPPORTS, _rime_rows.launch_declined, "router")

ROUTER: Op[RouterCase] = Op(
    Choice.ROUTER, (RIME_ROUTER, Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if _rime_rows.target_sm() is not None else 'xla')
"""The router selector: Rime's launch on a GPU, else XLA's router; a GPU's call Rime's launch refuses (a
router it does not compute, its planner's, or a jaxlib lowering no Rime composite) XLA's with that refusal on
its route."""


def routed(logits: jax.Array, *, top_k: int, normalized: bool,
           counted: bool = False) -> tuple[jax.Array, ...]:
    """A softmax router's choice over `[..., E]` float32 logits on Rime's launch: `(weights, indices,
    scores)`, the first two `[..., top_k]`, the scores `[..., E]`; with `counted` (one token row), then each
    expert's count of the row's chosen slots `[E]` int32."""
    *leading, experts = logits.shape
    if counted and math.prod(leading) != 1:
        raise ValueError(f"the router counts one token row's choices, and these logits hold "
                         f"{math.prod(leading)} rows")
    flat = logits.reshape(-1, experts)
    weights, indices, scores, *counts = _differentiated(top_k, normalized, counted)(flat)
    held = [weights.reshape(*leading, top_k), indices.reshape(*leading, top_k),
            scores.reshape(*leading, experts)]
    return tuple(held + counts)


@functools.cache
def _differentiated(top_k: int, normalized: bool, counted: bool = False):
    """`rime.router` over `[T, E]` logits with the softmax tangent."""
    def value(logits):
        accurate = generation.numerics().forms == "accurate"
        return _rime_composites.router(
            logits, top_k=top_k, renormalize=normalized, emit_counts=counted, accurate=accurate)

    def meaning(logits, *, value):
        # The kernel's own choices read again: the scores a softmax's at the logits (`categorical`'s, its
        # derivative every softmax's of Dew's), the chosen weights the softmax's of their own logits where
        # they renormalize, else the chosen scores.
        weights, indices, scores, *counts = value
        scored = categorical.probabilities(logits)
        chosen = (categorical.probabilities(jnp.take_along_axis(logits, indices, axis=-1)) if normalized
                  else jnp.take_along_axis(scored, indices, axis=-1))
        # In the kernel's own dtypes: `categorical` widens its logits.
        return (chosen.astype(weights.dtype), indices, scored.astype(scores.dtype), *counts)

    return bind(Statement("test_the_fused_router_holds_every_order", meaning=meaning, reads_value=True),
                Realization(value, kind=KernelGlue()))
