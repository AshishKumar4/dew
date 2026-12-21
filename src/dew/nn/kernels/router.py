"""The MoE router's choice and weights in one Mosaic GPU launch a layer (`ROUTER`): a token's gate logits,
XLA's float32 product (`dew.nn.moe.Router.logits`), through the experts' softmax (`moe.expert_softmax`: the
largest logit off, each exponential over their sum), its `top_k` on the
scores, ties going to the lower expert as `lax.top_k` takes them, and the chosen experts' weights: their
logits' own softmax (`moe.renormalized_softmax`), or their scores as they are where the router does not
renormalize. XLA's router spent 13 launches a layer on these at an MoE decode step (row 14176: the softmax's
sum and its division, the gather, the top-k's sort and slice), 27.4% of an MoE B1 decode step's
glue.

A warpgroup a token row on the shared row template (`templates.rows.map_rows`), the experts spread over its
threads, a row of experts not a whole number of warpgroups' padded with -inf logits, which score zero after
every expert: the largest logit, each choice and the exponentials' sum the warpgroup's reductions
(`Row.argmax`, `Row.sum`, a tree as XLA's reduction adds). Differentiated as XLA's router is, at the kernel's
own choices: the scores' and the chosen weights' a softmax's (`categorical.probabilities`), whatever order
asks.
"""

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn import categorical
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind

from . import generation
from .generation import INHERENT, Choice
from .selection import Kernel, Op, Requirement

ROUTER_ROWS = 5
"""The rows of a row's experts a router program holds at once (`_launch`): their logits, their scores, the
scores still open, their indices and their counts."""

SLOT_ROWS = 3
"""The rows of a row's slots it holds beside them: the chosen experts, their weights and the slots'
indices."""


def slots(top_k: int) -> int:
    """The slots a row's chosen experts and weights are written in, the first `top_k` read: `top_k` padded to
    a warpgroup's threads (`rows.padded`), one a thread a row of them."""
    from .templates import rows

    return rows.padded(top_k)


def fits(case: "RouterCase") -> bool:
    """Whether a router program's threads hold its experts' rows (`ROUTER_ROWS`) and its slots' (`SLOT_ROWS`,
    as rows of its experts' width) in their registers (`rows.holds`): 2048 experts at sixteen a thread and
    4096 at 32 compile unspilled on an H100."""
    from .templates import rows

    experts = rows.padded(case.experts)
    return rows.holds(experts, ROUTER_ROWS + -(-SLOT_ROWS * slots(case.top_k) // experts))


@dataclasses.dataclass(frozen=True)
class RouterCase:
    """A router as the router selector reads it (`ROUTER`): whether each shard sees complete rows (`whole`),
    whether it chooses as a softmax's top-k over its own scores and weighs them as they are or renormalized
    over the chosen (`plain`), its `experts`, its `top_k` and its logits' `dtype`."""

    whole: bool
    plain: bool
    experts: int
    top_k: int
    dtype: np.dtype


def placed() -> bool:
    """Whether a Mosaic GPU bundle claims the device a row kernel runs on (`mainloop.family_of`): the
    router's, a top-k mask's (`dew.nn.sparse_selection.TOP_K`)."""
    from .templates.recurrence import mainloop

    return mainloop.family_of(jnp.float32) is not None


SUPPORTS: tuple[Requirement[RouterCase], ...] = (
    Requirement('capability', lambda case: placed(),
                "no GPU a Mosaic GPU bundle claims (`mainloop.family_of`): off one the kernel interprets, as "
                "the CPU suite runs it where a call names it", row=INHERENT, kind='measured'),
    Requirement('placement', lambda case: case.whole,
                "the router needs a complete row of expert scores on each device", row='ledger 1306'),
    Requirement('routing', lambda case: case.plain,
                "the router chooses or weighs otherwise than a softmax's top-k over its own scores (a "
                "balancing bias, expert groups, a hash table, routing blocks, a weight floor, replayed "
                "choices, sigmoid scores)", row=INHERENT),
    Requirement('dtype', lambda case: case.dtype == np.dtype(np.float32),
                lambda case: f"{case.dtype} logits; the kernel reads the router's float32", row=INHERENT),
    Requirement('experts', fits,
                lambda case: f"{case.experts} experts and top-{case.top_k}; the kernel holds a row's experts "
                             "and slots in its threads' registers, which hold fewer", row=INHERENT),
)
"""What the kernel needs of a router: a GPU it compiles for, whole rows, the softmax router's arithmetic,
float32 logits, and the experts and choices it holds."""

ROUTER: Op[RouterCase] = Op(Choice.ROUTER, (Kernel('fused', SUPPORTS), Kernel('xla', (), generic=True)),
                            lambda case: 'fused' if generation.backend() == 'gpu' else 'xla')
"""The router selector: the kernel on a GPU where its requirements hold, else XLA's router."""


def routed(logits: jax.Array, *, top_k: int, normalized: bool,
           counted: bool = False) -> tuple[jax.Array, ...]:
    """A softmax router's choice over its gate `logits` `[..., E]` float32 on the kernel: the chosen experts'
    weights `[..., top_k]`, their logits' softmax where `normalized`, else their scores, the experts
    `[..., top_k]` int32, best first, and every expert's score `[..., E]`, as XLA's router gives them
    (`moe.Router`, its generic route); with `counted`, of one token row alone, also each expert's count of
    the row's chosen slots `[E]` int32, written in the same launch, which a dispatch whose slots are these
    choices reads as its group sizes (`moe.expert_dispatch`'s `sizes`, row 14176)."""
    *leading, experts = logits.shape
    if counted and math.prod(leading) != 1:
        raise ValueError(f"the router counts one token row's choices, and these logits hold "
                         f"{math.prod(leading)} rows")
    weights, indices, scores, *counts = _differentiated(top_k, normalized, counted)(
        logits.reshape(-1, experts))
    held = [weights.reshape(*leading, top_k), indices.reshape(*leading, top_k),
            scores.reshape(*leading, experts)]
    return tuple(held + counts)


@functools.cache
def _differentiated(top_k: int, normalized: bool, counted: bool = False):
    """`_launch` over `[T, E]` logits, its outputs cut to `top_k` and the experts, with the tangent XLA's
    router takes, read from the kernel's own outputs, so a step's forward runs the kernel alone: the scores'
    softmax tangent and the chosen weights' (`categorical.probabilities`), of the chosen logits'
    directions where they renormalize, else the chosen scores' tangents; the experts' integers none, and
    with `counted` their counts' none. The rule reads its outputs through itself, so a second order meets it
    again."""
    def value(logits):
        return _launch(logits, top_k, normalized, counted)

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


def _launch(logits: jax.Array, top_k: int, normalized: bool, counted: bool = False):
    """Emit the `rime.router` StableHLO composite over `[T, E]` float32 `logits`."""
    from dew._rime import composites

    if counted and logits.shape[0] != 1:
        raise ValueError(f"the router counts one token row's choices, not {logits.shape[0]} rows'")
    accurate = generation.numerics().forms == "accurate"
    return composites.router(logits, top_k=top_k, renormalize=normalized, emit_counts=counted,
                             accurate=accurate)
