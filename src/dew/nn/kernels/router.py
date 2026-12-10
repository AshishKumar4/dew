"""The MoE router's choice and weights in one Mosaic GPU launch a layer (`ROUTER`): a token's gate logits,
XLA's float32 product (`dew.nn.moe.Router.logits`), through the experts' softmax (`moe.expert_softmax`: the
largest logit off, each exponential over their sum rounded once, divided as IEEE divides), its `top_k` on the
scores, ties going to the lower expert as `lax.top_k` takes them, and the chosen experts' weights: their
logits' own softmax (`moe.renormalized_softmax`), or their scores as they are where the router does not
renormalize. XLA's router spent 13 launches a layer on these at an MoE decode step (row 14176: the softmax's
compensated sum and its division, the gather, the top-k's sort and slice), 27.4% of an MoE B1 decode step's
glue.

A program a token row, one warpgroup, the experts spread over its threads (`scan.blocked`), a row of experts
not a whole number of warpgroups' padded with -inf logits, which score zero after every expert: the largest
logit and each choice are the warpgroup's reductions, and a compensated sum's pairs are added a block of the
warpgroup's lanes at a time, then halved down its lanes through shared memory (`_total`), rounded once as
`precision.compensated_sum`'s is; interpreted, it is that sum. Differentiated as XLA's router is, at the
kernel's own outputs: the scores' softmax tangent and the chosen weights' (`recentered`),
whatever order asks.
"""

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.precision import compensated_sum, divided, renormalized_sum

from . import generation
from .generation import INHERENT, Choice
from .selection import Kernel, Op, Requirement

LANES = 128
"""A warpgroup's threads, over which a row's experts spread (`scan.THREADS`)."""

WIDEST = 2048
"""The most experts a program holds in its registers: sixteen a thread."""

SLOTS = 128
"""The slots a row's chosen experts and weights are written in, the first `top_k` read: one a thread."""


@dataclasses.dataclass(frozen=True)
class RouterCase:
    """A router as the router selector reads it (`ROUTER`): whether no mesh axis splits its logits (`whole`),
    whether it chooses as a softmax's top-k over its own scores and weighs them as they are or renormalized
    over the chosen (`plain`), its `experts`, its `top_k` and its logits' `dtype`."""

    whole: bool
    plain: bool
    experts: int
    top_k: int
    dtype: np.dtype


def _placed() -> bool:
    """Whether a Mosaic GPU bundle claims the device the router runs on (`mainloop.family_of`)."""
    from .templates.recurrence import mainloop

    return mainloop.family_of(jnp.float32) is not None


SUPPORTS: tuple[Requirement[RouterCase], ...] = (
    Requirement('capability', lambda case: _placed(),
                "no GPU a Mosaic GPU bundle claims (`mainloop.family_of`): off one the kernel interprets, as "
                "the CPU suite runs it where a call names it", row=INHERENT, kind='measured'),
    Requirement('placement', lambda case: case.whole,
                "a mesh axis splits the router's logits, and the kernel sees whole rows", row='ledger 1306'),
    Requirement('routing', lambda case: case.plain,
                "the router chooses or weighs otherwise than a softmax's top-k over its own scores (a "
                "balancing bias, expert groups, a hash table, routing blocks, a weight floor, replayed "
                "choices, sigmoid scores)", row=INHERENT),
    Requirement('dtype', lambda case: case.dtype == np.dtype(np.float32),
                lambda case: f"{case.dtype} logits; the kernel reads the router's float32", row=INHERENT),
    Requirement('experts', lambda case: case.experts <= WIDEST,
                lambda case: f"{case.experts} experts; the kernel holds a row's in its registers, at most "
                             f"{WIDEST}", row=INHERENT),
    Requirement('top_k', lambda case: case.top_k <= SLOTS,
                lambda case: f"top-{case.top_k}; the kernel writes {SLOTS} slots a row", row=INHERENT),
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
    softmax tangent and the chosen weights' (`recentered`), of the chosen logits'
    directions where they renormalize, else the chosen scores' tangents; the experts' integers none, and
    with `counted` their counts' none. The rule reads its outputs through itself, so a second order meets it
    again."""
    def value(logits):
        weights, indices, scores, *counts = _launch(logits, top_k, normalized, counted)
        return (weights[:, :top_k], indices[:, :top_k], scores[:, :logits.shape[1]],
                *(held[:logits.shape[1]] for held in counts))

    def meaning(logits, *, value):
        # The kernel's own probabilities read again (`recentered`): the scores' a softmax's at the logits, the
        # chosen weights' the softmax's of their own logits where they renormalize, else the chosen scores'.
        weights, indices, scores, *counts = value
        scored = recentered(logits, scores)
        chosen = (recentered(jnp.take_along_axis(logits, indices, axis=-1), weights) if normalized
                  else jnp.take_along_axis(scored, indices, axis=-1))
        return (chosen, indices, scored, *counts)

    return bind(Statement("test_the_fused_router_holds_every_order", meaning=meaning, reads_value=True),
                Realization(value, kind=KernelGlue()))


def recentered(logits: jax.Array, probability: jax.Array) -> jax.Array:
    """A softmax at `logits` whose probabilities are `probability`, read again: `probability`'s own
    renormalization, differentiated in the logits as a softmax is (`p (t - sum p t)`, its higher orders the
    softmax's) from these probabilities rather than recomputed; an entry of no probability, whatever its
    logit (a masked expert's infinite one), none of the derivative's. Each probability multiplies its own
    term before any sum (`p * (e / sum p e)`), so reverse mode forms `p t - p (sum p t)`, each term finite
    where the cotangent is, never `t - sum p t` first (two cotangents near fp32's largest of either sign)."""
    held = probability > 0
    moved = jnp.exp(jnp.where(held, logits - jax.lax.stop_gradient(logits), 0))
    return probability * (moved / jnp.sum(probability * moved, axis=-1, keepdims=True))


def _launch(logits: jax.Array, top_k: int, normalized: bool, counted: bool = False):
    """The kernel over `[T, E]` float32 `logits`, a program a row: `(weights, indices, scores)`, the first two
    `[T, SLOTS]` (the first `top_k` slots read), the scores `[T, E']`, `E'` the experts padded to whole
    warpgroups (the first `E` read); with `counted` (one row, `routed`'s), then each expert's count of the
    row's chosen slots `[E']` int32, a padded expert's none."""
    from dew.nn.kernels.templates import mosaic, outputs, scan
    from dew.nn.kernels.templates.recurrence import mainloop

    family, interpret = mainloop.issued(jnp.float32)
    rows, experts = logits.shape
    width = -(-experts // LANES) * LANES
    if width != experts:
        # A padded expert's -inf logit scores zero, and a tie goes to the lower expert, so none is chosen.
        logits = jnp.pad(logits, ((0, 0), (0, width - experts)), constant_values=-jnp.inf)
    layout, slots = scan.blocked(width), scan.blocked(SLOTS)

    def entry(logits_ref, weights_ref, indices_ref, scores_ref, *rest):
        *counts_ref, held = rest
        row = lax.axis_index("rows")
        x = plgpu.load(logits_ref.at[row], layout=layout, optimized=False)
        shifted = jnp.exp(x - jnp.max(x))
        scores = divided(shifted, _total(shifted, held, interpret))
        plgpu.store(scores_ref.at[row], scores, optimized=False)
        at = _laid(lax.broadcasted_iota(jnp.int32, (width,), 0), layout, interpret)
        slot_at = _laid(lax.broadcasted_iota(jnp.int32, (SLOTS,), 0), slots, interpret)

        def chose(slot, carried):
            # The best open score, a NaN above every number as `lax.top_k` ranks it (a row whose largest logit
            # is infinite scores NaN throughout), the lowest expert holding it (`lax.top_k`'s order), and
            # where the weights renormalize its logit, else its score as it is; each expert's count of the
            # slots that chose it beside them (`counted`).
            chosen, kept, open_scores, tally = carried
            ranked = jnp.where(jnp.isnan(open_scores), jnp.inf, open_scores)
            best = jnp.max(ranked)
            expert = jnp.min(jnp.where(ranked == best, at, width))
            picked = at == expert
            # A score is never infinite: the ranked best's infinity is a NaN score, read back as one.
            taken = (jnp.max(jnp.where(picked, x, -jnp.inf)) if normalized
                     else jnp.where(best == jnp.inf, jnp.nan, best))
            return (jnp.where(slot_at == slot, expert, chosen), jnp.where(slot_at == slot, taken, kept),
                    jnp.where(picked, -jnp.inf, open_scores), jnp.where(picked, tally + 1, tally))

        # An unused slot's logit -inf, its exponential none of the chosen logits' softmax.
        empty = (_laid(jnp.zeros((SLOTS,), jnp.int32), slots, interpret),
                 _laid(jnp.full((SLOTS,), -jnp.inf if normalized else 0.0, jnp.float32), slots, interpret))
        tally = _laid(jnp.zeros((width,), jnp.int32), layout, interpret)
        chosen, kept, _, tally = lax.fori_loop(0, top_k, chose, (*empty, scores, tally))
        if normalized:
            exponentials = jnp.exp(kept - jnp.max(kept))
            kept = divided(exponentials, _total(exponentials, held, interpret))
        plgpu.store(weights_ref.at[row], kept, optimized=False)
        plgpu.store(indices_ref.at[row], chosen, optimized=False)
        for held_counts in counts_ref:
            plgpu.store(held_counts, tally, optimized=False)

    if counted and rows != 1:
        raise ValueError(f"the router counts one token row's choices, not {rows} rows'")
    out_type = (outputs.output(jnp.float32, outputs.axis(logits, 0), SLOTS),
                outputs.output(jnp.int32, outputs.axis(logits, 0), SLOTS),
                outputs.output(jnp.float32, outputs.axis(logits, 0), outputs.axis(logits, 1)),
                *((outputs.output(jnp.int32, outputs.axis(logits, 1)),) if counted else ()))
    launched = mosaic.kernel(entry, out_type=out_type, grid=(rows,), grid_names=("rows",), warpgroups=1,
                             interpret=interpret, family=family.name,
                             compiled=mosaic.compiler_params(reduction_scratch=4 * LANES), name="router",
                             scratch=(plgpu.SMEM((2, max(width, 2 * LANES)), jnp.float32),))
    return tuple(launched(logits))


def _laid(values: jax.Array, layout, interpret: bool) -> jax.Array:
    """`values`, an iota's or a constant's, in `layout`, the one the arrays it meets hold; interpreted, as
    they are."""
    return values if interpret else plgpu.layout_cast(values, layout)


HALVINGS = tuple(LANES >> step for step in range(1, LANES.bit_length()))
"""The lanes a compensated sum's halving adds in (`_total`), from half the warpgroup's down to one."""


def _total(values: jax.Array, held, interpret: bool) -> jax.Array:
    """The sum of `values`, a warpgroup's fp32 `[N]` (`scan.blocked`), rounded once as
    `precision.compensated_sum`'s is, every thread holding it: stored to `held` (shared memory, `[2, at least
    2 LANES]`), each lane's values a block of the warpgroup's lanes apart added as double-float pairs
    (`precision.renormalized_sum`, the arithmetic a compensated sum's pairs combine by), then the lanes' pairs
    halved through `held`'s two rows (`HALVINGS`: the first lanes each adding the pair as many lanes on, a
    lane past them zero), the first lane's pair rounded once and the warpgroup's sum of it alone. The
    warpgroup meets before each store, which a read of the last precedes, and after it. Interpreted,
    `compensated_sum` itself."""
    from dew.nn.kernels.templates import mosaic, scan

    if interpret:
        return compensated_sum(values, (0,))
    lanes = scan.blocked(LANES)
    lane = _laid(lax.broadcasted_iota(jnp.int32, (LANES,), 0), lanes, interpret)
    zero = _laid(jnp.zeros((LANES,), jnp.float32), lanes, interpret)

    def read(half: int, first: int) -> jax.Array:
        return plgpu.load(held.at[half, pl.ds(first, LANES)], layout=lanes, optimized=False)

    mosaic.synced(interpret)
    plgpu.store(held.at[0, pl.ds(0, values.shape[0])], values, optimized=False)
    mosaic.synced(interpret)
    pair = (read(0, 0), zero)
    for block in range(1, values.shape[0] // LANES):
        pair = renormalized_sum(pair, (read(0, block * LANES), zero))
    for lanes_on in HALVINGS:
        mosaic.synced(interpret)
        for half, limb in enumerate(pair):
            plgpu.store(held.at[half, pl.ds(0, LANES)], limb, optimized=False)
        mosaic.synced(interpret)
        pair = renormalized_sum(pair, (jnp.where(lane < lanes_on, read(0, lanes_on), zero),
                                       jnp.where(lane < lanes_on, read(1, lanes_on), zero)))
    return jnp.sum(jnp.where(lane == 0, pair[0] + pair[1], zero))
