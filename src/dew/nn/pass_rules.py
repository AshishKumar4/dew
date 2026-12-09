"""An implicit loop's later-pass input (`dew.nn.backbones.decoder_stack.Loop.rule`): a rule of the block's
input `a` and the state `h` the pass before left, with parameters of its own, in place of the θ-method's
`a + θ⊙(h - a)` (`Loop.implicit`).

A rule declares its parameters (`PassRule.parameters`), which the decoder draws beside its θ, a row for each
later pass where θ holds one (`Loop.theta_passes`), and gives a pass's input from `a`, `h`, the pass's θ and
the pass's own rows of them (`PassRule.entered`). The loop's driver hands each pass its rows as it hands θ
its own, so a rule keeps the loop's scan, its exits, its recompute and its cut (`looping._preamble`). A rule
starts where the θ-method does: drawn, its parameters leave each pass's input `a + θ⊙(h - a)`, so a
decoder gaining it computes what it computed before training moves them.

A loop's later passes may instead read the layers' own writes (`ResidualReads`): every layer of a later
evaluation of the block reads a learned mixture of the block's input, the offsets each sub-block of the last
estimate wrote, and its own evaluation's offsets so far, by parameters indexed by pass (`PassReads`) or held
at times on [0, 1] (`TimeReads`), which a sampler then walks (`evaluation_plan`)."""

from __future__ import annotations

import dataclasses
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Literal

import jax
import jax.numpy as jnp
from flax import linen as nn


@dataclasses.dataclass(frozen=True)
class RuleParameter:
    """One parameter a rule declares for each later pass (`PassRule.parameters`): its `shape` a pass, and its
    initializer, at which the rule's pass input is the θ-method's."""

    shape: tuple[int, ...]
    init: Callable[..., jax.Array] = nn.initializers.zeros


class PassRule(ABC):
    """How an implicit loop's later pass enters its block (`Loop.rule`): a frozen dataclass, recorded with the
    loop, whose parameters (`parameters`) a decoder draws beside its θ, and whose `entered` gives a pass's
    input in place of `a + θ⊙(h - a)`. Drawn, its pass input is the θ-method's."""

    @abstractmethod
    def parameters(self, features: int) -> Mapping[str, RuleParameter]:
        """Its parameters for one later pass over states of `features` channels, by name: the decoder
        holds each as `loop_rule_<name>`, a row for each later pass where its θ holds one."""

    @abstractmethod
    def entered(self, injected: jax.Array, state: jax.Array, theta: jax.Array,
                params: Mapping[str, jax.Array]) -> jax.Array:
        """A later pass's input from the block's input `injected` (`a`), the state the pass before left
        (`h`), the pass's θ and its own `params` (`parameters`' rows for it), in `state`'s dtype."""


@dataclasses.dataclass(frozen=True)
class Matrix(PassRule):
    """`a + (h - a)(diag θ + Δ)`: the θ-method with a matrix `Δ` `[d, d]` of the pass's own mixing the
    channels of `h - a`, drawn at zero."""

    def parameters(self, features: int) -> Mapping[str, RuleParameter]:
        return {"delta": RuleParameter((features, features))}

    def entered(self, injected: jax.Array, state: jax.Array, theta: jax.Array,
                params: Mapping[str, jax.Array]) -> jax.Array:
        from .precision import at_least_fp32, float32_dot_general

        moved = state - injected
        wide = at_least_fp32(state.dtype)
        # Δ read at its storage's precision, its product formed there and cast to the state's dtype once: a
        # Δ a narrow stream does not hold (a float16 state's 1e5, which float32 storage holds) never reads
        # infinite, which the empty block's zero difference turned to NaN. Contracted as a flax layer's
        # product is (`float32_dot_general`): a CPU's float32 sums wide.
        mixed = float32_dot_general(moved.astype(wide), params["delta"].astype(wide),
                                    (((moved.ndim - 1,), (0,)), ((), ())))
        return injected + theta_moved(theta, moved) + mixed.astype(state.dtype)


def theta_moved(theta: jax.Array, moved: jax.Array) -> jax.Array:
    """`θ⊙(h - a)` in the difference's dtype, θ read in it where that dtype holds θ (the product as written,
    bit for bit), and where it does not (a float16 stream's θ of 1e5, which float32 storage holds) at θ's
    storage, rounded once: a θ never reads infinite, which a zero difference turned to NaN (row 15678)."""
    from .precision import at_least_fp32

    narrow = theta.astype(moved.dtype)
    held = jnp.isfinite(narrow)
    wide = at_least_fp32(moved.dtype)
    # The unheld θ zeroed before its product as well as after it: a backward through an infinite factor
    # would send `0 * inf` into the difference's gradient.
    return jnp.where(held, jnp.where(held, narrow, 0) * moved,
                     (theta.astype(wide) * moved.astype(wide)).astype(moved.dtype))


SAMPLERS = ("fixed", "rising", "euler", "heun")
"""How a residual-read loop walks its later evaluations (`Loop.sampler`, `evaluation_plan`)."""


def _refuse_under_two(count, why: str) -> None:
    """Refuse `count` where it is no integer of at least two, saying `why`."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError(f"{why}, got {count!r}")


@dataclasses.dataclass(frozen=True)
class PassReads:
    """Residual reads indexed by pass (`ResidualReads.read_at`): every later pass of up to `passes` reads by
    parameters of its own, pass t its row t - 2, so a loop runs any count of passes up to `passes`."""

    passes: int

    def __post_init__(self):
        _refuse_under_two(self.passes, "pass reads are sized for the passes a loop runs, at least 2")

    @property
    def rows(self) -> int:
        """The rows each read's parameters hold: one a later pass."""
        return self.passes - 1


@dataclasses.dataclass(frozen=True)
class TimeReads:
    """Residual reads indexed by a time τ in [0, 1] (`ResidualReads.read_at`): each read's parameters held at
    `knots` evenly spaced times and linear between them (`knot_weights`), so an evaluation at any τ reads one
    field, which a sampler walks (`evaluation_plan`); with `anchor_shift` the block's input each evaluation
    starts from moves by a learned shift of its own, `c(τ)`, held so too."""

    knots: int = 5
    anchor_shift: bool = False

    def __post_init__(self):
        _refuse_under_two(self.knots, "time reads hold their parameters at evenly spaced times on [0, 1], "
                                      "at least 2")

    @property
    def rows(self) -> int:
        """The rows each read's parameters hold: one a knot."""
        return self.knots


class AnchorShift(nn.Module):
    """A time-read loop's shift of the block's input each evaluation starts from (`TimeReads.anchor_shift`):
    `c` at each of `knots` times (one `bias` `[knots, features]`, a vector a knot), drawn at zero, weighed by
    an evaluation's knot weights `[..., knots]`."""

    knots: int
    features: int

    @nn.compact
    def __call__(self, weights) -> jax.Array:
        shift = self.param('bias', nn.initializers.zeros, (self.knots, self.features), jnp.float32)
        return jnp.einsum('...r,rd->...d', jnp.asarray(weights, jnp.float32), shift)


def knot_weights(tau, knots: int) -> jax.Array:
    """Each of `knots` evenly spaced times' weight at `tau` (a scalar or any array, `[..., knots]`, float32):
    linear between the two knots around it, a knot alone at itself (0 and 1 among them)."""
    grid = jnp.arange(knots, dtype=jnp.float32)
    return jnp.maximum(0.0, 1.0 - jnp.abs(jnp.asarray(tau, jnp.float32)[..., None] * (knots - 1) - grid))


@dataclasses.dataclass(frozen=True)
class ResidualReads:
    """A loop's later evaluations reading the layers' own writes (`Loop.rule`).

    The block `[first, end)` is cut into sub-blocks of `block_size` layers. Its first pass runs as the decoder
    runs it, recording each sub-block's offset, its output less its input, in at least float32, and hands its
    own output on, never rebuilt from the offsets. A later evaluation reads a point `z` of those offsets (the
    last estimate's, or another its sampler forms, `evaluation_plan`) and starts the stream at the block's
    input `a` plus `previous_weight` times their sum. Every layer `l` then reads the sources `v` (`a`, each
    of `z`'s offsets, its evaluation's finished sub-blocks' offsets and its own sub-block's partial offset,
    exactly as many as it has, `sources`) through its read's departure

        D_l = Σ_s ((ω_s + β_s) alpha_s - ω_s) v_s,    alpha = n softmax(q · RMSNorm(v) / √d),

    `ω` the weight the stream already gives each source (`starts`: 1 on `a` and the evaluation's own, the
    `previous_weight` on `z`'s), `q` and `β` the read's parameters at the evaluation's pass or time
    (`read_at`), drawn at zero, so the departure starts at zero. The layer runs on the stream plus its
    departure, and the shift it was handed is taken back off its output, so the stream keeps the layer's own
    update alone: `r <- r + R_l(r + D_l)`. The evaluation leaves its sub-blocks' offsets (in at least float32)
    and its state, the block's input plus every layer's update."""

    block_size: int
    read_at: PassReads | TimeReads
    previous_weight: float = 0.0

    def __post_init__(self):
        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int) or self.block_size < 1:
            raise ValueError(f"a residual read's sub-blocks hold at least one layer, got block_size="
                             f"{self.block_size!r}")
        if not isinstance(self.read_at, PassReads | TimeReads):
            raise TypeError(f"a residual read reads by pass (PassReads) or by time (TimeReads), got "
                            f"{type(self.read_at).__name__}")
        if not math.isfinite(self.previous_weight):
            raise ValueError(f"previous_weight weighs the last estimate's offsets, finite, got "
                             f"{self.previous_weight}")

    def sub_blocks(self, span: tuple[int, int]) -> tuple[tuple[int, int], ...]:
        """The sub-blocks `[start, end)` of the block `span`, refused where they do not cut it evenly."""
        first, end = span
        if end - first < self.block_size or (end - first) % self.block_size:
            raise ValueError(f"a residual read cuts its block {span} into sub-blocks of {self.block_size} "
                             "layers, which do not cut it evenly")
        return tuple((start, start + self.block_size) for start in range(first, end, self.block_size))

    def sources(self, span: tuple[int, int], layer: int) -> int:
        """How many sources `layer`'s read takes: the block's input, the last estimate's sub-blocks, its
        own evaluation's finished ones, and its own sub-block's partial offset past the sub-block's first
        layer."""
        first, _ = span
        block, place = divmod(layer - first, self.block_size)
        return 1 + len(self.sub_blocks(span)) + block + (place > 0)

    def starts(self, span: tuple[int, int], layer: int) -> tuple[float, ...]:
        """The weight `ω` the stream gives each of `layer`'s sources (`sources`), in their order."""
        blocks, count = len(self.sub_blocks(span)), self.sources(span, layer)
        return (1.0, *(float(self.previous_weight),) * blocks, *(1.0,) * (count - 1 - blocks))

    def row_weights(self, *, index=None, tau=None) -> jax.Array:
        """An evaluation's weights over the reads' rows `[..., rows]`, float32: by pass, the one-hot of later
        pass `index` (from 0, the second pass), static or traced; by time, `knot_weights` at `tau`."""
        if isinstance(self.read_at, PassReads):
            return jax.nn.one_hot(index, self.read_at.rows, dtype=jnp.float32)
        return knot_weights(tau, self.read_at.knots)


def answers_refined(loop) -> bool:
    """Whether `loop` (a `Loop`, or None) answers a refined query (`looping.refined`): residual reads by time
    (`TimeReads`), whose field a time between its knots reads. A loop by pass runs its forward alike, and
    answers none."""
    return (loop is not None and isinstance(loop.rule, ResidualReads)
            and isinstance(loop.rule.read_at, TimeReads))


def refuse_refined(loop) -> None:
    """Refuse a refined query of a loop that answers none (`answers_refined`)."""
    if not answers_refined(loop):
        raise ValueError("a refined query evaluates a loop of residual reads by time "
                         "(Loop(rule=ResidualReads(read_at=TimeReads()))) at a time between its knots")


@dataclasses.dataclass(frozen=True)
class Evaluation:
    """One later evaluation of a residual-read loop's block (`evaluation_plan`): the time `tau` its reads
    take (by pass, its index is the reads' row), the point it reads (`reads`: the latest estimate; the chord
    from the first pass's offsets toward it, `(1 - tau) X + tau latest`; the integration's state; or a Heun
    step's trial point), what it does to the walk (`moves`: its offsets the new estimate; an Euler step; a
    Heun step's first or second stage), and an integration's step `step`."""

    tau: float
    reads: Literal["latest", "chord", "state", "stage"]
    moves: Literal["estimate", "euler", "first_stage", "second_stage"]
    step: float = 0.0


def walk(plan: tuple[Evaluation, ...], first, evaluate: Callable):
    """Walk `plan` (`evaluation_plan`) from the first pass's offsets `first`: each evaluation reads its point
    (the latest estimate or state, the chord `(1 - τ) X + τ latest`, or a Heun step's trial point
    `latest + h v`) through `evaluate(index, evaluation, point)`, which returns its offsets `G`, and moves the
    walk by them (the new estimate; an Euler step `latest + h (G - X)`; a Heun step's slope `v = G - X`, then
    `latest + h/2 (v + G - X)`). The walk's end: its last estimate, or its integration's endpoint."""
    latest, slope = first, first
    for index, evaluation in enumerate(plan):
        if evaluation.reads == "chord":
            point = (1 - evaluation.tau) * first + evaluation.tau * latest
        elif evaluation.reads == "stage":
            # A second stage reads the trial point its first stage's slope reaches.
            point = latest + evaluation.step * slope
        else:
            point = latest
        offsets = evaluate(index, evaluation, point)
        if evaluation.moves == "estimate":
            latest = offsets
        elif evaluation.moves == "euler":
            latest = latest + evaluation.step * (offsets - first)
        elif evaluation.moves == "first_stage":
            slope = offsets - first
        else:
            latest = latest + 0.5 * evaluation.step * (slope + (offsets - first))
    return latest


def evaluation_plan(sampler: str, steps: int) -> tuple[Evaluation, ...]:
    """The later evaluations a residual-read loop of `steps` evaluations (its first pass among them) runs
    under `sampler`: `fixed`, `x_2 = G(X, 0)` then `x_k = G(x_{k-1}, 1)`; `rising`, `x_2 = G(X, 0)` then each
    estimate read on the chord toward it at `t_k = (k - 2) / (K - 2)`; `euler`, `K - 1` steps of
    `z <- z + h (G(z, t) - X)` from `z = X`; `heun`, `(K - 1) / 2` second-order steps of that flow, two
    evaluations each. Every sampler at one evaluation is the first pass, and at two `fixed`'s."""
    if sampler not in SAMPLERS:
        raise ValueError(f"a sampler is one of {SAMPLERS}, got {sampler!r}")
    later = steps - 1
    if sampler == "heun" and later % 2:
        raise ValueError(f"Heun's steps take two evaluations each after the first pass, an odd count of "
                         f"evaluations, got {steps}")
    if later < 1:
        return ()
    if sampler == "fixed" or later == 1:
        return tuple(Evaluation(0.0 if index == 0 else 1.0, "latest", "estimate") for index in range(later))
    if sampler == "rising":
        return (Evaluation(0.0, "latest", "estimate"),
                *(Evaluation(index / (later - 1), "chord", "estimate") for index in range(1, later)))
    if sampler == "euler":
        return tuple(Evaluation(index / later, "state", "euler", 1.0 / later) for index in range(later))
    count = later // 2
    return tuple(stage for index in range(count) for stage in (
        Evaluation(index / count, "state", "first_stage", 1.0 / count),
        Evaluation((index + 1) / count, "stage", "second_stage", 1.0 / count)))
