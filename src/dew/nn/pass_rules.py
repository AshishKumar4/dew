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

import contextlib
import contextvars
import dataclasses
import functools
import math
import operator
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, overload, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, struct
from jax.typing import DTypeLike

from .. import _cache
from .._records import ADDED, scoped
from ..batch import FROZEN
from ..mesh import LOOP_ROWS, mesh_axes, spec_axes, spec_partitions, whole_along
from .activations import logistic, silu
from .derivative_kinds import KernelGlue, Protected
from .derivatives import (
    Realization,
    Statement,
    bind,
    contracted,
    declared_tangent,
    with_cotangent_arrived,
    with_gradients_formed_at,
)
from .host_memory import placed_like
from .kernels.norm_swiglu import streaming_row_chunk, streaming_working_bytes
from .precision import accumulated, at_least_fp32, rms_statistics, widened
from .sharding import (
    REPLICAS,
    LogicalAxes,
    Replicas,
    constrained,
    declared,
    explicit_placement,
    manual_map,
    over_replicas,
    placed_zeros,
    residual_axes,
    rows_taken,
    sums_first,
    varying_like,
    with_partitions,
)

if TYPE_CHECKING:
    from .attention_residuals import SpannedBundle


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


@dataclasses.dataclass(frozen=True)
class Walk:
    """How a residual-read loop walks its later evaluations (`Loop.sampler`, `evaluation_plan`), its law
    declared once with what it lets a driver do: whether each later evaluation is a pass from the last
    estimate, one a pass at its own time (`latest`: the walk a training step, a count of passes given per
    call, a refined query, an exit gate and a scoring call's pieces drive as they drive the plain loop's
    passes; any other walk runs by its plan, `looping._Passes.sampled`), whether its times space over a
    horizon (`spaced`, `latest_time`) or halve their distance to 1 a pass whatever the horizon (`halving`),
    whether its evaluations are steps of an integration of the offsets'
    flow (`integrates`: no estimate, so the coda reads the block's input plus its endpoint and only its last
    evaluation exits), and whether each step takes two evaluations (`paired`: an odd count, the first pass
    among them). A loop's damped passes (`Loop.euler`) move its state, not its offsets: another law."""

    latest: bool
    spaced: bool = False
    halving: bool = False
    integrates: bool = False
    paired: bool = False


WALKS: Mapping[str, Walk] = MappingProxyType({
    "fixed": Walk(latest=True), "spread": Walk(latest=True, spaced=True),
    "exp": Walk(latest=True, halving=True), "rising": Walk(latest=False),
    "euler": Walk(latest=False, integrates=True), "heun": Walk(latest=False, integrates=True, paired=True)})
"""Each sampler's walk (`Loop.sampler`, `Loop.walk`)."""

SAMPLERS = tuple(WALKS)
"""How a residual-read loop walks its later evaluations (`Loop.sampler`, `evaluation_plan`)."""


def latest_time(sampler: str, step: int, horizon: int) -> float:
    """The time later pass `step` (1 the second) reads at, from the last estimate, under a sampler walking
    from it (`Walk.latest`): `fixed`, 0 at the second pass and 1 after it; `spread` (`Walk.spaced`),
    `(step - 1) / (horizon - 2)` up to 1, the passes of a walk of `horizon` evaluations spaced from 0 to 1,
    so a shorter count's walk is a prefix of it; `exp` (`Walk.halving`), `1 - 2^-(step - 1)`, 0, 1/2, 3/4 and
    on toward 1 whatever the horizon, so every count's walk is a prefix of every longer one's, a count past
    a trained one reading on toward the same limit."""
    walk = WALKS[sampler]
    if walk.halving:
        return halving_time(step)
    if not walk.spaced:
        return 0.0 if step == 1 else 1.0
    return min(1.0, (step - 1) / max(1, horizon - 2))


@overload
def halving_time(step: int) -> float: ...


@overload
def halving_time(step: jax.Array) -> jax.Array: ...


def halving_time(step):
    """Later pass `step`'s time (1 the second, static or traced) on the halving walk, `1 - 2^-(step - 1)`:
    0, 1/2, 3/4 and on toward 1 whatever the count of passes (`latest_time`'s `exp`, a message clock's); a
    static step's a float, exact."""
    return 1.0 - 2.0 ** -(step - 1)


def later_times(loop, steps: Iterable[int]) -> list[float]:
    """The time each later pass of `steps` (1 the second) of `loop` (a `Loop`) reads its weights at
    (`latest_time`): under its sampler where it walks from the last estimate (`Walk.latest`), else the
    fixed walk's, over its horizon (its passes where it states none)."""
    sampler = loop.sampler if loop.walk.latest else "fixed"
    return [latest_time(sampler, step, loop.horizon or loop.steps) for step in steps]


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

    @property
    def active_rows(self) -> int:
        """How many rows of `at` can be nonzero for a single token (one-hot pass index)."""
        return 1

    @property
    def knot_rows(self) -> int:
        """No knots: a pass's one-hot weights carry no derivative (`active_rows`'s run their row alone)."""
        return 0


@dataclasses.dataclass(frozen=True)
class TimeReads:
    """Residual reads indexed by a time τ in [0, 1] (`ResidualReads.read_at`): each read's parameters held at
    `knots` evenly spaced times and linear between them (`knot_weights`), so an evaluation at any τ reads one
    field, which a sampler walks (`evaluation_plan`); with `anchor_shift` the block's input each evaluation
    starts from moves by a learned shift of its own, `c(τ)`, held so too."""

    knots: int = 5
    anchor_shift: bool = False
    shortcut: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Hold a pair of rows per knot for the iterative read and a full jump. A query
    interpolates between them by its requested step length."""

    def __post_init__(self):
        _refuse_under_two(self.knots, "time reads hold their parameters at evenly spaced times on [0, 1], "
                                      "at least 2")
        if not isinstance(self.shortcut, bool):
            raise TypeError("shortcut must be a boolean")

    @property
    def rows(self) -> int:
        return self.knots * (2 if self.shortcut else 1)

    @property
    def active_rows(self) -> int:
        """How many rows of `at` can be nonzero for a single token (2 linear knots, or 4 with shortcut)."""
        return min(self.rows, 4 if self.shortcut else 2)

    @property
    def knot_rows(self) -> int:
        """The rows a knot holds: one, a shortcut's pair (`pass_rules.active_rows` runs a knot past the
        weighted ones, where a time's derivative reaches)."""
        return 2 if self.shortcut else 1


class AnchorShift(nn.Module):
    """A time-read loop's shift of the block's input each evaluation starts from (`TimeReads.anchor_shift`):
    `c` at each of `knots` times (one `bias` `[knots, features]`, a vector a knot), drawn at zero, weighed by
    an evaluation's knot weights `[..., knots]`."""

    knots: int
    features: int

    @nn.compact
    def __call__(self, weights) -> jax.Array:
        # Held whole before the tokens' weights contract it, as a read's queries are (`DepthAttention`).
        shift = self.param('bias', nn.initializers.zeros, (self.knots, self.features), jnp.float32)
        return mixed_table(weights, constrained(shift, jax.sharding.PartitionSpec()), jnp.float32)


class LoopBridge(nn.Module):
    """A later evaluation's bridge from the pass before it (`ResidualReads.bridge_init`): that pass's end `h`,
    the block's input plus its offsets, aligned by a calibrated affine map held apart from training, among
    the model's constants (`constants`, which no optimizer holds, so no weight decay moves it:
    `(h - align_src_mean) @ align_matrix * align_scale + align_dst_mean`, the identity as drawn, which its
    caller sets from paired passes' statistics) and a trainable low-rank refinement (`adapter_a` drawn
    normal, `adapter_b` at zero), toward which the evaluation's entry moves by its knots' gate (`gate_logit`,
    each knot's the logit of `init_gate` as drawn, weighed by the evaluation's knot weights `[..., knots]`).
    Returns the gate `[..., 1]` and the aligned end, in at least fp32."""

    knots: int
    features: int
    init_gate: float
    rank: int

    @nn.compact
    def __call__(self, end: jax.Array, weights, dtype) -> tuple[jax.Array, jax.Array]:
        width, wide = self.features, at_least_fp32(end.dtype)

        def held(name: str, init, shape: tuple[int, ...], kind=jnp.float32) -> jax.Array:
            # Held whole before the tokens contract it, as `AnchorShift`'s shift is.
            return constrained(self.param(name, init, shape, kind), jax.sharding.PartitionSpec())

        def calibrated(name: str, init, shape: tuple[int, ...], kind=jnp.float32) -> jax.Array:
            # The caller's calibration, a constant of the model's, held whole as a parameter is.
            return constrained(self.variable('constants', name, lambda: init(None, shape, kind)).value,
                               jax.sharding.PartitionSpec())

        def identity(_, shape, kind):
            return jnp.eye(shape[0], dtype=kind)

        matrix = calibrated('align_matrix', identity, (width, width), jnp.bfloat16)
        source, target = (calibrated(name, nn.initializers.zeros, (width,))
                          for name in ('align_src_mean', 'align_dst_mean'))
        scale = calibrated('align_scale', nn.initializers.ones, (1,))
        logit = math.log(self.init_gate / (1.0 - self.init_gate))
        gate = held('gate_logit', nn.initializers.constant(logit), (self.knots,))
        down = held('adapter_a', nn.initializers.normal(width ** -0.5), (width, self.rank))
        up = held('adapter_b', nn.initializers.zeros, (self.rank, width))

        def product(a: jax.Array, b: jax.Array) -> jax.Array:
            return accumulated(jnp.matmul, a.astype(dtype), b.astype(dtype)).astype(wide)

        aligned = product(end.astype(wide) - source, matrix) * scale + target
        refined = aligned + product(product(aligned, down), up)
        opened = logistic(mixed_table(weights, gate.astype(wide), wide))
        return opened[..., None], refined


class TimedStep(NamedTuple):
    """A query's time and step length, scalar, per row or per token."""

    tau: jax.Array | float
    step: jax.Array | float


def split_slots(values: jax.Array, dtype=None) -> tuple[jax.Array, ...]:
    """Split a leading `[blocks, ...]` axis once via `lax.split` + `squeeze`, casting each slot to `dtype`
    when given, so JAX's transpose concatenates cotangents instead of emitting per-slot `pad` + `add`."""
    blocks = values.shape[0]
    parts = jax.lax.split(values, (1,) * blocks, axis=0)
    if dtype is None:
        return tuple(jnp.squeeze(part, axis=0) for part in parts)
    return tuple(jnp.squeeze(part, axis=0).astype(dtype) for part in parts)


def sum_slots(slots: tuple[jax.Array, ...]) -> jax.Array:
    """Sum a non-empty tuple of FP32 slot arrays using a balanced binary tree matching `jnp.sum` without
    materializing a stacked `[blocks, ...]` FP32 array."""
    level = list(slots)
    while len(level) > 1:
        nxt = [level[i] + level[i + 1] for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return level[0]


class SpanOffsets(NamedTuple):
    """Compact stream-dtype representation of a spanned pass's FP32 sub-block offsets: carries
    `(entered, endpoints)` with batch axis at 1 (`[1, ...]` and `[blocks, ...]`, reusing
    `SPANNED_ENDPOINTS`) instead of duplicating FP32 `[blocks, ...]` offset histories across passes.
    Optional `gain` and `shift` (`[1, ...]`, from `PassTransition`) preserve lazy endpoint deduplication
    while optional compact bottleneck `(transition, transition_weights)` lets `_dedup_window_passes` drop
    `(gain, shift)` from saved forward window history and reconstruct them once in reverse without
    splitting readout cotangents."""

    entered: jax.Array
    endpoints: jax.Array
    bundles: tuple[SpannedBundle, ...] = ()
    """During window capture, one set of saved values per scan in execution order."""
    gain: jax.Array | None = None
    shift: jax.Array | None = None
    transition: jax.Array | None = None
    transition_weights: jax.Array | None = None

    def idly_transitioned(self, hidden: int, rows: int, dtype) -> SpanOffsets:
        """These offsets with a pass transition that moves nothing: zero `(gain, shift)` and row weights
        `[rows]` in at least fp32, as a pass keeps them, and zero bottleneck features `[..., hidden]` in
        `dtype`, placed as the offsets are (their features' last axis whole, the weights replicated) and
        varying as they vary, so a loop's scan carries the same leaves from its first pass, which no
        transition reaches."""
        entered, wide = self.entered, at_least_fp32(dtype)
        zero = jnp.zeros_like(entered, wide)
        placed = explicit_placement(jax.typeof(entered))
        features = weights = None
        if placed is not None:
            entries = spec_partitions(placed.spec, entered.ndim)
            features = jax.sharding.NamedSharding(
                placed.mesh, with_partitions(placed.spec, (*entries[:-1], None)))
            weights = jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec())
        held = varying_like(placed_zeros((*entered.shape[:-1], hidden), dtype, features, entered), entered)
        return self._replace(gain=zero, shift=zero, transition=held,
                             transition_weights=placed_zeros((rows,), wide, weights, entered))

    def materialize(self) -> jax.Array:
        if self.gain is None and self.shift is None:
            wide = at_least_fp32(self.endpoints.dtype)
            opened = jnp.concatenate([self.entered, self.endpoints[:-1]], axis=0)
            return self.endpoints.astype(wide) - opened.astype(wide)
        return jnp.stack(self.slots(), axis=0)

    def slots(self, dtype=None) -> tuple[jax.Array, ...]:
        """Per-block offsets `(endpoints[i] - opened[i])` via one `lax.split`, applying optional
        `PassTransition` `(gain, shift)` lazily so endpoint dedup stays active without materializing
        stacked FP32 histories."""
        wide = at_least_fp32(self.endpoints.dtype)
        eps = split_slots(self.endpoints)
        first = jnp.squeeze(self.entered, axis=0)
        prevs = (first, *eps[:-1])
        out = tuple(ep.astype(wide) - prev.astype(wide) for ep, prev in zip(eps, prevs, strict=True))
        if self.gain is not None:
            g = jnp.squeeze(self.gain, axis=0).astype(wide)
            out = tuple(slot + g * slot for slot in out)
        if self.shift is not None:
            u = jnp.squeeze(self.shift, axis=0).astype(wide)
            out = (*out[:-1], out[-1] + u)
        return out if dtype is None else tuple(o.astype(dtype) for o in out)

    def total(self) -> jax.Array:
        """Balanced sum of the FP32 sub-block offsets without stacking a `[blocks, ...]` array."""
        return sum_slots(self.slots())


class MemoryBank(NamedTuple):
    """A bank and the memory lanes beside it, sharing its token axes: a residual-read loop's offsets lead with
    their blocks (`[blocks, B, S, D]`), a messaged loop's summaries with their rows (`[B, S, blocks, D]`); the
    lanes lead with the lanes, their rows after (`[lanes, B, S, D]`), and `pending`, the total the pass that
    left them wrote (its offsets' sum, its last block's summary), with one axis before its rows
    (`[1, B, S, D]`). The pass that reads the bank moves the lanes toward `pending` at its own row before it
    reads them (`CrossPassMemory`), so no pass computes an update no pass reads; a first pass leaves its
    lanes at zero. Under `ResidualReads.write_control`, `writes` carries one `[1, B, S, H_i, d_i]` prior
    pre-output-projection context per controlled attention layer in its native head geometry. Under
    `ResidualReads.pass_transition`, `trajectory` carries the accumulated HelixLoop trajectory
    `[1, B, S, ..., D]` (`anchor + sum_{j<=r-1} committed_delta_j`)."""

    point: jax.Array | SpanOffsets
    lanes: jax.Array
    pending: jax.Array | None = None
    writes: tuple[jax.Array, ...] | None = None
    trajectory: jax.Array | None = None
    read: jax.Array | None = None


def bank_point(bank):
    raw = bank.point if isinstance(bank, MemoryBank) else bank
    return raw.materialize() if isinstance(raw, SpanOffsets) else raw


def _pairs_summed(weights: jax.Array) -> jax.Array:
    """A shortcut's row weights with each knot's iterative and jump rows summed into the knot's, by their own
    pairs (a run's or the whole table's)."""
    return jnp.sum(weights.reshape(*weights.shape[:-1], -1, 2), axis=-1)


class ActiveRows(NamedTuple):
    """An evaluation's weights over its reads' rows, beside the run of adjacent rows they weigh
    (`active_rows`): a pass's or a scalar time's one run, which every token reads, or a token's or a batch
    row's own, each from its own row. A reader mixes each token's rows of its tables at its run alone
    (`mixed_table`), or cuts its tables to the one run every token reads before a product contracts them
    (`weighed_rows`); every row outside a run weighs zero."""

    whole: jax.Array
    """Its weight at every row, `[..., rows]`."""
    weights: jax.Array
    """The run's own weights, `[..., count]`."""
    start: jax.Array
    """The run's first row: one, or a token's own `[...]`."""

    @property
    def ndim(self) -> int:
        return self.weights.ndim


type RowWeights = jax.Array | ActiveRows
"""An evaluation's weights over its reads' rows (`ResidualReads.row_weights`)."""


@overload
def active_rows(weights: RowWeights, count: int, knot_rows: int = 0) -> RowWeights: ...
@overload
def active_rows(weights: None, count: int, knot_rows: int = 0) -> None: ...
def active_rows(weights: RowWeights | None, count: int, knot_rows: int = 0) -> RowWeights | None:
    """`weights` `[..., rows]` over the reads' rows with the run of adjacent rows each weighs: its tables then
    hold those rows alone, exactly the contraction of them all and its derivative. A pass's one-hot
    (`PassReads.active_rows`, no `knot_rows`) runs its `count` rows from the first of any weight; a time's
    linear weights over knots of `knot_rows` rows each run a knot further, from the knot before the first
    weighted one's, so the run covers both knots beside a weighted knot, which the time's derivative reaches
    there (JAX's hat derivative at a knot weighs both neighbours); a run past the last row starts earlier, so
    it ends at it. A scalar time's or a pass's weights `[rows]` run once for every token; a token's or a
    batch row's own (a packed document's time, `[B, S, rows]`; a row's, `[B, 1, rows]`) run from each one's
    own row, its token-local `start` laid as its weights are, row-sharded as they are. The first weighted row
    is found by a select over the few rows, which fuses into the cuts reading it. Weights of no more rows than
    the run stay as they are."""
    run = count + knot_rows
    if weights is None or isinstance(weights, ActiveRows) or (rows := weights.shape[-1]) <= run:
        return weights
    first = jnp.zeros((), jnp.int32)
    for row in reversed(range(rows)):
        first = jnp.where(weights[..., row] > 0, jnp.int32(row), first)
    start = jnp.maximum(first // knot_rows - 1, 0) * knot_rows if knot_rows else first
    start = jnp.minimum(start, rows - run)
    return ActiveRows(weights, jnp.take_along_axis(weights, _run_of(start, run), axis=-1, mode="clip"), start)


def _run_of(start: jax.Array, count: int) -> jax.Array:
    """The rows of runs of `count` rows from `start` (one, or a token's own `[...]`), `[..., count]`."""
    return start[..., None] + jnp.arange(count, dtype=jnp.int32)


def one_row(weights: jax.Array, row) -> ActiveRows:
    """`weights`, the one-hot of `row` (static or traced) over a pass's rows, as the run of that row alone."""
    start = jnp.asarray(row, jnp.int32)
    return ActiveRows(weights, jax.lax.dynamic_slice_in_dim(weights, start, 1), start)


def weighed_rows[Tables](weights: RowWeights, tables: Tables) -> tuple[jax.Array, Tables]:
    """`weights` as an array and each of `tables` `[rows, ...]` at the rows it weighs, for a reader whose
    tables meet every token in one product (a router's rows of change, `moe.pass_change`; a read's queries
    and adapters, `DepthAttention.weighed_parameters`): the one run every token reads (`ActiveRows` of a pass
    or a scalar time), each table cut to it; else every row, a token's own runs' whole weights among them. A
    product reads each of its rows once for every token, where tokens' own runs, which differ, would read
    each token's rows again for it, one product a token; a reader mixing its rows a token apart reads each
    token's run alone (`mixed_table`)."""
    if not isinstance(weights, ActiveRows):
        return weights, tables
    if weights.start.ndim:
        return weights.whole, tables
    count = weights.weights.shape[0]
    return weights.weights, jax.tree.map(
        lambda table: jax.lax.dynamic_slice_in_dim(table, weights.start, count), tables)


def mixed_table(weights: RowWeights, table: jax.Array, dtype: DTypeLike | None = None) -> jax.Array:
    """`Σ_r weights[..., r] table[r]`, `[..., *table.shape[1:]]`: the rows of `table` `[rows, ...]` an
    evaluation's weights mix, a pass's or a scalar time's alike over its tokens or a token's own (`weights`
    in `dtype` where it is given). Weights `[..., rows]` contract every row in one product, and the one run
    every token reads (`ActiveRows`) its rows alone, cut from the table; a token's own run (a packed
    document's time) mixes its own rows alone, read from the table at its run's rows (`ActiveRows.start`)
    and summed a row at a time: a token's few rows, in the fusion of the reader's arithmetic on the mixture,
    where a product of every row would form the mixture of every token apart first."""
    if not isinstance(weights, ActiveRows):
        weight_rows = jnp.asarray(weights, dtype)
        if table.ndim >= 1 and weight_rows.ndim > 1 and 0 < table.shape[0] == weight_rows.shape[-1]:
            from .kernels.mixed_sources import knot_mix

            return knot_mix(weight_rows, table)
        return jnp.tensordot(weight_rows, table, axes=1)
    run = weights.weights if dtype is None else weights.weights.astype(dtype)
    if not weights.start.ndim:
        return jnp.tensordot(run, jax.lax.dynamic_slice_in_dim(table, weights.start, run.shape[0]), axes=1)
    lanes = (1,) * (table.ndim - 1)
    terms = (run[..., index].reshape(*weights.start.shape, *lanes) * rows_taken(table, weights.start + index)
             for index in range(run.shape[-1]))
    return functools.reduce(operator.add, terms)


@overload
def over_streams(weights: ActiveRows, ndim: int) -> ActiveRows: ...
@overload
def over_streams(weights: jax.Array, ndim: int) -> jax.Array: ...
def over_streams(weights, ndim):
    """Read weights `[..., rows]` laid over a stream of `ndim` axes `[B, *tokens, *streams, D]`: a row's or a
    token's (`[B, 1, rows]`, `[B, S, rows]`) given a unit axis for each stream axis past its tokens
    (hyper-connections' `[B, S, M, D]`), so what they weigh broadcasts over the streams; a scalar time's
    `[rows]` (and the one run of `ActiveRows` every token reads) broadcasts as it is; a token's own run is
    laid so, its `start` with its weights."""
    if isinstance(weights, ActiveRows):
        extra = ndim - weights.weights.ndim
        if not weights.start.ndim or extra <= 0:
            return weights
        lead, unit = weights.start.shape, (1,) * extra
        return ActiveRows(weights.whole.reshape(*lead, *unit, -1), weights.weights.reshape(*lead, *unit, -1),
                          weights.start.reshape(*lead, *unit))
    weights = jnp.asarray(weights)
    extra = ndim - weights.ndim
    if weights.ndim == 1 or extra <= 0:
        return weights
    return weights.reshape(*weights.shape[:-1], *(1,) * extra, weights.shape[-1])


def _vectors(module, name, count, width, init=nn.initializers.zeros, names: Sequence[int] | None = None):
    """Declare independent vectors so an optimizer never treats the row axis as a matrix axis, each row's
    named by its index, or by its own of `names`."""
    return tuple(module.param(f"{name}_{i}", init, (width,), jnp.float32)
                 for i in (range(count) if names is None else names))


def _whole(vectors):
    return constrained(jnp.stack(vectors), jax.sharding.PartitionSpec())


def _rows_and_inverse(x, eps):
    """`x` in at least fp32 and each row's inverse root mean square `[..., 1]` (`rms_statistics`): a read of
    the normalized rows (`unweighted_rmsnorm`) through a product with them, the inverse multiplying the
    product's sums, so no normalized copy of the rows is formed."""
    wide = widened(x)
    return wide, rms_statistics(wide, eps)[1]


class StepGate(nn.Module):
    """A scalar per token from the normalized block input and proposed change.
    The two queries start at zero, giving every token the same initial logit of two."""

    rows: int
    features: int
    norm_eps: float = 1e-6

    @nn.compact
    def __call__(self, entered, delta, weights):
        wi = _whole(_vectors(self, "gate_in", self.rows, self.features))
        ws = _whole(_vectors(self, "gate_step", self.rows, self.features))
        b = self.param("gate_bias", nn.initializers.constant(2.0), (self.rows,), jnp.float32)
        bias = constrained(b, jax.sharding.PartitionSpec())
        return _gate(entered, delta, weights, wi, ws, bias, self.norm_eps)


@functools.partial(jax.checkpoint, static_argnums=(6,))
def _gate(entered, delta, weights, wi, ws, bias, eps):
    weights = over_streams(weights, entered.ndim)

    def score(x, query):
        # The normalized rows' dot with the query, the inverse RMS factored out of its sum.
        rows, inverse = _rows_and_inverse(x, eps)
        return jnp.sum(rows * mixed_table(weights, query), axis=-1) * inverse[..., 0]

    logits = (score(entered, wi) + score(delta, ws)) * (entered.shape[-1] ** -0.5)
    return logistic(logits + mixed_table(weights, bias))[..., None].astype(delta.dtype)


def transition_bottleneck(features: int, rank: int = 0) -> int:
    """Bottleneck width of `PassTransition`: explicit `rank` when positive, else
    `max(min(64, features), min(features // 4, 512))`."""
    return rank if rank > 0 else max(min(64, features), min(features // 4, 512))


class PassTransition(nn.Module):
    """Local pass-boundary transition block (HelixLoop Local, arXiv 2612.24497v1 Eq. 2-3): reads the
    accumulated trajectory state (`anchor + incoming_offsets`) and the current pass's summed sub-block
    increment, projects through a per-knot gated bottleneck, and produces zero-initialized per-knot offset
    rescale `dg = tanh(...)` (`g = 1 + dg`) and pass-exit shift `u`. Applied on later passes (`r >= 2`,
    matching `StepGate` and `ResidualReads`) and starts identically at `(0, 0)` so step-0 passes preserve
    the pretrained decoder bit-for-bit."""

    rows: int
    features: int
    rank: int = 0
    norm_eps: float = 1e-6

    def setup(self):
        width = self.features
        hidden = transition_bottleneck(width, self.rank)
        self.bottleneck = hidden
        self.proj = self.param(
            'proj',
            declared(nn.initializers.normal((2 * width) ** -0.5), (LOOP_ROWS, 'embed', None)),
            (self.rows, 2 * width, 5 * hidden),
            jnp.float32,
        )
        self.scale_out = self.param(
            'scale_out',
            declared(nn.initializers.zeros, (LOOP_ROWS, None, 'embed')),
            (self.rows, hidden, width),
            jnp.float32,
        )
        self.shift_out = self.param(
            'shift_out',
            declared(nn.initializers.zeros, (LOOP_ROWS, None, 'embed')),
            (self.rows, hidden, width),
            jnp.float32,
        )

    def encode(self, summary: jax.Array, delta: jax.Array, weights: RowWeights,
               compute_dtype: DTypeLike | None = None) -> jax.Array:
        compute = jnp.dtype(delta.dtype if compute_dtype is None else compute_dtype)
        proj = constrained(self.proj, jax.sharding.PartitionSpec())
        return _transition_features(summary, delta, weights, proj, self.norm_eps, compute)

    def decode(self, features: jax.Array, weights: RowWeights,
               compute_dtype: DTypeLike | None = None) -> tuple[jax.Array, jax.Array]:
        compute = jnp.dtype(features.dtype if compute_dtype is None else compute_dtype)
        scale_out = constrained(self.scale_out, jax.sharding.PartitionSpec())
        shift_out = constrained(self.shift_out, jax.sharding.PartitionSpec())
        return _transition_decode(features, weights, scale_out, shift_out, compute)

    def __call__(self, summary: jax.Array, delta: jax.Array, weights: RowWeights,
                 compute_dtype: DTypeLike | None = None) -> tuple[jax.Array, jax.Array]:
        compute = delta.dtype if compute_dtype is None else compute_dtype
        return self.decode(self.encode(summary, delta, weights, compute), weights, compute)


@functools.partial(jax.checkpoint, static_argnums=(4, 5))
def _transition_features(summary: jax.Array, delta: jax.Array, weights: RowWeights, proj: jax.Array,
                         eps: float, compute: jnp.dtype) -> jax.Array:
    wide = at_least_fp32(delta.dtype)
    s_wide, s_inv = _rows_and_inverse(summary, eps)
    d_wide, d_inv = _rows_and_inverse(delta, eps)
    joined = jnp.concatenate([s_wide * s_inv, d_wide * d_inv], axis=-1)
    w_arr, p_rows = weighed_rows(weights, proj)
    w_arr = jnp.asarray(w_arr, wide)
    if w_arr.ndim == 1:
        wp = jnp.tensordot(w_arr, p_rows.astype(wide), axes=1)
        hidden = accumulated(jnp.matmul, joined.astype(compute), wp.astype(compute)).astype(wide)
    else:
        w_s = over_streams(w_arr, joined.ndim)
        p_w = p_rows.astype(wide)
        knots, in_dim, out_dim = p_w.shape
        p_flat = jnp.swapaxes(p_w, 0, 1).reshape(in_dim, knots * out_dim)
        proj_k = jnp.matmul(joined, p_flat).reshape(*joined.shape[:-1], knots, out_dim)
        hidden = jnp.sum(proj_k * w_s[..., :, None], axis=-2)
    q, k, v, c, beta_logit = jnp.split(hidden, 5, axis=-1)
    beta = logistic(beta_logit)
    return beta * (silu(q) * v) + (1.0 - beta) * k + c


@functools.partial(jax.checkpoint, static_argnums=(4,))
def _transition_decode(features: jax.Array, weights: RowWeights, scale_out: jax.Array, shift_out: jax.Array,
                       compute: jnp.dtype) -> tuple[jax.Array, jax.Array]:
    wide = at_least_fp32(features.dtype)
    w_arr, (s_rows, u_rows) = weighed_rows(weights, (scale_out, shift_out))
    w_arr = jnp.asarray(w_arr, wide)
    if w_arr.ndim == 1:
        both_rows = jnp.concatenate([s_rows.astype(wide), u_rows.astype(wide)], axis=-1)
        w_both = jnp.tensordot(w_arr, both_rows, axes=1)
        both = accumulated(jnp.matmul, features.astype(compute), w_both.astype(compute)).astype(wide)
        dg, shift = jnp.split(both, 2, axis=-1)
    else:
        w_s = over_streams(w_arr, features.ndim)
        feat_w = features.astype(wide)
        knots, rank_dim, width = s_rows.shape
        weighed = feat_w[..., None, :] * w_s[..., :, None]
        feat_k = weighed.reshape(*weighed.shape[:-2], knots * rank_dim)
        both_w = jnp.concatenate([s_rows.astype(wide), u_rows.astype(wide)], axis=-1).reshape(
            knots * rank_dim, 2 * width)
        dg, shift = jnp.split(jnp.matmul(feat_k, both_w), 2, axis=-1)
    return jnp.tanh(dg), shift


WRITE_CONTROL_KEY = "__loop_write_control__"
"""Internal `kv_store` key carrying one layer's `WriteSlot` into an attention mixer's output projection and
returning that layer's controlled pre-projection context back across `DecoderBlock._rematted`."""

WRITE_GATE_RANK = 16
"""DeltaLoop §3.2 bottleneck rank for the channel gate over `(u_delta, feat)`."""


def write_gate_rank(num_heads: int, head_dim: int) -> int:
    """Effective bottleneck width for `WriteController`'s rank-16 SiLU channel gate."""
    return min(WRITE_GATE_RANK, num_heads * head_dim)


class WriteTables(NamedTuple):
    """Per-layer `WriteController` tables stacked across knots/rows."""

    w_beta: jax.Array
    b_beta: jax.Array
    w_gate_u: jax.Array
    w_gate_f: jax.Array
    b_gate_1: jax.Array
    w_gate_out: jax.Array
    b_gate_out: jax.Array
    s_logit: jax.Array


@struct.dataclass
class WriteSlot:
    """One attention layer's write-control input (`kv_store[WRITE_CONTROL_KEY]`), a prior and tables a write
    site of it (`WriteSite`, its sites' `names`, `(None,)` for a layer of one): `prior=None` on pass 1
    records each site's raw pre-output context unchanged; a site's prior `[B, S, H, d_h]` on later passes
    applies zero-init retrofit DeltaLoop directional erasure, rank-16 SiLU channel gating, and
    scale-anchored RMS stabilization. Each site's attention leaves its carried context in `written`, its
    place's, which the layer's write is. `branch` is the path of the branch the call runs in below the
    layer's mixer (`in_branch`), which names the site an attention there writes. Its `names`, `branch` and
    `eps` are static, as `control_attention_write`'s program takes them, wherever the slot is traced (a
    remat rung's operands, which hold the store it rides in)."""

    prior: tuple[jax.Array, ...] | None
    tables: tuple[WriteTables, ...] | None
    weights: RowWeights | None
    names: tuple[str | None, ...] = struct.field(pytree_node=False, default=(None,))
    written: tuple[jax.Array | None, ...] = ()
    eps: float = struct.field(pytree_node=False, default=1e-6)
    branch: tuple[str, ...] = struct.field(pytree_node=False, default=())

    @property
    def site(self) -> int:
        """The place of the site the call's attention writes: its branch's path (`site_name`; any for a
        layer of one)."""
        return 0 if self.names == (None,) else self.names.index(site_name(self.branch))


def site_name(path: Sequence[str]) -> str:
    """A write site's name: its attention's branch path below its layer's mixer, each branch below the one
    holding it (`WriteSite.name`), as a parallel layer names its routed sites (`routed_children`)."""
    return "/".join(path)


def in_branch[Out](store: dict | None, branch: str, run: Callable[[], Out]) -> Out:
    """`run()`, a parallel layer's `branch` called over the layer's `store`: the write slot it carries
    (`WRITE_CONTROL_KEY`) placed in the branch for the call (`WriteSlot.branch`), so an attention there
    writes the site its path names, and back at the layer's place after it."""
    if store is None or (slot := store.get(WRITE_CONTROL_KEY)) is None:
        return run()
    store[WRITE_CONTROL_KEY] = dataclasses.replace(slot, branch=(*slot.branch, branch))
    out = run()
    store[WRITE_CONTROL_KEY] = dataclasses.replace(store[WRITE_CONTROL_KEY], branch=slot.branch)
    return out


def flatten_periodic_writes(stacked: tuple[jax.Array, ...], repeats: int) -> tuple[jax.Array, ...]:
    """Flatten a periodic scan's `k_sub` stacked outputs (each `[repeats, B, S, H_j, d_j]`) back into flat
    layer order (`repeats * k_sub` arrays of shape `[B, S, H_j, d_j]`)."""
    per_slot = [split_slots(arr) for arr in stacked]
    return tuple(per_slot[j][r] for r in range(repeats) for j in range(len(per_slot)))


@struct.dataclass
class WriteSpec:
    """Write-control inputs for a span or run of layers (`decoder_stack._scanned_runs`): `positions` maps
    each relative layer offset to its index in `prior`/`tables` (`-1` for non-attention layers), `prior` is
    a tuple of `k` `[B, S, H_j, d_j]` arrays (or `[repeats, B, S, H_j, d_j]` when periodic, or None on pass
    1), and `tables` is a tuple of `k` `WriteTables` matching `prior`'s leading axes (or None on pass 1)."""

    positions: tuple[int, ...] = struct.field(pytree_node=False)
    prior: tuple[tuple[jax.Array, ...], ...] | None = None
    tables: tuple[tuple[WriteTables, ...], ...] | None = None
    weights: Any = None
    eps: float = struct.field(pytree_node=False, default=1e-6)
    scanned_span: bool = struct.field(pytree_node=False, default=False)
    names: tuple[tuple[str | None, ...], ...] = struct.field(pytree_node=False, default=())
    """Each controlled layer's write sites (`WriteSlot.names`), in `prior`'s and `tables`' order."""

    def slot(self, relative_index: int) -> WriteSlot | None:
        pos = self.positions[relative_index]
        if pos < 0:
            return None
        prior = None if self.prior is None else self.prior[pos]
        tables = None if self.tables is None else self.tables[pos]
        return WriteSlot(prior, tables, self.weights, self.names[pos], eps=self.eps)

    def at(self, prior: tuple[jax.Array, ...] | None, tables: tuple[WriteTables, ...] | None) -> WriteSpec:
        """The spec over the same layers, its controlled layers' priors and tables `prior` and `tables`
        (an iteration's of a scanned run's stacked ones)."""
        return dataclasses.replace(self, prior=prior, tables=tables)

    def window(self, start: int, period: int) -> WriteSpec | None:
        """The spec of the `period` layers from `start`, relative to them; None where it controls none."""
        controlled = tuple(offset for offset in range(period) if self.positions[start + offset] >= 0)
        if not controlled:
            return None
        slots = [self.positions[start + offset] for offset in controlled]
        positions = tuple(controlled.index(at) if at in controlled else -1 for at in range(period))
        return WriteSpec(positions, None if self.prior is None else tuple(self.prior[slot] for slot in slots),
                         None if self.tables is None else tuple(self.tables[slot] for slot in slots),
                         self.weights, self.eps, names=tuple(self.names[slot] for slot in slots))

    def run(self, start: int, period: int, repeats: int) -> WriteSpec | None:
        """The spec of a scanned run from `start` of `repeats` periods of `period` layers, relative to its
        period (`window`), each controlled layer's prior and tables over the repeats stacked on a leading
        axis; None where it controls none. Every period controls the same layers, as a scan's body is one
        period's."""
        windows = [self.window(start + repeat * period, period) for repeat in range(repeats)]
        first = windows[0]
        if len({None if each is None else (each.positions, each.names) for each in windows}) > 1:
            raise ValueError(f"a scanned run's periods control different layers: {self.positions}")
        if first is None:
            return None
        return first.at(*jax.tree.map(lambda *rows: jnp.stack(rows),
                                      *((each.prior, each.tables) for each in windows if each is not None)))


class WriteCarry(NamedTuple):
    """Output of a stack call that collected attention pre-projection writes beside its stream: a write a
    site, in its layers' and their sites' order (`WriteSlot.written`)."""

    stream: jax.Array
    writes: tuple[jax.Array, ...]


class WriteController(nn.Module):
    """Zero-initialized retrofit form of DeltaLoop pre-output-projection write control (arXiv 2612.22671v1
    §3.2): pass 1 bypasses untouched for exact step-0 pretrained parity, and later passes apply
    scale-anchored RMS stabilization (`s_logit`), signed directional soft erasure of the prior pass's aligned
    component (`w_beta`, `b_beta`), and DeltaLoop's rank-16 SiLU channel gate over `(u_delta, feat)`
    (`w_gate_u`, `w_gate_f`, `b_gate_1`, zero-init `w_gate_out`, `b_gate_out`)."""

    rows: int
    num_heads: int
    head_dim: int
    norm_eps: float = 1e-6

    def setup(self):
        heads, width = self.num_heads, self.head_dim
        total_dim = heads * width
        feat = 3 * heads
        gate_r = write_gate_rank(heads, width)
        self.gate_rank = gate_r
        axes = (LOOP_ROWS, None, None)
        vec_axes = (LOOP_ROWS, None)
        self.w_beta = self.param('w_beta', declared(nn.initializers.zeros, axes),
                                 (self.rows, feat, heads), jnp.float32)
        self.b_beta = self.param('b_beta', declared(nn.initializers.zeros, vec_axes),
                                 (self.rows, heads), jnp.float32)
        self.w_gate_u = self.param('w_gate_u', declared(nn.initializers.normal(total_dim ** -0.5), axes),
                                   (self.rows, total_dim, gate_r), jnp.float32)
        self.w_gate_f = self.param('w_gate_f', declared(nn.initializers.normal(feat ** -0.5), axes),
                                   (self.rows, feat, gate_r), jnp.float32)
        self.b_gate_1 = self.param('b_gate_1', declared(nn.initializers.zeros, vec_axes),
                                   (self.rows, gate_r), jnp.float32)
        self.w_gate_out = self.param('w_gate_out', declared(nn.initializers.zeros, axes),
                                     (self.rows, gate_r, total_dim), jnp.float32)
        self.b_gate_out = self.param('b_gate_out', declared(nn.initializers.zeros, vec_axes),
                                     (self.rows, total_dim), jnp.float32)
        self.s_logit = self.param('s_logit', declared(nn.initializers.zeros, vec_axes),
                                  (self.rows, 1), jnp.float32)

    def read_parameters(self) -> WriteTables:
        whole = jax.sharding.PartitionSpec()
        return WriteTables(
            constrained(self.w_beta, whole),
            constrained(self.b_beta, whole),
            constrained(self.w_gate_u, whole),
            constrained(self.w_gate_f, whole),
            constrained(self.b_gate_1, whole),
            constrained(self.w_gate_out, whole),
            constrained(self.b_gate_out, whole),
            constrained(self.s_logit, whole),
        )

    def __call__(self, context: jax.Array, prior: jax.Array | None,
                 weights: RowWeights) -> tuple[jax.Array, jax.Array]:
        slot = WriteSlot(None if prior is None else (prior,), (self.read_parameters(),), weights,
                         eps=self.norm_eps)
        out, _ = control_attention_write(context, slot)
        # The site's write is its controlled context (`control_attention_write`).
        return out, out


def control_attention_write(context: jax.Array, slot: WriteSlot) -> tuple[jax.Array, WriteSlot]:
    """Apply `slot`'s DeltaLoop pre-output write control to `context` `[B, S, H, d_h]` at the site the call's
    attention writes (`WriteSlot.site`), returning the controlled context and the slot with it carried as
    that site's write (`WriteSlot.written`)."""
    at = slot.site
    if slot.prior is None:
        out = context
    else:
        assert slot.tables is not None and slot.weights is not None
        out = _write_controlled(context, slot.prior[at], slot.tables[at], slot.weights, slot.eps)
    held = slot.written or (None,) * len(slot.names)
    return out, dataclasses.replace(slot, written=(*held[:at], out, *held[at + 1:]))


@functools.partial(jax.checkpoint, static_argnums=(4,))
def _write_controlled(context: jax.Array, prior: jax.Array, tables: WriteTables, weights: RowWeights,
                      eps: float) -> jax.Array:
    wide = at_least_fp32(context.dtype)
    c = context.astype(wide)
    p = prior.astype(wide)
    ms_c = jnp.mean(c * c, axis=-1, keepdims=True)
    ms_p = jnp.mean(p * p, axis=-1, keepdims=True)
    n_c = jnp.sqrt(ms_c + eps)
    n_p = jnp.sqrt(ms_p + eps)
    p_hat = p / n_p
    cos_cp = jnp.mean(c * p_hat, axis=-1, keepdims=True) / n_c
    # Gather only the tiny [B, S, H] per-head statistics when Explicit TP splits the head axis.
    ms_c_all = whole_along(ms_c[..., 0], 2)
    ms_p_all = whole_along(ms_p[..., 0], 2)
    n_c_all = jnp.sqrt(ms_c_all + eps)
    n_p_all = jnp.sqrt(ms_p_all + eps)
    cos_all = whole_along(cos_cp[..., 0], 2)
    rho_c = jnp.sqrt(jnp.mean(ms_c_all, axis=-1, keepdims=True) + eps)[..., None]
    rho_p = jnp.sqrt(jnp.mean(ms_p_all, axis=-1, keepdims=True) + eps)[..., None]
    feat = jnp.concatenate([jnp.log(n_c_all), jnp.log(n_p_all), cos_all], axis=-1)
    knots, t = weighed_rows(weights, tables)
    knots = jnp.asarray(knots, wide)
    if knots.ndim == 1:
        # One call's knot weights weigh each table once: a single knot of unit weight on every row.
        t = jax.tree.map(lambda table: jnp.tensordot(knots, table.astype(wide), axes=1)[None], t)
        knots = jnp.ones((*c.shape[:2], 1), wide)
    heads, head_dim = c.shape[2], c.shape[3]
    w_gate_u = t.w_gate_u.astype(wide).reshape(t.w_gate_u.shape[0], heads, head_dim, -1)
    w_gate_out = t.w_gate_out.astype(wide).reshape(t.w_gate_out.shape[0], -1, heads, head_dim)
    b_gate_out = t.b_gate_out.astype(wide).reshape(t.b_gate_out.shape[0], heads, head_dim)
    beta = jnp.einsum('bsi,kih->bskh', feat, t.w_beta.astype(wide)) + t.b_beta.astype(wide)
    beta = jnp.tanh(jnp.sum(beta * knots[..., None], axis=-2))[..., None]
    s_val = jnp.tanh(jnp.matmul(knots, t.s_logit.astype(wide)))[..., None]
    rows = None
    placed = explicit_placement(jax.typeof(c))
    entries = None if placed is None else spec_partitions(placed.spec, c.ndim)
    if placed is not None and entries is not None and entries[2] is not None:
        # Under Explicit tensor parallelism each device contracts its own heads and reduces only the gate's
        # rank, `[B, S, R]`, rather than gathering the whole `[B, S, H, d_h]` activation.
        head = entries[2]

        def by_heads(table: jax.Array, axis: int) -> jax.Array:
            parts = [None] * table.ndim
            parts[axis] = head
            spec = jax.sharding.PartitionSpec(*parts)
            return jax.sharding.reshard(table, jax.sharding.NamedSharding(placed.mesh, spec))

        beta = jax.sharding.reshard(
            beta, jax.sharding.NamedSharding(placed.mesh, with_partitions(placed.spec, (*entries[:3], None))))
        w_gate_u, w_gate_out = by_heads(w_gate_u, 1), by_heads(w_gate_out, 2)
        b_gate_out = by_heads(b_gate_out, 1)
        rows = jax.sharding.NamedSharding(placed.mesh,
                                          with_partitions(placed.spec, (entries[0], entries[1], None, None)))
    log_ratio = jnp.clip(jnp.log(rho_p) - jnp.log(rho_c), -6.0, 6.0)
    scale = jnp.exp(s_val * log_ratio)
    u_base = scale * c
    proj = jnp.mean(u_base * p_hat, axis=-1, keepdims=True)
    u_delta = u_base - beta * proj * p_hat
    hidden = (jnp.einsum('bshd,khdr->bskr', u_delta, w_gate_u, out_sharding=rows)
              + jnp.einsum('bsf,kfr->bskr', feat, t.w_gate_f.astype(wide)) + t.b_gate_1.astype(wide))
    gate = silu(jnp.sum(hidden * knots[..., None], axis=-2))
    from .kernels.mixed_sources import knot_mix

    k_count, rank_dim = w_gate_out.shape[:2]
    weighed_gate = gate[:, :, None, :] * knots[:, :, :, None]
    gate_k = weighed_gate.reshape(*weighed_gate.shape[:-2], k_count * rank_dim)
    w_out_k = w_gate_out.reshape(k_count * rank_dim, heads, head_dim)
    bias_k = knot_mix(knots, b_gate_out)
    dg = jnp.tanh(jnp.einsum('bsm,mhd->bshd', gate_k, w_out_k) + bias_k)
    return (u_delta + dg * u_delta).astype(context.dtype)


@runtime_checkable
class WriteControlled(Protocol):
    """A mixer whose attention forms its heads' context before its output projection, which write control
    reads and moves (`WriteController`): its heads and their width there."""

    @property
    def write_control_shape(self) -> tuple[int, int]: ...


@runtime_checkable
class BranchedMixer(Protocol):
    """A mixer of several branches over one call (`mixers.parallel.ParallelMixers`), each reading the
    layer's store (`MixerCall.kv_store`) as the layer does: its branches' mixers, unbound, by name."""

    def branch_mixers(self) -> Mapping[str, nn.Module]: ...


class WriteSite(NamedTuple):
    """An attention a loop's write control steers (`WriteController`): its `layer`, its `name` where its
    layer's mixer holds more than one such site (`site_name`, its branch path below the mixer), None where it
    holds one, its heads and their width before its output projection, and its controller's module name
    (`controllers`)."""

    layer: int
    name: str | None
    heads: int
    width: int
    controller: str


def controllers(layer: int, paths: Sequence[tuple[str, ...]]) -> list[str]:
    """The controller module names of a layer's write sites, at their branch `paths` below its mixer
    (`_write_leaves`): its layer's alone for a layer of one (`WRITE_SITES`); each its layer's and its
    attention's own name (its path's last) where no two of the layer's share one, the names releases and
    checkpoints hold them by (`interop.loop_release`); else each its layer's and its whole path, each
    branch's name after its length (`5-first_9-attention`), so no two paths name one controller, a nested
    branch's and a sibling's of underscores among them (`left/q`, `left_q`)."""
    if len(paths) == 1:
        return [f"{WRITE_SITES}{layer}"]
    if len({path[-1] for path in paths}) == len(paths):
        return [f"{WRITE_SITES}{layer}_{path[-1]}" for path in paths]
    return [f"{WRITE_SITES}{layer}_" + "_".join(f"{len(name)}-{name}" for name in path) for path in paths]


def _write_leaves(mixer: nn.Module) -> list[tuple[tuple[str, ...], tuple[int, int]]]:
    """The attentions write control reads at a layer's `mixer`, each its branch path below the mixer and its
    heads and width: its own (`WriteControlled`, the empty path), or each branch's that holds one, below the
    branch's name (`BranchedMixer`), a branch of branches' each below both."""
    if isinstance(mixer, WriteControlled):
        return [((), mixer.write_control_shape)]
    if isinstance(mixer, BranchedMixer):
        return [((name, *path), shape) for name, branch in mixer.branch_mixers().items()
                for path, shape in _write_leaves(branch)]
    return []


@runtime_checkable
class LayerMixers(Protocol):
    """A loop's owner whose layers each run a mixer it names (`CausalTransformer.mixers_in`, its layer plan
    resolved once): the sites whose writes write control steers (`write_sites`)."""

    def mixers_in(self, span: tuple[int, int]) -> tuple[nn.Module, ...]: ...


def write_sites(model: nn.Module, span: tuple[int, int]) -> tuple[WriteSite, ...]:
    """Each attention in `span`'s layers whose write control reads (`_write_leaves`), a site each, in layer
    order: what a loop's setup builds a controller of and its counts count alike; refused for an owner whose
    layers name no mixer (a DiT's blocks, a U-Net stage's), which holds no write site."""
    if not isinstance(model, LayerMixers):
        raise ValueError(f"ResidualReads(write_control=True) steers the writes of a decoder's attention "
                         f"layers, and {type(model).__name__}'s layers name no mixer that writes")
    sites = []
    for layer, mixer in zip(range(*span), model.mixers_in(span), strict=True):
        leaves = _write_leaves(mixer)
        named = controllers(layer, [path for path, _ in leaves])
        sites += [WriteSite(layer, None if len(leaves) == 1 else site_name(path), *shape, controller)
                  for (path, shape), controller in zip(leaves, named, strict=True)]
    return tuple(sites)


class CrossPassMemory(nn.Module):
    """Read one summary of the previous lanes. Before a pass reads them, mix them by Sinkhorn normalization,
    then move each toward the offset sum the pass before wrote (`MemoryBank.pending`) at a learned rate. One
    lane is a gated running mean: read whole, it has no other to mix with, so it holds no readout or mixing
    parameters and runs no Sinkhorn.

    The read weighs the reads' `rows`; the update, the row of the pass that applies it among its
    `update_rows` (`ResidualReads.memory_rows`, a time read's knots whatever its step), so each row of its
    tables (`update_rate_<row>`, `update_mix_<row>_<lane>`) is one a pass reading the memory trains; a
    checkpoint written while the update took the writing pass's row (`beta_bias_<row>`,
    `mix_bias_<row>_<lane>`) restores into them (`legacy_tables`, row 17119).

    It mixes at its `mixed` update rows alone, those some update finds lanes a pass moved at: an update
    reading the zero lanes the first pass leaves mixes nothing, so no input would train a mixing row only it
    reads (row 17116), which it holds none of, its mixing there the zero bias's; with none, it holds no mixer
    and its rates read no lane's query, the lanes it moves holding none."""

    rows: int
    update_rows: int
    lanes: int
    features: int
    norm_eps: float = 1e-6
    sinkhorn_iters: int = 10
    mixed: tuple[int, ...] | None = None
    """The update rows some update reads populated lanes at (`ResidualReads.memory_mixed`,
    `cross_pass.CrossPass.memory_mixed`); None, every one."""
    knots: tuple[int, ...] | None = None
    """The clock's knot each row stands for, which names its tables (`update_rate_<knot>`, `pre_bias_<knot>`,
    `update_mix_<knot>_<lane>`: a message loop's, `cross_pass.CrossPass.clock_rows`, its rows and update rows
    alike), so a table is its knot's whatever rows a loop holds (row 17181); None, each row its index."""

    def setup(self):
        if self.knots is not None and not len(self.knots) == self.rows == self.update_rows:
            raise ValueError(f"a memory's knots name its rows and update rows alike, got {len(self.knots)} "
                             f"knots for {self.rows} and {self.update_rows}")
        count, mixed, knots = self.lanes, self.mixed_rows, self.knots
        named = (lambda row: row) if knots is None else knots.__getitem__
        self.beta = _vectors(self, "q_beta", count, self.features) if mixed else None
        # Start fast and slow lanes at distinct rates, and the mixer near the identity.
        rates = np.linspace(1.73, -2.20, count, dtype=np.float32) if count > 1 else np.zeros(1, np.float32)
        self.rate_bias = _vectors(self, "update_rate", self.update_rows, count,
                                  nn.initializers.constant(rates), names=knots)
        if count > 1:
            self.pre = _vectors(self, "q_pre", count, self.features)
            self.pre_bias = _vectors(self, "pre_bias", self.rows, count, names=knots)
        if count > 1 and mixed:
            self.mix = tuple(_vectors(self, f"q_mix_{i}", count, self.features) for i in range(count))
            identity = 2 * np.eye(count, dtype=np.float32)
            self.mix_bias = tuple(tuple(self.param(
                f"update_mix_{named(r)}_{i}", nn.initializers.constant(row), (count,), jnp.float32)
                for i, row in enumerate(identity)) for r in mixed)

    @property
    def mixed_rows(self) -> tuple[int, ...]:
        """The update rows it mixes at (`mixed`)."""
        return tuple(range(self.update_rows)) if self.mixed is None else tuple(self.mixed)

    def _read_tensors(self):
        return _whole(self.pre), _whole(self.pre_bias)

    def _update_tensors(self):
        mixed = self.mixed_rows
        if self.lanes == 1 or not mixed:
            mix, mix_bias = None, None
        else:
            # A row no update mixes populated lanes at holds a zero mixing bias: the lanes it mixes are zero.
            held = dict(zip(mixed, map(_whole, self.mix_bias), strict=True))
            zero = jnp.zeros((self.lanes, self.lanes), jnp.float32)
            mix = _whole(tuple(map(_whole, self.mix)))
            mix_bias = _whole(tuple(held.get(row, zero) for row in range(self.update_rows)))
        query = _whole(self.beta) if mixed else jnp.zeros((self.lanes, self.features), jnp.float32)
        return query, _whole(self.rate_bias), mix, mix_bias

    def read(self, lanes, weights):
        if self.lanes == 1:
            return lanes[0]
        pre, pre_bias = self._read_tensors()
        return _memory_read(lanes, weights, pre, pre_bias, self.norm_eps)

    def update(self, lanes, total, weights):
        """`lanes` moved toward the `total` `[..., D]` the pass before wrote, at the update row `weights`
        `[..., update_rows]` of the pass about to read them."""
        query, rate_bias, mix, mix_bias = self._update_tensors()
        return _memory_update(lanes, total, weights, query, rate_bias, mix, mix_bias,
                              self.norm_eps, self.sinkhorn_iters)

    def replayed_read(self, points: tuple[jax.Array | SpanOffsets, ...], mem_weights: tuple[RowWeights, ...],
                      read_weights: RowWeights, dtype: jnp.dtype, lanes_ndim: int, *,
                      stop_after: int | None = None) -> jax.Array:
        """Replay updates from initial zero lanes across `points`/`mem_weights` inside fused checkpoints and
        return only the final `read` summary so no `[lanes, ...]` bank is retained across passes."""
        qb, bb, qm, bm = self._update_tensors()
        pre, pre_bias = self._read_tensors()
        dt = jnp.dtype(dtype)
        body = functools.partial(
            _replayed_memory_body, dtype=dt, eps=self.norm_eps, iterations=self.sinkhorn_iters,
            lanes_ndim=lanes_ndim, stop_after=stop_after)
        fwd = functools.partial(
            _replayed_memory_forward, dtype=dt, eps=self.norm_eps, iterations=self.sinkhorn_iters,
            lanes_ndim=lanes_ndim, stop_after=stop_after)
        pull = functools.partial(
            _replayed_memory_pulled, dtype=dt, eps=self.norm_eps, iterations=self.sinkhorn_iters,
            lanes_ndim=lanes_ndim, stop_after=stop_after)
        return bind(
            Statement(
                "test_replayed_cross_pass_memory_matches_forward_gradients_and_drops_carried_sm103_lanes",
                meaning=body),
            Realization(body, kind=KernelGlue(), forward=fwd, pulled=pull),
        )(points, mem_weights, read_weights, qb, bb, qm, bm, pre, pre_bias)


_TABLE = re.compile(r"update_(rate|mix)_(\d+)(_\d+)?")
_LEGACY = {"rate": "beta_bias", "mix": "mix_bias"}


def legacy_tables(names: Collection[str], stored: Collection[str]) -> dict[str, str]:
    """The tables of a memory (`CrossPassMemory`) among a module's leaf `names` (its parameters', or an
    optimizer moment's mirror of them) that a checkpoint holding `stored` there wrote under the names a Dew
    gave them while its update took the writing pass's row: each by the name it is held under,
    `update_rate_<k>` as `beta_bias_<k s>` and `update_mix_<k>_<lane>` as `mix_bias_<k s>_<lane>`, `s` the
    read rows a knot then held (a shortcut's two, its iterative row first), so a run resumes such a
    checkpoint, each update row from what its knot's first row learned (row 17119); none where `stored`
    holds the tables under their own names, or holds none. The knots are the step's rows over the template's
    last knot and one (a knot names its table, `CrossPassMemory.knots`, the last always among them): a
    message loop's memory of a knot no count reaches, its rows a knot each, maps its held knots alone."""
    knots = [int(found[2]) for name in names if (found := _TABLE.fullmatch(name)) and found[1] == "rate"]
    rows = sum(1 for name in stored if re.fullmatch(r"beta_bias_\d+", name))
    if not knots or not rows or rows % (max(knots) + 1):
        return {}
    step = rows // (max(knots) + 1)
    legacy = {}
    for name in names:
        if (found := _TABLE.fullmatch(name)) and name not in stored:
            kind, row, lane = found.groups()
            held = f"{_LEGACY[kind]}_{int(row) * step}{lane or ''}"
            if held in stored:
                legacy[name] = held
    return legacy


def legacy_named(name: str) -> bool:
    """Whether `name` is a memory table's under the names an earlier Dew gave them (`legacy_tables`)."""
    return re.fullmatch(rf"(?:{'|'.join(_LEGACY.values())})_\d+(?:_\d+)?", name) is not None


BRIDGE_CALIBRATION = frozenset({'align_matrix', 'align_src_mean', 'align_dst_mean', 'align_scale'})
"""A loop bridge's calibration (`LoopBridge`), held among the model's constants."""


def legacy_collections(path: Sequence[str], names: Mapping[str, tuple[int, ...]]
                       ) -> dict[str, tuple[tuple[str, ...], ...]]:
    """The module paths a checkpoint an earlier Dew wrote may hold each of a loop bridge's calibration leaves
    under (`BRIDGE_CALIBRATION`), among `names` (each leaf's shape by its name) of the template's module at
    `path`, a bridge among the model's constants (`('variables', 'constants', ..., 'loop_bridge')`): its
    parameters' (`params`, where a Dew that kept the calibration among them, stepped by its optimizer, held
    it), then a frozen split's (`dew.batch.FROZEN`, a run that froze its base, a LoRA run's, which a step
    records apart in its store), in that order and in `path`'s address space; none for any other module or
    leaf. A restore reads each from the first the step holds (`dew.checkpoints._legacy.Migration`), its
    optimizer's mirrors of it left out (row 19376)."""
    if tuple(path[-1:]) != (BRIDGE,) or 'constants' not in path[:-1]:
        return {}
    *outer, module = path
    at = outer.index('constants')
    held = tuple((*outer[:at], collection, *outer[at + 1:], module) for collection in ('params', FROZEN))
    return {name: held for name in names if name in BRIDGE_CALIBRATION}


def legacy_place(path: Sequence[str]) -> tuple[str, ...]:
    """Where the run holds the leaf a checkpoint holds at `path` (in its variables, from their collection): a
    loop bridge's calibration an earlier Dew held among its parameters or in a frozen split
    (`legacy_collections`' places) among its constants, every other leaf at `path` (row 19430)."""
    own = ('constants', *path[1:])
    *module, name = own
    return own if tuple(path[:-1]) in legacy_collections(module, {name: ()}).get(name, ()) else tuple(path)


def _lane_last(inverse):
    """Lanes' inverse RMS `[h, ..., 1]` laid out as their logits are, `[..., h]`."""
    return jnp.moveaxis(inverse[..., 0], 0, -1)


def _fused_lane_dots(lanes: jax.Array, queries: jax.Array, *, eps: float) -> jax.Array:
    """Normalized dot products `[*lead, H, J]` of local `lanes` `[H, *lead, D]` against `queries` `[H, J, D]`
    with small `J <= 8`: factors scalar `inv_rms` out of the matmul and uses a bound custom pullback that
    retains only `(inv, dots)` (`~6 MiB`), unrolling the tiny `J`-term cotangent sum so XLA fuses it with the
    norm term into one `bf16` kernel with zero `[H, R, D]` FP32 buffer and zero `while`/`DUS` chunk loops."""
    count, width = lanes.shape[0], lanes.shape[-1]
    lead = lanes.shape[1:-1]
    local_rows = math.prod(lead)
    num_q = queries.shape[1]
    wide = at_least_fp32(lanes.dtype, queries.dtype)
    inv_sqrt_d = width ** -0.5

    def meaning(lanes_in: jax.Array, queries_in: jax.Array) -> jax.Array:
        rows, inverse = _rows_and_inverse(lanes_in, eps)
        return (jnp.einsum('h...d,hjd->...hj', rows, queries_in.astype(wide))
                * _lane_last(inverse)[..., None] * inv_sqrt_d)

    def forward(lanes_in: jax.Array, queries_in: jax.Array):
        l3 = lanes_in.reshape(count, local_rows, width)
        rows_w = l3.astype(wide)
        inv = rms_statistics(rows_w, eps)[1]
        q_w = queries_in.astype(wide)
        raw = jnp.stack([jnp.sum(rows_w * q_w[:, j:j + 1, :], axis=-1) for j in range(num_q)], axis=-1)
        dots = raw * (inv * jnp.asarray(inv_sqrt_d, wide))
        out = jnp.moveaxis(dots, 0, -2).reshape(*lead, count, num_q)
        return out, (inv, dots)

    def pulled(saved, operands, cotangent, live):
        inv, dots = saved
        lanes_in, queries_in = operands
        l3 = lanes_in.reshape(count, local_rows, width)
        rows_w = l3.astype(wide)
        g = jnp.moveaxis(cotangent.reshape(local_rows, count, num_q), -2, 0).astype(wide)
        g_scaled = g * (inv * jnp.asarray(inv_sqrt_d, wide))
        outs: list[jax.Array] = []
        for operand in live:
            if operand == 0:
                q_w = queries_in.astype(wide)
                acc = g_scaled[:, :, 0:1] * q_w[:, 0:1, :]
                for j in range(1, num_q):
                    acc = acc + g_scaled[:, :, j:j + 1] * q_w[:, j:j + 1, :]
                norm_term = (inv * inv) * (
                    jnp.sum(g * dots, axis=-1, keepdims=True) * jnp.asarray(1.0 / width, wide))
                outs.append((acc - rows_w * norm_term).astype(lanes_in.dtype).reshape(lanes_in.shape))
            else:
                outs.append(jnp.stack(
                    [jnp.sum(g_scaled[:, :, j:j + 1] * rows_w, axis=1) for j in range(num_q)],
                    axis=1,
                ).astype(queries_in.dtype))
        return tuple(outs)

    def value(lanes_in: jax.Array, queries_in: jax.Array) -> jax.Array:
        return forward(lanes_in, queries_in)[0]

    return bind(
        Statement("test_replayed_cross_pass_memory_matches_forward_gradients_and_drops_carried_sm103_lanes",
                  meaning=meaning),
        Realization(value, kind=KernelGlue(), forward=forward, pulled=pulled),
    )(lanes, queries)


def _local_lane_dots(lanes: jax.Array, queries: jax.Array, eps: float) -> jax.Array:
    """Normalized dot products `[*lead, H, J]` of local `lanes` `[H, *lead, D]` against `queries` `[H, J, D]`
    under the shared `streaming_working_bytes` / `streaming_row_chunk` working-set policy."""
    count, width = lanes.shape[0], lanes.shape[-1]
    lead = lanes.shape[1:-1]
    local_rows = math.prod(lead)
    if 0 < queries.shape[1] <= 8:
        return _fused_lane_dots(lanes, queries, eps=eps)
    elem_bytes = max(4, jnp.dtype(lanes.dtype).itemsize)
    chunk_rows = streaming_row_chunk(local_rows, width * elem_bytes)
    scan_lanes = count > 1 and (chunk_rows < local_rows
                                or count * local_rows * width * elem_bytes > streaming_working_bytes())
    inv_sqrt_d = width ** -0.5
    if not scan_lanes and chunk_rows >= local_rows:
        rows, inverse = _rows_and_inverse(lanes, eps)
        return jnp.einsum('h...d,hjd->...hj', rows, queries) * _lane_last(inverse)[..., None] * inv_sqrt_d

    def one_slice(lane_sl: jax.Array, query: jax.Array) -> jax.Array:
        rows, inverse = _rows_and_inverse(lane_sl, eps)
        return jnp.einsum('td,jd->tj', rows, query) * inverse * inv_sqrt_d

    def per_lane(lane_2d: jax.Array, query: jax.Array) -> jax.Array:
        if chunk_rows >= local_rows:
            return one_slice(lane_2d, query)
        n_full = local_rows // chunk_rows
        full = n_full * chunk_rows

        @jax.checkpoint
        def step(_, chunk: jax.Array) -> tuple[tuple, jax.Array]:
            return (), one_slice(chunk, query)

        _, blocks = jax.lax.scan(step, (), lane_2d[:full].reshape(n_full, chunk_rows, width))
        out = blocks.reshape(full, queries.shape[1])
        if full < local_rows:
            tail = jax.checkpoint(one_slice)(lane_2d[full:], query)
            out = jnp.concatenate([out, tail], axis=0)
        return out

    lanes_3d = lanes.reshape(count, local_rows, width)
    if count == 1:
        dots = per_lane(lanes_3d[0], queries[0])[:, None, :]
    else:
        @jax.checkpoint
        def lane_step(_, pair: tuple[jax.Array, jax.Array]) -> tuple[tuple, jax.Array]:
            return (), per_lane(pair[0], pair[1])

        _, stacked = jax.lax.scan(lane_step, (), (lanes_3d, queries))
        dots = jnp.moveaxis(stacked, 0, 1)
    return dots.reshape(*lead, count, queries.shape[1])


def _lane_dots(lanes: jax.Array, queries: jax.Array, eps: float) -> jax.Array:
    """Normalized dot products `[*lead, H, J]` of `lanes` `[H, *lead, D]` against `queries` `[H, J, D]`,
    chunking within each device's local token shard via `manual_map` when Explicit axes split leading dims."""
    placed = explicit_placement(jax.typeof(lanes))
    if placed is not None:
        parts = spec_partitions(placed.spec, lanes.ndim)
        lead_parts = parts[1:-1]
        lead_axes = {ax for entry in lead_parts for ax in mesh_axes(entry)}
        q_placed = explicit_placement(jax.typeof(queries))
        q_axes = set() if q_placed is None else set(spec_axes(q_placed.spec))
        if lead_axes and parts[0] is None and parts[-1] is None and lead_axes.isdisjoint(q_axes):
            from .sharding import mapped_part

            q_spec = (jax.sharding.PartitionSpec() if q_placed is None
                      else mapped_part(q_placed.spec, lead_axes))
            lane_spec = jax.sharding.PartitionSpec(None, *lead_parts, None)
            out_spec = jax.sharding.PartitionSpec(*lead_parts, None, None)
            return manual_map(
                lambda l_loc, q_loc: _local_lane_dots(l_loc, q_loc, eps),
                (lane_spec, q_spec), out_spec, over=tuple(sorted(lead_axes)),
            )(lanes, queries)
    return _local_lane_dots(lanes, queries, eps)


def _memory_read_body(lanes, weights, query, bias, eps: float):
    weights = over_streams(weights, lanes.ndim - 1)
    logits = _lane_dots(lanes, query[:, None, :], eps)[..., 0] + mixed_table(weights, bias)
    return jnp.einsum('...h,h...d->...d', jax.nn.softmax(logits), lanes).astype(lanes.dtype)


_memory_read = functools.partial(jax.checkpoint, static_argnums=(4,))(_memory_read_body)


def _memory_update_body(lanes, total, weights, qb, bb, qm, bm, eps: float, iterations: int):
    from .hyper_connections import softmax_sinkhorn

    weights = over_streams(weights, lanes.ndim - 1)
    if qm is None:  # one lane, which no mixer has (`CrossPassMemory`)
        rate = logistic(_lane_dots(lanes, qb[:, None, :], eps)[..., 0] + mixed_table(weights, bb))
        return mixed_lanes(lanes, None, rate, total)
    q_all = jnp.concatenate([qb[:, None, :], qm], axis=1)
    all_dots = _lane_dots(lanes, q_all, eps)
    rate = logistic(all_dots[..., 0] + mixed_table(weights, bb))
    logits = all_dots[..., 1:] + mixed_table(weights, bm)
    axes = residual_axes(total)
    mixing = softmax_sinkhorn(logits, iterations, 1e-6, axes=(*axes[:-1], None, None))
    return _blended_lanes(lanes, mixing, rate, total, axes)


_memory_update = functools.partial(jax.checkpoint, static_argnums=(7, 8))(_memory_update_body)


def _point_total(point: jax.Array | SpanOffsets, lanes_ndim: int) -> jax.Array:
    """Extract the `[B, *tokens, ..., D]` offset sum from a carried `SpanOffsets`/`[blocks, ...]` point or a
    pre-summed `[B, ...]` total."""
    if isinstance(point, SpanOffsets):
        return point.total()
    if point.ndim == lanes_ndim:
        return point[0] if point.shape[0] == 1 else jnp.sum(point, axis=0)
    return point


def memory_history_entry(bank: MemoryBank, lanes_ndim: int, *, compact: bool,
                         stop: bool) -> jax.Array | SpanOffsets:
    """One history entry for `CrossPassMemory.replayed_read`: reuse `bank.point` directly when the next pass
    already retains it (`not compact`), else collapse multi-block points to their summed total first."""
    entry: jax.Array | SpanOffsets = (
        (bank.pending[0] if bank.pending is not None else _point_total(bank.point, lanes_ndim))
        if compact else bank.point)
    return jax.tree.map(jax.lax.stop_gradient, entry) if stop else entry


def _zero_lane_update(total: jax.Array, weights: RowWeights, bb: jax.Array, dtype: jnp.dtype) -> jax.Array:
    """First-pass update from all-zero lanes: `_lane_dots(0, q)` and `mixing @ 0` are identically zero in
    forward and reverse, so lane `i` is `logistic(bb_i) * total` cast to `dtype`."""
    w = over_streams(weights, total.ndim)
    rate = logistic(mixed_table(w, bb).astype(at_least_fp32(dtype)))
    beta = jnp.moveaxis(rate, -1, 0).reshape(
        rate.shape[-1], *(1,) * (total.ndim - rate.ndim), *rate.shape[:-1], 1)
    return (beta * total[None]).astype(dtype)


@functools.partial(jax.checkpoint, static_argnums=(8, 9, 10, 11, 12))
def _memory_update_from_zero(p0, mw0, p1, mw1, qb, bb, qm, bm,
                             dtype: jnp.dtype, eps: float, iterations: int, lanes_ndim: int,
                             stop_after: int | None):
    lanes = _zero_lane_update(_point_total(p0, lanes_ndim), mw0, bb, dtype)
    if stop_after == 0:
        lanes = jax.lax.stop_gradient(lanes)
    lanes = _memory_update_body(lanes, _point_total(p1, lanes_ndim), mw1, qb, bb, qm, bm, eps, iterations)
    if stop_after == 1:
        lanes = jax.lax.stop_gradient(lanes)
    return lanes


@functools.partial(jax.checkpoint, static_argnums=(10, 11, 12, 13))
def _memory_update_and_read(lanes, pt, mw, read_weights, qb, bb, qm, bm, pre, pre_bias,
                            eps: float, iterations: int, lanes_ndim: int, stop_after_here: bool):
    lanes = _memory_update_body(lanes, _point_total(pt, lanes_ndim), mw, qb, bb, qm, bm, eps, iterations)
    if stop_after_here:
        lanes = jax.lax.stop_gradient(lanes)
    return _memory_read_body(lanes, read_weights, pre, pre_bias, eps)


def _replayed_memory_body(points, mem_weights, read_weights, qb, bb, qm, bm, pre, pre_bias, *,
                          dtype: jnp.dtype, eps: float, iterations: int, lanes_ndim: int,
                          stop_after: int | None):
    if len(points) == 1:
        lanes = _zero_lane_update(_point_total(points[0], lanes_ndim), mem_weights[0], bb, dtype)
        if stop_after == 0:
            lanes = jax.lax.stop_gradient(lanes)
        return _memory_read_body(lanes, read_weights, pre, pre_bias, eps)
    if len(points) == 2:
        lanes = _zero_lane_update(_point_total(points[0], lanes_ndim), mem_weights[0], bb, dtype)
        if stop_after == 0:
            lanes = jax.lax.stop_gradient(lanes)
        lanes = _memory_update_body(
            lanes, _point_total(points[1], lanes_ndim), mem_weights[1], qb, bb, qm, bm, eps, iterations)
        if stop_after == 1:
            lanes = jax.lax.stop_gradient(lanes)
        return _memory_read_body(lanes, read_weights, pre, pre_bias, eps)
    lanes = _memory_update_from_zero(points[0], mem_weights[0], points[1], mem_weights[1],
                                     qb, bb, qm, bm, dtype, eps, iterations, lanes_ndim, stop_after)
    for index in range(2, len(points) - 1):
        total = _point_total(points[index], lanes_ndim)
        lanes = _memory_update(lanes, total, mem_weights[index], qb, bb, qm, bm, eps, iterations)
        if stop_after == index:
            lanes = jax.lax.stop_gradient(lanes)
    return _memory_update_and_read(lanes, points[-1], mem_weights[-1], read_weights,
                                   qb, bb, qm, bm, pre, pre_bias, eps, iterations, lanes_ndim,
                                   stop_after == len(points) - 1)


def _replayed_memory_forward(*operands, dtype: jnp.dtype, eps: float, iterations: int,
                             lanes_ndim: int, stop_after: int | None):
    return _replayed_memory_body(*operands, dtype=dtype, eps=eps, iterations=iterations,
                                 lanes_ndim=lanes_ndim, stop_after=stop_after), ()


def _replayed_memory_pulled(_saved, operands, cotangent, live, *, dtype: jnp.dtype, eps: float,
                            iterations: int, lanes_ndim: int, stop_after: int | None):
    # Gate replay on incoming `cotangent` (`with_cotangent_arrived`) and release live point cotangents only
    # after `loop_memory` parameter gradients (`operands[3:]`) finish (`with_gradients_formed_at`) so XLA
    # neither hoists replay into the later pass nor defers its lane buffers across the earlier pass's peak,
    # masking dead stopped cotangents out before the barrier so zero broadcasts are never materialized.
    body = functools.partial(_replayed_memory_body, dtype=dtype, eps=eps, iterations=iterations,
                             lanes_ndim=lanes_ndim, stop_after=stop_after)
    cotangent, operands = with_cotangent_arrived(cotangent, operands)
    _, back = jax.vjp(body, *operands)
    leaves, treedef = jax.tree.flatten(tuple(back(cotangent)))
    live_set = frozenset(live)
    masked = jax.tree.unflatten(treedef, [leaf if i in live_set else None for i, leaf in enumerate(leaves)])
    formed = with_gradients_formed_at(masked, (3, 4, 5, 6, 7, 8))
    by_index = dict(zip(sorted(live_set), jax.tree.leaves(formed), strict=True))
    return tuple(by_index[index] for index in live)


class MemoryReplay:
    """Per-pass cross-pass memory replayer for `_Passes.once`: retains only per-pass points and weights and
    replays `CrossPassMemory.update -> read` inside fused checkpoints so `[lanes, ...]` banks are never kept
    alive across passes."""

    def __init__(self, memory: CrossPassMemory, reads: ResidualReads, lanes: jax.Array, cut: int | None):
        self._memory = memory
        self._reads = reads
        self._empty_lanes = lanes[:0]
        self._cut = cut
        self._points: list[jax.Array | SpanOffsets] = []
        self._weights: list[RowWeights] = []
        self._stop_after: int | None = None

    @classmethod
    def for_once(cls, model, loop, bank, steps: range, *, train: bool, last_apart: bool,
                 retained: bool, cut: int | None) -> MemoryReplay | None:
        from .inspection import INSPECTED
        from .protocols import REFINEMENT

        reads = residual_reads(loop)
        if (not train or last_apart or retained or model.is_initializing()
                or (answers_refined(loop) and model.is_mutable_collection(REFINEMENT))
                or model.is_mutable_collection('intermediates') or model.is_mutable_collection(INSPECTED)
                or reads is None or reads.memory_lanes <= 1 or reads.memory_written
                or not isinstance(bank, MemoryBank) or len(steps) > 4):
            return None
        return cls(model.loop_memory, reads, bank.lanes, cut)

    def pass_bank(self, bank: MemoryBank, theta: RowWeights, *, index: int, step: int,
                  enter_stop: bool) -> MemoryBank:
        if enter_stop and index > 0:
            self._stop_after = index - 1
        self._points.append(memory_history_entry(
            bank, self._empty_lanes.ndim, compact=self._cut is not None and step < self._cut,
            stop=enter_stop))
        self._weights.append(self._reads.memory_weights(theta))
        mem_read = self._memory.replayed_read(
            tuple(self._points), tuple(self._weights), theta, self._empty_lanes.dtype,
            self._empty_lanes.ndim, stop_after=self._stop_after)
        return bank._replace(lanes=self._empty_lanes, pending=None, read=mem_read)


def mixed_lanes(lanes, mixing, rate, total):
    """Each lane `i` of `lanes` `[h, ..., d]` mixed by its token's `mixing` `[..., h, h]` and moved toward
    the pass's `total` `[..., d]` at its `rate` `[..., h]`: `(1 - rate_i) * sum_j mixing_ij * lane_j +
    rate_i * total`, in the dtype the mixing promotes the lanes to (fp32 for an fp32 mixing), rounded once to
    the lanes' dtype: XLA's arithmetic, which the fused blend (`norm_swiglu.memory_blend`) states. A `mixing`
    of None leaves each lane as it is (one lane's, whose mixing is 1)."""
    mixed = lanes if mixing is None else jnp.einsum('...ij,j...d->i...d', mixing, lanes)
    beta = jnp.moveaxis(rate, -1, 0)[..., None]
    return ((1 - beta) * mixed + beta * total[None]).astype(lanes.dtype)


@sums_first
def _blended_lanes(lanes, mixing, rate, total, axes: LogicalAxes):
    """`mixed_lanes`, one launch where the selector runs the fused blend (`norm_swiglu.memory_blend`), XLA's
    mix and blend apart otherwise, of its operands' sums where they hold partial ones (`sharding.sums_first`:
    the mixing multiplies the lanes); `axes`, the total's logical axes (`residual_axes`), place the launch on
    a mesh of automatic axes, each token's lanes and features whole."""
    from .kernels import norm_swiglu, selection

    chosen, plan = norm_swiglu.blend_kernel('auto', lanes, mixing, rate, total, axes=axes)
    if chosen == 'rime':
        return norm_swiglu.memory_blend(lanes, mixing, rate, total, mixed_lanes, plan=plan)
    return selection.portable(norm_swiglu.MEMORY_BLEND, mixed_lanes, lanes, mixing, rate, total)


def knot_weights(tau, knots: int) -> jax.Array:
    """Each of `knots` evenly spaced times' weight at `tau` (a scalar or any array, `[..., knots]`, in at
    least float32, a wider time's own, a float64 twin's): linear between the two knots around it, a knot
    alone at itself (0 and 1 among them)."""
    held = jnp.asarray(tau)
    dtype = at_least_fp32(held.dtype) if jnp.issubdtype(held.dtype, jnp.floating) else jnp.float32
    grid = jnp.arange(knots, dtype=dtype)
    return jnp.maximum(0.0, 1.0 - jnp.abs(held.astype(dtype)[..., None] * (knots - 1) - grid))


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
    adapter_rank: int = dataclasses.field(default=0, repr=False, metadata={ADDED: True})
    """Rank of each row's low-rank update to a layer's input, zero to omit it."""
    step_gate: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Blend the proposed offsets with the incoming point by a learned per-token step."""
    memory_lanes: int = dataclasses.field(default=0, repr=False, metadata={ADDED: True})
    """Number of persistent summaries of earlier passes, zero to keep only the current point: each later
    evaluation moves them toward the offsets the one before wrote at its own update row (`memory_rows`),
    then reads them (`CrossPassMemory`), or as `memory_timing` moves them."""
    memory_timing: Literal["reader", "writer"] = dataclasses.field(default="reader", repr=False,
                                                                metadata={ADDED: True})
    """When a memory's lanes (`memory_lanes`) move toward the offsets' total a pass wrote: 'reader', at the
    update row of the evaluation about to read them, before it reads them, the first pass leaving them at
    zero; 'writer', at the update row of the evaluation that wrote the total, once it has written it, the
    first pass's lanes its own total, so the last evaluation's update is one no pass reads. A memory trained
    before the reader's timing was the writer's, which its tables learned (row 17554). A read of no memory
    lanes moves none: its timing is the reader's."""
    identity_keys: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether each source holds a learned key of where it lies among the loop's blocks and passes (the loop's
    `loop_keys`, one a source slot, `source_slots`), which each read's identity query, drawn at zero, scores
    beside its content (`attention_residuals.anchored_departure`'s scores)."""
    scaled: bool = dataclasses.field(default=True, repr=False, metadata={ADDED: True})
    """Whether a read's content score is over the root of the width; unscaled, a unit-RMS source's score is
    its query's dot with it, as a softmax over normalized sources reads it."""
    anchored: bool = dataclasses.field(default=True, repr=False, metadata={ADDED: True})
    """Whether each read departs from the stream by its sources' biased shares (`anchored_departure`, zero at
    its drawn parameters, so a pretrained decoder's pass is its own); else each layer reads the softmax
    mixture of its sources, which replaces the stream (`x = Σ_s softmax_s(score_s) v_s`, LoopRes's), and adds
    its update to its sub-block's partial offset."""
    core_read: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether each pass's output is read once more as it leaves the block (to its coda, or an exit): the
    anchor, the previous pass's sub-blocks and its own by one read of the loop's (`loop_core_read`),
    weighed as the stream weighs them (`core_starts`), so its departure is zero at its
    drawn parameters; a first pass has no previous sub-blocks, which its core read masks."""
    sublayers: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether each layer's feed-forward reads the sources apart from its mixer: a second read a layer
    (`loop_read_mlp_<layer>`), between the mixer's write and the feed-forward, over the same sources with its
    sub-block's partial offset holding the mixer's update (one source more at a sub-block's first layer,
    `sources`' `mid`), its shift taken back off the feed-forward's output as the layer's is."""
    differential_attention: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether a later evaluation's softmax-attention layers difference their attention against the stream
    before their reads (`dew.nn.protocols.ReadsReference`): each head's output `M` less `λ` times its
    reference's `R`, the reference's queries the layer's own projection of that stream over the same keys and
    values (one attention, no cache of its own), `(M - λ R) / (1 - λ₀)` with `λ` each token's and head's
    sigmoid of the stream's normalized rows, starting at `λ₀` (`dew.nn.inputs.REFERENCE_START`) so the pass
    is its own where its reads depart from nothing; a block's other mixers (a linear attention's) read
    none. The first pass is the decoder's own."""
    bridge_init: float | None = dataclasses.field(default=None, repr=False, metadata={ADDED: True})
    """The gate, in (0, 1), at which a later evaluation's entry starts moving toward the end of the pass
    before it, aligned (`LoopBridge`); None bridges none. Unlike the reads, a bridge changes a pretrained
    decoder's later passes as drawn, by its gate."""
    bridge_rank: int = dataclasses.field(default=32, repr=False, metadata={ADDED: True})
    """The rank of a bridge's trainable refinement of its alignment (`LoopBridge`)."""
    pass_transition: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether each later evaluation ends with a zero-initialized local pass-boundary transition block
    (`PassTransition`, HelixLoop Local, arXiv 2612.24497v1) rescaling completed sub-block offsets and adding
    a pass-exit correction before `core_read` and cross-pass memory updates."""
    transition_rank: int = dataclasses.field(default=0, repr=False, metadata={ADDED: True})
    """Bottleneck width of `PassTransition`; 0 derives `max(min(64, d), min(d // 4, 512))`."""
    write_control: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether later evaluations apply zero-initialized pre-output-projection write control
    (`WriteController`, DeltaLoop, arXiv 2612.22671v1) on attention layers in the repeated block."""

    @classmethod
    def loop_res(cls, block_size: int, read_at: PassReads | TimeReads, **overrides) -> ResidualReads:
        """Residual reads as LoopRes reads its looped layers (arXiv 2611.31094, its Eq. 3 and Fig. 8): each
        sublayer's input the softmax mixture of its sources (`anchored` False, `sublayers`), each scored by
        its unscaled content query against the source's normalized rows plus its identity query against the
        source's key (`identity_keys`, `scaled` False), and each pass's output read once more before the coda
        (`core_read`); `overrides` any field's own value."""
        fields = {"identity_keys": True, "scaled": False, "anchored": False, "core_read": True,
                  "sublayers": True}
        return cls(block_size, read_at, **{**fields, **overrides})

    def __post_init__(self):
        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int) or self.block_size < 1:
            raise ValueError(f"a residual read's sub-blocks hold at least one layer, got block_size="
                             f"{self.block_size!r}")
        if not isinstance(self.read_at, PassReads | TimeReads):
            raise TypeError(f"a residual read reads by pass (PassReads) or by time (TimeReads), got "
                            f"{type(self.read_at).__name__}")
        for name, size in (("adapter_rank", self.adapter_rank), ("memory_lanes", self.memory_lanes),
                           ("transition_rank", self.transition_rank)):
            if type(size) is not int or size < 0:
                raise ValueError(f"{name} must be a nonnegative integer, got {size!r}")
        switches = {"step_gate": self.step_gate, "identity_keys": self.identity_keys, "scaled": self.scaled,
                    "anchored": self.anchored, "core_read": self.core_read, "sublayers": self.sublayers,
                    "differential_attention": self.differential_attention,
                    "pass_transition": self.pass_transition, "write_control": self.write_control}
        for name, chosen in switches.items():
            if not isinstance(chosen, bool):
                raise TypeError(f"{name} must be a boolean")
        if self.transition_rank and not self.pass_transition:
            raise ValueError("transition_rank requires pass_transition=True")
        if self.memory_timing not in ("reader", "writer"):
            raise ValueError(f"a memory's lanes move at the update row of the evaluation reading them or of "
                             f"the one writing their total, memory_timing 'reader' or 'writer', got "
                             f"{self.memory_timing!r}")
        if self.memory_timing != "reader" and not self.memory_lanes:
            raise ValueError("a residual read of no memory lanes moves none: its memory_timing is 'reader'")
        if not math.isfinite(self.previous_weight):
            raise ValueError(f"previous_weight weighs the last estimate's offsets, finite, got "
                             f"{self.previous_weight}")
        if self.bridge_init is not None and not 0.0 < self.bridge_init < 1.0:
            raise ValueError(f"a bridge's gate starts within (0, 1), got bridge_init={self.bridge_init!r}")
        if type(self.bridge_rank) is not int or self.bridge_rank < 1:
            raise ValueError(f"bridge_rank must be a positive integer, got {self.bridge_rank!r}")

    def sub_blocks(self, span: tuple[int, int]) -> tuple[tuple[int, int], ...]:
        """The sub-blocks `[start, end)` of the block `span`, refused where they do not cut it evenly."""
        first, end = span
        if end - first < self.block_size or (end - first) % self.block_size:
            raise ValueError(f"a residual read cuts its block {span} into sub-blocks of {self.block_size} "
                             "layers, which do not cut it evenly")
        return tuple((start, start + self.block_size) for start in range(first, end, self.block_size))

    def sources(self, span: tuple[int, int], layer: int, *, mid: bool = False) -> int:
        """How many sources `layer`'s read takes: the block's input, the last estimate's sub-blocks, its
        own evaluation's finished ones, and its own sub-block's partial offset past the sub-block's first
        layer; its feed-forward's (`mid`, `sublayers`) the partial offset at every layer, its mixer's update
        among it."""
        first, _ = span
        block, place = divmod(layer - first, self.block_size)
        return self.fixed_sources(span) + block + (place > 0 or mid)

    def fixed_sources(self, span: tuple[int, int]) -> int:
        """The sources every read of a later evaluation takes: the block's input, the last estimate's
        sub-blocks and the memory's read."""
        return 1 + len(self.sub_blocks(span)) + bool(self.memory_lanes)

    def source_count(self, span: tuple[int, int]) -> int:
        """The source slots of a later evaluation's reads (`source_slots`): the fixed sources, each finished
        sub-block's and one partial offset's, as a scan over the sub-blocks pads every read's to."""
        return self.fixed_sources(span) + len(self.sub_blocks(span))

    def source_slots(self, span: tuple[int, int], layer: int, *, mid: bool = False) -> tuple[int, ...]:
        """Where each of `layer`'s sources (`sources`, its feed-forward's where `mid`) lies among the slots
        (`source_count`): the fixed sources and its evaluation's finished sub-blocks in their place, its own
        sub-block's partial offset in the last (the slot of its bias, and of its source's key,
        `identity_keys`)."""
        first, _ = span
        block, place = divmod(layer - first, self.block_size)
        partial = (self.source_count(span) - 1,) if place or mid else ()
        return (*range(self.fixed_sources(span) + block), *partial)

    def read_sources(self, span: tuple[int, int]) -> tuple[int, ...]:
        """Each read's sources in a later evaluation (`sources`): its layers', then, under `sublayers`, their
        feed-forwards'."""
        layers = range(*span)
        mids = layers if self.sublayers else ()
        return (*(self.sources(span, layer) for layer in layers),
                *(self.sources(span, layer, mid=True) for layer in mids))

    def core_starts(self, span: tuple[int, int]) -> tuple[float, ...]:
        """The weight `ω` a pass's output gives each of its core read's sources (`core_read`): one on the
        anchor and its own sub-blocks, zero on the previous pass's, which it holds none of."""
        blocks = len(self.sub_blocks(span))
        return (1.0, *(0.0,) * blocks, *(1.0,) * blocks)

    def starts(self, span: tuple[int, int], layer: int, *, mid: bool = False) -> tuple[float, ...]:
        """The weight `ω` the stream gives each of `layer`'s sources (`sources`, its feed-forward's where
        `mid`), in their order."""
        blocks, count = len(self.sub_blocks(span)), self.sources(span, layer, mid=mid)
        previous = (1.0, *(float(self.previous_weight),) * blocks)
        if self.memory_lanes:
            previous += (0.0,)
        return previous + (1.0,) * (count - len(previous))

    @property
    def shortcut(self) -> bool:
        return isinstance(self.read_at, TimeReads) and self.read_at.shortcut

    @property
    def memory_rows(self) -> int:
        """The rows the memory's update tables hold (`CrossPassMemory.update_rows`): a time read's knots (a
        shortcut's two rows of a knot one, `memory_weights`); a pass read's later passes."""
        return self.read_at.knots if isinstance(self.read_at, TimeReads) else self.read_at.rows

    @property
    def memory_written(self) -> bool:
        """Whether a memory's lanes move at the update row of the evaluation writing their total
        (`memory_timing`'s 'writer'), not of the one reading them."""
        return self.memory_timing == "writer"

    @property
    def memory_mixed(self) -> tuple[int, ...]:
        """The update rows (`memory_rows`) a later evaluation finds lanes a pass moved at
        (`CrossPassMemory.mixed`): a pass read's from its second later pass's on, the first's reading the
        zero lanes the first pass leaves (`initial_bank`) and no other pass weighing its row; every knot of a
        time read's, which a later time or a refined query weighs too; every row under the writer's timing
        (`memory_written`), whose first update moves the lanes the first pass's total started."""
        if self.memory_written:
            return tuple(range(self.memory_rows))
        return tuple(range(int(isinstance(self.read_at, PassReads)), self.memory_rows))

    def memory_weights(self, weights: RowWeights) -> RowWeights:
        """An evaluation's row weights `[..., rows]` (`row_weights`) over the memory's update rows
        (`memory_rows`): a shortcut's iterative and jump rows of a knot summed into the knot's weight, which
        its step leaves whole; a run of rows (`active_rows`, whole pairs from a pair's first row) collapsed so
        too, its knots the run's, the knot before its first weighted one among them, which the time's
        derivative reaches; any other reads' as they are."""
        if not self.shortcut:
            return weights
        if isinstance(weights, ActiveRows):
            whole, run = _pairs_summed(weights.whole), _pairs_summed(weights.weights)
            return ActiveRows(whole, run, weights.start // 2)
        return _pairs_summed(weights)

    def row_weights(self, *, index=None, tau=None, step=None) -> jax.Array:
        """An evaluation's weights over the reads' rows `[..., rows]`: by pass, the one-hot of later pass
        `index` (from 0, the second pass), static or traced, float32; by time, `knot_weights` at `tau`."""
        if isinstance(self.read_at, PassReads):
            return jax.nn.one_hot(index, self.read_at.rows, dtype=jnp.float32)
        time = knot_weights(tau, self.read_at.knots)
        if not self.read_at.shortcut:
            return time
        length = knot_weights(0.0 if step is None else step, 2)
        grid = time[..., :, None] * length[..., None, :]
        return grid.reshape((*grid.shape[:-2], self.read_at.rows))


def initial_bank(reads: ResidualReads, point: jax.Array | SpanOffsets, stream, *,
                 keep_pending: bool = True, writes: tuple[jax.Array, ...] | None = None,
                 trajectory: jax.Array | None = None):
    """A first pass's bank of its offsets `point` `[blocks, B, S, D]`: under memory lanes, the lanes at zero
    in the `stream` dtype and the offsets' total pending (`MemoryBank.pending`), which the next evaluation
    moves them toward at its own row; under the writer's timing (`ResidualReads.memory_written`), each lane
    that total in the `stream` dtype, which the next evaluation reads as it is; under `write_control` or
    `pass_transition` with no memory lanes, a `MemoryBank` with empty `(0, *tail)` lanes carrying `writes`
    and/or `trajectory`; a plain point alone otherwise. With `keep_pending=False` (internal `walk.latest`
    loops), `pending` is omitted and derived from `point`."""
    if not reads.memory_lanes:
        if writes is None and trajectory is None:
            return point
        tail_shape = point.entered.shape[1:] if isinstance(point, SpanOffsets) else point.shape[1:]
        return MemoryBank(point, jnp.zeros((0, *tail_shape), stream), None, writes, trajectory)
    tail_shape = point.entered.shape[1:] if isinstance(point, SpanOffsets) else point.shape[1:]
    if reads.memory_written or keep_pending:
        total = (point.total()[None] if isinstance(point, SpanOffsets)
                 else jnp.sum(point, axis=0, keepdims=True))
        start = total.astype(stream) if reads.memory_written else jnp.zeros_like(total, stream)
        pending = total if keep_pending else None
    else:
        start = jnp.zeros_like(point.entered if isinstance(point, SpanOffsets) else point[:1], stream)
        pending = None
    lanes = jnp.broadcast_to(start, (reads.memory_lanes, *tail_shape))
    return MemoryBank(point, lanes, pending, writes, trajectory)


READ_SITES = "loop_read_"
"""The prefix of each layer's residual read a loop declares (`read_modules`: `loop_read_<layer>`, and under
`sublayers` `loop_read_mlp_<layer>`)."""

WRITE_SITES = "loop_write_"
"""The prefix of each attention layer's pre-output write controller (`read_modules`: `loop_write_<layer>`)."""

SHIFT, STEP_GATE, MEMORY, KEYS = "loop_shift", "loop_step_gate", "loop_memory", "loop_keys"
CORE_READ, CORE_KEYS = "loop_core_read", "loop_core_keys"
BRIDGE, TRANSITION = "loop_bridge", "loop_transition"
"""The scopes a residual-read loop (`read_modules`) and a message loop (`cross_pass.message_modules`) declare
beside their layers' reads: its anchor shift, step gate, cross-pass memory, its reads' source keys, its core
read and that read's keys, its bridge, and its pass-boundary transition."""

READ_SCOPES = frozenset({SHIFT, STEP_GATE, MEMORY, KEYS, CORE_READ, CORE_KEYS, BRIDGE, TRANSITION})


def read_scope(own: str) -> bool:
    """Whether the decoder's own subtree `own` is one a loop's reads or messages declare (`READ_SITES`,
    `WRITE_SITES`, `READ_SCOPES`): the one statement of those parameters' roles that the modules' setup names
    them by and a gathered region's planning reads (`loop_gathering`)."""
    return own.startswith((READ_SITES, WRITE_SITES)) or own in READ_SCOPES


def residual_reads(loop) -> ResidualReads | None:
    """`loop`'s residual reads (`Loop.rule`; `loop` a `Loop`, or None), None where it moves its later passes
    some other way: the one reading of it every reader takes, the loop's execution (`looping`), its work
    (`decoder_counts`), its fields (`decoder_fields`) and its gathered region's planning
    (`loop_gathering`) alike."""
    return loop.rule if loop is not None and isinstance(loop.rule, ResidualReads) else None


def refuse_unexiting_reads(loop, owner: str) -> ResidualReads:
    """Refuse a loop `owner` does not run: its stack loops by residual reads alone (`ResidualReads`), exits
    at its last pass alone, reads its layers where they lie (no exits, exit gate or gathering), reads its
    sources once a layer, which their attention reads as it is (no sublayers or differential attention),
    and passes its later passes nothing its first left (a decoder's shared selection or first pass's keys).
    Its residual reads otherwise, classified once for the stack's setup (`read_modules`)."""
    reads = residual_reads(loop)
    if reads is None:
        raise ValueError(f"{owner} loops its layers by residual reads (Loop(rule=ResidualReads(...)))")
    if loop.exiting or loop.gathered is True:
        raise ValueError(f"{owner}'s loop exits at its last pass alone and reads its layers where they lie: "
                         "no exits, exit_gate or gathered")
    if reads.sublayers or reads.differential_attention:
        raise ValueError(f"{owner}'s blocks read their loop's sources once a layer, which their attention "
                         "reads as it is: no sublayers or differential_attention")
    if loop.share_selection or loop.pass_kv_window is not None:
        raise ValueError(f"{owner}'s later passes read nothing its first pass leaves them, a decoder's "
                         "attention's: no share_selection or pass_kv_window")
    if loop.prelude:
        raise ValueError(f"{owner} runs the layers before its loop once, a decoder's prelude visits "
                         "(`Loop.prelude`) its own walk's")
    return reads


def answers_refined(loop) -> bool:
    """Whether `loop` (a `Loop`, or None) answers a refined query (`looping.refined`): residual reads by time
    (`TimeReads`), whose field a time between its knots reads. A loop by pass runs its forward alike, and
    answers none."""
    reads = residual_reads(loop)
    return reads is not None and isinstance(reads.read_at, TimeReads)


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


def state_times(plan: tuple[Evaluation, ...]) -> tuple[float, ...]:
    """The time a walk under `plan` (`evaluation_plan`) stands at after each of its evaluations, its first
    pass's first: the time the evaluation after it reads its estimate or state at, the last 1; a Heun step's
    first stage moves no state, which keeps its own time where the second stage reads a trial point beside
    it. A shortcut's second half steps from the walk's midpoint at its time (`objectives.refinement`)."""
    reads = (*(row.tau for row in plan), 1.0)
    times = [reads[0]]
    for at, row in enumerate(plan, start=1):
        times.append(times[-1] if row.moves == "first_stage" else reads[at])
    return tuple(times)


class Steps(NamedTuple):
    """A plan's evaluations (`evaluation_plan`) as NumPy arrays over them, which a scan of the evaluations
    steps through a row at a time (`plan_steps`): each one's time `tau` (float32, as its reads take it), the
    chord's weights `1 - τ` and `τ`, its integration's step `h` and half step, each in the walk's dtype as a
    Python float multiplying it rounds, and its kinds (`Evaluation.reads`, `Evaluation.moves`) as flags."""

    tau: np.ndarray
    chord_first: np.ndarray
    chord_latest: np.ndarray
    step: np.ndarray
    half_step: np.ndarray
    chord: np.ndarray
    stage: np.ndarray
    estimate: np.ndarray
    euler: np.ndarray
    first_stage: np.ndarray


def plan_steps(plan: tuple[Evaluation, ...], dtype) -> Steps:
    """`plan`'s evaluations as `Steps`, their coefficients computed in float64 and rounded once to `dtype`,
    the walk's."""
    def column(values, kind=dtype):
        return np.asarray(values, bool) if kind is bool else np.asarray(values, np.float64).astype(kind)
    return Steps(column([each.tau for each in plan], np.float32), column([1 - each.tau for each in plan]),
                 column([each.tau for each in plan]), column([each.step for each in plan]),
                 column([0.5 * each.step for each in plan]),
                 *(column([kind(each) for each in plan], bool) for kind in (
                     lambda each: each.reads == "chord", lambda each: each.reads == "stage",
                     lambda each: each.moves == "estimate", lambda each: each.moves == "euler",
                     lambda each: each.moves == "first_stage")))


def walked_point(row: Steps, first, latest, slope):
    """The point evaluation `row` (one row of `Steps`, static or traced) reads: the latest estimate or state,
    the chord `(1 - τ) X + τ latest` from the first pass's offsets `first`, or a Heun step's trial point
    `latest + h v`, its first stage's slope `v`."""
    if isinstance(latest, MemoryBank):
        # The lanes and the total the latest evaluation wrote, whatever point the walk reads next.
        return latest._replace(point=_point(row, bank_point(first), bank_point(latest), slope, jnp.where))
    return _point(row, bank_point(first), bank_point(latest), slope,
                  _namespace(bank_point(first), bank_point(latest), slope).where)


def _point(row: Steps, first, latest, slope, where):
    """`walked_point`'s point of arrays, `where` their namespace's."""
    chord = row.chord_first * first + row.chord_latest * latest
    return where(row.chord, chord, where(row.stage, latest + row.step * slope, latest))


def walked_moved(row: Steps, first, latest, slope, offsets):
    """The walk `(latest, slope)` moved by evaluation `row`'s offsets `G`: the new estimate; an Euler step
    `latest + h (G - X)`; a Heun step's slope `v = G - X`, then `latest + h/2 (v + G - X)`."""
    if isinstance(latest, MemoryBank):
        point, slope = _moved(row, bank_point(first), bank_point(latest), slope, bank_point(offsets),
                              jnp.where)
        return offsets._replace(point=point), slope
    f, l_, o = bank_point(first), bank_point(latest), bank_point(offsets)
    return _moved(row, f, l_, slope, o, _namespace(f, l_, slope, o).where)


def _moved(row: Steps, first, latest, slope, offsets, where):
    """`walked_moved`'s walk of arrays, `where` their namespace's."""
    moved = offsets - first
    heun = latest + row.half_step * (slope + moved)
    latest = where(row.estimate, offsets, where(row.euler, latest + row.step * moved,
                                                where(row.first_stage, latest, heun)))
    return latest, where(row.first_stage, moved, slope)


def _namespace(*values):
    """The array namespace a walk over `values` computes in: NumPy's where every one is the host's, so a host
    walk keeps its dtype (float64 among them), JAX's where any is JAX's."""
    return jnp if any(isinstance(value, jax.Array) for value in values) else np


def walk(plan: tuple[Evaluation, ...], first, evaluate: Callable, *, start: int = 0, walked=None,
         rows: Steps | None = None, observe: Callable | None = None):
    """Walk `plan` (`evaluation_plan`) from the first pass's offsets `first`, each evaluation from `start`
    traced alone, from the walk `(latest, slope)` so far (`walked`; `first` twice where None, a walk's
    start): each reads its point (`walked_point`) through `evaluate(index, evaluation, point)`, which
    returns its offsets `G`, and moves the walk by them (`walked_moved`), as a scan of the evaluations does
    a row of `plan_steps` at a time (`rows`, built here where None). The walk's end: its last estimate, or
    its integration's endpoint."""
    steps = plan_steps(plan, bank_point(first).dtype) if rows is None else rows
    latest, slope = (first, bank_point(first)) if walked is None else walked
    for index, evaluation in enumerate(plan[start:], start):
        row = jax.tree.map(lambda column, index=index: column[index], steps)
        offsets = evaluate(index, evaluation, walked_point(row, first, latest, slope))
        latest, slope = walked_moved(row, first, latest, slope, offsets)
        if observe is not None:
            observe(latest, index + 1)
    return latest


def evaluation_plan(sampler: str, steps: int, horizon: int | None = None) -> tuple[Evaluation, ...]:
    """The later evaluations a residual-read loop of `steps` evaluations (its first pass among them) runs
    under `sampler`: `fixed`, `x_2 = G(X, 0)` then `x_k = G(x_{k-1}, 1)`; `spread`, each from the last
    estimate at its own time over `horizon` (`steps` where None, `latest_time`); `rising`, `x_2 = G(X, 0)`
    then each estimate read on the chord toward it at `t_k = (k - 2) / (K - 2)`; `euler`, `K - 1` steps of
    `z <- z + h (G(z, t) - X)` from `z = X`; `heun`, `(K - 1) / 2` second-order steps of that flow, two
    evaluations each. Every sampler at one evaluation is the first pass, and at two `fixed`'s."""
    if sampler not in SAMPLERS:
        raise ValueError(f"a sampler is one of {SAMPLERS}, got {sampler!r}")
    later, walked = steps - 1, WALKS[sampler]
    if walked.paired and later % 2:
        raise ValueError(f"Heun's steps take two evaluations each after the first pass, an odd count of "
                         f"evaluations, got {steps}")
    if later < 1:
        return ()
    if walked.latest or later == 1:
        timed = sampler if walked.latest else "fixed"
        return tuple(Evaluation(latest_time(timed, index + 1, horizon or steps), "latest", "estimate")
                     for index in range(later))
    if sampler == "rising":
        return (Evaluation(0.0, "latest", "estimate"),
                *(Evaluation(index / (later - 1), "chord", "estimate") for index in range(1, later)))
    if sampler == "euler":
        return tuple(Evaluation(index / later, "state", "euler", 1.0 / later) for index in range(later))
    count = later // 2
    return tuple(stage for index in range(count) for stage in (
        Evaluation(index / count, "state", "first_stage", 1.0 / count),
        Evaluation((index + 1) / count, "stage", "second_stage", 1.0 / count)))


def loop_keys(module, reads: ResidualReads,
              slots: Sequence[int] | None = None) -> jax.Array | Replicas | None:
    """The looped `module`'s keys of its `reads`' sources (`ResidualReads.identity_keys`), those of `slots`
    (`ResidualReads.source_slots`) where given, every slot's otherwise; None where its reads hold none. Held
    as copies where the passes hold the module's parameters so (`loop_held_keys`)."""
    if not reads.identity_keys:
        return None
    keys = loop_held_keys(module, KEYS, module.loop_keys)
    return keys if slots is None else over_replicas(lambda each: each[np.asarray(slots)], keys)


def loop_held_keys(module, name: str, keys: jax.Array) -> jax.Array | Replicas:
    """The looped `module`'s parameter `name`, a loop's keys, whole, or as copies (`sharding.Replicas`)
    where its passes hold them so (`sharding.REPLICAS`), as its reads' tables are (row 19614)."""
    whole = constrained(keys, jax.sharding.PartitionSpec())
    if not module.has_variable(REPLICAS, name):
        return whole
    return Replicas(module.get_variable(REPLICAS, name), whole)


def first_core_read(module, reads: ResidualReads, x, offsets, state):
    """A first pass's output `state` as it leaves the block: its core read (`core_read`) over its input `x`
    and its `offsets`, no previous pass's, at the first row a later pass reads (`row_weights`), where the
    loop holds one; `state` itself otherwise."""
    if not reads.core_read:
        return state
    return core_read(module, reads, x, None, offsets, state, reads.row_weights(index=0, tau=0.0))


def core_read(module, reads: ResidualReads, anchor, point, offsets, state, weights):
    """A pass's output `state` read once more as it leaves the block (`ResidualReads.core_read`): the
    anchor, the previous pass's sub-blocks `point` (None for a first pass, which has none, masked) and its
    own `offsets`, the stream's sum of them, its departure by the loop's core read added in the read's launch
    (`DepthAttention.shifted`), its sources' keys the loop's (`loop_core_keys`) where its reads hold keys."""
    stream = state.dtype
    if isinstance(offsets, SpanOffsets):
        off_slots = offsets.slots(stream)
    elif isinstance(offsets, tuple):
        off_slots = tuple(slot.astype(stream) for slot in offsets)
    else:
        off_slots = split_slots(offsets, stream)
    blocks = len(off_slots)
    if point is None:
        zero_slot = jnp.zeros_like(off_slots[0])
        prev_slots = (zero_slot,) * blocks
    elif isinstance(point, SpanOffsets):
        prev_slots = point.slots(stream)
    elif isinstance(point, tuple):
        prev_slots = tuple(slot.astype(stream) for slot in point)
    else:
        prev_slots = split_slots(point, stream)
    values = (anchor.astype(stream), *prev_slots, *off_slots)
    valid = None if point is not None else jnp.asarray([1.0, *(0.0,) * blocks, *(1.0,) * blocks], jnp.float32)
    keys = loop_held_keys(module, CORE_KEYS, module.loop_core_keys) if reads.identity_keys else None
    return module.loop_core_read.shifted(state, values, weights, keys, valid=valid).shifted


def read_modules(model, reads: ResidualReads, num_layers: int, features: int, norm_eps: float,
                 stream) -> None:
    """Declare `reads` (the loop's rule as its caller classified it, `residual_reads`) and its optional pass
    controls in the looped module's own scope: a read a layer of the loop's block (`loop_read_<layer>`), and
    under `sublayers` its feed-forward's (`loop_read_mlp_<layer>`), each scope as `read_scope` states it."""
    from .attention_residuals import DepthAttention

    span = model.loop.span(num_layers)
    rows = reads.read_at.rows

    def site(layer: int, name: str, *, mid: bool = False):
        starts = tuple(float(np.asarray(w, stream)) for w in reads.starts(span, layer, mid=mid))
        return DepthAttention(emb_features=features, norm_eps=norm_eps, sources=len(starts), rows=rows,
                              name=name, adapter_rank=reads.adapter_rank, anchored=starts,
                              scaled=reads.scaled, identity_keys=reads.identity_keys,
                              mixture=not reads.anchored)

    model.loop_reads = [site(layer, f'{READ_SITES}{layer}') for layer in range(*span)]
    model.loop_mid_reads = ([site(layer, f'{READ_SITES}mlp_{layer}', mid=True) for layer in range(*span)]
                            if reads.sublayers else [])
    if reads.identity_keys:
        # A key a source slot, drawn apart at unit norm (each entry `N(0, 1/D)`), which each read's identity
        # query, drawn at zero, scores unscaled at the step a content score scaled by `1/sqrt(D)` takes.
        model.loop_keys = model.param(KEYS, nn.initializers.normal(features ** -0.5),
                                      (reads.source_count(span), features), jnp.float32)
    if reads.core_read:
        starts = reads.core_starts(span)
        model.loop_core_read = DepthAttention(
            emb_features=features, norm_eps=norm_eps, sources=len(starts), rows=rows, name=CORE_READ,
            anchored=starts, scaled=reads.scaled, identity_keys=reads.identity_keys,
            mixture=not reads.anchored)
        if reads.identity_keys:
            model.loop_core_keys = model.param(CORE_KEYS, nn.initializers.normal(features ** -0.5),
                                               (len(starts), features), jnp.float32)
    if isinstance(reads.read_at, TimeReads) and reads.read_at.anchor_shift:
        model.loop_shift = AnchorShift(rows, features, name=SHIFT)
    if reads.step_gate:
        model.loop_step_gate = StepGate(rows, features, norm_eps, name=STEP_GATE)
    if reads.memory_lanes:
        model.loop_memory = CrossPassMemory(rows, reads.memory_rows, reads.memory_lanes, features, norm_eps,
                                            mixed=reads.memory_mixed, name=MEMORY)
    if reads.bridge_init is not None:
        model.loop_bridge = LoopBridge(rows, features, reads.bridge_init, reads.bridge_rank,
                                       name=BRIDGE)
    if reads.pass_transition:
        model.loop_transition = PassTransition(rows, features, reads.transition_rank, norm_eps,
                                               name=TRANSITION)
    if reads.write_control:
        sites = write_sites(model, span)
        if not sites:
            raise ValueError("ResidualReads(write_control=True) requires at least one attention layer with "
                             "write_control_shape inside the repeated block")
        model.loop_write_sites = sites
        model.loop_write_controls = {
            (site.layer, site.name): WriteController(rows, site.heads, site.width, norm_eps,
                                                     name=site.controller)
            for site in sites
        }


def draw_reads(model, reads: ResidualReads, x) -> None:
    """Draw every read of a residual-read loop's `reads` (its rule as its caller classified it,
    `residual_reads`) on stand-in sources, each as many as its layer reads, and its anchor shift, bridge,
    pass transition, and write controllers where it holds them: a model drawn at any count of passes, one
    among them, holds every parameter its loop reads at any other."""
    span = model.loop.span(model.num_layers)
    rows = jnp.zeros((reads.read_at.rows,), jnp.float32)
    for mid, sites in ((False, model.loop_reads), (True, model.loop_mid_reads)):
        if not sites:
            continue
        for layer, read in zip(range(*span), sites, strict=True):
            keys = loop_keys(model, reads, reads.source_slots(span, layer, mid=mid))
            read((x,) * reads.sources(span, layer, mid=mid), rows, keys)
    if reads.core_read:
        keys = model.loop_core_keys if reads.identity_keys else None
        model.loop_core_read((x,) * len(reads.core_starts(span)), rows, keys)
    if isinstance(reads.read_at, TimeReads) and reads.read_at.anchor_shift:
        model.loop_shift(rows)
    if reads.step_gate:
        model.loop_step_gate(x, x, rows)
    if reads.memory_lanes:
        model.loop_memory.read(jnp.broadcast_to(x, (reads.memory_lanes, *x.shape)), rows)
    if reads.bridge_init is not None:
        model.loop_bridge(x, rows, x.dtype)
    if reads.pass_transition:
        model.loop_transition(x, x, rows, x.dtype)
    if reads.write_control:
        for ctrl in model.loop_write_controls.values():
            dummy = jnp.zeros((*x.shape[:2], ctrl.num_heads, ctrl.head_dim), x.dtype)
            ctrl(dummy, dummy, rows)


def stacked_zeros(leaf: jax.Array, count: int, dtype=None) -> jax.Array:
    """`[count, *leaf.shape]` zeros in `dtype` (or `leaf.dtype`), preserving `leaf`'s Explicit/Manual
    placement (`jnp.zeros_like(leaf, dtype)` broadcast along axis 0)."""
    return jnp.broadcast_to(jnp.zeros_like(leaf, dtype)[None], (count, *leaf.shape))


def exit_buffers(model, x, count: int, states: bool, outputs: bool, gated: bool) -> tuple:
    """A drawn count's passes' exits carried across its scan (`looping._Passes.counted_step`), each zero for
    each of `count` passes, a row a pass: the exit state (`states`, shaped as the pass's input `x`), its
    normed output (`outputs`) and the state its gate reads (`gated`, `model.exit_states`'), None where a
    pass leaves none. A pass that runs writes its row (`exits_filled`); a skipped pass hands the carry on
    as it came, so neither its branch nor its transpose writes zeros of its own, each a copy of one."""
    zero = jnp.zeros_like(x)
    normed = model.exit_states(zero) if outputs or gated else None
    exits = (zero if states else None, normed if outputs else None, normed if gated else None)
    return tuple(None if leaf is None else stacked_zeros(leaf, count) for leaf in exits)


def scan_left(state: tuple, exited) -> tuple[tuple, tuple]:
    """What a later passes' scan left (`looping._Passes.scanned`): its state and bank, and the passes'
    exits, the rows its carry holds where its count was drawn (`exit_buffers`), else its stacked outputs
    `exited`."""
    x, bank, *rows = state
    return (x, bank), (rows[0] if rows else exited)

def exits_filled(buffers: tuple, exits: tuple, index) -> tuple:
    """`buffers` (`exit_buffers`) with a pass's `exits` written at its row `index`."""
    return tuple(None if buffer is None
                 else jax.lax.dynamic_update_index_in_dim(buffer, leaf.astype(buffer.dtype), index, 0)
                 for buffer, leaf in zip(buffers, exits, strict=True))



def _zero(value: jax.Array) -> jax.Array:
    # In the value's own memory (`host_memory.placed_like`): a host parameter's tap lies where its tangent
    # does, and a read through it hands the value on where it lies.
    return placed_like(value, jnp.zeros_like(value))


def _tap_tangent(primals, tangents):
    return _zero(primals[0]), tangents[0]


def _read(value: jax.Array, tap: jax.Array) -> jax.Array:
    return value


def _read_tangent(primals, tangents):
    # The value handed back as it came, its tangent the tap's alone (`_tapped`): reverse mode transposes to
    # `(Zero, cotangent)` without saving any residual of its own, and forward mode propagates through taps.
    return primals[0], tangents[1]


def _relay_tangent(primals, tangents):
    # A tangent of a call's own, never the one given: JAX drops an output every branch of a switch forwards,
    # and with it the skipped branch's identity, its transpose then a zero gradient written for each tap.
    return primals[0], tangents[0]


_tap = contracted("test_a_loops_gradient_taps_hold_every_order")(
    declared_tangent(Protected(), _zero, _tap_tangent))
"""A zero shaped as a parameter, its tangent the parameter's: where its gradient gathers (`gradient_taps`)."""

_tapped = contracted("test_a_loops_gradient_taps_hold_every_order")(
    declared_tangent(Protected(), _read, _read_tangent))
"""A parameter read through its tap (`taps_read`): its value, its gradient the tap's alone, the parameter
itself saved for the backward, never a value of the read's own."""

_relayed = contracted("test_a_loops_gradient_taps_hold_every_order")(
    declared_tangent(Protected(), lambda tap: tap, _relay_tangent))
"""A tap a pass that runs hands on (`taps_relayed`): its value, its tangent a value of its own."""


def window_param_trees(model: nn.Module, views: Sequence) -> tuple[dict, dict, Callable]:
    """The parameter subtrees of `model` read by `views` (each layer in `views` or non-layer loop params),
    returning `(read_params, unread_params, is_active)` where `is_active(leaf)` selects floating leaves on
    the active mesh (`gradient_taps`, `loop_window._split_window_params`)."""
    from .backbones.decoder_stack import PassView
    from .backbones.layer_names import group_layers

    parts = [part for view in views
             for part in ((view,) if isinstance(view, PassView) else (view.block, view.coda))]
    read = {layer for part in parts for layer in range(part.first, part.first + part.count)}
    mesh = jax.sharding.get_abstract_mesh()

    def is_active(leaf) -> bool:
        return (isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.inexact)
                and (not mesh.explicit_axes or jax.typeof(leaf).sharding.mesh == mesh))

    selected, rest = {}, {}
    for name, tree in model.variables.get('params', {}).items():
        if (run := group_layers(name)) is None or not read.isdisjoint(run):
            selected[name] = tree
        else:
            rest[name] = tree
    return selected, rest, is_active


def gradient_taps(model: nn.Module, views: Sequence) -> dict | None:
    """The parameters of `model` a drawn count's passes read (`looping._Passes.counted_step`), each a zero
    whose gradient is the parameter's (`_tap`), carried across the passes' scan: a pass that runs reads each
    through its tap (`taps_read`), the parameters' own values stopped where the switch reads them
    (`taps_stopped`), and a skipped pass hands the taps on as they came. The skipped branch's transpose is
    then the identity and the run's adds its gradients to the carry in place, where a switch reading the
    parameters wrote a zero cotangent of each that a skipped pass does not read, every one a copy (an sm103
    looped step's hundreds). Each leaf of the layers `views` run (a pass's block and, exiting, its coda) and
    of no layer, floating and typed on the trace's mesh: inside an explicit region (`sharding.explicit_over`)
    a leaf typed on the mesh outside it is one the region reads where it lies
    (`loop_gathering._placed_passes`: the embedding and the head, which no pass reads). A leaf untapped, such
    a one or integer codes (a frozen low-precision bank's), the passes read as it is, None in its place, no
    tap of it carried across them, beside its layer's tapped leaves; None while the parameters are made."""
    if model.is_initializing() or model.is_mutable_collection('params'):
        return None
    selected, _, is_active = window_param_trees(model, views)
    taps = {name: jax.tree.map(lambda leaf: _tap(leaf) if is_active(leaf) else None, tree)
            for name, tree in selected.items()}
    return {name: tree for name, tree in taps.items() if jax.tree.leaves(tree)}


def _through_taps(read: Callable, params: dict, taps: dict) -> dict:
    """`params` with each tapped leaf (`gradient_taps`) `read(leaf, tap)`, every other as it is."""
    from dew.batch import dicts

    return {**params, **{
        name: jax.tree.map(lambda tap, leaf: leaf if tap is None else read(leaf, tap),
                           dicts(tap), dicts(params[name]), is_leaf=lambda leaf: leaf is None)
        for name, tap in taps.items()}}


def taps_stopped(function: Callable, taps: dict | None) -> Callable:
    """`function(module, *args)` reading the tapped parameters (`gradient_taps`) stopped: their gradient
    flows through their taps alone, none from where a switch reads them."""
    if taps is None:
        return function

    def stopped(variables):
        return {**variables, 'params': _through_taps(lambda leaf, _: jax.lax.stop_gradient(leaf),
                                                     variables['params'], taps)}
    return nn.map_variables(function, 'params', trans_in_fn=stopped)


def taps_relayed(taps: dict | None) -> dict | None:
    """The taps (`gradient_taps`) a pass that runs hands on (`_relayed`)."""
    return None if taps is None else jax.tree.map(_relayed, taps)


_RELAYED: contextvars.ContextVar[tuple[Any, list] | None] = _cache.untraced(
    contextvars.ContextVar("relayed_taps", default=None))
"""The scope of the decoder whose call opened `relaying`, and the taps its loop's counted first exit
relays: the decoder's own trace reads it, no kernel's, so a kernel's trace keeps no key of it, its live scope
in none (`_cache.untraced`, row 17166: each apply's scope keyed its kernels' traces and prices apart)."""


@contextlib.contextmanager
def relaying(model) -> Iterator[list]:
    """Within the block, the taps a counted first exit run apart relays (`_first_exit`), appended where
    `model`'s own loop runs them (`run_loop`), which its final norm and head read after the stack
    (`taps_read`), so the exit's skipped branch writes no zero of them (row 17134). Keyed by `model`'s scope:
    a loop run under another, a lifted transform's of an override, traced apart from the caller, relays none,
    and its values never leave their trace."""
    held: list = []
    with scoped(_RELAYED, (model.scope, held)):
        yield held


def relay(model, taps: dict | None) -> None:
    """`taps` handed to the caller that opened `relaying` over `model`, where it did (`run_loop`)."""
    relayed = _RELAYED.get()
    if taps is not None and relayed is not None and relayed[0] is model.scope:
        relayed[1].append(taps)


def taps_read(function: Callable, taps: dict | None) -> Callable:
    """`function(module, *args)` reading each tapped parameter through its tap (`gradient_taps`,
    `_tapped`)."""
    if taps is None:
        return function

    def read(variables):
        return {**variables, 'params': _through_taps(_tapped, variables['params'], taps)}
    return nn.map_variables(function, 'params', trans_in_fn=read)
