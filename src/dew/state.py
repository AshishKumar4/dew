"""The train state and the accumulation record that jitted steps take and return."""

from __future__ import annotations

import collections
import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.training.dynamic_scale import DynamicScale
from jax.typing import DTypeLike

from dew.batch import FROZEN, Batch, Variables, at_path, merge, placed_at, without
from dew.held_updates import held_clocks
from dew.optim import parameter_name

if TYPE_CHECKING:
    from dew.nn.numerics import Numerics
    from dew.objectives.base import Objective
    from dew.training.stages import HeldForm

__all__ = ["CHECKPOINTED", "MODEL_STATE", "Accumulation", "Open", "TrainState", "WindowStart", "last_commit",
           "started_fields", "update_open"]


@struct.dataclass
class WindowStart:
    """The fields of a state its window's microbatches advance, as they stood at the window's first one
    (`Accumulation.started`, `started_fields`): its clocks, the loss scale, the tokens an optimizer holds
    back and the collections its loss writes (None where it writes none); the parameters, optimizer state
    and EMA a commit alone changes, so with them they are the state its last update left (`last_commit`). A
    window opens at a step's first part (`Accumulation.spanned`), so its start is that step's."""

    step: jax.Array
    microstep: jax.Array
    consumed: jax.Array | None
    scale: DynamicScale | None
    deferred: jax.Array | None
    mutable: Variables | None


def started_fields(state, mutable: Iterable[str] | None) -> WindowStart:
    """`state`'s fields a window's microbatches advance (`WindowStart`), arrays or shapes: its clocks, loss
    scale and held tokens, and the `mutable` collections its loss writes (`Aux.variables`)."""
    written = {name: state.variables[name] for name in mutable or ()}
    return WindowStart(step=state.step, microstep=state.microstep, consumed=state.consumed, scale=state.scale,
                       deferred=state.deferred, mutable=written or None)


def last_commit(state):
    """`state` as its last update left it, its open window dropped: the parameters, optimizer state and EMA as
    they stand, which a commit alone changes, and what its window's microbatches advanced as the first of
    them found it (`Accumulation.started`), each DiLoCo group's its own, the run's clocks and loss scale the
    first group's and its step and examples every group's alike. An input its optimizer holds stays in the
    optimizer's state, which a save holds whole (`Open.held`)."""
    window = state.window
    if window is None:
        return state
    began = window.started
    assert began is not None, "a window keeps its start (`dew.training._windows.window_shapes`)"
    state, mutable = state.with_window(None), began.mutable or {}

    def kept(held, started):
        return held if started is None else started

    if state.inner is None:
        return dataclasses.replace(
            state, step=began.step, microstep=began.microstep, consumed=kept(state.consumed, began.consumed),
            scale=kept(state.scale, began.scale), deferred=kept(state.deferred, began.deferred),
            variables={**state.variables, **mutable})
    inner = dataclasses.replace(
        state.inner, microstep=began.microstep, scale=kept(state.inner.scale, began.scale),
        deferred=kept(state.inner.deferred, began.deferred), variables={**state.inner.variables, **mutable})

    def first(started, like):
        """The first group's of `started`, stacked over the groups, placed as the run's `like` is."""
        return None if like is None else jax.tree.map(
            lambda leaf, held: jax.device_put(leaf[0], held.sharding), started, like)

    return dataclasses.replace(
        state, inner=inner, step=first(began.step, state.step),
        microstep=first(began.microstep, state.microstep),
        consumed=state.consumed if began.consumed is None else first(began.consumed, state.consumed),
        scale=state.scale if began.scale is None else first(began.scale, state.scale))


@struct.dataclass
class Accumulation:
    """Holds the microbatches pooled so far, until the optimizer commits them.

    It keeps only sums, with no forward residuals and no Jacobians of the
    statistics, and no checkpoint holds it (`without_window`). `fill` is the
    microbatches it holds, int32: its occupancy, which a commit, a shortened
    one closing a run's last window among them, empties to 0, apart from
    the accepted-microbatch clock (`TrainState.microstep`) that objectives
    and draws read. `spanned` is the attempts it has spanned since it opened,
    rejected ones among them, int32: a window spans the run's `window_size`
    attempts, closing at its last whatever a rejection dropped of it
    (`dew.training.transaction.Transaction.prepare_attempt`), so every update
    ends at a step's end, each DiLoCo group's on the same attempt as the
    others' and as the groups' meetings. `gradient` is the window's from its first microbatch
    (`fill == 0`), which replaces what the last window left there. `statistics` and
    `effects` hold their array leaves in canonical tree order, and the
    objective's traced result supplies their tree structure.

    The replay buffers, `batches` and `variables`, have a leading dimension
    of window slots, followed by the original batch or mutable-collection
    dimensions. Only the collections that `Aux.variables` rewrites need a
    snapshot of what each record read. `tokens` is the real tokens of the
    window's accepted microbatches, as two uint32 words, which its commit
    counts toward a run's tokens; None where the objective counts none.
    `batch_statistics` holds detached statistics of the current step's
    logical minibatch (`Objective.batch_statistics`) across its `split` parts.
    """
    gradient: Variables | None
    mass: jax.Array | None
    statistics: tuple[jax.Array, ...]
    effects: tuple[jax.Array, ...]
    qk_stats: Variables | None
    batches: Batch | None
    variables: Variables | None
    attempts: jax.Array | None
    tokens: jax.Array | None = None
    batch_statistics: tuple[jax.Array, ...] | None = None
    replayed_statistics: tuple[jax.Array, ...] | None = None
    statistics_stamp: jax.Array | None = None
    fill: jax.Array | None = None
    spanned: jax.Array | None = None
    amax: Variables | None = None
    """The largest magnitude each delayed-scaling NVFP4 projection recorded over the window's microbatches
    so far (`dew.objectives.base.Aux.amax`, `largest_recorded`), zeros while it holds none (the identity
    of a largest magnitude), which its commit rolls into the projections' histories; None in a run that
    keeps none."""
    started: WindowStart | None = None
    """The state's fields as at the window's first attempt (`WindowStart`), the ones its last update left,
    which a run that ends inside the window saves (`last_commit`), kept through a rejection that drops what
    the window held."""

    def replays(self, other: Accumulation | None) -> bool:
        """Whether this window's replay slots hold batches of the shapes `other`'s do, so a step
        compiled for `other` reads it: a batch ramp's stage changes them, and a pooled mean,
        which keeps no batch, replays none. A batch's few fields are compared leaf by leaf, without
        building a tree, as a ramped run's runner does each step."""
        return _laid_alike(self.batches, None if other is None else other.batches)

    def sums(self, other: Accumulation | None) -> bool:
        """Whether this window's gradient sums are laid out as `other`'s, so a step compiled for `other` adds
        to them: a looped block's matrices each its handed copy's stacked partial sum
        (`dew.training.narrow.HandedCopies`) or each its own, as an earlier Dew saved it."""
        return _laid_alike(self.gradient, None if other is None else other.gradient)

    def pools(self, other: Accumulation | None) -> bool:
        """Whether this window's pooled statistics are the leaves `other`'s are, so a step compiled for
        `other` continues its sums: an objective whose statistics gained a term (an indexer's KL beside its
        prediction, row 13705) pools more leaves than a window an earlier Dew saved holds, at any stage."""
        def pooled(window: Accumulation | None) -> tuple:
            return (None,) * 3 if window is None else (window.statistics, window.batch_statistics,
                                                       window.replayed_statistics)

        return _laid_alike(pooled(self), pooled(other))


def paired(donor: Accumulation | None, window) -> dict[int, int]:
    """Each leaf of `window` (arrays or shapes, by its place among its leaves) a leaf of `donor`, the empty
    window it replaces, of its shape and dtype takes the place of: that leaf's place among `donor`'s, each
    of `donor`'s taken once, in order. None where there is no `donor`."""
    free: dict[tuple, collections.deque[int]] = collections.defaultdict(collections.deque)
    for index, leaf in enumerate(jax.tree.leaves(donor)):
        free[(tuple(leaf.shape), jnp.dtype(leaf.dtype))].append(index)
    pairs = {}
    for index, leaf in enumerate(jax.tree.leaves(window)):
        held = free.get((tuple(leaf.shape), jnp.dtype(leaf.dtype)))
        if held:
            pairs[index] = held.popleft()
    return pairs


def taken(donor: Accumulation | None, window) -> tuple[list, list]:
    """The leaves of `window` no leaf of `donor` takes the place of (`paired`), which a window built over
    `donor` allocates afresh, the rest its buffers donated (`dew.training._windows.laid_out`), and
    `donor`'s leaves none takes, which it lets go."""
    pairs = paired(donor, window)
    used = set(pairs.values())
    return ([leaf for index, leaf in enumerate(jax.tree.leaves(window)) if index not in pairs],
            [leaf for index, leaf in enumerate(jax.tree.leaves(donor)) if index not in used])


def occupancy(window: Accumulation | None) -> jax.Array:
    """The microbatches `window` holds (`Accumulation.fill`), 0 where a run keeps none (a window of one
    microbatch): where a step's microbatch takes its slot, whether it closes the window, and whether a
    checkpoint keeps it."""
    if window is None:
        return jnp.zeros((), jnp.int32)
    assert window.fill is not None, "a run's window states its occupancy"
    return window.fill


def occupied(window: Accumulation | None, phase: str = "accumulation occupancy") -> int:
    """The most microbatches any group of `window` holds (`occupancy`), read on the host through the
    pool's agreement (`collective_host`, every process calling it, `phase` naming the read): a reduction on
    the devices compiled a program of the occupancy's placement, a restored window's another than a fresh
    one's, which a resume compiled anew. Every read of whether a window holds microbatches is this one."""
    if window is None:
        return 0
    from dew.collective import collective_host

    return int(np.max(collective_host(occupancy(window), phase=phase)))


@dataclasses.dataclass(frozen=True)
class Open:
    """What holds a state's update open (`update_open`). `attempts`: the most any group's window has spanned
    since it opened (`Accumulation.spanned`), a rejected attempt's among them though the window holds nothing
    of it: no checkpoint holds the window, nor the place in its update a resume would open the next one at
    (`without_window`), and a run's end rolls it back (`last_commit`). `held`: whether the optimizer holds an
    input it took (`dew.held_updates.input_held`), which its own state holds, so a save holds it whole. A
    DiLoCo group's held input is its own saved state and moves no weight the run's work reads, which the
    groups' meetings alone move: none counts. `update`: the updates the state has committed
    (`TrainState.updates`), and `began`: the attempted step its window began at (`Accumulation.started`,
    `WindowStart.step`), the groups' latest, read in the same round, which together name the update it
    stands in (`at`)."""

    attempts: int = 0
    held: bool = False
    update: int = 0
    began: int = 0

    def __bool__(self) -> bool:
        return self.attempts > 0 or self.held

    @property
    def at(self) -> tuple[int, int]:
        """The update it stands in: two updates in turn whose windows hold alike told apart by the updates
        committed (row 21329, `dew.training.contest.Contest.met`), and a window a rejected closing attempt
        dropped, which commits nothing, from the next by the step each began at (row 21449: an update
        another step opened after a rejection was read as the one dropped)."""
        return self.update, self.began


def update_open(state, phase: str = "update open") -> Open:
    """Whether `state` stands inside an update, and what holds it open (`Open`), read on the host in one
    round of the pool's agreement (`collective_host`, every process calling it, `phase` naming the read): the
    boundary every step's work goes by. Saves, evaluations, cooldowns, a pause and a preemption wait while an
    update is open, and a run that ends inside one ends at its last commit (`dew.training._fit.FitRun`)."""
    window = state.window
    clocks = held_clocks(state.opt_state) if state.inner is None else []
    if window is None and not clocks:
        return Open()
    from dew.collective import collective_host

    began = None if window is None or window.started is None else window.started.step
    spanned, clocks, updates, began = collective_host(
        (None if window is None else window.spanned, clocks, state.updates, began), phase=phase)
    return Open(0 if spanned is None else int(np.max(spanned)), any(int(np.max(clock)) for clock in clocks),
                int(np.max(updates)), 0 if began is None else int(np.max(began)))


def local_count(value: jax.Array) -> int:
    """The largest element of `value` this process holds (its first addressable shard's), read with no
    round across the pool: a count every device holds alike (the fill of a run's one window), which each
    process reads of its own (`occupied` reads one through the pool's agreement, every process calling it)."""
    return int(np.max(np.asarray(value.addressable_data(0))))


@dataclasses.dataclass
class WindowCount:
    """The microbatches a window committed apart holds, counted on the host (row 15740,
    `dew.training.compiler.StepCompiler.runner`, `dew.training.guided.Trials.profiled`): read from a
    state's window where it is not the one it last returned (`read`, `returned`: its fill leaf, no other of
    the window's leaves held), each process its own (`local_count`), so no process waits on a round another
    does not enter; advanced a microbatch at a time, full every `size` (`filled`)."""

    size: int
    count: int = 0
    fence: jax.Array | None = None

    def read(self, window: Accumulation | None) -> None:
        """Take the count of `window`, a state's, where it is not the one returned last."""
        fill = None if window is None else window.fill
        if fill is None or fill is not self.fence:
            self.count = 0 if fill is None else local_count(fill)

    def filled(self) -> bool:
        """Count a microbatch pooled into the window: whether it filled it, the count then begun again."""
        self.count += 1
        if self.count < self.size:
            return False
        self.count = 0
        return True

    def returned(self, window: Accumulation | None) -> None:
        """Note `window` as the one returned, whose count this one is."""
        self.fence = None if window is None else window.fill


def _laid_alike(held, compiled) -> bool:
    """Whether two trees hold leaves of the same shapes and dtypes, compared leaf by leaf."""
    left, layout = jax.tree.flatten(held)
    right, other = jax.tree.flatten(compiled)
    return layout == other and all((a.shape, a.dtype) == (b.shape, b.dtype)
                                   for a, b in zip(left, right, strict=True))


def kept_window(held: Accumulation | None, pending: Accumulation, read: bool) -> bool:
    """Whether a state's window (`held`) is the one a step compiled for `pending`'s shapes reads.
    One that replays other shapes is replaced by an empty one where its `fill`, read only then (`read`, not
    for a step's shapes alone), is 0 in every group, and refused while it holds any. One that replays the
    step's batches but sums its gradient laid out otherwise (`Accumulation.sums`: a looped block's copies
    stacked across the window or not) is no refusal: it is laid out as the step's, what it holds kept
    (`relays`, `dew.training._windows.relaid`). One the step cannot continue is refused whatever it holds,
    by its shapes alone: one pooling a shared mean where the step replays its batches, or the other way
    (`mass` held or not), or one replaying the step's batches but pooling other statistics
    (`Accumulation.pools`): a resumed one pooled by an earlier Dew (an objective whose statistics gained a
    term since: an indexer's KL beside its prediction, row 13705)."""
    if held is None:
        return False
    replays = held.replays(pending)
    if (held.mass is None) != (pending.mass is None) or (replays and not held.pools(pending)):
        raise ValueError("the state's accumulation window pools other statistics than the step's, which it "
                         "cannot continue: resume from a step that closed its window, or with the Dew that "
                         "wrote it")
    if replays:
        return held.sums(pending)
    if read and held.fill is not None and (count := occupied(held)):
        raise ValueError(f"the state's part-filled accumulation window ({count} in) holds batches of other "
                         "shapes than the step's, which it cannot replay")
    return False


def relays(held: Accumulation | None, pending: Accumulation) -> tuple[Accumulation, Variables] | None:
    """A state's window (`held`) that replays the batches of a step compiled for `pending` but sums its
    gradient laid out otherwise, and those sums, which the step reads once they are laid out as its own where
    the window holds microbatches (`dew.training._windows.window_for`); None where the step keeps the window
    as it is or lays its own out. A window replaying the step's batches pools as the step does
    (`kept_window`), so it sums a gradient exactly where the step does, a shared mean's (row 21391: two
    layouts at one split, one stacking its looped block's copies across the window and the other not, and a
    part-filled window one opened was refused by the other's step)."""
    if held is None or held.gradient is None or not held.replays(pending) or held.sums(pending):
        return None
    return held, held.gradient


REPLICA: Mapping[str, bool] = MappingProxyType({"replica": True})
"""The metadata marking a `TrainState` field each DiLoCo replica holds its own of (`Replicas`): the one
declaration of the replicas' state, from which `Replicas` and `REPLICA_FIELDS` are made."""


class ReplicaState(Protocol):
    """DiLoCo's inner copies (`dew.training.diloco`) as their readers are typed: each replica group's own
    state stacked on a first axis that the mesh's diloco axis splits, its clocks of accepted microbatches
    and committed updates, its variables, optimizer state, EMA, loss scale, pooling window and held
    tokens, each as a `TrainState` field of one run holds them. `Replicas` is made from the fields
    `TrainState` marks `REPLICA`, which tests/test_diloco.py holds this view to; it is a dataclass, which
    `dataclasses.replace` takes."""

    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[Any]]]
    microstep: jax.Array
    updates: jax.Array
    variables: Variables
    opt_state: optax.OptState
    ema: Variables | None
    scale: DynamicScale | None
    accumulation: Accumulation | None
    deferred: jax.Array | None


class Count:
    """A run's token and example counts as low/high uint32 words, without enabling x64 in JAX."""

    @staticmethod
    def examples(bound: int | None, shape: tuple[int, ...] = ()) -> jax.Array | None:
        """The initial clock, one per group where a window stacks them, absent on other budgets."""
        return None if bound is None else jnp.zeros((*shape, 2), jnp.uint32)

    @staticmethod
    def words(values) -> np.ndarray:
        values = np.asarray(values, np.uint64)
        return np.stack((values.astype(np.uint32), (values >> np.uint64(32)).astype(np.uint32)), axis=-1)

    @staticmethod
    def _plus(left, right):
        low = left[0] + right[0]
        return low, left[1] + right[1] + (low < left[0]).astype(jnp.uint32)

    @classmethod
    def add(cls, left, right) -> jax.Array:
        return jnp.stack(cls._plus(left, right))

    @classmethod
    def sum(cls, rows: jax.Array) -> jax.Array:
        return jnp.stack(jax.lax.reduce((rows[:, 0], rows[:, 1]),
                                       (np.uint32(0), np.uint32(0)), cls._plus, (0,)))

    @staticmethod
    def host(words) -> int:
        words = np.asarray(words)
        return int(words[0]) + (int(words[1]) << 32)

    @staticmethod
    def fraction(words: jax.Array, bound: int) -> jax.Array:
        """Convert only the schedule's reading to float, keeping both words in the state."""
        low, high = words.astype(jnp.float32)
        return (high * float(1 << 32) + low) / float(bound)


@struct.dataclass
class TrainState:
    """Holds everything a run must checkpoint to resume where it stopped.

    It keeps three separate counters. `step` counts attempted steps, and
    together with the root `key`, which never changes, and a microbatch's
    place in its step, it determines each training draw. `microstep` counts
    accepted microbatches, which a step's batch is read in one or more of
    (`Trainer.compile`), and the objective's schedules read it per step; a
    dropped window (`dropped_window`) takes back the ones it held.
    `updates` counts committed updates, and the optimizer's and the EMA's
    schedules read it.

    The loss scaler (`scale`) and the partial accumulation window
    (`accumulation`) are numerical state too, so they are saved in the same
    checkpoint as the parameters.
    """
    step: jax.Array
    microstep: jax.Array = struct.field(metadata=REPLICA)
    updates: jax.Array = struct.field(metadata=REPLICA)
    variables: Variables = struct.field(metadata={'variables': True, **REPLICA})
    opt_state: optax.OptState = struct.field(metadata=REPLICA)
    ema: Variables | None = struct.field(metadata={'variables': True, 'averages': 'variables', **REPLICA})
    key: jax.Array
    scale: DynamicScale | None = struct.field(metadata=REPLICA)
    window_size: jax.Array
    accumulation: Accumulation | None = struct.field(default=None, metadata=REPLICA)
    consumed: jax.Array | None = dataclasses.field(default=None, metadata={"optional": True})
    """The source examples the run's dispatched batches consumed, two uint32 words, on an examples budget
    (`dew.batch.EXAMPLES_CONSUMED`): each step adds what its microbatch's real rows were the last rows of,
    whether or not the update it joins commits, so the run's schedules and cadences read its progress
    exactly, the same on every process; None in a run counted otherwise, which a checkpoint that holds
    none restores (`OPTIONAL`)."""
    deferred: jax.Array | None = dataclasses.field(default=None, metadata={"optional": True, **REPLICA})
    """The real tokens of the calls whose updates the optimizer holds back
    (`dew.held_updates.update_applied`), two uint32 words (`Count`),
    committed with the update that applies them; None for an optimizer that applies every update, which
    a checkpoint that holds none restores."""
    inner: ReplicaState | None = dataclasses.field(default=None, metadata={"optional": True})
    """DiLoCo's replicas' inner state (`dew.training.diloco`), where the variables, the EMA and the
    optimizer state above are the outer model's and its outer optimizer's; None in a run of one copy,
    which a checkpoint that holds none restores."""
    compute: Variables | None = struct.field(default=None,
                                             metadata={'checkpointed': False, 'variables': True})
    """The lower-precision copies of the parameters that the forward pass reads, such as bf16 copies
    of fp32 weights, written by the update (`dew.training.narrow`).

    They are derived from `variables`, so no checkpoint holds them and a
    restored state starts without them.
    """
    checkpoint_training: str | None = struct.field(pytree_node=False, default=None,
                                                   metadata={'checkpointed': False})
    """Canonical JSON of the admitted checkpoint's `training` record when `Objective.resumed` departed from
    the trainer's `_stated_objective`; `None` for fresh or unchanged states."""
    form: HeldForm | None = struct.field(pytree_node=False, default=None,
                                         metadata={'checkpointed': False, 'laid': True})
    """The form a trainer holds the state in past its stored one (`dew.training.stages.HeldForm`): its runs
    stacked by stage, its host tables padded past their own rows; None for a state held as it is stored. What
    writes or exports the state reads its form here, a trainer's checkpoint and a `Checkpoints.save` of it
    outside one alike (row 20766), and a restore keeps its template's (`LAID`), which it reads onto."""

    @property
    def averaged(self) -> Variables:
        """The objective's EMA leaves merged into the live variables.

        Raises `ValueError` when the objective keeps no EMA.
        """
        if self.ema is None:
            raise ValueError(
                "the objective keeps no EMA, so there are no averaged weights; "
                "read state.variables")
        return merge(self.variables, self.ema)

    @property
    def window(self) -> Accumulation | None:
        """The pooling window a step reads: the run's own, or under DiLoCo its groups', stacked
        (`Replicas.accumulation`)."""
        return self.accumulation if self.inner is None else self.inner.accumulation

    @property
    def pending_tokens(self) -> jax.Array | None:
        """The real tokens consumed but not yet committed, two words, which a run's clocks count pending
        (`TokenClock`): an update's open window's (`Accumulation.tokens`) and those the optimizer holds back
        for the update that applies them (`deferred`), the run's own, or under DiLoCo the first group's,
        each group counting the whole batch's tokens as the run commits them; None where it counts neither
        (row 3930: the held tokens left out, a budget's bound fell short of what the next update commits)."""
        window = self.window
        held = self.deferred if self.inner is None else self.inner.deferred
        windowed = None if window is None or window.tokens is None else window.tokens
        if self.inner is not None:
            windowed, held = (None if words is None else words[0] for words in (windowed, held))
        if windowed is None or held is None:
            return held if windowed is None else windowed
        return Count.add(windowed, held)

    def with_window(self, window: Accumulation | None) -> TrainState:
        """This state with `window` as the window its step reads (`window`)."""
        if self.inner is None:
            return dataclasses.replace(self, accumulation=window)
        return dataclasses.replace(self, inner=dataclasses.replace(self.inner, accumulation=window))


def without_window(state: TrainState) -> TrainState:
    """`state` as a checkpoint holds it: without its window (`window`), under DiLoCo its groups'. A
    checkpoint lands where an update commits, which clears every field of the window but its gradient sum and
    batch statistics, and the next window's first microbatch replaces those unread
    (`dew.training.transaction`),
    so the empty window a resume allocates (`dew.training._windows.allocated_window`) is the same window, and
    the sum, a trainable-size float32 tree, is no checkpoint's (row 4309: ~36 GB of a 9B run's ~112 GB).
    Refused inside its window's update (`Open.attempts`), which no checkpoint holds (`last_commit`); an input
    its optimizer holds is the optimizer state's, saved whole (`Open.held`)."""
    if attempts := update_open(state, phase="checkpoint window").attempts:
        raise ValueError(f"the state stands {attempts} attempts into an update, which a checkpoint does not "
                         "hold: save it where the update commits, or as its last update left it "
                         "(`dew.state.last_commit`)")
    return state if state.window is None else state.with_window(None)


CHECKPOINTED = tuple(field.name for field in dataclasses.fields(TrainState)
                     if field.metadata.get('checkpointed', True))
"""The train-state fields a checkpoint holds, by their names; a field its
declaration marks `checkpointed=False` is rebuilt on resume."""

LAID = tuple(field.name for field in dataclasses.fields(TrainState) if field.metadata.get('laid'))
"""The train-state fields that say how a state is laid out rather than what it holds (its `form`): no
checkpoint holds them, and a restore keeps its template's, which it reads the state onto."""

OPTIONAL = tuple(field.name for field in dataclasses.fields(TrainState) if field.metadata.get('optional'))
"""The checkpointed train-state fields a run may hold none of, as a run on another clock holds no
examples consumed: a checkpoint that holds none restores None (`dew.checkpoints`), whichever Dew wrote it."""

REPLICA_FIELDS = tuple(field.name for field in dataclasses.fields(TrainState)
                       if all(field.metadata.get(key) == value for key, value in REPLICA.items()))
"""The `TrainState` fields each DiLoCo replica holds its own of, in their order (`REPLICA`)."""

Replicas = struct.dataclass(type("Replicas", (), {
    "__module__": __name__,
    "__doc__": "DiLoCo's inner copies (`ReplicaState`), a pytree of the `REPLICA_FIELDS`, each replica "
               "group's own stacked on a first axis.",
    "__annotations__": {field.name: field.type for field in dataclasses.fields(TrainState)
                        if field.name in REPLICA_FIELDS}}))
"""DiLoCo's inner copies (`ReplicaState`), made as `TrainState` declares the `REPLICA_FIELDS`: a class of
their annotations alone, which `struct.dataclass` makes the pytree."""

MODEL_STATE = ("step", "microstep", "updates", "variables", "ema")
"""The train-state fields that say which model a step holds, its counters, variables and EMA:
what `restore_best` returns of the best step and a weights-only snapshot keeps."""


def held_fields(*, weights_only: bool = False) -> tuple[str, ...]:
    """The fields a checkpoint holds, by their names: its model alone (`MODEL_STATE`) where `weights_only`,
    else every field a checkpoint holds (`CHECKPOINTED`). The one selection a save stages
    (`dew.checkpoints._laid.stored_fields`) and writes (`Checkpoints._stage_item`)."""
    return MODEL_STATE if weights_only else CHECKPOINTED


VARIABLE_FIELDS = tuple(field.name for field in dataclasses.fields(TrainState)
                        if field.metadata.get('variables'))
"""The train-state fields that each hold a variables tree, keyed by collection (`params`,
`FROZEN`, ...), as their declarations mark them; the optimizer's state mirrors the trained
parameters' paths instead."""

AVERAGES: Mapping[str, str] = MappingProxyType({
    field.name: field.metadata['averages'] for field in dataclasses.fields(TrainState)
    if 'averages' in field.metadata})
"""Each train-state field that averages another's leaves, by name, to the field it averages: the EMA of
the variables, which a checkpoint stores as its difference from them (`dew.checkpoints`), the run's and
each DiLoCo group's."""


def _loaded_paths[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> set[tuple]:
    """The paths of the parameters `objective` loaded, in the layout it initializes them in: a store a
    stage-local run handed on, its layers stacked by stage, read on its stored layers as `Objective.init`
    reads it (`stored_layers`), its shapes alone traced (row 15196: compared as stored, every layer of such
    a store was classed drawn fresh, kept narrow or narrowed)."""
    from dew.nn.backbones.layer_names import stored_layers
    from dew.objectives.drawn import held_read, held_traced

    held = objective.held_variables() or {}
    if "params" not in held:
        return set()
    # A placed run's rows (`held_traced`) traced as the rows they are, none read.
    laid = jax.eval_shape(lambda tree: stored_layers(objective, held_read(tree)),
                          {"params": held_traced(held["params"])})
    return {path for path, _ in jax.tree_util.tree_leaves_with_path(laid["params"])}


def drawn_in[LossT, EffectsT](variables: Variables, dtype: DTypeLike | None,
                               objective: Objective[LossT, EffectsT], numerics: Numerics | None = None
                               ) -> Variables:
    """`variables` with each floating parameter the run trains stored as the run states its storage: every
    leaf of `params` it draws fresh (its objective holds no loaded tree for it, or a module drawn beside a
    loaded base, `Objective.fresh_modules`) in `dtype`, as Flax's `param_dtype` would draw it, None leaving
    it as its module drew it; and every leaf its objective loaded widened to `dtype`, else `numerics`'
    parameter dtype, else float32, where it is stored narrower, and none narrowed. A checkpoint's narrower
    storage says how it is read (`Pretrained.load`'s `param_dtype`, a release's own), not what a run trains
    in, as MaxText's `weight_dtype`: a bfloat16 release trains float32 masters unless the run states
    bfloat16 (`Trainer`'s `numerics`, their `dtypes.params`), whose updates below bfloat16's resolution
    would be lost (a public change, 2026-12-03: a loaded base stayed as its source stored it). A leaf held
    wider stays so: a float64 load, an adapter's float32 factors under bfloat16 parameters
    (`dew.lora.FACTOR_DTYPE`, as PEFT keeps them). Frozen trees (`FROZEN`, an adapter's base, a teacher) are
    no parameters a run trains and stay as stored."""
    from dew.nn.backbones.layer_names import over_rows

    kept = _loaded_paths(objective)
    if dtype is None and not kept:
        return variables
    fresh = tuple(f"{module}/" for module in objective.fresh_modules())
    stated = dtype if dtype is not None else None if numerics is None else numerics.dtypes.params
    least = jnp.dtype(jnp.float32 if stated is None else stated)

    def stored(path, leaf):
        if not jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf
        if path not in kept or f"{parameter_name(path)}/".startswith(fresh):
            return leaf if dtype is None else over_rows(_as_dtype, leaf, jnp.dtype(dtype))
        # Passed through where it is stored as wide: the leaf the objective holds, which placing streams
        # into place (`Trainer.place`), never a copy of it.
        widened = jnp.promote_types(leaf.dtype, least)
        return leaf if widened == leaf.dtype else over_rows(_as_dtype, leaf, widened)
    return {**variables, "params": jax.tree_util.tree_map_with_path(stored, variables["params"])}


def _as_dtype(leaf: jax.Array, dtype: jnp.dtype) -> jax.Array:
    """`leaf` in `dtype`."""
    return leaf.astype(dtype)


def apart[State: TrainState](state: State, at: Sequence[Sequence[str]] = ((FROZEN,),)
                             ) -> tuple[State, dict[str, Variables]]:
    """`state` less its frozen trees, and those trees by their paths, of the paths `at` names the ones it
    holds: by default its frozen collection (`variables[FROZEN]`), and on a host run every tree it keeps
    beside the accelerator (`dew.training.execution.frozen_trees`), a distillation's teacher too. A step
    donates the first and reads the second, so the frozen arrays are one set of buffers a run shares
    with the tree its objective holds (`together`), and a host run's compiled commit reads none of
    them. A state's shardings or shapes split the same way, each tree named by its path joined by "/", as
    a program's placements name a tree's entries."""
    held = {"/".join(path): tree for path in at if (tree := at_path(state.variables, path)) is not None}
    if not held:
        return state, held
    paths = [tuple(path.split("/")) for path in held]
    return dataclasses.replace(state, variables=without(state.variables, paths)), held


def together[State: TrainState](moving: State, held: Mapping[str, Variables]) -> State:
    """The state `apart` split, its frozen trees the very arrays given."""
    variables = moving.variables
    for path, tree in held.items():
        variables = placed_at(variables, path.split("/"), tree)
    return moving if not held else dataclasses.replace(moving, variables=variables)
