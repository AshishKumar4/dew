"""A looped decision model's scoring walked from the host between its loop's pieces (`walked`): each block's
first pass after the layers before it, each later pass, the head's read, a pass's size each, the same programs
a pass shape whatever the reading (one pass, every pass, a confidence exit stopping rows between passes), so a
cold start compiles those and no switch over the batch's buckets holds a copy of a block
(`dew.nn.backbones.looping.LoopPiece`).
A confidence exit's rows not yet sure run on moved whole into the fewest windows of their device's
(`PackedPass`).
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dew import _cache
from dew._records import scoped
from dew.data.packing import first_fit_windows
from dew.decision.inputs import DecisionInputs
from dew.decision.model import DecisionModel, ScoringCarry
from dew.decision.questions import KINDS
from dew.distributed.placement import explicit_axes
from dew.mesh import SEQUENCE_AXIS
from dew.nn.backbones.pass_published import PassPublished
from dew.nn.inputs import ModelInputs, RowPlan, mesh_of, request_axes
from dew.nn.kernels.options import answering as program, calls_staged, compiling_together
from dew.nn.pass_rules import residual_reads
from dew.nn.protocols import Looped, WalksInPieces
from dew.nn.sharding import prefix_whole

if TYPE_CHECKING:
    from dew._records import JSON
    from dew.batch import Batch, Variables
    from dew.data.pipeline import Pack
    from dew.decision.task import ConfidenceExit, Decide
    from dew.nn.kernels.options import CompiledCall


@dataclasses.dataclass
class _Walk:
    """Each possible execution of a warmed pass shares the prefix before its exit decision."""
    answers: tuple = ()
    branches: list[int] = dataclasses.field(default_factory=list)
    retained: dict[int, list[tuple]] = dataclasses.field(default_factory=dict)
    placements: list[tuple[int, jax.ShapeDtypeStruct, jax.ShapeDtypeStruct]] = dataclasses.field(
        default_factory=list)

    def measure(self, call):
        with scoped(_MEASURING, self):
            self.answers = call()[0]

    def footprints(self, calls: Sequence[CompiledCall]):
        """Charge each call its largest live set over the continuations it can reach. During a
        reshard the source stays until the destination is ready. No alternative is held beside it."""
        from dew.telemetry.instrumentation import compiled_memory

        costs = [(0, 0)] * len(calls)
        origins = {}
        for call in calls:
            produced = jax.tree.leaves(call.outputs)
            shardings = jax.tree.leaves(call.executable.output_shardings)
            origins.update((id(leaf), sharding) for leaf, sharding in zip(produced, shardings, strict=True))
        aliases = {}
        for _, source, placed in self.placements:
            layout = origins.get(id(source), source.sharding)
            if layout is not None and layout.is_equivalent_to(placed.sharding, len(source.shape)):
                aliases[id(placed)] = aliases.get(id(source), id(source))

        def charges(tree):
            return _charges(tree, origins, aliases)

        shared = self.branches[0] if self.branches else 0
        for start, end in itertools.pairwise([*(self.branches or [0]), len(calls)]):
            live = charges(self.answers)
            indices = [*range(shared), *range(start, end)]
            for index in reversed(indices):
                executable, inputs, outputs, _ = calls[index]
                # Follow a placement back to its producer, including the final answer.
                next_call = index + 1
                live.update(charges(self.retained.get(next_call)))
                overlap = 0
                for at, source, placed in reversed(self.placements):
                    if at != next_call or id(placed) not in live:
                        continue
                    overlap += live.pop(id(placed))
                    live.update(charges(source))
                for leaf in jax.tree.leaves(outputs):
                    live.pop(id(leaf), None)
                given = charges(inputs)
                live.update(given)
                peak = sum(live.values()) + overlap
                stats = compiled_memory(executable)
                built = min(sum(given.values()), stats.argument) if stats else 0
                costs[index] = max(costs[index], (peak, built))
        return [(call.executable, *cost) for call, cost in zip(calls, costs, strict=True)]


_MEASURING: contextvars.ContextVar[_Walk | None] = _cache.untraced(
    contextvars.ContextVar("scoring_walk", default=None))


def _charges(tree, origins, aliases) -> dict[int, int]:
    """Weights are resident. Each host input and staged output is one allocation per shard."""
    from dew.distributed.placement import allocated_bytes

    def charge(leaf):
        sharding = origins.get(id(leaf), leaf.sharding)
        return (math.prod(leaf.shape) * leaf.dtype.itemsize if sharding is None else
                allocated_bytes(leaf.update(sharding=sharding)))

    return {aliases.get(id(leaf), id(leaf)): charge(leaf) for leaf in jax.tree.leaves(tree)
            if isinstance(leaf, jax.ShapeDtypeStruct)}


def _retained(*values) -> None:
    """Mark the last call during which the caller still holds these buffers."""
    if (walk := _MEASURING.get()) is not None:
        walk.retained.setdefault(calls_staged(), []).append(values)


class _NoRoom(MemoryError):
    """At least one process lacked memory for a scoring compile."""


@contextlib.contextmanager
def _publishing():
    """Agree before settling any reservation. A rejected batch leaves no rank holding its keys."""
    from dew._coordination import agreed_count, participants
    from dew.communicators import CommunicatorRoom
    from dew.nn.kernels.compiling import OutOfDeviceMemory

    error: BaseException | None = None
    capacity = False
    try:
        yield
    except (CommunicatorRoom, OutOfDeviceMemory) as room:
        error, capacity = room, True
    except BaseException as failure:
        error = failure

    def ready_here() -> bool:
        if error is not None and not capacity:
            raise error
        return error is None

    _, ready = agreed_count("scoring warm-up", ready_here, bool)
    if ready < len(participants()):
        raise _NoRoom("scoring programs exceed device memory") from error


def admitted_shares(mesh: jax.sharding.Mesh, attempts: Sequence[Callable]) -> list[float | None]:
    """The share of each candidate pass's rows its devices hold room for, 1 where it fits, the least any
    process reads: compiled together, a refused group split to find which pass needs less room. A pass short
    of room is sized by its compile's memory: what it places beside its resident bytes and its temporaries
    (`admission`) against what its devices left them; None where no compile measured it (its compile alone
    refused). A pass short of room lets go of the programs no pass that fits runs, before a smaller one
    compiles: none runs again, and where a device holds a workspace for the programs it has loaded
    (`dew.telemetry.room.reserved`), theirs would leave the smaller less than the share told it."""
    from dew._coordination import agreed, agreed_values
    from dew.nn.kernels.options import compiled_passes
    from dew.telemetry.room import workspace_share
    from dew.training.memory import step_fits_admitted

    walks = [_Walk() for _ in attempts]
    pending = [functools.partial(walk.measure, call) for walk, call in zip(walks, attempts, strict=True)]
    try:
        pieces = compiled_passes(pending, publishing=_publishing)
    except _NoRoom:
        if len(attempts) == 1:
            return [None]
        half = len(attempts) // 2
        return admitted_shares(mesh, attempts[:half]) + admitted_shares(mesh, attempts[half:])
    plans = agreed("scoring live buffers", lambda: [walk.footprints(calls)
                                                     for walk, calls in zip(walks, pieces, strict=True)])

    def share(piece: jax.stages.Compiled, held: int, built: int) -> float | None:
        fits, headroom, terms = step_fits_admitted(piece, mesh, held, built)
        if fits or headroom is None:
            return 1.0 if fits else None
        return workspace_share(headroom, terms)

    def least(shares: Sequence[float | None]) -> float | None:
        known = [share for share in shares if share is not None]
        return min(known, default=1.0) if len(known) == len(shares) else None

    local: list[JSON] = [least([share(*call) for call in calls]) for calls in plans]
    _, every = agreed_values("scoring room", lambda: local, lambda shares: shares)
    ranks = [[share if isinstance(share, float) else None for share in rank]
             for rank in every if isinstance(rank, list)]
    shares = [least(each) for each in zip(*ranks, strict=True)]
    fitting = {id(call.executable) for fit, calls in zip(shares, pieces, strict=True) if fit is not None
               and fit >= 1 for call in calls}
    for call in itertools.chain.from_iterable(pieces):
        if id(call.executable) not in fitting:
            call.program.forgotten(call.executable)
    return shares


type Window = tuple[Batch, tuple[int, ...]]
"""A window's fields by name and the rows it holds, in the order its packer laid them, which its segment
ids number from 1 (`dew.data.packing.placed_windows`)."""


@dataclasses.dataclass(frozen=True)
class PackedPass:
    """One packed pass. Each window lists the documents it holds in segment order. `read` lays
    those documents out again when the continuation compacts the unsure rows."""

    documents: Sequence[Batch]
    pack: Pack
    windows: Sequence[Window]
    read: Callable[[Sequence[Window]], tuple[Mapping[str, np.ndarray], DecisionInputs]]
    batch: Mapping[str, np.ndarray]
    rows: int
    plan: RowPlan
    padding: bool = False

    @functools.cached_property
    def placed(self) -> np.ndarray:
        """Each placed window's own among `windows` `[count]`: a window repeating another to fill the pass's
        rows and its mesh's (`RowPlan.pad`), the one it repeats."""
        windows = np.arange(len(self.windows))
        return self.plan.pad(RowPlan(None, len(windows), self.rows, 0, 1).pad(windows))

    @property
    def repeats(self) -> jax.Array:
        """Whether each placed window repeats another `[count]`, whose rows the walk stops as it stops a sure
        row: their answers are read by none."""
        plan = self.plan
        real = 0 if self.padding else len(self.windows)
        return plan.place(staged(plan.pad(np.arange(self.rows) >= real) | plan.padding))


class _Moved(NamedTuple):
    """A window of a confidence exit's later passes (`_relaid`): its fields, each of its rows' place in the
    pass it moves from and segment id there in order, and whether its answers are read (a window filling its
    device's rows, none of them)."""

    fields: Batch
    rows: tuple[tuple[int, int], ...]
    read: bool


def walked(decide: Decide, variables: Variables, inputs: DecisionInputs, media: ModelInputs | None,
           confidence_exit: ConfidenceExit | None, laid: PackedPass | None,
           depths: tuple[int, ...] | None = None
           ) -> tuple[jax.Array | tuple[jax.Array, ...], jax.Array | None, jax.Array | None]:
    """Walk the backbone by compiled pieces, sharing earlier passes across depths. With a confidence
    exit, either compact unsure windows or continue the whole pass. A warm-up visits all possible
    continuations without reading any device values. Return the logits, optional per-question exit
    pass and number of windows each later pass evaluated."""
    model, backbone = decide.model, decide.model.backbone
    assert isinstance(backbone, Looped) and backbone.loop is not None, "a looped backbone's walk"
    loop = backbone.loop
    steps, last = loop.steps, 0 if loop.blocks is None else len(loop.blocks) - 1
    after = steps if confidence_exit is None else min(confidence_exit.after, steps)
    opened = program(type(model).scoring_opened, static_argnums=(0,), static_argnames=("block",))
    later = program(type(model).scoring_later, static_argnums=(0,), static_argnames=("block",))
    answered = program(type(model).scoring_answered, static_argnums=(0,))
    # Only the first pass needs the raw media.
    fields = None if media is None else dataclasses.replace(media, conditioning={})
    offsets = residual_reads(loop) is not None
    # Auto partitioning chooses each piece's output layout only at compile time. Give the next
    # piece the row plan's placement in both warm-up and execution, including after compaction.
    sharding = inputs.tokens.sharding
    put, put_offsets = _placing(sharding if isinstance(sharding, jax.sharding.NamedSharding) else None)

    def placed(value):
        if not isinstance(sharding, jax.sharding.NamedSharding):
            return value
        return _by_rows(value, put, put_offsets, reads_offsets=offsets)

    def advance(value, rows, step, block):
        return placed(later(model, variables, value, rows, np.int32(step), media=fields, block=block))

    def answer(value, rows):
        return _mapped(put, answered(model, variables, value, rows, media=fields))

    # The caller of a multi-pass helper would keep its input for the helper's entire lifetime.
    # Replace the carry at each step, including before opening another block.
    held = opened(model, variables, inputs, media=media)
    reads = depths or (after,)
    answers = []
    for block in range(last + 1):
        if block:
            held = opened(model, variables, inputs, media=fields, held=held, block=block)
        held = placed(held)
        for depth in range(1, (reads[-1] if block == last else steps) + 1):
            if depth > 1:
                held = advance(held, inputs, depth - 1, block)
            if block == last and depth in reads:
                answers.append(answer(held, inputs))
    if depths is not None:
        return tuple(answers), None, None
    logits, = answers
    if confidence_exit is None:
        return logits, None, None

    def continued(value, rows):
        value = placed(value)
        for step in range(after, steps):
            value = advance(value, rows, step, last)
        return answer(value, rows)

    # The pass's windows where its rows not yet sure move on whole (`_movable`), else None.
    moving = (laid if laid is not None and media is None and after < steps
              and _movable(held, inputs, laid.plan, offsets) else None)
    # The questions' temperatures as a response divides their logits by (`Calibration`).
    table = decide.calibration.temperatures.table([kind.kind for kind in KINDS], inputs.options.shape[-1])
    repeats = None if laid is None else laid.repeats
    sure, order, going, passes = program(_unsure_first, static_argnames=("after", "steps"))(
        logits, inputs, table, repeats, confidence_exit.rest_bound, after=after, steps=steps)
    sure, order = _mapped(put, (sure, order))
    merged = program(_merged, static_argnames="count")

    def completed(scores, *kept):
        _retained(held, inputs, logits, sure, order, going, passes, *kept)
        return scores

    def whole():
        return completed(merged(logits, continued(held, inputs), sure))

    def moved(moving: PackedPass, windows: Sequence[Sequence[_Moved]]):
        relaid, source, back, _ = _relaid(moving, windows)
        devices = _devices(moving.plan) * moving.plan.processes
        walk = program(_moved, static_argnames=("devices", "reads_offsets"))(
            held, source, relaid.segments, devices=devices, reads_offsets=offsets)
        gone = continued(walk, relaid)
        returned = program(_returned, static_argnames="devices")(logits, gone, back, devices=devices)
        return completed(returned, walk, relaid, source)

    def taken(plan: RowPlan):
        # The windows running on, placed as a pass of that many is, so its programs are that pass's.
        kept, held_inputs = program(_taken, static_argnames=("count", "reads_offsets"))(
            (held, inputs), order, count=plan.global_rows, reads_offsets=offsets)
        gone = continued(kept, _mapped(put, held_inputs))
        return completed(merged(logits, gone, sure, order, count=plan.global_rows), kept, held_inputs)

    width, length = inputs.tokens.shape

    def holding(count: int) -> RowPlan | None:
        plan = decide._plan_holding(mesh_of(variables), length, count)
        return plan if plan is not None and plan.global_rows < width else None

    if compiling_together():
        if after < steps:
            _staged(whole, moved, taken, holding, moving, media is not None, width)
        return logits, passes, None
    widths = [width] * (after - 1)
    documents = None if moving is None else _documents(moving, sure)
    if moving is not None and documents is not None:
        windows, size = documents
        if size == _halvings(moving)[0]:
            # A device's rows not yet sure fill its every window: each window runs on as it is.
            logits = whole()
        elif size:
            logits = moved(moving, _filled(moving, windows, size))
        widths += [size * _devices(moving.plan) * moving.plan.processes] * (steps - after)
    elif after < steps and (count := int(going)):
        plan = None if media is not None else holding(count)
        logits = whole() if plan is None else taken(plan)
        widths += [width if plan is None else plan.global_rows] * (steps - after)
    return logits, passes, jnp.asarray(widths + [0] * (steps - 1 - len(widths)), jnp.int32)


def _staged(whole: Callable[[], jax.Array], moved: Callable[[PackedPass, list[list[_Moved]]], jax.Array],
            taken: Callable[[RowPlan], jax.Array], holding: Callable[[int], RowPlan | None],
            moving: PackedPass | None, seen: bool, width: int) -> None:
    """Warm each continuation. Text windows move by device, schema windows by declared count,
    and image windows stay together."""
    def branch():
        if (walk := _MEASURING.get()) is not None:
            walk.branches.append(calls_staged())

    if moving is not None:
        (per, *sizes), devices = _halvings(moving), _devices(moving.plan)
        _agreed(moving.plan, per)
        branch()
        whole()
        for size in sizes:
            branch()
            moved(moving, [[_whole(moving, device * per + index) for index in range(size)]
                           for device in range(devices)])
        return
    plans = {None} if seen else {holding(count) for count in range(1, width + 1)}
    for plan in sorted((plan for plan in plans if plan is not None), key=lambda plan: plan.global_rows):
        branch()
        taken(plan)
    if None in plans:
        branch()
        whole()


def walks_in_pieces(model: DecisionModel) -> bool:
    """Whether `model` scores by its looped backbone's pieces (`walked`): a backbone that runs its loop a
    piece at a time (`WalksInPieces`), its loop of two passes or more walked fixed; any other, a tier-3
    source's among them, runs its loop whole."""
    backbone = model.backbone
    return isinstance(backbone, WalksInPieces) and backbone.walks_in_pieces()


def striped[T](windows: Sequence[T], plan: RowPlan) -> list[T]:
    """`windows` in the order `plan` places them so windows side by side (a request's) sit on different
    devices: each device's block of places takes one in turn with every other block that has room left, a
    block's room its places among the first `len(windows)` (the rest repeat them, `RowPlan.pad`), so a
    confidence exit's rows not yet sure spread over the devices, each of which moves its own (`walked`)."""
    devices = _devices(plan)
    if devices == 1:
        return list(windows)
    per = plan.count // devices
    rooms = [min(per, max(0, len(windows) - device * per)) for device in range(devices)]
    blocks: list[list[T]] = [[] for _ in range(devices)]
    device = 0
    for window in windows:
        while len(blocks[device]) == rooms[device]:
            device = (device + 1) % devices
        blocks[device].append(window)
        device = (device + 1) % devices
    return [window for block in blocks for window in block]


def _devices(plan: RowPlan) -> int:
    """The devices of this process `plan`'s windows split over, each holding as many of them in a block of
    its own (`RowPlan.sharding`); one off a mesh."""
    mesh = plan.mesh
    return 1 if mesh is None else math.prod(mesh.shape[axis] for axis in request_axes(mesh)) // plan.processes


def _halvings(laid: PackedPass) -> list[int]:
    """A device's windows of `laid`'s pass and their halvings, `[n, n // 2, ..., 1]`: the sizes its rows not
    yet sure run on in, each device as many (`walked`)."""
    sizes = [laid.plan.count // _devices(laid.plan)]
    while sizes[-1] > 1:
        sizes.append(sizes[-1] // 2)
    return sizes


def _movable(held: ScoringCarry, inputs: DecisionInputs, plan: RowPlan, reads_offsets: bool) -> bool:
    """Only token-local state can follow a document to a new window. Context, indices into
    other tokens, explicit meshes and sequence partitions require the original windows."""
    mesh = plan.mesh
    if inputs.context is not None or (mesh is not None and (
            mesh.shape.get(SEQUENCE_AXIS, 1) > 1 or set(request_axes(mesh)) & set(explicit_axes(mesh)))):
        return False
    loop, tokens = held.loop, tuple(inputs.tokens.shape)

    def led(tree, axis: int) -> bool:
        return all(not leaf.shape or (tuple(leaf.shape[axis:axis + 2]) == tokens
                                       and not jnp.issubdtype(leaf.dtype, jnp.integer))
                   for leaf in jax.tree.leaves(tree))

    def stored(store) -> bool:
        # A first pass's rows of what its later passes read (`PassPublished`) follow their tokens, each key's
        # document the window's it moves to (`_moved`).
        return all(value.holds_tokens(*tokens) if isinstance(value, PassPublished) else led(value, 0)
                   for value in (store or {}).values())
    return (led((loop.x, loop.injected), 0) and stored(loop.store) and stored(loop.left)
            and led((loop.bank, loop.first), 1 if reads_offsets else 0))


def _documents(laid: PackedPass, sure: jax.Array) -> tuple[list[list[_Moved]], int] | None:
    """Repack only the unsure documents, keeping device ownership. Return the common width,
    zero if every row stopped and no plan if any device would need more than its original rows."""
    plan, sizes = laid.plan, _halvings(laid)
    asked, owners = laid.batch["questions"], laid.batch["question_rows"]
    # A device's windows open at once: rows past them lay into more, which it does not hold.
    pack = dataclasses.replace(laid.pack, bins=sizes[0])
    moving: list[list[tuple[int, int]]] = [[] for _ in range(_devices(plan))]
    for place, held in enumerate(np.asarray(plan.host(sure))):
        window = laid.placed[place]
        unsure = np.unique(owners[window][asked[window] & ~held])
        moving[place // sizes[0]].extend((place, int(row)) for row in unsure)
    windows = []
    for own in moving:
        documents = [laid.documents[laid.windows[laid.placed[place]][1][row - 1]] for place, row in own]
        windows.append([_Moved(fields, tuple(own[index] for index in rows), read=True)
                        for fields, rows in (first_fit_windows(documents, pack) if own else ())])
    most = int(_agreed(plan, max(map(len, windows))))
    if most > sizes[0]:
        return None
    return windows, min(size for size in sizes if size >= most) if most else 0


def _agreed(plan: RowPlan, most: int) -> int | jax.Array:
    """The largest window count across the pool, or its shape while warming the pass."""
    if plan.processes == 1:
        return most
    return program(jnp.max)(plan.place(staged(np.full(plan.count, most, np.int32))))


def _filled(laid: PackedPass, windows: Sequence[Sequence[_Moved]], size: int) -> list[list[_Moved]]:
    """Each device's `windows` filled to `size` with its first again, whose answers none reads, or where it
    moves none with its first window of `laid`'s pass whole (`_whole`): no token leaves its device."""
    per = laid.plan.count // len(windows)
    filled = []
    for device, own in enumerate(windows):
        first = own[0]._replace(read=False) if own else _whole(laid, device * per)
        filled.append([*own, *[first] * (size - len(own))])
    return filled


def _whole(laid: PackedPass, place: int) -> _Moved:
    """The window at `place` of `laid`'s pass whole, as it was laid, its answers read by none."""
    fields, rows = laid.windows[laid.placed[place]]
    return _Moved(fields, tuple((place, row) for row in range(1, len(rows) + 1)), read=False)


def _relaid(laid: PackedPass, windows: Sequence[Sequence[_Moved]]
            ) -> tuple[DecisionInputs, jax.Array, jax.Array, RowPlan]:
    """Repack the unsure rows into their own device's windows. Keep a map from each new token
    to its source and from each original question to its new slot. Padding maps to -1."""
    plan, size = laid.plan, len(windows[0])
    per = plan.count // len(windows)
    flat = [window for own in windows for window in own]
    batch, inputs = laid.read([(window.fields, ()) for window in flat])
    (length,), (questions,) = laid.batch["segments"].shape[1:], laid.batch["question_rows"].shape[1:]
    source = np.full((len(flat), length), -1, np.int32)
    back = np.full((plan.count, questions), -1, np.int32)
    for index, window in enumerate(flat):
        device = index // size
        for row, (place, was) in enumerate(window.rows, start=1):
            held = laid.placed[place]
            tokens = np.flatnonzero(laid.batch["segments"][held] == was)
            source[index, batch["segments"][index] == row] = (place - device * per) * length + tokens
            if window.read:
                asked = np.flatnonzero(batch["question_rows"][index] == row)
                own = laid.batch["question_rows"][held] == was
                back[place, own] = (index - device * size) * questions + asked
    moved = RowPlan.over(plan.mesh, len(flat))
    return moved.place(staged(inputs)), moved.place(staged(source)), plan.place(staged(back)), moved


def staged(tree):
    """`tree`'s host arrays, or within a block compiling at once their shapes alone (`compiled_together`): a
    program lowers over shapes, no host array reaching a device (a compile-only node's) it need not."""
    if not compiling_together():
        return tree
    def shape(leaf):
        held = leaf if hasattr(leaf, "dtype") else np.asarray(leaf)
        return jax.ShapeDtypeStruct(held.shape, held.dtype)
    return jax.tree.map(shape, tree)


def _local(leaf: jax.Array, index: jax.Array, devices: int) -> jax.Array:
    """`leaf` `[D * n, S, ...]` at the places `index` `[D * m, T]` names among each of its `devices` D's own
    `[n * S]`, zero where -1: `[D * m, T, ...]`, each device's rows read from its own alone."""
    flat = leaf.reshape(devices, -1, *leaf.shape[2:])
    at = index.reshape(devices, -1)
    taken = jax.vmap(lambda own, places: own[jnp.maximum(places, 0)])(flat, at)
    held = (at >= 0).reshape(*at.shape, *(1,) * (taken.ndim - 2))
    taken = jnp.where(held, taken, jnp.zeros((), taken.dtype))
    return taken.reshape(*index.shape, *leaf.shape[2:])


def _moved(held: ScoringCarry, source: jax.Array, segments: jax.Array, *, devices: int,
           reads_offsets: bool) -> ScoringCarry:
    """A scoring walk `held` with each of its tokens moved to the place `source` names it at among its
    device's (`_relaid`, `_local`), in windows whose documents are `segments`."""
    take = functools.partial(_local, index=source, devices=devices)
    return _by_rows(held, take, jax.vmap(take), reads_offsets=reads_offsets, segments=segments)


def _returned(logits: jax.Array, gone: jax.Array, back: jax.Array, *, devices: int) -> jax.Array:
    """The pass's option logits, each question of a row that moved on answered at the last pass (`gone`, the
    moved pass's, at `back`, `_relaid`), every other where it stopped (`walked`)."""
    return jnp.where((back >= 0)[..., None], _local(gone, back, devices), logits)


def _unsure_first(logits: jax.Array, inputs: DecisionInputs, temperatures: jax.Array,
                  repeats: jax.Array | None, bound: jax.typing.ArrayLike, *, after: int, steps: int
                  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Find each question's stop decision. Order windows so those with any continuing row come
    first, then report their count and the one-based exit pass for every question."""
    from dew.decision.task import sure_rows

    rows = sure_rows(logits, inputs, temperatures, bound)
    rows = rows if repeats is None else rows | repeats[:, None]
    owned = inputs.question_segments[:, :, None] == inputs.segments[:, None, :]
    sure = jnp.all(~owned | rows[:, None, :], axis=-1)
    going = jnp.any(~rows & (inputs.segments > 0), axis=-1)
    return (sure, jnp.argsort(~going, stable=True).astype(jnp.int32), jnp.sum(going),
            jnp.where(sure, after, steps).astype(jnp.int32))


def _mapped(function, value):
    """`function` applied to every array of `value` but a scalar, or its shape where a block compiling at once
    states it (`compiled_together`)."""
    return jax.tree.map(lambda leaf: function(leaf) if isinstance(leaf, jax.Array | jax.ShapeDtypeStruct)
                        and leaf.shape else leaf, value)


def _by_rows(held: ScoringCarry, first, second, *, reads_offsets: bool, segments=None) -> ScoringCarry:
    """A scoring walk `held` (`walked`), `first` applied to every array whose rows lead it (its states and
    publications, the context's) and `second` to a residual-read loop's offsets, whose sub-blocks lead them
    (`looping.PassCarry`'s `bank` and `first`), and to a first pass's rows of what its later passes read
    (`PassPublished`), whose layers lead them, each key's document the one `segments` gives the token it
    moves to where its tokens move into new windows (`PassPublished.relaid`)."""
    loop = held.loop
    offsets = functools.partial(_mapped, second if reads_offsets else first)

    def stored(store):
        # Its rows' arrays along the walk's rows, their second axis; an array every row shares as it is.
        rows = loop.x.shape[0]
        return None if store is None else {
            name: value.relaid(second, rows, segments) if isinstance(value, PassPublished)
            else _mapped(first, value) for name, value in store.items()}
    walked = loop._replace(x=_mapped(first, loop.x), injected=_mapped(first, loop.injected),
                           store=stored(loop.store), left=stored(loop.left),
                           bank=offsets(loop.bank), first=offsets(loop.first))
    return held._replace(loop=walked, conditioning=_mapped(first, held.conditioning),
                         spanned=_mapped(first, held.spanned), fused=_mapped(first, held.fused))


def _taken(tree, order: jax.Array, *, count: int, reads_offsets: bool):
    """The windows first in `order`, `count` of them, of a scoring walk and its inputs `tree` (`_by_rows`)."""
    held, inputs = tree
    rows = order[:count]

    def take(leaf):
        return leaf[rows]
    taken = _by_rows(held, take, lambda leaf: leaf[:, rows], reads_offsets=reads_offsets)
    return taken, _mapped(take, inputs)


def _placing(sharding: jax.sharding.NamedSharding | None):
    """How a pass places a row-led array and a residual read's offsets (`_by_rows`):
    split by row over the mesh's request axes (`RowPlan.sharding`), a shape a block compiling at once states
    so typed, as it is, without a mesh."""
    if sharding is None:
        return (lambda leaf: leaf), (lambda leaf: leaf)
    after = prefix_whole(sharding, keep_memory=False)

    def placed(to):
        def put(leaf):
            if leaf.sharding == to:
                return leaf
            if isinstance(leaf, jax.ShapeDtypeStruct):
                updated = leaf.update(sharding=to)
                if (walk := _MEASURING.get()) is not None:
                    walk.placements.append((calls_staged(), leaf, updated))
                return updated
            return jax.device_put(leaf, to)

        return put
    return placed(sharding), placed(after)


def _merged(logits: jax.Array, gone: jax.Array, sure: jax.Array, order: jax.Array | None = None, *,
            count: int | None = None) -> jax.Array:
    """The pass's option logits, each unsure question of the windows that ran on (the first `count` of
    `order`, every window where None) answered at the last pass (`gone`, theirs in order), every other where
    it stopped (`walked`)."""
    rows = slice(None) if order is None else order[:count]
    stopped = logits[rows]
    return logits.at[rows].set(jnp.where(sure[rows][..., None], stopped, gone))
