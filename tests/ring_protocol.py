"""A model checker of the Mosaic GPU toolkit's synchronization (docs/design/kernel-templates.md, "The ring
protocol, model-checked"): a launch's kernel traced as the toolkit's own code builds it (`jax.make_jaxpr`, no
GPU), each warpgroup's program (each of its warps', where it runs warp roles: tcgen05's load and product
warps, `plgpu.warp_map`) interpreted concretely into its synchronization events, and every interleaving of
those programs explored under CUDA's mbarrier and asynchronous-copy semantics.

The events are the kernel's own equations: an `mbarrier` wait (`barrier_wait`, at its named phase, or
without one, Mosaic's tracked phase), an arrival (`barrier_arrive`, or a tcgen05 commit's,
`tcgen05_commit_arrive`, asynchronous, once the products its thread issued before it complete), a TMA
load (`copy_gmem_to_smem`: an arrival with its transaction at issue, its bytes landing later, out of order
with other copies), a TMA store (`copy_smem_to_gmem`, reading shared memory until a `wait_smem_to_gmem`
retires its group, which it or a `commit_group` commits), a generic proxy's fence (`commit_smem`), a
warpgroup product (`wgmma`, reading shared memory until `wgmma_wait` retires it) or a tcgen05 one
(`tcgen05_mma`, until its thread's next commit completes), a shared-memory read or write (`get`, `swap`),
and an inlined body's (`inline_mgpu`, lane-level code the jaxpr does not show) as its body's own fields
state them (`INLINED`: a gathered ring's barriers' arrivals, its parity waits, and each load warp's gathers
and the first's expecting arrival, its step's entries read where the step before filled them, and the next
step's filled: `fill`, an asynchronous write landing later, `fill_wait` its thread's wait for its fills,
cp.async's). Index arithmetic, loops and branches are evaluated concretely per
warpgroup and warp (`axis_index`), so each program is its own fixed sequence of events: no control flow
reads shared memory a peer writes.

The semantics assumed (PTX ISA, `mbarrier`, `cp.async.bulk`, `fence.proxy.async`):
- a barrier's phase completes once its arrivals (its `num_arrivals`) and its pending transactions are all in;
  a wait at phase `k` passes once the barrier's phase count's parity is not `k`'s (a phase of `k`'s parity
  completed), one without a phase at the parity its thread tracks, flipped as it passes;
- an arrival releases, a passing wait acquires: everything before the arrivals of a completed phase happens
  before everything after a wait that observes it; a TMA load's bytes are written after its issue and before
  the transaction completes;
- a TMA store reads its shared-memory source asynchronously until a `wait_smem_to_gmem` retires its group
  (the wait's count is the latest committed groups it leaves in flight, an empty one among them; a store no
  commit has closed it does not retire), and
  reads a generic write only after a `commit_smem` (`fence.proxy.async`) that follows it;
- a tcgen05 commit completes asynchronously (`tcgen05.commit`): once the products its thread issued before
  it complete, their operands' reads ending then, it arrives at its barrier, ordered to every thread, its
  own too, only through a wait that observes that arrival;
- the scheduler is weakly fair: a thread that can move eventually does. A state where none can and some
  program has not ended is a deadlock.

The properties checked in every reachable state of every interleaving, within the bounds a test gives:
- no deadlock, and at the end every barrier's phase whole (no arrival left in a phase that never completes),
  every completed phase observed by some thread that waits on the barrier, and by each that waits on it
  naming no phase (a producer's drain: no slot freed while a release is unseen); a thread naming each wait's
  phase may pass over phases its peers observe (ping-pong's consumers, each its own tiles' steps);
- each wait observes the completion it names, or, naming none, the one it is the thread's next wait for on
  that barrier: no barrier runs past the completion a thread's next wait on it awaits (a parity wait's
  aliasing),
  and no thread arrives twice in one phase of a barrier (an early arrival counted toward a phase it does not
  belong to), but a producer's copies of one step, each arriving at its load barrier with its bytes;
- with that, every execution synchronizes alike, so its happens-before order is one: every read of shared
  memory (a load's consumer's, a product's, a store's) happens after the write it reads has landed and
  before the next write to the location lands, and a store's source was fenced after its last generic
  write.

It checks bounded configurations: the claim is coverage of the bounds a test states, not a proof for every
configuration."""

import dataclasses
import itertools
from collections.abc import Callable, Iterator
from typing import Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.state import discharge, types as state_types
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend import core as jcore

from dew.nn import derivative_kinds
from dew.nn.kernels.templates import (
    across,
    after_walk,
    block_reads,
    gathered,
    inline_forms,
    mosaic,
    mosaic_sm80,
)
from dew.nn.programs import called

THREAD_AXIS = "wg"
"""The axis a launch's warpgroups are indexed along (`mosaic.kernel`'s `thread_name`)."""


@dataclasses.dataclass(frozen=True)
class Ref:
    """A shared-memory allocation of the kernel: a block of `slots` (its leading axis) or of barriers, each
    `num_arrivals` arrivals a phase, of `shape`; or a global operand, its `value` where the caller states it
    (`programs`' `known`), which its reads give."""

    name: str
    barrier: bool
    num_arrivals: int
    shape: tuple = ()
    value: np.ndarray | None = dataclasses.field(default=None, compare=False)
    layout: tuple = dataclasses.field(default=(), compare=False)
    """The transforms its allocation lays its memory out by (`run_scoped`'s `ref_transforms`: a tiling and a
    swizzle), where its scope states them: its ref is of its logical shape, its memref of the shape they make
    (`_physical`)."""


@dataclasses.dataclass(frozen=True)
class Event:
    """One synchronization event of a warpgroup's program: `kind`, the location it touches (a ref and its
    slot, and a part of the slot where it touches one: a gathered step's tile), and its argument (a wait's
    phase, a product's or a store's sources, a wait's pending count). A `load` arrives at its barrier
    expecting its own copy; an `expect` arrives once expecting `argument` copies, which `copy` events (a load
    that makes no arrival, its landing completing its bytes) issue, from any thread (a gathered ring's step
    spread over the load warps, `gathered.Gathers`)."""

    kind: str
    at: tuple = ()
    argument: object = None
    covers: "tuple | frozenset[tuple] | None" = dataclasses.field(default=None, compare=False)
    """The memory a copy writes or a read reads exactly (`_extent`), where `at`, the location its aliasing is
    read by, states more (`_located` widens a slot's partial slice to the slot): a copy stating none covers
    nothing (`cp_async_violations`); None where `at` is exact."""


class _Interpreter:
    """A warpgroup's program: the kernel's body evaluated with its index (`thread`), each equation of the
    toolkit's synchronization an `Event` (`events`), every other evaluated concretely (`bind`) or, a value no
    synchronization reads (a tile's data), left unevaluated; where it runs warp roles, each warp's events a
    program of its own (`warps`), its warp's index along the warps' axis (`warp`); the arrivals a phase
    each barrier its inlined bodies initialize takes (`initialized`, by name); and each load warp's logical
    step over a gathered ring's entries (`entry_steps`, by the entries' ref and the warp: its awaits so far,
    `_started`), which tags its fills and reads."""

    def __init__(self, thread: int, rare: bool = False, moves: Callable[[int, int], bool] | None = None):
        self.thread, self.events, self.refs, self.allocated, self.rare = thread, [], 0, [], rare
        self.warp, self.warps, self.initialized, self.entry_steps = None, [], {}, {}
        self.moves, self.decided = moves, 0

    def programs(self) -> list[list[Event]]:
        """The warpgroup's program, or its warps' each, where it runs warp roles: those alone, a warpgroup's
        events beside its warps' being no one thread's order."""
        if not self.warps:
            return [self.events]
        if self.events:
            raise ValueError(f"warpgroup {self.thread} has events beside its warps' ({self.events[:3]}...)")
        return self.warps

    def run(self, jaxpr: jcore.Jaxpr, consts, args) -> list:
        env: dict = dict(zip((*jaxpr.constvars, *jaxpr.invars), (*consts, *args), strict=True))

        def read(atom):
            return atom.val if isinstance(atom, jcore.Literal) else env.get(atom)

        for equation in jaxpr.eqns:
            outs = self.equation(equation, [read(atom) for atom in equation.invars])
            env.update(zip(equation.outvars, outs, strict=True))
        return [read(atom) for atom in jaxpr.outvars]

    def equation(self, equation, values) -> list:
        name, params = equation.primitive.name, equation.params
        if name == "axis_index":
            # A grid, thread or warp axis's index.
            axis = params["axis_name"]
            if self.warp is not None and axis is self.warp[0]:
                return [np.int32(self.warp[1])]
            return [np.int32(self.thread if axis == THREAD_AXIS else 0)]
        if name == "layout_cast":
            # A register layout's statement (`plgpu.layout_cast`), its value its operand's.
            return [values[0]]
        stepwise = name == "marked_call" and isinstance(params["kind"], after_walk.Stepwise)
        if stepwise and self.moves is not None:
            # A role's own decision at a step (`after_walk.Stepwise`): `moves`'s for this warpgroup at its
            # count of them so far.
            self.decided += 1
            return [np.bool_(self.moves(self.thread, self.decided - 1))]
        if name == "marked_call" and isinstance(params["kind"], derivative_kinds.Rare):
            # A rare span's verdict (a decided walk's, `derivative_kinds.Rare`): the run's own (`programs`'
            # `rare`), each program's alike.
            return [np.bool_(self.rare)]
        if name == "mpmd_map":
            return self.warped(equation, values)
        if name == "inline_mgpu":
            return self.inlined(equation, values)
        # A call's program, read where every reader reads it (`dew.nn.programs.called`).
        inner = called(equation)
        if inner is not None:
            closed = inner if isinstance(inner, jcore.ClosedJaxpr) else jcore.ClosedJaxpr(inner, ())
            return self.run(closed.jaxpr, closed.consts, values)
        if name == "cond":
            branch = params["branches"][int(_governing(values[0], "a branch's index"))]
            return self.run(branch.jaxpr, branch.consts, values[1:])
        if name == "while":
            return self.loop(params, values)
        if name == "scan":
            return self.scanned(params, values)
        if name == "run_scoped":
            return self.scoped(params, values)
        if name in SYNC:
            return SYNC[name](self, equation, values)
        if any(value is None or isinstance(value, Ref) for value in values) or not equation.outvars:
            # A value no synchronization reads (a tile's data, a register budget), left unevaluated.
            return [None] * len(equation.outvars)
        found = equation.primitive.bind(*values, **params)
        return list(found) if equation.primitive.multiple_results else [np.asarray(found)]

    def loop(self, params, values) -> list:
        cond_consts = values[:params["cond_nconsts"]]
        body_consts = values[params["cond_nconsts"]:params["cond_nconsts"] + params["body_nconsts"]]
        carry = values[params["cond_nconsts"] + params["body_nconsts"]:]
        cond, body = params["cond_jaxpr"], params["body_jaxpr"]
        def going(carry) -> bool:
            [more] = self.run(cond.jaxpr, cond.consts, [*cond_consts, *carry])
            return bool(_governing(more, "a loop's trips"))

        while going(carry):
            carry = self.run(body.jaxpr, body.consts, [*body_consts, *carry])
        return carry

    def scanned(self, params, values) -> list:
        # The scan's operands in its three groups (`ft_in`: consts, carry, stacked), each group's count its
        # leaves'.
        consts, carry, stacked = map(list, params["ft_in"].update(values).unpack())
        num_carry = len(carry)
        body = params["jaxpr"]
        for index in range(params["length"]):
            sliced = [None if value is None else value[index] for value in stacked]
            carry = self.run(body.jaxpr, body.consts, [*consts, *carry, *sliced])[:num_carry]
        return [*carry, *([None] * (len(body.out_avals) - num_carry))]

    def warped(self, equation, values) -> list:
        """A warpgroup's warps each running its role (`plgpu.warp_map`'s `mpmd_map`: tcgen05's load and
        product warps): each warp's body interpreted with its index, its events a program of its own."""
        (mesh,), (inner,) = equation.params["meshes"], equation.params["jaxprs"]
        ((axis, count),) = mesh.shape.items()
        closed = inner if isinstance(inner, jcore.ClosedJaxpr) else jcore.ClosedJaxpr(inner, ())
        held = self.events
        for warp in range(count):
            self.events, self.warp = [], (axis, warp)
            self.run(closed.jaxpr, closed.consts, values)
            self.warps.append(self.events)
        self.events, self.warp = held, None
        return [None] * len(equation.outvars)

    def inlined(self, equation, values) -> list:
        """An inlined body (`plgpu.inline_mgpu`), whose lane-level code the jaxpr does not show: its events as
        its body's own fields state them (`INLINED`, by the body's type), at its operands' locations; refused
        for a body of a type there is none for, whose waits or arrivals the checker would not see."""
        params = equation.params
        body = params["mgpu_fn"]
        if isinstance(body, block_reads.BlockRead):
            # A grid axis's index read afresh where it is used (`block_reads.fresh_index`): `axis_index`'s.
            return [np.int32(0)]
        read = INLINED.get(type(body))
        if read is None:
            raise ValueError(f"an inlined body the checker reads no events of ({body!r}): state them, or "
                             "that it has none, in `INLINED`")
        count = params["pytree_args"].num_leaves
        transforms = jax.tree.unflatten(params["pytree_ref_transforms"], values[count:])
        located = [_located(value, transform) if isinstance(value, Ref) else value
                   for value, transform in zip(values[:count], transforms, strict=True)]

        def extent_of(index: int) -> "tuple | frozenset[tuple] | None":
            # The memory ref operand `index`'s view takes exactly (a body writing through it writes no more).
            return _extent(values[index], transforms[index])

        # Each operand's abstract value (a ref's shape and dtype as the body takes it: its memref's, laid out
        # as its allocation states, `_physical`), where it is, and the exact extent of the one a reader asks
        # for.
        avals = [_physical(variable.aval, value)
                 for variable, value in zip(equation.invars[:count], values[:count], strict=True)]
        read(self, body, avals, located, extent_of)
        return [None] * len(equation.outvars)

    def scoped(self, params, values) -> list:
        # Its body's leading inputs its operands (`pallas.run_scoped`), the rest the refs it allocates.
        jaxpr = params["jaxpr"]
        allocated = []
        for var, layout in zip(jaxpr.invars[len(values):], params["ref_transforms"], strict=True):
            inner = var.aval.inner_aval
            self.refs += 1
            # A `RefUnion`'s are each member's, a tuple a member (`RefUnion.get_ref_transforms`), which its
            # members' views select by their aliasing transform: its own memory is laid out by none, and
            # holds no value of its own (JAX 0.12.2.post17's union, no dtype or shape) and no barrier.
            union = any(isinstance(each, tuple) for each in layout)
            barrier = not union and hasattr(inner.dtype, "num_arrivals")
            allocated.append(Ref(f"{'barrier' if barrier else 'smem'}{self.refs}", barrier=barrier,
                                 num_arrivals=inner.dtype.num_arrivals if barrier else 0,
                                 shape=() if union else tuple(inner.shape),
                                 layout=() if union else tuple(layout)))
        self.allocated += allocated
        before = len(self.events)
        found = self.run(jaxpr, [], [*values, *allocated])
        if any(event.kind.startswith("cp_") for event in self.events[before:]):
            # A scope its cp.async copies wrote into ends: its allocations' memory no longer its own.
            self.emit("cp_scope_end", (), frozenset(ref.name for ref in allocated))
        return found

    def emit(self, kind: str, at: tuple = (), argument=None, covers=None) -> list:
        self.events.append(Event(kind, at, argument, covers))
        return []


def _physical(aval, value):
    """An inlined body's operand `aval` as its memref is (`plgpu.inline_mgpu`'s lowering,
    `_handle_transforms`): a ref its scope lays out (`Ref.layout`: a tiling's tiles and a swizzle) of the
    shape that layout makes, its other operands as the jaxpr states them."""
    if isinstance(value, Ref) and value.layout:
        return state_types.transform_type(value.layout, aval)
    return aval


def _slot(ref, treedef, leaves) -> "tuple | frozenset[tuple]":
    """A transformed ref's location (`_located`), its transforms flattened (`treedef`, `leaves`)."""
    if ref is None:
        return ()
    if treedef is None or (not treedef.num_leaves and not leaves):
        return (ref.name, None)
    return _located(ref, jax.tree_util.tree_unflatten(treedef, list(leaves)))


def _slot_extent(ref, treedef, leaves) -> "tuple | frozenset[tuple] | None":
    """A transformed ref's exact extent (`_extent`), its transforms flattened (`treedef`, `leaves`)."""
    if ref is None:
        return None
    if treedef is None or (not treedef.num_leaves and not leaves):
        return (ref.name,)
    return _extent(ref, jax.tree_util.tree_unflatten(treedef, list(leaves)))


def _extent(ref, transforms) -> "tuple | frozenset[tuple] | None":
    """The memory an access through `transforms` touches exactly, where one such tuple states it: the ref,
    each leading index that is one value, then at most one contiguous range of the next axis,
    `(start, stop)`, the axes past it whole (a slot's first rows); nothing where it selects none. Each
    indexer's indices are its view's, composed onto the ref's axes (a view of a slot's first rows, then
    its third row: the slot's row 2). None where none states it: a gather, a strided or open slice, an
    index past an axis that moved, or the composed axes no such prefix (an index past a range or past an
    axis whole); the alias location (`_located`), which widens a partial slice to its prefix, states more."""
    transforms = list(transforms or ())
    if any(_selects_none(transform) for transform in transforms):
        return frozenset()
    if any(_gathering(transform) for transform in transforms):
        return None
    taken: dict[int, int | tuple[int, int]] = {}  # each indexed axis of the ref: one entry, or a range
    view: list[int] | None = None  # the ref's axes the view's are, in order
    rank, moved = 0, False
    for transform in transforms:
        indices = getattr(transform, "indices", None)
        if indices is None:
            moved = moved or _moves_axes(transform)
            continue
        shape = getattr(transform, "shape", None)
        if shape is None:
            return None
        if view is None:
            rank, view = len(shape), list(range(len(shape)))
        if all(hasattr(index, "start") and index.start is not None and getattr(index, "stride", 1) == 1
               and int(np.asarray(index.start)) == 0 and index.size == extent
               for index, extent in zip(indices, shape, strict=True)):
            # The view taken whole, whatever its rank (a reshaped view read whole): no index of the ref's.
            continue
        if len(indices) != len(view):
            # Indices of another rank than the view's (a transform between reshaped it): unmapped.
            return None
        kept = []
        for axis, index, extent in zip(view, indices, shape, strict=True):
            sliced = hasattr(index, "start")
            if index is None or (sliced and (index.start is None or getattr(index, "stride", 1) != 1)):
                return None
            start = int(np.asarray(index.start if sliced else index))
            if sliced and start == 0 and index.size == extent:
                kept.append(axis)
                continue
            if moved:
                return None
            offset = taken[axis][0] if isinstance(taken.get(axis), tuple) else 0
            if sliced:
                taken[axis] = (offset + start, offset + start + index.size)
                kept.append(axis)
            else:
                taken[axis] = offset + start
        view = kept
    found: list = []
    for axis in range(rank):
        if axis not in taken:
            break
        found.append(taken[axis])
        if isinstance(taken[axis], tuple):
            break
    # An axis indexed past the prefix (past a range, or past one whole): no such tuple states it.
    return None if len(taken) > len(found) else (ref.name, *found)


def _located(ref, transforms) -> "tuple | frozenset[tuple]":
    """A ref's location through `transforms`: the ref and each leading index that is one value, in order (a
    ring's slot; a consumer's staging buffer and its chunk's buffer within it, `stores.staged_chunks`; a
    one-entry slice of an axis, which keeps it, last: a gathered ring's slot mbarrier, `gathered.Ring`), else
    the ref whole. Two locations share memory where one's indices are a prefix of the other's (`_overlaps`):
    a consumer's two chunk buffers, keyed by its own index alone, read as one buffer, so its double-buffered
    stores raced (base review f86cb5b03's witness at 128 x 256). Through a gather (an indexer's array of
    indices), the blocks of the ref it reaches (`_reached`)."""
    transforms = list(transforms or ())
    if any(_selects_none(transform) for transform in transforms):
        return frozenset()
    if any(_gathering(transform) for transform in transforms):
        return _reached(ref, transforms)
    found = []

    def whole(index, extent) -> bool:
        return (hasattr(index, "start") and index.start is not None and int(np.asarray(index.start)) == 0
                and index.size == extent)

    for transform in transforms:
        if getattr(transform, "indices", None) is None:
            # A transform that moves axes (a transpose, a reshape): later indices are not the base's
            # coordinates, so the location stops at the prefix known (base review 2e4651b2e F3). A tiling's,
            # a swizzle's or a bitcast's changes the trailing axes alone, the leading ones indexed as before.
            if _moves_axes(transform):
                return (ref.name, *found) if found else (ref.name, None)
            continue
        indices, shape = transform.indices, getattr(transform, "shape", None)
        for axis, index in enumerate(indices):
            if index is None:
                return (ref.name, *found) if found else (ref.name, None)
            if not hasattr(index, "start"):
                found.append(int(np.asarray(index)))
                continue
            # A slice: the axes from it on whole, the next transform indexes them; else its one entry, if it
            # takes one, the location's last.
            if shape is not None and all(whole(rest, shape[at])
                                         for at, rest in enumerate(indices) if at >= axis):
                break
            if index.size == 1 and index.start is not None:
                found.append(int(np.asarray(index.start)))
            return (ref.name, *found) if found else (ref.name, None)
    return (ref.name, *found) if found else (ref.name, None)


def _selects_none(transform) -> bool:
    """Whether `transform` is an indexer of a static zero extent, a slice of no entry or a gather of no index:
    an access through it touches nothing, whatever its other indices are (the base review of 369d0ad7b,
    F2: `ref.at[[0, 1]].at[row, :0]`, at a row the checker does not evaluate, read the ref whole)."""
    indices = getattr(transform, "indices", None)
    if indices is None:
        return False
    return (any(hasattr(index, "start") and isinstance(index.size, int) and index.size == 0
                for index in indices)
            or any(isinstance(extent, int) and extent == 0 for extent in transform.int_indexer_shape))


def _gathering(transform) -> bool:
    """Whether `transform` is an indexer gathering along some axis (an array of indices, not one value)."""
    return any(index is not None and not hasattr(index, "start") and np.ndim(index) > 0
               for index in getattr(transform, "indices", None) or ())


def _moves_axes(transform) -> bool:
    """Whether a transform other than an indexer moves the axes its ref's later indices name (a transpose,
    a reshape), where a tiling's, a swizzle's or a bitcast's changes the trailing axes alone."""
    return hasattr(transform, "permutation") or "reshape" in type(transform).__name__.lower()


def _reached(ref, transforms: list) -> "tuple | frozenset[tuple]":
    """A gather's location (`_located`): the ref's elements its indexers reach, each indexer's indices
    applied as NumPy indexes an array (JAX's `NDIndexer` lays a gather's axes out as NumPy's advanced
    indexing does) to the places of the shape the first reads, so every view axis composes into the ref's
    coordinates (`ref.at[[[0, 1], [2, 3]]].at[1, 0]`, a `(4,)` ref's element 2), as the blocks of them it
    reaches whole (`_blocks`): one block's location, a set of several's, and an empty selection's no block,
    which touches nothing (row 8978 and the base reviews of 2e043406d, 71686face, 8c1c9efca, 31b5fe85b,
    8a5405c55 and 839bb19de: a gather crashed, lost an alias, located a cell at its row, flattened a
    rank-two gather, raised on an empty one or on a pick the checker does not evaluate, or read an empty one
    whole). A transform moving axes, or an indexer of an index or a slice's start the checker does not
    evaluate (None to it; of 369d0ad7b, F1: `ref.at[[0, 1]].at[pl.ds(row, 1), 0]` raised), leaves the
    elements reached before it, every one it could reach among them: the ref whole before the first
    indexer."""
    places, shape = None, None
    for transform in transforms:
        indices = getattr(transform, "indices", None)
        if indices is None and places is None and not _moves_axes(transform):
            continue
        if indices is None or any(index is None or (hasattr(index, "start") and index.start is None)
                                  for index in indices):
            if places is None:
                return (ref.name, None)
            break
        if places is None:
            shape = tuple(transform.shape)
            places = np.arange(int(np.prod(shape))).reshape(shape)
        places = places[tuple(_numpy_index(index) for index in indices)]
    reached = np.zeros(shape, bool)
    reached.reshape(-1)[np.asarray(places).reshape(-1)] = True
    blocks = [(ref.name, *block) if block else (ref.name, None) for block in _blocks(reached, ())]
    return blocks[0] if len(blocks) == 1 else frozenset(blocks)


def _numpy_index(index):
    """An `NDIndexer`'s index as NumPy indexes by it: a `Slice`'s start, size and stride as a slice, a value
    as an integer, an array of indices as itself."""
    if hasattr(index, "start"):
        start, stride = int(np.asarray(index.start)), int(getattr(index, "stride", 1))
        return slice(start, start + index.size * stride, stride)
    return int(np.asarray(index)) if np.ndim(index) == 0 else np.asarray(index)


def _blocks(reached: np.ndarray, prefix: tuple) -> Iterator[tuple]:
    """The leading coordinates of each largest block of the elements `reached` marks (an array of the ref's
    shape below `prefix`): a block reached whole is one, else its entries' blocks along its leading axis; a
    block of no elements none."""
    if reached.size and reached.all():
        yield prefix
    elif reached.any():
        for entry, below in enumerate(reached):
            yield from _blocks(below, (*prefix, entry))


def _governing(value, what: str):
    """`value`, which governs which events a program has (`what`: a branch's index, a loop's trips, a wait's
    parity, a predicate), refused where the checker leaves it unevaluated (a table's entry in global memory):
    explored at a guess, the program would miss or invent events (row 3588)."""
    if value is None or isinstance(value, Ref):
        raise ValueError(f"{what} reads a value the checker does not evaluate (global memory, a tile's data)")
    return value


def _wait(self: _Interpreter, equation, values) -> list:
    tree = equation.params["transforms_treedef"]
    count = tree.num_leaves
    at = _slot(values[0], tree, values[1:1 + count])
    phase = (int(np.asarray(_governing(values[1 + count], "a wait's phase")))
             if equation.params.get("has_phase") else None)
    return self.emit("wait", at, phase)


def _arrival(tree_name: str, kind: str = "arrive") -> Callable:
    """An arrival at its barrier's slot, an event of `kind`, its transforms' tree the equation's `tree_name`:
    a `barrier_arrive`, or a tcgen05 commit's (`committed`: `tcgen05_commit_arrive`, asynchronous)."""
    def arrive(self: _Interpreter, equation, values) -> list:
        tree = equation.params[tree_name]
        count = tree.num_leaves
        if equation.params.get("has_user_predicate") and not bool(
                np.asarray(_governing(values[1 + count], "an arrival's predicate"))):
            return []
        return self.emit(kind, _slot(values[0], tree, values[1:1 + count]))

    return arrive


def _load(self: _Interpreter, equation, values) -> list:
    params = equation.params
    trees = [params["src_transforms_treedef"], params["dst_transforms_treedef"],
             params["barrier_transforms_treedef"] if params.get("has_barrier") else None]
    counts = [tree.num_leaves if tree is not None else 0 for tree in trees]
    refs = values[:3] if params.get("has_barrier") else (*values[:2], None)
    leaves = values[len([ref for ref in refs if ref is not None]):]
    split = np.cumsum([0, *counts])
    if params.get("has_user_predicate") and not bool(np.asarray(_governing(leaves[split[-1]],
                                                                          "a load's predicate"))):
        return []
    destination = _slot(refs[1], trees[1], leaves[split[1]:split[2]])
    if refs[2] is None:
        # A pre-Hopper load's cp.async copy, committed as a group of its own (`LaunchContext.async_copy`),
        # writing its extent alone (none stated, nothing).
        written = _slot_extent(refs[1], trees[1], leaves[split[1]:split[2]])
        self.emit("cp_copy", destination, covers=frozenset() if written is None else written)
        return self.emit("cp_commit")
    barrier = _slot(refs[2], trees[2], leaves[split[2]:split[3]])
    return self.emit("load", destination, barrier)


def _store(self: _Interpreter, equation, values) -> list:
    """A TMA store, its argument whether it commits its thread's open store group (`commit_group`: a group of
    it and every store before it no commit closed)."""
    params = equation.params
    tree = params["src_transforms_treedef"]
    count = tree.num_leaves
    return self.emit("store", _slot(values[0], tree, values[2:2 + count]), bool(params["commit_group"]))


def _store_group(self: _Interpreter, equation, values) -> list:
    """A commit of the thread's open store group (`commit_smem_to_gmem_group`): a group, empty where no store
    is open, which a wait's count counts as any other."""
    return self.emit("store_group")


def _store_wait(self: _Interpreter, equation, values) -> list:
    return self.emit("store_wait", (), equation.params["n"])


def _commit(self: _Interpreter, equation, values) -> list:
    return self.emit("commit")


def _cp_wait(self: _Interpreter, equation, values) -> list:
    """A wait for the thread's cp.async groups (`wait_gmem_to_smem`), its argument the latest committed
    groups it leaves in flight."""
    return self.emit("cp_wait", (), equation.params["n"])


def _access(kind: str, indexed: int) -> Callable:
    """A ref's access, an event of `kind` at the slot its indexers name, the equation's values from `indexed`
    on: a get's after its ref, a swap's after its ref and the value it writes."""
    def access(self: _Interpreter, equation, values) -> list:
        ref = values[0]
        if isinstance(ref, Ref):
            tree = equation.params.get("tree")
            if tree is None:
                tree = equation.params["transforms_treedef"]
            at = _slot(ref, tree, values[indexed:])
            # An empty gather touches nothing: no access. A read states what it reads exactly.
            if at != frozenset():
                self.emit(kind, at, covers=_slot_extent(ref, tree, values[indexed:]))
            if kind == "read" and ref.value is not None:
                # A known operand's read, through its transforms as JAX's state discharge reads one.
                transforms = jax.tree_util.tree_unflatten(tree, values[indexed:])
                return [np.asarray(discharge.transform_array(jnp.asarray(ref.value), transforms))]
        return [None] * len(equation.outvars)
    return access


def _product(self: _Interpreter, equation, values) -> list:
    sources = tuple((ref.name, None) for ref in values if isinstance(ref, Ref))
    self.emit("product", (), sources)
    return [None] * len(equation.outvars)


def _product_wait(self: _Interpreter, equation, values) -> list:
    return self.emit("product_wait", (), equation.params["n"])


def _operand_slots(params, lhs, rhs, leaves, *, extents: bool = False) -> tuple:
    """A product's shared-memory operands, each at its slot (`_slot`, its transforms' leaves of `leaves`,
    the accumulator's, then `lhs`'s and `rhs`'s, `*_transforms_tree`), an operand in registers none; where
    `extents`, each as `(slot, extent)`, the extent it reads exactly (`_slot_extent`: a consumer's rows)."""
    trees = [params[name] for name in ("acc_transforms_tree", "a_transforms_tree", "b_transforms_tree")]
    split = np.cumsum([0, *(tree.num_leaves if tree is not None else 0 for tree in trees)])
    read = [(ref, tree, leaves[split[index]:split[index + 1]])
            for index, (ref, tree) in enumerate(zip((lhs, rhs), trees[1:], strict=True), start=1)
            if isinstance(ref, Ref)]
    if extents:
        return tuple((_slot(*each), _slot_extent(*each)) for each in read)
    return tuple(_slot(*each) for each in read)


def _wgmma_product(self: _Interpreter, equation, values) -> list:
    """A warpgroup MMA into its accumulator's ref (`wgmma_ref`, the toolkit's every Hopper product): its
    shared-memory operands, each at its slot, read asynchronously until a `wgmma_wait` retires its group
    (`product_wait`). Read as `wgmma` alone, the walks' products were no events at all: no slot of theirs
    was checked against the loads that refill it (row 8680's bounded walk showed none)."""
    acc, lhs, rhs = values[:3]
    del acc
    read = _operand_slots(equation.params, lhs, rhs, values[3:], extents=True)
    # Each operand's exact extent beside its slot (`_meets`): two consumers' rows of one slot apart.
    return self.emit("product", (), tuple(slot for slot, _ in read), covers=tuple(read))


def _tcgen05_product(self: _Interpreter, equation, values) -> list:
    """A tcgen05 product (`tcgen05_mma`): its operands, each at its slot, read asynchronously until the
    completion of a commit of its thread after it (a `committed` event); its accumulator written in tensor
    memory on that completion. A tensor-memory left operand (`WEIGHTS` over `LOGITS` or `QUERY`) is read as
    filled, its latest overlapping writer before it not a product. Refused where it arrives at a barrier of
    its own once it completes (`arrive`), an asynchronous arrival the checker does not order."""
    params = equation.params
    if params["arrive"]:
        raise ValueError("a tcgen05 product arriving at a barrier as it completes: the checker orders no "
                         "asynchronous arrival")
    acc, lhs, rhs, _ = values[:4]
    leaves = values[4 + 2 * int(params["scaled"]) + int(params["sparse"]):]
    acc_tree = params["acc_transforms_tree"]
    acc_count = acc_tree.num_leaves if acc_tree is not None else 0
    destination = _slot(acc, acc_tree, leaves[:acc_count]) if isinstance(acc, Ref) else ()
    slots = _operand_slots(params, lhs, rhs, leaves)
    if isinstance(lhs, Ref) and equation.invars[1].aval.memory_space == plgpu.TMEM:
        # Its left operand in tensor memory, its thread's or another's stores' (`_tmem_store`): a read of
        # what a store or copy must have written last, landed before it (no store's, or overwritten since by
        # an MMA through an aliased view, a read of nothing).
        self.emit("read", slots[0], "tmem_filled")
    return self.emit("product", destination, slots)


_tcgen05_commit = _arrival("barrier_transforms_tree", "committed")
"""A tcgen05 commit (`tcgen05_commit_arrive`): asynchronous, completing once every product its thread issued
before it completes, their reads ending then, and arriving at its barrier then: ordered to a thread, its own
too, only through a wait that observes that arrival."""


TMEM_COPIED = "tmem_copied"
"""A write's mark where a tensor-memory copy (`async_copy_smem_to_tmem`) made it: the tensor core's own write,
which no generic proxy's fence orders (`_Order.moved`'s fence check reads generic writes alone)."""


def _tmem_copy(self: _Interpreter, equation, values) -> list:
    """`async_copy_smem_to_tmem`: reads its SMEM source asynchronously (retired by `tcgen05_commit_arrive`)
    and writes its TMEM destination (ordered before any following `tcgen05_mma` on the issuing warp)."""
    params = equation.params
    smem_ref, tmem_ref = values[0], values[1]
    smem_tree, tmem_tree = params["smem_tree"], params["tmem_tree"]
    smem_count = smem_tree.num_leaves
    leaves = values[2:]
    if isinstance(tmem_ref, Ref):
        self.emit("write", _slot(tmem_ref, tmem_tree, leaves[smem_count:smem_count + tmem_tree.num_leaves]),
                  TMEM_COPIED)
    if isinstance(smem_ref, Ref):
        self.emit("product", (), (_slot(smem_ref, smem_tree, leaves[:smem_count]),))
    return []


def _tmem_store(self: _Interpreter, equation, values) -> list:
    """`async_store_tmem`: registers written into tensor memory at its slot, visible to the tensor core's
    products once its thread's next `commit_tmem` follows (`_tmem_commit`), where the write lands: a turn's
    weights over their logits (`placed.Tcgen05Placed`), published by a commit and then an arrival
    (`Tcgen05Issuer.published`)."""
    ref = values[0]
    if isinstance(ref, Ref):
        self.emit("tmem_store", _slot(ref, equation.params["tree"], values[2:]))
    return []


def _tmem_load(self: _Interpreter, equation, values) -> list:
    """`async_load_tmem`: tensor memory read into registers asynchronously at its slot until its thread's
    next `wait_load_tmem` retires it (`_tmem_load_wait`)."""
    ref = values[0]
    if isinstance(ref, Ref):
        self.emit("tmem_load", _slot(ref, equation.params["tree"], values[1:]))
    return [None] * len(equation.outvars)


def _tmem_load_wait(self: _Interpreter, equation, values) -> list:
    """`wait_load_tmem`: retires every pending `async_load_tmem` read of its thread (`_tmem_load`)."""
    del equation, values
    return self.emit("tmem_load_wait")


def _tmem_commit(self: _Interpreter, equation, values) -> list:
    """`commit_tmem`: its thread's tensor-memory stores before it landed (`_tmem_store`)."""
    del equation, values
    return self.emit("tmem_commit")


SYNC: dict[str, Callable] = {
    "barrier_wait": _wait, "barrier_arrive": _arrival("transforms_treedef"),
    "tcgen05_mma": _tcgen05_product, "tcgen05_commit_arrive": _tcgen05_commit,
    "async_copy_smem_to_tmem": _tmem_copy, "async_store_tmem": _tmem_store, "async_load": _tmem_load,
    "wait_load_tmem": _tmem_load_wait, "commit_tmem": _tmem_commit, "copy_gmem_to_smem": _load,
    "copy_smem_to_gmem": _store, "commit_group": _store_group, "wait_smem_to_gmem": _store_wait,
    "commit_smem": _commit, "wait_gmem_to_smem": _cp_wait,
    "get": _access("read", 1), "load": _access("read", 1), "swap": _access("write", 2),
    "store": _access("write", 2),
    "wgmma": _product, "wgmma_ref": _wgmma_product, "wgmma_wait": _product_wait,
}
"""Each primitive of the toolkit's synchronization and shared memory, as an `Event`."""


def _initialized(self: _Interpreter, body: gathered.Initialized, values, located, extent_of) -> None:
    del extent_of
    (barriers,) = located
    self.initialized[barriers[0]] = body.arrivals


def _waited(self: _Interpreter, body: gathered.Waited, values, located, extent_of) -> None:
    del extent_of
    barrier, rotation = located
    self.emit("wait", barrier, int(np.asarray(_governing(rotation, "a wait's phase"))))


def _gathers(self: _Interpreter, body: gathered.Gathers, values, located, extent_of) -> None:
    """A load warp's gathers of a step (`gathered.Gathers`): the first warp's arrival expecting every tile's
    copy, and a copy of each tile the warp issues into its part of the slot, each completing its bytes at
    the slot's barrier; read a step ahead (`body.ahead`), its tiles' entries read where its lowered loads
    read them (`_lowered_reads`), once its drain has awaited its fills (`_drain`); the next step's fill is
    the load's next body (`_filled`).
    The warp's lanes are its one program: the body's warp syncs, which make a lane's fill seen by the
    others, are its own statement, not an event."""
    del extent_of
    _, _, slot, barrier, _, *ahead = located
    # The slot's tiles: its leading axis as its allocation stages it (`swizzling.swizzle_transforms`'
    # `TILE_ROWS`-row tiles), the memref's the body reads.
    tiles = values[2].shape[1]
    if body.expects:
        self.emit("expect", barrier, tiles)
    if body.ahead:
        entries, parity = ahead
        parity = int(np.asarray(_governing(parity, "an entry's parity")))
        warp = body.share[0]
        # Its reads of its step's entries at the parities its loads take (`_lowered_reads`), each needing
        # that step's fill there: no such fill ordered before it is a read of nothing or of another step's
        # (`"filled"`, the step `_started` counted).
        step = self.entry_steps[(entries[0], warp)] - 1
        reads = list(dict.fromkeys(_lowered_reads(body, values, parity)))
        _entry_events(self, reads, entries[0], warp, step)
    for tile in body.tiles(tiles):
        self.emit("copy", (*slot, tile), barrier)


def _lowered(body, avals, scalars: dict[int, int]) -> list[tuple[str, int | None]]:
    """The entries' events of an inlined body as its lowered ops state them, in their order (`_walked`). The
    body is lowered as `plgpu.inline_mgpu` lowers it, its memory operands as memrefs of their shapes (the
    first in shared memory), its scalar operands (`scalars`, by position) as constants; a branch on a known
    value is walked down its taken region (a tile's first step's own fill: `gathered.Started`). A kernel
    change that drops, adds or moves a copy, a commit or a wait, or changes a wait's count, is what the
    checker reads (row 8657: its fields stated by hand passed a body without its wait)."""
    def lowered(memories, constants):
        operands = iter(memories)
        body(None, *(_Splat(constants[at]) if at in scalars else next(operands) for at in range(len(avals))))

    return _lowering([aval for at, aval in enumerate(avals) if at not in scalars], scalars, lowered)


def _lowered_reads(body: gathered.Gathers, avals, parity: int) -> list[tuple[str, int | None]]:
    """A load warp's reads of its step's entries (where it reads them ahead: `gathered.Held.entry`) as the
    production body's lowered loads state them (`gathered.Gathers.__call__`, lowered whole over its operands'
    memrefs, `parity` the step's operand): each a `"read"` of the parity its address takes (`_walked`; base
    review 0991196fb F2: the read was stated from the operand; head review of 0099a4701 F2: read from a Held
    the checker built, a body handing on another parity passed). Its TMA copies, which `_gathers` counts from
    the body's tiles, are issued nowhere."""
    source, rows, slot, barrier, _, entries, _ = avals
    # One stage's slot and barrier, as a kernel hands the body its ring's step: the walk's avals hold every
    # stage's (`_gathers`' `(slot, stage)`).
    slot = jax.core.ShapedArray(slot.shape[1:], slot.dtype)
    barrier = jax.core.ShapedArray((1,), barrier.dtype)

    # The production body, its every tile's TMA gather issued nowhere (`gathered.Gathers._gathered`): what it
    # reads of its entries and how it hands its operands on are its own.
    unissued = type("Reading", (type(body),), {"_gathered": lambda self, *_: None})
    reading = unissued(**{field.name: getattr(body, field.name) for field in dataclasses.fields(body)
                          if field.init})

    def lowered(memories, constants):
        entries_, source_, rows_, slot_, barrier_ = memories
        reading(None, source_, rows_, slot_, barrier_, _Splat(constants["column"]), entries_,
                _Splat(constants["parity"]))

    return _lowering([entries, source, rows, slot, barrier], {"column": 0, "parity": parity}, lowered,
                     shared=(0, 3, 4))


def _lowering(memories, constants: dict, lowered: Callable, *, shared: tuple[int, ...] = (0,)
              ) -> list[tuple[str, int | None]]:
    """`lowered(memories, constants)`'s ops, built in a function of `memories`' memrefs (those at `shared` in
    shared memory, the first the entries) with `constants` as i32 constants, walked (`_walked`)."""
    from jax._src.interpreters import mlir as jax_mlir
    from jax.experimental.mosaic.gpu import dialect as mgpu_dialect
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import arith, func

    with jax_mlir.make_ir_context() as context, ir.Location.unknown():
        mgpu_dialect.register_dialect(context)
        module = ir.Module.create()
        i32 = ir.IntegerType.get_signless(32)
        # An H100's module, as Mosaic GPU's lowering states the generation its helpers read (`get_arch`).
        module.operation.attributes["mosaic_gpu.arch_major"] = ir.IntegerAttr.get(i32, 9)
        module.operation.attributes["mosaic_gpu.arch_minor"] = ir.IntegerAttr.get(i32, 0)
        workgroup = ir.Attribute.parse("#gpu.address_space<workgroup>")
        types = [ir.MemRefType.get(list(aval.shape), _element(aval.dtype),
                                   memory_space=workgroup if at in shared else None)
                 for at, aval in enumerate(memories)]
        with ir.InsertionPoint(module.body):
            function = func.FuncOp("body", (types, []))
            block = function.add_entry_block()
        with ir.InsertionPoint(block):
            values = {key: arith.constant(i32, value) for key, value in constants.items()}
            lowered(list(block.arguments), values)
            func.ReturnOp([])
        # The entries, the first memory operand; a body of none (a drain's) writes and reads none.
        return _walked(block, block.arguments[0] if memories else None)


class _Splat:
    """A splat scalar as an inlined body takes it (`gathered.splat_value` reads its one register)."""

    def __init__(self, value):
        self.registers = np.array([value], dtype=object)


def _element(dtype):
    """`dtype`'s MLIR element type: a signless integer of its width, or a float."""
    from jax.extend.mlir import ir

    dtype = np.dtype(dtype)
    if dtype.kind in "iu":
        return ir.IntegerType.get_signless(dtype.itemsize * 8)
    return {2: ir.BF16Type.get(), 4: ir.F32Type.get()}[dtype.itemsize]


def _walked(block, memory, state: dict | None = None) -> list[tuple[str, int | None]]:
    """The entries' events of `block`'s ops, in order, each with its argument: a cp.async group writing
    `memory` (`"fill"`: its copies, committed, one a half of `memory`'s two steps its copies' addresses
    write, `_half`), a wait for such groups seen by the warp's every lane (`"fill_wait"`, the groups it
    leaves in flight: its `n`, at the warp barrier after it, a lane's copy its own till the warp meets: base
    review 760be77fe F4), a load from `memory` (`"read"`, the parity its first index takes where a constant
    states it). An op's regions are walked, a branch on a constant condition down its taken region alone,
    a copy in any region counted toward the next commit and a wait toward the next barrier (`state`, shared
    down the walk)."""
    state = {"copies": set(), "waited": None} if state is None else state
    found = []
    for op in block.operations:
        name = op.operation.name
        regions = list(op.regions)
        if name == "scf.if" and (known := _constant(op.operands[0])) is not None:
            regions = [op.regions[0] if known else op.regions[1]]
        if name.startswith("nvvm.cp.async.shared.global") and _derives(op.operands[0], memory):
            state["copies"].add(_half(op.operands[0], _memref_shape(memory)[1]))
        elif name == "nvvm.cp.async.commit.group" and state["copies"]:
            found += [("fill", half) for half in sorted(state["copies"])]
            state["copies"].clear()
        elif name == "nvvm.cp.async.wait.group":
            state["waited"] = int(op.attributes["n"].value)
        elif name == "nvvm.bar.warp.sync" and state["waited"] is not None:
            found.append(("fill_wait", state["waited"]))
            state["waited"] = None
        elif name == "memref.load" and op.operands[0] == memory:
            found.append(("read", _constant(op.operands[1])))
        for region in regions:
            for inner in region.blocks:
                found += _walked(inner, memory, state)
    return found


def _memref_shape(memory) -> tuple[int, ...]:
    """A memref value's static shape."""
    from jax.extend.mlir import ir

    return tuple(ir.MemRefType(memory.type).shape)


def _half(pointer, height: int) -> int:
    """The half of a two-step entries memref (`height` entries a step) a cp.async copy's destination
    `pointer` (its `llvm.getelementptr` from the memref's base) writes: its index's constant part over the
    step's entries, its lane's own row below `height` (base review 9d013a4b9 F1: the destination was the
    operand's parity, so a copy into the other half passed)."""
    [index] = pointer.owner.operands[1:]
    return _constant_part(index) // height


def _constant_part(value) -> int:
    """The sum of `value`'s constant terms: itself where constant, through casts and additions; a value no
    constant states none."""
    found = _constant(value)
    if found is not None:
        return found
    owner = value.owner
    name = getattr(owner, "name", None)
    if name in ("arith.index_cast", "arith.extui", "arith.extsi"):
        return _constant_part(owner.operands[0])
    if name == "arith.addi":
        return sum(_constant_part(operand) for operand in owner.operands)
    return 0


def _constant(value) -> int | None:
    """`value`'s constant, folding the comparisons and arithmetic of constants a body's branch reads, else
    None."""
    owner = value.owner
    if not hasattr(owner, "name"):
        return None
    name = owner.name
    if name == "arith.constant":
        return int(owner.attributes["value"].value)
    if name in ("arith.index_cast", "arith.extui", "arith.extsi"):
        return _constant(owner.operands[0])
    folded = {"arith.cmpi": None, "arith.addi": lambda a, b: a + b, "arith.muli": lambda a, b: a * b,
              "arith.subi": lambda a, b: a - b}
    if name not in folded:
        return None
    left, right = (_constant(operand) for operand in owner.operands[:2])
    if left is None or right is None:
        return None
    if name == "arith.cmpi":
        predicate = int(owner.attributes["predicate"].value)
        return int({0: left == right, 1: left != right, 2: left < right, 3: left <= right, 4: left > right,
                    5: left >= right}[predicate])
    return folded[name](left, right)


def _derives(value, memory) -> bool:
    """Whether `value` (a pointer or memref) is formed from `memory` (a block argument) through the ops that
    view, index or cast it."""
    seen = [value]
    while seen:
        value = seen.pop()
        if value == memory:
            return True
        owner = value.owner
        if hasattr(owner, "operands"):
            seen += list(owner.operands)
    return False


def _started(self: _Interpreter, body: gathered.Started, values, located, extent_of) -> None:
    """A load warp's start of its step's entries (`gathered.Started`, every ring's before its one drain and
    any ring's gathers), its events its lowered ops' (`_lowered`): a tile's first step its own fill of them,
    one asynchronous write of the half its copies' addresses take. Each start is the warp's next logical
    step over the entries (`entry_steps`), which its fills and reads carry (base review 571a5ee10 F2: a read
    of a parity a stale step filled passed)."""
    del extent_of
    entries, _, parity, held = located
    parity, held = (int(np.asarray(_governing(value, "an entry's parity"))) for value in (parity, held))
    key = (entries[0], body.share[0])
    step = self.entry_steps.get(key, 0)
    # A tile's rows (`body.tiled`) are one step's entries held for its every step: only a fill begins one.
    if not (body.tiled and held):
        self.entry_steps[key] = step + 1
    _entry_events(self, _lowered(body, values, {2: parity, 3: held}), entries[0], body.share[0], step)


def _drain(self: _Interpreter, body: gathered.Drained, values, located, extent_of) -> None:
    """A load warp's one drain of its entries' fills for a step (`gathered.Drained`), its wait its lowered
    op's, with the groups it leaves in flight (`fill_wait`), where its `needed` takes its branch."""
    del extent_of
    (needed,) = located
    needed = int(np.asarray(_governing(needed, "a drain's need")))
    for kind, argument in _lowered(body, values, {0: needed}):
        self.emit(kind, (), argument)


def _unsynchronized(self: _Interpreter, body, values, located, extent_of) -> None:
    """A body of no synchronization: a register's move between lanes (`across.LaneZero`, a shuffle)."""
    del self, body, values, located, extent_of


def _scale_smem(self: _Interpreter, body: across.ScaleSmem, values, located, extent_of) -> None:
    """In-place SMEM query scaling (`across.ScaleSmem`): reads and overwrites the query stage."""
    del body, values, extent_of
    (slot,) = located
    self.emit("read", slot)
    self.emit("write", slot)


def _filled(self: _Interpreter, body: gathered.Filled, values, located, extent_of) -> None:
    """A load warp's fill of its next step's entries (`gathered.Filled`, where the walk has a next step), its
    events its lowered ops' (`_lowered`): one asynchronous write of the parity it fills, its tiles' all, a
    cp.async group the next step awaits, tagged with that step (`entry_steps`)."""
    del extent_of
    entries, _, parity = located
    parity = int(np.asarray(_governing(parity, "an entry's parity")))
    events = _lowered(body, values, {2: parity})
    _entry_events(self, events, entries[0], body.share[0], self.entry_steps[(entries[0], body.share[0])])


def _entry_events(self: _Interpreter, events: list, entries, warp: int, step: int) -> None:
    """A load warp's lowered events of its entries (`_walked`) emitted: a fill of the half its copies write,
    tagged with `step`, a wait with the groups it leaves in flight, a read of the parity its load takes,
    needing `step`'s fill there."""
    for kind, argument in events:
        if kind == "fill":
            self.emit(kind, (entries, argument, warp), step)
        elif kind == "fill_wait":
            self.emit(kind, (), argument)
        else:
            self.emit(kind, (entries, argument, warp), ("filled", step))


def _row_copies(self: _Interpreter, body: gathered.RowCopies, values, located, extent_of) -> None:
    """A warpgroup's cp.async copies of a slot's rows (`gathered.RowCopies`): copies into its slot, every row
    of the view it takes (its extent, nothing where none states it), in the thread's open group."""
    del body, values
    written = extent_of(2)
    self.emit("cp_copy", located[2], covers=frozenset() if written is None else written)


def _commit_group(self: _Interpreter, body: gathered.CommitGroup, values, located, extent_of) -> None:
    """A commit of the thread's open cp.async group (`gathered.CommitGroup`), empty where no copy is open."""
    del body, values, located, extent_of
    self.emit("cp_commit")


def _block_copies(self: _Interpreter, body: gathered.BlockCopies, values, located, extent_of) -> None:
    """A warpgroup's cp.async copies of a block (`gathered.BlockCopies`): copies into its slot, the view it
    takes (its extent, nothing where none states it), committed as one group."""
    del body, values
    written = extent_of(1)
    self.emit("cp_copy", located[1], covers=frozenset() if written is None else written)
    self.emit("cp_commit")


def _wait_group(self: _Interpreter, body: gathered.WaitGroup, values, located, extent_of) -> None:
    """A wait for the thread's cp.async groups but the latest `pending` (`gathered.WaitGroup`)."""
    del values, located, extent_of
    self.emit("cp_wait", (), body.pending)


INLINED: dict[type, Callable] = {gathered.Initialized: _initialized, gathered.Waited: _waited,
                                 gathered.Gathers: _gathers, gathered.Started: _started,
                                 gathered.Drained: _drain, gathered.Filled: _filled,
                                 across.LaneZero: _unsynchronized, across.ScaleSmem: _scale_smem,
                                 gathered.RowCopies: _row_copies, gathered.CommitGroup: _commit_group,
                                 gathered.BlockCopies: _block_copies, gathered.WaitGroup: _wait_group,
                                 # One program a warpgroup orders its own threads already, a warp's too.
                                 mosaic.WarpgroupBarrier: _unsynchronized,
                                 mosaic_sm80.WarpSynced: _unsynchronized,
                                 # Each lane's own registers in and out.
                                 inline_forms.RegisterForm: _unsynchronized}
"""Each inlined body a checked kernel takes (`plgpu.inline_mgpu`'s function, by its type), as the `Event`s
its fields and its operands state: the arrivals a phase of the barriers a gathered ring initializes, its
parity waits at a turn's rotation, and its load warps' gathers. A body of no synchronization (a fence, a
register form) takes a reader that emits nothing, its reason beside it; one of no type here is refused."""


def programs(kernel: Callable, *operands, threads: int, launch: int = 0, rare: bool = False,
             moves: Callable[[int, int], bool] | None = None,
             known: Callable[[int, Any], np.ndarray | None] = lambda index, aval: None
             ) -> tuple[list[list[Event]], dict[str, int]]:
    """Each program of `kernel`'s `launch`-th Mosaic GPU launch (one the toolkit built, `mosaic.kernel`, in
    the order its trace makes them: a chained input gradient's flagged walk, then its bounded one) over
    `operands`, of its `threads` warpgroups, its rare spans taken where `rare` (`derivative_kinds.Rare`: a
    decided walk's second), a role's own decisions at its steps where `moves(warpgroup, step)` says where
    given (`after_walk.Stepwise`: a consumer's step moving its sums), else as `rare`: a warpgroup's events, or
    where it runs warp roles, each of its warps' in turn (`_Interpreter.programs`), by warpgroup index; and
    each barrier's arrivals a phase, by name: a barrier allocation's, or a shared `uint64`'s its inlined
    initialization states (`gathered.Initialized`).
    `known(index, aval)`, a global operand's value where the caller states it (a bounded walk's flags, which
    decide the tiles it walks), else None: its reads give it."""
    closed = jax.make_jaxpr(kernel)(*operands)
    body = list(_bodies(closed.jaxpr))[launch]
    found, arrivals = [], {}
    for thread in range(threads):
        interpreter = _Interpreter(thread, rare, moves)
        interpreter.run(body.jaxpr, body.consts, [
            Ref(f"gmem{index}", barrier=False, num_arrivals=0, value=known(index, variable.aval.inner_aval))
            for index, variable in enumerate(body.jaxpr.invars)])
        found += interpreter.programs()
        arrivals.update({ref.name: ref.num_arrivals for ref in interpreter.allocated if ref.barrier})
        arrivals.update(interpreter.initialized)
    return found, arrivals


def cp_async_violations(program: list[Event]) -> list[str]:
    """One warpgroup's program's violations of cp.async's semantics (PTX ISA, `cp.async.commit_group`,
    `cp.async.wait_group`): a copy pending in the thread's open group until a commit closes it, a wait
    retiring every committed group but its latest `n`, its copies' bytes landed then. Each in program order:
    a copy into memory another pending copy writes (either's bytes may land last); a read or write of memory
    a pending copy writes (its bytes may land after); a read of a copied ring's memory the landed copies do
    not write whole (a slot never filled, or one part of it: each block it reads, exactly where its extent
    is known, within one landed copy's extent, `_holds`, so a read the parts' copies cover only together is
    refused, as no walk reads); and a scope's end with a copy pending into its allocations (its memory
    another's next). Coverage is read by extents (`Event.covers`), a pending copy's hazards by extents where
    both events state theirs, else by alias locations (`Event.at`, `_shares`): a copy of a slot's first rows
    shares its slot's location but writes those rows alone, and one of its last rows beside it no clash."""
    copied = {block[0] for event in program if event.kind == "cp_copy" for block in _each(event.at)}
    open_copies: list[Event] = []
    groups: list[list[Event]] = []
    landed: list = []
    found = []
    for index, event in enumerate(program):
        pending = [copy for group in groups for copy in group] + open_copies
        if event.kind == "cp_copy":
            if clashing := [copy.at for copy in pending if _shares(copy, event)]:
                found.append(f"event {index}: a copy into {event.at} while copies into {clashing} are "
                             "pending")
            open_copies.append(event)
        elif event.kind == "cp_commit":
            groups.append(open_copies)
            open_copies = []
        elif event.kind == "cp_wait":
            retired = max(0, len(groups) - int(event.argument))
            landed += [_touched(copy) for group in groups[:retired] for copy in group]
            del groups[:retired]
        elif event.kind in ("read", "write") and any(_shares(copy, event) for copy in pending):
            found.append(f"event {index}: a {event.kind} of {event.at} while a copy into it is pending")
        elif (event.kind == "read" and {block[0] for block in _each(event.at)} & copied
              and not all(any(_holds(written, block) for written in landed)
                          for block in _each(_touched(event)))):
            found.append(f"event {index}: a read of {event.at}, which no landed copy wrote whole")
        elif event.kind == "cp_scope_end":
            if left := [copy.at for copy in pending
                        if {block[0] for block in _each(copy.at)} & event.argument]:
                found.append(f"event {index}: its scope ends with copies pending into {left}")
    return found


def _bodies(jaxpr: jcore.Jaxpr) -> Iterator[jcore.ClosedJaxpr]:
    """The kernel bodies' jaxprs inside a traced program, in its order: each `mpmd_map`'s per-program
    jaxpr."""
    for equation in jaxpr.eqns:
        if equation.primitive.name == "mpmd_map":
            (inner,) = equation.params["jaxprs"]
            yield inner if isinstance(inner, jcore.ClosedJaxpr) else jcore.ClosedJaxpr(inner, ())
            continue
        for value in equation.params.values():
            for inner in value if isinstance(value, (tuple, list)) else (value,):
                nested = inner.jaxpr if isinstance(inner, jcore.ClosedJaxpr) else inner
                if isinstance(nested, jcore.Jaxpr):
                    yield from _bodies(nested)


@dataclasses.dataclass
class Violation(AssertionError):
    """A property the exploration found broken: its class (`kind`: "deadlock", "unfinished" phase,
    "unobserved" phase, "aliased" parity, "early" arrival, "unordered" access, "unfenced" store, "bounds",
    an "unwritten" entries' read),
    what broke (`what`), and the
    interleaving reaching it (`trace`, each move a thread's index and its event's place, or a landing)."""

    kind: str
    what: str
    trace: list | tuple | None

    def __post_init__(self) -> None:
        if not isinstance(self.trace, list):
            self.trace = _trace_list(self.trace)

    def __str__(self) -> str:
        shown = "\n".join(f"  {mover}: {event}" for mover, event in self.trace[-24:])
        return f"{self.what}\n{shown}"


def _trace_list(trace) -> list:
    """Materialize a linked trace `(parent, entry)` (or None) into a chronological list."""
    if trace is None:
        return []
    if isinstance(trace, list):
        return trace
    out = []
    while trace is not None:
        trace, entry = trace
        out.append(entry)
    out.reverse()
    return out


class _Barrier(NamedTuple):
    """A barrier slot's state: its completed phases, the arrivals and transactions its current phase still
    awaits, and the threads that arrived in it. A tuple, which hashes, compares and builds in C: every
    explored state's key holds each slot's (`_State.key`), where generated dataclass methods and the key's
    sort took a third of the explorer's sampled time."""

    phases: int
    pending: int
    transactions: int
    arrived: frozenset


def explore(threads: list[list[Event]], arrivals: dict[str, int], *, limit: int = 2_000_000) -> int:
    """Every interleaving of `threads`' programs (each a warpgroup's or a warp's `Event`s) and their loads'
    landings, each barrier's arrivals a phase by name (`arrivals`): the properties of the module's account
    checked in every reachable state, and the happens-before order of one execution checked for races.
    Returns the states explored; raises `Violation` with its interleaving where a property fails."""
    counts = [_waits(program) for program in threads]
    awaited = [_awaited(program) for program in threads]
    observed = [_observed(program) for program in threads]
    seen: set = set()
    start = _State(len(threads))
    first = start.advance_local(threads, None)
    stack: list = [(start, first, start.key())]
    completed = None
    while stack:
        state, trace, key = stack.pop()
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > limit:
            raise Violation("bounds", f"more than {limit} states: the bounds are past the checker's", trace)
        moved = False
        for made, checked, mover, advanced in state.moves(threads, arrivals, counts, trace):
            moved = True
            # A state explored already was checked as it was first made, alike (its check reads its own
            # positions and barriers alone): neither checked again nor stacked, which its pop would skip.
            made_key = made.key()
            if made_key in seen:
                continue
            made.check(awaited, checked, mover)
            stack.append((made, advanced, made_key))
        if not moved:
            if not state.ended(threads):
                raise Violation("deadlock", "no warpgroup can move and some has not ended", trace)
            state.whole(arrivals, observed, trace)
            completed = trace if completed is None else completed
    _races(threads, _trace_list(completed), arrivals)
    return len(seen)


def _waits(program: list[Event]) -> list[dict]:
    """For each position of a program, how many waits it has passed on each barrier slot."""
    found, passed = [], {}
    for event in program:
        found.append(dict(passed))
        if event.kind == "wait":
            passed[event.at] = passed.get(event.at, 0) + 1
    found.append(dict(passed))
    return found


def _awaited(program: list[Event]) -> list[dict]:
    """For each position of a program, the completion its next wait on each barrier slot awaits: the one it
    names (its phase's, counted from one), or, naming none, the one past those its waits before observed."""
    found, upcoming = [], {}
    for event in reversed(program):
        found.append(dict(upcoming))
        if event.kind == "wait":
            upcoming[event.at] = event.argument + 1 if event.argument is not None else None
    found.append(dict(upcoming))
    found.reverse()
    # A wait naming no phase awaits the completion past those observed before it.
    observed: dict = {}
    for position, event in enumerate(program):
        found[position] = {at: observed.get(at, 0) + 1 if completion is None else completion
                           for at, completion in found[position].items()}
        if event.kind == "wait":
            observed[event.at] = (observed.get(event.at, 0) + 1 if event.argument is None
                                  else event.argument + 1)
    return found


def _observed(program: list[Event]) -> dict:
    """Each barrier slot a program waits on: the completions its waits observe (counted from one) and whether
    each names its phase."""
    found: dict = {}
    for event in program:
        if event.kind == "wait":
            seen, named = found.get(event.at, (frozenset(), True))
            completion = len(seen) + 1 if event.argument is None else event.argument + 1
            found[event.at] = (seen | {completion}, named and event.argument is not None)
    return found


class _State:
    """An exploration state: each program's position, each barrier slot's state, the loads in flight (each
    its issuing thread, position and barrier), and each thread's tracked parity on the barriers it waits on
    without one."""

    def __init__(self, threads: int):
        self.positions = tuple(0 for _ in range(threads))
        self.barriers: dict = {}
        self.flight: frozenset = frozenset()
        self.tracked: tuple = tuple(frozenset() for _ in range(threads))
        self.changed: list = []
        """The barrier slots the move that made this state arrived at (`arrive`), which `check` reads."""

    def key(self):
        return self.positions, frozenset(self.barriers.items()), self.flight, self.tracked

    def copy(self) -> "_State":
        made = _State.__new__(_State)
        made.positions, made.barriers, made.flight, made.tracked = (self.positions, dict(self.barriers),
                                                                     self.flight, self.tracked)
        made.changed = []
        return made

    def barrier(self, at, arrivals) -> _Barrier:
        return self.barriers.get(at) or _Barrier(0, arrivals[at[0]], 0, frozenset())

    def ended(self, threads) -> bool:
        return not self.flight and all(position == len(program)
                                       for position, program in zip(self.positions, threads, strict=True))

    def whole(self, arrivals, observed: list[dict], trace) -> None:
        """The ended state's barriers: each phase complete, each completed phase seen by some thread that
        waits on it, and every one by each that waits on it naming no phase (`observed`, each thread's
        completions observed on each barrier slot, `_observed`)."""
        for at, state in self.barriers.items():
            if state.pending != arrivals[at[0]] or state.transactions:
                left = arrivals[at[0]] - state.pending
                raise Violation("unfinished", f"{at}: {left} arrivals and {state.transactions} transactions "
                                "left in a phase that never completes", trace)
            seen = set()
            for thread, waits in enumerate(observed):
                if at not in waits:
                    continue
                completions, named = waits[at]
                if not named and len(completions) != state.phases:
                    raise Violation("unobserved", f"thread {thread} waited for {len(completions)} of {at}'s "
                                    f"{state.phases} completed phases", trace)
                seen |= completions
            unseen = sorted(set(range(1, state.phases + 1)) - seen)
            if any(at in waits for waits in observed) and unseen:
                raise Violation("unobserved", f"{at}'s completions {unseen} observed by no thread that waits "
                                "on it", trace)

    def arrive(self, at, arrivals, thread, trace, *, transaction: int = 0, count: bool = True) -> None:
        state = self.barrier(at, arrivals)
        # A load's arrival (its expected bytes, `transaction`) may come from one thread as many times as the
        # barrier counts copies (`rings.ring`'s copies, a joined pair's members' every copy, `rings.joined`);
        # any other arrival twice in a phase is an early one.
        if count and not transaction and thread in state.arrived:
            raise Violation("early", f"thread {thread} arrives twice in phase {state.phases} of {at}", trace)
        pending = state.pending - int(count)
        transactions = state.transactions + transaction
        if pending < 0:
            raise Violation("early", f"{at}: more arrivals than its {arrivals[at[0]]} a phase", trace)
        self.changed.append(at)
        if pending == 0 and transactions == 0:
            self.barriers[at] = _Barrier(state.phases + 1, arrivals[at[0]], 0, frozenset())
        else:
            self.barriers[at] = _Barrier(state.phases, pending, transactions,
                                         state.arrived | ({thread} if count else frozenset()))

    @staticmethod
    def _handler(event: Event):
        """Single dispatch for `_State` effects: returns the transition handler for `event`, or None when
        `event` is thread-local (never blocks and touches no barrier, flight or tracked state)."""
        if event.kind in ("load", "copy") and not event.argument:
            return None
        return _State._EFFECTS.get(event.kind)

    def advance_local(self, threads, trace):
        """Advance every thread past consecutive local events (those with no `_handler`) in program order."""
        positions = list(self.positions)
        changed = False
        for thread, program in enumerate(threads):
            pos = positions[thread]
            while pos < len(program) and self._handler(program[pos]) is None:
                trace = (trace, (thread, (thread, pos)))
                pos += 1
                changed = True
            positions[thread] = pos
        if changed:
            self.positions = tuple(positions)
        return trace

    def moves(self, threads, arrivals, counts, trace) -> Iterator:
        """Each state one move makes of this one, unchecked: the state, the trace to its move, which its check
        reports (`check`), the thread that moved (None for a landing) and the trace past the local events it
        then advances over (`advance_local`), which leave what `check` reads as it was."""
        for flight in sorted(self.flight):
            issuer, position, barrier = flight
            made = self.copy()
            made.flight = self.flight - {flight}
            moved = (trace, ("landed", (issuer, position)))
            if threads[issuer][position].kind == "committed":
                # A commit's completion: its arrival, the issuing thread's.
                made.arrive(barrier, arrivals, issuer, moved)
            elif barrier:
                made.arrive(barrier, arrivals, issuer, moved, transaction=-1, count=False)
            yield made, moved, None, moved
        for thread, program in enumerate(threads):
            position = self.positions[thread]
            if position == len(program):
                continue
            moved = (trace, (thread, (thread, position)))
            made = self.step(thread, program, arrivals, counts, moved)
            if made is not None:
                made.positions = (*self.positions[:thread], position + 1, *self.positions[thread + 1:])
                yield made, moved, thread, made.advance_local(threads, moved)

    def step(self, thread, program, arrivals, counts, trace) -> "_State | None":
        event = program[self.positions[thread]]
        made = self.copy()
        handler = self._handler(event)
        if handler is None:
            return made
        return handler(self, made, thread, event, program, arrivals, counts, trace)

    def _step_wait(self, made, thread, event, program, arrivals, counts, trace):
        del program
        state = self.barrier(event.at, arrivals)
        tracked = event.at in self.tracked[thread]
        parity = tracked if event.argument is None else event.argument % 2 == 1
        if state.phases % 2 == int(parity):
            return None
        # The completion it waits for: the one it names, or its next.
        awaited = (counts[thread][self.positions[thread]].get(event.at, 0) if event.argument is None
                   else event.argument) + 1
        if state.phases != awaited:
            raise Violation(
                "aliased", f"thread {thread}'s wait for completion {awaited} on {event.at} passes at "
                           f"phase {state.phases}: a parity aliased", trace)
        if event.argument is None:
            made.tracked = (*self.tracked[:thread], self.tracked[thread] ^ {event.at},
                            *self.tracked[thread + 1:])
        return made

    def _step_arrive(self, made, thread, event, program, arrivals, counts, trace):
        del program, counts
        made.arrive(event.at, arrivals, thread, trace)
        return made

    def _step_expect(self, made, thread, event, program, arrivals, counts, trace):
        del program, counts
        made.arrive(event.at, arrivals, thread, trace, transaction=event.argument)
        return made

    def _step_transfer(self, made, thread, event, program, arrivals, counts, trace):
        del program, counts
        if event.kind == "load":
            made.arrive(event.argument, arrivals, thread, trace, transaction=1)
        made.flight = self.flight | {(thread, self.positions[thread], event.argument)}
        return made

    def _step_committed(self, made, thread, event, program, arrivals, counts, trace):
        del program, arrivals, counts, trace
        made.flight = self.flight | {(thread, self.positions[thread], event.at)}
        return made

    def _step_fill(self, made, thread, event, program, arrivals, counts, trace):
        del event, program, arrivals, counts, trace
        # A thread's asynchronous write (cp.async's), no barrier's: it lands later, `fill_wait` its wait.
        made.flight = self.flight | {(thread, self.positions[thread], None)}
        return made

    def _step_fill_wait(self, made, thread, event, program, arrivals, counts, trace):
        del event, arrivals, counts, trace
        # Held till every fill the wait drains has landed.
        drained = _drained(program, self.positions[thread])
        if any(issuer == thread and barrier is None and issued in drained
               for issuer, issued, barrier in self.flight):
            return None
        return made

    _EFFECTS: ClassVar[dict[str, Callable]] = {
        "wait": _step_wait, "arrive": _step_arrive, "expect": _step_expect,
        "load": _step_transfer, "copy": _step_transfer, "committed": _step_committed,
        "fill": _step_fill, "fill_wait": _step_fill_wait,
    }

    def check(self, awaited, trace, mover: int | None) -> None:
        """No barrier runs past the completion a thread's next wait on it awaits (`_awaited`): a wait naming
        no phase, two phases past the thread's last observed. The state this one was made from held it
        (every explored state is checked, and a position advanced past local events awaits what it did), so
        only the thread that moved (`mover`, None for a landing) and the barriers the move changed
        (`changed`) can break it, and are read first; a break is reported as the whole read reports it."""
        positions, barriers = self.positions, self.barriers
        broken = any(barriers[at].phases > completion for thread, position in enumerate(positions)
                     for at in self.changed if (completion := awaited[thread][position].get(at)) is not None)
        if mover is not None and not broken:
            broken = any((state := barriers.get(at)) is not None and state.phases > completion
                         for at, completion in awaited[mover][positions[mover]].items())
        if not broken:
            return
        for thread, position in enumerate(self.positions):
            for at, completion in awaited[thread][position].items():
                state = self.barriers.get(at)
                if state is not None and state.phases > completion:
                    raise Violation(
                        "aliased", f"{at} runs past completion {completion}, which thread {thread}'s next "
                                   "wait on it awaits", trace)


def _joined(one: dict, other: dict) -> dict:
    """Two vector clocks' join."""
    return {key: max(one.get(key, 0), other.get(key, 0)) for key in one.keys() | other.keys()}


def _drained(program: list, position: int) -> set[int]:
    """The positions of the fills a thread's `fill_wait` at `position` of `program` waits for: cp.async's
    wait for every group but its `n` latest (its argument), each issued before it; the one statement the
    explorer's hold (`_State.step`) and the order's landings (`_Order.moved`) read (base review 9d013a4b9
    F3)."""
    issued = [at for at in range(position) if program[at].kind == "fill"]
    return set(issued[:max(len(issued) - (program[position].argument or 0), 0)])


def _before(one: dict, other: dict) -> bool:
    """Whether vector clock `one` happens before or at `other`."""
    return all(other.get(key, 0) >= count for key, count in one.items())


def _races(threads, trace, arrivals) -> None:
    """The happens-before order of one completed execution (`trace`), every execution's where each wait
    observes its own completion (`explore`'s checks), checked (`_Order`)."""
    order = _Order(threads, arrivals)
    for mover, (thread, position) in trace:
        event = threads[thread][position]
        if mover == "landed":
            order.landed(thread, position, event)
        else:
            order.moved(thread, position, event)


class _Order:
    """An execution's happens-before order, built a move at a time: each thread's vector clock, each load's
    landing its own clock joined into its barrier's phase; each access of a location ordered after every
    write of it before (a read after the write lands) and each write after every read of it before (an
    asynchronous read, a product's, a store's or a tensor-memory load's, until the wait that retires it);
    each store's source fenced after its last generic write."""

    def __init__(self, threads, arrivals):
        self.threads, self.arrivals = threads, arrivals
        self.clocks = [{("thread", thread): 0} for thread in range(len(threads))]
        self.accumulating: dict = {}
        self.completions: dict = {}
        self.writes: list = []
        self.reads: list = []
        self.pending: list = [[] for _ in threads]
        self.groups: list = [0 for _ in threads]
        self.unfenced: list = [set() for _ in threads]
        self.issued: dict = {}
        self.committed: list = [[] for _ in threads]
        self.committing: dict = {}
        self.fills: dict = {}
        self.stored: list = [[] for _ in threads]
        self.product_threads: dict[int, int] = {}

    def arrived(self, at, clock, *, counted: bool, transaction: int) -> None:
        joined, count, flying = self.accumulating.get(at, ({}, 0, 0))
        joined, count, flying = _joined(joined, clock), count + int(counted), flying + transaction
        if count == self.arrivals[at[0]] and flying == 0:
            self.completions.setdefault(at, []).append(joined)
            self.accumulating.pop(at, None)
        else:
            self.accumulating[at] = (joined, count, flying)

    def last_filled(self, at, clock, step) -> bool:
        """Whether the last writes to `at` ordered before `clock` (those no other such write follows) are
        fills of `step`: a fill an overwrite follows no longer holds its entries (base review 3f38bf20d
        F4: fill step 0, wait, fill step 2, wait, then a read of step 0 passed on the first fill)."""
        prior = [(when, written) for where, when, written in self.writes
                 if where == at and _before(when, clock)]
        last = [written for when, written in prior
                if not any(when != other and _before(when, other) for other, _ in prior)]
        return bool(last) and all(written.kind == "fill" and written.argument == step for written in last)

    def ordered(self, at, clock, event, *, write: bool, thread: int | None = None) -> None:
        # Two tcgen05 products issued by the same warp are serialized by the tensor core pipeline.
        def same_pipeline(prior_event: Event, prior_thread: int | None) -> bool:
            if event.kind != "product" or prior_event.kind != "product" or thread is None:
                return False
            issuer = prior_thread if prior_thread is not None else self.product_threads.get(id(prior_event))
            return issuer == thread

        for where, prior, prior_event in self.writes:
            if _meets(prior_event, where, event, at) and not _before(prior, clock):
                if same_pipeline(prior_event, None):
                    continue
                raise Violation(
                    "unordered", f"{event.kind} of {at} unordered with the {prior_event.kind} of {where}",
                                [(None, prior_event), (None, event)])
        flying = [entry for entries in self.pending for entry in entries]
        flying += [entry for products in self.committed for entry, done in products if done is None]
        for entry_kind, _, prior_event, _, (prior_thread, _), _ in flying:
            if entry_kind == "product" and prior_event.at and _overlaps(prior_event.at, at):
                if same_pipeline(prior_event, prior_thread):
                    continue
                said = (f"{event.kind} of {at} while the {prior_event.kind} writing {prior_event.at} "
                        "is in flight")
                raise Violation("unordered", said, [(None, prior_event), (None, event)])
        if write:
            for where, prior, prior_event in self.reads:
                if _meets(prior_event, where, event, at) and not _before(prior, clock):
                    if same_pipeline(prior_event, None):
                        continue
                    raise Violation(
                        "unordered", f"write of {at} unordered with the read of {where} before it",
                                    [(None, prior_event), (None, event)])
            # A read still in flight (a product's, a store's or a tensor-memory load's not retired, a
            # tcgen05 product no commit's completion has ended) ends after this write, whatever orders the
            # write.
            for _, where, prior_event, _, (prior_thread, _), _ in flying:
                if _meets(prior_event, where, event, at):
                    if same_pipeline(prior_event, prior_thread):
                        continue
                    said = f"write of {at} while the {prior_event.kind} reading {where} is in flight"
                    raise Violation("unordered", said, [(None, prior_event), (None, event)])

    def landed(self, thread, position, event) -> None:
        landing = _joined(self.issued[(thread, position)], {("load", thread, position): 1})
        if event.kind == "committed":
            # A commit's completion, after every product its thread issued before it completes. A product's
            # completion is its own: after its issue and its token (`completed`), no later event of its
            # thread's, its reads ending and its tensor-memory accumulator write landing there, whichever
            # covering commit lands first; each commit's arrival joins the completions it covers.
            written = set()
            for product in self.committing.pop((thread, position)):
                if product[1] is None:
                    _, source, read, issued, key, _ = product[0]
                    product[1] = _joined(issued, {("completed", *key): 1})
                    self.product_threads[id(read)] = key[0]
                    self.reads.append((source, product[1], read))
                    if read.at and key not in written:
                        written.add(key)
                        self.ordered(read.at, product[1], read, write=True, thread=key[0])
                        self.writes.append((read.at, product[1], read))
                landing = _joined(landing, product[1])
            self.arrived(event.at, landing, counted=True, transaction=0)
            return
        self.ordered(event.at, landing, event, write=True)
        self.writes.append((event.at, landing, event))
        if event.kind == "fill":
            self.fills.setdefault(thread, []).append((position, landing))
        elif event.argument:
            self.arrived(event.argument, landing, counted=False, transaction=-1)

    def _check_tmem_filled(self, thread, event, clock) -> None:
        prior_writes = [(prior, writer) for where, prior, writer in self.writes
                        if _overlaps(where, event.at) and _before(prior, clock)]
        latest = [writer for prior, writer in prior_writes
                  if not any(_before(prior, other) and not _before(other, prior)
                             for other, _ in prior_writes)]
        if not latest or any(writer.kind == "product" for writer in latest):
            raise Violation("unwritten", f"read of {event.at}, which no fill ordered before it wrote",
                            [(thread, event)])

    def moved(self, thread, position, event) -> None:
        clock = self.clocks[thread]
        clock[("thread", thread)] += 1
        kind = event.kind
        if kind == "wait" and self.completions.get(event.at):
            self.clocks[thread] = clock = _joined(clock, self.completions[event.at][-1])
        elif kind == "arrive":
            self.arrived(event.at, clock, counted=True, transaction=0)
        elif kind == "expect":
            self.arrived(event.at, clock, counted=True, transaction=event.argument)
        elif kind == "fill_wait":
            # Its fills but its `n` latest landed (`_State.step` holds it till then): each one's landing
            # before it; a later one's, landed already or not, ordered only by a later wait.
            awaited = _drained(self.threads[thread], position)
            fills = self.fills.pop(thread, [])
            for at, landing in fills:
                if at in awaited:
                    clock = _joined(clock, landing)
            if rest := [(at, landing) for at, landing in fills if at not in awaited]:
                self.fills[thread] = rest
            self.clocks[thread] = clock
        elif kind in ("load", "copy", "fill"):
            self.issued[(thread, position)] = dict(clock)
            if event.argument and kind == "load":
                self.arrived(event.argument, clock, counted=True, transaction=1)
        elif kind in ("read", "write"):
            filled = isinstance(event.argument, tuple) and event.argument[0] == "filled"
            if kind == "read" and filled and not self.last_filled(event.at, clock, event.argument[1]):
                raise Violation("unwritten", f"read of {event.at}, whose last write ordered before it is no "
                                f"fill of its step ({event.argument[1]})", [(thread, event)])
            if kind == "read" and event.argument == "tmem_filled":
                self._check_tmem_filled(thread, event, clock)
            self.ordered(event.at, clock, event, write=kind == "write")
            (self.writes if kind == "write" else self.reads).append((event.at, dict(clock), event))
            if kind == "write" and event.argument != TMEM_COPIED:
                # A generic write, which an asynchronous read past it needs a fence after (a tensor-memory
                # copy's write is the tensor core's own, ordered before its warp's later products).
                self.unfenced[thread].add(event.at)
        elif kind == "commit":
            self.unfenced[thread].clear()
        elif kind == "tmem_store":
            # Check read/write races at issue (JAX requires `wait_load_tmem` before issuing an overlapping
            # store); the write lands for other threads at this thread's next `tmem_commit` (`_tmem_store`).
            self.ordered(event.at, clock, event, write=True)
            self.stored[thread].append(event)
        elif kind == "tmem_commit":
            for store in self.stored[thread]:
                self.ordered(store.at, clock, store, write=True)
                self.writes.append((store.at, dict(clock), store))
            self.stored[thread] = []
        elif kind == "tmem_load":
            self.asynchronous(thread, position, event, clock)
        elif kind == "tmem_load_wait":
            self.retired(thread, "tmem_load", 0, clock)
        elif kind == "committed":
            # Every product its thread issued before it, each a read and its completion (None until a commit
            # covering it lands, `landed`).
            self.issued[(thread, position)] = dict(clock)
            self.committed[thread] += [[entry, None] for entry in self.pending[thread]
                                       if entry[0] == "product"]
            self.pending[thread] = [entry for entry in self.pending[thread] if entry[0] != "product"]
            self.committing[(thread, position)] = list(self.committed[thread])
        elif kind in ("store", "product"):
            self.asynchronous(thread, position, event, clock)
            self.groups[thread] += commits_group(event)
        elif kind == "store_group":
            self.groups[thread] += commits_group(event)
        elif kind == "product_wait":
            self.retired(thread, "product", int(event.argument), clock)
        elif kind == "store_wait":
            self.retired_groups(thread, int(event.argument), clock)

    def asynchronous(self, thread, position, event, clock) -> None:
        """An asynchronous read issued: a store's source, fenced, a tensor-memory load's source, or a
        product's operands, each read until the wait that retires it (`retired`) or, a tcgen05 product's, its
        completion (`landed`); each held with its issue's clock and place."""
        sources = (event.at,) if event.kind in ("store", "tmem_load") else event.argument
        # A store's or a product's asynchronous read of shared memory its own thread wrote through the generic
        # proxy needs a fence between them (`plgpu.commit_smem`), or it may read the memory as it was.
        if event.kind in ("store", "product") and any(_overlaps(source, at) for source in
                                                      ((event.at,) if event.kind == "store" else sources)
                                                      for at in self.unfenced[thread]):
            read = event.at if event.kind == "store" else sources
            raise Violation("unfenced", f"a {event.kind} reads {read} past a generic write no fence follows",
                            [(thread, event)])
        for source in sources:
            self.ordered(source, clock, event, write=False)
            # A store's read, the group it joins (its thread's open one) after it.
            self.pending[thread].append((event.kind, source, event, dict(clock), (thread, position),
                                         self.groups[thread]))

    def retired_groups(self, thread, kept: int, clock) -> None:
        """A store wait retiring every committed store group but its `kept` latest: each of their reads ends
        here; a store no commit has closed stays in flight."""
        retiring = self.groups[thread] - kept
        for entry in [entry for entry in self.pending[thread] if entry[0] == "store" and entry[5] < retiring]:
            self.reads.append((entry[1], dict(clock), entry[2]))
            self.pending[thread].remove(entry)

    def retired(self, thread, kind, kept: int, clock) -> None:
        """A wait retiring all but its `kept` latest asynchronous issues of `kind` (a warpgroup MMA's group:
        `wgmma_wait`'s count), each issue's every read ending here together: an issue reads all its
        operands until its group retires (base review 156a4595a F1: each operand counted as a group of its
        own retired one operand where the wait left the whole issue in flight)."""
        mine = [entry for entry in self.pending[thread] if entry[0] == kind]
        issues = list(dict.fromkeys(entry[4] for entry in mine))
        retiring = set(issues[:max(len(issues) - kept, 0)])
        for entry in mine:
            if entry[4] in retiring:
                self.reads.append((entry[1], dict(clock), entry[2]))
                self.pending[thread].remove(entry)


def commits_group(event: Event) -> bool:
    """Whether `event` commits its thread's open store group: a TMA store committing it (`commit_group`) or
    an explicit commit (`commit_smem_to_gmem_group`), the one statement a store wait's retirement counts and
    a test of a program's groups reads."""
    return (event.kind == "store" and bool(event.argument)) or event.kind == "store_group"


def _overlaps(one: "tuple | frozenset[tuple]", other: "tuple | frozenset[tuple]") -> bool:
    """Whether two locations share memory: one ref, one slot or the ref whole, and one part of the slot or
    the slot whole (a gathered step's tile, `Event`); a gather's set of blocks (`_reached`) where any of them
    does, its empty set nowhere."""
    if isinstance(one, frozenset) or isinstance(other, frozenset):
        return any(_overlaps(mine, theirs) for mine in _each(one) for theirs in _each(other))
    return bool(one) and bool(other) and one[0] == other[0] and all(
        mine is None or theirs is None or mine == theirs
        for mine, theirs in itertools.zip_longest(one[1:], other[1:]))


def _span(item: "int | tuple[int, int]") -> tuple[int, int]:
    """An extent's item (`_extent`) as the entries it spans: an index one, a range its own."""
    return item if isinstance(item, tuple) else (item, item + 1)


def _holds(outer: "tuple | frozenset[tuple]", inner: tuple) -> bool:
    """Whether the extent `outer` (`_extent`) holds all of the block `inner`, an extent too: one of its
    blocks the same ref, each of its items spanning `inner`'s on that axis, none past them (the rest
    whole)."""
    def within(block: tuple) -> bool:
        return (block[0] == inner[0] and len(block) <= len(inner)
                and all(_span(mine)[0] <= _span(theirs)[0] and _span(theirs)[1] <= _span(mine)[1]
                        for mine, theirs in zip(block[1:], inner[1:], strict=False)))

    return any(within(block) for block in _each(outer))


def _shares(copy: Event, event: Event) -> bool:
    """Whether a pending `copy` and `event` (a copy, a read or a write) may touch one entry
    (`cp_async_violations`): by the extents both state exactly (`Event.covers`), their spans meeting on every
    axis both index (a slot's rows 0:8 and 8:16 apart); by their alias locations (`_overlaps`) where either
    states none, a copy's empty one (none stated) among them."""
    mine, theirs = copy.covers, event.covers
    if not mine or not theirs:
        return _overlaps(copy.at, event.at)
    return any(one[0] == other[0] and all(_span(a)[0] < _span(b)[1] and _span(b)[0] < _span(a)[1]
                                          for a, b in zip(one[1:], other[1:], strict=False))
               for one in _each(mine) for other in _each(theirs))


def _meets(prior: Event, where, event: Event, at) -> bool:
    """Whether an access `event` of `at` and an earlier one `prior` of `where` may touch one entry: by the
    extents both state exactly of those locations (`_extent_at`: two consumers' rows of one slot apart, their
    spans meeting on every axis both index), else by the locations (`_overlaps`)."""
    mine, theirs = _extent_at(prior, where), _extent_at(event, at)
    if not mine or not theirs:
        return _overlaps(where, at)
    return any(one[0] == other[0] and all(_span(a)[0] < _span(b)[1] and _span(b)[0] < _span(a)[1]
                                          for a, b in zip(one[1:], other[1:], strict=False))
               for one in _each(mine) for other in _each(theirs))


def _extent_at(event: Event, location) -> "tuple | frozenset[tuple] | None":
    """The extent `event` states exactly at `location`: a warpgroup product's of that operand (its covers,
    each operand's slot and extent), a read's or a write's where it is of that location, else None."""
    if event.kind == "product":
        return next((extent for slot, extent in event.covers or () if slot == location), None)
    return event.covers if event.at == location else None


def _touched(event: Event) -> "tuple | frozenset[tuple]":
    """The extent `event` touches: its own where it states one (`Event.covers`), else its location's
    (`_exact`)."""
    return _exact(event.at) if event.covers is None else event.covers


def _exact(location: "tuple | frozenset[tuple]") -> "tuple | frozenset[tuple]":
    """A location (`_located`) as an extent (`_extent`): a ref's whole, `(ref, None)`, its ref alone."""
    if isinstance(location, frozenset):
        return frozenset(_exact(block) for block in location)
    return location[:1] if location[1:] == (None,) else location


def _each(location: "tuple | frozenset[tuple]") -> "tuple | frozenset[tuple]":
    """A location's blocks: a gather's set of them (`_reached`), any other one location."""
    return location if isinstance(location, frozenset) else (location,)


def configurations(**bounds) -> Iterator[dict]:
    """Every configuration of `bounds`' values (a name's each value in turn)."""
    names = list(bounds)
    for values in itertools.product(*(bounds[name] for name in names)):
        yield dict(zip(names, values, strict=True))
