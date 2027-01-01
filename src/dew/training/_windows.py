"""Plan a window once from the loss trace. Allocate from that plan on the final shards."""

from __future__ import annotations

import collections
import dataclasses
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from dew._cache import holding
from dew.batch import TOKENS, Batch, Variables
from dew.distributed.host import released
from dew.nn.kernels.options import owned_program
from dew.nn.precision import at_least_fp32
from dew.nn.protocols import GATHERED_COPY
from dew.state import (
    Accumulation,
    TrainState,
    kept_window,
    occupied,
    paired,
    relays,
    started_fields,
    update_open,
)
from dew.training.narrow import dict_keys, handed_in, stacked_in
from dew.training.transaction import (
    batch_statistics_shapes,
    cleared,
    compact_qk,
    folded_partials,
    largest_recorded,
    pooled_by_mean,
    with_partials,
)

if TYPE_CHECKING:
    from dew.distributed.placement import Placement
    from dew.objectives.base import Objective
    from dew.training._candidates import Stepping


_WINDOWS: collections.OrderedDict = collections.OrderedDict()
"""Initializers shared by shape, sharding and donation pattern."""


def window_shapes[L, E](state: TrainState, batch: Batch, shapes, records: Batch, *, window: int,
                        split: int, objective: Objective[L, E], sampled: bool) -> TrainState:
    """Pool the loss's statistics and its prepared records on one replica, with the state's fields as the
    window's first attempt finds them (`Accumulation.started`). No device buffers are built."""
    if window == 1:
        return state.with_window(None) if state.window is not None else state
    stats, aux = shapes
    shared = pooled_by_mean(stats)
    shape = jax.ShapeDtypeStruct
    mean_dtype = jnp.result_type(jnp.float32, *(x.dtype for x in jax.tree.leaves(stats)))

    def summed(leaf):
        dtype = at_least_fp32(leaf.dtype) if jnp.issubdtype(leaf.dtype, jnp.inexact) else leaf.dtype
        return shape(leaf.shape, dtype)

    def buffer(tree):
        return jax.tree.map(lambda x: shape((window - 1, *x.shape), x.dtype), tree)

    # A loop matrix has a partial sum per device until the commit reduces them.
    copies = (state.compute or {}).get(GATHERED_COPY, {})
    handed = {dict_keys(path): leaf for path, leaf in jax.tree_util.tree_leaves_with_path(copies)}
    gradient = None
    if shared:
        params = state.variables["params"]
        gradient = (jax.tree_util.tree_map_with_path(
            lambda path, leaf: summed(handed.get(dict_keys(path), leaf)), params)
            if handed else jax.tree.map(summed, params))
    mutable = None if shared or aux.variables is None else {k: state.variables[k] for k in aux.variables}
    batch_stats = batch_statistics_shapes(objective, state, records, window, split)

    def statistics():
        def zeros(leaf):
            return jnp.zeros(leaf.shape, summed(leaf).dtype)

        mean = jnp.zeros((), mean_dtype)
        pooled = None if batch_stats is None else tuple(map(zeros, batch_stats))
        return Accumulation(
            gradient=None, mass=mean if shared else None,
            statistics=(mean,) if shared else tuple(map(zeros, jax.tree.leaves(stats))),
            effects=tuple(map(zeros, jax.tree.leaves(aux.effects))),
            qk_stats=compact_qk(jax.tree.map(zeros, aux.qk_stats), sampled),
            amax=largest_recorded(jax.tree.map(zeros, aux.amax)),
            batches=None, variables=None, attempts=None if shared else jnp.zeros((window - 1,), jnp.int32),
            tokens=jnp.zeros((2,), jnp.uint32) if TOKENS in batch else None,
            batch_statistics=pooled, fill=jnp.zeros((), jnp.int32), spanned=jnp.zeros((), jnp.int32),
            statistics_stamp=None if pooled is None else jnp.full((2,), -1, jnp.int32))

    # Only statistics need a trace. All replay trees reserve one slot for each prior microbatch.
    stats_window = jax.eval_shape(statistics)
    # The state as the window's first attempt finds it, which a run ending inside the window saves.
    started = jax.tree.map(lambda leaf: shape(leaf.shape, leaf.dtype), started_fields(state, aux.variables))
    pending = stats_window.replace(
        gradient=gradient, variables=buffer(mutable), batches=None if shared else buffer(records),
        replayed_statistics=None if shared else buffer(stats_window.batch_statistics), started=started)
    return state if kept_window(state.accumulation, pending, read=False) else state.with_window(pending)


def allocated_window(pending: Accumulation, placement: Placement[Accumulation | None],
                     donor: Accumulation | None = None) -> Accumulation:
    """Allocate the planned shapes directly on their shards, reusing each matching donor exactly once."""
    pairs = paired(donor, pending)
    used = {old: i for i, old in enumerate(sorted(pairs.values()))}
    given = jax.tree.leaves(donor)
    released([leaf for index, leaf in enumerate(given) if index not in used])
    donated = [given[index] for index in used]
    place = tuple((new, used[old]) for new, old in pairs.items())

    def shape(leaf):
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)

    # Capture neither a live state nor its buffers in the retained initializer.
    shapes = jax.tree.map(shape, pending)

    def built(held):
        window = cleared(jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes))
        leaves, structure = jax.tree.flatten(window)
        for index, at in place:
            leaves[index] = held[at].at[...].set(leaves[index])
        return jax.tree.unflatten(structure, leaves)

    key = (jax.tree.structure(shapes), tuple(jax.tree.leaves(shapes)), jax.tree.structure(placement),
           tuple(jax.tree.leaves(placement)), place, tuple(map(shape, donated)))
    program = holding(_WINDOWS, key,
                      lambda: owned_program(built, out_shardings=placement, donate_argnums=0), held=32)
    return program(donated)


def relaid(window: Accumulation, sums: Variables, params: Variables, pending: Accumulation,
           placement: Placement[TrainState]) -> Accumulation:
    """`window`, a state's, its gradient sums laid out as `pending`'s, the window of a step placed as
    `placement` that replays its batches but sums otherwise (`dew.state.relays`): each looped block's copy's
    stacked partial sums it holds folded onto its matrix as a commit folds them (`folded_partials`), by the
    copies the window itself stacks (`stacked_in`), not the step's; then, where the step stacks copies
    (`handed_in`), each matrix's sum added into a stack of none as a backward adds a matrix's own gradient
    beside its copy's (`with_partials`). Exact: the sums are the same, laid out otherwise, and every other
    leaf is as the window holds it."""
    held, wanted = stacked_in(sums, params), handed_in(placement.compute, placement.variables["params"])
    placed, laid = placement.variables["params"], placement.window
    paths = frozenset(() if wanted is None else wanted.paths)

    def summed(window: Accumulation, sums: Variables) -> Accumulation:
        own = sums if held is None else folded_partials(sums, held, placed)
        if wanted is not None:
            stacks = jax.tree_util.tree_map_with_path(
                lambda path, leaf: jnp.zeros(leaf.shape, leaf.dtype) if dict_keys(path) in paths else None,
                pending.gradient)
            own = with_partials(own, stacks, wanted, placed)
        return dataclasses.replace(window, gradient=own)

    # The window's other leaves beside its sums, each flattened once: its gradient stands apart.
    rest = dataclasses.replace(window, gradient=None)
    given = tuple((leaf.shape, leaf.dtype, leaf.sharding) for leaf in jax.tree.leaves((rest, sums)))
    key = ("relaid", held, wanted, jax.tree.structure((rest, sums)), given, jax.tree.structure(laid),
           tuple(jax.tree.leaves(laid)))
    program = holding(_WINDOWS, key, lambda: owned_program(summed, out_shardings=laid), held=32)
    with jax.set_mesh(next(sharding.mesh for sharding in jax.tree.leaves(laid))):
        return program(rest, sums)


def window_for(current: TrainState, pending: Accumulation, placement: Placement[TrainState],
               donor: Accumulation | None = None) -> Accumulation:
    """The window a step placed as `placement`, its window `pending`, reads in place of `current`'s, which
    it does not keep (`kept_window`): `current`'s own, its sums laid out as the step's where it replays its
    batches and holds microbatches (`relays`, `relaid`; its occupancy read only on such a change of layout),
    else one built afresh over the window it replaces (`allocated_window`, over `donor` where given): an
    empty window's sum, which its next microbatch replaces unread, is laid out by no exchange."""
    if (relaying := relays(current.window, pending)) is not None and occupied(relaying[0], "a window relaid"):
        return relaid(*relaying, current.variables["params"], pending, placement)
    return allocated_window(pending, placement.window, current.window if donor is None else donor)


def laid_out(state: TrainState, window: int) -> tuple[TrainState, Accumulation | None]:
    """`state` laid out for a step of `window` microbatches an update, and the window it let go: as it is
    where its window holds that many, else, at an update's end, its empty window let go (a commit cleared
    it but for its gradient sum, which the next window's first microbatch replaces unread) for the step to
    lay out its own over it (`allocated_window`: each leaf of its shape and dtype donated to the new
    window's, `taken`, the rest released), its count of accepted microbatches read in the new window's
    (`microstep`, whose windows and steps the transaction counts by it: the same updates and steps). A state
    inside an update is refused another window: its open window is laid out for the one it pools
    (`occupancy`)."""
    size = int(state.window_size)
    if size == window:
        return state, None
    if occupied(state.window):
        raise ValueError(f"the state pools an open window of {size} microbatches, and the step it is handed "
                         f"to reads {window} an update: a step of another split begins at an update's end")
    # Counted on the host and placed as the counts were: an operation on the device arrays would compile a
    # program of its own in a run handed its step compiled ahead (row 5781).
    microstep = int(state.microstep) // size * window
    return dataclasses.replace(
        state, accumulation=None,
        microstep=jax.device_put(np.asarray(microstep, state.microstep.dtype), state.microstep.sharding),
        window_size=jax.device_put(np.int32(window), state.window_size.sharding)), state.window


def normalized_supplied(state: TrainState, mesh: jax.sharding.Mesh) -> TrainState:
    """Normalize a supplied state's accumulation window and cached gathered copies before destination
    validation on `mesh` (row 21837): drop closed windows (stale buffers replaced unread on the next
    microbatch) and foreign-mesh `GATHERED_COPY` caches, and fold occupied foreign-mesh stacked partials
    onto unstacked parameter shapes on their donor mesh so destination `relaid` rebuilds them cleanly."""
    compute = state.compute
    if compute is not None and GATHERED_COPY in compute:
        copy_leaves = jax.tree.leaves(compute[GATHERED_COPY])
        if any(isinstance(sh := getattr(leaf, "sharding", None), jax.sharding.NamedSharding)
               and sh.mesh != mesh for leaf in copy_leaves):
            compute = {name: tree for name, tree in compute.items() if name != GATHERED_COPY} or None
    acc = state.accumulation
    if acc is not None and isinstance(acc.fill, jax.Array) and not isinstance(acc.fill, Tracer):
        if not update_open(state, "a supplied state's window"):
            acc = None
        elif (held := stacked_in(acc.gradient, state.variables["params"])) is not None and held.mesh != mesh:
            donor_placed = jax.tree.map(lambda leaf: leaf.sharding, state.variables["params"])
            with jax.set_mesh(held.mesh):
                folded = owned_program(
                    lambda grad: folded_partials(grad, held, donor_placed),
                    out_shardings=donor_placed)(acc.gradient)
            acc = dataclasses.replace(acc, gradient=folded)
    if acc is state.accumulation and compute is state.compute:
        return state
    return dataclasses.replace(state, accumulation=acc, compute=compute)


def resumed_stepping[L, E](stepping: Stepping[L, E], window_size: int, *, held: bool, pools: bool,
                           replicas: bool, afresh: bool = False) -> Stepping[L, E]:
    """`stepping` as a state of `window_size` microbatches an update steps it: a state inside an update
    (`pools`: a window part filled, an attempt rejected, an input held; `dew.state.update_open`), or DiLoCo's
    `replicas` once they have stepped, each counting their microbatches in their split's windows, which no
    other split reads, bind its split, a stated other refused; a state whose closed window was laid out at a
    split (`held`, or more than one microbatch) states it as laid (`RunShape.laid`), which binds no plan
    (`StepCompiler._resolved`), unless the run states a split or the step is planned `afresh` (a phase of
    other passes at an update's end, `StepCompiler.afresh`), the step it is handed laying its own window out
    over it (`laid_out`). A run's compile and a resume's step compiled ahead both read it."""
    accumulation = stepping.settings.accumulation
    split, unaligned = divmod(window_size, accumulation)
    if unaligned or ((pools or replicas) and stepping.shape.split not in (None, split)):
        raise ValueError(f"the state pools windows of {window_size} microbatches, and this run updates "
                         f"every {accumulation} steps of {stepping.shape.split} microbatches")
    if pools or replicas:
        return dataclasses.replace(stepping, shape=dataclasses.replace(stepping.shape, split=split))
    if not afresh and (held or split > 1) and stepping.shape.split is None:
        return dataclasses.replace(stepping, shape=dataclasses.replace(stepping.shape, laid=split))
    return stepping
