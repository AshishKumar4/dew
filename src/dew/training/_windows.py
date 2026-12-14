"""Plan a window once from the loss trace. Allocate from that plan on the final shards."""

from __future__ import annotations

import collections
import dataclasses
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from dew._cache import holding
from dew.batch import Batch
from dew.distributed.host import released
from dew.nn.kernels.options import owned_program
from dew.nn.precision import at_least_fp32
from dew.nn.protocols import GATHERED_COPY
from dew.state import Accumulation, TrainState, kept_window, paired, started_fields
from dew.training.model_flops import TOKENS
from dew.training.narrow import dict_keys
from dew.training.transaction import (
    batch_statistics_shapes,
    cleared,
    compact_qk,
    largest_recorded,
    pooled_by_mean,
)

if TYPE_CHECKING:
    from dew.distributed.placement import Placement
    from dew.objectives.base import Objective


_WINDOWS: collections.OrderedDict = collections.OrderedDict()
"""Initializers shared by shape, sharding and donation pattern."""


def window_shapes[L, E](state: TrainState, batch: Batch, shapes, records: Batch, *, window: int,
                        split: int, objective: Objective[L, E], sampled: bool, replayed: bool) -> TrainState:
    """Pool the loss's statistics and its prepared records on one replica. No device buffers are built. Its
    start where a save inside the window writes it (`replayed`, `dew.state.replays_window`), else none."""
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
            batch_statistics=pooled, fill=jnp.zeros((), jnp.int32),
            statistics_stamp=None if pooled is None else jnp.full((2,), -1, jnp.int32))

    # Only statistics need a trace. All replay trees reserve one slot for each prior microbatch.
    stats_window = jax.eval_shape(statistics)
    # The state as the window's first microbatch finds it, which a save inside the window writes.
    started = jax.tree.map(lambda leaf: shape(leaf.shape, leaf.dtype),
                           started_fields(state, aux.variables)) if replayed else None
    pending = stats_window.replace(
        gradient=gradient, variables=buffer(mutable), batches=None if shared else buffer(records),
        replayed_statistics=None if shared else buffer(stats_window.batch_statistics), started=started)
    if not kept_window(state.accumulation, pending, read=False):
        return state.with_window(pending)
    held = state.accumulation
    assert held is not None
    # A window a checkpoint held, laid out as the step's but holding no start, read with the step's
    # (`dew.training.compiler.unknown_start` makes it); as it is where the step's holds none either.
    return state if held.started is not None or started is None else state.with_window(
        dataclasses.replace(held, started=started))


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
