"""A pool's global arrays brought to the host together: a tree's leaves gathered to every process or the
first (`collective_host`), each group's transfer agreed before the next (`dew._coordination`'s agreement), and
the scope in which a pool's processes read the same arrays home one at a time (`reading_home`, `read_home`,
`agreed_reading`, `writes_together`). Apart from the agreement it rides on: a mesh's gather compiles through
Dew's compile point (`dew.nn.kernels.options.program`), which no core module imports."""

from __future__ import annotations

import contextlib
import contextvars
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Literal, overload

import jax
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import NamedSharding, PartitionSpec

from dew._coordination import (
    _heard,
    _unheard,
    admitting_same,
    agree_process_phase,
    agreed,
    byte_groups,
    publish_failure,
    spans_part_of_pool,
    together,
)
from dew._interrupts import interrupts_held
from dew._records import scoped

GATHER_BYTES = 256 * 2 ** 20
"""The bytes of global leaves `collective_host` gathers in one computation.

A group's leaves are replicated by one computation and agreed on once, so a
tree of many small leaves pays one round trip a group rather than one a leaf,
and a device holds at most one group's values, or its one larger leaf, beside
the tree's shards. With `held_by="first"` a rank that holds nothing still
holds one replicated group on its devices while that group's computation
runs, as `process_allgather` replicated each leaf.
"""


def _mesh(leaf: jax.Array | jax.ShapeDtypeStruct) -> jax.sharding.Mesh | None:
    """The concrete mesh `leaf` is laid out on, if it is laid out on one."""
    mesh = leaf.sharding.mesh if isinstance(leaf.sharding, NamedSharding) else None
    return mesh if isinstance(mesh, jax.sharding.Mesh) else None


def _identity(*values: jax.Array) -> tuple[jax.Array, ...]:
    return values


def gather_groups(leaves: Sequence[jax.Array | jax.ShapeDtypeStruct]) -> list[list[int]]:
    """`leaves`' positions in consecutive groups on one mesh, each of at most
    GATHER_BYTES or one larger leaf (`byte_groups`). The same on every rank: it reads the
    shapes, dtypes and shardings the ranks agreed in the gather plan, a leaf's or its shape's alike (a gather
    compiled ahead, `replicated_whole`)."""
    return byte_groups(list(leaves), GATHER_BYTES,
                       nbytes=lambda leaf: math.prod(leaf.shape) * np.dtype(leaf.dtype).itemsize,
                       joins=lambda first, leaf: _mesh(leaf) is not None and _mesh(leaf) == _mesh(first))


def replicated_whole(group: Sequence[jax.Array | jax.ShapeDtypeStruct]) -> tuple:
    """`group`, one mesh's leaves (`gather_groups`'), replicated whole by one computation: what a gather of
    them runs on every rank, a collective, and compiles over their shapes."""
    # The compile point read where a mesh's leaves are gathered, never at load: the data readers, inputs and
    # checkpoints import this module, and the test cache keys a row on every module it loads (the compile
    # point loads the kernels and the algebra).
    from dew.nn.kernels.options import program

    mesh = _mesh(group[0])
    assert mesh is not None, "a gather group lies on one mesh (gather_groups)"
    return program(_identity, out_shardings=(NamedSharding(mesh, PartitionSpec()),) * len(group))(*group)


def _gathered(group: list[jax.Array], held: bool) -> list[np.ndarray] | None:
    """`group`'s global arrays whole, on this host where `held`. One mesh's
    arrays are replicated by one computation (`replicated_whole`); a leaf on another sharding
    goes alone through `process_allgather`. A rank that holds nothing still
    completes the computation, which is a collective."""
    if _mesh(group[0]) is None:
        return [np.asarray(multihost_utils.process_allgather(group[0], tiled=True))]
    outputs = replicated_whole(group)
    if not held:
        jax.block_until_ready(outputs)
        return None
    whole = [output.addressable_data(0) for output in outputs]
    for value in whole:
        value.copy_to_host_async()
    return [np.asarray(value) for value in whole]


def pinned_get(leaves: list) -> list:
    """`leaves` read home in one transfer (`jax.device_get`), through pinned host memory (`pinned`)."""
    return jax.device_get(pinned(leaves))


def pinned(leaves: list) -> list:
    """`leaves` on their way home, each accelerator's array to its devices' pinned host memory where they all
    have it: a GH200 read pageable host memory back at 27 GB/s and pinned at 283 (a GH200 audit, 2026-11-02).
    One over several processes begins the copy of its own shards here. A host's own arrays, and those already
    pinned, as they are. Nothing waits for the copies."""
    staged = [index for index, leaf in enumerate(leaves) if _pinnable(leaf)]
    if staged:
        moved = jax.device_put([leaves[index] for index in staged],
                               [leaves[index].sharding.with_memory_kind("pinned_host") for index in staged])
        leaves = list(leaves)
        for index, leaf in zip(staged, moved, strict=True):
            leaves[index] = leaf
    for leaf in leaves:
        if isinstance(leaf, jax.Array) and not leaf.is_fully_addressable:
            leaf.copy_to_host_async()
    return leaves


def _pinnable(leaf) -> bool:
    """Whether `leaf` is an accelerator's array, all of it this process's, whose every device has pinned
    host memory to read it back through (`pinned_get`)."""
    if not isinstance(leaf, jax.Array) or not leaf.is_fully_addressable:
        return False
    if leaf.sharding.memory_kind == "pinned_host":
        return False
    return all(device.platform != "cpu"
               and "pinned_host" in {memory.kind for memory in device.addressable_memories()}
               for device in leaf.sharding.device_set)


@overload
def collective_host[T](value: T, *, phase: str, held_by: Literal["every"] = "every") -> T: ...
@overload
def collective_host[T](value: T, *, phase: str, held_by: Literal["first"]) -> T | None: ...
def collective_host[T](value: T, *, phase: str, held_by: Literal["every", "first"] = "every") -> T | None:
    """Materialize an evaluation tree on every rank with transfer consensus.

    All ranks must call this, even for entirely local trees. Every leaf is
    waited on first, so a computation that failed on a rank reports at the
    preflight rather than inside a gather collective. Ranks then agree the
    ordered global gather plan, and gather global leaves in groups
    (`GATHER_BYTES`), agreeing each group's outcome before the next starts.
    Local-only leaves may differ across ranks. A device failure inside an
    in-flight collective still needs runtime termination. With `held_by`
    "first" only process 0 copies the tree home and returns it; the others
    take part in every computation and agreement and return None.
    """
    held = held_by == "every" or jax.process_index() == 0
    leaves = []
    tree = None
    global_indices = []

    def preflight() -> list:
        nonlocal tree
        plan = []
        paths, tree = jax.tree_util.tree_flatten_with_path(value)
        local = []
        for path, leaf in paths:
            # A rank that copies nothing home would otherwise meet a deleted
            # leaf only as the runtime's error from waiting on it.
            if isinstance(leaf, jax.Array) and leaf.is_deleted():
                raise RuntimeError(f"{phase}: {jax.tree_util.keystr(path)} has been deleted")
            if isinstance(leaf, jax.Array) and not leaf.is_fully_addressable:
                global_indices.append(len(leaves))
                plan.append([jax.tree_util.keystr(path), list(leaf.shape), str(leaf.dtype),
                             str(leaf.sharding)])
            else:
                local.append(len(leaves))
            leaves.append(leaf)
        if held:
            # One read for every local leaf: their copies run together.
            for index, home in zip(local, pinned_get([leaves[index] for index in local]), strict=True):
                leaves[index] = np.asarray(home)
        jax.block_until_ready(leaves)
        return plan

    def gathered_home(_plan: list) -> T:
        for group in gather_groups([leaves[index] for index in global_indices]):
            indices = [global_indices[position] for position in group]
            error = None
            try:
                gathered = _gathered([leaves[index] for index in indices], held)
                if gathered is not None:
                    for index, whole in zip(indices, gathered, strict=True):
                        leaves[index] = whole
            except BaseException as failure:
                error = _unheard(failure)
            agree_process_phase(error, phase=f"{phase} transfer leaves {indices[0]}-{indices[-1]}")
        error = None
        materialized = value
        try:
            assert tree is not None
            if held:
                materialized = jax.tree.unflatten(tree, leaves)
        except BaseException as failure:
            error = _unheard(failure)
        agree_process_phase(error, phase=f"{phase} tree reconstruction")
        return materialized

    # The rank's own preflight alone lets interrupts in, its outcome the plan's agreement: one landing past
    # the vote lands once every rank has read what it agreed to (the review of row 20985's head).
    materialized = admitting_same(f"{phase} global array gather plan", preflight, gathered_home)
    return materialized if held else None


_READS_HOME: contextvars.ContextVar[str | None] = contextvars.ContextVar("reads_home", default=None)
"""The phase of the scope `read_home` reads a pool's arrays home in (`reading_home`), None outside one."""

_WRITES_WEIGHTS: contextvars.ContextVar[bool] = contextvars.ContextVar("writes_weights", default=True)
"""Whether a weights writer in this scope writes what it reads (`reading_home`, `writes_weights`)."""


@contextlib.contextmanager
def reading_home(phase: str, *, writes: bool = True) -> Iterator[None]:
    """A scope in which `read_home` reads an array spanning the pool's processes home by a collective
    (`collective_host`), every process of the pool reading the same arrays in the same order: each
    process running the same writer over the same tree (`dew.interop.saved_sources.export_run`), a
    writer that reads one tensor at a time then holds one on every host, not the whole tree. Without
    `writes`, a weights writer reads every tensor as it would and writes none of them
    (`writes_weights`), as a pool's processes beside the one that publishes do.

    A process that fails inside the scope publishes its failure (`publish_failure`), which ends the
    pool within `FAILURE_GRACE_SECONDS`: the others may be waiting on it in a read it will not join."""
    with scoped(_READS_HOME, phase), scoped(_WRITES_WEIGHTS, writes):
        try:
            yield
        except BaseException as failure:
            # One a round carried already ends every process that took it there: published again, it would
            # end a pool whose processes all caught it.
            if jax.process_count() > 1 and not _heard(failure):
                publish_failure(failure, f"phase {phase}")
            raise


def writes_weights() -> bool:
    """Whether a weights writer writes the tensors it reads here (`reading_home`), as it does outside one."""
    return _WRITES_WEIGHTS.get()


def read_home(value) -> np.ndarray:
    """`value` on this host: an array spanning other processes' devices read home by the pool together
    inside `reading_home`, and any other as it is (`np.asarray`), which refuses such an array outside
    one rather than wait on processes that are not reading it. Inside one, an array this process lacks
    some of whose devices span only part of the pool is refused here (published as the pool's failure)
    rather than wait on a read its holders never join: they hold it whole and read it as it is, as every
    process does its own copy on its own devices, which no process can tell from such an array's."""
    phase = _READS_HOME.get()
    if phase is not None and isinstance(value, jax.Array) and not value.is_fully_addressable:
        if spans_part_of_pool(value.sharding.device_set):
            raise ValueError(f"{phase} reads an array on a mesh of some of the pool's processes: place it "
                             "on a mesh of all of them before the pool reads it")
        return np.asarray(collective_host(value, phase=phase))
    return np.asarray(value)


def agreed_reading[T](operation: Callable[[], T]) -> T:
    """`operation` agreed by the pool (`agreed`) inside `reading_home`, whose every process runs the same
    writer, so a writer that commits what it wrote (a release exchanged into place) hears of a process that
    refused its share before it does; a plain call outside one."""
    phase = _READS_HOME.get()
    return operation() if phase is None else agreed(f"{phase}'s writes", operation)


def writes_together[T](operation: Callable[[], T]) -> T:
    """`operation()`, a write of several rounds (`agreed_reading`): inside `reading_home` one the pool does
    `together`, and outside one, where nothing agrees them, this process's own, held to its end."""
    phase = _READS_HOME.get()
    if phase is not None:
        return together(f"{phase}'s writes", operation)
    with interrupts_held():
        return operation()
