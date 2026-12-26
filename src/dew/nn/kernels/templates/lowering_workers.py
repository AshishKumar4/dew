"""Certification's Mosaic GPU lowerings made by processes of their own beside this one (`shipped`).

A cold step's certification lowers each launch's Mosaic GPU kernels in Python (Pallas's lowering to Mosaic
GPU, its layout inference and its dialect lowering) on threads sharing one interpreter lock with its trace:
57 s of a cold sm103 hybrid step's 171 s, which its trace waited 23 s on as it settled. A block certifying
`STARTING` launches or more makes this process's lowering workers (`_Workers`, at most as many as its share
of its host compiles programs at once and holds in memory, started as launches find none idle): processes
started afresh, never forked (this process may hold CUDA), on the CPU (`JAX_PLATFORMS=cpu`, no GPU
visible), each lowering the launches it is sent (`Recipe`: the launch, the GPU and placement it is
certified at, the states its trace reads, and what its lowering reads of this process) over compile-only
devices standing for that GPU (`Placement.mesh`), and sending back the lowerings JAX's provider was handed
(`kept_lowerings.Made`), which this process's provider holds as it receives them
(`kept_lowerings.received`): its certification of the launch then reads each (`awaited`), and compiles them
here as before. A worker's lowering is read only under the full key this process asks it by
(`kept_lowerings.Keyed`): one of another key costs a lowering here and is told with the parts the
two keys differ in (`kept_lowerings.SHIPPED`), never read. A launch no worker can rebuild (a hook closing
over a function of its own, which pickle carries by name only) is lowered here as before, and told
(`tally`)."""

import atexit
import collections
import contextlib
import contextvars
import dataclasses
import importlib
import logging
import pickle
import queue
import sys
import threading
import time
import traceback
import types
from collections.abc import Callable, Hashable, Iterator, Sequence
from concurrent.futures import Future
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np
from jax._src.core import ManualAxisType

from dew import _cache, _isolated, _pool, _records
from dew.nn.kernels import generation
from dew.nn.kernels.templates import compiling, kept_lowerings
from dew.telemetry.records import traceback_text

if TYPE_CHECKING:
    import tokamax
    from jax.experimental.mosaic.gpu.lowering_inputs import LoweringInputs

    from dew.nn.kernels.targets import GpuTarget

_log = logging.getLogger(__name__)

STARTING = 4
"""The launches a certifying block asks for before this process starts its lowering workers: fewer are lowered
here (a unit's single launch and its gradient), where a worker's start, its imports of JAX and Dew (about
2 s), costs about what lowering two or three of them here does."""

_EVENTS = "/dew/mosaic_gpu/workers/"
"""The prefix of the events this module records in JAX's monitoring, each a count `tally` holds too: `shipped`
(a launch sent to a worker), `unshipped` (one no worker can rebuild, lowered here), `lowered` (a lowering a
worker made, received), `read` (one it read, made before or kept by another process), `unkeyed` (one it keyed
none of), `left out` (a state no pickle carries) and `failed` (a launch a worker raised on or was lost
lowering, lowered here)."""

_ON_THE_CPU = {"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""}
"""A worker's environment over this process's: on the CPU, no GPU visible, so it opens none of this process's
GPUs nor memory on them."""

_BACKENDS = frozenset({"jax_platforms", "jax_platform_name"})
"""JAX's settings that choose a process's backends, which a worker takes from its own environment
(`_ON_THE_CPU`), never from its parent's states (`_recipe`): a CUDA host's parent, its platforms unset, had
its worker's first launch open a CUDA backend its hidden GPUs refuse ("No visible GPU devices")."""

_PACKAGES = frozenset({"dew", "jax", "jaxlib", "flax", "tokamax", "qwix"})
"""The packages whose context variables a recipe carries, by their module and name (`_variable_names`): the
libraries a trace of Dew's reads states of. A variable of another's (a user's own module, a `__main__`) is
left out: a worker imports no module but these and the ones their values name."""


class Certifying(NamedTuple):
    """Where a launch's call was taken, as its certification lowers it (`report._certifying_placement`,
    `report.lowered_launch`): the mesh its operands are placed on, the axes its call holds manual, whether its
    call's trace held the mesh as JAX's concrete one (which its kernels' names state), and whether its map
    checked variance (`check_vma`, which its operands' and kernels' types read)."""

    mesh: jax.sharding.Mesh
    manual: frozenset
    concrete: bool
    checked: bool


@dataclasses.dataclass(frozen=True)
class Placement:
    """The devices a launch is certified on (`Certifying`) as a worker stands for them: the generation, kind
    and multiprocessors of their GPU, which its kernels' abstract devices state, the mesh's device ids, shape,
    axes and their types, the axes its call holds manual, whether its call held the mesh as JAX's concrete
    one, and whether its map checked variance."""

    generation: str
    device_kind: str
    multiprocessors: int | None
    ids: tuple[int, ...]
    shape: tuple[int, ...]
    axis_names: tuple[str, ...]
    axis_types: tuple
    manual: frozenset[str]
    concrete: bool
    checked: bool

    @classmethod
    def of(cls, placement: Certifying) -> "Placement":
        mesh = placement.mesh
        device = mesh.devices.flat[0]
        return cls(generation._generation(device), device.device_kind, generation._multiprocessors(device),
                   tuple(int(at) for at in mesh.device_ids.flat), tuple(mesh.devices.shape),
                   tuple(mesh.axis_names), tuple(mesh.axis_types), frozenset(placement.manual),
                   placement.concrete, placement.checked)

    @classmethod
    def mapped(cls, device, held: jax.sharding.AbstractMesh, checked: bool) -> "Placement":
        """A map's placement on `device`'s GPU or TPU where it was staged on no concrete mesh (`jax.shard_map`
        under a compile point with no `jax.set_mesh` around it, `report._certifying_placement`): its
        abstract mesh `held`'s axes and sizes, each of its own type but those it holds manual, which the
        call's map makes so, over compile-only devices of `device`'s kind and multiprocessors (`mesh`)."""
        manual = jax.sharding.AxisType.Manual
        return cls(generation._generation(device), device.device_kind, generation._multiprocessors(device),
                   tuple(range(held.size)), tuple(held.axis_sizes), tuple(held.axis_names),
                   tuple(jax.sharding.AxisType.Auto if kind == manual else kind for kind in held.axis_types),
                   frozenset(held.manual_axes), concrete=False, checked=checked)

    def certifying(self) -> Certifying:
        """Where its parent certified the launch, on its compile-only mesh (`mesh`)."""
        return Certifying(self.mesh(), self.manual, self.concrete, self.checked)

    def mesh(self) -> jax.sharding.Mesh:
        """Its mesh over compile-only devices of its generation, each by its own device id: a GPU's
        (`generation.compile_only_gpus`), or a TPU's, the chips in turn of the smallest topology of its
        generation holding them all (`generation.tpu_topology`, `compile_only_tpus`), which no CUDA target
        states the facts of."""
        count = max(self.ids) + 1
        if generation.gpu_target(self.generation).compile_topology is None:
            devices = {device.id: device for device in generation.compile_only_gpus(
                self.generation, count, multiprocessors=self.multiprocessors, device_kind=self.device_kind)}
        else:
            devices = dict(enumerate(generation.compile_only_tpus(generation.tpu_topology(self.generation,
                                                                                         count))))
        return jax.sharding.Mesh(np.array([devices[at] for at in self.ids]).reshape(self.shape),
                                 self.axis_names, axis_types=self.axis_types)


@dataclasses.dataclass(frozen=True)
class _Array:
    """An array operand of a launch as its recipe carries it, by its shape, its dtype's name, its manual
    axis type in its call's map (the axes it varies over, reduced or unreduced along), whether its type is
    `weak` and whether it is settled (`derivatives.settled`): a lowering reads no traced operand's
    values (`tuning.KernelOp.lowering`), but a kernel's name reads each of these (`tuning.lowered_once`)."""

    shape: tuple[int, ...]
    dtype: str
    manual: ManualAxisType
    weak: bool = False
    settled: bool = False

    @classmethod
    def of(cls, leaf, *, settled: bool) -> "_Array":
        typed = jax.typeof(leaf)
        return cls(tuple(leaf.shape), str(leaf.dtype), typed.mat, typed.weak_type, settled)

    def spec(self, held: jax.sharding.AbstractMesh) -> jax.ShapeDtypeStruct:
        """Its type as the worker's launch takes it, typed as its parent's was on its call's map's mesh
        `held` (`programs.manual_spec`)."""
        from dew.nn.programs import manual_spec

        return manual_spec(self.shape, jax.numpy.dtype(self.dtype), self.manual, held, weak_type=self.weak)


@dataclasses.dataclass(frozen=True)
class Recipe:
    """A launch as a worker lowers it (`report.lowered_launch`): its op, its arguments (each traced array as
    `_Array` states it, a host constant itself), its config and mode, the GPU it is certified for and where
    (`Placement`), the states its trace reads (`_cache.trace_states`, each JAX setting by name and each of
    Dew's contexts by its place, Flax's logical axis rules, and each context variable of `_PACKAGES` by its
    module and name, each value pickled apart, so one no pickle carries is left out alone), what its lowering
    reads of this process (`lowering_inputs`, but the mesh, its worker's own), and the directory this process
    keeps lowerings in, which the worker reads (None where it keeps none)."""

    op: "tokamax.Op"
    arguments: dict
    config: Hashable
    reverse: bool
    target: "GpuTarget"
    placement: Placement
    states: tuple[tuple[str, str | int, bytes], ...]
    variables: tuple[tuple[str, str, bytes], ...]
    axes: Sequence
    inputs: dict | None
    directory: str | None


@dataclasses.dataclass(frozen=True)
class _Taken:
    """A launch as it is shipped, read on the thread that certifies it: its states as they stand there, which
    a worker's thread names and pickles (`_recipe`), so the trace shipping it spends neither, and which of
    its arguments' leaves an engine states settled there (`settled`, their places), which no other thread
    reads."""

    op: "tokamax.Op"
    arguments: "tokamax.BoundArguments"
    config: Hashable
    reverse: bool
    target: "GpuTarget"
    placement: Certifying
    states: tuple
    context: contextvars.Context
    axes: Sequence
    inputs: "LoweringInputs | None"
    settled: tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True)
class Lowered:
    """What a worker made of a recipe: each lowering it made (`made`), the parts of the keys of those it read
    (`read`, by kernel name), the seconds it took, and the error it raised, if any."""

    made: tuple[kept_lowerings.Made, ...]
    read: dict[str, dict[str, str]]
    seconds: float
    error: str | None = None
    taken: tuple[str, ...] = ()
    """The keys of the kernels it read where its parent's directory held them (`read`'s)."""
    unkeyed: tuple[str, ...] = ()
    """The kernels it lowered keying none (`PallasLowerings.keyed`'s None), lowered here again."""
    notes: tuple[str, ...] = ()
    """Where it keyed one none, what its keying logged (`_NOTED`), which tells why."""
    peak: int = 0
    """The most bytes its worker held so far (its resident set's peak), which sizes the workers a host starts
    (`WORKER_BYTES`)."""

    @property
    def parts(self) -> dict[str, dict[str, str]]:
        """The parts of the key of each kernel it lowered or read, by name (`kept_lowerings.SHIPPED`)."""
        return {**self.read, **{each.name: each.parts for each in self.made}}


class NotLowered(Exception):
    """A shipped launch no worker lowered: its recipe pickles not, its worker raised on it or was lost."""


_TALLY: collections.Counter[str] = collections.Counter()
_TALLY_LOCK = threading.Lock()


def _told(what: str, count: int = 1) -> None:
    jax.monitoring.record_event(_EVENTS + what)
    with _TALLY_LOCK:
        _TALLY[what] += count


def tally() -> dict[str, int]:
    """This process's count of each `_EVENTS` outcome so far, and the most bytes a worker held (`peak`)."""
    with _TALLY_LOCK:
        return dict(_TALLY)


def shipped(op, arguments, config: Hashable, reverse: bool, target,
            placement: Certifying, asked: int) -> Future | None:
    """Send the launch certification asks for (`report.certified`), of the `arguments` this process lowers it
    of, to this process's lowering workers, the `asked`th of its block, started here at a block's
    `STARTING`th: the future of what a worker made of it (`Lowered`), which its certification waits on as it
    lowers it (`awaited`); None where it is lowered here alone (a block's first launches, before any worker
    started; a process whose every worker ended)."""
    from flax import linen as nn
    from jax._src.pallas.mosaic_gpu import lowering

    from dew.nn import derivatives

    workers = _workers(asked)
    if workers is None:
        return None
    taken = _Taken(op, arguments, config, reverse, target, placement, _cache.trace_states(),
                   contextvars.copy_context(), nn.get_logical_axis_rules(),
                   lowering.lowering_inputs(placement[0]),
                   derivatives.settled_places(jax.tree.leaves(dict(arguments.arguments))))
    future: Future = Future()
    future.set_running_or_notify_cancel()
    workers.offer(taken, future)
    _told("shipped")
    return future


@contextlib.contextmanager
def awaited(shipped: Future | None) -> Iterator[None]:
    """Within the block, which lowers a launch shipped (`shipped`), its worker's lowerings held: waited for,
    each kernel it lowered then read here, one asked by another key told (`kept_lowerings.SHIPPED`). A launch
    no worker lowered (`NotLowered`) is lowered here, told as its worker's thread told it."""
    parts = None
    if shipped is not None:
        try:
            parts = shipped.result().parts
        except NotLowered as unlowered:
            _log.debug("a shipped launch is lowered here: %s", str(unlowered))
    with contextlib.nullcontext() if parts is None else _records.scoped(kept_lowerings.SHIPPED, parts):
        yield


_POOL: list["_Workers"] = []
_POOL_LOCK = threading.Lock()


def _workers(asked: int) -> "_Workers | None":
    """This process's lowering workers, made at a block's `STARTING`th launch; None before, or once every
    worker it started has ended (`_Workers.ended`)."""
    with _POOL_LOCK:
        if not _POOL and asked >= STARTING:
            _POOL.append(_Workers(_most()))
        return _POOL[0] if _POOL and not _POOL[0].ended else None


WORKER_BYTES = 3 << 29
"""The bytes a lowering worker is sized as holding, 1.5 GiB: JAX's and Dew's imports and a launch's lowering
(a cold sm103 hybrid step's workers peaked at 1.05 GB, `Lowered.peak`), so the workers a process starts fit
the memory its share of its host leaves."""


def _most() -> int:
    """The most workers this process starts: as many programs as its share of its host compiles at once
    (`compiling.compile_threads` over the CPUs its share holds) and its share of the host's memory holds
    (`WORKER_BYTES` each), its CPUs and memory each a share of the host's among its pool's processes there
    (`dew._pool.host_resources`), so a host's eight processes start no more than one would."""
    cpus, memory = _pool.host_resources()
    return max(1, min(compiling.compile_threads(allowed=cpus), memory // WORKER_BYTES))


class _Workers:
    """This process's lowering workers, at most `most` of them, each started as a launch shipped finds none
    idle (`offer`), so a block lowering one launch at a time holds one worker, not its host's share: a
    process of its own (`dew._isolated.Isolated`, a fresh interpreter, never forked: this process may hold
    CUDA) and a thread of this one sending it the launches shipped (`jobs`), one at a time, and receiving
    what it made (`lowered_by_worker`), which this process's provider holds (`kept_lowerings.received`);
    ended at `dew.release` and at exit, made again at a later block's `STARTING`th launch."""

    def __init__(self, most: int, started: Callable[[], _isolated.Isolated | None] | None = None) -> None:
        from dew.nn.kernels import options

        self.most = most
        # What starts a worker, None where none starts (`_started`, a process of its own).
        self.started = _started if started is None else started
        self.jobs: queue.SimpleQueue[tuple[_Taken, Future] | None] = queue.SimpleQueue()
        # Each thread serving launches and the worker it sends them to now: a lost worker's replacement in its
        # place (`_replaced`), a retired thread's none (`_retired`).
        self.workers: dict[threading.Thread, _isolated.Isolated] = {}
        self.idle = self.serving = 0
        self.ended = False
        self.lock = threading.Lock()
        options.held_until_release(self)
        atexit.register(self.released)

    def offer(self, taken: _Taken, future: Future) -> None:
        """Queue `taken` for the next idle worker, starting one where none is and fewer than `most` are; one
        offered as the workers end (`released`, `_ended`) lowered here, its future resolved at once."""
        with self.lock:
            if self.ended:
                future.set_exception(NotLowered("its process's lowering workers ended"))
                return
            if not self.idle and len(self.workers) < self.most and (worker := self.started()) is not None:
                self.serving += 1
                thread = threading.Thread(target=self._served, args=(worker,),
                                          name=f"dew-lowering-{len(self.workers) + 1}", daemon=True)
                self.workers[thread] = worker
                thread.start()
            if not self.serving:
                # No worker serves it (none starts): lowered here, never queued for none to take.
                future.set_exception(NotLowered("no lowering worker starts"))
                return
            # Queued under the lock its end takes: none queued past the workers' last.
            self.jobs.put((taken, future))

    def _served(self, worker: _isolated.Isolated) -> None:
        """Send `worker` each launch shipped, one at a time, until the workers end: every future resolved, a
        launch it lowered not lowered here. A worker found ended (killed or crashed, while it lowered or
        idle: `IsolatedFailure`) is sent nothing more; one that lowered launches before is replaced by a new
        one (`_replaced`), none once the workers end. Its thread ends where none replaces it, and however it
        ends, its worker ended and it counted no more (`_retired`)."""
        served, held, failed = 0, worker, None
        try:
            while (job := self._next()) is not None:
                taken, future = job
                try:
                    lowered = _sent(held, taken)
                except _isolated.IsolatedFailure as ended:
                    _told("failed")
                    _log.warning("a Mosaic GPU lowering worker ended: %s", str(ended))
                    future.set_exception(NotLowered(f"its worker ended: {ended}"))
                    lost, held = held, None
                    lost.__exit__(RuntimeError, None, None)
                    if not served or (held := self._replaced()) is None:
                        return
                    served = 0
                    continue
                except NotLowered as unlowered:
                    future.set_exception(unlowered)
                    continue
                except Exception as error:  # Its launch lowered here, its error told: the next one sent.
                    _told("failed")
                    _log.warning("a %s launch is lowered here: shipping it raised\n%s",
                                 type(taken.op).__name__, traceback_text(error))
                    future.set_exception(NotLowered(f"shipping it raised {error!r}"))
                    continue
                served += 1
                kept_lowerings.received(lowered.made, lowered.taken)
                _told("lowered", len(lowered.made))
                if lowered.read:
                    _told("read", len(lowered.read))
                future.set_result(lowered)
        except BaseException as error:
            failed = type(error)
            raise
        finally:
            if held is not None:
                held.__exit__(failed, None, None)
            self._retired()

    def _replaced(self) -> _isolated.Isolated | None:
        """A new worker in the place of the one this thread served, which ended; None where the workers end
        (`released`, before it starts or while it does) or none starts."""
        with self.lock:
            if self.ended:
                return None
        if (worker := self.started()) is None:
            return None
        with self.lock:
            if not self.ended:
                self.workers[threading.current_thread()] = worker
                return worker
        worker.__exit__(None, None, None)
        return None

    def _retired(self) -> None:
        """This thread and its worker counted no more, so a launch offered later may start another in their
        place (`offer`) and ending the workers finds none to kill (`released`); past the last, the workers
        have ended (`_ended`)."""
        with self.lock:
            self.workers.pop(threading.current_thread(), None)
        self._ended()

    def _next(self) -> tuple[_Taken, Future] | None:
        """The next launch a worker's thread sends, counted idle as it waits for one (`offer`)."""
        with self.lock:
            self.idle += 1
        try:
            return self.jobs.get()
        finally:
            with self.lock:
                self.idle -= 1

    def _ended(self) -> None:
        """One worker's thread ended: past the last, the workers have ended and every launch still queued is
        lowered here."""
        with self.lock:
            self.serving -= 1
            if self.serving:
                return
            self.ended = True
        # No launch is queued past `ended` (`offer`): those queued before are all there is to drain.
        while not self.jobs.empty():
            if (job := self.jobs.get_nowait()) is not None:
                job[1].set_exception(NotLowered("no lowering worker serves"))

    def released(self) -> None:
        """End every worker (`dew.release`, exit), each past the launch it lowers, within `_ENDING` seconds,
        one still lowering then killed: a later block's `STARTING`th launch starts them again."""
        with _POOL_LOCK:
            if self in _POOL:
                _POOL.remove(self)
        atexit.unregister(self.released)
        with self.lock:
            self.ended, threads = True, list(self.workers)
            for _ in threads:
                self.jobs.put(None)
        ending = time.monotonic() + _ENDING
        for thread in threads:
            thread.join(max(0.0, ending - time.monotonic()))
            if thread.is_alive():
                # The worker it serves now, none where it retired since.
                with self.lock:
                    worker = self.workers.get(thread)
                if worker is not None:
                    worker.kill()
                thread.join()


def _started() -> _isolated.Isolated | None:
    """A new lowering worker, None where its process cannot be started (told: its launches lowered here)."""
    try:
        return _isolated.Isolated(_ON_THE_CPU)
    except OSError as failed:
        _log.warning("a Mosaic GPU lowering worker cannot start: %s", str(failed))
        return None


_ENDING = 5.0
"""The seconds ending the workers (`_Workers.released`) waits for them to finish the launches they lower."""

_SAID: dict[str, bool] = {}
"""Each reason a launch was lowered here (`_sent`), told once at INFO, after at DEBUG."""


def _sent(worker: _isolated.Isolated, taken: _Taken) -> Lowered:
    """`taken` lowered by `worker` (`lowered_by_worker`): `NotLowered` where no pickle carries its recipe (a
    hook's closure, which pickle names only) or the worker raised on it; `IsolatedFailure` where its process
    ended before replying."""
    try:
        recipe = pickle.dumps(_recipe(taken))
    except (pickle.PicklingError, AttributeError, TypeError) as unpicklable:
        _told("unshipped")
        reason = f"a {type(taken.op).__name__} launch is lowered here, its recipe pickling not: {unpicklable}"
        with _TALLY_LOCK:
            said, _SAID[reason] = reason in _SAID, True
        _log.log(logging.DEBUG if said else logging.INFO, "%s", reason)
        raise NotLowered(reason) from unpicklable
    lowered: Lowered = worker.call(lowered_by_worker, recipe)
    with _TALLY_LOCK:
        _TALLY["peak"] = max(_TALLY["peak"], lowered.peak)
    if lowered.unkeyed:
        _told("unkeyed", len(lowered.unkeyed))
        _log.warning("a Mosaic GPU lowering worker keyed none of %s, lowered here; its keying logged:\n%s",
                     lowered.unkeyed, "\n".join(lowered.notes))
    if lowered.error is not None:
        _told("failed")
        _log.warning("a Mosaic GPU lowering worker raised lowering a %s launch, lowered here:\n%s",
                     type(taken.op).__name__, lowered.error)
        raise NotLowered(lowered.error)
    return lowered


def _recipe(taken: _Taken) -> Recipe:
    """`taken` as its worker lowers it, each state named and pickled apart; one no pickle carries left out,
    which costs its kernels' keys only (a lowering of another key is told, never read)."""
    from jax._src import config as jax_config

    from dew.nn.kernels import tuning

    placement = Placement.of(taken.placement)
    # The placement's own devices, by themselves: another client's device of the same id (a CPU's 0) is none.
    placed = frozenset(taken.placement[0].devices.flat)
    states: list = []
    dew = 0
    for state, value in taken.states:
        if isinstance(state, jax_config.State) and state.name in _BACKENDS:
            continue
        named = ("jax", state.name) if isinstance(state, jax_config.State) else ("dew", dew)
        dew += not isinstance(state, jax_config.State)
        _kept(states, named, value, placed)
    names = _variable_names()
    variables: list = []
    for variable, value in taken.context.items():
        if variable not in _cache.UNTRACED and (named := names.get(variable)) is not None:
            _kept(variables, named, value, placed)
    inputs = None if taken.inputs is None else {
        field.name: getattr(taken.inputs, field.name) for field in dataclasses.fields(taken.inputs)
        if field.name != "mesh"}
    # A host constant (a call's stated group sizes) ships as itself, which no array's type states.
    leaves, structure = jax.tree.flatten(dict(taken.arguments.arguments))
    arguments = jax.tree.unflatten(structure, [
        _Array.of(leaf, settled=place in taken.settled) if tuning.traced_operand(leaf) else leaf
        for place, leaf in enumerate(leaves)])
    return Recipe(taken.op, arguments, taken.config, taken.reverse, taken.target, placement, tuple(states),
                  tuple(variables), taken.axes, inputs, kept_lowerings.installed_directory())


class _Unpicklable(Exception):
    """A state of a shipped launch no pickle carries (a device, a lock, a function of its own)."""


def _pickled(value, named: tuple) -> bytes:
    """`value`, the state `named`, pickled; `_Unpicklable` where no pickle carries it."""
    try:
        return pickle.dumps(value)
    except (pickle.PicklingError, AttributeError, TypeError) as unpicklable:
        raise _Unpicklable(f"{named}: {unpicklable}") from unpicklable


@dataclasses.dataclass(frozen=True)
class _Placed:
    """A device a launch's state holds (the device it certifies on, `refusals.certifying`) as its recipe
    carries it, which no pickle does: by its id among its placement's devices, its worker's compile-only
    device of that id in its place (`_unplaced`)."""

    id: int


def _kept(held: list, named: tuple, value, placed: frozenset) -> None:
    """`value` pickled into `held` beside its name, one of the launch's placement's own devices (`placed`)
    by its id (`_Placed`), or left out, told (`left out`): a state its kernels' keys read then keys them apart
    from this process's, which reads none of them (`kept_lowerings.SHIPPED`)."""
    if isinstance(value, jax.Device) and value in placed:
        value = _Placed(value.id)
    try:
        held.append((*named, _pickled(value, named)))
    except _Unpicklable as left:
        _told("left out")
        _log.debug("a shipped launch's state is left out: %s", str(left))


_NAMED: dict[contextvars.ContextVar, tuple[str, str]] = {}
_NAMED_LOCK = threading.Lock()
_SCANNED: list[int] = [0]


def _variable_names() -> dict[contextvars.ContextVar, tuple[str, str]]:
    """Each context variable a module of `_PACKAGES` holds, by its module and name, which a worker reads it
    by (`_variable`): read again as modules load."""
    with _NAMED_LOCK:
        modules = dict(sys.modules)
        if len(modules) != _SCANNED[0]:
            for name, module in modules.items():
                if not isinstance(module, types.ModuleType) or name.partition(".")[0] not in _PACKAGES:
                    continue
                for attribute, value in list(vars(module).items()):
                    if isinstance(value, contextvars.ContextVar):
                        _NAMED.setdefault(value, (name, attribute))
            _SCANNED[0] = len(modules)
        return _NAMED


def lowered_by_worker(sent: bytes) -> Lowered:
    """A lowering worker's lowering of the recipe its parent sent (`_Workers`, through
    `dew._isolated.Isolated.call`): what it made, or the error it raised, its traceback whole, which its
    parent tells and lowers the launch itself on."""
    from dew.nn.kernels.options import pallas_backends_imported

    began = time.perf_counter()
    try:
        pallas_backends_imported()
        return _lowered(pickle.loads(sent), began)
    except Exception as failed:  # Its parent lowers it and tells why: the worker serves the launches after.
        return Lowered((), {}, time.perf_counter() - began, error="".join(traceback.format_exception(failed)))


def _lowered(recipe: Recipe, began: float) -> Lowered:
    """`recipe`'s launch lowered under its states over its placement's compile-only devices: each lowering
    JAX's provider was handed, the parts of the keys of those it read, and those it keyed none of, with what
    its keying logged (`_NOTED`)."""
    # A worker's own peak memory as its system reports it, read where workers start (POSIX's `resource`;
    # Windows has none, and an import of Dew's kernels there reaches this module).
    import resource

    import tokamax
    from flax import linen as nn

    from dew.nn import derivatives
    from dew.nn.kernels.templates import launch_names, report

    placed = recipe.placement.certifying()
    mesh = placed.mesh
    held = mesh.abstract_mesh.update_axis_types(dict.fromkeys(recipe.placement.manual,
                                                              jax.sharding.AxisType.Manual))
    settled: list[jax.ShapeDtypeStruct] = []

    def operand(leaf):
        if not isinstance(leaf, _Array):
            return leaf
        spec = leaf.spec(held)
        if leaf.settled:
            settled.append(spec)
        return spec

    arguments = tokamax.BoundArguments(recipe.op, jax.tree.map(operand, recipe.arguments))
    provider = _Making(recipe.directory, launch_names.kernel_identity)

    devices = {device.id: device for device in mesh.devices.flat}

    def lower() -> None:
        for module, attribute, held in recipe.variables:
            _variable(module, attribute).set(_unplaced(pickle.loads(held), devices))
        states = _states()
        with contextlib.ExitStack() as stack:
            stack.enter_context(nn.logical_axis_rules(recipe.axes))
            for kind, name, held in recipe.states:
                stack.enter_context(states[kind, name](_unplaced(pickle.loads(held), devices)))
            # The recipe's target in its parent's modes (a compile ahead's, portable), its assumption kept
            # where it holds it; with none, assumed: a worker's own devices are its CPU's (`_ON_THE_CPU`),
            # never read for the target its parent lowered for.
            restored = generation.assumption()
            stack.enter_context(generation.assumed(recipe.target) if restored is None
                                else generation.as_target(recipe.target))
            stack.enter_context(derivatives.settled(*settled))
            report.lowered_launch(recipe.op, arguments, recipe.config, placed, recipe.reverse,
                                  _facts(recipe.inputs, mesh))

    noted = _Noted()
    # Held past the trace's install of this process's own store at its first kernel (`mosaic.kernel`).
    with noted.held(), kept_lowerings.holding(provider):
        contextvars.copy_context().run(lower)
    return Lowered(tuple(provider.made), provider.read, time.perf_counter() - began,
                   taken=tuple(provider.taken), unkeyed=tuple(provider.unkeyed),
                   notes=tuple(noted.lines) if provider.unkeyed else (),
                   peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10)


_NOTED = ("dew.kernels", "dew.nn.kernels.options", "dew.nn.kernels.templates.kernel_names",
          "dew.nn.kernels.templates.kept_lowerings", "dew.nn.kernels.templates.report")
"""The loggers whose debug records tell why a worker keyed a lowering none (a selector state no price states,
a kernel named twice, a value of no exact form), which a worker sends its parent where it keyed one none."""


class _Noted(logging.Handler):
    """The last `_NOTES` records of `_NOTED`'s loggers within a launch's lowering (`held`)."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: collections.deque[str] = collections.deque(maxlen=_NOTES)

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(f"{record.name}: {record.getMessage()}"[:2000])

    @contextlib.contextmanager
    def held(self) -> Iterator[None]:
        loggers = [logging.getLogger(name) for name in _NOTED]
        levels = [logger.level for logger in loggers]
        for logger in loggers:
            logger.addHandler(self)
            logger.setLevel(logging.DEBUG)
        try:
            yield
        finally:
            for logger, level in zip(loggers, levels, strict=True):
                logger.removeHandler(self)
                logger.setLevel(level)


_NOTES = 40


@contextlib.contextmanager
def _facts(inputs: dict | None, mesh: jax.sharding.Mesh) -> Iterator[None]:
    """Within the block, a lowering reads its parent's facts (`Recipe.inputs`) of its process: past its trace,
    which reads none of them and keys its kernels as its parent's does. Its shared memory's bound as the
    request's key reads it too (`lowering.lowering_inputs` reads Mosaic GPU's bound, not `using`'s). Its
    inputs no price states (`_cache.outside_pricing`): a request's key reads them as their own parts, and a
    kernel named within them was keyed none."""
    from jax.experimental.mosaic.gpu import core as mgpu_core, lowering_inputs

    if inputs is None:
        yield
        return
    _cache.outside_pricing(lowering_inputs._current)
    with (lowering_inputs.using(lowering_inputs.LoweringInputs(**inputs, mesh=mesh)),
          mgpu_core.artificial_shared_memory_limit(inputs["smem_size_bound"])):
        yield


def _unplaced(value, devices: dict):
    """`value` as its recipe held it, a device its placement's by id (`_Placed`) the worker's of that id."""
    return devices[value.id] if isinstance(value, _Placed) else value


def _variable(module: str, attribute: str) -> contextvars.ContextVar:
    return vars(importlib.import_module(module))[attribute]


def _states() -> dict[tuple[str, str | int], Callable[..., contextlib.AbstractContextManager]]:
    """This process's trace states (`_cache.trace_states`) by the names a recipe gives them (`_recipe`), each
    entering its value."""
    from jax._src import config as jax_config

    found: dict[tuple[str, str | int], Callable[..., contextlib.AbstractContextManager]] = {}
    dew = 0
    for state, _ in _cache.trace_states():
        if isinstance(state, jax_config.State):
            found["jax", state.name] = state
        else:
            found["dew", dew] = state
            dew += 1
    return found


class _Making(kept_lowerings.PallasLowerings):
    """A worker's provider: its parent's directory read, each lowering it makes held and sent back
    (`made`), none written (its parent keeps what it receives), and the parts of the key of each it reads
    (`read`), which its parent holds already."""

    def __init__(self, directory: str | None, identity) -> None:
        super().__init__(directory, identity)
        self.made: list[kept_lowerings.Made] = []
        self.read: dict[str, dict[str, str]] = {}
        self.taken: list[str] = []
        self.unkeyed: list[str] = []

    def lookup(self, request) -> bytes | None:
        keyed = self.keyed(request)
        if keyed is None:
            self.unkeyed.append(request.name)
        artifact = self.looked(request, keyed)
        if artifact is not None and keyed is not None:
            self.read[request.name] = keyed.parts()
            self.taken.append(keyed.key)
        return artifact

    def store(self, request, artifact: bytes) -> None:
        if (keyed := self.keyed(request)) is None:
            return
        self._hold(keyed.key, artifact)
        self.made.append(kept_lowerings.Made(keyed.key, artifact, request.name, keyed.parts()))
