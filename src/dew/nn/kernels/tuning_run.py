"""An opt-in tuning run (`tune`): every distinct launch a lowering traces (`tuning.seen`), process 0 deciding
each one's config and the others taking it exactly, so every process compiles the same program. With
`measure`, on a GPU the process has to itself (`dew._cache.measures_picks`), every variant of a launch without
a pick compiles on a thread pool and runs alone, its device time read by CUPTI behind an eviction
(`dew.telemetry.benchmark.behind`); the fastest is kept, and a win over the derived config is a gap in the
derivation (`gaps`). Picks persist per GPU model, jaxlib and jax beside XLA's own
(`dew._cache.kernel_picks_path`), in Dew's own JSON (`tuning.encoded`, `tuning.decoded`). A launch reads them
within a run alone (`tuning.reading`); outside one, nothing here is loaded."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import time
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import filelock
import jax
import tokamax
from jax.extend.backend import get_default_device
from tokamax._src import config as tokamax_config

from dew import _cache, _coordination, _records
from dew._files import is_uri, write_atomically
from dew._records import JSON
from dew.nn import programs
from dew.nn.kernels import generation, targets, tuning, tuning_evidence
from dew.nn.kernels.options import UNGRAPHED_OPTIONS, owned_program
from dew.nn.kernels.templates import compiling, refusals
from dew.nn.kernels.templates.axes import whole
from dew.nn.kernels.tuning import (
    _TIMINGS,
    KernelOp,
    Observed,
    Placement,
    Seen,
    Timings,
    Unreadable,
    _field,
    _identity,
    _key,
    _launch_key,
    _LaunchKey,
    _live_bucket,
    _pairs,
    _pick,
    _Picks,
    decoded,
    encoded,
    reading,
    seen,
    shapes,
)

if TYPE_CHECKING:
    from dew.nn.kernels.templates import assembled

_log = logging.getLogger(__name__)


REPEATS = 5
"""The timed launches of each config."""


class Untunable(ValueError):
    """A tuning run (`tune`'s `measure`) of a step none of whose kernel launches is Dew's (`KernelOp`):
    its kernels are another library's, which keep their heuristic, so it could measure no configs."""

    def __init__(self, kernels: tuple[str, ...]):
        named = ", ".join(kernels[:4]) + (", ..." if len(kernels) > 4 else "")
        super().__init__(
            f"tune_kernels measures Dew's own kernel launches, and this step launches none: its kernels "
            f"({named}, each named by its compiler) are another library's, which keep their heuristic. Route "
            "its attention to Dew's template (dew.kernels.use(attention='template'), a run's "
            "diagnostics.kernels) to measure it, or run without tune_kernels.")
        self.kernels = kernels

    def __reduce__(self):
        return type(self), (self.kernels,)


def _launch_json(ba: tokamax.BoundArguments) -> dict[str, JSON]:
    """A launch as JSON: its op as its picks name it (`_identity`) and its arguments, a hook among them
    by what it computes (`KernelOp.identified`)."""
    op = ba.op
    hooks = op.HOOKS if isinstance(op, KernelOp) else ()
    return {"op": encoded(_identity(op)),
            "arguments": {name: encoded(op.identified(name, value) if isinstance(op, KernelOp)
                                        and name in hooks else value)
                          for name, value in ba.arguments.items()}}


def _launch(entry: object) -> tokamax.BoundArguments:
    """The launch `_launch_json` wrote; `Unreadable` where this checkout cannot rebuild it: its op's
    class or fields, or arguments that are not exactly its kernel's parameters."""
    if not isinstance(entry, dict) or not isinstance(entry.get("arguments"), dict):
        raise Unreadable(f"a stored launch is no mapping of an op and its arguments: {entry!r}")
    arguments = entry["arguments"]
    op = decoded(entry.get("op"))
    if not isinstance(op, tokamax.Op):
        raise Unreadable(f"a stored launch's op is no tokamax Op: {op!r}")
    ba = tokamax.BoundArguments(op, {name: decoded(value) for name, value in arguments.items()})
    if set(arguments) != set(ba.signature.parameters) - {"config"}:
        raise Unreadable(f"{type(op).__name__}'s stored arguments are not this checkout's: "
                         f"{sorted(arguments)}")
    return ba


def _timing_json(timing: tokamax.BenchmarkData) -> dict[str, JSON]:
    """Every field of one config's times as JSON, which `_timing` reads back."""
    return {"compile_time_ms": timing.compile_time_ms, "lower_time_ms": timing.lower_time_ms,
            "evaluation_times_ms": list(timing.evaluation_times_ms),
            "metadata": encoded(dict(timing.metadata)), "peak_memory_mb": timing.peak_memory_mb}


def _timing(fields: dict[str, JSON]) -> tokamax.BenchmarkData:
    """The times `_timing_json` wrote; `Unreadable` where a field is not its type."""
    metadata = decoded(fields["metadata"])
    if not isinstance(metadata, dict):
        raise Unreadable(f"a stored timing's metadata is no mapping: {metadata!r}")
    peak = fields["peak_memory_mb"]
    return tokamax.BenchmarkData(
        compile_time_ms=_field(_records.number, fields["compile_time_ms"], "compile_time_ms"),
        lower_time_ms=_field(_records.number, fields["lower_time_ms"], "lower_time_ms"),
        evaluation_times_ms=_field(_records.numbers, fields["evaluation_times_ms"], "evaluation_times_ms"),
        metadata=metadata,
        peak_memory_mb=None if peak is None else _field(_records.number, peak, "peak_memory_mb"))


_TIMING_FIELDS = frozenset(_timing_json(tokamax.BenchmarkData(
    compile_time_ms=0.0, lower_time_ms=0.0, evaluation_times_ms=(), metadata={}, peak_memory_mb=None)))
"""The fields of `tokamax.BenchmarkData` a launch's stored timings keep (`_timing_json`, `_timing`): every
field of the dependency's dataclass."""


if {field.name for field in dataclasses.fields(tokamax.BenchmarkData)} != _TIMING_FIELDS:
    raise ImportError(f"tokamax.BenchmarkData's fields are {dataclasses.fields(tokamax.BenchmarkData)}, and "
                      f"the stored timings keep {sorted(_TIMING_FIELDS)}")


def _timings_json(timings: Timings) -> list[JSON]:
    """The configs that ran and every field of their times, as JSON (`_timing_json`), which `_timings`
    reads back."""
    return [[encoded(config), _timing_json(timing)] for config, timing in timings._ran()]


def _timings(entries: JSON) -> Timings:
    """The timings `_timings_json` wrote (`_timing`); `Unreadable` where they are not."""
    measured = Timings()
    for config, fields in _pairs(entries):
        if not isinstance(fields, dict) or set(fields) != _TIMING_FIELDS:
            raise Unreadable(f"a stored timing is not this checkout's: {fields!r}")
        measured[config] = _timing(fields)
    return measured


def dumps_picks(device_kind: str, picks) -> str:
    """`picks`, `(launch, Timings)` pairs measured on GPUs of `device_kind`, as the JSON Dew stores
    them (`_read`): each launch with its derived config (`gaps`) and the configs that ran, in its jax's
    own file (`cache.kernel_picks_path`)."""
    return _picks_json(device_kind, [_entry(_described(ba), timings) for ba, timings in picks])


def _picks_json(device_kind: str, entries: list[dict[str, JSON]]) -> str:
    """A store's JSON of GPUs of `device_kind`, its `entries` each a launch's (`_entry`)."""
    return json.dumps({"device_kind": device_kind, "data": entries})


def _entry(description: dict[str, JSON], timings: Timings) -> dict[str, JSON]:
    """One described launch with all its successful measurements."""
    return {**description, "timings": _timings_json(timings)}


def _described(ba: tokamax.BoundArguments, admission: tuning_evidence.Admission | None = None
               ) -> dict[str, JSON]:
    """A launch as its stored entry states it, its timings aside: the launch and its derived config, its
    `admission`'s where its candidates were admitted (`Observed.admission`), else read at the placement its
    caller holds (`_placed_in`)."""
    if admission is not None:
        return {**_launch_json(ba), "derived": encoded(admission.derived)}
    config = ba.heuristics_config
    knobs = ba.op.tuning_config(config) if isinstance(ba.op, KernelOp) else config
    return {**_launch_json(ba), "derived": encoded(knobs)}


@dataclasses.dataclass(frozen=True)
class Gap:
    """A stored launch whose fastest config is not its derived one: a gap in the derivation, which a
    maintainer fixes for the whole family (kernel-templates.md §7). `derived_ms` is None where the derived
    config did not run."""

    kernel: str
    key: str
    derived: Hashable
    picked: Hashable
    derived_ms: float | None
    picked_ms: float

    @property
    def gain(self) -> float | None:
        """The derived config's time over the pick's."""
        return None if self.derived_ms is None else self.derived_ms / self.picked_ms


def gaps(device_kind: str) -> list[Gap]:
    """The launches stored for GPUs of `device_kind` under this jax whose derived config lost
    (`Gap`), each named once."""
    return _gaps(_read(_cache.kernel_picks_path(device_kind))[0])


def _gaps(stored: _Store) -> list[Gap]:
    found = []
    for launch, entry, timings in stored.values():
        if not timings or "derived" not in entry:
            continue
        try:
            derived = _key(decoded(entry["derived"]))
        except Unreadable:
            # A previous checkout's derivation may have retired while its measurements are still usable.
            continue
        fastest = timings.fastest_config
        if fastest != derived:
            time = timings.get(derived)
            key = str(dict(launch.autotuning_cache_key))
            found.append(Gap(type(launch.op).__name__, key, derived, fastest,
                             None if time is None else time.median_evaluation_time_ms,
                             timings[fastest].median_evaluation_time_ms))
    return found


def _mesh_kind(placed: Placement) -> str:
    """The GPU model a launch traced at `placed` keys its picks by, as tokamax reads a launch's cache: its
    abstract mesh's abstract device's, else the default device's; its concrete mesh states the GPU's facts
    alone (`Placement`)."""
    return (placed.abstract.abstract_device or get_default_device()).device_kind


@contextlib.contextmanager
def _placed_in(placed: Placement) -> Iterator[None]:
    """The placement `placed` in effect, whose GPU a launch traced at it was chosen for: its picks read, its
    space and derived config taken there (`Observed.placed`), its concrete mesh's devices' and assumed
    target's own facts among them (`generation.reassumed`: the target `assumed` held as it traced, whatever
    the caller assumes), entered from no mesh but its own (`programs.meshless`: the caller's may be of
    another size, which JAX refuses to swap for it, or a concrete one whose devices
    `generation.placed_device` would read first), then its abstract mesh (`jax.sharding.use_abstract_mesh`);
    an empty one no mesh at all (a launch traced under none, the default device's)."""
    concrete = None if placed.concrete.empty else placed.concrete
    with (programs.meshless(concrete), jax.sharding.use_abstract_mesh(placed.abstract),
          generation.reassumed(placed.assumption)):
        yield


def _resource_exhausted(payloads: Mapping[str, bytes]) -> bool:
    """Whether a config's compile failed for a block's shared memory past the GPU's own, as a config of a
    launch's space may on a GPU it was not declared for (XLA's refusal, its error's `payloads`:
    `report.shared_asked`). Its
    registers and threads past a block's are judged before it launches (`past_block`). Any other failure,
    device memory's included, is the kernel's or the tuner's, and propagates."""
    from dew.nn.kernels.templates.report import shared_asked

    return shared_asked(payloads) is not None


def past_block(binaries: Sequence[assembled.Binary], multiprocessor) -> list[str]:
    """Each of `binaries` whose block no `multiprocessor` launches: its threads past a block's, or its
    registers, in the allocator's steps, times its threads past a block's. The driver refuses such a
    launch (CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES), which XLA passes on as an internal error's text alone
    (`ToStatusSlow`, no payload), so a config whose kernel asks it is refused before it runs."""
    return [binary.kernel for binary in binaries if binary.threads and (
        binary.threads > multiprocessor.block_threads
        or whole(binary.registers, multiprocessor.register_step) * binary.threads
        > multiprocessor.block_registers)]


def materialized(op: KernelOp, ba: tokamax.BoundArguments):
    """The arrays the tuner times `ba` on, `op.operands` of its `ShapeDtypeStruct` arguments, and
    `fill(arrays) -> (args, kwargs)`, its arguments with those arrays (or traced ones) in their places."""
    def described(leaf) -> bool:
        return isinstance(leaf, jax.ShapeDtypeStruct)

    shapes, fill = programs.holes((ba.args, ba.kwargs), described, is_leaf=described)
    return op.operands(shapes, 0), fill


def _candidates(op: KernelOp, ba: tokamax.BoundArguments) -> list[Hashable]:
    """The configs of `ba`'s launch (at its key's shapes) the tuner times (`_measured`): each of the op's
    space the call takes (`KernelOp.pinnable`: one it refuses, measured, raises `Unpinnable`) and the GPU's
    assembler does not refuse alone, as a derivation certifies a config (`report.certified`: it spills, or
    serializes its warpgroup MMAs). A config certification cannot compile alone stays for its own compile."""
    return list(_candidate_compiles(op, ba, (), lambda _: True))


def _timeable(op: KernelOp, ba: tokamax.BoundArguments, config: Hashable) -> bool:
    """Whether the tuner may time `config` for `ba`'s launch (`_candidates`): the launch takes it as a pin
    (`KernelOp.pinnable`), and the GPU's assembler does not refuse it alone (`report.certified`)."""
    from dew.nn.kernels.templates import report

    completed = op.completed(ba, config)
    return op.pinnable(ba, completed) and not report.certified(op, ba, completed)


def _candidate_compiles[Compiled](op: KernelOp, ba: tokamax.BoundArguments, calls: Sequence[Observed],
                                  compiled: Callable[[Hashable], Compiled]
                                  ) -> dict[Hashable, Compiled]:
    """As soon as a config passes certification at each placement, compile it at the first.
    The tuner takes the results in proposal order after all compiles finish."""
    bucket = _live_bucket(op, ba)
    configs = _takes(calls) if calls else list(bucket.autotuning_configs)
    placed = calls[0].placed if calls else Placement.current()

    def candidate(config):
        # A candidate cannot claim a pending slot in the enclosing trace.
        with refusals.unblocked():
            if not (all(_timeable_at(call, config) for call in calls) if calls
                    else _timeable(op, bucket, config)):
                return None
            with _placed_in(placed):
                return config, compiled(config)

    return dict(pair for future in compiling.submitted(configs, candidate)
                if (pair := future.result()) is not None)


def _timeable_at(call: Observed, config: Hashable) -> bool:
    """`_timeable` of `call`'s keyed launch at its placement."""
    if call.admission is not None:
        return tuning_evidence.replay(call.admission.programs[config]) is not None
    with _placed_in(call.placed):
        return _timeable(call.op, _live_bucket(call.op, call.keyed), config)


def _measured(op: KernelOp, ba: tokamax.BoundArguments, calls: Sequence[Observed] = ()) -> Timings:
    """Time admitted candidates individually on the device, with an eviction before each run.
    Each configuration pays for its own kernels (`dew.telemetry.benchmark.device_time`)."""
    from dew.nn.kernels.templates import report
    from dew.telemetry.benchmark import CuptiHeld, NoKernels, behind, device_time, eviction

    arrays, fill = materialized(op, ba)
    flush = eviction()
    admission = calls[0].admission if calls else None
    replays = tuning_evidence.bound_replays(admission)

    def compiled(config):
        configured = op.replace(config=config)

        def run(*arrays):
            args, kwargs = fill(list(arrays))
            return configured(*args, **kwargs)

        # A pulled op's call timed as reverse mode runs it (`report.reversed_run`), as certification compiles
        # it: backward's kernels beside forward's, since a forward's time alone picks its backward unseen.
        timed = report.reversed_run(run) if op.pulled else run
        if admission is not None:
            timed = replays[config]

        def launched(arrays):
            return timed(*arrays)

        start = time.perf_counter()
        # A candidate's lowering and its compile timed apart, the compile of its config as it is, never
        # refused and lowered afresh (`OuterProgram.compiled`). The launch runs behind the flush, which reads
        # the whole buffer through the cache. A GPU's without command buffers, which CUPTI does not read whole
        # (`benchmark.Ungraphed`); a TPU runs none.
        ungraphed = UNGRAPHED_OPTIONS if jax.default_backend() == "gpu" else None
        lowered = owned_program(behind(launched), step=ungraphed).lower(flush, (arrays,))
        # Through Dew's one call of XLA's compile (`compiling.xla_compiled`): in one of this process's compile
        # slots, a step's launch waiting on its measurement, under the options its target takes (`targeted`).
        middle = time.perf_counter()
        executable = compiling.xla_compiled(lowered, None)
        return executable, (middle - start) * 1e3, (time.perf_counter() - middle) * 1e3

    def attempted(config):
        try:
            return compiled(config)
        except jax.errors.JaxRuntimeError as error:
            return error

    timings: dict[Hashable, tokamax.BenchmarkData | Exception] = {}
    read = {}
    candidates = _candidate_compiles(op, ba, calls, attempted)
    # The device reads every run, the flush's own first. CUPTI takes one subscriber, a TPU one capture, so
    # where a profile capture holds it on any run, the launch keeps its heuristic until a later compile.
    try:
        with device_time() as device:
            for config, built in candidates.items():
                try:
                    if isinstance(built, Exception):
                        raise built
                    executable, lowering, compiled_ms = built
                    # Judge the actual replay executable, not a certification at a different shape or
                    # a queued verdict from the enclosing capture. Never time a spilling candidate.
                    if jax.default_backend() == "gpu":
                        # Its binaries read on a GPU alone: a CPU run or a server settling its picks loads no
                        # binary reader.
                        from dew.nn.kernels.templates import assembled

                        binaries = assembled.binaries(executable)
                        if past := past_block(binaries, generation.gpu_target().multiprocessor):
                            timings[config] = ValueError(f"candidate binaries no block launches: {past}")
                            continue
                        refused = [b.kernel for b in binaries if b.refused] if admission is not None else []
                        if refused:
                            timings[config] = ValueError(f"candidate binaries refused: {refused}")
                            continue
                    runs = [device.behind(executable, flush, arrays) for _ in range(REPEATS)]
                except jax.errors.JaxRuntimeError as error:
                    if not _resource_exhausted(error.payloads):
                        raise
                    timings[config] = error
                    continue
                except NoKernels as error:
                    # The device read none of the config's own kernels: its time would read as zero, so no
                    # pick.
                    timings[config] = error
                    continue
                read[config] = runs, lowering, compiled_ms
    except CuptiHeld as error:
        return Timings(dict.fromkeys(candidates, error))
    evidence = {} if admission is None else admission.programs
    return Timings({**timings, **_benchmarks(read, evidence)})


def _benchmarks(read: Mapping, programs: Mapping) -> dict[Hashable, tokamax.BenchmarkData]:
    """The configs `_measured` timed, each run's time the sum of its own kernels' (`DeviceTime.behind`),
    the kernels it ran named in its metadata (`kernels`: a pulled op's backward among them)."""
    return {config: tokamax.BenchmarkData(compile_time_ms=compiled_ms, lower_time_ms=lowering,
                                          metadata={"kernels": sorted({kernel.name for run in runs
                                                                       for kernel in run}),
                                                    **({"program": programs[config]}
                                                       if config in programs else {})},
                                          evaluation_times_ms=tuple(sum(kernel.milliseconds for kernel in run)
                                                                    for run in runs))
            for config, (runs, lowering, compiled_ms) in read.items()}


type _Fresh = Mapping[_LaunchKey, tuple[dict[str, JSON], Timings]]


class _Pick(NamedTuple):
    """Preserve a launch's exact JSON when another launch is remeasured, including its original hooks."""
    launch: tokamax.BoundArguments
    entry: dict[str, JSON]
    timings: Timings


type _Store = dict[_LaunchKey, _Pick]


def _stored_key(ba: tokamax.BoundArguments) -> _LaunchKey:
    """Only a saved launch can carry another checkout's operand types or unhashable fields."""
    try:
        key = _launch_key(ba)
        hash(key)
        return key
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise Unreadable(f"{type(ba.op).__name__}'s stored arguments key as no launch of this checkout's: "
                         f"{error}") from error


def _read(path: str) -> tuple[_Store, list]:
    """A failed lookup measures anew. A writer must read its predecessor or fail."""
    try:
        return _partitioned(path, tuning._contents(path))
    except OSError as unread:
        _log.warning("the kernel picks at %s cannot be read, so they are measured anew: %s", path, unread)
        return {}, []


def _partitioned(path: str, held: bytes | None) -> tuple[_Store, list]:
    """Read each launch independently. Keep a foreign entry intact for the checkout that wrote it."""
    ours: _Store = {}
    foreign = []
    for entry in _stored(path, held):
        try:
            launch = _launch(entry)
            timings = _timings(entry.get("timings"))
            ours[_stored_key(launch)] = _Pick(launch, entry, timings)
        except Unreadable:
            foreign.append(entry)
    return ours, foreign


def _stored(path: str, held: bytes | None) -> list:
    """The entries of the store at `path` holding `held` (`tuning._contents`), as JSON; none where it is
    missing or no store."""
    if held is None:
        return []
    try:
        return list(json.loads(held)["data"])
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        _log.warning("the kernel picks at %s are not a store, so they are measured anew: %s", path, error)
        return []


def _stored_picks(kind: str) -> dict[tuple[tokamax.Op, str], _Picks]:
    """The picks stored for GPUs of `kind` that this checkout reads (`_read`), by op,
    none where the process keeps no picks (`dew._cache.keeps_picks`)."""
    if not _cache.keeps_picks():
        return {}
    stored, _ = _read(_cache.kernel_picks_path(kind))
    picks: dict[tuple[tokamax.Op, str], _Picks] = {}
    for (op, key), pick in stored.items():
        if isinstance(op, KernelOp) and pick.timings:
            picks.setdefault((_identity(op), kind), _Picks())[key] = pick.timings
    return picks


def _store(device_kind: str, fresh: _Fresh) -> None:
    """Merge into the latest version under a file lock or the bucket's conditional write. If another
    writer wins a bucket race, recompute the merge against the new version."""
    path = _cache.kernel_picks_path(device_kind)

    def merged(held: bytes | None) -> str:
        stored, foreign = _partitioned(path, held)
        entries = []
        for key, (description, timings) in fresh.items():
            # A failed rerun never erases a timing. Narrow searches keep other configs' measurements.
            previous = stored.pop(key, None)
            ran = timings.prune_errors()
            if previous is not None:
                ran = Timings({**previous.timings, **ran})
            entries.append(_entry(description, ran))
        return _picks_json(device_kind, [*(pick.entry for pick in stored.values()), *entries, *foreign])

    if is_uri(path):
        while True:
            held = tuning._versioned(path)
            contents, version = (None, None) if held is None else held
            if tuning._published(path, merged(contents).encode(), version):
                return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with filelock.FileLock(path + '.lock'):
        write_atomically(path, merged(tuning._contents(path)))


def _on_its_tpu() -> bool:
    """Whether a trace here targets the TPU a measurement here runs on: the default device
    (`get_default_device`, where `_measured` makes its operands) is the process's default backend's own
    (whose options, eviction and device time a measurement takes, `dew.telemetry.benchmark`) and a TPU of
    the trace's generation (`generation.backend`, `generation.device_target`), so a measurement times
    its traced launches on the device they target."""
    device = get_default_device()
    return (generation.backend() == device.platform == jax.default_backend() == "tpu"
            and generation.device_target(device).generation == generation.gpu_target().generation)


def tune(lower: Callable[[], jax.stages.Lowered], *,
         measure: bool = False) -> jax.stages.Lowered:
    """`tuned`'s program: what `lower()` lowers with every launch's config settled across the pool."""
    return tuned(lower, measure=measure).lowered


class Tuned(NamedTuple):
    """A tuning run's program and what a run of it may launch (`tuned`)."""

    lowered: jax.stages.Lowered
    reached: Reach | None
    """The program's reach (`reach`), its last lowering's; None where it is lowered as it is, untuned."""


def tuned(lower: Callable[[], jax.stages.Lowered], *, measure: bool = False) -> Tuned:
    """An opt-in tuning run's program and what it may launch (`reach`, its last lowering's): what `lower()`
    lowers with every launch's config settled across the pool. Process 0 takes its stored pick for each
    launch the lowering records (`seen`), `measure` measuring and storing one for a launch without where it
    has its device to itself; every process takes exactly process 0's configs (`_settle`), lowering again
    where that changes a traced config; a launch without a pick takes its heuristic. Measuring a step
    reaching no launch of Dew's (`_reached`) whose Triton kernels are another library's is refused
    (`Untunable`). A GPU running Dew's Pallas kernels (`generation.triton_runs`) and a TPU core the trace
    targets and the process runs on (`_on_its_tpu`) are tuned alike, each timed as its device reads it
    (`dew.telemetry.benchmark.device_time`); anywhere else the program is lowered as it is."""
    if not (generation.triton_runs() or _on_its_tpu()):
        return Tuned(lower(), None)
    measurer = _measurer(measure) if jax.process_index() == 0 else None
    with reading(), tuning_evidence.measuring(None if measurer is None else measurer.target):
        tunes = _cache.KERNEL_TUNES.get_global()
        with seen() as found:
            lowered = lower()
        reached = reach(found, lowered)
        # Every process the same reach before any returns or raises: one settles only beside its peers.
        _settle(reached, measurer=measurer)
        if measure and not reached.observed and reached.foreign:
            raise Untunable(reached.foreign)
        if _cache.KERNEL_TUNES.get_global() != tunes:
            # A config changed: the program lowered again, its reach its own.
            with seen() as found:
                lowered = lower()
            reached = reach(found, lowered)
    return Tuned(lowered, reached)


TUNED_COMPILERS = ("triton", "mosaic_gpu", "mosaic_tpu")
"""The kernel compilers whose launches the tuner times (`tune`): a GPU's Triton and Mosaic GPU, a TPU's
Mosaic TPU."""


class Reach(NamedTuple):
    """What a run of a lowered step may launch (`reach`)."""

    observed: tuple[Observed, ...]
    """Every reached launch as observed: each call of one launch, at each placement and with its own
    arguments, which its pick must hold for (`_settle`)."""
    foreign: tuple[str, ...]
    """Kernels a run may reach of a compiler the tuner times (`TUNED_COMPILERS`) that no Dew launch traced
    (no launch's digest on the call, `KernelCall.launched`), each named with its compiler: another library's,
    outside the tuner."""

    @property
    def launches(self) -> list[Observed]:
        """The first call of every launch, in trace order, as counted by `tools/kernel_picks.py`."""
        distinct = {}
        for call in self.observed:
            distinct.setdefault(_distinct_key(call), call)
        return list(distinct.values())


def reach(found: Seen, lowered: jax.stages.Lowered) -> Reach:
    """The launches of `found` and the foreign kernels a run of `lowered` may make, read in one walk of its
    reached calls (`lowered.reached_calls`): a call carrying a launch's digest is Dew's, one carrying none
    foreign. A call stating its caller (`KernelCall.caller`: a Mosaic GPU or FFI kernel's) reaches the
    launch of that digest alone, its mode among it (`launch_names.launch_digest`: a scan's reverse launch is
    not its forward's, however alike their shapes and config); one naming its launch by its kernel's name
    alone (a Triton or TPU call's, `launch_names.named`), which states no mode, reaches the launches of its
    identity and config in either."""
    from dew.nn.kernels.lowered import reached_calls

    called, named, foreign = set(), set(), {}
    for call in reached_calls(lowered):
        # Its digest read once: a Triton or TPU call's parsed from its kernel's name.
        digest = call.launched
        if digest is None:
            if call.kind in TUNED_COMPILERS:
                foreign[f"{call.kind}: {call.name}"] = None
        elif call.caller is not None:
            called.add(digest)
        elif (launch := refusals.traced(digest)) is not None:
            named.add((launch.identity, launch.config))
    reached = [observed for observed in found if observed.digest is not None and (
        observed.digest in called or ((launch := refusals.traced(observed.digest)) is not None
                                      and (launch.identity, launch.config) in named))]
    return Reach(tuple(reached), tuple(foreign))


def _distinct_key(observed: Observed) -> tuple[str, tokamax.Op, Hashable]:
    """A launch is shared only within one GPU model's store."""
    return _mesh_kind(observed.placed), _identity(observed.keyed.op), observed.keyed.autotuning_cache_key


def _agreed_reach(reached: Reach) -> tuple[str | None, list[list[Observed]]]:
    """Agree on the launch order and every call a pick must satisfy before any rank settles or leaves.
    Construct the groups inside the agreement so that a failure to name a launch reaches all ranks."""
    calls: dict[tuple[str, tokamax.Op, Hashable], dict[tuple[Placement, str], Observed]] = {}

    def stated() -> list:
        for call in reached.observed:
            group = calls.setdefault(_distinct_key(call), {})
            group.setdefault((call.placed, _call_signature(call)), call)
        launches = []
        for group in calls.values():
            first = next(iter(group.values()))
            signatures = {(signature, _placement_facts(placed)) for placed, signature in group}
            launches.append([_launch_json(first.keyed), sorted(signatures)])
        return [launches, sorted({kind for kind, _, _ in calls}), list(reached.foreign)]

    _, kinds, _ = _coordination.agreed_same("a tuning run's reach", stated)
    if len(kinds) > 1:
        raise ValueError(f"a lowering's reached launches were chosen for GPUs of several models: {kinds}")
    return (kinds[0] if kinds else None), [list(group.values()) for group in calls.values()]


def _call_signature(observed: Observed) -> str:
    """A call as the store names a launch (`_launch_json`), what its taking a pick reads: its key's op and
    hooks (their traced keys, the same on every process, `KernelOp.keyed`, none traced again) and every other
    argument its own, its operands at their own shapes however nested (a row count its key buckets, a
    gathered table's length within a tuple)."""
    own, hooks = observed.arguments.arguments, observed.op.HOOKS
    arguments = {name: value if name in hooks or name not in own else shapes(own[name])
                 for name, value in observed.keyed.arguments.items()}
    signature = _launch_json(tokamax.BoundArguments(observed.keyed.op, arguments))
    if observed.admission is not None:
        signature["programs"] = {json.dumps(encoded(c), sort_keys=True): digest
                                 for c, digest in observed.admission.programs.items()}
    return json.dumps(signature, sort_keys=True)


def _placement_facts(placed: Placement) -> str:
    """The facts of the GPU a launch traced at `placed` was chosen for (`_placed_in`: its assumed target's
    and its concrete devices' own), stated as a pool's processes compare them (`_agreed_reach`)."""
    from dew import _facts

    with _placed_in(placed):
        return repr(_facts.stated(generation.gpu_target()))


def _usable(timings: Timings, calls: Sequence[Observed]) -> Timings | None:
    """The fastest of `timings` that ran at a config every one of `calls` takes as its pick (`_takes`),
    pruned to it; None where none does: a call that could not take the pick falls back to its own derivation
    (`KernelOp.taken`), its config then differing from its peers'."""
    ran = timings.prune_errors()
    held = Timings({config: ran[config] for config in _takes(calls, list(ran))
                    if all(call.admission is None or ran[config].metadata.get("program")
                           == call.admission.programs[config]
                           for call in calls)})
    return held.prune() if held else None


def _takes(calls: Sequence[Observed], configs: Sequence[Hashable] | None = None) -> list[Hashable]:
    """Those of `configs` (the first call's space in its order where None) every one of `calls` takes as its
    pick, as `KernelOp.taken` reads one at the call's placement: in its key's space there (`_pick`; each space
    read once, every space's before any legality), and taken by the call's own arguments
    (`KernelOp.pinnable`)."""
    spaces = []
    for call in calls:
        with _placed_in(call.placed):
            if call.admission is not None:
                spaces.append(list(call.admission.programs))
            elif call.op.candidate_dependent():
                spaces.append([])  # No trace-owned evidence to apply to this observation.
            else:
                spaces.append(list(_live_bucket(call.op, call.keyed).autotuning_configs))
    held = [set(space) for space in spaces]
    common = [config for config in (spaces[0] if configs is None else configs)
              if all(config in space for space in held)]
    return [config for config in common if all(_legal(call, config) for call in calls)
            and len({call.admission.programs[config] for call in calls if call.admission is not None}) <= 1]


def _legal(call: Observed, config: Hashable) -> bool:
    """Whether `call`'s own arguments take `config` at its placement (`KernelOp.pinnable`)."""
    if call.admission is not None:
        return config in call.admission.programs
    with _placed_in(call.placed):
        return call.op.pinnable(call.arguments, call.op.completed(call.arguments, config))


def _effective(call: Observed) -> Hashable | None:
    """The pick `call` takes at its placement, as `KernelOp.taken` reads one (`_pick`, legal by its own
    arguments); None where it takes its own derivation."""
    with _placed_in(call.placed):
        if call.op.candidate_dependent():
            stored = call.keyed.cached_autotuning_data
            pick = _usable(stored, [call]) if isinstance(stored, Timings) else None
        else:
            pick = _pick(call.op, call.keyed)
        return call.op._measured_pick(call.arguments, pick)


def _timings_of(observed: Observed) -> Timings | None:
    """Every timing that ran of `observed`'s launch on its GPU model (`_TIMINGS`: its store's and this
    process's measurements, whatever pick a settlement installed since), else its cached pick's, whichever
    its space at its placement holds, which `_usable` filters by every call; none where tokamax's cache is
    ignored (`--tokamax_ignore_autotuning_cache`), as a launch's own read takes none."""
    if tokamax_config.ignore_autotuning_cache.value:
        return None
    kind, (op, key) = _mesh_kind(observed.placed), _launch_key(observed.keyed)
    observed.op.get_autotuning_cache(kind)  # its store read in
    if (held := _TIMINGS.get((op, kind), {}).get(key)) is not None:
        return held
    with _placed_in(observed.placed):
        stored = observed.keyed.cached_autotuning_data
    return stored if isinstance(stored, Timings) else None


class Measurer(NamedTuple):
    """The GPU a process measures launches on (`_settle`): its model (`kind`, the store its picks key by), its
    facts (`target`: the attached GPU's, which a launch is timed for only where its placement chose it,
    `_chosen_for`), its timing of a launch's configs every call takes (`measured`, `_measured`'s) and its
    store of the timings (`store`, `_store`'s)."""

    kind: str
    target: targets.GpuTarget
    measured: Callable[[KernelOp, tokamax.BoundArguments, Sequence[Observed]], Timings]
    store: Callable[[str, _Fresh], None]


def _measurer(measure: bool) -> Measurer | None:
    """This process's measurer (`Measurer`) where `measure` and it has its GPU to itself
    (`_cache.measures_picks`): its attached GPU's, timing and storing; None where it measures none."""
    if not (measure and _cache.measures_picks()):
        return None
    # The device that runs the timing, its own facts whatever the caller assumes or its mesh names.
    device = get_default_device()
    return Measurer(device.device_kind, generation.device_target(device), _measured, _store)


def _chosen_for(placed: Placement, target: targets.GpuTarget) -> bool:
    """Whether a launch traced at `placed` was chosen for `target`: the GPU its placement states
    (`gpu_target` within it: the device it assumed, else its mesh's or the attached one's) is `target`,
    its kernels compiled for it, not interpreted. A launch an assumed device chose is never timed on another
    GPU, nor its timings stored in that GPU's picks."""
    with _placed_in(placed):
        chosen = generation.gpu_target()
    return (placed.assumption is None or not placed.assumption.interpreted) and chosen == target


def _settle(reached: Reach, *, measurer: Measurer | None) -> int:
    """Install rank zero's choices for the agreed launches and count those with a pickless call.
    Every call must accept the chosen config at its own placement. A change on any rank relowers all."""
    kind, calls = _agreed_reach(reached)
    if kind is None:
        return 0

    def decided() -> list[JSON] | None:
        if jax.process_index() != 0:
            return None
        decisions: list[JSON] = [None] * len(calls)
        timed = {}
        measuring = measurer if measurer is not None and measurer.kind == kind else None
        for index, group in enumerate(calls):
            observed = group[0]
            op, ba = observed.launch
            fastest = None if (held := _timings_of(observed)) is None else _usable(held, group)
            # Timed only at the placement of the first-traced call choosing it for the attached GPU, where its
            # candidates compile (`_candidate_compiles`), with each call's legality checked there.
            timing = None if fastest is not None or measuring is None else next(
                (call for call in group if _chosen_for(call.placed, measuring.target)), None)
            if timing is not None and measuring is not None:
                ordered = [timing, *(call for call in group if call is not timing)]
                measured = measuring.measured(timing.op, _live_bucket(timing.op, timing.keyed), ordered)
                if not (fresh := measured.prune_errors()):
                    _log.warning("no config of %s compiled or ran; it keeps its heuristic: %s",
                                 type(op).__name__, next(iter(measured.values()), None))
                    continue
                # Merged into those held, each config measured again replaced: this group's space is narrower
                # than another's whose pick the held timings still give. `_store` merges only what was
                # measured into what it holds as written, another writer's since kept.
                timings = Timings({**(held.prune_errors() if held is not None else {}), **fresh})
                identity, key = _launch_key(ba)
                _TIMINGS.setdefault((identity, kind), _Picks())[key] = timings
                # Stored at the placement they were measured at, its derivation theirs.
                with _placed_in(timing.placed):
                    timed[identity, key] = _described(timing.keyed, timing.admission), fresh
                fastest = _usable(timings, group)
            if fastest is not None:
                decisions[index] = _timings_json(fastest)
        if timed and measuring is not None:
            measuring.store(kind, timed)
        return decisions

    # All ranks already agreed on the ordered launch identities. Only the chosen timings cross the wire.
    _, votes = _coordination.agreed_values("settling kernel configs", decided, lambda choices: choices)
    settled = _records.listed(votes[0], "decisions", what="one decision per launch",
                              read=lambda choice, _: None if choice is None else _timings(choice))

    def launched() -> list[list[Hashable | None]]:
        return [[_effective(call) for call in group] for group in calls]

    traced = launched()
    for group, fastest in zip(calls, settled, strict=True):
        op, ba = group[0].launch
        picks, key = op.get_autotuning_cache(kind), ba.autotuning_cache_key
        if fastest is None:
            picks.pop(key, None)
        else:
            picks[key] = fastest
    installed = launched()
    if any(_coordination.from_every_process(installed != traced)):
        _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)
    return sum(any(config is None for config in group) for group in installed)
