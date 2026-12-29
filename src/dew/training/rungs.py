"""The plan an earlier run of a step chose, its rung of the fit ladder and
the microbatches it read each batch in, recorded beside the persistent
compilation cache so a later run's search starts there (`Trainer.compile`),
as a resumed run starts at its checkpoint's.

The fit check reads memory that identical runs can find apart: a process
that compiles the step autotunes it, and a pool that grows keeps the
regions the autotuner took (openxla/xla#50052), where a process that loads
the step from the cache does not. On an RTX 4080 the 99M MoE at 8 x 1024
tiled its head in the first (98.2 ms a step) and kept its whole logits in
the second (78.4 ms, docs/performance.md).
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.metadata
import logging
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent import futures
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import jax
import rime as _rime
from jax.sharding import Mesh

from dew import _cache
from dew._code import Unscoped, reached, scoped_code, stated_class
from dew._coordination import Produced, agreed_values, begun_behind
from dew._devices import FRACTIONS, device_memory, fraction_name
from dew._interrupts import interrupts_held
from dew._records import JSON, json_value, record
from dew._stated import Unestablished, stated
from dew.communicators import held as sized_pool, loaded_program
from dew.nn.kernels import generation
from dew.nn.kernels.options import compiler_options
from dew.nn.sharding import trace_context
from dew.telemetry.instrumentation import StepFlops, counting
from dew.training.ahead import computation_flags
from dew.training.phase_passes import numerics_record

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from dew.batch import Batch
    from dew.state import TrainState
    from dew.training._candidates import StepSettings
    from dew.training.trainer import StepFn


def rung_records() -> Path | None:
    """Where a step's rung is recorded: DEW_RUNG_RECORDS when set, else beside the persistent compilation
    cache the process is configured with (`dew._cache.kept_beside`), or nowhere when it keeps none or keeps
    a bucket's."""
    return _cache.kept_beside('dew-rungs', variable='DEW_RUNG_RECORDS', configured=True)


RECORD_VERSION = 5
"""The identity a record names (`rung_key`); a record of another version is another run's."""


def search_policy() -> tuple:
    """Settings that can change a step's memory without changing any input shape.
    Rule membership is independent of the process's hash seed."""
    rules = {name: sorted(value) if isinstance(value, frozenset) else value
             for name, value in vars(_cache.ALGEBRA.value).items()}
    target = generation.assumption()
    mode = None if target is None else (target.generation, target.interpreted, target.portable)
    return (numerics_record(), _cache.KERNEL_CHOICES.value, _cache.KERNEL_PINS.value,
            rules, sorted(compiler_options().items()), mode)


def _leaf_identity(leaf, *, device_independent: bool) -> list:
    """`(aval, sharding_identity)` for a rung/pre-trace key leaf: device-independent specs match across
    compile-only and live meshes while still distinguishing every shape, dtype, spec, or memory kind."""
    aval = jax.typeof(leaf)
    sharding = (getattr(leaf, "sharding", None)
                if (device_independent or isinstance(leaf, jax.Array)) else None)
    if device_independent and isinstance(sharding, jax.sharding.NamedSharding):
        spec = sharding.spec
        return [aval, tuple(spec.partitions), sorted(spec.reduced), sorted(spec.unreduced),
                spec.unreduced_kind, sharding.memory_kind]
    return [aval, sharding]


def _pool_asked(mesh: Mesh) -> list[tuple[str, str]]:
    """The settings of XLA's memory pool a run asks for on `mesh`'s GPUs, which its plans depend on, its share
    of each under one name whichever variable names it (`dew._devices.FRACTIONS`); none on other devices,
    which hold no such pool. A share Dew sized to what this process measured of its own GPUs
    (`dew.communicators.sized_pool`) is stated by the bound it was sized within: the run's other processes,
    its next ones and a build for it measure shares of their own."""
    if next(iter(mesh.devices.flat)).platform != "gpu":
        return []
    sized = sized_pool()
    share = os.environ.get(fraction_name()) if sized is None else str(sized.bound)
    return sorted([*(("share", held) for held in [share] if held is not None),
                   *((name, value) for name, value in os.environ.items() if name not in FRACTIONS
                     and name.startswith(('XLA_PYTHON_CLIENT_', 'TF_GPU_ALLOCATOR')))])


def step_digest(modules: Sequence[object], arguments: tuple[TrainState, Batch], splits: Sequence[int],
                mesh: Mesh, step: Callable[..., StepFn] | None = None, remat: str = "auto", *,
                settings: StepSettings, device: Sequence[object] = (), policy: tuple | None = None,
                links: Mapping[str, float | None] | None = None, device_independent: bool = False,
                examples: int | None = None) -> str | None:
    """Canonical `rime-canon` digest of a step's traced inputs, settings, policy, link figures (`links`: those
    a search priced its gathers at, row 21137, or the run's stated ones), code closure, and target, shared by
    `rung_key` and `AheadOfTime` pre-trace cache keys (row 18761)."""
    leaves, structure = jax.tree.flatten(arguments)
    configured = _configured(settings)
    if configured is None:
        _log.info("the step keeps no rung record, its rung decided as it compiles: its objective states no "
                  "trace key")
        return None
    axis_types = [axis.name for axis in mesh.axis_types] if device_independent else []
    try:
        traced = str(stated([list(modules), list(device), step, structure,
                             [_leaf_identity(leaf, device_independent=device_independent) for leaf in leaves],
                             trace_context(), configured, search_policy() if policy is None else policy,
                             links, axis_types, examples],
                            "the step a rung record names"))
    except Unestablished as unstated:
        _log.info("the step keeps no rung record, its rung decided as it compiles: %s", str(unstated))
        return None
    try:
        code = _code(settings, [*modules, *device], step)
    except Unestablished as unstated:
        _log.info("the step keeps no rung record, its rung decided as it compiles: %s", str(unstated))
        return None
    mesh_shape = [(axis, int(size)) for axis, size in mesh.shape.items()]
    runtime_versions = [("jax", jax.__version__), ("jaxlib", importlib.metadata.version("jaxlib"))]
    return _rime.derive_rung_program_key(
        RECORD_VERSION,
        traced,
        code,
        [int(s) for s in splits],
        mesh_shape,
        generation.target_key(),
        runtime_versions,
        _pool_asked(mesh),
        remat,
    )


def rung_names(
    modules: Sequence[object], arguments: tuple[TrainState, Batch], splits: Sequence[int],
    mesh: Mesh, step: Callable[..., StepFn] | None = None, remat: str = "auto", *,
    settings: StepSettings, device: Sequence[object] = (), policy: tuple | None = None,
    links: Mapping[str, float | None] | None = None, examples: int | None = None,
) -> tuple[dict[str, JSON], str] | None:
    """A step's rung key (`rung_key`), and the name its record is kept by; None where nothing states it."""
    digest = step_digest(modules, arguments, splits, mesh, step, remat, settings=settings,
                         device=device, policy=policy, links=links, examples=examples)
    if digest is None:
        return None
    devices = [device for device in mesh.devices.flat if device.process_index == jax.process_index()]
    limits = sorted({f"{device.device_kind}, limit {device_memory(device).get('bytes_limit')}"
                     for device in devices})
    devices_seen: list[JSON] = [*limits]
    # Repeated XLA flags take their last value, so preserve order.
    flags = computation_flags()
    key: dict[str, JSON] = {'program': digest, 'devices': devices_seen, 'xla_flags': ' '.join(flags)}
    return key, _rime.derive_rung_record_key(digest, limits, list(flags))


def rung_key(modules: Sequence[object], arguments: tuple[TrainState, Batch], splits: Sequence[int],
             mesh: Mesh, step: Callable[..., StepFn] | None = None, remat: str = "auto", *,
             settings: StepSettings, device: Sequence[object] = (), policy: tuple | None = None,
             links: Mapping[str, float | None] | None = None, examples: int | None = None,
             ) -> dict[str, JSON] | None:
    """Identify a search by its program settings, numerical policy, kernel choices and placement."""
    built = rung_names(modules, arguments, splits, mesh, step, remat, settings=settings, device=device,
                       policy=policy, links=links, examples=examples)
    return None if built is None else built[0]


def _configured(settings: StepSettings) -> Mapping[str, object] | None:
    """The objective, optimizer and execution settings carried by the step itself."""
    from dew.objectives.base import stated_trace

    trace = stated_trace(settings.objective)
    if trace is None:
        return None
    apart = ("objective", "built_optimizer", "device_mesh", "state_mesh", "step", "optimizer_source")
    held = {field.name: getattr(settings, field.name) for field in dataclasses.fields(settings)
            if field.name not in apart}
    return {**held, "objective": trace, "optimizer": settings.optimizer_source}


def _code(settings: StepSettings, modules: Sequence[object], step: Callable[..., StepFn] | None) -> list[str]:
    """Include the implementation of every reachable step component. Dew modules use scoped
    digests. A user's objective, device transform, model or optimizer needs a complete statement."""
    from dew.optim import Optax, OptimConfig, optax_factories

    objective = settings.objective
    # The optimizer as built is functions, what it was made from (`optimizer_source`) states its code; the
    # meshes are devices, which the key states apart (a mesh is callable, a context of JAX's).
    values = [*(getattr(settings, field.name) for field in dataclasses.fields(settings)
                if field.name not in ("built_optimizer", "device_mesh", "state_mesh")), *modules, step]
    pathed = [value.optimizer for value in values if isinstance(value, OptimConfig)]
    factories = [optax_factories[optimizer.path] for optimizer in pathed
                 if isinstance(optimizer, Optax) and not optimizer.path.startswith("optax:")]
    modules_run, unread = reached([*values, *factories, *type(objective).__mro__])
    foreign = [factory for factory in factories if not reached([factory])[0]]
    if foreign:
        raise Unestablished(f"the optimizer factory {foreign[0]!r} the registry holds is none of Dew's, and "
                            "no identity states it")
    # A model can state its own implementation. A module alias may call arbitrary user code
    # outside the import closure, even when its current attributes are serializable.
    for value in unread:
        if isinstance(value, ModuleType):
            raise Unestablished(f"the step reads {value.__name__}, outside its code closure")
    held = [] if stated_class(type(objective)) else [
        str(stated(type(objective), "the objective's class"))]
    # A value of the user's own code nothing of Dew's reads (a model of their own, `reached`'s second) is
    # its code as an identity states it, as the objective's class is; one no identity states keeps no record.
    held += [str(stated(value, f"the step's {type(value).__name__}")) for value in unread]
    try:
        return [*scoped_code("dew.training.compiler", modules_run), *held]
    except Unscoped as unscoped:
        raise Unestablished(str(unscoped)) from None


def recorded_rung(modules: Sequence[object], arguments: tuple[TrainState, Batch], splits: Sequence[int],
                  mesh: Mesh, step: Callable[..., StepFn] | None = None, remat: str = "auto", *,
                  settings: StepSettings, policy: tuple, device: Sequence[object] = (),
                  links: Mapping[str, float | None] | None = None, consult: bool = True,
                  examples: int | None = None,
                  ) -> tuple[Path | None, dict[str, JSON], JSON]:
    """Where this step's rung record is kept and its key, and the rung it records, read once where `consult`
    (a plan the run holds already reads none). A pool uses the rung only on unanimous agreement. A record kept
    for another key, a stale or copied file, is a miss its run's rung replaces (`keep_rung`)."""
    def read() -> tuple[Path | None, dict[str, JSON], JSON]:
        directory = rung_records()
        built = None if directory is None else rung_names(
            modules, arguments, splits, mesh, step, remat,
            settings=settings, policy=policy, device=device, links=links, examples=examples,
        )
        if directory is None or built is None:
            return None, {}, None
        key, record_hex = built
        path = directory / f"{record_hex}.json"
        with interrupts_held(), _WRITING_HELD:
            writing = _WRITING.get(path)
        if writing is not None:
            writing.ended()
        found = _cache.read_kept(path) if consult else None
        if found is None:
            return path, key, None
        stored = record(found, f"rung record {path}")
        if stored.get('key') != key:
            _log.warning("the rung record %s was written for another step or device (%r, not %r): the step "
                         "decides its rung again", path, stored.get('key'), key)
            return path, key, None
        return path, key, json_value(stored.get('rung'), f"rung record {path}")

    if jax.process_count() == 1:
        return read()
    (path, key, rung), held = agreed_values("the step's rung record", read, lambda entry: entry[2])
    return path, key, rung if all(each == held[0] for each in held) else None


def plan_flops(recorded: JSON, executable: jax.stages.Compiled, named: str | None
               ) -> Produced[StepFlops | None]:
    """A microbatch's FLOPs in the plan `executable` runs: those the `recorded`
    plan's record holds where they were counted for this very executable (its
    fingerprint, `named`, which a persistent-cache hit keeps), else its count begun
    beside the run (`counting`), which reads its optimized module. A key read
    before the step traces cannot tell apart two steps that differ in an
    objective's arguments alone; the executable can."""
    counted = record(recorded, 'recorded plan').get('flops') if recorded is not None else None
    if (named is not None and isinstance(counted, list)
            and len(counted) == 1 + len(dataclasses.fields(StepFlops)) and counted[0] == named):
        return Produced.settled(StepFlops(*counted[1:]))
    return counting(executable)


def fingerprint(executable: jax.stages.Compiled) -> str | None:
    """`executable`'s runtime fingerprint; none for one compiled for absent devices, which is not loaded."""
    program = loaded_program(executable)
    return program.fingerprint.hex() if program is not None and program.fingerprint is not None else None


def keep_rung(path: Path, key: Mapping[str, JSON], rung: JSON) -> None:
    """Record `rung` for `key` at `path`, whole or not at all; a directory that cannot be written keeps
    none, the miss logged (`dew._cache.keep`), and a later run decides its rung again."""
    _cache.keep(path, {'key': dict(key), 'rung': rung}, "a step's rung")


def kept_counted(path: Path, key: Mapping[str, JSON], rung: Mapping[str, JSON], named: str | None,
                 flops: Produced[StepFlops | None]) -> Produced[None]:
    """`keep_rung` of `rung` with the FLOPs its executable counts (`plan_flops`), by the executable's
    fingerprint (`named`), where the record at `path` as it stands once their count is done, and every write
    of it registered before this one, holds another: what a run's first steps do not wait for. A record
    already holding it (a later compile's, its FLOPs read off it) is left as it is, never replaced by its
    own contents. A read of `path` in this process (`recorded_rung`) waits for it;
    its failure, the count's among it, is the future's. The write the count runs once done holds no
    executable: a count is held by its executable's weak key (`instrumentation.counting`), and one its
    callback held would never go. Written behind whoever ends the count, or hands on one already done
    (`begun_behind`, which the process's end waits for), so none writes as it hands the record on: a compile
    hands it to its drain with interrupts held (`StepCompiler._keep_rung`)."""
    # Running as its readers take it, so none cancels the write the others wait for.
    written: Produced[None] = Produced.started()
    before: Produced[None] | None = None

    def write(counted: futures.Future[StepFlops | None]) -> None:
        try:
            flops = counted.result()
            chosen = {**rung, 'flops': None if flops is None else [named, *dataclasses.astuple(flops)]}
            # Read as it stands, every write registered before this one done: the record its plan read may
            # be another's since, and the one it reads now this plan's already.
            if _cache.read_kept(path) != {'key': dict(key), 'rung': chosen}:
                keep_rung(path, key, chosen)
        except BaseException as failed:
            finished(failed)
        else:
            finished(None)

    def finished(failed: BaseException | None) -> None:
        if failed is None:
            written.set_result(None)
        else:
            written.set_exception(failed)
        with _WRITING_HELD:
            if _WRITING.get(path) is written:
                del _WRITING[path]

    def taken(counted: futures.Future[StepFlops | None]) -> None:
        try:
            begun_behind(functools.partial(write, counted), name="dew-rung-write", waiting=_waited)
        except BaseException as failed:
            finished(failed)

    # Registered and its write begun on the count, or neither: an interrupt landing between would leave a
    # write nothing ends, which the next read of `path` waits on (`recorded_rung`).
    with interrupts_held():
        with _WRITING_HELD:
            before, _WRITING[path] = _WRITING.get(path), written
        if before is None:
            flops.add_done_callback(taken)
        else:
            # Once the write registered before it is done, so the plan kept last is the record.
            before.add_done_callback(lambda _: flops.add_done_callback(taken))
    return written


def _waited() -> None:
    _log.info("the process's end waits for a rung record's write")


_WRITING: dict[Path, Produced[None]] = {}
"""The rung records this process writes as their step's count is done (`kept_counted`), by their paths,
the last registered of each until it is written, each written after the one registered before it: a read of
one (`recorded_rung`) waits for it, so a later plan in the process reads what an earlier one kept."""
_WRITING_HELD = threading.Lock()
