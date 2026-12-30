"""How a program compiles for its devices: XLA's compile of a lowering under the flags its target asks
(`targeted`: an offline compile for devices no run has tuned, the autotune cache read, CUB's fallbacks, a
deviceless convolution's picks), once a process where asked (`compiled_once`), within the compile slots the
process's CPU quota holds (`CompileSlots`, `compile_threads`), each attempt's outcome kept (`attempted`,
`attempts`). Certification's compiles and a run's read them alike (`report`)."""

import contextlib
import contextvars
import copy
import dataclasses
import functools
import hashlib
import importlib
import itertools
import json
import logging
import threading
import time
import weakref
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Executor, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Protocol

import jax
import jax.numpy as jnp
from jax._src import util as jax_util
from jax._src.interpreters import pxla
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import sdy, stablehlo

from dew import _cache, _records, communicators
from dew._coordination import Produced, produced
from dew._devices import RIME_PLATFORMS, deviceless, xla_flag
from dew._interrupts import interrupts_held, interrupts_let_compiling
from dew._waits import condition_told, condition_waited
from dew.nn.kernels import generation, refusals, targets
from dew.telemetry import hlo
from dew.telemetry.instrumentation import custom_call_kind

_log = logging.getLogger("dew.kernels")

COMPILES_SAID_EVERY = 60.0
"""The seconds between the lines naming each compile XLA has run longer than that (`InFlight`), so a compile
that never returns says which program it is (row 15392: cold compiles on A100s that waited in XLA for hours
with nothing written)."""


@dataclasses.dataclass
class _Running:
    """A compile `InFlight` holds: when it began, its program and options, when it is named next, and its
    end (a future its compile's thread resolves)."""

    began: float
    lowered: jax.stages.Lowered
    options: jax.stages.CompilerOptions | None
    due: float
    ended: Future[None] = dataclasses.field(default_factory=Future)
    named: str | None = None
    """Its program and every kernel XLA compiles of it (`_named`), read once, as it is first named."""


def _named(lowered: jax.stages.Lowered) -> str:
    """`lowered`'s module and the kernels of every custom call XLA compiles of it: each function's and each
    branch's, a run reaching it or not (`kernel_calls`' `unrun`), as a hang may sit in a kernel no run
    takes (a guarded attention's outlined branch)."""
    from dew.nn.kernels.lowered import kernel_calls

    module = lowered.compiler_ir(dialect="stablehlo")
    assert module is not None, "a lowered program always has its StableHLO module"
    with module.context:
        name = ir.StringAttr(module.operation.attributes["sym_name"]).value
    return f"{name}, its kernels {sorted({call.name for call in kernel_calls(lowered, unrun=True)})}"


class InFlight:
    """The compiles XLA runs in this process now (`xla_compiled`, each its own thread's), and a thread alive
    while any runs that names, in a warning, each every `every` seconds it runs: its program (its module),
    its kernels, its options (`Said`) and its seconds, so a compile that never returns names itself. It
    waits on the compiles' ends until the soonest is due, so it ends as the last one does. A program is read
    once, past its first `every` seconds in XLA, which JAX handed it serialized (`backend_compile_and_load`),
    so no thread reads its module beside XLA's; outside the lock, and named only where its compile was seen
    still running after that reading, said so of the moment it was seen, so a compile that ended meanwhile is
    never named stalled; written outside the lock, so no log handler holds a compile's start or end."""

    def __init__(self, every: float = COMPILES_SAID_EVERY) -> None:
        self.every = every
        self.running: dict[int, _Running] = {}
        self.numbered = itertools.count()
        self.lock = threading.Lock()
        self.watching = False

    @contextlib.contextmanager
    def compiling(self, lowered: jax.stages.Lowered,
                  options: jax.stages.CompilerOptions | None) -> Iterator[None]:
        """The block a compile of `lowered` under `options` runs in, named while it runs past `every`."""
        number, began = next(self.numbered), time.monotonic()
        held = _Running(began, lowered, options, began + self.every)
        with self.lock:
            self.running[number] = held
            if not self.watching:
                self.watching = True
                threading.Thread(target=self._watched, name="dew-compiles-watched", daemon=True).start()
        try:
            yield
        finally:
            with self.lock:
                del self.running[number]
            held.ended.set_result(None)

    def _watched(self) -> None:
        """Each compile named as it falls due, and due again `every` seconds on; ended where none runs."""
        while True:
            with self.lock:
                if not self.running:
                    self.watching = False
                    return
                ends = [held.ended for held in self.running.values()]
                waiting = min(held.due for held in self.running.values()) - time.monotonic()
            wait(ends, timeout=max(waiting, 0), return_when=FIRST_COMPLETED)
            with self.lock:
                now = time.monotonic()
                due = [(number, held) for number, held in self.running.items() if held.due <= now]
                for _, held in due:
                    held.due = now + self.every
            for number, held in due:
                if held.named is None:
                    held.named = _named(held.lowered)
                # Seen running under the lock its compile ends under, and said so of that moment outside it:
                # a log handler that blocks (a full stderr) or compiles holds no compile's start or end.
                with self.lock:
                    running, seen = number in self.running, time.monotonic()
                if running:
                    _log.warning("XLA was still compiling %s %.0f s in, its options %s", held.named,
                                 seen - held.began, Said(held.lowered, held.options))


_IN_FLIGHT = InFlight()


COMPILE_BYTES = 3 << 29
"""Default host RAM budgeted per worker when no lowered module is given (1.5 GiB, matching
`lowering_workers.WORKER_BYTES`)."""

MIN_COMPILE_BYTES = 64 << 20
"""Minimum host RAM reserved per concurrent XLA compile (64 MiB)."""

BYTES_PER_OP = 64 << 10
"""Initial host RAM estimate per StableHLO op (64 KiB/op), refined by measured solo-compile RSS growth."""


def _host_cpu_compile_slots() -> int:
    from dew import _pool

    return compile_threads(allowed=_pool.host_resources()[0])


def _cpu_compile_slots() -> int:
    scoped = _SLOTS.get()
    if scoped is not _COMPILE_SLOTS:
        return scoped.slot_limit()
    return _host_cpu_compile_slots()


def _host_available_memory() -> int:
    from dew import _pool

    return _pool.host_resources()[1]


def _host_process_memory() -> int:
    import psutil

    return int(psutil.Process().memory_info().rss)


def _peer_processes(*lowerings: jax.stages.Lowered) -> tuple[int, ...]:
    """Sorted live runtime process indices participating in compiling `lowerings`.
    Deviceless compile-only ahead targets (e.g. multi-host `compile_only_gpus`) compile locally on one
    process and never represent distributed voters."""
    from dew._coordination import pool_size

    if pool_size() <= 1:
        return ()
    return tuple(sorted({
        int(device.process_index)
        for lowered in lowerings
        for device in devices_of(lowered) or ()
        if not deviceless(device)
    }))


def is_collective(lowered: jax.stages.Lowered) -> bool:
    """Whether `lowered` spans devices across multiple processes (collective cache/autotune exchange)."""
    return len(_peer_processes(lowered)) > 1


def compile_bytes(lowered: jax.stages.Lowered, *, bytes_per_op: float = BYTES_PER_OP) -> int:
    """Estimated host RAM for compiling `lowered`, derived from its StableHLO op count."""
    ops = _requirements(lowered).ops if _mesh_computation(lowered) is not None else 0
    return max(MIN_COMPILE_BYTES, int(ops * bytes_per_op))


def compile_threads(group: Path | None = None, root: Path | None = None, *,
                    allowed: int | None = None) -> int:
    """The most programs `compiled_at_once` compiles at once, and launches `certifying_aside` compiles: half
    the CPUs this process may use (`cgroups.usable_cpus` over its cgroup `group` up to `root`, its own by
    default, and the CPUs it is `allowed`, its affinity by default), a compile threading its LLVM passes over
    about two, so more at once only slows each: a 4-vCPU container's two, a 72-core Grace's 36. A process
    allowed three CPUs or fewer compiles one at a time whatever its quota, which a quota can only lower: its
    cgroup's files are not read."""
    from dew import _cgroups as cgroups
    allowed = cgroups.allowed_cpus() if allowed is None else allowed
    if allowed < 4:
        return 1
    return max(1, cgroups.usable_cpus(group, cgroups.ROOT if root is None else root, allowed=allowed) // 2)


def compile_workers(*, per_compile: int = COMPILE_BYTES,
                    resources: Callable[[], tuple[int, int]] | None = None) -> int:
    """Host-thread concurrency for parallel XLA compiles, bounded by both this process's share of the host's
    CPUs (`compile_threads`) and its share of available host/cgroup memory (`dew._pool.host_resources`,
    `per_compile` per concurrent compile), at least one."""
    if resources is None and (scoped := _SLOTS.get()) is not _COMPILE_SLOTS:
        by_cpu = scoped.slot_limit()
        if by_cpu <= 1 or per_compile <= 0 or scoped._available_memory is None:
            return max(1, by_cpu)
        return max(1, min(by_cpu, scoped._available_memory() // per_compile))
    from dew import _pool

    cpus, memory = _pool.host_resources() if resources is None else resources()
    by_cpu = compile_threads(allowed=cpus)
    if by_cpu <= 1 or per_compile <= 0:
        return 1
    return max(1, min(by_cpu, memory // per_compile))


@dataclasses.dataclass(frozen=True)
class Attempt:
    """A program's first compile (`attempted`): its executable, or the error XLA raised of it, which its
    settlement raises in its caller's turn (`settled`) where it is no refusal of a Triton kernel asking
    a block's resources past its own (`resources_asked`)."""

    executable: jax.stages.Compiled | None
    error: Exception | None = None
    """A `jax.errors.JaxRuntimeError` (which JAX names as a value, no type), or an `Untuned` or a
    `CompiledOnDevice` refusal of a compile for a device to run: each its own program's, so a caller of
    several (`attempts`) knows which raised it."""


def attempted(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None) -> Attempt:
    """`lowered` compiled once under `options`: XLA's compile alone, which reads and writes nothing of this
    process's but the executable it makes and the persistent compilation cache, so a thread of its own
    runs it (`compiled_at_once`); its kernels' binaries are read where it is kept (`settled`), in its
    caller's thread, as reading them walks the executable's MLIR (`binaries`), which two threads at once
    failed in (a Qwen3.5-4B step and its sampled step for a compile-only H100: `MLIRError: Failure while
    executing pass pipeline`)."""
    try:
        return Attempt(xla_compiled(lowered, options))
    # `Untuned` and its `CompiledOnDevice`, the latter raised before XLA compiles, held as XLA's own errors
    # are (the review of 3606, F3: one escaped several compiles unnamed).
    except (jax.errors.JaxRuntimeError, Untuned) as error:
        return Attempt(None, error)


AUTOTUNE_CACHE_REQUIRED = "https://openxla.org/gpu/autotune_cache_hit_required/"
"""The payload XLA's NotFound carries where a compile without a device, every tuned choice required from the
autotune cache, meets an instruction no device run has tuned yet (`kAutotuneCacheRequiredErrorPayloadKey`,
autotuner_status_key.h; config_assigner.cc's, the instruction its value), kept through the configs' failure
wrapping it, as JAX's runtime error holds each payload by its key (`JaxRuntimeError.payloads`)."""


KERNEL_RESOURCE_EXCEEDED = "https://openxla.org/gpu/kernel_resource_exceeded/"
"""The payload XLA's ResourceExhausted carries where a kernel of a program asks more of a resource than a
block of its GPU holds (`kKernelResourceExceededPayloadKey`; error_payloads.proto's `KernelResourceExceeded`,
its value: the kernel as its compile names it, and each resource it needs, requested and available), as
JAX's runtime error holds each payload by its key (`JaxRuntimeError.payloads`, `resources_asked`)."""


MEMORY_ALLOCATION_FAILURE = "tf-allocator-allocation-error"
"""The payload XLA's RESOURCE_EXHAUSTED carries where an allocation failed for want of memory
(`kMemoryAllocationFailurePayloadKey`; error_payloads.proto's `MemoryAllocationFailure`, its value: the
device, the bytes asked, whether the memory was the host's, and the allocator), the CUDA driver's out of
memory among them."""

AUTOTUNE_EXHAUSTED = "https://openxla.org/gpu/autotune_exhausted/"
"""The payload XLA's NOT_FOUND carries where a GPU autotuner found no config to pick
(`kAutotuneExhaustedPayloadKey`; error_payloads.proto's `AutotuneExhausted`, its value: each config it tried,
the outcome of its profiling and whether that ran out of device memory, and each backend excluded beside
them)."""


def payload_type(key: str) -> type:
    """The message class of the payload XLA keys `key`, from the schema its bindings state
    (`error_payloads_descriptor`, `error_payload_messages`)."""
    # XLA's bindings, which state no Python types, read as `instrumentation` reads them.
    bindings = importlib.import_module("jaxlib._jax")
    return _payloads().classes[bindings.error_payload_messages[key]]


@functools.cache
def _payloads() -> hlo.Schema:
    """The schema of XLA's error payloads, as its bindings state it, its classes held (`hlo.schema`)."""
    return hlo.schema([importlib.import_module("jaxlib._jax").error_payloads_descriptor()])


def _payload(payloads: Mapping[str, bytes], key: str):
    """The payload XLA keyed `key` among an error's `payloads` (`JaxRuntimeError.payloads`), read as its
    message (`payload_type`); None where the error carries none: what XLA states of a failure beside its
    message, read instead of the message's text."""
    return payload_type(key).FromString(payloads[key]) if key in payloads else None


def out_of_device_memory(code: str, payloads: Mapping[str, bytes], devices: Sequence) -> bool:
    """Whether a refusal, by its status `code` and the causes it states beside its message (`payloads`,
    `JaxRuntimeError.payloads`), is the memory of the `devices` it was on run out: an allocation failure of a
    device (`MEMORY_ALLOCATION_FAILURE`, not the host's), wherever XLA met it, the CUDA driver's among them; a
    GPU autotuner that found no config to pick (NOT_FOUND, `AUTOTUNE_EXHAUSTED`) where it tried configs and
    every one ran out of the device's memory as it ran; or, on a TPU or a GPU Rime's PJRT plugin runs, whose
    runtimes state no cause, its status RESOURCE_EXHAUSTED. XLA's refusal of a kernel on a GPU for registers
    or for a block's resources states none, and is no memory refusal; nor is an autotuner's config that
    failed to compile, failed its redzone check or gave wrong results, or a backend excluded beside them. The
    devices are the refused program's own: a server may prefill on one platform's beside another's."""
    if (failure := _payload(payloads, MEMORY_ALLOCATION_FAILURE)) is not None:
        return not failure.host
    if code == "NOT_FOUND" and (exhausted := _payload(payloads, AUTOTUNE_EXHAUSTED)) is not None:
        return bool(exhausted.candidates) and all(
            candidate.outcome == exhausted.EXECUTION_FAILED and candidate.out_of_memory
            for candidate in exhausted.candidates)
    # A program runs on one platform's devices.
    return code == "RESOURCE_EXHAUSTED" and any(
        device.platform in ("tpu", *RIME_PLATFORMS) for device in devices)


class OutOfDeviceMemory(jax.errors.JaxRuntimeError):
    """A program its devices refused for their memory (`out_of_device_memory`) as it was compiled for them or
    loaded onto them, said where the program is at hand (`refusals_told`), for a caller of several, over
    several meshes, to take as the room it has: raised from the runtime's own error, whose status `code` and
    causes (`payloads`) it states."""

    def __init__(self, said: str, code: str, payloads: Mapping[str, bytes]) -> None:
        super().__init__(said)
        self._stated = code, payloads

    @property
    def error_code_string(self) -> str:
        return self._stated[0]

    @property
    def payloads(self) -> Mapping[str, bytes]:
        return self._stated[1]


@contextlib.contextmanager
def refusals_told(devices: Sequence) -> Iterator[None]:
    """A block that compiles one program for `devices`, or loads it onto them: their refusal of it for their
    memory is raised as one (`OutOfDeviceMemory`)."""
    try:
        yield
    except jax.errors.JaxRuntimeError as error:
        if not out_of_device_memory(error.error_code_string, error.payloads, devices):
            raise
        raise OutOfDeviceMemory(str(error), error.error_code_string, error.payloads) from error


def resources_asked(payloads: Mapping[str, bytes]) -> dict[str, int]:
    """What a kernel of the program XLA refused asked past a block's of each resource it names
    (`KernelResourceExceeded`'s needs, by name: 'SHARED_MEMORY_BYTES', 'TENSOR_MEMORY_COLUMNS'), read from the
    refusal's payload among its error's `payloads` (`KERNEL_RESOURCE_EXCEEDED`); empty where none states
    one. The one reader of that payload: certification, tuning and the compile-only harness read it here."""
    if (exceeded := _payload(payloads, KERNEL_RESOURCE_EXCEEDED)) is None:
        return {}
    return {need.DESCRIPTOR.fields_by_name["resource"].enum_type.values_by_number[need.resource].name:
            need.requested for need in exceeded.needs}



class Untuned(RuntimeError):
    """A compile without a device for a device to run (`for_devices`: a job's prepare,
    `dew.training.targets.AheadTarget`) met an instruction no device run has tuned yet (`untuned`): the
    program (`lowered`) is not preparable until one has, and its run compiles it on the device,
    which tunes it for the next. No memory refusal: the plan's search stops at it."""

    def __init__(self, said: str, lowered: jax.stages.Lowered):
        super().__init__(said)
        self.lowered = lowered


class CompiledOnDevice(Untuned):
    """A compile without a device for a device to run met a choice only the device makes (`at_run_time`):
    the programs it names (`programs`; the compile's own where it names none) are not preparable at all, and
    their run compiles each on its GPU, which picks every choice itself. Refused before XLA compiles, so no
    executable leaving the choice to run time reaches the persistent cache under the key the run's own
    compile reads. An `Untuned` by intent: each says a choice the device's own compile makes, where a
    handler of either compiles the program on its device; one naming how to tune it catches this first."""

    def __init__(self, lowered: jax.stages.Lowered, programs: Sequence[str] = ()):
        super().__init__("a cuDNN convolution compiled without its GPU leaves its algorithm to run time "
                         "(DEVICELESS_CONVOLUTION_PICKS): compiled on its GPU"
                         + (f" ({', '.join(programs)})" if programs else ""), lowered)
        self.programs = tuple(programs)


DEVICELESS_CONVOLUTION_PICKS = False
"""Whether this jaxlib's compile without a device (`deviceless`) can carry a cuDNN convolution's algorithm.
It cannot: a compile-only GPU has no cuDNN to ask, so the convolution keeps algorithm -1, which cuDNN picks
at run time, and on an A100 not the same each run (row 7941's UNet fp32 cell, two runs of one executable
apart). XLA records no convolution's pick to read instead: on the A100 a device compile measuring among
deterministic algorithms (deterministic ops off, autotuner at level 4) wrote nothing to its per-fusion
autotune cache in UPDATE mode, and an empty autotune results dump, while every device compile, level 0 to 4,
picked the same algorithms and ran bit for bit (jaxlib 0.12, UB-PICKS2-a100, 11-19). A jaxlib that stores
them (row 8527) retires `at_run_time`'s refusal."""


def at_run_time(lowered: jax.stages.Lowered) -> bool:
    """Whether `lowered`, compiled for its target, leaves a choice to run time that its device's own compile
    makes: a convolution, which XLA's GPU compiles to a cuDNN call, compiled for compile-only GPUs
    (`DEVICELESS_CONVOLUTION_PICKS`). Read from its StableHLO before XLA compiles it."""
    devices = target_devices(lowered)
    if DEVICELESS_CONVOLUTION_PICKS or not devices or not deviceless(next(iter(devices))):
        return False
    return _requirements(lowered).convolution


def _mesh_computation(lowered: jax.stages.Lowered) -> pxla.MeshComputation | None:
    computation = lowered._lowering
    return computation if isinstance(computation, pxla.MeshComputation) else None


def devices_of(lowered: jax.stages.Lowered) -> Sequence | None:
    """The ordered devices of the lowering, on any backend."""
    computation = _mesh_computation(lowered)
    return None if computation is None else computation._device_list


def target_devices(lowered: jax.stages.Lowered) -> Sequence | None:
    """The GPUs `lowered` compiles for, None where it compiles for none."""
    devices = devices_of(lowered)
    return None if devices is None or next(iter(devices)).platform != "gpu" else devices


def args_target_gpu(leaves: Sequence, shardings: tuple = ()) -> bool:
    """Whether dynamic call `leaves` and `shardings` (already unwrapped via `unlaid`) target a GPU,
    matching `restarts.place` (`uncommitted` arrays skipped, `Tracer` checked before `jax.Array`,
    `AbstractMesh` and trace contexts routed through `generation.backend()`)."""
    from jax._src import core as jax_core, mesh as mesh_lib
    from jax.sharding import AbstractMesh, NamedSharding

    saw_abstract = False
    for leaf in leaves:
        if isinstance(leaf, jax_core.Tracer):
            sharding = jax.typeof(leaf).sharding
        elif isinstance(leaf, jax.Array):
            if not leaf.committed:
                continue
            sharding = leaf.sharding
        elif isinstance(leaf, jax.ShapeDtypeStruct):
            sharding = leaf.sharding
        else:
            continue
        if isinstance(sharding, NamedSharding) and isinstance(sharding.mesh, AbstractMesh):
            saw_abstract = True
            continue
        if isinstance(sharding, jax.sharding.Sharding):
            for dev in sharding.device_set:
                return dev.platform == "gpu"
    for held in jax.tree.leaves(shardings):
        if isinstance(held, NamedSharding) and isinstance(held.mesh, AbstractMesh):
            saw_abstract = True
            continue
        if isinstance(held, jax.sharding.Sharding):
            for dev in held.device_set:
                return dev.platform == "gpu"
    if not saw_abstract and jax_core.trace_state_clean():
        around = mesh_lib.get_concrete_mesh()
        if around is not None and not around.empty:
            return next(iter(around.devices.flat)).platform == "gpu"
    return generation.backend() == "gpu"


def overrides(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None) -> dict:
    """XLA receives the jit's embedded options followed by explicit per-compile `options`
    (last-value-wins per `pxla.MeshComputation.compile`), with any active ambient scope
    (`options.effective_compiler_options`) overriding embedded non-explicit keys and unioning
    `DISABLED_PASSES` / `BACKEND_OPTIONS`. A lowered module alone omits all three."""
    from dew.nn.kernels import options as kernel_options

    computation = _mesh_computation(lowered)
    embedded = {} if computation is None else dict(computation._compiler_options_kvs)
    explicit = options or {}
    values = {**embedded, **explicit}
    ambient = kernel_options.effective_compiler_options(gpu=target_devices(lowered) is not None)
    return kernel_options.merged(values, ambient, explicit) if ambient else values


def option_key(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None) -> str:
    """A stable fingerprint of the effective options, distinguishing byte profiles from strings."""
    from dew.nn.kernels.options import compiler_policy

    values = overrides(lowered, options)
    effort, settings = compiler_policy(values)
    values.update(effort)
    fields = sorted((name, repr(value)) for name, value in values.items())
    # Rime takes these options on its module, not in XLA's option map. They still decide
    # the executable in memory, in a plan and in a saved program.
    if linked := stated_links(lowered):
        _, rates = linked
        fields.append((RIME_LINKS, repr(rates)))
    if settings:
        return json.dumps((fields, settings))
    return json.dumps(fields) if fields else ""


def _applied(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None
             ) -> jax.stages.CompilerOptions:
    """Pass a mapping even for defaults. MeshComputation.compile(None) reuses the first
    executable on the lowering itself. Its next cache keys on trace_context and explicit
    options, but JAX leaves effort and rematerialization out of trace_context."""
    from jax._src import compiler, config

    from dew.nn.kernels.options import DISABLED_PASSES, compiler_policy

    values = overrides(lowered, options)
    effort, _ = compiler_policy(values)
    applied = dict(options or {})
    applied.update(effort)
    if not config.enable_remat_opt_pass.value:
        disabled = compiler.CompileOptions().executable_build_options.debug_options.xla_disable_hlo_passes
        disabled = ",".join((disabled, values.get(DISABLED_PASSES, "")))
        applied[DISABLED_PASSES] = compiler._add_disabled_hlo_pass(disabled, "rematerialization")
    return applied


def untuned(code: str, payloads: Mapping[str, bytes]) -> bool:
    """Whether XLA refused a deviceless compile for want of a tuned result: its NotFound (`code`) carrying the
    autotune cache's payload (`AUTOTUNE_CACHE_REQUIRED` among `payloads`), whatever its message says."""
    return code == "NOT_FOUND" and AUTOTUNE_CACHE_REQUIRED in payloads


_CHANGED = threading.Condition(threading.RLock())
"""Held to read or change who holds a compile slot (`CompileSlots`), and what a step waits on (`Behind`),
each change waking waits via `dew._waits.condition_told` (`_woken`)."""


class Behind[T](Produced[T]):
    """What work that no step waits on leaves (`behind`): once one waits on it (`ended`, for its result or its
    failure among them), the work's compiles are a step's own (`CompileSlots`), as are those of the work it
    is part of (`within`, held while it runs by that work alone: a program holds its compile for the
    process, and must not hold with it what a server's work left). Waited on as an interrupt lands
    (`Produced`), its wait said before it blocks (row 20854)."""

    def __init__(self, within: "Behind | None" = None) -> None:
        super().__init__()
        self.awaited, self.within = False, (lambda: None) if within is None else weakref.ref(within)

    def _waited_on(self) -> None:
        # The waiting thread's, the main one among them: `_CHANGED` taken with interrupts held.
        with interrupts_held():
            if not self.done():
                with _CHANGED:
                    self.awaited = True
                    _woken()
                if (within := self.within()) is not None:
                    within._waited_on()

    def ended(self, timeout: float | None = None) -> bool:
        self._waited_on()
        return super().ended(timeout)


_BEHIND: contextvars.ContextVar[Behind | None] = _cache.untraced(
    contextvars.ContextVar("dew_compiles_behind", default=None))


@contextlib.contextmanager
def behind(leaves: Behind) -> Iterator[None]:
    """Work no step waits on, until one waits on what it `leaves`: each compile within the block, on this
    thread or one it starts, takes a slot only where one is free, and holds none from a compile a step waits
    on (`CompileSlots`)."""
    with _records.scoped(_BEHIND, leaves):
        yield


def reserved() -> Behind:
    """What a program's compile begun here leaves, part of the work behind the steps it is begun in."""
    return Behind(_BEHIND.get())


@dataclasses.dataclass(eq=False)
class _Cancel:
    """Identity-tracked cancellation token read and updated under `_CHANGED` with interrupts held."""

    stopped: bool = False


_CANCELLED: contextvars.ContextVar[_Cancel | None] = _cache.untraced(
    contextvars.ContextVar("dew_compile_cancelled", default=None))


class _Skipped(Exception):
    """Internal signal that a queued speculative compile was cancelled before entering XLA."""


@contextlib.contextmanager
def _cancellable(cancel: _Cancel) -> Iterator[None]:
    with _records.scoped(_CANCELLED, cancel):
        yield


class SlotTicket:
    """An already-admitted CPU slot and host-RAM reservation transferable across threads (`acquire`)."""

    def __init__(self, slots: "CompileSlots", reserved: int, *, behind: bool) -> None:
        self._slots, self._reserved, self._behind = slots, reserved, behind
        self._released = False

    def _release_locked(self) -> bool:
        """Release this ticket's counters while the caller holds `_CHANGED`; return whether it changed."""
        if self._released:
            return False
        self._released = True
        if self._behind:
            self._slots._behind -= 1
        else:
            self._slots._waited -= 1
        self._slots._reserved = max(0, self._slots._reserved - self._reserved)
        if self._slots._total_active() == 0:
            self._slots._reset_wave_if_idle_locked()
        elif self._slots._process_memory is not None:
            # Advance the RSS baseline so a completed compile's retained executable/allocator pages
            # never credit a still-running sibling's unallocated reservation.
            self._slots._rss_baseline = self._slots._process_memory()
        return True

    def release(self) -> None:
        """Release this reservation exactly once (`interrupts_held`, `_CHANGED`)."""
        with interrupts_held(), _CHANGED:
            if self._release_locked():
                _woken()


_ADMITTED: contextvars.ContextVar[SlotTicket | None] = _cache.untraced(
    contextvars.ContextVar("dew_compile_ticket", default=None))


@contextlib.contextmanager
def using_ticket(ticket: SlotTicket) -> Iterator[None]:
    """Bind an already-acquired `SlotTicket` for `xla_compiled` to use directly, releasing on exit."""
    try:
        with _records.scoped(_ADMITTED, ticket):
            yield
    finally:
        ticket.release()


type OrderKey = tuple[int, str, str]
"""Cross-rank identical priority key ordering concurrent collective streams `(priority, stream, tag)`."""


class AgreeAll(Protocol):
    """Cross-rank 3-bit vote returning `(all_acquired, all_fits_committed, any_cancelled)`."""

    def __call__(self, phase: str, *, acquired: bool, fits_committed: bool,
                 cancelled: bool = False) -> tuple[bool, bool, bool]: ...


def _agree_all(phase: str, *, acquired: bool, fits_committed: bool,
               cancelled: bool = False) -> tuple[bool, bool, bool]:
    from dew._coordination import agreed_values, participants

    if len(participants()) <= 1:
        return acquired, fits_committed, cancelled
    _, votes = agreed_values(phase, lambda: (acquired, fits_committed, cancelled),
                             lambda triple: [triple[0], triple[1], triple[2]])
    return (all(isinstance(vote, list) and bool(vote[0]) for vote in votes),
            all(isinstance(vote, list) and bool(vote[1]) for vote in votes),
            any(isinstance(vote, list) and bool(vote[2]) for vote in votes))


def _collective_tag(lowered: jax.stages.Lowered, peers: tuple[int, ...]) -> str:
    """Rank-identical job identity excluding local capacity/early-exit options (such as `LIMIT_EXIT`)."""
    return f"{peers}:{_program_identity(lowered)}" if len(peers) > 1 else ""


def _collective_admit_stream(order_key: OrderKey) -> str:
    digest = hashlib.blake2b(
        f"{order_key[0]}\0{order_key[1]}\0{order_key[2]}".encode(), digest_size=16,
    ).hexdigest()
    return f"compile-admit/{digest}"


def _collective_vote(
    order_key: OrderKey, *, peers: tuple[int, ...] | None, agree_all: AgreeAll | None = None,
) -> AgreeAll:
    """Build a rank-scoped, stream-isolated 3-bit vote for `CompileSlots.acquire_collective`."""
    voter = _agree_all if agree_all is None else agree_all
    admit_stream = "" if agree_all is not None else _collective_admit_stream(order_key)

    def vote(phase: str, *, acquired: bool, fits_committed: bool,
             cancelled: bool = False) -> tuple[bool, bool, bool]:
        if peers is not None and len(peers) <= 1:
            return acquired, fits_committed, cancelled
        from dew._coordination import agreeing_apart, within

        with (contextlib.nullcontext() if peers is None else within(peers),
              agreeing_apart(admit_stream) if admit_stream else contextlib.nullcontext()):
            return voter(phase, acquired=acquired, fits_committed=fits_committed, cancelled=cancelled)

    return vote


class Admission:
    """Staging-to-completion handoff for an asynchronous collective compile (`engine.compiled_behind`).

    The calling thread awaits `ready.ended()` instead of full XLA compilation. Every collective ticket
    acquisition — both the first phase (before `ready` wakes) and any larger subsequent phase — goes through
    `CompileSlots.acquire_collective` with a rank-identical `order_key` so concurrent pooled streams and
    foreground compiles break symmetry identically on every rank without deadlocking, livelocking, or
    exceeding host RAM. Subsequent compiles fitting inside the held reservation reuse the ticket directly;
    `close` releases any held ticket and wakes `ready` if no collective compile ran."""

    def __init__(self, *, force_collective: bool = False,
                 order_key: tuple[int, str] = (1, ""),
                 agree_all: AgreeAll | None = None) -> None:
        self.ready: Produced[None] = Produced()
        self.force_collective = force_collective
        self.order_key = order_key
        self._agree_all = agree_all
        self.ticket: SlotTicket | None = None
        self._lock = threading.Lock()

    def _commit(self, ticket: SlotTicket) -> None:
        with interrupts_held(), self._lock:
            self.ticket = ticket
            if not self.ready.done():
                self.ready.set_result(None)

    def acquire_for(self, slots: "CompileSlots", need: int, *,
                    peers: tuple[int, ...] | None = None, tag: str = "") -> SlotTicket:
        """Return the active ticket if it covers `need`; otherwise atomically register this stream's
        `order_key`, release any smaller prior ticket, and admit a fresh collective ticket through
        `slots.acquire_collective`."""
        held: SlotTicket | None = None
        try:
            with interrupts_held(), self._lock:
                held = self.ticket
                if held is not None and held._reserved >= need:
                    return held
                self.ticket = None
            full_key: OrderKey = (self.order_key[0], self.order_key[1], tag)
            return slots.acquire_collective(
                reserved=need, order_key=full_key,
                vote=_collective_vote(full_key, peers=peers, agree_all=self._agree_all),
                on_commit=self._commit, replace=held,
            )
        except BaseException:
            if held is not None:
                held.release()
            raise

    def release_ticket(self) -> None:
        """Release any held ticket early (e.g. before draining spawned local compiles in a mixed batch)."""
        with interrupts_held(), self._lock:
            ticket, self.ticket = self.ticket, None
        if ticket is not None:
            ticket.release()

    def close(self) -> None:
        """Release any held ticket and wake the caller if no collective compile ran."""
        with interrupts_held(), self._lock:
            ticket, self.ticket = self.ticket, None
            if not self.ready.done():
                self.ready.set_result(None)
        if ticket is not None:
            ticket.release()


_ADMISSION: contextvars.ContextVar[Admission | None] = _cache.untraced(
    contextvars.ContextVar("dew_compile_admission", default=None))


@contextlib.contextmanager
def admitting_behind(admission: Admission) -> Iterator[None]:
    """Scope an `Admission` handoff for an async collective worker, releasing on exit."""
    try:
        with _records.scoped(_ADMISSION, admission):
            yield
    finally:
        admission.close()


class CompileSlots:
    """Single owner of this process's compile CPU slots and host-RAM reservations.

    Every compile — foreground, background (`behind`), and multi-process (`collective`) — obeys both the CPU
    slot cap (`_active() < _slots`) and conservative whole host-RAM reservations (`_fits_memory(need)`), with
    a lone compile (`_active() == 0`) always admitted. Callers launching asynchronous collective compiles
    (`begun.compiling`, `engine.compiled_behind`) hand off an admitted `SlotTicket` before XLA runs so no
    two ranks can admit conflicting collective jobs in opposite order. Queued speculative (`behind` +
    `_CANCELLED`) compiles abort cleanly via `_Skipped` before entering XLA when cancelled.
    """

    def __init__(
        self, capacity: Callable[[], int], *,
        available_memory: Callable[[], int] | None = None,
        process_memory: Callable[[], int] | None = None,
    ):
        self._slots, self._waited, self._behind, self._waiting = 1, 0, 0, 0
        self._capacity: Callable[[], int] | None = capacity
        self._available_memory = available_memory
        self._process_memory = process_memory
        self._wave_available: int | None = None
        self._rss_baseline: int | None = None
        self._reserved = 0
        self._tentative_active = 0
        self._tentative_reserved = 0
        self._pending_collective: dict[int, tuple[OrderKey, int, bool]] = {}
        self._pending_id = itertools.count()

    def slot_limit(self) -> int:
        """Resolved CPU slot capacity of this owner."""
        with interrupts_held(), _CHANGED:
            if self._capacity is not None:
                self._slots, self._capacity = max(1, self._capacity()), None
            return self._slots

    def estimate(self, lowered: jax.stages.Lowered) -> int:
        """Return conservatively estimated host RAM bytes for compiling `lowered`."""
        return compile_bytes(lowered)

    def _active(self) -> int:
        return self._waited + self._behind

    def _total_active(self) -> int:
        return self._waited + self._behind + self._tentative_active

    def _total_reserved(self) -> int:
        return self._reserved + self._tentative_reserved

    def _ensure_slots_locked(self) -> None:
        """Resolve lazy CPU slot capacity once any compile is active (`_CHANGED` held)."""
        if self._total_active() >= self._slots and self._capacity is not None:
            self._slots, self._capacity = max(1, self._capacity()), None

    def _anchor_wave_locked(self) -> None:
        """Anchor wave headroom and process RSS at idle (`_total_active() == 0`) so live allocations of
        active compiles are never double-charged while external memory shrinks remain deducted."""
        if self._total_active() == 0:
            if self._available_memory is not None:
                self._wave_available = self._available_memory()
            if self._process_memory is not None:
                self._rss_baseline = self._process_memory()

    def _reset_wave_if_idle_locked(self) -> None:
        if self._total_active() == 0:
            self._wave_available = None
            self._rss_baseline = None

    def _fits_budget_locked(self, reserved_total: int, need: int) -> bool:
        if self._available_memory is None or need <= 0:
            return True
        live = self._available_memory()
        if self._wave_available is None:
            self._wave_available = live
        spent = 0
        if self._process_memory is not None and self._reserved > 0:
            rss = self._process_memory()
            if self._rss_baseline is None or rss < self._rss_baseline:
                self._rss_baseline = rss
            spent = min(self._reserved, rss - self._rss_baseline)
        remaining_reserved = reserved_total - spent
        return (self._wave_available >= reserved_total + need
                and live >= remaining_reserved + need)

    def _fits_memory(self, need: int) -> bool:
        return self._fits_budget_locked(self._reserved, need)

    def _fits_committed(self, need: int) -> bool:
        self._ensure_slots_locked()
        return self._active() == 0 or (self._active() < self._slots and self._fits_memory(need))

    def _fits_with_tentative(self, need: int) -> bool:
        self._ensure_slots_locked()
        total_active = self._total_active()
        if total_active == 0:
            return True
        if total_active >= self._slots:
            return False
        return self._fits_budget_locked(self._total_reserved(), need)

    def _ordered_ready(self, need: int, order_key: OrderKey) -> bool:
        if not self._fits_with_tentative(need):
            return False
        # Yield only to a globally eligible higher-priority pending collective that fits committed work, so a
        # large job blocked on any peer never head-of-line blocks a smaller job that fits on every rank.
        return not any(
            eligible and other_key < order_key and self._fits_committed(other_need)
            for other_key, other_need, eligible in self._pending_collective.values()
        )

    def _drop_tentative_locked(self, need: int) -> None:
        self._tentative_active -= 1
        self._tentative_reserved = max(0, self._tentative_reserved - need)
        self._reset_wave_if_idle_locked()

    def _commit_tentative_locked(self, need: int, token: int) -> SlotTicket:
        """Promote a tentative collective reservation to committed (`_CHANGED` held)."""
        self._tentative_active -= 1
        self._tentative_reserved = max(0, self._tentative_reserved - need)
        self._waited += 1
        self._reserved += need
        self._pending_collective.pop(token, None)
        ticket = SlotTicket(self, need, behind=False)
        _woken()
        return ticket

    def acquire_collective(
        self, *, reserved: int, order_key: OrderKey, vote: AgreeAll,
        on_commit: Callable[[SlotTicket], None] | None = None,
        replace: SlotTicket | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> SlotTicket:
        """Admit any collective compile (foreground or background, first or later phase) across all
        participating ranks via globally-eligible priority-ordered two-phase commit with rank-agreed
        pre-XLA cancellation."""
        need = max(0, reserved)
        with interrupts_held(), _CHANGED:
            self._ensure_slots_locked()
            token = next(self._pending_id)
            self._pending_collective[token] = (order_key, need, True)
            if replace is not None:
                replace._release_locked()
            _woken()
        committed_ticket: SlotTicket | None = None
        tentative = False
        try:
            while True:
                with interrupts_held(), _CHANGED:
                    stopped = cancelled is not None and cancelled()
                    fits_committed = self._fits_committed(need)
                    if not stopped and self._ordered_ready(need, order_key):
                        self._anchor_wave_locked()
                        self._tentative_active += 1
                        self._tentative_reserved += need
                        _woken()
                        tentative = True
                all_acquired, all_fits_committed, any_cancelled = vote(
                    "collective compile admission", acquired=tentative,
                    fits_committed=fits_committed, cancelled=stopped)
                if any_cancelled:
                    raise _Skipped
                if all_acquired:
                    assert tentative
                    with interrupts_held():
                        with _CHANGED:
                            tentative = False
                            committed_ticket = self._commit_tentative_locked(need, token)
                        if on_commit is not None:
                            on_commit(committed_ticket)
                    break
                with interrupts_held(), _CHANGED:
                    acquired_here = tentative
                    if tentative:
                        self._drop_tentative_locked(need)
                        tentative = False
                    if not all_fits_committed:
                        self._pending_collective[token] = (order_key, need, False)
                    _woken()
                if not all_fits_committed:
                    with interrupts_held(), _CHANGED:
                        if not self._fits_committed(need) and not (cancelled is not None and cancelled()):
                            _waited_for(lambda: self._fits_committed(need)
                                        or (cancelled is not None and cancelled()))
                elif not acquired_here:
                    with interrupts_held(), _CHANGED:
                        _waited_for(
                            lambda: self._ordered_ready(need, order_key)
                            or not self._fits_committed(need)
                            or (cancelled is not None and cancelled()))
                _, _, retry_cancelled = vote(
                    "collective compile retry", acquired=True, fits_committed=True,
                    cancelled=cancelled is not None and cancelled())
                if retry_cancelled:
                    raise _Skipped
                with interrupts_held(), _CHANGED:
                    self._pending_collective[token] = (order_key, need, True)
                    _woken()
        except BaseException:
            if committed_ticket is not None:
                committed_ticket.release()
            raise
        finally:
            with interrupts_held(), _CHANGED:
                changed = False
                if tentative:
                    self._drop_tentative_locked(need)
                    changed = True
                if self._pending_collective.pop(token, None) is not None:
                    changed = True
                if changed:
                    _woken()
        assert committed_ticket is not None
        return committed_ticket

    def acquire_for_lowered(
        self, lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None = None, *,
        reserved: int | None = None, agree_all: AgreeAll | None = None,
    ) -> SlotTicket:
        """Admit a foreground collective lowering through the single `acquire_collective` owner."""
        from dew._coordination import agreement_stream

        need = self.estimate(lowered) if reserved is None else reserved
        peers = _peer_processes(lowered)
        tag = _collective_tag(lowered, peers)
        order_key: OrderKey = (0, agreement_stream() or "", tag)
        return self.acquire_collective(
            reserved=need, order_key=order_key,
            vote=_collective_vote(order_key, peers=peers or None, agree_all=agree_all),
        )

    @contextlib.contextmanager
    def held_collective(
        self, *, reserved: int, order_key: OrderKey,
        peers: tuple[int, ...] | None = None, agree_all: AgreeAll | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[None]:
        """Hold and bind an ordered collective `SlotTicket` for the block (`acquire_collective`)."""
        ticket: SlotTicket | None = None
        try:
            with interrupts_held():
                ticket = self.acquire_collective(
                    reserved=reserved, order_key=order_key,
                    vote=_collective_vote(order_key, peers=peers, agree_all=agree_all),
                    cancelled=cancelled,
                )
            with _records.scoped(_ADMITTED, ticket):
                yield
        finally:
            if ticket is not None:
                ticket.release()

    def acquire(self, *, reserved: int = 0) -> SlotTicket:
        """Acquire a transferable local `SlotTicket` enforcing CPU and host-RAM budgets."""
        leaves = _BEHIND.get()
        cancelled = _CANCELLED.get()
        need = max(0, reserved)
        ticket: SlotTicket | None = None
        try:
            with interrupts_held(), _CHANGED:
                # One compile fits on every host. Read the quota only when another compile wants its slot.
                self._ensure_slots_locked()
                if leaves is not None:
                    _waited_for(lambda: leaves.awaited
                                or (cancelled is not None and cancelled.stopped)
                                or (self._waiting == 0 and self._fits_with_tentative(need)))
                    if not leaves.awaited and cancelled is not None and cancelled.stopped:
                        raise _Skipped
                behind = leaves is not None and not leaves.awaited
                try:
                    if behind:
                        self._anchor_wave_locked()
                        self._behind += 1
                    else:
                        self._waiting += 1
                        try:
                            _waited_for(lambda: self._fits_with_tentative(need))
                        finally:
                            self._waiting -= 1
                        self._anchor_wave_locked()
                        self._waited += 1
                    self._reserved += need
                finally:
                    # Each change, a slot taken or a wait's place given up as an interrupt ends it:
                    # every wait looks again, one behind the steps that waited for no step's compile.
                    _woken()
                ticket = SlotTicket(self, need, behind=behind)
        except BaseException:
            if ticket is not None:
                ticket.release()
            raise
        return ticket

    @contextlib.contextmanager
    def held(self, *, reserved: int = 0) -> Iterator[None]:
        """Hold a local CPU slot and host-RAM reservation for the block (`interrupts_held`, `_waited_for`)."""
        with interrupts_held():
            ticket = self.acquire(reserved=reserved)
            try:
                yield
            finally:
                ticket.release()


def _woken() -> None:
    """Wake every slot wait (`_waited_for`); called holding `_CHANGED`."""
    condition_told(_CHANGED)


def _waited_for(ready: Callable[[], bool]) -> None:
    """Wait, holding `_CHANGED`, until `ready()` holds, using `dew._waits.condition_waited` with
    `interrupts_let_compiling` so a signal landing on the main thread wakes cleanly with zero lock race."""
    condition_waited(_CHANGED, ready, let=interrupts_let_compiling)


_COMPILE_SLOTS = CompileSlots(
    _host_cpu_compile_slots, available_memory=_host_available_memory, process_memory=_host_process_memory)

_SLOTS: contextvars.ContextVar[CompileSlots] = _cache.untraced(
    contextvars.ContextVar("dew_compile_slots", default=_COMPILE_SLOTS))


def compile_slots() -> CompileSlots:
    """The active single owner of compile CPU slots and host-RAM reservations."""
    return _SLOTS.get()


@contextlib.contextmanager
def using_slots(slots: CompileSlots) -> Iterator[None]:
    """Scope an alternate `CompileSlots` budget for this block and threads spawned from it."""
    with _records.scoped(_SLOTS, slots):
        yield


def xla_compiled(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None
                 ) -> jax.stages.Compiled:
    """`lowered` compiled by XLA under `options` for its target (`targeted`), admitted through the process's
    single compile resource owner (`compile_slots()`: CPU slots + conservative host-RAM reservations, or a
    pre-admitted `SlotTicket` bound via `using_ticket`). Dew's one call of XLA's compile, where an
    instruction no device run has tuned yet is said so (`Untuned`), a program refused for its devices' memory
    so (`OutOfDeviceMemory`), and a choice only the device makes, for a device to run, is refused before XLA
    compiles (`CompiledOnDevice`). Within `compiled_once`, a program it compiled there already is its
    executable then."""
    devices = target_devices(lowered)
    if devices is not None and not offline(devices) and at_run_time(lowered):
        raise CompiledOnDevice(lowered)
    compiled_with = targeted(lowered, options)
    # Its options as JAX's persistent cache keys its compile by them, written only where the log is read.
    _log.debug("a compile's options: %s", Said(lowered, compiled_with))
    slots = compile_slots()
    pre_admitted = _ADMITTED.get()
    admission = _ADMISSION.get()
    reserved_bytes = 0 if pre_admitted is not None else slots.estimate(lowered)
    peer_set = _peer_processes(lowered)
    collective = len(peer_set) > 1
    admit_collective = collective or (admission is not None and admission.force_collective)
    vote_peers = peer_set if (collective or not admit_collective) and peer_set else None
    order_tag = _collective_tag(lowered, peer_set)

    def compile() -> jax.stages.Compiled:
        if pre_admitted is not None:
            slot = contextlib.nullcontext()
        elif admission is not None and (admit_collective or admission.ticket is not None):
            admission.acquire_for(slots, reserved_bytes, peers=vote_peers, tag=order_tag)
            slot = contextlib.nullcontext()
        elif collective:
            from dew._coordination import agreement_stream

            slot = slots.held_collective(
                reserved=reserved_bytes, order_key=(0, agreement_stream() or "", order_tag), peers=peer_set)
        else:
            slot = slots.held(reserved=reserved_bytes)
        try:
            with refusals_told(devices_of(lowered) or ()), slot, _IN_FLIGHT.compiling(lowered, compiled_with):
                compiled = interrupts_let_compiling(
                    lambda: _for_links(lowered).compile(_applied(lowered, compiled_with)))
        except jax.errors.JaxRuntimeError as error:
            if untuned(error.error_code_string, error.payloads):
                raise Untuned(str(error), lowered) from error
            raise
        return compiled

    # Its slot, its record in flight and its executable's reservation taken and given back with interrupts
    # held, XLA's compile and the waits for a slot or another's compile let in
    # (`interrupts_let_compiling`): one landing as a lock was taken, or between a reservation and what ends
    # it, would leave it for every later compile to wait on (the review of row 20854's head).
    held = _COMPILED_ONCE.get()
    with interrupts_held():
        return compile() if held is None else held.compiled(held.key(lowered, compiled_with), compile)


RIME_LINKS = "rime.links"
"""The module attribute Rime's PJRT plugin reads each mesh axis's link by (its partitioner's `Speeds`): a
dictionary of the module's mesh axes, each the one-way bytes a second one device receives over it."""


type Rates = tuple[tuple[str, float], ...]


def stated_links(lowered: jax.stages.Lowered) -> tuple[pxla.MeshComputation, Rates] | None:
    """The plugin's computation and the rates it can use. Only axes of its own mesh are legal."""
    computation = _mesh_computation(lowered)
    if (computation is None or not (devices := computation._device_list)
            or devices[0].platform not in RIME_PLATFORMS):
        return None
    from dew.nn.sharding import link_context

    if not (links := link_context()):
        return None
    module = computation.stablehlo()
    axes = {sdy.MeshAxisAttr(axis).name for op in module.body.operations if op.operation.name == "sdy.mesh"
            for axis in sdy.MeshAttr(op.operation.attributes["mesh"]).axes}
    measured = tuple((axis, float(rate)) for axis, rate, _ in links if rate is not None and axis in axes)
    return (computation, measured) if measured else None


def _clone_module(module: ir.Module) -> ir.Module:
    """Clone an MLIR `ir.Module` into a fresh owning `ir.Module` without round-tripping through serialized
    IR (caller must hold `module.context` and `module.operation.location`)."""
    clone = module.operation.clone(ip=False)
    owned = ir.Module.create()
    for attr_name in clone.attributes:
        owned.operation.attributes[attr_name] = clone.attributes[attr_name]
    for op in list(clone.regions[0].blocks[0].operations):
        owned.body.append(op)
    return owned


@jax_util.weakref_lru_cache(trace_context_in_key=False)
def _linked_module(module: ir.Module, rates: Rates) -> ir.Module:
    """JAX caches a compile by module identity. Give each pricing its own module, shared across
    repeated compiles, without changing the lowering another worker or a later run can use."""
    with module.context, module.operation.location:
        linked = _clone_module(module)
        linked.operation.attributes[RIME_LINKS] = ir.DictAttr.get(
            {axis: ir.FloatAttr.get(ir.F64Type.get(), rate) for axis, rate in rates})
        return linked


def _for_links(lowered: jax.stages.Lowered) -> jax.stages.Lowered:
    """Keep the argument trees, constants, layouts and effects of the same MeshComputation."""
    if not (statement := stated_links(lowered)):
        return lowered
    original, rates = statement
    computation = copy.copy(original)
    computation._hlo = _linked_module(original.stablehlo(), rates)
    linked = copy.copy(lowered)
    linked._lowering = computation
    return linked


class CompiledOnce:
    """The executables XLA compiled within `compiled_once`, each by the program it runs
    (`options.program_key`: its text, its arguments' and results' trees and types, its host callbacks and
    the constants JAX hoisted out of it, the objects themselves), the options it compiled under
    (`option_key`) and its target's devices (their platform, kind and client, which
    the executable holds alive, so no other client takes its identity), released with Dew's programs
    (`options.release`). The workers of a parallel compile (`attempts`) share it, each program compiled
    once among them (`compiled`)."""

    def __init__(self) -> None:
        self.held: dict[Hashable, Produced[jax.stages.Compiled]] = {}
        self.lock = threading.Lock()

    @staticmethod
    def key(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None) -> Hashable:
        """`lowered`'s program under `options` for its target."""
        from dew.nn.kernels.options import program_key

        placed = tuple((device.platform, device.device_kind, device.id, id(device.client))
                       for device in devices_of(lowered) or ())
        return program_key(lowered), option_key(lowered, options), placed

    def compiled(self, key: Hashable, compile: Callable[[], jax.stages.Compiled]) -> jax.stages.Compiled:
        """The executable of the program `key` names: the one compiled or compiling already (its result or
        its exception), or `compile`'s, reserved before it runs; a refused compile is not held."""
        with interrupts_held():
            with self.lock:
                pending = self.held.get(key)
                if mine := pending is None:
                    pending = self.held[key] = Produced()
            if not mine:
                return interrupts_let_compiling(pending.result)
            try:
                compiled = compile()
            except BaseException as refused:
                with self.lock:
                    if self.held.get(key) is pending:
                        del self.held[key]
                pending.set_exception(refused)
                raise
            pending.set_result(compiled)
            return compiled

    def released(self) -> None:
        with interrupts_held(), self.lock:
            self.held.clear()


_COMPILED_ONCE: contextvars.ContextVar[CompiledOnce | None] = _cache.untraced(
    contextvars.ContextVar("dew_compiled_once", default=None))


@contextlib.contextmanager
def compiled_once() -> Iterator[None]:
    """Within the block, each program XLA compiles (`xla_compiled`) is compiled once: another lowering of
    it, under the same options for the same target's devices, takes the executable the first compiled
    (`CompiledOnce`), its trees and types alike, so it runs and serializes as its own would. JAX keys its
    compiles by its jitted function, so a program lowered from another function, as a GPU tier part's
    prepare lowers each check-1 site's, compiled again (a recurrence family's regimes sharing their arms at
    one shape: six of each nine programs alike, about 800 of its 1,300 compile-CPU-s). The executables are
    held until the block ends, or until Dew's programs are released within it (`options.release`, a
    family's end): opted into where a process compiles programs alike, never by a run, whose programs are
    held by their owners alone."""
    from dew.nn.kernels.options import held_until_release

    held = CompiledOnce()
    held_until_release(held)
    try:
        with _records.scoped(_COMPILED_ONCE, held):
            yield
    finally:
        held.released()


@dataclasses.dataclass(frozen=True)
class Said:
    """Render the effective options only when the log line is written."""

    lowered: jax.stages.Lowered
    options: jax.stages.CompilerOptions | None

    def __str__(self) -> str:
        return json.dumps(sorted(overrides(self.lowered, self.options).items()), default=str)


AUTOTUNE_CACHE_READ = 2
"""`xla_gpu_experimental_autotune_cache_mode`'s READ: a deviceless compile takes each tuned choice from the
autotune cache beside the persistent cache (`--xla_gpu_per_fusion_autotune_cache_dir`), which device compiles
write (the mode's default, UPDATE)."""

# Read only as `get()`: unset and set to False (`read_offline`) are one state, keyed alike.
_FOR_DEVICES: contextvars.ContextVar[bool] = _cache.elided_at_default(
    contextvars.ContextVar("dew_for_devices", default=False))


@contextlib.contextmanager
def for_devices() -> Iterator[None]:
    """Within the block, a deviceless GPU compile makes a program a device will run (a step compiled
    ahead, into a file or the persistent cache a run reads, `dew.training.ahead`): it takes every tuned
    choice from the autotune cache a device run wrote and fails where one is missing (`targeted`), so no
    untuned program reaches a device under a tuned key (row 6046)."""
    with _records.scoped(_FOR_DEVICES, value=True):
        yield


@contextlib.contextmanager
def read_offline() -> Iterator[None]:
    """Within the block, a deviceless GPU compile is one only read for its memory or text, whatever
    `for_devices` holds around it (a call's plan judging a program no device runs, inside a prepare that
    compiles a step ahead): it skips the autotuner and keeps XLA's sorts as they fall back (`offline`,
    `targeted`'s offline compile), so it needs no device run's tuning."""
    with _records.scoped(_FOR_DEVICES, value=False):
        yield


_PICKS_READ: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar("dew_picks_read", default=None)


@contextlib.contextmanager
def picks_read() -> Iterator[list[str]]:
    """Within the block, a GPU compile for a device's run measures nothing on the device: it takes each
    tuned choice from the autotune cache the run's own compiles wrote, every one required (`targeted`), as a
    compile-only one does, so a compile beside the run's steps (its validation warm,
    `dew.training.evaluation.Evaluator.warmed`) adds no candidate kernel's memory or timing beside a step
    (row 19705). The list it yields names each program holding a choice no compile measured yet
    (`Untuned`), which compiles where it first runs instead (`dew.nn.kernels.options.OuterProgram`'s
    collected call)."""
    deferred: list[str] = []
    with _records.scoped(_PICKS_READ, deferred):
        yield deferred


def deferred_picks() -> list[str] | None:
    """The programs `picks_read` left to compile where they first run, None outside it."""
    return _PICKS_READ.get()


_KERNELS_READ: contextvars.ContextVar[bool] = contextvars.ContextVar("dew_kernels_read", default=False)


@contextlib.contextmanager
def kernels_read() -> Iterator[None]:
    """Within the block, a GPU compile is one read for its kernels' binaries alone and run nowhere (a
    certification's, `_launch_binaries`): read offline on an attached GPU as on a compile-only one
    (`offline`), so a run's certifications and a deviceless build's are one compile under one key."""
    with _records.scoped(_KERNELS_READ, value=True):
        yield


def offline(devices: Sequence) -> bool:
    """Whether a program compiled for `devices` is read offline, for its memory or text alone, no device to
    run it (`targeted`): compile-only GPUs outside `for_devices` (or within `read_offline`), and any GPU's
    compile read for its kernels alone (`kernels_read`)."""
    device = next(iter(devices), None)
    return device is not None and device.platform == "gpu" and (
        _KERNELS_READ.get() or (deviceless(device) and not _FOR_DEVICES.get()))


def _effective_setting(name: str, options: jax.stages.CompilerOptions | None = None, *, gpu: bool = True):
    """Effective value of XLA option `name` across explicit/embedded `options`, active `compiled_with`,
    and `XLA_FLAGS`."""
    from dew.nn.kernels import options as kernel_options

    if options is not None and name in options:
        return options[name]
    ambient = kernel_options.effective_compiler_options(gpu=gpu)
    if name in ambient:
        return ambient[name]
    return xla_flag(name)


def _autotune_level(options: jax.stages.CompilerOptions | None = None) -> str | None:
    """Normalized string value of effective `xla_gpu_autotune_level`, or None if unset."""
    value = _effective_setting("xla_gpu_autotune_level", options, gpu=True)
    return None if value is None else str(value)


def compiled_as_here(devices: Sequence, *, tuned: bool, at_run: bool) -> bool:
    """Whether a program compiled ahead runs as `devices`' own compile of it would: none of its choices left
    to run time (`at_run`, `at_run_time`) and, where `devices`' compile tunes (`autotuned`), tuned. A
    program that does not is compiled on `devices` in its place."""
    return not at_run and (tuned or not autotuned(devices))


def autotuned(devices: Sequence, options: jax.stages.CompilerOptions | None = None) -> bool:
    """Whether a program compiled for `devices` takes XLA's tuned choices, as `targeted` compiles it: for a
    device to run (not `offline`), where neither effective compiler options nor `XLA_FLAGS` disables the
    autotuner (`xla_gpu_autotune_level=0`)."""
    return not offline(devices) and _autotune_level(options) != "0"


CUDNN_DEVICELESS = "xla_gpu_cudnn_deviceless_compilation_mode"
"""XLA's option for when a cuDNN plan (an attention's fused softmax, a cuDNN fusion) is compiled from the
target's description with no cuDNN handle. Its default refuses every one a compile without a device holds
("StreamExecutor is null and deviceless cuDNN compilation is not enabled": an A10's flows prepared ahead,
their attention named cuDNN's); `targeted` asks for it where no device is (`CUDNN_DEVICELESS_WHERE_NONE`)."""

CUDNN_DEVICELESS_WHERE_NONE = "CUDNN_DEVICELESS_COMPILATION_AUTO"
"""`CUDNN_DEVICELESS`'s mode compiling a cuDNN plan without a handle only where the compile has no device: a
device's compile plans on its own cuDNN as before, and both compiles take the one option, keyed alike."""


def targeted(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None
             ) -> jax.stages.CompilerOptions | None:
    """`options` for the target `lowered` compiles for. A cuDNN plan is compiled from the target's description
    where no device is (`CUDNN_DEVICELESS`), unless effective options or `XLA_FLAGS` names the mode. On
    compile-only GPUs (`deviceless`) nothing runs to autotune a product on, and a compile beside a run's
    steps (`picks_read`) measures nothing beside them: a program a device will run (`for_devices`) takes
    each tuned choice the device's runs left in the autotune cache, every one required
    (`xla_gpu_require_complete_aot_autotune_results`; a miss fails as `Untuned`), the executable a device
    compile makes under the same key; one only read for its memory or text (a plan offline, a validation, a
    step compiled into a file, a probe) skips the autotuner (`xla_gpu_autotune_level` 0, its own key, which no
    device's run reads) and keeps XLA's sorts as they fall back, its memory the same. A program holding a dot
    XLA's Triton GEMM computes wrong on the compile's own target (`triton_wrong`) compiles its GEMMs on
    cuBLAS, on a device or for one alike, read from the program and its device alone, opening no backend. A
    run's own autotune level in effective options or `XLA_FLAGS` is kept: an offline compile then autotunes
    as asked, and a deviceless one or one beside the steps reads the cache alone at that level, which its
    level 0 turns off. Every program compiled here takes it, a run's step and every program it compiles
    ahead alike."""
    from dew.nn.kernels import options as kernel_options

    devices = target_devices(lowered)
    ambient = kernel_options.effective_compiler_options(gpu=devices is not None)
    effective = overrides(lowered, options)
    if ambient:
        options = {
            **(options or {}),
            **{key: effective[key] for key in ambient if key in effective},
        }
    if devices is None:
        return options
    if CUDNN_DEVICELESS not in effective and xla_flag(CUDNN_DEVICELESS) is None:
        options = {**(options or {}), CUDNN_DEVICELESS: CUDNN_DEVICELESS_WHERE_NONE}
    device = next(iter(devices))
    if ("xla_gpu_enable_triton_gemm" not in effective
            and xla_flag("xla_gpu_enable_triton_gemm") is None
            and triton_wrong(lowered, generation.device_target(device))):
        options = {**(options or {}), "xla_gpu_enable_triton_gemm": False}
    level = _autotune_level(effective)
    if offline(devices):
        return options if level is not None else {**(options or {}), "xla_gpu_autotune_level": 0}
    if (deviceless(device) or _PICKS_READ.get() is not None) and level != "0":
        # At the level the run asks, its own `xla_gpu_autotune_level` kept: a run naming one still measures
        # nothing beside its steps or where no device runs (row 19753).
        return {**(options or {}), "xla_gpu_experimental_autotune_cache_mode": AUTOTUNE_CACHE_READ,
                "xla_gpu_require_complete_aot_autotune_results": True}
    return options


@dataclasses.dataclass
class _Requirements:
    """Properties of the module, independent of the device and the options in the current scope."""

    convolution: bool = False
    int8: bool = False
    ieee: bool = False
    ops: int = 0
    triton: set[str] = dataclasses.field(default_factory=set)
    """Symbols of all Triton calls, including those inside other control flow regions."""


@jax_util.weakref_lru_cache(trace_context_in_key=False)
def _requirements(lowered: jax.stages.Lowered) -> _Requirements:
    """Read all regions once. Retain only decisions, never the module or its compiler context."""
    needs = _Requirements()

    def visit(op: ir.Operation) -> ir.WalkResult:
        needs.ops += 1
        match op.name:
            case "stablehlo.convolution":
                needs.convolution = True
            case "stablehlo.custom_call":
                target = ir.StringAttr(op.attributes["call_target_name"]).value
                if custom_call_kind(target) == "triton":
                    config = ir.DictAttr(op.attributes["mhlo.backend_config"])
                    needs.triton.add(ir.StringAttr(config["name"]).value)
            case "stablehlo.dot_general" if not needs.ieee:
                types = [ir.RankedTensorType(arg.type).element_type for arg in list(op.operands)[:2]]
                needs.int8 |= any(isinstance(t, ir.IntegerType) and ir.IntegerType(t).width == 8
                                  for t in types)
                if all(isinstance(t, ir.F32Type) for t in types):
                    needs.ieee = _ieee(op)
        return ir.WalkResult.ADVANCE

    module = lowered.compiler_ir("stablehlo")
    assert module is not None, "a lowered program states its StableHLO module"
    module.operation.walk(visit)
    return needs


def triton_wrong(lowered: jax.stages.Lowered, target: targets.GpuTarget) -> bool:
    """Use cuBLAS for IEEE fp32 products and on targets where Triton miscomputes int8 (openxla/xla#51016)."""
    needs = _requirements(lowered)
    return needs.ieee or (needs.int8 and not target.int8_triton_gemm)


def _ieee(op: ir.Operation) -> bool:
    """An fp32 dot asks for IEEE products through either a precision pair or a dot algorithm."""
    from dew.nn.precision import FP32_PRODUCTS, declares_fp32_products
    from dew.nn.programs import algorithm_arithmetic, dot_arithmetic

    attributes = op.attributes
    if "precision_config" in attributes:
        # Each operand's precision as JAX's enum names it, the pair read as a run's precision is.
        lhs, rhs = (jax.lax.Precision[stablehlo.PrecisionAttr(each).value]
                    for each in ir.ArrayAttr(attributes["precision_config"]))
        if declares_fp32_products((lhs, rhs)):
            return True
    if "algorithm" in attributes:
        # The names that are a preset's, the ones stating an algorithm to compare ('HIGHEST' names a
        # `Precision`, which JAX's conversion reads by no such name).
        stated = algorithm_arithmetic(stablehlo.DotAlgorithm(attributes["algorithm"]))
        presets = jax.lax.DotAlgorithmPreset.__members__
        return any(stated == dot_arithmetic(presets[name], jnp.float32, jnp.float32)
                   for name in FP32_PRODUCTS if name in presets)
    return False


type Enter = Callable[[], contextlib.AbstractContextManager[None]]


type Meanwhile = Callable[[Callable[[], bool]], None]
"""Work for the caller's thread while its compiles run on the pool's (`submitted`), told whether any still
runs, so it starts none of its parts past their end."""


def _ordered_attempts[S](
    programs: Sequence[S], enters: Sequence[Enter], ordered_collective: Sequence[int],
    local: Sequence[int], compile_one: Callable[[S], Attempt], *,
    meanwhile: Meanwhile | None = None, max_workers: int | None = None,
    collective_bytes: int = 0, collective_peers: tuple[int, ...] | None = None,
    collective_tag: str = "", collective_vote: AgreeAll | None = None,
) -> list[Attempt]:
    """Run `ordered_collective` strictly sequentially in agreed order under one ordered `SlotTicket` (sized
    to `collective_bytes`, admitted through `CompileSlots.acquire_collective` for both foreground and
    background callers) while overlapping `local` compiles."""
    outcomes: list[Attempt | None] = [None] * len(programs)
    admission = _ADMISSION.get()
    pre_admitted = _ADMITTED.get()
    ticket: SlotTicket | None = None
    owns_ticket = False
    handed_to_worker = False
    try:
        if ordered_collective:
            if pre_admitted is not None:
                ticket = pre_admitted
            elif admission is not None:
                ticket = admission.acquire_for(
                    compile_slots(), collective_bytes, peers=collective_peers, tag=collective_tag)
            else:
                from dew._coordination import agreement_stream

                with interrupts_held():
                    order_key: OrderKey = (0, agreement_stream() or "", collective_tag)
                    ticket = compile_slots().acquire_collective(
                        reserved=collective_bytes, order_key=order_key,
                        vote=_collective_vote(order_key, peers=collective_peers, agree_all=collective_vote),
                    )
                    owns_ticket = True

        def run_collective() -> list[Attempt]:
            settled: list[Attempt] = []
            bind = contextlib.nullcontext() if ticket is None else _records.scoped(_ADMITTED, ticket)
            try:
                with bind:
                    for position in ordered_collective:
                        with enters[position]():
                            settled.append(compile_one(programs[position]))
            finally:
                if owns_ticket and ticket is not None:
                    ticket.release()
                elif admission is not None and local:
                    # Release before waiting for spawned local compiles so a 1-slot or tight-RAM host never
                    # deadlocks waiting on a local compile needing this ticket's budget.
                    admission.release_ticket()
            return settled

        if not local and meanwhile is None:
            for position, attempt in zip(ordered_collective, run_collective(), strict=True):
                outcomes[position] = attempt
        else:
            def run_local(position: int) -> Attempt:
                with _records.scoped(_ADMITTED, None), _records.scoped(_ADMISSION, None):
                    return compile_one(programs[position])

            def on_submitted(index: int) -> None:
                nonlocal handed_to_worker
                if index == 0:
                    handed_to_worker = True

            tasks: list[tuple[Callable[[], object], Enter]] = [(run_collective, _cache.carried())]
            tasks.extend((functools.partial(run_local, position), enters[position]) for position in local)
            made = submitted(tasks, lambda pair: pair[0](), contexts=[pair[1] for pair in tasks],
                             meanwhile=meanwhile, max_workers=max_workers, on_submitted=on_submitted)
            col_settled = made[0].result()
            assert isinstance(col_settled, list)
            for position, attempt in zip(ordered_collective, col_settled, strict=True):
                outcomes[position] = attempt
            for position, fut in zip(local, made[1:], strict=True):
                attempt = fut.result()
                assert isinstance(attempt, Attempt)
                outcomes[position] = attempt
    except BaseException:
        if owns_ticket and not handed_to_worker and ticket is not None:
            ticket.release()
        raise
    return [attempt for attempt in outcomes if attempt is not None]


def attempts(programs: Sequence[tuple[jax.stages.Lowered, jax.stages.CompilerOptions | None]],
             *, contexts: Sequence[Enter] | None = None, meanwhile: Meanwhile | None = None,
             max_workers: int | None = None) -> list[Attempt]:
    """Compile `programs` under their staged settings, returning attempts in caller order while this thread
    runs `meanwhile`. Local-only compiles overlap up to `compile_slots()`'s CPU and host-RAM budget;
    multi-process collective compiles run strictly in `_pool_order` so no rank enters a later collective
    compile before a peer can reach an earlier one."""
    if not programs:
        return []
    enters = (_cache.carried(),) * len(programs) if contexts is None else contexts
    admission = _ADMISSION.get()
    force = admission is not None and admission.force_collective
    collective = [i for i, (low, _) in enumerate(programs) if force or is_collective(low)]
    if not collective:
        return independent(programs, lambda program: attempted(*program), contexts=enters,
                           meanwhile=meanwhile, max_workers=max_workers)
    collective_set = set(collective)
    local = [i for i in range(len(programs)) if i not in collective_set]
    ordered = [collective[at] for at in _pool_order([programs[i] for i in collective],
                                                    [enters[i] for i in collective])]
    slots = compile_slots()
    reserve = max(slots.estimate(programs[i][0]) for i in collective)
    peer_set = _peer_processes(*(programs[i][0] for i in collective))
    lead_low, _ = programs[ordered[0]]
    batch_tag = _collective_tag(lead_low, peer_set)
    return _ordered_attempts(programs, enters, ordered, local, lambda pair: attempted(*pair),
                             meanwhile=meanwhile, max_workers=max_workers, collective_bytes=reserve,
                             collective_peers=peer_set if len(peer_set) > 1 else None,
                             collective_tag=batch_tag)


def independent[S, R](sources: Sequence[S], compile_one: Callable[[S], R], *,
                      contexts: Sequence[Enter] | None = None, meanwhile: Meanwhile | None = None,
                      max_workers: int | None = None) -> list[R]:
    """One compile needs no pool, but where this thread works beside it (`meanwhile`). Finish all workers
    before reading any results."""
    if len(sources) == 1 and meanwhile is None:
        with contextlib.nullcontext() if contexts is None else contexts[0]():
            return [compile_one(sources[0])]
    return [each.result() for each in submitted(sources, compile_one, contexts=contexts,
                                                meanwhile=meanwhile, max_workers=max_workers)]


def submitted[S, R](sources: Sequence[S], compile_one: Callable[[S], R], *,
                    contexts: Sequence[Enter] | None = None, meanwhile: Meanwhile | None = None,
                    max_workers: int | None = None, thread_name_prefix: str = "dew-compile",
                    on_submitted: Callable[[int], None] | None = None,
                    ) -> list[Produced[R]]:
    """Submit under each source's JAX settings, or this thread's, and a copy of the caller's
    Python context, this thread doing `meanwhile` as they run. Concurrency is gated by `_COMPILE_SLOTS`."""
    from dew import _cache, _facts
    from dew.nn.kernels.options import pallas_backends_imported

    if not sources:
        return []
    pallas_backends_imported()
    if contexts is None:
        contexts = (_cache.carried(),) * len(sources)
    cpu_cap = _cpu_compile_slots()
    workers = cpu_cap if max_workers is None else max(1, min(max_workers, cpu_cap))

    def run(source: S, enter: Enter) -> Callable[[], R]:
        context = contextvars.copy_context()

        def compiled() -> R:
            with enter(), _facts.detached():
                return compile_one(source)

        return lambda: context.run(compiled)

    with ThreadPoolExecutor(min(len(sources), workers), thread_name_prefix=thread_name_prefix) as pool:
        made: list[Produced[R]] = []
        for position, (source, enter) in enumerate(zip(sources, contexts, strict=True)):
            with interrupts_held():
                made.append(produced(pool, run(source, enter)))
                if on_submitted is not None:
                    on_submitted(position)
        if meanwhile is not None:
            meanwhile(lambda: not all(each.done() for each in made))
        return made


@dataclasses.dataclass(frozen=True)
class _Prefetched:
    """One speculative or wave-precompiled XLA compile held by `Prefetch` until consumed."""

    lowered: jax.stages.Lowered
    options_key: str
    refused: tuple
    limit: int | None
    pending: Produced[Attempt | None]
    cancelled: _Cancel


class Prefetch[Key: Hashable]:
    """Bounded, structured background XLA compiles for speculative candidates and frontier waves.

    Runs only pure XLA compiles (`compile_one`, default `attempted`) on worker threads under
    `behind(pending)` (admitted through the single `compile_slots()` CPU + host-RAM owner), submits and
    settles via `dew._coordination.produced` while dropping completed handles before settlement so consumed
    lowerings and executables are never pinned after `take()`, cancels unstarted single-process entries
    atomically under `_CHANGED` with interrupts held on `quiesce()`/`close()`, and drains every running
    compile cleanly.
    """

    def __init__(
        self, max_workers: int | None = None, *,
        options_key: Callable[[jax.stages.Lowered, jax.stages.CompilerOptions | None], str] = option_key,
        limit_of: Callable[[jax.stages.CompilerOptions | None], int | None] | None = None,
        limit_hit: Callable[[jax.stages.Compiled], bool] | None = None,
        compile_one: Callable[[jax.stages.Lowered, jax.stages.CompilerOptions | None], Attempt] = attempted,
        executor: Executor | None = None,
        agree_all: AgreeAll | None = None,
    ) -> None:
        cpu_cap = _cpu_compile_slots()
        self._workers = cpu_cap if max_workers is None else max(1, min(max_workers, cpu_cap))
        self._options_key = options_key
        self._limit_of = limit_of
        self._limit_hit = limit_hit
        self._compile_one = compile_one
        self._pool: Executor | None = executor
        self._agree_all = agree_all
        self._lock = threading.Lock()
        self._pending: dict[Key, _Prefetched] = {}
        self._active: set[Produced[Attempt | None]] = set()
        self._cancel: set[_Cancel] = set()

    def __enter__(self) -> "Prefetch[Key]":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def submit(self, key: Key, lowered: jax.stages.Lowered,
               options: jax.stages.CompilerOptions | None) -> bool:
        """Start compiling `(lowered, options)` in the background under `key`, admitting collective
        lowerings through the rank-agreed `acquire_collective` seam with rank-agreed pre-XLA cancellation."""
        from dew import _facts
        from dew._coordination import agreement_stream
        from dew.nn.kernels.options import pallas_backends_imported

        pallas_backends_imported()
        peers = _peer_processes(lowered)
        collective = len(peers) > 1 or self._agree_all is not None
        opt_key = self._options_key(lowered, options)
        snapshot = refusals._snapshot()
        limit = None if self._limit_of is None else self._limit_of(options)
        context, enter = contextvars.copy_context(), _cache.carried()
        pending: Behind[Attempt | None] = Behind()
        cancelled = _Cancel()
        entry = _Prefetched(lowered, opt_key, snapshot, limit, pending, cancelled)
        compile_one, agree_all = self._compile_one, self._agree_all
        stream_name = agreement_stream() or ""

        def work() -> Attempt | None:
            try:
                if not collective:
                    with interrupts_held(), _CHANGED:
                        if cancelled.stopped:
                            return None

                def compiled() -> Attempt | None:
                    with enter(), _facts.detached():
                        if collective:
                            slots = compile_slots()
                            need = slots.estimate(lowered)
                            tag = _collective_tag(lowered, peers) if len(peers) > 1 else str(key)
                            order_key: OrderKey = (1, f"prefetch/{stream_name}", tag)
                            with slots.held_collective(
                                reserved=need, order_key=order_key, peers=peers or None,
                                agree_all=agree_all, cancelled=lambda: cancelled.stopped,
                            ):
                                return compile_one(lowered, options)
                        with behind(pending), _cancellable(cancelled):
                            with interrupts_held(), _CHANGED:
                                if cancelled.stopped:
                                    return None
                            return compile_one(lowered, options)

                return context.run(compiled)
            except _Skipped as skipped:
                _log.debug("prefetch %s skipped before compile: %s", key, str(skipped))
                return None
            finally:
                with interrupts_held(), self._lock:
                    self._active.discard(pending)
                    self._cancel.discard(cancelled)

        with interrupts_held(), self._lock:
            if key in self._pending:
                return False
            if self._pool is None:
                self._pool = ThreadPoolExecutor(self._workers, thread_name_prefix="dew-speculate")

            def register(made: Produced[Attempt | None]) -> None:
                self._pending[key] = entry
                self._active.add(made)
                self._cancel.add(cancelled)

            produced(self._pool, work, future=pending, on_accept=register)
        return True

    def seed(self, key: Key, lowered: jax.stages.Lowered,
             options: jax.stages.CompilerOptions | None, attempt: Attempt) -> None:
        """Record an already-completed wave `attempt` under `key` for `take` to validate and consume."""
        opt_key = self._options_key(lowered, options)
        limit = None if self._limit_of is None else self._limit_of(options)
        settled: Produced[Attempt | None] = Produced.settled(attempt)
        entry = _Prefetched(lowered, opt_key, refusals._snapshot(), limit, settled, _Cancel())
        with interrupts_held(), self._lock:
            self._pending[key] = entry

    def take(self, key: Key, lowered: jax.stages.Lowered,
             options: jax.stages.CompilerOptions | None) -> Attempt | None:
        """Consume a matching, uninvalidated prefetched `Attempt` for `key`, or `None` if absent/stale."""
        with interrupts_held(), self._lock:
            entry = self._pending.pop(key, None)
        if entry is None:
            return None
        attempt = entry.pending.result()
        if attempt is None or lowered is not entry.lowered:
            return None
        if self._options_key(lowered, options) != entry.options_key:
            return None
        if refusals._snapshot() != entry.refused and refusals.refused_in(lowered):
            return None
        if (self._limit_of is not None and self._limit_hit is not None
                and attempt.executable is not None and self._limit_hit(attempt.executable)):
            current_limit = self._limit_of(options)
            if current_limit is None or (entry.limit is not None and entry.limit < current_limit):
                return None
        return attempt

    def _cancel_queued(self, *, closing: bool) -> tuple[list[Produced[Attempt | None]], Executor | None]:
        """Atomically mark queued speculative compiles cancelled and wake `CompileSlots` under
        `interrupts_held()`, returning the active completions to drain (and pool to shut down if closing)."""
        with interrupts_held(), self._lock, _CHANGED:
            for cancel in self._cancel:
                cancel.stopped = True
            if self._cancel:
                _woken()
            active = list(self._active)
            pool = None
            if closing:
                self._cancel.clear()
                self._pending.clear()
                pool, self._pool = self._pool, None
        return active, pool

    def quiesce(self) -> None:
        """Cancel queued speculative compiles atomically, then wait interrupt-safely for running XLA
        compiles to finish before reading live GPU memory."""
        active, _ = self._cancel_queued(closing=False)
        for running in active:
            Produced.ended(running)

    def close(self) -> None:
        """Cancel unstarted prefetches atomically, drain every running compile, and drop unused output."""
        with interrupts_held():
            active, pool = self._cancel_queued(closing=True)
            for running in active:
                Produced.ended(running)
            if pool is not None:
                pool.shutdown(wait=True)


def price_settings() -> tuple[contextvars.ContextVar, ...]:
    """The compile options a certification's price can state (`report.price_settings`): a compile for
    devices no run has tuned (`for_devices`) and one whose kernels are read offline (`kernels_read`)."""
    return _FOR_DEVICES, _KERNELS_READ


def compiled(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None = None, *,
             relower: Callable[[], jax.stages.Lowered], first: Attempt | None = None,
             kept_from: list[jax.stages.Lowered] | None = None,
             pool_gather: Callable[[_records.JSON], list] | None = None) -> jax.stages.Compiled:
    """`lowered` compiled and kept, its communicators admitted against the room the process's pool left
    them before it runs (`dew.communicators.admit`): every program Dew compiles passes here. One running a
    template's kernels (`reads_binaries`) is kept as certification keeps it (`report.kept`: a launch whose
    kernel spills refused, the program `relower`ed past it); any other is its first compile, certification
    neither loaded nor read. `first` is its first compile where another thread made it (`attempts`);
    `kept_from` given, the lowering the kept executable was compiled from is appended to it."""
    if triton_names(lowered):
        from dew.nn.kernels import report

        executable = report.kept(lowered, options, relower=relower, first=first, kept_from=kept_from,
                                 pool_gather=pool_gather)
    else:
        first = attempted(lowered, options) if first is None else first
        if first.error is not None:
            raise first.error
        executable = first.executable
        assert executable is not None
        if kept_from is not None:
            kept_from.append(lowered)
    communicators.admit(executable)
    return executable


def compiled_at_once(programs: Sequence[tuple[jax.stages.Lowered, jax.stages.CompilerOptions | None,
                                             Callable[[], jax.stages.Lowered]]],
                     kept_from: Sequence[list[jax.stages.Lowered]] | None = None, *,
                     contexts: Sequence[Enter] | None = None,
                     max_workers: int | None = None) -> list[jax.stages.Compiled]:
    """Each of `programs`, a lowering, its options and its `relower`, compiled as `compiled` compiles it:
    first compiles each in its own thread (`attempted`), at most `compile_workers()` at once, as XLA's compile
    releases the GIL and runs one program on only part of a host's cores; then kept (`settled`) and admitted
    in this thread in the order given, under whose contexts a spill's refusal commits and its program
    relowers, so one lowered before an earlier one's refusals committed is relowered past them and compiled
    in turn. `kept_from` given, each program's kept lowering is appended to its own list. A pool's processes
    take theirs in one order (`_pool_order`): each multi-process program's cache read is agreed, and its
    autotuning spans the hosts, so orders of their own would wait on programs the others have not begun."""
    kept = compiled_batch(programs, kept_from, contexts=contexts, max_workers=max_workers)
    return [program for program in kept if program is not None]


def compiled_batch(programs: Sequence[tuple[jax.stages.Lowered, jax.stages.CompilerOptions | None,
                                            Callable[[], jax.stages.Lowered]]],
                   kept_from: Sequence[list[jax.stages.Lowered]] | None = None, *,
                   contexts: Sequence[Enter] | None = None,
                   max_workers: int | None = None,
                   on_untuned: Callable[[int, Untuned], None] | None = None
                   ) -> list[jax.stages.Compiled | None]:
    """`compiled_at_once`, optionally deferring per-program `Untuned` errors via `on_untuned` (leaving `None`
    at deferred slots) so a `picks_read` warm pass still compiles and collects every tuned sibling."""
    inputs = [(lowered, options) for lowered, options, _ in programs]
    if contexts is None:
        contexts = (_cache.carried(),) * len(inputs)
    order = _pool_order(inputs, contexts)
    firsts = attempts([inputs[index] for index in order],
                      contexts=[contexts[i] for i in order], max_workers=max_workers)
    held = refusals._snapshot()
    kept_programs: list[jax.stages.Compiled | None] = [None] * len(programs)
    for index, first in zip(order, firsts, strict=True):
        lowered, options, relower = programs[index]
        # A program launching a config an earlier one's compile refused after its trace took it, each program
        # by what it launches (row 8603); refusals held before every trace, its derivations read.
        with contexts[index]():
            if refusals._snapshot() != held and refusals.refused_in(lowered):
                lowered, first = relower(), None
            try:
                kept_programs[index] = compiled(lowered, options, relower=relower, first=first,
                                                kept_from=None if kept_from is None else kept_from[index])
            except Untuned as untuned:
                if on_untuned is None:
                    raise
                on_untuned(index, untuned)
    return kept_programs


def _pool_order(programs: Sequence[tuple], contexts: Sequence[Enter]) -> list[int]:
    """The order a process takes `programs` (each a lowering and its options) in: as given alone; in a pool by
    the identity its cache read is agreed under (`_program_identity`), then its options, so every process
    votes in one order (two sets of options vote under two keys, an order apart a compile, never a wait)."""
    if jax.process_count() == 1:
        return list(range(len(programs)))
    keys = []
    for (lowered, options), enter in zip(programs, contexts, strict=True):
        with enter():
            keys.append((_program_identity(lowered), option_key(lowered, options)))
    return sorted(range(len(programs)), key=lambda index: (*keys[index], index))


def _program_identity(lowered: jax.stages.Lowered) -> str:
    """The identity a pool's processes agree `lowered`'s cache read under (the vote of
    `jax_agree_cache_reads_between_hosts`, `jax._src.compiler.program_identity`): its IR as its cache key
    hashes it, its devices' ids, placement and the processes taking part; empty for a lowering of no devices
    of its own, which no vote reads."""
    from jax._src import compiler

    devices = devices_of(lowered)
    if devices is None:
        return ""
    return compiler.program_identity(_for_links(lowered)._lowering.stablehlo(), devices)


def triton_names(lowered: jax.stages.Lowered) -> frozenset[str]:
    """The Triton kernel names in this module, including symbols without a Dew launch digest."""
    return frozenset(_requirements(lowered).triton)
