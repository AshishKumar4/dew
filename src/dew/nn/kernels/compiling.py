"""How a program compiles for its devices: XLA's compile of a lowering under the flags its target asks
(`targeted`: an offline compile for devices no run has tuned, the autotune cache read, CUB's fallbacks, a
deviceless convolution's picks), once a process where asked (`compiled_once`), within the compile slots the
process's CPU quota holds (`CompileSlots`, `compile_threads`), each attempt's outcome kept (`attempted`,
`attempts`). Certification's compiles and a run's read them alike (`report`)."""

import contextlib
import contextvars
import dataclasses
import functools
import importlib
import itertools
import json
import logging
import threading
import time
import weakref
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

import jax
import jax.numpy as jnp
from jax._src import util as jax_util
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import sdy, stablehlo

from dew import _cache, _records, communicators
from dew._devices import RIME_PLATFORMS, deviceless, xla_flag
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


@functools.cache
def payload_type(key: str) -> type:
    """The message class of the payload XLA keys `key`, from the schema its bindings state
    (`error_payloads_descriptor`, `error_payload_messages`)."""
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    # XLA's bindings, which state no Python types, read as `instrumentation` reads them.
    bindings = importlib.import_module("jaxlib._jax")
    pool = descriptor_pool.DescriptorPool()
    pool.Add(descriptor_pb2.FileDescriptorProto.FromString(bindings.error_payloads_descriptor()))
    return message_factory.GetMessageClass(pool.FindMessageTypeByName(bindings.error_payload_messages[key]))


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


def devices_of(lowered: jax.stages.Lowered) -> Sequence | None:
    """The ordered devices of the lowering, on any backend."""
    from jax._src.interpreters import pxla

    lowering = lowered._lowering
    return lowering._device_list if isinstance(lowering, pxla.MeshComputation) else None


def target_devices(lowered: jax.stages.Lowered) -> Sequence | None:
    """The GPUs `lowered` compiles for, None where it compiles for none."""
    devices = devices_of(lowered)
    return None if devices is None or next(iter(devices)).platform != "gpu" else devices


def args_target_gpu(leaves: Sequence, shardings: tuple = ()) -> bool:
    """Whether dynamic call `leaves` and `shardings` (already unwrapped via `unlaid`) target a GPU,
    matching `restarts.place` (`uncommitted` arrays skipped, `Tracer` checked before `jax.Array`,
    `AbstractMesh` and trace contexts routed through `generation.backend()`)."""
    from jax._src import core as jax_core
    from jax._src import mesh as mesh_lib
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
    from jax._src.interpreters import pxla

    from dew.nn.kernels import options as kernel_options

    lowering = lowered._lowering
    embedded = dict(lowering._compiler_options_kvs) if isinstance(lowering, pxla.MeshComputation) else {}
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


_CHANGED = threading.Condition()
"""Held to read or change who holds a compile slot (`CompileSlots`), and what a step waits on (`Behind`)."""


class Behind[T](Future[T]):
    """What work that no step waits on leaves (`behind`): once one waits on it, for its result or its
    failure, the work's compiles are a step's own (`CompileSlots`), as are those of the work it is part of
    (`within`, held while it runs by that work alone: a program holds its compile for the process, and must
    not hold with it what a server's work left)."""

    def __init__(self, within: "Behind | None" = None) -> None:
        super().__init__()
        self.awaited, self.within = False, (lambda: None) if within is None else weakref.ref(within)

    def _waited_on(self) -> None:
        if not self.done():
            with _CHANGED:
                self.awaited = True
                _CHANGED.notify_all()
            if (within := self.within()) is not None:
                within._waited_on()

    def result(self, timeout: float | None = None) -> T:
        self._waited_on()
        return super().result(timeout)

    def exception(self, timeout: float | None = None) -> BaseException | None:
        self._waited_on()
        return super().exception(timeout)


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


class CompileSlots:
    """Share the process's compile capacity. A compile a step waits on waits for its own kind alone: one
    behind the steps (`behind`), never preempted, holds no slot from it, or a step that met a small program
    first as a larger pool's steps compiled waited those out on a host of one slot. One behind the steps
    waits for both kinds, until a step waits on it (`Behind.awaited`). No holder waits for another process: a
    program over several takes no slot (`xla_compiled`), so there a compile behind the steps gives way to
    none, and compiles on several threads run at once."""

    def __init__(self, capacity: Callable[[], int]):
        self._slots, self._waited, self._behind, self._waiting = 1, 0, 0, 0
        self._capacity: Callable[[], int] | None = capacity

    @contextlib.contextmanager
    def held(self) -> Iterator[None]:
        """A slot held for the block, as its kind may take one: behind the steps within `behind`."""
        leaves = _BEHIND.get()
        with _CHANGED:
            # One compile fits on every host. Read the quota only when another compile wants its slot.
            if self._waited + self._behind == self._slots and self._capacity is not None:
                self._slots, self._capacity = self._capacity(), None
            if leaves is not None:
                _CHANGED.wait_for(lambda: leaves.awaited or (
                    self._waited + self._behind < self._slots and self._waiting == 0))
            behind = leaves is not None and not leaves.awaited
            if behind:
                self._behind += 1
            else:
                self._waiting += 1
                try:
                    _CHANGED.wait_for(lambda: self._waited < self._slots)
                finally:
                    self._waiting -= 1
                self._waited += 1
            _CHANGED.notify_all()
        try:
            yield
        finally:
            with _CHANGED:
                if behind:
                    self._behind -= 1
                else:
                    self._waited -= 1
                _CHANGED.notify_all()


_COMPILE_SLOTS = CompileSlots(compile_threads)


def xla_compiled(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None
                 ) -> jax.stages.Compiled:
    """`lowered` compiled by XLA under `options` for its target (`targeted`), in one of this process's
    compile slots (`CompileSlots`, where one is free if no step waits on it: `behind`), but for a program
    over several processes, whose compile waits for each of them to enter it (JAX asks whether every one's
    persistent cache holds it): of two threads' programs, one held the only slot of one process and the other
    that of its peer, and neither compile ended. Dew's one call of XLA's compile, where an instruction no
    device run has tuned yet is said so (`Untuned`), a program refused for its devices' memory so
    (`OutOfDeviceMemory`), and a choice only the device makes, for a device to run, is refused before XLA
    compiles (`CompiledOnDevice`). Within `compiled_once`, a program it compiled there
    already is its executable then."""
    devices = target_devices(lowered)
    if devices is not None and not offline(devices) and at_run_time(lowered):
        raise CompiledOnDevice(lowered)
    compiled_with = targeted(lowered, options)
    # Its options as JAX's persistent cache keys its compile by them (tests/cache_keys.py reads them),
    # written only where the log is read.
    _log.debug("a compile's options: %s", Said(lowered, compiled_with))

    if (devices := devices_of(lowered)) and next(iter(devices)).platform in RIME_PLATFORMS:
        from dew.nn.sharding import link_rates

        module = lowered.compiler_ir("stablehlo")
        assert module is not None, "a lowered program states its StableHLO module"
        stated_links(module, link_rates())

    def compile() -> jax.stages.Compiled:
        waits = len({device.process_index for device in devices_of(lowered) or ()}) > 1
        slot = contextlib.nullcontext() if waits else _COMPILE_SLOTS.held()
        try:
            with refusals_told(devices_of(lowered) or ()), slot, _IN_FLIGHT.compiling(lowered, compiled_with):
                compiled = lowered.compile(_applied(lowered, compiled_with))
        except jax.errors.JaxRuntimeError as error:
            if untuned(error.error_code_string, error.payloads):
                raise Untuned(str(error), lowered) from error
            raise
        return compiled

    held = _COMPILED_ONCE.get()
    return compile() if held is None else held.compiled(held.key(lowered, compiled_with), compile)


RIME_LINKS = "rime.links"
"""The module attribute Rime's PJRT plugin reads each mesh axis's link by (its partitioner's `Speeds`): a
dictionary of the module's mesh axes, each the one-way bytes a second one device receives over it."""


def stated_links(module: ir.Module, rates: Mapping[str, float]) -> None:
    """`module`, which Rime's PJRT plugin compiles, stating the link `rates` holds of each of its mesh's axes
    (`RIME_LINKS`: the run's measured figures, `sharding.link_rates`), by which the plugin prices an exchange
    along them; an axis unmeasured, or one its mesh holds not, is left to the plugin's own figure, which
    refuses an attribute naming no axis of its mesh. XLA reads it not, and it keys the compile: a module
    another platform compiles states none (`xla_compiled`). The module is the one its lowering keeps
    (`jax.stages.Lowered.compiler_ir`), compiled again under the figures in context then: each statement
    replaces the last, and one of no figure its mesh holds removes it (row 20244)."""
    axes = {sdy.MeshAxisAttr(axis).name for op in module.body.operations if op.operation.name == "sdy.mesh"
            for axis in sdy.MeshAttr(op.operation.attributes["mesh"]).axes}
    held = {axis: rate for axis, rate in sorted(rates.items()) if axis in axes}
    attributes = module.operation.attributes
    if held:
        with module.context, ir.Location.unknown():
            attributes[RIME_LINKS] = ir.DictAttr.get(
                {axis: ir.FloatAttr.get(ir.F64Type.get(), rate) for axis, rate in held.items()})
    elif RIME_LINKS in attributes:
        del attributes[RIME_LINKS]


class CompiledOnce:
    """The executables XLA compiled within `compiled_once`, each by the program it runs
    (`options.program_key`: its text, its arguments' and results' trees and types, its host callbacks and
    the constants JAX hoisted out of it, the objects themselves), the options it compiled under
    (`option_key`) and its target's devices (their platform, kind and client, which
    the executable holds alive, so no other client takes its identity), released with Dew's programs
    (`options.release`). The workers of a parallel compile (`attempts`) share it, each program compiled
    once among them (`compiled`)."""

    def __init__(self) -> None:
        self.held: dict[Hashable, Future[jax.stages.Compiled]] = {}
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
        with self.lock:
            pending = self.held.get(key)
            if mine := pending is None:
                pending = self.held[key] = Future()
        if not mine:
            return pending.result()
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
        with self.lock:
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
    triton: set[str] = dataclasses.field(default_factory=set)
    """Symbols of all Triton calls, including those inside other control flow regions."""


@jax_util.weakref_lru_cache(trace_context_in_key=False)
def _requirements(lowered: jax.stages.Lowered) -> _Requirements:
    """Read all regions once. Retain only decisions, never the module or its compiler context."""
    needs = _Requirements()

    def visit(op: ir.Operation) -> ir.WalkResult:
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


def attempts(programs: Sequence[tuple[jax.stages.Lowered, jax.stages.CompilerOptions | None]],
             *, contexts: Sequence[Enter] | None = None) -> list[Attempt]:
    """Compile the programs under the settings each was staged with, returning attempts in order."""
    return independent(programs, lambda program: attempted(*program), contexts=contexts)


def independent[S, R](sources: Sequence[S], compile_one: Callable[[S], R], *,
                      contexts: Sequence[Enter] | None = None) -> list[R]:
    """One compile needs no pool. Finish all workers before reading any results."""
    if len(sources) == 1:
        with contextlib.nullcontext() if contexts is None else contexts[0]():
            return [compile_one(sources[0])]
    return [each.result() for each in submitted(sources, compile_one, contexts=contexts)]


def submitted[S, R](sources: Sequence[S], compile_one: Callable[[S], R], *,
                    contexts: Sequence[Enter] | None = None) -> list[Future[R]]:
    """Submit under each source's JAX settings, or this thread's, and a copy of the caller's
    Python context. The tuner reads each candidate's failure separately."""
    from dew import _cache, _facts
    from dew.nn.kernels.options import pallas_backends_imported

    if not sources:
        return []
    pallas_backends_imported()
    if contexts is None:
        contexts = (_cache.carried(),) * len(sources)

    def run(source, enter):
        with enter(), _facts.detached():
            return compile_one(source)

    with ThreadPoolExecutor(min(len(sources), compile_threads()), thread_name_prefix="dew-compile") as pool:
        return [pool.submit(contextvars.copy_context().run, run, source, enter)
                for source, enter in zip(sources, contexts, strict=True)]


def price_settings() -> tuple[contextvars.ContextVar, ...]:
    """The compile options a certification's price can state (`report.price_settings`): a compile for
    devices no run has tuned (`for_devices`) and one whose kernels are read offline (`kernels_read`)."""
    return _FOR_DEVICES, _KERNELS_READ


SETTLED = "dew_settled"
"""The frontend attribute a kernel's call declares the operands it reads ahead of its wait in
(`bodies.settled`), each by its place among its call's operands, comma-separated (`settled_declared`), which
its compiled call keeps: what `settled_reads` checks."""


def settled_declared(places: Sequence[int]) -> dict[str, str]:
    """The frontend attribute (`SETTLED`) a kernel's call reading its operands at `places` ahead of its wait
    declares them in; none where it reads none so."""
    return {SETTLED: ",".join(map(str, places))} if places else {}


class SettledWritten(ValueError):
    """A compiled program one of whose kernels reads an operand ahead of its wait (`settled_reads`) that the
    program may write first: the engine stating it settled compiles the step stating none."""


def settled_reads(compiled: jax.stages.Compiled) -> None:
    """Refuses (`SettledWritten`) `compiled` where a kernel reading an operand ahead of its wait
    (`settled_declared`) reads one that comes into the program other than as an entry parameter, through
    bitcasts, tuple elements, calls and a while loop's state it carries unchanged alone, that no output
    aliases nor donation takes: XLA may write a value a trace held unchanged before the kernel reads it (a
    layout's copy, a collective resharding it, an output over its parameter), and a launch reading before its
    wait may run beside the launch writing it. The refusal names the instruction that writes it and the traced
    operation it came of. An engine stating its weights settled checks its compiled step so before it runs
    it. Rime's plan has each launch wait for every write of what it reads, so a program Rime compiled has
    none."""
    if hlo.rime_compiled(compiled):
        return
    modules = hlo.compiled_modules(compiled)
    if not modules:
        raise SettledWritten("a compile of no executable states no program to check its settled reads in")
    (module,) = modules
    if not hlo.states(module, SETTLED):
        return
    computations = hlo.computations_held(module)
    ahead = [(each, places) for computation in computations for each in computation.instructions
             if each.opcode == "custom-call"
             and (places := dict(each.frontend_attributes.map).get(SETTLED))]
    instructions = {each.id: each for computation in computations for each in computation.instructions}
    within = {each.id: computation.id for computation in computations for each in computation.instructions}
    callers: dict[int, list] = {}
    for each in instructions.values():
        for called in each.called_computation_ids:
            callers.setdefault(called, []).append(each)
    written, entry = hlo.parameters_written(module), hlo.entry_computation(module)
    roots = {computation.id: computation.root_id for computation in computations}

    def read(operand: int):
        # The instruction `operand` is read from, where XLA writes nothing between them, and whether it is an
        # entry parameter, else what may write it first; `index` the tuple element of the value at hand it is.
        index: tuple[int, ...] = ()
        while True:
            each = instructions[operand]
            if each.opcode == "bitcast" and not index:
                operand = each.operand_ids[0]
            elif each.opcode == "get-tuple-element":
                operand, index = each.operand_ids[0], (each.tuple_index, *index)
            elif each.opcode == "tuple" and index:
                operand, index = each.operand_ids[index[0]], index[1:]
            elif each.opcode != "parameter":
                return each, False
            elif within[operand] == entry:
                return each, not index
            else:
                calls = callers.get(within[operand], [])
                if len(calls) != 1:
                    return each, False
                (call,) = calls
                if call.opcode == "call":
                    operand = call.operand_ids[each.parameter_number]
                elif call.opcode == "while" and index:
                    # A loop's state element its body returns as it took it (its body the computation holding
                    # the read: no condition reads it): the loop's operand's.
                    root = instructions[roots[within[operand]]]
                    kept = root.opcode == "tuple" and instructions[root.operand_ids[index[0]]]
                    if not (kept and kept.opcode == "get-tuple-element" and kept.tuple_index == index[0]
                            and kept.operand_ids[0] == operand):
                        return call, False
                    operand = call.operand_ids[0]
                else:
                    return call, False

    for each, places in ahead:
        for place in map(int, places.split(",")):
            source, given = read(each.operand_ids[place])
            if not given or source.parameter_number in written:
                traced = source.metadata.op_name or "no trace"
                how = (f"writes over (parameter {source.parameter_number})" if given else
                       f"computes ({source.opcode} {source.name}, of {traced})")
                raise SettledWritten(f"{each.name} reads its operand {place} ahead of its wait, which "
                                     f"the program {how}")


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
                     contexts: Sequence[Enter] | None = None) -> list[jax.stages.Compiled]:
    """Each of `programs`, a lowering, its options and its `relower`, compiled as `compiled` compiles it:
    first compiles each in its own thread (`attempted`), at most `compile_threads()` at once, as XLA's compile
    releases the GIL and runs one program on only part of a host's cores; then kept (`settled`) and admitted
    in this thread in the order given, under whose contexts a spill's refusal commits and its program
    relowers, so one lowered before an earlier one's refusals committed is relowered past them and compiled
    in turn. `kept_from` given, each program's kept lowering is appended to its own list. A pool's processes
    take theirs in one order (`_pool_order`): each multi-process program's cache read is agreed, and its
    autotuning spans the hosts, so orders of their own would wait on programs the others have not begun."""
    inputs = [(lowered, options) for lowered, options, _ in programs]
    if contexts is None:
        contexts = (_cache.carried(),) * len(inputs)
    order = _pool_order(inputs, contexts)
    firsts = attempts([inputs[index] for index in order], contexts=[contexts[i] for i in order])
    held = refusals._snapshot()
    kept_programs: list[jax.stages.Compiled | None] = [None] * len(programs)
    for index, first in zip(order, firsts, strict=True):
        lowered, options, relower = programs[index]
        # A program launching a config an earlier one's compile refused after its trace took it, each program
        # by what it launches (row 8603); refusals held before every trace, its derivations read.
        with contexts[index]():
            if refusals._snapshot() != held and refusals.refused_in(lowered):
                lowered, first = relower(), None
            kept_programs[index] = compiled(lowered, options, relower=relower, first=first,
                                            kept_from=None if kept_from is None else kept_from[index])
    return [program for program in kept_programs if program is not None]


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
    return "" if devices is None else compiler.program_identity(lowered._lowering.stablehlo(), devices)


def triton_names(lowered: jax.stages.Lowered) -> frozenset[str]:
    """The Triton kernel names in this module, including symbols without a Dew launch digest."""
    return frozenset(_requirements(lowered).triton)
