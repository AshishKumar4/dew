"""Compile Pallas kernels for a GPU or a TPU on this CPU with the compiler the device itself runs: the CPU
suite's first filter for declared kernel configs (tests/test_kernel_configs.py) and the template mainloops'
resource gate (Mosaic GPU's shared and tensor memory and spills, `compile_mosaic_kernels`; libtpu's
compile of a Mosaic TPU kernel within its stated VMEM, `compile_tpu_kernels`). XLA's CUDA backend (Dew's
PJRT plugin, `jax-cuda12-pjrt` or `jax-cuda13-pjrt`: the `kernel-compile` extra's on a host with no GPU, a
GPU host's own CUDA extra's) compiles a program for a compile-only device of the generation, no GPU
attached, through the Triton it builds: so a kernel's shared bytes here are the bytes the GPU asks for, the
GPU's own refusal included. A host without the plugin fails here rather than skip. A GPU's tests are the
verdict on everything else.
"""

import atexit
import contextlib
import copy
import dataclasses
import functools
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import apart_records
import compile_evidence
import compile_records
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.mosaic.gpu import SharedMemoryExceeded, core as mgpu_core
from jax.extend import mosaic_gpu as mosaic_gpu_records
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from lowered_reads import mosaic_launch
from sharded import collective_axes

from dew import _cache
from dew._builds import generation_builds
from dew._devices import cuda_builds, nvdisasm, nvidia_gpus
from dew.nn.kernels import grouped_matmul, verdict_store
from dew.nn.kernels.generation import assumed, compile_only_gpus, gpu_target
from dew.nn.kernels.lowered import kernel_callers, kernel_calls, triton_kernels
from dew.nn.kernels.targets import TARGETS, capability
from dew.nn.kernels.templates import assembled, compiling, kernel_names, refusals, report, resources, sass

LOSSES = assembled.SERIALIZED | {assembled.IGNORED_RAISE}
"""ptxas's notes of a performance loss the gate fails a kernel for, as assembled.py states them: its
warpgroup MMAs serialized (`assembled.SERIALIZED`, which a run refuses too), or its setmaxnreg ignored, its
roles left at the entry's registers (`assembled.IGNORED_RAISE`, a derived kernel's structure the gate
holds)."""


@dataclasses.dataclass(frozen=True)
class Assembled:
    """What ptxas reported of a kernel's assembly (`assembly_report`): its entry's registers, its spilled
    bytes, and its notes of a loss the gate fails a kernel for (`LOSSES`), in ptxas's order."""
    registers: int | None
    spilled: int | None
    notes: tuple[assembled.AssemblerNote, ...]

    @property
    def losses(self) -> tuple[str, ...]:
        return tuple(note.code for note in self.notes)


def ptxas_read(evidence: compile_evidence.Evidence) -> Assembled:
    """`evidence`'s report of ptxas's, its notes those of a loss the gate fails a kernel for (`LOSSES`)."""
    return Assembled(evidence.registers, evidence.spilled,
                     tuple(assembled.AssemblerNote(code, message) for code, message in evidence.notes
                           if code in LOSSES))


def lowering_asked(error: BaseException) -> dict[str, int]:
    """What a kernel asked of each resource past a block of its GPU where Mosaic GPU refused it as it lowers,
    `error` or one it was raised from (`SharedMemoryExceeded`): its shared bytes, by the resource's name as
    XLA's refusal of a compiled program names it (`compiling.resources_asked`, `assembled.BlockNeed`); empty
    where it is no such refusal."""
    seen: BaseException | None = error
    while seen is not None:
        if isinstance(seen, SharedMemoryExceeded):
            return {"SHARED_MEMORY_BYTES": seen.requested}
        seen = seen.__cause__ or seen.__context__
    return {}


@dataclasses.dataclass(frozen=True)
class Report:
    """One GPU entry, including both the judged build's evidence and the executable's original figures.

    Mosaic bodies have a launch plan and the scratch their lowering states. Each Triton entry, including an
    XLA uniquification, has its own cubin instead. The launch digest names the body. A distinct caller
    (`launched`) supplies its model. A missing field is never a zero.
    """
    kernel: str
    shared: int | None
    tmem: int | None
    registers: int | None
    spilled: int | None
    unread: tuple[str, ...] = ()
    module: str | None = None
    launch: str | None = None
    losses: tuple[str, ...] = ()
    sass: tuple[str, ...] = ()
    launched: str | None = None
    binary_registers: int | None = None
    binary_spilled: int | None = None
    binary_losses: tuple[str, ...] = ()
    threads: int | None = None
    decreased: int | None = None
    raised: int | None = None
    moved: tuple[int, ...] | None = None
    cap: int | None = None
    kind: str = "mosaic_gpu"
    planned: bool = True
    index: str | None = None
    spilled_in: tuple[str, ...] | None = ()

    @property
    def traced(self) -> str:
        """The kernel's name with its launch's (`kernel_names.launch_name`), which keys its evidence."""
        return kernel_names.launch_name(self.kernel, self.launch)

    def failure(self, shared_limit: int, tmem_limit: int) -> str | None:
        """Why the kernel is not within a multiprocessor's `shared_limit` bytes and `tmem_limit` tensor memory
        columns without spilling registers, within its launch's register cap (`cap`), with its warpgroup MMAs
        in flight together and its register raises taken, or None where it is: a kernel ptxas serializes runs
        its MMAs one at a time, its registers and spills clean (row 3615; the kernel challenge's C7511 at 112
        registers, C7512 at 96), and one whose raises it ignores keeps its consumers at the entry's registers
        (C7507, row 4071)."""
        if self.unread:
            return f"its reports state no {', '.join(self.unread)}"
        if self.losses:
            return "ptxas " + "; ".join(
                ("ignores its setmaxnreg" if code == assembled.IGNORED_RAISE
                 else "serializes its warpgroup MMAs") + f" ({code})" for code in self.losses)
        if self.sass:
            return "its machine code holds " + "; ".join(self.sass)
        if self.registers is None or self.spilled is None:
            return "no register or spill count"
        if self.cap is None and self.planned:
            return f"its reports state no register cap its launch runs at for its {self.registers} registers"
        if self.cap is not None and self.registers > self.cap:
            return f"{self.registers} registers a thread, above its launch's {self.cap}"
        if (self.shared is not None and self.tmem is not None and self.shared <= shared_limit
                and self.tmem <= tmem_limit and self.spilled == 0):
            return None
        return (f"{self.shared} shared bytes (limit {shared_limit}), {self.tmem} tensor memory columns "
                f"(limit {tmem_limit}), {self.spilled} bytes spilled")


def reports(scratch: Mapping[str, tuple[int | None, int | None]], binaries: list[assembled.Binary],
            modules: dict[str, str] | None = None, *, allocated: Mapping[str, int | None] | None = None
            ) -> list[Report]:
    """Join the scratch each Mosaic body's lowering states (its shared bytes and tensor memory columns,
    `lowered_reads.MosaicLaunch`) to binaries by body. A Triton launch states none,
    so its own cubin supplies the register and spill counts and disassembly must rule out TMEM."""
    indexed: dict[tuple[bool, str], assembled.Binary] = {}
    for binary in binaries:
        triton = binary.kind == "triton"
        name = binary.entry
        if indexed.setdefault((triton, name), binary) != binary:
            raise ValueError(f"two binaries of {name}")

    found = []
    for triton, name in sorted(indexed.keys() | {(False, name) for name in scratch}):
        binary = indexed.get((triton, name))
        shared, columns = scratch.get(name, (None, None))
        if triton:
            columns = 0 if binary is not None and binary.uses_tmem is False else None
        elif shared is not None and binary is not None and binary.shared is not None:
            # Zero scratch with a nonzero allocation requires independent launch evidence.
            expected = (allocated or {}).get(name)
            if shared > binary.shared or (not shared and (expected or 0) != binary.shared):
                raise ValueError(f"{name}'s lowering's scratch of {shared} shared bytes cannot describe "
                                 f"a binary asking for {binary.shared}")
        unread = tuple(field for field, read in (
            ("shared bytes", (triton or shared is not None) and binary is not None
             and binary.shared is not None),
            ("tensor memory columns", columns is not None), ("binary", binary),
            ("machine code", binary is None or binary.sass is not None)) if not read)
        module = None if triton else (modules or {}).get(name)
        kernel, launch, _ = kernel_names.kernel_of(name)
        if binary is None:
            found.append(Report(kernel, None, columns, None, None, unread, module, launch))
            continue
        found.append(Report(
            binary.kernel if triton else kernel, binary.shared, columns,
            binary.registers if triton else None, binary.spills if triton else None, unread, module,
            binary.launch if triton else launch, sass=tuple(binary.sass or ()), launched=binary.launched,
            binary_registers=binary.registers, binary_spilled=binary.spills,
            binary_losses=tuple(note.code for note in binary.notes if note.code in LOSSES),
            threads=binary.threads, decreased=binary.decreased, raised=binary.raised, moved=binary.moved,
            kind=binary.kind, planned=not triton, index=binary.index if triton else None,
            spilled_in=binary.spilled_in))
    return found



UNIQUIFIED = re.compile(r"__\d+$")
"""The suffix XLA gives a kernel name's later launches in a program (`recurrence_cumulated__1`)."""


def triton_kernel(operation: Callable, operand, name: str, *, interpret: bool = False):
    """One shape-preserving Triton launch for reading a program's kernels and binaries."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    def kernel(source, out):
        out[...] = operation(source[...])

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(operand.shape, operand.dtype), name=name,
                          compiler_params=pltriton.CompilerParams(), interpret=interpret)


@functools.cache
def staged_copy(shape: tuple[int, ...], dtype, *, name=None):
    """A Mosaic GPU kernel copying its operand through shared memory by TMA: the least Mosaic kernel a test
    compiles for a generation."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    def body(source, out, staged, barrier):
        plgpu.copy_gmem_to_smem(source, staged, barrier.at[0])
        plgpu.barrier_wait(barrier.at[0])
        plgpu.copy_smem_to_gmem(staged, out)
        plgpu.wait_smem_to_gmem(0)

    return plgpu.kernel(body, out_type=jax.ShapeDtypeStruct(shape, dtype), kernel_name=name,
                        num_threads=1, thread_name="wg",
                        scratch_types=[plgpu.SMEM(shape, dtype), plgpu.Barrier(num_barriers=1)])


class Expected(NamedTuple):
    """What a public route's program shows compiled for a mesh of its GPUs (a case's `expected`): the mesh
    (`axes`, each axis's devices), each positional argument's placement on it (`specs`, a `PartitionSpec`
    each, None replicated), the launches it runs (`launches`, its kernel calls' names), an array a device's
    call of a launch reads (`shards`, by launch: some call of it reads an operand of this shape, a shard's
    where it runs per shard), and every collective it moves or sums by (`collectives`, each `(op, mesh
    axes)`: exactly these, `sharded.collective_axes` of its compiled program). A case missing any of them,
    or showing others, fails (`route_failures`)."""

    axes: tuple[tuple[str, int], ...]
    specs: tuple
    launches: frozenset[str]
    shards: Mapping[str, tuple[int, ...]] = MappingProxyType({})
    collectives: frozenset[tuple[str, frozenset[str]]] = frozenset()


def _device(generation: str, axes: tuple[tuple[str, int], ...] = (("data", 1),), memory: int | None = None
            ) -> Mesh:
    """A mesh of compile-only devices of `generation`, of `axes` (one device's by default), each stating
    `memory` where given (else the generation's least part's, `generation.target_config`)."""
    sizes = tuple(size for _, size in axes)
    devices = compile_only_gpus(generation, count=int(np.prod(sizes)), memory=memory)
    return Mesh(np.array(devices).reshape(sizes), tuple(name for name, _ in axes))


def lowered_for(fn, args, generation: str, expected: Expected | None = None, *, memory: int | None = None,
                kept: list | None = None):
    """`fn` traced on `args`, its abstract leaves placed on compile-only devices of the CUDA `generation`
    (`_device`: one, replicated, or `expected`'s mesh, each argument by its spec, each device stating
    `memory` where given), and lowered as on that GPU (`assumed`, the mesh's abstract devices) within its
    block's shared memory: what XLA compiles for it, never run. Its trace (`jax.stages.Traced`) appended to
    `kept` where given."""
    mesh = (_device(generation, memory=memory) if expected is None
            else _device(generation, expected.axes, memory=memory))
    specs = (None,) * len(args) if expected is None else expected.specs
    def placed_on(arg, sharding: NamedSharding):
        return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding)
                            if isinstance(leaf, jax.ShapeDtypeStruct) else leaf, arg)

    placed = tuple(placed_on(arg, NamedSharding(mesh, spec or PartitionSpec()))
                   for arg, spec in zip(args, specs, strict=True))
    with compiling_for(generation, mesh):
        traced = jax.jit(fn).trace(*placed)
        if kept is not None:
            kept.append(traced)
        return traced.lower()


@contextlib.contextmanager
def compiling_for(generation: str, mesh: Mesh) -> Iterator[None]:
    """Within the block, a program traces and lowers as on a compile-only GPU of the CUDA `generation`
    (`assumed`) over `mesh` (`_device`'s), within that GPU's block of shared memory: what `lowered_for`
    lowers a function in, and a program of Dew's compile point (`OuterProgram`) compiles in."""
    # Deviceless Mosaic lowering defaults to Hopper's limit, not this target's.
    # Its bound checks the total allocation, including barriers outside the scratch estimate.
    # On one GPU, on the mesh's concrete device, as a run's start lowers on its compile-only GPU
    # (`jax.set_mesh`): certification then lowers each launch on the mesh the program's call does
    # (`report._certifying_placement`), and the program reads those lowerings back (the Pallas lowering
    # cache keys both). Many devices' certification lowers on a mesh of its own whatever the program's.
    placing = jax.set_mesh(mesh) if mesh.size == 1 else jax.sharding.use_abstract_mesh(mesh.abstract_mesh)
    with (assumed(generation), placing,
          mgpu_core.artificial_shared_memory_limit(gpu_target(generation).shared_limit)):
        yield


@contextlib.contextmanager
def certifying_aside_afresh(device) -> Iterator[Counter]:
    """Within the block, launches certify beside its trace on `device` (`refusals.certifying`,
    `refusals.certifying_aside`, settled as it ends) past the verdicts any earlier run kept, each kept in a
    directory of the block's own (`verdict_store.verdicts_kept_in`); and the lowering workers' and the
    lowerings' events told meanwhile, counted by name (`workers/shipped`, `lowerings/unshared`, ...). Read
    from the host's store, an earlier run's verdicts (a CI host's run over main's tree, a test's earlier run)
    left the block nothing to certify, so it shipped nothing."""
    told: Counter = Counter()

    def heard(event, *args, **kwargs):
        if event.startswith(("/dew/mosaic_gpu/workers/", "/dew/mosaic_gpu/lowerings/")):
            told[event.rsplit("/", 2)[-2] + "/" + event.rsplit("/", 1)[-1]] += 1

    jax.monitoring.register_event_listener(heard)
    try:
        with (tempfile.TemporaryDirectory(prefix="dew-verdicts-") as verdicts,
              verdict_store.verdicts_kept_in(verdicts), refusals.certifying(device),
              refusals.certifying_aside()):
            yield told
    finally:
        jax.monitoring.unregister_event_listener(heard)


def refused(record: dict) -> bool:
    """Whether a compiled record failed as a program: its error, a block's resources its refusal asked past
    its GPU's (`asked`), or its Triton kernels' shared bytes past its block's limit (a GPU's record's alone,
    a TPU's stating none)."""
    return "error" in record or "asked" in record or (
        "shared" in record and record["shared"] > record["limit"])


def failures(found: list[dict]) -> list[str]:
    """Each compiled record's failure, if any: its error, what its refusal asked of a block, or its shared
    bytes past its block's limit."""
    def why(record: dict) -> str:
        if "error" in record:
            return record["error"]
        if "asked" in record:
            return "asks " + ", ".join(str(assembled.BlockNeed(resource, figure))
                                       for resource, figure in sorted(record["asked"].items()))
        return f"{record['shared']} shared bytes, limit {record['limit']}"

    return [f"{record['name']}: {why(record)}" for record in found if refused(record)]


def compile_kernels(cases, generation: str) -> list[dict]:
    """Each case (`name`, `call()` giving the kernel and abstract operands) on the CUDA `generation`,
    lowered as on that GPU on this host (`assumed`, `lowered_for`) and compiled by XLA for a compile-only
    device of it, never run: its name, the generation's block limit, the shared bytes its Triton kernels
    launch with (the most of any; those XLA refused, where it refused one), or the error, and the custom
    kernels its executable launches, a count of each by name (`launches`, `assembled.launched_kernels`).

    A cheap first filter: a kernel that does not compile or takes more shared memory than its GPU's
    block holds fails here as it would there, before a GPU is paid for. A program whose executable carries
    no Triton kernel fails too: nothing states its kernel's shared bytes (`triton_evidence`)."""
    found: list[dict] = []
    for case in cases:
        record = _header(case, generation)
        found.append(record)
        compiled = _compiled(case, generation, record)
        if compiled is None:
            continue
        launched, calls = compiled
        record.update(triton_evidence(calls, launched))
    return found


def triton_evidence(calls: dict[str, int], launched: list[tuple[str, int]]) -> dict:
    """What a program's executable says of its Triton kernels (`launched`, `assembled.launched_kernels`: each
    custom kernel it launches by name, with the shared bytes its launch asks), its calls by name with the
    call sites of each (`calls`, the lowering reader's `triton_kernels`, which owns the inventory): the
    largest shared bytes a call launches with, or why it says nothing. Each Triton call launches a kernel of
    its own, named as the call is, XLA numbering a name's later calls (recurrence_cumulated__1); a call with
    no such launch, or a program that calls no Triton kernel, is no evidence its kernel compiled within its
    block (row 1381). The gate reads the executable because XLA can omit its thunk dump."""
    launches: dict[str, list[int]] = {}
    for name, shared in launched:
        launches.setdefault(UNIQUIFIED.sub("", name), []).append(shared)
    counts = {name: len(sizes) for name, sizes in launches.items()}
    if not calls:
        return {"launches": counts, "error": "XLA's program calls no Triton kernel"}
    missing = sorted(name for name, count in calls.items() if counts.get(name, 0) < count)
    if missing:
        return {"launches": counts,
                "error": f"no launch of its own states the shared bytes of {', '.join(missing)}"}
    return {"launches": counts, "shared": max(size for name in calls for size in launches[name])}


def _uncertified_since(uncertified: dict) -> list[str]:
    """Each launch the lowering could not certify since `uncertified` was read (`report.uncertified`)."""
    return [f"{type(key[0]).__name__ if not isinstance(key[0], str) else key[0]} at {key[1]}: {why}"
            for key, why in report.uncertified().items() if key not in uncertified]


def _certifications_read(certifications) -> list[dict]:
    """Each launch's op, config and kernel resources, including the verdict for a declined case."""
    return [{"op": found.op, "config": repr(found.config),
             "kernels": {name: [binary.registers, binary.spills, binary.refused]
                         for name, (_, binary) in found.kernels.items()}}
            for found in certifications]


def _compiled(case, generation: str, record: dict, directory: str | None = None, *,
              earlier: Mapping[str, dict] | None = None, judge: report.Judge | None = None,
              decoded: bool = True, seen: list | None = None
              ) -> tuple[list[tuple[str, int]], dict[str, int]] | None:
    """Lower the case under the target GPU's compiler and retain the evidence its gate reads.
    Without a dump directory, return the executable's Triton launches and lowered calls.
    Otherwise collect each body's stated scratch, PTX and binaries. Builds that select identical programs can
    share compilation and judge their own binaries against the same modules and caller list."""
    fn, args = case.call()
    expected = getattr(case, "expected", None)
    lowering, compile_dump = ((Path(directory, "lowering"), Path(directory, "compiling")) if directory
                              else (None, None))
    for dumped in (lowering, compile_dump):
        if dumped is not None:
            dumped.mkdir()
    dumping = _dumped(str(lowering)) if lowering is not None else contextlib.nullcontext()
    uncertified = report.uncertified()
    certifying = len(report.certifications())
    try:
        with dumping, refusals.certifying(compile_only_gpus(generation)[0]):
            evidence = getattr(case, "trace_evidence", None)
            kept = [] if evidence is not None else None
            lowered = lowered_for(fn, args, generation, expected, kept=kept)
    except Exception as error:  # A case that does not lower is its own failure.
        # One a block's shared memory does not hold asks its bytes, as XLA's refusal of a compiled one does.
        if asked := lowering_asked(error):
            record["asked"] = asked
        else:
            record["error"] = f"it does not lower: {str(error)[-800:]}"
        # A derivation the assembler exhausted refuses at trace: preserve typed exhaustion, uncertified
        # failures and certifications so unrelated lowering failures cannot masquerade as exhaustion (6730).
        record["exhausted"] = isinstance(error, refusals.Exhausted)
        return None
    finally:
        record["uncertified"] = _uncertified_since(uncertified)
        held = report.certifications()
        current = held[certifying:]
        record["certifications"] = _certifications_read(current)
        if seen is not None:
            seen.extend(current)
    if evidence is not None and kept is not None:
        record["trace_evidence"] = evidence(kept[0])
    calls = [call for call in kernel_calls(lowered, unrun=True) if call.kind == "mosaic_gpu"]
    # Synchronization is a property of the module, independent of which launch called it.
    bodies = {body: mosaic_launch(body) for body in dict.fromkeys(call.ir for call in calls)}
    if unsynced := [issue for launch in bodies.values() for issue in launch.unsynced]:
        record["error"] = "its tensor-core commits pass another warp's wait: " + "; ".join(unsynced)
        return None
    modules = record["modules"] = report.kernel_modules(calls)
    record["callers"] = {name: list(owners) for name, owners in kernel_callers(calls).items()}
    # Certification may already have run in an earlier case. Keep only the modules under test.
    record["certified"] = {name: module for found in held for name, (module, _) in found.kernels.items()
                           if modules.get(name) == module}
    if directory is not None:
        named = {kernel_names.launch_name(call.name, call.launch): bodies[call.ir] for call in calls}
        record["scratch"] = {name: [launch.scratch, launch.columns] for name, launch in named.items()}
        record["allocated"] = {name: launch.allocated for name, launch in named.items()}
    printing = _dumped(str(compile_dump)) if compile_dump is not None else contextlib.nullcontext()
    mesh = _device(generation, expected.axes) if expected is not None else None

    def compiled() -> compile_records.Compile:
        executable = lowered.compile()
        if compile_dump is not None:
            _held_printed(compile_dump, modules)
        proto = None
        if mesh is not None:
            (module,) = executable.runtime_executable().hlo_modules()
            proto = module.as_serialized_hlo_module_proto()
        return compile_records.Compile(assembled.executable_thunks(executable), proto)

    try:
        with printing:
            key = record["lowered"] = _record_key(lowered, generation, mesh)
            # A refused program's verdict is no build's but its own: another build compiles it afresh.
            if (same := (earlier or {}).get(key)) is not None and not refused(same):
                record.update({k: same[k] for k in ("binaries", "route", "thunks") if k in same},
                              same=same["name"])
                return None
            made = compile_records.kept(key, compiled, program=True, routed=mesh is not None)
    except jax.errors.JaxRuntimeError as error:
        # Every resource its refusal names, a Blackwell kernel's tensor memory columns among them.
        if asked := compiling.resources_asked(error.payloads):
            record["asked"] = asked
        else:
            record["error"] = f"XLA does not compile it: {str(error)[-800:]}"
        return None
    finally:
        if compile_dump is not None:
            _read_printed(compile_dump.glob("*.ptx"), modules)
    if mesh is not None and made.module is not None:
        record["route"] = _route(lowered, made.module, mesh)
    record["thunks"] = [name for name, _ in made.thunks]
    if directory is None:
        calls = triton_kernels(lowered)
        record["resources"] = triton_resources(made.thunks, calls)
        return assembled.launched_kernels(made.thunks), calls
    record["binaries"] = _executable_binaries(made.entries, modules, judge, decoded=decoded)
    return None


def triton_resources(thunks: list[tuple[str, bytes]], calls: Mapping[str, int]) -> dict[str, tuple[int, int]]:
    """Each Triton kernel a program `calls` (by name), its registers and its stack frame's bytes a thread
    (spills and locals) as its executable's binary states them (`assembled.carried_entries` of its
    `thunks`): what its launch holds, beside the shared bytes its launch asks (`triton_evidence`)."""
    return {binary.kernel: (binary.registers, binary.frame)
            for binary, _ in assembled.carried_entries(thunks, named=tuple(calls)) if binary.kind == "triton"}


def _native_ptxas(generation: str) -> Path | None:
    """The ptxas this process's Mosaic GPU assembles `generation`'s kernels with: its own CUDA build's
    (`_ordered_builds`' first, `dew._devices.cuda_builds`), None where the generation runs none of them."""
    native = [build for build in _ordered_builds(generation) if build in cuda_builds()]
    return ptxas_of(native[0]) if native else None


def _record_key(lowered, generation: str, mesh: Mesh | None,
                options: jax.stages.CompilerOptions | None = None) -> str:
    """`compile_records.key` of `lowered`'s compile under `options` for the compile-only devices it targets
    (their kinds) and, for a route, the mesh it is read over, its kernels assembled for `generation` by the
    ptxas this process's Mosaic GPU compiles with (`_native_ptxas`)."""
    devices = compiling.target_devices(lowered)
    kinds = None if devices is None else [device.device_kind for device in devices]
    shape = None if mesh is None else dict(mesh.shape)
    return compile_records.key(lowered, options, (kinds, shape), _native_ptxas(generation), _arch(generation))


@contextlib.contextmanager
def _certifications_kept(generation: str) -> Iterator[None]:
    """Within the block, each launch certification compiles alone (`report.compiling_alone`) read from its
    kept record where one is (`compile_records`): its executable's thunks as compiled, which certification
    reads its kernels' binaries from afresh (`report._launch_binaries`), its PTX printed again as the compile
    printed it; else compiled and kept."""

    def compiled_alone(lowered, compiled: Callable) -> list[tuple[str, bytes]]:
        stated = _record_key(lowered, generation, None, compiling.targeted(lowered, None))
        return compile_records.kept(stated, lambda: compile_records.Compile(compiled(lowered))).thunks

    with report.compiling_alone(compiled_alone):
        yield


def _executable_binaries(entries: list[tuple[assembled.Binary, bytes]], modules: Mapping[str, str],
                         judge: report.Judge | None, *, decoded: bool = True) -> list[dict]:
    """`thunks`' kernel binaries (`assembled.carried_entries` of one serialized executable) as JSON dicts
    (`_compiled`): when `judge` is `_Rebuilt` and rebuilds every kernel from dumped PTX (`_assembly`),
    return those rebuilt binaries directly without running `nvdisasm` on the host compiler's cubins; whenever
    any kernel is non-Mosaic, lacks dumped PTX (`unjudged`), or is rejected by `judge.build`'s ptxas
    (`rejected`), decode the same extracted cubins via `assembled.decoded_entry` so native disassembly is
    preserved without re-serializing or re-parsing thunks. Without `decoded`, a binary no `_Rebuilt` judge
    supplies is taken as its ELF states it (its registers, frame, shared bytes and launch), nothing
    disassembled: a check of those alone reads no SASS, whose listing took more than half a Triton
    shared-memory cell's time. A judge's rebuilt binaries are its build's own, so they are supplied whatever
    `decoded` says."""
    if isinstance(judge, _Rebuilt):
        mapped = [modules.get(item.traced) for item, _ in entries
                  if item.kind == "mosaic_gpu"]
        if len(mapped) == len(entries) and all(module in PTX for module in mapped):
            binaries = judge.assemble(mapped)
            supplied = [_rebuilt(item, binary)
                        for (item, _), module in zip(entries, mapped, strict=True)
                        if module is not None and (binary := binaries[module].binary) is not None]
            if len(supplied) == len(entries):
                return [dataclasses.asdict(item) for item in supplied]
    return [dataclasses.asdict(item) for item in assembled.decoded_entries(entries, decoded=decoded)]


def _route(lowered, module: bytes, mesh: Mesh) -> dict:
    """What a compiled route shows (`Expected`): its launches by name, the operands each of their calls
    reads, and its collectives over `mesh` in its compiled `module` (its serialized `HloModuleProto`), JSON's
    types (a record a process of its own writes back). Read afresh each run from the lowered program and the
    module its compile record keeps (`compile_records`), so an edit to a reader judges kept compiles again
    (row 15516). Its launches are those a run of it reaches (`kernel_calls`), not a loop's of no trips, which
    the resource compile reads all the same (`unrun`): a route whose launch never runs does not take it."""
    calls = kernel_calls(lowered)
    shards: dict[str, list] = {}
    for call in calls:
        # By its kernel's name less its launch's digest (`launch_names.named`), as a route states it.
        kernel = kernel_names.kernel_of(call.name)[0]
        shards.setdefault(kernel, []).append([list(shape) for shape in call.operands])
    return {"launches": sorted(shards), "shards": shards,
            "collectives": sorted([op, sorted(axes)]
                                  for op, axes in collective_axes(module, mesh))}


def route_failures(cases, found: list[dict]) -> list[str]:
    """Each routed case (its `expected`) whose compiled program misses a launch it states, reads no shard it
    states in any call of a launch, or moves or sums by collectives other than the plan's, or that left no
    program to read: the route's own evidence, beside its kernels' resources."""
    failed = []
    for case, record in zip(cases, found, strict=True):
        if (expected := getattr(case, "expected", None)) is not None:
            # Each build's run of the case (`runs`), its own program's route as much as the first's.
            failed += [failure for run in runs([record]) for failure in _route_failures(run, expected)]
    return failed


def _route_failures(run: dict, expected) -> list[str]:
    """`route_failures` of one run of a routed case against its `expected` route, its selection its build's
    only where its build judged every kernel it certified (`_unjudged`)."""
    failed = _unjudged(run)
    if (route := run.get("route")) is None:
        return [*failed, f"{run['name']}: no compiled program states its route ({run.get('error', 'none')})"]
    if missing := sorted(expected.launches - set(route["launches"])):
        failed.append(f"{run['name']}: no launch of {', '.join(missing)} (it ran {route['launches']})")
    for name, shape in expected.shards.items():
        calls = route["shards"].get(name, [])
        if not any(list(shape) in operands for operands in calls):
            failed.append(f"{run['name']}: no call of {name} reads a {list(shape)} shard "
                          f"(its calls read {calls})")
    collectives = {(op, frozenset(axes)) for op, axes in route["collectives"]}
    if collectives != expected.collectives:
        failed.append(f"{run['name']}: collectives {sorted(map(_named, collectives))}, where its plan states "
                      f"{sorted(map(_named, expected.collectives))}")
    return failed


def _named(collective: tuple[str, frozenset[str]]) -> str:
    """A collective as a failure names it: its op over its axes."""
    op, axes = collective
    return f"{op} over {'/'.join(sorted(axes)) or 'no axis'}"


def _judged_binaries(record: dict, modules: dict, judge: report.Judge) -> list[assembled.Binary]:
    """Keep program order. Distinct compilers may use the same kernel name."""
    entries = {}
    for index, item in enumerate(record.get("binaries", ())):
        notes = tuple(assembled.AssemblerNote(**note) for note in item.get("notes", ()))
        binary = assembled.Binary(**{**item, "notes": notes})
        entries[str(index)] = (modules.get(binary.traced), binary)
    return [binary for _, binary in judge(entries).values()]


_DUMPING = threading.Lock()
"""Held while Mosaic's dumps are on (`_dumped`)."""


@contextlib.contextmanager
def _dumped(directory: str):
    """Mosaic GPU's PTX of each module the block builds or compiles written into `directory`, each module's
    own file (`<basename>.ptx`): the dump a module's options take (`get_or_set_dump_options`,
    MOSAIC_GPU_DUMP_TO with only this kind named), never a print. MOSAIC_GPU_DUMP_TO with no kind named turns
    every dump on, its layout inference's constraint system among them, each variable printing its
    operation: 47.6 of a Kimi Linear A100 forward cell's 138 seconds (cProfile, armada, 9e65ee222). The gate
    compiles one case at a time in its process, which sets nothing else, as Mosaic reads these settings in
    every compile."""
    switches = {"MOSAIC_GPU_DUMP_TO": directory, "MOSAIC_GPU_DUMP_PTX": "1"}
    with _DUMPING:
        before = {name: os.environ.get(name) for name in switches}
        os.environ.update(switches)
        try:
            yield
        finally:
            for name, value in before.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def stated_outputs(lowered: jax.stages.Lowered, target: str | None = None) -> list[tuple[int, list | None]]:
    """Each custom call of `lowered` (of the call target `target`, every one where None), in the order JAX
    lowered them, a call no run reaches among them (`_read`'s `unrun`: XLA compiles it all the same): the
    outputs it defines (its results less those aliasing an operand, a ref it writes in place) and the
    dimensions it states them by (`outputs.OUTPUT_DIMS`, parsed: a list an output, its every dimension's
    `[operand, axis]` pairs; None where it states none), as XLA's compiler reads its frontend attribute."""
    from jax.extend.mlir import ir

    from dew.nn.kernels import lowered as reading
    from dew.nn.kernels.templates.outputs import OUTPUT_DIMS

    def read(called: str, operation) -> tuple[int, list | None] | None:
        if target is not None and called != target:
            return None
        aliased = (len(ir.ArrayAttr(operation.attributes["output_operand_aliases"]))
                   if "output_operand_aliases" in operation.attributes else 0)
        stated = reading._frontend(operation.attributes).get(OUTPUT_DIMS)
        return len(operation.results) - aliased, None if stated is None else json.loads(stated)

    return [call for call, _ in reading._read_calls(lowered, read, unrun=True, weighted=False)]


def gate_generations(dtype=jnp.bfloat16, *, stated: bool = False, scoped: bool = False, tpu: bool = False,
                     needs: Callable[[Any, Any], bool] | None = None,
                     by_facts: bool = False) -> tuple[str, ...]:
    """The generations a compile gate's cells take for a template's launches of `dtype` (its launch's
    `stated`, `scoped` and `tpu`, as it asks `bundles.of`): one for each CUDA architecture Dew names a device
    of whose bundles serve the launch (`bundles.of` not None), the earliest named, so its launches are
    compiled on every family they run on (each architecture's multiprocessor and issuers,
    `targets.architecture`), never on a typed list (a recurrence gate of sm80 and sm90 alone left seven
    sm100 launches unseen). `needs(family, architecture)` is the
    typed fact a cell that is one family's by nature needs of it (an issuer, an instruction); every family's
    where None. `by_facts` keeps one of the architectures whose launches of `dtype` take the same bundle at
    the same shared memory (an L4's and an A10's 16-bit ones: Ada's FP8 cores serve no 16-bit launch)."""
    from dew.nn.kernels import targets
    from dew.nn.kernels.templates import bundles

    found: list[tuple[Any, str]] = []
    for name in sorted((name for name in TARGETS if capability(name) is not None), key=capability):
        architecture = targets.architecture(name)
        family = bundles.of(name, dtype, stated=stated, scoped=scoped, tpu=tpu)
        if family is None:
            continue
        key = (type(family), family.name, TARGETS[name].shared_limit) if by_facts else architecture
        if not any(key == seen for seen, _ in found) and (needs is None or needs(family, architecture)):
            found.append((key, name))
    return tuple(name for _, name in found)


def compile_mosaic_kernels(cases, generation: str, builds: tuple[str, ...] | None = None) -> list[dict]:
    """Each Mosaic GPU case (`name`, `call()` giving the kernel and abstract operands) compiled as
    `compile_kernels` compiles Triton's, for a compile-only device of the CUDA `generation`, with Mosaic's
    own reports dumped (`_dumped`): its name, the generation's shared-memory and tensor-memory limits
    (`GpuTarget.tmem_columns`, 0 where it has none), and each of its kernels' report (`_read_kernels`),
    or the error. A process compiles for every capability, each module's PTX assembled for the target its
    module names (jaxlib's binary pass, `ObjectCapability`), so a gate's cells of several GPUs share one
    process. Where a module of its kernels was compiled in this process before the gate's, outside it, so
    that no PTX of it was dumped (`_undumped`: an earlier test certified the same launch; Mosaic compiles a
    module once a process), they are the records the test's own process gives, which compiles it first
    (`compiled_apart`)."""
    test = os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0]
    call = _CALLS[test]
    _CALLS[test] += 1
    found = _compiled_here(cases, generation, builds, test=test)
    if apart_records.RECORDS in os.environ:
        apart_records.written(Path(os.environ[apart_records.RECORDS]), test, call, found)
    elif _undumped(found):
        return compiled_apart(test, call)
    return found


def _undumped(found: list[dict]) -> bool:
    """Whether a run of `found`'s records (`runs`) has a kernel no PTX of which this process dumped
    (`_run`'s `dumped`), or one a build's run could not judge for want of it (`_Rebuilt.unjudged`)."""
    every = runs(found)
    return any(run.get("unjudged") for run in every) or any(
        not kernel["dumped"] for run in every for kernel in run.get("kernels", ()))


_CALLS: Counter[str] = Counter()
"""Each test's `compile_mosaic_kernels` calls so far, by node id: a process of its own keeps a test's records
by their order."""

_APART: dict[str, Path] = {}
"""The directory each test's process of its own wrote, by the test (`compiled_apart`)."""


def compiled_apart(test: str, call: int) -> list[dict]:
    """The records of `test`'s `call`-th Mosaic GPU compile from the test's own pytest process, which runs it
    and nothing before it: read only where the test passed there, as its records are written before its own
    checks and teardown (row 1877)."""
    if test not in _APART:
        _APART[test] = _ran_apart([test])
    return apart_records.read(_APART[test], test, call)


def _ran_apart(tests: list[str]) -> Path:
    """The directory a pytest process of its own wrote running `tests`: their records, their outcomes and its
    output (`apart_records`), kept until this process exits."""
    directory = Path(tempfile.mkdtemp(prefix="dew-mosaic-apart-"))
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    ran = subprocess.run([sys.executable, "-m", "pytest", *tests, "-q", "-p", "no:cacheprovider"],
                         cwd=Path(__file__).parent.parent,
                         env={**os.environ, apart_records.RECORDS: str(directory)},
                         capture_output=True, text=True, check=False)
    (directory / "output.txt").write_text(ran.stdout + ran.stderr)
    return directory


def inherited(kernel: dict, compiled: dict[str, dict], generation: str) -> dict:
    """Select the entire verdict from one build, including its performance losses.

    Triton has only executable evidence. A Mosaic body may use that evidence if no PTX was
    dumped and the installed compiler covers all builds. Unavailable evidence stays unread.
    """
    if kernel["planned"]:
        name = kernel_names.launch_name(kernel["kernel"], kernel["launch"])
        if name in compiled:
            return {**kernel, **compiled[name]}
    if kernel["binary_registers"] is not None and (not kernel["planned"] or _assembles_for(generation)):
        return {**kernel, "registers": kernel["binary_registers"], "spilled": kernel["binary_spilled"],
                "losses": kernel["binary_losses"], "ptxas": "its executable's binary"}
    unread = list(dict.fromkeys((*kernel["unread"], "registers", "spills")))
    return {**kernel, "registers": None, "spilled": None, "unread": unread}


def _assembles_for(generation: str) -> bool:
    """Whether this process's Mosaic GPU binaries are the verdict of every build `generation`'s GPUs run: its
    CUDA builds installed (`dew._devices.cuda_builds`) theirs exactly (`dew._builds.generation_builds`), the
    gate judging a kernel by its worst result under each (an H100 runs cuda13 and cuda12, whose spills differ,
    rows 5671, 5759, 5761; a B200 cuda13 alone)."""
    return tuple(cuda_builds()) == generation_builds(generation)


PTX: dict[str, str] = {}
"""Each Mosaic GPU module's PTX this process printed, by its module (`_read_printed`): a later compile of the
same module prints none, and its registers, spills, raise and its producer's decrease are read from this
under each build (`_assembly`)."""


BUILD_NVCC = {"cuda12": ("nvidia.cuda_nvcc", "nvidia-cuda-nvcc-cu12"),
              "cuda13": ("nvidia.cu13", "nvidia-cuda-nvcc")}
"""The Python namespace and wheel providing ptxas in each deployment lock. The CPU compile environment
installs both; the version to judge is the deployment's, not whatever executable the CPU lock supplied."""


@functools.cache
def installed_ptxas(build: str) -> Path | None:
    package, _ = BUILD_NVCC[build]
    root, _, _ = package.partition(".")
    if importlib.util.find_spec(root) is None:
        return None
    found = importlib.util.find_spec(package)
    if found is not None:
        for directory in found.submodule_search_locations or ():
            binary = Path(directory) / 'bin' / 'ptxas'
            if binary.is_file():
                return binary
    return None


@functools.cache
def ptxas_of(build: str) -> Path:
    """Use the nvcc version locked for this GPU build, and check that an installed Mosaic plugin of
    that build actually selects the same assembler. The GPU-free gate also rebuilds PTX for a build
    whose plugin is absent: its deployment lock sets the required version in that case."""
    from dew.nn.kernels.templates import assemblers as providers

    package, wheel = BUILD_NVCC[build]
    lock = Path(__file__).resolve().parents[1] / 'locks' / f'{build}.txt'
    matches = set(re.findall(rf'^{re.escape(wheel)}==([^;\s]+)', lock.read_text(), re.MULTILINE))
    if len(matches) != 1:
        raise RuntimeError(f"{lock} must pin one {wheel} for the compile gate, found {sorted(matches)}")
    release, = matches
    ptxas = installed_ptxas(build)
    if ptxas is None:
        raise RuntimeError(f"no ptxas in {package}: the gate judges {build} with CUDA {release}")
    identity = providers.ptxas_identity(ptxas.resolve())
    if identity is None or identity.version != release:
        raise RuntimeError(f"{ptxas} must be {wheel} {release} from {lock}; read {identity}")
    if cuda_builds() == [build]:
        provider = providers.mosaic()
        if provider != ('SubprocessCompilationProvider', identity.build):
            raise RuntimeError(f"{ptxas} ({identity.build}) cannot judge {build}: Mosaic provider {provider}")
    return ptxas


def assemblers(generation: str) -> tuple[Path, ...]:
    """The ptxas of each CUDA build this environment judges a GPU of `generation` under (`judged_builds`,
    newest first), the gate judging its kernels under every one (`_compiled_reports`): a B200 runs the cuda13
    build alone, whose PTX compiler held kernels 12.9 spilled 4 to 16 bytes of and spilled kernels 12.9 held
    (rows 5671, 5759 and 5761)."""
    return tuple(ptxas_of(build) for build in judged_builds(generation))


@functools.cache
def judged_builds(generation: str) -> tuple[str, ...]:
    """The CUDA builds this environment judges a GPU of `generation` under: on a host with no GPU (the
    kernel-compile environment, holding each build's nvcc beside the cuda12 plugin it compiles with:
    locks/cpu.txt), or an environment with no CUDA plugin, every build the generation runs
    (`generation_builds`); on a host with one, the builds of the CUDA plugin its environment installs among
    them, as a GPU node's environment holds its own build's toolchain alone (its cuda12 lock has no CUDA 13
    ptxas, which would become its CUDA root: rows 4162, 8769). A generation none of whose builds this GPU
    environment's plugin is is refused, never judged under none. Asked once a generation, as nvidia-smi
    answers in seconds."""
    builds = generation_builds(generation)
    if not cuda_builds() or nvidia_gpus() is None or all(installed_ptxas(build) for build in BUILD_NVCC):
        return builds
    own = tuple(build for build in builds if build in cuda_builds())
    if not own:
        raise RuntimeError(f"{generation}'s GPUs run JAX's {', '.join(builds)} build, which this GPU host's "
                           f"environment ({', '.join(cuda_builds()) or 'no CUDA plugin'}) does not install: "
                           "its kernels are judged in the kernel-compile environment")
    return own

PROGRAMS = re.compile(r"\.minnctapersm (\d+)")
"""The programs a multiprocessor holds of a kernel at once (`.minnctapersm`, Mosaic's `min_blocks_per_sm`), as
ptxas bounds its registers by them (`cap`)."""


def _arch(generation: str) -> str:
    """ptxas's target for the CUDA `generation`: its capability, architecture-specific from Hopper on."""
    major, minor = capability(generation) or (0, 0)
    return f"sm_{major}{minor}{'a' if major >= 9 else ''}"


def _assembled(ptx: str, generation: str, ptxas: Path) -> compile_evidence.Evidence:
    """A whole PTX module assembled by `ptxas` for `generation` as Mosaic GPU assembles a kernel's
    (`assembly_report`: whole, so ptxas honors register transfers, its report kept), and what ptxas reported
    of it, typed; ptxas's refusal (its error) where it made no binary. No listing."""
    major, minor = capability(generation) or (0, 0)
    try:
        cubin, registers, spilled, notes = mosaic_gpu_records.assembly_report(
            ptx, f"{major}.{minor}{'a' if major >= 9 else ''}", str(ptxas))
    except RuntimeError as refused:
        return compile_evidence.Evidence(None, None, (), str(refused), None, None)
    return compile_evidence.Evidence(registers, spilled, tuple(map(tuple, notes)), None, cubin, None)


def _native_reports(modules: Mapping[str, str], generation: str, build: str,
                    binaries: list[assembled.Binary]) -> dict[str, dict]:
    """Reuse the installed toolchain's own cubin and typed ptxas report. The fork records
    per-entry spills only for a single entry with no shared-memory spilling. An ambiguous
    dump, unmeasured spill count or different assembly mode still needs a separate run."""
    if not binaries or cuda_builds() != [build] or os.getenv("JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS"):
        return {}
    ptxas_of(build)  # Check the selected provider against the deployment lock.
    found = {}
    for binary in binaries:
        if binary.kind != "mosaic_gpu" or binary.spilled is None or binary.blocked is not None:
            continue
        name = binary.traced
        ptx = PTX.get(modules.get(name, ""), "")
        if not ptx or not re.search(rf"(?m)^\s*\.target\s+{_arch(generation)}\b", ptx):
            continue
        entries = compile_records.PTX_ENTRY.findall(ptx)
        if len(entries) != 1 or kernel_names.launch_name(*kernel_names.kernel_of(entries[0])) != name:
            continue
        found[name] = {"registers": binary.registers, "spilled": binary.spilled,
                       "losses": tuple(note.code for note in binary.notes if note.code in LOSSES),
                       "ptxas": "its executable's binary"}
    return found


def _compiled_reports(modules: Mapping[str, str], generation: str, build: str, *,
                      binaries: list[assembled.Binary] | None = None,
                      judge: report.Judge | None = None) -> dict[str, dict]:
    """Assemble only bodies whose build has not already supplied a complete verdict."""
    found = _native_reports(modules, generation, build, binaries or [])
    pending = {name: module for name, module in modules.items() if name not in found}
    if not pending:
        return found
    made = (judge.assemble(pending.values()) if isinstance(judge, _Rebuilt) else
            _assemblies(pending.values(), generation, build, decoded=build not in cuda_builds()))
    for name, module in pending.items():
        if module not in made:
            continue
        binary, refusal = made[module]
        if binary is None:
            found[name] = {"unassembled": (refusal or "")[-400:]}
        else:
            found[name] = {"registers": binary.registers, "spilled": binary.spills,
                           "losses": tuple(note.code for note in binary.notes),
                           "ptxas": f"{build}'s compile of its PTX"}
    return found


def _compiled_here(cases, generation: str, builds: tuple[str, ...] | None = None, *,
                   test: str | None = None) -> list[dict]:
    """Each case runs under every requested assembler. The first build supplies a candidate,
    never a verdict, to later builds. Reuse requires equality through all prior ladder decisions.
    """
    ordered = _ordered_builds(generation)
    if builds is not None and (not builds or not set(builds) <= set(ordered)):
        raise ValueError(f"{generation}'s GPUs run {ordered} under this environment, not {builds}")
    judged = ordered if builds is None else tuple(build for build in ordered if build in builds)
    paired = _paired(test, generation, judged, [case.name for case in cases])
    keeping = test is not None and len(judged) == 1 and judged[0] in cuda_builds()
    found, made = [], {}
    for case in cases:
        first, certified = paired[case.name] if paired is not None else (None, ())
        runs: dict[str, dict] = {}
        with report.judged_alike():
            for build in judged:
                run = _header(case, generation)
                if runs:
                    run["name"] = f"{case.name} under {build}"
                judge = _Bound() if build in cuda_builds() else _Rebuilt(build, generation)
                alike = None
                if first is not None and isinstance(judge, _Rebuilt):
                    alike = _judged_alike(first, certified, judge)
                    if alike is None:
                        judge = _Rebuilt(build, generation)  # discard the probe's failed assemblies
                reuse = first is not None and alike is not None
                scope = contextlib.nullcontext() if reuse else _compiling_case(build, generation, judge)
                with scope as directory:
                    if first is not None and alike is not None:
                        local = {"name", "builds", "build", "kernels", "stated_models", "certifications"}
                        run.update({k: v for k, v in first.items() if k not in local})
                        run.update(same=first["name"], certifications=_certifications_read(alike))
                    else:
                        earlier = {each["lowered"]: each for each in runs.values() if "lowered" in each}
                        seen = []
                        _compiled(case, generation, run, directory, earlier=earlier, judge=judge, seen=seen)
                        if first is None:
                            first, certified = run, tuple(seen)
                    _read_kernels(run, generation, build, judge)
                if isinstance(judge, _Rebuilt):
                    run.update(unjudged=judge.unjudged, rejected=judge.rejected,
                               unqualified=sorted(set(judge.unqualified)))
                if paired is not None and test is not None and (
                        alike is None or _stepped_by(run) != _stepped_by(paired[case.name][0])):
                    _PAIRED[test, generation, build] = -1
                runs[build] = run
        record = runs.pop(judged[0])
        record["builds"] = runs
        found.append(record)
        if keeping:
            made[case.name] = (copy.deepcopy(record), certified)
    if keeping and test is not None:
        _FIRST_CALLS.setdefault((test, generation), []).append(made)
    return found


_FIRST_CALLS: dict[tuple[str, str], list[dict[str, tuple[dict, tuple]]]] = {}
"""Each test's calls of its generation's first build alone (`each_build`'s, `_compiled_here`), in order: each
case's record by its name (a copy, whatever the test does with its own), with the certifications its run
made."""

_PAIRED: dict[tuple[str, str, str], int] = {}
"""Each test's calls so far of another build alone, by its generation and that build: how many held every
verdict of the first build's call of their order (`_paired`), -1 once one did not."""


def _paired(test: str | None, generation: str, judged: tuple[str, ...], names: list[str]) -> dict | None:
    """Pair equal calls in order until either build steps differently. A test's next call can
    depend on every previous refusal, including a change in the role that spilled."""
    if test is None or len(judged) != 1 or judged[0] in cuda_builds():
        return None
    calls = _FIRST_CALLS.get((test, generation), [])
    key = test, generation, judged[0]
    index = _PAIRED.get(key, 0)
    if not 0 <= index < len(calls) or list(calls[index]) != names:
        _PAIRED[key] = -1
        return None
    _PAIRED[key] = index + 1
    return calls[index]


def _stepped_by(run: dict) -> tuple:
    """Every input a gate uses to step past a build's refusal."""
    return (refused(run), run.get("error"), run.get("shared"), tuple(sorted(run.get("asked", {}).items())),
            spill_roles([run]), bool(_run_failures(run)))


def _refusals(certification: report.Certification) -> dict:
    """Derivation reads both the refused entries and which roles need fewer registers."""
    return {name: binary.spilled_in for name, (_, binary) in certification.kernels.items() if binary.refused}


def _judged_alike(first: dict, certified: tuple, judge: "_Rebuilt") -> list | None:
    """Retain the first selection only if the second assembler independently reached every decision.
    A cache hit has no independent compile to judge. Missing PTX and assembly errors also require
    the second build's own trace.
    """
    if any(field in first for field in ("error", "asked", "shared")) or "lowered" not in first:
        return None
    alike = []
    for found in certified:
        if found.stored:
            return None
        remade = judge(dict(found.kernels))
        rebuilt = dataclasses.replace(found, kernels=remade)
        if remade.keys() != found.kernels.keys() or _refusals(rebuilt) != _refusals(found):
            return None
        alike.append(rebuilt)
    return None if judge.unjudged or judge.rejected else alike




def _header(case, generation: str) -> dict:
    """A case's record before it compiles: its name, generation, block limit and the models it states."""
    models = getattr(case, "models", None) or {}
    return {"name": case.name, "generation": generation, "limit": gpu_target(generation).shared_limit,
            "models": {name: model.record() for name, model in models.items()}}


@contextlib.contextmanager
def _compiling_case(build: str, generation: str, judge: report.Judge) -> Iterator[str]:
    """A real compile. JAX's persistent cache would load an executable without printing its PTX."""
    with (tempfile.TemporaryDirectory(prefix="dew-mosaic-") as directory, _cache.uncached(),
          verdict_store.verdicts_kept_in(directory), refusals.scope(), report.judging(build, judge),
          _certifications_kept(generation)):
        yield directory


def _read_kernels(record: dict, generation: str, build: str, judge: report.Judge) -> None:
    """Associate each judged body with every caller's model, even on a reused executable."""
    target = gpu_target(generation)
    modules = record.get("modules") or {}
    binaries = _judged_binaries(record, modules, judge)
    entries = reports(record.get("scratch", {}), binaries, modules, allocated=record.get("allocated"))
    compiled = _compiled_reports(modules, generation, build, binaries=binaries, judge=judge)
    models, kernels = {}, []
    with assumed(target):
        for entry in entries:
            kernel = inherited(dataclasses.asdict(entry), compiled, generation)
            ptx = PTX.get(entry.module, "") if entry.module is not None else ""
            if entry.planned:
                callers = record.get("callers", {}).get(entry.traced, [entry.launched])
                kernel["launched"] = callers[0] if len(callers) == 1 else None
                stated = models[entry.traced] = []
                for caller in callers:
                    launch = refusals.traced(caller) if caller else None
                    model = None if launch is None else launch.kernels.get(entry.kernel)
                    stated.append(None if model is None else model.record())
            kernel["dumped"] = bool(ptx) or not entry.planned
            programs = int(held[1]) if (held := PROGRAMS.search(ptx)) else 1
            kernel["cap"] = (entry.raised if entry.raised is not None else None if entry.threads is None
                             else resources.thread_share(entry.threads, programs))
            kernels.append(kernel)
    record.update(build=build, kernels=kernels, stated_models=models, tmem_limit=target.tmem_columns or 0)


def each_build(generation: str) -> Iterator[str]:
    """Each CUDA build `generation`'s GPUs run here (`judged_builds`, this process's compiler's first), its
    block within refusals of its own (`refusals.scope`): a gate that steps launches down by their spills
    steps each build's by that build's alone (`compile_mosaic_kernels`' `builds`), so a build that holds keeps
    the tiles it derived where another steps down."""
    for build in _ordered_builds(generation):
        with refusals.scope():
            yield build


def _ordered_builds(generation: str) -> tuple[str, ...]:
    """The builds `generation`'s GPUs run (`judged_builds`), this process's compiler's own first
    (`dew._devices.cuda_builds`): its run certifies by the compiles it makes, every other by its build's
    assembler (`_Rebuilt`)."""
    return tuple(sorted(judged_builds(generation), key=lambda build: build not in cuda_builds()))


def _held_printed(directory: Path, modules: Mapping[str, str]) -> None:
    """Into `directory`, beside a program's compile's dumps, the PTX this process printed before of each of
    `modules`' kernels that compile printed none the gate binds (`PTX`; `compile_records.usable_dumps`:
    Mosaic compiles a module once a process). Keep each kernel's PTX for every reader."""
    printed = compile_records.usable_dumps({path: path.read_text() for path in directory.glob("*.ptx")})
    for name, module in modules.items():
        if name not in printed and module in PTX:
            Path(directory, f"{name}_held.ptx").write_text(PTX[module])


def _read_printed(dumps: Iterable[Path], modules: Mapping[str, str]) -> None:
    """Each PTX module Mosaic GPU dumped (`_dumped`) of `dumps` whose kernel's name and launch (its entry's,
    `kernel_names.kernel_of`) `modules` names, kept by the module `modules` gives it (`PTX`): a program's
    calls' (`report.kernel_modules`, its compile's dumps) or a certification's own kernels' (the dumps its
    own compile wrote, `_Bound.compiling`), each dump read again only once it changes (`_READ`: Mosaic
    numbers each compile's dumps afresh, so a later module may be written over an earlier one's file); two
    fresh dumps of one name bound to neither (`compile_records.usable_dumps`, which a kept record's PTX is
    held to). A module's PTX is never another's of its name:
    Mosaic compiles a module once a process, so a later run's certification of it prints none and reads the
    PTX its first compile printed, by its module (`_Rebuilt`)."""
    fresh: dict[Path, tuple[tuple[int, int], str]] = {}
    for path in sorted(dumps):
        stamp = (status := path.stat()).st_mtime_ns, status.st_size
        if _READ.get(path) != stamp:
            fresh[path] = stamp, path.read_text()
    usable = compile_records.usable_dumps({path: text for path, (_, text) in fresh.items()})
    for name, path in usable.items():
        if name in modules:
            _READ[path], PTX[modules[name]] = fresh[path]


_READ: dict[Path, tuple[int, int]] = {}
"""Each PTX dump `_read_printed` read, by its path, as it was when read (its modification time and size)."""


@dataclasses.dataclass(eq=False)
class _Bound:
    """This process's compiler's run's judge (`report.judging`, a `report.Judge`): each certification's
    kernels as compiled, the PTX its own compile printed (`compiling`: the dumps it wrote, a failed one's
    none of the next's) bound to its own kernels' modules as it certifies (`_read_printed`), which another
    build's run of the case reads (`_Rebuilt`: Mosaic compiles a module once a process, so that run's
    prints none)."""

    fresh: list[Path] = dataclasses.field(default_factory=list, init=False)
    """The PTX dumps the last certification's compile wrote (`compiling`)."""

    @contextlib.contextmanager
    def compiling(self) -> Iterator[None]:
        dumping = os.environ.get("MOSAIC_GPU_DUMP_TO")
        before = compile_records.printed(dumping)
        try:
            yield
        finally:
            self.fresh = [path for path, stamp in compile_records.printed(dumping).items()
                          if before.get(path) != stamp]

    def __call__(self, kernels: dict[str, tuple[str | None, assembled.Binary]]
                 ) -> dict[str, tuple[str | None, assembled.Binary]]:
        self._bind(kernels)
        return kernels

    def _bind(self, kernels: Mapping[str, tuple[str | None, assembled.Binary]]) -> dict[str, str]:
        modules = {name: module for name, (module, binary) in kernels.items()
                   if module is not None and binary.kind == "mosaic_gpu" and binary.blocked is None}
        _read_printed(self.fresh, modules)
        self.fresh = []
        return modules


@dataclasses.dataclass(eq=False)
class _Rebuilt(_Bound):
    """Judge each Mosaic module with this build's assembler. A shared-memory refusal has no
    binary to rebuild. Distinguish missing PTX, rejected assembly and unqualified Triton entries."""

    build: str
    generation: str
    unjudged: list[str] = dataclasses.field(default_factory=list)
    rejected: dict[str, str] = dataclasses.field(default_factory=dict)
    unqualified: list[str] = dataclasses.field(default_factory=list)
    made: dict[tuple[str, tuple[str, ...]], "Assembly"] = dataclasses.field(default_factory=dict, init=False)

    def assemble(self, modules: Iterable[str | None]) -> dict[str, "Assembly"]:
        """Certification, the executable and its report use this build's same assembly."""
        return _assemblies(modules, self.generation, self.build, held=self.made)

    def __call__(self, kernels: dict[str, tuple[str | None, assembled.Binary]]
                 ) -> dict[str, tuple[str | None, assembled.Binary]]:
        modules = self._bind(kernels)
        binaries = self.assemble(modules.values())
        return {name: (module, self._assembled(binaries.get(module) if module else None, binary))
                for name, (module, binary) in kernels.items()}

    def _assembled(self, made: "Assembly | None", binary: assembled.Binary) -> assembled.Binary:
        if binary.blocked is not None:
            return binary
        name = binary.entry
        if binary.kind != "mosaic_gpu":
            # A Triton kernel: no print of its PTX is read, its compiling build's verdict alone.
            self.unqualified.append(name)
            return binary
        if made is None:
            self.unjudged.append(name)
            return binary
        if (rebuilt := made.binary) is None:
            self.rejected[name] = (made.refusal or "")[-400:]
            return binary
        return _rebuilt(binary, rebuilt)


def _rebuilt(original: assembled.Binary, binary: assembled.Binary) -> assembled.Binary:
    return dataclasses.replace(binary, kernel=original.kernel, launch=original.launch, caller=original.caller,
                               shared=original.shared, index=original.index)


class Assembly(NamedTuple):
    """A module's PTX as one build's ptxas compiles it (`_assembly`): its cubin's binary, ptxas's verdict of
    it, None where ptxas made none, then why (`refusal`)."""

    binary: assembled.Binary | None
    refusal: str | None


def assembly_flags() -> tuple[str, ...]:
    """The arguments Mosaic GPU's assembler adds to each ptxas run of this process, as it forwards them
    (`assembly_report`'s options: `JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS` split at each space, empty parts
    skipped, a tab kept inside its part): what an assembly is beside its PTX, target and tools, so each cache
    of one keys them (`_assembly`, `compile_evidence.key`)."""
    return tuple(part for part in os.environ.get("JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS", "").split(" ") if part)


def _assemblies(modules: Iterable[str | None], generation: str, build: str, *,
                decoded: bool = True, held: dict[tuple[str, tuple[str, ...]], Assembly] | None = None
                ) -> dict[str, Assembly]:
    """Within one build share exact PTX, even across different module names or call sites, each assembled
    under the flags its run reads (`assembly_flags`, read once for them all)."""
    printed = {m: PTX[m] for m in modules if m is not None and m in PTX}
    index = {} if held is None else held
    flags = assembly_flags()
    fresh = tuple(dict.fromkeys(ptx for ptx in printed.values() if (ptx, flags) not in index))
    if fresh:
        made = compiling.independent(fresh, lambda ptx: _assembly(ptx, generation, build, decoded, flags))
        index.update(zip(((ptx, flags) for ptx in fresh), made, strict=True))
    return {module: index[ptx, flags] for module, ptx in printed.items()}


@functools.cache
def _assembly(ptx: str, generation: str, build: str, decoded: bool, flags: tuple[str, ...]) -> Assembly:
    """The exact PTX as JAX's CUDA `build`'s ptxas (`ptxas_of`) compiles it for
    `generation` as the GPU does under Mosaic GPU's added `flags` (`assembly_flags`), once a process: its
    report, read (`ptxas_read`), and its cubin's binary (`assembled.binary_of`, decoded when `decoded`), one
    verdict of ptxas's registers, spills and notes of a loss, None where ptxas made none."""
    ptxas = ptxas_of(build)
    disassembler = nvdisasm() if decoded else None

    def made() -> compile_evidence.Evidence:
        report = _assembled(ptx, generation, ptxas)
        if report.cubin is None or not decoded:
            return report
        return report._replace(listing=sass.sass_listing(report.cubin))

    # What ptxas and nvdisasm say of it, kept by what decides it (`compile_evidence`): read where a run made
    # it before, every check below reading it afresh.
    kept = compile_evidence.evidence(
        compile_evidence.key(ptx, _arch(generation), relocatable=False, ptxas=ptxas,
                             disassembler=disassembler, flags=flags), made)
    entry = compile_records.PTX_ENTRY.search(ptx)
    if kept.cubin is None:
        return Assembly(None, kept.refusal)
    if entry is None:
        return Assembly(None, "its PTX defines no kernel entry")
    read = ptxas_read(kept)
    binary = assembled.binary_of(entry.group(1), kept.cubin, decoded=decoded, spilled=read.spilled,
                                 listing=kept.listing)
    # One verdict: ptxas's own report of the entry's registers where it states one, its spills and losses.
    return Assembly(dataclasses.replace(
        binary, registers=binary.registers if read.registers is None else read.registers, notes=read.notes),
        None)


def runs(found: list[dict]) -> list[dict]:
    """Each record of `found` and each other build's run of its case beside it (`record['builds']`,
    `_compiled_here`), each a run alone (none of its own beside it): every program a GPU of the generation
    runs, as its build assembles it, which the gate's checks hold."""
    return [{**each, "builds": {}} for record in found
            for each in (record, *record.get("builds", {}).values())]


def of_launch(kernel: str, launch: str) -> bool:
    """Whether a compiled kernel is `launch`'s: the launch's own name, or a copy its lowering suffixed
    (`launch__<key>`)."""
    return kernel == launch or kernel.startswith(f"{launch}__")


def uncompiled(found: list[dict], launches) -> dict[str, list[str]]:
    """Each run of `found`'s records (`runs`: every build's) that compiled no kernel of a launch of
    `launches` (`of_launch`), by its name, with those launches: a call that fell to another program on one
    build alone is that build's run's."""
    missing = {}
    for run in runs(found):
        kernels = [kernel["kernel"] for kernel in run.get("kernels", ())]
        missing[run["name"]] = [launch for launch in launches
                                if not any(of_launch(kernel, launch) for kernel in kernels)]
    return {name: absent for name, absent in missing.items() if absent}


def spills(found: list[dict]) -> dict[str, set[str]]:
    """Each run of `found`'s records (`runs`: every build's) that spills, by its name, with the kernels that
    spill there: a check of spills reads every build's, a spill one build's alone among them."""
    every = {run["name"]: {kernel["kernel"] for kernel in run.get("kernels", ()) if kernel.get("spilled")}
             for run in runs(found)}
    return {name: kernels for name, kernels in every.items() if kernels}


def spill_roles(found: list[dict]) -> dict[str, tuple[str, ...] | None]:
    """A repeated kernel's roles joined across all entries and builds, as certification joins them."""
    return dict(refusals._joined((kernel["kernel"], kernel["spilled_in"])
                               for run in runs(found) for kernel in run.get("kernels", ())
                               if kernel.get("spilled")))


def failing_runs(record: dict) -> list[dict]:
    """Each run of `record`'s case (its own and each build's, `runs`) the gate's checks fail
    (`mosaic_failures`): a cell a family declines is declined by every one, none of a build's GPUs running a
    program the gate failed."""
    return [run for run in runs([record]) if _run_failures(run)]


def mosaic_failures(found: list[dict], *, traced_models: bool = False) -> list[str]:
    """Compile errors, spills, missing or excessive shared/TMEM allocations, a launch its lowering did not
    certify (`report.certified`), and a producer its schedule lowers to other registers than its model
    states (`setmaxnreg.dec` against `RegisterModel.producer`: a launch's plan and its emission one fact).
    Whether a launch's registers hold is its certification's alone: the gate judges no register model. A
    kernel's planned shared bytes are its case's model's, or with `traced_models`, where its case states
    none, its launch's as it traced (a case settled as a call takes its tile, `KernelOp.lowering` at None).
    Each run of a case is held to them (`runs`): its own, and each build's whose derivations selected another
    program (row 10766)."""
    return [failure for run in runs(found) for failure in _run_failures(run, traced_models=traced_models)]


def _run_failures(record: dict, *, traced_models: bool = False) -> list[str]:
    """Judge each entry once, against the case and every calling launch."""
    failed = failures([record]) + _unjudged(record)
    name = record["name"]
    check = not refused(record)
    if check:
        failed.extend(f"{name}: a launch not certified, {why}" for why in record.get("uncertified", ()))
        if not record.get("kernels"):
            failed.append(f"{name}: no Mosaic GPU kernel compiled")
    for raw in record.get("kernels", ()):
        kernel = _report(raw)
        where = f"{name} {kernel.kernel}"
        if "unassembled" in raw:
            failed.append(f"{where}: {record.get('build')}'s ptxas does not compile it: {raw['unassembled']}")
        if check and (why := kernel.failure(record["limit"], record["tmem_limit"])) is not None:
            failed.append(f"{where}: {why}")
        if not kernel.planned:
            continue
        case = record.get("models", {}).get(kernel.kernel)
        plans = record.get("stated_models", {}).get(kernel.traced) or [None]
        for stated in plans:
            model = stated or case
            if model is not None and model["producer"]:
                # Its producer's move one way or the other (`handoffs.Schedule.run`: raised past the entry
                # share where its warps hold more), or none where its roles move none.
                moving = model.get("moves", True)
                if (moving and model["producer"] not in (kernel.moved or ())) or (
                        not moving and kernel.moved):
                    failed.append(f"{where}: producer moves to none of {kernel.moved}, expected "
                                  f"{model['producer'] if moving else None}")
        if check:
            for model in ([case] if case is not None else plans if traced_models else []):
                shared = None if model is None else model["shared"]
                if traced_models and shared is None:
                    failed.append(f"{where} states no traced model's shared bytes")
                elif shared not in (None, kernel.shared):
                    failed.append(f"{where}: its planner sized {shared} bytes of shared memory, "
                                  f"the kernel asks for {kernel.shared}")
    return failed


def _unjudged(run: dict) -> list[str]:
    """Each kernel `run`'s build judged none of: no PTX of its module dumped here (`_Rebuilt.unjudged`), or
    PTX that build's ptxas rejects (`_Rebuilt.rejected`, its report's tail): its run's verdicts, and so its
    selection, not its build's (`_run_failures`, `_route_failures` alike)."""
    return [*(f"{run['name']}: {kernel} not judged under {run.get('build')}, no PTX of its module dumped"
              for kernel in run.get("unjudged", ())),
            *(f"{run['name']} {kernel}: {run.get('build')}'s ptxas rejects its certification's PTX: {text}"
              for kernel, text in run.get("rejected", {}).items())]




def _report(kernel: dict) -> Report:
    stated = {field.name: kernel[field.name] for field in dataclasses.fields(Report)
              if field.name in kernel}
    return Report(**{**stated, "unread": tuple(kernel["unread"])})


TPU_TOPOLOGIES = {name: target.compile_topology for name, target in TARGETS.items()
                  if target.compile_topology is not None}
"""The compile-only topology of each TPU generation the gate compiles for (`GpuTarget.compile_topology`):
libtpu describes a host's chips, of which a case takes one device."""


@functools.cache
def _tpu_device(generation: str) -> Mesh:
    """A one-device mesh of a compile-only TPU of `generation`."""
    from dew.nn.kernels.generation import compile_only_tpus

    return Mesh(np.array(compile_only_tpus(TPU_TOPOLOGIES[generation])[:1]), ("data",))


def lower_tpu_case(fn, args, generation: str):
    """Trace and lower `fn` over `args` for a compile-only TPU of `generation`, under its abstract mesh and
    assumed generation so a kernel's `get_tpu_info` and target facts read that TPU."""
    with _on_tpu(generation):
        return trace_tpu_case(fn, args, generation).lower()


def trace_tpu_case(fn, args, generation: str) -> jax.stages.Traced:
    """`fn` traced over `args` as `lower_tpu_case` lowers it: its program's kernels as a compile-only TPU of
    `generation` takes them."""
    replicated = NamedSharding(_tpu_device(generation), PartitionSpec())
    placed = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=replicated)
                          if isinstance(leaf, jax.ShapeDtypeStruct) else leaf, args)
    with _on_tpu(generation):
        return jax.jit(fn).trace(*placed)


@contextlib.contextmanager
def _on_tpu(generation: str):
    """A compile-only TPU of `generation` assumed, its one-device mesh the abstract mesh."""
    with assumed(generation), jax.sharding.use_abstract_mesh(_tpu_device(generation).abstract_mesh):
        yield


def compile_tpu_kernels(cases, generation: str) -> list[dict]:
    """Each case compiled by libtpu for a compile-only TPU of `generation`, traced under its abstract mesh
    so a kernel's `get_tpu_info` reads that TPU: its name and generation, or the error, Mosaic's refusal
    of a kernel past its stated VMEM limit included."""
    found: list[dict] = []
    for case in cases:
        record: dict = {"name": case.name, "generation": generation}
        found.append(record)
        fn, args = case.call()
        try:
            lower_tpu_case(fn, args, generation).compile()
        except Exception as error:  # A case that does not lower or compile is its own failure.
            # Mosaic TPU's refusal leads with its reason and ends with diagnostics: both ends kept.
            text = str(error)
            text = text if len(text) <= 1600 else f"{text[:800]} ... {text[-800:]}"
            record["error"] = f"{type(error).__name__}: {text}"
    return found


def paired_projection(launch, x, gate, up, sizes=None):
    """The same paired SwiGLU in a trained layer, a certification probe and a concurrent compile."""
    from dew.nn.kernels.templates.gemm.hooks import Hooks

    if sizes is None:
        sizes = jnp.full((gate.shape[0],), x.shape[0] // gate.shape[0], jnp.int32)
    return launch(x, gate, sizes, paired=up, out_dtype="bfloat16", trans_rhs=False,
                  hooks=Hooks(epilogue=lambda g, u: jax.nn.silu(g) * u), interpret=False)


def paired_inputs(mesh, rows: int, depth: int, width: int, groups: int):
    """A tile's tokens and both expert banks on one compiler device."""
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16,
                               sharding=NamedSharding(mesh, PartitionSpec()))
    weights = shaped((groups, depth, width))
    return shaped((rows, depth)), weights, weights


class Uncounted(grouped_matmul.MosaicGmm):
    """The grouped forward with a register model that counts nothing until a compile has refused `misses` of
    its configs, so its derivation takes a tile its registers do not hold: a launch whose model misses. Its
    first tiles are a paired product's widest, 256 columns, two accumulators each a thread's 128 registers
    or more, which spill in every compile whatever its walk's addresses take (the paired 128 x 128 tile this
    launch took first spilled 16 bytes in the process's own compile only while its walk held a stage's
    addresses in registers, and none since the walk forms them where it uses them: `rings.opaque`); past
    them (`refusals.refused_launches`, the relowering's proposals included), any tile, its registers counted
    as the launch's own model counts them, so the tile it steps to holds them (a derivation pricing the
    uncounted tiles alone took a 128 x 128 tile of four stages there, which spilled too)."""

    misses = 1
    """The refusals its model misses until."""

    def _registers(self, ba, config, *, merging, target):
        if len(refusals.refused_launches()) < self.misses:
            return 0
        return super()._registers(ba, config, merging=merging, target=target)

    def candidate(self, ba, config, target):
        return super().candidate(ba, config, target) and (
            config.block_n == 256 or len(refusals.refused_launches()) >= self.misses)
