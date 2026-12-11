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
import base64
import contextlib
import copy
import dataclasses
import functools
import hashlib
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
import jax.experimental.topologies as topologies
import jax.numpy as jnp
import numpy as np
from jax.experimental.mosaic.gpu import core as mgpu_core
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from sharded import collective_axes

from dew import _cache
from dew._builds import generation_builds
from dew._devices import cuda_builds, nvidia_gpus
from dew.nn.kernels import grouped_matmul, tuning
from dew.nn.kernels.generation import assumed, compile_only_gpus, gpu_target
from dew.nn.kernels.lowered import kernel_calls, triton_kernels, unsynced_commits
from dew.nn.kernels.targets import TARGETS, capability
from dew.nn.kernels.templates import assembled, compiling, report, resources, sass

MOSAIC_REFUSED = re.compile(r"smem_bytes=(\d+) > max_smem_bytes=\d+")
"""Mosaic GPU's refusal, as it lowers, of a kernel whose shared memory a block of the GPU does not hold."""

SHARED = re.compile(r"smem_scratch_bytes=(\d+)")
TENSOR_MEMORY = re.compile(r"tmem_scratch_cols=(\d+), tmem_collective_scratch_cols=(\d+)")
"""A Mosaic GPU kernel's resource estimate as Pallas prints it while it lowers the kernel (its `Resources`,
under MOSAIC_GPU_DUMP_RESOURCES)."""
REGISTERS = re.compile(r"Used (\d+) registers")
SPILLS = re.compile(r"(\d+) bytes spill stores, (\d+) bytes spill loads")
LOSSES = assembled.SERIALIZED | {assembled.IGNORED_RAISE}
"""ptxas's notes of a performance loss the gate fails a kernel for, as assembled.py states them: its
warpgroup MMAs serialized (`assembled.SERIALIZED`, which a run refuses too), or its setmaxnreg ignored, its
roles left at the entry's registers (`assembled.IGNORED_RAISE`, a derived kernel's structure the gate
holds)."""
LOSS = re.compile(r"\((C75\d\d)\) Potential Performance Loss: ")
"""A note of ptxas's of a performance loss, `ptxas_read`."""


@dataclasses.dataclass(frozen=True)
class Assembled:
    """What ptxas reports of a kernel (`ptxas_read`): its registers a thread, its spilled bytes, and the codes
    of each note of a performance loss the gate fails it for (`LOSSES`)."""
    registers: int
    spilled: int
    losses: tuple[str, ...]


def ptxas_read(text: str) -> Assembled:
    """ptxas's report `text` of a kernel read: the most registers and spilled bytes it states, and its
    serialization notes' codes in order."""
    used = [int(count) for count in REGISTERS.findall(text)]
    spilled = [int(stores) + int(loads) for stores, loads in SPILLS.findall(text)]
    return Assembled(max(used, default=0), max(spilled, default=0),
                     tuple(code for code in LOSS.findall(text) if code in LOSSES))


@dataclasses.dataclass(frozen=True)
class Report:
    """One Mosaic GPU kernel's reports: its name, the shared bytes and tensor memory columns it asks for (its
    binary's launch and Mosaic's resource estimate, respectively), its registers a thread and its spilled
    bytes as the GPU compiles its PTX, else its binary's (`inherited`: None until it reads them), what the
    reports left `unread`: a kernel no binary carries, or a field no report states, is no evidence the kernel
    is within its resources; and its `module`, its kernel hash, which two compiles of one module share: Mosaic
    compiles a module once a process, so a later compile of it prints no PTX of its own; the digest its name
    carries, its kernel's identity within the launch that traced it (`report.named`), or None; ptxas's notes
    of a performance loss it fails for (`ptxas_read`, `LOSSES`); and what its machine code breaks of the SASS
    rules (`sass.sass_findings_of`, read where nvdisasm is installed)."""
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
    """The digest of the launch that traced it (`assembled.Binary.launched`), None where no binary carries
    it."""
    binary_registers: int | None = None
    binary_spilled: int | None = None
    binary_losses: tuple[str, ...] = ()
    """The codes of the notes of a performance loss its binary carries (`assembled.Binary.notes`, what the
    plugin's own ptxas noted as it assembled the kernel, `LOSSES`), beside the gate's own read of its PTX's
    (`losses`)."""
    """Its registers a thread and the bytes it spills as its executable's binary carries them
    (`assembled.Binary`): this process's assembly, which `inherited` reads where no PTX of it was dumped."""
    threads: int | None = None
    decreased: int | None = None
    raised: int | None = None
    """Its threads a block, the registers its producer lowers to and its consumers raise to, as its binary
    states them (`assembled.Binary`: its `.nv.info` and its machine code's USETMAXREG), its program's facts
    whatever assembler made it; None where it states none (a launch of no producer, or no disassembler)."""
    cap: int | None = None
    """The registers its launch runs a thread at, as its compile states them (`_compiled_here`'s), None where
    unstated: a Mosaic kernel whose registers are read and whose cap is not fails (`failure`, row 6670); a
    Triton kernel's launch states none."""
    kind: str = "mosaic_gpu"
    """The compiler that produced the binary (`assembled.Binary.kind`: `mosaic_gpu` or `triton`)."""
    planned: bool = True
    """Whether a launch plan states the kernel's resources, which the gate holds its binary to: its register
    cap, its planner's shared bytes and its producer's registers, and the PTX the gate compiles it from (a
    Mosaic GPU kernel's); a Pallas-Triton kernel's compile picks them, its cubin's own its whole evidence,
    read as `reports` makes it (row 9719: each consumer branched on `kind`)."""
    index: str | None = None
    """XLA uniquification suffix (`assembled.Binary.index`) where a second cubin shares `(kernel, launch)`."""
    spilled_in: tuple[str, ...] | None = ()
    """The roles its spill stood in, as its binary states them (`assembled.Binary.spilled_in`): the build's
    whose run judged it (`_Rebuilt`), which a ladder steps its launch down by (`spill_roles`)."""

    @property
    def traced(self) -> str:
        """The kernel's name with its launch's (`assembled.launch_name`), which keys its evidence."""
        return assembled.launch_name(self.kernel, self.launch)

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
        if self.registers is not None and self.cap is None and self.planned:
            # A planned kernel's with no thread count and no raise: its allocation judged against nothing (row
            # 6670).
            return f"its reports state no register cap its launch runs at for its {self.registers} registers"
        if self.registers is not None and self.cap is not None and self.registers > self.cap:
            return f"{self.registers} registers a thread, above its launch's {self.cap}"
        if (self.shared is not None and self.tmem is not None and self.shared <= shared_limit
                and self.tmem <= tmem_limit and self.spilled == 0):
            return None
        return (f"{self.shared} shared bytes (limit {shared_limit}), {self.tmem} tensor memory columns "
                f"(limit {tmem_limit}), {self.spilled} bytes spilled")


def reports(estimates: dict[str, str], binaries: list[assembled.Binary],
            modules: dict[str, str] | None = None) -> list[Report]:
    """Each kernel's `Report` of its total shared memory from its binary (`binaries`, `assembled.binaries`)
    and tensor memory from its resource estimate (`estimates`, Pallas's printed `Resources`, its module's,
    `_estimates`), paired by the kernel's name and launch (`assembled.launch_name`), with its module
    (`modules`, its kernel hash): its registers and spills are its PTX's as the GPU compiles it
    (`inherited`), or, for a Pallas-Triton template binary (`Binary.kind == "triton"`), its cubin's own
    shared memory, registers and stack frame (row 7263: Triton prints no Mosaic resource estimate or PTX;
    TMEM is 0 only where its decoded SASS proves `uses_tmem is False`). An estimate past the shared memory
    its binary's launch asks for, or none where it asks for some, is another kernel's, and raises, as two
    binaries of one launch do."""
    mosaic_found: dict[str, assembled.Binary] = {}
    triton_found: dict[str, assembled.Binary] = {}
    for binary in binaries:
        if binary.kind == "triton":
            key = assembled.launch_name(binary.kernel, binary.launch, binary.index)
            if triton_found.setdefault(key, binary) != binary:
                raise ValueError(f"two binaries of {key}")
        else:
            key = assembled.launch_name(binary.kernel, binary.launch)
            if mosaic_found.setdefault(key, binary) != binary:
                raise ValueError(f"two binaries of {key}")
    found_reports = []
    for name in sorted(set(estimates) | set(mosaic_found)):
        text, binary = estimates.get(name, ""), mosaic_found.get(name)
        shared, tmem = SHARED.search(text), TENSOR_MEMORY.search(text)
        if shared and binary is not None and binary.shared is not None and not (
                int(shared.group(1)) <= binary.shared
                and (int(shared.group(1)) > 0 or binary.shared == 0)):
            raise ValueError(f"{name}'s estimate of {shared.group(1)} shared bytes pairs with a binary "
                             f"whose launch asks for {binary.shared}: the estimate is another kernel's")
        # A kernel no binary carries is no compiled kernel, whatever its PTX's compile says.
        unread = tuple(field for field, read in (
            ("shared bytes", shared is not None and binary is not None and binary.shared is not None),
            ("tensor memory columns", tmem), ("binary", binary),
            ("machine code", binary is None or binary.sass is not None)) if not read)
        kernel, launch, _ = assembled.kernel_of(name)
        found_reports.append(Report(
            kernel, binary.shared if binary is not None else None,
            sum(map(int, tmem.groups())) if tmem else None,
            None, None, unread, (modules or {}).get(name), launch,
            sass=tuple(binary.sass or ()) if binary is not None else (),
            launched=binary.launched if binary is not None else None,
            binary_registers=binary.registers if binary is not None else None,
            binary_spilled=binary.spills if binary is not None else None,
            binary_losses=(tuple(note.code for note in binary.notes if note.code in LOSSES)
                           if binary is not None else ()),
            threads=binary.threads if binary is not None else None,
            decreased=binary.decreased if binary is not None else None,
            raised=binary.raised if binary is not None else None,
            kind="mosaic_gpu", spilled_in=binary.spilled_in if binary is not None else ())),
    for name in sorted(triton_found):
        binary = triton_found[name]
        tmem_known = binary.uses_tmem is False
        unread = tuple(field for field, read in (
            ("shared bytes", binary.shared is not None),
            ("tensor memory columns", tmem_known),
            ("machine code", binary.sass is not None)) if not read)
        found_reports.append(Report(
            binary.kernel, binary.shared, 0 if tmem_known else None,
            binary.registers, binary.spills, unread, None, binary.launch,
            sass=tuple(binary.sass or ()), launched=binary.launched,
            binary_registers=binary.registers, binary_spilled=binary.spills,
            threads=binary.threads, decreased=binary.decreased, raised=binary.raised,
            kind="triton", planned=False, index=binary.index))
    return found_reports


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
def staged_copy(shape: tuple[int, ...], dtype):
    """A Mosaic GPU kernel copying its operand through shared memory by TMA: the least Mosaic kernel a test
    compiles for a generation."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    def body(source, out, staged, barrier):
        plgpu.copy_gmem_to_smem(source, staged, barrier.at[0])
        plgpu.barrier_wait(barrier.at[0])
        plgpu.copy_smem_to_gmem(staged, out)
        plgpu.wait_smem_to_gmem(0)

    return plgpu.kernel(body, out_type=jax.ShapeDtypeStruct(shape, dtype), num_threads=1, thread_name="wg",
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
    # cache keys both), where an abstract mesh alone left certification a mesh of its own and the program
    # lowered every kernel again (a GEMM gate node's lowerings 33 missed and 1 hit, now 20 and 14; 118.9 s
    # to 111.0 s). Many devices' certification lowers on a mesh of its own whatever the program's.
    # The mesh's first compile-only device the default one: Pallas's Triton lowering reads a GPU its JAX build
    # names no version of (an RTX PRO 6000 Blackwell's, at 0.12.2.post17) from the default device
    # (`gpu_info.get_gpu_info`), which is otherwise this host's CPU.
    placing = jax.set_mesh(mesh) if mesh.size == 1 else jax.sharding.use_abstract_mesh(mesh.abstract_mesh)
    with (assumed(generation), placing, jax.default_device(mesh.devices.flat[0]),
          mgpu_core.artificial_shared_memory_limit(gpu_target(generation).shared_limit)):
        yield


def refused(record: dict) -> bool:
    """Whether a compiled record failed as a program: its error, or shared bytes past its block's limit
    (a Triton kernel's, or XLA's refusal of a block, which a Mosaic GPU program states only then)."""
    return "error" in record or ("shared" in record and record["shared"] > record["limit"])


def failures(found: list[dict]) -> list[str]:
    """Each compiled record's failure, if any: its error, or its shared bytes past its block's limit."""
    return [f"{record['name']}: {record['error']}" if "error" in record else
            f"{record['name']}: {record['shared']} shared bytes, limit {record['limit']}"
            for record in found if refused(record)]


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
        record: dict = {"name": case.name, "generation": generation,
                        "limit": gpu_target(generation).shared_limit}
        found.append(record)
        compiled = _compiled(case, generation, record)
        if compiled is None:
            continue
        launched, calls = compiled
        record.update(triton_evidence(calls, launched),
                      launches=Counter(UNIQUIFIED.sub("", name) for name, _ in launched))
    return found


def triton_evidence(calls: dict[str, int], launched: list[tuple[str, int]]) -> dict:
    """What a program's executable says of its Triton kernels (`launched`, `assembled.launched_kernels`: each
    custom kernel it launches by name, with the shared bytes its launch asks), its calls by name with the
    call sites of each (`calls`, the lowering reader's `triton_kernels`, which owns the inventory): the
    largest shared bytes a call launches with, or why it says nothing. Each Triton call launches a kernel of
    its own, named as the call is, XLA numbering a name's later calls (recurrence_cumulated__1); a call with
    no such launch, or a program that calls no Triton kernel, is no evidence its kernel compiled within its
    block (row 1381). The executable's, not XLA's dumped thunk sequence, which a GPU host's run omitted
    (IG-FINAL3: every Triton decode compile cell)."""
    launches: dict[str, list[int]] = {}
    for name, shared in launched:
        launches.setdefault(UNIQUIFIED.sub("", name), []).append(shared)
    if not calls:
        return {"error": "XLA's program calls no Triton kernel"}
    unlaunched = sorted(name for name, count in calls.items() if len(launches.get(name, ())) < count)
    if unlaunched:
        return {"error": f"no launch of its own states the shared bytes of {', '.join(unlaunched)}"}
    return {"shared": max(size for name in calls for size in launches[name])}


def _uncertified_since(uncertified: dict) -> list[str]:
    """Each launch the lowering could not certify since `uncertified` was read (`report.uncertified`)."""
    return [f"{type(key[0]).__name__ if not isinstance(key[0], str) else key[0]} at {key[1]}: {why}"
            for key, why in report.uncertified().items() if key not in uncertified]


def _certified_since(count: int) -> list[dict]:
    """Each launch certification compiled since the first `count` (`report.certifications`): its op and
    config and each kernel's registers, spilled bytes and verdict (`Binary.refused`), what a cell a family
    declines proves the decline by, read where a process of its own compiled it (`compiled_apart`)."""
    return _certifications_read(report.certifications()[count:])


def _certifications_read(certifications) -> list[dict]:
    """Each of `certifications` (`report.Certification`) as a record keeps it: `_certified_since`'s."""
    return [{"op": found.op, "config": repr(found.config),
             "kernels": {name: [binary.registers, binary.spills, binary.refused]
                         for name, (_, binary) in found.kernels.items()}}
            for found in certifications]


def _compiled(case, generation: str, record: dict, directory: str | None = None, *,
              earlier: Mapping[str, dict] | None = None, judge: report.Judge | None = None,
              decoded: bool = True) -> tuple[list[tuple[str, int]], dict[str, int]] | None:
    """`case` lowered as on the CUDA `generation` (`lowered_for`) and compiled by XLA for a compile-only
    device of it: the custom kernels its executable launches (`assembled.launched_kernels`) and the lowered
    program's Triton calls by name (`triton_kernels`), or None, `record` holding why: the error, or the shared
    bytes of a block XLA refused. Given a `directory` it returns None whether or not it compiled: its evidence
    is `record['binaries']`, its failure `record`'s error or shared bytes. `record['modules']` holds each
    Mosaic GPU kernel's module (its kernel hash) by its name and launch, and `record['certified']` each one
    certification compiled alone in the process (`report.certifications`). Given a `directory`, its Mosaic GPU
    kernels' evidence too (`_dumped`): `record['estimates']` each one's resource estimate Pallas prints as it
    lowers, `record['binaries']` each one's binary (`_executable_binaries`: decoded, or supplied directly by a
    `_Rebuilt` `judge` when it rebuilds every kernel in the executable so discarded host disassembly is
    skipped; without `decoded`, as its ELF states it, for a check that reads none of its machine code), and
    in `directory` the PTX Mosaic dumps as it compiles (`_dumped`), a `<kernel>.ptx` each.
    `record['lowered']` is its lowering's digest; where an `earlier` run lowered the same program (by that
    digest), nothing is compiled: that run's compile is this one's (`record['same']`, its name)."""
    fn, args = case.call()
    expected = getattr(case, "expected", None)
    # Each launch's derived config is certified as it traces, as a start on the GPU certifies it
    # (`report.certified`), on a compile-only device of the generation: its kernels compiled then, each
    # module once a process, so their PTX prints as the program lowers, not as it compiles. Here, in the
    # process of the generation's capability (`compile_mosaic_kernels`), never in a bare lowering.
    lowering, compiling = ((Path(directory, "lowering"), Path(directory, "compiling")) if directory
                           else (None, None))
    for dumped in (lowering, compiling):
        if dumped is not None:
            dumped.mkdir()
    estimating = _dumped(str(lowering)) if lowering is not None else contextlib.nullcontext()
    uncertified = report.uncertified()
    certifying = len(report.certifications())
    try:
        with estimating, report.certifying(compile_only_gpus(generation)[0]):
            evidence = getattr(case, "trace_evidence", None)
            kept = [] if evidence is not None else None
            lowered = lowered_for(fn, args, generation, expected, kept=kept)
    except Exception as error:  # A case that does not lower is its own failure.
        # One a block's shared memory does not hold asks its bytes, as XLA's refusal of a Triton kernel does.
        refused = MOSAIC_REFUSED.search(str(error))
        if refused is None:
            record["error"] = f"it does not lower: {str(error)[-800:]}"
        else:
            record["shared"] = int(refused.group(1))
        # A derivation the assembler exhausted refuses at trace: preserve typed exhaustion, uncertified
        # failures and certifications so unrelated lowering failures cannot masquerade as exhaustion (6730).
        record["exhausted"] = isinstance(error, report.Exhausted)
        record["uncertified"] = _uncertified_since(uncertified)
        record["certifications"] = _certified_since(certifying)
        return None
    if evidence is not None and kept is not None:
        record["trace_evidence"] = evidence(kept[0])
    record["lowered"] = hashlib.sha256(lowered.as_text().encode()).hexdigest()
    # A launch the lowering could not certify (`report.certified`) is a failure of its own: its run would
    # find its spills only as its whole program compiles.
    record["uncertified"] = _uncertified_since(uncertified)
    calls = [call for call in kernel_calls(lowered, unrun=True) if call.kind == "mosaic_gpu"]
    # A tensor-core commit past another warp's wait wedges the launch where it runs: the case fails as one
    # that does not compile, in every gate reading its records (`failures`, row 12144).
    if unsynced := [found for call in calls for found in unsynced_commits(call.ir)]:
        record["error"] = "its tensor-core commits pass another warp's wait: " + "; ".join(unsynced)
        return None
    modules = report.kernel_modules(calls)
    record["modules"] = modules
    # Each kernel certification compiled alone in this process, by name and launch: its module.
    record["certified"] = _certified_modules()
    # Each launch certification compiled for this case, its op and config and each kernel's registers, spilled
    # bytes and verdict (`Binary.refused`): what a cell a family declines proves the decline by, read where
    # a process of its own compiled it (`compiled_apart`) as here.
    record["certifications"] = _certified_since(certifying)
    if directory is not None:
        record["estimates"] = _estimates(calls, dumps(str(lowering), ".resources.txt"))
    if (same := (earlier or {}).get(record["lowered"])) is not None:
        # Another build's run selected this program: its compile's evidence is this run's, judged as this
        # run's build assembles it (`_run`).
        record.update({field: same[field] for field in ("binaries", "route", "thunks") if field in same},
                      same=same["name"])
        return None
    # A process whose persistent compilation cache is on keeps it on here (JAX settles that once a
    # process): a compile-only device's entry reads back as unloadable, with a warning, and compiles. Its
    # record kept by what decides it (`compile_records`), so an unchanged program compiles once a toolchain.
    printing = _dumped(str(compiling)) if compiling is not None else contextlib.nullcontext()
    mesh = _device(generation, expected.axes) if expected is not None else None

    def compiled() -> dict:
        executable = lowered.compile()
        if compiling is not None:
            _held_printed(compiling, modules)
        # Its compiled module, the facts its route is read from by each run's readers (`_route`).
        (module,) = executable.runtime_executable().hlo_modules()
        serialized = None if mesh is None else module.as_serialized_hlo_module_proto()
        return {"thunks": [[name, base64.b64encode(proto).decode()]
                           for name, proto in assembled.executable_thunks(executable)],
                "module": None if serialized is None else base64.b64encode(serialized).decode(),
                "program": True}

    try:
        with printing:
            made = compile_records.kept(_record_key(lowered, generation, mesh), compiled, printing=True)
    except jax.errors.JaxRuntimeError as error:
        asked = report.shared_asked(error)
        if asked is None:
            record["error"] = f"XLA does not compile it: {str(error)[-800:]}"
        else:
            record["shared"] = asked
        return None
    finally:
        if compiling is not None:
            _read_printed(compiling.glob("*.ptx"), modules)
    thunks = [(name, base64.b64decode(proto)) for name, proto in made["thunks"]]
    if directory is not None:
        record["binaries"] = _executable_binaries(thunks, modules, judge, decoded=decoded)
    if expected is not None and mesh is not None:
        record["route"] = _route(lowered, base64.b64decode(made["module"]), mesh)
    record["thunks"] = [name for name, _ in thunks]
    if directory is not None:
        return None
    launched = [(name, kernel[1]) for name, proto in thunks
                if (kernel := assembled.custom_kernel(proto)) is not None]
    return launched, triton_kernels(lowered)


def _native_ptxas(generation: str) -> Path | None:
    """The ptxas this process's Mosaic GPU assembles `generation`'s kernels with: its own CUDA build's
    (`_ordered_builds`' first, `dew._devices.cuda_builds`), None where the generation runs none of them."""
    native = [build for build in _ordered_builds(generation) if build in cuda_builds()]
    return ptxas_of(native[0]) if native else None


def _record_key(lowered, generation: str, mesh: Mesh | None, options: object = None) -> str:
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
        def made() -> dict:
            return {"thunks": [[name, base64.b64encode(proto).decode()] for name, proto in compiled(lowered)]}

        stated = _record_key(lowered, generation, None, compiling.targeted(lowered, None))
        kept = compile_records.kept(stated, made, printing=True)
        return [(name, base64.b64decode(proto)) for name, proto in kept["thunks"]]

    with report.compiling_alone(compiled_alone):
        yield


def _executable_binaries(thunks: list[tuple[str, bytes]], modules: Mapping[str, str],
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
    entries = assembled.carried_entries(thunks)
    if isinstance(judge, _Rebuilt):
        mapped = [modules.get(assembled.launch_name(item.kernel, item.launch)) for item, _ in entries
                  if item.kind == "mosaic_gpu"]
        if len(mapped) == len(entries) and all(module in PTX for module in mapped):
            binaries = _assemblies(mapped, judge.generation, judge.build)
            supplied = [_rebuilt(item, binary)
                        for (item, _), module in zip(entries, mapped, strict=True)
                        if module is not None and (binary := binaries[module].binary) is not None]
            if len(supplied) == len(entries):
                return [dataclasses.asdict(item) for item in supplied]
    if not decoded:
        return [dataclasses.asdict(item) for item, _ in entries]
    return [dataclasses.asdict(assembled.decoded_entry(item, elf)) for item, elf in entries]

def _estimates(calls: list, printed: str) -> dict[str, str]:
    """Each Mosaic GPU call's resource estimate by its kernel's name and launch (`assembled.launch_name`),
    from what its lowering printed: Mosaic prints one each time it builds a kernel's module, beside the hash
    that names its kernel (`<name> <hash> Resources(...)`), which a call's `config` holds (its first 16 hex
    digits). A module built once and reused (a lowering JAX cached, a launch certified as it traced,
    `report.certified`) prints one, its estimate kept by its module (`ESTIMATES`)."""
    for name, hashed, estimate in PRINTED_ESTIMATE.findall(printed):
        del name
        ESTIMATES[hashed[:16]] = estimate
    return {assembled.launch_name(call.name, call.launch): ESTIMATES[call.config] for call in calls
            if call.config in ESTIMATES}


PRINTED_ESTIMATE = re.compile(r"^(\S+) ([0-9a-f]{64}) (Resources\(.*\))$", re.M)
"""A Mosaic GPU kernel's resource estimate as it prints it (`core.py`'s dump: its module's name, its kernel's
hash and the estimate)."""


ESTIMATES: dict[str, str] = {}
"""Each Mosaic GPU kernel's resource estimate this process read, by its module (its kernel hash)."""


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
        # By its kernel's name less its launch's digest (`report.named`), as a route states it.
        kernel = assembled.kernel_of(call.name)[0]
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


def mosaic_kernels(record: dict, judge: report.Judge | None = None) -> list[dict]:
    """Each Mosaic GPU kernel's report from `record`'s evidence (`reports`, `_compiled`), as a record a test's
    process of its own writes back as JSON (`compile_mosaic_kernels`): its binary as compiled, or as `judge`
    remakes it by its module (`_Rebuilt`: another build's)."""
    # A binary's notes come back from its record as their fields (`dataclasses.asdict`).
    binaries = [assembled.Binary(**{**found, "notes": tuple(assembled.AssemblerNote(**note)
                                                          for note in found.get("notes", ()))})
                for found in record.get("binaries", ())]
    if judge is not None:
        modules = record.get("modules") or {}
        judged = judge({str(at): (modules.get(assembled.launch_name(binary.kernel, binary.launch)), binary)
                        for at, binary in enumerate(binaries)})
        binaries = [binary for _, binary in judged.values()]
    return [dataclasses.asdict(found) for found in
            reports(record.get("estimates", {}), binaries, record.get("modules"))]


_DUMPING = threading.Lock()
"""Held while Mosaic's dumps are on (`_dumped`)."""


@contextlib.contextmanager
def _dumped(directory: str):
    """Mosaic GPU's PTX and resource estimates of each module the block builds or compiles written into
    `directory`, each module's own files (`<basename>.ptx`, `<basename>.resources.txt`): the dumps a module's
    options take (`get_or_set_dump_options`, MOSAIC_GPU_DUMP_TO with only these kinds named), read back by
    `dumps`, never a print. MOSAIC_GPU_DUMP_TO with no kind named turns every dump on, its layout inference's
    constraint system among them, each variable printing its operation: 47.6 of a Kimi Linear A100 forward
    cell's 138 seconds (cProfile, armada, 9e65ee222). The gate compiles one case at a time in its process,
    which sets nothing else, as Mosaic reads these settings in every compile."""
    switches = {"MOSAIC_GPU_DUMP_TO": directory, "MOSAIC_GPU_DUMP_PTX": "1", "MOSAIC_GPU_DUMP_RESOURCES": "1"}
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


def dumps(directory: str, suffix: str) -> str:
    """The text of every dump of `suffix` in `directory` (`_dumped`), in its files' order."""
    return "".join(path.read_text() for path in sorted(Path(directory).glob(f"*{suffix}")))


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

    return [call for call, _ in reading._read_calls(lowered, read, unrun=True)]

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
    for name in sorted((name for name in targets.TARGETS if capability(name) is not None), key=capability):
        architecture = targets.architecture(name)
        family = bundles.of(name, dtype, stated=stated, scoped=scoped, tpu=tpu)
        facts = (type(family), family.name, TARGETS[name].shared_limit) if family is not None else None
        key = facts if by_facts else architecture
        if family is None or any(key == seen for seen, _ in found):
            continue
        if needs is None or needs(family, architecture):
            found.append((key, name))
    return tuple(name for _, name in found)


def compile_mosaic_kernels(cases, generation: str, builds: tuple[str, ...] | None = None) -> list[dict]:
    """Each Mosaic GPU case (`name`, `call()` giving the kernel and abstract operands) compiled as
    `compile_kernels` compiles Triton's, for a compile-only device of the CUDA `generation`, with Mosaic's
    own reports dumped (`_dumped`): its name, the generation's shared-memory and tensor-memory limits
    (`GpuTarget.tmem_columns`, 0 where it has none), and each of its kernels' report (`mosaic_kernels`),
    or the error. A process compiles for every capability, each module's PTX assembled for the target its
    module names (jaxlib's binary pass, `ObjectCapability`), so a gate's cells of several GPUs share one
    process. Where a module of its kernels was compiled in this process before the gate's, outside it, so
    that no PTX of it was dumped (`_undumped`: an earlier test certified the same launch; Mosaic compiles a
    module once a process), they are the records the test's own process gives, which compiles it first
    (`compiled_apart`; train 957's red, the B200 gathered cells' producer read as None)."""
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
    """`kernel`'s record (`mosaic_kernels`) with its registers and spills, their only source: as the GPU
    compiles its PTX (`compiled`, by its name and launch, `assembled.launch_name`: its module's, printed
    once a process, `_compiled_reports`). A kernel it does not cover (its module compiled before the gate's)
    takes its executable's binary's where this process's builds are every build `generation`'s GPUs run
    (`_assembles_for`), its verdict then theirs; elsewhere it keeps them unread, another compiler's verdict
    no evidence of the GPU's."""
    if not kernel["planned"] and kernel["registers"] is not None and kernel["spilled"] is not None:
        return {**kernel, "ptxas": "its executable's binary"}
    name = assembled.launch_name(kernel["kernel"], kernel["launch"])
    if name in compiled:
        return {**kernel, **compiled[name]}
    if kernel["binary_registers"] is not None and _assembles_for(generation):
        # No PTX of it in this process (its module compiled before the gate's): its executable's binary
        # (`assembled.binaries`), as certification reads it, where this process's builds are every build the
        # generation's GPUs run (`_assembles_for`; train 956 F1, train 960 F1).
        return {**kernel, "registers": kernel["binary_registers"], "spilled": kernel["binary_spilled"],
                "ptxas": "its executable's binary"}
    unread = [*kernel["unread"], *(field for field in ("registers", "spills")
                                   if field not in kernel["unread"])]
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


RELOCATABLE = not resources.RAISES_HONORED
"""Whether the GPU compiles a Mosaic GPU kernel's PTX relocatably, as jaxlib's Mosaic GPU does through
nvJitLink, where ptxas ignores a warpgroup's register raise (`resources.RAISES_HONORED`). The gate compiles
the PTX as the GPU does: a container without nvJitLink compiles Mosaic's whole-program, honoring raises the
GPU ignores."""


def _arch(generation: str) -> str:
    """ptxas's target for the CUDA `generation`: its capability, architecture-specific from Hopper on."""
    major, minor = capability(generation) or (0, 0)
    return f"sm_{major}{minor}{'a' if major >= 9 else ''}"


def _ptxas_text(ptx: str, generation: str, relocatable: bool, ptxas: Path | None = None, *,
                output: Path | None = None) -> tuple[str, bool]:
    """ptxas's own report (`-v`) on the kernel `ptx` for the CUDA `generation`, compiled relocatably or
    whole-program (`relocatable`, `RELOCATABLE`) by `ptxas` (`assemblers`' first by default) into `output`
    (nowhere by default), and whether it took the kernel."""
    arch = _arch(generation)
    with tempfile.NamedTemporaryFile("w", suffix=".ptx") as source:
        source.write(ptx)
        source.flush()
        relocating = ("--compile-only",) if relocatable else ()
        ran = subprocess.run([str(ptxas or assemblers(generation)[0]), f"-arch={arch}", "-v", *relocating,
                              source.name, "-o", str(output or os.devnull)], capture_output=True, text=True,
                             check=False)
    return ran.stdout + ran.stderr, ran.returncode == 0


def _ptxas_cubin(ptx: str, generation: str, relocatable: bool, ptxas: Path) -> tuple[str, bytes | None]:
    """`_ptxas_text`'s report of the kernel `ptx`, and the cubin ptxas made of it (None where it took
    none)."""
    with tempfile.TemporaryDirectory(prefix="dew-ptxas-") as directory:
        target = Path(directory, "kernel.cubin")
        text, took = _ptxas_text(ptx, generation, relocatable, ptxas, output=target)
        return text, target.read_bytes() if took and target.exists() else None


def _compiled_reports(modules: Mapping[str, str], generation: str, build: str) -> dict[str, dict]:
    """Each kernel of `modules` (its module by its name and launch, `assembled.launch_name`) whose PTX Mosaic
    printed (`PTX`): its registers a thread, spilled bytes and notes of a loss as JAX's CUDA `build`'s ptxas
    compiles it as the GPU does (`_assembly`), or, where ptxas takes none, why (`unassembled`, its report's
    tail: no figures of it); its binary here is this process's compile, which may not be the GPU's. Native
    builds already disassemble their executable cubins in `_executable_binaries`, so their report pass skips
    `nvdisasm` (`decoded=False`); non-native builds reuse `_Rebuilt`'s decoded cache entry."""
    found = {}
    binaries = _assemblies(modules.values(), generation, build, decoded=build not in cuda_builds())
    for name, module in modules.items():
        if (made := binaries.get(module)) is None:
            continue
        found[name] = ({"unassembled": made.text[-400:]} if made.binary is None else
                       {"registers": made.read.registers, "spilled": made.read.spilled,
                        "losses": made.read.losses, "ptxas": f"{build}'s compile of its PTX"})
    return found


def _compiled_here(cases, generation: str, builds: tuple[str, ...] | None = None, *,
                   test: str | None = None) -> list[dict]:
    """`compile_mosaic_kernels`' records, compiled in this process: each case run once a build its
    generation's GPUs run (`judged_builds`; this process's own compiler's first, `_ordered_builds`), or once
    each of `builds` among them (a gate stepping a build's launches down by that build's spills alone), its
    launches certified as that build's assembler certifies them (this process's compiler's own, or that
    build's ptxas's, `_Rebuilt`) and the program its derivations select judged under that build alone, as a
    GPU running it runs it: the first run the record, every other beside it (`record['builds']`, row
    10766), each beside another named by its build. A build whose assembler holds every verdict the first
    run's certifications held selects the first run's program without tracing it again (`_judged_alike`,
    `_selected_alike`: about 40% of a gate's time, each case traced once a build), and so does a `test`'s
    call of another build alone (`each_build`'s) the first build's call of its order made of the same cases
    (`_paired`). Another build's run names what its ptxas rejected (`rejected`) apart from what it could not
    judge for want of PTX (`unjudged`), and the Triton kernels its ptxas never assembled, their figures this
    process's compile's (`unqualified`)."""
    ordered = _ordered_builds(generation)
    if builds is not None and not set(builds) <= set(ordered):
        raise ValueError(f"{generation}'s GPUs run {ordered} under this environment, not {builds}")
    found: list[dict] = []
    judged = ordered if builds is None else tuple(build for build in ordered if build in builds)
    paired, made = _paired(test, generation, judged, [case.name for case in cases]), {}
    keeping = test is not None and len(judged) == 1 and judged[0] in cuda_builds()
    for case in cases:
        runs: dict[str, dict] = {}
        # The first run's certifications, each made under that run's judge alone (`report.certified`'s key
        # holds the judge), so they are every one its trace consulted.
        certified: tuple = ()
        # Each launch lowered and compiled alone once for every build's certification of it, each build's
        # judge remaking that compile's kernels (`report.judged_alike`).
        with report.judged_alike():
            for build in judged:
                run = _header(case, generation)
                if runs:
                    run["name"] = f"{case.name} under {build}"
                # This process's compiler's run binds its certifications' dumps alone (`_Bound`); another
                # build's remakes them as that build assembles them (`_Rebuilt`).
                rebuilt = _Rebuilt(build, generation) if build not in cuda_builds() else None
                first = next(iter(runs.values()), None)
                if first is None and paired is not None:
                    first, certified = paired[case.name]
                if (first is not None and rebuilt is not None
                        and (alike := _judged_alike(first, certified, rebuilt)) is not None):
                    _selected_alike(run, first, alike, generation, build, rebuilt)
                else:
                    if paired is not None:
                        _diverged(test, generation, build)
                    if rebuilt is not None:
                        rebuilt = _Rebuilt(build, generation)
                    certifying = len(report.certifications())
                    _run(case, generation, run, build, judge=rebuilt or _Bound(),
                         earlier={each["lowered"]: each for each in runs.values() if "lowered" in each})
                    if first is None:
                        certified = tuple(report.certifications()[certifying:])
                if rebuilt is not None:
                    run["unjudged"], run["rejected"] = rebuilt.unjudged, rebuilt.rejected
                    run["unqualified"] = sorted({*rebuilt.unqualified, *(
                        assembled.launch_name(kernel["kernel"], kernel["launch"])
                        for kernel in run.get("kernels", ()) if kernel["kind"] != "mosaic_gpu")})
                if paired is not None and _stepped_by(run) != _stepped_by(paired[case.name][0]):
                    # Its gate steps this build by another outcome than its pair's: the next call's
                    # refusals are not its pair's.
                    _diverged(test, generation, build)
                runs[build] = run
        record, *others = runs.values()
        record["builds"] = dict(zip(list(runs)[1:], others, strict=True))
        found.append(record)
        if keeping:
            made[case.name] = (copy.deepcopy(record), certified)
    if keeping:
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
    """The first build's call of `test` (`_FIRST_CALLS`) that a call of another build alone (`judged`) pairs
    with: the one of its order among that build's calls, of the same cases (`names`), while every earlier
    call of that build held its pair's every verdict; None for any other call.

    A gate stepping each build down by that build's spills alone (`each_build`: its refusals in a scope of
    its own) makes its calls of each build in one order: each call's refusals are those the gate made from
    the records of that build's calls before it. Where each of those held every verdict its pair held and
    its gate's every input from its records was its pair's (`_stepped_by`), the gate refused alike, and this
    call derives under the refusals its pair derived under: its every case's program is its pair's where its
    verdicts hold (`_judged_alike`'s audit). One call that does not hold, or whose records a gate reads
    otherwise than its pair's (a kernel spilling under one build alone), ends the pairing for the rest of
    the test (`_diverged`)."""
    if test is None or len(judged) != 1 or judged[0] in cuda_builds():
        return None
    calls = _FIRST_CALLS.get((test, generation), [])
    index = _PAIRED.setdefault((test, generation, judged[0]), 0)
    if index < 0 or index >= len(calls) or list(calls[index]) != names:
        _PAIRED[(test, generation, judged[0])] = -1
        return None
    _PAIRED[(test, generation, judged[0])] = index + 1
    return calls[index]


def _stepped_by(run: dict) -> list:
    """What a gate reads of `run` to step or refuse its case (`spills`, `spill_roles`, `failures`,
    `mosaic_failures`): whether XLA refused it and why, each kernel that spills with the roles it spilled
    in, and whether the gate's checks fail it."""
    spilling = sorted(([kernel["kernel"], kernel.get("spilled_in") and list(kernel["spilled_in"])]
                       for kernel in run.get("kernels", ()) if kernel.get("spilled")),
                      key=lambda each: each[0])
    return [refused(run), run.get("error"), run.get("shared"), spilling, bool(_run_failures(run))]


def _diverged(test: str | None, generation: str, build: str) -> None:
    """A call of `build` alone that did not hold its pair's every verdict: the pairing ends for `test`."""
    if test is not None:
        _PAIRED[(test, generation, build)] = -1


def _judged_alike(first: dict, certified: tuple, judge: "_Rebuilt") -> list | None:
    """The first run's certifications (`certified`) as `judge`'s build judges them, where each holds the
    verdict it held (`Binary.refused`, kernel by kernel) and the build judged every kernel (none unjudged or
    rejected); None where any differs, or where the first run selected no program (its case failed) or read
    a verdict back from a store, which that build's run would not.

    A build reaches a case's program only through these verdicts. Both runs share this process: its JAX and
    Mosaic, the PTX Mosaic emits (one jaxlib's, whatever ptxas judges it), the derivations' register models
    and feature gates (`resources`, `generation`: by device, none by CUDA build), and each certification's
    compile (`report.judged_alike`). The build is the judge (`report.judging`, `dew._cache.KERNEL_JUDGED`),
    read by certification alone (`report.certified`, `_kept_certification`), which hands a derivation its
    verdict; the judge's ptxas, its version and its flags (`_ptxas_cubin`: the generation's arch and
    relocatable mode, alike for every build) enter through the binaries it remakes and nowhere else. So
    where every verdict holds, that build's trace certifies the same configs alike and selects the first
    run's program (`_selected_alike`)."""
    if any(field in first for field in ("error", "shared")) or "lowered" not in first:
        return None
    alike = []
    for found in certified:
        if found.stored:
            return None
        remade = judge(dict(found.kernels))
        if ({name for name, (_, binary) in remade.items() if binary.refused}
                != {name for name, (_, binary) in found.kernels.items() if binary.refused}):
            return None
        alike.append(dataclasses.replace(found, kernels=remade))
    return None if judge.unjudged or judge.rejected else alike


def _selected_alike(run: dict, first: dict, alike: list, generation: str, build: str,
                    judge: "_Rebuilt") -> None:
    """`run`, the record of a build whose certifications hold every verdict the first run's did
    (`_judged_alike`, `alike` its certifications as that build judges them): the first run's program
    (`same`, its evidence), its kernels judged as `build` assembles them (`_read_kernels`), traced no
    second time."""
    run.update({field: value for field, value in first.items()
                if field not in ("name", "builds", "build", "kernels", "stated_models", "certifications")})
    run["same"] = first["name"]
    run["certifications"] = _certifications_read(alike)
    _read_kernels(run, generation, build, judge)
    run["build"] = build


def _header(case, generation: str) -> dict:
    """A case's record before it compiles: its name, generation, block limit and the models it states."""
    models = dict(case.models or {})
    return {"name": case.name, "generation": generation, "limit": gpu_target(generation).shared_limit,
            "models": {name: model.record() for name, model in models.items()}}


def _run(case, generation: str, record: dict, build: str, *,
         judge: report.Judge | None = None, earlier: Mapping[str, dict] | None = None) -> None:
    """`case` compiled into `record` (`_compiled`) and its Mosaic GPU kernels read (`mosaic_kernels`) as JAX's
    CUDA `build` assembles them: its launches certified as this process's compiler certifies them, or, given
    a `judge`, as it remakes their kernels (`report.judging`, a build's `_Rebuilt`), its derivations stepping
    by those verdicts from no refusal of another run's (`report.refusals`); its program's kernels that
    build's binaries (remade by `judge`) and registers and spills (`_compiled_reports`). A program an
    `earlier` run lowered is not compiled again (`_compiled`): its evidence is read as this build's."""
    # Every compile of the case a real one (`dew._cache.uncached`): Mosaic prints a module's PTX, the gate's
    # evidence, only as it compiles it, and a program JAX's persistent cache loads compiles nothing, its
    # kernels' records then empty (train 953: three programs loaded from the shared cache gave a B200's
    # gathered cells no registers, no spills and no producer). Its certifications' verdicts kept apart from
    # the store a run reads (`tuning.verdicts_kept_in`), and from another run's, so each config certifies here
    # and prints its PTX.
    with (tempfile.TemporaryDirectory(prefix="dew-mosaic-") as directory, _cache.uncached(),
          tempfile.TemporaryDirectory(prefix="dew-verdicts-") as verdicts,
          tuning.verdicts_kept_in(verdicts), _judged(build, judge)):
        with _certifications_kept(generation):
            _compiled(case, generation, record, directory, earlier=earlier, judge=judge)
        _read_kernels(record, generation, build, judge)
    record["build"] = build


def _read_kernels(record: dict, generation: str, build: str, judge: report.Judge | None) -> None:
    """`record`'s Mosaic GPU kernels (`mosaic_kernels`) as JAX's CUDA `build` assembles them (`judge`'s), each
    with the model its launch stated as it traced, its build's registers and spills (`_compiled_reports`),
    whether its PTX was printed here and the registers a thread may hold (`cap`)."""
    kernels = mosaic_kernels(record, judge)
    # Each kernel's model its launch stated as it traced (`report.Launch.kernels`), whose producer its
    # schedule lowers to (`producer_failures`).
    record["stated_models"] = {
        assembled.launch_name(kernel["kernel"], kernel["launch"]): stated.record()
        for kernel in kernels if kernel["planned"] and kernel["launched"] is not None
        and (launch := report.traced(kernel["launched"])) is not None
        and (stated := launch.kernels.get(kernel["kernel"])) is not None}
    compiled = _compiled_reports(record.get("modules") or {}, generation, build)
    record["kernels"] = [inherited(kernel, compiled, generation) for kernel in kernels]
    for kernel in record["kernels"]:
        if not kernel["planned"]:
            # Its cubin its evidence, read as it was made: no PTX of it to dump.
            kernel["dumped"] = True
            programs = 1
        else:
            # Its own module's PTX (`_read_printed`), none where its module compiled before the gate's.
            ptx = PTX.get(kernel["module"], "")
            kernel["dumped"] = bool(ptx)
            programs = int(held.group(1)) if (held := PROGRAMS.search(ptx)) else 1
        with assumed(gpu_target(generation)):
            kernel["cap"] = (kernel["raised"] if kernel["raised"] is not None
                             else None if kernel["threads"] is None
                             else resources.thread_share(kernel["threads"], programs))
    record["tmem_limit"] = gpu_target(generation).tmem_columns or 0


@contextlib.contextmanager
def _judged(build: str, judge: report.Judge | None) -> Iterator[None]:
    """Within the block, launches certified as `judge` remakes their kernels as `build` assembles them
    (`report.judging`), with refusals of their own (`report.refusals`); as this process's compiler certifies
    them where None."""
    if judge is None:
        yield
        return
    with report.refusals(), report.judging(build, judge):
        yield


def each_build(generation: str) -> Iterator[str]:
    """Each CUDA build `generation`'s GPUs run here (`judged_builds`, this process's compiler's first), its
    block within refusals of its own (`report.refusals`): a gate that steps launches down by their spills
    steps each build's by that build's alone (`compile_mosaic_kernels`' `builds`), so a build that holds keeps
    the tiles it derived where another steps down (Train 1470's review)."""
    for build in _ordered_builds(generation):
        with report.refusals():
            yield build


def _ordered_builds(generation: str) -> tuple[str, ...]:
    """The builds `generation`'s GPUs run (`judged_builds`), this process's compiler's own first
    (`dew._devices.cuda_builds`): its run certifies by the compiles it makes, every other by its build's
    assembler (`_Rebuilt`)."""
    return tuple(sorted(judged_builds(generation), key=lambda build: build not in cuda_builds()))


def _held_printed(directory: Path, modules: Mapping[str, str]) -> None:
    """Into `directory`, beside a program's compile's dumps, the PTX this process printed before of each of
    `modules`' kernels that compile printed none the gate binds (`PTX`; `compile_records.usable_dumps`:
    Mosaic compiles a module once a process), so its record (`compile_records.printed_for`) holds every
    kernel's, whichever process reads it."""
    printed = compile_records.usable_dumps({path: path.read_text() for path in directory.glob("*.ptx")})
    for name, module in modules.items():
        if name not in printed and module in PTX:
            Path(directory, f"{name}_held.ptx").write_text(PTX[module])


def _read_printed(dumps: Iterable[Path], modules: Mapping[str, str]) -> None:
    """Each PTX module Mosaic GPU dumped (`_dumped`) of `dumps` whose kernel's name and launch (its entry's,
    `assembled.kernel_of`) `modules` names, kept by the module `modules` gives it (`PTX`): a program's
    calls' (`report.kernel_modules`, its compile's dumps) or a certification's own kernels' (the dumps its
    own compile wrote, `_Bound.compiling`), each dump read again only once it changes (`_READ`: Mosaic
    numbers each compile's dumps afresh, so a later module may be written over an earlier one's file); two
    fresh dumps of one name bound to neither (`compile_records.usable_dumps`, which a kept record's PTX is
    held to). A module's dumps share no name of its own, so its resource estimate, dumped as it lowers, and
    its PTX, as it compiles, are not paired by their files; nor is a module's PTX ever another's of its name:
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


def _certified_modules() -> dict[str, str]:
    """Each kernel this process's certifications compiled (`report.certifications`), its module by its name
    and launch: whatever its case did after, a refused or exhausted one among them."""
    return {name: module for found in report.certifications() for name, (module, _) in found.kernels.items()}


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
        before = _stamps(dumping)
        try:
            yield
        finally:
            self.fresh = [path for path, stamp in _stamps(dumping).items() if before.get(path) != stamp]

    def __call__(self, kernels: dict[str, tuple[str | None, assembled.Binary]]
                 ) -> dict[str, tuple[str | None, assembled.Binary]]:
        self._bind(kernels)
        return kernels

    def _bind(self, kernels: Mapping[str, tuple[str | None, assembled.Binary]]) -> None:
        _read_printed(self.fresh, {name: module for name, (module, _) in kernels.items()
                                   if module is not None})
        self.fresh = []


def _stamps(dumping: str | None) -> dict[Path, tuple[int, int]]:
    """Each PTX dump in the directory `dumping` names, as it stands (its modification time and size)."""
    if dumping is None:
        return {}
    return {path: ((status := path.stat()).st_mtime_ns, status.st_size)
            for path in Path(dumping).glob("*.ptx")}


@dataclasses.dataclass(eq=False)
class _Rebuilt(_Bound):
    """Kernels as JAX's CUDA `build` assembles them for `generation`: a run's judge (`report.judging`, its
    certifications apart from every other run's by its identity, and `mosaic_kernels`, its program's), each
    Mosaic GPU kernel of the PTX printed of its module that build's binary (`_assembly`), its launch's own
    facts (its name, launch, caller and shared bytes) its compile's: its verdict (`assembled.Binary.refused`),
    its SASS, register raises and decreases that build's. A kernel of no PTX printed here (its module
    compiled before the gate's) is left as compiled and named (`unjudged`): its case runs again in a process
    of its own (`_undumped`); one whose PTX that build's ptxas rejects is named with its report's tail
    (`rejected`), a failure of the case, never a retry; a Triton kernel, no PTX of which Mosaic printed, is
    that build's assembly of none and is named (`unqualified`)."""

    build: str
    generation: str
    unjudged: list[str] = dataclasses.field(default_factory=list)
    rejected: dict[str, str] = dataclasses.field(default_factory=dict)
    unqualified: list[str] = dataclasses.field(default_factory=list)

    def __call__(self, kernels: dict[str, tuple[str | None, assembled.Binary]]
                 ) -> dict[str, tuple[str | None, assembled.Binary]]:
        self._bind(kernels)
        binaries = _assemblies((module for module, binary in kernels.values() if binary.kind == "mosaic_gpu"),
                               self.generation, self.build)
        return {name: (module, self._assembled(binaries.get(module) if module else None, binary))
                for name, (module, binary) in kernels.items()}

    def _assembled(self, made: "Assembly | None", binary: assembled.Binary) -> assembled.Binary:
        name = assembled.launch_name(binary.kernel, binary.launch)
        if binary.kind != "mosaic_gpu":
            # A Triton kernel: no print of its PTX is read, its compiling build's verdict alone.
            self.unqualified.append(name)
            return binary
        if made is None:
            self.unjudged.append(name)
            return binary
        if (rebuilt := made.binary) is None:
            self.rejected[name] = made.text[-400:]
            return binary
        return _rebuilt(binary, rebuilt)


def _rebuilt(original: assembled.Binary, binary: assembled.Binary) -> assembled.Binary:
    return dataclasses.replace(binary, kernel=original.kernel, launch=original.launch, caller=original.caller,
                               shared=original.shared, index=original.index)


class Assembly(NamedTuple):
    """A module's PTX as one build's ptxas compiles it (`_assembly`): its report (`text`), read
    (`ptxas_read`), and its cubin's binary, None where ptxas took none."""

    read: Assembled
    binary: assembled.Binary | None
    text: str


def _assemblies(modules: Iterable[str | None], generation: str, build: str, *,
                decoded: bool = True) -> dict[str, Assembly]:
    """Assemble each distinct dump once. Report and certification readers use identical cache keys."""
    printed = list(dict.fromkeys(module for module in modules if module is not None and module in PTX))
    made = compiling.independent(printed, lambda module: _assembly(module, generation, build, decoded))
    return dict(zip(printed, made, strict=True))


@functools.cache
def _assembly(module: str, generation: str, build: str, decoded: bool) -> Assembly:
    """The PTX printed of `module` (`PTX`) as JAX's CUDA `build`'s ptxas (`ptxas_of`) compiles it for
    `generation` as the GPU does (`RELOCATABLE`), once a process: its report, read (`ptxas_read`), and its
    cubin's binary (`assembled.binary_of`, decoded when `decoded`, its notes of a loss ptxas's), None where
    ptxas took none."""
    ptx = PTX[module]
    ptxas = ptxas_of(build)
    disassembler = sass.disassembler() if decoded else None

    def made() -> compile_evidence.Evidence:
        text, cubin = _ptxas_cubin(ptx, generation, RELOCATABLE, ptxas)
        listing = None if (cubin is None or not decoded) else sass.sass_listing(cubin)
        return compile_evidence.Evidence(text, cubin, listing)

    # What ptxas and nvdisasm say of it, kept by what decides it (`compile_evidence`): read where a run made
    # it before, every check below reading it afresh.
    text, cubin, listing = compile_evidence.evidence(
        compile_evidence.key(ptx, _arch(generation), RELOCATABLE, ptxas, disassembler), made)
    entry = compile_records.PTX_ENTRY.search(ptx)
    read = ptxas_read(text)
    if cubin is None or entry is None:
        return Assembly(read, None, text)
    binary = assembled.binary_of(entry.group(1), cubin, decoded=decoded, spilled=read.spilled,
                                 listing=listing)
    return Assembly(read, dataclasses.replace(binary, notes=_notes(text)), text)


def _notes(text: str) -> tuple[assembled.AssemblerNote, ...]:
    """ptxas's notes of a loss in its report `text` the gate fails a kernel for (`LOSSES`), each its code and
    message."""
    return tuple(assembled.AssemblerNote(found.group(1), line[found.end():].strip())
                 for line in text.splitlines() if (found := LOSS.search(line)) and found.group(1) in LOSSES)


def runs(found: list[dict]) -> list[dict]:
    """Each record of `found` and each other build's run of its case beside it (`record['builds']`,
    `_compiled_here`), each a run alone (none of its own beside it): every program a GPU of the generation
    runs, as its build assembles it, which the gate's checks hold."""
    return [{**each, "builds": {}} for record in found
            for each in (record, *record.get("builds", {}).values())]


def spills(found: list[dict]) -> dict[str, set[str]]:
    """Each run of `found`'s records (`runs`: every build's) that spills, by its name, with the kernels that
    spill there: a check of spills reads every build's, a spill one build's alone among them."""
    every = {run["name"]: {kernel["kernel"] for kernel in run.get("kernels", ()) if kernel.get("spilled")}
             for run in runs(found)}
    return {name: kernels for name, kernels in every.items() if kernels}


def spill_roles(found: list[dict]) -> dict[str, tuple[str, ...] | None]:
    """The roles each spilling kernel of `found`'s runs (`runs`) spilled in, as its run's build judged it
    (`Report.spilled_in`), by kernel: a ladder steps by them, never by this process's binaries' where another
    build's run spilled."""
    return {kernel["kernel"]: None if kernel["spilled_in"] is None else tuple(kernel["spilled_in"])
            for run in runs(found) for kernel in run.get("kernels", ()) if kernel.get("spilled")}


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
    """`mosaic_failures` of one run's `record`."""
    failed = failures([record]) + _unjudged(record) + [
        f"{record['name']} {kernel['kernel']}: {record.get('build')}'s ptxas does not compile it: "
        f"{kernel['unassembled']}" for kernel in record.get("kernels", ()) if "unassembled" in kernel]
    if not refused(record):
        failed += [f"{record['name']}: a launch not certified, {why}"
                   for why in record.get("uncertified", ())]
        if not record["kernels"]:
            failed.append(f"{record['name']}: no Mosaic GPU kernel compiled")
        for kernel in record.get("kernels", ()):
            found_kernel = _report(kernel)
            if (why := found_kernel.failure(record["limit"], record["tmem_limit"])) is not None:
                failed.append(f"{record['name']} {found_kernel.kernel}: {why}")
            cased = record.get("models", {}).get(found_kernel.kernel)
            stated = (None if not found_kernel.planned
                      else cased if cased is not None or not traced_models
                      else record.get("stated_models", {}).get(found_kernel.traced))
            unplanned = stated is None or stated["shared"] is None
            if traced_models and found_kernel.planned and unplanned:
                # A settled case plans its shared bytes by its launch's traced model alone: none, or one
                # stating no shared bytes, is no evidence its allocation is the plan's.
                failed.append(f"{record['name']}: {found_kernel.kernel} states no traced model's shared "
                              f"bytes, its allocation unchecked against its plan")
            if stated is not None and stated["shared"] not in (None, found_kernel.shared):
                failed.append(f"{record['name']} {found_kernel.kernel}: its planner sized {stated['shared']} "
                              f"bytes of shared memory, the kernel asks for {found_kernel.shared}")
    return failed + producer_failures([record])


def _unjudged(run: dict) -> list[str]:
    """Each kernel `run`'s build judged none of: no PTX of its module dumped here (`_Rebuilt.unjudged`), or
    PTX that build's ptxas rejects (`_Rebuilt.rejected`, its report's tail): its run's verdicts, and so its
    selection, not its build's (`_run_failures`, `_route_failures` alike)."""
    return [*(f"{run['name']}: {kernel} not judged under {run.get('build')}, no PTX of its module dumped"
              for kernel in run.get("unjudged", ())),
            *(f"{run['name']} {kernel}: {run.get('build')}'s ptxas rejects its certification's PTX: {text}"
              for kernel, text in run.get("rejected", {}).items())]


def producer_failures(found: list[dict]) -> list[str]:
    """Each kernel whose schedule lowers its producer to other registers than its model states, or none where
    its model states a producer whose program moves registers, or lowers it where its program moves none
    (`setmaxnreg.dec`, the record's `decreased`, against `RegisterModel.producer` and `moves`): a launch's
    plan and its emission one fact."""
    failed = []
    for record in found:
        for kernel in record.get("kernels", ()):
            found_kernel = _report(kernel)
            if not found_kernel.planned:
                continue
            stated = record.get("stated_models", {}).get(found_kernel.traced,
                                                          record.get("models", {}).get(found_kernel.kernel))
            if stated is None or not stated["producer"]:
                continue
            lowered = stated["producer"] if stated.get("moves", True) else None
            if kernel.get("decreased") != lowered:
                failed.append(f"{record['name']} {found_kernel.kernel}: its schedule lowers its producer to "
                              f"{kernel.get('decreased')} registers, its model {lowered}")
    return failed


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
    topology = topologies.get_topology_desc(TPU_TOPOLOGIES[generation], "tpu")
    return Mesh(np.array(topology.devices[:1]), ("data",))


def lower_tpu_case(fn, args, generation: str):
    """Trace and lower `fn` over `args` for a compile-only TPU of `generation`, under its abstract mesh and
    assumed generation so a kernel's `get_tpu_info` and target facts read that TPU."""
    mesh = _tpu_device(generation)
    replicated = NamedSharding(mesh, PartitionSpec())
    placed = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=replicated)
                          if isinstance(leaf, jax.ShapeDtypeStruct) else leaf, args)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        return jax.jit(fn).trace(*placed).lower()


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


class Uncounted(grouped_matmul.MosaicGmm):
    """The grouped forward with a register model that counts nothing, so its derivation takes a tile its
    registers do not hold: a launch whose model misses. Its first tile is a paired product's widest, 128 x
    256, two accumulators of 128 registers a thread, which spills in every compile whatever its walk's
    addresses take (the paired 128 x 128 tile this launch took first spilled 16 bytes in the process's own
    compile only while its walk held a stage's addresses in registers, and none since the walk forms them
    where it uses them: `rings.opaque`); a narrower tile comes once a compile has refused a tile of its
    launch (`report.refused_launches`, the relowering's proposals included)."""

    def _registers(self, ba, config, *, merging, target):
        del merging, target
        return 0

    def candidate(self, ba, config, target):
        return super().candidate(ba, config, target) and (
            config.block_n == 256 or bool(report.refused_launches()))
