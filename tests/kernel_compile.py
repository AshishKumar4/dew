"""Compile Triton and TPU Pallas programs on compile-only devices. Read Triton shared-memory
requirements and kernel identities from XLA's executable, including typed launch failures.
"""

import contextlib
import functools
import importlib.util
import json
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import compile_records
import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from sharded import collective_axes

from dew._builds import generation_builds
from dew._devices import cuda_builds, nvidia_gpus
from dew.nn.kernels import verdict_store
from dew.nn.kernels.generation import assumed, compile_only_gpus, gpu_target
from dew.nn.kernels.lowered import kernel_calls, triton_kernels
from dew.nn.kernels.targets import TARGETS, capability
from dew.nn.kernels.templates import assembled, compiling, kernel_names, refusals, report


def resource_failures(binaries: list[assembled.Binary], shared_limit: int) -> list[str]:
    """Check the evidence available for each Triton entry, retaining XLA's indices."""
    failures = []
    seen = {}
    for binary in binaries:
        name = binary.entry
        if seen.setdefault(name, binary) != binary:
            raise ValueError(f"two binaries of {name}")
        if binary.shared is None or binary.shared > shared_limit:
            failures.append(f"{name} shared bytes {binary.shared}, limit {shared_limit}")
        if binary.sass is None or binary.sass or binary.uses_tmem is not False:
            failures.append(f"{name} needs inspected machine code without unaccounted tensor memory")
        if binary.refused:
            failures.append(f"{name} assembler refusal {binary}")
    return failures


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
    # On one GPU, on the mesh's concrete device, as a run's start lowers on its compile-only GPU
    # (`jax.set_mesh`): certification then lowers each launch on the mesh the program's call does
    # (`report._certifying_placement`), and the program reads those lowerings back (the Pallas lowering
    # cache keys both). Many devices' certification lowers on a mesh of its own whatever the program's.
    placing = jax.set_mesh(mesh) if mesh.size == 1 else jax.sharding.use_abstract_mesh(mesh.abstract_mesh)
    with assumed(generation), placing:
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
        if event.startswith(("/dew/triton/workers/", "/dew/triton/lowerings/")):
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


def _compiled(case, generation: str, record: dict) -> tuple[list[tuple[str, int]], dict[str, int]] | None:
    """Lower and compile one case, retaining its executable and any resource refusal."""
    fn, args = case.call()
    expected = getattr(case, "expected", None)
    uncertified = report.uncertified()
    certifying = len(report.certifications())
    try:
        with refusals.certifying(compile_only_gpus(generation)[0]):
            evidence = getattr(case, "trace_evidence", None)
            kept = [] if evidence is not None else None
            lowered = lowered_for(fn, args, generation, expected, kept=kept)
    except Exception as error:  # A case that does not lower is its own failure.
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
    if evidence is not None and kept is not None:
        record["trace_evidence"] = evidence(kept[0])
    mesh = _device(generation, expected.axes) if expected is not None else None

    def compiled() -> compile_records.Compile:
        executable = lowered.compile()
        proto = None
        if mesh is not None:
            (module,) = executable.runtime_executable().hlo_modules()
            proto = module.as_serialized_hlo_module_proto()
        return compile_records.Compile(assembled.executable_thunks(executable), proto)

    try:
        key = record["lowered"] = _record_key(lowered, generation, mesh)
        made = compile_records.kept(key, compiled, routed=mesh is not None)
    except jax.errors.JaxRuntimeError as error:
        # Every resource its refusal names, a Blackwell kernel's tensor memory columns among them.
        if asked := compiling.resources_asked(error.payloads):
            record["asked"] = asked
        else:
            record["error"] = f"XLA does not compile it: {str(error)[-800:]}"
        return None
    if mesh is not None and made.module is not None:
        record["route"] = _route(lowered, made.module, mesh)
    record["thunks"] = [name for name, _ in made.thunks]
    calls = triton_kernels(lowered)
    record["resources"] = triton_resources(made.thunks, calls)
    return assembled.launched_kernels(made.thunks), calls


def triton_resources(thunks: list[tuple[str, bytes]], calls: Mapping[str, int]) -> dict[str, tuple[int, int]]:
    """Each Triton kernel a program `calls` (by name), its registers and its stack frame's bytes a thread
    (spills and locals) as its executable's binary states them (`assembled.carried_entries` of its
    `thunks`): what its launch holds, beside the shared bytes its launch asks (`triton_evidence`)."""
    return {binary.kernel: (binary.registers, binary.frame)
            for binary, _ in assembled.carried_entries(thunks, named=tuple(calls)) if binary.kind == "triton"}


def _native_ptxas(generation: str) -> Path | None:
    """The ptxas of the CUDA build used to compile for this target."""
    native = [build for build in _ordered_builds(generation) if build in cuda_builds()]
    return ptxas_of(native[0]) if native else None


def _record_key(lowered, generation: str, mesh: Mesh | None,
                options: jax.stages.CompilerOptions | None = None) -> str:
    """`compile_records.key` of `lowered`'s compile under `options` for the compile-only devices it targets
    (their kinds) and, for a route, the mesh it is read over, its kernels assembled for `generation` by the
    ptxas identified by the installed toolchain."""
    devices = compiling.target_devices(lowered)
    kinds = None if devices is None else [device.device_kind for device in devices]
    shape = None if mesh is None else dict(mesh.shape)
    return compile_records.key(lowered, options, (kinds, shape), _native_ptxas(generation), _arch(generation))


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
            failed.extend(_route_failures(record, expected))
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


def gate_generations(*, by_facts: bool = False) -> tuple[str, ...]:
    """One CUDA target per architecture, optionally sharing a compile between devices
    with identical issuers and per-block memory."""
    found = []
    for name, target in sorted(TARGETS.items(), key=lambda pair: capability(pair[0]) or ()):
        if capability(name) is None or not target.architecture.issuers:
            continue
        device = target.architecture
        key = (device.issuers, target.shared_limit) if by_facts else device
        if not any(key == seen for seen, _ in found):
            found.append((key, name))
    return tuple(name for _, name in found)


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
    """Use the nvcc version locked for this GPU build."""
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


def _arch(generation: str) -> str:
    """ptxas's target for the CUDA `generation`: its capability, architecture-specific from Hopper on."""
    major, minor = capability(generation) or (0, 0)
    return f"sm_{major}{minor}{'a' if major >= 9 else ''}"


def _header(case, generation: str) -> dict:
    return {"name": case.name, "generation": generation, "limit": gpu_target(generation).shared_limit}


def _ordered_builds(generation: str) -> tuple[str, ...]:
    """Use the compiler installed in this environment first."""
    return tuple(sorted(judged_builds(generation), key=lambda build: build not in cuda_builds()))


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


