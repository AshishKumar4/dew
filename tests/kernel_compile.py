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

from dew._builds import generation_builds
from dew._devices import cuda_builds, nvidia_gpus
from dew.nn.kernels import assembled, compiling, refusals, report, verdict_store
from dew.nn.kernels.generation import assumed, compile_only_gpus, gpu_target
from dew.nn.kernels.lowered import triton_kernels
from dew.nn.kernels.targets import TARGETS, capability
from dew.telemetry.instrumentation import HloInstruction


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


NATIVE_ENTRY = re.compile(r"_(?:bf16|f16|f32|f64)?_?[0-9a-f]{12}$")
"""A compiled Rime entry's trailing operand dtype and digest, after its kernel's name and role."""


def native_kernels(binaries: list[assembled.Binary]) -> set[str]:
    """The Rime kernels a compiled program's native launches run (`assembled.binaries`), each entry's kernel
    and role (`rime_rows_rmsnorm_bwd`) without its dtype and digest: which launches survived compilation,
    beyond the composites the program lowered."""
    return {NATIVE_ENTRY.sub("", binary.kernel) for binary in binaries if binary.kind == "rime"}


def triton_kernel(operation: Callable, operand, name: str, *, interpret: bool = False):
    """One shape-preserving Triton launch for reading a program's kernels and binaries."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    def kernel(source, out):
        out[...] = operation(source[...])

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(operand.shape, operand.dtype), name=name,
                          compiler_params=pltriton.CompilerParams(), interpret=interpret)


class Expected(NamedTuple):
    """Mesh axes and operand sharding used to lower an explicit route."""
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


FUSED = Path(__file__).with_name("fused_launches.json")
"""The launches of Rime's GEMMs that do more than their product (`fused_products`) in each model flow's
Dew programs (`model_flows.FLOWS`) and the frontier step, by the flow and its program's kind: the GPU
generations it was compiled for (`on`), and by where each was traced and what it reads and writes (`fused`)
how many on each, one named on none of them launching none there (`fused_launches.py` writes it)."""


def fused_products(program: jax.stages.Compiled) -> dict[str, Counter[str]]:
    """A compiled program's launches of Rime's GEMMs that do more than their product, by the whole name JAX
    traced each under, its module's path in it, below the function compiled (`jit(...)`, which a program's
    wrapper names), without the scope of the composite each was planned as (`instrumentation.Launched.site`),
    and by the arrays each reads, in no order, and writes, by their types
    (`bf16 bf16 s32 s32 -> f32`). One does more where its plan says it computes more
    (`Launched.fused`), or where it reads an integer array beside a grouped product's
    offsets: its rows through a combine's table, which no plan says yet (row 21180; row 21170: a mixture's
    combine dropped from its down projection's derivative left every launch a plan calls fused). A scaled
    product's scales are no such array: it is a plain one, as Rime may leave to XLA. What a launch does
    beside its product it reads, a gate's other rows, a combine's weights and places, a bias, an accumulator,
    so one that lost a part and kept another is another launch here, and one left plain is none (row 21023),
    whether its product is then XLA's or a launch of its own. A part that reads nothing (an activation), lost
    beside one that does, is the one no launch's arrays tell (row 21180)."""
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import launched_calls

    found: dict[str, Counter[str]] = {}
    for launch in (each for module in hlo.compiled_modules(program) for each in launched_calls(module)):
        integers = launch.reads.count("s32")
        if launch.kind == "rime" and (launch.fused or (launch.fused is not None and integers > 1)):
            launches = found.setdefault(launch.site or "", Counter())
            launches[f"{' '.join(sorted(launch.reads))} -> {' '.join(launch.writes)}"] += 1
    return found


def adapted_kernel_gradients(found: Mapping[str, HloInstruction], *, rows: int, depth: int,
                             width: int) -> list:
    """The launches of Rime's kernel a compiled program runs (its custom call reached: `runs`), of its
    instructions by name `found` (`instrumentation.hlo_instructions`, decoded once by its caller), at a loop's
    adapted reads (`pass_rules.READ_SITES`, the site JAX traced it at) that form their adapters' up
    projection's kernel gradient `dB`: a result `[(1,) depth, width]` of operands the shard's own low-rank
    rows `[rows', depth]` and output cotangent `[rows', width]`, `rows'` within `rows` (the down projection's
    `dA`, of the same operands' shapes, is `[width, depth]`, and on Rime's dense GEMM whatever the grouped
    products are named).
    What a compiled step runs, where its lowering's composites state only what it may: a portable product
    left at the site is XLA's, none of these."""
    import math

    from dew.nn.pass_rules import READ_SITES

    def local(inst, last: int) -> bool:
        return len(inst.dims) >= 2 and inst.dims[-1] == last and 0 < math.prod(inst.dims[:-1]) <= rows

    return [inst for inst in found.values()
            if inst.target == "__rime$kernel" and inst.runs > 0
            and any(READ_SITES in traced.op_name for traced in inst.traced)
            and any("rime.grouped_tgmm" in traced.op_name for traced in inst.traced)
            and any(shape[-2:] == (depth, width) for shape in inst.shapes)
            and any(local(found[name], depth) for name in inst.operands)
            and any(local(found[name], width) for name in inst.operands)]


def _short(stated: Mapping[str, int], launched: Mapping[str, int]) -> bool:
    """Whether a site's `launched` (`fused_products`) lack one of its `stated`: each of those is met by a
    launch of its own that writes the same and reads all it reads, or more, as one that does more has lost
    nothing."""
    left = Counter(launched)
    for arrays, count in sorted(stated.items(), key=lambda each: -len(each[0].split())):
        read, _, written = arrays.partition(" -> ")
        for has in sorted(left, key=lambda each: len(each.split())):
            also, _, writes = has.partition(" -> ")
            if writes == written and Counter(read.split()) <= Counter(also.split()):
                met = min(count, left[has])
                left[has] -= met
                count -= met
        if count:
            return True
    return False


def held_fusions(flow: str, kind: str, program: jax.stages.Compiled, target: str) -> None:
    """Raise unless the `flow`'s Dew program `kind`, compiled for the GPU generation `target` as it runs
    there, launches fused all that is stated of it (`FUSED`, `_short`), and that is stated: one left plain
    runs at the product's speed, which Rime may leave to XLA by design, so no other check reads it."""
    stated, launched = json.loads(FUSED.read_text())[flow][kind], fused_products(program)
    if target not in stated["on"]:
        raise AssertionError(f"{flow}: {FUSED.name} says nothing of its {kind} on {target}, only on "
                             f"{', '.join(stated['on'])}: write it anew (tests/fused_launches.py)")
    wanted = {site: {arrays: on[target] for arrays, on in launches.items() if target in on}
              for site, launches in stated["fused"].items()}
    if lost := {site: {"stated": want, "launched": dict(launched.get(site, {}))}
                for site, want in wanted.items() if _short(want, launched.get(site, {}))}:
        raise AssertionError(f"{flow}: its {kind} launches fewer fused products on {target} than "
                             f"{FUSED.name} states: {lost}")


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
             "kernels": {f"{b.kind}:{index}:{b.entry}": [b.registers, b.frame, b.refused]
                         for index, b in enumerate(found.kernels)}}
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
        return compile_records.Compile(assembled.executable_thunks(lowered.compile()))

    try:
        key = record["lowered"] = _record_key(lowered, generation, mesh)
        made = compile_records.kept(key, compiled)
    except jax.errors.JaxRuntimeError as error:
        # Every resource its refusal names, a Blackwell kernel's tensor memory columns among them.
        if asked := compiling.resources_asked(error.payloads):
            record["asked"] = asked
        else:
            record["error"] = f"XLA does not compile it: {str(error)[-800:]}"
        return None
    record["thunks"] = [name for name, _ in made.thunks]
    calls = triton_kernels(lowered)
    record["resources"] = triton_resources(made.thunks, calls)
    return assembled.launched_kernels(made.thunks), calls


def triton_resources(thunks: list[tuple[str, bytes]], calls: Mapping[str, int]) -> dict[str, tuple[int, int]]:
    """Each Triton kernel a program `calls` (by name), its registers and its stack frame's bytes a thread
    (spills and locals) as its executable's binary states them (`assembled.carried_entries` of its
    `thunks`): what its launch holds, beside the shared bytes its launch asks (`triton_evidence`)."""
    return {binary.entry: (binary.registers, binary.frame)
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
    from dew.nn.kernels import assemblers as providers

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


