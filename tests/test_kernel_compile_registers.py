"""The compile gate's reading of ptxas's notes: a kernel whose assembly ptxas notes a performance loss of
fails it."""


import dataclasses
import functools
import os
import re

import compile_evidence
import jax
import jax.numpy as jnp
import kernel_compile as kc
import pytest
from fla_gdn_support import KernelCase
from generation_support import COMPILES_ON_CPU, lowers

from dew.nn.kernels.templates import assembled, compiling, kernel_names, launch_names, refusals, report, sass


def _exchange_thunks(directory):
    """One expert axis and one communicator. The first round runs before the overflow loop, whose rounds
    the routing takes, each peer alike, run under a while loop (`expert_exchange.overflow_rounds`)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.mesh import EXPERT_AXIS
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.moe import expert_dispatch

    def project(rows, sizes, experts, scale):
        return rows * scale[experts], ()

    def exchange(x, ids, scale):
        return expert_dispatch(project, x, ids, scale, (("exp", "embed"),), num_experts=16,
                               dispatch="exchange", output_dtype=x.dtype)[0]

    dumps = {}
    pattern = "*jit_exchange*thunk_sequence_after_thunk_passes.txt"
    for target in ("sm90", "sm103"):
        before = set(directory.glob(pattern))
        mesh = Mesh(compile_only_gpus(target, 8), (EXPERT_AXIS,), axis_types=(AxisType.Auto,))
        placed = NamedSharding(mesh, PartitionSpec(EXPERT_AXIS, None))
        shapes = [jax.ShapeDtypeStruct(shape, dtype, sharding=placed) for shape, dtype in (
            ((8192, 128), jnp.bfloat16), ((8192, 2), jnp.int32), ((16, 128), jnp.bfloat16))]
        with jax.set_mesh(mesh):
            jax.jit(exchange).lower(*shapes).compile()
        dump, = set(directory.glob(pattern)) - before
        dumps[target] = dump.read_text()
    return dumps


@COMPILES_ON_CPU
def test_expert_exchange_orders_ragged_collectives_outside_captured_control_flow(tmp_path):
    """XLA can capture the body, but capturing the conditional or the loop can deadlock peers: no ragged
    collective runs in a captured loop or conditional, none overlaps another, and the overflow loop's
    dispatch and return each run one inside the loop, so the check holds over them."""
    from process_support import fresh

    schedules = fresh("""
import dew
import json, sys
from pathlib import Path
from test_kernel_compile_registers import _exchange_thunks
print(json.dumps(_exchange_thunks(Path(sys.argv[1]))))
""", str(tmp_path), flags=f"--xla_dump_to={tmp_path} --xla_dump_hlo_as_text", platforms="cpu",
                      cache_dir=tmp_path / "cache")
    for target, schedule in schedules.items():
        stack, pending, nested = [], None, 0
        for depth, kind, details in re.findall(r"(?m)^( *)\d+: (k\w+)\b(.*)$", schedule):
            while stack and stack[-1][0] >= len(depth):
                stack.pop()
            identity = None
            if kind in ("kAsyncStart", "kAsyncDone"):
                match = re.search(r"\basync_id=(\d+)", details)
                assert match, (target, details)
                identity = match[1]
                if kind == "kAsyncDone" and pending == identity:
                    pending = None
            elif kind == "kRaggedAllToAll":
                path = [op for _, op, _ in stack]
                assert pending is None, (target, pending, path)
                if "kCommandBuffer" in path:
                    captured = path[path.index("kCommandBuffer") + 1:]
                    assert not {"kWhile", "kConditional"}.intersection(captured), (target, path)
                pending = next((tag for _, op, tag in reversed(stack) if op == "kAsyncStart"), None)
                nested += int("kWhile" in path)
            stack.append((len(depth), kind, identity))
        assert nested >= 2 and pending is None, (target, nested, pending)


@pytest.fixture
def judging():
    """judged_builds' cache empty around a cell that fakes its host: no later cell reads the fake's answer."""
    kc.judged_builds.cache_clear()
    yield
    kc.judged_builds.cache_clear()


def test_a_cpu_compile_environment_on_an_a10_still_checks_the_b200_toolchain(monkeypatch, judging, tmp_path):
    monkeypatch.setattr(kc, "nvidia_gpus", lambda: ("580.65", (8, 6)))
    monkeypatch.setattr(kc, "cuda_builds", lambda: ["cuda12"])
    monkeypatch.setattr(kc, "installed_ptxas", lambda build: tmp_path / build / "bin/ptxas")
    assert kc.judged_builds("sm100") == ("cuda13",)
    assert kc.judged_builds("sm90") == ("cuda13", "cuda12")


def test_a_triton_template_binary_in_compile_mosaic_kernels_reports_shared_registers_and_spills():
    """The gate distinguishes a uniquified entry from another kernel's stem and from a Mosaic body."""
    tag = "0123456789"
    for name, parts in (("probe", ("probe", None, None)), ("probe__l0123456789", ("probe", tag, None)),
                        ("probe__l0123456789__1", ("probe", tag, "1")), ("probe__1__l0123456789",
                                                                         ("probe__1", tag, None))):
        assert kernel_names.kernel_of(name) == parts and kernel_names.launch_name(*parts) == name

    clean = assembled.Binary("attention_forward", tag, 64, 0, "triton", shared=16384, uses_tmem=False)
    binaries = [clean, dataclasses.replace(clean, registers=96, frame=24, index="1"),
                dataclasses.replace(clean, kernel="attention_forward__1", registers=48, shared=8192),
                dataclasses.replace(clean, kernel="tmem_triton", uses_tmem=True),
                dataclasses.replace(clean, kernel="undecoded_triton", uses_tmem=None)]
    seen = {kernel_names.launch_name(r.kernel, r.launch, r.index):
            kc.inherited(dataclasses.asdict(r), {}, "sm80") for r in kc.reports({}, binaries)}
    assert len(seen) == len(binaries) and set(seen) == {binary.entry for binary in binaries}
    good, spill, distinct, tmem, unknown = [seen[binary.entry] for binary in binaries]
    assert (good["unread"], good["shared"], good["tmem"], good["registers"], good["spilled"]) == (
        (), 16384, 0, 64, 0)
    assert (distinct["registers"], distinct["shared"]) == (48, 8192)
    record = {"name": "decode", "limit": 166912, "tmem_limit": 0, "kernels": [good]}
    assert not kc.mosaic_failures([record])
    assert spill["spilled"] == 24 and len(kc.mosaic_failures([{**record, "kernels": [good, spill]}])) == 1
    for unread in (tmem, unknown):
        assert unread["tmem"] is None and "tensor memory columns" in unread["unread"]
        assert kc.mosaic_failures([{**record, "tmem_limit": 512, "kernels": [unread]}])

    estimate = {clean.traced: (1024, 0)}
    missing = {r.kind: r for r in kc.reports(estimate, [clean])}
    assert "binary" in missing["mosaic_gpu"].unread and not missing["triton"].unread
    mosaic = assembled.Binary(clean.kernel, tag, 64, 0, "mosaic_gpu", shared=1024)
    both = {r.kind: dataclasses.asdict(r) for r in kc.reports(estimate, [clean, mosaic])}
    both["mosaic_gpu"].update(registers=64, spilled=0, decreased=40, moved=(40,), cap=255)
    model = {"shared": 1024, "producer": 40, "moves": True}
    plans = [model]
    mixed = {**record, "kernels": [both["mosaic_gpu"], both["triton"]],
             "models": {clean.kernel: model}, "stated_models": {clean.traced: plans}}
    assert not kc.mosaic_failures([mixed])
    plans.insert(0, {"shared": 1024, "producer": 32})
    assert len(kc.mosaic_failures([mixed])) == 1


def _past_a_block() -> KernelCase:
    """A Triton kernel asking more shared memory than an H100's block holds: a 512-square product of 512 deep,
    each operand staged whole in four stages."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu

    def product(a_ref, b_ref, out_ref):
        out_ref[...] = jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.float32)

    call = pl.pallas_call(product, out_shape=jax.ShapeDtypeStruct((512, 512), jnp.float32),
                          compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=4))
    square = jax.ShapeDtypeStruct((512, 512), jnp.bfloat16)
    return KernelCase("a product past a block", lambda: (call, (square, square)))


def _shared_refusal() -> jax.errors.JaxRuntimeError:
    """XLA's refusal of `_past_a_block`'s kernel, compiled for a compile-only H100: the error as XLA raises
    it, its payloads stating what the kernel asked."""
    with pytest.raises(jax.errors.JaxRuntimeError) as refused:
        kc.lowered_for(*_past_a_block().call(), "sm90").compile()
    return refused.value


@COMPILES_ON_CPU
def test_a_triton_kernels_shared_memory_past_a_block_is_read_from_xlas_refusal_payload():
    """XLA's refusal of a Triton kernel asking more shared memory than an H100's block holds
    (`_shared_refusal`): the bytes it asked are read from the refusal's payload (`compiling.resources_asked`,
    the one reader certification, tuning and the compile-only harness take), never its message's text;
    payloads stating none are no such refusal."""
    from dew.nn.kernels import generation, targets

    refusal = _shared_refusal()
    asked = compiling.resources_asked(refusal.payloads)
    assert set(asked) == {"SHARED_MEMORY_BYTES"}, asked
    assert asked["SHARED_MEMORY_BYTES"] > targets.shared_budget(generation.gpu_target("sm90")), asked
    assert compiling.resources_asked({}) == {}


@COMPILES_ON_CPU
def test_a_blackwell_kernels_tensor_memory_past_a_block_is_recorded_as_its_typed_need():
    """The compile-only harness's record of a program XLA refuses for a kernel asking more tensor memory
    columns than a B300's block holds (Qwen3.5-27B's gated delta rule gradient, `fla_gdn.ChunkBwdDqkwg`,
    pinned to 16-wide value blocks of its 128-wide keys): the columns it asked, typed by their resource
    (`asked`, `compiling.resources_asked`, the payload certification and tuning read), its record refused and
    no error's text (row 19606: the harness read shared bytes alone and kept the refusal's message)."""
    import fla_gdn_support

    from dew.nn.kernels import chunked_launch, fla_gdn, targets

    shape = {"batch": 1, "length": 4096, "key_heads": 16, "value_heads": 48, "width": 128, "columns": 128,
             "chunk": 64}
    case = fla_gdn_support.KernelCase("qwen3.5-27b dqkwg", functools.partial(
        fla_gdn_support._case_call, fla_gdn._CHUNK_BWD_DQKWG, chunked_launch.Tiles(128, 16, 8, 1), shape,
        "bfloat16"))
    (record,) = kc.compile_kernels([case], "sm103")
    columns = targets.TARGETS["sm103"].tmem_columns
    assert set(record.get("asked", ())) == {"TENSOR_MEMORY_COLUMNS"}, record
    assert record["asked"]["TENSOR_MEMORY_COLUMNS"] > columns and "error" not in record, record
    assert kc.refused(record)


@COMPILES_ON_CPU
def test_each_build_an_h100_runs_records_the_refusal_of_its_own_compile():
    """`_past_a_block`'s kernel, which XLA refuses for an H100, compiled through the harness under every build
    an H100 runs, each lowering the same program: each build's run is refused with the shared bytes its own
    compile's refusal asked (`asked`), and none takes the first build's lowering as a program it compiled (row
    19606's review: a later build of the same lowering took the first's record, its refusal dropped)."""
    from dew.nn.kernels import generation, targets

    (record,) = kc._compiled_here([_past_a_block()], "sm90")
    every = kc.runs([record])
    assert len(every) == len(kc.judged_builds("sm90")) > 1, every
    budget = targets.shared_budget(generation.gpu_target("sm90"))
    for run in every:
        assert kc.refused(run) and "same" not in run, run
        asked = run.get("asked", {})
        assert set(asked) == {"SHARED_MEMORY_BYTES"} and asked["SHARED_MEMORY_BYTES"] > budget, run


def test_a_build_can_reuse_a_refusal_only_when_it_steps_the_same_roles():
    """The same refused kernel steps a different rung if the producer spills instead of the consumer."""
    original = assembled.Binary("cell", None, 128, 8, "mosaic_gpu", spilled_in=(sass.PRODUCER,))
    certified = report.Certification("cell", 1, pulled=False, kernels={"cell": ("m", original)},
                                     stored=False, device="sm90")

    class Assembler(kc._Rebuilt):
        def __call__(self, kernels):
            return {name: (module, measured) for name, (module, _) in kernels.items()}

    program = {"lowered": "m"}
    measured = original
    assert kc._judged_alike(program, (certified,), Assembler("cuda13", "sm90")) is not None
    measured = moved = dataclasses.replace(original, spilled_in=(sass.CONSUMERS,))
    assert kc._judged_alike(program, (certified,), Assembler("cuda13", "sm90")) is None
    assert refusals.spilled([original, moved]) == {"cell": (sass.CONSUMERS, sass.PRODUCER)}


def _grouped_product() -> tuple:
    """A grouped matmul's Mosaic launch over four groups of 256-wide bf16 matrices and its operands."""
    from dew.nn.kernels import grouped_matmul

    op = grouped_matmul.MosaicGmm()
    args = op.bind(jax.ShapeDtypeStruct((2048, 256), jnp.bfloat16),
                   jax.ShapeDtypeStruct((4, 256, 256), jnp.bfloat16), jax.ShapeDtypeStruct((4,), jnp.int32),
                   out_dtype="bfloat16", trans_rhs=False, interpret=False)
    return op.lowering(args, None)


@COMPILES_ON_CPU
def test_a_judged_projection_reuses_the_certified_lowering_in_its_program():
    """The assembler still checks each build. The program should reuse its selected tile's module."""
    from test_certified_capture import lowering_events

    launch, operands = _grouped_product()
    case = KernelCase("projection", lambda: (launch, operands))
    with lowering_events() as (_, reused, events):
        records = kc.compile_mosaic_kernels([case], "sm90")
    assert not (failed := kc.mosaic_failures(records)), failed
    assert all(run["certifications"] for run in kc.runs(records))
    assert f"jit({launch.__name__})" in reused, (reused, events)


@COMPILES_ON_CPU
def test_a_judged_hooked_launchs_kernels_are_kept_for_every_process():
    """A hooked attention forward judged by each build names its kernels alike whether its program traces
    them or certification replays them alone, so the lowering store keeps each (row 16230: its program's
    trace and its replay named them under two contexts, every one unkeyed and lowered again)."""
    from test_attention_mosaic_compile import COMPILE_ROWS
    from test_certified_capture import lowering_events

    from dew.nn.kernels import generation

    row = next(row for row in COMPILE_ROWS
               if row.generation == "sm90" and row.label == "forward-128-SPLIT-bfloat16-tile-bias")
    with generation.assumed("sm90"), lowering_events() as (_, _, events):
        case, _ = row.build()
        records = kc.compile_mosaic_kernels([case], "sm90")
    assert not (failed := kc.mosaic_failures(records)), failed
    assert events and "unkeyed" not in events, events


@COMPILES_ON_CPU
def test_a_cold_mosaic_program_is_assembled_once_by_each_toolchain(monkeypatch):
    """Force a cold build. Compare the executable's own report to an independent verbose assembly."""
    native, = kc.cuda_builds()
    paths = []
    assemble = kc._assembled

    def counted(ptx, generation, ptxas):
        paths.append(ptxas)
        return assemble(ptx, generation, ptxas)

    monkeypatch.setattr(kc, "_assembled", counted)
    # A shared store of this test's own, empty: the build cold, each assembly kept under its key.
    store: dict = {}
    monkeypatch.setattr(compile_evidence, "read", store.get)
    monkeypatch.setattr(compile_evidence, "write", lambda key, body: store.__setitem__(key, body()))
    kc._assembly.cache_clear()
    tile = jax.ShapeDtypeStruct((64, 128), jnp.float32)
    copy = kc.staged_copy(tile.shape, tile.dtype, name="cold_copy")
    case = KernelCase("copy", lambda: (copy, (tile,)))
    records = kc._compiled_here([case], "sm90")
    assert not kc.mosaic_failures(records), records
    assert paths == [kc.ptxas_of(build) for build in kc.judged_builds("sm90") if build != native]
    record, = records
    explicit, = kc._compiled_reports(record["modules"], "sm90", native).values()
    actual, = record["kernels"]
    assert all(actual[key] == explicit[key] for key in ("registers", "spilled", "losses"))
    assert paths[-1] == kc.ptxas_of(native)

    # A missing measurement or an assembly mode different from the executable's
    # must still ask for the separate assembly. Neither can hide a real refusal.
    modules = record["modules"]
    binary, = kc._judged_binaries(record, modules, kc._Bound())
    lost = dataclasses.replace(binary, notes=(assembled.AssemblerNote("C7512", "serialized"),))

    def losses(value):
        row, = kc._compiled_reports(modules, "sm90", native, binaries=[value]).values()
        return row["losses"]

    assert losses(lost) == ("C7512",)
    assert not losses(dataclasses.replace(lost, spilled=None))
    # The assembler's added flags are part of its assembly (`kc.assembly_flags`), in both caches' keys. With
    # this process's memo warm with the default assembly, -O0 assembles each module afresh, once, and the
    # default flags then read the default assembly back.
    assembled_before = len(paths)

    def assemblies() -> dict:
        return kc._assemblies(modules.values(), "sm90", native, decoded=False)

    default = assemblies()
    assert len(paths) == assembled_before
    monkeypatch.setenv("JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS", "-O0")
    assert not losses(lost)
    unoptimized = assemblies()
    assert paths[assembled_before:] == [kc.ptxas_of(native)] * len(modules), paths
    monkeypatch.delenv("JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS")
    assert assemblies() == default
    # The store alone, the memo cleared before each read: each flags' assembly read back under its own key.
    kc._assembly.cache_clear()
    assert assemblies() == default
    monkeypatch.setenv("JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS", "-O0")
    kc._assembly.cache_clear()
    assert assemblies() == unoptimized
    assert paths[assembled_before:] == [kc.ptxas_of(native)] * len(modules), paths
    # Another build's judge (`_Rebuilt`) holds the assemblies it read (`made`), by their flags too: warm with
    # the default flags' assembly, it answers -O0 with -O0's, another binary, and the default flags with the
    # default's again.
    judge = kc._Rebuilt(native, "sm90")
    monkeypatch.delenv("JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS")
    judged = judge.assemble(modules.values())
    monkeypatch.setenv("JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS", "-O0")
    rejudged = judge.assemble(modules.values())
    assert rejudged == kc._assemblies(modules.values(), "sm90", native) != judged
    monkeypatch.delenv("JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS")
    assert judge.assemble(modules.values()) == judged
    # Its arguments as the fork forwards them: split at spaces alone.
    monkeypatch.setenv("JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS", " -O0  --fmad=false\t-v ")
    assert kc.assembly_flags() == ("-O0", "--fmad=false\t-v")


@lowers("sm80")
def test_compile_mosaic_kernels_reports_both_xla_uniquified_triton_cubins():
    """Distinct Triton shapes with the same tagged name must retain both cubins."""
    shapes = tuple(jax.ShapeDtypeStruct((n,), jnp.float32) for n in (128, 256))

    def program(*xs):
        return tuple(kc.triton_kernel(lambda row: row + 1.0, x, "probe__l0123456789")(x) for x in xs)

    found = kc.compile_mosaic_kernels([KernelCase("uniquified", lambda: (program, shapes))], "sm80")
    assert not kc.mosaic_failures(found)
    kernels = [k for k in found[0]["kernels"] if k["kind"] == "triton"]
    assert len(kernels) == 2 and {k["index"] for k in kernels} == {None, "1"}
    assert all((k["kernel"], k["launch"]) == ("probe", "0123456789") and not k["unread"]
               for k in kernels)
    lowered = kc.lowered_for(program, shapes, "sm80")
    certified, _, _ = report._assembled_launch(lowered, kc.compile_only_gpus("sm80")[0])
    assert {binary.index for _, binary in certified.values()} == {None, "1"}
    assert len(_cloned(lowered)) == 2


def _cloned(lowered):
    from dew.nn.kernels.lowered import compiled_alone

    launches = compiled_alone(lowered, None, lambda call: True)
    assert launches is not None
    return [binary for launch in launches.values() for binary in launch.binaries]


@lowers("sm90")
def test_standalone_calls_keep_the_module_order_across_a_nested_jit():
    """The helper runs first, but its definition follows the main function in the module."""
    from dew.nn.kernels.lowered import kernel_calls

    shape = jax.ShapeDtypeStruct((128,), jnp.float32)
    nested = jax.jit(kc.triton_kernel(lambda row: row * 2, shape, "inner__l0123456789"))
    direct = kc.triton_kernel(lambda row: row + 1, shape, "outer__l0123456789")
    lowered = kc.lowered_for(lambda x: direct(nested(x)), (shape,), "sm90")
    assert [kernel_names.kernel_of(call.name)[0] for call in kernel_calls(lowered)] == ["inner", "outer"]
    assert [binary.kernel for binary in _cloned(lowered)] == ["outer", "inner"]


@lowers("sm90")
def test_a_shared_kernel_name_preserves_both_compilers_binaries(tmp_path):
    from dew.nn.kernels import verdict_store

    shape = jax.ShapeDtypeStruct((128, 128), jnp.float32)
    name = "probe__l0123456789"
    copy = kc.staged_copy(shape.shape, shape.dtype, name=name)
    add = kc.triton_kernel(lambda row: row + 1.0, shape, name)
    lowered = kc.lowered_for(lambda x: copy(add(x)), (shape,), "sm90")
    device = kc.compile_only_gpus("sm90")[0]
    certified, _, _ = report._assembled_launch(lowered, device)
    for entries in ([binary for _, binary in certified.values()], _cloned(lowered)):
        assert {(entry.kind, entry.kernel, entry.launch) for entry in entries} == {
            ("triton", "probe", "0123456789"), ("mosaic_gpu", "probe", "0123456789")}

    # Its compile alone refused as XLA refuses a block's shared memory, the bytes asked in its payloads.
    refusal = _shared_refusal()

    def blocked(*_):
        raise refusal

    with verdict_store.verdicts_kept_in(str(tmp_path)), report.compiling_alone(blocked):
        refused, _, _ = report._assembled_launch(lowered, device)
    other = kc._Rebuilt("cuda13", "sm90")
    judged = [entry for _, entry in other(refused).values()]
    asked = compiling.resources_asked(refusal.payloads)["SHARED_MEMORY_BYTES"]
    assert {entry.kind for entry in judged} == {"mosaic_gpu", "triton"}
    need = assembled.BlockNeed("SHARED_MEMORY_BYTES", asked)
    assert all(entry.refused and entry.blocked == need for entry in judged), asked
    assert not (other.unjudged or other.rejected or other.unqualified)


@lowers("sm100")
def test_report_binaries_distinguishes_sm100_tmem_mosaic_cubins_from_non_tmem_triton_cubins():
    """The same executable can contain a tensor-memory Mosaic kernel and a plain Triton kernel."""
    from test_mosaic_toolkit import _persisted_products, _persisted_shapes

    from dew.nn.kernels.templates import mosaic_sm100

    family = mosaic_sm100.RINGS
    args = _persisted_shapes(family.rows)
    row = jax.ShapeDtypeStruct((1024,), jnp.float32)
    doubled = kc.triton_kernel(lambda x: x * 2, row, "doubled__l0123456789")

    def both(x, w, y):
        return _persisted_products(x, w, family=family, interpret=False), doubled(y)

    exe = kc.lowered_for(both, (*args, row), "sm100").compile()
    entries = assembled.carried_entries(assembled.executable_thunks(exe))
    raw = assembled.decoded_entries(entries, decoded=False)
    assert {b.kind for b in raw} == {"mosaic_gpu", "triton"} and all(b.uses_tmem is None for b in raw)
    assert {(b.kind, b.uses_tmem) for b in assembled.decoded_entries(entries, decoded=True)} == {
        ("mosaic_gpu", True), ("triton", False)}


def _lowered_twice(*contexts) -> list[list[str]]:
    """The lowering events (`lowering_events`) of a grouped matmul's kernel converted by one program and then
    by another, each within its context, by a provider of its own holding none of what this process lowered
    before (in a process naming no cache directory)."""
    import contextlib

    from jax._src.pallas.mosaic_gpu import lowering_provider
    from test_certified_capture import lowering_events

    from dew.nn.kernels.templates import kept_lowerings

    launch, operands = _grouped_product()
    previous = lowering_provider.set_provider(
        kept_lowerings.PallasLowerings(None, launch_names.kernel_identity))
    events = []
    try:
        for context, program in zip(contexts, (launch, lambda *values: launch(*values)), strict=True):
            with context or contextlib.nullcontext(), lowering_events() as (_, _, seen):
                kc.lowered_for(program, operands, "sm90")
            events.append(seen)
    finally:
        lowering_provider.set_provider(previous)
    return events


@COMPILES_ON_CPU
def test_a_kernel_two_programs_lower_is_lowered_once_in_a_process_with_no_cache_directory():
    """A launch's kernel, lowered by one program and then by another in a process naming no cache directory,
    is read from the process's own lowerings the second time (a cold step lowered each certified kernel
    again, its certification's lowering of it unread): the first conversion lowers it, the second none."""
    first, second = _lowered_twice(None, None)
    assert "miss" in first, first
    assert "hit" in second and "miss" not in second, second


@COMPILES_ON_CPU
def test_a_kernel_launched_in_a_scanned_decoder_run_is_kept_for_every_process():
    """A launch traced inside a decoder's scanned run (`sharding.scanned_run`, which states where its layers'
    parameters are stored and no kernel's body reads) names its kernels as it does anywhere else, so the
    lowering store keeps each (a scanned run's state left every kernel named under it unstated, its
    lowerings keyed by none and made again at every call)."""
    from test_certified_capture import lowering_events

    from dew.nn import sharding
    from dew.nn.kernels import gemm, generation

    def product(lhs, rhs, sizes):
        with sharding.scanned_run(("decoder", "layers"), 0, 1):
            return gemm.gemm(lhs, rhs, sizes, out_dtype=jnp.bfloat16)

    operands = (jax.ShapeDtypeStruct((2048, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((4, 256, 256), jnp.bfloat16), jax.ShapeDtypeStruct((4,), jnp.int32))
    with generation.chosen(grouped_matmul="mosaic"), lowering_events() as (_, _, events):
        kc.lowered_for(product, operands, "sm90")
    assert events and "unkeyed" not in events, events


def test_a_kernel_body_mapping_its_warps_keeps_a_program_every_process_states():
    """A kernel's body that maps its warps (`plgpu.warp_map`, whose mesh names its axis by a fresh bare
    object, an identity alone and no name any process shares) has a program every process states, so the
    kernels its launch names are kept (each grouped matmul whose body so maps its warps was keyed by none,
    lowered again at every call)."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs
    from dew.nn.kernels.templates import kept_lowerings

    def body(x_ref, o_ref):
        plgpu.warp_map(lambda warp: None)
        o_ref[...] = x_ref[...] + 1.0

    kernel = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((128, 128), jnp.float32))
    closed = jax.make_jaxpr(kernel)(jax.ShapeDtypeStruct((128, 128), jnp.float32))
    launch = next(eqn for eqn in programs.equations(closed.jaxpr) if eqn.primitive.name == "mpmd_map")
    _, portable = kept_lowerings.hooked_program(launch.params["jaxprs"][0])
    assert portable


@pytest.mark.parametrize("store, gpu", [pytest.param("scattered rows", "sm90", marks=lowers("sm90")),
                                        pytest.param("fenced rows", "sm90", marks=lowers("sm90")),
                                        pytest.param("transposed columns", "sm80", marks=lowers("sm80")),
                                        pytest.param("swizzled rows", "sm80", marks=lowers("sm80"))])
def test_a_kernel_body_storing_through_an_inlined_lane_level_copy_keeps_a_program_every_process_states(store,
                                                                                                    gpu):
    """A kernel's body storing its rows through an inlined lane-level body (`plgpu.inline_mgpu`: an expert's
    rows scattered to their tokens on an H100, `gathered.scattered_rows`; TMA's writes fenced before a
    thread's loads read them, a ring family's `visible`; a SYRK tile's columns drained transposed and a
    tile's swizzled rows stored on an A100, `syrk._swizzled_columns_out`, `stores.swizzled_rows_out`) has a
    program every process states, its body a form of its own type keyed by its fields, so a hooked launch
    holding it is kept; it lowers as before. Its body a function of its own (local to the store's call, or
    its module's), the launch was keyed by none, lowered again in every process."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs
    from dew.nn.kernels.templates import gathered, kept_lowerings, mosaic_sm90, stores, swizzling
    from dew.nn.kernels.templates.gemm import syrk

    def body(table_ref, o_ref, smem):
        if store == "scattered rows":
            gathered.scattered_rows(smem, stores.Scattered(o_ref, table_ref), 0, 0, 64, 0)
        elif store == "fenced rows":
            mosaic_sm90.WGMMA.visible(interpret=False)
            o_ref[...] = smem[...]
        elif store == "transposed columns":
            syrk._swizzled_columns_out(smem, o_ref, 0, 0, swizzle=128)
        else:
            stores.swizzled_rows_out(smem, o_ref, 0, 0, 64, 0, swizzle=128)

    out = jax.ShapeDtypeStruct((64, 64), jnp.bfloat16)
    staged = swizzling.swizzle_transforms(jnp.bfloat16, 128) if gpu == "sm80" else ()
    kernel = plgpu.kernel(body, out_type=out, scratch_types=[plgpu.SMEM((64, 64), jnp.bfloat16,
                                                                        transforms=staged)])
    table = jax.ShapeDtypeStruct((64,), jnp.int32)
    closed = jax.make_jaxpr(kernel)(table)
    launch = next(eqn for eqn in programs.equations(closed.jaxpr) if eqn.primitive in programs.NATIVE_KERNELS)
    body_jaxpr = launch.params["jaxprs"][0] if "jaxprs" in launch.params else launch.params["jaxpr"]
    _, portable = kept_lowerings.hooked_program(body_jaxpr)
    assert portable
    kc.lowered_for(kernel, (table,), gpu)


@COMPILES_ON_CPU
@pytest.mark.parametrize("level", [None, "4"], ids=["xlas-level", "a-runs-level"])
def test_a_deviceless_compile_meeting_a_product_no_run_tuned_is_untuned_by_xlas_payload(level, monkeypatch):
    """A program holding a product no device run has tuned (an odd-shaped bf16 GEMM), compiled without its
    GPU for that GPU to run (`compiling.for_devices`: every tuned choice required from the autotune cache) is
    refused as untuned (`compiling.Untuned`) by the payload XLA's NotFound carries
    (`compiling.AUTOTUNE_CACHE_REQUIRED`), whatever its message says: matched by what XLA's messages said,
    one dropped or reworded raised the compile's failure as any other. A program a pass collects over
    shapes (`collecting`) while compiles read the run's picks alone (`compiling.picks_read`, a validation
    warm beside a run's steps) meets it as a program to compile where it first runs: its result's shapes
    answered, nothing kept, the program named; outside it, the refusal raised (row 19705). A run that names
    its own autotune level reads the picks alike, at its level: it measured an untuned product (row 19753).
    Deviceless, the compile reads the picks alone already; on an attached GPU the picks read alone keep it
    from measuring, as tests/test_gpu_compile_ahead.py holds (row 19803)."""
    if level is not None:
        monkeypatch.setenv("XLA_FLAGS", f"{os.environ.get('XLA_FLAGS', '')} --xla_gpu_autotune_level={level}")
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew import algebra
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.options import collecting, owned_program
    from dew.nn.kernels.templates import compiling

    lhs = jax.ShapeDtypeStruct((1000, 1016), jnp.bfloat16)
    rhs = jax.ShapeDtypeStruct((1016, 1032), jnp.bfloat16)
    lowered = kc.lowered_for(lambda a, b: a @ b, (lhs, rhs), "sm90")
    with compiling.for_devices(), pytest.raises(compiling.Untuned):
        compiling.xla_compiled(lowered, None)
    program, mesh = owned_program(jnp.matmul), Mesh(compile_only_gpus("sm90", 1), ("x",))
    placed = [jax.ShapeDtypeStruct(shape.shape, shape.dtype, sharding=NamedSharding(mesh, PartitionSpec()))
              for shape in (lhs, rhs)]
    # XLA's own product, which the autotuner picks for, not a template's (`algebra.passes`).
    with (kc.compiling_for("sm90", mesh), compiling.for_devices(), algebra.passes(on=False),
          collecting() as collected):
        with compiling.picks_read() as deferred:
            product = program(*placed)
        assert (deferred, product.shape, collected.live) == ([program.called], (1000, 1032), {}), deferred
        with pytest.raises(compiling.Untuned):
            program(*placed)


def test_a_kernel_body_traced_within_a_manual_map_and_under_no_mesh_keeps_one_program():
    """One kernel's body traced within a map whose axes are manual (a step's `shard_map`, its literal typed
    under that mesh) and under no mesh (a lowering worker reading a carried literal) keeps one program
    (`kept_lowerings.hooked_program`, by its values' types but their placements, `terms.unplaced`): a body
    runs on each device whatever mesh its values' types name. Keyed by them, a worker named a fused
    epilogue's kernel apart from its parent's, which lowered it again."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.algebra import terms
    from dew.nn import programs
    from dew.nn.kernels.templates import kept_lowerings

    def body(x_ref, o_ref):
        o_ref[...] = x_ref[...] + 1.0

    operand = jax.ShapeDtypeStruct((64, 128), jnp.float32)
    kernel = plgpu.kernel(body, out_type=operand)
    spec = jax.sharding.PartitionSpec()
    mapped = jax.shard_map(kernel, mesh=kc._device("sm90"), in_specs=spec, out_specs=spec, check_vma=False)

    def traced(function):
        closed = jax.make_jaxpr(function)(operand)
        native = programs.NATIVE_KERNELS
        (launch,) = [eqn for eqn in programs.equations(closed.jaxpr) if eqn.primitive in native]
        return launch.params["jaxprs"][0] if "jaxprs" in launch.params else launch.params["jaxpr"]

    alone, within = traced(kernel), traced(mapped)
    # Keyed apart where their values' placements are stated, as every other structural key states them.
    assert terms.parameter_key(alone) != terms.parameter_key(within)
    (first, portable), (second, also) = map(kept_lowerings.hooked_program, (alone, within))
    assert portable and also and first == second, (first, second)


def test_a_kernel_body_splitting_its_tiles_runs_keeps_a_program_every_process_states_by_its_runs():
    """A kernel's body splitting a tile's registers into its interleaved runs (`inline_forms.split_groups`: a
    gated product's gate and up columns) has a program every process states, by its runs: each grouped
    matmul whose epilogue so split its tile was keyed by none, lowered again at every call (a delta-rule
    model's gated MLP lowered 4 times in one compile, twice more in the next)."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs
    from dew.nn.kernels.templates import inline_forms, kept_lowerings

    def program(group: int) -> tuple[str, bool]:
        def body(x_ref, o_ref):
            tile = plgpu.layout_cast(x_ref[...], plgpu.Layout.WGMMA)
            first, second = inline_forms.split_groups(tile, group, plgpu.Layout.WGMMA)
            o_ref[...] = first + second

        kernel = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((64, 64), jnp.float32))
        closed = jax.make_jaxpr(kernel)(jax.ShapeDtypeStruct((64, 128), jnp.float32))
        launch = next(eqn for eqn in programs.equations(closed.jaxpr) if eqn.primitive.name == "mpmd_map")
        return kept_lowerings.hooked_program(launch.params["jaxprs"][0])

    (eights, portable), (sixteens, also) = program(8), program(16)
    assert portable and also and eights != sixteens, (eights, sixteens)


def test_a_kernel_body_inlining_a_closure_of_dews_keeps_a_program_every_process_states_by_its_values():
    """A kernel's body inlining a function of Dew's that closes over its values (an accumulator's rows
    shifted within their groups, `Issuer.row_shifted`, over its period) has a program every process states,
    by those values: a function keyed by its name alone was kept by none, every hooked kernel holding one
    lowered again at every call."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs
    from dew.nn.kernels.templates import bundles, kept_lowerings

    family = bundles.of("sm90", jnp.bfloat16)

    def program(period: int) -> tuple[str, bool]:
        def body(x_ref, o_ref):
            tile = plgpu.layout_cast(x_ref[...], family.layout)
            o_ref[...] = family.row_shifted(tile, 1, period=period, interpret=False)

        kernel = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((64, 64), jnp.float32))
        closed = jax.make_jaxpr(kernel)(jax.ShapeDtypeStruct((64, 64), jnp.float32))
        launch = next(eqn for eqn in programs.equations(closed.jaxpr) if eqn.primitive.name == "mpmd_map")
        return kept_lowerings.hooked_program(launch.params["jaxprs"][0])

    (twos, portable), (fours, also) = program(2), program(4)
    assert portable and also and twos != fours, (twos, fours)


def _users_inline(ctx, tile):
    """A user's own inline body, its code in no module of Dew's, reaching a helper of Dew's."""
    from dew.nn.kernels.templates import inline_forms

    return inline_forms.TF32_PRODUCT(ctx, tile, tile)


class _UsersPartial(functools.partial):
    """A user's own partial, its call its own: a wrapper of a function of Dew's whose code is the user's."""

    def __call__(self, *args, **kwargs):
        return super().__call__(*args, **kwargs)


@pytest.mark.parametrize("held", ["directly", "by a partial", "in a list", "in a mapping",
                                  "by a user's partial"])
def test_a_kernel_body_inlining_a_users_own_function_keeps_its_program_local(held):
    """A kernel's body inlining a user's own function, which reaches a helper of Dew's, held directly, by a
    partial, or in a list or a mapping a partial of Dew's takes, is a program no other process states: its
    code is the user's, which neither Dew's digest nor a library's release states, so its name and the
    values it holds would name one program for two of its bodies (an edit of it between runs read the other
    body's lowering)."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs
    from dew.nn.kernels.templates import bundles, inline_forms, kept_lowerings

    family = bundles.of("sm90", jnp.bfloat16)
    typed = plgpu.ShapeDtypeStruct((64, 64), jnp.dtype(jnp.float32), layout=family.layout)
    reaching = {"directly": _users_inline, "by a partial": functools.partial(_users_inline),
                "in a list": functools.partial(inline_forms.TF32_PRODUCT, [_users_inline]),
                "in a mapping": functools.partial(inline_forms.TF32_PRODUCT, {"held": _users_inline}),
                "by a user's partial": _UsersPartial(inline_forms.TF32_PRODUCT)}[held]

    def body(x_ref, o_ref):
        tile = plgpu.layout_cast(x_ref[...], family.layout)
        inlined = plgpu.inline_mgpu(arg_types=(family.layout,), return_type=typed)
        o_ref[...] = inlined(inline_forms.RegisterForm(reaching))(tile)

    kernel = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((64, 64), jnp.float32))
    closed = jax.make_jaxpr(kernel)(jax.ShapeDtypeStruct((64, 64), jnp.float32))
    launch = next(eqn for eqn in programs.equations(closed.jaxpr) if eqn.primitive.name == "mpmd_map")
    _, portable = kept_lowerings.hooked_program(launch.params["jaxprs"][0])
    assert not portable


def test_a_kernel_body_holding_a_custom_derivative_keeps_a_program_every_process_states():
    """A kernel's body holding a function of a custom derivative (`jnp.logaddexp`'s, a gated delta rule's
    softplus gate in a grouped matmul's epilogue) has a program every process states: its derivative's rule
    is none of what its lowering reads, where its closure kept the kernel's lowering keyed by none."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs
    from dew.nn.kernels.templates import kept_lowerings

    def body(x_ref, o_ref):
        o_ref[...] = jnp.logaddexp(x_ref[...], 0.0)

    kernel = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((128, 128), jnp.float32))
    closed = jax.make_jaxpr(kernel)(jax.ShapeDtypeStruct((128, 128), jnp.float32))
    launch = next(eqn for eqn in programs.equations(closed.jaxpr) if eqn.primitive.name == "mpmd_map")
    _, portable = kept_lowerings.hooked_program(launch.params["jaxprs"][0])
    assert portable


@pytest.mark.parametrize("choice", ["chosen", "none"])
def test_a_kernel_body_holding_a_linear_map_keeps_a_program_every_process_states(choice):
    """A kernel's body holding a linear map (`generation.linear_map`, a block-scaled decode in a prologue),
    traced within a block choosing a kernel (`generation.chosen`) or none, has a program every process
    states: the trace context the map holds for its transposition (`_cache.carried`) is plain data, each
    state by its name."""
    import contextlib

    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import kept_lowerings

    def body(x_ref, o_ref):
        o_ref[...] = generation.linear_map(lambda scale, moving: moving * scale,
                                           lambda scale, cotangent: cotangent * scale, 2.0, x_ref[...])

    kernel = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((128, 128), jnp.float32))
    with generation.chosen(grouped_matmul="xla") if choice == "chosen" else contextlib.nullcontext():
        closed = jax.make_jaxpr(kernel)(jax.ShapeDtypeStruct((128, 128), jnp.float32))
    launch = next(eqn for eqn in programs.equations(closed.jaxpr) if eqn.primitive.name == "mpmd_map")
    _, portable = kept_lowerings.hooked_program(launch.params["jaxprs"][0])
    assert portable


def test_kernel_bodies_whose_linear_maps_differ_in_a_keyword_default_alone_key_apart():
    """Two kernels' bodies each holding a linear map (`generation.linear_map`) whose functions differ from
    the other's in a keyword default alone (`lambda residuals, x, *, scale=gain: x * scale` and its pullback
    alike, at two gains, neither closing over it): each a program every process states, and the two keyed
    apart, as they compute apart."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import kept_lowerings

    def keyed(gain: float) -> tuple[str, bool]:
        def body(x_ref, o_ref):
            o_ref[...] = generation.linear_map(lambda residuals, x, *, scale=gain: x * scale,
                                               lambda residuals, cotangent, *, scale=gain: cotangent * scale,
                                               (), x_ref[...])

        kernel = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((128, 128), jnp.float32))
        closed = jax.make_jaxpr(kernel)(jax.ShapeDtypeStruct((128, 128), jnp.float32))
        launch = next(eqn for eqn in programs.equations(closed.jaxpr) if eqn.primitive.name == "mpmd_map")
        return kept_lowerings.hooked_program(launch.params["jaxprs"][0])

    (doubled, portable), (tripled, also) = keyed(2.0), keyed(3.0)
    assert portable and also and doubled != tripled


def test_a_kernel_body_marking_a_roles_own_rare_decision_keeps_a_program_every_process_states():
    """A kernel's body marking a decision one role makes alone at a step (`after_walk.stepwise`, its mark a
    subclass of a rare verdict's, `Stepwise` of `derivative_kinds.Rare`) has a program every process
    states, its mark's class its own in it: apart from the same body marking a rare verdict
    (`after_walk.rare`), where the exact type its key admitted refused the subclass and kept every such
    kernel's lowering by none (row 17564)."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs
    from dew.nn.kernels.templates import after_walk, kept_lowerings

    def stated(mark) -> tuple[str, bool]:
        def body(x_ref, o_ref):
            o_ref[...] = jnp.where(mark(x_ref[0, 0] > 0), x_ref[...], 0.0)

        kernel = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((128, 128), jnp.float32))
        closed = jax.make_jaxpr(kernel)(jax.ShapeDtypeStruct((128, 128), jnp.float32))
        launch = next(eqn for eqn in programs.equations(closed.jaxpr) if eqn.primitive.name == "mpmd_map")
        return kept_lowerings.hooked_program(launch.params["jaxprs"][0])

    (stepwise, stated_stepwise), (rare, stated_rare) = stated(after_walk.stepwise), stated(after_walk.rare)
    assert stated_stepwise and stated_rare and stepwise != rare


@COMPILES_ON_CPU
def test_a_kernel_named_again_under_other_choices_and_recordings_reads_the_first_lowering():
    """A launch's kernel named first while a compile-only GPU certifies it for its binaries alone and a
    certification's capture, a routes block and a weighing record its trace (`refusals.certifying`,
    `compiling.kernels_read`, `tuning.seen`, `generation.routes`, `grouped_matmul.weighed`) under one route
    choice, then again on no
    certifying device, recording nothing, under another choosing an unrelated site's kernel, within the
    rewritten program's lowering (`generation.chosen`, `fusion.LOWERED_AS_REWRITTEN`: each picks the device,
    launches or configs its name holds, or records them, and changes no launch's body) keeps one name, so the
    second program reads the lowering the first made (a grouped matmul a test certified on a compile-only
    GPU named its kernel from a second context to every later program in its process, which then lowered it
    unkeyed)."""
    import contextlib

    from dew import _records
    from dew.algebra import fusion
    from dew.nn.kernels import generation, grouped_matmul, tuning
    from dew.nn.kernels.templates import compiling

    @contextlib.contextmanager
    def recorded():
        with (generation.chosen(grouped_matmul="mosaic"),
              refusals.certifying(kc.compile_only_gpus("sm90")[0]), compiling.kernels_read(), tuning.seen(),
              generation.routes(), grouped_matmul.weighed()):
            yield

    @contextlib.contextmanager
    def rewritten_choosing_another():
        with (generation.chosen(grouped_matmul="mosaic", layer_scan="scanned"),
              _records.scoped(fusion.LOWERED_AS_REWRITTEN, value=True)):
            yield

    first, second = _lowered_twice(recorded(), rewritten_choosing_another())
    assert "miss" in first and second and set(second) == {"hit"}, (first, second)


def test_a_spill_in_a_listing_is_read_to_the_role_whose_code_it_stands_in():
    """A kernel's SASS whose spills follow a producer's drop and its consumers' raise names both roles, by the
    moves' kinds or by the counts its schedule states; a move to a count it states none of names none."""
    spilled = ("/*0000*/ USETMAXREG.DEALLOC 0x28 ;\n/*0010*/ STL [R2], R4 ;\n"
               "/*0020*/ USETMAXREG.TRY_ALLOC 0xe8 ;\n/*0030*/ LDL R6, [R2] ;")
    assert sass.spilled_roles(spilled) == (sass.CONSUMERS, sass.PRODUCER)
    assert sass.reconfigured(spilled) == (40, 232)
    # A schedule moving its lowered warpgroup up past the entry share (an issuer's 152) and a raised role
    # below it (a dQ reader's 72): each move named by its count's role, whichever way it goes, one moving to
    # a count its schedule states none of unread.
    moves = {0x98: frozenset({sass.PRODUCER}), 0x48: frozenset({sass.CONSUMERS}),
             0x80: frozenset({sass.CONSUMERS})}
    issuer = ("/*0000*/ USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x98 ;\n/*0010*/ STL [R2], R4 ;\n"
              "/*0020*/ USETMAXREG.DEALLOC 0x48 ;\n/*0030*/ FFMA R0, R1, R2, R3 ;\n"
              "/*0040*/ USETMAXREG.TRY_ALLOC 0x80 ;\n")
    assert sass.spilled_roles(issuer, moves) == (sass.PRODUCER,)
    assert sass.reconfigured(issuer, moves) == (152, 128)
    assert sass.spilled_roles(issuer.replace("0x98", "0x90"), moves) is None


def test_a_listings_faults_are_each_found_and_a_sound_loop_has_none():
    """A listing holding an elect waterfall over an R2UR, a product written to no register, and a loop writing
    a pending product's operand states the three; one whose loop waits its product states none, and a tensor
    memory load is read as one."""
    assert sass.uses_tmem("/*0000*/ LDTM.16dp256bit.x4 R4, [UR4] ;")
    assert not sass.uses_tmem("/*0000*/ FFMA R0, R1, R2, R3 ;")
    faulty = (".L_loop:\n/*0000*/ R2UR UR4, R2 ;\n/*0010*/ BRA.U.ANY `(.L_loop)` ;\n.L_mma:\n"
              "/*0020*/ HGMMA.64x64x16.F32.BF16 RZ, R4, desc[UR4] gsb0 ;\n/*0030*/ MOV R5, R0 ;\n"
              "/*0040*/ BRA `(.L_mma)` ;")
    assert len(sass.sass_findings_of(faulty)) == 3
    retired = (".L_mma:\n/*0000*/ HGMMA.64x64x16.F32.BF16 R8, R4, desc[UR4] gsb0 ;\n"
               "/*0010*/ WARPGROUP.DEPBAR.LE SB0, 0x0 ;\n/*0020*/ BRA `(.L_mma)` ;")
    assert sass.sass_findings_of(retired) == ()
