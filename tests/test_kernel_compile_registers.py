"""The compile gate's reading of ptxas's notes: a kernel whose assembly ptxas notes a performance loss of
fails it."""


import dataclasses

import compile_evidence
import jax
import jax.numpy as jnp
import kernel_compile as kc
import pytest
from fla_gdn_support import KernelCase
from generation_support import COMPILES_ON_CPU, lowers

from dew.nn.kernels.templates import assembled, report, sass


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
        assert assembled.kernel_of(name) == parts and assembled.launch_name(*parts) == name

    clean = assembled.Binary("attention_forward", tag, 64, 0, "triton", shared=16384, uses_tmem=False)
    binaries = [clean, dataclasses.replace(clean, registers=96, frame=24, index="1"),
                dataclasses.replace(clean, kernel="attention_forward__1", registers=48, shared=8192),
                dataclasses.replace(clean, kernel="tmem_triton", uses_tmem=True),
                dataclasses.replace(clean, kernel="undecoded_triton", uses_tmem=None)]
    seen = {assembled.launch_name(r.kernel, r.launch, r.index):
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

    estimate = {clean.traced: "Resources(smem_scratch_bytes=1024, tmem_scratch_cols=0, "
                               "tmem_collective_scratch_cols=0)"}
    missing = {r.kind: r for r in kc.reports(estimate, [clean])}
    assert "binary" in missing["mosaic_gpu"].unread and not missing["triton"].unread
    mosaic = assembled.Binary(clean.kernel, tag, 64, 0, "mosaic_gpu", shared=1024)
    both = {r.kind: dataclasses.asdict(r) for r in kc.reports(estimate, [clean, mosaic])}
    both["mosaic_gpu"].update(registers=64, spilled=0, decreased=40, cap=255)
    model = {"shared": 1024, "producer": 40, "moves": True}
    plans = [model]
    mixed = {**record, "kernels": [both["mosaic_gpu"], both["triton"]],
             "models": {clean.kernel: model}, "stated_models": {clean.traced: plans}}
    assert not kc.mosaic_failures([mixed])
    plans.insert(0, {"shared": 1024, "producer": 32})
    assert len(kc.mosaic_failures([mixed])) == 1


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
    assert report.spilled([original, moved]) == {"cell": (sass.CONSUMERS, sass.PRODUCER)}


@COMPILES_ON_CPU
def test_a_cold_mosaic_program_is_assembled_once_by_each_toolchain(monkeypatch):
    """Force a cold build. Compare the executable's own report to an independent verbose assembly."""
    native, = kc.cuda_builds()
    paths = []
    assemble = kc._ptxas_cubin

    def counted(ptx, generation, relocatable, ptxas):
        paths.append(ptxas)
        return assemble(ptx, generation, relocatable, ptxas)

    monkeypatch.setattr(kc, "_ptxas_cubin", counted)
    monkeypatch.setattr(compile_evidence, "read", lambda _: None)
    monkeypatch.setattr(compile_evidence, "write", lambda *_: None)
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
    monkeypatch.setenv("JAX_MOSAIC_GPU_PTXAS_EXTRA_FLAGS", "-O0")
    assert not losses(lost)


@lowers("sm80")
def test_compile_mosaic_kernels_reports_both_xla_uniquified_triton_cubins():
    """Row 7263: two Pallas-Triton calls sharing one launch-tagged kernel name with distinct shapes force
    XLA to emit a uniquified second cubin (`__1`); `compile_mosaic_kernels` reports both distinct cubins
    with zero unread fields and zero spills."""
    from dew.nn.kernels import generation

    def program(a, b):
        def call(x):
            return kc.triton_kernel(lambda row: row + 1.0, x, "probe__l0123456789")(x)
        return call(a), call(b)

    a = jax.ShapeDtypeStruct((128,), jnp.float32)
    b = jax.ShapeDtypeStruct((256,), jnp.float32)
    with generation.assumed("sm80"):
        found = kc.compile_mosaic_kernels([KernelCase("uniquified", lambda: (program, (a, b)))], "sm80")
    kernels = [k for k in found[0]["kernels"] if k["kind"] == "triton"]
    assert len(kernels) == 2, kernels
    assert {k["index"] for k in kernels} == {None, "1"}, kernels
    assert all(k["kernel"] == "probe" and k["launch"] == "0123456789" for k in kernels), kernels
    assert all(not k["unread"] for k in kernels), kernels
    assert kc.mosaic_failures(found) == []
    # Certification must retain both binaries too. One clean sibling cannot clear another's spill.
    lowered = kc.lowered_for(program, (a, b), "sm80")
    certified, _, _ = report._assembled_launch(lowered, generation.compile_only_gpus("sm80")[0])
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
    assert [assembled.kernel_of(call.name)[0] for call in kernel_calls(lowered)] == ["inner", "outer"]
    assert [binary.kernel for binary in _cloned(lowered)] == ["outer", "inner"]


@lowers("sm90")
def test_a_shared_kernel_name_preserves_both_compilers_binaries(tmp_path):
    from dew.nn.kernels import tuning
    from dew.nn.kernels.generation import compile_only_gpus

    shape = jax.ShapeDtypeStruct((128, 128), jnp.float32)
    name = "probe__l0123456789"
    copy = kc.staged_copy(shape.shape, shape.dtype, name=name)
    add = kc.triton_kernel(lambda row: row + 1.0, shape, name)
    lowered = kc.lowered_for(lambda x: copy(add(x)), (shape,), "sm90")
    device = compile_only_gpus("sm90")[0]
    certified, _, _ = report._assembled_launch(lowered, device)
    for entries in ([binary for _, binary in certified.values()], _cloned(lowered)):
        assert {(entry.kind, entry.kernel, entry.launch) for entry in entries} == {
            ("triton", "probe", "0123456789"), ("mosaic_gpu", "probe", "0123456789")}

    def blocked(*_):
        raise jax.errors.JaxRuntimeError("Shared memory size limit exceeded: requested 262144")

    with tuning.verdicts_kept_in(str(tmp_path)), report.compiling_alone(blocked):
        refused, _, _ = report._assembled_launch(lowered, device)
    other = kc._Rebuilt("cuda13", "sm90")
    judged = [entry for _, entry in other(refused).values()]
    assert {entry.kind for entry in judged} == {"mosaic_gpu", "triton"}
    assert all(entry.refused and entry.blocked == 262144 for entry in judged)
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
    raw = assembled.binaries(exe)
    assert {b.kind for b in raw} == {"mosaic_gpu", "triton"} and all(b.uses_tmem is None for b in raw)
    decoded = assembled.binaries(exe, decoded=True)
    assert any(b.uses_tmem is True and b.kind == "mosaic_gpu" for b in decoded)
    triton = [b for b in decoded if b.kind == "triton"]
    assert triton and all(b.uses_tmem is False for b in triton)
