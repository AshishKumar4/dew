"""The compile gate's reading of ptxas's notes: a kernel whose assembly ptxas notes a performance loss of
fails it."""


import dataclasses
import functools

import jax
import jax.numpy as jnp
import kernel_compile as kc
import pytest
from fla_gdn_support import KernelCase
from generation_support import lowers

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
    """Row 7263: when a public route compiled through `compile_mosaic_kernels` falls back to a
    Pallas-Triton template launch, `reports` + `inherited` + `mosaic_failures` read its cubin's shared
    bytes, registers and stack frame (zero unread, tmem 0 when `uses_tmem is False`), refuse spills,
    preserve XLA-uniquified Triton cubins losslessly apart from independent stems and Mosaic inventories,
    and mark TMEM unread when `uses_tmem` is True or None."""

    for name, parts in (("probe", ("probe", None, None)),
                        ("probe__l0123456789", ("probe", "0123456789", None)),
                        ("probe__l0123456789__1", ("probe", "0123456789", "1")),
                        ("probe__1__l0123456789", ("probe__1", "0123456789", None))):
        assert assembled.kernel_of(name) == parts and assembled.launch_name(*parts) == name

    clean = assembled.Binary("attention_forward", "0123456789", 64, 0, "triton",
                             shared=16384, sass=(), uses_tmem=False)
    uniquified_spill = dataclasses.replace(clean, registers=96, frame=24, index="1")
    distinct_stem = dataclasses.replace(clean, kernel="attention_forward__1", registers=48, shared=8192)
    tmem_using = dataclasses.replace(clean, kernel="tmem_triton", uses_tmem=True)
    undecoded = dataclasses.replace(clean, kernel="undecoded_triton", uses_tmem=None)

    found = [kc.inherited(dataclasses.asdict(r), {}, "sm80")
             for r in kc.reports({}, [clean, uniquified_spill, distinct_stem, tmem_using, undecoded], {})]
    by_key = {assembled.launch_name(item["kernel"], item["launch"], item["index"]): item for item in found}
    assert len(by_key) == 5, by_key
    clean_item = by_key["attention_forward__l0123456789"]
    assert (clean_item["unread"], clean_item["shared"], clean_item["tmem"], clean_item["registers"],
            clean_item["spilled"]) == ((), 16384, 0, 64, 0)

    clean_rec = {"name": "decode", "limit": 166912, "tmem_limit": 0, "kernels": [clean_item]}
    assert kc.mosaic_failures([clean_rec]) == []

    spill_rec = {**clean_rec, "kernels": [clean_item, by_key["attention_forward__l0123456789__1"]]}
    failures = kc.mosaic_failures([spill_rec])
    assert len(failures) == 1 and "24 bytes spilled" in failures[0], failures

    for key in ("tmem_triton__l0123456789", "undecoded_triton__l0123456789"):
        assert "tensor memory columns" in by_key[key]["unread"], by_key[key]
        assert by_key[key]["tmem"] is None
        tmem_rec = {**clean_rec, "tmem_limit": 512, "kernels": [by_key[key]]}
        assert kc.mosaic_failures([tmem_rec]), key

    # Mosaic estimates join only Mosaic binaries: a same-named Triton binary never masks a missing Mosaic
    # binary and never collides with a same-named Mosaic binary.
    mosaic_est = {
        "attention_forward__l0123456789": (
            "Resources(smem_scratch_bytes=1024, tmem_scratch_cols=0, tmem_collective_scratch_cols=0)"
        )
    }
    mixed = kc.reports(mosaic_est, [clean], {})
    assert len(mixed) == 2, mixed
    assert any(r.kind == "mosaic_gpu" and "binary" in r.unread for r in mixed), mixed
    assert any(r.kind == "triton" and not r.unread for r in mixed), mixed
    mosaic_bin = assembled.Binary("attention_forward", "0123456789", 64, 0, "mosaic_gpu", shared=1024,
                                  sass=())
    both = kc.reports(mosaic_est, [clean, mosaic_bin], {})
    assert {r.kind for r in both} == {"mosaic_gpu", "triton"}, both
    # A Mosaic model with a moving producer applies only to the Mosaic kernel, not its clean Triton sibling.
    mosaic_item = {**dataclasses.asdict(next(r for r in both if r.kind == "mosaic_gpu")),
                   "registers": 64, "spilled": 0, "decreased": 40, "cap": 255}
    triton_item = dataclasses.asdict(next(r for r in both if r.kind == "triton"))
    mixed_rec = {"name": "decode", "limit": 166912, "tmem_limit": 0,
                 "kernels": [mosaic_item, triton_item],
                 "models": {"attention_forward": {"shared": 1024, "producer": 40, "moves": True}},
                 "stated_models": {"attention_forward__l0123456789": [{"shared": 1024, "producer": 40,
                                                                       "moves": True}]}}
    assert kc.mosaic_failures([mixed_rec]) == []
    mixed_rec["stated_models"]["attention_forward__l0123456789"].insert(0, {"shared": 1024, "producer": 32})
    assert len(kc.mosaic_failures([mixed_rec])) == 1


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
    """Row 7263: `assembled.binaries(..., decoded=True)` sets `uses_tmem=True` on an sm100 Mosaic GPU TMEM
    cubin (tcgen05's persistent walk, its accumulators in tensor memory), `uses_tmem=False` on an sm100
    Triton cubin that allocates no TMEM (an fp32 row doubled, named as a template launch), and
    `uses_tmem=None` when `decoded=False`; each the least kernel of its kind, where an attention forward
    and an fp32 decode's four Triton kernels measured far slower (row 12717)."""

    import numpy as np
    from test_mosaic_toolkit import _persisted_operands, _persisted_products

    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import mosaic_sm100

    family = mosaic_sm100.RINGS
    operands = tuple(jax.ShapeDtypeStruct(np.shape(each), each.dtype)
                     for each in _persisted_operands(family.rows))
    with generation.assumed("sm100"):
        exe_m = kc.lowered_for(functools.partial(_persisted_products, family=family, interpret=False),
                               operands, "sm100").compile()
    mosaic_decoded = [b for b in assembled.binaries(exe_m, decoded=True) if b.kind == "mosaic_gpu"]
    mosaic_raw = [b for b in assembled.binaries(exe_m, decoded=False) if b.kind == "mosaic_gpu"]
    assert mosaic_decoded and any(b.uses_tmem is True for b in mosaic_decoded), mosaic_decoded
    assert mosaic_raw and all(b.uses_tmem is None for b in mosaic_raw), mosaic_raw

    row = jax.ShapeDtypeStruct((1024,), jnp.float32)
    with generation.assumed("sm100"):
        doubling = kc.triton_kernel(lambda x: x * 2, row, "doubled__l0123456789")
        exe_t = kc.lowered_for(doubling, (row,), "sm100").compile()
    triton_decoded = [b for b in assembled.binaries(exe_t, decoded=True) if b.kind == "triton"]
    triton_raw = [b for b in assembled.binaries(exe_t, decoded=False) if b.kind == "triton"]
    assert triton_decoded and all(b.uses_tmem is False for b in triton_decoded), triton_decoded
    assert triton_raw and all(b.uses_tmem is None for b in triton_raw), triton_raw
