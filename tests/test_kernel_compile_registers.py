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

from dew.nn.kernels.templates import assembled


def _assembled_record(kernel: str, read) -> dict:
    """A compile record of one spill-free H100 kernel as ptxas `read` it."""
    return {"name": kernel, "generation": "sm90", "limit": 232448, "tmem_limit": 0,
            "kernels": [{"kernel": kernel, "shared": 1024, "tmem": 0, "registers": read.registers,
                         "spilled": read.spilled, "losses": read.losses, "unread": []}]}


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

    assert assembled.kernel_of("probe") == ("probe", None, None)
    assert assembled.kernel_of("probe__l0123456789") == ("probe", "0123456789", None)
    assert assembled.kernel_of("probe__l0123456789__1") == ("probe", "0123456789", "1")
    assert assembled.kernel_of("probe__1__l0123456789") == ("probe__1", "0123456789", None)
    for name in ("probe", "probe__l0123456789", "probe__l0123456789__1", "probe__1__l0123456789"):
        assert assembled.launch_name(*assembled.kernel_of(name)) == name

    clean = assembled.Binary("attention_forward", "0123456789", 64, 0, "triton",
                          shared=16384, sass=(), uses_tmem=False)
    uniquified_spill = assembled.Binary("attention_forward", "0123456789", 96, 24, "triton",
                                     shared=16384, sass=(), uses_tmem=False, index="1")
    distinct_stem = assembled.Binary("attention_forward__1", "0123456789", 48, 0, "triton",
                                  shared=8192, sass=(), uses_tmem=False)
    tmem_using = assembled.Binary("tmem_triton", "0123456789", 64, 0, "triton",
                               shared=16384, sass=(), uses_tmem=True)
    undecoded = assembled.Binary("undecoded_triton", "0123456789", 64, 0, "triton",
                              shared=16384, sass=(), uses_tmem=None)

    found = [kc.inherited(dataclasses.asdict(r), {}, "sm80")
             for r in kc.reports({}, [clean, uniquified_spill, distinct_stem, tmem_using, undecoded], {})]
    by_key = {assembled.launch_name(item["kernel"], item["launch"], item["index"]): item for item in found}
    assert len(by_key) == 5, by_key
    clean_item = by_key["attention_forward__l0123456789"]
    assert clean_item["unread"] == ()
    assert clean_item["shared"] == 16384
    assert clean_item["tmem"] == 0
    assert clean_item["registers"] == 64
    assert clean_item["spilled"] == 0

    clean_rec = {"name": "decode", "limit": 166912, "tmem_limit": 0, "kernels": [clean_item]}
    assert kc.mosaic_failures([clean_rec]) == []

    spill_rec = {"name": "decode", "limit": 166912, "tmem_limit": 0,
                 "kernels": [clean_item, by_key["attention_forward__l0123456789__1"]]}
    failures = kc.mosaic_failures([spill_rec])
    assert len(failures) == 1 and "24 bytes spilled" in failures[0], failures

    for key in ("tmem_triton__l0123456789", "undecoded_triton__l0123456789"):
        assert "tensor memory columns" in by_key[key]["unread"], by_key[key]
        assert by_key[key]["tmem"] is None
        tmem_rec = {"name": "decode", "limit": 166912, "tmem_limit": 512, "kernels": [by_key[key]]}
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
                 "stated_models": {"attention_forward__l0123456789": {"shared": 1024, "producer": 40,
                                                                       "moves": True}}}
    assert kc.mosaic_failures([mixed_rec]) == []


@lowers("sm80")
def test_compile_mosaic_kernels_reports_both_xla_uniquified_triton_cubins():
    """Row 7263: two Pallas-Triton calls sharing one launch-tagged kernel name with distinct shapes force
    XLA to emit a uniquified second cubin (`__1`); `compile_mosaic_kernels` reports both distinct cubins
    with zero unread fields and zero spills."""
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    from dew.nn.kernels import generation

    def add_one(x_ref, o_ref):
        o_ref[...] = x_ref[...] + 1.0

    def program(a, b):
        def call(x):
            return pl.pallas_call(add_one, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
                                  name="probe__l0123456789")(x)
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


@lowers("sm100")
def test_report_binaries_distinguishes_sm100_tmem_mosaic_cubins_from_non_tmem_triton_cubins():
    """Row 7263: `assembled.binaries(..., decoded=True)` sets `uses_tmem=True` on an sm100 Mosaic GPU TMEM
    cubin (tcgen05's persistent walk, its accumulators in tensor memory), `uses_tmem=False` on an sm100
    Triton cubin that allocates no TMEM (an fp32 row doubled, named as a template launch), and
    `uses_tmem=None` when `decoded=False`; each the least kernel of its kind, where an attention forward
    and an fp32 decode's four Triton kernels took 122 s (row 12717; the decode alone 66 s, FS-12717-TRITON1;
    these two 21 s, FS-12717-TMEM3)."""

    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton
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

    def doubled(x_ref, o_ref):
        o_ref[...] = x_ref[...] * 2

    row = jax.ShapeDtypeStruct((1024,), jnp.float32)
    with generation.assumed("sm100"):
        # Named as a template launch is (`assembled.LAUNCH_SUFFIX`): `binaries` reads a Triton launch's
        # cubin by its name.
        doubling = pl.pallas_call(doubled, out_shape=row, compiler_params=pltriton.CompilerParams(),
                                  name="doubled__l0123456789")
        exe_t = kc.lowered_for(doubling, (row,), "sm100").compile()
    triton_decoded = [b for b in assembled.binaries(exe_t, decoded=True) if b.kind == "triton"]
    triton_raw = [b for b in assembled.binaries(exe_t, decoded=False) if b.kind == "triton"]
    assert triton_decoded and all(b.uses_tmem is False for b in triton_decoded), triton_decoded
    assert triton_raw and all(b.uses_tmem is None for b in triton_raw), triton_raw


def _run(name: str, spilled: int = 0, **fields) -> dict:
    """A compile record of one H100 kernel ptxas assembled spilling `spilled` bytes at its launch's register
    cap, its PTX dumped here."""
    record = _assembled_record("k", kc.Assembled(160, spilled, ()))
    kernel = {**record["kernels"][0], "dumped": True, "cap": 168}
    return {**record, "name": name, "kernels": [kernel], **fields}
