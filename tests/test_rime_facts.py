"""Stage 2a verification: unified Rust `rime-facts` TargetCatalog, provenance reconciliation,
zero-JAX import path, native Work/Chain/Rates/pricing engine, and persistence seams."""

from __future__ import annotations

import dataclasses
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from process_support import fresh

from dew import _stated
from dew._rime import facts, op_work
from dew.algebra import cost as algebra_cost, terms
from dew.nn.kernels import generation, targets, tuning

_ZERO_JAX_LOAD = """
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "tools"))
sys.path.insert(0, str(root / "src"))
from reference_source import loaded

source = root / "src" / "dew"
loaded("dew._rime", source / "_rime/__init__.py")
loaded("dew._rime.facts", source / "_rime/facts.py")
targets_mod = loaded("dew.nn.kernels.targets", source / "nn/kernels/targets.py")

b300 = targets_mod.TARGETS["sm103"]
print(json.dumps({
    "jax_loaded": "jax" in sys.modules or "jaxlib" in sys.modules,
    "b300_clock_hz": b300.clock_hz,
    "b300_sms": b300.multiprocessors,
    "b300_smem": b300.shared_limit,
    "b300_threads": b300.multiprocessor.resident_threads,
}))
"""


def test_facts_and_targets_load_without_jax(tmp_path) -> None:
    """Loading `_rime`, `dew._rime.facts`, and `dew.nn.kernels.targets` directly never imports `jax`
    or `jaxlib`."""
    repo_root = Path(__file__).resolve().parents[1]
    out = fresh(_ZERO_JAX_LOAD, str(repo_root), platforms="cpu", cache_dir=tmp_path / "xla")
    assert not out["jax_loaded"], out
    assert out["b300_clock_hz"] == 2_032_000_000.0
    assert out["b300_sms"] == 148
    assert out["b300_smem"] == 227 * 1024
    assert out["b300_threads"] == 2048


def test_target_catalog_strict_legality_and_nvgpu_lean_reconciliation() -> None:
    """TargetCatalog holds target-qualified native facts (HGX B300 2032 MHz, portable cluster limit 8),
    rejects unknown future SM generations without consumer fallback, and flags borrowed/nonportable rows
    when reconciling `nvgpu-lean` JSON without overwriting native legality."""
    assert targets.capability("sm87") == (8, 7)
    assert targets.capability("sm90") == (9, 0)
    assert targets.capability("sm90a") == (9, 0)
    assert targets.capability("sm103a") == (10, 3)
    assert targets.architecture("sm87") is not None
    assert targets.architecture("sm110") is not None
    assert targets.architecture("sm121") is not None
    for unknown in ("sm91", "sm109", "sm150", "sm200"):
        assert targets.architecture(unknown) is None, unknown

    b300 = targets.TARGETS["sm103"]
    assert b300.clock_hz == 2_032_000_000.0
    assert b300.multiprocessors == 148
    assert b300.memory_bandwidth == 7_672_320_000_000.0
    assert b300.memory == 287_428_640_768

    # Real nvgpu-lean facts-b300.json schema counterexample: all six provenance kinds preserved
    # faithfully, including actual B300 clockMHz kind="published" measuredOn="B200", nonportable
    # cluster limit 16 (> portable 8), and H200-borrowed TMA row.
    nvgpu_b300_json = json.dumps({
        "part": "B300",
        "sms": 148,
        "smsps": 4,
        "clockMHz": 1965,
        "facts": [
            {
                "name": "clockMHz",
                "number": 1965,
                "kind": "published",
                "measuredOn": "B200",
                "role": "engine",
                "source": {"ref": "nvidia", "loc": "b200"},
            },
            {
                "name": "maxClusterCtas",
                "number": 16,
                "kind": "documented",
                "measuredOn": None,
                "role": "engine",
                "source": {"ref": "cuda", "loc": "nonportable"},
            },
            {
                "name": "tma.issueBytesPerSec",
                "number": 259_600_000_000,
                "kind": "measured",
                "measuredOn": "H200",
                "role": "engine",
                "source": {"ref": "meas-h200", "loc": ""},
            },
            {
                "name": "tmem.columns",
                "number": 512,
                "kind": "encoded",
                "measuredOn": None,
                "role": "isa",
                "source": {"ref": "ptx", "loc": "tcgen05"},
            },
            {
                "name": "l2.bandwidth",
                "number": 8_000_000_000_000,
                "kind": "inferred",
                "measuredOn": None,
                "role": "engine",
                "source": {"ref": "est", "loc": ""},
            },
            {
                "name": "pipe.drainCycles",
                "number": 12,
                "kind": "simulator",
                "measuredOn": None,
                "role": "sim",
                "source": {"ref": "sim", "loc": ""},
            },
        ],
    })
    report = facts.reconcile_nvgpu_lean_facts(nvgpu_b300_json, "sm103")
    assert report["target_generation"] == "sm103"
    assert report["json_part"] == "B300"
    assert report["kind_counts"] == {
        "documented": 1,
        "encoded": 1,
        "inferred": 1,
        "measured": 1,
        "published": 1,
        "simulator": 1,
    }, report
    assert dict(report["row_kinds"])["clockMHz"] == "published", report
    assert any(c["field"] == "clockMHz" and c["catalog_value"] == 2032.0 for c in report["conflicts"]), report
    assert any(
        c["field"] == "maxClusterCtas" and c["catalog_value"] == 8.0 for c in report["conflicts"]
    ), report
    borrowed = dict(report["borrowed_rows"])
    assert borrowed.get("clockMHz") == "B200", report
    assert borrowed.get("tma.issueBytesPerSec") == "H200", report
    # Native legality and clock remain authoritative after reconciliation.
    assert targets.TARGETS["sm103"].clock_hz == 2_032_000_000.0
    # Unknown provenance kinds fail loudly instead of silently collapsing to Inferred.
    with pytest.raises(ValueError):
        facts.reconcile_nvgpu_lean_facts(
            json.dumps({"part": "B300", "facts": [{"name": "x", "number": 1, "kind": "unknown"}]}),
            "sm103",
        )


def test_native_work_pricing_schedules_and_persistence_seams() -> None:
    """Native Rust `Work`/`Chain`/`Rates`/`UnitSeconds`/`Serial`/`Multiprocessor` values preserve
    pricing semantics, handle modified `GpuTarget` copies cleanly, and round-trip through pickle,
    `tuning.encoded`/`decoded`, `terms.plain_key`, and `_stated.stated`."""
    h100 = generation.gpu_target("NVIDIA H100 80GB HBM3")
    b200 = generation.gpu_target("NVIDIA B200")
    v5e = targets.TARGETS["v5e"]

    with pytest.raises(ValueError):
        facts.Chain(copies=1, copy_bytes=4096, stages=1)

    c1 = facts.Chain(products=4, columns=512, copies=1, copy_bytes=16384, stages=4)
    c2 = c1.replace(stages=2)
    assert c2.stages == 2 and c2.products == 4 and c1.stages == 4

    w1 = facts.Work(flops=1e12, operations=1e9, device_bytes=64 * 1024 * 1024, chains=(c1,))
    w2 = facts.Work(exponentials=1e8, shared_bytes=16 * 1024 * 1024, chains=(c2,))
    total = sum((w1, w2), facts.Work())
    assert total.flops == w1.flops and total.exponentials == w2.exponentials
    # c2 (stages=2) strictly dominates c1 (stages=4) on the same ring geometry.
    assert total.chains == (c2,)
    c3 = facts.Chain(barriers=2)
    with_barrier = total + facts.Work(chains=(c3,))
    assert with_barrier.chains == (c2, c3)
    replaced = total.replace(span=3.0)
    assert replaced.span == 3.0 and total.span == 0.0

    # Schedule pricing via dew.algebra.cost (delegating to Rust Fused/Walk) and direct facts calls.
    h100_walk = facts.walked(total, h100)
    b200_walk = facts.walked(total, b200)
    assert h100_walk > 0.0 and b200_walk > 0.0
    assert algebra_cost.Walk(h100)(total) == h100_walk
    assert algebra_cost.Fused(h100)(total) > 0.0
    assert max(algebra_cost.Walk(v5e).pieces(w2)) == facts.walked(w2, v5e)

    # Modifying GpuTarget via dataclasses.replace rebuilds the Rust TargetHandle with the new fields.
    slower_h100 = dataclasses.replace(h100, multiprocessors=1)
    assert facts.launch_seconds(w1, 132, slower_h100) > facts.launch_seconds(w1, 132, h100)

    # Equation operation_work + product_modes seam owned exclusively by Rust rime-facts.
    traced = jax.make_jaxpr(lambda x, y: jnp.exp(x @ y))(
        jax.ShapeDtypeStruct((64, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((64, 64), jnp.bfloat16),
    ).jaxpr
    eq_works = [
        op_work.operation_work(
            eqn.primitive,
            [v.aval for v in eqn.invars],
            [v.aval for v in eqn.outvars],
            eqn.params,
            h100,
        )
        for eqn in traced.eqns
    ]
    assert any(w.flops > 0.0 for w in eq_works)
    assert any(w.exponentials > 0.0 for w in eq_works)
    f32_arr = jax.ShapeDtypeStruct((128,), jnp.float32)
    rp_work = op_work.operation_work(
        jax.lax.reduce_precision_p,
        [f32_arr],
        [f32_arr],
        {"exponent_bits": 8, "mantissa_bits": 7},
        h100,
    )
    assert rp_work.integer_operations == 128.0 * 8.0
    pow_work = op_work.operation_work(jax.lax.integer_pow_p, [f32_arr], [f32_arr], {"y": -3}, h100)
    assert pow_work.exponentials == 128.0 and pow_work.operations == 128.0 * 8.0
    assert op_work.product_mode(jax.lax.Precision.HIGH, jnp.float32, jnp.float32, h100) == ("tf32_flops", 1)
    assert op_work.product_mode(jax.lax.Precision.HIGHEST, jnp.float32, jnp.float32, v5e) == ("flops", 6)

    # Persistence & canonicalization across pickle, tuning JSON, algebra plain_key, and _stated.
    control = h100.architecture.control
    assert control is not None
    samples = [
        facts.SETMAXNREG,
        control,
        h100.multiprocessor,
        c1,
        total,
        facts.rates(h100, device=True),
        facts.units(total, facts.rates(h100, device=True))[0],
        facts.Serial(consumers=2, ahead=1.0),
    ]
    for sample in samples:
        assert pickle.loads(pickle.dumps(sample)) == sample
        assert tuning.decoded(tuning.encoded(sample)) == sample
        assert terms.plain_key(sample) is not None
        assert _stated.stated(sample, "rime_facts") == _stated.stated(
            pickle.loads(pickle.dumps(sample)), "rime_facts"
        )
    assert pickle.loads(pickle.dumps(h100)) == h100
    assert _stated.stated(h100, "rime_facts") == _stated.stated(
        pickle.loads(pickle.dumps(h100)), "rime_facts"
    )
