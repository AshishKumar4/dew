"""Stage 2a verification: unified Rust `rime-facts` TargetCatalog, provenance reconciliation,
zero-JAX import path, native Work/Chain/Rates/pricing engine, and persistence seams."""

from __future__ import annotations

import dataclasses
import json
import math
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


def test_target_catalog_strict_legality_and_sku_selectors() -> None:
    """TargetCatalog holds target-qualified native facts (HGX B300 2032 MHz, portable cluster limit 8),
    rejects unknown future SM generations without consumer fallback, and routes public compile-only
    SKU selectors (`NVIDIA H100 PCIe`, `NVIDIA H100 NVL`, `NVIDIA A100-SXM4-80GB`) directly."""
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
    assert b300.memory_bandwidth == 7_672_000_000_000.0
    assert b300.memory == 287_428_640_768

    skus = facts.catalog_skus()
    assert ("h100-pcie", "sm_90a") in skus and ("h100", "sm_90a") in skus
    h100_pcie_handle = facts.target_by_sku("h100-pcie", "sm_90a")
    assert h100_pcie_handle.multiprocessors == 114
    assert h100_pcie_handle.clock_hz == 1_755_000_000.0
    assert h100_pcie_handle.architecture().wgmma
    h100_pcie = generation.gpu_target("NVIDIA H100 PCIe")
    assert h100_pcie.generation == "sm90"
    assert h100_pcie.multiprocessors == 114
    assert h100_pcie.clock_hz == 1_755_000_000.0
    assert h100_pcie.memory_bandwidth == 2_039_000_000_000.0
    h100_nvl = generation.gpu_target("NVIDIA H100 NVL")
    assert h100_nvl.multiprocessors == 132 and h100_nvl.clock_hz == 1_785_000_000.0
    a100_80 = generation.gpu_target("NVIDIA A100-SXM4-80GB")
    assert a100_80.memory == 80_000_000_000 and a100_80.memory_bandwidth == 2_039_000_000_000.0
    assert a100_80.kernel_step_seconds == 225.3e-9


def test_nvgpu_lean_b300_provenance_and_conflict_reconciliation() -> None:
    """Preserves all six `nvgpu-lean` provenance kinds faithfully, flags B200/H200-borrowed rows
    and nonportable cluster limits, and refuses unknown provenance kinds without collapsing."""
    nvgpu_b300_json = json.dumps({
        "part": "b300",
        "sms": 148,
        "smsps": 4,
        "clockMHz": 1965,
        "facts": [
            {
                "name": "target",
                "value": "sm_103a",
                "kind": "documented",
                "measuredOn": None,
                "role": "engine",
                "source": {"ref": "ptx-isa", "loc": "sm_103a"},
            },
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
    report = facts.reconcile_nvgpu_lean_facts(nvgpu_b300_json, "b300", "sm_103a")
    assert report["sku_id"] == "b300" and report["target_isa"] == "sm_103a"
    assert report["target_generation"] == "sm103" and report["json_part"] == "b300"
    assert report["kind_counts"] == {
        "documented": 2,
        "encoded": 1,
        "inferred": 1,
        "measured": 1,
        "published": 1,
        "simulator": 1,
    }, report
    assert dict(report["row_kinds"])["clockMHz"] == "published", report
    assert any(c["field"] == "clockMHz" and c["catalog_value"] == 2032.0 for c in report["conflicts"])
    assert any(c["field"] == "maxClusterCtas" and c["catalog_value"] == 8.0 for c in report["conflicts"])
    borrowed = dict(report["borrowed_rows"])
    assert borrowed.get("clockMHz") == "B200" and borrowed.get("tma.issueBytesPerSec") == "H200"
    assert targets.TARGETS["sm103"].clock_hz == 2_032_000_000.0
    assert targets.TARGETS["sm103"].l2_bytes == 132_120_576
    assert targets.TARGETS["sm103"].l2_partitions is None
    assert generation.gpu_facts("NVIDIA B300").l2_bytes == 132_120_576
    prov_meta = {
        field: (kind, sku, units)
        for field, kind, sku, units, _src in targets.TARGETS["sm103"]._rime_handle.provenance
    }
    assert prov_meta["clockMHz"][2] == "mhz"
    assert prov_meta["mem.l1BytesPerCycle"][2] == "bytes_per_cycle"
    assert prov_meta["tensor.fmaPerCycleF64"][2] == "fma_per_cycle_per_sm"
    assert prov_meta["sync.flagHopPs"][2] == "picoseconds"
    assert prov_meta["launch.kernelGapPs"][2] == "picoseconds"
    assert prov_meta["clocked.gather"] == ("inferred", "NVIDIA B200", "seconds")
    b200_gather = targets.TARGETS["sm100"].gather_latency
    b300_gather = targets.TARGETS["sm103"].gather_latency
    assert b200_gather is not None and b300_gather is not None
    b200_scale = 1965.0 / 2032.0
    assert b300_gather == (b200_gather[0] * b200_scale, b200_gather[1] * b200_scale)
    with pytest.raises(ValueError):
        facts.reconcile_nvgpu_lean_facts(
            json.dumps({"part": "b300", "facts": [{"name": "x", "number": 1, "kind": "unknown"}]}),
            "b300",
            "sm_103a",
        )


def test_nvgpu_lean_rtx_operating_point_and_h100_pcie_reconciliation() -> None:
    """Keeps RTX PRO 6000 boost clock (2617 MHz) vs measured under-load clock (2377 MHz) distinct
    and reconciles SKU+ISA-keyed H100 PCIe facts with zero false conflicts."""
    rtx = generation.gpu_target("NVIDIA RTX PRO 6000 Blackwell Server Edition")
    assert rtx.clock_hz == 2_617_000_000.0
    assert rtx.loaded_clock_hz == 2_377_000_000.0
    rtx_json = json.dumps({
        "part": "rtxpro6000",
        "sms": 188,
        "smsps": 4,
        "clockMHz": 2377,
        "facts": [
            {
                "name": "target",
                "value": "sm_120a",
                "kind": "documented",
                "measuredOn": None,
                "role": "engine",
                "source": {"ref": "ptx-isa-9.4", "loc": "sm_120a"},
            },
            {
                "name": "clockMHz",
                "number": 2377,
                "kind": "measured",
                "measuredOn": None,
                "role": "engine",
                "source": {"ref": "cuda-smi", "loc": "sm_clock_mhz=2377 under load"},
                "note": "operating point: under load",
            },
            {
                "name": "maxClusterCtas",
                "number": 8,
                "kind": "documented",
                "measuredOn": None,
                "role": "engine",
                "source": {"ref": "blackwell-tuning", "loc": "portable cluster size 8"},
            },
        ],
    })
    rtx_rep = facts.reconcile_nvgpu_lean_facts(rtx_json, "rtxpro6000", "sm_120a")
    assert rtx_rep["conflicts"] == [], rtx_rep
    assert dict(rtx_rep["row_kinds"])["clockMHz"] == "measured"
    h100_pcie_json = json.dumps({
        "part": "h100-pcie",
        "sms": 114,
        "smsps": 4,
        "clockMHz": 1755,
        "facts": [
            {
                "name": "target",
                "value": "sm_90a",
                "kind": "documented",
                "measuredOn": None,
                "role": "engine",
                "source": {"ref": "ptx", "loc": "sm_90a"},
            },
            {
                "name": "clockMHz",
                "number": 1755,
                "kind": "measured",
                "measuredOn": None,
                "role": "engine",
                "source": {"ref": "cuda", "loc": ""},
            },
            {
                "name": "sms",
                "number": 114,
                "kind": "measured",
                "measuredOn": None,
                "role": "engine",
                "source": {"ref": "cuda", "loc": ""},
            },
        ],
    })
    pcie_rep = facts.reconcile_nvgpu_lean_facts(h100_pcie_json, "h100-pcie", "sm_90a")
    assert pcie_rep["conflicts"] == [], pcie_rep
    with pytest.raises(ValueError):
        facts.reconcile_nvgpu_lean_facts(h100_pcie_json, "h100", "sm_90a")
    with pytest.raises(ValueError):
        facts.reconcile_nvgpu_lean_facts(h100_pcie_json, "h100-pcie", "sm_90")


def _assert_gated_gbdt_calibrator() -> None:
    assert len(facts.RESIDUAL_FEATURE_NAMES) == 23
    assert facts.RESIDUAL_FEATURE_NAMES[4] == "share_tensor_narrow"
    assert facts.RESIDUAL_FEATURE_NAMES[16] == "narrow_tensor_share"
    low_launch = {
        "work": facts.Work(flops=1.0e12, device_bytes=3.2e8, l2_bytes=6.4e8, shared_bytes=1.6e9),
        "programs": 512,
        "resident": 2,
        "warps": 8.0,
        "live_regs": 32.0,
        "shared_bytes_cta": 32_768,
    }
    high_launch = {
        "work": facts.Work(flops=1.0e12, device_bytes=3.2e8, l2_bytes=6.4e8, shared_bytes=1.6e9),
        "programs": 512,
        "resident": 2,
        "warps": 8.0,
        "live_regs": 192.0,
        "shared_bytes_cta": 65_536,
    }
    lean_s, rime_low_f = facts.extract_residual_features("b200", [low_launch], rime_seconds=1.0e-4)
    _, rime_high_f = facts.extract_residual_features("b200", [high_launch], rime_seconds=1.0e-4)
    fb_lean_s, fallback_high_f = facts.extract_residual_features("b200", [high_launch], rime_seconds=None)
    assert lean_s > 0.0 and len(rime_low_f) == 23 and all(math.isfinite(v) for v in rime_low_f)
    assert rime_low_f[21] == 1.0 and rime_high_f[21] == 1.0 and fallback_high_f[21] == 0.0
    # Canonical Work counters (pure TF32, NVFP4_K96, unsupported demand refusal, per-launch ratios).
    tf32_s, tf32_f = facts.extract_residual_features(
        "b300",
        [
            {
                "work": facts.Work(tf32_flops=1.0e14, device_bytes=1.0e6),
                "programs": 148,
                "resident": 1,
                "warps": 8.0,
            }
        ],
    )
    assert tf32_s > 0.0 and tf32_f[3] == 0.0 and tf32_f[5] > 0.999 and tf32_f[8] > 0.0
    k96_s, k96_f = facts.extract_residual_features(
        "b300",
        [{"work": facts.Work(nvfp4_k96_flops=1.0e15), "programs": 148, "resident": 1, "warps": 8.0}],
    )
    assert k96_s > 0.0 and k96_f[4] > 0.999 and k96_f[16] > 0.999
    with pytest.raises(ValueError):
        facts.extract_residual_features(
            "a100-80",
            [{"work": facts.Work(fp8_flops=1.0e12), "programs": 108, "resident": 1, "warps": 8.0}],
        )
    with pytest.raises(ValueError):
        facts.extract_residual_features(
            "b200",
            [{"work": facts.Work(nvfp4_k96_flops=1.0e12), "programs": 148, "resident": 1, "warps": 8.0}],
        )
    _, het_f = facts.extract_residual_features(
        "b300",
        [
            {"work": facts.Work(device_bytes=1.0e8), "programs": 148, "resident": 1, "warps": 32.0},
            {"work": facts.Work(device_bytes=1.0e8), "programs": 148, "resident": 8, "warps": 4.0},
        ],
    )
    assert het_f[12] == 0.5

    # Public default extractor -> fit (5-tuples) -> predict (default args): provenance flows
    # unambiguously from `features[rime_priced]` with zero caller-supplied boolean required.
    gbdt_obs: list[tuple[str, str, float, float, list[float]]] = (
        [("b200", "gemm", 1.0e-4, 0.85e-4, rime_low_f) for _ in range(10)]
        + [("b200", "gemm", 1.0e-4, 1.65e-4, rime_high_f) for _ in range(10)]
        + [("b200", "recurrence", 1.0e-4, 1.2e-4, rime_low_f) for _ in range(3)]
        + [("b200", "rows", fb_lean_s, fb_lean_s * 1.5, fallback_high_f) for _ in range(10)]
    )
    gated = facts.ResidualCalibrator.fit(gbdt_obs)
    assert gated.has_gbdt and gated.feature_dim == 23
    assert gated.gbdt_active_for("b200", "gemm")
    assert gated.gbdt_active_for("b200", "gemm", rime_high_f)
    assert not gated.gbdt_active_for("b200", "gemm", fallback_high_f)
    assert not gated.gbdt_active_for("b200", "gemm", base_is_rime=False)
    assert not gated.gbdt_active_for("b200", "recurrence")
    assert not gated.gbdt_active_for("b200", "rows")
    assert not gated.gbdt_active_for("b300", "gemm")
    g_low = gated.predict(1.0e-4, "b200", "gemm", rime_low_f)
    g_high = gated.predict(1.0e-4, "b200", "gemm", rime_high_f)
    assert g_high.mu_seconds > g_low.mu_seconds * 1.4
    assert gated.predict(fb_lean_s, "b200", "gemm", fallback_high_f) == gated.predict(
        fb_lean_s, "b200", "gemm"
    )
    assert gated.predict(1.0e-4, "b200", "rows", rime_high_f) == gated.predict(
        1.0e-4, "b200", "rows"
    )
    assert gated.predict(1.0e-4, "b200", "recurrence", rime_high_f) == gated.predict(
        1.0e-4, "b200", "recurrence"
    )
    assert gated.predict(1.0e-4, "b300", "gemm", rime_high_f) == gated.predict(
        1.0e-4, "b300", "gemm"
    )
    # Contradictory explicit `base_is_rime` vs `features[rime_priced]` is refused loudly.
    with pytest.raises(ValueError):
        facts.ResidualCalibrator.fit([("b200", "gemm", 1.0e-4, 1.2e-4, fallback_high_f, True)])
    with pytest.raises(ValueError):
        gated.predict(1.0e-4, "b200", "gemm", fallback_high_f, base_is_rime=True)
    with pytest.raises(ValueError):
        gated.predict(1.0e-4, "b200", "gemm", rime_high_f, base_is_rime=False)
    roundtrip = facts.ResidualCalibrator.from_dict(json.loads(json.dumps(gated.to_dict())))
    assert roundtrip == gated
    assert pickle.loads(pickle.dumps(gated)) == gated
    # Saved GBDT models with incompatible feature width (e.g. legacy 2-feature) fail at load.
    bad_dict = json.loads(json.dumps(gated.to_dict()))
    bad_dict["gbdt"] = {
        "feature_dim": 2,
        "oob_var": 0.01,
        "min_target": -1.0,
        "max_target": 1.0,
        "members": [{"base_score": 0.0, "trees": [[[65535, 0, 0, 0.0]]]}],
    }
    with pytest.raises(ValueError):
        facts.ResidualCalibrator.from_dict(bad_dict)


def _assert_bounds_and_residual_calibration() -> facts.ResidualCalibrator:
    cal = facts.ResidualCalibrator.fit(
        [
            ("b200", "gemm", 1.0e-4, 1.24e-4),
            ("b200", "gemm", 2.0e-4, 2.50e-4),
            ("gh200", "gemm", 1.0e-4, 0.76e-4),
            ("b200", "recurrence", 1.0e-4, 1.45e-4),
        ]
    )
    pure_est = facts.ResidualCalibrator.pure_physics().predict(2.5e-6, "b300", "gemm")
    assert pure_est.mu_seconds == 2.5e-6 and pure_est.sigma_seconds == 0.0
    b200_est = cal.predict(1.0e-4, "b200", "gemm")
    gh200_est = cal.predict(1.0e-4, "gh200", "gemm")
    unseen_est = cal.predict(1.0e-4, "b300", "attention")
    assert b200_est.mu_seconds > 1.0e-4 and gh200_est.mu_seconds < 1.0e-4
    assert b200_est.sigma_seconds > 0.0
    assert unseen_est.mu_seconds > 0.0
    sel = facts.select_candidates(
        [
            cal.predict(3.0e-4, "b200", "gemm"),
            cal.predict(1.03e-4, "b200", "gemm"),
            b200_est,
        ],
        min_prob_best=0.05,
        num_draws=256,
        seed=7,
    )
    assert sel.best_regret_index == 2
    assert 2 in sel.shortlist and 1 in sel.shortlist and 0 not in sel.shortlist

    det_a = facts.ResidualEstimate.from_lognormal(1.0e-4, math.log(1.0e-4), 0.0)
    det_b = facts.ResidualEstimate.from_lognormal(1.0e-4, math.log(1.0e-4), 0.0)
    tied = facts.select_candidates([det_a, det_b], min_prob_best=0.05, num_draws=64, seed=0)
    assert tied.prob_best == [1.0, 1.0] and tied.shortlist == [0, 1] and tied.best_regret_index == 0
    stoch = facts.ResidualEstimate.from_lognormal(1.0e-4, math.log(1.0e-4), 0.25)
    mixed = facts.select_candidates([det_a, det_b, stoch], min_prob_best=0.05, num_draws=256, seed=11)
    assert mixed.prob_best[0] == mixed.prob_best[1] and 0 in mixed.shortlist and 1 in mixed.shortlist

    _assert_gated_gbdt_calibrator()
    shipped = facts.default_calibrator()
    assert shipped.has_gbdt
    for sku, family in (
        ("a100-40", "gemm"), ("a100-40", "recurrence"),
        ("a100-80", "gemm"),
        ("b200", "gemm"), ("b200", "recurrence"), ("b200", "rows"),
        ("b300", "gemm"),
        ("gh200", "gemm"), ("gh200", "recurrence"), ("gh200", "rows"),
        ("h100", "gemm"), ("h100", "recurrence"), ("h100", "rows"),
        ("rtxpro6000", "recurrence"), ("rtxpro6000", "rows"),
    ):
        assert shipped.gbdt_active_for(sku=sku, family=family), (sku, family)
    shipped_ranker = facts.default_schedule_ranker()
    assert shipped_ranker.param_count > 0
    assert facts.sku_for_device("NVIDIA B200", pinned_only=True) == "b200"
    assert facts.sku_for_device("NVIDIA B300 SXM6 AC", pinned_only=True) == "b300"
    assert facts.sku_for_device("NVIDIA H100 80GB HBM3", pinned_only=True) == "h100"
    assert facts.sku_for_device("Tesla T4") == "t4"
    assert facts.sku_for_device("Tesla T4", pinned_only=True) is None
    assert facts.sku_for_device("unknown-gpu") is None
    sample_launch = facts.launch_feature_input(
        facts.Work(flops=4.0e12, device_bytes=16.0e6, shared_bytes=64.0e6), 256, 2, 8.0, (128,)
    )
    cal_b200 = facts.calibrated_seconds("NVIDIA B200", "gemm", [sample_launch], 1.0e-4)
    assert math.isfinite(cal_b200) and cal_b200 > 0.0 and cal_b200 != 1.0e-4
    assert facts.calibrated_seconds("NVIDIA B300 SXM6 AC", "attention", [sample_launch], 1.0e-4) == 1.0e-4
    b300_summary = facts.sku_bounds_summary("b300")
    assert b300_summary["clock_mhz"] == 2032 and b300_summary["sms"] == 148
    assert b300_summary["pipes"]["MUFU.EX2"] == (148 * 4, 4)
    assert b300_summary["pipes"]["MUFU.EX2.F16x2"] == (148 * 4, 8)
    b300_bound = facts.sku_roofline_bound(
        "b300",
        "softmax-tile",
        dram_bytes=16 * 1024 * 1024,
        macs_16=64 * 1024 * 1024,
        pipe_warps={"MUFU.EX2": 100_000},
        chain_latencies=[63, 332],
    )
    assert b300_bound["binding"] == "DRAM"
    assert b300_bound["cycles"] > 0 and b300_bound["seconds"] > 0.0
    b300_l2 = facts.sku_roofline_bound("b300", "l2-tile", l2_bytes=64 * 1024 * 1024)
    assert b300_l2["binding"] == "L2 slices"
    assert b300_l2["cycles"] > 0 and b300_l2["seconds"] > 0.0
    # Row 18984: `EmittedLaunch.shared_bytes_cta` distinguishes unknown (`None`, omitted) vs `0` vs >0.
    unknown_q = facts.quote_emitted(
        [facts.EmittedLaunch("k", facts.Work(device_bytes=1e7), 128, 2, 4.0)],
        generation.gpu_target("NVIDIA B200"),
    )
    zero_q = facts.quote_emitted(
        [facts.EmittedLaunch("k", facts.Work(device_bytes=1e7), 128, 2, 4.0, shared_bytes_cta=0)],
        generation.gpu_target("NVIDIA B200"),
    )
    smem_q = facts.quote_emitted(
        [facts.EmittedLaunch("k", facts.Work(device_bytes=1e7), 128, 2, 4.0, shared_bytes_cta=65536)],
        generation.gpu_target("NVIDIA B200"),
    )
    assert "shared_bytes_cta" not in unknown_q.launches[0]
    assert zero_q.launches[0]["shared_bytes_cta"] == 0
    assert smem_q.launches[0]["shared_bytes_cta"] == 65536
    smem_feats = facts.extract_quote_features("NVIDIA B200", smem_q.launches, smem_q.seconds)
    smem_idx = facts.RESIDUAL_FEATURE_NAMES.index("smem_pressure")
    assert smem_feats is not None and smem_feats[smem_idx] > 0.0
    _assert_selector_layer2_calibration()
    return cal


def _expected_mosaic_smem(kernel, *, include_reduction: bool) -> tuple[int, int]:
    """Expected `(total_smem_bytes, reduction_scratch_bytes)` from Mosaic GPU's resource estimator."""
    from collections.abc import Mapping

    from jax._src.pallas.mosaic_gpu import core as plgpu_core, lowering as plgpu_lowering
    from jax.experimental.mosaic import gpu as mgpu

    from dew.nn.kernels.templates import resources

    (mesh,) = kernel.params["meshes"]
    raw_params = kernel.params["compiler_params"]
    params = raw_params.get("mosaic_gpu") if isinstance(raw_params, Mapping) else raw_params
    assert isinstance(params, plgpu_core.CompilerParams)
    axes = plgpu_lowering._AxisNames(mesh.grid_names, mesh.cluster_names, mesh.thread_name).reverse()
    estimated = plgpu_lowering._estimate_resources(
        plgpu_lowering.ResourceEstimatorContext(
            reduction_scratch_bytes=params.reduction_scratch_bytes if include_reduction else 0,
            axis_names=axes,
            lowering_semantics=params.lowering_semantics,
        ),
        kernel.params["jaxprs"][0],
    )
    barrier_total = sum(
        barrier.num_barriers * resources.BARRIER_BYTES
        for barrier in estimated.barriers
        if isinstance(barrier, mgpu.Barrier | mgpu.ClusterBarrier)
    )
    tmem_total = (
        resources.TMEM_ADDRESS_BYTES
        if (estimated.tmem_scratch_cols + estimated.tmem_collective_scratch_cols) > 0
        else 0
    )
    return estimated.smem_scratch_bytes + barrier_total + tmem_total, params.reduction_scratch_bytes


def _assert_sm80_reduction_exact_smem() -> None:
    """Row 19242: verify exact per-CTA SMEM bytes via Mosaic GPU's `lowering._estimate_resources` on
    both a multi-stage `sm80` `linear_ce` launch and a `rows.map_rows` reduction launch where
    `reduction_scratch_bytes` strictly increases the CTA SMEM peak."""
    from dew.nn.kernels.templates import emission, outputs, rows
    from dew.nn.kernels.templates.gemm import linear_ce as lce_tpl

    a100 = generation.gpu_target("sm80")
    x_spec = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    w_spec = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    t_spec = jax.ShapeDtypeStruct((128,), jnp.int32)
    row_spec = jax.ShapeDtypeStruct((4, 128), jnp.float32)
    with generation.assumed(a100):
        lce_tiles = lce_tpl.derive_linear_ce((128, 128, 128), jnp.bfloat16, a100)
        assert lce_tiles is not None
        lce_jaxpr = jax.make_jaxpr(
            lambda x_in, w_in, t_in: lce_tpl.linear_ce(
                x_in,
                w_in,
                t_in,
                tiles=lce_tiles,
                multiprocessors=a100.multiprocessors,
                interpret=False,
            )
        )(x_spec, w_spec, t_spec).jaxpr
        row_jaxpr = jax.make_jaxpr(
            lambda x_in: rows.map_rows(
                x_in,
                lambda row, values: (values - row.argmax(values)[0],),
                out_type=lambda padded: (
                    outputs.output(jnp.float32, outputs.axis(padded, 0), outputs.axis(padded, 1)),
                ),
                name="row_max_probe",
                pad=-jnp.inf,
            )
        )(row_spec).jaxpr
    lce_found = emission.launched_kernels(lce_jaxpr)
    assert lce_found is not None and len(lce_found) >= 1
    lce_kernel, lce_counted = lce_found[0]
    emitted_lce, _ = emission.emitted_launch(lce_kernel, lce_counted, a100)
    expected_lce, lce_red = _expected_mosaic_smem(lce_kernel, include_reduction=True)
    assert lce_red > 0 and emitted_lce.shared_bytes_cta == expected_lce

    row_found = emission.launched_kernels(row_jaxpr)
    assert row_found is not None and len(row_found) == 1
    row_kernel, row_counted = row_found[0]
    emitted_row, _ = emission.emitted_launch(row_kernel, row_counted, a100)
    expected_row, row_red = _expected_mosaic_smem(row_kernel, include_reduction=True)
    unreduced_row, _ = _expected_mosaic_smem(row_kernel, include_reduction=False)
    assert row_red > 0 and emitted_row.shared_bytes_cta == expected_row
    assert emitted_row.shared_bytes_cta > unreduced_row


def _assert_selector_layer2_calibration() -> None:
    """Rows 18776, 18913-18917 (CM02): `Selective`, `merged`, and `MosaicForward`/`MosaicBackward`
    route active cells through `facts.quote_emitted` / `facts.calibrated_seconds` while keeping
    uncalibrated cells on their exact analytical baseline with zero wasted quoting work."""
    from dew.nn.kernels.templates import base
    from dew.nn.kernels.templates.recurrence import selective

    # 1. Rows 18915 & 18950: active `b200/recurrence` backward reaches calibration through the real `derived`
    #    selector on a `training=True` call (16 tokens fits `walked_back_registers`), while uncalibrated
    #    sm90 (`NVIDIA H100 NVL`) forward skips residual quote/feature construction through `price_emitted`.
    b200 = generation.gpu_target("NVIDIA B200")

    def mamba_ops(tokens: int):
        return (
            jax.ShapeDtypeStruct((1, tokens, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, tokens, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((256, 16), jnp.float32),
            jax.ShapeDtypeStruct((1, tokens, 16), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, tokens, 16), jnp.bfloat16),
            jax.ShapeDtypeStruct((256,), jnp.float32),
        )

    real_cal = facts.calibrated_seconds
    assert facts.calibration_active(b200, "recurrence")
    bwd_bound = selective.SELECTIVE.bind(*mamba_ops(16), training=True, interpret=True)
    bwd_calls: list[tuple[int, float, float, int | None, float]] = []

    def _spy_bwd_cal(target, family, launches, physics_seconds, **kwargs):
        calibrated = real_cal(target, family, launches, physics_seconds, **kwargs)
        if family == "recurrence":
            feats = facts.extract_quote_features(target, launches, physics_seconds)
            assert feats is not None
            bwd_calls.append((
                int(launches[0]["programs"]),
                physics_seconds,
                calibrated,
                launches[0]["shared_bytes_cta"],
                float(feats[10]),
            ))
        return calibrated

    with pytest.MonkeyPatch.context() as mp, generation.assumed(b200):
        mp.setattr(facts, "calibrated_seconds", _spy_bwd_cal)
        mp.setattr(base, "_kept_derivation", lambda derive, op, ba, target, *_: derive(op, ba, target))
        base._DERIVED.clear()
        bwd_tiles = selective.SELECTIVE.derived(bwd_bound, b200)
    # Rows 18950 & 19242: real shipped `b200/recurrence` calibrator prices both walked and blocked
    # candidates through `emission.price_launches` with real per-CTA SMEM (`shared_bytes_cta > 0`
    # and `smem_pressure > 0`) and distinct residual multipliers.
    assert bwd_tiles is not None and len(bwd_calls) == 2, (bwd_tiles, bwd_calls)
    assert all(cal != raw and cal > 0.0 for _, raw, cal, _, _ in bwd_calls), bwd_calls
    assert all(
        smem is not None and smem > 0 and press > 0.0 for _, _, _, smem, press in bwd_calls
    ), bwd_calls
    ratios = [cal / raw for _, raw, cal, _, _ in bwd_calls]
    assert ratios[0] != ratios[1], (bwd_calls, ratios)
    _assert_sm80_reduction_exact_smem()

    fwd_bound = selective.SELECTIVE.bind(*mamba_ops(512), training=False, interpret=True)
    # Rows 19025, 19093: verify active forward calibration through `SELECTIVE.derived` -> `_forward_seconds`
    # -> `emission.price_launches` -> `facts.calibrated_seconds` on `h100`, proving reversing calibrated
    # forward costs reverses the selected schedule.
    h100 = generation.gpu_target("NVIDIA H100 80GB HBM3")
    fwd_cal_calls: list[tuple[float, float]] = []

    # Shipped `h100/recurrence` is natively active (zero calibrator mocks).
    assert facts.calibration_active(h100, "recurrence")

    def _run_fwd_selection(prefer_first: bool):
        seen_idx = 0

        def _spy_fwd_cal(target, family, launches, physics_seconds, **kwargs):
            nonlocal seen_idx
            calibrated = real_cal(target, family, launches, physics_seconds, **kwargs)
            if family == "recurrence":
                fwd_cal_calls.append((physics_seconds, calibrated))
                scale = (0.01 if seen_idx == 0 else 100.0) if prefer_first else (
                    100.0 if seen_idx == 0 else 0.01)
                seen_idx += 1
                return physics_seconds * scale
            return calibrated

        with pytest.MonkeyPatch.context() as mp, generation.assumed(h100):
            mp.setattr(facts, "calibrated_seconds", _spy_fwd_cal)
            mp.setattr(base, "_kept_derivation", lambda derive, op, ba, target, *_: derive(op, ba, target))
            base._DERIVED.clear()
            return selective.SELECTIVE.derived(fwd_bound, h100)

    fwd_first = _run_fwd_selection(prefer_first=True)
    fwd_second = _run_fwd_selection(prefer_first=False)
    assert fwd_first is not None and fwd_second is not None and fwd_first != fwd_second, (
        fwd_first, fwd_second, fwd_cal_calls)
    assert len(fwd_cal_calls) == 4 and all(cal != raw and cal > 0.0 for raw, cal in fwd_cal_calls), (
        fwd_cal_calls)

    # Row 18948: an uncalibrated sm90 target routes through shared `facts.price_emitted` and skips
    # residual feature/quote construction (`quote_emitted` / `calibrated_seconds` never called).
    uncal_sm90 = generation.gpu_target("NVIDIA H100 NVL")
    assert not facts.calibration_active(uncal_sm90, "recurrence")
    with pytest.MonkeyPatch.context() as mp, generation.assumed(uncal_sm90):
        mp.setattr(facts, "quote_emitted", lambda *_a, **_kw: pytest.fail("must skip quote"))
        mp.setattr(facts, "calibrated_seconds", lambda *_a, **_kw: pytest.fail("must skip cal"))
        mp.setattr(base, "_kept_derivation", lambda derive, op, ba, target, *_: derive(op, ba, target))
        base._DERIVED.clear()
        inactive_fwd_tiles = selective.SELECTIVE.derived(fwd_bound, uncal_sm90)
    assert inactive_fwd_tiles is not None
    _assert_selector_fwd_flip(fwd_bound, h100)
    _assert_merged_layer2_calibration(b200)


def _assert_selector_fwd_flip(fwd_bound, h100: targets.GpuTarget) -> None:
    """Confirm `SELECTIVE.derived` flips `Tiles.blocked` when `facts.calibrated_seconds` prefers the peer."""
    from dew.nn.kernels.templates import base
    from dew.nn.kernels.templates.recurrence import selective

    fwd_seen: list[int] = []

    def _record_fwd_progs(target, family, launches, physics_seconds, **kwargs):
        if family == "recurrence":
            fwd_seen.append(launches[0]["programs"])
        return physics_seconds

    with pytest.MonkeyPatch.context() as mp, generation.assumed(h100):
        mp.setattr(facts, "calibrated_seconds", _record_fwd_progs)
        mp.setattr(base, "_kept_derivation", lambda derive, op, ba, target, *_: derive(op, ba, target))
        base._DERIVED.clear()
        raw_fwd_tiles = selective.SELECTIVE.derived(fwd_bound, h100)
    assert raw_fwd_tiles is not None and len(fwd_seen) == 2, (raw_fwd_tiles, fwd_seen)
    walk_progs, split_progs = fwd_seen
    assert walk_progs != split_progs, fwd_seen
    target_progs = walk_progs if raw_fwd_tiles.blocked else split_progs
    with pytest.MonkeyPatch.context() as mp, generation.assumed(h100):
        mp.setattr(
            facts, "calibrated_seconds",
            lambda _t, fam, ls, s, **_kw: (
                s * (1e-6 if ls[0]["programs"] == target_progs else 1e4)
                if fam == "recurrence" else s),
        )
        mp.setattr(base, "_kept_derivation", lambda derive, op, ba, target, *_: derive(op, ba, target))
        base._DERIVED.clear()
        flipped_fwd_tiles = selective.SELECTIVE.derived(fwd_bound, h100)
    assert flipped_fwd_tiles is not None and flipped_fwd_tiles.blocked != raw_fwd_tiles.blocked, (
        raw_fwd_tiles, flipped_fwd_tiles)


def _assert_merged_layer2_calibration(b200: targets.GpuTarget) -> None:
    """Rows 18914 & 18917: merged rows gate warp-aware `emission.quote_emitted` on active `(sku, rows)`,
    preserving uncalibrated `b300` (`sm103`) analytical baseline while calibrating active `gh200/rows`."""
    from dew.nn.kernels.templates import attention_algebra, merged

    real_cal = facts.calibrated_seconds
    b300 = generation.gpu_target("NVIDIA B300 SXM6 AC")
    gh200 = generation.gpu_target("NVIDIA GH200 480GB")
    m_spec = attention_algebra.finished_form(
        attention_algebra.Forward("full", 128, ids=False, scale=1.0))
    m_launch = merged.merge_launch(
        m_spec,
        jax.ShapeDtypeStruct((2, 16, 16, 8, 128), jnp.float32),
        jax.ShapeDtypeStruct((2, 2, 8, 16, 16), jnp.float32),
        queries=4, width=128,
    )
    assert not facts.calibration_active(b300, "rows")
    quote_calls = 0
    real_quote_emitted = facts.quote_emitted

    def _forbid_quote(launches, target):
        nonlocal quote_calls
        quote_calls += 1
        return real_quote_emitted(launches, target)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(facts, "quote_emitted", _forbid_quote)
        merged._PLANNED.clear()
        b300_cand = merged._planned_candidate(m_launch, b300, merge=None)
        b300_work, b300_grid = b300_cand.work, b300_cand.programs
        b300_price = merged.priced_launch(m_launch, b300)
    assert quote_calls == 0, quote_calls
    assert b300_price == facts.launch_seconds(b300_work, b300_grid, b300)

    assert facts.calibration_active(gh200, "rows")
    # Exercise both the default sm90 merge backend (`merge=None` -> Triton) and forced Mosaic
    # (`merge="mosaic"`), deriving legal candidate blocks for each backend's actual lowering.
    import contextlib

    for merge_mode, uses_mosaic in ((None, merged._uses_mosaic(gh200, None)), ("mosaic", True)):
        legal_blocks = merged._candidate_blocks(m_launch.call.width, m_launch.slices, mosaic=uses_mosaic)
        assert len(legal_blocks) >= 2, (merge_mode, legal_blocks)
        merge_seen: list[tuple[int, float, float, float]] = []

        def _record_merge(target, family, launches, physics_seconds, *, _seen=merge_seen, **kwargs):
            if family == "rows":
                _seen.extend(
                    (int(feat["programs"]), feat["live_regs"], feat["warps"], physics_seconds)
                    for feat in launches)
            return real_cal(target, family, launches, physics_seconds, **kwargs)

        def scope(_mode=merge_mode):
            return contextlib.nullcontext() if _mode is None else generation.chosen(merge=_mode)

        with pytest.MonkeyPatch.context() as mp, scope():
            mp.setattr(facts, "calibrated_seconds", _record_merge)
            merged._PLANNED.clear()
            m_cand = merged._planned_candidate(m_launch, gh200, merge=merge_mode)
            m_work, m_grid = m_cand.work, m_cand.programs
            cal_merge = merged.priced_launch(m_launch, gh200)
        assert merge_seen and all(reg > 0.0 and w > 0.0 for _, reg, w, _ in merge_seen), (
            merge_mode, merge_seen)
        chosen_seen = next((entry for entry in merge_seen if entry[0] == m_grid), None)
        assert chosen_seen is not None, (merge_mode, m_grid, merge_seen)
        raw_merge = facts.launch_seconds(m_work, m_grid, gh200, resident=1, warps=chosen_seen[2])
        assert chosen_seen[3] == raw_merge, (merge_mode, chosen_seen, raw_merge)
        assert cal_merge is not None and cal_merge > 0.0 and cal_merge != raw_merge, (
            merge_mode, cal_merge, raw_merge)
        with pytest.MonkeyPatch.context() as mp, scope():
            mp.setattr(facts, "calibrated_seconds", lambda _t, _f, _l, s, **_kw: s)
            merged._PLANNED.clear()
            raw_cand = merged._planned_candidate(m_launch, gh200, merge=merge_mode)
            raw_block, raw_programs = raw_cand.block, raw_cand.programs
        with pytest.MonkeyPatch.context() as mp, scope():
            mp.setattr(
                facts, "calibrated_seconds",
                lambda _t, _f, ls, s, _rp=raw_programs, **_kw: s * (
                    4.0 if ls[0]["programs"] == _rp else 0.25),
            )
            merged._PLANNED.clear()
            flipped_block = merged._planned_candidate(m_launch, gh200, merge=merge_mode).block
        assert raw_block in legal_blocks and flipped_block in legal_blocks and flipped_block != raw_block, (
            merge_mode, flipped_block, raw_block, legal_blocks)
    _assert_attention_layer2_calibration(b200, b300, gh200)


def _assert_attention_layer2_calibration(
    b200: targets.GpuTarget, b300: targets.GpuTarget, gh200: targets.GpuTarget,
) -> None:
    """Rows 18776, 18913, 18914, 18916 (CM02): attention skips quoting on uncalibrated cells (`b300`), and
    when active passes `emission.quote_emitted` features matching independently traced
    `emission.quote_launches` (including `live_regs > 0` and compiled residency) into feature-dependent
    calibration on sm100, serial sm90, and sm80."""
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import (
        attention as attn_tpl,
        attention_mosaic,
        attention_mosaic_derivation as deriv,
        emission,
    )

    q = jax.ShapeDtypeStruct((1, 512, 4, 64), jnp.bfloat16)
    spans = attn_tpl.spans(512, 512, 1, causal=True)
    stats = jax.ShapeDtypeStruct((1, 4, 512), jnp.float32)
    bwd_res = (
        stats, stats, jax.ShapeDtypeStruct((1, 4, 512), jnp.int32),
        attn_tpl.Split(jax.ShapeDtypeStruct((1, 4, 512, 64), jnp.float32), stats, stats, stats),
    )

    # Row 18913: uncalibrated `b300/attention` (`4 < 8` rows) skips `quote_emitted` and `calibrated_seconds`.
    assert not facts.calibration_active(b300, "attention")
    uncal_quotes = 0
    real_quote_emitted = facts.quote_emitted

    def _spy_quote(launches, target):
        nonlocal uncal_quotes
        uncal_quotes += 1
        return real_quote_emitted(launches, target)

    with generation.assumed(b300), pytest.MonkeyPatch.context() as mp:
        f_b300, f_b300_ba = attention_mosaic.bind_forward(
            q, q, q, spans, None, residuals=attn_tpl.Kept.NONE, in_key=False, scale=None, natural=False)
        b_b300, b_b300_ba = attention_mosaic.bind_backward(
            q, q, q, spans, None, q, residuals=bwd_res, scale=None, natural=False, accurate=False)
        f_b300_t = f_b300.derived(f_b300_ba, b300)
        b_b300_t = b_b300.derived(b_b300_ba, b300)
        assert f_b300_t is not None and b_b300_t is not None
        mp.setattr(facts, "quote_emitted", _spy_quote)
        assert f_b300.price_config(f_b300_ba, f_b300_t, b300) is not None
        assert b_b300.launches_priced(b_b300_ba, b_b300_t, b300) is not None
    assert uncal_quotes == 0, uncal_quotes

    # Row 18916: compare selector features directly against independently traced `emission.quote_launches`
    # and use a feature-dependent multiplier that reads `live_regs` (dropping `metric.live` fails).
    seen: list[tuple[tuple, tuple[float, ...], float]] = []
    real_cal = facts.calibrated_seconds

    def _feature_scaled(target, family, launches, physics_seconds, **kwargs):
        if family == "attention":
            feats = facts.extract_quote_features(target, launches, physics_seconds)
            assert feats is not None and len(feats) == len(facts.RESIDUAL_FEATURE_NAMES)
            live_regs = launches[0]["live_regs"]
            assert live_regs > 0.0, launches
            seen.append((tuple(launches), feats, physics_seconds))
            return physics_seconds * (1.0 + 0.01 * live_regs)
        return real_cal(target, family, launches, physics_seconds, **kwargs)

    def _independent_fwd_quote(op, ba, tile, target):
        hookless, plain, operands, residuals = op._price_inputs(ba)
        proxy = dataclasses.replace(tile, mode=None) if tile.mode is not None else tile
        found = deriv._trace_priced(hookless, plain, operands, proxy, target, residuals)
        assert found
        return emission.quote_launches(found, target)

    def _independent_bwd_quote(op, ba, tile, target):
        hookless = op._hookless(score_slopes=(0, 0), score_reads=(False, False))
        found = deriv._trace_priced(hookless, ba, tuning.shapes(ba.args), tile, target)
        assert found
        return emission.quote_launches(found, target)

    with generation.assumed(b200):
        f_op, f_ba = attention_mosaic.bind_forward(
            q, q, q, spans, None, residuals=attn_tpl.Kept.NONE, in_key=False, scale=None, natural=False)
        f_tile = f_op.derived(f_ba, b200)
        b_op, b_ba = attention_mosaic.bind_backward(
            q, q, q, spans, None, q, residuals=bwd_res, scale=None, natural=False, accurate=False)
        b_tile = b_op.derived(b_ba, b200)
        assert f_tile is not None and b_tile is not None
        ind_fwd = _independent_fwd_quote(f_op, f_ba, f_tile, b200)
        ind_bwd = _independent_bwd_quote(b_op, b_ba, b_tile, b200)
        raw_af = f_op.price_config(f_ba, f_tile, b200)
        raw_ab = b_op.launches_priced(b_ba, b_tile, b200)
        assert raw_af is not None and raw_ab is not None
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(facts, "calibration_active", lambda _t, fam, **_kw: fam == "attention")
            mp.setattr(facts, "calibrated_seconds", _feature_scaled)
            cal_af = f_op.price_config(f_ba, f_tile, b200)
            cal_ab = b_op.launches_priced(b_ba, b_tile, b200)
    assert cal_af is not None and cal_ab is not None and len(seen) == 2
    assert seen[0][0] == ind_fwd.launches and seen[0][2] == ind_fwd.seconds
    assert seen[1][0] == ind_bwd.launches and seen[1][2] == ind_bwd.seconds
    assert seen[0][1] == facts.extract_quote_features(b200, ind_fwd.launches, ind_fwd.seconds)
    assert seen[1][1] == facts.extract_quote_features(b200, ind_bwd.launches, ind_bwd.seconds)
    fwd_mult = 1.0 + 0.01 * ind_fwd.launches[0]["live_regs"]
    bwd_mult = 1.0 + 0.01 * ind_bwd.launches[0]["live_regs"]
    assert round(cal_af / raw_af, 9) == round(fwd_mult, 9)
    assert round(cal_ab[1] / raw_ab[1], 9) == round(bwd_mult, 9)
    _assert_attention_serial_and_residency(q, spans, gh200, _independent_fwd_quote, _feature_scaled, seen)


def _assert_attention_serial_and_residency(q, spans, gh200, independent_fwd_quote, feature_scaled,
                                           seen) -> None:
    """Serial sm90 (`gh200`) and compiled-residency sm80 (`a100`) match independent `quote_launches`."""
    from dew.nn.kernels.templates import attention as attn_tpl, attention_mosaic

    seen.clear()
    with generation.assumed(gh200):
        gh_op, gh_ba = attention_mosaic.bind_forward(
            q, q, q, spans, None, residuals=attn_tpl.Kept.NONE, in_key=False, scale=None, natural=False)
        gh_tile = gh_op.derived(gh_ba, gh200)
        assert gh_tile is not None
        ind_gh = independent_fwd_quote(gh_op, gh_ba, gh_tile, gh200)
        gh_sched = gh_op.price_config(gh_ba, gh_tile, gh200)
        assert gh_sched is not None and gh_sched != ind_gh.seconds
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(facts, "calibration_active", lambda _t, fam, **_kw: fam == "attention")
            mp.setattr(facts, "calibrated_seconds", feature_scaled)
            cal_gh = gh_op.price_config(gh_ba, gh_tile, gh200)
    assert cal_gh is not None and seen and seen[0][0] == ind_gh.launches and seen[0][2] == ind_gh.seconds
    assert round(cal_gh / gh_sched, 9) == round(1.0 + 0.01 * ind_gh.launches[0]["live_regs"], 9)

    a100 = generation.gpu_target("NVIDIA A100-SXM4-80GB")
    seen.clear()
    with generation.assumed(a100):
        a_op, a_ba = attention_mosaic.bind_forward(
            q, q, q, spans, None, residuals=attn_tpl.Kept.NONE, in_key=False, scale=None, natural=False)
        a_tile = attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync")
        ind_a100 = independent_fwd_quote(a_op, a_ba, a_tile, a100)
        sched_res = a_op.resident(a_ba, a_tile, a100)
        assert not facts.calibration_active(a100, "attention")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(facts, "calibration_active", lambda _t, fam, **_kw: fam == "attention")
            mp.setattr(facts, "calibrated_seconds", feature_scaled)
            assert a_op.price_config(a_ba, a_tile, a100) is not None
    assert seen and seen[0][0] == ind_a100.launches and sched_res > ind_a100.launches[0]["resident"] == 1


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

    # Modifying GpuTarget via its native replace method preserves unaffected provenance and updates facts.
    slower_h100 = h100.replace(multiprocessors=1)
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
    h100_part = h100.part
    assert h100_part is not None
    cal = _assert_bounds_and_residual_calibration()
    samples = [
        facts.SETMAXNREG,
        control,
        h100.multiprocessor,
        h100.architecture,
        h100_part,
        h100.clocks,
        cal,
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


def _assert_tpu_row_shifted_and_free_roll() -> None:
    import numpy as np
    from generation_support import on_the_host
    from jax.experimental.pallas import tpu as pltpu

    from dew.nn import programs
    from dew.nn.kernels.templates import bundles, emission, swizzling

    tpu_family = bundles.of("v5e", jnp.bfloat16, tpu=True)
    assert tpu_family is not None
    tile = np.arange(32 * 128, dtype=np.float32).reshape(32, 128)

    def _roll_body(x_hbm, out_hbm):
        shifted = tpu_family.row_shifted(tpu_family.tile_of(x_hbm), 3, period=16, interpret=True)

        def _write(held):
            held[...] = shifted
            pltpu.sync_copy(held, out_hbm)

        swizzling.run_scoped(_write, pltpu.VMEM(tile.shape, jnp.float32))

    with generation.assumed("v5e"):
        traced_shift = jax.make_jaxpr(
            lambda x: tpu_family.row_shifted(x, 3, period=16, interpret=True)
        )(jax.ShapeDtypeStruct(tile.shape, jnp.float32))
        roll_eqns = [eq for eq in programs.equations(traced_shift.jaxpr) if eq.primitive.name == "roll"]
        assert roll_eqns, "expected real TPU MxuIssuer.row_shifted to emit `roll`"
        v5e = targets.TARGETS["v5e"]
        for eq in roll_eqns:
            assert op_work.is_free_primitive(eq.primitive)
            assert (
                op_work.operation_work(
                    eq.primitive,
                    [v.aval for v in eq.invars],
                    [v.aval for v in eq.outvars],
                    eq.params,
                    v5e,
                )
                == facts.Work()
            )
        assert emission.priced(traced_shift.jaxpr, op_work.APPROXIMATE_FORMS)
    with on_the_host():
        tpu_shifted = np.asarray(
            tpu_family.kernel(
                _roll_body,
                out_type=jax.ShapeDtypeStruct(tile.shape, jnp.float32),
                grid=(1,),
                grid_names=("programs",),
                consumers=1,
                interpret=True,
                name="row_shift",
            )(tile)
        )
    rows = np.arange(32)
    kept = (rows % 16 - 3 >= 0) & (rows % 16 - 3 < 16)
    np.testing.assert_array_equal(tpu_shifted[kept], tile[rows[kept] - 3])
    np.testing.assert_array_equal(tpu_shifted[~kept], 0.0)


def test_rust_free_primitives_and_traced_sm100_tmem_load() -> None:
    """Primitive category tables and zero-cost classification are owned exclusively by Rust.
    Verifies single-source category derivation, qualifies a real traced Blackwell SM100
    accumulator read (`plgpu.async_load_tmem`), and verifies real TPU `MxuIssuer.row_shifted`
    values and zero-cost `roll` emission under `v5e`."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs
    from dew.nn.kernels.templates import emission

    assert not op_work.is_free_primitive(jax.lax.add_p)
    assert not op_work.is_free_primitive(jax.lax.dot_general_p)

    # Qualify a REAL traced Blackwell SM100 accumulator read (`plgpu.async_load_tmem`, whose
    # primitive `.name` is `"async_load"`) through `emission.emitted` so it never hits `Unpriced`.
    def _tmem_body(_in_ref, _out_ref, tmem_ref):
        val = plgpu.async_load_tmem(tmem_ref, layout=plgpu.Layout.TCGEN05)
        plgpu.wait_load_tmem()
        plgpu.async_store_tmem(tmem_ref, val)

    tile_spec = jax.ShapeDtypeStruct((128, 64), jnp.float32)
    tmem_kernel = plgpu.kernel(
        _tmem_body,
        out_type=tile_spec,
        num_threads=1,
        thread_name="wg",
        scratch_types=[plgpu.TMEM((128, 64), jnp.float32)],
    )
    with generation.assumed("sm100"):
        traced_tmem = jax.make_jaxpr(tmem_kernel)(tile_spec)
        [native_eqn] = [
            eq for eq in programs.equations(traced_tmem.jaxpr) if eq.primitive in programs.NATIVE_KERNELS
        ]
        body = emission._body(native_eqn)
        assert any(eq.primitive.name == "async_load" for eq in programs.equations(body))
        assert emission.priced(body, op_work.APPROXIMATE_FORMS)
        counted = emission.emitted(body, 1, "wg", forms=op_work.APPROXIMATE_FORMS)
        assert counted.fixed.unpriced_operations == 0.0
        assert counted.tiled.unpriced_operations == 0.0

    _assert_tpu_row_shifted_and_free_roll()


def _assert_target_handle_legacy_pickle_and_provenance(h100: targets.GpuTarget) -> None:
    class _LegacyGpuTarget:
        def __reduce__(self):
            legacy_state = {
                "generation": h100.generation, "device_kind": h100.device_kind,
                "shared_limit": h100.shared_limit, "dense_peaks": h100.dense_peaks,
                "aliases": h100.aliases, "multiprocessors": h100.multiprocessors,
                "clock_hz": h100.clock_hz, "memory_bandwidth": h100.memory_bandwidth,
                "memory": h100.memory, "l2_bytes": h100.l2_bytes,
                "l2_partitions": h100.l2_partitions, "measured": h100.measured,
                "clocked": h100.clocked, "int8_triton_gemm": h100.int8_triton_gemm,
                "triton_gemm_fusions": h100.triton_gemm_fusions, "dot_merger": h100.dot_merger,
                "vmem_rate": h100.vmem_rate, "compile_topology": h100.compile_topology,
                "host_links": h100.host_links, "clocks": h100.clocks,
            }
            return (object.__new__, (targets.GpuTarget,), legacy_state)

    legacy_loaded = pickle.loads(pickle.dumps(_LegacyGpuTarget()))
    assert isinstance(legacy_loaded, targets.GpuTarget)
    assert legacy_loaded == h100 and hash(legacy_loaded) == hash(h100)
    assert legacy_loaded._rime_handle.semantic_key() == h100._rime_handle.semantic_key()

    b300_built = generation.built_target("sm103")
    b300_prov = {row[0]: row for row in b300_built._rime_handle.provenance}
    assert "clocked.gather" in b300_prov and b300_prov["clocked.gather"][2] == "NVIDIA B200"
    b300_unpickled = pickle.loads(pickle.dumps(b300_built))
    assert b300_unpickled._rime_handle.provenance == b300_built._rime_handle.provenance
    # B300 store-only override keeps clocked.gather unchanged -> retains gather provenance;
    # changing gather itself drops clocked.gather while preserving clockMHz and memory.
    b300_store_only = b300_built.replace(
        clocked={
            **b300_built.clocked,
            b300_built.device_kind: dataclasses.replace(b300_built.clocks, store=(1.2e-7, 3.0e-12)),
        }
    )
    assert "clocked.gather" in {row[0] for row in b300_store_only._rime_handle.provenance}
    b300_gather_changed = b300_built.replace(
        clocked={
            **b300_built.clocked,
            b300_built.device_kind: dataclasses.replace(b300_built.clocks, gather=(1.0e-7, 2.0e-9)),
        }
    )
    gather_fields = {row[0] for row in b300_gather_changed._rime_handle.provenance}
    assert "clocked.gather" not in gather_fields and "clockMHz" in gather_fields and "memory" in gather_fields
    b300_reclocked = b300_built.replace(clock_hz=1.9e9)
    reclocked_fields = {row[0] for row in b300_reclocked._rime_handle.provenance}
    assert "clocked.gather" not in reclocked_fields and "clockMHz" not in reclocked_fields
    assert "memory" in reclocked_fields
    assert b300_built.replace(clock_hz=b300_built.clock_hz) == b300_built

    # RTX PRO 6000: clock_hz (2617 MHz boost) and clockMHz (2377 MHz under-load in loaded_clock)
    # invalidate independently, including after pickling.
    rtx = pickle.loads(pickle.dumps(generation.gpu_target("NVIDIA RTX PRO 6000 Blackwell Server Edition")))
    assert rtx.part is not None
    rtx_boost_changed = rtx.replace(clock_hz=2.5e9)
    boost_fields = {row[0] for row in rtx_boost_changed._rime_handle.provenance}
    assert "clock_hz" not in boost_fields and "clockMHz" in boost_fields
    rtx_loaded_changed = rtx.replace(
        measured={
            **rtx.measured,
            rtx.device_kind: dataclasses.replace(rtx.part, loaded_clock=2.1e9),
        }
    )
    loaded_fields = {row[0] for row in rtx_loaded_changed._rime_handle.provenance}
    assert "clockMHz" not in loaded_fields and "clock_hz" in loaded_fields
    _assert_stream_and_custom_store_provenance(b300_built)


def _assert_stream_and_custom_store_provenance(b300_built: targets.GpuTarget) -> None:
    import rime as _rime

    # Replacing driver-derived memory_bandwidth drops mem.dramBytesPerSec but retains the
    # independent source-only mem.dramStreamBytesPerSec measurement attribution.
    b300_bw = b300_built.replace(memory_bandwidth=7.0e12)
    bw_fields = {row[0] for row in b300_bw._rime_handle.provenance}
    assert "mem.dramBytesPerSec" not in bw_fields
    assert "mem.dramStreamBytesPerSec" in bw_fields and "memory" in bw_fields

    # B200 overrides L2 with a driver capture (132,644,864 B) vs documented 132,120,576 B:
    # replacing l2_bytes drops driver l2_bytes while retaining documented mem.l2Bytes; on B300
    # (where mem.l2Bytes IS projected), replacing l2_bytes drops mem.l2Bytes.
    b200_l2 = generation.gpu_target("NVIDIA B200").replace(l2_bytes=100_000_000)
    b200_l2_fields = {row[0] for row in b200_l2._rime_handle.provenance}
    assert "l2_bytes" not in b200_l2_fields and "mem.l2Bytes" in b200_l2_fields
    b300_l2 = b300_built.replace(l2_bytes=100_000_000)
    b300_l2_fields = {row[0] for row in b300_l2._rime_handle.provenance}
    assert "mem.l2Bytes" not in b300_l2_fields and "memory" in b300_l2_fields

    # Custom TargetHandle provenance tracks clocked.store and qualified map entries
    # (including dotted device names like MIG profiles) independently across pickle.
    mig_dev = "NVIDIA A100-SXM4-40GB MIG 1g.5gb"
    custom = _rime.TargetHandle(
        "sm103",
        "Custom B300",
        clocked={"Custom B300": targets.Clocked(store=(1.0e-7, 2.0e-12), barrier=5.0e-8)},
        host_links={"DevA": 64e9, "DevB": 32e9},
        dense_peaks={mig_dev: {"bf16": 78e12}, "DevA": {"bf16": 1.0e15, "fp8": 2.0e15}},
        memory=128 * 10**9,
        provenance=[
            ("clocked.store", "measured", "Custom B300", "seconds", "custom store probe"),
            ("host_links.DevA", "documented", "DevA", "bytes_per_second", "DevA link spec"),
            ("host_links.DevB", "documented", "DevB", "bytes_per_second", "DevB link spec"),
            (f"dense_peaks.{mig_dev}", "documented", mig_dev, "ops_per_second", "MIG spec"),
            ("dense_peaks.DevA.bf16", "documented", "DevA", "ops_per_second", "DevA bf16 spec"),
            ("dense_peaks.DevA.fp8", "documented", "DevA", "ops_per_second", "DevA fp8 spec"),
            ("memory", "documented", "Custom B300", "bytes", "custom spec"),
        ],
    )
    custom = pickle.loads(pickle.dumps(custom))
    clk = targets.Clocked
    barrier_only = custom.replace(clocked={"Custom B300": clk(store=(1.0e-7, 2.0e-12), barrier=9.0e-8)})
    assert "clocked.store" in {row[0] for row in barrier_only.provenance}
    store_changed = custom.replace(clocked={"Custom B300": clk(store=(2.5e-7, 4.0e-12), barrier=5.0e-8)})
    assert {"clocked.store", "memory"} & {row[0] for row in store_changed.provenance} == {"memory"}
    link_fields = {row[0] for row in custom.replace(host_links={"DevA": 64e9, "DevB": 16e9}).provenance}
    assert "host_links.DevA" in link_fields and "host_links.DevB" not in link_fields
    peak_fields = {
        row[0] for row in custom.replace(
            dense_peaks={mig_dev: {"bf16": 78e12}, "DevA": {"bf16": 1.0e15, "fp8": 4.0e15}},
        ).provenance
    }
    assert {"dense_peaks.DevA.bf16", f"dense_peaks.{mig_dev}"} <= peak_fields
    assert "dense_peaks.DevA.fp8" not in peak_fields
    mig_fields = {
        row[0] for row in custom.replace(
            dense_peaks={mig_dev: {"bf16": 90e12}, "DevA": {"bf16": 1.0e15, "fp8": 2.0e15}},
        ).provenance
    }
    assert f"dense_peaks.{mig_dev}" not in mig_fields and "dense_peaks.DevA.bf16" in mig_fields
    unk = [("unknown.metric", "measured", "Custom B300", "count", "probe")]
    with pytest.raises(ValueError):
        _rime.TargetHandle("sm103", "Custom B300", provenance=unk)
    with pytest.raises(ValueError):
        _rime.TargetHandle(
            "sm103", "Custom B300",
            dense_peaks={"A": {"b": 1.0}, "A.b": {"bf16": 2.0}},
            provenance=[("dense_peaks.A.b", "documented", "A", "ops_per_second", "ambiguous")],
        )
    explicit = _rime.TargetHandle(
        "sm103", "Custom B300", provenance=unk, provenance_deps=["catalog_source"],
    )
    assert {row[0] for row in explicit.replace(memory=64 * 10**9).provenance} == {"unknown.metric"}


def _assert_packaged_calibrator_in_code_digest(monkeypatch, stored_mods: list[str]) -> None:
    """Exercise packaged calibrator updates through the normal `code_digest` / `whole_digest` paths
    using two valid gzipped calibrator payloads: closures reaching `dew._rime.facts` re-key while
    pure Python closures stay untouched."""
    import gzip
    import json

    from dew import _code
    from dew._rime import facts as rime_facts

    payload_a = gzip.compress(json.dumps(rime_facts.ResidualCalibrator.pure_physics().to_dict()).encode())
    payload_b = gzip.compress(
        json.dumps(
            rime_facts.ResidualCalibrator.fit([("b200", "gemm", 1.0e-4, 1.2e-4)]).to_dict()
        ).encode()
    )
    assert payload_a != payload_b

    def _clear_caches() -> None:
        _code._contents_at.cache_clear()
        _code._closure_digest.cache_clear()
        _code.whole_digest.cache_clear()
        _code.code_digest.cache_clear()

    real_read = _code._read

    def _digests_for(resource: str, raw_bundle: bytes) -> tuple[str, str, str, str]:
        def _fake_read(relative: str) -> bytes:
            return raw_bundle if relative == resource else real_read(relative)

        with monkeypatch.context() as mp:
            mp.setattr(_code, "_read", _fake_read)
            _clear_caches()
            return (
                _code.code_digest("dew.nn.kernels.targets"),
                _code._digest(stored_mods),
                _code.whole_digest(),
                _code.code_digest("dew._records"),
            )

    try:
        for resource in (_code._CALIBRATOR_RESOURCE, _code._SCHEDULE_RANKER_RESOURCE):
            t_a, s_a, w_a, p_a = _digests_for(resource, payload_a)
            t_b, s_b, w_b, p_b = _digests_for(resource, payload_b)
            assert t_a != t_b and s_a != s_b and w_a != w_b, resource
            assert p_a == p_b, resource
    finally:
        _clear_caches()


def test_rime_source_digest_in_code_digest_and_target_handle_single_owner(monkeypatch) -> None:
    """`dew._code.code_digest` includes `_rime`'s content-derived Rust source digest and packaged
    calibrator bundle digest, and `GpuTarget` delegates to one Rust owner."""
    import rime as _rime

    from dew import _code
    from dew.algebra.stored import DERIVING

    assert len(_rime.RIME_SOURCE_DIGEST) == 64
    int(_rime.RIME_SOURCE_DIGEST, 16)
    assert len(_rime.RIME_ALGEBRA_SOURCE_DIGEST) == 64

    targets_mods = _code.closure("dew.nn.kernels.targets")[0]
    stored_mods = [
        m
        for m in _code.closure("dew.algebra.derive")[0]
        if any(m == name or m.startswith(f"{name}.") for name in DERIVING)
    ]
    pure_mods = _code.closure("dew._records")[0]
    alt_digest = "0" * 64
    assert _code.code_digest("dew.nn.kernels.targets") == _code._digest(targets_mods)
    assert _code._digest(targets_mods, rust_digest=alt_digest) != _code._digest(targets_mods)
    assert _code._digest(stored_mods, rust_digest=alt_digest) != _code._digest(stored_mods)
    assert _code._whole_digest(rust_digest=alt_digest) != _code.whole_digest()
    assert _code._digest(pure_mods, rust_digest=alt_digest) == _code._digest(pure_mods)
    _assert_packaged_calibrator_in_code_digest(monkeypatch, stored_mods)

    h100 = targets.TARGETS["sm90"]
    handle = h100._rime_handle
    assert h100.memory_rate == handle.memory_rate()
    assert h100.loaded_clock_hz == handle.loaded_clock_hz()
    assert h100.tensor_rate("16bit") == handle.tensor_rate("16bit")
    assert generation.gpu_facts("sm90").dense_peaks == h100.peaks
    assert targets.shared_budget(h100) == handle.shared_budget()
    # Native-backed view preserves legacy field-dict pickles, exposes one provenance-preserving
    # replacement contract (`replace` / `__replace__`), and refuses `dataclasses.replace`.
    fresh_view = targets.GpuTarget._from_handle(handle)
    with generation.assumed(fresh_view):
        assert generation.gpu_target() == fresh_view
    assert fresh_view == h100 and hash(fresh_view) == hash(h100)
    assert _code.states_its_code([fresh_view])
    assert _stated.stated(fresh_view, "target") == _stated.stated(h100, "target")
    assert _stated.stated(fresh_view, "target") != _stated.stated(
        h100.replace(multiprocessors=114), "target"
    )
    b300_built = generation.built_target("sm103")
    replayed_b300 = tuning.decoded(tuning.encoded(b300_built))
    assert isinstance(replayed_b300, targets.GpuTarget) and replayed_b300 == b300_built
    assert replayed_b300._rime_handle.provenance == b300_built._rime_handle.provenance
    replayed_b300_reclocked = replayed_b300.replace(clock_hz=1.9e9)
    assert (
        replayed_b300_reclocked._rime_handle.provenance
        == b300_built.replace(clock_hz=1.9e9)._rime_handle.provenance
    )
    replayed_fields = {row[0] for row in replayed_b300_reclocked._rime_handle.provenance}
    assert "clocked.gather" not in replayed_fields and "clockMHz" not in replayed_fields
    assert "memory" in replayed_fields and "mem.dramBytesPerSec" in replayed_fields
    b300_restored = b300_built.replace(clock_hz=1.9e9).replace(clock_hz=b300_built.clock_hz)
    assert b300_restored._rime_handle == b300_built._rime_handle
    assert b300_restored._rime_handle.provenance != b300_built._rime_handle.provenance
    assert _stated.stated(b300_restored._rime_handle, "target") == _stated.stated(
        b300_built._rime_handle, "target"
    )
    assert _stated.stated(b300_restored, "target") == _stated.stated(b300_built, "target")
    assert tuning.decoded(tuning.encoded(fresh_view)) == h100
    priced_h100 = algebra_cost.pricing_key(h100)
    assert priced_h100.memory is None
    assert "clockMHz" in {row[0] for row in priced_h100._rime_handle.provenance}
    assert "memory" not in {row[0] for row in priced_h100._rime_handle.provenance}
    with pytest.raises(dataclasses.FrozenInstanceError):
        fresh_view.multiprocessors = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        del fresh_view.multiprocessors
    unpickled = pickle.loads(pickle.dumps(fresh_view))
    assert unpickled == h100 and hash(unpickled) == hash(h100)
    assert h100._rime_handle.semantic_key() != h100.replace(multiprocessors=114)._rime_handle.semantic_key()
    _assert_target_handle_legacy_pickle_and_provenance(h100)

    zero_limit = h100.replace(shared_limit=0)
    copied_limit = h100.__replace__(shared_limit=0)
    assert zero_limit == copied_limit
    assert zero_limit._rime_handle.provenance == copied_limit._rime_handle.provenance
    h100_prov = {row[0] for row in h100._rime_handle.provenance}
    zero_prov = {row[0] for row in zero_limit._rime_handle.provenance}
    assert zero_prov and zero_prov <= h100_prov and "clockMHz" in zero_prov
    assert "smemPerCtaMax" not in zero_prov and "shared_limit" not in zero_prov
    with pytest.raises(TypeError):
        vars(dataclasses)["replace"](h100, shared_limit=0)
    assert targets.shared_budget(zero_limit) == targets.SHARED_BUDGET
    assert zero_limit._rime_handle.shared_budget() == targets.SHARED_BUDGET

    _assert_target_clocked_codec_and_tmem_key(h100, generation.gpu_target("NVIDIA B200"))


def _assert_target_clocked_codec_and_tmem_key(
    h100: targets.GpuTarget, b200: targets.GpuTarget
) -> None:
    """Named Rust Measured/Clocked round-trip, 1-field B200 `tmem_load` semantic key and provenance
    invalidation, and sparse/legacy dict replay."""
    import rime as _rime

    handle = h100._rime_handle
    assert set(targets.Measured.__dataclass_fields__) == set(handle.measured[h100.device_kind])
    assert set(targets.Clocked.__dataclass_fields__) == set(b200._rime_handle.clocked[b200.device_kind])
    assert h100.part is not None
    no_l2 = h100.replace(
        measured={
            **h100.measured,
            h100.device_kind: dataclasses.replace(
                h100.part, copy=(1000e-9, 0.0), l2_bytes_per_second=None
            ),
        },
    )
    assert no_l2.copy_latency == (1000e-9, 0.0) and no_l2.l2_rate is None
    assert b200.tmem_load_latency is None
    assert targets.TARGETS["sm103"].tmem_load_latency is None

    # 1-field B200 tmem_load override changes semantic_key and retains unaffected provenance;
    # custom clocked.tmem_load provenance invalidates only when tmem_load changes.
    tmem_only_b200 = b200.replace(
        clocked={
            **b200.clocked,
            b200.device_kind: dataclasses.replace(b200.clocks, tmem_load=(9.0e-8, 2.5e-12)),
        }
    )
    assert tmem_only_b200.tmem_load_latency == (9.0e-8, 2.5e-12)
    assert tmem_only_b200._rime_handle.semantic_key() != b200._rime_handle.semantic_key()
    assert tmem_only_b200._rime_handle.provenance == b200._rime_handle.provenance
    assert _stated.stated(tmem_only_b200._rime_handle, "target") != _stated.stated(
        b200._rime_handle, "target"
    )
    assert _stated.stated(tmem_only_b200, "target") != _stated.stated(b200, "target")
    tmem_custom = _rime.TargetHandle(
        "sm100",
        "Custom B200",
        clocked={"Custom B200": dataclasses.replace(b200.clocks, tmem_load=(9.0e-8, 2.5e-12))},
        provenance=[("clocked.tmem_load", "measured", "Custom B200", "seconds", "bench")],
    )
    assert {
        row[0]
        for row in tmem_custom.replace(
            clocked={
                "Custom B200": dataclasses.replace(
                    b200.clocks, store=(1.2e-7, 3.0e-12), tmem_load=(9.0e-8, 2.5e-12)
                )
            }
        ).provenance
    } == {"clocked.tmem_load"}
    assert {
        row[0]
        for row in tmem_custom.replace(
            clocked={"Custom B200": dataclasses.replace(b200.clocks, tmem_load=(1.1e-7, 3.0e-12))}
        ).provenance
    } == set()
    retimed_clocks = dataclasses.replace(
        b200.clocks,
        store=(1.2e-7, 3.0e-12),
        store_reduce=(1.5e-7, 4.0e-12),
        gather=(2.0e-7, 5.0e-12),
        tmem_load=(9.0e-8, 2.5e-12),
    )
    retimed_b200 = b200.replace(clocked={**b200.clocked, b200.device_kind: retimed_clocks})
    assert retimed_b200.store_latency == (1.2e-7, 3.0e-12)
    assert retimed_b200.store_reduce_latency == (1.5e-7, 4.0e-12)
    assert retimed_b200.gather_latency == (2.0e-7, 5.0e-12)
    assert retimed_b200.tmem_load_latency == (9.0e-8, 2.5e-12)
    copy_chain = facts.Work(chains=(facts.Chain(copies=1, copy_bytes=4096, stages=2),))
    assert facts.chained(copy_chain, no_l2) == 1000e-9 / 2
    store_chain = facts.Work(chains=(facts.Chain(stores=1, store_bytes=1000, stages=2),))
    assert facts.chained(store_chain, retimed_b200) == 1.2e-7 + 3.0e-12 * 1000.0

    # Replaying a pre-tmem_load Clocked dict or sparse Measured dict defaults omitted fields while
    # emitting the full field table and still rejecting unknown keys, wrong types, and non-like objects.
    legacy_clocked = dict(b200._rime_handle.clocked[b200.device_kind])
    legacy_clocked.pop("tmem_load")
    replayed_clocked = _rime.TargetHandle(
        "sm100", b200.device_kind, clocked={b200.device_kind: legacy_clocked}
    )
    assert set(replayed_clocked.clocks()) == set(targets.Clocked.__dataclass_fields__)
    assert replayed_clocked.clocks() == b200._rime_handle.clocks()
    replayed = _rime.TargetHandle(
        "sm100",
        b200.device_kind,
        clocked={b200.device_kind: legacy_clocked},
        measured={b200.device_kind: {"fixed": 1.25e-6}},
    )
    assert set(replayed.clocks()) == set(targets.Clocked.__dataclass_fields__)
    assert replayed.clocks() == b200._rime_handle.clocks()
    replayed_part = replayed.part()
    assert replayed_part is not None
    assert set(replayed_part) == set(targets.Measured.__dataclass_fields__)
    assert replayed_part.get("fixed") == 1.25e-6 and replayed_part.get("summed_walks") is False
    assert replayed_part.get("loaded_clock") is None
    target_handle = vars(_rime)["TargetHandle"]
    with pytest.raises(TypeError):
        target_handle("sm100", b200.device_kind, clocked={b200.device_kind: {**legacy_clocked, "bogus": 1.0}})
    with pytest.raises(TypeError):
        target_handle("sm100", b200.device_kind, measured={b200.device_kind: {"bogus": 1.0}})
    with pytest.raises(TypeError):
        target_handle("sm100", b200.device_kind, measured={b200.device_kind: {"summed_walks": None}})
    with pytest.raises(AttributeError):
        target_handle("sm100", b200.device_kind, clocked={b200.device_kind: object()})
