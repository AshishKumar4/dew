"""Dew's side of the pinned rime wheel (`dew._rime`): the catalog and prices Dew reads from it, without JAX,
the calibration it fits through it, and the codecs, statements and digests that keep them."""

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


def test_configs_priced_alike_are_all_kept() -> None:
    """Two configs of one certain price tie: each is as likely the best, both are kept, and the first is
    taken; an uncertain third beside them drops neither."""
    det_a = facts.ResidualEstimate.from_lognormal(1.0e-4, math.log(1.0e-4), 0.0)
    det_b = facts.ResidualEstimate.from_lognormal(1.0e-4, math.log(1.0e-4), 0.0)
    tied = facts.select_candidates([det_a, det_b], min_prob_best=0.05, num_draws=64, seed=0)
    assert tied.prob_best == [1.0, 1.0] and tied.shortlist == [0, 1] and tied.best_regret_index == 0
    stoch = facts.ResidualEstimate.from_lognormal(1.0e-4, math.log(1.0e-4), 0.25)
    mixed = facts.select_candidates([det_a, det_b, stoch], min_prob_best=0.05, num_draws=256, seed=11)
    assert mixed.prob_best[0] == mixed.prob_best[1] and 0 in mixed.shortlist and 1 in mixed.shortlist


def test_a_device_reads_its_own_skus_calibration() -> None:
    """A device's name names its SKU, one whose clock is unpinned only where asked, an unknown one none; a
    calibrated family's price moves off the physics and an uncalibrated one's is the physics."""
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


def test_a_launch_of_unstated_shared_memory_is_not_one_of_none() -> None:
    """A launch's shared memory reaches the calibration as stated: unknown is left out, zero is zero (row
    18984)."""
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


def test_the_calibrator_reads_features_only_where_it_learned_them() -> None:
    """A calibration fitted on launches' features is read for the SKU and family it had enough of, priced by
    rime as they were, and nowhere else; contradictory provenance, demands a GPU does not serve and a stored
    model of another width raise."""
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


def test_a_launchs_shared_memory_is_what_mosaic_allocates() -> None:
    """An A100's launch states the shared memory a block Mosaic GPU's own estimator gives it, a staged
    product's and a row reduction's, whose scratch raises its peak (row 19242)."""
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
    cal = facts.ResidualCalibrator.fit([
        ("b200", "gemm", 1.0e-4, 1.24e-4), ("gh200", "gemm", 1.0e-4, 0.76e-4)])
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


def test_rust_free_primitives_and_traced_sm100_tmem_load() -> None:
    """Primitive category tables and zero-cost classification are owned exclusively by Rust.
    Verifies single-source category derivation, qualifies a real traced Blackwell SM100
    accumulator read (`plgpu.async_load_tmem`)."""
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


def test_a_tpus_shifted_rows_are_right_and_priced_free() -> None:
    """A TPU bundle's rows shifted within their period (`row_shifted`): the rows a shift brings in are zero,
    the rest the tile's, and its `roll` costs nothing."""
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


def test_a_target_pickled_by_fields_loads_as_the_handle_backed_one() -> None:
    """A `GpuTarget` pickled before its facts moved to rime, by its field dictionary, loads equal."""
    h100 = targets.TARGETS["sm90"]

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


def test_a_custom_targets_provenance_drops_only_what_a_change_touches() -> None:
    """A custom handle's provenance of a store, a link and a peak, one of a dotted MIG device among them: a
    replaced fact drops its own source and keeps the others', across a pickle; an unknown or an ambiguous
    field raises unless its dependency is named."""
    import rime as _rime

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


def test_a_code_digest_covers_the_rime_names_it_takes_and_the_packaged_calibration(monkeypatch) -> None:
    """`dew._code.code_digest` moves with the sources of the rime names its code takes (its wheel's
    `rime/parts.json`) and the packaged calibrations for code that reaches them, and with no other: a release
    of rime that changed neither keeps what a store holds (row 19743)."""
    from dew import _code
    from dew.algebra.stored import DERIVING

    targets_mods = _code.closure("dew.nn.kernels.targets")[0]
    stored_mods = [
        m
        for m in _code.closure("dew.algebra.derive")[0]
        if any(m == name or m.startswith(f"{name}.") for name in DERIVING)
    ]
    pure_mods = _code.closure("dew._records")[0]
    parts = _code._rime_parts()

    def moved(name: str) -> list[bool]:
        def digests() -> list[str]:
            _code.whole_digest.cache_clear()
            return [*map(_code._digest, (targets_mods, stored_mods, pure_mods)), _code.whole_digest()]

        before = digests()
        with monkeypatch.context() as released:
            released.setattr(_code, "_rime_parts", lambda: parts | {name: "0" * 64})
            after = digests()
        _code.whole_digest.cache_clear()
        return [one != other for one, other in zip(before, after, strict=True)]

    assert _code.code_digest("dew.nn.kernels.targets") == _code._digest(targets_mods)
    assert moved("TargetHandle") == [True, True, False, True]
    assert moved("algebra_store_encode") == [False, True, False, True]
    assert moved("inspect_cubin_bytes") == [False, False, False, True]
    _assert_packaged_calibrator_in_code_digest(monkeypatch, stored_mods)


def test_a_target_is_a_view_of_its_rime_handle() -> None:
    """A `GpuTarget` reads its facts from its handle, is frozen, and equals itself through a pickle, the
    tuner's codec and a statement; a replaced fact changes its key and drops that fact's provenance alone, and
    one put back restores the target but not its source."""
    from dew import _code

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


def test_a_targets_clocked_facts_replace_and_replay_by_name() -> None:
    """Named Rust Measured/Clocked round-trip, 1-field B200 `tmem_load` semantic key and provenance
    invalidation, and sparse/legacy dict replay."""
    import rime as _rime

    h100, b200 = targets.TARGETS["sm90"], generation.gpu_target("NVIDIA B200")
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
