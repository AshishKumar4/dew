"""Dew's side of the pinned rime wheel (`dew._rime`): the catalog and prices Dew reads from it, without JAX,
the calibration it fits through it, and the codecs, statements and digests that keep them."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rime
from process_support import fresh
from reference_error import assert_computes_the_oracle

from dew import _keys, _stated
from dew._rime import cost as algebra_cost, facts, op_work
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

device = targets_mod.named_target("NVIDIA GB200")
print(json.dumps(["jax" in sys.modules or "jaxlib" in sys.modules, device.bf16_peak]))
"""


def test_facts_and_targets_load_without_jax(tmp_path) -> None:
    """The CPU-only reference process can resolve and price a GPU without importing JAX."""
    repo_root = Path(__file__).resolve().parents[1]
    loaded, peak = fresh(_ZERO_JAX_LOAD, str(repo_root), platforms="cpu", cache_dir=tmp_path / "xla")
    assert not loaded and peak == generation.gpu_target("b200").bf16_peak


def test_target_catalog_strict_legality_and_sku_selectors() -> None:
    """The generation determines legality. Device names select a specific part within it."""
    import dew

    for sm in ("sm87", "sm90", "sm103", "sm110", "sm121"):
        assert targets.architecture(sm) is not None
    for sm in ("sm90", "sm103"):
        assert targets.capability(sm) == targets.capability(sm + "a") == divmod(int(sm[2:]), 10)
    for unknown in ("sm91", "sm109", "sm150", "sm200"):
        assert targets.architecture(unknown) is None, unknown

    for identifier, sku, isa in (("NVIDIA H100 PCIe", "h100-pcie", "sm_90a"),
                                 ("NVIDIA H100 NVL", "h100-nvl", "sm_90a"),
                                 ("NVIDIA A100-SXM4-80GB", "a100-80", "sm_80")):
        named = dew.gpu_facts(identifier)
        source = facts.target_by_sku(sku, isa)
        assert named.part == identifier and named.generation == source.generation
        assert (named.multiprocessors, named.clock_hz, named.memory_bandwidth) == (
            source.multiprocessors, source.clock_hz, source.memory_bandwidth)
        assert named.dense_peaks == generation.gpu_target(sku).peaks


@pytest.mark.parametrize("kind, sku", [("NVIDIA GB200", "b200"), ("NVIDIA GB300", "b300")])
def test_a_grace_gpu_keeps_its_link_when_priced_as_its_compute_part(kind, sku) -> None:
    """A named part's compute rates survive selection, compilation overrides and a cache round trip."""
    import dew
    from dew.telemetry.instrumentation import StepFlops
    from dew.training.memory import streamed_price

    compute = generation.gpu_target(sku)
    public = dew.gpu_facts(kind)
    assert public.part == kind and public.dense_peaks == compute.peaks
    build = generation.built_target(public.generation, device_kind=kind)
    restored = tuning.decoded(tuning.encoded(build))
    assert isinstance(restored, targets.GpuTarget) and restored.device_kind == kind
    assert restored.part == compute.part and restored.clocks == compute.clocks
    step = streamed_price(StepFlops(1e12, 2e12), restored, jnp.bfloat16, 4096, 0.0)
    assert step.compute == 2e12 / compute.peaks["bf16"]
    assert step.link == 3 * 4096 / compute.host_links[kind]


def test_gpu_names_select_a_whole_part_before_pricing():
    """The first digits of a different product cannot stand in for the requested part."""
    import dew
    from dew.training.memory import dense_rate

    for name, generation_name in (("NVIDIA A10-24GB", "sm86"), ("NVIDIA A100", "sm80"),
                                  ("NVIDIA A100-PCIE-40GB", "sm80"), ("NVIDIA L4 24GB", "sm89")):
        facts = dew.gpu_facts(name)
        built = generation.built_target(generation_name, device_kind=name)
        assert facts.generation == generation_name and facts.part == name
        assert dense_rate(built, jnp.bfloat16) == dew.gpu_facts(generation_name).dense_peaks["bf16"]
    with pytest.raises(ValueError):
        dew.gpu_facts("NVIDIA L40S")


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
    learnt family's price moves off the physics, every pinned price is no less than the launches' physics
    bound, and a GPU without pinned facts is quoted at its analytic price."""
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
    for device in ("NVIDIA B200", "NVIDIA B300 SXM6 AC", "NVIDIA H100 80GB HBM3"):
        sku = facts.sku_for_device(device, pinned_only=True)
        physics, _ = facts.extract_residual_features(sku, [sample_launch], rime_seconds=1.0e-9)
        assert facts.calibrated_seconds(device, "attention", [sample_launch], 1.0e-9) >= physics
    assert facts.calibrated_seconds("Tesla T4", "attention", [sample_launch], 1.0e-4) == 1.0e-4


def test_a_silicon_probe_leaves_out_only_its_rate_out_of_range(caplog: pytest.LogCaptureFixture) -> None:
    """A probed DRAM rate a thousandth of the part's is left out with a warning naming it, and the L2 and
    tensor rates probed beside it, in range, still scale the profile."""
    bounds = rime.facts_sku_bounds_summary("b300")
    hz = bounds["clock_mhz"] * 1e6
    with caplog.at_level(logging.WARNING, logger=facts.__name__):
        profile = facts.validated_silicon_profile(
            "NVIDIA B300 SXM6 AC",
            dram_bytes_per_s=bounds["dram_bytes_per_cycle"] * hz / 1000,
            l2_bytes_per_s=0.9 * bounds["l2_bytes_per_cycle"] * hz,
            tensor16_flops_per_s=0.8 * 2 * bounds["tensor_macs_16_per_cycle"] * hz,
        )
    assert profile is not None and profile.dram_scale == 1.0
    assert round(profile.l2_scale, 9) == 0.9 and round(profile.tensor_scale, 9) == 0.8
    assert any("dram_bytes_per_s" in record.getMessage() for record in caplog.records)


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
    names = facts.RESIDUAL_FEATURE_NAMES
    priced, tensor16, narrow, tf32, intensity, occupancy, narrow_share = map(names.index, (
        "rime_priced", "share_tensor16", "share_tensor_narrow", "share_tf32", "log_intensity_over_balance",
        "occupancy_threads", "narrow_tensor_share"))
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
    assert lean_s > 0.0 and len(rime_low_f) == len(names) and all(math.isfinite(v) for v in rime_low_f)
    assert rime_low_f[priced] == 1.0 and rime_high_f[priced] == 1.0 and fallback_high_f[priced] == 0.0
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
    assert tf32_s > 0.0 and tf32_f[tensor16] == 0.0 and tf32_f[tf32] > 0.999 and tf32_f[intensity] > 0.0
    k96_s, k96_f = facts.extract_residual_features(
        "b300",
        [{"work": facts.Work(nvfp4_k96_flops=1.0e15), "programs": 148, "resident": 1, "warps": 8.0}],
    )
    assert k96_s > 0.0 and k96_f[narrow] > 0.999 and k96_f[narrow_share] > 0.999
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
    assert het_f[occupancy] == 0.5

    # Public default extractor -> fit (5-tuples) -> predict (default args): provenance flows
    # unambiguously from `features[rime_priced]` with zero caller-supplied boolean required.
    gbdt_obs: list[tuple[str, str, float, float, list[float]]] = (
        [("b200", "gemm", 1.0e-4, 0.85e-4, rime_low_f) for _ in range(10)]
        + [("b200", "gemm", 1.0e-4, 1.65e-4, rime_high_f) for _ in range(10)]
        + [("b200", "recurrence", 1.0e-4, 1.2e-4, rime_low_f) for _ in range(3)]
        + [("b200", "rows", fb_lean_s, fb_lean_s * 1.5, fallback_high_f) for _ in range(10)]
    )
    gated = facts.ResidualCalibrator.fit(gbdt_obs)
    assert gated.has_gbdt and gated.feature_dim == len(names)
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


def test_native_work_pricing_schedules_and_persistence_seams() -> None:
    """Native Rust `Work`/`Chain`/`Rates`/`UnitSeconds`/`Serial`/`Multiprocessor` values preserve
    pricing semantics, handle modified `GpuTarget` copies cleanly, and round-trip through pickle,
    `tuning.encoded`/`decoded`, `_keys.plain_key`, and `_stated.stated`."""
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

    # Schedule pricing via dew._rime.cost (delegating to Rust Fused/Walk) and direct facts calls.
    h100_walk = facts.walked(total, h100)
    b200_walk = facts.walked(total, b200)
    assert h100_walk > 0.0 and b200_walk > 0.0
    assert algebra_cost.Walk(h100)(total) == h100_walk
    assert facts.Fused(h100)(total) > 0.0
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
        assert _keys.plain_key(sample) is not None
        assert _stated.stated(sample, "rime_facts") == _stated.stated(
            pickle.loads(pickle.dumps(sample)), "rime_facts"
        )
    assert pickle.loads(pickle.dumps(h100)) == h100
    assert _stated.stated(h100, "rime_facts") == _stated.stated(
        pickle.loads(pickle.dumps(h100)), "rime_facts"
    )


def test_triton_pricing_reads_the_executed_grid_and_live_tiles():
    """Price a launch with no auxiliary template count, as a tuning sweep does, and the XLA work around it
    apart from it."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    from dew._rime import triton
    from dew.nn import programs
    from dew.nn.kernels import tuning_run

    def price(warps, width, blocks=1):
        spec = jax.ShapeDtypeStruct((blocks, width), jnp.float32)
        tile = pl.BlockSpec((1, width), lambda i: (i, 0))

        def chain(x, y):
            value = x[...]
            for _ in range(64):
                value = value * value + 1.0
            y[...] = value

        run = pl.pallas_call(chain, out_shape=spec, grid=(blocks,), in_specs=(tile,), out_specs=tile,
                             compiler_params=pltriton.CompilerParams(num_warps=warps))
        traced = jax.make_jaxpr(run)(spec)
        kernel, = (eq for eq in traced.jaxpr.eqns if eq.primitive in programs.NATIVE_KERNELS)
        target = generation.gpu_target()
        launch = triton.launch(kernel, target)
        assert launch is not None
        priced = tuning_run._priced(run, (spec,))
        assert priced is not None and priced.native.seconds == facts.quote_emitted([launch], target).seconds
        # XLA's add before the launch and its sum after are two fusions of its own, bound by memory.
        around = tuning_run._priced(lambda x: jnp.sum(run(x + 1.0), axis=-1), (spec,))
        assert around is not None and around.native == priced.native and not priced.mixed
        shares = around.xla.features
        assert around.xla.launches == 2 and shares is not None and shares[0] == max(shares[:8]) > 0, around
        return priced.seconds, launch

    with generation.assumed("sm90"):
        one, narrow = price(1, 1024)
        eight, wide = price(8, 1024)
        _, doubled = price(8, 2048)
        _, grid = price(8, 1024, blocks=3)
    assert one > eight > 0 and narrow.resident > wide.resident
    assert doubled.live[0] == 2 * wide.live[0] > 0
    assert grid.work.device_bytes == 3 * wide.work.device_bytes == 2 * 3 * 1024 * 4
    assert grid.work.operations == 3 * wide.work.operations > 0


def test_triton_charges_only_the_slices_each_mamba_chunk_reads():
    """The chunks partition all three input streams. Only the head rates are read by every chunk."""
    from dew._rime import triton
    from dew.nn import programs
    from dew.nn.kernels import mamba_ssd

    heads, chunk = 32, 64
    config = mamba_ssd.Tiles(16, 0, 0, 4, 3)

    def backward(*arrays):
        return mamba_ssd.ChunkCumsumBwd()._fwd(*arrays, chunk=chunk, config=config,
                                                 interpret=False, exact_sums=False)[0]

    with generation.assumed("sm90"):
        for length in (512, 4096):
            first = jax.ShapeDtypeStruct((1, heads, length), jnp.float32)
            rows = jax.ShapeDtypeStruct((1, length, heads), jnp.float32)
            rates = jax.ShapeDtypeStruct((heads,), jnp.float32)
            traced = jax.make_jaxpr(backward)(first, first, rows, rates)
            kernel, = (eq for eq in programs.equations(traced.jaxpr)
                       if eq.primitive in programs.NATIVE_KERNELS)
            launch = triton.launch(kernel, generation.gpu_target())
            assert launch is not None
            assert launch.work.l2_bytes == (length // chunk - 1) * heads * 4
            assert launch.work.device_bytes == (4 * length + 1 + length // chunk) * heads * 4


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


def test_a_code_digest_covers_the_rime_names_it_takes(monkeypatch) -> None:
    """`dew._code.code_digest` moves with the sources of the rime names its code takes, as its wheel states
    them (`rime/parts.json`), and with no other: a release of rime that changed none keeps what a store holds
    (row 19743)."""
    from dew import _code
    from dew.algebra.stored import DERIVING

    monkeypatch.delenv("DEW_CODE_ID", raising=False)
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
    assert moved("algebra_store_write_file") == [False, True, False, True]
    assert moved("algebra_plan_contraction_sums") == [False, True, False, True]
    assert moved("inspect_cubin_bytes") == [False, False, False, True]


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
    priced_h100 = targets.pricing_key(h100)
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

    # Older records omitted optional fields. Retain their actual latency, even when the catalog changes.
    legacy_clocked = {"barrier": 1.75e-7}
    replayed = _rime.TargetHandle(
        "sm100", b200.device_kind, clocked={b200.device_kind: legacy_clocked},
        measured={b200.device_kind: {"fixed": 1.25e-6}},
    )
    legacy = targets.GpuTarget._from_handle(replayed)
    assert legacy.clocks == targets.Clocked(barrier=1.75e-7)
    assert legacy.part == targets.Measured(fixed=1.25e-6)
    target_handle = vars(_rime)["TargetHandle"]
    with pytest.raises(TypeError):
        target_handle("sm100", b200.device_kind, clocked={b200.device_kind: {**legacy_clocked, "bogus": 1.0}})
    with pytest.raises(TypeError):
        target_handle("sm100", b200.device_kind, measured={b200.device_kind: {"bogus": 1.0}})
    with pytest.raises(TypeError):
        target_handle("sm100", b200.device_kind, measured={b200.device_kind: {"summed_walks": None}})
    with pytest.raises(AttributeError):
        target_handle("sm100", b200.device_kind, clocked={b200.device_kind: object()})


@pytest.mark.parametrize("generation_name", ["sm80", "sm90", "sm120"])
def test_a_template_walks_span_is_priced_at_its_gpus_kernel_step(generation_name):
    """A tile walk's span is priced at its GPU's in-kernel step, so no walk is free (row 4080)."""
    target = generation.gpu_target(generation_name)
    step = facts.walked(facts.Work(flops=1.0, span=1), target)
    assert facts.walked(facts.Work(flops=1.0, span=10_000), target) == 10_000 * step > 0


def test_a_template_walks_chain_is_priced_at_its_parts_measured_latencies():
    """A walk waits for dependent products, barriers and cold copies at the measured latencies
    (rows 4123, 12371)."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    assert target.clocks.product and target.clocks.barrier and target.copy_latency, "a GH200's latencies"
    (fixed, per_column), barrier = target.clocks.product, target.clocks.barrier
    chain = facts.Chain(span=1, products=4, columns=4 * 128, barriers=2)
    chained = facts.walked(facts.Work(flops=1.0, chains=(chain,)), target)
    spanned = facts.walked(facts.Work(flops=1.0, span=1), target)
    # Its span's one reduction at the die's step, none where the GH200's own is unmeasured (row 14183).
    expected = (target.kernel_step_seconds or 0.0) + 4 * fixed + 512 * per_column + 2 * barrier
    assert_computes_the_oracle(np.float64(chained), np.float64(expected), "the chain's seconds", roundings=8)
    assert chained > 4 * spanned
    copied, per_byte = target.copy_latency
    cold = facts.Chain(span=1, products=4, columns=4 * 128, barriers=2, whole_copies=1,
                             whole_copy_bytes=32768)
    waited = facts.walked(facts.Work(flops=1.0, chains=(cold,)), target)
    assert_computes_the_oracle(np.float64(waited), np.float64(expected + copied + 32768 * per_byte),
                               "the cold copy's seconds", roundings=8)


def test_an_h100s_walk_waits_its_synchronous_products_and_fences_at_their_own_latencies():
    """An H100 walk's dependent synchronous warp products, each reading the last's accumulator, and the
    shared-memory fences of an accumulator restaged as the next product's operand, priced at the latencies
    measured for them (`Clocked.mma`, `Clocked.fence`), each a fact of its own beside a warpgroup product's: a
    recurrence's solve walking its merges, which were priced at nothing."""
    target = generation.gpu_target("NVIDIA H100 80GB HBM3")
    (mma_fixed, mma_per_column), (fence, per_byte) = target.mma_latency, target.fence_latency
    chain = facts.Chain(mma_products=23, mma_columns=23 * 64, fences=23, fence_bytes=23 * 8192)
    waited = facts.chained(facts.Work(flops=1.0, chains=(chain,)), target)
    expected = 23 * mma_fixed + 23 * 64 * mma_per_column + 23 * fence + 23 * 8192 * per_byte
    assert_computes_the_oracle(np.float64(waited), np.float64(expected), "the chain's seconds", roundings=8)
    assert waited > 0


@pytest.mark.parametrize("products", [2, 0], ids=["events-bound", "ring-bound"])
def test_a_copy_waited_whole_before_a_rings_walk_leaves_the_rings_stages_to_its_copies(products):
    """A copy waited whole before a ring's walk leaves the ring's stages to its copies, in either order (row
    14308); a ring of one stage is refused, and fewer than no whole copies wait none."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    copied, per_byte = target.copy_latency
    (fixed, per_column), barrier = target.clocks.product, target.clocks.barrier
    once = facts.Chain(whole_copies=1, whole_copy_bytes=8192)
    step = facts.Chain(products=products, columns=128 * products, barriers=1, copies=1, copy_bytes=8192,
                             stages=3)
    whole = copied + 8192 * per_byte
    events = 256 * (products * fixed + 128 * products * per_column + barrier)
    bounds = (whole + events, (256 * whole + whole + events) / 3)
    assert (bounds[0] > bounds[1]) == (products > 0)
    for path in (once.then(step.times(256)), step.times(256).then(once)):
        assert (path.stages, path.whole_copies, path.copies) == (3, 1, 256)
        assert_computes_the_oracle(np.float64(facts.chained(facts.Work(chains=(path,)), target)),
                                   np.float64(max(bounds)), "the path's seconds", roundings=8)
    with pytest.raises(ValueError):
        facts.Chain(copies=1, copy_bytes=8192)
    corrected = facts.Chain(barriers=1, whole_copies=-1, whole_copy_bytes=-8192)
    assert facts.chained(facts.Work(chains=(corrected,)), target) == barrier


def test_a_rings_stages_hide_a_tile_copy_its_steps_outlast():
    """A step of C seconds takes max(C, (L + C) / S) for a copy of L through S stages (row 4123)."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    copy = dataclasses.replace(target.part, copy=(1000e-9, 0.0))
    target = target.replace(measured={target.device_kind: copy})
    step = facts.Chain(products=4, columns=4 * 128)
    work = facts.walked(facts.Work(chains=(step,)), target)
    hidden = facts.Chain(products=4, columns=4 * 128, copies=1, stages=4)
    waited = hidden.replace(stages=2)
    assert facts.walked(facts.Work(chains=(hidden,)), target) == work
    waiting = facts.walked(facts.Work(chains=(waited,)), target)
    assert_computes_the_oracle(np.float64(waiting), np.float64((1000e-9 + work) / 2),
                               "the waited ring's step", roundings=4)


@pytest.mark.parametrize("generation_name", ["sm80", "sm90"])
def test_integer_operations_take_the_integer_units_rate(generation_name):
    """Integer operations run on the ALU at 64 a clock on sm80 and sm90, beside the fp32 lanes (row 5386)."""
    target = generation.gpu_target(generation_name)
    integers = facts.Work(integer_operations=64.0 * 10_000)
    alone = facts.walked(integers, target)
    assert_computes_the_oracle(np.float64(alone), np.float64(10_000 / target.loaded_clock_hz),
                               "integer work's seconds", roundings=4)
    assert facts.walked(integers + facts.Work(operations=128.0), target) == alone


def test_device_memory_is_priced_at_the_parts_measured_stream():
    """Device-memory bytes are priced at the part's measured stream, else its clocks' (row 3612)."""
    hopper = targets.TARGETS["sm90"]

    def memory_rate(device_kind, clocked):
        target = hopper.replace(device_kind=device_kind, memory_bandwidth=clocked)
        return facts.rates(target, device=True).device

    (measured,) = {memory_rate("NVIDIA GH200 480GB", clocked) for clocked in (4.0e12, 4.9e12)}
    assert measured is not None and measured < 4.0e12
    # A part no device reports (its kind the test's own), which no row's streams can name: its clocks'.
    assert memory_rate("a Hopper part no one measured", 2.0e12) == 2.0e12


@pytest.mark.parametrize("target_name", ["v5e", "v6e"])
def test_an_fp32_product_on_a_tpu_is_its_matrix_units_bf16_passes(target_name):
    """An fp32 product on a TPU is one, three or six bf16 passes by precision, all priced (row 7201)."""
    tpu = targets.TARGETS[target_name]

    def work(dtype, precision):
        made = op_work.product_work(1024, 1024, 1024, dtype=dtype, precision=precision, on=tpu)
        assert not any(facts.units(made, facts.rates(tpu, device=True))[1])
        return made.flops

    bf16 = work(jnp.bfloat16, None)
    assert [work(jnp.float32, precision) for precision in ("default", "high", "highest")] == [
        bf16, 3 * bf16, 6 * bf16]


def test_tpu_prices_device_rereads_at_memory_rate():
    """A TPU has no L2 cache: `facts.rates` prices `Work.l2_bytes` rereads at `target.memory_rate`."""
    for name in ("v5e", "v6e"):
        target = targets.TARGETS[name]
        assert target.memory_rate is not None
        reread = facts.units(facts.Work(l2_bytes=1 << 20), facts.rates(target, device=True))[0].device
        compulsory = facts.units(facts.Work(device_bytes=1 << 20), facts.rates(target, device=True))[0].device
        assert reread == compulsory > 0.0, (name, reread, compulsory)


def test_a_tpu_cores_copies_cost_it_only_where_its_program_waits_on_them():
    """A TPU core's copies from its HBM run beside its compute (`facts.overlapped`): of two programs of one
    vector work, the one copying for half its compute's time costs a v5e, a v6e and an H100 no more than the
    one copying a twentieth; a program waiting on a copy with nothing beside it (`Chain.exposed`) costs a TPU
    core that wait the more; and a TPU core's vector and transcendental work add, one sequencer issuing
    both."""
    def priced(target, **work) -> float:
        return facts.launch_seconds(facts.Work(operations=1 << 30, **work), 1, target)

    for name in ("v5e", "v6e", "sm90"):
        target = targets.TARGETS[name]
        at = facts.rates(target, device=True)
        computed = (1 << 30) / at.cuda
        lean, rich = (priced(target, device_bytes=int(share * computed * at.device)) for share in (0.05, 0.5))
        assert lean == rich, (name, lean, rich)
        if targets.tpu(target):
            waiting = [priced(target, chains=(facts.Chain(exposed=share * computed),))
                       for share in (0.25, 0.5)]
            assert priced(target) < waiting[0] < waiting[1], (name, waiting)
            assert priced(target) < priced(target, exponentials=int(0.5 * computed * at.special)), name


def test_a_tpu_walks_pieces_are_the_price_its_greedy_and_exact_extractions_both_read():
    """An algebra walk's pieces on a TPU core (`dew._rime.cost.Walk.pieces`), whose longest the exact
    extraction and its oracle minimize, are its tile's units as `facts.walked` prices them: its vector and
    transcendental work one piece, which a softmax tile takes both of, so both extractions read the greedy
    one's price."""
    work = facts.Work(operations=1 << 24, exponentials=1 << 22)
    for name in ("v5e", "v6e", "sm90"):
        target = targets.TARGETS[name]
        assert max(algebra_cost.Walk(target).pieces(work)) == facts.walked(work, target), name
