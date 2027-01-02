"""Dew's side of the pinned rime wheel (`dew._rime`): the catalog and prices Dew reads from it, without JAX,
the calibration it fits through it, and the codecs, statements and digests that keep them."""

from __future__ import annotations

import dataclasses
import json
import math
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_computes_the_oracle

from dew import _stated
from dew._rime import facts, op_work
from dew.nn.kernels import generation, targets, value_json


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
    `value_json.encoded`/`decoded`, `_stated.config_key`, and `_stated.stated`."""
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

    # Schedule pricing through Rust's Fused schedule and direct facts calls.
    h100_walk = facts.walked(total, h100)
    b200_walk = facts.walked(total, b200)
    assert h100_walk > 0.0 and b200_walk > 0.0
    assert facts.Fused(h100)(total) > 0.0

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

    # Persistence & canonicalization across pickle, tuning JSON, `_stated.config_key`, and `_stated.stated`.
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
        assert value_json.decoded(value_json.encoded(sample)) == sample
        assert _stated.config_key("dew.test.facts.v1", sample, "rime_facts") == _stated.config_key(
            "dew.test.facts.v1", pickle.loads(pickle.dumps(sample)), "rime_facts"
        )
        assert _stated.stated(sample, "rime_facts") == _stated.stated(
            pickle.loads(pickle.dumps(sample)), "rime_facts"
        )
    assert pickle.loads(pickle.dumps(h100)) == h100
    assert _stated.stated(h100, "rime_facts") == _stated.stated(
        pickle.loads(pickle.dumps(h100)), "rime_facts"
    )


def test_a_target_with_overrides_round_trips_through_a_records_json_with_its_provenance():
    """A target a record stores (`value_json`: a kept lowering's, a restart's), one whose facts were
    overridden (`replace`), reads back the target it was, its semantic key, facts and provenance, through
    Rime's versioned state of it (`TargetHandle.to_state_dict`), as its pickle does; a record an earlier Dew
    wrote of its constructor's arguments reads back the same (the Pass-1 audit's target codec)."""
    def handle(target) -> facts.TargetHandle:
        return target if isinstance(target, facts.TargetHandle) else target._rime_handle

    h100 = generation.gpu_target("NVIDIA H100 80GB HBM3").replace(multiprocessors=1)
    for target in (h100, h100._rime_handle):
        stored = value_json.encoded(target)
        assert isinstance(stored, dict) and "state" in stored and "args" not in stored, stored
        read = value_json.decoded(stored)
        assert read == target and handle(read).to_state_dict() == handle(target).to_state_dict()
        assert handle(pickle.loads(pickle.dumps(target))).to_state_dict() == handle(target).to_state_dict()
        earlier = {**{key: value for key, value in stored.items() if key != "state"},
                   "args": value_json.encoded(handle(target).__reduce__()[1])}
        assert value_json.decoded(earlier) == target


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
