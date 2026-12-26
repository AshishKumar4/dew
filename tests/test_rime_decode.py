"""Rime's decode composites' contracts end to end (`dew._rime.composites`): a gated delta net's and
Mamba-2's decode on Rime's staged step against XLA's, the plain step past the staged step's plan, each
family's decode and the memory blend under a supplied total's consumer contract, and a delta decode compiled
a shard of rows at a time."""

from __future__ import annotations

import contextlib
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from reference_error import assert_rows_near

from dew._rime import composites
from dew.nn.kernels.lowered import kernel_calls, kernel_launches


def _check_gdn64_model_decode(supported: bool) -> None:
    """An FP32 64-wide GatedDeltaNet decode on Rime's staged step, named, against XLA's; a Mamba-2 step
    against XLA's."""
    from dew.nn import linear
    from dew.nn.inputs import MixerCall
    from dew.nn.kernels import generation

    gdn64 = linear.GatedDeltaNet(
        emb_features=64, num_k_heads=2, num_v_heads=2, head_k_dim=64, head_v_dim=64,
        conv_kernel=4, chunk_size=4, dtype=jnp.float32)
    x_tok = jax.random.normal(jax.random.key(19445), (2, 1, 64), jnp.float32) * 0.2
    gdn_vars = gdn64.init(jax.random.key(19445), x_tok)
    _, gdn_cache = gdn64.apply(gdn_vars, x_tok, MixerCall(decode=True), mutable=["cache"])
    gdn_stateful = {**gdn_vars, **gdn_cache}
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("data",))
    named = generation.chosen(delta_decode="rime") if supported else contextlib.nullcontext()
    with jax.set_mesh(mesh), generation.assumed("sm103"), named:
        gdn_lowered = jax.jit(
            lambda v, xi: gdn64.apply(v, xi, MixerCall(decode=True), mutable=["cache"]),
        ).lower(gdn_stateful, x_tok)
        gdn_out, gdn_after = gdn64.apply(
            gdn_stateful, x_tok, MixerCall(decode=True), mutable=["cache"])
    with jax.set_mesh(mesh), generation.assumed("sm103"), generation.chosen(delta_decode="xla"):
        ref_out, ref_after = gdn64.apply(
            gdn_stateful, x_tok, MixerCall(decode=True), mutable=["cache"])
    if supported:
        assert "recurrence_step_staged" in {call.name for call in kernel_calls(gdn_lowered)}
    assert_rows_near(
        np.asarray(gdn_out, np.float32), np.asarray(ref_out, np.float32), "gdn64_out", scaled=2e-2)
    assert_rows_near(
        np.asarray(gdn_after["cache"]["recurrent_state"], np.float32).reshape(-1, 64),
        np.asarray(ref_after["cache"]["recurrent_state"], np.float32).reshape(-1, 64),
        "gdn64_state", scaled=2e-2)

    from dew.nn.mixers import mamba2

    prng = jax.random.key(19449)
    ssd_x = jax.random.normal(prng, (2, 1, 2, 16), jnp.float32) * 0.2
    ssd_dt = jnp.full((2, 1, 2), 2.5, jnp.float32)
    ssd_a = -jnp.full((2,), 0.3, jnp.float32)
    ssd_b = jax.random.normal(jax.random.fold_in(prng, 1), (2, 1, 1, 16), jnp.float32) * 0.2
    ssd_c = jax.random.normal(jax.random.fold_in(prng, 2), (2, 1, 1, 16), jnp.float32) * 0.2
    ssd_d = jnp.full((2,), 0.4, jnp.float32)
    ssd_h = jax.random.normal(jax.random.fold_in(prng, 3), (2, 2, 16, 16), jnp.float32) * 0.1
    with jax.set_mesh(mesh), generation.assumed("sm103"):
        got_ssd, got_ssd_h = mamba2.decoded_ssd(ssd_x, ssd_dt, ssd_a, ssd_b, ssd_c, ssd_d, held=ssd_h)
    with jax.set_mesh(mesh), generation.assumed("sm103"), generation.chosen(delta_decode="xla"):
        ref_ssd, ref_ssd_h = mamba2.decoded_ssd(ssd_x, ssd_dt, ssd_a, ssd_b, ssd_c, ssd_d, held=ssd_h)
    assert_rows_near(
        np.asarray(got_ssd, np.float32).reshape(-1, 16),
        np.asarray(ref_ssd, np.float32).reshape(-1, 16), "mamba2_ssd_out", scaled=1e-4)
    assert_rows_near(
        np.asarray(got_ssd_h, np.float32).reshape(-1, 16),
        np.asarray(ref_ssd_h, np.float32).reshape(-1, 16), "mamba2_ssd_state", scaled=1e-4)


def _check_plain_rime_step() -> None:
    """A state past the staged step's plan (fp32, keys of 128 and values of 512 on an H100) takes the plain
    `rime.recurrence_step`, its meaning given the composite's attributes as every decomposition is, against
    `step_reference`."""
    from dew.nn import linear
    from dew.nn.kernels import generation, recurrence

    batch_size, heads = 2, 2
    prng = jax.random.key(42)
    log_g = -jnp.abs(jax.random.normal(jax.random.fold_in(prng, 4), (batch_size, heads), jnp.float32)) * 0.2
    beta = jax.nn.sigmoid(jax.random.normal(jax.random.fold_in(prng, 5), (batch_size, heads), jnp.float32))
    draw = functools.partial(jax.random.fold_in, prng)
    wide_state = jax.random.normal(draw(21), (batch_size, heads, 128, 512), jnp.float32) * 0.1
    wide_q, wide_k = (jax.random.normal(draw(at), (batch_size, heads, 128), jnp.bfloat16) * 0.2
                      for at in (22, 23))
    wide_v = jax.random.normal(draw(24), (batch_size, heads, 512), jnp.bfloat16)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("data",))
    with jax.set_mesh(mesh), generation.assumed("sm90"), generation.chosen(delta_decode="rime"):
        plain = functools.partial(linear.decode_step, linear.STEP, active=None)
        lowered = jax.jit(plain).lower(wide_state, wide_q, wide_k, wide_v, log_g, beta)
        assert "recurrence_step" in {call.name for call in kernel_calls(lowered)}
        got_out, got_state = plain(wide_state, wide_q, wide_k, wide_v, log_g, beta)
    ref_out, _, ref_state = recurrence.step_reference(linear.STEP, recurrence.Step(
        wide_state, query=wide_q, key=wide_k, value=wide_v, log_decay=log_g, beta=beta))
    assert_rows_near(np.asarray(got_out, np.float32), np.asarray(ref_out, np.float32),
                     "plain_out", scaled=2e-2)
    assert_rows_near(np.asarray(got_state, np.float32).reshape(-1, 512),
                     np.asarray(ref_state, np.float32).reshape(-1, 512), "plain_state",
                     scaled=2e-2)


def _check_recurrence_step_and_blend(supported: bool, monkeypatch) -> None:
    from dew.nn import linear, pass_rules
    from dew.nn.kernels import generation, norm_swiglu, recurrence

    hooks = linear.STEP
    batch_size, heads, key_dim, val_dim = 2, 2, 16, 16
    prng = jax.random.key(42)
    query = jax.random.normal(prng, (batch_size, heads, key_dim), jnp.bfloat16) * 0.2
    key_t = jax.random.normal(jax.random.fold_in(prng, 1), (batch_size, heads, key_dim), jnp.bfloat16) * 0.2
    value = jax.random.normal(jax.random.fold_in(prng, 2), (batch_size, heads, val_dim), jnp.bfloat16) * 0.2
    state = jax.random.normal(
        jax.random.fold_in(prng, 3), (batch_size, heads, key_dim, val_dim), jnp.float32) * 0.1
    log_g = -jnp.abs(jax.random.normal(jax.random.fold_in(prng, 4), (batch_size, heads), jnp.float32)) * 0.2
    beta = jax.nn.sigmoid(jax.random.normal(jax.random.fold_in(prng, 5), (batch_size, heads), jnp.float32))
    mask = jnp.asarray([True, False], dtype=jnp.bool_)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("data",))
    named = generation.chosen(delta_decode="rime") if supported else contextlib.nullcontext()
    # A linear memory's write-gated step (`memory.py`'s on a dot objective) beside the delta rule's: its
    # staged meaning reads its write gate as the launch does.
    write_gated = recurrence.Hooks(decay='scalar', delta=False, write_gate=True)
    with jax.set_mesh(mesh):
        with generation.assumed("sm103"):
            with named:
                for form, active in itertools.product((linear.STEP, write_gated), (None, mask)):
                    stepped = functools.partial(linear.decode_step, form, active=active)
                    lowered = jax.jit(stepped).lower(state, query, key_t, value, log_g, beta)
                    if supported:
                        assert "recurrence_step_staged" in {call.name for call in kernel_calls(lowered)}
                    got_out, got_state = linear.decode_step(
                        form, state, query, key_t, value, log_g, beta, active)
                    ref_out, _, ref_state = recurrence.step_reference(
                        form,
                        recurrence.Step(
                            state, query=query, key=key_t, value=value, log_decay=log_g, beta=beta,
                            active=active))
                    assert_rows_near(
                        np.asarray(got_out, np.float32), np.asarray(ref_out, np.float32),
                        "stepped_out", scaled=2e-2)
                    assert_rows_near(
                        np.asarray(got_state, np.float32), np.asarray(ref_state, np.float32),
                        "stepped_state", scaled=2e-2)
                    if active is not None:
                        np.testing.assert_array_equal(np.asarray(got_out[1]), 0.0)
                        np.testing.assert_array_equal(np.asarray(got_state[1]), np.asarray(state[1]))

            # Post31 / non-Rime fallback: narrow 16x16 GDN decode routes cleanly to step_reference
            # through `decode_step` instead of attempting Mosaic with 2 heads.
            with monkeypatch.context() as mp:
                mp.setattr(composites, "rime_composites_supported", lambda: False)
                fb_lowered = jax.jit(
                    lambda state_in, query_in, key_in, val_in, decay_in, write_in: linear.decode_step(
                        hooks, state_in, query_in, key_in, val_in, decay_in, write_in, None),
                ).lower(state, query, key_t, value, log_g, beta)
                assert not any(call.kind == "rime" for call in kernel_calls(fb_lowered))
                fb_out, fb_state = linear.decode_step(
                    hooks, state, query, key_t, value, log_g, beta, None)
                ref0_out, _, ref0_state = recurrence.step_reference(
                    hooks, recurrence.Step(
                        state, query=query, key=key_t, value=value, log_decay=log_g, beta=beta))
                assert_rows_near(
                    np.asarray(fb_out, np.float32), np.asarray(ref0_out, np.float32),
                    "post31_decode_out", scaled=2e-2)
                assert_rows_near(
                    np.asarray(fb_state, np.float32), np.asarray(ref0_state, np.float32),
                    "post31_decode_state", scaled=2e-2)

            f_shape = (batch_size, 1, heads, 128)
            fold_q = jax.random.normal(jax.random.fold_in(prng, 11), f_shape, jnp.bfloat16) * 0.2
            fold_k = jax.random.normal(jax.random.fold_in(prng, 12), f_shape, jnp.bfloat16) * 0.2
            fold_v = jax.random.normal(jax.random.fold_in(prng, 13), f_shape, jnp.bfloat16) * 0.2
            fold_h = jax.random.normal(
                jax.random.fold_in(prng, 14), (batch_size, heads, 128, 128), jnp.float32) * 0.1
            state_only = recurrence.Step(
                fold_h, query=fold_q, key=fold_k, value=fold_v,
                log_decay=log_g[:, None], beta=beta[:, None])
            lowered_fold = jax.jit(
                lambda op: recurrence.steps(hooks, op, last=True, outputs=False)
            ).trace(state_only).lower(lowering_platforms=("cuda",))
            fold_calls = kernel_calls(lowered_fold)
            fold_names = {call.name for call in fold_calls}
            # A fold writes the last state alone and no output, in Rime's staged step (rows 19786, 19792).
            assert "recurrence_step_staged" in fold_names, fold_calls
            assert not [call for call in fold_calls if call.kind == "mosaic_gpu"], fold_calls
            fold_out_leaves = jax.tree.leaves(lowered_fold.out_info)
            assert len(fold_out_leaves) == 1 and fold_out_leaves[0].shape == fold_h.shape, fold_out_leaves

        fold_out, _, fold_state = recurrence.steps(hooks, state_only, last=True, outputs=False)
        assert fold_out is None
        _, _, ref_fold = recurrence.step_reference(
            hooks, recurrence.Step(
                fold_h, query=fold_q[:, 0], key=fold_k[:, 0], value=fold_v[:, 0],
                log_decay=log_g, beta=beta))
        assert_rows_near(
            np.asarray(fold_state, np.float32).reshape(-1, 128),
            np.asarray(ref_fold, np.float32).reshape(-1, 128),
            "fold_state", scaled=2e-2)

    lanes = jax.random.normal(jax.random.fold_in(prng, 6), (4, 2, 8, 32), jnp.bfloat16)
    mixing = jax.nn.softmax(
        jax.random.normal(jax.random.fold_in(prng, 7), (2, 8, 4, 4), jnp.float32), axis=-1)
    rate = jax.nn.sigmoid(jax.random.normal(jax.random.fold_in(prng, 8), (2, 8, 4), jnp.float32))
    cotangent = jax.random.normal(jax.random.fold_in(prng, 10), lanes.shape, jnp.bfloat16)
    # The total in the lanes' dtype, and in f32 beside bf16 lanes: each gradient in its operand's dtype.
    for total_dtype in (jnp.bfloat16, jnp.float32):
        total = jax.random.normal(jax.random.fold_in(prng, 9), (2, 8, 32), total_dtype)
        out_r, pull_r = jax.vjp(
            lambda lanes_in, mix_in, rate_in, total_in: norm_swiglu.memory_blend(
                lanes_in, mix_in, rate_in, total_in, pass_rules.mixed_lanes),
            lanes, mixing, rate, total)
        out_x, pull_x = jax.vjp(pass_rules.mixed_lanes, lanes, mixing, rate, total)
        name = jnp.dtype(total_dtype).name
        assert_rows_near(np.asarray(out_r, np.float32), np.asarray(out_x, np.float32), f"blend_out_{name}",
                         scaled=2e-2)
        pulled = pull_r(cotangent)
        assert [each.dtype for each in pulled] == [each.dtype for each in (lanes, mixing, rate, total)]
        for idx, (got, want) in enumerate(zip(pulled, pull_x(cotangent), strict=True)):
            assert_rows_near(np.asarray(got, np.float32), np.asarray(want, np.float32),
                             f"blend_grad_{idx}_{name}", scaled=3e-2)


def test_rime_supplied_total_fusion_decode_and_blend_contracts(monkeypatch):
    """The supplied-total consumer contract (a pinned rms_norm='rime' through squared_product), each family's
    Rime launch named at its geometries taking the call (a [4, 4] Sinkhorn, a 12-lane memory blend, sm90/sm103
    routed sums, an FP32 64-wide GDN decode against XLA's), decode on XLA where the host has no Rime
    composites, and shared memory-blend backward parity. The 8192-expert router and the 24-channel conv are
    their public flows' (router_matrix's cells, test_short_conv's narrow conv on Rime). Which kernel a call
    takes unnamed is its selector's measured choice, not this test's."""
    from dew.nn import linear
    from dew.nn.kernels import generation, norm_swiglu, projections, routed, selection, short_conv
    from dew.nn.norms import RMSNorm

    supported = composites.rime_composites_supported()
    with generation.assumed("sm103"):
        x_spec = jax.ShapeDtypeStruct((64, 128), jnp.bfloat16)
        w_spec = jax.ShapeDtypeStruct((128,), jnp.bfloat16)
        # Rime's row norm reads a supplied sum of squares (`has_total`); Pallas's launch, a collapsed read's
        # alone, none.
        assert not norm_swiglu.consumes_supplied_total("pallas", x_spec, w_spec, jnp.bfloat16)
        assert norm_swiglu.consumes_supplied_total("rime", x_spec, w_spec, jnp.bfloat16) == supported
        sand_rows = jax.ShapeDtypeStruct((4096, 2048), jnp.bfloat16)
        sand_w = jax.ShapeDtypeStruct((2048, 2048), jnp.bfloat16)
        sand_norm = RMSNorm(implementation="auto")
        sand_req = sand_norm.apply(
            {"params": {"scale": jnp.ones((2048,), jnp.float32)}}, sand_rows, method=sand_norm.square_read)
        assert sand_req is not None
        with jax.default_matmul_precision("tensorfloat32"), generation.chosen(gemm_epilogue="fused"):
            # Rime's element programs support `output_summed` (`fused_gemm.SUMMED`), so both projections
            # emit partial sums of squares beside their product whenever Rime composites are available.
            fused_res = jax.eval_shape(
                lambda x_in, m_in: projections.squared_product(x_in, m_in, None, sand_req, precision=None),
                sand_rows, sand_w)
            if supported:
                assert fused_res is not None
                assert fused_res.rows.shape == (4096, 2048) and fused_res.total.shape == (4096, 1)
            else:
                assert fused_res is None
        if supported:
            with (jax.default_matmul_precision("tensorfloat32"),
                  generation.chosen(gemm_epilogue="fused", rms_norm="rime")):
                rime_res = jax.eval_shape(
                    lambda x_in, m_in: projections.squared_product(
                        x_in, m_in, None, sand_req, precision=None),
                    sand_rows, sand_w)
                assert rime_res is not None
                assert rime_res.rows.shape == (4096, 2048) and rime_res.total.shape == (4096, 1)
            with generation.chosen(rms_norm="rime"):
                assert norm_swiglu.consumes_supplied_total("auto", x_spec, w_spec, jnp.bfloat16)
                assert norm_swiglu.rms_kernel(
                    "auto", x_spec, w_spec, jnp.bfloat16, fp32_statistics=True) == "rime"
            assert norm_swiglu.gated_rms_kernel(
                "rime", x_spec, x_spec, w_spec, jnp.bfloat16, "silu",
                form="gate first, rounded") == "rime"

        sk4 = jax.ShapeDtypeStruct((8, 4, 4), jnp.float32)
        sk12 = jax.ShapeDtypeStruct((8, 12, 12), jnp.float32)
        sk_bad = jax.ShapeDtypeStruct((8, 4, 8), jnp.float32)
        assert norm_swiglu.sinkhorn_kernel("auto", sk_bad, 4, 1e-6) != "rime"
        if supported:
            assert norm_swiglu.sinkhorn_kernel("rime", sk4, 4, 1e-6) == "rime"
            assert norm_swiglu.sinkhorn_kernel("auto", sk12, 4, 1e-6) == "rime"
            narrow_conv = short_conv.ConvCase(
                whole=True, shape=(2, 16, 24), dtype=np.dtype(jnp.bfloat16), out=np.dtype(jnp.bfloat16),
                taps=4, taps_dtype=np.dtype(jnp.float32), parts=((24, None),))
            assert selection.select(short_conv.CONV, narrow_conv).kernel == "rime"
            lanes12 = jax.ShapeDtypeStruct((12, 8, 64), jnp.bfloat16)
            mix12 = jax.ShapeDtypeStruct((8, 12, 12), jnp.float32)
            rate12 = jax.ShapeDtypeStruct((8, 12), jnp.float32)
            tot12 = jax.ShapeDtypeStruct((8, 64), jnp.bfloat16)
            assert norm_swiglu.blend_kernel("rime", lanes12, mix12, rate12, tot12) == "rime"
            bf16_rows = jax.ShapeDtypeStruct((4096 * 8, 96), jnp.bfloat16)
            bf16_tbl = jax.ShapeDtypeStruct((4096, 8), jnp.int32)
            with generation.chosen(routed_sum="rime"):
                assert routed.routed_kernel(bf16_rows, bf16_tbl, output=jnp.bfloat16) == "rime"
                with generation.assumed("sm90"):
                    assert routed.routed_kernel(bf16_rows, bf16_tbl, output=jnp.bfloat16) == "rime"

        state64 = jax.ShapeDtypeStruct((2, 2, 64, 64), jnp.float32)
        if supported:
            with generation.chosen(delta_decode="rime"):
                assert linear.decode_kernel(state64, groups=2) == "rime"
                # A verify's tokens step in one staged launch, keeping its last state.
                assert linear.decode_kernel(state64, groups=2, tokens=4) == "rime"
        else:
            assert linear.decode_kernel(state64, groups=2) == "xla"

    _check_gdn64_model_decode(supported)
    _check_recurrence_step_and_blend(supported, monkeypatch)
    if supported:
        _check_plain_rime_step()


@COMPILES_ON_CPU
def test_delta_decode_rime_per_shard_compiles_with_shard_local_rows():
    """Two-device compile-only CUDA witness for `delta_decode_matrix.per_shard('delta_decode', 'rime')`:
    each of its `DECODED` tokens one launch of `rime.recurrence_step_staged` (one lowering, `kernel_launches`)
    over shard-local rows (`SHARDED_ROWS // 2`), zero cross-device collectives, and zero-spill native
    cubins."""
    if not composites.rime_composites_supported():
        pytest.skip("rime composites require post34+ runtime")

    import delta_decode_matrix
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for
    from sharded import collective_axes

    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import assembled

    shard = delta_decode_matrix.per_shard("delta_decode", "rime")["gated delta net-data"]
    args = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), shard.draw(0))
    placed = Expected(
        (("data", 2),),
        (None, PartitionSpec("data"), PartitionSpec("data")),
        frozenset(),
    )
    lowered = lowered_for(shard.call, args, shard.target, placed)
    launches = [(call, times) for call, times in kernel_launches(lowered)
                if call.kind == "rime" and call.name == "recurrence_step_staged"]
    assert sum(times for _, times in launches) == delta_decode_matrix.DECODED, kernel_launches(lowered)
    rime_steps = [call for call, _ in launches]
    expected_rows = delta_decode_matrix.SHARDED_ROWS // 2
    for call in rime_steps:
        in_types, out_types = call.signature
        assert in_types and out_types, call
        assert all(shape[0] == expected_rows for shape, _ in in_types if len(shape) >= 2), in_types
        assert all(shape[0] == expected_rows for shape, _ in out_types if len(shape) >= 2), out_types
    compiled = lowered.compile()
    mesh = jax.sharding.Mesh(np.asarray(generation.compile_only_gpus(shard.target, 2)), ("data",))
    assert not collective_axes(compiled, mesh), collective_axes(compiled, mesh)
    bins = [b for b in assembled.binaries(compiled) if b.kind == "rime" and "rec_staged" in b.kernel]
    assert bins and all(b.spills == 0 for b in bins), assembled.binaries(compiled)
