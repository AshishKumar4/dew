"""Mosaic attention pricing, rewalk/grid budgeting, caches, TPU/CpAsync legality, and Counted/SASS reports."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS
from kernel_compile import lowered_for
from test_attention_mosaic import WGMMA, _abstract_residuals, _bound_backward, _pinned, _sd

from dew.nn import programs
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import attention as template, attention_mosaic, refusals
from dew.nn.numerics import Numerics

pytestmark = pytest.mark.kernel


def _bound_forward(q, k, spans, *, kept=template.Kept.NONE, natural=attention_mosaic.NATURAL, **kw):
    return attention_mosaic.bind_forward(q, k, k, spans, None, scale=None, natural=natural, residuals=kept,
                                          in_key=False, **kw)


def test_a_fast_natural_forwards_register_proposal_prices_its_native_exponential():
    """Row 17649: a B200's bf16 natural-form inference forward on 64-row chunks (`tcgen05.chunks`): its
    register proposal (`MosaicForward.registers`, its admission's and residency's) prices the exponent's
    reduction (`natural_exp`'s live tiles) where its call states the accurate form alone, as its emission
    takes the exponential (`Forward.reduces_exponent`), so the fast form's proposal is below the accurate
    one's, where both priced the reduction the fast walk no longer runs."""
    spans = template.spans(1024, 1024, 1, causal=True)
    q, k = _sd(1, 1024, 16, 128), _sd(1, 1024, 4, 128)
    tiles = attention_mosaic.Tiles(64, 64, 2, 3, family="tcgen05.chunks")
    counts = {}
    with generation.assumed("sm100"):
        target = generation.gpu_target()
        for accurate in (False, True):
            op, ba = _bound_forward(q, k, spans, natural=True, accurate=accurate)
            counts[accurate] = op.registers(ba, tiles, target=target)
    assert counts[False] < counts[True], counts

    # Row 17825: hooked unfolded fast forwards finalize `approximate` per tile from the exact in-kernel
    # score/output programs `_launched` emits: a polynomial score hook enables `natural_exp` reduction tiles
    # (`reduced=True`, higher registers), a transcendental score or in-kernel output hook disables
    # `approx_math` (`reduced=False`, native `jnp.exp`), a tile-shape-dependent score hook traces at the
    # candidate tile `(block_q, block_k)` rather than `(32, 32)`, and a non-pointwise transcendental output
    # hook deferred outside a column-split kernel leaves that hook-free kernel at `reduced=True`.
    from dew.nn.kernels.templates.attention import Hooks
    from dew.nn.kernels.templates.hooks import Hook

    poly_hooks = Hooks(score=Hook(lambda s, q_pos, k_pos: s + (k_pos - q_pos).astype(s.dtype) * 0.01, ()))
    trans_hooks = Hooks(score=Hook(lambda s, q_pos, k_pos: jnp.tanh(s), ()))
    tile_dep_hooks = Hooks(score=Hook(lambda s, q_pos, k_pos: jnp.tanh(s) if s.shape[0] >= 64 else s, ()))
    poly_out_hooks = Hooks(score=poly_hooks.score, output=Hook(lambda out: out * 2.0, ()))
    trans_out_hooks = Hooks(score=poly_hooks.score, output=Hook(lambda out: jnp.tanh(out), ()))
    deferred_out_hooks = Hooks(
        score=poly_hooks.score,
        output=Hook(lambda out: jnp.tanh(out - jnp.mean(out, axis=-1, keepdims=True)), ()))
    with generation.assumed("sm100"):
        target = generation.gpu_target()

        def price(hooks, *, columns=None, out_dtype=None):
            op, ba = attention_mosaic.bind_forward(
                q, k, k, spans, hooks, scale=None, natural=False, out_dtype=out_dtype,
                residuals=template.Kept.NONE, in_key=False, accurate=False)
            regs = op.registers(ba, tiles, columns=columns, target=target)
            assert regs is not None
            return regs

        regs_poly = price(poly_hooks)
        regs_trans = price(trans_hooks)
        regs_tile_dep = price(tile_dep_hooks)
        assert regs_poly > regs_trans and regs_tile_dep == regs_trans, (regs_poly, regs_trans, regs_tile_dep)

        regs_poly_out = price(poly_out_hooks)
        regs_trans_out = price(trans_out_hooks)
        assert regs_poly_out > regs_trans_out, (regs_poly_out, regs_trans_out)

        regs_poly_split = price(poly_hooks, columns=64, out_dtype=jnp.float32)
        regs_trans_split = price(trans_hooks, columns=64, out_dtype=jnp.float32)
        regs_deferred_split = price(deferred_out_hooks, columns=64)
        assert regs_deferred_split == regs_poly_split > regs_trans_split, (
            regs_deferred_split, regs_poly_split, regs_trans_split)

    # Rows 18772 & 18851: pin a legal value-column split (`columns=64` on `head_dim=128`) for the same causal
    # cell on `sm100` and `sm103`, verify `forward_block_plan` splits & defers non-pointwise `tanh` into 2
    # hook-free launches, compare emitted exponent mode (`approx_math`) and assembled binary register counts
    # across split `deferred_out_hooks` vs `poly_hooks` vs `trans_hooks` (with zero spills), and verify
    # interpreted accuracy against `template.reference` on the exact same split causal cell.
    from reference_error import assert_as_exact

    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.kernels.templates import assembled

    split_tiles = attention_mosaic.Tiles(64, 64, 2, 3, family="tcgen05.chunks", columns=64)
    q_sm, k_sm, v_sm = _sd(1, 256, 8, 128), _sd(1, 256, 2, 128), _sd(1, 256, 2, 128)
    spans_sm = template.spans(256, 256, 1, causal=True)
    for chip in ("sm100", "sm103"):
        emitted: dict[str, tuple[list[bool], list[int]]] = {}
        for tag, h_case in (("deferred", deferred_out_hooks), ("poly", poly_hooks), ("trans", trans_hooks)):
            def fwd_split(q_in, k_in, v_in, *, chosen_hooks=h_case):
                return attention_mosaic.forward(
                    q_in, k_in, v_in, spans_sm, hooks=chosen_hooks, natural=False, accurate=False)

            with generation.assumed(chip), _pinned(split_tiles), refusals.scope():
                traced = jax.make_jaxpr(fwd_split)(q_sm, k_sm, v_sm)
                approx_flags = [
                    bool(eqn.params["compiler_params"].approx_math)
                    for eqn in programs.equations(traced.jaxpr)
                    if eqn.primitive in programs.NATIVE_KERNELS
                    and "attention_forward" in str(eqn.params.get("name"))
                ]
                low = lowered_for(fwd_split, (q_sm, k_sm, v_sm), chip)
                fwd_launches = sum(count for c, count in kernel_launches(low, unrun=True)
                                   if c.kind == "mosaic_gpu" and c.launched)
                exe = low.compile()
                bins = assembled.binaries(exe)
            assert fwd_launches == 2 and len(approx_flags) == 2, (chip, tag, fwd_launches, approx_flags)
            assert bins and not any(b.spills or b.frame for b in bins), (chip, tag, bins)
            emitted[tag] = (approx_flags, [b.registers for b in bins])
        assert emitted["deferred"][0] == [True, True] and emitted["poly"][0] == [True, True], (chip, emitted)
        assert emitted["trans"][0] == [False, False], (chip, emitted)
        assert emitted["deferred"][1] == emitted["poly"][1], (chip, emitted)

    def draw_sm(seed):
        rng_sm = np.random.default_rng([0x18772, seed])
        return tuple(
            jnp.asarray(rng_sm.normal(size=shape) * 0.5, jnp.bfloat16)
            for shape in ((1, 256, 8, 128), (1, 256, 2, 128), (1, 256, 2, 128))
        )

    def ours_deferred(q_in, k_in, v_in):
        with generation.assumed("sm100", interpreted=True), _pinned(split_tiles):
            return attention_mosaic.forward(
                q_in, k_in, v_in, spans_sm, hooks=deferred_out_hooks, natural=False, accurate=False,
                interpret=True)

    def ref_deferred(q_in, k_in, v_in):
        return template.reference(q_in, k_in, v_in, spans_sm, deferred_out_hooks)

    assert_as_exact(jax.jit(ours_deferred), jax.jit(ref_deferred), draw_sm,
                    "sm100 split deferred tanh output hook forward", seeds=8)


@INTERPRETS
@pytest.mark.parametrize("kept", list(template.Kept))
def test_a_rewalk_on_fewer_consumers_reads_the_last_query_and_its_own_keys(kept):
    """Row 129 in a third consumer's tile reads its own keys when rewalking on two consumers."""
    queries, keys = 129, 193
    q = jnp.zeros((1, queries, 4, 64), jnp.bfloat16).at[:, -1, :, 0].set(2**20)
    k = jnp.zeros((1, keys, 2, 64), q.dtype).at[..., 0].set(1).at[:, -1, :, 0].set(2)
    heads = jnp.asarray([1, 2], q.dtype)[:, None]
    v = jnp.broadcast_to(heads, k.shape).at[:, 64:].multiply(8).at[:, -1].set(-4 * heads)
    qids = jnp.ones((1, queries), jnp.int32).at[:, -1].set(2)
    kids = jnp.ones((1, keys), jnp.int32).at[:, 64:].set(2)
    spans = template.KeySpans(jnp.zeros_like(qids), jnp.full_like(qids, keys), qids, kids, keys)
    tiles = attention_mosaic.Tiles(64, 64, 2, 3, family=WGMMA, relaunch_k=64, relaunch_consumers=2)
    with generation.assumed("sm90", interpreted=True), _pinned(tiles):
        attended = attention_mosaic.forward(q, k, v, spans, residuals=kept, interpret=True)
    out = attended if kept is template.Kept.NONE else attended[0]
    expected = jnp.broadcast_to(jnp.repeat(heads, 2, axis=0), q.shape).at[:, -1].multiply(-4)
    np.testing.assert_array_equal(out, expected)
    if kept is not template.Kept.NONE:
        _, maximum, total, anchors, split = attended
        assert maximum.shape == total.shape == anchors.shape == (1, 4, queries)
        assert isinstance(split, template.Split) and split.others.shape == (1, 4, queries, 64)
        np.testing.assert_array_equal(total[0, :, -1], 1)


def _call_pinned(config, q, k, v, spans, natural, bounded):
    with _pinned(config):
        return attention_mosaic.forward(q, k, v, spans, natural=natural, bounded=bounded)


@COMPILES_ON_CPU
def test_rewalk_grids_shared_memory_and_key_alignment():
    """Split decode grid sizing, rewalk parent padding/shared memory, and uncopied aligned keys, under the
    accurate forms, whose 16-bit walks rewalk (`attention_mosaic.rescues`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels

    from dew.nn.kernels.lowered import custom_calls
    from dew.nn.kernels.templates import attention_decode, emission
    from dew.telemetry.instrumentation import custom_call_kind

    def forward_grids(config, queries: int, keys: int, **call) -> dict[str, int]:
        rows, key = _sd(1, queries, 4, 64, dtype=jnp.float16), _sd(1, keys, 2, 64, dtype=jnp.float16)
        sp = template.spans(queries, keys, 1)
        with (generation.assumed("sm90"), generation.run_precision(Numerics(forms="accurate")),
              _pinned(config)):
            traced = jax.make_jaxpr(
                lambda q, k, v: attention_mosaic.forward(q, k, v, sp, bounded=True, **call))(rows, key, key)
        return {"natural" if "natural" in str(eq.params.get("name")) else "main": emission.launch_programs(eq)
                for eq in programs.equations(traced.jaxpr)
                if eq.primitive in programs.NATIVE_KERNELS
                and "attention_forward" in str(eq.params.get("name"))}

    cfg_split = attention_mosaic.Tiles(64, 64, 2, 3, family=WGMMA, relaunch_k=64, relaunch_consumers=2)
    grids = forward_grids(cfg_split, 129, 256, splits=2, residuals=template.Kept.OUTPUT)
    assert grids["main"] == 2 * attention_decode.launch_programs(
        _sd(1, 129, 4, 64, dtype=jnp.float16), cfg_split)

    cfg_rew = attention_mosaic.Tiles(64, 128, 4, 2, family=WGMMA, relaunch_k=64, relaunch_consumers=1)
    rgrids = forward_grids(cfg_rew, 129, 192, natural=False)
    assert rgrids["natural"] == 2 * rgrids["main"]
    q, k = jnp.zeros((1, 129, 4, 64), jnp.float16), jnp.zeros((1, 192, 2, 64), jnp.float16)
    with generation.assumed("sm90"), generation.run_precision(Numerics(forms="accurate")):
        op, ba = _bound_forward(q, k, template.spans(129, 192, 1), natural=False)
        assert op.padded(ba, cfg_rew.relaunch) == op.padded(ba, cfg_rew) == 1 - 129 * 192 / (256 * 256)
        cfg_smem = attention_mosaic.Tiles(64, 128, 4, 2, family="wgmma", relaunch_k=64)
        target = generation.gpu_target()
        planned = {"natural": op.staged_bytes(ba, cfg_smem.relaunch, target),
                   "plain": op.staged_bytes(ba, cfg_smem, target)}
        (found,) = compile_mosaic_kernels([KernelCase("forward", lambda: op.lowering(ba, cfg_smem))], "sm90")
    shared = {("natural" if "natural" in b["kernel"] else "plain"): b["shared"] for b in found["binaries"]}
    assert len(found["binaries"]) == len(planned) and shared == planned

    for device, qs, ks, cfg, nat, bnd, dt in (
        ("sm90", 256, 256, attention_mosaic.Tiles(64, 128, 4, 3, family="wgmma"), False, True, jnp.bfloat16),
        ("sm90", 128, 128, attention_mosaic.Tiles(64, 64, 2, 2, family="wgmma", relaunch_k=96), True, True,
         jnp.bfloat16),
        ("sm100", 128, 64, attention_mosaic.Tiles(128, 64, 2, 1, family="tcgen05.rows"), True, False,
         jnp.float16),
    ):
        qa, kva = _sd(2, qs, 4, 64, dtype=dt), _sd(2, ks, 2, 64, dtype=dt)
        sp = template.spans(qs, ks, 2)
        calls = [c for c in custom_calls(lowered_for(
            lambda q, k, v, c=cfg, s=sp, n=nat, b=bnd: _call_pinned(c, q, k, v, s, n, b),
            (qa, kva, kva), device)) if custom_call_kind(c.target) == "mosaic_gpu"]
        assert calls and all(c.operands.count(kva.shape) == 2 for c in calls)


def _check_backward_pricing_and_stages():
    from test_attention_placed import KEYS_TILES

    from dew.nn.kernels.templates.attention_mosaic_program import bundle_of

    q8, k8 = _sd(1, 8192, 8, 256), _sd(1, 8192, 2, 256)
    with generation.assumed("sm80"):
        sm80 = generation.gpu_target()
        facts = attention_mosaic._priced(sm80)
        blocks = jnp.arange(8192, dtype=jnp.int32)[None] // 2048
        for groups in (None, blocks):
            op, ba = _bound_backward(q8, k8, template.spans(8192, 8192, 1, causal=True, block_groups=groups))
            cands = op.candidates(ba, sm80)
            assert any(c.fused for c in cands) and any(not c.fused for c in cands)
            assert all(op.price_config(ba, c, facts) is not None for c in cands)
        for heads, kv_heads in ((8, 2), (16, 4)):
            op, ba = _bound_backward(_sd(1, 8192, heads, 256), _sd(1, 8192, kv_heads, 256),
                                     template.spans(8192, 8192, 1, causal=True))
            derived = op.derived(ba, sm80)
            assert derived is not None and derived.fused
            two = next(c for c in op.candidates(ba, sm80)
                       if not c.fused and (c.stages, c.dkv_stages) == (1, 2))
            p_f = op.price_config(ba, derived, facts)
            p12 = op.price_config(ba, two, facts)
            p22 = op.price_config(ba, dataclasses.replace(two, stages=2, dkv_stages=None), facts)
            p11 = op.price_config(ba, dataclasses.replace(two, stages=1, dkv_stages=None), facts)
            assert p_f and p12 and p22 and p11 and p_f[1] < p12[1] < p22[1] < p11[1]

    for arch in ("sm90", "sm100"):
        w = 128 if arch == "sm90" else 64
        q, k = _sd(1, 4096, 16, w), _sd(1, 4096, 4, w)
        with generation.assumed(arch):
            target = generation.gpu_target()
            op, ba = _bound_backward(q, k, template.spans(4096, 4096, 1, causal=True))
            placed = (KEYS_TILES["two launches"], KEYS_TILES["fused"]) if arch == "sm100" else ()
            cands = [*op.candidates(ba, target), *placed]
            fams = {c: bundle_of(c.dkv, jnp.bfloat16, target=target) for c in cands}
            two = [c for c, f in fams.items() if not c.fused and c.stages > 1
                   and (not f.operands_in_registers or f.in_flight or f.places_on_role)]
            pins = [dataclasses.replace(c, dkv_stages=s) for c in two for s in (1, 0, -1)]
            pins += [dataclasses.replace(f, dkv_stages=f.stages) for f in cands if f.fused]
            assert two and all(op.takes(ba, c, target) for c in two)
            assert not [p for p in pins if op.takes(ba, p, target)]


def _check_backward_categories_and_work():
    import attention_matrix

    from dew.nn.kernels.templates import across, resources
    from dew.nn.kernels.templates.attention_mosaic_derivation import backward_price_work
    from dew.nn.kernels.templates.attention_mosaic_dkv import _dkv_allocations, _statistics_layout
    from dew.nn.kernels.templates.attention_mosaic_dq import DQ_KERNEL
    from dew.nn.kernels.templates.attention_mosaic_program import BackwardTiles, bundle_of, launch_scope

    q256, k256 = _sd(1, 4096, 16, 256), _sd(1, 4096, 4, 256)
    for arch in ("sm80", "sm90"):
        with generation.assumed(arch):
            target = generation.gpu_target()
            sp = template.spans(4096, 4096, 1, causal=True)
            for acc in (False, True):
                op, ba = _bound_backward(q256, k256, sp, natural=acc, accurate=acc)
                d = op.derived(ba, target)
                assert op.derived_category(ba, target, attention_matrix._launch_form) == (
                    None if d is None else attention_matrix._launch_form(d))
        assert attention_matrix.supported({"generation": arch, "width": "128", "heads": "mha",
                                           "mask": "causal", "hook": "tile-bias", "launch": "two",
                                           "dtype": "bfloat16", "form": "fast"})
        wide_two = {"generation": arch, "width": "256", "heads": "gqa-8-4", "mask": "causal",
                    "hook": "plain", "launch": "two", "dtype": "bfloat16", "form": "fast"}
        assert not attention_matrix.supported(wide_two)
        with pytest.raises(ValueError):
            attention_matrix.pin_of(wide_two)
        if arch == "sm90":
            two_pin = attention_matrix.pin_of({**wide_two, "width": "128"})
            assert two_pin is not None and not two_pin.fused and two_pin.columns == 1

    q64, k64 = _sd(1, 4096, 16, 64), _sd(1, 4096, 4, 64)
    with generation.assumed("sm90"):
        sm90 = generation.gpu_target()
        op, ba = _bound_backward(q64, k64, template.spans(4096, 4096, 1, causal=True))
        cfg = BackwardTiles(64, 64, 1, 1, family="wgmma.fed", fused=False, staged_logits=True,
                            dkv_blocks=(128, 256), dkv_consumers=2, dkv_stages=1)
        fam = bundle_of(cfg.dkv, q64.dtype, target=sm90)
        walk_only = resources.shared_bytes(fam, launch_scope(
            fam, _dkv_allocations(fam, cfg.dkv, 64, 64, q64.dtype, stages=1,
                                  stats=_statistics_layout(fam, folded=False)), 0, reduces=True))
        sum_only = resources.shared_bytes(fam, resources.Scope(
            program=(fam.staged_memory((256, 64), jnp.float32), across.summing((256, 64), 2)), reduces=True))
        planned = op.staged_bytes(ba, cfg, sm90)
        assert sum_only > walk_only and sum_only <= planned < walk_only + sum_only

        q2k, k2k = _sd(1, 2048, 8, 64), _sd(1, 2048, 2, 64)
        op2, ba2 = _bound_backward(q2k, k2k, template.spans(2048, 2048, 1, causal=True))
        cands2 = op2.candidates(ba2, sm90)
        fused, two = next(c for c in cands2 if c.fused), next(c for c in cands2 if not c.fused)

        class _TypedOp(attention_mosaic.MosaicBackward):
            def _fwd(self, *fwd_args, interpret=False, config=None):
                return super()._fwd(*fwd_args, interpret=interpret,
                                    config=two if fwd_args[0].aval.weak_type else config)

        typed_op = _TypedOp(**{f.name: getattr(op2, f.name) for f in dataclasses.fields(op2) if f.init})
        strong = tuning.shapes(ba2.args)
        weak = (jax.ShapeDtypeStruct(q2k.shape, q2k.dtype, weak_type=True), *strong[1:])
        first = backward_price_work(typed_op, ba2, strong, fused, sm90, DQ_KERNEL)
        second = backward_price_work(typed_op, ba2, weak, fused, sm90, DQ_KERNEL)
        assert first is not None and second is not None and len(first) == 1 and len(second) == 2


def test_backward_pricing_legality_and_category_contracts():
    """Spans backward pricing, dkv_stages<=1 refusal, `derived_category` parity (row 15912), sm80 warp/stage
    ranking, split-queries post-walk sibling SMEM, and `backward_price_work` weak_type key (row 15913)."""
    _check_backward_pricing_and_stages()
    _check_backward_categories_and_work()


def test_split_forward_pricing_traces_once():
    """Split forward pricing reuses one `splits=2` `Emitted` template and skips non-deciding `plain`."""
    from dew.nn.kernels.templates import attention_decode
    from dew.nn.kernels.templates.attention_mosaic_derivation import (
        _FORWARD_PRICE_WORK,
        _FORWARD_SPLIT_EMITTED,
        _trace_forward_direct,
        forward_price_work,
    )

    def check_split(label, make_op_ba, target):
        op2, ba2 = make_op_ba(2)
        cfg = op2.derived(ba2, target)
        assert cfg is not None, label
        tile = op2.streamings(ba2, cfg, target)[0]
        _FORWARD_PRICE_WORK.clear()
        _FORWARD_SPLIT_EMITTED.clear()
        for splits in (2, 4, 16):
            op_s, ba_s = make_op_ba(splits)
            inputs = (*op_s._price_inputs(ba_s), op_s.tuning_config(tile))
            cached = forward_price_work(*inputs, target)
            direct = _trace_forward_direct(*inputs, target)
            assert cached is not None and cached == direct
            assert op_s.price_config(ba_s, tile, target, issued=True)
        assert len(_FORWARD_SPLIT_EMITTED) == 1
        assert isinstance(next(iter(_FORWARD_SPLIT_EMITTED.values()))[0], tuple)

    with generation.assumed("sm90"):
        sm90 = generation.gpu_target()
        qd, kd = _sd(1, 4, 2, 128), _sd(1, 2048, 2, 128)
        check_split("dense-decode", lambda s: attention_decode._stream_op(
            qd, kd, kd, template.spans(4, 2048, 1, causal=False), None, scale=None, table=None, sources=None,
            partial=True, splits=s), sm90)
        qp, pool, tbl = _sd(2, 4, 2, 64), _sd(2, 256, 16, 64), _sd(2, 128, dtype=jnp.int32)
        check_split("paged-decode", lambda s: attention_decode._stream_op(
            qp, pool, pool, template.spans(4, 2048, 2, causal=False), None, scale=None, table=tbl,
            sources=None, partial=True, splits=s), sm90)
        q32, k32 = jnp.zeros((1, 128, 2, 64), jnp.float32), jnp.zeros((1, 1024, 2, 64), jnp.float32)
        with jax.default_matmul_precision("default"):
            check_split("sm90-fp32-parted", lambda s: _bound_forward(
                q32, k32, template.spans(128, 1024, 1, causal=False), natural=False, splits=s), sm90)
    with generation.assumed("sm80"):
        sm80 = generation.gpu_target()
        qa, ka = _sd(1, 64, 4, 128), _sd(1, 1024, 2, 128)
        check_split("sm80-split", lambda s: _bound_forward(
            qa, ka, template.spans(64, 1024, 1, causal=False), natural=False, splits=s), sm80)
        # Removing a softcap to price the walk must not shrink its physical output tile.
        from dew.nn.kernels.templates.hooks import Hook

        capped = template.Hooks(score=Hook(template.Capped(30.0)))
        op, ba = attention_decode._stream_op(qd, kd, kd, template.spans(4, 2048, 1), capped,
                                              scale=None, table=None, sources=None, partial=True, splits=2)
        tile = op.derived(ba, sm80)
        assert tile is not None
        priced = forward_price_work(*op._price_inputs(ba), tile, sm80)
        actual = _trace_forward_direct(op, ba, tuning.shapes(ba.args), template.Kept.OUTPUT, tile, sm80)
        assert (actual and priced
                and actual[0].emitted.work.device_bytes == priced[0].emitted.work.device_bytes)
    with generation.assumed("sm100"):
        sm100 = generation.gpu_target()
        qb, kb = jnp.zeros((1, 64, 64, 128), jnp.bfloat16), _sd(1, 2048, 8, 128)
        spb = template.spans(64, 2048, 1, causal=False)
        rows, row_sp, _ = attention_decode.packed(qb, spb, 8)
        # The accurate form's bf16 step rescues its sums: a walk that cannot decide in-kernel takes the
        # scaled and bounded ones its values' bound chooses between; the fast form's walks once, deciding
        # nothing in-kernel (`attention_decode.launched`).
        assert attention_decode.plan(rows, kb, kb, row_sp, template.Hooks(), scale=None, target=sm100,
                                     walk="plain", require_decides=True, accurate=True) is None
        work, *_ = attention_decode.planned(qb, kb, kb, spb, template.Hooks(), accurate=True)
        assert work is not None and set(work) == {"scaled", "bounded"}
        fast, *_ = attention_decode.planned(qb, kb, kb, spb, template.Hooks(), accurate=False)
        assert fast is not None and set(fast) == {"plain"} and not fast["plain"].decides

        def walks(*, accurate: bool) -> list[str]:
            traced = jax.make_jaxpr(
                lambda q, k: attention_decode.attend(q, k, k, spb, accurate=accurate))(qb, kb)
            names = [str(eq.params["name"]) for eq in programs.equations(traced.jaxpr)
                     if eq.primitive in programs.NATIVE_KERNELS]
            return [name for name in names if "attention_forward" in name]

        # The fast form's walk scales nothing it emits (its kernel's `headroom`, named `_scaled`); the
        # accurate form's scaled arm does.
        fast_walks, accurate_walks = walks(accurate=False), walks(accurate=True)
        assert fast_walks and not any("_scaled" in name for name in fast_walks), fast_walks
        assert any("_scaled" in name for name in accurate_walks), accurate_walks


def test_a_fused_backwards_scope_is_its_own_forms_whether_or_not_it_folds():
    """An H100's fused bf16 backward of a softcapped call (its four statistics streamed) and of a plain one
    (the folded fast form's two, `folds`) at one fused tile share shape, tiles, lending and reductions: each
    stages its own scope (`_BACKWARD_SCOPES` keyed by the form), the second priced as it would be first."""
    from dew.nn.kernels.templates.hooks import Hook

    spans = template.spans(1024, 1024, 1, causal=True)
    q, k = _sd(1, 1024, 8, 128, dtype=jnp.bfloat16), _sd(1, 1024, 2, 128, dtype=jnp.bfloat16)
    capped = template.Hooks(score=Hook(template.Capped(30.0)))
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        bound = [_bound_backward(q, k, spans, hooks=hooks) for hooks in (None, capped)]
        cfg = next(cfg for cfg in bound[0][0].candidates(bound[0][1], target)
                   if cfg.fused and cfg.queries_first and not cfg.shared_keys)

        def staged(op, ba):
            return [(entry.dq, entry.tiles, entry.shared, entry.streamed, repr(entry.scope))
                    for entry in op._scopes_with_bytes(ba, cfg, target)]

        fresh = []
        for op, ba in bound:
            attention_mosaic._BACKWARD_SCOPES.clear()
            fresh.append(staged(op, ba))
        attention_mosaic._BACKWARD_SCOPES.clear()
        held = [staged(op, ba) for op, ba in bound]
    assert fresh[0] != fresh[1] and held == fresh, cfg


def test_backward_and_liveness_caches_match_fresh():
    """`BackwardTiles.dkv`, `_BACKWARD_SCOPES`, and `liveness._shaped_words` caches match fresh values."""
    from dew._rime import facts as cost
    from dew.nn.kernels.templates import attention_mosaic_registers, emission, liveness, resources

    plain = attention_mosaic.BackwardTiles(64, 64, 2, 1, family=WGMMA)
    fed = dataclasses.replace(plain, family="wgmma.fed", consumers=2)
    independent = dataclasses.replace(plain, dkv_family=fed.family, dkv_consumers=2)
    assert plain.dkv is plain and not plain.dkv_apart and not plain.queries_first
    for cfg, expected, apart in (
        (dataclasses.replace(plain, dkv_stages=3), dataclasses.replace(plain, stages=3), False),
        (dataclasses.replace(plain, dkv_columns=2), dataclasses.replace(plain, columns=2), False),
        (independent, fed, True),
        (dataclasses.replace(independent, fused=True), dataclasses.replace(fed, fused=True), True),
        (dataclasses.replace(plain, dkv_blocks=(64, 128), dkv_stages=3, dkv_columns=2),
         attention_mosaic.BackwardTiles(64, 128, 3, 1, family=WGMMA, columns=2), True),
    ):
        assert cfg.dkv == expected and cfg.dkv_apart == apart and not cfg.queries_first

    sp_c, sp_f = template.spans(1024, 1024, 1, causal=True), template.spans(1024, 1024, 1, causal=False)
    for gen in ("sm80", "sm90"):
        with generation.assumed(gen):
            target = generation.gpu_target()
            attention_mosaic._BACKWARD_SCOPES.clear()
            attention_mosaic._BACKWARD_OFFERED.clear()
            attention_mosaic_registers._backward_registers_cached.cache_clear()
            for w, kvh, dt, acc, sp in ((128, 2, jnp.bfloat16, False, sp_f),
                                        (256, 4, jnp.bfloat16, False, sp_c),
                                        (128, 4, jnp.float16, True, sp_c)):
                op, ba = _bound_backward(_sd(1, 1024, 8, w, dtype=dt), _sd(1, 1024, kvh, w, dtype=dt),
                                         sp, natural=acc, accurate=acc)
                offered = op._offered(ba, target)
                assert offered and op._offered(ba, target) is offered
                for cfg in op.candidates(ba, target):
                    cb, cm = op.staged_bytes(ba, cfg, target), op._launch_models(ba, cfg, target)
                    attention_mosaic._BACKWARD_SCOPES.clear()
                    attention_mosaic_registers._backward_registers_cached.cache_clear()
                    fresh = op._scopes_with_bytes(ba, cfg, target)
                    assert cb == max(resources.shared_bytes(e.layout, e.scope) for e in fresh)
                    assert op._launch_models(ba, cfg, target) == cm
                    assert tuple(c for c, _, _ in cm) == ((cfg.dkv,) if cfg.fused else (cfg, cfg.dkv))

    ql = _sd(1, 128, 2, 64)
    with generation.assumed("sm90"):
        op, args = attention_mosaic._forward_call(ql, ql, ql, template.spans(128, 128, 1, causal=True), None,
                                                  scale=None, natural=True)
        cfg = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA)
        tr = jax.make_jaxpr(lambda *a: op._fwd(*a, residuals=template.Kept.NONE,
                                               interpret=False, config=cfg)[0])(*args)
    kernel = next(eq for eq in programs.equations(tr.jaxpr) if eq.primitive in programs.NATIVE_KERNELS)
    liveness._shaped_words.cache_clear()
    first = emission.emitted_of(kernel, cost.Stated(steps=4))
    c1 = liveness._shaped_words.cache_info()
    assert first.live and max(first.live) > 0 and c1.misses > 0 and c1.hits > 0
    assert emission.emitted_of(kernel, cost.Stated(steps=4)) == first
    c2 = liveness._shaped_words.cache_info()
    assert c2.misses == c1.misses and c2.hits > c1.hits


def test_family_pricing_and_cp_async_legality(without_deterministic_ops):
    """sm80 2-resident 64x64 forward, sm120 fused reduction rates, and CpAsync shared-keys legality."""
    sp_f, sp_c = template.spans(4096, 4096, 1, causal=False), template.spans(4096, 4096, 1, causal=True)
    with generation.assumed("sm80"):
        sm80 = generation.gpu_target()
        facts = attention_mosaic._priced(sm80)
        op128, ba128 = _bound_forward(_sd(1, 4096, 32, 128), _sd(1, 4096, 8, 128), sp_f, natural=False)
        cfg128 = op128.derived(ba128, sm80)
        assert cfg128 and op128.legal(ba128, cfg128, sm80) and not cfg128.narrow
        fam = attention_mosaic.bundle_of(cfg128, jnp.bfloat16, target=sm80)
        assert (cfg128.block_q, cfg128.block_k, cfg128.consumers) == (
            fam.role_rows, fam.role_rows, fam.shared_consumers)
        assert op128.resident(ba128, cfg128, sm80) * cfg128.consumers >= fam.shared_consumers
        wide = dataclasses.replace(cfg128, block_k=128, consumers=1, narrow=True, relaunch_k=None, mode=None)
        assert op128.price_config(ba128, cfg128, facts, issued=True) < op128.price_config(
            ba128, wide, facts, issued=True)
        for w, h, kvh, sp, kept in (
            (64, 32, 8, sp_f, template.Kept.NONE), (256, 16, 4, sp_c, template.Kept.NONE),
            (256, 16, 4, sp_c, template.Kept.SPLIT), (256, 16, 4, sp_f, template.Kept.NONE)):
            op, ba = _bound_forward(_sd(1, 4096, h, w), _sd(1, 4096, kvh, w), sp, kept=kept, natural=False)
            cfg = op.derived(ba, sm80)
            assert (cfg and not cfg.narrow
                    and op.resident(ba, cfg, sm80) * cfg.consumers >= fam.shared_consumers)

    with generation.assumed("sm120"):
        sm120 = generation.gpu_target()
        facts = attention_mosaic._priced(sm120)
        for w in (64, 128, 256):
            q, k = _sd(1, 4096, 32, w), _sd(1, 4096, 8, w)
            for sp in (sp_c, sp_f):
                op, ba = _bound_backward(q, k, sp, natural=False)
                cfg = op.derived(ba, sm120)
                assert cfg and cfg.fused and cfg.columns == 1 and op.legal(ba, cfg, sm120)
                if w == 256:
                    fam120 = attention_mosaic.bundle_of(cfg, jnp.bfloat16, target=sm120)
                    assert cfg.consumers == fam120.consumers and cfg.shared_keys
                priced = op.price_config(ba, cfg, facts)
                assert priced is not None and not priced[0]

    sp1k = template.spans(1024, 1024, 1, causal=True)
    for gen, w, dt in (("sm86", 128, jnp.bfloat16), ("sm80", 256, jnp.bfloat16), ("sm80", 256, jnp.float16)):
        q = _sd(1, 1024, 8, w, dtype=dt)
        with generation.assumed(gen):
            t = generation.gpu_target()
            op, ba = _bound_backward(q, q, sp1k)
            bad = attention_mosaic.BackwardTiles(
                32, 32, 1, 2, fused=True, family="mma.sync", shared_keys=True)
            assert not op.legal(ba, bad, t)
            cfg = op.derived(ba, t)
            assert cfg and op.legal(ba, cfg, t)
            if (gen, w, dt) == ("sm80", 256, jnp.bfloat16):
                good = attention_mosaic.BackwardTiles(64, 64, 1, 2, fused=True, family="mma.sync",
                                                      shared_keys=True)
                assert op.legal(ba, good, t)
            if (gen, w, dt) == ("sm80", 256, jnp.float16):
                assert cfg.fused and not cfg.shared_keys
    with generation.assumed("sm120"):
        sm120 = generation.gpu_target()
        op, ba = _bound_backward(_sd(1, 4096, 16, 256), _sd(1, 4096, 4, 256), sp_c)
        tma = attention_mosaic.BackwardTiles(
            32, 32, 1, 2, fused=True, family="mma.sync.fed", shared_keys=True)
        assert op.legal(ba, tma, sm120)
        assert attention_mosaic.bundle_of(tma, jnp.bfloat16, target=sm120).transposed_rows == 32
        # Row 16373: preferred fed search requires >1 consumer at search time so 64-key bf16 MHA finds the
        # 32-row two-consumer fed schedule instead of discarding a 64x64 single-consumer fit.
        q64 = _sd(1, 64, 4, 32)
        for causal in (False, True):
            op64, ba64 = _bound_backward(q64, q64, template.spans(64, 64, 1, causal=causal), natural=False)
            cfg64 = op64.derived(ba64, sm120)
            assert cfg64 is not None
            fed_fam = attention_mosaic.bundle_of(cfg64, jnp.bfloat16, target=sm120)
            assert (cfg64.fused and not cfg64.shared_keys and cfg64.family == "mma.sync.fed"
                    and cfg64.consumers == fed_fam.consumers
                    and cfg64.block_k * cfg64.consumers == q64.shape[1] and op64.legal(ba64, cfg64, sm120))


def test_tpu_attention_derives_large_tiles_and_gqa_backward():
    """TPU v5e/v6e derives large power-of-two tiles, parallel GQA `attention_dkv` with group-scaled longest,
    and 2-column `Kind.KEY` score hook backward."""
    from jax.core import ShapedArray

    from dew.nn.kernels.templates import emission, mosaic_tpu
    from dew.nn.kernels.templates.hooks import Hook, Side

    mxu = mosaic_tpu.MXU.role_rows
    lq, lk = _sd(1, 8192, 32, 128), _sd(1, 8192, 8, 128)
    sp8 = template.spans(8192, 8192, 1, causal=True)
    for gen in ("v5e", "v6e"):
        with generation.assumed(gen):
            t = generation.gpu_target()
            f_op, f_ba = _bound_forward(lq, lk, sp8, natural=False)
            fwd = f_op.derived(f_ba, t)
            assert fwd and fwd.block_q > mxu and (fwd.block_q & (fwd.block_q - 1)) == 0
            assert f_op.price_config(f_ba, fwd, t) < f_op.price_config(
                f_ba, dataclasses.replace(fwd, block_q=mxu, mode=None), t)
            b_op, b_ba = _bound_backward(lq, lk, sp8, natural=False)
            bwd = b_op.derived(b_ba, t)
            assert bwd and not bwd.fused and bwd.block_q > mxu and bwd.block_k > mxu
            assert all(not c.fused for c in b_op.candidates(b_ba, t))

    sp256 = template.spans(256, 256, 1, causal=True)
    gq, gk = _sd(1, 256, 4, 128), _sd(1, 256, 2, 128)
    with generation.assumed("v5e"):
        v5e = generation.gpu_target()
        g_op, g_ba = _bound_backward(gq, gk, sp256, natural=False)
        m_op, m_ba = _bound_backward(gq, gq, sp256, natural=False)
        bwd = g_op.derived(g_ba, v5e)
        assert bwd and not bwd.fused
        tr_g = jax.make_jaxpr(lambda *a: g_op._fwd(*a, interpret=False, config=bwd)[0])(*g_ba.args)
        tr_m = jax.make_jaxpr(lambda *a: m_op._fwd(*a, interpret=False, config=bwd)[0])(*m_ba.args)
        dkv = next(eq for eq in programs.equations(tr_g.jaxpr)
                   if programs.opaque(eq) and eq.params.get("name") == "attention_dkv")
        assert all(s == "parallel" for s in dkv.params["compiler_params"].dimension_semantics)
        out_sizes = [math.prod(v.aval.shape) for v in dkv.outvars if isinstance(v.aval, ShapedArray)]
        assert out_sizes == [256 * 2 * 128] * 2
        dkv_g = next(w for eq, w in emission.launched_kernels(tr_g.jaxpr)
                     if eq.params.get("name") == "attention_dkv")
        dkv_m = next(w for eq, w in emission.launched_kernels(tr_m.jaxpr)
                     if eq.params.get("name") == "attention_dkv")
        assert dkv_g.work.span == 2 * dkv_m.work.span and dkv_g.work.flops == dkv_m.work.flops

        wq, wk = _sd(1, 256, 4, 256), _sd(1, 256, 2, 256)
        kh_h = template.Hooks(score=Hook(lambda s, _q, _k, b: s + b,
                                         (Side(_sd(1, 4, 256, dtype=jnp.float32), template.Kind.KEY),)))
        kh_op, kh_args = attention_mosaic._backward_call(
            wq, wk, wk, sp256, kh_h, wq, _abstract_residuals(wq.shape),
            scale=None, natural=False, accurate=False)
        kh_bwd = kh_op.derived(kh_op.bind(*kh_args, interpret=False), v5e)
        assert kh_bwd is not None
        tr_kh = jax.make_jaxpr(lambda *a: kh_op._fwd(
            *a, interpret=False, config=dataclasses.replace(kh_bwd, columns=2))[0])(*kh_args)
        assert len(tr_kh.out_avals) >= 4


@INTERPRETS
def test_sm80_two_consumer_shared_forward_matches_single_consumer():
    """sm80 two-consumer shared-KV `64x64 s1` d256 forward matches single-consumer bit-for-bit."""
    kq, kk, kv = jax.random.split(jax.random.PRNGKey(19), 3)
    q = (jax.random.normal(kq, (1, 128, 2, 256)) * 0.2).astype(jnp.bfloat16)
    k = (jax.random.normal(kk, (1, 128, 1, 256)) * 0.2).astype(jnp.bfloat16)
    v = (jax.random.normal(kv, (1, 128, 1, 256)) * 0.2).astype(jnp.bfloat16)
    sp = template.spans(128, 128, 1, causal=True)
    with generation.assumed("sm80", interpreted=True):
        with _pinned(attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync")):
            o1 = attention_mosaic.forward(q, k, v, sp, interpret=True)
            r1 = attention_mosaic.forward(q, k, v, sp, residuals=template.Kept.SPLIT, interpret=True)
        with _pinned(attention_mosaic.Tiles(64, 64, 1, 2, family="mma.sync")):
            o2 = attention_mosaic.forward(q, k, v, sp, interpret=True)
            r2 = attention_mosaic.forward(q, k, v, sp, residuals=template.Kept.SPLIT, interpret=True)
    np.testing.assert_array_equal(o2, o1)
    for a, b in zip(r2[:3], r1[:3], strict=True):
        np.testing.assert_array_equal(a, b)
    s1, s2 = r1[4], r2[4]
    assert isinstance(s1, template.Split) and isinstance(s2, template.Split)
    np.testing.assert_array_equal(s2.others, s1.others)


@COMPILES_ON_CPU
def test_counted_registers_and_sass_disassembly_contracts(monkeypatch):
    """Row 16165 + SASS: `stated_models` records `Counted` registers (`Launched.live + scalars`),
    `_compiled_reports` skips redundant SASS disassembly, and `sass_listing` `--no-dataflow`/LRU hold."""
    import subprocess
    import tempfile

    import compile_evidence
    import kernel_compile as kc
    from fla_gdn_support import KernelCase

    from dew import _devices
    from dew.nn.kernels.templates import assembled, attention_mosaic_program, emission, kernel_names, sass

    native = tuple(_devices.cuda_builds())
    assert native
    query = _sd(1, 256, 2, 64, dtype=jnp.float16)
    spans = template.spans(256, 256, 1, causal=True)
    tiles = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA)

    # Its accurate natural form: its compensated exponential's live tiles take its consumers past the
    # warpgroups' even share of the registers, so its SASS reconfigures them (`sass.reconfigured`), where the
    # fast form's native exponential leaves them within it.
    def forward(q, k, v):
        with _pinned(tiles):
            return attention_mosaic.forward(q, k, v, spans, None, residuals=template.Kept.NONE, natural=True,
                                            accurate=True)

    with generation.assumed("sm90"):
        [record] = kc._compiled_here(
            [KernelCase("native-single", lambda: (forward, (query, query, query)))],
            "sm90", builds=(native[0],))
        traced = jax.make_jaxpr(forward)(query, query, query)
        family = attention_mosaic_program.bundle("sm90", query.dtype)
        assert family is not None
    assert not kc.mosaic_failures([record]), kc.mosaic_failures([record])
    kernels = record["kernels"]
    assert kernels and all(k["registers"] and k["cap"] is not None for k in kernels)
    emitted = [emission.launched_of(eq) for eq in programs.equations(traced.jaxpr)
               if eq.primitive in programs.NATIVE_KERNELS]
    assert len(emitted) == len(kernels) == 1
    [stated] = record["stated_models"][kernel_names.launch_name(kernels[0]["kernel"], kernels[0]["launch"])]
    assert stated is not None and stated["emitted"] and stated["registers"] == (
        max(emitted[0].live[:stated["consumers"]], default=0) + family.scalar_registers())

    tool = _devices.nvdisasm()
    assert tool is not None and _devices.nvdisasm() is tool
    sass._LISTINGS.clear()
    kc._assembly.cache_clear()
    monkeypatch.setattr(compile_evidence.records, "recorded", lambda *_: None)
    reports = kc._compiled_reports(record["modules"], "sm90", native[0])
    assert len(reports) == len(kernels) and not sass._LISTINGS
    for k in kernels:
        found = reports[kernel_names.launch_name(k["kernel"], k["launch"])]
        assert found["registers"] == k["registers"] and found["spilled"] == k["spilled"]

    with generation.assumed("sm90"):
        exe = lowered_for(forward, (query, query, query), "sm90").compile()
    elf = next(e for b, e in assembled.carried_entries(assembled.executable_thunks(exe))
               if b.kind == "mosaic_gpu")
    sass._LISTINGS.clear()
    fast = sass.sass_listing(elf)
    assert fast is not None and sass.sass_listing(elf) is fast
    with tempfile.NamedTemporaryFile(suffix=".cubin") as cubin:
        cubin.write(elf)
        cubin.flush()
        full = subprocess.run(
            [str(tool), "-c", cubin.name], capture_output=True, text=True, check=True).stdout
    assert [m.group(1) for line in fast.splitlines() if (m := sass._LABEL.match(line))] == [
        m.group(1) for line in full.splitlines() if (m := sass._LABEL.match(line))]
    assert sass.reconfigured(fast) == sass.reconfigured(full)
    assert any(v is not None for v in sass.reconfigured(fast))
    assert (sass.spilled_roles(fast) == sass.spilled_roles(full)
            and sass.uses_tmem(fast) == sass.uses_tmem(full))
    assert sass.sass_findings_of(fast) == sass.sass_findings_of(full)
    sass._LISTINGS.clear()
    try:
        for i in range(sass._MAX_LISTINGS):
            sass._LISTINGS[(tool, i.to_bytes(16, "big"))] = f"dummy-{i}"
        assert sass.sass_listing(elf) == fast and len(sass._LISTINGS) == sass._MAX_LISTINGS
        assert (tool, bytes(16)) not in sass._LISTINGS
    finally:
        sass._LISTINGS.clear()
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
    assert sass.uses_tmem("/*0000*/ LDTM.16dp256bit.x4 R4, [UR4] ;")
    assert not sass.uses_tmem("/*0000*/ FFMA R0, R1, R2, R3 ;")
    faulty = (".L_loop:\n/*0000*/ R2UR UR4, R2 ;\n/*0010*/ BRA.U.ANY `(.L_loop)` ;\n.L_mma:\n"
              "/*0020*/ HGMMA.64x64x16.F32.BF16 RZ, R4, desc[UR4] gsb0 ;\n/*0030*/ MOV R5, R0 ;\n"
              "/*0040*/ BRA `(.L_mma)` ;")
    assert len(sass.sass_findings_of(faulty)) == 3
    retired = (".L_mma:\n/*0000*/ HGMMA.64x64x16.F32.BF16 R8, R4, desc[UR4] gsb0 ;\n"
               "/*0010*/ WARPGROUP.DEPBAR.LE SB0, 0x0 ;\n/*0020*/ BRA `(.L_mma)` ;")
    assert sass.sass_findings_of(retired) == ()


def test_a_blackwell_forward_a_compile_refuses_whole_takes_another_familys_whole_walk():
    """A B200's gated inference of a 9B-shaped layer's packed batch (16 heads over 4 at width 256, 12288
    tokens in six documents) whose `tcgen05.rows` walk a compile refuses whole (its kernel spilling,
    `refusals.refuse_launch`, as an sm100's ptxas does): its derivation weighs each family's offer by price
    (`MosaicForward._tiles`), so it takes another family's whole walk, one launch, over a column split of
    rows, a launch a column block, each walking every score again."""
    from dew.nn.kernels.templates import attention_route
    from dew.nn.kernels.templates.hooks import Hook, Side
    from dew.nn.mixers.attention import gated

    lengths = (2016, 1568, 3040, 1056, 2592, 2016)
    documents = np.concatenate([np.full(n, i + 1, np.int32) for i, n in enumerate(lengths)])[None]
    spans = template.spans(12288, 12288, 1, causal=True, segment_ids=jnp.asarray(documents))

    # The mixer's declared gate (an epilogue hook, `attention_route.epilogue_hook`), as its layer states it.
    gate = attention_route.epilogue_hook(lambda o, g: gated(o, g, "sigmoid"))

    def forward(q, k, v, g):
        with generation.chosen(attention_mainloop="mosaic"):
            return attention_route.attend(q, k, v, spans, template.Hooks(
                output=Hook(gate, (Side(g, template.Kind.OUTPUT),))))

    shapes = (_sd(1, 12288, 16, 256), _sd(1, 12288, 4, 256), _sd(1, 12288, 4, 256), _sd(1, 12288, 16, 256))
    with generation.assumed("sm100"), tuning.seen() as seen:
        jax.make_jaxpr(forward)(*shapes)
        (observed,) = [o for o in seen if isinstance(o.op, attention_mosaic.MosaicForward)]
        op, ba = observed.op, observed.arguments
        whole = op.remaining(ba)
        assert isinstance(whole, attention_mosaic.Tiles)
        assert whole.family == "tcgen05.rows" and whole.columns is None, whole
        refusals.refuse_launch(op, ba, whole, {"attention_forward"})
        taken = op.remaining(ba)
    assert isinstance(taken, attention_mosaic.Tiles)
    assert taken.columns is None and taken.family != "tcgen05.rows", taken


def test_a_b200_gated_d256_forward_walks_in_one_launch_its_assembler_holds():
    """A B200's gated d256 forward (16 heads over 4, 12288 causal tokens, a sigmoid output gate, its output
    kept) derives a whole tcgen05 walk, one launch, its registers its assembler's (`assembled_registers`):
    an estimate past their budgets refused tcgen05's chunks of two consumers (242 past 240) and rows of one,
    though each compiles spill-free, so the derivation took rows in 32-column launches, each walking every
    score again, 7.0 ms against the chunks' 3.39."""
    from dew.nn.kernels.templates.hooks import Hook, Side
    from dew.nn.mixers.attention import gated

    q, k = _sd(1, 12288, 16, 256), _sd(1, 12288, 4, 256)
    hooks = template.Hooks(output=Hook(lambda o, g: gated(o, g, "sigmoid"), (Side(q, template.Kind.OUTPUT),)))
    with generation.assumed("sm100"):
        op, ba = attention_mosaic.bind_forward(q, k, k, template.spans(12288, 12288, 1, causal=True), hooks,
                                               scale=None, natural=attention_mosaic.NATURAL,
                                               residuals=template.Kept.OUTPUT, scaled=False, in_key=False)
        derived = op.derived(ba, generation.gpu_target())
    assert derived.family.startswith("tcgen05") and derived.columns is None, derived


def test_a_blackwell_training_forward_a_compile_refuses_steps_down_to_a_priced_offer():
    """A B200's training forward (32 heads over 8 at width 64, causal, its residuals kept for the backward)
    whose `tcgen05.rows` walk a compile refuses (its kernel spilling, `refusals.refuse_launch`, as an sm100's
    ptxas may): its derivation prices the family's next offers, each traced with the peaks launch its walk
    takes at its relaunch's tiles on another family (`peaks_tiles`), and steps down to one."""

    q, k = _sd(1, 4096, 32, 64), _sd(1, 4096, 8, 64)
    with generation.assumed("sm100"):
        op, ba = attention_mosaic.bind_forward(q, k, k, template.spans(4096, 4096, 1, causal=True), None,
                                               scale=None, natural=attention_mosaic.NATURAL,
                                               residuals=template.Kept.SPLIT, scaled=False, in_key=False)
        first = taken = op.remaining(ba)
        assert isinstance(first, attention_mosaic.Tiles) and first.family == "tcgen05.rows", first
        # The derivation's offer as it launches (its mode resolved) is what a compile refuses.
        for _ in range(2):
            refusals.refuse_launch(op, ba, taken, {"attention_forward"})
            taken = op.remaining(ba)
    assert isinstance(taken, attention_mosaic.Tiles), taken
    assert taken.main_walk() != first.main_walk() and (
        taken.family != "tcgen05.rows" or taken.relaunch_family is not None), taken


@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
def test_three_consumers_issuing_their_logits_ahead_price_below_two_as_an_h100_measured(causal):
    """An H100's d64 forward at B2 S8192 32/8 heads ran three consumers issuing their logits ahead (64 x 128
    tiles) fastest, below the derived two of 64 x 256 (1.155 against 1.230 ms causal, 2.108 against 2.315
    full), where three not ahead ran no faster than two: the third consumer's chain hides part of the logits
    issued ahead under the others' softmax (`cost.Serial.hidden`). Priced so: three ahead below two and
    below three not ahead."""
    tiles = attention_mosaic.Tiles
    q, kv = _sd(2, 8192, 32, 64), _sd(2, 8192, 8, 64)
    spans = template.spans(8192, 8192, 2, causal=causal)
    with generation.assumed("sm90"):
        op, ba = attention_mosaic.bind_forward(q, kv, kv, spans, None, residuals=template.Kept.NONE,
                                               in_key=False, scale=None, natural=False)
        target = generation.gpu_target()
        price = {name: op.price_config(ba, config, target) for name, config in {
            "two": tiles(64, 256, 3, 2, family="wgmma"), "three": tiles(64, 128, 3, 3, family="wgmma"),
            "three ahead": tiles(64, 128, 3, 3, family="wgmma", ahead=True)}.items()}
    assert price["three ahead"] < min(price["two"], price["three"]), price


def test_a_serial_launch_hides_logits_only_where_it_is_the_walk_issuing_them_ahead():
    """An H100's training forward at three consumers issuing logits ahead (64 x 128, d64) prices each of its
    launches by what that launch issues (`launch_serial`, read off each launch's name, `Named`): its peaks
    pass, which issues none ahead, hides nothing, as it is whether or not its config states `ahead`; its walk
    hides its logits' share, in its natural form too; a launch of a column block of the values, its logits'
    share of its own columns. A split decode step's launches are named too (`Named.split`)."""
    import dataclasses

    from dew.nn.kernels.templates import attention_decode, attention_mosaic_derivation
    from dew.nn.kernels.templates.attention_mosaic_launch import Named

    q, kv = _sd(2, 8192, 32, 64), _sd(2, 8192, 8, 64)
    spans = template.spans(8192, 8192, 2, causal=True)
    with generation.assumed("sm90"):
        op, ba = attention_mosaic.bind_forward(q, kv, kv, spans, None, residuals=template.Kept.SPLIT,
                                               in_key=False, scale=None, natural=False)
        target = generation.gpu_target()
        found = attention_mosaic_derivation.forward_price_work(
            *op._price_inputs(ba), attention_mosaic.Tiles(64, 128, 3, 3, family="wgmma", ahead=True), target)
    assert found is not None
    shares = {named.kind: attention_mosaic.launch_serial(named, consumers=3, ahead=True, query_width=64,
                                                         value_width=64).ahead for *_, named in found}
    assert shares == {"peaks": 0.0, "training": 0.5}, shares
    block = attention_mosaic.launch_serial(Named("forward", natural=False, scaled=False, columns=32),
                                           consumers=3, ahead=True, query_width=64, value_width=64)
    assert block.ahead == 64 / 96, block
    natural = attention_mosaic.launch_serial(Named("forward", natural=True, scaled=False), consumers=3,
                                             ahead=True, query_width=64, value_width=64)
    assert natural.ahead == 0.5, natural
    spans = dataclasses.replace(template.spans(1, 4096, 8, lengths=jnp.full((8,), 4096, jnp.int32)),
                                per_span=4, form="spans")
    with generation.assumed("sm90"):
        op, ba = attention_decode._stream_op(jnp.zeros((8, 4, 8, 64), jnp.bfloat16), _sd(8, 4096, 8, 64),
                                             _sd(8, 4096, 8, 64), spans, None, scale=None, table=None,
                                             sources=None, partial=True, splits=2)
        split = attention_mosaic_derivation.forward_price_work(*op._price_inputs(ba), op.derived(ba, target),
                                                               target)
    assert split and all(named is not None and named.split for *_, named in split), split


@COMPILES_ON_CPU
@pytest.mark.parametrize("forms", ["fast", "accurate"])
def test_a_document_packed_calls_launches_each_state_xla_their_walks_dense_cost(forms):
    """An H100's document-packed grouped training step (spans: its walked tiles are its documents', which
    price no launch, `attention_mosaic_program.walks`) states XLA's cost analysis a cost on each of its
    launches: every tile of its walk dense, each logit an exponential and the products the launch computes
    (the backward's recomputed scores and cotangents among them, an accurate split's dQ and dK in each part
    of their cotangents and its dQ's keyed sums beside them, row 16835), every array it moves once (the
    gradients the fused backward adds into its operands' buffers included); and declares that estimate no
    count of its work to Dew's FLOP count (`instrumentation.UNSIZED`)."""
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.kernels.templates import attention_algebra
    from dew.telemetry.instrumentation import UNSIZED

    documents = jnp.repeat(jnp.asarray([[1, 2]], jnp.int32), 512, axis=1)

    def loss(q, k, v):
        return scaled_dot_product_attention(q, k, v, causal=True, segment_ids=documents,
                                            implementation="template").astype(jnp.float32).sum()

    q, kv = _sd(1, 1024, 4, 64), _sd(1, 1024, 2, 64)
    with generation.assumed("sm90"), generation.run_precision(Numerics(forms=forms)):
        traced = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1, 2)))(q, kv, kv)
        # The parts the kernels' cotangents are issued in (`formed_parts`, the products they call).
        parts = len(tuple(attention_algebra.formed_parts(jnp.zeros((8, 8), jnp.float32), jnp.bfloat16,
                                                         accurate=forms == "accurate")))
    launches = {}
    for equation in programs.equations(traced.jaxpr):
        if equation.primitive in programs.NATIVE_KERNELS:
            meshes = equation.params.get("meshes") or (None,)
            name = getattr(meshes[0], "kernel_name", None) or equation.params.get("name")
            launches[str(name)] = (equation.params.get("cost_estimate"),
                                   (equation.ctx.xla_metadata or {}).get(UNSIZED))
    logits = 1024 * 1024 * 4
    # Queries, keys, values and the output's cotangent in bf16, beside the fp32 gradients each launch writes.
    read = 2 * (2 * q.size + 2 * kv.size)
    # Each backward launch's least columns a logit (its scores' and dP's, then the products it adds) and the
    # gradients it writes.
    least = {"attention_dkv_fused": (3 * 64 + 2 * 64, q.size + 2 * kv.size),
             "attention_dq": (64 + 64 + 64 * (parts + 1), q.size),
             "attention_dkv": (64 + 64 + 64 * parts + 64, 2 * kv.size)}
    backwards = {name.split("__")[0]: estimate for name, (estimate, _) in launches.items()
                 if "attention_d" in name}
    assert set(backwards) == ({"attention_dq", "attention_dkv"} if forms == "accurate"
                              else {"attention_dkv_fused"}), launches
    # The fast form's forward one walk; the accurate form's anchored walk and rescues are their own rows'.
    stated = {name: each for name, each in launches.items() if forms == "fast" or "attention_d" in name}
    assert all(estimate is not None and estimate.transcendentals >= logits and unsized == "1"
               for estimate, unsized in stated.values()), stated
    forwards = [estimate for name, (estimate, _) in stated.items() if "forward" in name]
    assert forms == "accurate" or forwards, launches
    assert all(estimate.flops >= 2 * logits * (64 + 64) for estimate in forwards), forwards
    for kernel, estimate in backwards.items():
        columns, written = least[kernel]
        assert (estimate.flops >= 2 * logits * columns
                and estimate.bytes_accessed >= read + 4 * written), (kernel, estimate)


def test_a_placed_training_walks_peaks_pass_is_priced_on_its_own_family():
    """A B200's training forward on `tcgen05.rows` (32 heads over 8 at width 64, causal, its residuals kept)
    runs its peaks pass at its relaunch's tiles on another family (`peaks_tiles`), whose products each
    complete before its softmax: that pass costs what the same pass of that family's walk at those tiles
    costs, never priced on the rows walk's overlapping schedule."""
    from dew.nn.kernels.templates.attention_mosaic_program import bundle_of, peaks_tiles

    q, k = _sd(1, 4096, 32, 64), _sd(1, 4096, 8, 64)
    with generation.assumed("sm100"):
        target = generation.gpu_target()
        op, ba = attention_mosaic.bind_forward(q, k, k, template.spans(4096, 4096, 1, causal=True), None,
                                               scale=None, natural=attention_mosaic.NATURAL,
                                               residuals=template.Kept.SPLIT, scaled=False, in_key=False)
        rows = op.remaining(ba)
        assert isinstance(rows, attention_mosaic.Tiles) and rows.family == "tcgen05.rows", rows
        peaks = peaks_tiles(bundle_of(rows, q.dtype, target=target), rows)
        assert peaks.family != "tcgen05.rows", peaks

        # Priced as the derivation prices a walk of the peaks pass's family (`_choose_consumers`): its warps'
        # issue hidden where the target states its interval and its products overlap none, as the rows walk's
        # relaunch takes its own.
        issued = (target.architecture.multiprocessor.issue_interval is not None
                  and not bundle_of(peaks, q.dtype, target=target).products_overlap)

        def pass_price(config):
            prices = op.launch_prices(ba, config, target, issued=issued)
            assert prices is not None, config
            (price,) = [seconds for named, seconds in prices if named is not None and named.kind == "peaks"]
            return price

        assert pass_price(rows) == pass_price(peaks)


@pytest.mark.parametrize("kept", [template.Kept.SPLIT, template.Kept.OUTPUT], ids=["split", "output"])
def test_a_b300s_width_256_training_forward_walks_rows_over_causal_spans_and_chunks_over_documents(kept):
    """A B300's width-256 training forward (16 heads over 4, 12288 tokens, causal), its rows' sums split or
    its output kept whole (the route's compact residuals), walks `tcgen05.rows`, whose consumer holds no
    more than its rows (168 registers on one consumer, no spill) and prices below `tcgen05.chunks`' walk
    (row 16818): no width of its sums' rows refuses it, its registers and its compile decide."""
    q, k = _sd(2, 12288, 16, 256), _sd(2, 12288, 4, 256)
    spans = template.spans(12288, 12288, 2, causal=True)
    with generation.assumed("sm103"):
        op, ba = attention_mosaic.bind_forward(q, k, k, spans, None, scale=None,
                                               natural=attention_mosaic.NATURAL, residuals=kept, in_key=False)
        target = generation.gpu_target()
        rows = op.derived(ba, target)
        chunks = attention_mosaic.Tiles(64, 64, 2, 1, family="tcgen05.chunks")
        prices = (op.price_config(ba, rows, target),
                  op.price_config(ba, op._launchable(ba, chunks, target), target))
    assert rows.family == "tcgen05.rows" and rows.columns is None and prices[0] < prices[1], (rows, prices)


def test_a_walks_tiles_reach_the_rows_one_tiled_copy_moves():
    """A walk's tile extents reach the rows one tiled copy moves (`mosaic.Family.copy_extent` tiles of eight
    rows, `swizzling.TILE_ROWS`: 2048 on an H100), past the box's 256 elements a dimension, which bound its
    row tiles, not its rows: its resources and its price choose among them."""
    from dew.nn.kernels.templates import attention_mosaic_program as program, swizzling

    family = program.bundle("sm90", jnp.bfloat16)
    extents = program.walked_extents(family, jnp.bfloat16, 1 << 16)
    assert extents[0] == family.copy_extent * swizzling.TILE_ROWS and 512 in extents, extents


def test_a_calls_keys_bits_are_read_while_its_device_holds_them():
    """A walk streaming runs past its registers reads the call's keys' bits (`reads_bits`) where its device
    holds them (`generation.device_memory`): an H100's 16 GiB of bits for rows of 128K keys, twice what a
    fixed 8 GiB took, and not past the device's memory."""
    from dew.nn.kernels.templates import attention_mosaic_program as program

    words = (1 << 17) // 32 + 1
    with generation.assumed("sm90"):
        family, memory = program.bundle("sm90", jnp.bfloat16), generation.device_memory()
        runs = family.rows
        assert program.reads_bits(family, runs, words, (1 << 34) // (4 * words))
        assert not program.reads_bits(family, runs, words, memory // (4 * words) + 1)


@pytest.mark.parametrize("tokens", [2048, 4096])
def test_a_dkv_launch_writing_a_copy_a_query_head_is_priced_xlas_sum_of_them(tokens):
    """A B200's full width-128 training backward (32 query heads over 8): a dK/dV launch whose key heads'
    CTAs fall short of its 148 multiprocessors (2048 tokens: the pair's 64 two-CTA clusters, the one-CTA
    walk's 128 CTAs) takes its query heads apart and writes a copy of dK and dV each, which XLA sums past
    it, so its price (`MosaicBackward.price_config`) is its launches' (`launches_priced`) and that pass's,
    its copies read and its key heads' sums written at the device's rate; one whose CTAs fill them (4096
    tokens: 128 pairs, 256 CTAs, and 256 one-CTA programs) walks each key head's group and sums it in its
    walk, its price its launches' alone. A fused launch walking its queries first, which runs no dK/dV
    launch of its own, adds none."""
    from dew.nn.kernels.templates import attention_mosaic_dkv as dkv_launch

    q, k = _sd(1, tokens, 32, 128), _sd(1, tokens, 8, 128)
    with generation.assumed("sm100"):
        target = generation.gpu_target()
        op, ba = _bound_backward(q, k, template.spans(tokens, tokens, 1), _abstract_residuals(q.shape))
        walks = {config.dkv_family: config for config in op.walked(ba, target)}
        configs = walks["tcgen05.keys.pair"], walks["tcgen05.keys"]
        folded = dataclasses.replace(configs[0], fused=True, dkv_family=None, dkv_consumers=None,
                                     dkv_blocks=None)
        assert folded.queries_first, folded
        assert dkv_launch.summed_heads_seconds(folded, op.score_kinds, ba.arguments, target) == 0.0
        priced = [op.price_config(ba, config, target) for config in configs]
        launched = [op.launches_priced(ba, config, target) for config in configs]
    moved = sum(4 * tokens * heads * 2 * 128 for heads in (32, 8))
    passed = moved / target.memory_rate + target.fixed_seconds if tokens == 2048 else 0.0
    assert priced == [(rank, seconds + passed) for rank, seconds in launched], (priced, launched)
