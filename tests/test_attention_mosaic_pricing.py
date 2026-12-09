"""The attention template's backward pricing its one launch and its two (`MosaicBackward.price_config`), which
its derivation takes the cheaper of (`MosaicBackward.derived`, row 12752), and the bytes each launch states
its device memory's (row 14206)."""


import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS
from kernel_compile import lowered_for
from test_attention_mosaic import WGMMA, _pinned, _residuals

from dew.nn import programs
from dew.nn.kernels import generation
from dew.nn.kernels.templates import attention as template, attention_mosaic

pytestmark = pytest.mark.kernel


@INTERPRETS
@pytest.mark.parametrize("kept", list(template.Kept))
def test_a_rewalk_on_fewer_consumers_reads_the_last_query_and_its_own_keys(kept):
    """Row 129 is in a third consumer's tile but requires a second two-consumer group on the rewalk."""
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
        result = attention_mosaic.forward(q, k, v, spans, residuals=kept, interpret=True)
    out = result if kept is template.Kept.NONE else result[0]
    expected = jnp.broadcast_to(jnp.repeat(heads, 2, axis=0), q.shape).at[:, -1].multiply(-4)
    np.testing.assert_array_equal(out, expected)
    if kept is not template.Kept.NONE:
        _, maximum, total, anchors, split = result
        assert maximum.shape == total.shape == anchors.shape == (1, 4, queries)
        assert split.others.shape == (1, 4, queries, 64)
        np.testing.assert_array_equal(total[0, :, -1], 1)


def _forward_grids(config, queries: int, keys: int, **call) -> dict[str, int]:
    """The programs each forward launch of a pinned fp16 call (4/2 heads, width 64, its values bounded so no
    scaled launch beside it) traced for an H100 launches (`emission.launch_programs`): its main walk's and its
    natural rewalk's."""
    from dew.nn.kernels.templates import emission

    rows = jax.ShapeDtypeStruct((1, queries, 4, 64), jnp.float16)
    key = jax.ShapeDtypeStruct((1, keys, 2, 64), jnp.float16)
    spans = template.spans(queries, keys, 1)
    with generation.assumed("sm90"), _pinned(config):
        traced = jax.make_jaxpr(
            lambda q, k, v: attention_mosaic.forward(q, k, v, spans, bounded=True, **call))(rows, key, key)
    return {"natural" if "natural" in str(eq.params.get("name")) else "main": emission.launch_programs(eq)
            for eq in programs.equations(traced.jaxpr)
            if eq.primitive in programs.NATIVE_KERNELS and "attention_forward" in str(eq.params.get("name"))}


def test_a_split_plans_the_query_grid_shared_with_its_rewalk():
    """A split decode's programs as its plan counts them (`attention_decode.launch_programs`, over the query
    extent its rewalk shares) are its main launch's, each slice's."""
    from dew.nn.kernels.templates import attention_decode

    config = attention_mosaic.Tiles(64, 64, 2, 3, family=WGMMA, relaunch_k=64, relaunch_consumers=2)
    grids = _forward_grids(config, 129, 256, splits=2, residuals=template.Kept.OUTPUT)
    # The launch's rows as it walks them: a row's query heads each (4), 129 queries.
    rows = jax.ShapeDtypeStruct((1, 129, 4, 64), jnp.float16)
    assert grids["main"] == 2 * attention_decode.launch_programs(rows, config), grids


def test_a_rewalk_prices_the_grid_its_parents_operands_hold():
    """A rewalk on fewer consumers (Q64 on one) of a two-consumer parent pads no query or key apart from it:
    both walks' launches cover one padded extent (the rewalk's programs twice the parent's at half its rows
    a program), and the rewalk's priced padding is the parent's (`Tiles.shared`), not its own tiles' alone."""
    config = attention_mosaic.Tiles(64, 128, 4, 2, family=WGMMA, relaunch_k=64, relaunch_consumers=1)
    grids = _forward_grids(config, 129, 192, natural=False)
    assert grids["natural"] == 2 * grids["main"], grids
    query, key = (jnp.zeros((1, rows, heads, 64), jnp.float16) for rows, heads in ((129, 4), (192, 2)))
    with generation.assumed("sm90"):
        op, args = attention_mosaic._forward_call(query, key, key, template.spans(129, 192, 1), None,
                                                  scale=None, natural=False)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
    assert op.padded(ba, config.relaunch) == op.padded(ba, config) == 1 - 129 * 192 / (256 * 256)


@COMPILES_ON_CPU
def test_a_natural_rewalk_plans_the_shared_memory_its_lowering_asks_for_over_its_parents_operands():
    """A fold's 64-key natural rewalk over 192 keys its parent's 128-key tile pads to 256 (fp16: no scaled
    launch beside them): each launch's plan, its ring slots its reachable keys' (`ring_stages`), counts the
    bytes its lowering asks for."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels

    spans = template.spans(129, 192, 1)
    config = attention_mosaic.Tiles(64, 128, 4, 2, family="wgmma", relaunch_k=64)
    with generation.assumed("sm90"):
        query, key = (jnp.zeros((1, rows, heads, 64), jnp.float16) for rows, heads in ((129, 4), (192, 2)))
        op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None, natural=False)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        target = generation.gpu_target()
        planned = {"natural": op.staged_bytes(ba, config.relaunch, target),
                   "plain": op.staged_bytes(ba, config, target)}
        (found,) = compile_mosaic_kernels([KernelCase("forward", lambda: op.lowering(ba, config))], "sm90")
    kernels = [binary["kernel"] for binary in found["binaries"]]
    shared = {("natural" if "natural" in binary["kernel"] else "plain"): binary["shared"]
              for binary in found["binaries"]}
    assert len(kernels) == len(planned) and shared == planned, (kernels, shared, planned)


@COMPILES_ON_CPU
@pytest.mark.parametrize("device, queries, keys, config, natural, bounded, dtype", [
    ("sm90", 256, 256, attention_mosaic.Tiles(64, 128, 4, 3, family="wgmma"), False, True, jnp.bfloat16),
    ("sm90", 128, 128, attention_mosaic.Tiles(64, 64, 2, 2, family="wgmma", relaunch_k=96), True, True,
     jnp.bfloat16),
    ("sm100", 128, 64, attention_mosaic.Tiles(128, 64, 2, 1, family="tcgen05.rows"), True, False,
     jnp.float16),
], ids=["three-consumers", "inactive-rewalk", "single-tile-issuer"])
def test_a_forward_does_not_copy_aligned_keys_to_fill_a_query_group(device, queries, keys, config, natural,
                                                                      bounded, dtype):
    """The pin runs over the original K/V: neither extra query consumers, a dormant natural-rewalk tile,
    nor the separate tcgen05 issuer's two ring slots require more input keys."""
    from dew.nn.kernels.lowered import custom_calls
    from dew.telemetry.instrumentation import custom_call_kind

    q = jax.ShapeDtypeStruct((2, queries, 4, 64), dtype)
    kv = jax.ShapeDtypeStruct((2, keys, 2, 64), q.dtype)

    def attend(q, k, v):
        with _pinned(config):
            return attention_mosaic.forward(q, k, v, template.spans(queries, keys, 2), natural=natural,
                                            bounded=bounded)

    calls = [call for call in custom_calls(lowered_for(attend, (q, kv, kv), device))
             if custom_call_kind(call.target) == "mosaic_gpu"]
    assert calls
    for call in calls:
        assert call.operands.count(kv.shape) == 2, call.operands


def test_a_call_of_spans_prices_both_legal_backward_forms():
    """An A100's backward of a causal call 256 wide whose blocks are seen whole (a call of spans) prices
    every legal candidate form as its full call of the same shapes does."""
    tokens = 8192
    q = jax.ShapeDtypeStruct((1, tokens, 8, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, tokens, 2, 256), jnp.bfloat16)
    residuals = jax.eval_shape(lambda: _residuals(q.shape))
    with generation.assumed("sm80"):
        target = generation.gpu_target()
        blocks = jnp.arange(tokens, dtype=jnp.int32)[None] // 2048
        for groups in (None, blocks):
            spans = template.spans(tokens, tokens, 1, causal=True, block_groups=groups)
            op, args = attention_mosaic._backward_call(q, k, k, spans, None, q, residuals=residuals,
                                                       scale=None, natural=attention_mosaic.NATURAL,
                                                       accurate=False)
            ba = op.bind(*args, interpret=False)
            facts = attention_mosaic._priced(target)
            candidates = op.candidates(ba, target)
            assert any(c.fused for c in candidates) and any(not c.fused for c in candidates), candidates
            assert all(op.price_config(ba, config, facts) is not None for config in candidates)


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_a_pinned_ring_of_one_slot_on_an_asynchronous_launch_is_refused(arch):
    """A pin of the dK/dV launch's ring (`BackwardTiles.dkv_stages`) to one slot, where its family's products
    read a slot past their step (an H100's warpgroup MMAs) or its placed issuer scores a step ahead of the one
    it weighs (a B200's keys first), is refused as one shared stage is: the next load would wait on a release
    behind it, and the launch hang. So are a ring below one slot and a fused config's dK/dV stages, which its
    one ring ignores."""
    from test_attention_placed import KEYS_TILES

    from dew.nn.kernels.templates.attention_mosaic_program import bundle_of

    tokens, width = 4096, 128 if arch == "sm90" else 64
    q = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)
    residuals = jax.eval_shape(lambda: _residuals(q.shape))
    with generation.assumed(arch):
        target = generation.gpu_target()
        spans = template.spans(tokens, tokens, 1, causal=True)
        op, args = attention_mosaic._backward_call(q, k, k, spans, None, q, residuals=residuals, scale=None,
                                                   natural=attention_mosaic.NATURAL, accurate=False)
        ba = op.bind(*args, interpret=False)
        # A B200's placed keys-first dK/dV launch (`KEYS_TILES`), which its derivation leaves for the fused.
        placed = (KEYS_TILES["two launches"], KEYS_TILES["fused"]) if arch == "sm100" else ()
        candidates = [*op.candidates(ba, target), *placed]
        families = {config: bundle_of(config.dkv, jnp.bfloat16, target=target) for config in candidates}
        two = [config for config, family in families.items() if not config.fused and config.stages > 1 and (
            not family.operands_in_registers or family.in_flight or family.places_on_role)]
        pins = [dataclasses.replace(config, dkv_stages=stages) for config in two for stages in (1, 0, -1)]
        pins += [dataclasses.replace(fused, dkv_stages=fused.stages) for fused in candidates if fused.fused]
        assert two and all(op.takes(ba, config, target) for config in two), (arch, families)
        assert not [pin for pin in pins if op.takes(ba, pin, target)], (arch, pins)


@pytest.mark.parametrize("arch", ("sm80", "sm90"))
def test_derived_category_matches_derived_launch_form_and_two_launch_alternate(arch):
    """`MosaicBackward.derived_category` agrees with `MosaicBackward.derived` across single- and
    multi-category candidate sets, and the matrix census and pin execution agree on two-launch fallback
    eligibility for fused width-256 winners with and without a legal split alternate (row 15912)."""
    import attention_matrix

    q = jax.ShapeDtypeStruct((1, 4096, 16, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 4096, 4, 256), jnp.bfloat16)
    residuals = jax.eval_shape(lambda: _residuals(q.shape))
    with generation.assumed(arch):
        target = generation.gpu_target()
        spans = template.spans(4096, 4096, 1, causal=True)
        for accurate in (False, True):
            op, args = attention_mosaic._backward_call(q, k, k, spans, None, q, residuals=residuals,
                                                       scale=None, natural=accurate, accurate=accurate)
            ba = op.bind(*args, interpret=False)
            derived = op.derived(ba, target)
            expected = None if derived is None else attention_matrix._launch_form(derived)
            assert op.derived_category(ba, target, attention_matrix._launch_form) == expected
    case = {"generation": arch, "width": "128", "heads": "mha", "mask": "causal", "hook": "tile-bias",
            "launch": "two", "dtype": "bfloat16", "form": "fast"}
    assert attention_matrix.supported(case)
    assert attention_matrix.pin_of(case) is not None
    wide_two = {"generation": arch, "width": "256", "heads": "gqa-8-4", "mask": "causal", "hook": "plain",
                "launch": "two", "dtype": "bfloat16", "form": "fast"}
    assert not attention_matrix.supported(wide_two)
    with pytest.raises(ValueError):
        attention_matrix.pin_of(wide_two)
    if arch == "sm90":
        narrow_two = {**wide_two, "width": "128"}
        assert attention_matrix.supported(narrow_two)
        two_pin = attention_matrix.pin_of(narrow_two)
        assert two_pin is not None and not two_pin.fused and two_pin.columns == 1, two_pin


@pytest.mark.parametrize(("heads", "kv_heads"), [(8, 2), (16, 4)])
def test_each_backward_launch_prices_its_warps_and_takes_the_stages_its_residency_wants(heads, kv_heads):
    """On an A100 at width 256, `MosaicBackward.price_config` derives the coalesced fused launch ahead of
    two-launch candidates while still pricing each two-launch's warps through `cost.launch_seconds` so
    one-stage dQ (two resident programs) plus two-stage dK/dV ranks ahead of two-stage dQ and one-stage
    dK/dV at both 8/2 and 16/4 heads."""
    tokens, width = 8192, 256
    q = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)
    residuals = jax.eval_shape(lambda: _residuals(q.shape))
    with generation.assumed("sm80"):
        target = generation.gpu_target()
        spans = template.spans(tokens, tokens, 1, causal=True)
        op, args = attention_mosaic._backward_call(q, k, k, spans, None, q, residuals=residuals, scale=None,
                                                   natural=attention_mosaic.NATURAL, accurate=False)
        ba = op.bind(*args, interpret=False)
        derived = op.derived(ba, target)
        assert derived is not None and derived.fused, derived
        facts = attention_mosaic._priced(target)
        fused = op.price_config(ba, derived, facts)
        two = next(c for c in op.candidates(ba, target)
                   if not c.fused and (c.stages, c.dkv_stages) == (1, 2))
        s12 = op.price_config(ba, two, facts)
        s22 = op.price_config(ba, dataclasses.replace(two, stages=2, dkv_stages=None), facts)
        s11 = op.price_config(ba, dataclasses.replace(two, stages=1, dkv_stages=None), facts)
        assert fused is not None and s12 is not None and s22 is not None and s11 is not None
        assert fused[1] < s12[1] < s22[1] < s11[1], (fused, s12, s22, s11)


def test_split_queries_dkv_budgets_post_walk_sum_scope_as_sibling_maximum():
    """A split-queries (`feeds_itself`) dK/dV launch opens `_summed_stored` (output stage + padded
    `across.summing` parts and barriers) after `family.scoped` exits, so `MosaicBackward.staged_bytes`
    budgets it as a sibling maximum of the walk's allocation rather than ignoring it or adding it to the
    walk."""
    from dew.nn.kernels.templates import across, resources
    from dew.nn.kernels.templates.attention_mosaic_dkv import _dkv_allocations
    from dew.nn.kernels.templates.attention_mosaic_program import BackwardTiles, bundle_of, launch_scope

    q = jax.ShapeDtypeStruct((1, 4096, 16, 64), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 4096, 4, 64), jnp.bfloat16)
    residuals = jax.eval_shape(lambda: _residuals(q.shape))
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        spans = template.spans(4096, 4096, 1, causal=True)
        op, args = attention_mosaic._backward_call(q, k, k, spans, None, q, residuals=residuals, scale=None,
                                                   natural=attention_mosaic.NATURAL, accurate=False)
        ba = op.bind(*args, interpret=False)
        config = BackwardTiles(64, 64, 1, 1, family="wgmma.fed", fused=False, staged_logits=True,
                               dkv_blocks=(128, 256), dkv_consumers=2, dkv_stages=1)
        dkv_family = bundle_of(config.dkv, q.dtype, target=target)
        walk_scope = launch_scope(
            dkv_family, _dkv_allocations(dkv_family, config.dkv, 64, 64, q.dtype, stages=1),
            0, reduces=True)
        walk_only = resources.shared_bytes(dkv_family, walk_scope)
        sum_stage = dkv_family.staged_memory((256, 64), jnp.float32)
        sum_scratch = across.summing((256, 64), 2)
        sum_only = resources.shared_bytes(dkv_family, resources.Scope(program=(sum_stage, sum_scratch),
                                                                      reduces=True))
        planned = op.staged_bytes(ba, config, target)
        assert sum_only > walk_only, (sum_only, walk_only)
        assert planned >= sum_only, (planned, sum_only)
        assert planned < walk_only + sum_only, (planned, walk_only, sum_only)


def test_backward_price_work_keys_on_typed_operand_signature():
    """`backward_price_work` keys its cache by `options.abstract_signature` so a typed abstract operand
    change beyond `(shape, dtype)` (such as `weak_type`) re-traces instead of returning a stale launch
    work record (row 15913)."""
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates.attention_mosaic_derivation import backward_price_work
    from dew.nn.kernels.templates.attention_mosaic_dq import DQ_KERNEL

    q = jax.ShapeDtypeStruct((1, 2048, 8, 64), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 2048, 2, 64), jnp.bfloat16)
    residuals = jax.eval_shape(lambda: _residuals(q.shape))
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        spans = template.spans(2048, 2048, 1, causal=True)
        op, args = attention_mosaic._backward_call(q, k, k, spans, None, q, residuals=residuals, scale=None,
                                                   natural=attention_mosaic.NATURAL, accurate=False)
        ba = op.bind(*args, interpret=False)
        candidates = op.candidates(ba, target)
        fused = next(c for c in candidates if c.fused)
        two = next(c for c in candidates if not c.fused)

        class _TypedOp(attention_mosaic.MosaicBackward):
            def _fwd(self, *fwd_args, interpret=False, config=None):
                picked = two if fwd_args[0].aval.weak_type else config
                return super()._fwd(*fwd_args, interpret=interpret, config=picked)

        typed_op = _TypedOp(**{f.name: getattr(op, f.name) for f in dataclasses.fields(op) if f.init})
        names = ("query", "key", "value", "dout", "start", "end", "query_ids", "key_ids", "score_params",
                 "initial", "residuals", "drop")
        strong = tuple(tuning.shapes(ba.arguments[name]) for name in names)
        weak_q = jax.ShapeDtypeStruct(q.shape, q.dtype, weak_type=True)
        weak = (weak_q, *strong[1:])
        first = backward_price_work(typed_op, ba, strong, fused, target, DQ_KERNEL)
        second = backward_price_work(typed_op, ba, weak, fused, target, DQ_KERNEL)
        assert first is not None and second is not None
        assert len(first) == 1 and len(second) == 2, (first, second)


def test_split_forward_pricing_matches_direct_launched_and_traces_once():
    """Pricing a full-form split inference forward (`splits >= 2`) via `forward_price_work` and
    `emission.launched_from` traces and emits `splits=2` once and matches direct `_launched` bit-for-bit
    at `s in {4, 8, 16}` on both a dense bf16 decode walk and a paged bf16 decode walk (and skips wasted
    `plain` planning on `tcgen05.rows` via `require_decides`)."""
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import attention_decode, emission
    from dew.nn.kernels.templates.attention_mosaic_derivation import (
        _FORWARD_PRICE_WORK,
        _FORWARD_SPLIT_EMITTED,
        _trace_forward_direct,
        forward_price_work,
    )

    names = ("query", "key", "value", "start", "end", "query_ids", "key_ids", "score_params",
             "output_params", "initial", "drop", "table", "sources", "scales", "query_params")
    hooks = ("score_params", "output_params", "query_params")

    def check_split_caller(label: str, make_op_ba, target, *, expect_template: bool):
        op2, ba2 = make_op_ba(2)
        cfg = op2.derived(ba2, target)
        assert cfg is not None, label
        tile = op2.streamings(ba2, cfg, target)[0]
        proxy = dataclasses.replace(tile, mode=None) if tile.mode is not None else tile
        _FORWARD_PRICE_WORK.clear()
        _FORWARD_SPLIT_EMITTED.clear()
        for splits in (2, 4, 8, 16):
            op_s, ba_s = make_op_ba(splits)
            operands = tuple(() if n in hooks else tuning.shapes(ba_s.arguments[n]) for n in names)
            hookless = dataclasses.replace(
                op_s, **dict.fromkeys(op_s.HOOKS), score_kinds=(), score_dtypes=(), score_reduces=False,
                output_kinds=(), output_dtypes=(), query_kinds=(), query_dtypes=(), query_widths=(),
                query_trig=(), **({"form": "full"} if op_s.form == "spans" else {}))
            cached = forward_price_work(hookless, ba_s, operands, ba_s.arguments["residuals"], proxy, target)
            direct = _trace_forward_direct(hookless, ba_s, operands, ba_s.arguments["residuals"], proxy,
                                           target)
            assert cached is not None and direct is not None, (label, splits)
            assert cached == direct, (label, splits, cached, direct)
            assert op_s.price_config(ba_s, tile, target, issued=True) is not None
        assert len(_FORWARD_SPLIT_EMITTED) == 1, (label, len(_FORWARD_SPLIT_EMITTED))
        stored = next(iter(_FORWARD_SPLIT_EMITTED.values()))[0]
        assert (isinstance(stored, tuple) and bool(stored)) if expect_template else stored is False, (
            label, stored)

    with generation.assumed("sm90"):
        sm90 = generation.gpu_target()
        q_dense = jax.ShapeDtypeStruct((1, 4, 2, 128), jnp.bfloat16)
        k_dense = jax.ShapeDtypeStruct((1, 2048, 2, 128), jnp.bfloat16)
        sp_dense = template.spans(4, 2048, 1, causal=False)
        check_split_caller(
            "dense-decode",
            lambda s: attention_decode._stream_op(
                q_dense, k_dense, k_dense, sp_dense, None, scale=None, table=None, sources=None,
                out_dtype=jnp.float32, splits=s),
            sm90, expect_template=True)

        q_paged = jax.ShapeDtypeStruct((2, 4, 2, 64), jnp.bfloat16)
        pool = jax.ShapeDtypeStruct((2, 256, 16, 64), jnp.bfloat16)
        table = jax.ShapeDtypeStruct((2, 128), jnp.int32)
        sp_paged = template.spans(4, 2048, 2, causal=False)
        check_split_caller(
            "paged-decode",
            lambda s: attention_decode._stream_op(
                q_paged, pool, pool, sp_paged, None, scale=None, table=table, sources=None,
                out_dtype=jnp.float32, splits=s),
            sm90, expect_template=True)

        # Parted fp32 split forward (`parts == 3` on `sm90` `wgmma`, where `loads_parts` holds): logical
        # batch must divide by `parts` as `_launch_flops` does.
        q_fp32 = jnp.zeros((1, 128, 2, 64), jnp.float32)
        k_fp32 = jnp.zeros((1, 1024, 2, 64), jnp.float32)
        sp_fp32 = template.spans(128, 1024, 1, causal=False)

        def make_sm90_fp32(s: int):
            op, args = attention_mosaic._forward_call(
                q_fp32, k_fp32, k_fp32, sp_fp32, None, scale=None, natural=False, splits=s)
            assert op.parts > 1
            return op, op.bind(*args, residuals=template.Kept.NONE, interpret=False)

        with jax.default_matmul_precision("default"):
            check_split_caller("sm90-fp32-parted-split", make_sm90_fp32, sm90, expect_template=True)

    # Second distinct caller: standalone split forward on Ampere (`sm80`, `Kept.NONE` full-form split).
    with generation.assumed("sm80"):
        sm80 = generation.gpu_target()
        q_amp = jax.ShapeDtypeStruct((1, 64, 4, 128), jnp.bfloat16)
        k_amp = jax.ShapeDtypeStruct((1, 1024, 2, 128), jnp.bfloat16)
        sp_amp = template.spans(64, 1024, 1, causal=False)

        def make_amp(s: int):
            op, args = attention_mosaic._forward_call(
                q_amp, k_amp, k_amp, sp_amp, None, scale=None, natural=False, splits=s)
            return op, op.bind(*args, residuals=template.Kept.NONE, interpret=False)

        check_split_caller("sm80-standalone-split", make_amp, sm80, expect_template=False)

    # `require_decides=True` skips non-deciding `plain` walks (compute-bound packed rows on `sm100` where
    # `streams` is False) while `attention_decode.planned` still plans `("scaled", "bounded")`.
    assert hasattr(emission, "launched_from") and hasattr(emission, "emitted_of")
    with generation.assumed("sm100"):
        sm100 = generation.gpu_target()
        q_b200 = jnp.zeros((1, 64, 64, 128), jnp.bfloat16)
        k_b200 = jax.ShapeDtypeStruct((1, 2048, 8, 128), jnp.bfloat16)
        sp_b200 = template.spans(64, 2048, 1, causal=False)
        rows, row_spans, _ = attention_decode.packed(q_b200, sp_b200, 8)
        assert attention_decode.plan(
            rows, k_b200, k_b200, row_spans, template.Hooks(), scale=None, target=sm100,
            walk="plain", require_decides=True) is None
        work, *_ = attention_decode.planned(q_b200, k_b200, k_b200, sp_b200, template.Hooks())
        assert work is not None and set(work) == {"scaled", "bounded"}, work


def test_backward_derivation_caches_and_dkv_properties_match_fresh():
    """`BackwardTiles.dkv`/`dkv_apart`, `MosaicBackward._BACKWARD_SCOPES`, and `BackwardRegisters.at`
    preserve exact parity with fresh uncached derivation across sm80/sm90 fused, shared-keys, and two-launch
    candidates while reusing scopes across calls sharing GPU staging facts."""
    from dew.nn.kernels.templates import attention_mosaic_registers, resources

    plain = attention_mosaic.BackwardTiles(64, 64, 2, 1, fused=False, family=WGMMA)
    assert plain.dkv is plain and not plain.dkv_apart and not plain.queries_first
    for cfg in (
        dataclasses.replace(plain, dkv_stages=3),
        dataclasses.replace(plain, dkv_family=WGMMA, dkv_consumers=1, dkv_blocks=(64, 64)),
        dataclasses.replace(plain, dkv_family="wgmma.fed", dkv_consumers=2),
        dataclasses.replace(plain, fused=True),
        dataclasses.replace(plain, fused=True, dkv_family="wgmma.fed", dkv_consumers=2),
        dataclasses.replace(plain, dkv_blocks=(64, 128), dkv_stages=3),
    ):
        bq, bk = cfg.dkv_blocks or (cfg.block_q, cfg.block_k)
        expected_dkv = dataclasses.replace(
            cfg, family=cfg.dkv_family or cfg.family, consumers=cfg.dkv_consumers or cfg.consumers,
            block_q=bq, block_k=bk, stages=cfg.dkv_stages or cfg.stages,
            dkv_family=None, dkv_consumers=None, dkv_blocks=None, dkv_stages=None)
        expected_apart = dataclasses.replace(expected_dkv, stages=cfg.stages) != dataclasses.replace(
            cfg, dkv_family=None, dkv_consumers=None, dkv_blocks=None, dkv_stages=None)
        assert cfg.dkv == expected_dkv, cfg
        assert cfg.dkv_apart == expected_apart, cfg
        assert cfg.queries_first == (cfg.fused and not expected_apart), cfg

    spans_causal = template.spans(1024, 1024, 1, causal=True)
    spans_full = template.spans(1024, 1024, 1, causal=False)
    for gen in ("sm80", "sm90"):
        with generation.assumed(gen):
            target = generation.gpu_target()
            attention_mosaic._BACKWARD_SCOPES.clear()
            attention_mosaic._BACKWARD_OFFERED.clear()
            attention_mosaic_registers._backward_registers_cached.cache_clear()
            for width, kv_heads, dtype, accurate, spans in (
                (128, 8, jnp.bfloat16, False, spans_causal),
                (128, 2, jnp.bfloat16, False, spans_full),
                (256, 4, jnp.bfloat16, False, spans_causal),
                (128, 4, jnp.float16, True, spans_causal),
            ):
                q = jax.ShapeDtypeStruct((1, 1024, 8, width), dtype)
                k = jax.ShapeDtypeStruct((1, 1024, kv_heads, width), dtype)
                res = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(q.shape))
                op, args = attention_mosaic._backward_call(
                    q, k, k, spans, None, q, res, scale=None,
                    natural=accurate, accurate=accurate)
                ba = op.bind(*args, interpret=False)
                offered = op._offered(ba, target)
                assert offered and op._offered(ba, target) is offered, (gen, width, kv_heads, dtype, accurate)
                cands = op.candidates(ba, target)
                assert cands, (gen, width, kv_heads, dtype, accurate)
                for cfg in cands:
                    cached_bytes = op.staged_bytes(ba, cfg, target)
                    cached_models = op._launch_models(ba, cfg, target)
                    attention_mosaic._BACKWARD_SCOPES.clear()
                    attention_mosaic_registers._backward_registers_cached.cache_clear()
                    fresh_scopes = op._scopes_with_bytes(ba, cfg, target)
                    fresh_bytes = max(resources.shared_bytes(e.layout, e.scope) for e, _ in fresh_scopes)
                    assert cached_bytes == fresh_bytes, (gen, cfg, cached_bytes, fresh_bytes)
                    assert op._launch_models(ba, cfg, target) == cached_models, (gen, cfg)
            assert len(attention_mosaic._BACKWARD_SCOPES) > 0 and len(attention_mosaic._BACKWARD_OFFERED) > 0
