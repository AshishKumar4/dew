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
from test_attention_template import ROWS as RUN_ROWS, RUN_CASES
from test_attention_template import arguments as run_arguments, geometry as run_geometry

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

    def check_split_caller(label: str, make_op_ba, target):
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
        assert isinstance(stored, tuple) and bool(stored), (label, stored)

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
            sm90)

        q_paged = jax.ShapeDtypeStruct((2, 4, 2, 64), jnp.bfloat16)
        pool = jax.ShapeDtypeStruct((2, 256, 16, 64), jnp.bfloat16)
        table = jax.ShapeDtypeStruct((2, 128), jnp.int32)
        sp_paged = template.spans(4, 2048, 2, causal=False)
        check_split_caller(
            "paged-decode",
            lambda s: attention_decode._stream_op(
                q_paged, pool, pool, sp_paged, None, scale=None, table=table, sources=None,
                out_dtype=jnp.float32, splits=s),
            sm90)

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
            check_split_caller("sm90-fp32-parted-split", make_sm90_fp32, sm90)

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

        check_split_caller("sm80-standalone-split", make_amp, sm80)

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


def test_sm80_full_forward_prices_turns_and_warps_to_pick_two_resident_64x64():
    """On an A100 (`sm80`), `MosaicForward` prices non-overlapping `mma.sync` launches with `serial=True`
    (overlapping turns) and `issued=True` (warp issue-interval hiding), so full-attention `d128` and `d256`
    derive non-narrow 8-warp `64x64` launches (`consumers * resident >= 2`, `consumers == 2` sharing K/V at
    `stages=2` for `d128` and `stages=1` for `d256` inference and training) instead of 1-resident `64x128
    narrow=True` or single-consumer `64x64`, while `d64` keeps at least 8 active warps per SM."""
    spans = template.spans(4096, 4096, 1, causal=False)
    with generation.assumed("sm80"):
        sm80 = generation.gpu_target()
        facts = attention_mosaic._priced(sm80)
        q128 = jax.ShapeDtypeStruct((1, 4096, 32, 128), jnp.bfloat16)
        k128 = jax.ShapeDtypeStruct((1, 4096, 8, 128), jnp.bfloat16)
        op128, args128 = attention_mosaic._forward_call(q128, k128, k128, spans, None, scale=None,
                                                        natural=False)
        ba128 = op128.bind(*args128, residuals=template.Kept.NONE, interpret=False)
        cfg128 = op128.derived(ba128, sm80)
        assert cfg128 is not None and op128.legal(ba128, cfg128, sm80) and not cfg128.narrow, cfg128
        fam128 = attention_mosaic.bundle_of(cfg128, jnp.bfloat16, target=sm80)
        assert (cfg128.block_q, cfg128.block_k) == (fam128.role_rows, fam128.role_rows), cfg128
        assert cfg128.consumers == fam128.shared_consumers, cfg128
        assert op128.resident(ba128, cfg128, sm80) * cfg128.consumers >= fam128.shared_consumers, cfg128
        wide128 = dataclasses.replace(cfg128, block_k=128, consumers=1, narrow=True, relaunch_k=None,
                                      mode=None)
        p_derived = op128.price_config(ba128, cfg128, facts, issued=True)
        p_wide = op128.price_config(ba128, wide128, facts, issued=True)
        assert p_derived is not None and p_wide is not None and p_derived < p_wide, (p_derived, p_wide)

        q64 = jax.ShapeDtypeStruct((1, 4096, 32, 64), jnp.bfloat16)
        k64 = jax.ShapeDtypeStruct((1, 4096, 8, 64), jnp.bfloat16)
        op64, args64 = attention_mosaic._forward_call(q64, k64, k64, spans, None, scale=None, natural=False)
        ba64 = op64.bind(*args64, residuals=template.Kept.NONE, interpret=False)
        cfg64 = op64.derived(ba64, sm80)
        assert cfg64 is not None and not cfg64.narrow, cfg64
        assert op64.resident(ba64, cfg64, sm80) * cfg64.consumers >= fam128.shared_consumers, cfg64

        q256 = jax.ShapeDtypeStruct((1, 4096, 16, 256), jnp.bfloat16)
        k256 = jax.ShapeDtypeStruct((1, 4096, 4, 256), jnp.bfloat16)
        for causal in (True, False):
            sp = template.spans(4096, 4096, 1, causal=causal)
            op256, args256 = attention_mosaic._forward_call(q256, k256, k256, sp, None, scale=None,
                                                            natural=False)
            for kept in (template.Kept.NONE, template.Kept.SPLIT):
                ba256 = op256.bind(*args256, residuals=kept, interpret=False)
                cfg256 = op256.derived(ba256, sm80)
                assert cfg256 is not None and op256.legal(ba256, cfg256, sm80) and not cfg256.narrow, (
                    causal, kept, cfg256)
                fam256 = attention_mosaic.bundle_of(cfg256, jnp.bfloat16, target=sm80)
                assert cfg256.consumers == fam256.shared_consumers, (causal, kept, cfg256)
                assert op256.resident(ba256, cfg256, sm80) * cfg256.consumers >= fam256.shared_consumers, (
                    causal, kept, cfg256)


@INTERPRETS
def test_sm80_two_consumer_shared_forward_matches_single_consumer():
    """An A100 two-consumer shared-KV `64x64 s1` `d256` causal forward (inference and `Kept.SPLIT`
    chunked split-sums training, where consumer 0 and consumer 1 reach different causal diagonals) produces
    bit-identical outputs and residuals to the single-consumer `64x64 s2` launch."""
    kq, kk, kv = jax.random.split(jax.random.PRNGKey(19), 3)
    q = (jax.random.normal(kq, (1, 128, 2, 256)) * 0.2).astype(jnp.bfloat16)
    k = (jax.random.normal(kk, (1, 128, 1, 256)) * 0.2).astype(jnp.bfloat16)
    v = (jax.random.normal(kv, (1, 128, 1, 256)) * 0.2).astype(jnp.bfloat16)
    spans = template.spans(128, 128, 1, causal=True)
    one = attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync")
    two = attention_mosaic.Tiles(64, 64, 1, 2, family="mma.sync")
    with generation.assumed("sm80", interpreted=True):
        with _pinned(one):
            out1 = attention_mosaic.forward(q, k, v, spans, interpret=True)
            res1 = attention_mosaic.forward(q, k, v, spans, residuals=template.Kept.SPLIT, interpret=True)
        with _pinned(two):
            out2 = attention_mosaic.forward(q, k, v, spans, interpret=True)
            res2 = attention_mosaic.forward(q, k, v, spans, residuals=template.Kept.SPLIT, interpret=True)
    np.testing.assert_array_equal(out2, out1)
    np.testing.assert_array_equal(res2[0], res1[0])
    np.testing.assert_array_equal(res2[1], res1[1])
    np.testing.assert_array_equal(res2[2], res1[2])
    split1, split2 = res1[4], res2[4]
    assert isinstance(split1, template.Split) and isinstance(split2, template.Split)
    np.testing.assert_array_equal(split2.others, split1.others)


def test_sm120_backward_prices_measured_reduction_rates_to_derive_fused_d64():
    """Consumer Blackwell (`sm120`) states measured global/whole/pair/TMA reduction rates and searches
    `fewer_rows` on consumer-fed fused launches (`one_launch`), so `d64`, `S4096 d128`, and `S4096 d256`
    causal/full backwards price single-launch (`columns == 1`) fused schedules with zero unpriced work
    (`d128`/`d256` two-consumer `mma.sync.fed`, `d256` `shared_keys=True`)."""
    with generation.assumed("sm120"):
        sm120 = generation.gpu_target()
        facts = attention_mosaic._priced(sm120)
        for width in (64, 128, 256):
            q = jax.ShapeDtypeStruct((1, 4096, 32, width), jnp.bfloat16)
            k = jax.ShapeDtypeStruct((1, 4096, 8, width), jnp.bfloat16)
            res = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(q.shape))
            for causal in (True, False):
                sp = template.spans(4096, 4096, 1, causal=causal)
                op, args = attention_mosaic._backward_call(
                    q, k, k, sp, None, q, res, scale=None, natural=False, accurate=False)
                ba = op.bind(*args, interpret=False)
                cfg = op.derived(ba, sm120)
                assert cfg is not None and cfg.fused and cfg.columns == 1 and op.legal(ba, cfg, sm120), (
                    width, causal, cfg)
                if width == 256:
                    fam = attention_mosaic.bundle_of(cfg, jnp.bfloat16, target=sm120)
                    assert cfg.consumers == fam.consumers and cfg.shared_keys, (width, causal, cfg)
                priced = op.price_config(ba, cfg, facts)
                assert priced is not None and not priced[0], (width, causal, cfg, priced)


def test_tpu_attention_derives_large_forward_tiles_and_parallel_gqa_backward():
    """On TPU v5e/v6e, HBM reread pricing lifts causal S=8192 forward tiles above a single MXU row tile,
    backward skips blocking non-atomic fused candidates in favor of priced parallel two-launch power-of-two
    tiles, and GQA `attention_dkv` sums query heads in-kernel into `[B, Kp, Hk, D]` with parallel grid
    semantics."""
    import math

    from jax.core import ShapedArray

    from dew.nn import programs
    from dew.nn.kernels.templates import mosaic_tpu

    mxu_rows = mosaic_tpu.MXU.role_rows
    long_q = jax.ShapeDtypeStruct((1, 8192, 32, 128), jnp.bfloat16)
    long_k = jax.ShapeDtypeStruct((1, 8192, 8, 128), jnp.bfloat16)
    spans = template.spans(8192, 8192, 1, causal=True)
    res = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(long_q.shape))
    for gen in ("v5e", "v6e"):
        with generation.assumed(gen):
            target = generation.gpu_target()
            f_op, f_args = attention_mosaic._forward_call(
                long_q, long_k, long_k, spans, None, scale=None, natural=False)
            f_ba = f_op.bind(*f_args, residuals=template.Kept.NONE, interpret=False)
            fwd = f_op.derived(f_ba, target)
            assert fwd is not None and fwd.block_q > mxu_rows, (gen, fwd)
            assert (fwd.block_q & (fwd.block_q - 1)) == 0 and (fwd.block_k & (fwd.block_k - 1)) == 0, fwd
            narrow_fwd = dataclasses.replace(fwd, block_q=mxu_rows, mode=None)
            fwd_price = f_op.price_config(f_ba, fwd, target)
            narrow_price = f_op.price_config(f_ba, narrow_fwd, target)
            assert fwd_price is not None and narrow_price is not None and fwd_price < narrow_price, (
                gen, fwd, fwd_price, narrow_price)

            b_op, b_args = attention_mosaic._backward_call(
                long_q, long_k, long_k, spans, None, long_q, res, scale=None, natural=False, accurate=False)
            b_ba = b_op.bind(*b_args, interpret=False)
            cands = b_op.candidates(b_ba, target)
            assert cands and all(not c.fused for c in cands), (gen, cands)
            bwd = b_op.derived(b_ba, target)
            assert bwd is not None and not bwd.fused, (gen, bwd)
            assert (bwd.block_q & (bwd.block_q - 1)) == 0 and (bwd.block_k & (bwd.block_k - 1)) == 0, bwd
            assert bwd.block_q > mxu_rows and bwd.block_k > mxu_rows, (gen, bwd)

    gqa_q = jax.ShapeDtypeStruct((1, 256, 4, 128), jnp.bfloat16)
    gqa_k = jax.ShapeDtypeStruct((1, 256, 2, 128), jnp.bfloat16)
    gqa_sp = template.spans(256, 256, 1, causal=True)
    gqa_res = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(gqa_q.shape))
    with generation.assumed("v5e"):
        v5e = generation.gpu_target()
        b_op, b_args = attention_mosaic._backward_call(
            gqa_q, gqa_k, gqa_k, gqa_sp, None, gqa_q, gqa_res, scale=None, natural=False, accurate=False)
        b_ba = b_op.bind(*b_args, interpret=False)
        bwd = b_op.derived(b_ba, v5e)
        assert bwd is not None and not bwd.fused
        traced = jax.make_jaxpr(lambda *a: b_op._fwd(*a, interpret=False, config=bwd)[0])(*b_args)
        kernels = [eq for eq in programs.equations(traced.jaxpr) if programs.opaque(eq)]
        dkv = next(eq for eq in kernels if eq.params.get("name") == "attention_dkv")
        assert all(s == "parallel" for s in dkv.params["compiler_params"].dimension_semantics)
        out_sizes = [math.prod(v.aval.shape) for v in dkv.outvars if isinstance(v.aval, ShapedArray)]
        assert out_sizes == [1 * 256 * 2 * 128] * 2, dkv.outvars


@pytest.mark.parametrize("case", ["grouped_longest", "key_hook_columns"])
def test_tpu_gqa_backward_scales_longest_and_handles_two_column_key_hook(case):
    """TPU GQA `attention_dkv`: (1) scales `Stated.longest` by `group` while keeping per-query-head total
    FLOPs unchanged; (2) decides `group_dkv` from call-wide hook `kinds` so a two-column launch with a
    `Kind.KEY` score hook concatenates cleanly across column shares."""
    from dew.nn.kernels.templates import emission
    from dew.nn.kernels.templates.hooks import Hook, Side

    sp = template.spans(256, 256, 1, causal=True)
    with generation.assumed("v5e"):
        v5e = generation.gpu_target()
        if case == "grouped_longest":
            q = jax.ShapeDtypeStruct((1, 256, 4, 128), jnp.bfloat16)
            k = jax.ShapeDtypeStruct((1, 256, 2, 128), jnp.bfloat16)
            res = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(q.shape))
            gqa_op, gqa_args = attention_mosaic._backward_call(
                q, k, k, sp, None, q, res, scale=None, natural=False, accurate=False)
            bwd = gqa_op.derived(gqa_op.bind(*gqa_args, interpret=False), v5e)
            assert bwd is not None and not bwd.fused
            mha_op, mha_args = attention_mosaic._backward_call(
                q, q, q, sp, None, q, res, scale=None, natural=False, accurate=False)
            traced_gqa = jax.make_jaxpr(lambda *a: gqa_op._fwd(*a, interpret=False, config=bwd)[0])(*gqa_args)
            traced_mha = jax.make_jaxpr(lambda *a: mha_op._fwd(*a, interpret=False, config=bwd)[0])(*mha_args)
            gqa_launched = emission.launched_kernels(traced_gqa.jaxpr)
            mha_launched = emission.launched_kernels(traced_mha.jaxpr)
            assert gqa_launched is not None and mha_launched is not None
            dkv_gqa = next(w for eq, w in gqa_launched if eq.params.get("name") == "attention_dkv")
            dkv_mha = next(w for eq, w in mha_launched if eq.params.get("name") == "attention_dkv")
            assert dkv_gqa.work.span == 2 * dkv_mha.work.span, (dkv_gqa.work.span, dkv_mha.work.span)
            assert dkv_gqa.work.flops == dkv_mha.work.flops, (dkv_gqa.work.flops, dkv_mha.work.flops)
            return

        wide_q = jax.ShapeDtypeStruct((1, 256, 4, 256), jnp.bfloat16)
        wide_k = jax.ShapeDtypeStruct((1, 256, 2, 256), jnp.bfloat16)
        wide_res = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(wide_q.shape))
        key_bias = jax.ShapeDtypeStruct((1, 4, 256), jnp.float32)
        key_hooks = template.Hooks(
            score=Hook(lambda s, _q, _k, b: s + b, (Side(key_bias, template.Kind.KEY),)))
        kh_op, kh_args = attention_mosaic._backward_call(
            wide_q, wide_k, wide_k, sp, key_hooks, wide_q, wide_res, scale=None, natural=False,
            accurate=False)
        kh_bwd = kh_op.derived(kh_op.bind(*kh_args, interpret=False), v5e)
        assert kh_bwd is not None and not kh_bwd.fused
        split_cfg = dataclasses.replace(kh_bwd, columns=2)
        traced_kh = jax.make_jaxpr(lambda *a: kh_op._fwd(*a, interpret=False, config=split_cfg)[0])(*kh_args)
        assert len(traced_kh.out_avals) >= 4, traced_kh.out_avals


def test_cp_async_shared_keys_requires_per_consumer_rows_to_divide_transposed_rows():
    """On `CpAsync` (`sm80`/`sm86`/`sm89`), shared-keys `_load_shared_kv` loads each consumer's
    `block_k // consumers` rows through `self.lhs`, so `32x32 c2 shared_keys=True` (`own_k = 16`) is refused
    by `MosaicBackward.legal`, keeping `sm80` `d256` fp16 on a non-shared fused launch and `bf16` on `64`-key
    shared-keys while `sm120` TMA `mma.sync.fed` still admits `32x32 c2 shared_keys=True`."""
    sp = template.spans(1024, 1024, 1, causal=True)
    for gen, width, dtype in (("sm86", 128, jnp.bfloat16), ("sm89", 128, jnp.bfloat16),
                              ("sm80", 256, jnp.bfloat16), ("sm80", 256, jnp.float16)):
        q = jax.ShapeDtypeStruct((1, 1024, 8, width), dtype)
        res = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(q.shape))
        with generation.assumed(gen):
            target = generation.gpu_target()
            op, args = attention_mosaic._backward_call(
                q, q, q, sp, None, q, res, scale=None, natural=attention_mosaic.NATURAL, accurate=False)
            ba = op.bind(*args, interpret=False)
            bad = attention_mosaic.BackwardTiles(
                32, 32, 1, 2, fused=True, family="mma.sync", shared_keys=True)
            assert not op.legal(ba, bad, target), (gen, width, dtype, bad)
            cfg = op.derived(ba, target)
            assert cfg is not None and op.legal(ba, cfg, target), (gen, width, dtype, cfg)
            fam = attention_mosaic.bundle_of(cfg, dtype, target=target)
            if cfg.shared_keys:
                assert (cfg.block_k // cfg.consumers) % fam.transposed_rows == 0, (gen, cfg, fam)
            if (gen, width, dtype) == ("sm80", 256, jnp.bfloat16):
                good = attention_mosaic.BackwardTiles(
                    64, 64, 1, 2, fused=True, family="mma.sync", shared_keys=True)
                assert op.legal(ba, good, target), (gen, width, dtype, good)
            if (gen, width, dtype) == ("sm80", 256, jnp.float16):
                assert cfg.fused and not cfg.shared_keys, cfg
    q256 = jax.ShapeDtypeStruct((1, 4096, 16, 256), jnp.bfloat16)
    k256 = jax.ShapeDtypeStruct((1, 4096, 4, 256), jnp.bfloat16)
    res256 = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(q256.shape))
    sp4k = template.spans(4096, 4096, 1, causal=True)
    with generation.assumed("sm120"):
        sm120 = generation.gpu_target()
        op, args = attention_mosaic._backward_call(
            q256, k256, k256, sp4k, None, q256, res256, scale=None,
            natural=attention_mosaic.NATURAL, accurate=False)
        ba = op.bind(*args, interpret=False)
        tma_shared = attention_mosaic.BackwardTiles(
            32, 32, 1, 2, fused=True, family="mma.sync.fed", shared_keys=True)
        assert op.legal(ba, tma_shared, sm120)
        assert attention_mosaic.bundle_of(tma_shared, jnp.bfloat16, target=sm120).transposed_rows == 32


def _hand_by_kernel(query, key, spans, config, target) -> tuple[dict, dict, attention_mosaic.Tiles]:
    """A training forward of `query` over `key` (its residuals split) at `config` (its derivation's where
    None): the hand model's registers for each kernel its launches name (`attention_mosaic_registers`: the walk, its
    natural rewalk at `Tiles.relaunch`, the peak walk; a rare call's scaled op's for a `scaled` kernel), and
    its emission's (`lowered.kernels_live`), both by the kernel's name, and the config."""
    from dew.nn.kernels.lowered import kernels_live

    hand: dict[str, int] = {}
    live: dict[str, int] = {}
    for scaled in (False, True):
        op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None,
                                                  natural=attention_mosaic.NATURAL, scaled=scaled)
        ba = op.bind(*args, residuals=template.Kept.SPLIT, interpret=False)
        config = op.derived(ba, target) if config is None else config
        if not scaled:
            pinned = op.replace(config=config)
            live = kernels_live(jax.jit(lambda q, k, v, pinned=pinned, args=args: pinned(
                q, k, v, *args[3:], residuals=template.Kept.SPLIT, interpret=False)).trace(*args[:3]).jaxpr)
        walks = {"training": op.registers(ba, config, target=target),
                 "training_natural": op.registers(ba, config.relaunch, target=target),
                 "peaks": op.registers(ba, config, target=target, peaks=True)}
        walks["peaks_natural"] = walks["peaks"]
        for name in live:
            kind = name.removeprefix("attention_").split("_columns")[0].removesuffix("_scaled")
            if ("scaled" in name) == scaled and kind in walks:
                hand[name] = walks[kind]
    return hand, live, config


def test_liveness_words_caches_layout_word_counts_across_calls():
    """`liveness.words` computes identical 32-bit register counts across layouts and reuses its module-level
    cache across repeated `emission.emitted_of` counts sharing `(shape, dtype, layout, threads)`. The hand
    register model the derivation prices with (`attention_mosaic_registers`) holds what emission counts: a
    training forward's derived tiles at widths 64, 128 and 256 the registers a consumer holds as their
    launches trace (`lowered.kernels_live`), and a backward's derived fused tiles and its first split ones
    each launch's spill verdict against its budget (`within`), so the two cannot drift apart."""
    from dew.nn.kernels.lowered import kernels_live
    from dew.nn.kernels.templates import cost, emission, liveness, resources

    query = jax.ShapeDtypeStruct((1, 128, 2, 64), jnp.bfloat16)
    spans = template.spans(128, 128, 1, causal=True)
    config = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA)
    with generation.assumed("sm90"):
        op, args = attention_mosaic._forward_call(query, query, query, spans, None, scale=None, natural=True)
        traced = jax.make_jaxpr(lambda *operands: op._fwd(*operands, residuals=template.Kept.NONE,
                                                          interpret=False, config=config)[0])(*args)
    kernel = next(eq for eq in programs.equations(traced.jaxpr) if eq.primitive in programs.NATIVE_KERNELS)
    stated = cost.Stated(steps=4)
    liveness._shaped_words.cache_clear()
    first = emission.emitted_of(kernel, stated)
    assert first.live and max(first.live) > 0
    after_first = liveness._shaped_words.cache_info()
    assert after_first.misses > 0 and after_first.hits > 0
    second = emission.emitted_of(kernel, stated)
    assert second == first
    after_second = liveness._shaped_words.cache_info()
    assert after_second.misses == after_first.misses and after_second.hits > after_first.hits

    # The training forward's launches as a step takes them (its residuals split), counted as they trace: each
    # kernel by the name its launch gave it (`lowered.kernels_live`) against the hand model's walk of that
    # kernel (`_hand_by_kernel`). An H100's folded training walk's count is the hand model's; its natural
    # rewalk, its peak walk, a rare call's scaled walks, and a register-fed family's walks (an interpreted test's runs
    # call at 64 x 32 on one consumer) hold at most the hand model's.
    causal = template.spans(4096, 4096, 1, causal=True)
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        for width in (64, 128, 256):
            wide = jax.ShapeDtypeStruct((1, 4096, 8, width), jnp.bfloat16)
            hand, live, config = _hand_by_kernel(wide, wide, causal, None, target)
            assert live["attention_training"] == hand["attention_training"], (width, config, hand, live)
            assert set(live) <= set(hand) and all(count <= hand[name] for name, count in live.items()), (
                width, config, hand, live)
            assert max(live.values()) <= resources.consumer_registers(config.consumers), (width, live)
        runs = RUN_CASES["runs-causal"]
        queries, keys = run_geometry(runs)
        hand, live, _ = _hand_by_kernel(
            jax.ShapeDtypeStruct((RUN_ROWS, queries, 2, 64), jnp.bfloat16),
            jax.ShapeDtypeStruct((RUN_ROWS, keys, 1, 64), jnp.bfloat16),
            template.spans(queries, keys, RUN_ROWS, **run_arguments(runs)),
            attention_mosaic.Tiles(64, 32, 2, 1, family="mma.sync.fed", relaunch_k=32, relaunch_consumers=1,
                                   relaunch_columns=32, columns=32), target)
        assert live and all(count <= hand[name] for name, count in live.items()), (hand, live)

        # The backward's launches: the hand model's spill verdict for each (`within` its budget) is the one
        # the emitted count gives.
        wide = jax.ShapeDtypeStruct((1, 4096, 8, 128), jnp.bfloat16)
        op, args = attention_mosaic._backward_call(
            wide, wide, wide, causal, None, wide, _residuals(wide.shape), scale=None,
            natural=attention_mosaic.NATURAL, accurate=False)
        ba = op.bind(*args, interpret=False)
        derived = op.derived(ba, target)
        assert derived is not None and derived.fused, derived
        for config in (derived, next(each for each in op.candidates(ba, target) if not each.fused)):
            dq, dkv = op._launch_registers(ba, config, target=target)
            pinned = op.replace(config=config)
            counted = kernels_live(jax.jit(lambda *operands, pinned=pinned: pinned(
                *operands, interpret=False)).trace(*args).jaxpr)
            launches = (("attention_dkv", dkv),) + (() if config.fused else (("attention_dq", dq),))
            for name, hand in launches:
                emitted = max(live for kernel, live in counted.items() if kernel.startswith(name))
                assert op.within(hand, config) == op.within(emitted, config), (config, name, hand, emitted)


@COMPILES_ON_CPU
def test_sass_listing_skips_dataflow_with_identical_rules_and_memoizes_cubins():
    """`sass.sass_listing` passes `--no-dataflow` to `nvdisasm` while preserving labels, instructions, and
    every SASS rule reader (`reconfigured`, `spilled_roles`, `uses_tmem`, `sass_findings_of`), and memoizes
    repeated cubins in-process without invoking `nvdisasm` twice."""
    import subprocess
    import tempfile

    from dew.nn.kernels.templates import assembled, sass

    tool = sass.disassembler()
    assert tool is not None and sass.disassembler() is tool
    query = jax.ShapeDtypeStruct((1, 128, 2, 64), jnp.bfloat16)
    spans = template.spans(128, 128, 1, causal=True)
    tiles = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA)
    with generation.assumed("sm90"), _pinned(tiles):
        exe = lowered_for(lambda query_in, key_in, value_in: attention_mosaic.forward(
            query_in, key_in, value_in, spans, natural=True), (query, query, query), "sm90").compile()
    cubins = [elf for binary, elf in assembled.carried_entries(assembled.executable_thunks(exe))
              if binary.kind == "mosaic_gpu"]
    assert cubins
    elf = cubins[0]
    sass._LISTINGS.clear()
    fast = sass.sass_listing(elf)
    assert fast is not None and sass.sass_listing(elf) is fast
    with tempfile.NamedTemporaryFile(suffix=".cubin") as cubin:
        cubin.write(elf)
        cubin.flush()
        full = subprocess.run([str(tool), "-c", cubin.name],
                              capture_output=True, text=True, check=True).stdout
    def labels(text: str) -> list[str]:
        return [found.group(1) for line in text.splitlines() if (found := sass._LABEL.match(line))]

    def instructions(text: str) -> list[str]:
        return [" ".join(found.group(2).split("(*")[0].split()) for line in text.splitlines()
                if (found := sass._INSTRUCTION.search(line))]

    assert labels(full) and labels(fast) == labels(full)
    assert instructions(full) and instructions(fast) == instructions(full)
    assert sass.reconfigured(fast) == sass.reconfigured(full)
    assert any(value is not None for value in sass.reconfigured(fast))
    assert sass.spilled_roles(fast) == sass.spilled_roles(full)
    assert sass.uses_tmem(fast) == sass.uses_tmem(full)
    assert sass.sass_findings_of(fast) == sass.sass_findings_of(full)
    # Bounded LRU eviction keeps recent entries and promotes cache hits rather than flushing the table.
    sass._LISTINGS.clear()
    try:
        for index in range(sass._MAX_LISTINGS):
            sass._LISTINGS[(tool, index.to_bytes(16, "big"))] = f"dummy-{index}"
        assert sass.sass_listing(elf) == fast
        oldest, kept = (tool, (0).to_bytes(16, "big")), (tool, (1).to_bytes(16, "big"))
        assert len(sass._LISTINGS) == sass._MAX_LISTINGS
        assert oldest not in sass._LISTINGS and kept in sass._LISTINGS
        live_key = next(reversed(sass._LISTINGS))
        sass._LISTINGS.move_to_end(live_key, last=False)
        assert sass.sass_listing(elf) == fast and next(reversed(sass._LISTINGS)) == live_key
    finally:
        sass._LISTINGS.clear()
    # Opcode pre-checks and once-per-instruction loop parsing preserve every SASS rule reader.
    spilled_listing = "\n".join((
        "/*0000*/ USETMAXREG.DEALLOC 0x28 ;",
        "/*0010*/ STL [R2], R4 ;",
        "/*0020*/ USETMAXREG.TRY_ALLOC 0xe8 ;",
        "/*0030*/ LDL R6, [R2] ;",
    ))
    assert sass.spilled_roles(spilled_listing) == (sass.CONSUMERS, sass.PRODUCER)
    assert sass.reconfigured(spilled_listing) == (40, 232)
    assert sass.spilled_roles("/*0000*/ USETMAXREG.DEALLOC 0x28 ;\n/*0010*/ MOV R0, R1 ;") == ()
    assert sass.uses_tmem("/*0000*/ LDTM.16dp256bit.x4 R4, [UR4] ;")
    assert not sass.uses_tmem("// UTC comment without instruction\n/*0000*/ FFMA R0, R1, R2, R3 ;")
    faulty_sass = "\n".join((
        ".L_loop:",
        "/*0000*/ R2UR UR4, R2 ;",
        "/*0010*/ BRA.U.ANY `(.L_loop)` ;",
        ".L_mma:",
        "/*0020*/ HGMMA.64x64x16.F32.BF16 RZ, R4, desc[UR4] gsb0 ;",
        "/*0030*/ MOV R5, R0 ;",
        "/*0040*/ BRA `(.L_mma)` ;",
    ))
    findings = sass.sass_findings_of(faulty_sass)
    assert len(findings) == 3, findings
    retired_sass = "\n".join((
        ".L_mma:",
        "/*0000*/ HGMMA.64x64x16.F32.BF16 R8, R4, desc[UR4] gsb0 ;",
        "/*0010*/ WARPGROUP.DEPBAR.LE SB0, 0x0 ;",
        "/*0020*/ MOV R5, R0 ;",
        "/*0030*/ BRA `(.L_mma)` ;",
    ))
    assert sass.sass_findings_of(retired_sass) == ()
    assert sass.sass_findings_of(".L_loop:\n/*0000*/ FFMA R0, R1, R2, R3 ;\n/*0010*/ BRA `(.L_loop)` ;") == ()


@COMPILES_ON_CPU
def test_compiled_reports_skips_redundant_native_sass_disassembly(monkeypatch):
    """`kernel_compile._compiled_reports` passes `decoded=False` to `_assembly` for the host's native CUDA
    build (whose executable cubin is already disassembled in `_executable_binaries`), avoiding a discarded
    second `nvdisasm` pass while preserving every `Report` field (`registers`, `spilled`, `sass`, `cap`)."""
    import compile_evidence
    import kernel_compile as kc
    from fla_gdn_support import KernelCase

    from dew._devices import cuda_builds
    from dew.nn.kernels.templates import assembled, sass

    native = tuple(cuda_builds())
    assert native
    query = jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.float16)
    spans = template.spans(256, 256, 1, causal=True)

    def forward(q, k, v):
        return attention_mosaic.forward(q, k, v, spans, None, residuals=template.Kept.NONE, natural=True)

    with generation.assumed("sm90"):
        [record] = kc._compiled_here(
            [KernelCase("native-single-disasm", lambda: (forward, (query, query, query)))],
            "sm90", builds=(native[0],))
    assert not kc.mosaic_failures([record]), kc.mosaic_failures([record])
    kernels = record["kernels"]
    assert kernels and all(k["registers"] and k["cap"] is not None for k in kernels), kernels

    assert sass.disassembler() is not None
    sass._LISTINGS.clear()
    kc._assembly.cache_clear()
    monkeypatch.setattr(compile_evidence.records, "recorded", lambda *_: None)
    reports = kc._compiled_reports(record["modules"], "sm90", native[0])
    assert len(reports) == len(kernels) and not sass._LISTINGS, (reports, len(sass._LISTINGS))
    for kernel in kernels:
        found = reports[assembled.launch_name(kernel["kernel"], kernel["launch"])]
        assert found["registers"] == kernel["registers"] and found["spilled"] == kernel["spilled"]
