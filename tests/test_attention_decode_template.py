"""Template decode (`attention_decode`): packed work-list decode, paged pools, pricing, split spans,
fp32 parted decode, and per-generation compile/zero-glue gates."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import qkv
from generation_support import COMPILES_ON_CPU, INTERPRETS
from reference_error import assert_as_exact, equations

from dew.nn import programs
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_decode,
    attention_mosaic,
    attention_mosaic_forward,
    bundles,
    cost,
    emission,
    merged,
)
from dew.nn.kernels.templates.hooks import Hook, Side

KEYS = 256
SEEDS = 8
PAGE = 128
CALLS = {"one-query": (1, 8, 2), "verify-four": (4, 8, 2)}
LENGTHS, STARTS = (200, 37), (0, 16)


def _spans(positions: int) -> template.KeySpans:
    return template.spans(positions, KEYS, len(LENGTHS), lengths=jnp.asarray(LENGTHS, jnp.int32),
                          starts=jnp.asarray(STARTS, jnp.int32))


def _normals(query_shape: tuple[int, ...], kv_shape: tuple[int, ...], dtype, seed: int) -> tuple:
    return qkv(query_shape, dtype, seed, kv_shape)


def a_verify_block_through_the_route_is_on_par(drafts: int) -> None:
    """GPU cell (`test_gpu_attention_kernels.py`): causal `CrossDocuments` verify block via route."""
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.documents import CrossDocuments

    rows, keys = 2, 4096
    held = np.asarray([keys - drafts, 1000], np.int32)
    documents = CrossDocuments(np.ones((rows, drafts), np.int32),
                               (np.arange(keys)[None] < (held + drafts)[:, None]).astype(np.int32))

    def attended(implementation):
        def attend(query, key, value):
            return scaled_dot_product_attention(query, key, value, causal=True, segment_ids=documents,
                                                implementation=implementation)

        return attend

    draw = functools.partial(_normals, (rows, drafts, 32, 128), (rows, keys, 8, 128), jnp.bfloat16)
    assert_as_exact(jax.jit(attended("template")), jax.jit(attended("reference")), draw,
                    f"verify block of {drafts} through the route", seeds=SEEDS)


def served_small_pages() -> tuple[int, ...]:
    """Sub-tile page sizes served by this GPU's family (`Transport.gathers_rows`)."""
    family = bundles.of(generation.device_generation(), jnp.bfloat16)
    return (16, 4, 1) if family.gathers_rows else ()


def a_paged_decode_step_of_small_pages_is_on_par(page: int) -> None:
    """GPU cell (`test_gpu_attention_kernels.py`): sub-tile paged decode on GPU vs dense reference."""
    keys, kv_heads = 4096, 8
    per_row = keys // page
    lengths = np.asarray([keys, keys - 77], np.int32)
    table = np.random.default_rng(page).permutation(2 * per_row).reshape(2, per_row).astype(np.int32)

    def gathered(pool):
        rows = pool[:, table]
        return jnp.transpose(rows, (1, 2, 3, 0, 4)).reshape(2, keys, kv_heads, pool.shape[-1])

    draw = functools.partial(_normals, (2, 1, 32, 128), (kv_heads, 2 * per_row, page, 128), jnp.bfloat16)

    def ours(query, key_pool, value_pool):
        spans = template.spans(1, keys, 2, lengths=lengths)
        return attention_decode.attend(query, key_pool, value_pool, spans, table=jnp.asarray(table))

    def reference(query, key_pool, value_pool):
        return template.reference(query, gathered(key_pool), gathered(value_pool),
                                  template.spans(1, keys, 2, lengths=lengths))

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, f"paged decode of {page}-key pages on a GPU",
                    seeds=SEEDS)


_PAGED_DECODE_CASES = (
    (("sm90",), PAGE, 64, "verify-four"),
    (("sm90", "sm80"), 16, 128, "verify-four"),
    (("sm90", "sm80"), 1, 64, "one-query"),
)


@INTERPRETS
def test_a_paged_decode_step_through_the_template_is_on_par_interpreted():
    """Paged decode over whole-tile (`128`), 16-key width-128 (`piece_copies`), and 1-key pages across
    Hopper and Ampere under the interpreter holds Check 1 against dense reference."""
    for devices, page, width, call in _PAGED_DECODE_CASES:
        positions, heads, kv_heads = CALLS[call]
        spans = _spans(positions)
        per_row = KEYS // page
        table = jnp.asarray(np.random.default_rng(page).permutation(2 * per_row).reshape(2, per_row),
                            jnp.int32)

        def gathered(pool, table=table, kv_heads=kv_heads):
            rows = pool[:, table]
            return jnp.transpose(rows, (1, 2, 3, 0, 4)).reshape(len(LENGTHS), KEYS, kv_heads, pool.shape[-1])

        def ours(query, key_pool, value_pool, devices=devices, spans=spans, table=table):
            out = {}
            for device in devices:
                with generation.assumed(device):
                    out[device] = attention_decode.attend(query, key_pool, value_pool, spans, interpret=True,
                                                          table=table)
            return out

        def reference(query, key_pool, value_pool, devices=devices, gathered=gathered, spans=spans):
            return dict.fromkeys(devices, template.reference(query, gathered(key_pool), gathered(value_pool),
                                                             spans))

        def draw(seed: int, positions=positions, heads=heads, width=width, kv_heads=kv_heads,
                 per_row=per_row, page=page):
            streams = jax.random.split(jax.random.key(seed), 3)
            query = jax.random.normal(streams[0], (len(LENGTHS), positions, heads, width), jnp.bfloat16)
            pools = (jax.random.normal(stream, (kv_heads, 2 * per_row, page, width), jnp.bfloat16)
                     for stream in streams[1:])
            return query, *pools

        assert_as_exact(jax.jit(ours), jax.jit(reference), draw,
                        f"template paged decode {call} {page} {width} {'+'.join(devices)}", seeds=SEEDS)


@COMPILES_ON_CPU
def test_a_decode_steps_price_reads_its_keys_and_a_paged_pool_walks_no_fewer_steps():
    """`attention_decode.priced_step`: bytes, span, and seconds grow with keys; paged pool walks >= dense."""
    target = generation.gpu_target("sm90")

    def priced(keys, page_size=None):
        return attention_decode.priced_step(target, rows=1, queries=1, keys=keys, heads=8, kv_heads=2,
                                            width=128, dtype=jnp.bfloat16, page_size=page_size)

    dense, longer, paged = priced(1024), priced(2048), priced(1024, page_size=64)
    assert dense is not None and longer is not None and paged is not None
    assert dense.kernels >= 1 and dense.device_bytes > 0
    assert longer.device_bytes > dense.device_bytes and longer.span >= dense.span and paged.span >= dense.span
    assert cost.seconds(longer, target) > cost.seconds(dense, target) > 0


SPLIT_SPANS = {
    "ten tiles in three": ("full", 64, 640, 1, "wgmma", 3, 4, (10, 10)),
    "a causal pair in two": ("causal", 256, 256, 2, "wgmma", 2, 3, (10, 10)),
}


def _split_work(form: str, queries: int, keys: int, consumers: int, family: str, splits: int):
    query = jnp.zeros((1, queries, 2, 64), jnp.bfloat16)
    key = jnp.zeros((1, keys, 2, 64), jnp.bfloat16)
    spans = template.spans(queries, keys, 1, causal=form == "causal")
    with generation.assumed("sm90"):
        op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None, natural=False,
                                                  splits=splits, out_dtype=jnp.float32)
        tiles = attention_mosaic.Tiles(64, 64, 2, consumers, family=family)
        with tuning.pinned({attention_mosaic.MosaicForward: tiles}):
            kept = template.Kept.OUTPUT if splits > 1 else template.Kept.NONE
            traced = jax.make_jaxpr(lambda *operands: op(*operands, residuals=kept, interpret=False))(*args)
    (work,) = [emission.work_of(equation) for equation in programs.equations(traced.jaxpr)
               if equation.primitive in programs.NATIVE_KERNELS
               and attention_mosaic_forward.NATURAL_NAME not in equation.params["name"]]
    assert work is not None
    return work


def test_a_split_launchs_span_is_its_longest_slice():
    """Split launch work spans its longest slice and preserves tensor FLOPs and non-zero issued units."""
    for form, queries, keys, consumers, family, splits, span, steps in SPLIT_SPANS.values():
        split = _split_work(form, queries, keys, consumers, family, splits)
        unsplit = _split_work(form, queries, keys, consumers, family, 1)
        assert split.span == span
        assert unsplit.flops > 0 and unsplit.exponentials > 0
        assert form != "causal" or min(split.integer_operations, unsplit.integer_operations) > 0
        for unit in cost.ISSUED_UNITS:
            shares = getattr(split, unit) * steps[1], getattr(unsplit, unit) * steps[0]
            assert shares[0] == shares[1] if unit == "flops" else shares[0] >= shares[1], (form, unit)

    # Row 16375: GPU attention kernel flow uses declared `contracts.EDGES` only and preserves reachable
    # small-page, contract-edge, and verify cells under the active `part3`/`part6` tests.
    import test_contracts_attention as contracts
    import test_gpu_attention_kernels as gpu_kernels

    def dispatched(gen: str) -> tuple[list[str], list[str]]:
        seen: list[list[str]] = []
        with pytest.MonkeyPatch.context() as patch, generation.assumed(gen):
            patch.setattr(gpu_kernels, "run_cells", lambda cells: seen.append([cell.label for cell in cells]))
            gpu_kernels.test_the_attention_kernels_run_on_this_gpu_part3()
            gpu_kernels.test_the_attention_kernels_run_on_this_gpu_part6()
        return seen[0], seen[1]

    p3, p6 = dispatched("sm90")
    assert len(p3) + len(p6) == len({*p3, *p6})
    assert all(label.rsplit(": ", 1)[-1] in contracts.EDGES
               for label in (*p3, *p6) if "holds every order:" in label)
    assert any("16-key pages" in label for label in p3) and any("4-key pages" in label for label in p3)
    assert any("holds every order: normal" in label for label in p6)
    _, p6_80 = dispatched("sm80")
    assert any("verify block of 16" in label for label in p6_80)


@INTERPRETS
def test_an_fp32_decode_steps_programs_are_its_walks_grid_and_its_step_is_on_par_interpreted():
    """fp32 parted decode launch grid matches `launch_programs * slices` (64/slice) and holds Check 1."""
    keys, heads, kv_heads = 1024, 16, 8
    spans = template.spans(1, keys, 8, lengths=jnp.full((8,), keys, jnp.int32))
    query = jnp.zeros((8, 1, heads, 64), jnp.float32)
    key = jax.ShapeDtypeStruct((8, keys, kv_heads, 64), jnp.float32)
    tiles = attention_mosaic.Tiles(64, 64, 2, 1, family="wgmma", columns=32)
    with (generation.assumed("sm90"), tuning.pinned({attention_mosaic.MosaicForward: tiles}),
          jax.default_matmul_precision("default")):
        work, rows, *_ = attention_decode.planned(query, key, key, spans, template.Hooks())
        traced = jax.make_jaxpr(lambda q, k, v: attention_decode.attend(q, k, v, spans, interpret=True))(
            query, key, key).jaxpr
    walks = [math.prod(size for axis, size in equation.params["meshes"][0].shape.items()
                       if axis not in ("wg", "warp", "lane"))
             for equation in equations(traced) if "attention_forward" in str(equation.params.get("name"))]
    assert walks and set(walks) == {attention_decode.launch_programs(rows, tiles) * work["plain"].slices}
    assert attention_decode.launch_programs(rows, tiles) == 64

    eval_keys = 128
    eval_spans = template.spans(1, eval_keys, 1, lengths=jnp.full((1,), eval_keys, jnp.int32))
    draw = functools.partial(_normals, (1, 1, 4, 64), (1, eval_keys, 1, 64), jnp.float32)

    def ours(q_in, k_in, v_in):
        with generation.assumed("sm90"), jax.default_matmul_precision("default"):
            return attention_decode.attend(q_in, k_in, v_in, eval_spans, interpret=True)

    assert_as_exact(jax.jit(ours), jax.jit(lambda q_in, k_in, v_in: template.reference(
        q_in, k_in, v_in, eval_spans)), draw, "template fp32 decode of 128 keys", seeds=SEEDS)


def _gated(o, g):
    return o * jax.nn.sigmoid(g)


def _head_gated(o, h_p):
    assert h_p.shape == ()
    return o * jax.nn.sigmoid(h_p)


def _query_gated(o, q_p):
    assert o.ndim == 2 and q_p.ndim == 2 and q_p.shape == (o.shape[0], 1)
    return o * jax.nn.sigmoid(q_p[:, :1])


_GEN_VARIANTS = {
    "sm80": ((128,), ("split",), ("softcap-d64-decode", "softcap-d256-prefill")),
    "sm90": ((128, 256), ("single", "split", "single-head", "single-query"),
             ("softcap-d64-decode", "windowed-d128-decode")),
    "sm100": ((256,), ("split",), ("softcap-d64-decode",)),
    "sm120": ((128,), ("split",), ("softcap-d256-prefill",)),
}


def _hooked_step(step: str) -> tuple:
    if step in ("single", "split"):
        batch, keys = (32, 256) if step == "single" else (1, 1024)
        q = jax.ShapeDtypeStruct((batch, 1, 8, 128), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((batch, keys, 2, 128), jnp.bfloat16)
        spans = template.spans(1, keys, batch, causal=False)
        sinks = jnp.zeros((8,), jnp.float32)

        def gated(q_in, k_in, v_in, g_in):
            hooks = template.Hooks(initial=template.sinks(sinks, batch, 1, 128),
                                   output=Hook(_gated, (Side(g_in, template.Kind.OUTPUT),)))
            return attention_decode.attend(q_in, k_in, v_in, spans, hooks, interpret=False)

        return gated, (q, k, k, q), _gated if step == "split" else None
    param, kind, mod = {"single-head": (jax.ShapeDtypeStruct((8,), jnp.float32), template.Kind.HEAD,
                                        _head_gated),
                        "single-query": (jax.ShapeDtypeStruct((32, 8, 1), jnp.bfloat16), template.Kind.QUERY,
                                         _query_gated)}[step]
    q = jax.ShapeDtypeStruct((32, 1, 8, 128), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((32, 256, 2, 128), jnp.bfloat16)
    spans = template.spans(1, 256, 32, causal=False)

    def deferred(q_in, k_in, v_in, p_in):
        hooks = template.Hooks(output=Hook(mod, (Side(p_in, kind),)))
        return attention_decode.attend(q_in, k_in, v_in, spans, hooks, interpret=False)

    return deferred, (q, k, k, param), mod


def _softcap_or_windowed(case: str) -> tuple:
    capped = template.Hooks(score=Hook(template.Capped(30.0)))
    if case == "softcap-d64-decode":
        spans = template.spans(1, 32768, 32, lengths=jnp.full((32,), 32768, jnp.int32))
        operands = (jax.ShapeDtypeStruct((32, 1, 32, 64), jnp.bfloat16),
                    *(jax.ShapeDtypeStruct((32, 32768, 8, 64), jnp.bfloat16),) * 2)
        return (lambda q, k, v: attention_decode.attend(q, k, v, spans, capped, interpret=False)), operands
    if case == "windowed-d128-decode":
        spans = template.spans(1, 4096, 128, lengths=jnp.full((128,), 4096, jnp.int32),
                               starts=jnp.full((128,), 3072, jnp.int32))
        operands = (jax.ShapeDtypeStruct((128, 1, 32, 128), jnp.bfloat16),
                    *(jax.ShapeDtypeStruct((128, 4096, 8, 128), jnp.bfloat16),) * 2)
        return (lambda q, k, v: attention_decode.attend(q, k, v, spans, None, interpret=False)), operands
    spans = template.spans(1024, 1024, 1, causal=True)
    operands = (jax.ShapeDtypeStruct((1, 1024, 16, 256), jnp.bfloat16),
                *(jax.ShapeDtypeStruct((1, 1024, 4, 256), jnp.bfloat16),) * 2)
    return (lambda q, k, v: attention_mosaic.forward(q, k, v, spans, capped, natural=False)), operands


def _zero_glue_trace_evidence(traced):
    from jax._src.pallas import mpmd
    from jax.core import ShapedArray

    from dew.nn.kernels.templates import assembled

    eqns = list(programs.equations(traced.jaxpr.jaxpr))
    split_q_shapes = [
        tuple(eq.invars[0].aval.shape) for eq in eqns
        if eq.primitive is mpmd.mpmd_map_p
        and assembled.kernel_of(eq.params["meshes"][0].kernel_name)[0].startswith("attention_forward")
        and isinstance(eq.invars[0].aval, ShapedArray)]
    merge_s_shapes = [
        tuple(eq.invars[1].aval.shape) for eq in eqns
        if eq.primitive is merged.merged_padded_p and isinstance(eq.invars[1].aval, ShapedArray)]
    pads = [tuple(eq.outvars[0].aval.shape) for eq in eqns
            if eq.primitive is jax.lax.pad_p and isinstance(eq.outvars[0].aval, ShapedArray)
            and eq.outvars[0].aval.dtype == jnp.bfloat16]
    stat_transposes = [
        tuple(eq.outvars[0].aval.shape) for eq in eqns
        if eq.primitive is jax.lax.transpose_p and isinstance(eq.outvars[0].aval, ShapedArray)
        and eq.outvars[0].aval.dtype == jnp.float32 and len(eq.outvars[0].aval.shape) == 5]
    return split_q_shapes, merge_s_shapes, pads, stat_transposes


def _decode_variant_cases(generation_name: str):
    from fla_gdn_support import KernelCase
    from jax.core import ShapedArray

    from dew.nn.kernels.templates import attention_route

    widths, steps, softcap_cases = _GEN_VARIANTS[generation_name]
    cases: list[KernelCase] = []
    infer_spans = template.spans(256, 2048, 1, causal=False)
    for width in widths:
        query = jax.ShapeDtypeStruct((1, 256, 8, width), jnp.bfloat16)
        key = jax.ShapeDtypeStruct((1, 2048, 2, width), jnp.bfloat16)
        cases.append(KernelCase(f"inference-{width}", lambda ops=(query, key, key): (
            lambda q, k, v: attention_mosaic.forward(q, k, v, infer_spans, natural=False), ops)))

    hooked_specs = [(step, *_hooked_step(step)) for step in steps]
    for step, call, operands, merged_mod in hooked_specs:
        def trace_evidence(traced, merged_mod=merged_mod):
            return [(eq.params.get("output_mod") is merged_mod, eq.invars[0].aval.shape[1]
                     if isinstance(eq.invars[0].aval, ShapedArray) else None)
                    for eq in programs.equations(traced.jaxpr.jaxpr)
                    if eq.primitive is merged.merged_padded_p]

        cases.append(KernelCase(step, lambda call=call, operands=operands: (call, operands),
                                trace_evidence=trace_evidence))

    for case in softcap_cases:
        call, operands = _softcap_or_windowed(case)
        cases.append(KernelCase(case, lambda call=call, operands=operands: (call, operands)))

    if generation_name == "sm90":
        q_c = jax.ShapeDtypeStruct((1, 1, 4, 128), jnp.float16)
        k_c = jax.ShapeDtypeStruct((1, 1024, 2, 128), jnp.float16)
        cert_spans = template.spans(1, 1024, 1, causal=False)
        assert attention_decode.serves(q_c, k_c, None, natural=False, target=generation.gpu_target("sm90"))
        cases.append(KernelCase("route-decode-cert", lambda: (
            lambda q_in, k_in, v_in: attention_route.attend(q_in, k_in, v_in, cert_spans, natural=False),
            (q_c, k_c, k_c))))

    q_s = jax.ShapeDtypeStruct((8, 1, 32, 128), jnp.bfloat16)
    k_s = jax.ShapeDtypeStruct((8, 4096, 8, 128), jnp.bfloat16)
    lengths_s = jax.ShapeDtypeStruct((8,), jnp.int32)
    cases.append(KernelCase(
        f"decode-zero-glue-{generation_name}",
        lambda: (lambda q_, k_, v_, lens_: attention_decode.attend(
            q_, k_, v_, template.spans(1, 4096, 8, lengths=lens_), interpret=False),
            (q_s, k_s, k_s, lengths_s)),
        trace_evidence=_zero_glue_trace_evidence))
    return cases, hooked_specs


@COMPILES_ON_CPU
@pytest.mark.parametrize("generation_name", ["sm80", "sm90", "sm100", "sm120"])
def test_decode_and_inference_variants_compile_spill_free(generation_name):
    """Per-generation compile gate: inference, hooked decode, softcap/windowed, route cert, and zero-glue."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures, runs

    cases, hooked_specs = _decode_variant_cases(generation_name)
    with generation.assumed(generation_name):
        found = compile_mosaic_kernels(cases, generation_name)
    assert len(found) == len(cases) and not (failed := mosaic_failures(found)), "\n".join(failed)
    by_name = {record["name"]: record for record in found}
    if generation_name == "sm90":
        cert = by_name["route-decode-cert"]
        assert cert["modules"] and cert["modules"].items() <= cert["certified"].items(), cert
    for step, _, _, merged_mod in hooked_specs:
        record = by_name[step]
        for run in runs([record]):
            merges = run["trace_evidence"]
            if merged_mod is not None:
                assert len(merges) == 1 and merges[0][0], (step, run["build"], merges)
            if step.startswith("single-"):
                assert merges[0][1] == 1, (step, run["build"], merges)
        if step == "split":
            walks = [name.split("__")[0] for certified in record.get("certifications", [])
                     if certified["op"] == "MosaicForward" for name in certified["kernels"]]
            assert walks and all(name.endswith("_split") for name in walks), walks
    for run in runs([by_name[f"decode-zero-glue-{generation_name}"]]):
        split_q_shapes, merge_s_shapes, pads, stat_transposes = run["trace_evidence"]
        assert split_q_shapes and all(shape == (8, 8, 4, 128) for shape in split_q_shapes)
        assert merge_s_shapes and all(shape[:3] == (8, 2, 8) for shape in merge_s_shapes)
        assert not pads and not stat_transposes


@INTERPRETS
def test_decode_skips_query_pad_and_stats_transpose_interpreted():
    """Unpadded single-position decode holds Check 1 against `template.reference`."""
    b, h, kv, keys, d = 2, 16, 4, 256, 64
    spans = template.spans(1, keys, b, lengths=jnp.asarray([193, 256], jnp.int32))

    def ours_interp(q, k, v):
        with generation.assumed("sm80"):
            return attention_decode.attend(q, k, v, spans, interpret=True)

    assert_as_exact(jax.jit(ours_interp), jax.jit(lambda q, k, v: template.reference(q, k, v, spans)),
                    functools.partial(_normals, (b, 1, h, d), (b, keys, kv, d), jnp.bfloat16),
                    "unpadded short-query decode", seeds=SEEDS)
