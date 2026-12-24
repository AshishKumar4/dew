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
from jax.core import ShapedArray
from reference_error import assert_as_exact, equations
from test_attention_mosaic import _sd

from dew._rime import facts as cost
from dew.nn import programs
from dew.nn.attention_terms import RelativeTerms
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_decode,
    attention_mosaic,
    attention_mosaic_forward,
    bundles,
    emission,
    merged,
)
from dew.nn.kernels.templates.hooks import Hook, Side

SEEDS = 8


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

    draw = functools.partial(qkv, (rows, drafts, 32, 128), jnp.bfloat16, kv_shape=(rows, keys, 8, 128))
    assert_as_exact(jax.jit(attended("template")), jax.jit(attended("reference")), draw,
                    f"verify block of {drafts} through the route", seeds=SEEDS)


def served_small_pages() -> tuple[int, ...]:
    """Sub-tile page sizes served by this GPU's family (`Transport.gathers_rows`)."""
    family = bundles.of(generation.device_generation(), jnp.bfloat16)
    return (16, 4, 1) if family is not None and family.gathers_rows else ()


def _paged_check(page: int, keys: int, positions: int, heads: int, kv_heads: int, width: int,
                 lengths: tuple[int, ...], starts=None, devices: tuple[str, ...] = ()) -> None:
    batch, pages = len(lengths), len(lengths) * (keys // page)
    table = jnp.asarray(np.random.default_rng(page).permutation(pages).reshape(batch, -1), jnp.int32)
    spans = template.spans(positions, keys, batch, lengths=jnp.asarray(lengths, jnp.int32),
                           starts=None if starts is None else jnp.asarray(starts, jnp.int32))

    def gathered(pool):
        return pool[:, table].transpose(1, 2, 3, 0, 4).reshape(batch, keys, kv_heads, width)

    def ours(q, k, v):
        if not devices:
            return attention_decode.attend(q, k, v, spans, table=table)
        out = {}
        for device in devices:
            with generation.assumed(device):
                out[device] = attention_decode.attend(q, k, v, spans, table=table, interpret=True)
        return out

    def reference(q, k, v):
        out = template.reference(q, gathered(k), gathered(v), spans)
        return dict.fromkeys(devices, out) if devices else out

    draw = functools.partial(qkv, (batch, positions, heads, width), jnp.bfloat16,
                             kv_shape=(kv_heads, pages, page, width))
    assert_as_exact(jax.jit(ours), jax.jit(reference), draw,
                    f"paged decode of {positions} queries over {keys} keys in pages of {page}", seeds=SEEDS)


def a_paged_decode_step_of_small_pages_is_on_par(page: int) -> None:
    """Sub-tile GPU decode against the dense reference."""
    _paged_check(page, 4096, 1, 32, 8, 128, (4096, 4019))


@INTERPRETS
def test_a_paged_decode_step_through_the_template_is_on_par_interpreted():
    """Whole tiles, sub-tile copies and one-key pages with unequal starts and lengths."""
    for devices, page, width, positions in ((("sm90",), 128, 64, 4), (("sm90", "sm80"), 16, 128, 4),
                                             (("sm90", "sm80"), 1, 64, 1)):
        _paged_check(page, 256, positions, 8, 2, width, (200, 37), (0, 16), devices)


@COMPILES_ON_CPU
def test_a_decode_steps_price_reads_its_keys_and_a_paged_pool_walks_no_fewer_steps():
    """`attention_decode.priced_step`: bytes and span grow with keys, and seconds never fall (a step whose
    grid leaves the GPU idle splits more keys over more programs at a launch's latency); a paged pool walks
    no fewer steps than a dense cache; and a step on a mesh, whose axis is automatic, costs what it does off
    one."""
    target = generation.gpu_target("sm90")

    def priced(keys, page_size=None):
        return attention_decode.priced_step(target, rows=1, queries=1, keys=keys, heads=8, kv_heads=2,
                                            width=128, dtype=jnp.bfloat16, page_size=page_size)

    dense, longer, paged = priced(1024), priced(2048), priced(1024, page_size=64)
    assert dense is not None and longer is not None and paged is not None
    assert dense.kernels >= 1 and dense.device_bytes > 0
    assert longer.device_bytes > dense.device_bytes and longer.span >= dense.span and paged.span >= dense.span
    assert cost.seconds(longer, target) >= cost.seconds(dense, target) > 0
    mesh = jax.sharding.AbstractMesh((2,), ("tensor",), axis_types=(jax.sharding.AxisType.Auto,))
    with jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, target)):
        assert priced(1024) == dense


def _split_work(form: str, queries: int, keys: int, consumers: int, splits: int):
    query = jnp.zeros((1, queries, 2, 64), jnp.bfloat16)
    key = jnp.zeros((1, keys, 2, 64), jnp.bfloat16)
    spans = template.spans(queries, keys, 1, causal=form == "causal")
    with generation.assumed("sm90"):
        # The accurate form's walk, which decides its scaling in-kernel split or not alike.
        op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None, natural=False,
                                                  splits=splits, out_dtype=jnp.float32, accurate=True)
        tiles = attention_mosaic.Tiles(64, 64, 2, consumers, family="wgmma")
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
    for form, q, k, consumers, splits, span in (("full", 64, 640, 1, 3, 4), ("causal", 256, 256, 2, 2, 3)):
        split, unsplit = (_split_work(form, q, k, consumers, count) for count in (splits, 1))
        assert split.span == span
        assert unsplit.flops > 0 and unsplit.exponentials > 0
        assert form != "causal" or min(split.integer_operations, unsplit.integer_operations) > 0
        for unit in cost.ISSUED_UNITS:
            shares = getattr(split, unit), getattr(unsplit, unit)
            assert shares[0] == shares[1] if unit == "flops" else shares[0] >= shares[1], (form, unit)


@COMPILES_ON_CPU
def test_a_b200_decode_step_splits_its_keys_as_its_busiest_multiprocessor_streams_least(monkeypatch):
    """A B200's decode step (bf16, B8 K32768 H32/KV8, width 128) prices its slice counts though the B200
    states no issue interval, among those whose programs fill its multiprocessors, each at the bytes its
    busiest multiprocessor streams (`cost.launch_seconds`): its unpriced fallback split it in 2, 128 programs
    of 148, timed at 336 us against cuDNN's 153; priced at the device's whole stream it took 3, 192 programs
    two to 44 of them, timed at 200 us, where 4, 256 programs two to 108, ran 164 against cuDNN's 147."""
    from test_tuning_store import _timed

    spans = template.spans(1, 32768, 8, lengths=jnp.full((8,), 32768, jnp.int32))
    query = jnp.zeros((8, 1, 32, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((8, 32768, 8, 128), jnp.bfloat16)
    with generation.assumed("sm100"):
        target = generation.gpu_target()
        processors = target.multiprocessors
        work, rows, live, hooks = attention_decode.planned(query, key, key, spans, template.Hooks())
        with tuning.reading():
            uncached, *_ = attention_decode.planned(query, key, key, spans, template.Hooks())
    (walk,) = work.values()
    assert attention_decode.launch_programs(rows, walk.config) * walk.slices >= processors, walk
    assert uncached == work

    # Only the live, length-bounded split has a measurement. Neither the
    # unsplit launch nor the full-key cost proxy may hide its chosen ring.
    with generation.assumed(target), tuning.reading():
        op, bound = attention_decode._stream_op(rows, key, key, live, hooks, scale=None, table=None,
                                               sources=None, partial=True, splits=walk.slices)
        keyed = op.keyed(bound)
        pick = next(c for c in keyed.autotuning_configs if c.block_k == walk.config.block_k
                    and c.stages != walk.config.stages and op.pinnable(bound, op.completed(bound, c)))
        monkeypatch.setitem(op.get_autotuning_cache(), keyed.autotuning_cache_key,
                            tuning.Timings({pick: _timed(1.)}))
        chosen, *_ = attention_decode.planned(query, key, key, spans, template.Hooks())
        assert chosen["plain"].slices == walk.slices
        assert chosen["plain"].config == op.streaming(bound, op.completed(bound, pick), target)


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
    draw = functools.partial(qkv, (1, 1, 4, 64), jnp.float32, kv_shape=(1, eval_keys, 1, 64))
    assert_as_exact(jax.jit(_interpreted_step(eval_spans)),
                    jax.jit(lambda q_in, k_in, v_in: template.reference(q_in, k_in, v_in, eval_spans)), draw,
                    "template fp32 decode of 128 keys", seeds=SEEDS)


def _interpreted_step(spans: template.KeySpans):
    """The template's decode step of `spans` interpreted as an sm90's, at the default matmul precision."""
    def step(q_in, k_in, v_in):
        with generation.assumed("sm90"), jax.default_matmul_precision("default"):
            return attention_decode.attend(q_in, k_in, v_in, spans, interpret=True)

    return step


@INTERPRETS
def test_a_decode_step_past_its_cache_reads_its_keys_alone_interpreted():
    """A grouped decode step whose key lengths reach past its cache's keys and fall short of them (120 keys,
    padded to whole tiles; lengths 127 and 41): its walk takes the lengths as given (`KeySpans.lengths`) and
    reads within the keys alone (`_Program._positions`' clamp), on par with the template's reference."""
    keys = 120
    spans = template.spans(1, keys, 2, lengths=jnp.asarray([keys + 7, 41], jnp.int32))
    draw = functools.partial(qkv, (2, 1, 8, 64), jnp.float32, kv_shape=(2, keys, 2, 64))
    assert_as_exact(jax.jit(_interpreted_step(spans)), jax.jit(lambda q_in, k_in, v_in: template.reference(
        q_in, k_in, v_in, spans)), draw, "template decode of lengths past its keys", seeds=SEEDS)


@INTERPRETS
@pytest.mark.parametrize("keys", [128, 1536], ids=["written out", "a band"])
def test_a_cached_calls_relative_bias_is_packed_with_its_rows_interpreted(keys):
    """A cached call's relative bias (`RelativeTerms.sides`) through the packed decode: three query heads a
    key head, each row's queries at slots of their own over the row `sources` names, one a padding query's
    that reads no key, under a window and each query's own sinks; its bias written out in a cache of no more
    slots than a band's columns, else a band about each query. On par with the reference over it written
    out."""
    extent = 64
    slots = jnp.asarray([[-1, keys - 2, keys - 1], [6, 7, 8]], jnp.int32)
    sources = jnp.asarray([1, 0], jnp.int32)
    ends = slots + 1
    spans = template.KeySpans(jnp.maximum(ends - 100, 0), ends, None, None, keys=keys)

    def terms(states, bank):
        return RelativeTerms(states, bank, slots, jnp.arange(keys))

    def step(q, k, v, states, bank, sinks, *, launched):
        sides = (terms(states, bank).sides() if launched
                 else (Side(terms(states, bank).dense(keys), template.Kind.TILE),))
        hooks = template.Hooks(score=template.biased(None, sides), initial=template.sinks(sinks, 2, 3, 64))
        with generation.assumed("sm90"), jax.default_matmul_precision("default"):
            out = (attention_decode.attend(q, k, v, spans, hooks, sources=sources, interpret=True) if launched
                   else template.reference(q, k[sources], v[sources], spans, hooks))
        return jnp.where((slots >= 0)[..., None, None], out, 0)

    def draw(seed):
        rng = np.random.default_rng([0xB1A5, seed])
        normal = [jnp.asarray(rng.normal(size=size), jnp.float32) for size in ((2, 3, 6, 4), (4, extent),
                                                                              (2, 3, 6))]
        return (*qkv((2, 3, 6, 64), jnp.bfloat16, seed, (2, keys, 2, 64)), *normal)

    sides = jax.eval_shape(lambda *args: terms(*args).sides(), *draw(0)[3:5])
    assert template.kinds_of(sides) == ((template.Kind.TILE,) if keys == 128
                                        else (template.Kind.BAND, template.Kind.QUERY))
    assert_as_exact(jax.jit(functools.partial(step, launched=True)),
                    jax.jit(functools.partial(step, launched=False)), draw,
                    f"a relative-biased cached call over {keys} keys", seeds=SEEDS)


@COMPILES_ON_CPU
def test_a_decode_step_of_key_lengths_launches_its_walk_and_merge_alone_on_an_h100():
    """An H100's grouped decode step over a cache bounded by key lengths (B8, K4096, H32/KV8, d64), the
    accurate form's, whose deciding walk splits: its compiled program's entry runs its split walk and its
    merge and no XLA fusion beside them, its intervals its lengths as given (`KeySpans.lengths`) and its
    starts a constant, where forming them took a fusion each."""
    from kernel_compile import lowered_for

    from dew.telemetry import hlo

    query, key = jax.ShapeDtypeStruct((8, 1, 32, 64), jnp.bfloat16), jax.ShapeDtypeStruct((8, 4096, 8, 64),
                                                                                           jnp.bfloat16)

    def step(q, k, v, lengths):
        with generation.chosen(merge="triton"):
            return attention_decode.attend(q, k, v, template.spans(1, 4096, 8, lengths=lengths),
                                           accurate=True)

    compiled = lowered_for(step, (query, key, key, jax.ShapeDtypeStruct((8,), jnp.int32)), "sm90").compile()
    module = hlo.walk(compiled.runtime_executable().hlo_modules()[0])
    (entry,) = [computation for computation in module.computations
                if computation.id == module.entry_computation_id]
    opcodes = [instruction.opcode for instruction in entry.instructions]
    assert opcodes.count("custom-call") == 2 and "fusion" not in opcodes, opcodes


def _operands(batch, queries, keys, heads, kv_heads, width, dtype=jnp.bfloat16):
    k = _sd(batch, keys, kv_heads, width, dtype=dtype)
    return _sd(batch, queries, heads, width, dtype=dtype), k, k


def _hooked_step(step):
    from fla_gdn_support import KernelCase

    # A single step's keys one block of every walk's, which no split prices below one slice.
    batch, keys = (1, 1024) if step == "split" else (32, 64)
    args = _operands(batch, 1, keys, 8, 2, 128)
    spans = template.spans(1, keys, batch)
    kind, param = {"single-head": (template.Kind.HEAD, _sd(8, dtype=jnp.float32)),
                   "single-query": (template.Kind.QUERY, _sd(batch, 8, 1))}.get(
                       step, (template.Kind.OUTPUT, args[0]))

    def gate(out, side):
        if kind == template.Kind.HEAD:
            assert side.shape == ()
        if kind == template.Kind.QUERY:
            assert out.ndim == 2 and side.shape == (out.shape[0], 1)
        return out * jax.nn.sigmoid(side)

    def gated(q, k, v, side):
        initial = (template.sinks(jnp.zeros((8,), jnp.float32), batch, 1, 128)
                   if kind == template.Kind.OUTPUT else None)
        hooks = template.Hooks(initial=initial, output=Hook(gate, (Side(side, kind),)))
        # A split step the accurate form's, whose deciding walk splits its keys.
        return attention_decode.attend(q, k, v, spans, hooks, accurate=step == "split" or None)

    def merges(traced):
        return [(eq.params.get("output_mod") is gate, arg.shape[1]
                 if isinstance(arg := eq.invars[0].aval, ShapedArray) else None)
                for eq in programs.equations(traced.jaxpr.jaxpr) if eq.primitive is merged.merged_padded_p]

    return KernelCase(step, lambda: (gated, (*args, param)), trace_evidence=merges)


def _zero_glue_trace_evidence(traced):
    from jax._src.pallas import mpmd

    from dew.nn.kernels.templates import kernel_names

    eqns = list(programs.equations(traced.jaxpr.jaxpr))
    split_q_shapes = [
        tuple(eq.invars[0].aval.shape) for eq in eqns
        if eq.primitive is mpmd.mpmd_map_p
        and kernel_names.kernel_of(eq.params["meshes"][0].kernel_name)[0].startswith("attention_forward")
        and isinstance(eq.invars[0].aval, ShapedArray)]
    merge_s_shapes = [
        (tuple(eq.invars[0].aval.shape), tuple(eq.invars[1].aval.shape)) for eq in eqns
        if eq.primitive is merged.merged_padded_p and isinstance(eq.invars[0].aval, ShapedArray)
        and isinstance(eq.invars[1].aval, ShapedArray)]
    pads = [tuple(eq.outvars[0].aval.shape) for eq in eqns
            if eq.primitive is jax.lax.pad_p and isinstance(eq.outvars[0].aval, ShapedArray)
            and eq.outvars[0].aval.dtype == jnp.bfloat16]
    stat_transposes = [
        tuple(eq.outvars[0].aval.shape) for eq in eqns
        if eq.primitive is jax.lax.transpose_p and isinstance(eq.outvars[0].aval, ShapedArray)
        and eq.outvars[0].aval.dtype == jnp.float32 and len(eq.outvars[0].aval.shape) == 5]
    return split_q_shapes, merge_s_shapes, pads, stat_transposes


@COMPILES_ON_CPU
@pytest.mark.parametrize("generation_name", ["sm80", "sm90", "sm100", "sm120"])
def test_decode_and_inference_variants_compile_spill_free(generation_name):
    """Per-generation inference, hooked decode, softcap, windowed decode and packed layouts."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures, runs

    from dew.nn.kernels.templates import attention_route

    steps = ("single", "split", "single-head", "single-query") if generation_name == "sm90" else ("split",)
    cases = [_hooked_step(step) for step in steps]

    def add(name, call, args, evidence=None):
        cases.append(KernelCase(name, lambda: (call, args), trace_evidence=evidence))

    widths = {"sm90": (128, 256), "sm100": (256,)}.get(generation_name, (128,))
    infer = functools.partial(attention_mosaic.forward, spans=template.spans(256, 2048, 1), natural=False)
    for width in widths:
        add(f"inference-{width}", infer, _operands(1, 256, 2048, 8, 2, width))
    capped = template.Hooks(score=Hook(template.Capped(30.0)))
    if generation_name != "sm120":
        sp = template.spans(1, 32768, 32, lengths=jnp.full((32,), 32768, jnp.int32))
        add("softcap-d64-decode", functools.partial(attention_decode.attend, spans=sp, hooks=capped),
            _operands(32, 1, 32768, 32, 8, 64))
    if generation_name in ("sm80", "sm120"):
        add("softcap-d256-prefill", functools.partial(attention_mosaic.forward, hooks=capped, natural=False,
                                                      spans=template.spans(1024, 1024, 1, causal=True)),
            _operands(1, 1024, 1024, 16, 4, 256))
    if generation_name == "sm90":
        window = template.spans(1, 4096, 128, lengths=jnp.full((128,), 4096, jnp.int32),
                                starts=jnp.full((128,), 3072, jnp.int32))
        add("windowed-d128-decode", functools.partial(attention_decode.attend, spans=window),
            _operands(128, 1, 4096, 32, 8, 128))
        args = _operands(1, 1, 1024, 4, 2, 128, jnp.float16)
        assert attention_decode.serves(*args[:2], None, natural=False, target=generation.gpu_target("sm90"))
        add("route-decode-cert", functools.partial(attention_route.attend, spans=template.spans(1, 1024, 1),
                                                   natural=False), args)
    # A packed step that splits, its slices' queries and merge unpadded: the accurate form's on an A100 and an
    # H100, whose deciding walk splits where the fast form's plain walk prices one slice below four; the fast
    # form's on sm100 and sm120, whose plain walk splits under every build.
    accurate = True if generation_name in ("sm80", "sm90") else None
    add("packed", lambda q, k, v, lengths: attention_decode.attend(
        q, k, v, template.spans(1, 4096, 8, lengths=lengths), accurate=accurate),
        (*_operands(8, 1, 4096, 32, 8, 128), _sd(8, dtype=jnp.int32)), _zero_glue_trace_evidence)

    with generation.assumed(generation_name):
        found = compile_mosaic_kernels(cases, generation_name)
    assert not (failed := mosaic_failures(found)), "\n".join(failed)
    assert {r["name"] for r in found} == {case.name for case in cases}
    by_name = {record["name"]: record for record in found}
    if generation_name == "sm90":
        cert = by_name["route-decode-cert"]
        assert cert["modules"] and cert["modules"].items() <= cert["certified"].items(), cert
    for step in steps:
        record = by_name[step]
        for run in runs([record]):
            merges = run["trace_evidence"]
            if step != "single":
                assert len(merges) == 1 and merges[0][0], (step, run["build"], merges)
            if step.startswith("single-"):
                assert merges[0][1] == 1, (step, run["build"], merges)
        if step == "split":
            walks = [name.split("__")[0] for certified in record.get("certifications", [])
                     if certified["op"] == "MosaicForward" for name in certified["kernels"]]
            assert walks and all(name.endswith("_split") for name in walks), walks
    for run in runs([by_name["packed"]]):
        split_q_shapes, merge_s_shapes, pads, stat_transposes = run["trace_evidence"]
        assert split_q_shapes and all(shape == (8, 8, 4, 128) for shape in split_q_shapes)
        assert merge_s_shapes
        for values, stats in merge_s_shapes:
            assert stats[:3] == (8, 2, 8) and values[:2] == (8, stats[3])
            if generation_name == "sm80":
                assert values[2:] == (4, 8, 128), values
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
                    functools.partial(qkv, (b, 1, h, d), jnp.bfloat16, kv_shape=(b, keys, kv, d)),
                    "unpadded short-query decode", seeds=SEEDS)
