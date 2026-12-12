"""Mosaic attention compile-only resource gates (ptxas on CPU across all targets, plus TPU v5e/v6e)."""

import dataclasses
import functools
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import KernelCase
from generation_support import COMPILES_FOR_TPU, COMPILES_ON_CPU, lowers
from jax.core import ShapedArray
from jax.sharding import Mesh
from kernel_compile import (
    compile_mosaic_kernels,
    failing_runs,
    failures,
    gate_generations,
    lowered_for,
    mosaic_failures,
    runs,
    spills,
)
from test_attention_mosaic import _pinned, _residuals
from test_attention_template import CASES, ROWS, arguments, geometry as core_geometry
from test_attention_triton import SCORE_HOOKS, score_hooks

from dew._devices import cuda_builds
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import generation, targets, tuning
from dew.nn.kernels.templates import (
    assembled,
    attention as template,
    attention_mosaic,
    attention_mosaic_program,
    attention_route,
    bundles,
)
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.kernel

GATED = gate_generations(scoped=True, tpu=True, by_facts=True,
                         needs=lambda family, _: attention_mosaic_program.qualified(family))
FAMILY_GPUS = ("sm80", "sm86", "sm90", "sm100", "sm120")
BACKWARD_GATED = gate_generations(tpu=True, by_facts=True,
                                  needs=lambda family, _: attention_mosaic_program.runs_backward(family))
ULTRA = ("sm103",)
FP32_GATED = gate_generations(scoped=True, tpu=True, by_facts=True,
                              needs=lambda family, _: (attention_mosaic_program.qualified(family)
                                                       and attention_mosaic_program.loads_parts(family)))
DROPPING = tuple(g for g in FAMILY_GPUS
                 if (f := bundles.of(g, jnp.float16, scoped=True, tpu=True)) is not None
                 and not f.places_on_role)
INFERENCE_HOOKS = ("tile-bias", "band-bias", "key-bias", "row-indexed", "softcap-sinks-alibi")
REPRESENTATIVE_HOOKS = ("tile-bias", "row-indexed")
SM90_SPLIT_HOOKS = (*INFERENCE_HOOKS, "temperature")
SM90_BWD_HOOKS = ("tile-bias", "band-bias", "key-bias", "row-indexed", "softcap-sinks-alibi",
                  "custom-vjp", "temperature")


@functools.cache
def _hook_has_params(hooks: str) -> bool:
    return hooks != "none" and bool(score_hooks(SCORE_HOOKS[hooks], 8, 8, 64, rows=1, heads=4)[1])


def _takes(gen: str, accurate: bool, hooks: str) -> bool:
    family = attention_mosaic_program.backward_bundle(gen, jnp.bfloat16)
    return not attention_mosaic_program.split_queries(family) or attention_mosaic_program.fuses(
        accurate, _hook_has_params(hooks))


FORWARD_GATE = [(g, w, template.Kept.SPLIT, "none", jnp.bfloat16)
                for g in (*FAMILY_GPUS, *ULTRA) for w in (64, 128, 256)]
FORWARD_GATE += [(g, 128, kept, "none", jnp.bfloat16)
                 for g in (*FAMILY_GPUS, *ULTRA) for kept in (template.Kept.NONE, template.Kept.OUTPUT)]
FORWARD_GATE += [("sm90", 128, template.Kept.NONE, h, jnp.bfloat16) for h in INFERENCE_HOOKS]
FORWARD_GATE += [("sm90", 128, template.Kept.SPLIT, h, jnp.bfloat16) for h in SM90_SPLIT_HOOKS]
FORWARD_GATE += [(g, 128, template.Kept.SPLIT, h, jnp.bfloat16)
                 for g in ("sm80", "sm86", "sm100", "sm120", *ULTRA)
                 for h in (("tile-bias", "band-bias", "row-indexed", "softcap-sinks-alibi")
                           if g in ("sm80", "sm100") else REPRESENTATIVE_HOOKS)]
FORWARD_GATE += [(g, 256, template.Kept.NONE, "softcap", jnp.bfloat16) for g in ("sm90", "sm100")]
FORWARD_GATE += [(g, 64, template.Kept.SPLIT, "none", jnp.float16) for g in (*FAMILY_GPUS, "sm89")]
FORWARD_GATE += [(g, 128, template.Kept.SPLIT, "dropout", jnp.float16) for g in DROPPING]
FORWARD_GATE += [("sm89", 128, kept, "none", jnp.bfloat16)
                 for kept in (template.Kept.SPLIT, template.Kept.NONE)]

_BWD_GPUS = (*[x for x in FAMILY_GPUS if x in BACKWARD_GATED], *ULTRA)
BACKWARD_GATE = [case for case in (
    *[(g, w, False, "none") for g in _BWD_GPUS for w in (64, 128, 256)],
    *[(g, 128, True, "none") for g in _BWD_GPUS],
    *[("sm90", 128, False, h) for h in SM90_BWD_HOOKS],
    *[(g, 128, acc, h) for g in _BWD_GPUS for acc in (False, True)
      for h in ("row-indexed", "tile-bias") if (g, acc) != ("sm90", False)],
    ("sm90", 256, False, "softcap"),
    ("sm89", 128, False, "none"), ("sm89", 128, True, "none"),
) if _takes(case[0], case[2], case[3])]


def _sd(*shape: int, dtype=jnp.bfloat16) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(shape, dtype)


def _gated_hooks(hooks: str, queries: int, width: int):
    if hooks == "none":
        return None
    if hooks == "dropout":
        return template.Hooks(drop=template.Dropout(
            jax.random.key_data(jax.random.key(0)),
            jnp.arange(1, dtype=jnp.int32), jnp.arange(4, dtype=jnp.int32), 0.1))
    score_mod, kinds, draw_hooks = score_hooks(SCORE_HOOKS[hooks], queries, queries, width, rows=1, heads=4)
    params, initial = draw_hooks(0)
    sides = tuple(Side(v, k) for v, k in zip(params, kinds, strict=True))
    return template.Hooks(score=Hook(score_mod, sides), initial=initial)


def _gated_backward(generation_name: str, width: int, accurate: bool, hooks: str = "none",
                    dtype=jnp.bfloat16):
    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    query, key = jnp.zeros((1, queries, 4, width), dtype), jnp.zeros((1, queries, 2, width), dtype)
    hooked = _gated_hooks(hooks, queries, width)
    with generation.assumed(generation_name):
        op, args = attention_mosaic._backward_call(query, key, key, spans, hooked, query,
                                                   _residuals(query.shape), accurate=accurate, scale=None,
                                                   natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, interpret=False)
        return op, ba, op.derived(ba, generation.gpu_target())


def _least_beyond(op, ba, generation_name: str):
    with generation.assumed(generation_name):
        target = generation.gpu_target()
        own = targets.shared_budget(target)

    def fits(factor: float) -> bool:
        with generation.assumed(generation_name):
            return op._has_config(ba, dataclasses.replace(target, shared_limit=int(own * factor)))

    low, high = 1.0, 4.0
    if not fits(high):
        return None
    while high - low > 1 / 256:
        mid = (low + high) / 2
        low, high = (low, mid) if fits(mid) else (mid, high)
    with generation.assumed(generation_name):
        return op.derived(ba, dataclasses.replace(target, shared_limit=int(own * high)))


def _template_step(query, key, value):
    def loss(q, k, v):
        return scaled_dot_product_attention(q, k, v, implementation="template", causal=True).astype(
            jnp.float32).sum()

    return jax.grad(loss, argnums=(0, 1, 2))(query, key, value)


def _training_attention(spans) -> Callable:
    def step(query, key, value, dout):
        _, *saved = attention_mosaic.forward(query, key, value, spans, None, residuals=template.Kept.SPLIT)
        return attention_mosaic.backward(query, key, value, spans, None, dout, residuals=tuple(saved),
                                         accurate=False)

    return step


def _shapes(query) -> tuple:
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), _residuals(query.shape))


def _fast_backward_case(name: str, q, k, spans, shapes, config=None) -> KernelCase:
    def backward(query, key, value, dout, saved):
        with tuning.pinned({attention_mosaic.MosaicBackward: config} if config is not None else {}):
            grads = attention_mosaic.backward(query, key, value, spans, None, dout, residuals=saved,
                                              accurate=False)
        return grads.query, grads.key, grads.value

    return KernelCase(name, lambda: (backward, (q, k, k, q, shapes)))


def _chosen(seen: Sequence):
    return [(e.op, e.config) for e in seen
            if (isinstance(e.op, attention_mosaic.MosaicForward)
                and isinstance(e.config, attention_mosaic.Tiles)
                and not e.op.scaled)]


def _kernel_names(jaxpr) -> list[str]:
    from dew.nn import programs

    names = []
    for eq in programs.equations(jaxpr):
        if not programs.opaque(eq):
            continue
        meshes = eq.params.get("meshes", ())
        name = getattr(meshes[0], "kernel_name", None) if meshes else eq.params.get("name")
        if name:
            names.append(str(name))
    return names


def _assert_common_walk_only(op, ba, cfg) -> None:
    from dew.nn import programs

    fn, specs = op.lowering(ba, cfg)
    walk = op.certified_walk(ba, cfg)
    assert walk is not None
    arrays, fill = programs.holes((ba.args, ba.kwargs),
                                  lambda leaf: hasattr(leaf, "shape") and hasattr(leaf, "dtype"))
    for jaxpr in (jax.make_jaxpr(fn)(*specs).jaxpr,
                  jax.make_jaxpr(lambda *vs: walk(*fill(vs)))(*arrays).jaxpr):
        names = _kernel_names(jaxpr)
        assert any("attention_forward" in n for n in names) and all("scaled" not in n for n in names), names


Judge = Callable[[dict], None]


@dataclasses.dataclass(frozen=True)
class Row:
    generation: str
    label: str
    build: Callable[[], tuple[KernelCase, Judge | None]]
    ops: str = "lane"


def _spill_free(record: dict) -> None:
    failed = mosaic_failures([record])
    assert not failed, "\n".join(failed)


def _spill_free_binaries(record: dict, *, carries: str | None = None, primary: str | None = None) -> None:
    _spill_free(record)
    for run in runs([record]):
        binaries = run.get("binaries", ())
        assert binaries and all(entry.get("spilled") == 0 for entry in binaries), (run["build"], binaries)
        names = [entry["kernel"] for entry in binaries]
        assert carries is None or carries in names, (run["build"], names)
        assert primary is None or names.count(primary) == 1, (run["build"], names)


def _row(generation_name: str, label: str, call: Callable[[], tuple[Callable, tuple]],
         judge: Judge | None = None, *, ops: str = "lane", **case) -> Row:
    return Row(generation_name, label, lambda: (KernelCase(label, call, **case), judge), ops)


def _report_of(record: dict, name: str):
    from kernel_compile import Report

    fields = {field.name for field in dataclasses.fields(Report)}
    reports = [Report(**{k: v for k, v in entry.items() if k in fields})
               for entry in record.get("kernels", ())]
    assert reports and all(r.spilled == 0 and r.registers is not None and r.registers <= 255 for r in reports)
    primary = [r for r in reports if r.kernel == name]
    assert len(primary) == 1 and primary[0].failure(record["limit"], record["tmem_limit"]) is None
    assert primary[0].shared is not None and 0 < primary[0].shared <= record["limit"]
    return primary[0]


def _pinned_fwd(cfg, q, k, v, spans, kept):
    with _pinned(forward=cfg):
        return attention_mosaic.forward(q, k, v, spans, None, residuals=kept)


def _pinned_step(cfg, q, k, v, do, spans):
    with tuning.pinned({attention_mosaic.MosaicBackward: cfg}):
        _, *saved = attention_mosaic.forward(q, k, v, spans, None, residuals=template.Kept.SPLIT)
        return attention_mosaic.backward(q, key=k, value=v, spans=spans, hooks=None, dout=do,
                                         residuals=tuple(saved))


def _assert_nonempty(record: dict) -> None:
    _spill_free(record)
    assert record["kernels"], record


def _assert_no_failures(record: dict) -> None:
    assert not failures([record]), "\n".join(failures([record]))


def _forward_rows() -> list[Row]:
    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    found = []
    for gen, width, training, hooks, dtype in FORWARD_GATE:
        q, k = _sd(1, queries, 4, width, dtype=dtype), _sd(1, queries, 2, width, dtype=dtype)

        def call(q=q, k=k, width=width, training=training, hooks=hooks):
            hooked = _gated_hooks(hooks, queries, width)
            return (lambda a, b, c: attention_mosaic.forward(a, b, c, spans, hooked, residuals=training)), (
                q, k, k)

        found.append(_row(gen, f"forward-{width}-{training.name}-{jnp.dtype(dtype).name}-{hooks}", call))
    for gen in FP32_GATED:
        if gen == "sm89":
            continue
        for width in (64, 128, 256) if gen == "sm90" else (64, 128):
            shape, kv = _sd(1, queries, 4, width, dtype=jnp.float32), _sd(1, queries, 2, width,
                                                                          dtype=jnp.float32)

            def fp32(q, k, v):
                with jax.default_matmul_precision("default"):
                    return attention_mosaic.forward(q, k, v, spans, None)

            found.append(_row(gen, f"fp32-forward-{width}",
                              lambda fp32=fp32, ops=(shape, kv, kv): (fp32, ops)))
    return found


def _backward_rows() -> list[Row]:
    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    found = []
    for gen, width, accurate, hooks in BACKWARD_GATE:
        def build(gen=gen, width=width, accurate=accurate, hooks=hooks):
            target = generation.gpu_target()
            q, k = _sd(1, queries, 4, width), _sd(1, queries, 2, width)
            shapes = _shapes(q)
            hooked = _gated_hooks(hooks, queries, width)
            op, args = attention_mosaic._backward_call(q, k, k, spans, hooked, q, shapes, accurate=accurate,
                                                       scale=None, natural=attention_mosaic.NATURAL)
            ba = op.bind(*args, interpret=False)
            label = f"{width}-{'acc' if accurate else 'fast'}-{hooks}"
            if op._has_config(ba, target):
                if gen == "sm120" and not accurate and hooks == "none" and width in (128, 256):
                    cfg = op.derived(ba, target)
                    assert cfg and cfg.fused and cfg.columns == 1 and op.legal(ba, cfg, target)
                    assert width != 256 or cfg.shared_keys

                def backward(q, k, v, do, saved):
                    g = attention_mosaic.backward(q, k, v, spans, hooked, do, residuals=saved,
                                                  accurate=accurate)
                    return g.query, g.key, g.value

                def judge(record: dict) -> None:
                    failed = mosaic_failures([record])
                    if not failed:
                        return
                    for run in failing_runs(record):
                        refusals = [c for c in run.get("certifications", ()) if c["op"] == type(op).__name__]
                        assert run.get("exhausted") and not (
                            run.get("uncertified") or run.get("unjudged") or run.get("rejected")), run
                        assert refusals and all(
                            any(r for _, _, r in c["kernels"].values()) for c in refusals)

                return KernelCase(f"backward-{label}", lambda: (backward, (q, k, k, q, shapes))), judge
            least = _least_beyond(op, ba, gen)
            assert least is not None, (gen, label)

            def beyond(record: dict) -> None:
                every = runs([record])
                assert every and all(
                    r.get("shared", 0) > r["limit"] or r["name"] in spills([r]) for r in every)

            return KernelCase(f"beyond-{label}", lambda: op.lowering(ba, least)), beyond

        found.append(Row(gen, f"backward-{width}-{'acc' if accurate else 'fast'}-{hooks}", build))
    return found


def _decode_rows() -> list[Row]:
    from dew.nn.kernels.templates import attention_decode
    from dew.nn.rope import rotation_prologue

    def refused_or_spill_free(record: dict) -> None:
        failed = mosaic_failures([record])
        for run in failing_runs(record):
            offered = [c for c in run.get("certifications", ()) if c["op"] == "MosaicForward"]
            assert "derives no config" in run.get("error", "") and offered, failed
            assert not (run.get("uncertified") or run.get("unjudged") or run.get("rejected")), run
            assert all(any(r for _, _, r in c["kernels"].values()) for c in offered), failed

    found: list[Row] = []
    decode_specs = [*[(g, 256 if g != "sm86" else 128, "bfloat16", "decode") for g in FAMILY_GPUS],
                    ("sm90", 32, "bfloat16", "prefill"), ("sm89", 128, "bfloat16", "prefill"),
                    ("sm90", 64, "int8", "decode"), ("sm90", 64, "float32", "decode")]
    for gen, width, stored, call in decode_specs:
        def build(gen=gen, width=width, stored=stored, call=call):
            positions, heads, kv_heads = (1, 32, 8) if call == "decode" else (100, 4, 2)
            quantized = stored == "int8"
            rows, keys = 2, 2048 if positions == 1 else positions
            q = _sd(rows, positions, heads, width, dtype=jnp.float32 if stored == "float32" else jnp.bfloat16)
            k = _sd(rows, keys, kv_heads, width, dtype=jnp.dtype(stored))
            sc = _sd(rows, kv_heads, keys, dtype=jnp.float32)
            spans = (template.spans(1, keys, rows, lengths=jnp.asarray([keys, keys - 77], jnp.int32))
                     if positions == 1 else template.spans(positions, keys, rows, causal=True))
            served = quantized
            if not quantized:
                declined: list[object] = []
                jax.eval_shape(
                    lambda a, b: (declined.append(attention_mosaic.forward_declined(a, b, b, spans)), a)[1],
                    q, k)
                served = (attention_decode.serves(q, k, None, natural=False, target=generation.gpu_target())
                          and declined[0] is None)

            def decode(q, k, v, *scales):
                if served:
                    return attention_decode.attend(q, k, v, spans, scales=scales or None)
                return attention_route.attend(q, k, v, spans, natural=False)

            return (KernelCase(f"decode-{width}-{stored}-{call}",
                               lambda: (decode, (q, k, k, *((sc, sc) if quantized else ())))),
                    refused_or_spill_free if quantized else None)

        found.append(Row(gen, f"decode-{width}-{stored}-{call}", build))

    def _paged_fn(spans, ops):
        return lambda: (lambda q_, k_, v_, t_: attention_decode.attend(q_, k_, v_, spans, table=t_), ops)

    for gen in FAMILY_GPUS:
        for page in (16, 1) if gen == "sm90" else (16,):
            rows, keys = (16, 4096) if page == 16 else (32, 512)
            q, pool = _sd(rows, 1, 32, 64), _sd(8, rows * keys // page, page, 64)
            tbl = _sd(rows, keys // page, dtype=jnp.int32)
            spans = template.spans(1, keys, rows, lengths=jnp.full((rows,), keys - 77, jnp.int32))
            found.append(_row(gen, f"paged-decode-p{page}", _paged_fn(spans, (q, pool, pool, tbl))))

    def reports_every_triton(record: dict) -> None:
        _spill_free(record)
        for run in runs([record]):
            ks = run["kernels"]
            assert ks and all(k["kind"] == "triton" and not k["unread"] for k in ks), ks
            assert {"attention_forward", "attention_forward_scaled"} <= {k["kernel"] for k in ks}
            if run["build"] not in cuda_builds():
                assert {assembled.launch_name(k["kernel"], k["launch"]) for k in ks} <= set(
                    run["unqualified"])

    def _fp32_fn(sp, ops):
        return lambda: (lambda q_, k_, v_: attention_route.attend(q_, k_, v_, sp, natural=False), ops)

    for gen, width in (("sm80", 64), ("sm100", 256)):
        q, k = _sd(2, 1, 32, width, dtype=jnp.float32), _sd(2, 4096, 8, width, dtype=jnp.float32)
        sp = template.spans(1, 4096, 2, causal=False)
        found.append(_row(gen, f"fp32-decode-fallback-{width}", _fp32_fn(sp, (q, k, k)),
                          reports_every_triton))

    rot_q, rot_k, ang = _sd(1, 1, 4, 32), _sd(1, 64, 2, 32), _sd(1, 16, dtype=jnp.float32)
    sp512 = template.spans(1, 512, 1)
    scales = (_sd(1, 512, 2, dtype=jnp.float32),) * 2
    q256, k256 = _sd(1, 1, 8, 256), _sd(1, 512, 2, 256, dtype=jnp.int8)
    for gen in ("sm80", "sm90"):
        found.append(_row(gen, "rotated-decode-32", lambda: (
            lambda q, k, v, c, s: scaled_dot_product_attention(
                q, k, v, implementation="template", query_prologue=rotation_prologue(c, s, 32, 1)),
            (rot_q, rot_k, rot_k, ang, ang))))
        found.append(_row(gen, "int8-w256-decode", lambda: (
            lambda q, k, v, ks, vs: attention_decode.attend(q, k, v, sp512, scales=(ks, vs)),
            (q256, k256, k256, *scales))))
    q128 = _sd(1, 1, 8, 128)
    for label, dt in (("e4m3fn", jnp.float8_e4m3fn), ("e5m2", jnp.float8_e5m2)):
        kfp8 = _sd(1, 512, 2, 128, dtype=dt)
        found.append(_row("sm80", f"fp8-sm80-{label}", lambda ops=(q128, kfp8, kfp8, *scales): (
            lambda q, k, v, ks, vs: attention_decode.attend(q, k, v, sp512, scales=(ks, vs)), ops)))
    return found


def _wide_rows() -> list[Row]:
    from jax._src.pallas import mpmd

    from dew.nn import programs
    from dew.nn.kernels.templates import emission
    from dew.nn.mixers.attention import _gate_of

    found: list[Row] = []
    sp4k = template.spans(4096, 4096, 1, causal=True)
    q_d256, k_d256 = _sd(4, 4096, 8, 256), _sd(4, 4096, 2, 256)

    for label, kept in (("d256-whole", template.Kept.NONE), ("d256-train", template.Kept.OUTPUT)):
        def sm90_d256(label=label, kept=kept):
            target = generation.gpu_target()
            op, args = attention_mosaic._forward_call(q_d256, k_d256, k_d256, sp4k, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
            ba = op.bind(*args, residuals=kept, interpret=False)
            whole = None
            if kept is template.Kept.NONE:
                derived = op.derived(ba, target)
                assert derived is not None and op.takes(ba, derived, target)
                whole = op.completed(ba, dataclasses.replace(
                    derived, consumers=2, columns=None, relaunch_k=None, relaunch_consumers=None,
                    relaunch_columns=None, relaunch_family=None, relaunch_q=None))
                assert isinstance(whole, attention_mosaic.Tiles) and op.takes(ba, whole, target)
            seen_d256: list = []

            def forward(query, key, value):
                pin = {} if whole is None else {attention_mosaic.MosaicForward: whole}
                with tuning.seen() as traced, tuning.pinned(pin):
                    out = attention_mosaic.forward(query, key, value, sp4k, None, residuals=kept)
                seen_d256[:] = list(traced)
                return out

            def evidence(traced):
                return [tuple(tuple(v.aval.shape) for v in eq.invars if isinstance(v.aval, ShapedArray))
                        for eq in programs.equations(traced.jaxpr.jaxpr)
                        if eq.primitive is mpmd.mpmd_map_p and assembled.kernel_of(
                            eq.params["meshes"][0].kernel_name)[0] == "attention_forward"]

            def judge(record: dict):
                _spill_free(record)
                if whole is None:
                    cfg = _chosen(seen_d256)[-1][1]
                    assert op.legal(ba, cfg, target) and op.takes(ba, cfg, target), cfg
                    for run in runs([record]):
                        assert all(not refused for cert in run.get("certifications", ())
                                   if cert["op"] == "MosaicForward"
                                   for _, _, refused in cert["kernels"].values()), run
                else:
                    cfg = whole
                    for run in runs([record]):
                        calls = run["trace_evidence"]
                        assert len(calls) == 1 and q_d256.shape in calls[0] and k_d256.shape in calls[0]
                primary = _report_of(record, "attention_forward" if whole is not None or cfg.columns is None
                                     else f"attention_forward_columns{cfg.columns}")
                assert whole is None or primary.threads == (whole.consumers + 1) * 128

            return KernelCase(f"sm90-{label}", lambda: (forward, (q_d256, k_d256, k_d256)),
                              trace_evidence=evidence if whole is not None else None), judge

        found.append(Row("sm90", label, sm90_d256))

    def sm80_c128():
        sp = template.spans(512, 512, 1, causal=True)
        q, k = _sd(1, 512, 4, 256), _sd(1, 512, 2, 256)
        op, args = attention_mosaic._forward_call(q, k, k, sp, None, scale=None,
                                                  natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        cfg = op._launchable(ba, attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync", columns=128),
                             generation.gpu_target())
        assert cfg is not None
        return KernelCase("sm80-d256-64x64-c128", lambda: op.lowering(ba, cfg)), None

    found.append(Row("sm80", "d256-64x64-c128", sm80_c128))

    q16_256, k16_256 = _sd(1, 4096, 16, 256), _sd(1, 4096, 4, 256)
    gate_fn = _gate_of("sigmoid")

    def sm90_wide_output():
        small = _sd(1, 64, 1, 256)
        for hooked in (False, True):
            tr = jax.make_jaxpr(lambda q, k, v, *s, h=hooked: attention_mosaic.forward(
                q, k, v, template.spans(64, 64, 1),
                template.Hooks(output=Hook(lambda o, sc: o * sc, (Side(s[0], template.Kind.OUTPUT),)))
                if h else None))(small, small, small, *((small,) if hooked else ())).jaxpr
            work = next(w for eq in programs.equations(tr)
                        if eq.primitive in programs.NATIVE_KERNELS and (w := emission.work_of(eq)))
            assert work.exponentials < 64 * 256
        seen: list = []

        def run(q, k, v, g):
            with tuning.seen() as taken:
                h_t = template.Hooks(output=Hook(jnp.tanh))
                out1 = jax.vjp(lambda a, b, c: attention_route.attend(a, b, c, sp4k, h_t), q, k, v)[0]
                out2, pb = jax.vjp(lambda a, b, c, gt: attention_route.attend(
                    a, b, c, sp4k, template.Hooks(output=Hook(gate_fn, (Side(gt, template.Kind.OUTPUT),)))),
                    q, k, v, g)
            seen[:] = [(op.out_dtype, c) for op, c in _chosen(list(taken))]
            return out1, out2, jax.tree.leaves(pb)

        def judge(record: dict):
            _spill_free(record)
            assert seen and all(c.columns is None and c.consumers == 2 for _, c in seen)

        return KernelCase("sm90-wide-output", lambda: (run, (q16_256, k16_256, k16_256, q16_256))), judge

    found.append(Row("sm90", "wide-output", sm90_wide_output, ops="without"))
    return found


def _schedule_rows() -> list[Row]:
    from dew.nn.mixers.attention import gated as gate

    found: list[Row] = []
    sp512 = template.spans(512, 512, 1, causal=True)
    q512, k512 = _sd(1, 512, 4, 256), _sd(1, 512, 2, 256)
    for gen in ("sm90", "sm100"):
        def prescaled(gen=gen):
            ops = {n: attention_mosaic._forward_call(q512, k512, k512, sp512, None, scale=s, natural=nat)[0]
                   .registered(q512, k512, (), template.Kept.NONE)
                   for n, s, nat in (("folded", None, False), ("scaled", None, True), ("unit", 1.0, True))}
            assert not ops["folded"].prescaled and ops["folded"].rewalk_prescaled
            assert ops["scaled"].prescaled and not ops["unit"].prescaled
            if gen == "sm100":
                target = generation.gpu_target()
                t64 = attention_mosaic.Tiles(128, 64, 2, 1, family="tcgen05.rows")
                t128 = attention_mosaic.Tiles(128, 128, 2, 1, family="tcgen05.rows")
                sp1k = template.spans(1024, 1024, 1, causal=True)
                qn, kn = _sd(1, 1024, 16, 256), _sd(1, 1024, 4, 256)
                op_f, a_f = attention_mosaic._forward_call(qn, kn, kn, sp1k, None, scale=None, natural=False)
                op_n, a_n = attention_mosaic._forward_call(qn, kn, kn, sp1k, None, scale=None, natural=True)
                ba_f = op_f.bind(*a_f, residuals=template.Kept.NONE, interpret=False)
                ba_n = op_n.bind(*a_n, residuals=template.Kept.NONE, interpret=False)
                assert op_n.registers(ba_n, t64, target=target) > op_f.registers(ba_f, t64, target=target)
                assert op_f.staged_bytes(ba_f, t128, target) > op_f.program_shared(t128, target)
            return KernelCase("prescaled-d256", lambda: (
                lambda q, k, v: attention_mosaic.forward(q, k, v, sp512, None,
                                                         residuals=template.Kept.NONE, natural=True),
                (q512, k512, k512))), None

        found.append(Row(gen, "prescaled-d256", prescaled))

    sp2k = template.spans(2048, 2048, 1, causal=True)
    q2k, k2k = _sd(2, 2048, 32, 128), _sd(2, 2048, 8, 128)
    found.append(_row("sm90", "training-64x128", lambda: (
        lambda q, k, v: _pinned_fwd(attention_mosaic.Tiles(64, 128, 2, 2, family="wgmma"), q, k, v, sp2k,
                                    template.Kept.SPLIT), (q2k, k2k, k2k))))
    sp8k = template.spans(8192, 8192, 1, causal=True)
    q8k, k8k = _sd(1, 8192, 32, 128), _sd(1, 8192, 8, 128)
    for label, pers, turns in (("128-per-tile", False, None), ("128-paired", None, True)):
        def defer(label=label, pers=pers, turns=turns):
            op, args = attention_mosaic._forward_call(q8k, k8k, k8k, sp8k, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            cfg = op.completed(ba, attention_mosaic.Tiles(64, 128, 3, 2, family="wgmma", ahead=True,
                                                          persistent=pers, turns=turns))
            return KernelCase(f"deferring-{label}", lambda: op.lowering(ba, cfg)), None

        found.append(Row("sm90", f"deferring-{label}", defer))

    sp12k = template.spans(12288, 12288, 1, causal=True)
    docs12k = jnp.concatenate([jnp.ones((1, 6144), jnp.int32), jnp.full((1, 6144), 2, jnp.int32)], axis=1)
    sp12k_packed = template.spans(12288, 12288, 1, causal=True, segment_ids=docs12k)
    qg, kg = _sd(1, 12288, 16, 256), _sd(1, 12288, 4, 256)
    for gen in ("sm100", "sm103"):
        for kept in (template.Kept.NONE, template.Kept.OUTPUT):
            def gated_b200(gen=gen, kept=kept):
                target = generation.gpu_target()
                sp = sp12k_packed if gen == "sm103" and kept is template.Kept.OUTPUT else sp12k

                def build_hooks(side):
                    return template.Hooks(output=Hook(lambda o, s: gate(o, s, "sigmoid"),
                                                      (Side(side, template.Kind.OUTPUT),)))

                bound = [(op, op.bind(*a, residuals=kept, interpret=False)) for sc in (False, True)
                         for op, a in (attention_mosaic._forward_call(
                             qg, kg, kg, sp, build_hooks(qg), scale=None,
                             natural=attention_mosaic.NATURAL, residuals=kept, scaled=sc),)]
                cfg = bound[0][0].derived(bound[0][1], target)
                assert isinstance(cfg, attention_mosaic.Tiles) and cfg.family == "tcgen05.chunks"
                assert cfg.columns is None
                regs = [op.registers(ba, cfg, target=target) for op, ba in bound]
                assert None not in regs and regs[1] > regs[0]
                _assert_common_walk_only(bound[0][0], bound[0][1], cfg)

                def judge(record: dict) -> None:
                    _spill_free_binaries(record, primary="attention_forward")
                    for run in runs([record]):
                        fwds = [c for c in run.get("certifications", ()) if c["op"] == "MosaicForward"]
                        assert fwds and not [k for c in fwds for k in c["kernels"].values()
                                             if k[1] or k[2]], fwds

                return (KernelCase(f"d256-gated-{kept.name.lower()}", lambda: (
                    lambda q, k, v, s: attention_mosaic.forward(q, k, v, sp, build_hooks(s),
                                                                residuals=kept),
                    (qg, kg, kg, qg))), judge)

            found.append(Row(gen, f"d256-gated-{kept.name.lower()}", gated_b200))
    return found


def _prologue_and_ultra_rows() -> list[Row]:
    from test_attention_prologues import PROLOGUES, hooks, qwen3_hooks

    from dew.nn.rope import rotation_prologue

    found: list[Row] = []
    sp4k = template.spans(4096, 4096, 1, causal=True)
    sp12k = template.spans(12288, 12288, 1, causal=True)
    q16_256, k4_256 = _sd(1, 4096, 16, 256), _sd(1, 4096, 4, 256)
    docs = jnp.concatenate([jnp.ones((1, 2048), jnp.int32), jnp.full((1, 2048), 2, jnp.int32)], axis=1)
    forms = {"causal": sp4k, "spans": template.spans(4096, 4096, 1, causal=True, segment_ids=docs)}
    for form_name, sp in forms.items():
        def ultra_derived(form_name=form_name, sp=sp):
            target = generation.gpu_target()
            op, args = attention_mosaic._forward_call(q16_256, k4_256, k4_256, sp, None, scale=None,
                                                      natural=False)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            cfg = op.derived(ba, target)
            assert cfg and cfg.family == "tcgen05.rows"
            assert all((r := op.registers(ba, e, target=target)) is not None and r > 168
                       for e in (cfg, cfg.relaunch))
            _assert_common_walk_only(op, ba, cfg)
            return KernelCase(f"sm103-d256-{form_name}", lambda: (
                lambda q, k, v: attention_mosaic.forward(q, k, v, sp, None, residuals=template.Kept.NONE),
                (q16_256, k4_256, k4_256))), _spill_free_binaries

        found.append(Row("sm103", f"d256-{form_name}", ultra_derived))
    for tag, consumers, cols in (("c1-whole-rc2", 1, None), ("c2-cols32-rc2", 2, 32)):
        cfg = attention_mosaic.Tiles(128, 64, 2, consumers, family="tcgen05.rows", columns=cols,
                                     relaunch_family="tcgen05.chunks", relaunch_q=64, relaunch_k=64,
                                     relaunch_consumers=2, relaunch_columns=128, mode=(False, False))
        found.append(_row("sm103", f"pin-causal-{tag}", lambda cfg=cfg: (
            lambda q, k, v: _pinned_fwd(cfg, q, k, v, sp4k, template.Kept.NONE),
            (q16_256, k4_256, k4_256)), _spill_free_binaries))

    q_p, k_p = _sd(1, 4096, 32, 128), _sd(1, 4096, 8, 128)
    w_p, a_p, v_p = (_sd(1, 128, dtype=jnp.float32), _sd(4096, 64, dtype=jnp.float32),
                     _sd(128, dtype=jnp.float32))
    for name, kept in (("rotated", template.Kept.SPLIT), ("rotated", template.Kept.NONE),
                       ("weighed", template.Kept.SPLIT)):
        fn = PROLOGUES[name]
        found.append(_row("sm90", f"pro-{name}-{kept.name.lower()}", lambda fn=fn, kept=kept: (
            lambda q, k, v, qw, kw: attention_mosaic.forward(q, k, v, sp4k, hooks(qw, kw, 128, fn),
                                                             residuals=kept), (q_p, k_p, k_p, w_p, w_p))))
    found.append(_row("sm90", "pro-qwen3-output", lambda: (
        lambda q, k, v, qw, kw, c, s: attention_mosaic.forward(
            q, k, v, sp4k, qwen3_hooks(qw, kw, c, s, 4096, 128), residuals=template.Kept.OUTPUT),
        (q_p, k_p, k_p, v_p, v_p, a_p, a_p))))
    qg, kg, w256 = _sd(1, 12288, 16, 256), _sd(1, 12288, 4, 256), _sd(1, 256, dtype=jnp.float32)
    for gen in ("sm100", "sm103"):
        for name, kept in (("rotated", template.Kept.SPLIT), ("weighed", template.Kept.NONE)):
            fn = PROLOGUES[name]
            found.append(_row(gen, f"pro-b200-{name}-{kept.name.lower()}", lambda fn=fn, kept=kept: (
                lambda q, k, v, qw, kw: attention_mosaic.forward(q, k, v, sp12k, hooks(qw, kw, 256, fn),
                                                                 residuals=kept), (qg, kg, kg, w256, w256))))
    short = template.spans(2, 2, 1, causal=True)
    for width in (32, 64):
        def short_rot(width=width):
            qs, ks, turns = _sd(1, 2, 4, width), _sd(1, 2, 2, width), _sd(2, width // 2, dtype=jnp.float32)
            seen = []
            jax.eval_shape(lambda q, k, v, c, s: (seen.append(attention_mosaic._forward_call(
                q, k, v, short, template.Hooks(query=rotation_prologue(c, s, width, 2)), scale=None,
                natural=attention_mosaic.NATURAL, residuals=template.Kept.NONE)[0]), q)[1],
                qs, ks, ks, turns, turns)
            assert (seen[0].query_mod is None) == (width == 32)
            fn = ((lambda q, k, v, c, s: scaled_dot_product_attention(
                q, k, v, causal=True, implementation="template",
                query_prologue=rotation_prologue(c, s, width, 2))) if width == 32 else
                (lambda q, k, v, c, s: attention_mosaic.forward(
                    q, k, v, short, template.Hooks(query=rotation_prologue(c, s, width, 2)),
                    residuals=template.Kept.NONE)))
            return KernelCase(
                f"short-rot-{width}", lambda: (fn, (qs, ks, ks, turns, turns))), _assert_nonempty

        found.append(Row("sm86", f"short-rot-{width}", short_rot))
    return found


def _runs_and_walked_rows() -> list[Row]:
    from test_attention_template import RUN_CASES

    found: list[Row] = []
    runs_call = RUN_CASES["runs-causal"]
    rq, rk = core_geometry(runs_call)
    rsp = template.spans(rq, rk, ROWS, **arguments(runs_call))
    r_q, r_k = _sd(ROWS, rq, 2, 64), _sd(ROWS, rk, 1, 64)
    fed = attention_mosaic.Tiles(64, 32, 2, 1, family="mma.sync.fed", relaunch_k=32, relaunch_consumers=1,
                                 relaunch_columns=32, columns=32)
    found.append(_row("sm90", "fed-runs-64x32", lambda: (
        lambda q, k, v: _pinned_fwd(fed, q, k, v, rsp, template.Kept.SPLIT), (r_q, r_k, r_k)),
        _spill_free_binaries))
    q_runs = _sd(2, 2048, 8, 64)

    def certs_unspilled(record: dict):
        _spill_free(record)
        fwds = [c for c in record.get("certifications", []) if c["op"] == "MosaicForward"]
        assert fwds and not [k for c in fwds for k in c["kernels"].values() if k[1] or k[2]]

    found.append(_row("sm90", "3-runs", lambda: (
        lambda q, k, v, r: scaled_dot_product_attention(q, k, v, causal=True, key_runs=r,
                                                        implementation="template"),
        (q_runs, q_runs, q_runs, _sd(2, 2048, 3, 2, dtype=jnp.int32))), certs_unspilled, ops="without"))

    sp12k = template.spans(12288, 12288, 1, causal=True)
    docs12k = jnp.concatenate([jnp.ones((1, 6144), jnp.int32), jnp.full((1, 6144), 2, jnp.int32)], axis=1)
    sp12k_packed = template.spans(12288, 12288, 1, causal=True, segment_ids=docs12k)
    for gen, width, sp in (("sm100", 128, sp12k), ("sm100", 256, sp12k), ("sm103", 256, sp12k_packed)):
        def walked_4b(width=width, sp=sp):
            target = generation.gpu_target()
            qw, kw = _sd(1, 12288, 16, width), _sd(1, 12288, 4, width)
            _, *saved = jax.eval_shape(
                lambda q, k, v: attention_mosaic.forward(q, k, v, sp, None,
                                                         residuals=template.Kept.SPLIT), qw, kw, kw)
            op, args = attention_mosaic._backward_call(qw, kw, kw, sp, None, qw, tuple(saved), scale=None,
                                                       natural=attention_mosaic.NATURAL,
                                                       accurate=attention_mosaic.ACCURATE)
            ba = op.bind(*args, interpret=False)
            cfg = op.derived(ba, target)
            assert cfg is not None and op.eligible(ba, target)
            if width == 256:
                assert (not cfg.fused and cfg.family == "tcgen05.queries" and cfg.columns == 1
                        and cfg.dkv.family == "tcgen05.keys" and cfg.dkv.columns == 2)
                assert not op.legal(ba, dataclasses.replace(cfg, fused=True, dkv_columns=2), target)
                assert not op.legal(ba, dataclasses.replace(cfg, dkv_columns=0), target)
                q_op, q_ba = attention_mosaic.query_backward(op, ba)
                q_only = dataclasses.replace(cfg, dkv_family=None, dkv_consumers=None, dkv_blocks=None,
                                             dkv_columns=2)
                assert not q_op.legal(q_ba, q_only, target)
            else:
                assert cfg.fused and cfg.columns == 1 and cfg.dkv.columns == 1

            def judge(record: dict) -> None:
                _spill_free_binaries(record)
                if width == 256:
                    for run in runs([record]):
                        names = [entry["kernel"] for entry in run.get("binaries", ())]
                        assert names.count("attention_dq") == 1, (run["build"], names)
                        assert not any(n.startswith("attention_dq_columns") for n in names), names
                        assert {"attention_dkv_columns0", "attention_dkv_columns1"} <= set(names), names
                        bwds = [c for c in run.get("certifications", ()) if c["op"] == "MosaicBackward"]
                        assert bwds and not [k for c in bwds for k in c["kernels"].values()
                                             if k[1] or k[2]], bwds

            def pinned(q, k, v, do):
                return _pinned_step(cfg, q, k, v, do, sp)

            return KernelCase(f"4B-step-{width}", lambda: (
                _training_attention(sp) if width == 256 else pinned, (qw, kw, kw, qw))), judge

        found.append(Row(gen, f"4B-step-{width}", walked_4b))

    return found


def _gated_coop_rows() -> list[Row]:
    from dew.nn.mixers.attention import gated as gate

    docs12k = jnp.concatenate([jnp.ones((1, 6144), jnp.int32), jnp.full((1, 6144), 2, jnp.int32)], axis=1)
    sp12k_packed = template.spans(12288, 12288, 1, causal=True, segment_ids=docs12k)

    def gated_coop_256():
        target = generation.gpu_target()
        qw, kw = _sd(1, 12288, 16, 256), _sd(1, 12288, 4, 256)
        fwd = jax.eval_shape(
            lambda q, k, v: attention_mosaic.forward(q, k, v, sp12k_packed, None,
                                                     residuals=template.Kept.OUTPUT,
                                                     out_dtype=jnp.float32), qw, kw, kw)
        assert not isinstance(fwd, attention_mosaic.SplitOutput)
        raw, peak, total, *_ = fwd
        saved = template.OutputResiduals(raw, peak, total)
        op, args = attention_mosaic._backward_call(qw, kw, kw, sp12k_packed, None, qw, saved, scale=None,
                                                   natural=attention_mosaic.NATURAL,
                                                   accurate=attention_mosaic.ACCURATE)
        ba = op.bind(*args, interpret=False)
        coop = attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family="tcgen05.chunks",
                                              shared_keys=True)
        assert op.legal(ba, coop, target) and op.takes(ba, coop, target)
        # Half-lane TMEM per consumer: S+dP (2x16=32) + dK+dV sums (2x64=128) + dQ (64) = 224 -> 448 <= 512.
        assert op.tmem_columns(ba, coop, target) == 448 and op.resident(ba, coop, target) == 1
        # Full-lane tcgen05.keys fused holds DK+DV = 512 columns alone, leaving none for S/dP/dQ (> 512).
        fused_keys = attention_mosaic.BackwardTiles(64, 64, 2, 1, fused=True, family="mma.sync.produced",
                                                    dkv_family="tcgen05.keys", dkv_consumers=2,
                                                    dkv_blocks=(64, 128))
        assert not op.legal(ba, fused_keys, target)
        # Auto selection remains on the walked two-launch schedule until native proof.
        derived = op.derived(ba, target)
        assert (derived is not None and not derived.fused and derived.family == "tcgen05.queries"
                and derived.columns == 1 and derived.dkv.family == "tcgen05.keys"
                and derived.dkv.columns == 2)
        for bad in (dataclasses.replace(coop, block_q=128), dataclasses.replace(coop, block_k=128),
                    dataclasses.replace(coop, shared_keys=False), dataclasses.replace(coop, columns=2)):
            assert not op.legal(ba, bad, target), bad
        tiny_op, tiny_args = attention_mosaic._backward_call(
            qw, kw, kw, sp12k_packed, None, qw, saved, scale=2.0 ** -12,
            natural=attention_mosaic.NATURAL, accurate=attention_mosaic.ACCURATE)
        assert not tiny_op.legal(tiny_op.bind(*tiny_args, interpret=False), coop, target)

        def step(q, k, v, g, do):
            def fn(q_, k_, v_, g_):
                hooks = template.Hooks(output=Hook(lambda o, s: gate(o, s, "sigmoid"),
                                                   (Side(g_, template.Kind.OUTPUT),)))
                return attention_route.attend(q_, k_, v_, sp12k_packed, hooks)

            with tuning.pinned({attention_mosaic.MosaicBackward: coop}):
                out, pullback = jax.vjp(fn, q, k, v, g)
                return out, *pullback(do)

        def judge(record: dict) -> None:
            _spill_free_binaries(record, primary="attention_forward", carries="attention_dkv_shared")
            for run in runs([record]):
                names = [entry["kernel"] for entry in run.get("binaries", ())]
                assert not any(n.startswith(("attention_dq", "attention_dkv_columns")) for n in names), names
                assert all(not (k[1] or k[2]) for c in run.get("certifications", ())
                           for k in c["kernels"].values()), run

        return KernelCase("d256-coop-chunks-gated", lambda: (step, (qw, kw, kw, qw, qw))), judge

    return [Row(gen, "d256-coop-chunks-gated", gated_coop_256, ops="without") for gen in ("sm100", "sm103")]


def _edge_rows() -> list[Row]:
    found: list[Row] = []
    sp4k = template.spans(4096, 4096, 1, causal=True)
    q_d, k_d = _sd(2, 4096, 16, 256), _sd(2, 4096, 4, 256)

    def ringed_coop():
        from dew.nn import programs

        case = _fast_backward_case("d256-coop", q_d, k_d, sp4k, _shapes(q_d))
        fn, operands = case.call()
        staged = {(tuple(inner.shape), inner.dtype)
                  for eq in programs.equations(jax.make_jaxpr(fn)(*operands).jaxpr)
                  if eq.primitive.name == "run_scoped"
                  for var in eq.params["jaxpr"].invars[len(eq.invars):]
                  if (inner := getattr(var.aval, "inner_aval", None)) is not None and hasattr(inner, "shape")}
        for shape, dt in (((2, 3, 64, 32), jnp.float32), ((1, 64, 256), jnp.bfloat16),
                          ((2, 64, 256), jnp.bfloat16)):
            assert (shape, jnp.dtype(dt)) in staged
        return case, functools.partial(_spill_free_binaries, carries="attention_dkv_shared")

    found.append(Row("sm90", "d256-coop", ringed_coop, ops="without"))
    q16_256, k4_256 = _sd(1, 4096, 16, 256), _sd(1, 4096, 4, 256)
    sp_pack = template.spans(4096, 4096, 1, causal=True,
                             segment_ids=jnp.asarray(np.repeat(np.arange(1, 5, dtype=np.int32), 1024)[None]))
    found.append(_row("sm90", "d256-packed",
                      lambda: (_training_attention(sp_pack), (q16_256, k4_256, k4_256, q16_256)),
                      functools.partial(_spill_free_binaries, carries="attention_dkv_shared"), ops="without"))
    sp1k = template.spans(1024, 1024, 1, causal=True)
    q1k, k1k = _sd(1, 1024, 16, 256), _sd(1, 1024, 4, 256)
    found.append(Row("sm80", "causal-64x64s1", lambda: (
        _fast_backward_case("causal-64x64s1", q1k, k1k, sp1k, _shapes(q1k),
                            attention_mosaic.BackwardTiles(64, 64, 1, 2, fused=True, shared_keys=True,
                                                           family="mma.sync")),
        functools.partial(_spill_free_binaries, carries="attention_dkv_shared"))))

    sp256 = template.spans(256, 256, 1, causal=True)
    q256, k256 = _sd(1, 256, 4, 128), _sd(1, 256, 2, 128)
    mods = {}
    for axis in (0, 1):
        def unit_axis(s, qp, kp, *, axis=axis):
            return s + 0.01 * (qp[:, :1] if axis == 0 else kp[:1, :]).astype(s.dtype)
        mods[f"step-axis{axis}"] = unit_axis
    mods["near"], mods["squares"] = (
        lambda s, q, k: s + 0.01 * q[:, :1],
        lambda s, q, k: s + (0.01 if s.shape[0] == s.shape[1] else 0.02) * q[:, :1])
    for name, mod in mods.items():
        def step(q, k, v, do, *, mod=mod):
            h = template.Hooks(score=Hook(mod))
            saved = attention_mosaic.forward(q, k, v, sp256, h, residuals=template.Kept.SPLIT)[1:]
            g = attention_mosaic.backward(q, k, v, sp256, h, do, residuals=saved)
            return g.query, g.key, g.value

        found.append(_row("sm90", name, lambda step=step: (step, (q256, k256, k256, q256)),
                          _assert_no_failures))

    for tokens in (16, 32):
        qs, ks = _sd(8, tokens, 4, 32), _sd(8, tokens, 2, 32)
        found += [_row("sm80", f"short-step-{tokens}-{ops}",
                       lambda ops_in=(qs, ks, ks): (_template_step, ops_in), ops=ops, models={})
                  for ops in ("lane", "with")]
    return found


COMPILE_ROWS: list[Row] = [*_forward_rows(), *_backward_rows(), *_decode_rows(), *_wide_rows(),
                           *_schedule_rows(), *_prologue_and_ultra_rows(), *_runs_and_walked_rows(),
                           *_gated_coop_rows(), *_edge_rows()]
ROW_BATCH = 4


def _row_batches() -> list[tuple[str, str, str, tuple[Row, ...]]]:
    grouped: dict[tuple[str, str], list[Row]] = {}
    for row in COMPILE_ROWS:
        grouped.setdefault((row.generation, row.ops), []).append(row)
    return [(g, ops, f"{g}-{ops}-{start // ROW_BATCH}", tuple(rows[start:start + ROW_BATCH]))
            for (g, ops), rows in grouped.items() for start in range(0, len(rows), ROW_BATCH)]


ROW_BATCHES = _row_batches()


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "ops", "rows"), [b[:2] + b[3:] for b in ROW_BATCHES],
                         ids=[b[2] for b in ROW_BATCHES])
def test_each_launch_compiles_within_its_resources(generation_name, ops, rows, request):
    """All gate and witness rows batched by `(generation, ops)` compile spill-free under ptxas."""
    if ops != "lane":
        request.getfixturevalue(f"{ops}_deterministic_ops")
    with generation.assumed(generation_name):
        built = [row.build() for row in rows]
        found = compile_mosaic_kernels([case for case, _ in built], generation_name)
    for (_, judge), record in zip(built, found, strict=True):
        (judge or _spill_free)(record)


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize("gen", ["v5e", "v6e"])
def test_bf16_template_compiles_for_a_v5e(gen):
    """Rows 6993, 10152, 10683: TPU `head_flat`/`head_first` layouts and v5e/v6e libtpu compilation."""
    from kernel_compile import compile_tpu_kernels

    def fwd(q, k, v):
        with generation.chosen(attention_mainloop="mosaic"):
            return scaled_dot_product_attention(q, k, v, causal=True, implementation="template")

    def step(q, k, v, do):
        with generation.chosen(attention_mainloop="mosaic"):
            out, pull = jax.vjp(fwd, q, k, v)
            return out, *pull(do)

    q256, k256 = _sd(1, 256, 4, 128), _sd(1, 256, 2, 128)
    if gen == "v5e":
        fam = attention_mosaic_program.bundle("v5e", jnp.bfloat16)
        assert fam and attention_mosaic_program.head_flat(fam, jnp.bfloat16, 128)
        assert attention_mosaic_program.head_flat(fam, jnp.bfloat16, 256)
        assert not attention_mosaic_program.head_flat(fam, jnp.bfloat16, 64)
        assert not attention_mosaic_program.head_flat(fam, jnp.float32, 128)
        assert attention_mosaic_program.head_first(fam, jnp.bfloat16, 64)
        q64, k64 = _sd(1, 256, 4, 64), _sd(1, 256, 2, 64)
        ql, kl = _sd(1, 8192, 32, 128), _sd(1, 8192, 8, 128)
        cases = [KernelCase("v5e-bf16-fwd", lambda: (fwd, (q256, k256, k256))),
                 KernelCase("v5e-bf16-step", lambda: (step, (q256, k256, k256, q256))),
                 KernelCase("v5e-bf16-fwd-d64", lambda: (fwd, (q64, k64, k64))),
                 KernelCase("v5e-bf16-step-8192", lambda: (step, (ql, kl, kl, ql)))]
    else:
        q512, k512 = _sd(1, 512, 4, 128), _sd(1, 512, 2, 128)
        cases = [KernelCase("v6e-bf16-fwd-512", lambda: (fwd, (q512, k512, k512))),
                 KernelCase("v6e-bf16-step", lambda: (step, (q256, k256, k256, q256)))]
    found = compile_tpu_kernels(cases, gen)
    assert not failures(found), "\n".join(failures(found))


@COMPILES_ON_CPU
@pytest.mark.parametrize("backend, target", [("mosaic", "sm90"), ("triton", "sm80")],
                         ids=["mosaic sm90", "triton sm80"])
def test_an_output_hook_taking_erf_lowers(backend, target):
    """Row 12426: GELU (`lax.erf`) output hook lowers on Mosaic sm90 and Triton sm80."""
    from dew.nn.kernels.templates import attention_triton

    fwd = attention_mosaic.forward if backend == "mosaic" else attention_triton.forward
    shape = _sd(1, 256, 2, 64)
    hooks = template.Hooks(output=Hook(lambda o: o * 0.5 * (1.0 + jax.lax.erf(o * 0.7071067811865476))))
    spans = template.spans(256, 256, 1, causal=True)
    lowered_for(lambda q, k, v: fwd(q, k, v, spans, hooks), (shape,) * 3, target)


@lowers("sm90")
def test_row_indexed_training_and_g4_padded_backward_lower(without_deterministic_ops):
    """Rows 5279, 14034: row-indexed split training lowers on sm90; padded full/causal fused backward lowers
    on sm120."""
    case = CASES["causal-documents-window"]
    queries, keys = core_geometry(case)
    spans = template.spans(queries, keys, ROWS, **arguments(case))
    mesh90 = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh90):
        for width in (64, 128):
            q, kv = _sd(ROWS, queries, 4, width), _sd(ROWS, keys, 2, width)
            mod, kinds, draw_h = score_hooks(SCORE_HOOKS["row-indexed"], queries, keys, width)
            params, init = jax.eval_shape(draw_h, 0)
            jax.jit(lambda q, k, v, p, i, m=mod, ks=kinds: tuple(
                attention_mosaic.forward(q, k, v, spans, template.Hooks(
                    score=Hook(m, tuple(Side(entry, knd) for entry, knd in zip(p, ks, strict=True))),
                    initial=i), natural=nat, residuals=template.Kept.SPLIT) for nat in (False, True))
            ).trace(q, kv, kv, params, init).lower(lowering_platforms=("cuda",))

    shape = _sd(1, 333, 12, 64)
    tiles = attention_mosaic.BackwardTiles(block_q=64, block_k=64, stages=3, consumers=1, fused=True,
                                           family="mma.sync.fed", columns=1)
    mesh120 = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm120")
    with (generation.assumed("sm120"), jax.sharding.use_abstract_mesh(mesh120),
          tuning.pinned({attention_mosaic.MosaicBackward: tiles})):
        for causal in (False, True):
            with tuning.seen() as found:
                jax.jit(lambda q, k, v, c=causal: jax.grad(
                    lambda a, b, d: jnp.sum(scaled_dot_product_attention(
                        a, b, d, causal=c, implementation="template").astype(jnp.float32)),
                    argnums=(0, 1, 2))(q, k, v)).trace(shape, shape, shape).lower(
                    lowering_platforms=("cuda",))
            assert [e.config for e in found if isinstance(e.op, attention_mosaic.MosaicBackward)] == [tiles]

    short120 = _sd(1, 64, 4, 32)
    with generation.assumed("sm120"), jax.sharding.use_abstract_mesh(mesh120), tuning.seen() as unpinned:
        jax.jit(lambda q, k, v: jax.grad(
            lambda a, b, d: jnp.sum(scaled_dot_product_attention(
                a, b, d, causal=False, implementation="template").astype(jnp.float32)),
            argnums=(0, 1, 2))(q, k, v)).trace(short120, short120, short120).lower(
            lowering_platforms=("cuda",))
    (chosen,) = [e.config for e in unpinned if isinstance(e.op, attention_mosaic.MosaicBackward)]
    assert isinstance(chosen, attention_mosaic.BackwardTiles)
    fed_fam = attention_mosaic_program.bundle_of(chosen, jnp.bfloat16, target=generation.gpu_target("sm120"))
    assert (chosen.fused and not chosen.shared_keys and chosen.family == "mma.sync.fed"
            and chosen.consumers == fed_fam.consumers
            and chosen.block_k * chosen.consumers == short120.shape[1])


def test_derivation_invariants_and_step_live_tiles():
    """sm80 whole-row residency, sm90 stage deepening, target-independent backward derivation, paged table
    bytes (row 11737), and `step_live_tiles` nested subjaxprs (rows 11652, 11993, 11999)."""
    from dew.nn import programs
    from dew.nn.kernels.templates import (
        attention_algebra as algebra,
        attention_decode,
        attention_mosaic_scores,
        cost,
        emission,
    )

    with generation.assumed("sm80"):
        sm80 = generation.gpu_target()
        q, k = _sd(1, 512, 4, 128), _sd(1, 512, 2, 128)
        op, args = attention_mosaic._forward_call(q, k, k, template.spans(512, 512, 1, causal=True), None,
                                                  scale=None, natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        cfg = op._launchable(ba, attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync"), sm80)
        assert cfg and attention_mosaic_program.bundle_of(cfg, jnp.bfloat16).rows_whole
        assert op.resident(ba, cfg, sm80) >= 2

    with generation.assumed("sm90"):
        sm90 = generation.gpu_target()
        sp = template.spans(4096, 4096, 1, causal=True)
        for h, kvh, w in ((16, 16, 64), (32, 8, 128), (8, 2, 256)):
            q, k = _sd(2, 4096, h, w), _sd(2, 4096, kvh, w)
            op, args = attention_mosaic._forward_call(q, k, k, sp, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            cfg = op.derived(ba, sm90)
            shallow = dataclasses.replace(cfg, stages=2)
            deep = op._deepened(ba, shallow, sm90)
            assert op.takes(ba, deep, sm90) and op.resident(ba, deep, sm90) == op.resident(ba, shallow, sm90)

    h100 = generation.gpu_target("sm90")
    q64, k64 = _sd(1, 4096, 32, 64), _sd(1, 4096, 8, 64)
    saved64 = _shapes(q64)
    sp4 = template.spans(4096, 4096, 1, causal=True)
    derived_by_amb = []
    for amb in ("sm80", "sm90"):
        with generation.assumed(amb):
            op, args = attention_mosaic._backward_call(q64, k64, k64, sp4, None, q64, residuals=saved64,
                                                       scale=None, natural=attention_mosaic.NATURAL,
                                                       accurate=False)
            ba = op.bind(*args, interpret=False)
            derived_by_amb.append((op, ba, op.derived(ba, h100)))
    assert derived_by_amb[0][2] == derived_by_amb[1][2] and derived_by_amb[0][0].legal(
        derived_by_amb[0][1], derived_by_amb[0][2], h100)

    qp, pool, tbl = _sd(32, 1, 32, 64), _sd(8, 32 * 16, 16, 64), _sd(32, 16, dtype=jnp.int32)
    sp_p = template.spans(1, 256, 32)
    with generation.assumed("sm90"):
        tr = jax.make_jaxpr(lambda q, k, v, t: attention_decode.attend(q, k, v, sp_p, table=t))(
            qp, pool, pool, tbl).jaxpr
    eq, work = next((e, w) for e in programs.equations(tr)
                    if e.primitive in programs.NATIVE_KERNELS and (w := emission.work_of(e)))
    t_a = next(v.aval for v in eq.invars[3:] if v.aval.dtype == jnp.int32 and v.aval.ndim == 2)
    assert work.device_bytes == cost.stored(*(v.aval for v in eq.invars[:3]), t_a,
                                            *(v.aval for v in eq.outvars))

    spec = algebra.Forward("causal", 128, ids=False, scale=1.0 / 8.0)

    def nested(logits, _q, _k, b):
        return jax.lax.cond(
            jnp.any(logits > 0), lambda x: (jnp.sin(x) + jnp.cos(x)) * jnp.tanh(x + b) + b,
            lambda x: x + b, logits)

    pf = len(attention_mosaic_scores.step_live_tiles(64, 64, spec=spec))
    assert len(attention_mosaic_scores.step_live_tiles(
        64, 64, spec=spec, score_mod=nested, score_types=((template.Kind.TILE, "float32"),))) > pf
    assert len(attention_mosaic_scores.step_live_tiles(64, 64, spec=spec, dropped=True)) >= pf
    pb = len(attention_mosaic_scores.step_live_tiles(64, 64, spec=spec, backward=True))
    ab = len(attention_mosaic_scores.step_live_tiles(64, 64, spec=spec, backward=True, accurate=True))
    assert len(attention_mosaic_scores.step_live_tiles(
        64, 64, spec=spec, backward=True, score_mod=nested,
        score_types=((template.Kind.TILE, "float32"),))) > pb
    attention_mosaic_scores._STEP_TILE_CACHE.clear()
    assert len(attention_mosaic_scores.step_live_tiles(64, 64, spec=spec, backward=True, accurate=True)) == ab
    assert len(attention_mosaic_scores.step_live_tiles(64, 64, spec=spec, backward=True)) == pb
