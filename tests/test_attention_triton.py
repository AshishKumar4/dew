"""Pallas-Triton attention mainloop (`attention_triton`): Check 1 forward/backward parity across call forms,
runs, head widths, and hooks, shared-memory staging model, compile-within-block gate, and step-down rules."""

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import traced_attention_terms
from float64_terms import float64_terms
from generation_support import COMPILES_ON_CPU, interprets
from reference_error import as_given, assert_as_exact, assert_fp32_reduction_bound
from test_attention_template import (
    CASES,
    ONE_RUN,
    ROWS,
    RUN_CASES,
    SINKS,
    SOFTCAP,
    arguments,
    geometry as core_geometry,
)

from dew.nn.attention_masks import alibi_slopes
from dew.nn.kernels import generation, targets, tuning
from dew.nn.kernels.templates import (
    assembled,
    attention as template,
    attention_algebra as algebra,
    attention_portable,
    attention_triton,
    band,
)
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.parity import FEWEST_SEEDS

ON_GPU = not interprets()
SEEDS = 8
ALL_HOOKS_SEEDS = 32
IRREGULAR = {
    "full-irregular": {"shape": (257, 385)},
    "causal-irregular": {"causal": True, "shape": (257, 385)},
}
PINNED = (
    attention_triton.Tiles(32, 32, 4, 2),
    attention_triton.Tiles(64, 32, 4, 2),
    attention_triton.Tiles(128, 64, 4, 2),
)
HOOKS = {
    "none": (), "softcap": ("softcap",), "sinks": ("sinks",), "alibi": ("alibi",), "gate": ("gate",),
    "all": ("alibi", "gate", "sinks", "softcap"),
}
FORMS = (
    "full", "causal", "causal-window", "two-sided-window", "causal-chunk", "documents",
    "causal-documents-window", "cross-causal", "cross-causal-lengths-starts", "lengths-starts",
)
BACKWARD_FORMS = ("full", "causal-window", "documents", "cross-causal-lengths-starts", "two-sided-window")
TEMPLATE_FORMS = {"default": {}, "accurate": {"natural": True, "accurate": True}}
DTYPE_IDS = [jnp.dtype(dtype).name for dtype in attention_triton.DTYPES]
SCORE_HOOKS = {
    "none": (), "softcap": ("softcap",), "sinks": ("sinks",), "alibi": ("alibi",),
    "temperature": ("temperature",), "key-bias": ("key",), "tile-bias": ("tile",),
    "resumed": ("resumed",), "custom-vjp": ("custom",), "row-indexed": ("indexed",),
    "softcap-sinks-alibi": ("softcap", "sinks", "alibi"), "band-bias": ("band",),
}
BAND_EXTENT = 1
BAND_ORIGINS = (-256, -1024)
BACKWARD_SEEDS = {
    (("alibi",), "float32"): 64, (("alibi",), "bfloat16"): 128, (("alibi",), "float16"): 128,
    (("sinks",), "bfloat16"): 16, (("resumed",), "float32"): 32, (("resumed",), "bfloat16"): 128,
    (("resumed",), "float16"): 32, (("softcap", "sinks", "alibi"), "float32"): 64,
    (("softcap", "sinks", "alibi"), "bfloat16"): 256, (("softcap", "sinks", "alibi"), "float16"): 256,
}

pytestmark = pytest.mark.usefixtures("interpreted_as_an_a100")


def geometry(case: dict) -> tuple[int, int]:
    return case["shape"] if "shape" in case else core_geometry(case)


def drawing(queries: int, keys: int, dtype, width: int = 32, value_width: int = 32):
    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        q = jax.random.normal(streams[0], (ROWS, queries, 4, width), jnp.float32).astype(dtype)
        k = jax.random.normal(streams[1], (ROWS, keys, 2, width), jnp.float32).astype(dtype)
        v = jax.random.normal(streams[2], (ROWS, keys, 2, value_width), jnp.float32).astype(dtype)
        return q, k, v

    return draw


def gate_of(queries: int, value_width: int) -> np.ndarray:
    return np.random.default_rng(99).standard_normal((ROWS, queries, 4, value_width)).astype(np.float32)


def hooks_for(names: tuple[str, ...], queries: int, value_width: int, gate=None) -> template.Hooks:
    slopes = jnp.asarray(alibi_slopes(4), jnp.float32)

    def score_mod(s, q_pos, k_pos, *params):
        del q_pos
        if "softcap" in names:
            s = SOFTCAP * jnp.tanh(s / SOFTCAP)
        if "alibi" in names:
            s = s + params[0].astype(s.dtype) * k_pos.astype(s.dtype)
        return s

    def output_mod(o, gate_in):
        return o * jax.nn.sigmoid(gate_in.astype(o.dtype))

    scoring = "softcap" in names or "alibi" in names
    return template.Hooks(
        score=Hook(score_mod if scoring else None,
                   (Side(slopes, template.Kind.HEAD),) if "alibi" in names else ()),
        initial=(template.sinks(jnp.asarray(SINKS, jnp.float32), ROWS, queries, value_width)
                 if "sinks" in names else None),
        output=Hook(output_mod if "gate" in names else None,
                    (Side(jnp.asarray(gate), template.Kind.OUTPUT),) if "gate" in names else ()))


@jax.custom_vjp
def custom_softcap(s):
    return SOFTCAP * jnp.tanh(s / SOFTCAP)


def _custom_softcap_forward(s):
    capped = custom_softcap(s)
    return capped, capped


def _custom_softcap_backward(capped, cotangent):
    return (cotangent * (1 - (capped / SOFTCAP) ** 2),)


custom_softcap.defvjp(_custom_softcap_forward, _custom_softcap_backward)


def score_hooks(names: tuple, queries: int, keys: int, value_width: int = 32, *, rows: int = ROWS,
                heads: int = 4):
    kinds = [kind for name, kind in (("alibi", template.Kind.HEAD), ("temperature", template.Kind.QUERY),
                                     ("query", template.Kind.QUERY), ("key", template.Kind.KEY),
                                     ("tile", template.Kind.TILE)) if name in names]
    if "band" in names:
        kinds += [template.Kind.BAND, template.Kind.QUERY]

    def base_score_mod(s, q_pos, k_pos, *values):
        pending = list(values)
        if "softcap" in names:
            s = SOFTCAP * jnp.tanh(s / SOFTCAP)
        if "indexed" in names:
            s = s + 0.01 * q_pos[:, :1].astype(s.dtype)
        if "alibi" in names:
            s = s + pending.pop(0).astype(s.dtype) * k_pos.astype(s.dtype)
        if "temperature" in names:
            s = s / pending.pop(0).astype(s.dtype)
        for _ in range(("query" in names) + ("key" in names) + ("tile" in names)):
            s = s + pending.pop(0).astype(s.dtype)
        if "band" in names:
            s = s + pending.pop(0).astype(s.dtype)
        return s

    if "custom" in names:
        def score_mod(s, q_pos, k_pos, *values):
            return base_score_mod(custom_softcap(s), q_pos, k_pos, *values)
    else:
        score_mod = base_score_mod

    def draw(seed: int):
        streams = jax.random.split(jax.random.fold_in(jax.random.key(77), seed), 6)
        params = []
        if "alibi" in names:
            params.append(jnp.asarray(alibi_slopes(heads)))
        if "temperature" in names:
            params.append(jax.random.uniform(streams[0], (rows, heads, queries), jnp.float32, 0.5, 1.5))
        if "query" in names:
            params.append(jax.random.normal(jax.random.fold_in(streams[0], 1), (rows, heads, queries)))
        if "key" in names:
            params.append(jax.random.normal(streams[1], (rows, heads, keys)))
        if "tile" in names:
            params.append(jax.random.normal(streams[2], (rows, heads, queries, keys)))
        if "band" in names:
            params.append(jax.random.normal(jax.random.fold_in(streams[2], 1),
                                            (rows, heads, queries, band.band_width(BAND_EXTENT))))
            origins = jnp.asarray([BAND_ORIGINS[row % len(BAND_ORIGINS)] for row in range(rows)], jnp.int32)
            params.append(jnp.broadcast_to(origins[:, None, None], (rows, 1, queries)))
        initial = None
        if "sinks" in names:
            initial = template.sinks(jnp.asarray(SINKS[:heads], jnp.float32), rows, queries, value_width)
        if "resumed" in names:
            total = jnp.exp(0.5 * jax.random.normal(streams[3], (rows, heads, queries)))
            acc = jax.random.normal(streams[4], (rows, heads, queries, value_width)) * total[..., None]
            initial = template.Initial(jax.random.normal(streams[5], (rows, heads, queries)), total, acc)
        return tuple(params), initial

    scored = {"softcap", "custom", "indexed", "alibi", "temperature", "query", "key", "tile", "band"}
    return (score_mod if bool(scored & set(names)) else None), tuple(kinds), draw


def floating(grads: tuple, params: tuple) -> tuple:
    return tuple(grad for grad, param in zip(grads, params, strict=True)
                 if jnp.issubdtype(param.dtype, jnp.floating))


def joint(config: attention_triton.Tiles, dkv_config: attention_triton.Tiles | None = None):
    other = config if dkv_config is None else dkv_config
    return attention_triton.BackwardTiles(
        config.block_q, config.block_k, config.warps, config.stages, other.warps, other.stages)


def gradient_terms(spans: template.KeySpans | Callable[[], template.KeySpans],
                   hooked: Callable | None = None, score: tuple = (),
                   hook_reference: Callable | None = None, *, include_forward: bool = False):
    if "resumed" in score:
        return None
    traced_hooks = None if hook_reference is None else functools.partial(float64_terms, hook_reference)

    @jax.jit
    def _operand_terms(query, key, value, dout, params, initial):
        keep = template.dense(spans() if callable(spans) else spans)[:, None]
        wide = tuple(jnp.asarray(p, jnp.float64) if jnp.issubdtype(p.dtype, jnp.floating) else p
                     for p in params)
        sinks = None if initial is None else initial.m[0, :, 0]
        modded = None if hooked is None else (lambda raw: template.score_modded(raw, hooked(wide, None)))
        first = 0 if include_forward else 1
        return tuple(traced_attention_terms(query, key, value, dout, keep, sinks=sinks,
                                            score=modded)[first:4])

    def terms(query, key, value, dout, *hooks):
        params, initial = hooks if hooks else ((), None)
        found = _operand_terms(query, key, value, dout, params, initial)
        if not params and initial is None:
            return (*found, *hooks)
        assert traced_hooks is not None
        with jax.enable_x64(new_val=True):
            _, traced = traced_hooks(query, key, value, dout, *hooks)
        return (*found, *traced)

    return terms


def check_each(case: dict, names: tuple[str, ...], dtype, configs, *, residuals: bool = False,
               width: int = 32, value_width: int = 32, natural: bool | tuple[bool, ...] = template.NATURAL,
               mainloop: str | tuple[str, ...] = "triton"):
    queries, keys = geometry(case)
    gate = gate_of(queries, value_width) if "gate" in names else None
    naturals = natural if isinstance(natural, tuple) else (natural,)
    mainloops = mainloop if isinstance(mainloop, tuple) else (mainloop,)
    arms = [(config, nat, ml) for config in configs for nat in naturals for ml in mainloops]
    multi = len(naturals) > 1 or len(mainloops) > 1
    arm_keys = [f"{config}-natural={nat}-{ml}" if multi else str(config) for config, nat, ml in arms]
    power, scale = template.prescale(dtype, width, width ** -0.5)

    def at(config, nat: bool, ml: str, query, key, value, spans, hooks, spec):
        if ml == "portable":
            tiles = attention_portable.Tiles(config.block_q, config.block_k, attention_triton.BLOCK)
            out = attention_portable.xla_mainloop(
                tiles, query, key, value, spans, hooks, residuals=residuals, natural=nat)
        else:
            with tuning.pinned({attention_triton.TritonForward: config}):
                out = attention_triton.forward(
                    query, key, value, spans, hooks, residuals=residuals, natural=nat, interpret=not ON_GPU)
        if not residuals:
            return out
        return out[0], spec.naturalized(out[1]) if spec.raw else out[1], out[2]

    def setup():
        return (template.spans(queries, keys, ROWS, **arguments(case)),
                hooks_for(names, queries, value_width, gate))

    def ours(query, key, value):
        spans, hooks = setup()
        specs = {nat: algebra.Forward(spans.form, keys, ids=spans.query_ids is not None, scale=scale,
                                      score_mod=hooks.score.fn, natural=nat,
                                      initial=hooks.initial is not None, prescale=power)
                 for nat in naturals}
        return {key_name: at(config, nat, ml, query, key, value, spans, hooks, specs[nat])
                for key_name, (config, nat, ml) in zip(arm_keys, arms, strict=True)}

    def xla(query, key, value):
        spans, hooks = setup()
        return dict.fromkeys(arm_keys, template.reference(query, key, value, spans, hooks,
                                                          residuals=residuals))

    assert_as_exact(
        jax.jit(ours), jax.jit(xla), drawing(queries, keys, dtype, width, value_width),
        f"{mainloop} forward {case} {sorted(names)} {jnp.dtype(dtype).name} {list(configs)}",
        seeds=ALL_HOOKS_SEEDS if names == HOOKS["all"] else SEEDS)


def check(case: dict, names: tuple[str, ...], dtype, config: attention_triton.Tiles, **options):
    check_each(case, names, dtype, (config,), **options)


def check_backward_each(case: dict, names: tuple, dtype, configs, *, width: int = 32, value_width: int = 32,
                        natural: bool = template.NATURAL, accurate: bool = template.ACCURATE,
                        mainloop: str | tuple[str, ...] = "triton",
                        forms: dict[str, dict[str, bool]] | None = None,
                        forward_configs: tuple[attention_triton.Tiles, ...] = ()):
    queries, keys = geometry(case)
    score_mod, kinds, draw_hooks = score_hooks(names, queries, keys, value_width)
    draw_qkv = drawing(queries, keys, dtype, width, value_width)
    mainloops = mainloop if isinstance(mainloop, tuple) else (mainloop,)
    form_map = forms if forms is not None else {"": {"natural": natural, "accurate": accurate}}
    arms = [(pair, ml, fname, opts.get("natural", natural), opts.get("accurate", accurate))
            for pair in configs for ml in mainloops for fname, opts in form_map.items()]
    arm_keys = ["-".join(p for p in (str(pair), ml if len(mainloops) > 1 else "",
                                     fname if len(form_map) > 1 else "") if p)
                for pair, ml, fname, _, _ in arms]
    fwd_keys = [f"fwd-{cfg}" for cfg in forward_configs]

    def draw(seed):
        q, k, v = draw_qkv(seed)
        dout = jax.random.normal(jax.random.key(seed + 1000), (ROWS, queries, 4, value_width), jnp.float32)
        return q, k, v, dout.astype(dtype), *draw_hooks(seed)

    def hooked(params, initial):
        sides = tuple(Side(v, k) for v, k in zip(params, kinds, strict=True))
        return template.Hooks(score=Hook(score_mod, sides), initial=initial)

    def make_spans():
        return template.spans(queries, keys, ROWS, **arguments(case))

    def ours(*inputs):
        spans = make_spans()
        q, k, v, dout, params, initial = inputs
        hooks = hooked(params, initial)
        triton_nats = dict.fromkeys(nat for _, ml, _, nat, _ in arms if ml != "portable")
        kept_map = {nat: attention_triton.forward(
            q, k, v, spans, hooks, residuals=template.Kept.SPLIT, natural=nat, interpret=not ON_GPU)[1:]
            for nat in triton_nats}
        found = {}
        for key_name, ((cfg, dkv_cfg), ml, _, nat, acc) in zip(arm_keys, arms, strict=True):
            if ml == "portable":
                tiles = attention_portable.Tiles(cfg.block_q, cfg.block_k, attention_triton.BLOCK)
                grads = attention_portable.backward(tiles, q, k, v, spans, hooks, dout,
                                                    natural=nat, accurate=acc)
            else:
                with tuning.pinned({attention_triton.TritonBackward: joint(cfg, dkv_cfg)}):
                    grads = attention_triton.backward(q, k, v, spans, hooks, dout, residuals=kept_map[nat],
                                                      natural=nat, accurate=acc, interpret=not ON_GPU)
            found[key_name] = (grads.query, grads.key, grads.value,
                               floating(grads.score_params, params), grads.initial)
        for key_name, cfg in zip(fwd_keys, forward_configs, strict=True):
            with tuning.pinned({attention_triton.TritonForward: cfg}):
                found[key_name] = attention_triton.forward(
                    q, k, v, spans, hooks, natural=natural, interpret=not ON_GPU)
        return found

    def xla(q, k, v, dout, params, initial):
        spans = make_spans()
        out, pull = jax.vjp(
            lambda q_, k_, v_, p_, init_: template.reference(q_, k_, v_, spans, hooked(p_, init_)),
            q, k, v, params, initial)
        dq, dk, dv, dparams, dinitial = pull(dout.astype(q.dtype))
        found = dict.fromkeys(arm_keys, (dq, dk, dv, floating(dparams, params), dinitial))
        if forward_configs:
            found.update(dict.fromkeys(fwd_keys, out))
        return found

    def hook_ref(q, k, v, dout, params, initial):
        spans = make_spans()
        _, pull = jax.vjp(lambda p_, init_: template.reference(q, k, v, spans, hooked(p_, init_)),
                          params, initial)
        dparams, dinitial = pull(dout.astype(q.dtype))
        return floating(dparams, params), dinitial

    terms_one = gradient_terms(make_spans, hooked, names, jax.jit(hook_ref),
                               include_forward=bool(forward_configs))

    def terms(*inputs):
        assert terms_one is not None
        got = terms_one(*inputs)
        found = dict.fromkeys(arm_keys, got[1:] if forward_configs else got)
        if forward_configs:
            found.update(dict.fromkeys(fwd_keys, got[0]))
        return found

    assert_as_exact(
        jax.jit(ours), jax.jit(xla), draw,
        f"{mainloop} backward {case} {names} {jnp.dtype(dtype).name} {width}/{value_width}",
        seeds=BACKWARD_SEEDS.get((names, jnp.dtype(dtype).name), SEEDS),
        terms=None if terms_one is None else terms)


def check_backward(case: dict, names: tuple, dtype, config, dkv_config=None, **options):
    check_backward_each(case, names, dtype, ((config, dkv_config),), **options)


_CALL_MECHANISMS = (
    ("full", PINNED[:1], (PINNED[0],), TEMPLATE_FORMS, None),
    ("causal", PINNED, ((PINNED[0], None),), TEMPLATE_FORMS, None),
    ("causal-window", PINNED[:1], ((PINNED[0], attention_triton.Tiles(32, 32, 8, 3)),), TEMPLATE_FORMS, None),
    ("two-sided-window", PINNED[:1], ((PINNED[0], None),), TEMPLATE_FORMS, None),
    ("documents", PINNED[:1], ((PINNED[0], None),), TEMPLATE_FORMS, None),
    ("cross-causal-lengths-starts", PINNED[:1], ((PINNED[0], None),), TEMPLATE_FORMS, None),
    ("block-causal", PINNED[:1], ((PINNED[0], None),), None, None),
    ("valid", PINNED[:1], ((PINNED[0], None),), None, None),
)


@pytest.mark.parametrize("batch", [_CALL_MECHANISMS[:4], _CALL_MECHANISMS[4:]], ids=["core-a", "core-b"])
def test_triton_forward_and_backward_call_forms(batch):
    """Unified forward+backward Triton Check 1 across every distinct span/mask mechanism and tile config."""
    for name, fwd_cfgs, bwd_pairs, form_map, _ in batch:
        pairs = ((PINNED[0], None),) if not isinstance(bwd_pairs[0], tuple) else bwd_pairs
        check_backward_each(CASES[name], (), jnp.float32, pairs, forms=form_map, forward_configs=fwd_cfgs)


def test_triton_and_portable_runs_and_head_widths():
    """Decision-row runs (`runs-documents-valid`, `runs-causal`, `ONE_RUN`) and padded/asymmetric head widths
    across both Triton and portable mainloops sharing forward and backward references."""
    for call in (RUN_CASES["runs-documents-valid"], RUN_CASES["runs-causal"], ONE_RUN):
        check_backward_each(call, (), jnp.float32, ((PINNED[0], None),), mainloop=("triton", "portable"),
                            forms=TEMPLATE_FORMS, forward_configs=PINNED[:2])
    for width, value_width in ((32, 32), (80, 48), (192, 160)):
        check_backward_each(CASES["causal-window"], (), jnp.bfloat16, ((PINNED[0], None),), width=width,
                            value_width=value_width, mainloop=("triton", "portable"),
                            forward_configs=(PINNED[0],))


@pytest.mark.parametrize("batch", [
    (("softcap-sinks-alibi", jnp.float32), ("softcap-sinks-alibi", jnp.bfloat16),
     ("softcap-sinks-alibi", jnp.float16)),
    (("temperature", jnp.float32), ("key-bias", jnp.float32), ("tile-bias", jnp.float32),
     ("custom-vjp", jnp.float32)),
    (("resumed", jnp.float32), ("row-indexed", jnp.float32), ("band-bias", jnp.float32)),
], ids=["combined-dtypes", "params-custom", "resumed-band"])
def test_triton_hooks_forward_and_backward(batch):
    """Forward residuals (`natural=(False, True)`) under `HOOKS['all']`/`gate` and hooked backward across
    every distinct score hook kind in both default and accurate forms."""
    if batch[0][0] == "softcap-sinks-alibi":
        for dtype in attention_triton.DTYPES:
            check_each(CASES["causal-documents-window"], HOOKS["all"], dtype, (PINNED[1],),
                       residuals=True, natural=(False, True))
        check_each(CASES["causal-documents-window"], HOOKS["gate"], jnp.bfloat16, (PINNED[1],),
                   residuals=True, natural=(False, True))
    for hook_name, dtype in batch:
        check_backward_each(CASES["causal-documents-window"], SCORE_HOOKS[hook_name], dtype,
                            ((PINNED[0], None),), forms=TEMPLATE_FORMS)


def test_triton_irregular_tiles_and_padding_hooks():
    """Irregular multi-tile walk (97x129), padding/sink zeros, x64 wide ALiBi parameter, int32 key parameter,
    output-hook width keying, resumed-no-key backward, and row 8842 scaled walk beside a NaN head."""
    irreg = {**IRREGULAR["causal-irregular"], "shape": (97, 129)}
    check(irreg, HOOKS["all"], jnp.float32, PINNED[0], residuals=True)
    check_backward(irreg, SCORE_HOOKS["softcap-sinks-alibi"], jnp.float32, PINNED[0])
    check_backward({"causal": True, "starts": True}, SCORE_HOOKS["resumed"], jnp.float32, PINNED[0])

    # Padding queries read zero without sinks and denominator 1 with sinks.
    docs = CASES["documents"]
    q_d, k_d = geometry(docs)

    def pad_ours(q, k, v):
        spans = template.spans(q_d, k_d, ROWS, **arguments(docs))
        pad = (spans.query_ids == 0)[..., None]
        with tuning.pinned({attention_triton.TritonForward: PINNED[0]}):
            out, _, total, *_ = attention_triton.forward(q, k, v, spans, residuals=True, interpret=not ON_GPU)
            _, _, sunk, *_ = attention_triton.forward(
                q, k, v, spans, hooks_for(HOOKS["sinks"], q_d, 32), residuals=True, interpret=not ON_GPU)
        return (jnp.where(pad[..., None], out, 0.0), jnp.where(pad, total.transpose(0, 2, 1), 0.0),
                jnp.where(pad, sunk.transpose(0, 2, 1), 1.0), jnp.any(pad))

    assert_as_exact(
        jax.jit(pad_ours),
        as_given(lambda q, _k, _v: (np.zeros(q.shape, np.float64), np.zeros((*q.shape[:2], 4), np.float64),
                                    np.ones((*q.shape[:2], 4), np.float64), np.ones((), bool))),
        drawing(q_d, k_d, jnp.float32), "padding query and sink", seeds=8)

    # x64 float64 ALiBi parameter computes in fp32 and returns float64 gradient.
    cw = CASES["causal-window"]
    q_c, k_c = geometry(cw)
    s_mod, s_kinds, draw_s = score_hooks(("alibi",), q_c, k_c)

    def draw_wide(seed: int):
        q, k, v = drawing(q_c, k_c, jnp.float32)(seed)
        return q, k, v, jax.random.normal(jax.random.key(seed + 5), q.shape, jnp.float32), draw_s(seed)[0][0]

    def run_wide(q, k, v, do, slopes, *, wide: bool):
        spans = template.spans(q_c, k_c, ROWS, **arguments(cw))
        sl = slopes.astype(jnp.float64) if wide else slopes
        with tuning.pinned({attention_triton.TritonBackward: joint(PINNED[0])}):
            g = attention_triton.backward(
                q, k, v, spans, template.Hooks(score=Hook(s_mod, (Side(sl, s_kinds[0]),))),
                do, interpret=not ON_GPU)
        return g.score_params[0], g.query

    def wide_ours(q, k, v, do, sl):
        return *run_wide(q, k, v, do, sl, wide=True), *run_wide(q, k, v, do, sl, wide=False)

    def wide_ref(q, k, v, do, sl):
        spans = template.spans(q_c, k_c, ROWS, **arguments(cw))
        dq, dsl = jax.vjp(lambda q_, sl_: template.reference(
            q_, k, v, spans, template.Hooks(score=Hook(s_mod, (Side(sl_, s_kinds[0]),)))), q, sl)[1](do)
        return dsl, dq, dsl, dq

    def wide_held(got, _in):
        assert got[0].dtype == jnp.float64
        np.testing.assert_array_equal(np.asarray(got[0], np.float32), np.asarray(got[2]))
        np.testing.assert_array_equal(np.asarray(got[1]), np.asarray(got[3]))

    with jax.enable_x64(new_val=True):
        assert_as_exact(jax.jit(wide_ours), jax.jit(wide_ref), draw_wide,
                        "wide alibi parameter", seeds=8, held=wide_held)

    # Int32 key parameter + feature-width output hook.
    def int_setup():
        spans = template.spans(q_c, k_c, ROWS, **arguments(cw))
        buckets = jnp.broadcast_to(jnp.arange(k_c, dtype=jnp.int32), (ROWS, 4, k_c))
        return spans, template.Hooks(
            score=Hook(lambda s, _q, _k, b: s + (b & 1).astype(s.dtype), (Side(buckets, template.Kind.KEY),)),
            output=Hook(lambda o: o * jnp.arange(32, dtype=o.dtype)))

    def int_ours(q, k, v, do):
        spans, hooks = int_setup()
        with tuning.pinned({attention_triton.TritonForward: PINNED[1],
                            attention_triton.TritonBackward: joint(PINNED[0])}):
            out = attention_triton.forward(q, k, v, spans, hooks, interpret=not ON_GPU)
            g = attention_triton.backward(q, k, v, spans, template.Hooks(score=hooks.score), do,
                                          interpret=not ON_GPU)
        return out, g.query, g.key, g.value

    def int_ref(q, k, v, do):
        spans, hooks = int_setup()
        out = template.reference(q, k, v, spans, hooks)
        dq, dk, dv = jax.vjp(lambda q_, k_, v_: template.reference(
            q_, k_, v_, spans, template.Hooks(score=hooks.score)), q, k, v)[1](do)
        return out, dq, dk, dv

    assert_as_exact(
        jax.jit(int_ours), jax.jit(int_ref),
        lambda seed: (*drawing(q_c, k_c, jnp.float32)(seed),
                      jax.random.normal(jax.random.key(seed + 1000), (ROWS, q_c, 4, 32), jnp.float32)),
        "triton int32 key and output width", seeds=SEEDS)

    # Row 8842: scaled walk over 2^123 values beside a NaN head keeps head 0 finite and on par.
    def draw_nan(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        q = jax.random.uniform(streams[0], (1, 128, 2, 64), jnp.float32, -1 / 64, 1 / 64).at[..., 0].set(8)
        k = jax.random.uniform(streams[1], (1, 128, 2, 64), jnp.float32, -1 / 64, 1 / 64)
        k = k.at[..., 0].set(0).at[:, 64:, :, 0].set(14)
        scale = jnp.concatenate(
            [jnp.full((64,), 2.0 ** 123), jnp.full((64,), 2.0 ** 118)])[None, :, None, None]
        v = (scale * jax.random.uniform(streams[2], (1, 128, 2, 64), jnp.float32, 1, 2)
             ).at[0, 5, 1, 3].set(jnp.nan)
        return q.astype(jnp.bfloat16), k.astype(jnp.bfloat16), v.astype(jnp.bfloat16)

    def nan_ours(q, k, v):
        with tuning.pinned({attention_triton.TritonForward: PINNED[1]}):
            return attention_triton.forward(q, k, v, template.spans(128, 128, 1), None,
                                            interpret=not ON_GPU)[:, :, :1]

    assert_as_exact(
        jax.jit(nan_ours),
        jax.jit(lambda q, k, v: template.reference(q, k, v, template.spans(128, 128, 1))[:, :, :1]),
        draw_nan, "triton walk's bound beside nan head", seeds=SEEDS)


def _check_zero_qkv_dv(draw, label: str, *, tokens: int, chunk: int | None = None,
                       interpret: bool = not ON_GPU) -> None:
    def ours(zeros, dout):
        spans = template.spans(tokens, tokens, 1, chunk=chunk)
        with tuning.pinned({attention_triton.TritonBackward: joint(PINNED[0])}):
            return attention_triton.backward(zeros, zeros, zeros, spans, None, dout, scale=1.0,
                                             interpret=interpret).value

    def theirs(zeros, dout):
        spans = template.spans(tokens, tokens, 1, chunk=chunk)
        return jax.vjp(lambda value: template.reference(zeros, zeros, value, spans, scale=1.0),
                       zeros)[1](dout)[0]

    assert_as_exact(jax.jit(ours), jax.jit(theirs), draw, label, seeds=8)


@pytest.mark.parametrize("interpret", [
    pytest.param(True, marks=pytest.mark.cpu(reason="interpreted on the CPU lane"), id="interpreted"),
    pytest.param(False, marks=pytest.mark.gpu(reason="native on a GPU"), id="native")])
def test_many_fp16_cotangents_too_small_once_normalized_still_sum_into_dv(interpret):
    """32 small fp16 cotangents (2^-24) sum to dV = 2^-24 without underflow."""
    _check_zero_qkv_dv(
        lambda _s: (np.zeros((1, 32, 1, 1), np.float16), np.full((1, 32, 1, 1), 2.0 ** -24, np.float16)),
        "many small fp16 cotangents", tokens=32, interpret=interpret)


def test_triton_subnormal_and_cancelling_dv_contracts():
    """Cancelling cotangents within fp32 reduction bound, fp32/fp16 subnormal weights, and small fp16
    channels/keys beside large ones."""
    import tier_wire

    for dtype in attention_triton.DTYPES:
        def ours(value, dout):
            zeros = jnp.zeros((1, 3, 1, 1), value.dtype)
            with tuning.pinned({attention_triton.TritonBackward: joint(PINNED[0])}):
                return attention_triton.backward(zeros, zeros, value, template.spans(3, 3, 1), None, dout,
                                                 scale=1.0, interpret=not ON_GPU).value

        def theirs(value, dout):
            zeros = jnp.zeros((1, 3, 1, 1), value.dtype)
            return jax.vjp(lambda v: template.reference(zeros, zeros, v, template.spans(3, 3, 1), scale=1.0),
                           value)[1](dout)[0]

        def draw_cancel(seed: int, dt=dtype):
            drawn = jax.random.normal(jax.random.key(seed), (1, 2, 1, 8), jnp.float32)
            return jnp.zeros((1, 3, 1, 8), dt), jnp.concatenate(
                [drawn, -drawn.sum(axis=1, keepdims=True)], axis=1).astype(dt)

        assert_as_exact(jax.jit(ours), jax.jit(theirs), draw_cancel,
                        f"cancelling cotangents {jnp.dtype(dtype).name}", seeds=8)
        if not tier_wire.preparing():
            zeros = jnp.zeros((1, 3, 1, 1), dtype)
            dout = jnp.asarray([1.0, 2.0, -3.0], dtype).reshape(1, 3, 1, 1)
            shares = np.full((1, 3, 1, 1), np.abs(np.asarray(dout, np.float64)).sum() / 3)
            for found in (ours(zeros, dout), theirs(zeros, dout)):
                assert_fp32_reduction_bound(np.zeros((1, 3, 1, 1)), np.asarray(found, np.float64),
                                            shares, terms=3)

    # Small fp16 channels & keys beside large ones.
    _check_zero_qkv_dv(
        lambda _s: (np.zeros((1, 32, 1, 2), np.float16),
                    np.broadcast_to(np.asarray([2.0, 2.0 ** -24], np.float16), (1, 32, 1, 2)).copy()),
        "small fp16 cotangent channel", tokens=32)
    _check_zero_qkv_dv(
        lambda _s: (np.zeros((1, 2, 1, 1), np.float16),
                    np.asarray([65504.0, 2.0 ** -24], np.float16).reshape(1, 2, 1, 1)),
        "small fp16 cotangent beside large", tokens=2, chunk=1)

    # fp32 & fp16 weights below subnormal once normalized still reach dV.
    def f32_ours(zeros, im, it, ia, dout):
        hooks = template.Hooks(initial=template.Initial(im, it, ia))
        with tuning.pinned({attention_triton.TritonBackward: joint(PINNED[0])}):
            return attention_triton.backward(zeros, zeros, zeros, template.spans(1, 1, 1), hooks, dout,
                                             scale=1.0, interpret=not ON_GPU).value

    def f32_ref(zeros, im, it, ia, dout):
        hooks = template.Hooks(initial=template.Initial(im, it, ia))
        return jax.vjp(lambda v: template.reference(zeros, zeros, v, template.spans(1, 1, 1), hooks,
                                                    scale=1.0), zeros)[1](dout)[0]

    assert_as_exact(
        jax.jit(f32_ours), jax.jit(f32_ref),
        lambda _s: (np.zeros((1, 1, 1, 1), np.float32), np.full((1, 1, 1), 87.0, np.float32),
                    np.full((1, 1, 1), 2.0 ** 25, np.float32), np.zeros((1, 1, 1, 1), np.float32),
                    np.full((1, 1, 1, 1), 2.0 ** 100, np.float32)),
        "fp32 weight below subnormal", seeds=8)

    def f16_ours(q, k, v, dout):
        with tuning.pinned({attention_triton.TritonBackward: joint(PINNED[0])}):
            return attention_triton.backward(q, k, v, template.spans(1, 3, 1), None, dout, scale=1.0,
                                             interpret=not ON_GPU).value

    def f16_ref(q, k, v, dout):
        return jax.vjp(lambda v_in: template.reference(q, k, v_in, template.spans(1, 3, 1), scale=1.0),
                       v)[1](dout)[0]

    assert_as_exact(
        jax.jit(f16_ours), jax.jit(f16_ref),
        lambda _s: (np.ones((1, 1, 1, 1), np.float16),
                    np.asarray([0.0, 0.0, -16.75], np.float16).reshape(1, 3, 1, 1),
                    np.zeros((1, 3, 1, 1), np.float16), np.full((1, 1, 1, 1), 2.0, np.float16)),
        "fp16 weight below subnormal", seeds=8)


STAGED_CALLS = {
    "a100-bf16-128": ("sm80", jnp.bfloat16, 128, (), True),
    "a100-fp32": ("sm80", jnp.float32, 64, (), False),
    "a100-key": ("sm80", jnp.bfloat16, 64, ("key",), False),
    "a100-tile": ("sm80", jnp.bfloat16, 128, ("tile",), False),
    "h100-bf16": ("sm90", jnp.bfloat16, 64, (), True),
    "h100-fp32": ("sm90", jnp.float32, 128, (), False),
    "b200-bf16": ("sm100", jnp.bfloat16, 128, (), True),
    "b200-temperature": ("sm100", jnp.bfloat16, 64, ("temperature",), False),
    "rtx5090-bf16": ("sm120", jnp.bfloat16, 64, (), True),
}
STAGED_TILES = (
    attention_triton.Tiles(32, 32, 4, 2),
    attention_triton.Tiles(64, 64, 4, 2),
    attention_triton.Tiles(128, 64, 4, 2),
    attention_triton.Tiles(64, 128, 4, 3),
)


def _staged_setup(generation_name: str, dtype, width: int, hooks: tuple, config: attention_triton.Tiles,
                  *, step: bool):
    score_mod, kinds, draw = score_hooks(hooks, 512, 512, width, rows=1, heads=4)
    shape = jax.ShapeDtypeStruct((1, 512, 4, width), dtype)
    backward = joint(config)
    score_kinds = tuple(kinds)
    target = targets.TARGETS[generation_name]
    arrays = {"query": shape, "value": shape, "query_ids": None,
              "residuals": template.Kept.SPLIT if step else template.Kept.NONE}
    launches = [(attention_triton.TritonForward(score_kinds=score_kinds), config)]
    if step:
        launches.append((attention_triton.TritonBackward(score_kinds=score_kinds), backward))
    return score_mod, kinds, draw, shape, backward, score_kinds, target, arrays, launches


def _staged_launches(generation_name: str, dtype, width: int, hooks: tuple,
                     configs: tuple[attention_triton.Tiles, ...], *, step: bool,
                     natural: bool = False, earlier: dict | None = None
                     ) -> dict[tuple[str, object], tuple[int, attention_triton.Staging]]:
    import tempfile

    import tokamax
    from fla_gdn_support import KernelCase
    from kernel_compile import _compiled

    from dew.nn.kernels.templates import report

    score_mod, kinds, draw, shape, _, score_kinds, target, arrays, _ = _staged_setup(
        generation_name, dtype, width, hooks, configs[0], step=step)
    pairs = [(cfg, _staged_setup(generation_name, dtype, width, hooks, cfg, step=step)[4]) for cfg in configs]
    spans = template.spans(512, 512, 1, causal=True)
    params, initial = jax.eval_shape(lambda: draw(0))

    def hooked(p, init):
        return template.Hooks(score=Hook(score_mod, tuple(map(Side, p, kinds))), initial=init)

    if step:
        def call(q, k, v, dout, p, init):
            h = hooked(p, init)
            outputs = []
            with report.certifying(None):
                for cfg, bwd in pairs:
                    with tuning.pinned({attention_triton.TritonForward: cfg,
                                        attention_triton.TritonBackward: bwd}):
                        out, *kept = attention_triton.forward(
                            q, k, v, spans, h, residuals=True, natural=natural)
                        g = attention_triton.backward(q, k, v, spans, h, dout, residuals=tuple(kept),
                                                      natural=natural)
                    outputs.append((out, g.query, g.key, g.value))
            return tuple(outputs)

        operands = (shape,) * 4 + (params, initial)
    else:
        def call(q, k, v, p, init):
            h = hooked(p, init)
            outputs = []
            with report.certifying(None):
                for cfg, bwd in pairs:
                    with tuning.pinned({attention_triton.TritonForward: cfg,
                                        attention_triton.TritonBackward: bwd}):
                        outputs.append(attention_triton.forward(q, k, v, spans, h, natural=natural))
            return tuple(outputs)

        operands = (shape,) * 3 + (params, initial)

    record: dict = {}
    with tempfile.TemporaryDirectory(prefix="dew-staged-") as directory:
        _compiled(KernelCase("staged", lambda: (call, operands)), generation_name, record, directory,
                  earlier=earlier, decoded=False)
    if earlier is not None and "lowered" in record and "error" not in record:
        earlier.setdefault(record["lowered"], record)
    assert "error" not in record and "shared" not in record, record
    staged: dict[tuple[str, object], tuple[int, attention_triton.Staging]] = {}
    for binary in record["binaries"]:
        if binary["launch"] is None or binary["shared"] is None:
            continue
        kernel, launch = binary["kernel"], report.traced(binary["launch"])
        if kernel.startswith("attention_forward"):
            op = attention_triton.TritonForward(score_kinds=score_kinds, scaled=kernel.endswith("_scaled"))
            staging = op.staging(tokamax.BoundArguments(op, arrays), launch.config, target)
        else:
            op = attention_triton.TritonBackward(score_kinds=score_kinds)
            counted = (attention_triton._dq_staging if kernel == "attention_dq"
                       else attention_triton._dkv_staging)
            staging = counted(tokamax.BoundArguments(op, arrays), launch.config, target, score_kinds)
        staged[(kernel, launch.config)] = (binary["shared"], staging)
    return staged


@COMPILES_ON_CPU
@pytest.mark.parametrize("names", [
    ("a100-bf16-128", "a100-fp32", "a100-key", "a100-tile"),
    ("h100-bf16", "h100-fp32", "b200-bf16", "b200-temperature", "rtx5090-bf16"),
], ids=["sm80", "sm90-sm120"])
def test_a_triton_launchs_shared_memory_is_what_triton_allocates(names):
    """Triton staging model matches or upper-bounds Triton's actual compiled shared-memory bytes."""
    import tokamax

    earlier: dict = {}
    for name in names:
        gen, dtype, width, hooks, folded = STAGED_CALLS[name]
        steps = (False, True) if folded else (True,)
        for step in steps:
            legal = []
            for tile in STAGED_TILES:
                _, _, _, _, _, _, tgt, arrs, launches = _staged_setup(
                    gen, dtype, width, hooks, tile, step=step)
                if all(op.takes(tokamax.BoundArguments(op, arrs), tiles, tgt) for op, tiles in launches):
                    legal.append(tile)
            legal = tuple(legal) or (attention_triton.Tiles(32, 32, 8, 2),)
            staged = _staged_launches(gen, dtype, width, hooks, legal, step=step,
                                      natural=not folded, earlier=earlier)
            assert staged
            for (kernel, cfg), (launched, staging) in staged.items():
                if staging.whole:
                    assert staging.bytes >= launched, (name, kernel, cfg, staging, launched)
                else:
                    assert staging.bytes == launched, (name, kernel, cfg, staging, launched)


def _pinned_step(spans, hooks=None, score=None, *, natural: bool = False, pins: bool = True):
    chosen = ({attention_triton.TritonForward: PINNED[0], attention_triton.TritonBackward: joint(PINNED[0])}
              if pins else {})

    def step(q, k, v, dout):
        with tuning.pinned(chosen):
            out, *kept = attention_triton.forward(q, k, v, spans, hooks, residuals=True, natural=natural)
            g = attention_triton.backward(q, k, v, spans, hooks if score is None else score, dout,
                                          residuals=tuple(kept), natural=natural)
        return out, g.query, g.key, g.value

    return step


def _triton_rows() -> dict[str, list[tuple]]:
    from fla_gdn_support import KernelCase
    from kernel_compile import failures

    rows: dict[str, list] = {"sm80": [], "sm90": [], "sm86": [], "sm120": []}
    causal512 = template.spans(512, 512, 1, causal=True)

    def derived_step(q, k, v, do):
        infer = attention_triton.forward(q, k, v, causal512, None, natural=True)
        g = attention_triton.backward(q, k, v, causal512, None, do, natural=True)
        return infer, g.query, g.key, g.value

    for gen in ("sm120", "sm86"):
        for width in (64, 128, 256):
            shp = jax.ShapeDtypeStruct((1, 512, 2, width), jnp.bfloat16)
            rows[gen].append((KernelCase(f"derived-step-{width}",
                                         lambda s=shp: (derived_step, (s,) * 4)), None))

    causal256 = template.spans(256, 256, 1, causal=True)
    score = template.Hooks(score=Hook(lambda s, _q, _k: custom_softcap(s)))
    capped = _pinned_step(causal256, template.Hooks(score=score.score, output=Hook(custom_softcap)), score)
    fp32_256 = jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.float32)
    q_r, k_r = core_geometry(RUN_CASES["runs"])
    runs_step = _pinned_step(template.spans(q_r, k_r, ROWS, **arguments(RUN_CASES["runs"])))
    rq = jax.ShapeDtypeStruct((ROWS, q_r, 2, 32), jnp.float32)
    rk = jax.ShapeDtypeStruct((ROWS, k_r, 1, 32), jnp.float32)

    def launched_with_shared(record: dict) -> None:
        assert not failures([record]) and record["shared"] > 0, record

    for gen in ("sm80", "sm90"):
        rows[gen] += [
            (KernelCase("custom-vjp-softcap", lambda: (capped, (fp32_256,) * 4)), launched_with_shared),
            (KernelCase("runs-step", lambda: (runs_step, (rq, rk, rk, rq))), None)]
        for dtype in (jnp.bfloat16, jnp.float16):
            for sinks in (False, True):
                init = template.sinks(jnp.asarray([0.5, -1.0], jnp.float32), 1, 256, 64) if sinks else None
                acc = _pinned_step(causal256, template.Hooks(initial=init), natural=True)
                shp = jax.ShapeDtypeStruct((1, 256, 2, 64), dtype)
                rows[gen].append((KernelCase(
                    f"accurate-{jnp.dtype(dtype).name}-{'sinks' if sinks else 'raw'}",
                    lambda fn=acc, s=shp: (fn, (s,) * 4)), None))

    causal1k = template.spans(1024, 1024, 1, causal=True)
    own = _pinned_step(causal1k, pins=False)
    for width in (64, 128):
        q1k = jax.ShapeDtypeStruct((1, 1024, 8, width), jnp.float32)
        k1k = jax.ShapeDtypeStruct((1, 1024, 2, width), jnp.float32)
        rows["sm80"].append((KernelCase(f"fp32-step-{width}", lambda ops=(q1k, k1k, k1k, q1k): (own, ops)),
                             None))
    q_all = jax.ShapeDtypeStruct((1, 1024, 4, 128), jnp.bfloat16)
    k_all = jax.ShapeDtypeStruct((1, 1024, 2, 128), jnp.bfloat16)
    rows["sm80"].append((KernelCase(
        "forward-all-128",
        lambda: (lambda q, k, v: tuple(
            attention_triton.forward(q, k, v, causal1k, residuals=kept)
            for kept in (template.Kept.NONE, template.Kept.OUTPUT, template.Kept.SPLIT)),
                 (q_all, k_all, k_all))), None))
    return rows


@COMPILES_ON_CPU
@pytest.mark.parametrize("generation_name", ["sm80", "sm90", "sm86", "sm120"])
def test_each_triton_program_compiles_within_its_block(generation_name):
    """Every Triton program compiles within its target's block in one session per GPU generation."""
    from kernel_compile import compile_kernels, failures

    rows = _triton_rows()[generation_name]
    found = compile_kernels([case for case, _ in rows], generation_name)
    assert not failures(found), "\n".join(failures(found))
    for (_, judge), record in zip(rows, found, strict=True):
        if judge is not None:
            judge(record)
    if generation_name == "sm90":
        import tempfile

        from fla_gdn_support import KernelCase
        from kernel_compile import _compiled

        from dew.nn.attention import scaled_dot_product_attention

        for width, packed in ((256, False), (256, True), (512, False)):
            qlen = 2048 if packed else 512
            q_w = jax.ShapeDtypeStruct((1, qlen, 16, width), jnp.float32)
            k_w = jax.ShapeDtypeStruct((1, qlen, 4, width), jnp.float32)
            docs = jnp.repeat(jnp.arange(4, dtype=jnp.int32), qlen // 4)[None] if packed else None

            def _fp32_fwd(query, key, value, *, segs=docs):
                return scaled_dot_product_attention(
                    query, key, value, causal=True, segment_ids=segs, implementation="template")

            rec: dict = {}
            with tempfile.TemporaryDirectory(prefix="dew-fp32-") as directory:
                _compiled(KernelCase(
                    f"fp32-route-{width}-{'packed' if packed else 'row'}",
                    lambda fn=_fp32_fwd, ops=(q_w, k_w, k_w): (fn, ops)),
                    "sm90", rec, directory, decoded=False)
            assert "error" not in rec and "shared" not in rec, (width, packed, rec)
            kernels = [entry["kernel"] for entry in rec["binaries"]]
            assert all(name.startswith("attention_forward") for name in kernels) and (
                kernels or rec["thunks"])
            spilled = [(entry["kernel"], entry["frame"]) for entry in rec["binaries"] if entry["frame"]]
            assert not spilled, rec


@COMPILES_ON_CPU
def test_a_triton_launch_asking_past_its_block_steps_down_before_its_program_compiles():
    """Row 3584: a Triton launch exceeding sm120's 99 KB block steps down during certification."""
    import dataclasses

    import kernel_compile
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.templates import compiling, report

    limit = targets.TARGETS["sm120"].shared_limit
    said = dataclasses.replace(targets.TARGETS["sm120"], shared_limit=targets.TARGETS["sm80"].shared_limit)
    spans = template.spans(512, 512, 1, causal=True)
    mesh = kernel_compile._device("sm120")
    shape = jax.ShapeDtypeStruct(
        (1, 512, 2, 256), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec()))
    with report.refusals():
        with (report.certifying(compile_only_gpus("sm120")[0]), generation.assumed(said),
              jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, "sm120"))):
            lowered = jax.jit(lambda q, k, v: attention_triton.forward(
                q, k, v, spans, None, natural=True)).trace(*[shape] * 3).lower()
        compiled = compiling.xla_compiled(lowered, None)
        misses = [m for m in report.misses() if m.shared is not None]
        refused = {cfg for _, cfg, _ in report.refused_launches()}
    assert misses and all(m.stepped and m.shared > limit for m in misses)
    assert {m.config for m in misses} <= refused
    shared = [b.shared for b in assembled.binaries(compiled) if b.shared is not None]
    assert shared and max(shared) <= limit


def test_triton_scaled_op_isolation_and_register_model():
    """Row 11648: common TritonForward certification isolates `scaled=True`, and register model prunes
    spilling tiles while keeping legal ones."""
    import tokamax

    from dew.nn import programs

    spans = template.spans(256, 256, 1, causal=True)
    q = jnp.zeros((1, 256, 2, 128), jnp.bfloat16)
    with generation.assumed("sm80"):
        target = generation.gpu_target()
        op, args, _ = attention_triton._forward_call(q, q, q, spans, None, scale=None, natural=False)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        cfg = op.derived(ba, target)
        assert cfg is not None
        fn, specs = op.lowering(ba, cfg)
        names = [e.params.get("name", "") for e in programs.equations(jax.make_jaxpr(fn)(*specs).jaxpr)
                 if programs.opaque(e)]
        assert names and all("scaled" not in n for n in names)
        assert any("attention_forward" in n for n in names)
        walk = op.certified_walk(ba, cfg)
        assert walk is not None
        arrays, fill = programs.holes((ba.args, ba.kwargs), lambda leaf: isinstance(leaf, jax.Array))
        cap_names = [e.params.get("name", "") for e in programs.equations(
            jax.make_jaxpr(lambda *vs: walk(*fill(vs)))(*arrays).jaxpr) if programs.opaque(e)]
        assert cap_names and all("scaled" not in n for n in cap_names)
        with tuning.pinned({attention_triton.TritonForward: cfg}):
            rt_names = [e.params.get("name", "") for e in programs.equations(jax.make_jaxpr(
                lambda *xs: op(*xs, residuals=template.Kept.NONE, interpret=False))(*args).jaxpr)
                if programs.opaque(e)]
        assert any("scaled" in n for n in rt_names)

    sm90 = targets.TARGETS["sm90"]
    for dtype, width, residuals, scaled, spilling, fitting in (
            (jnp.float32, 64, template.Kept.NONE, False,
             attention_triton.Tiles(64, 32, 4, 2), attention_triton.Tiles(64, 16, 4, 2)),
            (jnp.float32, 128, template.Kept.NONE, True,
             attention_triton.Tiles(32, 16, 4, 2), attention_triton.Tiles(32, 16, 8, 2)),
            (jnp.float32, 256, template.Kept.NONE, True,
             attention_triton.Tiles(16, 16, 4, 2), attention_triton.Tiles(16, 16, 8, 2)),
            (jnp.bfloat16, 128, template.Kept.SPLIT, False,
             attention_triton.Tiles(64, 32, 4, 2), attention_triton.Tiles(32, 64, 4, 2)),
            (jnp.bfloat16, 256, template.Kept.NONE, False,
             attention_triton.Tiles(64, 16, 4, 2), attention_triton.Tiles(32, 64, 4, 2))):
        shp = jax.ShapeDtypeStruct((1, 512, 4, width), dtype)
        fop = attention_triton.TritonForward(scaled=scaled)
        fba = tokamax.BoundArguments(fop, {"query": shp, "value": shp, "residuals": residuals})
        assert not fop.proposes(fba, spilling, sm90) and fop.proposes(fba, fitting, sm90)

    bwd = attention_triton.TritonBackward()
    for dtype, width, spilling, fitting in (
            (jnp.float32, 128, attention_triton.BackwardTiles(32, 32, 4, 2, 4, 2),
             attention_triton.BackwardTiles(32, 16, 4, 2, 4, 2)),
            (jnp.bfloat16, 128, attention_triton.BackwardTiles(64, 64, 4, 2, 4, 2),
             attention_triton.BackwardTiles(32, 64, 4, 2, 4, 2)),
            (jnp.bfloat16, 256, attention_triton.BackwardTiles(32, 32, 4, 2, 4, 2),
             attention_triton.BackwardTiles(16, 32, 4, 2, 4, 2))):
        shp = jax.ShapeDtypeStruct((1, 512, 4, width), dtype)
        bba = tokamax.BoundArguments(bwd, {"query": shp, "value": shp})
        assert not bwd.proposes(bba, spilling, sm90) and bwd.proposes(bba, fitting, sm90)


@pytest.mark.compiles_at_run(reason="runs the Triton forward on its GPU, judged bit for bit")
@pytest.mark.parametrize("interpret", [
    pytest.param(True, marks=pytest.mark.cpu(reason="interpreted on the CPU lane"), id="interpreted"),
    pytest.param(False, marks=pytest.mark.gpu(reason="native on a GPU"), id="native")])
def test_triton_forward_settles_interior_and_overflow_midpoints(interpret):
    """Single-rounding midpoint settling in `attention_triton.forward` for BF16/FP16 interior & overflow."""
    spans = template.spans(1, 1, 1, lengths=jnp.zeros((1,), jnp.int32))
    bf16_mid = np.float32(
        float(jnp.finfo(jnp.bfloat16).max) + float(jnp.finfo(jnp.bfloat16).eps) * 2.0 ** 126)
    fp16_mid = np.float32(float(jnp.finfo(jnp.float16).max) + float(jnp.finfo(jnp.float16).eps) * 2.0 ** 14)
    denom_over = np.float32(0.75 - 4.0 * 2.0 ** -24)
    cases = [
        (jnp.bfloat16, np.float32(1.0 + 2.0 ** -23), np.float32(1.0 + 3.0 / 256.0 + 2.0 ** -23),
         np.float32(1.0 + 3.0 / 256.0), np.float32(1.0 + 1.0 / 128.0)),
        (jnp.bfloat16, denom_over, np.float32(np.float64(bf16_mid) * np.float64(denom_over)),
         bf16_mid, np.float32(jnp.finfo(jnp.bfloat16).max)),
        (jnp.float16, denom_over, np.float32(np.float64(fp16_mid) * np.float64(denom_over)),
         fp16_mid, np.float32(jnp.finfo(jnp.float16).max)),
    ]
    for dtype, denom, acc_scalar, midpoint, expected in cases:
        raw_fp32 = np.float32(acc_scalar / denom)
        assert raw_fp32 == midpoint and float(np.float64(acc_scalar) / np.float64(denom)) < float(midpoint)
        zeros = jnp.zeros((1, 1, 1, 16), dtype)
        hooks = template.Hooks(initial=template.Initial(
            jnp.zeros((1, 1, 1), jnp.float32), jnp.full((1, 1, 1), denom, jnp.float32),
            jnp.full((1, 1, 1, 16), acc_scalar, jnp.float32)))
        with tuning.pinned({attention_triton.TritonForward: PINNED[0]}):
            got = attention_triton.forward(zeros, zeros, zeros, spans, hooks, interpret=interpret)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(template.reference(
            zeros, zeros, zeros, spans, hooks)))
        assert float(np.asarray(got, np.float32)[0, 0, 0, 0]) == float(expected)


@pytest.mark.gpu(reason="runs a Pallas Triton kernel's arithmetic on this GPU")
@pytest.mark.compiles_at_run(reason="judged bit for bit, no check-1 site")
@pytest.mark.generations("sm80", "sm90", "sm100")
def test_tritons_compiler_rounds_a_product_and_the_sum_it_feeds_apart():
    """Triton does not fuse `a * b + c` into FFMA, preserving `precision.two_sum` error recovery."""
    from jax.experimental.pallas import triton as plt

    from dew.nn import precision
    from dew.nn.kernels import launches

    def alone(a_ref, b_ref, c_ref, s_ref, e_ref):
        s_ref[...], e_ref[...] = a_ref[...] * b_ref[...] + c_ref[...], jnp.zeros_like(c_ref[...])

    def two_sum(a_ref, b_ref, c_ref, s_ref, e_ref):
        s_ref[...], e_ref[...] = precision.two_sum(a_ref[...] * b_ref[...], c_ref[...])

    a = np.full((256,), 1 + 2.0 ** -12, np.float32)
    vector = jax.ShapeDtypeStruct(a.shape, jnp.float32)
    for kernel in (alone, two_sum):
        total, error = launches.pallas_call(
            kernel, name=kernel.__name__, out_shape=(vector, vector),
            compiler_params=plt.CompilerParams(num_warps=4, num_stages=1))(a, a, -(a * a))
        np.testing.assert_array_equal(np.asarray(total), np.zeros_like(a))
        np.testing.assert_array_equal(np.asarray(error), np.zeros_like(a))


@pytest.mark.gpu(reason="runs a Pallas Triton kernel's arithmetic on this GPU")
def test_triton_kernel_dot_keeps_ieee_fp32_range_in_native_launch():
    """Rows 11854/5473: `template.kernel_dot` keeps IEEE fp32 range above `bfloat16.max` natively."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    def body(a_ref, b_ref, out_ref):
        out_ref[...] = template.kernel_dot(a_ref[...], b_ref[...], interpret=False)

    def ours(a, b):
        return pl.pallas_call(
            body, out_shape=jax.ShapeDtypeStruct((16, 16), jnp.float32),
            compiler_params=pltriton.CompilerParams())(a, b)
    assert_as_exact(
        jax.jit(ours), jax.jit(jnp.matmul),
        lambda _s: (np.full((16, 16), np.float32(3.40e38), np.float32),
                    np.eye(16, dtype=np.float32) * np.float32(0.5)),
        "triton kernel_dot keeps IEEE fp32 range above bfloat16.max", seeds=FEWEST_SEEDS)
