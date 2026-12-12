"""Mosaic GPU attention mainloop checks (`attention_mosaic`): Check 1 parity over ordinary draws under
Mosaic's interpreter and compiled on H100/B200, plus derivation, staging, grid, and in-place guard rules."""

import contextlib
import contextvars
import dataclasses
import functools
import gc
import weakref
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS, here
from reference_error import assert_as_exact
from test_attention_template import CASES, ROWS, RUN_CASES, arguments, geometry as core_geometry
from test_attention_triton import (
    BACKWARD_SEEDS,
    HOOKS,
    SCORE_HOOKS,
    floating,
    gate_of,
    gradient_terms,
    hooks_for,
    score_hooks,
)

from dew.nn.kernels import generation, targets, tuning
from dew.nn.kernels.templates import (
    assembled,
    attention as template,
    attention_mosaic,
    attention_mosaic_program,
    attention_route,
    mosaic_sm90,
)
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.kernel

ON_HOPPER = pytest.mark.skipif(here() != "sm90", reason="runs the sm90 mainloop compiled, on an H100")
ON_BLACKWELL = pytest.mark.skipif(here() != "sm100", reason="runs the sm100 mainloop compiled, on a B200")
CALLS = {"full": {}, "causal": {"causal": True}}
SHAPES = {"interpreted": (1, 160, 2, 1), "compiled": (2, 400, 4, 2)}
SEEDS = 8
ALL_HOOKS_SEEDS = 32
BACKWARD_HOOKS = list(SCORE_HOOKS)
FORWARD_HOOKS = {
    **{name: (SCORE_HOOKS[name], False) for name in BACKWARD_HOOKS if name != "custom-vjp"},
    "gate": ((), True),
    "all": (("softcap", "custom", "sinks", "alibi", "temperature", "key", "tile"), True),
}
HOOK_FORMS = {
    "bfloat16": (jnp.bfloat16, False),
    "float16": (jnp.float16, False),
    "bfloat16-natural": (jnp.bfloat16, True),
    "float16-natural": (jnp.float16, True),
}
WGMMA = mosaic_sm90.WGMMA.name
INTERPRETED_ON = {"sm90": WGMMA, "sm80": "mma.sync"}
_INTERPRETED = contextvars.ContextVar("interpreted_on", default="sm90")
FED = {"dkv_family": "wgmma.fed", "dkv_consumers": 2}
BACKWARD_FORMS = ("default", "fused", "fused-pairs", "fused-keys-first", "fused-shared-keys", "accurate")
WGMMA_FORMS = ("fused", "fused-pairs", "fused-keys-first", "fused-shared-keys")
HOOKED_FORMS = ("default", "accurate")
WALKED_CASES = (
    "full", "causal", "causal-window", "documents", "cross-causal-lengths-starts", "block-causal",
    "valid", "widest-window", "runs", "runs-documents-valid",
)
FORM_WIDTHS = {"fused-keys-first": 64, "fused-shared-keys": 128}
HEAD_WIDTHS = ((64, 128), (128, 64), (80, 48), (32, 32), (192, 160))
DROP_RATE = 0.25
STREAMED_HOOKS = {"key-bias": ("key",), "tile-bias": ("tile",), "query-bias": ("query",)}
INTERPRETED_HOOK_SITES = {
    "none": ((1, 2, 1), 8), "alibi": ((1, 2, 1), 128), "key-bias": ((1, 2, 1), 16),
    "custom-vjp": ((1, 2, 1), 8), "softcap": ((1, 2, 1), 8), "sinks": ((1, 4, 2), 16),
    "temperature": ((1, 2, 1), 8), "tile-bias": ((1, 2, 1), 8), "resumed": ((1, 2, 1), 128),
    "softcap-sinks-alibi": ((2, 2, 1), 128), "row-indexed": ((1, 2, 1), 8), "band-bias": ((2, 2, 1), 8),
}
INTERPRETED_FP16_SITES = {"none": ((1, 2, 1), 8), "softcap": ((1, 2, 1), 8), "sinks": ((1, 4, 2), 16)}
UNSEEN = {
    "hopper-class": targets.GpuTarget(
        "sm90", "Unmeasured Hopper-class GPU", shared_limit=180 * 1024, multiprocessors=78,
        clock_hz=1.6e9, memory_bandwidth=2.4e12, host_links={}),
}
WEDGED = attention_mosaic.Tiles(
    block_q=64, block_k=128, stages=2, consumers=2, family="tcgen05.chunks",
    relaunch_k=64, relaunch_consumers=2)


def _backward_form(form: str, generation_name: str | None = None
                   ) -> tuple[bool, attention_mosaic.BackwardTiles | None]:
    """Resolve `form` into `(accurate, pinned_config)` for `generation_name`."""
    family = INTERPRETED_ON[generation_name or _INTERPRETED.get()]
    if family != WGMMA:
        if form in WGMMA_FORMS:
            raise ValueError(f"{form} is an H100's layout's form alone")
        if form in ("default", "accurate", "derived"):
            return form == "accurate", None
        return True, attention_mosaic.BackwardTiles(64, 64, 2, 1, columns=2, family=family, narrow=True)
    if form == "fused":
        return False, attention_mosaic.BackwardTiles(64, 64, 2, 1, fused=True, family=WGMMA)
    if form == "fused-pairs":
        return False, attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family=WGMMA)
    if form == "fused-shared-keys":
        return False, attention_mosaic.BackwardTiles(
            64, 64, 2, 2, fused=True, family=FED["dkv_family"], shared_keys=True)
    if form == "fused-keys-first":
        return False, attention_mosaic.BackwardTiles(128, 64, 2, 1, fused=True, family=WGMMA, **FED)
    if form in ("accurate", "derived"):
        return form == "accurate", None
    columns = 2 if form == "accurate-halves" else 1
    return form != "default", attention_mosaic.BackwardTiles(
        64, 64, 2, 1, columns=columns, family=WGMMA, **FED)


def _form_tiles(generation_name: str | None = None) -> attention_mosaic.Tiles:
    family = INTERPRETED_ON[generation_name or _INTERPRETED.get()]
    return attention_mosaic.Tiles(64, 64, 2, 2 if family == WGMMA else 1, family=family)


def _drawn(shape: tuple[int, int, int, int], dtype, width: int = 128, keys: int | None = None,
           value_width: int | None = None):
    rows, tokens, heads, kv_heads = shape
    keys = tokens if keys is None else keys
    value_width = width if value_width is None else value_width

    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 4)
        dims = ((heads, tokens, width), (kv_heads, keys, width), (kv_heads, keys, value_width),
                (heads, tokens, value_width))
        return tuple(jax.random.normal(stream, (rows, count, heads_, depth), jnp.float32).astype(dtype)
                     for stream, (heads_, count, depth) in zip(streams, dims, strict=True))

    return draw


@pytest.fixture(autouse=True)
def interpreted_on(request):
    generation_name = getattr(request, "param", "sm90")
    token = _INTERPRETED.set(generation_name)
    yield generation_name
    _INTERPRETED.reset(token)


def _device(interpret: bool, target: targets.GpuTarget | None = None):
    return _device_at(interpret, target or _INTERPRETED.get())


def _device_at(interpret: bool, where: targets.GpuTarget | str):
    return generation.assumed(where, interpreted=True) if interpret else contextlib.nullcontext()


def _pinned(forward: attention_mosaic.Tiles | None = None,
            backward: attention_mosaic.BackwardTiles | None = None):
    pins = {attention_mosaic.MosaicForward: forward, attention_mosaic.MosaicBackward: backward}
    return tuning.pinned({op: config for op, config in pins.items() if config is not None})


def _where_name(where: targets.GpuTarget | str) -> str:
    return where.generation if isinstance(where, targets.GpuTarget) else str(where)


def _dropping(shape) -> template.Hooks:
    return template.Hooks(drop=template.Dropout(
        jax.random.bits(jax.random.PRNGKey(7), (2,), jnp.uint32), jnp.arange(shape[0], dtype=jnp.int32),
        jnp.arange(shape[2], dtype=jnp.int32), DROP_RATE))


def _residuals(shape) -> tuple:
    """Zero-initialized training residuals matching `[B, Q, H, D]`."""
    batch, queries, heads, width = shape
    stats = jnp.zeros((batch, heads, queries), jnp.float32)
    return (stats, stats, jnp.zeros((batch, heads, queries), jnp.int32),
            template.Split(jnp.zeros((batch, heads, queries, width), jnp.float32), stats, stats, stats))


def _abstract_residuals(shape) -> tuple:
    return jax.eval_shape(lambda: _residuals(shape))


def _sd(*shape: int, dtype=jnp.bfloat16) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(shape, dtype)


def _bound_backward(q, k, spans, saved=None, *, hooks=None, natural=attention_mosaic.NATURAL,
                    accurate: bool = False, scale=None):
    if saved is None:
        saved = _abstract_residuals(q.shape)
    op, args = attention_mosaic._backward_call(q, k, k, spans, hooks, q, saved, scale=scale,
                                               natural=natural, accurate=accurate)
    return op, op.bind(*args, interpret=False)


def _check_forward_each(call: str, dtype, shape,
                        arms: Sequence[tuple[targets.GpuTarget | str, template.Kept,
                                             attention_mosaic.Tiles | None]], *,
                        natural: bool, interpret: bool, width: int = 128, value_width: int = 128,
                        drop: bool = False, query_scale: float = 1.0, sinks: bool = False,
                        rounds: float | None = None):
    unscaled = _drawn(shape, dtype, width=width, value_width=value_width)

    def draw(seed):
        query, *rest = unscaled(seed)
        return (query * jnp.asarray(query_scale, query.dtype), *rest)

    def setup():
        spans = template.spans(shape[1], shape[1], shape[0], **CALLS[call])
        hooks = _dropping(shape) if drop else None
        if rounds is not None:
            hooks = template.Hooks(rounds=rounds)
        if sinks:
            hooks = template.Hooks(initial=template.sinks(
                jnp.linspace(-1.0, 1.0, shape[2]), shape[0], shape[1], value_width))
        return spans, hooks

    arm_keys = [f"{_where_name(where)}-{training.name.lower()}"
                + ("" if tiles is None else f"-{tiles.block_q}x{tiles.block_k}")
                for where, training, tiles in arms]
    assert len(set(arm_keys)) == len(arm_keys), arm_keys

    def ours(query, key, value, dout):
        del dout
        spans, hooks = setup()
        outputs = {}
        for key_name, (where, training, tiles) in zip(arm_keys, arms, strict=True):
            with _device_at(interpret, where), _pinned(tiles):
                out = attention_mosaic.forward(
                    query, key, value, spans, hooks, natural=natural, residuals=training,
                    interpret=interpret)
            outputs[key_name] = out if training is template.Kept.NONE else out[0]
        return outputs[arm_keys[0]] if len(arms) == 1 else outputs

    def reference(query, key, value, dout):
        del dout
        spans, hooks = setup()
        ref = template.reference(query, key, value, spans, hooks)
        return ref if len(arms) == 1 else dict.fromkeys(arm_keys, ref)

    tag = arms[0][1].name.lower() if len(arms) == 1 else "+".join(arm_keys)
    assert_as_exact(
        jax.jit(ours), jax.jit(reference), draw,
        f"mosaic {tag} forward {call} {jnp.dtype(dtype).name} natural {natural} "
        f"widths {width} {value_width} drop {drop}", seeds=SEEDS)


def _check_forward(call: str, dtype, shape, *, natural: bool, interpret: bool, width: int = 128,
                   value_width: int = 128, tiles: attention_mosaic.Tiles | None = None,
                   training: template.Kept = template.Kept.NONE, target: targets.GpuTarget | None = None,
                   drop: bool = False, query_scale: float = 1.0, sinks: bool = False,
                   rounds: float | None = None):
    where = target or _INTERPRETED.get()
    _check_forward_each(
        call, dtype, shape, ((where, training, tiles),), natural=natural, interpret=interpret, width=width,
        value_width=value_width, drop=drop, query_scale=query_scale, sinks=sinks, rounds=rounds)


def _check_spans_each(label: str, spans: template.KeySpans | Callable[[], template.KeySpans], shape,
                      arms: Sequence[tuple[targets.GpuTarget | str, str]], *,
                      interpret: bool, backward: bool = False, include_forward: bool = False,
                      score: tuple = (), gate: bool = False, dtype=jnp.bfloat16, natural: bool = False,
                      seeds: int | None = None, width: int = 64, param_rows: int | None = None,
                      pins: tuple | None = None, routed: bool = True, keys: int | None = None,
                      precision: str | None = None):
    rows, queries, heads, _ = shape
    make_spans = spans if callable(spans) else (lambda: spans)
    if keys is not None:
        keys_count = keys
    else:
        assert isinstance(spans, template.KeySpans)
        keys_count = spans.keys
    score_mod, kinds, draw_hooks = score_hooks(
        score, queries, keys_count, width, rows=rows if param_rows is None else param_rows, heads=heads)
    draw_operands = _drawn(shape, dtype, width=width, keys=keys_count)

    def draw(seed):
        return *draw_operands(seed), *draw_hooks(seed)

    def hooked(params, initial):
        output = hooks_for(HOOKS["gate" if gate else "none"], queries, width, gate_of(queries, width))
        sides = tuple(Side(value, kind) for value, kind in zip(params, kinds, strict=True))
        return template.Hooks(score=Hook(score_mod, sides), initial=initial, output=output.output)

    arm_keys = [f"{_where_name(where)}-{form}" if backward else _where_name(where) for where, form in arms]
    grouped: dict[targets.GpuTarget | str, list[tuple]] = {}
    for key_name, (where, form) in zip(arm_keys, arms, strict=True):
        gen_name = where if isinstance(where, str) and where in INTERPRETED_ON else _INTERPRETED.get()
        accurate, config = _backward_form(form, gen_name)
        fwd_pin = (pins[0] if pins is not None
                   else (_form_tiles(gen_name) if width == 64 and not (backward and score) else None))
        bwd_pin = pins[1] if pins is not None else config
        grouped.setdefault(where, []).append((key_name, accurate, fwd_pin, bwd_pin))

    def ours(query, key, value, dout, params, initial):
        built_spans, hooks = make_spans(), hooked(params, initial)
        stated = contextlib.nullcontext() if precision is None else jax.default_matmul_precision(precision)
        outputs = {}
        for where, entries in grouped.items():
            with _device_at(interpret, where), stated:
                if not backward:
                    for key_name, _, fwd_pin, bwd_pin in entries:
                        with _pinned(fwd_pin, bwd_pin):
                            outputs[key_name] = attention_mosaic.forward(
                                query, key, value, built_spans, hooks, natural=natural, interpret=interpret)
                else:
                    with _pinned(entries[0][2]):
                        fwd_out = (attention_mosaic.forward(
                            query, key, value, built_spans, hooks, natural=natural, interpret=interpret)
                            if include_forward else None)
                        kept = attention_mosaic.forward(
                            query, key, value, built_spans, hooks, natural=natural,
                            residuals=template.Kept.SPLIT, interpret=interpret)[1:]
                    pulled = attention_route.backward if routed else attention_mosaic.backward
                    for key_name, accurate, fwd_pin, bwd_pin in entries:
                        with _pinned(fwd_pin, bwd_pin):
                            grads = pulled(query, key, value, built_spans, hooks, dout, residuals=kept,
                                           accurate=accurate, interpret=interpret)
                        got = (grads.query, grads.key, grads.value,
                               floating(grads.score_params, params), grads.initial)
                        outputs[key_name] = (fwd_out, *got) if include_forward else got
        return outputs[arm_keys[0]] if len(arms) == 1 else outputs

    def reference_one(query, key, value, dout, params, initial):
        built_spans = make_spans()
        if not backward:
            return template.reference(query, key, value, built_spans, hooked(params, initial))
        out, pull = jax.vjp(
            lambda q, k, v, p, init: template.reference(q, k, v, built_spans, hooked(p, init)),
            query, key, value, params, initial)
        dq, dk, dv, dparams, dinitial = pull(dout)
        got = (dq, dk, dv, floating(dparams, params), dinitial)
        return (out, *got) if include_forward else got

    def hook_reference(query, key, value, dout, params, initial):
        built_spans = make_spans()
        _, pull = jax.vjp(
            lambda p, init: template.reference(query, key, value, built_spans, hooked(p, init)),
            params, initial)
        dparams, dinitial = pull(dout)
        return floating(dparams, params), dinitial

    reference = (reference_one if len(arms) == 1
                 else (lambda *inputs: dict.fromkeys(arm_keys, reference_one(*inputs))))
    form_tag = arms[0][1] if len(arms) == 1 else "+".join(arm_keys)
    name = (f"mosaic {'backward' if backward else 'forward'} {label} {score}{' gate' if gate else ''} "
            f"{jnp.dtype(dtype).name}{f' {form_tag}' if backward else ''}{' natural' if natural else ''}")
    if seeds is None:
        seeds = (BACKWARD_SEEDS.get((score, jnp.dtype(dtype).name), SEEDS) if backward
                 else ALL_HOOKS_SEEDS if len(score) + gate > 1 else SEEDS)
    terms_one = (gradient_terms(make_spans, hooked, score, jax.jit(hook_reference),
                                include_forward=include_forward) if backward else None)
    terms = (None if terms_one is None else terms_one if len(arms) == 1
             else (lambda *inputs: dict.fromkeys(arm_keys, terms_one(*inputs))))
    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, name, seeds=seeds, terms=terms)


def _check_spans(label: str, spans: template.KeySpans | Callable[[], template.KeySpans], shape, *,
                 interpret: bool, backward: bool = False, include_forward: bool = False,
                 form: str = "default", score: tuple = (), gate: bool = False, dtype=jnp.bfloat16,
                 natural: bool = False, seeds: int | None = None, width: int = 64,
                 param_rows: int | None = None, pins: tuple | None = None,
                 target: targets.GpuTarget | None = None, routed: bool = True,
                 keys: int | None = None, precision: str | None = None):
    where = target or _INTERPRETED.get()
    _check_spans_each(
        label, spans, shape, ((where, form),), interpret=interpret, backward=backward,
        include_forward=include_forward, score=score, gate=gate, dtype=dtype, natural=natural, seeds=seeds,
        width=width, param_rows=param_rows, pins=pins, routed=routed, keys=keys, precision=precision)


def _document_spans(case: dict, queries: int, keys: int, rows: int) -> template.KeySpans:
    called = {name: value[:rows] if hasattr(value, "shape") else value
              for name, value in arguments(case).items()}
    return template.spans(queries, keys, rows, **called)


def _check_hooks(hooks: str, dtype, natural: bool, *, interpret: bool,
                 generations: Sequence[str] | None = None):
    case = CASES["causal-documents-window"]
    queries, keys = core_geometry(case)
    score, gate = FORWARD_HOOKS[hooks]
    rows = 1 if interpret and len(score) + gate > 1 else ROWS
    targets_ = generations or (_INTERPRETED.get(),)
    _check_spans_each(
        "causal-documents-window", functools.partial(_document_spans, case, queries, keys, rows),
        (rows, queries, 4, 2), [(gen, "default") for gen in targets_], interpret=interpret, score=score,
        gate=gate, dtype=dtype, natural=natural, keys=keys)


def _check_hooked_backward(hooks: str, *, form: str = "default", interpret: bool, width: int = 64,
                           shared: bool = False, dtype=jnp.bfloat16,
                           arms: Sequence[tuple[str, str]] | None = None):
    case = CASES["causal-documents-window"]
    queries, keys = core_geometry(case)
    sites = INTERPRETED_FP16_SITES if jnp.dtype(dtype) == jnp.float16 else INTERPRETED_HOOK_SITES
    (rows, heads, kv_heads), seeds = sites[hooks] if interpret else ((ROWS, 4, 2), None)
    rows = 2 if shared else rows
    chosen = arms or ((_INTERPRETED.get(), form),)
    _check_spans_each(
        "causal-documents-window", functools.partial(_document_spans, case, queries, keys, rows),
        (rows, queries, heads, kv_heads), chosen, interpret=interpret, backward=True,
        score=SCORE_HOOKS[hooks], seeds=seeds, width=width, param_rows=1 if shared else None,
        dtype=dtype, keys=keys)


def _check_call_form(case: str, *, interpret: bool, backward: bool = False, form: str = "default",
                     arms: Sequence[tuple[str, str]] | None = None, width: int | None = None):
    call = CASES[case] if case in CASES else RUN_CASES[case]
    queries, keys = core_geometry(call)
    heads = (2, 1) if interpret else (4, 2)
    chosen = arms or ((_INTERPRETED.get(), form),)
    resolved_width = width if width is not None else FORM_WIDTHS.get(chosen[0][1], 64)
    _check_spans_each(
        case, lambda: template.spans(queries, keys, ROWS, **arguments(call)),
        (ROWS, queries, *heads), chosen, interpret=interpret, backward=backward, width=resolved_width,
        keys=keys)


def _check_backward_each(call: str, shape,
                         arms: Sequence[tuple[targets.GpuTarget | str,
                                              str | attention_mosaic.BackwardTiles | None]], *,
                         interpret: bool, keys: int | None = None, residuals_from=None,
                         config: attention_mosaic.BackwardTiles | None = None, width: int = 128,
                         value_width: int | None = None, spans: template.KeySpans | None = None,
                         drop: bool = False, kept: template.Kept = template.Kept.SPLIT, dtype=jnp.bfloat16):
    keys = shape[1] if keys is None else keys
    make_spans = ((lambda: template.spans(shape[1], keys, shape[0], **CALLS[call])) if spans is None
                  else (lambda: spans))
    draw = _drawn(shape, dtype, width, keys=keys, value_width=value_width)
    trained = (functools.partial(attention_mosaic.forward, residuals=kept) if residuals_from is None
               else functools.partial(residuals_from, residuals=True))
    arm_keys = [f"{_where_name(where)}-{form}" for where, form in arms]
    grouped: dict[targets.GpuTarget | str, list[tuple]] = {}
    for key_name, (where, form) in zip(arm_keys, arms, strict=True):
        gen_name = where if isinstance(where, str) and where in INTERPRETED_ON else _INTERPRETED.get()
        if isinstance(form, attention_mosaic.BackwardTiles):
            accurate, bwd_pin = False, form
        elif form is None:
            accurate, bwd_pin = False, config
        else:
            accurate, bwd_pin = _backward_form(form, gen_name)
        grouped.setdefault(where, []).append((key_name, accurate, bwd_pin))

    def ours(query, key, value, dout):
        built_spans, hooks = make_spans(), (_dropping(shape) if drop else None)
        outputs = {}
        for where, entries in grouped.items():
            with _device_at(interpret, where):
                out, *kept_rows = trained(query, key, value, built_spans, hooks, interpret=interpret)
                residuals = (template.OutputResiduals(out, *kept_rows[:2])
                             if kept is template.Kept.OUTPUT and residuals_from is None else tuple(kept_rows))
                for key_name, accurate, bwd_pin in entries:
                    with _pinned(backward=bwd_pin):
                        grads = attention_mosaic.backward(
                            query, key, value, built_spans, hooks, dout, residuals=residuals,
                            accurate=accurate, interpret=interpret)
                    outputs[key_name] = (grads.query, grads.key, grads.value)
        return outputs[arm_keys[0]] if len(arms) == 1 else outputs

    def reference_one(query, key, value, dout):
        built_spans, hooks = make_spans(), (_dropping(shape) if drop else None)
        _, pull = jax.vjp(lambda q, k, v: template.reference(q, k, v, built_spans, hooks),
                          query, key, value)
        return pull(dout)

    reference = (reference_one if len(arms) == 1
                 else (lambda *inputs: dict.fromkeys(arm_keys, reference_one(*inputs))))
    terms_one = gradient_terms(make_spans)
    terms = (None if terms_one is None else terms_one if len(arms) == 1
             else (lambda *inputs: dict.fromkeys(arm_keys, terms_one(*inputs))))
    form_tag = arms[0][1] if len(arms) == 1 else "+".join(arm_keys)
    assert_as_exact(
        jax.jit(ours), jax.jit(reference), draw,
        f"mosaic backward {call} {form_tag} {kept.name}", seeds=SEEDS, terms=terms)


def _check_backward(call: str, shape, *, form: str | None, interpret: bool, keys: int | None = None,
                    residuals_from=None, target: targets.GpuTarget | None = None,
                    config: attention_mosaic.BackwardTiles | None = None, width: int = 128,
                    value_width: int | None = None, spans: template.KeySpans | None = None,
                    drop: bool = False, kept: template.Kept = template.Kept.SPLIT, dtype=jnp.bfloat16):
    where = target or _INTERPRETED.get()
    _check_backward_each(
        call, shape, ((where, form),), interpret=interpret, keys=keys, residuals_from=residuals_from,
        config=config, width=width, value_width=value_width, spans=spans, drop=drop, kept=kept, dtype=dtype)


def _forward_call(shape, width: int, value_width: int, residuals: template.Kept, *,
                  keys: int | None = None):
    rows, tokens, heads, kv_heads = shape
    key_len = tokens if keys is None else keys
    spans = template.spans(tokens, key_len, rows, causal=keys is None)
    query = jax.ShapeDtypeStruct((rows, tokens, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, key_len, kv_heads, width), jnp.bfloat16)
    value = jax.ShapeDtypeStruct((rows, key_len, kv_heads, value_width), jnp.bfloat16)
    op = attention_mosaic.MosaicForward(form="causal" if keys is None else "full", keys=key_len,
                                        scale=width ** -0.5)
    return op, op.bind(query, key, value, spans.start, spans.end, None, None, (), (), None,
                       residuals=residuals, interpret=False)


def block_selected(tokens: int, block: int) -> np.ndarray:
    """Block-selected causal runs `[1, tokens, 3, 2]` (own block plus block 0 and midpoint block)."""
    runs = np.zeros((1, tokens, 3, 2), np.int32)
    for query in range(tokens):
        own = query // block
        earlier = sorted({0, own // 2} - {own})
        for slot, chosen in enumerate(earlier):
            runs[0, query, slot] = (chosen * block, (chosen + 1) * block)
        runs[0, query, len(earlier)] = (own * block, query + 1)
    return runs


def _host_primitives(jaxpr) -> list:
    from dew.nn import programs

    found = []
    for eqn in jaxpr.eqns:
        found.append(eqn.primitive)
        for sub in programs.bodies(eqn):
            found.extend(_host_primitives(sub))
    return found


def _unconditional_host_eqns(jaxpr) -> list:
    from dew.nn import programs

    found = []
    for eqn in jaxpr.eqns:
        found.append(eqn)
        if eqn.primitive not in (jax.lax.cond_p, jax.lax.while_p):
            for sub in programs.bodies(eqn):
                found.extend(_unconditional_host_eqns(sub))
    return found


def _grids_of(jaxpr) -> list[tuple[tuple[int, ...], tuple[str, ...]]]:
    from reference_error import equations

    return [(tuple(mesh.grid), tuple(mesh.grid_names))
            for eqn in equations(jaxpr) if eqn.primitive.name == "mpmd_map"
            for mesh in eqn.params.get("meshes", ())
            if getattr(mesh, "grid", None) is not None and len(mesh.grid) == 3]


@INTERPRETS
def test_the_backward_from_the_kept_output_and_fp16_fused_are_on_par_interpreted():
    """Kept.OUTPUT backward across two-launch/fused on sm90+sm80, and fp16 one-launch fused/shared-keys."""
    _check_backward_each(
        "causal", SHAPES["interpreted"], (("sm90", "default"), ("sm90", "fused"), ("sm80", "default")),
        interpret=True, kept=template.Kept.OUTPUT)
    for form in ("fused", "fused-shared-keys"):
        _check_backward(
            "causal", SHAPES["interpreted"], form=form, interpret=True, dtype=jnp.float16,
            width=FORM_WIDTHS.get(form, 64))


@INTERPRETS
def test_a_tpu_cores_forward_and_backward_are_on_par_under_a_score_hooks_parameters_interpreted():
    """Post18 row 16067: v5e MXU forward+backward under key/tile bias and two packed documents."""
    spans = template.spans(160, 160, 1, causal=True)
    documents = template.spans(
        160, 160, 1, causal=True, segment_ids=jnp.repeat(jnp.asarray([[1, 2]], jnp.int32), 80, axis=1))
    v5e = generation.gpu_target("v5e")
    for hooks, called in (("key-bias", spans), ("tile-bias", spans), ("key-bias", documents)):
        _check_spans("causal", called, (1, 160, 2, 1), interpret=True, backward=True, include_forward=True,
                     score=SCORE_HOOKS[hooks], pins=(None, None), target=v5e, routed=False)


@INTERPRETS
@pytest.mark.parametrize("widths", [((64, 128), (32, 32)), ((80, 48), (192, 160))], ids=["pow2", "padded"])
def test_the_backward_is_on_par_at_head_widths_interpreted(widths):
    """Derived backward across asymmetric, minimum, and padded non-power-of-two head widths on sm90+sm80."""
    arms = [(gen, None) for gen in INTERPRETED_ON]
    for width, value_width in widths:
        _check_backward_each("causal", SHAPES["interpreted"], arms, interpret=True, width=width,
                             value_width=value_width)


@INTERPRETS
def test_fast_fused_backward_prescaling_and_sm80_sm120_protocols_interpreted():
    """Prescaled fast fused backward, sm90/sm80 shared-keys & strip-width parity, sm120 single TMA issuer,
    and row 15721 one-slot cp.async refill ordering."""
    from jax._src.pallas.mosaic_gpu import primitives as mgpu_prims
    from reference_error import equations
    from ring_protocol import programs as ring_programs

    spans = template.spans(4096, 4096, 1, causal=True)
    for width, scale, expect_mul, expected_name in (
            (256, None, False, "attention_dkv_shared"),
            (128, None, False, "attention_dkv_fused"),
            (128, 2.0 ** -16, True, "attention_dkv_fused")):
        q = jax.ShapeDtypeStruct((1, 4096, 16, width), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((1, 4096, 4, width), jnp.bfloat16)
        kept = _abstract_residuals(q.shape)
        with generation.assumed("sm90"):
            op, ba = attention_mosaic.bind_backward(
                q, k, k, spans, None, q, residuals=kept, scale=scale, natural=False, accurate=False)
            derived = op.derived(ba, generation.gpu_target())
            assert derived is not None and (width != 256 or (derived.shared_keys and derived.family == WGMMA))
            with _pinned(backward=derived):
                jaxpr = jax.make_jaxpr(
                    lambda q_, k_, v_, do_, r_, s_=scale: attention_mosaic.backward(
                        q_, k_, v_, spans, None, do_, residuals=r_, scale=s_, accurate=False))(
                    q, k, k, q, kept).jaxpr
        kernels = [e for e in equations(jaxpr) if e.primitive.name in ("pallas_call", "core_map", "mpmd_map")]
        assert any(kernel.params.get("name", "").startswith(expected_name) for kernel in kernels)
        bf16_muls = [inner for kernel in kernels for inner in equations(kernel.params)
                     if inner.primitive.name == "mul" and inner.outvars[0].aval.dtype == jnp.bfloat16]
        assert bool(bf16_muls) is expect_mul

    # sm120 single TMA issuer for shared-keys resident K/V loads.
    sm120_shared = attention_mosaic.BackwardTiles(
        32, 64, 2, 2, fused=True, shared_keys=True, family="mma.sync.fed")
    fed_spans = template.spans(128, 128, 1, causal=True)
    fed_q = jax.ShapeDtypeStruct((1, 128, 4, 128), jnp.bfloat16)
    fed_k = jax.ShapeDtypeStruct((1, 128, 2, 128), jnp.bfloat16)
    fed_kept = _abstract_residuals(fed_q.shape)

    def fed_backward(query, key, dout, kept):
        with generation.assumed("sm120"), _pinned(backward=sm120_shared):
            return attention_mosaic.backward(
                query, key, key, fed_spans, None, dout, residuals=kept, accurate=False, interpret=False)

    fed_threads, _ = ring_programs(fed_backward, fed_q, fed_k, fed_q, fed_kept, threads=2)
    issuers: dict[object, set[int]] = {}
    for consumer, events in enumerate(fed_threads):
        for event in events:
            if event.kind == "load" and event.argument is not None:
                issuers.setdefault(event.argument, set()).add(consumer)
    assert issuers and all(len(roles) == 1 for roles in issuers.values()), issuers

    # Row 15721: one-slot sm80 cp.async refill precedes global dQ atomic adds.
    sp256 = template.spans(256, 256, 1, causal=False)
    q256 = jax.ShapeDtypeStruct((1, 256, 4, 256), jnp.bfloat16)
    k256 = jax.ShapeDtypeStruct((1, 256, 2, 256), jnp.bfloat16)
    kept256 = _abstract_residuals(q256.shape)
    sm80_configs = (
        attention_mosaic.BackwardTiles(64, 64, 1, 2, fused=True, shared_keys=True, family="mma.sync"),
        attention_mosaic.BackwardTiles(32, 32, 1, 2, fused=True, family="mma.sync"),
    )
    with generation.assumed("sm80"):
        sm80 = generation.gpu_target()
        for tiles in sm80_configs:
            with _pinned(backward=tiles):
                jaxpr = jax.make_jaxpr(
                    lambda q_, k_, do_, r_: attention_mosaic.backward(
                        q_, k_, k_, sp256, None, do_, residuals=r_, accurate=False, interpret=False))(
                    q256, k256, q256, kept256).jaxpr
            checked = 0
            for loop in equations(jaxpr):
                if loop.primitive not in (jax.lax.scan_p, jax.lax.while_p):
                    continue
                sub = [inner.primitive for inner in equations(loop.params)
                       if inner.primitive in (mgpu_prims.copy_gmem_to_smem_p, mgpu_prims.atomic_store_p)]
                if mgpu_prims.copy_gmem_to_smem_p in sub and mgpu_prims.atomic_store_p in sub:
                    last_copy = len(sub) - 1 - sub[::-1].index(mgpu_prims.copy_gmem_to_smem_p)
                    assert last_copy < sub.index(mgpu_prims.atomic_store_p), (tiles, sub)
                    checked += 1
            assert checked > 0, tiles

    # Interpreted parity for sm90 shared-keys docs, sm120 shared-keys, sm80 one-slot + strip-width.
    with generation.assumed("sm90"):
        sm90 = generation.gpu_target()
    with generation.assumed("sm120"):
        sm120 = generation.gpu_target()
    shared_sm90 = attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, shared_keys=True, family=WGMMA)
    doc_spans = template.spans(64, 64, 1, segment_ids=jnp.where(jnp.arange(64) < 32, 0, 1)[None, :])
    _check_backward("full", (1, 64, 2, 1), form=None, config=shared_sm90, interpret=True, width=128,
                    value_width=128, spans=doc_spans, target=sm90)
    _check_backward_each(
        "causal", (1, 96, 2, 1),
        [(sm120, sm120_shared),
         (sm80, attention_mosaic.BackwardTiles(32, 32, 2, 2, fused=True, family="mma.sync"))],
        interpret=True, width=128, value_width=128)
    _check_backward_each(
        "causal", (1, 128, 2, 2), [(sm80, tiles) for tiles in sm80_configs], interpret=True,
        width=256, value_width=256)
    _check_backward("causal", (1, 128, 2, 2), form=None, config=sm80_configs[0], interpret=True,
                    width=128, value_width=128, dtype=jnp.float16, target=sm80)


@INTERPRETS
def test_accurate_subnormal_and_scaled_walk_witnesses_interpreted():
    """Accurate subnormal-borderline query dK, row 6639 subnormal cotangent tails, keys-first prescale
    flushing witness, and exact 2^64 scaling of `algebra.SCALED_WALK`."""
    with generation.assumed("sm90", interpreted=True):
        # Borderline 2^-126 query under scale 2^-8 retains exact ±2^-124 dK.
        spans64 = template.spans(64, 64, 1, causal=False)
        q_edge = jnp.zeros((1, 64, 1, 64), jnp.bfloat16).at[0, 0, 0, 0].set(jnp.bfloat16(2.0 ** -126))
        k_edge = jnp.zeros((1, 64, 1, 64), jnp.bfloat16)
        signs = jnp.where(jnp.arange(64) % 2 == 0, 1.0, -1.0).astype(jnp.bfloat16)
        v_edge = jnp.zeros((1, 64, 1, 64), jnp.bfloat16).at[0, :, 0, 0].set(signs)
        do_edge = jnp.zeros((1, 64, 1, 64), jnp.bfloat16).at[0, 0, 0, 0].set(jnp.bfloat16(2.0 ** 16))
        kept = attention_mosaic.forward(
            q_edge, k_edge, v_edge, spans64, None, scale=2.0 ** -8, residuals=template.Kept.SPLIT,
            interpret=True)[1:]
        grads = attention_mosaic.backward(
            q_edge, k_edge, v_edge, spans64, None, do_edge, residuals=kept, scale=2.0 ** -8,
            accurate=True, interpret=True)
        expected = np.where(np.arange(64) % 2 == 0, 2.0 ** -124, -(2.0 ** -124)).astype(np.float32)
        np.testing.assert_array_equal(np.asarray(grads.key[0, :, 0, 0], np.float32), expected)

        # Row 6639: subnormal bf16 cotangent tails preserved at 2^-105.
        q_one, one = jnp.zeros((1, 1, 1, 64), jnp.bfloat16), template.spans(1, 4, 1)
        k_one = jnp.zeros((1, 4, 1, 64), jnp.bfloat16).at[0, :2, 0, 0].set(jnp.asarray([2.0**30, -2.0**30]))
        v_one = jnp.zeros_like(k_one).at[0, :3, 0, :2].set(
            jnp.asarray([[2.0**-110, 2.0**-110], [2.0**-110, 0], [-2.0**-109, -2.0**-110]]))
        do_one = jnp.zeros_like(q_one).at[0, 0, 0, :2].set(jnp.asarray([1, 2.0**-23]))
        kept_one = attention_mosaic.forward(
            q_one, k_one, v_one, one, None, scale=1.0, natural=True, residuals=template.Kept.SPLIT,
            interpret=True)[1:]
        tails = attention_mosaic.backward(
            q_one, k_one, v_one, one, None, do_one, residuals=kept_one, scale=1.0, natural=True,
            accurate=True, interpret=True)
        assert float(tails.query[0, 0, 0, 0]) == 2.0**-105

    # Keys-first prescale flushing witness on sm90+sm80 in both forms.
    tokens, width, scale = 64, 64, 2.0 ** -10
    q_big = jnp.full((1, tokens, 1, width), 2.0 ** 126, jnp.bfloat16)
    k_small = jnp.broadcast_to(
        jnp.where((jnp.arange(tokens) % 2 == 0)[None, :, None, None], 2.0 ** -126, 2.0 ** -125),
        (1, tokens, 1, width)).astype(jnp.bfloat16)
    spans_k = template.spans(tokens, tokens, 1)

    def draw_flush(seed):
        rng = np.random.default_rng(seed)
        return q_big, k_small, *(jnp.asarray(rng.standard_normal((1, tokens, 1, width)), jnp.bfloat16)
                                 for _ in range(2))

    arm_keys = [f"{gen}-{form}" for gen in INTERPRETED_ON for form in HOOKED_FORMS]

    def ours_flush(query, key, value, dout):
        outputs = {}
        for gen in INTERPRETED_ON:
            fwd_tiles = _form_tiles(gen)
            with generation.assumed(gen, interpreted=True), _pinned(fwd_tiles):
                kept_f = attention_mosaic.forward(
                    query, key, value, spans_k, scale=scale, residuals=template.Kept.SPLIT,
                    interpret=True)[1:]
                for form in HOOKED_FORMS:
                    accurate, cfg = _backward_form(form, gen)
                    with _pinned(fwd_tiles, cfg):
                        g = attention_mosaic.backward(
                            query, key, value, spans_k, None, dout, residuals=kept_f, scale=scale,
                            accurate=accurate, interpret=True)
                    outputs[f"{gen}-{form}"] = (g.query, g.key, g.value)
        return outputs

    def ref_flush(query, key, value, dout):
        _, pull = jax.vjp(lambda q, k, v: template.reference(q, k, v, spans_k, scale=scale),
                          query, key, value)
        return dict.fromkeys(arm_keys, pull(dout))

    assert_as_exact(jax.jit(ours_flush), jax.jit(ref_flush), draw_flush,
                    "keys-first backward over keys the power would flush", seeds=SEEDS)

    # Exact 2^64 scaling of `algebra.SCALED_WALK` over both keys and resumed start.
    spans512 = template.spans(64, 512, 1)
    streams = jax.random.split(jax.random.key(1), 3)
    q_s, k_s, base_v = (jax.random.normal(stream, (1, count, 2, 64), jnp.float32)
                        for stream, count in zip(streams, (64, 512, 512), strict=True))
    q_s = q_s.at[:, :, 0].set(0.0).at[:, :, 0, 0].set(16.0).astype(jnp.bfloat16)
    k_s = k_s.at[:, :, 0].set(0.0).at[:, :, 0, 0].set(-36.0)
    k_s = k_s.at[:, 0, 0, 0].set(64.0).at[:, 1, 0, 0].set(20.75).astype(jnp.bfloat16)
    base_v = base_v.at[:, :, 0].set(0.0)
    m_start = jnp.zeros((1, 2, 64)).at[:, 0].set(128.0 - 120 * np.log(2.0))
    tiles = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA)
    for held in ("keys", "start"):
        value_s = (base_v.at[:, 1, 0].set(3e38) if held == "keys" else base_v).astype(jnp.bfloat16)
        acc_s = jnp.zeros((1, 2, 64, 64)).at[:, 0].set(2.0 ** 127 if held == "start" else 0.0)

        def trained(factor, *, val_in=value_s, start_acc=acc_s):
            hooks = template.Hooks(initial=template.Initial(m_start, jnp.ones((1, 2, 64)),
                                                            start_acc * factor))
            with _device(interpret=True), _pinned(tiles):
                out = attention_mosaic.forward(q_s, k_s, val_in * jnp.bfloat16(factor), spans512, hooks,
                                               residuals=template.Kept.SPLIT, interpret=True)[0]
            return np.asarray(out[:, :, 0], np.float32)

        np.testing.assert_array_equal(trained(1.0), trained(2.0 ** -64) * np.float32(2.0 ** 64))


@INTERPRETS
def test_dropout_forward_and_backward_are_on_par_interpreted():
    """Dropout forward (including walked-depth 80-key tile, bf16+fp16) and backward across forms."""
    fwd_arms = [
        *((gen, kept, None) for gen in INTERPRETED_ON for kept in (template.Kept.NONE, template.Kept.SPLIT)),
        ("sm90", template.Kept.NONE, attention_mosaic.Tiles(64, 80, 2, 2, family=WGMMA)),
    ]
    _check_forward_each("causal", jnp.bfloat16, SHAPES["interpreted"], fwd_arms, natural=False,
                        interpret=True, drop=True)
    _check_forward_each("causal", jnp.float16, SHAPES["interpreted"], fwd_arms[:4], natural=False,
                        interpret=True, drop=True)
    _check_forward_each("full", jnp.bfloat16, SHAPES["interpreted"], fwd_arms[:2], natural=False,
                        interpret=True, drop=True)
    _check_backward_each(
        "causal", SHAPES["interpreted"],
        (("sm90", "default"), ("sm90", "accurate"), ("sm90", "fused"),
         ("sm80", "default"), ("sm80", "accurate")),
        interpret=True, drop=True, dtype=jnp.bfloat16)
    _check_backward_each(
        "causal", SHAPES["interpreted"], (("sm90", "derived"), ("sm80", "derived")),
        interpret=True, drop=True, dtype=jnp.float16)
    _check_backward_each(
        "full", SHAPES["interpreted"], [(gen, "default") for gen in INTERPRETED_ON],
        interpret=True, drop=True)


@INTERPRETS
@pytest.mark.parametrize(("dtype", "natural"), [HOOK_FORMS[form] for form in ("bfloat16", "float16-natural")],
                         ids=["bfloat16", "float16-natural"])
def test_the_forward_is_on_par_under_every_hook_interpreted(dtype, natural):
    """Forward under every hook kind (`all`, `gate`, `resumed`, `row-indexed`, `band-bias`) on sm90+sm80."""
    for hooks in ("all", "gate", "resumed", "row-indexed", "band-bias"):
        _check_hooks(hooks, dtype, natural, interpret=True, generations=tuple(INTERPRETED_ON))


_SPAN_MECHANISMS = (
    "causal-window", "documents", "cross-causal-lengths-starts", "block-causal",
    "valid", "widest-window", "runs-documents-valid",
)
_SPAN_ARMS = (("sm90", "default"), ("sm90", "fused"), ("sm90", "accurate"), ("sm80", "default"))


@INTERPRETS
@pytest.mark.parametrize(
    "cases", [_SPAN_MECHANISMS[:4], _SPAN_MECHANISMS[4:]], ids=["window-block", "valid-runs"])
def test_the_backward_is_on_par_over_every_call_form_interpreted(cases):
    """Backward over every distinct span/mask mechanism on sm90+sm80 sharing forward residuals and truth."""
    for case in cases:
        _check_call_form(case, interpret=True, backward=True, arms=_SPAN_ARMS, width=64)


@INTERPRETS
def test_the_backward_is_on_par_interpreted():
    """Every backward schedule (`default`, `accurate`, `fused`, `fused-pairs`, `fused-shared-keys`,
    `fused-keys-first`, `dkv_consumers=2`) on causal+full plus runs forward+backward."""
    arms128 = (("sm90", "default"), ("sm90", "accurate"), ("sm90", "fused"),
               ("sm90", "fused-pairs"), ("sm90", "fused-shared-keys"),
               ("sm80", "default"), ("sm80", "accurate"))
    for call in CALLS:
        _check_backward_each(call, SHAPES["interpreted"], arms128, interpret=True, width=128)
    _check_backward_each("causal", SHAPES["interpreted"], (("sm90", "fused-keys-first"),),
                         interpret=True, width=64)
    # Multi-consumer dK/dV over partial key block (192 keys).
    cfg = attention_mosaic.BackwardTiles(64, 64, 2, 1, dkv_family=WGMMA, dkv_consumers=2, family=WGMMA)
    _check_backward("full", (1, 192, 2, 1), form=None, config=cfg, interpret=True, width=64)
    # Representative runs forward + backward covering multi-interval runs envelope.
    _check_call_form("runs-causal", interpret=True, backward=False,
                     arms=tuple((gen, "default") for gen in INTERPRETED_ON), width=64)
    _check_call_form("runs-causal", interpret=True, backward=True,
                     arms=(("sm90", "default"), ("sm90", "fused-pairs"), ("sm90", "accurate")), width=64)


@INTERPRETS
def test_sparse_fp8_tcgen05_fp32_parts_and_relaunch_interpreted():
    """Block-selected causal calls, FP8 block-mask prefill, tcgen05.chunks (64+256), fp32 bf16-parts
    forward, 256-wide relaunch with/without sinks, and unseen Hopper-class target."""
    from dew.nn.kv_cache import dequantize, quantize

    # Block-selected causal forward+backward on sm90+sm80.
    sp512 = template.spans(512, 512, 1, causal=True, runs=jnp.asarray(block_selected(512, 64)))
    _check_spans_each("block-selected", sp512, (1, 512, 2, 1),
                      (("sm90", "default"), ("sm90", "fused"), ("sm80", "default")),
                      interpret=True, backward=True, width=64)

    # FP8 block-mask sparse prefill.
    def draw_fp8(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        q = jax.random.normal(streams[0], (1, 512, 4, 64), jnp.bfloat16)
        k, v = (jax.random.normal(s, (1, 512, 2, 64), jnp.bfloat16) for s in streams[1:])
        return q, *quantize(k, "float8_e4m3fn"), *quantize(v, "float8_e4m3fn")

    def ours_fp8(q, k_codes, k_scale, v_codes, v_scale):
        scales = tuple(jnp.swapaxes(s, 1, 2) for s in (k_scale, v_scale))
        with generation.assumed("sm90"):
            return attention_mosaic.forward(q, k_codes, v_codes, sp512, None, scales=scales, interpret=True)

    def ref_fp8(q, k_codes, k_scale, v_codes, v_scale):
        return template.reference(q, dequantize(k_codes, k_scale, q.dtype),
                                  dequantize(v_codes, v_scale, q.dtype), sp512)

    assert_as_exact(jax.jit(ours_fp8), jax.jit(ref_fp8), draw_fp8,
                    "mosaic block-mask prefill fp8 keys and values", seeds=SEEDS)

    # tcgen05.chunks forward + training forward (64 and 256 wide).
    sm100 = generation.gpu_target("sm100")
    for width, modes in ((64, (template.Kept.NONE, template.Kept.SPLIT)), (256, (template.Kept.SPLIT,))):
        arms = [(sm100, mode, attention_mosaic.Tiles(
            64, 64, 2, 3 if mode == template.Kept.NONE else 2, family="tcgen05.chunks")) for mode in modes]
        _check_forward_each("causal", jnp.bfloat16, (1, 192, 2, 1), arms, natural=False, interpret=True,
                            width=width, value_width=width)

    # fp32 bf16-parts forward under default precision (plain + softcap).
    sp128 = template.spans(128, 128, 1, causal=True)
    for score in ((), ("softcap",)):
        _check_spans("causal fp32 parts", sp128, (1, 128, 2, 1), interpret=True, score=score,
                     dtype=jnp.float32, precision="default")

    # 256-wide training relaunch past FOLD_REACH (with and without sinks) on sm90+sm80.
    split_arms = [(gen, template.Kept.SPLIT, None) for gen in INTERPRETED_ON]
    for sinks in (False, True):
        _check_forward_each("causal", jnp.bfloat16, SHAPES["interpreted"], split_arms, natural=False,
                            interpret=True, width=256, value_width=256, query_scale=2.0 ** 16, sinks=sinks)

    # Unseen Hopper-class target derives legal tiles and passes forward+backward.
    unseen = UNSEEN["hopper-class"]
    with generation.assumed(unseen):
        op, ba = _forward_call(SHAPES["interpreted"], 128, 128, residuals=template.Kept.SPLIT)
        picked = op.derived(ba, unseen)
        assert picked is not None and op.legal(ba, picked, unseen)
    _check_forward_each("causal", jnp.bfloat16, SHAPES["interpreted"],
                        ((unseen, template.Kept.NONE, None), (unseen, template.Kept.SPLIT, None)),
                        natural=False, interpret=True)
    _check_backward("causal", SHAPES["interpreted"], form=None, interpret=True, target=unseen)


@INTERPRETS
@pytest.mark.parametrize("hooks_batch", [("custom-vjp", "temperature", "row-indexed"),
                                         ("band-bias", "key-bias", "tile-bias")],
                         ids=["custom-row", "band-stream"])
def test_the_backward_is_on_par_under_every_score_hook_interpreted(hooks_batch):
    """Hooked backward across distinct hook kinds (`sm90` default+accurate, `sm80` default)."""
    arms = (("sm90", "default"), ("sm90", "accurate"), ("sm80", "default"))
    for hooks in hooks_batch:
        _check_hooked_backward(hooks, interpret=True, arms=arms)


@INTERPRETS
def test_streamed_shared_fused_and_fp16_hooked_backward_interpreted():
    """Producer-streamed hooks (`STREAMED_HOOKS`), shared batch parameters, one-launch hooked backward
    (`softcap`, `sinks`), and fp16 hooked backward (`softcap`, `sinks`)."""
    spans256 = template.spans(256, 256, 1, causal=True)
    stream_pins = (attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA),
                   attention_mosaic.BackwardTiles(64, 64, 2, 1, family=WGMMA, dkv_family=WGMMA))
    for hooks in STREAMED_HOOKS:
        _check_spans("causal", spans256, (1, 256, 2, 1), interpret=True, backward=True,
                     score=STREAMED_HOOKS[hooks], pins=stream_pins)
    shared_arms = [(gen, "default") for gen in INTERPRETED_ON]
    for hooks in ("key-bias", "tile-bias"):
        _check_hooked_backward(hooks, interpret=True, shared=True, arms=shared_arms)
    for hooks, form in (("softcap", "fused"), ("softcap", "fused-shared-keys"), ("sinks", "fused")):
        _check_hooked_backward(hooks, arms=(("sm90", form),), interpret=True,
                               width=FORM_WIDTHS.get(form, 64))
    fp16_arms = (("sm90", "default"), ("sm90", "accurate"), ("sm80", "default"))
    for hooks in ("softcap", "sinks"):
        _check_hooked_backward(hooks, interpret=True, dtype=jnp.float16, arms=fp16_arms)


SHARDED_HOOK_PARAMS = [
    ("softcap-sinks-alibi", "softcap-sinks-alibi",
     (("sm90", "default"), ("sm90", "accurate"), ("sm80", "default"), ("sm80", "accurate"))),
    ("resumed-shared", "resumed", (("sm90", "default"), ("sm90", "accurate"), ("sm80", "accurate"))),
    ("resumed-sm80-default", "resumed", (("sm80", "default"),)),
]


@INTERPRETS
@pytest.mark.parametrize(("hooks", "arms"), [(h, arms) for _, h, arms in SHARDED_HOOK_PARAMS],
                         ids=[label for label, _, _ in SHARDED_HOOK_PARAMS])
@pytest.mark.check1_shards(seeds=128, per_task=16)
def test_the_backward_is_on_par_under_a_hook_of_one_value_a_draw_interpreted(hooks, arms):
    """Sharded 128-seed hooked backward (`softcap-sinks-alibi` and `resumed`, isolating `sm80` default)."""
    _check_hooked_backward(hooks, interpret=True, arms=arms)


@COMPILES_ON_CPU
def test_a_run_refuses_a_kernel_whose_warpgroup_products_ptxas_serialized_as_a_spilling_one():
    """Serialized warpgroup MMAs (C7512) without spills are refused by `report.kept`."""
    import kernel_compile
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import report

    mesh = kernel_compile._device("sm90")
    spans = template.spans(512, 512, 1, causal=True)
    shape = jax.ShapeDtypeStruct(
        (1, 512, 2, 128), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec()))
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, "sm90")):
        first = jax.jit(lambda q, k, v: attention_mosaic.forward(q, k, v, spans, None)).trace(
            shape, shape, shape).lower()
    calls = [c for c in kernel_calls(first, unrun=True) if c.kind == "mosaic_gpu" and c.launched]
    assert calls
    note = (assembled.AssemblerNote("C7512", "wgmma.mma_async instructions are serialized"),)
    noted = [assembled.Binary(assembled.kernel_of(c.name)[0], c.launch, 168, 0, kind="mosaic_gpu",
                              caller=c.caller, notes=note) for c in calls]
    with generation.assumed("sm90"), report.refusals():
        report.kept(first, relower=lambda: first, read=lambda executable: noted)
        misses = report.misses()
    assert misses and all(miss.serialized == ("C7512",) and not miss.spilled for miss in misses), misses


def _check_hopper_staging_and_walked_depth():
    from dew.nn.kernels.lowered import kernel_calls

    with generation.assumed("sm90"):
        target = generation.gpu_target()
        for width, value_width in ((128, 64), (128, 128), (128, 256), (256, 256)):
            for kept in (template.Kept.NONE, template.Kept.SPLIT):
                op, ba = _forward_call((2, 4096, 32, 8), width, value_width, kept)
                derived = op.derived(ba, target)
                assert derived is not None and op.legal(ba, derived, target)
                assert op.staged_bytes(ba, derived, target) <= targets.shared_budget(target)

        op, ba = _forward_call((2, 4096, 32, 8), 256, 256, template.Kept.SPLIT)
        derived = op.derived(ba, target)
        assert derived is not None and 32 in {n.block_k for n in op.neighbours(ba, derived)}
        unnamed = dataclasses.replace(derived, relaunch_k=None, relaunch_consumers=None,
                                      relaunch_columns=None)
        assert op.completed(ba, unnamed) == derived
        for named in ({"relaunch_k": 64}, {"relaunch_columns": 64}):
            pinned = dataclasses.replace(unnamed, **named)
            assert op.completed(ba, pinned) == pinned
        wgmma = attention_mosaic_program.bundle_of(derived, jnp.bfloat16, target=target)
        op80, ba80 = _forward_call((1, 128, 2, 1), 64, 64, template.Kept.NONE, keys=80)
        assert 80 in {cfg.block_k for cfg in op80.offered(ba80, wgmma, target)}
        done80 = op80.completed(ba80, attention_mosaic.Tiles(64, 80, 2, 2, family=WGMMA))
        assert (isinstance(done80, attention_mosaic.Tiles) and done80.relaunch_k
                and 80 % done80.relaunch_k == 0)
        for key_len in (48, 80, 176):
            op_k, ba_k = _forward_call((1, 128, 2, 1), 128, 128, template.Kept.SPLIT, keys=key_len)
            picked = op_k.derived(ba_k, target)
            assert (picked is not None and picked.family == WGMMA and picked.relaunch_k is not None
                    and picked.block_k % picked.relaunch_k == 0)
            assert any(key_len % tile.block_k == 0 for tile in op_k.streamings(ba_k, picked, target))
            if key_len == 48:
                assert 48 in {cfg.block_k for cfg in op_k.offered(ba_k, wgmma, target)}
                done = op_k.completed(ba_k, attention_mosaic.Tiles(64, 48, 2, 2, family=WGMMA))
                assert (isinstance(done, attention_mosaic.Tiles) and done.relaunch_k
                        and 48 % done.relaunch_k == 0)

        q32 = jnp.zeros((1, 128, 2, 64), jnp.float32)
        sp128 = template.spans(128, 128, 1, causal=True)
        family = attention_mosaic_program.bundle("sm90", jnp.float32)
        op32, args32 = attention_mosaic._forward_call(q32, q32, q32, sp128, None, scale=None, natural=False)
        ba32 = op32.bind(*args32, residuals=template.Kept.NONE, interpret=False)
        assert op32.parts > 1
        with jax.default_matmul_precision("default"):
            assert op32.refusal(ba32, family) is None
        with jax.default_matmul_precision("highest"):
            refused = op32.refusal(ba32, family)
        assert refused is not None and refused.code == "dtype"

        capped = template.Hooks(score=Hook(template.Capped(30.0)))
        sp256 = template.spans(256, 256, 1, causal=True)
        op_s = jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.bfloat16)

        def layer_kernels(layers: int) -> int:
            def run(q, k, v, do):
                grads = []
                for layer in range(layers):
                    scaled = q * (layer + 1)
                    kept = attention_mosaic.forward(
                        scaled, k, v, sp256, capped, residuals=template.Kept.SPLIT)
                    grads.append(attention_mosaic.backward(scaled, k, v, sp256, capped, do,
                                                           residuals=kept[1:]).query)
                return grads

            prog = jax.jit(run).trace(*[op_s] * 4).lower(lowering_platforms=("cuda",))
            return len([c for c in kernel_calls(prog, unrun=True) if c.kind == "mosaic_gpu"])

        one = layer_kernels(1)
        assert one > 0 and layer_kernels(2) == one


def test_derivation_staging_scaled_and_walked_depth_contracts():
    """Hopper staging budget, scaled-forward derivation parity, fp32 parts precision refusal,
    `tuning.lowered_once`/`prepared` reuse, reference contraction pruning, and walked-depth extents."""
    from reference_error import equations

    _check_hopper_staging_and_walked_depth()

    for gen, width, hooks, queries in (
            ("sm90", 64, ("softcap",), 512), ("sm90", 128, ("alibi",), 512), ("sm100", 128, (), 512),
            ("sm80", 128, ("softcap",), 512), ("sm120", 128, (), 48), ("sm86", 64, (), 33)):
        sp = template.spans(queries, queries, 1, causal=True)
        score_mod, kinds, draw = score_hooks(hooks, queries, queries, width, rows=1, heads=4)
        params, initial = draw(0)
        hooked = template.Hooks(score=Hook(score_mod, tuple(map(Side, params, kinds))), initial=initial)
        with generation.assumed(gen):
            devices = generation.gpu_target()
            for dtype in (jnp.float32, jnp.bfloat16):
                arrays = [jnp.zeros((1, queries, h, width), dtype) for h in (4, 2, 2)]
                op_c, args_c = attention_mosaic._forward_call(
                    *arrays, sp, hooked, scale=None, natural=attention_mosaic.NATURAL)
                scaled_op = dataclasses.replace(op_c, scaled=True)
                for kept in (template.Kept.NONE, template.Kept.SPLIT):
                    if op_c.derived(op_c.bind(*args_c, residuals=kept, interpret=False), devices) is None:
                        continue
                    ba_s = scaled_op.bind(*args_c, residuals=kept, interpret=False)
                    cfg = scaled_op.derived(ba_s, devices)
                    assert cfg is not None and scaled_op.legal(ba_s, cfg, devices)

    q_ref = jax.ShapeDtypeStruct((1, 32, 2, 32), jnp.float32)
    sp32 = template.spans(32, 32, 1, causal=True)
    fwd_sc = [e for e in equations(jax.make_jaxpr(lambda x, y, z: template.reference(x, y, z, sp32))(
        q_ref, q_ref, q_ref).jaxpr) if e.primitive.name == "scaled_contraction"]
    assert not fwd_sc
    bwd_sc = [e for e in equations(jax.make_jaxpr(
        lambda x, y, z, do: jax.vjp(lambda a, b, c: template.reference(a, b, c, sp32), x, y, z)[1](do))(
        q_ref, q_ref, q_ref, q_ref).jaxpr) if e.primitive.name == "scaled_contraction"]
    assert bwd_sc and all(len(e.params["form"].divisor) <= 1 and len(e.params["form"].terms) <= 3
                          for e in bwd_sc)


def _check_mixed_width_and_into_raw_scaled_guards():
    from dew.nn.kernels.templates import attention_mosaic_forward as mosaic_forward, report

    sm90 = targets.TARGETS["sm90"]
    big_sp = template.spans(4096, 4096, 2, causal=False)
    big_q = jax.ShapeDtypeStruct((2, 4096, 16, 64), jnp.bfloat16)
    big_k = jax.ShapeDtypeStruct((2, 4096, 4, 64), jnp.bfloat16)
    big_v = jax.ShapeDtypeStruct((2, 4096, 4, 128), jnp.bfloat16)
    big_g = jax.ShapeDtypeStruct((2, 4096, 16, 128), jnp.bfloat16)
    uniform = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=64)
    main_mixed = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=48)
    relaunch_mixed = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=64, relaunch_columns=48)

    def traced_prims(tiles, *, bounded: bool):
        with generation.assumed("sm90"), _pinned(tiles):
            return _host_primitives(jax.make_jaxpr(
                lambda q, k, v, g: attention_mosaic.forward(
                    q, k, v, big_sp, template.Hooks(output=Hook(
                        lambda o, gg: o * jax.nn.sigmoid(gg), (Side(g, template.Kind.OUTPUT),))),
                    residuals=template.Kept.OUTPUT, bounded=bounded))(big_q, big_k, big_v, big_g).jaxpr)

    assert jax.lax.cond_p not in traced_prims(uniform, bounded=False)
    assert jax.lax.while_p not in traced_prims(uniform, bounded=True)
    for tiles in (main_mixed, relaunch_mixed):
        assert jax.lax.cond_p in traced_prims(tiles, bounded=False)
        assert jax.lax.while_p in traced_prims(tiles, bounded=True)

    q130 = jax.ShapeDtypeStruct((1, 130, 4, 128), jnp.bfloat16)
    k128 = jax.ShapeDtypeStruct((1, 128, 4, 128), jnp.bfloat16)
    sp130 = template.spans(130, 128, 1, causal=False)
    active = jax.ShapeDtypeStruct((1,), jnp.int32)
    op_sc, args_sc = attention_mosaic._forward_call(
        q130, k128, k128, sp130, template.Hooks(), scale=None, natural=attention_mosaic.NATURAL, scaled=True)
    bad_ba = op_sc.bind(*args_sc, residuals=template.Kept.NONE, interpret=False,
                        into_raw=(jax.ShapeDtypeStruct((1, 64, 4, 128), jnp.bfloat16),), active=active)
    raw192 = (jax.ShapeDtypeStruct((1, 192, 4, 128), jnp.bfloat16),)
    ba192 = op_sc.bind(*args_sc, residuals=template.Kept.NONE, interpret=False,
                       into_raw=raw192, active=active)
    c1 = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA)
    c2 = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA)
    with generation.assumed("sm90"):
        assert not op_sc.legal(bad_ba, c1, sm90) and op_sc.derived(bad_ba, sm90) is None
        assert op_sc.legal(ba192, c1, sm90) and not op_sc.legal(ba192, c2, sm90)
        assert not op_sc.legal(ba192, main_mixed, sm90) and not op_sc.legal(ba192, relaunch_mixed, sm90)
        offered = []
        with report.refusals():
            while (cfg := op_sc.remaining(ba192)) is not None and len(offered) < 3:
                assert mosaic_forward.scales_into(
                    op_sc, cfg, q130, k128, k128, sp130, template.Hooks(), None, raw192,
                    rows=False, target=sm90)
                offered.append(cfg)
                report.refuse_launch(op_sc, ba192, cfg, {"attention_forward"})
        assert offered
        scaled_ba = op_sc.bind(*args_sc, residuals=template.Kept.NONE, interpret=False)
        exact_cfg = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=64)
        with tuning.pinned({tuning._launch_key(op_sc.keyed(scaled_ba)): exact_cfg}), tuning.seen() as seen:
            jax.eval_shape(lambda q_, k_: attention_mosaic.forward(
                q_, k_, k_, sp130, template.Hooks(), interpret=False), q130, k128)
        scaled_seen = [e.config for e in seen
                       if isinstance(e.op, attention_mosaic.MosaicForward) and e.op.scaled]
        assert scaled_seen and all(isinstance(c, attention_mosaic.Tiles)
                                   and op_sc.tuning_config(c.main_walk()) == exact_cfg for c in scaled_seen)


@INTERPRETS
def test_lowered_once_holds_no_call_arrays_and_in_place_scaled_guards_interpreted():
    """Rows 2440/2808/15740/15938: `lowered_once` drops call arrays, in-place scaled guard emits no host
    sync `cond`, declines mixed-width/incompatible raw storage, and matches ordinary & extreme values."""
    shape = SHAPES["interpreted"]
    sp_gc = template.spans(shape[1], shape[1], shape[0], causal=True)
    for gen in INTERPRETED_ON:
        q, k, v, _ = _drawn(shape, jnp.bfloat16)(0)
        hooks = template.Hooks(initial=template.sinks(jnp.linspace(-1.0, 1.0, shape[2]), shape[0],
                                                      shape[1], 128))
        refs = [weakref.ref(a) for a in (q, k, v, hooks.initial.m, hooks.initial.acc)]
        with _device_at(interpret=True, where=gen):
            jax.block_until_ready(attention_mosaic.forward(q, k, v, sp_gc, hooks, interpret=True))
        del q, k, v, hooks
        gc.collect()
        assert all(ref() is None for ref in refs), gen

    for gen, shp, kept, window, gated in (
            ("sm90", (1, 4096, 16, 4, 256), template.Kept.OUTPUT, 256, True),
            ("sm90", (2, 4096, 16, 4, 128), template.Kept.NONE, None, False),
            ("sm90", (1, 512, 2, 1, 64), template.Kept.OUTPUT, None, False),
            ("sm80", (2, 4096, 16, 4, 128), template.Kept.OUTPUT, None, True)):
        b, t, h, kv, d = shp
        sp = template.spans(t, t, b, causal=window is None, sliding_window=window)
        q_a = jax.ShapeDtypeStruct((b, t, h, d), jnp.bfloat16)
        k_a = jax.ShapeDtypeStruct((b, t, kv, d), jnp.bfloat16)
        with generation.assumed(gen):
            tgt = generation.gpu_target()
            assert not attention_mosaic.streams(q_a, tgt)
            traced = jax.make_jaxpr(lambda q, k, v, g, sp_=sp, r_=kept, gt=gated: attention_mosaic.forward(
                q, k, v, sp_, template.Hooks(output=Hook(lambda o, gg: o * jax.nn.sigmoid(gg),
                                                         (Side(g, template.Kind.OUTPUT),))) if gt else None,
                residuals=r_))(q_a, k_a, k_a, q_a)
            in_place = tgt.launch_seconds is not None and t >= 4096
        prims = _host_primitives(traced.jaxpr)
        assert jax.lax.cond_p not in prims and (jax.lax.while_p not in prims) == in_place
        assert not [e for e in _unconditional_host_eqns(traced.jaxpr)
                    if e.primitive is jax.lax.select_n_p
                    and getattr(e.outvars[0].aval, "size", 0) >= b * t * h * d]

    _check_mixed_width_and_into_raw_scaled_guards()


@INTERPRETS
def test_in_place_and_mixed_width_scaled_forward_values_interpreted():
    """Row 15740: in-place uniform (`Kept.NONE` and gated `Kept.OUTPUT`) and out-of-place mixed-width scaled
    launches leave ordinary outputs untouched and match direct scaled / 2^64-rescaled outputs on extremes."""
    c1 = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA)
    uniform = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=64)
    main_mixed = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=48)
    for kept, d_v, tiles, gated in (
            (template.Kept.NONE, 64, c1, False),
            (template.Kept.OUTPUT, 128, uniform, True),
            (template.Kept.OUTPUT, 128, main_mixed, True)):
        sp_in = template.spans(64, 128 if tiles is not main_mixed else 64, 1, causal=False)
        d_k = 64 if tiles is main_mixed else d_v
        streams = jax.random.split(jax.random.key(7), 4)
        q_o = jax.random.normal(streams[0], (1, 64, 2, d_k), jnp.float32).astype(jnp.bfloat16)
        k_o = jax.random.normal(streams[1], (1, sp_in.keys, 2, d_k), jnp.float32).astype(jnp.bfloat16)
        v_o = jax.random.normal(streams[2], (1, sp_in.keys, 2, d_v), jnp.float32).astype(jnp.bfloat16)
        g_o = jax.random.normal(streams[3], (1, 64, 2, d_v), jnp.float32).astype(jnp.bfloat16)
        hooks = (template.Hooks(output=Hook(lambda o, gg: o * jax.nn.sigmoid(gg),
                                            (Side(g_o, template.Kind.OUTPUT),))) if gated else None)
        with _device(interpret=True), _pinned(tiles):
            ordinary = attention_mosaic.forward(q_o, k_o, v_o, sp_in, hooks, residuals=kept, interpret=True)
            unscaled = attention_mosaic.forward(q_o, k_o, v_o, sp_in, hooks, residuals=kept,
                                                interpret=True, bounded=True)
        np.testing.assert_array_equal(
            np.asarray(ordinary[0] if kept is template.Kept.OUTPUT else ordinary),
            np.asarray(unscaled[0] if kept is template.Kept.OUTPUT else unscaled))
        cols = jnp.linspace(1.8, 3.0, d_v, dtype=jnp.float32).astype(jnp.bfloat16)
        q_e = q_o.at[:, :, 0].set(jnp.bfloat16(0.0)).at[:, :, 0, 0].set(jnp.bfloat16(1024.0))
        k_e = k_o.at[:, :, 0].set(jnp.bfloat16(0.0)).at[:, :2, 0, 0].set(jnp.bfloat16(2048.0))
        v_e = v_o.at[:, :, 0].set(jnp.bfloat16(0.0)).at[:, :2, 0, :].set(cols * jnp.bfloat16(1e38))
        with _device(interpret=True), _pinned(tiles):
            ext = attention_mosaic.forward(q_e, k_e, v_e, sp_in, hooks, residuals=kept, interpret=True)
            direct = attention_mosaic.forward(q_e, k_e, v_e, sp_in, hooks, residuals=kept,
                                              interpret=True, scaled=True)
            small = attention_mosaic.forward(q_e, k_e, v_e * jnp.bfloat16(2.0 ** -64), sp_in, hooks,
                                             residuals=kept, interpret=True)
        ext_o = np.asarray((ext[0] if kept is template.Kept.OUTPUT else ext)[:, :, 0], np.float32)
        dir_o = np.asarray((direct[0] if kept is template.Kept.OUTPUT else direct)[:, :, 0], np.float32)
        sml_o = np.asarray((small[0] if kept is template.Kept.OUTPUT else small)[:, :, 0], np.float32)
        assert np.all(np.isfinite(ext_o))
        np.testing.assert_array_equal(ext_o, dir_o)
        np.testing.assert_array_equal(ext_o, sml_o * np.float32(2.0 ** 64))


@INTERPRETS
def test_causal_grid_ordering_and_l2_head_tiling():
    """Causal GPU launches order tiles slowest (`grid[0]`), full/spans keep `(heads, batch, tile)`,
    and large causal backwards group heads to fit L2 while matching `template.reference` interpreted."""
    batch, tokens, heads, kv_heads = 2, 1024, 8, 2
    blocks = jax.ShapeDtypeStruct((batch, tokens), jnp.int32)
    forms = (
        ("causal", lambda _b: template.spans(tokens, tokens, batch, causal=True), True),
        ("full", lambda _b: template.spans(tokens, tokens, batch, causal=False), False),
        ("spans", lambda b: template.spans(tokens, tokens, batch, causal=True, block_groups=b), False),
    )
    with generation.assumed("sm90"):
        for _label, spans_of, tiles_first in forms:
            for width, accurate in ((128, False), (256, False), (128, True)):
                q = jax.ShapeDtypeStruct((batch, tokens, heads, width), jnp.bfloat16)
                k = jax.ShapeDtypeStruct((batch, tokens, kv_heads, width), jnp.bfloat16)
                kept = _abstract_residuals(q.shape)
                if not accurate and width == 128:
                    fwd_grids = _grids_of(jax.make_jaxpr(
                        lambda q_, k_, v_, b_, sp=spans_of: attention_mosaic.forward(
                            q_, k_, v_, sp(b_), None, residuals=template.Kept.SPLIT))(
                        q, k, k, blocks).jaxpr)
                    assert fwd_grids
                    for grid, names in fwd_grids:
                        assert ((names == ("q_tiles", "batch", "heads") and grid[1:] == (batch, heads))
                                if tiles_first else
                                (names == ("heads", "batch", "q_tiles") and grid[:2] == (heads, batch)))
                bwd_grids = _grids_of(jax.make_jaxpr(
                    lambda q_, k_, v_, do_, r_, b_, sp=spans_of, acc=accurate: attention_mosaic.backward(
                        q_, k_, v_, sp(b_), None, do_, residuals=r_, accurate=acc))(
                    q, k, k, q, kept, blocks).jaxpr)
                assert bwd_grids
                for grid, names in bwd_grids:
                    tile = names[0] if tiles_first else names[2]
                    assert tile in ("q_tiles", "k_tiles")
                    assert ((names == (tile, "batch", "heads") and grid[1:] == (batch, heads))
                            if tiles_first else
                            (names == ("heads", "batch", tile) and grid[:2] == (heads, batch)))

    # L2 head grouping on sm80/sm120 plus interpreted parity under tight L2.
    sp8k = template.spans(8192, 8192, 2, causal=True)
    for target_name, width, expect_k in (("sm80", 128, {4, 8}), ("sm80", 256, {2, 4}),
                                         ("sm120", 128, {8, 16}), ("sm120", 256, {4, 8})):
        q = jax.ShapeDtypeStruct((2, 8192, 32, width), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((2, 8192, 8, width), jnp.bfloat16)
        with generation.assumed(target_name):
            grids = _grids_of(jax.make_jaxpr(
                lambda q_, k_, v_, do_, r_: attention_mosaic.backward(
                    q_, k_, v_, sp8k, None, do_, residuals=r_, accurate=False))(
                q, k, k, q, _abstract_residuals(q.shape)).jaxpr)
        k_grids = [(g, n) for g, n in grids if "k_tiles" in n]
        assert k_grids and all(n == ("groups", "k_tiles", "local_heads")
                               and g[0] * g[2] == 64 and g[2] in expect_k for g, n in k_grids)
        for grid, names in grids:
            if "q_tiles" not in names:
                continue
            assert ((names == ("groups", "q_tiles", "local_heads") and grid[2] % 4 == 0)
                    if target_name == "sm80" else names == ("q_tiles", "batch", "heads"))

    small_l2 = dataclasses.replace(targets.TARGETS["sm80"], l2_bytes=200_000)
    q_s = jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.bfloat16)
    k_s = jax.ShapeDtypeStruct((2, 128, 2, 64), jnp.bfloat16)
    sp_s = template.spans(128, 128, 2, causal=True)
    pins = [attention_mosaic.BackwardTiles(64, 64, 2, 1, fused=fused, family="mma.sync")
            for fused in (False, True)]
    for pin in pins:
        with generation.assumed(small_l2), _pinned(backward=pin):
            traced = _grids_of(jax.make_jaxpr(
                lambda q_, k_, v_, do_, r_: attention_mosaic.backward(
                    q_, k_, v_, sp_s, None, do_, residuals=r_, accurate=False, interpret=True))(
                q_s, k_s, k_s, q_s, _abstract_residuals(q_s.shape)).jaxpr)
            assert any(names[0] == "groups" for _, names in traced)
    _check_backward_each("causal", (2, 128, 4, 2), [(small_l2, pin) for pin in pins],
                         interpret=True, width=64, value_width=64)


@ON_HOPPER
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16], ids=["bfloat16", "float16"])
@pytest.mark.parametrize("call", CALLS)
def the_natural_forward_is_on_par_on_an_h100(call, dtype):
    _check_forward(call, dtype, SHAPES["compiled"], natural=True, interpret=False)


@ON_HOPPER
@pytest.mark.parametrize("form", CASES)
def the_forward_is_on_par_over_every_call_form_on_an_h100(form):
    _check_call_form(form, interpret=False)


@ON_BLACKWELL
def the_forward_runs_back_to_back_at_128_key_tiles_on_a_b200():
    """Row 5671: 4,000 back-to-back B200 calls at `WEDGED` remain bitwise identical without wedging."""
    spans = template.spans(4096, 4096, 2, causal=True)
    query, key, value, _ = _drawn((2, 4096, 32, 8), jnp.bfloat16)(0)
    with _pinned(WEDGED):
        forward = jax.jit(lambda q, k, v: attention_mosaic.forward(q, k, v, spans, None))
        first = forward(query, key, value)
        differs = jax.jit(lambda seen, out, base: seen | jnp.any(
            out.view(jnp.uint16) != base.view(jnp.uint16)))
        seen = jnp.zeros((), bool)
        for _ in range(4000):
            seen = differs(seen, forward(query, key, value), first)
    assert not bool(seen)


@ON_HOPPER
@pytest.mark.parametrize(("width", "value_width"), HEAD_WIDTHS)
def the_forward_is_on_par_at_head_widths_on_an_h100(width, value_width):
    _check_forward("causal", jnp.bfloat16, SHAPES["compiled"], natural=False, interpret=False,
                   width=width, value_width=value_width, tiles=_form_tiles("sm90"))


@ON_HOPPER
@pytest.mark.parametrize(("width", "value_width"), HEAD_WIDTHS)
def the_backward_is_on_par_at_head_widths_on_an_h100(width, value_width):
    _check_backward("causal", SHAPES["compiled"], form=None, interpret=False,
                    width=width, value_width=value_width)


@ON_HOPPER
@pytest.mark.parametrize(("dtype", "natural"), HOOK_FORMS.values(), ids=HOOK_FORMS)
@pytest.mark.parametrize("hooks", FORWARD_HOOKS)
def the_forward_is_on_par_under_every_hook_on_an_h100(hooks, dtype, natural):
    _check_hooks(hooks, dtype, natural, interpret=False)


@ON_HOPPER
@pytest.mark.parametrize("form", BACKWARD_FORMS)
@pytest.mark.parametrize("case", CASES)
def the_backward_is_on_par_over_every_call_form_on_an_h100(case, form):
    _check_call_form(case, interpret=False, backward=True, form=form)


@ON_HOPPER
@pytest.mark.parametrize("form", ["forward", *BACKWARD_FORMS])
@pytest.mark.parametrize("case", RUN_CASES)
def a_call_over_runs_is_on_par_on_an_h100(case, form):
    backward = form != "forward"
    _check_call_form(case, interpret=False, backward=backward, form=form if backward else "default")


@ON_HOPPER
def a_causal_backward_of_more_keys_than_queries_is_on_par_on_an_h100():
    _check_backward("causal", (2, 64, 4, 2), form="default", interpret=False, keys=256)


@ON_HOPPER
@pytest.mark.parametrize("form", ["default", "accurate"])
@pytest.mark.parametrize("hooks", BACKWARD_HOOKS)
def the_backward_is_on_par_under_every_score_hook_on_an_h100(hooks, form):
    _check_hooked_backward(hooks, form=form, interpret=False)
