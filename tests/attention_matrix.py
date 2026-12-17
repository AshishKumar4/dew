"""Attention route Check-1 matrix: training-step parity across generations,
head shapes, masks, hooks, launch forms, dtypes, and accuracy modes."""

import concurrent.futures
import contextlib
import functools
import multiprocessing

import jax
import jax.numpy as jnp
import numpy as np
from attention_oracle import kept, traced_attention_terms
from kernel_matrix import AXES, matrix_cell
from reference_error import assert_as_exact
from test_attention_mosaic import FED, WGMMA, _residuals

from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_mosaic,
    attention_route,
    refusals,
    report,
)
from dew.nn.kernels.templates.hooks import Hook, Side

MAINLOOP = "attention_mainloop"
CHOICES = frozenset({MAINLOOP})
KERNELS = {MAINLOOP: frozenset({"mosaic", "triton"})}
LENGTH = 1024
DOCUMENTS = 4
CAP = 2.0
SEEDS = 8
HEADS = {"mha": (8, 8), "gqa-8-2": (8, 2), "gqa-8-4": (8, 4)}
BIAS = {"key-bias": template.Kind.KEY, "tile-bias": template.Kind.TILE}
CENSUS_CLASSES = {"heads": "mha"}
_CERTIFYING: dict[str, concurrent.futures.ProcessPoolExecutor] = {}


@functools.cache
def _masked(mask: str):
    segments = (np.repeat(np.arange(DOCUMENTS, dtype=np.int32), LENGTH // DOCUMENTS)[None]
                if mask == "documents" else None)
    causal = mask != "full"
    with jax.default_device(jax.devices("cpu")[0]):
        spans = template.spans(LENGTH, LENGTH, 1, causal=causal,
                               segment_ids=None if segments is None else jnp.asarray(segments))
    return spans, kept(LENGTH, LENGTH, causal=causal, segment_ids=segments)


def _case(case: dict[str, str]):
    heads, kv_heads = HEADS[case["heads"]]
    return heads, kv_heads, int(case["width"]), jnp.dtype(case["dtype"]), *_masked(case["mask"])


def _softcapped(s, q_pos, k_pos):
    return CAP * jnp.tanh(s / CAP)


def _biased(s, q_pos, k_pos, a, b):
    return s + a.astype(s.dtype) + 2.0 * b.astype(s.dtype)


def _hooks(case: dict[str, str], params: tuple) -> template.Hooks | None:
    if case["hook"] == "softcap":
        return template.Hooks(score=Hook(_softcapped))
    if case["hook"] in BIAS:
        return template.Hooks(score=Hook(_biased, tuple(Side(p, BIAS[case["hook"]]) for p in params)))
    return None


def _param_shape(kind: template.Kind, heads: int) -> tuple:
    return (1, heads, LENGTH) if kind is template.Kind.KEY else (1, heads, LENGTH, LENGTH)


def terms_of(keep, heads: int, *, kind: template.Kind | None = None, softcap: float | None = None):
    def terms(query, key, value, dout, *params):
        with jax.enable_x64(new_val=True):
            bias = None
            if kind is not None:
                def tile(param):
                    param = jnp.asarray(param, jnp.float64)
                    return param[:, :, None, :] if kind is template.Kind.KEY else param

                bias = jnp.broadcast_to(tile(params[0]) + 2.0 * tile(params[1]), (1, heads, LENGTH, LENGTH))
            out, dq, dk, dv, *entries = traced_attention_terms(query, key, value, dout, keep, softcap=softcap,
                                                               bias=bias)
            if kind is None:
                return out, dq, dk, dv
            shared = (jnp.sqrt(jnp.sum(jnp.square(entries[0]), axis=2)) if kind is template.Kind.KEY
                      else entries[0])
            return out, dq, dk, dv, shared, 2.0 * shared

    return terms


def _form(case: dict[str, str]) -> tuple[bool | None, bool]:
    return (True, True) if case["form"] == "accurate" else (None, False)


def _backward_op(case: dict[str, str]):
    heads, kv_heads, width, dtype, spans, _ = _case(case)
    query = jax.ShapeDtypeStruct((1, LENGTH, heads, width), dtype)
    key = jax.ShapeDtypeStruct((1, LENGTH, kv_heads, width), dtype)
    params = (tuple(jax.ShapeDtypeStruct(_param_shape(BIAS[case["hook"]], heads), jnp.float32)
                    for _ in range(2)) if case["hook"] in BIAS else ())
    residuals = jax.eval_shape(lambda: _residuals(query.shape))
    natural, accurate = _form(case)
    natural = attention_mosaic.NATURAL if natural is None else natural
    op, args = attention_mosaic._backward_call(query, key, key, spans, _hooks(case, params), query, residuals,
                                               scale=None, natural=natural, accurate=accurate)
    return op, op.bind(*args, interpret=False), generation.gpu_target()


def _two_launch_pin(op, ba, target, width: str, *, certified: bool = False):
    candidate = attention_mosaic.BackwardTiles(
        64, 64, 2, 1, columns=2 if width == "256" else 1, family=WGMMA, **FED)
    if op.legal(ba, candidate, target) and (not certified or report.certified(op, ba, candidate) == ()):
        return candidate
    return None


def _routed(call: tuple[tuple[str, str], ...], certified: bool, need_two: bool):
    case = dict(call)
    certifying = (refusals.certifying(generation.compile_only_gpus(case["generation"])[0]) if certified
                  else contextlib.nullcontext())
    with generation.assumed(case["generation"]), certifying:
        op, ba, target = _backward_op(case)
        if op.declined(ba, target) is not None:
            return True, None, None
        config = op.taken(ba) if certified else op.derived(ba, target)
        if config is None and certified:
            return True, None, None
        two = (_two_launch_pin(op, ba, target, case["width"], certified=certified)
               if need_two and config is not None and config.fused else None)
        return False, config, two


@functools.cache
def _route(call: tuple[tuple[str, str], ...], need_two: bool):
    return _routed(call, certified=False, need_two=need_two)


@functools.cache
def _certified_route(call: tuple[tuple[str, str], ...], need_two: bool):
    name = dict(call)["generation"]
    if name not in _CERTIFYING:
        _CERTIFYING[name] = concurrent.futures.ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    return _CERTIFYING[name].submit(
        functools.partial(_routed, certified=True, need_two=need_two), call).result()


def pin_of(case: dict[str, str], *, certified: bool = False) -> attention_mosaic.BackwardTiles | None:
    call = tuple((axis, value) for axis, value in case.items() if axis != "launch")
    need_two = case["launch"] == "two"
    declined, derived, two = (_certified_route if certified else _route)(call, need_two)
    if declined:
        if not need_two:
            raise ValueError(f"the Mosaic backward declines {case}: no form but another mainloop's")
        return None
    if derived is None:
        raise ValueError(f"the Mosaic backward derives no config for {case}")
    if need_two:
        config = derived if not derived.fused else two
    elif derived.fused and derived.shared_keys == (case["launch"] == "shared-keys"):
        config = derived
    else:
        config = None
    if config is None:
        raise ValueError(f"the route serves no {case['launch']} launch for {case}")
    return config


def _launch_form(config: attention_mosaic.BackwardTiles) -> str:
    return "shared-keys" if config.shared_keys else "one" if config.fused else "two"


@functools.cache
def _supported_launches(call: tuple[tuple[str, str], ...]) -> frozenset[str]:
    case = dict(call)
    with generation.assumed(case["generation"]):
        op, ba, target = _backward_op(case)
        winner = op.derived_category(ba, target, _launch_form)
        if winner is None or winner == "two":
            return frozenset({"two"})
        if _two_launch_pin(op, ba, target, case["width"]) is not None:
            return frozenset({winner, "two"})
        return frozenset({winner})


def supported(case: dict[str, str]) -> bool:
    call = tuple((axis, CENSUS_CLASSES.get(axis, value)) for axis, value in case.items() if axis != "launch")
    return case["launch"] in _supported_launches(call)


def served(case: dict[str, str]) -> bool:
    try:
        pin_of(case, certified=True)
    except ValueError:
        return False
    return True


def _step(case: dict[str, str], spans, *, reference: bool):
    natural, accurate = _form(case)

    def step(query, key, value, dout, *params):
        def attended(q, k, v, *p):
            hooks = _hooks(case, p)
            out = (template.reference(q, k, v, spans, hooks) if reference
                   else attention_route.attend(q, k, v, spans, hooks, natural=natural, accurate=accurate))
            return jnp.asarray(out)

        out, pull = jax.vjp(attended, query, key, value, *params)
        return (out, *pull(dout.astype(out.dtype)))

    return step


def operands(width: int, heads: int, kv_heads: int, dtype, kind: template.Kind | None = None):
    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 6)
        query, dout = (jax.random.normal(stream, (1, LENGTH, heads, width), dtype) for stream in streams[:2])
        key, value = (jax.random.normal(s, (1, LENGTH, kv_heads, width), dtype) for s in streams[2:4])
        params = (() if kind is None else
                  tuple(0.5 * jax.random.normal(stream, _param_shape(kind, heads), jnp.float32)
                        for stream in streams[4:]))
        return query, key, value, dout, *params

    return draw


def _drawn(case: dict[str, str]):
    heads, kv_heads, width, dtype, _, _ = _case(case)
    return operands(width, heads, kv_heads, dtype, BIAS.get(case["hook"]))


CASES = (
    ('sm90', '256', 'gqa-8-4', 'causal', 'plain', 'two', 'float32', 'fast'),
    ('sm80', '64', 'mha', 'full', 'key-bias', 'two', 'bfloat16', 'accurate'),
    ('sm90', '128', 'mha', 'documents', 'softcap', 'shared-keys', 'float16', 'fast'),
    ('sm80', '128', 'gqa-8-2', 'causal', 'tile-bias', 'two', 'float16', 'accurate'),
    ('sm90', '64', 'gqa-8-2', 'full', 'plain', 'one', 'bfloat16', 'fast'),
    ('sm80', '64', 'gqa-8-4', 'documents', 'softcap', 'two', 'float32', 'accurate'),
    ('sm90', '256', 'mha', 'full', 'tile-bias', 'two', 'float32', 'accurate'),
    ('sm90', '256', 'gqa-8-2', 'causal', 'softcap', 'shared-keys', 'bfloat16', 'fast'),
    ('sm90', '128', 'gqa-8-4', 'full', 'plain', 'shared-keys', 'float16', 'fast'),
    ('sm80', '256', 'gqa-8-2', 'documents', 'key-bias', 'two', 'float16', 'fast'),
    ('sm90', '64', 'mha', 'causal', 'plain', 'one', 'float16', 'fast'),
    ('sm90', '64', 'gqa-8-4', 'documents', 'tile-bias', 'two', 'bfloat16', 'fast'),
    ('sm90', '128', 'gqa-8-2', 'causal', 'key-bias', 'two', 'float32', 'fast'),
    ('sm90', '128', 'gqa-8-4', 'documents', 'plain', 'one', 'bfloat16', 'fast'),
    ('sm90', '64', 'mha', 'full', 'softcap', 'one', 'bfloat16', 'fast'),
    ('sm80', '64', 'mha', 'causal', 'plain', 'two', 'bfloat16', 'accurate'),
    ('sm90', '64', 'gqa-8-4', 'causal', 'key-bias', 'two', 'bfloat16', 'fast'),
    ('sm80', '64', 'gqa-8-2', 'documents', 'plain', 'one', 'bfloat16', 'fast'),
    ('sm80', '256', 'gqa-8-4', 'causal', 'plain', 'one', 'bfloat16', 'fast'),
    ('sm80', '256', 'mha', 'documents', 'plain', 'shared-keys', 'bfloat16', 'fast'),
    ('sm80', '64', 'mha', 'causal', 'plain', 'one', 'bfloat16', 'fast'),
    ('sm80', '128', 'gqa-8-4', 'causal', 'plain', 'shared-keys', 'float16', 'fast'),
    ('sm80', '256', 'mha', 'causal', 'plain', 'one', 'float16', 'fast'),
)


@matrix_cell("attention", CASES)
def a_routes_training_step_is_on_par(case: tuple[str, ...]) -> None:
    named = dict(zip(AXES["attention"], case, strict=True))
    heads, _, _, _, spans, keep = _case(named)
    config = pin_of(named, certified=True)

    def ours(*inputs):
        if config is None:
            return _step(named, spans, reference=False)(*inputs)
        with tuning.pinned({attention_mosaic.MosaicBackward: config}):
            return _step(named, spans, reference=False)(*inputs)

    terms = terms_of(keep, heads, kind=BIAS.get(named["hook"]),
                     softcap=CAP if named["hook"] == "softcap" else None)
    with generation.routes() as routes:
        assert_as_exact(jax.jit(ours), jax.jit(_step(named, spans, reference=True)), _drawn(named),
                        "-".join(case), seeds=SEEDS, terms=terms)
    recorded = {found.kernel for found in routes if found.choice == MAINLOOP}
    assert recorded <= KERNELS[MAINLOOP] and (config is None or "mosaic" in recorded), sorted(recorded)


def per_shard(choice: str, kernel: str) -> dict:
    from attention_kernels_matrix import heads_shard

    del choice
    case = {"generation": "sm90", "kernel": "template", "width": "64", "heads": "mha", "mask": "full",
            "dtype": "bfloat16"}
    return {"tensor": heads_shard(case, "template")}
