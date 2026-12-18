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
from generation_support import COMPILES_ON_CPU, INTERPRETS, here, on_the_host
from reference_error import assert_as_exact
from test_attention_template import CASES, ROWS, RUN_CASES, arguments, geometry as core_geometry, hooks_for
from test_attention_triton import (
    BACKWARD_SEEDS,
    HOOK_KINDS,
    HOOKS,
    SCORE_HOOKS,
    floating,
    gate_of,
    score_hooks,
    score_reference,
)

from dew.nn.attention_masks import KeyBits
from dew.nn.kernels import generation, targets, tuning
from dew.nn.kernels.templates import (
    assembled,
    attention as template,
    attention_mosaic,
    attention_mosaic_program,
    attention_route,
    kernel_names,
    mosaic_sm90,
    refusals,
)
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side
from dew.nn.numerics import Numerics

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
    "all": (("softcap", "custom", "sinks", "alibi", "temperature", "key", "tile", "indexed", "band"), True),
}
# Hooks the interpreted checks walk together in one call, each kind's parameter gradient its own leaf.
COMBINED_HOOKS = {
    "every-kind": HOOK_KINDS,
    "key-tile": ("key", "tile"),
    "softcap-sinks": ("softcap", "sinks"),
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
STREAMED_HOOKS = ("key", "tile", "query")
INTERPRETED_HOOK_SITES = {
    "none": ((1, 2, 1), 8), "alibi": ((1, 2, 1), 128), "key-bias": ((1, 2, 1), 16),
    "custom-vjp": ((1, 2, 1), 8), "softcap": ((1, 2, 1), 8), "sinks": ((1, 4, 2), 16),
    "temperature": ((1, 2, 1), 8), "tile-bias": ((1, 2, 1), 8), "resumed": ((1, 2, 1), 128),
    "softcap-sinks-alibi": ((2, 2, 1), 128), "row-indexed": ((1, 2, 1), 8), "band-bias": ((2, 2, 1), 8),
    "every-kind": ((2, 2, 1), 16), "key-tile": ((1, 2, 1), 16), "softcap-sinks": ((1, 4, 2), 16),
}
INTERPRETED_FP16_SITES = {"none": ((1, 2, 1), 8), "softcap-sinks": ((1, 4, 2), 16)}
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
           value_width: int | None = None, *, gate: bool = False):
    rows, tokens, heads, kv_heads = shape
    keys = tokens if keys is None else keys
    value_width = width if value_width is None else value_width

    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 5 if gate else 4)
        dims = ((heads, tokens, width), (kv_heads, keys, width), (kv_heads, keys, value_width),
                *((heads, tokens, value_width),) * (2 if gate else 1))
        return tuple(jax.random.normal(stream, (rows, count, heads_, depth), jnp.float32).astype(dtype)
                     for stream, (heads_, count, depth) in zip(streams, dims, strict=True))

    return draw


def gated_step(attend, spans):
    """Differentiate the output gate with the attention it wraps, including its own cotangent."""
    from reference_error import with_gradients

    from dew.nn.mixers.attention import gated

    def forward(q, k, v, gate):
        hook = Hook(lambda o, s: gated(o, s, "sigmoid"), (Side(gate, template.Kind.OUTPUT),))
        return attend(q, k, v, spans, template.Hooks(output=hook))

    def run(*args):
        with generation.chosen(attention_mainloop="mosaic"):
            return with_gradients(forward)(*args)

    return run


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
    return attention_mosaic.bind_backward(q, k, k, spans, hooks, q, residuals=saved, scale=scale,
                                          natural=natural, accurate=accurate)


def _check_forward(call: str, dtype, shape, arms=(), *, width: int = 128, value_width: int = 128, **options):
    _check_spans(call, lambda: template.spans(shape[1], shape[1], shape[0], **CALLS[call]), shape,
                 forwards=arms or [(_INTERPRETED.get(), template.Kept.NONE, None)], dtype=dtype,
                 width=width, value_width=value_width, keys=shape[1], **options)


def _check_spans(label: str, spans: template.KeySpans | Callable[[], template.KeySpans], shape,
                 arms: Sequence[tuple[targets.GpuTarget | str,
                                      str | attention_mosaic.BackwardTiles | None]] = (), *,
                 interpret: bool, backward: bool = False, include_forward: bool = False,
                 include_training: bool = False,
                 form: str = "default", score: tuple = (), gate: bool = False, dtype=jnp.bfloat16,
                 natural: bool = False, seeds: int | None = None, width: int = 64,
                 param_rows: int | None = None, pins: tuple | None = None,
                 target: targets.GpuTarget | None = None, routed: bool = True,
                 keys: int | None = None, precision: str | None = None,
                 value_width: int | None = None, drop: bool = False,
                 kept: template.Kept = template.Kept.SPLIT, forwards=(), query_scale: float = 1.0,
                 sinks: bool = False, rounds: float | None = None):
    rows, queries, heads, _ = shape
    arms = arms or ((target or _INTERPRETED.get(), form),)
    make_spans = spans if callable(spans) else (lambda: spans)
    keys_count = make_spans().keys if keys is None else keys
    score_mod, kinds, draw_hooks = score_hooks(
        score, queries, keys_count, value_width or width, rows=rows if param_rows is None else param_rows,
        heads=heads)
    draw_operands = _drawn(shape, dtype, width=width, keys=keys_count, value_width=value_width)

    def draw(seed):
        query, *rest = draw_operands(seed)
        if query_scale != 1.0:
            query = query * jnp.asarray(query_scale, query.dtype)
        return query, *rest, *draw_hooks(seed)

    gate_value = gate_of(queries, width) if gate else None

    def hooked(params, initial):
        if drop:
            return _dropping(shape)
        output = hooks_for(HOOKS["gate"], queries, width, gate_value).output if gate else NO_HOOK
        sides = tuple(Side(value, kind) for value, kind in zip(params, kinds, strict=True))
        if sinks:
            initial = template.sinks(jnp.linspace(-1.0, 1.0, heads), rows, queries, value_width or width)
        return template.Hooks(score=Hook(score_mod, sides), initial=initial, output=output, rounds=rounds)

    grouped: dict[targets.GpuTarget | str, list[tuple]] = {}
    for where, mode, tile in forwards:
        grouped.setdefault(where, []).append((mode, tile, None, False))
    if not forwards:
        for where, form in arms:
            gen = where if isinstance(where, str) and where in INTERPRETED_ON else _INTERPRETED.get()
            accurate, config = _backward_form(form, gen) if isinstance(form, str) else (False, form)
            guided = routed and width == 64 and not (backward and score)
            fwd, bwd = pins if pins is not None else (_form_tiles(gen) if guided else None, config)
            mode = kept if backward else template.Kept.NONE
            grouped.setdefault(where, []).append((mode, fwd, bwd, accurate))
    count = sum(map(len, grouped.values()))

    def ours(query, key, value, dout, params, initial):
        built_spans, hooks = make_spans(), hooked(params, initial)
        forward = functools.partial(attention_mosaic.forward, query, key, value, built_spans, hooks,
                                    natural=natural, interpret=interpret)
        outputs = []
        for where, entries in grouped.items():
            stated = (contextlib.nullcontext() if precision is None
                      else jax.default_matmul_precision(precision))
            with _device_at(interpret, where), stated:
                if backward:
                    with _pinned(entries[0][1]):
                        fwd_out = forward() if include_forward else None
                        out, *saved = forward(residuals=kept)
                        residuals = (template.OutputResiduals(out, *saved[:2])
                                     if kept is template.Kept.OUTPUT else tuple(saved))
                for mode, fwd, bwd, accurate in entries:
                    with _pinned(fwd, bwd):
                        if not backward:
                            raw = forward(residuals=mode)
                            outputs.append(raw if mode is template.Kept.NONE else raw[0])
                            continue
                        pulled = attention_route.backward if routed else attention_mosaic.backward
                        grads = pulled(query, key, value, built_spans, hooks, dout, residuals=residuals,
                                       accurate=accurate, interpret=interpret)
                        got = (grads.query, grads.key, grads.value, floating(grads.score_params, params),
                               grads.initial)
                        if include_training:
                            got = (out, *got)
                        outputs.append((fwd_out, *got) if include_forward else got)
        return tuple(outputs)

    if backward:
        reference_one, terms_one = score_reference(make_spans, hooked, score, include_forward=include_forward)
    else:
        def reference_one(query, key, value, dout, params, initial):
            return template.reference(query, key, value, make_spans(), hooked(params, initial))
        terms_one = None

    def repeated(evaluate):
        def run(*args):
            got = evaluate(*args)
            if include_training:
                got = (got[0], *got)
            return (got,) * count
        return run

    if seeds is None:
        seeds = (BACKWARD_SEEDS.get((score, jnp.dtype(dtype).name), SEEDS) if backward
                 else ALL_HOOKS_SEEDS if len(score) + gate > 1 else SEEDS)
    name = f"mosaic {label} {score} {dtype} {width}/{value_width or width} {forwards or arms}"
    assert_as_exact(jax.jit(ours), jax.jit(repeated(reference_one)), draw, name, seeds=seeds,
                    terms=None if terms_one is None else repeated(terms_one))


def _document_spans(case: dict, queries: int, keys: int, rows: int) -> template.KeySpans:
    called = {name: value[:rows] if hasattr(value, "shape") else value
              for name, value in arguments(case).items()}
    return template.spans(queries, keys, rows, **called)


def _check_hooks(hooks: str, dtype, natural: bool, *, interpret: bool,
                 generations: Sequence[str] | None = None):
    case = CASES["causal-documents-window"]
    queries, keys = core_geometry(case)
    score, gate = FORWARD_HOOKS[hooks]
    # An interpreted call of several hooks walks one row, but a band's origins (`BAND_ORIGINS`) a row apiece.
    rows = 1 if interpret and len(score) + gate > 1 and "band" not in score else ROWS
    targets_ = generations or (_INTERPRETED.get(),)
    _check_spans(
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
    _check_spans(
        "causal-documents-window", functools.partial(_document_spans, case, queries, keys, rows),
        (rows, queries, heads, kv_heads), chosen, interpret=interpret, backward=True,
        score=COMBINED_HOOKS.get(hooks) or SCORE_HOOKS[hooks], seeds=seeds, width=width,
        param_rows=1 if shared else None,
        dtype=dtype, keys=keys)


def _check_call_form(case: str, *, interpret: bool, backward: bool = False, form: str = "default",
                     arms: Sequence[tuple[str, str]] | None = None, width: int | None = None,
                     include_forward: bool = False):
    call = CASES[case] if case in CASES else RUN_CASES[case]
    queries, keys = core_geometry(call)
    heads = (2, 1) if interpret else (4, 2)
    chosen = arms or ((_INTERPRETED.get(), form),)
    resolved_width = width if width is not None else FORM_WIDTHS.get(chosen[0][1], 64)
    _check_spans(
        case, lambda: template.spans(queries, keys, ROWS, **arguments(call)),
        (ROWS, queries, *heads), chosen, interpret=interpret, backward=backward, width=resolved_width,
        keys=keys, include_forward=include_forward)


def _check_backward(call: str, shape,
                    arms: Sequence[tuple[targets.GpuTarget | str,
                                         str | attention_mosaic.BackwardTiles | None]],
                    *, interpret: bool, keys: int | None = None, width: int = 128,
                    value_width: int | None = None, spans: template.KeySpans | None = None,
                    drop: bool = False, kept: template.Kept = template.Kept.SPLIT, dtype=jnp.bfloat16):
    keys = shape[1] if keys is None else keys
    make_spans = ((lambda: template.spans(shape[1], keys, shape[0], **CALLS[call])) if spans is None
                  else (lambda: spans))
    _check_spans(call, make_spans, shape, arms, interpret=interpret, backward=True, routed=False,
                 width=width, value_width=value_width, dtype=dtype, drop=drop, kept=kept, keys=keys,
                 seeds=SEEDS)


def _forward_call(shape, width: int, value_width: int, residuals: template.Kept, *,
                  keys: int | None = None):
    rows, tokens, heads, kv_heads = shape
    key_len = tokens if keys is None else keys
    spans = template.spans(tokens, key_len, rows, causal=keys is None)
    return attention_mosaic.bind_forward(
        _sd(rows, tokens, heads, width), _sd(rows, key_len, kv_heads, width),
        _sd(rows, key_len, kv_heads, value_width), spans, None, scale=None, natural=False,
        residuals=residuals, in_key=False)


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


def scattered_runs(tokens: int, runs: int) -> np.ndarray:
    """`runs` short runs a query `[1, tokens, runs, 2]` at scattered keys (a sparse selection's): up to four
    keys each, some empty, some overlapping."""
    rng = np.random.default_rng(0)
    start = rng.integers(0, tokens, (1, tokens, runs))
    end = np.minimum(start + rng.integers(0, 5, start.shape), tokens)
    return np.stack([start, end], axis=-1).astype(np.int32)


@INTERPRETS
def test_runs_past_a_walks_registers_are_read_as_their_keys_bits_interpreted():
    """72 scattered causal runs a query, past a warpgroup walk's registers and a tcgen05 one's: their keys'
    bits (`attention.key_bits`) hold exactly the keys the runs do, none past them; the tiles read off them
    (`bits_block_map`, `bits_walk`) are those a query of a block sees a key of, its whole stretch the
    longest every query sees whole, each key tile's readers the blocks reading it, each pair's walk its
    read tiles in order; the same keys given packed (`KeyBits`, a selection's) are every route's mask and
    rows seeing a key, their map at a tile of no whole word (48 keys) the dense one's; and the forward and
    backward reading them are on par with the reference (check 1) on sm90 and sm103."""
    spans = template.spans(256, 256, 1, causal=True, runs=jnp.asarray(scattered_runs(256, 72)))
    places = jnp.arange(9 * 32)
    words = template.key_bits(spans, words=9)
    bits = words[:, places // 32, :] >> (places % 32)[None, :, None] & 1
    dense = np.asarray(template.dense(spans))
    np.testing.assert_array_equal(np.asarray(bits[:, :256]).transpose(0, 2, 1) == 1, dense)
    np.testing.assert_array_equal(np.asarray(bits[:, 256:]), 0)
    tiles = dense[0].reshape(4, 64, 4, 64)
    read, whole = tiles.any(axis=(1, 3)), tiles.all(axis=(1, 3))
    blocks = template.bits_block_map(words, None, None, block_q=64, block_k=64, keys=256)

    def first_and_past(read):
        return [(np.flatnonzero(row)[0], np.flatnonzero(row)[-1] + 1) if row.any() else (0, 0)
                for row in read]

    assert list(zip(np.asarray(blocks.lo[0]), np.asarray(blocks.hi[0]), strict=True)) == first_and_past(read)
    packed = template.spans(256, 256, 1, causal=True, runs=KeyBits(words))
    np.testing.assert_array_equal(np.asarray(template.dense(packed)), dense)
    np.testing.assert_array_equal(np.asarray(template.reads(packed)), dense.any(axis=-1))
    narrow = template.block_map(packed, 64, 48)
    read48 = np.pad(dense[0], ((0, 0), (0, 32))).reshape(4, 64, 6, 48).any(axis=(1, 3))
    narrowed = list(zip(np.asarray(narrow.lo[0]), np.asarray(narrow.hi[0]), strict=True))
    assert narrowed == first_and_past(read48)
    readers = [(np.flatnonzero(col)[0], np.flatnonzero(col)[-1] + 1) if col.any() else (0, 0)
               for col in read.T]
    assert list(zip(np.asarray(blocks.q_lo[0]), np.asarray(blocks.q_hi[0]), strict=True)) == readers
    for block, (lo, hi) in enumerate(zip(np.asarray(blocks.full_lo[0]), np.asarray(blocks.full_hi[0]),
                                         strict=True)):
        assert whole[block, lo:hi].all()
        marks = "".join("1" if seen else "0" for seen in whole[block])
        longest = max(len(stretch) for stretch in marks.split("0"))
        assert hi - lo == longest
    table, count = template.bits_walk(words, pair=128, block_k=64, keys=256)
    pairs = dense[0].reshape(2, 128, 4, 64).any(axis=(1, 3))
    for pair, held in enumerate(pairs):
        steps = np.asarray(table[0, pair * 4:pair * 4 + int(count[0, pair])])
        np.testing.assert_array_equal(steps, np.flatnonzero(held))
    _check_spans("scattered runs", spans, (1, 256, 2, 1), [("sm90", None), ("sm103", None)], interpret=True,
                 backward=True, include_forward=True, routed=False, seeds=8)


@INTERPRETS
def test_a_keys_first_walk_read_by_bits_steps_its_programs_reading_query_tiles_alone():
    """A dK/dV launch over a call read by its keys' bits walks each program's reading query tiles alone
    (`indexed_readers`): its table holds each program's tiles some query of which sees a key of its blocks,
    in order (`bits_readers`), never the tiles between them its readers' envelope holds; and its gradients,
    a step's tile its program's entry, are on par with the reference (check 1) on sm90's register walk apart
    from dQ's and sm100's placed walk, apart and adding dQ a step (its reducer's rows the step's tile's)."""
    queries, block = 512, 64
    tiles = queries // block
    place = np.arange(queries)
    # Each query tile reads its own key tile and those a stride apart, so a key tile's readers leave gaps.
    picked = (place[:, None] // block == place[None, :] // block) | (
        (3 * (place[:, None] // block) + place[None, :] // block) % 4 == 0)
    dense = (place[None, :] <= place[:, None]) & picked
    words = np.ascontiguousarray(np.packbits(dense, axis=-1, bitorder="little").view("<u4").T).view(np.int32)
    words = words[None]
    spans = template.spans(queries, queries, 1, causal=True, runs=KeyBits(jnp.asarray(words)))
    read = dense.reshape(tiles, block, tiles, block).any(axis=(1, 3))  # [Qb, Kb]
    for walked in (1, 2):
        table, count = template.bits_readers(jnp.asarray(words), block_q=block, block_k=block, keys=queries,
                                             walked=walked)
        for program in range(tiles // walked):
            held = read[:, program * walked:(program + 1) * walked].any(axis=1)
            steps = np.asarray(table[0, program * tiles:program * tiles + int(count[0, program])])
            np.testing.assert_array_equal(steps, np.flatnonzero(held))
    assert any(np.flatnonzero(held).size < np.ptp(np.flatnonzero(held)) + 1 for held in read.T), read
    placed_keys = {"dkv_family": "tcgen05.keys", "dkv_consumers": 2, "dkv_blocks": (64, 128)}
    arms = [("sm90", attention_mosaic.BackwardTiles(block, block, 2, 1, family="wgmma", fused=False)),
            ("sm100", attention_mosaic.BackwardTiles(64, 32, 2, 1, family="mma.sync.produced",
                                                     **placed_keys)),
            ("sm100", attention_mosaic.BackwardTiles(64, 64, 2, 1, fused=True, family="mma.sync.produced",
                                                     **placed_keys))]
    _check_spans("indexed readers", spans, (1, queries, 2, 1), arms, interpret=True, backward=True,
                 routed=False, seeds=8)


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
    _check_backward(
        "causal", SHAPES["interpreted"], (("sm90", "default"), ("sm90", "fused"), ("sm80", "default")),
        interpret=True, kept=template.Kept.OUTPUT)
    for form in ("fused", "fused-shared-keys"):
        _check_backward(
            "causal", SHAPES["interpreted"], (("sm90", form),), interpret=True, dtype=jnp.float16,
            width=FORM_WIDTHS.get(form, 64))


@INTERPRETS
def test_a_tpu_cores_forward_and_backward_are_on_par_under_a_score_hooks_parameters_interpreted():
    """Post18 row 16067: v5e MXU forward+backward under key and tile biases over two packed documents."""
    documents = template.spans(
        160, 160, 1, causal=True, segment_ids=jnp.repeat(jnp.asarray([[1, 2]], jnp.int32), 80, axis=1))
    _check_spans("causal", documents, (1, 160, 2, 1), interpret=True, backward=True, include_forward=True,
                 score=COMBINED_HOOKS["key-tile"], pins=(None, None), target=generation.gpu_target("v5e"),
                 routed=False, seeds=16)


@INTERPRETS
def test_a_tpu_cores_segmented_dq_walk_is_on_par_over_padded_full_tiles_interpreted():
    """A v5e's dQ walk of a full call segments its steps (`reach(segments=True)`): two whole 128-key tiles,
    then the padded third masked, and the padded last query block's all masked."""
    tiles = attention_mosaic.BackwardTiles(128, 128, 2, 1, family="mxu", columns=1)
    _check_spans("full", template.spans(320, 320, 1), (1, 320, 2, 1), interpret=True, backward=True,
                 pins=(None, tiles), target=generation.gpu_target("v5e"), routed=False, seeds=16)


@INTERPRETS
@pytest.mark.parametrize("widths", [((64, 128), (32, 32)), ((80, 48), (192, 160))], ids=["pow2", "padded"])
def test_the_backward_is_on_par_at_head_widths_interpreted(widths):
    """Derived backward across asymmetric, minimum, and padded non-power-of-two head widths on sm90+sm80."""
    arms = [(gen, None) for gen in INTERPRETED_ON]
    for width, value_width in widths:
        _check_backward("causal", SHAPES["interpreted"], arms, interpret=True, width=width,
                             value_width=value_width)


@INTERPRETS
def test_a_head_past_256_in_no_whole_64s_runs_its_forward_and_its_backward_is_its_resources_interpreted():
    """A head past 256 wide in no whole number of 64 columns (300 for queries and keys, 288 for values) pads
    to whole groups of 64 (`head_width`): its forward an H100 derives on par; its backward refused by its
    resources (no config holds dK and dV of 320 columns within an H100's registers), not by its width."""
    spans = template.spans(128, 128, 1, causal=True)
    _check_spans("causal", spans, (1, 128, 2, 1), [("sm90", None)], interpret=True, width=300,
                 value_width=288, routed=False)
    query, key = jnp.zeros((1, 128, 2, 300), jnp.bfloat16), jnp.zeros((1, 128, 1, 300), jnp.bfloat16)
    value, dout = jnp.zeros((1, 128, 1, 288), jnp.bfloat16), jnp.zeros((1, 128, 2, 288), jnp.bfloat16)
    rows, sums = jnp.zeros((1, 2, 128), jnp.float32), jnp.zeros((1, 2, 128, 288), jnp.float32)
    kept = (rows, jnp.ones_like(rows), jnp.zeros((1, 2, 128), jnp.int32),
            template.Split(sums, rows, jnp.ones_like(rows), rows))
    with generation.assumed("sm90"):
        reason = attention_mosaic.backward_declined(query, key, value, spans, template.Hooks(), dout,
                                                    residuals=kept, rounded=False)
    assert reason is not None and reason.code == "resources", reason


@INTERPRETS
def test_fast_fused_backward_prescaling_and_sm80_sm120_protocols_interpreted():
    """Fast fused backward's queries (no kernel multiplies them; the fused launch reads them as the call
    took them, no pass over them ahead), sm90/sm80 shared-keys & strip-width parity, sm120 single TMA
    issuer, and row 15721 one-slot cp.async refill ordering."""
    from jax._src.pallas.mosaic_gpu import primitives as mgpu_prims
    from reference_error import equations
    from ring_protocol import programs as ring_programs

    spans = template.spans(4096, 4096, 1, causal=True)
    for width, scale in ((256, None), (128, None), (128, 2.0 ** -16)):
        q, k = _sd(1, 4096, 16, width), _sd(1, 4096, 4, width)
        kept = _abstract_residuals(q.shape)
        with generation.assumed("sm90"):
            op, ba = attention_mosaic.bind_backward(
                q, k, k, spans, None, q, residuals=kept, scale=scale, natural=False, accurate=False)
            derived = op.derived(ba, generation.gpu_target())
            assert derived is not None
            with _pinned(backward=derived):
                jaxpr = jax.make_jaxpr(
                    lambda q_, k_, v_, do_, r_, s_=scale: attention_mosaic.backward(
                        q_, k_, v_, spans, None, do_, residuals=r_, scale=s_, accurate=False))(
                    q, k, k, q, kept).jaxpr
        kernels = [e for e in equations(jaxpr) if e.primitive.name in ("pallas_call", "core_map", "mpmd_map")]
        assert kernels
        bf16_muls = [inner for kernel in kernels for inner in equations(kernel.params)
                     if inner.primitive.name == "mul" and inner.outvars[0].aval.dtype == jnp.bfloat16]
        assert not bf16_muls
    # The fused launch (the folded form's) reads the queries as the call took them.
    q, k = _sd(1, 4096, 16, 64), _sd(1, 4096, 4, 64)
    kept = _abstract_residuals(q.shape)
    for scale in (None, 2.0 ** -16):
        with generation.assumed("sm90"), _pinned(
                backward=attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family=WGMMA)):
            jaxpr = jax.make_jaxpr(
                lambda q_, k_, v_, do_, r_, s_=scale: attention_mosaic.backward(
                    q_, k_, v_, spans, None, do_, residuals=r_, scale=s_, accurate=False))(
                q, k, k, q, kept).jaxpr
        assert not [e for e in equations(jaxpr) if e.primitive.name == "mul"
                    and e.outvars[0].aval.shape == q.shape and e.outvars[0].aval.dtype == jnp.bfloat16]

    # sm120 single TMA issuer for shared-keys resident K/V loads.
    sm120_shared = attention_mosaic.BackwardTiles(
        32, 64, 2, 2, fused=True, shared_keys=True, family="mma.sync.fed")
    fed_spans = template.spans(128, 128, 1, causal=True)
    fed_q, fed_k = _sd(1, 128, 4, 128), _sd(1, 128, 2, 128)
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
    q256, k256 = _sd(1, 256, 4, 256), _sd(1, 256, 2, 256)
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
    sm90, sm120 = generation.gpu_target("sm90"), generation.gpu_target("sm120")
    shared_sm90 = attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, shared_keys=True, family=WGMMA)
    doc_spans = template.spans(64, 64, 1, segment_ids=jnp.where(jnp.arange(64) < 32, 0, 1)[None, :])
    _check_backward("full", (1, 64, 2, 1), ((sm90, shared_sm90),), interpret=True, spans=doc_spans)
    _check_backward(
        "causal", (1, 96, 2, 1),
        [(sm120, sm120_shared),
         (sm80, attention_mosaic.BackwardTiles(32, 32, 2, 2, fused=True, family="mma.sync"))],
        interpret=True, width=128, value_width=128)
    _check_backward(
        "causal", (1, 128, 2, 2), [(sm80, tiles) for tiles in sm80_configs], interpret=True,
        width=256, value_width=256)
    _check_backward("causal", (1, 128, 2, 2), ((sm80, sm80_configs[0]),), interpret=True, dtype=jnp.float16)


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
    """Dropout forward (including walked-depth 80-key tile) and backward across schedules, bf16 and fp16."""
    fwd_arms = [("sm90", template.Kept.NONE, attention_mosaic.Tiles(64, 80, 2, 2, family=WGMMA))]
    _check_forward("causal", jnp.bfloat16, SHAPES["interpreted"], fwd_arms, natural=False,
                   interpret=True, drop=True)
    for call, dtype, arms in (
        ("causal", jnp.bfloat16, (("sm90", "default"), ("sm90", "accurate"), ("sm90", "fused"),
                                    ("sm80", "default"), ("sm80", "accurate"))),
        ("causal", jnp.float16, (("sm90", "derived"), ("sm80", "derived"))),
    ):
        _check_spans(call, lambda call=call: template.spans(160, 160, 1, **CALLS[call]),
                     SHAPES["interpreted"], arms, interpret=True, drop=True, dtype=dtype, backward=True,
                     include_forward=True, include_training=True, width=128, routed=False)


@INTERPRETS
@pytest.mark.parametrize(("dtype", "natural"), [HOOK_FORMS[form] for form in ("bfloat16", "float16-natural")],
                         ids=["bfloat16", "float16-natural"])
def test_the_forward_is_on_par_under_every_hook_interpreted(dtype, natural):
    """Forward under every hook kind on sm90+sm80: `all` (every score hook, a row-indexed and a band bias
    with the output gate) and `resumed`."""
    for hooks in ("all", "resumed"):
        _check_hooks(hooks, dtype, natural, interpret=True, generations=tuple(INTERPRETED_ON))


_SPAN_MECHANISMS = ("causal-window", "cross-causal-lengths-starts", "valid")
_SPAN_ARMS = (("sm90", "fused"), ("sm90", "accurate"), ("sm80", "default"))


@INTERPRETS
@pytest.mark.parametrize("cases", [_SPAN_MECHANISMS[:2], _SPAN_MECHANISMS[2:]],
                         ids=["window-cross", "valid"])
def test_the_backward_is_on_par_over_every_call_form_interpreted(cases):
    """Backward over each way a walk reads its keys past the static forms: a window's intervals, cross ids
    with lengths and starts, and rows left with no key: each on sm90's default schedule and one more of the
    fused, accurate and sm80 schedules in turn (each schedule's own witness, on causal and full, and runs
    over documents are `test_the_backward_is_on_par_interpreted`'s)."""
    for case in cases:
        turn = _SPAN_ARMS[_SPAN_MECHANISMS.index(case) % len(_SPAN_ARMS)]
        _check_call_form(case, interpret=True, backward=True, arms=(("sm90", "default"), turn), width=64)


@INTERPRETS
def test_the_backward_is_on_par_interpreted():
    """Every backward schedule (`default`, `accurate`, `fused`, `fused-pairs`, `fused-shared-keys`,
    `fused-keys-first`, `dkv_consumers=2`) on causal, full on each family's default, plus runs over
    documents with rows of no key, forward and backward; a B200's accurate form its producer-fed dQ launch
    (`MosaicBackward._family`: its fed one streams the form through no producer)."""
    causal = (("sm90", "default"), ("sm90", "accurate"), ("sm90", "fused"), ("sm90", "fused-pairs"),
              ("sm90", "fused-shared-keys"), ("sm80", "default"), ("sm80", "accurate"),
              ("sm90", "accurate-halves"), ("sm100", "accurate"))
    _check_backward("causal", SHAPES["interpreted"], causal, interpret=True)
    # An unmasked call's walk on each family's derived schedule; every schedule's is causal's above.
    _check_backward("full", SHAPES["interpreted"], (("sm90", "default"), ("sm80", "default")), interpret=True)
    _check_backward("causal", SHAPES["interpreted"], (("sm90", "fused-keys-first"),),
                         interpret=True, width=64)
    # Keys first at width 128 over two slots of queries, its whole-width dQ stage past an H100's block: its
    # adds a strip at a time (`fused_dq_columns`).
    _check_backward("causal", (1, 256, 2, 1), (("sm90", "fused-keys-first"),), interpret=True, width=128)
    # A key head's group of four query heads walked in turn, its dK/dV summed in the walk (`walked_group`),
    # where its key heads' programs fill the GPU: a GPU of one multiprocessor's here.
    lone = dataclasses.replace(targets.TARGETS["sm90"], multiprocessors=1)
    _check_backward("causal", (1, 128, 4, 1), ((lone, "fused-keys-first"),), interpret=True, width=64)
    # Each key head its own query head's on the fused launch (the folded form's): dQ's interpreted copies as
    # many as dK/dV's pair.
    for tokens, block_q in ((128, 64), (256, 128)):
        cfg = attention_mosaic.BackwardTiles(block_q, 64, 2, 2, fused=True, family=WGMMA)
        _check_backward("causal", (1, tokens, 2, 2), (("sm90", cfg),), interpret=True, width=64)
    # Multi-consumer dK/dV over partial key block (192 keys).
    cfg = attention_mosaic.BackwardTiles(64, 64, 2, 1, dkv_family=WGMMA, dkv_consumers=2, family=WGMMA)
    _check_backward("full", (1, 192, 2, 1), (("sm90", cfg),), interpret=True, width=64)
    # Three consumers, a backward's as a forward's (`Family.shared_consumers`): a queries-first fused
    # launch's, each its own keys, on wgmma and on its fed layout (each consumer the slot's every query), and
    # a fed dK/dV launch's, each a whole share of a slot's 192 queries (`MosaicBackward.legal`), in two
    # launches and fused keys first (an H100's d64 derivation's).
    three = (attention_mosaic.BackwardTiles(64, 64, 2, 3, fused=True, family=WGMMA),
             attention_mosaic.BackwardTiles(64, 64, 2, 3, fused=True, family="wgmma.fed"),
             *(attention_mosaic.BackwardTiles(192, 64, 2, 1, fused=fused, family=WGMMA,
                                              dkv_family="wgmma.fed", dkv_consumers=3)
               for fused in (False, True)))
    _check_backward("causal", (1, 384, 2, 1), [("sm90", tiles) for tiles in three], interpret=True, width=64)
    # Runs over documents and validity, forward and backward: the multi-interval walk with ids.
    _check_call_form("runs-documents-valid", interpret=True, backward=True, include_forward=True,
                     arms=(("sm90", "default"), ("sm90", "fused-pairs"), ("sm90", "accurate"),
                           ("sm80", "default")), width=64)


@pytest.mark.parametrize("interpret", [
    pytest.param(True, marks=INTERPRETS, id="interpreted"),
    pytest.param(False, marks=pytest.mark.gpu(reason="native indexed attention"), id="native")])
def test_qsa_selected_windows_and_unfinished_tail(interpret):
    """QSA's keys' bits (`qsa_bits`: its sort-free top-k, each key off its own window) are its explicit
    ranking's mask over documents, a padding tail and invalid keys, the bits alone holding them
    (`KeyBits.documented`: the walks read no ids), and the walks reading them as given (`KeySpans.bits`)
    are on par with the reference forward and backward."""
    from dew.nn.qsa import QSA, QSAIndexer, qsa_bits, qsa_selection

    spec = QSA(2, 16, 256, 4)
    with on_the_host():
        place = jnp.arange(512)[None]
        # Two documents, the second's unfinished prefix past the first's keys, and a padding tail; keys
        # invalid within both documents' windows and the second's prefix.
        docs = jnp.where(place < 101, 1, jnp.where(place < 480, 2, 0)).astype(jnp.int32)
        valid = (place % 37 != 5) & (place != 103)

    def choose(indexer, x):
        qi, ki = indexer(x)

        def turn(keys, first):
            return keys

        visible = template.dense(template.spans(512, 512, 1, causal=True, segment_ids=docs, valid=valid))
        return (qsa_bits(spec, qi, ki, docs, valid, turn, indexer, kept=x.size * x.dtype.itemsize),
                qsa_selection(spec, qi, ki, visible, turn, indexer))

    # Its selection found on the host: a GPU tier's prepare computes on no device (`on_the_host`), and its
    # top-k mask there XLA's, the kernel's a GPU's alone (`sparse_selection.TOP_K`).
    with on_the_host(), generation.chosen(top_k="xla"):
        x = jax.random.normal(jax.random.key(22), (1, 512, 64))
        (bits, expected), _ = QSAIndexer(spec).init_with_output(jax.random.key(9), x, method=choose)
        selected = template.spans(512, 512, 1, causal=True, segment_ids=docs, valid=valid, runs=bits)
        assert selected.query_ids is None and selected.key_ids is None
        np.testing.assert_array_equal(template.dense(selected), expected)
    targets_ = ("sm90", "sm103") if interpret else (here(),)
    _check_spans("selected windows", selected, (1, 512, 2, 1), [(gen, None) for gen in targets_],
                 interpret=interpret, width=256, backward=True, include_forward=True, routed=False)


@INTERPRETS
def test_sparse_fp8_tcgen05_fp32_parts_and_relaunch_interpreted():
    """Block-selected causal calls, FP8 block-mask prefill, tcgen05.chunks (64+256), fp32 bf16-parts
    forward, 256-wide relaunch with sinks, and unseen Hopper-class target."""
    from dew.nn.kv_cache import dequantize, quantize

    # Block-selected causal forward+backward on sm90+sm80.
    sp512 = template.spans(512, 512, 1, causal=True, runs=jnp.asarray(block_selected(512, 64)))
    _check_spans("block-selected", sp512, (1, 512, 2, 1),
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
        _check_forward("causal", jnp.bfloat16, (1, 192, 2, 1), arms, natural=False, interpret=True,
                            width=width, value_width=width)

    # fp32 bf16-parts forward under default precision, through a score hook.
    _check_spans("causal fp32 parts", template.spans(128, 128, 1, causal=True), (1, 128, 2, 1),
                 interpret=True, score=("softcap",), dtype=jnp.float32, precision="default")

    # 256-wide training relaunch past FOLD_REACH, with sinks, on sm90+sm80.
    split_arms = [(gen, template.Kept.SPLIT, None) for gen in INTERPRETED_ON]
    _check_forward("causal", jnp.bfloat16, SHAPES["interpreted"], split_arms, natural=False, interpret=True,
                   width=256, value_width=256, query_scale=2.0 ** 16, sinks=True)

    # Unseen Hopper-class target derives legal tiles and passes forward+backward.
    unseen = UNSEEN["hopper-class"]
    with generation.assumed(unseen):
        op, ba = _forward_call(SHAPES["interpreted"], 128, 128, residuals=template.Kept.SPLIT)
        picked = op.derived(ba, unseen)
        assert picked is not None and op.legal(ba, picked, unseen)
    _check_forward("causal", jnp.bfloat16, SHAPES["interpreted"],
                        ((unseen, template.Kept.NONE, None), (unseen, template.Kept.SPLIT, None)),
                        natural=False, interpret=True)
    _check_backward("causal", SHAPES["interpreted"], ((unseen, None),), interpret=True)


@INTERPRETS
def test_the_backward_is_on_par_under_every_score_hook_interpreted():
    """Hooked backward under every score parameter kind, a custom VJP and a row-indexed bias in one hook
    (`COMBINED_HOOKS['every-kind']`) on sm90's default and accurate and sm80's default schedules, so each
    schedule takes each kind's parameter gradient."""
    _check_hooked_backward("every-kind", interpret=True,
                           arms=(("sm90", "default"), ("sm90", "accurate"), ("sm80", "default")))


@INTERPRETS
def test_streamed_shared_fused_and_fp16_hooked_backward_interpreted():
    """Producer-streamed key, tile and query parameters (`STREAMED_HOOKS`), batch-shared key and tile
    parameters, the one-launch hooked backward under softcap and sinks (fused and fused shared keys), and the
    fp16 hooked backward under softcap and sinks."""
    spans256 = template.spans(256, 256, 1, causal=True)
    stream_pins = (attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA),
                   attention_mosaic.BackwardTiles(64, 64, 2, 1, family=WGMMA, dkv_family=WGMMA))
    _check_spans("causal", spans256, (1, 256, 2, 1), interpret=True, backward=True, score=STREAMED_HOOKS,
                 pins=stream_pins, seeds=16)
    _check_hooked_backward("key-tile", interpret=True, shared=True,
                           arms=[(gen, "default") for gen in INTERPRETED_ON])
    for form in ("fused", "fused-shared-keys"):
        _check_hooked_backward("softcap-sinks", arms=(("sm90", form),), interpret=True,
                               width=FORM_WIDTHS.get(form, 64))
    _check_hooked_backward("softcap-sinks", interpret=True, dtype=jnp.float16,
                           arms=(("sm90", "default"), ("sm90", "accurate"), ("sm80", "default")))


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
    noted = [assembled.Binary(kernel_names.kernel_of(c.name)[0], c.launch, 168, 0, kind="mosaic_gpu",
                              caller=c.caller, notes=note) for c in calls]
    with generation.assumed("sm90"), refusals.scope():
        report.kept(first, relower=lambda: first, read=lambda executable: noted)
        misses = refusals.misses()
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
                    # Naming dKV's default stage count changes the schedule key, not either emitted walk.
                    cfg = attention_mosaic.BackwardTiles(64, 64, 2, 1, family=WGMMA,
                                                         dkv_stages=2 if layer else None)
                    with _pinned(backward=cfg):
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

    # Its rewalks named and completed the accurate forms', whose 16-bit walks rewalk
    # (`attention_mosaic.rescues`).
    with generation.run_precision(Numerics(forms="accurate")):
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


def _gated_output(gate):
    return template.Hooks(output=Hook(lambda out, g: out * jax.nn.sigmoid(g),
                                      (Side(gate, template.Kind.OUTPUT),)))


def _check_mixed_width_and_into_raw_scaled_guards():
    from dew.nn.kernels.templates import attention_mosaic_forward as mosaic_forward

    sm90 = targets.TARGETS["sm90"]
    spans = template.spans(4096, 4096, 2)
    operands = (_sd(2, 4096, 16, 64), _sd(2, 4096, 4, 64), _sd(2, 4096, 4, 128), _sd(2, 4096, 16, 128))
    c1 = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA)
    c2 = dataclasses.replace(c1, consumers=2)
    uniform = dataclasses.replace(c1, columns=64)
    main_mixed = dataclasses.replace(c1, columns=48)
    relaunch_mixed = dataclasses.replace(uniform, relaunch_columns=48)

    def traced_prims(tiles, *, bounded: bool):
        with generation.assumed("sm90"), _pinned(tiles):
            return _host_primitives(jax.make_jaxpr(lambda q, k, v, g: attention_mosaic.forward(
                q, k, v, spans, _gated_output(g), residuals=template.Kept.OUTPUT, bounded=bounded)
            )(*operands).jaxpr)

    for tiles in (uniform, main_mixed, relaunch_mixed):
        assert (jax.lax.cond_p in traced_prims(tiles, bounded=False)) == (tiles != uniform)
        assert (jax.lax.while_p in traced_prims(tiles, bounded=True)) == (tiles != uniform)

    q130, k128 = _sd(1, 130, 4, 128), _sd(1, 128, 4, 128)
    sp130 = template.spans(130, 128, 1)
    op_sc, args_sc = attention_mosaic._forward_call(
        q130, k128, k128, sp130, template.Hooks(), scale=None, natural=attention_mosaic.NATURAL, scaled=True)
    bound = functools.partial(op_sc.bind, *args_sc, residuals=template.Kept.NONE, interpret=False,
                              active=_sd(1, dtype=jnp.int32))
    raw192 = (_sd(1, 192, 4, 128),)
    bad_ba, ba192 = bound(into_raw=(_sd(1, 64, 4, 128),)), bound(into_raw=raw192)
    with generation.assumed("sm90"):

        assert not op_sc.legal(bad_ba, c1, sm90) and op_sc.derived(bad_ba, sm90) is None
        assert op_sc.legal(ba192, c1, sm90) and not op_sc.legal(ba192, c2, sm90)
        assert not op_sc.legal(ba192, main_mixed, sm90) and not op_sc.legal(ba192, relaunch_mixed, sm90)
        offered = []
        with refusals.scope():
            while (cfg := op_sc.remaining(ba192)) is not None and len(offered) < 3:
                assert mosaic_forward.scales_into(
                    op_sc, cfg, q130, k128, k128, sp130, template.Hooks(), None, raw192,
                    rows=False, target=sm90)
                offered.append(cfg)
                refusals.refuse_launch(op_sc, ba192, cfg, {"attention_forward"})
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


def test_a_call_stating_the_accurate_form_rescues_its_16_bit_forward_under_a_fast_run():
    """An H100's 16-bit Mosaic forward rescues its sums and folded logits past fp32's range where its call's
    form is the accurate one (`attention_mosaic.rescues`): stated on the call (`attention_route.attend`'s
    `accurate`) under the run's fast forms as under the run's accurate ones; a fast call takes none."""
    q = _sd(1, 512, 2, 64)
    spans = template.spans(512, 512, 1, causal=True)
    with generation.assumed("sm90"):
        for accurate in (False, True):
            with tuning.seen() as seen:
                jax.eval_shape(lambda q_, form=accurate: attention_route.attend(
                    q_, q_, q_, spans, natural=form, accurate=form), q)
            rescued = {found.op.rescued for found in seen
                       if isinstance(found.op, attention_mosaic.MosaicForward)}
            assert rescued == {accurate}, (accurate, rescued)


def test_a_forwards_natural_rescale_pays_its_compensation_only_where_its_call_states_the_accurate_form():
    """A natural-form fp32 forward's launch (which rescues its walks and stages its operands as bf16 parts),
    traced for a B200, under the run's fast forms: its kernel's arithmetic fewer where
    its call states the fast form than where it states the accurate one, whose rescales alone are compensated
    (`natural_carried`'s TwoSum and TwoProduct), where both took the compensated rescale (the derived forms'
    natural declaration, and an fp32 walk's accuracy read off its staged bf16 parts)."""
    from dew.nn import programs

    q = jax.ShapeDtypeStruct((1, 512, 2, 64), jnp.float32)
    spans = template.spans(512, 512, 1, causal=True)

    def arithmetic(*, accurate: bool) -> int:
        with generation.assumed("sm100"):
            traced = jax.make_jaxpr(lambda q_: attention_route.attend(q_, q_, q_, spans, natural=True,
                                                                      accurate=accurate))(q)
        bodies = [eq.params["jaxpr"] for eq in programs.equations(traced.jaxpr)
                  if eq.primitive in programs.NATIVE_KERNELS and eq.params.get("jaxpr") is not None]
        assert bodies, "the call launches a kernel"
        return sum(inner.primitive.name in ("add", "sub", "mul") for body in bodies
                   for inner in programs.equations(getattr(body, "jaxpr", body)))

    fast, accurate = arithmetic(accurate=False), arithmetic(accurate=True)
    assert fast < accurate, (fast, accurate)


def test_a_wide_inference_forwards_output_chunks_are_written_within_its_stores_barriers():
    """Row 17653's sibling: an H100's width-256 inference forward, its sums finished 64 columns at a time
    (`_store_chunked_output`) and staged through one wider stage: each chunk written ordered within the
    store's one barrier and commit (`stores.StagedWriter.ordered`, `Family.stage_output`), so its kernel
    binds no plain store of a chunk into shared memory, whose two Pallas barriers each chunk met inside the
    store's own (the duplicates removed from the recurrence's checkpoint writer)."""
    from dew.nn import programs

    q, k = _sd(1, 1024, 4, 256), _sd(1, 1024, 2, 256)
    spans = template.spans(1024, 1024, 1, causal=True)
    with generation.assumed("sm90"):
        traced = jax.make_jaxpr(lambda q_, k_, v_: attention_mosaic.forward(
            q_, k_, v_, spans, None, residuals=template.Kept.NONE))(q, k, k)
    bodies = [eq.params["jaxpr"] for eq in programs.equations(traced.jaxpr)
              if eq.primitive in programs.NATIVE_KERNELS and eq.params.get("jaxpr") is not None]
    assert bodies, "the forward launches a kernel"
    written = [(eq.primitive.name, eq.invars[1].aval.shape) for body in bodies
               for eq in programs.equations(getattr(body, "jaxpr", body))
               if eq.primitive.name in ("swap", "store") and len(eq.invars) > 1
               and getattr(eq.invars[1].aval, "dtype", None) == jnp.bfloat16
               and eq.invars[1].aval.shape[-1:] == (64,)]
    assert written and all(name == "store" for name, _ in written), written


@INTERPRETS
def test_lowered_once_holds_no_call_arrays_and_in_place_scaled_guards_interpreted():
    """Rows 2440/2808/15740/15938: `lowered_once` drops call arrays, in-place scaled guard emits no host
    sync `cond`, declines mixed-width/incompatible raw storage, and matches ordinary & extreme values; the
    guard the accurate forms', whose 16-bit walks rescue (`attention_mosaic.rescues`)."""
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
        q_a, k_a = _sd(b, t, h, d), _sd(b, t, kv, d)
        with generation.assumed(gen), generation.run_precision(Numerics(forms="accurate")):
            tgt = generation.gpu_target()
            assert not attention_mosaic.streams(q_a, tgt)
            traced = jax.make_jaxpr(lambda q, k, v, g, sp_=sp, r_=kept, gt=gated: attention_mosaic.forward(
                q, k, v, sp_, _gated_output(g) if gt else None, residuals=r_))(q_a, k_a, k_a, q_a)
            in_place = tgt.launch_seconds is not None and t >= 4096
        prims = _host_primitives(traced.jaxpr)
        assert jax.lax.cond_p not in prims and (jax.lax.while_p not in prims) == in_place
        assert not [e for e in _unconditional_host_eqns(traced.jaxpr)
                    if e.primitive is jax.lax.select_n_p
                    and getattr(e.outvars[0].aval, "size", 0) >= b * t * h * d]

    with generation.run_precision(Numerics(forms="accurate")):
        _check_mixed_width_and_into_raw_scaled_guards()


@INTERPRETS
def test_in_place_and_mixed_width_scaled_forward_values_interpreted():
    """Row 15740: in-place uniform (`Kept.NONE` and gated `Kept.OUTPUT`) and out-of-place mixed-width scaled
    launches leave ordinary outputs untouched and match direct scaled / 2^64-rescaled outputs on extremes."""
    for columns, keys, width, dv in ((None, 128, 64, 64), (64, 128, 128, 128), (48, 64, 64, 128)):
        tiles = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=columns)
        q, k, v, gate = _drawn((1, 64, 2, 2), jnp.bfloat16, width, keys, dv)(7)
        # The accurate form's, which rescues sums past fp32's range (`rescues`); a fast form's 16-bit walk
        # takes none, FlashAttention's way.
        forward = functools.partial(attention_mosaic.forward, spans=template.spans(64, keys, 1),
                                    hooks=_gated_output(gate) if columns else None, interpret=True,
                                    residuals=template.Kept.OUTPUT if columns else template.Kept.NONE,
                                    accurate=True)

        def output(*args, call=forward, kept=columns, **options):
            result = call(*args, **options)
            return np.asarray(result[0] if kept else result, np.float32)

        with _device(interpret=True), _pinned(tiles):
            np.testing.assert_array_equal(output(q, k, v), output(q, k, v, bounded=True))
            cols = jnp.linspace(1.8, 3.0, dv, dtype=jnp.float32).astype(jnp.bfloat16)
            q = q.at[:, :, 0].set(0).at[:, :, 0, 0].set(1024)
            k = k.at[:, :, 0].set(0).at[:, :2, 0, 0].set(2048)
            v = v.at[:, :, 0].set(0).at[:, :2, 0, :].set(cols * jnp.bfloat16(1e38))
            extreme = output(q, k, v)[:, :, 0]
            assert np.all(np.isfinite(extreme))
            np.testing.assert_array_equal(extreme, output(q, k, v, scaled=True)[:, :, 0])
            small = output(q, k, v * jnp.bfloat16(2.0 ** -64))[:, :, 0]
            np.testing.assert_array_equal(extreme, small * np.float32(2.0 ** 64))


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
    _check_backward("causal", (2, 128, 4, 2), [(small_l2, pin) for pin in pins],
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
    _check_forward("causal", jnp.bfloat16, SHAPES["compiled"],
                   (("sm90", template.Kept.NONE, _form_tiles("sm90")),),
                   natural=False, interpret=False, width=width, value_width=value_width)


@ON_HOPPER
@pytest.mark.parametrize(("width", "value_width"), HEAD_WIDTHS)
def the_backward_is_on_par_at_head_widths_on_an_h100(width, value_width):
    _check_backward("causal", SHAPES["compiled"], (("sm90", None),), interpret=False,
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
    _check_backward("causal", (2, 64, 4, 2), (("sm90", "default"),), interpret=False, keys=256)


@ON_HOPPER
@pytest.mark.parametrize("form", ["default", "accurate"])
@pytest.mark.parametrize("hooks", BACKWARD_HOOKS)
def the_backward_is_on_par_under_every_score_hook_on_an_h100(hooks, form):
    _check_hooked_backward(hooks, form=form, interpret=False)
