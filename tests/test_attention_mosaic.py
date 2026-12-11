"""The attention template's Mosaic GPU mainloop on the wgmma family
(dew.nn.kernels.templates.attention_mosaic): its forward and its backward in both forms, check 1
(`reference_error.assert_as_exact`) against the template's reference over ordinary draws, under Mosaic GPU's
interpreter on the CPU (as an H100's launches, `generation.assumed`) and compiled on an H100. The interpreter
is coverage, not proof (it treats wgmma_wait as a no-op and takes the register operand's product as a dot);
the GPU gate runs the compiled kernels. Its backward reads its own training forward's residuals (its split
sums), and the Triton mainloop's, as the route feeds them. Its configs are its Template implementations'
(`MosaicForward`, `MosaicBackward`): generated from the family's facts and the call's extents and fitted to
the device's, a site pinning one where it names a schedule (`tuning.pinned`)."""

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

# The node's generation in a GPU tier part's prepare (`here`), so its cells prepare where their run runs them.
ON_HOPPER = pytest.mark.skipif(here() != "sm90", reason="runs the sm90 mainloop compiled, on an H100")
ON_BLACKWELL = pytest.mark.skipif(here() != "sm100", reason="runs the sm100 mainloop compiled, on a B200")
CALLS = {"full": {}, "causal": {"causal": True}}
"""The call forms the mainloop takes."""
SHAPES = {"interpreted": (1, 160, 2, 1), "compiled": (2, 400, 4, 2)}
"""Rows, tokens (not whole tiles, so the call pads, over more than one key tile past the keys where a
program's two consumers pad it to 128), query and key heads (grouped), interpreted on the CPU and compiled
on an H100."""
SEEDS = 8
"""Draws a case takes, check 1's fewest (`reference_error.seeds_for`): it bounds the worst row over them
against the reference's own."""
ALL_HOOKS_SEEDS = 32
"""The draws of a site with every hook at once (`test_attention_triton.ALL_HOOKS_SEEDS`)."""
BACKWARD_HOOKS = list(SCORE_HOOKS)
"""The backward's score hooks: every one the backward differentiates (`test_attention_triton.SCORE_HOOKS`),
the hook indexed off the query's coordinates' column, which forms a unit axis, among them (ledger 1428)."""
FORWARD_HOOKS = {**{name: (SCORE_HOOKS[name], False) for name in BACKWARD_HOOKS if name != "custom-vjp"},
                 "gate": ((), True),
                 "all": (("softcap", "custom", "sinks", "alibi", "temperature", "key", "tile"), True)}
"""The forward's hooks: each score hook the backward differentiates (`test_attention_triton.SCORE_HOOKS`:
every kind of parameter, the initial state as sinks or a resumed partial), an output gate, and all at once;
each `(score hooks, gate)`. A softcap through a custom VJP lowers the softcap's own forward program, so its
forward is the softcap's cell, its backward its own (`BACKWARD_HOOKS`), and `all` takes it."""
HOOK_FORMS = {"bfloat16": (jnp.bfloat16, False), "float16": (jnp.float16, False),
              "bfloat16-natural": (jnp.bfloat16, True), "float16-natural": (jnp.float16, True)}
"""The hooked forward's dtypes and forms: the fold and natural logits over both 16-bit dtypes."""
WGMMA = mosaic_sm90.WGMMA.name
"""An H100's warpgroup MMA layout with a producer, the tiles' family where a site states its own."""
INTERPRETED_ON = {"sm90": WGMMA, "sm80": "mma.sync"}
"""The GPUs an interpreted cell runs as (`_device`), each family's own walk: an H100's warpgroup MMA and an
A100's mma.sync (an interpreted check of one family alone left the A100's backward unchecked on a CPU). A cell
of one family's mechanism names its GPU itself; the others pass `INTERPRETED_ON` as shared arms."""
_INTERPRETED = contextvars.ContextVar("interpreted_on", default="sm90")
FED = {"dkv_family": "wgmma.fed", "dkv_consumers": 2}
"""The dK/dV launch on an H100's layout whose consumers feed their rings, its two consumers splitting each
slot's queries (`attention_mosaic_program.split_queries`), as the derivation takes it."""
BACKWARD_FORMS = ("default", "fused", "fused-pairs", "fused-keys-first", "fused-shared-keys", "accurate")
"""The backward's forms (`_backward_form`): the fast in two launches and in one each way, and the
accurate."""
WGMMA_FORMS = ("fused", "fused-pairs", "fused-keys-first", "fused-shared-keys")
"""The backward's forms on an H100's layouts alone: its one launch, whose tile of the call forms an A100's
registers hold at no extent (64 x 64 holds 258 a thread, 32 x 128 in two column halves 258, et-a100bwd2),
of one consumer or two over a key pair (sharing each tile's dQ by its columns where its call admits it,
`attention_mosaic_program.dq_shared`), and `FED`'s fed consumers and its shared keys, which an A100's
mma.sync, one warpgroup, takes none of."""
HOOKED_FORMS = ("default", "accurate")
"""The forms every hooked call takes: its fast form's one launch takes a hook of no parameters, an initial
state or a draw alone."""
WALKED_CASES = ("full", "causal", "causal-window", "documents", "cross-causal-lengths-starts", "block-causal",
                "valid", "widest-window", "runs", "runs-documents-valid")
"""The call forms a one-launch walk (`WGMMA_FORMS`) is checked over: one of each mechanism its block map and
masks meet (`attention.block_map`, `algebra.seen`), whole tiles, causality's diagonal, a window's band,
documents' ids, another sequence's documents aligned with key lengths and starts, block groups, key validity
and its empty rows, a window at int32's largest, and runs alone and beside documents and validity; every
other call form combines them, each checked on an H100's two launches' walks and its accurate form's."""

FORM_WIDTHS = {"fused-keys-first": 64, "fused-shared-keys": 128}
"""The head width a backward form takes where the checks' own (128, a call form's 64) is not one it holds:
the keys-first one launch holds width 64 alone (its dK, dV and dQ tiles past a consumer's registers at
128), the shared keys' consumers 128 and wider (each its share of the columns whole swizzled rows)."""


def _backward_form(form: str, generation_name: str | None = None
                   ) -> tuple[bool, attention_mosaic.BackwardTiles | None]:
    """The backward form `form` names, `(accurate, config)`: two launches, the dQ launch one consumer's
    beside a producer and the keys-first dK/dV launch two consumers sharing a key block (`FED`), the
    accurate form's at its derivation's tiles (None) or its sums in two column halves where it is
    `accurate-halves` (a width split's, `BackwardTiles.columns`); or the fast form's one launch (`fused`),
    queries first on the dQ launch's layout, of two consumers over a key pair (`fused-pairs`, each tile's dQ
    shared by its columns where its call admits it: `attention_mosaic_program.dq_shared`), or keys first
    on `FED`'s (`fused-keys-first`), each consumer
    64 of a slot's 128 queries, or queries first over keys its two consumers share on `FED`'s layout
    (`fused-shared-keys`); or the fast form at its derivation's tiles (`derived`)."""
    family = INTERPRETED_ON[generation_name or _INTERPRETED.get()]
    if family != WGMMA:
        # An A100's forms: its own layout's two launches, the accurate and the derived.
        if form in WGMMA_FORMS:
            raise ValueError(f"{form} is an H100's layout's form alone")
        if form in ("default", "accurate", "derived"):
            # Its derived tiles, which its registers hold (a 64 x 64 tile of the call forms' at one column
            # block holds 280 a thread, past its 255).
            return form == "accurate", None
        # Its layout's narrow form in two column halves (`BackwardTiles.narrow`).
        return True, attention_mosaic.BackwardTiles(64, 64, 2, 1, columns=2, family=family, narrow=True)
    if form == "fused":
        return False, attention_mosaic.BackwardTiles(64, 64, 2, 1, fused=True, family=WGMMA)
    if form == "fused-pairs":
        return False, attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family=WGMMA)
    if form == "fused-shared-keys":
        return False, attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family=FED["dkv_family"],
                                                     shared_keys=True)
    if form == "fused-keys-first":
        return False, attention_mosaic.BackwardTiles(128, 64, 2, 1, fused=True, family=WGMMA, **FED)
    if form == "accurate":
        # Its derivation's: two launches, its dK/dV programs' column shares its dQ's two sums' choice.
        return True, None
    if form == "derived":
        return False, None
    columns = 2 if form == "accurate-halves" else 1
    return form != "default", attention_mosaic.BackwardTiles(64, 64, 2, 1, columns=columns, family=WGMMA,
                                                             **FED)


def _form_tiles(generation_name: str | None = None) -> attention_mosaic.Tiles:
    """The call forms' tiles on `generation_name`'s family (the interpreted cell's where None,
    `INTERPRETED_ON`): the template core's 100 queries over 96 keys (`test_attention_template.CASES`) in a
    pair of query blocks over two key tiles, so a block's spans begin and end within the keys it streams; an
    H100's pair two consumers' blocks, an A100's one consumer's each (mma.sync's one warpgroup)."""
    family = INTERPRETED_ON[generation_name or _INTERPRETED.get()]
    return attention_mosaic.Tiles(64, 64, 2, 2 if family == WGMMA else 1, family=family)
HEAD_WIDTHS = ((64, 128), (128, 64), (80, 48), (32, 32), (192, 160))
"""The (query, value) head widths the forward and the backward are checked at (kernel-templates.md §A row
23's 32 to 256): a value wider than its query, a narrower one, both off a power of two (80 and 48 pad to 128
and 64, `attention.padded_call`), the narrowest, and both past 128 off a power of two (192 and 160 pad to
256); 256 itself the wide backward's site below."""


def _drawn(shape: tuple[int, int, int, int], dtype, width: int = 128, keys: int | None = None,
           value_width: int | None = None):
    """A draw `(query, key, value, dout)` of unit Gaussians at `shape` (its keys `keys`, else its tokens) in
    `dtype`, by seed: the query and key `width` wide, the value and its cotangent `value_width` (`width` where
    None)."""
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
    """The GPU this cell runs as interpreted (`_device`, `_form_tiles`, `_backward_form`): its parameter's,
    an H100 where it has none."""
    generation_name = getattr(request, "param", "sm90")
    token = _INTERPRETED.set(generation_name)
    yield generation_name
    _INTERPRETED.reset(token)


def _device(interpret: bool, target: targets.GpuTarget | None = None):
    """The device a site's launches are sized and run for: interpreted on the CPU, which has no instruction
    family of its own, `target`'s facts and bundles, run where the process places them (where None, the GPU
    the interpreted cell runs as, `INTERPRETED_ON`; `generation.assumed`'s `interpreted`); the process's own
    compiled."""
    return _device_at(interpret, target or _INTERPRETED.get())


def _device_at(interpret: bool, where: targets.GpuTarget | str):
    """`_device` at `where`, resolved before an arm reads it: an arm a GPU's prepare compiles states what it
    computes (`truths_ahead.arm_role`), which a context variable it reads has no form of (row 12497)."""
    return generation.assumed(where, interpreted=True) if interpret else contextlib.nullcontext()


def _pinned(forward: attention_mosaic.Tiles | None = None,
            backward: attention_mosaic.BackwardTiles | None = None):
    """The launches pinned to `forward`'s and `backward`'s configs where given (`tuning.pinned`), each
    else at the cost model's pick."""
    pins = {attention_mosaic.MosaicForward: forward, attention_mosaic.MosaicBackward: backward}
    return tuning.pinned({op: config for op, config in pins.items() if config is not None})


def _where_name(where: targets.GpuTarget | str) -> str:
    return where.generation if isinstance(where, targets.GpuTarget) else str(where)


def _check_forward_each(call: str, dtype, shape,
                        arms: Sequence[tuple[targets.GpuTarget | str, template.Kept,
                                             attention_mosaic.Tiles | None]], *,
                        natural: bool, interpret: bool, width: int = 128, value_width: int = 128,
                        drop: bool = False, query_scale: float = 1.0, sinks: bool = False,
                        rounds: float | None = None):
    """`_check_forward` across one or more `(target, training, tiles)` arms sharing one reference and float64
    truth per draw."""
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
            hooks = template.Hooks(initial=template.sinks(jnp.linspace(-1.0, 1.0, shape[2]), shape[0],
                                                          shape[1], value_width))
        return spans, hooks

    arm_keys = [f"{_where_name(where)}-{training.name.lower()}" for where, training, _ in arms]

    def ours(query, key, value, dout):
        del dout
        spans, hooks = setup()
        results = {}
        for key_name, (where, training, tiles) in zip(arm_keys, arms, strict=True):
            with _device_at(interpret, where), _pinned(tiles):
                out = attention_mosaic.forward(query, key, value, spans, hooks, natural=natural,
                                               residuals=training, interpret=interpret)
            results[key_name] = out if training is template.Kept.NONE else out[0]
        return results[arm_keys[0]] if len(arms) == 1 else results

    def reference(query, key, value, dout):
        del dout
        spans, hooks = setup()
        ref = template.reference(query, key, value, spans, hooks)
        return ref if len(arms) == 1 else dict.fromkeys(arm_keys, ref)

    training_tag = arms[0][1].name.lower() if len(arms) == 1 else "+".join(arm_keys)
    assert_as_exact(jax.jit(ours), jax.jit(reference), draw,
                    f"mosaic {training_tag} forward {call} {jnp.dtype(dtype).name} "
                    f"natural {natural} widths {width} {value_width} drop {drop}", seeds=SEEDS)


def _check_forward(call: str, dtype, shape, *, natural: bool, interpret: bool, width: int = 128,
                   value_width: int = 128, tiles: attention_mosaic.Tiles | None = None,
                   training: template.Kept = template.Kept.NONE, target: targets.GpuTarget | None = None,
                   drop: bool = False, query_scale: float = 1.0, sinks: bool = False,
                   rounds: float | None = None):
    """The forward, or with `training` (what it keeps, `template.Kept`) the training forward's output, over
    the call form `call` of `shape`,
    its query and key heads `width` wide and its value heads `value_width`, at `tiles` (the default when
    None), with `drop` under probability dropout at `DROP_RATE` (`_dropping`), with `sinks` a sink a query
    head (`template.sinks`, the initial state), its queries drawn times `query_scale` (a power of two,
    exact), with `rounds` its weights rounded to a quantized model's codes (`template.Hooks.rounds`)."""
    where = target or _INTERPRETED.get()
    _check_forward_each(call, dtype, shape, ((where, training, tiles),), natural=natural, interpret=interpret,
                        width=width, value_width=value_width, drop=drop, query_scale=query_scale,
                        sinks=sinks, rounds=rounds)


DROP_RATE = 0.25
"""The probability a dropping check drops an entry at."""


def _dropping(shape) -> template.Hooks:
    """Hooks of probability dropout alone at `DROP_RATE` for a call of `shape` `[B, Q, H, D]`, each batch row
    and query head its own global index, the seed fixed."""
    return template.Hooks(drop=template.Dropout(
        jax.random.bits(jax.random.PRNGKey(7), (2,), jnp.uint32), jnp.arange(shape[0], dtype=jnp.int32),
        jnp.arange(shape[2], dtype=jnp.int32), DROP_RATE))


def _check_spans_each(label: str, spans: template.KeySpans | Callable[[], template.KeySpans], shape,
                      arms: Sequence[tuple[targets.GpuTarget | str, str]], *,
                      interpret: bool, backward: bool = False, include_forward: bool = False,
                      score: tuple = (), gate: bool = False, dtype=jnp.bfloat16, natural: bool = False,
                      seeds: int | None = None, width: int = 64, param_rows: int | None = None,
                      pins: tuple | None = None, routed: bool = True, keys: int | None = None,
                      precision: str | None = None):
    """`_check_spans` over one or more `(target, form)` arms: shares one `Kept.SPLIT` training forward per
    target family and one reference, float64 truth, and `_gradient_terms` across all arms."""
    rows, queries, heads, _ = shape
    make_spans = spans if callable(spans) else (lambda: spans)
    if keys is not None:
        keys_count = keys
    else:
        assert isinstance(spans, template.KeySpans)
        keys_count = spans.keys
    score_mod, kinds, draw_hooks = score_hooks(score, queries, keys_count, width,
                                               rows=rows if param_rows is None else param_rows, heads=heads)
    draw_operands = _drawn(shape, dtype, width=width, keys=keys_count)

    def draw(seed):
        return *draw_operands(seed), *draw_hooks(seed)

    def hooked(params, initial):
        output = hooks_for(HOOKS["gate" if gate else "none"], queries, width, gate_of(queries, width))
        sides = tuple(Side(value, kind) for value, kind in zip(params, kinds, strict=True))
        return template.Hooks(score=Hook(score_mod, sides), initial=initial, output=output.output)

    arm_keys = [f"{_where_name(where)}-{form}" if backward else _where_name(where) for where, form in arms]
    grouped: dict[targets.GpuTarget | str, list[tuple[str, bool, attention_mosaic.Tiles | None,
                                                      attention_mosaic.BackwardTiles | None]]] = {}
    for key_name, (where, form) in zip(arm_keys, arms, strict=True):
        gen_name = where if isinstance(where, str) and where in INTERPRETED_ON else _INTERPRETED.get()
        accurate, config = _backward_form(form, gen_name)
        fwd_pin = (pins[0] if pins is not None
                   else (_form_tiles(gen_name) if width == 64 and not (backward and score) else None))
        bwd_pin = pins[1] if pins is not None else config
        grouped.setdefault(where, []).append((key_name, accurate, fwd_pin, bwd_pin))

    def ours(query, key, value, dout, params, initial):
        built_spans = make_spans()
        hooks = hooked(params, initial)
        stated = contextlib.nullcontext() if precision is None else jax.default_matmul_precision(precision)
        results = {}
        for where, entries in grouped.items():
            with _device_at(interpret, where), stated:
                if not backward:
                    for key_name, _, fwd_pin, bwd_pin in entries:
                        with _pinned(fwd_pin, bwd_pin):
                            results[key_name] = attention_mosaic.forward(
                                query, key, value, built_spans, hooks, natural=natural, interpret=interpret)
                else:
                    with _pinned(entries[0][2]):
                        fwd_out = (attention_mosaic.forward(
                            query, key, value, built_spans, hooks, natural=natural, interpret=interpret)
                            if include_forward else None)
                        residuals = attention_mosaic.forward(
                            query, key, value, built_spans, hooks, natural=natural,
                            residuals=template.Kept.SPLIT, interpret=interpret)[1:]
                    pulled = attention_route.backward if routed else attention_mosaic.backward
                    for key_name, accurate, fwd_pin, bwd_pin in entries:
                        with _pinned(fwd_pin, bwd_pin):
                            grads = pulled(query, key, value, built_spans, hooks, dout, residuals=residuals,
                                           accurate=accurate, interpret=interpret)
                        got = (grads.query, grads.key, grads.value,
                               floating(grads.score_params, params), grads.initial)
                        results[key_name] = (fwd_out, *got) if include_forward else got
        return results[arm_keys[0]] if len(arms) == 1 else results

    def reference_one(query, key, value, dout, params, initial):
        built_spans = make_spans()
        if not backward:
            return template.reference(query, key, value, built_spans, hooked(params, initial))

        def attend(query, key, value, params, initial):
            return template.reference(query, key, value, built_spans, hooked(params, initial))

        out, pull = jax.vjp(attend, query, key, value, params, initial)
        dq, dk, dv, dparams, dinitial = pull(dout)
        got = (dq, dk, dv, floating(dparams, params), dinitial)
        return (out, *got) if include_forward else got

    def hook_reference(query, key, value, dout, params, initial):
        built_spans = make_spans()
        _, pull = jax.vjp(lambda p, init: template.reference(query, key, value, built_spans, hooked(p, init)),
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
    """The forward, or the backward in the form `form` names (`_backward_form`), over `spans` at `_form_tiles`
    (64 wide) under the score hooks `score` (`test_attention_triton.score_hooks`, their parameters and
    initial state drawn with the operands) and with `gate` an output gate (`hooks_for`), draws of `shape`
    (rows, queries, query and key heads, four and two under a hook) over the spans' keys in `dtype`, heads
    `width` wide, the forward's logits `natural` or folded. The backward differentiates the queries, keys,
    values, the hook's parameters and the initial state, over `seeds` draws where given (the site's own,
    else the template site's); its launches at the forward's and backward's configs `pins` where given
    (`_pinned`), interpreted for `target` where given (`_device`), the backward the one the route takes
    where `routed`, else this mainloop's (a TPU core's, which the route's CUDA facts do not read); the native
    arm alone at `precision` where given (`jax.default_matmul_precision`), the reference at the suite's."""
    where = target or _INTERPRETED.get()
    _check_spans_each(label, spans, shape, ((where, form),), interpret=interpret, backward=backward,
                      include_forward=include_forward, score=score, gate=gate, dtype=dtype, natural=natural,
                      seeds=seeds, width=width, param_rows=param_rows, pins=pins, routed=routed, keys=keys,
                      precision=precision)


def _check_hooks(hooks: str, dtype, natural: bool, *, interpret: bool,
                 generations: Sequence[str] | None = None):
    """The forward under the hooks `FORWARD_HOOKS[hooks]` over the template core's causal packed documents
    under a window (`test_attention_triton`'s hook site): a single hook over both rows, so each kind of
    parameter is read at a second row; several at once interpreted over the first row alone (its three
    documents and its padding: their 32 draws over a second row took the interpreter past the CPU suite's
    120 s target, row 2196), compiled over both."""
    case = CASES["causal-documents-window"]
    queries, keys = core_geometry(case)
    score, gate = FORWARD_HOOKS[hooks]
    rows = 1 if interpret and len(score) + gate > 1 else ROWS
    targets_ = generations or (_INTERPRETED.get(),)
    _check_spans_each(
        "causal-documents-window", functools.partial(_document_spans, case, queries, keys, rows),
        (rows, queries, 4, 2), [(gen, "default") for gen in targets_], interpret=interpret,
        score=score, gate=gate, dtype=dtype, natural=natural, keys=keys)


def _document_spans(case: dict, queries: int, keys: int, rows: int) -> template.KeySpans:
    """Build `template.spans` for the first `rows` of `case` lazily inside a check-1 site."""
    called = {name: value[:rows] if hasattr(value, "shape") else value
              for name, value in arguments(case).items()}
    return template.spans(queries, keys, rows, **called)


STREAMED_HOOKS = {"key-bias": ("key",), "tile-bias": ("tile",), "query-bias": ("query",)}
"""Score hooks whose parameters ride a producer's streams (`attention_mosaic_program.riding`): a key's and a
tile's the keys' in the forward and dQ, a tile's (keys first) and a query's the queries' in dK/dV; an additive
query bias, whose dK/dV holds one varying tile where a temperature's holds two, the query's that fits one
consumer's registers."""


@INTERPRETS
def test_a_hooks_streamed_parameters_hold_check_1_through_the_rings_rotations_interpreted():
    """The forward and the backward under a score hook whose parameters ride the producer's streams
    (`STREAMED_HOOKS`; a walk's held ones, a query's in the forward and dQ and a key's in dK/dV, beside them),
    over 256 causal tokens (four 64-token tiles a walk at most, its two-stage rings each slot read twice), at
    wgmma's tiles, the forward on two consumers and the backward on one (on two a tile bias's held 244
    registers, past a thread's 240, at 64 x 64), dK/dV on the producer's rings too
    (`BackwardTiles.dkv_family`): on par with the reference (check 1)."""
    spans = template.spans(256, 256, 1, causal=True)
    pins = (attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA),
            attention_mosaic.BackwardTiles(64, 64, 2, 1, family=WGMMA, dkv_family=WGMMA))
    for hooks in STREAMED_HOOKS:
        _check_spans("causal", spans, (1, 256, 2, 1), interpret=True, backward=True,
                     score=STREAMED_HOOKS[hooks], pins=pins)


INTERPRETED_HOOK_SITES = {"none": ((1, 2, 1), 8), "alibi": ((1, 2, 1), 128), "key-bias": ((1, 2, 1), 16),
                          "custom-vjp": ((1, 2, 1), 8), "softcap": ((1, 2, 1), 8), "sinks": ((1, 4, 2), 16),
                          "temperature": ((1, 2, 1), 8), "tile-bias": ((1, 2, 1), 8),
                          "resumed": ((1, 2, 1), 128), "softcap-sinks-alibi": ((2, 2, 1), 128),
                          "row-indexed": ((1, 2, 1), 8), "band-bias": ((2, 2, 1), 8)}
"""The interpreted hooked backward's site under each hook: its rows, query heads and key heads, and its
seeds, sized by `seeds_for` at that shape (the reference against itself), never the compiled site's. The
claim interpreted is the hooked backward lowering and computing the template's gradients, so each site
keeps its paths: the first row's three documents and its padding, their boundaries inside key blocks, two
key blocks a query, more query heads than key heads, and the hook's every mode. Of the shapes that keep
them, each takes the fewest seeds times the interpreter's seconds a seed (a row of two heads 1.9 s, of four
3.8 s, two rows of four 7.5 s): a head's ALiBi slope or sink is one value a draw, so those hooks' seeds
grow as heads shrink. The H100 site (`_check_hooked_backward`, compiled) keeps the template site's shape
and seeds, at full resolution."""


def _check_hooked_backward(hooks: str, *, form: str = "default", interpret: bool, width: int = 64,
                           shared: bool = False, dtype=jnp.bfloat16,
                           arms: Sequence[tuple[str, str]] | None = None):
    """The backward in the form `form` names (or over `arms` of `(generation, form)`) under the score hook
    `SCORE_HOOKS[hooks]` over the template core's causal packed documents under a window (`_check_hooks`'
    site), heads `width` wide, in `dtype`: the gradients of the queries, keys, values, of the hook's
    parameters and of the initial state. Interpreted, at the hook's own site (`INTERPRETED_HOOK_SITES`, an
    fp16 call's `INTERPRETED_FP16_SITES`); with `shared` over two rows, the hook's parameters one every row
    shares."""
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
    """`_check_spans_each` over the template core's call form `case` (`test_attention_template.CASES`, or its
    calls over runs, `RUN_CASES`), two query heads a key head, the backward in the form `form` names (or
    `arms` of `(generation, form)` sharing forward residuals and reference): over one key head interpreted,
    two compiled."""
    call = CASES[case] if case in CASES else RUN_CASES[case]
    queries, keys = core_geometry(call)
    heads = (2, 1) if interpret else (4, 2)
    chosen = arms or ((_INTERPRETED.get(), form),)
    resolved_width = width if width is not None else FORM_WIDTHS.get(chosen[0][1], 64)
    _check_spans_each(case, lambda: template.spans(queries, keys, ROWS, **arguments(call)),
                      (ROWS, queries, *heads), chosen, interpret=interpret, backward=backward,
                      width=resolved_width, keys=keys)

def _check_backward_each(call: str, shape,
                         arms: Sequence[tuple[targets.GpuTarget | str,
                                              str | attention_mosaic.BackwardTiles | None]], *,
                         interpret: bool, keys: int | None = None, residuals_from=None,
                         config: attention_mosaic.BackwardTiles | None = None, width: int = 128,
                         value_width: int | None = None, spans: template.KeySpans | None = None,
                         drop: bool = False, kept: template.Kept = template.Kept.SPLIT, dtype=jnp.bfloat16):
    """`_check_backward` over one or more `(target, form_or_pin)` arms sharing one forward per target and one
    reference, float64 truth, and `_gradient_terms` across all arms."""
    keys = shape[1] if keys is None else keys
    make_spans = ((lambda: template.spans(shape[1], keys, shape[0], **CALLS[call])) if spans is None
                  else (lambda: spans))
    draw = _drawn(shape, dtype, width, keys=keys, value_width=value_width)
    # Another mainloop's forward keeps its split sums (its `residuals` True).
    trained = (functools.partial(attention_mosaic.forward, residuals=kept) if residuals_from is None
               else functools.partial(residuals_from, residuals=True))
    arm_keys = [f"{_where_name(where)}-{form}" for where, form in arms]
    grouped: dict[targets.GpuTarget | str, list[tuple[str, bool,
                                                      attention_mosaic.BackwardTiles | None]]] = {}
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
        built_spans = make_spans()
        hooks = _dropping(shape) if drop else None
        results = {}
        for where, entries in grouped.items():
            with _device_at(interpret, where):
                out, *kept_rows = trained(query, key, value, built_spans, hooks, interpret=interpret)
                # A kept output and its rows as a differentiated call keeps them (`OutputResiduals`).
                residuals = (template.OutputResiduals(out, *kept_rows[:2])
                             if kept is template.Kept.OUTPUT and residuals_from is None else tuple(kept_rows))
                for key_name, accurate, bwd_pin in entries:
                    with _pinned(backward=bwd_pin):
                        grads = attention_mosaic.backward(query, key, value, built_spans, hooks, dout,
                                                          residuals=residuals, accurate=accurate,
                                                          interpret=interpret)
                    results[key_name] = (grads.query, grads.key, grads.value)
        return results[arm_keys[0]] if len(arms) == 1 else results

    def reference_one(query, key, value, dout):
        built_spans = make_spans()
        hooks = _dropping(shape) if drop else None
        _, pull = jax.vjp(lambda q, k, v: template.reference(q, k, v, built_spans, hooks),
                          query, key, value)
        return pull(dout)

    reference = (reference_one if len(arms) == 1
                 else (lambda *inputs: dict.fromkeys(arm_keys, reference_one(*inputs))))
    terms_one = gradient_terms(make_spans)
    terms = (None if terms_one is None else terms_one if len(arms) == 1
             else (lambda *inputs: dict.fromkeys(arm_keys, terms_one(*inputs))))
    form_tag = arms[0][1] if len(arms) == 1 else "+".join(arm_keys)
    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, f"mosaic backward {call} {form_tag} {kept.name}",
                    seeds=SEEDS, terms=terms)


def _check_backward(call: str, shape, *, form: str | None, interpret: bool, keys: int | None = None,
                    residuals_from=None, target: targets.GpuTarget | None = None,
                    config: attention_mosaic.BackwardTiles | None = None, width: int = 128,
                    value_width: int | None = None, spans: template.KeySpans | None = None,
                    drop: bool = False, kept: template.Kept = template.Kept.SPLIT, dtype=jnp.bfloat16):
    """The backward in the form `form` names (`_backward_form`; None, the default form at `config`, else its
    derived one) over the call form `call` of `shape` (or `spans` where given; its keys `keys`, its query
    heads `width` wide and its value heads `value_width`) on `target` (`_device`), from the training
    forward's residuals at its pick: this mainloop's, those `kept` names (its anchor's split sums, or
    `template.Kept.OUTPUT`'s output, check 1 then judging D's rounding a term at a time), or
    `residuals_from`'s (another mainloop's `forward`, as the route feeds the Triton mainloop's), with `drop`
    under probability dropout (`_dropping`), on operands of `dtype`."""
    where = target or _INTERPRETED.get()
    _check_backward_each(call, shape, ((where, form),), interpret=interpret, keys=keys,
                         residuals_from=residuals_from, config=config, width=width, value_width=value_width,
                         spans=spans, drop=drop, kept=kept, dtype=dtype)


@INTERPRETS
@pytest.mark.parametrize("call", CALLS)
def test_the_backward_from_the_kept_output_is_on_par_interpreted(call):
    """The backward from a training forward that keeps its output for D (`template.Kept.OUTPUT`: the inference
    walk's rows, no anchor, `rowsum(dO ⊙ O)` of the rounded output, as FlashAttention's is), in two launches
    and in one: within check 1 of the reference from float64, its D's rounding judged a term at a time."""
    arms = (("sm90", "default"), ("sm90", "fused"), ("sm80", "default"))
    _check_backward_each(call, SHAPES["interpreted"], arms, interpret=True, kept=template.Kept.OUTPUT)


@INTERPRETS
@pytest.mark.parametrize("form", ["fused", "fused-shared-keys"])
def test_an_fp16_backward_in_one_launch_holds_check_1_interpreted(form):
    """An fp16 call's backward in the fast form's one launch (row 3886): its weights and score cotangents as
    two fp16 parts at each walk's running scale (`algebra.running_parts`), dV's and dK's accumulators taken
    to the new scale as it grows and back at the end, each tile's dQ by its own; every gradient the
    reference's (check 1), under the interpreter: each consumer its own keys, heads 64 wide, or two sharing
    a key block, each its share's exponents exchanged before its parts (`attention_mosaic_coop`), heads 128
    wide, where each launch's registers hold fp16's parts. (A dropping fp16 call takes no Mosaic walk at
    all: its dropping walk takes bf16 operands.)"""
    for call in CALLS:
        _check_backward(call, SHAPES["interpreted"], form=form, interpret=True, dtype=jnp.float16,
                        width=FORM_WIDTHS.get(form, 64))


@INTERPRETS
def test_a_tpu_cores_forward_and_backward_are_on_par_under_a_score_hooks_parameters_interpreted():
    """The forward, and the backward's every gradient, on a v5e's MXU under a score hook of a key's or a
    tile's parameter, each step reading its block where the core's one role walks (no producer: `riding`
    takes none), over 160 causal tokens at its derived configs, under Pallas TPU's interpreter: on par with
    the reference (check 1)."""
    spans = template.spans(160, 160, 1, causal=True)
    v5e = generation.gpu_target("v5e")
    for hooks in ("key-bias", "tile-bias"):
        _check_spans("causal", spans, (1, 160, 2, 1), interpret=True, backward=True, include_forward=True,
                     score=SCORE_HOOKS[hooks], pins=(None, None), target=v5e, routed=False)


@INTERPRETS
@pytest.mark.parametrize("call", [call for call in CALLS if call != "causal"])
def test_a_dropping_backward_is_on_par_over_every_call_interpreted(call):
    """The default backward of each call that drops, the dropout multipliers an operand of its derived tile
    cotangents: on par with the reference (check 1) on both families sharing one reference and truth."""
    _check_backward_each(call, SHAPES["interpreted"], [(gen, "default") for gen in INTERPRETED_ON],
                         interpret=True, drop=True)


HEAD_WIDTH_BATCHES = [((64, 128), (128, 64), (32, 32)), ((80, 48), (192, 160))]


@INTERPRETS
@pytest.mark.parametrize("widths", HEAD_WIDTH_BATCHES, ids=["pow2", "padded"])
def test_the_backward_is_on_par_at_head_widths_interpreted(widths):
    """The backward in its derived form of query heads `width` wide and value heads `value_width` over a
    causal call, under the interpreter on both families: dK and dV each at its own head width."""
    arms = [(gen, None) for gen in INTERPRETED_ON]
    for width, value_width in widths:
        _check_backward_each("causal", SHAPES["interpreted"], arms, interpret=True, width=width,
                             value_width=value_width)


@INTERPRETS
def test_paired_sm80_fused_backward_strips_wide_dq_across_consumers_interpreted():
    """Paired two-consumer `mma.sync` fused backward at width 128 strips dQ into two 64-column strips
    (`dq_strip_width`) and sums/adds each strip across both consumers (`CpAsync.added_across`), matching
    the float64 reference across signed random inputs on both column strips."""
    with generation.assumed("sm80"):
        sm80 = generation.gpu_target()
    pin = attention_mosaic.BackwardTiles(32, 32, 2, 2, fused=True, family="mma.sync")
    _check_backward("causal", (1, 96, 2, 1), form=None, interpret=True, width=128, value_width=128,
                    target=sm80, config=pin)


@INTERPRETS
def test_fast_fused_backward_prescales_ordinary_queries_before_launch():
    """Fast-form fused backward kernels (`attention_dkv_shared` and `attention_dkv_fused`) prescale bf16
    queries ahead of launch for ordinary power-of-two prescales in `[MIN_FUSED_PRESCALE, 1)`, leaving zero
    bf16 multiplies inside the traced Mosaic GPU kernel body while keeping tiny custom scales on the
    in-kernel path, deriving the Hopper dedicated TMA producer (`wgmma`) on shared-keys d256, staying on par
    with the float64 reference across separate- and shared-key fused launches (including runtime-masked
    documents), and preserving extreme subnormal-borderline query dK and a query's cotangents' bits below
    bf16's least subnormal under `accurate=True`."""
    from reference_error import equations

    spans = template.spans(4096, 4096, 1, causal=True)
    derived_by_width: dict[int, attention_mosaic.BackwardTiles] = {}
    for width, scale, expect_inner_bf16_mul, expected_name in (
            (256, None, False, "attention_dkv_shared"),
            (128, None, False, "attention_dkv_fused"),
            (128, 2.0 ** -16, True, "attention_dkv_fused")):
        q = jax.ShapeDtypeStruct((1, 4096, 16, width), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((1, 4096, 4, width), jnp.bfloat16)
        row = jax.ShapeDtypeStruct((1, 16, 4096), jnp.float32)
        idx = jax.ShapeDtypeStruct((1, 16, 4096), jnp.int32)
        split = template.Split(jax.ShapeDtypeStruct((1, 16, 4096, width), jnp.float32), row, row, row)
        with generation.assumed("sm90"):
            if width not in derived_by_width:
                op, ba = attention_mosaic.bind_backward(
                    q, k, k, spans, None, q, residuals=(row, row, idx, split), scale=scale, natural=False,
                    accurate=False)
                derived = op.derived(ba, generation.gpu_target())
                assert derived is not None, (width, scale)
                if width == 256:
                    assert derived.shared_keys and derived.family == "wgmma", derived
                derived_by_width[width] = derived
            with _pinned(backward=derived_by_width[width]):
                jaxpr = jax.make_jaxpr(
                    lambda q, k, v, do, r, s=scale: attention_mosaic.backward(
                        q, k, v, spans, None, do, residuals=r, scale=s, accurate=False))(
                    q, k, k, q, (row, row, idx, split)).jaxpr
        kernels = [eqn for eqn in equations(jaxpr)
                   if eqn.primitive.name in ("pallas_call", "core_map", "mpmd_map")]
        names = [kernel.params.get("name", "") for kernel in kernels]
        assert any(name.startswith(expected_name) for name in names), (width, scale, names)
        bf16_muls = [
            inner for kernel in kernels for inner in equations(kernel.params)
            if inner.primitive.name == "mul" and inner.outvars[0].aval.dtype == jnp.bfloat16
        ]
        assert bool(bf16_muls) is expect_inner_bf16_mul, (width, scale, bf16_muls)
    with generation.assumed("sm90"):
        sm90 = generation.gpu_target()
    _check_backward("causal", (1, 64, 2, 1), form="fused", interpret=True, width=64,
                    value_width=64, target=sm90)
    shared_config = attention_mosaic.BackwardTiles(
        64, 64, 2, 2, fused=True, shared_keys=True, family="wgmma")
    doc_spans = template.spans(
        64, 64, 1, segment_ids=jnp.where(jnp.arange(64) < 32, 0, 1)[None, :])
    _check_backward("causal", (1, 64, 2, 1), form=None, config=shared_config, interpret=True, width=128,
                    value_width=128, target=sm90)
    _check_backward("full", (1, 64, 2, 1), form=None, config=shared_config, interpret=True, width=128,
                    value_width=128, spans=doc_spans, target=sm90)
    with generation.assumed("sm80"):
        sm80 = generation.gpu_target()
    sm80_shared = attention_mosaic.BackwardTiles(
        64, 64, 1, 2, fused=True, shared_keys=True, family="mma.sync")
    _check_backward("causal", (1, 64, 2, 1), form=None, config=sm80_shared, interpret=True, width=256,
                    value_width=256, target=sm80)
    # Extreme subnormal-borderline query under scale=2^-8: accurate retains exact normal ±2^-124 dK.
    edge_spans = template.spans(64, 64, 1, causal=False)
    edge_q = jnp.zeros((1, 64, 1, 64), jnp.bfloat16).at[0, 0, 0, 0].set(jnp.bfloat16(2.0 ** -126))
    edge_k = jnp.zeros((1, 64, 1, 64), jnp.bfloat16)
    signs = jnp.where(jnp.arange(64) % 2 == 0, 1.0, -1.0).astype(jnp.bfloat16)
    edge_v = jnp.zeros((1, 64, 1, 64), jnp.bfloat16).at[0, :, 0, 0].set(signs)
    edge_do = jnp.zeros((1, 64, 1, 64), jnp.bfloat16).at[0, 0, 0, 0].set(jnp.bfloat16(2.0 ** 16))
    with generation.assumed(sm90, interpreted=True):
        edge_res = attention_mosaic.forward(
            edge_q, edge_k, edge_v, edge_spans, None, scale=2.0 ** -8, residuals=template.Kept.SPLIT,
            interpret=True)[1:]
        edge_grads = attention_mosaic.backward(
            edge_q, edge_k, edge_v, edge_spans, None, edge_do, residuals=edge_res, scale=2.0 ** -8,
            accurate=True, interpret=True)
    expected_dk = jnp.where(jnp.arange(64) % 2 == 0, 2.0 ** -124, -(2.0 ** -124)).astype(jnp.float32)
    assert jnp.allclose(edge_grads.key[0, :, 0, 0].astype(jnp.float32), expected_dk, rtol=0.0, atol=0.0)
    # Row 6639's case: a query over four keys alike, its score cotangents (2^-112 + 2^-135, 2^-112, -2^-111 -
    # 2^-135, 0), whose three bf16 parts at their own scale cut at bf16's least subnormal, over keys (2^30,
    # -2^30, 0, 0): dQ's first entry 2^-105 as float32's, 0 where the parts cut. Every operand a normal bf16
    # (the CPU interpreter flushes a subnormal one): the cotangents' tails are sums of dO's products.
    q, one = jnp.zeros((1, 1, 1, 64), jnp.bfloat16), template.spans(1, 4, 1)
    k = jnp.zeros((1, 4, 1, 64), jnp.bfloat16).at[0, :2, 0, 0].set(jnp.asarray([2.0**30, -2.0**30]))
    v = jnp.zeros_like(k).at[0, :3, 0, :2].set(
        jnp.asarray([[2.0**-110, 2.0**-110], [2.0**-110, 0], [-2.0**-109, -2.0**-110]]))
    dout = jnp.zeros_like(q).at[0, 0, 0, :2].set(jnp.asarray([1, 2.0**-23]))
    with generation.assumed(sm90, interpreted=True):
        kept = attention_mosaic.forward(q, k, v, one, None, scale=1.0, natural=True,
                                        residuals=template.Kept.SPLIT, interpret=True)[1:]
        tails = attention_mosaic.backward(q, k, v, one, None, dout, residuals=kept, scale=1.0, natural=True,
                                          accurate=True, interpret=True)
    assert float(tails.query[0, 0, 0, 0]) == 2.0**-105


@INTERPRETS
def test_shared_keys_ring_family_with_register_operands_uses_single_tma_issuer():
    """A ring family with register operands (`MmaFed` on sm120) must keep one TMA issuer (`share == 0`) for
    shared-keys resident K/V loads rather than splitting two half-tile TMA copies onto one 1-arrival
    mbarrier, and match the float64 reference interpreted."""
    from ring_protocol import programs as ring_programs

    with generation.assumed("sm120"):
        sm120 = generation.gpu_target()
    sm120_shared = attention_mosaic.BackwardTiles(
        32, 64, 2, 2, fused=True, shared_keys=True, family="mma.sync.fed")
    fed_spans = template.spans(128, 128, 1, causal=True)
    fed_q = jax.ShapeDtypeStruct((1, 128, 4, 128), jnp.bfloat16)
    fed_k = jax.ShapeDtypeStruct((1, 128, 2, 128), jnp.bfloat16)
    fed_row = jax.ShapeDtypeStruct((1, 4, 128), jnp.float32)
    fed_idx = jax.ShapeDtypeStruct((1, 4, 128), jnp.int32)
    fed_split = template.Split(jax.ShapeDtypeStruct((1, 4, 128, 128), jnp.float32), fed_row, fed_row, fed_row)

    def fed_backward(query, key, dout, res):
        with generation.assumed("sm120"), _pinned(backward=sm120_shared):
            return attention_mosaic.backward(query, key, key, fed_spans, None, dout, residuals=res,
                                             accurate=False, interpret=False)

    fed_threads, _ = ring_programs(fed_backward, fed_q, fed_k, fed_q, (fed_row, fed_row, fed_idx, fed_split),
                                   threads=2)
    load_issuers: dict[object, set[int]] = {}
    for consumer, events in enumerate(fed_threads):
        for event in events:
            if event.kind == "load" and event.argument is not None:
                load_issuers.setdefault(event.argument, set()).add(consumer)
    assert load_issuers and all(len(roles) == 1 for roles in load_issuers.values()), load_issuers
    _check_backward("causal", (1, 64, 2, 2), form=None, config=sm120_shared, interpret=True, width=128,
                    value_width=128, target=sm120)


@INTERPRETS
def test_one_slot_sm80_fused_backward_refills_streams_before_dq_adds():
    """Row 15721: one-slot CpAsync fused backwards (`attention_dkv_shared` and `attention_dkv_fused`) release
    their streamed query/cotangent/statistics slots right after dV and dK so the next step's cp.async refill
    issues before dQ's global atomic adds, and match the float64 reference interpreted (bf16 and fp16)."""
    from jax._src.pallas.mosaic_gpu import primitives as mgpu_prims
    from reference_error import equations

    spans = template.spans(256, 256, 1, causal=False)
    q = jax.ShapeDtypeStruct((1, 256, 4, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 256, 2, 256), jnp.bfloat16)
    row = jax.ShapeDtypeStruct((1, 4, 256), jnp.float32)
    idx = jax.ShapeDtypeStruct((1, 4, 256), jnp.int32)
    split = template.Split(jax.ShapeDtypeStruct((1, 4, 256, 256), jnp.float32), row, row, row)
    configs = (
        attention_mosaic.BackwardTiles(64, 64, 1, 2, fused=True, shared_keys=True, family="mma.sync"),
        attention_mosaic.BackwardTiles(32, 32, 1, 2, fused=True, family="mma.sync"),
    )
    with generation.assumed("sm80"):
        sm80 = generation.gpu_target()
        for tiles in configs:
            with _pinned(backward=tiles):
                jaxpr = jax.make_jaxpr(
                    lambda query, key, dout, res: attention_mosaic.backward(
                        query, key, key, spans, None, dout, residuals=res, accurate=False,
                        interpret=False))(q, k, q, (row, row, idx, split)).jaxpr
            loops = [eqn for eqn in equations(jaxpr)
                     if eqn.primitive in (jax.lax.scan_p, jax.lax.while_p)]
            checked = 0
            for loop in loops:
                sub = [inner.primitive for inner in equations(loop.params)
                       if inner.primitive in (mgpu_prims.copy_gmem_to_smem_p, mgpu_prims.atomic_store_p)]
                if mgpu_prims.copy_gmem_to_smem_p in sub and mgpu_prims.atomic_store_p in sub:
                    last_copy = len(sub) - 1 - sub[::-1].index(mgpu_prims.copy_gmem_to_smem_p)
                    first_add = sub.index(mgpu_prims.atomic_store_p)
                    assert last_copy < first_add, (tiles, sub)
                    checked += 1
            assert checked > 0, tiles
    _check_backward_each("causal", (1, 128, 2, 2), [(sm80, tiles) for tiles in configs], interpret=True,
                         width=256, value_width=256)
    _check_backward("causal", (1, 128, 2, 2), form=None, config=configs[0], interpret=True, width=128,
                    value_width=128, dtype=jnp.float16, target=sm80)


DROPPING_FORWARDS = [(call, jnp.bfloat16) for call in CALLS] + [("causal", jnp.float16)]
"""The dropping forward's cases: each call form over bf16, and causal over fp16 (whose kept weights enter in
two parts, `algebra.kept_parts`), checking both families and plain+training walks in one pass."""


@INTERPRETS
def test_the_forward_is_on_par_dropping_interpreted():
    """The forward and the training forward under probability dropout, its draw the reference's bit for bit
    (`template.Draw`), over bf16 or fp16 operands, the kept weights narrowed exact (fp16's in two parts,
    `algebra.kept_parts`) and summed in place, the draw's multiplier the output's (`attention.kept`,
    `Forward.dropped`), under the interpreter on both families sharing one reference per draw."""
    arms = [(gen, kept, None) for gen in INTERPRETED_ON
            for kept in (template.Kept.NONE, template.Kept.SPLIT)]
    for call, dtype in DROPPING_FORWARDS:
        _check_forward_each(call, dtype, SHAPES["interpreted"], arms, natural=False, interpret=True,
                            drop=True)


DROPPING_BACKWARD_BATCHES = [
    ("bf16", jnp.bfloat16, (("sm90", "default"), ("sm90", "accurate"), ("sm90", "fused"),
                            ("sm80", "default"), ("sm80", "accurate"))),
    ("fp16", jnp.float16, (("sm90", "derived"), ("sm80", "derived"))),
]


@INTERPRETS
@pytest.mark.parametrize(("dtype", "arms"), [(dtype, arms) for _, dtype, arms in DROPPING_BACKWARD_BATCHES],
                         ids=[name for name, _, _ in DROPPING_BACKWARD_BATCHES])
def test_the_backward_is_on_par_dropping_interpreted(dtype, arms):
    """The backward in each form under probability dropout over a causal call, the fast form's one launch
    too (each consumer's tile its own draw), its D the forward's dropped split sums' about the anchor's
    value as its draw keeps it (`attention.anchor_multipliers`), under the interpreter; over fp16 operands at
    its derivation's tiles."""
    _check_backward_each("causal", SHAPES["interpreted"], arms, interpret=True, drop=True, dtype=dtype)


_FORWARD_HOOK_LIST = tuple(FORWARD_HOOKS)
FORWARD_HOOK_BATCHES = [_FORWARD_HOOK_LIST[i:i + 5] for i in range(0, len(_FORWARD_HOOK_LIST), 5)]


@INTERPRETS
@pytest.mark.parametrize(("dtype", "natural"), [HOOK_FORMS[form] for form in ("bfloat16", "float16-natural")],
                         ids=["bfloat16", "float16-natural"])
@pytest.mark.parametrize("hooks_batch", FORWARD_HOOK_BATCHES,
                         ids=["+".join(batch) for batch in FORWARD_HOOK_BATCHES])
def test_the_forward_is_on_par_under_every_hook_interpreted(hooks_batch, dtype, natural):
    """The forward under each hook (`FORWARD_HOOKS`) over causal packed documents under a window, under the
    interpreter on both families sharing one reference: bf16 on the fold and fp16's natural logits."""
    for hooks in hooks_batch:
        _check_hooks(hooks, dtype, natural, interpret=True, generations=tuple(INTERPRETED_ON))


def _keys_first(spans, *, forms: Sequence[str], generation_name: str, scale: float):
    """The two-launch backward's gradients across `forms` on `generation_name`, interpreted, sharing one
    training forward's residuals at `scale`."""
    resolved = [(form, *_backward_form(form, generation_name)) for form in forms]
    fwd_tiles = _form_tiles(generation_name)

    def gradients(query, key, value, dout):
        with generation.assumed(generation_name, interpreted=True):
            with _pinned(fwd_tiles):
                residuals = attention_mosaic.forward(query, key, value, spans, scale=scale,
                                                     residuals=template.Kept.SPLIT, interpret=True)[1:]
            out = {}
            for form, accurate, config in resolved:
                with _pinned(fwd_tiles, config):
                    grads = attention_mosaic.backward(query, key, value, spans, None, dout,
                                                      residuals=residuals, scale=scale, accurate=accurate,
                                                      interpret=True)
                out[form] = (grads.query, grads.key, grads.value)
        return out

    return gradients


@INTERPRETS
def test_the_keys_first_backward_keeps_the_logits_of_keys_the_power_would_flush_interpreted():
    """Queries of 2^126 over keys of 2^-126 and 2^-125 in turn, 64 wide at the scale 2^-10: the forward's
    logits are 1/16 and 1/8, where keys taken by the scale's power would fall below bf16's least subnormal
    and flush to zero. The two-launch backward takes the power on its queries, as the forward does, so its
    gradients are on par (check 1) with the fp32 reference's from float64 in both forms on both families."""
    tokens, width, scale = 64, 64, 2.0 ** -10
    query = jnp.full((1, tokens, 1, width), 2.0 ** 126, jnp.bfloat16)
    key = jnp.where((jnp.arange(tokens) % 2 == 0)[None, :, None, None], 2.0 ** -126, 2.0 ** -125)
    key = jnp.broadcast_to(key, (1, tokens, 1, width)).astype(jnp.bfloat16)
    spans = template.spans(tokens, tokens, 1)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return query, key, *(jnp.asarray(rng.standard_normal((1, tokens, 1, width)), jnp.bfloat16)
                             for _ in range(2))

    per_gen = [(gen, _keys_first(spans, forms=HOOKED_FORMS, generation_name=gen, scale=scale))
               for gen in INTERPRETED_ON]
    arm_keys = [f"{gen}-{form}" for gen in INTERPRETED_ON for form in HOOKED_FORMS]

    def ours(query, key, value, dout):
        return {f"{gen}-{form}": grads for gen, fn in per_gen
                for form, grads in fn(query, key, value, dout).items()}

    def reference(query, key, value, dout):
        _, pull = jax.vjp(lambda q, k, v: template.reference(q, k, v, spans, scale=scale), query, key, value)
        return dict.fromkeys(arm_keys, pull(dout))

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw,
                    "keys-first backward over keys the power would flush", seeds=SEEDS)


@INTERPRETS
def test_a_training_forwards_output_scales_exactly_with_its_values_however_large():
    """A training forward's head whose rows see 512 keys, the row's largest magnitude near fp32's largest
    under a weight near fp32's least normal at the row's maximum (`held`: a key's value, its logit 86.5
    below the row's peak; or a resumed state's sums, its maximum 120 binades below it), every other key
    weighing nothing or holding zeros: the row's scale (`algebra.SCALED_WALK`) is a power of two, and a
    weight it takes below fp32's least normal enters the small weights' product raised (`algebra.at_scale`),
    so its small weight keeps its bits. Its output is exactly 2^64 times the call's over its values and sums
    at 2^-64."""
    queries, keys, width = 64, 512, 64
    spans = template.spans(queries, keys, 1)
    streams = jax.random.split(jax.random.key(1), 3)
    query, key, base_value = (jax.random.normal(stream, (1, count, 2, width), jnp.float32)
                              for stream, count in zip(streams, (queries, keys, keys), strict=True))
    # Head 0's logits at a scale of 1/8: 128 at key 0, 41.5 at key 1, -72 at every other key.
    query = query.at[:, :, 0].set(0.0).at[:, :, 0, 0].set(16.0).astype(jnp.bfloat16)
    key = key.at[:, :, 0].set(0.0).at[:, :, 0, 0].set(-36.0)
    key = key.at[:, 0, 0, 0].set(64.0).at[:, 1, 0, 0].set(20.75).astype(jnp.bfloat16)
    base_value = base_value.at[:, :, 0].set(0.0)
    # Head 0's resumed sums at 2^127 under a maximum 120 binades below its keys' (head 1's at 0, none).
    m = jnp.zeros((1, 2, queries)).at[:, 0].set(128.0 - 120 * np.log(2.0))
    tiles = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA)
    for held in ("keys", "start"):
        value = (base_value.at[:, 1, 0].set(3e38) if held == "keys" else base_value).astype(jnp.bfloat16)
        acc = jnp.zeros((1, 2, queries, width)).at[:, 0].set(2.0 ** 127 if held == "start" else 0.0)

        def trained(scale, *, val=value, start_acc=acc):
            hooks = template.Hooks(initial=template.Initial(m, jnp.ones((1, 2, queries)), start_acc * scale))
            with _device(interpret=True), _pinned(tiles):
                out = attention_mosaic.forward(query, key, val * jnp.bfloat16(scale), spans, hooks,
                                               residuals=template.Kept.SPLIT, interpret=True)[0]
            return np.asarray(out[:, :, 0], np.float32)

        np.testing.assert_array_equal(trained(1.0), trained(2.0 ** -64) * np.float32(2.0 ** 64))


UNSEEN = {
    "hopper-class": targets.GpuTarget("sm90", "Unmeasured Hopper-class GPU", shared_limit=180 * 1024,
                                         multiprocessors=78, clock_hz=1.6e9, memory_bandwidth=2.4e12,
                                         host_links={}),
}
"""A GPU no row measured of this mainloop's family (`test_grouped_gemm.UNSEEN`'s Hopper-class one): fewer
multiprocessors, a smaller block and another L2 bandwidth than an H100's."""


def _bound(op, *arrays, **options):
    """`op`'s arguments for a call of `arrays` (`forward`'s, or `backward`'s with its residuals), as its
    launch binds them compiled, as a GPU process runs it (`MosaicForward.eligible` takes an interpreted call
    in a CPU process alone)."""
    return op.bind(*arrays, interpret=False, **options)


def _kept(launch: str) -> template.Kept:
    """What a forward launch named `launch` keeps: its split sums where it is the training forward."""
    return template.Kept.SPLIT if launch == "training" else template.Kept.NONE


def _forward_call(shape, width: int, value_width: int, residuals: template.Kept):
    """A causal forward's op and bound arguments over `shape`'s operands, its heads `width` and its values
    `value_width` wide."""
    rows, tokens, heads, kv_heads = shape
    spans = template.spans(tokens, tokens, rows, causal=True)
    query = jax.ShapeDtypeStruct((rows, tokens, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, tokens, kv_heads, width), jnp.bfloat16)
    value = jax.ShapeDtypeStruct((rows, tokens, kv_heads, value_width), jnp.bfloat16)
    op = attention_mosaic.MosaicForward(form="causal", keys=tokens, scale=width ** -0.5)
    return op, _bound(op, query, key, value, spans.start, spans.end, None, None, (), (), None,
                      residuals=residuals)


@COMPILES_ON_CPU
def test_a_run_refuses_a_kernel_whose_warpgroup_products_ptxas_serialized_as_a_spilling_one():
    """A run's compile (`report.kept`) whose kernels spill nothing but whose warpgroup MMAs ptxas noted
    serialized (C7512, as the ranking's sm90 attention backward's were) refuses them as spilling ones: each is
    recorded as a miss with its codes and no frame, its reason the serialization, as a plan states it."""
    import kernel_compile
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import report

    mesh = kernel_compile._device("sm90")
    spans = template.spans(512, 512, 1, causal=True)
    shape = jax.ShapeDtypeStruct((1, 512, 2, 128), jnp.bfloat16,
                                 sharding=NamedSharding(mesh, PartitionSpec()))

    def forward(query, key, value):
        return attention_mosaic.forward(query, key, value, spans, None)

    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, "sm90")):
        first = jax.jit(forward).trace(shape, shape, shape).lower()
    calls = [call for call in kernel_calls(first, unrun=True) if call.kind == "mosaic_gpu" and call.launched]
    assert calls
    serialized = (assembled.AssemblerNote("C7512", "wgmma.mma_async instructions are serialized"),)
    noted = [assembled.Binary(assembled.kernel_of(call.name)[0], call.launch, 168, 0, kind="mosaic_gpu",
                           caller=call.caller, notes=serialized) for call in calls]
    with generation.assumed("sm90"), report.refusals():
        report.kept(first, relower=lambda: first, read=lambda executable: noted)
        misses = report.misses()
    assert misses and all(miss.serialized == ("C7512",) and not miss.spilled for miss in misses), misses


def test_the_derived_tiles_stage_within_a_hoppers_block():
    """On an H100 the forward's tiles derived from the facts (`MosaicForward.derived`) stage within its
    block (`targets.shared_budget`), whatever the widths, the training forward's too (its anchored walk
    keeps no value row): no table's tile, which at heads 256 wide staged 320 KiB against its 227 (ledger
    1582); the anchored training forward of values 256 wide rewalks a block of its value columns a launch
    (`Tiles.relaunch_columns`, row 2526). Its registers are the assembler's to judge (`legal`)."""
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        for width, value_width in ((128, 64), (128, 128), (128, 256), (256, 256)):
            for residuals in (template.Kept.NONE, template.Kept.SPLIT):
                op, ba = _forward_call((2, 4096, 32, 8), width, value_width, residuals)
                derived = op.derived(ba, target)
                assert derived is not None
                assert op.legal(ba, derived, target)
                assert op.staged_bytes(ba, derived, target) <= targets.shared_budget(target)


def test_a_scaled_forward_derives_wherever_its_common_one_does():
    """A rare call's scaled op (`MosaicForward.scaled`) derives its own config, legal on the target with
    its natural rewalk where it folds (`MosaicForward.legal`), for every call whose common op derives one:
    its small weights' parts and their products priced in its register model (an H100's fp32 call under a
    softcap and a B200's fp32 call at width 128 derived none, their scaled walk's terms priced beside tiles
    they are not live with), narrower blocks of its value columns where a family stages them swizzled
    (`_column_blocks_of`), and a call of fewer queries than a role's at fewer of them a tile (a 48-query
    training walk's on mma.sync held no tile of 48, and its trace failed), so no call leaves the mainloop."""
    cases = (
        ("sm90", 64, ("softcap",), 512), ("sm90", 128, ("softcap",), 512), ("sm90", 128, ("alibi",), 512),
        ("sm100", 128, (), 512), ("sm100", 64, ("softcap",), 512), ("sm80", 128, ("softcap",), 512),
        ("sm120", 128, (), 512), ("sm80", 32, (), 48), ("sm86", 64, (), 33), ("sm90", 64, ("softcap",), 48),
        ("sm120", 128, (), 48),
    )
    for target, width, hooks, queries in cases:
        spans = template.spans(queries, queries, 1, causal=True)
        score_mod, kinds, draw = score_hooks(hooks, queries, queries, width, rows=1, heads=4)
        params, initial = draw(0)
        hooked = template.Hooks(score=Hook(score_mod, tuple(map(Side, params, kinds))), initial=initial)
        with generation.assumed(target):
            devices = generation.gpu_target()
            for dtype in (jnp.float32, jnp.bfloat16):
                arrays = [jnp.zeros((1, queries, heads, width), dtype) for heads in (4, 2, 2)]
                op, args = attention_mosaic._forward_call(*arrays, spans, hooked, scale=None,
                                                          natural=attention_mosaic.NATURAL)
                scaled = dataclasses.replace(op, scaled=True)
                for kept in (template.Kept.NONE, template.Kept.SPLIT):
                    if op.derived(op.bind(*args, residuals=kept, interpret=False), devices) is None:
                        continue
                    ba = scaled.bind(*args, residuals=kept, interpret=False)
                    config = scaled.derived(ba, devices)
                    assert config is not None
                    assert scaled.legal(ba, config, devices)


def test_a_pinned_rewalk_runs_whichever_of_its_tiles_the_pin_names():
    """A pin naming any of its natural rewalk's tiles (its key tile, its value columns) runs that rewalk, the
    op deriving none over it (`MosaicForward.completed`, rows 2647, 2675); a pin naming none takes the
    derived one."""
    with generation.assumed("sm90"):
        op, ba = _forward_call((2, 4096, 32, 8), 256, 256, template.Kept.SPLIT)
        derived = op.derived(ba, generation.gpu_target())
        unnamed = dataclasses.replace(derived, relaunch_k=None, relaunch_consumers=None,
                                      relaunch_columns=None)
        assert op.completed(ba, unnamed) == derived
        for named in ({"relaunch_k": 64}, {"relaunch_columns": 64}):
            pinned = dataclasses.replace(unnamed, **named)
            assert op.completed(ba, pinned) == pinned


def _backward_call(shape, width: int, accurate: bool, causal: bool = True):
    """A causal backward's (a full one's, not `causal`) op and bound arguments over `shape`'s operands, its
    heads `width` wide, with a training forward's residuals."""
    rows, tokens, heads, kv_heads = shape
    spans = template.spans(tokens, tokens, rows, causal=causal)
    query = jax.ShapeDtypeStruct((rows, tokens, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, tokens, kv_heads, width), jnp.bfloat16)
    stats = jax.ShapeDtypeStruct((rows, heads, tokens), jnp.float32)
    residuals = (stats, stats, jax.ShapeDtypeStruct((rows, heads, tokens), jnp.int32),
                 template.Split(jax.ShapeDtypeStruct((rows, heads, tokens, width), jnp.float32), stats, stats,
                                stats))
    op = attention_mosaic.MosaicBackward(form=spans.form, keys=tokens, scale=width ** -0.5, accurate=accurate)
    return op, _bound(op, query, key, key, query, spans.start, spans.end, None, None, (), None, residuals)


def _softcapped(s, q_pos, k_pos):
    """A score hook a tuning run keys by what it computes (`AttentionLaunch.HOOKS`)."""
    del q_pos, k_pos
    return 30.0 * jnp.tanh(s / 30.0)


def _gated(o):
    """An output hook a tuning run keys by what it computes."""
    return o * 0.5


@INTERPRETS
@pytest.mark.parametrize("unseen", UNSEEN)
def test_a_gpu_no_one_measured_runs_the_tiles_its_facts_give(unseen):
    """On a GPU no row measured the forward's and the backward's tiles come from the family's facts and the
    call's extents and fit the GPU's block, and the forward, the training forward and the backward at the
    tiles derived from its facts alone are on par interpreted."""
    target = UNSEEN[unseen]
    shape = (1, 160, 2, 1)
    with generation.assumed(target):
        op, ba = _forward_call(shape, 128, 128, residuals=template.Kept.SPLIT)
        derived = op.derived(ba, target)
        assert derived is not None and op.legal(ba, derived, target)
    _check_forward_each("causal", jnp.bfloat16, shape,
                        ((target, template.Kept.NONE, None), (target, template.Kept.SPLIT, None)),
                        natural=False, interpret=True)
    _check_backward("causal", shape, form=None, interpret=True, target=target)


def _walked(cases, forms) -> list[tuple[str, str]]:
    """Each `(case, form)` of `cases` and `forms` a backward check takes: every case on a form of two launches
    or the accurate form's, the `WALKED_CASES` on a one-launch walk."""
    return [(case, form) for form in forms for case in cases
            if form not in WGMMA_FORMS or case in WALKED_CASES]


CALL_FORM_64_ARMS = (
    ("sm90", "default"), ("sm90", "accurate"), ("sm90", "fused"),
    ("sm90", "fused-pairs"), ("sm90", "fused-keys-first"),
    ("sm80", "default"), ("sm80", "accurate"),
)
CALL_FORM_BATCHES = [
    *(("+".join(batch) + "-64", batch, 64, CALL_FORM_64_ARMS)
      for batch in [WALKED_CASES[i:i + 2] for i in range(0, len(WALKED_CASES), 2)]),
    *((f"shared-{index}", batch, 128, (("sm90", "fused-shared-keys"),))
      for index, batch in enumerate(
          [WALKED_CASES[i:i + 4] for i in range(0, len(WALKED_CASES), 4)], start=1)),
]


@INTERPRETS
@pytest.mark.parametrize(("cases", "width", "arms"), [(c, w, arms) for _, c, w, arms in CALL_FORM_BATCHES],
                         ids=[name for name, _, _, _ in CALL_FORM_BATCHES])
def test_the_backward_is_on_par_over_every_call_form_interpreted(cases, width, arms):
    """The backward over one call form of each mechanism the block map and masks meet (`WALKED_CASES`; every
    other call form combines them) under the interpreter, in each form: the fast form's two launches, each
    one-launch walk and the accurate form, sharing forward residuals and reference per batch."""
    for case in cases:
        _check_call_form(case, interpret=True, backward=True, arms=arms, width=width)


def block_selected(tokens: int, block: int) -> np.ndarray:
    """Runs `[1, tokens, 3, 2]` of a block-selected causal call (MoBA's, NSA's selected branch): each query
    reads the keys of its own block up to its own, and two earlier blocks, its block's first and its
    half-way one, whole; a block its query block does not select between them, so its walk's tiles are
    the selected ones apart (`attention_mosaic_program.indexed_walk`)."""
    runs = np.zeros((1, tokens, 3, 2), np.int32)
    for query in range(tokens):
        own = query // block
        earlier = sorted({0, own // 2} - {own})
        for index, chosen in enumerate(earlier):
            runs[0, query, index] = (chosen * block, (chosen + 1) * block)
        runs[0, query, len(earlier)] = (own * block, query + 1)
    return runs


BLOCK_SELECTED_BATCHES = [
    ("64", 64, (("sm90", "default"), ("sm90", "fused"), ("sm80", "default"))),
    ("128", 128, (("sm90", "default"), ("sm80", "default"))),
]


@INTERPRETS
@pytest.mark.parametrize(("width", "arms"), [(w, arms) for _, w, arms in BLOCK_SELECTED_BATCHES],
                         ids=[name for name, _, _ in BLOCK_SELECTED_BATCHES])
def test_a_block_selected_call_holds_check_1_walking_its_selected_tiles_interpreted(width, arms):
    """A block-selected causal call over 512 tokens (`block_selected`: each query its own block and two
    earlier blocks of 64, others between them unread), forward and backward under the interpreter at the
    derived tiles, on each GPU's family: on par with the reference (check 1)."""
    spans = template.spans(512, 512, 1, causal=True, runs=jnp.asarray(block_selected(512, 64)))
    _check_spans_each("block-selected", spans, (1, 512, 2, 1), arms, interpret=True, backward=True,
                      width=width)


@INTERPRETS
def test_a_block_mask_prefill_over_fp8_keys_and_values_is_on_par_interpreted():
    """A block-mask sparse prefill whose keys and values are FP8 codes with a token's fp32 scale
    (kernel-templates.md §A row 64, FlagAttention's Hy3): a caller's block mask (`block_selected`'s, each
    query block its own block and two earlier ones) as the indexed block lists (`runs`), the codes
    dequantized in the walk (`scales`, rows 45 and 46), causal over 512 tokens as an H100 runs it under the
    interpreter: on par with the reference path over the keys and values the codes dequantize to under the
    same mask (check 1)."""
    from dew.nn.kv_cache import dequantize, quantize

    tokens, heads, kv_heads, width = 512, 4, 2, 64
    spans = template.spans(tokens, tokens, 1, causal=True, runs=jnp.asarray(block_selected(tokens, 64)))

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        query = jax.random.normal(streams[0], (1, tokens, heads, width), jnp.bfloat16)
        key, value = (jax.random.normal(stream, (1, tokens, kv_heads, width), jnp.bfloat16)
                      for stream in streams[1:])
        return query, *quantize(key, "float8_e4m3fn"), *quantize(value, "float8_e4m3fn")

    def ours(query, k_codes, k_scale, v_codes, v_scale):
        scales = tuple(jnp.swapaxes(scale, 1, 2) for scale in (k_scale, v_scale))
        with generation.assumed("sm90"):
            return attention_mosaic.forward(query, k_codes, v_codes, spans, None, scales=scales,
                                            interpret=True)

    def reference(query, k_codes, k_scale, v_codes, v_scale):
        return template.reference(query, dequantize(k_codes, k_scale, query.dtype),
                                  dequantize(v_codes, v_scale, query.dtype), spans)

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, "mosaic block-mask prefill fp8 keys and values",
                    seeds=SEEDS)


_RUN_CASE_LIST = tuple(RUN_CASES)
_NON_WALKED_RUNS = tuple(case for case in RUN_CASES if case not in WALKED_CASES)
RUN_BATCHES = [
    *((batch, False, 64, tuple((gen, "default") for gen in INTERPRETED_ON), f"forward-{index}")
      for index, batch in enumerate(
          [_RUN_CASE_LIST[i:i + 3] for i in range(0, len(_RUN_CASE_LIST), 3)], start=1)),
    *(((case,), True, 64,
       (("sm90", "default"), ("sm90", "accurate"), ("sm90", "fused"),
        ("sm90", "fused-pairs"), ("sm90", "fused-keys-first")),
       f"{case}-sm90-64")
      for case in _NON_WALKED_RUNS),
    (_NON_WALKED_RUNS, True, 128, (("sm90", "fused-shared-keys"),), "sm90-shared"),
]


@INTERPRETS
@pytest.mark.parametrize(("cases", "backward", "width", "arms"), [b[:4] for b in RUN_BATCHES],
                         ids=[b[4] for b in RUN_BATCHES])
def test_a_call_over_runs_is_on_par_interpreted(cases, backward, width, arms):
    """A decision row's runs (`test_attention_template.RUN_CASES`), several key intervals a query, under the
    interpreter: each block walks its runs' envelope (`attention.block_map`), each tile masked by the union
    of its queries' runs (`algebra.seen`), the forward and the backward in each form."""
    for case in cases:
        _check_call_form(case, interpret=True, backward=backward, arms=arms, width=width)


@INTERPRETS
def test_an_fp32_forward_walks_its_operands_bf16_parts_interpreted():
    """An fp32 call's forward on the one mainloop (`MosaicForward.parts`) at the default precision, which
    alone takes its parts: its operands as three bf16 parts each, every product its parts' six
    (`product.terms`), on par with the reference path in fp32 (check 1), under no hook and a score hook."""
    # Its parts are the default precision's alone (`MosaicForward.refusal`); the suite runs at HIGHEST.
    for call in CALLS:
        spans = template.spans(128, 128, 1, **CALLS[call])
        for score in ((), ("softcap",)):
            _check_spans(f"{call} fp32 parts", spans, (1, 128, 2, 1), interpret=True, score=score,
                         dtype=jnp.float32, precision="default")


BACKWARD_BATCHES = [
    *((f"{call}-128", (call,), 128,
       (("sm90", "default"), ("sm90", "accurate"), ("sm90", "fused"),
        ("sm90", "fused-pairs"), ("sm90", "fused-shared-keys"),
        ("sm80", "default"), ("sm80", "accurate")))
      for call in CALLS),
    ("keys-first-64", tuple(CALLS), 64, (("sm90", "fused-keys-first"),)),
]


@INTERPRETS
@pytest.mark.parametrize(("calls", "width", "arms"), [(c, w, arms) for _, c, w, arms in BACKWARD_BATCHES],
                         ids=[name for name, _, _, _ in BACKWARD_BATCHES])
def test_the_backward_is_on_par_interpreted(calls, width, arms):
    """The backward in every form under the interpreter, each at its width (`FORM_WIDTHS`), sharing forward
    residuals and reference per batch."""
    for call in calls:
        _check_backward_each(call, SHAPES["interpreted"], arms, interpret=True, width=width)


@INTERPRETS
@pytest.mark.parametrize(("width", "kept_modes"),
                         [(64, (template.Kept.NONE, template.Kept.SPLIT)), (256, (template.Kept.SPLIT,))],
                         ids=["plain+training", "training-256"])
def test_the_forward_on_tcgen05s_chunks_holds_check_1_interpreted(width, kept_modes):
    """The forward and the training forward on a B200's tcgen05 chunks (`mosaic_sm100.CHUNKS`), under the
    interpreter, which models tensor memory, at width 256 too a training call's one launch over every value
    column: on par with the reference (check 1)."""
    sm100 = generation.gpu_target("sm100")
    arms = [(sm100, training, attention_mosaic.Tiles(64, 64, 2, 3 if training == template.Kept.NONE else 2,
                                                     family="tcgen05.chunks"))
            for training in kept_modes]
    for call in ("full", "causal"):
        _check_forward_each(call, jnp.bfloat16, (1, 192, 2, 1), arms, natural=False, interpret=True,
                            width=width, value_width=width)


@INTERPRETS
def test_a_backward_whose_dkv_launch_holds_more_keys_than_its_dq_launch_writes_every_key_interpreted():
    """The backward in two launches, the dK/dV launch's two consumers each their own key block beside one
    dQ consumer (`dkv_consumers=2` on a producer's layout), over 192 keys, under the interpreter: the dK/dV
    launch's last program holds a partial key block, and every key's gradients are written, on par with the
    reference (check 1)."""
    config = attention_mosaic.BackwardTiles(64, 64, 2, 1, dkv_family="wgmma", dkv_consumers=2, family=WGMMA)
    _check_backward("full", (1, 192, 2, 1), form=None, config=config, interpret=True, width=64)


ONE_TASK_SEEDS = 16
"""The most seeds an interpreted hooked backward's site draws in one task of the CPU suite's 240 s target (1.9
s a draw a row of two heads, 7.5 s two rows of four); a site of more is sharded (`check1_shards`)."""

SHARDED_HOOKS = [hooks for hooks in BACKWARD_HOOKS if INTERPRETED_HOOK_SITES[hooks][1] > ONE_TASK_SEEDS]
"""The hooks whose interpreted site draws more than one task holds: a head's ALiBi slope or a resumed state
is one value a draw, so check 1 takes 128 draws at any head count (270 to 650 s whole, row 1849)."""


_UNSHARDED_HOOKS = tuple(hooks for hooks in BACKWARD_HOOKS if hooks not in SHARDED_HOOKS)
UNSHARDED_HOOK_BATCHES = [_UNSHARDED_HOOKS[i:i + 3] for i in range(0, len(_UNSHARDED_HOOKS), 3)]


@INTERPRETS
@pytest.mark.parametrize("hooks_batch", UNSHARDED_HOOK_BATCHES,
                         ids=["+".join(batch) for batch in UNSHARDED_HOOK_BATCHES])
def test_the_backward_is_on_par_under_every_score_hook_interpreted(hooks_batch):
    """The backward in both forms (`default`, `accurate`) under each score hook over causal packed documents
    under a window, under the interpreter, sharing one reference and truth across both families."""
    arms = [(gen, form) for gen in INTERPRETED_ON for form in HOOKED_FORMS]
    for hooks in hooks_batch:
        _check_hooked_backward(hooks, interpret=True, arms=arms)


_ALL_HOOKED_ARMS = tuple((gen, form) for gen in INTERPRETED_ON for form in HOOKED_FORMS)
SHARDED_HOOK_PARAMS = [
    cell for hooks in SHARDED_HOOKS for cell in (
        [(hooks, hooks, _ALL_HOOKED_ARMS)] if hooks != "resumed" else [
            ("resumed-shared", hooks, (("sm90", "default"), ("sm90", "accurate"), ("sm80", "accurate"))),
            ("resumed-sm80-default", hooks, (("sm80", "default"),)),
        ]
    )
]


@INTERPRETS
@pytest.mark.parametrize(("hooks", "arms"), [(hooks, arms) for _, hooks, arms in SHARDED_HOOK_PARAMS],
                         ids=[label for label, _, _ in SHARDED_HOOK_PARAMS])
@pytest.mark.check1_shards(seeds=128, per_task=16)
def test_the_backward_is_on_par_under_a_hook_of_one_value_a_draw_interpreted(hooks, arms):
    """`test_the_backward_is_on_par_under_every_score_hook_interpreted` under the hooks whose site draws past
    one task (`SHARDED_HOOKS`), its draws sharded across the CPU suite's tasks sharing one reference, float64
    truth, and per-family forward across forms (`resumed-sm80-default` kept apart so its extra draws never
    pull the other three `resumed` arms)."""
    _check_hooked_backward(hooks, interpret=True, arms=arms)


INTERPRETED_FP16_SITES = {"none": ((1, 2, 1), 8), "softcap": ((1, 2, 1), 8), "sinks": ((1, 4, 2), 16)}
"""An fp16 call's interpreted hooked backward's sites: `INTERPRETED_HOOK_SITES`' shapes, their seeds sized
by `seeds_for` at fp16 (the reference against itself; check 1's spread is fp16's own), each hook alike in
both forms on both families' walks."""


@INTERPRETS
@pytest.mark.parametrize("hooks", list(INTERPRETED_FP16_SITES))
def test_an_fp16_backward_over_packed_documents_under_its_hooks_is_on_par_interpreted(hooks):
    """An fp16 call's backward in two launches (row 3497) over causal packed documents under a window,
    without hooks, under a softcap and with sinks, in both forms, under the interpreter, sharing one
    reference and truth across both families."""
    arms = [(gen, form) for gen in INTERPRETED_ON for form in HOOKED_FORMS]
    _check_hooked_backward(hooks, interpret=True, dtype=jnp.float16, arms=arms)


@INTERPRETS
def test_a_forward_kernel_built_for_its_facts_holds_no_calls_arrays_interpreted():
    """The forward's kernel, lowered once for every call of its static facts (`tuning.lowered_once`, rows
    2440, 2808), holds none of a call's arrays, its operands' nor its hooks' (an initial state's sums, which
    its static hooks describe by shape and dtype): each is released once the call is. A score hook the
    algebra pass prepares (`tuning.prepared`: Gemma 2's softcap) is held as its source, so two layers'
    forward and backward lower each kernel as one layer's do (row 16061: each launch was traced again at
    each layer's call)."""
    from dew.nn.kernels.lowered import kernel_calls

    capped = template.Hooks(score=Hook(template.Capped(30.0)))
    spans = template.spans(256, 256, 1, causal=True)
    operand = jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.bfloat16)

    def kernels(layers: int) -> int:
        def run(query, key, value, dout):
            # Each layer's own queries, as each layer takes the one before's.
            grads = []
            for layer in range(layers):
                scaled = query * (layer + 1)
                kept = attention_mosaic.forward(scaled, key, value, spans, capped,
                                                residuals=template.Kept.SPLIT)
                grads.append(attention_mosaic.backward(scaled, key, value, spans, capped, dout,
                                                       residuals=kept[1:]).query)
            return grads

        with generation.assumed("sm90"):
            program = jax.jit(run).trace(*[operand] * 4).lower(lowering_platforms=("cuda",))
        return len([call for call in kernel_calls(program, unrun=True) if call.kind == "mosaic_gpu"])

    one = kernels(1)
    assert one > 0 and kernels(2) == one
    shape = SHAPES["interpreted"]
    spans = template.spans(shape[1], shape[1], shape[0], causal=True)
    for gen in INTERPRETED_ON:
        query, key, value, _ = _drawn(shape, jnp.bfloat16)(0)
        hooks = template.Hooks(initial=template.sinks(jnp.linspace(-1.0, 1.0, shape[2]), shape[0],
                                                      shape[1], 128))
        refs = [weakref.ref(array) for array in (query, key, value, hooks.initial.m, hooks.initial.acc)]
        with _device_at(interpret=True, where=gen):
            jax.block_until_ready(attention_mosaic.forward(query, key, value, spans, hooks, interpret=True))
        del query, key, value, hooks
        gc.collect()
        assert [ref() is None for ref in refs] == [True] * len(refs), gen


@INTERPRETS
@pytest.mark.parametrize("call", ["causal", "full"])
def test_a_training_forward_256_wide_past_the_folds_reach_is_on_par_interpreted(call):
    """An anchored training forward 256 wide whose logits pass the fold's reach (`algebra.FOLD_REACH`, its
    queries drawn 2^16 times larger) walks again in the natural form, whose launches take a block of the
    value columns each (`Tiles.relaunch_columns`, row 2526: no tile holds its whole sums), with attention
    sinks each block from its own columns of the initial state's sums (row 2671), its output on par
    (check 1) with the reference's from float64 on both families, under the interpreter; and an H100's
    inference forward there at FlashAttention 3's 256-wide tiles, 64 queries a consumer on two over 80 keys
    (two key tiles of the call's 160), its keys stepped at wgmma's own depth (`steps_at_depth`, row 15735)."""
    arms = [(gen, template.Kept.SPLIT, None) for gen in INTERPRETED_ON]
    arms.append(("sm90", template.Kept.NONE, attention_mosaic.Tiles(64, 80, 2, 2, family=WGMMA)))
    for sinks in (False, True):
        _check_forward_each(call, jnp.bfloat16, SHAPES["interpreted"], arms, natural=False, interpret=True,
                            width=256, value_width=256, query_scale=2.0 ** 16, sinks=sinks)


@INTERPRETS
def test_a_parameter_every_row_shares_takes_each_rows_gradient_interpreted():
    """A key's or a tile's parameter one for every batch row (`[1, H, ...]`, T5's shared bias): the dK/dV
    programs read it at its shared place (`shared_place`) and write each row's gradient at its own, summed
    across the rows after (`template.hook_gradient`), every gradient the reference's on both families, under
    the interpreter."""
    arms = [(gen, "default") for gen in INTERPRETED_ON]
    for hooks in ("key-bias", "tile-bias"):
        _check_hooked_backward(hooks, interpret=True, shared=True, arms=arms)


@INTERPRETS
def test_a_hooked_backward_in_one_launch_holds_check_1_interpreted(without_deterministic_ops):
    """The fast form's one launch queries first under a softcap, a score hook of no parameters, each
    consumer its own keys or its share of a shared key block (`attention_mosaic_coop`), its score
    cotangents taken back through the cap's slope (`gradient.pulled`) before dQ's and dK's products; or
    under sinks, the softmax's initial state, whose gradient the first pass's D and the keys' share of the
    weights give: every gradient the reference's (check 1) over causal packed documents under a window,
    under the interpreter, heads as wide as the form takes (`FORM_WIDTHS`)."""
    del without_deterministic_ops
    for hooks, form in (("softcap", "fused"), ("softcap", "fused-shared-keys"), ("sinks", "fused")):
        _check_hooked_backward(hooks, arms=(("sm90", form),), interpret=True,
                               width=FORM_WIDTHS.get(form, 64))


@ON_HOPPER
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16], ids=["bfloat16", "float16"])
@pytest.mark.parametrize("call", CALLS)
def the_natural_forward_is_on_par_on_an_h100(call, dtype):
    """The forward with natural logits compiled on an H100."""
    _check_forward(call, dtype, SHAPES["compiled"], natural=True, interpret=False)


@ON_HOPPER
@pytest.mark.parametrize("form", CASES)
def the_forward_is_on_par_over_every_call_form_on_an_h100(form):
    """The forward over each of the template core's call forms compiled on an H100."""
    _check_call_form(form, interpret=False)


WEDGED = attention_mosaic.Tiles(block_q=64, block_k=128, stages=2, consumers=2, family="tcgen05.chunks",
                                relaunch_k=64, relaunch_consumers=2)
"""The forward's config a B200 wedged at (row 5671): its consumers' tensor-core commits."""


@ON_BLACKWELL
def the_forward_runs_back_to_back_at_128_key_tiles_on_a_b200():
    """The forward of Qwen3-8B's attention (2 x 4096, 32 query heads over 8, 128 wide, causal bf16) at
    `WEDGED`, called 4,000 times back to back, every call's output bitwise its first's (each compared on the
    device as the calls run, none waited for): a consumer whose warps stood two of its tensor-core barrier's
    phases apart (one committed it again right behind its wait, before a lagging warp had seen the phase)
    wedged the launch within 800 to 7,000 calls (row 5671)."""
    rows, tokens, heads, kv_heads = 2, 4096, 32, 8
    spans = template.spans(tokens, tokens, rows, causal=True)
    query, key, value, _ = _drawn((rows, tokens, heads, kv_heads), jnp.bfloat16)(0)
    with _pinned(WEDGED):
        forward = jax.jit(lambda q, k, v: attention_mosaic.forward(q, k, v, spans, None))
        first = forward(query, key, value)
        differs = jax.jit(lambda seen, out, first: seen | jnp.any(out.view(jnp.uint16)
                                                                   != first.view(jnp.uint16)))
        seen = jnp.zeros((), bool)
        for _ in range(4000):
            seen = differs(seen, forward(query, key, value), first)
    assert not bool(seen), "a call's output differed from the first's"


@ON_HOPPER
@pytest.mark.parametrize(("width", "value_width"), HEAD_WIDTHS)
def the_forward_is_on_par_at_head_widths_on_an_h100(width, value_width):
    """The forward of query heads `width` wide and value heads `value_width` over a causal call at
    `_form_tiles`, compiled on an H100."""
    _check_forward("causal", jnp.bfloat16, SHAPES["compiled"], natural=False, interpret=False, width=width,
                   value_width=value_width, tiles=_form_tiles("sm90"))


@ON_HOPPER
@pytest.mark.parametrize(("width", "value_width"), HEAD_WIDTHS)
def the_backward_is_on_par_at_head_widths_on_an_h100(width, value_width):
    """The backward in its derived form of query heads `width` wide and value heads `value_width` over a
    causal call, compiled on an H100."""
    _check_backward("causal", SHAPES["compiled"], form=None, interpret=False, width=width,
                    value_width=value_width)


@ON_HOPPER
@pytest.mark.parametrize(("dtype", "natural"), HOOK_FORMS.values(), ids=HOOK_FORMS)
@pytest.mark.parametrize("hooks", FORWARD_HOOKS)
def the_forward_is_on_par_under_every_hook_on_an_h100(hooks, dtype, natural):
    """The forward under each hook compiled on an H100."""
    _check_hooks(hooks, dtype, natural, interpret=False)


@ON_HOPPER
@pytest.mark.parametrize("form", BACKWARD_FORMS)
@pytest.mark.parametrize("case", CASES)
def the_backward_is_on_par_over_every_call_form_on_an_h100(case, form):
    """The backward in both forms over each of the template core's call forms compiled on an H100."""
    _check_call_form(case, interpret=False, backward=True, form=form)


@ON_HOPPER
@pytest.mark.parametrize("form", ["forward", *BACKWARD_FORMS])
@pytest.mark.parametrize("case", RUN_CASES)
def a_call_over_runs_is_on_par_on_an_h100(case, form):
    """A decision row's runs compiled on an H100, the forward and the backward in each form."""
    backward = form != "forward"
    _check_call_form(case, interpret=False, backward=backward, form=form if backward else "default")


@ON_HOPPER
def a_causal_backward_of_more_keys_than_queries_is_on_par_on_an_h100():
    """A causal call of 64 queries over 256 keys compiled on an H100, where a consumer waiting for a load
    the producer never issues hangs (the interpreted test's case)."""
    _check_backward("causal", (2, 64, 4, 2), form="default", interpret=False, keys=256)


@ON_HOPPER
@pytest.mark.parametrize("form", ["default", "accurate"])
@pytest.mark.parametrize("hooks", BACKWARD_HOOKS)
def the_backward_is_on_par_under_every_score_hook_on_an_h100(hooks, form):
    """The backward in both forms under each score hook compiled on an H100."""
    _check_hooked_backward(hooks, form=form, interpret=False)


def _residuals(shape) -> tuple:
    """A training forward's residuals' shapes for a call of `shape` `[B, Q, H, D]`, zeros (`backward` binds
    its arguments only)."""
    batch, queries, heads, width = shape
    stats = jnp.zeros((batch, heads, queries), jnp.float32)
    return (stats, stats, jnp.zeros((batch, heads, queries), jnp.int32),
            template.Split(jnp.zeros((batch, heads, queries, width), jnp.float32), stats, stats, stats))


def test_an_fp32_forwards_parts_are_refused_above_the_default_precision():
    """An fp32 inference call's Mosaic forward on an H100 (its operands' bf16 parts, `MosaicForward.parts`)
    at the default precision is taken, and refused under HIGHEST: its parts' products sum in the tensor cores'
    accumulator with bf16 rounding, whereas an fp32 product above the default precision asks exact
    (`product.promoted`), so another mainloop takes it."""
    query = jnp.zeros((1, 128, 2, 64), jnp.float32)
    spans = template.spans(128, 128, 1, causal=True)
    with generation.assumed("sm90"):
        family = attention_mosaic_program.bundle("sm90", jnp.float32)
        op, args = attention_mosaic._forward_call(query, query, query, spans, None, scale=None, natural=False)
        bound = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        assert op.parts > 1
        with jax.default_matmul_precision("default"):
            assert op.refusal(bound, family) is None
        with jax.default_matmul_precision("highest"):
            refused = op.refusal(bound, family)
    assert refused is not None and refused.code == "dtype"


def _host_primitives(jaxpr) -> list:
    """Primitives in `jaxpr` outside native GPU/TPU kernel bodies (`programs.bodies`), where host
    `lax.cond` / `lax.while_loop` primitives cause XLA host syncs."""
    from dew.nn import programs

    found = []
    for eqn in jaxpr.eqns:
        found.append(eqn.primitive)
        for sub in programs.bodies(eqn):
            found.extend(_host_primitives(sub))
    return found


def _unconditional_host_eqns(jaxpr) -> list:
    """Equations run unconditionally on the host (walking through calls, skipping rare branches/loops and
    opaque kernel bodies via `programs.bodies`)."""
    from dew.nn import programs

    found = []
    for eqn in jaxpr.eqns:
        found.append(eqn)
        if eqn.primitive not in (jax.lax.cond_p, jax.lax.while_p):
            for sub in programs.bodies(eqn):
                found.extend(_unconditional_host_eqns(sub))
    return found


def test_a_mosaic_forward_emits_no_host_sync_cond_for_scaled_guard():
    """Row 15740, 15938: an inference or `Kept.OUTPUT` Mosaic forward (unhooked or with a pointwise output
    gate) emits no host-level `lax.cond` for `algebra.may_scale`, no unconditional full-output `select_n_p`
    for an inactive scaled rewalk, and no `lax.while_loop` where the target rewalks in place."""
    cases = (
        ("sm90", (1, 4096, 16, 4, 256), template.Kept.OUTPUT, 256, False),
        ("sm90", (1, 4096, 16, 4, 256), template.Kept.OUTPUT, 256, True),
        ("sm90", (2, 4096, 16, 4, 128), template.Kept.NONE, None, False),
        ("sm90", (1, 512, 2, 1, 64), template.Kept.OUTPUT, None, False),
        ("sm80", (2, 4096, 16, 4, 128), template.Kept.OUTPUT, None, True),
    )
    for gen, shape, residuals, window, gated in cases:
        rows, tokens, heads, kv_heads, width = shape
        spans = template.spans(tokens, tokens, rows, causal=window is None, sliding_window=window)
        q = jax.ShapeDtypeStruct((rows, tokens, heads, width), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((rows, tokens, kv_heads, width), jnp.bfloat16)

        def forward(query, key, value, gate, *, sp=spans, res=residuals, is_gated=gated):
            hooks = (template.Hooks(output=Hook(lambda out, g: out * jax.nn.sigmoid(g),
                                                (Side(gate, template.Kind.OUTPUT),)))
                     if is_gated else None)
            return attention_mosaic.forward(query, key, value, sp, hooks, residuals=res)

        with generation.assumed(gen):
            target = generation.gpu_target()
            assert not attention_mosaic.streams(q, target), (gen, shape)
            in_place_target = target.launch_seconds is not None and tokens >= 4096
            traced = jax.make_jaxpr(forward)(q, k, k, q)
        primitives = _host_primitives(traced.jaxpr)
        assert jax.lax.cond_p not in primitives, (gen, gated, primitives)
        assert (jax.lax.while_p not in primitives) == in_place_target, (gen, shape, gated, primitives)
        out_selects = [eqn for eqn in _unconditional_host_eqns(traced.jaxpr)
                       if eqn.primitive is jax.lax.select_n_p
                       and getattr(eqn.outvars[0].aval, "size", 0) >= rows * tokens * heads * width]
        assert not out_selects, (gen, shape, out_selects)


@INTERPRETS
def test_active_guarded_scaled_forward_matches_ordinary_and_extreme_values_interpreted():
    """Row 15740: the device-gated in-place scaled launch (including pointwise output hooks across column
    blocks) leaves ordinary (`may_scale == False`) outputs untouched and overwrites them cleanly when
    `may_scale == True`, including when folded logits cross `FOLD_REACH` and trigger Pass 2."""
    for residuals, gated in (
            (template.Kept.NONE, False),
            (template.Kept.OUTPUT, False),
            (template.Kept.OUTPUT, True),
    ):
        queries, keys, width = 64, 128, 128 if gated else 64
        spans = template.spans(queries, keys, 1, causal=False)
        streams = jax.random.split(jax.random.key(7), 4)
        q, k, v, g = (jax.random.normal(stream, (1, count, 2, width), jnp.float32)
                      for stream, count in zip(streams, (queries, keys, keys, queries), strict=True))
        q_ord, k_ord, v_ord, g_ord = (arr.astype(jnp.bfloat16) for arr in (q, k, v, g))
        hooks = (template.Hooks(output=Hook(
            lambda out, gate, w=width: out * jax.nn.sigmoid(gate) * (out.shape[-1] / w),
            (Side(g_ord, template.Kind.OUTPUT),))) if gated else None)
        fixed_hooks = (template.Hooks(output=Hook(
            lambda out, gate: out * jax.nn.sigmoid(gate),
            (Side(g_ord, template.Kind.OUTPUT),))) if gated else None)
        tiles = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=64 if gated else None)
        with _device(interpret=True), _pinned(tiles):
            ordinary = attention_mosaic.forward(q_ord, k_ord, v_ord, spans, hooks,
                                                residuals=residuals, interpret=True)
            # Unscaled forward (`bounded=True`) with the fixed-width equivalent hook must be bit-identical
            # when `may_scale == False` (also confirming `out.shape[-1] == width` at the whole-tile trace).
            unscaled = attention_mosaic.forward(q_ord, k_ord, v_ord, spans, fixed_hooks,
                                                residuals=residuals, interpret=True, bounded=True)
        ord_out = ordinary[0] if residuals is template.Kept.OUTPUT else ordinary
        uns_out = unscaled[0] if residuals is template.Kept.OUTPUT else unscaled
        np.testing.assert_array_equal(np.asarray(ord_out), np.asarray(uns_out))
        if residuals is template.Kept.OUTPUT:
            np.testing.assert_array_equal(np.asarray(ordinary[1]), np.asarray(unscaled[1]))
            np.testing.assert_array_equal(np.asarray(ordinary[2]), np.asarray(unscaled[2]))

        # Extreme values (`may_scale == True`, two equal-weight 3e38 keys overflowing unscaled fp32 sums)
        # and extreme logits crossing FOLD_REACH (triggering Pass 2):
        q_ext = q_ord.at[:, :, 0].set(jnp.bfloat16(0.0)).at[:, :, 0, 0].set(jnp.bfloat16(1024.0))
        k_ext = (k_ord.at[:, :, 0].set(jnp.bfloat16(0.0))
                 .at[:, :2, 0, 0].set(jnp.bfloat16(2048.0)))
        v_ext = v_ord.at[:, :, 0].set(jnp.bfloat16(0.0)).at[:, :2, 0].set(jnp.bfloat16(3e38))
        v_small = v_ext * jnp.bfloat16(2.0 ** -64)
        with _device(interpret=True), _pinned(tiles):
            ext = attention_mosaic.forward(q_ext, k_ext, v_ext, spans, hooks,
                                           residuals=residuals, interpret=True)
            direct_scaled = attention_mosaic.forward(q_ext, k_ext, v_ext, spans, fixed_hooks,
                                                     residuals=residuals, interpret=True, scaled=True)
            small = attention_mosaic.forward(q_ext, k_ext, v_small, spans, fixed_hooks,
                                             residuals=residuals, interpret=True)
        ext_out = np.asarray((ext[0] if residuals is template.Kept.OUTPUT else ext)[:, :, 0], np.float32)
        dir_val = direct_scaled[0] if residuals is template.Kept.OUTPUT else direct_scaled
        dir_out = np.asarray(dir_val[:, :, 0], np.float32)
        small_val = small[0] if residuals is template.Kept.OUTPUT else small
        small_out = np.asarray(small_val[:, :, 0], np.float32)
        assert np.all(np.isfinite(ext_out)), ext_out
        np.testing.assert_array_equal(ext_out, dir_out)
        np.testing.assert_array_equal(ext_out, small_out * np.float32(2.0 ** 64))
        if residuals is template.Kept.OUTPUT:
            np.testing.assert_array_equal(np.asarray(ext[1][:, 0]), np.asarray(direct_scaled[1][:, 0]))
            np.testing.assert_array_equal(np.asarray(ext[2][:, 0]), np.asarray(direct_scaled[2][:, 0]))
            np.testing.assert_array_equal(np.asarray(ext[1][:, 0]), np.asarray(small[1][:, 0]))
            np.testing.assert_array_equal(np.asarray(ext[2][:, 0]), np.asarray(small[2][:, 0]))


@INTERPRETS
def test_mixed_width_column_plan_declines_in_place_and_matches_reference_interpreted():
    """Row 15740: a manually pinned mixed-width column plan (Dv=128, columns=48 -> 48 + 48 + 32) that fits
    the scaled op's register model cannot use `_launch`'s uniform block-index encoding in place; both main
    and relaunch guards decline in-place and the out-of-place fallback writes every column including
    96..127."""
    queries, keys, d_k, d_v = 64, 64, 64, 128
    spans = template.spans(queries, keys, 1, causal=False)
    streams = jax.random.split(jax.random.key(19), 4)
    q = jax.random.normal(streams[0], (1, queries, 2, d_k), jnp.float32).astype(jnp.bfloat16)
    k = jax.random.normal(streams[1], (1, keys, 2, d_k), jnp.float32).astype(jnp.bfloat16)
    v = jax.random.normal(streams[2], (1, keys, 2, d_v), jnp.float32).astype(jnp.bfloat16)
    g = jax.random.normal(streams[3], (1, queries, 2, d_v), jnp.float32).astype(jnp.bfloat16)
    # Column-varying extreme values and gate so any wrong block offset or stale tail columns show up clearly.
    q_ext = q.at[:, :, 0].set(jnp.bfloat16(0.0)).at[:, :, 0, 0].set(jnp.bfloat16(1024.0))
    k_ext = k.at[:, :, 0].set(jnp.bfloat16(0.0)).at[:, :2, 0, 0].set(jnp.bfloat16(2048.0))
    cols = jnp.linspace(1.8, 3.0, d_v, dtype=jnp.float32).astype(jnp.bfloat16)
    v_ext = v.at[:, :, 0].set(jnp.bfloat16(0.0)).at[:, :2, 0, :].set(cols * jnp.bfloat16(1e38))
    v_small = v_ext * jnp.bfloat16(2.0 ** -64)
    hooks = template.Hooks(output=Hook(lambda out, gate: out * jax.nn.sigmoid(gate),
                                       (Side(g, template.Kind.OUTPUT),)))
    # 64x64 c1 wgmma on sm90 (which has measured `launch_seconds`, so uniform columns rewalk in place)
    # fits scaled_op's register model at columns=48 so the mixed-width pin is kept by scaled_op.
    uniform = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=64)
    main_mixed = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=48)
    relaunch_mixed = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=64, relaunch_columns=48)
    # At production size (where uniform columns rewalk in place on sm90), both main-mixed and relaunch-mixed
    # pins must decline in-place for the scaled guard (`bounded=False`) and natural rewalk (`bounded=True`).
    big_spans = template.spans(4096, 4096, 2, causal=False)
    big_q = jax.ShapeDtypeStruct((2, 4096, 16, d_k), jnp.bfloat16)
    big_k = jax.ShapeDtypeStruct((2, 4096, 4, d_k), jnp.bfloat16)
    big_v = jax.ShapeDtypeStruct((2, 4096, 4, d_v), jnp.bfloat16)
    big_g = jax.ShapeDtypeStruct((2, 4096, 16, d_v), jnp.bfloat16)

    def traced_primitives(tiles, *, bounded: bool):
        with generation.assumed("sm90"), _pinned(tiles):
            traced = jax.make_jaxpr(
                lambda query, key, value, gate: attention_mosaic.forward(
                    query, key, value, big_spans,
                    template.Hooks(output=Hook(lambda out, gg: out * jax.nn.sigmoid(gg),
                                               (Side(gate, template.Kind.OUTPUT),))),
                    residuals=template.Kept.OUTPUT, bounded=bounded))(big_q, big_k, big_v, big_g)
        return _host_primitives(traced.jaxpr)

    uniform_prims = traced_primitives(uniform, bounded=False)
    assert jax.lax.cond_p not in uniform_prims and jax.lax.while_p not in uniform_prims
    assert jax.lax.while_p not in traced_primitives(uniform, bounded=True)
    for tiles in (main_mixed, relaunch_mixed):
        assert jax.lax.cond_p in traced_primitives(tiles, bounded=False), tiles
        assert jax.lax.while_p in traced_primitives(tiles, bounded=True), tiles
    with _device(interpret=True), _pinned(main_mixed):
        ext = attention_mosaic.forward(q_ext, k_ext, v_ext, spans, hooks,
                                       residuals=template.Kept.OUTPUT, interpret=True)
        direct_scaled = attention_mosaic.forward(q_ext, k_ext, v_ext, spans, hooks,
                                                 residuals=template.Kept.OUTPUT, interpret=True, scaled=True)
        small = attention_mosaic.forward(q_ext, k_ext, v_small, spans, hooks,
                                         residuals=template.Kept.OUTPUT, interpret=True)
    ext_out = np.asarray(ext[0][:, :, 0], np.float32)
    dir_out = np.asarray(direct_scaled[0][:, :, 0], np.float32)
    small_out = np.asarray(small[0][:, :, 0], np.float32)
    assert np.all(np.isfinite(ext_out)), ext_out
    np.testing.assert_array_equal(ext_out, dir_out)
    np.testing.assert_array_equal(ext_out, small_out * np.float32(2.0 ** 64))


def test_causal_gpu_launches_order_tiles_slowest_and_heads_fastest():
    """Causal non-persistent GPU launches put their tile axis on `grid[0]` (CUDA `gridDim.z`, slowest)
    and `heads` on `grid[2]` (`gridDim.x`, fastest) across forward, shared-keys, fused, and two-launch
    backward so longest tiles run in wave 0 and GQA heads share L2; full and spans launches keep
    `(heads, batch, tiles)` so one head's Q/dO stays warm in L2."""
    from reference_error import equations

    batch, tokens, heads, kv_heads = 2, 1024, 8, 2

    def grids_of(jaxpr) -> list[tuple[tuple[int, ...], tuple[str, ...]]]:
        found = []
        for eqn in equations(jaxpr):
            if eqn.primitive.name != "mpmd_map":
                continue
            for mesh in eqn.params.get("meshes", ()):
                grid = getattr(mesh, "grid", None)
                if grid is not None and len(grid) == 3:
                    found.append((tuple(grid), tuple(mesh.grid_names)))
        return found

    blocks = jax.ShapeDtypeStruct((batch, tokens), jnp.int32)
    forms = (
        ("causal", lambda _b: template.spans(tokens, tokens, batch, causal=True), True),
        ("full", lambda _b: template.spans(tokens, tokens, batch, causal=False), False),
        ("spans", lambda b: template.spans(tokens, tokens, batch, causal=True, block_groups=b), False),
    )
    with generation.assumed("sm90"):
        for label, spans_of, expect_tiles_first in forms:
            for width, accurate in ((128, False), (256, False), (128, True)):
                q = jax.ShapeDtypeStruct((batch, tokens, heads, width), jnp.bfloat16)
                k = jax.ShapeDtypeStruct((batch, tokens, kv_heads, width), jnp.bfloat16)
                row = jax.ShapeDtypeStruct((batch, heads, tokens), jnp.float32)
                idx = jax.ShapeDtypeStruct((batch, heads, tokens), jnp.int32)
                split = template.Split(jax.ShapeDtypeStruct((batch, heads, tokens, width), jnp.float32),
                                       row, row, row)
                if not accurate and width == 128:
                    fwd_jaxpr = jax.make_jaxpr(
                        lambda q, k, v, b, sp=spans_of: attention_mosaic.forward(
                            q, k, v, sp(b), None, residuals=template.Kept.SPLIT))(q, k, k, blocks).jaxpr
                    fwd_grids = grids_of(fwd_jaxpr)
                    assert fwd_grids, f"expected 3D Mosaic GPU forward launch for {label}"
                    for grid, names in fwd_grids:
                        if expect_tiles_first:
                            assert names == ("q_tiles", "batch", "heads") and grid[1:] == (batch, heads), (
                                label, grid, names)
                        else:
                            assert names == ("heads", "batch", "q_tiles") and grid[:2] == (heads, batch), (
                                label, grid, names)
                bwd_jaxpr = jax.make_jaxpr(
                    lambda q, k, v, do, r, b, sp=spans_of, acc=accurate: attention_mosaic.backward(
                        q, k, v, sp(b), None, do, residuals=r, accurate=acc))(
                    q, k, k, q, (row, row, idx, split), blocks).jaxpr
                bwd_grids = grids_of(bwd_jaxpr)
                assert bwd_grids, (
                    f"expected 3D Mosaic GPU backward launch for {label} width={width} acc={accurate}")
                for grid, names in bwd_grids:
                    tile_name = names[0] if expect_tiles_first else names[2]
                    assert tile_name in ("q_tiles", "k_tiles"), (label, width, accurate, grid, names)
                    if expect_tiles_first:
                        assert names == (tile_name, "batch", "heads") and grid[1:] == (batch, heads), (
                            label, width, accurate, grid, names)
                    else:
                        assert names == ("heads", "batch", tile_name) and grid[:2] == (heads, batch), (
                            label, width, accurate, grid, names)


def test_causal_backward_tiles_heads_to_fit_l2_and_matches_reference():
    """Causal backward GPU launches tile `(batch, heads)` into L2-fitting `("groups", tile, "local_heads")`
    groups when all heads' streamed Q/dO/dQ (or K/V) exceed `GpuTarget.l2_bytes`, keeping GQA siblings
    together for `q_tiles`, and match `template.reference` under interpreted execution when grouped."""
    import dataclasses

    from reference_error import equations

    from dew.nn.kernels import targets

    def grids_of(jaxpr) -> list[tuple[tuple[int, ...], tuple[str, ...]]]:
        return [(tuple(mesh.grid), tuple(mesh.grid_names))
                for eqn in equations(jaxpr) if eqn.primitive.name == "mpmd_map"
                for mesh in eqn.params.get("meshes", ())
                if getattr(mesh, "grid", None) is not None and len(mesh.grid) == 3]

    batch, tokens, heads, kv_heads = 2, 8192, 32, 8
    spans = template.spans(tokens, tokens, batch, causal=True)
    for target_name, width, expect_k_local in (("sm80", 128, {4, 8}), ("sm80", 256, {2, 4}),
                                               ("sm120", 128, {8, 16}), ("sm120", 256, {4, 8})):
        q = jax.ShapeDtypeStruct((batch, tokens, heads, width), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((batch, tokens, kv_heads, width), jnp.bfloat16)
        row = jax.ShapeDtypeStruct((batch, heads, tokens), jnp.float32)
        idx = jax.ShapeDtypeStruct((batch, heads, tokens), jnp.int32)
        split = template.Split(jax.ShapeDtypeStruct((batch, heads, tokens, width), jnp.float32),
                               row, row, row)
        with generation.assumed(target_name):
            bwd_jaxpr = jax.make_jaxpr(
                lambda q, k, v, do, r: attention_mosaic.backward(
                    q, k, v, spans, None, do, residuals=r, accurate=False))(
                q, k, k, q, (row, row, idx, split)).jaxpr
        grids = grids_of(bwd_jaxpr)
        k_grids = [(grid, names) for grid, names in grids if "k_tiles" in names]
        assert k_grids, (target_name, width, grids)
        for grid, names in k_grids:
            assert names == ("groups", "k_tiles", "local_heads"), (target_name, width, grid, names)
            assert grid[0] * grid[2] == batch * heads and grid[2] in expect_k_local, (
                target_name, width, grid, names)
        for grid, names in [(g, n) for g, n in grids if "q_tiles" in n]:
            if target_name == "sm80":
                assert names == ("groups", "q_tiles", "local_heads") and grid[2] % (heads // kv_heads) == 0
            else:
                assert names == ("q_tiles", "batch", "heads")

    # Interpreted check-1 parity when `(groups, k_tiles/q_tiles, local_heads)` grouping is active.
    b, s, h, kv, d = 2, 128, 4, 2, 64
    small_l2 = dataclasses.replace(targets.TARGETS["sm80"], l2_bytes=200_000)
    q_s = jax.ShapeDtypeStruct((b, s, h, d), jnp.bfloat16)
    k_s = jax.ShapeDtypeStruct((b, s, kv, d), jnp.bfloat16)
    sp = template.spans(s, s, b, causal=True)
    res_s = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(q_s.shape))
    pins = [attention_mosaic.BackwardTiles(block_q=64, block_k=64, stages=2, consumers=1,
                                           fused=fused, family="mma.sync") for fused in (False, True)]
    for pin in pins:
        with generation.assumed(small_l2), _pinned(backward=pin):
            traced_grids = grids_of(jax.make_jaxpr(
                lambda q, k, v, do, r: attention_mosaic.backward(
                    q, k, v, sp, None, do, residuals=r, accurate=False, interpret=True))(
                q_s, k_s, k_s, q_s, res_s).jaxpr)
            assert any(names[0] == "groups" for _, names in traced_grids), (pin.fused, traced_grids)
    _check_backward_each("causal", (b, s, h, kv), [(small_l2, pin) for pin in pins], interpret=True,
                         width=d, value_width=d)


def test_in_place_scaled_forward_filters_incompatible_raw_storage_before_certification():
    """`MosaicForward.legal` enforces `scales_into` for every `into_raw` offer, pin, and spill step-down so
    certification never lowers or captures a replacement config against incompatible raw storage."""
    from dew.nn.kernels import targets
    from dew.nn.kernels.templates import attention_mosaic_forward as mosaic_forward, report

    sm90 = targets.TARGETS["sm90"]
    b, q_len, k_len, h, d = 1, 130, 128, 4, 128
    q = jax.ShapeDtypeStruct((b, q_len, h, d), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((b, k_len, h, d), jnp.bfloat16)
    spans = template.spans(q_len, k_len, b, causal=False)
    active = jax.ShapeDtypeStruct((1,), jnp.int32)

    op, args = attention_mosaic._forward_call(q, k, k, spans, template.Hooks(), scale=None,
                                              natural=attention_mosaic.NATURAL, scaled=True)
    bad_raw = (jax.ShapeDtypeStruct((b, 64, h, d), jnp.bfloat16),)
    raw_192 = (jax.ShapeDtypeStruct((b, 192, h, d), jnp.bfloat16),)
    bad_ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False, into_raw=bad_raw, active=active)
    ba_192 = op.bind(*args, residuals=template.Kept.NONE, interpret=False, into_raw=raw_192, active=active)

    c1 = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA)
    c2 = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA)
    mixed = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=48)
    relaunch_mixed = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=64, relaunch_columns=48)

    with generation.assumed("sm90"):
        assert not op.legal(bad_ba, c1, sm90)
        assert op.derived(bad_ba, sm90) is None
        assert op.legal(ba_192, c1, sm90)
        assert not op.legal(ba_192, c2, sm90)
        assert not op.legal(ba_192, mixed, sm90)
        assert not op.legal(ba_192, relaunch_mixed, sm90)

        # Every initial offer and every post-refusal step-down stays compatible with `raw_192`.
        offered = []
        with report.refusals():
            while (cfg := op.remaining(ba_192)) is not None:
                assert mosaic_forward.scales_into(
                    op, cfg, q, k, k, spans, template.Hooks(), None, raw_192, rows=False, target=sm90), cfg
                offered.append(cfg)
                report.refuse_launch(op, ba_192, cfg, {"attention_forward"})
                if len(offered) >= 3:
                    break
        assert offered, "expected at least one in-place-legal scaled config for padded_q=192"

        # An exact pin targeting the out-of-place scaled launch must be honored rather than silently
        # retuning an unpinned in-place launch.
        scaled_ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        exact_cfg = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA, columns=64)
        assert op.pinnable(scaled_ba, exact_cfg)
        with tuning.pinned({tuning._launch_key(op.keyed(scaled_ba)): exact_cfg}), tuning.seen() as seen:
            jax.eval_shape(lambda q_, k_: attention_mosaic.forward(q_, k_, k_, spans, template.Hooks(),
                                                                   interpret=False), q, k)
        scaled_seen = [entry.config for entry in seen
                       if isinstance(entry.op, attention_mosaic.MosaicForward) and entry.op.scaled]
        assert scaled_seen and all(isinstance(cfg, attention_mosaic.Tiles)
                                   and op.tuning_config(cfg.main_walk()) == exact_cfg
                                   for cfg in scaled_seen), scaled_seen


def test_reference_forward_skips_scaled_contraction_and_prunes_dead_terms():
    """Forward-only `template.reference` evaluates `held_mean` without tracing `scaled_contraction`, and
    differentiated hookless fp32 `template.reference` prunes unused narrowing and initial-state terms."""
    from reference_error import equations

    q = jax.ShapeDtypeStruct((1, 32, 2, 32), jnp.float32)
    spans = template.spans(32, 32, 1, causal=True)
    fwd_jaxpr = jax.make_jaxpr(lambda x, y, z: template.reference(x, y, z, spans))(q, q, q).jaxpr
    fwd_sc = [e for e in equations(fwd_jaxpr) if e.primitive.name == "scaled_contraction"]
    assert not fwd_sc, fwd_sc

    def vjp_ref(x, y, z, do):
        out, pull = jax.vjp(lambda a, b, c: template.reference(a, b, c, spans), x, y, z)
        return out, pull(do)

    bwd_jaxpr = jax.make_jaxpr(vjp_ref)(q, q, q, q).jaxpr
    bwd_sc = [e for e in equations(bwd_jaxpr) if e.primitive.name == "scaled_contraction"]
    assert bwd_sc and all(len(e.params["form"].divisor) <= 1 for e in bwd_sc), bwd_sc
    assert all(len(e.params["form"].terms) <= 3 for e in bwd_sc), bwd_sc

