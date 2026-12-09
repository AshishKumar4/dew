"""The attention template's Pallas-Triton mainloop (`attention_triton`): its forward and backward on par with
`attention.reference` from float64 across every call form, head width and hook, here interpreted and on a GPU
(tests/test_gpu_attention.py). The backward's sweeps over call forms and score hooks are modules of their
own (tests/test_attention_triton_backward.py, tests/test_attention_triton_hooks.py): a GPU tier prepares a
file a unit, and this one whole passed its unit's deadline (row 12671)."""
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
"""The forward's declared draws (check 1), sized by `seeds_for`."""

ALL_HOOKS_SEEDS = 32
"""The draws of a site with every hook at once, which `seeds_for` sizes at 32: the reference compared with
itself resolves PARITY only there."""

IRREGULAR = {"full-irregular": {"shape": (257, 385)},
             "causal-irregular": {"causal": True, "shape": (257, 385)}}
"""Calls of more tiles than the core's cases, of no whole multiple of any tile: every config walks
several key tiles, a query's maximum moving across them, and the full call holds whole tiles every
query of a block sees. The CPU walks them at 32-key tiles (13 of them); the GPU sweeps walk them at every
config, 128-key tiles among them, with the real dot. (Interpreted, XLA:CPU's fp32 product over a
128-by-128 tile rounds the same entries 1.554 times as far from float64 as the reference's whole
257-by-385 product does, over 10 draws; recorded 2026-10-21, ledger 882.)"""


pytestmark = pytest.mark.usefixtures("interpreted_as_an_a100")


def geometry(case: dict) -> tuple[int, int]:
    """`case`'s query and key counts: its own `shape`, or the core's (`test_attention_template`)."""
    return case["shape"] if "shape" in case else core_geometry(case)


PINNED = (attention_triton.Tiles(32, 32, 4, 2), attention_triton.Tiles(64, 32, 4, 2),
          attention_triton.Tiles(128, 64, 4, 2))
"""The configs each case runs at on the CPU, where interpreting every tile (`FORWARD_TILES`) would take
hours; a GPU runs each (`every_config_on_a_gpu`, a cell of tests/test_gpu_attention.py)."""


def drawing(queries: int, keys: int, dtype, width: int = 32, value_width: int = 32):
    """A draw of queries `[2, queries, 4, width]` over keys `[2, keys, 2, width]` and values of
    `value_width`, two query heads a key head."""
    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        query = jax.random.normal(streams[0], (ROWS, queries, 4, width), jnp.float32).astype(dtype)
        key = jax.random.normal(streams[1], (ROWS, keys, 2, width), jnp.float32).astype(dtype)
        value = jax.random.normal(streams[2], (ROWS, keys, 2, value_width), jnp.float32)
        return query, key, value.astype(dtype)

    return draw


def hooks_for(names: tuple[str, ...], queries: int, value_width: int, gate=None) -> template.Hooks:
    """The hooks `names` asks for: a softcap and ALiBi as one score_mod, sinks as the initial state, an
    output gate."""
    slopes = jnp.asarray(alibi_slopes(4), jnp.float32)

    def score_mod(s, q_pos, k_pos, *params):
        if "softcap" in names:
            s = SOFTCAP * jnp.tanh(s / SOFTCAP)
        if "alibi" in names:
            s = s + params[0].astype(s.dtype) * k_pos.astype(s.dtype)
        return s

    def output_mod(o, gate):
        return o * jax.nn.sigmoid(gate.astype(o.dtype))

    scoring = "softcap" in names or "alibi" in names
    return template.Hooks(
        score=Hook(score_mod if scoring else None,
                   (Side(slopes, template.Kind.HEAD),) if "alibi" in names else ()),
        initial=(template.sinks(jnp.asarray(SINKS, jnp.float32), ROWS, queries, value_width)
                 if "sinks" in names else None),
        output=Hook(output_mod if "gate" in names else None,
                    (Side(jnp.asarray(gate), template.Kind.OUTPUT),) if "gate" in names else ()))


HOOKS = {"none": (), "softcap": ("softcap",), "sinks": ("sinks",),
         "alibi": ("alibi",), "gate": ("gate",),
         "all": ("alibi", "gate", "sinks", "softcap")}

FORMS = ("full", "causal", "causal-window", "two-sided-window", "causal-chunk", "documents",
         "causal-documents-window", "cross-causal", "cross-causal-lengths-starts", "lengths-starts")


def gate_of(queries: int, value_width: int) -> np.ndarray:
    return np.random.default_rng(99).standard_normal((ROWS, queries, 4, value_width)).astype(np.float32)


def check(case: dict, names: tuple[str, ...], dtype, config: attention_triton.Tiles, **options):
    """`check_each` at the one `config`."""
    check_each(case, names, dtype, (config,), **options)


def check_each(case: dict, names: tuple[str, ...], dtype, configs, *, residuals: bool = False,
               width: int = 32, value_width: int = 32, natural: bool | tuple[bool, ...] = template.NATURAL,
               mainloop: str | tuple[str, ...] = "triton"):
    """`attention_triton.forward` pinned at each of `configs` (or with `mainloop` "portable" the plain-JAX
    mainloop's `attend` at their tiles) on par with `template.reference` over `case`'s keys and the hooks
    `names`, at the site's declared seeds, its exponent `natural` or the fold (or both as a tuple): one check
    of every `(config, natural, mainloop)` arm, each its own leaves, so each draw's reference and its float64
    truth are computed once for all."""
    queries, keys = geometry(case)
    gate = gate_of(queries, value_width) if "gate" in names else None
    naturals = natural if isinstance(natural, tuple) else (natural,)
    mainloops = mainloop if isinstance(mainloop, tuple) else (mainloop,)
    arms = [(config, nat, ml) for config in configs for nat in naturals for ml in mainloops]
    multi = len(naturals) > 1 or len(mainloops) > 1
    arm_keys = [f"{config}-natural={nat}-{ml}" if multi else str(config) for config, nat, ml in arms]
    # The maxima are in the logits' own units, raw products in the raw form (`algebra.Forward.raw`), the
    # query's taken by its scale's power of two (`template.prescale`), taken to the reference's natural ones
    # as the algebra takes them (`algebra.Forward.naturalized`).
    power, scale = template.prescale(dtype, width, width ** -0.5)

    def at(config, nat: bool, ml: str, query, key, value, spans, hooks, spec):
        if ml == "portable":
            tiles = attention_portable.Tiles(config.block_q, config.block_k, attention_triton.BLOCK)
            out = attention_portable.xla_mainloop(tiles, query, key, value, spans, hooks, residuals=residuals,
                                                  natural=nat)
        else:
            with tuning.pinned({attention_triton.TritonForward: config}):
                out = attention_triton.forward(query, key, value, spans, hooks, residuals=residuals,
                                               natural=nat, interpret=not ON_GPU)
        # The maxima and denominators the reference keeps too; the anchor keys only the backward reads,
        # held to its gradients (`check_backward`).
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

    assert_as_exact(jax.jit(ours), jax.jit(xla), drawing(queries, keys, dtype, width, value_width),
                    f"{mainloop} forward {case} {sorted(names)} {jnp.dtype(dtype).name} {list(configs)} "
                    f"natural {natural}",
                    seeds=ALL_HOOKS_SEEDS if names == HOOKS["all"] else SEEDS)


DTYPE_IDS = [jnp.dtype(dtype).name for dtype in attention_triton.DTYPES]


_FORM_BATCHES = [FORMS[:len(FORMS) // 2], FORMS[len(FORMS) // 2:]]


@pytest.mark.parametrize("forms", _FORM_BATCHES, ids=["part-a", "part-b"])
def test_the_forward_is_on_par_over_every_call_form(forms):
    """Each call form's keys (`template.spans`), fp32, no hooks, across all pinned configs in one pass."""
    for form in forms:
        check_each(CASES[form], HOOKS["none"], jnp.float32, PINNED)


_OTHER_FORWARD_FORMS = tuple(form for form in CASES if form not in FORMS)
_OTHER_FORWARD_BATCHES = [_OTHER_FORWARD_FORMS[i:i + 5] for i in range(0, len(_OTHER_FORWARD_FORMS), 5)]


@pytest.mark.parametrize("forms", _OTHER_FORWARD_BATCHES,
                         ids=[f"part-{i}" for i in range(len(_OTHER_FORWARD_BATCHES))])
def test_the_forward_is_on_par_over_the_core_s_other_call_forms(forms):
    """The rest of the template core's call forms (`test_attention_template.CASES`), at one config."""
    for form in forms:
        check(CASES[form], HOOKS["none"], jnp.float32, PINNED[1])


def test_the_plain_forward_is_on_par_over_runs():
    """Each query's runs (`test_attention_template.RUN_CASES`), a decision row's: the plain-JAX mainloop
    walks each query block's ranges in turn, at tiles that part its fragments."""
    for form in RUN_CASES:
        check_each(RUN_CASES[form], HOOKS["none"], jnp.float32, PINNED[:3], mainloop="portable")


@pytest.mark.parametrize("form", RUN_CASES)
def test_the_frozen_mainloop_is_on_par_over_runs(form):
    """Each query's runs (`test_attention_template.RUN_CASES`), a decision row's: the Pallas-Triton
    mainloop walks each query block's runs' envelope (`attention.block_map`), each entry masked by its
    runs (`within`), its forward and backward on par across pinned tiles sharing one reference (check 1;
    row 4862)."""
    check_backward_each(RUN_CASES[form], (), jnp.float32, [(cfg, None) for cfg in PINNED[:2]],
                        forward_configs=PINNED[:2])


def test_one_run_a_query_is_the_interval_the_frozen_mainloop_walks():
    """One run a query (`test_attention_template.ONE_RUN`, a chunked or banded local-attention layer's runs)
    is one key interval, which the Pallas-Triton mainloop walks forward and backward (ledger 1991)."""
    check_backward_each(ONE_RUN, (), jnp.float32, [(cfg, None) for cfg in PINNED[:2]],
                        forward_configs=PINNED[:2])


_HOOK_ITEMS = tuple(HOOKS.items())
_HOOK_BATCHES = [_HOOK_ITEMS[:len(_HOOK_ITEMS) // 2], _HOOK_ITEMS[len(_HOOK_ITEMS) // 2:]]


@pytest.mark.parametrize("dtype", attention_triton.DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("batch", _HOOK_BATCHES, ids=["hooks-a", "hooks-b"])
def test_the_forward_is_on_par_under_every_hook(batch, dtype):
    """Each hook over causal packed documents under a window, the residuals too, at one config, in both
    forms of the exponent sharing one reference and truth per draw."""
    for _, hooks in batch:
        check_each(CASES["causal-documents-window"], hooks, dtype, (PINNED[1],), residuals=True,
                   natural=(False, True))


HEAD_WIDTHS = [(32, 32), (64, 64), (80, 48), (128, 128), (192, 160)]
"""The (query, value) head widths both mainloops' forwards are checked at (kernel-templates.md §A row 23's 32
to 256): powers of two from the narrowest, and widths that ride in zero-padded to the next (80 and 48 to 128
and 64, 192 and 160 to 256), values narrower than keys."""


_FORWARD_WIDTH_BATCHES = [HEAD_WIDTHS[:3], HEAD_WIDTHS[3:]]


@pytest.mark.parametrize("widths", _FORWARD_WIDTH_BATCHES, ids=["narrow", "wide"])
def test_the_forward_is_on_par_at_head_widths_padded_to_powers_of_two(widths):
    """The forward at each of `HEAD_WIDTHS`, on the Pallas-Triton mainloop and the plain-JAX one."""
    for width, value_width in widths:
        check_each(CASES["causal"], HOOKS["none"], jnp.bfloat16, (PINNED[0],), width=width,
                   value_width=value_width, mainloop=("triton", "portable"))


@pytest.mark.parametrize("case", IRREGULAR)
def test_the_forward_walks_many_key_tiles(case):
    """The irregular calls (`IRREGULAR`) at 32-key tiles, every hook, fp32: at `(97, 129)` (4 irregular query
    tiles over 5 irregular key tiles, matching `test_the_backward_walks_many_key_tiles`), the maximum moves
    across key tiles and whole tiles take the unmasked path."""
    call = {**IRREGULAR[case], "shape": (97, 129)}
    check(call, HOOKS["all"], jnp.float32, PINNED[0], residuals=True)


def test_a_query_that_sees_no_key_reads_zero_and_a_sink_keeps_its_share():
    """Padding queries (id 0) see nothing: their output and denominator are zero without sinks; with
    sinks their denominator is the sink's one and their output still zero."""
    case = CASES["documents"]
    queries, keys = geometry(case)

    def ours(query, key, value):
        spans = template.spans(queries, keys, ROWS, **arguments(case))
        padding = (spans.query_ids == 0)[..., None]
        with tuning.pinned({attention_triton.TritonForward: PINNED[0]}):
            out, _, total, *_ = attention_triton.forward(query, key, value, spans, residuals=True,
                                                         interpret=not ON_GPU)
            sinks = hooks_for(HOOKS["sinks"], queries, 32)
            _, _, sunk, *_ = attention_triton.forward(query, key, value, spans, sinks, residuals=True,
                                                      interpret=not ON_GPU)
        return (jnp.where(padding[..., None], out, 0.0),
                jnp.where(padding, total.transpose(0, 2, 1), 0.0),
                jnp.where(padding, sunk.transpose(0, 2, 1), 1.0),
                jnp.any(padding))

    def reference(query, key, value):
        del key, value
        return (np.zeros(query.shape, np.float64),
                np.zeros((*query.shape[:2], 4), np.float64),
                np.ones((*query.shape[:2], 4), np.float64),
                np.ones((), bool))

    assert_as_exact(jax.jit(ours), as_given(reference), drawing(queries, keys, jnp.float32),
                    "padding query and sink", seeds=8)

SCORE_HOOKS = {"none": (), "softcap": ("softcap",), "sinks": ("sinks",), "alibi": ("alibi",),
               "temperature": ("temperature",), "key-bias": ("key",), "tile-bias": ("tile",),
               "resumed": ("resumed",), "custom-vjp": ("custom",), "row-indexed": ("indexed",),
               "softcap-sinks-alibi": ("softcap", "sinks", "alibi"), "band-bias": ("band",)}
"""The score hooks the backward differentiates, each kind of parameter among them: ALiBi's slopes a
head's, a query's temperature (divided by, so padding's zeros would be infinite slopes), a per-key bias,
a dense bias, a softcap through a `jax.custom_vjp` (which forward-mode differentiation refuses), a bias
indexed off the query's coordinates' column (which reads them at their tile rank), a band of keys about each
query (`template.Kind.BAND`: a row's every key within its band, another's past it, `BAND_ORIGINS`); and the
softmax's initial state as sinks or as a resumed partial."""

BAND_EXTENT = 1
"""A band side's extent in the hooks' draws: its band `band.band_width(1)`, 1024 columns, every key of a
call of the hooks' geometry within it at an origin of -256."""

BAND_ORIGINS = (-256, -1024)
"""Each row's band origin in the hooks' draws (the key its column 0 is, a whole `band.BAND_ALIGN`): the first
row's band holds every key, the second's none, so the step reads and writes it at its column and past it."""


@jax.custom_vjp
def custom_softcap(s):
    """A softcap whose derivative is its own rule, as a hook may call one."""
    return SOFTCAP * jnp.tanh(s / SOFTCAP)


def _custom_softcap_forward(s):
    capped = custom_softcap(s)
    return capped, capped


def _custom_softcap_backward(capped, cotangent):
    return (cotangent * (1 - (capped / SOFTCAP) ** 2),)


custom_softcap.defvjp(_custom_softcap_forward, _custom_softcap_backward)

BACKWARD_SEEDS = {(("alibi",), "float32"): 64, (("alibi",), "bfloat16"): 128,
                  (("alibi",), "float16"): 128, (("sinks",), "bfloat16"): 16,
                  (("resumed",), "float32"): 32, (("resumed",), "bfloat16"): 128,
                  (("resumed",), "float16"): 32, (("softcap", "sinks", "alibi"), "float32"): 64,
                  (("softcap", "sinks", "alibi"), "bfloat16"): 256,
                  (("softcap", "sinks", "alibi"), "float16"): 256}
"""The backward sites' declared draws where `seeds_for` sizes them above `SEEDS`: a head's ALiBi slope
is a gradient of four values a draw, and an initial state's of a few a query."""


def score_hooks(names: tuple, queries: int, keys: int, value_width: int = 32, *, rows: int = ROWS,
                heads: int = 4):
    """The score hooks `names` asks for, as a score_mod and a draw of its parameters and the softmax's
    initial state for a seed (each a `[B, H, ...]` array or `Initial`, fp32, `rows` by `heads` query heads):
    a softcap, ALiBi, a query's temperature, a per-query bias, a per-key bias, a dense bias as one score_mod;
    sinks, or a resumed partial (its maximum, a positive denominator and a numerator of any sign), as the
    initial state."""
    kinds = [kind for name, kind in (("alibi", template.Kind.HEAD), ("temperature", template.Kind.QUERY),
                                     ("query", template.Kind.QUERY), ("key", template.Kind.KEY),
                                     ("tile", template.Kind.TILE))
             if name in names]
    if "band" in names:
        # Its values, then its origins, the QUERY side after it (`template.Kind.BAND`).
        kinds += [template.Kind.BAND, template.Kind.QUERY]

    def base_score_mod(s, q_pos, k_pos, *values):
        values = list(values)
        if "softcap" in names:
            s = SOFTCAP * jnp.tanh(s / SOFTCAP)
        if "indexed" in names:
            s = s + 0.01 * q_pos[:, :1].astype(s.dtype)
        if "alibi" in names:
            s = s + values.pop(0).astype(s.dtype) * k_pos.astype(s.dtype)
        if "temperature" in names:
            s = s / values.pop(0).astype(s.dtype)
        for _ in range(("query" in names) + ("key" in names) + ("tile" in names)):
            s = s + values.pop(0).astype(s.dtype)
        if "band" in names:
            s = s + values.pop(0).astype(s.dtype)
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
    scoring = bool(scored & set(names))
    return (score_mod if scoring else None), tuple(kinds), draw


def floating(grads: tuple, params: tuple) -> tuple:
    """`grads` of the hook parameters `params` that are floating, the ones a gradient is taken along: an
    integer parameter's (a band's origins, `template.Kind.BAND`) is none, `float0` to `jax.vjp`."""
    return tuple(grad for grad, param in zip(grads, params, strict=True)
                 if jnp.issubdtype(param.dtype, jnp.floating))


def joint(config: attention_triton.Tiles, dkv_config: attention_triton.Tiles | None = None):
    """The backward's config of the dQ launch's `config` and the dK/dV launch's warps and stages, from
    `dkv_config` (`config` by default)."""
    other = config if dkv_config is None else dkv_config
    return attention_triton.BackwardTiles(config.block_q, config.block_k, config.warps, config.stages,
                                          other.warps, other.stages)


def gradient_terms(spans: template.KeySpans | Callable[[], template.KeySpans],
                   hooked: Callable | None = None, score: tuple = (),
                   hook_reference: Callable | None = None, *, include_forward: bool = False):
    """Float64 terms for attention backward check-1 sites: computes `(out?, dq, dk, dv)` via jitted
    `traced_attention_terms`, and only where score parameters or initial states are present traces
    `float64_terms` on `hook_reference` (which differentiates only `(params, initial)`). A resumed partial
    takes check 1's own terms (None): its weights start from a state of values."""
    if "resumed" in score:
        return None
    traced_hooks = None if hook_reference is None else functools.partial(float64_terms, hook_reference)

    @jax.jit
    def _operand_terms(query, key, value, dout, params, initial):
        keep = template.dense(spans() if callable(spans) else spans)[:, None]
        wide = tuple(jnp.asarray(param, jnp.float64) if jnp.issubdtype(param.dtype, jnp.floating) else param
                     for param in params)
        sinks = None if initial is None else initial.m[0, :, 0]
        modded = None if hooked is None else (lambda raw: template.score_modded(raw, hooked(wide, None)))
        first = 0 if include_forward else 1
        found_terms = traced_attention_terms(query, key, value, dout, keep, sinks=sinks, score=modded)
        return tuple(found_terms[first:4])

    def terms(query, key, value, dout, *hooks):
        params, initial = hooks if hooks else ((), None)
        found = _operand_terms(query, key, value, dout, params, initial)
        if not params and initial is None:
            return (*found, *hooks)
        assert traced_hooks is not None, "a hooked call's parameters' terms trace its hook reference"
        with jax.enable_x64(new_val=True):
            _, traced = traced_hooks(query, key, value, dout, *hooks)
        return (*found, *traced)

    return terms


def check_backward(case: dict, names: tuple, dtype, config, dkv_config=None, **options):
    """`check_backward_each` at the one `config` pair."""
    check_backward_each(case, names, dtype, ((config, dkv_config),), **options)


def check_backward_each(case: dict, names: tuple, dtype, configs, *, width: int = 32, value_width: int = 32,
                        natural: bool = template.NATURAL, accurate: bool = template.ACCURATE,
                        mainloop: str | tuple[str, ...] = "triton",
                        forms: dict[str, dict[str, bool]] | None = None,
                        forward_configs: tuple[attention_triton.Tiles, ...] = ()):
    """`attention_triton.backward` at each `(config, dkv_config)` of `configs`, its dQ launch at `config`
    and its dK/dV launch at `dkv_config` (`config` too where None; its tiles are always the dQ launch's), or
    with `mainloop` "portable" the plain-JAX mainloop's `backward` at `config`'s tiles (or both as a tuple),
    its every gradient (queries, keys, values, each score parameter, the initial state's) on par with
    `jax.vjp` of the template's XLA arithmetic, from float64: the hooks' parameters and initial state are
    drawn with the operands, so their gradients' truth is float64 too; its exponent `natural` or the fold,
    and its backward `accurate` or the fast form (or every entry of `forms` together). With `forward_configs`,
    each forward config is also checked against the same `jax.vjp` primal output and float64 truth. One check
    of every `(pair, mainloop, form)` arm, each its own leaves, so each draw's reference and its float64
    truth are computed once for all."""
    queries, keys = geometry(case)
    score_mod, kinds, draw_hooks = score_hooks(names, queries, keys, value_width)
    draw_qkv = drawing(queries, keys, dtype, width, value_width)
    mainloops = mainloop if isinstance(mainloop, tuple) else (mainloop,)
    form_map = forms if forms is not None else {"": {"natural": natural, "accurate": accurate}}
    arms = [(pair, ml, fname, opts.get("natural", natural), opts.get("accurate", accurate))
            for pair in configs for ml in mainloops for fname, opts in form_map.items()]
    arm_keys = [
        "-".join(part for part in (
            str(pair), ml if len(mainloops) > 1 else "", fname if len(form_map) > 1 else "") if part)
        for pair, ml, fname, _, _ in arms]
    fwd_keys = [f"fwd-{cfg}" for cfg in forward_configs]

    def draw(seed):
        query, key, value = draw_qkv(seed)
        dout = jax.random.normal(jax.random.key(seed + 1000), (ROWS, queries, 4, value_width), jnp.float32)
        return query, key, value, dout.astype(dtype), *draw_hooks(seed)

    def hooked(params, initial):
        sides = tuple(Side(value, kind) for value, kind in zip(params, kinds, strict=True))
        return template.Hooks(score=Hook(score_mod, sides), initial=initial)

    def at(config, dkv_config, ml: str, nat: bool, acc: bool, spans, hooks, residuals,
           query, key, value, dout, params):
        if ml == "portable":
            tiles = attention_portable.Tiles(config.block_q, config.block_k, attention_triton.BLOCK)
            grads = attention_portable.backward(tiles, query, key, value, spans, hooks, dout,
                                                natural=nat, accurate=acc)
        else:
            with tuning.pinned({attention_triton.TritonBackward: joint(config, dkv_config)}):
                grads = attention_triton.backward(query, key, value, spans, hooks, dout,
                                                  residuals=residuals, natural=nat, accurate=acc,
                                                  interpret=not ON_GPU)
        return grads.query, grads.key, grads.value, floating(grads.score_params, params), grads.initial

    def ours(*inputs):
        spans = template.spans(queries, keys, ROWS, **arguments(case))
        query, key, value, dout, params, initial = inputs
        hooks = hooked(params, initial)
        triton_nats = dict.fromkeys(nat for _, ml, _, nat, _ in arms if ml != "portable")
        triton_residuals = {
            nat: attention_triton.forward(query, key, value, spans, hooks, residuals=template.Kept.SPLIT,
                                          natural=nat, interpret=not ON_GPU)[1:]
            for nat in triton_nats
        }
        found = {key_name: at(*pair, ml, nat, acc, spans, hooks, triton_residuals.get(nat),
                              query, key, value, dout, params)
                 for key_name, (pair, ml, _, nat, acc) in zip(arm_keys, arms, strict=True)}
        if forward_configs:
            for key_name, cfg in zip(fwd_keys, forward_configs, strict=True):
                with tuning.pinned({attention_triton.TritonForward: cfg}):
                    found[key_name] = attention_triton.forward(query, key, value, spans, hooks,
                                                               natural=natural, interpret=not ON_GPU)
        return found

    def make_spans():
        return template.spans(queries, keys, ROWS, **arguments(case))

    def xla(query, key, value, dout, params, initial):
        spans = make_spans()

        def attend(query, key, value, params, initial):
            return template.reference(query, key, value, spans, hooked(params, initial))

        out, pull = jax.vjp(attend, query, key, value, params, initial)
        dq, dk, dv, dparams, dinitial = pull(dout.astype(query.dtype))
        found = dict.fromkeys(arm_keys, (dq, dk, dv, floating(dparams, params), dinitial))
        if forward_configs:
            found.update(dict.fromkeys(fwd_keys, out))
        return found

    def hook_reference(query, key, value, dout, params, initial):
        spans = make_spans()
        _, pull = jax.vjp(lambda p, init: template.reference(query, key, value, spans, hooked(p, init)),
                          params, initial)
        dparams, dinitial = pull(dout.astype(query.dtype))
        return floating(dparams, params), dinitial

    terms_one = gradient_terms(make_spans, hooked, names, jax.jit(hook_reference),
                               include_forward=bool(forward_configs))

    def terms(*inputs):
        assert terms_one is not None
        got = terms_one(*inputs)
        bwd = got[1:] if forward_configs else got
        found = dict.fromkeys(arm_keys, bwd)
        if forward_configs:
            found.update(dict.fromkeys(fwd_keys, got[0]))
        return found

    form_desc = f"forms {list(form_map)}" if forms is not None else f"natural {natural} accurate {accurate}"
    assert_as_exact(jax.jit(ours), jax.jit(xla), draw,
                    f"{mainloop} backward {case} {names} {jnp.dtype(dtype).name} {list(configs)} "
                    f"{width}/{value_width} {form_desc}",
                    seeds=BACKWARD_SEEDS.get((names, jnp.dtype(dtype).name), SEEDS),
                    terms=None if terms_one is None else terms)


BACKWARD_FORMS = ("full", "causal-window", "documents", "cross-causal-lengths-starts", "two-sided-window")


TEMPLATE_FORMS = {"default": {}, "accurate": {"natural": True, "accurate": True}}
"""The template's two forms an ordinary draw holds to check 1: the default (the base-2 fold and the
backward's fast form) and the accurate one (natural logits and the backward's accurate form)."""


def test_a_wide_parameter_computes_as_its_fp32_value_and_its_gradient_returns_wide():
    """Under x64, a float64 ALiBi slope reaches the kernels as its fp32 value, which they compute in, and
    its gradient returns in float64, equal to the fp32 slope's."""
    case = CASES["causal-window"]
    queries, keys = geometry(case)
    score_mod, kinds, draw_hooks = score_hooks(("alibi",), queries, keys)

    def draw(seed: int):
        query, key, value = drawing(queries, keys, jnp.float32)(seed)
        dout = jax.random.normal(jax.random.key(seed + 5), query.shape, jnp.float32)
        (slopes,), _ = draw_hooks(seed)
        return query, key, value, dout, slopes

    def run(query, key, value, dout, slopes, *, wide: bool):
        spans = template.spans(queries, keys, ROWS, **arguments(case))
        slope = slopes.astype(jnp.float64) if wide else slopes
        with tuning.pinned({attention_triton.TritonBackward: joint(PINNED[0])}):
            grads = attention_triton.backward(query, key, value, spans,
                                              template.Hooks(score=Hook(score_mod, (Side(slope, kinds[0]),))),
                                              dout, interpret=not ON_GPU)
        return grads.score_params[0], grads.query

    def ours(query, key, value, dout, slopes):
        wide_slope, wide_dq = run(query, key, value, dout, slopes, wide=True)
        f32_slope, f32_dq = run(query, key, value, dout, slopes, wide=False)
        return wide_slope, wide_dq, f32_slope, f32_dq

    def theirs(query, key, value, dout, slopes):
        spans = template.spans(queries, keys, ROWS, **arguments(case))
        def attend(q, sl):
            return template.reference(q, key, value, spans,
                                      template.Hooks(score=Hook(score_mod, (Side(sl, kinds[0]),))))
        _, pull = jax.vjp(attend, query, slopes)
        dq, dsl = pull(dout)
        return dsl, dq, dsl, dq

    def held(got, _):
        wide_slope, wide_dq, f32_slope, f32_dq = got
        assert wide_slope.dtype == jnp.float64
        np.testing.assert_array_equal(np.asarray(wide_slope, np.float32), np.asarray(f32_slope))
        np.testing.assert_array_equal(np.asarray(wide_dq), np.asarray(f32_dq))

    with jax.enable_x64(new_val=True):
        assert_as_exact(jax.jit(ours), jax.jit(theirs), draw, "wide alibi parameter", seeds=8, held=held)


def bucketed(s, q_pos, k_pos, bucket):
    """A score hook of an int32 key parameter: a key's bucket, its low bit a bias."""
    del q_pos, k_pos
    return s + (bucket & 1).astype(s.dtype)


def test_an_integer_parameter_keys_and_runs():
    """A hook reading an int32 key parameter (a bucket's low bit) keys its launches at that dtype and
    runs, forward and backward, on par with the reference arithmetic from float64."""
    case = CASES["causal-window"]
    queries, keys = geometry(case)
    draw_qkv = drawing(queries, keys, jnp.float32)

    def draw(seed):
        query, key, value = draw_qkv(seed)
        return query, key, value, jax.random.normal(jax.random.key(seed + 1000), query.shape, jnp.float32)

    pins = {attention_triton.TritonForward: PINNED[1],
            attention_triton.TritonBackward: joint(PINNED[0])}

    def setup():
        spans = template.spans(queries, keys, ROWS, **arguments(case))
        buckets = jnp.broadcast_to(jnp.arange(keys, dtype=jnp.int32), (ROWS, 4, keys))
        return spans, template.Hooks(score=Hook(bucketed, (Side(buckets, template.Kind.KEY),)))

    def ours(query, key, value, dout):
        spans, hooks = setup()
        with tuning.pinned(pins):
            out = attention_triton.forward(query, key, value, spans, hooks, interpret=not ON_GPU)
            grads = attention_triton.backward(query, key, value, spans, hooks, dout, interpret=not ON_GPU)
        return out, grads.query, grads.key, grads.value

    def xla(query, key, value, dout):
        spans, hooks = setup()
        out, pull = jax.vjp(lambda q, k, v: template.reference(q, k, v, spans, hooks), query, key, value)
        return out, *pull(dout)

    assert_as_exact(jax.jit(ours), jax.jit(xla), draw, "triton integer parameter", seeds=SEEDS)


@pytest.mark.parametrize("beside", ["alone", "nan head"])
def test_a_triton_walk_over_values_near_fp32s_largest_walks_scaled_on_par(beside):
    """A bf16 Triton forward over two 64-key halves, the second's logits 14 nats past the first's: the first
    64 keys hold values of 2^123 to 2^124 (unscaled sum >= 64 * 2^123 = 2^129 overflows fp32 before the
    rise), while the last 64 hold 2^118 to 2^119 so the reference's globally weighted sum stays finite
    (row 8842). Beside a second head one of whose values is NaN (`nan head`), the first head's still is: the
    host's bound takes finite magnitudes alone, so a NaN in another head never leaves the first head unscaled
    and infinite."""
    pins = {attention_triton.TritonForward: PINNED[1]}
    heads = 1 if beside == "alone" else 2

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        query = jax.random.uniform(streams[0], (1, 128, heads, 64), jnp.float32, -1 / 64, 1 / 64)
        key = jax.random.uniform(streams[1], (1, 128, heads, 64), jnp.float32, -1 / 64, 1 / 64)
        # The logits natural at the call's scale of 1/8: the second tile's 14 above the first's.
        query = query.at[..., 0].set(8).astype(jnp.bfloat16)
        key = key.at[..., 0].set(0).at[:, 64:, :, 0].set(14).astype(jnp.bfloat16)
        scale = jnp.concatenate([jnp.full((64,), 2.0 ** 123),
                                 jnp.full((64,), 2.0 ** 118)])[None, :, None, None]
        value = scale * jax.random.uniform(streams[2], (1, 128, heads, 64), jnp.float32, 1, 2)
        if heads > 1:
            value = value.at[0, 5, 1, 3].set(jnp.nan)
        return query, key, value.astype(jnp.bfloat16)

    def ours(query, key, value):
        spans = template.spans(128, 128, 1)
        with tuning.pinned(pins):
            return attention_triton.forward(query, key, value, spans, None, interpret=not ON_GPU)[:, :, :1]

    def xla(query, key, value):
        return template.reference(query, key, value, template.spans(128, 128, 1))[:, :, :1]

    assert_as_exact(jax.jit(ours), jax.jit(xla), draw, f"triton walk's bound, {beside}", seeds=SEEDS)


def test_an_output_hook_of_the_call_s_own_width_keys_and_runs():
    """An output hook scaling each of the call's 32 value features by its own factor keys its launch at
    that width and runs on par with the reference arithmetic from float64."""
    case = CASES["causal-window"]
    queries, keys = geometry(case)

    def output_mod(o):
        return o * jnp.arange(32, dtype=o.dtype)

    hooks = template.Hooks(output=Hook(output_mod))
    pins = {attention_triton.TritonForward: PINNED[1]}

    def ours(query, key, value):
        spans = template.spans(queries, keys, ROWS, **arguments(case))
        with tuning.pinned(pins):
            return attention_triton.forward(query, key, value, spans, hooks, interpret=not ON_GPU)

    def xla(query, key, value):
        spans = template.spans(queries, keys, ROWS, **arguments(case))
        return template.reference(query, key, value, spans, hooks)

    assert_as_exact(jax.jit(ours), jax.jit(xla), drawing(queries, keys, jnp.float32), "triton output width",
                    seeds=SEEDS)


def _check_zero_qkv_dv(draw, label: str, *, tokens: int, chunk: int | None = None,
                       interpret: bool = not ON_GPU) -> None:
    """Check Triton backward's `dV` over equal zero Q/K/V against `template.reference`, interpreted or not."""
    def ours(zeros, dout):
        spans = template.spans(tokens, tokens, 1, chunk=chunk)
        with tuning.pinned({attention_triton.TritonBackward: joint(PINNED[0])}):
            return attention_triton.backward(zeros, zeros, zeros, spans, None, dout, scale=1.0,
                                             interpret=interpret).value

    def theirs(zeros, dout):
        spans = template.spans(tokens, tokens, 1, chunk=chunk)
        _, pull = jax.vjp(lambda value: template.reference(zeros, zeros, value, spans, scale=1.0), zeros)
        return pull(dout)[0]

    assert_as_exact(jax.jit(ours), jax.jit(theirs), draw, label, seeds=8)


@pytest.mark.parametrize("interpret", [
    pytest.param(True, marks=pytest.mark.cpu(reason="interpreted on the CPU lane"), id="interpreted"),
    pytest.param(False, marks=pytest.mark.gpu(reason="native on a GPU"), id="native")])
def test_many_fp16_cotangents_too_small_once_normalized_still_sum_into_dv(interpret):
    """fp16, 32 queries over 32 equal keys, every output cotangent 2^-24: each query's share 2^-29 of
    every value is below fp16's least subnormal, yet their 32 sum to dV = 2^-24, as the reference's
    derivative gives; interpreted on the CPU lane and natively on a GPU (its fp16 arithmetic the device's)."""
    def draw(_seed: int):
        return np.zeros((1, 32, 1, 1), np.float16), np.full((1, 32, 1, 1), 2.0 ** -24, np.float16)

    _check_zero_qkv_dv(draw, "many small fp16 cotangents", tokens=32, interpret=interpret)

@pytest.mark.parametrize("dtype", attention_triton.DTYPES, ids=DTYPE_IDS)
def test_cotangents_that_cancel_across_a_key_cancel_within_the_sums_bound(dtype):
    """Three queries over three equal keys, cotangents 1, 2 and -3: each key's gradient is the queries'
    equal shares of them, which cancel in float64. A cancellation's zero is no structure: each
    implementation's gradient is its sums' rounding, so Dew's and the reference's are each within the
    fp32 reduction bound of the shares' magnitudes (`assert_fp32_reduction_bound`), and cotangents drawn to
    cancel the same way hold check 1. The bound's derivation: every weight is the one fp32 value 1/3
    rounded, a common factor of a sum that cancels exactly, so its rounding moves nothing; what remains is
    a length-3 dot product's rounding, within gamma_3 of its products' magnitudes with each product's own
    rounding included (Higham, Accuracy and Stability, 3.1), which the bound takes twice."""
    def ours(value, dout):
        spans = template.spans(3, 3, 1)
        zeros = jnp.zeros((1, 3, 1, 1), value.dtype)
        with tuning.pinned({attention_triton.TritonBackward: joint(PINNED[0])}):
            return attention_triton.backward(zeros, zeros, value, spans, None, dout, scale=1.0,
                                             interpret=not ON_GPU).value

    def theirs(value, dout):
        def attend(value):
            spans = template.spans(3, 3, 1)
            zeros = jnp.zeros((1, 3, 1, 1), value.dtype)
            return template.reference(zeros, zeros, value, spans, scale=1.0)

        return jax.vjp(attend, value)[1](dout)[0]

    def draw(seed: int):
        # Two cotangents drawn a channel, the third their negated sum: equal keys share them alike.
        drawn = jax.random.normal(jax.random.key(seed), (1, 2, 1, 8), jnp.float32)
        cancelling = jnp.concatenate([drawn, -drawn.sum(axis=1, keepdims=True)], axis=1).astype(dtype)
        return jnp.zeros((1, 3, 1, 8), dtype), cancelling

    assert_as_exact(jax.jit(ours), jax.jit(theirs), draw, f"cancelling cotangents {jnp.dtype(dtype).name}",
                    seeds=8)
    import tier_wire
    if tier_wire.preparing():
        return

    zeros = jnp.zeros((1, 3, 1, 1), dtype)
    dout = jnp.asarray([1.0, 2.0, -3.0], dtype).reshape(1, 3, 1, 1)
    shares = np.full((1, 3, 1, 1), np.abs(np.asarray(dout, np.float64)).sum() / 3)
    for found in (ours(zeros, dout), theirs(zeros, dout)):
        assert_fp32_reduction_bound(np.zeros((1, 3, 1, 1)), np.asarray(found, np.float64), shares, terms=3)


def test_an_fp32_weight_that_normalizing_would_lose_still_reaches_dv():
    """fp32, one query over one key beside a resumed state of denominator 2^25 and maximum 87: the key's
    weight exp(-87) / 2^25 is below fp32's least subnormal, yet against a cotangent of 2^100 its gradient
    is a normal number, as the reference's derivative's is: kept apart from zero where the reference keeps
    it (the stability rule)."""
    def draw(_seed: int):
        return (np.zeros((1, 1, 1, 1), np.float32),
                np.full((1, 1, 1), 87.0, np.float32),
                np.full((1, 1, 1), 2.0 ** 25, np.float32),
                np.zeros((1, 1, 1, 1), np.float32),
                np.full((1, 1, 1, 1), 2.0 ** 100, np.float32))

    def ours(zeros, im, it, ia, dout):
        spans = template.spans(1, 1, 1)
        hooks = template.Hooks(initial=template.Initial(im, it, ia))
        with tuning.pinned({attention_triton.TritonBackward: joint(PINNED[0])}):
            return attention_triton.backward(zeros, zeros, zeros, spans, hooks, dout, scale=1.0,
                                             interpret=not ON_GPU).value

    def theirs(zeros, im, it, ia, dout):
        spans = template.spans(1, 1, 1)
        hooks = template.Hooks(initial=template.Initial(im, it, ia))
        _, pull = jax.vjp(lambda value: template.reference(zeros, zeros, value, spans, hooks, scale=1.0),
                          zeros)
        return pull(dout)[0]

    assert_as_exact(jax.jit(ours), jax.jit(theirs), draw, "fp32 weight below subnormal", seeds=8)


def test_a_small_fp16_cotangent_channel_beside_a_large_one_still_sums_into_dv():
    """fp16, 32 queries over 32 equal keys, cotangents 2 in one value channel and 2^-24 in the other:
    the small channel's 32 shares of 2^-29 still sum to 2^-24, as the reference's derivative gives."""
    def draw(_seed: int):
        dout = np.broadcast_to(np.asarray([2.0, 2.0 ** -24], np.float16), (1, 32, 1, 2)).copy()
        return np.zeros((1, 32, 1, 2), np.float16), dout

    _check_zero_qkv_dv(draw, "small fp16 cotangent channel", tokens=32)


def test_a_small_fp16_cotangent_beside_a_large_one_still_reaches_its_key():
    """fp16, two queries each seeing only its own key, cotangents 65504 and 2^-24: each key's gradient
    is its own query's, exactly, as the reference's derivative gives, the small beside the large."""
    def draw(_seed: int):
        dout = np.asarray([65504.0, 2.0 ** -24], np.float16).reshape(1, 2, 1, 1)
        return np.zeros((1, 2, 1, 1), np.float16), dout

    _check_zero_qkv_dv(draw, "small fp16 cotangent beside large", tokens=2, chunk=1)

def test_an_fp16_weight_too_small_once_normalized_still_reaches_dv():
    """fp16, one query over keys whose third weight is about 5.3e-8 before its denominator of 2 and
    2.7e-8 after it, which fp16's least subnormal (6e-8) holds only before: dV's third row takes it, as
    the reference's derivative does, kept apart from zero where the reference keeps it (the stability
    rule)."""
    def draw(_seed: int):
        return (np.ones((1, 1, 1, 1), np.float16),
                np.asarray([0.0, 0.0, -16.75], np.float16).reshape(1, 3, 1, 1),
                np.zeros((1, 3, 1, 1), np.float16),
                np.full((1, 1, 1, 1), 2.0, np.float16))

    def ours(query, key, value, dout):
        spans = template.spans(1, 3, 1)
        with tuning.pinned({attention_triton.TritonBackward: joint(PINNED[0])}):
            return attention_triton.backward(query, key, value, spans, None, dout, scale=1.0,
                                             interpret=not ON_GPU).value

    def theirs(query, key, value, dout):
        spans = template.spans(1, 3, 1)
        _, pull = jax.vjp(lambda v: template.reference(query, key, v, spans, scale=1.0), value)
        return pull(dout)[0]

    assert_as_exact(jax.jit(ours), jax.jit(theirs), draw, "fp16 weight below subnormal", seeds=8)

def test_the_backward_resumes_queries_that_read_no_key():
    """A resumed partial over causal keys that begin at row starts (the second row's first queries see
    no key and read only their state): every gradient on par, the initial maximum's 0 for those."""
    check_backward({"causal": True, "starts": True}, SCORE_HOOKS["resumed"], jnp.float32, PINNED[0])


@pytest.mark.parametrize("widths", [((32, 32), (48, 24)), ((80, 48), (192, 160))], ids=["narrow", "wide"])
def test_the_backward_is_on_par_at_head_widths_padded_to_powers_of_two(widths):
    """The backward from the narrowest heads to ones past 128 that ride in zero-padded, values narrower than
    keys, bf16, on the Pallas-Triton mainloop and the plain-JAX one sharing one reference per draw
    (kernel-templates.md §A row 23)."""
    for width, value_width in widths:
        check_backward_each(CASES["causal-window"], (), jnp.bfloat16, ((PINNED[0], None),), width=width,
                            value_width=value_width, mainloop=("triton", "portable"))


@pytest.mark.parametrize("case", IRREGULAR)
def test_the_backward_walks_many_key_tiles(case):
    """The irregular calls (`IRREGULAR`) at 32-key tiles, a softcap, sinks and ALiBi, fp32: the first
    pass's maximum and anchor move across key tiles. At `(97, 129)` it walks 4 irregular query tiles over 5
    irregular key tiles (full, diagonal, skipped, and 1-element remainder tiles), interpreted on a CPU
    across all 64 draws within the train CI wall budget (row 10133), and on a GPU too: an A100 tier's
    prepare compiling it at the full `IRREGULAR` shape stalled past its 6770 s deadline inside XLA's compile
    (rows 13581-13583)."""
    call = {**IRREGULAR[case], "shape": (97, 129)}
    check_backward(call, SCORE_HOOKS["softcap-sinks-alibi"], jnp.float32, PINNED[0])


STAGED_CALLS = {
    # name: (GPU, dtype, width, score hooks)
    "a100-bf16": ("sm80", jnp.bfloat16, 32, ()), "a100-bf16-128": ("sm80", jnp.bfloat16, 128, ()),
    "a100-fp32": ("sm80", jnp.float32, 64, ()), "a100-fp16": ("sm80", jnp.float16, 64, ()),
    "a100-softcap": ("sm80", jnp.bfloat16, 32, ("softcap",)),
    "a100-temperature": ("sm80", jnp.bfloat16, 32, ("temperature",)),
    "a100-key": ("sm80", jnp.bfloat16, 64, ("key",)), "a100-tile": ("sm80", jnp.bfloat16, 128, ("tile",)),
    "h100-bf16": ("sm90", jnp.bfloat16, 64, ()), "h100-fp32": ("sm90", jnp.float32, 128, ()),
    "h100-fp16": ("sm90", jnp.float16, 128, ()), "b200-bf16": ("sm100", jnp.bfloat16, 128, ()),
    "b200-alibi": ("sm100", jnp.bfloat16, 64, ("alibi",)),
    "b200-temperature": ("sm100", jnp.bfloat16, 64, ("temperature",)),
    "b200-fp32": ("sm100", jnp.float32, 64, ()), "rtx5090-bf16": ("sm120", jnp.bfloat16, 64, ())}
"""Calls of each GPU's staging forms (`_Staged`): mma.sync's and warpgroup MMA's, 16-bit and fp32, the
chained products' warps along the queries and the values, and the score parameters' kinds."""

STAGED_TILES = (attention_triton.Tiles(32, 32, 4, 2), attention_triton.Tiles(64, 64, 4, 2),
                attention_triton.Tiles(128, 64, 4, 2), attention_triton.Tiles(64, 128, 4, 3))
"""Tiles either side of each staging rule's turns: mma.sync's and warpgroup MMA's (64 rows), the chained
products' warps along the queries or the values, two stages and three."""


def _staged_launches(generation_name: str, dtype, width: int, hooks: tuple,
                     configs: tuple[attention_triton.Tiles, ...], *, step: bool,
                     natural: bool = False, earlier: dict | None = None
                     ) -> dict[tuple[str, object], tuple[int, attention_triton.Staging]]:
    """Each Triton launch of a causal call of 512 queries over 4 heads across all legal `configs` in one XLA
    compile (their forward, or with `step` their training forward and backward), compiled by XLA's CUDA
    backend for a compile-only device of `generation_name` on this CPU (tests/kernel_compile.py): the shared
    bytes each launch compiled with and its model's count at its traced config (`report.traced`), keyed by
    `(kernel, launch.config)`."""
    import tempfile

    import tokamax
    from fla_gdn_support import KernelCase
    from kernel_compile import _compiled

    from dew.nn.kernels.templates import report

    assert configs
    score_mod, kinds, draw, shape, _, score_kinds, target, arrays, _ = _staged_setup(
        generation_name, dtype, width, hooks, configs[0], step=step)
    pairs = []
    for config in configs:
        _, _, _, _, backward, _, _, _, launches = _staged_setup(
            generation_name, dtype, width, hooks, config, step=step)
        assert all(op.takes(tokamax.BoundArguments(op, arrays), tiles, target) for op, tiles in launches)
        pairs.append((config, backward))
    spans = template.spans(shape.shape[1], shape.shape[1], 1, causal=True)
    params, initial = jax.eval_shape(lambda: draw(0))

    def hooked(params, initial):
        return template.Hooks(score=Hook(score_mod, tuple(map(Side, params, kinds))), initial=initial)

    if step:
        def call(query, key, value, dout, params, initial):
            h = hooked(params, initial)
            results = []
            # Skip standalone certification on unpinned scaled-op fallbacks; lowered.compile() judges them.
            with report.certifying(None):
                for config, backward in pairs:
                    pins = {attention_triton.TritonForward: config, attention_triton.TritonBackward: backward}
                    with tuning.pinned(pins):
                        out, *residuals = attention_triton.forward(query, key, value, spans, h,
                                                                   residuals=True, natural=natural)
                        grads = attention_triton.backward(query, key, value, spans, h, dout,
                                                          residuals=tuple(residuals), natural=natural)
                    results.append((out, grads.query, grads.key, grads.value))
            return tuple(results)

        operands = (shape,) * 4 + (params, initial)
    else:
        def call(query, key, value, params, initial):
            h = hooked(params, initial)
            results = []
            with report.certifying(None):
                for config, backward in pairs:
                    pins = {attention_triton.TritonForward: config, attention_triton.TritonBackward: backward}
                    with tuning.pinned(pins):
                        results.append(attention_triton.forward(query, key, value, spans, h, natural=natural))
            return tuple(results)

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
    # Every legal config's expected launches are present in the compiled executable.
    for config, backward in pairs:
        seen_fwd = {name for name, cfg in staged if name.startswith("attention_forward") and cfg == config}
        assert seen_fwd, (config, sorted(staged))
        if step:
            for bwd_name in ("attention_dq", "attention_dkv"):
                assert (bwd_name, backward) in staged, (bwd_name, backward, sorted(staged))
    return staged


def _staged_setup(generation_name: str, dtype, width: int, hooks: tuple, config: attention_triton.Tiles,
                  *, step: bool):
    """Shared bound arguments, target, tiles and launches for `_staged_launches` and `_staged_takes`."""
    queries, heads = 512, 4
    score_mod, kinds, draw = score_hooks(hooks, queries, queries, width, rows=1, heads=heads)
    shape = jax.ShapeDtypeStruct((1, queries, heads, width), dtype)
    backward = attention_triton.BackwardTiles(config.block_q, config.block_k, config.warps, config.stages,
                                              config.warps, config.stages)
    score_kinds = tuple(kinds)
    target = targets.TARGETS[generation_name]
    arrays = {"query": shape, "value": shape, "query_ids": None,
              "residuals": template.Kept.SPLIT if step else template.Kept.NONE}
    launches = [(attention_triton.TritonForward(score_kinds=score_kinds), config)]
    if step:
        launches.append((attention_triton.TritonBackward(score_kinds=score_kinds), backward))
    return score_mod, kinds, draw, shape, backward, score_kinds, target, arrays, launches


def _staged_takes(generation_name: str, dtype, width: int, hooks: tuple, config: attention_triton.Tiles,
                  *, step: bool) -> bool:
    """Whether `config` is legal for `_staged_launches`' forward (and backward when `step`) on
    `generation_name`, reusing `op.takes`."""
    import tokamax

    _, _, _, _, _, _, target, arrays, launches = _staged_setup(
        generation_name, dtype, width, hooks, config, step=step)
    return all(op.takes(tokamax.BoundArguments(op, arrays), tiles, target) for op, tiles in launches)


_STAGED_BATCHES = [
    ("sm80-plain", ("a100-bf16", "a100-bf16-128", "a100-fp32", "a100-fp16")),
    ("sm80-hooks", ("a100-softcap", "a100-temperature", "a100-key", "a100-tile")),
    ("sm90", ("h100-bf16", "h100-fp32", "h100-fp16")),
    ("sm100", ("b200-bf16", "b200-alibi", "b200-temperature", "b200-fp32")),
    ("sm120", ("rtx5090-bf16",)),
]


_FOLDED_STAGED = frozenset({"a100-bf16", "h100-bf16", "b200-bf16", "rtx5090-bf16"})
"""One representative call per GPU generation compiled with `natural=False` (folded plus natural rewalk);
the remaining calls compile with `natural=True`, checking every unscaled, scaled and backward staging rule
without duplicating identical natural-rewalk Triton compilations."""


@COMPILES_ON_CPU
@pytest.mark.parametrize("names", [names for _, names in _STAGED_BATCHES],
                         ids=[label for label, _ in _STAGED_BATCHES])
def test_a_triton_launchs_shared_memory_is_what_triton_allocates(names):
    """Each Triton launch of a call (both inference forward and training step), compiled by XLA's CUDA backend
    for a compile-only GPU on this CPU at tiles either side of each staging rule's turns: the shared memory
    its model counts (`Staging`: `TritonForward.staging`, `_dq_staging`, `_dkv_staging`) is the bytes Triton
    launched it with, where Triton's rules determine them, and at or above them where it counts a tile whole
    that Triton's allocator overlaps by liveness. An undercount once derived an A100's fp32 training forward
    Triton refused (180224 bytes asked of 166912, where 131072 were counted)."""
    earlier: dict = {}
    for name in names:
        generation_name, dtype, width, hooks = STAGED_CALLS[name]
        natural = name not in _FOLDED_STAGED
        for step in (False, True):
            legal = tuple(tile for tile in STAGED_TILES
                          if _staged_takes(generation_name, dtype, width, hooks, tile, step=step))
            if not legal:
                wide_warps = attention_triton.Tiles(
                    STAGED_TILES[0].block_q, STAGED_TILES[0].block_k, 2 * STAGED_TILES[0].warps,
                    STAGED_TILES[0].stages)
                if _staged_takes(generation_name, dtype, width, hooks, wide_warps, step=step):
                    legal = (wide_warps,)
            assert legal, (generation_name, dtype, width, hooks, step)
            staged = _staged_launches(generation_name, dtype, width, hooks, legal, step=step,
                                      natural=natural, earlier=earlier)
            assert staged, (generation_name, legal, step)
            for (kernel, config), (launched, staging) in staged.items():
                if staging.whole:
                    assert staging.bytes >= launched, (name, kernel, config, staging, launched)
                else:
                    assert staging.bytes == launched, (name, kernel, config, staging, launched)


def _trained(spans: template.KeySpans):
    """A training step's backward over `spans` on this mainloop, its forward's residuals its own."""
    def backward(query, key, value, dout):
        grads = attention_triton.backward(query, key, value, spans, None, dout, natural=True)
        return grads.query, grads.key, grads.value
    return backward


@COMPILES_ON_CPU
@pytest.mark.parametrize("generation_name", ["sm120", "sm86"])
def test_the_derived_launches_compile_within_a_99_kb_block(generation_name):
    """The forward and a training step's backward (its forward kept) at the tiles they derive on a GPU of a
    99 KB block (an RTX PRO 6000's, an A10's), causal, bf16, widths 64, 128 and 256, compiled by XLA's CUDA
    backend for a compile-only device of it on this CPU (tests/kernel_compile.py): every Triton launch within
    the block."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_kernels, failures

    spans = template.spans(512, 512, 1, causal=True)
    trained = _trained(spans)

    def step(query, key, value, dout):
        infer = attention_triton.forward(query, key, value, spans, None, natural=True)
        return infer, *trained(query, key, value, dout)

    cases = []
    for width in (64, 128, 256):
        shape = jax.ShapeDtypeStruct((1, 512, 2, width), jnp.bfloat16)
        cases.append(KernelCase(f"step-{width}", lambda shape=shape: (step, (shape,) * 4)))
    found = compile_kernels(cases, generation_name)
    assert len(found) == 3
    assert not failures(found), "\n".join(failures(found))


@COMPILES_ON_CPU
def test_a_triton_launch_asking_past_its_block_steps_down_before_its_program_compiles():
    """A forward at width 256 derived for an RTX PRO 6000 (sm120) said to hold an A100's block, certified
    and compiled for the GPU's own (a compile-only device on this CPU): each Triton launch XLA refuses
    compiled alone, for asking more shared memory than the GPU's 99 KB block, is refused at the bytes it
    asked (`Binary.blocked`) as its trace certifies it, and its derivation takes its next config, so the
    program compiles at its first compile, every kernel within the block (row 3584: a whole-program refusal
    does not identify the offending kernel)."""
    import dataclasses

    import kernel_compile
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.templates import compiling, report

    limit = targets.TARGETS["sm120"].shared_limit
    said = dataclasses.replace(targets.TARGETS["sm120"],
                               shared_limit=targets.TARGETS["sm80"].shared_limit)
    spans = template.spans(512, 512, 1, causal=True)
    mesh = kernel_compile._device("sm120")
    shape = jax.ShapeDtypeStruct((1, 512, 2, 256), jnp.bfloat16,
                                 sharding=NamedSharding(mesh, PartitionSpec()))

    def forward(query, key, value):
        return attention_triton.forward(query, key, value, spans, None, natural=True)

    with report.refusals():
        with (report.certifying(compile_only_gpus("sm120")[0]), generation.assumed(said),
              jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, "sm120"))):
            lowered = jax.jit(forward).trace(*[shape] * 3).lower()
        compiled = compiling.xla_compiled(lowered, None)
        misses = [miss for miss in report.misses() if miss.shared is not None]
        refused = {config for _, config, _ in report.refused_launches()}
    assert misses and all(miss.stepped and miss.shared > limit for miss in misses), misses
    assert {miss.config for miss in misses} <= refused, (misses, refused)
    shared = [binary.shared for binary in assembled.binaries(compiled) if binary.shared is not None]
    assert shared and max(shared) <= limit, shared


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm80", "sm90"])
def test_a_hook_through_a_custom_vjp_lowers_and_compiles_on_tritons_compiler(target):
    """The softcap through a `jax.custom_vjp`, whose forward rule calls the hook itself as JAX's
    documented pattern does, as the score hook of the forward (the output hook too) and the backward,
    lowered as on the GPU and compiled by XLA's CUDA backend for a compile-only device on this CPU
    (tests/kernel_compile.py): no Pallas Triton lowering takes a custom-derivative call, which the
    interpreted suite never lowers, so a hook's call must reach the kernels as its primal."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_kernels, failures

    spans = template.spans(256, 256, 1, causal=True)
    score = template.Hooks(score=Hook(lambda s, q_pos, k_pos: custom_softcap(s)))
    hooks = template.Hooks(score=score.score, output=Hook(custom_softcap))
    shape = jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.float32)
    pins = {attention_triton.TritonForward: PINNED[0], attention_triton.TritonBackward: joint(PINNED[0])}

    def step(query, key, value, dout):
        with tuning.pinned(pins):
            out, *residuals = attention_triton.forward(query, key, value, spans, hooks, residuals=True)
            grads = attention_triton.backward(query, key, value, spans, score, dout,
                                              residuals=tuple(residuals))
        return out, grads.query, grads.key, grads.value

    found = compile_kernels([KernelCase("step", lambda: (step, (shape,) * 4))], target)
    assert len(found) == 1
    assert not failures(found), "\n".join(failures(found))
    assert all(record["shared"] > 0 for record in found), found


@pytest.mark.gpu(reason="runs a Pallas Triton kernel's arithmetic on this GPU")
@pytest.mark.compiles_at_run(reason="runs a Pallas Triton kernel's arithmetic, judged bit for bit, "
                                   "no check-1 site")
@pytest.mark.generations("sm80", "sm90", "sm100")
def test_tritons_compiler_rounds_a_product_and_the_sum_it_feeds_apart():
    """A Pallas Triton kernel's product and the sum it feeds, alone (`a * b + c`) and inside a compensated
    sum's TwoSum (`precision.two_sum`, as the online softmax's merge recovers its error), run on this GPU,
    each operation rounding on its own: where `a * b` is exact only past fp32 and `c` cancels its rounded
    value, the sum is zero and the TwoSum's error term is zero. A multiply and an add contracted into one
    fused multiply-add would keep the product's dropped bits, `2^-24`, and the merge's recovery would read
    the product's rounding error as the sum's. (On an H100 compile, Triton's `a * b + c` assembles to FMUL
    and FADD, no FFMA: XLA compiles a Triton call with no floating-point contraction.)"""
    from jax.experimental.pallas import triton as plt

    from dew.nn import precision
    from dew.nn.kernels import launches

    def alone(a_ref, b_ref, c_ref, s_ref, e_ref):
        s_ref[...] = a_ref[...] * b_ref[...] + c_ref[...]
        e_ref[...] = jnp.zeros_like(c_ref[...])

    def two_sum(a_ref, b_ref, c_ref, s_ref, e_ref):
        s_ref[...], e_ref[...] = precision.two_sum(a_ref[...] * b_ref[...], c_ref[...])

    # (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24, its last bit half an fp32 ulp: rounded, 1 + 2^-11, which c cancels.
    a = np.full((256,), 1 + 2.0**-12, np.float32)
    c = -(a * a)
    vector = jax.ShapeDtypeStruct(a.shape, jnp.float32)
    for kernel in (alone, two_sum):
        total, error = launches.pallas_call(
            kernel, name=kernel.__name__, out_shape=(vector, vector),
            compiler_params=plt.CompilerParams(num_warps=4, num_stages=1))(a, a, c)
        np.testing.assert_array_equal(np.asarray(total), np.zeros_like(a), err_msg=kernel.__name__)
        np.testing.assert_array_equal(np.asarray(error), np.zeros_like(a), err_msg=kernel.__name__)


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm80", "sm90"])
def test_a_calls_runs_lower_and_compile_on_tritons_compiler(target):
    """A call's runs (`test_attention_template.RUN_CASES`' decision row's), fp32, its forward with residuals
    and its backward, lowered as on the GPU and compiled by XLA's CUDA backend for a compile-only device on
    this CPU (tests/kernel_compile.py): the interpreted suite lowers none, and each run's starts and ends
    load from their own column (`_intervals`), as no Pallas Triton lowering slices a loaded value (row
    4862)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_kernels, failures

    queries, keys = core_geometry(RUN_CASES["runs"])
    spans = template.spans(queries, keys, ROWS, **arguments(RUN_CASES["runs"]))
    query = jax.ShapeDtypeStruct((ROWS, queries, 2, 32), jnp.float32)
    key = jax.ShapeDtypeStruct((ROWS, keys, 1, 32), jnp.float32)
    pins = {attention_triton.TritonForward: PINNED[0], attention_triton.TritonBackward: joint(PINNED[0])}

    def step(query, key, value, dout):
        with tuning.pinned(pins):
            out, *residuals = attention_triton.forward(query, key, value, spans, residuals=True)
            grads = attention_triton.backward(query, key, value, spans, None, dout,
                                              residuals=tuple(residuals))
        return out, grads.query, grads.key, grads.value

    found = compile_kernels([KernelCase("step", lambda: (step, (query, key, key, query)))], target)
    assert len(found) == 1
    assert not failures(found), "\n".join(failures(found))


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm80", "sm90"])
def test_the_accurate_form_lowers_and_compiles_on_tritons_compiler(target):
    """The accurate form (`natural`), raw (no initial state, `algebra.Forward.raw`) and from sinks: its
    forward with residuals (the plain launch that flags overflowing rows, the one that walks them again,
    the normalized pass) and its backward, lowered as on the GPU and compiled by XLA's CUDA backend for a
    compile-only device on this CPU (tests/kernel_compile.py): the interpreted suite lowers none of them,
    and the raw form's constant scale the algebra splits must reach no bitcast Pallas Triton cannot lower
    (`algebra.carried`, `precision.two_product`). In both 16-bit dtypes, whose cotangent products take
    their own scaled forms (`algebra.cotangent_product`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_kernels, failures

    spans = template.spans(256, 256, 1, causal=True)
    pins = {attention_triton.TritonForward: PINNED[0], attention_triton.TritonBackward: joint(PINNED[0])}
    cases = []
    for dtype in (jnp.bfloat16, jnp.float16):
        for sinks in (False, True):
            initial = template.sinks(jnp.asarray([0.5, -1.0], jnp.float32), 1, 256, 64) if sinks else None
            hooks = template.Hooks(initial=initial)
            shape = jax.ShapeDtypeStruct((1, 256, 2, 64), dtype)
            tag = f"{jnp.dtype(dtype).name}-{'sinks' if sinks else 'raw'}"

            def step(query, key, value, dout, *, hooks=hooks):
                with tuning.pinned(pins):
                    out, *residuals = attention_triton.forward(query, key, value, spans, hooks,
                                                               residuals=True, natural=True)
                    grads = attention_triton.backward(query, key, value, spans, hooks, dout,
                                                      residuals=tuple(residuals), natural=True)
                return out, grads.query, grads.key, grads.value

            cases.append(KernelCase(f"step-{tag}", lambda step=step, shape=shape: (step, (shape,) * 4)))
    found = compile_kernels(cases, target)
    assert len(found) == len(cases)
    assert not failures(found), "\n".join(failures(found))


@COMPILES_ON_CPU
def test_an_fp32_training_step_at_its_own_configs_compiles_within_an_a100s_block():
    """An fp32 call's forward and backward at widths 64 and 128 at the configs the launches take themselves
    (no pin), compiled by XLA's CUDA backend for a compile-only A100 on this CPU (tests/kernel_compile.py),
    within the 166912 bytes a block holds: fp32 operands stage more than 16-bit ones in Triton's backward
    (CELLS-a100's template arm asked 182272 at 128-wide heads), which its model must count, or the call fails
    to compile there."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_kernels, failures

    spans = template.spans(1024, 1024, 1, causal=True)

    def step(query, key, value, dout):
        out, *residuals = attention_triton.forward(query, key, value, spans, residuals=True)
        grads = attention_triton.backward(query, key, value, spans, None, dout, residuals=tuple(residuals))
        return out, grads.query, grads.key, grads.value

    cases = []
    for width in (64, 128):
        query = jax.ShapeDtypeStruct((1, 1024, 8, width), jnp.float32)
        key = jax.ShapeDtypeStruct((1, 1024, 2, width), jnp.float32)
        cases.append(KernelCase(f"step-{width}", lambda ops=(query, key, key, query): (step, ops)))
    found = compile_kernels(cases, "sm80")
    assert not failures(found), "\n".join(failures(found))


@COMPILES_ON_CPU
def test_a_float32_call_compiles_spill_free_for_an_h100():
    """A 9B release's float32 attention (Qwen3.5-9B's 16 heads of 256 over 4 key-value heads, causal) as
    Decide's whole pass calls it, one row or packed rows of documents, and the same call at 512 wide, through
    the template's route at the configs it derives (no pin), compiled by XLA for a compile-only H100 on this
    CPU: every kernel the executable carries spills nothing, as a GPU's compile refuses a spilling launch
    (`report.compiled`), the call held by the Pallas-Triton forward's tiles at eight warps or, none holding,
    by the plain-JAX mainloop the route then takes (`attention_route._mainloop`). Its four-warp tiles each
    spilled, the scaled walk 176 to 1,144 bytes, and the call ended Exhausted (row 6507)."""
    import tempfile

    from fla_gdn_support import KernelCase
    from kernel_compile import _compiled

    from dew.nn.attention import scaled_dot_product_attention

    for width, packed in ((256, False), (256, True), (512, False)):
        queries = 2048 if packed else 512
        query = jax.ShapeDtypeStruct((1, queries, 16, width), jnp.float32)
        key = jax.ShapeDtypeStruct((1, queries, 4, width), jnp.float32)
        documents = jnp.repeat(jnp.arange(4, dtype=jnp.int32), queries // 4)[None] if packed else None

        def forward(query, key, value, *, documents=documents):
            return scaled_dot_product_attention(query, key, value, causal=True, segment_ids=documents,
                                                implementation="template")

        record: dict = {}
        with tempfile.TemporaryDirectory(prefix="dew-fp32-") as directory:
            _compiled(KernelCase(f"forward-{width}-{'packed' if packed else 'row'}",
                                 lambda forward=forward, ops=(query, key, key): (forward, ops)),
                      "sm90", record, directory, decoded=False)
        assert "error" not in record and "shared" not in record, (width, packed, record)
        kernels = [binary["kernel"] for binary in record["binaries"]]
        assert all(kernel.startswith("attention_forward") for kernel in kernels), (width, packed, kernels)
        assert kernels or record["thunks"], (width, packed, record)
        spilled = [(binary["kernel"], binary["registers"], binary["frame"]) for binary in record["binaries"]
                   if binary["frame"]]
        assert not spilled, (width, packed, spilled)


@COMPILES_ON_CPU
def test_a_forward_at_its_own_config_compiles_within_an_a100s_block():
    """A bf16 call's forward 128 wide, its plain walk, the training walk that keeps its output for D and the
    one of split sums (whose anchor value row holds 128 more registers a thread), each at the config the
    launch derives itself (no pin), compiled by XLA's CUDA backend for a compile-only A100 on this CPU
    (tests/kernel_compile.py): within the block, spilling nothing."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_kernels, failures

    spans = template.spans(1024, 1024, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, 1024, 4, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, 1024, 2, 128), jnp.bfloat16)
    def forward_all(query, key, value):
        return tuple(attention_triton.forward(query, key, value, spans, residuals=kept)
                     for kept in (template.Kept.NONE, template.Kept.OUTPUT, template.Kept.SPLIT))

    found = compile_kernels([KernelCase("forward-all", lambda: (forward_all, (query, key, key)))], "sm80")
    assert not failures(found), "\n".join(failures(found))


@pytest.mark.gpu(reason="runs a Pallas Triton kernel's arithmetic on this GPU")
def test_triton_kernel_dot_keeps_ieee_fp32_range_in_native_launch():
    """Rows 11854, 5473: inside a native Pallas Triton GPU launch, `template.kernel_dot` on fp32 operands
    above `bfloat16.max` (`3.40e38 > 3.3895e38`) keeps IEEE fp32 range and exact product (`1.70e38`),
    whereas `BF16_BF16_F32_X6` overflows to `inf`."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    def body(a_ref, b_ref, out_ref):
        out_ref[...] = template.kernel_dot(a_ref[...], b_ref[...], interpret=False)

    def ours(a, b):
        return pl.pallas_call(
            body, out_shape=jax.ShapeDtypeStruct((16, 16), jnp.float32),
            compiler_params=pltriton.CompilerParams())(a, b)

    def draw(_seed: int):
        # Host values (a GPU tier part's prepare computes nothing on its compile-only device, row 12511).
        return (np.full((16, 16), np.float32(3.40e38), np.float32),
                np.eye(16, dtype=np.float32) * np.float32(0.5))

    # The one draw at check 1's fewest seeds: a draw that reads no seed is judged at them alike, where one
    # seed was refused as inconclusive (row 12670).
    assert_as_exact(jax.jit(ours), jax.jit(jnp.matmul), draw,
                    "triton kernel_dot keeps IEEE fp32 range above bfloat16.max", seeds=FEWEST_SEEDS)


@pytest.mark.compiles_at_run(reason="a template's certification compiles its configs as the call traces, "
                                   "no check-1 site")
def test_common_triton_forward_lowering_isolates_scaled_op():
    """Row 11648: certifying the common `TritonForward` (`lowering(ba, config)`) traces only its own
    unscaled kernel(s), never compiling `rare()`'s separate `scaled=True` op inside the common op's
    certification."""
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
        traced = jax.make_jaxpr(fn)(*specs).jaxpr
        names = [eq.params.get("name", "") for eq in programs.equations(traced) if programs.opaque(eq)]
        assert names and all("scaled" not in name for name in names), names
        assert any("attention_forward" in name for name in names), names
        # The walk certification captures (`certified_walk`) is the common walk alone; the run keeps `rare()`.
        walk = op.certified_walk(ba, cfg)
        assert walk is not None
        arrays, fill = programs.holes((ba.args, ba.kwargs), lambda leaf: isinstance(leaf, jax.Array))
        cap_jaxpr = jax.make_jaxpr(lambda *values: walk(*fill(values)))(*arrays).jaxpr
        cap_names = [eq.params.get("name", "") for eq in programs.equations(cap_jaxpr) if programs.opaque(eq)]
        assert cap_names and all("scaled" not in name for name in cap_names), cap_names
        with tuning.pinned({attention_triton.TritonForward: cfg}):
            runtime_jaxpr = jax.make_jaxpr(
                lambda *xs: op(*xs, residuals=template.Kept.NONE, interpret=False))(*args).jaxpr
        runtime_names = [eq.params.get("name", "") for eq in programs.equations(runtime_jaxpr)
                         if programs.opaque(eq)]
        assert any("scaled" in name for name in runtime_names), runtime_names


@pytest.mark.compiles_at_run(reason="runs the Triton forward on its GPU, judged bit for bit, no check-1 site")
@pytest.mark.parametrize("interpret", [
    pytest.param(True, marks=pytest.mark.cpu(reason="interpreted on the CPU lane"), id="interpreted"),
    pytest.param(False, marks=pytest.mark.gpu(reason="native on a GPU"), id="native")])
def test_triton_forward_settles_interior_and_overflow_midpoints(interpret):
    """`attention_triton.forward` retains full single-rounding (`narrowing_settled`) on 16-bit outputs,
    interpreted on the CPU lane and natively on a GPU (its BF16/FP16 conversions the device's own):
    settling both finite interior BF16 midpoints (`denom = 1 + 2^-23`, `acc = 1 + 3/256 + 2^-23` ->
    `1 + 1/128`, not double-rounded `1 + 2/128`) and BF16/FP16 overflow midpoints whose fp32 quotient lands
    on the midpoint while the exact quotient lies below it (`max`, not `inf`)."""
    spans = template.spans(1, 1, 1, lengths=jnp.zeros((1,), jnp.int32))
    bf16_mid = np.float32(float(jnp.finfo(jnp.bfloat16).max)
                          + float(jnp.finfo(jnp.bfloat16).eps) * 2.0 ** 126)
    fp16_mid = np.float32(float(jnp.finfo(jnp.float16).max)
                          + float(jnp.finfo(jnp.float16).eps) * 2.0 ** 14)
    # Choose a divisor (`0.75 - 4 * 2^-24`) where both IEEE `a / d` and reciprocal `a * (1 / d)` land
    # exactly on the BF16/FP16 overflow midpoint while the exact quotient lies strictly below it.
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
        # Independently verify each case lands on the tie in fp32 while its exact quotient is strictly below,
        # so plain narrowing without single-rounding settling produces the wrong value (`1+2/128` or `inf`).
        raw_fp32 = np.float32(acc_scalar / denom)
        recip_fp32 = np.float32(acc_scalar * np.float32(np.float32(1.0) / denom))
        assert raw_fp32 == midpoint and recip_fp32 == midpoint, (dtype, raw_fp32, recip_fp32, midpoint)
        assert float(np.float64(acc_scalar) / np.float64(denom)) < float(midpoint)
        assert float(np.asarray(jnp.asarray(raw_fp32).astype(dtype), np.float32)) != float(expected)
        zeros = jnp.zeros((1, 1, 1, 16), dtype)
        initial = template.Initial(jnp.zeros((1, 1, 1), jnp.float32),
                                   jnp.full((1, 1, 1), denom, jnp.float32),
                                   jnp.full((1, 1, 1, 16), acc_scalar, jnp.float32))
        hooks = template.Hooks(initial=initial)
        with tuning.pinned({attention_triton.TritonForward: PINNED[0]}):
            got = attention_triton.forward(zeros, zeros, zeros, spans, hooks, interpret=interpret)
        ref = template.reference(zeros, zeros, zeros, spans, hooks)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
        assert float(np.asarray(got, np.float32)[0, 0, 0, 0]) == float(expected), (dtype, got)


def test_triton_register_model_counts_live_operand_and_product_tiles():
    """`TritonForward.registers` and `TritonBackward.registers` count live operand, logits/weights, and
    materialized product tiles for both fp32 and 16-bit calls, pruning spilling 4-warp tiles before
    compilation while keeping fitting tiles legal."""
    import tokamax

    sm90 = targets.TARGETS["sm90"]
    for dtype, width, residuals, scaled, spilling, fitting in (
            (jnp.float32, 64, template.Kept.NONE, False,
             attention_triton.Tiles(64, 32, 4, 2), attention_triton.Tiles(64, 16, 4, 2)),
            (jnp.float32, 128, template.Kept.NONE, False,
             attention_triton.Tiles(32, 32, 4, 2), attention_triton.Tiles(32, 16, 4, 2)),
            (jnp.float32, 128, template.Kept.NONE, True,
             attention_triton.Tiles(32, 16, 4, 2), attention_triton.Tiles(32, 16, 8, 2)),
            (jnp.float32, 256, template.Kept.NONE, True,
             attention_triton.Tiles(16, 16, 4, 2), attention_triton.Tiles(16, 16, 8, 2)),
            (jnp.bfloat16, 64, template.Kept.NONE, False,
             attention_triton.Tiles(128, 64, 4, 2), attention_triton.Tiles(128, 32, 4, 2)),
            (jnp.bfloat16, 128, template.Kept.NONE, False,
             attention_triton.Tiles(64, 128, 4, 2), attention_triton.Tiles(64, 64, 4, 2)),
            (jnp.bfloat16, 128, template.Kept.NONE, True,
             attention_triton.Tiles(64, 32, 4, 2), attention_triton.Tiles(64, 16, 4, 2)),
            (jnp.bfloat16, 128, template.Kept.SPLIT, False,
             attention_triton.Tiles(64, 32, 4, 2), attention_triton.Tiles(32, 64, 4, 2)),
            (jnp.bfloat16, 256, template.Kept.NONE, False,
             attention_triton.Tiles(64, 16, 4, 2), attention_triton.Tiles(32, 64, 4, 2))):
        shape = jax.ShapeDtypeStruct((1, 512, 4, width), dtype)
        op = attention_triton.TritonForward(scaled=scaled)
        ba = tokamax.BoundArguments(op, {"query": shape, "value": shape, "residuals": residuals})
        assert not op.proposes(ba, spilling, sm90), (
            dtype, width, residuals, scaled, op.registers(ba, spilling))
        assert op.proposes(ba, fitting, sm90), (
            dtype, width, residuals, scaled, op.registers(ba, fitting))

    bwd = attention_triton.TritonBackward()
    for dtype, width, spilling, fitting in (
            (jnp.float32, 128, attention_triton.BackwardTiles(32, 32, 4, 2, 4, 2),
             attention_triton.BackwardTiles(32, 16, 4, 2, 4, 2)),
            (jnp.bfloat16, 64, attention_triton.BackwardTiles(32, 128, 4, 2, 4, 2),
             attention_triton.BackwardTiles(64, 64, 4, 2, 4, 2)),
            (jnp.bfloat16, 128, attention_triton.BackwardTiles(64, 64, 4, 2, 4, 2),
             attention_triton.BackwardTiles(32, 64, 4, 2, 4, 2)),
            (jnp.bfloat16, 256, attention_triton.BackwardTiles(32, 32, 4, 2, 4, 2),
             attention_triton.BackwardTiles(16, 32, 4, 2, 4, 2))):
        shape = jax.ShapeDtypeStruct((1, 512, 4, width), dtype)
        ba_bwd = tokamax.BoundArguments(bwd, {"query": shape, "value": shape})
        assert not bwd.proposes(ba_bwd, spilling, sm90), (dtype, width, bwd.registers(ba_bwd, spilling))
        assert bwd.proposes(ba_bwd, fitting, sm90), (dtype, width, bwd.registers(ba_bwd, fitting))
