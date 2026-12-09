"""The derived forms' stability (docs/design/testing.md, a template's stability suite): every
derived form under the stability families that broke derived forms before, generated over the template
suites' own families and the edges each pass found:

- attention's: the template suite's every family (fp32 and bf16 as drawn, and in fp16, the dtype the derived
  forward walks), on the plain-JAX mainloop, forward and backward, its output and gradients finite wherever
  the float64 truth's rounded to their dtype are and a row that sees nothing zero
  (`test_attention_stability.assert_finite`, `_held_empty`); and the edges as their own draws: a query a score
  hook empties beside a value product past fp32's largest, a query no span reaches beside one, keys past a
  whole tile, a hook infinite or NaN at the keys it masks, values at fp32's and fp16's largest and least, each
  in every dtype the derived forms walk, finite wherever the reference is;
- the recurrence's: the decays' edges both ways (none, every token vanishing, a live decay then a vanishing
  one, the reverse), each through its value, its gradient and its gradient's tangent (every order the derived
  forms hold); the template suite's every site and regime is the portable route's own suite's
  (`test_recurrence_stability`, the plain-JAX mainloop's).

A drawn input's check 1 is each derived form's own suite's (tests/test_attention_derived.py,
tests/test_algebra_derive.py, tests/test_algebra_scan.py); the families here are adversarial, where the fast
class owes finiteness and exact zeros (docs/design/testing.md)."""

import contextlib
import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_attention_stability as attention_suite
import test_recurrence_stability as recurrence_suite
from reference_error import widened
from test_recurrence_chunk import chunk_on, token_by_token

from dew.nn.kernels import generation
from dew.nn.kernels.templates import attention as template, attention_portable, attention_route
from dew.nn.kernels.templates.hooks import Hook


@contextlib.contextmanager
def derived(forms: str = "fast"):
    """Within the block, the run's `forms` (the fast ones, or the accurate ones: natural logits, the anchor's
    split, the keyed sums) with the template's walks the derived ones."""
    numerics = dataclasses.replace(generation.numerics(), forms=forms)
    with generation.run_precision(numerics):
        yield


FORMS = ["fast", "accurate"]
"""The forms each derived walk is held under."""


def _assert_finite_arms(arms: list[tuple[str, str, Callable]], truth_fn, draw, *, seeds: int,
                        empty=None) -> None:
    """Evaluate one float64 truth per seed and verify every `(label, forms, dew_fn)` arm against it."""
    truth_of = attention_suite._cached_truth(truth_fn, jax.local_devices(backend="cpu")[0])
    for seed in range(seeds):
        inputs = draw(seed)
        with jax.enable_x64(new_val=True):
            truth = jax.tree.leaves(truth_of(*widened(jax.device_get(inputs))))
        for label, forms, dew_fn in arms:
            with derived(forms):
                outputs = dew_fn(*inputs)
            if empty is not None:
                attention_suite._held_empty(empty, outputs, f"{label} seed {seed}")
            for (path, mine), wide in zip(jax.tree_util.tree_leaves_with_path(outputs), truth, strict=True):
                mine = np.asarray(mine)
                rounded = np.asarray(wide, np.float64).astype(mine.dtype)
                lost = np.isfinite(rounded.astype(np.float32)) & ~np.isfinite(mine.astype(np.float32))
                assert not lost.any(), (
                    f"{label}{jax.tree_util.keystr(path)} seed {seed}: {int(lost.sum())} "
                    "values not finite where the truth's rounded to their dtype are")


DERIVED_FAMILY_BATCHES = attention_suite._bucket_batches(
    attention_suite.TEMPLATE_FAMILIES, attention_suite._structure_key, limit=6,
    weight_fn=lambda name: attention_suite._family_weight(name, factor=3), max_weight=256,
    order_fn=lambda name: attention_suite.FAMILIES[name].dtype)


@pytest.mark.parametrize("batch", DERIVED_FAMILY_BATCHES,
                         ids=[f"batch-{i}-{len(b)}" for i, b in enumerate(DERIVED_FAMILY_BATCHES)])
def test_the_derived_attention_is_finite_where_the_truth_is_on_every_family(batch):
    """The plain-JAX mainloop's derived forms under both `fast` and `accurate` as drawn, and `fast` in fp16,
    forward and backward, finite wherever the float64 truth rounded to their dtype is (`assert_finite`) over
    each family's draws, sharing compiled XLA programs and float64 truths across structure-grouped batches."""
    for name in batch:
        base = attention_suite.FAMILIES[name]
        seeds = attention_suite.SEEDS[name]
        for dtype, forms_list in ((None, FORMS), ("float16", ("fast",))):
            family = base if dtype is None else base.retyped(dtype)
            draw = attention_suite._cast(family, family.draw)
            truth = attention_suite._cached_reference_fn(*attention_suite._reference_key(family),
                                                         anchored=True)
            spans_key = attention_suite._spans_key(family.spans)
            arms = []
            for forms in forms_list:
                with derived(forms):
                    natural, accurate = attention_route.run_forms()
                    differentiated = attention_suite._jitted_mainloop(
                        "portable", spans_key, (("accurate", accurate), ("natural", natural)),
                        dropping=False)
                arms.append((f"portable derived {forms} {family.dtype} {name}", forms, differentiated))
            _assert_finite_arms(arms, truth, draw, seeds=seeds, empty=family.empty)

def _rows(rows, dtype, width: int = 8):
    """A call's operand of one batch row and head, `rows` its first components (each row's rest zero)."""
    rows = np.asarray(rows, np.float64).reshape(len(rows), -1)
    return jnp.asarray(np.pad(rows, ((0, 0), (0, width - rows.shape[1])))[None, :, None, :], dtype)


def _emptied(s, q_pos, k_pos):
    """A score hook hiding every key from every query but the first."""
    del k_pos
    return jnp.where(q_pos == 0, s, -jnp.inf)


def _poisoned(value: float):
    """A score hook writing `value` (infinite or NaN) at each key past a query's own, the causal mask's."""
    def hook(s, q_pos, k_pos):
        return jnp.where(k_pos > q_pos, value, s)
    return hook


def _edges(dtype) -> dict:
    """The edges each pass found, as calls of `dtype`: `(query, key, value, dout, spans, hooks)`."""
    largest = float(jnp.finfo(dtype).max)
    big = 2.0 ** (jnp.finfo(dtype).maxexp - 1)
    spans_two = template.spans(2, 1, 1)
    empty = template.KeySpans(jnp.asarray([[0, 1]], jnp.int32), jnp.asarray([[1, 1]], jnp.int32), None, None,
                              keys=1)
    causal = template.spans(16, 16, 1, causal=True)
    rng = np.random.default_rng(0)
    drawn = [rng.standard_normal((16, 1)) for _ in range(4)]
    # Two queries over one key, the value's first component a large power of two and the second query's
    # cotangent 4 there: its `dO Vᵀ` past the dtype's largest beside a weight of 0.
    pair = (_rows([[0.0], [0.0]], dtype), _rows([[0.0]], dtype), _rows([[big]], dtype),
            _rows([[0.0], [4.0]], dtype))
    return {
        "a query a hook empties": (*pair, spans_two, template.Hooks(score=Hook(_emptied))),
        "a query no span reaches": (*pair, empty, None),
        "keys past a whole tile": (_rows(drawn[0][:12], dtype), _rows(drawn[1][:12], dtype),
                                   _rows(drawn[2][:12], dtype), _rows(drawn[3][:12], dtype),
                                   template.spans(12, 12, 1), None),
        "an infinite hook where masked": (*(_rows(x, dtype) for x in drawn), causal,
                                          template.Hooks(score=Hook(_poisoned(jnp.inf)))),
        "a NaN hook where masked": (*(_rows(x, dtype) for x in drawn), causal,
                                    template.Hooks(score=Hook(_poisoned(jnp.nan)))),
        "values at the largest": (_rows(drawn[0], dtype), _rows(drawn[1], dtype),
                                  _rows([[largest]] * 16, dtype), _rows(drawn[3], dtype), causal, None),
        "values at the least": (_rows(drawn[0], dtype), _rows(drawn[1], dtype),
                                _rows([[float(jnp.finfo(dtype).smallest_subnormal)]] * 16, dtype),
                                _rows(drawn[3], dtype), causal, None),
    }


EDGE_DTYPES = ("float16", "bfloat16", "float32")
EDGE_NAMES = list(_edges(jnp.float32))
# "values at the least" shares causal spans, no hooks, and shapes with "values at the largest".
_SHARED_EDGE_FORM = {"values at the least": "values at the largest"}


@functools.cache
def _edge_reference(name: str):
    """Cached jitted reference forward and VJP for edge `name` (row 12050)."""
    _, _, _, _, spans, hooks = _edges(jnp.float32)[name]

    @jax.jit
    def run(query, key, value, dout):
        out, pull = jax.vjp(lambda q, k, v: template.reference(q, k, v, spans, hooks), query, key, value)
        return (out, *pull(dout))

    return run


@functools.cache
def _edge_derived(name: str, forms: str):
    """Cached jitted derived portable forward and backward for `(name, forms)` (row 12050)."""
    _, _, _, _, spans, hooks = _edges(jnp.float32)[name]
    tiles = attention_portable.Tiles(block_q=8, block_k=8, pad=8)

    @jax.jit
    def run(query, key, value, dout):
        natural, accurate = attention_route.run_forms()
        made = attention_portable.backward(tiles, query, key, value, spans, hooks, dout,
                                           natural=natural, accurate=accurate)
        out = attention_portable.xla_mainloop(tiles, query, key, value, spans, hooks, natural=natural)
        return (out, made.query, made.key, made.value)

    return run

def test_the_derived_attention_is_finite_where_the_reference_is_at_each_edge():
    """The plain-JAX mainloop's derived forms under both `fast` and `accurate` across every edge in
    `EDGE_NAMES` and fp16, bf16 and fp32, sharing one reference evaluation per dtype and sharing compiled
    programs across edges with identical spans and hooks: output and gradients finite wherever the
    reference's are."""
    by_dtype = {dtype: _edges(jnp.dtype(dtype)) for dtype in EDGE_DTYPES}
    for name in EDGE_NAMES:
        form = _SHARED_EDGE_FORM.get(name, name)
        reference = _edge_reference(form)
        for dtype in EDGE_DTYPES:
            query, key, value, dout, _, _ = by_dtype[dtype][name]
            theirs = reference(query, key, value, dout)
            for forms in FORMS:
                with derived(forms):
                    mine = _edge_derived(form, forms)(query, key, value, dout)
                for leaf, ours, exact in zip(("output", "dq", "dk", "dv"), mine, theirs, strict=True):
                    finite = np.isfinite(np.asarray(exact, np.float32))
                    assert np.isfinite(np.asarray(ours, np.float32))[finite].all(), (
                        f"{name} {dtype} {forms} {leaf}")


DECAY_EDGES = {"no decay": [0.0] * 4, "every token vanishing": [-(2.0 ** 127)] * 4,
               "live then vanishing": [-100.0, -(2.0 ** 127), -1.0, -(2.0 ** 127)],
               "vanishing then live": [-(2.0 ** 127), -(2.0 ** 70), -1.0, -0.5]}
"""Each token's log decay at the edges the derived decays' prefix met (a whole chunk's pattern repeated)."""


@pytest.mark.parametrize("name", list(recurrence_suite.SITES))
def test_the_derived_chunk_holds_every_order_at_the_decays_edges(name):
    """The derived chunk across every decay edge in `DECAY_EDGES`: its output and final memory, their
    gradient along the log decays and that gradient's tangent, compiled once per site and finite wherever the
    token-by-token recurrence's are."""
    hooks = recurrence_suite.SITES[name]
    (base_operands,) = recurrence_suite.stressed(hooks, "the decay bound", 0)
    tokens = base_operands.value.shape[1]
    if hooks.rated:
        # A rated decay's dt, the target over its rate, scales its writes too: each head's rate scaled by a
        # power of two, which rounds no decay, so a vanishing decay's writes stay in fp32's range (at the
        # draws' rates its float64 output was near 1e39), and its values by another, so the cotangent of dt
        # times its rate (`log_gates`' pullback, before the fixture divides it back) does too (-6.2e38 at the
        # token after a vanishing one, its composed gradient 1.2e24).
        base_operands = dataclasses.replace(base_operands, rate=base_operands.rate * 2.0 ** 48,
                                            value=base_operands.value * 2.0 ** -16)

    def compiled_orders(fn):
        @jax.jit
        def run(given, decays):
            def total(at):
                out, memory = fn(recurrence_suite._formed(given, hooks, at))
                return jnp.sum(out) + jnp.sum(memory)

            value, gradient = jax.value_and_grad(total)(decays)
            _, tangent = jax.jvp(jax.grad(total), (decays,), (jnp.ones_like(decays),))
            return value, gradient, tangent

        return run

    exact_run = compiled_orders(functools.partial(token_by_token, hooks))
    mine_run = compiled_orders(functools.partial(chunk_on, "xla", hooks, chunk_size=recurrence_suite.CHUNK))

    for edge, decay_pattern in DECAY_EDGES.items():
        pattern = jnp.resize(jnp.asarray(decay_pattern, jnp.float32), (tokens,))
        target = jnp.broadcast_to(pattern[None, :, None], base_operands.value.shape[:3])
        operands = recurrence_suite._formed(base_operands, hooks, target)
        with jax.enable_x64(new_val=True):
            exact = exact_run(*widened((operands, target)))
        with derived():
            mine = mine_run(operands, target)
        for leaf, ours, theirs in zip(("value", "gradient", "tangent"), mine, exact, strict=True):
            # Finite where float64's fits in float32: values past fp32's range overflow as required.
            with np.errstate(over="ignore"):
                finite = np.isfinite(np.asarray(theirs).astype(np.float32))
            assert np.isfinite(np.asarray(ours))[finite].all(), f"{name} {edge} {leaf}"


