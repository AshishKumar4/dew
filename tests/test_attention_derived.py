"""Attention's forward derived from its declaration (theme A, `attention_algebra.declaration`,
`dew.algebra.derive`) beside the template's own forms (`attention_algebra.plain_step`, `merge`,
`finish`), the oracle: both walk the same template-formed tiles (scaled logits, a mask, values), a split
walk merged, and are held on par against the float64 truth (check 1). The derived forms replace the oracle
only on par with it and no slower in the kernel."""

import contextlib
import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from algebra_support import shaped
from generation_support import COMPILES_ON_CPU
from jax.sharding import Mesh
from reference_error import assert_as_exact

from dew.algebra import SATURATION, derive
from dew.nn.kernels import decode_launch, generation
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra as algebra,
    attention_backward_algebra,
    attention_portable,
)
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.precision import float32_einsum

SOURCE = Path(__file__).resolve().parents[1] / "src"
ROWS, KEYS, WIDTH, TILE = 16, 96, 32, 32
QUERY_PLACES = jnp.arange(ROWS) * (KEYS // ROWS)
KEY_PLACES = jnp.arange(KEYS)
MASKS = {
    "full": lambda: jnp.ones((ROWS, KEYS), bool),
    "causal": lambda: KEY_PLACES[None, :] <= QUERY_PLACES[:, None],
    # The last tile half padding, and a query past every key it may see: a row of no key.
    "padded": lambda: (KEY_PLACES[None, :] < KEYS - TILE // 2) & (QUERY_PLACES[:, None] < KEYS - 8),
}


def draw(seed):
    """Logits spanning six decades across rows, so a row's maximum moves from tile to tile, and values."""
    rng = np.random.default_rng(seed)
    scale = 10.0 ** rng.uniform(-1, 2, (ROWS, 1))
    return (jnp.asarray(rng.standard_normal((ROWS, KEYS)) * scale, jnp.float32),
            jnp.asarray(rng.standard_normal((KEYS, WIDTH)), jnp.float32))


def tiles(values: dict, tile: int) -> dict:
    """The operands' keys of key tile `tile`."""
    keys = slice(tile * TILE, (tile + 1) * TILE)
    return {"logits": values["logits"][:, keys], "values": values["values"][keys]}


def attended(logits: jax.Array, seen: jax.Array, values: jax.Array) -> jax.Array:
    """Each query's softmax over the keys it sees of its natural `logits` (XLA's, `jax.nn.softmax`), its
    weights' product with the `values`; a query that sees no key, zeros."""
    return float32_einsum("qk,kd->qd", jax.nn.softmax(logits, axis=-1, where=seen), values)


LENGTH, DEPTH, BLOCK = 64, 32, 16
SCALE = DEPTH ** -0.5
SPANS = {"full": {}, "causal": {"causal": True},
         # Its first queries before the keys' start: rows of no key.
         "started": {"causal": True, "starts": jnp.array([LENGTH // 8])}}
TILES = attention_portable.Tiles(BLOCK, BLOCK, BLOCK)


def backward_draw(seed):
    """Queries, keys and values of one head, unit-scaled rows, and the output's cotangents."""
    rng = np.random.default_rng(seed)
    q, k, v, d = (jnp.asarray(rng.standard_normal((LENGTH, DEPTH)), jnp.float32) for _ in range(4))
    return q / jnp.max(jnp.abs(q), axis=-1, keepdims=True), k, v, d


def seen_of(form: str) -> jax.Array:
    places = jnp.arange(LENGTH)
    causal = SPANS[form].get("causal")
    seen = places[None, :] <= places[:, None] if causal else jnp.ones((LENGTH, LENGTH), bool)
    return seen & (places[None, :] >= SPANS[form].get("starts", [0])[0])


def xla_backward(form: str):
    """XLA's gradients of the forward on whole operands (`attended`, by autodiff): the truth's arithmetic,
    and in float32 the reference a served template form is held to (check 1's)."""
    seen = seen_of(form)

    def run(q, k, v, d):
        return jax.vjp(lambda q, k, v: attended(float32_einsum("qd,kd->qk", q, k) * SCALE, seen, v),
                       q, k, v)[1](d)

    return run


def forward_rows(form: str):
    """The template's forward on this mainloop at the backward's tiles, its residual rows: each query's
    maximum and denominator, natural, and rowsum(dO O), which both backwards read, so they differ in their
    own forms alone: summed as the walk's dP is (`attention.interpreted_rows`), as the template's backward
    takes it (`attention_gradient.off_anchor_delta`), so a row of one key's dP and D cancel exactly."""
    spans = template.spans(LENGTH, LENGTH, 1, **SPANS[form])

    def run(q, k, v, d):
        q4, k4, v4 = (x[None, :, None] for x in (q, k, v))
        out, m, total, anchor, split = attention_portable.xla_mainloop(TILES, q4, k4, v4, spans,
                                                                       residuals=True, scale=SCALE)
        delta = template.interpreted_rows(d, out[0, :, 0].astype(jnp.float32))
        return (m, total, anchor, split), m[0, 0], total[0, 0], delta

    return run


def derived_backward(form: str, along: str, accurate: bool = False, how=algebra.PLAIN,
                     normalized_values: bool = False):
    """The backward declaration's derived forms walked `along` key tiles (queries first) or query tiles (keys
    first), from the template forward's residual rows (`forward_rows`): its logits the tile's, -inf where
    unseen, and D about no anchor (its whole `delta`), each step's products the template's CPU mainloop's
    issuer (`attention.interpreted_dot`), its outputs along the walk the step's own, scheduled as a mainloop
    tiles the walk: keys first, a key tile's dK and dV the walk's over the query tiles; queries first, each
    query tile walking the key tiles, its dQ the walk's and each key tile's dK and dV its share, summed over
    the query tiles in order (row 3310: one contraction over a key tile's every query at once, no
    mainloop's schedule, erred 1.63 times the template's in dV). The `accurate` form's under the accurate
    numerics, no key its query's anchor; its weights recomputed in `how`'s units (raw products scaled after
    their difference, their maximum the raw one, or an exact largest weight); dV's operands the normalized
    weights against dO where `normalized_values` (bf16's order, `softmax_gradients`)."""
    forms = derive.derive(attention_backward_algebra.backward_declaration(
        scale=SCALE, walked=along, how=how, accurate=accurate, normalized_values=normalized_values),
        accurate=accurate, saturation=SATURATION)
    seen = seen_of(form)
    rows_of = forward_rows(form)
    tiles = LENGTH // BLOCK
    by_row = ("q", "dout", "peak", "total", "anchor", "delta", "logits", "seen", "at_anchor")

    def tile(values: dict, index: int) -> dict:
        part = slice(index * BLOCK, (index + 1) * BLOCK)

        def part_of(name, value):
            if along == "rows":
                return value[part] if name in by_row else value
            if name in ("logits", "seen", "at_anchor"):
                return value[:, part]
            return value[part] if name in ("k", "values") else value

        return {name: part_of(name, value) for name, value in values.items()}

    # Each tile's outputs along the walk (dQ keys first, dK and dV queries first), the step's own, its
    # products the issuer's too, as a mainloop forms them (`derive.Derived.step`'s `outputs`).
    indices = (0,) if along == "rows" else (1, 2)

    def walk(values: dict):
        parts = [tile(values, index) for index in range(tiles)]
        state, mapped = forms.init(shaped(parts[0])), []
        for part in parts:
            state, outputs = forms.step(state, part, product=template.interpreted_dot, outputs=indices)
            mapped.append(dict(zip(indices, outputs, strict=True)))
        return forms.finish(state, values, shapes=shaped(parts[0])), mapped

    def run(q, k, v, d):
        _, peak, total, delta = rows_of(q, k, v, d)
        products = float32_einsum("qd,kd->qk", q, k)
        logits = jnp.where(seen, products if how.factor is not None else products * SCALE, -jnp.inf)
        if how.factor is not None:
            peak = jnp.max(logits, axis=-1)
        values = {"logits": logits, "q": q, "k": k, "values": v, "dout": d, "peak": peak, "total": total,
                  "anchor": jnp.zeros_like(delta), "delta": delta, "seen": seen,
                  **({"at_anchor": jnp.zeros_like(seen)} if accurate else {})}
        if along == "rows":
            (_, dk, dv, *_), mapped = walk(values)
            return jnp.concatenate([parts[0] for parts in mapped]), dk, dv
        dq, dk, dv = [], 0.0, 0.0
        for block in range(tiles):
            part = slice(block * BLOCK, (block + 1) * BLOCK)
            rows = {name: value[part] if name in by_row else value for name, value in values.items()}
            (block_dq, *_), mapped = walk(rows)
            dq.append(block_dq)
            dk = dk + jnp.concatenate([parts[1] for parts in mapped])
            dv = dv + jnp.concatenate([parts[2] for parts in mapped])
        return jnp.concatenate(dq), dk, dv

    return run


@pytest.mark.parametrize("normalized_values", [False, True], ids=["scaled-dout", "normalized-weights"])
@pytest.mark.parametrize("walked", ["keys", "rows"], ids=["queries-first", "keys-first"])
@pytest.mark.parametrize("form", list(SPANS))
def test_the_derived_backward_is_on_par_in_every_cell(form, walked, normalized_values):
    """The backward's derived forms on par against the float64 gradients (check 1) in every cell: the backward
    declaration's forms, walked queries first or keys first as a mainloop schedules them
    (`derived_backward`), dV's operands either order (`softmax_gradients`' `normalized_values`), held to
    XLA's gradients in float32 (`xla_backward`)."""
    assert_as_exact(jax.jit(derived_backward(form, walked, normalized_values=normalized_values)),
                    jax.jit(xla_backward(form)), backward_draw, f"attention backward {form} {walked}",
                    seeds=16)


def test_a_fast_tiles_cotangents_take_their_mainloops_hand_order():
    """The fast backward tile's derived cotangents (`derived_cotangents`) in each mainloop's own hand form's
    order, bit for bit (each hand form's arithmetic in JAX): Mosaic's from its weights, `(e / T) ((dP - c)
    - D)`; where a mainloop holds each query's anchor key (`anchored`, portable's and Triton's), its
    anchor's own dP - c exactly 0 and each cotangent scaled before the denominator, `e (((dP - c) - D) /
    T)`, so a weight below float32's least subnormal, its query resumed at a peak far above its logits,
    keeps its cotangent (the fp32 small-weight edge), where the weights' order rounds it to 0."""
    rng = np.random.default_rng(4228)
    logits = rng.standard_normal((16, 16)).astype(np.float32) * 3
    products = rng.standard_normal((16, 16)).astype(np.float32)
    peak = logits.max(axis=1)
    total = np.exp(logits - peak[:, None]).sum(axis=1).astype(np.float32)
    # Query 0 resumed at a peak of 87 over a denominator of 2^25, one key's dP near 2^102.
    logits[0], peak[0], total[0], products[0, 1] = 0.0, 87.0, 2.0 ** 25, 3.8e30
    at_anchor = np.arange(16)[None, :] == logits.argmax(axis=1)[:, None]
    anchor = np.where(at_anchor, products, 0).sum(axis=1).astype(np.float32)
    delta = rng.standard_normal(16).astype(np.float32)
    delta[0] = 0.0
    tiles = {"logits": logits, "products": products, "peak": peak, "total": total, "anchor": anchor,
             "delta": delta}

    def cotangents(anchored: bool, tiles: dict) -> np.ndarray:
        forms = attention_backward_algebra.derived_cotangents(keys_first=False, dropped=False, masked=False,
                                                             anchored=anchored)
        return np.asarray(forms.mapped({name: jnp.asarray(value) for name, value in tiles.items()})[2])

    @jax.jit
    def hand(logits, products, peak, total, anchor, delta, at_anchor):
        """Each hand form's cotangents, Mosaic's and an anchored mainloop's."""
        e = jnp.exp(logits - peak[:, None])
        over = (1 / total)[:, None]
        about = products - anchor[:, None]
        held = jnp.where(at_anchor, 0.0, about)
        return (e * over) * (about - delta[:, None]), e * ((held - delta[:, None]) * over)

    mosaic, anchored_hand = hand(*(jnp.asarray(value) for value in (*tiles.values(), at_anchor)))
    plain = cotangents(anchored=False, tiles=tiles)
    np.testing.assert_array_equal(plain, np.asarray(mosaic))
    anchored = cotangents(anchored=True, tiles={**tiles, "at_anchor": at_anchor})
    np.testing.assert_array_equal(anchored, np.asarray(anchored_hand))
    assert anchored[0, 1] != 0 and plain[0, 1] == 0


@contextlib.contextmanager
def fast(forms: str = "fast"):
    """Within the block, the run's `forms` (the fast ones' base-2 fold, or the accurate ones' natural logits,
    each the declaration states)."""
    with generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms)):
        yield


CALLS = {"plain": {}, "residuals": {"residuals": True}, "dropped": {"drop": 0.25}}
"""The forward calls the derived walk serves: a call's output, a training call's with its residuals (the
training walk's step, `training_step`, taking the derived softmax), and a dropping call's."""


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("numerics", ["fast", "accurate"])
@pytest.mark.parametrize("call", list(CALLS))
@pytest.mark.parametrize("form", ["full", "causal"])
def test_the_portable_mainloop_computes_attention(form, call, numerics, dtype):
    """The plain-JAX mainloop's forward (`attention_portable.xla_mainloop`) over fp16 operands (a plain walk,
    of no compensation or guard) and fp32 ones (its running sums compensated, its plain walk under the
    headroom
    guard's), each of which the derived forms serve, under the run's fast forms or its accurate ones (natural
    logits, the largest weight held to 1 and the rescale compensated, which the declaration states), its
    walk's step, merge and finish the derived forms, the product of its weights with the values its own
    (`Keys.dot`): on par with the reference (check 1), a plain call's, a training call's (with its
    residuals) and a dropping call's."""
    spans = template.spans(LENGTH, LENGTH, 1, **SPANS[form])
    rate = CALLS[call].get("drop")
    residuals = CALLS[call].get("residuals", False)

    def hooks(words):
        return None if rate is None else template.Hooks(drop=template.Dropout(
            words, jnp.arange(1, dtype=jnp.int32), jnp.arange(1, dtype=jnp.int32), rate))

    def ours(q, k, v, words):
        with fast(numerics):
            out = attention_portable.xla_mainloop(TILES, q[None, :, None], k[None, :, None], v[None, :, None],
                                                  spans, hooks(words), residuals=residuals,
                                                  natural=numerics == "accurate", scale=SCALE)
        return (out[0] if residuals else out)[0, :, 0]

    def reference(q, k, v, words):
        return template.reference(q[None, :, None], k[None, :, None], v[None, :, None], spans,
                                  hooks(words))[0, :, 0]

    def operands(seed):
        rng = np.random.default_rng(seed)
        return (*(jnp.asarray(rng.standard_normal((LENGTH, DEPTH)), dtype) for _ in range(3)),
                jax.random.bits(jax.random.key(seed), (2,), jnp.uint32))

    assert_as_exact(jax.jit(ours), jax.jit(reference), operands,
                    f"portable forward {form} {call} {numerics} {dtype}", seeds=16)


FRESH = """
import dataclasses
import jax, jax.numpy as jnp
from dew.nn.kernels import decode_attention, generation
from dew.nn.kernels.templates import attention as template, attention_portable

operands = [jnp.full((1, 16, 1, 8), 0.1 * (index + 1), jnp.float16) for index in range(3)]
fast = dataclasses.replace(generation.numerics(), forms="fast")
with generation.run_precision(fast):
    out = attention_portable.xla_mainloop(attention_portable.Tiles(8, 8, 8), *operands,
                                          template.spans(16, 16, 1), residuals=True)
print(bool(jnp.all(jnp.isfinite(out[0]))))
"""
"""A fresh process's first derived walk: a training call's forward, its step the training walk's, by the
derived forms' softmax."""


def tempered(s, q_pos, k_pos, temperature):
    """A score hook dividing each query's logits by its temperature, a query parameter."""
    del q_pos, k_pos
    return s / temperature


def test_a_split_decodes_states_merge_and_finish_by_the_derived_forms():
    """A split decode's slices' states (`[rows, splits, queries, heads]`, `decode_launch._combined`) of an
    fp16 call under the run's fast forms, merged and finished by the derived forms over every row whatever
    the states' leading axes: on par with XLA's merge in one sum against float64's (check 1)."""
    spec = decode_launch._spec(0.25, 1.0, None, natural=False, dtype=jnp.float16, sinks=False,
                                  stored=jnp.float16)

    def states(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.standard_normal((2, 3, 4, 2, 16)), jnp.float32),
                jnp.asarray(rng.standard_normal((2, 3, 4, 2)), jnp.float32),
                jnp.asarray(rng.uniform(0.5, 2.0, (2, 3, 4, 2)), jnp.float32))

    def combined(sums, peaks, totals):
        with fast():
            return decode_launch._combined(spec, sums, peaks, totals, axis=1)

    def exact(sums, peaks, totals):
        # XLA's merge of the states in one sum, in base 2 (`spec.base2`): raw products' peaks (`spec.raw`)
        # differ by the scale times log2(e).
        factor = spec.scale * np.log2(np.e) if spec.raw else 1.0
        weights = jnp.exp2((peaks - jnp.max(peaks, axis=1, keepdims=True)) * factor)
        return (jnp.sum(weights[..., None] * sums, axis=1)
                / jnp.sum(weights * totals, axis=1)[..., None])

    assert_as_exact(jax.jit(combined), jax.jit(exact), states, "a split decode's combine", seeds=16)


def test_forward_declined_checks_feasibility_without_pricing(tmp_path):
    """`MosaicForward.declined` agrees with `derived(...) is None` without tracing kernels through
    `price_config` / storing consumer choices, across both multi-consumer (`sm90`) and rewalked-apart
    (`sm100`) launches (rows 11724, 11883, 11898-11900, 11923-11932, 11952)."""

    env = {**os.environ, "JAX_COMPILATION_CACHE_DIR": str(tmp_path)}
    script = "\n".join([
        "from pathlib import Path",
        "import jax, jax.numpy as jnp",
        "from dew.nn.kernels import generation",
        "from dew.nn.kernels.templates import attention as template, attention_mosaic",
        f"cache = Path({str(tmp_path)!r})",
        "q = jax.ShapeDtypeStruct((1, 1280, 6, 64), jnp.bfloat16)",
        "spans = template.spans(1280, 1280, 1, causal=True)",
        "for gen in ('sm90', 'sm100'):",
        "    with generation.assumed(gen):",
        "        target = generation.gpu_target()",
        "        op, args = attention_mosaic._forward_call(q, q, q, spans, None, scale=None, natural=False)",
        "        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)",
        "        assert op.declined(ba, target) is None",
        "choices = list(cache.rglob('certified_*.json'))",
        "assert not choices, f'declined wrote choice cache: {choices}'",
        "with generation.assumed('sm90'):",
        "    target = generation.gpu_target()",
        "    op, args = attention_mosaic._forward_call(q, q, q, spans, None, scale=None, natural=False)",
        "    ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)",
        "    assert op.derived(ba, target) is not None",
        "assert list(cache.rglob('certified_*.json')), 'derived should have stored sm90 consumer choice'",
        "big = jax.ShapeDtypeStruct((1, 128, 4, 1024), jnp.bfloat16)",
        "big_spans = template.spans(128, 128, 1, causal=True)",
        "with generation.assumed('sm80'):",
        "    target = generation.gpu_target()",
        "    op, args = attention_mosaic._forward_call(",
        "        big, big, big, big_spans, None, scale=None, natural=False)",
        "    ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)",
        "    assert op.declined(ba, target) is not None and op.derived(ba, target) is None",
    ])
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


def test_staged_logits_is_skipped_when_unstaged_already_fits_shared_memory_at_same_residency():
    """Row 11975: `MosaicBackward._staged_helps` admits `staged_logits=True` on explicit staged/unstaged
    schedule pairs only when the un-staged config exceeds shared memory or has lower residency, so refusing
    an un-staged config for register spills skips its doomed `staged_logits=True` twin."""
    from dew.nn.kernels.templates import attention_mosaic, report

    spans = template.spans(1024, 1024, 1, causal=False)
    zero_row = jax.ShapeDtypeStruct((1, 8, 1024), jnp.float32)
    zero_idx = jax.ShapeDtypeStruct((1, 8, 1024), jnp.int32)

    def backward_ba(width: int, hooks: template.Hooks | None):
        q = jax.ShapeDtypeStruct((1, 1024, 8, width), jnp.float16)
        k = jax.ShapeDtypeStruct((1, 1024, 2, width), jnp.float16)
        split = template.Split(jax.ShapeDtypeStruct((1, 8, 1024, width), jnp.float32),
                               zero_row, zero_row, zero_row)
        op, args = attention_mosaic._backward_call(
            q, k, k, spans, hooks, q, residuals=(zero_row, zero_row, zero_idx, split),
            scale=None, natural=attention_mosaic.NATURAL, accurate=False)
        return op, op.bind(*args, interpret=False)

    bias = jax.ShapeDtypeStruct((1, 8, 1024), jnp.float16)
    hooks = template.Hooks(
        score=Hook(lambda s, _q, _k, a, b: s + a.astype(s.dtype) + 2.0 * b.astype(s.dtype),
                   (Side(bias, template.Kind.KEY), Side(bias, template.Kind.KEY))))
    with generation.assumed("sm80"):
        target = generation.gpu_target()
        op, ba = backward_ba(256, hooks)
        # Negative pair: unstaged 32x32x2 at width 256 fits SMEM at the same residency, so staged_logits is
        # rejected.
        unstaged = attention_mosaic.BackwardTiles(
            block_q=32, block_k=32, stages=2, consumers=1, fused=False, family="mma.sync",
            columns=1, staged_logits=False)
        staged = dataclasses.replace(unstaged, staged_logits=True)
        assert op.staged_bytes(ba, unstaged, target) <= op.program_shared(unstaged, target)
        assert op.resident(ba, staged, target) <= op.resident(ba, unstaged, target)
        assert op._staged_helps(ba, unstaged, target)
        assert not op._staged_helps(ba, staged, target)
        with report.refusals():
            for narrow in (False, True):
                report.refuse_launch(op, ba, dataclasses.replace(unstaged, narrow=narrow),
                                     frozenset({"attention_dkv"}))
            stepped = op.derived(ba, target)
        assert stepped is not None and op.takes(ba, stepped, target)
        assert stepped not in (staged, dataclasses.replace(staged, narrow=True)), stepped

        # Positive pair 1 (SMEM relief): unstaged 32x32x3 at width 256 exceeds SMEM while staged fits.
        op_256, ba_256 = backward_ba(256, None)
        over = attention_mosaic.BackwardTiles(
            block_q=32, block_k=32, stages=3, consumers=1, fused=False, family="mma.sync",
            columns=1, staged_logits=False)
        fits_staged = dataclasses.replace(over, staged_logits=True)
        assert op_256.staged_bytes(ba_256, over, target) > op_256.program_shared(over, target)
        assert op_256.staged_bytes(ba_256, fits_staged, target) <= op_256.program_shared(fits_staged, target)
        assert op_256._staged_helps(ba_256, fits_staged, target)

        # Positive pair 2 (residency gain): unstaged 32x32x3 at width 128 fits SMEM at 1 CTA/SM, staged at 2.
        op_128, ba_128 = backward_ba(128, None)
        low_res = attention_mosaic.BackwardTiles(
            block_q=32, block_k=32, stages=3, consumers=1, fused=False, family="mma.sync",
            columns=1, staged_logits=False)
        high_res = dataclasses.replace(low_res, staged_logits=True)
        assert op_128.staged_bytes(ba_128, low_res, target) <= op_128.program_shared(low_res, target)
        assert op_128.resident(ba_128, high_res, target) > op_128.resident(ba_128, low_res, target)
        assert op_128._staged_helps(ba_128, high_res, target)


@COMPILES_ON_CPU
@pytest.mark.kernel
@pytest.mark.usefixtures("without_deterministic_ops")
@pytest.mark.parametrize("width", [256, 64, 128])
def test_sm90_roofline_forward_and_fused_backward_compile_spill_free(width):
    """Row 5272: sm90 compute-bound causal forward (d64/d128, d256 single-launch) and fused dK/dV backward
    (overlapped scaled dP/dV WGMMAs via `product_with` + double-buffered TMA dQ adds at d128) derive and
    compile spill-free, a width a case (row 12410: the five in one took 131 s)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_mosaic

    spans = template.spans(4096, 4096, 2, causal=True)
    heads, kv_heads = (16, 4) if width == 256 else (32, 8)
    q = jax.ShapeDtypeStruct((2, 4096, heads, width), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((2, 4096, kv_heads, width), jnp.bfloat16)
    cases = [KernelCase(f"sm90-fwd-d{width}", lambda: (
        lambda query, key, value: attention_mosaic.forward(
            query, key, value, spans, None, residuals=template.Kept.NONE), (q, k, k)))]
    with generation.assumed("sm90"):
        if width == 256:
            op, args = attention_mosaic._forward_call(q, k, k, spans, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
            bound = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            config = op.derived(bound, generation.gpu_target())
            assert config is not None and op.takes(bound, config, generation.gpu_target()), config
        else:
            zero_row = jax.ShapeDtypeStruct((2, heads, 4096), jnp.float32)
            zero_idx = jax.ShapeDtypeStruct((2, heads, 4096), jnp.int32)
            res = (zero_row, zero_row, zero_idx, template.Split(
                jax.ShapeDtypeStruct((2, heads, 4096, width), jnp.float32), zero_row, zero_row, zero_row))
            cases.append(KernelCase(f"sm90-bwd-d{width}", lambda: (
                lambda query, key, value, dout, r: attention_mosaic.backward(
                    query, key, value, spans, None, dout, residuals=r, accurate=False), (q, k, k, q, res))))
    found = compile_mosaic_kernels(cases, "sm90")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


def _offered_at(offered, block_q: int, block_k: int, columns: int | None) -> int | None:
    """The place in a derivation's `offered` configs of the first `block_q x block_k` tile at `columns`."""
    return next((at for at, config in enumerate(offered)
                 if (config.block_q, config.block_k, config.columns) == (block_q, block_k, columns)), None)


@COMPILES_ON_CPU
def test_tcgen05_rows_prices_natural_exp_and_defers_same_residency_column_splits():
    """Rows 5535, 12210: `forward_registers` for `tcgen05.rows` (`places_on_role`) charges `natural_exp`
    when `natural=True`, and the natural 128x64 forward at d256 compiles spill-free on a compile-only B200.
    The derivation offers a column split that changes no residency (128x64 at `columns=128`, the whole tile
    fitting shared and tensor memory) after the whole tile, where a pin can still take it, and it lowers
    pinned; a whole tile past shared memory (128x128) is offered nowhere."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import attention_mosaic, attention_mosaic_program as program
    from dew.nn.kernels.templates.attention_mosaic_registers import forward_registers

    spans = template.spans(1024, 1024, 1, causal=True)
    q = jax.ShapeDtypeStruct((1, 1024, 16, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 1024, 4, 256), jnp.bfloat16)
    with generation.assumed("sm100"):
        target = generation.gpu_target()
        tiles_64 = attention_mosaic.Tiles(128, 64, 2, 1, family="tcgen05.rows")
        tiles_128 = attention_mosaic.Tiles(128, 128, 2, 1, family="tcgen05.rows")
        rows_family = program.bundle_of(tiles_64, jnp.bfloat16, target=target)
        folded_regs = forward_registers(rows_family, tiles_64, 256, jnp.bfloat16,
                                        residuals=False, natural=False)
        natural_regs = forward_registers(rows_family, tiles_64, 256, jnp.bfloat16,
                                         residuals=False, natural=True)
        assert natural_regs > folded_regs, (folded_regs, natural_regs)
        op_nat, args_nat = attention_mosaic._forward_call(q, k, k, spans, None, scale=None, natural=True)
        ba_nat = op_nat.bind(*args_nat, residuals=template.Kept.NONE, interpret=False)
        op_fold, args_fold = attention_mosaic._forward_call(q, k, k, spans, None, scale=None, natural=False)
        ba_fold = op_fold.bind(*args_fold, residuals=template.Kept.NONE, interpret=False)
        assert op_nat.registers(ba_nat, tiles_64, target=target) == natural_regs
        assert op_fold.registers(ba_fold, tiles_64, target=target) == folded_regs
        offered = op_nat.offered(ba_nat, rows_family, target)
        whole, split = _offered_at(offered, 128, 64, None), _offered_at(offered, 128, 64, 128)
        assert whole is not None and split is not None and whole < split, offered
        assert op_fold.staged_bytes(ba_fold, tiles_128, target) > op_fold.program_shared(tiles_128, target)
        folded_offered = op_fold.offered(ba_fold, rows_family, target)
        assert _offered_at(folded_offered, 128, 128, None) is None, folded_offered

        def natural_fwd(query, key, value):
            return attention_mosaic.forward(query, key, value, spans, None, natural=True)

        with tuning.pinned({attention_mosaic.MosaicForward: offered[split]}):
            jax.jit(natural_fwd).trace(q, k, k).lower(lowering_platforms=("cuda",))
        found = compile_mosaic_kernels(
            [KernelCase("natural-128x64", lambda: (natural_fwd, (q, k, k)))], "sm100")
    assert not (failed := mosaic_failures(found)), "\n".join(failed)


@COMPILES_ON_CPU
def test_row_indexed_hooks_take_and_lower_at_fewer_rows_on_mma_sync():
    """Rows 7360, 12210: a backward under a row-indexed hook (`q_pos[:, :1]`) or a dual-position hook over
    packed documents takes `mma.sync`'s 32-row and 64x32 tiles on a compile-only A100, and each pinned
    lowers both its launches (dQ and dK/dV) through Mosaic's layout solver, now that `_score_logits` holds
    query places in the accumulator's layout."""
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import attention_mosaic

    q = jax.ShapeDtypeStruct((1, 512, 4, 64), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 512, 2, 64), jnp.bfloat16)
    zero_row = jax.ShapeDtypeStruct((1, 4, 512), jnp.float32)
    zero_idx = jax.ShapeDtypeStruct((1, 4, 512), jnp.int32)
    split = template.Split(jax.ShapeDtypeStruct((1, 4, 512, 64), jnp.float32),
                           zero_row, zero_row, zero_row)
    residuals = (zero_row, zero_row, zero_idx, split)
    docs = jnp.where(jnp.arange(512, dtype=jnp.int32)[None, :] < 256, 1, 2)
    cases = [
        (template.spans(512, 512, 1, causal=True),
         template.Hooks(score=Hook(lambda s, q_pos, _k: s + 0.01 * q_pos[:, :1].astype(s.dtype)))),
        (template.spans(512, 512, 1, causal=True, segment_ids=docs),
         template.Hooks(score=Hook(lambda s, q_pos, k_pos: s + 0.01 * (q_pos - k_pos).astype(s.dtype)))),
    ]
    pins = [attention_mosaic.BackwardTiles(block_q=rows, block_k=32, stages=2, consumers=1, fused=False,
                                           family="mma.sync") for rows in (32, 64)]
    # Lowered for the A100 itself (its compile-only mesh), where its walks' copies are cp.async's.
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm80")
    with generation.assumed("sm80"), jax.sharding.use_abstract_mesh(mesh):
        target = generation.gpu_target()
        for spans, hooks in cases:
            op, args = attention_mosaic._backward_call(
                q, k, k, spans, hooks, q, residuals=residuals,
                scale=None, natural=attention_mosaic.NATURAL, accurate=True)
            ba = op.bind(*args, interpret=False)
            for pin in pins:
                assert op.takes(ba, pin, target), pin

                def bwd(query, key, value, dout, res, sp=spans, hk=hooks):
                    return attention_mosaic.backward(
                        query, key, value, sp, hk, dout, residuals=res, accurate=True)

                with tuning.pinned({attention_mosaic.MosaicBackward: pin}):
                    jax.jit(bwd).trace(q, k, k, q, residuals).lower(lowering_platforms=("cuda",))
