"""A band bias read natively by the attention template (row 13138, kernel-templates.md row 58): Inkling 2's
input-conditioned relative bias held as a band of keys about each query (`dew.nn.attention.BandBias`), read a
tile at a time at its key tile's column (`templates.Kind.BAND`), never written out over the call's keys."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import kept, traced_attention_terms
from reference_error import assert_as_exact, with_gradients

from dew.nn.attention import BandBias, scaled_dot_product_attention
from dew.nn.kernels import generation
from dew.nn.kernels.templates import band

HEADS, KV_HEADS, WIDTH = 4, 2, 32
SEEDS = 8
"""Check 1's declared seeds for a band bias on the template."""

QUERIES = 1600
"""A call's queries and keys: past two band groups (`band.BAND_GROUP`), so three origins."""

CASES = {"causal": {"causal": True, "extent": 300}, "sliding": {"causal": True, "window": 300, "extent": 300},
         "global": {"causal": True, "extent": 1024}, "full": {"causal": False, "extent": 300},
         "rows-apart": {"causal": True, "extent": 300, "offset": (0, 2048), "shared": True}}
"""Each layer a band serves: a causal one whose band is shorter than its keys (Inkling 2's global layers'),
a sliding one whose window is its band (its sliding layers'), one at Inkling 2's extent, a full one whose
keys past each query its band holds none of, and one whose rows share the band's values at origins apart
(two chunks' places, 0 and 2048: a row's values shared and its origins its own, head review)."""


def _banded_terms(extent: int, offset: jax.Array, rows: int, keep: jax.Array):
    """Jitted float64 terms of a band-biased attention call, fusing `BandBias.dense`,
    `traced_attention_terms` and band gather in one XLA program without host-copying the dense bias."""
    width = band.band_width(extent)
    origins = band.band_origins(jnp.broadcast_to(offset, (2,)), QUERIES, extent)
    at = origins[:, None, :, None] + jnp.arange(width, dtype=jnp.int32)
    inside = (at >= 0) & (at < QUERIES)
    clipped = jnp.clip(at, 0, QUERIES - 1)

    @jax.jit
    def terms(query, key, value, values, dout):
        dense = BandBias(values, offset, extent).dense(QUERIES)
        output, dq, dk, dv, bias = traced_attention_terms(query, key, value, dout, keep, bias=dense)
        index = jnp.broadcast_to(clipped, (*bias.shape[:-1], width))
        read = jnp.where(inside, jnp.take_along_axis(bias, index, axis=-1), 0.0)
        banded = read.sum(axis=0, keepdims=True) if rows == 1 else read
        return output, dq, dk, dv, banded

    return terms


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_band_bias_on_the_template_is_on_par_with_its_dense_bias_on_the_reference_path(case):
    """A bf16 call biased by a band (`BandBias`) on the template, its band read a tile at a time
    (`templates.Kind.BAND`), on par (check 1) with the reference path's dense bias from float64: its output
    and the query's, key's, value's and band's gradients, the band's in its own shape. Its every
    configuration of Inkling 2's: a causal layer's band, a sliding one's, one at extent 1024, a full one."""
    options = CASES[case]
    extent, causal, window = options["extent"], options["causal"], options.get("window")
    width = band.band_width(extent)
    offset = jnp.asarray(options.get("offset", 0), jnp.int32)
    rows = 1 if options.get("shared") else 2

    def drawn(seed):
        rng = np.random.default_rng([0x13138, seed])
        query, key, value, cotangent = (
            jnp.asarray(rng.standard_normal(shape, dtype=np.float32), jnp.bfloat16) for shape in (
                (2, QUERIES, HEADS, WIDTH), (2, QUERIES, KV_HEADS, WIDTH), (2, QUERIES, KV_HEADS, WIDTH),
                (2, QUERIES, HEADS, WIDTH)))
        values = jnp.asarray(np.float32(0.5) * rng.standard_normal((rows, HEADS, QUERIES, width),
                                                                   dtype=np.float32), jnp.float32)
        return query, key, value, values, cotangent

    def attended(implementation):
        def call(query, key, value, values):
            bias = BandBias(values, offset, extent)
            if implementation == "reference":
                bias = bias.dense(QUERIES)
            return scaled_dot_product_attention(query, key, value, bias=bias, causal=causal,
                                                sliding_window=window, implementation=implementation)

        return with_gradients(call)

    keep = kept(QUERIES, QUERIES, causal=causal, sliding_window=window)
    terms = _banded_terms(extent, offset, rows, keep)
    assert_as_exact(jax.jit(attended("template")), jax.jit(attended("reference")), drawn,
                    f"a {case} band of extent {extent} on the template", seeds=SEEDS, terms=terms)


@pytest.mark.parametrize("mainloop", ["portable", "triton", "mosaic"])
def test_a_band_of_masked_keys_leaves_the_keys_past_it_unbiased(mainloop):
    """A full call over 512 keys whose band (extent 1, origins at key 256) holds -inf at every column, on each
    template mainloop (the portable one through the call, Triton's and Mosaic GPU's interpreted as an
    H100): the keys past the band are biased by nothing, so the output is their values' mean, 1, finite. A
    tile past the band read its clamped column's -inf and scaled it by zero, NaN, on Mosaic (head
    review)."""
    from dew.nn.kernels.templates import attention as template, attention_mosaic, attention_triton
    from dew.nn.kernels.templates.hooks import Hook, Side

    queries = keys = 512
    width = band.band_width(1)
    offset = jnp.int32(256 + 255)
    origins = band.band_origins(offset, queries, 1)
    assert int(origins[0, 0]) == 256
    query = jnp.zeros((1, queries, HEADS, WIDTH), jnp.float32)
    key = jnp.zeros((1, keys, KV_HEADS, WIDTH), jnp.float32)
    value = jnp.ones((1, keys, KV_HEADS, WIDTH), jnp.float32)
    values = jnp.full((1, HEADS, queries, width), -jnp.inf, jnp.float32)
    if mainloop == "portable":
        with generation.chosen(attention_mainloop="portable"):
            out = scaled_dot_product_attention(query, key, value, bias=BandBias(values, offset, 1),
                                               implementation="template")
    else:
        hooks = template.Hooks(score=Hook(template.Banded(template.Biased()), (
            Side(values, template.Kind.BAND), Side(origins[:, None, :], template.Kind.QUERY))))
        spans = template.spans(queries, keys, 1)
        run = attention_triton.forward if mainloop == "triton" else attention_mosaic.forward
        # An fp32 call's Mosaic parts are the default precision's alone (`MosaicForward.refusal`).
        with generation.assumed("sm90", interpreted=True), jax.default_matmul_precision("default"):
            out = run(query, key, value, spans, hooks, interpret=True)
    np.testing.assert_array_equal(np.asarray(out), 1.0)


