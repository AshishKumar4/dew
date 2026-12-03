"""A step's score products (`attention_products`, kernel-templates.md §A rows 16a and 25): summed, and
selected by bands of distance, each on par with a reference written over its own products' logits (check 1),
its output and every product's gradients, in the fast and the accurate form, on the template's route and on
the Mosaic mainloop interpreted as an H100's and an A100's."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import traced_attention_terms
from generation_support import INTERPRETS
from reference_error import assert_as_exact, with_gradients

from dew.nn.kernels import generation
from dew.nn.kernels.templates import attention as template, attention_mosaic, attention_products
from dew.nn.precision import float32_einsum

pytestmark = pytest.mark.kernel

SEEDS = 8
TOKENS, HEADS, KV_HEADS, WIDTH = 160, 2, 1, 64
WINDOW = 37
"""A near band no tile's edge: 64- and 32-key tiles each hold keys of both products along it."""
SCALE = WIDTH ** -0.5
FORMS = {"fast": (False, False), "accurate": (True, True)}
"""Each form's `(natural, accurate)`."""


def _draw(products: int, dtype=jnp.bfloat16, *, queries: int = TOKENS, keys: int = TOKENS, batch: int = 1):
    """A draw of `products` queries and keys, a value and the output's cotangent over `batch` rows, unit
    Gaussians by seed."""
    count = keys

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 2 * products + 2)
        laid = [jax.random.normal(stream, (batch, queries, HEADS, WIDTH), jnp.float32).astype(dtype)
                for stream in streams[:products]]
        keys = [jax.random.normal(stream, (batch, count, KV_HEADS, WIDTH), jnp.float32).astype(dtype)
                for stream in streams[products:2 * products]]
        value = jax.random.normal(streams[-2], (batch, count, KV_HEADS, WIDTH), jnp.float32).astype(dtype)
        dout = jax.random.normal(streams[-1], (batch, queries, HEADS, WIDTH), jnp.float32).astype(dtype)
        return (*laid, *keys, value, dout)

    return draw


def _softmax_reference(logits: jax.Array, value: jax.Array, dtype) -> jax.Array:
    """The template reference's softmax over `logits` `[B, H, Q, K]` (`template.reference`): fp32 (fp64 for
    fp64 inputs), the weights rounded to the value's dtype for their product, normalized, rounded to `dtype`;
    a row that sees no key 0."""
    batch, heads, queries, keys = logits.shape
    kv_heads = value.shape[2]
    m = jnp.max(logits, axis=-1, initial=-jnp.inf)
    safe = jnp.where(jnp.isfinite(m), m, 0)
    p = jnp.exp(logits - safe[..., None])
    total = jnp.sum(p, axis=-1)
    grouped = p.reshape(batch, kv_heads, heads // kv_heads, queries, keys).astype(value.dtype)
    acc = float32_einsum("bhgqk,bkhd->bhgqd", grouped, value, precision=template.REFERENCE_PRECISION,
                         preferred_element_type=logits.dtype).reshape(batch, heads, queries, value.shape[-1])
    out = jnp.where(total[..., None] > 0, acc / jnp.where(total > 0, total, 1)[..., None], 0)
    return jnp.swapaxes(out.astype(dtype), 1, 2)


def _banded_reference(spans: template.KeySpans, bands: tuple[int, ...]):
    """`(*queries, *keys, value)`'s attention whose logits are product `p`'s within band `p` of each query's
    index (`attention_products.Banded`), written over each product's logits apart."""
    def reference(*arguments):
        products = len(bands) + 1
        queries, keys, value = arguments[:products], arguments[products:2 * products], arguments[-1]
        logits = [template.scores(query, key, spans, scale=SCALE)
                  for query, key in zip(queries, keys, strict=True)]
        distance = jnp.abs(jnp.arange(queries[0].shape[1])[:, None] - jnp.arange(spans.keys)[None, :])
        chosen = jnp.searchsorted(jnp.asarray(bands), distance, side="left")
        selected = logits[-1]
        for p in reversed(range(products - 1)):
            selected = jnp.where(chosen == p, logits[p], selected)
        return _softmax_reference(selected, value, queries[0].dtype)

    return reference


def _routed(combine, spans: template.KeySpans, form: str, products: int):
    """`attention_products.attend` on the template's route in `form` over `(*queries, *keys, value)`."""
    natural, accurate = FORMS[form]

    def attended(*arguments):
        queries, keys, value = arguments[:products], arguments[products:2 * products], arguments[-1]
        return attention_products.attend(queries, keys, value, spans, combine, scale=SCALE, natural=natural,
                                         accurate=accurate)

    return attended


def _banded_terms(spans: template.KeySpans, combine: attention_products.Banded):
    """The float64 terms of a two-product banded call's output and gradients (`attention_oracle`'s
    `attention_terms` of the call laid out by hand from the bands' own predicate, at the products' scale):
    a row that cancels, a query of one key's dQ among them, held to what it sums, as the template's own
    backward checks hold it; each copy's key and value terms its product's, the value's copies' summed in
    quadrature."""
    def terms(q1, q2, k1, k2, value, dout):
        # The call laid out by hand, each copy's keys those its band's predicate holds, and its queries taken
        # so `attention_terms`' scale at the laid width is the products' (`SCALE`), the query's terms back.
        count = spans.keys
        apart = jnp.abs(jnp.arange(q1.shape[1])[:, None] - jnp.arange(count)[None, :])
        near = jnp.searchsorted(jnp.asarray(combine.bands), apart, side="left") == 0
        seen = template.dense(spans)
        keep = jnp.concatenate([seen & near, seen & ~near], axis=-1)[:, None]
        lift = (2 * WIDTH) ** 0.5 * SCALE
        query = jnp.concatenate([q1, q2], axis=-1) * lift
        key = jnp.concatenate([jnp.pad(k1, ((0, 0), (0, 0), (0, 0), (0, WIDTH))),
                               jnp.pad(k2, ((0, 0), (0, 0), (0, 0), (WIDTH, 0)))], axis=1)
        out, dq, dk, dv = traced_attention_terms(query, key, jnp.concatenate([value] * 2, axis=1), dout, keep)
        dq = dq * lift
        return (out, dq[..., :WIDTH], dq[..., WIDTH:], dk[:, :count, :, :WIDTH], dk[:, count:, :, WIDTH:],
                jnp.sqrt(dv[:, :count] ** 2 + dv[:, count:] ** 2))

    return terms


@INTERPRETS
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("device", ["sm90", "sm80"])
def test_banded_products_are_on_par_on_the_mosaic_mainloop_interpreted(device, form):
    """Two products selected at a near band (`WINDOW`) of a causal call on the Mosaic mainloop, its training
    forward and its backward from its residuals interpreted as `device` runs them, the copies' gradients
    summed back through the selection's layout: on par with the softmax over each key's own product's
    logits (check 1), its walks stepping each copy's tiles its band reaches, both at a tile the band's edge
    cuts."""
    spans = template.spans(TOKENS, TOKENS, 1, causal=True)
    combine = attention_products.Banded((WINDOW,))
    natural, accurate = FORMS[form]
    placeholder = jnp.zeros((1, TOKENS, KV_HEADS, WIDTH), jnp.bfloat16)
    _, _, _, chosen, hooks = attention_products.selected(
        (placeholder,) * 2, (placeholder,) * 2, placeholder, spans, combine)

    def layout(q1, q2, k1, k2, value):
        # The keys' and the value's copies wide, their gradients summed unrounded (`attend`'s).
        wide = [k.astype(jnp.float32) for k in (k1, k2)]
        return attention_products.selected((q1, q2), wide, value.astype(jnp.float32), spans, combine)[:3]

    def ours(q1, q2, k1, k2, value, dout):
        (query, wide_key, wide_values), pull = jax.vjp(layout, q1, q2, k1, k2, value)
        key, values = wide_key.astype(value.dtype), wide_values.astype(value.dtype)
        with generation.assumed(device, interpreted=True):
            # The residuals the route keeps for the form (`attention_route._forward`).
            output = template.takes_output_residuals(hooks, query.dtype, accurate=accurate)
            kept = template.Kept.OUTPUT if output else template.Kept.SPLIT
            out, *residuals = attention_mosaic.forward(query, key, values, chosen, hooks, scale=SCALE,
                                                       natural=natural, residuals=kept, interpret=True)
            grads = attention_mosaic.backward(query, key, values, chosen, hooks, dout, residuals=residuals,
                                              scale=SCALE, natural=natural, accurate=accurate, interpret=True,
                                              rounded=False)
        return out, *pull((grads.query.astype(query.dtype), grads.key, grads.value))

    assert_as_exact(jax.jit(ours), jax.jit(with_gradients(_banded_reference(spans, combine.bands))), _draw(2),
                    f"banded products on the Mosaic mainloop {device} {form}", seeds=SEEDS,
                    terms=_banded_terms(spans, combine))


@pytest.mark.parametrize("bands", [(), (8, 8), (16, 4), (-1,)])
def test_a_banded_combine_refuses_bands_whose_products_would_share_keys(bands):
    """A banded combine's bands are distances that increase, so its products' keys are each one product's:
    bands that repeat, fall or are negative (or none) are refused where they are stated."""
    with pytest.raises(ValueError):
        attention_products.Banded(bands)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("combine", "split"), [("sum", "batch"), ("banded", "batch"), ("banded", "width")])
def test_products_placed_apart_on_an_explicit_mesh_join_as_one_call(combine, split):
    """Two products' queries and keys on a 2-device Explicit mesh, the first's split along the batch (or
    along a width of 2 beside the second's 1) and the second's replicated (row 14237: JAX refusing their
    join; batch 25's head review: a split width the banded keys' padding left indivisible): the one call's
    query, key and value they join into (`summed`'s, `selected`'s under `Banded((3,))`) those of the
    products on one device, a batch split kept (`sharding.placed_alike`), and each operand's gradient
    through them its own on one device, placed as its operand is. The call itself runs per shard, as every
    attention call on a mesh does (`dew.nn.attention`'s `on_attention_shards`)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    spans = template.spans(16, 16, 2, causal=True)
    streams = jax.random.split(jax.random.key(14237), 5)
    widths = (8, 8) if split == "batch" else (2, 1)
    q1, q2 = (jax.random.normal(stream, (2, 16, 2, width), jnp.float32)
              for stream, width in zip(streams[:2], widths, strict=True))
    k1, k2 = (jax.random.normal(stream, (2, 16, 1, width), jnp.float32)
              for stream, width in zip(streams[2:4], widths, strict=True))
    value = jax.random.normal(streams[4], (2, 16, 1, 8), jnp.float32)

    def joined(q1, q2, k1, k2, value):
        if combine == "sum":
            return (*attention_products.summed((q1, q2), (k1, k2)), value)
        return attention_products.selected((q1, q2), (k1, k2), value, spans,
                                           attention_products.Banded((3,)))[:3]

    operands = (q1, q2, k1, k2, value)
    out, pull = jax.vjp(joined, *operands)
    cotangents = tuple(jnp.arange(x.size, dtype=x.dtype).reshape(x.shape) for x in out)
    grads = pull(cotangents)
    first = P("data") if split == "batch" else P(None, None, None, "data")
    specs = (first, P(), first, P(), first if split == "batch" else P())
    with jax.set_mesh(mesh):
        placed = [jax.device_put(x, NamedSharding(mesh, spec))
                  for x, spec in zip(operands, specs, strict=True)]
        placed_out, placed_pull = jax.vjp(joined, *placed)
        placed_grads = placed_pull(tuple(jax.device_put(x, found.sharding)
                                         for x, found in zip(cotangents, placed_out, strict=True)))
    for found, expected in zip(placed_out, out, strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
    if split == "batch":
        assert all(jax.typeof(found).sharding.spec == jax.typeof(placed[0]).sharding.spec
                   for found in placed_out)
    for grad, placed_grad, operand in zip(grads, placed_grads, placed, strict=True):
        np.testing.assert_array_equal(np.asarray(placed_grad), np.asarray(grad))
        assert jax.typeof(placed_grad).sharding.spec == jax.typeof(operand).sharding.spec


def test_the_mosaic_mainloop_declines_narrow_queries_and_keys_over_wide_values():
    """A banded call's mix the other way, bf16 queries and keys over fp32 values: the Mosaic forward and
    backward each decline it (`attention_mosaic_program.mixed_operands`: their rings stage the values in
    the query's dtype), so the route takes a mainloop that reads each operand in its own (train 1379's
    P-F2 review)."""
    spans = template.spans(TOKENS, TOKENS, 1, causal=True)
    query = jnp.zeros((1, TOKENS, HEADS, WIDTH), jnp.bfloat16)
    key = jnp.zeros((1, TOKENS, KV_HEADS, WIDTH), jnp.bfloat16)
    value = jnp.zeros((1, TOKENS, KV_HEADS, WIDTH), jnp.float32)
    with generation.assumed("sm90"):
        assert attention_mosaic.forward_declined(query, key, value, spans, template.Hooks(),
                                                 residuals=template.Kept.NONE) is not None
        residuals = attention_mosaic.forward(query, key, value.astype(jnp.bfloat16), spans, template.Hooks(),
                                             residuals=template.Kept.SPLIT, interpret=True)[1:]
        assert attention_mosaic.backward_declined(query, key, value, spans, template.Hooks(), query,
                                                  residuals=tuple(residuals)) is not None


def test_a_mixed_banded_call_takes_the_plain_jax_mainloop_on_a_gpu():
    """A banded call of bf16 queries and keys over fp32 values, forward and backward, on an H100: the same
    to the bit as on the host's plain-JAX mainloop, the Mosaic and Triton mainloops each declining its
    mixed operands (`mixed_operands`, `attention_triton._holding`'s `_eligible`), where Triton's backward
    took them and narrowed the wider one (train 1389's P1)."""
    spans = template.spans(16, 16, 1, causal=True)
    rng = np.random.default_rng(0)
    query = jnp.asarray(rng.standard_normal((1, 16, 2, 16)), jnp.bfloat16)
    key = jnp.asarray(rng.standard_normal((1, 16, 1, 16)), jnp.bfloat16)
    value = jnp.asarray(rng.standard_normal((1, 16, 1, 16)), jnp.float32)
    dout = jnp.asarray(rng.standard_normal((1, 16, 2, 16)), jnp.float32)

    def run():
        def attended(query, key, value):
            return attention_products.attend((query, query), (key, key), value, spans,
                                             attention_products.Banded((2,)))

        out, pull = jax.vjp(attended, query, key, value)
        return out, pull(dout.astype(out.dtype))

    host = run()
    # A compiling H100's route (not interpreted: an interpreted one stays on the host's mainloop), which
    # takes neither GPU mainloop here, so the call runs on the host.
    with generation.assumed("sm90"):
        gpu = run()
    for found, expected in zip(jax.tree.leaves(gpu), jax.tree.leaves(host), strict=True):
        np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(expected, np.float32))


@pytest.mark.mesh(devices=2)
def test_an_auto_meshs_operand_joins_an_explicit_meshs_on_the_explicit_mesh():
    """A key split along its width on a 2-device Explicit mesh and another on an Auto mesh of the same
    devices (its entries read as replicated), joined along their width (`sharding.concatenated`): the width
    joined whole, both on the Explicit mesh, where the Auto mesh's key, its entries those of the target, was
    left on its own mesh and the join refused two meshes (batch 25's review, row 14279)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.nn import sharding

    devices = jax.devices()[:2]
    explicit = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=devices)
    auto = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=devices)
    first = jnp.arange(32, dtype=jnp.float32).reshape(2, 16)
    second = 100 + jnp.arange(16, dtype=jnp.float32).reshape(2, 8)
    other = jax.device_put(second, NamedSharding(auto, P()))
    with jax.set_mesh(explicit):
        split = jax.device_put(first, NamedSharding(explicit, P(None, "data")))
        joined = sharding.concatenated([split, other], axis=1)
    np.testing.assert_array_equal(np.asarray(joined), np.concatenate([first, second], axis=1))
    assert jax.typeof(joined).sharding.mesh == jax.typeof(split).sharding.mesh


