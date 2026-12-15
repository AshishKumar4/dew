"""Mosaic attention FLOP and hardware work statements (`emission.costed`, `instrumentation`)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from test_attention_mosaic import WGMMA, _pinned

from dew.nn.kernels import generation
from dew.nn.kernels.templates import attention as template, attention_algebra, attention_mosaic, product
from dew.nn.kernels.templates.attention_mosaic_program import TileWalk, stated

pytestmark = pytest.mark.kernel


def _lowered(fn, *arrays, generation_name: str = "sm90"):
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), generation_name)
    with generation.assumed(generation_name), jax.sharding.use_abstract_mesh(mesh):
        return jax.jit(fn).trace(*arrays).lower(lowering_platforms=("cuda",))


def _counted_lowered(lowered) -> tuple[float, float]:
    from dew.nn.kernels.lowered import kernel_launches

    launches = [(call, times) for call, times in kernel_launches(lowered) if call.kind == "mosaic_gpu"]
    assert launches and all(call.flops is not None and call.model_flops is not None for call, _ in launches)
    return (sum((call.model_flops or 0.0) * times for call, times in launches),
            sum((call.flops or 0.0) * times for call, times in launches))


def _counted(fn, *arrays, generation_name: str = "sm90") -> tuple[float, float]:
    return _counted_lowered(_lowered(fn, *arrays, generation_name=generation_name))


# `shared`: the fused backward's two consumers share dQ by its columns (`dq_shared`), its keys whole pairs of
# their blocks; 192 keys bound them apart.
@pytest.mark.parametrize("causal, queries, keys, pairs, shared", [
    (True, 256, 128, 128 * 129 // 2 + 128 * 128, True),
    (True, 64, 192, 64 * 65 // 2, False),
    (False, 64, 192, 64 * 192, False),
], ids=["causal-more-queries", "causal-padded", "full-padded"])
def test_the_mosaic_launches_state_the_models_attention_flops(causal, queries, keys, pairs, shared):
    """Plain, column-blocked, training, and backward Mosaic launches state exact model and hardware FLOPs."""
    from dew.telemetry.instrumentation import hlo_flops

    rows, heads, kv_heads, width, block, consumers = 1, 4, 2, 64, 64, 2
    query = jax.ShapeDtypeStruct((rows, queries, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), jnp.bfloat16)
    spans = template.spans(queries, keys, rows, causal=causal)
    forward = 2 * rows * heads * pairs * (2 * width)
    padded = -(-queries // (consumers * block)) * consumers * block
    walked = sum(block * block for q0 in range(0, padded, block) for k0 in range(0, keys, block)
                 if not causal or k0 < q0 + block)
    # A plain walk issuing each step's products in it (`ahead` False): a fast form's 16-bit walk, which
    # decides no scaling in-kernel, defers its values' product where its registers hold it, its statement the
    # training walk's below.
    pins = (attention_mosaic.Tiles(block, block, 2, consumers, family=WGMMA, ahead=False),
            attention_mosaic.BackwardTiles(block, block, 2, consumers, fused=True, family=WGMMA))
    # Consumers sharing dQ exchange each step's dS: they walk their key blocks together, a block of keys no
    # query of the tile sees beside its partner's.
    stride = consumers * block if shared else block
    read = sum(stride * block for q0 in range(0, queries, block) for k0 in range(0, keys, stride)
               if not causal or k0 < q0 + block)
    issued, backward_issued = 2 * rows * heads * walked * (2 * width), 2 * rows * heads * read * (2 * width)
    def trained(q, k, v):
        return attention_mosaic.forward(q, k, v, spans, residuals=template.Kept.SPLIT)

    def backward(q, k, v, do, saved):
        return attention_mosaic.backward(q, k, v, spans, None, do, residuals=saved)
    with generation.assumed("sm90"), _pinned(*pins):
        residuals = jax.eval_shape(trained, query, key, key)[1:]
        plain = _lowered(lambda q, k, v: attention_mosaic.forward(q, k, v, spans), query, key, key)
    assert _counted_lowered(plain) == (forward, issued)
    whole = hlo_flops(plain.as_text(dialect="hlo"))
    assert whole is not None
    with _pinned(dataclasses.replace(pins[0], columns=width // 2)):
        blocked = hlo_flops(_lowered(lambda q, k, v: attention_mosaic.forward(q, k, v, spans),
                                     query, key, key).as_text(dialect="hlo"))
    assert blocked is not None and (blocked.model, blocked.hardware) == (
        whole.model, whole.hardware + issued // 2)
    # A training walk deferring its PV (`Tiles.ahead`, as it derives here) issues at its first step the step
    # before's product of zero weights (`Slots.previous`'s own slot, unguarded): one more values' product a
    # walking consumer.
    deferred = 2 * rows * heads * (padded // block) * block * block * width
    with _pinned(dataclasses.replace(pins[0], ahead=True), pins[1]):
        assert _counted(trained, query, key, key) == (forward, issued + issued // 2 + deferred)
    with _pinned(*pins):
        assert _counted(backward, query, key, key, query, residuals) == (
            2 * forward, 2 * backward_issued + backward_issued // 2)


def test_an_anchored_rows_walk_counts_its_model_flops_once():
    """A B200's anchored training walk on `tcgen05.rows`, its peaks on its relaunch family's walk
    (`peaks_tiles`), states the model's attention FLOPs once: its peaks launch the logits' products, its walk
    the values'."""
    rows, queries, heads, kv_heads, width = 1, 256, 4, 2, 64
    query = jax.ShapeDtypeStruct((rows, queries, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, queries, kv_heads, width), jnp.bfloat16)
    spans = template.spans(queries, queries, rows, causal=True)
    forward = 2 * rows * heads * (queries * (queries + 1) // 2) * (2 * width)

    def trained(q, k, v):
        return attention_mosaic.forward(q, k, v, spans, residuals=template.Kept.SPLIT)

    pin = attention_mosaic.Tiles(128, 64, 2, 1, family="tcgen05.rows")
    with generation.assumed("sm100"), _pinned(pin):
        assert _counted(trained, query, key, key, generation_name="sm100")[0] == forward


def test_a_two_consumer_rows_walk_counts_each_product_once():
    """A B200's forward on `tcgen05.rows` over two consumers, its issuer issuing both's products a key tile
    and marking each consumer's step (the steps its launch states, `TileWalk.holders`), states its hardware
    FLOPs as its products issue them: each consumer's logits and weighted values once a key tile."""
    rows, queries, keys, heads, width = 1, 512, 256, 2, 64
    query = jax.ShapeDtypeStruct((rows, queries, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, keys, heads, width), jnp.bfloat16)
    spans = template.spans(queries, keys, rows)
    issued = 2 * rows * heads * queries * keys * (2 * width)
    with generation.assumed("sm100"), _pinned(attention_mosaic.Tiles(128, 64, 2, 2, family="tcgen05.rows")):
        assert _counted(lambda q, k, v: attention_mosaic.forward(q, k, v, spans), query, key, key,
                        generation_name="sm100") == (issued, issued)


def test_a_walked_dkv_launch_reads_each_query_tile_its_producer_streams():
    """A B200's walked dK/dV launch (`tcgen05.keys`, its issuer walking beside its two compute warpgroups)
    states its queries' and output cotangents' reads as its producer streams them, each query tile of a key
    block's walk once (`cost.Stated.streamed`), where a walking warpgroup's share of its steps read a third,
    less than either buffer."""
    from test_attention_mosaic import _bound_backward

    from dew.nn.kernels.templates import emission

    rows, tokens, width = 1, 512, 64
    query, key = (jax.ShapeDtypeStruct((rows, tokens, heads, width), jnp.bfloat16) for heads in (2, 1))
    spans = template.spans(tokens, tokens, rows, causal=True)
    tiles = attention_mosaic.BackwardTiles(128, 64, 2, 1, family="tcgen05.queries", dkv_family="tcgen05.keys",
                                           dkv_consumers=2, dkv_blocks=(64, 128))
    with generation.assumed("sm100"):
        op, ba = _bound_backward(query, key, spans)
        traced = jax.make_jaxpr(lambda *args: op._fwd(*args, interpret=False, config=tiles)[0])(*ba.args)
        (dkv,) = (launched for eqn, launched in emission.launched_kernels(traced.jaxpr)
                  if eqn.params.get("name") == "attention_dkv")
    # Each 128-key block's walk from its diagonal's 64-query tile, 8, 6, 4 and 2 of them, on both query heads:
    # the queries' and the output cotangents' streams each read every tile of it, their reads past each
    # buffer's own bytes read again from the L2 (`Work.l2_bytes`, each buffer's rereads), beside any other's.
    streamed = 2 * (8 + 6 + 4 + 2) * 64 * width * query.dtype.itemsize
    assert dkv.work.l2_bytes >= 2 * (streamed - np.prod(query.shape) * query.dtype.itemsize)


def test_common_persistent_and_fp32_mosaic_flops():
    """Common-walk `wgmma.fed` backward, persistent visit counts, and fp32 bf16-part hardware FLOPs."""
    block, width = 64, 64
    q_fed = jax.ShapeDtypeStruct((1, 128, 2, width), jnp.bfloat16)
    k_fed = jax.ShapeDtypeStruct((1, 192, 2, width), jnp.bfloat16)
    sp_fed = template.spans(128, 192, 1, causal=True)
    with generation.assumed("sm90"), _pinned(attention_mosaic.Tiles(block, block, 2, 2, family=WGMMA)):
        saved = jax.eval_shape(lambda q, k, v: attention_mosaic.forward(
            q, k, v, sp_fed, residuals=template.Kept.SPLIT), q_fed, k_fed, k_fed)[1:]
    with _pinned(backward=attention_mosaic.BackwardTiles(block, block, 2, 2, fused=True, family="wgmma.fed")):
        assert _counted(
            lambda q, k, v, do, r: attention_mosaic.backward(q, k, v, sp_fed, None, do, residuals=r),
            q_fed, k_fed, k_fed, q_fed, saved) == (
            2 * 2 * (128 * 129 // 2) * 4 * width, 2 * 2 * (4 * block * block) * 5 * width)

    for form, longest in (("causal", 8 + 6 + 2), ("full", 3 * 8)):
        spec = attention_algebra.Forward(form, 512, ids=False, scale=0.125)
        walk = TileWalk((512, 512), (64, 64), 2)
        plain, persisted = stated(spec, 1, 2, tile_walk=walk), stated(spec, 1, 2, tile_walk=walk, programs=3)
        assert (persisted.steps, persisted.longest, persisted.tiles) == (plain.steps, longest, 8)
        assert (plain.longest, plain.tiles) == (8, None)

    spans = template.spans(256, 256, 1, causal=True)
    def counted(dtype):
        q = jax.ShapeDtypeStruct((1, 256, 4, width), dtype)
        k = jax.ShapeDtypeStruct((1, 256, 2, width), dtype)
        with (jax.default_matmul_precision("default"),
              _pinned(attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA, ahead=False))):
            return _counted(lambda q, k, v: attention_mosaic.forward(q, k, v, spans), q, k, k)

    (model, hardware), (model_fp32, hardware_fp32) = counted(jnp.bfloat16), counted(jnp.float32)
    parts = product.bf16_part_count(accurate=True)
    assert model == model_fp32 == 2 * 4 * (256 * 257 // 2) * 2 * width
    assert hardware_fp32 == len(product.terms(parts, parts)) * hardware
