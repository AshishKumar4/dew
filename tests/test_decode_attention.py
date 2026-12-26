"""Decode step attention: grouped-query routing onto Rime's attention, reference arithmetic fallbacks,
tensor-axis sharding, and GPU-tier decode/flash/cuDNN parity cells."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import ahead_on_the_host
from arm_store import ShapedAlike
from attention_oracle import attention_on_par
from contract_support import normal_drawn
from reference_error import FEWEST_SEEDS, assert_as_exact
from sharded import assert_runs_per_shard

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.attention_masks import with_key_lengths
from dew.nn.decode_geometry import folded_attention
from dew.nn.kernels.generation import chosen

BLOCK = 32
"""The keys a dense cache's lengths are drawn about: one, a block, a block and one, past it."""

pytestmark = pytest.mark.kernel

SINKS = (0.5, -1.0, 2.0, -3.0)
SINK_SEEDS = 256
CUDNN_DECODE_SEEDS = 8


def dense_operands(dtype, windowed=False, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    capacity = 32 * BLOCK
    lengths = jnp.asarray([1, BLOCK, BLOCK + 1, 77, capacity], jnp.int32)
    rows = lengths.shape[0]
    query = jnp.asarray(rng.normal(size=(rows, 4, 2, 256)), dtype)
    key = jnp.asarray(rng.normal(size=(rows, capacity, 2, 256)) * 0.3, dtype)
    value = jnp.asarray(rng.normal(size=(rows, capacity, 2, 256)), dtype)
    starts = jnp.asarray([0, 3, 1, 40, capacity - 300] if windowed else [0] * rows, jnp.int32)
    return query, key, value, lengths, *((starts,) if windowed else ())


def grouped_case(dtype):
    _, key, value, lengths = dense_operands(dtype)
    query = jnp.asarray(np.random.default_rng(1).normal(size=(key.shape[0], 2, 4, key.shape[-1])), dtype)
    return query, key, value, lengths


def decode_step(lengths):
    def attended(query, key, value):
        return scaled_dot_product_attention(query, key, value, key_value_seq_lengths=lengths)

    def folded(query, key, value):
        return folded_attention(query, key, value, with_key_lengths(None, lengths, key.shape[-3]))

    return attended, folded


def a_decode_call_naming_cudnn_differentiates_under_deterministic_ops():
    """GPU cell (`test_gpu_attention_kernels.py`): cuDNN decode VJP holds Check 1 under deterministic ops."""
    lengths = np.asarray([512, 300], np.int32)

    def gradients(implementation):
        def attend(query, key, value):
            out = scaled_dot_product_attention(query, key, value, key_value_seq_lengths=lengths,
                                               implementation=implementation)
            return out.astype(jnp.float32).sum()

        return jax.jit(jax.grad(attend, argnums=(0, 1, 2)))

    @ShapedAlike
    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 3)
        return tuple(jax.random.normal(stream, shape, jnp.bfloat16)
                     for stream, shape in zip(streams, ((2, 1, 8, 64), (2, 512, 8, 64), (2, 512, 8, 64)),
                                              strict=True))

    assert_as_exact(gradients("cudnn"), gradients("reference"), draw, "cuDNN decode under deterministic ops",
                    seeds=CUDNN_DECODE_SEEDS)


def a_decode_steps_sinks_take_their_gradient_and_tangent_through_the_dispatch(softcap):
    """GPU cell (`test_gpu_attention_kernels.py`): grouped decode sink gradient & tangent hold Check 1, an
    fp32 call declaring IEEE fp32 products (`float32`) as its reference does: its launches' products and
    their meaning's, whose derivative the sinks' is, at the highest (`attention_rime.decode`). At the
    default a decode on the forward's tiles takes TF32's, which no fp32 reference holds."""
    with ahead_on_the_host(wherever=True):
        query, key, value, lengths = grouped_case(jnp.float32)
        sinks = jnp.asarray(SINKS, jnp.float32)

    def derivatives(implementation, precision):
        def attend(q, k, v, s):
            return scaled_dot_product_attention(q, k, v, sinks=s, softcap=softcap,
                                                key_value_seq_lengths=lengths, implementation=implementation)

        def both(q, k, v, s):
            with jax.default_matmul_precision(precision):
                grad = jax.grad(lambda s_: jnp.sum(attend(q, k, v, s_) ** 2))(s)
                tangent = jax.jvp(lambda s_: attend(q, k, v, s_), (s,), (jnp.ones_like(s),))[1]
            return grad, tangent

        return both

    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 4)
        return (jax.random.normal(streams[0], query.shape, jnp.float32),
                jax.random.normal(streams[1], key.shape, jnp.float32) * 0.3,
                jax.random.normal(streams[2], value.shape, jnp.float32),
                jax.random.normal(streams[3], sinks.shape, jnp.float32) * 2.0)

    assert_as_exact(jax.jit(derivatives("auto", "float32")), jax.jit(derivatives("reference", "float32")),
                    draw, f"the sinks' derivatives through the decode kernel, softcap {softcap}",
                    seeds=SINK_SEEDS)


def flash_reads_a_cache_calls_documents_as_exactly_as_jax_nn_reads_its_mask(
        without_deterministic_ops, window):
    """GPU cell (`test_gpu_attention.py`): FlashAttention over cache `CrossDocuments` matches xla mask."""
    from dew.nn.attention_masks import causal_attention_mask
    from dew.nn.documents import CrossDocuments

    with jax.default_device(jax.devices("cpu")[0]):
        held = np.array([0, 3, 7, 5])
        valid = np.array([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0],
                          [1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0]], bool)
        positions = jnp.asarray(np.where(valid, held[:, None] + np.cumsum(valid, axis=1) - 1, -1), jnp.int32)
        filled = jnp.asarray(np.arange(16)[None, :] < (held + valid.sum(axis=1))[:, None])
        mask = causal_attention_mask(positions, 16, window, key_valid=filled)
        documents = CrossDocuments(jnp.asarray(positions >= 0, jnp.int32), jnp.asarray(filled, jnp.int32))
        real = jnp.asarray(positions >= 0)[:, :, None, None]
    keep = np.asarray(mask) & (np.asarray(positions) >= 0)[:, None, :, None]

    def draw(seed):
        rng = np.random.default_rng([8, seed])
        q, k, v = (jnp.asarray(rng.normal(size=(4, length, 2, 64)), jnp.bfloat16) for length in (6, 16, 16))
        return q, k, v, jnp.where(real, jnp.asarray(rng.normal(size=(4, 6, 2, 64)), jnp.bfloat16), 0)

    def flash(query, key, value):
        with chosen(attention="flash"):
            return scaled_dot_product_attention(query, key, value, implementation="flash", causal=True,
                                                sliding_window=window, segment_ids=documents, max_segments=1)

    def plain(query, key, value):
        return jnp.where(real, jax.nn.dot_product_attention(
            query, key, value, mask=mask, implementation="xla"), 0)

    attention_on_par(flash, plain, draw, f"flash over a cache call's documents, window {window}", keep=keep)


def test_a_grouped_query_in_its_own_layout_reaches_rime():
    """Grouped decode query lowers for CUDA and routes to Rime's attention on Ampere and Hopper."""
    from dew.nn.attention import resolve_implementation
    from dew.nn.kernels.generation import assumed, gpu_mesh

    query = jax.ShapeDtypeStruct((2, 1, 4, 64), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, 64, 2, 64), jnp.bfloat16)
    for gen in ("sm80", "sm90"):
        mesh = gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), gen)
        with assumed(gen), jax.sharding.use_abstract_mesh(mesh):
            jax.jit(decode_step(jnp.asarray([1, 20], jnp.int32))[0]).trace(query, key, key).lower(
                lowering_platforms=("cuda",))
            grouped = jnp.zeros((2, 2, 2, 64), jnp.bfloat16)
            route = resolve_implementation("auto", grouped, jnp.zeros(key.shape, key.dtype),
                                           key_value_seq_lengths=jnp.asarray([1, 20]))
            assert route.kernel == "rime", (gen, route)


def test_key_starts_keep_the_arithmetic_auto_is_asked_for_where_the_decode_kernel_would_run():
    """A decode step the decode kernel takes no launch of falls back whole: one of reference-only softmax or
    precision options, and one on fp32 heads, whose launch reads neither key starts nor values within the
    keys (each raised as it was traced, on a GPU whose fp32 decodes are Rime's)."""
    from dew.nn.attention import KeyColumns, resolve_implementation
    from dew.nn.kernels.generation import assumed

    lengths, starts = jnp.asarray([2, 40, 64], jnp.int32), jnp.asarray([1, 8, 0], jnp.int32)
    keys = jnp.arange(64)
    draw = normal_drawn(6, (3, 1, 4, 16), (3, 64, 2, 16), (3, 64, 2, 16))
    highest = (jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT)
    for label, target, columns, options in (("softmax", "sm80", None, {"force_fp32_for_softmax": False}),
                                            ("precision", "sm80", None, {"precision": highest}),
                                            ("fp32 starts", "sm100", None, {}),
                                            ("fp32 values within keys", "sm100", 8, {})):
        first = starts if columns is None else jnp.zeros_like(starts)
        kept = ((keys >= first[:, None]) & (keys < lengths[:, None]))[:, None, None, :]

        def by_lengths(q, k, v, target=target, columns=columns, opts=options):
            with assumed(target):
                return scaled_dot_product_attention(
                    q, k, v if columns is None else KeyColumns(columns), key_value_seq_lengths=lengths,
                    key_value_seq_starts=starts if columns is None else None, **opts)

        def by_mask(q, k, v, target=target, columns=columns, opts=options, kept=kept, **named):
            with assumed(target):
                return scaled_dot_product_attention(q, k, v if columns is None else k[..., :columns],
                                                    mask=kept, **opts, **named)

        assert_as_exact(by_lengths, by_mask, draw, f"a decode of whole fallback ({label})", seeds=8,
                        truth_fn=functools.partial(by_mask, opts={}, implementation="reference"))
    # The same fp32 heads by their lengths alone, each value an operand of its own, are that kernel's.
    query, key, value = draw(0)
    with assumed("sm100"):
        route = resolve_implementation("auto", query, key, value=value, key_value_seq_lengths=lengths)
    assert route.kernel == "rime", route


def test_a_decode_step_stating_fp32_products_takes_rimes_decode_under_a_runs_tf32():
    """A forced decode honors the call's precision even when it overrides the run's in either direction.
    A specified narrowing algorithm still requires the reference arithmetic."""
    from dew.nn.attention import resolve_implementation
    from dew.nn.kernels import selection
    from dew.nn.kernels.generation import assumed

    lengths = jnp.asarray([2, 40, 64], jnp.int32)
    query, key = jnp.zeros((3, 1, 4, 16), jnp.float32), jnp.zeros((3, 64, 2, 16), jnp.float32)

    def route(precision):
        return resolve_implementation("auto", query, key, key_value_seq_lengths=lengths,
                                      precision=precision, published=False)

    with assumed("sm100"), chosen(decode="rime"):
        with jax.default_matmul_precision("tensorfloat32"):
            assert route(jax.lax.Precision.HIGHEST).kernel == route(None).kernel == "rime"
        with jax.default_matmul_precision("highest"):
            assert route(jax.lax.Precision.HIGH).kernel == route(None).kernel == "rime"
            with pytest.raises(selection.KernelRefused):
                route(jax.lax.DotAlgorithmPreset.BF16_BF16_F32)


def test_a_decode_step_holding_each_querys_own_sinks_takes_rimes_decode():
    """A decode step whose sinks are each query's own (`[B, T, H]`, a projected sink's), on an H100: Rime's
    decode takes it, its launch folding them a query at a time (`composites.attention_decode_direct`'s
    `sinks`), and it computes as the reference path does (check 1)."""
    from dew.nn.attention import resolve_implementation
    from dew.nn.kernels.generation import assumed
    from dew.nn.kernels.lowered import kernel_calls

    lengths = jnp.asarray([3, 40, 64], jnp.int32)
    draw = normal_drawn(19, (3, 1, 4, 64), (3, 64, 2, 64), (3, 64, 2, 64), (3, 1, 4), dtype=jnp.bfloat16)

    def decoded(query, key, value, sinks, **named):
        with assumed("sm90"):
            return scaled_dot_product_attention(query, key, value, sinks=sinks, key_value_seq_lengths=lengths,
                                                **named)

    query, key, value, sinks = draw(0)
    with assumed("sm90"):
        route = resolve_implementation("auto", query, key, value=value, sinks=sinks,
                                       key_value_seq_lengths=lengths)
        lowered = jax.jit(decoded).trace(query, key, value, sinks).lower(lowering_platforms=("cuda",))
    assert route.kernel == "rime", route
    launched = {call.name for call in kernel_calls(lowered) if call.kind == "rime"}
    assert any("decode" in name for name in launched), launched
    assert_as_exact(decoded, functools.partial(decoded, implementation="reference"), draw,
                    "a decode of each query's own sinks", seeds=8)


@pytest.mark.parametrize("heads, kv_heads", [(32, 8), (48, 4), (36, 2)])
def test_a_work_lists_item_fills_a_tile_of_rimes_decode(heads, kv_heads):
    """The queries a serving step's work list gives an item (`decode_tile`), at the heads of a key head the
    launch's tile packs, are the tile's rows, whether the heads over a key head are a power of two or not: 36
    over 2 took items of 7 queries where a tile holds 64. On the vector kernels, which an fp32 step takes, an
    item holds a row's every query, fewer than the heads over a key head included."""
    import rime

    from dew._rime.rows_dispatch import target_sm
    from dew.nn.attention_rime import decode_tile
    from dew.nn.kernels.generation import assumed

    with assumed("sm90"):
        sm = target_sm()
    plan = rime.codegen_plan_attention_launch(sm, 1, 256, 1024, heads, kv_heads, 128, value_dim=128,
                                              kind="decode_direct", dtype="bfloat16", mask="full")
    item = decode_tile(sm, 256, 1024, heads, kv_heads, 128, 128, "bfloat16", 0, softcap=False, sinks=False)
    assert item * plan["gqa_group_tile"] == plan["block_q"], (item, plan)
    assert decode_tile(sm, 2, 1024, heads, kv_heads, 128, 128, "float32", 0, softcap=False, sinks=False) == 2


@pytest.mark.mesh(devices=2)
def test_a_grouped_query_keeps_the_tensor_axis_split_and_lowers_for_gpu():
    """Grouped decode splits FLOPs across a 2-device tensor axis (`kv_heads=2,1`) and lowers for GPU."""
    from jax.sharding import PartitionSpec

    from dew.nn.kernels.generation import assumed, gpu_mesh
    from dew.training import MeshSpec

    lengths = jnp.asarray([5, 32], jnp.int32)
    mesh = MeshSpec(tensor=2).build(jax.devices()[:2])

    def attend(query, key, value):
        return scaled_dot_product_attention(query, key, value, implementation="reference",
                                            key_value_seq_lengths=lengths)

    def flops(compiled):
        analysis = compiled.cost_analysis()
        return (analysis[0] if isinstance(analysis, list) else analysis)["flops"]

    for kv_heads, seeds in ((2, 16), (1, FEWEST_SEEDS)):
        def draw(seed, kv_heads=kv_heads):
            rng = np.random.default_rng([4, seed])
            return tuple(jnp.asarray(rng.normal(size=shape), jnp.float32)
                         for shape in ((2, 1, 8, 32), (2, 32, kv_heads, 32), (2, 32, kv_heads, 32)))

        specs = [PartitionSpec(None, None, "tensor") if op.shape[2] % 2 == 0 else PartitionSpec()
                 for op in draw(0)]
        split = assert_runs_per_shard(attend, draw, specs, mesh,
                                      f"lone query 8/{kv_heads} split over tensor", seeds=seeds,
                                      truth_fn=attend)
        assert flops(split) <= 0.6 * flops(jax.jit(attend).lower(*draw(0)).compile())

    q_s = jax.ShapeDtypeStruct((2, 1, 8, 64), jnp.bfloat16)
    k_s = jax.ShapeDtypeStruct((2, 256, 1, 64), jnp.bfloat16)
    for gen in ("sm80", "sm90"):
        gmesh = gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:2]), ("tensor",)), gen)
        with assumed(gen), jax.sharding.use_abstract_mesh(gmesh):
            jax.jit(decode_step(jnp.asarray([1, 20], jnp.int32))[0]).trace(q_s, k_s, k_s).lower(
                lowering_platforms=("cuda",))


