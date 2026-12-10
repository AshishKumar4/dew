"""A decode step's attention against jax.nn's xla attention, from float64: the folded form over a cache's
own layout (`folded_attention`), the template's decode the decode selector takes by default, the paged
kernel through each row's page table (`dew.nn.kernels.decode_attention`), and their derivatives, which are
the folded attention's. What runs on CUDA skips elsewhere; the derivatives' lowering for a GPU runs on any
host."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import ahead_on_the_host
from attention_oracle import attention_on_par, exact_attention
from contract_support import normal_drawn
from generation_support import COMPILES_ON_CPU
from reference_error import FEWEST_SEEDS, assert_as_exact
from sharded import assert_runs_per_shard

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.attention_masks import with_key_lengths
from dew.nn.decode_geometry import folded_attention
from dew.nn.kernels import decode_attention, decode_launch
from dew.nn.kernels.generation import chosen

pytestmark = pytest.mark.kernel


def dense_operands(dtype, windowed=False, seed: int = 0) -> tuple:
    """Rows reading 1 key (an idle slot), a block's worth, one past it, 77 keys and the whole capacity
    of 32 blocks, at Qwen3.5-0.8B's widths (4 query positions over 2 key heads of 256): the queries, keys,
    values and lengths, and with `windowed` the rows' starts within a block, at one, mid-row and a window of
    300 keys before a full row's end, as a sliding window's decode reads them; their values drawn by
    `seed`, the rows' lengths and starts the same at every seed."""
    rng = np.random.default_rng(seed)
    capacity = 32 * decode_attention.BLOCK
    lengths = jnp.asarray([1, decode_attention.BLOCK, decode_attention.BLOCK + 1, 77, capacity], jnp.int32)
    rows = lengths.shape[0]
    query = jnp.asarray(rng.normal(size=(rows, 4, 2, 256)), dtype)
    key = jnp.asarray(rng.normal(size=(rows, capacity, 2, 256)) * 0.3, dtype)
    value = jnp.asarray(rng.normal(size=(rows, capacity, 2, 256)), dtype)
    starts = jnp.asarray([0, 3, 1, 40, capacity - 300] if windowed else [0] * rows, jnp.int32)
    return query, key, value, lengths, *((starts,) if windowed else ())


SINKS = (0.5, -1.0, 2.0, -3.0)
"""Four query heads' sink logits, around and past the rows' logits' scale."""
SOFTCAP = 0.5
"""A softcap near the scaled logits' spread, where `tanh` bends them."""


def grouped_case(dtype):
    """`dense_operands`' keys, lengths and capacity under 2 query positions of 4 query heads, a key head's
    pair reading it as gpt-oss's 64 read their 8."""
    _, key, value, lengths = dense_operands(dtype)
    query = jnp.asarray(np.random.default_rng(1).normal(size=(key.shape[0], 2, 4, key.shape[-1])), dtype)
    return query, key, value, lengths


SINK_SEEDS = 256
"""The sinks' gradient and tangent site's declared draws: `seeds_for` of its reference over this draw gives
256 on an H100, either cap."""


CUDNN_DECODE_SEEDS = 8
"""Check 1's declared draws for the cuDNN decode differentiated under deterministic ops (unsized)."""


def a_decode_call_naming_cudnn_differentiates_under_deterministic_ops():
    """A bf16 call of one query over its keys' lengths naming cuDNN, differentiated on this GPU under the
    lane's deterministic ops: its gradients, cuDNN's own backward's, are on par (check 1) with the reference
    path's. XLA's cuDNN attention backward failed under those ops before Dew's JAX build 0.12.0.1.post74 (a
    cached compile lost its deterministic configuration, openxla/xla#46500)."""
    # A host constant, so its GPU tier part's prepare computes nothing before its site (row 8074).
    lengths = np.asarray([512, 300], np.int32)

    def gradients(implementation):
        def attend(query, key, value):
            out = scaled_dot_product_attention(query, key, value, key_value_seq_lengths=lengths,
                                               implementation=implementation)
            return out.astype(jnp.float32).sum()
        return jax.jit(jax.grad(attend, argnums=(0, 1, 2)))

    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 3)
        return tuple(jax.random.normal(stream, shape, jnp.bfloat16)
                     for stream, shape in zip(streams, ((2, 1, 8, 64), (2, 512, 8, 64), (2, 512, 8, 64)),
                                              strict=True))

    assert_as_exact(gradients("cudnn"), gradients("reference"), draw, "cuDNN decode under deterministic ops",
                    seeds=CUDNN_DECODE_SEEDS)


def a_decode_steps_sinks_take_their_gradient_and_tangent_through_the_dispatch(softcap):
    """A grouped decode step with sinks through Dew's attention (`scaled_dot_product_attention`), the sinks
    an operand of its derivative: on a GPU its gradient and tangent with respect to them are on par with the
    reference path's (check 1, `assert_as_exact`), over draws of the step's queries, keys, values and sinks
    at its lengths, whatever kernel runs them."""
    # Made on the host: a GPU tier prepare's compile-only GPU computes nothing.
    with ahead_on_the_host(wherever=True):
        query, key, value, lengths = grouped_case(jnp.float32)
        sinks = jnp.asarray(SINKS, jnp.float32)

    def derivatives(implementation, precision):
        def attend(query, key, value, sinks):
            return scaled_dot_product_attention(
                query, key, value, sinks=sinks, softcap=softcap, key_value_seq_lengths=lengths,
                implementation=implementation)

        def both(query, key, value, sinks):
            with jax.default_matmul_precision(precision):
                grad = jax.grad(lambda sinks: jnp.sum(attend(query, key, value, sinks) ** 2))(sinks)
                tangent = jax.jvp(lambda sinks: attend(query, key, value, sinks), (sinks,),
                                  (jnp.ones_like(sinks),))[1]
            return grad, tangent
        return both

    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 4)
        return (jax.random.normal(streams[0], query.shape, jnp.float32),
                jax.random.normal(streams[1], key.shape, jnp.float32) * 0.3,
                jax.random.normal(streams[2], value.shape, jnp.float32),
                jax.random.normal(streams[3], sinks.shape, jnp.float32) * 2.0)

    assert_as_exact(jax.jit(derivatives("auto", "default")), jax.jit(derivatives("reference", "float32")),
                    draw, f"the sinks' derivatives through the decode kernel, softcap {softcap}",
                    seeds=SINK_SEEDS)


def decode_step(lengths):
    """fp32 attention of a decode step's grouped query (`decode_geometry.grouped_query`) over key
    lengths through the decode selector's default on a GPU, the template's decode
    (`attention_kernels._decode_preferred`), and the folded attention it stands in for over the prefix
    those lengths mean."""
    def attended(query, key, value):
        return scaled_dot_product_attention(query, key, value, key_value_seq_lengths=lengths)

    def folded(query, key, value):
        return folded_attention(query, key, value, with_key_lengths(None, lengths, key.shape[-3]))

    return attended, folded


@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_grouped_query_in_its_own_layout_reaches_the_template(generation):
    """A decode step's query of 4 heads over 2 key heads, called in the layer's own `[B, 1, N, D]`
    layout with key lengths: the core reads each key head's query heads as its query positions
    (`decode_geometry.grouped_query`), whose call the template's decode takes by default
    (`attention_kernels._decode_preferred`), lowered for the GPU on this CPU."""
    from dew.nn.attention import resolve_implementation
    from dew.nn.kernels.generation import assumed, gpu_mesh

    query = jax.ShapeDtypeStruct((2, 1, 4, 64), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, 64, 2, 64), jnp.bfloat16)

    mesh = gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(decode_step(jnp.asarray([1, 20], jnp.int32))[0]).trace(query, key, key).lower(
            lowering_platforms=("cuda",))
        grouped = jnp.zeros((2, 2, 2, 64), jnp.bfloat16)
        route = resolve_implementation("auto", grouped, jnp.zeros(key.shape, key.dtype),
                                       key_value_seq_lengths=jnp.asarray([1, 20]))
        assert route.kernel == "template", route


STARTS_SEEDS = 8
"""Key starts under reference arithmetic: declared check-1 seeds, sized by `seeds_for` paired."""


@pytest.mark.parametrize("options", [{"force_fp32_for_softmax": False},
                                     {"precision": (jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT)}],
                         ids=["softmax", "precision"])
def test_key_starts_keep_the_arithmetic_auto_is_asked_for_where_the_decode_kernel_would_run(options):
    """A lone grouped query of decode-kernel widths over key starts and lengths alone, traced as on
    an A100, asking for arithmetic only the reference path performs (an fp32 softmax's absence, or a
    precision a pair of levels states, which no fused kernel's configuration names:
    `attention.reference_only`): 'auto' takes the reference path, not the decode kernel (which
    refused the options by name), and is on par with the one-mask form over drawn inputs (check 1,
    the truth the reference path's float64 run); the grouped query sums in another order."""
    from dew.nn.kernels.generation import assumed

    lengths, starts = jnp.asarray([2, 40, 64], jnp.int32), jnp.asarray([1, 8, 0], jnp.int32)
    keys = jnp.arange(64)
    kept = ((keys >= starts[:, None]) & (keys < lengths[:, None]))[:, None, None, :]

    draw = normal_drawn(6, (3, 1, 4, 16), (3, 64, 2, 16), (3, 64, 2, 16))

    def by_starts(query, key, value):
        with assumed("sm80"):
            return scaled_dot_product_attention(query, key, value, key_value_seq_lengths=lengths,
                                                key_value_seq_starts=starts, **options)

    def by_mask(query, key, value):
        with assumed("sm80"):
            return scaled_dot_product_attention(query, key, value, mask=kept, **options)

    assert_as_exact(by_starts, by_mask, draw, "starts under reference arithmetic", seeds=STARTS_SEEDS,
                    truth_fn=lambda q, k, v: scaled_dot_product_attention(q, k, v, mask=kept,
                                                                          implementation="reference"))


TENSOR_SPLIT_SEEDS = {2: 16, 1: FEWEST_SEEDS}
"""The tensor-split lone query's declared seeds for check 1 by its key heads, sized by `seeds_for`."""


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("kv_heads", [2, 1])
def test_a_grouped_query_keeps_the_tensor_axis_split(kv_heads):
    """Over a tensor axis of two, a lone query of 8 heads over 2 key heads, or over 1 that the core
    repeats to the axis's 2 as each shard would hold it, is grouped per shard: each device's program
    does half the work of the call off the mesh, by XLA's own count on the reference path (no Pallas
    call, whose work XLA does not count), and attends on par with that call (check 1)."""
    from jax.sharding import PartitionSpec

    from dew.training import MeshSpec

    lengths = jnp.asarray([5, 32], jnp.int32)

    def draw(seed):
        rng = np.random.default_rng([4, seed])
        return tuple(jnp.asarray(rng.normal(size=shape), jnp.float32)
                     for shape in ((2, 1, 8, 32), (2, 32, kv_heads, 32), (2, 32, kv_heads, 32)))

    def attend(query, key, value):
        return scaled_dot_product_attention(query, key, value, implementation="reference",
                                            key_value_seq_lengths=lengths)

    def flops(compiled):
        analysis = compiled.cost_analysis()
        return (analysis[0] if isinstance(analysis, list) else analysis)["flops"]

    mesh = MeshSpec(tensor=2).build(jax.devices()[:2])
    specs = [PartitionSpec(None, None, "tensor") if operand.shape[2] % 2 == 0 else PartitionSpec()
             for operand in draw(0)]
    split = assert_runs_per_shard(attend, draw, specs, mesh,
                                  f"a lone query of 8 heads over {kv_heads} split over tensor",
                                  seeds=TENSOR_SPLIT_SEEDS[kv_heads], truth_fn=attend)
    assert flops(split) <= 0.6 * flops(jax.jit(attend).lower(*draw(0)).compile())


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_grouped_query_over_one_key_head_reaches_the_decode_kernel_on_each_tensor_shard(generation):
    """Lowered for the GPU over a tensor axis of two, a lone query of 8 heads over a single key head,
    which the core repeats to the axis's two, reaches the decode kernel, which reads each row's keys
    to its length alone, on each shard's group."""
    from dew.nn.kernels.generation import assumed, gpu_mesh

    query = jax.ShapeDtypeStruct((2, 1, 8, 64), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, 256, 1, 64), jnp.bfloat16)

    mesh = gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:2]), ("tensor",)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(decode_step(jnp.asarray([1, 20], jnp.int32))[0]).trace(query, key, key).lower(
            lowering_platforms=("cuda",))


DECODE_DERIVATIVE_SEEDS = 8
"""The decode kernel's derivatives' declared check-1 seeds, sized by `seeds_for` paired on a GPU."""


def a_decode_steps_value_tangent_is_finite_past_its_raw_products():
    """A decode step through the decode selector's default (the template's decode) over a cache of one block
    (`decode_attention.BLOCK` keys) of which its length reads two, a query and those two keys of 2^64 in
    their first entry, width 64: the kernel's logits, its query prescaled before its products
    (`templates.attention.prescaled`), are 2^125 and finite, so the step's tangent along its values alone is
    the mean of the two keys' value tangents, its derivative's reference forming the logits as the kernel
    does (`attention.range_safe`), where raw products would overflow to +inf and turn the tangent to NaN."""
    width, keys = 64, decode_attention.BLOCK
    query = jnp.zeros((1, 1, 1, width), jnp.float32).at[..., 0].set(2.0 ** 64)
    key = jnp.zeros((1, keys, 1, width), jnp.float32).at[:, :2, :, 0].set(2.0 ** 64)
    along = jnp.zeros((1, keys, 1, width), jnp.float32).at[:, 0].set(1.0).at[:, 1].set(3.0)
    lengths = jnp.asarray([2], jnp.int32)

    def step(value):
        return scaled_dot_product_attention(query, key, value, key_value_seq_lengths=lengths)

    out, tangent = jax.jvp(step, (jnp.zeros((1, keys, 1, width), jnp.float32),), (along,))
    assert np.isfinite(np.asarray(out)).all()
    np.testing.assert_array_equal(np.asarray(tangent), np.full((1, 1, 1, width), 2.0, np.float32))


def attention_the_decode_kernel_takes_differentiates_as_the_folded_attention():
    """A decode step's attention, its value the kernel's, differentiates as the folded attention it
    stands in for, in both modes: the value, query, key and value gradients, and the tangent, on par
    with the folded attention's over drawn inputs (check 1, the truth float64 attention's)."""
    # Made on the host: a GPU tier prepare's compile-only GPU computes nothing.
    with ahead_on_the_host(wherever=True):
        lengths = jnp.asarray([1, 20, 64], jnp.int32)
    attended, folded = decode_step(lengths)

    draw = normal_drawn(1, (3, 4, 2, 64), (3, 64, 2, 64), (3, 64, 2, 64), (3, 4, 2, 64), (3, 64, 2, 64),
                        (3, 64, 2, 64), (3, 4, 2, 64))

    def derivatives(attend):
        def run(query, key, value, *rest):
            *tangents, cotangent = rest
            arrays = (query, key, value)
            out, tangent = jax.jvp(attend, arrays, tuple(tangents))
            gradients = jax.grad(lambda *a: jnp.sum(attend(*a) * cotangent), argnums=(0, 1, 2))(*arrays)
            return {"value": out, "gradients": gradients, "tangent": tangent}
        return run

    def exact(query, key, value):
        # Each row over its first `lengths` keys, every step in the operands' float64.
        return exact_attention(query, key, value,
                               keep=np.arange(key.shape[1]) < np.asarray(lengths)[:, None, None, None])

    assert_as_exact(derivatives(attended), derivatives(folded), draw, "the decode kernel's derivatives",
                    seeds=DECODE_DERIVATIVE_SEEDS, truth_fn=derivatives(exact))


COMPILED = [(page_size, splits) for page_size in (16, 32) for splits in (1, decode_attention.MAX_SPLITS)]
"""The paged decode compile gate's cases: pages of 16 and 32 keys, unsplit (`1`) and at the most slices
(`decode_attention.MAX_SPLITS`): slice counts from 2 up compile one split-KV Triton body."""


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm80", "sm90", "sm120"])
def test_the_paged_decode_kernel_compiles_on_tritons_compiler_within_each_gpus_block(target):
    """The paged decode kernel at Qwen3-0.6B's widths (16 query heads over 8 of 128) with pages of 16 and 32
    keys over 1024 keys a row, at each slice count (`tuning.pinned`), lowered for each GPU on this CPU and
    compiled by Triton within its block's shared memory, every case in one `compile_kernels` call
    (`COMPILED`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_kernels, failures

    from dew.nn.kernels import tuning

    def paged(page_size, splits):
        per_row = 1024 // page_size
        pages = jax.ShapeDtypeStruct((8, 8 * per_row + 3, page_size, 128), jnp.bfloat16)

        def run(*args):
            with tuning.pinned({decode_launch.PagedDecodeAttention: decode_attention.Split(splits)}):
                return decode_attention.attend_paged(*args)
        return run, (jax.ShapeDtypeStruct((8, 16, 128), jnp.bfloat16), pages, pages,
                     jax.ShapeDtypeStruct((8, per_row), jnp.int32), jax.ShapeDtypeStruct((8,), jnp.int32))

    cases = [KernelCase(f"paged/{page_size}/{splits}",
                        lambda page_size=page_size, splits=splits: paged(page_size, splits))
             for page_size, splits in COMPILED]
    found = compile_kernels(cases, target)
    assert len(found) == len(cases)
    assert not failures(found), "\n".join(failures(found))
    # Each case lowered to a kernel Triton compiled, which takes shared memory.
    assert all(record["shared"] > 0 for record in found), found


def cache_call(window=None):
    """A cache call of 6 tokens over 16 slots: row 0 left-padded by 2 after an empty cache, row 1
    right-padded by 1 after 3 held tokens, row 2 with a hole after 7, and row 3 all padding; the
    tokens' slots (`open_kv_cache`'s positions, -1 for padding), the slots filled after the call, and
    the cache's mask over them (`causal_attention_mask`), a window's where given."""
    from dew.nn.attention_masks import causal_attention_mask

    held = np.array([0, 3, 7, 5])
    valid = np.array([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0], [1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0]], bool)
    positions = np.where(valid, held[:, None] + np.cumsum(valid, axis=1) - 1, -1)
    filled = np.arange(16)[None, :] < (held + valid.sum(axis=1))[:, None]
    return (jnp.asarray(positions, jnp.int32), jnp.asarray(filled),
            causal_attention_mask(positions, 16, window, key_valid=filled))


def cache_documents(positions, filled):
    """A cache call's tokens as one document a row whose last keys they are (`CrossDocuments`)."""
    from dew.nn.documents import CrossDocuments

    return CrossDocuments(jnp.asarray(positions >= 0, jnp.int32), jnp.asarray(filled, jnp.int32))


def flash_reads_a_cache_calls_documents_as_exactly_as_jax_nn_reads_its_mask(without_deterministic_ops,
                                                                                 window):
    """FlashAttention chosen for a cache call (`generation.chosen`) reads its documents as its packed
    sequences, the queries put in id order and back: its output and its query, key and value
    gradients on par with jax.nn's xla attention over the cache's mask over drawn inputs (check 1, the
    truth float64 attention over the mask), padding rows zero."""

    # Formed on the host: a GPU tier part's prepare runs this cell where its device computes nothing (an
    # eager comparison past this block ran on the prepare's compile-only GPU and deferred the cell).
    with jax.default_device(jax.devices("cpu")[0]):
        positions, filled, mask = cache_call(window)
        documents = cache_documents(positions, filled)
        real = jnp.asarray(positions >= 0)[:, :, None, None]
    keep = np.asarray(mask) & (np.asarray(positions) >= 0)[:, None, :, None]

    def draw(seed):
        rng = np.random.default_rng([8, seed])
        q, k, v = (jnp.asarray(rng.normal(size=(4, length, 2, 64)), jnp.bfloat16) for length in (6, 16, 16))
        # Padding rows take no cotangent.
        return q, k, v, jnp.where(real, jnp.asarray(rng.normal(size=(4, 6, 2, 64)), jnp.bfloat16), 0)

    def flash(query, key, value):
        with chosen(attention="flash"):
            return scaled_dot_product_attention(query, key, value, implementation="flash", causal=True,
                                                sliding_window=window, segment_ids=documents, max_segments=1)

    def plain(query, key, value):
        attended = jax.nn.dot_product_attention(query, key, value, mask=mask, implementation="xla")
        return jnp.where(real, attended, 0)

    attention_on_par(flash, plain, draw, f"flash over a cache call's documents, window {window}", keep=keep)


