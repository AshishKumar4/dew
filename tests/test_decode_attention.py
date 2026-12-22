"""Decode step attention: grouped-query template routing, reference arithmetic fallbacks, tensor-axis
sharding, Triton paged-decode compilation, and GPU-tier decode/flash/cuDNN parity cells."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import ahead_on_the_host
from arm_store import ShapedAlike
from attention_oracle import attention_on_par, exact_attention
from contract_support import normal_drawn
from generation_support import COMPILES_ON_CPU
from reference_error import FEWEST_SEEDS, assert_as_exact
from sharded import assert_runs_per_shard

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.attention_masks import with_key_lengths
from dew.nn.decode_geometry import folded_attention
from dew.nn.kernels import decode_attention, decode_launch, tuning
from dew.nn.kernels.generation import chosen
from dew.nn.kernels.templates import refusals

pytestmark = pytest.mark.kernel

SINKS = (0.5, -1.0, 2.0, -3.0)
SOFTCAP = 0.5
SINK_SEEDS = 256
CUDNN_DECODE_SEEDS = 8
DECODE_DERIVATIVE_SEEDS = 8


def dense_operands(dtype, windowed=False, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    capacity = 32 * decode_attention.BLOCK
    lengths = jnp.asarray([1, decode_attention.BLOCK, decode_attention.BLOCK + 1, 77, capacity], jnp.int32)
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
    """GPU cell (`test_gpu_attention_kernels.py`): grouped decode sink gradient & tangent hold Check 1."""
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

    assert_as_exact(jax.jit(derivatives("auto", "default")), jax.jit(derivatives("reference", "float32")),
                    draw, f"the sinks' derivatives through the decode kernel, softcap {softcap}",
                    seeds=SINK_SEEDS)


def a_decode_steps_value_tangent_is_finite_past_its_raw_products():
    """GPU cell (`test_gpu_attention_kernels.py`): prescaled decode value tangent stays finite at 2^64."""
    width, keys = 64, decode_attention.BLOCK
    query = jnp.zeros((1, 1, 1, width), jnp.float32).at[..., 0].set(2.0 ** 64)
    key = jnp.zeros((1, keys, 1, width), jnp.float32).at[:, :2, :, 0].set(2.0 ** 64)
    along = jnp.zeros((1, keys, 1, width), jnp.float32).at[:, 0].set(1.0).at[:, 1].set(3.0)
    lengths = jnp.asarray([2], jnp.int32)
    out, tangent = jax.jvp(
        lambda v: scaled_dot_product_attention(query, key, v, key_value_seq_lengths=lengths),
        (jnp.zeros((1, keys, 1, width), jnp.float32),), (along,))
    assert np.isfinite(np.asarray(out)).all()
    np.testing.assert_array_equal(np.asarray(tangent), np.full((1, 1, 1, width), 2.0, np.float32))


def attention_the_decode_kernel_takes_differentiates_as_the_folded_attention():
    """GPU cell (`test_gpu_attention_kernels.py`): decode JVP and VJP match folded attention (Check 1)."""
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
        return exact_attention(query, key, value,
                               keep=np.arange(key.shape[1]) < np.asarray(lengths)[:, None, None, None])

    assert_as_exact(derivatives(attended), derivatives(folded), draw, "the decode kernel's derivatives",
                    seeds=DECODE_DERIVATIVE_SEEDS, truth_fn=derivatives(exact))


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


def test_a_grouped_query_in_its_own_layout_reaches_the_template():
    """Grouped decode query lowers for CUDA and routes to `template` on Ampere and Hopper."""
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
            assert route.kernel == "template", (gen, route)


def test_a_decode_step_its_packed_walk_refuses_takes_the_regular_forwards_admission():
    """A decode step whose packed walk's launch refuses its operands (keys and values of two dtypes, or fp32
    parts an A100's copies load whole) plans no packed walk and lowers through the regular forward's
    admission: no Mosaic launch, its output the query's rows and dtype."""
    from dew.nn.kernels.generation import assumed, gpu_mesh
    from dew.nn.kernels.lowered import custom_calls
    from dew.nn.kernels.templates import attention as template, attention_route

    spans = template.spans(1, 4096, 2)
    mesh = gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), "sm80")
    for dtypes in ((jnp.bfloat16, jnp.bfloat16, jnp.float32), (jnp.float32,) * 3):
        shapes = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in
                  zip(((2, 1, 32, 64), (2, 4096, 8, 64), (2, 4096, 8, 64)), dtypes, strict=True)]
        with assumed("sm80"), jax.sharding.use_abstract_mesh(mesh):
            traced = jax.jit(lambda q, k, v: attention_route.attend(q, k, v, spans, natural=False)).trace(
                *shapes)
            launches = {call.target for call in custom_calls(traced.lower(lowering_platforms=("cuda",)))}
        assert traced.out_info.shape == shapes[0].shape and traced.out_info.dtype == shapes[0].dtype
        assert not any(target.startswith("mosaic_gpu") for target in launches), (dtypes, launches)


def test_key_starts_keep_the_arithmetic_auto_is_asked_for_where_the_decode_kernel_would_run():
    """Reference-only softmax/precision options fall back cleanly from decode kernel with key starts."""
    from dew.nn.kernels.generation import assumed

    lengths, starts = jnp.asarray([2, 40, 64], jnp.int32), jnp.asarray([1, 8, 0], jnp.int32)
    keys = jnp.arange(64)
    kept = ((keys >= starts[:, None]) & (keys < lengths[:, None]))[:, None, None, :]
    draw = normal_drawn(6, (3, 1, 4, 16), (3, 64, 2, 16), (3, 64, 2, 16))
    for label, options in (("softmax", {"force_fp32_for_softmax": False}),
                           ("precision", {"precision": (jax.lax.Precision.HIGHEST,
                                                        jax.lax.Precision.DEFAULT)})):
        def by_starts(q, k, v, opts=options):
            with assumed("sm80"):
                return scaled_dot_product_attention(q, k, v, key_value_seq_lengths=lengths,
                                                    key_value_seq_starts=starts, **opts)

        def by_mask(q, k, v, opts=options):
            with assumed("sm80"):
                return scaled_dot_product_attention(q, k, v, mask=kept, **opts)

        assert_as_exact(by_starts, by_mask, draw, f"starts under reference arithmetic ({label})", seeds=8,
                        truth_fn=lambda q, k, v: scaled_dot_product_attention(q, k, v, mask=kept,
                                                                              implementation="reference"))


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


@pytest.mark.parametrize(("heads", "kv_heads", "page", "splits"), [(32, 1, 64, 1), (4, 2, 64, 2)],
                         ids=["wide-group", "split"])
def test_a_paged_decode_over_pages_past_a_step_is_on_par_interpreted(heads, kv_heads, page, splits):
    """Paged decode over pages of 64 keys at width 128, two of `step_keys`' 32-key steps each (`page_steps`,
    read a slice of a page a step), on par with the gathered reference interpreted: a key head's 32 query
    heads held as 32 rows (`query_rows`) on one slice, and two query heads a key head over two slices."""
    width, per_row, rows = 128, 5, 2
    lengths = np.asarray([per_row * page, 2 * page + 7], np.int32)

    def draw(seed):
        rng = np.random.default_rng(seed)
        pool = (kv_heads, rows * per_row, page, width)
        return (rng.standard_normal((rows, heads, width)).astype(jnp.bfloat16),
                *(rng.standard_normal(pool).astype(jnp.bfloat16) for _ in range(2)))

    table = np.arange(rows * per_row, dtype=np.int32)[::-1].reshape(rows, per_row)

    def ours(query, key_pages, value_pages):
        with tuning.pinned({decode_launch.PagedDecodeAttention: decode_attention.Split(splits)}):
            return decode_attention.attend_paged(query, key_pages, value_pages, jnp.asarray(table),
                                                 jnp.asarray(lengths), interpret=True)

    def reference(query, key_pages, value_pages):
        def gathered(pages):
            return jnp.moveaxis(pages[:, table].reshape(kv_heads, rows, per_row * page, width), 0, 2)

        return scaled_dot_product_attention(query[:, None], gathered(key_pages), gathered(value_pages),
                                            key_value_seq_lengths=jnp.asarray(lengths),
                                            implementation="reference")[:, 0]

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw,
                    f"paged decode over sliced pages ({heads} heads)", seeds=8)


_PAGED_COMPILED = {
    "sm80": ((16, 32, 128), (32, 1, 128), (64, 1, 64)),
    "sm90": ((16, 1, 128), (16, 32, 128), (32, 1, 128), (32, 32, 128), (64, 2, 128)),
    "sm120": ((16, 1, 128), (32, 32, 128)),
}


def test_a_paged_decode_launch_refused_at_its_split_keeps_it():
    """A paged decode launch whose split a compile refused (`refusals.refuse_launch`: a kernel of it spilling)
    offers that split again, kept (`tuning.Relieved.keeps`): a split sets the grid alone, so no other relieves
    the kernel, and no program is relowered to launch the refused one again (row 16594's sibling)."""
    from dew.nn.kernels import generation, tuning

    pages = jax.ShapeDtypeStruct((8, 67, 16, 64), jnp.bfloat16)
    operands = (jax.ShapeDtypeStruct((8, 16, 64), jnp.bfloat16), pages, pages,
                jax.ShapeDtypeStruct((8, 64), jnp.int32), jax.ShapeDtypeStruct((8,), jnp.int32))
    with generation.assumed("sm90"), tuning.seen() as found:
        jax.make_jaxpr(decode_attention.attend_paged)(*operands)
    (ba,), op = [observed.keyed for observed in found], decode_launch.PAGED_DECODE
    with generation.assumed("sm90"), refusals.scope():
        config = op.remaining(ba)
        refusals.refuse_launch(op, ba, config, {"paged_decode_attention"})
        assert op.remaining(ba) == config and op.keeps(ba, config), config


def test_a_paged_decode_over_fp32_pages_compensates_its_exponentials_only_in_an_accurate_call():
    """Row 17649: a paged decode over fp32 pages (its walk's natural form, `decode_launch._spec`) traced for
    an H100's Triton kernel: under the run's fast forms its weights and rescales are the native exponential
    of their scaled difference, so its kernel reduces no exponent (`natural_exp`'s floor), where they took
    the compensated conversion; under the accurate forms they keep it."""
    from dew.nn import programs
    from dew.nn.kernels import generation
    from dew.nn.numerics import Numerics

    pages = jax.ShapeDtypeStruct((2, 8, 16, 64), jnp.float32)
    operands = (jax.ShapeDtypeStruct((2, 4, 64), jnp.float32), pages, pages,
                jax.ShapeDtypeStruct((2, 8), jnp.int32), jax.ShapeDtypeStruct((2,), jnp.int32))

    def floors(forms: str) -> int:
        with generation.assumed("sm90"), generation.run_precision(Numerics(forms=forms)):
            traced = jax.make_jaxpr(decode_attention.attend_paged)(*operands)
        bodies = [eq.params["jaxpr"] for eq in programs.equations(traced.jaxpr)
                  if eq.primitive in programs.NATIVE_KERNELS and eq.params.get("jaxpr") is not None]
        assert bodies, "the decode launches a kernel"
        return sum(inner.primitive.name == "floor" for body in bodies
                   for inner in programs.equations(getattr(body, "jaxpr", body)))

    assert floors("fast") == 0 < floors("accurate"), (floors("fast"), floors("accurate"))


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm80", "sm90", "sm120"])
def test_the_paged_decode_kernel_compiles_on_tritons_compiler_within_each_gpus_block(target):
    """Triton paged decode compiles within SMEM for pages 16/32 unsplit and at 32 splits across generations,
    for a page of a whole step's keys (64 at width 64, `step_keys`) and for a page of two steps' (64 at width
    128, read a slice a step, `page_steps`), each of which the paged selector gives it."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_kernels, failures

    from dew.nn.kernels import generation, selection, tuning
    from dew.nn.kv_cache import PAGED, PagedCase

    def paged(page_size, splits, width):
        per_row = 1024 // page_size
        pages = jax.ShapeDtypeStruct((8, 8 * per_row + 3, page_size, width), jnp.bfloat16)

        def run(*args):
            with tuning.pinned({decode_launch.PagedDecodeAttention: decode_attention.Split(splits)}):
                return decode_attention.attend_paged(*args)

        return run, (jax.ShapeDtypeStruct((8, 16, width), jnp.bfloat16), pages, pages,
                     jax.ShapeDtypeStruct((8, per_row), jnp.int32), jax.ShapeDtypeStruct((8,), jnp.int32))

    cases = [KernelCase(f"paged/{page_size}/{splits}/{width}",
                        lambda ps=page_size, sp=splits, w=width: paged(ps, sp, w))
             for page_size, splits, width in _PAGED_COMPILED[target]]
    found = compile_kernels(cases, target)
    assert len(found) == len(cases) and not failures(found), "\n".join(failures(found))
    assert all(record["shared"] > 0 for record in found), found

    def stepped(page_size, width):
        return PagedCase(heads=8, kv_heads=2, head_dim=width, value_dim=width, dtype=jnp.bfloat16,
                         pool=jnp.bfloat16, page_size=page_size, quantized=None, groups=1, head_shards=1,
                         softcap=None, arithmetic=False, named="triton", rows=8, queries=1, keys=1024)

    with generation.assumed(target):
        assert all(selection.select(PAGED, stepped(page, width), "triton").kernel == "triton"
                   for page, width in ((64, 64), (64, 128)))
