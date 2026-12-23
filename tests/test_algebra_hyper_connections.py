"""Hyper-connection regions the algebra pass writes as one launch (`algebra.statistics`, `algebra.hooked`): a
write's streams beside the next site's statistic and map product, a read norm's reverse forming its hook's
residual cotangent from the next streams, and the next site's map's reverse walking the streams once."""

import contextlib
import functools
import math

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import PartitionSpec as P
from test_algebra_fusion import _collapsed_read, _portable_read, assert_equal

from dew.nn.kernels import generation


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("mix", ["given comb", "comb of the streams", "bf16 product", "tf32 product",
                                 "read raw and rounded"])
@pytest.mark.parametrize("placed", ["one device", "tokens split"])
def test_a_read_norms_reverse_forms_its_hooks_residual_cotangent_from_the_next_streams(placed, mix):
    """A hyper-connection read's norm (`norm_swiglu.collapsed_rms_norm`, interpreted as an H100 runs it)
    whose streams' cotangent has the residual streams' cotangent added after it, that cotangent the write's
    mix transposed (each stream's the comb's sum of the next streams' cotangents, a product XLA writes whole
    for the reverse alone to read), differentiated through its compile point (`dew.jit`): the product runs
    in the reverse's hook (`hooked._formed`), formed a tile of the rows at a time from the comb and the next
    streams' cotangent, never written, and the step computes as written (`jax.jit`), bit for bit; on two
    devices splitting the tokens (`sharding.on_shards`) each device forms its own rows. A comb formed of the
    streams themselves (each pair of them a product over their columns) stays XLA's product, its result the
    hook's side: a contraction over a row's columns no hook forms (`parted.unrolls`). A mix whose product is
    bf16 accumulates in fp32 and rounds once, as a GPU's product does (its partial sums past bf16's
    digits); one stating TF32's products stays XLA's (`precision.exact_products`). A comb of the streams
    zeroes most rows of the mix, where the step stores the reverse's own cotangent, whose row sums a hooked
    launch's narrower tiles order apart from a plain one's: that step holds check 1 against the step as
    written. A mix in fp32 its consumers read both as it is and rounded to bf16 is a side of the hook as
    XLA writes it, its rounding formed in the hook from it: the mix's product kept, never a side whose
    making the hook's region took."""
    from flax import linen as nn
    from jax.sharding import NamedSharding
    from reference_error import assert_as_exact

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import norm_swiglu, tuning
    from dew.training import MeshSpec

    bf16, f32 = jnp.bfloat16, jnp.float32

    def reading(read, narrow=bf16, wide=f32):
        # The step at its dtypes: bf16 rounded and fp32 summed, or (a check-1 truth) float64 throughout.
        def step(streams, pre, scale, mixing, following):
            # The comb given, or formed of two of the streams' values over their columns.
            if mix == "comb of the streams":
                mixing = jnp.einsum("bsjd,bskd->bsjk", *mixing, preferred_element_type=wide)
            outputs, pull = jax.vjp(lambda each: read(each, pre, scale), streams)
            (dstreams,) = pull(outputs)
            if mix == "read raw and rounded":
                residual = jnp.einsum("bsjk,bskd->bsjd", mixing, following.astype(wide),
                                      preferred_element_type=wide)
                rounded = residual.astype(narrow).astype(wide)
                return (dstreams.astype(wide) + residual + rounded).astype(narrow)
            if mix == "tf32 product":
                residual = jnp.einsum("bsjk,bskd->bsjd", mixing, following.astype(wide),
                                      preferred_element_type=wide,
                                      precision=jax.lax.DotAlgorithmPreset.TF32_TF32_F32)
            else:
                summed = {} if mix == "bf16 product" else {"preferred_element_type": wide}
                residual = jnp.einsum("bsjk,bskd->bsjd", mixing.astype(narrow), following, **summed)
            return (dstreams.astype(wide) + residual.astype(narrow).astype(wide)).astype(narrow)

        return step

    step = reading(_collapsed_read)
    truth = reading(functools.partial(_portable_read, dtype=jnp.float64), jnp.float64, jnp.float64)

    def halves(key, shape, low, high):
        # Halves, so the mix's every product and sum is exact in fp32 whatever order sums it, and in bf16.
        return jax.random.randint(key, shape, low, high).astype(f32) / 2

    streamed = (2, 4, 4, 256)
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2]) if placed == "tokens split" else None

    def drawn(seed):
        keys = jax.random.split(jax.random.key(15739 + seed), 6)
        # Of the streams: one-hot rows over a few columns, so each pair's product is 0 or 1, exact. A bf16
        # product's next cotangents whole and up to 2^7, so its partial sums pass bf16's digits, its sum
        # exact in fp32.
        mixing = (tuple(jax.nn.one_hot(jax.random.randint(key, streamed[:3], 0, 8), streamed[3], dtype=bf16)
                        for key in jax.random.split(keys[5])) if mix == "comb of the streams"
                  else halves(keys[3], (*streamed[:3], 4), 0, 5))
        following = (jax.random.randint(keys[4], streamed, -128, 128).astype(bf16) if mix == "bf16 product"
                     else halves(keys[4], streamed, -16, 16).astype(bf16))
        operands = (jax.random.normal(keys[0], streamed).astype(bf16),
                    jax.nn.sigmoid(jax.random.normal(keys[1], streamed[:3])),
                    0.7 + 0.2 * jax.random.normal(keys[2], streamed[3:]), mixing, following)
        return operands if mesh is None else jax.device_put(operands, NamedSharding(mesh, P()))

    with (generation.assumed("sm90", interpreted=True), nn.logical_axis_rules(DEFAULT_RULES),
          contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        with tuning.seen() as launches:
            dew.jit(step).trace(*drawn(0))
        # A TF32 product no CPU runs: its program alone.
        if mix == "comb of the streams":
            assert_as_exact(dew.jit(step), jax.jit(step), drawn, "a hooked reverse's mix of the streams",
                            seeds=8, truth_fn=truth)
        elif mix != "tf32 product":
            assert_equal(dew.jit(step)(*drawn(0)), jax.jit(step)(*drawn(0)))
    # Where its hook forms the mix, the reverse reads the comb a pair of streams at a time and the next
    # streams' cotangent a row's streams (`norm_swiglu`'s parted roles), never the mix; a TF32 mix, the mix;
    # a mix read raw and rounded, the mix twice: as it is, and to form its rounding from.
    sides = {tuple(sorted(each.arguments.arguments["side_parts"])) for each in launches
             if isinstance(each.op, norm_swiglu.RmsBackward) and each.arguments.arguments.get("cotangent")}
    expected = {"tf32 product": ("rows",), "read raw and rounded": ("rows", "rows")}
    assert sides == {expected.get(mix, ("rows", *("values",) * 4))}, sides


@pytest.mark.parametrize("axes", [
    {}, pytest.param({"fsdp": 2}, marks=pytest.mark.mesh(devices=2)),
    pytest.param({"fsdp": 2, "explicit": ("fsdp",)}, marks=pytest.mark.mesh(devices=2)),
    pytest.param({"fsdp": 2, "tensor": 2, "explicit": ("tensor",)}, marks=pytest.mark.mesh(devices=4)),
    {"rows": "flattened"}, {"rows": "batched"}],
    ids=["one device", "tokens split", "replicated on an Explicit mesh",
         "tokens split, replicated on an Explicit tensor axis", "tokens flattened", "a batched call"])
def test_a_hyper_connections_write_and_the_next_sites_statistic_run_as_one_launch(axes):
    """A hyper-connection's write (`hyper_connections.mix_streams`: each stream the comb's mix of the streams
    plus its weight of the sublayer's output) read by the next site's mapping (`stream_mixes`: each token's
    streams widened, squared and summed, then the learned map of them), through its compile point
    (`dew.jit`): on an H100 (compile-only, its launches seen) the streams formed from what the mix and the
    write read, written, their squares summed and their product with the map's table summed by one launch
    (`statistics.written`, `norm_swiglu.formed_statistics` with its `table`: the map product's read of the
    streams gone), and the region the pass writes computing as written (`jax.jit`), bit for bit, on a CPU
    (XLA's arm of it: the fused norm's kernels lower for a GPU alone); on two devices splitting the tokens,
    on two of an Explicit mesh holding every operand replicated, or on four splitting the tokens on an Auto
    axis and replicating them on an Explicit tensor axis, each device's own rows, placed by the launch
    (`formed_statistics`' `axes`: the streams' type and their rows' logical layout, `statistics._row_axes`);
    its tokens flattened (`[tokens, parts, width]`, as a packed batch lays them) or the step batched
    (`jax.vmap`: a leading row more), one launch alike. Its float32
    products summed in float32 (`precision.FP32_SUMS`), as an accelerator sums them: the map's product one
    contraction, as a GPU's step traces it, not a CPU's float64 sum of it (`precision.accumulated`)."""
    from flax import linen as nn
    from jax.sharding import NamedSharding
    from kernel_compile import compiling_for

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn import hyper_connections
    from dew.nn.kernels import norm_swiglu, tuning
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.precision import FP32_SUMS, float32_einsum, float32_matmul, rms_statistics
    from dew.training import MeshSpec

    bf16, f32 = jnp.bfloat16, jnp.float32

    axes = dict(axes)
    rows = axes.pop("rows", None)

    def step(streams, comb, post, output, fn):
        written = hyper_connections.mix_streams(post, comb, output, streams)
        return written, hyper_connections.stream_mixes(written, fn, 1e-6)

    def flattened(streams, comb, post, output, fn):
        # The write and the map over the tokens flattened, `[tokens, parts, width]`.
        streams, comb, post, output = (each.reshape(-1, *each.shape[2:])
                                       for each in (streams, comb, post, output))
        written = (post.astype(bf16)[..., None] * output[..., None, :]
                   + float32_einsum("rjk,rjd->rkd", comb.astype(bf16), streams))
        flat = written.reshape(written.shape[0], -1).astype(f32)
        return written, float32_matmul(flat, fn.T) * rms_statistics(flat, 1e-6)[1]

    def quarters(key, shape, low, high):
        # Quarters: each product, sum and square of the step exact in bf16 or fp32 in any order of its sums.
        return jax.random.randint(key, shape, low, high).astype(f32) / 4

    streamed = (2, 8, 4, 64)
    keys = jax.random.split(jax.random.key(16230), 5)
    operands = (quarters(keys[0], streamed, -8, 8).astype(bf16), quarters(keys[1], (*streamed[:3], 4), 0, 4),
                quarters(keys[2], streamed[:3], 0, 8),
                quarters(keys[3], (*streamed[:2], streamed[3]), -8, 8).astype(bf16),
                quarters(keys[4], (24, math.prod(streamed[2:])), -4, 4))
    if rows == "flattened":
        step = flattened
    elif rows == "batched":
        step = jax.vmap(step, in_axes=(0, 0, 0, 0, None))
        operands = (*(jnp.stack([each, -each]) for each in operands[:4]), operands[4])
    spec = MeshSpec(**axes)
    count = math.prod(size for size in axes.values() if isinstance(size, int))
    hopper = spec.build(compile_only_gpus("sm90", count))
    typed = tuple(jax.ShapeDtypeStruct(each.shape, each.dtype, sharding=NamedSharding(hopper, P()))
                  for each in operands)
    with (compiling_for("sm90", hopper), nn.logical_axis_rules(DEFAULT_RULES),
          jax.default_matmul_precision(FP32_SUMS), tuning.seen() as launches):
        dew.jit(step).trace(*typed)
    statistics = [each for each in launches if isinstance(each.op, norm_swiglu.FormedStatistics)]
    assert len(statistics) == 1 and statistics[0].arguments.arguments.get("table") is not None, launches
    mesh = spec.build(jax.devices()[:count]) if axes else None
    if mesh is not None:
        operands = jax.device_put(operands, NamedSharding(mesh, P()))
    with (generation.assumed("sm90", interpreted=True), nn.logical_axis_rules(DEFAULT_RULES),
          jax.default_matmul_precision(FP32_SUMS),
          contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        assert_equal(dew.jit(step)(*operands), jax.jit(step)(*operands))


@pytest.mark.parametrize("products", ["fp32", "tf32"])
@pytest.mark.parametrize("axes", [
    {}, pytest.param({"fsdp": 2}, marks=pytest.mark.mesh(devices=2)),
    pytest.param({"fsdp": 2, "explicit": ("fsdp",)}, marks=pytest.mark.mesh(devices=2)),
    pytest.param({"fsdp": 2, "tensor": 2, "explicit": ("tensor",)}, marks=pytest.mark.mesh(devices=4)),
    {"rows": "flattened"}],
    ids=["one device", "tokens split", "replicated on an Explicit mesh",
         "tokens split, replicated on an Explicit tensor axis", "tokens flattened"])
def test_a_next_sites_maps_reverse_walks_the_streams_once_for_their_cotangent_and_the_maps_gradient(axes,
                                                                                                    products):
    """The next site's mapping (`hyper_connections.stream_mixes`: each token's streams widened, flattened and
    mapped, over their norm's inverse deviation) pulled back through its compile point (`dew.jit`): on an
    H100 (compile-only, lowered) its reverse one launch (`stream_map.mixes_reverse`, `statistics._reversed`),
    no product writing the widened row's cotangent `[*rows, parts * columns]` in fp32 left to XLA; on a CPU
    (the reverse's XLA arm, its sums of the map's gradient ordered by the rows it walks) holding check 1
    against the step as written; on two devices splitting the tokens, each device's own rows, the map's
    gradient summed over them; on two devices of an Explicit mesh holding every operand replicated, or four
    splitting the tokens on an Auto axis and replicating them on an Explicit tensor axis, the launch placed
    by their types and their rows' logical layout (`statistics._row_axes`), each device's rows whole; its
    tokens flattened (`[tokens, parts, width]`, as a packed batch lays them), one launch alike.
    Pulled back along the streams alone (a frozen map), its launch plans no gradient: its only output the
    streams' bf16 cotangent (`mixes_reverse`'s `gradient`). Its float32 products summed in float32
    (`precision.FP32_SUMS`), as an accelerator sums them; the same map stating TF32's products (each
    product's table rounded first, which the launch multiplies whole) takes no launch, its products as
    written (`statistics._whole_fp32`)."""
    from flax import linen as nn
    from jax.sharding import NamedSharding
    from kernel_compile import compiling_for
    from reference_error import assert_as_exact
    from test_lowering import _operations

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn import hyper_connections
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.precision import FP32_SUMS, at_least_fp32, float32_matmul, rms_statistics
    from dew.training import MeshSpec

    bf16 = jnp.bfloat16

    axes = dict(axes)
    flattened = axes.pop("rows", None) == "flattened"

    def laid_mixes(streams, fn, norm_eps):
        # `stream_mixes` over any rows (a flattened token's too), stating TF32's products where named.
        flat = streams.reshape(*streams.shape[:-2], -1).astype(at_least_fp32(streams.dtype))
        tf32 = None if products == "fp32" else jax.lax.DotAlgorithmPreset.TF32_TF32_F32
        return float32_matmul(flat, fn.T, precision=tf32) * rms_statistics(flat, norm_eps)[1]

    mixes = hyper_connections.stream_mixes if products == "fp32" and not flattened else laid_mixes

    def step(streams, fn, cotangent):
        _, pull = jax.vjp(lambda each, table: mixes(each, table, 1e-6), streams, fn)
        return pull(cotangent)

    def streams_step(streams, fn, cotangent):
        _, pull = jax.vjp(lambda each: mixes(each, fn, 1e-6), streams)
        return pull(cotangent)

    streamed = (16, 4, 64) if flattened else (2, 8, 4, 64)
    spec = MeshSpec(**axes)
    count = math.prod(size for size in axes.values() if isinstance(size, int))
    mesh = spec.build(jax.devices()[:count]) if axes else None

    def drawn(seed):
        keys = jax.random.split(jax.random.key(17575 + seed), 3)
        operands = (jax.random.normal(keys[0], streamed).astype(bf16),
                    jax.random.normal(keys[1], (24, math.prod(streamed[-2:]))),
                    jax.random.normal(keys[2], (*streamed[:-2], 24)))
        return operands if mesh is None else jax.device_put(operands, NamedSharding(mesh, P()))

    hopper = spec.build(compile_only_gpus("sm90", count))
    typed = tuple(jax.ShapeDtypeStruct(each.shape, each.dtype, sharding=NamedSharding(hopper, P()))
                  for each in drawn(0))
    # Lowered on the compile-only GPUs' own mesh: an Explicit mesh's types name it, the abstract one alone
    # leaving the lowering a platform of no backend.
    with (compiling_for("sm90", hopper), jax.set_mesh(hopper), nn.logical_axis_rules(DEFAULT_RULES),
          jax.default_matmul_precision(FP32_SUMS)):
        lowered, alone = (dew.jit(each).trace(*typed).lower() for each in (step, streams_step))
    calls = [call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)]
    assert calls.count("stream_map_reverse") == (products == "fp32"), calls
    if products == "tf32":
        return
    reverses = [[kind for _, kind in call.signature[1]] for call in kernel_calls(alone, unrun=True)
                if call.name.startswith("stream_map_reverse")]
    assert reverses == [["bf16"]], reverses
    wide = [op for op in _operations(lowered) if op[0] == "stablehlo.dot_general"
            and any(shape[-1:] == (math.prod(streamed[-2:]),) and kind == "f32" for shape, kind in op[3])]
    assert not wide, wide
    with (generation.assumed("sm90", interpreted=True), nn.logical_axis_rules(DEFAULT_RULES),
          jax.default_matmul_precision(FP32_SUMS),
          contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        assert_as_exact(dew.jit(step), jax.jit(step), drawn, "the next site's map's reverse", seeds=8)
        assert_as_exact(dew.jit(streams_step), jax.jit(streams_step), drawn,
                        "the next site's map's reverse along the streams alone", seeds=8)


def test_a_next_sites_map_of_streams_flattened_feature_major_reverses_as_written():
    """The next site's mapping (`stream_mixes`' arithmetic) of streams flattened feature-major (`lax.reshape`
    with `dimensions=(0, 1, 3, 2)`: each token's features, then its streams, where the reverse's launch
    walks them part-major), as many streams as features, pulled back through its compile point (`dew.jit`)
    on a compile-only H100: no `stream_map.mixes_reverse` launch (`statistics._flattens_rows`), its products
    as written."""
    from flax import linen as nn
    from jax.sharding import NamedSharding
    from kernel_compile import compiling_for

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.precision import FP32_SUMS, float32_matmul, rms_statistics
    from dew.training import MeshSpec

    bf16, f32 = jnp.bfloat16, jnp.float32
    streamed = (2, 8, 16, 16)

    def mixes(streams, fn):
        flat = jax.lax.reshape(streams, (*streamed[:2], math.prod(streamed[2:])), dimensions=(0, 1, 3, 2))
        wide = flat.astype(f32)
        return float32_matmul(wide, fn.T) * rms_statistics(wide, 1e-6)[1]

    def step(streams, fn, cotangent):
        _, pull = jax.vjp(mixes, streams, fn)
        return pull(cotangent)

    hopper = MeshSpec().build(compile_only_gpus("sm90", 1))
    typed = tuple(jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(hopper, P()))
                  for shape, dtype in ((streamed, bf16), ((24, math.prod(streamed[2:])), f32),
                                       ((*streamed[:2], 24), f32)))
    with (compiling_for("sm90", hopper), nn.logical_axis_rules(DEFAULT_RULES),
          jax.default_matmul_precision(FP32_SUMS)):
        lowered = dew.jit(step).trace(*typed).lower()
    calls = [call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)]
    assert "stream_map_reverse" not in calls, calls


@pytest.mark.parametrize("mapped", ["tf32 map", "per-stream map"])
def test_a_hyper_connections_statistic_launch_takes_no_map_product_it_computes_otherwise(mapped):
    """A hyper-connection's write whose rows' squares are summed beside a product of the widened streams the
    statistic launch would compute otherwise than the program states: the next site's map stating TF32's
    products (its fp32 table, of mantissas past TF32's, rounded first, which the launch multiplies whole), or
    a map of each stream's own columns (`[width, mixes]`, no product of the row flattened): on an H100
    (compile-only) its statistic one launch with no table (`statistics._tabled`), the product as written;
    the per-stream map's step on a CPU (which runs no TF32 product) as written (`jax.jit`), bit for bit."""
    from flax import linen as nn
    from jax.sharding import NamedSharding
    from kernel_compile import compiling_for

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn import hyper_connections
    from dew.nn.kernels import norm_swiglu, tuning
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.precision import FP32_SUMS, float32_matmul
    from dew.training import MeshSpec

    bf16, f32 = jnp.bfloat16, jnp.float32

    def step(streams, comb, post, output, fn):
        written = hyper_connections.mix_streams(post, comb, output, streams)
        if mapped == "tf32 map":
            # The row flattened and widened, as the next site's mapping reads it.
            flat = written.reshape(*written.shape[:2], -1).astype(f32)
            product = float32_matmul(flat, fn.T, precision=jax.lax.DotAlgorithmPreset.TF32_TF32_F32)
            return written, jnp.sum(jnp.square(flat), axis=-1), product
        # The streams widened as they are, each stream's own columns mapped.
        wide = written.astype(f32)
        product = jnp.einsum("bshw,wm->bshm", wide, fn, preferred_element_type=f32)
        return written, jnp.sum(jnp.square(wide), axis=(-2, -1)), product

    def quarters(key, shape, low, high):
        # Quarters: each product, sum and square of the step exact in bf16 or fp32 in any order of its sums.
        return jax.random.randint(key, shape, low, high).astype(f32) / 4

    streamed = (2, 8, 4, 64)
    tf32 = mapped == "tf32 map"
    keys = jax.random.split(jax.random.key(17599), 5)
    table = quarters(keys[4], (24, math.prod(streamed[2:])) if tf32 else (streamed[3], 24), -4, 4)
    operands = (quarters(keys[0], streamed, -8, 8).astype(bf16), quarters(keys[1], (*streamed[:3], 4), 0, 4),
                quarters(keys[2], streamed[:3], 0, 8),
                quarters(keys[3], (*streamed[:2], streamed[3]), -8, 8).astype(bf16),
                # Mantissas past TF32's ten bits, which its products round.
                table * (1 + 2.0 ** -20) if tf32 else table)
    hopper = MeshSpec().build(compile_only_gpus("sm90", 1))
    typed = tuple(jax.ShapeDtypeStruct(each.shape, each.dtype, sharding=NamedSharding(hopper, P()))
                  for each in operands)
    with (compiling_for("sm90", hopper), nn.logical_axis_rules(DEFAULT_RULES),
          jax.default_matmul_precision(FP32_SUMS), tuning.seen() as launches):
        dew.jit(step).trace(*typed)
    statistics = [each for each in launches if isinstance(each.op, norm_swiglu.FormedStatistics)]
    assert len(statistics) == 1 and statistics[0].arguments.arguments.get("table") is None, launches
    if tf32:
        return
    with (generation.assumed("sm90", interpreted=True), nn.logical_axis_rules(DEFAULT_RULES),
          jax.default_matmul_precision(FP32_SUMS)):
        assert_equal(dew.jit(step)(*operands), jax.jit(step)(*operands))


def test_a_hyper_connections_write_summed_by_rows_another_row_lays_takes_no_statistic_launch():
    """A hyper-connection's write (`hyper_connections.mix_streams`) of as many tokens as batches, each token's
    streams flattened by a reshape that transposes the batch and the token first (`jax.lax.reshape`'s
    `dimensions`, which it binds as written), then squared and summed: each sum is another row's than the
    streams' own row's at that place, of the same shape, so the pass over the program as it lowers it
    (`fusion.fused_program` with `fusion.LOWERED_AS_REWRITTEN`, an H100's launches interpreted) forms no
    statistic of the write's rows for it (`statistics.written`), and the program it writes computes as
    written (`jax.jit`), bit for bit, every row's values distinct."""
    from jax.extend.core import jaxpr_as_fun

    from dew.algebra import fusion
    from dew.nn import hyper_connections

    bf16, f32 = jnp.bfloat16, jnp.float32

    def step(streams, comb, post, output):
        written = hyper_connections.mix_streams(post, comb, output, streams)
        flat = jax.lax.reshape(written, (2, 2, 4 * 128), dimensions=(1, 0, 2, 3))
        return written, jnp.sum(jnp.square(flat.astype(f32)), axis=-1)

    def quarters(key, shape, low, high):
        # Quarters: each product, sum and square of the step exact in bf16 or fp32 in any order of its sums.
        return jax.random.randint(key, shape, low, high).astype(f32) / 4

    streamed = (2, 2, 4, 128)
    keys = jax.random.split(jax.random.key(17599), 4)
    # Each row its own offset, so a sum of another row's values is another value.
    rows = jnp.arange(4, dtype=f32).reshape(2, 2, 1, 1)
    operands = ((quarters(keys[0], streamed, -8, 8) + rows).astype(bf16),
                quarters(keys[1], (*streamed[:3], 4), 0, 4), quarters(keys[2], streamed[:3], 0, 8),
                quarters(keys[3], (*streamed[:2], streamed[3]), -8, 8).astype(bf16))
    program = jax.make_jaxpr(step)(*operands)
    assert any(each.params.get("dimensions") for each in program.eqns if each.primitive is jax.lax.reshape_p)
    lowering = fusion.LOWERED_AS_REWRITTEN.set(True)
    try:
        with generation.assumed("sm90", interpreted=True):
            made = jaxpr_as_fun(fusion.fused_program(program))(*operands)
    finally:
        fusion.LOWERED_AS_REWRITTEN.reset(lowering)
    assert_equal(made, jax.jit(step)(*operands))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("placed", ["one device", "tokens split"])
def test_a_read_norms_reverse_forms_the_streams_a_remat_forms_again_for_it_alone(placed):
    """A hyper-connection's write (each new stream its comb's mix of the previous streams and its post's
    share of the layer's output, rounded to bf16) read by its norm (`norm_swiglu.collapsed_rms_norm`, as an
    H100 runs it, interpreted), differentiated through its compile point (`dew.jit`) under a remat saving
    the norm's launch and its rule's residuals (its forward's statistics, which a remat recomputing them
    would read the write for too): the write the remat forms again for the norm's reverse alone runs in that
    launch's pass (`hooked._operand`, `Realization.formed`), the streams never written, and the step computes
    as written (`jax.jit`, the streams read whole), holding check 1 (the formed launch's tiles order its row
    sums apart from a plain one's); on two devices splitting the tokens
    (`sharding.on_shards`) each device forms its own rows from its rows of each side."""
    from flax import linen as nn
    from jax.extend.core import primitives
    from jax.sharding import NamedSharding
    from reference_error import assert_as_exact

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn.derivative_kinds import marked_call_p
    from dew.nn.kernels import norm_swiglu, tuning
    from dew.training import MeshSpec

    bf16, f32 = jnp.bfloat16, jnp.float32

    def stepping(read, narrow=bf16, wide=f32):
        # The step at its dtypes: bf16 rounded and fp32 summed, or (a check-1 truth) float64 throughout.
        def layer(previous, comb, post, output, pre, scale):
            mixed = jnp.einsum("btjk,btkd->btjd", comb, previous.astype(wide))
            written = (mixed + post[..., None] * output.astype(wide)[..., None, :]).astype(narrow)
            return read(written, pre, scale)

        saved = (marked_call_p, primitives.custom_jvp_call_p)
        remat = jax.checkpoint(layer, policy=lambda primitive, *_, **__: primitive in saved)

        def step(*operands):
            outputs, pull = jax.vjp(remat, *operands)
            return pull(outputs)

        return step

    def eighths(key, shape, low, high):
        # Eighths, so the write's every product and sum is exact in fp32 whatever order sums it.
        return jax.random.randint(key, shape, low, high).astype(f32) / 8

    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2]) if placed == "tokens split" else None

    def drawn(seed):
        keys = jax.random.split(jax.random.key(15739 + seed), 6)
        operands = (eighths(keys[0], (2, 4, 4, 256), -32, 32).astype(bf16),
                    eighths(keys[1], (2, 4, 4, 4), 0, 8), eighths(keys[2], (2, 4, 4), 0, 8),
                    eighths(keys[3], (2, 4, 256), -32, 32).astype(bf16),
                    jax.nn.sigmoid(jax.random.normal(keys[4], (2, 4, 4))),
                    0.7 + 0.2 * jax.random.normal(keys[5], (256,)))
        return operands if mesh is None else jax.device_put(operands, NamedSharding(mesh, P()))

    step = stepping(_collapsed_read)
    truth = stepping(functools.partial(_portable_read, dtype=jnp.float64), jnp.float64, jnp.float64)
    with (generation.assumed("sm90", interpreted=True), nn.logical_axis_rules(DEFAULT_RULES),
          contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        with tuning.seen() as launches:
            dew.jit(step).trace(*drawn(0))
        # The formed launch's row sums, its tiles' own, ordered apart from a plain launch's: check 1.
        assert_as_exact(dew.jit(step), jax.jit(step), drawn, "a reverse forming the streams a remat forms",
                        seeds=8, truth_fn=truth)
    assert any(isinstance(each.op, norm_swiglu.RmsBackward) and each.arguments.arguments.get("formed")
               is not None for each in launches), launches


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("placed", ["one device", "tokens split"])
def test_a_writes_reverse_sums_its_outputs_and_weights_cotangents_in_the_reads_reverse(placed):
    """A hyper-connection's write (`hyper_connections.mix_streams`) read by its norm
    (`norm_swiglu.collapsed_rms_norm`, as an H100 runs it, interpreted), differentiated through its compile
    point (`dew.jit`) for the write's weights and the sublayer's output: the norm's reverse sums the streams'
    cotangent times each weight over the streams (the output's cotangent, `formed_rows.Row`) and times the
    output along each stream (each weight's, `formed_rows.RowSums`) as it stores them, in its hook
    (`hooked._summed`), the streams' cotangent never read back; and holds check 1 against the step as
    written (`jax.jit`); on two devices splitting the tokens each device's own rows."""
    from contract_support import normal_draw
    from flax import linen as nn
    from jax.sharding import NamedSharding
    from reference_error import assert_as_exact

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn import hyper_connections
    from dew.nn.kernels import formed_rows, norm_swiglu, tuning
    from dew.training import MeshSpec

    bf16 = jnp.bfloat16
    streamed = (2, 4, 4, 256)

    def reading(read):
        def step(streams, comb, post, output, pre, scale):
            def layer(post, output):
                return read(hyper_connections.mix_streams(post, comb, output, streams), pre, scale)

            outputs, pull = jax.vjp(layer, post, output)
            return pull(outputs)

        return step

    step = reading(_collapsed_read)

    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2]) if placed == "tokens split" else None

    def draw(seed):
        streams, comb, post, output, pre, scale = normal_draw(
            [15739, seed], streamed, (*streamed[:3], 4), streamed[:3], (*streamed[:2], streamed[3]),
            streamed[:3], streamed[3:])
        drawn = (streams.astype(bf16), comb, post, output.astype(bf16), jax.nn.sigmoid(pre),
                 0.7 + 0.2 * scale)
        return drawn if mesh is None else jax.device_put(drawn, NamedSharding(mesh, P()))

    with (generation.assumed("sm90", interpreted=True), nn.logical_axis_rules(DEFAULT_RULES),
          contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        with tuning.seen() as launches:
            dew.jit(step).trace(*draw(0))
        # Its truth the step of the read's portable arithmetic, the launches' own no float64 clone takes.
        assert_as_exact(dew.jit(step), jax.jit(step), draw, "a write's reverse summed in the read's", seeds=8,
                        truth_fn=reading(functools.partial(_portable_read, dtype=jnp.float64)))
    stored = [kind for each in launches if isinstance(each.op, norm_swiglu.RmsBackward)
              for kind in each.arguments.arguments.get("stored_as", ())]
    assert {type(kind) for kind in stored} >= {formed_rows.Row, formed_rows.RowSums}, stored


@pytest.mark.parametrize("residual", [False, True], ids=["summed alone", "a residual added, then summed"])
def test_a_seams_reverse_summed_over_its_parts_hooks_each_parts_tile_alone(residual):
    """A pre-norm seam (`norm_swiglu.stream_rms_norm`, interpreted as an H100 runs it) over a token's eight
    copies of a stream (`[tokens, 8, hidden]`, a broadcast's), differentiated through its compile point
    (`dew.jit`), its stream's cotangent (a residual cotangent added or not) summed over the eight, the
    broadcast's transpose: a seam's reverse takes a hook on a row's own cotangent alone, never one taking
    every part at once (`Realization.hooked_parts`, a collapsed norm's), so the sum runs after its launch,
    the residual a side of its hook laid by the rows, and the step computes as written (`jax.jit`), bit for
    bit."""
    from test_norm_swiglu import fused_seam

    import dew
    from dew.nn.kernels import formed_rows, norm_swiglu, tuning

    bf16, f32 = jnp.bfloat16, jnp.float32
    tokens, parts, hidden = 4, 8, 256
    seam = fused_seam(1e-6, bf16, offset=True, after_cast=False)

    def step(x, branch, scale, cotangent):
        outputs, pull = jax.vjp(lambda x: seam(x, branch, scale), x)
        (dx,) = pull(outputs)
        if residual:
            dx = (dx.astype(f32) + cotangent.astype(f32)).astype(bf16)
        return jnp.sum(dx, axis=-2)

    keys = jax.random.split(jax.random.key(19614), 4)
    streams = (tokens, parts, hidden)
    operands = (jnp.broadcast_to(jax.random.normal(keys[0], (tokens, 1, hidden)), streams).astype(bf16),
                jax.random.normal(keys[1], streams).astype(bf16),
                0.7 + 0.2 * jax.random.normal(keys[2], (hidden,)),
                jax.random.normal(keys[3], streams).astype(bf16))
    with generation.assumed("sm90", interpreted=True):
        with tuning.seen() as launches:
            hooked = dew.jit(step)(*operands)
        written = jax.jit(step)(*operands)
    hooks = [getattr(cotangent, "source", cotangent) for each in launches
             if isinstance(each.op, norm_swiglu.RmsBackward)
             and (cotangent := each.arguments.arguments.get("cotangent")) is not None]
    stored = [kind for each in launches if isinstance(each.op, norm_swiglu.RmsBackward)
              for kind in each.arguments.arguments.get("stored_as", ())]
    assert not [hook for hook in hooks if hook.parted], hooks
    assert not [kind for kind in stored if isinstance(kind, formed_rows.Tile) and kind.reduced], stored
    if residual:
        assert {len(hook.sides) for hook in hooks} == {1}, hooks
    assert_equal(hooked, written)


def _dot_gated_read(hc: int, dtype):
    """Plain `dot_general` up-projection feeding `hyper_connections._gated_read` at `dtype`."""
    from dew.nn import hyper_connections

    def fwd(g, w, n):
        up = jax.lax.dot_general(g, w, (((2,), (0,)), ((), ())),
                                 preferred_element_type=jnp.float32).astype(dtype)
        return hyper_connections._gated_read(hc, up, n)

    return fwd


def test_a_narrowed_read_reports_the_producer_it_keeps_in_the_ordinary_projection():
    from dew.nn.kernels.templates import layers

    read = _dot_gated_read(4, jnp.bfloat16)

    def scaled(rows, matrix, streams):
        return read(rows * jnp.bfloat16(0.25), matrix, streams)

    args = [jax.ShapeDtypeStruct(shape, jnp.bfloat16)
            for shape in ((2, 128, 256), (256, 2048), (2, 128, 2048))]
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gemm_prologue="fused"):
        plan = layers.plan(jax.make_jaxpr(scaled)(*args).jaxpr)
    assert any(region.passed is not None and "prologue" in region.passed.stages
               and any(variant.refused for variant in region.variants) for region in plan.today)


@pytest.mark.parametrize(("placement", "width", "length"), [
    (None, 128, 8), (jax.sharding.AxisType.Auto, 128, 8), (jax.sharding.AxisType.Explicit, 128, 8),
    (jax.sharding.AxisType.Explicit, 256, 32)])
def test_training_keeps_the_same_named_producer_as_a_gated_read_forward(placement, width, length):
    from flax import linen as nn
    from jax.sharding import Mesh, NamedSharding

    import dew
    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.hyper_connections import GatedRead, GatedResidual, HyperConnections
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.sharding import placing

    rank = width // 2
    spec = HyperConnections(hc_mult=4, hc_lowrank=rank, head="gated")
    site = GatedResidual(spec, width, dtype=jnp.bfloat16)
    streams = jax.ShapeDtypeStruct((2, length, 4, width), jnp.bfloat16)
    params = nn.unbox(jax.eval_shape(site.init, jax.random.key(0), streams))

    def forward(variables, x):
        result = site.apply(variables, x)
        assert isinstance(result, GatedRead)
        return result.read, result.injection

    def train(variables, x):
        values, pull = jax.vjp(forward, variables, x)
        return values, pull(values)

    with (contextlib.ExitStack() as stack, generation.assumed("sm103"),
          generation.chosen(grouped_matmul="mosaic", gemm_prologue="fused")):
        if placement is not None:
            mesh = Mesh(generation.compile_only_gpus("sm103", 2), ("data",), axis_types=(placement,))
            stack.enter_context(jax.set_mesh(mesh))
            stack.enter_context(nn.logical_axis_rules(DEFAULT_RULES))
            stack.enter_context(placing(Layout(min_shard=1)))
            params = jax.tree.map(lambda p: p.update(sharding=NamedSharding(mesh, P())), params)
            streams = streams.update(sharding=NamedSharding(mesh, P("data")))
        for fn in (forward, train):
            with tuning.seen() as seen, generation.routes() as routes:
                dew.jit(fn).trace(params, streams)
            # The collection includes the original program and its rewritten launches.
            up = [args for c in seen if isinstance(c.op, grouped_matmul.MosaicGmm)
                  and (args := c.arguments.arguments)["kernel"].shape[-2:] == (rank, 4 * width)
                  and not args["trans_rhs"]]
            assert any(r.choice == "gemm_prologue" and r.kernel == "fused" for r in routes)
            assert {a["tokens"].shape[0] for a in up if a["hooks"].prologue is not None} == {
                2 * length if placement is None else length}
            assert not any(getattr(form, "narrowed", 0) for a in up for form in a["hooks"].out_forms or ())


def _check_gated_read_boundaries(o_args, b300, hc: int, width: int, rank: int, bf16) -> None:
    """Verify constant-add `gemm` epilogues are never dropped and `sm75` Turing stays off Triton."""
    import numpy as np
    from jax.sharding import Mesh
    from kernel_compile import compiling_for
    from reference_error import assert_rows_near

    import dew
    from dew.nn import hyper_connections
    from dew.nn.kernels import gated_read as kernel_gated_read, gemm
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates.hooks import Hook
    from dew.nn.numerics import Numerics

    wide_dim = hc * width

    def epilogued_up(gates, w_up, normed, d_read):
        def fwd(g, w, n):
            up = gemm.gemm(g.reshape(-1, rank), w, None, epilogue=Hook(lambda acc: acc + 1.0),
                           out_dtype=bf16, interpret_on_cpu=True).reshape(g.shape[0], g.shape[1], wide_dim)
            return hyper_connections._gated_read(hc, up, n)

        out, pull = jax.vjp(fwd, gates, w_up, normed)
        return out, pull(d_read)

    with generation.assumed("sm90", interpreted=True):
        ep_got = dew.jit(epilogued_up)(*o_args[:4])
        ep_ref = jax.jit(epilogued_up)(*o_args[:4])
    for g, r in zip(jax.tree.leaves(ep_got), jax.tree.leaves(ep_ref), strict=True):
        g_arr, r_arr = np.asarray(g, np.float64), np.asarray(r, np.float64)
        assert_rows_near(g_arr.reshape(-1, g_arr.shape[-1]), r_arr.reshape(-1, r_arr.shape[-1]),
                         "epilogued up gemm", scaled=2e-2)

    # Turing (`sm75`) lacks Triton: neither remat FP16 gated read nor direct `read_reverse` launches it.
    t4 = Mesh(compile_only_gpus("sm75", 1), ("data",))
    fp16 = jnp.float16
    fp16_specs = (jax.ShapeDtypeStruct((2, 8, rank), fp16), jax.ShapeDtypeStruct((rank, wide_dim), fp16),
                  jax.ShapeDtypeStruct((2, 8, wide_dim), fp16), jax.ShapeDtypeStruct((2, 8, width), fp16))
    fp16_fwd = _dot_gated_read(hc, fp16)

    def remat_fp16(gates, w_up, normed, d_read):
        out, pull = jax.vjp(jax.checkpoint(fp16_fwd), gates, w_up, normed)
        return out, pull(d_read)

    rev_specs = (jax.ShapeDtypeStruct((2, 8, wide_dim), fp16), jax.ShapeDtypeStruct((2, 8, hc, width), fp16),
                 jax.ShapeDtypeStruct((2, 8, width), fp16))
    with compiling_for("sm75", t4):
        t4_remat = dew.jit(remat_fp16).trace(*fp16_specs).lower()
        t4_direct = jax.jit(kernel_gated_read.read_reverse).trace(*rev_specs).lower()
        t4_calls = [call.name.split("__")[0]
                    for low in (t4_remat, t4_direct) for call in kernel_calls(low, unrun=True)]
    assert "gated_read_reverse" not in t4_calls, t4_calls
    with compiling_for("sm103", b300):
        b300_remat = dew.jit(remat_fp16).trace(*fp16_specs).lower()
        b300_calls = [call.name.split("__")[0] for call in kernel_calls(b300_remat, unrun=True)]
    assert "gated_read_reverse" in b300_calls, b300_calls

    # Inner `Numerics(forms="accurate")` under ambient fast `dew.jit` preserves nonzero slope at bf16 up=20.
    bf16_fwd = _dot_gated_read(hc, bf16)

    def inner_accurate(gates, w_up, normed, d_read):
        def fwd(g, w, n):
            with generation.run_precision(Numerics(forms="accurate")):
                return bf16_fwd(g, w, n)

        _, pull = jax.vjp(fwd, gates, w_up, normed)
        return pull(d_read)

    acc_args = (jnp.ones((1, 8, rank), bf16), jnp.full((rank, wide_dim), 20.0 / rank, bf16),
                jnp.ones((1, 8, wide_dim), bf16), jnp.ones((1, 8, width), bf16))
    with generation.assumed("sm90", interpreted=True):
        _, acc_dw_got, _ = dew.jit(inner_accurate)(*acc_args)
        _, acc_dw_ref, _ = jax.jit(inner_accurate)(*acc_args)
    assert float(np.abs(np.asarray(acc_dw_got, np.float64)).min()) > 0.0, acc_dw_got
    assert_rows_near(np.asarray(acc_dw_got, np.float64), np.asarray(acc_dw_ref, np.float64),
                     "inner accurate logistic slope", scaled=1e-2)

    # Genuine narrow bf16 reduce/divide followed by `.astype(f32)` keeps the outer widening cast outside
    # `wide.Narrowed` while still launching `gated_read_reverse`; widened `mean(..., dtype=f32)` with a
    # bf16-widened cotangent keeps the fp32 cotangent and launches `gated_read_reverse`.
    _check_gated_read_dtypes(b300, hc, width, rank, bf16)


def _check_gated_read_dtypes(b300, hc: int, width: int, rank: int, bf16) -> None:
    """Verify narrow reduce/divide + `.astype(f32)` and widened `mean(dtype=f32)` + cast cotangent."""
    import numpy as np
    from kernel_compile import compiling_for
    from reference_error import assert_rows_near

    import dew
    from dew.nn import activations
    from dew.nn.kernels.lowered import kernel_calls

    wide_dim = hc * width

    def gated_prod(g, w, n, ways: int = hc):
        up = jax.lax.dot_general(g, w, (((2,), (0,)), ((), ())),
                                 preferred_element_type=jnp.float32).astype(bf16)
        streams = (*up.shape[:-1], ways, width)
        return activations.logistic(up).reshape(streams) * n.reshape(streams)

    def narrow_mean_f32(gates, w_up, normed, d_read, ways: int = hc):
        out, pull = jax.vjp(
            lambda g, w, n: (jax.lax.reduce_sum(gated_prod(g, w, n, ways), (2,)) / bf16(ways)
                             ).astype(jnp.float32), gates, w_up, normed)
        return out, pull(d_read)

    nm_streams = (jnp.zeros((1, 8, hc, width), bf16).at[:, :, 0, :].set(bf16(2.0))
                  .at[:, :, 1, :].set(bf16(1.0 / 128.0)).reshape(1, 8, wide_dim))
    nm_args = (jnp.zeros((1, 8, rank), bf16), jnp.zeros((rank, wide_dim), bf16), nm_streams,
               jnp.ones((1, 8, width), jnp.float32))
    with generation.assumed("sm90", interpreted=True):
        nm_got, nm_grads_got = dew.jit(narrow_mean_f32)(*nm_args)
        nm_ref, nm_grads_ref = jax.jit(narrow_mean_f32)(*nm_args)
    assert float(np.asarray(nm_got, np.float64).flat[0]) == 0.25, nm_got
    assert float(np.asarray(nm_ref, np.float64).flat[0]) == 0.25, nm_ref
    for g, r in zip(nm_grads_got, nm_grads_ref, strict=True):
        g_arr, r_arr = np.asarray(g, np.float64), np.asarray(r, np.float64)
        assert_rows_near(g_arr.reshape(-1, g_arr.shape[-1]), r_arr.reshape(-1, r_arr.shape[-1]),
                         "narrow mean cast f32", scaled=2e-2)
    nm_specs = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in nm_args)
    with compiling_for("sm103", b300):
        nm_calls = [call.name.split("__")[0]
                    for call in kernel_calls(dew.jit(narrow_mean_f32).trace(*nm_specs).lower(), unrun=True)]
    assert "gated_read_reverse" in nm_calls, nm_calls
    _check_narrowed_forward_sm103(b300, hc, width, rank, bf16, nm_streams)

    def wide_mean_f32(gates, w_up, normed, d_read_bf16):
        out, pull = jax.vjp(lambda g, w, n: jnp.mean(gated_prod(g, w, n), axis=-2, dtype=jnp.float32),
                            gates, w_up, normed)
        return out, pull(d_read_bf16.astype(jnp.float32))

    wm_args = (jnp.ones((1, 8, rank), bf16), jnp.full((rank, wide_dim), 1.0 / rank, bf16),
               nm_streams, jnp.ones((1, 8, width), bf16))
    with generation.assumed("sm90", interpreted=True):
        wm_got, wm_grads_got = dew.jit(wide_mean_f32)(*wm_args)
        wm_ref, wm_grads_ref = jax.jit(wide_mean_f32)(*wm_args)
    for g, r in zip((wm_got, *wm_grads_got), (wm_ref, *wm_grads_ref), strict=True):
        g_arr, r_arr = np.asarray(g, np.float64), np.asarray(r, np.float64)
        assert_rows_near(g_arr.reshape(-1, g_arr.shape[-1]), r_arr.reshape(-1, r_arr.shape[-1]),
                         "wide mean f32 with cast cotangent", scaled=2e-2)
    wm_specs = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in wm_args)
    with compiling_for("sm103", b300):
        wm_calls = [call.name.split("__")[0]
                    for call in kernel_calls(dew.jit(wide_mean_f32).trace(*wm_specs).lower(), unrun=True)]
    assert "gated_read_reverse" in wm_calls, wm_calls


def _check_narrowed_forward_sm103(b300, hc: int, width: int, rank: int, bf16, nm_streams) -> None:
    """Verify generic 8-stream `fusion.narrowed_epilogue` wide accumulation, zero-spill compiled `sm103`
    unsharded and Explicit row-sharded forward launches (rows 17898, 17918), and FP8 sum promotion safety
    via `at_least_fp32` (row 17917)."""
    import numpy as np
    from jax.sharding import AxisType, Mesh, NamedSharding
    from kernel_compile import compiling_for
    from reference_error import assert_rows_near

    import dew
    from dew.nn import activations
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import assembled, kernel_names, refusals
    from dew.nn.kernels.templates.gemm import wide

    hc8, g_rows, g_width, g_rank = 8, 256, 256, 128

    def generic_narrow(g, w, streams):
        up = jax.lax.dot_general(g, w, (((2,), (0,)), ((), ())),
                                 preferred_element_type=jnp.float32).astype(bf16)
        ways = streams.shape[2]
        gated = activations.logistic(up).reshape(*up.shape[:-1], ways, streams.shape[-1]) * streams
        return jax.lax.reduce_sum(gated, (2,)) / bf16(ways)

    rng8 = np.random.default_rng(17898)
    g8 = jnp.asarray(rng8.uniform(-0.5, 0.5, (1, g_rows, g_rank)), bf16).at[:, 0, :].set(bf16(0.0))
    w8 = jnp.asarray(rng8.uniform(-0.1, 0.1, (g_rank, hc8 * g_width)), bf16)
    s8_streams = (jnp.asarray(rng8.uniform(-1.0, 1.0, (1, g_rows, hc8, g_width)), bf16)
                  .at[:, 0, :, :].set(bf16(1.0 / 128.0)).at[:, 0, 0, :].set(bf16(2.0)))
    with (generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"),
          tuning.seen() as generic_launches):
        got8 = dew.jit(generic_narrow)(g8, w8, s8_streams)
    narrowed_launches = [
        launch for launch in generic_launches
        if isinstance(launch.op, grouped_matmul.MosaicGmm)
        and any(getattr(form, "narrowed", 0) == wide.run_columns(hc8)
                for form in getattr(launch.arguments.arguments.get("hooks"), "out_forms", None) or ())
    ]
    assert narrowed_launches, [
        (type(launch.op).__name__, getattr(launch.arguments.arguments.get("hooks"), "out_forms", None))
        for launch in generic_launches
    ]
    up8_ref = (np.asarray(g8, np.float32) @ np.asarray(w8, np.float32)).astype(bf16)
    gate8_ref = np.asarray(activations.logistic(jnp.asarray(up8_ref))).reshape(1, g_rows, hc8, g_width)
    terms8_ref = (jnp.asarray(gate8_ref, bf16) * s8_streams).astype(jnp.float32)
    ref8 = jnp.sum(terms8_ref, axis=2).astype(bf16) / bf16(hc8)
    np.testing.assert_array_equal(np.asarray(got8[:, 0, :], np.float32),
                                  np.full((1, g_width), 0.12890625, np.float32))
    assert_rows_near(np.asarray(got8, np.float64).reshape(-1, g_width),
                     np.asarray(ref8, np.float64).reshape(-1, g_width),
                     "generic 8-stream narrowed fusion", scaled=2e-2)

    # Compile-only Blackwell `sm103` check for generic narrowed forward (4-stream, matching tcgen05's
    # 64-column read-out / 32B TMA row granularity) unsharded and Explicit row-sharded.
    b300_2 = Mesh(compile_only_gpus("sm103", 2), ("data",), axis_types=(AxisType.Explicit,))
    sm103_rows, sm103_width = 4096, 1024
    for sm103_mesh, sharded in ((b300, False), (b300_2, True)):
        rows_s = NamedSharding(sm103_mesh, P("data") if sharded else P())
        rep_s = NamedSharding(sm103_mesh, P())
        batch_n = 2 if sharded else 1
        specs4 = (jax.ShapeDtypeStruct((batch_n, sm103_rows, g_rank), bf16, sharding=rows_s),
                  jax.ShapeDtypeStruct((g_rank, hc * sm103_width), bf16, sharding=rep_s),
                  jax.ShapeDtypeStruct((batch_n, sm103_rows, hc, sm103_width), bf16, sharding=rows_s))
        with contextlib.ExitStack() as stack:
            stack.enter_context(compiling_for("sm103", sm103_mesh))
            if sharded:
                stack.enter_context(jax.set_mesh(sm103_mesh))
            stack.enter_context(generation.chosen(grouped_matmul="mosaic"))
            stack.enter_context(refusals.scope())
            lowered4 = dew.jit(generic_narrow).trace(*specs4).lower()
            calls4 = kernel_calls(lowered4, unrun=True)
            narrowed_calls = [
                call for call in calls4
                if kernel_names.kernel_of(call.name)[0] == "dew_gmm"
                and any(shape == (sm103_rows, sm103_width) for shape, _ in call.signature[1])
                and not any(shape == (sm103_rows, hc * sm103_width) for shape, _ in call.signature[1])
            ]
            assert narrowed_calls, (sharded, [(c.name, c.signature[1]) for c in calls4])
            exe4 = lowered4.compile()
            assert not refusals.misses()
            wanted = {(kernel_names.kernel_of(call.name)[0], call.launch) for call in narrowed_calls}
            gmm_bins = [(b.kernel, b.launch, b.registers, b.frame, b.spills)
                        for b in assembled.binaries(exe4) if (b.kernel, b.launch) in wanted]
        assert gmm_bins and not [entry for entry in gmm_bins if entry[3] or entry[4]], (sharded, gmm_bins)

    def fp8_narrow_sum(g, w, streams):
        up = jax.lax.dot_general(g, w, (((2,), (0,)), ((), ())),
                                 preferred_element_type=jnp.float32).astype(bf16)
        gated = (activations.logistic(up).reshape(*up.shape[:-1], hc, width) * streams).astype(
            jnp.float8_e4m3fn)
        return jax.lax.reduce_sum(gated, (2,)).astype(jnp.float32)

    wide_dim = hc * width
    fp8_args = (jnp.ones((1, 8, rank), bf16), jnp.full((rank, wide_dim), 1.0 / rank, bf16),
                nm_streams.reshape(1, 8, hc, width))
    with generation.assumed("sm90", interpreted=True):
        fp8_got = dew.jit(fp8_narrow_sum)(*fp8_args)
        fp8_ref = jax.jit(fp8_narrow_sum)(*fp8_args)
    assert_rows_near(np.asarray(fp8_got, np.float64).reshape(-1, width),
                     np.asarray(fp8_ref, np.float64).reshape(-1, width),
                     "fp8 narrowed sum", scaled=2e-2)


def _check_gated_read_extras(step, scoped, typed, b300, hc: int, width: int, rank: int, bf16) -> None:
    """Verify `gemm_epilogue='xla'` stays off `read_reverse`, standalone bf16 `logistic` saves no fp32 slope,
    and `other` fusion applies strictly to autodiff `add_jaxvals_p` under fast numerics."""
    import numpy as np
    from flax import linen as nn
    from kernel_compile import compiling_for
    from reference_error import assert_rows_near

    import dew
    from dew import algebra
    from dew.algebra import forms
    from dew.mesh import DEFAULT_RULES
    from dew.nn import activations
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.numerics import Numerics

    wide_dim = hc * width
    with compiling_for("sm103", b300), nn.logical_axis_rules(DEFAULT_RULES):
        for call, choice in ((step, {"gemm_epilogue": "xla"}), (step, {"gated_read": "xla"}), (scoped, {})):
            with generation.chosen(**choice):
                xla_low = dew.jit(call).trace(*typed).lower()
                xla_calls = [call.name for call in kernel_calls(xla_low, unrun=True)]
            assert not any(name.startswith("gated_read_") for name in xla_calls), xla_calls

    x_spec = jax.ShapeDtypeStruct((2, 32, wide_dim), bf16)
    log_jaxpr = jax.make_jaxpr(lambda x, dy: jax.vjp(activations.logistic, x)[1](dy))(x_spec, x_spec)
    saved_f32 = [v for eq in log_jaxpr.jaxpr.eqns if eq.primitive.name != "remat2"
                 for v in eq.outvars if forms.is_array(v)
                 and forms.aval(v).dtype == jnp.float32 and forms.aval(v).shape == (2, 32, wide_dim)]
    assert not saved_f32, saved_f32

    bf16_fwd = _dot_gated_read(hc, bf16)

    def with_other(gates, w_up, normed, d_read, other_scale):
        out, pull = jax.vjp(lambda g, w, n: (bf16_fwd(g, w, n), n * other_scale), gates, w_up, normed)
        return out, pull((d_read, jnp.ones_like(normed)))

    keys = jax.random.split(jax.random.key(177690), 5)
    o_args = ((jax.random.normal(keys[0], (2, 8, rank)) * 0.5).astype(bf16),
              (jax.random.normal(keys[1], (rank, wide_dim)) * 0.1).astype(bf16),
              (jax.random.normal(keys[2], (2, 8, wide_dim)) * 0.5).astype(bf16),
              (jax.random.normal(keys[3], (2, 8, width)) * 0.5).astype(bf16),
              (jax.random.normal(keys[4], (2, 8, wide_dim)) * 0.5).astype(bf16))
    with generation.assumed("sm90", interpreted=True):
        got_out, got_grads = dew.jit(with_other)(*o_args)
        ref_out, ref_grads = jax.jit(with_other)(*o_args)
        rew_other = algebra.rewritten_program(jax.make_jaxpr(with_other)(*o_args).jaxpr)
    assert not any(eq.primitive.name == "add_any" for eq in rew_other.eqns), rew_other.eqns
    for g, r in zip(jax.tree.leaves((got_out, got_grads)), jax.tree.leaves((ref_out, ref_grads)),
                    strict=True):
        g_arr, r_arr = np.asarray(g, np.float64), np.asarray(r, np.float64)
        assert_rows_near(g_arr.reshape(-1, g_arr.shape[-1]), r_arr.reshape(-1, r_arr.shape[-1]),
                         "gated_read with other", scaled=2e-2)

    # Exact cancellation probe (`up=1, d_read=4, ways=4, other=-0.73046875`): default autodiff `add_jaxvals_p`
    # rounds its fp32 sum once (matching float64 truth ~0.00059), while explicit post-VJP `lax.add` and
    # accurate numerics keep the traced narrow rounding (cancelling to 0.0 identically to `jax.jit`).
    def with_explicit_add(gates, w_up, normed, d_read, other):
        out, pull = jax.vjp(bf16_fwd, gates, w_up, normed)
        dg, dw, dn = pull(d_read)
        return out, (dg, dw, dn + other)

    c_args = (jnp.ones((1, 8, rank), bf16), jnp.full((rank, wide_dim), 1.0 / rank, bf16),
              jnp.ones((1, 8, wide_dim), bf16), jnp.full((1, 8, width), 4.0, bf16),
              jnp.full((1, 8, wide_dim), -0.73046875, bf16))
    truth_dn = 1.0 / (1.0 + np.exp(-1.0)) - 0.73046875
    with generation.assumed("sm90", interpreted=True):
        _, (_, _, dn_fast) = dew.jit(with_other)(*c_args)
        _, (_, _, dn_explicit) = dew.jit(with_explicit_add)(*c_args)
        with generation.run_precision(Numerics(forms="accurate")):
            _, (_, _, dn_acc) = dew.jit(with_other)(*c_args)
    assert_rows_near(np.asarray(dn_fast, np.float64).reshape(-1, width),
                     np.full((8 * hc, width), truth_dn, np.float64),
                     "gated_read single-rounded other", scaled=1e-2)
    assert float(np.asarray(dn_explicit, np.float64).flat[0]) == 0.0, dn_explicit
    assert float(np.asarray(dn_acc, np.float64).flat[0]) == 0.0, dn_acc
    _check_gated_read_boundaries(o_args, b300, hc, width, rank, bf16)


def _check_gated_read_sm103(make_step, mode: str, hc: int, width: int, rank: int, bf16) -> None:
    """Compile a B300 (`sm103`) `GatedResidual` step for `mode`, verifying `gated_read_reverse` runs without
    spills, no saved fp32 slope residual stands in HLO, and extras hold on the unsharded arm."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding
    from kernel_compile import compiling_for

    import dew
    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn import hyper_connections
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import assembled, kernel_names, refusals
    from dew.nn.sharding import placing
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import _arrays, hlo_module

    aot_width, aot_rank = 256, 128
    aot_spec = hyper_connections.HyperConnections(hc_mult=hc, hc_lowrank=aot_rank, head="gated")
    aot_site = hyper_connections.GatedResidual(aot_spec, aot_width, dtype=bf16)
    aot_step = make_step(aot_site, remat=(mode == "remat"))
    aot_vars = nn.unbox(jax.eval_shape(aot_site.init, jax.random.key(0),
                                       jax.ShapeDtypeStruct((2, 32, hc, aot_width), bf16)))
    sharded = mode in ("auto", "explicit")
    axis_type = AxisType.Explicit if mode == "explicit" else AxisType.Auto
    b300 = Mesh(compile_only_gpus("sm103", 2 if sharded else 1), ("data",), axis_types=(axis_type,))
    rows_b = NamedSharding(b300, P("data") if sharded else P())
    rep_b = NamedSharding(b300, P())
    typed = (jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=rep_b), aot_vars),
             jax.ShapeDtypeStruct((2, 32, hc, aot_width), bf16, sharding=rows_b),
             jax.ShapeDtypeStruct((2, 32, aot_width), bf16, sharding=rows_b),
             jax.ShapeDtypeStruct((2, 32, hc), bf16, sharding=rows_b))
    with contextlib.ExitStack() as stack:
        stack.enter_context(compiling_for("sm103", b300))
        stack.enter_context(nn.logical_axis_rules(DEFAULT_RULES))
        if sharded:
            stack.enter_context(jax.set_mesh(b300))
            stack.enter_context(placing(Layout(min_shard=1)))
        stack.enter_context(refusals.scope())
        lowered = dew.jit(aot_step).trace(*typed).lower()
        found_calls = kernel_calls(lowered, unrun=True)
        exe = lowered.compile()
        assert not refusals.misses()
        binaries = assembled.binaries(exe, named=("gated_read_reverse",))
    local_rows = 32 if sharded else 64
    rev_keys = {kernel_names.kernel_of(c.name)[0] for c in found_calls
                if kernel_names.kernel_of(c.name)[0] == "gated_read_reverse"}
    assert rev_keys, [c.name for c in found_calls]
    rev_bins = [b for b in binaries if b.kernel == "gated_read_reverse"]
    assert rev_bins and not [b for b in rev_bins if b.frame or b.spills], rev_bins
    gmm_bins = [b for b in binaries if b.kernel == "dew_gmm"]
    assert gmm_bins and not [b for b in gmm_bins if b.frame or b.spills], gmm_bins
    if mode != "remat":
        narrow_keys = {
            (kernel_names.kernel_of(c.name)[0], c.launch) for c in found_calls
            if kernel_names.kernel_of(c.name)[0] == "dew_gmm"
            and any(shape == (local_rows, aot_width) for shape, _ in c.signature[1])
        }
        assert narrow_keys, [(c.name, c.signature[1]) for c in found_calls]
        narrow_bins = [b for b in gmm_bins if (b.kernel, b.launch) in narrow_keys]
        assert narrow_bins, (narrow_keys, gmm_bins)
    wide_dim = hc * aot_width
    module = hlo_module(exe)
    assert module is not None
    f32_slopes = [
        (inst.name, inst.opcode, elem, dims)
        for inst in hlo.instructions(module)
        if inst.entry and inst.opcode in ("fusion", "multiply", "logistic", "exponential")
        for elem, dims, _ in _arrays(inst.proto.shape)
        if elem == "f32" and dims and math.prod(dims) == local_rows * wide_dim
    ]
    assert not f32_slopes, f32_slopes
    if mode == "unsharded":
        scoped = make_step(aot_site, local=True)
        _check_gated_read_extras(aot_step, scoped, typed, b300, hc, width, rank, bf16)


def test_a_gated_heads_projection_exposes_the_values_its_pullback_reads():
    """A head has no injection. Its down projection can absorb the cast of the scaled gate while
    the reverse of the up projection consumes that cast. Both launches must agree on the saved value."""
    from kernel_compile import compiling_for

    import dew
    from dew.nn.hyper_connections import GatedResidual, HyperConnections
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import assembled

    site = GatedResidual(HyperConnections(hc_mult=4, hc_lowrank=320, head="gated"), 2048,
                         dtype=jnp.bfloat16, injects=False)
    streams = jax.ShapeDtypeStruct((1, 8192, 4, 2048), jnp.bfloat16)
    params = jax.eval_shape(site.init, jax.random.key(0), streams)

    def step(params, x, dy):
        read, pull = jax.vjp(lambda p, s: site.apply(p, s)[0], params, x)
        return read, pull(dy)

    dy = jax.ShapeDtypeStruct((1, 8192, 2048), jnp.bfloat16)
    with compiling_for("sm103", jax.sharding.Mesh(compile_only_gpus("sm103", 1), ("data",))):
        lowered = dew.jit(step).trace(params, streams, dy).lower()
        executable = lowered.compile()
    stores = [shape for call in kernel_calls(lowered, unrun=True) for shape, dtype in call.signature[1]
              if dtype == "bf16"]
    assert (8192, 2048) in stores, stores
    binaries = assembled.binaries(executable, named=("gated_read_reverse",))
    assert binaries and not any(binary.spills or binary.frame for binary in binaries), binaries


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("mode", ["unsharded", "auto", "explicit", "remat"],
                         ids=["one device", "Auto data split", "Explicit data split", "rematerialized"])
def test_a_gated_sites_backward_reaches_read_reverse_without_saving_an_f32_slope(mode):
    """Row 17769(3): a bf16 `GatedResidual` site (unsharded, rematerialized, or split over two devices on
    an Auto or Explicit data mesh) differentiated through `dew.jit` rewrites its forward narrowed read and
    its reverse together (`algebra.gated_read`): `wide.Narrowed` returns the interleaved bf16 up-projection
    residual beside the read with no de-interleave transpose, `gated_read.read_reverse` runs the reverse in
    one launch (and absorbs an independent `other` cotangent of the streams where available before `d_up`),
    the compiled `sm103` module holds zero saved fp32 slope residual and zero spills, `gemm_epilogue='xla'`
    stays on XLA, and every parameter and stream gradient (including `down_proj`/`inject_proj` cotangents)
    holds check 1 against `jax.jit` and float64 truth."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding
    from reference_error import assert_as_exact

    import dew
    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn import hyper_connections
    from dew.nn.sharding import placing

    hc, width, rank, bf16 = 4, 128, 64, jnp.bfloat16
    spec = hyper_connections.HyperConnections(hc_mult=hc, hc_lowrank=rank, head="gated")
    site = hyper_connections.GatedResidual(spec, width, dtype=bf16)
    f64_site = hyper_connections.GatedResidual(spec, width, dtype=jnp.float64)

    def make_step(module, *, remat: bool = False, local: bool = False):
        from dew import kernels

        def step(variables, streams, d_read, d_inj):
            def fwd(v, s):
                with kernels.use(gated_read="xla") if local else contextlib.nullcontext():
                    out = module.apply(v, s)
                assert isinstance(out, hyper_connections.GatedRead)
                return out.read, out.injection

            out, pull = jax.vjp(jax.checkpoint(fwd) if remat else fwd, variables, streams)
            return out, pull((d_read, d_inj))

        return step

    step = make_step(site, remat=(mode == "remat"))
    truth = make_step(f64_site, remat=(mode == "remat"))
    streams_spec = jax.ShapeDtypeStruct((2, 8, hc, width), bf16)
    init_vars = nn.unbox(jax.eval_shape(site.init, jax.random.key(0), streams_spec))
    n_leaves = len(jax.tree.leaves(init_vars))
    var_tree = jax.tree.structure(init_vars)

    def draw(seed: int):
        keys = jax.random.split(jax.random.key(17769 + seed), 5)
        pkeys = jax.tree.unflatten(var_tree, list(jax.random.split(keys[0], n_leaves)))
        params = jax.tree.map(lambda leaf, k: jax.random.normal(k, leaf.shape, leaf.dtype) * 0.1,
                              init_vars, pkeys)
        s = (jax.random.normal(keys[1], (2, 8, hc, width)) * 0.5).astype(bf16)
        dr = (jax.random.normal(keys[2], (2, 8, width)) * 0.5).astype(bf16)
        di = (jax.random.normal(keys[3], (2, 8, hc)) * 0.5).astype(bf16)
        return (params, s, dr, di)

    axis_type = AxisType.Explicit if mode == "explicit" else AxisType.Auto
    sharded = mode in ("auto", "explicit")
    mesh = Mesh(jax.devices()[:2], ("data",), axis_types=(axis_type,)) if sharded else None

    def drawn_placed(seed: int):
        args = draw(seed)
        if mesh is None:
            return args
        rows_sh, rep_sh = NamedSharding(mesh, P("data")), NamedSharding(mesh, P())
        return (jax.tree.map(lambda x: jax.device_put(x, rep_sh), args[0]),
                jax.device_put(args[1], rows_sh), jax.device_put(args[2], rows_sh),
                jax.device_put(args[3], rows_sh))

    with contextlib.ExitStack() as stack:
        stack.enter_context(generation.assumed("sm90", interpreted=True))
        stack.enter_context(nn.logical_axis_rules(DEFAULT_RULES))
        if mesh is not None:
            stack.enter_context(jax.set_mesh(mesh))
            stack.enter_context(placing(Layout(min_shard=1)))
        assert_as_exact(dew.jit(step), jax.jit(step), drawn_placed, f"gated read reverse ({mode})",
                        seeds=8, truth_fn=truth)

    _check_gated_read_sm103(make_step, mode, hc, width, rank, bf16)


def test_a_four_layer_weighted_mhc_decoder_lowers_cleanly_under_dew_jit():
    """Row 19538: a 4-layer bf16 weighted mHC decoder training step rewritten under `dew.jit` for compile-only
    `sm103` keeps every spliced region topologically ordered past its inputs' producers (zero unbound vars in
    the traced jaxpr and clean `lower()`), where stale `region.at` buckets placed a `statistics` region
    ahead of its `comb` producer and crashed `discharge_state`."""
    import collections

    from flax import linen as nn
    from jax._src import core as jax_core
    from jax.sharding import NamedSharding
    from kernel_compile import compiling_for
    from model_support import decoder

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn.hyper_connections import HyperConnections
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls, kernel_launches
    from dew.nn.kernels.templates import assembled
    from dew.nn.precision import FP32_SUMS
    from dew.training import MeshSpec

    def _unbound(closed) -> list[str]:
        found: list[str] = []

        def walk(jaxpr, path: str) -> None:
            scope = set(jaxpr.invars) | set(jaxpr.constvars)
            for place, eqn in enumerate(jaxpr.eqns):
                found.extend(f"{path} #{place} {eqn.primitive.name} reads unbound {var.aval}"
                             for var in eqn.invars if isinstance(var, jax_core.Var) and var not in scope)
                for sub_index, sub in enumerate(jax_core.jaxprs_in_params(eqn.params)):
                    walk(sub, f"{path}/{eqn.primitive.name}[{sub_index}]")
                scope.update(eqn.outvars)
            found.extend(f"{path} outvar unbound {var.aval}"
                         for var in jaxpr.outvars if isinstance(var, jax_core.Var) and var not in scope)

        walk(closed.jaxpr, "top")
        return found

    spec = HyperConnections(hc_mult=4, head="weighted")
    model = decoder().clone(num_layers=4, emb_features=256, num_heads=4, head_dim=64, mlp_features=512,
                            max_seq_len=64, dtype="bfloat16", hyper_connections=spec)
    params = nn.unbox(jax.eval_shape(model.init, jax.random.key(0), jnp.zeros((2, 64), jnp.int32)))

    def loss(params_, tokens):
        out = model.apply(params_, tokens)
        assert isinstance(out, jax.Array)
        return jnp.sum(out.astype(jnp.float32))

    def step(weights, tokens):
        return jax.value_and_grad(loss)(weights, tokens)

    mesh = MeshSpec().build(compile_only_gpus("sm103", 1))
    placed = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype,
                                                            sharding=NamedSharding(mesh, P())),
                          (params, jax.ShapeDtypeStruct((2, 64), jnp.int32)))
    for fp32_sums, matmul_ctx in ((False, contextlib.nullcontext()),
                                  (True, jax.default_matmul_precision(FP32_SUMS))):
        with compiling_for("sm103", mesh), nn.logical_axis_rules(DEFAULT_RULES), matmul_ctx:
            traced = dew.jit(step).trace(*placed)
            assert not _unbound(traced.jaxpr), _unbound(traced.jaxpr)[:5]
            lowered = traced.lower()
            calls = [call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)]
            assert calls, "expected native kernel calls in 4-layer weighted mHC lowering"
            if fp32_sums:
                launches = kernel_launches(lowered)
                by_name: collections.Counter[str] = collections.Counter()
                for call, times in launches:
                    by_name[call.name.split("__")[0]] += int(times)
                # 4 layers x 2 sites + 1 weighted hc_head = 9 map sites: all 8 post-mix sites fuse
                # `mix_streams + rms_statistics + flat @ fn.T` into `formed_statistics`, and all 9 fuse
                # backward `dstreams + d_fn` into `stream_map_reverse` with zero spills.
                tabled_stats = sum(
                    int(times) for call, times in launches
                    if call.name.split("__")[0] == "formed_statistics"
                    and any(dtype == "f32" and shape[-1] > 1 for shape, dtype in call.signature[1]))
                assert by_name["formed_statistics"] == 8 and tabled_stats == 8, (
                    by_name, tabled_stats,
                    [(c.name.split("__")[0], int(t), c.signature[1]) for c, t in launches
                     if c.name.split("__")[0] in ("formed_statistics", "formed_statistics_mixes")])
                assert by_name["stream_map_reverse"] == 9, (
                    by_name, [(c.name.split("__")[0], int(t), c.signature[0], c.signature[1])
                              for c, t in launches
                              if c.name.split("__")[0] in ("stream_map_reverse", "stream_map_gradient",
                                                           "formed_statistics", "dew_gmm", "dew_tgmm")])
                # A map product multiplies the streams' flattened row (`hc_mult * emb_features` wide). Only
                # layer 0's broadcast `enter_streams` map stays a product of the program's own (one call,
                # whatever branches its launch lowers): every other site's runs inside `formed_statistics`
                # and `stream_map_reverse`.
                wide = spec.hc_mult * 256

                def multiplies_row(eqn, wide: int = wide) -> bool:
                    return ((eqn.primitive is jax.lax.dot_general_p
                             and any(wide in getattr(var.aval, "shape", ()) for var in eqn.invars))
                            or any(multiplies_row(inner, wide)
                                   for body in jax_core.jaxprs_in_params(eqn.params) for inner in body.eqns))

                sites = [place for place, eqn in enumerate(traced.jaxpr.jaxpr.eqns) if multiplies_row(eqn)]
                assert len(sites) <= 1, [traced.jaxpr.jaxpr.eqns[place].primitive.name for place in sites]
                compiled = lowered.compile()
                bins = assembled.binaries(compiled, named=("stream_map_reverse", "formed_statistics"))
                assert {"stream_map_reverse", "formed_statistics"} <= {b.kernel.split("__")[0] for b in bins}
                assert all(b.spills == 0 and b.frame == 0 for b in bins), bins
    _check_leaf_maps_war_alias_scheduling()


def _check_leaf_maps_war_alias_scheduling() -> None:
    """Verify WAR anti-dependency preservation on a real `leaves.leaf_maps` aliased region: an intervening
    reader of `a` delayed by a rewritten producer still runs before the aliased write, stripping `aliased`
    flips the schedule, and a WAR+RAW cycle drops the aliased region cleanly."""
    from dew.algebra import fusion, leaves, program
    from dew.nn.kernels import generation

    def two_leaves(a, b, c):
        c1 = jnp.flip(c)
        r = jax.lax.dot(a, c1)
        return (a * 2.0) + 1.0, (b * 2.0) + 1.0, r

    shape_a = jax.ShapeDtypeStruct((256,), jnp.float32)
    shape_b = jax.ShapeDtypeStruct((128,), jnp.float32)
    jpr = jax.make_jaxpr(two_leaves)(shape_a, shape_b, shape_a).jaxpr
    idx = fusion.Index(jpr)
    with generation.assumed("sm103"):
        leaf_regions = leaves.leaf_maps(idx, set())
    assert len(leaf_regions) == 1, leaf_regions
    leaf_reg, var_a = leaf_regions[0], jpr.invars[0]
    assert var_a in leaf_reg.aliased, leaf_reg.aliased
    delay_c = fusion.Written((0,), (jpr.invars[2],), (jpr.eqns[0].outvars[0],), leaf_reg.at + 1,
                             lambda v: (jnp.flip(v),), ("delay_c",))
    accepted, order = program.plan_splice(jpr, [delay_c, leaf_reg], index=idx)
    assert len(accepted) == 2 and order.index((False, 1)) < order.index((True, 1)), order
    _, bad_order = program.plan_splice(jpr, [delay_c, leaf_reg._replace(aliased=())], index=idx)
    assert bad_order.index((True, 1)) < bad_order.index((False, 1)), bad_order
    reg_read = fusion.Written((1,), (var_a, leaf_reg.outputs[0]), (jpr.eqns[1].outvars[0],), 1,
                              lambda u, v: (jax.lax.dot(u, v),), ("read",))
    acc_cyc, ord_cyc = program.plan_splice(jpr, [reg_read, leaf_reg], index=idx)
    assert acc_cyc == [reg_read] and len(ord_cyc) == len(jpr.eqns), (acc_cyc, ord_cyc)

