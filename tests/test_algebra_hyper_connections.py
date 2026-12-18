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

    bf16, f32 = jnp.bfloat16, jnp.float32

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


def test_a_products_sum_with_itself_lowers_as_written():
    """A float32 product read twice by one sum (`y + y`: one reader of it) lowered through its compile point
    (`dew.jit`, an H100's launches interpreted): no map's reverse is matched (`statistics._reversed`, the
    product beside another term once), and the step computes as written (`jax.jit`), bit for bit."""
    import dew
    from dew.nn.precision import FP32_SUMS

    def step(x, w):
        y = x @ w
        return y + y

    keys = jax.random.split(jax.random.key(17575), 2)
    # Quarters, whose products and sums float32 holds exactly in any order.
    x, w = (jax.random.randint(key, shape, -8, 8).astype(jnp.float32) / 4
            for key, shape in zip(keys, ((16, 32), (32, 24)), strict=True))
    with generation.assumed("sm90", interpreted=True), jax.default_matmul_precision(FP32_SUMS):
        assert_equal(dew.jit(step)(x, w), jax.jit(step)(x, w))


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
