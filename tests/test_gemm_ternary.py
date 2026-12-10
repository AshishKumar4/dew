"""Check-1 accuracy, stage decode, BitNet b1.58 activation quantization + STE, sm80/sm90 compilation, and
TF32 grouped/dense Mosaic GEMM tests (`gemm.ternary_weight_product`, `formats.TernaryWeights`, rows 1464,
3428)."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import KernelCase
from generation_support import lowers
from kernel_compile import compile_mosaic_kernels
from low_precision_support import StageRef, decoded_weight_dot
from reference_error import assert_as_exact

from dew.nn import precision
from dew.nn.kernels import formats, gemm, generation, grouped_matmul
from dew.nn.kernels.templates.gemm import factored, packed


def test_ternary_weights_pack_decode_and_stage_match_bitwise():
    """`formats.TernaryWeights` packs 16 2-bit codes per uint32 word (`0->0`, `1->+1`, `2->-1`, `3->0`),
    matches a stage's decode (`packed.stage_decoded_words`) bitwise, and validates form version & scale
    shapes (row 1464)."""
    rng = np.random.default_rng(1464)
    w = jnp.asarray(rng.standard_normal((256, 64)), jnp.float32)
    packed_w = formats.TernaryWeights.of(w)
    assert packed_w.checked() is packed_w
    assert packed_w.words.shape == (64, 16)
    vals = np.asarray(packed_w.unscaled(jnp.float32))
    assert set(np.unique(vals)).issubset({-1.0, 0.0, 1.0})

    out = StageRef(np.zeros((64, 256), dtype=jnp.bfloat16))
    packed.stage_decoded_words([StageRef(packed_w.words)], out, packed.weight_format("ternary"),
                               interpret=True)
    np.testing.assert_array_equal(np.asarray(out.arr.T, np.float32), vals)

    # Code 3 (0b11) decodes cleanly to 0.0.
    all_threes = jnp.full((16, 64), jnp.uint32(0xFFFFFFFF))
    np.testing.assert_array_equal(np.asarray(formats.ternary_codes(all_threes, jnp.float32)),
                                  np.zeros((256, 64), np.float32))
    bad = dataclasses.replace(packed_w, form=bytes(8))
    with pytest.raises(ValueError):
        bad.checked()
    with pytest.raises(ValueError):
        formats.TernaryWeights.of(jnp.ones((128, 64), jnp.float32))

    # P0 #4: zero-depth weights pack, decode, and multiply to zeros without reshape(-1, ..., 0) crash.
    empty_w = formats.TernaryWeights.of(jnp.zeros((0, 64), jnp.float32))
    assert empty_w.unscaled(jnp.float32).shape == (0, 64)
    assert empty_w.decoded(jnp.float32).shape == (0, 64)
    out_empty = gemm.ternary_weight_product(jnp.ones((16, 0), jnp.bfloat16), empty_w,
                                            out_dtype=jnp.float32, interpret_on_cpu=False)
    np.testing.assert_array_equal(np.asarray(out_empty), np.zeros((16, 64), np.float32))
    # And pulled back under a jit: an empty gradient.
    empty_product = functools.partial(gemm.ternary_weight_product, weights=empty_w,
                                      quantize_activations=False, out_dtype=jnp.float32)
    pull = jax.jit(lambda dy: jax.vjp(empty_product, jnp.ones((16, 0), jnp.float32))[1](dy))
    (d_empty,) = pull(jnp.ones((16, 64), jnp.float32))
    assert d_empty.shape == (16, 0)


@pytest.mark.parametrize("devices", [2, 4], ids=["whole groups a device", "groups cut by the devices"])
@pytest.mark.mesh(devices=4)
def test_a_depth_split_ternary_matrix_decodes_on_an_explicit_mesh(devices):
    """A 512-deep ternary matrix whose depth an Explicit 'tensor' axis splits (its words' last axis: two
    devices each a whole 256-deep group, or four each half a group), jitted: its codes are the unsplit
    matrix's, placed by the same depth. Each group's staged order is undone where it lies, as an NVFP4
    matrix's (`formats._unstaged`; row 14097's class: a gather across the split depth
    had no placement)."""
    from jax.sharding import AxisType, PartitionSpec

    rng = np.random.default_rng(14098)
    weights = formats.TernaryWeights.of(jnp.asarray(rng.standard_normal((512, 64)), jnp.float32))
    expected = np.asarray(weights.unscaled(jnp.float32))
    mesh = jax.make_mesh((devices,), ("tensor",), axis_types=(AxisType.Explicit,),
                         devices=jax.devices()[:devices])
    with jax.set_mesh(mesh):
        deep = PartitionSpec(None, "tensor")
        placed = dataclasses.replace(weights, words=jax.device_put(weights.words, deep))
        codes = jax.jit(lambda each: each.unscaled(jnp.float32))(placed)
    assert jax.typeof(codes).sharding.spec[0] == "tensor"
    np.testing.assert_array_equal(np.asarray(codes), expected)


@pytest.mark.parametrize("columns", [False, True], ids=["a-scale-a-matrix", "a-scale-a-column"])
@pytest.mark.parametrize("interpret", [False, True], ids=["xla", "mosaic"])
def test_a_ternary_matrixs_columns_multiply_as_its_products_columns(interpret, columns):
    """A ternary matrix's output columns in spans that cut its tiles (5 to 70 and 130 to 161, 96 columns,
    `TernaryWeights.columns`), its scale one a matrix or one a column, multiplied on the XLA route and the
    interpreted Mosaic one (its narrower matrix padded to whole tiles and trimmed) are those columns of its
    whole product, bit for bit, its rows quantized a token at a time alike, each product's route the one asked
    (row 15047)."""
    spans = ((5, 70), (130, 161))
    rng = np.random.default_rng(15047)
    values = rng.integers(-1, 2, size=(256, 192)).astype(np.float32)
    scale = np.exp2(np.arange(192) % 5 - 2.0).astype(np.float32) if columns else np.float32(0.5)
    weights = formats.TernaryWeights.of(values, scale=scale)
    rows = jnp.asarray(rng.integers(-3, 4, size=(40, 256)), jnp.bfloat16)
    kernel = "mosaic" if interpret else "xla"

    def product(weights):
        ctx = generation.chosen(grouped_matmul="mosaic") if interpret else contextlib.nullcontext()
        with generation.assumed("sm90"), ctx, generation.routes() as routes:
            got = gemm.ternary_weight_product(rows, weights, out_dtype=jnp.float32,
                                              interpret_on_cpu=interpret)
        assert any(route.kernel == kernel for route in routes), (kernel, routes)
        return np.asarray(got)

    kept = weights.columns(spans)
    assert kept.shape == (256, 96)
    whole = product(weights)
    sliced = np.concatenate([whole[:, start:end] for start, end in spans], -1)
    np.testing.assert_array_equal(product(kept).view(np.uint32), sliced.view(np.uint32))


def test_ternary_weight_product_holds_check_1_on_both_routes():
    """`gemm.ternary_weight_product` holds check 1 on both the default XLA and the interpreted Mosaic route
    at a per-column scale (row 1464)."""
    def draw(seed):
        rng = np.random.default_rng(1464 + seed)
        x = jnp.asarray(rng.standard_normal((128, 256)) / np.sqrt(256), jnp.bfloat16)
        w = jnp.asarray(rng.standard_normal((256, 64)), jnp.float32)
        scale = jnp.asarray(rng.uniform(0.5, 2.5, size=(64,)), jnp.float32)
        return x, formats.TernaryWeights.of(w, scale=scale)

    for interpret in (False, True):
        def dew_fn(x, weights, *, interpret=interpret):
            ctx = generation.chosen(grouped_matmul="mosaic") if interpret else contextlib.nullcontext()
            with ctx:
                return gemm.ternary_weight_product(x, weights, quantize_activations=False,
                                                   out_dtype=jnp.float32, interpret_on_cpu=interpret)

        assert_as_exact(jax.jit(dew_fn), jax.jit(decoded_weight_dot), draw,
                        f"ternary_weight interp={interpret}",
                        seeds=8, truth_fn=functools.partial(decoded_weight_dot, dtype=jnp.float64))


def test_a_grouped_ternary_weight_product_is_exact_at_every_scale_shape():
    """A grouped ternary product of small integer rows is its decoded ragged dot exactly at a scalar, a
    per-column, a per-group and a per-group-column scale, on both routes and through `gemm.gemm` (row
    1464)."""
    rng = np.random.default_rng(1465)
    x_g = jnp.asarray(rng.integers(-3, 4, size=(64, 256)), jnp.bfloat16)
    w_g = jnp.asarray(rng.standard_normal((2, 256, 64)), jnp.float32)
    sizes = jnp.asarray([40, 24], jnp.int32)
    for scale in (2.0, rng.choice([0.5, 2.0], size=(64,)), [[[0.5]], [[2.0]]],
                  rng.choice([0.5, 2.0], size=(2, 1, 64))):
        bank = formats.TernaryWeights.of(w_g, scale=jnp.asarray(scale, jnp.float32))
        ref = jax.lax.ragged_dot(x_g.astype(jnp.float32), bank.decoded(jnp.float32), sizes,
                                 preferred_element_type=jnp.float32)
        for interpret in (False, True):
            ctx = generation.chosen(grouped_matmul="mosaic") if interpret else contextlib.nullcontext()
            with ctx:
                got = gemm.ternary_weight_product(x_g, bank, sizes, quantize_activations=False,
                                                  out_dtype=jnp.float32, interpret_on_cpu=interpret)
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
        np.testing.assert_array_equal(np.asarray(gemm.gemm(x_g, bank, sizes, out_dtype=jnp.float32)),
                                      np.asarray(ref))


@pytest.mark.mesh(devices=2)
def test_a_column_split_ternary_pullback_over_an_odd_half_width_runs_on_an_explicit_mesh():
    """A ternary product 6146 columns wide (3073 a device) whose per-column scale an Explicit axis of two
    devices splits by those columns, its cotangent placed as its output is and unplaced, jitted under its
    mesh and outside its context (the placed arguments' types carrying it): its rows' gradient is the unsplit
    one's, exactly over small integers, its rows whole."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(14261)
    values = rng.integers(-1, 2, (256, 6146)).astype(np.float32)
    scale = np.exp2(rng.integers(-2, 3, (6146,))).astype(np.float32)
    weights = formats.TernaryWeights.of(values * scale, scale=scale)
    rows = rng.integers(-3, 4, (8, 256)).astype(np.float32)
    cotangent = rng.integers(-3, 4, (8, 6146)).astype(np.float32)

    def pulled(rows, weights, cotangent, placed=False):
        out, pull = jax.vjp(lambda rows: gemm.ternary_weight_product(
            rows, weights, quantize_activations=False, out_dtype=jnp.float32), rows)
        return pull(jax.sharding.reshard(cotangent, jax.typeof(out).sharding) if placed else cotangent)[0]

    plain = pulled(jnp.asarray(rows), weights, jnp.asarray(cotangent))
    mesh = jax.make_mesh((2,), ("tensor",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    placed = dataclasses.replace(weights, scale=jax.device_put(
        jnp.asarray(weights.scale), NamedSharding(mesh, PartitionSpec("tensor"))))
    for cotangent_placed, in_context in itertools.product((True, False), (True, False)):
        held = (jax.device_put(cotangent, NamedSharding(mesh, PartitionSpec())) if cotangent_placed
                else cotangent)
        with jax.set_mesh(mesh) if in_context else contextlib.nullcontext():
            grad = jax.jit(functools.partial(pulled, placed=cotangent_placed))(
                jax.device_put(rows, NamedSharding(mesh, PartitionSpec())), placed, held)
        np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain),
                                      err_msg=f"placed={cotangent_placed} in_context={in_context}")


@pytest.mark.mesh(devices=2)
def test_an_eager_ternary_pullback_of_explicitly_split_rows_runs_outside_its_mesh():
    """A ternary product of rows an Explicit axis splits by their rows, pulled back eagerly (no `jit`)
    outside its mesh's context, the cotangent placed as the product is and unplaced: the rows' gradient is
    the unsplit one's, exactly over small integers, the pullback's seed made on the rows' own devices
    (an eager allocation at an abstract mesh had no devices)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(14264)
    values = rng.integers(-1, 2, (256, 64)).astype(np.float32)
    weights = formats.TernaryWeights.of(values, scale=jnp.float32(1.0))
    rows = rng.integers(-3, 4, (16, 256)).astype(np.float32)
    cotangent = rng.integers(-3, 4, (16, 64)).astype(np.float32)

    def product(rows):
        return gemm.ternary_weight_product(rows, weights, quantize_activations=False, out_dtype=jnp.float32)

    plain = jax.vjp(product, jnp.asarray(rows))[1](jnp.asarray(cotangent))[0]
    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    split = NamedSharding(mesh, PartitionSpec("data"))
    out, pull = jax.vjp(product, jax.device_put(rows, split))
    for held in (jax.device_put(cotangent, out.sharding), jnp.asarray(cotangent)):
        (grad,) = pull(held)
        np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain))


@pytest.mark.mesh(devices=2)
def test_a_broadcasts_transpose_sums_a_split_cotangent_keeping_its_placement():
    """`sharding.unbroadcast` of a `[8, 16, 64]` cotangent an Explicit axis splits by its leading rows, back
    to each operand shape broadcast to it (a rank-changing `[1, 64]` under a batch axis, a widened `[8, 1,
    64]`, a trailing `[64]`, a scalar), jitted under its mesh and outside its context: the sum JAX's own
    broadcast pullback gives of the plain cotangent, exactly over small integers, its placement the split
    cotangent's sum's where its rows remain (a pullback traced from plain zeros refused
    the split cotangent)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import sharding

    rng = np.random.default_rng(14373)
    cotangent = rng.integers(-3, 4, (8, 16, 64)).astype(np.float32)
    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    split = jax.device_put(cotangent, NamedSharding(mesh, PartitionSpec("data")))
    for shape in ((1, 64), (8, 1, 64), (64,), ()):
        _, pull = jax.vjp(lambda wide: jnp.broadcast_to(wide, cotangent.shape), jnp.zeros(shape, jnp.float32))
        (plain,) = pull(jnp.asarray(cotangent))
        for in_context in (True, False):
            with jax.set_mesh(mesh) if in_context else contextlib.nullcontext():
                summed = jax.jit(lambda each, shape=shape: sharding.unbroadcast(each, shape))(split)
            assert summed.shape == shape, (shape, in_context)
            np.testing.assert_array_equal(np.asarray(summed), np.asarray(plain),
                                          err_msg=f"{shape} {in_context}")
            if len(shape) == 3:
                assert summed.sharding.spec[0] == "data", (shape, in_context, summed.sharding)


@pytest.mark.mesh(devices=2)
def test_an_expert_split_ternary_banks_column_scales_run_on_an_explicit_mesh():
    """A grouped ternary product of two experts whose per-group column scales (`[2, 1, 128]`) an Explicit
    'expert' axis splits, over replicated rows one an expert, jitted under its mesh: its product is the
    unsplit one's, exactly over small integers, each row reading its group's scales by the one placed
    group-to-row mapping (`templates.axes.at_rows`; a repeat along the split axis)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(14262)
    values = rng.integers(-1, 2, (2, 256, 128)).astype(np.float32)
    scale = np.exp2(rng.integers(-2, 3, (2, 1, 128))).astype(np.float32)
    bank = formats.TernaryWeights.of(values * scale, scale=scale)
    rows = rng.integers(-3, 4, (2, 256)).astype(np.float32)
    sizes = jnp.asarray([1, 1], jnp.int32)

    def product(rows, bank):
        return gemm.ternary_weight_product(rows, bank, sizes, quantize_activations=False,
                                           out_dtype=jnp.float32)

    plain = product(jnp.asarray(rows), bank)
    mesh = jax.make_mesh((2,), ("expert",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
        placed = dataclasses.replace(bank, scale=jax.device_put(
            jnp.asarray(bank.scale), NamedSharding(mesh, PartitionSpec("expert"))))
        got = jax.jit(product)(jax.device_put(rows, NamedSharding(mesh, PartitionSpec())), placed)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(plain))
    np.testing.assert_array_equal(np.asarray(plain, np.float64),
                                  np.stack([rows[e].astype(np.float64) @ (values[e] * scale[e])
                                            for e in range(2)]))


def test_a_ternary_weight_product_quantizes_its_activations_as_bitnet_does():
    """BitNet b1.58's per-token int8 activation quantization, a zero row's product zero, and the unquantized
    straight-through gradient in the rows and the scale, on both routes (row 1464)."""
    rng = np.random.default_rng(1466)
    x_bit = jnp.asarray(rng.standard_normal((32, 256)), jnp.bfloat16).at[0].set(0.0)
    w_bit = formats.TernaryWeights.of(jnp.asarray(rng.standard_normal((256, 64)), jnp.float32))
    x_f32 = x_bit.astype(jnp.float32)
    peak = jnp.max(jnp.abs(x_f32), axis=-1)
    safe_peak = jnp.where(peak > 0, peak, jnp.float32(1.0))
    x_q = jnp.clip(jnp.round(precision.divided(x_f32, safe_peak[:, None]) * jnp.float32(127.0)),
                   -128.0, 127.0)
    w_bf16 = w_bit.unscaled(jnp.bfloat16)
    dot_int = jax.lax.dot(x_q.astype(jnp.bfloat16), w_bf16, preferred_element_type=jnp.float32)
    ref_bit = precision.twice_scaled(precision.divided(dot_int, jnp.float32(127.0)),
                                     peak[:, None], w_bit.scale)
    max_col = int(jnp.argmax(jnp.abs(x_bit[1])))
    tan_x = jnp.zeros_like(x_bit).at[1, max_col].set(jnp.bfloat16(1.0))
    dx_exact = (jax.lax.dot(jnp.ones((32, 64), jnp.bfloat16), w_bf16.T,
                            preferred_element_type=jnp.float32) * w_bit.scale).astype(jnp.bfloat16)
    dscale_exact = jnp.sum(precision.twice_scaled(precision.divided(dot_int, jnp.float32(127.0)),
                                                  peak[:, None], jnp.float32(1.0)))
    jvp_exact = jax.lax.dot(tan_x, w_bf16, preferred_element_type=jnp.float32) * w_bit.scale
    assert np.asarray(dx_exact[1, max_col]) != 0.0
    for interpret in (False, True):
        ctx = generation.chosen(grouped_matmul="mosaic") if interpret else contextlib.nullcontext()
        with ctx:
            got_bit = gemm.ternary_weight_product(x_bit, w_bit, quantize_activations=True,
                                                  out_dtype=jnp.float32, interpret_on_cpu=interpret)
            _, (dx, dscale) = jax.value_and_grad(
                lambda a, s, interpret=interpret: jnp.sum(gemm.ternary_weight_product(
                    a, dataclasses.replace(w_bit, scale=s), quantize_activations=True,
                    out_dtype=jnp.float32, interpret_on_cpu=interpret)),
                argnums=(0, 1))(x_bit, w_bit.scale)
            _, y_tan = jax.jvp(
                lambda a, interpret=interpret: gemm.ternary_weight_product(
                    a, w_bit, quantize_activations=True, out_dtype=jnp.float32, interpret_on_cpu=interpret),
                (x_bit,), (tan_x,))
        np.testing.assert_array_equal(np.asarray(got_bit[0]), np.zeros((64,), np.float32))
        np.testing.assert_array_equal(np.asarray(got_bit), np.asarray(ref_bit))
        np.testing.assert_array_equal(np.asarray(dx), np.asarray(dx_exact))
        np.testing.assert_array_equal(np.asarray(dscale), np.asarray(dscale_exact))
        np.testing.assert_array_equal(np.asarray(y_tan[1]), np.asarray(jvp_exact[1]))


@pytest.mark.parametrize("gpu", [pytest.param("sm80", marks=lowers("sm80")),
                                 pytest.param("sm90", marks=lowers("sm90"))])
def test_a_ternary_weight_product_compiles_spill_free(gpu: str):
    """The ternary product's Mosaic launch compiles spill-free on a compile-only sm80 and sm90 (row 1464)."""
    if generation.compile_only_gpus(gpu):
        x_s = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
        w_sample = formats.TernaryWeights.of(np.ones((256, 128), np.float32))
        w_spec = jax.tree.map(lambda a: jax.ShapeDtypeStruct(np.shape(a), np.asarray(a).dtype), w_sample)

        def compiled_ternary(a, w):
            with generation.chosen(grouped_matmul="mosaic"):
                return gemm.ternary_weight_product(a, w, out_dtype=jnp.bfloat16)

        with generation.assumed(gpu), generation.chosen(grouped_matmul="mosaic"):
            records = compile_mosaic_kernels(
                [KernelCase(f"ternary_weight_{gpu}",
                            lambda fn=compiled_ternary, x=x_s, w=w_spec: (fn, (x, w)))], gpu)
        for rec in records:
            assert not rec.get("error"), rec
            assert rec["kernels"], rec
            assert all(k.get("spilled") == 0 for k in rec["kernels"]), rec


@pytest.mark.parametrize("gpu", [pytest.param("sm80", marks=lowers("sm80")),
                                 pytest.param("sm90", marks=lowers("sm90")),
                                 pytest.param("sm100", marks=lowers("sm100"))])
def test_fp32_tf32_grouped_and_dense_gemm_derives_and_compiles_on_mosaic(gpu: str):
    """FP32 operands at `DEFAULT` precision (TF32) derive legal tiles and compile through `MosaicGmm` on
    sm80, sm90, and sm100, and transposed dX / dW derive on families with `transposes_tf32` (row 3428)."""
    f32 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float32)
    sizes = jax.ShapeDtypeStruct((2,), jnp.int32)
    gmm_launch, tgmm_launch = grouped_matmul.MosaicGmm(), grouped_matmul.MosaicTgmm()
    with generation.assumed(gpu):
        target = generation.gpu_target()
        fwd_ba = gmm_launch.bind(f32((256, 128)), f32((2, 128, 128)), sizes, out_dtype="float32",
                                 trans_rhs=False, interpret=False, dense=False, exact_sums=False)
        fwd_tile = gmm_launch.derived(fwd_ba, target)
        assert fwd_tile is not None, (gpu, fwd_tile)
        dx_ba = gmm_launch.bind(f32((256, 128)), f32((2, 128, 128)), sizes, out_dtype="float32",
                                trans_rhs=True, interpret=False, dense=False, exact_sums=False)
        dw_ba = tgmm_launch.bind(f32((256, 128)), f32((256, 128)), sizes, out_dtype="float32",
                                 interpret=False, dense=False, exact_sums=False)
        assert gmm_launch.derived(dx_ba, target) is not None
        assert tgmm_launch.derived(dw_ba, target) is not None
        # Public HIGHEST precision on fp32 must refuse TF32 (`exact_sums=True` -> never TF32).
        high_ba = gmm_launch.bind(f32((256, 128)), f32((2, 128, 128)), sizes, out_dtype="float32",
                                  trans_rhs=(gpu == "sm90"), interpret=False, dense=False, exact_sums=True)
        assert gmm_launch.derived(high_ba, target) is None
        from jax.core import ShapedArray
        from reference_error import equations

        with generation.chosen(grouped_matmul="mosaic"):
            closed_high = jax.make_jaxpr(
                lambda x, w: gemm.gemm(x, w, out_dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST)
            )(f32((256, 128)), f32((128, 128)))
        checked = 0
        for eqn in equations(closed_high, platform="cuda"):
            if eqn.primitive.name in ("dot_general", "ragged_dot_general"):
                assert eqn.params.get("precision") == (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
                checked += 1
            elif eqn.primitive.name in ("mpmd_map", "pallas_call"):
                matrix_dtypes = [
                    v.aval.dtype for v in eqn.invars
                    if isinstance(v.aval, ShapedArray) and v.aval.ndim >= 2
                    and jnp.issubdtype(v.aval.dtype, jnp.floating)
                ]
                if matrix_dtypes:
                    assert len(matrix_dtypes) >= 2 and all(dt == jnp.bfloat16 for dt in matrix_dtypes[:2]), (
                        gpu, matrix_dtypes)
                    checked += 1
        assert checked > 0, f"expected lowered GEMM equations in CUDA branch for {gpu}"
        if generation.compile_only_gpus(gpu):
            def run_dense(x, w):
                with generation.chosen(grouped_matmul="mosaic"):
                    return gemm.gemm(x, w, transpose_rhs=(gpu == "sm90"), out_dtype=jnp.float32,
                                     precision=jax.lax.Precision.DEFAULT)

            def run_grouped(x, w, s):
                with generation.chosen(grouped_matmul="mosaic"):
                    return gemm.gemm(x, w, s, transpose_rhs=(gpu == "sm90"), out_dtype=jnp.float32,
                                     precision=jax.lax.Precision.DEFAULT)

            def run_dx(dy, w, s):
                with generation.chosen(grouped_matmul="mosaic"):
                    return gemm.gemm(dy, w, s, transpose_rhs=True, out_dtype=jnp.float32,
                                     precision=jax.lax.Precision.DEFAULT)

            def run_dw(x, dy, s):
                with generation.chosen(grouped_matmul="mosaic"):
                    return gemm.gemm_t(x, dy, s, out_dtype=jnp.float32,
                                       precision=jax.lax.Precision.DEFAULT)

            cases = [
                KernelCase(f"tf32_dense_{gpu}", lambda: (run_dense, (f32((256, 128)), f32((128, 128))))),
                KernelCase(f"tf32_grouped_{gpu}",
                           lambda: (run_grouped, (f32((256, 128)), f32((2, 128, 128)), sizes))),
                KernelCase(f"tf32_dx_{gpu}",
                           lambda: (run_dx, (f32((256, 128)), f32((2, 128, 128)), sizes))),
                KernelCase(f"tf32_dw_{gpu}",
                           lambda: (run_dw, (f32((256, 128)), f32((256, 128)), sizes))),
            ]
            records = compile_mosaic_kernels(cases, gpu)
            for rec in records:
                assert not rec.get("error"), rec
                assert rec["kernels"], rec
                assert all(k.get("spilled") == 0 for k in rec["kernels"]), rec


@pytest.mark.mesh(devices=2)
def test_a_packed_products_transpose_holds_in_a_checked_map_linear_transpose_and_an_empty_width():
    """A packed ternary product's input gradient in a `shard_map` over two CPU devices that checks the axes
    its values vary over, the rows and codes the same on every device and each device its own scale, is
    each device's partial summed, as the decoded product written plainly gives it, exactly; its transpose
    by `jax.linear_transpose` is its VJP's; and a product of no columns pulls back zeros (row 1464)."""
    rng = np.random.default_rng(1464)
    codes = jnp.asarray(rng.integers(-1, 2, (256, 32)), jnp.float32)
    weights = formats.TernaryWeights.of(codes, scale=jnp.float32(1.0))
    x = jnp.asarray(rng.integers(-3, 4, (16, 256)), jnp.float32)
    scales = jnp.asarray([2.0 ** 100, 2.0 ** -3], jnp.float32)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("data",))
    data, whole = jax.sharding.PartitionSpec("data"), jax.sharding.PartitionSpec()

    def packed(rows, scale):
        return gemm.ternary_weight_product(rows, dataclasses.replace(weights, scale=scale[0]),
                                           quantize_activations=False, out_dtype=jnp.float32)

    def plain(rows, scale):
        return rows.astype(jnp.bfloat16).astype(jnp.float32) @ codes * scale[0]

    def gradient(product):
        def each_device(rows, scale):
            return jax.grad(lambda r: jnp.sum(product(r, scale)))(rows)

        return jax.jit(jax.shard_map(each_device, mesh=mesh, in_specs=(whole, data), out_specs=whole,
                                     check_vma=True))(x, scales)

    np.testing.assert_array_equal(np.asarray(gradient(packed)), np.asarray(gradient(plain)))

    # Each device's scale its own (256 and 257) and its cotangent its own (+1 and -1), the rows and codes
    # every device's: the cotangents times their scales sum to -1 before the pullback, as the plain
    # product's transpose sums them, not each device's pullback rounded to bf16 first (257 to 256) and
    # summed to 0.
    def pulled_back(product):
        def each_device(rows, scale, dy):
            return jax.vjp(lambda r: product(r, scale), rows)[1](dy)[0]

        signs = jnp.zeros((32, 32), jnp.float32).at[0, 0].set(1.0).at[16, 0].set(-1.0)
        return jax.jit(jax.shard_map(each_device, mesh=mesh, in_specs=(whole, data, data), out_specs=whole,
                                     check_vma=True))(x[:16], jnp.asarray([256.0, 257.0], jnp.float32), signs)

    np.testing.assert_array_equal(np.asarray(pulled_back(packed)), np.asarray(pulled_back(plain)))

    # The rows the same on every device, each device's codes its own (a matrix split over the map's axis), one
    # replicated scale of 2**126 and each device's cotangent +4 or -4: their partials sum to 0 before the
    # scale joins, not to inf - inf.
    def cancelled(rows, dy):
        own = dataclasses.replace(weights, words=jax.lax.pcast(weights.words, ("data",), to="varying"),
                                  scale=jnp.float32(2.0 ** 126))
        return jax.vjp(lambda r: gemm.ternary_weight_product(r, own, quantize_activations=False,
                                                             out_dtype=jnp.float32), rows)[1](dy)[0]

    signs = jnp.zeros((32, 32), jnp.float32).at[0, 0].set(4.0).at[16, 0].set(-4.0)
    d_rows = jax.jit(jax.shard_map(cancelled, mesh=mesh, in_specs=(whole, data), out_specs=whole,
                                   check_vma=True))(x[:16], signs)
    np.testing.assert_array_equal(np.asarray(d_rows), np.zeros((16, 256), np.float32))

    cotangent = jnp.asarray(rng.integers(-3, 4, (16, 32)), jnp.float32)
    one = functools.partial(packed, scale=scales[:1])
    (transposed,) = jax.linear_transpose(one, x)(cotangent)
    (pulled,) = jax.vjp(one, x)[1](cotangent)
    np.testing.assert_array_equal(np.asarray(transposed), np.asarray(pulled))

    empty = formats.TernaryWeights.of(jnp.zeros((256, 0), jnp.float32), scale=jnp.float32(1.0))
    _, pull = jax.vjp(functools.partial(gemm.ternary_weight_product, weights=empty,
                                        quantize_activations=False, out_dtype=jnp.float32), x)
    (nothing,) = pull(jnp.zeros((16, 0), jnp.float32))
    np.testing.assert_array_equal(np.asarray(nothing), np.zeros((16, 256), np.float32))


def test_a_packed_products_input_gradient_differentiates_in_its_scale():
    """A packed ternary product's input gradient, `(cotangent @ codesᵀ) * scale`, has the plain transpose's
    derivative in its scale, `cotangent @ codesᵀ`, at a scale of 3, at 2**126, where cotangents against
    +1 and -1 codes cancel past fp32's largest, and at an infinite one, the cotangent held still meeting no
    term of its own (row 1464)."""
    rng = np.random.default_rng(14640)
    codes = jnp.asarray(rng.integers(-1, 2, (256, 32)), jnp.float32).at[0, 0].set(1.0).at[0, 1].set(-1.0)
    weights = formats.TernaryWeights.of(codes, scale=jnp.float32(1.0))
    x = jnp.asarray(rng.integers(-3, 4, (16, 256)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, (16, 32)), jnp.float32).at[0, :2].set(4.0)

    def input_gradient(scale):
        scaled = dataclasses.replace(weights, scale=scale)
        product = functools.partial(gemm.ternary_weight_product, weights=scaled, quantize_activations=False,
                                    out_dtype=jnp.float32)
        return jax.vjp(product, x)[1](cotangent)[0]

    want = np.asarray(cotangent, np.float64) @ np.asarray(codes, np.float64).T
    for scale in (3.0, 2.0 ** 126, float("inf")):
        _, derivative = jax.jvp(input_gradient, (jnp.float32(scale),), (jnp.float32(1.0),))
        np.testing.assert_array_equal(np.asarray(derivative), want.astype(np.float32), err_msg=str(scale))


def test_swapped_register_decode_holds_for_ternary_at_skinny_rows():
    """Skinny decode products (`M=13`) for `TernaryWeights` decode directly into `wgmma` register operand A
    (`packed_rows=True`, zero SMEM staging), matching the decoded fp32 dot bitwise under forced `mosaic`,
    rejecting `splits=2`, and compiling spill-free on sm90 (row 5387)."""
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates.gemm import ternary, tiling

    rng = np.random.default_rng(5387)
    x = jnp.asarray(rng.integers(-3, 4, size=(13, 256)), jnp.bfloat16)
    w_raw = jnp.asarray(rng.integers(-2, 3, size=(256, 128)), jnp.float32)
    with generation.assumed("sm90"):
        sm90 = generation.gpu_target("sm90")
        tern_w = formats.TernaryWeights.of(w_raw, scale=0.5)
        swapped_t = tiling.Tiles(128, 64, 256, 3, 1, warpgroups=2, family="wgmma.fed", swapped=True)
        with (generation.chosen(grouped_matmul="mosaic"),
              tuning.pinned({ternary.MosaicTernaryPackedGmm: swapped_t})):
            got_t = gemm.ternary_weight_product(x, tern_w, quantize_activations=False,
                                                out_dtype=jnp.float32, interpret_on_cpu=True)
        want_t = jax.lax.dot(x.astype(jnp.float32), tern_w.decoded(jnp.float32),
                             preferred_element_type=jnp.float32)
        np.testing.assert_array_equal(np.asarray(got_t), np.asarray(want_t))
        t_launch = ternary.MosaicTernaryPackedGmm()
        ba_t = t_launch.bind(
            jax.ShapeDtypeStruct((16, 4096), jnp.bfloat16),
            jax.tree.map(lambda a: jax.ShapeDtypeStruct(np.shape(a), np.asarray(a).dtype),
                         formats.TernaryWeights.of(np.ones((1, 4096, 128), np.float32))),
            jax.ShapeDtypeStruct((1,), jnp.int32), (), (), None, None, None, out_dtype="float32",
            trans_rhs=False, interpret=False, dense=True, exact_sums=False)
        assert not t_launch.legal(ba_t, dataclasses.replace(swapped_t, splits=2), sm90)
        derived_t = t_launch.derived(ba_t, sm90)
        assert derived_t is None or derived_t.splits == 1, derived_t
        if generation.compile_only_gpus("sm90"):
            x_s = jax.ShapeDtypeStruct((13, 256), jnp.bfloat16)
            t_spec = jax.tree.map(lambda a: jax.ShapeDtypeStruct(np.shape(a), np.asarray(a).dtype), tern_w)

            def c_tern(a, w):
                with generation.chosen(grouped_matmul="mosaic"), tuning.pinned(
                        {ternary.MosaicTernaryPackedGmm: swapped_t}):
                    return gemm.ternary_weight_product(a, w, quantize_activations=False,
                                                       out_dtype=jnp.bfloat16)

            records = compile_mosaic_kernels(
                [KernelCase("swapped_ternary_sm90", lambda: (c_tern, (x_s, t_spec)))], "sm90")
            for rec in records:
                assert not rec.get("error"), rec
                assert rec["kernels"], rec
                assert all(k.get("spilled") == 0 for k in rec["kernels"]), rec


@pytest.mark.mesh(devices=2)
def test_a_named_ternary_launch_takes_whole_rows_and_words_beside_a_split_scale():
    """A ternary product named Mosaic's (interpreted on this CPU) whose rows and codes are whole on two
    devices and whose per-column scale alone an Explicit axis splits, jitted outside the mesh's context: its
    launch reads the rows and the words (the scale multiplies its product after it, `factored`), so it
    runs, each column its codes' product times its scale (its admission read the
    scale and refused the named launch)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    rng = np.random.default_rng(14071)
    values = rng.integers(-1, 2, (256, 64)).astype(np.float32)
    scale = np.exp2(rng.integers(-4, 4, (64,))).astype(np.float32)
    # Its codes the values (`of` rounds the weights over their columns' scales).
    weights = formats.TernaryWeights.of(values * scale, scale=scale)
    rows = rng.integers(-3, 4, (8, 256)).astype(np.float32)
    whole = NamedSharding(mesh, PartitionSpec())
    placed = dataclasses.replace(weights, words=jax.device_put(weights.words, whole),
                                 scale=jax.device_put(jnp.asarray(weights.scale),
                                                      NamedSharding(mesh, PartitionSpec("data"))))
    product = jax.jit(functools.partial(gemm.ternary_weight_product, quantize_activations=False,
                                        out_dtype=jnp.float32, interpret_on_cpu=True))
    with generation.chosen(grouped_matmul="mosaic"):
        got = product(jax.device_put(jnp.asarray(rows, jnp.bfloat16), whole), placed)
    want = rows.astype(np.float64) @ (values.astype(np.float64) * scale)
    np.testing.assert_array_equal(np.asarray(got, np.float64), want)


@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
@pytest.mark.mesh(devices=2)
def test_reverse_mode_over_a_packed_pullback_takes_its_scales_gradient_placed_as_it(grouped):
    """Reverse mode over a ternary rows' pullback in its scale (the gradient of the pulled-back rows' sum),
    its rows and their cotangent split over two devices (an Explicit axis's placement, jitted in its mesh's
    context and outside it, and a checked `shard_map`'s varying rows), its scale every device's (one, or a
    bank's one a group, `[2, 1, 1]`, read at each row): the scale's gradient is the unsplit one's, typed and
    placed as the scale (the transpose's adjoint kept the rows' variation and
    placement, which JAX refused for the replicated scale)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(14093)
    shape = (2, 256, 64) if grouped else (256, 64)
    codes = jnp.asarray(rng.integers(-1, 2, shape), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, (16, 64)), jnp.float32)
    scale = jnp.full((2, 1, 1) if grouped else (), 0.5, jnp.float32)
    sizes = jnp.asarray([8, 8], jnp.int32) if grouped else None

    def summed(rows, cotangent, scale, sizes):
        weights = dataclasses.replace(formats.TernaryWeights.of(codes, scale=jnp.ones_like(scale)),
                                      scale=scale)
        _, pull = jax.vjp(lambda x: gemm.ternary_weight_product(x, weights, sizes, quantize_activations=False,
                                                                out_dtype=jnp.float32), rows)
        return jnp.sum(pull(cotangent)[0])

    rows = jnp.zeros((16, 256), jnp.float32)
    plain = jax.grad(summed, argnums=2)(rows, cotangent, scale, sizes)
    # Jitted under its mesh's context and outside it, the placed arguments' types carrying it alone.
    explicit = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    split = NamedSharding(explicit, PartitionSpec("data"))
    for context in (jax.set_mesh(explicit), contextlib.nullcontext()):
        with context:
            grad = jax.jit(jax.grad(summed, argnums=2))(jax.device_put(rows, split),
                                                        jax.device_put(cotangent, split), scale, sizes)
        np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain))
    # Each device's rows' sum differentiated in the scale every device holds: its gradient summed over the
    # devices, as the scale's own transpose sums it; a bank's each device's own groups' sizes (its eight rows
    # the first expert's, then the second's).
    local = jnp.asarray([[8, 0], [0, 8]], jnp.int32) if grouped else jnp.zeros((2, 0), jnp.int32)

    def each_device(rows, cotangent, scale, local):
        return jax.grad(summed, argnums=2)(rows, cotangent, scale, local[0] if grouped else None)

    checked = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
    specs = (PartitionSpec("data"), PartitionSpec("data"), PartitionSpec(), PartitionSpec("data"))
    grad = jax.jit(jax.shard_map(each_device, mesh=checked, in_specs=specs, out_specs=PartitionSpec(),
                                 check_vma=True))(rows, cotangent, scale, local)
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain))


@pytest.mark.parametrize("use_bias", [False, True], ids=["no bias", "bias"])
def test_a_dense_layer_serves_a_packed_ternary_kernel_as_its_ternary_product(use_bias):
    """A Dense layer whose `quantization` collection holds a packed BitNet b1.58 kernel
    (`formats.TernaryWeights`, a checkpoint's weight served as its codes, row 1464) holds no kernel parameter
    and computes BitNet's product of it plus its bias, rounded once to its dtype, bitwise: its inputs
    quantized a token at a time to int8, times the unpacked {-1, 0, 1} codes, summed exactly, then the
    scales; its scale frozen (no cotangent), its inputs' straight through."""
    from dew.nn.dense import QUANTIZATION, Dense

    rng = np.random.default_rng(1464)
    codes = rng.integers(-127, 128, size=(16, 256)).astype(np.float32)
    codes[:, 0] = 127
    values = codes * 2.0 ** -7
    # One entry off the int8 grid (2^-9 beside a peak of 127 * 2^-7): its code is zero, which an
    # unquantized product would not read.
    values[0, 1] = 2.0 ** -9
    codes[0, 1] = 0
    x = jnp.asarray(values.reshape(2, 8, 256), jnp.bfloat16)
    weights = formats.TernaryWeights.of(jnp.asarray(rng.standard_normal((256, 64)), jnp.float32), scale=0.5)
    bias = jnp.asarray(rng.standard_normal((64,)) * 4, jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
    layer = Dense(64, dtype=jnp.bfloat16, use_bias=use_bias)

    def run(x, weights):
        variables = {QUANTIZATION: {"kernel": weights}, **({"params": {"bias": bias}} if use_bias else {})}
        return layer.apply(variables, x)

    out = jax.jit(run)(x, weights)
    # BitNet's arithmetic written out (as `test_a_ternary_weight_product_quantizes_its_activations_as_...`):
    # each row's largest is 127 * 2^-7, so its int8 codes are `codes`; their exact products with the
    # unpacked codes, then the row's largest over 127 and the matrix's scale.
    exact = jax.lax.dot(jnp.asarray(codes, jnp.bfloat16), weights.unscaled(jnp.bfloat16),
                        preferred_element_type=jnp.float32)
    summed = precision.twice_scaled(precision.divided(exact, jnp.float32(127.0)),
                                    jnp.full((16, 1), 127 * 2.0 ** -7, jnp.float32), jnp.float32(0.5))
    expected = (summed + (bias if use_bias else 0)).astype(jnp.bfloat16).reshape(2, 8, 64)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(expected))
    _, pull = jax.vjp(run, x, weights)
    d_x, d_weights = pull(jnp.ones((2, 8, 64), jnp.bfloat16))
    assert not np.any(np.asarray(d_weights.scale)) and np.any(np.asarray(d_x, np.float32))


def test_a_dense_layer_of_no_depth_serves_its_packed_ternary_kernel():
    """A Dense layer over inputs of no width and a packed ternary kernel of no depth (`[0, 64]`) is its
    bias: the empty contraction's zeros (row 1464: its rows inferred from no width failed)."""
    from dew.nn.dense import QUANTIZATION, Dense

    weights = formats.TernaryWeights.of(jnp.zeros((0, 64), jnp.float32))
    bias = jnp.arange(64, dtype=jnp.float32)
    out = Dense(64, dtype=jnp.float32).apply({QUANTIZATION: {"kernel": weights}, "params": {"bias": bias}},
                                             jnp.zeros((2, 3, 0), jnp.float32))
    np.testing.assert_array_equal(np.asarray(out), np.broadcast_to(np.asarray(bias), (2, 3, 64)))
