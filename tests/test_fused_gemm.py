"""`fused_gemm.fused`: `fused_gemm.product` declared as the dot it stands for, consumers reading it as
that dot rounds it; `fused_gemm.analysis`' decisions, raises and costs from a region's shapes alone."""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import io_callback
from process_support import fresh
from reference_error import assert_as_exact

from dew.nn import norms
from dew.nn.kernels import formats, fused_gemm, gemm, gemm_route, generation
from dew.nn.kernels.templates.gemm import Gather
from dew.nn.numerics import ACCURATE


def test_a_regions_price_reads_its_declared_precision_and_every_bank_of_its_matrix():
    """`fused_gemm.priced`, passes priced by `algebra.cost.product_work`: the ambient default priced both
    presets alike, and a grouped product was priced at one bank."""
    x32 = jax.ShapeDtypeStruct((8192, 4096), jnp.float32)
    w32 = jax.ShapeDtypeStruct((4096, 4096), jnp.float32)
    bias = jax.ShapeDtypeStruct((4096,), jnp.float32)
    sizes = jax.ShapeDtypeStruct((4,), jnp.int32)
    x = jax.ShapeDtypeStruct((64, 4096), jnp.bfloat16)
    banks = jax.ShapeDtypeStruct((4, 4096, 4096), jnp.bfloat16)

    def biased(precision):
        return lambda x, w, bias: fused_gemm.product(x, w, precision=precision, out_dtype=jnp.float32) + bias

    def grouped(x, w, sizes, bias):
        return fused_gemm.product(x, w, sizes, out_dtype=jnp.float32) + bias

    with generation.assumed("sm90"):
        thrice = fused_gemm.analysis(biased(jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3), x32, w32, bias)
        once = fused_gemm.analysis(biased(jax.lax.DotAlgorithmPreset.BF16_BF16_F32), x32, w32, bias)
        found = fused_gemm.analysis(grouped, x, banks, sizes, bias)
        rate = generation.gpu_target().memory_rate
    assert thrice.fused_seconds > 2 * once.fused_seconds, (thrice, once)
    assert found.fused_seconds >= 4 * 4096 * 4096 * 2 / rate, found


def test_a_named_gated_prologue_runs_even_when_the_separate_activation_is_cheaper():
    from test_algebra_fusion import gated_projection

    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning
    from tools.timing_cases import DENSE

    hidden, width = DENSE["qwen3.5-4b down"]
    rows = jax.ShapeDtypeStruct((256, hidden), jnp.bfloat16)
    weight = jax.ShapeDtypeStruct((hidden, width), jnp.bfloat16)

    def with_bias(gate, up, down, bias):
        return gated_projection(gate, up, down) + bias

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        for stage in ("xla", "fused"):
            with generation.chosen(gemm_prologue=stage), tuning.seen() as launched:
                jax.jit(algebra.rewritten(with_bias, kernels=True)).trace(
                    rows, rows, weight, jax.ShapeDtypeStruct((width,), jnp.bfloat16))
            hooks, = [entry.arguments.arguments["hooks"] for entry in launched
                      if isinstance(entry.op, grouped_matmul.MosaicGmm)]
            assert (hooks.prologue is not None) == (stage == "fused")


def test_a_named_stage_can_select_its_launch_without_overriding_a_named_product():
    from test_algebra_fusion import converted_gradient

    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    rows = jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16)
    matrix = jax.ShapeDtypeStruct((2560, 4096), jnp.bfloat16)
    for choices, fused in (({}, False), ({"gemm_epilogue": "fused"}, True),
                           ({"gemm_epilogue": "fused", "grouped_matmul": "xla"}, False)):
        with generation.assumed("sm90"), generation.chosen(**choices), tuning.seen() as launched:
            jax.jit(algebra.rewritten(converted_gradient, kernels=True)).trace(rows, matrix)
        assert any(isinstance(c.op, grouped_matmul.MosaicGmm)
                   and c.arguments.arguments["hooks"].epilogue is not None for c in launched) == fused


def test_a_forced_prologue_cannot_disappear_when_the_bare_product_is_legal():
    from dew import algebra
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.kernels.templates import layers

    def project(rows, matrix):
        return rows.astype(jnp.bfloat16) @ matrix

    args = jax.ShapeDtypeStruct((256, 512), jnp.float32), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        run = algebra.rewritten(project, kernels=True)
        assert jax.eval_shape(run, *args).dtype == jnp.bfloat16
        with generation.chosen(gemm_prologue="fused"), pytest.raises(KernelRefused) as error:
            jax.eval_shape(run, *args)
        assert error.value.choice == generation.Choice.GEMM_PROLOGUE
        assert error.value.first.code == "dtype_changes"
        with generation.chosen(gemm_prologue="fused"):
            plan = layers.plan(jax.make_jaxpr(project)(*args).jaxpr)
        for planned in (plan.today, plan.search):
            region, = planned
            assert region.passed is None and any(segment.refused for segment in region.variants)
        with generation.chosen(grouped_matmul="xla", gemm_prologue="fused"):
            assert jax.eval_shape(run, *args).dtype == jnp.bfloat16


@pytest.mark.parametrize("stage", ["gemm_prologue", "gemm_epilogue"])
def test_a_named_stage_must_run_inside_the_selected_backend(monkeypatch, stage):
    from test_dense import _stand_in_cutlass

    from dew import algebra
    from dew.nn.kernels.selection import KernelRefused

    _stand_in_cutlass(monkeypatch)
    x = jax.ShapeDtypeStruct((256, 512), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((512, 256), x.dtype)
    bias = jax.ShapeDtypeStruct((256,), x.dtype)

    def projection(x, w, bias):
        return (x * jnp.bfloat16(0.5)) @ w if stage == "gemm_prologue" else x @ w + bias

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="cutlass"):
        run = algebra.rewritten(projection, kernels=True)
        assert jax.eval_shape(run, x, w, bias).shape == (256, 256)
        with generation.chosen(**{stage: "fused"}), pytest.raises(KernelRefused) as error:
            jax.eval_shape(run, x, w, bias)
        assert error.value.choice == stage


def test_a_named_prologue_follows_a_widened_operand_without_a_tile_callback():
    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    def project(rows, matrix):
        return rows.astype(jnp.float32) @ matrix

    x = jax.ShapeDtypeStruct((256, 512), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((512, 256), jnp.float32)
    with generation.assumed("sm90"), jax.default_matmul_precision("default"):
        for choices, expected in (({}, False), ({"gemm_prologue": "fused"}, True),
                                  ({"gemm_prologue": "fused", "grouped_matmul": "xla"}, False)):
            with generation.chosen(**choices), tuning.seen() as seen:
                jax.eval_shape(algebra.rewritten(project, kernels=True), x, w)
            rows = [c.arguments.arguments["tokens"] for c in seen
                    if isinstance(c.op, grouped_matmul.MosaicGmm)]
            assert bool(rows) == expected
            assert all(r.shape == x.shape and r.dtype == x.dtype for r in rows)


@INTERPRETS
def test_a_widened_read_keeps_the_matrix_low_bits_and_finishes_the_consumer_once():
    from dew import algebra

    def project(x, w, prior):
        return x.astype(jnp.float32) @ w + prior

    def reduced(x, w):
        product = fused_gemm.product(x.astype(jnp.float32), w, out_dtype=jnp.float32, interpret_on_cpu=True)
        return product.sum(axis=-1)

    rng = np.random.default_rng(19233)
    x = jnp.asarray(rng.integers(-4, 5, (128, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.integers(-2048, 2049, (128, 128)), jnp.float32) / 1024
    prior = jnp.ones((128, 128), jnp.float32)
    with (generation.assumed("sm90", interpreted=True), jax.default_matmul_precision("default"),
          generation.chosen(gemm_prologue="fused", gemm_epilogue="fused")):
        result = jax.jit(algebra.rewritten(project, kernels=True))(x, w, prior)
        sums = jax.jit(functools.partial(fused_gemm.fused, reduced))(x, w)
    np.testing.assert_array_equal(result, project(x, w, prior))
    np.testing.assert_array_equal(sums, (result - prior).sum(axis=-1))


@INTERPRETS
@pytest.mark.parametrize("precision", ["default", "high", "highest"])
def test_named_widening_obeys_the_projection_precision(precision):
    from op_certificates import tf32_operand

    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    def project(x, w):
        return jnp.matmul(x.astype(jnp.float32), w, precision=precision)

    # Identity isolates each weight, including values halfway between TF32 numbers.
    x = jnp.eye(128, dtype=jnp.bfloat16)
    raw = np.random.default_rng(19233).integers(-8192, 8193, (128, 128)).astype(np.float32) / 4096
    with (generation.assumed("sm90", interpreted=True), generation.chosen(gemm_prologue="fused"),
          tuning.seen() as seen):
        result = jax.jit(algebra.rewritten(project, kernels=True))(x, jnp.asarray(raw))
    launches = [c for c in seen if isinstance(c.op, grouped_matmul.MosaicGmm)]
    assert len(launches) == (2 if precision == "default" else 3)
    np.testing.assert_array_equal(result, tf32_operand(raw) if precision == "default" else raw)


@INTERPRETS
def test_two_losslessly_widened_fp16_operands_issue_one_native_product():
    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    def project(x, w):
        return x.astype(jnp.float32) @ w.astype(jnp.float32)

    x = jnp.eye(128, dtype=jnp.float16)
    w = jnp.asarray(np.random.default_rng(19233).normal(size=x.shape), jnp.float16)
    with (generation.assumed("sm90", interpreted=True), generation.chosen(gemm_prologue="fused"),
          tuning.seen() as seen):
        result = jax.jit(algebra.rewritten(project, kernels=True))(x, w)
    call, = [c.arguments.arguments for c in seen if isinstance(c.op, grouped_matmul.MosaicGmm)]
    assert call["tokens"].dtype == call["kernel"].dtype == jnp.float16
    assert result.dtype == jnp.float32
    np.testing.assert_array_equal(result, w)


@INTERPRETS
@pytest.mark.parametrize("precision", ["default", "highest"])
def test_mixed_widening_preserves_both_operand_significands(precision):
    from op_certificates import tf32_operand

    from dew import algebra

    def project(x, w):
        return jnp.matmul(x.astype(jnp.float32), w, precision=precision)

    # A diagonal keeps both low parts observable without any reduction error.
    x = jnp.eye(128, dtype=jnp.float16) * jnp.float16(1 + 3 / 1024)
    raw = np.random.default_rng(19248).integers(-8192, 8193, (128, 128)).astype(np.float32) / 4096
    # Each factor has a nonzero last part. Their product straddles a rounding boundary.
    raw[0, :2] = (1 + 16555 / 2**23) * np.array([1, -1], np.float32)
    with generation.assumed("sm90", interpreted=True), generation.chosen(gemm_prologue="fused"):
        result = jax.jit(algebra.rewritten(project, kernels=True))(x, jnp.asarray(raw))
    matrix = tf32_operand(raw) if precision == "default" else raw
    np.testing.assert_array_equal(result, np.asarray(matrix, np.float32) * np.float32(x[0, 0]))


@INTERPRETS
@pytest.mark.parametrize("gradient", [False, True])
@pytest.mark.parametrize("target", ["sm90", "sm100"])
def test_formed_and_separate_mixed_products_keep_the_last_cross_term(target, gradient):
    from dew.nn.kernels import grouped_matmul, tuning

    def multiply(rows, matrix):
        options = {"precision": jax.lax.Precision.HIGHEST, "interpret_on_cpu": True, "out_dtype": jnp.float32}
        if gradient:
            return gemm.gemm_t(rows, matrix, None, **options)[0]
        return gemm.gemm(rows, matrix, compute=jnp.float32, **options)

    x = jnp.eye(128, dtype=jnp.float16) * jnp.float16(1 + 3 / 1024)
    w = jnp.broadcast_to(jnp.array([1 + 16555 / 2**23, -1 - 16555 / 2**23], jnp.float32),
                         (128, 64, 2)).reshape(128, 128)
    with (generation.assumed(target, interpreted=True), generation.chosen(grouped_matmul="mosaic"),
          tuning.seen() as seen):
        result = jax.jit(multiply)(x, w)
    kind = grouped_matmul.MosaicTgmm if gradient else grouped_matmul.MosaicGmm
    inputs = [c.arguments.arguments["tokens"].dtype for c in seen if isinstance(c.op, kind)]
    assert inputs and (jnp.dtype(jnp.float32) in inputs) == (target == "sm90")
    np.testing.assert_array_equal(result, x[0, 0].astype(jnp.float32) * w)


@INTERPRETS
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_a_paired_widening_finishes_both_accumulators_before_the_consumer(dtype):
    from dew.nn.kernels.templates.hooks import Hook, Side

    def project(x, w, v, bias):
        hook = Hook(lambda a, b, c: a - 2 * b + c, (Side(bias, ("columns",)),))
        return gemm.gemm(x, w, paired=v, compute=jnp.float32, out_dtype=jnp.float32,
                         precision=jax.lax.Precision.HIGHEST, epilogue=hook, interpret_on_cpu=True,
                         stages=(generation.Choice.GEMM_PROLOGUE,))

    rng = np.random.default_rng(19260)
    x = jnp.eye(128, dtype=dtype)
    w, v = (jnp.asarray(rng.integers(-2048, 2049, x.shape), jnp.float32) / 1024 for _ in range(2))
    bias = jnp.arange(128, dtype=jnp.float32) / 128
    with generation.assumed("sm90", interpreted=True), generation.chosen(gemm_prologue="fused"):
        result = jax.jit(project)(x, w, v, bias)
    np.testing.assert_array_equal(result, w - 2 * v + bias)


@INTERPRETS
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("precision", ["default", "highest"])
def test_a_paired_widening_issues_only_the_terms_each_bank_needs(reverse, precision):
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.hooks import Hook

    def project(x, w, v):
        return gemm.gemm(x, w, paired=v, compute=jnp.float32, out_dtype=jnp.float32, precision=precision,
                         epilogue=Hook(lambda a, b: a - b), interpret_on_cpu=True,
                         stages=(generation.Choice.GEMM_PROLOGUE,))

    rng = np.random.default_rng(19260)
    x = jnp.eye(128, dtype=jnp.bfloat16)
    narrow = jnp.asarray(rng.integers(-32, 33, x.shape), jnp.bfloat16)
    wide = jnp.asarray(rng.integers(-2048, 2049, x.shape), jnp.float32) / 1024
    w, v = (wide, narrow) if reverse else (narrow, wide)
    with (generation.assumed("sm90", interpreted=True), generation.chosen(gemm_prologue="fused"),
          tuning.seen() as seen):
        result = jax.jit(project)(x, w, v)
    calls = [c.arguments.arguments for c in seen if isinstance(c.op, grouped_matmul.MosaicGmm)]
    assert len(calls) == (2 if precision == "default" else 3)
    assert sum(c.get("paired") is not None for c in calls) == 1
    np.testing.assert_array_equal(result, w.astype(jnp.float32) - v.astype(jnp.float32))


@pytest.mark.parametrize("depth", [128, 4096])
def test_the_final_term_is_priced_with_the_depth_and_sides_it_launches(depth):
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.hooks import Hook

    dtype = jnp.dtype(jnp.float32)
    lhs = jax.ShapeDtypeStruct((256, depth), dtype)
    matrix = jax.ShapeDtypeStruct((1, depth, 256), dtype)
    options = {"transpose_rhs": False, "precision": jax.lax.Precision.HIGHEST,
               "interpret_on_cpu": False, "dense": True, "first": None, "gather": None}

    def signature(args):
        return tuple(a.shape for a in (args["tokens"], args["kernel"], *args["epilogue_operands"]))

    with generation.assumed("sm100"), generation.chosen(grouped_matmul="mosaic"):
        outputs = (dtype,), (dtype,)
        found = gemm_route._launched(lhs, matrix, None, jnp.negative, (), outputs, (dtype,), options)
        assert found is not None
        _, (_, case) = found
        _, bound = case.call.bound["mosaic"]
        with tuning.seen() as seen:
            jax.eval_shape(lambda x, w: gemm.gemm(x, w, out_dtype=dtype, precision=jax.lax.Precision.HIGHEST,
                                                 epilogue=Hook(jnp.negative)),
                           lhs, matrix.update(shape=matrix.shape[1:]))
    emitted = [c.arguments.arguments for c in seen if isinstance(c.op, grouped_matmul.MosaicGmm)]
    assert signature(bound.arguments) == signature(emitted[-1])


def test_a_narrow_store_rounds_after_the_promoted_matrix_terms():
    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    def project(x, w):
        y = jnp.matmul(x.astype(jnp.float32), w, precision=jax.lax.Precision.HIGHEST)
        return y.astype(jnp.bfloat16)

    rows = jax.ShapeDtypeStruct((256, 512), jnp.bfloat16)
    matrix = jax.ShapeDtypeStruct((512, 256), jnp.float32)
    with (generation.assumed("sm90"), generation.chosen(gemm_prologue="fused", gemm_epilogue="fused"),
          tuning.seen() as seen):
        jax.eval_shape(algebra.rewritten(project, kernels=True), rows, matrix)
    terms = [c.arguments.arguments for c in seen if isinstance(c.op, grouped_matmul.MosaicGmm)]
    assert any(jnp.dtype(t["out_dtype"]) == jnp.bfloat16 for t in terms)
    assert all(t["exact_sums"] for t in terms)


def test_a_bound_projection_cannot_hide_a_refused_named_stage():
    from dew import algebra
    from dew.nn.dense import Dense
    from dew.nn.kernels.selection import KernelRefused

    layer = Dense(256, use_bias=False, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)

    def scaled(x, w, bias):
        return layer.apply({"params": {"kernel": w}}, x) * bias[0]

    args = [jax.ShapeDtypeStruct(s, jnp.bfloat16) for s in ((256, 512), (512, 256), (256,))]
    def cast(x, w):
        return layer.apply({"params": {"kernel": w}}, x.astype(jnp.bfloat16))

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        # A dynamic scale can be lifted into a vector of columns.
        with generation.chosen(gemm_epilogue="fused"), generation.routes() as routes:
            jax.eval_shape(algebra.rewritten(scaled, kernels=True), *args)
        assert any(r.choice == "gemm_epilogue" and r.kernel == "fused" for r in routes)
        with generation.chosen(gemm_prologue="fused"), pytest.raises(KernelRefused) as error:
            jax.eval_shape(algebra.rewritten(cast, kernels=True), args[0].update(dtype=jnp.float32), args[1])
        assert error.value.choice == generation.Choice.GEMM_PROLOGUE
        assert error.value.first.code == "dtype_changes"


def _weight_gradient(x, dy):
    rows = tuple(range(x.ndim - 1))
    return jax.lax.dot_general(x, dy, ((rows, rows), ((), ()))).astype(jnp.float32)


@pytest.mark.parametrize("grouped", [False, True])
def test_an_accumulated_gradient_stores_its_cast_before_the_side_update(grouped):
    from test_algebra_fusion import grouped_kernel_gradient

    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    def update(x, dy, prior):
        if grouped:
            return grouped_kernel_gradient(x, None, None, dy) + prior
        return _weight_gradient(x, dy) + prior

    rng = np.random.default_rng(19232)
    shape = (256, 128) if grouped else (2, 128, 128)
    x, dy = (jnp.asarray(rng.integers(-8, 9, shape), jnp.bfloat16) for _ in range(2))
    prior = jnp.asarray(rng.integers(-8, 9, (2, 128, 128) if grouped else (128, 128)), jnp.float32) / 4
    with (generation.assumed("sm90", interpreted=True), generation.chosen(gemm_epilogue="fused"),
          tuning.seen() as seen):
        result = jax.jit(algebra.rewritten(update, kernels=True))(x, dy, prior)
    store, = [c.arguments.arguments for c in seen if isinstance(c.op, grouped_matmul.MosaicTgmm)]
    assert store["hooks"].epilogue is not None and jnp.dtype(store["out_dtype"]) == jnp.float32
    side, = store["epilogue_operands"]
    assert side.shape == prior.shape
    np.testing.assert_array_equal(result, update(x, dy, prior))


def test_a_gradient_can_keep_its_private_unary_prefix_before_a_broadcast_update():
    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    def update(x, dy, prior):
        return -jax.lax.dot_general(x, dy, (((0,), (0,)), ((), ()))) + prior

    x = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)
    prior = jax.ShapeDtypeStruct((128,), x.dtype)
    with (generation.assumed("sm90"), generation.chosen(gemm_epilogue="fused"),
          tuning.seen() as seen):
        jax.eval_shape(algebra.rewritten(update, kernels=True), x, x, prior)
    store, = [c.arguments.arguments for c in seen if isinstance(c.op, grouped_matmul.MosaicTgmm)]
    assert store["hooks"].epilogue is not None


def test_an_intervening_broadcast_does_not_hide_the_gradient_store():
    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    def update(x, dy, prior):
        dw = jax.lax.dot_general(x, dy, (((0,), (0,)), ((), ())))
        side = prior[None, :]
        return dw.astype(jnp.float32) + side

    rows = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)
    prior = jax.ShapeDtypeStruct((128,), jnp.float32)
    with (generation.assumed("sm90"), generation.chosen(gemm_epilogue="fused"),
          tuning.seen() as seen):
        jax.eval_shape(algebra.rewritten(update, kernels=True), rows, rows, prior)
    store, = [c.arguments.arguments for c in seen if isinstance(c.op, grouped_matmul.MosaicTgmm)]
    assert store["hooks"].epilogue is not None and jnp.dtype(store["out_dtype"]) == jnp.float32


def test_a_required_gradient_store_admits_only_tiles_that_run_it():
    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm.tiling import Tiles

    args = [jax.ShapeDtypeStruct((8192, n), jnp.bfloat16) for n in (128, 256)]

    def launch():
        with tuning.seen() as seen:
            jax.eval_shape(algebra.rewritten(_weight_gradient, kernels=True), *args)
        gradient, = [c for c in seen if isinstance(c.op, grouped_matmul.MosaicTgmm)]
        return gradient

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        optional = launch()
        assert isinstance(optional.config, Tiles) and optional.config.splits > 1
        with generation.chosen(gemm_epilogue="fused"):
            bound = launch()
            assert bound.arguments.arguments["hooks"].epilogue is not None
            assert isinstance(bound.config, Tiles) and bound.config.splits == 1
            pin = {grouped_matmul.MosaicTgmm: optional.config}
            with tuning.pinned(pin), pytest.raises(tuning.Unpinnable):
                launch()
        # A pin on a single tuning key cannot leak into the other store mode.
        with tuning.pinned({tuning._launch_key(bound.keyed): bound.config}):
            assert launch().config == optional.config
        with (tuning.pinned({tuning._launch_key(optional.keyed): optional.config}),
              generation.chosen(gemm_epilogue="fused")):
            assert launch().config == bound.config


def test_a_split_fp32_weight_gradient_finishes_in_the_last_product():
    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    def step(x, dy):
        return -jax.lax.dot_general(x, dy, (((0,), (0,)), ((), ())), precision=jax.lax.Precision.HIGHEST)

    rng = np.random.default_rng(19214)
    # The low bits of x contribute nonzero terms before the last part.
    # Every integer numerator and the final sum are exact in float32.
    x = jnp.asarray(rng.integers(-320, 321, (256, 128)), jnp.float32) / 256
    dy = jnp.asarray(rng.integers(-8, 9, (256, 128)), jnp.float32)
    with (generation.assumed("sm100", interpreted=True), generation.chosen(gemm_epilogue="fused"),
          tuning.seen() as seen):
        result = jax.jit(algebra.rewritten(step, kernels=True))(x, dy)
    parts = [c.arguments.arguments for c in seen if isinstance(c.op, grouped_matmul.MosaicTgmm)]
    assert len(parts) > 1
    # Every term after the first reads one prior matrix. Negation runs
    # once after accumulation, as checked by the signed result below.
    stores = [p for p in parts if p["hooks"].epilogue is not None]
    assert len(stores) == len(parts) - 1
    for store in stores:
        previous, = store["epilogue_operands"]
        assert previous.shape == (1, *result.shape) and previous.dtype == jnp.float32
    np.testing.assert_array_equal(result, step(x, dy))

    # A deep reduction can profitably split its bare first product. A
    # requested fused addition cannot be handed to a later reduction.
    from dew.nn.kernels.templates.gemm.tiling import Tiles

    deep = [jax.ShapeDtypeStruct((8192, n), jnp.float32) for n in (128, 256)]
    with (generation.assumed("sm103"), generation.chosen(gemm_epilogue="fused"),
          tuning.seen() as seen):
        jax.eval_shape(algebra.rewritten(step, kernels=True), *deep)
    issued = [c for c in seen if isinstance(c.op, grouped_matmul.MosaicTgmm)]
    additions = [c.config for c in issued if c.arguments.arguments["epilogue_operands"]]
    assert len(additions) == len(issued) - 1 > 0
    assert all(isinstance(tile, Tiles) and tile.splits == 1 for tile in additions)


@pytest.mark.parametrize("gradient", [False, True])
def test_a_refused_gradient_store_does_not_issue_partial_products(gradient):
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.kernels.templates.hooks import Hook

    def evaluate(hook):
        def update(x, w):
            sizes = jnp.array([96, 160], jnp.int32)
            product = gemm.gemm_t if gradient else gemm.gemm
            return product(x, w, sizes, out_dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST,
                           epilogue=Hook(hook), stages=(generation.Choice.GEMM_EPILOGUE,))

        rows = jax.ShapeDtypeStruct((256, 1024), jnp.float32)
        other = (256, 128) if gradient else (2, 1024, 128)
        return jax.eval_shape(update, rows, rows.update(shape=other))

    def whole(s):
        return s + s[:1]

    # An optional whole-output update must preserve every term, including
    # the final local addition of the prior. Only the consumer runs outside.
    with generation.assumed("sm100"):
        with tuning.seen() as separate:
            evaluate(whole)
        with tuning.seen() as taken:
            evaluate(jnp.negative)
        kind = grouped_matmul.MosaicTgmm if gradient else grouped_matmul.MosaicGmm
        products = [c.arguments.arguments for c in separate if isinstance(c.op, kind)]
        assert len(products) == sum(isinstance(c.op, kind) for c in taken) > 1
        assert sum(bool(p["epilogue_operands"]) for p in products) == len(products) - 1
        with generation.chosen(gemm_epilogue="fused"), pytest.raises(KernelRefused) as failure:
            evaluate(whole)
        assert failure.value.choice == generation.Choice.GEMM_EPILOGUE


def test_a_weight_gradient_can_request_its_store_on_a_measured_xla_cell():
    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    args = [jax.ShapeDtypeStruct((24576, size), jnp.bfloat16) for size in (2560, 9216)]
    with generation.assumed("sm100"):
        for choices in ({}, {"gemm_epilogue": "fused"}):
            with generation.chosen(**choices), tuning.seen() as seen:
                jax.eval_shape(algebra.rewritten(_weight_gradient, kernels=True), *args)
            assert any(isinstance(c.op, grouped_matmul.MosaicTgmm)
                       and c.arguments.arguments["hooks"].epilogue is not None for c in seen) == bool(choices)


def test_weight_gradient_casts_follow_the_epilogue_choice():
    from test_algebra_fusion import grouped_kernel_gradient

    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    def dense(x, w, bias, dy):
        del w, bias
        return _weight_gradient(x, dy)

    operand = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        batched = operand.update(shape=(2, 128, 256))
        for fn, given in ((dense, operand), (dense, batched), (grouped_kernel_gradient, operand)):
            for stage in ("xla", "fused"):
                with generation.chosen(gemm_epilogue=stage), tuning.seen() as seen:
                    out = jax.eval_shape(algebra.rewritten(fn, kernels=True), *(given,) * 4)
                gradient, = [c.arguments.arguments for c in seen
                             if isinstance(c.op, grouped_matmul.MosaicTgmm)]
                assert (gradient["hooks"].epilogue is not None) == (stage == "fused")
                assert jnp.dtype(gradient["out_dtype"]) == (jnp.float32 if stage == "fused" else jnp.bfloat16)
                assert out.dtype == jnp.float32


def _gated(x, w, up):
    """A gated product's region: the product's logistic gate times its side's rows."""
    product = fused_gemm.product(x, w, out_dtype=jnp.float32)
    return (product * jax.nn.sigmoid(product) * up.astype(jnp.float32)).astype(jnp.bfloat16)


def _residual(rows, w, residual):
    """A projection's region adding its residual stream, through a call of its own."""
    added = jax.jit(lambda product, residual: product + residual.astype(jnp.float32))
    return added(fused_gemm.product(rows, w, out_dtype=jnp.float32), residual).astype(jnp.bfloat16)


def _regions_told() -> dict:
    """Six fused regions, gated products and residual projections of six widths, certified beside their trace
    on a compile-only sm90 past the verdicts any earlier run kept (`kernel_compile.certifying_aside_afresh`):
    the lowering workers' and the lowerings' events it told, and its grouped launches and those of them an
    epilogue joins."""
    import kernel_compile as kc

    from dew.nn.kernels import grouped_matmul, tuning

    widths = (512, 640, 768, 896, 1024, 1152)

    def regions(x, *operands):
        return [fused_gemm.fused(_gated if at % 2 else _residual, x, w, side)
                for at, (w, side) in enumerate(zip(operands[::2], operands[1::2], strict=True))]

    mesh = kc._device("sm90")
    placed = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    shapes = ((4096, 1024), *(shape for width in widths for shape in ((1024, width), (4096, width))))
    operands = tuple(jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=placed) for shape in shapes)
    with (generation.chosen(grouped_matmul="mosaic", gemm_epilogue="fused"), kc.compiling_for("sm90", mesh),
          kc.certifying_aside_afresh(mesh.devices.flat[0]) as told, tuning.seen() as seen):
        jax.jit(regions).trace(*operands)
    epilogues = [each.arguments.arguments["hooks"].epilogue for each in seen
                 if isinstance(each.op, grouped_matmul.MosaicGmm)]
    return {"told": dict(told), "launches": len(epilogues),
            "epilogues": sum(epilogue is not None for epilogue in epilogues)}


_REGIONS_AGAIN = """
import json
from test_fused_gemm import _regions_told
print(json.dumps(_regions_told()))
"""


@COMPILES_ON_CPU
def test_a_hooked_launchs_residency_is_judged_against_the_bare_products_mosaic_tile_whatever_it_takes():
    """The bare product a hooked launch's residency is judged against (`fused_gemm.unhooked_facts`, which a
    fused product's weighing reads) weighs its Mosaic binding's tile where the bare call takes XLA's launch
    (an H100's call so chosen), so a hooked Mosaic tile of fewer programs is refused
    (`fused_gemm.hooked_resident`), never passed for want of the bare one's."""
    import dataclasses

    from dew.nn.kernels import grouped_matmul

    x, w = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16), jax.ShapeDtypeStruct((128, 256), jnp.bfloat16)

    def bare():
        jax.eval_shape(lambda x, w: gemm.gemm(x, w, out_dtype=jnp.float32, interpret_on_cpu=True), x, w)

    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="xla"):
        (plain,) = fused_gemm.unhooked_facts(bare)[-1:]
    assert plain.kernel == "xla" and plain.mosaic is not None, plain
    # A bare tile of one more program a multiprocessor than the hooked one's, on its bundle.
    more = plain._replace(mosaic=dataclasses.replace(plain.mosaic, programs=plain.mosaic.programs + 1))
    hooked = [grouped_matmul.Weighed("mosaic", plain.mosaic, plain.tokens)]
    assert not fused_gemm.hooked_resident(hooked, [more])
    assert fused_gemm.hooked_resident(hooked, [plain])


def test_a_fused_regions_launches_are_lowered_by_lowering_workers(tmp_path):
    """Six fused regions certified beside their trace on a compile-only sm90 (`_regions_told`), in two runs of
    one tree over one compilation cache, beside which each keeps its verdicts: in each, each launch past a
    block's first few (`lowering_workers.STARTING`), its epilogue among it, ships to a lowering worker
    (`templates.lowering_workers`), the epilogue carried as its consumer's flat program
    (`fused_gemm._Epilogue`, `programs.pickled`), and the certification reads every kernel the workers
    lowered under its own key, lowering none here again (`unshared`). Each epilogue was a closure over its
    program, which no pickle carries: a cold step lowered every such launch on its own thread. Reading the
    first run's verdicts from the host's store, the second had nothing to certify and shipped nothing (a CI
    host's run over main's tree)."""
    for run in (fresh(_REGIONS_AGAIN, cache_dir=tmp_path / "cache") for _ in range(2)):
        told = run["told"]
        assert run["launches"] == run["epilogues"] == 6, run
        assert told.get("workers/shipped", 0) >= 3, run
        assert told.get("workers/lowered", 0) + told.get("workers/read", 0) >= 3, run
        assert not any(told.get(each) for each in ("workers/unshipped", "workers/failed",
                                                     "lowerings/unshared")), run


@COMPILES_ON_CPU
def test_a_dense_launch_is_priced_and_routed_on_a_compile_only_gpu():
    """`fused_gemm.launch_seconds` and `gemm_route.side_by_side` ask of a dense product's launch by its
    operands' and its group sizes' shapes alone (`gemm_route.DENSE_SIZES`), so a process on a compile-only GPU
    (an AOT plan's, a composed step's fit search) prices and routes it: its sizes had been an array, which a
    compile-only client cannot make."""
    bf16 = jnp.dtype(jnp.bfloat16)
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=bf16)
    with generation.assumed("sm90"), jax.default_device(generation.compile_only_gpus("sm90")[0]):
        seconds = fused_gemm.launch_seconds(4096, 1024, 2048, bf16, None, paired=False, epilogue=None,
                                            out_dtypes=(bf16,), target=generation.gpu_target())
        candidate = gemm_route.beside(shaped((4096, 1024)), (shaped((1024, 2048)),) * 2, bf16, None,
                                      whole=True)
        gemm_route.side_by_side(candidate)
    assert seconds is not None and seconds > 0, seconds


def test_a_regions_arms_are_priced_no_faster_than_their_launches_walks_at_their_derived_tiles():
    """`fused_gemm.launch_seconds` and `Region.launches`: an H100's gated pair whose epilogue rounds and
    stores the gate, the up and their product (`activations.rounded_gated`) walks slower at the tile it
    derives than the plain pair at its own, and `priced` takes each arm no faster than its walk, where the
    roofline alone read neither tile."""
    import dataclasses

    from dew.nn.activations import gated_hook, rounded_gated

    rows, depth, hidden, bf16 = 196608, 2048, 512, jnp.dtype(jnp.bfloat16)
    rounded = rounded_gated(gated_hook("swiglu"), bf16)
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        fused = fused_gemm.launch_seconds(rows, depth, hidden, bf16, None, paired=True, epilogue=rounded,
                                          out_dtypes=(bf16,) * 3, target=target)
        plain = fused_gemm.launch_seconds(rows, depth, hidden, bf16, None, paired=True, epilogue=None,
                                          out_dtypes=(bf16,) * 2, target=target)
    assert fused is not None and plain is not None and fused > plain, (fused, plain)
    consumers = jax.make_jaxpr(lambda pair: rounded(pair[:, :hidden], pair[:, hidden:]))(
        jax.ShapeDtypeStruct((rows, 2 * hidden), bf16)).jaxpr
    region = fused_gemm.Region(rows=rows, depth=depth, width=2 * hidden, operands=bf16, result=bf16,
                               precision=None, operand_bytes=float((rows + 2 * hidden) * depth * 2),
                               consumers=consumers, captured_bytes=0.0,
                               output_bytes=float(3 * rows * hidden * 2))
    walked, _, _ = fused_gemm.priced(dataclasses.replace(region, launches=(fused, plain)), target)
    assert walked is not None and walked >= fused, (walked, fused)


def test_a_fused_regions_walk_is_the_one_the_caller_pins():
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm import tiling

    def region(x, w):
        return jax.nn.silu(fused_gemm.product(x, w, out_dtype=jnp.bfloat16))

    x, w = (jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in ((8192, 512), (512, 512)))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        for n in (64, 128):
            tile = tiling.Tiles(64, n, 64, 3, 1, family="wgmma")
            with tuning.pinned({grouped_matmul.MosaicGmm: tile}):
                quote = fused_gemm.analysis(region, x, w)
                with grouped_matmul.weighed_facts() as reads:
                    jax.eval_shape(functools.partial(fused_gemm.fused, region), x, w)
            assert reads[-1].mosaic == tile
            assert quote.fused_seconds >= reads[-1].seconds > 0


def test_a_formed_single_outputs_launch_seconds_are_its_launchs_own():
    """`fused_gemm.launch_seconds` of a wide gated product (`wide.gated_product`: one output, the narrowed
    gated product its epilogue's form states) at the walk its own launch takes on an H100: its output stored
    a narrowed column a wide pair, as `gemm` stores a formed output, one of several."""
    from dew.nn.activations import gated_hook
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm import wide

    rows, depth, hidden, bf16 = 8192, 2048, 4096, jnp.dtype(jnp.bfloat16)
    hook = gated_hook("swiglu")
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        jax.eval_shape(functools.partial(wide.gated_product, hook=hook, out_dtype=bf16),
                       jax.ShapeDtypeStruct((rows, depth), bf16),
                       jax.ShapeDtypeStruct((depth, 2 * hidden), bf16))
        target = generation.gpu_target()
        own = next(each for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm))
        assert isinstance(own.op, grouped_matmul.MosaicGmm)
        launched = own.op.derived_seconds(own.arguments, target)
        priced = fused_gemm.launch_seconds(rows, depth, 2 * hidden, bf16, None, paired=False,
                                           epilogue=wide.Gated(hook, bf16, saved=False), out_dtypes=(bf16,),
                                           target=target)
    assert launched is not None and priced == launched, (priced, launched)


def test_a_routed_pairs_launch_seconds_are_its_launchs_own():
    """`fused_gemm.launch_seconds` of a mixture of experts' gate and up pair (`moe.ExpertMLP`'s apart arm:
    its tokens read where they lie as their routes' rows, `moe._routes`, 64 experts' banks) at the walk its
    own launch takes on an H100: its groups and gathered rows priced as the routed call's, where one dense
    group's walk differs."""
    from dew.nn import moe
    from dew.nn.kernels import grouped_matmul, tuning

    tokens, hidden, experts, expert, top, bf16 = 4096, 1024, 64, 256, 4, jnp.dtype(jnp.bfloat16)
    x = jax.ShapeDtypeStruct((tokens, hidden), bf16)
    weights = jax.ShapeDtypeStruct((tokens, top), jnp.float32)
    indices = jax.ShapeDtypeStruct((tokens, top), jnp.int32)
    module = moe.ExpertMLP(num_experts=experts, hidden_features=expert, out_features=hidden, dtype=bf16)
    params = jax.eval_shape(module.init, jax.random.key(0), x, weights, indices)
    walked = functools.partial(fused_gemm.launch_seconds, tokens * top, hidden, expert, bf16, None,
                               paired=True, epilogue=None, out_dtypes=(bf16,) * 2)
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gated_mlp="apart"),
          tuning.seen() as launches):
        jax.eval_shape(lambda params, *operands: module.apply(params, *operands), params, x, weights, indices)
        target = generation.gpu_target()
        own = next(each for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm)
                   and each.arguments.arguments.get("paired") is not None)
        assert isinstance(own.op, grouped_matmul.MosaicGmm)
        launched = own.op.derived_seconds(own.arguments, target)
        routed = walked(target=target, groups=experts, gathered=tokens)
        dense = walked(target=target)
    assert launched is not None and routed == launched != dense, (routed, launched, dense)


def _residual_silu(rows, down):
    """A low-rank gate's input formed in its up product's prologue: the down product's silu, scaled."""
    return (rows + jax.nn.silu(down * 0.25)).astype(rows.dtype)


def test_a_launchs_seconds_price_its_hooks_special_functions_its_prologues_once_a_column_tile():
    """`fused_gemm.launch_seconds` of a gated residual's up product on an H100 (24,576 rows of 256 into
    8192): a prologue forming its rows with a silu of a side is formed again by every column tile its launch
    walks, so it adds at least an exponential a value of the rows for each of the fewest column tiles any
    tile walks (256 columns a tile) at the device's special-function rate (`MosaicGmm._hook_seconds`).
    Priced at none, the fusion took the prologue in and the launch ran 920 us, bound by its special
    functions. A logistic epilogue runs on its consumers' chain after each tile's products
    (`pricing.SplitWalk.finished`): over its 94 waves at two turns (its derived ping-pong tile), each tile's
    beside the next one's longer products, so it adds its last wave's alone, under its special functions
    (row 17760's review)."""
    from dew._rime import facts as cost
    from dew.nn.kernels.templates.hooks import Hook, Side

    rows, depth, width, bf16 = 24576, 256, 8192, jnp.dtype(jnp.bfloat16)
    target = generation.gpu_target("NVIDIA H100 80GB HBM3")
    down = jax.ShapeDtypeStruct((rows, depth), jnp.float32)
    formed = Hook(_residual_silu, (Side(down, ("rows", "depth")),))

    def seconds(**hooks):
        found = fused_gemm.launch_seconds(rows, depth, width, bf16, None, paired=False, out_dtypes=(bf16,),
                                          target=target, **{"epilogue": None, **hooks})
        assert found is not None, hooks
        return found

    special = cost.rates(target, device=True).special
    assert special is not None
    bare = seconds()
    assert seconds(prologue=formed) - bare >= rows * depth * (width // 256) / special, (bare, special)
    logistic = rows * width / special
    assert bare < seconds(epilogue=jax.nn.sigmoid) < bare + logistic, (bare, logistic)

    # The public fusion analysis must carry this repeated work through to its decision. A single
    # whole-array SiLU at the device rate is cheaper than the tiled prologue.
    def projected(x, down, w):
        return fused_gemm.product(_residual_silu(x, down), w, out_dtype=bf16)

    with generation.assumed(target), generation.chosen(grouped_matmul="mosaic"):
        quote = fused_gemm.analysis(projected, jax.ShapeDtypeStruct((rows, depth), bf16),
                                    down, jax.ShapeDtypeStruct((depth, width), bf16))
    assert quote.fused_seconds >= seconds(prologue=formed), quote


def test_a_scaled_routed_pairs_launch_seconds_take_its_prologue():
    """`fused_gemm.launch_seconds` of a mixture's gate and up pair whose rows a prologue scales by their
    routes' weights (`moe.ExpertMLP(scale_inputs=True)`, `moe._streamed`'s): its walk at its own launch's
    tile on an H100, the prologue's side read and its registers the tile's, given as the call gives it, a
    scale a row laid `[rows, 1]` too (its dimension of one broadcast, `sides.launchable`)."""
    from dew.nn import moe
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.hooks import Hook, Side

    tokens, hidden, experts, expert, top, bf16 = 4096, 1024, 64, 256, 4, jnp.dtype(jnp.bfloat16)
    x = jax.ShapeDtypeStruct((tokens, hidden), bf16)
    weights = jax.ShapeDtypeStruct((tokens, top), jnp.float32)
    indices = jax.ShapeDtypeStruct((tokens, top), jnp.int32)
    module = moe.ExpertMLP(num_experts=experts, hidden_features=expert, out_features=hidden, dtype=bf16,
                           scale_inputs=True)
    params = jax.eval_shape(module.init, jax.random.key(0), x, weights, indices)
    scaled = Hook(moe._scaled, (Side(jax.ShapeDtypeStruct((tokens * top,), bf16), ('rows',)),))
    columned = Hook(lambda rows, scales: rows * scales,
                    (Side(jax.ShapeDtypeStruct((tokens * top, 1), bf16), ('rows', None)),))
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gated_mlp="apart"),
          tuning.seen() as launches):
        jax.eval_shape(lambda params, *operands: module.apply(params, *operands), params, x, weights, indices)
        target = generation.gpu_target()
        own = next(each for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm)
                   and each.arguments.arguments.get("paired") is not None)
        assert isinstance(own.op, grouped_matmul.MosaicGmm)
        assert own.arguments.arguments["hooks"].prologue is not None
        launched = own.op.derived_seconds(own.arguments, target)
        priced, broadcast = (fused_gemm.launch_seconds(tokens * top, hidden, expert, bf16, None, paired=True,
                                                       epilogue=None, out_dtypes=(bf16,) * 2, target=target,
                                                       groups=experts, gathered=tokens, prologue=prologue)
                             for prologue in (scaled, columned))
    assert launched is not None and priced == launched == broadcast, (priced, launched, broadcast)


@pytest.mark.check1_shards(seeds=32, per_task=8)
def test_fused_product_fuses_its_epilogue_with_gather_and_scatter():
    """`fused_gemm.product`: the token-order producer runs in XLA, so its derivative sums each token's
    routes first (rows 5391, 12306); its epilogue takes a route weight laid `[rows, 1]`, a mixture's combine
    weights, its dimension of one broadcast. Its 32 seeds, `seeds_for`'s count, are declared and drawn in
    map tasks of 8: sized at each run they ran past the group target (row 12633)."""
    # 512 routed rows: the bias's gradient, a sum over them of bf16 cotangents, rounds in fp32 on most draws,
    # so its error from float64 resolves (at 64 rows it was exact on most, its ratio inconclusive).
    tokens_n, rows, depth, width, groups = 256, 512, 64, 64, 4
    rng = np.random.default_rng(53910)
    sizes = jnp.asarray([128, 0, 192, 192], jnp.int32)
    gather = jnp.asarray(rng.integers(0, tokens_n, size=(rows,)), jnp.int32)
    scatter = jnp.asarray(rng.permutation(rows), jnp.int32)

    with pytest.raises(ValueError):
        fused_gemm.product(jnp.zeros((tokens_n, depth), jnp.bfloat16),
                           jnp.zeros((depth, width), jnp.bfloat16), gather=gather)

    def draw(seed):
        r = np.random.default_rng(53911 + seed)
        return (jnp.asarray(r.normal(size=(tokens_n, depth)) / 4, jnp.bfloat16),
                jnp.asarray(r.normal(size=(depth,)) / 4 + 1.0, jnp.float32),
                jnp.asarray(r.normal(size=(groups, depth, width)) / 8, jnp.bfloat16),
                jnp.asarray(r.normal(size=(width,)) / 8, jnp.float32),
                jnp.asarray(r.normal(size=(rows, width)) / 8, jnp.bfloat16),
                jnp.asarray(r.uniform(size=(rows, 1)), jnp.float32),
                jnp.asarray(r.normal(size=(rows, width)) / 8, jnp.bfloat16))

    def normed(x, scale, *, wide_dtype=jnp.float32):
        w = x.astype(wide_dtype)
        inv = jax.lax.rsqrt(jnp.mean(w * w, axis=-1, keepdims=True) + 1e-5)
        out_d = x.dtype if wide_dtype == jnp.float32 else wide_dtype
        return (w * inv * scale.astype(wide_dtype)).astype(out_d)

    def region(x, scale, weight, bias, residual, routed):
        y = fused_gemm.product(normed(x, scale), weight, sizes, out_dtype=jnp.float32,
                               gather=gather, scatter=scatter, interpret_on_cpu=True)
        return ((y + bias + residual.astype(jnp.float32)) * routed).astype(jnp.bfloat16)

    def ref_fwd(x, scale, weight, bias, residual, routed, *, dtype=jnp.float32):
        out_d = jnp.bfloat16 if dtype == jnp.float32 else dtype
        y = jax.lax.ragged_dot(normed(x, scale, wide_dtype=dtype)[gather], weight, sizes,
                               preferred_element_type=dtype)
        y = jnp.empty_like(y).at[scatter].set(y)
        return ((y + bias.astype(dtype) + residual.astype(dtype)) * routed.astype(dtype)).astype(out_d)

    def truth(*operands):
        *given, dy = operands
        wide = (a.astype(jnp.float64) for a in given)
        out, pull = jax.vjp(lambda *a: ref_fwd(*a, dtype=jnp.float64), *wide)
        return out, pull(dy.astype(jnp.float64))

    def plain_vjp(*operands):
        *given, dy = operands
        out, pull = jax.vjp(ref_fwd, *given)
        return out, pull(dy)

    def dew_vjp(*operands):
        *given, dy = operands
        with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gemm_prologue="xla",
                                                           gemm_epilogue="fused"):
            out, pull = jax.vjp(lambda *a: fused_gemm.fused(region, *a), *given)
            return out, pull(dy)

    dew_fn, ref_fn = jax.jit(dew_vjp), jax.jit(plain_vjp)
    label = "fused_gemm gather+scatter+prologue+epilogue"
    assert_as_exact(dew_fn, ref_fn, draw, label, truth_fn=truth, seeds=32)




def test_a_fused_product_reads_a_gather_descriptor_as_the_rows_it_names():
    """`fused_gemm.product`'s `gather` a `Gather` (`Combined.rows`': a sort's order of slots, its top-k): the
    look for a region's fusible products (`fused`'s discovery) and its launch read the rows it names, its
    value and gradients bitwise those of the region given its table of rows."""
    tokens_n, slots, depth, width = 64, 2, 64, 64
    rng = np.random.default_rng(17041)
    sizes = jnp.asarray([32, 0, 48, 48], jnp.int32)
    order = jnp.asarray(rng.permutation(tokens_n * slots), jnp.int32)
    x = jnp.asarray(rng.normal(size=(tokens_n, depth)) / 4, jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(4, depth, width)) / 8, jnp.bfloat16)
    bias = jnp.asarray(rng.normal(size=(width,)) / 8, jnp.float32)
    dy = jnp.asarray(rng.normal(size=(tokens_n * slots, width)) / 8, jnp.bfloat16)

    def region(gather):
        def run(x, w, bias):
            y = fused_gemm.product(x, w, sizes, out_dtype=jnp.float32, gather=gather, interpret_on_cpu=True)
            return (y + bias).astype(jnp.bfloat16)
        return run

    def pulled(gather):
        with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gemm_epilogue="fused"):
            out, pull = jax.vjp(lambda *a: fused_gemm.fused(region(gather), *a), x, w, bias)
            return out, pull(dy)

    described, tabled = pulled(Gather(order, slots, in_range=True)), pulled(order // slots)
    for got, want in zip(jax.tree.leaves(described), jax.tree.leaves(tabled), strict=True):
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))


def test_a_product_quantized_after_its_epilogue_stores_the_quantizes_own_outputs():
    """A region ending in a stated block-scaled quantize of its epilogue's value (`formats.MxFp8.quantized`,
    `NvFp4Block.quantized` at a supplied tensor scale): its epilogue fused, the quantize's codec in the launch
    and its codes and block scales stored in the stage's forms, read back bitwise the quantize's own beside
    the epilogue's other output (fp32, so the launch sums as the product declares at any precision), whose
    gradients hold check 1 against the region unfused; resident, its launch's residency judged on its own
    bundle (`hooked_resident`); 64 rows priced too; a grouped product's refused, its block scales a dense
    launch's alone to store transposed."""
    given = jnp.float32(0.75)
    quantizers = {"mxfp8": formats.MxFp8.quantized,
                  "nvfp4": lambda y, scale: formats.NvFp4Block.quantized(y, scale)}

    def region(recipe, sizes=None):
        def run(x, w, bias, scale):
            y = fused_gemm.product(x, w, sizes, out_dtype=jnp.float32) + bias
            value, quantize = y.astype(jnp.bfloat16), quantizers[recipe]
            return y, quantize(value) if recipe == "mxfp8" else quantize(value, scale)
        return run

    def draw(seed):
        rng = np.random.default_rng(1230 + seed)
        return (jnp.asarray(rng.standard_normal((128, 128)), jnp.bfloat16),
                jnp.asarray(rng.standard_normal((128, 256)) / 8, jnp.bfloat16),
                jnp.asarray(rng.standard_normal((256,)), jnp.float32),
                jnp.asarray(rng.standard_normal((128, 256)), jnp.bfloat16))

    def arm(recipe, stage, *, quantized):
        def run(x, w, bias, dy):
            with generation.assumed("sm100"), generation.chosen(gemm_epilogue=stage, grouped_matmul="xla"):
                (y, stated), pull = jax.vjp(lambda *a: fused_gemm.fused(region(recipe), *a, given),
                                            x, w, bias)
                grads = pull((dy.astype(y.dtype), jax.tree.map(jnp.zeros_like, stated)))
            return (y, jax.tree.leaves(stated)) if quantized else (y, *grads)
        return jax.jit(run)

    def truth(x, w, bias, dy):
        wide = (a.astype(jnp.float64) for a in (x, w, bias))
        y, pull = jax.vjp(lambda x, w, bias: x @ w + bias, *wide)
        return y, *pull(dy.astype(jnp.float64))

    x, w, bias, _ = draw(0)
    for recipe in quantizers:
        with generation.assumed("sm100"):
            with generation.chosen(grouped_matmul="mosaic"):
                found = fused_gemm.analysis(region(recipe), x, w, bias, given)
            grouped = fused_gemm.analysis(region(recipe, jnp.asarray([128], jnp.int32)), x, w[None], bias,
                                          given)
            # Rows no tcgen05 tile's 128 divides price their codec on whole tiles, never at the share's rows.
            fewer = fused_gemm.analysis(region(recipe), x[:64], w, bias, given)
        assert (fewer.epilogue.kernel, fewer.refused) == ("fused", None), fewer
        # Resident: its tcgen05 launch's programs its own, the bare product's 128 rows mma.sync's.
        assert (found.epilogue.kernel, found.launch.kernel, found.refused, found.resident) == (
            "fused", "mosaic", None, True), found
        assert found.fused_seconds < found.unfused_seconds, found
        refused = (grouped.epilogue.kernel, grouped.epilogue.refusal.code)
        assert refused == ("xla", "quantized_grouped"), grouped
        with generation.run_precision(ACCURATE):
            (fused_y, fused_q), (y, q) = (arm(recipe, stage, quantized=True)(*draw(0))
                                          for stage in ("fused", "xla"))
        np.testing.assert_array_equal(np.asarray(fused_y), np.asarray(y))
        for got, want in zip(fused_q, q, strict=True):
            assert got.dtype == want.dtype and got.shape == want.shape, (recipe, got, want)
            np.testing.assert_array_equal(np.atleast_1d(np.asarray(got)).view(np.uint8),
                                          np.atleast_1d(np.asarray(want)).view(np.uint8))
        assert_as_exact(arm(recipe, "fused", quantized=False), arm(recipe, "xla", quantized=False), draw,
                        f"fused_gemm {recipe} quantizing epilogue", truth_fn=truth, seeds=8)


def test_a_region_reading_its_bf16_rows_widened_multiplies_them_as_one_part():
    """A region's product of bf16 rows its program widens first (`x.astype(fp32) @ w`, a router's or an
    attention projection's at the highest precision) reads the rows at their own dtype, the product
    computing in fp32 (`fused_gemm.Widened`): the rows one bf16 part, none of their all-zero parts split off
    and stored, its terms the matrix's three, where the widened rows' six took a B300's joined walk through
    six copies of them; and so an 8-bit float's rows (`dtype_lossless_in`, never JAX's lattice, which
    promotes no 8-bit float implicitly: row 17101), their kernel gradient reading them as they are. On
    XLA's launch it is the program's own product, bit for bit (row 17085)."""
    from dew.nn.kernels import grouped_matmul, tuning

    rng = np.random.default_rng(17085)
    w = jnp.asarray(rng.standard_normal((128, 256)) / 16, jnp.float32)

    def region(x, w):
        return fused_gemm.product(x.astype(jnp.float32), w, out_dtype=jnp.float32,
                                  precision=jax.lax.Precision.HIGHEST)

    def loss(x, w):
        return jnp.sum(fused_gemm.fused(region, x, w))

    for rows_dtype in (jnp.bfloat16, jnp.float8_e4m3fn):
        x = jnp.asarray(rng.standard_normal((256, 128)), rows_dtype)
        with generation.assumed("sm103"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as seen:
            jax.eval_shape(functools.partial(fused_gemm.fused, region), x, w)
            jax.eval_shape(jax.grad(loss, argnums=1), x, w)
        rows = [(each.arguments.arguments["tokens"].shape[1], each.arguments.arguments["tokens"].dtype)
                for each in seen if type(each.op) is grouped_matmul.MosaicGmm]
        assert rows[:1] == [(3 * 128, jnp.bfloat16)], (rows_dtype, rows)
        with generation.assumed("sm103"):
            found = fused_gemm.analysis(region, x, w)
        # Its widened base recorded, no stage of its rows' to price: a bare product's arms are one launch.
        assert found.widened and (found.fused_seconds, found.unfused_seconds) == (None, None), found
        with generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
            fused = jax.jit(functools.partial(fused_gemm.fused, region))(x, w)
        np.testing.assert_array_equal(np.asarray(fused).view(np.uint32),
                                      np.asarray(jax.jit(region)(x, w)).view(np.uint32))


@pytest.mark.parametrize("form", ["fused region", "summed in", "read at its routes", "8-bit compute"])
def test_a_gathered_products_8bit_tokens_take_their_gradient_summed_over_their_routes(form):
    """Rows 17136: a gathered grouped product of fp8 tokens, each token read at two routes, differentiates its
    tokens: each route's cotangent through its matrix, summed into its token wide and rounded once, as the
    program's own transpose of its gather and casts rounds it. Its tokens widened to fp32 (a fused region's
    `x.astype(fp32)` at the highest precision, `fused_gemm.Widened`, or `gemm`'s fp32 compute) multiply and
    pull back at the compute dtype, their routes summed into each token by a scatter's adds or read at each
    token's routes (`gathered`, the inverse table a mixture states); under an 8-bit compute of another
    format (e5m2 for e4m3 tokens, an e4m3 output) at their own. JAX's lattice promotes no 8-bit float, so
    the pullback's dtypes are the products' (`at_least_fp32`, `dtype_lossless_in`), never the lattice's."""
    tokens_n, top_k, depth, width = 64, 2, 64, 64
    gather = jnp.asarray(np.random.default_rng(17136).permutation(np.repeat(np.arange(tokens_n), top_k)),
                         jnp.int32)
    table = jnp.argsort(gather, stable=True).reshape(tokens_n, top_k).astype(jnp.int32)
    sizes, rows = jnp.asarray([64, 64], jnp.int32), tokens_n * top_k
    narrow = form == "8-bit compute"
    compute, out_dtype = (jnp.float8_e5m2, jnp.float8_e4m3fn) if narrow else (jnp.float32, jnp.float32)
    highest = None if narrow else jax.lax.Precision.HIGHEST

    def draw(seed):
        rng = np.random.default_rng(17136 + seed)
        return (jnp.asarray(rng.standard_normal((tokens_n, depth)), jnp.float8_e4m3fn),
                jnp.asarray(rng.standard_normal((2, depth, width)) / 8, compute if narrow else jnp.float32),
                jnp.asarray(rng.standard_normal((rows, width)), out_dtype))

    def ours(x, w):
        if form == "fused region":
            return fused_gemm.fused(lambda x, w: fused_gemm.product(
                x.astype(jnp.float32), w, sizes, out_dtype=jnp.float32, precision=highest, gather=gather,
                interpret_on_cpu=True), x, w)
        return gemm.gemm(x, w, sizes, gather=gather, gathered=table if form == "read at its routes" else None,
                         compute=compute, precision=highest, out_dtype=out_dtype, interpret_on_cpu=True)

    def program(x, w, dtype, read=True):
        # Each expert's rows of the tokens as the forward casts them (`read`), multiplied in `dtype`.
        taken = (x.astype(compute) if read else x).astype(dtype)[gather]
        products = (jnp.matmul(taken[:64], w[0].astype(dtype), precision=jax.lax.Precision.HIGHEST),
                    jnp.matmul(taken[64:], w[1].astype(dtype), precision=jax.lax.Precision.HIGHEST))
        return jnp.concatenate(products)

    def arm(product):
        def run(x, w, dy):
            out, pull = jax.vjp(product, x, w)
            return out, *pull(dy)
        return jax.jit(run)

    def dew(x, w, dy):
        with generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
            return arm(ours)(x, w, dy)

    def truth(x, w, dy):
        # The tokens' values as the forward casts them, each cast's derivative the identity (as JAX's): no
        # rounding of the truth's cotangents, which a cast within it would round at its dtype.
        wide = x.astype(jnp.float64)
        cast = x.astype(compute).astype(jnp.float64) - wide
        out, pull = jax.vjp(lambda x, w: program(x + cast, w, jnp.float64, read=False), wide,
                            w.astype(jnp.float64))
        return out, *pull(dy.astype(jnp.float64))

    reference = arm(lambda x, w: program(x, w, jnp.float32).astype(out_dtype))
    assert_as_exact(dew, reference, draw, f"gemm a gathered product's 8-bit tokens' gradient, {form}",
                    truth_fn=truth, seeds=8)


def test_a_region_reading_its_bf16_matrix_widened_multiplies_it_as_one_part():
    """A region's product whose matrix its program widens from bf16 first (`x @ w.astype(fp32)` at the highest
    precision) reads the matrix at its own dtype (`fused_gemm._matrix`): its one bf16 part, the rows' three
    the product's terms, where the widened matrix's six took a B300's joined walk through six copies of the
    rows. On XLA's launch it is the program's own product, bit for bit (row 17085)."""
    from dew.nn.kernels import grouped_matmul, tuning

    rng = np.random.default_rng(17087)
    x = jnp.asarray(rng.standard_normal((256, 128)), jnp.float32)
    w = jnp.asarray(rng.standard_normal((128, 256)) / 16, jnp.bfloat16)

    def region(x, w):
        return fused_gemm.product(x, w.astype(jnp.float32), out_dtype=jnp.float32,
                                  precision=jax.lax.Precision.HIGHEST)

    with generation.assumed("sm103"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as seen:
        jax.eval_shape(functools.partial(fused_gemm.fused, region), x, w)
    rows = [(each.arguments.arguments["tokens"].shape[1], each.arguments.arguments["tokens"].dtype)
            for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)]
    assert rows == [(3 * 128, jnp.bfloat16)], rows
    with generation.assumed("sm103"):
        # Its rows are as given: no prologue of theirs is a widened base.
        assert not fused_gemm.analysis(region, x, w).widened
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
        fused = jax.jit(functools.partial(fused_gemm.fused, region))(x, w)
    np.testing.assert_array_equal(np.asarray(fused).view(np.uint32),
                                  np.asarray(jax.jit(region)(x, w)).view(np.uint32))


def test_a_routers_widened_rows_through_the_fusion_pass_are_one_part_of_its_product():
    """A router's capped logits (`x.astype(fp32)` of bf16 rows held in batch and sequence axes, times an fp32
    matrix at the highest precision, a softcap past it) through the algebra's fusion pass: the region holding
    the widening as its prologue and the cap as its epilogue is taken, its widening the launch's own stage
    (`fused_gemm._prologue`'s `Widened`, reported as the prologue's), so each launch reads the rows at their
    own dtype, one part against the matrix's three. A B300 census's such region went untaken, its prologue
    unreported, the region without it written with fp32 rows split three ways (58 GB a step, row 17085)."""
    from dew import algebra
    from dew.nn.kernels import grouped_matmul, tuning

    def logits(x, w):
        product = jnp.einsum("bsk,kn->bsn", x.astype(jnp.float32), w, precision=jax.lax.Precision.HIGHEST)
        return 30.0 * jnp.tanh(product / 30.0)

    shapes = (jax.ShapeDtypeStruct((4, 512, 2048), jnp.bfloat16),
              jax.ShapeDtypeStruct((2048, 256), jnp.float32))
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as seen:
        jax.make_jaxpr(algebra.rewritten(logits, kernels=True))(*shapes)
    rows = [(each.arguments.arguments["tokens"].shape, each.arguments.arguments["tokens"].dtype)
            for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)]
    assert rows == [((2048, 2048), jnp.bfloat16)] * 3, rows


def test_a_widening_that_states_its_own_derivative_keeps_it_before_a_regions_product():
    """A producer whose primal only widens its rows but whose call states its own derivative (a custom JVP
    scaling its tangent) is the producer's to keep: the region's product differentiates through it as the
    program does, never reading its base as a plain widening (`fused_gemm.Widened`, row 17085)."""
    rng = np.random.default_rng(17086)
    x = jnp.asarray(rng.standard_normal((256, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((128, 256)) / 16, jnp.float32)

    @jax.custom_jvp
    def cast(x):
        return x.astype(jnp.float32)

    @cast.defjvp
    def _cast_jvp(primals, tangents):
        return cast(primals[0]), 2 * tangents[0].astype(jnp.float32)

    def region(x, w):
        return fused_gemm.product(cast(x), w, out_dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST)

    def summed(program):
        return jax.jit(jax.grad(lambda x, w: jnp.sum(program(x, w)), argnums=(0, 1)))

    with generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
        fused = summed(functools.partial(fused_gemm.fused, region))(x, w)
    for got, want in zip(fused, summed(region)(x, w), strict=True):
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))


def test_a_quantizing_stage_sums_its_product_as_the_region_declares():
    """A quantizing epilogue's launch sums the product as the region declares it, whatever its stores
    (`gemm`'s `summed_as`, the product's own): an fp32 product above the default precision read only
    through the quantize sums exactly, as the plain product does, and a bf16 one there whose named fp32
    value is a launch's output does not; under x64 an fp64 product, or an fp32 one the consumer widens
    before it quantizes (the codec reads fp32), its launch XLA's (no kernel takes x64)."""
    from dew.nn.kernels import grouped_matmul, tuning

    rng = np.random.default_rng(1232)
    x = jnp.asarray(rng.standard_normal((128, 512)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((512, 256)) / 16, jnp.bfloat16)

    def summed(x, w):
        return formats.MxFp8.quantized(fused_gemm.product(x, w, out_dtype=jnp.float32,
                                                          precision=jax.lax.Precision.HIGHEST))

    def named(x, w):
        y = fused_gemm.product(x, w, out_dtype=jnp.bfloat16, precision=jax.lax.Precision.HIGHEST)
        return formats.MxFp8.quantized(checkpoint_name(y.astype(jnp.float32), "quantized"))

    def wide(x, w):
        return formats.MxFp8.quantized(fused_gemm.product(x, w, out_dtype=jnp.float64))

    def widened(x, w):
        return formats.MxFp8.quantized(fused_gemm.product(x, w, out_dtype=jnp.float32).astype(jnp.float64))

    def refused(region, code, launch="mosaic"):
        with generation.assumed("sm100"):
            with generation.chosen(grouped_matmul=launch):
                found = fused_gemm.analysis(region, x, w)
            with generation.chosen(grouped_matmul="xla"):
                fused = jax.tree.leaves(jax.jit(functools.partial(fused_gemm.fused, region))(x, w))
        assert (found.epilogue.kernel, found.epilogue.refusal.code) == ("xla", code), found
        for got, want in zip(fused, jax.tree.leaves(jax.jit(region)(x, w)), strict=True):
            np.testing.assert_array_equal(np.atleast_1d(np.asarray(got)).view(np.uint8),
                                          np.atleast_1d(np.asarray(want)).view(np.uint8))

    for region, product_dtype in ((summed, jnp.float32), (named, jnp.bfloat16)):
        with generation.assumed("sm100"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as seen:
            found = fused_gemm.analysis(region, x, w)
            jax.eval_shape(functools.partial(fused_gemm.fused, region), x, w)
            plain = jax.eval_shape(lambda x, w, dtype=product_dtype: fused_gemm.product(
                x, w, out_dtype=dtype, precision=jax.lax.Precision.HIGHEST), x, w)
        sums = [each.arguments.arguments["exact_sums"] for each in seen
                if isinstance(each.op, grouped_matmul.MosaicGmm)]
        assert found.epilogue.kernel == "fused", found.epilogue.refusal
        assert plain.dtype == product_dtype and sums == [product_dtype == jnp.float32] * 2, seen
    with jax.enable_x64(new_val=True):
        for region in (wide, widened):
            refused(region, "quantized_width", launch="xla")


@INTERPRETS
def test_a_launch_quantizing_its_epilogue_stores_the_quantizes_bytes():
    """The template's tcgen05 launch of a bf16 product whose epilogue quantizes it as MXFP8 (a B200's,
    interpreted): its codes and its transposed block scales stored as the launch's forms store them, bitwise
    the stated quantize's of the region run apart."""
    rng = np.random.default_rng(1231)
    x = jnp.asarray(rng.standard_normal((128, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((128, 128)) / 8, jnp.bfloat16)

    def region(x, w):
        y = fused_gemm.product(x, w, out_dtype=jnp.bfloat16, interpret_on_cpu=True)
        return formats.MxFp8.quantized(y)

    def run(stage, launch):
        with generation.assumed("sm100"), generation.chosen(gemm_epilogue=stage, grouped_matmul=launch):
            return jax.tree.leaves(jax.jit(lambda *a: fused_gemm.fused(region, *a))(x, w))

    for got, want in zip(run("fused", "mosaic"), run("xla", "xla"), strict=True):
        np.testing.assert_array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))


def test_a_products_row_sum_after_its_epilogue_stores_its_blocks_partials(monkeypatch):
    """A region ending in a sum over the product's columns of its epilogue's value (`jnp.sum(..., axis=-1)`,
    a hyper-connection write's or a norm's row reduction): its epilogue fused, the summed value stored as
    each block's fp32 row sums (`fused_gemm.Summing`, `quantized.Form.summed`), their sum after the
    launch the row's, on par with the region unfused (check 1) against float64, its gradients too (each
    row's cotangent pulled back through the blocks' store); priced below it, the `[rows, width]` value never
    stored; a grouped product's refused, its partials a dense launch's alone to store transposed; an integer
    sum the consumer's own, exact past fp32's significand where fp32 partials would round it."""
    def region(sizes=None, integer=False):
        def run(x, w):
            y = fused_gemm.product(x, w, sizes, out_dtype=jnp.float32)
            return jnp.sum((y * 2 ** 26).astype(jnp.int32) if integer else jax.nn.silu(y), axis=-1)
        return run

    def draw(seed):
        rng = np.random.default_rng(1240 + seed)
        return (jnp.asarray(rng.standard_normal((256, 128)), jnp.bfloat16),
                jnp.asarray(rng.standard_normal((128, 256)) / 8, jnp.bfloat16),
                jnp.asarray(rng.standard_normal((256,)), jnp.float32))

    def arm(stage):
        # The launch's epilogue on XLA's route, which a CPU runs, its stores the template's forms
        # (`gemm_xla`'s), the template's own interpreted in tests/test_gemm_template.py.
        def run(x, w, dy):
            with generation.assumed("sm90"), generation.chosen(gemm_epilogue=stage, grouped_matmul="xla"):
                out, pull = jax.vjp(lambda *a: fused_gemm.fused(region(), *a), x, w)
            return out, *pull(dy)
        return jax.jit(run)

    def counts(x, w):
        with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
            return fused_gemm.fused(region(integer=True), x, w)

    def summed(x, w):
        return jnp.sum(jax.nn.silu(x @ w), axis=-1)

    def truth(x, w, dy):
        out, pull = jax.vjp(summed, *(a.astype(jnp.float64) for a in (x, w)))
        return out, *pull(dy.astype(jnp.float64))

    from jax.extend import core

    x, w, _ = draw(0)
    priced, prices = fused_gemm.priced, []

    def observe(quote, target):
        prices.append(quote)
        return priced(quote, target)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), monkeypatch.context() as spy:
        spy.setattr(fused_gemm, "priced", observe)
        found = fused_gemm.analysis(region(), x, w)
        grouped = fused_gemm.analysis(region(jnp.asarray([256], jnp.int32)), x, w[None])
        def narrow(x, w):
            return jax.lax.reduce_sum(fused_gemm.product(x, w, out_dtype=jnp.bfloat16), axes=(1,))

        fused_gemm.analysis(narrow, x, w[:, :fused_gemm.SUMMED.divisor])
    [quote, narrow_quote] = [q for q in prices if q.finish is not None]
    # A single partial is already the row sum, but still needs the declared cast.
    row = jnp.arange(256, dtype=jnp.float32)[None] + 0.25
    (cast,) = core.jaxpr_as_fun(core.Jaxpr(narrow_quote.finish, []))(row)
    assert cast.dtype == jnp.bfloat16
    np.testing.assert_array_equal(cast, row[0].astype(jnp.bfloat16))
    # Evaluate the programs priced for both arms. Each has to do its own
    # reduction before the final merge of the stored partials.
    product = x.astype(jnp.float32) @ w.astype(jnp.float32)

    def run(program):
        return core.jaxpr_as_fun(core.Jaxpr(program, []))(product)[0]

    blocks = run(quote.consumers)
    values = jax.nn.silu(product)
    np.testing.assert_array_equal(blocks, values.reshape(256, -1, fused_gemm.SUMMED.divisor).sum(-1).T)
    np.testing.assert_array_equal(run(quote.separate), values.sum(-1))
    assert (found.epilogue.kernel, found.launch.kernel, found.refused) == ("fused", "mosaic", None), found
    assert found.fused_seconds < found.unfused_seconds, found
    assert (grouped.epilogue.kernel, grouped.epilogue.refusal.code) == ("xla", "summed_grouped"), grouped
    assert_as_exact(arm("fused"), arm("xla"), draw, "fused_gemm a row sum's partials", truth_fn=truth,
                    seeds=8)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        counted = fused_gemm.analysis(region(integer=True), x, w)
    assert (counted.epilogue.kernel, counted.epilogue.refusal.code) == ("xla", "summed_integer"), counted
    np.testing.assert_array_equal(jax.jit(counts)(x, w), jax.jit(region(integer=True))(x, w))


def test_a_16_bit_products_row_sum_sums_the_product_as_its_output_does():
    """`fused_gemm.Summing` of a bf16 product asked above the default precision (a projection's bf16 output
    through its bias and activation, summed over its columns in fp32): its launch's fp32 partials sum the
    epilogue's value, not the product (`quantized.summing`), so the launch declares the product as its bf16
    output does and the region fuses, not refused for summing it otherwise."""
    def region(x, w, b):
        y = fused_gemm.product(x, w, out_dtype=jnp.bfloat16, precision=jax.lax.Precision.HIGHEST)
        return jnp.sum(jax.nn.relu(y + b).astype(jnp.float32), axis=-1)

    rng = np.random.default_rng(16803)
    x, w, b = (jnp.asarray(rng.standard_normal(shape), jnp.bfloat16)
               for shape in ((256, 128), (128, 256), (256,)))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        found = fused_gemm.analysis(region, x, w, b)
    assert (found.epilogue.kernel, found.launch.kernel, found.refused) == ("fused", "mosaic", None), found


def test_a_captured_scalar_is_its_epilogues_vector_of_columns():
    """`fused_gemm._scalars_lifted`: a region reading a scalar it captured (a step's traced scale beside the
    product; a manual body's literals, each cast along its axes under `check_vma`) fuses, each scalar read as
    a vector of its value along the product's columns, a bias's side; its value and gradients on par with the
    region unfused (check 1) against float64."""
    from dew.nn.kernels import grouped_matmul, tuning

    def region(x, w, b, scale):
        return jax.nn.relu(fused_gemm.product(x, w, out_dtype=jnp.float32) + b) * scale

    def draw(seed):
        rng = np.random.default_rng(1295 + seed)
        return (jnp.asarray(rng.standard_normal((256, 128)), jnp.bfloat16),
                jnp.asarray(rng.standard_normal((128, 256)) / 8, jnp.bfloat16),
                jnp.asarray(rng.standard_normal((256,)), jnp.float32),
                jnp.asarray(rng.uniform(0.5, 2.0), jnp.float32),
                jnp.asarray(rng.standard_normal((256, 256)), jnp.float32))

    def arm(stage):
        def run(x, w, b, scale, dy):
            with generation.assumed("sm90"), generation.chosen(gemm_epilogue=stage, grouped_matmul="xla"):
                out, pull = jax.vjp(lambda *a: fused_gemm.fused(region, *a), x, w, b, scale)
            return out, *pull(dy)
        return jax.jit(run)

    def truth(x, w, b, scale, dy):
        wide = (a.astype(jnp.float64) for a in (x, w, b, scale))
        out, pull = jax.vjp(lambda x, w, b, scale: jax.nn.relu(x @ w + b) * scale, *wide)
        return out, *pull(dy.astype(jnp.float64))

    x, w, b, scale, _ = draw(0)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        found = fused_gemm.analysis(region, x, w, b, scale)
    assert (found.epilogue.kernel, found.launch.kernel, found.refused) == ("fused", "mosaic", None), (
        found.epilogue.refusal)
    assert_as_exact(arm("fused"), arm("xla"), draw, "fused_gemm a captured scalar", truth_fn=truth, seeds=8)

    def body(x, w, b):
        with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gemm_epilogue="fused"):
            return fused_gemm.fused(lambda x, w, b: jax.nn.relu(fused_gemm.product(
                x, w, out_dtype=jnp.float32) + b) * 2, x, w, b)

    spec = jax.sharding.PartitionSpec()
    with jax.set_mesh(jax.make_mesh((1,), ("data",))), tuning.seen() as launched:
        jax.eval_shape(jax.shard_map(body, in_specs=(spec,) * 3, out_specs=spec, check_vma=True), x, w, b)
    hooked = [each.arguments.arguments["hooks"].epilogue is not None for each in launched
              if isinstance(each.op, grouped_matmul.MosaicGmm)]
    assert hooked == [True], launched


@pytest.mark.parametrize("out_dtype", [jnp.float32, jnp.bfloat16], ids=["promoted", "bf16"])
def test_a_16_bit_captured_scalars_gradient_sums_its_columns_before_its_rounding(out_dtype):
    """`fused_gemm._scalars_lifted` holds a bf16 scalar's vector in fp32 (`_widened`), each entry read in bf16
    past its broadcast, so its gradient sums the columns' cotangents in fp32 before its one rounding: columns
    of 257 and -256 give 1, where a bf16 vector had rounded each column's first (257 to 256, the gradient 0);
    lifted where the region promotes it (an fp32 product's, as the region's own gradient) and where a bf16
    product multiplies it in bf16."""
    def region(x, w, scale):
        return fused_gemm.product(x, w, out_dtype=out_dtype) * scale

    x, w = jnp.ones((128, 128), jnp.bfloat16), jnp.zeros((128, 256), jnp.bfloat16).at[0, :2].set(1)
    scale = jnp.asarray(1, jnp.bfloat16)
    dy = jnp.zeros((128, 256), out_dtype).at[:2, 0].set(jnp.asarray([128, 129], out_dtype)).at[0, 1].set(-256)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        found = fused_gemm.analysis(region, x, w, scale)
    assert (found.epilogue.kernel, found.refused) == ("fused", None), found.epilogue.refusal

    def pulled(stage):
        with generation.assumed("sm90"), generation.chosen(gemm_epilogue=stage, grouped_matmul="xla"):
            _, pull = jax.vjp(lambda scale: fused_gemm.fused(region, x, w, scale), scale)
            return float(pull(dy)[0])
    assert pulled("fused") == 1.0
    if out_dtype == jnp.float32:
        assert pulled("xla") == 1.0


def test_a_scalar_its_region_branches_on_is_computed_before_the_launch():
    """`fused_gemm._lifts`: a scalar the region computes from its captured one through a branch
    (`lax.cond`'s programs, `programs.bodies`) is computed before the launch, its value read as a vector,
    the region fused; its value and gradients on par with it unfused (check 1) against float64 (the branch's
    programs had been read as a scalar's arithmetic, its index and operands broadcast to the columns)."""
    def region(x, w, scale):
        flipped = jax.lax.cond(scale > 1, lambda s: s, lambda s: -s, scale)
        return fused_gemm.product(x, w, out_dtype=jnp.float32) * flipped

    def draw(seed):
        rng = np.random.default_rng(1297 + seed)
        return (jnp.asarray(rng.standard_normal((256, 128)), jnp.bfloat16),
                jnp.asarray(rng.standard_normal((128, 256)) / 8, jnp.bfloat16),
                jnp.asarray(rng.uniform(0.5, 2.0), jnp.float32),
                jnp.asarray(rng.standard_normal((256, 256)), jnp.float32))

    def arm(stage):
        def run(x, w, scale, dy):
            with generation.assumed("sm90"), generation.chosen(gemm_epilogue=stage, grouped_matmul="xla"):
                out, pull = jax.vjp(lambda *a: fused_gemm.fused(region, *a), x, w, scale)
                return out, *pull(dy)
        return jax.jit(run)

    def truth(x, w, scale, dy):
        wide = (a.astype(jnp.float64) for a in (x, w, scale))
        out, pull = jax.vjp(lambda x, w, s: (x @ w) * jnp.where(s > 1, s, -s), *wide)
        return out, *pull(dy.astype(jnp.float64))

    x, w, scale, _ = draw(0)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        found = fused_gemm.analysis(region, x, w, scale)
    assert (found.epilogue.kernel, found.refused) == ("fused", None), found.epilogue.refusal
    assert_as_exact(arm("fused"), arm("xla"), draw, "fused_gemm a branch of a captured scalar",
                    truth_fn=truth, seeds=8)


def test_a_captured_scalars_effect_is_never_computed_before_the_launch():
    """`fused_gemm._lifts` takes no equation carrying an effect among the scalars it computes before the
    launch (an ordered callback of a captured scale): computed there, it would run again where the region
    runs apart (an XLA epilogue, a tile's refusal), twice in all."""
    def consumer(scale, acc):
        io_callback(lambda value: None, None, scale, ordered=True)
        return acc * scale

    program = jax.make_jaxpr(consumer)(jnp.float32(1.5), jax.ShapeDtypeStruct((128, 256), jnp.float32)).jaxpr
    assert fused_gemm._lifts(program, frozenset(program.invars[:1]), 256) is None


def test_a_fused_norms_launch_is_its_products_prologue():
    """An RMS norm's fused launch (`norms.rms_normalized`'s Pallas kernel) before a product: its meaning
    split as a written norm's (`norm_swiglu.norm_stage`), the rows' statistic in XLA and their scaling the
    launch's prologue, its value and its gradients holding check 1 against the norm launched apart."""
    def region(x, scale, w):
        normed = norms.rms_normalized(x, scale, 1e-6, jnp.bfloat16, scale_offset=False,
                                      scale_after_cast=False, fp32_statistics=True, implementation="pallas")
        return fused_gemm.product(normed, w, out_dtype=jnp.float32).astype(jnp.bfloat16)

    def draw(seed):
        rng = np.random.default_rng(1232 + seed)
        return (jnp.asarray(rng.standard_normal((128, 128)), jnp.bfloat16),
                jnp.asarray(1 + rng.standard_normal(128) / 8, jnp.float32),
                jnp.asarray(rng.standard_normal((128, 96)) / 8, jnp.bfloat16),
                jnp.asarray(rng.standard_normal((128, 96)), jnp.bfloat16))

    def arm(stage):
        def run(x, scale, w, dy):
            # The norm's launch interpreted, as a CPU runs it for the H100 it is lowered for.
            with (generation.assumed("sm90", interpreted=True),
                  generation.chosen(gemm_prologue=stage, grouped_matmul="xla")):
                out, pull = jax.vjp(lambda *a: fused_gemm.fused(region, *a), x, scale, w)
            return out, *pull(dy)
        return jax.jit(run)

    def truth(x, scale, w, dy):
        def plain(x, scale, w):
            return (x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6) * scale) @ w
        out, pull = jax.vjp(plain, *(a.astype(jnp.float64) for a in (x, scale, w)))
        return out, *pull(dy.astype(jnp.float64))

    x, scale, w, _ = draw(0)
    with generation.assumed("sm90"), generation.routes() as routes:
        jax.eval_shape(region, x, scale, w)
    assert (generation.Choice.RMS_NORM, "pallas") in {(r.choice, r.kernel) for r in routes}, routes
    with generation.assumed("sm90"):
        found = fused_gemm.analysis(region, x, scale, w)
    assert (found.prologue.kernel, found.refused) == ("fused", None), found
    assert_as_exact(arm("fused"), arm("xla"), draw, "fused_gemm a fused norm's launch as its prologue",
                    truth_fn=truth, seeds=8)
