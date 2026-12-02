"""The fusion search (docs/design/algebra.md §2 "Fusion", `dew.algebra.fusion`): a program's products and
their elementwise producers and consumers fused into the GEMM template's prologue and epilogue by the
compile-time pass, where the template takes the product and its price says fused wins. Every program
computes what it does as written, its gradients too, whatever the pass fuses."""

import contextlib
import contextvars
import functools
import json
import subprocess
import sys
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import interprets, lowers

from dew import _facts, algebra
from dew.nn.kernels import generation
from dew.nn.kernels.templates import report
from dew.nn.precision import Numerics


def draw(seed: int = 7):
    """Integer operands whose sums pass bf16's 256, so a dot's own rounding to bf16 matters, every product
    and fp32 sum exact: host arrays, NumPy's, which a GPU tier part's prepare places nowhere (bible §8: a
    draw of JAX's ran on its compile-only device, rows 10096 on)."""
    rng = np.random.default_rng(seed)
    return (rng.integers(-7, 8, (256, 512)).astype(jnp.bfloat16),
            rng.integers(-7, 8, (512, 256)).astype(jnp.bfloat16),
            rng.integers(-3, 4, (256,)).astype(jnp.bfloat16),
            rng.integers(-3, 4, (256, 256)).astype(jnp.bfloat16))


def ran(fn, label: str, *operands):
    """`fn` jitted over host arrays `operands`, as a GPU tier part's prepare compiles it ahead and its run
    runs it (`reference_error.ahead_arm`: a bitwise check's program, computing nothing in the prepare);
    outside a part, run as it is."""
    from reference_error import ahead_arm

    return ahead_arm(jax.jit(fn), label)(*operands)


def _passed(fn, *operands, kernels: bool = True):
    """`fn` under the algebra pass (`algebra.rewritten`, its kernels too where `kernels`), made where it is
    traced: a program of it is stated by `fn` (`truths_ahead.arm_role`), where the pass's own closure holds
    JAX's token, which no statement holds."""
    return algebra.rewritten(fn, kernels=kernels)(*operands)


def biased(x, w, bias, other):
    """A projection, its bias and a scale after it."""
    del other
    return (x @ w + bias) * jnp.bfloat16(2)


def escaping(x, w, bias, other):
    """A projection whose product is read after its consumers too."""
    del other
    product = x @ w
    return product + bias, product


def widened(x, w, bias, other):
    """A projection rounded to bf16, then widened and added to in float32."""
    del other
    return (x @ w).astype(jnp.float32) + bias.astype(jnp.float32)


def chained(x, w, bias, other):
    """A projection whose consumer feeds a second projection, its own consumer after it."""
    hidden = jnp.maximum(x @ w + bias, jnp.bfloat16(0))
    return hidden @ other - bias


def bare(x, w, bias, other):
    """A projection alone, nothing after it."""
    del bias, other
    return x @ w


def kernel_gradient(x, w, bias, other):
    """A kernel gradient's product, xᵀ @ dy: the rows contracted."""
    del w, bias
    return x.T @ other


SIZES = (96, 160)
"""Two groups' rows of `draw`'s 256."""


def grouped(x, w, bias, other):
    """Each group's rows times its matrix (`lax.ragged_dot`, an MoE's experts), a bias after it."""
    del other
    return jax.lax.ragged_dot(x, jnp.stack([w, -w]), jnp.asarray(SIZES, jnp.int32)) + bias


def grouped_kernel_gradient(x, w, bias, other):
    """Each group's rows of x contracted with its rows of dy, `[groups, depth, columns]`: the grouped
    kernel gradient's form (`lax.ragged_dot_general`, the rows ragged within the contraction)."""
    del w, bias
    numbers = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((0,), (0,)), ((), ())),
                                               lhs_ragged_dimensions=[0], rhs_group_dimensions=[])
    return jax.lax.ragged_dot_general(x, other, jnp.asarray(SIZES, jnp.int32), numbers)


def scaled_by_its_first_bias(x, w, bias, other):
    """A projection times a scalar the program reads from its bias: an epilogue capturing an array that
    follows no launch axis, which the template refuses, so its product is weighed alone (row 8996)."""
    del other
    return (x @ w) * bias[0]


def formed_and_added_back(x, w, bias, other):
    """Rows formed before a square projection (its prologue), its product scaled by a scalar after it (an
    epilogue the template refuses) and the rows added back: the region without its epilogue keeps the rows
    its restored consumer reads (row 8996's head review: it removed them)."""
    del x, w
    rows = other * jnp.bfloat16(2)
    return (rows @ other) * bias[0] + rows


def formed_and_returned(x, w, bias, other):
    """Rows formed before a projection and returned beside it, its product scaled by a scalar after it: a
    prologue the region replays though the program keeps it, whose operand the region without its epilogue
    reads (row 8996's head review: its inputs missed it)."""
    del other
    rows = x * jnp.bfloat16(2)
    return (rows @ w) * bias[0], rows


LAYERS = [biased, escaping, widened, chained, bare, kernel_gradient, grouped, grouped_kernel_gradient,
          scaled_by_its_first_bias, formed_and_added_back, formed_and_returned]


def as_written(layer, *operands):
    """`layer` as written over `operands`, prepared ahead where a part prepares (`ran`)."""
    return ran(layer, f"{layer.__name__} as written", *operands)


def under_the_pass(layer, *operands):
    """`layer` under the pass with its kernels over `operands`, prepared ahead where a part prepares
    (`ran`). Named apart from `algebra.rewritten`, which `_passed` calls: a statement reads each name a
    function's code holds, an attribute's too (`dew._sources.names_read`), so a global of that name is
    read, and this one reads `ran`'s store (rows 10064 on: an arm no statement held)."""
    return ran(functools.partial(_passed, layer), f"{layer.__name__} under the pass", *operands)


def assert_equal(got, expected):
    for value, reference in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(value, np.float32), np.asarray(reference, np.float32))


ARMS = [pytest.param(name, named, marks=lowers(name), id=label)
        for name, named, label in (("sm90", {"grouped_matmul": "mosaic"}, "sm90-named"),
                                   ("sm80", {"grouped_matmul": "mosaic"}, "sm80-named"),
                                   ("sm90", {}, "sm90"), ("sm80", {}, "sm80"))]
"""Each GPU and the kernels a call names: an H100's template named for its projections (an A/B's arm, where
the pass fuses their consumers into its epilogue), an A100's (whose template takes no side operand, so the
pass keeps the program as traced), and an H100's and an A100's selectors, which give a dense projection
XLA's dot. Each runs where this process lowers its generation's Mosaic kernels as it does (`lowers`): a
CPU interprets every one; a GPU runs its own (an A100 refuses an H100's tile, past its shared memory, and an
H100 an A100's copies)."""


def test_a_program_writing_a_ref_inside_a_nested_body_computes_as_written():
    """A program one of whose equations makes no value but writes a ref in its nested body, which binds the
    anchors the pass reads regions around (an exponential, an inverse square root, a sigmoid: a launch that
    rewalks into its outputs in place, a fused backward's dQ), under the pass with its kernels: the
    recognizer reads no region around it, and the program computes as written, bitwise."""
    def written(x):
        out = jax.new_ref(jnp.zeros_like(x))

        def anchored():
            out[...] = jnp.exp(x) + jax.lax.rsqrt(jnp.abs(x) + 1) + jax.nn.sigmoid(x)

        jax.lax.cond(jnp.all(jnp.isfinite(x)), anchored, lambda: None)
        return jax.freeze(out) * 2

    x = np.random.default_rng(4783).standard_normal((4, 8)).astype(np.float32)
    with generation.assumed("sm90"):
        assert_equal(under_the_pass(written, x), as_written(written, x))


@pytest.mark.parametrize("layer", LAYERS, ids=lambda layer: layer.__name__)
@pytest.mark.parametrize(("generation_name", "named"), ARMS)
def test_a_layer_under_the_pass_computes_what_it_does_as_written(layer, generation_name, named):
    """Each layer under the pass computes what it does as written, bitwise, in each arm (`ARMS`): an
    epilogue reads its product as the dot rounds it, a product read after its consumers is still its own,
    a widened product widens the dot's rounding."""
    operands = draw()
    with generation.assumed(generation_name), generation.chosen(**named):
        assert_equal(under_the_pass(layer, *operands), as_written(layer, *operands))


@pytest.mark.parametrize("layer", [biased, chained], ids=lambda layer: layer.__name__)
def test_a_layers_gradient_under_the_pass_is_its_gradient_as_written(layer):
    """The gradient of each layer's sum against a fixed cotangent, under the pass on a GPU whose template a
    call names (its backward's products candidates of their own), is the gradient as written, bitwise."""
    operands = draw()
    cotangent = np.random.default_rng(11).integers(-2, 3, (256, 256)).astype(jnp.bfloat16)

    def loss(f):
        return lambda *xs: jnp.sum((f(*xs) * cotangent).astype(jnp.float32))

    grad = jax.grad(loss(layer), argnums=(0, 1, 2))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        assert_equal(ran(functools.partial(_passed, grad, kernels=False), "the gradient under the pass",
                         *operands),
                     ran(grad, "the gradient as written", *operands))


@pytest.mark.parametrize("forms", ["fast", "accurate"])
@pytest.mark.parametrize("layer", [bare, kernel_gradient, grouped, grouped_kernel_gradient],
                         ids=lambda layer: layer.__name__)
def test_a_plain_programs_product_runs_the_template_its_call_names(layer, forms):
    """A plain JAX program's product of each form the template takes (`fusion.Form`: alone, a kernel
    gradient's, each group's rows times its matrix, a grouped kernel gradient's), under the pass on an H100
    whose template a call names, runs the template's launch (its route reported as the selector's), where
    the program as written runs XLA's dot; under the accurate forms too, which limit the pass's
    reassociation alone (row 4730)."""
    operands = draw()
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          generation.run_precision(Numerics(forms=forms))):
        with generation.routes() as written:
            jax.jit(layer).trace(*operands)
        with generation.routes() as passed:
            jax.jit(algebra.rewritten(layer, kernels=True)).trace(*operands)
    assert not any(route.choice == "grouped_matmul" for route in written)
    assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in passed)


def bare_grouped(x, w, bias, other):
    """A grouped product alone, nothing after it."""
    del bias, other
    return jax.lax.ragged_dot(x, jnp.stack([w, -w]), jnp.asarray(SIZES, jnp.int32))


def bare_transposed_rhs(x, w, bias, other):
    """A bare product with its right operand transposed and shared (`x @ xᵀ`), nothing after it."""
    del w, bias, other
    return jax.lax.dot_general(x, x, (((1,), (1,)), ((), ())))


def dense_kernel_gradient(x, w, bias, other):
    """A dense kernel gradient `xᵀ @ dy` (`dot_general` contracting both row axes, `Form.transpose_lhs`)."""
    del w, bias
    return jax.lax.dot_general(x, other, (((0,), (0,)), ((), ())))


def dense_kernel_gradient_plus_bias(x, w, bias, other):
    """A dense kernel gradient followed by a bias add that stays in XLA after `gemm.gemm_t`."""
    del w
    return jax.lax.dot_general(x, other, (((0,), (0,)), ((), ()))) + bias


def _direct_control(layer, *, interpret_on_cpu: bool):
    """The corresponding direct `gemm.gemm` / `gemm.gemm_t` program for each direct-path layer."""
    from dew.nn.kernels import gemm

    if layer is bare:
        return lambda x, w, bias, other: gemm.gemm(x, w, None, out_dtype=x.dtype,
                                                   interpret_on_cpu=interpret_on_cpu)
    if layer is bare_grouped:
        return lambda x, w, bias, other: gemm.gemm(x, jnp.stack([w, -w]), jnp.asarray(SIZES, jnp.int32),
                                                   out_dtype=x.dtype, interpret_on_cpu=interpret_on_cpu)
    if layer is bare_transposed_rhs:
        return lambda x, w, bias, other: gemm.gemm(x, x, None, transpose_rhs=True, out_dtype=x.dtype,
                                                   interpret_on_cpu=interpret_on_cpu)
    if layer is dense_kernel_gradient:
        return lambda x, w, bias, other: gemm.gemm_t(x, other, None, out_dtype=x.dtype,
                                                     interpret_on_cpu=interpret_on_cpu)[0]
    if layer is grouped_kernel_gradient:
        return lambda x, w, bias, other: gemm.gemm_t(x, other, jnp.asarray(SIZES, jnp.int32),
                                                     out_dtype=x.dtype, interpret_on_cpu=interpret_on_cpu)
    assert layer is dense_kernel_gradient_plus_bias, layer
    return lambda x, w, bias, other: (gemm.gemm_t(x, other, None, out_dtype=x.dtype,
                                                  interpret_on_cpu=interpret_on_cpu)[0] + bias)


@pytest.mark.parametrize(
    "layer",
    [bare, bare_grouped, bare_transposed_rhs, dense_kernel_gradient, grouped_kernel_gradient,
     dense_kernel_gradient_plus_bias],
    ids=["bare", "bare-grouped", "bare-transposed-rhs", "dense-kernel-gradient", "grouped-kernel-gradient",
         "dense-kernel-gradient-plus-bias"],
)
def test_direct_product_regions_trace_and_launch_once(layer):
    """Bare products and kernel gradients use shared discovery with full observer isolation in
    `fusion.analyzed`, and cold and warm `algebra.rewritten` traces match the typed route, launch
    and weighed observations of the corresponding direct `gemm.gemm` / `gemm.gemm_t` control under
    identical shapes and forcing."""
    from dew.algebra import fusion
    from dew.nn.kernels import grouped_matmul, tuning

    def observed(fn, *args):
        with generation.routes() as routes, tuning.seen() as launches, grouped_matmul.weighed() as decisions:
            jax.jit(fn).trace(*args)
        return routes, [obs.op for obs in launches], [name for _, name in decisions]

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16),
              jax.ShapeDtypeStruct((512, 256), jnp.bfloat16),
              jax.ShapeDtypeStruct((256,), jnp.bfloat16),
              jax.ShapeDtypeStruct((256, 256), jnp.bfloat16))
    cold_shapes = (jax.ShapeDtypeStruct((256, 640), jnp.bfloat16),
                   jax.ShapeDtypeStruct((640, 256), jnp.bfloat16),
                   jax.ShapeDtypeStruct((256,), jnp.bfloat16),
                   jax.ShapeDtypeStruct((256, 256), jnp.bfloat16))
    traced_jaxpr = jax.make_jaxpr(layer)(*shapes).jaxpr
    index = fusion.Index(traced_jaxpr)
    (region,) = fusion.regions(index)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        assumed = generation.assumption()
        control = _direct_control(layer, interpret_on_cpu=assumed is not None and assumed.interpreted)
        control_routes, _, _ = observed(control, *shapes)
        cold_routes, cold_ops, cold_weighed = observed(control, *cold_shapes)
        assert cold_routes and all(route.choice == "grouped_matmul" and route.kernel == "mosaic"
                                   for route in cold_routes), cold_routes

        with (generation.chosen(gemm_epilogue="fused", gemm_prologue="fused"),
              generation.routes() as leaked, tuning.seen() as analyzed_launches,
              grouped_matmul.weighed() as analyzed_weighed):
            weighed = fusion.analyzed(index, region)
        assert not leaked and not analyzed_launches and not analyzed_weighed, (
            leaked, analyzed_launches, analyzed_weighed)
        assert weighed.launch == control_routes[-1] and weighed.refused is None, weighed
        assert weighed.epilogue is None and weighed.prologue is None, weighed
        assert weighed.fused_seconds is None and weighed.unfused_seconds is None, weighed
        assert not weighed.cheaper and weighed.resident, weighed

        got_routes, got_ops, got_weighed = observed(algebra.rewritten(layer, kernels=True), *cold_shapes)
        assert got_routes == cold_routes, (got_routes, cold_routes)
        assert got_ops == cold_ops, (got_ops, cold_ops)
        assert got_weighed == cold_weighed, (got_weighed, cold_weighed)

        warm_routes, warm_ops, _ = observed(algebra.rewritten(layer, kernels=True), *cold_shapes)
        assert warm_routes == cold_routes, (warm_routes, cold_routes)
        assert warm_ops == cold_ops, (warm_ops, cold_ops)


@lowers("sm90")
@pytest.mark.parametrize(
    "layer",
    [bare_grouped, bare_transposed_rhs, dense_kernel_gradient, dense_kernel_gradient_plus_bias],
    ids=["bare-grouped", "bare-transposed-rhs", "dense-kernel-gradient", "dense-kernel-gradient-plus-bias"],
)
def test_direct_product_regions_compute_as_written(layer):
    """Direct-path bare products and consumer-bearing kernel gradients take the Mosaic route and meet Check 1
    against plain JAX over representative bfloat16 draws with float64 truth."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16),
              jax.ShapeDtypeStruct((512, 256), jnp.bfloat16),
              jax.ShapeDtypeStruct((256,), jnp.bfloat16),
              jax.ShapeDtypeStruct((256, 256), jnp.bfloat16))
    with generation.assumed("sm90", interpreted=interprets()), generation.chosen(grouped_matmul="mosaic"):
        with generation.routes() as found:
            jax.jit(algebra.rewritten(layer, kernels=True)).trace(*shapes)
        assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in found), found
        operands = normal_drawn(5120, (256, 512), (512, 256), (256,), (256, 256), dtype=jnp.bfloat16)
        assert_as_exact(jax.jit(functools.partial(_passed, layer)), jax.jit(layer), operands,
                        f"{layer.__name__} under the pass", seeds=8,
                        truth_fn=lambda *xs: layer(*(a.astype(jnp.float64) for a in xs)))


def test_direct_product_analysis_refusal_and_epilogue_fallback_trace_once():
    """A direct region whose forced kernel refuses reports `Analysis.refused` without raising out of
    `fusion.analyzed`, and a region whose refused epilogue falls back to a bare product matches the typed
    route and launch observations of a direct `gemm.gemm` control."""
    from dew.algebra import fusion
    from dew.nn.kernels import gemm, tuning

    # Forced mosaic on a float64 bare dot triggers `KernelRefused`; `analyzed` records it on `refused`.
    x64 = jax.ShapeDtypeStruct((256, 512), jnp.float64)
    w64 = jax.ShapeDtypeStruct((512, 256), jnp.float64)
    with jax.enable_x64(new_val=True):
        body64 = jax.make_jaxpr(lambda x, w: x @ w)(x64, w64).jaxpr
    index64 = fusion.Index(body64)
    (region64,) = fusion.regions(index64)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        weighed = fusion.analyzed(index64, region64)
        decision = fusion.decided(index64, region64)
    assert weighed.refused is not None and weighed.launch is None, weighed
    assert not decision.taken, decision

    # Epilogue refused -> `_fewer` falls back to bare product -> matches direct `gemm.gemm` control.
    shapes = (jax.ShapeDtypeStruct((256, 768), jnp.bfloat16), jax.ShapeDtypeStruct((768, 256), jnp.bfloat16),
              jax.ShapeDtypeStruct((), jnp.bfloat16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        assumed = generation.assumption()
        interpret = assumed is not None and assumed.interpreted
        with generation.routes() as control_routes, tuning.seen() as control_launches:
            jax.jit(lambda x, w: gemm.gemm(x, w, None, out_dtype=x.dtype,
                                           interpret_on_cpu=interpret)).trace(*shapes[:2])
        with generation.routes() as routes, tuning.seen() as launches:
            jax.jit(algebra.rewritten(scaled_by_an_array, kernels=True)).trace(*shapes)
    assert routes == control_routes, (routes, control_routes)
    assert [obs.op for obs in launches] == [obs.op for obs in control_launches], (launches, control_launches)


def _normalized(x, scale):
    """An RMSNorm's rows of `x`, widened, by their inverse root mean square and `scale`, cast back."""
    wide = x.astype(jnp.promote_types(x.dtype, jnp.float32))
    inverse = jax.lax.rsqrt(jnp.mean(jnp.square(wide), axis=-1, keepdims=True) + 1e-6)
    return (wide * inverse * scale.astype(wide.dtype)).astype(x.dtype)


def normed(x, w):
    """An RMSNorm's rows projected: the normalization the projection's prologue."""
    return _normalized(x, w[:, 0]) @ w


def normed_twice(x, w):
    """One RMSNorm's rows read by two projections (a block's q and k), each its own prologue."""
    rows = _normalized(x, w[:, 0])
    return rows @ w, rows @ w[:, ::-1]


@pytest.mark.parametrize("layer", [normed, normed_twice], ids=lambda layer: layer.__name__)
@lowers("sm90")
def test_a_norms_normalization_runs_in_its_projections_prologue(layer):
    """An RMSNorm's rows projected, under the pass on an H100 whose template a call names: each product's
    prologue is the normalization (the row statistic outside it), which the template runs on each loaded
    tile (its 'gemm_prologue' route the fused kernel's), each projection of one normalized row its own,
    where the pass took the normalized row as a given operand; and the program computes as written,
    gradients too (check 1)."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact, with_gradients

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16))
    products = len(jax.tree.leaves(jax.eval_shape(layer, *shapes)))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        with generation.routes() as found:
            jax.jit(algebra.rewritten(layer, kernels=True)).trace(*shapes)
        fused = [route for route in found if route.choice == "gemm_prologue" and route.kernel == "fused"]
        assert len(fused) == products, [(route.choice, route.kernel) for route in found]

        outputs = jax.eval_shape(layer, *shapes)
        operands = normal_drawn(5096, (256, 512), (512, 256), dtype=jnp.bfloat16)
        cotangents = normal_drawn(5097, *(leaf.shape for leaf in jax.tree.leaves(outputs)),
                                  dtype=jnp.bfloat16)
        # Each projection's own output and gradient, a cotangent of its own: two outputs swapped or one
        # returned twice fail where their sum would not.
        assert_as_exact(jax.jit(with_gradients(functools.partial(_passed, layer))),
                        jax.jit(with_gradients(layer)),
                        lambda seed: (*operands(seed), jax.tree.unflatten(jax.tree.structure(outputs),
                                                                          list(cotangents(seed)))),
                        f"{layer.__name__} under the pass", seeds=8,
                        truth_fn=with_gradients(lambda *x: layer(*(a.astype(jnp.float64) for a in x))))


def normed_from_float32_twice(x, w):
    """A float32 row normalized and cast to bfloat16, read by two projections (a block's q and k): a
    prologue the template refuses (`fused_gemm`'s 'dtype_changes', it would multiply the bfloat16 base in
    float32)."""
    wide = x.astype(jnp.float32)
    inverse = jax.lax.rsqrt(jnp.mean(jnp.square(wide), axis=-1, keepdims=True) + 1e-6)
    rows = (wide * inverse * w[:, 0].astype(jnp.float32)).astype(jnp.bfloat16)
    return rows @ w, rows @ w[:, ::-1]


def test_a_projection_whose_forced_prologue_refuses_is_fused_without_it():
    """A float32 row normalized to bfloat16 and read by two projections, on an H100 whose call names the
    template and its prologue: the prologue's stage refuses before the analysis reaches the launch, so the
    launch is undecided and each region is weighed again without its prologue, its product the template's
    (the region dropped when only a launch reached and found XLA's rules it out, train 965's F2)."""
    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.float32), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gemm_prologue="fused"), \
            generation.routes() as found:
        jax.jit(algebra.rewritten(normed_from_float32_twice, kernels=True)).trace(*shapes)
    assert {route.kernel for route in found if route.choice == "grouped_matmul"} == {"mosaic"}, [
        (route.choice, route.kernel) for route in found]


def test_a_prologue_the_template_refuses_leaves_the_rows_computed_once():
    """A float32 row normalized to bfloat16 and read by two projections, under the pass on an H100 whose
    template a call names: the template refuses the prologue, so each region is weighed without it, each
    projection's call reading the normalized bfloat16 rows the program computes once, never the float32 row
    it would normalize again inside (train 961's F4); no prologue route is taken."""
    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.float32), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), generation.routes() as found:
        traced = jax.jit(algebra.rewritten(normed_from_float32_twice, kernels=True)).trace(*shapes)
    assert not [route for route in found if route.choice == "gemm_prologue"], [
        (route.choice, route.kernel) for route in found]
    program = traced.jaxpr.jaxpr
    projections = [equation for equation in program.eqns if set(equation.outvars) & set(program.outvars)]
    rows = [var.aval.dtype for equation in projections for var in equation.invars
            if isinstance(var, jax.extend.core.Var) and var.aval.shape == (256, 512)]
    assert len(projections) == 2 and rows == [jnp.bfloat16, jnp.bfloat16], rows


def scaled_by_an_array(x, w, scale):
    """A projection times a scalar array: an epilogue capturing an array that follows no launch axis tile by
    tile, which the template refuses (`fused_gemm`'s 'value_off_axes')."""
    return (x @ w) * scale


def test_a_product_whose_epilogue_the_template_refuses_is_fused_without_it():
    """A projection times a scalar array, on an H100 whose call names the template: the template refuses the
    epilogue, so the region is weighed again without it, its product the template's launch and the multiply
    after it as the program wrote it, outside the written region (row 8996: the region refused, its product
    stayed a plain dot)."""
    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16),
              jax.ShapeDtypeStruct((), jnp.bfloat16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), generation.routes() as found:
        traced = jax.jit(algebra.rewritten(scaled_by_an_array, kernels=True)).trace(*shapes)
    assert {route.kernel for route in found if route.choice == "grouped_matmul"} == {"mosaic"}, [
        (route.choice, route.kernel) for route in found]
    program = traced.jaxpr.jaxpr
    (last,) = (equation for equation in program.eqns if set(equation.outvars) & set(program.outvars))
    assert last.primitive is jax.lax.mul_p


def four_float32_terms(x, w, a, b, c, d):
    """A projection whose consumers read four float32 arrays of its product's shape: on an A100 its epilogue's
    side tiles derive the launch at one program a multiprocessor, where the product alone takes two
    (FS-HOOKED-RES)."""
    return ((x @ w).astype(jnp.float32) * a + b * c + d).astype(jnp.bfloat16)


def one_float32_term(x, w, a):
    """A projection plus one float32 array of its product's shape, which keeps the launch's programs."""
    return ((x @ w).astype(jnp.float32) + a).astype(jnp.bfloat16)


def test_a_neighbour_costing_the_launch_a_program_stays_outside_it():
    """A neighbour joins the kernel where the kernel with it keeps its residency (KERNEL-TEMPLATES-13, row
    9032). On an A100 whose template a call names: a projection whose consumers read four float32 arrays of
    its product's shape is not fused, though its price favours it, its product the template's launch at the
    programs a multiprocessor the product alone takes and its consumers XLA's after it; one float32 array,
    which keeps the launch's programs, is its epilogue."""
    from dew.nn.kernels import tuning

    x, w = jax.ShapeDtypeStruct((2048, 2560), jnp.bfloat16), jax.ShapeDtypeStruct((2560, 9216), jnp.bfloat16)
    term = jax.ShapeDtypeStruct((2048, 9216), jnp.float32)
    with generation.assumed("sm80"), generation.chosen(grouped_matmul="mosaic"):
        with tuning.seen() as alone:
            jax.jit(algebra.rewritten(lambda x, w: x @ w, kernels=True)).trace(x, w)
        with generation.routes() as found, tuning.seen() as four:
            terms = (term,) * 4
            traced = jax.jit(algebra.rewritten(four_float32_terms, kernels=True)).trace(x, w, *terms)
        fused = [route for route in found if route.choice == "gemm_epilogue" and route.kernel == "fused"]
        assert not fused, [(route.choice, route.kernel) for route in found]
        programs = [observed.config.programs for observed in four]
        assert programs and programs == [observed.config.programs for observed in alone], (four, alone)
        program = traced.jaxpr.jaxpr
        (last,) = (equation for equation in program.eqns if set(equation.outvars) & set(program.outvars))
        assert last.primitive is jax.lax.convert_element_type_p, last.primitive
        with generation.routes() as found:
            jax.jit(algebra.rewritten(one_float32_term, kernels=True)).trace(x, w, term)
        assert any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found), [
            (route.choice, route.kernel) for route in found]


@pytest.mark.parametrize(("function", "target", "fuses"),
                         [(jnp.exp2, "sm90", True), (jnp.sin, "sm90", False), (jnp.exp, "sm100", True),
                          (jnp.exp, "sm120", True)],
                         ids=["exp2-sm90", "sin-sm90", "exp-sm100", "exp-sm120"])
def test_a_consumer_its_launch_prices_no_work_of_is_never_fused_for_free(function, target, fuses):
    """A projection's consumer is fused where its price says fused wins and its launch carries no more work
    no rule prices than XLA's fusion of it. On a GPU whose template a call names: an exp2 after the product,
    one MUFU either way, is its epilogue on an H100; a sine, which the launch compiles in an accurate form no
    count prices (`emission.ACCURATE_FORMS`) where XLA's fusion is counted one MUFU an element, stays XLA's
    after it, where the fused arm took it for no time (train 1165's F2); an exp on a B200 or an RTX 50, whose
    accurate form's integer operations run at a rate their facts leave unread, is its epilogue, where those
    counted as unpriced kept every exp, SiLU and GELU off the launch (row 11806). Shapes only."""
    x, w = jax.ShapeDtypeStruct((8192, 1024), jnp.bfloat16), jax.ShapeDtypeStruct((1024, 4096), jnp.bfloat16)

    def projected(x, w):
        return function((x @ w).astype(jnp.float32)).astype(jnp.bfloat16)

    with generation.assumed(target), generation.chosen(grouped_matmul="mosaic"), generation.routes() as found:
        jax.jit(algebra.rewritten(projected, kernels=True)).trace(x, w)
    fused = any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found)
    assert fused == fuses, [(route.choice, route.kernel) for route in found]


def normed_and_terms(x, scale, w, *terms):
    """An RMS norm feeding a bf16 projection (the norm the product's prologue, as a measured cell times it)
    whose consumers add float32 arrays of its product's shape (`terms`)."""
    wide = x.astype(jnp.float32)
    inverse = jax.lax.rsqrt(jnp.mean(wide * wide, axis=-1, keepdims=True) + 1e-6)
    out = jnp.dot((wide * inverse * scale).astype(x.dtype), w, preferred_element_type=jnp.float32)
    return sum(terms, out).astype(jnp.bfloat16)


def test_a_neighbour_costing_a_selected_launch_a_program_stays_outside_it():
    """KERNEL-TEMPLATES-13 (row 9032) where the selector, no call, takes the template: on an A100, the normed
    q/k/v projection of Qwen3.5-0.8B (its prologue's cell measured the template faster, the product unnormed
    XLA's dot) whose consumers read four float32 arrays of its product's shape is not fused, its launch at one
    program a multiprocessor where the template's launch of the product alone takes two; with one array,
    which keeps its programs, it is."""
    x, scale = jax.ShapeDtypeStruct((12288, 1024), jnp.bfloat16), jax.ShapeDtypeStruct((1024,), jnp.float32)
    w = jax.ShapeDtypeStruct((1024, 5120), jnp.bfloat16)
    term = jax.ShapeDtypeStruct((12288, 5120), jnp.float32)
    with generation.assumed("sm80"):
        for terms, fuses in (((term,) * 4, False), ((term,), True)):
            with generation.routes() as found:
                jax.jit(algebra.rewritten(normed_and_terms, kernels=True)).trace(x, scale, w, *terms)
            fused = any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found)
            assert fused == fuses, (len(terms), [(route.choice, route.kernel) for route in found])


def named_gate(x, w, up):
    """A gate projection named for remat (`checkpoint_name`, as Dew's models name gate_proj) and its SwiGLU
    with `up` after it, the activation written entry by entry (`jax.nn.silu`'s own derivative rule is a call
    no epilogue enters)."""
    from jax.ad_checkpoint import checkpoint_name

    gate = checkpoint_name(x @ w, "gate_proj")
    return gate * jax.lax.logistic(gate) * up


@lowers("sm90")
def test_a_named_products_consumers_are_its_epilogue_its_name_the_launchs_residual():
    """A product named for remat, its SwiGLU after the name, under the pass on an H100 whose template a call
    names: the SwiGLU is the product's epilogue (its 'gemm_epilogue' route the fused kernel's), where the
    name ended the region; the name is the launch's own, on a value the fused call hands out (its residual,
    `fused_gemm._named`), no product of XLA's left to name; the program computes as written, gradients too
    (check 1)."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact, with_gradients

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16),
              jax.ShapeDtypeStruct((256, 256), jnp.bfloat16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        with generation.routes() as found:
            traced = jax.jit(algebra.rewritten(named_gate, kernels=True)).trace(*shapes)
        assert any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found), [
            (route.choice, route.kernel) for route in found]
        assert not [equation for equation in traced.jaxpr.jaxpr.eqns
                    if equation.primitive is jax.lax.dot_general_p]
        operands = normal_drawn(5098, (256, 512), (512, 256), (256, 256), dtype=jnp.bfloat16)
        cotangent = normal_drawn(5099, (256, 256), dtype=jnp.bfloat16)
        assert_as_exact(jax.jit(with_gradients(functools.partial(_passed, named_gate))),
                        jax.jit(with_gradients(named_gate)),
                        lambda seed: (*operands(seed), *cotangent(seed)), "a named gate under the pass",
                        seeds=8,
                        truth_fn=with_gradients(lambda *x: named_gate(*(a.astype(jnp.float64) for a in x))))


def gated_mlp_product(x, w, up):
    """A gated MLP's gate projection, named for remat (`gate_proj`), and its SwiGLU with `up` as a model takes
    it (`activations.gated_product`: one marked region, `derivatives.Activation`, whose body is SwiGLU's
    Pallas kernel where an H100's selector chooses it)."""
    from jax.ad_checkpoint import checkpoint_name

    from dew.nn import activations

    return activations.gated_product("swiglu")(checkpoint_name(x @ w, "gate_proj"), up)


@lowers("sm90")
def test_a_models_gated_product_is_its_gate_projections_epilogue():
    """A model's SwiGLU (`gated_product`, its region marked `Activation`, its body SwiGLU's Pallas kernel on
    an H100) after its named gate projection, under the pass on an H100 whose template a call names: the
    region is the product's epilogue (its 'gemm_epilogue' route the fused kernel's), replayed as the
    activation's arithmetic on the tile (`activations.gated_hook`), no region of it or dot left in the
    program; the program computes as written, gradients too (check 1 against float64)."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact, with_gradients

    from dew.nn import derivatives

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16),
              jax.ShapeDtypeStruct((256, 256), jnp.bfloat16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        with generation.routes() as found:
            traced = jax.jit(algebra.rewritten(gated_mlp_product, kernels=True)).trace(*shapes)
        assert any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found), [
            (route.choice, route.kernel) for route in found]
        left = [equation for equation in traced.jaxpr.jaxpr.eqns
                if equation.primitive is jax.lax.dot_general_p
                or isinstance(equation.params.get("kind"), derivatives.Activation)]
        assert not left, left
    operands = normal_drawn(5101, (256, 512), (512, 256), (256, 256), dtype=jnp.bfloat16)
    cotangent = normal_drawn(5102, (256, 256), dtype=jnp.bfloat16)

    def wide(x, w, up):
        return jax.nn.silu(x.astype(jnp.float64) @ w.astype(jnp.float64)) * up.astype(jnp.float64)

    # Run as the H100's routes on this CPU: their kernels interpreted where it places them.
    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        assert_as_exact(jax.jit(with_gradients(functools.partial(_passed, gated_mlp_product))),
                        jax.jit(with_gradients(gated_mlp_product)),
                        lambda seed: (*operands(seed), *cotangent(seed)),
                        "a model's gated product under the pass", seeds=8, truth_fn=with_gradients(wide))


def gated_projection(gate, up, down):
    from dew.nn import activations

    return activations.gated_product("swiglu")(gate, up) @ down


@lowers("sm90")
def test_a_gated_activation_can_feed_the_next_products_prologue():
    from contract_support import normal_drawn
    from reference_error import assert_as_exact, with_gradients

    dims = ((256, 512), (256, 512), (512, 256))
    operands = normal_drawn(3422, *dims, (256, 256), dtype=jnp.bfloat16)
    shapes = tuple(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in dims)
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gemm_prologue="fused"),
          generation.routes() as routes):
        jax.jit(algebra.rewritten(gated_projection, kernels=True)).trace(*shapes)
    assert any(route.choice == "gemm_prologue" and route.kernel == "fused" for route in routes)

    def truth(gate, up, down):
        gate, up, down = (part.astype(jnp.float64) for part in (gate, up, down))
        return (jax.nn.silu(gate) * up) @ down

    def directional(call):
        def run(*values):
            return jax.jvp(call, values[:3], values[3:])
        return jax.jit(run)

    with (generation.assumed("sm90", interpreted=True),
          generation.chosen(grouped_matmul="mosaic", gemm_prologue="fused")):
        fused = functools.partial(_passed, gated_projection)
        assert_as_exact(jax.jit(with_gradients(fused)), jax.jit(with_gradients(gated_projection)), operands,
                        "gated product before a projection", seeds=8, truth_fn=with_gradients(truth))
        assert_as_exact(directional(fused), directional(gated_projection),
                        normal_drawn(3423, *dims, *dims, dtype=jnp.bfloat16), "gated projection tile JVP",
                        seeds=8, truth_fn=directional(truth))
        gate, up, down = (jnp.ones(shape, jnp.bfloat16) for shape in dims)

        def loss(value):
            return fused(gate.at[0, 0].set(value), up, down)[0, 0].astype(jnp.float32)

        assert jnp.isfinite(jax.jit(jax.grad(jax.grad(loss)))(jnp.bfloat16(-100)))


def test_a_gated_product_of_no_product_stays_its_region():
    """A model's SwiGLU (`gated_product`) over projections the program takes as inputs, no product before it:
    the pass leaves its region whole (`derivatives.Activation`, its body the route its dispatcher chose on an
    H100), the activation fused into no launch, and the program computes it bit for bit as written."""
    from dew.nn import activations, derivatives

    product = activations.gated_product("swiglu")
    gate, up = (np.random.default_rng(seed).standard_normal((256, 256)).astype(jnp.bfloat16)
                for seed in (1, 2))
    with generation.assumed("sm90"):
        traced = jax.jit(algebra.rewritten(product, kernels=True)).trace(gate, up)
        assert [equation for equation in traced.jaxpr.jaxpr.eqns
                if isinstance(equation.params.get("kind"), derivatives.Activation)]
    assert_equal(ran(functools.partial(_passed, product), "a SwiGLU under the pass", gate, up),
                 ran(product, "a SwiGLU as written", gate, up))


def named_rows(x, w):
    """An exp2 of rows named for remat before it, then their product: a name on a prologue's value."""
    from jax.ad_checkpoint import checkpoint_name

    return jnp.exp2(checkpoint_name(x, "rows")) @ w


def test_a_parts_prepare_holds_a_prologues_custom_derivative_by_its_name(tmp_path, monkeypatch):
    """In a GPU tier part's prepare (its node an H100), the norm-in-prologue cell's arms are held with the
    launches they took, each launch's prologue the normalization's custom derivative: held by its module and
    qualified name (`truths_ahead.HeldName`, which its run never calls), where pickling it refused the store
    and left the file unprepared (row 12657). Every site's held record reads back."""
    import pickle

    import tier_wire
    from generation_support import TOPOLOGY, node_target, node_topology
    from truths_ahead import HELD, prepared

    monkeypatch.setenv(TOPOLOGY, str(node_topology(tmp_path / "topology.bin", gpu="sm90")))
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with prepared(tmp_path / "store", stamp="a", target=node_target()):
        test_a_norms_normalization_runs_in_its_projections_prologue(normed)
    records = [path.read_bytes() for path in (tmp_path / "store").rglob(HELD)]
    assert records and any(b"HeldName" in record for record in records)
    for record in records:
        pickle.loads(record)


@pytest.mark.compiles_at_run(reason="a template's certification compiles its configs as the call traces, "
                                   "no check-1 site")
def test_a_name_on_a_products_rows_stays_outside_its_prologue():
    """A remat name on the value a product's prologue reads (`named_rows`) bounds the prologue, which still
    fuses the exp2 after it on an H100 whose template a call names: a producer's stage runs no name (a name
    pulled into it was refused there, and the exp2's operand formed whole). Its launch is certified as an
    H100's start certifies it, against a compile-only one, and a config is taken. (An accurate sine, whose
    form no count prices, is no free fused work, `test_a_consumer_its_launch_prices_no_work_of_is_never_
    fused_for_free`; a frame its range reduction keeps refuses no config, test_kernel_spills, row 9649.)"""
    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16))
    [device] = generation.compile_only_gpus("sm90")
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), \
            report.certifying(device), generation.routes() as found:
        traced = jax.jit(algebra.rewritten(named_rows, kernels=True)).trace(*shapes)
    assert any(route.choice == "gemm_prologue" and route.kernel == "fused" for route in found), [
        (route.choice, route.kernel) for route in found]
    assert not [equation for equation in traced.jaxpr.jaxpr.eqns if equation.primitive is jax.lax.exp2_p]


@pytest.mark.mesh(devices=2)
def test_a_product_mapped_per_shard_runs_the_template_and_computes_as_written():
    """A projection, its bias and a scale (`biased`) mapped per shard (`jax.shard_map` over rows split two
    ways, each device's program its own rows' product, as `dew.nn.sharding.on_shards` maps a layer) under
    the pass on an H100 whose template a call names: the map's body is rewritten in the map's own context,
    so its product runs the template's launch per shard (row 6578: an opaque body ran XLA's dot), and the
    program computes as written, as every program under the pass does (`assert_equal`)."""
    from jax.sharding import Mesh, PartitionSpec

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",))
    rows, whole = PartitionSpec("data"), PartitionSpec()
    mapped = jax.shard_map(biased, mesh=mesh, in_specs=(rows, whole, whole, rows), out_specs=rows)
    operands = draw()
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        with generation.routes() as found:
            jax.jit(algebra.rewritten(mapped, kernels=True)).trace(*operands)
        assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in found)
        assert_equal(under_the_pass(mapped, *operands), as_written(mapped, *operands))


def test_a_starts_forward_nothing_reads_is_never_written_as_a_kernel():
    """A start-like program (row 6783): a region that makes a parameter and computes a grouped product from
    it, as a flax init's block makes its parameters inside its forward (here a checkpointed one), the
    product's result read by nothing. Through `dew.jit` on an H100 whose template a call names, no route is
    taken and no launch traced for it, so nothing of it is certified or built; the same program reading the
    product runs the template's launch."""
    import dew
    from dew.nn.kernels import tuning

    def start(read: bool):
        def program(x, w, bias, other):
            def block(x, w):
                made = w * 2
                return made, grouped(x, made, bias, other)

            made, out = jax.checkpoint(block)(x, w)
            return (made, out) if read else made
        return program

    operands = draw()
    taken = []
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        for read in (True, False):
            with generation.routes() as found, tuning.seen() as launches:
                dew.jit(start(read)).trace(*operands)
            took = any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in found)
            taken.append((took, len(launches)))
    (read, launched), (unread, unlaunched) = taken
    assert read and launched
    assert not unread and not unlaunched


def test_a_steps_relowering_writes_the_program_its_first_lowering_wrote():
    """A step lowered again in one process (a planner's candidate, a relowering after a launch spilled: each
    lowering's records fresh) writes its regions from the traces its first lowering made (`fusion._traced`):
    the program the first wrote, reporting the routes it did and the launches it did, each by its launch's
    type beside the config it took (`tuning.seen`, whose launches and configs pair one to one: a tuner's
    and a test's reads, row 6572); and one lowered under other state a trace reads (a context variable of
    Dew's set, attention's forward mode), whose regions are traced again, takes those routes and launches
    too. The facts its replayed traces read are the next test's (`generation.recording`)."""
    import dew
    from dew.algebra import program
    from dew.nn.attention import forward_mode_attention
    from dew.nn.kernels import tuning

    operands = draw()
    step = dew.jit(chained)
    lowerings = []
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        for state in (contextlib.nullcontext(), contextlib.nullcontext(), forward_mode_attention()):
            with state, generation.routes() as found, tuning.seen() as launches:
                made = step.trace(*operands)
            # Each launch by its op's type and the config it took (`tuning.Observed`).
            assert [observed.op for observed in launches] == [observed.arguments.op for observed in launches]
            took = [(type(observed.op).__name__, observed.config) for observed in launches]
            lowerings.append((program.structure(made.jaxpr.jaxpr),
                              [(route.choice, route.kernel) for route in found], took))
    cold, warm, other = lowerings
    assert ("grouped_matmul", "mosaic") in cold[1] and cold[2], cold
    assert warm == cold
    # Its regions traced again under the other state, which their program records (a forward-mode trace's
    # own marks): the routes and the launches it took are the first's.
    assert other[1:] == cold[1:]


def test_a_written_region_records_the_facts_its_trace_read_wherever_it_is_written():
    """A step lowered twice in one process (`dew.jit`), each within a recording (`_facts.recording`): the
    second writes its regions from the traces the first made (`fusion._traced`), and its recording holds the
    facts their traces read (the fused products' launches' legality, `report.refused`), as the first's did,
    where a held region dropped them and a trace kept under the second recording could not tell when they
    no longer held (row 6708)."""
    import dew

    operands = draw()
    step = dew.jit(chained)
    recorded = []
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        for _ in range(2):
            with _facts.recording() as reads:
                step.trace(*operands)
            recorded.append(reads)
    cold, warm = recorded
    assert cold and set(warm) >= set(cold), (cold, warm)


def attended(query, key, value):
    """Attention written by hand, its scores in fp32: a region recognition weighs (`recognize`)."""
    scores = jnp.einsum("bqhd,bkhd->bhqk", query, key) * 0.125
    weights = jax.nn.softmax(scores.astype(jnp.float32), -1).astype(query.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, value)


@pytest.mark.parametrize("case", ["declined products", "attention by hand"])
def test_a_declined_region_records_the_facts_its_probes_read_wherever_it_is_weighed(case):
    """A step lowered twice in one process on an H100 (`dew.jit`), each within a recording, whose regions
    the pass weighs and declines (its products XLA's where no call names the template; attention written by
    hand, which recognition weighs and leaves): the second reads its decisions from those the first held
    (`_cache.holding`), and its recording holds the facts their probes read (a launch's legality,
    `report.refusals_of`; FlashAttention's lowering and the device a call is placed on) as the first's did,
    and so does one around it (row 7167: a declined region's held decision dropped them, so a warm
    lowering's recording could not tell when they no longer held)."""
    import dew

    rng = np.random.default_rng(0)
    function, operands = ((chained, draw()) if case == "declined products" else
                          (attended, tuple(rng.normal(size=(1, 256, 2, 64)).astype(jnp.bfloat16)
                                           for _ in range(3))))
    step = dew.jit(function)
    with generation.assumed("sm90"):
        with _facts.recording() as cold:
            step.trace(*operands)
        with _facts.recording() as outer, _facts.recording() as warm:
            step.trace(*operands)
    assert cold and set(warm) >= set(cold) and set(outer) >= set(cold), (cold, warm)


def test_provisional_fact_reads_reach_enclosing_records_only_when_replayed():
    with _facts.recording() as outer:
        with _facts.recording(alone=True) as provisional, _facts.recording() as inner:
            answer = report.refusals_of("a launch in a provisional price")
        assert not outer and inner.keys() == provisional.keys()
        assert [read[1] for read in provisional.values()] == [answer]
        _facts.replay(provisional)
    assert outer.keys() == inner.keys()
    assert [read[1] for read in outer.values()] == [answer]


def _price_process(directory):
    """A fresh process exercises the same projection and slot geometry against the same disk store."""
    import logging

    from kernel_compile import _device

    from dew.algebra import fusion
    from dew.nn.kernels import options, tuning

    def projection(x, w):
        acc = jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        return acc.astype(jnp.bfloat16)

    tensors = tuple(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in ((8192, 768), (768, 3072)))
    index = fusion.Index(jax.make_jaxpr(projection)(*tensors))
    (region,) = fusion.regions(index)
    device = _device("sm90").devices.flat[0]
    logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s", stream=sys.stdout)
    logging.getLogger("dew.algebra.fusion_prices").setLevel(logging.DEBUG)
    with (generation.assumed(generation.gpu_target("NVIDIA GH200")), report.certifying(device),
          tuning.verdicts_kept_in(directory)):
        stated = options.price_context()
        assert stated is not None
        unknown = contextvars.ContextVar("not_a_selector_setting")
        token = unknown.set(1)
        try:
            assert options.price_context() is None
        finally:
            unknown.reset(token)
        with _facts.recording() as reads:
            selected = fusion.decided(index, region)
        with generation.chosen(grouped_matmul="xla"):
            declined = fusion.decided(index, region)
        assert selected.taken and reads and not declined.taken
        facts = sorted((key, answer) for key, (_, answer) in reads.items())
        print("PRICE PROCESS", repr((stated, selected, declined, facts)))


def _fresh_prices(directory):
    script = ("import os, runpy, sys; sys.path.insert(0, os.path.dirname(sys.argv[1])); "
              "runpy.run_path(sys.argv[1])['_price_process'](sys.argv[2])")
    out = subprocess.check_output((sys.executable, "-c", script, __file__, str(directory)), text=True)
    hits = out.count("dew.algebra.fusion_prices read a sealed fusion price")
    return hits, next(line for line in out.splitlines() if line.startswith("PRICE PROCESS "))


def test_fresh_processes_read_sealed_prices_and_repair_missing_or_rekeyed_entries(tmp_path):
    hits, cold = _fresh_prices(tmp_path)
    assert hits == 0
    assert _fresh_prices(tmp_path) == (2, cold)

    path = tmp_path / "certified sm90.json"
    stored = json.loads(path.read_text())
    normal, forced = (entry for entry in stored["data"] if "priced" in entry)
    valid = normal.pop("choice")
    path.write_text(json.dumps(stored))
    assert _fresh_prices(tmp_path) == (1, cold)

    # Both choices are well typed, but the XLA route's envelope belongs to another lookup key.
    normal["choice"] = forced["choice"]
    path.write_text(json.dumps(stored))
    assert _fresh_prices(tmp_path) == (1, cold)
    restored = json.loads(path.read_text())
    repaired = next(entry for entry in restored["data"] if entry.get("priced") == normal["priced"])
    assert repaired["choice"] == valid


def test_a_fresh_process_still_selects_when_the_choice_store_cannot_be_written(tmp_path):
    # Use a genuine lock open failure, even under a user that can bypass file mode bits.
    (tmp_path / "certified sm90.json.lock").mkdir()
    hits, _ = _fresh_prices(tmp_path)
    assert hits == 0 and not (tmp_path / "certified sm90.json").exists()


def test_a_failed_store_read_does_not_let_a_new_price_replace_the_file(tmp_path):
    # A self-link gives ELOOP even to a user who can replace the directory entry.
    path = tmp_path / "certified sm90.json"
    path.symlink_to(path.name)
    hits, _ = _fresh_prices(tmp_path)
    assert hits == 0 and path.is_symlink()


_FRESH_LATE_IMPORT_PRICE = """
import json, logging, pathlib, sys
import jax, jax.numpy as jnp
from jax._src import config as jax_config
from dew import algebra
from dew.nn.kernels import generation, options
from dew.nn.kernels.templates import report

def projection(x, w):
    acc = jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    return acc.astype(jnp.bfloat16)

def ops(closed):
    return [equation.primitive.name for equation in closed.jaxpr.eqns]

def stored_prices(directory):
    return [entry for path in pathlib.Path(directory).rglob("*.json")
            for entry in json.loads(path.read_text()).get("data", []) if "priced" in entry]

cache_dir, stale_dir, mid_dir = sys.argv[1], sys.argv[2], sys.argv[3]
cold_modules = ("tokamax", "dew.nn.kernels.tuning")
cold_start = all(name not in sys.modules for name in cold_modules)
device = generation.compile_only_gpus("sm90", count=1)[0]
tensors = tuple(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in ((8192, 768), (768, 3072)))
closed = jax.make_jaxpr(projection)(*tensors)

messages = []
class _Capture(logging.Handler):
    def emit(self, record):
        messages.append(record.getMessage())

logger = logging.getLogger("dew.algebra.fusion_prices")
logger.setLevel(logging.DEBUG)
logger.addHandler(_Capture())

target = generation.gpu_target("NVIDIA GH200")
with generation.assumed(target, interpreted=True), report.certifying(device):
    stale_trace = options.trace_context()
    before_price = options.price_context(_trace=stale_trace)
    before_names = len(jax_config.trace_context_names())
    cold_before_rewrite = all(name not in sys.modules for name in cold_modules)
    rewritten = algebra.rewritten_program(closed)
    after_names = len(jax_config.trace_context_names())
    hits = sum("read a sealed fusion price" in text for text in messages)
    stale_declined = options.price_context(_trace=stale_trace) is None
    from dew.algebra import derive, fusion, fusion_prices
    from dew.nn.kernels import tuning
    with tuning.verdicts_kept_in(stale_dir):
        stale_rewritten = fusion.fused_program(closed.jaxpr, _base=(derive.context(), stale_trace))
    mid_taken = mid_key_valid = mid_grew = None
    if mid_dir:
        index = fusion.Index(closed.jaxpr)
        (region,) = fusion.regions(index)
        identity = index.structure(region.inputs, region.replayed, region.outputs)
        fresh_context = fusion.choice_context()
        mid_key_valid = fusion_prices._key(index, region, identity, fresh_context, target) is not None
        before_mid = len(jax_config.trace_context_names())
        def choose_and_register():
            decision = fusion._takes(index, region)
            jax_config.bool_state(
                "dew_test_late_choose_flag", False, "late state", include_in_trace_context=True)
            return decision
        with tuning.verdicts_kept_in(mid_dir):
            mid_decision = fusion_prices.priced(
                index, region, identity, fresh_context, choose_and_register)
        mid_taken = mid_decision.taken
        mid_grew = len(jax_config.trace_context_names()) > before_mid

print(json.dumps({
    "cold_start": cold_start,
    "cold_before_rewrite": cold_before_rewrite,
    "grew": after_names > before_names,
    "before_price": before_price is not None,
    "stale_declined": stale_declined,
    "fused": ops(rewritten) != ops(closed),
    "ops": ops(rewritten),
    "stale_ops": [equation.primitive.name for equation in stale_rewritten.eqns],
    "stored": len(stored_prices(cache_dir)),
    "stale_stored": len(stored_prices(stale_dir)),
    "mid_taken": mid_taken,
    "mid_key_valid": mid_key_valid,
    "mid_grew": mid_grew,
    "mid_stored": len(stored_prices(mid_dir)) if mid_dir else 0,
    "hits": hits,
}))
"""


def test_fresh_import_declines_stale_price_context_and_reuses_sealed_price(tmp_path):
    from process_support import fresh

    cache_dir, stale_dir, mid_dir = tmp_path / "cache", tmp_path / "stale", tmp_path / "mid"
    for path in (cache_dir, stale_dir, mid_dir):
        path.mkdir()

    first = fresh(_FRESH_LATE_IMPORT_PRICE, str(cache_dir), str(stale_dir), str(mid_dir),
                  cache_dir=cache_dir, platforms="cpu")
    assert (first["cold_start"] and first["cold_before_rewrite"] and first["grew"]
            and first["before_price"] and first["stale_declined"]), first
    assert first["fused"] and first["stale_ops"] == first["ops"], first
    assert first["stored"] == 1 and first["stale_stored"] == 0 and first["hits"] == 0, first
    assert (first["mid_key_valid"] and first["mid_grew"] and first["mid_taken"]
            and first["mid_stored"] == 0), first
    second = fresh(_FRESH_LATE_IMPORT_PRICE, str(cache_dir), str(stale_dir), "",
                   cache_dir=cache_dir, platforms="cpu")
    assert second["cold_start"] and second["cold_before_rewrite"] and second["grew"], second
    assert second["stale_declined"] and second["ops"] == first["ops"], second
    assert second["stale_ops"] == first["ops"], second
    assert second["stored"] == 1 and second["stale_stored"] == 0 and second["hits"] == 1, second


def test_a_fit_shares_typed_analysis_but_reconsiders_each_rungs_routes():
    from dew.algebra import fusion, terms

    def projection(x, weight):
        return jax.lax.dot_general(x, weight, (((1,), (0,)), ((), ())),
                                   preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    args = tuple(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in ((8192, 768), (768, 3072)))
    body = jax.make_jaxpr(projection)(*args)
    second_rung = body.replace(jaxpr=body.jaxpr)
    known = terms.body_key(body)
    assert known is not None

    def lower(traced, route):
        index = fusion.Index(traced)
        found = fusion.regions(index)
        (region,) = found
        with generation.chosen(grouped_matmul=route):
            taken = fusion.decided(index, region).taken
        return taken, found, fusion.proven_ranges(traced)

    with generation.assumed("sm90"):
        with fusion.fit_analysis():
            assert terms.body_key(body) is terms.body_key(second_rung) is known
            first, regions, ranges = lower(body, "mosaic")
            declined, again, proofs = lower(second_rung, "xla")
            assert first and not declined and again is regions and proofs is ranges
            other = jax.make_jaxpr(lambda x, w: projection(x, w))(*args)
            (region,) = fusion.regions(fusion.Index(other))
            assert region.outputs == tuple(other.outvars) and region.outputs != regions[0].outputs

            transient = body.jaxpr.replace()
            gone = weakref.ref(transient)
            fusion.regions(fusion.Index(transient))
            del transient
            assert gone() is None
        with fusion.fit_analysis():
            assert fusion.regions(fusion.Index(body)) is not regions


def test_a_fit_does_not_reuse_an_unsized_region_key_for_a_sized_one():
    from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

    from dew.algebra import fusion, terms

    mesh = AbstractMesh((2,), ("rows",), (AxisType.Explicit,))
    placement = NamedSharding(mesh, PartitionSpec("rows"))
    x = jax.ShapeDtypeStruct((8, 4), jnp.float32, sharding=placement)
    w = jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec()))
    with jax.sharding.use_abstract_mesh(mesh), fusion.fit_analysis():
        index = fusion.Index(jax.make_jaxpr(jnp.matmul)(x, w))
        (region,) = fusion.regions(index)
        values = region.inputs, region.replayed, region.outputs
        with terms.unsized():
            layout = index.structure(*values)
        assert index.structure(*values) != layout


def _template_routes(trace) -> list:
    """The grouped matmul's routes `trace()` reports that run the template."""
    with generation.routes() as found:
        trace()
    return [route for route in found if route.choice == "grouped_matmul" and route.kernel == "mosaic"]


@pytest.mark.parametrize("order", ["float16 by bfloat16", "bfloat16 by float16"])
def test_a_product_of_two_16_bit_formats_is_jaxs_own_through_dew_jit(order):
    """A product of a float16 and a bfloat16 matrix, no preferred type stated, in either order: through
    `dew.jit` (the algebra's pass, which prices it) its value is `512 2^-8 2^16 = 2^17` exactly, every product
    and partial sum a power of two; under the pass on an H100 whose template a call names, it is no launch of
    the template, which casts its right operand to its left's dtype (a bfloat16 `2^16` an infinite float16:
    base review 7754e5fde F1), but JAX's own product, which multiplies each as it is. Pricing it, NumPy's
    promotion of the pair raised (base review 0b8b7ed98 F1)."""
    import dew

    small, large = np.full((256, 512), 2.0 ** -8, np.float16), np.full((512, 256), 2.0 ** 16, jnp.bfloat16)
    left, right = (small, large) if order == "float16 by bfloat16" else (large.T, small.T)

    def product(left, right):
        return jax.lax.dot_general(left, right, (((1,), (0,)), ((), ())))

    made = jax.eval_shape(product, left, right)
    value = np.asarray(ran(dew.jit(product), f"a mixed product through dew.jit, {order}", left, right),
                       np.float64)
    assert (value.shape, value.min(), value.max()) == (made.shape, 2.0 ** 17, 2.0 ** 17)
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          generation.routes() as passed):
        jax.jit(algebra.rewritten(product, kernels=True)).trace(left, right)
    assert not any(route.choice == "grouped_matmul" for route in passed)


@pytest.mark.gpu(reason="a mixed product through dew.jit, Mosaic's template named, on an H100")
@pytest.mark.parametrize("order", ["float16 by bfloat16", "bfloat16 by float16"])
def test_a_product_of_two_16_bit_formats_through_dew_jit_naming_mosaic_holds_check_1(order):
    """A product of a float16 and a bfloat16 matrix in either order, through `dew.jit` on an H100 whose
    grouped products' template a call names (Mosaic's): no launch of the template (its route unreported),
    and its value on par with JAX's own product from float64 (check 1), drawn over the formats' range (base
    review 3232beb7c: the CPU witness traced it under the pass and never ran it through `dew.jit` there)."""
    from reference_error import as_given, assert_as_exact

    import dew
    from dew.parity import FEWEST_SEEDS

    def product(left, right):
        return jax.lax.dot_general(left, right, (((1,), (0,)), ((), ())))

    def draw(seed):
        rng = np.random.default_rng([0x8818, seed])
        small = jnp.asarray(rng.standard_normal((256, 512)) * 2.0 ** -8, jnp.float16)
        large = jnp.asarray(rng.standard_normal((512, 256)) * 2.0 ** 8, jnp.bfloat16)
        return (small, large) if order == "float16 by bfloat16" else (large.T, small.T)

    compiled = dew.jit(product)
    routed: list = []
    dtypes: set = set()

    def named(left, right):
        with generation.chosen(grouped_matmul="mosaic"), generation.routes() as taken:
            made = compiled(left, right)
        routed.extend(taken)
        # Its dtype beside the one JAX's own product makes, which check 1's float64 comparison never reads.
        dtypes.add((made.dtype, jax.eval_shape(product, left, right).dtype))
        return made

    assert_as_exact(as_given(named), product, draw, f"a mixed product, {order}, Mosaic named",
                    seeds=FEWEST_SEEDS)
    assert not any(route.choice == "grouped_matmul" for route in routed)
    assert all(made == own for made, own in dtypes)


@lowers("sm90")
def test_a_plain_programs_gradient_runs_the_template_in_either_order_through_dew_jit():
    """`dew.jit` over a plain JAX loss on an H100 whose template a call names: its gradient's products run
    the template whether `jax.grad` is taken of the compiled program (inside a plain jit, the pass reads the
    program as it traces) or the program compiles the gradient (the pass reads the joint program), each
    the gradient as written, bitwise. The loss contracts its projection whole with a fixed cotangent, so
    the projection is a product alone: a fused epilogue's derivative recomputes its sums in IEEE fp32,
    which the template does not take, and a call naming it refuses."""
    import dew

    operands = draw()
    cotangent = np.random.default_rng(11).integers(-2, 3, (256, 256)).astype(jnp.bfloat16)

    def loss(x, w, bias, other):
        del bias, other
        return jnp.tensordot(x @ w, cotangent, axes=2).astype(jnp.float32)

    plain = jax.grad(loss, argnums=(0, 1))
    outside = jax.jit(jax.grad(dew.jit(loss), argnums=(0, 1)))
    inside = dew.jit(jax.grad(loss, argnums=(0, 1)))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        assert not _template_routes(lambda: jax.jit(plain).trace(*operands))
        assert _template_routes(lambda: outside.trace(*operands))
        assert _template_routes(lambda: inside.trace(*operands))
        expected = ran(plain, "the gradient as written", *operands)
        assert_equal(ran(outside, "the gradient of the compiled loss", *operands), expected)
        assert_equal(ran(inside, "the compiled gradient", *operands), expected)


@pytest.mark.mesh(devices=2)
def test_a_mapped_products_written_casts_are_replayed_as_written():
    """A manual mesh's product of row-split operands by a scale and a weight the program cast to vary itself
    (`pcast`, JAX writing no cast of its own: `jax_auto_pcast` off) under the pass on an H100 whose template
    a call names: the fusion analysis's replay of the region binds each operand as the program typed it, the
    casts' results among them (row 6578's review, F2: a cast replayed as the value it cast, the multiply's
    operands varied apart and JAX refused it), its product the template's launch per shard, and the program
    computes as written."""
    from jax._src import config as jax_config
    from jax.sharding import Mesh, PartitionSpec

    def scaled_product(x, w, scale):
        scale, w = (jax.lax.pcast(value, ("data",), to="varying") for value in (scale, w))
        return (x * scale) @ w

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",))
    rows, whole = PartitionSpec("data"), PartitionSpec()
    mapped = jax.shard_map(scaled_product, mesh=mesh, in_specs=(rows, whole, whole), out_specs=rows)
    x, w, *_ = draw()
    operands = (x, w, jnp.bfloat16(2))
    with (jax_config.auto_pcast(new_val=False), generation.assumed("sm90"),
          generation.chosen(grouped_matmul="mosaic")):
        with generation.routes() as found:
            jax.jit(algebra.rewritten(mapped, kernels=True)).trace(*operands)
        assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in found)
        assert_equal(under_the_pass(mapped, *operands), as_written(mapped, *operands))


def scaled_projection_plus(x, s, w, b):
    """A projection whose rows are scaled first and whose product an array is added to: a prologue, a
    product and an epilogue."""
    return (x * s) @ w + b


def test_a_regions_variants_are_each_weighed_alone():
    """A product region (`fusion.regions`), each region of fewer of its stages (`fusion.fewer`: without its
    prologue, without its epilogue, the product alone, each once) and each one's analysis
    (`fusion.analyzed`), the public seams a whole-layer search weighs a region by: each variant holds the
    product and the stages it keeps, and its analysis prices a launch with the stages it holds alone."""
    from dew.algebra import fusion

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((512, 256), jnp.bfloat16), jax.ShapeDtypeStruct((256, 256), jnp.bfloat16))
    program = jax.make_jaxpr(scaled_projection_plus)(*shapes).jaxpr
    (product,) = (place for place, equation in enumerate(program.eqns) if fusion.product_form(equation))
    index = fusion.Index(program)
    (region,) = fusion.regions(index)
    assert product in region.places and region.prologue and max(region.places) > product
    variants = fusion.fewer(index, region)
    # Breadth first, as `fused_program` weighs them: each stage dropped alone, then both.
    assert [(bool(found.prologue), max(found.places) > product) for found in variants] == [
        (False, True), (True, False), (False, False)]
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        for found in (region, *variants):
            weighed = fusion.analyzed(index, found)
            assert product in found.places and weighed.launch is not None
            assert (weighed.prologue is not None) == bool(found.prologue), found
            assert (weighed.epilogue is not None) == (max(found.places) > product), found
        epilogue_alone = fusion.analyzed(index, variants[0])
    assert epilogue_alone.fused_seconds > 0 and epilogue_alone.unfused_seconds > 0, epilogue_alone


def test_a_search_reads_the_passs_decision_and_the_region_it_fuses():
    """A projection times a scalar array, on an H100 whose call names the template: the pass's decision of its
    region (`fusion.decided`) fuses it not, the template refusing the epilogue (its analysis held with it,
    `RegionDecision.analysis`), its launch the template's, and the region the pass fuses (`fusion.taken`) is
    the product alone, as `fused_program` writes it
    (test_a_product_whose_epilogue_the_template_refuses_is_fused_without_it): the seams a whole-layer search
    reads the pass's choice by."""
    from dew.algebra import fusion

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16),
              jax.ShapeDtypeStruct((), jnp.bfloat16))
    program = jax.make_jaxpr(scaled_by_an_array)(*shapes).jaxpr
    index = fusion.Index(program)
    (region,) = fusion.regions(index)
    (product,) = (place for place in region.places if fusion.product_form(program.eqns[place]))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        whole = fusion.decided(index, region)
        fused = fusion.taken(index, region)
    assert not whole.taken and whole.launched, whole
    assert whole.analysis is not None and whole.analysis.epilogue.refusal is not None, whole.analysis
    assert fused is not None and fused.places == (product,), fused


def attended_then_projected(q, k, v, w):
    """jax.nn's attention as a plain program writes it, its output's rows projected."""
    attended = jax.nn.dot_product_attention(q, k, v, implementation="xla")
    return attended.reshape(-1, attended.shape[2] * attended.shape[3]) @ w


def test_a_search_weighs_the_product_regions_the_pass_weighs():
    """The product regions the pass weighs (`fusion.eligible`), on an H100: none holds an equation of the
    attention region the pass writes as Dew's attention call (`recognize.ATTENTION`), the projection of its
    output's rows is one, and each one's decision holds the analysis it was priced by
    (`RegionDecision.analysis`, its product's launch routed)."""
    from dew.algebra import fusion
    from dew.nn.kernels.templates import layers

    shapes = (jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.bfloat16),
              *(jax.ShapeDtypeStruct((2, 128, 2, 64), jnp.bfloat16),) * 2,
              jax.ShapeDtypeStruct((256, 256), jnp.bfloat16))
    program = jax.make_jaxpr(attended_then_projected)(*shapes).jaxpr
    index = fusion.Index(program)
    with generation.assumed("sm90"):
        weighed, (attention,) = fusion.eligible(index)
        decisions = [fusion.decided(index, region) for region in weighed]
        planned = layers.plan(program)
    (projected,) = weighed
    assert set(program.outvars) <= set(projected.outputs)
    assert not set(attention.places) & set(projected.places)
    assert all(made.analysis is not None and made.analysis.launch is not None for made in decisions)
    ((family, places),) = planned.recognized
    assert family == "attention or recurrence" and places
    (projection,) = planned.search
    assert projection.product not in places


def chosen_by_platform(x, w):
    """A product's consumer chosen by the platform a program lowers for (`lax.platform_dependent`): doubled
    on CUDA, one added elsewhere."""
    return jax.lax.platform_dependent(x, w, cuda=lambda x, w: (x @ w) * 2, default=lambda x, w: (x @ w) + 1)


def test_a_search_for_a_platform_weighs_the_branch_its_lowering_runs():
    """A platform choice's branches (`program.fused_bodies`): the pass weighs both, and a search for a
    platform (`platform="cuda"`) weighs the branch a program lowered for it runs alone
    (`programs.platform_branch`), the product doubled, each by its number among the choice's branches."""
    from dew.algebra import program

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16))
    traced = jax.make_jaxpr(chosen_by_platform)(*shapes).jaxpr

    def branches(platform):
        return {path[-1][2]: {equation.primitive for equation in body.eqns}
                for path, body in program.fused_bodies(traced, lambda path, body: (path, body),
                                                       platform=platform)
                if path and path[-1][0] == "cond"}

    every, cuda = branches(None), branches("cuda")
    assert len(every) == 2 and len(cuda) == 1
    [(number, primitives)] = cuda.items()
    assert every[number] == primitives and jax.lax.mul_p in primitives and jax.lax.add_p not in primitives


def doubled_product(x, w):
    """A product doubled: one function a platform choice's two branches both take."""
    return (x @ w) * 2


def test_a_platform_choice_sharing_one_body_is_weighed_by_its_branches():
    """A platform choice whose two branches are one function (`lax.platform_dependent`, CUDA's and the
    default's, `doubled_product`): the pass weighs each branch by its own number however one body they share
    (`program.fused_bodies`), and a search for CUDA the branch its lowering runs, once."""
    from dew.algebra import program

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16))
    traced = jax.make_jaxpr(lambda x, w: jax.lax.platform_dependent(
        x, w, cuda=doubled_product, default=doubled_product))(*shapes).jaxpr

    def branches(platform):
        return [path[-1][2] for path, _ in program.fused_bodies(traced, lambda path, body: (path, body),
                                                                platform=platform)
                if path and path[-1][0] == "cond"]

    assert branches(None) == [0, 1]
    assert len(branches("cuda")) == 1


def products_in_bodies(x, w):
    """A product in each body the pass weighs regions in (the program's own, a call's, each branch of a
    conditional, a kernel derivative's glue, a call's within an Algebra span), and in each it weighs none in
    (a protected span's and a rare span's, opaque leaves; an Algebra span's own math, opened into the
    program's windows and closed again where no form lands across it)."""
    from dew.nn.derivatives import Algebra, KernelGlue, Protected, Rare, marked

    weighed = [jax.jit(lambda x, w: x @ w + 1)(x, w),
               jax.lax.cond(x[0, 0] > 0, lambda: x @ w, lambda: (x @ w) * 2),
               marked(KernelGlue(), lambda x, w: (x @ w) - 1)(x, w),
               marked(Algebra(), lambda x, w: jax.jit(lambda x, w: (x @ w) * 3)(x, w))(x, w)]
    unweighed = [marked(Protected(), lambda x, w: (x @ w) * 4)(x, w),
                 marked(Rare(), lambda x, w: (x @ w) * 5)(x, w),
                 marked(Algebra(), lambda x, w: (x @ w) * 6)(x, w)]
    return functools.reduce(jnp.add, [x @ w, *weighed, *unweighed])


def test_the_bodies_a_search_weighs_are_those_the_pass_fuses_products_in():
    """Each body the pass weighs product regions in (`program.fused_bodies`), by its path: the program's own,
    the call's, each branch's, the kernel glue's and the call's within the Algebra span, one product each, and
    on an H100 whose call names the template the pass writes each of those products as the template's
    launch and leaves a product only those of the protected, rare and opened Algebra spans, in none."""
    from dew.algebra import fusion, program
    from dew.nn import derivatives, programs

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16))
    traced = jax.make_jaxpr(products_in_bodies)(*shapes).jaxpr
    found = program.fused_bodies(traced, lambda path, body: (path, body, sum(
        fusion.product_form(equation) is not None for equation in body.eqns)))
    (root,) = (body for path, body, _ in found if not path)

    def named(path) -> tuple[str, ...]:
        kind = [type(root.eqns[place].params["kind"]).__name__ for name, place, _ in path[:1]
                if name == "marked_call"]
        return tuple(f"{name}.{number}" for name, _, number in path) + tuple(kind)

    assert sorted((named(path), count) for path, _, count in found) == sorted([
        ((), 1), (("jit.0",), 1), (("cond.0",), 1), (("cond.1",), 1), (("marked_call.0", "KernelGlue"), 1),
        (("marked_call.0", "jit.0", "Algebra"), 1)])
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        rewritten = jax.jit(algebra.rewritten(products_in_bodies, kernels=True)).trace(*shapes).jaxpr.jaxpr

    def launches(equation) -> bool:
        """Whether `equation` holds a native kernel's launch."""
        return programs.opaque(equation) or any(
            launches(inner) for body in programs.bodies(equation) for inner in body.eqns)

    def left(body, within=()):
        """Each product the pass left a product outside the regions it wrote, by the kinds of the marked spans
        it is within: a call of one body holding a native launch is a region it wrote or a call around one,
        and a conditional's branches are each read on their own, so one branch's launch hides none in the
        other."""
        for equation in body.eqns:
            if fusion.product_form(equation) is not None:
                yield within
            if len(programs.bodies(equation)) == 1 and launches(equation):
                continue
            kind = equation.params["kind"] if equation.primitive is derivatives.marked_call_p else None
            for inner in programs.bodies(equation):
                yield from left(inner, (*within, *([type(kind).__name__] if kind is not None else [])))

    assert sorted(left(rewritten)) == [("Algebra",), ("Protected",), ("Rare",)]


@pytest.mark.mesh(devices=2)
def test_a_search_weighs_a_mapped_body_in_its_maps_context():
    """A projection, its bias and a scale mapped per shard (`biased` under `jax.shard_map`, as the pass runs
    it in test_a_product_mapped_per_shard_runs_the_template_and_computes_as_written) on an H100 whose
    template a call names: the map's body is one the pass weighs (`program.fused_bodies`), weighed in the
    map's context (its axis manual), where the pass selects its product's region (`fusion.taken`) as it does
    under the pass."""
    from jax.sharding import Mesh, PartitionSpec

    from dew.algebra import fusion, program

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",))
    rows, whole = PartitionSpec("data"), PartitionSpec()
    mapped = jax.shard_map(biased, mesh=mesh, in_specs=(rows, whole, whole, rows), out_specs=rows)
    traced = jax.make_jaxpr(mapped)(*draw()).jaxpr

    def selected(path, body):
        index = fusion.Index(body)
        return (tuple(name for name, _, _ in path), tuple(jax.sharding.get_abstract_mesh().manual_axes),
                [fusion.taken(index, region) is not None for region in fusion.regions(index)])

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        found = program.fused_bodies(traced, selected)
    assert found == [((), (), []), (("shard_map",), ("data",), [True])], found


def test_unrelated_refusal_reuses_held_route_while_relevant_refusal_recomputes_through_outer_cache():
    """Under an initially empty refusal set, refusing an unrelated launch leaves the rewritten nested bodies
    reusable by object identity (while still replaying the launch's `refusals_of` reads and launch records),
    whereas refusing the launch's own chosen config invalidates and recomputes the route even through an
    outer cached body hit."""
    from dew.nn.kernels import tuning

    def make_outer():
        def inner(x, w, b):
            acc = jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            return acc.astype(jnp.bfloat16) + b + jnp.bfloat16(0.375)

        jitted = jax.jit(inner)
        outer = jax.jit(lambda x, w, b: jitted(x, w, b))
        return jax.make_jaxpr(lambda x, w, b: outer(x, w, b))(
            jax.ShapeDtypeStruct((256, 384), jnp.bfloat16),
            jax.ShapeDtypeStruct((384, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((256,), jnp.bfloat16),
        )

    def nested_bodies(program_jaxpr):
        outer_body = program_jaxpr.jaxpr.eqns[0].params["jaxpr"]
        inner_body = outer_body.jaxpr.eqns[0].params["jaxpr"]
        return outer_body, inner_body

    def refusal_answers(reads):
        return {key: answer for key, (_, answer) in _facts.of(report.refusals_of, reads).items()}

    closed_1, closed_2, closed_3 = make_outer(), make_outer(), make_outer()

    with report.refusals(), generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        assert report.refusal_snapshot() == ()
        with _facts.recording() as cold_reads, tuning.seen() as cold_seen:
            rewritten_1 = algebra.rewritten_program(closed_1)
        outer_1, inner_1 = nested_bodies(rewritten_1)
        cold_refusals = refusal_answers(cold_reads)
        assert cold_seen and cold_refusals
        assert all(answer == frozenset() for answer in cold_refusals.values())
        chosen_obs = next(obs for obs in cold_seen if obs.config is not None)
        chosen_config = chosen_obs.config
        assert chosen_obs.digest is not None
        refused_launch = (chosen_obs.digest, chosen_config)

        # An unrelated refusal changes the global refusal snapshot without invalidating this route.
        report.refuse([("unrelated_launch_for_isolation_witness", "unrelated_cfg", ("dew_gmm",))])
        assert len(report.refusal_snapshot()) == 1
        with _facts.recording() as warm_reads, tuning.seen() as warm_seen:
            rewritten_2 = algebra.rewritten_program(closed_2)
        outer_2, inner_2 = nested_bodies(rewritten_2)
        assert outer_2 is outer_1 and inner_2 is inner_1
        assert [obs.config for obs in warm_seen] == [obs.config for obs in cold_seen]
        assert refusal_answers(warm_reads) == cold_refusals

        def assert_recomputed(rewritten_after, post_seen) -> tuple:
            outer_after, inner_after = nested_bodies(rewritten_after)
            assert outer_after is not outer_1 and inner_after is not inner_1
            assert all((obs.digest, obs.config) != refused_launch for obs in post_seen)
            if not post_seen:
                assert any(eqn.primitive is jax.lax.dot_general_p for eqn in inner_after.jaxpr.eqns)
            return outer_after, inner_after

        # Refusing the launch's own chosen config must invalidate and recompute even through the outer
        # cached body hit (`closed_2` via `_REWRITTEN`, and `closed_3` via `_STRUCTURAL_CLOSED`).
        report.refuse_launch(chosen_obs.op, chosen_obs.arguments, chosen_config, {"dew_gmm"})
        with tuning.seen() as same_body_seen:
            rewritten_same = algebra.rewritten_program(closed_2)
        outer_after_same, inner_after_same = assert_recomputed(rewritten_same, same_body_seen)

        with tuning.seen() as structural_seen:
            rewritten_3 = algebra.rewritten_program(closed_3)
        outer_after_3, inner_after_3 = assert_recomputed(rewritten_3, structural_seen)
        if any(obs.config is not None for obs in same_body_seen):
            assert outer_after_3 is outer_after_same and inner_after_3 is inner_after_same
