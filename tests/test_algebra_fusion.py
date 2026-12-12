"""The fusion search (docs/design/algebra.md §2, `dew.algebra.fusion`): products and their elementwise
neighbours fused into the GEMM template's prologue and epilogue where its price wins; every program computes
what it does as written, gradients too."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import lowers

from dew import _facts, algebra
from dew.nn.kernels import generation
from dew.nn.kernels.templates import report
from dew.nn.numerics import Numerics


def draw(seed: int = 7):
    """Integer operands whose sums pass bf16's 256, every product and fp32 sum exact, as host arrays (rows 10096
    on: a JAX draw ran on a prepare's compile-only device)."""
    rng = np.random.default_rng(seed)
    return (rng.integers(-7, 8, (256, 512)).astype(jnp.bfloat16),
            rng.integers(-7, 8, (512, 256)).astype(jnp.bfloat16),
            rng.integers(-3, 4, (256,)).astype(jnp.bfloat16),
            rng.integers(-3, 4, (256, 256)).astype(jnp.bfloat16))


def ran(fn, label: str, *operands):
    """`fn` jitted over host arrays, as a GPU tier part prepares it ahead; outside a part, run as it is."""
    from reference_error import ahead_arm

    return ahead_arm(jax.jit(fn), label)(*operands)


def _passed(fn, *operands, kernels: bool = True):
    """`fn` under the algebra pass (`algebra.rewritten`, its kernels too where `kernels`), made where traced."""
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


def gated(x, w, bias, other):
    """A float32 projection through Dew's one logistic, rounded to bf16: a sigmoid gate."""
    from dew.nn import activations

    del bias, other
    product = jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    return activations.logistic(product / jnp.float32(64)).astype(jnp.bfloat16)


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
    """Each group's rows of x contracted with its rows of dy: the grouped kernel gradient's form."""
    del w, bias
    numbers = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((0,), (0,)), ((), ())),
                                               lhs_ragged_dimensions=[0], rhs_group_dimensions=[])
    return jax.lax.ragged_dot_general(x, other, jnp.asarray(SIZES, jnp.int32), numbers)


def scaled_by_its_first_bias(x, w, bias, other):
    """A projection times a scalar read from its bias: an epilogue the template refuses (row 8996)."""
    del other
    return (x @ w) * bias[0]


def formed_and_added_back(x, w, bias, other):
    """Rows formed before a square projection, its product scaled after and the rows added back (row 8996)."""
    del x, w
    rows = other * jnp.bfloat16(2)
    return (rows @ other) * bias[0] + rows


def formed_and_returned(x, w, bias, other):
    """Rows formed before a projection and returned beside it, its product scaled after (row 8996)."""
    del other
    rows = x * jnp.bfloat16(2)
    return (rows @ w) * bias[0], rows


LAYERS = [biased, escaping, widened, chained, gated, bare, kernel_gradient, grouped, grouped_kernel_gradient,
          scaled_by_its_first_bias, formed_and_added_back, formed_and_returned]


def as_written(layer, *operands):
    """`layer` as written over `operands`, prepared ahead where a part prepares (`ran`)."""
    return ran(layer, f"{layer.__name__} as written", *operands)


def under_the_pass(layer, *operands):
    """`layer` under the pass with its kernels, prepared ahead where a part prepares (rows 10064 on)."""
    return ran(functools.partial(_passed, layer), f"{layer.__name__} under the pass", *operands)


def assert_equal(got, expected):
    for value, reference in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(value, np.float32), np.asarray(reference, np.float32))


ARMS = [pytest.param(name, named, marks=lowers(name), id=label)
        for name, named, label in (("sm90", {"grouped_matmul": "mosaic"}, "sm90-named"),
                                   ("sm80", {"grouped_matmul": "mosaic"}, "sm80-named"),
                                   ("sm90", {}, "sm90"), ("sm80", {}, "sm80"))]
"""An H100's and an A100's template named for its projections, and their selectors, each where this process
lowers its generation's Mosaic kernels (`lowers`)."""


def test_a_program_writing_a_ref_inside_a_nested_body_computes_as_written():
    """A program writing a ref in a nested body around the pass's anchors computes as written, bitwise."""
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
    """Each layer under the pass computes what it does as written, bitwise, in each arm (`ARMS`)."""
    operands = draw()
    with generation.assumed(generation_name), generation.chosen(**named):
        assert_equal(under_the_pass(layer, *operands), as_written(layer, *operands))


@pytest.mark.parametrize("layer", [biased, chained, gated], ids=lambda layer: layer.__name__)
def test_a_layers_gradient_under_the_pass_is_its_gradient_as_written(layer):
    """Each layer's gradient under the pass on an H100 naming the template is its gradient as written, bitwise."""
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
    """Each product form the template takes runs its launch on an H100 naming it, where the program as written
    runs XLA's dot; under the accurate forms too (row 4730)."""
    operands = draw()
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          generation.run_precision(Numerics(forms=forms))):
        with generation.routes() as written:
            jax.jit(layer).trace(*operands)
        with generation.routes() as passed:
            jax.jit(algebra.rewritten(layer, kernels=True)).trace(*operands)
    assert not any(route.choice == "grouped_matmul" for route in written)
    assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in passed)


def _batched(x):
    """`x`'s 256 rows held in two axes, 2 x 128, as a model's `[batch, sequence, features]`."""
    return x.reshape(2, 128, x.shape[-1])


def batched_biased(x, w, bias, other):
    """A projection of rows held in two axes, as Dew's layers trace one, its bias after it."""
    del other
    return _batched(x) @ w + bias


def batched_input_gradient(x, w, bias, other):
    """dy @ Wᵀ over rows held in two axes: an input gradient's product."""
    del x, bias
    return jax.lax.dot_general(_batched(other), w, (((2,), (1,)), ((), ())))


def batched_kernel_gradient(x, w, bias, other):
    """xᵀ @ dy over rows held in two axes, both contracted: a kernel gradient's product."""
    del w, bias
    return jax.lax.dot_general(_batched(x), _batched(other), (((0, 1), (0, 1)), ((), ())))


def batched_reordered(x, w, bias, other):
    """A projection of rows held in two equal axes, 16 x 16, a side after it a reshape swaps them for."""
    del bias
    return x.reshape(16, 16, 512) @ w + jax.lax.reshape(other.reshape(16, 16, 256), (16, 16, 256), (1, 0, 2))


def batched_cast(x, w, bias, other):
    """A float32 projection of rows held in two axes cast back to its operands' bfloat16 after it."""
    del bias, other
    return jax.lax.dot_general(_batched(x), w, (((2,), (0,)), ((), ())),
                               preferred_element_type=jnp.float32).astype(jnp.bfloat16)


@pytest.mark.parametrize("layer", [batched_biased, batched_input_gradient, batched_kernel_gradient,
                                   batched_reordered, batched_cast],
                         ids=lambda layer: layer.__name__)
@lowers("sm90")
def test_a_product_of_rows_in_several_axes_runs_the_template_and_computes_as_written(layer):
    """A product of rows held in several axes runs the launch over its rows flattened and computes as written,
    bitwise, its bias, a reordered side and a float32 cast in one layout plan (row 16004)."""
    operands = draw()
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        with generation.routes() as passed:
            got = under_the_pass(layer, *operands)
        assert_equal(got, as_written(layer, *operands))
    assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in passed)
    assert layer is not batched_cast or any(route.choice == "gemm_epilogue" and route.kernel == "fused"
                                            for route in passed)


def batched_product(x, w):
    """A product of rows held in two axes, nothing beside it."""
    return x @ w


@pytest.mark.parametrize("kept", ["an empty axis", "two meshes"])
def test_a_product_no_region_holds_stays_as_written(kept):
    """A product of an empty axis, or of operands typed on two Auto meshes of one device, stays as written."""
    from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        if kept == "an empty axis":
            operands = (np.zeros((2, 3, 0), jnp.bfloat16), np.zeros((0, 4), jnp.bfloat16))
            assert_equal(under_the_pass(batched_product, *operands), as_written(batched_product, *operands))
            return
        typed = [jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=NamedSharding(
            AbstractMesh((1,), (name,), axis_types=(AxisType.Auto,)), PartitionSpec()))
            for shape, name in (((256, 512), "left"), ((512, 256), "right"))]
        assert (jax.eval_shape(algebra.rewritten(batched_product, kernels=True), *typed)
                == jax.eval_shape(batched_product, *typed))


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


def module_normed(x, w):
    """An RMSNorm's rows through a model's own norm on its XLA path, projected."""
    from dew.nn.norms import rms_normalized

    return rms_normalized(x, w[:, 0], 1e-6, x.dtype, scale_offset=False, scale_after_cast=False,
                          fp32_statistics=True, implementation="xla") @ w


@pytest.mark.parametrize("layer", [normed, normed_twice, module_normed], ids=lambda layer: layer.__name__)
@lowers("sm90")
def test_a_norms_normalization_runs_in_its_projections_prologue(layer):
    """An RMSNorm's normalization runs in each projection's prologue on an H100 naming the template, a model's
    norm opened in place, and the program holds check 1, gradients too."""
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


def named_gate(x, w, up):
    """A gate projection named for remat and its entrywise SwiGLU with `up` after it."""
    from jax.ad_checkpoint import checkpoint_name

    gate = checkpoint_name(x @ w, "gate_proj")
    return gate * jax.lax.logistic(gate) * up


@lowers("sm90")
def test_a_named_products_consumers_are_its_epilogue_its_name_the_launchs_residual():
    """A named product's SwiGLU is its epilogue and the name the launch's residual; the program holds check 1."""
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
    """A model's named gate projection and its marked SwiGLU region (`activations.gated_product`)."""
    from jax.ad_checkpoint import checkpoint_name

    from dew.nn import activations

    return activations.gated_product("swiglu")(checkpoint_name(x @ w, "gate_proj"), up)


@lowers("sm90")
def test_a_models_gated_product_is_its_gate_projections_epilogue():
    """A model's SwiGLU region after its named gate projection is the launch's epilogue, replayed as its
    arithmetic on the tile, and the program holds check 1 against float64."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact, with_gradients

    from dew.nn import derivative_kinds

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16),
              jax.ShapeDtypeStruct((256, 256), jnp.bfloat16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        with generation.routes() as found:
            traced = jax.jit(algebra.rewritten(gated_mlp_product, kernels=True)).trace(*shapes)
        assert any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found), [
            (route.choice, route.kernel) for route in found]
        left = [equation for equation in traced.jaxpr.jaxpr.eqns
                if equation.primitive is jax.lax.dot_general_p
                or isinstance(equation.params.get("kind"), derivative_kinds.Activation)]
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


def test_a_gated_product_of_no_product_stays_its_region():
    """A model's SwiGLU over input projections stays its region and computes as written, bit for bit."""
    from dew.nn import activations, derivative_kinds

    product = activations.gated_product("swiglu")
    gate, up = (np.random.default_rng(seed).standard_normal((256, 256)).astype(jnp.bfloat16)
                for seed in (1, 2))
    with generation.assumed("sm90"):
        traced = jax.jit(algebra.rewritten(product, kernels=True)).trace(gate, up)
        assert [equation for equation in traced.jaxpr.jaxpr.eqns
                if isinstance(equation.params.get("kind"), derivative_kinds.Activation)]
    assert_equal(ran(functools.partial(_passed, product), "a SwiGLU under the pass", gate, up),
                 ran(product, "a SwiGLU as written", gate, up))


def named_rows(x, w):
    """An exp2 of rows named for remat before it, then their product: a name on a prologue's value."""
    from jax.ad_checkpoint import checkpoint_name

    return jnp.exp2(checkpoint_name(x, "rows")) @ w


@pytest.mark.compiles_at_run(reason="a template's certification compiles its configs as the call traces, "
                                   "no check-1 site")
def test_a_name_on_a_products_rows_stays_outside_its_prologue():
    """A remat name on a prologue's rows bounds the prologue, which still fuses the exp2 after it; its launch is
    certified against a compile-only H100 and a config taken."""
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
    """A projection mapped per shard runs the template per shard (row 6578) and computes as written."""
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
    """A start's grouped product nothing reads takes no route and traces no launch (row 6783)."""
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


RESTARTED = """
import json, sys
import jax
from dew import algebra
from dew.nn.kernels import fused_gemm, generation
from test_algebra_fusion import chained, draw

weighed = []
analysis = fused_gemm.analysis


def counted(*arguments, **named):
    weighed.append(None)
    return analysis(*arguments, **named)


fused_gemm.analysis = counted
written = {}
for named in json.loads(sys.argv[1]):
    weighed.clear()
    with generation.assumed("sm90"), generation.chosen(**named):
        traced = jax.jit(algebra.rewritten(chained, kernels=True)).trace(*draw())
    written[repr(named)] = {"weighed": len(weighed),
                            "calls": sorted(str(equation.primitive) for equation in traced.jaxpr.jaxpr.eqns)}
print(json.dumps(written))
"""
"""A process writing `chained` under the pass on an H100 in each context, printing its weighed regions."""


@pytest.mark.parametrize("x64", [False, True], ids=["x64 off", "x64 on"])
def test_a_regions_price_is_read_after_a_restart_in_its_own_context(x64, tmp_path):
    """Regions priced in two contexts in one process are read from the store by a restarted one, each context's
    its own, with x64 on too (rows 15691, 15711)."""
    import json

    from process_support import fresh

    contexts = [{}] if x64 else [{}, {"grouped_matmul": "mosaic"}]
    first, second = (fresh(RESTARTED, json.dumps(contexts), cache_dir=tmp_path / "cache", platforms="cpu",
                           variables={"JAX_ENABLE_X64": str(int(x64))}) for _ in range(2))
    for named, made in first.items():
        assert made["weighed"] and not second[named]["weighed"], (first, second)
        assert second[named]["calls"] == made["calls"], (first, second)
    if not x64:
        plain, naming = first.values()
        assert plain["calls"] != naming["calls"], first


def attended(query, key, value):
    """Attention written by hand, its scores in fp32: a region recognition weighs (`recognize`)."""
    scores = jnp.einsum("bqhd,bkhd->bhqk", query, key) * 0.125
    weights = jax.nn.softmax(scores.astype(jnp.float32), -1).astype(query.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, value)


@pytest.mark.parametrize("case", ["written products", "declined products",
                                  "declined products in an x64 process", "attention by hand"])
def test_a_region_records_the_facts_its_trace_and_probes_read_wherever_it_is_lowered(case):
    """A step lowered twice in one process writes or declines its regions from the first's traces and decisions,
    and its recording holds the facts their traces and probes read, as the first's did."""
    import dew

    rng = np.random.default_rng(0)
    function, operands = ((attended, tuple(rng.normal(size=(1, 256, 2, 64)).astype(jnp.bfloat16)
                                           for _ in range(3))) if case == "attention by hand" else
                          (chained, draw()))
    step = dew.jit(function)
    named = {"grouped_matmul": "mosaic"} if case == "written products" else {}
    with (generation.assumed("sm90"), generation.chosen(**named),
          jax.enable_x64(new_val="x64" in case or jax.config.jax_enable_x64)):
        with _facts.recording() as cold:
            step.trace(*operands)
        with _facts.recording() as outer, _facts.recording() as warm:
            step.trace(*operands)
        assert _facts.still(outer), {key: answer for key, (_, answer) in outer.items()}
    assert cold and set(warm) >= set(cold) and set(outer) >= set(cold), (cold, warm)


def _template_routes(trace) -> list:
    """The grouped matmul's routes `trace()` reports that run the template."""
    with generation.routes() as found:
        trace()
    return [route for route in found if route.choice == "grouped_matmul" and route.kernel == "mosaic"]


@pytest.mark.parametrize("order", ["float16 by bfloat16", "bfloat16 by float16"])
def test_a_product_of_two_16_bit_formats_is_jaxs_own_through_dew_jit(order):
    """A float16 by bfloat16 product through `dew.jit` is JAX's own, exactly 2^17, never the template's launch."""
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
    """On an H100 naming Mosaic's template, a float16 by bfloat16 product takes no launch and holds check 1."""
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
    """A plain loss's gradient runs the template whether `jax.grad` wraps the compiled program or the program
    compiles the gradient, bitwise as written."""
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
    """A manual mesh's product of cast operands replays each as typed (row 6578) and computes as written."""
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


def attended_then_projected(q, k, v, w):
    """jax.nn's attention as a plain program writes it, its output's rows projected."""
    attended = jax.nn.dot_product_attention(q, k, v, implementation="xla")
    return attended.reshape(-1, attended.shape[2] * attended.shape[3]) @ w


def test_a_search_weighs_the_product_regions_the_pass_weighs():
    """The search weighs the regions the pass weighs, none holding the attention it writes as Dew's call."""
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


def doubled_product(x, w):
    """A product doubled: one function a platform choice's two branches both take."""
    return (x @ w) * 2


def test_a_platform_choice_sharing_one_body_is_weighed_by_its_branches():
    """A platform choice whose branches share one body is weighed by each branch, CUDA's once."""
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


def normed_and_terms(x, scale, w, *terms):
    """An RMS norm feeding a bf16 projection whose consumers add float32 arrays of its shape."""
    wide = x.astype(jnp.float32)
    inverse = jax.lax.rsqrt(jnp.mean(wide * wide, axis=-1, keepdims=True) + 1e-6)
    out = jnp.dot((wide * inverse * scale).astype(x.dtype), w, preferred_element_type=jnp.float32)
    return sum(terms, out).astype(jnp.bfloat16)


def test_a_neighbour_costing_a_selected_launch_a_program_stays_outside_it():
    """On an A100 the selector's launch keeps consumers outside where they halve its programs (row 9032)."""
    x, scale = jax.ShapeDtypeStruct((12288, 1024), jnp.bfloat16), jax.ShapeDtypeStruct((1024,), jnp.float32)
    w = jax.ShapeDtypeStruct((1024, 5120), jnp.bfloat16)
    term = jax.ShapeDtypeStruct((12288, 5120), jnp.float32)
    with generation.assumed("sm80"):
        for terms, fuses in (((term,) * 4, False), ((term,), True)):
            with generation.routes() as found:
                jax.jit(algebra.rewritten(normed_and_terms, kernels=True)).trace(x, scale, w, *terms)
            fused = any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found)
            assert fused == fuses, (len(terms), [(route.choice, route.kernel) for route in found])


def four_float32_terms(x, w, a, b, c, d):
    """A projection whose consumers read four float32 arrays of its product's shape."""
    return ((x @ w).astype(jnp.float32) * a + b * c + d).astype(jnp.bfloat16)


def one_float32_term(x, w, a):
    """A projection plus one float32 array of its product's shape, which keeps the launch's programs."""
    return ((x @ w).astype(jnp.float32) + a).astype(jnp.bfloat16)


@pytest.mark.parametrize(("doubled", "shape", "listed"), [(False, (512, 768, 1024), False),
                         (True, (12288, 4096, 4096), True), (False, (12288, 4096, 4096), False)])
def test_a_region_xla_takes_with_its_epilogue_is_weighed_without_it_too(doubled, shape, listed):
    """A region XLA takes with its epilogue is weighed without it too (row 15741), a step A/B candidate where a
    receipt timed its bare product."""
    from dew.algebra import fusion, fusion_prices
    from dew.nn.kernels import tuning

    def converted(x, w):
        return jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())),
                                   preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    rows, depth, width = shape
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    traced = jax.make_jaxpr(doubled_product if doubled else converted)(shaped((rows, depth)),
                                                                        shaped((depth, width))).jaxpr
    index = fusion.Index(traced)

    def fewer(**named):
        with generation.assumed("sm90"), generation.chosen(**named):
            (region,) = fusion.regions(index)
            decision = fusion._takes(index, region)
            return region, decision, fusion._fewer(index, region, decision)

    region, decision, variants = fewer()
    assert decision.analysis is not None and decision.analysis.launch.kernel == "xla", decision
    assert [variant.places for variant in variants] == [(region.product,)], variants
    assert fewer(grouped_matmul="xla")[2] == []
    assert not decision.taken and (decision.candidate is not None) == listed, decision
    with generation.assumed("sm90"), generation.routes() as found:
        fusion.fused_program(traced)
        restored = fusion_prices._restored(tuning.decoded(tuning.encoded((tuple(decision), ()))), region)
    assert restored == decision, (restored, decision)
    assert [route.refusal.code for route in found if route.refusal].count("step_ab") == listed, found


@pytest.mark.parametrize("activation", ["silu", "gelu", "dew logistic", "kept apart", "uncontracted",
                                        "protected"])
def test_a_jitted_activation_after_a_product_is_its_epilogue(activation):
    """`jax.nn.silu`'s jitted call, GELU's tanh form and Dew's one logistic are each the launch's epilogue (row
    15741); a SiLU kept apart past lowering, one under a no-contraction directive, and a protected span with a
    rule of its own each end the region."""
    from jax.experimental.xla_metadata import set_xla_metadata

    from dew.nn import activations
    from dew.nn.derivative_kinds import Protected
    from dew.nn.derivatives import declared_tangent
    from dew.nn.precision import logistic_value

    def uncontracted(value):
        with set_xla_metadata(xla_no_contract=True):
            return value * jax.nn.sigmoid(value)

    def no_tangent(primals, tangents):
        value = logistic_value(primals[0])
        return value, jnp.zeros_like(value)

    sigmoid_times = jax.jit(lambda value: value * jax.nn.sigmoid(value), inline=jax.Inline.XLA_LATE)
    applied = {"silu": jax.nn.silu, "gelu": lambda value: jax.nn.gelu(value, approximate=True),
               "dew logistic": activations.logistic, "kept apart": sigmoid_times,
               "uncontracted": jax.jit(uncontracted),
               "protected": declared_tangent(Protected(computes=logistic_value), logistic_value, no_tangent),
               }[activation]

    def activated(x, w):
        product = jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        return applied(product).astype(jnp.bfloat16)

    x, w = jax.ShapeDtypeStruct((2048, 2560), jnp.bfloat16), jax.ShapeDtypeStruct((2560, 9216), jnp.bfloat16)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), generation.routes() as found:
        jax.jit(algebra.rewritten(activated, kernels=True)).trace(x, w)
    fused = any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found)
    assert fused == (activation in ("silu", "gelu", "dew logistic")), [(route.choice, route.kernel)
                                                                        for route in found]


def test_a_neighbour_costing_the_launch_a_program_stays_outside_it():
    """On an A100 naming the template, consumers that halve its programs stay outside; one array is its epilogue
    (row 9032)."""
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
