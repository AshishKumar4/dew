"""The fusion search (docs/design/algebra.md §2 "Fusion", `dew.algebra.fusion`): a program's products and
their elementwise producers and consumers fused into the GEMM template's prologue and epilogue by the
compile-time pass, where the template takes the product and its price says fused wins. Every program
computes what it does as written, its gradients too, whatever the pass fuses."""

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
    """Integer operands whose sums pass bf16's 256, so a dot's own rounding to bf16 matters, every product
    and fp32 sum exact: host arrays, NumPy's, which a GPU tier part's prepare places nowhere (testing.md, GPU
    landing: a draw of JAX's ran on its compile-only device, rows 10096 on)."""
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


def gated(x, w, bias, other):
    """A projection's float32 product through Dew's one logistic (`activations.logistic`, a marked span with
    its declared derivative), rounded to bf16: a sigmoid gate, the span the launch's epilogue opens."""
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
    its restored consumer reads (row 8996)."""
    del x, w
    rows = other * jnp.bfloat16(2)
    return (rows @ other) * bias[0] + rows


def formed_and_returned(x, w, bias, other):
    """Rows formed before a projection and returned beside it, its product scaled by a scalar after it: a
    prologue the region replays though the program keeps it, whose operand the region without its epilogue
    reads (row 8996)."""
    del other
    rows = x * jnp.bfloat16(2)
    return (rows @ w) * bias[0], rows


LAYERS = [biased, escaping, widened, chained, gated, bare, kernel_gradient, grouped, grouped_kernel_gradient,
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


@pytest.mark.parametrize("layer", [biased, chained, gated], ids=lambda layer: layer.__name__)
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


@pytest.mark.parametrize("layer", [batched_biased, batched_input_gradient, batched_kernel_gradient],
                         ids=lambda layer: layer.__name__)
@lowers("sm90")
def test_a_product_of_rows_in_several_axes_runs_the_template_and_computes_as_written(layer):
    """A product whose rows a program holds in several axes (`[batch, sequence, features]`, as Dew's own
    layers trace their projections and gradients), under the pass on an H100 whose template a call names,
    runs the template's launch over its rows flattened and computes what it does as written, bitwise; its
    neighbours (the bias) stay XLA's beside it."""
    operands = draw()
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        with generation.routes() as passed:
            got = under_the_pass(layer, *operands)
        assert_equal(got, as_written(layer, *operands))
    assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in passed)


def batched_product(x, w):
    """A product of rows held in two axes, nothing beside it."""
    return x @ w


def test_an_empty_product_of_rows_in_several_axes_computes_as_written():
    """A product of rows held in several axes with an empty axis (`[2, 3, 0] @ [0, 4]`, a valid dot of no
    depth), under the pass on an H100 whose template a call names, stays as written and computes its zeros
    (`fusion._flattens`: no row count is inferred from an empty axis)."""
    operands = (np.zeros((2, 3, 0), jnp.bfloat16), np.zeros((0, 4), jnp.bfloat16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        assert_equal(under_the_pass(batched_product, *operands), as_written(batched_product, *operands))


@pytest.mark.parametrize("laid", ["sequence placed in a partly manual map", "rows reduced"])
def test_a_product_whose_rows_cannot_merge_as_laid_out_traces_as_written(laid):
    """A product of rows held in two axes laid out so no flattening keeps them (`fusion._flattens`): the
    second placed on an Explicit sequence axis in a map manual over the batch alone (JAX merges a placed axis
    into the rows only as the major one), or the rows held reduced over a mesh axis. Under the pass on an
    H100 whose template a call names, the product stays as written and the program traces to the types it
    does as written, placements included."""
    from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

    mesh = AbstractMesh((1, 2), ("data", "sequence"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    if laid == "rows reduced":
        program, spec = batched_product, PartitionSpec(reduced={"sequence"})
    else:
        program = jax.shard_map(batched_product, mesh=mesh, out_specs=PartitionSpec(), axis_names={"data"})
        spec = PartitionSpec(None, "sequence")
    with jax.sharding.use_abstract_mesh(mesh):
        rows = jax.ShapeDtypeStruct((2, 128, 512), jnp.bfloat16, sharding=NamedSharding(mesh, spec))
        weight = jax.ShapeDtypeStruct((512, 256), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec()))
        with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
            passed = jax.eval_shape(algebra.rewritten(program, kernels=True), rows, weight)
        assert passed == jax.eval_shape(program, rows, weight)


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
    it (`activations.gated_product`: one marked region, `derivative_kinds.Activation`, whose body is SwiGLU's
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
    """A model's SwiGLU (`gated_product`) over projections the program takes as inputs, no product before it:
    the pass leaves its region whole (`derivative_kinds.Activation`, its body the route its dispatcher chose
    on an H100), the activation fused into no launch, and the program computes it bit for bit as written."""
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
"""A process writing `chained` under the pass on an H100 in each context its argument lists (the choices its
calls name, `generation.chosen`), printing for each how many regions it weighed (`fused_gemm.analysis`) and
the calls its program wrote."""


@pytest.mark.parametrize("x64", [False, True], ids=["x64 off", "x64 on"])
def test_a_regions_price_is_read_after_a_restart_in_its_own_context(x64, tmp_path):
    """One program written under the pass in two contexts whose regions print alike and price apart (no call
    naming the template; a call naming it), in one process, then in a second keeping its cache in the same
    place: the first weighs regions in each context, the second weighs none, its every price read from the
    store, each context's its own (the program it writes the first's in that context, the two contexts'
    programs apart); so too in processes making 64-bit arrays, whose 16-bit regions are weighed with x64 off
    (no call naming the template there, which x64 refuses: its group offsets are int32). Row 15691: a
    trainer's compile keyed no fusion price, so every process weighed its every region again for a 4B step
    on a GH200; row 15711: a price's x64 re-asked in the process's setting, not the one its region was
    weighed in, missed on every restart of an x64 process."""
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
    the template, which casts its right operand to its left's dtype (a bfloat16 `2^16` an infinite
    float16), but JAX's own product, which multiplies each as it is. Pricing it, NumPy's promotion of the
    pair raised."""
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
    and its value on par with JAX's own product from float64 (check 1), drawn over the formats' range: the
    CPU witness traces it under the pass and never runs it through `dew.jit` there."""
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
    casts' results among them (row 6578: a cast replayed as the value it cast, the multiply's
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


def four_float32_terms(x, w, a, b, c, d):
    """A projection whose consumers read four float32 arrays of its product's shape: on an A100 its epilogue's
    side tiles derive the launch at one program a multiprocessor, where the product alone takes two."""
    return ((x @ w).astype(jnp.float32) * a + b * c + d).astype(jnp.bfloat16)


def one_float32_term(x, w, a):
    """A projection plus one float32 array of its product's shape, which keeps the launch's programs."""
    return ((x @ w).astype(jnp.float32) + a).astype(jnp.bfloat16)


def test_a_region_xla_takes_with_its_epilogue_is_weighed_without_it_too():
    """A product with its convert after it on an H100, the selector giving its launch to XLA with the
    epilogue stated: an epilogue keys a cell of its own where a receipt timed it (`grouped_cells.EPILOGUED`),
    so the product without it may be another cell's, the template's, and the search weighs the region
    without its epilogue too (`fusion._fewer`, `RegionDecision.launched`; row 15741); a launch the call
    names XLA's is XLA's without it, and no such region is weighed."""
    from dew.algebra import fusion

    def converted(x, w):
        return jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())),
                                   preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    x, w = jax.ShapeDtypeStruct((512, 768), jnp.bfloat16), jax.ShapeDtypeStruct((768, 1024), jnp.bfloat16)
    index = fusion.Index(jax.make_jaxpr(converted)(x, w).jaxpr)

    def fewer(**named):
        with generation.assumed("sm90"), generation.chosen(**named):
            (region,) = fusion.regions(index)
            decision = fusion._takes(index, region)
            return region, decision, fusion._fewer(index, region, decision)

    region, decision, variants = fewer()
    assert decision.analysis is not None and decision.analysis.launch.kernel == "xla", decision
    assert [variant.places for variant in variants] == [(region.product,)], variants
    assert fewer(grouped_matmul="xla")[2] == []


@pytest.mark.parametrize("activation", ["silu", "gelu", "dew logistic", "kept apart", "uncontracted",
                                        "protected"])
def test_a_jitted_activation_after_a_product_is_its_epilogue(activation):
    """A product's activation before its convert on an H100 whose template the call names: `jax.nn.silu`
    (a call JAX jits as it defines it, of entrywise equations alone), GELU's tanh form (traced inline) and
    Dew's one logistic (`activations.logistic`, its span bound with its declared derivative) are each the
    launch's epilogue (`fusion._entrywise_called`, row 15741: the SiLU's call and the logistic's span ended
    their product's region); the same SiLU in a call kept apart past lowering (`jax.Inline.XLA_LATE`), or
    with a no-contraction directive on its equations inside the call (`set_xla_metadata`), which a fused
    consumer would drop, and a protected span of entrywise equations stating the logistic's operation but
    declared with a rule of its own (protection is the marker's) are each the region's boundary, the product
    a launch of its own and the call after it."""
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


def cast_product(x, w):
    """A product whose fp32 sums are cast to bf16 after it: a projection's output in its stored dtype."""
    return jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())),
                               preferred_element_type=jnp.float32).astype(jnp.bfloat16)


@pytest.mark.parametrize(("program", "width", "listed"),
                         [(doubled_product, 4096, True), (cast_product, 4096, False),
                          (doubled_product, 1024, False)], ids=["timed", "summed-in-fp32", "untimed"])
def test_a_region_a_measured_cell_gives_xla_is_a_candidate_where_its_receipt_prices_it_fused(program, width,
                                                                                            listed):
    """A bf16 product of 12,288 rows by a 4096-deep matrix with a stage after it, on an H100: its launch XLA's
    by the sm90 dense forwards' measured cell at rows no receipt timed (`grouped_cells.GH200_KINDS`). The
    region stays XLA's, a template behind its reference past parity being a whole step's A/B to decide; it is
    that A/B's candidate (`RegionDecision.candidate`) where a receipt timed its matrix as a bare product of
    its dtypes (`grouped_cells.timed_ratio`: a 4096 -> 4096 bf16 forward's, at 8,192 rows) and the region
    fused at its ratio is the cheaper, which the pass reports as its route (`fused_program`: the epilogue
    XLA's, the fused launch preferred, refused for that A/B). A dot summing into fp32 its epilogue casts
    matches no bf16-out receipt, and a matrix no receipt timed (4096 -> 1024) is none's."""
    from dew.algebra import fusion

    shapes = (jax.ShapeDtypeStruct((12288, 4096), jnp.bfloat16),
              jax.ShapeDtypeStruct((4096, width), jnp.bfloat16))
    traced = jax.make_jaxpr(program)(*shapes).jaxpr
    index = fusion.Index(traced)
    with generation.assumed("sm90"), generation.routes() as found:
        (region,) = fusion.regions(index)
        made = fusion.decided(index, region)
        assert fusion.fused_program(traced) is traced
    assert made.analysis is not None and made.analysis.launch is not None
    assert made.analysis.launch.kernel == "xla" and not made.taken, made
    assert (made.candidate is not None) == listed, made
    listings = [route for route in found if route.refusal is not None and route.refusal.code == "step_ab"]
    assert [(route.choice, route.kernel, route.preferred) for route in listings] == (
        [(generation.Choice.GEMM_EPILOGUE, "xla", "fused")] if listed else []), listings


def test_a_candidate_regions_sealed_price_restores_its_candidate():
    """A candidate region's decision (`RegionDecision.candidate`, a 4096 -> 4096 forward doubled on an H100)
    kept as a sealed price (`fusion_prices.priced`: every field the decision holds, as the store writes it)
    and read back as a later process reads it (`fusion_prices._restored`): the decision weighed, its
    candidate with it."""
    from dew.algebra import fusion, fusion_prices
    from dew.nn.kernels import tuning

    shapes = (jax.ShapeDtypeStruct((12288, 4096), jnp.bfloat16),
              jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16))
    index = fusion.Index(jax.make_jaxpr(doubled_product)(*shapes).jaxpr)
    with generation.assumed("sm90"):
        (region,) = fusion.regions(index)
        made = fusion.decided(index, region)
        restored = fusion_prices._restored(tuning.decoded(tuning.encoded((tuple(made), ()))), region)
    assert made.candidate is not None and restored == made, (restored, made)
