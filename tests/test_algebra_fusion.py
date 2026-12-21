"""The fusion search (docs/design/algebra.md §2, `dew.algebra.fusion`): products and their elementwise
neighbours fused into the GEMM template's prologue and epilogue where its price wins; every program computes
what it does as written, gradients too."""

import contextlib
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import lowers
from jax.sharding import PartitionSpec as P

from dew import _facts, algebra
from dew.nn.kernels import generation
from dew.nn.kernels.templates import refusals
from dew.nn.numerics import Numerics


def draw(seed: int = 7):
    """Host integer examples with exact products and fp32 sums above 256 (rows 10096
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


def assert_gradients(label, candidate, reference, draw, *, truth=None):
    """Compare every output and pulled operand with an independent widened program."""
    from reference_error import assert_as_exact, with_gradients

    def wide(*xs):
        return reference(*(x.astype(jnp.float64) for x in xs))

    assert_as_exact(jax.jit(with_gradients(candidate)), jax.jit(with_gradients(reference)), draw,
                    label, seeds=8, truth_fn=with_gradients(truth or wide))


def biased(x, w, bias, other):
    """A projection, its bias and a scale after it."""
    del other
    return (x @ w + bias) * jnp.bfloat16(2)


def mapped_biased(x, w, bias, other):
    """`biased` within a checked manual body (a `shard_map`'s): its bias and its scale values the body marks
    varying (`pvary`), the scale a value of no shape the launch's epilogue reads beside its tiles."""
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Auto,))
    specs = (P("data"), P(), P(), P())
    return jax.shard_map(biased, mesh=mesh, in_specs=specs, out_specs=P("data"))(x, w, bias, other)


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


def row_summed(x, w, bias, other):
    """A projection, its bias and a ReLU after it, each row's total over its columns in fp32: the sum the
    launch takes as its blocks' partials (`fused_gemm.Summing`)."""
    del other
    return jnp.sum(jnp.maximum(x @ w + bias, jnp.bfloat16(0)), axis=-1, dtype=jnp.float32)


def self_gated_streams(x, w, bias, other):
    """A product's four streams each gated by its own logistic, summed: the streams it reads beside the gates
    are the product laid out again, the launch's own value, which no epilogue reads as a side, so the read is
    no narrowed launch's (`fusion._narrowed`)."""
    del bias, other
    product = x @ w
    return jnp.sum(jax.nn.sigmoid(product).reshape(256, 4, 64) * product.reshape(256, 4, 64), axis=1)


def bare(x, w, bias, other):
    """A projection alone, nothing after it."""
    del bias, other
    return x @ w


def kernel_gradient(x, w, bias, other):
    """A kernel gradient's product, xᵀ @ dy: the rows contracted, widened to its fp32 master's dtype."""
    del w, bias
    return (x.T @ other).astype(jnp.float32)


SIZES = (96, 160)
"""Two groups' rows of `draw`'s 256."""


def grouped(x, w, bias, other):
    """Each group's rows times its matrix (`lax.ragged_dot`, an MoE's experts), a bias after it."""
    del other
    return jax.lax.ragged_dot(x, jnp.stack([w, -w]), jnp.asarray(SIZES, jnp.int32)) + bias


def grouped_kernel_gradient(x, w, bias, other):
    """Each group's rows of x contracted with its rows of dy: the grouped kernel gradient's form, widened to
    its fp32 master's dtype."""
    del w, bias
    numbers = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((0,), (0,)), ((), ())),
                                               lhs_ragged_dimensions=[0], rhs_group_dimensions=[])
    return jax.lax.ragged_dot_general(x, other, jnp.asarray(SIZES, jnp.int32), numbers).astype(jnp.float32)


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


LAYERS = [biased, mapped_biased, escaping, widened, chained, gated, row_summed, self_gated_streams, bare,
          kernel_gradient, grouped, grouped_kernel_gradient, scaled_by_its_first_bias, formed_and_added_back,
          formed_and_returned]


def _compare(layer, *operands, kernels=True):
    """Run the same exact example through the pass and through ordinary JAX."""
    with generation.routes() as routes:
        got = ran(algebra.rewritten(layer, kernels=kernels), f"{layer.__name__} under the pass", *operands)
    assert_equal(got, ran(layer, f"{layer.__name__} as written", *operands))
    return routes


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
        _compare(written, x)


@pytest.mark.parametrize("layer", LAYERS, ids=lambda layer: layer.__name__)
@pytest.mark.parametrize(("generation_name", "named"), ARMS)
def test_a_layer_under_the_pass_computes_what_it_does_as_written(layer, generation_name, named):
    """Each layer under the pass computes what it does as written, bitwise, in each arm (`ARMS`)."""
    with generation.assumed(generation_name), generation.chosen(**named):
        _compare(layer, *draw())


@pytest.mark.parametrize("layer", [biased, chained, gated], ids=lambda layer: layer.__name__)
def test_a_layers_gradient_under_the_pass_is_its_gradient_as_written(layer):
    """Each H100 template layer gives the original gradient bit for bit."""
    operands = draw()
    cotangent = np.random.default_rng(11).integers(-2, 3, (256, 256)).astype(jnp.bfloat16)

    def loss(f):
        return lambda *xs: jnp.sum((f(*xs) * cotangent).astype(jnp.float32))

    grad = jax.grad(loss(layer), argnums=(0, 1, 2))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        _compare(grad, *operands, kernels=False)


@pytest.mark.parametrize("forms", ["fast", "accurate"])
@pytest.mark.parametrize("layer", [bare, kernel_gradient, grouped, grouped_kernel_gradient, row_summed,
                                   mapped_biased], ids=lambda layer: layer.__name__)
def test_a_plain_programs_product_runs_the_template_its_call_names(layer, forms):
    """Each product form the template takes runs its launch on an H100 naming it, where the program as written
    runs XLA's dot; under the accurate forms too (row 4730). A kernel gradient widened to its master's dtype
    is widened in its launch's epilogue (`fusion._gradient_chain`), no bf16 gradient stored and read back; a
    row sum after a projection's epilogue is stored as its blocks' partials (`fusion._summing`,
    `fused_gemm.SUMMED`); a projection's epilogue within a checked manual body is its launch's, the scalars
    the body marks varying read beside its tiles."""
    from dew.nn.kernels import fused_gemm, grouped_matmul, tuning

    operands = draw()
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          generation.run_precision(Numerics(forms=forms))):
        with generation.routes() as written:
            jax.jit(layer).trace(*operands)
        with generation.routes() as passed, tuning.seen() as launched:
            jax.jit(algebra.rewritten(layer, kernels=True)).trace(*operands)
    assert not any(route.choice == "grouped_matmul" for route in written)
    assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in passed)
    gradients = [getattr(each.arguments.arguments.get("hooks"), "epilogue", None) for each in launched
                 if isinstance(each.op, grouped_matmul.MosaicTgmm)]
    assert layer is not grouped_kernel_gradient or (gradients and None not in gradients), gradients
    forms_stored = [getattr(each.arguments.arguments.get("hooks"), "out_forms", None) for each in launched]
    assert layer is not row_summed or (fused_gemm.SUMMED,) in forms_stored, forms_stored
    epilogues = [getattr(each.arguments.arguments.get("hooks"), "epilogue", None) for each in launched]
    assert layer is not mapped_biased or (epilogues and None not in epilogues), epilogues


@lowers("sm90")
def _chained_types(rows: int) -> list[jax.ShapeDtypeStruct]:
    """`chained`'s operand types (`draw`'s) over `rows` rows: a region keyed apart from every other test's, so
    a held-trace witness reads the traces its own blocks made whatever this process traced before."""
    x, *rest = draw()
    return [jax.ShapeDtypeStruct((rows, x.shape[1]), x.dtype),
            *(jax.ShapeDtypeStruct(operand.shape, operand.dtype) for operand in rest)]


def test_a_region_written_certifying_on_one_gpu_is_the_one_written_on_another_of_its_kind():
    """A product region the pass writes with its consumers (`chained`'s, the template named on an assumed
    H100) is traced once across blocks certifying launches on two compile-only H100s (`refusals.certifying`):
    the trace the second block takes is the one the first held, as the device a block names is a context
    its trace reads only as a fact, the device's kind (`report.certifying_kind`, asked again wherever the
    held trace is taken), not a key of it; keyed on the device, a step's ladder of plans, each on its own
    mesh's GPUs, traced its 41 written regions 119 times."""
    from dew.algebra import fusion
    from dew.nn.kernels.generation import compile_only_gpus

    operands = _chained_types(384)
    first, second = compile_only_gpus("sm90", 2)
    before = set(fusion._traces)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        with refusals.certifying(first):
            jax.make_jaxpr(algebra.rewritten(chained, kernels=True))(*operands)
        held = {key: trace for key, (trace, _) in fusion._traces.items() if key not in before}
        with refusals.certifying(second):
            jax.make_jaxpr(algebra.rewritten(chained, kernels=True))(*operands)
    taken = {key: trace for key, (trace, _) in fusion._traces.items() if key not in before}
    assert held and taken.keys() == held.keys(), (held, taken)
    assert all(taken[key] is held[key] for key in held), (held, taken)


def test_a_program_rewritten_where_none_weighs_collects_its_regions_calls_into_a_later_weighing():
    """One program's trace (`chained`'s, the template named on an assumed H100) rewritten at its compile point
    (`algebra.rewritten_program`) where no weighing collects, then within one (`grouped_matmul.weighed_facts`)
    and within another: each rewrite within a weighing collects the calls its regions' written traces
    select into it, alike in both, as data (`grouped_matmul.Weighed`), never replaying the rewrite made where
    none collected, which collected none (each held trace keyed by the collections around it,
    `_cache.collectors_key`: the body's rewrite, a region's written trace, a marked span's)."""
    from dew.nn.kernels import grouped_matmul

    def weighed(closed) -> list:
        with grouped_matmul.weighed_facts() as found:
            algebra.rewritten_program(closed)
        return list(found)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        closed = jax.make_jaxpr(chained)(*_chained_types(896))
        algebra.rewritten_program(closed)
        first, second = weighed(closed), weighed(closed)
    assert first and first == second, (first, second)
    assert all(isinstance(each, grouped_matmul.Weighed) for each in first), first


def test_a_program_rewritten_within_a_block_reading_its_bindings_binds_each_of_its_alike_regions():
    """`chained`'s program rewritten at its compile point within a block reading the calls its traces bind
    (`grouped_matmul.weighed`: their templates' bindings, values of the trace that made them, which no held
    trace replays), then again within it, binds its written regions' calls again (its decisions held, its
    written traces made afresh there, `_cache.binding`, where the second took the first's held traces and
    bound nothing); and a program holding those regions twice over other rows binds the once-program's calls
    and its alike regions' again: each region's calls bound where it is written."""
    from dew.nn.kernels import grouped_matmul

    types = _chained_types(1152)

    def twice(x, w, bias, other, rows):
        return chained(x, w, bias, other), chained(rows, w, bias, other)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        once = jax.make_jaxpr(chained)(*types)
        with grouped_matmul.weighed() as calls:
            algebra.rewritten_program(once)
            first = len(calls)
            algebra.rewritten_program(once)
            again = len(calls) - first
        with grouped_matmul.weighed() as calls:
            algebra.rewritten_program(jax.make_jaxpr(twice)(*types, types[0]))
            both = len(calls)
    assert again and both == first + again, (first, again, both)


def test_a_biased_projection_traced_within_a_block_reading_its_bindings_binds_its_one_launch():
    """A Dense layer's biased projection (Dew's, its bias in the template's epilogue on an assumed H100,
    `projections.bias_hook`) traced cold within a block reading the calls its traces bind
    (`grouped_matmul.weighed`) binds and records one call, its launch's: the capability query asking whether
    the launch takes the bias (`gemm.epilogue_capable`) a probe, which binds and records nothing
    (`generation.probing`)."""
    from dew.nn.dense import Dense
    from dew.nn.kernels import grouped_matmul, tuning

    bf16 = jnp.bfloat16
    layer = Dense(320, dtype=bf16, param_dtype=bf16)

    def biased(x, kernel, bias):
        return layer.apply({"params": {"kernel": kernel, "bias": bias}}, x)

    types = (jax.ShapeDtypeStruct((640, 384), bf16), jax.ShapeDtypeStruct((384, 320), bf16),
             jax.ShapeDtypeStruct((320,), bf16))
    chosen = generation.chosen(grouped_matmul="mosaic")
    with (generation.assumed("sm90", interpreted=True), chosen, grouped_matmul.weighed() as calls,
          tuning.seen() as launched):
        jax.make_jaxpr(biased)(*types)
        bound = [kernel for _, kernel in calls if kernel == grouped_matmul.MosaicGmm.name]
    emitted = [each for each in launched if isinstance(each.op, grouped_matmul.MosaicGmm)]
    assert len(bound) == len(emitted) == 1, (bound, emitted)


def test_a_region_written_within_one_weighing_is_the_one_written_within_another():
    """A product region the pass writes with its consumers (`chained`'s, the template named on an assumed
    H100), traced within each of two separate weighings (`grouped_matmul.weighed_facts`), traces once: the
    second weighing reuses the first weighing's region bodies without re-tracing them (whereas a binding
    weighing traces fresh bodies), replays the same pricing facts, and emits the same rewritten program in
    both (rows 17965, 17977)."""
    from dew.algebra import terms
    from dew.nn.kernels import grouped_matmul
    from dew.nn.programs import called

    operands = _chained_types(1408)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        with grouped_matmul.weighed_facts() as first:
            first_closed = jax.make_jaxpr(algebra.rewritten(chained, kernels=True))(*operands)
        with grouped_matmul.weighed_facts() as second:
            second_closed = jax.make_jaxpr(algebra.rewritten(chained, kernels=True))(*operands)
        with grouped_matmul.weighed():
            fresh_closed = jax.make_jaxpr(algebra.rewritten(chained, kernels=True))(*operands)
    first_bodies = [body for eqn in first_closed.jaxpr.eqns if (body := called(eqn)) is not None]
    second_bodies = [body for eqn in second_closed.jaxpr.eqns if (body := called(eqn)) is not None]
    fresh_bodies = [body for eqn in fresh_closed.jaxpr.eqns if (body := called(eqn)) is not None]
    assert first_bodies and len(first_bodies) == len(second_bodies) == len(fresh_bodies)
    assert all(a is b for a, b in zip(first_bodies, second_bodies, strict=True))
    assert all(a is not b for a, b in zip(first_bodies, fresh_bodies, strict=True))
    assert first and first == second, (first, second)
    assert terms.jaxpr_digest(first_closed.jaxpr, in_process=True) == terms.jaxpr_digest(
        second_closed.jaxpr, in_process=True)


@pytest.mark.parametrize("written", ["a normed projection", "a product's input gradient and its consumers"])
def test_a_program_rewritten_within_a_block_reading_its_bindings_binds_the_launches_it_emits_alone(written):
    """A program rewritten at its compile point within a block reading the calls its traces bind
    (`grouped_matmul.weighed`) binds one call for each launch it emits, none of a trace taken for its types
    alone, which emits nothing: a model's norm on its fused kernel's path projected (`module_normed`: Dew's
    Pallas RMSNorm before the template's product on an assumed H100, its launch opened in place and probed
    in a trial, `fusion._opened_where_fused`, each region weighed for its decision), and a product's input
    gradient with its consumers in its hook (`hooked.written`: the region traced for its types, then again
    where it is written), each trace's calls bound where it is written alone (`_cache.bound_apart`)."""
    from dew.nn.kernels import gemm, grouped_matmul, tuning

    bf16, f32 = jnp.bfloat16, jnp.float32

    def normed(x, w):
        return module_normed(x, w, implementation="pallas")

    def pulled(x, w, dy, other, scale):
        _, pull = jax.vjp(lambda x: gemm.gemm(x, w, out_dtype=bf16, interpret_on_cpu=True), x)
        (dx,) = pull(dy)
        return ((dx.astype(f32) + other.astype(f32)) * scale[:, None]).astype(bf16)

    typed = {"a normed projection": (normed, ((384, 512, bf16), (512, 256, bf16))),
             "a product's input gradient and its consumers": (pulled, (
                 (320, 128, bf16), (128, 192, bf16), (320, 192, bf16), (320, 128, bf16), (320, f32)))}
    program, shapes = typed[written]
    types = tuple(jax.ShapeDtypeStruct(shape[:-1], shape[-1]) for shape in shapes)
    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        closed = jax.make_jaxpr(program)(*types)
        with grouped_matmul.weighed() as calls, tuning.seen() as launched:
            algebra.rewritten_program(closed)
            bound = [kernel for _, kernel in calls if kernel == grouped_matmul.MosaicGmm.name]
    emitted = [each for each in launched if isinstance(each.op, grouped_matmul.MosaicGmm)]
    assert emitted and len(bound) == len(emitted), (bound, emitted)


def test_a_region_written_under_a_block_setting_a_context_to_its_default_is_the_one_written_under_none():
    """A product region the pass writes with its consumers (`chained`'s, the template named on an assumed
    H100) is traced once across a plain trace and one inside a block setting a context its trace keys on to
    its default (`compiling.read_offline`: no compile for devices, which no block set reads alike), as a
    variable holding its default is keyed as unset (`options.trace_context`); keyed on its being set, a
    step's ladder of plans, some read offline, traced its 41 written regions 119 times."""
    from dew.algebra import fusion
    from dew.nn.kernels.templates import compiling

    operands = _chained_types(640)
    before = set(fusion._traces)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        jax.make_jaxpr(algebra.rewritten(chained, kernels=True))(*operands)
        held = {key: trace for key, (trace, _) in fusion._traces.items() if key not in before}
        with compiling.read_offline():
            jax.make_jaxpr(algebra.rewritten(chained, kernels=True))(*operands)
    taken = {key: trace for key, (trace, _) in fusion._traces.items() if key not in before}
    assert held and taken.keys() == held.keys(), (held, taken)
    assert all(taken[key] is held[key] for key in held), (held, taken)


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
        passed = _compare(layer, *operands)
    assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in passed)
    assert layer is not batched_cast or any(route.choice == "gemm_epilogue" and route.kernel == "fused"
                                            for route in passed)


def batched_product(x, w):
    """A product of rows held in two axes, nothing beside it."""
    return x @ w


@pytest.mark.parametrize("kept", ["an empty axis", "two meshes", "placed rows", "placed made rows"])
def test_a_product_no_region_holds_stays_as_written(kept):
    """A product of an empty axis, of operands typed on two Auto meshes of one device, or of rows held in
    several axes whose sequence axis is placed on an Explicit mesh's axis (its operand's, or the rows it makes
    alone: a layout's sequence parallelism), which no merge of its rows keeps, stays as written."""
    from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        if kept == "an empty axis":
            operands = (np.zeros((2, 3, 0), jnp.bfloat16), np.zeros((0, 4), jnp.bfloat16))
            _compare(batched_product, *operands)
            return
        if kept == "two meshes":
            typed = [jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=NamedSharding(
                AbstractMesh((1,), (name,), axis_types=(AxisType.Auto,)), PartitionSpec()))
                for shape, name in (((256, 512), "left"), ((512, 256), "right"))]
            assert (jax.eval_shape(algebra.rewritten(batched_product, kernels=True), *typed)
                    == jax.eval_shape(batched_product, *typed))
            return
        mesh = AbstractMesh((2,), ("sequence",), axis_types=(AxisType.Explicit,))
        placed = PartitionSpec(None, "sequence", None)
        rows = placed if kept == "placed rows" else PartitionSpec()

        def product(x, w):
            return jax.lax.dot_general(x, w, (((2,), (0,)), ((), ())), out_sharding=placed)

        whole = NamedSharding(mesh, PartitionSpec())
        typed = [jax.ShapeDtypeStruct((4, 32, 256), jnp.bfloat16, sharding=NamedSharding(mesh, rows)),
                 jax.ShapeDtypeStruct((256, 512), jnp.bfloat16, sharding=whole)]
        with jax.sharding.use_abstract_mesh(mesh):
            assert (jax.eval_shape(algebra.rewritten(product, kernels=True), *typed)
                    == jax.eval_shape(product, *typed))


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


def module_normed(x, w, implementation="xla"):
    """An RMSNorm's rows through a model's own norm on its XLA path (or its fused kernel's,
    `implementation`), projected."""
    from dew.nn.norms import rms_normalized

    return rms_normalized(x, w[:, 0], 1e-6, x.dtype, scale_offset=False, scale_after_cast=False,
                          fp32_statistics=True, implementation=implementation) @ w


@pytest.mark.parametrize("layer", [normed, normed_twice, module_normed], ids=lambda layer: layer.__name__)
@lowers("sm90")
def test_a_norms_normalization_runs_in_its_projections_prologue(layer):
    """An RMSNorm's normalization runs in each projection's prologue on an H100 naming the template, a model's
    norm opened in place, and the program holds check 1, gradients too."""
    from contract_support import normal_drawn

    sizes = (256, 512), (512, 256)
    shapes = tuple(jax.ShapeDtypeStruct(s, jnp.bfloat16) for s in sizes)
    leaves, tree = jax.tree.flatten(jax.eval_shape(layer, *shapes))
    operands = normal_drawn(5096, *sizes, dtype=jnp.bfloat16)
    cotangents = normal_drawn(5097, *(leaf.shape for leaf in leaves), dtype=jnp.bfloat16)

    def drawn(seed):
        return (*operands(seed), tree.unflatten(cotangents(seed)))

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        rewritten = algebra.rewritten(layer, kernels=True)
        with generation.routes() as found:
            jax.jit(rewritten).trace(*shapes)
        fused = [r for r in found if r.choice == "gemm_prologue" and r.kernel == "fused"]
        assert len(fused) == len(leaves), found
        assert_gradients(f"{layer.__name__} under the pass", rewritten, layer, drawn)


@lowers("sm90")
def test_a_norm_kernels_launch_is_read_as_its_projections_prologue():
    """A model's norm launched as its fused kernel on an H100 (the launch's body the kernel's, which the pass
    formed no region across: row 16710) is read by its statement, so its normalization runs in the
    projection's prologue as its XLA path's does (`module_normed`, whose program holds check 1 so)."""
    shapes = tuple(jax.ShapeDtypeStruct(s, jnp.bfloat16) for s in ((256, 512), (512, 256)))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), generation.routes() as found:
        jax.jit(algebra.rewritten(functools.partial(module_normed, implementation="pallas"),
                                  kernels=True)).trace(*shapes)
    assert [r for r in found if r.choice == "rms_norm" and r.kernel == "pallas"], found
    assert [r for r in found if r.choice == "gemm_prologue" and r.kernel == "fused"], found


def launched_twice(x, w, v, other):
    """One value's rows through two of a model's projections (`dense.plain_product`: the template's bound
    launch, its derivative the binder's), one's product scaled after it, the other's summed with `other`,
    both added: in reverse, the rows' cotangent is the sum of the two launches' input gradients."""
    from dew.nn.dense import plain_product

    product, numbers = plain_product(), (((2,), (0,)), ((), ()))
    rows = _batched(x)
    return product(rows, w, numbers) * jnp.bfloat16(2) + (product(rows, v, numbers) + _batched(other))


def launched_permuted(x, w, other):
    """A model's projection (`dense.plain_product`'s bound launch) over rows flattened from two axes, its
    product laid out by a permuting reshape (`dimensions`) before a sum: no laying back of its rows, whose
    order the permutation changes."""
    from dew.nn.dense import plain_product

    made = plain_product()(_batched(x).reshape(256, 512), w, (((1,), (0,)), ((), ())))
    return jax.lax.reshape(made, (2, 128, 256), dimensions=(1, 0)) + _batched(other)


def _stepped(layer, sizes, salt: int) -> None:
    """`layer`'s training step (its value and its operands' gradients) under the pass on an H100 naming the
    template holds check 1 against it as written, gradients too."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact, with_gradients

    stepped = with_gradients(layer)

    def wide(*arguments):
        # The truth in float64, which no template launch takes: XLA's products.
        with generation.chosen(grouped_matmul="xla"):
            return stepped(*(each.astype(jnp.float64) for each in arguments))

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        rewritten = algebra.rewritten(stepped, kernels=True)
        assert_as_exact(jax.jit(rewritten), jax.jit(stepped), normal_drawn(salt, *sizes, dtype=jnp.bfloat16),
                        f"{layer.__name__} under the pass", seeds=8, truth_fn=wide)


def narrowed_product(x, w):
    """A product of bf16 operands into float32 sums, narrowed to bf16 by its one reader."""
    return jnp.einsum("rk,ck->rc", x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def batch_summed_product(x, y):
    """A batched product of bf16 operands into float32 sums, summed over its batch and narrowed to bf16 (a
    transposed batched product's weight gradient)."""
    return jnp.einsum("brk,brc->bkc", x, y, preferred_element_type=jnp.float32).sum(0).astype(jnp.bfloat16)


@pytest.mark.parametrize(("layer", "truth", "sizes", "salt"), [
    (narrowed_product, lambda x, w: jnp.einsum("rk,ck->rc", x, w), ((64, 96), (48, 96)), 17001),
    (batch_summed_product, lambda x, y: jnp.einsum("brk,brc->kc", x, y), ((2, 64, 32), (2, 64, 48)), 17002)],
    ids=["narrowed", "batch summed"])
def test_a_product_xla_runs_takes_its_one_readers_batch_sum_and_narrowing(layer, truth, sizes, salt):
    """A product the pass leaves to XLA, its float32 sums of bf16 operands read by one sum over its batch
    dimension and one narrowing to bf16 (each XLA's kernel of its own beside a cuBLAS call, the custom-call
    boundaries' census), is written at the compile point as one JAX dot: the batch dimension contracted in it
    and its result stored in bf16 from its own preset's float32 sums (`programs.own_preset`); it holds check 1
    against the program as written."""
    from contract_support import normal_drawn
    from jax.extend.core import jaxpr_as_fun
    from reference_error import assert_as_exact

    program = algebra.rewritten_program(jax.make_jaxpr(layer)(*(
        jax.ShapeDtypeStruct(size, jnp.bfloat16) for size in sizes)))
    assert _dot_stages(program) == [("dot_general", "bfloat16")], _dot_stages(program)

    rewritten = jaxpr_as_fun(program)

    def wide(*operands):
        return truth(*(each.astype(jnp.float64) for each in operands))

    assert_as_exact(jax.jit(lambda *operands: rewritten(*operands)[0]), jax.jit(layer),
                    normal_drawn(salt, *sizes, dtype=jnp.bfloat16),
                    f"{layer.__name__} under the pass", seeds=8, truth_fn=wide)


def _dot_stages(program) -> list[tuple[str, str]]:
    """Each product, sum and convert `program` runs, with the dtype it makes, in order."""
    from dew.algebra.forms import aval
    from dew.nn.programs import equations

    return [(equation.primitive.name, str(aval(equation.outvars[0]).dtype))
            for equation in equations(program.jaxpr)
            if equation.primitive in (jax.lax.dot_general_p, jax.lax.reduce_sum_p,
                                      jax.lax.convert_element_type_p)]


def test_a_narrowed_products_tangent_past_the_pass_rounds_its_sum_once():
    """A narrowed product rewritten as it traces (`algebra.rewritten`: a JVP outside it differentiates the
    rewritten program) keeps its float32 sums and their one rounding: its tangent's two products are summed
    in float32 and rounded once, 1.015625 x 1.046875 - 1.0625 = 3/4096, where each product rounded to bf16
    first sums to zero."""
    x, w = (jnp.zeros((2, 2), jnp.bfloat16).at[0, 0].set(value) for value in (1.0, 1.046875))
    dx, dw = (jnp.zeros((2, 2), jnp.bfloat16).at[0, 0].set(value) for value in (1.015625, -1.0625))
    _, tangent = jax.jvp(algebra.rewritten(narrowed_product, kernels=True), (x, w), (dx, dw))
    assert float(tangent[0, 0]) == 3 / 4096, tangent


@pytest.mark.parametrize("kept", ["accurate forms", "explicit batch"])
def test_a_batch_summed_products_sum_is_contracted_by_the_runs_forms_and_placement(kept):
    """A batch-summed product at the compile point (`algebra.rewritten_program`) keeps its batch sum as
    written under the accurate forms, which reorder no sums (docs/design/algebra.md §1.4); its batch split on
    an Explicit mesh's axis on both operands, the batch contracted in its dot lands its sums where the sum
    placed them (JAX asks a split contraction's placement), its type the program's own."""
    from jax.sharding import AbstractMesh, AxisType, NamedSharding

    if kept == "accurate forms":
        shapes = tuple(jax.ShapeDtypeStruct(size, jnp.bfloat16) for size in ((2, 64, 32), (2, 64, 48)))
        with generation.run_precision(Numerics(forms="accurate")):
            program = algebra.rewritten_program(jax.make_jaxpr(batch_summed_product)(*shapes))
        assert ("reduce_sum", "float32") in _dot_stages(program), _dot_stages(program)
        return
    mesh = AbstractMesh((2,), ("data",), axis_types=(AxisType.Explicit,))
    placed = NamedSharding(mesh, P("data", None, None))
    shapes = (jax.ShapeDtypeStruct((2, 64, 32), jnp.bfloat16, sharding=placed),
              jax.ShapeDtypeStruct((2, 64, 48), jnp.bfloat16, sharding=placed))
    with jax.sharding.use_abstract_mesh(mesh):
        written = jax.make_jaxpr(batch_summed_product)(*shapes)
        program = algebra.rewritten_program(written)
    assert not [stage for stage in _dot_stages(program) if stage[0] == "reduce_sum"], _dot_stages(program)
    assert program.out_avals == written.out_avals, (program.out_avals, written.out_avals)


def momentum_updates(rate, *leaves):
    """An optimizer's update of three leaves written a leaf at a time, as `jax.tree.map` writes it: each
    leaf's moment decayed and its gradient added, its parameter moved against the moment by the rate every
    leaf reads, the step shrunk where the moment is large."""
    def updated(parameter, moment, gradient):
        moment = 0.9 * moment + gradient
        return parameter - rate * moment / (1.0 + jnp.abs(moment)), moment

    return [made for at in range(0, len(leaves), 3) for made in updated(*leaves[at:at + 3])]


def placed_momentum_updates(rate, *leaves):
    """`momentum_updates` of leaves an FSDP mesh splits along their first axis, each gradient placed as its
    parameter is, as a step places it (`transaction.placed_as`)."""
    from jax.sharding import PartitionSpec

    from dew.nn.sharding import constrained

    return momentum_updates(rate, *(constrained(each, PartitionSpec("fsdp")) if at % 3 == 2 else each
                                    for at, each in enumerate(leaves)))


def leaf_launches(jaxpr, within=False):
    """Each leaf-maps launch `jaxpr` runs (`leaves.leaf_maps`), at any depth: whether within a `shard_map`,
    and how many of its outputs it writes in place of its operands."""
    from jax.extend.core import jaxprs_in_params

    from dew.nn.programs import NATIVE_KERNELS

    for equation in jaxpr.eqns:
        named = equation.params.get("name_and_src_info", equation.params.get("name", ""))
        if equation.primitive in NATIVE_KERNELS and "leaf_maps" in str(named):
            yield within, len(equation.params.get("input_output_aliases", ()))
        for body in jaxprs_in_params(equation.params):
            yield from leaf_launches(body, within or equation.primitive.name == "shard_map")


@lowers("sm90")
@pytest.mark.parametrize("devices", [1, pytest.param(8, marks=pytest.mark.mesh(devices=8))],
                         ids=["one device", "fsdp"])
def test_an_updates_maps_alike_over_its_leaves_run_as_one_launch(devices):
    """An update written a leaf at a time runs on H100s as one launch over its leaves (`rows.leaves`), a leaf
    of whole chunks and two with a tail among them, no map left to XLA, and holds check 1 against the update
    as written: on one device (`momentum_updates`), and on each of an FSDP mesh's eight over its own shards
    of every leaf (`placed_momentum_updates`, the launch within `manual_map`, each map placed as its
    gradient), each map's outputs written in place of the arrays it reads last; and the same maps in a
    program returning their old leaves too as one launch at its end, holding only what it returns."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact

    from dew.nn.programs import entrywise

    update = momentum_updates if devices == 1 else placed_momentum_updates
    sizes = ((), *[(8192,)] * 3, *[(64, 104)] * 3, *[(8, 7, 50)] * 3)
    placed = (jax.set_mesh(jax.make_mesh((devices,), ("fsdp",), axis_types=(jax.sharding.AxisType.Auto,)))
              if devices > 1 else contextlib.nullcontext())
    shapes = [jax.ShapeDtypeStruct(size, jnp.float32) for size in sizes]

    def kept(*leaves):
        return update(*leaves), leaves

    with placed, generation.assumed("sm90"):
        # The same maps in a program returning their old leaves too, rewritten first: its launch writes over
        # none of them (over a placed gradient alone, a value the program makes for the maps), which the
        # update's own launch does not inherit.
        held = jax.make_jaxpr(algebra.rewritten(kept, kernels=True))(*shapes)
        rewritten = algebra.rewritten(update, kernels=True)
        assert_as_exact(jax.jit(rewritten), jax.jit(update), normal_drawn(16803, *sizes),
                        f"{update.__name__} under the pass", seeds=8)
        program = jax.make_jaxpr(rewritten)(*shapes)
    assert not [each for each in program.jaxpr.eqns if entrywise(each.primitive)], program
    # Each map's new parameter and moment written over its old ones: no second copy of the state.
    assert list(leaf_launches(held.jaxpr)) == [(devices > 1, 3 if devices > 1 else 0)], held
    assert list(leaf_launches(program.jaxpr)) == [(devices > 1, 6)], program


@lowers("sm90")
def test_an_updates_leaves_past_one_launchs_parameters_run_as_the_fewest_launches_holding_them():
    """An update over more leaves than one launch's parameters hold (`leaves.LAUNCH_PARAMETER_BYTES`, CUDA's
    kernel parameter space, which ptxas enforces: a step's update of a 40-layer MoE's leaves under expert and
    data parallelism) runs on H100s as the fewest launches of as many leaves each whose pointers it holds,
    no map left to XLA: the program the pass writes, which ptxas compiles where it holds no launch past
    them (the update's arithmetic each leaf's own, held by check 1 in its one-launch witness,
    `test_an_updates_maps_alike_over_its_leaves_run_as_one_launch`; a CPU's interpreter compiles a launch of
    hundreds of leaves past a task's half hour: 60 leaves in 10 s, 829 in none of 1,700)."""
    from dew.nn.programs import NATIVE_KERNELS, entrywise, equations

    # CUDA's kernel parameter space (12.1 on: 32,764 bytes) of eight-byte pointers, each leaf's three arrays
    # and two outputs a pointer each: ten leaves past what one launch holds, its own pointers aside.
    bound = 32764 // 8
    sizes = ((), *[(16,)] * 3 * (bound // 5 + 10))
    with generation.assumed("sm90"):
        rewritten = algebra.rewritten(momentum_updates, kernels=True)
        program = jax.make_jaxpr(rewritten)(*(jax.ShapeDtypeStruct(size, jnp.float32) for size in sizes))
    assert not [each for each in program.jaxpr.eqns if entrywise(each.primitive)]
    # Each launch's pointers its arrays and outputs and Triton's two: two launches, a leaf apart at most.
    pointers = [len(each.invars) + len(each.outvars) + 2 for each in equations(program.jaxpr)
                if each.primitive in NATIVE_KERNELS
                and "leaf_maps" in str(each.params.get("name_and_src_info", each.params.get("name", "")))]
    assert len(pointers) == 2 and max(pointers) - min(pointers) <= 5 and max(pointers) <= bound, pointers


def guarded_momentum_updates(rate, finite, *leaves, chosen=None):
    """`momentum_updates` each of whose new parameters and moments a step keeps only where it was `finite`,
    else the old one, leaf by leaf (`jnp.where`, a jit of JAX's own, as `transaction` keeps a step's
    state), by `chosen` where given."""
    def kept(new, old):
        return jnp.where(finite, new, old)

    return [(chosen or kept)(new, old) for at in range(0, len(leaves), 3)
            for new, old in zip(momentum_updates(rate, *leaves[at:at + 3]), (leaves[at], leaves[at + 1]),
                                strict=True)]


@lowers("sm90")
@pytest.mark.parametrize("placed", [False, True], ids=["plain", "placed"])
def test_an_updates_maps_kept_where_finite_open_the_choice_a_plain_call_makes(placed):
    """An update whose new parameters and moments a step keeps only where it was finite
    (`guarded_momentum_updates`: `jnp.where` of a flag, a jit of JAX's own) runs on H100s as one launch
    over its leaves, the choice opened within each leaf's map (`fusion.plain_call`) and the flag read as a
    word beside each leaf, each output written in place of an array its map reads last, two a leaf, and
    holds check 1 against the update as written; where the choice is a call stating its own placement (a
    jit's `out_shardings`), it stays outside each map, reading the old leaves past it, so no launch can
    write over them and the maps stay XLA's."""
    from contract_support import normal_draw
    from reference_error import assert_as_exact

    sizes = ((), (), *[(8192,)] * 3, *[(64, 104)] * 3, *[(8, 7, 50)] * 3)
    shapes = [jax.ShapeDtypeStruct((), jnp.float32), jax.ShapeDtypeStruct((), jnp.bool_),
              *(jax.ShapeDtypeStruct(size, jnp.float32) for size in sizes[2:])]
    choice = jax.jit(lambda new, old, finite: jnp.where(finite, new, old),
                     out_shardings=jax.sharding.make_single_device_sharding(jax.devices()[0]))

    def update(rate, finite, *leaves):
        def placed_choice(new, old):
            return choice(new, old, finite)

        return guarded_momentum_updates(rate, finite, *leaves, chosen=placed_choice if placed else None)

    def draw(seed):
        rate, *leaves = normal_draw([16803, seed], (), *sizes[2:])
        return rate, jnp.asarray(seed % 2 == 0), *leaves

    with generation.assumed("sm90"):
        rewritten = algebra.rewritten(update, kernels=True)
        if not placed:
            assert_as_exact(jax.jit(rewritten), jax.jit(update), draw, "an update kept where finite", seeds=8)
        program = jax.make_jaxpr(rewritten)(*shapes)
    assert list(leaf_launches(program.jaxpr)) == ([] if placed else [(False, 6)]), program


@lowers("sm90")
@pytest.mark.parametrize("barred", ["nothing", "its flag", "its state"])
def test_a_steps_guards_over_state_a_barrier_holds_stay_xlas(barred):
    """A step's guards keeping each leaf's new value where the step was finite and taken, else its old one
    (`jnp.where` twice, jits of JAX's own): over new values the maps make (each leaf doubled), one launch
    writes each in place of its leaf, its flag through an optimization barrier or not (a scalar, no leaf's
    state); over new values a barrier holds (`jax.lax.optimization_barrier`, as a step updating in its
    backward holds its state), no map reads them (`leaves._leaf_map`), and XLA's fusions read each leaf's
    where the barrier leaves it."""
    sizes = ((8192,), (64, 104), (8, 7, 50))

    def guarded(finite, taken, *leaves):
        made = [leaf * 2.0 for leaf in leaves]
        made = jax.lax.optimization_barrier(made) if barred == "its state" else made
        finite = jax.lax.optimization_barrier(finite) if barred == "its flag" else finite
        return [jnp.where(taken, jnp.where(finite, new, leaf), leaf) for new, leaf in zip(made, leaves,
                                                                                          strict=True)]

    flag = jax.ShapeDtypeStruct((), jnp.bool_)
    with generation.assumed("sm90"):
        program = jax.make_jaxpr(algebra.rewritten(guarded, kernels=True))(
            flag, flag, *(jax.ShapeDtypeStruct(size, jnp.float32) for size in sizes))
    assert list(leaf_launches(program.jaxpr)) == ([] if barred == "its state" else [(False, 3)]), program


@lowers("sm90")
def test_a_steps_adamw_update_kept_where_finite_runs_as_one_launch_written_in_place():
    """A step's AdamW update (`dew.optim.AdamW` as `OptimConfig` builds it, its gradients clipped by their
    global norm) of three leaves, each new parameter and moment kept only where the step was finite
    (`jnp.where` of a flag, a jit of JAX's own, as `transaction` keeps a step's state), runs on H100s as
    one launch over its leaves, the choice opened within each leaf's map: each old parameter and moment
    dies within it, so its three outputs are written in place of arrays it reads last; and holds check 1
    against the update as written."""
    import optax
    from contract_support import normal_draw
    from reference_error import assert_as_exact

    from dew.optim import AdamW, OptimConfig
    from dew.training.transaction import optimizer_update

    optimizer = OptimConfig(optimizer=AdamW(), lr=1e-3).build(None)
    params = {name: jax.ShapeDtypeStruct(size, jnp.float32)
              for name, size in {"a": (128, 64), "b": (64, 104), "c": (8, 7, 50)}.items()}
    leaves, tree = jax.tree.flatten((params, params, jax.eval_shape(optimizer.init, params)))

    def update(finite, *flat):
        params, gradients, state = jax.tree.unflatten(tree, flat)
        updates, moved = optimizer_update(optimizer, gradients, state, params)
        return jax.tree.leaves(jax.tree.map(lambda new, old: jnp.where(finite, new, old),
                                            (optax.apply_updates(params, updates), moved), (params, state)))

    def draw(seed):
        # Parameters, gradients and moments drawn (a second moment's magnitude), each count a step's.
        floats = iter(normal_draw([16803, seed], *(leaf.shape for leaf in leaves
                                                   if jnp.issubdtype(leaf.dtype, jnp.floating))))
        drawn = [jnp.abs(next(floats)) if jnp.issubdtype(leaf.dtype, jnp.floating)
                 else jnp.full(leaf.shape, seed + 1, leaf.dtype) for leaf in leaves]
        return jnp.asarray(seed % 2 == 0), *drawn

    shapes = [jax.ShapeDtypeStruct((), jnp.bool_), *leaves]
    with generation.assumed("sm90"):
        rewritten = algebra.rewritten(update, kernels=True)
        assert_as_exact(jax.jit(rewritten), jax.jit(update), draw, "AdamW kept where finite", seeds=8)
        program = jax.make_jaxpr(rewritten)(*shapes)
    assert list(leaf_launches(program.jaxpr)) == [(False, 3 * len(params))], program


def crossed_maps(first, second, shared=None):
    """Two maps alike over leaves a 2x2 mesh splits, each placed by its own constrained operand, `first`'s
    placement then `second`'s; both reading `shared` where given (one operand of their launch)."""
    from dew.nn.sharding import constrained

    def maps(x, y, u, v):
        u, v = constrained(u, first), constrained(v, second)
        return (x + u) * u, ((x if shared else y) + v) * v

    return maps


@lowers("sm90")
@pytest.mark.mesh(devices=4)
def test_maps_alike_placed_two_ways_each_read_their_own_shards():
    """Maps alike whose constraints place them two ways on a 2x2 mesh run as one launch reading each map's
    own placement: sharing an operand, the launch reads it at each map's placement (an operand at each) and
    computes as written; reading none, at each placement the same maps take, whichever they took first in
    the process (the written call's identity holds its placements)."""
    from contract_support import normal_drawn
    from jax.sharding import PartitionSpec
    from reference_error import assert_as_exact

    from dew.nn import programs

    rows, columns = PartitionSpec("fsdp", "tp"), PartitionSpec("tp", "fsdp")
    shapes = [jax.ShapeDtypeStruct((64, 64), jnp.float32)] * 4
    mesh = jax.make_mesh((2, 2), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)

    def mapped_specs(maps):
        # The placements the launch's map reads its arrays at (its whole operands aside).
        program = jax.make_jaxpr(algebra.rewritten(maps, kernels=True))(*shapes)
        return {each for equation in programs.equations(program.jaxpr)
                if equation.primitive.name == "shard_map"
                for each in equation.params["in_specs"] if each != PartitionSpec()}

    with jax.set_mesh(mesh), generation.assumed("sm90"):
        crossed = crossed_maps(rows, columns, shared=True)
        drawn = normal_drawn(16805, *(each.shape for each in shapes))
        assert_as_exact(jax.jit(algebra.rewritten(crossed, kernels=True)), jax.jit(crossed), drawn,
                        "maps sharing an operand placed two ways", seeds=8)
        placed = [mapped_specs(maps)
                  for maps in (crossed, crossed_maps(rows, rows), crossed_maps(columns, columns))]
    assert placed == [{rows, columns}, {rows}, {columns}], placed


def own_rate_steps(*leaves):
    """Leaves each stepped by its own bf16 rate, as a per-parameter learning rate steps them: a scalar each
    leaf reads its own of."""
    return [parameter - rate * gradient
            for parameter, gradient, rate in zip(leaves[0::3], leaves[1::3], leaves[2::3], strict=True)]


def own_offset_steps(*leaves):
    """Integer states each moved by its own int32 offset and doubled: a 32-bit scalar each leaf reads its
    own of, which no fp32 holds past 2^24."""
    return [(state + offset) * 2 for state, offset in zip(leaves[0::2], leaves[1::2], strict=True)]


@lowers("sm90")
def test_maps_alike_reading_their_own_scalars_run_as_one_launch():
    """Leaves stepped each by a scalar of its own run on an H100 as one launch over them, each scalar carried
    beside its leaf as a 32-bit word and restored bit for bit: bf16 rates (`own_rate_steps`) at check 1,
    int32 offsets (`own_offset_steps`) exactly, their words a normal float past 2^24, a NaN and a denormal."""
    from contract_support import normal_drawn
    from kernel_outputs import launched_outputs
    from reference_error import assert_as_exact

    shapes = ((8192,), (64, 104), (8, 7, 50))
    sizes = [size for shape in shapes for size in (shape, shape, ())]
    drawn = normal_drawn(16806, *sizes, dtype=jnp.bfloat16)
    rng = np.random.default_rng(16807)
    # Offsets whose words are a normal float past 2^24, a NaN and a denormal: each carried bit for bit.
    offsets = [2**29 + int(rng.integers(1, 2**20)), -int(rng.integers(1, 2**20)), int(rng.integers(1, 2**20))]
    integers = [part for shape, offset in zip(shapes, offsets, strict=True)
                for part in (jnp.asarray(rng.integers(-2**20, 2**20, shape), jnp.int32), jnp.int32(offset))]
    with generation.assumed("sm90"):
        rewritten = algebra.rewritten(own_rate_steps, kernels=True)
        assert_as_exact(jax.jit(rewritten), jax.jit(own_rate_steps), drawn, "own-rate steps under the pass",
                        seeds=8)
        launches = [label for label, _ in launched_outputs(rewritten, *drawn(0))]
        moved = algebra.rewritten(own_offset_steps, kernels=True)
        stepped = jax.jit(own_offset_steps)(*integers)
        for made, written in zip(jax.jit(moved)(*integers), stepped, strict=True):
            np.testing.assert_array_equal(made, written)
        launches += [label for label, _ in launched_outputs(moved, *integers)]
    assert len(launches) == 2 and all("leaf_maps" in label for label in launches), launches


@lowers("sm90")
def test_a_models_launched_projections_take_their_neighbours_forward_and_in_reverse():
    """A model's projections, each a bound launch of the template (row 16710: a training step's pass formed no
    region around one), take their neighbours on an H100 naming the template: differentiated, each region
    the pass weighs around a launch is fused into its epilogue, none left to XLA apart; the step holds check
    1, its gradients too."""
    with generation.routes() as found:
        _stepped(launched_twice, ((256, 512), (512, 256), (512, 256), (256, 256), (2, 128, 256)), 16710)
    epilogues = [route.kernel for route in found if route.choice == "gemm_epilogue"]
    assert epilogues and set(epilogues) == {"fused"}, found


@lowers("sm90")
def test_a_launched_products_permuted_rows_stay_in_their_order():
    """A launched projection's product a permuting reshape lays out (`launched_permuted`) is no laying back of
    its rows: the pass reads it as written, and the step holds check 1, its gradients too."""
    _stepped(launched_permuted, ((256, 512), (512, 256), (256, 256), (2, 128, 256)), 16711)


def named_gate(x, w, up):
    """A gate projection named for remat and its entrywise SwiGLU with `up` after it."""
    from jax.ad_checkpoint import checkpoint_name

    gate = checkpoint_name(x @ w, "gate_proj")
    return gate * jax.lax.logistic(gate) * up


def gated_mlp_product(x, w, up):
    """A model's marked SwiGLU after a named gate projection."""
    from jax.ad_checkpoint import checkpoint_name

    from dew.nn import activations

    return activations.gated_product("swiglu")(checkpoint_name(x @ w, "gate_proj"), up)


@lowers("sm90")
@pytest.mark.parametrize(("layer", "seed"), [(named_gate, 5098), (gated_mlp_product, 5101)],
                         ids=["named gate", "model gated product"])
def test_a_named_products_consumers_are_its_epilogue_its_name_the_launchs_residual(layer, seed):
    """Both gate spellings fuse the projection and hold check 1 through their gradients."""
    from contract_support import normal_drawn

    from dew.nn import derivative_kinds

    sizes = (256, 512), (512, 256), (256, 256)
    shapes = tuple(jax.ShapeDtypeStruct(size, jnp.bfloat16) for size in sizes)
    operands = normal_drawn(seed, *sizes, dtype=jnp.bfloat16)
    cotangent = normal_drawn(seed + 1, sizes[-1], dtype=jnp.bfloat16)

    def wide(x, w, up):
        return jax.nn.silu(x.astype(jnp.float64) @ w.astype(jnp.float64)) * up.astype(jnp.float64)

    rewritten = algebra.rewritten(layer, kernels=True)
    with generation.chosen(grouped_matmul="mosaic"):
        with generation.assumed("sm90"), generation.routes() as found:
            trace = jax.jit(rewritten).trace(*shapes)
        assert any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found), found
        assert not [eqn for eqn in trace.jaxpr.jaxpr.eqns if eqn.primitive is jax.lax.dot_general_p
                    or isinstance(eqn.params.get("kind"), derivative_kinds.Activation)]
        with generation.assumed("sm90", **({"interpreted": True} if layer is gated_mlp_product else {})):
            assert_gradients(f"{layer.__name__} under the pass", rewritten, layer,
                             lambda n: (*operands(n), *cotangent(n)),
                             truth=wide if layer is gated_mlp_product else None)


def gated_projection(gate, up, down):
    from dew.nn import activations

    return activations.gated_product("swiglu")(gate, up) @ down


def test_a_named_gated_prologue_runs_even_when_the_separate_activation_is_cheaper():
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
    _compare(product, gate, up)


def named_rows(x, w):
    """An exp2 of rows named for remat before it, then their product: a name on a prologue's value."""
    from jax.ad_checkpoint import checkpoint_name

    return jnp.exp2(checkpoint_name(x, "rows")) @ w


@pytest.mark.compiles_at_run(reason="a template's certification compiles its configs as the call traces, "
                                   "no check-1 site")
def test_a_name_on_a_products_rows_stays_outside_its_prologue():
    """A remat name bounds the prologue. The following exp2 still fuses. The launch is
    certified against a compile-only H100 and a config taken."""
    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16))
    [device] = generation.compile_only_gpus("sm90")
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), \
            refusals.certifying(device), generation.routes() as found:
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
        found = _compare(mapped, *operands)
        assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in found)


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
    """A fresh process reads both contexts' prices separately, including with x64 on: two contexts naming
    different launches each write their own program; a target unlike another in any of its facts (its L2's
    partitions among them) keys a price of its own."""
    import json

    from process_support import fresh

    from dew.algebra import fusion_prices
    from dew.nn.kernels.targets import TARGETS

    contexts = [{}] if x64 else [{}, {"grouped_matmul": "xla"}]
    first, second = (fresh(RESTARTED, json.dumps(contexts), cache_dir=tmp_path / "cache", platforms="cpu",
                           variables={"JAX_ENABLE_X64": str(int(x64))}) for _ in range(2))
    for named, made in first.items():
        assert made["weighed"] and not second[named]["weighed"], (first, second)
        assert second[named]["calls"] == made["calls"], (first, second)
    if not x64:
        plain, naming = first.values()
        assert plain["calls"] != naming["calls"], first
        h100 = TARGETS["sm90"]
        other = h100.replace(l2_partitions=(h100.l2_partitions or 1) + 1)
        assert fusion_prices._target(h100) != fusion_prices._target(other)


def attended(query, key, value):
    """Attention written by hand, its scores in fp32: a region recognition weighs (`recognize`)."""
    scores = jnp.einsum("bqhd,bkhd->bhqk", query, key) * 0.125
    weights = jax.nn.softmax(scores.astype(jnp.float32), -1).astype(query.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, value)


@pytest.mark.parametrize("case", ["written products", "declined products",
                                  "declined products in an x64 process", "attention by hand"])
def test_a_region_records_the_facts_its_trace_and_probes_read_wherever_it_is_lowered(case):
    """A second lowering reuses the first lowering's trace and decision for each region,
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
    """A mixed float16 and bfloat16 product through `dew.jit` computes exactly 2^17."""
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
    """A mixed float16 and bfloat16 product holds check 1 on H100 with Mosaic selected."""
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


def projected_with_a_float32_term(x, w, term):
    """A projection of rows held in batch and sequence axes, a float32 term of its product's shape added and
    the sum narrowed to bf16: a step-level product's epilogue (a hyper-connection's mixes' input gradient
    summed with the streams' other cotangents); a term held otherwise laid onto the rows by its reshape."""
    product = jnp.einsum("bsk,kn->bsn", x, w, preferred_element_type=jnp.float32)
    return (product + term.reshape(product.shape)).astype(jnp.bfloat16)


def projected_with_a_permuted_term(x, w, term):
    """`projected_with_a_float32_term` of a matrix term transposed onto the rows by its reshape."""
    product = jnp.einsum("bsk,kn->bsn", x, w, preferred_element_type=jnp.float32)
    return (product + jax.lax.reshape(term, product.shape, dimensions=(1, 0))).astype(jnp.bfloat16)


def projected_with_a_column_bias(x, w, bias):
    """`projected_with_a_float32_term` whose term is a float32 bias a column, as wide as its rows' sequence
    axis is long."""
    product = jnp.einsum("bsk,kn->bsn", x, w, preferred_element_type=jnp.float32)
    return (product + bias).astype(jnp.bfloat16)


def projected_over_a_scalar(x, w, scale):
    """`projected_with_a_float32_term` whose epilogue scales its product by a step's traced scalar's
    reciprocal formed in a call of its own (a jit's), which the launch's analysis runs inlined
    (`fused_gemm`'s consumer program)."""
    product = jnp.einsum("bsk,kn->bsn", x, w, preferred_element_type=jnp.float32)
    return (product * jax.jit(lambda scale: 0.5 / scale)(scale)).astype(jnp.bfloat16)


def projected_from_widened_rows(x, w, term):
    """A float32 projection at the highest precision of bf16 rows widened before it (a router's logits), its
    product bare, the third operand unread."""
    del term
    return jnp.einsum("bsk,kn->bsn", x.astype(jnp.float32), w, precision=jax.lax.Precision.HIGHEST)


def projected_with_its_matrix(x, w, term):
    """`projected_with_a_float32_term` whose term is its own matrix laid onto the rows, the third operand
    unread."""
    del term
    product = jnp.einsum("bsk,kn->bsn", x, w, preferred_element_type=jnp.float32)
    return (product + w.reshape(product.shape).astype(jnp.float32)).astype(jnp.bfloat16)


def projected_by_a_scale(x, w, scale):
    """`projected_with_a_float32_term` whose term scales its product: a float32 scale of each example or each
    position (`[B, 1, 1]`, `[1, S, 1]`), spread over the rows' other axis."""
    product = jnp.einsum("bsk,kn->bsn", x, w, preferred_element_type=jnp.float32)
    return (product * scale).astype(jnp.bfloat16)


def projected_flat_rows_with_a_column_bias(x, w, bias):
    """A projection of rows held in one axis (a flattened batch's), a column's bias added in float32 and the
    sum narrowed to bf16."""
    product = jnp.einsum("sk,kn->sn", x, w, preferred_element_type=jnp.float32)
    return (product + bias.astype(jnp.float32)).astype(jnp.bfloat16)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize(("axis_type", "term"), [("Auto", "rows"), ("Explicit", "rows"), ("Auto", "flat"),
                                                 ("Explicit", "rows in one axis"),
                                                 ("Explicit", "unit row bias"), ("Mixed", "rows in one axis"),
                                                 ("Sequence", "rows"), ("Sequence", "flat"),
                                                 ("Sequence", "flat batch"),
                                                 ("Explicit sequence", "rows"),
                                                 ("Explicit sequence", "example scale"),
                                                 ("Explicit sequence", "position scale"),
                                                 ("Auto", "permuted"), ("Auto", "its matrix"),
                                                 ("Auto", "column bias"), ("Auto", "scalar"),
                                                 ("Auto", "widened rows"), ("Auto", "widened 8-bit rows")])
def test_a_region_whose_rows_a_mesh_axis_splits_runs_on_each_devices_rows(axis_type, term):
    """An H100's projection with its epilogue at the compile point, its batch split by an fsdp axis the step
    leaves to the partitioner or places Explicit (a step-level product under fully sharded data parallelism),
    which no launch reads whole (the template's `placement`), is the template's on each device's 128 rows with
    its epilogue fused (`algebra.shards`: one map over the region, its matrix whole on each device; a term
    held flat laid onto the rows by its reshape, left outside the region (`fusion._row_forming`), split as the
    rows, where the launch takes the region), and computes as written, bit for bit; so does one whose term a
    reshape lays onto its rows transposed, the region mapped, or whose matrix is its term too; a column bias
    as wide as the rows' sequence axis is long is whole on each device, the region mapped; rows held in one
    axis, placed Explicit, a column bias as wide as they are many or a unit row's (`[1, C]`), the region
    mapped, its bias whole (`fusion.along_rows`), and on four devices of an Auto data axis beside the Explicit
    fsdp one, each device's 64 rows (`sharding.rows_on_mesh`, the one decision a router's logits and a model's
    projections read too); rows on four devices of an Explicit data axis splitting their batch beside a
    sequence one splitting their sequence, Auto or Explicit (a placement no flattening of the whole rows
    keeps), each device's 64 rows, mapped as they are held and laid flat within the map
    (`fusion.LaidRows.local`), a term held flat (`[B * S * C]`, `[B, S * C]`) laid onto them by its reshape
    before the map; an epilogue scaling by a traced scalar's reciprocal formed in a call, which the launch's
    analysis runs inlined under the map's own mesh (`programs.bound`), the region mapped; and a B300's bare
    fp32 product of bf16 or 8-bit rows widened before it reads them narrow, one part of them (its widening the
    launch's prologue, `fused_gemm.Analysis.widened`, its selector deciding it alone), the region mapped.
    Rewritten as it traces, which a derivative may follow, it is not mapped: its transpose would round the
    matrix's gradient on each device before pooling them, and its gradients are the program's as written."""
    from flax import linen as nn
    from jax.extend.core import jaxpr_as_fun
    from jax.sharding import AxisType, NamedSharding

    from dew.mesh import DEFAULT_RULES, spec_axes
    from dew.nn.kernels import projections, tuning
    from dew.nn.programs import equations
    from dew.nn.sharding import automatic_axes
    from dew.training import MeshSpec

    # Mixed: four devices, an Auto data axis beside an Explicit fsdp one, both splitting whole rows;
    # Sequence: an Explicit data axis splitting the batch beside an Auto or Explicit sequence axis.
    meshes = {"Mixed": MeshSpec(fsdp=2, explicit=("fsdp",)),
              "Sequence": MeshSpec(sequence=2, explicit=("data",)),
              "Explicit sequence": MeshSpec(sequence=2, explicit=("data", "sequence"))}
    placed = {"Sequence": P("data"), "Explicit sequence": P("data", "sequence")}
    mesh = (meshes[axis_type].build(jax.devices()[:4]) if axis_type in meshes else
            jax.make_mesh((2,), ("fsdp",), axis_types=(getattr(AxisType, axis_type),),
                          devices=jax.devices()[:2]))
    x, w, _, drawn = draw()
    rows = None if axis_type == "Auto" else NamedSharding(mesh, placed.get(axis_type, P("fsdp")))
    layer = {"permuted": projected_with_a_permuted_term, "its matrix": projected_with_its_matrix,
             "scalar": projected_over_a_scalar, "column bias": projected_with_a_column_bias,
             "widened rows": projected_from_widened_rows, "widened 8-bit rows": projected_from_widened_rows,
             "rows in one axis": projected_flat_rows_with_a_column_bias,
             "example scale": projected_by_a_scale, "position scale": projected_by_a_scale,
             "unit row bias": projected_flat_rows_with_a_column_bias}.get(term, projected_with_a_float32_term)
    added = drawn.astype(jnp.float32)
    if term in ("rows", "flat", "flat batch"):
        added = added.reshape({"rows": (2, 128, 256), "flat": (-1,), "flat batch": (2, -1)}[term])
    if term == "its matrix":
        x, w = x[:, :256].astype(jnp.float32), drawn.astype(jnp.float32)
    if term == "column bias":
        w, added = w[:, :128], added[0, :128]
    if term == "scalar":
        added = jnp.float32(4.0)
    if term.startswith("widened"):
        w = w.astype(jnp.float32)
    if term == "widened 8-bit rows":
        x = x.astype(jnp.float8_e5m2)
    operands = (jax.device_put(x.reshape(2, 128, -1), rows), w, jax.device_put(added, rows))
    if term in ("rows in one axis", "unit row bias"):
        bias = draw()[2]
        operands = (jax.device_put(x, rows), w, bias if term == "rows in one axis" else bias[None])
    if term.endswith("scale"):
        # Each example's scale placed as its batch is, each position's as its sequence is.
        example = term == "example scale"
        scale = added[:2, 0].reshape(2, 1, 1) if example else added[0, :128].reshape(1, 128, 1)
        operands = (operands[0], w, jax.device_put(scale, NamedSharding(
            mesh, P("data") if example else P(None, "sequence"))))
    # Widened rows on a B300, whose launches multiply an fp32 product as its operands' bf16 parts.
    with (jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES),
          generation.assumed("sm103" if term.startswith("widened") else "sm90"),
          generation.chosen(grouped_matmul="mosaic")):
        closed = jax.make_jaxpr(layer)(*operands)
        with generation.routes() as found, tuning.seen() as launches:
            program = algebra.rewritten_program(closed)
        assert_equal(jax.jit(jaxpr_as_fun(program))(*operands), jax.jit(layer)(*operands))

        def gradient(fn):
            return jax.jit(jax.grad(lambda *given: fn(*given).astype(jnp.float32).sum(), argnums=1))

        assert_equal(gradient(algebra.rewritten(layer, kernels=True))(*operands), gradient(layer)(*operands))
        if axis_type != "Auto" and term == "rows in one axis":
            # A router's logits and a model's projection rows read the one decision (`moe.Router.routed`,
            # `projections.shard_placement`): every active axis splitting whole rows, Auto and Explicit,
            # an Explicit one past the first two row dimensions too (a router's `[B, H, W, D]` on `W`).
            for shape, spec in (((4, 64, 8), P("fsdp")), ((4, 2, 64, 8), P(None, None, "fsdp"))):
                split = projections.rows_split(jax.ShapeDtypeStruct(shape, jnp.float32,
                                                                    sharding=NamedSharding(mesh, spec)))
                assert split is not None and set(spec_axes(split)) == set(automatic_axes()), (spec, split)
    if term.startswith("widened"):
        # Each device's launches count its bf16 or 8-bit rows one part, computed in fp32: their terms walk
        # the rows once for each of the matrix's three parts, never against a widened copy's three parts.
        tokens = [observed.arguments.arguments["tokens"].shape for observed in launches
                  if "tokens" in observed.arguments.arguments]
        assert {rows for rows, _ in tokens} == {128}, tokens
        assert sum(depth for _, depth in tokens) == 3 * x.shape[-1], tokens
    if term in ("rows", "flat", "flat batch", "permuted", "column bias", "scalar", "widened rows",
                "widened 8-bit rows", "rows in one axis", "unit row bias", "example scale", "position scale"):
        assert any(equation.primitive.name == "shard_map" for equation in equations(program.jaxpr))
    if term in ("rows", "flat", "flat batch", "permuted", "column bias", "rows in one axis", "unit row bias",
                "example scale", "position scale"):
        assert any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found), found
        rows_read = {observed.arguments.arguments["tokens"].shape[0] for observed in launches
                     if "tokens" in observed.arguments.arguments}
        assert rows_read == {x.shape[0] // mesh.devices.size}, launches


def exact_products_over_a_scalar(x, scale, *matrices):
    """Float32 projections at the highest precision of bf16 rows widened before them (routers' logits,
    `moe.Router.logits`), each dividing its product by a step's traced scalar (a temperature)."""
    wide = x.astype(jnp.float32)
    return [jnp.einsum("bsk,kn->bsn", wide, w, precision=jax.lax.Precision.HIGHEST) / scale
            for w in matrices]


def narrow_products_over_a_scalar(x, scale, *matrices):
    """Projections of bf16 rows by bf16 matrices into float32, each dividing its product by a step's traced
    scalar: the rows read by the product as its map holds them, no operation between."""
    return [jnp.einsum("sk,kn->sn", x, w, preferred_element_type=jnp.float32) / scale for w in matrices]


@pytest.mark.parametrize("placed", ["set mesh", "map alone", "map alone on fewer SMs", "unchecked map",
                                    "nested map"])
def test_a_per_device_launch_reading_a_scalar_lowers_for_compile_only_gpus(placed):
    """B300 float32 projections at the highest precision whose epilogues divide by a traced scalar
    (`exact_products_over_a_scalar`, three matrices' widths) in a step's own map over the fsdp axis of two
    compile-only B300s (a router's, `moe.Router.counted`), lowered at the compile point (`dew.jit`) as a
    run's start certifies them afresh: each the template's on the map's rows as its operands' bf16 parts,
    a launch a term (`gemm._in_parts`: a matrix too narrow for a joined walk to pay), its epilogue in the
    last's. Each launch past a block's first few ships to a lowering worker
    (`templates.lowering_workers`), whose identity of it traces the epilogue at its sides' types, the
    scalar typed on the map's manual mesh: within the map's context, as the call's own trace took it
    (`programs.within_map`), never under the step's own, each operand varying as the call's
    (`replay.as_mapped`): each shipped launch's recipe pickled, no raise, no fallback to the process's own
    thread; each kernel a worker lowered read back by the process under that kernel's own key, and each the
    process kept already read by the worker under the process's key. On the mesh set as JAX's concrete one,
    or the map alone (on B300s of fewer multiprocessors than the canonical one's too, which the captured
    launches' replay and the workers both lower over, never the generation's canonical GPU), or a map
    checking no variance (`check_vma=False`, which certification replays as its
    call's trace recorded it), or one checking none within the fsdp map's check (bf16 projections reading the
    rows as the outer map holds them, varying over fsdp still, which certification seeds at its map's
    boundary, the launch traced under the call's own check), each of rows of its own (which one process
    names apart from another's), named in the context its call's were."""
    from jax.sharding import NamedSharding
    from kernel_compile import certifying_aside_afresh, compiling_for

    import dew
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.templates import kept_lowerings
    from dew.training import MeshSpec

    fewer = {"multiprocessors": 144} if placed == "map alone on fewer SMs" else {}
    mesh = MeshSpec(fsdp=2).build(compile_only_gpus("sm103", 2, **fewer))
    whole = NamedSharding(mesh, P())
    rows = {"set mesh": 128, "map alone": 192, "map alone on fewer SMs": 384, "unchecked map": 256,
            "nested map": 320}[placed]
    nested = placed == "nested map"
    # As many launches past the block's first few as start the lowering workers (`lowering_workers.STARTING`):
    # the float32 products two bf16 parts each over three widths, the nested map's bf16 ones one over four.
    widths = (32, 48, 64, 96) if nested else (32, 48, 64)
    typed = (jax.ShapeDtypeStruct((2 * rows, 512) if nested else (2, rows, 512), jnp.bfloat16,
                                  sharding=NamedSharding(mesh, P("fsdp"))),
             jax.ShapeDtypeStruct((), jnp.float32, sharding=whole),
             *(jax.ShapeDtypeStruct((512, width), jnp.bfloat16 if nested else jnp.float32, sharding=whole)
               for width in widths))
    # On the mesh's concrete devices, as a run's start lowers (`jax.set_mesh`), each launch certified on
    # the mesh its program's call runs on; or the map alone naming its mesh, none set around it, each
    # certified on the map's abstract mesh over compile-only GPUs of its kind, set as no concrete mesh
    # (`report._certifying_placement`). `jax.set_mesh` sets the mesh as it is made: made within the block,
    # after `compiling_for`, whose exit would restore it past the block if made first.
    around = (contextlib.nullcontext if placed.startswith("map alone")
              else functools.partial(jax.set_mesh, mesh))
    with (compiling_for("sm103", mesh), around(),
          certifying_aside_afresh(mesh.devices.flat[0]) as told, generation.chosen(grouped_matmul="mosaic"),
          generation.routes() as found, kept_lowerings.watched() as ledger):
        mapped = functools.partial(jax.shard_map, mesh=mesh, out_specs=P("fsdp"),
                                   in_specs=(P("fsdp"), *(P(),) * (1 + len(widths))))
        if nested:
            within = jax.shard_map(narrow_products_over_a_scalar, in_specs=P(), out_specs=P(),
                                   axis_names={"tensor"}, check_vma=False)
            program = mapped(within, axis_names={"fsdp"})
        else:
            program = mapped(exact_products_over_a_scalar, check_vma=placed != "unchecked map")
        dew.jit(program).lower(*typed)
    assert any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found), found
    # Each launch past the block's first few (a later region's scalar epilogue's among them) shipped, its
    # recipe pickled, lowered by a worker: none raised, none unkeyed, none fell back to the process's own
    # thread. Each kernel a worker made read back by the process under that kernel's own key; each it read
    # where the process's directory held it one the process lowered or read under that key itself.
    assert told["workers/shipped"] and not told["workers/unshipped"] and not told["workers/failed"], told
    assert not (told["workers/unkeyed"] or told["lowerings/unkeyed"] or told["lowerings/unshared"]), told
    assert ledger.made | ledger.taken, (told, ledger)
    assert ledger.made <= ledger.read and ledger.taken <= ledger.read | ledger.kept, (told, ledger)


def _collapsed_read(streams, pre, scale):
    """A hyper-connection read's norm in bf16 (`norm_swiglu.collapsed_rms_norm`), XLA's its portable form
    (`_portable_read`)."""
    from dew.nn.kernels import norm_swiglu
    from dew.nn.sharding import RESIDUAL

    return norm_swiglu.collapsed_rms_norm(streams, pre, scale, 1e-6, jnp.bfloat16, offset=True,
                                          after_cast=False, axes=RESIDUAL, portable=_portable_read)


def _portable_read(streams, pre, scale, dtype=jnp.bfloat16):
    """`_collapsed_read`'s arithmetic as XLA computes it (`norms.collapsed_rms_normalized`), no launch, its
    outputs in `dtype` (float64 for a check-1 truth)."""
    from dew.nn import norms

    return norms.collapsed_rms_normalized(streams, pre, scale, 1e-6, dtype, scale_offset=True,
                                          scale_after_cast=False, fp32_statistics=True, implementation="xla")


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("gate", ["per stream", "permuted"])
def test_a_read_norms_reverse_takes_its_streams_cotangents_consumers_in_its_hook(gate):
    """A hyper-connection read's norm (`norm_swiglu.collapsed_rms_norm`, interpreted as an H100 runs it) on
    two devices splitting its tokens, each device's own rows (`sharding.on_shards`), differentiated through
    its compile point (`dew.jit`): its streams' cotangent's consumers (widened, the residual streams'
    cotangent added, a gate a token's stream spread over the features, narrowed) run in its reverse launch's
    hook (`hooked.written`), the residual cotangent and the gate each a side of it, and compute the step as
    written (`jax.jit`: the reverse, then its consumers), bit for bit. A gate a reshape lays onto the
    streams transposed (`lax.reshape`'s `dimensions`), each token's and stream's its own, is read as that
    reshape made it: as many tokens as streams, a gate read as the array it transposed is of the streams'
    shape and moves the outputs."""
    from flax import linen as nn
    from jax.sharding import NamedSharding

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import norm_swiglu, tuning
    from dew.training import MeshSpec

    bf16, f32 = jnp.bfloat16, jnp.float32

    def step(streams, pre, scale, residual, weights):
        outputs, pull = jax.vjp(lambda each: _collapsed_read(each, pre, scale), streams)
        (dstreams,) = pull(outputs)
        # Each token's gate a stream, spread over the features as written (a broadcast of it laid onto the
        # streams with a unit axis), or laid by a reshape that transposes the tokens and streams first.
        unit = (weights[..., None] if gate == "per stream"
                else jax.lax.reshape(weights, (*weights.shape, 1), dimensions=(0, 2, 1)))
        laid = jnp.broadcast_to(unit, dstreams.shape)
        return ((dstreams.astype(f32) + residual.astype(f32)) * laid).astype(bf16)

    streamed = (2, 4, 4, 256)
    keys = jax.random.split(jax.random.key(17191), 4)
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
    whole = NamedSharding(mesh, P())
    # Each token's and stream's gate its own, 1 to 4.875 in eighths.
    operands = tuple(jax.device_put(each, whole) for each in (
        jax.random.normal(keys[0], streamed).astype(bf16),
        jax.nn.sigmoid(jax.random.normal(keys[1], streamed[:3])),
        0.7 + 0.2 * jax.random.normal(keys[2], streamed[3:]),
        jax.random.normal(keys[3], streamed).astype(bf16),
        1 + jnp.arange(math.prod(streamed[:3]), dtype=f32).reshape(streamed[:3]) / 8))
    with (generation.assumed("sm90", interpreted=True), jax.set_mesh(mesh),
          nn.logical_axis_rules(DEFAULT_RULES)):
        with tuning.seen() as launches:
            hooked = dew.jit(step)(*operands)
        written = jax.jit(step)(*operands)
    sides = {each.arguments.arguments["side_parts"] for each in launches
             if isinstance(each.op, norm_swiglu.RmsBackward) and each.arguments.arguments.get("cotangent")}
    assert {len(roles) for roles in sides} == {2}, sides
    assert_equal(hooked, written)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("placed", ["one device", "tokens split"])
@pytest.mark.parametrize("gate", ["a token's", "a batch's"])
def test_a_reverses_rows_read_by_batch_and_sequence_take_their_consumers_in_its_hook(gate, placed):
    """A pre-norm seam over a decoder's tokens flattened to rows (`norm_swiglu.stream_rms_norm` over
    `[batch * sequence, hidden]`, interpreted as an H100 runs it), differentiated through its compile point
    (`dew.jit`): its stream's cotangent read back as `[batch, sequence, hidden]` (a flattened product's rows'
    view, as `projections.product` lays a decoder projection's), a residual cotangent added and gated, runs
    in its reverse launch's hook (`views.row_view`): the residual a side laid by the rows, a token's gate
    (`[batch, sequence, 1]`) too, a batch's (`[batch, 1, hidden]`, spanning some of the rows alone) left as
    written after it; on two devices splitting the tokens, each device's own rows. The step computes as
    written (`jax.jit`), bit for bit."""
    from flax import linen as nn
    from jax.sharding import NamedSharding
    from test_norm_swiglu import fused_seam

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import norm_swiglu, tuning
    from dew.training import MeshSpec

    bf16, f32 = jnp.bfloat16, jnp.float32
    batch, sequence, hidden = 2, 8, 256
    split = placed == "tokens split"
    seam = fused_seam(1e-6, bf16, offset=True, after_cast=False,
                      axes=("activation_batch", "activation_embed") if split else None)

    def step(x, branch, scale, residual, weights):
        outputs, pull = jax.vjp(lambda x: seam(x, branch, scale), x)
        (dx,) = pull(outputs)
        viewed = dx.reshape(batch, sequence, hidden)
        return ((viewed.astype(f32) + residual.astype(f32)) * weights).astype(bf16)

    keys = jax.random.split(jax.random.key(17634), 5)
    rows = (batch * sequence, hidden)
    gated = (batch, sequence, 1) if gate == "a token's" else (batch, 1, hidden)
    operands = (jax.random.normal(keys[0], rows).astype(bf16), jax.random.normal(keys[1], rows).astype(bf16),
                0.7 + 0.2 * jax.random.normal(keys[2], (hidden,)),
                jax.random.normal(keys[3], (batch, sequence, hidden)).astype(bf16),
                1 + jax.random.randint(keys[4], gated, 0, 32).astype(f32) / 8)
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2]) if split else None
    if mesh is not None:
        operands = tuple(jax.device_put(each, NamedSharding(mesh, P())) for each in operands)
    with (generation.assumed("sm90", interpreted=True), nn.logical_axis_rules(DEFAULT_RULES),
          contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        with tuning.seen() as launches:
            hooked = dew.jit(step)(*operands)
        written = jax.jit(step)(*operands)
    # Each hooked reverse's sides (`formed_rows.Cotangent.sides`, a row's own side its rows' tiles), the
    # cotangent hook as its launch holds it prepared (`tuning.Prepared`, its source the hook).
    sides = {len(getattr(cotangent, "source", cotangent).sides) for each in launches
             if isinstance(each.op, norm_swiglu.RmsBackward)
             and (cotangent := each.arguments.arguments.get("cotangent")) is not None}
    assert sides == ({2} if gate == "a token's" else {1}), sides
    assert_equal(hooked, written)


def test_a_seams_reverse_for_its_weight_alone_takes_no_hook():
    """A pre-norm seam (`norms.stream_rms_normalized`, its kernel's, a residual branch beside its stream) of
    one token's features, differentiated through its compile point (`dew.jit`) for its weight alone on a
    compile-only B200: its reverse's first result is the weight's gradient, of the stream's own shape and no
    stream's cotangent, so the scalar multiple of it after the reverse runs as written, never as a hook on
    the stream's cotangent the launch would apply in its place (`hooked._spanned_pullback`: the pullback's
    live operands)."""
    from flax import linen as nn
    from jax.sharding import NamedSharding
    from kernel_compile import compiling_for

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn import norms
    from dew.nn.kernels import norm_swiglu, tuning
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.training import MeshSpec

    bf16, f32 = jnp.bfloat16, jnp.float32

    def step(x, branch, scale):
        def loss(scale):
            stream, normed = norms.stream_rms_normalized(x, branch, scale, 1e-6, bf16, scale_offset=False,
                                                         scale_after_cast=False, fp32_statistics=True,
                                                         implementation="pallas")
            return jnp.sum(jnp.asarray(stream, f32)) + jnp.sum(jnp.asarray(normed, f32))

        return jax.grad(loss)(scale) * 2.0

    mesh = MeshSpec().build(compile_only_gpus("sm100", 1))
    typed = tuple(jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, P()))
                  for shape, dtype in (((256,), bf16), ((256,), bf16), ((256,), f32)))
    with compiling_for("sm100", mesh), nn.logical_axis_rules(DEFAULT_RULES), tuning.seen() as launches:
        dew.jit(step).trace(*typed)
    reverses = [each.arguments.arguments for each in launches if isinstance(each.op, norm_swiglu.RmsBackward)]
    assert reverses and not [arguments for arguments in reverses if arguments.get("cotangent")], reverses


@pytest.mark.parametrize(("grouped", "scaled"), [(False, False), (True, False), (False, True)],
                         ids=["dense", "grouped", "dense, scaled by its rows"])
def test_a_products_matrix_gradients_update_runs_in_its_kernel_gradients_launch(grouped, scaled):
    """A product (`gemm.gemm`, an H100's launch interpreted) differentiated for its matrix through its compile
    point (`dew.jit`): the update after its kernel gradient (another layer's gradient of the shared matrix
    added, a moment decayed by a scalar, a step's flag selecting through `jnp.where`) runs as the kernel
    gradient's epilogue (`Realization.hooked_operands`, the matrix's), the cast of the other gradient and the
    moment's decay computed there from what they read (`hooked._lifted`: the other gradient read in bf16),
    each scalar a side of no dimension (`hooked_scalars`, a value a column as the launch stages it), and
    computes the step as written (`jax.jit`: the gradient stored, then its update), bit for bit, every sum
    and product exact; and scaled by a value a row of the matrix (`row_scale[:, None]`), a side the launch
    spreads over its tile as it does a rows' cotangent's (`hooks.spread`)."""
    import dew
    from dew.nn.kernels import gemm, grouped_matmul, tuning

    bf16, f32 = jnp.bfloat16, jnp.float32
    rows, depth, width = 256, 128, 192
    sizes = np.array([128, 128], np.int32) if grouped else None
    shape = (2, depth, width) if grouped else (depth, width)
    rng = np.random.default_rng(17551)

    def small(shape, dtype):
        return jnp.asarray(rng.integers(-2, 3, shape), dtype)

    operands = (small((rows, depth), bf16), small(shape, bf16), small((rows, width), bf16),
                small(shape, bf16), small(shape, f32), f32(0.875), f32(0.125), jnp.zeros((), jnp.bool_),
                small((depth,), f32))

    def step(x, w, dy, other, moment, decay, rate, first, row_scale):
        _, pull = jax.vjp(lambda w: gemm.gemm(x, w, sizes, out_dtype=bf16, interpret_on_cpu=True), w)
        (dw,) = pull(dy)
        gradient = jax.lax.convert_element_type(dw, f32) + other.astype(f32)
        if scaled:
            gradient = gradient * row_scale[:, None]
        return jnp.where(first, gradient, moment * decay + gradient * rate)

    with generation.assumed("sm90", interpreted=True):
        with tuning.seen() as launches:
            hooked = dew.jit(step)(*operands)
        written = jax.jit(step)(*operands)
    read = [sorted((str(each.dtype), each.ndim) for each in launch.arguments.arguments["epilogue_operands"])
            for launch in launches if isinstance(launch.op, grouped_matmul.MosaicTgmm)
            and launch.arguments.arguments.get("epilogue_operands")]
    # The other gradient in bf16 and the moment, each the matrix's; the decay, the rate and the flag a value a
    # column; the row scale a value a row.
    matrix = len(shape)
    expected = sorted([("bfloat16", matrix), ("float32", matrix), ("float32", 1), ("float32", 1),
                       ("int32", 1), *([("float32", 1)] if scaled else [])])
    assert read and all(each == expected for each in read), read
    np.testing.assert_array_equal(np.asarray(hooked), np.asarray(written))


def test_a_products_input_gradient_scaled_by_a_broadcast_takes_its_hook_beside_a_live_matrix_gradient():
    """A product (`gemm.gemm`, an H100's launch interpreted) differentiated in both its operands through its
    compile point (`dew.jit`), its input gradient scaled by a scale broadcast over it as the program writes
    it and its kernel gradient read by a moment's update: the input gradient's consumers run in its launch,
    the scale its side as its launch reads one (a broadcast's, never a scalar its rows' launch refuses:
    `Realization.hooked_scalars`, the matrix's alone), each operand's candidate walked through the launch's
    admission (`hooked.written`), and the step computes as written (`jax.jit`), bit for bit."""
    import dew
    from dew.nn.kernels import gemm, grouped_matmul, tuning

    bf16, f32 = jnp.bfloat16, jnp.float32
    rows, depth, width = 256, 128, 192
    rng = np.random.default_rng(17752)

    def small(shape, dtype):
        return jnp.asarray(rng.integers(-2, 3, shape), dtype)

    operands = (small((rows, depth), bf16), small((depth, width), bf16), small((rows, width), bf16),
                small((depth, width), f32), f32(0.5))

    def step(x, w, dy, moment, scale):
        _, pull = jax.vjp(lambda x, w: gemm.gemm(x, w, out_dtype=bf16, interpret_on_cpu=True), x, w)
        dx, dw = pull(dy)
        read = (dx.astype(f32) * jnp.broadcast_to(scale, dx.shape)).astype(bf16)
        return read, moment * 0.875 + dw.astype(f32) * 0.125

    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        with tuning.seen() as launches:
            hooked = dew.jit(step)(*operands)
        written = jax.jit(step)(*operands)
    inputs = [launch for launch in launches if isinstance(launch.op, grouped_matmul.MosaicGmm)
              and launch.arguments.arguments.get("epilogue_operands")]
    assert inputs, launches
    for got, expected in zip(jax.tree.leaves(hooked), jax.tree.leaves(written), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


def test_a_products_moment_update_runs_in_its_kernel_gradients_launch_beside_the_weight_it_steps():
    """A product (`gemm.gemm`, an H100's launch interpreted) differentiated for its matrix through its compile
    point (`dew.jit`), the step returning both a moment's update of the matrix's gradient and the matrix
    stepped by it: the launch stores one result, so the region taking every consumer (two results) is refused
    and the next one walked (`hooked.written`) takes the moment's update alone, the moment its side, as the
    kernel gradient's epilogue, the matrix's step after it as written; the step computes as written
    (`jax.jit`), bit for bit."""
    import dew
    from dew.nn.kernels import gemm, grouped_matmul, tuning

    bf16, f32 = jnp.bfloat16, jnp.float32
    rows, depth, width = 256, 128, 192
    rng = np.random.default_rng(17753)

    def small(shape, dtype):
        return jnp.asarray(rng.integers(-2, 3, shape), dtype)

    operands = (small((rows, depth), bf16), small((depth, width), bf16), small((rows, width), bf16),
                small((depth, width), f32))

    def step(x, w, dy, moment):
        _, pull = jax.vjp(lambda w: gemm.gemm(x, w, out_dtype=bf16, interpret_on_cpu=True), w)
        (dw,) = pull(dy)
        updated = moment * 0.875 + dw.astype(f32) * 0.125
        return updated, (w.astype(f32) - updated * 0.5).astype(bf16)

    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        with tuning.seen() as launches:
            hooked = dew.jit(step)(*operands)
        written = jax.jit(step)(*operands)
    read = [sorted((str(each.dtype), each.ndim) for each in launch.arguments.arguments["epilogue_operands"])
            for launch in launches if isinstance(launch.op, grouped_matmul.MosaicTgmm)
            and launch.arguments.arguments.get("epilogue_operands")]
    assert read and all(each == [("float32", 2)] for each in read), (read, launches)
    for got, expected in zip(jax.tree.leaves(hooked), jax.tree.leaves(written), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


@pytest.mark.parametrize("kind", ["gather", "prologue"])
def test_a_products_matrix_gradient_takes_its_hook_where_its_launch_refuses_the_input_gradients(kind):
    """A grouped product whose rows a gather reads (`gemm.gemm(gather=)`, an H100's launch interpreted) or a
    prologued dense product (`gemm.gemm(prologue=)`), differentiated in both its operands through `dew.jit`,
    its input gradient's consumers and its matrix gradient's moment update both after it: `opened_launches`
    keeps the prologued pullback intact (not orphaning its kernel gradient's prologue), the input gradient's
    launch takes no outer hook beside a gather or prologue (`gemm._rows_consumers`), and `hooked.written`
    attaches the moment update as the kernel gradient's epilogue, bit for bit equal to `jax.jit`."""
    import dew
    from dew.nn.kernels import gemm, grouped_matmul, tuning
    from dew.nn.kernels.templates.hooks import Hook, Side

    bf16, f32 = jnp.bfloat16, jnp.float32
    rows, depth, width, groups = 256, 128, 192, 2
    grouped = kind == "gather"
    sizes = np.array([128, 128], np.int32) if grouped else None
    w_shape = (groups, depth, width) if grouped else (depth, width)
    rng = np.random.default_rng(17754)
    gather = jnp.asarray(rng.permutation(rows), jnp.int32) if grouped else None

    def small(shape, dtype):
        return jnp.asarray(rng.integers(-2, 3, shape), dtype)

    operands = (small((rows, depth), bf16), small(w_shape, bf16), small((rows, width), bf16),
                small(w_shape, f32), small((depth,), bf16))

    def step(x, w, dy, moment, scale):
        prologue = (gemm.NO_HOOK if grouped
                    else Hook(lambda a, s: a * s[None, :], (Side(scale, ("depth",)),)))
        _, pull = jax.vjp(lambda x, w: gemm.gemm(x, w, sizes, gather=gather, prologue=prologue,
                                                 out_dtype=bf16, interpret_on_cpu=True), x, w)
        dx, dw = pull(dy)
        return (dx.astype(f32) * 0.5).astype(bf16), moment * 0.875 + dw.astype(f32) * 0.125

    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        with tuning.seen() as launches:
            hooked = dew.jit(step)(*operands)
        written = jax.jit(step)(*operands)

    def called(op) -> list:
        return [launch.arguments.arguments for launch in launches if isinstance(launch.op, op)]

    if grouped:
        inputs = [getattr(arguments.get("hooks"), "epilogue", None)
                  for arguments in called(grouped_matmul.MosaicGmm)]
        assert inputs and not any(inputs), launches
    matrix = [([(str(each.dtype), each.ndim) for each in arguments["epilogue_operands"]],
               [str(jnp.dtype(each)) for each in arguments["hooks"].out_dtypes or (arguments["out_dtype"],)])
              for arguments in called(grouped_matmul.MosaicTgmm) if arguments.get("epilogue_operands")]
    assert matrix and all(each == ([("float32", len(w_shape))], ["float32"]) for each in matrix), (
        matrix, launches)
    for got, expected in zip(jax.tree.leaves(hooked), jax.tree.leaves(written), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("first", ["auto mesh", "no mesh"])
def test_a_regions_trace_under_one_mesh_serves_no_other(first):
    """One region (its structural key, `fusion.Index.structure`) over values no mesh is stated in, written
    under an Auto mesh and under none, in either order, in one pass's context (`fusion.choice_context`,
    computed once): a call that runs on each device's rows where an automatic axis splits them (as a
    kernel's `_per_shard` does) is written over the rows under the mesh and whole under none
    (`fusion._held_trace`), never one's trace for the other's (row 17598)."""
    from jax.extend.core import jaxprs_in_params
    from jax.sharding import AxisType

    from dew.algebra import fusion
    from dew.nn.programs import equations
    from dew.nn.sharding import automatic_axes

    shape = jax.ShapeDtypeStruct((8, 16), jnp.float32)
    auto = jax.make_mesh((2,), ("fsdp",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])

    def call(x):
        if not automatic_axes():
            return x * 2.0
        return jax.shard_map(lambda rows: rows * 2.0, in_specs=P("fsdp"), out_specs=P("fsdp"))(x)

    program = jax.make_jaxpr(lambda x: x * 2.0)(shape)
    inputs, outputs = tuple(program.invars), tuple(program.outvars)
    region = fusion.Written((0,), inputs, outputs, 1, call,
                            ("held", fusion.Index(program).structure(inputs, (0,), outputs)))
    base = fusion.choice_context()
    for name in (first, *(name for name in ("auto mesh", "no mesh") if name != first)):
        with jax.set_mesh(auto) if name == "auto mesh" else contextlib.nullcontext():
            trace = fusion._held_trace(region, base)
        mapped = [each for program in jaxprs_in_params(trace.equation.params) for each in equations(program)
                  if each.primitive.name == "shard_map"]
        assert bool(mapped) == (name == "auto mesh"), (name, trace.equation)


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
        found = _compare(mapped, *operands)
        assert any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in found)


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
        for terms, fuses in (((term,) * 6, False), ((term,), True)):
            with generation.routes() as found:
                jax.jit(algebra.rewritten(normed_and_terms, kernels=True)).trace(x, scale, w, *terms)
            fused = any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found)
            assert fused == fuses, (len(terms), [(route.choice, route.kernel) for route in found])


def float32_terms(x, w, *terms):
    """A projection whose consumers add float32 arrays of its product's shape."""
    out = (x @ w).astype(jnp.float32)
    for term in terms:
        out = out + term
    return out.astype(jnp.bfloat16)


def one_float32_term(x, w, a):
    """A projection plus one float32 array of its product's shape, which keeps the launch's programs."""
    return ((x @ w).astype(jnp.float32) + a).astype(jnp.bfloat16)


def converted(x, w, *, transposed: bool = False):
    """A product summed into float32 and cast to bfloat16: a bf16-out product (its receipt's); against its
    matrix `transposed`, an input gradient's."""
    return jax.lax.dot_general(x, w, (((1,), (int(transposed),)), ((), ())),
                               preferred_element_type=jnp.float32).astype(jnp.bfloat16)


converted_gradient = functools.partial(converted, transposed=True)


@pytest.mark.parametrize(("program", "operands", "outcome"), [
    (converted, ((8192, 4096), (4096, 28672)), "fused"),
    (converted_gradient, ((4096, 4096), (2560, 4096)), "listed"),
    (converted_gradient, ((4096, 8192), (2560, 8192)), "apart")])
def test_a_region_xla_takes_with_its_epilogue_is_weighed_without_it_too(program, operands, outcome):
    """An XLA epilogue leaves a bare product to price (row 15741). At sm90's lagging cells, which a measured
    cell gives XLA's dot: a forward whose receipt times the template within `step_ab.BEHIND` of it (1.099x,
    its fp32 sum cast to bf16 read as the bf16-out receipt's) and whose fused price at that ratio is the less
    is the template's, its launch named so; an input gradient further behind (1.208x) is the whole step's
    A/B to decide, listed; one whose fused price at its ratio (1.163x) is no less stays apart."""
    from dew.algebra import fusion, fusion_prices
    from dew.nn.kernels import tuning

    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    traced = jax.make_jaxpr(program)(*map(shaped, operands)).jaxpr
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
    assert decision.taken == (outcome == "fused"), decision
    assert (decision.candidate is not None) == (outcome != "apart"), decision
    with generation.assumed("sm90"), generation.routes() as found:
        fusion.fused_program(traced)
        restored = fusion_prices._restored(tuning.decoded(tuning.encoded((tuple(decision), ()))), region)
    assert restored == decision, (restored, decision)
    assert [route.refusal.code for route in found if route.refusal].count("step_ab") == (outcome == "listed")
    fused = [route.kernel for route in found if route.choice == "gemm_epilogue"]
    assert ("fused" in fused) == (outcome == "fused"), found


@pytest.mark.parametrize("activation", ["silu", "gelu", "dew logistic", "where", "kept apart", "uncontracted",
                                        "protected"])
def test_a_jitted_activation_after_a_product_is_its_epilogue(activation):
    """Jitted SiLU, GELU with tanh, Dew's logistic and `jnp.where`'s call (its fill laid out to the values'
    shape) fuse as epilogues (row 15741); a SiLU kept apart past lowering, one under a no-contraction
    directive, and a protected span with a rule of its own each end the region."""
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
               "where": lambda value: jnp.where(value > 0, value, 0.0)}[activation]

    def activated(x, w):
        product = jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        return applied(product).astype(jnp.bfloat16)

    x, w = jax.ShapeDtypeStruct((2048, 2560), jnp.bfloat16), jax.ShapeDtypeStruct((2560, 9216), jnp.bfloat16)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), generation.routes() as found:
        traced = jax.jit(algebra.rewritten(activated, kernels=True)).trace(x, w)
    fused = any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found)
    # The whole epilogue joins the launch: no call of it stays outside (its select a stage, not a call).
    assert not [eqn for eqn in traced.jaxpr.jaxpr.eqns if eqn.params.get("name") == "_where"]
    assert fused == (activation in ("silu", "gelu", "dew logistic", "where")), [(route.choice, route.kernel)
                                                                        for route in found]


def masked_rows(x, w, rows):
    """A product whose `jnp.where` reads a row mask made outside it."""
    product = jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    return jnp.where(rows[:, None], product, 0.0).astype(jnp.bfloat16)


def signed(x, w, rows):
    """A product's bfloat16 value and its sign mask, the mask read past it."""
    del rows
    product = jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    return (product * 2.0).astype(jnp.bfloat16), product > 0


def named_mask(x, w, rows):
    """A product's `jnp.where` reading a sign mask made of it under a remat name."""
    from jax.ad_checkpoint import checkpoint_name

    del rows
    product = jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    return jnp.where(checkpoint_name(product > 0, "mask"), product, 0.0).astype(jnp.bfloat16)


def bits_product(x, w, rows):
    """A product JAX traces into bools."""
    del rows
    return jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.bool_)


@pytest.mark.parametrize("layer", [masked_rows, signed, named_mask, bits_product],
                         ids=lambda layer: layer.__name__)
@lowers("sm90")
def test_a_mask_crosses_no_launch_and_its_program_lowers(layer):
    """A bool array crosses no launch's boundary, which Mosaic GPU moves whole bytes across: a product's
    `jnp.where` reading a row mask made outside it ends its region before it, a sign mask read past the
    region or named (a name's value the launch hands out) stays outside it while the rest of its epilogue
    fuses, and a product made into bools is no region; each program lowers for an H100."""
    from kernel_compile import lowered_for

    shapes = (jax.ShapeDtypeStruct((2048, 2560), jnp.bfloat16),
              jax.ShapeDtypeStruct((2560, 9216), jnp.bfloat16), jax.ShapeDtypeStruct((2048,), jnp.bool_))
    with generation.chosen(grouped_matmul="mosaic"), generation.routes() as found:
        lowered_for(jax.jit(algebra.rewritten(layer, kernels=True)), shapes, "sm90")
    launched = any(route.choice == "grouped_matmul" and route.kernel == "mosaic" for route in found)
    assert launched == (layer is not bits_product), found
    fused = any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found)
    assert fused == (layer is signed), found


@pytest.mark.parametrize("recipe", ["mxfp8", "nvfp4"])
def test_a_products_quantized_value_is_its_regions_last_stage(recipe):
    """A projection whose biased bf16 value a stated block-scaled quantize reads (`formats.MxFp8.quantized`,
    `NvFp4Block.quantized` at a given tensor scale) is one region, the quantize its last stage, its codes and
    scales among the region's outputs: the launch quantizes its epilogue's value on a B200 (at a production
    shape, the bare product's tile and the quantizing launch's of one family), and no quantize stays outside
    it."""
    from dew.algebra import fusion
    from dew.nn import derivative_kinds
    from dew.nn.kernels import formats

    def projected(x, w, bias, scale):
        y = (jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
             + bias).astype(jnp.bfloat16)
        return y, formats.MxFp8.quantized(y) if recipe == "mxfp8" else formats.NvFp4Block.quantized(y, scale)

    shapes = (jax.ShapeDtypeStruct((1024, 2560), jnp.bfloat16),
              jax.ShapeDtypeStruct((2560, 9216), jnp.bfloat16), jax.ShapeDtypeStruct((9216,), jnp.float32),
              jax.ShapeDtypeStruct((), jnp.float32))
    traced = jax.make_jaxpr(projected)(*shapes).jaxpr
    quantize = next(place for place, eqn in enumerate(traced.eqns)
                    if isinstance(eqn.params.get("kind"), derivative_kinds.Quantized))
    (region,) = fusion.regions(fusion.Index(traced))
    assert quantize in region.places and set(traced.eqns[quantize].outvars) <= set(region.outputs), region
    # At the default precision: a float32 product at the suite's highest sums exactly, which a launch storing
    # its bf16 value and codes alone does not (`fused_gemm`'s quantized_sums refusal).
    with (jax.default_matmul_precision("default"), generation.assumed("sm100"),
          generation.chosen(grouped_matmul="mosaic"), generation.routes() as found):
        written = jax.jit(algebra.rewritten(projected, kernels=True)).trace(*shapes)
    assert any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found), found
    assert not [eqn for eqn in written.jaxpr.jaxpr.eqns
                if isinstance(eqn.params.get("kind"), derivative_kinds.Quantized)]


def test_a_neighbour_costing_the_launch_a_program_stays_outside_it():
    """On A100, consumers halving the number of programs stay outside. One array is the epilogue
    (row 9032)."""
    from dew.nn.kernels import tuning

    x, w = jax.ShapeDtypeStruct((2048, 2560), jnp.bfloat16), jax.ShapeDtypeStruct((2560, 9216), jnp.bfloat16)
    term = jax.ShapeDtypeStruct((2048, 9216), jnp.float32)
    with generation.assumed("sm80"), generation.chosen(grouped_matmul="mosaic"):
        with tuning.seen() as alone:
            jax.jit(algebra.rewritten(lambda x, w: x @ w, kernels=True)).trace(x, w)
        with generation.routes() as found, tuning.seen() as apart:
            terms = (term,) * 6
            traced = jax.jit(algebra.rewritten(float32_terms, kernels=True)).trace(x, w, *terms)
        fused = [route for route in found if route.choice == "gemm_epilogue" and route.kernel == "fused"]
        assert not fused, [(route.choice, route.kernel) for route in found]
        programs = [observed.config.programs for observed in apart]
        assert programs and programs == [observed.config.programs for observed in alone], (apart, alone)
        program = traced.jaxpr.jaxpr
        (last,) = (equation for equation in program.eqns if set(equation.outvars) & set(program.outvars))
        assert last.primitive is jax.lax.convert_element_type_p, last.primitive
        with generation.routes() as found:
            jax.jit(algebra.rewritten(one_float32_term, kernels=True)).trace(x, w, term)
        assert any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found), [
            (route.choice, route.kernel) for route in found]


def test_a_declined_regions_equations_are_named_by_the_decision_that_left_them():
    """Under `region_names.named_decisions()`, a projection's float32 term on an H100 whose call names XLA's
    for a product's epilogue (its launch the template's) keeps each equation of the epilogue in a name scope
    naming that decision, `region[epilogue.xla]`, which a compiled program's op names carry past every
    enclosing call (the custom-call boundaries' census joins its rows by it); outside it, no equation's names
    change. One jit traced and one program rewritten at the compile point under it, outside it and under it
    again each name as their own block asks: JAX's caches and the pass's bodies key it."""
    from dew.algebra import region_names

    x, w = jax.ShapeDtypeStruct((2048, 2560), jnp.bfloat16), jax.ShapeDtypeStruct((2560, 9216), jnp.bfloat16)
    term = jax.ShapeDtypeStruct((2048, 9216), jnp.float32)
    stepped = jax.jit(algebra.rewritten(one_float32_term, kernels=True))
    closed = jax.make_jaxpr(one_float32_term)(x, w, term)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gemm_epilogue="xla"):
        for named in (True, False, True):
            with region_names.named_decisions() if named else contextlib.nullcontext():
                programs = (stepped.trace(x, w, term).jaxpr, algebra.rewritten_program(closed))
            for program in programs:
                scopes = [str(equation.source_info.name_stack) for equation in program.jaxpr.eqns
                          if equation.primitive in (jax.lax.add_p, jax.lax.convert_element_type_p)]
                assert scopes and all(("region[epilogue.xla]" in scope) == named for scope in scopes), (
                    named, scopes)


@pytest.mark.mesh(devices=4)
def test_a_gated_sites_narrowed_read_runs_on_each_devices_rows():
    """A bf16 gated site's read on four H100s at the compile point (four streams of 512 read through a rank
    of 256), its streams' batch split by an Explicit data axis and their sequence by an Explicit sequence
    one: its narrowed read (`fusion._narrowed_call`, `wide.Narrowed`) runs on each device's rows
    (`algebra.shards`: one map, its matrix whole, its rows and its streams' sides split as held, each
    stage bound at a device's rows, its outputs laid back as placed), its read placed as written."""
    from jax.extend.core import jaxpr_as_fun
    from jax.sharding import NamedSharding

    from dew.algebra import forms
    from dew.nn import hyper_connections
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.programs import equations
    from dew.training import MeshSpec

    hc, width, rank, bf16 = 4, 512, 256, jnp.bfloat16
    spec = hyper_connections.HyperConnections(hc_mult=hc, hc_lowrank=rank, head="gated")
    site = hyper_connections.GatedResidual(spec, width, dtype=bf16)
    mesh = MeshSpec(sequence=2, explicit=("data", "sequence")).build(jax.devices()[:4])

    def read(variables, streams):
        out = site.apply(variables, streams)
        assert isinstance(out, hyper_connections.GatedRead), out
        return out.read

    with jax.set_mesh(mesh), generation.assumed("sm90"):
        streams = jax.ShapeDtypeStruct((2, 128, hc, width), bf16, sharding=NamedSharding(mesh, P("data",
                                                                                               "sequence")))
        variables = jax.eval_shape(site.init, jax.random.key(0), streams)
        # The read as its layers trace it on split rows (each projection XLA's there), then the pass.
        closed = jax.make_jaxpr(read)(variables, streams)
        with generation.chosen(grouped_matmul="mosaic"), tuning.seen() as seen:
            program = algebra.rewritten_program(closed)
        jax.eval_shape(jaxpr_as_fun(program), *jax.tree.leaves((variables, streams)))  # It traces as written.
    assert any(equation.primitive.name == "shard_map" for equation in equations(program.jaxpr))
    assert any(isinstance(each.op, grouped_matmul.MosaicGmm) and any(
        getattr(form, "narrowed", 0) for form in
        getattr(each.arguments.arguments.get("hooks"), "out_forms", None) or ()) for each in seen), seen
    made, written = ([forms.aval(var) for var in each.jaxpr.outvars] for each in (program, closed))
    assert made == written and written[0].sharding.spec == P("data", "sequence", None), (made, written)


@pytest.mark.parametrize("captured", ["per-example channel scale", "per-token scale", "merged positions",
                                      "one value laid two ways", "literal scale",
                                      "read and permuted past its rows", "read and permuted across its rows"])
def test_a_narrowed_reads_captured_side_layout_runs_on_each_devices_rows(captured):
    """A bf16 narrowed read on four H100s, its batch split by an Explicit data axis and its 512 positions by
    an Explicit sequence one (as many as its streams' columns), whose side the program lays onto the read's
    `[B, S, 4, 512]` from a value its region captures (`fusion.CAPTURED`): a per-example channel scale
    `[B, 512]` broadcast along (0, 3), a per-token scale `[B, S]` along (0, 1), alike in shape, rows merged
    with the streams' columns (`[B, S * 4 * 512]`), or one `[2, 512]` value of two streams laid both as a
    per-token scale and as a per-stream one (along (2, 3)). Its map places each operand as every one of its
    layouts' own dimensions does (`shards.placement`): the per-token one split as the rows, the others'
    layouts (a split use beside a whole one among them) kept outside it, their rows-led results split; a
    literal's broadcast read whole by its value. A `[B, S, 4, 512]` side read as it is and through a reshape
    permuting it is split as the rows on the read's own map (row 17514): the reshape laid in it where it
    moves only the dimensions past the rows, which a device replays on its own, kept outside (its result the
    map's too, split) where it moves a row. The read runs on each device's rows, typed as written."""
    from jax.extend.core import jaxpr_as_fun
    from jax.sharding import NamedSharding

    from dew.algebra import forms
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.programs import equations, shape_of
    from dew.training import MeshSpec

    hc = 2 if captured == "one value laid two ways" else 4
    width, depth, length, bf16 = 512, 256, 512, jnp.bfloat16
    streams = (2, length, hc, width)
    mesh = MeshSpec(sequence=2, explicit=("data", "sequence")).build(jax.devices()[:4])
    laid = {"per-example channel scale": ((2, width), P("data"), (0, 3)),
            "per-token scale": ((2, length), P("data", "sequence"), (0, 1)),
            "merged positions": ((2, length * hc * width), P("data", "sequence"), None),
            "one value laid two ways": ((2, width), P(), ((0, 1), (2, 3))),
            "literal scale": ((2, width), P(), ()),
            "read and permuted past its rows": (streams, P("data", "sequence"), (0, 1, 3, 2)),
            "read and permuted across its rows": (streams, P("data", "sequence"), (0, 2, 1, 3))}
    shape, spec, dims = laid[captured]

    def read(rows, matrix, value):
        up = jax.lax.dot_general(rows, matrix, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        read = jax.nn.sigmoid(up.astype(bf16)).reshape(streams)
        if dims == ():
            return jnp.mean(read * jax.lax.broadcast_in_dim(bf16(2.0), streams, ()), axis=-2)
        if captured.startswith("read and permuted"):
            return jnp.mean(read * value * jax.lax.reshape(value, streams, dimensions=dims), axis=-2)
        for each in [None] if dims is None else [dims] if isinstance(dims[0], int) else dims:
            side = value.reshape(streams) if each is None else jax.lax.broadcast_in_dim(value, streams, each)
            read = read * side
        return jnp.mean(read, axis=-2)

    with jax.set_mesh(mesh), generation.assumed("sm90"):
        placed = (((2, length, depth), P("data", "sequence")), ((depth, hc * width), P()), (shape, spec))
        shapes = tuple(jax.ShapeDtypeStruct(each, bf16, sharding=NamedSharding(mesh, split))
                       for each, split in placed)
        closed = jax.make_jaxpr(read)(*shapes)
        with generation.chosen(grouped_matmul="mosaic"), tuning.seen() as seen:
            program = algebra.rewritten_program(closed)
        jax.eval_shape(jaxpr_as_fun(program), *shapes)  # It traces as written.
    assert any(equation.primitive.name == "shard_map" for equation in equations(program.jaxpr))
    assert any(isinstance(each.op, grouped_matmul.MosaicGmm) and any(
        getattr(form, "narrowed", 0) for form in
        getattr(each.arguments.arguments.get("hooks"), "out_forms", None) or ()) for each in seen), seen
    made, written = ([forms.aval(var) for var in each.jaxpr.outvars] for each in (program, closed))
    assert made == written, (made, written)
    if captured.startswith("read and permuted"):
        # The read's own map (the narrowed launch's: its result the read's) takes the side read as it is, and
        # the reshape's result where it moves a row, each split as the rows.
        maps = [equation for equation in equations(program.jaxpr) if equation.primitive.name == "shard_map"
                and any(shape_of(var) == (2, length, width) for var in equation.outvars)]
        sided = [tuple(spec) for equation in maps
                 for var, spec in zip(equation.invars, equation.params["in_specs"], strict=True)
                 if shape_of(var) == streams]
        assert len(maps) == 1 and len(sided) == (1 if captured.endswith("past its rows") else 2), sided
        assert all(spec[:2] == ("data", "sequence") for spec in sided), sided


@lowers("sm90")
def test_a_gated_sites_narrowed_read_is_xlas_where_its_call_names_xlas_epilogue():
    """Row 16905: a bf16 gated site's read on an H100 under the pass (four streams of 512 read through a rank
    of 256), its narrowed read (`fusion._narrowed_call`, `wide.Narrowed`) taken where nothing is named, is the
    region as written where the call names XLA's for a product's epilogue
    (`generation.chosen(gemm_epilogue="xla")`, `fused_gemm.EPILOGUE`): no launch stores a narrowed output,
    the region left as written."""
    from dew.nn import hyper_connections
    from dew.nn.kernels import grouped_matmul, tuning

    hc, width, rank, bf16 = 4, 512, 256, jnp.bfloat16
    spec = hyper_connections.HyperConnections(hc_mult=hc, hc_lowrank=rank, head="gated")
    site = hyper_connections.GatedResidual(spec, width, dtype=bf16)
    shape = (2, 128, hc, width)

    def read(variables, streams):
        out = site.apply(variables, streams)
        assert isinstance(out, hyper_connections.GatedRead), out
        return out.read

    def narrowed(**named) -> list:
        # Each Mosaic launch storing an output narrowed to a part of its tile (`wide.Narrowed.out_forms`).
        streams = jax.ShapeDtypeStruct(shape, bf16)
        variables = jax.eval_shape(site.init, jax.random.key(0), streams)
        with generation.chosen(grouped_matmul="mosaic", **named), tuning.seen() as seen:
            jax.eval_shape(algebra.rewritten(read, kernels=True), variables, streams)
        return [each for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)
                and any(getattr(form, "narrowed", 0) for form in
                        getattr(each.arguments.arguments.get("hooks"), "out_forms", None) or ())]

    with generation.assumed("sm90"):
        assert narrowed(), "the narrowed read with nothing named"
        assert not narrowed(gemm_epilogue="xla")
