"""The algebra engine's custom derivatives each hold their contract (docs/design/testing.md, derivative
contracts): every order finite wherever its float64 truth is a normal float32 and its plain float32 formula is
finite."""

import dataclasses
import functools
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import BOUND_ORDERS, ORDER_SETS, SCALES, assert_contract, bound_launch, normal_draw
from generation_support import COMPILES_ON_CPU
from reference_error import assert_as_exact, seeds_for

from dew.algebra import _generated, format_cases, means, scan, windows
from dew.nn.derivatives import linear_tangent


class _Recorded:
    """A generated module whose forms record each call by their body's name (`taken`)."""

    def __init__(self, module, tables: dict | None = None):
        self.taken: list[str] = []
        self._module, self._tables = module, tables

    def __getattr__(self, attribute):
        held = self._tables[attribute] if self._tables is not None else getattr(self._module, attribute)
        name = attribute.removeprefix("_").removesuffix("_forms")

        def recorded(form):
            def run(*operands):
                self.taken.append(name)
                return form(*operands)
            return run
        cases = {key: recorded(form) for key, form in held.cases.items()}
        return _generated.Forms(single=held.single, cases=cases)


def _recorded(module):
    emitted = _Recorded(module)
    return emitted, emitted.taken


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_generated_rounded_bodies_keep_the_written_surrogate_law(dtype):
    from dew.algebra import format_cases_derived
    from dew.nn import precision

    emitted, taken = _recorded(format_cases_derived)
    composed = format_cases.ROUNDED.assembled(emitted)

    def rounded(value):
        return composed(value, dtype=dtype)

    gradient = jax.grad(lambda x: jnp.sum(rounded(x) ** 2))
    name = "rounded" if dtype == jnp.bfloat16 else "rounded_fp16"

    for shape, generated in (((16, 32), True), ((3, 5), False)):  # generated geometry, the written fallback
        taken.clear()
        x = np.full(shape, 1.003, np.float32)
        dx = np.full_like(x, 1.007)
        primal, direction = jax.jit(lambda x, dx: jax.jvp(rounded, (x,), (dx,)))(x, dx)
        np.testing.assert_array_equal(primal, precision.rounded_operand(x, dtype))
        np.testing.assert_array_equal(direction, dx)
        _, pullback = jax.vjp(rounded, jnp.asarray(x))
        np.testing.assert_array_equal(pullback(jnp.asarray(dx))[0], dx)
        _, higher = jax.jit(lambda x, dx: jax.jvp(gradient, (x,), (dx,)))(x, dx)
        np.testing.assert_array_equal(higher, 2 * dx)
        assert ({name, f"{name}_tangent"} <= set(taken)) if generated else not taken, taken
    taken.clear()
    x, dx, cotangent = normal_draw(6110, (16, 32), (16, 32), (16, 32))
    assert_contract(rounded, (x,), (dx,), cotangent, f"the generated {name} surrogate",
                    plain_fn=lambda value: precision.rounded_operand(value, dtype))
    assert name in taken


def _plain(outputs, totals, anchors):
    """The convex mean as written: each state's mass at the joined anchor, its outputs weighed by it."""
    masses = totals * jnp.exp(anchors - jnp.max(anchors, axis=0, keepdims=True))
    return jnp.sum(masses[..., None] * outputs, axis=0) / jnp.sum(masses, axis=0)[..., None]


def _merged(outputs, totals, anchors):
    """The merge of finished states, one function at every edge so a cell's programs serve the others."""
    return means.merged_state(outputs, totals, anchors, windows.Units(), 0)[0]


@pytest.mark.parametrize("taken", ["first orders", "jvp of grad", "second jvp", "grad of grad"])
def test_the_convex_mean_holds_every_order(taken):
    """The merge of finished states (`means.merged_state`: no rule of its own, JAX's derivative of its
    relative masses' sums and its one-chunk gaps) holds every order of `taken`, each mode's program its own,
    finite wherever its float64 run and the plain mean are, at each scale (`SCALES`); one cell an order set
    (row 11720). A nested jit, a rematerialization and a scan of it are JAX's own over the same plain
    operations, which name no residual."""
    outputs, totals, anchors = normal_draw(6096, (3, 4, 8), (3, 4), (3, 4))
    along = normal_draw(6097, (3, 4, 8), (3, 4), (3, 4))
    (cotangent,) = normal_draw(6098, (4, 8))
    for edge, scale in SCALES.items():
        primals = (outputs * scale, (jnp.abs(totals) + 0.25) * scale, anchors)
        direction = (along[0] * scale, along[1] * scale, along[2])
        assert_contract(_merged, primals, direction, cotangent, f"the convex mean {edge}", plain_fn=_plain,
                        taking=ORDER_SETS[taken])


def _declared_tangents() -> list[str]:
    """Every derived tangent's declaration (`dew.algebra.tangent_cases`), by name."""
    from dew.algebra import generate, tangent_cases

    return [qualified.rsplit(".", 1)[1] for qualified in generate.DECLARATIONS
            if qualified.rsplit(".", 1)[0] == tangent_cases.__name__]


@pytest.mark.parametrize("name", _declared_tangents())
def test_every_derived_tangent_holds_its_bound_orders(name):
    """Each derived tangent (`tangents.derived`) bound to its meaning over a leading batch axis holds a bound
    orders (`BOUND_ORDERS`), finite wherever float64 and the JAX derivatives are at each scale."""
    from dew.algebra import generate, tangent_cases, tangents

    form = generate.DECLARATIONS[f"{tangent_cases.__name__}.{name}"]
    assert isinstance(form, generate.TangentForm)
    (primals,) = [case for case in form.cases.operands
                  if all(p.dtype == jnp.float32 for p in case) and len(case[0].shape) <= 3][-1:]
    shapes = [(3, 5, *(extent + 1 for extent in primal.shape[1:])) for primal in primals]
    meaning = jax.vmap(form.meaning)
    reduced = None if form.layout == "elementwise" else (lambda: tuple(range(2, len(shapes[0]))))
    bound = tangents.derived(meaning, name, layout=form.layout, axes=reduced)
    drawn = normal_draw(6201, *shapes)
    along = normal_draw(6202, *shapes)
    produced = jax.tree.leaves(jax.eval_shape(meaning, *drawn))
    cotangents = normal_draw(6203, *(leaf.shape for leaf in produced))
    cotangent = cotangents[0] if len(produced) == 1 else cotangents
    for edge, scale in SCALES.items():
        assert_contract(bound, tuple(x * scale for x in drawn), tuple(along), cotangent,
                        f"the derived {name} {edge}", plain_fn=meaning, taking=BOUND_ORDERS)


@pytest.mark.parametrize("placed", [False, True], ids=["unplaced", "split over a reduced axis"])
def test_a_reduction_over_five_axes_takes_its_derived_tangent(placed):
    """A rank-five reduction takes the derived tangent over its rank in reverse mode (row 15327). The
    compensated sum's gradient is ones, the peak's the maximum's shared between ties, and a split reduced axis
    keeps the operand's placement."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import precision
    from dew.nn.fake_quant import largest_peak

    x = np.ones((2, 2, 2, 2, 2), np.float32)
    x[1, 0, 1, 0, 1], x[0, 1, 0, 1, 0] = -3.0, 3.0
    peak = np.zeros(x.shape, np.float32)
    peak[1, 0, 1, 0, 1], peak[0, 1, 0, 1, 0] = -0.5, 0.5
    every = (0, 1, 2, 3, 4)

    def gradients(x):
        return (jax.grad(lambda x: precision.compensated_sum(x, every))(x),
                jax.grad(lambda x: largest_peak(None, x))(x))

    if not placed:
        summed, peaked = jax.jit(gradients)(jnp.asarray(x))
    else:
        mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
        with jax.set_mesh(mesh):
            split = jax.device_put(jnp.asarray(x), NamedSharding(mesh, PartitionSpec(None, "data")))
            summed, peaked = jax.jit(gradients)(split)
        for found in (summed, peaked):
            assert jax.typeof(found).sharding.spec == jax.typeof(split).sharding.spec
    np.testing.assert_array_equal(np.asarray(summed), np.ones(x.shape, np.float32))
    np.testing.assert_array_equal(np.asarray(peaked), peak)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("case", ["explicit softplus", "mapped logistic", "decode_e4m3", "decode_e5m2"])
def test_derived_programs_match_unplaced_results_on_two_devices(case):
    """Exercise Explicit sharding and checked manual maps at their original per-shard shapes."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.algebra import format_cases_derived
    from dew.nn import activations, precision

    def derivatives(x):
        _, tangent = jax.jvp(precision.softplus, (x,), (jnp.ones_like(x),))
        return tangent, jax.grad(lambda v: precision.softplus(v).sum())(x)

    devices = np.asarray(jax.devices()[:2])
    rows = PartitionSpec("data")
    if case == "explicit softplus":
        mesh = Mesh(devices, ("data",), axis_types=(AxisType.Explicit,))
        x = jnp.linspace(-4.0, 4.0, 8)
        expected = jax.jit(derivatives)(x)
        with jax.set_mesh(mesh):
            actual = jax.jit(derivatives)(jax.device_put(x, NamedSharding(mesh, rows)))
    else:
        if case == "mapped logistic":
            function = jax.grad(lambda x: activations.logistic(x).sum())
            x = jnp.linspace(-4.0, 4.0, 16, dtype=jnp.float32)
            expected = jax.jit(function)(x)
        else:
            function = getattr(format_cases_derived, case)
            x = jnp.tile(jnp.arange(256, dtype=jnp.uint8), 2).reshape(64, 8)
            expected = jnp.concatenate([function(x[:32]), function(x[32:])])
        mapped = jax.shard_map(function, mesh=Mesh(devices, ("data",)), in_specs=rows,
                               out_specs=rows, check_vma=True)
        actual = jax.jit(mapped)(x)
    for mine, other in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(mine, other)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float8_e4m3fn])
def test_a_narrow_floats_derived_tangent_works_in_float32_and_rounds_once(dtype):
    """A float with no generated forms works its tangent in float32 and rounds once."""
    from dew.nn import precision

    x = jnp.linspace(-6.0, 6.0, 64).astype(dtype)
    d = jnp.linspace(1.0, -1.0, 64).astype(dtype)
    _, narrow = jax.jvp(precision.softplus, (x,), (d,))
    _, wide = jax.jvp(precision.softplus, (x.astype(jnp.float32),), (d.astype(jnp.float32),))
    assert narrow.dtype == dtype
    np.testing.assert_array_equal(np.asarray(narrow.astype(jnp.float32)),
                                  np.asarray(wide.astype(dtype).astype(jnp.float32)))


@pytest.mark.parametrize("forms", ["fast", "accurate"])
def test_a_float64_derived_tangent_takes_its_float64_form_by_policy(forms):
    """The float64 policy preserves the logistic slope of about 4.25e-18 at 40
    under the accurate forms and zero under the fast ones."""
    from dew.nn import activations, precision
    from dew.nn.kernels import generation

    with (jax.enable_x64(new_val=True),
          generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms))):
        x = jnp.float64(40.0)
        slope = jax.grad(activations.logistic)(x)
        _, kernels = precision.logistic_and_slope(x)
    np.testing.assert_array_equal(np.asarray(slope), np.asarray(kernels))
    assert (float(slope) > 0) == (forms == "accurate")


def _launch(realized: str = "launch"):
    """A normed product over `(gain, weight)` bound to its eager twin using `realized`, its value the
    twin's plus a term of its rows; the bound seam, the twin and the launch."""
    from dew.nn.derivatives import Realization, Statement, bind

    def eager(x, parameters):
        gain, weight = parameters
        normed = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6) * gain
        return normed @ weight

    def launched(x, parameters):
        return eager(x, parameters) + jnp.sum(x * x, axis=-1, keepdims=True)

    def pulled(saved, operands, cotangent, live):
        del saved
        pulls = jax.tree.leaves(jax.vjp(eager, *operands)[1](cotangent))
        return tuple(pulls[index] for index in live)

    made = {"plain": Realization(launched), "launch": Realization(launched, launch=True),
            "launch stating its pullback": Realization(launched, launch=True, pulled=pulled)}[realized]
    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=eager)
    return bind(statement, made), eager, launched


@pytest.mark.parametrize("realized", ["plain", "launch", "launch stating its pullback", "tile"])
def test_a_launch_bound_to_its_twin_holds_every_order(realized):
    """The binder's witness: a seam bound to its twin in each realization holds every order of
    `contract_support.BOUND_ORDERS`, its value the realization's, its tangent the twin's."""
    from dew.nn.derivatives import LogicalShape, Realization, Statement, bind

    if realized == "tile":
        def eager(x, y):
            return x * jnp.tanh(y)

        launched = eager
        bound = bind(Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=eager),
                     Realization(eager, tile=LogicalShape((4, 8))))
        primals = normal_draw(6504, (4, 8), (4, 8))
        along = normal_draw(6505, (4, 8), (4, 8))
        flat = bound
    else:
        bound, eager, launched = _launch(realized)
        primals = normal_draw(6501, (4, 8), (8,), (8, 6))
        along = normal_draw(6502, (4, 8), (8,), (8, 6))
        # Its operands flat, as the contract's orders take them.
        eager, launched, flat = ((lambda x, gain, weight, made=made: made(x, (gain, weight)))
                                 for made in (eager, launched, bound))
    (cotangent,) = normal_draw(6503, jax.eval_shape(eager, *primals).shape)
    np.testing.assert_array_equal(flat(*primals), launched(*primals))
    if realized != "tile":
        # Its tangent JAX's of the twin, the same program (a tile's is evaluated on its tiles, fused alike
        # with no eager run of the twin's).
        np.testing.assert_array_equal(jax.jvp(flat, primals, along)[1], jax.jvp(eager, primals, along)[1])
    assert_contract(flat, primals, along, cotangent, f"a {realized} bound to its twin",
                    plain_fn=launched)


CALLED = ("traced", "differentiated forward", "differentiated reverse", "by name",
          "by name past a default", "differentiated by name past a default",
          "differentiated past its defaults")


@pytest.mark.parametrize("called", CALLED)
def test_a_bound_launch_reads_the_operand_an_engine_states_settled_as_settled(called):
    """A launch bound through the binder (`bind`: its custom rule, its marked span, each traced on fresh
    tracers) reads the operand an engine states settled where its step is traced (`templates.bodies.settled`,
    a server's weights) as settled within its launch, which reads it ahead of its wait, and the operand it
    states nothing of as not: called plainly, differentiated forward (`jax.jvp`: the rule's tangent) or in
    reverse (`jax.vjp`), and a declared reverse's (`declared_derivative`) called with its operands by name,
    with a keyword past a default it omits, plainly and in reverse, or in reverse by place with its defaults
    omitted; its span held by that pattern, a step
    stating the other operand settled tracing it again."""
    from dew.nn import derivative_kinds
    from dew.nn.derivatives import Realization, Statement, bind, declared_derivative
    from dew.nn.kernels.templates import bodies

    seen = []

    def launched(x, w):
        seen.append((bodies.is_settled(x), bodies.is_settled(w)))
        return x * w

    product = bind(Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=lambda x, w: x * w),
                   Realization(launched, launch=True))
    def forward(x, w):
        return launched(x, w), (x, w)

    def backward(saved, cotangent):
        x, w = saved
        return cotangent * w, cotangent * x

    named = declared_derivative(derivative_kinds.Protected(), launched, forward, backward)

    def offset(x, w, scale=1.0, bias=0.0):
        return launched(x, w) * scale + bias

    def offset_forward(x, w, scale=1.0, bias=0.0):
        return offset(x, w, scale, bias), (x, w, scale)

    def offset_backward(saved, cotangent):
        x, w, scale = saved
        return cotangent * w * scale, cotangent * x * scale, jnp.sum(cotangent * x * w), jnp.sum(cotangent)

    defaulted = declared_derivative(derivative_kinds.Protected(), offset, offset_forward, offset_backward)
    bias = jnp.float32(0.5)
    calls = {"traced": lambda x, w: product(x, w),
             "differentiated forward": lambda x, w: jax.jvp(product, (x, w), (x, w))[1],
             "differentiated reverse": lambda x, w: jax.vjp(product, x, w)[1](x),
             "by name": lambda x, w: named(x=x, w=w),
             "by name past a default": lambda x, w: defaulted(x, w=w, bias=bias),
             "differentiated by name past a default": lambda x, w: jax.vjp(
                 lambda x, w: defaulted(x, w=w, bias=bias), x, w)[1](x),
             "differentiated past its defaults": lambda x, w: jax.vjp(defaulted, x, w)[1](x)}
    # Each case's own program (its operands' length), none taking another's held spans.
    length = 4 + CALLED.index(called)
    operands = (jnp.ones(length, jnp.float32), jnp.full(length, 2.0, jnp.float32))

    def stepped(settled: int) -> set:
        """What the launch saw of its operands where a step traced afresh states the one at `settled`."""
        seen.clear()

        def step(*values):
            with bodies.settled(values[settled]):
                return calls[called](*values)

        jax.jit(step).lower(*operands)
        return set(seen)

    assert (stepped(1), stepped(0)) == ({(False, True)}, {(True, False)})


def test_a_declared_tangents_statics_named_out_of_order_read_their_own_settled_places():
    """A declared tangent (`declared_tangent`) naming its static arguments out of order
    (`nondiff_argnums=(2, 0)`), the first an array an engine states settled where its step is traced
    (`templates.bodies.settled`) and the last None: differentiated forward (`jax.jvp`) and through its
    registered tangent as JAX calls it (`.jvp`), its tangent reads each static at its own place, the array
    as settled, both statics in their places' order."""
    from dew.nn import derivative_kinds
    from dew.nn.derivatives import declared_tangent
    from dew.nn.kernels.templates import bodies

    seen = []

    def primal(w, x, unused):
        return w * x

    def tangent(w, unused, primals, tangents):
        seen.append((bodies.is_settled(w), unused))
        (x,), (dx,) = primals, tangents
        return w * x, w * dx

    rule = declared_tangent(derivative_kinds.Protected(), primal, tangent, nondiff_argnums=(2, 0))
    w, x = jnp.full(4, 2.0, jnp.float32), jnp.ones(4, jnp.float32)

    def step(w, x):
        with bodies.settled(w):
            moved = jax.jvp(lambda x: rule(w, x, None), (x,), (x,))[1]
            _, called = rule.jvp(w, None, (x,), (x,))
        return moved + called

    jax.jit(step).lower(w, x)
    assert seen and set(seen) == {(True, None)}, seen


@pytest.mark.mesh(devices=2)
@COMPILES_ON_CPU
def test_a_rewritten_product_region_keeps_its_settled_weights():
    """Row 17550: when `algebra.rewritten_program` opens a bound projection launch and replays its fused
    product + epilogue region (`fusion._held_trace` / `shards.called`), settled weights (`bodies.settled`)
    stay marked settled (`compiling.SETTLED`) on the replayed `mosaic_gpu` launch and pass
    `compiling.settled_reads`, while an unsettled compile keeps zero settled launches."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn.kernels import gemm, generation, options
    from dew.nn.kernels.templates import bodies, compiling
    from dew.telemetry import hlo

    mesh = Mesh(np.array(generation.compile_only_gpus("sm90")), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())

    def projected(x, w, residual, *, is_settled: bool):
        with bodies.settled(*((w,) if is_settled else ())):
            y = gemm.gemm(x.reshape(-1, x.shape[-1]), w, None, out_dtype=jnp.bfloat16)
            return y.reshape(residual.shape) + residual

    program = options.program(projected, static_argnames=("is_settled",))
    x = jax.ShapeDtypeStruct((1, 4, 2048), jnp.bfloat16, sharding=on_gpu)
    w = jax.ShapeDtypeStruct((2048, 2048), jnp.bfloat16, sharding=on_gpu)
    res = jax.ShapeDtypeStruct((1, 4, 2048), jnp.bfloat16, sharding=on_gpu)

    def settled_count(*, is_settled: bool) -> int:
        with (compiling_for("sm90", mesh),
              generation.chosen(grouped_matmul="mosaic", gemm_epilogue="fused"),
              generation.routes() as routes):
            compiled = program.executable(x, w, res, is_settled=is_settled)
        assert any(r.choice == generation.Choice.GEMM_EPILOGUE and r.kernel == "fused" for r in routes), (
            routes)
        compiling.settled_reads(compiled)
        (module,) = hlo.compiled_modules(compiled)
        calls = [(each.custom_call_target, dict(each.frontend_attributes.map))
                 for comp in hlo.walk(module).computations for each in comp.instructions
                 if each.opcode == "custom-call"]
        return sum(bool(attrs.get(compiling.SETTLED)) for _, attrs in calls)

    assert settled_count(is_settled=True) > 0
    assert settled_count(is_settled=False) == 0

    # A sharding-changing `sharding_constraint` / `reshard` (e.g. weight all-gather from sharded to
    # replicated on a 2-device mesh) must NEVER inherit `settled`, whereas a storage-preserving view/
    # constraint keeps it.
    from jax.sharding import AxisType

    from dew.algebra import shards
    from dew.nn import derivative_kinds, derivatives

    mesh2 = jax.make_mesh((2,), ("fsdp",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    sharded_s = NamedSharding(mesh2, PartitionSpec("fsdp", None))
    replicated_s = NamedSharding(mesh2, PartitionSpec(None, None))
    w_sharded = jax.ShapeDtypeStruct((4, 8), jnp.bfloat16, sharding=sharded_s)

    def gathered_and_kept(weight):
        with bodies.settled(weight):
            kept_w = derivatives.marked(derivative_kinds.Protected(), lambda a: a)(weight)
            same_view = weight.reshape(1, 4, 8)
            same_c = jax.lax.with_sharding_constraint(weight, sharded_s)
            gathered = jax.sharding.reshard(weight, replicated_s)
            return kept_w, same_view, same_c, gathered

    with jax.set_mesh(mesh2):
        traced = jax.make_jaxpr(gathered_and_kept)(w_sharded).jaxpr
    found = shards.settled_vars(traced)
    w_in = traced.invars[0]
    _kept_out, view_out, same_c_out, gathered_out = traced.outvars
    assert w_in in found and view_out in found and same_c_out in found
    assert gathered_out not in found

    # On a 2-device Auto mesh, an unconstrained `sharding_constraint` can also emit a collective and must
    # not propagate `settled` across the constraint.
    auto_mesh = jax.make_mesh((2,), ("fsdp",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
    auto_w = jax.ShapeDtypeStruct((4, 8), jnp.bfloat16,
                                  sharding=NamedSharding(auto_mesh, PartitionSpec()))
    with jax.set_mesh(auto_mesh):
        auto_traced = jax.make_jaxpr(
            lambda w: jax.lax.with_sharding_constraint(
                w, NamedSharding(auto_mesh, PartitionSpec(None, None)))
        )(auto_w).jaxpr
    auto_found = shards.settled_vars(auto_traced, frozenset({auto_traced.invars[0]}))
    assert auto_traced.invars[0] in auto_found and auto_traced.outvars[0] not in auto_found


PLACED = ("called in a block", "in none", "pulled back in a block",
          "a global setting changed before the pullback")


@pytest.mark.parametrize("placed", PLACED)
def test_a_reverse_traced_at_transposition_reads_the_trace_context_its_call_stood_in(placed):
    """Differentiated around the block that calls them (`generation.chosen`: a module's named implementation),
    a declared reverse's backward (`declared_derivative`) and a linear map's pullback
    (`generation.linear_map`), which JAX traces at transposition, outside that block, within another, or
    after a global setting changed (JAX's default matmul precision), run under the choices and settings
    their call stood in, as their forwards do (`_cache.carried`); called outside any block, under none."""
    from dew.nn import derivative_kinds, derivatives
    from dew.nn.kernels import generation

    seen = set()
    called = "xla" if placed == "called in a block" else None

    def note(where):
        seen.add((where, generation.kernel_named("grouped_matmul"), jax.config.jax_default_matmul_precision))

    def forward(x):
        note("forward")
        return x * x, x

    def backward(x, cotangent):
        note("backward")
        return (2 * x * cotangent,)

    def pullback(scale, cotangent):
        note("pullback")
        return cotangent * scale

    square = derivatives.declared_derivative(derivative_kinds.Protected(), lambda x: x * x, forward, backward)

    def block(implementation):
        return generation.chosen(**({"grouped_matmul": implementation} if implementation else {}))

    def loss(x):
        with block(called):
            scaled = generation.linear_map(lambda scale, moving: moving * scale, pullback, jnp.float32(3), x)
            return jnp.sum(square(x) + scaled)

    # Each case's own program (its operand's length), none taking another's held spans, whose traces these
    # notes are.
    x = jnp.arange(4.0 + PLACED.index(placed), dtype=jnp.float32)
    precision = before = jax.config.jax_default_matmul_precision
    if placed == "a global setting changed before the pullback":
        # Eager: the pullback's backward traced where it is called, after the setting moved back.
        precision = "bfloat16" if before != "bfloat16" else "float32"
        jax.config.update("jax_default_matmul_precision", precision)
        try:
            value, pull = jax.vjp(loss, x)
        finally:
            jax.config.update("jax_default_matmul_precision", before)
        (gradient,) = pull(jnp.ones_like(value))
    else:
        def stepped(x):
            value, pull = jax.vjp(loss, x)
            with block("xla" if placed == "pulled back in a block" else None):
                return pull(jnp.ones_like(value))[0]

        gradient = jax.jit(stepped)(x)
    np.testing.assert_array_equal(gradient, 2 * np.asarray(x) + 3)
    assert seen == {(where, called, precision) for where in ("forward", "backward", "pullback")}, seen


def test_a_launchs_second_order_is_as_exact_as_its_twins():
    """A launch's second order and its pullback with the gain frozen are as exact as its twin's (check 1)."""
    bound, eager, _ = _launch()

    def orders(site):
        def run(x, gain, weight, dx, dgain, dweight, cotangent):
            def pulled(x, parameters):
                return jax.vjp(site, x, parameters)[1](cotangent)
            second = jax.jvp(pulled, (x, (gain, weight)), (dx, (dgain, dweight)))[1]
            frozen = jax.vjp(lambda x, weight: site(x, (gain, weight)), x, weight)[1](cotangent)
            return second, frozen
        return run

    def draw(seed):
        return (*normal_draw(6510 + 3 * seed, (4, 8), (8,), (8, 6)),
                *normal_draw(6511 + 3 * seed, (4, 8), (8,), (8, 6)), *normal_draw(6512 + 3 * seed, (4, 6)))

    label = "a launch bound to its twin's second order and frozen pullback"
    assert_as_exact(orders(bound), orders(eager), draw, label,
                    seeds=seeds_for(orders(eager), draw, label, dew_fn=orders(bound)))


def test_a_leaf_maps_launch_holds_every_order():
    """An update's maps alike over its leaves, the pass's one launch over them on an H100 (`leaves.leaf_maps`,
    `rows.leaves`, interpreted off a GPU), bound with the maps as written its meaning: every order of the
    function rewritten, its reverse among them, is the maps', a launch's own transpose none."""
    from kernel_outputs import launched_outputs

    from dew import algebra
    from dew.nn.kernels import generation

    def maps(x, y):
        return jnp.sum(x * x + x) + jnp.sum(y * y + y)

    primals = normal_draw(6513, (4096,), (8192,))
    along = normal_draw(6514, (4096,), (8192,))
    (cotangent,) = normal_draw(6515, ())
    with generation.assumed("sm90"):
        rewritten = algebra.rewritten(maps, kernels=True)
        assert ["leaf_maps" in label for label, _ in launched_outputs(rewritten, *primals)] == [True]
        assert_contract(rewritten, primals, along, cotangent, "an update's leaf maps under the pass",
                        truth_fn=maps, plain_fn=maps)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_a_generated_body_takes_its_float_literal_at_its_operands_width(dtype):
    """The emitted logistic tangent uses literals at the width of its operands."""
    from dew.algebra import tangent_cases_derived

    with jax.enable_x64(new_val=dtype == jnp.float64):
        x = jnp.zeros((4,), dtype)
        direction = jnp.asarray([1.0, -2.0, 4.0, 0.5], dtype)
        value = jnp.asarray([0.5, 0.25, 0.75, 0.125], dtype)
        (found,) = tangent_cases_derived._logistic_0(x, direction, value)
    assert found.dtype == dtype
    np.testing.assert_array_equal(np.asarray(found, np.float64), [0.25, -0.375, 0.75, 0.0546875])


def test_a_decayed_pair_holds_its_derivatives():
    keys = jnp.asarray([[2.0, 0.0], [0.0, 0.0]], jnp.float32)
    decay = jnp.zeros((2, 2, 2), jnp.float32).at[1, 0, 0].set(0.5)

    def paired(x):
        rows = jnp.zeros_like(keys).at[1, 0].set(x)
        return scan._paired(rows, keys, decay)[1, 0]

    assert jax.jit(jax.grad(jax.grad(lambda x: jnp.square(paired(x)))))(jnp.float32(3)) == 2


@pytest.mark.parametrize("factored", [False, True], ids=["diagonal", "factored"])
def test_a_reset_key_keeps_a_nan_factor_out_of_its_pair_and_its_derivatives(factored):
    """A key reset between a pair's tokens (a `-0.0` decay) keeps the other factor's NaN out of the pair's
    value and its derivatives, its live key read as written: `1 * 2 = 2`, the reset key's direction 0."""
    right = jnp.asarray([[[np.nan, 2.0]]], jnp.float32)
    reset = jnp.asarray([-0.0, 1.0], jnp.float32)

    def pair(left):
        group = ((left, right, reset.reshape(1, 1, 2), jnp.ones((1, 1, 2), jnp.float32)) if factored
                 else (left, right, reset.reshape(1, 1, 1, 2), None))
        (found,) = scan._portable_pairs(group)
        return found[0, 0, 0]

    left = jnp.ones((1, 1, 2), jnp.float32)
    value, tangent = jax.jvp(pair, (left,), (jnp.asarray([[[1.0, 0.0]]], jnp.float32),))
    assert float(value) == 2.0 and float(tangent) == 0.0
    np.testing.assert_array_equal(np.asarray(jax.grad(pair)(left)), [[[0.0, 2.0]]])


def test_a_held_group_of_decayed_pairs_keeps_its_symbolic_zero_tangent():
    """A wholly held group of decayed pairs keeps a symbolic zero tangent, so a root of its zero pairs adds
    nothing: the derivative is 1 forward and reverse, where an instantiated zero gave NaN."""
    # A block of one row, one key and one channel each (`[block, rows, channels]`, the decay's
    # `[block, rows, keys, channels]`), the groups joined along their blocks as a walk joins them.
    ones, decay = jnp.ones((1, 1, 1), jnp.float32), jnp.ones((1, 1, 1, 1), jnp.float32)

    def total(x):
        moving, held = scan._portable_pairs((x, ones, decay, None), (jnp.zeros_like(ones), ones, decay, None))
        return jnp.sum(moving + jnp.sqrt(held))

    _, tangent = jax.jvp(total, (ones,), (ones,))
    assert float(tangent) == 1.0
    assert float(jax.grad(total)(ones).sum()) == 1.0


def test_a_bound_meanings_output_its_directions_never_reach_keeps_its_symbolic_zero():
    """An output whose custom rule drops its tangent keeps a symbolic zero, so the derivative is `2 x dx`."""
    from dew.nn.derivatives import Realization, Statement, bind

    @jax.custom_jvp
    def dropped(x):
        return x * 0.0

    dropped.defjvp(lambda primals, tangents: (dropped(*primals), jnp.zeros_like(primals[0])))

    def meaning(x):
        return x * x, dropped(x)

    bound = bind(Statement("test_a_bound_meaning_holds_every_order", meaning=meaning), Realization(meaning))

    def total(x):
        square, zero = bound(x)
        return jnp.sum(square + jnp.sqrt(zero))

    x, dx = jnp.asarray([1.5, -2.0], jnp.float32), jnp.asarray([0.25, 1.0], jnp.float32)
    _, tangent = jax.jvp(total, (x,), (dx,))
    assert float(tangent) == float(jnp.sum(2 * x * dx))


@pytest.mark.parametrize("effect", ["a Ref", "an ordered callback"])
def test_a_bound_meanings_tangent_through_an_effect_keeps_every_output(effect):
    """An output whose rule carries its direction through a Ref or ordered callbacks keeps that direction."""
    from jax.experimental import io_callback

    from dew.nn.derivatives import Realization, Statement, bind

    held = []

    def saved(direction):
        held.append(np.asarray(direction))
        return np.zeros((), np.int32)

    @jax.custom_jvp
    def carried(x):
        return x

    @carried.defjvp
    def _(primals, tangents):
        (x,), (dx,) = primals, tangents
        if effect == "a Ref":
            kept = jax.new_ref(jnp.zeros_like(dx))
            kept[...] = dx
            return x, jax.freeze(kept)
        io_callback(saved, jax.ShapeDtypeStruct((), jnp.int32), dx, ordered=True)
        return x, io_callback(lambda: held[-1], jax.ShapeDtypeStruct(dx.shape, dx.dtype), ordered=True)

    def meaning(x):
        return x * 1.0, carried(x)

    bound = bind(Statement("test_a_bound_meaning_holds_every_order", meaning=meaning), Realization(meaning))
    x, dx = jnp.asarray([1.5, -2.0], jnp.float32), jnp.asarray([0.25, 1.0], jnp.float32)
    _, (first, second) = jax.jvp(bound, (x,), (dx,))
    np.testing.assert_array_equal(np.asarray(first), np.asarray(dx))
    np.testing.assert_array_equal(np.asarray(second), np.asarray(dx))


def test_a_generated_module_whose_tables_are_not_its_declarations_is_refused():
    """A surrogate over a generated module whose table lacks or adds a declared case is refused."""
    from dew.algebra import format_cases_derived

    for change in ("missing", "extra"):
        tables = {}
        for _, case in format_cases.ROUNDED.cases:
            for name in (case.name, *map(case.tangent_name, case.tangents)):
                held = _generated.table(format_cases_derived, name)
                copied = _generated.Forms(single=held.single, cases=dict(held.cases))
                tables[_generated.table_name(name)] = copied
        rows = tables[_generated.table_name("rounded")].cases
        if change == "missing":
            rows.pop(next(iter(rows)))
        else:
            rows["default", "sm90", ((((3, 5), "float32"),))] = next(iter(rows.values()))
        with pytest.raises(ValueError):
            format_cases.ROUNDED.assembled(types.SimpleNamespace(**tables))


def test_a_launch_called_with_a_tree_of_operands_is_declared_with_its_layout():
    """A launch over a tuple of sides declares each span its reader replays as its statement through its
    layout (row 13588): its value as the meaning, its pullback as the meaning's reverse mode (row 16710), each
    under the launch's contract; one closing over the enclosing trace's value is declared as none."""
    from jax.core import ShapedArray
    from reference_error import equations

    from dew.nn.derivative_kinds import KernelGlue, marked_call_p
    from dew.nn.derivatives import Realization, Statement, bind

    def meaning(sides, w):
        side, factor = sides
        return side * factor * w

    def declared_spans(closed):
        return [equation for equation in equations(closed.jaxpr) if equation.primitive is marked_call_p
                and isinstance(equation.params["kind"], KernelGlue) and equation.params["kind"].layout]

    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=meaning)
    launched = bind(statement, Realization(meaning, launch=True))
    side, factor, w = jnp.arange(1.0, 4.0), jnp.float32(3.0), jnp.full((3,), 2.0)

    def loss(side, factor, w):
        return launched((side, factor), w).sum()

    closed = jax.make_jaxpr(jax.value_and_grad(loss, argnums=(0, 1, 2)))(side, factor, w)
    spans = declared_spans(closed)
    assert spans, closed

    def typed(atoms):
        avals = [atom.aval for atom in atoms]
        assert all(isinstance(aval, ShapedArray) for aval in avals), avals
        return [jax.ShapeDtypeStruct(aval.shape, aval.dtype) for aval in avals
                if isinstance(aval, ShapedArray)]

    for span in spans:
        kind = span.params["kind"]
        assert kind.declared.contract == statement.contract, kind
        replayed = jax.eval_shape(functools.partial(kind.layout, kind.declared.meaning), *typed(span.invars))
        assert jax.tree.leaves(replayed) == typed(span.outvars), (span, replayed)
    assert any(span.params["kind"].declared is statement for span in spans), spans
    np.testing.assert_array_equal(np.asarray(spans[0].params["kind"].layout(meaning, side, factor, w)),
                                  np.asarray(launched((side, factor), w)))

    def enclosed(side, factor, w):
        def closing(sides, w):
            return sides[0] * factor * w

        held = bind(Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=closing),
                    Realization(closing, launch=True))
        return held((side, side), w).sum()

    assert not declared_spans(jax.make_jaxpr(jax.grad(enclosed))(side, factor, w))


def test_a_launch_stating_its_own_pullback_takes_it_in_the_wide_pullbacks_place():
    """A launch takes the stated reverse with its saved forward value, while forward mode stays the
    meaning's; saved values or dropped outputs without a pullback are refused (row 15786)."""
    from dew.nn.derivatives import Realization, Statement, bind

    def forward(x, w):
        return x * w, (w + 1.0,)

    def pulled(saved, operands, cotangent, live):
        (shifted,) = saved
        x, _ = operands
        (arrived,) = jax.tree.leaves(cotangent)
        found = {0: arrived * shifted, 1: (arrived * x).sum()}
        return tuple(found[index] for index in live)

    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=lambda x, w: x * w)
    launched = bind(statement, Realization(lambda x, w: x * w, launch=True, pulled=pulled, forward=forward))
    x, w = jnp.arange(1.0, 4.0), jnp.asarray(2.0)
    in_x, in_w = jax.grad(lambda x, w: launched(x, w).sum(), argnums=(0, 1))(x, w)
    np.testing.assert_array_equal(np.asarray(in_x), np.full(3, 3.0, np.float32))
    assert float(in_w) == float(x.sum())
    tangent = jax.jvp(lambda x: launched(x, w), (x,), (jnp.ones(3),))[1]
    np.testing.assert_array_equal(np.asarray(tangent), np.full(3, 2.0, np.float32))
    with pytest.raises(ValueError):
        Realization(lambda x, w: x * w, launch=True, forward=forward)


def test_a_wide_pullback_of_a_meaning_with_a_float64_region_takes_its_types():
    """A meaning holding a region traced under x64 (`jax.enable_x64`: float64 values, their zeros a float64
    literal's) in a float32 process pulls back wide (`widening.wide_pullback`, a launch's statement of its
    reverse mode) to its exact cotangent: each of its equations is bound again under the x64 setting its
    types need (`programs.typed_widths`), so none makes float32 values where its program states float64
    (a select of the region's zeros beside its float64 cotangent, as a GRPO step's pullback met)."""
    from dew.nn import widening

    def meaning(x):
        with jax.enable_x64(new_val=True):
            wide = x.astype(jnp.float64)
            kept = jnp.where(wide > 0, wide * wide, 0.0)
        return kept.astype(jnp.float32)

    x = np.asarray([-1.5, 0.5, 2.0, -0.25], np.float32)
    cotangent = np.asarray([1.0, 2.0, 3.0, 4.0], np.float32)
    (pulled,) = widening.wide_pullback(meaning, (jnp.asarray(x),), jnp.asarray(cotangent))
    assert pulled.dtype == np.float32
    np.testing.assert_array_equal(np.asarray(pulled), np.where(x > 0, 2 * x * cotangent, 0))


def test_a_launchs_forward_is_told_the_leaves_a_derivative_reaches():
    """The launch reports live leaves to `Realization.live_forward`. Invalid choices of launch
    and nested are refused."""
    from dew.nn.derivatives import Realization, Statement, bind

    told = []

    def forward(x, w, *, live):
        told.append(tuple(live))
        return x * w, ()

    def pulled(saved, operands, cotangent, live):
        del saved
        x, w = operands
        (arrived,) = jax.tree.leaves(cotangent)
        found = {0: arrived * w, 1: (arrived * x).sum()}
        return tuple(found[index] for index in live)

    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=lambda x, w: x * w)
    launched = bind(statement, Realization(lambda x, w: x * w, launch=True, pulled=pulled, forward=forward,
                                           nested=False, live_forward=True))
    x, w = jnp.arange(1.0, 4.0), jnp.asarray(2.0)
    np.testing.assert_array_equal(np.asarray(jax.grad(lambda x: launched(x, w).sum())(x)),
                                  np.full(3, 2.0, np.float32))
    assert told and told[-1] == (0,), told
    # Undifferentiated, it runs its realization's value: no live leaves to tell a forward.
    count = len(told)
    np.testing.assert_array_equal(np.asarray(launched(x, w)), np.asarray(x * w))
    assert len(told) == count, told
    for policy in ({"live_forward": True}, {"traced": True}):
        with pytest.raises(ValueError):
            Realization(lambda x, w: x * w, **policy)
    with pytest.raises(ValueError):
        Realization(lambda x, w: x * w, launch=True, pulled=pulled, forward=forward, live_forward=True)
    with pytest.raises(ValueError):
        Realization(lambda x, w: x * w, launch=True, nested=False, live_forward=True)


def test_a_stated_reverses_unnested_forward_keeps_the_values_it_names_under_an_enclosing_remat():
    """A stated reverse (`Realization.pulled`) whose forward names what its pullback reads
    (`checkpoint_name`), run unnested (`nested=False`): under an enclosing remat saving that name alone
    (`save_only_these_names`, a loop's layer remat), its gradient reads the saved value and never runs its
    forward again, where nested the name sits inside its own custom JVP, which the policy never sees, and the
    backward replays the forward; its gradient the pullback's either way."""
    from jax.ad_checkpoint import checkpoint_name

    from dew.nn import programs
    from dew.nn.derivatives import Realization, Statement, bind

    def forward(x):
        grown = checkpoint_name(jnp.exp(x), "grown")
        return grown, grown

    def pulled(grown, operands, cotangent, live):
        del operands
        return (grown * cotangent,) if live else ()

    x = jnp.asarray([0.5, -1.0, 2.0], jnp.float32)
    policy = jax.checkpoint_policies.save_only_these_names("grown")
    runs = {}
    for nested in (False, True):
        bound = bind(Statement("test_a_stated_reverse_holds_every_order", meaning=jnp.exp),
                     Realization(jnp.exp, pulled=pulled, forward=forward, nested=nested))
        loss = jax.checkpoint(lambda x, bound=bound: (3.0 * bound(x)).sum(), policy=policy)
        np.testing.assert_array_equal(np.asarray(jax.grad(loss)(x)), np.asarray(jnp.exp(x) * 3.0))
        program = jax.make_jaxpr(jax.grad(loss))(x)
        runs[nested] = sum(equation.primitive.name == "exp" for equation in programs.equations(program.jaxpr))
    assert runs == {False: 1, True: 2}, runs


def _gathered_twice(tokens, matrix):
    """A meaning reading `tokens`' first row by two routes (a gather) into an fp32 product by `matrix`."""
    rows = tokens[jnp.asarray([0, 0])]
    return jnp.dot(rows.astype(jnp.float32), matrix.astype(jnp.float32))


def _tokens_cotangent(meaning, tokens, matrix):
    """The cotangent of `tokens` under `meaning`, two routes' rows at output cotangents 256 and -255.5."""
    cotangent = jnp.zeros((2, 4), jnp.float32).at[:, 0].set(jnp.asarray([256.0, -255.5]))
    return jax.vjp(lambda tokens: meaning(tokens, matrix), tokens)[1](cotangent)[0]


def _second_order(meaning, tokens, matrix):
    """Forward over reverse: `_tokens_cotangent`'s tangent along `matrix`'s own values, under `jax.jit`."""
    return jax.jit(lambda: jax.jvp(functools.partial(_tokens_cotangent, meaning, tokens), (matrix,),
                                   (matrix,))[1])()


def _projected(tokens, matrix):
    from dew.nn.kernels import xla_products

    return xla_products.portable_projection(tokens[jnp.asarray([0, 0])], matrix, jnp.asarray([2], jnp.int32),
                                            jnp.bfloat16, None, jnp.float32)


@pytest.mark.parametrize("routes", ["a gather", "a declared tangent's rule"])
def test_a_launchs_routes_sum_their_cotangents_wide_at_every_order(routes):
    """A token read by two routes, gathered or into the portable grouped projection through its declared
    rule's span, sums its cotangents 256 and -255.5 in float32 and rounds once to 0.5, eager, jitted and
    forward over reverse, where rounding each to bf16 first summed 0 (rows 15786, 13588); routes that meet
    nowhere give JAX's own second order, bit for bit."""
    meaning, matrix = ((_gathered_twice, jnp.eye(4, dtype=jnp.bfloat16)) if routes == "a gather"
                       else (_projected, jnp.eye(4, dtype=jnp.bfloat16)[None]))
    launched, tokens = bound_launch(meaning), jnp.ones((1, 4), jnp.bfloat16)
    found = [_tokens_cotangent(launched, tokens, matrix),
             jax.jit(functools.partial(_tokens_cotangent, launched))(tokens, matrix),
             _second_order(launched, tokens, matrix)]
    assert [(value.dtype, float(value[0, 0])) for value in found] == [(jnp.bfloat16, 0.5)] * 3, found
    if routes == "a gather":
        def apart(tokens, matrix):
            return jnp.dot(tokens.astype(jnp.float32), matrix.astype(jnp.float32))

        rows = jnp.asarray([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], jnp.bfloat16)
        np.testing.assert_array_equal(np.asarray(_second_order(bound_launch(apart), rows, matrix)),
                                      np.asarray(_second_order(apart, rows, matrix)))


def _unread_outputs_launch(case: str):
    """A launch whose loss reads its first output alone (`UNREAD_OUTPUTS`)."""
    from dew.nn.derivative_kinds import KernelGlue

    if case in ("a structural None", "a second output"):
        return bound_launch({"a structural None": lambda x: (x * x, None),
                           "a second output": lambda x: (x * x, x + 1.0)}[case])

    def portable(x):
        return x * x, None, x + 1.0

    def forward(x):
        return portable(x), ()

    def backward(saved, operands, cotangent, live):
        del saved, live
        (x,) = operands
        square, _, shifted = cotangent
        return (2 * x * square if shifted is None else 2 * x * square + shifted,)

    return linear_tangent(forward, backward, portable, kind=KernelGlue(), live_cotangents=True,
                          zero_cotangents=True, wide_orders=case.endswith("wide"))


UNREAD_OUTPUTS = ("a structural None", "a second output", "an unreached output, wide",
                  "an unreached output, typed")
"""Launches whose loss reads one output beside a structural None or a second output (row 15871), and one whose
own pullback takes an unreached output as None, its higher order summing its routes wide or JAX's own."""


@pytest.mark.parametrize("case", UNREAD_OUTPUTS)
def test_a_launchs_second_order_reads_the_cotangents_of_its_outputs_alone(case):
    """Forward over reverse through a launch whose loss reads its first output alone gives `2 dx`."""
    launch = _unread_outputs_launch(case)
    x, dx = jnp.asarray([1.5, -2.0], jnp.float32), jnp.asarray([0.25, 1.0], jnp.float32)
    _, second = jax.jvp(jax.grad(lambda x: jnp.sum(launch(x)[0])), (x,), (dx,))
    np.testing.assert_array_equal(np.asarray(second), np.asarray(2 * dx))


def test_a_launchs_overlapping_maximum_windows_sum_their_cotangents_wide():
    """Overlapping maximum windows selecting one input sum their cotangents wide to 0.5 (row 15786)."""

    def windows(x):
        return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (2,), (1,), "VALID").astype(jnp.float32)

    x = jnp.asarray([1.0, 2.0, 1.0], jnp.bfloat16)
    pulled = jax.jit(lambda x: jax.vjp(bound_launch(windows), x)[1](jnp.asarray([256.0, -255.5]))[0])(x)
    assert pulled.dtype == jnp.bfloat16
    assert [float(value) for value in pulled] == [0.0, 0.5, 0.0], pulled


@pytest.mark.parametrize("case", ["remat", pytest.param("sharded jit", marks=pytest.mark.mesh(devices=2))])
def test_a_widened_pullback_keeps_the_nested_derivative_and_placement(case):
    """In float32 a widened pullback must give the original gradient and placement exactly."""
    from contract_support import normal_drawn
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    def gradients(meaning, x, w, argnums):
        def pulled(fn):
            return jax.jit(jax.grad(lambda a, b: fn(a, b).sum(), argnums=argnums))(x, w)
        return pulled(bound_launch(meaning)), pulled(meaning)

    if case == "remat":
        def checkpoint(x, w):
            return jax.checkpoint(lambda value: jax.nn.relu(value) * value)(x) * w

        actual, expected = gradients(checkpoint, *normal_drawn(15786, (8,), (8,))(0), (0, 1))
    else:
        mesh = jax.make_mesh((2,), ("rows",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
        whole = NamedSharding(mesh, PartitionSpec())

        def squared(x, w):
            return jax.jit(lambda x: x * x, out_shardings=whole)(x) * w

        with jax.set_mesh(mesh):
            x = jax.device_put(jnp.arange(1.0, 9.0), NamedSharding(mesh, PartitionSpec("rows")))
            w = jax.device_put(jnp.full((8,), 3.0), whole)
            actual, expected = gradients(squared, x, w, 0)
        assert actual.sharding.spec == expected.sharding.spec
    for found, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(found, reference)


def test_a_launchs_widened_branch_keeps_its_platforms_arms_unlowered():
    """A widened platform choice keeps its arms' platforms: its gradient on a CPU lowers the CPU arm alone."""
    from jax.extend import core as jcore
    from jax.interpreters import ad, mlir

    gpu_only = jcore.Primitive("dew_test_gpu_only")
    gpu_only.def_abstract_eval(lambda x: x)
    ad.deflinear(gpu_only, lambda cotangent: [gpu_only.bind(cotangent)])
    mlir.register_lowering(gpu_only, mlir.lower_fun(lambda x: x, multiple_results=False), platform="cuda")

    def meaning(x, w):
        chosen = jax.lax.platform_dependent(x, cpu=lambda x: x * x, cuda=lambda x: gpu_only.bind(x) * x)
        return chosen * w

    x, w = jnp.arange(1.0, 5.0), jnp.full((4,), 3.0)
    found = jax.jit(jax.grad(lambda x, w: bound_launch(meaning)(x, w).sum()))(x, w)
    np.testing.assert_array_equal(np.asarray(found), np.asarray(2.0 * x * w))


@pytest.mark.mesh(devices=2)
def test_a_launchs_collective_route_stays_typed_beside_a_local_route():
    """In a checked `shard_map`, a local route is widened while every collective of the gradient communicates
    bf16 (row 15786)."""
    from jax.core import ShapedArray
    from jax.sharding import AxisType, PartitionSpec
    from reference_error import equations

    from dew.nn import widening

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])

    def meaning(x, w):
        return x * w, w * 2

    def local(x, w):
        made, kept = bound_launch(meaning)(x, w)
        return jax.lax.psum(made.sum(), "data") + kept.sum()

    split = jax.shard_map(local, mesh=mesh, in_specs=(PartitionSpec("data"), PartitionSpec()),
                          out_specs=PartitionSpec(), check_vma=True)
    x, w = jnp.ones((2, 4), jnp.bfloat16), jnp.full((4,), 2.0, jnp.bfloat16)
    closed = jax.make_jaxpr(jax.grad(split, argnums=1))(x, w)
    communicated = [str(atom.aval.dtype) for equation in equations(closed.jaxpr)
                    if equation.primitive in widening.COLLECTIVES for atom in equation.invars
                    if isinstance(atom.aval, ShapedArray) and jnp.issubdtype(atom.aval.dtype, jnp.floating)]
    assert communicated and set(communicated) == {"bfloat16"}, communicated


@pytest.mark.mesh(devices=2)
def test_a_launchs_placed_parameter_gradient_is_constrained_where_its_formation_reads_it():
    """A placed weight's gradient is constrained to its placement before the gradients' formation reads it
    (row 15877); a placement of another leaf count is refused."""
    from jax.extend import core as jcore
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.derivatives import Realization, Statement, bind

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
    split = NamedSharding(mesh, PartitionSpec("data"))

    def product(x, w):
        return jnp.dot(x, w, preferred_element_type=jnp.float32)

    x = jax.ShapeDtypeStruct((8, 16), jnp.float32, sharding=split)
    w = jax.ShapeDtypeStruct((16, 4), jnp.float32, sharding=split)

    def gradient(placed):
        launched = bind(Statement("test_a_bound_launch_holds_every_order", meaning=product),
                        Realization(product, launch=True, placed=placed))
        return lambda x, w: jax.grad(lambda w: launched(x, w).sum())(w)

    def constrained_into_formation(placed) -> bool:
        # A placement constraint whose result the formation's barrier reads, in any body of the program.
        def held(jaxpr) -> bool:
            constrained = {var for equation in jaxpr.eqns if equation.primitive.name == "sharding_constraint"
                           for var in equation.outvars}
            return any(equation.primitive is jax.lax.optimization_barrier_p
                       and constrained & set(equation.invars) for equation in jaxpr.eqns) or any(
                held(inner) for inner in jcore.subjaxprs(jaxpr))

        with jax.set_mesh(mesh):
            return held(jax.make_jaxpr(gradient(placed))(x, w).jaxpr)

    assert constrained_into_formation((PartitionSpec("data"),)) and not constrained_into_formation(())
    with pytest.raises(ValueError):
        constrained_into_formation((PartitionSpec("data"), None))
    # Refused with the parameter held still too: the input's cotangent alone is formed.
    launched = bind(Statement("test_a_bound_launch_holds_every_order", meaning=product),
                    Realization(product, launch=True, placed=(PartitionSpec("data"), None)))
    with pytest.raises(ValueError):
        jax.grad(lambda x: launched(x, jnp.ones((16, 4))).sum())(jnp.ones((8, 16)))





@pytest.mark.parametrize("inner", ["inline", "jit"])
@pytest.mark.parametrize("staging", ["jax.jit", "dew.jit"])
def test_a_launchs_wide_derivative_reads_its_upcasts_narrow_under_any_jit(staging, inner):
    """Under JAX and Dew JIT, every backward gated MLP product whose operands are
    bf16 values or their exact upcasts reads bf16 and sums in float32 (row 15786); the products reading
    SwiGLU's float32 cotangent read it as it is."""
    from contract_support import normal_drawn
    from reference_error import equations, with_gradients

    import dew

    def multiplied(left, right):
        return jax.lax.dot_general(left, right, (((left.ndim - 1,), (0,)), ((), ())),
                                   preferred_element_type=jnp.float32)

    product = jax.jit(multiplied) if inner == "jit" else multiplied

    def mlp(x, weights):
        gate, up, down = weights
        hidden = (jax.nn.silu(product(x, gate)) * product(x, up)).astype(jnp.bfloat16)
        return product(hidden, down).astype(jnp.bfloat16)

    def launched(x, gate, up, down):
        return bound_launch(mlp)(x, (gate, up, down))

    def plain(x, gate, up, down):
        return mlp(x, (gate, up, down))

    def wide(x, gate, up, down):
        x, gate, up, down = (each.astype(jnp.float64) for each in (x, gate, up, down))
        return (jax.nn.silu(x @ gate) * (x @ up)) @ down

    rows, width, hidden, out = 64, 128, 256, 96
    sizes = ((rows, width), (width, hidden), (width, hidden), (hidden, out))
    staged = jax.jit if staging == "jax.jit" else dew.jit
    stepped = staged(with_gradients(launched))
    traced = stepped.trace(*(jax.ShapeDtypeStruct(size, jnp.bfloat16) for size in (*sizes, (rows, out))))

    def pair(*shapes):
        return tuple(sorted(tuple(shape) for shape in shapes))

    def summed(equation) -> str:
        # The dtype a product sums in: its stated preset's (a product the pass narrows to its result's dtype
        # states its own preset, float32 sums, `dew.algebra.xla_dots`), else its result's.
        precision = equation.params["precision"]
        preset = precision.accumulation_type if isinstance(precision, jax.lax.DotAlgorithmPreset) else None
        return str(jnp.dtype(preset or equation.outvars[0].aval.dtype))

    found = {}
    for equation in equations(traced.jaxpr):
        if equation.primitive is jax.lax.dot_general_p:
            read = equation.invars[:2]
            found.setdefault(pair(*(atom.aval.shape for atom in read)), set()).add(
                (*sorted(str(atom.aval.dtype) for atom in read), summed(equation)))
    narrow = ("bfloat16", "bfloat16", "float32")
    # The pre-activations (x by the gate or up), the output (hidden by down), the hidden value's cotangent
    # (the output's by down) and down's weight gradient (hidden by the output's cotangent).
    for shapes in (pair((rows, width), (width, hidden)), pair((rows, hidden), (hidden, out)),
                   pair((rows, out), (hidden, out)), pair((rows, hidden), (rows, out))):
        assert found[shapes] == {narrow}, (shapes, found)
    # The gate's and up's weight gradients (x by SwiGLU's cotangent) and the input's cotangent (SwiGLU's by
    # the gate or up): SwiGLU's float32 cotangent read as it is, never narrowed, each summed in float32.
    for shapes in (pair((rows, width), (rows, hidden)), pair((rows, hidden), (width, hidden))):
        assert found[shapes] and all(
            "float32" in dtypes[:2] and dtypes[2] == "float32" for dtypes in found[shapes]), (shapes, found)
    operands = normal_drawn(15786, *sizes, dtype=jnp.bfloat16)
    cotangent = normal_drawn(15787, (rows, out), dtype=jnp.bfloat16)
    assert_as_exact(stepped, jax.jit(with_gradients(plain)), lambda seed: (*operands(seed), *cotangent(seed)),
                    f"a launch's wide derivative, {staging}", seeds=8, truth_fn=with_gradients(wide))


def test_a_launchs_derivatives_read_its_meanings_own_roundings():
    """nGPT preserves the float16 rounding in the forward and wide reverse passes. A gate
    of 1 by a gain of 2^-26 moves nothing (row 15786)."""
    from dew.nn import ngpt

    frozen, width = 4, 8
    gate = jnp.ones((2, width), jnp.float16)
    up = jnp.ones((2, width), jnp.float32)
    gate_gain = jnp.asarray([2.0 ** -26] * frozen + [1.0] * (width - frozen), jnp.float32)
    up_gain = jnp.ones((width,), jnp.float32)
    operands = (gate, up, gate_gain, up_gain)
    direction = (jnp.zeros_like(gate), jnp.broadcast_to(2.0 ** 10 * jnp.arange(1.0, width + 1), up.shape),
                 jnp.zeros_like(gate_gain), jnp.zeros_like(up_gain))

    def hidden(gate, up, gate_gain, up_gain):
        return ngpt.normed_hidden(gate, up, gate_gain, up_gain, 1.0, jnp.multiply)

    tangent = jax.jit(lambda: jax.jvp(hidden, operands, direction)[1])()
    pulled = jax.jit(lambda: jax.vjp(hidden, *operands)[1](jnp.ones((2, width), jnp.float16)))()
    assert not np.asarray(tangent[:, :frozen], np.float64).any(), tangent
    assert np.asarray(tangent[:, frozen:], np.float64).all(), tangent
    assert not np.asarray(pulled[1][:, :frozen], np.float64).any(), pulled[1]


@pytest.mark.mesh(devices=2)
def test_a_placed_upcast_a_product_reads_narrow_keeps_its_placement():
    """A product narrows its placed upcast without moving it (row 15786)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import widening

    mesh = jax.make_mesh((2,), ("rows",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])

    def program(x, w):
        whole = jnp.astype(x, jnp.float32, device=NamedSharding(mesh, PartitionSpec()))
        return jax.lax.dot_general(whole, w.astype(jnp.float32), (((1,), (0,)), ((), ())))

    with jax.set_mesh(mesh):
        x = jax.device_put(jnp.arange(32, dtype=jnp.bfloat16).reshape(8, 4),
                           NamedSharding(mesh, PartitionSpec("rows")))
        w = jax.device_put(jnp.ones((4, 2), jnp.bfloat16), NamedSharding(mesh, PartitionSpec()))
        plain = jax.jit(program)(x, w)
        narrow = jax.jit(widening.narrowed(program))(x, w)
    assert narrow.sharding.spec == plain.sharding.spec, (narrow.sharding, plain.sharding)
    np.testing.assert_array_equal(np.asarray(narrow), np.asarray(plain))


def test_narrowing_reaches_the_bodies_the_widening_keeps_and_leaves_a_kernels_and_a_rules_as_written():
    """Narrowing reaches products in a jit, a checkpoint and a marked span (row 15862), and leaves a Pallas
    kernel's body and a custom rule's primal as written."""
    from jax.core import ShapedArray
    from jax.experimental import pallas as pl
    from jax.extend import core as jcore

    from dew.nn import programs, widening
    from dew.nn.derivative_kinds import Protected, marked_call_p
    from dew.nn.derivatives import marked

    def upcast_product(x, w):
        return jax.lax.dot_general(x.astype(jnp.float32), w.astype(jnp.float32), (((1,), (0,)), ((), ())))

    def kernel(x_ref, w_ref, out_ref):
        out_ref[...] = upcast_product(x_ref[...], w_ref[...])

    ruled = jax.custom_jvp(upcast_product)
    ruled.defjvp(lambda primals, tangents: (upcast_product(*primals),
                                            upcast_product(tangents[0], primals[1])
                                            + upcast_product(primals[0], tangents[1])))

    def program(x, w):
        launched = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((8, 8), jnp.float32),
                                  interpret=True)(x, w)
        return (jax.jit(upcast_product)(x, w), jax.checkpoint(upcast_product)(x, w),
                marked(Protected(), upcast_product)(x, w), launched, ruled(x, w))

    operand = jnp.ones((8, 8), jnp.bfloat16)
    narrowed = widening.narrowed_products(jax.make_jaxpr(program)(operand, operand).jaxpr)
    calls = {jcore.primitives.jit_p: "jit", jcore.primitives.remat_p: "checkpoint", marked_call_p: "span",
             jcore.primitives.custom_jvp_call_p: "rule"}
    read = {}
    for equation in narrowed.eqns:
        call = "kernel" if programs.opaque(equation) else calls.get(equation.primitive)
        for body in jcore.jaxprs_in_params(equation.params) if call else ():
            read.setdefault(call, set()).update(
                tuple(str(atom.aval.dtype) for atom in (*inner.invars[:2], inner.outvars[0])
                      if isinstance(atom.aval, ShapedArray))
                for inner in programs.equations(body) if inner.primitive is jax.lax.dot_general_p)
    narrow, wide = ("bfloat16", "bfloat16", "float32"), ("float32", "float32", "float32")
    assert read == {"jit": {narrow}, "checkpoint": {narrow}, "span": {narrow}, "kernel": {wide},
                    "rule": {wide}}, read


def test_a_products_narrowing_rounds_back_in_the_products_own_context():
    """The narrowing rounds back beside the product, in its own equation context (row 15862)."""
    from jax.core import ShapedArray
    from jax.extend import core as jcore

    from dew.nn import programs, widening

    def inner(wide, w):
        with jax.named_scope("product"):
            return jax.lax.dot_general(wide, w.astype(jnp.float32), (((1,), (0,)), ((), ())))

    def program(x, w):
        with jax.named_scope("caller"):
            wide = x.astype(jnp.float32)
        return jax.jit(inner)(wide, w)

    operand = jnp.ones((8, 8), jnp.bfloat16)
    narrowed = widening.narrowed_products(jax.make_jaxpr(program)(operand, operand).jaxpr)
    [call] = [equation for equation in narrowed.eqns if equation.primitive is jcore.primitives.jit_p]
    body = list(programs.equations(call.params["jaxpr"]))
    [product] = [equation for equation in body if equation.primitive is jax.lax.dot_general_p]
    [cast] = [equation for equation in body if equation.primitive is jax.lax.convert_element_type_p
              and equation.params["new_dtype"] == jnp.bfloat16]
    read = [str(atom.aval.dtype) for atom in product.invars if isinstance(atom.aval, ShapedArray)]
    assert read == ["bfloat16", "bfloat16"], product
    assert "product" in str(product.source_info.name_stack), product.source_info.name_stack
    assert (cast.source_info, cast.ctx) == (product.source_info, product.ctx), cast


def test_a_widened_spans_kind_states_nothing_its_widened_body_does_not_hold():
    """A protected span's transpose takes the wide pullback and is bound with its classification alone, its
    forward's span keeping its name (row 13588)."""
    from jax.core import ShapedArray

    from dew.nn import programs
    from dew.nn.derivative_kinds import Protected, marked_call_p
    from dew.nn.derivatives import marked

    def product(rows, matrix):
        return jnp.dot(rows.astype(jnp.float32), matrix.astype(jnp.float32))

    def meaning(tokens, matrix):
        return marked(Protected(computes=product), product)(tokens[jnp.asarray([0, 0])], matrix)

    tokens, matrix = jnp.ones((1, 4), jnp.bfloat16), jnp.eye(4, 3, dtype=jnp.bfloat16)
    cotangent = jnp.zeros((2, 3), jnp.float32).at[:, 0].set(jnp.asarray([256.0, -255.5]))

    def pulled(tokens):
        return jax.vjp(lambda tokens: bound_launch(meaning)(tokens, matrix), tokens)[1](cotangent)[0]

    assert float(jax.jit(pulled)(tokens)[0, 0]) == 0.5
    spans = set()
    for equation in programs.equations(jax.make_jaxpr(pulled)(tokens).jaxpr):
        kind, aval = equation.params.get("kind"), equation.outvars[0].aval if equation.outvars else None
        if (equation.primitive is marked_call_p and isinstance(kind, Protected)
                and isinstance(aval, ShapedArray)):
            spans.add((tuple(aval.shape), str(aval.dtype), kind.computes is product))
    # The forward's product, its rows' shape by the matrix's columns, named; the transpose's rows'
    # cotangent, widened to float32, unnamed.
    assert spans == {((2, 3), "float32", True), ((2, 4), "float32", False)}, spans
