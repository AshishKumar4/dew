"""The algebra engine's custom derivatives each hold their contract (docs/design/testing.md, derivative
contracts): every order finite wherever its float64 truth is a normal float32 and its plain float32 formula is
finite."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import BOUND_ORDERS, ORDER_SETS, SCALES, assert_contract, bound_launch, normal_draw
from reference_error import assert_as_exact, seeds_for

from dew.nn import means
from dew.nn.kernels import decays


def _plain(outputs, totals, anchors):
    """The convex mean as written: each state's mass at the joined anchor, its outputs weighed by it."""
    masses = totals * jnp.exp(anchors - jnp.max(anchors, axis=0, keepdims=True))
    return jnp.sum(masses[..., None] * outputs, axis=0) / jnp.sum(masses, axis=0)[..., None]


def _merged(outputs, totals, anchors):
    """The merge of finished states, one function at every edge so a cell's programs serve the others."""
    return means.merged_state(outputs, totals, anchors, means.Units(), 0)[0]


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
    """Every derived tangent's declaration (`tools.algebra.tangent_cases`), by name."""
    from tools.algebra import generate, tangent_cases

    return [qualified.removeprefix(f"{tangent_cases.__name__}.") for qualified in generate.DECLARATIONS]


@pytest.mark.parametrize("name", _declared_tangents())
def test_every_derived_tangent_holds_its_bound_orders(name):
    """Each derived tangent (`tangents.derived`) bound to its meaning over a leading batch axis holds a bound
    orders (`BOUND_ORDERS`), finite wherever float64 and the JAX derivatives are at each scale."""
    from dew.nn.derived import tangents
    from tools.algebra import generate, tangent_cases

    form = generate.DECLARATIONS[f"{tangent_cases.__name__}.{name}"]
    (primals,) = [case for case in form.cases.operands
                  if all(p.dtype == jnp.float32 for p in case) and len(case[0].shape) <= 3][-1:]
    shapes = [(3, 5, *(extent + 1 for extent in primal.shape[1:])) for primal in primals]
    # The meaning over the operands its cases draw, a static of its own at its default (a unit norm's eps): a
    # bound function's every parameter is an operand or a declared static, as JAX's custom rules bind them.
    meaning = jax.vmap(lambda *operands: form.meaning(*operands))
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


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("case", ["explicit softplus", "mapped logistic"])
def test_derived_programs_match_unplaced_results_on_two_devices(case):
    """Exercise Explicit sharding and checked manual maps at their original per-shard shapes."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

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
        function = jax.grad(lambda x: activations.logistic(x).sum())
        x = jnp.linspace(-4.0, 4.0, 16, dtype=jnp.float32)
        expected = jax.jit(function)(x)
        mapped = jax.shard_map(function, mesh=Mesh(devices, ("data",)), in_specs=rows,
                               out_specs=rows, check_vma=True)
        actual = jax.jit(mapped)(x)
    for mine, other in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(mine, other)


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


@pytest.mark.parametrize("realized", ["plain", "launch", "launch stating its pullback"])
def test_a_launch_bound_to_its_twin_holds_every_order(realized):
    """The binder's witness: a seam bound to its twin in each realization holds every order of
    `contract_support.BOUND_ORDERS`, its value the realization's, its tangent the twin's."""
    bound, eager, launched = _launch(realized)
    primals = normal_draw(6501, (4, 8), (8,), (8, 6))
    along = normal_draw(6502, (4, 8), (8,), (8, 6))
    # Its operands flat, as the contract's orders take them.
    eager, launched, flat = ((lambda x, gain, weight, made=made: made(x, (gain, weight)))
                             for made in (eager, launched, bound))
    (cotangent,) = normal_draw(6503, jax.eval_shape(eager, *primals).shape)
    np.testing.assert_array_equal(flat(*primals), launched(*primals))
    # Its tangent JAX's of the twin, the same program.
    np.testing.assert_array_equal(jax.jvp(flat, primals, along)[1], jax.jvp(eager, primals, along)[1])
    assert_contract(flat, primals, along, cotangent, f"a {realized} bound to its twin",
                    plain_fn=launched)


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


def test_a_decayed_pair_holds_its_derivatives():
    keys = jnp.asarray([[2.0, 0.0], [0.0, 0.0]], jnp.float32)
    decay = jnp.zeros((2, 2, 2), jnp.float32).at[1, 0, 0].set(0.5)

    def paired(x):
        rows = jnp.zeros_like(keys).at[1, 0].set(x)
        return decays.paired(rows, keys, decay)[1, 0]

    assert jax.jit(jax.grad(jax.grad(lambda x: jnp.square(paired(x)))))(jnp.float32(3)) == 2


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
        # The dtype a product sums in: its stated preset's (a product narrowed to its result's dtype states
        # its own preset, float32 sums), else its result's.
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
