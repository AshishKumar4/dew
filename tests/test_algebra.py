"""Dew's algebraic rewrite of a program (`dew.algebra`, docs/design/algebra.md): a jaxpr held as an e-graph,
its rules applied, and the cheapest form under the cost model extracted, which computes the program's values.
The rewritten programs are held to the accuracy gate against the unrewritten ones (check 1), every rule to its
own left side, and the rewrite to one output for one input in any process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.core import eval_jaxpr
from reference_error import assert_as_exact
from test_contracts_norms import plain_l2norm

from dew import algebra
from dew.nn import precision
from dew.nn.kernels.templates import report

SOURCE = Path(__file__).resolve().parents[1] / "src"


def rows(seed: int, *shapes) -> tuple[jax.Array, ...]:
    """Rows of `shapes` drawn from `seed`, in float32."""
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(rng.standard_normal(shape), jnp.float32) for shape in shapes)


def unit_backward(x, dy):
    """A unit norm's backward written as autodiff writes it: the norm's inverse, then the inner product of the
    unit rows with the cotangent, each waiting on the one before."""
    _, pull = jax.vjp(plain_l2norm, x)
    return pull(dy)[0]


def traces_cheaper(traced, *operands) -> bool:
    """Whether tracing `traced` splices a form the model prices cheaper than the region as traced (the
    rewrite report's `spliced` and `before`/`after`): what a rewrite is, read from the pass's own record, not
    from the operations the rewritten program happens to hold."""
    with report.refusals():
        jax.make_jaxpr(traced)(*operands)
        return any(made.spliced and made.after < made.before for made in report.rewrites())


def cheaper_spliced(program, *operands) -> bool:
    """Whether tracing `program` rewritten splices a cheaper form (`traces_cheaper`)."""
    return traces_cheaper(algebra.rewritten(program), *operands)


def count_above(x, a):
    return jnp.sum((x > a).astype(x.dtype), axis=-1)


def two_sums(x, y, a):
    """Two exact floating counts of different masks, a legal single-pass reduction."""
    return count_above(x, a) + count_above(y, a)


def rounded_sums(x, y, a):
    """The rounded sums kept separate by the pass, used to exercise their autodiff computation."""
    x, y, a = jnp.tanh(x), jnp.tanh(y), jnp.tanh(a)
    return jnp.sum(a * x, axis=-1) + jnp.sum(a * y, axis=-1)


def test_a_rewritten_program_computes_what_the_program_computes():
    """A rewritten program is on par with the program it rewrites against the float64 truth (check 1), for
    a unit norm's backward and for two independently rounded sums."""
    def draw_unit(seed):
        return rows(seed, (8, 64), (8, 64))

    def draw_sums(seed):
        return rows(seed, (8, 64), (8, 64), (8, 64))

    for fn, draw in ((unit_backward, draw_unit), (rounded_sums, draw_sums)):
        assert_as_exact(jax.jit(algebra.rewritten(fn)), jax.jit(fn), draw, fn.__name__, seeds=16)


def summed_gradient(x, y, a):
    """The gradient of two rounded sums' squares in each operand, as autodiff writes it: the
    backward's own products and sums over the cotangent, which a rewrite of the forward never shows the
    rules."""
    return jax.grad(lambda x, y, a: jnp.sum(rounded_sums(x, y, a) ** 2), argnums=(0, 1, 2))(x, y, a)


def test_a_rewritten_backward_computes_what_the_backward_computes():
    """A rewritten gradient is on par with the gradient as autodiff wrote it against that gradient in
    float64 (check 1; docs/design/algebra.md §3, rewritten backwards): a rule that reads only a backward's
    patterns is held here, where JAX's derivative of a rewritten forward never runs it."""
    def draw(seed):
        return rows(seed, (8, 64), (8, 64), (8, 64))

    assert_as_exact(jax.jit(algebra.rewritten(summed_gradient)), jax.jit(summed_gradient), draw,
                    "a rewritten gradient", seeds=16)


def test_linearity_joins_two_reductions_into_one_pass():
    """Two exact counts become one reduction over both masks without rounding either count."""
    assert cheaper_spliced(two_sums, *rows(0, (8, 64), (8, 64), (8, 64)))


def test_bounded_sums_keep_the_small_term_after_cancellation():
    def sum_separately(x, y):
        x = jax.lax.clamp(-1.0, x, 1.0)
        y = jax.lax.clamp(-1.0, y, 1.0)
        return jnp.sum(x) + jnp.sum(y)

    x = jnp.array([1.0, -1.0], jnp.float32)
    y = jnp.full_like(x, 2.0 ** -25)
    np.testing.assert_array_equal(jax.jit(algebra.rewritten(sum_separately))(x, y), 2.0 ** -24)


def test_a_contraction_keeps_its_scalar_after_the_normal_product():
    def scaled(x, y):
        left = (2.0 ** -126) * jnp.cos(x)
        right = (2.0 ** 100) * jnp.cos(y)
        return (left @ right) * (2.0 ** -24)

    x, y = jnp.zeros((1, 1), jnp.float32), jnp.zeros((1, 64), jnp.float32)
    result = jax.jit(algebra.rewritten(scaled))(x, y)
    np.testing.assert_array_equal(result, np.full((1, 64), 2.0 ** -50, np.float32))


def test_each_rule_holds_its_right_side_to_its_left_side():
    """Every registered rule's right side is on par with its left side against the float64 truth (check 1),
    over drawn and adversarial operands, as its set states its instances (`algebra.rules.instances`)."""
    for name, (left, right, draw) in algebra.rules.instances().items():
        assert_as_exact(jax.jit(right), jax.jit(left), draw, name, seeds=16)


def test_each_rule_holds_its_rounding_class_on_its_adversarial_families():
    """Each registered rule on its adversarial families (`rules.Drawn.adversarial`: rows of zero, one
    element a row, cancelling and near-equal operands), by its set's rounding class (docs/design/algebra.md
    §3): an `exact` or `bounded` rule's right side is on par with its left against the float64 truth
    (check 1) on every one; a `reorders` rule's is finite wherever its left side is and exactly zero wherever
    its left side is."""
    for name, (left, right, draw) in algebra.rules.instances().items():
        rounding = algebra.rules.qualified()[name.split(": ", 1)[0]].rounding
        written, made = jax.jit(left), jax.jit(right)
        for family, drawn in draw.adversarial().items():
            if rounding != "reorders":
                assert_as_exact(made, written, drawn, f"{name}, {family}", seeds=16)
                continue
            for seed in range(4):
                operands = drawn(seed)
                reference, value = np.asarray(written(*operands)), np.asarray(made(*operands))
                assert np.isfinite(value[np.isfinite(reference)]).all(), (name, family, seed)
                assert not value[reference == 0].any(), (name, family, seed)


def test_each_rewrites_right_side_holds_check_2():
    """Each registered rewrite's right side (`rules.instances`), run one operation at a time, holds every
    element within its operation's certified contract (check 2, tests/certified.py; docs/design/algebra.md
    §3: at each rule's site), on the first rows of its own draws."""
    from certified import assert_certified

    for name, (_, right, draw) in algebra.rules.instances().items():
        def rows(seed, draw=draw):
            return tuple(operand[:8] if operand.ndim else operand for operand in draw(seed))
        assert_certified(right, rows, name, seeds=2)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_exp2_check_2_does_not_admit_flushing_a_normal_or_landing_overflow_finite(dtype):
    from certified import CONTRACTS, assert_certified
    from op_certificates import FORMATS

    fmt = FORMATS[jnp.dtype(dtype).name]
    operands = (np.asarray([fmt.emin, fmt.emax + 1], dtype),)
    contract = CONTRACTS[jax.lax.exp2_p]
    exact = np.asarray([2.0 ** fmt.emin, np.inf], dtype)
    lost = np.asarray([0, fmt.largest], dtype)
    np.testing.assert_array_equal(contract({}, operands, exact, fmt), [True, True])
    np.testing.assert_array_equal(contract({}, operands, lost, fmt), [False, False])
    assert_certified(jax.lax.exp2, lambda _: (np.asarray([-2.5, -1, 0, 1, 3.125], dtype),),
                     "exp2 of ordinary finite inputs", seeds=1)


def test_every_registered_rule_set_is_qualified_by_instances_of_its_own():
    """The qualification inventory is the declared sets' (`rules.instances`, `rules.qualified`: the
    registry's and those only a derivation takes): every set's instances name it, every set has some, and a
    set registered with none is refused, so no set enters the pass or a derivation unqualified and no instance
    stands for a rule no set holds."""
    from dew.algebra import rules

    named = {name.split(": ", 1)[0] for name in rules.instances()}
    assert named == set(rules.qualified())
    with pytest.raises(ValueError):
        rules.register(rules.Rules.declared("unqualified", "exact", (), ""))


def test_each_rewrite_of_a_registered_set_is_declared_with_its_instance():
    """A registered set is declared as its rewrites (`rules.RuleFamily`), each its rules (every direction and
    layout of it) and its instance written as JAX, so no rule of the registry runs without a case of its own
    qualifying it: the inventory (`rules.instances`), which the accuracy test holds each right side to its
    left side over, is every family's."""
    from dew.algebra import rules

    declared = {f"{sets.name}: {family.name}" for sets in rules.qualified().values()
                for family in sets.families}
    assert set(rules.instances()) == declared
    assert all(family.rules for sets in rules.qualified().values() for family in sets.families)


def test_a_compensated_sums_residual_survives_a_rewritten_program():
    """What a user of an error-free transform relies on (`dew.nn.precision.compensated_add`): its low word,
    which reassociation would cancel, is what the program computes once rewritten and rewritten again. The
    protection itself is proven against a control the pass does rewrite
    (test_algebra_program.py's protected span)."""
    def compensated(a, b):
        return precision.compensated_add((a, jnp.zeros_like(a)), (b, jnp.zeros_like(b)))[1]

    a, b = jnp.asarray([1e8], jnp.float32), jnp.asarray([1.0], jnp.float32)
    low = float(jax.jit(compensated)(a, b)[0])
    for rewrite in (algebra.rewritten(compensated), algebra.rewritten(algebra.rewritten(compensated))):
        assert float(jax.jit(rewrite)(a, b)[0]) == low != 0.0


def test_a_complex_programs_literals_are_read_by_the_rules():
    """A program of complex values, its literals complex (`1 + 0j` a unit, as a complex weight's update
    writes them), rewritten: the facts its literals state are read whatever their dtype, and it computes
    what it computes, its sums joined, real and imaginary parts alike."""
    def complex_sums(x, y, a, u, v, b):
        xs, ys, scale = x + 1j * u, y + 1j * v, a + 1j * b
        summed = jnp.sum(scale * xs * (1.0 + 0j), axis=-1) + jnp.sum(scale * ys * (1.0 + 0j), axis=-1)
        return jnp.stack([summed.real, summed.imag])

    def draw(seed):
        return rows(seed, *[(8, 64)] * 6)

    assert_as_exact(jax.jit(algebra.rewritten(complex_sums)), jax.jit(complex_sums), draw, "complex sums",
                    seeds=16)


LARGEST = float(np.finfo(np.float32).max)


def filled(*given):
    """Float32 operands, each a shape and its fill or its rows."""
    return tuple(jnp.full(shape, value, jnp.float32) if np.ndim(value) == 0
                 else jnp.broadcast_to(jnp.asarray(value, jnp.float32), shape) for shape, value in given)


NEAR_LARGEST = {
    "a constant factor taken out of a sum": (
        lambda a, x, y: 0.5 * x + 0.5 * y,
        lambda: filled(((8,), 0.0), ((8,), 3e38), ((8,), 3e38))),
    "a product's operands summed first": (
        lambda a, x, y: a * x + a * y,
        lambda: filled(((8,), 0.25), ((8,), LARGEST * 0.6), ((8,), LARGEST * 0.6))),
    "two sums' terms summed first": (
        lambda a, x, y: a * (jnp.sum(x, -1) + jnp.sum(y, -1)),
        lambda: filled(((2,), 1.0), ((2, 2), [LARGEST * 0.6, -LARGEST * 0.6]),
                       ((2, 2), [LARGEST * 0.6, -LARGEST * 0.6]))),
    "two contractions' operands summed first": (
        lambda a, x, y: a @ x + a @ y,
        lambda: filled(((4, 4), 0.01), ((4, 4), LARGEST * 0.6), ((4, 4), LARGEST * 0.6))),
    "a scale moved onto an operand": (
        lambda a, x, y: (x @ a) * 2.0,
        lambda: filled(((4, 4), 1e-38), ((1, 4), LARGEST * 0.6), ((1,), 0.0))),
    "a factor taken out of a sum": (
        lambda a, x, y: jnp.sum(a[:, :1] * x, axis=-1),
        lambda: filled(((2, 4), 0.25), ((2, 4), LARGEST * 0.6), ((1,), 0.0))),
}
"""Programs a reordering rule rewrites whose rewritten intermediate would pass float32's largest where the
program's never does, each with its operands (a, x, y)."""


@pytest.mark.parametrize("name", list(NEAR_LARGEST))
def test_a_rewritten_program_is_finite_wherever_the_program_is(name):
    """A sum of products (by a constant, `0.5 x + 0.5 y` at 3e38, and by an operand), of sums, of
    contractions, a scale after a contraction and a factor in a sum, their operands near float32's largest:
    each program is finite; rewritten, it stays finite (bible §6: no infinity where the reference is
    finite), whether or not a rule fires."""
    program, given = NEAR_LARGEST[name]
    operands_ = given()
    assert np.all(np.isfinite(program(*operands_)))
    # The rewritten program's equations run one at a time, so no compiler's own reassociation (XLA's
    # algebraic simplifier factors a shared constant) stands in for the rewrite's.
    closed = jax.make_jaxpr(algebra.rewritten(program))(*operands_)
    assert np.all(np.isfinite(jax.core.eval_jaxpr(closed.jaxpr, closed.consts, *operands_)[0]))


def cos_at(values) -> jax.Array:
    """Float32 arguments whose `cos` is each of `values` exactly, as XLA computes it: the first of a fine
    grid of each, so a witness's precondition is a fact of the function itself."""
    grid = jnp.linspace(0.0, 1e-3, 1_000_001, dtype=jnp.float32)
    found = np.asarray(jnp.cos(grid))
    at = [int(np.argmax(found == np.float32(value))) for value in values]
    assert all(found[index] == np.float32(value) for index, value in zip(at, values, strict=True))
    return grid[jnp.asarray(at)]


def test_two_joined_sums_stay_finite_wherever_the_program_is():
    """Two sums of bounded terms beside a scale multiplied into two bounded terms: `2^126 cos(u)` and
    `2^126 cos(v)`, under 2^126 each, at `[2^126, 2^126]` and `[2^126 - 2^102, 2^126 - 2^103]` sum to
    float32's largest, while their terms summed first, `[2^127, 2^127 - 2^103]` once rounded, sum past it.
    The joined sum's bound counts its reduction's length, so it stays apart, finite as the program is (bible
    §6), whatever else the program rewrites."""
    def program(u, v, x, y, a):
        x, y, a = jnp.tanh(x), jnp.tanh(y), jnp.tanh(a)
        return jnp.sum(2.0 ** 126 * jnp.cos(u)) + jnp.sum(2.0 ** 126 * jnp.cos(v)), a * x + a * y

    u = jnp.zeros((2,), jnp.float32)
    v = cos_at([1.0 - 2.0 ** -24, 1.0 - 2.0 ** -23])
    x, y, a = rows(11, (8,), (8,), (8,))
    operands_ = (u, v, x, y, a)
    assert np.isfinite(program(*operands_)[0])
    closed = jax.make_jaxpr(algebra.rewritten(program))(*operands_)
    assert np.isfinite(eval_jaxpr(closed.jaxpr, closed.consts, *operands_)[0])


def test_sums_of_operands_of_other_shapes_stay_apart():
    """Two sums along one axis of operands of different extents are not joined: one sum of their terms would
    broadcast the narrower operand along the axis, or add operands of no common shape."""
    def apart(x, y):
        return jnp.sum(x, axis=1) + jnp.sum(y, axis=1)

    for shapes in (((2, 1), (2, 4)), ((2, 3), (2, 4))):
        x, y = rows(1, *shapes)
        assert not cheaper_spliced(apart, x, y)
        np.testing.assert_array_equal(np.asarray(algebra.rewritten(apart)(x, y)), np.asarray(apart(x, y)))


def test_distributivity_factors_a_shared_matrix_where_its_sum_is_bounded():
    """A matrix multiplied into two bounded terms (tanh's) that are then added is multiplied once into their
    sum, which the range facts bound (§6.3); over two unbounded terms, whose sum may pass float32's largest
    where the program's terms do not, it stays as the program wrote it. A shared elementwise scale is not the
    case: the sum of its two products is a multiply and a fused multiply-add (`rules._contracted`), as many
    operations as the factored sum's add and multiply, so no price falls."""
    def bounded(x, y, a):
        x, y, a = jnp.tanh(x), jnp.tanh(y), jnp.tanh(a)
        return a @ x + a @ y

    def free(x, y, a):
        return a @ x + a @ y

    x, y, a = rows(2, (64, 32), (64, 32), (8, 64))
    assert cheaper_spliced(bounded, x, y, a)
    assert not cheaper_spliced(free, x, y, a)


def test_a_row_scalar_leaves_a_sum_along_its_rows():
    """A per-row scale broadcast along a row and summed with it is taken out of the sum: the pass splices
    the form that multiplies the row sums, not the rows, which it prices cheaper."""
    def weighted(x, s):
        return jnp.sum(jnp.tanh(s)[:, None] * jnp.tanh(x), axis=1)

    x, (s,) = rows(3, (8, 64))[0], rows(4, (8,))
    assert cheaper_spliced(weighted, x, s)


def test_literals_keep_their_exact_values_and_types():
    """A program's literals pass through the rewrite as the program wrote them: integers, booleans and floats
    each in its own type and value, int32's least among them."""
    def literal(x, n):
        return (jnp.where(n > np.int32(2_000_000_011), x * 3.5, x - 1.25), n + np.int32(2_000_000_011),
                jnp.sum(n * np.int32(-(2 ** 31))))

    x, n = rows(5, (4,))[0], jnp.asarray([2_000_000_013, 1, 2_000_000_011, 7], jnp.int32)
    for given, got in zip(literal(x, n), jax.jit(algebra.rewritten(literal))(x, n), strict=True):
        assert given.dtype == got.dtype
        np.testing.assert_array_equal(np.asarray(given), np.asarray(got))


def test_a_bounded_values_products_by_two_literals_are_one_product_by_their_sum():
    """`t * 2 + t * 4` of a bounded `t` is `t * 6`: one product, exactly, its bound under the reach."""
    def doubled(a):
        bounded = jnp.tanh(a)
        return bounded * 2.0 + bounded * 4.0

    (a,) = rows(8, (8, 64))
    assert cheaper_spliced(doubled, a)
    np.testing.assert_array_equal(np.asarray(jax.jit(algebra.rewritten(doubled))(a)), np.asarray(doubled(a)))


def test_products_that_widen_keep_their_widening():
    """Products that widen their operands (an explicit `out_dtype`) are not factored: the sum the factoring
    would add in the narrow dtype overflows where the program's sum of widened products does not."""
    def widened(a, x, y):
        return (jax.lax.mul(a, x, out_dtype=jnp.float32) + jax.lax.mul(a, y, out_dtype=jnp.float32))

    a, x = jnp.asarray(1.0, jnp.float16), jnp.asarray(40000.0, jnp.float16)
    assert float(jax.jit(algebra.rewritten(widened))(a, x, x)) == float(widened(a, x, x)) == 80000.0


def test_a_weak_literal_stays_weak():
    """A Python scalar the program adds stays weakly typed through the rewrite, so the result promotes with a
    narrower array as the program's does."""
    def plus_one(x):
        return x + 1.0

    rewritten = jax.jit(algebra.rewritten(plus_one))(1.0)
    assert (rewritten + jnp.ones(2, jnp.float16)).dtype == (plus_one(1.0) + jnp.ones(2, jnp.float16)).dtype


def test_custom_derivatives_survive_the_rewrite():
    """A program calling a function with a custom JVP or a custom VJP computes the same values rewritten, and
    the rewritten program differentiates through the same rule."""
    @jax.custom_vjp
    def clipped(x):
        return jnp.clip(x, -1.0, 1.0)

    clipped.defvjp(lambda x: (clipped(x), None), lambda _, g: (g,))
    (x,) = rows(6, (16,))
    for fn in (jax.nn.relu, clipped):
        np.testing.assert_array_equal(np.asarray(jax.jit(algebra.rewritten(fn))(x)), np.asarray(fn(x)))
    np.testing.assert_array_equal(np.asarray(jax.grad(lambda v: jnp.sum(algebra.rewritten(clipped)(v)))(x)),
                                  np.ones(16, np.float32))


def test_outputs_sharing_a_value_keep_it_shared():
    """A program returning a sum and that sum added to another keeps the shared sum: no form is spliced,
    where joining the second output's sums would leave the first's to compute apart."""
    def shared(x, y):
        first = jnp.sum(x, axis=-1)
        return first + jnp.sum(y, axis=-1), first

    assert not cheaper_spliced(shared, *rows(7, (8, 64), (8, 64)))


REWRITE = """
import json, sys
import jax, jax.numpy as jnp
from dew import algebra
from dew.nn.kernels.templates import report


def program(x, y, a, b):
    x, y, a = jnp.tanh(x), jnp.tanh(y), jnp.tanh(a)
    return jnp.sum(a * x, -1) + jnp.sum(a * y, -1), jnp.dot(x, y.T) * 0.5 + jnp.dot(b, y.T) * 0.5

shape = jax.ShapeDtypeStruct((8, 64), jnp.float32)
with report.refusals():
    lowered = jax.jit(algebra.rewritten(program)).lower(shape, shape, shape, shape)
    made = [{"nodes": rewrite.nodes, "iterations": rewrite.iterations, "spliced": rewrite.spliced,
             "fired": dict(rewrite.fired)} for rewrite in report.rewrites()]
print(json.dumps({"lowered": lowered.as_text(), "rewrites": made}))
"""
"""A fresh process lowering a rewritten program whose windows the engine saturates, extracts and splices:
two sums of a shared bounded factor, and two scaled contractions of one right operand."""


def test_one_input_rewrites_to_one_program_in_any_process():
    """Two fresh processes of different string hashing rewrite one program to the same lowered program,
    as a pool of processes needs each to compile, through the same saturation, extraction and splices: each
    window's e-graph as large, its rules fired as often and its forms landing alike."""
    found = []
    for seed in ("1", "2"):
        done = subprocess.run([sys.executable, "-c", REWRITE], capture_output=True, text=True, check=True,
                              env={**os.environ, "PYTHONHASHSEED": seed, "JAX_PLATFORMS": "cpu",
                                   "PYTHONPATH": str(SOURCE)})
        found.append(json.loads(done.stdout.strip().splitlines()[-1]))
    assert found[0] == found[1]
    assert any(rewrite["nodes"] and rewrite["spliced"] for rewrite in found[0]["rewrites"])


@pytest.mark.parametrize("call", ["jit", "checkpoint", "custom_jvp", "custom_vjp", "custom_vmap"])
def test_recognition_reads_a_program_inside_any_call_as_the_program(call):
    """A program run inside a call (`dew.nn.programs.called`: a jit, a checkpoint, a custom derivative's
    primal, a custom batching rule's program), closed over a value the enclosing trace holds (a custom
    rule's leading constant), is read by recognition's normal form (`canonical`) as the program itself:
    canonicalized beside it, its result is the program's own value."""
    from jax.custom_batching import custom_vmap

    from dew.algebra.normal_form import canonical

    def program(x, scale):
        return jnp.exp(x) * scale + x * 3.0

    def wrapped(scale):
        def inside(x):
            return program(x, scale)

        if call == "jit":
            return jax.jit(inside)
        if call == "checkpoint":
            return jax.checkpoint(inside)
        if call == "custom_jvp":
            rule = jax.custom_jvp(inside)
            rule.defjvp(lambda primals, tangents: (rule(*primals), tangents[0]))
            return rule
        if call == "custom_vjp":
            rule = jax.custom_vjp(inside)
            rule.defvjp(lambda x: (rule(x), x), lambda x, cotangent: (cotangent,))
            return rule
        rule = custom_vmap(inside)
        rule.def_vmap(lambda size, batched, x: (inside(x), batched[0]))
        return rule

    both = canonical(jax.make_jaxpr(lambda x, scale: (wrapped(scale)(x), program(x, scale)))(
        jnp.linspace(-1.0, 1.0, 8), jnp.float32(0.5)))
    assert both.outvars[0] is both.outvars[1]


@pytest.mark.parametrize("built", ["shift", "remainder", "xor"])
def test_a_scalar_constant_built_by_shift_remainder_or_xor_is_the_literal_it_computes(built):
    """A program scaling its input by an integer constant it builds from scalars (`1 << 2`, `14 % 5`,
    `6 ^ 2`, each 4) and one scaling it by the literal `4`: recognition's normal form (`canonical`) reads
    both as one value, the constant folded by the shared scalar fold (`dew.nn.programs.SCALAR_FOLDED`); a
    list of normal_form's own kept the shift, the remainder and the XOR equations (base review bb25f261d's
    F2, row 8705). The fold compiles no program, JAX's in-memory caches cleared before it (`Compiles`: no
    backend compile within it; row 8707, the fold proved through its consumer, not its helper alone)."""
    from dew.algebra.normal_form import canonical
    from dew.telemetry.compiles import Compiles

    def four(seed):
        if built == "shift":
            return jax.lax.shift_left(seed, jnp.int32(2))
        if built == "remainder":
            return jax.lax.rem(seed * 14, jnp.int32(5))
        return jax.lax.bitwise_xor(seed * 6, jnp.int32(2))

    program = jax.make_jaxpr(lambda x: (x * four(jnp.int32(1)), x * 4))(jnp.arange(8, dtype=jnp.int32))
    jax.clear_caches()
    with Compiles(None) as compiles:
        both = canonical(program)
    assert both.outvars[0] is both.outvars[1]
    assert compiles.count == 0, compiles.programs


@pytest.mark.parametrize("shape", [(0, 4), (3, 4)], ids=["empty", "rows"])
def test_constants_folded_over_broadcasts_compute_the_program(shape):
    """A program adding constants that broadcast against each other (zeros over `shape`, ones over one row,
    each written whole, then a row's iota broadcast over every row) to its input: recognition's normal form
    (`canonical`, which folds the constants over their compact forms, row 6799) computes the program's
    value, an empty program's among them, whose zero rows beside one row broadcast to none."""
    from jax.core import eval_jaxpr

    from dew.algebra.normal_form import canonical

    def program(x):
        rows = jax.lax.broadcasted_iota(jnp.float32, (1, 4), 1)
        return x + (jnp.zeros(shape) + jnp.ones((1, 4))) * jnp.broadcast_to(rows, shape)

    x = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape)
    form = canonical(jax.make_jaxpr(program)(x))
    np.testing.assert_array_equal(np.asarray(eval_jaxpr(form, (), x)[0]), np.asarray(program(x)))


COMPLEX_EDGES = [complex(-0.0, -0.0), complex(1.5, -0.0), complex(-0.0, 2.0), complex(np.inf, 2.0),
                 complex(-0.0, -np.inf)]
"""Complex values whose parts a rewrite that is no identity changes: negative zeros and infinities."""


def _computed_as_written(program, kept: bool) -> None:
    """Recognition's normal form (`canonical`) of the complex `program(z)` computes the program's own
    value at `COMPLEX_EDGES`, each part and its sign, and reads the program as `z` itself or, `kept`, as a
    value of its own."""
    from jax.core import eval_jaxpr

    from dew.algebra.normal_form import canonical

    z = jnp.asarray(COMPLEX_EDGES, jnp.complex64)
    # The normal form's constants are literals of their values, so it holds none of its own.
    form = canonical(jax.make_jaxpr(lambda z: (program(z), z))(z))
    computed, written = np.asarray(eval_jaxpr(form, (), z)[0]), np.asarray(program(z))
    for part in (np.real, np.imag):
        np.testing.assert_array_equal(part(computed), part(written))
        np.testing.assert_array_equal(np.signbit(part(computed)), np.signbit(part(written)))
    assert (form.outvars[0] is not form.outvars[1]) == kept


@pytest.mark.parametrize("zero", [0j, complex(-0.0, 0.0), complex(0.0, -0.0), complex(-0.0, -0.0)],
                         ids=["positive", "negative real part", "negative imaginary part", "negative"])
def test_a_complex_value_less_a_zero_is_read_as_the_program_computes_it(zero):
    """A complex program `z - 0`: a zero positive in both parts is dropped and one negative in either is
    kept, as a real one is, so the form computes the program's own value bit for bit at a `z` of negative
    zeros, whose sign that part's subtraction decides; where the zero's sign was asked of the complex
    constant whole, which NumPy has no answer for, and the normal form of a valid program raised."""
    _computed_as_written(lambda z: z - jnp.asarray(zero, z.dtype),
                         kept=bool(np.signbit(zero.real) or np.signbit(zero.imag)))


@pytest.mark.parametrize("by_one", [jnp.multiply, jnp.divide], ids=["product", "quotient"])
def test_a_complex_value_by_one_is_read_as_the_program_computes_it(by_one):
    """A complex program `z * 1` or `z / 1` keeps its operation: a complex product and quotient mix
    their operands' parts, so one changes a negative zero's sign and gives an infinity's other part a
    NaN, where a real `x * 1` is `x`; the form that dropped it computed another value."""
    _computed_as_written(lambda z: by_one(z, jnp.asarray(1, z.dtype)), kept=True)



def test_a_programs_sigmoid_and_dews_one_logistic_reach_one_normal_form():
    """A program's own sigmoid (`jax.nn.sigmoid`, JAX's `logistic`) and Dew's one logistic
    (`activations.logistic`, a declared tangent over a protected span that states it computes
    `precision.logistic_value`) reach one normal form (`canonical`) at float32, the same equation, so
    recognition reads a plain program's SwiGLU as Dew's (`recognize._swiglus`); at bfloat16 Dew's is the
    float32 logistic rounded once, as it computes it. A protected span stating nothing stays as written."""
    from dew.algebra.normal_form import canonical
    from dew.nn import activations
    from dew.nn.derivatives import marked_call_p
    from dew.nn.precision import two_sum

    def primitives_of(form) -> list:
        return [equation.primitive for equation in form.eqns]

    x = jnp.linspace(-4.0, 4.0, 8, dtype=jnp.float32)
    plain, dews = (canonical(jax.make_jaxpr(function)(x))
                   for function in (jax.nn.sigmoid, activations.logistic))
    assert primitives_of(plain) == primitives_of(dews) == [jax.lax.logistic_p]
    narrow = canonical(jax.make_jaxpr(activations.logistic)(x.astype(jnp.bfloat16)))
    assert primitives_of(narrow) == [jax.lax.convert_element_type_p, jax.lax.logistic_p,
                                     jax.lax.convert_element_type_p]
    # A span of Dew's error-free arithmetic names no operation: kept as written.
    kept = canonical(jax.make_jaxpr(lambda a, b: two_sum(a, b))(x, x))
    assert marked_call_p in primitives_of(kept)
    # Its derivative's spans state nothing (`declared_tangent`): a gradient's program, whose partial
    # evaluation splits the rule's span into a piece of the logistic and its slope, has a normal form of its
    # outputs, where the split piece read as one logistic gave one output for its two.
    graded = jax.make_jaxpr(jax.value_and_grad(lambda x: jnp.sum(activations.logistic(x))))(x)
    assert len(canonical(graded).outvars) == len(graded.jaxpr.outvars)


def test_a_logistic_turned_back_into_code_is_dews_one_logistic():
    """A logistic held as a term (a program's own, `jax.lax.logistic`, or Dew's read as it by the normal
    form) is turned back into code as Dew's one logistic (`precision.logistic_value`, `terms.value_of`): the
    evaluated form holds no `logistic_p`, whose backend's form a v5e and Mosaic's `approx_math` compute
    approximately, and its values are Dew's, bit for bit, its derivative Dew's declared one, a number where
    `e^-x` overflows."""
    from dew.algebra import forms, terms
    from dew.nn.precision import logistic_value
    from dew.nn.programs import equations

    x = jnp.linspace(-30.0, 30.0, 64, dtype=jnp.float32)
    region = terms.region(jax.make_jaxpr(jax.lax.logistic)(x))

    def evaluated(value):
        return forms.evaluator(region, [value], {})(region.outputs[0])

    program = jax.make_jaxpr(evaluated)(x)
    assert all(equation.primitive is not jax.lax.logistic_p for equation in equations(program.jaxpr))
    np.testing.assert_array_equal(np.asarray(jax.jit(evaluated)(x)), np.asarray(logistic_value(x)))
    # Differentiated, the form is Dew's declared tangent: a number where `e^-x` overflows fp32.
    gradient = jax.grad(lambda value: jnp.sum(evaluated(value)))(jnp.linspace(-1000.0, 30.0, 64,
                                                                             dtype=jnp.float32))
    assert np.all(np.isfinite(np.asarray(gradient)))


def test_term_clamp_preserves_explicit_sharding():
    """`Term.clamp` under `AxisType.Explicit` matches JAX's native `clamp` placement rather than copying a
    split bound's sharding onto a replicated middle operand."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.algebra import forms, terms
    from dew.nn.sharding import explicit_spec

    lo_v = jnp.asarray([[0.0, 0.0], [0.0, 0.0]], jnp.float32)
    mid_v = jnp.asarray([[-1.0, 2.0], [0.5, 4.0]], jnp.float32)
    hi_v = jnp.asarray([[1.0, 1.0], [1.0, 1.0]], jnp.float32)
    region = terms.region(jax.make_jaxpr(jax.lax.clamp)(lo_v, mid_v, hi_v))
    out_term = region.outputs[0]
    assert out_term is not None
    mesh = jax.make_mesh((1,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:1])
    split = NamedSharding(mesh, P("data", None))
    replicated = NamedSharding(mesh, P(None, None))
    with jax.set_mesh(mesh):
        lo_s = jax.device_put(lo_v, split)
        mid_r = jax.device_put(mid_v, replicated)
        hi_r = jax.device_put(hi_v, replicated)
        ref_out = jax.jit(jax.lax.clamp)(lo_s, mid_r, hi_r)
        got_out = jax.jit(lambda a, b, c: forms.evaluated(region, out_term, [a, b, c], {}))(
            lo_s, mid_r, hi_r)
        np.testing.assert_array_equal(np.asarray(got_out), np.asarray(ref_out))
        assert explicit_spec(got_out) == explicit_spec(ref_out)
