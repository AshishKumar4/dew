"""The algebra pass where Dew compiles its programs (docs/design/algebra.md §2, §6.7): every outer program and
the resident training step jit their function rewritten, under the switch the gate opens per arm (`passes`);
the bodies of nested programs, scans, loops, conditionals and checkpoints are rewritten in place; products
(`dot_general`) are terms the rules read; and each rewrite is recorded in the one kernel report."""

import dataclasses
import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from egglog import EGraph
from reference_error import assert_as_exact, assert_computes_the_oracle
from test_algebra import cheaper_spliced, rows, two_sums

from dew import algebra
from dew.algebra import cost, engine, program, setting, stored, terms
from dew.nn import programs
from dew.nn.kernels import generation, options, targets
from dew.nn.kernels.templates import cost as kernel_cost, report


def test_each_contraction_states_its_own_length():
    """Two products of one parameters' index (one dimension numbers, one dtype) contracting 2 and 4096
    elements: each states its own contracted length's power (`rules.contracted_length`, by its product), where
    one stated per parameters' index let a reordering of the longer read the shorter's and admit a sum past
    the program's reach (row 3577)."""
    from egglog import EGraph, eq, get_callable_args, i64

    closed = jax.make_jaxpr(lambda b, c, a, x: (jnp.dot(b, c), jnp.dot(a, x)))(
        *rows(1, (8, 2), (2, 16), (8, 4096), (4096, 16)))
    region = terms.region(closed)
    graph = EGraph()
    engine.stated(graph, region)
    short, long = (term for term, _ in region.shapes if get_callable_args(term, terms.Term.dot) is not None)
    assert graph.check_bool(eq(algebra.rules.contracted_length(short)).to(i64(1)))
    assert graph.check_bool(eq(algebra.rules.contracted_length(long)).to(i64(12)))


def test_a_terms_constructor_read_once_answers_as_egglog_deconstructing_it():
    """A term's arguments asked of a constructor and of a set of them (`terms.args_of`), the term's
    constructor read once (`terms.made_by`), are egglog's
    `get_callable_args`' answer for every term a program's region holds (leaves, literals, sums, products,
    maxima, conversions), each read through a derivation's method (`stepped`) and function
    (`moment_anchor`), and a value: its arguments where it is a call of that constructor, None otherwise,
    under the language's every constructor, a leaf's, a literal's and the readings' (row 14214's extraction
    callbacks ask it of every node)."""
    from egglog import get_callable_args, i64

    from dew.algebra.derive_moments import moment_anchor

    closed = jax.make_jaxpr(lambda x, w: (jnp.sum(x * w, -1), jnp.max(x, -1) + 2.0,
                                          (x @ w.T).astype(jnp.bfloat16)))(*rows(1, (4, 8), (4, 8)))
    region = terms.region(closed)
    found = [term for term, _ in region.shapes]
    readings = [read for term in found for read in (term.stepped(), moment_anchor(term))]
    constructors = (*terms.LANGUAGE, terms.Term.leaf, terms.Term.literal, terms.Term.stepped, moment_anchor)

    def keys(args):
        return None if args is None else tuple(map(terms.key, args))

    for term in [*found, *readings, i64(3)]:
        asked = {constructor: keys(get_callable_args(term, constructor)) for constructor in constructors}
        assert {constructor: keys(terms.args_of(term, constructor)) for constructor in constructors} == asked
        assert keys(terms.args_of(term, terms.LANGUAGE_REFS)) == next(
            (asked[constructor] for constructor in terms.LANGUAGE if asked[constructor] is not None), None)
    # Every term of the region and its readings is one of the constructors' calls, the value none's.
    assert all(any(terms.args_of(term, constructor) is not None for constructor in constructors)
               for term in [*found, *readings])
    made = {terms.made_by(term) for term in found}
    assert made >= {terms.ref(constructor) for constructor in (terms.Term.leaf, terms.Term.reduce,
                                                               terms.Term.dot, terms.Term.binary)}


def test_a_scale_lifted_past_a_product_is_priced_at_its_shape():
    """A row scale lifted past a matrix product (`linear`'s lift, `(s x) @ y` as `s (x @ y)`): its broadcast
    to the product's extent states that extent, so the region's price counts the lifted broadcast and its
    multiply, where a broadcast of no stated shape was priced free (row 3581)."""
    from egglog import Vec, eq, i64

    closed = jax.make_jaxpr(lambda x, y, s: (x * s[:, None]) @ y)(*rows(1, (64, 32), (32, 16), (64,)))
    # Operands of declared magnitudes, so the lift's products stay under the program's reach (`dominated`).
    region = terms.region(closed, {0: 1.0, 1: 1.0, 2: 1.0})
    graph = EGraph()
    engine.graphed(region, graph)
    done = engine.saturate(graph, region, (algebra.rules.RULES["linear"],), algebra.SATURATION)
    assert done.fired["linear"] > 0
    scale = terms.Term.leaf(i64(2))
    lift = graph.extract(algebra.rules.lifted(Vec[i64](i64(64), i64(16)), i64(0)))
    broadcast = scale.shaped("broadcast_in_dim", lift)
    assert graph.check_bool(eq(algebra.rules.shape(broadcast)).to(Vec[i64](i64(64), i64(16))))


def test_a_program_the_pass_rewrites_is_traced_once_at_the_compile_point():
    """The compile point (`options.program`) lowers a program the pass rewrites from the rewritten program
    itself, never traced again (row 6977: its replay was a whole second trace of every rewritten step), and
    what it runs is that program's: two sums the pass joins, as the rewritten function computes them."""
    from dew.telemetry.compiles import Compiles

    operands = rows(3, (64, 128), (64, 128), (64, 128))
    compiled = options.program(two_sums)
    with Compiles("two_sums") as heard:
        traced = compiled.trace(*operands)
    assert [found.kind for found in heard.programs].count("traced") == 1
    np.testing.assert_array_equal(traced.lower().compile()(*operands),
                                  jax.jit(algebra.rewritten(two_sums))(*operands))


def _clamped_products(x, a, b, lower, upper, operand=jnp.tanh):
    """A clamped value read by both products of an elementwise sum, eligible for distributivity."""
    clamped = jax.lax.clamp(lower, operand(x), upper)
    return jnp.sum(clamped * jnp.tanh(a) + clamped * jnp.tanh(b), axis=-1)


CLAMP_EDGES = np.asarray([np.inf, -np.inf, 0.0, -0.0, 0.3, 1.0, -2.0, 5.0, 2.0 ** -140], np.float32)
"""A clamp's operands at its edges: both infinities, signed zeros (a bound at 0's), values between, on and
past bounds of 0 and 1, and a subnormal; a NaN beside them in one row of their program (`_clamp_edges`)."""


def _clamp_edges() -> jax.Array:
    """`CLAMP_EDGES` over a 64 by 128 program, a NaN in its first row alone, so every other row's sums are
    finite and the first's carries the NaN through."""
    edges = np.resize(CLAMP_EDGES, (64, 128))
    edges[0, 0] = np.nan
    return jnp.asarray(edges)


def _clamp_draw(seed: int) -> tuple[jax.Array, ...]:
    """A clamp's finite edges and bounds (0, 1, and +-0.5) beside drawn values, over a 64 by 128 program, and
    the two products' operands."""
    rng = np.random.default_rng(seed)
    finite = CLAMP_EDGES[np.isfinite(CLAMP_EDGES)]
    x = rng.choice(np.concatenate([finite, [0.5, -0.5], rng.standard_normal(16)]), (64, 128))
    return (jnp.asarray(x, jnp.float32), *rows(seed, (64, 128), (64, 128)))


@pytest.mark.parametrize("bounds", ["scalar", "crossed", "array", "of an unbounded operand"])
def test_a_rewritten_clamps_derivative_is_zero_at_its_bounds_and_its_program_on_par(bounds):
    """A clamp is an operation of its own (`Term.clamp`), emitted as itself: the pass joins two products a
    clamped value is read by, scalar, crossed (lower above upper) and array bounds, and of an operand nothing
    bounds (a clamp is bounded by its bounds alone, an infinity clamped to one). Its derivative is zero
    exactly wherever the written program's is, at a bound and past one, and a NaN where it is one, over the
    clamp's edges (a maximum and a minimum would halve it at a bound: 0.76 where it is 0, row 7286's
    finding); the rewritten program and its gradient are on par with the written ones (check 1)."""
    x = _clamp_edges()
    a, b = rows(5, x.shape, x.shape)
    def scalars(*values):
        return lambda a, b: tuple(jnp.asarray(value, a.dtype) for value in values)

    # The bounds in the operands' dtype (a clamp's are its operand's), check 1's truth's float64 among them.
    bounded = {"scalar": scalars(0, 1), "crossed": scalars(1, 0),
               # Bounds of their own values, bounded (a clamp's magnitude is its bounds'), x's shape.
               "array": lambda a, b: (-0.5 * jnp.abs(jnp.tanh(b)), jnp.abs(jnp.tanh(a))),
               "of an unbounded operand": scalars(-0.5, 0.5)}[bounds]
    operand = (lambda x: x) if bounds == "of an unbounded operand" else jnp.tanh

    def clamped(x, a, b):
        return _clamped_products(x, a, b, *bounded(a, b), operand=operand)

    def gradient(form):
        return jax.grad(lambda x, a, b: jnp.sum(form(x, a, b)))

    assert cheaper_spliced(clamped, x, a, b)
    rewritten = algebra.rewritten(clamped)
    found, wanted = (np.asarray(jax.jit(gradient(form))(x, a, b)) for form in (rewritten, clamped))
    held = wanted == 0
    np.testing.assert_array_equal(found[held], wanted[held])
    np.testing.assert_array_equal(np.isnan(found), np.isnan(wanted))
    for arm, reference in ((rewritten, clamped), (gradient(rewritten), gradient(clamped))):
        assert_as_exact(jax.jit(arm), jax.jit(reference), _clamp_draw, f"a clamp's products, {bounds}",
                        seeds=16)


def test_a_clamp_is_priced_as_a_maximum_and_a_minimum_of_its_operand_read_once():
    """A clamped value's price (`cost.work`) is its operand's and two operations an element, a maximum's and
    a minimum's, its operand read once: as an operation the language did not speak, a clamp was a leaf of its
    own, its output read again and none of its arithmetic counted (row 7286)."""
    def priced(fn):
        region = terms.region(jax.make_jaxpr(fn)(jnp.ones((64, 128), jnp.float32)))
        return written_price(region, cost.fused(setting.target("sm90"))).work

    plain = priced(jnp.tanh)
    clamped = priced(lambda x: jax.lax.clamp(np.float32(-0.5), jnp.tanh(x), np.float32(0.5)))
    assert (clamped.operations - plain.operations, clamped.device_bytes) == (2 * 64 * 128, plain.device_bytes)


def test_a_program_closing_over_a_typed_key_compiles_through_the_pass():
    """A user's function compiled through Dew's seam (`dew.jit`, `options.program`) that closes over a typed
    PRNG key and binds an exponential, so the pass keys its body by its constants' bits (the attention
    family's anchor, `recognize._body_key`): it compiles, and its draw is the key's, bit for bit, as
    `jax.jit` draws it. NumPy reads no typed key's bits, which refused every such program (row 5860)."""
    key = jax.random.key(7)

    def sampled(x):
        return jnp.exp(x), jax.random.normal(key, x.shape)

    x = jnp.linspace(-1.0, 1.0, 16)
    _, drawn = options.program(sampled)(x)
    np.testing.assert_array_equal(np.asarray(drawn), np.asarray(jax.jit(sampled)(x)[1]))


ATTENTION_KEY_SEEDS = 8
"""The captured-key attentions' declared draws against the function under `jax.jit` (check 1)."""


def keyed_attention(q, k, v, key):
    """Multi-head attention `[batch, time, heads, width]` whose logits add a bias `key` draws."""
    bias = jax.random.normal(key, (q.shape[0], q.shape[2], q.shape[1], k.shape[1]), q.dtype)
    logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) * 0.25 + bias
    return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(logits, axis=-1), v)


def attention_draw(salt: int):
    """`keyed_attention`'s queries, keys and values, drawn from `salt`'s stream."""
    def draw(seed):
        rng = np.random.default_rng([salt, seed])
        return tuple(jnp.asarray(rng.standard_normal((2, 16, 2, 8)), jnp.float32) for _ in range(3))
    return draw


CAPTURED_KEYS = {
    "a captured key's": (5861, lambda keys, q: keys[0]),
    "a selected key's": (5862, lambda keys, q: jax.lax.select(q[0, 0, 0, 0] > 0, *keys)),
}
"""Typed PRNG keys an attention's bias draws from: its salt (its keys' seeds start there) and the key it
draws with, one it closes over or one of two its query's sign selects."""


@pytest.mark.parametrize("bias", list(CAPTURED_KEYS))
def test_an_attention_whose_bias_draws_from_a_captured_key_compiles_through_the_pass(bias):
    """A multi-head attention whose logits add a bias drawn from a typed PRNG key it closes over
    (`CAPTURED_KEYS`), compiled through Dew's seam: the pass recognizes the attention, its bias's draw inside
    the candidate (`recognize`), its normal form taking the key as the constant it is
    (`normal_form.canonical`), a key a selection moves a value of the candidate, which the pass reads as no
    number (`terms`, its bound and its literals' facts); the program it compiles is on par with the function
    under `jax.jit` from the function in float64 (check 1). NumPy reads no typed key's bits, which refused
    every such program (row 5860)."""
    from reference_error import dew_programs

    salt, chosen = CAPTURED_KEYS[bias]
    keys = jax.random.key(salt), jax.random.key(salt + 1)

    def attended(q, k, v):
        return keyed_attention(q, k, v, chosen(keys, q))

    assert_as_exact(dew_programs(options.program(attended)), attended, attention_draw(salt),
                    f"an attention with {bias} bias", seeds=ATTENTION_KEY_SEEDS)


def test_every_outer_program_is_rewritten_unless_its_arm_turns_the_pass_off():
    """An outer program (`options.program`) traces its function rewritten, so its lowering, its trace and its
    executable read one program; under `algebra.passes(on=False)`, which the gate opens for a reference arm,
    the same program traces unrewritten, and a program already held retraces as the switch changes, and as
    the target its forms are priced for does (`generation.assumed`): each a new executable."""
    x, y, a = rows(2, (8, 64), (8, 64), (8, 64))
    program = options.program(two_sums)

    def spliced() -> bool:
        with report.refusals():
            program.trace(x, y, a)
            return any(made.spliced for made in report.rewrites())

    assert spliced()
    with algebra.passes(on=False):
        assert not spliced()
        off = program.executable(x, y, a)
    on = program.executable(x, y, a)
    assert off is not on
    with generation.assumed("sm90"):
        elsewhere = program.executable(x, y, a)
    assert elsewhere is not on and elsewhere is not off
    np.testing.assert_array_equal(np.asarray(program(x, y, a)), np.asarray(on(x, y, a)))


def test_a_rewrite_is_recorded_in_the_kernel_report():
    """Each program the pass rewrites is recorded in the one kernel report (`report.rewrites`): the equations
    it read, the rule sets that fired and the nodes they introduced, the region's price before and after, the
    pass's seconds, and the roots whose cheaper form the program took, counted once the splice lands (a
    report recorded before its splice claimed forms the program may not have taken; row 3582)."""
    def joined(x, y, a):
        return two_sums(x, y, a)

    x, y, a = rows(3, (8, 64), (8, 64), (8, 64))
    with report.refusals():
        options.program(joined).compiled(x, y, a)
        [made] = report.rewrites()
    assert made.fired.get("joined", 0) > 0
    assert made.after < made.before
    assert made.seconds > 0
    assert made.spliced == 1


def test_a_pass_without_a_rule_set_leaves_its_rewrites_untaken():
    """A pass that leaves sets out admits none of their rewrites: only `joined` can join these counts.
    Without it they compute what the program with no pass computes. A derivation's named set can be
    left out; a dev-time set, a derivation's defining set and an unregistered name are refused."""
    from dew.algebra.program import passes

    def joined(x, y, a):
        return two_sums(x, y, a)

    x, y, a = rows(3, (8, 64), (8, 64), (8, 64))
    with report.refusals(), passes(without=("linear",)):
        options.program(joined).compiled(x, y, a)
        [made] = report.rewrites()
    assert "linear" not in made.admitted and "linear" not in made.fired and made.fired.get("joined", 0) > 0
    with report.refusals(), passes(without=("linear", "joined")):
        computed = options.program(joined).compiled(x, y, a)(x, y, a)
        assert not report.rewrites()
    with passes(on=False):
        traced = options.program(joined).compiled(x, y, a)(x, y, a)
    np.testing.assert_array_equal(np.asarray(computed), np.asarray(traced))
    with passes(without=("carried",)):
        pass
    for unnamed in ("stable", "decoupled", "lineal"):
        with pytest.raises(ValueError), passes(without=(unnamed,)):
            pass


def test_a_programs_whole_pass_is_recorded_by_either_entry():
    """Each program's whole pass is recorded in seconds whichever entry runs it (`report.passes`, row 5339):
    the compile point's rewrite of a jit's trace (`options.program`) and a function's own
    (`algebra.rewritten`, which recorded none), each at least what its region's derivation took, which it
    holds."""
    x, y, a = rows(3, (8, 64), (8, 64), (8, 64))
    for run in (lambda: options.program(lambda x, y, a: two_sums(x, y, a)).compiled(x, y, a),
                lambda: algebra.rewritten(two_sums)(x, y, a)):
        with report.refusals():
            run()
            passes, [made] = report.passes(), report.rewrites()
        assert passes
        assert sum(passes) >= made.seconds > 0


def two_products_summed(a, x, y):
    """`sum(a * x) + sum(a * y)` over the last axis: two sums of products that share a factor, which the
    program bounds none of."""
    return jnp.sum(a * x, axis=-1) + jnp.sum(a * y, axis=-1)


def test_a_deep_computation_traced_twice_is_on_par_with_the_function():
    """A chain of 40 steps reading each value twice (`a cos(a)`, which stays normal) traced twice over one
    input (JAX merges no equal values, so the two are apart), its results added (a distributivity head, so
    the pass bounds the whole program's values, `program._held`): rewritten, on par with the function by
    check 1. Its skeletons are one object for each form (`terms.Skeleton.made`): compared as nested tuples,
    each equal pair walked every path through their sharing, 2**40 of them, past the test's deadline (train
    902 F1)."""
    def doubled(x):
        a = b = x
        for _ in range(40):
            a = a * jnp.cos(a)
        for _ in range(40):
            b = b * jnp.cos(b)
        return a + b

    assert_as_exact(jax.jit(algebra.rewritten(doubled)), jax.jit(doubled), lambda seed: rows(seed, (8, 64)),
                    "two equal deep chains", seeds=16)


def test_a_region_no_rule_may_fire_in_is_recorded_unpriced():
    """A window whose values the program bounds none of builds no terms (`rules.reorderable`), so nothing
    prices it: its record holds no price where one a rule fires in holds both (row 5340: its 0.0 before and
    after read as a region that costs nothing)."""
    a, x, y = rows(5, (8, 64), (8, 64), (8, 64))
    with report.refusals():
        algebra.rewritten(two_products_summed)(a, x, y)
        [left] = report.rewrites()
        algebra.rewritten(two_sums)(x, y, a)
        fired = report.rewrites()[-1]
    assert (left.before, left.after, left.iterations, left.spliced) == (None, None, 0, 0)
    assert fired.after < fired.before


def test_a_program_the_rules_cannot_rewrite_is_kept_as_traced(tmp_path, monkeypatch):
    """A program whose math no rule's left side reads (no sum of two reductions, products or contractions,
    no reduction of a product), in its own body or in a scan's, is left as traced: none of its regions is
    saturated or recorded, and it computes what it traced, so a program of many such bodies pays the pass
    nothing (row 3279: a rollout pool paid for every region). Each body it leaves as written is kept in the
    derivation store (`stored.keep_as_written`): a process holding none of its closings walks none again."""
    from jax.extend.core import Primitive

    def stepped(x, step=lambda carry, row: (jnp.tanh(carry + row), carry * 2.0)):
        return jax.lax.scan(step, x[0], x)[1]

    monkeypatch.setenv("DEW_DERIVED_DIR", str(tmp_path))
    x = rows(4, (6, 8))[0]
    with report.refusals():
        before = jax.make_jaxpr(stepped)(x)
        after = jax.make_jaxpr(algebra.rewritten(stepped))(x)
        assert report.rewrites() == ()
    np.testing.assert_array_equal(np.asarray(jax.core.eval_jaxpr(after.jaxpr, after.consts, x)[0]),
                                  np.asarray(jax.core.eval_jaxpr(before.jaxpr, before.consts, x)[0]))
    kept = len(os.listdir(tmp_path / stored.AS_WRITTEN))
    program._STRUCTURAL_CLOSED.clear()
    jax.make_jaxpr(algebra.rewritten(lambda x: stepped(x, lambda c, r: (jnp.tanh(c + r), c * 2.0))))(x)
    reread = list(program._STRUCTURAL_CLOSED.values())

    # A user's primitive under a JAX name may leave no decision for a process using JAX's own.
    unsafe = tmp_path / "unsafe"
    monkeypatch.setenv("DEW_DERIVED_DIR", str(unsafe))
    closed = jax.make_jaxpr(jax.lax.tanh)(x)
    eq, = closed.jaxpr.eqns
    other = eq.replace(primitive=Primitive(eq.primitive.name))
    foreign = closed.replace(jaxpr=closed.jaxpr.replace(eqns=[other]))
    program._closed(foreign, accurate=False, saturation=engine.SATURATION, kernels=False)
    assert not (unsafe / stored.AS_WRITTEN).exists()

    read = [body for body, _ in reread if body is program._AS_WRITTEN]
    assert kept >= 1 and len(read) == kept, (kept, len(read))


@jax.jit
def _layer(x, w):
    """A jitted layer a model calls at each of its call sites: one body JAX shares across them."""
    return jnp.tanh(x @ w) + x


def test_a_programs_range_proofs_read_for_some_values_are_its_whole_walks_for_them():
    """The range proofs a program's windows read (`fusion.proven_ranges` over their values alone, the walk's
    slice of what they read) are the whole walk's for those values: a softmax's normalized weights (a
    proof the walk carries across its max, exponential and sum), a value beside it and an output, each
    sliced apart."""
    from dew.algebra import fusion

    def program(x, y):
        weights = jnp.exp(x - jnp.max(x, axis=-1, keepdims=True))
        normalized = weights / jnp.sum(weights, axis=-1, keepdims=True)
        return normalized * 2.0, jnp.tanh(y) * 3.0

    closed = jax.make_jaxpr(program)(*rows(3, (4, 8), (4, 8)))
    held, apart = terms.proven(closed)
    for target in [equation.outvars[0] for equation in closed.eqns] + list(closed.outvars):
        sliced_held, sliced_apart = fusion.proven_ranges(closed, {target})
        assert (sliced_held[target], sliced_apart[target]) == (held[target], apart[target]), target


def test_a_body_shared_by_its_call_sites_stays_shared():
    """A model calling one jitted layer eight times, nothing to rewrite: with the pass on the model compiles
    as many programs as it does with the pass off (`dew.telemetry.compiles`), so a model's layers lower and
    compile once, their kernels too, not once a call site (each rebuilt body made a Qwen3.5-4B training
    step's compile many times longer on an H100)."""
    def model(x, ws):
        for w in ws:
            x = _layer(x, w)
        return jnp.sum(x)

    x, *ws = rows(0, *[(64, 64)] * 9)

    from dew.telemetry.compiles import Compiles

    def compiled(*, on: bool) -> int:
        jax.clear_caches()
        with algebra.passes(on), Compiles(None) as heard:
            jax.jit(algebra.rewritten(model))(x, ws).block_until_ready()
        return len(heard.programs)

    assert compiled(on=True) == compiled(on=False)


def _rewrites(fn, operands_) -> tuple:
    """The rewrites the pass records as `fn` traces over `operands_` (`report.rewrites`)."""
    with report.refusals():
        jax.make_jaxpr(algebra.rewritten(fn))(*operands_)
        return report.rewrites()


def test_a_window_of_one_structure_is_derived_once_across_the_programs_a_process_compiles():
    """Two programs whose windows have one structure, their values named apart (every compile a planner makes
    of one step, a resumed run's relowering, every layer of a stack), take one derivation: the second
    program's window is rewritten with the first's forms, reused, not saturated again (row 3764), and
    computes what its program computes (check 1)."""
    shapes = ((3, 40), (3, 40), (3, 40))

    def swapped(x, y, a):
        return two_sums(y, x, a)

    _rewrites(two_sums, rows(7, *shapes))
    [made] = _rewrites(swapped, rows(7, *shapes))
    assert (made.reused, made.spliced) == (True, 1)
    assert_as_exact(jax.jit(algebra.rewritten(swapped)), jax.jit(swapped), lambda seed: rows(seed, *shapes),
                    "a reused window's forms", seeds=8)


SHAPES_MARKED = ((8, 48), (8, 48), (8, 48))
"""The operands of the marked spans' programs below: their shapes no other test of this module draws."""


@pytest.mark.parametrize("generation_name", ["sm80", "sm90", "sm120"])
def test_a_template_walks_span_is_priced_at_its_gpus_kernel_step(generation_name):
    """A template's tile walk prices its span, a chain of dependent steps each reading the last, at its GPU's
    in-kernel step (one dependent reduction of a tile within a program, measured as the slope over 1,024 to
    16,384 steps), so a walk of 10,000 such steps and little work costs 10,000 times a walk of one, and no
    walk is free (row 4080)."""
    target = generation.gpu_target(generation_name)
    step = kernel_cost.walked(kernel_cost.Work(flops=1.0, span=1), target)
    assert kernel_cost.walked(kernel_cost.Work(flops=1.0, span=10_000), target) == 10_000 * step > 0


def test_a_template_walks_chain_is_priced_at_its_parts_measured_latencies():
    """A tile walk's dependent path (`Chain`) waits on its products, its warpgroups' barriers and its cold
    tile copies, each at the latency the part measured (`GpuTarget.product_latency`, `barrier_seconds`,
    `copy_latency`): a recurrence chunk step waiting on four products of 128 columns and two round trips
    costs their sum, where its span alone priced one reduction (row 4123), and one waiting on a 32 KiB tile
    copied cold, waited whole, the copy's fixed seconds and its slope's (row 12371)."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    assert target.product_latency and target.barrier_seconds and target.copy_latency, "a GH200's latencies"
    (fixed, per_column), barrier = target.product_latency, target.barrier_seconds
    chain = kernel_cost.Chain(span=1, products=4, columns=4 * 128, barriers=2)
    chained = kernel_cost.walked(kernel_cost.Work(flops=1.0, chains=(chain,)), target)
    spanned = kernel_cost.walked(kernel_cost.Work(flops=1.0, span=1), target)
    # Its span's one reduction at the die's step, none where the GH200's own is unmeasured (row 14183).
    expected = (target.kernel_step_seconds or 0.0) + 4 * fixed + 512 * per_column + 2 * barrier
    assert_computes_the_oracle(np.float64(chained), np.float64(expected), "the chain's seconds", roundings=8)
    assert chained > 4 * spanned
    copied, per_byte = target.copy_latency
    cold = kernel_cost.Chain(span=1, products=4, columns=4 * 128, barriers=2, whole_copies=1,
                             whole_copy_bytes=32768)
    waited = kernel_cost.walked(kernel_cost.Work(flops=1.0, chains=(cold,)), target)
    assert_computes_the_oracle(np.float64(waited), np.float64(expected + copied + 32768 * per_byte),
                               "the cold copy's seconds", roundings=8)


@pytest.mark.parametrize("products", [2, 0], ids=["events-bound", "ring-bound"])
def test_a_copy_waited_whole_before_a_rings_walk_leaves_the_rings_stages_to_its_copies(products):
    """A path waiting on one tile copied with no ring ahead (a program's queries copied before its walk,
    `Chain.whole_copies`) then on a walk's 256 copies through a ring of three stages waits the first copy
    whole and the ring's copies past what its stages hide, the order of the two alike, whether its events or
    its ring's copies bound it; a ring's copies at one stage, which read such a path's ring as one stage, are
    refused (row 14308: a GH200 forward's 64-key tiles priced far past what they ran); and copies waited
    whole fewer than none (a walk's end trips' correction) wait none, as a ring's do."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    copied, per_byte = target.copy_latency
    (fixed, per_column), barrier = target.product_latency, target.barrier_seconds
    once = kernel_cost.Chain(whole_copies=1, whole_copy_bytes=8192)
    step = kernel_cost.Chain(products=products, columns=128 * products, barriers=1, copies=1, copy_bytes=8192,
                             stages=3)
    whole = copied + 8192 * per_byte
    events = 256 * (products * fixed + 128 * products * per_column + barrier)
    bounds = (whole + events, (256 * whole + whole + events) / 3)
    assert (bounds[0] > bounds[1]) == (products > 0)
    for path in (once.then(step.times(256)), step.times(256).then(once)):
        assert (path.stages, path.whole_copies, path.copies) == (3, 1, 256)
        assert_computes_the_oracle(np.float64(kernel_cost.chained(kernel_cost.Work(chains=(path,)), target)),
                                   np.float64(max(bounds)), "the path's seconds", roundings=8)
    with pytest.raises(ValueError):
        kernel_cost.Chain(copies=1, copy_bytes=8192)
    corrected = kernel_cost.Chain(barriers=1, whole_copies=-1, whole_copy_bytes=-8192)
    assert kernel_cost.chained(kernel_cost.Work(chains=(corrected,)), target) == barrier


def test_a_rings_stages_hide_a_tile_copy_its_steps_outlast():
    """A step's tile copy through a ring of S stages is waited on only past what S - 1 steps ahead hide: a
    step of C seconds takes max(C, (L + C) / S) for a copy of L seconds, so a 4-stage ring hides a copy of
    1.5 steps and a 2-stage ring of the same copy waits on part of it (row 4123)."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    copy = dataclasses.replace(target.part, copy=(1000e-9, 0.0))
    target = dataclasses.replace(target, measured={target.device_kind: copy})
    step = kernel_cost.Chain(products=4, columns=4 * 128)
    work = kernel_cost.walked(kernel_cost.Work(chains=(step,)), target)
    hidden = kernel_cost.Chain(products=4, columns=4 * 128, copies=1, stages=4)
    waited = dataclasses.replace(hidden, stages=2)
    assert kernel_cost.walked(kernel_cost.Work(chains=(hidden,)), target) == work
    waiting = kernel_cost.walked(kernel_cost.Work(chains=(waited,)), target)
    assert_computes_the_oracle(np.float64(waiting), np.float64((1000e-9 + work) / 2),
                               "the waited ring's step", roundings=4)


def test_the_exact_extractor_reads_a_walks_longest_path_as_the_greedy_price_does():
    """The algebra's walk schedule's peak (`Walk.spanned`, what the exact extractor reads) is the longest
    dependent path the greedy price takes (`templates.cost.walked`): on a GH200 a form of one reduction and
    four barrier round trips costs more than one of two reductions, where its span alone read less."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    schedule = cost.walk(target)
    waits = kernel_cost.Work(chains=(kernel_cost.Chain(span=1, barriers=4),))
    reductions = kernel_cost.Work(span=2)
    assert schedule.spanned(waits) == kernel_cost.walked(waits, target)
    assert schedule.spanned(waits) > schedule.spanned(reductions)


@pytest.mark.parametrize("generation_name", ["sm80", "sm90"])
def test_integer_operations_take_the_integer_units_rate(generation_name):
    """An integer operation runs on a multiprocessor's ALU at 64 results a clock on sm80 and sm90 (CUDA C++
    Programming Guide 12.6, §5.4.1 Table 4: 32-bit integer add, shift, logic, compare), beside the fp32 lanes,
    not on them: a walk of integer work alone costs its count over that rate, and fp32 work beside it no more
    (row 5386)."""
    target = generation.gpu_target(generation_name)
    integers = kernel_cost.Work(integer_operations=64.0 * 10_000)
    alone = kernel_cost.walked(integers, target)
    assert_computes_the_oracle(np.float64(alone), np.float64(10_000 / target.loaded_clock_hz),
                               "integer work's seconds", roundings=4)
    assert kernel_cost.walked(integers + kernel_cost.Work(operations=128.0), target) == alone


REGISTERED_AFTER = """
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
from egglog import eq, i64, rule, union, var
from jax.core import eval_jaxpr

from dew import algebra
from dew.algebra import program, rules
from dew.algebra.terms import Term


def sums(x, y):
    return jnp.sum(jnp.exp(x), -1) + jnp.sum(jnp.tanh(y), -1)


def branched(x, y):
    return jax.lax.cond(jnp.sum(x) > 0, sums, lambda x, y: sums(y, x), x, y)


def alone(x, y):
    return jnp.exp(jnp.tanh(x))


rng = np.random.default_rng(0)
x, y = (jnp.asarray(rng.standard_normal((5, 38)), jnp.float32) for _ in range(2))
closed = jax.make_jaxpr(branched)(x, y)


def computed():
    window = jax.jit(algebra.rewritten(sums))(x, y)
    rewritten = algebra.rewritten_program(closed)
    body = eval_jaxpr(rewritten.jaxpr, rewritten.consts, x, y)[0]
    lone = jax.jit(algebra.rewritten(alone))(x, y)
    return (float(jnp.max(jnp.abs(window - sums(x, y)))), float(jnp.max(jnp.abs(body - sums(x, y)))),
            float(jnp.max(jnp.abs(lone - alone(x, y)))))


before = computed()
variable, root, params = var("x", Term), var("root", Term), var("params", i64)
rewritten = rule(eq(variable.unary("exp", params)).to(root)).then(union(root).with_(variable))
exponential = rules.RuleFamily("the exponential as its argument", (rewritten,), (jnp.exp, lambda x: x, None))
rules.register(rules.Rules.declared("registered after", "reorders", (exponential,), "a test's"))
os.environ["DEW_DERIVED_DIR"] = sys.argv[1]
program._closed(jax.make_jaxpr(jax.lax.tanh)(x), accurate=False, saturation=algebra.SATURATION, kernels=False)
print(json.dumps({"before": before, "after": computed()}))
"""
"""A process that rewrites a program's window, a branch body of one held program and a program holding an
exponential alone, registers a rule set (one that rewrites an exponential to its argument), and rewrites
them again."""


def written_price(region: terms.Region, schedule) -> cost.Seconds:
    """`region`'s price as written under `schedule` (`cost.model`): the greedy extraction of its e-graph, no
    rule run on it."""
    graph = EGraph()
    bundle, _ = engine.graphed(region, graph)
    return graph.extract(bundle, include_cost=True, extractor="greedy-dag",
                         cost_model=cost.model(region, schedule))[1]


def test_a_rule_set_registered_after_a_rewrite_reaches_the_programs_rewritten_after_it(tmp_path):
    """A window's and a body's rewrite are kept by everything their derivation reads, the rule sets the
    registry admits among them: a set registered after a program was rewritten (a user extending the
    algebra in a running process) reaches the next rewrite of a window of its structure and of the same held
    branch body, where a rewrite kept from before it would stand; and a program whose only math the set
    reads is the set's left side (an exponential alone, no sum beside it) is rewritten too: the pass opens
    its windows at each registered rule's own head (`rules.heads`), read from the term its union rewrites
    however the rule spells that term's equality (here the term first, its root second), where a table
    written beside the rules listed no exponential and left such a rule unreachable."""
    done = subprocess.run([sys.executable, "-c", REGISTERED_AFTER, str(tmp_path)], capture_output=True,
                          text=True, check=True, env={**os.environ, "JAX_PLATFORMS": "cpu"})
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert max(found["before"]) < 1e-4
    assert min(found["after"]) > 0.1
    assert not (tmp_path / stored.AS_WRITTEN).exists()


@pytest.mark.parametrize("function, exponentials", [
    (jnp.exp, 64 * 64), (jnp.sqrt, 64 * 64), (jax.lax.erf, 0), (jnp.expm1, 0)],
    ids=lambda f: getattr(f, "__name__", None))
def test_a_functions_work_is_the_units_the_kernels_counter_names(function, exponentials):
    """A region's elementwise function is priced on the units the kernels' counter states it issues on
    (`operation_work.SPECIAL_FUNCTIONS`, `cost.work`): an exp and a square root on the special-function
    units, an erf and an expm1 on the CUDA cores (XLA's polynomial; CUDA's expm1f, FMAs alone), where the
    algebra's own table charged all four as exponentials."""
    region = terms.region(jax.make_jaxpr(function)(jnp.ones((64, 64), jnp.float32)))
    price = written_price(region, cost.fused(setting.target("sm90")))
    assert price.work.exponentials == exponentials, price.work


def test_a_window_rewritten_under_another_matmul_precision_is_derived_again():
    """A window's derivation is keyed by the matmul precision its pricing reads for a product of no stated
    precision (`jax.default_matmul_precision`: TF32 at the default, the CUDA cores' IEEE fp32 above it): a
    held program rewritten again under another precision is derived afresh, not read from the first."""
    def scaled(x, y, b):
        x, y = jnp.tanh(x), jnp.tanh(y)
        return jnp.dot(x, y.T) * 0.5 + jnp.dot(b, y.T) * 0.5

    closed = jax.make_jaxpr(scaled)(*rows(16, (12, 72), (12, 72), (12, 72)))
    reused = []
    for precision in ("default", "highest"):
        with report.refusals(), jax.default_matmul_precision(precision):
            algebra.rewritten_program(closed)
            reused.append([made.reused for made in report.rewrites()])
    assert reused[0] and not any(reused[0]) and not any(reused[1])


def test_a_branch_a_pass_writes_an_ordered_effect_into_compiles_and_runs_both_ways():
    """A conditional one of whose branches a pass writes an equation into that holds an ordered effect (an
    interpreted kernel's IO callbacks, as fusion writes a launch's portable branch: `programs.with_bodies_of`,
    `with_equations`), lowered as jit lowers a rewritten program, never traced again (`program.traced_as`),
    and run down both branches: the conditional and the program holding it state the effect, so its lowering
    threads the effect's token, where they kept the effects they were traced with and the lowering raised a
    `KeyError` on the effect (an interpreted launch's `OrderedIOEffect`, row 12217)."""
    def branched(p, x):
        return jax.lax.cond(p, lambda x: x + 1, lambda x: x * 2, x)

    x, taken = jnp.float32(3.0), jnp.ones((), bool)
    traced = jax.jit(branched).trace(taken, x)
    closed = traced.jaxpr
    printed = jax.make_jaxpr(lambda x: (jax.debug.print("{}", x, ordered=True), x + 1)[1])(x)
    (conditional,) = [equation for equation in closed.jaxpr.eqns if equation.primitive.name == "cond"]
    params = {**conditional.params, "branches": (conditional.params["branches"][0], printed)}
    written = programs.with_equations(closed.jaxpr, [
        programs.with_bodies_of(equation, params) if equation is conditional else equation
        for equation in closed.jaxpr.eqns])
    run = program.traced_as(traced, closed.replace(jaxpr=written)).lower().compile()
    assert [float(run(taken, x)), float(run(~taken, x))] == [4.0, 6.0]


def test_a_held_body_rewritten_under_another_tile_pin_takes_that_pin():
    """A body's rewrite is keyed by the tiles a tuning pins (`tuning.pinned`, which a launch reads at its
    rewrite, `KernelOp.pinned`): one held program rewritten again under another legal pin of its product's
    tile launches the product at that pin, not as the first rewrite wrote it (row 12169: the body's cache
    keyed the kernel choices but not the pins, so the second pin was never read)."""
    from jax.sharding import PartitionSpec

    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm import tiling

    mesh = jax.make_mesh((1,), ("data",), devices=jax.devices()[:1])

    def projected(x, w):
        def local(x, w):
            return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

        return jax.shard_map(local, mesh=mesh, in_specs=(PartitionSpec(), PartitionSpec()),
                             out_specs=PartitionSpec())(x, w)

    closed = jax.make_jaxpr(projected)(jax.ShapeDtypeStruct((256, 512), jnp.bfloat16),
                                       jax.ShapeDtypeStruct((512, 256), jnp.bfloat16))
    for tile in (tiling.Tiles(128, 128, 64, 4, 1, warpgroups=2, family="wgmma"),
                 tiling.Tiles(128, 64, 64, 2, 1, warpgroups=2, family="wgmma")):
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
              tuning.pinned({grouped_matmul.MosaicGmm: tile}), tuning.seen() as launches):
            algebra.rewritten_program(closed)
        taken = [observed.config for observed in launches]
        assert len(taken) == 1, taken
        assert [(config.block_n, config.stages) for config in taken if isinstance(config, tiling.Tiles)] == [
            (tile.block_n, tile.stages)], taken
    # Pins of two kinds named in either order are one set of pins, one trace context: a program jitted under
    # one order runs under the other without tracing again (a tuple's order keyed two contexts, two traces
    # and two rewrites of one body).
    traces = []

    def counted(x):
        traces.append(None)
        return x + 1

    stepped = jax.jit(counted)
    for pins in ({grouped_matmul.MosaicGmm: tile, grouped_matmul.MosaicTgmm: tile},
                 {grouped_matmul.MosaicTgmm: tile, grouped_matmul.MosaicGmm: tile}):
        with tuning.pinned(pins):
            stepped(jnp.ones(()))
    assert len(traces) == 1, len(traces)


def _mapped_over_rows(program, specs, devices: int = 2):
    """`program` mapped per shard (`jax.shard_map`) over `devices` of this process's devices, its axis
    `data`, its inputs split as `specs` (each a PartitionSpec's axes) and its outputs along their rows."""
    from jax.sharding import Mesh, PartitionSpec

    mesh = Mesh(np.asarray(jax.devices()[:devices]), ("data",))
    return jax.shard_map(program, mesh=mesh, in_specs=tuple(PartitionSpec(*spec) for spec in specs),
                         out_specs=PartitionSpec("data"))


SPLICED_BODIES = {
    "a mapped body's joined sums": (
        lambda: _mapped_over_rows(two_sums, (("data",), ("data",), ("data",))), 17, True),
    "a mapped body's span beside joined sums": (
        lambda: _mapped_over_rows(_span_of_a_constant_beside_joined_sums, (("data",),) * 3), 18, True),
    "a checkpoint's span of a constant beside joined sums": (
        lambda: jax.checkpoint(_span_of_a_constant_beside_joined_sums), 20, False),
}
"""Bodies the pass splices a cheaper form into: each made, its draw's seed, and whether it maps over a mesh.
Two sums a manual mesh's body joins (`two_sums`, every input split along their rows): the cheaper form,
traced over the window's inputs as the body types them (their manual axes among them, `forms.typed`), varies
as the values it replaces do, so it is spliced, where traced over unsplit types its values varied over
nothing and the output-type gate discarded it (row 6578). An Algebra span closing over an array
(`cumsum(sin(x * held))`, nothing the rules lower) beside them, in a manual mesh's body or a checkpoint's
(`jax.checkpoint`): the span, its array a constant of its own, is rewritten within its call, so no constant
reaches the body, which JAX's lowering of the map and the checkpoint binds none of, where opened, its array
was the body's and the lowering refused it (row 6578)."""


@pytest.mark.parametrize("body", [pytest.param(name, marks=pytest.mark.mesh(devices=2)) if mapped else name
                                  for name, (_, _, mapped) in SPLICED_BODIES.items()])
def test_a_bodys_joined_sums_are_spliced_and_it_computes_what_it_computes(body):
    """Each body (`SPLICED_BODIES`): the pass splices its join's cheaper form and the program computes what
    it computes (check 1)."""
    made, seed, _ = SPLICED_BODIES[body]
    wrapped = made()
    assert cheaper_spliced(wrapped, *rows(seed, *SHAPES_MARKED))
    assert_as_exact(jax.jit(algebra.rewritten(wrapped)), jax.jit(wrapped),
                    lambda seed: rows(seed, *SHAPES_MARKED), body, seeds=8)


def _span_of_a_constant_beside_joined_sums(x, y, a):
    """An Algebra span closing over an array (`cumsum(sin(x * held))`, nothing the rules lower) beside two
    sums the pass joins (`two_sums`): the constant-span witnesses' body."""
    from dew.nn.derivative_kinds import Algebra
    from dew.nn.derivatives import marked

    held = np.linspace(0.5, 1.5, x.shape[-1], dtype=np.float32)
    kept = marked(Algebra(), lambda x: jnp.cumsum(jnp.sin(x * held), axis=-1))(x)
    return kept, two_sums(x, y, a)


def test_a_partition_spec_with_unreduced_axes_keys_apart_from_one_without():
    """A parameter's partition spec keyed by its partitions as it states them and by its unreduced and reduced
    axes beside them (`terms.parameter_key`): a spec with unreduced axes (an Explicit mesh's partial sums, a
    gathered gradient's) keys, where unpacking it was refused, and apart from the same partitions without."""
    plain = jax.sharding.PartitionSpec("data", None)
    partial = jax.sharding.PartitionSpec("data", None, unreduced={"model"})
    assert terms.parameter_key(partial) != terms.parameter_key(plain)
    unreduced = jax.sharding.PartitionSpec("data", None, unreduced={"model"})
    assert terms.parameter_key(partial) == terms.parameter_key(unreduced)


@dataclasses.dataclass(frozen=True)
class _Tiles:
    """An equation's parameter with a field its constructor leaves unset (`init=False`, never assigned)."""

    rows: int
    held: int = dataclasses.field(init=False)


def test_a_parameter_leaving_a_field_unset_keys_in_process_as_across_processes():
    """A dataclass parameter's key reads a field left unset as unset, in process (a body's whole-body reuse
    key, `terms.body_key`) as across processes (`terms.jaxpr_digest`): one record rule for both
    (`terms._dataclass_param_key`), where the in-process key read the field and raised."""
    closed = jax.make_jaxpr(lambda x: x + 1)(jnp.ones(2))
    (equation,) = closed.jaxpr.eqns

    def body(tiles):
        return closed.replace(jaxpr=closed.jaxpr.replace(eqns=[equation.replace(params={"tiles": tiles})]))

    for keyed in (terms.body_key, lambda made: terms.jaxpr_digest(made)[0]):
        assert keyed(body(_Tiles(4))) == keyed(body(_Tiles(4)))
        assert keyed(body(_Tiles(4))) != keyed(body(_Tiles(8)))


@pytest.mark.parametrize("target_name", ["v5e", "v6e"])
def test_an_fp32_product_on_a_tpu_is_its_matrix_units_bf16_passes(target_name):
    """An fp32 product priced for a TPU is its matrix units' bfloat16 passes (`jax.lax.Precision`'s: one at
    the default precision, three at HIGH, six at HIGHEST), a bf16 product's work that many times, all of it
    work the TPU's rates price (row 7201: counted as CUDA-core operations, which a TPU states no rate of,
    every product of a scan's chunk forms priced at nothing)."""
    tpu = targets.TARGETS[target_name]

    def work(dtype, precision):
        with program.passes(target=target_name):
            made = cost.product_work(1024, 1024, 1024, dtype=dtype, precision=precision, on=setting.target())
        assert not any(kernel_cost.units(made, kernel_cost.rates(tpu, device=True))[1])
        return made.flops

    bf16 = work(jnp.bfloat16, None)
    assert [work(jnp.float32, precision) for precision in ("default", "high", "highest")] == [
        bf16, 3 * bf16, 6 * bf16]


def test_device_memory_is_priced_at_the_parts_measured_stream():
    """A GPU's device-memory bytes are priced at its part's measured stream (`GpuTarget.part`,
    tools/device_facts.py's plateau), whatever bandwidth its memory clock and bus state, which no transfer
    reaches; a part no one measured, at its clocks' (row 3612)."""
    hopper = targets.TARGETS["sm90"]

    def memory_rate(device_kind, clocked):
        target = dataclasses.replace(hopper, device_kind=device_kind, memory_bandwidth=clocked)
        return kernel_cost.rates(target, device=True).device

    (measured,) = {memory_rate("NVIDIA GH200 480GB", clocked) for clocked in (4.0e12, 4.9e12)}
    assert measured is not None and measured < 4.0e12
    # A part no device reports (its kind the test's own), which no row's streams can name: its clocks'.
    assert memory_rate("a Hopper part no one measured", 2.0e12) == 2.0e12


def test_a_products_mode_prices_it():
    """A product of fp32 operands at the default precision (`Precision.DEFAULT`, stated: the suite configures
    the highest) takes the tensor cores' TF32 mode, one of 16-bit operands their 16-bit mode, and one at
    `Precision.HIGHEST` the CUDA cores (`cost.work`): an H100's TF32 rate is half its 16-bit one and its
    CUDA cores' far below both, so the three price apart."""
    def product(precision, dtype, result=jnp.float32):
        def contracted(a, b):
            return jnp.dot(a, b, precision=precision, preferred_element_type=result)

        a, b = (jnp.ones((64, 64), dtype) for _ in range(2))
        region = terms.region(jax.make_jaxpr(contracted)(a, b))
        return written_price(region, cost.fused(setting.target("sm90"))).work

    half, tf32, highest = (product(None, jnp.bfloat16), product(jax.lax.Precision.DEFAULT, jnp.float32),
                           product(jax.lax.Precision.HIGHEST, jnp.float32))
    flops = 2.0 * 64 ** 3
    # The CUDA cores' FFMAs, a multiply an instruction and its add fused into it (`Work.fused_multiply_adds`).
    assert (half.flops, tf32.tf32_flops, highest.operations, highest.fused_multiply_adds) == (
        flops, flops, flops / 2, flops / 2)
    # A dot algorithm by its fields is its preset's: three 16-bit products.
    spelled = jax.lax.DotAlgorithm(jnp.bfloat16, jnp.bfloat16, jnp.float32, num_primitive_operations=3)
    assert product(spelled, jnp.float32) == product(jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3, jnp.float32)
    assert product(spelled, jnp.float32).flops == 3 * flops
    # A preset is priced by what JAX lowers it to, whatever its operands' storage: bf16 products of fp32
    # storage accumulated in bf16 are the 16-bit mode's, where a preset not named `..._F32` was the CUDA
    # cores'.
    narrow = product(jax.lax.DotAlgorithmPreset.BF16_BF16_BF16, jnp.float32, jnp.bfloat16)
    assert (narrow.flops, narrow.operations) == (flops, 0.0)
    # An FP8 dot algorithm's products are the 8-bit mode's, as FP8 operands' are.
    eight = jax.lax.DotAlgorithm(jnp.float8_e4m3fn, jnp.float8_e4m3fn, jnp.float32)
    assert product(eight, jnp.float8_e4m3fn).fp8_flops == flops


def _priced(fn, *shapes, schedule=None):
    """`fn`'s program over fp32 ones of `shapes`, its price (`cost.model`, under XLA's schedule on an H100
    where none is given) and its traced program."""
    traced = jax.make_jaxpr(fn)(*(jnp.ones(shape, jnp.float32) for shape in shapes))
    region = terms.region(traced)
    return written_price(region, schedule or cost.fused(targets.TARGETS["sm90"])), traced
