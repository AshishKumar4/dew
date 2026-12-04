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
from reference_error import assert_as_exact, assert_computes_the_oracle, equations
from test_algebra import cheaper_spliced, rows, two_sums

from dew import algebra
from dew.algebra import cost, fusion, program, terms
from dew.nn import programs
from dew.nn.kernels import generation, options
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
    program.stated(graph, region)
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
    program.graphed(region, graph)
    done = program.saturate(graph, region, (algebra.rules.RULES["linear"],), algebra.SATURATION)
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
        return written_price(region, cost.fused(cost.target("sm90"))).work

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


def test_an_attention_closing_over_a_typed_key_compiles_through_the_pass():
    """A multi-head attention whose logits add a bias drawn from a typed PRNG key the function closes over,
    compiled through Dew's seam: the pass recognizes the attention, its bias's draw inside the candidate
    (`recognize`), its normal form taking the key as the constant it is (`normal_form.canonical`), and the
    program it compiles is on par with the function under `jax.jit` from the function in float64 (check
    1). NumPy reads no typed key's bits, which refused every such program (row 5860)."""
    from reference_error import dew_programs

    key = jax.random.key(5861)

    def attended(q, k, v):
        return keyed_attention(q, k, v, key)

    assert_as_exact(dew_programs(options.program(attended)), attended, attention_draw(5861),
                    "an attention with a captured key's bias", seeds=ATTENTION_KEY_SEEDS)


def test_an_attention_selecting_one_of_two_captured_keys_compiles_through_the_pass():
    """A multi-head attention whose bias draws from one of two typed PRNG keys it closes over, the key chosen
    by its query's sign: the key a selection moves is a value of the attention's candidate, which the pass
    reads as no number (`terms`, its bound and its literals' facts), and the program it compiles is on par
    with the function under `jax.jit` from the function in float64 (check 1, row 5860)."""
    from reference_error import dew_programs

    keys = jax.random.key(5862), jax.random.key(5863)

    def attended(q, k, v):
        return keyed_attention(q, k, v, jax.lax.select(q[0, 0, 0, 0] > 0, *keys))

    assert_as_exact(dew_programs(options.program(attended)), attended, attention_draw(5862),
                    "an attention with a selected key's bias", seeds=ATTENTION_KEY_SEEDS)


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

    def draw(seed):
        return rows(seed, (8, 64))

    assert_as_exact(jax.jit(algebra.rewritten(doubled)), jax.jit(doubled), draw, "two equal deep chains",
                    seeds=16)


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


def test_a_program_the_rules_cannot_rewrite_is_kept_as_traced():
    """A program whose math no rule's left side reads (no sum of two reductions, products or contractions,
    no reduction of a product), in its own body or in a scan's, is left as traced: none of its regions is
    saturated or recorded, and it computes what it traced, so a program of many such bodies pays the pass
    nothing (row 3279's rollout pool paid 20 to 40 ms a region)."""
    def stepped(x):
        return jax.lax.scan(lambda carry, row: (jnp.tanh(carry + row), carry * 2.0), x[0], x)[1]

    x = rows(4, (6, 8))[0]
    with report.refusals():
        before = jax.make_jaxpr(stepped)(x)
        after = jax.make_jaxpr(algebra.rewritten(stepped))(x)
        assert report.rewrites() == ()
    np.testing.assert_array_equal(np.asarray(jax.core.eval_jaxpr(after.jaxpr, after.consts, x)[0]),
                                  np.asarray(jax.core.eval_jaxpr(before.jaxpr, before.consts, x)[0]))


@jax.jit
def _layer(x, w):
    """A jitted layer a model calls at each of its call sites: one body JAX shares across them."""
    return jnp.tanh(x @ w) + x


def test_a_body_shared_by_its_call_sites_stays_shared():
    """A model calling one jitted layer eight times, nothing to rewrite: with the pass on the model compiles
    as many programs as it does with the pass off (`dew.telemetry.compiles`), so a model's layers lower and
    compile once, their kernels too, not once a call site (each rebuilt body made a Qwen3.5-4B training
    step's compile 52 to 487 seconds on an H100)."""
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
    16,384 steps, FS-STEP-SECONDS1's kernel path), so a walk of 10,000 such steps and little work costs
    10,000 times a walk of one, and no walk is free (row 4080)."""
    target = generation.gpu_target(generation_name)
    step = kernel_cost.walked(kernel_cost.Work(flops=1.0, span=1), target)
    assert kernel_cost.walked(kernel_cost.Work(flops=1.0, span=10_000), target) == 10_000 * step > 0


GH200_LATENCIES = {"product": (20.6e-9, 1.156e-9), "barrier": 85.0e-9, "copy": (464.5e-9, 5.17e-12)}
"""A GH200's step latencies as M-FS-19 measured them (FS-4123-LATENCIES2-gh200, clock locked at 1.98 GHz,
two rounds within 0.5%): a waited 64 x N product's fixed seconds and seconds a column, a two-warpgroup
barrier's round trip, a tile copy's from device memory past an L2 eviction, fixed and a byte."""


def test_a_template_walks_chain_is_priced_at_its_parts_measured_latencies():
    """A tile walk's dependent path (`Chain`) waits on its products, its warpgroups' barriers and its cold
    tile copies, each at the part's measured latency (M-FS-19's receipt, `GH200_LATENCIES`, independent of
    the part's own record): a recurrence chunk step waiting on four products of 128 columns and two round
    trips costs their sum, where its span alone priced one reduction (row 4123: a states launch's chunk step
    measured 13 times one), and one waiting on a 32 KiB tile copied cold, waited whole, the copy's fixed
    seconds and its slope's (the review of pricing-5 146aadb571f, row 12371)."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    (fixed, per_column), barrier = GH200_LATENCIES["product"], GH200_LATENCIES["barrier"]
    chain = kernel_cost.Chain(span=1, products=4, columns=4 * 128, barriers=2)
    chained = kernel_cost.walked(kernel_cost.Work(flops=1.0, chains=(chain,)), target)
    spanned = kernel_cost.walked(kernel_cost.Work(flops=1.0, span=1), target)
    # Its span's one reduction at the die's step, none where the GH200's own is unmeasured (row 14183).
    expected = (target.kernel_step_seconds or 0.0) + 4 * fixed + 512 * per_column + 2 * barrier
    assert_computes_the_oracle(np.float64(chained), np.float64(expected), "the chain's seconds", roundings=8)
    assert chained > 4 * spanned
    copied, per_byte = GH200_LATENCIES["copy"]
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
    refused (row 14308: a GH200 forward's 64-key tiles priced 5.64 ms where they ran 1.66); and copies waited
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
    1.5 of a step's 663 ns and a 2-stage ring of the same copy waits on part of it (row 4123)."""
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
    four barrier round trips (463 ns) costs more than one of two reductions (285 ns), where its span alone
    read 143 ns (base review 1e0a501f0 F1)."""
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

import jax
import jax.numpy as jnp
import numpy as np
from egglog import eq, i64, rule, union, var
from jax.core import eval_jaxpr

from dew import algebra
from dew.algebra import rules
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
print(json.dumps({"before": before, "after": computed()}))
"""
"""A process that rewrites a program's window, a branch body of one held program and a program holding an
exponential alone, registers a rule set (one that rewrites an exponential to its argument), and rewrites
them again."""


def written_price(region: terms.Region, schedule) -> cost.Seconds:
    """`region`'s price as written under `schedule` (`cost.model`): the greedy extraction of its e-graph, no
    rule run on it."""
    graph = EGraph()
    bundle, _ = program.graphed(region, graph)
    return graph.extract(bundle, include_cost=True, extractor="greedy-dag",
                         cost_model=cost.model(region, schedule))[1]


def test_a_rule_set_registered_after_a_rewrite_reaches_the_programs_rewritten_after_it():
    """A window's and a body's rewrite are kept by everything their derivation reads, the rule sets the
    registry admits among them: a set registered after a program was rewritten (a user extending the
    algebra in a running process) reaches the next rewrite of a window of its structure and of the same held
    branch body, where a rewrite kept from before it would stand; and a program whose only math the set
    reads is the set's left side (an exponential alone, no sum beside it) is rewritten too: the pass opens
    its windows at each registered rule's own head (`rules.heads`), read from the term its union rewrites
    however the rule spells that term's equality (here the term first, its root second), where a table
    written beside the rules listed no exponential and left such a rule unreachable."""
    done = subprocess.run([sys.executable, "-c", REGISTERED_AFTER], capture_output=True, text=True,
                          check=True, env={**os.environ, "JAX_PLATFORMS": "cpu"})
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert max(found["before"]) < 1e-4
    assert min(found["after"]) > 0.1


@pytest.mark.parametrize("function, exponentials", [
    (jnp.exp, 64 * 64), (jnp.sqrt, 64 * 64), (jax.lax.erf, 0), (jnp.expm1, 0)],
    ids=lambda f: getattr(f, "__name__", None))
def test_a_functions_work_is_the_units_the_kernels_counter_names(function, exponentials):
    """A region's elementwise function is priced on the units the kernels' counter states it issues on
    (`emission.SPECIAL_FUNCTIONS`, `cost.work`): an exp and a square root on the special-function units, an
    erf and an expm1 on the CUDA cores (XLA's polynomial; CUDA's expm1f, FMAs alone), where the algebra's
    own table charged all four as exponentials (base review 05bd9f77b F2)."""
    region = terms.region(jax.make_jaxpr(function)(jnp.ones((64, 64), jnp.float32)))
    price = written_price(region, cost.fused(cost.target("sm90")))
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
    `KeyError` on the effect (an interpreted launch's `OrderedIOEffect`, row 12217; the models review)."""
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
    # one order runs under the other without tracing again (the head review: a tuple's order keyed two
    # contexts, two traces and two rewrites of one body).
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

def _scaled_twice(s, q_pos, k_pos, a, b):
    """A score hook the pass rewrites: two bounded scales of the bounded logits summed (the magnitudes the
    pass's reordering reads), one product of their sum."""
    capped = jnp.tanh(s)
    return capped * jnp.tanh(a) + capped * jnp.tanh(b)


def _mapped_over_rows(program, specs, devices: int = 2):
    """`program` mapped per shard (`jax.shard_map`) over `devices` of this process's devices, its axis
    `data`, its inputs split as `specs` (each a PartitionSpec's axes) and its output along its rows."""
    from jax.sharding import Mesh, PartitionSpec

    mesh = Mesh(np.asarray(jax.devices()[:devices]), ("data",))
    return jax.shard_map(program, mesh=mesh, in_specs=tuple(PartitionSpec(*spec) for spec in specs),
                         out_specs=PartitionSpec("data"))


@pytest.mark.mesh(devices=2)
def test_a_mapped_bodys_sums_take_their_cheaper_form_varying_as_the_values_they_replace():
    """Two sums a manual mesh's body joins (`two_sums`, every input split along their rows): the cheaper
    form, traced over the window's inputs as the body types them (their manual axes among them,
    `fusion.typed`), varies as the values it replaces do, so it is spliced (row 6578's review, F5: traced
    over unsplit types, its values varied over nothing and the output-type gate discarded it), and the
    program computes what it computes (check 1)."""
    mapped = _mapped_over_rows(two_sums, (("data",), ("data",), ("data",)))
    assert cheaper_spliced(mapped, *rows(17, *SHAPES_MARKED))
    assert_as_exact(jax.jit(algebra.rewritten(mapped)), jax.jit(mapped),
                    lambda seed: rows(seed, *SHAPES_MARKED), "a mapped body's joined sums", seeds=8)


def _span_of_a_constant_beside_joined_sums(x, y, a):
    """An Algebra span closing over an array (`cumsum(sin(x * held))`, nothing the rules lower) beside two
    sums the pass joins (`two_sums`): the constant-span witnesses' body."""
    from dew.nn.derivatives import Algebra, marked

    held = np.linspace(0.5, 1.5, x.shape[-1], dtype=np.float32)
    kept = marked(Algebra(), lambda x: jnp.cumsum(jnp.sin(x * held), axis=-1))(x)
    return kept, two_sums(x, y, a)


@pytest.mark.mesh(devices=2)
def test_a_mapped_body_whose_rewrite_holds_a_constant_binds_it_as_an_operand():
    """A manual mesh's body holding an Algebra span that closes over an array (`cumsum(sin(x * held))`,
    nothing the rules lower) beside two sums the pass joins (`two_sums`): the join is spliced and the span,
    its array a constant of its own, is rewritten within its call, so no constant reaches the map's body,
    which JAX's lowering binds none of (row 6578's review, F1: opened, its array was the body's and the
    map's lowering refused it), and the program computes what it computes."""
    from jax.sharding import Mesh, PartitionSpec

    split = PartitionSpec("data")
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",))
    mapped = jax.shard_map(_span_of_a_constant_beside_joined_sums, mesh=mesh, in_specs=(split,) * 3,
                           out_specs=(split, split))
    assert cheaper_spliced(mapped, *rows(18, *SHAPES_MARKED))
    assert_as_exact(jax.jit(algebra.rewritten(mapped)), jax.jit(mapped),
                    lambda seed: rows(seed, *SHAPES_MARKED), "a mapped body's span beside joined sums",
                    seeds=8)


def test_a_checkpoints_body_holding_a_span_of_a_constant_lowers_as_written():
    """A checkpoint (`jax.checkpoint`) whose body holds an Algebra span that closes over an array beside two
    sums the pass joins: the join is spliced and the span, its array a constant of its own, is rewritten
    within its call, so no constant reaches the checkpoint's body, which JAX stages and lowers with none
    (row 6578's review: opened, its array was the body's and the checkpoint's lowering refused it), and the
    program computes what it computes."""
    both = jax.checkpoint(_span_of_a_constant_beside_joined_sums)
    assert cheaper_spliced(both, *rows(20, *SHAPES_MARKED))
    assert_as_exact(jax.jit(algebra.rewritten(both)), jax.jit(both), lambda seed: rows(seed, *SHAPES_MARKED),
                    "a checkpoint's span of a constant beside joined sums", seeds=8)


def test_an_infinite_scale_stays_inside_a_maximum():
    """`max(x * inf)` over `x = [0, 1, ..., 1023]`: `0 * inf` is NaN, so the maximum is NaN; the pass took an
    infinite scale for a positive one and hoisted it out of the maximum, `max(x) * inf`, infinite, its work
    the less (spec alignment, 8992). A scale out of an extremum is a finite positive real's alone."""
    def scaled(x):
        return jnp.max(x * jnp.inf)

    x = jnp.arange(1024, dtype=jnp.float32)
    assert np.isnan(np.asarray(jax.jit(algebra.rewritten(scaled))(x)))


def test_a_window_proves_nothing_of_a_value_its_program_proves_no_number():
    """`sum(tanh(a / b) * c)`, its quotient outside the window a reduction heads (three equations deep):
    `a / b` may be `0 / 0`, so the program proves `tanh` of it no number and bounds nothing it makes; each
    window cut from it holds no bound and no finiteness the program does not (`program._declared`: the
    quotient declared as the program proves it, `terms.Proven`), where the window took its input for a finite
    real and bounded the tanh, its product and its sum, which a reordering reads (spec alignment, 8993)."""
    from jax.extend import core as jcore

    def program_of(a, b, c):
        return jnp.sum(jnp.tanh(a / b) * c)

    closed = jax.make_jaxpr(program_of)(*(jnp.ones(8, jnp.float32) for _ in range(3)))
    whole = terms.region(closed)
    windows = program._windows(closed.jaxpr)
    assert windows
    proven = fusion.proven_ranges(closed.jaxpr)
    for window, _ in windows:
        cut = terms.region(jcore.ClosedJaxpr(window, []), program._declared(window, proven))
        made = [var for equation in window.eqns for var in equation.outvars]
        assert [var for var in made if cut.held.get(var) is not None and whole.held.get(var) is None] == []
        assert [var for var in made if cut.apart[var].finite and not whole.apart[var].finite] == []


def test_statics_given_both_ways_are_each_taken_as_given_as_jit_takes_them():
    """Where both spellings are given, jit takes each as given and infers neither from the other: a count
    static by name alone and passed by position is traced, and a loop over it is refused. The rewritten
    function binds its statics by the same inference (`jax._src.api_util.infer_argnums_and_argnames`), so it
    refuses the same call, where its own union of the two spellings bound the count and ran it; passed by
    name, the rewritten function is on par with the function as written (check 1)."""
    def repeated(scale, x, y, a, n):
        for _ in range(n):
            x = two_sums(x, y, a)[:, None] * x
        return scale * two_sums(x, y, a)

    statics = {"static_argnums": 0, "static_argnames": "n"}
    x, y, a = rows(0, (8, 16), (8, 16), (8, 16))
    for function in (jax.jit(repeated, **statics), algebra.rewritten(repeated, **statics)):
        with pytest.raises(jax.errors.TracerIntegerConversionError):
            function(2.0, x, y, a, 2)
    rewritten = algebra.rewritten(repeated, **statics)
    assert_as_exact(jax.jit(lambda x, y, a: rewritten(2.0, x, y, a, n=2)),
                    jax.jit(lambda x, y, a: repeated(2.0, x, y, a, n=2)),
                    lambda seed: rows(seed, (8, 16), (8, 16), (8, 16)), "statics bound as jit binds them",
                    seeds=16)


def test_a_product_whose_mode_states_no_rounding_is_factored_by_no_rule():
    """A rule that factors a product makes another in its mode, bounded by that mode's rounding
    (`terms.contraction_slack`). A scaled operand's product at the default precision is rewritten; the same
    product under a dot algorithm given by its own types, whose rounding no source states, is left as
    written: nothing bounds the product a rule would make, so none fires, where the guards read only the
    operands' powers and the length and factored it as an ordinary product."""
    x, y, s = rows(1, (64, 32), (32, 16), (64,))

    def scaled(precision):
        return lambda x, y, s: jnp.dot(jnp.tanh(x) * jnp.tanh(s)[:, None], jnp.tanh(y), precision=precision)

    assert cheaper_spliced(scaled(None), x, y, s)
    assert not cheaper_spliced(scaled(jax.lax.DotAlgorithm(np.float32, np.float32, np.float32)), x, y, s)


def test_a_saturation_of_no_growth_or_depth_is_refused():
    """A saturation's limits are each at least one (docs/design/algebra.md 6.6): one of none would stop
    every region before its first iteration and report it saturated."""
    for limits in ({"growth": 0, "depth": 4}, {"growth": 64, "depth": 0}):
        with pytest.raises(ValueError):
            algebra.Saturation(**limits)


def test_two_roots_of_one_shared_product_are_made_once():
    """Two outputs reading products of a shared operand, `a x + a y` and `a y + a x` (`_shared_products`'s
    terms, in either order): the pass prices them together as one factored product, and the program it
    writes makes that product once, the second output the first's value; each traced apart wrote the
    product twice, so the program computed what extraction priced as shared twice (spec alignment, 8995).
    Its values are the written program's on par from float64 (check 1)."""
    def both(a, x, y):
        a, x, y = jnp.tanh(a), jnp.tanh(x), jnp.tanh(y)
        return jnp.dot(a, x) + jnp.dot(a, y), jnp.dot(a, y) + jnp.dot(a, x)

    shapes = ((256, 64), (64, 64), (64, 64))
    written = jax.make_jaxpr(algebra.rewritten(both))(*rows(1, *shapes))
    assert [equation.primitive for equation in equations(written.jaxpr)].count(jax.lax.dot_general_p) == 1
    assert_as_exact(jax.jit(algebra.rewritten(both)), jax.jit(both), lambda seed: rows(seed, *shapes),
                    "two roots of one shared product", seeds=16)


def _marked_kinds(closed) -> list:
    """The kind of every marked call `closed` holds, its bodies' included."""
    from dew.nn.derivatives import marked_call_p

    return [equation.params["kind"] for equation in equations(closed) if equation.primitive is marked_call_p]


def test_an_algebra_span_no_rewrite_crosses_keeps_its_marker():
    """An Algebra span that no rewrite reaches into (`cumsum(sin(x))`, nothing the rules lower) beside two
    sums the pass joins elsewhere in the program: the joined sums are spliced, and the span stays one marked
    call of its kind, as written, where one splice anywhere had opened every span for good (spec alignment,
    8998, §6.10); the program computes what it computes (check 1)."""
    from dew.nn.derivatives import Algebra, marked

    def both(x, y, a):
        kept = marked(Algebra(), lambda x: jnp.cumsum(jnp.sin(x), axis=-1))(x)
        return kept, two_sums(x, y, a)

    assert cheaper_spliced(lambda x, y, a: both(x, y, a)[1], *rows(14, *SHAPES_MARKED))
    assert _marked_kinds(jax.make_jaxpr(algebra.rewritten(both))(*rows(14, *SHAPES_MARKED))) == [Algebra()]
    assert_as_exact(jax.jit(algebra.rewritten(both)), jax.jit(both), lambda seed: rows(seed, *SHAPES_MARKED),
                    "a span no rewrite crosses beside joined sums", seeds=8)


EXACT_ON_UNBOUNDED = """
import json

import jax
import jax.numpy as jnp
import numpy as np
from egglog import eq, i64, rule, union, var

from dew import algebra
from dew.algebra import rules
from dew.algebra.terms import Term


def twice(x):
    return jnp.abs(jnp.abs(x))


x = jnp.asarray(np.random.default_rng(0).standard_normal((5, 38)), jnp.float32)
closed = jax.make_jaxpr(twice)(x)


def magnitudes():
    return sum(equation.primitive.name == "abs" for equation in algebra.rewritten_program(closed).jaxpr.eqns)


before = magnitudes()
value, root, inner, outer = var("value", Term), var("root", Term), var("inner", i64), var("outer", i64)
once = rule(eq(value.unary("abs", inner).unary("abs", outer)).to(root)).then(
    union(root).with_(value.unary("abs", inner)))
family = rules.RuleFamily("a magnitude's magnitude", (once,), (twice, jnp.abs, None))
rules.register(rules.Rules.declared("registered exact", "exact", (family,), "a test's"))
print(json.dumps({"before": before, "after": magnitudes()}))
"""
"""A process that rewrites a program of a magnitude's magnitude over an operand nothing bounds, registers an
exact set that reads it as the magnitude, and rewrites it again."""


def test_a_registered_exact_rule_rewrites_a_window_of_values_nothing_bounds():
    """An exact rule reads no bound, so it fires in a window whose values have none: a registered exact set
    that reads `abs(abs(x))` as `abs(x)` leaves one magnitude of the two over an input the program states no
    range of. The pass left every such window as traced, whatever sets were admitted, because no reordering
    rule could fire in it (`rules.reorderable`)."""
    done = subprocess.run([sys.executable, "-c", EXACT_ON_UNBOUNDED], capture_output=True, text=True,
                          check=True, env={**os.environ, "JAX_PLATFORMS": "cpu"})
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"before": 2, "after": 1}
