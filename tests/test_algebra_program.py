"""The algebra pass where Dew compiles its programs (docs/design/algebra.md §2, §6.7): every outer program and
the resident training step jit their function rewritten, under the switch the gate opens per arm (`passes`);
the bodies of nested programs, scans, loops, conditionals and checkpoints are rewritten in place; products
(`dot_general`) are terms the rules read; and each rewrite is recorded in the one kernel report."""

import dataclasses
import enum
import json
import operator
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rime as _rime
from jax.extend import core as jcore
from reference_error import assert_as_exact, assert_computes_the_oracle
from test_algebra import cheaper_spliced, rows, two_sums

from dew import algebra
from dew._rime import facts as kernel_cost
from dew._rime.algebra import TypedJobBuilder, func_id
from dew.algebra import cost, engine, extract, program, records, setting, stored, terms
from dew.nn import programs
from dew.nn.kernels import generation, options, targets
from dew.nn.kernels.templates import refusals


def test_each_contraction_states_its_own_length():
    """Two products of one parameters' index contracting 2 and 4096 elements each state their own length (row
    3577)."""
    closed = jax.make_jaxpr(lambda b, c, a, x: (jnp.dot(b, c), jnp.dot(a, x)))(
        *rows(1, (8, 2), (2, 16), (8, 4096), (4096, 16)))
    region = terms.region(closed)
    with _rime.RimeNativeSession() as session:
        builder = TypedJobBuilder()
        engine.emit_region(builder, region)
        session.ingest_delta(*builder.take_delta())
        short, long = (term for term, _ in region.shapes if terms.args_of(term, terms.Term.dot) is not None)
        contracted_fn = func_id("contracted_length")
        h_short = builder.handle_of(short)
        h_long = builder.handle_of(long)
        assert h_short is not None and h_long is not None
        assert session.lookup_i64(contracted_fn, [h_short]) == 1
        assert session.lookup_i64(contracted_fn, [h_long]) == 12


def test_a_terms_constructor_read_once_answers_as_egglog_deconstructing_it():
    """Compare the term readers with direct `AlgebraNode` deconstruction on every term in a region,
    under every constructor (row 14214)."""
    closed = jax.make_jaxpr(lambda x, w: (jnp.sum(x * w, -1), jnp.max(x, -1) + 2.0,
                                          (x @ w.T).astype(jnp.bfloat16)))(*rows(1, (4, 8), (4, 8)))
    region = terms.region(closed)
    found = [term for term, _ in region.shapes]
    readings = [term.stepped() for term in found]
    constructors = (*terms.LANGUAGE, terms.Term.leaf, terms.Term.literal, terms.Term.stepped)

    def keys(args):
        return None if args is None else tuple(map(terms.key, args))

    for term in [*found, *readings, 3]:
        asked = {
            constructor: (
                keys(term.args)
                if isinstance(term, terms.Term) and term.op == terms.ref(constructor)
                else None
            )
            for constructor in constructors
        }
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
    """A row scale lifted past a matrix product is priced at the product's extent (row 3581)."""
    closed = jax.make_jaxpr(lambda x, y, s: (x * s[:, None]) @ y)(*rows(1, (64, 32), (32, 16), (64,)))
    # Operands of declared magnitudes, so the lift's products stay under the program's reach (`dominated`).
    region = terms.region(closed, {0: 1.0, 1: 1.0, 2: 1.0})
    with _rime.RimeNativeSession() as session:
        builder = TypedJobBuilder()
        engine.emit_region(builder, region)
        session.ingest_delta(*builder.take_delta())
        report_dict = session.saturate_term(
            ["linear"], region.equations, region.depth,
            growth=algebra.SATURATION.growth, iter_depth=algebra.SATURATION.depth,
        )
        assert report_dict["fired"]["linear"] > 0
        sh_id = builder.bind_value((64, 16))
        ax_id = builder.bind_value(0)
        session.ingest_delta(*builder.take_delta())
        lift_id = session.lookup_i64(func_id("lifted"), [sh_id, ax_id])
        assert lift_id is not None
        scale = terms.Term.leaf(2)
        broadcast = scale.shaped("broadcast_in_dim", lift_id)
        h_bc = builder.bind(broadcast)
        session.ingest_delta(*builder.take_delta())
        session.saturate_term([], 1, 1)
        assert session.lookup_i64_vec(func_id("shape"), [h_bc]) == [64, 16]


def test_a_marked_span_reading_a_parameters_axes_holds_across_tables_that_box_it_alike():
    """A marked span reading the axes a run's table boxes one parameter in (`sharding.declared_axes`, a
    traced fact, `sharding.boxed_at`) is traced once under a table and held under another boxing that
    parameter alike, whatever else the table boxes (a deeper model's: its key leaves the table out), and
    traced again, computing by the new axes, under one boxing it otherwise."""
    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    path, other = ("params", "layers_0", "mlp", "kernel"), ("params", "layers_1", "mlp", "kernel")

    def scaled(x):
        keys = tuple(jax.tree_util.DictKey(name) for name in path)
        return x * (2.0 if sharding.declared_axes(keys, x.ndim) == ("embed", "mlp") else 3.0)

    span = derivatives.marked(Algebra(), scaled)
    x = jnp.ones((4, 8), jnp.float32)

    def run(table) -> tuple[float, object]:
        """The span's value under `table` and the held entry its call took, the one it last read."""
        # Traced afresh at each run, a new function no trace of JAX's holds: the span's held program alone.
        with sharding.boxed(table):
            made = jax.jit(lambda value: span(value))(x)
        return float(made[0, 0]), next(reversed(derivatives._SPANS.held.values()))

    first, made = run({path: ("embed", "mlp")})
    again, taken = run({path: ("embed", "mlp"), other: ("embed", "mlp")})
    assert (first, again, taken is made) == (2.0, 2.0, True)
    otherwise, remade = run({path: ("mlp", "embed")})
    assert (otherwise, remade is made) == (3.0, False)


def test_a_marked_span_no_statement_holds_is_traced_at_each_call_and_counted():
    """A marked span of a function no statement holds (one reading a lock) computes its value, traced at each
    call, each counted where the algebra's records are read (`records.spans`)."""
    import threading

    from dew.algebra import records
    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra

    lock = threading.Lock()

    def scaled(x):
        with lock:
            return x * 2.0

    span = derivatives.marked(Algebra(), scaled)
    with records.scope():
        made = [float(jax.jit(lambda value: span(value))(jnp.ones(3, jnp.float32))[0]) for _ in range(2)]
        assert (made, records.spans()) == ([2.0, 2.0], {"unkeyed": 2})


@jax.custom_vjp
def _cubed(x):
    """A cube under a custom rule: JAX's pullback of it (`jax.vjp`) holds a linearized program whose rule's
    backward is a callable, which no statement states."""
    return x * x * x


_cubed.defvjp(lambda x: (x * x * x, x), lambda x, cotangent: (3.0 * x * x * cotangent,))


def test_a_launchs_pullback_reading_a_saved_vjp_is_keyed_by_its_program():
    """A launch whose forward saves JAX's pullback of a custom rule (`jax.vjp`, as a recurrence's training
    kernels' forward does) and whose stated pullback calls it: each span it binds, its pullback's among them,
    keyed (the saved pullback by its linearized program's identity), none traced unkeyed at each call, its
    gradient the rule's."""
    from dew.algebra import records
    from dew.nn.derivatives import Realization, Statement, bind

    def pulled(pullback, operands, cotangent, live):
        del operands
        return (pullback(cotangent)[0],) if live else ()

    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=lambda x: x * x * x)
    launched = bind(statement, Realization(_cubed, launch=True, forward=lambda x: jax.vjp(_cubed, x),
                                           pulled=pulled))
    x = jnp.asarray([0.5, -1.0, 2.0], jnp.float32)
    with records.scope():
        # Each a new function, traced afresh: the spans' keys alone may share their programs.
        grads = [np.asarray(jax.jit(jax.grad(lambda x: launched(x).sum()))(x)) for _ in range(2)]
        assert records.spans() == {}, records.spans()
    for grad in grads:
        np.testing.assert_array_equal(grad, np.asarray(3.0 * x * x))


def test_a_marked_span_reading_a_manual_axis_is_held_for_its_next_call():
    """A marked span reading its index along a manual mesh axis (`jax.lax.axis_index`, its program's named
    axis effect, as an expert layer's spans in a manual region read theirs) is held for its next call under
    that mesh, computing by the index, never traced afresh at each call (`records.spans`)."""
    from jax.sharding import PartitionSpec as P

    from dew.algebra import records
    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra

    def indexed(x):
        return x + jax.lax.axis_index("expert").astype(x.dtype)

    span = derivatives.marked(Algebra(), indexed)
    mesh = jax.make_mesh((1,), ("expert",), axis_types=(jax.sharding.AxisType.Auto,))

    def run() -> list[float]:
        """The span's values, its caller traced afresh at each run (a new function)."""
        mapped = jax.shard_map(lambda value: span(value), mesh=mesh, in_specs=P("expert"),
                               out_specs=P("expert"))
        return np.asarray(jax.jit(mapped)(jnp.full((4,), 2.0, jnp.float32))).tolist()

    before = set(derivatives._SPANS.held)
    with records.scope():
        assert (run(), run()) == ([2.0] * 4, [2.0] * 4)
        assert records.spans() == {}, records.spans()
    held = [derivatives._SPANS.held[key][0] for key in set(derivatives._SPANS.held) - before]
    assert held and all(entry is not None for entry in held), held


def test_a_marked_span_traced_in_one_weighing_is_held_in_the_next_and_collects_into_each():
    """A marked span holding a product (`gemm.gemm`, an H100's launch interpreted) whose epilogue closes over
    a scalar the span makes, traced while a weighing collects the calls its trace selects
    (`grouped_matmul.weighed_facts`, as the fusion pass weighs each region it prices, each its own
    collection), is held for the next weighing, its caller traced afresh (its key states that one collects,
    never which: `_cache.collecting`), and collects into each weighing that takes it the calls it selected
    as data alone (`grouped_matmul.Weighed`: each launch, its derived tile and its tokens' dtype; no binding,
    hook or closure of the trace that made it), alike in both; traced again where none collects."""
    import contextlib

    from jax.core import Tracer

    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra
    from dew.nn.kernels import gemm, generation, grouped_matmul
    from dew.nn.kernels.templates.hooks import Hook

    def spanned(x, w):
        # A scalar of the span's own trace, no constant of the span's, closed over by the epilogue.
        scale = jnp.sum(x.astype(jnp.float32))
        return gemm.gemm(x, w, out_dtype=jnp.float32, interpret_on_cpu=True,
                         epilogue=Hook(lambda tile: tile * scale))

    span = derivatives.marked(Algebra(), spanned)
    operands = (jnp.ones((128, 64), jnp.bfloat16), jnp.ones((64, 128), jnp.bfloat16))

    def run(*, weighing: bool) -> list:
        """What the weighing around the span collected, its caller traced afresh."""
        with grouped_matmul.weighed_facts() if weighing else contextlib.nullcontext([]) as found:
            jax.jit(lambda x, w: span(x, w)).trace(*operands)
            return list(found)

    with generation.assumed("sm90", interpreted=True):
        before = set(derivatives._SPANS.held)
        first = run(weighing=True)
        traced = set(derivatives._SPANS.held)
        second = run(weighing=True)
        held = set(derivatives._SPANS.held)
        unweighed = run(weighing=False)
    assert first and first == second, (first, second)
    assert all(isinstance(each, grouped_matmul.Weighed) for each in first), first
    assert not [leaf for leaf in jax.tree.leaves(first + second)
                if callable(leaf) or isinstance(leaf, (Tracer, jax.Array))]
    assert traced > before and held == traced and set(derivatives._SPANS.held) > held
    assert unweighed == []


@pytest.mark.parametrize("copied", [False, True], ids=["under its caller's table", "under its copy"])
def test_a_marked_span_binding_its_own_table_holds_on_the_table_it_was_called_under(copied):
    """A marked span reading a parameter's axes under its caller's table, or under a copy of it it binds
    (`sharding.boxed(sharding.current_boxes())`), and again within two tables of its own (`sharding.boxed`
    within it) holds on its caller's table, never on its own blocks' answers, the deepest one's table read
    whole among them: called under a table boxing the parameter as its blocks do, it is traced again and
    computes by its caller's axes."""
    import contextlib

    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    path = ("params", "layers_0", "mlp", "kernel")

    def scaled(x):
        keys = tuple(jax.tree_util.DictKey(name) for name in path)
        with sharding.boxed(sharding.current_boxes()) if copied else contextlib.nullcontext():
            outer = sharding.declared_axes(keys, x.ndim)
            with sharding.boxed({path: ("mlp", "embed")}), sharding.boxed({path: ("mlp", "embed")}):
                inner = sharding.declared_axes(keys, x.ndim)
        return x * (2.0 if outer == ("embed", "mlp") else 3.0) * (5.0 if inner == ("mlp", "embed") else 7.0)

    span = derivatives.marked(Algebra(), scaled)
    x = jnp.ones((4, 8), jnp.float32)

    def run(table) -> float:
        # Traced afresh at each run, a new function no trace of JAX's holds: the span's held program alone.
        with sharding.boxed(table):
            return float(jax.jit(lambda value: span(value))(x)[0, 0])

    assert (run({path: ("embed", "mlp")}), run({path: ("mlp", "embed")})) == (10.0, 15.0)


def test_a_program_the_pass_rewrites_is_traced_once_at_the_compile_point():
    """The compile point lowers the rewritten program itself, never traced again (row 6977)."""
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
"""Both infinities, signed zeros, values between, on and past bounds of 0 and 1, and a subnormal."""


def _clamp_edges() -> jax.Array:
    """`CLAMP_EDGES` over a 64 by 128 program, a NaN in its first row alone."""
    edges = np.resize(CLAMP_EDGES, (64, 128))
    edges[0, 0] = np.nan
    return jnp.asarray(edges)


def _clamp_draw(seed: int) -> tuple[jax.Array, ...]:
    """A clamp's finite edges and bounds beside drawn values, and the two products' operands."""
    rng = np.random.default_rng(seed)
    finite = CLAMP_EDGES[np.isfinite(CLAMP_EDGES)]
    x = rng.choice(np.concatenate([finite, [0.5, -0.5], rng.standard_normal(16)]), (64, 128))
    return (jnp.asarray(x, jnp.float32), *rows(seed, (64, 128), (64, 128)))


@pytest.mark.parametrize("bounds", ["scalar", "crossed", "array", "of an unbounded operand"])
def test_a_rewritten_clamps_derivative_is_zero_at_its_bounds_and_its_program_on_par(bounds):
    """A clamp emitted as itself (`Term.clamp`), joined into two products, for scalar, crossed, array and
    unbounded-operand bounds: its derivative is zero wherever the written one is, NaN where it is (row 7286),
    and the rewritten program and gradient hold check 1."""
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
    """Clamp reads its operand once and pays for a min and a max per element (row 7286)."""
    def priced(fn):
        region = terms.region(jax.make_jaxpr(fn)(jnp.ones((64, 128), jnp.float32)))
        return written_price(region, cost.fused(setting.target("sm90"))).work

    plain = priced(jnp.tanh)
    clamped = priced(lambda x: jax.lax.clamp(np.float32(-0.5), jnp.tanh(x), np.float32(0.5)))
    assert (clamped.operations - plain.operations, clamped.device_bytes) == (2 * 64 * 128, plain.device_bytes)


def test_a_program_closing_over_a_typed_key_compiles_through_the_pass():
    """A function closing over a typed PRNG key compiles through `dew.jit`, drawing bit for bit as `jax.jit`
    (row 5860)."""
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


@pytest.mark.parametrize("bias", list(CAPTURED_KEYS))
def test_an_attention_whose_bias_draws_from_a_captured_key_compiles_through_the_pass(bias):
    """An attention whose bias draws from a captured typed key is recognized, its key a constant of the
    candidate, and holds check 1 (row 5860)."""
    from reference_error import dew_programs

    salt, chosen = CAPTURED_KEYS[bias]
    keys = jax.random.key(salt), jax.random.key(salt + 1)

    def attended(q, k, v):
        return keyed_attention(q, k, v, chosen(keys, q))

    assert_as_exact(dew_programs(options.program(attended)), attended, attention_draw(salt),
                    f"an attention with {bias} bias", seeds=ATTENTION_KEY_SEEDS)


def test_every_outer_program_is_rewritten_unless_its_arm_turns_the_pass_off():
    """An outer program traces its function rewritten; under `passes(on=False)` unrewritten, a held program
    retracing as the switch and the target change."""
    x, y, a = rows(2, (8, 64), (8, 64), (8, 64))
    program = options.program(two_sums)

    def spliced() -> bool:
        with refusals.scope():
            program.trace(x, y, a)
            return any(made.spliced for made in records.rewrites())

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
    """Each rewrite is recorded in the kernel report once its splice lands (row 3582)."""
    def joined(x, y, a):
        return two_sums(x, y, a)

    x, y, a = rows(3, (8, 64), (8, 64), (8, 64))
    with refusals.scope():
        options.program(joined).compiled(x, y, a)
        [made] = records.rewrites()
    assert made.fired.get("joined", 0) > 0
    assert made.after < made.before
    assert made.seconds > 0
    assert made.spliced == 1


def test_a_pass_without_a_rule_set_leaves_its_rewrites_untaken():
    """An omitted set contributes no rewrite. A dev-time set, a defining set and an
    unregistered name are refused."""
    from dew.algebra.program import passes

    def joined(x, y, a):
        return two_sums(x, y, a)

    x, y, a = rows(3, (8, 64), (8, 64), (8, 64))
    with refusals.scope(), passes(without=("linear",)):
        options.program(joined).compiled(x, y, a)
        [made] = records.rewrites()
    assert "linear" not in made.admitted and "linear" not in made.fired and made.fired.get("joined", 0) > 0
    with refusals.scope(), passes(without=("linear", "joined", "summed")):
        computed = options.program(joined).compiled(x, y, a)(x, y, a)
        assert not records.rewrites()
    with passes(on=False):
        traced = options.program(joined).compiled(x, y, a)(x, y, a)
    np.testing.assert_array_equal(np.asarray(computed), np.asarray(traced))
    with passes(without=("carried",)):
        pass
    for unnamed in ("stable", "decoupled", "lineal"):
        with pytest.raises(ValueError), passes(without=(unnamed,)):
            pass


def test_a_programs_whole_pass_is_recorded_by_either_entry():
    """Both entries record the full pass time, including derivation (row 5339)."""
    x, y, a = rows(3, (8, 64), (8, 64), (8, 64))
    for run in (lambda: options.program(lambda x, y, a: two_sums(x, y, a)).compiled(x, y, a),
                lambda: algebra.rewritten(two_sums)(x, y, a)):
        # Each entry's own derivation, not the other's rewrite of its twin body reused.
        program._STRUCTURAL_CLOSED.clear()
        with refusals.scope():
            run()
            passes, [made] = records.passes(), records.rewrites()
        assert passes
        assert sum(passes) >= made.seconds > 0


def two_products_summed(a, x, y):
    """`sum(a * x) + sum(a * y)` over the last axis, unbounded."""
    return jnp.sum(a * x, axis=-1) + jnp.sum(a * y, axis=-1)


def test_a_deep_computation_traced_twice_is_on_par_with_the_function():
    """Rewriting two deep chains with repeated uses must preserve their numerical result."""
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
    """A window no rule may fire in builds no terms and is recorded unpriced (row 5340)."""
    a, x, y = rows(5, (8, 64), (8, 64), (8, 64))
    with refusals.scope():
        algebra.rewritten(two_products_summed)(a, x, y)
        [left] = records.rewrites()
        algebra.rewritten(two_sums)(x, y, a)
        fired = records.rewrites()[-1]
    assert (left.before, left.after, left.iterations, left.spliced) == (None, None, 0, 0)
    assert fired.after < fired.before


def test_a_program_the_rules_cannot_rewrite_is_kept_as_traced(tmp_path, monkeypatch):
    """A program no rule's left side reads, in its body or a scan's, is kept as traced, unrecorded (row 3279),
    and each body it leaves is kept in the derivation store for a process holding none of its closings
    wherever it keeps its other records (each test's own in the suite), its write a stored `miss` (in the
    process's whole count too, past the scope) and its read a `hit`."""
    from jax.extend.core import Primitive

    monkeypatch.setenv("DEW_DERIVED_DIR", str(tmp_path))
    x = rows(4, (6, 8))[0]
    # No twin's rewrite held from an earlier program: each body walked here, kept in this store.
    program._STRUCTURAL_CLOSED.clear()
    total = records.stored(process=True).get("miss", 0)
    with refusals.scope():
        before = jax.make_jaxpr(_scanned)(x)
        after = jax.make_jaxpr(algebra.rewritten(_scanned, kernels=True))(x)
        assert records.rewrites() == ()
        wrote = records.stored().get("miss", 0)
    # The scope's writes stay in the process's whole count after the scope drops its own.
    assert records.stored(process=True).get("miss", 0) - total == wrote
    np.testing.assert_array_equal(np.asarray(jax.core.eval_jaxpr(after.jaxpr, after.consts, x)[0]),
                                  np.asarray(jax.core.eval_jaxpr(before.jaxpr, before.consts, x)[0]))
    kept = len(os.listdir(tmp_path / stored.AS_WRITTEN))
    program._STRUCTURAL_CLOSED.clear()
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "elsewhere"))
    counted = dict(records.stored())
    jax.make_jaxpr(algebra.rewritten(lambda x: _scanned(x, lambda c, r: (jnp.tanh(c + r), c * 2.0)),
                                     kernels=True))(x)
    reread = list(program._STRUCTURAL_CLOSED.values())
    hits = records.stored().get("hit", 0) - counted.get("hit", 0)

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
    assert kept >= 1 and len(read) == kept == hits and wrote >= kept, (kept, len(read), wrote, hits)


def test_like_bodies_reading_and_writing_refs_key_alike():
    """Two traces of one body that reads and writes a ref of its own, whose effects name each trace's own
    variable, key alike, the whole-body reuse key and the portable digest a stored derivation is named by."""
    def traced():
        def accumulated(x):
            ref = jax.new_ref(jnp.zeros_like(x))
            ref[...] += x
            ref[...] += jnp.tanh(ref[...])
            return ref[...]
        return jax.make_jaxpr(accumulated)(jnp.ones((4, 8)))

    first, second = traced(), traced()
    assert any(equation.effects for equation in first.eqns), first
    assert terms.body_key(first) == terms.body_key(second) is not None
    (digest, opaques), (other, other_opaques) = terms.jaxpr_digest(first), terms.jaxpr_digest(second)
    assert (digest, opaques) == (other, other_opaques)


def _protected_span(x):
    """Dew's logistic in a checkpoint: a protected span stating its statement (`derivative_kinds.Protected`),
    its kind compared as a step's trace compares it, its key then held on it."""
    from dew.nn.activations import logistic

    return jax.checkpoint(lambda y: logistic(y) * 2.0)(x) + x


def _fused_norm(x):
    """Two layers, each a checkpoint of its own over a fused RMS norm's launch on an H100
    (`norm_swiglu._Stored`, its statement, holding the closure of its portable arithmetic
    `norms.stream_rms_normalized` makes at each call)."""
    from dew.nn import norms

    def layer(y):
        with generation.assumed("sm90"):
            return norms.rms_normalized(y.astype(jnp.bfloat16), jnp.ones((8,), jnp.float32), 1e-6,
                                        jnp.bfloat16, scale_offset=False, scale_after_cast=False,
                                        fp32_statistics=True, implementation="pallas")

    return jax.checkpoint(lambda y: layer(y))(x) + jax.checkpoint(lambda y: layer(y))(x * 2.0)


class _Laid(enum.Enum):
    """A layout family as Mosaic GPU's `Layout` is one: each member called states a parametrized layout."""

    TILED = "tiled"

    def __call__(self, *dims: int) -> tuple:
        return self, dims


_laid_p = jcore.Primitive("laid")
_laid_p.def_abstract_eval(lambda x, *, layout: x)


BODIES = {
    "protected span": _protected_span,
    "host constant": lambda x: x + np.arange(8, dtype=np.float32),
    "custom jvp": lambda x: jax.nn.relu(x) * 2.0,
    "fused norm": _fused_norm,
    "hi primitive": lambda x: jnp.searchsorted(jnp.sort(x[0]), x[1]),
    "layout family": lambda x: _laid_p.bind(x, layout=_Laid.TILED) * 2.0,
}


@pytest.mark.parametrize("body", list(BODIES))
def test_like_bodies_key_alike_across_traces(body):
    """Two traces of one body key alike, where the pass lowers its rewrite (`fusion.LOWERED_AS_REWRITTEN`,
    every program a compile point rewrites): a span's kind by the equality it states, a constant the trace
    captured by its value (one of another value keys apart), a custom JVP's rule as unread (a thunk JAX
    makes afresh at each trace, which no transformation past the rewrite reads), a fused norm's statement
    by its portable closure's code and cells (two layers' alike in one trace too), a HiJAX primitive by its
    types and parameters, a layout family's member by its name (callable, as Mosaic GPU's `Layout` is, a
    kernel's `layout_cast` reads it). None refused for a key it holds, an identity, a constant or a thunk:
    each later trace of a step's bodies rewrote them afresh."""
    from dew.algebra import fusion
    from dew.nn.derivative_kinds import marked_call_p

    function = BODIES[body]
    x = jnp.linspace(-1.0, 1.0, 32, dtype=jnp.float32).reshape(4, 8)
    token = fusion.LOWERED_AS_REWRITTEN.set(True)
    try:
        first, second = jax.make_jaxpr(function)(x), jax.make_jaxpr(function)(x)
        assert terms.body_key(first) == terms.body_key(second) is not None
        if body == "fused norm":
            layers = [inner for each in first.eqns for inner in jcore.jaxprs_in_params(each.params)
                      if any(made.primitive is marked_call_p for made in programs.equations(inner))]
            assert len(layers) == 2 and terms.body_key(layers[0]) == terms.body_key(layers[1]) is not None
        if body == "host constant":
            assert first.consts, first
            other = jax.make_jaxpr(lambda x: x + np.arange(1, 9, dtype=np.float32))(x)
            assert terms.body_key(other) not in (None, terms.body_key(first))
            # Row 18801: `same_closed_program` uses DAG-memoized nested capture keys without a second walk,
            # matching host bits (distinguishing signed zero) and comparing live device arrays by identity.
            nested_pos = jax.make_jaxpr(
                lambda y: jax.jit(lambda z: z + np.zeros((4, 8), np.float32))(y))(x)
            nested_pos2 = jax.make_jaxpr(
                lambda y: jax.jit(lambda z: z + np.zeros((4, 8), np.float32))(y))(x)
            nested_neg = jax.make_jaxpr(
                lambda y: jax.jit(lambda z: z + np.full((4, 8), -0.0, np.float32))(y))(x)
            assert terms.same_closed_program(nested_pos, nested_pos2)
            assert not terms.same_closed_program(nested_pos, nested_neg)
            live_a, live_b = jnp.zeros((4, 8), jnp.float32), jnp.zeros((4, 8), jnp.float32)
            dev_a1 = jax.make_jaxpr(lambda y: jax.jit(lambda z: z + live_a)(y))(x)
            dev_a2 = jax.make_jaxpr(lambda y: jax.jit(lambda z: z + live_a)(y))(x)
            dev_b = jax.make_jaxpr(lambda y: jax.jit(lambda z: z + live_b)(y))(x)
            assert terms.same_closed_program(dev_a1, dev_a2)
            assert not terms.same_closed_program(dev_a1, dev_b)
    finally:
        fusion.LOWERED_AS_REWRITTEN.reset(token)


def test_a_rewritten_programs_alike_jitted_bodies_are_one_object_however_many_traces_made_them():
    """A compile point's rewritten program (`program.rewritten_program`) holding two jitted bodies alike
    (one name, one structure, `terms.body_key`) and of one provenance (`terms.provenance_key`) traced apart
    holds one object for both, which JAX lowers once: a rewrite held across traces holds the bodies of the
    trace it was made in beside a later trace's own, and lowered twice they made a later phase's step
    compiled ahead another program than the run that prepared it beside its first step took. A body alike
    but of another provenance (written elsewhere: its own source information, row 13020), or alike but for a
    literal's value, stays its own."""
    x, y, a = rows(7316, (8, 64), (8, 64), (8, 64))

    def doubled(scale):
        return jax.jit(lambda value: value * scale)

    elsewhere = jax.jit(lambda value: value * 2.0)

    def step(x, y, a):
        # Each `doubled` a lambda of its own, traced apart from one place: two objects of one structure and
        # provenance; a third written elsewhere, a fourth of another literal.
        alike = [doubled(2.0)(value).sum() for value in (x, y)]
        return two_sums(x, y, a) + alike[0] + alike[1] + elsewhere(x).sum() + doubled(3.0)(x).sum()

    def calls(closed):
        return [equation.params["jaxpr"] for equation in closed.jaxpr.eqns
                if equation.primitive is jcore.primitives.jit_p and equation.params["name"] == "<lambda>"]

    closed = jax.make_jaxpr(step)(x, y, a)
    assert len({id(body) for body in calls(closed)}) == 4
    made = program.rewritten_program(closed)
    assert made is not closed
    held = calls(made)
    assert len(held) == 4 and held[0] is held[1], held
    assert len({id(body) for body in held}) == 3, held


def _scoped(scope: str):
    """Two exact counts summed (`two_sums`, which the rules rewrite) in a jitted body named alike at every
    scope, within a name scope of its own inside it and `scope` around its call."""
    def body(x, y, a):
        with jax.named_scope(f"inner_{scope}"):
            return two_sums(x, y, a)

    inner = jax.jit(body)

    def outer(x, y, a):
        with jax.named_scope(scope):
            return inner(x, y, a) * 2.0

    return outer


def test_a_twin_body_of_another_provenance_takes_the_rewrite_with_its_own_provenance():
    """A body traced apart from a first of its structure (`terms.body_key` alike) at another provenance (its
    name scopes, its nested body's, its tracebacks) takes the first's rewrite, never rewritten again (its
    program's values the first rewrite's own), with its own provenance at every depth (row 13020): each
    equation kept or made of one names its own scopes, none the first's, each kept equation holding its own
    traceback; and it computes as traced. The first's rewrite made again (a fact its making read answering
    otherwise, `_cache.holding`), the twin takes that one: no stamp of the rewrite it replaced."""
    from jax._src import source_info_util
    from jax.extend.core import jaxpr_as_fun

    def rewritten(closed):
        return program._closed(closed, accurate=False, saturation=engine.SATURATION, kernels=False)

    def values(closed):
        # Each value its jitted body's equations make, which the rules rewrite.
        return [var for equation in closed.jaxpr.eqns[0].params["jaxpr"].eqns for var in equation.outvars]

    def same(mine, theirs):
        return len(mine) == len(theirs) and all(map(operator.is_, mine, theirs))

    x, y, a = rows(13020, (8, 64), (8, 64), (8, 64))
    left, right = jax.make_jaxpr(_scoped("left"))(x, y, a), jax.make_jaxpr(_scoped("right"))(x, y, a)
    assert terms.body_key(left) == terms.body_key(right) is not None
    assert terms.provenance_key(left) != terms.provenance_key(right)
    program._STRUCTURAL_CLOSED.clear()
    with refusals.scope():
        first = rewritten(left)
        derived = dict(records.stored())
        twin = rewritten(right)
        read = dict(records.stored())
    assert read == derived, (derived, read)
    assert twin is not right and same(values(twin), values(first))
    named = [str(equation.source_info.name_stack) for equation in programs.equations(twin.jaxpr)]
    assert any("inner_right" in name for name in named) and not any("left" in name for name in named), named
    own = {id(equation.source_info.traceback) for equation in programs.equations(right.jaxpr)}
    held = {id(equation.source_info.traceback) for equation in programs.equations(twin.jaxpr)}
    assert held & own and not held & {id(equation.source_info.traceback)
                                      for equation in programs.equations(left.jaxpr)}
    kept = [equation for equation in programs.equations(twin.jaxpr)
            if id(equation.source_info.traceback) in own]
    assert all(source_info_util.user_frame(equation.source_info.traceback) is not None for equation in kept)
    np.testing.assert_array_equal(np.asarray(jaxpr_as_fun(twin)(x, y, a)[0]),
                                  np.asarray(jaxpr_as_fun(right)(x, y, a)[0]))
    firsts = {terms.provenance_key(body) for body in (left, left.jaxpr.eqns[0].params["jaxpr"])}
    for place in [key for key, (body, _) in program._STRUCTURAL_CLOSED.items() if body.provenance in firsts]:
        del program._STRUCTURAL_CLOSED[place]
    program._REWRITTEN.clear()
    again, retwin = rewritten(left), rewritten(right)
    assert again is not first and retwin is not twin and same(values(retwin), values(again))


def _normed_layer(scope: str):
    """A layer jitted alone (one body every call of it shares, JAX's trace cache), its rows' fused norm launch
    (`norms.rms_normalized`'s kernel) projected within `scope`: a launch the pass opens into its meaning
    where the projection's prologue takes its normalization (`fusion._opened`)."""
    from dew.nn.norms import rms_normalized

    def layer(x, w):
        with jax.named_scope(scope):
            return rms_normalized(x, w[:, 0], 1e-6, x.dtype, scale_offset=False, scale_after_cast=False,
                                  fp32_statistics=True, implementation="pallas") @ w

    return jax.jit(layer)


def test_a_twins_calls_of_one_body_take_each_its_own_calls_provenance():
    """A step calling one jitted layer twice (one body both calls share), its fused norm launch opened into
    its projection's prologue (`fusion._opened`, `records.derived_source`), and its twin calling two layers
    traced apart in scopes of their own, each through its compile point (`dew.jit`): the twin takes the
    step's rewrite (`program._Stamps`), each call's body its own call's, its opened equations named in its
    own layer's scope, none in the other's or the step's, and its equations holding its own trace's
    tracebacks, none of the other call's trace or the step's."""
    import dew

    shared, apart = _normed_layer("proj"), (_normed_layer("gate"), _normed_layer("up"))
    x, w = jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 512), jnp.bfloat16)

    def bodies(closed):
        return [each.params["jaxpr"] for each in closed.eqns if "jaxpr" in each.params]

    def scopes(body):
        return {str(each.source_info.name_stack) for each in body.eqns} - {""}

    def tracebacks(body):
        return {id(each.source_info.traceback) for each in body.eqns}

    def step(x, w, v):
        return shared(x, w) + shared(x, v)

    def twin(x, w, v):
        return apart[0](x, w) + apart[1](x, v)

    program._STRUCTURAL_CLOSED.clear()
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        (once, twice), written = bodies(jax.make_jaxpr(step)(x, w, w)), bodies(jax.make_jaxpr(twin)(x, w, w))
        first = dew.jit(step).trace(x, w, w).jaxpr
        stamped = dew.jit(twin).trace(x, w, w).jaxpr
    made, calls = bodies(first), bodies(stamped)
    assert once is twice
    assert [scopes(body) for body in made] == [{"proj"}, {"proj"}], made
    assert all(map(operator.is_, stamped.jaxpr.outvars, first.jaxpr.outvars))
    for body, own, other, name in zip(calls, written, written[::-1], ("gate", "up"), strict=True):
        assert scopes(body) == {name}, scopes(body)
        assert tracebacks(body) & tracebacks(own)
        assert not tracebacks(body) & (tracebacks(other) | tracebacks(once))


def test_a_twins_branches_of_one_body_take_each_its_own_branchs_provenance():
    """A step choosing between two branches that call one jitted layer (one branch body both slots of its
    `cond` hold, JAX's branch trace cache), its fused norm launch opened into its projection's prologue, and
    its twin choosing between two layers traced apart, each through its compile point (`dew.jit`): each
    branch slot of the twin takes its own branch's provenance (`program._Stamps._bodies`, slot for slot), its
    call's equations named in its own layer's scope."""
    import dew

    shared, apart = _normed_layer("proj"), (_normed_layer("gate"), _normed_layer("up"))
    x, w = jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 512), jnp.bfloat16)
    chosen = jax.ShapeDtypeStruct((), jnp.bool_)

    def branches(closed):
        (choice,) = [each for each in closed.eqns if "branches" in each.params]
        return choice.params["branches"]

    def scopes(branch):
        (call,) = [each for each in branch.eqns if "jaxpr" in each.params]
        return {str(each.source_info.name_stack) for each in call.params["jaxpr"].eqns} - {""}

    def step(chosen, x, w):
        return jax.lax.cond(chosen, shared, shared, x, w)

    def twin(chosen, x, w):
        return jax.lax.cond(chosen, *apart, x, w)

    program._STRUCTURAL_CLOSED.clear()
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        traced = branches(jax.make_jaxpr(step)(chosen, x, w))
        written = [scopes(branch) for branch in branches(jax.make_jaxpr(twin)(chosen, x, w))]
        first = dew.jit(step).trace(chosen, x, w).jaxpr
        stamped = dew.jit(twin).trace(chosen, x, w).jaxpr
    assert traced[0] is traced[1]
    assert sorted(map(sorted, written)) == [["gate"], ["up"]], written
    assert [scopes(branch) for branch in branches(first)] == [{"proj"}, {"proj"}]
    assert [scopes(branch) for branch in branches(stamped)] == written


def _projected_layer(scope: str):
    """A layer jitted alone, its product's epilogue (a tanh narrowed to the rows' dtype) the template's
    within `scope`: a body the pass rewrites, every call of it sharing one rewrite."""
    def layer(x, w):
        with jax.named_scope(scope):
            return jnp.tanh(jnp.dot(x, w, preferred_element_type=jnp.float32)).astype(x.dtype)

    return jax.jit(layer)


def test_a_twins_calls_of_one_twin_body_hold_one_stamped_body():
    """A step calling one jitted layer twice, its product's epilogue fused (one rewrite both calls share),
    and its twin calling another layer twice, traced apart in a scope of its own, each through its compile
    point (`dew.jit`): the twin's two calls hold one stamped body (`program._Stamps.stamped`), which JAX
    lowers once: the step's rewrite stamped, neither the step's own object nor the body as the twin wrote
    it."""
    import dew

    proj, gate = _projected_layer("proj"), _projected_layer("gate")
    x, w = jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 512), jnp.bfloat16)

    def bodies(closed):
        return [each.params["jaxpr"] for each in closed.eqns if "jaxpr" in each.params]

    def twin(x, w, v):
        return gate(x, w) + gate(x, v)

    program._STRUCTURAL_CLOSED.clear()
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        (written, _) = bodies(jax.make_jaxpr(twin)(x, w, w))
        first = dew.jit(lambda x, w, v: proj(x, w) + proj(x, v)).trace(x, w, w).jaxpr
        stamped = dew.jit(twin).trace(x, w, w).jaxpr
    (made, again), (once, twice) = bodies(first), bodies(stamped)
    assert made is again
    assert once is twice and once is not written and once is not made


def test_a_twins_stamping_walks_a_shared_nested_body_once_however_many_calls_hold_it():
    """A step calling, at `n` sites, a jitted block that calls a jitted layer twice, and its twin likewise in
    a scope of its own: the twin's stamp of the step (`program._Stamps`) walks the block's occurrences and the
    layer's once each, one walker a body and twin pair (`walkers`, its construction's), as many at eight sites
    as at two."""
    x, w = jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 512), jnp.bfloat16)

    def stepped(scope: str, sites: int):
        layer = _projected_layer(scope)
        block = jax.jit(lambda x, w: layer(x, w) + layer(x, w))
        return jax.make_jaxpr(lambda x, w: sum(block(x, w) for _ in range(sites)))(x, w).jaxpr

    walked = []
    for sites in (2, 8):
        walkers = {}
        program._Stamps(program._Provenance.of(stepped("proj", sites)), {}, stepped("gate", sites), {},
                        walkers=walkers)
        walked.append(len(walkers))
    assert walked == [2, 2], walked


@jax.jit
def _layer(x, w):
    """A jitted layer a model calls at each of its call sites: one body JAX shares across them."""
    return jnp.tanh(x @ w) + x


def test_a_programs_range_proofs_read_for_some_values_are_its_whole_walks_for_them():
    """The range proofs a program's windows read are the whole walk's for those values."""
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
    """A jitted layer called eight times compiles as many programs with the pass on as off."""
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
    """The rewrites the pass records as `fn` traces over `operands_` (`records.rewrites`)."""
    with refusals.scope():
        jax.make_jaxpr(algebra.rewritten(fn))(*operands_)
        return records.rewrites()


def test_a_window_of_one_structure_is_derived_once_across_the_programs_a_process_compiles():
    """Two programs whose windows share one structure take one derivation (row 3764) and hold check 1."""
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
    """A tile walk's span is priced at its GPU's in-kernel step, so no walk is free (row 4080)."""
    target = generation.gpu_target(generation_name)
    step = kernel_cost.walked(kernel_cost.Work(flops=1.0, span=1), target)
    assert kernel_cost.walked(kernel_cost.Work(flops=1.0, span=10_000), target) == 10_000 * step > 0


def test_a_template_walks_chain_is_priced_at_its_parts_measured_latencies():
    """A walk waits for dependent products, barriers and cold copies at the measured latencies
    (rows 4123, 12371)."""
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


def test_an_h100s_walk_waits_its_synchronous_products_and_fences_at_their_own_latencies():
    """An H100 walk's dependent synchronous warp products, each reading the last's accumulator, and the
    shared-memory fences of an accumulator restaged as the next product's operand, priced at the latencies
    measured for them (`Clocked.mma`, `Clocked.fence`), each a fact of its own beside a warpgroup product's: a
    recurrence's solve walking its merges, which were priced at nothing."""
    target = generation.gpu_target("NVIDIA H100 80GB HBM3")
    (mma_fixed, mma_per_column), (fence, per_byte) = target.mma_latency, target.fence_latency
    chain = kernel_cost.Chain(mma_products=23, mma_columns=23 * 64, fences=23, fence_bytes=23 * 8192)
    waited = kernel_cost.chained(kernel_cost.Work(flops=1.0, chains=(chain,)), target)
    expected = 23 * mma_fixed + 23 * 64 * mma_per_column + 23 * fence + 23 * 8192 * per_byte
    assert_computes_the_oracle(np.float64(waited), np.float64(expected), "the chain's seconds", roundings=8)
    assert waited > 0


@pytest.mark.parametrize("products", [2, 0], ids=["events-bound", "ring-bound"])
def test_a_copy_waited_whole_before_a_rings_walk_leaves_the_rings_stages_to_its_copies(products):
    """A copy waited whole before a ring's walk leaves the ring's stages to its copies, in either order (row
    14308); a ring of one stage is refused, and fewer than no whole copies wait none."""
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
    """A step of C seconds takes max(C, (L + C) / S) for a copy of L through S stages (row 4123)."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    copy = dataclasses.replace(target.part, copy=(1000e-9, 0.0))
    target = target.replace(measured={target.device_kind: copy})
    step = kernel_cost.Chain(products=4, columns=4 * 128)
    work = kernel_cost.walked(kernel_cost.Work(chains=(step,)), target)
    hidden = kernel_cost.Chain(products=4, columns=4 * 128, copies=1, stages=4)
    waited = hidden.replace(stages=2)
    assert kernel_cost.walked(kernel_cost.Work(chains=(hidden,)), target) == work
    waiting = kernel_cost.walked(kernel_cost.Work(chains=(waited,)), target)
    assert_computes_the_oracle(np.float64(waiting), np.float64((1000e-9 + work) / 2),
                               "the waited ring's step", roundings=4)


def test_the_exact_extractor_reads_a_walks_longest_path_as_the_greedy_price_does():
    """The walk schedule's peak is the greedy price's longest dependent path."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    schedule = cost.walk(target)
    waits = kernel_cost.Work(chains=(kernel_cost.Chain(span=1, barriers=4),))
    reductions = kernel_cost.Work(span=2)
    assert schedule.spanned(waits) == kernel_cost.walked(waits, target)
    assert schedule.spanned(waits) > schedule.spanned(reductions)


@pytest.mark.parametrize("generation_name", ["sm80", "sm90"])
def test_integer_operations_take_the_integer_units_rate(generation_name):
    """Integer operations run on the ALU at 64 a clock on sm80 and sm90, beside the fp32 lanes (row 5386)."""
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
from jax.core import eval_jaxpr

from dew import algebra
from dew.algebra import program, rules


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
variable, root = ({"kind": "var", "name": name, "sort": "Term"} for name in ("x", "root"))
params = {"kind": "var", "name": "params", "sort": "i64"}
exponent = {"kind": "call", "op": "TermUnary", "args": [variable, {"kind": "str", "value": "exp"}, params]}
rewritten = {"kind": "rule", "facts": [{"kind": "eq", "lhs": exponent, "rhs": root}],
             "actions": [{"kind": "union", "lhs": root, "rhs": variable}]}
exponential = rules.RuleFamily("the exponential as its argument", (rewritten,), (jnp.exp, lambda x: x, None))
rules.register(rules.Rules.declared("registered after", "reorders", (exponential,), "a test's"))
os.environ["DEW_DERIVED_DIR"] = sys.argv[1]
program._closed(jax.make_jaxpr(jax.lax.tanh)(x), accurate=False, saturation=algebra.SATURATION, kernels=False)
print(json.dumps({"before": before, "after": computed()}))
"""


def written_price(region: terms.Region, schedule) -> cost.Seconds:
    """`region`'s price as written under `schedule`: native Rust greedy extraction, no rule run."""
    builder = TypedJobBuilder()
    _, resolved = engine.emit_bundle(builder, region)
    nodes, seeds, root_bindings = builder.build()
    leaves, params = cost.region_payload(region, schedule.facts)
    literals_contract, expected_roots = cost.region_contract(region, roots=resolved)
    raw = _rime.native_algebra_saturate_and_extract(
        nodes, seeds, root_bindings, region.equations, region.depth, [],
        schedule.facts, cost.schedule_name(schedule), leaves, params,
        literals=literals_contract, expected_roots=expected_roots,
    )
    _, _, total_work, _, total_extra = extract.resolve_native_outcome(raw)
    return cost.Seconds(total_work, schedule, total_extra)


def _scanned(x, step=lambda carry, row: (jnp.tanh(carry + row), carry * 2.0)):
    """A scan of a step no rule rewrites: each body the pass leaves as written (`program._closed`)."""
    return jax.lax.scan(step, x[0], x)[1]


def _stored_by(function, x) -> tuple[int, int]:
    """The derivation store's hits and misses (`records.stored`) as `function` is traced over `x` rewritten,
    its kernels taken (`algebra.rewritten`), no twin's rewrite held from before
    (`program._STRUCTURAL_CLOSED`)."""
    program._STRUCTURAL_CLOSED.clear()
    before = records.stored(process=True)
    jax.make_jaxpr(algebra.rewritten(function, kernels=True))(x)
    after = records.stored(process=True)
    return after.get("hit", 0) - before.get("hit", 0), after.get("miss", 0) - before.get("miss", 0)


def test_a_body_kept_as_written_is_read_back_whatever_the_process_tuned(tmp_path, monkeypatch):
    """The bodies the pass leaves as written are kept by what their rewrite reads, never by how many times the
    process's kernel picks changed (`_cache.KERNEL_TUNES`, a count no other process shares): those a
    process kept after its tuning changed a pick (a cold start's) are read back where none changed (its
    warm restart's), each a hit and none walked again."""
    from dew import _cache

    monkeypatch.setenv("DEW_DERIVED_DIR", str(tmp_path))
    x = rows(4, (6, 8))[0]
    tunes = _cache.KERNEL_TUNES.get_global()
    _cache.KERNEL_TUNES.set_global(tunes + 1)
    try:
        _, kept = _stored_by(_scanned, x)
    finally:
        _cache.KERNEL_TUNES.set_global(tunes)
    program._STRUCTURAL_CLOSED.clear()
    assert kept >= 1 and _stored_by(lambda x: _scanned(x, lambda c, r: (jnp.tanh(c + r), c * 2.0)), x) == (
        kept, 0)


def test_a_compile_only_gpus_bodies_kept_as_written_are_read_back(tmp_path, monkeypatch):
    """A program traced for a compile-only GPU (`generation.assumed` with its target's facts: a start compiled
    ahead) keeps the bodies the pass leaves as written, its assumption stated by the choice context it was
    rewritten in, and a trace holding none of them reads each back."""
    monkeypatch.setenv("DEW_DERIVED_DIR", str(tmp_path))
    x = rows(4, (6, 8))[0]
    with generation.assumed(setting.target("sm90"), portable=True):
        _, kept = _stored_by(_scanned, x)
        program._STRUCTURAL_CLOSED.clear()
        assert kept >= 1 and _stored_by(lambda x: _scanned(x, lambda c, r: (jnp.tanh(c + r), c * 2.0)),
                                        x) == (kept, 0)


def test_a_rule_set_registered_after_a_rewrite_reaches_the_programs_rewritten_after_it(tmp_path):
    """A set registered after a rewrite reaches the next rewrite of a window of its structure and of the held
    branch body, and a program whose only math is its left side, read at its own head (`rules.heads`)."""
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
    """An elementwise function is priced on the units the kernels' counter names."""
    region = terms.region(jax.make_jaxpr(function)(jnp.ones((64, 64), jnp.float32)))
    price = written_price(region, cost.fused(setting.target("sm90")))
    assert price.work.exponentials == exponentials, price.work


def test_a_window_rewritten_under_another_matmul_precision_is_derived_again():
    """A held program rewritten under another default matmul precision is derived afresh."""
    def scaled(x, y, b):
        x, y = jnp.tanh(x), jnp.tanh(y)
        return jnp.dot(x, y.T) * 0.5 + jnp.dot(b, y.T) * 0.5

    closed = jax.make_jaxpr(scaled)(*rows(16, (12, 72), (12, 72), (12, 72)))
    reused = []
    for precision in ("default", "highest"):
        with refusals.scope(), jax.default_matmul_precision(precision):
            algebra.rewritten_program(closed)
            reused.append([made.reused for made in records.rewrites()])
    assert reused[0] and not any(reused[0]) and not any(reused[1])


def test_a_branch_a_pass_writes_an_ordered_effect_into_compiles_and_runs_both_ways():
    """A conditional rewritten with an ordered effect threads the token and runs both branches
    (row 12217)."""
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
    """A held body rewritten under another tuning pin launches at that pin (row 12169)."""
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
    """Map `program` over `devices`, splitting inputs by `specs` and outputs by row."""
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
"""Bodies the pass splices a cheaper form into: two sums a manual mesh's body joins, traced at the body's
types (row 6578), and an Algebra span closing over an array beside them in a manual mesh's or a
checkpoint's body, rewritten within its call. Each made, its draw's seed, and whether it maps over a mesh."""


@pytest.mark.parametrize("body", [pytest.param(name, marks=pytest.mark.mesh(devices=2)) if mapped else name
                                  for name, (_, _, mapped) in SPLICED_BODIES.items()])
def test_a_bodys_joined_sums_are_spliced_and_it_computes_what_it_computes(body):
    made, seed, _ = SPLICED_BODIES[body]
    wrapped = made()
    assert cheaper_spliced(wrapped, *rows(seed, *SHAPES_MARKED))
    assert_as_exact(jax.jit(algebra.rewritten(wrapped)), jax.jit(wrapped),
                    lambda seed: rows(seed, *SHAPES_MARKED), body, seeds=8)


def _span_of_a_constant_beside_joined_sums(x, y, a):
    """An Algebra span closing over an array beside two sums the pass joins."""
    from dew.nn.derivative_kinds import Algebra
    from dew.nn.derivatives import marked

    held = np.linspace(0.5, 1.5, x.shape[-1], dtype=np.float32)
    kept = marked(Algebra(), lambda x: jnp.cumsum(jnp.sin(x * held), axis=-1))(x)
    return kept, two_sums(x, y, a)


def test_a_partition_spec_with_unreduced_axes_keys_apart_from_one_without():
    """A partition spec with unreduced axes keys, apart from the same partitions without."""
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
    """A dataclass parameter's unset field keys alike in process and across processes."""
    closed = jax.make_jaxpr(lambda x: x + 1)(jnp.ones(2))
    (equation,) = closed.jaxpr.eqns

    def body(tiles):
        return closed.replace(jaxpr=closed.jaxpr.replace(eqns=[equation.replace(params={"tiles": tiles})]))

    for keyed in (terms.body_key, lambda made: terms.jaxpr_digest(made)[0]):
        assert keyed(body(_Tiles(4))) == keyed(body(_Tiles(4)))
        assert keyed(body(_Tiles(4))) != keyed(body(_Tiles(8)))


@pytest.mark.parametrize("target_name", ["v5e", "v6e"])
def test_an_fp32_product_on_a_tpu_is_its_matrix_units_bf16_passes(target_name):
    """An fp32 product on a TPU is one, three or six bf16 passes by precision, all priced (row 7201)."""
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
    """Device-memory bytes are priced at the part's measured stream, else its clocks' (row 3612)."""
    hopper = targets.TARGETS["sm90"]

    def memory_rate(device_kind, clocked):
        target = hopper.replace(device_kind=device_kind, memory_bandwidth=clocked)
        return kernel_cost.rates(target, device=True).device

    (measured,) = {memory_rate("NVIDIA GH200 480GB", clocked) for clocked in (4.0e12, 4.9e12)}
    assert measured is not None and measured < 4.0e12
    # A part no device reports (its kind the test's own), which no row's streams can name: its clocks'.
    assert memory_rate("a Hopper part no one measured", 2.0e12) == 2.0e12


def test_a_products_mode_prices_it():
    """An fp32 product at the default precision takes TF32, a 16-bit one its 16-bit mode and HIGHEST the CUDA
    cores, the three priced apart."""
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


def test_a_launchs_body_runs_its_program_in_the_order_holding_the_fewest_values_live():
    """A gated MLP's SwiGLU prologue pullback as the transposed down product's epilogue traces it
    (`gemm._prologue_pulled`'s: the gate's and up's cotangents from the hidden one's, the routed rows' mask
    beside), rewritten within a launch's body (`launches.tracing_body`), is emitted with its Algebra spans
    open in the order holding the fewest bytes live (`programs.least_held`), its values its own: the
    sigmoid's `s (1 - s)` its linearization's span made beside the sigmoid in the forward is made where the
    up's cotangent reads it, fewer fp32 tiles of a tcgen05 chunk live at once
    (`attention_mosaic_registers.peak_hook_tiles`, the census a launch's register model reads), five where
    seven were."""
    from algebra_support import swiglu_pulled
    from jax.core import eval_jaxpr

    from dew.nn.kernels import launches
    from dew.nn.kernels.templates.attention_mosaic_registers import peak_hook_tiles

    rows, columns, bf16 = 128, 64, jnp.dtype(jnp.bfloat16)
    pulled = swiglu_pulled(bf16)

    shapes = (((rows, columns), jnp.float32), ((rows, columns), bf16), ((rows, columns), bf16),
              ((rows,), jnp.int32))
    with generation.assumed("sm103"), launches.tracing_body(interpret=False):
        written, rewritten = (jax.make_jaxpr(fn)(*(jax.ShapeDtypeStruct(*each) for each in shapes))
                              for fn in (pulled, algebra.rewritten(pulled)))

    def wide(closed) -> list:
        return [dtype for _, _, dtype in peak_hook_tiles(closed.jaxpr, (rows, columns), chunk=columns)
                if jnp.dtype(dtype).itemsize >= 4]

    assert len(wide(rewritten)) <= 5 < len(wide(written)), (wide(written), wide(rewritten))
    generator = np.random.default_rng(0)
    drawn = (jnp.asarray(generator.standard_normal(shapes[0][0]), jnp.float32),
             *(jnp.asarray(generator.standard_normal(shape), dtype) for shape, dtype in shapes[1:3]),
             jnp.asarray(generator.integers(0, 2, shapes[3][0]), jnp.int32))
    for made, held in zip(*(eval_jaxpr(closed.jaxpr, closed.consts, *drawn)
                            for closed in (written, rewritten)), strict=True):
        np.testing.assert_array_equal(np.asarray(made, np.float32), np.asarray(held, np.float32))


def test_a_launchs_body_holds_a_tile_it_captures_live_until_its_reader():
    """A hook's program reading a tile its enclosing launch made (a value it captures, one of its jaxpr's
    constants) holds that tile live from the start to its reader (`programs.held_bytes`), so its order
    (`programs.least_held`) reads it first rather than across the other output's temporaries, which the
    program as traced makes first; its values its own."""
    from jax.core import eval_jaxpr

    from dew.nn.programs import held_bytes, least_held

    rows, columns = 128, 64
    hooks = []

    def launch(tile, acc):
        def hook(acc):
            spread = jnp.broadcast_to(acc[:, :1], (rows, columns))
            return jnp.sum(spread * spread + spread, axis=1), jnp.sum(tile, axis=1)

        hooks.append(jax.make_jaxpr(hook)(acc).jaxpr)
        return acc

    jax.make_jaxpr(launch)(*[jax.ShapeDtypeStruct((rows, columns), jnp.float32)] * 2)
    program = hooks[0]
    placed = least_held(program)
    assert held_bytes(placed, placed.eqns) < held_bytes(program, program.eqns), placed
    generator = np.random.default_rng(0)
    tile, acc = (jnp.asarray(generator.standard_normal((rows, columns)), jnp.float32) for _ in range(2))
    for made, held in zip(*(eval_jaxpr(each, [tile], acc) for each in (program, placed)), strict=True):
        np.testing.assert_array_equal(np.asarray(made), np.asarray(held))


def _bound(jaxpr) -> list:
    """Every primitive `jaxpr` binds, its nested programs' among them."""
    from jax.extend.core import jaxprs_in_params

    return [bound for equation in jaxpr.eqns for bound in (
        equation.primitive, *(inner for body in jaxprs_in_params(equation.params) for inner in _bound(body)))]


def test_a_mix_of_four_streams_runs_as_its_float32_sums_where_cublas_pads_its_product():
    """A hyper-connections write's mix of four streams (`mix_streams`' `bsjk,bsjd->bskd` over bfloat16
    streams), which XLA pads to eight streams for cuBLAS on a Blackwell GPU (`rime_algebra::pricing`), runs as
    its float32 sums (`rules._summed`), no product left, and holds check 1; the same contraction over float32
    streams, whose products float32 rounds, stays a product."""
    from dew.nn.hyper_connections import mix_streams

    shapes = ((2, 64, 4), (2, 64, 4, 4), (2, 64, 256), (2, 64, 4, 256))

    def drawn(seed: int, wide=jnp.bfloat16) -> tuple:
        generator = np.random.default_rng(seed)
        post, comb, output, streams = (generator.standard_normal(shape) for shape in shapes)
        return (jnp.asarray(post, jnp.float32), jnp.asarray(comb, jnp.float32), jnp.asarray(output, wide),
                jnp.asarray(streams, wide))

    with generation.assumed("sm100"):
        rewritten = algebra.rewritten(mix_streams)
        narrow = _bound(jax.make_jaxpr(rewritten)(*drawn(0)).jaxpr)
        wide = _bound(jax.make_jaxpr(rewritten)(*drawn(0, jnp.float32)).jaxpr)
        assert_as_exact(jax.jit(rewritten), jax.jit(mix_streams), drawn, "four streams mixed as sums",
                        seeds=8)
    assert jax.lax.dot_general_p not in narrow and jax.lax.reduce_sum_p in narrow, narrow
    assert jax.lax.dot_general_p in wide, wide


_PRESETS = jax.lax.DotAlgorithmPreset


@pytest.mark.parametrize(("dtype", "stated", "kept"), [
    pytest.param(jnp.float16, {}, False, id="unstated"),
    pytest.param(jnp.bfloat16, {"precision": _PRESETS.BF16_BF16_F32}, False, id="own-preset"),
    pytest.param(jnp.float16, {"precision": _PRESETS.F16_F16_F16}, True, id="f16-sums"),
    pytest.param(jnp.bfloat16, {"precision": _PRESETS.F16_F16_F32}, True, id="bf16-as-f16"),
    pytest.param(jnp.float16, {"reduction_order": "linear"}, True, id="linear")])
def test_a_mix_of_streams_whose_product_states_its_sums_mode_or_order_stays_a_product(dtype, stated, kept):
    """A four streams' 16-bit mix, which XLA pads for cuBLAS (`rime_algebra::pricing`), runs as its float32
    sums (`rules._summed`) where its product states no mode but its own (none, or its float's own preset:
    BF16_BF16_F32) and no order of its sums; one whose algorithm sums in float16 (`F16_F16_F16`), converts
    its operands first (`F16_F16_F32` of bfloat16 streams, which rounds them to float16's range) or whose
    sums take a stated order (`linear`) stays a product, which the float32 sums of its operands as stored, in
    no order, would not keep (`engine._sums_exactly`)."""
    generator = np.random.default_rng(0)
    weights, streams = (jnp.asarray(generator.standard_normal(shape), dtype)
                        for shape in ((2, 64, 4, 4), (2, 64, 4, 256)))

    def mixed(weights, streams):
        # `bsjk,bsjd->bskd`: the streams `j` contracted, the batch and sequence axes the product's batch.
        return jax.lax.dot_general(weights, streams, (((2,), (2,)), ((0, 1), (0, 1))), **stated)

    with generation.assumed("sm100"):
        program = _bound(jax.make_jaxpr(algebra.rewritten(mixed))(weights, streams).jaxpr)
    assert (jax.lax.dot_general_p in program) == kept, program
