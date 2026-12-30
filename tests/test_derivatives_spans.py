"""Marked spans (`dew.nn.derivatives.marked`): a span's program held at the key of what its trace reads
(`derivatives._span_key`, `_SPANS`) and taken at a later call alike, a parameter's boxed axes, a saved
pullback's program and a manual axis among them; one whose function no statement holds traced at each call and
counted (`derivations.spans`)."""

import collections
import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture
def traces():
    """Count actual body evaluations without closing the marked functions over a mutable counter."""
    counts = collections.Counter()

    def heard(event, **metadata):
        if event == "/test/span":
            counts[metadata["body"]] += 1

    def read():
        current = dict(counts)
        counts.clear()
        return current

    jax.monitoring.register_event_listener(heard)
    try:
        yield read
    finally:
        jax.monitoring.unregister_event_listener(heard)


@pytest.mark.parametrize("binding", ["caller", "nested", "copy"])
def test_a_marked_span_reading_a_parameters_axes_holds_across_tables_that_box_it_alike(binding, traces):
    """An ordinary parameter read depends on one entry. A span binding its own tables, including a copy
    of its caller's, depends on the whole parent table. Neither may keep its inner table's answer as
    its caller's."""
    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    path, other = ("params", "layers_0", "mlp", "kernel"), ("params", "layers_1", "mlp", "kernel")

    def scaled(x):
        jax.monitoring.record_event("/test/span", body="scaled")
        keys = tuple(jax.tree_util.DictKey(name) for name in path)
        with sharding.boxed(sharding.current_boxes()) if binding == "copy" else contextlib.nullcontext():
            outer = sharding.declared_axes(keys, x.ndim)
            result = x * (2.0 if outer == ("embed", "mlp") else 3.0)
            if binding == "caller":
                return result
            with sharding.boxed({path: ("mlp", "embed")}), sharding.boxed({path: ("mlp", "embed")}):
                inner = sharding.declared_axes(keys, x.ndim)
            return result * (5.0 if inner == ("mlp", "embed") else 7.0)

    span = derivatives.marked(Algebra(), scaled)
    x = jnp.ones((4, 8), jnp.float32)

    def run(table):
        with sharding.boxed(table):
            made = jax.jit(lambda value: span(value))(x)
        return float(made[0, 0]), traces()

    first, changed = {path: ("embed", "mlp")}, {path: ("mlp", "embed")}
    scale = 1 if binding == "caller" else 5
    assert run(first) == (2 * scale, {"scaled": 1})
    if binding == "caller":
        assert run({**first, other: ("embed", "mlp")}) == (2.0, {})
    assert run(changed) == (3 * scale, {"scaled": 1})
    assert run(first) == (2 * scale, {})
    assert run(changed) == (3 * scale, {})


@pytest.mark.parametrize("binding", ["caller", "nested", "whole"])
def test_a_marked_span_reading_a_banks_dispatch_holds_across_tables_that_dispatch_it_alike(binding, traces):
    """A span reading an expert bank's dispatch depends on that bank's entry alone: held across tables that
    dispatch it alike, traced again where its entry changes. A block within binding its own dispatches
    answers its reads itself, never as its caller's; a span reading the table whole depends on it whole."""
    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    bank, other = ("params", "layers_0", "moe", "wi"), ("params", "layers_1", "moe", "wi")

    def scaled(x):
        jax.monitoring.record_event("/test/span", body="scaled")
        keys = tuple(jax.tree_util.DictKey(name) for name in bank)
        if binding == "whole":
            return x * (2.0 if sharding.current_dispatches().get(bank) == "exchange" else 3.0)
        result = x * (2.0 if sharding.declared_dispatch(keys) == "exchange" else 3.0)
        if binding == "caller":
            return result
        with sharding.boxed(sharding.current_boxes(), {bank: "exchange"}):
            inner = sharding.declared_dispatch(keys)
        return result * (5.0 if inner == "exchange" else 7.0)

    span = derivatives.marked(Algebra(), scaled)
    x = jnp.ones((4, 8), jnp.float32)

    def run(dispatches):
        with sharding.boxed({}, dispatches):
            made = jax.jit(lambda value: span(value))(x)
        return float(made[0, 0]), traces()

    first, changed = {bank: "exchange"}, {bank: "global"}
    scale = 5 if binding == "nested" else 1
    assert run(first) == (2 * scale, {"scaled": 1})
    if binding == "caller":
        assert run({**first, other: "global"}) == (2.0, {})
    assert run(changed) == (3 * scale, {"scaled": 1})
    assert run(first) == (2 * scale, {})
    assert run(changed) == (3 * scale, {})


def test_a_trace_under_the_runs_tables_keeps_its_portable_price_and_launch_context():
    """A trace under a run's bound tables (`sharding.boxed`, axes alone or with an expert bank's dispatch)
    keeps a portable price context (`options.price_context`) and names its kernels portably
    (`options.kernel_context`, never a process-local name), as a trace outside them does: the dispatch is
    read through its facts, no part of a price's or a launch's identity."""
    from dew.nn import sharding
    from dew.nn.kernels import options

    bank = ("params", "layers_0", "moe", "wi")
    assert isinstance(options.kernel_context().key, options.PriceContext)
    for dispatches in (None, {bank: "exchange"}):
        with sharding.boxed({bank: ("embed", "mlp")}, dispatches):
            assert options.price_context() is not None, dispatches
            assert isinstance(options.kernel_context().key, options.PriceContext), dispatches


def test_a_held_span_reading_the_rule_holds_a_program_for_each_sibling_it_answers(traces):
    """One marked span reading the quantized attention's rule (`attention_quantized.owner`), called from two
    siblings a quantized model's patterns tell apart (`Quantization(patterns=...)`), the plain one first: it
    reads the rule through its fact, None for the plain one (`dew.nn.precision.qwix_rule`), so it holds a
    program for each answer, the selected sibling's never the plain one's, each taken again."""
    pytest.importorskip("qwix")
    from flax import linen as nn

    from dew.nn import attention_quantized, derivatives
    from dew.nn.derivative_kinds import Algebra
    from dew.quantization import Quantization

    def body(x):
        jax.monitoring.record_event("/test/span", body="body")
        return x * (2.0 if attention_quantized.owner() is None else 3.0)

    span = derivatives.marked(Algebra(), body)

    class Sibling(nn.Module):
        @nn.compact
        def __call__(self, x):
            return span(x)

    class Model(nn.Module):
        @nn.compact
        def __call__(self, x):
            return Sibling(name="plain")(x), Sibling(name="chosen")(x)

    model = Quantization(dtype="int8", patterns=("chosen",)).apply(Model())
    x = jnp.ones((4,), jnp.float32)
    variables = model.init(jax.random.key(0), x)

    def applied():
        plain, chosen = jax.jit(lambda x: model.apply(variables, x))(x)
        np.testing.assert_array_equal(np.asarray(plain), np.full((4,), 2.0, np.float32))
        np.testing.assert_array_equal(np.asarray(chosen), np.full((4,), 3.0, np.float32))

    applied()
    traces()
    applied()
    assert traces() == {}


def test_a_mesh_operation_shares_a_span_across_inputs_but_retraces_for_changed_constants(traces):
    """A mesh operation binds only its constants. Fresh inputs and their gradients use the held span."""
    from dew.mesh import over_arrays
    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra

    def scaled(x, *, scale):
        jax.monitoring.record_event("/test/span", body="scaled")
        return x * x * scale

    def run(x, scale):
        def loss(value):
            call, arrays = over_arrays(scaled, (value,), {"scale": scale})
            return derivatives.marked(Algebra(), call)(*arrays)

        result, slope = jax.jit(jax.value_and_grad(loss))(x)
        return (float(result), float(slope)), traces()

    assert run(2.0, 3) == ((12.0, 12.0), {"scaled": 1})
    assert run(4.0, 3) == ((48.0, 24.0), {})
    assert run(4.0, 2) == ((32.0, 16.0), {"scaled": 1})


def test_a_symbolic_reverse_saves_only_the_factor_its_gradient_reads():
    """With the same argument types either factor can be frozen. The forward must see which one."""
    from dew.nn.derivative_kinds import Protected
    from dew.nn.derivatives import declared_derivative

    def forward(x, y):
        return x.value * y.value, (y.value if x.perturbed else None, x.value if y.perturbed else None)

    def backward(factors, bar):
        return tuple(None if factor is None else factor * bar for factor in factors)

    product = declared_derivative(Protected(), lambda x, y: x * y, forward, backward,
                                  symbolic_zeros=True)
    for live, expected in ((0, 3.0), (1, 2.0), ((0, 1), (3.0, 2.0))):
        got = jax.jit(jax.grad(product, argnums=live))(2.0, 3.0)
        np.testing.assert_array_equal(got, expected)


def test_a_marked_span_no_statement_holds_is_traced_at_each_call_and_counted():
    """A marked span of a function no statement holds (one reading a lock) computes its value, traced at each
    call, each counted where the spans' records are read (`derivations.spans`)."""
    import threading

    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra
    from dew.telemetry import derivations

    lock = threading.Lock()

    def scaled(x):
        with lock:
            return x * 2.0

    span = derivatives.marked(Algebra(), scaled)
    with derivations.scope():
        made = [float(jax.jit(lambda value: span(value))(jnp.ones(3, jnp.float32))[0]) for _ in range(2)]
        assert (made, derivations.spans()) == ([2.0, 2.0], {"unkeyed": 2})


_BANK = ("params", "layers_0", "moe", "wi")
"""An expert bank's parameter path, whose dispatch a run's tables bind (`sharding.boxed`)."""


def _dispatch_slope(primals, tangents, value):
    """A surrogate's tangent (`derivatives.surrogate`) by the dispatch bound for `_BANK`: twice its operand's
    under 'exchange', thrice under any other."""
    from dew.nn import sharding

    del primals, value
    keys = tuple(jax.tree_util.DictKey(name) for name in _BANK)
    return tangents[0] * (2.0 if sharding.declared_dispatch(keys) == "exchange" else 3.0)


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
    from dew.nn.derivatives import Realization, Statement, bind
    from dew.telemetry import derivations

    def pulled(pullback, operands, cotangent, live):
        del operands
        return (pullback(cotangent)[0],) if live else ()

    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=lambda x: x * x * x)
    launched = bind(statement, Realization(_cubed, launch=True, forward=lambda x: jax.vjp(_cubed, x),
                                           pulled=pulled))
    x = jnp.asarray([0.5, -1.0, 2.0], jnp.float32)
    with derivations.scope():
        # Each a new function, traced afresh: the spans' keys alone may share their programs.
        grads = [np.asarray(jax.jit(jax.grad(lambda x: launched(x).sum()))(x)) for _ in range(2)]
        assert derivations.spans() == {}, derivations.spans()
    for grad in grads:
        np.testing.assert_array_equal(grad, np.asarray(3.0 * x * x))


@pytest.mark.mesh(devices=2)
def test_a_marked_span_reading_a_manual_axis_is_held_for_its_next_call(traces):
    """A marked span reading its index along a manual mesh axis (`jax.lax.axis_index`, its program's named
    axis effect, as an expert layer's spans in a manual region read theirs) is held for its next call under
    that mesh, computing by each device's index, never traced afresh at each call (`derivations.spans`)."""
    from jax.sharding import PartitionSpec as P

    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra
    from dew.telemetry import derivations

    def indexed(x):
        jax.monitoring.record_event("/test/span", body="indexed")
        return x + jax.lax.axis_index("expert").astype(x.dtype)

    span = derivatives.marked(Algebra(), indexed)
    mesh = jax.make_mesh((2,), ("expert",), axis_types=(jax.sharding.AxisType.Auto,))

    def run() -> tuple[list[float], dict]:
        """The span's values and its traces, its caller traced afresh at each run (a new function)."""
        mapped = jax.shard_map(lambda value: span(value), mesh=mesh, in_specs=P("expert"),
                               out_specs=P("expert"))
        return np.asarray(jax.jit(mapped)(jnp.full((4,), 2.0, jnp.float32))).tolist(), traces()

    with derivations.scope():
        found = run(), run()
        assert derivations.spans() == {}, derivations.spans()
    assert found == (([2.0, 2.0, 3.0, 3.0], {"indexed": 1}), ([2.0, 2.0, 3.0, 3.0], {})), found


def test_a_marked_span_is_held_across_later_passes_router_weights_it_does_not_read(traces):
    """A marked span keys on a loop's later pass's router weights (`moe.passed_with`: a traced value of the
    model's own call, `_cache.traced_ambient`) only where its trace reads them (`moe.pass_weights`, a fact of
    their types, `_cache.read_ambient`): one reading none is traced once, outside any pass, and taken within
    one and at a later call under other weights; one reading them, closing over its call's value, is held as
    none, traced at each call and computing by its weights. A recording around the pass holds none of the
    types the pass alone set (`_cache.ambient_at`)."""
    from dew import _cache, _facts
    from dew.nn import derivatives, moe
    from dew.nn.derivative_kinds import Algebra

    def plain(x):
        jax.monitoring.record_event("/test/span", body="plain")
        return x * 2.0

    def reading(x):
        jax.monitoring.record_event("/test/span", body="reading")
        return x * moe.pass_weights()

    spans = derivatives.marked(Algebra(), plain), derivatives.marked(Algebra(), reading)
    x = jnp.ones((4,), jnp.float32)

    def run(scale: float) -> list[float]:
        # Traced afresh at each run, a new function no trace of JAX's holds: the spans' held programs alone.
        def stepped(x, weights):
            with moe.passed_with(weights):
                return spans[0](x), spans[1](x)
        return [float(each[0]) for each in jax.jit(stepped)(x, jnp.full((4,), scale, jnp.float32))]

    alone = float(jax.jit(lambda value: spans[0](value))(x)[0]), traces()
    with _facts.recording() as around:
        first = run(1.0), traces()
    second = run(3.0), traces()
    assert (alone, first, second) == ((2.0, {"plain": 1}), ([2.0, 1.0], {"reading": 1}),
                                      ([2.0, 3.0], {"reading": 1})), (alone, first, second)
    assert not _facts.of(_cache.ambient_types, around), dict(around)


def test_a_marked_span_holds_a_program_for_each_answer_of_a_context_it_reads_as_a_fact(traces):
    """Changing a decoder's tied layer or loop only retraces the spans that read that fact.
    The second visit to each combination must reuse each answer."""
    from dew import _cache, _facts
    from dew.nn import derivatives, sharding
    from dew.nn.backbones import decoder_stages
    from dew.nn.derivative_kinds import Algebra

    def plain(x):
        jax.monitoring.record_event("/test/span", body="plain")
        return x * 2.0

    def tied(x):
        jax.monitoring.record_event("/test/span", body="tied")
        return x * (3.0 if _cache.TIED_AT_LAYER.value else 1.0)

    def loop(x):
        jax.monitoring.record_event("/test/span", body="loop")
        return x * (3.0 if decoder_stages.looped() else 5.0)

    spans = tuple(derivatives.marked(Algebra(), fn) for fn in (plain, tied, loop))
    x = jnp.ones((4,), jnp.float32)

    def run():
        # A new caller for each trace so only the marked spans can share programs.
        made = jax.jit(lambda x: tuple(fn(x) for fn in spans))(x)
        return [float(each[0]) for each in made], traces()

    assert run() == ([2.0, 1.0, 5.0], {"plain": 1, "tied": 1, "loop": 1})
    with _facts.recording() as around, sharding.tied_at_layer():
        assert run() == ([2.0, 3.0, 5.0], {"tied": 1})
    assert not _facts.of(_cache.context_value, around), dict(around)
    with decoder_stages.walking_a_loop():
        assert run() == ([2.0, 1.0, 3.0], {"loop": 1})
        with sharding.tied_at_layer():
            assert run() == ([2.0, 3.0, 3.0], {})
    assert run() == ([2.0, 1.0, 5.0], {})
    with decoder_stages.walking_a_loop():
        assert run() == ([2.0, 1.0, 3.0], {})
    with sharding.tied_at_layer():
        assert run() == ([2.0, 3.0, 5.0], {})


def test_a_declared_rule_reads_the_facts_its_call_stood_in_held_or_deferred(traces):
    """A declared derivative whose rule alone reads a fact (a projection's role) takes the answer its call
    stood in (`_cache.captured`): a marked span calling it holds a program for each answer, each
    traced once and taken again at every later call under it, and a call inside a checkpoint's or a loop's
    body setting its own role, whose rule JAX traces after the body's block has closed, takes the body's,
    while a marked span taking that derivative holds a program for each role it reads itself."""
    from dew import _cache
    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra
    from dew.nn.numerics import projection_role

    def slope(primals, tangents, value):
        del primals, value
        return tangents[0] * (2.0 if _cache.PROJECTION_ROLE.value == "mlp" else 3.0)

    doubled = derivatives.surrogate(lambda x: x * 2.0, slope)

    def outer(x):
        jax.monitoring.record_event("/test/span", body="outer")
        return doubled(x) + 1.0

    span = derivatives.marked(Algebra(), outer)
    x, direction = jnp.ones((4,), jnp.float32), jnp.ones((4,), jnp.float32)
    with projection_role("mlp"):
        jax.make_jaxpr(span)(x)
    assert traces() == {"outer": 1}
    for role, rate, traced in (("router", 3.0, {"outer": 1}), ("mlp", 2.0, {}), ("router", 3.0, {}),
                               ("mlp", 2.0, {})):
        with projection_role(role):
            tangent = jax.jvp(span, (x,), (direction,))[1]
        np.testing.assert_array_equal(np.asarray(tangent), np.full((4,), rate, np.float32))
        assert traces() == traced, role

    def body(x):
        # The declared derivative called afresh, its rule traced by no earlier call.
        with projection_role("mlp"):
            return doubled(x)

    def taking(staged):
        # A held span reading the role itself and taking a deferred derivative whose rule runs under the
        # body's role: keyed on its own answer, never on the one the rule's restored context gave.
        def taken(x):
            jax.monitoring.record_event("/test/span", body="taken")
            return (7.0 if _cache.PROJECTION_ROLE.value == "mlp" else 11.0) * x + jax.jvp(
                staged, (x,), (direction,))[1]

        return derivatives.marked(Algebra(), taken)

    def calling(span):
        # A fresh caller at each call, so each takes the span anew.
        return jax.jit(lambda x: span(x))

    for staged in (jax.checkpoint(body), lambda x: jax.lax.scan(lambda carry, _: (carry, body(carry)), x,
                                                                 length=1)[1][0]):
        with projection_role("router"):
            tangent = jax.jvp(staged, (x,), (direction,))[1]
        np.testing.assert_array_equal(np.asarray(tangent), np.full((4,), 2.0, np.float32))
        assert traces() == {}
        held = taking(staged)
        for role, value, traced in (("router", 13.0, {"taken": 1}), ("mlp", 9.0, {"taken": 1}),
                                    ("router", 13.0, {}), ("mlp", 9.0, {})):
            with projection_role(role):
                made = calling(held)(x)
            np.testing.assert_array_equal(np.asarray(made), np.full((4,), value, np.float32))
            assert traces() == traced, role


@pytest.mark.parametrize("table", ["dispatch", "axes"])
def test_a_declared_rule_reads_the_tables_its_call_stood_in_held_or_deferred(table, traces):
    """A declared derivative whose rule alone reads a bound table (an expert bank's dispatch, a parameter's
    axes) takes the tables its call stood in (`_cache.captured`): a marked span calling it holds a program for
    each binding, each taken again under alike tables, and a call inside a checkpoint's or a loop's body
    binding its own takes the body's, whose rule JAX traces after the body's block has closed."""
    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    bank = ("params", "layers_0", "moe", "wi")
    first, second = ("exchange", "global") if table == "dispatch" else (("embed", "mlp"), ("mlp", "embed"))

    def bound(answer):
        return sharding.boxed({}, {bank: answer}) if table == "dispatch" else sharding.boxed({bank: answer})

    def slope(primals, tangents, value):
        del primals, value
        keys = tuple(jax.tree_util.DictKey(name) for name in bank)
        read = sharding.declared_dispatch(keys) if table == "dispatch" else sharding.declared_axes(keys, 2)
        return tangents[0] * (2.0 if read == first else 3.0)

    doubled = derivatives.surrogate(lambda x: x * 2.0, slope)

    def outer(x):
        jax.monitoring.record_event("/test/span", body="outer")
        return doubled(x) + 1.0

    span = derivatives.marked(Algebra(), outer)
    x, direction = jnp.ones((4, 8), jnp.float32), jnp.ones((4, 8), jnp.float32)
    for answer, rate, traced in ((first, 2.0, {"outer": 1}), (second, 3.0, {"outer": 1}), (first, 2.0, {}),
                                 (second, 3.0, {})):
        with bound(answer):
            tangent = jax.jvp(span, (x,), (direction,))[1]
        np.testing.assert_array_equal(np.asarray(tangent), np.full((4, 8), rate, np.float32))
        assert traces() == traced, answer

    def body(x):
        # The declared derivative called afresh within the body's own binding, opposite the caller's.
        with bound(second):
            return doubled(x)

    for staged in (jax.checkpoint(body), lambda x: jax.lax.scan(lambda carry, _: (carry, body(carry)), x,
                                                                 length=1)[1][0]):
        with bound(first):
            tangent = jax.jvp(staged, (x,), (direction,))[1]
        np.testing.assert_array_equal(np.asarray(tangent), np.full((4, 8), 3.0, np.float32))


def test_a_span_binding_its_own_axes_keys_on_the_dispatch_its_rule_inherits(traces):
    """A marked span binding its own axes alone (`boxed` of no dispatches) around a declared derivative
    whose rule reads a bank's dispatch, which the block inherits from its caller: the span holds a program
    for each dispatch its caller binds, under the same caller axes, the axes the block binds its own."""
    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    bank = _BANK
    doubled = derivatives.surrogate(lambda x: x * 2.0, _dispatch_slope)

    def outer(x):
        jax.monitoring.record_event("/test/span", body="outer")
        with sharding.boxed({bank: ("mlp", "embed")}):
            return doubled(x) + 1.0

    span = derivatives.marked(Algebra(), outer)
    x, direction = jnp.ones((4, 8), jnp.float32), jnp.ones((4, 8), jnp.float32)
    for dispatch, rate, traced in (("exchange", 2.0, {"outer": 1}), ("global", 3.0, {"outer": 1}),
                                   ("exchange", 2.0, {}), ("global", 3.0, {})):
        with sharding.boxed({bank: ("embed", "mlp")}, {bank: dispatch}):
            tangent = jax.jvp(span, (x,), (direction,))[1]
        np.testing.assert_array_equal(np.asarray(tangent), np.full((4, 8), rate, np.float32))
        assert traces() == traced, dispatch


def test_a_linear_maps_rules_read_the_facts_its_call_stood_in(traces):
    """A linear map whose output's type is given, so no trace of it where it is called reads the role its
    functions read: it expands and transposes under the context its call stood in (`_cache.captured`), and a
    marked span calling it holds a program for each role, each traced once and taken again, its value and
    its cotangent scaled by its own."""
    from dew import _cache
    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra
    from dew.nn.kernels import generation
    from dew.nn.numerics import projection_role

    def scaled(residuals, x):
        del residuals
        return x * (2.0 if _cache.PROJECTION_ROLE.value == "mlp" else 3.0)

    def mapped(x):
        jax.monitoring.record_event("/test/span", body="mapped")
        return generation.linear_map(scaled, scaled, (), x, out_aval=jax.typeof(x))

    span = derivatives.marked(Algebra(), mapped)
    x = jnp.ones((4,), jnp.float32)
    with projection_role("mlp"):
        jax.make_jaxpr(span)(x)
    assert traces() == {"mapped": 1}
    for role, rate, traced in (("router", 3.0, {"mapped": 1}), ("mlp", 2.0, {}), ("router", 3.0, {})):
        with projection_role(role):
            value, pulled = jax.vjp(jax.jit(lambda x: span(x)), x)
            (cotangent,) = pulled(jnp.ones_like(x))
        np.testing.assert_array_equal(np.asarray(value), np.full((4,), rate, np.float32))
        np.testing.assert_array_equal(np.asarray(cotangent), np.full((4,), rate, np.float32))
        assert traces() == traced, role


def test_a_linear_maps_carried_tables_restore_where_it_runs_and_key_by_their_digests():
    """A linear map whose functions read a bound table, called within a checkpointed body binding its own,
    expands and transposes under the body's table, though JAX traces both past the body; and the context
    its call carries (`_cache.captured`) keys each table by its digest alone (`_cache.Bound`), its key the
    same size under a table of four thousand entries as under one of none, and apart from it."""
    from dew import _cache, _stated
    from dew.nn import sharding
    from dew.nn.kernels import generation

    bank = ("params", "layers_0", "moe", "wi")

    def scaled(residuals, x):
        del residuals
        keys = tuple(jax.tree_util.DictKey(name) for name in bank)
        return x * (2.0 if sharding.declared_dispatch(keys) == "exchange" else 3.0)

    def body(x):
        with sharding.boxed({}, {bank: "global"}):
            return generation.linear_map(scaled, scaled, (), x, out_aval=jax.typeof(x))

    x = jnp.ones((4,), jnp.float32)
    with sharding.boxed({}, {bank: "exchange"}):
        value, pulled = jax.vjp(jax.checkpoint(body), x)
        (cotangent,) = pulled(jnp.ones_like(x))
    np.testing.assert_array_equal(np.asarray(value), np.full((4,), 3.0, np.float32))
    np.testing.assert_array_equal(np.asarray(cotangent), np.full((4,), 3.0, np.float32))

    small = {("params", "layers_0", "mlp", "kernel"): ("embed", "mlp")}
    large = {("params", f"layers_{layer}", "mlp", "kernel"): ("embed", "mlp") for layer in range(4096)}
    keyed = []
    for table in ({}, small, large):
        with sharding.boxed(table):
            keyed.append(_stated.stated_with_stats(_cache.captured().traced(), "captured trace"))
    assert len({entry[0] for entry in keyed}) == 3
    assert keyed[1][1]["nodes_visited"] == keyed[2][1]["nodes_visited"]
    assert keyed[1][1]["encoded_bytes"] == keyed[2][1]["encoded_bytes"]


def test_a_table_bound_again_is_the_binding_held_and_a_pickled_one_restores_as_it():
    """Each binding of an equal table (`_cache.Bound`), as each layer's block binds its own again, is the one
    binding held of its digest, which the contexts JAX compares at every equation tell equal by its identity;
    one pickled to a lowering worker restores as it; an unequal table's is another."""
    import pickle

    from dew import _cache

    table = {("params", "layers_0", "mlp", "kernel"): ("embed", "mlp")}
    bound = _cache.Bound(table)
    assert _cache.Bound(dict(table)) is bound
    assert pickle.loads(pickle.dumps(bound)) is bound
    other = _cache.Bound({("params", "layers_1", "mlp", "kernel"): ("embed", "mlp")})
    assert other is not bound and other != bound


def test_one_checkpointed_body_takes_the_dispatch_each_of_its_calls_stands_in():
    """One checkpointed body (`jax.checkpoint`), binding its own axes alone around a declared derivative whose
    rule reads an expert bank's dispatch, takes at each call the dispatch that call stands in: JAX keys the
    body it stages on its trace context, which holds the tables bound (`_cache.BOXED`, `_cache.DISPATCHED`),
    so a body staged under one dispatch is never taken again under another."""
    from dew.nn import derivatives, sharding

    bank = _BANK
    doubled = derivatives.surrogate(lambda x: x * 2.0, _dispatch_slope)

    def body(x):
        with sharding.boxed({bank: ("embed", "mlp")}):
            return doubled(x)

    staged = jax.checkpoint(body)
    x = jnp.ones((4,), jnp.float32)
    for dispatch, rate in (("exchange", 2.0), ("global", 3.0), ("exchange", 2.0)):
        with sharding.boxed({}, {bank: dispatch}):
            tangent = jax.jvp(staged, (x,), (x,))[1]
        np.testing.assert_array_equal(np.asarray(tangent), np.full((4,), rate, np.float32))


def test_a_rule_called_before_the_tables_module_loads_reverses_under_the_tables_it_stood_in():
    """A declared derivative called in a process that has not yet loaded `dew.nn.sharding` carries the tables
    its call stood in, none, to its reverse: the contexts binding them are registered with Dew's own
    (`_cache.BOXED`, `_cache.DISPATCHED`), so the pullback, run later inside a block binding an expert bank's
    dispatch, reads the default its call stood in, not the block's."""
    from process_support import fresh

    script = """
import json, sys
import jax, jax.numpy as jnp
from dew.nn import derivative_kinds, derivatives
loaded = "dew.nn.sharding" in sys.modules
bank = ("params", "layers_0", "moe", "wi")

def backward(residuals, cotangent):
    from dew.nn import sharding
    keys = tuple(jax.tree_util.DictKey(name) for name in bank)
    return (cotangent * (2.0 if sharding.declared_dispatch(keys) == "auto" else 3.0),)

doubled = derivatives.declared_derivative(derivative_kinds.Protected(), lambda x: x * 2.0,
                                          lambda x: (x * 2.0, None), backward)
_, pulled = jax.vjp(doubled, jnp.ones((4,), jnp.float32))
from dew.nn import sharding
with sharding.boxed({}, {bank: "exchange"}):
    (cotangent,) = pulled(jnp.ones((4,), jnp.float32))
print(json.dumps({"loaded": loaded, "rate": float(cotangent[0])}))
"""
    assert fresh(script, platforms="cpu") == {"loaded": False, "rate": 2.0}


def test_a_rules_reverse_reads_a_stage_stacked_banks_dispatch_as_its_call_did_past_the_stage_block():
    """A declared derivative over an expert bank stacked by stage (`params/stages/<run>/moe/wi`, a stage-local
    run's leaf under `held_by_stage`) whose backward reads the bank's dispatch, its pullback run past both
    the stage-local block and the tables' (`boxed`): it reads the dispatch its stored layer is bound
    ('exchange'), the call's stage-local sites carried with the tables (`_cache.STAGE_SITES`), not the
    default the stacked path alone names ('auto')."""
    from dew.nn import derivative_kinds, derivatives, sharding
    from dew.nn.backbones.decoder_stack import DecoderBank, StackView

    view = StackView(((0, 2),), stages=2, staged=("params",))
    stacked = tuple(jax.tree_util.DictKey(name) for name in ("params", "stages", view.bank_names()[0],
                                                             "moe", "wi"))

    def backward(residuals, cotangent):
        del residuals
        return (cotangent * (2.0 if sharding.declared_dispatch(stacked) == "exchange" else 3.0),)

    doubled = derivatives.declared_derivative(derivative_kinds.Protected(), lambda x: x * 2.0,
                                              lambda x: (x * 2.0, None), backward)
    with sharding.held_by_stage([DecoderBank((), view)]), sharding.boxed({}, {_BANK: "exchange"}):
        assert sharding.declared_dispatch(stacked) == "exchange"
        _, pulled = jax.vjp(doubled, jnp.ones((4,), jnp.float32))
    assert sharding.declared_dispatch(stacked) == "auto"
    (cotangent,) = pulled(jnp.ones((4,), jnp.float32))
    np.testing.assert_array_equal(np.asarray(cotangent), np.full((4,), 2.0, np.float32))


@pytest.mark.mesh(devices=2)
def test_a_marked_span_asking_nothing_of_its_scanned_run_is_held_across_runs(traces):
    """A marked span traced inside a decoder's scanned run (`sharding._SCANNED_RUNS`, read only as facts) keys
    alike in another run: one that never asks, or asks only whether it is inside one
    (`sharding.within_scanned_run`), is taken there, its first program; one reading a parameter's stored path
    (`sharding.stored_path`), which its run names, holds a program for each answer it read (`_cache.holding`),
    traced once where the next run answers otherwise and taken again at each later run, computing by it."""
    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    def plain(x):
        jax.monitoring.record_event("/test/span", body="plain")
        return x * 2.0

    def inside(x):
        jax.monitoring.record_event("/test/span", body="inside")
        return x * (3.0 if sharding.within_scanned_run() else 5.0)

    def stored(x):
        jax.monitoring.record_event("/test/span", body="stored")
        path = tuple(jax.tree_util.DictKey(name) for name in ("params", "layers_4_6", "mlp", "kernel"))
        layer = sharding.stored_path(path)[1].key
        return x * (7.0 if layer == "layers_4" else 11.0)

    spans = tuple(derivatives.marked(Algebra(), fn) for fn in (plain, inside, stored))
    mesh = jax.make_mesh((2,), ("data",), axis_types=(jax.sharding.AxisType.Auto,))
    split = jax.sharding.PartitionSpec("data")
    x = jnp.arange(4, dtype=jnp.float32)

    def run(name: str, first: int):
        def layer(carry, _):
            return spans[0](carry) + spans[1](carry) + spans[2](carry), None

        def loss(value):
            with sharding.scanned_run((name,), first):
                return jax.lax.scan(layer, value, None, length=2)[0].sum()

        def step(value):
            total, gradient = jax.value_and_grad(loss)(value)
            return total[None], gradient

        return jax.shard_map(step, mesh=mesh, in_specs=split, out_specs=(split, split))

    for index, (name, first) in enumerate((("layers_4_6", 4), ("layers_5_6", 5)) * 2):
        total, gradient = jax.jit(run(name, first))(x)
        scale = (2 + 3 + (7 if first == 4 else 11)) ** 2
        np.testing.assert_array_equal(total, np.asarray([1, 5]) * scale)
        np.testing.assert_array_equal(gradient, np.full(4, scale))
        assert traces() == ({"plain": 1, "inside": 1, "stored": 1} if not index else
                                    {"stored": 1} if index == 1 else {})


def test_a_trace_held_around_a_scanned_run_holds_where_its_caller_takes_it():
    """A trace made around a decoder's scanned run (a server's step around its stack) reads the run's facts
    inside it (`sharding.within_scanned_run`, `sharding.stored_names`), which the run sets itself: what it
    holds (`_facts.recording`) holds again where its caller, inside no run, takes it (`_facts.still`), where
    recorded with the run's own answers it was traced again at every call. What it read that its caller
    answers alike (JAX's matmul precision) it holds, and none of the run's own answers."""
    from dew import _facts
    from dew.nn import sharding

    path = tuple(jax.tree_util.DictKey(name) for name in ("params", "layers_4_6", "mlp", "kernel"))
    with _facts.recording() as reads, sharding.scanned_run(("layers_4_6",), 4):
        assert sharding.within_scanned_run()
        assert sharding.stored_path(path)[1].key == "layers_4"
        _facts.matmul_precision()
    kept = (_facts.of(_facts.matmul_precision, reads), _facts.of(sharding.stored_names, reads))
    assert len(kept[0]) == 1 and not kept[1] and _facts.still(reads), dict(reads)


def test_a_trace_held_around_a_module_stored_apart_holds_where_its_caller_takes_it(tmp_path):
    """A saved program of a separately applied backbone keeps its location in the question. At restart
    the same answer holds outside the backbone, but a scan remapping its layer invalidates the program."""
    import json

    from process_support import fresh

    from dew import _facts
    from dew.nn import sharding
    from dew.nn.kernels import restarts

    path = tuple(jax.tree_util.DictKey(name) for name in ("params", "layers_4_6", "mlp", "kernel"))
    with _facts.recording() as reads, sharding.stored_at("backbone"):
        assert [key.key for key in sharding.stored_path(path)] == [
            "params", "backbone", "layers_4_6", "mlp", "kernel"]
    assert _facts.still(reads)
    record = tmp_path / "facts.json"
    record.write_text(json.dumps(restarts.facts_told(reads, (0,))))
    answers = fresh("""
import json
import sys
from pathlib import Path

from dew.nn import sharding
from dew.nn.kernels import restarts

facts = json.loads(Path(sys.argv[1]).read_text())
def holds():
    return restarts.moved_fact((0,))(facts) is None
outside = holds()
with sharding.scanned_run(("backbone", "layers_4_6"), 4):
    inside = holds()
print(json.dumps([outside, inside]))
""", str(record), platforms="cpu")
    assert answers == [True, False]


def test_a_restart_asks_a_fact_of_a_modules_path_at_its_stores_root_again():
    """A fact a restart asks again (`restarts.moved_fact`) of the module at the root of the store it is
    applied in (`sharding.scanned_layers(())`, whose path and the place it is stored at are one empty tuple)
    holds as it was told: a tuple of plain values states itself wherever it sits (`_facts.stated`), never as
    a place among the parts stated before it (`_facts.Again`), which the restart handed on as the path
    (row 20794's train: a pushed adapter's export)."""
    import json

    from dew import _facts
    from dew.nn import sharding
    from dew.nn.kernels import restarts

    with _facts.recording() as reads:
        assert sharding.scanned_layers(()) is None
    assert restarts.moved_fact((0,))(json.loads(json.dumps(restarts.facts_told(reads, (0,))))) is None


def test_a_kept_program_holds_until_the_memory_moves_a_choice_it_made():
    """A restart on a device of other memory than the last start's, as a virtual machine's host states while
    it is used, takes the program its attention was traced into. Where the call's scores no longer fit the
    device whole, which its trace chose its kernel by, it traces the program again."""
    import json

    from dew import _facts
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.kernels import generation, restarts

    def holding(memory):
        return generation.assumed(generation.gpu_target("sm90").replace(memory=memory))

    # Values wider than the queries and keys: a call Rime's launches decline, so its route asks what fits.
    narrow, wide = (jax.ShapeDtypeStruct((1, 64, 2, 64), dtype) for dtype in (jnp.bfloat16, jnp.float32))
    with _facts.recording() as reads, holding(2**36):
        jax.eval_shape(lambda q, k, v: scaled_dot_product_attention(q, k, v, causal=True),
                       narrow, narrow, wide)
    facts = json.loads(json.dumps(restarts.facts_told(reads, (0,))))
    moved = []
    for memory in (2**38, 2**33, 2**10):
        with holding(memory):
            moved.append(restarts.moved_fact((0,))(facts))
    assert moved == [None, None, "dew.nn.kernels.generation.device_holds"]


def test_a_scanned_run_within_another_runs_a_module_at_each_layer_of_both():
    """A module within a scanned run within another's layer (a decoder a mixer runs) runs at each layer of
    the inner run at each layer of the outer (`sharding.scanned_layers`), and reads its parameters at the
    inner run's first layer within the outer's (`sharding.stored_names`): row 20803, where both read the
    outer run alone and an inner layer's adapter target matched no path."""
    from dew.nn import sharding

    inner = ("layers_0_1", "self_attn", "inner", "layers_0_1")
    with sharding.scanned_run(("layers_0_1",), 0), sharding.scanned_run(inner, 0):
        held = sharding.scanned_layers((*inner, "self_attn", "q_proj"))
        stored = sharding.stored_names(("params", *inner, "self_attn", "q_proj", "kernel"), ())
    assert sorted(held) == [(f"layers_{outer}", "self_attn", "inner", f"layers_{layer}", "self_attn",
                             "q_proj") for outer in range(2) for layer in range(2)]
    assert stored == ("params", "layers_0", "self_attn", "inner", "layers_0", "self_attn", "q_proj", "kernel")


def test_a_trees_holes_take_a_mask_as_they_take_a_predicate():
    """`programs.holes` keeps the leaves a mask marks (one bool per leaf in JAX's flatten order, a dict's by
    its sorted keys) as it keeps those a predicate selects, equal leaves apart by their places, its `fill`
    putting values back in those places and every other leaf as it was; a mask shorter or longer than the
    leaves refused (row 8839)."""
    from dew.nn import programs

    tree = ({"b": 7, "a": 7}, [7, 4.0])
    # Flatten order: a's 7, b's 7, the list's 7, 4.0.
    kept, fill = programs.holes(tree, [False, True, False, True])
    assert kept == [7, 4.0]
    assert fill([20, 30]) == ({"b": 20, "a": 7}, [7, 30])
    by_predicate, _ = programs.holes(tree, lambda leaf: leaf == 4.0)
    assert by_predicate == [4.0]
    for mask in ([True, False], [True, False, False, False, True]):
        with pytest.raises(ValueError):
            programs.holes(tree, mask)


@pytest.mark.mesh(devices=2)
def test_composite_wrapper_span_cache_cached_hash_and_loop_reads_reuse():
    """Rime composite emissions reuse cached `declared_tangent` wrappers and sealed span statements while
    still re-stating rebound `nonlocal` closures and nested mutable containers; `options.trace_context` masks
    recording/fact slots cleanly; and `loop_gathering.read_dtypes` reuses its cache across remat rungs."""
    import jax.numpy as jnp
    from flax import linen as nn

    from dew import _cache, _facts
    from dew._rime import composites
    from dew._rime.composites import common as composite_common
    from dew.batch import unboxed
    from dew.distributed.placement import Layout, MeshSpec
    from dew.mesh import DEFAULT_RULES
    from dew.nn import derivatives, residuals
    from dew.nn.backbones import loop_gathering
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.backbones.looping import Loop
    from dew.nn.derivative_kinds import Protected
    from dew.nn.kernels import generation, options, tuning
    from dew.nn.sharding import placing

    # 1. `loop_gathering.read_dtypes` hits `_READS` across remat rungs, and `_facts.stated` preserves flat
    # plain tuples without copying.
    model = CausalTransformer(
        vocab_size=32, emb_features=16, num_layers=2, num_heads=2, mlp_features=32, max_seq_len=8,
        loop=Loop(steps=2, layers=(0, 2), gathered=True), dtype=jnp.bfloat16)
    mesh, layout = MeshSpec(fsdp=2).build(jax.devices()[:2]), Layout(min_shard=1)
    tokens = jnp.zeros((2, 8), jnp.int32)
    variables = unboxed(model.init(jax.random.key(0), tokens))
    _cache.cleared(loop_gathering._READS)
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout):
        sharded = jax.device_put(variables, layout.shardings(mesh, variables))
        jax.jit(jax.grad(lambda p: jnp.mean(model.apply(p, tokens, train=True)))).trace(sharded)
        count_after_first = len(loop_gathering._READS)
        assert count_after_first >= 1
        rematted = model.clone(remat=REMAT_POLICIES["full"])
        jax.jit(jax.grad(lambda p: jnp.mean(rematted.apply(p, tokens, train=True)))).trace(sharded)
        assert len(loop_gathering._READS) == count_after_first
    flat = ("layers_0", "mlp", 0)
    assert _facts.stated(flat) is flat

    # 2. `options.trace_context` masks recording/fact contexts cleanly.
    base_apart = options.trace_context(facts_apart=True)
    base_full = options.trace_context(facts_apart=False)
    with tuning.seen(), generation.routes(alone=True), residuals.recomputing(("q_proj",)):
        assert options.trace_context(facts_apart=True) == base_apart
        assert options.trace_context(facts_apart=False) != base_full

    # 3. Rime composite wrapper + canonical plan/work + sealed span caches and bit-exact value/grad parity.
    arr = jnp.linspace(-1.0, 1.0, 64, dtype=jnp.bfloat16).reshape(8, 8)
    jax.clear_caches()
    composite_common._plan_of.cache_clear()
    before_hits = composite_common._declared_composite.cache_info().hits
    before_plan_hits = composite_common._plan_of.cache_info().hits
    before_span_hits = derivatives._cached_span_statement.cache_info().hits

    def loss_fn(x):
        return jnp.sum(composites.swiglu(x, layout="packed")) + jnp.sum(
            composites.swiglu(x[:4], layout="packed"))

    with generation.assumed("sm90"):
        jax.make_jaxpr(
            lambda x: composites.swiglu(x, layout="packed") + composites.swiglu(x, layout="packed")
        )(arr)
    assert composite_common._plan_of.cache_info().hits > before_plan_hits
    val_cached, grad_cached = jax.jit(jax.value_and_grad(loss_fn))(arr)
    assert composite_common._declared_composite.cache_info().hits > before_hits
    assert derivatives._cached_span_statement.cache_info().hits > before_span_hits
    jax.clear_caches()
    val_fresh, grad_fresh = jax.jit(jax.value_and_grad(loss_fn))(arr)
    assert np.array_equal(np.asarray(val_cached), np.asarray(val_fresh))
    assert np.array_equal(np.asarray(grad_cached), np.asarray(grad_fresh))

    factor = 1.0
    nested_box = ({"scale": 1.0},)

    def scaled(z):
        return z * factor * nested_box[0]["scale"]

    span_fn = derivatives.marked(Protected(), scaled)
    first_out = jax.jit(lambda value: span_fn(value))(jnp.ones((4,), jnp.float32))
    factor = 3.0
    nested_box[0]["scale"] = 2.0
    second_out = jax.jit(lambda value: span_fn(value))(jnp.ones((4,), jnp.float32))
    assert np.array_equal(np.asarray(first_out), np.ones((4,), np.float32))
    assert np.array_equal(np.asarray(second_out), np.full((4,), 6.0, np.float32))


def test_span_statement_cache_collects_short_lived_spans_and_cached_hash_preserves_vars():
    """Short-lived marked spans and evicted composite wrappers collect without `jax.clear_caches()`, and
    `@cached_hash` never writes to `__dict__`, keeping `vars()`, pickles, and `rungs.search_policy()`
    identical before and after hashing."""
    import dataclasses
    import gc
    import pickle
    import weakref

    import jax.numpy as jnp

    from dew._rime.composites import common as composite_common, rows as composite_rows
    from dew.nn import derivatives, numerics
    from dew.nn.derivative_kinds import Protected
    from dew.nn.kernels import generation
    from dew.training import rungs

    # 1. Evicted `_declared_composite` `launched` wrapper collects immediately without clearing `_SPANS`.
    def _trace_composite() -> weakref.ref:
        arr = jnp.ones((4, 8), jnp.bfloat16)
        composite_common._declared_composite.cache_clear()
        declared = composite_common._declared_composite(
            "rime.swiglu", composite_rows._swiglu_decomp, composite_rows._swiglu_decomp,
            (("accurate", bool, False), ("backward", bool, False), ("layout", str, "packed"),
             ("uses_pdl", bool, False)), (),
        )
        assert isinstance(declared, derivatives._Calling)
        assert isinstance(declared.primal, derivatives._BoundSpan)
        ref = weakref.ref(declared.primal.function)
        before_hits = derivatives._cached_span_statement.cache_info().hits
        jax.make_jaxpr(declared.primal)(arr)
        jax.make_jaxpr(declared.primal)(arr[:2])
        assert derivatives._cached_span_statement.cache_info().hits > before_hits
        composite_common._declared_composite.cache_clear()
        return ref

    launched_ref = _trace_composite()
    gc.collect()
    assert launched_ref() is None

    # 2. Short-lived user closure span collects immediately without clearing caches.
    def _trace_ephemeral() -> weakref.ref:
        bias = 2.0

        def ephemeral(z):
            return z + bias

        span = derivatives.marked(Protected(), ephemeral)
        jax.make_jaxpr(span)(jnp.ones((4,), jnp.float32))
        return weakref.ref(ephemeral)

    ephemeral_ref = _trace_ephemeral()
    gc.collect()
    assert ephemeral_ref() is None

    # 3. `@cached_hash` leaves `vars()`, `__getstate__()`, and `rungs.search_policy()` untouched and frees
    # instances on GC.
    fresh_assumption = generation.Assumption("sm103")
    with generation.assumed("sm103"):
        policy_cold = rungs.search_policy()
        vars_cold = dict(vars(fresh_assumption))
        hash_first = hash(fresh_assumption)
        assert hash(fresh_assumption) == hash_first
        assert dict(vars(fresh_assumption)) == vars_cold
        assert rungs.search_policy() == policy_cold
    assumption_ref = weakref.ref(fresh_assumption)
    del fresh_assumption
    gc.collect()
    assert assumption_ref() is None

    for entry in (
        numerics.Dtypes(),
        numerics.LowPrecision(),
        numerics.Numerics(),
        generation.Assumption("sm103"),
    ):
        before_vars = dict(vars(entry))
        assert hash(entry) == hash(entry)
        assert dict(vars(entry)) == before_vars
        assert set(vars(entry)) == {field.name for field in dataclasses.fields(entry)}
        assert pickle.loads(pickle.dumps(entry)) == entry

    # 4. `collecting_stated=True` normalizes live traced collectors (`moe.fixed_routers()`, whose `_FIXED`
    # lives in `trace_context`) so a held marked span reuses across distinct router scopes and replays.
    from dew.nn import moe
    from dew.nn.kernels import options

    base_ctx = options.trace_context(facts_apart=True, collecting_stated=True)

    def router_body(w):
        def loss(x):
            moe.fixed_router(("layers_0", "router"), x)
            return jnp.sum(x * 2.0)

        return jax.grad(loss)(w)

    router_span = derivatives.marked(Protected(), router_body)
    probe_w = jnp.ones((4,), jnp.float32)
    spans_before = len(derivatives._SPANS.held)
    with moe.fixed_routers() as seen_first:
        ctx_first = options.trace_context(facts_apart=True, collecting_stated=True)
        ctx_raw = options.trace_context(facts_apart=True, collecting_stated=False)
        jax.make_jaxpr(lambda w: router_span(w))(probe_w)
    spans_after_first = len(derivatives._SPANS.held)
    assert spans_after_first > spans_before
    with moe.fixed_routers() as seen_second:
        ctx_second = options.trace_context(facts_apart=True, collecting_stated=True)
        jax.make_jaxpr(lambda w: router_span(w))(probe_w)
    assert ctx_first == ctx_second != base_ctx
    assert ctx_first != ctx_raw
    assert len(derivatives._SPANS.held) == spans_after_first
    assert seen_first.trained == [("layers_0", "router")] == seen_second.trained


class _MutableAuxBox:
    def __init__(self, arr, reader):
        self.arr = arr
        self.reader = reader


jax.tree_util.register_pytree_node(
    _MutableAuxBox,
    lambda node: ((node.arr,), node.reader),
    lambda reader, xs: _MutableAuxBox(xs[0], reader),
)


def _apply_mutable_aux_box(boxed: _MutableAuxBox):
    return boxed.arr * boxed.reader()


def _frozen_lib_function(mod_name: str, fn_name: str, template):
    """Build a frozen synthetic library module and bind a pure function whose globals live in it."""
    import importlib.machinery
    import sys
    import types

    module = types.ModuleType(mod_name)
    module.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None, origin="frozen")
    bound = types.FunctionType(template.__code__, vars(module), fn_name)
    bound.__qualname__ = fn_name
    vars(module)[fn_name] = bound
    sys.modules[mod_name] = module
    return module, bound


def test_bound_span_descends_mutable_pytree_aux_on_library_consumer():
    """`bound_span` over a genuine library-module consumer descends mutable `PyTreeDef` aux data without
    stale aliasing or strong retention, and `gated_product` keeps `sums_first` and eager parity."""
    import functools
    import gc
    import sys
    import weakref

    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew import _stated
    from dew.nn import activations, derivatives
    from dew.nn.derivative_kinds import Protected

    lib_name = "_dew_probe_lib_consumer"
    _, apply_box = _frozen_lib_function(lib_name, "apply_box", _apply_mutable_aux_box)
    try:
        assert _stated.library_function(apply_box)
        bound_box_span = derivatives.bound_span(Protected(), apply_box)
        holder = [2.0]

        def read_scale():
            return holder[0]

        spans_before = len(derivatives._SPANS.held)
        first_box = jax.jit(lambda z: bound_box_span(_MutableAuxBox(z, read_scale)))(
            jnp.ones((4,), jnp.float32))
        holder[0] = 5.0
        second_box = jax.jit(lambda z: bound_box_span(_MutableAuxBox(z, read_scale)))(
            jnp.ones((4,), jnp.float32))
        assert np.array_equal(np.asarray(first_box), np.full((4,), 2.0, jnp.float32))
        assert np.array_equal(np.asarray(second_box), np.full((4,), 5.0, jnp.float32))
        assert len(derivatives._SPANS.held) >= spans_before + 2

        def _state_ephemeral_aux() -> weakref.ref:
            ephemeral_box = [3.0]

            def ephemeral_reader():
                return ephemeral_box[0]

            _, tree = jax.tree.flatten(_MutableAuxBox(jnp.ones((2,), jnp.float32), ephemeral_reader))
            _stated.stated(functools.partial(derivatives._bound_span, tree, (0,), (None,), (None,), (),
                                             apply_box), "probe", {})
            return weakref.ref(ephemeral_reader)

        reader_ref = _state_ephemeral_aux()
        gc.collect()
        assert reader_ref() is None
    finally:
        sys.modules.pop(lib_name, None)

    mesh_sum = Mesh(np.asarray(jax.devices()[:2]), ("dp",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh_sum):
        part = jax.device_put(jnp.ones((8, 8), jnp.bfloat16), NamedSharding(mesh_sum, P(unreduced={"dp"})))
        reduced_out = jax.jit(lambda g, u: activations.gated_product("swiglu")(g, u))(part, part)
        assert not reduced_out.sharding.spec.unreduced

    probe_mat = jnp.ones((32, 32), jnp.bfloat16)
    eager_swiglu = activations.gated_product("swiglu")
    assert np.array_equal(
        np.asarray(eager_swiglu(probe_mat, probe_mat)),
        np.asarray(eager_swiglu(probe_mat, probe_mat)),
    )


def test_stated_named_leaf_and_record_caches_collect_reloaded_modules():
    """Canonical `_stated._named_function_entry` and `_record_fields_cached` reuse leaves across `formats`
    and `activations`, invalidate on attribute rebind, drop replaced modules/functions/dataclasses on GC
    without cache clears, and keep cached gated-activation ingress/portable bodies."""
    import dataclasses
    import gc
    import sys
    import weakref

    from dew import _stated
    from dew.nn import activations
    from dew.nn.kernels import formats

    _stated._named_function_entry.cache_clear()
    before_fn_hits = _stated._named_function_entry.cache_info().hits
    probe_mat = jnp.ones((32, 32), jnp.bfloat16)
    jax.make_jaxpr(lambda x: formats.MxFp8.quantized(x))(probe_mat)
    jax.make_jaxpr(lambda x: formats.NvFp4Block.quantized(x))(probe_mat)
    jax.make_jaxpr(lambda a, b: activations.gated_product("swiglu")(a, b))(probe_mat, probe_mat)
    jax.make_jaxpr(lambda x: activations.packed_gated_product("swiglu")(x))(
        jnp.ones((32, 2, 32), jnp.bfloat16))
    jax.make_jaxpr(lambda x: formats.MxFp8.quantized(x))(probe_mat)
    jax.make_jaxpr(lambda a, b: activations.gated_product("swiglu")(a, b))(probe_mat, probe_mat)
    assert _stated._named_function_entry.cache_info().hits > before_fn_hits
    assert activations._gated_ingress() is activations._gated_ingress()
    assert (activations._portable_gated("swiglu", "auto", packed=False)
            is activations._portable_gated("swiglu", "auto", packed=False))

    mod_name = "_dew_probe_named_leaf_mod"

    def _id_code(x):
        return x

    def _run_module_reload() -> tuple[weakref.ref, weakref.ref, weakref.ref]:
        first_mod, first_fn = _frozen_lib_function(mod_name, "probe_fn", _id_code)
        first_cls = dataclasses.make_dataclass("ProbeRec", [("x", int)], frozen=True)
        first_cls.__module__ = mod_name
        first_cls.__qualname__ = "ProbeRec"
        vars(first_mod)["ProbeRec"] = first_cls
        try:
            hits_before = _stated._named_function_entry.cache_info().hits
            bound_digest = _stated.stated(first_fn, "probe", {})
            assert _stated.stated(first_fn, "probe", {}) == bound_digest
            assert _stated._named_function_entry.cache_info().hits > hits_before
            assert _stated.stated(first_cls(1), "probe", {})
            vars(first_mod)["probe_fn"] = lambda x: x + 1
            assert _stated.stated(first_fn, "probe", {}) != bound_digest
            _, second_fn = _frozen_lib_function(mod_name, "probe_fn", _id_code)
            assert _stated.stated(second_fn, "probe", {}) == bound_digest
        finally:
            sys.modules.pop(mod_name, None)
        return weakref.ref(first_mod), weakref.ref(first_fn), weakref.ref(first_cls)

    old_mod_ref, old_fn_ref, old_cls_ref = _run_module_reload()
    gc.collect()
    assert old_mod_ref() is None and old_fn_ref() is None and old_cls_ref() is None
