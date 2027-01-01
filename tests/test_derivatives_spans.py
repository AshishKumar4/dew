"""Marked spans (`dew.nn.derivatives.marked`): a span's program held at the key of what its trace reads
(`derivatives._span_key`, `_SPANS`) and taken at a later call alike, a parameter's boxed axes, a saved
pullback's program and a manual axis among them; one whose function no statement holds traced at each call and
counted (`derivations.spans`)."""

import collections
import contextlib
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn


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


def _scaled(x):
    """`x` twice where Qwix answers no rule of the quantized attention here (`attention_quantized.owner`),
    thrice where it does."""
    from dew.nn import attention_quantized

    return x * (2.0 if attention_quantized.owner() is None else 3.0)


def _ruled(x, body: str):
    """`_scaled`, a marked span's evaluation, told by `body`."""
    jax.monitoring.record_event("/test/span", body=body)
    return _scaled(x)


def _ruled_derivative(body: str):
    """`_scaled` as a declared derivative (`derivatives.declared_derivative`): its forward `_ruled`'s, its
    backward the cotangent `_scaled`, the rule read where JAX traces it, past the call (at transposition) as
    the rules the call held answer (`dew._cache.QWIX_RULES`)."""
    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Protected

    def backward(saved, cotangent):
        del saved
        return (_scaled(cotangent),)

    return derivatives.declared_derivative(Protected(), _scaled, lambda x: (_ruled(x, body), None), backward)


def _evaluated(model: Callable, x: jax.Array, scales: tuple[float, ...], differentiated: bool) -> None:
    """Check `model`'s outputs over `x` are `x` at each of `scales`, jitted; `differentiated`, the sum of them
    and its gradient, each output's backward scaling its cotangent as its forward scales `x`
    (`_ruled_derivative`)."""
    if not differentiated:
        for each, scale in zip(jax.jit(model)(x), scales, strict=True):
            np.testing.assert_array_equal(np.asarray(each), np.full(x.shape, scale, np.float32))
        return
    value, slope = jax.jit(jax.value_and_grad(lambda x: sum(jnp.sum(each) for each in model(x))))(x)
    np.testing.assert_array_equal(np.asarray(value), np.float32(sum(scales) * x.size))
    np.testing.assert_array_equal(np.asarray(slope), np.full(x.shape, sum(scales), np.float32))


@pytest.mark.parametrize("way", ["read in the span", "within a suspended dispatch",
                                 "declared, differentiated"])
def test_a_held_span_reading_the_rule_holds_a_program_for_each_sibling_it_answers(traces, way):
    """One marked span reading the quantized attention's rule (`attention_quantized.owner`), called from two
    siblings a quantized model's patterns tell apart (`Quantization(patterns=...)`), the plain one first: it
    reads the rule through its fact, None for the plain one (`dew.nn.qwix_rules.qwix_rule`), so it holds a
    program for each answer, the selected sibling's never the plain one's, each taken again. And so where it
    reads the rule with Qwix's dispatch suspended around it (`dew._cache.unintercepted`, as a quantized
    attention's launch runs), the rules at that boundary read through their fact in the span's own scope
    before they are held within (`dew.nn.qwix_rules.held_rules`); and where a declared derivative within it
    reads the rule, differentiated: its forward, traced within its call, reads it live where it runs, its
    backward, traced past the call, the rules the call held, read through their fact as it was made."""
    pytest.importorskip("qwix")
    from dew import _cache
    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra
    from dew.quantization import Quantization

    def read(x):
        return _ruled(x, "body")

    body = {"read in the span": read, "within a suspended dispatch": lambda x: _cache.unintercepted(read)(x),
            "declared, differentiated": _ruled_derivative("body")}[way]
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
    differentiated = way == "declared, differentiated"
    _evaluated(lambda x: model.apply(variables, x), x, (2.0, 3.0), differentiated)
    traces()
    _evaluated(lambda x: model.apply(variables, x), x, (2.0, 3.0), differentiated)
    assert traces() == {}


def test_a_quantized_attentions_recomputing_backward_applied_past_its_models_call_reads_its_calls_rule():
    """Causal attention on Rime's launch a declared derivative wraps (`derivatives.declared_derivative`), its
    backward recomputing the attention's own pullback from the queries, keys and values it saved, in a model
    Dew quantizes (`Quantization(dtype="int8")`): its pullback applied once the model's call returned reads
    the rule the call held (`dew.nn.qwix_rules.held_rules`), so the values' gradient is exactly the one the
    pullback gives within the call, under the rule's quantized logits, never the whole products' (over
    width 16, the second query 4 e0 and the first key e0, the second zero: a logit of (127 / 127.5)^2 at
    the first key, not 1)."""
    pytest.importorskip("qwix")
    from dew.nn import derivatives
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.derivative_kinds import Protected
    from dew.quantization import Quantization

    def attended(query, key, value):
        return scaled_dot_product_attention(query, key, value, causal=True, implementation="rime")

    declared = derivatives.declared_derivative(
        Protected(), attended, lambda *operands: (attended(*operands), operands),
        lambda saved, cotangent: jax.vjp(attended, *saved)[1](cotangent))
    pulled = []

    class Attending(nn.Module):
        @nn.compact
        def __call__(self, query, key, value):
            out, pull = jax.vjp(declared, query, key, value)
            pulled.append(pull)
            return out, pull(jnp.ones_like(out))[2]

    query = jnp.zeros((1, 2, 1, 16), jnp.float32).at[0, 1, 0, 0].set(4.0)
    key = jnp.zeros((1, 2, 1, 16), jnp.float32).at[0, 0, 0, 0].set(1.0)
    value = jnp.ones((1, 2, 1, 16), jnp.float32)
    out, within = Quantization(dtype="int8").apply(Attending()).apply({}, query, key, value)
    _, _, past = pulled[-1](jnp.ones_like(out))
    _, whole = Attending().apply({}, query, key, value)
    np.testing.assert_array_equal(np.asarray(past), np.asarray(within), strict=True)
    assert not np.array_equal(np.asarray(within), np.asarray(whole)), (within, whole)


def test_a_held_declared_derivative_differentiates_where_no_quantization_is_installed():
    """A marked span over a declared derivative, differentiated under `jax.jit` in a process where Qwix cannot
    be imported (Dew's core alone): its call holds no providers' rules (`dew.nn.qwix_rules.held_rules`), and
    its rule, traced past the call, reads none, importing nothing of Qwix's."""
    from process_support import fresh

    script = """
import json, sys
sys.modules["qwix"] = None
import jax, jax.numpy as jnp
from dew.nn import derivative_kinds, derivatives

doubled = derivatives.declared_derivative(derivative_kinds.Protected(), lambda x: x * 2.0,
                                          lambda x: (x * 2.0, None),
                                          lambda saved, cotangent: (cotangent * 2.0,))
span = derivatives.marked(derivative_kinds.Algebra(), doubled)
value, slope = jax.jit(jax.value_and_grad(lambda x: jnp.sum(span(x))))(jnp.ones((4,), jnp.float32))
print(json.dumps({"value": float(value), "slope": float(slope[0])}))
"""
    assert fresh(script, platforms="cpu") == {"value": 8.0, "slope": 2.0}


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

    # Cyclic `bind` (`_Calling` <-> `differentiated`), hashed `Protected`, and zero-closure `<locals>`
    # closures must guard cleanly in `_SpanStatementCache` without mutating `Protected.__dict__`.
    from dew.nn import activations
    from dew.nn.derivative_kinds import Protected

    prot = Protected(declared=derivatives.Statement("test_silu_holds_every_order", meaning=activations.silu))
    assert hash(prot) == hash(prot) and "keyed" not in vars(prot)
    bound = derivatives.bind(
        derivatives.Statement("test_silu_holds_every_order", meaning=activations.silu),
        derivatives.Realization(activations.silu),
    )
    info_before = derivatives._cached_span_statement.cache_info()
    jax.make_jaxpr(jax.value_and_grad(lambda x: jnp.sum(bound(x))))(jnp.ones((4,), jnp.float32))
    jax.make_jaxpr(jax.value_and_grad(lambda x: jnp.sum(bound(x))))(jnp.ones((8,), jnp.float32))
    info_after = derivatives._cached_span_statement.cache_info()
    assert info_after.hits > info_before.hits, (info_before, info_after)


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


@jax.custom_vjp
def _cubed(x):
    """A cube under a custom rule: JAX's pullback of it (`jax.vjp`) holds a linearized program whose rule's
    backward is a callable, which no statement states."""
    return x * x * x


_cubed.defvjp(lambda x: (x * x * x, x), lambda x, cotangent: (3.0 * x * x * cotangent,))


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
