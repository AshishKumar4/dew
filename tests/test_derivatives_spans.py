"""Marked spans (`dew.nn.derivatives.marked`): a span's program held at the key of what its trace reads
(`derivatives._span_key`, `_SPANS`) and taken at a later call alike, a parameter's boxed axes, a saved
pullback's program and a manual axis among them; one whose function no statement holds traced at each call and
counted (`derivations.spans`)."""

import collections

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _traced(capsys) -> dict[str, int]:
    """Each marked span's trace since the last read, by the name its body prints as it traces (`traced
    <name>`): a span taken from the held ones runs no body."""
    lines = capsys.readouterr().out.splitlines()
    traced = (line.removeprefix("traced ") for line in lines if line.startswith("traced "))
    return dict(collections.Counter(traced))


@pytest.mark.parametrize("binding", ["caller", "nested", "copy"])
def test_a_marked_span_reading_a_parameters_axes_holds_across_tables_that_box_it_alike(binding, capsys):
    """An ordinary parameter read depends on one entry. A span binding its own tables, including a copy
    of its caller's, depends on the whole parent table. Neither may keep its inner table's answer as
    its caller's."""
    import contextlib

    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    path, other = ("params", "layers_0", "mlp", "kernel"), ("params", "layers_1", "mlp", "kernel")

    def scaled(x):
        print("traced scaled")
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
        return float(made[0, 0]), _traced(capsys)

    _traced(capsys)
    first, changed = {path: ("embed", "mlp")}, {path: ("mlp", "embed")}
    scale = 1 if binding == "caller" else 5
    assert run(first) == (2 * scale, {"scaled": 1})
    if binding == "caller":
        assert run({**first, other: ("embed", "mlp")}) == (2.0, {})
    assert run(changed) == (3 * scale, {"scaled": 1})
    assert run(first) == (2 * scale, {})
    assert run(changed) == (3 * scale, {})


def test_a_mesh_operation_shares_a_span_across_inputs_but_retraces_for_changed_constants(capsys):
    """A mesh operation binds only its constants. Fresh inputs and their gradients use the held span."""
    from dew.mesh import over_arrays
    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra

    def scaled(x, *, scale):
        print("traced scaled")
        return x * x * scale

    def run(x, scale):
        def loss(value):
            call, arrays = over_arrays(scaled, (value,), {"scale": scale})
            return derivatives.marked(Algebra(), call)(*arrays)

        result, slope = jax.jit(jax.value_and_grad(loss))(x)
        return (float(result), float(slope)), _traced(capsys)

    _traced(capsys)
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
    call, each counted where the algebra's records are read (`derivations.spans`)."""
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
def test_a_marked_span_reading_a_manual_axis_is_held_for_its_next_call(capsys):
    """A marked span reading its index along a manual mesh axis (`jax.lax.axis_index`, its program's named
    axis effect, as an expert layer's spans in a manual region read theirs) is held for its next call under
    that mesh, computing by each device's index, never traced afresh at each call (`derivations.spans`)."""
    from jax.sharding import PartitionSpec as P

    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra
    from dew.telemetry import derivations

    def indexed(x):
        print("traced indexed")
        return x + jax.lax.axis_index("expert").astype(x.dtype)

    span = derivatives.marked(Algebra(), indexed)
    mesh = jax.make_mesh((2,), ("expert",), axis_types=(jax.sharding.AxisType.Auto,))

    def run() -> tuple[list[float], dict]:
        """The span's values and its traces, its caller traced afresh at each run (a new function)."""
        mapped = jax.shard_map(lambda value: span(value), mesh=mesh, in_specs=P("expert"),
                               out_specs=P("expert"))
        return np.asarray(jax.jit(mapped)(jnp.full((4,), 2.0, jnp.float32))).tolist(), _traced(capsys)

    _traced(capsys)
    with derivations.scope():
        found = run(), run()
        assert derivations.spans() == {}, derivations.spans()
    assert found == (([2.0, 2.0, 3.0, 3.0], {"indexed": 1}), ([2.0, 2.0, 3.0, 3.0], {})), found


def test_a_marked_span_is_held_across_later_passes_router_weights_it_does_not_read(capsys):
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
        print("traced plain")
        return x * 2.0

    def reading(x):
        print("traced reading")
        return x * moe.pass_weights()

    spans = derivatives.marked(Algebra(), plain), derivatives.marked(Algebra(), reading)
    x = jnp.ones((4,), jnp.float32)

    def run(scale: float) -> list[float]:
        # Traced afresh at each run, a new function no trace of JAX's holds: the spans' held programs alone.
        def stepped(x, weights):
            with moe.passed_with(weights):
                return spans[0](x), spans[1](x)
        return [float(each[0]) for each in jax.jit(stepped)(x, jnp.full((4,), scale, jnp.float32))]

    _traced(capsys)
    alone = float(jax.jit(lambda value: spans[0](value))(x)[0]), _traced(capsys)
    with _facts.recording() as around:
        first = run(1.0), _traced(capsys)
    second = run(3.0), _traced(capsys)
    assert (alone, first, second) == ((2.0, {"plain": 1}), ([2.0, 1.0], {"reading": 1}),
                                      ([2.0, 3.0], {"reading": 1})), (alone, first, second)
    assert not _facts.of(_cache.ambient_types, around), dict(around)


def test_a_marked_span_holds_a_program_for_each_answer_of_a_context_it_reads_as_a_fact(capsys):
    """A context of Dew's read only as a fact (`_cache.FactContext`: a decoder stack's tie at a layer,
    `sharding.tied_at_layer`) keys a marked span only where its trace reads it, a program held for each
    answer it read (`_cache.holding`): one reading none, traced outside a tied layer, is taken within one; one
    reading it is traced once untied and once tied, each taken again where the tie answers as it read,
    computing by it. A recording around the tie holds none of the answers the tie alone gave."""
    from dew import _cache, _facts
    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    def plain(x):
        print("traced plain")
        return x * 2.0

    def reading(x):
        print("traced reading")
        return x * (3.0 if _cache.TIED_AT_LAYER.value else 1.0)

    spans = derivatives.marked(Algebra(), plain), derivatives.marked(Algebra(), reading)
    x = jnp.ones((4,), jnp.float32)

    def run() -> tuple[list[float], dict]:
        # A new function at each run, which no trace of JAX's holds: the spans' held programs alone.
        return [float(each[0]) for each in jax.jit(lambda value: (spans[0](value), spans[1](value)))(x)], \
            _traced(capsys)

    _traced(capsys)
    untied = run()
    with _facts.recording() as around, sharding.tied_at_layer():
        tied = run()
    untied_again = run()
    with sharding.tied_at_layer():
        tied_again = run()
    assert (untied, tied, untied_again, tied_again) == (
        ([2.0, 1.0], {"plain": 1, "reading": 1}), ([2.0, 3.0], {"reading": 1}), ([2.0, 1.0], {}),
        ([2.0, 3.0], {})), (untied, tied, untied_again, tied_again)
    assert not _facts.of(_cache.context_value, around), dict(around)


def test_a_marked_span_asking_nothing_of_a_looped_walk_is_held_inside_and_outside_one(capsys):
    """A marked span traced inside a looped decoder's walk (`decoder_stages.walking_a_loop`, read only as a
    fact, `decoder_stages.looped`) keys alike outside one: one that never asks is taken there, its first
    program; one that asks holds a program for each answer it read (`_cache.holding`), traced once where it
    answers otherwise and taken again at each later walk and outside, computing by it."""
    import contextlib

    from dew.nn import derivatives
    from dew.nn.backbones import decoder_stages
    from dew.nn.derivative_kinds import Algebra

    def plain(x):
        print("traced plain")
        return x * 2.0

    def asking(x):
        print("traced asking")
        return x * (3.0 if decoder_stages.looped() else 5.0)

    spans = derivatives.marked(Algebra(), plain), derivatives.marked(Algebra(), asking)
    x = jnp.ones((4,), jnp.float32)

    def run(*, looped: bool) -> tuple[list[float], dict]:
        # Traced afresh at each run, a new function no trace of JAX's holds: the spans' held programs alone.
        with decoder_stages.walking_a_loop() if looped else contextlib.nullcontext():
            made = jax.jit(lambda value: (spans[0](value), spans[1](value)))(x)
        return [float(each[0]) for each in made], _traced(capsys)

    _traced(capsys)
    found = [run(looped=looped) for looped in (False, True, False, True)]
    assert found == [([2.0, 5.0], {"plain": 1, "asking": 1}), ([2.0, 3.0], {"asking": 1}), ([2.0, 5.0], {}),
                     ([2.0, 3.0], {})], found


@pytest.mark.mesh(devices=2)
def test_a_marked_span_asking_nothing_of_its_scanned_run_is_held_across_runs(capsys):
    """A marked span traced inside a decoder's scanned run (`sharding._SCANNED_RUNS`, read only as facts) keys
    alike in another run: one that never asks, or asks only whether it is inside one
    (`sharding.within_scanned_run`), is taken there, its first program; one reading a parameter's stored path
    (`sharding.stored_path`), which its run names, holds a program for each answer it read (`_cache.holding`),
    traced once where the next run answers otherwise and taken again at each later run, computing by it."""
    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    def plain(x):
        print("traced plain")
        return x * 2.0

    def inside(x):
        print("traced inside")
        return x * (3.0 if sharding.within_scanned_run() else 5.0)

    def stored(x):
        print("traced stored")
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
            with sharding.scanned_run((name,), first, 1):
                return jax.lax.scan(layer, value, None, length=2)[0].sum()

        def step(value):
            total, gradient = jax.value_and_grad(loss)(value)
            return total[None], gradient

        return jax.shard_map(step, mesh=mesh, in_specs=split, out_specs=(split, split))

    _traced(capsys)
    for index, (name, first) in enumerate((("layers_4_6", 4), ("layers_5_6", 5)) * 2):
        total, gradient = jax.jit(run(name, first))(x)
        scale = (2 + 3 + (7 if first == 4 else 11)) ** 2
        np.testing.assert_array_equal(total, np.asarray([1, 5]) * scale)
        np.testing.assert_array_equal(gradient, np.full(4, scale))
        assert _traced(capsys) == ({"plain": 1, "inside": 1, "stored": 1} if not index else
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
    with _facts.recording() as reads, sharding.scanned_run(("layers_4_6",), 4, 1):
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
with sharding.scanned_run(("backbone", "layers_4_6"), 4, 1):
    inside = holds()
print(json.dumps([outside, inside]))
""", str(record), platforms="cpu")
    assert answers == [True, False]
