"""Marked spans (`dew.nn.derivatives.marked`): a span's program held at the key of what its trace reads
(`derivatives._span_key`, `_SPANS`) and taken at a later call alike, a parameter's boxed axes, a saved
pullback's program and a manual axis among them; one whose function no statement holds traced at each call and
counted (`derivations.spans`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _held_since(before: set) -> dict:
    """The marked spans' programs held since `before` (`derivatives._SPANS`'s keys then), by their keys."""
    from dew.nn import derivatives

    return {key: derivatives._SPANS.held[key][0] for key in set(derivatives._SPANS.held) - before}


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


def test_a_marked_span_reading_a_manual_axis_is_held_for_its_next_call():
    """A marked span reading its index along a manual mesh axis (`jax.lax.axis_index`, its program's named
    axis effect, as an expert layer's spans in a manual region read theirs) is held for its next call under
    that mesh, computing by the index, never traced afresh at each call (`derivations.spans`)."""
    from jax.sharding import PartitionSpec as P

    from dew.nn import derivatives
    from dew.nn.derivative_kinds import Algebra
    from dew.telemetry import derivations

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
    with derivations.scope():
        assert (run(), run()) == ([2.0] * 4, [2.0] * 4)
        assert derivations.spans() == {}, derivations.spans()
    held = list(_held_since(before).values())
    assert held and all(entry is not None for entry in held), held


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


def test_a_marked_span_is_held_across_later_passes_router_weights_it_does_not_read():
    """A marked span keys on a loop's later pass's router weights (`moe.passed_with`: a traced value of the
    model's own call, `_cache.traced_ambient`) only where its trace reads them (`moe.pass_weights`, a fact of
    their types, `_cache.read_ambient`): one reading none is traced once, outside any pass, and taken within
    one and at a later call under other weights; one reading them, closing over its call's value, is held as
    none and computes by each call's weights. A recording around the pass holds none of the types the pass
    alone set (`_cache.ambient_at`)."""
    from dew import _cache, _facts
    from dew.nn import derivatives, moe
    from dew.nn.derivative_kinds import Algebra

    def plain(x):
        return x * 2.0

    def reading(x):
        return x * moe.pass_weights()

    spans = derivatives.marked(Algebra(), plain), derivatives.marked(Algebra(), reading)
    x = jnp.ones((4,), jnp.float32)

    def run(scale: float) -> list[float]:
        # Traced afresh at each run, a new function no trace of JAX's holds: the spans' held programs alone.
        def stepped(x, weights):
            with moe.passed_with(weights):
                return spans[0](x), spans[1](x)
        return [float(each[0]) for each in jax.jit(stepped)(x, jnp.full((4,), scale, jnp.float32))]

    before = set(derivatives._SPANS.held)
    alone = float(jax.jit(lambda value: spans[0](value))(x)[0])
    made = _held_since(before)
    with _facts.recording() as around:
        first = run(1.0)
    second = run(3.0)
    assert (alone, first, second) == (2.0, [2.0, 1.0], [2.0, 3.0])
    taken = _held_since(before)
    assert len(made) == 1 and all(taken[key] is entry for key, entry in made.items()), (made, taken)
    assert sorted(entry is None for entry in taken.values()) == [False, True], taken
    assert not _facts.of(_cache.ambient_types, around), dict(around)


def test_a_marked_span_holds_a_program_for_each_answer_of_a_context_it_reads_as_a_fact():
    """A context of Dew's read only as a fact (`_cache.FactContext`: a decoder stack's tie at a layer,
    `sharding.tied_at_layer`) keys a marked span only where its trace reads it, a program held for each
    answer it read (`_cache.holding`): one reading none, traced outside a tied layer, is taken within one; one
    reading it is traced once untied and once tied, each taken again where the tie answers as it read,
    computing by it. A recording around the tie holds none of the answers the tie alone gave."""
    from dew import _cache, _facts
    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    def plain(x):
        return x * 2.0

    def reading(x):
        return x * (3.0 if _cache.TIED_AT_LAYER.value else 1.0)

    spans = derivatives.marked(Algebra(), plain), derivatives.marked(Algebra(), reading)
    x = jnp.ones((4,), jnp.float32)

    def run() -> list[float]:
        # A new function at each run, which no trace of JAX's holds: the spans' held programs alone.
        return [float(each[0]) for each in jax.jit(lambda value: (spans[0](value), spans[1](value)))(x)]

    before = set(derivatives._SPANS.held)
    untied = run()
    made = _held_since(before)
    with _facts.recording() as around, sharding.tied_at_layer():
        tied = run()
    both = _held_since(before)
    untied_again = run()
    with sharding.tied_at_layer():
        tied_again = run()
    assert (untied, tied, untied_again, tied_again) == ([2.0, 1.0], [2.0, 3.0], [2.0, 1.0], [2.0, 3.0])
    after = _held_since(before)
    assert (len(made), len(both)) == (2, 3) and after.keys() == both.keys(), (made, both, after)
    assert all(both[key] is entry for key, entry in made.items()), (made, both)
    assert all(after[key] is entry for key, entry in both.items()), (both, after)
    assert not _facts.of(_cache.context_value, around), dict(around)


def test_a_marked_span_asking_nothing_of_a_looped_walk_is_held_inside_and_outside_one():
    """A marked span traced inside a looped decoder's walk (`decoder_stages.walking_a_loop`, read only as a
    fact, `decoder_stages.looped`) keys alike outside one: one that never asks is taken there, its first
    program; one that asks holds a program for each answer it read (`_cache.holding`), traced once where it
    answers otherwise and taken again at each later walk and outside, computing by it."""
    import contextlib

    from dew.nn import derivatives
    from dew.nn.backbones import decoder_stages
    from dew.nn.derivative_kinds import Algebra

    def plain(x):
        return x * 2.0

    def asking(x):
        return x * (3.0 if decoder_stages.looped() else 5.0)

    spans = derivatives.marked(Algebra(), plain), derivatives.marked(Algebra(), asking)
    x = jnp.ones((4,), jnp.float32)

    def run(*, looped: bool) -> list[float]:
        # Traced afresh at each run, a new function no trace of JAX's holds: the spans' held programs alone.
        with decoder_stages.walking_a_loop() if looped else contextlib.nullcontext():
            return [float(each[0]) for each in jax.jit(lambda value: (spans[0](value), spans[1](value)))(x)]

    before = set(derivatives._SPANS.held)
    outside = run(looped=False)
    made = _held_since(before)
    inside = run(looped=True)
    both = _held_since(before)
    again = run(looped=False), run(looped=True)
    assert (outside, inside, *again) == ([2.0, 5.0], [2.0, 3.0], [2.0, 5.0], [2.0, 3.0])
    after = _held_since(before)
    assert (len(made), len(both)) == (2, 3) and after.keys() == both.keys(), (made, both, after)
    assert all(both[key] is entry for key, entry in made.items()), (made, both)
    assert all(after[key] is entry for key, entry in both.items()), (both, after)



def test_a_marked_span_asking_nothing_of_its_scanned_run_is_held_across_runs():
    """A marked span traced inside a decoder's scanned run (`sharding._SCANNED_RUNS`, read only as facts) keys
    alike in another run: one that never asks, or asks only whether it is inside one
    (`sharding.within_scanned_run`), is taken there, its first program; one reading a parameter's stored path
    (`sharding.stored_path`), which its run names, holds a program for each answer it read (`_cache.holding`),
    traced once where the next run answers otherwise and taken again at each later run, computing by it."""
    from dew.nn import derivatives, sharding
    from dew.nn.derivative_kinds import Algebra

    def plain(x):
        return x * 2.0

    def inside(x):
        return x * (3.0 if sharding.within_scanned_run() else 5.0)

    def stored(x):
        path = tuple(jax.tree_util.DictKey(name) for name in ("params", "layers_4_6", "mlp", "kernel"))
        layer = sharding.stored_path(path)[1].key
        return x * (7.0 if layer == "layers_4" else 11.0)

    spans = tuple(derivatives.marked(Algebra(), fn) for fn in (plain, inside, stored))
    x = jnp.ones((4,), jnp.float32)

    def run(name: str, first: int) -> list[float]:
        # Traced afresh at each run, a new function no trace of JAX's holds: the spans' held programs alone.
        with sharding.scanned_run((name,), first, 1):
            return [float(each[0]) for each in jax.jit(lambda value: tuple(span(value) for span in spans))(x)]

    before = set(derivatives._SPANS.held)
    fourth = run("layers_4_6", 4)
    made = _held_since(before)
    fifth = run("layers_5_6", 5)
    taken = _held_since(before)
    again = run("layers_4_6", 4), run("layers_5_6", 5)
    assert (fourth, fifth, *again) == ([2.0, 3.0, 7.0], [2.0, 3.0, 11.0], [2.0, 3.0, 7.0], [2.0, 3.0, 11.0])
    after = _held_since(before)
    assert (len(made), len(taken)) == (3, 4) and after.keys() == taken.keys(), (made, taken, after)
    assert all(taken[key] is entry for key, entry in made.items()), (made, taken)
    assert all(after[key] is entry for key, entry in taken.items()), (taken, after)


def test_a_trace_held_around_a_scanned_run_holds_where_its_caller_takes_it():
    """A trace made around a decoder's scanned run (a server's step around its stack) reads the run's facts
    inside it (`sharding.within_scanned_run`, `sharding.stored_names`), which the run sets itself: what it
    holds (`_facts.recording`) holds again where its caller, inside no run, takes it (`_facts.still`), where
    recorded with the run's own answers it was traced again at every call."""
    from dew import _facts
    from dew.nn import sharding

    path = tuple(jax.tree_util.DictKey(name) for name in ("params", "layers_4_6", "mlp", "kernel"))
    with _facts.recording() as reads, sharding.scanned_run(("layers_4_6",), 4, 1):
        assert sharding.within_scanned_run()
        assert sharding.stored_path(path)[1].key == "layers_4"
    assert _facts.still(reads), dict(reads)


def test_a_trace_held_around_a_module_stored_apart_holds_where_its_caller_takes_it():
    """A trace made where a module applied apart from its tree is stored elsewhere (`sharding.stored_at`, a
    decision model's backbone, set inside its trace) reads its parameters' stored paths there
    (`sharding.stored_path`): what it holds (`_facts.recording`) holds again where its caller, at no such
    location, takes it (`_facts.still`), the location its question's own."""
    from dew import _facts
    from dew.nn import sharding

    path = tuple(jax.tree_util.DictKey(name) for name in ("params", "mlp", "kernel"))
    with _facts.recording() as reads, sharding.stored_at("backbone"):
        assert [key.key for key in sharding.stored_path(path)] == ["params", "backbone", "mlp", "kernel"]
    assert _facts.still(reads), dict(reads)
