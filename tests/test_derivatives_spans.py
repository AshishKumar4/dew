"""Marked spans (`dew.nn.derivatives.marked`): a span's program held at the key of what its trace reads
(`derivatives._span_key`, `_SPANS`) and taken at a later call alike, a parameter's boxed axes, a saved
pullback's program and a manual axis among them; one whose function no statement holds traced at each call and
counted (`records.spans`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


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
