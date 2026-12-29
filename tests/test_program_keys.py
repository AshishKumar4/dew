"""A program's structural keys (`dew._keys`): a parameter's (`parameter_key`), a body's digest across
processes (`jaxpr_digest`) and whether two closed programs compute one program in this process
(`same_closed_program`)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew import _keys, _stated


def test_like_bodies_reading_and_writing_refs_digest_alike():
    """Two traces of one body that reads and writes a ref of its own, whose effects name each trace's own
    variable, digest alike: the portable digest a stored program is named by, its opaques among it."""
    def traced():
        def accumulated(x):
            ref = jax.new_ref(jnp.zeros_like(x))
            ref[...] += x
            ref[...] += jnp.tanh(ref[...])
            return ref[...]
        return jax.make_jaxpr(accumulated)(jnp.ones((4, 8)))

    first, second = traced(), traced()
    assert any(equation.effects for equation in first.eqns), first
    assert _keys.jaxpr_digest(first) == _keys.jaxpr_digest(second)


def test_closed_programs_are_one_program_by_their_captured_constants_bits_and_live_arrays_identity():
    """Two traces of a body whose nested program captures a host constant are one program, and one
    capturing another constant's bits (a negative zero for a zero) is another (row 18801): the nested
    captures keyed by their bits, once each over the program's DAG; a live device array captured is keyed
    by its identity, so another array of equal values is another program."""
    x = jnp.linspace(-1.0, 1.0, 32, dtype=jnp.float32).reshape(4, 8)

    def nested(constant):
        return jax.make_jaxpr(lambda y: jax.jit(lambda z: z + constant)(y))(x)

    zeros = np.zeros((4, 8), np.float32)
    assert _keys.same_closed_program(nested(zeros), nested(np.zeros((4, 8), np.float32)))
    assert not _keys.same_closed_program(nested(zeros), nested(np.full((4, 8), -0.0, np.float32)))
    live, other = jnp.zeros((4, 8), jnp.float32), jnp.zeros((4, 8), jnp.float32)
    assert _keys.same_closed_program(nested(live), nested(live))
    assert not _keys.same_closed_program(nested(live), nested(other))


def test_a_program_that_calls_the_host_has_no_statement_and_its_digest_reads_past_the_call():
    """A nested callback is this process's own, so no statement holds a program that makes one, before its
    digest is read or after. The digest still sees the work after the call. A program that makes none is
    stated alike by each of its traces and apart from another."""
    seen = []

    @jax.jit
    def observed(value):
        jax.debug.callback(seen.append, value)
        return value

    def traced(factor):
        return jax.make_jaxpr(lambda value: observed(value) * factor)(1.0)

    first, second = traced(2), traced(3)
    with pytest.raises(_stated.Unestablished):
        _stated.stated(first, "a program with a callback")
    digest, identities = _keys.jaxpr_digest(first)
    assert identities and digest != _keys.jaxpr_digest(second)[0]
    with pytest.raises(_stated.Unestablished):
        _stated.stated(first, "the program after a full digest")

    def stated(factor):
        return _stated.stated(jax.make_jaxpr(lambda value: value * factor)(1.0), "a program of its own")

    assert stated(2) == stated(2) != stated(3)


def test_a_partition_spec_with_unreduced_axes_keys_apart_from_one_without():
    """A partition spec with unreduced axes keys apart from the same partitions without, and alike with
    another stating the same unreduced axes."""
    plain = jax.sharding.PartitionSpec("data", None)
    partial = jax.sharding.PartitionSpec("data", None, unreduced={"model"})
    assert _keys.parameter_key(partial) != _keys.parameter_key(plain)
    unreduced = jax.sharding.PartitionSpec("data", None, unreduced={"model"})
    assert _keys.parameter_key(partial) == _keys.parameter_key(unreduced)


@dataclasses.dataclass(frozen=True)
class _Tiles:
    """An equation's parameter with a field its constructor leaves unset (`init=False`, never assigned)."""

    rows: int
    held: int = dataclasses.field(init=False)


def test_a_parameter_leaving_a_field_unset_keys_in_process_as_across_processes():
    """A dataclass parameter's unset field keys alike in process and across processes: two parameters of
    one value key alike and one of another value apart, by itself (`parameter_key`) and as an equation's
    parameter in a body's digest (`jaxpr_digest`)."""
    closed = jax.make_jaxpr(lambda x: x + 1)(jnp.ones(2))
    (equation,) = closed.jaxpr.eqns

    def body(tiles):
        return closed.replace(jaxpr=closed.jaxpr.replace(eqns=[equation.replace(params={"tiles": tiles})]))

    for keyed in (_keys.parameter_key, lambda tiles: _keys.jaxpr_digest(body(tiles))[0]):
        assert keyed(_Tiles(4)) == keyed(_Tiles(4))
        assert keyed(_Tiles(4)) != keyed(_Tiles(8))
