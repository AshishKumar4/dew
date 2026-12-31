"""A program's structural keys (`rime.canonical_parameter_key`, `dew._stated`): a parameter's key, a body's
digest across processes, and identity of live captured arrays beside bit-exact host constants."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rime as _rime

from dew import _keys, _stated

_DOMAIN = "dew.test.program_keys.v1"


def _same_program(first, other) -> bool:
    """Whether two closed programs share identical canonical digest and identical opaque object identities
    under `own=False` (live device arrays keyed by identity without D2H)."""
    d1, o1 = _rime.canonical_parameter_key(first, domain=_DOMAIN, own=False)
    d2, o2 = _rime.canonical_parameter_key(other, domain=_DOMAIN, own=False)
    return d1 == d2 and len(o1) == len(o2) and all(a is b for a, b in zip(o1, o2, strict=True))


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
    assert (_rime.canonical_parameter_key(first, domain=_DOMAIN)
            == _rime.canonical_parameter_key(second, domain=_DOMAIN))


def test_closed_programs_distinguish_captured_constant_bits_and_refuse_device_arrays_in_statements():
    """Two traces of a body whose nested program captures equal host constants key alike in Rime, and one
    capturing another constant's bits (a negative zero for a zero) keys apart; `_stated.stated` states host
    constants alike and refuses a nested program capturing a live device `jax.Array` without D2H."""
    x = jnp.linspace(-1.0, 1.0, 32, dtype=jnp.float32).reshape(4, 8)

    def nested(constant):
        return jax.make_jaxpr(lambda y: jax.jit(lambda z: z + constant)(y))(x)

    zeros = np.zeros((4, 8), np.float32)
    neg_zeros = np.full((4, 8), -0.0, np.float32)
    assert _same_program(nested(zeros), nested(np.zeros((4, 8), np.float32)))
    assert not _same_program(nested(zeros), nested(neg_zeros))
    assert _stated.stated(nested(zeros), "host zeros") == _stated.stated(
        nested(np.zeros((4, 8), np.float32)), "host zeros")
    assert _stated.stated(nested(zeros), "host zeros") != _stated.stated(nested(neg_zeros), "host -0.0")
    live = jnp.zeros((4, 8), jnp.float32)
    other_live = jnp.zeros((4, 8), jnp.float32)
    assert _same_program(nested(live), nested(live))
    assert not _same_program(nested(live), nested(other_live))
    # `_keys.parameters_key` also enforces `own=False`: equal-valued distinct device captures key apart.
    prim = nested(live).jaxpr.eqns[0].primitive
    assert _keys.parameters_key(prim, {"body": nested(live)}) == _keys.parameters_key(
        prim, {"body": nested(live)})
    assert _keys.parameters_key(prim, {"body": nested(live)}) != _keys.parameters_key(
        prim, {"body": nested(other_live)})
    with pytest.raises(_stated.Unestablished):
        _stated.stated(nested(live), "device array")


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
    digest, identities = _rime.canonical_parameter_key(first, domain=_DOMAIN)
    assert identities and digest != _rime.canonical_parameter_key(second, domain=_DOMAIN)[0]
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
    assert (_rime.canonical_parameter_key(partial, domain=_DOMAIN)
            != _rime.canonical_parameter_key(plain, domain=_DOMAIN))
    unreduced = jax.sharding.PartitionSpec("data", None, unreduced={"model"})
    assert (_rime.canonical_parameter_key(partial, domain=_DOMAIN)
            == _rime.canonical_parameter_key(unreduced, domain=_DOMAIN))


@dataclasses.dataclass(frozen=True)
class _Tiles:
    """An equation's parameter with a field its constructor leaves unset (`init=False`, never assigned)."""

    rows: int
    held: int = dataclasses.field(init=False)


def test_a_parameter_leaving_a_field_unset_keys_in_process_as_across_processes():
    """A dataclass parameter's unset field keys alike in process and across processes: two parameters of
    one value key alike and one of another value apart, by itself (`rime.canonical_parameter_key`), via
    `_keys.parameters_key`, and as an equation's parameter in a body's digest."""
    closed = jax.make_jaxpr(lambda x: x + 1)(jnp.ones(2))
    (equation,) = closed.jaxpr.eqns

    def body(tiles):
        return closed.replace(jaxpr=closed.jaxpr.replace(eqns=[equation.replace(params={"tiles": tiles})]))

    for keyed in (
        lambda tiles: _rime.canonical_parameter_key(tiles, domain=_DOMAIN)[0],
        lambda tiles: _keys.parameters_key(equation.primitive, {"tiles": tiles}),
        lambda tiles: _rime.canonical_parameter_key(body(tiles), domain=_DOMAIN)[0],
    ):
        assert keyed(_Tiles(4)) == keyed(_Tiles(4))
        assert keyed(_Tiles(4)) != keyed(_Tiles(8))
