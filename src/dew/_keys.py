"""Equation-parameter and literal keys, typed-PRNG/extended-dtype checks, and repeated-axis compaction for
`dew._rime` and `dew._stated`. Structural canonicalization of Python values, JAX types, and Jaxprs runs
natively in Rust (`rime.canonical_parameter_key`, `rime.plain_key`, `rime.StatedWalk`)."""

from __future__ import annotations

import abc
from collections.abc import Callable, Hashable, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import rime as _rime
from jax._src import config as jax_config, core as jax_core
from jax.extend import core as jcore

_PARAMS_DOMAIN = "dew.terms.v1"
"""Domain separating `parameters_key` equation-parameter digests in `rime-canon`."""


class Unstated(Exception):
    """A program or function with a dependency its statement cannot represent."""


class StatedFunctions(abc.ABC):
    """A primitive object's class stating the functions it holds by every binding of each (a linear map's,
    `generation.linear_map`): its code and every value it reads, equal in every process that holds one
    computing alike. Its class states them, so the code reading the object reads no statement's."""

    @staticmethod
    @abc.abstractmethod
    def stated(function: Callable, at: str) -> str:
        """`function`'s statement (`at` naming where it is held); raises `Unstated` where none holds it."""


class _Identity:
    """An unhashable parameter as a key: equal to a key of the same object alone, the object held."""

    __slots__ = ("held",)

    def __init__(self, held) -> None:
        self.held = held

    def __hash__(self) -> int:
        return id(self.held)

    def __eq__(self, other) -> bool:
        return isinstance(other, _Identity) and other.held is self.held


def typed_key(value) -> bool:
    """Whether `value` holds typed PRNG keys (`jax.random.key`), whose bits NumPy cannot read."""
    if not isinstance(value, (jax.Array, jax_core.Tracer, np.ndarray)):
        return False
    return jnp.issubdtype(value.dtype, jax.dtypes.prng_key)


def extended_dtype(dtype) -> Hashable | None:
    if isinstance(dtype, (str, np.dtype)):
        return None
    return ("object", "extended_dtype", dtype) if jnp.issubdtype(dtype, jax.dtypes.extended) else None


def parameters_key(primitive: jcore.Primitive, values: Mapping) -> tuple[jcore.Primitive, Hashable]:
    """An equation's primitive and parameters as a region holds them: two equations of one primitive whose
    parameters canonicalize alike (`rime.canonical_parameter_key`, `own=False` so live device arrays stay
    process-local identities without D2H) share one entry of its table (`Region.params`), the first's."""
    if not values:
        return primitive, ()
    digest, opaques = _rime.canonical_parameter_key(
        values, domain=_PARAMS_DOMAIN, own=False, stated_functions=StatedFunctions, unstated=Unstated)
    if not opaques:
        return primitive, digest
    return primitive, (digest, tuple(_Identity(opaque) for opaque in opaques))


def equation_configs(ctx: jax_core.JaxprEqnContext) -> Mapping[str, object]:
    """The configs an equation was traced under, by name: JAX's `JaxprEqnContext.configs` (from 0.12.1 its
    one record of them, its fields gone), in the order `config.jaxpr_eqn_ctx_names()` names them."""
    return dict(zip(jax_config.jaxpr_eqn_ctx_names(), ctx.configs, strict=True))


def literal_key(atom: jcore.Literal) -> Hashable:
    """A literal's identity in a region: its dtype, shape and bits, so two literals are one term where they
    are the same constant, and never where they round apart. Its weak type is no part of it: an equation's
    types are settled where it is traced, so a weak and a strong literal of one dtype compute alike. A
    constant held as a broadcast (a folded mask or fill) is read
    by its values once, with the axes it is broadcast along, never its every entry's bytes."""
    dtype, array = held_bits(atom.val)
    held = compact(array)
    return dtype, array.shape, held.shape, np.ascontiguousarray(held).tobytes()


def repeats(value: np.ndarray, axis: int) -> bool:
    """Whether every entry of `value` along `axis` holds the same bits, by which -0.0 and 0.0 are two values:
    each entry read as its bytes (a view, no copy), each slice along the axis against the first, one at a
    time (a value that does not repeat told by its second), so no read holds more than a slice's comparison
    beside the value."""
    held = value.view(np.dtype((np.void, value.dtype.itemsize)))
    along = (slice(None),) * axis
    first = held[(*along, 0)]
    return all(np.array_equal(held[(*along, at)], first) for at in range(1, value.shape[axis]))


def compact(value: np.ndarray) -> np.ndarray:
    """`value` with each axis along which every entry holds the same bits one element long: the values it
    holds, each once, in its rank, which with its shape is the value (a broadcast of it). One form whatever
    holds the value, a broadcast's view or every entry written (a folded mask or fill): what a literal is
    keyed by (`literal_key`), folded arithmetic computes over and a constant's facts read
    (`dew._rime.algebra_proofs._held_values`). The axes a view repeats are read off its strides; every other
    is compared, bit for bit, over what is left."""
    value = np.asarray(value)

    def first(held: np.ndarray, axis: int) -> np.ndarray:
        return held[(slice(None),) * axis + (slice(0, 1),)]

    for axis, (stride, size) in enumerate(zip(value.strides, value.shape, strict=True)):
        if stride == 0 and size > 1:
            value = first(value, axis)
    for axis, size in enumerate(value.shape):
        if size > 1 and repeats(value, axis):
            value = first(value, axis)
    return value


def held_bits(value) -> tuple[Hashable, np.ndarray]:
    """A constant's dtype and the array of the bits it holds: a typed PRNG key's are its key data
    (`jax.random.key_data`), its dtype the key type itself, which is its implementation (two implementations
    may print one tag); any other value's its own, its dtype by name."""
    if typed_key(value):
        return value.dtype, np.asarray(jax.random.key_data(value))
    array = np.asarray(value)
    return str(array.dtype), array
