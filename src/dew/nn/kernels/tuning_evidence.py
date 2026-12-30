"""Stored tuning fingerprints and the scope in which placement must be observed afresh."""

import contextlib
import contextvars
import hashlib
from collections.abc import Hashable

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import rime as _rime
from jax.extend import core as jax_core

from dew import _cache
from dew._keys import StatedFunctions, Unstated, equation_configs
from dew._records import scoped
from dew.nn import programs
from dew.nn.kernels import targets

_FINGERPRINT_DOMAIN = "dew.tuning_evidence.v1"


def _opaque_type(value) -> str:
    kind = type(value)
    return f"{kind.__module__}.{kind.__qualname__}"


def fingerprint(closed) -> str:
    """The structural fingerprint of a program that is already traced, with its captured constants."""
    digest = hashlib.sha256()

    def update(*parts) -> None:
        digest.update(repr(parts).encode())

    def read(parameter) -> Hashable:
        # A parameter canonicalized in Rime, any process-local object named by its type alone: the same in
        # every process.
        return _rime.canonical_parameter_key(
            parameter, domain=_FINGERPRINT_DOMAIN, resolve=_opaque_type,
            stated_functions=StatedFunctions, unstated=Unstated,
        )[0]

    def constants(values) -> None:
        for constant in values:
            if isinstance(constant, jax.core.Tracer):
                update("traced", constant.shape, str(constant.dtype))
            else:
                value = _host(constant)
                update("constant", str(_held_dtype(constant)), value.shape, str(value.dtype))
                digest.update(np.ascontiguousarray(value).tobytes())

    def walk(jaxpr: jax_core.Jaxpr) -> None:
        names: dict[jax_core.Var, int] = {}

        def bound(var: jax_core.Var) -> int:
            return names.setdefault(var, len(names))

        def atom(value) -> Hashable:
            if isinstance(value, jax_core.Literal):
                return "literal", str(value.aval), read(value.val)
            return bound(value)

        update("inputs", *((bound(var), str(var.aval)) for var in (*jaxpr.constvars, *jaxpr.invars)))
        for equation in jaxpr.eqns:
            context = equation.ctx
            # The configuration an equation evaluates and lowers under (a key's bits' construction): its
            # XLA metadata and the eqn-context configs' values, read by name (`equation_configs`); the fields
            # JAX 0.12.0 named (the compute type, threefry, the layout mode, size-one mesh axes), no others.
            named = equation_configs(context)
            update(equation.primitive.name, tuple(atom(value) for value in equation.invars),
                   tuple((bound(var), str(var.aval)) for var in equation.outvars),
                   read((named["compute_on_context_manager"], named["jax_threefry_partitionable"],
                         context.xla_metadata)),
                   read((str(named["layout_tracing_mode"]),
                         named["jax_remove_size_one_mesh_axis_from_type"])))
            for name, parameter in sorted(equation.params.items()):
                for inner in parameter if isinstance(parameter, (tuple, list)) else (parameter,):
                    # A Jaxpr carries its own constants on JAX 0.12 (ClosedJaxpr is its alias).
                    if isinstance(inner, jax_core.Jaxpr):
                        update("nested", name)
                        constants(inner.consts)
                        walk(inner)
                    else:
                        update(name, read(inner))
        update("outputs", *(atom(value) for value in jaxpr.outvars))

    constants(closed.consts)
    walk(closed.jaxpr)
    # Explicit v2 prefix for Rime-canonicalized parameter digests so legacy Python-walker `traced:` entries
    # in shared pick stores never collide and stay intact for older checkouts (`pick_store._partitioned`).
    return "traced:v2:" + digest.hexdigest()[:16]


def _host(value) -> np.ndarray:
    """An array constant's values on the host, as `program` reads them: a typed random key by its key data
    (its dtype names its implementation; no key converts to NumPy itself), extracted on this host
    (`programs.on_host`), whatever mesh the launch's trace holds."""
    if isinstance(value, jax.Array) and jnp.issubdtype(value.dtype, jax.dtypes.prng_key):
        with programs.on_host():
            return np.asarray(jax.random.key_data(value))
    return np.asarray(value)


def _held_dtype(value) -> np.dtype:
    """The dtype an array constant takes in a program (a NumPy array's canonical one: float64 is float32
    without x64), read without making an array of it."""
    if isinstance(value, jax.Array):
        return value.dtype
    return jax.dtypes.canonicalize_dtype(np.asarray(value).dtype)


_MEASURING = _cache.untraced(contextvars.ContextVar("measuring_kernels", default=False))


def measuring(target: targets.GpuTarget | None) -> contextlib.AbstractContextManager[None]:
    """A measurement needs a fresh trace of every launch, including those in cached stages."""
    return scoped(_MEASURING, target is not None)


def captures() -> bool:
    """Whether placement observes launches for measurement in this scope."""
    return _MEASURING.get()
