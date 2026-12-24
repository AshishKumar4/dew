"""Program fingerprints for the tuning store, and the graphs a measuring run may replay. The store
holds strings; the live measuring rank alone owns the graphs for the duration of settlement."""

import contextlib
import contextvars
import hashlib
from collections.abc import Hashable
from typing import NamedTuple

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jax_core

from dew import _cache, _facts
from dew.algebra.terms import equation_configs, opaque, parameter_key
from dew.nn import programs
from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import refusals


def fingerprint(closed) -> str:
    """The structural fingerprint of a program that is already traced, with its captured constants."""
    digest = hashlib.sha256()

    def update(*parts) -> None:
        digest.update(repr(parts).encode())

    def read(parameter) -> Hashable:
        # A parameter as the algebra pass keys it, an object no structural key reads by its type alone: the
        # same in every process (`terms.opaque`).
        return opaque(parameter_key(parameter))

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
    return "traced:" + digest.hexdigest()[:16]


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


class Admission(NamedTuple):
    """The live call's legal configs, actual programs, and derived choice, in the original trace context."""
    programs: dict[Hashable, str]
    derived: Hashable


class _Recipes(NamedTuple):
    target: targets.GpuTarget
    graphs: dict[str, jax_core.Jaxpr]
    epoch: object


_RECIPES: contextvars.ContextVar[_Recipes | None] = _cache.untraced(
    contextvars.ContextVar("tune_recipes", default=None))
@_facts.traced_fact
def _capture_epoch():
    owner = _RECIPES.get()
    return None if owner is None else owner.epoch


@_facts.traced_fact
def observing():
    # A held region that contains a tile-dependent launch needs fresh evidence in a different
    # measurement run. No unrelated hookless region reads this fact or gets a different trace key.
    from dew.nn.kernels.tuning import reads_picks

    _capture_epoch()
    return reads_picks()


@contextlib.contextmanager
def measuring(target: targets.GpuTarget | None):
    token = _RECIPES.set(None if target is None else _Recipes(target, {}, object()))
    try:
        yield
    finally:
        _RECIPES.reset(token)


def captures() -> bool:
    """Whether a run here measures the launches its traces make (`measuring`), which it reads off them."""
    return _RECIPES.get() is not None


def replay(digest: str):
    recipes = _RECIPES.get()
    return None if recipes is None else recipes.graphs.get(digest)


def bound_replays(admission: Admission | None):
    """Bind runnable candidates on the owner thread; compiler workers inherit no graph registry."""
    if admission is None:
        return {}
    return {config: jax_core.jaxpr_as_fun(graph) for config, digest in admission.programs.items()
            if (graph := replay(digest)) is not None}


def candidate(op, bucket, config):
    """`op`'s launch at `config` over the shapes `bucket` keys it by, traced with no mesh in context
    (`launches.priced_trace`). A plan reads a stored pick under its caller's mesh and the launch reads it
    again inside the map that runs it: both fingerprint one program."""
    from dew.nn.kernels import launches
    from dew.nn.kernels.templates import report

    configured = op.replace(config=config)
    specs, fill = programs.holes((bucket.args, bucket.kwargs), lambda x: isinstance(x, jax.ShapeDtypeStruct))

    def run(*arrays):
        args, kwargs = fill(list(arrays))
        return configured(*args, **kwargs)

    with generation.probing(), refusals.unblocked():
        # Trace the complete configured launch, including rewalks, deferred hooks and pulled products,
        # not merely the hook's nominal tile or the name carried by its kernel.
        return launches.priced_trace(report.reversed_run(run) if op.pulled else run, *specs)


def _captures_tracer(body):
    return any(isinstance(x, jax.core.Tracer) for x in body.consts) or any(
        _captures_tracer(sub) for eq in body.eqns for sub in jax_core.jaxprs_in_params(eq.params))


def admission(op, bucket, own) -> Admission:
    digests = {}
    recipes = _RECIPES.get()
    assumed = generation.assumption()
    hold = recipes is not None and (assumed is None or not assumed.interpreted) and (
        generation.gpu_target() == recipes.target)
    for config in bucket.autotuning_configs:
        if op.pinnable(own, op.completed(own, config)):
            closed = candidate(op, bucket, config)
            digest = digests[config] = fingerprint(closed)
            if (hold and recipes is not None and digest not in recipes.graphs
                    and not _captures_tracer(closed.jaxpr)):
                recipes.graphs[digest] = closed
    return Admission(digests, op.tuning_config(bucket.heuristics_config))
