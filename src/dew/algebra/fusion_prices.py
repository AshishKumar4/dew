"""The portable subset of GEMM fusion prices. Nothing that ran is stored here: only the
shape-only route analysis and its recorded facts. A region that holds a callable, an unknown
context or a fact the codec cannot re-ask is still weighed and shared in-process by `fusion`.
"""

from __future__ import annotations

import contextvars
import dataclasses
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import jax

from dew import _cache, _code, _facts
from dew.algebra import terms
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import report

if TYPE_CHECKING:
    from dew.algebra.fusion import Index, Region, RegionDecision


class _Unstated(Exception):
    """A price whose key or fact set is meaningful only in the process that traced it."""


def kept(index: Index, region: Region, identity: tuple, context: tuple,
         choose: Callable[[], RegionDecision]) -> RegionDecision:
    """Re-ask the facts of a sealed shape-only decision, or weigh it and keep those reads. The outer
    in-process hold observes the same reads whether the decision was traced or restored."""
    if tuning.reads_picks():
        return choose()
    target = generation.gpu_target()
    key = _key(index, region, identity, context, target)
    if key is None:
        return choose()
    found = tuning.stored_choice(target.generation, key)
    if found is not None and (choice := _restored(found)) is not None:
        return choice
    with _cache.recording() as reads:
        choice = choose()
    if (facts := _storable(reads)) is not None:
        tuning.store_choice(target.generation, key, (tuple(choice), facts))
    return choice


def _key(index: Index, region: Region, identity: tuple, context: tuple,
         target: generation.GpuTarget) -> str | None:
    from dew.algebra.derive import ALGEBRA

    def stated() -> tuple:
        # The whole code seal covers the selector, the algebra and the target's measured tables.
        return (_code.provenance_code(__name__, None), "fusion-region-price",
                _structure(index, region, identity), _context(context), _target(target))

    if ALGEBRA.value.checked or ALGEBRA.value.dev:
        return None
    try:
        # This is evaluated lazily by the store only when the installation is sealed.
        return report._sealed_key(stated)
    except _Unstated:
        return None


def _structure(index: Index, region: Region, identity: tuple) -> str:
    """The already typed region key, with JAX primitives by their binding and a gated epilogue by its
    activation kind. The gated epilogue's replay ignores the nested program of the marked call."""
    from dew.algebra import fusion, stored

    inputs, equations, outputs = identity
    portable = []
    primitives = stored._primitives()
    for place, (signature, operands, results) in zip(region.replayed, equations, strict=True):
        equation = index.jaxpr.eqns[place]
        primitive = equation.primitive
        if fusion._activation(equation, fusion._shape(equation.outvars[0])):
            operator = ("gated epilogue", equation.params["kind"].name)
        elif primitives.get(primitive.name) is primitive:
            # No bound call or dynamic parameter can run external code on a restored price.
            if any(not _plain_parameter(p) for p in equation.params.values()):
                raise _Unstated
            params = signature[1]
            if signature[0] is primitive:
                operator = (primitive.name, params)
            else:  # A dot or conversion whose equation also states its placement admission.
                operator = (primitive.name, signature[0][1], params)
        else:
            raise _Unstated
        portable.append((operator, operands, results, place in region.prologue))
    signature = (inputs, tuple(portable), outputs)
    pending = [signature]
    while pending:
        part = pending.pop()
        if isinstance(part, tuple):
            if part and part[0] in ("object", "function"):
                raise _Unstated
            pending.extend(part)
        elif type(part) not in (type(None), bool, int, float, str, bytes):
            raise _Unstated
    # The components are already normalized (literal bytes included), so do not re-key them.
    return repr(signature)


def _plain_parameter(value) -> bool:
    """Bound equation parameters do not contain executable objects, captured arrays, or nested calls."""
    from dew.algebra.stored import _PLAIN

    if isinstance(value, (tuple, list, set, frozenset)):
        return all(map(_plain_parameter, value))
    if isinstance(value, Mapping):
        return all(_plain_parameter(part) for item in value.items() for part in item)
    return (isinstance(value, _PLAIN) and not callable(value)
            or isinstance(value, type) and value.__module__ in ("builtins", "jax.numpy", "ml_dtypes", "numpy"))


_DEFAULT = contextvars.Context()
_MISSING = object()


def _target(target: generation.GpuTarget) -> str:
    from dew.nn.kernels.templates.cost import rates

    capacity = (target.generation, target.device_kind, target.multiprocessors, target.shared_limit,
                target.memory, target.l2_bytes, target.clock_hz, target.loaded_clock_hz)
    timing = (target.launch_seconds, target.handoff_seconds, target.kernel_step_seconds, target.product_latency,
              target.barrier_seconds, target.copy_latency)
    throughput = tuple(rates(target, device=on_device)._asdict() for on_device in (False, True))
    return _data((capacity, timing, throughput))


def _context(context: tuple) -> str:
    """The process key's same live state, keeping only explicitly named non-default contexts. A
    ContextVar's label is not an identity: an unrelated variable of the same name cannot stand for it."""
    from dew.algebra import fusion
    from dew.nn.kernels import options

    derived, (trace, refusals) = context
    traced, mesh, sharding, variables, axes, environ, deterministic = trace
    permitted = {fusion.LOWERED_AS_REWRITTEN, options._COMPILED_WITH, options._PASSING,
                 report._CERTIFYING, report._TARGETED, report._PULLED, report._FORM,
                 report._FOR_DEVICES, report._KERNELS_READ}
    stated = []
    for variable, value in variables:
        if (default := _DEFAULT.run(variable.get, _MISSING)) is value:
            continue
        if variable not in permitted:
            raise _Unstated
        stated.append((variable.name, value))
    abstract, target, *numerics = derived
    return _data((abstract, _target(target), numerics, traced, mesh, sharding, tuple(stated), axes, environ,
                  deterministic, refusals))


def _data(value) -> str:
    """Canonical spelling of plain typed state; a callable's qualified name by itself would not
    constitute a statement of its execution. Array values can hold device data: never fetch them."""
    pending = [value]
    visited = set()
    while pending:
        part = pending.pop()
        if id(part) in visited:
            continue
        visited.add(id(part))
        if isinstance(part, jax.Array) or callable(part) and not isinstance(part, type):
            raise _Unstated
        if isinstance(part, Mapping):
            pending.extend(x for entry in part.items() for x in entry)
        elif isinstance(part, (list, tuple, set, frozenset)):
            pending.extend(part)
        elif dataclasses.is_dataclass(part) and not isinstance(part, type):
            pending.extend(getattr(part, field.name) for field in dataclasses.fields(part) if hasattr(part, field.name))
    if (key := terms.plain_key(value)) is None:
        raise _Unstated
    return repr(key)


def _reader(name: str, args: tuple) -> Callable | None:
    """The stated readers of a GEMM region's choice. Runtime facts outside this list
    it remain in-process rather than guessing how to re-ask a closure."""
    from dew.nn import precision
    from dew.nn.kernels import options

    for reader, arg in ((report.refusals_of, str), (precision.wide_cpu_arithmetic, None),
                        (options.rule_sets, None)):
        if name == f"{reader.__module__}.{reader.__qualname__}":
            if (arg is None and not args) or (arg is str and len(args) == 1 and type(args[0]) is str):
                return reader
    return None


def _storable(reads: _facts.Facts) -> tuple | None:
    stored = []
    try:
        for (name, (args, named)), (_, answer) in reads.items():
            if named or _reader(name, args) is None:
                return None
            stored.append((name, args, _data(answer)))
    except _Unstated:
        return None
    return tuple(sorted(stored))


def _restored(found) -> RegionDecision | None:
    from dew.algebra.fusion import RegionDecision
    from dew.nn.kernels.fused_gemm import Analysis

    match found:
        case ((bool(taken), bool(launchable), bool(launched), None | Analysis() as analysis), tuple(reads)):
            pass
        case _:
            return None
    for fact in reads:
        match fact:
            case (str(name), tuple(args), str(expected)):
                if (reader := _reader(name, args)) is None:
                    return None
                try:
                    if _data(_facts.stated(reader(*args))) != expected:
                        return None
                except _Unstated:
                    return None
            case _:
                return None
    if analysis is not None:
        try:
            routes = (None if route is None else dataclasses.replace(route, choice=generation.Choice(route.choice))
                      for route in (analysis.epilogue, analysis.prologue, analysis.launch))
            epilogue, prologue, launch = routes
        except (AttributeError, TypeError, ValueError):
            return None
        analysis = dataclasses.replace(analysis, epilogue=epilogue, prologue=prologue, launch=launch)
    return RegionDecision(taken, launchable, launched, analysis)
