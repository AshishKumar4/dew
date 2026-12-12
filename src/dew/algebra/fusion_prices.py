"""The portable subset of GEMM fusion prices. Nothing that ran is stored here: only the
shape-only route analysis and its recorded facts. A region that holds a callable, an unknown
context or a fact the codec cannot re-ask is still weighed and shared in-process by `fusion`.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import jax
from jax._src import config as jax_config

from dew import _cache, _code, _facts
from dew.algebra import terms
from dew.nn.kernels import generation, targets, tuning
from dew.nn.kernels.templates import report

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from dew.algebra.fusion import Index, Region, RegionDecision


class _Unstated(Exception):
    """A price whose key or fact set is meaningful only in the process that traced it."""


def priced(index: Index, region: Region, identity: tuple, context: tuple,
           choose: Callable[[], RegionDecision]) -> RegionDecision:
    """Re-ask the facts of a sealed shape-only decision, or weigh it and keep those reads. The outer
    in-process hold observes the same reads whether the decision was traced or restored."""
    if _cache.ALGEBRA.value.checked or tuning.reads_picks():
        return choose()
    target = generation.gpu_target()
    before_names = len(jax_config.trace_context_names())
    key = _key(index, region, identity, context, target) if targets.capability(target.generation) else None
    if key is None or len(jax_config.trace_context_names()) != before_names:
        return choose()
    found = tuning.stored_choice(target.generation, key)
    if found is not None and (choice := _restored(found, region)) is not None:
        _log.debug("read a sealed fusion price for %s", target.device_kind)
        return choice
    with _cache.recording() as reads:
        choice = choose()
    if ((facts := _storable(reads)) is not None and choice.analysis is not None
            and len(jax_config.trace_context_names()) == before_names):
        tuning.store_choice(target.generation, key, (tuple(choice), facts))
    return choice


def _key(index: Index, region: Region, identity: tuple, context: tuple,
         target: targets.GpuTarget) -> str | None:
    def stated() -> tuple:
        if (run := stated_context(context)) is None:
            raise _Unstated
        # The whole code seal covers the selector, the algebra and the target's measured tables.
        return (_code.provenance_code(__name__, None), "fusion-region-price", _tokamax_code(),
                _structure(index, region, identity), run, _target(target))

    try:
        # This is evaluated lazily by the store only when the installation is sealed.
        return report._sealed_key(stated)
    except _Unstated as rejected:
        _log.debug("fusion price not keyed: %s", rejected)
        return None


@functools.cache
def _tokamax_code() -> str:
    """The installed selector code, including editable sources at the same distribution version."""
    import tokamax

    root = Path(tokamax.__file__).parent
    digest = hashlib.sha256()
    try:
        for source in sorted(path for path in root.rglob("*") if path.suffix in (".py", ".so")):
            digest.update(source.relative_to(root).as_posix().encode())
            digest.update(hashlib.sha256(source.read_bytes()).digest())
    except OSError as error:
        raise _Unstated from error
    return digest.hexdigest()


def _structure(index: Index, region: Region, identity: tuple) -> str:
    """The already typed region key, with JAX primitives by their binding and a gated epilogue by its
    activation kind. The gated epilogue's replay ignores the nested program of the marked call."""
    from dew.algebra import fusion, stored

    inputs, equations, outputs = identity
    portable = []
    primitives = stored._primitives()
    for place, (signature, operands, avals) in zip(region.replayed, equations, strict=True):
        equation = index.jaxpr.eqns[place]
        primitive = equation.primitive
        if (activation := fusion.activation_name(equation)) is not None:
            operator = ("gated epilogue", activation)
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
        portable.append((operator, operands, avals, place in region.prologue))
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
        return all(_plain_parameter(part) for entry in value.items() for part in entry)
    if isinstance(value, type):
        return value.__module__ in ("builtins", "jax.numpy", "ml_dtypes", "numpy")
    return isinstance(value, _PLAIN) and not callable(value)


def stated_context(context: tuple) -> str | None:
    """A kernel choice's context (`fusion.choice_context`: the derivation's and the trace's) as plain data
    another process states alike: the mesh, the target priced for by its rates, the numerics and the trace's
    portable state (`options.price_context`); None where any of it is held by identity."""
    from dew.nn.kernels.options import price_context

    derived, trace = context
    if (placed := price_context(_trace=trace)) is None:
        return None
    abstract, priced_for, *numerics = derived
    try:
        return _data((abstract, _target(priced_for), numerics, placed))
    except _Unstated as unstated:
        _log.debug("a kernel choice's context is held by identity: %s", unstated)
        return None


@functools.lru_cache(maxsize=32)
def _target(target: targets.GpuTarget) -> str:
    from dew.nn.kernels.templates.cost import rates

    capacity = (target.generation, target.device_kind, target.multiprocessors, target.shared_limit,
                target.memory, target.l2_bytes, target.clock_hz, target.loaded_clock_hz,
                target.triton_gemm_fusions, target.reference_workspace, target.compile_topology)
    timing = (target.launch_seconds, target.handoff_seconds, target.kernel_step_seconds,
              target.product_latency, target.barrier_seconds, target.copy_latency,
              target.fixed_seconds, target.step_seconds)
    throughput = tuple(rates(target, device=on_device)._asdict() for on_device in (False, True))
    return _data((capacity, timing, throughput))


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
        if isinstance(part, jax.Array) or (callable(part) and not isinstance(part, type)):
            raise _Unstated
        if isinstance(part, Mapping):
            pending.extend(x for entry in part.items() for x in entry)
        elif isinstance(part, (list, tuple, set, frozenset)):
            pending.extend(part)
        elif dataclasses.is_dataclass(part) and not isinstance(part, type):
            fields = (field.name for field in dataclasses.fields(part))
            pending.extend(getattr(part, name) for name in fields if hasattr(part, name))
    if (key := terms.plain_key(value)) is None:
        raise _Unstated
    return repr(key)


def _reader(name: str, args: tuple) -> Callable | None:
    """The facts the shape-only trace may save, JAX's settings a launch's derivation reads among them
    (`base.SETTINGS`, row 15691: since they were facts, a price reading them was never kept) and the kernel
    choices a weighing reads (`generation.kernel_named`, a choice by its name); an unknown reader remains
    process-local."""
    from dew.nn import precision
    from dew.nn.kernels.templates import base

    for reader, arg in ((report.refusals_of, str), (generation.kernel_named, str),
                        (precision.wide_cpu_arithmetic, None), (generation.cutlass_built, None),
                        (generation.gpu_placed, None), *((setting, None) for setting in base.SETTINGS)):
        arity = (arg is None and not args) or (arg is str and len(args) == 1 and isinstance(args[0], str))
        if name == f"{reader.__module__}.{reader.__qualname__}" and arity:
            return reader
    return None


def _storable(reads: _facts.Facts) -> tuple | None:
    stored = []
    try:
        for key, (_, answer) in reads.items():
            match key:
                case (str(name), (tuple() as args, ())):
                    if _reader(name, args) is not None:
                        # A kernel choice's name as itself (`generation.Choice` is a string's enum).
                        stored.append((name, tuple(str(arg) if isinstance(arg, str) else arg for arg in args),
                                       _data(answer)))
                        continue
            return None
    except _Unstated as rejected:
        _log.debug("fusion price facts not kept: %s", rejected)
        return None
    return tuple(sorted(stored))


def _restored(found: tuning.Rebuilt, region: Region) -> RegionDecision | None:
    """`found`'s decision for `region` where each fact its weighing read answers as it did, re-asked under the
    x64 setting the weighing read them under (`fusion.weighed_widths`: a float32 region's x64 is off whatever
    the process's, row 15711)."""
    from dew.algebra.fusion import Candidate, RegionDecision, weighed_widths
    from dew.nn.kernels.fused_gemm import Analysis

    match found:
        case ((bool(taken), bool(launchable), bool(launched), Analysis() as analysis,
               (Candidate() | None) as candidate), tuple() as reads):
            pass
        case _:
            return None

    with _cache.recording(alone=True) as checked, weighed_widths(region):
        try:
            for fact in reads:
                match fact:
                    case (str(name), tuple() as args, str(expected)):
                        reader = _reader(name, args)
                        if reader is not None and _data(_facts.stated(reader(*args))) == expected:
                            continue
                return None
        except (_Unstated, TypeError, ValueError) as rejected:
            _log.debug("stored fusion facts unreadable: %s", rejected)
            return None
    _facts.replay(checked)
    return RegionDecision(taken, launchable, launched, analysis, candidate)
