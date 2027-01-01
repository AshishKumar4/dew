"""Shared emitter, runtime capability check, and math/dtype utilities for `rime.*` composites."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import enum
import functools
import json
import logging
import math
import types
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import rime as _rime
from jax import lax
from jax._src import util as jax_util
from jax.core import ShapedArray
from jax.experimental.xla_metadata import set_xla_metadata

from dew import _cache, _facts
from dew._records import scoped

if TYPE_CHECKING:
    from rime._rime import XlaCompositePlanDict

type CompositeOut = jax.Array | tuple[jax.Array, ...]

_log = logging.getLogger(__name__)

SCHEMA = _rime.xla_composite_schema()
"""Rime's statement of every composite it lowers (`rime.xla_composite_schema`), the one statement of each
wire fact: each composite's attributes, the version, the dtype tags, a scan's default threads and items each,
a recurrence chunk's dimension quantum and attention dropout's hash domain and threshold scale. Dew reads
them here and states none of its own."""

COMPOSITE_VERSION: int = SCHEMA["version"]

FORMED: frozenset[str] = frozenset(
    name for name, composite in SCHEMA["composites"].items()
    if any(attribute["name"] == "accurate" for attribute in composite["attrs"]))
"""The composites whose launches take the run's forms, those Rime's schema states an `accurate` attribute of:
each one's `accurate` the run's where its emitter states none (`_formed`)."""

type AttrInput = bool | int | float | str | tuple[int, ...] | list[int] | None


def _normalize_attr(value: AttrInput) -> bool | int | float | str | tuple[int, ...] | None:
    """Coerce a Python attribute value to an MLIR-supported `ParseCompositeAttrs` type."""
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, (tuple, list)):
        return tuple(int(v) for v in value)
    raise TypeError(f"Unsupported Rime composite attribute type: {type(value).__name__}")


class Quote(NamedTuple):
    """Admission and predicted duration for the same emitted calls.

    The duration is unknown if any launch is unpriced or declined.
    """
    reason: str | None
    seconds: float | None

    def beats(self, other: Quote) -> bool:
        """Prefer an admitted call with a lower known price. Ties keep the incumbent."""
        return self.reason is None and (other.reason is not None or (
            self.seconds is not None and (other.seconds is None or self.seconds < other.seconds)))


@dataclasses.dataclass
class _Planning:
    """An open planner (`planned`): the target it plans for and the planner's answer on each composite traced
    within it, its prices among them, replayed with the span that asked for them; `apart` where a marked span
    traces within it (`_planning_apart`), whose trace is taken again outside any planner, so each composite in
    it is its decomposition's value, not a probe's placeholder; `launched` where a price traces within it
    (`launch_prices`), each composite its launch, its verdict stated on its results."""

    target_sm: str
    verdicts: list[tuple[str, Quote]] = dataclasses.field(default_factory=list)
    apart: bool = False
    launched: bool = False


def _planning_apart(planning: _Planning) -> _Planning:
    """A fresh planner for the same target: what a trace collecting apart within one holds (`_PLANNING`), a
    marked span's, which `Recorded.replay` takes again as the program's own."""
    return _Planning(planning.target_sm, apart=True, launched=planning.launched)


_PLANNING: contextvars.ContextVar[_Planning | None] = _cache.collecting(
    _cache.untraced(contextvars.ContextVar("rime_planning", default=None)), "verdicts", apart=_planning_apart)
"""The open planner (`planned`), a collection a trace adds verdicts to (`_cache.collecting`): a marked span
traced within it collects apart and adds its composites' verdicts again wherever it is taken
(`dew.nn.derivatives.Recorded.replay`), held for the target it read (`planning_target`)."""


@_facts.traced_fact
def planning_target() -> str | None:
    """The target the open planner plans for (`planned`), None outside one: a fact a composite reads as it
    asks the planner of itself (`_emitted`), so a span held with the verdicts it collected for one target is
    taken for another's planner only once traced again there."""
    planning = _PLANNING.get()
    return None if planning is None else planning.target_sm


@_facts.traced_fact
def planning_launches() -> bool:
    """Whether the open planner traces each composite as its launch (`launch_prices`), not as a probe's
    placeholder: a fact a composite reads as it asks the planner of itself (`_emitted`), so a span held from
    one's trace is taken for the other's only once traced again there."""
    planning = _PLANNING.get()
    return planning is not None and planning.launched


@contextlib.contextmanager
def launch_prices(target_sm: str) -> Iterator[None]:
    """Within the block, each Rime launch traced for one target as itself, its composite reading and making
    the program's own values, its planner's verdict on it stated on its results (`PRICED`) where a probe's
    placeholder (`_plans`) would stand: a price of the launches the program keeps live reads their verdicts
    off them (`stated_quote`), a launch the planner declines traced all the same, its verdict why."""
    planning = _Planning(target_sm, launched=True)
    with _facts.answering(planning_target, planning_launches), scoped(_PLANNING, planning):
        yield


PRICED = "dew_rime_quote"
"""The frontend attribute a launch traced for a price (`launch_prices`) states its planner's verdict by: its
name, why the planner declines it (null where it takes it) and its seconds (null where it states none),
JSON."""


def stated_quote(tag: Mapping[str, str]) -> tuple[str, Quote] | None:
    """The launch and the planner's verdict on it a value's tag states (`PRICED`), None where it states
    none."""
    if PRICED not in tag:
        return None
    name, reason, seconds = json.loads(tag[PRICED])
    return name, Quote(reason, seconds)


@contextlib.contextmanager
def _plans(target_sm: str) -> Iterator[list[tuple[str, Quote]]]:
    """Collect the plans of the launches traced in the block for one target, keeping the target fact local
    to it: what a probe quotes (`quoted`), each launch a placeholder of its results' types."""
    planning = _Planning(target_sm)
    with _facts.answering(planning_target), scoped(_PLANNING, planning):
        yield planning.verdicts


@contextlib.contextmanager
def planned(target_sm: str) -> Iterator[list[tuple[str, str | None]]]:
    """Report each composite's admission after tracing the block under the target's planner."""
    verdicts = []
    with _plans(target_sm) as calls:
        yield verdicts
    verdicts.extend((name, plan.reason) for name, plan in calls)


def _probe(target_sm: str, launch: Callable, *operands) -> Quote:
    with _plans(target_sm) as calls:
        # A fresh wrapper keeps the probe separate from the caller's JIT trace.
        jax.eval_shape(lambda *ops: launch(*ops), *operands)
    return quoted(calls)


def quoted(calls: list[tuple[str, Quote]]) -> Quote:
    """The verdict and duration of the launches a trace planned (`_plans`) or a price's program keeps live
    (`stated_quote`): none traced, the reasons any refused, no price where any states none, else their
    seconds summed."""
    if not calls:
        return Quote("no composite", None)
    refused = [f"{name}: {plan.reason}" for name, plan in calls if plan.reason is not None]
    if refused:
        return Quote("; ".join(refused), None)
    total = 0.0
    for _, plan in calls:
        if plan.seconds is None:
            return Quote(None, None)
        total += plan.seconds
    return Quote(None, total)


def declined(target_sm: str, launch: Callable, *operands) -> str | None:
    """Why the target declines the composites traced by `launch` at these operands."""
    return _probe(target_sm, launch, *operands).reason


@dataclasses.dataclass(frozen=True)
class Launch:
    """A call's launches as Rime's planner is asked of them (`verdict`): `run`, a function of the module
    making them, at the call's `operands` (each array's shape and dtype, `launch`) and its static `attrs`. A
    call's case holds it, so its selector asks the planner of the very launches its dispatch makes
    (`rows_dispatch.rime_kernel`)."""

    run: Callable
    operands: tuple
    attrs: tuple[tuple[str, Any], ...] = ()

    def declined(self, sm: str) -> str | None:
        """Why Rime's planner declines the launches on `sm` (`verdict`); None where it takes them."""
        return verdict(sm, (self.run, self.attrs), functools.partial(self.run, **dict(self.attrs)),
                       *self.operands)


def unplaced(operand):
    """An array or abstract value as Rime's planner reads it: shape, dtype, and weak type alone."""
    return _unplaced(jax.typeof(operand) if isinstance(operand, _ARRAYS) else operand)


def launch(run: Callable, *operands, **attrs) -> Launch:
    """`run(*operands, **attrs)`'s launches as Rime's planner is asked of them (`Launch`), each array operand
    (a tracer, an abstract value) at its shape, dtype and weak type alone (`unplaced`): a dispatch launches
    a shard's whole rows each (a rows family's map), whose launches a planner reads at their rows' widths
    and dtypes, so they are planned unplaced, never traced under a mesh's placement of the call's (an
    Explicit axis splitting its rows, which a launch's flattening of them cannot keep)."""
    return Launch(run, tuple(unplaced(operand) for operand in operands), tuple(sorted(attrs.items())))


def _unplaced(operand):
    """An abstract value (`_ABSTRACT`: a struct, a tracer's aval) as Rime's planner is asked of it, a struct
    at its shape, dtype and weak type alone; any other operand as it is."""
    if isinstance(operand, _ABSTRACT):
        return jax.ShapeDtypeStruct(operand.shape, operand.dtype, weak_type=operand.weak_type)
    return operand


def verdict(sm: str, asked, launch: Callable, *operands) -> str | None:
    """The admission part of the cached planner quote."""
    return quote(sm, asked, launch, *operands).reason


_GENERATION_MOD = None
_OPTIONS_VALUES_MODS = None
_ROWS_DISPATCH_MOD = None
_DERIV_DEPS = None
_WORK_ATTRS = None
_VARYING_LIKE = None
_CONVERT_ELEMENT_TYPE = None


def _generation_mod():
    global _GENERATION_MOD
    if _GENERATION_MOD is None:
        from dew.nn.kernels import generation

        _GENERATION_MOD = generation
    return _GENERATION_MOD


def _options_values():
    global _OPTIONS_VALUES_MODS
    if _OPTIONS_VALUES_MODS is None:
        from dew.nn.kernels import options, value_json

        _OPTIONS_VALUES_MODS = (options, value_json)
    return _OPTIONS_VALUES_MODS


def _rows_dispatch():
    global _ROWS_DISPATCH_MOD
    if _ROWS_DISPATCH_MOD is None:
        from dew._rime import rows_dispatch

        _ROWS_DISPATCH_MOD = rows_dispatch
    return _ROWS_DISPATCH_MOD


def _deriv_deps():
    global _DERIV_DEPS
    if _DERIV_DEPS is None:
        from dew.nn.derivative_kinds import KernelGlue
        from dew.nn.derivatives import contracted, declared_tangent, seal_span
        from dew.nn.kernels.outputs import OUTPUT_DIMS

        _DERIV_DEPS = (KernelGlue, contracted, declared_tangent, seal_span, OUTPUT_DIMS)
    return _DERIV_DEPS


def _work_attrs():
    global _WORK_ATTRS
    if _WORK_ATTRS is None:
        from dew.telemetry.instrumentation import BOUNDED, HARDWARE_FLOPS, MODEL_FLOPS, UNSIZED

        _WORK_ATTRS = (BOUNDED, HARDWARE_FLOPS, MODEL_FLOPS, UNSIZED)
    return _WORK_ATTRS


def _varying_like():
    global _VARYING_LIKE
    if _VARYING_LIKE is None:
        from dew.nn.sharding import varying_like

        _VARYING_LIKE = varying_like
    return _VARYING_LIKE


def _convert_element_type_fn():
    global _CONVERT_ELEMENT_TYPE
    if _CONVERT_ELEMENT_TYPE is None:
        from jax._src.lax.lax import _convert_element_type

        _CONVERT_ELEMENT_TYPE = _convert_element_type
    return _CONVERT_ELEMENT_TYPE


def quote(sm: str, asked, launch: Callable, *operands) -> Quote:
    """Rime's verdict and duration for the exact launches traced at the call's operands: one trace of a call's
    launches for every call alike in a process (a model's layers of one shape, its forward and its dispatch's
    own route), by its key (`verdict_key`: `sm`, the context a trace reads, `asked` and the operands' types,
    each abstract one probed as it is keyed, unplaced: `_unplaced`), held beside the facts its trace read
    (`_facts.recording`, a quantized model's rule at the layer among them), so it is taken again only where
    each answers as it did (`_facts.still`), and those facts read again where it is (`_facts.replay`). The
    probe's routes are its own (`generation.routes(alone=True)`): its decisions (a prologue's norm) no caller
    runs. The one cache of the planner's verdicts."""
    return held_verdict(sm, asked, operands, lambda unplaced: _probe(sm, launch, *unplaced))


def held_verdict[Found](sm: str, asked, operands: tuple, compute: Callable[[tuple], Found]) -> Found:
    """`compute(operands)` (each abstract operand unplaced, `_unplaced`) for every call alike in a process, by
    its key (`verdict_key`: `sm`, the context a trace reads, `asked` and the operands' types), held beside the
    facts it read (`_facts.recording`), so it is computed again only where each answers as it did
    (`_facts.still`), and those facts read again where it is (`_facts.replay`); its trace's routes its own
    (`generation.routes(alone=True)`): decisions no caller runs. The one cache of what a trace of a call's
    launches states: a quote of them (`quote`), or of them and the work around them (`dew.nn.kernels.
    launches.mixed_seconds`)."""
    generation = _generation_mod()
    operands = (tuple(_unplaced(op) for op in operands)
                if all(op is None or isinstance(op, (_ABSTRACT, _ARRAYS, _PLAIN)) for op in operands)
                else jax.tree.map(_unplaced, operands))
    place, held = verdict_key(sm, (asked, operands))
    for found, reads, _ in _VERDICTS.get(place, ()):
        if _facts.still(reads):
            _facts.replay(reads)
            return found
    with _facts.recording() as reads, generation.routes(alone=True):
        found = compute(operands)
    _VERDICTS.setdefault(place, []).append((found, _facts.copied(reads), held))
    return found


_VERDICTS: dict[Hashable, list[tuple[Any, _facts.Facts, tuple]]] = {}
"""What traces of calls' launches state by their key (`held_verdict`): a quote or a mixed price, each beside
the facts its trace read and the objects its key names by identity, which the entry holds so that no other
takes their ids."""


def verdict_key(sm: str, asked) -> tuple[Hashable, tuple]:
    """The key of Rime's planner's verdict on a call (`verdict`): its target `sm`, the context a trace reads
    (`options.trace_context`, a launch's: the GPU assumed, the mesh, the run's numerics among it), and what
    the planner traces of the call (`asked`) as a hook's trace is keyed (`value_json.held_key`: a field hook
    by its fields), each array in it by its type (a tracer's, its placement among it), an abstract value by
    its shape, dtype and weak type alone however it is stated (a struct, a tracer's aval: one call probed
    under both asks once), each scalar as it is, a function by what it computes (its code, its defaults and
    what it closes over, each keyed so: a launch a call builds anew, closing over its statics, keyed alike for
    every call alike), a partial by its function and arguments, a dataclass by its fields' keys, and any other
    leaf by its identity; the objects keyed by identity returned apart."""
    options, value_json = _options_values()

    held: list = []
    parted: dict[int, Hashable | None] = {}

    def by_parts(leaf) -> Hashable:
        # A function, a partial or a dataclass (a call's static facts, built anew at each call: a mixed read's
        # `_Read`) by what it is (its code, a partial's function, a dataclass's type) and its parts' structure
        # (a dict's keys among it) beside each part's key; one reaching itself (a recursive closure) keyed
        # there by its identity.
        at = id(leaf)
        if at in parted:
            if (found := parted[at]) is None:
                held.append(leaf)
                return "held", at
            return found
        parted[at] = None
        if isinstance(leaf, functools.partial):
            named, parts = abstract(leaf.func), (leaf.args, leaf.keywords)
        elif isinstance(leaf, types.FunctionType):
            cells = tuple(cell.cell_contents for cell in leaf.__closure__ or ())
            named, parts = leaf.__code__, (leaf.__defaults__, leaf.__kwdefaults__, cells)
        else:
            named, parts = type(leaf), tuple(getattr(leaf, field.name) for field in dataclasses.fields(leaf))
        leaves, shape = jax.tree.flatten(parts)
        found = parted[at] = named, shape, tuple(abstract(each) for each in leaves)
        return found

    def abstract(leaf):
        if isinstance(leaf, _ARRAYS):
            return jax.typeof(leaf)
        if isinstance(leaf, _ABSTRACT):
            return "abstract", tuple(leaf.shape), jnp.dtype(leaf.dtype), leaf.weak_type
        if isinstance(leaf, (types.FunctionType, functools.partial)):
            return by_parts(leaf)
        if isinstance(leaf, _PLAIN) or callable(leaf):
            return leaf
        if dataclasses.is_dataclass(leaf) and not isinstance(leaf, type):
            return by_parts(leaf)
        held.append(leaf)
        return "held", id(leaf)

    keyed = value_json.held_key(jax.tree.map(abstract, asked), held)
    return (sm, options.trace_context(facts_apart=True, launch=True), keyed), tuple(held)


_ARRAYS = (jax.Array, np.ndarray)
"""The leaves a verdict's key holds by their type (`verdict_key`): arrays, a tracer among them."""

_ABSTRACT = (jax.ShapeDtypeStruct, ShapedArray)
"""The abstract values a verdict's key holds by their shape, dtype and weak type (`verdict_key`): a launch's
operands planned unplaced (`launch`), stated as a struct by one caller and as a tracer's aval by another."""

_PLAIN = (np.generic, np.dtype, bool, int, float, complex, str, bytes, enum.Enum)
"""The leaves a verdict's key holds as they are (`verdict_key`): a scalar, a dtype, a name."""


def declined_here(launch: Callable, *operands) -> str | None:
    """Why the active target cannot run this launch, if anything."""
    return quote_here(launch, *operands).reason


def quote_here(launch: Callable, *operands) -> Quote:
    """Quote a launch against the active target and its actual hardware limits."""
    if (sm := _rows_dispatch().target_sm()) is None:
        return Quote("no target names Rime's GPU", None)
    return quote(sm, launch, launch, *operands)


class CompositeDeclined(RuntimeError):
    """Rime's planner declined a composite traced for a CUDA target (`_emitted`), which XLA would
    otherwise inline silently as its plain-JAX decomposition."""

    def __init__(self, name: str, target_sm: str, reason: str):
        self.name = name
        self.target_sm = target_sm
        self.reason = reason
        super().__init__(f"{name} declined on {target_sm}: {reason}")


_MEANING: contextvars.ContextVar[bool | None] = contextvars.ContextVar("rime_meaning", default=None)
"""Whether `_emitted` runs each composite's portable decomposition directly (`meaning`): explicit routes
such as `attention_kernels.BLOCKWISE` that deliberately walk a declined composite's meaning in XLA. A trace's
key states it (`dew.nn.kernels.options.trace_context`), so a marked span traced within it is held apart
from one traced outside."""


def meaning() -> contextlib.AbstractContextManager[None]:
    """Run every Rime composite traced within as its portable decomposition (`_emitted`), bypassing
    Rime's planner and `CompositeDeclined` for explicit callers whose route intentionally walks the
    decomposition (e.g. `attention_kernels.BLOCKWISE`)."""
    return scoped(_MEANING, value=True)


def in_meaning() -> bool:
    """Whether tracing is currently inside `meaning()`."""
    return bool(_MEANING.get())


def _verdict(plan: XlaCompositePlanDict) -> str | None:
    """The planner's reason for refusing a composite's `plan` (`_plan_of`); None where it takes it."""
    return None if plan["admitted"] else (plan["reason"] or "declined")


class Work(NamedTuple):
    """A launch's work as its composite states it (`WorkRule`), which Dew's FLOP count reads its custom call
    by (`instrumentation.MODEL_FLOPS`, `HARDWARE_FLOPS`, `BOUNDED`; `StepFlops`): the model's FLOPs, the
    hardware's (the model's and what it recomputes), and whether those are the most its data takes, not its
    count (a grouped product's, whose groups' sizes are data)."""

    model: float
    hardware: float
    bounded: bool


type WorkRule = Callable[..., Work]
"""The work a composite's launch states (`Work`) from its decomposition and its operands' types, its
attributes its keywords as its decomposition takes them. Raises `dew.nn.flops.MissingFlopsCount` where it
cannot state it, the launch then unsized."""


ZERO_WORK = Work(0.0, 0.0, bounded=False)
"""Work for composites whose decomposition performs no matrix products or convolutions (`zero_work`)."""


def zero_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...],
              **attrs: AttrInput) -> Work:
    """O(1) `WorkRule` for composites with zero dot/conv FLOPs, avoiding a `jax.make_jaxpr` CPU trace."""
    del decomposition, operands, attrs
    return ZERO_WORK


def products_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...],
                  **attrs: AttrInput) -> Work:
    """A launch's work as its decomposition's products (`dew.nn.flops.traced_flops`), model and hardware: the
    arithmetic XLA inlines in its place, so a step counts a launch as it counted that (a GEMM's, a
    convolution's, a recurrence's chunks', a rows composite's none)."""
    from dew.nn.flops import traced_flops

    jax.monitoring.record_event("/dew/composite/products_work")
    flops = traced_flops(functools.partial(decomposition, **attrs), *operands)
    return Work(flops, flops, bounded=False)


def bounded_products_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...],
                          **attrs: AttrInput) -> Work:
    """`products_work`, the most a launch's data takes: its decomposition's products over every row its
    operands hold, of which its data (a grouped product's groups' sizes, a decode's cached lengths) runs
    some."""
    return products_work(decomposition, operands, **attrs)._replace(bounded=True)


def _emit[T](name: str, decomposition: Callable[..., T], *args: jax.Array, **attrs: AttrInput) -> T:
    """Emit a version-1 `stablehlo.composite` op with normalized attributes, its value the composite's (Rime's
    launch where the lowering takes it) and its tangent its decomposition's (`declared_tangent`): every
    transformation differentiates the meaning the launch holds to, whatever stages the call (a jit's, a
    remat's), and reverse mode transposes that tangent; its launch's work its decomposition's products
    (`products_work`). Within `planned`, its decomposition and the planner's verdict on it instead."""
    return _emitted(name, decomposition, products_work, args, attrs)


def _emit_inlined[T](name: str, decomposition: Callable[..., T], inlined: Callable[..., T], *args: jax.Array,
                     work: WorkRule = products_work, **attrs: AttrInput) -> T:
    """`_emit`, whose value XLA runs as `inlined` computes it where Rime leaves a CUDA launch to it: the
    decomposition's, in fewer launches. The decomposition stays what every derivative is of."""
    return _emitted(name, decomposition, work, args, attrs, inlined=inlined)


def _emit_working[T](name: str, decomposition: Callable[..., T], work: WorkRule, *args: jax.Array,
                     **attrs: AttrInput) -> T:
    """`_emit`, its launch's work as `work` states it (`Work`): a composite whose decomposition's products
    are not its launch's work (an attention's walk of the square, a grouped weight gradient's once a group)
    or are the most its data takes."""
    return _emitted(name, decomposition, work, args, attrs)


@functools.lru_cache(maxsize=1024)
def _declared_composite(
    name: str,
    decomposition: Callable,
    body: Callable,
    clean_entries: tuple[tuple[str, type, bool | int | float | str | tuple[int, ...]], ...],
    stated_entries: tuple[tuple[str, str], ...],
) -> Callable:
    """Build and cache the `declared_tangent` wrapper for one `(name, decomposition, body, attrs, metadata)`
    so repeated layer emissions reuse one immutable `launched` closure instead of allocating fresh wrappers
    and re-digesting them on every call."""
    kernel_glue, contracted, declared_tangent, seal_span, _ = _deriv_deps()
    clean = types.MappingProxyType({key: attr for key, _, attr in clean_entries})
    stated = types.MappingProxyType(dict(stated_entries))
    composite = lax.composite(body, name=name, version=COMPOSITE_VERSION)

    def meaning(*operands: jax.Array):
        return decomposition(*operands, **clean)

    def launched(*operands: jax.Array):
        with set_xla_metadata(**{NO_FUSION: "0"}), jax.named_scope(name):
            made = composite(*operands, **clean)
        if not stated:
            return made
        return jax.tree.map(lambda leaf: set_xla_metadata(leaf, **stated), made)

    def tangent(primals, tangents):
        return declared(*primals), jax.jvp(meaning, primals, tangents)[1]

    declared = contracted("test_silu_holds_every_order")(
        declared_tangent(kernel_glue(), launched, tangent))
    seal_span(launched, (body,))
    seal_span(tangent, (decomposition, body))
    return declared


jax_util.register_cache(_declared_composite, "dew._rime.composites.common._declared_composite")


type _AttrEntries = tuple[tuple[str, type, bool | int | float | str | tuple[int, ...]], ...]


def _emitted[T](name: str, decomposition: Callable[..., T], work: WorkRule, args: tuple[jax.Array, ...],
                attrs: Mapping[str, AttrInput], *, inlined: Callable[..., T] | None = None) -> T:
    """`_emit_working`'s composite, or `_emit_inlined`'s."""
    clean = {k: v for k, raw in _formed(name, attrs).items() if (v := _normalize_attr(raw)) is not None}
    planning = _PLANNING.get()
    if _makes_nothing(decomposition, args, clean):
        # Nothing to make (a grouped product of no rows): no launch, every planner taking it.
        if planning is not None:
            planning.verdicts.append((name, Quote(None, 0.0)))
        return decomposition(*args, **clean)
    # A price's launch within Rime's meaning (`meaning`) is its decomposition's work, as the program's is.
    in_plan = planning is not None and not (planning.launched and _MEANING.get())
    if not in_plan and _MEANING.get():
        return decomposition(*args, **clean)
    clean_entries: _AttrEntries = tuple((k, type(v), v) for k, v in sorted(clean.items()))
    rows_dispatch = _rows_dispatch()
    sm = planning.target_sm if in_plan and planning is not None else rows_dispatch.target_sm()
    if in_plan and planning is not None:
        # Its target and its planner's kind read as the facts a span held with these verdicts keys on.
        planning_target()
        planning_launches()
        jax.monitoring.record_event("/dew/rime/plan", composite=name, target=planning.target_sm)
    operand_types = _types(args) if sm is not None else ()
    plan, dims = (
        (None, None) if sm is None
        else _plan_of(sm, rows_dispatch.target_facts(sm), name, decomposition, clean_entries, operand_types))
    if in_plan and planning is not None:
        assert plan is not None
        verdict = Quote(_verdict(plan), plan["seconds"])
        planning.verdicts.append((name, verdict))
        if planning.apart and not planning.launched:
            return decomposition(*args, **clean)
        if not planning.launched:
            varying_like = _varying_like()
            tree, typed = _results_of(decomposition, clean_entries, operand_types)
            return jax.tree.unflatten(tree, [varying_like(_placeholder(output), *args) for output in typed])
        stated_entries: tuple[tuple[str, str], ...] = (
            (PRICED, json.dumps([name, verdict.reason, verdict.seconds])),)
    elif plan is None:
        stated_entries = ()
    else:
        if not plan["admitted"]:
            assert sm is not None
            raise CompositeDeclined(name, sm, plan["reason"] or "declined")
        work_entries = _work_of(work, decomposition, clean_entries, operand_types)
        if dims is None:
            stated_entries = work_entries
        else:
            _, _, _, _, output_dims = _deriv_deps()
            stated_entries = tuple(sorted(((output_dims, dims), *work_entries)))
    body = decomposition if sm is None or inlined is None else inlined
    return _declared_composite(name, decomposition, body, clean_entries, stated_entries)(*args)


@functools.lru_cache(maxsize=1024)
def _work_of(work: WorkRule, decomposition: Callable, clean_entries: _AttrEntries,
             operands: tuple[jax.ShapeDtypeStruct, ...]) -> tuple[tuple[str, str], ...]:
    """`work`'s frontend FLOP attributes for `decomposition` at `operands`, cached once per shape."""
    from dew.nn.flops import MissingFlopsCount

    bounded, hardware_flops, model_flops, unsized = _work_attrs()
    attrs = {key: attr for key, _, attr in clean_entries}
    try:
        stated = work(decomposition, operands, **attrs)
    except MissingFlopsCount as missing:
        _log.info("a Rime launch's work goes unsized in the step's FLOP count: %s", str(missing))
        return ((unsized, "1"),)
    entries = {model_flops: repr(stated.model), hardware_flops: repr(stated.hardware),
               **({bounded: "1"} if stated.bounded else {})}
    return tuple(sorted(entries.items()))


def _launch_dims(plan: XlaCompositePlanDict) -> str | None:
    """The dimensions a launch states its outputs by (`OUTPUT_DIMS`, which a step's walk reads a launch's
    buffers by, `live_buffers._custom`, and a fit search scales them with its rows by), as its kernel's
    contract states them (`plan`'s, `_plan_of`); None where Rime declines it."""
    dims = plan["output_dims"] if plan["admitted"] else None
    return None if dims is None else json.dumps(dims, separators=(",", ":"))


def _types(operands: tuple) -> tuple[jax.ShapeDtypeStruct, ...]:
    """A composite's operands as its plan and its results are keyed by them: each one's shape, dtype and weak
    type alone (`_unplaced`)."""
    return tuple(_unplaced(jax.typeof(operand) if isinstance(operand, _ARRAYS) else operand)
                 for operand in operands)


def _placeholder(output: jax.ShapeDtypeStruct) -> jax.Array:
    """A probe's value of `output`'s type, its weak type among it, so the launch glue around it promotes as
    the program's own output does (`_emitted` within `planned`)."""
    zeros = lax.full(output.shape, 0, output.dtype)
    if not output.weak_type:
        return zeros
    # `jnp.asarray` keeps the weak type of what it is handed and types it an Array.
    return jnp.asarray(_convert_element_type_fn()(zeros, output.dtype, weak_type=True))


_Typed = tuple[jax.tree_util.PyTreeDef, tuple[jax.ShapeDtypeStruct, ...]]
"""A decomposition's outputs as a probe takes them (`_results_of`): their tree and each one's type,
unplaced."""


@functools.lru_cache(maxsize=1024)
def _results_of(decomposition: Callable, clean_entries: _AttrEntries,
                operands: tuple[jax.ShapeDtypeStruct, ...]) -> _Typed:
    """`decomposition`'s results at `operands` under `clean_entries`: their tree and types, traced once
    (`jax.eval_shape`) for every plan and planner's probe of a call alike, each at its shape, dtype and weak
    type alone (a context mesh's placement no part of the key, as the probe's operands are unplaced:
    `_unplaced`), and outside any open planner, so nothing it traces adds a verdict."""
    attrs = {key: attr for key, _, attr in clean_entries}
    with scoped(_PLANNING, None):
        leaves, tree = jax.tree.flatten(jax.eval_shape(functools.partial(decomposition, **attrs),
                                                       *operands))
    return tree, tuple(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, weak_type=leaf.weak_type)
                       for leaf in leaves)


@functools.lru_cache(maxsize=1024)
def _plan_of(sm: str, facts: tuple[int, int], name: str, decomposition: Callable,
             clean_entries: _AttrEntries,
             operands: tuple[jax.ShapeDtypeStruct, ...]) -> tuple[XlaCompositePlanDict, str | None]:
    sm_count, shared = facts
    _, typed = _results_of(decomposition, clean_entries, operands)
    pairs = tuple((key, attr) for key, _, attr in clean_entries)
    plan = _rime.codegen_plan_xla_composite(sm, name, operands, typed, dict(pairs),
                                            sm_count=sm_count, smem_per_block_optin=shared)
    return plan, _launch_dims(plan)


def _makes_nothing(decomposition: Callable, args: tuple, attrs: dict) -> bool:
    """Whether a composite at `args` makes no element: every output of its decomposition empty, which only an
    empty operand allows (its shapes traced only then)."""
    if all(isinstance(arg, _ARRAYS) and 0 not in arg.shape for arg in args):
        return False
    if all(math.prod(jnp.shape(arg)) for arg in jax.tree.leaves(args)):
        return False
    made = jax.eval_shape(lambda *operands: decomposition(*operands, **attrs), *args)
    return not any(math.prod(leaf.shape) for leaf in jax.tree.leaves(made))


def _take_optional[T](operands: Sequence[T], start: int, *present: bool) -> tuple[tuple[T | None, ...], int]:
    """Pull optional positional operands (or anything laid as they are: their flags) in order starting at
    `start`."""
    cursor = start
    taken: list[T | None] = []
    for is_present in present:
        if is_present:
            taken.append(operands[cursor])
            cursor += 1
        else:
            taken.append(None)
    return tuple(taken), cursor


def _f32_order_keys(values: jax.Array) -> jax.Array:
    """IEEE-754 order-preserving int32 keys: NaN > +inf > finite > -inf, -0.0 == +0.0."""
    sf = values.astype(jnp.float32)
    norm = jnp.where(
        sf == jnp.float32(0.0), jnp.float32(0.0),
        jnp.where(jnp.isnan(sf), jnp.float32(jnp.nan), sf),
    )
    bits = lax.bitcast_convert_type(norm, jnp.int32)
    return bits ^ (lax.shift_right_arithmetic(bits, jnp.int32(31)) & jnp.int32(0x7FFFFFFF))


def _first_split(whole: jax.Array, splits: int, axis: int, empty: float = 0.0) -> jax.Array:
    """`whole` in f32 as the first of `splits` along a new `axis`, `empty` in the others: a split launch's
    partials, where its meaning computes them all in one. Chosen by the split's index, neither padded nor
    scattered: on a mesh, XLA inlines a composite that holds a pad as arithmetic of its own, and launches
    nothing."""
    laid = jnp.expand_dims(whole.astype(jnp.float32), axis)
    first = jnp.arange(splits).reshape([splits if at == axis else 1 for at in range(laid.ndim)]) == 0
    return jnp.where(first, laid, jnp.float32(empty))


NO_FUSION = "rime_no_fusion"
"""The frontend attribute a forced-XLA call's operations carry (`xla_passthrough`): Rime's Stage 5 rewriters
(`RimeFusionRewriter`, `RimeCompositeRewriter`) take an instruction holding it as opaque, never fusing or
rewriting it, where it reads "1". A Rime launch the call itself chose within (`_emitted`) reads "0"."""


def xla_passthrough[T](fn: Callable[..., T], *args: jax.typing.ArrayLike | None) -> T:
    """`fn(*args)`, a forced-XLA call, each operation it lowers marked `NO_FUSION`
    (`jax.experimental.xla_metadata.set_xla_metadata`, a frontend attribute its derivatives' operations take
    too): Rime's Stage 5 fusion leaves it XLA's under any jit, transform and mesh, its operations plain HLO
    that Shardy and the SPMD partitioner place as any other, and nothing where no Rime pass runs."""
    with set_xla_metadata(**{NO_FUSION: "1"}):
        return fn(*args)


def _logistic_f32(x: jax.Array) -> jax.Array:
    """Logistic sigmoid in float32 without `jax.nn.sigmoid`."""
    return jnp.reciprocal(jnp.float32(1.0) + jnp.exp(-x))


def _silu_f32(x: jax.Array) -> jax.Array:
    return x * _logistic_f32(x)


_IO_DTYPE_TAGS: dict[jnp.dtype, str] = {
    jnp.dtype(jnp.bfloat16): "bf16",
    jnp.dtype(jnp.float16): "f16",
    jnp.dtype(jnp.float32): "f32",
}

_DTYPE_TAGS: dict[jnp.dtype, str] = {
    **_IO_DTYPE_TAGS,
    jnp.dtype(jnp.float8_e4m3fn): "f8e4m3fn",
    jnp.dtype(jnp.uint8): "u8",
}
"""Each dtype a composite states by Rime's wire tag (`SCHEMA["dtype_tags"]`, XLA's element type names), and
the one table `_dtype_from_tag` reads back."""

_FORMAT_STORAGE: dict[str, jnp.dtype] = {"mxfp8": jnp.dtype(jnp.float8_e4m3fn), "nvfp4": jnp.dtype(jnp.uint8)}
"""The dtype a block format's stored codes take, an output Rime states by the format's name."""

_TAGGED: dict[str, jnp.dtype] = {**{tag: dtype for dtype, tag in _DTYPE_TAGS.items()}, **_FORMAT_STORAGE}
"""The dtype each wire tag or block format's name states (`_dtype_from_tag`)."""


def _dtype_tag(dtype: jnp.dtype) -> str:
    dt = jnp.dtype(dtype)
    tag = _DTYPE_TAGS.get(dt)
    if tag is None or tag not in SCHEMA["dtype_tags"]:
        raise ValueError(f"Unsupported Rime dtype tag for {dt}")
    return tag


def formed_accurate(accurate: bool | None) -> bool:
    """The forms a launch takes: its emitter's `accurate` where it states one, else the run's
    (`generation.numerics`)."""
    if accurate is not None:
        return accurate
    return _generation_mod().numerics().accurate


def _formed(name: str, attrs: Mapping[str, AttrInput]) -> Mapping[str, AttrInput]:
    """`attrs` with composite `name`'s forms stated where it takes them (`FORMED`, `formed_accurate`), the one
    statement its launch, its plan and its meaning read, so no emitter or caller states the run's forms of its
    own."""
    if name not in FORMED or attrs.get("accurate") is not None:
        return attrs
    return {**attrs, "accurate": formed_accurate(None)}


def _dtype_from_tag(tag: str) -> jnp.dtype:
    """The dtype a wire tag or a block format's name states (`_TAGGED`)."""
    if tag not in _TAGGED:
        raise ValueError(f"Unsupported Rime dtype tag: {tag!r}")
    return _TAGGED[tag]
