"""Each Pallas launch's blocks, warps and stages, measured per GPU model and
shape, and the timing every benchmark in Dew measures with.

A launch is a `KernelOp`, tokamax's `Op` (tokamax/_src/ops/op.py) for one
`pallas_call` on primal arrays. It declares its config dataclass, the space it
measures (`_get_autotuning_configs`), the rule it takes without a measurement
(`_get_heuristics_config`) and the arguments whose leading axis counts tokens
(`ROWS`), bucketed to a power of two in its key, as fla keys `triton.autotune`
on its heads and widths. The kernel's own `custom_vjp`, shard placement and
remat names stay around it; the op is never differentiated, but where its call
carries its derivative (`KernelOp.CARRIES_DERIVATIVE`).

A launch's space, heuristic and measurement are read at its key's shapes
(`KernelOp.keyed`), so one pick serves every shape the key covers. At trace
time a launch takes a config pinned for its kernel (`pinned`), else its own
shapes' heuristic, its derived config (bible §6: the tuner is off by default,
and users tune nothing). Only within an opt-in tuning run (`tune`, which
`TrainerAdvanced(tune_kernels=True)` and tools/kernel_picks.py call) does it take the
pick stored for its own key on its target GPU model (Dew's picks,
`KernelOp.get_autotuning_cache`) where the space holds it; a pick serves no
other key. Dew resolves the config itself, so no tokamax policy measures or
refuses inside a trace.

In a tuning run, `tune` reads a program's launches as its lowering traces
them (`seen`), and the pool's process 0 decides every distinct
launch's config, which the others take exactly, so every process compiles the
same program: its pick, or the heuristic. With `measure`, on a GPU the
process has to itself (`dew._cache.measures_picks`), every variant of a launch
without a pick compiles on a thread pool and runs alone, its kernel's device
time read by CUPTI behind an eviction (`dew.telemetry.benchmark.behind`), and the fastest is kept;
a win over the derived config is a gap in the derivation, fixed there for
the whole family, which `gaps` names for maintainers. Picks persist per GPU model, jaxlib and jax beside XLA's
own (`dew._cache.kernel_picks_path`; Pallas lowers a kernel in jax, which a release moves without jaxlib), in
Dew's own JSON (`encoded`, `decoded`), which tokamax's public
API leaves to its callers. Wall-clock timing is
`dew.telemetry.benchmark.samples`, which every benchmark tool in Dew measures with.

Tile choice changes a kernel's reduction order, and its error is not
monotone in tiles, warps or programs, so the space is a declaration of
proven configs: each kernel's GPU tests hold its float64 gate at every config
of its space (`pinned`, tests/tuned.py's `each_config`), and a config that
fails leaves the space. The tuner only times what is proven.
"""

from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import contextvars
import dataclasses
import enum
import functools
import hashlib
import importlib
import inspect
import json
import logging
import os
import threading
import time
import types
import weakref
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from typing import ClassVar, NamedTuple

import filelock
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import tokamax
from jax._src import config as jax_config, mesh as mesh_lib
from jax.extend import core as jax_core
from jax.extend.backend import get_default_device
from tokamax._src import config as tokamax_config

from dew import _cache, _coordination, _records
from dew._facts import Held
from dew._files import write_atomically, written_once
from dew._records import JSON
from dew.algebra.terms import opaque, parameter_key
from dew.nn import programs
from dew.nn.kernels import options
from dew.nn.kernels.options import UNGRAPHED_OPTIONS, owned_program

from . import generation, targets, tuning_evidence
from .templates import assembled, report
from .templates.hooks import FieldHook

_log = logging.getLogger(__name__)

REPEATS = 5
"""The timed launches of each config."""


class Timings(dict):
    """One launch's timings by config: `tokamax.BenchmarkData` where a config ran, the exception where
    it did not; tokamax's cache lookup returns it as a launch's pick (`KernelOp.get_autotuning_cache`)."""

    @property
    def fastest_config(self) -> Hashable:
        """The config of least median time; a mapping with none that ran raises naming its failures."""
        ran = [(config, timing) for config, timing in self.items()
               if isinstance(timing, tokamax.BenchmarkData)]
        if not ran:
            raise ValueError(f"no config ran: {list(self.values())}")
        return min(ran, key=lambda pair: pair[1].median_evaluation_time_ms)[0]

    def prune_errors(self) -> Timings:
        """The configs that ran."""
        return Timings({config: timing for config, timing in self.items()
                        if isinstance(timing, tokamax.BenchmarkData)})

    def prune(self) -> Timings:
        """The fastest config alone."""
        config = self.fastest_config
        return Timings({config: self[config]})


type Rebuilt = Hashable | list | dict
"""What `decoded` rebuilds: an op's field, a launch's argument or a config."""


class Unpinnable(ValueError):
    """A config pinned for a kernel (`pinned`) that a launch of it cannot take: not in its space at the
    launch's key, or past a bound its legality checks (`KernelOp.unpinnable`)."""

    def __init__(self, kernel: str, config: Hashable, reason: str):
        super().__init__(f"{kernel} cannot take the pinned config {config}: {reason}")
        self.kernel, self.config, self.reason = kernel, config, reason

    def __reduce__(self):
        # Rebuilt from its own fields, as a pickle or a process boundary carries it.
        return type(self), (self.kernel, self.config, self.reason)


class Untunable(ValueError):
    """A tuning run (`tune`'s `measure`) of a step none of whose kernel launches is Dew's (`KernelOp`), the
    kernels it launches another library's (tokamax's Triton, JAX's Splash attention's Mosaic TPU), which keep
    their heuristic: the run asked to measure configs and could measure none (rows 2661, 13534)."""

    def __init__(self, kernels: tuple[str, ...]):
        named = ", ".join(kernels[:4]) + (", ..." if len(kernels) > 4 else "")
        super().__init__(
            f"tune_kernels measures Dew's own kernel launches, and this step launches none: its kernels "
            f"({named}, each named by its compiler) are another library's, which keep their heuristic. Route "
            "its attention to Dew's template (dew.kernels.use(attention='template'), a run's "
            "diagnostics.kernels) to measure it, or run without tune_kernels.")
        self.kernels = kernels

    def __reduce__(self):
        return type(self), (self.kernels,)


class Unreadable(ValueError):
    """A stored launch or timing this checkout cannot rebuild: another checkout's kernel, its fields or
    its config's, or JSON this module did not write. `_read` keeps such an entry as it is."""


@dataclasses.dataclass(frozen=True)
class Prepared:
    """A template hook as every launch takes it (`KernelOp.prepared`; docs/design/algebra.md §2's template
    hooks): its `source`, a function of a tile and its side tiles, and what runs, `run`, its program
    rewritten by the algebra pass where it is traced, or a form its consumer derived from a program the
    pass already rewrote (`prepared_as`). Equal, hashed, keyed (`program`, `_held_key`) and stored
    (`encoded`) as its source, so an op holding it compares, keys and stores as it did. Pickled as its
    source, rebuilt by the constructor that made it (`__reduce__`): a stored truth holds no closure."""

    source: Callable
    run: Callable = dataclasses.field(compare=False, repr=False)

    def __call__(self, *args, **kwargs):
        return self.run(*args, **kwargs)

    def __reduce__(self):
        # The pass's closure pickles as no function its module holds: a launch a GPU tier part's prepare held
        # (`Seen.held`) is its run's (rows 9582 on).
        return (prepared_as if self.run is self.source else prepared, (self.source,))


def prepared(hook):
    """`hook` as every template launch takes it, explicit or inferred (`KernelOp.prepared`): rewritten once
    by the algebra pass where it is traced (`dew.algebra.rewritten`), so a launch given a hook directly runs
    the form an inferred one does; a prepared hook as it is; None as None. A derivative a caller declares
    for a hook (a GEMM prologue's `prologue_jvp`) stays the caller's, never prepared: the rewritten form
    computes the hook's own function (`rewritten`'s contract), which that derivative differentiates."""
    if hook is None or isinstance(hook, Prepared):
        return hook
    from dew import algebra

    return Prepared(hook, algebra.rewritten(hook))


def prepared_as(hook: Callable) -> Prepared:
    """`hook`, a form its consumer derived from a program the algebra pass already rewrote (`fused_gemm`'s
    tiled stages and their declared derivatives), taken as prepared: a second pass would cost its saturation
    again and could read through the derivative the form declares."""
    return hook if isinstance(hook, Prepared) else Prepared(hook, hook)


def encoded(value: object) -> JSON:
    """`value`, an op's field, a launch's argument or a config, as JSON `decoded` rebuilds equal: a scalar,
    None or string as itself, a list element by element, and every other kind its `_KINDS` entry writes, by
    its parts: a shape and dtype, a dtype, bytes (as hex), an enum member, a class and a module-level function
    (a template's hook) by its module and name, a dataclass, a tuple, a frozenset and a mapping. Anything
    else, a lambda, a
    closure or a local function among them, has no JSON form here, and raises: a measured pick for a launch
    with a hook needs a module-level hook."""
    if value is None or (isinstance(value, (bool, int, float, str)) and not isinstance(value, enum.Enum)):
        return value
    if isinstance(value, list):
        return [encoded(element) for element in value]
    if isinstance(value, Prepared):
        # Stored as its source, which the op rebuilt around it prepares again (`KernelOp.prepared`).
        return encoded(value.source)
    for kind in _KINDS:
        if kind.holds(value):
            return {kind.tag: kind.written(value), **kind.beside(value)}
    raise TypeError(f"{type(value).__name__} has no JSON form in a kernel's picks: {value!r}")


def decoded(value: _records.JSON) -> Rebuilt:
    """What `encoded` wrote, rebuilt, by the tag its object carries (`_KINDS`). A class it names that this
    checkout lacks, a dataclass whose stored fields are not this checkout's (but for fields it added with a
    default, which read as their default), or JSON it did not write raises `Unreadable`; whatever the
    rebuilt classes raise propagates."""
    if isinstance(value, list):
        return [decoded(element) for element in value]
    if not isinstance(value, dict):
        return value
    for kind in _KINDS:
        if kind.tag in value:
            return kind.rebuilt(value)
    raise Unreadable(f"stored JSON this module did not write: {value!r}")


@dataclasses.dataclass(frozen=True)
class _Kind:
    """One kind of value the picks' JSON holds (`_KINDS`), declared once for both directions: its object's
    `tag`, whose value is `written(value)` and beside which `beside(value)` writes the rest of its parts;
    whether a value is of it (`holds`); and the value `rebuilt` from the whole object."""
    tag: str
    holds: Callable[[object], bool]
    written: Callable[..., JSON]
    rebuilt: Callable[[dict], Rebuilt]
    beside: Callable[..., dict] = lambda value: {}


def _enum_member(stored: dict) -> enum.Enum:
    members = _located(_field(_records.text, stored.get("enum"), "enum")).__dict__
    member = members.get(_field(_records.text, stored.get("name"), "name"))
    if not isinstance(member, enum.Enum):
        raise Unreadable(f"no such member in this checkout: {stored!r}")
    return member


def _dataclass(stored: dict) -> Rebuilt:
    cls = _located(_field(_records.text, stored.get("dataclass"), "dataclass"))
    fields = stored.get("fields")
    # A field the checkout added with a default reads as that default: the pick was made without it.
    if not dataclasses.is_dataclass(cls) or not isinstance(fields, dict) or set(fields) != {
            field.name for field in dataclasses.fields(cls) if field.init and (
                field.name in fields or (field.default is dataclasses.MISSING
                                         and field.default_factory is dataclasses.MISSING))}:
        raise Unreadable(f"{cls.__qualname__}'s stored fields are not this checkout's: {fields!r}")
    return cls(**{name: decoded(field) for name, field in fields.items()})


def _collected(tag: str, made: Callable[[Iterable], Rebuilt]) -> Callable[[dict], Rebuilt]:
    """A stored collection of `tag` rebuilt by `made` from its elements, each decoded (a tuple's, a
    frozenset's)."""
    def rebuilt(stored: dict) -> Rebuilt:
        elements = stored.get(tag)
        if not isinstance(elements, list):
            raise Unreadable(f"a stored {tag} is no list: {elements!r}")
        return made(decoded(element) for element in elements)

    return rebuilt


def _mapping(stored: dict) -> dict:
    pairs = stored.get("mapping")
    if not isinstance(pairs, list):
        raise Unreadable(f"a stored mapping is no list of pairs: {pairs!r}")
    rebuilt = {}
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise Unreadable(f"a stored mapping's entry is no pair: {pair!r}")
        rebuilt[_key(decoded(pair[0]))] = decoded(pair[1])
    return rebuilt


def _field[T](reader: Callable[[_records.JSON, str], T], value: _records.JSON, key: str) -> T:
    """`value` read by `dew._records`' `reader`; `Unreadable` where it refuses it."""
    try:
        return reader(value, key)
    except ValueError as error:
        raise Unreadable(str(error)) from error


def _bytes(stored: dict) -> bytes:
    """The bytes a `bytes` kind's hex names (a packed matrix's form digest, a static field of a launch's
    matrix, row 13700); `Unreadable` where it is no hex."""
    written = _field(_records.text, stored.get("bytes"), "bytes")
    try:
        return bytes.fromhex(written)
    except ValueError as error:
        raise Unreadable(f"stored bytes are no hex: {written!r}") from error


def _dtype(name: str) -> np.dtype:
    """The dtype `name` names; `Unreadable` where this checkout's NumPy and JAX know none."""
    try:
        return jnp.dtype(name)
    except TypeError as error:
        raise Unreadable(f"no dtype {name!r} in this checkout") from error


def _key(value: Rebuilt) -> Hashable:
    """`value` as a mapping's key or a config, which hash: a list or a mapping does not."""
    if isinstance(value, (list, dict)):
        raise Unreadable(f"expected a hashable value in a kernel's picks: {value!r}")
    return value


def _named(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _function_name(function: types.FunctionType) -> str:
    """A module-level function's module and name, which `_located_function` finds again; a lambda, a
    closure, a local function or one a class holds has none to store."""
    name = f"{function.__module__}:{function.__qualname__}"
    if "." in function.__qualname__ or function.__name__ == "<lambda>" or function.__closure__:
        raise TypeError(f"the hook {name} is no module-level function, which a kernel's stored picks name")
    return name


def _located_function(name: str) -> types.FunctionType:
    """The module-level function `_function_name` names: `Unreadable` where this checkout's module holds
    no such function under that name, or another object (a renamed or shadowed hook)."""
    module, _, qualified = name.partition(":")
    found = vars(_module(module)).get(qualified) if "." not in qualified else None
    if not isinstance(found, types.FunctionType) or f"{found.__module__}:{found.__qualname__}" != name:
        raise Unreadable(f"{name} names no module-level function in this checkout")
    return found


def _module(module: str) -> types.ModuleType:
    """The module `module` names; `Unreadable` where this checkout has no such module."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        # The named module or a parent of it is absent; a module that fails to import otherwise, or
        # imports something else that is absent, is this checkout's error and propagates.
        if error.name is None or not (module == error.name or module.startswith(error.name + ".")):
            raise
        raise Unreadable(f"this checkout has no module {module}") from error


def _located(name: str) -> type:
    """The class `_named` names; `Unreadable` where this checkout has no such class."""
    module, _, qualified = name.partition(":")
    found: object = _module(module)
    for part in qualified.split("."):
        # A module and each class on the way hold the next part among their own attributes.
        found = vars(found).get(part) if isinstance(found, (type, types.ModuleType)) else None
        if found is None:
            raise Unreadable(f"this checkout has no class {name}")
    if not isinstance(found, type):
        raise Unreadable(f"{name} names no class in this checkout")
    return found


_KINDS = (
    # A shape and dtype before a dtype, whose tag its object carries too.
    _Kind("shape", lambda value: isinstance(value, jax.ShapeDtypeStruct), lambda value: list(value.shape),
         lambda stored: jax.ShapeDtypeStruct(_field(_records.integers, stored.get("shape"), "shape"),
                                             _dtype(_field(_records.text, stored.get("dtype"), "dtype"))),
         beside=lambda value: {"dtype": str(value.dtype)}),
    _Kind("dtype", lambda value: isinstance(value, np.dtype), str,
         lambda stored: _dtype(_field(_records.text, stored.get("dtype"), "dtype"))),
    # Built-in bytes alone (a packed matrix's form digest): a bytes-valued enum member stays an enum's.
    _Kind("bytes", lambda value: type(value) is bytes, bytes.hex, _bytes),
    _Kind("enum", lambda value: isinstance(value, enum.Enum), lambda value: _named(type(value)), _enum_member,
         beside=lambda value: {"name": value.name}),
    _Kind("class", lambda value: isinstance(value, type), _named,
         lambda stored: _located(_field(_records.text, stored.get("class"), "class"))),
    _Kind("function", lambda value: isinstance(value, types.FunctionType), _function_name,
         lambda stored: _located_function(_field(_records.text, stored.get("function"), "function"))),
    _Kind("dataclass", dataclasses.is_dataclass, lambda value: _named(type(value)), _dataclass,
         beside=lambda value: {"fields": {field.name: encoded(getattr(value, field.name))
                                          for field in dataclasses.fields(value) if field.init}}),
    _Kind("tuple", lambda value: isinstance(value, tuple), lambda value: [encoded(e) for e in value],
          _collected("tuple", tuple)),
    # A frozenset by its members in one order (their JSON's), so equal sets write equal JSON.
    _Kind("frozenset", lambda value: isinstance(value, frozenset),
         lambda value: sorted((encoded(member) for member in value), key=lambda member: json.dumps(
             member, sort_keys=True)), _collected("frozenset", frozenset)),
    _Kind("mapping", lambda value: isinstance(value, Mapping),
         lambda value: [[encoded(key), encoded(entry)] for key, entry in value.items()], _mapping),
)
"""Each kind of value the picks' JSON holds but a scalar's and a list's, in the order a value is matched
against them (`encoded`) and a stored object read by its tag (`decoded`)."""


def _launch_json(ba: tokamax.BoundArguments) -> dict[str, JSON]:
    """A launch as JSON: its op as its picks name it (`_identity`) and its arguments, a hook among them
    by what it computes (`KernelOp.identified`)."""
    op = ba.op
    hooks = op.HOOKS if isinstance(op, KernelOp) else ()
    return {"op": encoded(_identity(op)),
            "arguments": {name: encoded(op.identified(name, value) if isinstance(op, KernelOp)
                                        and name in hooks else value)
                          for name, value in ba.arguments.items()}}


def _launch(entry: object) -> tokamax.BoundArguments:
    """The launch `_launch_json` wrote; `Unreadable` where this checkout cannot rebuild it: its op's
    class or fields, or arguments that are not exactly its kernel's parameters (another checkout's
    signature of it)."""
    if not isinstance(entry, dict) or not isinstance(entry.get("arguments"), dict):
        raise Unreadable(f"a stored launch is no mapping of an op and its arguments: {entry!r}")
    arguments = entry["arguments"]
    op = decoded(entry.get("op"))
    if not isinstance(op, tokamax.Op):
        raise Unreadable(f"a stored launch's op is no tokamax Op: {op!r}")
    ba = tokamax.BoundArguments(op, {name: decoded(value) for name, value in arguments.items()})
    if set(arguments) != set(ba.signature.parameters) - {"config"}:
        raise Unreadable(f"{type(op).__name__}'s stored arguments are not this checkout's: "
                         f"{sorted(arguments)}")
    return ba


def _timing_json(timing: tokamax.BenchmarkData) -> dict[str, JSON]:
    """Every field of one config's times as JSON, which `_timing` reads back."""
    return {"compile_time_ms": timing.compile_time_ms, "lower_time_ms": timing.lower_time_ms,
            "evaluation_times_ms": list(timing.evaluation_times_ms),
            "metadata": encoded(dict(timing.metadata)), "peak_memory_mb": timing.peak_memory_mb}


def _timing(fields: dict[str, JSON]) -> tokamax.BenchmarkData:
    """The times `_timing_json` wrote; `Unreadable` where a field is not its type."""
    metadata = decoded(fields["metadata"])
    if not isinstance(metadata, dict):
        raise Unreadable(f"a stored timing's metadata is no mapping: {metadata!r}")
    peak = fields["peak_memory_mb"]
    return tokamax.BenchmarkData(
        compile_time_ms=_field(_records.number, fields["compile_time_ms"], "compile_time_ms"),
        lower_time_ms=_field(_records.number, fields["lower_time_ms"], "lower_time_ms"),
        evaluation_times_ms=_field(_records.numbers, fields["evaluation_times_ms"], "evaluation_times_ms"),
        metadata=metadata,
        peak_memory_mb=None if peak is None else _field(_records.number, peak, "peak_memory_mb"))


_TIMING_FIELDS = frozenset(_timing_json(tokamax.BenchmarkData(
    compile_time_ms=0.0, lower_time_ms=0.0, evaluation_times_ms=(), metadata={}, peak_memory_mb=None)))
"""The fields of `tokamax.BenchmarkData` a launch's stored timings keep (`_timing_json`, `_timing`): every
field of the dependency's dataclass."""
if {field.name for field in dataclasses.fields(tokamax.BenchmarkData)} != _TIMING_FIELDS:
    raise ImportError(f"tokamax.BenchmarkData's fields are {dataclasses.fields(tokamax.BenchmarkData)}, and "
                      f"the stored timings keep {sorted(_TIMING_FIELDS)}")


def _timings_json(timings: Timings) -> list[JSON]:
    """The configs that ran and every field of their times, as JSON (`_timing_json`), which `_timings`
    reads back."""
    return [[encoded(config), _timing_json(timing)] for config, timing in timings.prune_errors().items()]


def _timings(entries: object) -> Timings:
    """The timings `_timings_json` wrote (`_timing`); `Unreadable` where they are not."""
    if not isinstance(entries, list):
        raise Unreadable(f"stored timings are no list: {entries!r}")
    measured: dict[Hashable, tokamax.BenchmarkData | Exception] = {}
    for pair in entries:
        if not (isinstance(pair, list) and len(pair) == 2 and isinstance(pair[1], dict)
                and set(pair[1]) == _TIMING_FIELDS):
            raise Unreadable(f"a stored timing is not this checkout's: {pair!r}")
        config, fields = pair
        measured[_key(decoded(config))] = _timing(fields)
    return Timings(measured)


def dumps_picks(device_kind: str, picks) -> str:
    """`picks`, `(launch, Timings)` pairs measured on GPUs of `device_kind`, as the JSON Dew stores
    them (`_read`): each launch with its derived config (`gaps`) and the configs that ran, in its jax's
    own file (`cache.kernel_picks_path`)."""
    return _picks_json(device_kind, [_entry(ba, timings) for ba, timings in picks])


def _picks_json(device_kind: str, entries: list[dict[str, JSON]]) -> str:
    """A store's JSON of GPUs of `device_kind`, its `entries` each a launch's (`_entry`)."""
    return json.dumps({"device_kind": device_kind, "data": entries})


def _entry(ba: tokamax.BoundArguments, timings: Timings) -> dict[str, JSON]:
    """One launch's stored entry (`dumps_picks`): the launch, its derived config (`_described`) and its
    timings."""
    return {**_described(ba), "timings": _timings_json(timings)}


def _described(ba: tokamax.BoundArguments) -> dict[str, JSON]:
    """A launch as its stored entry states it, its timings aside: the launch and its derived config, read at
    the placement its caller holds (`_placed_in`)."""
    config = ba.heuristics_config
    knobs = ba.op.tuning_config(config) if isinstance(ba.op, KernelOp) else config
    return {**_launch_json(ba), "derived": encoded(knobs)}


@dataclasses.dataclass(frozen=True)
class Gap:
    """A stored launch whose fastest config is not its derived one: a gap in the derivation, which a
    maintainer fixes for the whole family (bible §6). `derived_ms` is None where the derived config did
    not run."""

    kernel: str
    key: str
    derived: Hashable
    picked: Hashable
    derived_ms: float | None
    picked_ms: float

    @property
    def gain(self) -> float | None:
        """The derived config's time over the pick's."""
        return None if self.derived_ms is None else self.derived_ms / self.picked_ms


def gaps(device_kind: str) -> list[Gap]:
    """The launches stored for GPUs of `device_kind` under this jax whose derived config lost
    (`Gap`), each named once."""
    found = []
    ours, _ = _looked_up(_cache.kernel_picks_path(device_kind))
    for _, entry, (ba, timings) in ours:
        derived, fastest = _key(decoded(entry["derived"])), timings.fastest_config
        if fastest == derived:
            continue
        time = timings.get(derived)
        found.append(Gap(type(ba.op).__name__, str(dict(ba.autotuning_cache_key)), derived, fastest,
                         time.median_evaluation_time_ms if isinstance(time, tokamax.BenchmarkData) else None,
                         timings[fastest].median_evaluation_time_ms))
    return found


class _Picks(dict):
    """One op's picks on one GPU model, by key; a key without one reads None,
    tokamax's miss."""

    def __missing__(self, key):
        return None


_PICKS: dict[tuple[tokamax.Op, str], _Picks] = {}
_TIMINGS: dict[tuple[tokamax.Op, str], _Picks] = {}
"""Every timing that ran of each op's launches on each GPU model, by key, as its store holds them or this
process measured them: what a settlement chooses its picks from (`_timings_of`), kept apart from the picks
launches read (`_PICKS`), which a settlement replaces with the one its calls take."""
_LOADED: set[str] = set()
_LOADING = threading.Lock()
_READING = contextvars.ContextVar("dew_reading_picks", default=False)
"""Whether launches traced here read stored picks: within an opt-in tuning run alone (`reading`)."""


def reads_picks() -> bool:
    """Whether launches traced here read stored picks (`reading`): an opt-in tuning run's, whose picks a
    priced choice leaves to them (`attention_decode.plan`)."""
    return _READING.get()


@contextlib.contextmanager
def reading() -> Iterator[None]:
    """Launches traced within take the picks stored for their keys, as an opt-in tuning run's do (`tune`,
    `settled`); outside, the tuner is off and each takes its derived config (bible §6)."""
    token = _READING.set(True)
    try:
        yield
    finally:
        _READING.reset(token)


_TRACED: dict[Hashable, tuple[tuple[weakref.ref, ...], str | None]] = {}
"""Each hook's traced key (`KernelOp.identified`) by the op, field and configuration tracing it and its
callables' identities (`_held_key`), beside weak references to those callables: an entry leaves with the
first of them collected, and a lookup whose references no longer reach its callables (an identity a new
object took) is none."""


def _held_key(value, leaves: list, path: frozenset = frozenset()) -> Hashable:
    """`value` as `_TRACED` keys it: a field hook (`FieldHook`) by its class's identity (appended to
    `leaves`) and its fields' keys, or by its own identity where they hold no key (a cycle back to it, an
    array); any other callable by its identity (appended to `leaves`); a tuple's, a list's and a dataclass's
    parts in turn (a launch's hooks bundle, rebuilt each bind around one retained callable); any other
    value as it hashes (a static's own contract, as `jax.jit` reads it). `TypeError` for a value no hash
    holds, a graph that reaches a part of itself (`path`) among them."""
    if isinstance(value, Prepared):
        # Keyed as its source, which a launch's layers share however often their ops prepare it.
        return _held_key(value.source, leaves, path)
    if id(value) in path:
        raise TypeError("a hook's parts reach the hook again")
    inner = path | {id(value)}
    if isinstance(value, FieldHook) and dataclasses.is_dataclass(value):
        held: list = []
        try:
            fields = tuple((field.name, _held_key(getattr(value, field.name), held, inner))
                           for field in dataclasses.fields(value))
        except TypeError:
            leaves.append(value)
            return "callable", id(value)
        leaves.extend((type(value), *held))
        return "fields", id(type(value)), fields
    if callable(value):
        leaves.append(value)
        return "callable", id(value)
    if isinstance(value, (tuple, list)):
        return type(value).__name__, tuple(_held_key(part, leaves, inner) for part in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _named(type(value)), tuple((field.name, _held_key(getattr(value, field.name), leaves, inner))
                                          for field in dataclasses.fields(value))
    hash(value)
    return type(value).__qualname__, value


@dataclasses.dataclass(frozen=True)
class KernelOp(tokamax.Op):
    """One Pallas launch: its heuristic (a template's derived) config, or, where an opt-in tuning run
    measured its variants on this GPU model (`tune`), the fastest of them.

    A subclass declares `config_cls` (a frozen dataclass), `_fwd(..., config,
    return_residuals)` returning `(outputs, None)` and `_get_heuristics_config`,
    states its tunable neighbours in `variants`, and names its token-counted
    arguments in `ROWS`. `revision` is part of its stored picks' identity: a kernel whose
    speed changes raises it, and picks measured for the old revision stop
    matching. A kernel whose inputs must hold more than random values to run
    (group sizes, indices) overrides `operands`. A template names in `HOOKS`
    its fields and arguments that hold the plain functions it traces in (a
    score or epilogue hook, closures as often as not), and keys its picks on
    what each computes (`traced`, through `program`), never on the function
    object, so every launch's picks store and read back alike.
    """

    ROWS: ClassVar[tuple[str, ...]] = ()
    HOOKS: ClassVar[tuple[str, ...]] = ()
    TILE_HOOK: ClassVar[str | None] = None
    """Hook whose actual candidate program (not just its lookup fingerprint) determines timing reuse."""

    def candidate_dependent(self) -> bool:
        return self.TILE_HOOK is not None and getattr(self, self.TILE_HOOK) is not None

    CARRIES_DERIVATIVE: ClassVar[bool] = False
    """Whether a call of the op carries its own derivative, launches its config decides (the recurrence
    template's fast backward): a gradient's product certifies it as reverse mode runs it (`report.pulled`).
    Every other op's derivative is its caller's custom VJP, of launches of their own."""
    revision: int = 1
    pulled: bool = dataclasses.field(default=False, repr=False)
    """Whether the call is a gradient's product of an op that carries its derivative (`moded`): part of its
    picks' identity (a field their JSON stores, `_launch_json`), so a pick timed by the forward alone never
    answers a gradient's call, nor the reverse, and the tuner times and certifies it as reverse mode runs it
    (`_measured`, `report.certified`). Out of its repr, which a launch's identity reads (`report._identity`):
    every stored verdict of an op that never pulls keeps its key."""

    def moded(self) -> KernelOp:
        """This op as the call traced here runs it: pulled where a gradient's product is traced
        (`report.pulling`) and its call carries its derivative (`CARRIES_DERIVATIVE`), else itself."""
        if self.CARRIES_DERIVATIVE and report.pulling() and not self.pulled:
            return dataclasses.replace(self, pulled=True)
        return self

    def __post_init__(self):
        # Each hook field as every launch takes it (`prepared`): an op built or replaced around a hook holds
        # it prepared, so its selection, legality, pricing and key read the form its launch runs.
        for field in dataclasses.fields(self):
            if field.name in self.HOOKS:
                object.__setattr__(self, field.name, self.prepared(field.name, getattr(self, field.name)))

    def bind(self, *args, **kwargs) -> tokamax.BoundArguments:
        # Each hook argument as every launch takes it (`prepared`), as the fields are at construction.
        bound = super().bind(*args, **kwargs)
        hooks = {name: self.prepared(name, value) for name, value in bound.arguments.items()
                 if name in self.HOOKS}
        return tokamax.BoundArguments(self, {**bound.arguments, **hooks}) if hooks else bound

    def prepared(self, name: str, value):
        """The hook field or argument `name`'s `value` as every launch of the op takes it, explicit or
        inferred: a function rewritten once by the algebra pass where it is traced (`prepared`); anything
        else (None, a key, a bundle of functions no call reaches whole) as it is, a bundle's op preparing
        its functions in its own override (a GEMM's `Hooks`, `grouped_launch`)."""
        return prepared(value) if callable(value) else value

    def __call__(self, *args, **kwargs):
        # One path for every config (row 1866): bound once, the op's own config, a pin or a pick checked
        # against the call itself (`pinnable`: a template's legality), the heuristic otherwise. The launch's
        # key, which traces its hooks, is built only where a collector, a pin or a tuning read reads it. A
        # gradient's call of an op carrying its derivative is its pulled op's (`moded`), keyed and timed so.
        if (moded := self.moded()) is not self:
            return moded(*args, **kwargs)
        return self.run_bound(self.bind(*args, **kwargs))

    def run_bound(self, ba: tokamax.BoundArguments):
        """Execute this op on its bound arguments, including config selection and launch observation."""
        config = self.config
        collected = keyed = admission = None
        if config is None:
            collected = _cache.KERNEL_SEEN.value
            keyed = self.keyed(ba) if collected is not None else None
            if keyed is not None and self.candidate_dependent() and tuning_evidence.observing():
                admission = tuning_evidence.admission(self, _live_bucket(self, keyed), ba)
            config = self.taken(ba, keyed=keyed, admission=admission)
            if config is None:
                raise self.exhausted(ba)
        else:
            config = self.completed(ba, config)
            if not self.pinnable(ba, config):
                raise Unpinnable(type(self).__name__, config, self.unpinnable(ba, config))
        # The launch runs on its bound arguments, the facts its binding states from its operands (a
        # template's `bind`: a grouped launch's hooks' dtypes and accumulators) as its key reads them; its
        # kernels carry it in their names, so a compile's reports name it (`report.launching`).
        with report.launching(self, ba, config):
            if collected is not None and keyed is not None:
                # Recorded whole once its config resolves: its key, its config and the launch as its kernels
                # name it, which `tune` joins to the calls a run may make.
                knobs = self.tuning_config(config)
                collected.found.append(Observed(self, keyed, knobs, ba, report.launch_digest(),
                                                Placement.current(), admission))
            awaiting = report.awaiting()
            if awaiting is None:
                return self._fwd(*ba.args, config=config, **ba.kwargs)[0]
            return self._captured(ba, config, awaiting)

    def certified_walk(self, ba: tokamax.BoundArguments, config: Hashable
                       ) -> Callable[[tuple, dict], jax.Array | tuple[jax.Array, ...]] | None:
        """The kernels certification captures of a call of `ba` at `config` (`_captured`) and a resource
        derivation lowers (`lowering`), as a function of the call's arguments and keywords, where they are
        other than the call's own: a call whose program runs more than the launch it certifies (the attention
        forward's conditional, its rare scaled op beside the common one) states its walk. None, every other
        launch's: the call's own output (`_fwd`'s), captured once and run as captured."""
        del ba, config
        return None

    def _captured(self, ba: tokamax.BoundArguments, config: Hashable, awaiting: tuple):
        """The launch's call where its certification awaits it (`report.awaiting`): traced once into its
        program's jaxpr at its operands' own abstract values (a shard's in a shard_map), which certification
        replays and compiles aside (`report.capture`), and that jaxpr evaluated here, its equations bound into
        the program as the call's own trace binds them (a custom derivative's rule kept as its equation). A
        launch stating its walk (`certified_walk`) has that captured, and its call traced as it runs."""
        from jax.extend import core as jax_core

        arrays, fill = programs.holes((ba.args, ba.kwargs), lambda leaf: isinstance(leaf, jax.Array))
        walk = self.certified_walk(ba, config)

        def launched(*values):
            args, kwargs = fill(values)
            if walk is not None:
                return walk(args, kwargs)
            return self._fwd(*args, config=config, **kwargs)[0]

        closed, shapes = jax.make_jaxpr(launched, return_shape=True)(*arrays)
        report.capture(awaiting, closed)
        if walk is not None:
            return self._fwd(*ba.args, config=config, **ba.kwargs)[0]
        return jax.tree.unflatten(jax.tree.structure(shapes), jax_core.jaxpr_as_fun(closed)(*arrays))

    def exhausted(self, ba: tokamax.BoundArguments) -> report.Exhausted:
        """The refusal of a call of `ba` no config holds (`taken` None): none fits, or certification refused
        each that did."""
        return report.Exhausted(f"no config of {type(self).__name__} holds this call: none fits, or "
                                f"certification refused each that did (report.misses names them)")

    def taken(self, ba: tokamax.BoundArguments, *, keyed: tokamax.BoundArguments | None = None,
              admission: tuning_evidence.Admission | None = None) -> Hashable | None:
        """The config a call of `ba` takes: a pin, a tuned pick the call's shapes take, else its derived
        config as certification holds it (`_certified`); None where certification refuses every config the
        derivation offers, which a template's eligibility reads (`Template.holds`) so its route takes another
        implementation before the call. Certification is asked once a config a process (`report.certified`'s
        record), so the call's own taking after its route's asks no compile again."""
        if (pin := self.pinned(ba)) is not None:
            # A pin holds for the call's own shapes, as an explicit config does (`__call__`).
            if not self.pinnable(ba, pin):
                raise Unpinnable(type(self).__name__, pin, self.unpinnable(ba, pin))
            return pin
        pick = _pick(self, self.keyed(ba) if keyed is None else keyed, admission) if _READING.get() else None
        # A pick measured at another shape of its key the launch's own shapes cannot take is not taken.
        if pick is not None:
            config = self.completed(ba, pick.fastest_config)
            if self.pinnable(ba, config):
                return config
        derived = self.remaining(ba)
        return None if derived is None else self._certified(ba, derived)

    def _certified(self, ba: tokamax.BoundArguments, config: Hashable, *,
                   offered: Callable[[], Hashable | None] | None = None,
                   decided: Hashable | None = None) -> Hashable | None:
        """The derived `config`, or, where its kernels spill as the GPU assembles them alone
        (`report.certified`), each refused (`report.refuse_launch`, so its legality
        refuses it) and its misses recorded (`report.missed`: stepped where the next was derived),
        and the next in turn: a rung of it that holds (`_climbed`), else what the launch offers now
        (`offered`, its derivation's `remaining` unless a caller launches another form of its configs, a
        decode's streamed tile): the first whose kernels hold, `decided` uncertified where `offered` steps
        back to that already-decided terminal offer (recorded as stepped), or None where nothing is offered
        past the refused. An offer of a refused config again (its legality reads no refusal) has it kept, its
        program's compile left to read it (`report.settled`), and where its derivation offers it so
        (`keeps`), no program traced or lowered afresh for it (`report.keep_refusal`). A pinned or a tuned
        pick is a measured choice, not certified here: its program's compile reads it."""
        offered = offered or functools.partial(self.remaining, ba)
        seen = set()
        while config not in seen and (spilling := report.certified(self, ba, config)):
            seen.add(config)
            report.refuse_launch(self, ba, config, {binary.kernel for binary in spilling},
                                 {binary.kernel: binary.spilled_in for binary in spilling})
            # Each refused config stepped to the next refused one; the last, to its held rung or the offer.
            climbed, held = self._climbed(ba, config, spilling, seen)
            refused = [(config, spilling), *climbed]
            if held is None:
                refused += self._spanned(ba, config, spilling, seen)
            stepped = held if held is not None else offered()
            for (refusal, its), later in zip(refused, [*refused[1:], None], strict=True):
                report.missed(self, ba, refusal, its, stepped=later is not None or (
                    stepped is not None and stepped not in seen))
            if stepped is None:
                return None
            if decided is not None and stepped == decided:
                return decided
            config = stepped
        if config in seen and self.keeps(ba, config):
            report.keep_refusal(self, ba, config)
        return config

    def ladder(self, ba: tokamax.BoundArguments, config: Hashable) -> tuple[Hashable, ...]:
        """The configs below a refused `config` whose kernels spill too where both `config`'s and the last's
        do: `config`'s fields at each smaller block its derivation's own walk takes, within `config`'s
        register cap and residency (ptxas is not monotone across caps, kernel-templates.md), largest first;
        none unless the launch states them (`_spanned`), as no launch whose ladders were not measured
        monotone does."""
        del ba, config
        return ()

    def _spanned(self, ba: tokamax.BoundArguments, config: Hashable, spilling: tuple, seen: set
                 ) -> list[tuple[Hashable, tuple]]:
        """After `config` spilled (`spilling`), its ladder's last rung (`ladder`) certified, and where it
        spills too every rung between refused unasked: inferred from a launch's spilling being monotone in its
        block within one cap and residency, which every whole ladder certified held (FS-MONOTONE2 at
        base/kernels d612ccb2d: the attention backward's and training forward's gate cases at blocks 64 to
        256, sm90's 111 ladders and sm80's 110, 39 of them holding at some blocks and spilling at others, none
        spilling below a block that held). An all-spilling ladder of n rungs certifies two, not n (row 7938:
        the accurate backward's dQ 25 to 100 s cold). A wrong inference costs a tile, never a result. Where
        the last holds or cannot be certified, nothing is inferred and the derivation walks the rungs in turn;
        the last's refusal returned for its miss (`_certified`'s), the rungs inferred refused for `config`'s
        kernels."""
        rungs = [rung for rung in self.ladder(ba, config) if rung not in seen]
        if len(rungs) < 2:
            return []
        last = rungs[-1]
        found = report.certified(self, ba, last)
        if not found:
            return []
        for rung, kernels in ((last, found), *((rung, spilling) for rung in rungs[:-1])):
            seen.add(rung)
            report.refuse_launch(self, ba, rung, {binary.kernel for binary in kernels},
                                 {binary.kernel: binary.spilled_in for binary in kernels})
        return [(last, found)]

    def remaining(self, ba: tokamax.BoundArguments) -> Hashable | None:
        """The config the launch's derivation offers `ba` now, its refusals read (`_get_heuristics_config`'s);
        None where it offers none (a template's, `Template.remaining`)."""
        return self._get_heuristics_config(ba)

    def keeps(self, ba: tokamax.BoundArguments, config: Hashable) -> bool:
        """Whether the launch's derivation offers `config` again past its refusal, so no program is traced or
        lowered afresh for it (`report.keep_refusal`): none, unless an op whose derivation reads its operands'
        shapes alone states it (`offered_again`, `norm_swiglu._Rows`'). A settle asks it after the trace that
        bound `ba` ended, where a derivation reading its operands' values (a grouped GEMM's group sizes) would
        read that trace's tracers (test_compile_ahead's: UnexpectedTracerError)."""
        return False

    def offered_again(self, ba: tokamax.BoundArguments, config: Hashable) -> bool:
        """`keeps` for an op whose derivation reads its operands' shapes alone: no rung above `config`
        (`rungs`) and no ladder below it (`ladder`) to step to, and what it offers now (`remaining`, its
        refusals read) `config` itself, as a block no refusal is read for offers it."""
        return (next(iter(self.rungs(ba, config)), None) is None and not self.ladder(ba, config)
                and self.remaining(ba) == config)

    def emitted(self, config: Hashable, kernel: str) -> Hashable:
        """What the kernel named `kernel` reads of `config` as it is emitted, its identity's part beside its
        launch's (`report.named`): the whole config, unless the op states a part of it each kernel reads
        alone, so that a change to one kernel's part leaves every other kernel the module it was. A stated
        part that leaves out what its kernel reads would serve a stale kernel; the gate's property holds it
        (test_recurrence_mosaic's one module a kernel's identity)."""
        del kernel
        return config

    def rungs(self, ba: tokamax.BoundArguments, config: Hashable) -> Iterator[Hashable]:
        """The configs above a refused `config` its derivation steps through in turn, each the same launch
        with one more of a resource the assembler alone decides (a recurrence's producer registers, a
        setmaxnreg step a rung), up to the most the family allows: none unless the launch states them."""
        del ba, config
        return iter(())

    def _climbed(self, ba: tokamax.BoundArguments, config: Hashable, spilling: tuple, seen: set
                 ) -> tuple[list[tuple[Hashable, tuple]], Hashable | None]:
        """`config`'s rungs (`rungs`), its kernels `spilling`, certified one after another until one holds,
        which `_certified` takes next whatever its launch offers; each rung before it refused, returned with
        its spilling kernels for its misses (`_certified`'s), beside the rung that held (None where none
        did). In turn, not in threaded rounds: a rung's certification is mostly its launch's trace and
        Mosaic GPU lowering, Python that holds the GIL, so a round of N rungs cost N rungs' work however
        many threads ran it, and every rung past the one that held was spent for nothing (a 4B decision
        step's start on a GH200 certified 13 rungs of one reverse launch at once, each 15 s traced and 17 s
        lowered under that contention, M-MC-18 at 54416de4b; row 7287: an sm80 key-bias backward 161.3 s in
        turn against 189.5 s in four rounds). A rung certification cannot read (`report.certified`'s None:
        the assembler rejects it, or XLA compiles it nowhere alone) never holds: it is refused for the
        kernels that spilled at `config`. The assembler reports whether a config holds, never what it would
        need (its stack frame stays a word or two at every rung short of one that holds), so rungs are
        asked, not computed."""
        refused = []
        named = {binary.kernel for binary in spilling}
        for rung in self.rungs(ba, config):
            found = report.certified(self, ba, rung)
            if found == ():
                return refused, rung
            seen.add(rung)
            report.refuse_launch(self, ba, rung, {binary.kernel for binary in found} if found else named,
                                 {binary.kernel: binary.spilled_in for binary in found or ()})
            refused.append((rung, found or ()))
        return refused, None

    def variants(self, ba: tokamax.BoundArguments) -> tuple[Hashable, ...]:
        """The configs an opt-in tuning run (`tune`) times for `ba`: the launch's heuristic alone, or, where
        it states them, its derived config first and a few legal neighbours of it (the next legal block
        either side, a stage more or fewer), each proven against the accuracy gate at its tests' shapes
        (tests/tuned.py). Nothing else is timed, and a tuner's win over the first is a gap in the
        derivation, fixed there for the whole family."""
        return (ba.heuristics_config,)

    def tuning_config(self, config: Hashable) -> Hashable:
        """The knobs a timing names; `completed` binds their execution-only fields at the live call."""
        return config

    def _get_autotuning_configs(self, ba: tokamax.BoundArguments) -> set[Hashable]:
        return {self.tuning_config(config) for config in self.variants(ba)}

    def pinned(self, ba: tokamax.BoundArguments, *, exact: bool = False) -> Hashable | None:
        """The pin a block holds for this launch (`pinned`): its launch's (the pin at its key in the store,
        `_launch_key`: its op whole, a scaled attention forward's apart from its common one), else its
        kind's, as the launch of `ba` takes it (`completed`); None where none is held. An exact
        lookup does not inherit a class pin: a rewritten binding resolves its own class default."""
        pins = dict(_cache.KERNEL_PINS.value)
        keyed = any(isinstance(pinned, tuple) for pinned in pins)
        if keyed and (config := pins.get(_launch_key(self.keyed(ba)))) is not None:
            return self.completed(ba, config)
        return self.completed(ba, pins[type(self)]) if not exact and type(self) in pins else None

    def pin_refuses(self, ba: tokamax.BoundArguments) -> bool:
        """Whether a pin held for this launch refuses `ba`, where `taken` raises `Unpinnable`: a caller
        that runs the call's products in another form where it does asks this (`gemm`'s side-by-side and
        chained launches; row 8694)."""
        pin = self.pinned(ba)
        return pin is not None and not self.pinnable(ba, pin)

    def completed(self, ba: tokamax.BoundArguments, config: Hashable) -> Hashable:
        """A pinned or explicit `config` as the launch of `ba` takes it, the parts it leaves to the launch
        derived once (a Mosaic forward's natural rewalk, `MosaicForward.completed`): itself, where the
        launch derives nothing beside it."""
        del ba
        return config

    def pinnable(self, ba: tokamax.BoundArguments, config: Hashable) -> bool:
        """Whether a pin (or a stored pick) may name `config` for the launch of `ba`: any config of its
        type, where the launch states no rules of its own."""
        del ba
        return isinstance(config, self.config_cls)

    def unpinnable(self, ba: tokamax.BoundArguments, config: Hashable) -> str:
        """Why the launch of `ba` cannot take `config`."""
        del ba, config
        return f"it is no {self.config_cls.__name__}"

    def keyed(self, ba: tokamax.BoundArguments) -> tokamax.BoundArguments:
        """`ba` as its key reads it, where its space, heuristic and measurement
        are read: its arrays as their shapes and dtypes, as tokamax keys them,
        the token-counted ones at their key's shapes, so a pick holds for every
        shape a key covers, and the op as its picks name it (`_identity`).
        A launch's GPU model is then read from the context, never from a
        traced array: asking one for its devices raises an error that walks
        the whole trace to say where the array came from, which was 111 s of
        the packed Qwen3.5-0.8B step's 330 s compile on an A100 (ledger 554)."""
        def shaped(name: str, value):
            if name in self.ROWS and value is not None:
                return bucketed(jax.ShapeDtypeStruct(value.shape, value.dtype))
            return shapes(value)
        return tokamax.BoundArguments(_identity(self), {name: shaped(name, value)
                                                        for name, value in ba.arguments.items()})

    def get_autotuning_cache(self, device_kind: str | None = None) -> _Picks:
        """Dew's picks for this op on GPUs of `device_kind` (the default
        device's for None), the cache tokamax reads a launch's pick from; the
        store is read in at the first lookup of each GPU model."""
        kind = device_kind or get_default_device().device_kind
        with _LOADING:
            if kind not in _LOADED:
                for key, picks in _stored_picks(kind).items():
                    _PICKS.setdefault(key, _Picks()).update(picks)
                    _TIMINGS.setdefault(key, _Picks()).update(picks)
                _LOADED.add(kind)
            return _PICKS.setdefault((_identity(self), kind), _Picks())

    def _get_autotuning_cache_key(self, ba: tokamax.BoundArguments) -> Mapping[str, object]:
        key = super()._get_autotuning_cache_key(ba)
        return type(key)({name: bucketed(spec) if name in self.ROWS and spec is not None
                          else self.identified(name, spec) if name in self.HOOKS else spec
                          for name, spec in key.items()})

    def padded(self, ba: tokamax.BoundArguments, config) -> float | None:
        """The share of the launch's tile grid at `config` outside its operands' extents, the work its
        tiles' tails compute of nothing (`report.Launch.padded`, row 2772); None where the launch states
        none, as a launch of no template's."""
        return None

    def traced(self, name: str, value: Callable | str | None) -> str | None:
        """The hook field or argument `name`'s value as this op's picks key it: what each function in it
        computes (`program`, at the arguments the template traces it at), the rest of it as it is. An op
        naming `HOOKS` defines it."""
        raise NotImplementedError(f"{type(self).__name__} names hooks {self.HOOKS} but no way to trace them")

    def identified(self, name: str, value: Callable | str | None) -> str | None:
        """The hook field or argument `name`'s value as a launch's identity reads it every launch, tuning or
        not (`report._identity`: its kernels' names, its refusals): what it computes (`traced`), traced
        once for each of its callable objects while they live, at this op's layouts and under the trace's
        configuration (`_TRACED`, `_held_key`: a model's layers share their hooks, and a launch's identity
        traces none of them again). A key already as it is.

        The invariant: two hooks share an identity only where they lower to one program, the same equations
        and constants, under one configuration: the identity is the program's own digest (`program`), held
        for the objects it was traced from, never a description of them (a callable's parts need not say
        what its call reads)."""
        if value is None or isinstance(value, str):
            return self.traced(name, value)
        try:
            leaves: list = []
            place = (type(self), name, jax_config.trace_context(), _held_key(value, leaves),
                     tuple((field.name, getattr(self, field.name)) for field in dataclasses.fields(self)
                           if field.name not in (*self.HOOKS, "config", "vjp")))
            hash(place)
        except TypeError:
            # A part no hash holds (an array, a closure over a list): traced once a call (`one_call`).
            return self._traced_once(name, value)
        found = _TRACED.get(place)
        if found is not None and all(ref() is leaf for ref, leaf in zip(found[0], leaves, strict=True)):
            return found[1]
        key = self.traced(name, value)
        try:
            # The cache the callback drops its entry from bound as it is made: a leaf collected as the
            # interpreter exits outlives the module's globals, `_TRACED` then None.
            refs = tuple(weakref.ref(leaf, lambda _, place=place, held=_TRACED: held.pop(place, None))
                         for leaf in leaves)
        except TypeError:
            # A callable no weak reference holds: traced each time.
            return key
        _TRACED[place] = (refs, key)
        return key

    def _traced_once(self, name: str, value) -> str | None:
        """`traced`, once a kernel call's making (`one_call`) for each value, this op's layouts and the
        trace's configuration, the value kept beside its key while the call lasts; each time outside one (a
        decode step's planning and launch read one trace of a closure hook, train 1472's review)."""
        key = ("identified", type(self), name,
               tuple((field.name, getattr(self, field.name)) for field in dataclasses.fields(self)
                     if field.name not in (*self.HOOKS, "config", "vjp")))
        try:
            hash(key)
        except TypeError:
            # An op whose fields hold a value no hash takes (a list its dataclass keeps) traces each time.
            return self.traced(name, value)
        return once_a_call(value, key, lambda: self.traced(name, value))

    def lowering(self, ba: tokamax.BoundArguments, config) -> tuple[Callable, tuple]:
        """The launch of `ba` at `config` as a resource derivation lowers it (never run), or with `config`
        None at the config a call of it takes (`__call__`: derived, and where a device certifies launches
        certified as it traces, `report.certified`, a config whose kernels spill refused and the next taken):
        a function of the call's arrays, making this launch's kernels alone (its walk where it states one,
        `certified_walk`), and their abstract values; compiled, not interpreted, where the launch takes
        `interpret`."""
        leaves, treedef = jax.tree.flatten((ba.args, ba.kwargs))
        held = [hasattr(leaf, "shape") and hasattr(leaf, "dtype") for leaf in leaves]
        walk = None if config is None else self.certified_walk(ba, config)

        def fn(*arrays):
            given = iter(arrays)
            args, kwargs = jax.tree.unflatten(treedef, [next(given) if array else leaf
                                                        for leaf, array in zip(leaves, held, strict=True)])
            if "interpret" in kwargs:
                kwargs = {**kwargs, "interpret": False}
            if config is None:
                return self(*args, **kwargs)
            # Traced as a call of it is (`__call__`): its kernels carry the launch's digest, and the register
            # models they state are the launch's (`report.Launch.kernels`).
            with report.launching(self, ba, config):
                if walk is not None:
                    return walk(args, kwargs)
                return self._fwd(*args, config=config, **kwargs)[0]

        return fn, tuple(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                         for leaf, array in zip(leaves, held, strict=True) if array)

    def operands(self, specs: list[jax.ShapeDtypeStruct], seed: int) -> list[jax.Array]:
        """Arrays at `specs` to time the launch on: normal floats, zero integers."""
        keys = jax.random.split(jax.random.key(seed), len(specs))
        return [jax.random.normal(key, spec.shape, spec.dtype) if jnp.issubdtype(spec.dtype, jnp.floating)
                else jnp.zeros(spec.shape, spec.dtype) for key, spec in zip(keys, specs, strict=True)]


_Structure = tuple[jax.tree_util.PyTreeDef]
"""A tree's structure in a one-element tuple: JAX declares `PyTreeDef` as a value, which a type admits only
inside another (`dew.nn.kernels.options._Structure`)."""


@dataclasses.dataclass(eq=False)
class _Held:
    """A launch's held trace (`lowered_once`): its program, its outputs' structure and the kernels it named
    (`report.naming`); the facts it read are its holder's (`_cache.holding`)."""

    jaxpr: jax_core.Jaxpr
    outputs: _Structure
    named: tuple

    @functools.cached_property
    def bound(self) -> Callable:
        """One jit of the held trace, which a model's layers' calls share: its key holds its launch, so its
        kernels' calls carry the launch they are bound for as they were traced. The trace's own, so a trace
        its holder lets go of releases its jit with it."""
        (outputs,) = self.outputs
        run = jax_core.jaxpr_as_fun(self.jaxpr)
        return owned_program(lambda *operands: jax.tree.unflatten(outputs, run(*operands)))


LAUNCHES_HELD = 4096
"""The traces `lowered_once` holds a launch, the least recently taken dropped past it."""


def lowered_once(static: tuple[str, ...], *, configured: tuple[str, ...] = (), at: str | None = None,
                 kernels: Callable[[Callable, Mapping], Collection[str]] | None = None,
                 unless: Callable[[], bool] = lambda: False) -> Callable[[Callable], Callable]:
    """A kernel launch jitted with the arguments its signature names among `static` static: JAX keys its
    program on them and on its operands' shapes and dtypes, so each configuration is traced and lowered
    once however many layers, passes and recomputations call it, and no operand is held (a model's layers'
    identical kernels were each lowered again: a 9B step lowered 880 RMS norm calls for 15 programs, row
    2440). The launch tracing it is a static too (`report.launch_digest`): its kernels' names carry it, so
    two launches whose statics meet (a GEMM's 4089 and 4096 rows, padded alike) trace apart, each kernel
    named for its own, and a spill refuses the launch that compiled it (row 2941). A call whose static
    arguments reach a function closing over values (`holdable`), or one `unless` names (a plan tracing
    every call), runs the launch itself: jit's cache would keep the closure, and any array it reaches,
    alive. Its kernels are of the form all its static arguments state but the `configured` ones, those the
    template says its launch's config carries (which its kernels' names read through `KernelOp.emitted`)
    (`report.forming`): a launch whose statics differ outside its config (a forward keeping its inverses or
    not, a training call's attention forward and a forward alone) traces each kernel of a name apart, and a
    template that says nothing names every static. The static `at` names carries the config its kernels are
    emitted at, a level of the launch's (a training call's tiles or its forward's), whose part each kernel's
    name reads (`report.forming`'s `at`).

    A launch's trace is held under all it is given and the launch tracing it: its static arguments, its
    operands' types, the trace state (`options.trace_context`, the launch apart, `report.replayed`) and
    the launch (`report.launch_metadata`), whose identity and config its kernels' names read
    (`report.named`), taken where each fact it read answers as it did (`_cache.holding`, made again
    where one answers otherwise; `LAUNCHES_HELD` of them): a launch given the same traces once however many
    layers and passes call it, each call binding the trace its launch made, its kernels' calls carrying
    that launch as they were traced
    (`mosaic.compiler_params`) and named for it again (`report.renamed`). The `configured` statics are
    given narrowed to what the kernels the launch builds read of them (`kernels`, the names a launch's
    builder takes, each config's `at`): a producer's raise leaves every other launch of a config given
    what it was, its trace held (a ladder's rungs traced each of a launch's kernels again, 114 traces of
    20 kernels for a 4B decoder's step, FS-EST-REPEATS). A launch naming a kernel it does not say it
    builds is refused, as it was given none of that kernel's config."""
    def decorate(launch: Callable) -> Callable:
        signature = inspect.signature(launch)
        names = tuple(name for name in static if name in signature.parameters)
        held: collections.OrderedDict[Hashable, Held[_Held | None]] = collections.OrderedDict()

        def calling(arguments: Mapping[str, object]):
            # `launch` called with `arguments` by name, as `signature.bind` gave them.
            bound_ = inspect.BoundArguments(signature, collections.OrderedDict(arguments))
            return launch(*bound_.args, **bound_.kwargs)

        @functools.wraps(launch)
        def called(*args, **kwargs):
            given = dict(signature.bind(*args, **kwargs).arguments)
            builds = None if kernels is None else frozenset(kernels(launch, given))
            if builds is not None:
                given.update({name: given[name].at(builds) for name in configured
                              if given.get(name) is not None})
            # Each static argument but those its config carries, keyed as a key kept beyond this process is.
            form = opaque(parameter_key(tuple(
                (name, given[name]) for name in names if name in given and name not in configured)))
            with report.forming(form, at=None if at is None else given.get(at)):
                if unless() or not all(holdable(given[name]) for name in names if name in given):
                    return calling(given)
                statics = {name: given[name] for name in names if name in given}
                leaves, operands = jax.tree.flatten({name: value for name, value in given.items()
                                                     if name not in statics})
                with report.replayed():
                    state = options.trace_context()
                # Its kernels' names read the launch tracing it (`report.named`: its identity and the part
                # of its config each emission reads), so a trace is held for that launch.
                metadata = report.launch_metadata()
                key = (tuple(statics.items()), operands, tuple(map(jax.typeof, leaves)), state, metadata)
                made = []

                def making() -> _Held | None:
                    def traced(*values):
                        return calling({**statics, **jax.tree.unflatten(operands, values)})

                    with report.naming() as named:
                        program = owned_program(traced).trace(*leaves)
                    strays = {assembled.kernel_of(took)[0] for _, _, took in named if took is not None
                              and builds is not None and assembled.kernel_of(took)[0] not in builds}
                    if strays:
                        raise ValueError(f"{launch.__qualname__} builds {sorted(strays)}, which it does not "
                                         f"say it builds ({sorted(builds or ())}): it was given none of "
                                         "their config")
                    if len(program.jaxpr.in_avals) != len(leaves):
                        # It read a value of the trace around it that is none of its operands, which its
                        # program takes ahead of them: no function of its key, so none is held and each call
                        # runs the launch itself, as a static that may reach an array does.
                        return None
                    made.append(_Held(program.jaxpr, (jax.tree.structure(program.out_info),), tuple(named)))
                    return made[-1]

                found = _cache.holding(held, key, making, LAUNCHES_HELD)
                if found is None:
                    return calling(given)
                if not made:
                    # A held trace taken: its kernels named for this launch again.
                    report.renamed(found.named)
                return found.bound(*leaves)

        return called

    return decorate


def holdable(value: Hashable | jax.Array) -> bool:
    """Whether a cache may hold `value` without holding an array through it: no array, and no function of
    a closure, bound method or callable object but a dataclass (a hook reading an operand's shape may reach
    the array its call made), no tracer (a traced ref's among them), no mutable container (a default may
    hold one, though a static argument is hashable: what it holds may change after it is held) and no value
    holding itself (a dataclass a field of its own), within a partial's arguments, a function's defaults
    (keyword-only ones too), a tuple's or frozenset's items, an unchangeable mapping's keys and values
    (`targets.Frozen`: a GPU target's peaks) or a dataclass's fields alike."""
    return _holdable(value, set())


def _holdable(value: Hashable | jax.Array, path: set[int]) -> bool:
    """`holdable` of `value` within the values on the walk's `path`, by identity, those holding it."""
    if id(value) in path:
        return False
    if isinstance(value, (jax.Array, np.ndarray, jax.core.Tracer)) or inspect.ismethod(value):
        return False
    if isinstance(value, functools.partial):
        return _held(value, (value.func, *value.args, *value.keywords.values()), path)
    if inspect.isfunction(value):
        return value.__closure__ is None and _held(
            value, (*(value.__defaults__ or ()), *(value.__kwdefaults__ or {}).values()), path)
    if type(value) is targets.Frozen:
        # Its own unchangeable copy (a GPU target's peaks, `GpuTarget.__post_init__`, held whole where every
        # launch of a target is one held trace, row 2102): its keys and values.
        return _held(value, (*value.keys(), *value.values()), path)
    if isinstance(value, (list, set, bytearray, Mapping)):
        # Mutable, or a view of what is (a read-only proxy of its caller's dict): what a cache keyed on it
        # holds may change after, and it may hold itself.
        return False
    if isinstance(value, (tuple, frozenset)):
        return _held(value, value, path)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        parts = [getattr(value, field.name, _UNSET) for field in dataclasses.fields(value)]
        # A field left unset (`init=False`, never assigned): no value a cache keys on, the hook run uncached.
        return not any(part is _UNSET for part in parts) and _held(value, parts, path)
    # Any other callable object (a hook class's instance) may hold an array its call reads, which no check
    # sees; a class is a value.
    return isinstance(value, type) or not callable(value)


_UNSET = object()
"""A dataclass field's value where it holds none (`_holdable`)."""


def _held(value: Hashable | jax.Array, parts: Iterable, path: set[int]) -> bool:
    """Whether each of `value`'s `parts` is holdable (`_holdable`), `value` on the walk's `path` while they
    are read, as `terms.py`'s walks keep theirs: one set a walk, a sibling's reference no cycle."""
    path.add(id(value))
    try:
        return all(_holdable(part, path) for part in parts)
    finally:
        path.discard(id(value))


def program(function: Callable, *arguments: jax.ShapeDtypeStruct) -> str:
    """What `function` computes, traced at `arguments`, as a key: a digest of its jaxpr's structure (each
    equation's primitive, operands in binding order, parameters and output types, a nested jaxpr's alike) and
    of the values of the arrays it closes over, the same in every process, so every process keys a launch
    alike and takes process 0's config (`_settle`). Never its printed form: JAX's printer took a launch's
    hooks seconds a step (the class of the algebra pass's printed terms). A captured array that is itself
    traced (a value of the enclosing computation) is data the compiled launch reads, so it keys by its shape
    and dtype alone. Traced in no mesh (`programs.meshless`): a launch's function computes a tile at a time,
    the same under whatever mesh its call traces in, so the launch keys, and names its kernels, alike in its
    program and in certification's own placement, whose kernels ptxas assembled differently under another
    name (row 8532)."""
    # A prepared hook by its source, which its rewritten form computes the same values of (`Prepared`).
    traced = function.source if isinstance(function, Prepared) else function
    # A fresh function, which JAX's tracing cache keys by its identity: it keys a callable by equality, so an
    # equal hook of another call would take this one's program.
    with programs.meshless():
        closed = jax.make_jaxpr(lambda *values: traced(*values))(*arguments)
    return tuning_evidence.fingerprint(closed)


def _identity(op: tokamax.Op) -> tokamax.Op:
    """`op` as its picks name it: without the config and the vjp a call sets, its hook fields by what they
    compute, read once for each hook while it lives (`KernelOp.identified`: the same digest a tuning run's
    picks persist under across checkouts and every launch's identity reads, `report._identity`, a model's
    shared hooks traced once, row 14185); its `pulled` out of the repr that identity reads, a launch's
    certification keying its reverse mode itself (`report.certified`)."""
    if not isinstance(op, KernelOp):
        return op.replace(config=None, vjp=None)
    fields = {field.name for field in dataclasses.fields(op)}
    hooks = {name: op.identified(name, getattr(op, name)) for name in op.HOOKS if name in fields}
    return op.replace(config=None, vjp=None, **hooks)


class Placement(NamedTuple):
    """Where a launch traced (`Observed.placed`): the context's abstract mesh, whose GPU model keys its picks
    (an abstract GPU's, `Trainer.lower_for`'s), its concrete mesh, whose devices state the GPU's own facts,
    empty where it traced under none, and the device assumed (`generation.assumption`: a GPU's target and
    its facts, an RTX 4080's 76 multiprocessors where its catalog model states 58), None where none was."""

    abstract: jax.sharding.AbstractMesh
    concrete: jax.sharding.Mesh
    assumption: generation.Assumption | None = None

    @classmethod
    def current(cls) -> Placement:
        """The context's own."""
        return cls(jax.sharding.get_abstract_mesh(), mesh_lib.get_concrete_mesh(), generation.assumption())

    def __reduce__(self) -> tuple:
        """Rebuilt in another process (a prepare's record, `arm_store`) whole but for its concrete devices,
        this process's, none of another's."""
        return Placement, (self.abstract, mesh_lib.empty_concrete_mesh, self.assumption)


def _mesh_kind(placed: Placement) -> str:
    """The GPU model a launch traced at `placed` keys its picks by, as tokamax reads a launch's cache: its
    abstract mesh's abstract device's (an abstract GPU's, `Trainer.lower_for`'s), else the default device's;
    its concrete mesh states the GPU's facts alone (`Placement`)."""
    return (placed.abstract.abstract_device or get_default_device()).device_kind


def _live_bucket(op: KernelOp, keyed: tokamax.BoundArguments) -> tokamax.BoundArguments:
    """The executable op on the key's shapes. Its persisted fingerprint names its hooks, but cannot
    determine whether they fit at a candidate's tile."""
    return tokamax.BoundArguments(op, keyed.arguments) if keyed.op is not op else keyed


def _pick(op: KernelOp, keyed: tokamax.BoundArguments, admission: tuning_evidence.Admission | None = None
          ) -> Timings | None:
    """Look up the persisted key, admitting its pick only in the live call's space at those shapes."""
    stored = keyed.cached_autotuning_data
    if not isinstance(stored, Timings):
        return None
    bucket = _live_bucket(op, keyed)
    if not op.candidate_dependent():
        return stored if stored.fastest_config in bucket.autotuning_configs else None
    ordered = sorted(stored.prune_errors().items(), key=lambda timed: timed[1].median_evaluation_time_ms)
    for config, timing in ordered:
        digest = timing.metadata.get("program")
        if digest is None:
            continue
        if admission is not None:
            matches = admission.programs.get(config) == digest
        else:
            matches = (config in bucket.autotuning_configs and
                       digest == tuning_evidence.fingerprint(tuning_evidence.candidate(op, bucket, config)))
        if matches:
            return Timings({config: timing})
    return None


@contextlib.contextmanager
def _placed_in(placed: Placement) -> Iterator[None]:
    """The placement `placed` in effect, whose GPU a launch traced at it was chosen for: its picks read, its
    space and its derived config taken there (`Observed.placed`), its concrete mesh's devices' and its
    assumed target's own facts among them (`generation.reassumed`: the target `assumed` held as it traced,
    whatever the caller assumes), entered from no mesh but its own (`programs.meshless`: the caller's may be
    of another size, which JAX refuses to swap for it, or a concrete one whose devices
    `generation.placed_device` would read first), then its abstract mesh (`jax.sharding.use_abstract_mesh`);
    an empty one no mesh at all (a launch traced under none, the default device's)."""
    concrete = None if placed.concrete.empty else placed.concrete
    with (programs.meshless(concrete), jax.sharding.use_abstract_mesh(placed.abstract),
          generation.reassumed(placed.assumption)):
        yield


def bucketed(spec: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
    """`spec` with its leading (token) axis at the next power of two."""
    return jax.ShapeDtypeStruct((1 << max(spec.shape[0] - 1, 0).bit_length(), *spec.shape[1:]), spec.dtype)


def _resource_exhausted(error: Exception) -> bool:
    """Whether a config failed for a block past the GPU's own resources, the failures a config of a
    launch's space may meet on a GPU it was not declared for: its shared memory as XLA's compile
    reports it ("RESOURCE_EXHAUSTED: Shared memory size limit exceeded"), or its registers or threads as
    the driver refuses the launch (CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, which XLA passes on as an
    INTERNAL error naming it). Any other failure, device memory's included, is the kernel's or the
    tuner's, and propagates."""
    from dew.nn.kernels.templates.report import shared_asked

    return shared_asked(error) is not None or "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES" in str(error)


def materialized(op: KernelOp, ba: tokamax.BoundArguments):
    """The arrays the tuner times `ba` on, `op.operands` of its `ShapeDtypeStruct` arguments, and
    `fill(arrays) -> (args, kwargs)`, its arguments with those arrays (or traced ones) in their places."""
    def described(leaf) -> bool:
        return isinstance(leaf, jax.ShapeDtypeStruct)

    shapes, fill = programs.holes((ba.args, ba.kwargs), described, is_leaf=described)
    return op.operands(shapes, 0), fill


def _candidates(op: KernelOp, ba: tokamax.BoundArguments) -> list[Hashable]:
    """The configs of `ba`'s launch (at its key's shapes) the tuner times (`_measured`): each of the op's
    space the call takes (`KernelOp.pinnable`: one it refuses, measured, raised `Unpinnable` and ended the
    run, row 5326, a Triton forward's 128 x 128 tile holding 320 registers a thread) and the GPU's assembler
    does not refuse alone, as a run's derivation certifies a config (`report.certified`: it spills, or
    serializes its warpgroup MMAs), each certified in turn, as a ladder's rungs are (`KernelOp._climbed`); a
    config certification cannot compile alone stays, its own compile the judge. Uncertified, a spilling config
    was timed, as slow as its spills, and could be chosen."""
    bucket = _live_bucket(op, ba)
    return [config for config in bucket.autotuning_configs if _timeable(op, bucket, config)]


def _timeable(op: KernelOp, ba: tokamax.BoundArguments, config: Hashable) -> bool:
    """Whether the tuner may time `config` for `ba`'s launch (`_candidates`): the launch takes it as a pin
    (`KernelOp.pinnable`), and the GPU's assembler does not refuse it alone (`report.certified`)."""
    completed = op.completed(ba, config)
    return op.pinnable(ba, completed) and not report.certified(op, ba, completed)


def _candidate_compiles[Compiled](op: KernelOp, ba: tokamax.BoundArguments, calls: Sequence[Observed],
                                  compiled: Callable[[Hashable], Compiled]
                                  ) -> dict[Hashable, concurrent.futures.Future[Compiled]]:
    """`compiled` of each config of `ba`'s launch (`_measurable`), each on a thread of the process's compile
    slots (`report.compile_threads`) at the first call's placement (the context's where none), the caller's
    trace context carried in (`_cache.carried`: a pool's thread starts with none), every compile done as
    this returns."""
    configs = _measurable(op, ba, calls)
    placed = calls[0].placed if calls else Placement.current()
    with _placed_in(placed):
        entered = _cache.carried()

    def at(config):
        with entered(), _placed_in(placed):
            return compiled(config)

    with concurrent.futures.ThreadPoolExecutor(report.compile_threads()) as pool:
        return {config: pool.submit(at, config) for config in configs}


def _measurable(op: KernelOp, ba: tokamax.BoundArguments, calls: Sequence[Observed]) -> list[Hashable]:
    """The configs of `ba`'s launch the tuner times: of its space each of `calls` reads at its own placement
    (`autotuning_configs`, its derivation and variants its GPU's), in the first's order, those every call
    takes as its pick (`_takes`) and may time (`_timeable`, a certification that may compile, asked of the
    configs the spaces and legality leave alone); of its space in the context where no call is given."""
    if not calls:
        return _candidates(op, ba)
    return [config for config in _takes(calls) if all(_timeable_at(call, config) for call in calls)]


def _timeable_at(call: Observed, config: Hashable) -> bool:
    """`_timeable` of `call`'s keyed launch at its placement."""
    if call.admission is not None:
        return tuning_evidence.replay(call.admission.programs[config]) is not None
    with _placed_in(call.placed):
        return _timeable(call.op, _live_bucket(call.op, call.keyed), config)


def _measured(op: KernelOp, ba: tokamax.BoundArguments, calls: Sequence[Observed] = ()) -> Timings:
    """Every candidate config of `ba`'s launch its `calls` may time and take (`_measurable`, each read at its
    call's placement, its GPU's facts its own), each compiled on a thread at the first call's placement (its
    context carried into the thread, `_cache.carried`, where a pool's worker started with none) and timed
    alone on the device attached: the device time it reads for the launch's own kernels
    (`dew.telemetry.benchmark.device_time`: CUPTI's on a GPU, a profiler capture's ops on a TPU), each run
    behind an eviction, so every config starts with its operands out of a GPU's cache
    (`benchmark.eviction`, none on a TPU). No `calls`: the context's own placement and space."""
    from dew.telemetry.benchmark import CuptiHeld, NoKernels, behind, device_time, eviction

    arrays, fill = materialized(op, ba)
    flush = eviction()
    admission = calls[0].admission if calls else None
    replays = tuning_evidence.bound_replays(admission)

    def compiled(config):
        configured = op.replace(config=config)

        def run(*arrays):
            args, kwargs = fill(list(arrays))
            return configured(*args, **kwargs)

        # A pulled op's call timed as reverse mode runs it (`report.reversed_run`), its backward's kernels
        # read beside its forward's, as certification compiles it: a forward's time alone picked a pulled
        # call's backward unseen (row 12340, the selective scan's tokens a thread, which its forward reads
        # none of).
        timed = report.reversed_run(run) if op.pulled else run
        if admission is not None:
            timed = replays[config]

        def launched(arrays):
            return timed(*arrays)

        start = time.perf_counter()
        # A candidate's lowering and its compile timed apart, the compile of its config as it is, never
        # refused and lowered afresh (`OuterProgram.compiled`). The launch runs behind the flush, which reads
        # the whole buffer through the cache. A GPU's without command buffers, which CUPTI does not read whole
        # (`benchmark.Ungraphed`); a TPU runs none.
        ungraphed = UNGRAPHED_OPTIONS if jax.default_backend() == "gpu" else None
        lowered = owned_program(behind(launched), step=ungraphed).lower(flush, (arrays,))
        # Through Dew's one call of XLA's compile (`report.xla_compiled`): in one of this process's compile
        # slots, a step's launch waiting on its measurement, under the options its target takes (`targeted`).
        middle = time.perf_counter()
        executable = report.xla_compiled(lowered, None)
        return executable, (middle - start) * 1e3, (time.perf_counter() - middle) * 1e3

    timings: dict[Hashable, tokamax.BenchmarkData | Exception] = {}
    read = {}
    futures = _candidate_compiles(op, ba, calls, compiled)
    configs = list(futures)
    # The device reads every run, the flush's own first. CUPTI takes one subscriber, a TPU one capture, so
    # where a profile capture holds it, from the first run or any later one,
    # the launch keeps its heuristic until a later compile.
    try:
        with device_time() as device:
            for config, future in futures.items():
                try:
                    executable, lowering, compiling = future.result()
                    # Judge the actual replay executable, not a certification at a different shape or
                    # a queued verdict from the enclosing capture. Never time a spilling candidate.
                    if admission is not None and jax.default_backend() == "gpu":
                        refused = [b.kernel for b in assembled.binaries(executable) if b.refused]
                        if refused:
                            timings[config] = ValueError(f"candidate binaries refused: {refused}")
                            continue
                    runs = [device.behind(executable, flush, arrays) for _ in range(REPEATS)]
                except jax.errors.JaxRuntimeError as error:
                    if not _resource_exhausted(error):
                        raise
                    timings[config] = error
                    continue
                except NoKernels as error:
                    # The device read none of the config's own kernels: its time would read as zero, so no
                    # pick.
                    timings[config] = error
                    continue
                read[config] = runs, lowering, compiling
    except CuptiHeld as error:
        return Timings(dict.fromkeys(configs, error))
    evidence = {} if admission is None else admission.programs
    return Timings({**timings, **_benchmarks(read, evidence)})


def _benchmarks(read: Mapping, programs: Mapping) -> dict[Hashable, tokamax.BenchmarkData]:
    """The configs `_measured` timed, each run's time the sum of its own kernels' (`DeviceTime.behind`),
    the kernels it ran named in its metadata (`kernels`: a pulled op's backward among them)."""
    return {config: tokamax.BenchmarkData(compile_time_ms=compiling, lower_time_ms=lowering,
                                          metadata={"kernels": sorted({kernel.name for run in runs
                                                                       for kernel in run}),
                                                    **({"program": programs[config]}
                                                       if config in programs else {})},
                                          evaluation_times_ms=tuple(sum(kernel.milliseconds for kernel in run)
                                                                    for run in runs))
            for config, (runs, lowering, compiling) in read.items()}


Keyed = dict[tuple[tokamax.Op, Hashable], tuple[tokamax.BoundArguments, Timings]]
"""Launches by their op and cache key, each with its timings (`_keyed`)."""

Launch = tuple[KernelOp, tokamax.BoundArguments]
"""One launch a lowering traced, its op and keyed arguments (`seen`)."""


def _keyed(timed) -> Keyed:
    """Each of the `(launch, timings)` pairs `timed` by its key (`_launch_key`)."""
    return {_launch_key(ba): (ba, timings) for ba, timings in timed}


def _stored_key(ba: tokamax.BoundArguments) -> tuple[tokamax.Op, Hashable]:
    """A stored launch's key (`_launch_key`), hashed as the store's lookups hash it; `Unreadable` where its
    arguments key as no launch of this checkout's: an operand its kernel's key here refuses (one of another
    rank, a row operand of none) or a value no key holds (a list where a float was), as another checkout's
    entry may hold. A fresh launch's key raises its own error (`_keyed`)."""
    try:
        key = _launch_key(ba)
        hash(key)
        return key
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise Unreadable(f"{type(ba.op).__name__}'s stored arguments key as no launch of this checkout's: "
                         f"{error}") from error


def _launch_key(ba: tokamax.BoundArguments) -> tuple[tokamax.Op, Hashable]:
    """A launch's key in the picks store, a stored launch's and a fresh one's alike: its op and cache key,
    which binds its arguments to this checkout's signature of its kernel (ValueError where they do not)."""
    return ba.op, ba.autotuning_cache_key


def _kernel_launches(launches: Keyed):
    """`launches`' launches of Dew's kernels, each `(op, key, timings)`: every config of it that ran, so a
    settlement takes the fastest each of its calls takes (`_usable`), its launch the fastest of all."""
    for (op, key), (_, timings) in launches.items():
        if isinstance(op, KernelOp) and timings.prune_errors():
            yield op, key, timings.prune_errors()


def _read(path: str) -> tuple[Keyed, list]:
    """The launches stored at `path` that this checkout's kernels read
    (`_keyed`), and the stored entries they do not, as JSON: another
    checkout's launches (a kernel another branch adds, another branch's
    config fields, or another signature of a kernel, with an operand more or
    one fewer), which a write keeps as they are. An entry is read only where its argument names are exactly
    its kernel's parameters. Each launch is read alone, so one launch this
    checkout cannot read leaves the others readable. A missing file, or one
    that is not JSON, holds nothing."""
    ours, foreign = _looked_up(path)
    return {key: launch for key, _, launch in ours}, foreign


def _looked_up(path: str) -> tuple[list[tuple[tuple, dict, tuple[tokamax.BoundArguments, Timings]]], list]:
    """The store at `path` as a lookup reads it (`_partitioned`): none where this process cannot read it (a
    bucket cache's local records on a host that can keep none, `dew._cache.records_root`), its launches then
    measured anew. A writer's read under its lock (`_store`) raises instead, replacing nothing."""
    try:
        return _partitioned(path)
    except OSError as unread:
        _log.warning("the kernel picks at %s cannot be read, so they are measured anew: %s", path, unread)
        return [], []


def _partitioned(path: str) -> tuple[list[tuple[tuple, dict, tuple[tokamax.BoundArguments, Timings]]], list]:
    """The entries of the store at `path` this checkout reads, each with its key (`_launch_key`), as written
    and its launch and timings, and the entries it does not (`_read`), another checkout's."""
    ours, foreign = [], []
    for entry in _stored(path):
        if not isinstance(entry, dict):
            foreign.append(entry)
            continue
        try:
            # Its timings read before its key: an entry of another checkout's timings is another's, whatever
            # its arguments key as here.
            launch, timings = _launch(entry), _timings(entry.get("timings"))
            ours.append((_stored_key(launch), entry, (launch, timings)))
        except Unreadable:
            foreign.append(entry)
    return ours, foreign


def _stored(path: str) -> list:
    """The entries of the store at `path`, as JSON; none where it is missing or no store."""
    try:
        with open(path) as file:
            return list(json.load(file)["data"])
    except FileNotFoundError:
        return []
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        _log.warning("the kernel picks at %s are not a store, so they are measured anew: %s", path, error)
        return []


def _stored_picks(kind: str) -> dict[tuple[tokamax.Op, str], _Picks]:
    """The picks stored for GPUs of `kind` that this checkout reads (`_read`), by op,
    none where the process keeps no picks (`dew._cache.keeps_picks`)."""
    if not _cache.keeps_picks():
        return {}
    stored, _ = _read(_cache.kernel_picks_path(kind))
    picks: dict[tuple[tokamax.Op, str], _Picks] = {}
    for op, key, fastest in _kernel_launches(stored):
        picks.setdefault((_identity(op), kind), _Picks())[key] = fastest
    return picks


def _store(device_kind: str, fresh: Mapping[tuple[tokamax.Op, Hashable], tuple[dict[str, JSON], Timings]]
           ) -> None:
    """Merge the `fresh` launches (each as its entry states it, `_described`, and the timings just measured),
    by their keys (`_launch_key`), into the stored picks for GPUs of `device_kind`, one writer at a time: a
    launch's fresh timings merged into those the store holds as it is written, each config measured again
    replaced, and encoded once, so a writer that measured a narrower space keeps what another stored since it
    read. Every other entry is kept as it was written: one this checkout does not read (`_read`), and one it
    reads, whose derived config is the one its timings were measured beside and whose hooks are their traced
    keys, which no derivation takes (M-FS-106). The file is replaced whole (`write_atomically`), so no reader
    on the shared filesystem sees a part of it."""
    path = _cache.kernel_picks_path(device_kind)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with filelock.FileLock(path + '.lock'):
        ours, foreign = _partitioned(path)
        kept = {key: (entry, timings) for key, entry, (_, timings) in ours}
        # Only what ran merges: a config that failed again never erases its stored timing.
        merged = [{**described, "timings": _timings_json(Timings({**kept[key][1], **timings.prune_errors()})
                                                         if key in kept else timings.prune_errors())}
                  for key, (described, timings) in fresh.items()]
        entries = [*(entry for key, (entry, _) in kept.items() if key not in fresh), *merged, *foreign]
        write_atomically(path, _picks_json(device_kind, entries))


_VERDICTS: dict[tuple[str, str], tuple[str, _records.JSON]] = {}
"""Each certification verdict this process read or stored (`stored_verdict`), by its records' directory
(`_records_dir`) and launch key: its record's kind (`ACCEPTED`, `REFUSED`) and its payload as stored
(`encoded`). A refusal is final; an acceptance is read again past a refusal stored since (`_verdict`)."""

ACCEPTED, REFUSED, PRICED = "accepted", "refused", "priced"
"""The kinds of the per-key records (`_record_path`): a certification verdict accepting a launch's kernels,
one refusing any (`_refuses`), and a derived choice (`store_choice`)."""


_KEPT_IN: contextvars.ContextVar[str | None] = _cache.untraced(
    contextvars.ContextVar("verdicts_kept_in", default=None))
"""The directory a block keeps the verdicts in in place of the compilation cache's (`verdicts_kept_in`)."""


@contextlib.contextmanager
def verdicts_kept_in(directory: str) -> Iterator[None]:
    """Certification's verdicts and the derived choices kept in `directory` for the block, in place of
    beside the compilation cache (`_records_dir`): a store of their own, as a host that never certified
    holds, the compilation cache itself untouched; the block's context's alone (its replays' workers copy
    it, `report.capture`)."""
    token = _KEPT_IN.set(directory)
    try:
        yield
    finally:
        _KEPT_IN.reset(token)


def _records_dir(target: str) -> str:
    """The directory of the per-key records of kernels assembled for `target` (a generation,
    `report.verdict_target`): certification's verdicts, each by what decides its compile
    (`report._verdict_key`), and the derived choices beside them, among the compilation cache's records for
    this jaxlib and its plugins (`dew._cache.records_root`), a directory a jax (whose Pallas lowers each
    kernel) of their own, apart from the GPU models' measured picks (`kernel_picks_path`, which a host may
    keep on its own disk), or in a directory a block names (`verdicts_kept_in`). An H100's, a GH200's and a
    compile-only H100's alike (row 6717). Read and written under deterministic ops too, which keep no picks
    (`dew._cache.keeps_picks`): a verdict is what the assembler said of a compile, the same in every process
    alike in what its key states, the run's XLA flags among them (row 7308: the cuda lane's warm start
    certified every launch again).

    A record is written once and never replaced (`dew._files.written_once`), with no lock: the directory sits
    on the CI fleet's shared mount (DEW_XLA_CACHE_ROOT, a virtiofs share of the fleet's NFS), where a store
    rewritten whole under one file lock serialized every worker's writer and a reader's load of the
    replaced file failed (ESTALE, the suite at 165d03f2b)."""
    if (kept := _KEPT_IN.get()) is not None:
        return os.path.join(kept, f"certified {target}")
    name = target.lower().replace(" ", "_").replace("/", "_")
    return os.path.join(_cache.records_root(), "certified", f"jax-{jax.__version__}", name)


def _record_path(directory: str, kind: str, key: str) -> str:
    """The record of `kind` for `key` in `directory` (`_records_dir`), by the key's digest."""
    return os.path.join(directory, kind, f"{hashlib.sha256(key.encode()).hexdigest()}.json")


def _read_record(directory: str, kind: str, key: str, key_field: str, value_field: str) -> _records.JSON:
    """The payload the record of `kind` for `key` holds, None where none is written (a record is never
    removed, so one there is read); Unreadable where the record is not one of `key`'s."""
    path = _record_path(directory, kind, key)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as file:
            entry = json.load(file)
    except ValueError as error:
        raise Unreadable(f"the {kind} record of {key!r} is not JSON: {error}") from error
    if not isinstance(entry, dict) or entry.get(key_field) != key or value_field not in entry:
        raise Unreadable(f"the {kind} record of {key!r} is another key's")
    return entry[value_field]


def _write_record(directory: str, kind: str, key: str, key_field: str, value_field: str,
                  payload: _records.JSON) -> None:
    """`payload` written as the record of `kind` for `key`, where none is: a record is written once, the first
    writer's kept (`dew._files.written_once`), none replaced."""
    path = _record_path(directory, kind, key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    written_once(path, json.dumps({key_field: key, value_field: payload}))


def _verdict(directory: str, key: str) -> _records.JSON:
    """The verdict stored for `key` in `directory`: its refusal where one is written, else its acceptance, as
    stored; None where neither is. A later enclosing executable's refusal wins over an earlier standalone
    success (row 15328) whatever order they arrive in, and over an acceptance this process read before it."""
    with _LOADING:
        held = _VERDICTS.get((directory, key))
    if held is not None and held[0] == REFUSED:
        return held[1]
    refused = _read_record(directory, REFUSED, key, "certified", "verdict")
    if refused is not None:
        found = (REFUSED, refused)
    elif held is not None:
        return held[1]
    else:
        accepted = _read_record(directory, ACCEPTED, key, "certified", "verdict")
        if accepted is None:
            return None
        found = (ACCEPTED, accepted)
    with _LOADING:
        _VERDICTS[(directory, key)] = found
    return found[1]


def _refuses(payload: _records.JSON) -> bool:
    """Whether a stored verdict (`store_verdict`'s `encoded` kernels) refuses any of its kernels; False where
    there is none or this checkout cannot rebuild it (`decoded`)."""
    if payload is None:
        return False
    try:
        verdict = decoded(payload)
    except (Unreadable, RecursionError):
        return False
    if not isinstance(verdict, dict):
        return False
    return any(isinstance(kept, tuple) and len(kept) == 2 and isinstance(kept[1], assembled.Binary)
               and kept[1].refused for kept in verdict.values())


def stored_verdict(target: str, key: str) -> Rebuilt | None:
    """Certification's verdict of the launch `key` names, its kernels assembled for `target`
    (`report.certified`), an accepted config's or a refused one's, as stored (`_verdict`) and rebuilt
    (`decoded`); none where none is stored, or this checkout cannot rebuild it."""
    try:
        found = _verdict(_records_dir(target), key)
        return None if found is None else decoded(found)
    except (OSError, Unreadable, RecursionError) as unread:
        _log.warning("a certification verdict stored for %s is not this checkout's, so its launch runs "
                     "again: %s", target, unread)
        return None


def store_verdict(target: str, key: str, verdict: dict[str, tuple[str, assembled.Binary]]) -> dict:
    """`verdict` stored for the launch `key` names, its kernels assembled for `target` (`_records_dir`), as
    the picks are (`encoded`), as a record of its kind, accepted or refused (`_refuses`), and the verdict the
    store holds for it then (`_verdict`): another writer's refusal over this acceptance, the first writer's
    record of a kind. A store that cannot be written or read keeps this one's."""
    payload = encoded(verdict)
    directory = _records_dir(target)
    try:
        _write_record(directory, REFUSED if _refuses(payload) else ACCEPTED, key, "certified", "verdict",
                      payload)
        selected = _verdict(directory, key)
    except (OSError, Unreadable) as unwritten:
        _log.warning("a certification verdict for %s could not be stored in %s: %s", target, directory,
                     unwritten)
        return verdict
    if selected is None or selected == payload:
        return verdict
    retained = decoded(selected)
    if not isinstance(retained, dict):
        raise Unreadable("a stored certification verdict does not hold kernels")
    return retained


_CHOICES: dict[tuple[str, str], _records.JSON] = {}
"""Each derived choice this process read or stored (`stored_choice`), by its records' directory and key, as
its record holds it (its checksum and payload)."""

type _ChoiceBatch = dict[tuple[str, str], dict[str, _records.JSON]]

_CHOICE_BATCH: contextvars.ContextVar[_ChoiceBatch | None] = _cache.untraced(
    contextvars.ContextVar("stored_choice_batch", default=None))


@contextlib.contextmanager
def storing_choices() -> Iterator[None]:
    """Use deferred choices immediately, and write them once per store on successful outer exit."""
    if _CHOICE_BATCH.get() is not None:
        yield
        return
    pending: _ChoiceBatch = {}
    token = _CHOICE_BATCH.set(pending)
    try:
        yield
    finally:
        _CHOICE_BATCH.reset(token)
    for (target, directory), written in pending.items():
        _store_choices(target, directory, written)


def _choice_checksum(target: str, key: str, payload: _records.JSON) -> str:
    """Bind the complete record to its target and lookup key before decoding any of it."""
    canonical = json.dumps((target, key, payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _store_choices(target: str, directory: str, written: dict[str, _records.JSON]) -> None:
    """Each of `written`'s choices (its checksum and payload) recorded for its key in `directory`, where none
    is: the first writer's kept."""
    try:
        for key, envelope in written.items():
            _write_record(directory, PRICED, key, "priced", "choice", envelope)
            with _LOADING:
                _CHOICES.pop((directory, key), None)
    except OSError as error:
        _log.warning("the choices for %s could not be stored in %s: %s", target, directory, error)


def stored_choice(target: str, key: str) -> Rebuilt | None:
    """A derived choice stored for `key` on `target` (`store_choice`), beside its certification verdicts
    (`_records_dir`), read once a process; none where none is stored or this checkout cannot rebuild it."""
    directory = _records_dir(target)
    batch = _CHOICE_BATCH.get()
    queued = None if batch is None else batch.get((target, directory))
    try:
        found = None if queued is None else queued.get(key)
        if found is None:
            with _LOADING:
                found = _CHOICES.get((directory, key))
        if found is None:
            found = _read_record(directory, PRICED, key, "priced", "choice")
            if found is None:
                return None
            with _LOADING:
                _CHOICES[(directory, key)] = found
        match found:
            case [str(checksum), payload] if _choice_checksum(target, key, payload) == checksum:
                return decoded(payload)
            case _:
                raise Unreadable("the sealed choice does not match its key and payload")
    except (OSError, Unreadable, RecursionError) as unread:
        _log.warning("a derived choice stored for %s is not this checkout's, so it is derived again: %s",
                     target, unread)
        return None


def store_choice(target: str, key: str, choice: Hashable) -> None:
    """Keep a checked choice beside the verdicts; disk writes are optional for deciding the route."""
    payload = encoded(choice)
    envelope: _records.JSON = [_choice_checksum(target, key, payload), payload]
    directory = _records_dir(target)
    if (batch := _CHOICE_BATCH.get()) is not None:
        batch.setdefault((target, directory), {})[key] = envelope
    else:
        _store_choices(target, directory, {key: envelope})


def shapes(value):
    """`value`'s arrays as their shapes and dtypes, its other parts as they are: NumPy operands (an unpacked
    delta rule's chunk and span descriptors) as JAX's, a tracer as the value it stands for."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                        if isinstance(leaf, (jax.Array, np.ndarray)) else leaf, value)


class Observed(NamedTuple):
    """One launch traced under `seen`: its op and its arguments as its key reads them (`KernelOp.keyed`), the
    config it took as it traced (`KernelOp.taken`: a pin, its own key's pick or its heuristic) and the
    arguments it took it for (its own shapes, which its heuristic reads), its digest as its kernels carry it
    (`report.launch_digest`), and its placement, whose GPU it was chosen for (`Placement`: a compile-only
    GPU's, which no launch states once the trace ends)."""

    op: KernelOp
    keyed: tokamax.BoundArguments
    config: Hashable
    arguments: tokamax.BoundArguments
    digest: str | None
    placed: Placement
    admission: tuning_evidence.Admission | None = None

    @property
    def launch(self) -> Launch:
        """The launch as the store keys it (`_launch_key`): its op and keyed arguments."""
        return self.op, self.keyed


_CALL_SCOPED: contextvars.ContextVar[dict | None] = _cache.untraced(
    contextvars.ContextVar("call_scoped", default=None))
"""What a kernel call's making has read once (`one_call`, `call_scoped`): a call's own, which no trace reads
to make its program (`_cache.untraced`), so no trace kept past the call is keyed by it."""


def one_call[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """`function`, a kernel call's whole making (its route's choice, its config's derivation and pricing,
    its launch's emission), within which `call_scoped` is one table: a hook a launch reads traced once
    across them, where each traced it (train 1452's and 1461's reviews), nothing of it held past the
    outermost call."""
    @functools.wraps(function)
    def within(*args: P.args, **kwargs: P.kwargs) -> R:
        outer = _CALL_SCOPED.get()
        token = _CALL_SCOPED.set({} if outer is None else outer)
        try:
            return function(*args, **kwargs)
        finally:
            _CALL_SCOPED.reset(token)

    return within


def call_scoped() -> dict | None:
    """The table of the kernel call being made (`one_call`), None outside one."""
    return _CALL_SCOPED.get()


def once_a_call[R](held, key: tuple, build: Callable[[], R]) -> R:
    """`build()` once a kernel call's making (`one_call`) for the object `held` (a hook, or a prepared
    hook's source), its `key` and the trace's context (`jax_config.trace_context()`: the assumption and the
    numerics a kernel is chosen in, as `_TRACED`'s identities are keyed), `held` kept beside its result while
    the call lasts so its identity names no other object; outside a call `build()` each time. `key`, hashable,
    holds everything `build` reads besides `held` and the context (the site, the operands' kinds, dtypes and
    tile): a key missing one replays a build made for another (K-F5: an output hook's program keyed without
    the context replayed one assumption's trace under another)."""
    call = call_scoped()
    if call is None:
        return build()
    place = (id(held), key, jax_config.trace_context())
    found = call.get(place)
    if found is None:
        found = call[place] = (held, build())
    return found[1]


class Seen(list[Observed]):
    """The launches traced under `seen`, each as it was observed (`Observed`), in the order they traced."""

    def held(self) -> Seen:
        """These launches as a trace kept past its own keeps them (`dew.algebra.fusion`'s regions, replayed
        by `noted`): each launch as it is (its arguments keyed, `KernelOp.keyed`) and each config taken with
        the arguments it was taken for, their arrays as their own shapes and dtypes, so no tracer outlives
        the trace that made it."""
        kept = Seen()
        for observed in self:
            shaped = tokamax.BoundArguments(observed.arguments.op, {
                name: shapes(value) for name, value in observed.arguments.arguments.items()})
            kept.append(observed._replace(arguments=shaped))
        return kept


class _Seen:
    """The launches a lowering traced under `seen` (`Seen`); hashed by identity, as
    `dew._cache.KERNEL_SEEN` keys on it."""

    def __init__(self) -> None:
        self.found = Seen()


@contextlib.contextmanager
def seen() -> Iterator[Seen]:
    """Each kernel launch traced within whose config is read from picks, as it
    was observed (`Observed`: its op, keyed arguments, the config it took and
    where), recorded as it traces: a fresh collection each time, so a trace
    cached before traces again."""
    collected = _Seen()
    with _cache.KERNEL_SEEN(collected):
        yield collected.found


def noted(found: Seen) -> None:
    """Record `found`, the launches a trace took under `seen` and the configs they took (`Seen.held`), into
    the collection open in this context, as its launches did as they traced: a trace held and reused
    (`dew.algebra.fusion`'s regions) records the launches it holds where its program is written. None where
    no collection is open."""
    if (collected := _cache.KERNEL_SEEN.value) is not None:
        collected.found.extend(found)


def _on_its_tpu() -> bool:
    """Whether a trace here targets the TPU a measurement here runs on: the default device
    (`get_default_device`, where `_measured` makes its operands), the process's default backend's own (whose
    options, eviction and device time a measurement takes, `dew.telemetry.benchmark`) and a TPU, its
    generation the trace's (`generation.backend`, `generation.device_target`), so a measurement times the
    launches it traced on the device they target."""
    device = get_default_device()
    return (generation.backend() == device.platform == jax.default_backend() == "tpu"
            and generation.device_target(device).generation == generation.gpu_target().generation)


def tune(lower: Callable[[], jax.stages.Lowered], *,
         measure: bool = False) -> jax.stages.Lowered:
    """`tuned`'s program: what `lower()` lowers with every launch's config settled across the pool."""
    return tuned(lower, measure=measure).lowered


class Tuned(NamedTuple):
    """A tuning run's program and what a run of it may launch (`tuned`)."""

    lowered: jax.stages.Lowered
    reached: Reach | None
    """The program's reach (`reach`), its last lowering's; None where it is lowered as it is, untuned."""


def tuned(lower: Callable[[], jax.stages.Lowered], *, measure: bool = False) -> Tuned:
    """An opt-in tuning run's program (bible §6: off by default), and what a run of it may launch (its
    `reach`, its last lowering's, which a caller counting its launches reads rather than lowering it again):
    what `lower()` lowers with every launch's config settled across the pool. The
    lowering records its launches as it traces them (`seen`); process 0 takes
    its stored pick for each, with `measure` measuring and storing one for a
    launch without where it has its device to itself, and every process takes
    exactly process 0's configs (`_settle`). Where that changes a config the
    lowering traced, it lowers again. A launch without a pick takes its heuristic. A measuring run of a step
    no launch of Dew's a run reaches (`_reached`) whose Triton kernels are another library's measures nothing
    it asked for, and is refused (`Untunable`). A GPU that runs Dew's Pallas kernels
    (`generation.triton_runs`) and a TPU core are tuned alike, each timed as its device reads it
    (`dew.telemetry.benchmark.device_time`), a TPU's where the trace targets the TPU the process runs on
    (`_on_its_tpu`); anywhere else (a compile-only TPU's trace on another host) the program is lowered as it
    is."""
    if not (generation.triton_runs() or _on_its_tpu()):
        return Tuned(lower(), None)
    measurer = _measurer(measure) if jax.process_index() == 0 else None
    with reading(), tuning_evidence.measuring(None if measurer is None else measurer.target):
        tunes = _cache.KERNEL_TUNES.get_global()
        with seen() as found:
            lowered = lower()
        reached = reach(found, lowered)
        # Every process the same reach before any returns or raises: one settles only beside its peers.
        _agreed_reach(reached)
        if measure and not reached.launches and reached.foreign:
            raise Untunable(reached.foreign)
        _settle(reached.observed, measurer=measurer)
        if _cache.KERNEL_TUNES.get_global() != tunes:
            # A config changed: the program lowered again, its reach its own.
            with seen() as found:
                lowered = lower()
            reached = reach(found, lowered)
    return Tuned(lowered, reached)


TUNED_COMPILERS = ("triton", "mosaic_gpu", "mosaic_tpu")
"""The kernel compilers whose launches the tuner times (`tune`): a GPU's Triton and Mosaic GPU, a TPU's
Mosaic TPU."""


class Reach(NamedTuple):
    """What a run of a lowered step may launch (`reach`)."""

    observed: tuple[Observed, ...]
    """Every reached launch as observed: each call of one launch, at each placement and with its own
    arguments, which its pick must hold for (`_settle`)."""
    foreign: tuple[str, ...]
    """The kernels a run may reach of a compiler the tuner times (`TUNED_COMPILERS`) that no launch of Dew's
    traced (no launch's digest on the call, `KernelCall.launched`), each named with its compiler: another
    library's (tokamax's Triton, JAX's Splash attention on a TPU), outside the tuner."""

    @property
    def launches(self) -> list[Observed]:
        """Each distinct launch reached (`_distinct`), as first traced: the launches `tune` settles and
        `tools/kernel_picks.py` counts."""
        return _distinct(self.observed)


def reach(found: Seen, lowered: jax.stages.Lowered) -> Reach:
    """The launches of `found` and the foreign kernels a run of `lowered` may make, read in one walk of its
    reached calls (`lowered.reached_calls`: none behind a loop of no trips or in a conditional's arm its
    trace decided against): a call carrying a launch's digest is Dew's, one carrying none foreign. A call
    stating its caller (`KernelCall.caller`: a Mosaic GPU or FFI kernel's) reaches the launch of that digest
    alone, its mode among it (`report.launch_digest`: a scan's reverse launch is not its forward's, however
    alike their shapes and config); one naming its launch by its kernel's name alone (a Triton or TPU call's,
    `report.named`), which states no mode, reaches the launches of its identity and config in either."""
    from dew.nn.kernels.lowered import reached_calls

    called, named, foreign = set(), set(), {}
    for call in reached_calls(lowered):
        # Its digest read once: a Triton or TPU call's parsed from its kernel's name.
        digest = call.launched
        if digest is None:
            if call.kind in TUNED_COMPILERS:
                foreign[f"{call.kind}: {call.name}"] = None
        elif call.caller is not None:
            called.add(digest)
        elif (launch := report.traced(digest)) is not None:
            named.add((launch.identity, launch.config))
    reached = [observed for observed in found if observed.digest is not None and (
        observed.digest in called or ((launch := report.traced(observed.digest)) is not None
                                      and (launch.identity, launch.config) in named))]
    return Reach(tuple(reached), tuple(foreign))


def _agreed_reach(reached: Reach, agree: Callable[[str, Callable[[], list]], list] = _coordination.agreed_same
                  ) -> None:
    """Refuse, on every process alike (`_coordination.PoolDiffers`, `agree`'s), a reach the pool's processes
    do not share: each launch as the store names it (`_launch_json`: its op's whole identity and its
    arguments, in order) with each of its calls, by its own signature (`_call_signature`: a row count its key
    buckets) and the facts of the placement it traced at (`_placement_facts`): a pick is held to each
    (`_takes`), so a process calling it otherwise decides otherwise; the GPU models its placements name
    (`_mesh_kind`) and the foreign kernels. A
    process's cached picks may lower another arm of a decided conditional than its peers', one reaching a
    launch the others do not, where the one reaching none would return before the settlement its peers wait
    at (`_settle`'s agreement); a process failing to state its own (a launch no JSON names) fails every
    process. Agreed, what follows (`_one_kind`, `Untunable`) raises on every process or none."""
    def stated() -> list:
        calls = _calls(reached.observed)

        def named(observed: Observed) -> list:
            called = calls[_distinct_key(observed)]
            return [_launch_json(observed.keyed),
                    sorted({(signature, _placement_facts(placed)) for placed, signature in called})]

        return [[named(observed) for observed in reached.launches],
                sorted({_mesh_kind(observed.placed) for observed in reached.launches}), list(reached.foreign)]

    agree("a tuning run's reach", stated)


def _one_kind(placements: Iterable[Placement]) -> str | None:
    """The GPU model launches traced at `placements` key their picks by (`_mesh_kind`), one store's (`tune`
    settles each at its own placement, its facts its own); none of none, several refused."""
    kinds = {_mesh_kind(placed) for placed in placements}
    if len(kinds) > 1:
        raise ValueError(f"a lowering's reached launches were chosen for GPUs of several models: "
                         f"{sorted(kinds)}")
    return next(iter(kinds), None)


def _distinct(found: Sequence[Observed]) -> list[Observed]:
    """Each keyed launch of `found` once a GPU model (`_mesh_kind`, its store's), as first traced: a decoder's
    layers of one shape launch the same kernels at the same keys, which one decision, and one measurement,
    settles; one launch traced for two models is two, which `_one_kind` refuses."""
    distinct: dict[tuple[str, tokamax.Op, Hashable], Observed] = {}
    for observed in found:
        distinct.setdefault(_distinct_key(observed), observed)
    return list(distinct.values())


def _distinct_key(observed: Observed) -> tuple[str, tokamax.Op, Hashable]:
    """A launch's key once a GPU model (`_distinct`): its store's model, its op as its picks name it and its
    cache key."""
    return _mesh_kind(observed.placed), _identity(observed.keyed.op), observed.keyed.autotuning_cache_key


def _calls(found: Sequence[Observed]) -> dict[tuple[str, tokamax.Op, Hashable], dict[tuple[Placement, str],
                                                                                    Observed]]:
    """Each distinct launch's calls (`_distinct_key`), as first traced, one of each placement and call
    signature (`_call_signature`), by them: a launch of one key called at several (a region of a step making
    its axes explicit, a target assumed with another's facts, another shape bucketed to its key), whose pick
    each must take (`_takes`)."""
    calls: dict[tuple[str, tokamax.Op, Hashable], dict[tuple[Placement, str], Observed]] = {}
    for observed in found:
        key = observed.placed, _call_signature(observed)
        calls.setdefault(_distinct_key(observed), {}).setdefault(key, observed)
    return calls


def _call_signature(observed: Observed) -> str:
    """A call as the store names a launch (`_launch_json`), what its taking a pick reads: its key's op and
    hooks (their traced keys, the same on every process, `KernelOp.keyed`, none traced again) and every other
    argument its own, its operands at their own shapes however nested (a row count its key buckets, a
    gathered table's length within a tuple)."""
    own, hooks = observed.arguments.arguments, observed.op.HOOKS
    arguments = {name: value if name in hooks or name not in own else shapes(own[name])
                 for name, value in observed.keyed.arguments.items()}
    signature = _launch_json(tokamax.BoundArguments(observed.keyed.op, arguments))
    if observed.admission is not None:
        signature["programs"] = {json.dumps(encoded(c), sort_keys=True): digest
                                 for c, digest in observed.admission.programs.items()}
    return json.dumps(signature, sort_keys=True)


def _placement_facts(placed: Placement) -> str:
    """The facts of the GPU a launch traced at `placed` was chosen for (`_placed_in`: its assumed target's
    and its concrete devices' own), stated as a pool's processes compare them (`_agreed_reach`)."""
    from dew import _facts

    with _placed_in(placed):
        return repr(_facts.stated(generation.gpu_target()))


def _usable(timings: Timings, calls: Sequence[Observed]) -> Timings | None:
    """The fastest of `timings` that ran at a config every one of `calls` takes as its pick (`_takes`),
    pruned to it; None where none does: a pick one call could not take would fall back to its own derivation
    there (`KernelOp.taken`), its config another than its peers'."""
    ran = timings.prune_errors()
    held = Timings({config: ran[config] for config in _takes(calls, list(ran))
                    if all(call.admission is None or ran[config].metadata.get("program")
                           == call.admission.programs[config]
                           for call in calls)})
    return held.prune() if held else None


def _takes(calls: Sequence[Observed], configs: Sequence[Hashable] | None = None) -> list[Hashable]:
    """Those of `configs` (the first call's space in its order where None) every one of `calls` takes as its
    pick, as `KernelOp.taken` reads one at the call's placement: in its key's space there (`_pick`; each space
    read once, every space's before any legality), and taken by the call's own arguments
    (`KernelOp.pinnable`)."""
    spaces = []
    for call in calls:
        with _placed_in(call.placed):
            if call.admission is not None:
                spaces.append(list(call.admission.programs))
            elif call.op.candidate_dependent():
                spaces.append([])  # No trace-owned evidence to apply to this observation.
            else:
                spaces.append(list(_live_bucket(call.op, call.keyed).autotuning_configs))
    held = [set(space) for space in spaces]
    common = [config for config in (spaces[0] if configs is None else configs)
              if all(config in space for space in held)]
    return [config for config in common if all(_legal(call, config) for call in calls)
            and len({call.admission.programs[config] for call in calls if call.admission is not None}) <= 1]


def _legal(call: Observed, config: Hashable) -> bool:
    """Whether `call`'s own arguments take `config` at its placement (`KernelOp.pinnable`)."""
    if call.admission is not None:
        return config in call.admission.programs
    with _placed_in(call.placed):
        return call.op.pinnable(call.arguments, call.op.completed(call.arguments, config))


def _description(call: Observed) -> dict[str, JSON]:
    if call.admission is None:
        return _described(call.keyed)
    return {**_launch_json(call.keyed), "derived": encoded(call.admission.derived)}


def _effective(call: Observed) -> Hashable | None:
    """The pick `call` takes at its placement, as `KernelOp.taken` reads one (`_pick`, legal by its own
    arguments); None where it takes its own derivation."""
    with _placed_in(call.placed):
        if call.op.candidate_dependent():
            stored = call.keyed.cached_autotuning_data
            pick = _usable(stored, [call]) if isinstance(stored, Timings) else None
        else:
            pick = _pick(call.op, call.keyed)
        if not pick:
            return None
        config = call.op.completed(call.arguments, pick.fastest_config)
        return config if call.op.pinnable(call.arguments, config) else None


def _timings_of(observed: Observed) -> Timings | None:
    """Every timing that ran of `observed`'s launch on its GPU model (`_TIMINGS`: its store's and this
    process's measurements, whatever pick a settlement installed since), else its cached pick's, whichever
    its space at its placement holds (`_pick` would read none where its fastest is not), which `_usable`
    filters by every call; none where tokamax's cache is ignored (`--tokamax_ignore_autotuning_cache`), as
    a launch's own read takes none."""
    if tokamax_config.ignore_autotuning_cache.value:
        return None
    kind, (op, key) = _mesh_kind(observed.placed), _launch_key(observed.keyed)
    observed.op.get_autotuning_cache(kind)  # its store read in
    if (held := _TIMINGS.get((op, kind), {}).get(key)) is not None:
        return held
    with _placed_in(observed.placed):
        stored = observed.keyed.cached_autotuning_data
    return stored if isinstance(stored, Timings) else None


class Measurer(NamedTuple):
    """The GPU a process measures launches on (`_settle`): its model (`kind`, the store its picks key by), its
    facts (`target`: the attached GPU's, which a launch is timed for only where its placement chose it,
    `_chosen_for`), its timing of a launch's configs every call takes (`measured`, `_measured`'s) and its
    store of the timings (`store`, `_store`'s)."""

    kind: str
    target: targets.GpuTarget
    measured: Callable[[KernelOp, tokamax.BoundArguments, Sequence[Observed]], Timings]
    store: Callable[[str, Mapping[tuple[tokamax.Op, Hashable], tuple[dict[str, JSON], Timings]]], None]


def _measurer(measure: bool) -> Measurer | None:
    """This process's measurer (`Measurer`) where `measure` and it has its GPU to itself
    (`_cache.measures_picks`): its attached GPU's, timing and storing as a run does; None where it measures
    none."""
    if not (measure and _cache.measures_picks()):
        return None
    # The device that runs the timing, its own facts whatever the caller assumes or its mesh names.
    device = get_default_device()
    return Measurer(device.device_kind, generation.device_target(device), _measured, _store)


def _chosen_for(placed: Placement, target: targets.GpuTarget) -> bool:
    """Whether a launch traced at `placed` was chosen for `target`: the GPU its placement states
    (`gpu_target` within it: the device it assumed, its facts its own, else its mesh's or the attached
    one's) is `target`, its kernels compiled for it, not interpreted. A launch an assumed device chose (an
    A100's tiles traced on an H100's host, no mesh naming it) is never timed on another GPU, nor its timings
    stored in that GPU's picks (Train 1478's review)."""
    with _placed_in(placed):
        chosen = generation.gpu_target()
    return (placed.assumption is None or not placed.assumption.interpreted) and chosen == target


def _settle(found: Sequence[Observed], *, measurer: Measurer | None) -> int:
    """Take process 0's configs for the keyed launches `found`, each read, checked and stored at its own
    placement (`Observed.placed`: its mesh and the target assumed as it traced, whose facts its picks are
    held to) and keyed by its GPU's model (`_one_kind`; a store of another GPU's picks is no pick of theirs),
    on every process, process 0 measuring a launch without a pick on its `measurer`'s GPU where that is the
    launch's GPU model (a launch traced for another, a compile-only GPU's, measured on none): its picks, and
    for a launch it has none for the heuristic, which every process launches there and none stores, so the
    launch stays unmeasured. Each distinct launch is decided, and measured, once, its pick one every
    call of it takes (`_usable`, read from every config its store measured that ran; measured, among the
    configs each may time and take, `_measured`), and the launch lowered again where any call's pick
    changed (`_effective`). Returns how many still have a call without a pick."""
    calls = {key: list(group.values()) for key, group in _calls(found).items()}
    found = _distinct(found)
    kind = _one_kind(observed.placed for observed in found)
    if kind is None:
        return 0

    def decided() -> str | None:
        if jax.process_index() != 0:
            return None
        decisions, timed = [], {}
        measuring = measurer if measurer is not None and measurer.kind == kind else None
        for observed in found:
            op, ba = observed.launch
            group = calls[_distinct_key(observed)]
            fastest = None if (held := _timings_of(observed)) is None else _usable(held, group)
            # Timed only at a call's placement that chose it for the GPU attached, whichever call traced
            # first: that call first, its placement the one its candidates compile at
            # (`_candidate_compiles`), every call's legality still read (`_measurable`).
            timing = None if fastest is not None or measuring is None else next(
                (call for call in group if _chosen_for(call.placed, measuring.target)), None)
            if timing is not None and measuring is not None:
                ordered = [timing, *(call for call in group if call is not timing)]
                measured = measuring.measured(timing.op, _live_bucket(timing.op, timing.keyed), ordered)
                if not measured.prune_errors():
                    _log.warning("no config of %s compiled or ran; it keeps its heuristic: %s",
                                 type(op).__name__, next(iter(measured.values()), None))
                    continue
                # Merged into those held, each config measured again replaced: this group's space is narrower
                # than another's whose pick the held timings still give. The store merges what was measured
                # alone into what it holds as it is written (`_store`), another writer's since kept.
                fresh = measured.prune_errors()
                timings = Timings({**(held.prune_errors() if held is not None else {}), **fresh})
                identity, key = _launch_key(ba)
                _TIMINGS.setdefault((identity, kind), _Picks())[key] = timings
                # Stored at the placement they were measured at, its derivation theirs.
                with _placed_in(timing.placed):
                    timed[_launch_key(ba)] = _description(timing), fresh
                fastest = _usable(timings, group)
            if fastest is None:
                continue
            # Each entry made at its launch's placement, the derived config it carries its GPU's (`_entry`).
            with _placed_in(observed.placed):
                decisions.append({**_description(observed), "timings": _timings_json(fastest)})
        if timed and measuring is not None:
            measuring.store(kind, timed)
        return _picks_json(kind, decisions)

    text = _coordination.broadcast_from_process_zero(_coordination.agreed("settling kernel configs", decided))
    picked = _keyed([(_launch(entry), _timings(entry["timings"])) for entry in json.loads(text)["data"]])
    settled: dict[tuple[tokamax.Op, Hashable], Timings] = {
        (op, key): fastest for op, key, fastest in _kernel_launches(picked)}

    def launched() -> list[Hashable]:
        # The config every reached call takes, as the trace read it; tokamax's ignore-cache setting keeps
        # the picks None.
        return [_effective(call) for group in calls.values() for call in group]

    traced = launched()
    for op, ba in (observed.launch for observed in found):
        launch = _launch_key(ba)
        picks, key = op.get_autotuning_cache(kind), launch[1]
        picks.pop(key, None)
        if (fastest := settled.get(launch)) is not None:
            picks[key] = fastest
    changed = launched() != traced
    if any(_coordination.from_every_process(changed)):
        # A program lowered again traces again, with the picks it now reads.
        _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)
    return sum(any(_effective(call) is None for call in group) for group in calls.values())


@contextlib.contextmanager
def pinned(configs: Mapping[type[KernelOp] | tuple[tokamax.Op, Hashable], Hashable]) -> Iterator[None]:
    """Each launch of a kernel `configs` names, traced within, takes that
    config where its space at the launch's key holds it, any stored pick
    or heuristic set aside: for the float64 gate at every config of a space,
    and for a lab that times one. A launch named as the store keys it (`(op, key)`, `_launch_key` of its
    keyed arguments: its op whole and its `autotuning_cache_key`) is pinned alone, before any pin of its
    kind: a config one launch of a kind refuses (a forward's tile its transposed gradient spills, a scaled
    attention forward's its registers do) is held to the gate at the launch that takes it. An enclosing
    block's pins of other kinds hold within it too, a kind it pins again taking its own (M-NA-5: a decode's
    pin of its attention forward dropped a lab's pin of its merged launch)."""
    held = {**dict(_cache.KERNEL_PINS.value), **configs}
    # In one order whatever order `configs` names them, so equal pins are one trace context (the head
    # review of row 12169).
    with _cache.KERNEL_PINS(tuple(sorted(held.items(), key=lambda pin: _pin_name(pin[0])))):
        yield


def _pin_name(pinned: type[KernelOp] | tuple[tokamax.Op, Hashable]) -> str:
    """A pin's kind's name (`_named`), its launch's op and key beside it where it names one (as their `repr`s
    state them)."""
    if isinstance(pinned, tuple):
        op, key = pinned
        return f"{_named(type(op))} {op!r} at {key!r}"
    return _named(pinned)


@contextlib.contextmanager
def pinned_where_taken[Op: KernelOp](op: Op, ba: tokamax.BoundArguments) -> Iterator[Op]:
    """`op` to launch over `ba` within, taking its own config (`op.config`, a measured candidate's) and an
    enclosing pin of its kind (`pinned`) where it can take them (`KernelOp.pinnable`), else its own derived
    config, the pin set aside and every other kind's kept: a launch a configured one makes of another of its
    kind, whose resources the config was not chosen for (a scaled attention forward,
    `attention_mosaic.MosaicForward.scaled`). Its own config carried into the scaled op raised `Unpinnable`
    where a measured run timed the common op's 128 x 128 Triton tile, 320 registers a thread scaled (row
    5326)."""
    if op.config is not None and not op.pinnable(ba, op.completed(ba, op.config)):
        op = op.replace(config=None)
    kind = type(op)
    if (pin := op.pinned(ba)) is None or op.pinnable(ba, pin):
        yield op
        return
    # Its kind's pins set aside, at any key.
    with _cache.KERNEL_PINS(tuple((pinned, config) for pinned, config in _cache.KERNEL_PINS.value
                                  if (type(pinned[0]) if isinstance(pinned, tuple) else pinned) is not kind)):
        yield op
