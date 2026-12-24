"""Each Pallas launch's blocks, warps and stages, and the wall-clock timing every benchmark in Dew measures
with (`dew.telemetry.benchmark.samples`).

A launch is a `KernelOp`, tokamax's `Op` for one `pallas_call` on primal arrays, declaring its config
dataclass, space (`_get_autotuning_configs`), heuristic (`_get_heuristics_config`) and the arguments whose
leading axis counts tokens (`ROWS`), bucketed to a power of two in its key. The kernel's `custom_vjp`, shard
placement and remat names stay around it; the op is never differentiated except where its call carries its
derivative (`KernelOp.CARRIES_DERIVATIVE`). Tile choice changes a kernel's reduction order and its error is
not monotone in tiles, warps or programs, so the space declares only proven configs: each kernel's GPU tests
hold its float64 gate at every config (`pinned`, tests/tuned.py's `each_config`); one that fails is dropped.

Space, heuristic and measurement are read at the key's shapes (`KernelOp.keyed`), so a pick serves every
shape its key covers and no other key. At trace time a launch takes its kernel's pinned config (`pinned`),
else its own shapes' heuristic, its derived config; only within an opt-in tuning run (`reading`,
`tuning_run.tune`, which measures, stores and settles the picks) does it take its key's pick on its target
GPU model (`KernelOp.get_autotuning_cache`), where the space holds it. Dew resolves the config itself, so no
tokamax policy measures or refuses inside a trace. A tuning run reads launches as lowering traces them
(`seen`). Picks are held in Dew's own JSON (`encoded`, `decoded`).
"""

from __future__ import annotations

import collections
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
import secrets
import threading
import types
import weakref
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping
from typing import ClassVar, NamedTuple, Protocol

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import tokamax
from jax._src import config as jax_config, mesh as mesh_lib
from jax.extend import core as jax_core
from jax.extend.backend import get_default_device

from dew import _cache, _coordination, _facts, _records
from dew._facts import Held
from dew._files import Publisher, is_uri, publisher
from dew._records import JSON
from dew._rime import facts as _rime_facts
from dew.algebra.terms import opaque, parameter_key
from dew.nn import programs
from dew.nn.kernels import options
from dew.nn.kernels.options import owned_program
from dew.telemetry.instrumentation import LAUNCH

from . import generation, targets, tuning_evidence
from .templates import kernel_names, refusals
from .templates.hooks import FieldHook

_log = logging.getLogger(__name__)


class Timings(dict):
    """One launch's timings by config: `tokamax.BenchmarkData` where a config ran, the exception where
    it did not; tokamax's cache lookup returns it as a launch's pick (`KernelOp.get_autotuning_cache`)."""

    @property
    def fastest_config(self) -> Hashable:
        """The config of least median time; a mapping with none that ran raises naming its failures."""
        best = min(self._ran(), key=lambda pair: pair[1].median_evaluation_time_ms, default=None)
        if best is None:
            raise ValueError(f"no config ran: {list(self.values())}")
        return best[0]

    def _ran(self) -> Iterator[tuple[Hashable, tokamax.BenchmarkData]]:
        return ((config, timing) for config, timing in self.items()
                if isinstance(timing, tokamax.BenchmarkData))

    def prune_errors(self) -> Timings:
        """The configs that ran."""
        return Timings(self._ran())

    def prune(self) -> Timings:
        """The fastest config alone."""
        config = self.fastest_config
        return Timings({config: self[config]})


type Rebuilt = Hashable | list | dict | np.ndarray
"""What `decoded` rebuilds: an op's field, a launch's argument (a host constant's array among them) or a
config."""


class Unpinnable(ValueError):
    """A config pinned for a kernel (`pinned`) that a launch of it cannot take: not in its space at the
    launch's key, or past a bound its legality checks (`KernelOp.unpinnable`)."""

    def __init__(self, kernel: str, config: Hashable, reason: str):
        super().__init__(f"{kernel} cannot take the pinned config {config}: {reason}")
        self.kernel, self.config, self.reason = kernel, config, reason

    def __reduce__(self):
        # Rebuilt from its own fields, as a pickle or a process boundary carries it.
        return type(self), (self.kernel, self.config, self.reason)


class Unreadable(ValueError):
    """A stored launch or timing this checkout cannot rebuild: another checkout's kernel, its fields or
    its config's, or JSON this module did not write. `_read` keeps such an entry as it is."""


@dataclasses.dataclass(frozen=True)
class Prepared:
    """A template hook as every launch takes it (`KernelOp.prepared`; docs/design/algebra.md §2): its
    `source`, a function of a tile and its side tiles, and `run`, its program rewritten by the algebra pass
    where it is traced, or a form its consumer derived from a program the pass already rewrote
    (`prepared_as`). Equal, hashed, keyed (`program`, `_held_key`) and stored (`encoded`) as its source, so
    an op holding it compares, keys and stores as one holding the source. Pickled as its source, rebuilt by
    the constructor that made it (`__reduce__`): a stored truth holds no closure."""

    source: Callable
    run: Callable = dataclasses.field(compare=False, repr=False)

    def __call__(self, *args, **kwargs):
        return self.run(*args, **kwargs)

    def __reduce__(self):
        # The pass's closure pickles as no function its module holds: a launch a GPU tier part's prepare held
        # (`Seen`) is its run's.
        return (prepared_as if self.run is self.source else prepared, (self.source,))


def prepared(hook):
    """`hook` as every template launch takes it, explicit or inferred (`KernelOp.prepared`): rewritten once
    by the algebra pass where it is traced (`dew.algebra.rewritten`), so a direct hook runs the form an
    inferred one does; a prepared hook as it is; None as None. A derivative a caller declares for a hook
    stays the caller's, never prepared: the rewritten form computes the hook's own function, which that
    derivative differentiates."""
    if hook is None or isinstance(hook, Prepared):
        return hook
    from dew import algebra

    return Prepared(hook, algebra.rewritten(hook))


def prepared_as(hook: Callable) -> Prepared:
    """`hook`, a form its consumer derived from a program the algebra pass already rewrote, taken as
    prepared: a second pass would cost its saturation again and could read through the derivative the form
    declares."""
    return hook if isinstance(hook, Prepared) else Prepared(hook, hook)


def encoded(value: object) -> JSON:
    """`value` (an op's field, a launch's argument or a config) as JSON `decoded` rebuilds equal: a scalar,
    None or string as itself, a list element by element, every other kind by the parts its `_KINDS` entry
    writes: a shape and dtype, a dtype, bytes as hex, an enum member, a class or module-level function by its
    module and name, a dataclass, a tuple, a frozenset, a mapping. Anything else (a lambda, a closure,
    a local function) raises: a measured pick for a launch with a hook needs a module-level hook."""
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
    """What `encoded` wrote, rebuilt by the tag its object carries (`_KINDS`). A class it names that this
    checkout lacks, a dataclass whose stored fields are not this checkout's (fields it added with a default
    read as their default), or JSON it did not write raises `Unreadable`; whatever the rebuilt classes raise
    propagates."""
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


def _host_array(stored: dict) -> np.ndarray:
    """The host constant a `host` kind writes (`traced_operand`'s none: a call's stated group sizes), its
    values from their hex, read-only; `Unreadable` where they are no hex or fill no array of its shape."""
    written = _field(_records.text, stored.get("host"), "host")
    shape = _field(_records.integers, stored.get("shape"), "shape")
    try:
        dtype = _dtype(_field(_records.text, stored.get("dtype"), "dtype"))
        return np.frombuffer(bytes.fromhex(written), dtype).reshape(shape)
    except ValueError as error:
        raise Unreadable(f"stored host values fill no {shape} array: {written!r}") from error


def _rime_value(stored: dict) -> Rebuilt:
    name = _field(_records.text, stored.get("rime"), "rime")
    cls = _rime_facts.VALUE_TYPES_BY_NAME.get(name)
    if cls is None:
        raise Unreadable(f"this checkout has no rime value class {name}")
    args = decoded(stored.get("args"))
    if not isinstance(args, tuple):
        raise Unreadable(f"{name}'s stored args are no tuple: {args!r}")
    try:
        return cls(*args)
    except (TypeError, ValueError) as error:
        raise Unreadable(f"{name}'s stored args are not this checkout's: {error}") from error


def _target_handle(stored: dict) -> _rime_facts.TargetHandle:
    args = decoded(stored.get("args"))
    if not isinstance(args, tuple):
        raise Unreadable(f"TargetHandle's stored args are no tuple: {args!r}")
    try:
        return _rime_facts.TargetHandle(*args)
    except (TypeError, ValueError) as error:
        raise Unreadable(f"TargetHandle's stored args are not this checkout's: {error}") from error


def _gpu_target(stored: dict) -> targets.GpuTarget:
    return targets.GpuTarget._from_handle(_target_handle(stored))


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


def _elements(stored: dict, tag: str) -> list:
    elements = stored.get(tag)
    if not isinstance(elements, list):
        raise Unreadable(f"a stored {tag} is no list: {elements!r}")
    return elements


def _pairs(entries: object) -> Iterator[tuple[Hashable, JSON]]:
    """The keyed entries shared by stored mappings and timing tables."""
    if not isinstance(entries, list):
        raise Unreadable(f"expected a stored list of pairs: {entries!r}")
    for pair in entries:
        if not isinstance(pair, list) or len(pair) != 2:
            raise Unreadable(f"expected a stored pair: {pair!r}")
        yield _key(decoded(pair[0])), pair[1]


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
    """A tuple or frozen config can contain a field that no longer hashes."""
    if isinstance(value, (list, dict, np.ndarray)):
        # A key holds a host constant as `Stated`, never its array.
        raise Unreadable(f"expected a hashable value in a kernel's picks: {value!r}")
    try:
        hash(value)
    except TypeError as error:
        raise Unreadable(f"unhashable field in a stored key: {value!r}") from error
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
    # A host constant by its values (`traced_operand`'s none), which its launch reads as it traces: before a
    # shape and dtype, whose tags its object carries too.
    _Kind("host", lambda value: isinstance(value, np.ndarray), lambda value: value.tobytes().hex(),
          _host_array, beside=lambda value: {"shape": list(value.shape), "dtype": str(value.dtype)}),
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
    _Kind("rime", lambda value: isinstance(value, _rime_facts.VALUE_TYPES),
          lambda value: type(value).__name__, _rime_value,
          beside=lambda value: {"args": encoded(value.__reduce__()[1])}),
    _Kind("target_handle", lambda value: isinstance(value, _rime_facts.TargetHandle),
          lambda value: value.semantic_key(), _target_handle,
          beside=lambda value: {"args": encoded(value.__reduce__()[1])}),
    _Kind("gpu_target", lambda value: isinstance(value, targets.GpuTarget),
          lambda value: value._rime_handle.semantic_key(), _gpu_target,
          beside=lambda value: {"args": encoded(value._rime_handle.__reduce__()[1])}),
    _Kind("dataclass", dataclasses.is_dataclass, lambda value: _named(type(value)), _dataclass,
         beside=lambda value: {"fields": {field.name: encoded(getattr(value, field.name))
                                          for field in dataclasses.fields(value) if field.init}}),
    _Kind("tuple", lambda value: isinstance(value, tuple), lambda value: [encoded(e) for e in value],
         lambda stored: tuple(map(decoded, _elements(stored, "tuple")))),
    # A frozenset by its members in one order (their JSON's), so equal sets write equal JSON.
    _Kind("frozenset", lambda value: isinstance(value, frozenset),
         lambda value: sorted((encoded(member) for member in value), key=lambda member: json.dumps(
             member, sort_keys=True)),
         lambda stored: frozenset(_key(decoded(e)) for e in _elements(stored, "frozenset"))),
    _Kind("mapping", lambda value: isinstance(value, Mapping),
         lambda value: [[encoded(key), encoded(entry)] for key, entry in value.items()],
         lambda stored: {key: decoded(value) for key, value in _pairs(stored.get("mapping"))}),
)
"""Each kind of value the picks' JSON holds but a scalar's and a list's, in the order a value is matched
against them (`encoded`) and a stored object read by its tag (`decoded`)."""


class _Picks(dict):
    """One op's picks on one GPU model, by key; a key without one reads None,
    tokamax's miss."""

    def __missing__(self, key):
        return None


_PICKS: dict[tuple[tokamax.Op, str], _Picks] = {}
_SETTLED_PICKS: dict[tuple[str | None, tokamax.Op, str], _Picks] = {}
_TIMINGS: dict[tuple[tokamax.Op, str], _Picks] = {}
"""Every timing of each op's launches on each GPU model, by key, as its store holds them or this process
measured them: what a settlement chooses its picks from (`_timings_of`); kept apart from the picks launches
read (`_PICKS`), which a settlement replaces with the one its calls take, and from `_SETTLED_PICKS`, the
subset already agreed across ranks in a multi-process pool (row 19118), by the stream of agreements that
settled them (`dew._coordination.agreement_stream`): a thread tuning beside another reads none the other has
agreed on this rank and not yet on its peers."""
_LOADED: set[str] = set()
_LOADING = threading.Lock()
_DIGESTS: dict[str, tuple[int, str | None]] = {}
"""The digest of each GPU model's picks held (`picks_held`), by how often they had changed as it was made
(`dew._cache.KERNEL_TUNES`)."""


def _loaded_picks(kind: str) -> None:
    """Read the store of picks for GPUs of `kind` in, once a process."""
    from dew.nn.kernels.pick_store import _stored_picks

    with _LOADING:
        if kind not in _LOADED:
            for key, picks in _stored_picks(kind).items():
                _PICKS.setdefault(key, _Picks()).update(picks)
                _TIMINGS.setdefault(key, _Picks()).update(picks)
            _LOADED.add(kind)


@_facts.traced_fact
def picks_held(kind: str) -> str | None:
    """The timings this process's picks for launches on a GPU of `kind` are chosen from, by their digest, None
    where it holds none: a program that took a pick (`KernelOp.chosen`) is the one a later process holding
    the same timings traces. Read again where a pick changed (`KERNEL_TUNES`) and not as each is measured,
    which would trace the run's own programs again for picks that stand."""
    _loaded_picks(kind)
    changed = _cache.KERNEL_TUNES.get_global()
    if (held := _DIGESTS.get(kind)) is None or held[0] != changed:
        with _LOADING:
            held = _DIGESTS[kind] = changed, _picks_digest(kind)
    return held[1]


def _picks_digest(kind: str) -> str | None:
    """`picks_held`'s, of each launch's configs timed (`_TIMINGS`, which a settlement prunes none of), fastest
    first, with the program each was timed as (what `_pick` reads of them); of one a store cannot write
    (`encoded`), one no other process has."""
    written = []
    for (op, held_on), picks in _TIMINGS.items():
        for key, timings in list(picks.items()) if held_on == kind else ():
            ran = sorted(timings._ran(), key=lambda timed: timed[1].median_evaluation_time_ms)
            try:
                written.append(json.dumps([
                    encoded(op), [[name, encoded(spec)] for name, spec in key.items()],
                    [[encoded(config), timing.metadata.get("program")] for config, timing in ran]]))
            except TypeError:
                written.append(secrets.token_hex())
    return hashlib.sha256("\n".join(sorted(written)).encode()).hexdigest() if written else None


@contextlib.contextmanager
def settled_only() -> Iterator[None]:
    """Within this scope, `get_autotuning_cache` serves only picks settled across the pool in this thread's
    stream (`_SETTLED_PICKS`) by keying `_cache.TUNING_READS` at that stream (distinct from rank-local `1`),
    so JAX/OuterProgram trace caches from prior rank-local lowerings, or another stream's, never bypass
    pooled discovery (row 19118)."""
    with _cache.TUNING_READS(_Settled(_coordination.agreement_stream())):
        yield


class _Settled(NamedTuple):
    """What a trace reading a stream's settled picks alone is keyed by (`settled_only`)."""

    stream: str | None


def settled_picks(op: tokamax.Op, kind: str, stream: str | None) -> _Picks:
    """The picks `stream`'s ranks agreed for the launches of `op`'s identity on a `kind` GPU."""
    return _SETTLED_PICKS.setdefault((stream, op, kind), _Picks())


def reads_picks() -> bool:
    """Whether launches traced here read stored picks (`reading`): an opt-in tuning run's, whose picks a
    priced choice leaves to them (`attention_decode.plan`)."""
    return bool(_cache.TUNING_READS.value)


@contextlib.contextmanager
def reading() -> Iterator[None]:
    """Launches traced within take the picks stored for their keys, as an opt-in tuning run's do (`tune`,
    `settled`); outside, the tuner is off and each takes its derived config (kernel-templates.md §7)."""
    with _cache.TUNING_READS(1):
        yield


_TRACED: dict[Hashable, tuple[tuple[weakref.ref, ...], str | None]] = {}
"""Each hook's traced key (`KernelOp.identified`) by the op, field and configuration tracing it and its
callables' identities (`_held_key`), beside weak references to those callables: an entry leaves with the
first of them collected, and a lookup whose references no longer reach its callables (an identity a new
object took) is none."""


def _held_key(value, leaves: list, path: frozenset = frozenset(), first: dict | None = None) -> Hashable:
    """`value` as `_TRACED` keys it: a field hook (`FieldHook`) by its class's identity (appended to
    `leaves`) and its fields' keys, or by its own identity where they hold no key (a cycle back to it, an
    array); any other callable by its identity (appended to `leaves`); a tuple's, a list's and a dataclass's
    parts in turn (a launch's hooks bundle, rebuilt each bind around one retained callable); any other value
    as it hashes, as `jax.jit` reads a static. A part held again (a bundle sharing a part) keyed whole once
    and then by its place among those first keyed (`first`, each held there so no freed part lends its id),
    so a graph sharing its parts keys in time linear in its parts, not its paths. `TypeError` for a value no
    hash holds, a graph that reaches a part of itself (`path`) among them."""
    first = {} if first is None else first
    if isinstance(value, Prepared):
        # Keyed as its source, which a launch's layers share however often their ops prepare it.
        return _held_key(value.source, leaves, path, first)
    if id(value) in path:
        raise TypeError("a hook's parts reach the hook again")
    whole = isinstance(value, (tuple, list)) or (dataclasses.is_dataclass(value)
                                                 and not isinstance(value, type))
    if whole and (held := first.get(id(value))) is not None:
        return "again", held[0]
    inner = path | {id(value)}
    if isinstance(value, FieldHook) and dataclasses.is_dataclass(value):
        held_leaves: list = []
        stated = len(first)
        first[id(value)] = (stated, value)
        try:
            fields = tuple((field.name, _held_key(getattr(value, field.name), held_leaves, inner, first))
                           for field in dataclasses.fields(value))
        except TypeError:
            # Keyed by its identity: a part first keyed within it states no place any later key reads.
            for at in [at for at, (place, _) in first.items() if place >= stated]:
                del first[at]
            leaves.append(value)
            return "callable", id(value)
        leaves.extend((type(value), *held_leaves))
        return "fields", id(type(value)), fields
    if callable(value):
        leaves.append(value)
        return "callable", id(value)
    if whole:
        first[id(value)] = (len(first), value)
    if isinstance(value, (tuple, list)):
        return type(value).__name__, tuple(_held_key(part, leaves, inner, first) for part in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _named(type(value)), tuple((field.name, _held_key(getattr(value, field.name), leaves, inner,
                                                                 first))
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
    calibration_family: ClassVar[str | None] = None
    TILE_HOOK: ClassVar[str | None] = None

    @property
    def resolved_calibration_family(self) -> str:
        """Canonical cost-model calibration family for this op (explicit class declaration or module stem)."""
        return self.calibration_family or type(self).__module__.rsplit(".", 1)[-1]
    """Hook whose actual candidate program (not just its lookup fingerprint) determines timing reuse."""

    def candidate_dependent(self) -> bool:
        return self.TILE_HOOK is not None and getattr(self, self.TILE_HOOK) is not None

    CARRIES_DERIVATIVE: ClassVar[bool] = False
    """Whether a call of the op carries its own derivative, launches its config decides: a gradient's product
    certifies it as reverse mode runs it (`refusals.pulled`). Every other op's derivative is its caller's
    custom VJP, of launches of their own."""
    revision: int = 1
    pulled: bool = dataclasses.field(default=False, repr=False)
    """Whether the call is a gradient's product of an op that carries its derivative (`moded`): part of its
    picks' identity (a field their JSON stores, `_launch_json`), so a pick timed by the forward alone never
    answers a gradient's call, nor the reverse; the tuner times and certifies it as reverse mode runs it
    (`_measured`, `report.certified`). Out of the repr a launch's identity reads (`refusals._identity`), so
    every stored verdict of an op that never pulls keeps its key."""

    def moded(self) -> KernelOp:
        """This op as the call traced here runs it: pulled where a gradient's product is traced
        (`refusals.pulling`) and its call carries its derivative (`CARRIES_DERIVATIVE`), else itself."""
        if self.CARRIES_DERIVATIVE and refusals.pulling() and not self.pulled:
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
        else as it is, a bundle of functions no call reaches whole being prepared in its op's own override
        (a GEMM's `Hooks`, `grouped_launch`)."""
        return prepared(value) if callable(value) else value

    def __call__(self, *args, **kwargs):
        # One path for every config (row 1866): bound once, the op's own config, a pin or a pick checked
        # against the call (`pinnable`: a template's legality), else the heuristic. The launch's key traces
        # its hooks, so it is built only where a collector, a pin or a tuning read reads it. A gradient's
        # call of an op carrying its derivative is its pulled op's (`moded`), keyed and timed so.
        if (moded := self.moded()) is not self:
            return moded(*args, **kwargs)
        return self.run_bound(self.bind(*args, **kwargs))

    def resolve_bound(self, ba: tokamax.BoundArguments) -> tuple:
        """Select once for a bound launch, retaining its tuning key and admission for observation."""
        config = self.config
        keyed = admission = None
        if config is None:
            keyed = self.keyed(ba) if _cache.KERNEL_SEEN.value is not None else None
            if keyed is not None and self.candidate_dependent() and tuning_evidence.observing():
                admission = tuning_evidence.admission(self, _live_bucket(self, keyed), ba)
            config = self.taken(ba, keyed=keyed, admission=admission)
            if config is None:
                raise self.exhausted(ba)
        else:
            config = self._checked(ba, self.completed(ba, config))
        return config, keyed, admission

    def run_bound(self, ba: tokamax.BoundArguments, *, resolved: tuple | None = None):
        """Execute and observe the selected launch, using its priced resolution where already made."""
        from dew.nn.kernels.templates import launch_names, report

        config, keyed, admission = self.resolve_bound(ba) if resolved is None else resolved
        # The launch runs on its bound arguments (the facts a template's `bind` states from its operands, as
        # its key reads them); its kernels carry it in their names, so a compile's reports name it
        # (`launch_names.launching`).
        with launch_names.launching(self, ba, config) as hooks:
            if keyed is not None and (collected := _cache.KERNEL_SEEN.value) is not None:
                # Recorded whole once its config resolves: its key, its config and the launch as its kernels
                # name it, which `tune` joins to the calls a run may make.
                knobs = self.tuning_config(config)
                collected.found.append(Observed(self, keyed, knobs, shaped(ba), launch_names.launch_digest(),
                                                Placement.current(), admission))
            awaiting = report.awaiting(ba)
            walk = None if awaiting is None else self.certified_walk(ba, config)
            return self._captured(config, ba.args, ba.kwargs, hooks, walk, awaiting)

    def certified_walk(self, ba: tokamax.BoundArguments, config: Hashable
                       ) -> Callable[[tuple, dict], jax.Array | tuple[jax.Array, ...]] | None:
        """The kernels certification captures of a call of `ba` at `config` (`_captured`) and a resource
        derivation lowers (`lowering`), as a function of the call's arguments and keywords, where they are
        other than the call's own: a call whose program runs more than the launch it certifies (the attention
        forward's conditional, its rare scaled op beside the common one) states its walk. None, every other
        launch's: the call's own output (`_fwd`'s), captured once and run as captured."""
        del ba, config
        return None

    def _captured(self, config: Hashable, args: tuple, kwargs: dict, hooked: bool,
                  walk: Callable | None, awaiting: tuple | None = None):
        """Name hooked kernels from the programs their bodies ran, both in the call and when lowered
        alone. A certification captures the actual call unless the op states a narrower walk."""
        from dew.nn.kernels.templates import bodies, launch_names, report

        if awaiting is None and not hooked:
            return walk(args, kwargs) if walk is not None else self._fwd(*args, config=config, **kwargs)[0]
        arrays, fill = programs.holes((args, kwargs), lambda leaf: isinstance(leaf, jax.Array))

        def renamed(only: Callable | None) -> tuple:
            def call(*xs):
                args, kwargs = fill(xs)
                if only is not None:
                    return only(args, kwargs)
                return self._fwd(*args, config=config, **kwargs)[0]

            # Its settled arrays settled again as the trace's fresh tracers (`bodies.settled_through`).
            traced = bodies.settled_through(call, arrays)
            closed, shapes = jax.make_jaxpr(traced, return_shape=True)(*arrays)
            return closed.replace(jaxpr=launch_names.kernels_renamed(closed.jaxpr)), shapes

        closed, shapes = renamed(walk)
        if awaiting is not None:
            report.capture(awaiting, closed)
            if walk is not None:
                if not hooked:
                    return self._fwd(*args, config=config, **kwargs)[0]
                closed, shapes = renamed(None)
        return jax.tree.unflatten(jax.tree.structure(shapes), jax_core.jaxpr_as_fun(closed)(*arrays))

    def exhausted(self, ba: tokamax.BoundArguments) -> refusals.Exhausted:
        """The refusal of a call of `ba` no config holds (`taken` None): none fits, or certification refused
        each that did."""
        return refusals.Exhausted(f"no config of {type(self).__name__} holds this call: none fits, or "
                                f"certification refused each that did (refusals.misses names them)")

    def walk_verdicts(self, ba: tokamax.BoundArguments, config: Hashable | None,
                      step: Callable[[], Hashable | None] | None = None
                      ) -> tuple[Hashable | None, dict]:
        """Walk `step` (default `self.remaining(ba)`) past persisted assembler verdicts
        (`report.refused_before` / `report.read_past`) without compiling speculative candidates."""
        from dew.nn.kernels.templates import report

        next_offer = step or functools.partial(self.remaining, ba)
        passed: dict = {}
        while (config is not None and config not in passed
               and (refused := report.refused_before(self, ba, config))):
            passed[config] = refused
            with report.read_past(self, ba, list(passed.items())):
                config = next_offer()
        return config, passed

    def taken(self, ba: tokamax.BoundArguments, *, keyed: tokamax.BoundArguments | None = None,
              admission: tuning_evidence.Admission | None = None,
              certify: bool = True) -> Hashable | None:
        """An explicit pin precedes a measured pick. Only a derivation is certified here; with
        `certify=False` (read-only pricing), walks in-process refusals and persisted verdicts through
        `walk_verdicts` without compiling candidates (row 19126)."""
        if (selected := self.chosen(ba, keyed=keyed, admission=admission)) is not None:
            return selected
        derived = self.remaining(ba)
        if derived is None:
            return None
        if certify:
            return self._certified(ba, derived)
        config, passed = self.walk_verdicts(ba, derived)
        return None if config in passed else config

    def chosen(self, ba: tokamax.BoundArguments, *, keyed: tokamax.BoundArguments | None = None,
               admission: tuning_evidence.Admission | None = None) -> Hashable | None:
        """The caller's pin or a measured pick admitted at this call. A cache
        miss leaves the derived tile and competing routes to their usual price."""
        if (pin := self.pinned(ba)) is not None:
            return self._checked(ba, pin)
        if not reads_picks():
            return None
        picks_held(Placement.current().device_kind())
        return self._measured_pick(ba, _pick(self, self.keyed(ba) if keyed is None else keyed, admission))

    def _checked(self, ba: tokamax.BoundArguments, config: Hashable) -> Hashable:
        if not self.pinnable(ba, config):
            raise Unpinnable(type(self).__name__, config, self.unpinnable(ba, config))
        return config

    def _measured_pick(self, ba: tokamax.BoundArguments, pick: Timings | None) -> Hashable | None:
        """A timed bucket's winner can be illegal at a particular caller's shape."""
        if pick is None:
            return None
        config = self.completed(ba, pick.fastest_config)
        return config if self.pinnable(ba, config) else None

    def _certified(self, ba: tokamax.BoundArguments, config: Hashable, *,
                   offered: Callable[[], Hashable | None] | None = None,
                   decided: Hashable | None = None) -> Hashable | None:
        """Follow the launch's ordered offers, climbing each one's resource rungs first.
        A repeated offer is left to the program. A terminal offer already decided is final."""
        from dew.nn.kernels.templates import report

        offered = offered or functools.partial(self.remaining, ba)
        seen = set()
        while config not in seen and (spilling := report.certified(self, ba, config)):
            refused, held = self._climbed(ba, config, spilling, seen)
            stepped = offered() if held is None else held
            for index, (rung, kernels) in enumerate(refused):
                advanced = index + 1 < len(refused) or (stepped is not None and stepped not in seen)
                report.missed(self, ba, rung, kernels, stepped=advanced)
            if stepped is None or stepped == decided:
                return stepped
            config = stepped
        if config in seen and self.keeps(ba, config):
            refusals.keep_refusal(self, ba, config)
        return config

    def ladder(self, ba: tokamax.BoundArguments, config: Hashable) -> tuple[Hashable, ...]:
        """The configs below a refused `config` whose kernels spill too where both `config`'s and the last's
        do: `config`'s fields at each smaller block its derivation's own walk takes, within `config`'s
        register cap and residency (ptxas is not monotone across caps), largest first; none unless the
        launch declares this monotonicity."""
        del ba, config
        return ()


    def remaining(self, ba: tokamax.BoundArguments) -> Hashable | None:
        """The config the launch's derivation offers `ba` now, its refusals read (`_get_heuristics_config`'s);
        None where it offers none (a template's, `Template.remaining`)."""
        return self._get_heuristics_config(ba)

    def keeps(self, ba: tokamax.BoundArguments, config: Hashable) -> bool:
        """Whether the launch's derivation offers `config` again past its refusal, so no program is traced or
        lowered afresh for it (`refusals.keep_refusal`): none, unless an op whose derivation reads its
        operands' shapes alone states it (`offered_again`). A settle asks it after the trace that bound `ba`
        ended, so a derivation reading operand values would read that trace's tracers
        (UnexpectedTracerError)."""
        return False

    def offered_again(self, ba: tokamax.BoundArguments, config: Hashable) -> bool:
        """`keeps` for an op whose derivation reads its operands' shapes alone: no rung above `config`
        (`rungs`) and no ladder below it (`ladder`) to step to, and `remaining` (its refusals read) still
        offering `config` itself, as a block no refusal is read for offers it."""
        return (next(iter(self.rungs(ba, config)), None) is None and not self.ladder(ba, config)
                and self.remaining(ba) == config)

    def emitted(self, config: Hashable, kernel: str) -> Hashable:
        """What the kernel named `kernel` reads of `config` as it is emitted, its identity's part beside its
        launch's (`launch_names.named`): the whole config unless the op states a part each kernel reads alone,
        so a change to one kernel's part leaves every other kernel's module unchanged. A stated part omitting
        what its kernel reads serves a stale kernel; the gate's property holds it (test_recurrence_mosaic)."""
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
        """Record each measured miss with its own spill roles, in order.
        An unassemblable rung inherits the original kernel names without a role claim.
        Only a declared monotone ladder can infer intermediate refusals from both ends."""
        from dew.nn.kernels.templates import report

        refused = []

        def reject(rung, kernels):
            seen.add(rung)
            names = refusals.spilled(kernels) if kernels else {binary.kernel for binary in spilling}
            refusals.refuse_launch(self, ba, rung, names)
            refused.append((rung, kernels or ()))

        reject(config, spilling)
        for rung in self.rungs(ba, config):
            found = report.certified(self, ba, rung)
            if found == ():
                return refused, rung
            reject(rung, found)
        lower = [rung for rung in self.ladder(ba, config) if rung not in seen]
        if len(lower) >= 2 and (last := report.certified(self, ba, lower[-1])):
            reject(lower[-1], last)
            for rung in lower[:-1]:
                seen.add(rung)
                refusals.refuse_launch(self, ba, rung, refusals.spilled(spilling))
        return refused, None

    def variants(self, ba: tokamax.BoundArguments) -> tuple[Hashable, ...]:
        """The configs an opt-in tuning run (`tune`) times for `ba`: the launch's heuristic alone, or, where
        it states them, its derived config first and a few legal neighbours (next legal block either side, a
        stage more or fewer), each proven against the accuracy gate at its tests' shapes (tests/tuned.py).
        Nothing else is timed; a tuner's win over the first is a gap in the derivation, fixed there for the
        whole family."""
        return (ba.heuristics_config,)

    def tuning_config(self, config: Hashable) -> Hashable:
        """The knobs a timing names; `completed` binds their execution-only fields at the live call."""
        return config

    def _get_autotuning_configs(self, ba: tokamax.BoundArguments) -> set[Hashable]:
        return {self.tuning_config(config) for config in self.variants(ba)}

    def pinned(self, ba: tokamax.BoundArguments, *, exact: bool = False) -> Hashable | None:
        """The pin a block holds for this launch: its launch's (the pin at its `_launch_key` in the store:
        its op whole, a scaled attention forward's apart from its common one), else its kind's, as the
        launch of `ba` takes it (`completed`); None where none is held. An exact lookup does not inherit
        a class pin: a rewritten binding resolves its own class default."""
        pins = dict(_cache.KERNEL_PINS.value)
        keyed = any(isinstance(pinned, tuple) for pinned in pins)
        if keyed and (config := pins.get(_launch_key(self.keyed(ba)))) is not None:
            return self.completed(ba, config)
        return self.completed(ba, pins[type(self)]) if not exact and type(self) in pins else None

    def pin_refuses(self, ba: tokamax.BoundArguments) -> bool:
        """Whether a pin held for this launch refuses `ba`, where `taken` raises `Unpinnable`: a caller
        that runs the call's products in another form where it does asks this."""
        pin = self.pinned(ba)
        return pin is not None and not self.pinnable(ba, pin)

    def completed(self, ba: tokamax.BoundArguments, config: Hashable) -> Hashable:
        """A pinned or explicit `config` as the launch of `ba` takes it, the parts it leaves to the launch
        derived once (`MosaicForward.completed`): itself, where the launch derives nothing beside it."""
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
        """`ba` as its key reads it, where its space, heuristic and measurement are read: its arrays
        as their shapes and dtypes, the token-counted ones at their key's shapes (so a pick holds for
        every shape a key covers), the op as its picks name it (`_identity`). A launch's GPU model is
        then read from the context, never from a traced array: asking one for its devices raises an error."""
        def shaped(name: str, value):
            if name in self.ROWS and value is not None:
                return rows_bucketed(value)
            return shapes(value)
        return tokamax.BoundArguments(_identity(self), {name: shaped(name, value)
                                                        for name, value in ba.arguments.items()})

    def get_autotuning_cache(self, device_kind: str | None = None) -> _Picks:
        """Dew's picks for this op on GPUs of `device_kind` (the default
        device's for None), the cache tokamax reads a launch's pick from; the
        store is read in at the first lookup of each GPU model."""
        kind = device_kind or Placement.current().device_kind()
        if isinstance(reads := _cache.TUNING_READS.value, _Settled):
            return settled_picks(_identity(self), kind, reads.stream)
        _loaded_picks(kind)
        with _LOADING:
            return _PICKS.setdefault((_identity(self), kind), _Picks())

    def _get_autotuning_cache_key(self, ba: tokamax.BoundArguments) -> Mapping[str, object]:
        # tokamax's key states every array by its shape; a host constant's values its launch reads too.
        key, given = super()._get_autotuning_cache_key(ba), ba.arguments

        def stated(name: str, spec):
            held = jax.tree.leaves(given.get(name))
            if not any(isinstance(leaf, np.ndarray) for leaf in held):
                return spec
            return jax.tree.map(lambda leaf, abstract: Stated.of(leaf) if isinstance(leaf, np.ndarray)
                                else abstract, given[name], spec)

        return type(key)({name: rows_bucketed(spec) if name in self.ROWS and spec is not None
                          else self.identified(name, spec) if name in self.HOOKS else stated(name, spec)
                          for name, spec in key.items()})

    def padded(self, ba: tokamax.BoundArguments, config) -> float | None:
        """The share of the launch's tile grid at `config` outside its operands' extents
        (`refusals.Launch.padded`); None where the launch states none, as a launch of no template's."""
        return None

    def traced(self, name: str, value: Callable | str | None) -> str | None:
        """The hook field or argument `name`'s value as this op's picks key it: what each function in it
        computes (`program`, at the arguments the template traces it at), the rest of it as it is. An op
        naming `HOOKS` defines it."""
        raise NotImplementedError(f"{type(self).__name__} names hooks {self.HOOKS} but no way to trace them")

    def identified(self, name: str, value: Callable | str | None) -> str | None:
        """The hook field or argument `name`'s value as a launch's identity (`refusals._identity`) reads it
        every launch, tuning or not: what it computes (`traced`), traced once per callable object while it
        lives, at this op's layouts and under the trace's configuration (`_TRACED`, `_held_key`); a key as is.
        Two hooks share an identity only where they lower to one program (the same equations and constants)
        under one configuration: the identity is the program's own digest (`program`), held for the objects it
        was traced from, never a description of them (a callable's parts need not say what its call reads)."""
        if value is None or isinstance(value, str):
            return self.traced(name, value)
        layout = tuple((f.name, getattr(self, f.name)) for f in dataclasses.fields(self)
                       if f.name not in (*self.HOOKS, "config", "vjp"))
        key = ("identified", type(self), name, layout)
        try:
            hash(key)
        except TypeError:
            return self.traced(name, value)
        leaves: list = []
        try:
            place = (key, jax_config.trace_context(), _held_key(value, leaves))
            hash(place)
        except TypeError:
            # A hook holding an array or a cycle can only be kept for this call.
            return once_a_call(value, key, lambda: self.traced(name, value))
        found = _TRACED.get(place)
        if found is not None and all(ref() is leaf for ref, leaf in zip(found[0], leaves, strict=True)):
            return found[1]
        identity = self.traced(name, value)
        try:
            # The cache the callback drops its entry from bound as it is made: a leaf collected as the
            # interpreter exits outlives the module's globals, `_TRACED` then None.
            refs = tuple(weakref.ref(leaf, lambda _, place=place, held=_TRACED: held.pop(place, None))
                         for leaf in leaves)
        except TypeError:
            # A callable no weak reference holds: traced each time.
            return identity
        _TRACED[place] = (refs, identity)
        return identity


    def lowering(self, ba: tokamax.BoundArguments, config) -> tuple[Callable, tuple]:
        """The launch of `ba` at `config` as a resource derivation lowers it (never run), or with `config`
        None at the config `__call__` takes (derived; where a device certifies launches as it traces,
        `report.certified`, a config whose kernels spill refused for the next): a function of the call's
        arrays making this launch's kernels alone (its walk where it states one, `certified_walk`) and
        their abstract values, each of its array's weak type and manual axis type in its call's map
        (`programs.manual_spec`), which a certification's map casts it to (`report.lowered_launch`);
        compiled, not interpreted, where the launch takes `interpret`."""
        from dew.nn.kernels.templates import bodies, launch_names

        dynamic, fill = programs.holes((ba.args, ba.kwargs), traced_operand)
        walk = None if config is None else self.certified_walk(ba, config)

        def fn(*arrays):
            args, kwargs = fill(arrays)
            if "interpret" in kwargs:
                kwargs = {**kwargs, "interpret": False}
            if config is None:
                return self(*args, **kwargs)
            # Traced as a call of it is (`__call__`): its kernels carry the launch's digest and state the
            # launch's register models (`refusals.Launch.kernels`).
            with launch_names.launching(self, ba, config) as hooks:
                return self._captured(config, args, kwargs, hooks, walk)

        typed = [jax.typeof(leaf) for leaf in dynamic]
        # Lowered with its settled arrays settled again as the lowering's fresh tracers of them, as the call
        # reads them (`bodies.settled_through`).
        return bodies.settled_through(fn, dynamic), tuple(
            programs.manual_spec(leaf.shape, leaf.dtype, each.mat, each.sharding.mesh,
                                 weak_type=each.weak_type)
            for leaf, each in zip(dynamic, typed, strict=True))

    def drawn(self, ba: tokamax.BoundArguments, seed: int = 0) -> tuple[list[jax.Array], Callable]:
        """The arrays the tuner times `ba`'s launch on, `operands` of its traced operands' stand-ins
        (`stand_ins`: a host constant none, its values as the call states them), and `fill(arrays) ->
        (args, kwargs)`, its arguments with those arrays in their places."""
        shapes, fill = programs.holes((ba.args, ba.kwargs), _standing_in, is_leaf=_standing_in)
        return self.operands(shapes, seed), fill

    def operands(self, specs: list[jax.ShapeDtypeStruct], seed: int) -> list[jax.Array]:
        """Arrays at `specs` to time the launch on: normal floats, zero integers."""
        keys = jax.random.split(jax.random.key(seed), len(specs))
        return [jax.random.normal(key, spec.shape, spec.dtype) if jnp.issubdtype(spec.dtype, jnp.floating)
                else jnp.zeros(spec.shape, spec.dtype) for key, spec in zip(keys, specs, strict=True)]


@dataclasses.dataclass(frozen=True)
class Relieved[C: Hashable](KernelOp):
    """A launch whose derivation, from its operands' shapes alone, steps past its refusals
    (`refusals.refused`: a compile found a kernel of it spilling): its heuristic, else the first config its
    relief (`relief`) steps it to that no compile refused, else the relief's last again, kept (`keeps`), so no
    program is relowered for a refusal it cannot take. A launch reading none relowered its whole program each
    compile and launched the spilling config again (row 16594)."""

    def relief(self, ba: tokamax.BoundArguments, config: C) -> tuple[C, ...]:
        """`config`, then each config a spill steps it to in turn, read from `ba`'s shapes alone."""
        raise NotImplementedError(f"{type(self).__name__} states no relief")

    def remaining(self, ba: tokamax.BoundArguments) -> C:
        walk = self.relief(ba, self._get_heuristics_config(ba))
        target = generation.gpu_target()
        return next((config for config in walk if not refusals.refused(self, ba, config, target)), walk[-1])

    def keeps(self, ba: tokamax.BoundArguments, config: Hashable) -> bool:
        # Its relief derived from its operands' shapes and refusals alone, read past their trace as within it.
        return self.offered_again(ba, config)


MOST_WARPS = 8
"""The most warps a spilling launch's relief steps it to (`relieved`): past eight a block's threads share its
64K registers so each holds fewer than the 255 it may at eight, a doubling of the warps halving what a thread
needs and what it holds alike."""


class Stepped(Protocol):
    """A config a relief steps (`relieved`): a dataclass whose int fields its walks name."""

    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field]]


def relieved[C: Stepped](config: C, *walks: tuple[str, Callable[[int], int], int]) -> tuple[C, ...]:
    """`config`, then each config a spill steps it to in turn (`Relieved.relief`): each of `walks`' fields
    `(name, step, bound)` in its turn stepped while short of its bound, a step up (twice the warps) while
    below it, a step down (a stage fewer, half the rows or a block) while above it."""
    found = [config]
    for name, step, bound in walks:
        while (value := getattr(found[-1], name)) != bound and (value < bound) == (step(value) > value):
            found.append(dataclasses.replace(found[-1], **{name: step(value)}))
    return tuple(found)


def twice(value: int) -> int:
    """A relief's step up (`relieved`): twice `value`."""
    return 2 * value


def halved(value: int) -> int:
    """A relief's step down by halves (`relieved`): half `value`."""
    return value // 2


def fewer(value: int) -> int:
    """A relief's step down by ones (`relieved`): one fewer than `value`."""
    return value - 1


_Structure = tuple[jax.tree_util.PyTreeDef]
"""A tree's structure in a one-element tuple: JAX declares `PyTreeDef` as a value, which a type admits only
inside another (`dew.nn.kernels.options._Structure`)."""


@dataclasses.dataclass(eq=False)
class _Held:
    """A launch's held trace (`lowered_once`): its program, its outputs' structure, the kernels it named
    (`launch_names.naming`) and the launch whose trace made it (`caller`); the facts it read are its holder's
    (`_cache.holding`). `identity`, the launch whose trace it is alone, where the trace read its launch past
    its carried kernels (`launch_names.reading_launch`); None where it read none, any launch taking it."""

    jaxpr: jax_core.Jaxpr
    outputs: _Structure
    named: tuple
    caller: str | None = None
    identity: bytes | None = None
    called: collections.OrderedDict[str | None, Held[Callable]] = dataclasses.field(
        default_factory=collections.OrderedDict)

    def bound(self, launched: str | None) -> Callable:
        """Its jit for the launch `launched`, its kernels' calls carrying it (`launch_names.recalled`); those
        of the `LAUNCHES_BOUND` launches that took it last kept (`_cache.holding`)."""
        from dew.nn.kernels.templates import launch_names

        def made() -> Callable:
            (outputs,) = self.outputs
            run = jax_core.jaxpr_as_fun(launch_names.recalled(self.jaxpr, self.caller, launched))
            return owned_program(lambda *xs: jax.tree.unflatten(outputs, run(*xs)))

        return _cache.holding(self.called, launched, made, LAUNCHES_BOUND)


LAUNCHES_HELD, LAUNCHES_BOUND = 4096, 8
"""The traces `lowered_once` holds a launch, and the launches' jits each binds (a config's rungs taking it),
the least recently taken dropped past them."""


def lowered_once(static: tuple[str, ...], *, configured: tuple[str, ...] = (), at: str | None = None,
                 kernels: Callable[[Callable, Mapping], Collection[str]] | None = None,
                 unless: Callable[[], bool] = lambda: False) -> Callable[[Callable], Callable]:
    """A kernel launch jitted with the arguments its signature names among `static` static: JAX keys its
    program on them and its operands' shapes and dtypes, so each configuration is traced and lowered once,
    no operand held. Its trace is held under those and the trace state as the program tracing it reads it
    (`options.launch_context`), taken where
    each fact it read answers as it did (`_cache.holding`; `LAUNCHES_HELD` of them): launches whose statics
    and operand types meet take one trace, its Mosaic GPU kernels named by its body (`launch_names.held_body`)
    and each call binding it, their calls carrying its own launch (`_Held.bound`), so a spill refuses each
    launch that compiled it; a trace that read its launch past them (`launch_names.reading_launch`: a Triton
    kernel's name) is held under the tracing launch's identity too (`launch_names.launch_identity`), its
    kernels named for it (`launch_names.renamed`). A call whose static arguments reach a
    closure (`holdable`), or one `unless` names, runs the launch itself: jit's cache would keep the closure,
    and any array it reaches, alive. Its kernels are of the form its statics state but the `configured`
    ones, those the template says its config carries (read by kernel names through `KernelOp.emitted`;
    `refusals.forming`): statics differing outside the config trace each kernel of a name apart, and a
    template that says nothing names every static. The static `at` names carries the config its kernels
    are emitted at, a level of the launch's. The `configured` statics are narrowed to what its kernels
    read of them (`kernels`, each config's `at`): another kernel's residents or a producer's raise leaves
    a launch given what it was, its trace held; one naming a kernel it does not say it builds is refused."""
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
            # Certification loads where a launch traces, never as a template's module is imported.
            from dew.nn.kernels.templates import launch_names

            given = dict(signature.bind(*args, **kwargs).arguments)
            builds = None if kernels is None else frozenset(kernels(launch, given))
            if builds is not None:
                given.update({name: given[name].at(builds) for name in configured
                              if given.get(name) is not None})
            statics = {name: given[name] for name in names if name in given}
            stated = tuple((name, value) for name, value in statics.items() if name not in configured)
            # The form excludes configured fields. A local function also needs the launch's
            # identity, which keys hooks by what they compute rather than their qualified names.
            use = _StaticUse()
            use.visit(stated)
            identified = (stated, launch_names.launch_identity().decode()) if use.unnamed else stated
            form = opaque(parameter_key(identified))
            with refusals.forming(form, at=None if at is None else given.get(at)):
                if unless() or not use.stable or any(
                        not holdable(statics[name]) for name in configured if name in statics):
                    launch_names.read_launch()
                    return calling(given)
                leaves, operands = jax.tree.flatten({name: value for name, value in given.items()
                                                     if name not in statics})
                # As the program tracing it reads it (`options.launch_context`): one trace held whether or
                # not a program encloses the call (certification's lowering of it alone and a plain jit's).
                with launch_names.replayed():
                    state = options.launch_context()
                # Its statics its config's part: a launch apart in another kernel's alone takes it, rebound.
                caller, identity = launch_names.launch_declared().get(LAUNCH), launch_names.launch_identity()
                types = tuple(map(jax.typeof, leaves))
                key = (tuple(statics.items()), operands, types, state)
                # What the trace's kernels read but their launch: its function and its operands' types, its
                # statics their form and their config's part (`refusals.forming`, `KernelOp.emitted`).
                body = repr((launch.__module__, launch.__qualname__, str(operands), tuple(map(str, types))))
                made = []

                def making() -> _Held | None:
                    def traced(*values):
                        return calling({**statics, **jax.tree.unflatten(operands, values)})

                    with launch_names.naming() as named, launch_names.reading_launch() as read:
                        program = owned_program(traced).trace(*leaves)
                    strays = {kernel_names.kernel_of(took)[0] for *_, took in named if took is not None
                              and builds is not None and kernel_names.kernel_of(took)[0] not in builds}
                    if strays:
                        raise ValueError(f"{launch.__qualname__} builds {sorted(strays)}, which it does not "
                                         f"say it builds ({sorted(builds or ())}): it was given none of "
                                         "their config")
                    if len(program.jaxpr.in_avals) != len(leaves):
                        # It read a value of the trace around it that is none of its operands, which its
                        # program takes ahead of them: no function of its key, so none is held and each call
                        # runs the launch itself.
                        return None
                    # Finalize each hook at the boundary that owns the trace. Renaming a held
                    # body's kernels on every bind would give MLIR a different callee per layer.
                    lowered = launch_names.kernels_renamed(program.jaxpr)
                    made.append(_Held(lowered, (jax.tree.structure(program.out_info),), tuple(named), caller,
                                      identity if read else None))
                    return made[-1]

                with launch_names.held_body(body):
                    found = _cache.holding(held, key, making, LAUNCHES_HELD)
                    # A held trace another launch made reading itself: this launch's own, held beside it.
                    if found is not None and not made and found.identity not in (None, identity):
                        found = _cache.holding(held, (key, identity), making, LAUNCHES_HELD)
                    # A held trace taken whose kernels this launch names otherwise read what its key leaves
                    # out (a nested launch's part): this launch's own, held beside it by those names.
                    if (found is not None and not made
                            and (now := launch_names.renamed(found.named)) is not None):
                        found = _cache.holding(held, (key, now), making, LAUNCHES_HELD)
                        if found is not None and not made:
                            # Its own kernels' models registered on this launch, over the first trace's.
                            launch_names.renamed(found.named)
                if found is None or found.identity is not None:
                    # Run itself, or its launch's own trace: a trace holding it reads this launch.
                    launch_names.read_launch()
                return calling(given) if found is None else found.bound(caller)(*leaves)

        return called

    return decorate


class _StaticUse:
    """Decide whether to hold a static and how to name it in one traversal.

    A shared subtree is legal. Only a reference to an active ancestor forms a cycle.
    Prepared hooks are equal by source, so their rewritten closures are never retained as keys.
    """
    def __init__(self):
        self.path: set[int] = set()
        self.stable = True
        self.unnamed = False
        # Each part visited whole, held so no freed part lends its id: a shared part visited again adds
        # nothing (a cycle through it is found on its first visit), so a graph sharing its parts at every
        # level is visited in time linear in its parts, not its paths.
        self.visited: dict[int, object] = {}

    def visit(self, value) -> None:
        if id(value) in self.path or isinstance(value, (jax.Array, np.ndarray, jax.core.Tracer)):
            self.stable = False
            return
        if id(value) in self.visited:
            return
        if isinstance(value, functools.partial):
            parts = (value.func, *value.args, *value.keywords.values())
        elif inspect.isfunction(value):
            self.unnamed |= "<" in value.__qualname__
            self.stable &= value.__closure__ is None
            parts = (*(value.__defaults__ or ()), *(value.__kwdefaults__ or {}).values())
        elif type(value) is targets.Frozen:
            parts = (*value.keys(), *value.values())
        elif isinstance(value, (list, set, bytearray, Mapping)) or inspect.ismethod(value):
            self.stable = False
            return
        elif isinstance(value, (tuple, frozenset)):
            parts = value
        elif isinstance(value, Prepared):
            parts = (value.source,)
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            parts = tuple(getattr(value, field.name, _UNSET) for field in dataclasses.fields(value))
        else:
            self.stable &= value is not _UNSET and (isinstance(value, type) or not callable(value))
            return
        self.path.add(id(value))
        for part in parts:
            self.visit(part)
        self.path.remove(id(value))
        self.visited[id(value)] = value


_UNSET = object()


def _standing_in(leaf) -> bool:
    return isinstance(leaf, jax.ShapeDtypeStruct)


def stand_ins(ba: tokamax.BoundArguments) -> list[jax.ShapeDtypeStruct]:
    """`ba`'s traced operands' stand-ins (`ShapeDtypeStruct`s) in its binding's order, each the array
    `KernelOp.drawn` draws in its place: no host constant's, which stays its value."""
    leaves = jax.tree.leaves((ba.args, ba.kwargs), is_leaf=_standing_in)
    return [leaf for leaf in leaves if _standing_in(leaf)]


def traced_operand(leaf) -> bool:
    """Whether a launch's lowering takes `leaf` as one of its traced arrays (`KernelOp.lowering`, a lowering
    worker's recipe): an array or its abstract value, but no host constant (a NumPy array: a call's stated
    group sizes), whose values its launch reads as it traces (`row_tiles.whole_tiles`, its tables made on
    the host) as the call's did."""
    return hasattr(leaf, "shape") and hasattr(leaf, "dtype") and not isinstance(leaf, np.ndarray)


def holdable(value: Hashable | jax.Array) -> bool:
    """Whether caching this static would retain only immutable values and no arrays or tracers."""
    use = _StaticUse()
    use.visit(value)
    return use.stable


def program(function: Callable, *arguments: jax.ShapeDtypeStruct) -> str:
    """What `function` computes, traced at `arguments`, as a key: a digest of its jaxpr's structure and
    closed-over arrays' values, so every process keys a launch alike and takes process 0's config (`_settle`).
    Never its printed form: JAX's printer is too slow for launch hooks. A captured traced array is data the
    launch reads, so it keys by shape and dtype alone. Traced in no mesh (`programs.meshless`): a launch's
    function computes tile by tile, alike under any mesh, so a launch keys and names its kernels alike in its
    program and certification's placement, as ptxas may assemble a kernel differently under another name."""
    # A prepared hook by its source, which its rewritten form computes the same values of (`Prepared`).
    traced = function.source if isinstance(function, Prepared) else function
    # A fresh function, which JAX's tracing cache keys by its identity: it keys a callable by equality, so an
    # equal hook of another call would take this one's program.
    with programs.meshless():
        closed = jax.make_jaxpr(lambda *values: traced(*values))(*arguments)
    return tuning_evidence.fingerprint(closed)


def _identity(op: tokamax.Op) -> tokamax.Op:
    """`op` as its picks name it: without the config and the vjp a call sets, its hook fields by what they
    compute, read once per hook while it lives so a model's shared hooks trace once (`KernelOp.identified`,
    row 14185: the digest picks persist under across checkouts and every launch's identity reads,
    `refusals._identity`); its `pulled` out of the repr that identity reads, a launch's certification
    keying its reverse mode itself (`report.certified`)."""
    if not isinstance(op, KernelOp):
        return op.replace(config=None, vjp=None)
    fields = {field.name for field in dataclasses.fields(op)}
    hooks = {name: op.identified(name, getattr(op, name)) for name in op.HOOKS if name in fields}
    return op.replace(config=None, vjp=None, **hooks)


class Placement(NamedTuple):
    """Where a launch traced (`Observed.placed`): the context's abstract mesh, whose GPU model keys its picks
    (an abstract GPU's, `Trainer.lower_for`'s), its concrete mesh, whose devices state the GPU's own facts,
    empty where it traced under none, and the device assumed (`generation.assumption`: a GPU's target and
    its facts), None where none was."""

    abstract: jax.sharding.AbstractMesh
    concrete: jax.sharding.Mesh
    assumption: generation.Assumption | None = None

    @classmethod
    def current(cls) -> Placement:
        """The context's own."""
        return cls(jax.sharding.get_abstract_mesh(), mesh_lib.get_concrete_mesh(), generation.assumption())

    def device_kind(self) -> str:
        """GPU/device model keying this placement's picks: concrete mesh device, abstract mesh device, or
        default device."""
        if not self.concrete.empty:
            return self.concrete.devices.flat[0].device_kind
        return (self.abstract.abstract_device or get_default_device()).device_kind

    def __reduce__(self) -> tuple:
        """Rebuilt in another process (a prepare's record, `arm_store`) whole but for its concrete devices,
        this process's, none of another's."""
        return Placement, (self.abstract, mesh_lib.empty_concrete_mesh, self.assumption)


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


def bucketed(spec: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
    """`spec` with its leading (token) axis at the next power of two."""
    return jax.ShapeDtypeStruct((1 << max(spec.shape[0] - 1, 0).bit_length(), *spec.shape[1:]), spec.dtype)


def rows_bucketed(value):
    """A token-counted argument as a launch's key reads it (`KernelOp.keyed`, its cache key): its shape at
    its key's rows (`bucketed`), each array's alike in a tuple of them (a hook's side operands)."""
    return jax.tree.map(lambda leaf: bucketed(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)), value)


Launch = tuple[KernelOp, tokamax.BoundArguments]
"""One launch a lowering traced, its op and keyed arguments (`seen`)."""

type _LaunchKey = tuple[tokamax.Op, Hashable]


def _launch_key(ba: tokamax.BoundArguments) -> _LaunchKey:
    """A launch's key in the picks store, a stored launch's and a fresh one's alike."""
    return ba.op, ba.autotuning_cache_key


def _contents(path: str) -> bytes | None:
    """The bytes at `path`, read whole, None where none are: a file's, replaced whole (`write_atomically`) or
    written once; a bucket's object (`dew._files.is_uri`, the cache's records there,
    `dew._cache.records_root`) as one version of it (`_versioned`), never a part of a later writer's."""
    if is_uri(path):
        held = _versioned(path)
        return None if held is None else held[0]
    with contextlib.suppress(FileNotFoundError), open(path, "rb") as file:
        return file.read()
    return None


def _versioned(path: str) -> tuple[bytes, str] | None:
    """The bucket's object at `path` and the version its store holds it at, read as one version (the data
    layer's store, `dew._files.Publisher.versioned`); None where none is."""
    with _bucket_failures(path):
        return _publisher(path).versioned(path)


def _published(path: str, payload: bytes, version: str | None) -> bool:
    """`payload` written as the bucket's object at `path` only while its store holds `version`, or, None,
    none (`dew._files.Publisher.published`: GCS's if-generation-match, S3's If-Match and If-None-Match);
    whether it was."""
    with _bucket_failures(path):
        return _publisher(path).published(path, payload, version)


def _publisher(path: str) -> Publisher:
    """The data layer's store (`dew._files.publisher`); a bucket's records with none are a store this process
    cannot read or write (`dew._cache.records_root` keeps them on the host where it registers none)."""
    if (store := publisher()) is None:
        raise OSError(f"no store reads the bucket at {path}: the data layer is not imported")
    return store


@contextlib.contextmanager
def _bucket_failures(path: str) -> Iterator[None]:
    """A bucket's store's failure, past its transport's own retries, raised as an OSError, the failure each
    reader and writer of the records takes as a store it cannot read or write, as JAX takes any of its cache's
    (`jax._src.compiler`): gcsfs's refused request (a 503 on its last retry), google-auth's, aiohttp's and
    botocore's are none, and would end the compile that asked."""
    try:
        yield
    except OSError:
        raise
    except Exception as failed:
        raise OSError(f"the store at {path} failed: {failed!r}") from failed


def shapes(value):
    """`value`'s arrays as their shapes and dtypes (a tracer as the value it stands for), its other parts as
    they are: a host constant (a NumPy array, `traced_operand`'s none: a call's stated group sizes, an
    unpacked delta rule's chunk and span descriptors) as itself, which its launch reads as it traces, so a
    record of the call (`Observed`), its key and the operands the tuner times it on state them as the call
    did."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                        if isinstance(leaf, jax.Array) else leaf, value)


@dataclasses.dataclass(frozen=True)
class Stated:
    """A host constant as a launch's key and identity hold it (`KernelOp._get_autotuning_cache_key`,
    `refusals._identity`): its shape, its dtype and a digest of its values, which its launch's legality and
    walks read, so a pick and a kernel are held for the values they were made at."""

    shape: tuple[int, ...]
    dtype: str
    digest: str

    @classmethod
    def of(cls, array: np.ndarray) -> Stated:
        return cls(tuple(array.shape), str(array.dtype), hashlib.sha256(array.tobytes()).hexdigest()[:16])


class Observed(NamedTuple):
    """One launch traced under `seen`: its op and arguments as its key reads them (`KernelOp.keyed`), the
    config it took (`KernelOp.taken`: a pin, its key's pick or its heuristic) and the arguments it took it for
    (its shapes, which its heuristic reads), its digest (`launch_names.launch_digest`) and its placement, the
    GPU it was chosen for (`Placement`: a compile-only GPU's, which no launch states once the trace ends)."""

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
"""What a kernel call's making has read once (`one_call`, `once_a_call`): a call's own, which no trace reads
to make its program (`_cache.untraced`), so no trace kept past the call is keyed by it."""


def one_call[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """`function`, a kernel call's whole making (route choice, config derivation and pricing, launch
    emission), within which one table holds what `once_a_call` builds: a hook a launch reads traced once
    across them, nothing of it held past the outermost call."""
    @functools.wraps(function)
    def within(*args: P.args, **kwargs: P.kwargs) -> R:
        outer = _CALL_SCOPED.get()
        with _records.scoped(_CALL_SCOPED, {} if outer is None else outer):
            return function(*args, **kwargs)

    return within


def once_a_call[R](held, key: tuple, build: Callable[[], R], *, recorded: bool = True) -> R:
    """`build()` once a kernel call's making (`one_call`) for the object `held` (a hook, or a prepared
    hook's source), its `key` and the trace's context (`jax_config.trace_context()`: the assumption and
    numerics a kernel is chosen in), a reference to `held` kept beside its result while the call lasts
    (`_referenced`), an entry whose referent is no longer `held` stale (its id another object's) and built
    again; outside a call `build()` each time. `key`, hashable, holds everything `build` reads besides
    `held` and the context: a key missing one replays a build made for another. A build that records nothing
    into a trace's collections (`recorded` False: a launch's identity) is held alike under each of them
    (`_unrecorded`), which a weighing makes anew for every call it weighs."""
    call = _CALL_SCOPED.get()
    if call is None:
        return build()
    context = jax_config.trace_context()
    place = (id(held), key, context if recorded else _unrecorded(context))
    found = call.get(place)
    if found is None or found[0]() is not held:
        found = call[place] = (_referenced(held), build())
    return found[1]


@functools.cache
def _recording_places() -> frozenset[int]:
    """Where JAX's trace context holds the collections a trace records into (`_cache.RECORDING`)."""
    places = set()
    for context in _cache.RECORDING:
        marker = object()
        with context(marker):
            places.add(next(at for at, value in enumerate(jax_config.trace_context()) if value is marker))
    return frozenset(places)


def _unrecorded(context: tuple) -> tuple:
    """`context` without the collections a trace records into, under any of which a program is the same."""
    places = _recording_places()
    return tuple(None if at in places else value for at, value in enumerate(context))


def _referenced[T](held: T) -> Callable[[], T | None]:
    """`held` as `once_a_call` keeps it: by a weak reference, so a call's table holds none of an inner trace's
    values past that trace (a launch's bound arguments, whose arrays are its tracers: a call outlasting the
    branch of a `lax.switch` it traced held them, which `jax.checking_leaks` reports)."""
    try:
        return weakref.ref(held)
    except TypeError:
        # A value no weak reference names (a tuple, a dict): held while the call lasts, so its id names no
        # other object's entry.
        return lambda: held


class Seen(list[Observed]):
    """The launches traced under `seen`, each as it was observed (`Observed`), in the order they traced."""


def shaped(ba: tokamax.BoundArguments) -> tokamax.BoundArguments:
    """`ba` as a record of its launch holds it (`Observed.arguments`): its arrays as their shapes and
    dtypes (`shapes`), so no record holds a tracer of the trace it was made in, past that trace or within
    it (a marked span's jit, traced within its caller's record, `dew.algebra.fusion.recorded`)."""
    return tokamax.BoundArguments(ba.op, {name: shapes(value) for name, value in ba.arguments.items()})


class _Seen:
    """The launches a lowering traced under `seen` (`Seen`); hashed by identity, as
    `dew._cache.KERNEL_SEEN` keys on it."""

    def __init__(self) -> None:
        self.found = Seen()


@contextlib.contextmanager
def seen() -> Iterator[Seen]:
    """Each kernel launch traced within whose config is read from picks, as `Observed` (its op, keyed
    arguments, the config it took and where), recorded as it traces: a fresh collection each time, so a
    trace cached before traces again."""
    collected = _Seen()
    try:
        with _cache.KERNEL_SEEN(collected):
            yield collected.found
    finally:
        # The collection a cached trace's key keeps past the block (JAX's, which keys every trace under it,
        # a library function's too, for as long as that function lives) holds none of its launches: their
        # ops and bound arguments, held otherwise for the process (as `grouped_matmul.weighed`'s).
        collected.found = Seen()


def noted(found: Seen) -> None:
    """Record `found`, the launches a trace took under `seen` and their configs (`Observed`), into the
    collection open in this context, as its launches did as they traced: a held, reused trace
    (`dew.algebra.fusion`'s regions) records the launches it holds where its program is written.
    None where no collection is open."""
    if (collected := _cache.KERNEL_SEEN.value) is not None:
        collected.found.extend(found)


@contextlib.contextmanager
def pinned(configs: Mapping[type[KernelOp] | tuple[tokamax.Op, Hashable], Hashable]) -> Iterator[None]:
    """Each launch of a kernel `configs` names, traced within, takes that config where its space at the
    launch's key holds it, any stored pick or heuristic set aside: for the float64 gate at every config
    of a space and a lab timing one. A launch named as the store keys it (`(op, key)`, `_launch_key` of its
    keyed arguments: its op whole and its `autotuning_cache_key`) is pinned alone, before any pin of its
    kind: a config one launch of a kind refuses is held to the gate at the launch that takes it. An enclosing
    block's pins of other kinds hold within it too, a kind it pins again taking its own."""
    held = {**dict(_cache.KERNEL_PINS.value), **configs}
    # In one order whatever order `configs` names them, so equal pins are one trace context.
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
    kind, whose resources the config was not chosen for (`attention_mosaic.MosaicForward.scaled`; its own
    config there can raise `Unpinnable`)."""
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
