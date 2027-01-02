"""The values a kernel's stored picks, a verdict's record and a kept program's facts hold, in Dew's own JSON
(`encoded`, `decoded`): what one process writes and another rebuilds equal; and the key a hook's trace is held
by within a process (`held_key`). It loads no launch
(`dew.nn.kernels.tuning`), which a program that launches none never needs."""

from __future__ import annotations

import dataclasses
import enum
import importlib
import json
import types
from collections.abc import Callable, Hashable, Iterator, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from dew import _records
from dew._records import JSON
from dew._rime import facts as _rime_facts

from ..derivative_kinds import FieldHook
from . import targets
from .hooks import Prepared

type Rebuilt = Hashable | list | dict | np.ndarray
"""What `decoded` rebuilds: an op's field, a launch's argument (a host constant's array among them) or a
config."""


class Unreadable(ValueError):
    """A stored launch or timing this checkout cannot rebuild: another checkout's kernel, its fields or
    its config's, or JSON this module did not write. `_read` keeps such an entry as it is."""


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
    members = _located(read_field(_records.text, stored.get("enum"), "enum")).__dict__
    member = members.get(read_field(_records.text, stored.get("name"), "name"))
    if not isinstance(member, enum.Enum):
        raise Unreadable(f"no such member in this checkout: {stored!r}")
    return member


def _host_array(stored: dict) -> np.ndarray:
    """The host constant a `host` kind writes (`traced_operand`'s none: a call's stated group sizes), its
    values from their hex, read-only; `Unreadable` where they are no hex or fill no array of its shape."""
    written = read_field(_records.text, stored.get("host"), "host")
    shape = read_field(_records.integers, stored.get("shape"), "shape")
    try:
        dtype = _dtype(read_field(_records.text, stored.get("dtype"), "dtype"))
        return np.frombuffer(bytes.fromhex(written), dtype).reshape(shape)
    except ValueError as error:
        raise Unreadable(f"stored host values fill no {shape} array: {written!r}") from error


def _rime_value(stored: dict) -> Rebuilt:
    name = read_field(_records.text, stored.get("rime"), "rime")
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


def _target_state(handle: _rime_facts.TargetHandle) -> dict[str, JSON]:
    """A target as a record stores it: Rime's versioned state of it (`TargetHandle.to_state_dict`), the one
    transport its pickle takes too (`targets.GpuTarget.__reduce__`), its overrides and provenance among it."""
    return {"state": encoded(handle.to_state_dict())}


def _target_handle(stored: dict) -> _rime_facts.TargetHandle:
    """A target a record stores (`_target_state`), its state read back by Rime's reader of it, which refuses
    a state of another schema; one an earlier Dew stored by its constructor's arguments read by them, the
    one translation its records need."""
    if "state" in stored:
        state = decoded(stored["state"])
        if not isinstance(state, dict):
            raise Unreadable(f"TargetHandle's stored state is no mapping: {state!r}")
        try:
            return _rime_facts.TargetHandle.from_state_dict(state)
        except (TypeError, ValueError) as error:
            raise Unreadable(f"TargetHandle's stored state is not this checkout's: {error}") from error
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
    cls = _located(read_field(_records.text, stored.get("dataclass"), "dataclass"))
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


def keyed_pairs(entries: object) -> Iterator[tuple[Hashable, JSON]]:
    """The keyed entries shared by stored mappings and timing tables."""
    if not isinstance(entries, list):
        raise Unreadable(f"expected a stored list of pairs: {entries!r}")
    for pair in entries:
        if not isinstance(pair, list) or len(pair) != 2:
            raise Unreadable(f"expected a stored pair: {pair!r}")
        yield hashable(decoded(pair[0])), pair[1]


def read_field[T](reader: Callable[[_records.JSON, str], T], value: _records.JSON, key: str) -> T:
    """`value` read by `dew._records`' `reader`; `Unreadable` where it refuses it."""
    try:
        return reader(value, key)
    except ValueError as error:
        raise Unreadable(str(error)) from error


def _bytes(stored: dict) -> bytes:
    """The bytes a `bytes` kind's hex names (a packed matrix's form digest, a static field of a launch's
    matrix, row 13700); `Unreadable` where it is no hex."""
    written = read_field(_records.text, stored.get("bytes"), "bytes")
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


def hashable(value: Rebuilt) -> Hashable:
    """A tuple or frozen config can contain a field that no longer hashes."""
    if isinstance(value, (list, dict, np.ndarray)):
        # A key holds a host constant as `Stated`, never its array.
        raise Unreadable(f"expected a hashable value in a kernel's picks: {value!r}")
    try:
        hash(value)
    except TypeError as error:
        raise Unreadable(f"unhashable field in a stored key: {value!r}") from error
    return value


def class_name(cls: type) -> str:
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
    """The class `class_name` names; `Unreadable` where this checkout has no such class."""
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
         lambda stored: jax.ShapeDtypeStruct(read_field(_records.integers, stored.get("shape"), "shape"),
                                             _dtype(read_field(_records.text, stored.get("dtype"), "dtype"))),
         beside=lambda value: {"dtype": str(value.dtype)}),
    _Kind("dtype", lambda value: isinstance(value, np.dtype), str,
         lambda stored: _dtype(read_field(_records.text, stored.get("dtype"), "dtype"))),
    # Built-in bytes alone (a packed matrix's form digest): a bytes-valued enum member stays an enum's.
    _Kind("bytes", lambda value: type(value) is bytes, bytes.hex, _bytes),
    _Kind("enum", lambda value: isinstance(value, enum.Enum), lambda value: class_name(type(value)),
         _enum_member, beside=lambda value: {"name": value.name}),
    _Kind("class", lambda value: isinstance(value, type), class_name,
         lambda stored: _located(read_field(_records.text, stored.get("class"), "class"))),
    _Kind("function", lambda value: isinstance(value, types.FunctionType), _function_name,
         lambda stored: _located_function(read_field(_records.text, stored.get("function"), "function"))),
    _Kind("rime", lambda value: isinstance(value, _rime_facts.VALUE_TYPES),
          lambda value: type(value).__name__, _rime_value,
          beside=lambda value: {"args": encoded(value.__reduce__()[1])}),
    _Kind("target_handle", lambda value: isinstance(value, _rime_facts.TargetHandle),
          lambda value: value.semantic_key(), _target_handle, beside=_target_state),
    _Kind("gpu_target", lambda value: isinstance(value, targets.GpuTarget),
          lambda value: value._rime_handle.semantic_key(), _gpu_target,
          beside=lambda value: _target_state(value._rime_handle)),
    _Kind("dataclass", dataclasses.is_dataclass, lambda value: class_name(type(value)), _dataclass,
         beside=lambda value: {"fields": {field.name: encoded(getattr(value, field.name))
                                          for field in dataclasses.fields(value) if field.init}}),
    _Kind("tuple", lambda value: isinstance(value, tuple), lambda value: [encoded(e) for e in value],
         lambda stored: tuple(map(decoded, _elements(stored, "tuple")))),
    # A frozenset by its members in one order (their JSON's), so equal sets write equal JSON.
    _Kind("frozenset", lambda value: isinstance(value, frozenset),
         lambda value: sorted((encoded(member) for member in value), key=lambda member: json.dumps(
             member, sort_keys=True)),
         lambda stored: frozenset(hashable(decoded(e)) for e in _elements(stored, "frozenset"))),
    _Kind("mapping", lambda value: isinstance(value, Mapping),
         lambda value: [[encoded(key), encoded(entry)] for key, entry in value.items()],
         lambda stored: {key: decoded(value) for key, value in keyed_pairs(stored.get("mapping"))}),
)
"""Each kind of value the picks' JSON holds but a scalar's and a list's, in the order a value is matched
against them (`encoded`) and a stored object read by its tag (`decoded`)."""


def held_key(value, leaves: list, path: frozenset = frozenset(), first: dict | None = None) -> Hashable:
    """`value` as a hook's held trace is keyed (`tuning._TRACED`): a field hook (`FieldHook`) by its class's
    identity (appended to `leaves`) and its fields' keys, or by its own identity where they hold no key (a
    cycle back to it, an array); any other callable by its identity (appended to `leaves`); a tuple's, a
    list's and a dataclass's parts in turn (a launch's hooks bundle, rebuilt each bind around one retained
    callable); any other value as it hashes, as `jax.jit` reads a static. A part held again (a bundle sharing
    a part) keyed whole once and then by its place among those first keyed (`first`, each held there so no
    freed part lends its id), so a graph sharing its parts keys in time linear in its parts, not its paths.
    `TypeError` for a value no hash holds, a graph that reaches a part of itself (`path`) among them."""
    first = {} if first is None else first
    if isinstance(value, Prepared):
        # Keyed as its source, which a launch's layers share however often their ops prepare it.
        return held_key(value.source, leaves, path, first)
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
            fields = tuple((field.name, held_key(getattr(value, field.name), held_leaves, inner, first))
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
        return type(value).__name__, tuple(held_key(part, leaves, inner, first) for part in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return class_name(type(value)), tuple((field.name, held_key(getattr(value, field.name), leaves, inner,
                                                                 first))
                                          for field in dataclasses.fields(value))
    hash(value)
    return type(value).__qualname__, value
