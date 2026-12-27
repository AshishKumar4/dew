"""Program keys: each value a trace holds as plain data (`parameter_key`), equal in every process that
computes alike, and a program by its digest (`jaxpr_digest`), its nested programs' digests within it, so
Dew's caches, kept lowerings, tuning records and stated facts key a trace across processes. A value held by
its identity alone (an unhashable object, a cycle, a function no statement holds) keys this process's work
alone, and stands in a portable description by its type's name (`opaque`)."""

from __future__ import annotations

import abc
import contextlib
import contextvars
import dataclasses
import enum
import functools
import hashlib
import types
import weakref
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import config as jax_config, core as jax_core, effects as jax_effects
from jax._src.hijax import HiPrim
from jax.core import ShapedArray
from jax.experimental.layout import Layout
from jax.extend import core as jcore

from dew import _records
from dew._rime import facts as _rime_facts


def typed_key(value) -> bool:
    """Whether `value` holds typed PRNG keys (`jax.random.key`), whose bits NumPy cannot read."""
    if not isinstance(value, (jax.Array, jax_core.Tracer, np.ndarray)):
        return False
    return jnp.issubdtype(value.dtype, jax.dtypes.prng_key)


def parameters_key(primitive: jcore.Primitive, values: Mapping) -> tuple[jcore.Primitive, Hashable]:
    """An equation's primitive and parameters as a region holds them: two equations of one primitive whose
    parameters are one (`parameter_key`) share one entry of its table (`Region.params`), the first's."""
    if not values:
        return primitive, ()
    if len(values) == 1:
        name, value = next(iter(values.items()))
        return primitive, ((name, parameter_key(value)),)
    return primitive, tuple((name, parameter_key(value)) for name, value in sorted(values.items()))


@functools.lru_cache(maxsize=1 << 16)
def _abstract_key(value: ShapedArray, sized: bool = True, placed: bool = True) -> Hashable:
    """An abstract value's key (`parameter_key`'s): its shape, dtype, weak type, placement, memory space,
    layout and manual axes, kept for each abstract value (JAX's own value equality and hash), which every
    window's structure reads of its every equation's outputs: a program's few distinct types, keyed once each,
    where each read built the key anew (2.27 million keys of a Qwen3.5-4B start's 40 passes, row 6782). Its
    placement by its partitions and its mesh's axes and memory, not the kind of device the mesh was made of,
    which a step compiled ahead for a GPU and the run on that GPU share no name of; its axes' sizes not where
    it is not `sized` (`unsized`), neither its placement nor its manual axes where it is not `placed`
    (`unplaced`)."""
    placement = manual = None
    if placed:
        sharding, axes = value.sharding, value.manual_axis_type
        mesh = sharding.mesh
        placement = (parameter_key(sharding.spec), parameter_key(mesh.axis_sizes if sized else None),
                     parameter_key(mesh.axis_names), parameter_key(mesh.axis_types),
                     parameter_key(sharding.memory_kind))
        manual = parameter_key((axes.varying, axes.unreduced, axes.reduced, axes.unreduced_kind))
    # Its dtype by its name, a PRNG key's extended one's too (`key<fry>`).
    return ("abstract", parameter_key(value.shape), ("dtype", value.dtype.name), value.weak_type,
            placement, parameter_key(value.memory_space), parameter_key(value.layout), manual)


@functools.lru_cache(maxsize=1 << 16)
def _abstract_spelled(value: ShapedArray, sized: bool, placed: bool = True) -> bytes | None:
    """`_abstract_key(value, sized, placed)` spelled (`_spelled`), once each abstract value as its key is,
    where the key holds no opaque part, which a body's key spells at each use in fresh slots; None where it
    holds one. Every body's digest reads its values' keys spelled: once a process, where each body spelled its
    own."""
    key = _abstract_key(value, sized, placed)
    held: list[Hashable] = []
    _collect_opaque(key, held)
    return None if held else _spelled(key)


def _cycle_guard(value, kind: type, seen: set[int], *, reject_device: bool,
                 build: Callable[[], Hashable], opaques: list[Hashable] | None = None) -> Hashable:
    """Run `build()` with `id(value)` on active ancestor stack `seen`; on a cycle raise `_Unshareable` when
    `reject_device` else key `value` by identity."""
    obj_id = id(value)
    if obj_id in seen:
        if reject_device:
            raise _Unshareable
        return _opaque_parameter(_named(kind), _Identity(value), opaques)
    seen.add(obj_id)
    try:
        return build()
    finally:
        seen.discard(obj_id)


_SCALARS = frozenset({bool, int, str, type(None)})
"""The values a structural key states as their type's name and themselves (`_parameter_key`,
`_in_process_param_key`)."""


def _scalars_key(value: tuple | list, kind: type) -> Hashable | None:
    """A sequence of scalars' structural key (`_SCALARS`: a call's donated inputs, a scan's linear flags),
    each scalar keyed as the key's recursion keys it, read without a frame of its own: they hold no part and
    close no cycle; None for a sequence holding any other value."""
    if not all(type(part) in _SCALARS for part in value):
        return None
    return "sequence", _named(kind), tuple((type(part).__name__, part) for part in value)


def _container_param_key(value, kind: type, recurse: Callable, seen: set[int], *,
                         reject_device: bool, opaques: list[Hashable] | None = None) -> Hashable | None:
    """Cycle-safe structural key for Python containers and `functools.partial`, or None for other types."""
    if isinstance(value, functools.partial):
        return _cycle_guard(value, kind, seen, reject_device=reject_device, opaques=opaques, build=lambda: (
            "partial", recurse(value.func, opaques), recurse(value.args, opaques),
            recurse(value.keywords, opaques)))
    if isinstance(value, (tuple, list)) and not isinstance(value, jax.sharding.PartitionSpec):
        if (scalars := _scalars_key(value, kind)) is not None:
            return scalars
        return _cycle_guard(value, kind, seen, reject_device=reject_device, opaques=opaques, build=lambda: (
            "sequence", _named(kind), tuple(recurse(part, opaques) for part in value)))
    # Sort by the keys themselves, before assigning their positions in the opaque table.
    if isinstance(value, (set, frozenset)):
        key = _cycle_guard(value, kind, seen, reject_device=reject_device, build=lambda: (
            "set", _ordered(recurse(part, None) for part in value)))
    elif isinstance(value, Mapping):
        key = _cycle_guard(value, kind, seen, reject_device=reject_device, build=lambda: (
            "mapping", _ordered((recurse(k, None), recurse(v, None)) for k, v in value.items())))
    else:
        return None
    return key if opaques is None else _collect_opaque(key, opaques)


def _ordered(keys: Iterable[Hashable]) -> tuple:
    """An unordered container's keys in the order of their spellings (`repr`), which orders them alike in
    every process; one key, or none, spelled by no `repr` (an equation's effects, most often one)."""
    held = tuple(keys)
    return held if len(held) < 2 else tuple(sorted(held, key=repr))


def parameter_key(value) -> Hashable:
    """Structural parameter key (`parameters_key`, `program.structure`, `tuning.program`): plain data across
    processes; unhashable, cyclic, or identity-equality objects by identity."""
    return _parameter_key(value, None)


def plain_key(value, *, sized: bool | None = None) -> Hashable | None:
    """The structural key of plain data, or None if any part is held by local identity.
    An explicit `sized` overrides the surrounding scope, including `unsized()`."""
    if sized is not None and sized != keys_are_sized():
        with _records.scoped(_SIZED, sized) if sized else unsized():
            return plain_key(value)
    opaques: list[Hashable] = []
    key = _collect_opaque(parameter_key(value), opaques)
    return None if opaques else key


_PLAIN_PROGRAM = contextvars.ContextVar("plain_program", default=False)


def stated_program(program: jcore.Jaxpr) -> Hashable:
    """A program's portable parameter key. Stop as soon as local identity is required,
    including inside a nested body. Never cache an incomplete digest."""
    with _records.scoped(_PLAIN_PROGRAM, value=True):
        key = plain_key(program)
    if key is None:
        # A full digest already in the cache, or a captured value outside the body.
        raise Unstated("a program with a local dependency")
    return key


_SIZED: contextvars.ContextVar[bool] = contextvars.ContextVar("sized", default=True)
"""Whether a structural key (`parameter_key`, `jaxpr_digest`) states a mesh's axes' sizes and devices; not
within `unsized`."""


_PLACED: contextvars.ContextVar[bool] = contextvars.ContextVar("placed", default=True)
"""Whether a structural key states an abstract value's placement and manual axes; not within `unplaced`."""


_UNSIZED_DIGESTS: contextvars.ContextVar[dict[jcore.Jaxpr, tuple[str, tuple[Hashable, ...]]] | None] = (
    contextvars.ContextVar("unsized_digests", default=None))
"""The programs' digests within one `unsized` block, each program's once (a body two equations share)."""


def keys_are_sized() -> bool:
    """Whether a structural key states numerical mesh sizes in the current scope."""
    return _SIZED.get()


@contextlib.contextmanager
def unsized() -> Iterator[None]:
    """Within the block, a structural key (`parameter_key`, `jaxpr_digest`, every program they reach) states a
    mesh by its axes' names and types alone, no axis's size and no device: what a derivation reads of its
    placement (`unplaced_equation`, a tangent sum's add: whether an axis is explicit or manual), so a stored
    derivation's key (`dew.algebra.stored.key`) is one on a mesh of one device and of eight, beside how its
    region interns its parameters (`dew.algebra.stored._interned`). Each program's digest once within it."""
    with _records.scoped(_SIZED, value=False), _records.scoped(_UNSIZED_DIGESTS, {}):
        yield


@contextlib.contextmanager
def unplaced() -> Iterator[None]:
    """Within the block, a structural key states an abstract value by its shape, dtype, weak type, memory
    space and layout, neither its placement nor its manual axes, an equation's context without the mesh it
    was traced under (`context_key`), nor any mesh's sizes (`unsized`, whose digests the block keeps apart):
    what a kernel's body reads of its values, run on each device whatever mesh its values' types name (a
    Pallas body, `kept_lowerings.hooked_program`: a lowering worker typing a carried literal under no mesh
    named its kernel apart from its parent's, which typed it under its manual one)."""
    with unsized(), _records.scoped(_PLACED, value=False):
        yield


def _parameter_key(value, seen: set[int] | None) -> Hashable:
    kind = type(value)
    if value is None or kind in (bool, str, int):
        return kind.__name__, value
    if kind is float:
        return "float", value.hex()
    if kind is ShapedArray:
        return _abstract_key(value, _SIZED.get(), _PLACED.get())
    if kind in (tuple, list):
        if (scalars := _scalars_key(value, kind)) is not None:
            return scalars
        active = set() if seen is None else seen
        return _cycle_guard(value, kind, active, reject_device=False, build=lambda: (
            "sequence", _named(kind), tuple(_parameter_key(part, active) for part in value)))
    if isinstance(value, jcore.Jaxpr):
        digest, opaques = jaxpr_digest(value)
        held = ("object", "subkey", _SubKey(digest, opaques)) if opaques else ()
        consts = tuple(_captured_const_key(const) for const in value.consts) if value.consts else ()
        return "jaxpr", digest, held, consts
    return _parameter_key_other(value, kind, set() if seen is None else seen)


class Unstated(Exception):
    """A program or function with a dependency its statement cannot represent."""


class StatedFunctions(abc.ABC):
    """A primitive object's class stating the functions it holds by every binding of each (a linear map's,
    `generation.linear_map`): its code and every value it reads, equal in every process that holds one
    computing alike, as a key of the object reads it (`parameter_key`). Its class states them, so a
    derivation's code reads no statement's (`dew._code`'s closure of `dew.algebra.derive`)."""

    @staticmethod
    @abc.abstractmethod
    def stated(function: Callable, at: str) -> str:
        """`function`'s statement (`at` naming where it is held); raises `Unstated` where none holds it."""


def _stated_function(value: HiPrim, function: types.FunctionType, at: str) -> Hashable:
    """A function a primitive object holds, as its class states it (`StatedFunctions`); by its identity
    where its class states none or no statement holds it, which keeps a key holding it this process's own."""
    if not isinstance(value, StatedFunctions):
        return "object", _named(type(function)), _Identity(function)
    try:
        return "stated function", value.stated(function, at)
    except Unstated:
        return "object", _named(type(function)), _Identity(function)


def _array_key(value, kind: type) -> Hashable:
    """Cross-process array digest (`parameter_key`), never transferring non-addressable global shards."""
    if isinstance(value, jax.Array) and not value.is_fully_addressable:
        return "object", _named(kind), _Identity(value)
    _, array = held_bits(value)
    return ("array", str(value.dtype), array.shape, str(array.dtype),
            hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest())


def _parameter_key_other(value, kind: type, seen: set[int]) -> Hashable:
    """`parameter_key` fallback for NumPy scalars/arrays, enums, layouts, shardings, dataclasses, mappings,
    and opaque objects."""
    if isinstance(value, (bool, str)):
        return kind.__name__, value
    if isinstance(value, (int, np.integer)):
        return "int", int(value)
    if isinstance(value, (float, np.floating)):
        return "float", float(value).hex()
    if isinstance(value, complex):
        return "complex", value.real.hex(), value.imag.hex()
    if isinstance(value, np.dtype):
        return "dtype", value.name
    if isinstance(value, enum.Enum):
        return "enum", _named(kind), value.name
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        # Its bytes are its objects' addresses.
        return "object", _named(kind), _Identity(value)
    if isinstance(value, (np.ndarray, jax.Array)) and not isinstance(value, jax_core.Tracer):
        return _array_key(value, kind)
    if isinstance(value, ShapedArray):
        return _abstract_key(value, _SIZED.get(), _PLACED.get())
    if value is Layout.AUTO:
        return "layout", "auto"
    if isinstance(value, Layout):
        return ("layout", _parameter_key(value.major_to_minor, seen), _parameter_key(value.tiling, seen),
                value.sub_byte_element_size_in_bits)
    if isinstance(value, jax.sharding.Mesh):
        devices = () if value.empty or not _SIZED.get() else value.device_ids
        return ("mesh", _parameter_key(devices, seen), _parameter_key(value.axis_names, seen),
                _parameter_key(value.axis_types, seen))
    if isinstance(value, jax.sharding.AbstractMesh):
        sized = _SIZED.get()
        return ("abstract mesh", _parameter_key(value.axis_sizes if sized else None, seen),
                _parameter_key(value.axis_names, seen), _parameter_key(value.axis_types, seen),
                _parameter_key(value.abstract_device if sized else None, seen))
    if isinstance(value, jax.sharding.NamedSharding):
        _, arguments = value.__reduce__()
        return "named sharding", _parameter_key(arguments, seen)
    if isinstance(value, jax.sharding.PartitionSpec):
        # Its partitions as it states them: unpacking a spec with unreduced or reduced axes is refused.
        return ("partitions", _parameter_key(value.partitions, seen), _parameter_key(value.unreduced, seen),
                _parameter_key(value.reduced, seen), _parameter_key(value.unreduced_kind, seen))
    if (handle := _rime_facts.target_handle_of(value)) is not None:
        return "rime", _named(kind), handle.semantic_key()
    if isinstance(value, _rime_facts.VALUE_TYPES):
        _, arguments = value.__reduce__()
        return "rime", _named(kind), _parameter_key(arguments, seen)
    if isinstance(value, HiPrim):
        # A JAX primitive object of its class's (a linear map's, `generation.linear_map`): its class, the
        # types it reads and makes and its parameters, all its program reads; each function among them by
        # every binding of it (`_stated_function`), which its lowering and transposition trace.
        params = {name: _stated_function(value, part, f"a {_named(kind)}'s {name}")
                  if isinstance(part, types.FunctionType) else part for name, part in value.params.items()}
        return "hi primitive", _named(kind), _parameter_key((value.in_avals, value.out_aval, params), seen)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _dataclass_param_key(value, kind, seen, lambda part: _parameter_key(part, seen))
    if (boxed := _container_param_key(value, kind, lambda part, _: _parameter_key(part, seen), seen,
                                      reject_device=False)) is not None:
        return boxed
    if isinstance(value, types.FunctionType):
        return "function", value.__module__, value.__qualname__
    try:
        hash(value)
    except TypeError:
        return "object", _named(kind), _Identity(value)
    return "object", _named(kind), value


class _SubKey:
    """DAG-memoized structural key for a `jcore.Jaxpr` with O(1) hash and O(V) equality."""

    __slots__ = ("_hash", "digest", "opaques")

    def __init__(self, digest: str, opaques: tuple[Hashable, ...]) -> None:
        self.digest, self.opaques, self._hash = digest, opaques, hash((digest, opaques))

    def __repr__(self) -> str:
        return f"_SubKey({self.digest!r})"

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other) -> bool:
        return (self is other or (isinstance(other, _SubKey) and self._hash == other._hash
                                  and self.digest == other.digest and _subkeys_equal(self, other)))


def _subkey_child(entry) -> _SubKey | None:
    if (isinstance(entry, tuple) and len(entry) == 3 and entry[0] == "object"
            and entry[1] == "subkey" and isinstance(entry[2], _SubKey)):
        return entry[2]
    return None


def _subkeys_equal(left: _SubKey, right: _SubKey) -> bool:
    """Iterative pair-memoized equality of two `_SubKey` DAGs, O(V) even across distinct copies."""
    seen: set[tuple[int, int]] = set()
    stack: list[tuple[_SubKey, _SubKey]] = [(left, right)]
    while stack:
        first, second = stack.pop()
        if first is second:
            continue
        pair = (id(first), id(second))
        if pair in seen:
            continue
        seen.add(pair)
        if (first._hash != second._hash or first.digest != second.digest
                or len(first.opaques) != len(second.opaques)):
            return False
        for lhs, rhs in zip(first.opaques, second.opaques, strict=True):
            if lhs is rhs:
                continue
            lhs_child, rhs_child = _subkey_child(lhs), _subkey_child(rhs)
            if lhs_child is not None and rhs_child is not None:
                stack.append((lhs_child, rhs_child))
            elif lhs != rhs:
                return False
    return True


_JAXPR_DIGESTS: weakref.WeakKeyDictionary[jcore.Jaxpr, tuple[str, tuple[Hashable, ...]]] = (
    weakref.WeakKeyDictionary())


_IN_PROCESS_DIGESTS: weakref.WeakKeyDictionary[jcore.Jaxpr, _SubKey] = weakref.WeakKeyDictionary()


_BODY_KEYS: weakref.WeakKeyDictionary[jcore.Jaxpr, _SubKey | None] = weakref.WeakKeyDictionary()


_PROVENANCE_KEYS: weakref.WeakKeyDictionary[jcore.Jaxpr, str] = weakref.WeakKeyDictionary()


class _Unshareable(Exception):
    """Raised internally by `_body_key_of` when a body holds nested consts, cycles, or device arrays."""


def _captured_const_key(const) -> Hashable:
    """Exact in-process key for a closed Jaxpr's captured constant: live values (`Tracer`, `jax.Array`)
    compare by object identity without reading device buffers; host values compare by shape, dtype, and
    raw bytes (row 18801)."""
    if isinstance(const, (jax_core.Tracer, jax.Array)):
        return "object", _named(type(const)), _Identity(const)
    array = np.ascontiguousarray(np.asarray(const))
    return "const", array.shape, array.dtype, array.tobytes()


def extended_dtype(dtype) -> Hashable | None:
    if isinstance(dtype, (str, np.dtype)):
        return None
    return ("object", "extended_dtype", dtype) if jnp.issubdtype(dtype, jax.dtypes.extended) else None


def _owned(jaxpr: jcore.Jaxpr) -> tuple[jcore.Jaxpr, jcore.Jaxpr | None]:
    """`jaxpr`'s structure as its digests read it (its open program) and the object caches hold it by
    (`jaxpr`); none within `unsized` or `unplaced`, whose keys read less."""
    return jaxpr.jaxpr, jaxpr if _SIZED.get() and _PLACED.get() else None


def _in_process_digest(jaxpr: jcore.Jaxpr) -> _SubKey:
    inner, held = _owned(jaxpr)
    if held is None:
        return _SubKey(*_body_digest(inner, in_process=True, reject_device=False))
    # A body's whole-body key reading every parameter is this digest; not the reverse (device buffers).
    if (cached := _BODY_KEYS.get(held) or _IN_PROCESS_DIGESTS.get(held)) is None:
        digest = _body_digest(inner, in_process=True, reject_device=False)
        cached = _IN_PROCESS_DIGESTS[held] = _SubKey(*digest)
    return cached


def _body_key_of(jaxpr: jcore.Jaxpr) -> _SubKey | None:
    """A body's whole-body reuse key: its structure (`_body_digest`) and each constant it holds by value
    where it lies on the host (`TypedNdArray`); None where one lies on a device, a nested const, a cycle or a
    traced value (`_Unshareable`)."""
    if any(isinstance(const, jax.Array) for const in jaxpr.consts):
        return None
    inner, held = _owned(jaxpr)
    if held is not None and held in _BODY_KEYS:
        made = _BODY_KEYS[held]
    else:
        try:
            made = _SubKey(*_body_digest(inner, in_process=True, reject_device=True))
        except _Unshareable:
            made = None
        if held is not None:
            _BODY_KEYS[held] = made
    if made is None or not jaxpr.consts:
        return made
    constants = tuple(parameter_key(const) for const in jaxpr.consts)
    return _SubKey(hashlib.blake2b(repr((made.digest, constants)).encode()).hexdigest(), made.opaques)


def _dataclass_param_key(value, kind: type, seen: set[int], recurse: Callable[..., Hashable], *,
                         opaques: list[Hashable] | None = None, reject_device: bool = False,
                         in_process: bool = False) -> Hashable:
    """A dataclass's structural key: its class (by name, or itself `in_process`) and each field's key
    (`recurse`), a field left unset (`init=False`, never assigned) keyed as such; cycle-safe. In process,
    by the equality it states where it writes its own (`_compared_as_stated`); by identity where it compares
    by identity or holds an attribute no field states; refused there under `reject_device`."""
    if in_process and _compared_as_stated(kind, value):
        return _opaque_parameter(_named(kind), value, opaques)
    fields = dataclasses.fields(value)
    identified = kind.__eq__ is object.__eq__
    if in_process and not identified:
        names = {field.name for field in fields}
        inst = value.__dict__ if any("__dict__" in cls.__dict__ for cls in kind.__mro__) else None
        identified = (inst is not None and not set(inst).issubset(names)) or any(
            not set((s,) if isinstance(s, str) else s).issubset(names | {"__dict__", "__weakref__"})
            for cls in kind.__mro__ if (s := cls.__dict__.get("__slots__")) is not None)
    if identified:
        if reject_device:
            raise _Unshareable
        return _opaque_parameter(_named(kind), _Identity(value), opaques)
    return _cycle_guard(value, kind, seen, reject_device=reject_device, opaques=opaques, build=lambda: (
        "record", _opaque_parameter("class", kind, opaques) if in_process else _named(kind),
        tuple((f.name, recurse(getattr(value, f.name)) if hasattr(value, f.name) else (f.name, "unset"))
              for f in fields)))


def _compared_as_stated(kind: type, value) -> bool:
    """Whether a dataclass `value` compares by an equality its class writes itself (`eq=False`, its own
    `__eq__`, hashing; a span's kind, `derivative_kinds.Protected.key`, held on it once read)."""
    if kind.__dataclass_params__.eq or kind.__eq__ is object.__eq__:
        return False
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _in_process_param_key(value, opaques: list[Hashable] | None, *, reject_device: bool,
                          seen: set[int] | None = None) -> Hashable:
    """In-process structural key retaining executable identities and never copying device buffers. In an
    ordered tree the opaque entries take their slots as the key is built, not in a second walk of it."""
    kind = type(value)
    if value is None or kind in (bool, str, int):
        return kind.__name__, value
    if kind is float:
        return "float", value.hex()
    if isinstance(value, ShapedArray):
        key = _abstract_key(value), extended_dtype(value.dtype)
        return key if opaques is None else _collect_opaque(key, opaques)
    if isinstance(value, jcore.Jaxpr):
        if reject_device:
            if (child := _body_key_of(value)) is None:
                raise _Unshareable
            return "jaxpr", child.digest, _opaque_parameter("subkey", child, opaques), ()
        child = _in_process_digest(value)
        reference = _opaque_parameter("subkey", child, opaques)
        consts = tuple(_captured_const_key(c) for c in value.consts) if value.consts else ()
        if consts and opaques is not None:
            consts = tuple(_collect_opaque(c, opaques) for c in consts)
        return "jaxpr", child.digest, reference, consts
    if isinstance(value, jax.Array) and not isinstance(value, jax_core.Tracer):
        if reject_device:
            raise _Unshareable
        return _opaque_parameter(_named(kind), _Identity(value), opaques)
    if reject_device and isinstance(value, jax_core.Tracer):
        # A traced value (a closure's cell over a trace's own) is its trace's alone.
        raise _Unshareable
    if isinstance(value, types.BuiltinFunctionType):
        return _opaque_parameter(_named(kind), value, opaques)
    active = set() if seen is None else seen
    if isinstance(value, types.FunctionType):
        # Whole-body reuse keys a closure by what it computes; every other key by its identity.
        return (_function_key(value, opaques, active) if reject_device
                else _opaque_parameter(_named(kind), value, opaques))
    if isinstance(value, HiPrim):  # Its class, the types it reads and makes and its parameters: all it reads.
        return ("hi primitive", _opaque_parameter("class", kind, opaques), *(
            _in_process_param_key(part, opaques, reject_device=reject_device, seen=active)
            for part in (value.in_avals, value.out_aval, value.params)))
    if (handle := _rime_facts.target_handle_of(value)) is not None:
        return "rime", _named(kind), handle
    if isinstance(value, _rime_facts.VALUE_TYPES):
        return "rime", _named(kind), value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _dataclass_param_key(
            value, kind, active,
            lambda part: _in_process_param_key(part, opaques, reject_device=reject_device, seen=active),
            opaques=opaques, reject_device=reject_device, in_process=True)
    if (boxed := _container_param_key(
            value, kind, lambda part, slots: _in_process_param_key(part, slots, reject_device=reject_device,
                                                                  seen=active),
            active, reject_device=reject_device, opaques=opaques)) is not None:
        return boxed
    if callable(value) and not isinstance(value, (type, np.dtype, jax.sharding.Mesh, enum.Enum)):
        if reject_device:
            raise _Unshareable
        if kind.__eq__ is object.__eq__:
            return _opaque_parameter(_named(kind), _Identity(value), opaques)
        try:
            hash(value)
        except TypeError:
            return _opaque_parameter(_named(kind), _Identity(value), opaques)
        return _opaque_parameter(_named(kind), value, opaques)
    key = _parameter_key_other(value, kind, active)
    return key if opaques is None else _collect_opaque(key, opaques)


def _function_key(value: types.FunctionType, opaques: list[Hashable] | None, seen: set[int]) -> Hashable:
    """A Python function's whole-body reuse key (`_body_key_of`'s): its code and each value it closes over and
    defaults to (a closure a call makes afresh at each trace, `norm_swiglu._Stored`'s, keys alike where it
    holds alike); by its identity where a value refuses it (a traced value, a device array, a cycle, a cell
    not yet bound: ValueError). Its module's globals are not read."""
    slots = len(opaques or ())
    try:
        cells = tuple(cell.cell_contents for cell in value.__closure__ or ())
    except ValueError:
        return _opaque_parameter(_named(type(value)), value, opaques)
    try:
        return _cycle_guard(value, type(value), seen, reject_device=True, opaques=opaques, build=lambda: (
            "function", _opaque_parameter("code", value.__code__, opaques), *(
                _in_process_param_key(part, opaques, reject_device=True, seen=seen)
                for part in (cells, value.__defaults__, value.__kwdefaults__))))
    except _Unshareable:
        if opaques is not None:
            del opaques[slots:]
        return _opaque_parameter(_named(type(value)), value, opaques)


def _opaque_parameter(name: str, value: Hashable, opaques: list[Hashable] | None) -> Hashable:
    key = ("object", name, value)
    return key if opaques is None else _object_ref(key, opaques)


def _object_ref(key: tuple, opaques: list[Hashable]) -> Hashable:
    slot = len(opaques)
    opaques.append(key)
    return "object_ref", key[1], slot


def _collect_opaque(key, opaques: list[Hashable]) -> Hashable:
    """Hoist any `("object", cls, held)` entries out of `key` into `opaques`, replacing each with a
    deterministic positional reference so the remaining key hashes cross-process without object addresses."""
    if not isinstance(key, tuple):
        return key
    if len(key) == 3 and key[0] == "object":
        return _object_ref(key, opaques)
    # Most subkeys are plain. Retain their tuples; only copy a path with a hoisted entry.
    rebuilt = None
    for index, part in enumerate(key):
        if isinstance(part, tuple) and (resolved := _collect_opaque(part, opaques)) is not part:
            if rebuilt is None:
                rebuilt = list(key)
            rebuilt[index] = resolved
    return key if rebuilt is None else tuple(rebuilt)


def _digest_parameters(equation: jcore.JaxprEqn, opaques: list[Hashable],
                       in_process: bool, reject_device: bool) -> Hashable:
    params = equation.params
    if not in_process:
        return _collect_opaque(parameters_key(equation.primitive, params)[1], opaques)
    parameters_by_name = params.items()
    ordered = sorted(parameters_by_name) if len(params) > 1 else parameters_by_name
    return tuple((name, _in_process_param_key(part, opaques, reject_device=reject_device))
                 for name, part in ordered)


_BLOCK = 1 << 16
"""The bytes of a digest's stream held before they are fed to its hasher (`_Stream`)."""


_PIECE = 2047
"""The most bytes a digest's hasher is fed at once (`_Stream`): CPython's hasher releases the GIL for an
update of 2 KiB or more (`HASHLIB_GIL_MINSIZE`), and from then on for every update of it however small."""


class _Stream:
    """A digest's byte stream (`_body_digest`, `provenance_key`, `opaque`'s), held and fed to its hasher a
    block at a time, in pieces under the size its hasher releases the GIL for (`_PIECE`): a thread that
    releases the GIL waits to take it again behind the process's other threads (a compile's certifications,
    a GIL switch interval each), so a body digested a part at a time, each part's update releasing it, waited
    at every part, and a stream fed whole once at every digest."""

    __slots__ = ("_hasher", "_held")

    def __init__(self):
        self._hasher, self._held = hashlib.blake2b(digest_size=20), bytearray()

    def feed(self, spelled: bytes) -> None:
        held = self._held
        held += spelled
        if len(held) >= _BLOCK:
            self._fed()

    def _fed(self) -> None:
        update = self._hasher.update
        with memoryview(self._held) as held:
            for start in range(0, len(held), _PIECE):
                update(held[start:start + _PIECE])
        self._held.clear()

    def hexdigest(self) -> str:
        self._fed()
        return self._hasher.hexdigest()


def _spelled(part: Hashable) -> bytes:
    """A part of a digest's stream as the stream holds it: its `repr`, encoded."""
    return repr(part).encode()


def _tupled(parts: Sequence[bytes]) -> bytes:
    """`_spelled` of a tuple whose items are spelled `parts`: `repr`'s form of a tuple, composed of its items'
    spellings, so an item repeating through a body is spelled once."""
    return b"(" + parts[0] + b",)" if len(parts) == 1 else b"(" + b", ".join(parts) + b")"


def _body_aval_key(emit: Callable[[Hashable], None], opaques: list[Hashable], *,
                   in_process: bool) -> Callable[[jax_core.AbstractValue], bytes]:
    """Each abstract value's key in this exact body, spelled (`_spelled`): a plain one's as the process
    spelled it (`_abstract_spelled`) and, in process, numbered by its descriptor; one with opaque parts keyed
    once a body and spelled at each use, as its parts take fresh slots."""
    # A body's binders hold its avals live.
    spellings: dict[int, bytes] = {}
    keys: dict[int, Hashable] = {}

    def keyed(given) -> Hashable:
        if (key := keys.get(id(given))) is None:
            key = keys[id(given)] = parameter_key(given)
        return key

    if not in_process:
        def portable_key(given) -> bytes:
            if (ready := spellings.get(id(given))) is not None:
                return ready
            # Its key `parameter_key`'s, `_abstract_key` at the scope's sizing.
            plain = (_abstract_spelled(given, sized=_SIZED.get(), placed=_PLACED.get())
                     if isinstance(given, ShapedArray) else None)
            if plain is not None:
                spellings[id(given)] = plain
                return plain
            return _spelled(_collect_opaque(keyed(given), opaques))

        return portable_key

    descriptors: dict[bytes, bytes] = {}

    def descriptor(encoded: bytes) -> bytes:
        # Ordinals follow the exact encoding, not equality of an arbitrary parameter.
        ordinal = descriptors.get(encoded)
        if ordinal is None:
            ordinal = descriptors[encoded] = b"%d" % len(descriptors)
            emit(("abstract_descriptor", encoded))
        return ordinal

    def aval_key(given) -> bytes:
        if not isinstance(given, ShapedArray):
            return _spelled(_collect_opaque(keyed(given), opaques))
        if (ready := spellings.get(id(given))) is not None:
            return ready
        extended = extended_dtype(given.dtype)
        if extended is None and (plain := _abstract_spelled(given, sized=True)) is not None:
            # `_spelled((_abstract_key(given), None))`.
            encoded = b"(%b, None)" % plain
        else:
            before = len(opaques)
            key = _collect_opaque((_abstract_key(given), extended), opaques)
            if len(opaques) != before:
                return _spelled(key)
            encoded = _spelled(key)
        spellings[id(given)] = ordinal = descriptor(encoded)
        return ordinal

    return aval_key


def _body_digest(jaxpr: jcore.Jaxpr, *, in_process: bool = True,
                 reject_device: bool = False) -> tuple[str, tuple[Hashable, ...]]:
    """Compute `(blake2b_hex, opaques)` for `jaxpr`. With `in_process=True`, executable callables,
    primitive objects, and extended dtypes stay by exact identity in `opaques`; with `reject_device=True`,
    any `jax.Array` literal/parameter or nested `consts` raises `_Unshareable` without touching device
    buffers.

    The digest is of one stream (`_Stream`): each part spelled (`_spelled`) with a NUL after it, a literal's
    bytes after its part, and each variable read by its binder's. An equation's part is spelled of its items'
    spellings (`_tupled`), each of its primitive, context and plain abstract values spelled once a body."""
    plain = not in_process and _PLAIN_PROGRAM.get()
    stream = _Stream()
    feed = stream.feed
    opaques: list[Hashable] = []
    contexts: dict[int, bytes] = {}
    primitives: dict[int, bytes] = {}
    binders: dict[jcore.Var, bytes] = {}

    def feed_part(part: Hashable) -> None:
        feed(_spelled(part) + b"\0")

    aval_key = _body_aval_key(feed_part, opaques, in_process=in_process)

    def bind(variables: Sequence[jcore.Var]) -> None:
        # Encode each ordinal once. Preserve both the in-process tag and persistent textual format.
        for var in variables:
            at = len(binders)
            binders[var] = ((at << 8) | 1).to_bytes(9, "little") if in_process else b"('var', %d)\0" % at

    def feed_atom(atom) -> None:
        if isinstance(atom, jcore.Literal):
            if isinstance(atom.val, jax.Array) and not isinstance(atom.val, jax_core.Tracer):
                if reject_device:
                    raise _Unshareable
                held = _collect_opaque(("object", "jax.Array", _Identity(atom.val)), opaques)
                feed(b"('lit_device', %b, %b)\0" % (_spelled(held), aval_key(atom.aval)))
                return
            dtype, value = held_bits(atom.val)
            raw = value.tobytes()
            ext = _collect_opaque(extended_dtype(dtype), opaques) if in_process else None
            feed(b"('lit', %b, %b, %b, %d, %b)\0%b\0" % (_spelled(str(dtype)), _spelled(ext),
                                                         _spelled(value.shape), len(raw), aval_key(atom.aval),
                                                         raw))
        else:
            feed(binders[atom])

    def var_key(var: jcore.Var) -> bytes:
        return b"(%b, %b)" % (b"True" if isinstance(var, jcore.DropVar) else b"False", aval_key(var.aval))

    def effects_key(effects) -> bytes:
        # An effect on an input (a ref's read, write or accumulation, `JaxprInputEffect`) names the input's
        # variable, which is each trace's own: keyed by that variable's place in the body (`bind`), so like
        # bodies key alike. The others by their keys, in the order of their spellings (`_ordered`).
        on_inputs, others = [], []
        for effect in effects:
            place = binders.get(effect.input) if isinstance(effect, jax_effects.JaxprInputEffect) else None
            if place is None:
                others.append(parameter_key(effect))
            else:
                on_inputs.append(b"(%b, %b)" % (_spelled(_named(type(effect))), place))
        rest = _spelled(_collect_opaque(_ordered(others), opaques)) if others else b"()"
        return b"(%b, %b)" % (_tupled(sorted(on_inputs)) if on_inputs else b"()", rest)

    feed(b"('constvars', %b)\0" % _tupled([var_key(var) for var in jaxpr.constvars]))
    feed(b"('invars', %b)\0" % _tupled([var_key(var) for var in jaxpr.invars]))
    bind(jaxpr.constvars)
    bind(jaxpr.invars)
    feed(b"('eqns', %d)\0" % len(jaxpr.eqns))
    for equation in jaxpr.eqns:
        ctx = equation.ctx
        if (context := contexts.get(id(ctx))) is None:
            if in_process:
                # JAX interns `JaxprEqnContext` by all fields (`no_collectives` and `cur_abstract_mesh`
                # included), so keying the interned object preserves every equation-local policy in O(1).
                ctx_key = _collect_opaque(("object", "eqn_ctx", ctx), opaques)
            else:
                ctx_key = _collect_opaque(parameter_key(context_key(ctx)), opaques)
            context = contexts[id(ctx)] = _spelled(ctx_key)
        params = (_spelled(_digest_parameters(equation, opaques, in_process, reject_device))
                  if equation.params else b"()")
        effects = effects_key(equation.effects) if equation.effects else b"()"
        # Stop inside the first nested body that needs a process-local object. Finishing
        # the enclosing scans and custom derivatives cannot make that object portable.
        if plain and opaques:
            raise Unstated("a program with a local dependency")
        primitive = equation.primitive
        if (called := primitives.get(id(primitive))) is None:
            # Like interned equation contexts, the primitive object is held by every equation.
            called = primitives[id(primitive)] = _spelled(
                _collect_opaque(("object", "primitive", primitive), opaques) if in_process
                else (_named(type(primitive)), primitive.name))
        feed(b"(%b, %b, %b, %b, %d, %b)\0" % (called, params, context, effects, len(equation.invars),
                                               _tupled([var_key(var) for var in equation.outvars])))
        for atom in equation.invars:
            feed_atom(atom)
        bind(equation.outvars)
    feed(b"('outvars', %d)\0" % len(jaxpr.outvars))
    for atom in jaxpr.outvars:
        feed_atom(atom)
    feed(b"('effects', %b)\0" % (effects_key(jaxpr.effects) if jaxpr.effects else b"()"))
    return stream.hexdigest(), tuple(opaques)


def jaxpr_digest(jaxpr: jcore.Jaxpr, *, in_process: bool = False) -> tuple[str, tuple[Hashable, ...]]:
    """Structural `(hex_digest, opaques)` of `jaxpr` (constvars/invars avals, equations, parameters,
    contexts, literals, outvars, and effects; excluding `jaxpr.consts` values). Plain data when `in_process`
    is False and `opaques` is empty; with `in_process=True` returns a DAG-memoized `_SubKey` preserving exact
    primitive, callable, equation-context, and extended-dtype identities without touching device buffers."""
    if in_process:
        sub = _in_process_digest(jaxpr)
        return sub.digest, (sub,)
    inner = jaxpr.jaxpr
    # Each cache holds the body by its own object: its open program JAX makes anew at each read.
    if (unsized_digests := _UNSIZED_DIGESTS.get()) is not None and not _SIZED.get():
        # Its meshes by their axes' names and types (`unsized`): kept apart from the sized digests, each
        # program's once within the block (a body two equations share).
        if (cached := unsized_digests.get(jaxpr)) is None:
            cached = unsized_digests[jaxpr] = _body_digest(inner, in_process=False, reject_device=False)
        return cached
    if (cached := _JAXPR_DIGESTS.get(jaxpr)) is not None:
        return cached
    digest = _JAXPR_DIGESTS[jaxpr] = _body_digest(inner, in_process=False, reject_device=False)
    return digest


def same_closed_program(first: jcore.Jaxpr, other: jcore.Jaxpr) -> bool:
    """Whether two closed Jaxprs compute one program in this process: identical DAG-memoized in-process
    structure (including nested captures via `_captured_const_key`) and matching root constants."""
    if jaxpr_digest(first, in_process=True) != jaxpr_digest(other, in_process=True):
        return False
    if len(first.consts) != len(other.consts):
        return False
    return all(_captured_const_key(mine) == _captured_const_key(theirs)
               for mine, theirs in zip(first.consts, other.consts, strict=True))


def _walk_sub_provenance(value, out: list[str], seen: set[int]) -> None:
    """Collect recursive provenance digests for any nested `jcore.Jaxpr` inside equation parameters."""
    if isinstance(value, jcore.Jaxpr):
        out.append(provenance_key(value))
    elif isinstance(value, (tuple, list, Mapping)):
        parts = value if not isinstance(value, Mapping) else (
            part for _, part in sorted(value.items(), key=lambda entry: repr(entry[0])))
        for part in parts:
            _walk_sub_provenance(part, out, seen)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type) and id(value) not in seen:
        seen.add(id(value))
        try:
            for field in dataclasses.fields(value):
                _walk_sub_provenance(getattr(value, field.name), out, seen)
        finally:
            seen.discard(id(value))


def provenance_key(closed: jcore.Jaxpr) -> str:
    """DAG-memoized digest of `closed`'s root/nested `debug_info` and every equation's `source_info`
    (`name_stack` and raw traceback frames), used by `program._STRUCTURAL_CLOSED` so a modified body is never
    substituted across differing equation or nested-body provenance (row 13020)."""
    inner = closed.jaxpr
    # Held by the body's own object: its open program JAX makes anew at each read.
    if (cached := _PROVENANCE_KEYS.get(closed)) is not None:
        return cached
    stream = _Stream()

    def feed(part) -> None:
        stream.feed(_spelled(part) + b"\0")

    di = inner.debug_info
    if di is None:
        feed(("debug_info", None))
    else:
        result_paths = (di.result_paths if isinstance(di.result_paths, (type(None), tuple))
                        else repr(di.result_paths))
        feed(("debug_info", di.traced_for, di.func_src_info, di.arg_names, result_paths))
    source_encodings: dict[tuple[int, int], bytes] = {}
    for equation in inner.eqns:
        si = equation.source_info
        tb, names = si.traceback, si.name_stack.stack
        # The equations keep both inputs live; the same traceback can have different name stacks.
        source = id(tb), id(names)
        if (encoded := source_encodings.get(source)) is None:
            frames = None
            if tb is not None:
                codes, lastis = tb.raw_frames()
                frames = tuple((code.co_filename, code.co_qualname, code.co_firstlineno, lasti)
                               for code, lasti in zip(codes, lastis, strict=True))
            encoded = source_encodings[source] = _spelled(("eqn", names, frames)) + b"\0"
        stream.feed(encoded)
        if equation.params:
            nested: list[str] = []
            _walk_sub_provenance(equation.params, nested, set())
            if nested:
                feed(("nested", tuple(nested)))
    digest = stream.hexdigest()
    _PROVENANCE_KEYS[closed] = digest
    return digest


class _Identity:
    """An unhashable parameter as a key: equal to a key of the same object alone, the object held."""

    __slots__ = ("held",)

    def __init__(self, held):
        self.held = held

    def __hash__(self) -> int:
        return id(self.held)

    def __eq__(self, other) -> bool:
        return isinstance(other, _Identity) and other.held is self.held


class _Resolving(NamedTuple):
    """What one outermost resolving call (`opaque`) and the calls its `resolve` makes have resolved, each
    held beside the object whose identity names it, so no other object takes that identity while the call
    lasts: each nested program's resolved opaques' digest, by the identity of its opaques (the tuple
    `jaxpr_digest` holds for its body, which every key of that body shares) and the resolver (`bodies`); each
    opaque value's resolved part, spelled (`_spelled`), by its name, the identity of its value and the
    resolver (`parts`: a kernel's bodies hold one abstract ref at many parts)."""

    bodies: dict[tuple[int, Callable], tuple[tuple, str]]
    parts: dict[tuple[str, int, Callable], tuple[object, bytes]]


_RESOLVED: contextvars.ContextVar[_Resolving | None] = contextvars.ContextVar("resolved", default=None)
"""What the outermost resolving call running has resolved (`_Resolving`); None outside one."""


def opaque(key, *, resolve: Callable[..., Hashable] | None = None) -> Hashable:
    """Replace identity-only parameters with their type names for a portable description.
    A consumer with a narrower vocabulary can also supply their values by `resolve`, including
    those of nested programs. It must decline values it cannot identify. A nested program
    (`_SubKey`, one a DAG shares among the equations calling it) is resolved once a call and stands as
    its structural digest beside the digest of its resolved opaques: written out at every call of it, a
    kernel body's nested calls grew its description exponentially in their depth. The resolved digest is
    held by the opaques' identity, never by `_SubKey` equality, which is weaker than what `resolve` reads
    (a JAX abstract ref compares equal across kinds `resolve` tells apart); an opaque value is resolved once
    a call, by its identity, however many nested programs hold it."""
    if resolve is None:
        return _opaque(key, None, _Resolving({}, {}))
    if (held := _RESOLVED.get()) is not None:
        return _opaque(key, resolve, held)
    resolving = _Resolving({}, {})
    with _records.scoped(_RESOLVED, resolving):
        return _opaque(key, resolve, resolving)


def _opaque(key, resolve: Callable[..., Hashable] | None, resolving: _Resolving) -> Hashable:
    if isinstance(key, tuple) and len(key) == 3 and key[0] == "object":
        if resolve is None:
            return key[:2]
        value = key[2]
        if isinstance(value, _SubKey):
            named = (id(value.opaques), resolve)
            if (found := resolving.bodies.get(named)) is None:
                parts = _Stream()
                parts.feed(_tupled([_resolved_part(part, resolve, resolving) for part in value.opaques]))
                found = resolving.bodies[named] = (value.opaques, parts.hexdigest())
            return (*key[:2], value.digest, found[1])
        return (*key[:2], resolve(value.held if isinstance(value, _Identity) else value))
    if isinstance(key, tuple):
        return tuple(_opaque(part, resolve, resolving) for part in key)
    return key


def _resolved_part(part: Hashable, resolve: Callable[..., Hashable], resolving: _Resolving) -> bytes:
    """A nested program's opaque `part` resolved (`_opaque`), spelled (`_spelled`): an opaque value's once a
    resolving call (`_Resolving.parts`)."""
    if not (isinstance(part, tuple) and len(part) == 3 and part[0] == "object"
            and not isinstance(part[2], _SubKey)):
        return _spelled(_opaque(part, resolve, resolving))
    value = part[2].held if isinstance(part[2], _Identity) else part[2]
    named = (part[1], id(value), resolve)
    if (found := resolving.parts.get(named)) is None:
        found = resolving.parts[named] = value, _spelled((*part[:2], resolve(value)))
    return found[1]


def _named(kind: type) -> str:
    """A type's import path, which names it in every process."""
    return f"{kind.__module__}.{kind.__qualname__}"


def equation_configs(ctx: jax_core.JaxprEqnContext) -> Mapping[str, object]:
    """The configs an equation was traced under, by name: JAX's `JaxprEqnContext.configs` (from 0.12.1 its
    one record of them, its fields gone), in the order `config.jaxpr_eqn_ctx_names()` names them."""
    return dict(zip(jax_config.jaxpr_eqn_ctx_names(), ctx.configs, strict=True))


def context_key(ctx: jax_core.JaxprEqnContext) -> tuple:
    """An equation's context as plain data (`parameter_key`, a key across processes): its XLA metadata and
    each config it was traced under by name (`equation_configs`), a layout mode by its name, as an enum member
    is no data apart from its process; the mesh it was traced under none within `unplaced`."""
    placed = _PLACED.get()
    return ctx.xla_metadata, tuple((name, str(value) if name == "layout_tracing_mode" else value)
                                   for name, value in equation_configs(ctx).items()
                                   if placed or name != "abstract_mesh_context_manager")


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
