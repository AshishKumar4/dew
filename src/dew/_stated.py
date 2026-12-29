"""One statement of a user's code and the values it reads, as a canonical versioned digest equal in every
process that holds an equal value, iterated alike (`stated`): what a rung record's key holds of a model
(`dew.training.rungs`), a program's trees as its digest states them (`dew.nn.kernels.options.program_digest`)
and what holds a data step's own code (`dew.data.plan.StepIdentity`), which reads no training module.

The walk is Rime's (`rime.StatedWalk`): its stack, its interning of each object in its context, Python's own
scalars, containers and records, NumPy's arrays, and the graph's digest in O(V + E + B). This module owns the
Python reflection and policy boundary it asks of every other value (`_ask`): which code is stated with what
it reads (modules, MROs, closures, bytecode reads, generated fields, `known`/`installed`/`_Entry` contexts),
JAX's and Flax's values, and the refusals of a value with no form (`Unestablished`).
"""

from __future__ import annotations

import contextvars
import dataclasses
import dis
import functools
import inspect
import logging
import os
import sys
import types
import weakref
from collections import defaultdict
from collections.abc import Callable, Collection, Hashable, Mapping
from pathlib import Path
from typing import NamedTuple

import jax
import jax.extend
import numpy as np
import rime as _rime
from jax._src.named_sharding import UNSPECIFIED
from jax.core import Tracer
from jax.experimental.layout import Format, Layout
from jaxlib import xla_client
from jaxlib._jax import PjitFunction

from dew import _imported, _keys, _module_source, _sources
from dew._annotations import (
    NO_STEPS,
    UNTAKEN,
    Fields,
    Read,
    Receiver,
    Rows,
    Unattributed,
    annotation_reads,
    code_reads,
    fields_read,
    reads_receiver,
    stated_annotation,
)
from dew._records import JSON, scoped
from dew._rime import facts as _rime_facts

_RIME_VALUE_TYPES, _NK = _rime_facts.VALUE_TYPES, _rime.NODE_KINDS
_TUPLE_FIELD = type(_sources.GeneratedField.name)
"""The descriptor Python generates for a named tuple field."""


class Unestablished(ValueError):
    """A value with no stated form (`stated`): a program whose trees hold one is one a save leaves out,
    naming it (`dew.training.ahead.Keeping.refused`), and a handing compiles as without its file."""


def _coded(module: str | None, at: str) -> str:
    """`module`, the module a class or function at `at` is defined in, where its code is a file or a version
    states it: refused where it has none (a notebook's or a shell's `__main__`)."""
    name = module or ""
    while name:
        found = sys.modules.get(name)
        origin = getattr(getattr(found, "__spec__", None), "origin", None)
        if found is not None and (getattr(found, "__file__", None) is not None
                                  or origin in ("built-in", "frozen")):
            return module or ""
        name = name.rpartition(".")[0]
    raise Unestablished(f"{at}: defined in {module!r}, which has no source file")


class _Bare:
    """A Python class over `object` alone: the layout of an instance holding nothing past its `__dict__`."""


def _stateless(value) -> bool:
    """Whether `value` is an instance holding nothing of its own, computable by its type alone."""
    kind = type(value)
    if (kind.__module__ == "__main__" or kind.__dictoffset__ == 0 or kind.__itemsize__
            or kind.__basicsize__ != _Bare.__basicsize__):
        return False
    if any(name in vars(klass) for klass in kind.__mro__[:-1]
           for name in ("__getattr__", "__getattribute__", "__slots__")):
        return False
    flax_module = sys.modules.get("flax.linen.module")
    if (flax_module is not None and issubclass(kind, flax_module.Module)) or (
            dataclasses.is_dataclass(kind) and dataclasses.fields(kind)):
        return False
    return not object.__getattribute__(value, "__dict__")


def _named(value, at: str) -> tuple[str, str] | None:
    """`(module, qualname)` where `value`'s module holds it under its own name, else None."""
    module, name = getattr(value, "__module__", None), getattr(value, "__qualname__", None)
    if (not isinstance(module, str) or not isinstance(name, str) or module not in sys.modules
            or module == "__main__"):
        return None
    source = sys.modules[module]
    held = source
    for part in name.split("."):
        held = getattr(held, part, None)
    if held is value:
        return _coded(module, at), name
    if isinstance(value, type) and str(getattr(source, "__file__", "")).endswith(".py"):
        raise Unestablished(f"{at}: the class {module}.{name}, which its module holds under no name of its "
                            "own (made by a function)")
    return None


_CODES: weakref.WeakKeyDictionary[types.CodeType, str] = weakref.WeakKeyDictionary()


def _code(code: types.CodeType) -> str:
    """A function's code object digest (cached per immutable CodeType)."""
    if (digest := _CODES.get(code)) is not None:
        return digest
    constants = [_code(constant) if isinstance(constant, types.CodeType)
                 else sorted(map(repr, constant)) if isinstance(constant, frozenset) else repr(constant)
                 for constant in code.co_consts]
    read = (code.co_code.hex(), constants, code.co_names, code.co_varnames, code.co_freevars,
            code.co_cellvars, code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_flags)
    digest = _CODES[code] = _rime.blake3_domain_bytes("dew.pycode.v1", repr(read).encode())
    return digest


_NONE_KNOWN: Mapping[int, JSON] = types.MappingProxyType({})
_INSTALLED = contextvars.ContextVar("installed", default=False)
_OWN = contextvars.ContextVar("own_code_stated", default=True)
_HERE = contextvars.ContextVar("devices_stated_here", default=False)
_PLACED = contextvars.ContextVar("array_placement_stated", default=True)
type Left = dict[tuple[int, Receiver | None], AnnotationReads]
"""What a statement leaves out (`stated`) of what its code reads of annotations and of the user's modules it
imports, by the function that does, by its identity, and what that is called on."""
_LEFT: contextvars.ContextVar[Left | None] = contextvars.ContextVar("annotations_left", default=None)
_ROWS: contextvars.ContextVar[Rows] = contextvars.ContextVar("parameters_of_rows", default=NO_STEPS)
_Entry = tuple[type | None, frozenset[str]]
"""The context a value is read in, `(receiver, names)`: a bound method's receiver's class and the names its
call reaches (`_reached`), by which the walk interns each object apart."""
_EMPTY_ENTRY: _Entry = (None, frozenset())


def _walked(name: str | None) -> bool:
    """Whether module `name`'s code is stated with what it reads (`own_source`, or installed plugin under
    `installed=True`), a user's refused under `own=False`."""
    if _sources.own_source(name):
        if not _OWN.get():
            raise Unestablished(f"it holds the user's own code, {name}'s")
        return True
    if not _INSTALLED.get() or name is None or name not in sys.modules or name.partition(".")[0] == "dew":
        return False
    candidates = _sources.owners(name.partition(".")[0])
    if not candidates:
        return False
    path = _sources.recorded(name)
    owners = _owners(path, tuple(candidates)) if path is not None else ()
    if owners and {_normalized(each) for each in owners} <= dependencies():
        return False
    if path is None or path.suffix not in (".py", ".pyc"):
        raise Unestablished(f"the installed module {name}, whose state no statement reads (an extension's or "
                            "one of no file) and no dependency of Dew's installed")
    return True


@functools.cache
def _owners(path: Path, candidates: tuple[str, ...]) -> tuple[str, ...]:
    import importlib.metadata

    owners = []
    for candidate in candidates:
        try:
            distribution = importlib.metadata.distribution(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
        files = distribution.files or ()
        if any(Path(str(distribution.locate_file(held))).resolve() == path for held in files):
            owners.append(candidate)
    return tuple(owners)


@functools.cache
def dependencies() -> frozenset[str]:
    """The packages Dew's metadata declares it runs on, and each one's own, by their normalized names."""
    import importlib.metadata
    import tomllib

    from packaging.requirements import Requirement

    try:
        declared = importlib.metadata.requires("dewml") or []
    except importlib.metadata.PackageNotFoundError:
        project = Path(__file__).resolve().parents[2] / "pyproject.toml"
        if not project.is_file():
            raise Unestablished("Dew's dependencies, which neither its metadata nor a source tree's "
                                "pyproject.toml declares") from None
        declared = list(tomllib.loads(project.read_text())["project"].get("dependencies", []))

    def applicable(texts: list[str], extras: frozenset[str]) -> list[Requirement]:
        held = [Requirement(text) for text in texts]
        return [requirement for requirement in held if requirement.marker is None
                or any(requirement.marker.evaluate({"extra": extra}) for extra in extras or {""})]

    pending = [(requirement, frozenset(requirement.extras))
               for requirement in applicable(declared, frozenset())]
    found: set[str] = set()
    seen: set[tuple[str, frozenset[str]]] = set()
    while pending:
        requirement, extras = pending.pop()
        name = _normalized(requirement.name)
        if (name, extras) in seen:
            continue
        seen.add((name, extras))
        found.add(name)
        try:
            texts = importlib.metadata.requires(name) or []
        except importlib.metadata.PackageNotFoundError:
            continue
        pending.extend((each, frozenset(each.extras)) for each in applicable(texts, extras))
    return frozenset(found)


def _normalized(name: str) -> str:
    return "-".join(part for part in name.lower().replace("_", "-").replace(".", "-").split("-") if part)


def _wrapping(value, at: str) -> tuple[str, Mapping] | None:
    """Checks Flax bound-module refusal and user-code wrappers (`custom_rule`)."""
    flax_module = sys.modules.get("flax.linen.module")
    if (flax_module is not None and isinstance(value, flax_module.Module)
            and inspect.getattr_static(value, "scope", None) is not None):
        raise Unestablished(f"{at}: a Flax module bound to its variables, which no statement holds")
    if _sources.hand_written(inspect.getattr_static(value, "__wrapped__", None), _walked):
        from dew.nn.derivatives import custom_rule

        if (rule := custom_rule(value)) is not None:
            return rule
        raise Unestablished(f"{at}: a {type(value).__module__}.{type(value).__qualname__} wrapping a "
                            "function of the user's own code")
    return None


def _converter(value) -> tuple | None:
    """Inspects an `attrs.Converter` if `attr` is loaded."""
    attr = sys.modules.get("attr")
    converter_type = None if attr is None else vars(attr).get("Converter")
    if converter_type is None or not isinstance(value, converter_type):
        return None
    return value.converter, bool(value.takes_self), bool(value.takes_field)


def _jit_options(value) -> Mapping:
    options = dict(jax.extend.jit_options(value))
    given = options["in_shardings"]
    options["user_specified_in_shardings"] = given is not None and not isinstance(given, type(UNSPECIFIED))
    options["compiler_options_kvs"] = tuple(options.pop("compiler_options").items())
    for name in ("in_shardings", "out_shardings", "in_layouts", "out_layouts"):
        leaves, tree = jax.tree.flatten(options.pop(name), is_leaf=lambda leaf: leaf is None)
        options[name + "_treedef"], options[name + "_leaves"] = tree, tuple(leaves)
    if not options["use_resource_env"]:
        del options["use_resource_env"]
    return options


def _jit_option_wrap(value):
    if value is UNSPECIFIED:
        return _rime.StatedLeaf(_NK.UNSPECIFIED, b"")
    if isinstance(value, tuple):
        return tuple(_jit_option_wrap(each) for each in value)
    return value


def traceback_frames(traceback) -> list[str]:
    """Each frame of a JAX `traceback` as `dotted.module:12 (function)` independent of install root."""
    return [f"{_frame_module(frame.file_name)}:{frame.line_num} ({frame.function_name})"
            for frame in traceback.frames]


@dataclasses.dataclass(frozen=True)
class HeldTraceback:
    """A traceback a program's trees hold, as its file holds it: its frames as text, none where the file keeps
    none. A checkified program's error tree holds each check's (`jax.experimental.checkify`'s
    `FailedCheckError.traceback_info`), which no file holds as JAX holds it; its check's message is its own,
    so a loaded program's failed check says what the kept one's would."""

    frames: tuple[str, ...]

    def __str__(self) -> str:
        return "\n".join(self.frames)

    def as_python_traceback(self) -> None:
        """No Python traceback, which a failed check's error is raised with (checkify's `check_impl`): its
        frames are text, which no live frame stands behind; the error says its check's message alone."""


def _frame_module(file: str) -> str:
    real = os.path.realpath(file)
    roots = [root for entry in sys.path
             if real.startswith(root := os.path.join(os.path.realpath(entry or os.curdir), ""))]
    if not roots:
        return os.path.basename(file)
    relative = os.path.splitext(real[len(max(roots, key=len)):])[0]
    return relative.replace(os.sep, ".").removesuffix(".__init__")


def library_function(function: types.FunctionType) -> bool:
    """Whether `function` was defined in a library module rather than user code."""
    module = function.__globals__.get("__name__")
    return module not in (None, "__main__") and not _walked(module)


def _lexical_class(function: types.FunctionType) -> type | None:
    names = function.__code__.co_freevars
    if "__class__" not in names or function.__closure__ is None:
        return None
    held = function.__closure__[names.index("__class__")].cell_contents
    return held if isinstance(held, type) else None


def _dispatched(code: types.CodeType) -> tuple[set[str], set[str]]:
    plain: set[str] = set()
    above: set[str] = set()
    stack = [code]
    while stack:
        current = stack.pop()
        supers = attributes = 0
        for instruction in dis.get_instructions(current):
            if instruction.opname == "LOAD_SUPER_ATTR":
                if instruction.arg is not None and instruction.arg & 2:
                    raise Unestablished(f"a two-argument super() reading {instruction.argval} in "
                                        f"{current.co_qualname}, whose dispatch no statement reads")
                above.add(str(instruction.argval))
                attributes += 1
            elif instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME") and instruction.argval == "super":
                supers += 1
            elif instruction.opcode in dis.hasname and isinstance(instruction.argval, str):
                plain.add(instruction.argval)
        if supers != attributes:
            raise Unestablished(f"a super() in {current.co_qualname} held or passed on rather than read at "
                                "once, whose dispatch no statement reads")
        stack.extend(constant for constant in current.co_consts if isinstance(constant, types.CodeType))
    return plain, above


def _reached(kind: type, entry: _Entry) -> dict[type, frozenset[str]]:
    order = kind.__mro__
    defined: dict[str, list[tuple[int, object]]] = {}
    for position, owner in enumerate(order):
        walked = _walked(owner.__module__)
        held = dict(_sources.members(owner, _walked)) if walked else dict.fromkeys(vars(owner))
        for name, member in held.items():
            defined.setdefault(name, []).append((position, member))

    def resolved(name: str, start: int) -> tuple[int, object] | None:
        return next(((position, member) for position, member in defined.get(name, ())
                     if position >= start), None)

    receiver, entered = entry
    seeds = [name for name in defined if name.startswith("__") and name.endswith("__")]
    seeds += list(entered) if receiver is kind else []
    pending = [(name, 0) for name in seeds]
    reached: set[tuple[str, int]] = set()
    kept: dict[type, set[str]] = {}
    while pending:
        name, start = pending.pop()
        found = resolved(name, start)
        if found is None or (name, found[0]) in reached:
            continue
        position, member = found
        reached.add((name, position))
        if member is None:
            continue
        kept.setdefault(order[position], set()).add(name)
        if isinstance(member, types.FunctionType):
            plain, above = _dispatched(member.__code__)
            pending.extend((each, 0) for each in plain)
            if above:
                lexical = _lexical_class(member)
                if lexical not in order:
                    raise Unestablished(f"{member.__qualname__}'s super(), whose class no closure states "
                                        "within the object's MRO")
                pending.extend((each, order.index(lexical) + 1) for each in above)
    return {owner: frozenset(names) for owner, names in kept.items()}


def _plain_check(key: Hashable, at: str) -> bytes:
    """Validates `_keys.parameter_key` output iteratively, refusing `'object'` entries."""
    parts: list[str] = []
    stack: list = [key]
    while stack:
        entry = stack.pop()
        if isinstance(entry, tuple):
            if len(entry) == 3 and entry[0] == "object":
                raise Unestablished(f"{at}: holds a {entry[1]}, which has no form an identity can state")
            parts.append(f"T{len(entry)}:")
            stack.extend(reversed(entry))
        elif entry is None:
            parts.append("N")
        elif type(entry) is bool:
            parts.append("B1" if entry else "B0")
        elif isinstance(entry, int):
            parts.append(f"I{entry}")
        elif isinstance(entry, float):
            parts.append(f"F{entry.hex()}")
        elif isinstance(entry, str):
            parts.append(f"S{len(entry)}:{entry}")
        else:
            kind = type(entry)
            raise Unestablished(
                f"{at}: holds a {kind.__module__}.{kind.__qualname__}, which has "
                "no form an identity can state"
            )
    return "\0".join(parts).encode()


def _named_field(tag: bytes, child, child_at: str, entry: _Entry,
                 outer_at: str) -> tuple:
    """`child` under its name `tag`, as a node's child `(value, at, entry)`."""
    return (_rime.StatedNode(_NK.NAMED_FIELD, tag, [(child, child_at, entry)]), outer_at, entry)


class AnnotationReads(NamedTuple):
    """What a function's code reads of annotations (`dew._annotations.code_reads`): each read, or why one is
    of a value it does not name; the user's modules it `imports`, those the function's statement holds
    `whole`, as it does one something has loaded that its code names in full
    (`dew._sources.function_reads`), and the `names` it may read of one (`dew._module_source.names`)."""

    function: str
    reads: tuple[Read, ...]
    unknown: Unattributed | None
    imports: tuple[_imported.Import, ...] = ()
    whole: frozenset[str] = frozenset()
    names: frozenset[str] = frozenset()

    def answered(self, at: str) -> list[tuple[str, object]]:
        """Each read's spelling and its answer, asked as the code asks it, so nothing it does not read is
        asked; refused where one is of a value the code does not name, or fails: a user's own provider, or a
        hint of theirs that names nothing now."""
        if self.unknown is not None:
            raise Unestablished(f"{at}: {self.function} reads {self.unknown}, which no statement holds")
        found = []
        for read in self.reads:
            try:
                found.append((read.spelled, stated_annotation(read.answers())))
            except Exception as failed:
                raise Unestablished(f"{at}: {self.function} reads {read.spelled}, which fails: "
                                    f"{failed}") from failed
        return found


class _Bound(NamedTuple):
    """The context a method is read in where it reads of annotations of what it is called on: that, and the
    context its class is read in, which what it reads is read in too. So a method called on two classes, or
    called as a function too, is stated for each."""

    receiver: Receiver
    entry: _Entry


class Imported(NamedTuple):
    """The user's modules that code imports as it runs: the `code` of each by its full name, and by its own
    what stands in a loaded one that its file does not prove (`dew._imported.imported_code`), each by a
    digest."""

    code: Mapping[str, str]
    standing: Mapping[str, str]


_STANDING = contextvars.ContextVar[frozenset[str]]("standing_values_being_stated", default=frozenset())


def imported_code(asked: Collection[_imported.Import], read: Collection[str], at: str, *,
                  placed: bool) -> Imported:
    """The user's modules that the imports `asked` run, for code that reads the names `read`; refused where
    one leaves which modules it imports unsaid, or holds a value that has no statement. A value that stands
    in one is stated (`stated`, as `placed`) with what its own code imports, where one stated around it is
    told by its name alone."""
    if not asked:
        return Imported({}, {})
    found = _imported.imported_code(asked, read, _code)
    if found.unsaid:
        raise Unestablished(f"{at}: a module it imports leaves unsaid which others it does "
                            f"({', '.join(found.unsaid)})")
    around = _STANDING.get()
    with scoped(_STANDING, around | found.standing.keys()):
        return Imported(found.modules, {
            name: "stated around it" if name in around else stated(
                held, f"{at} ({name})", here=_HERE.get(), placed=placed)
            for name, held in found.standing.items()})


def _code_fields(function: types.FunctionType, cells: Mapping[str, object], read: Mapping[str, object],
                 at: str, entry: _Entry, receiver: Receiver | None) -> list:
    """What `function`'s code, called on `receiver` where it is reached as its method, reads of annotations,
    each answer under its place and spelling, and the user's modules it imports (`Imported`), by their names,
    of which its other fields hold those of `read` alone (`AnnotationReads`), those that may read annotations
    or call a step whole too (`CodeReads.walked`); in a statement that leaves the first two out (`stated`'s
    `left`), the last alone, the others kept there."""
    named, steps = f"{function.__module__}.{function.__qualname__}", _ROWS.get()
    try:
        read_by = code_reads(
            function, cells, receiver=receiver, taken=steps.get(function.__code__, UNTAKEN), steps=steps,
            strict=_sources.own_source(function.__module__))
        found = AnnotationReads(
            named, tuple(read_by.annotations), None,
            tuple(dict.fromkeys(each for each in read_by.imports if _imported.stated(each.module))),
            frozenset(name for name, held in read.items() if isinstance(held, types.ModuleType)
                      and held.__name__ == name and _sources.own_source(name)),
            _module_source.names(function.__code__) if read_by.imports else frozenset())
        walked = {module.__name__: module for module in read_by.walked
                  if module.__name__ not in read and _sources.own_source(module.__name__)}
    except Unattributed as unknown:
        found, walked = AnnotationReads(named, (), unknown), {}
    held = [_named_field(f"g:{name}".encode(), module, f"{at} ({named}'s import {name})", entry, at)
            for name, module in sorted(walked.items())]
    if (left := _LEFT.get()) is not None:
        if found.reads or found.imports or found.unknown is not None:
            left[id(function), receiver] = found
        return held
    modules = imported_code(found.imports, found.names, at, placed=_PLACED.get())
    return [*held,
            *(_named_field(f"a:{place}:{spelled}".encode(), answer, f"{at} ({named}'s {spelled})", entry, at)
              for place, (spelled, answer) in enumerate(found.answered(at))),
            *(_named_field(f"i:{name}".encode(), digest, f"{at} ({named}'s import {name})", entry, at)
              for name, digest in sorted(modules.code.items())),
            *(_named_field(f"s:{name}".encode(), digest, f"{at} ({named}'s import, {name})", entry, at)
              for name, digest in sorted(modules.standing.items()))]


def called_on(called, function: types.FunctionType | None = None) -> Receiver:
    """What a method bound to `called` is called on (`Receiver`), with the fields of a frozen instance of a
    user's class whose annotations its class's methods read, or `function` alone does: two instances that
    hold the same of those are read alike, and a class whose methods read none of its fields' is stated as
    one for every instance."""
    receiver = Receiver.of(called)
    held = {} if isinstance(called, type) or not _sources.own_source(receiver.kind.__module__) else (
        _sources.frozen_fields(called))
    if not held:
        return receiver
    whole = receiver._replace(fields=Fields(held))
    methods = _methods(receiver.kind) if function is None else [function]
    read = set[str]().union(*(fields_read(method, _sources.closed_over(method), whole) for method in methods))
    return receiver._replace(fields=Fields({name: value for name, value in held.items() if name in read}))


def _methods(kind: type) -> list[types.FunctionType]:
    """The functions that the user's classes of `kind`'s MRO hold as its members."""
    return [member for held in kind.__mro__ if _sources.own_source(held.__module__)
            for _, member in _sources.members(held) if isinstance(member, types.FunctionType)]


def _of_instance(value, entry: _Entry) -> _Entry | _Bound:
    """The context the class of the instance `value` is read in: with that, where its methods read of the
    annotations of its fields (`called_on`)."""
    receiver = called_on(value)
    return _Bound(receiver, entry) if receiver.fields.held else entry


def _called_on(receiver: Receiver, function, entry: _Entry) -> _Entry | _Bound:
    """The context `function` is read in as a method called on `receiver`: with that, where it reads of its
    annotations (`_Bound`)."""
    if (isinstance(function, types.FunctionType) and _walked(function.__module__)
            and reads_receiver(function, _sources.closed_over(function), receiver)):
        return _Bound(receiver, entry)
    return entry


def _binds(kind: type, held: type, name: str) -> Receiver | None:
    """What the member `name` of `held`, a class of `kind`'s MRO, is called on through `kind`: that class,
    where it is a class method, else its instance; None, a static method's."""
    raw = vars(held).get(name)
    return (None if isinstance(raw, staticmethod) else
            Receiver(kind, instance=not isinstance(raw, classmethod)))


def _member_field(name: str, member, kind: type, held: type, at: str, entry: _Entry,
                  instance: Receiver | None) -> tuple[_rime.StatedNode, str, _Entry]:
    """The member `name` of `held`, a class of `kind`'s MRO: a method called on what binds it
    (`_called_on`), the `instance` the class is stated for where on one."""
    receiver = _binds(kind, held, name)
    if instance is not None and receiver is not None and receiver.instance:
        receiver = instance
    child = entry if receiver is None else _called_on(receiver, member, entry)
    return (_rime.StatedNode(_NK.NAMED_FIELD, f"m:{name}".encode(),
                             [(member, f"{at} ({held.__name__}.{name})", child)]), at, entry)


def _reads_synthetic(
    function: types.FunctionType, at: str, entry: _Entry, receiver: Receiver | None = None
) -> _rime.StatedNode:
    named = function.__qualname__
    library = library_function(function)
    # A library function's globals its module's digest states: its cells alone are read.
    cells, read = (_sources.closed_over(function), {}) if library else _sources.function_reads(function)
    children: list = []
    for name, cell_val in sorted(cells.items()):
        if library and type(cell_val) is object:
            sentinel_tag = f"{function.__module__}\0{named}\0{name}".encode()
            node_val = _rime.StatedLeaf(_NK.LIBRARY_SENTINEL, sentinel_tag)
        else:
            node_val = cell_val
        children.append(
            _named_field(f"c:{name}".encode(), node_val, f"{at} ({named}'s closure, {name})", entry, at)
        )
    if not library:
        own = _sources.own_source(function.__module__)
        for name, glob_val in sorted(read.items()):
            if own and isinstance(glob_val, types.ModuleType) and _sources.own_folder(glob_val):
                continue  # No code: the modules read through it are among the imports (`_code_fields`).
            children.append(
                _named_field(f"g:{name}".encode(), glob_val, f"{at} ({named}'s global {name})", entry, at)
            )
        children += _code_fields(function, cells, read, at, entry, receiver)
    children.append(((function.__defaults__, function.__kwdefaults__), f"{at} ({named}'s defaults)", entry))
    return _rime.StatedNode(_NK.FUNCTION_READS, b"", children)


def _class_def_synthetic(
    held: type, at: str, entry: _Entry, kept: frozenset[str] | None, kind: type, instance: Receiver | None
) -> _rime.StatedNode:
    children: list = []
    for name, member in _sources.members(held, _walked):
        if kept is None or name in kept:
            children.append(_member_field(name, member, kind, held, at, entry, instance))
    for field in _sources.generated_fields(held):
        fchildren: list = [
            (_rime.StatedLeaf(_NK.MISSING, b"") if field.default is _sources.MISSING else field.default,
             f"{at} ({held.__name__}.{field.name})", entry),
            (_rime.StatedLeaf(_NK.MISSING, b"") if field.factory is _sources.MISSING else field.factory,
             f"{at} ({held.__name__}.{field.name} factory)", entry),
        ]
        for part_name, part_val in field.parts:
            part_at = f"{at} ({held.__name__}.{field.name} {part_name})"
            fchildren.append(_named_field(f"p:{part_name}".encode(), part_val, part_at, entry, at))
        children.append((_rime.StatedNode(_NK.GENERATED_FIELD, field.name.encode(), fchildren), at, entry))
    maker = type(held)
    if _walked(maker.__module__):
        children.append(
            _named_field(b"meta", maker, f"{at} ({held.__name__}'s metaclass)", entry, at)
        )
    options = _sources.generation_options(held)
    opt_payload = "\0".join(f"{k}={v!r}" for k, v in options)
    payload = f"{_coded(held.__module__, at)}\0{held.__qualname__}\0{opt_payload}".encode()
    return _rime.StatedNode(_NK.CLASS_DEF, payload, children)


_TREE_LEAF = _rime.StatedNode(_NK.TREE_LEAF, b"", [])
_TREE_NONE = _rime.StatedNode(_NK.TREE_NONE, b"", [])


def _pytreedef_synthetic(tree, at: str, entry: _Entry) -> _rime.StatedNode:
    node = tree.node_data()
    if node is None:
        return _TREE_LEAF if tree.num_leaves else _TREE_NONE
    kind, held = node
    children: list = [
        (kind, at, entry),
        (held, f"{at} (a {kind.__qualname__}'s node data)", entry),
        *((child, at, entry) for child in tree.children()),
    ]
    return _rime.StatedNode(_NK.TREE_NODE, b"", children)


def _record_fields(kind: type) -> list[str] | None:
    """The names of the fields that state an instance of `kind`, a class a generator made
    (`_sources.generated`), as `kind` stands now; None where a check the walk makes before a record's may
    answer for an instance: a subclass of a type stated otherwise, a Flax module (refused where bound), what
    JAX takes for an array by its `aval`, a class naming another or answering for attributes it does not
    hold, or one whose methods read annotations by what its instance holds (`_of_instance`)."""
    if not _sources.generated(kind):
        return None

    from dew.nn.kernels.options import OuterProgram

    names = _sources.field_names(kind)
    # Flax is loaded where a module of its exists.
    flax_module = sys.modules.get("flax.linen.module")
    stated_otherwise = (np.generic, np.ndarray, np.dtype, Tracer, jax.Array, OuterProgram, PjitFunction,
                        types.ModuleType, logging.Logger, types.FunctionType, type, tuple, list, set,
                        frozenset, Mapping, functools.partial, types.MethodType, _rime_facts.TargetHandle,
                        _rime_facts.TargetView, *_RIME_VALUE_TYPES,
                        *(() if flax_module is None else (flax_module.Module,)))
    answering = ("__wrapped__", "__qualname__", "__getattr__", "__getattribute__")
    if (issubclass(kind, stated_otherwise) or "aval" in names or hasattr(kind, "aval")
            or any(name in vars(held) for held in kind.__mro__[:-1] for name in answering)
            or (_sources.own_source(kind.__module__) and not _read_alike(kind))):
        return None
    return names


def _read_alike(kind: type) -> bool:
    """Whether the methods of the user's class `kind` read no annotations of a value that the class leaves
    unnamed, which what an instance holds may name."""
    try:
        for method in _methods(kind):
            annotation_reads(method, _sources.closed_over(method), receiver=Receiver(kind, instance=True))
    except Unattributed:
        return False
    return True


def _ask(cur, cur_at: str, entry: _Entry
         ) -> _rime.StatedLeaf | _rime.StatedNode | None:
    """What the walk (`rime.StatedWalk`) asks of a value it states no form of by itself: a leaf or a node and
    the values under it, by what the value is, or None for a container of a subclass of Python's own, which
    the walk states as the container it is; `Unestablished` for a value with no form. In this order: a
    tree definition, a trace's value, an array of JAX's, a program or code, Python's containers, a
    callable, a library's value."""
    # Every child of a tree is another tree definition. Only the payloads of its nodes (types,
    # mutable metadata and pullbacks) need the general policy. Rime still visits those on every walk.
    if type(cur) is jax.tree_util.PyTreeDef:
        return _pytreedef_synthetic(cur, cur_at, entry)
    if isinstance(cur, Tracer):
        raise Unestablished(f"{cur_at}: a value of a trace in progress")
    if isinstance(cur, jax.Array):
        return _jax_array(cur, cur_at, entry)
    if isinstance(cur, np.ndarray):
        # Plain arrays are native nodes. An ndarray subclass can change the meaning
        # of its buffer, including when captured by a transform's closure.
        if type(cur) is np.ma.MaskedArray:
            parts = (type(cur), cur.data, cur.mask, cur.fill_value, cur.hardmask)
            return _rime.StatedNode(_NK.OBJECT, b"", [(part, cur_at, entry) for part in parts])
        if cur is np.ma.masked:
            return _rime.StatedLeaf(_NK.NAMED, b"numpy.ma\0masked")
        if type(cur) is np.memmap:
            parts = (type(cur), np.asarray(cur), cur.filename, cur.offset, cur.mode)
            return _rime.StatedNode(_NK.OBJECT, b"", [(part, cur_at, entry) for part in parts])
        raise Unestablished(f"{cur_at}: {type(cur).__qualname__} has no stated array representation")
    if (stated := _program_or_code(cur, cur_at, entry)) is not None:
        return stated
    if isinstance(cur, defaultdict):
        parts = (type(cur), cur.default_factory, dict(cur))
        return _rime.StatedNode(_NK.OBJECT, b"", [(part, cur_at, entry) for part in parts], interned=True)
    if isinstance(cur, tuple | list | set | frozenset | Mapping | functools.partial):
        return None
    if (stated := _callable(cur, cur_at, entry)) is not None:
        return stated
    return _library_value(cur, cur_at, entry)


def _jax_array(cur: jax.Array, cur_at: str, entry: _Entry) -> _rime.StatedNode:
    """An array of JAX's by its weak type, its dtype, its bits (`_keys.held_bits`) and its sharding: refused
    under `own=False` (`stated`) and where this process holds only part of it."""
    if not _OWN.get():
        raise Unestablished(f"{cur_at}: an array on a device, which naming it would read whole")
    if not cur.is_fully_addressable:
        raise Unestablished(f"{cur_at}: an array of JAX's this process holds only part of")
    dtype, bits = _keys.held_bits(cur)
    weak = b"\x01" if jax.typeof(cur).weak_type else b"\x00"
    parts = [(dtype, f"{cur_at}.dtype", entry), (bits, cur_at, entry)]
    if _PLACED.get():
        parts.append((cur.sharding, f"{cur_at}.sharding", entry))
    return _rime.StatedNode(_NK.JAX_ARRAY, weak, parts)


def _program_or_code(cur, cur_at: str, entry: _Entry
                     ) -> _rime.StatedLeaf | _rime.StatedNode | None:
    """An outer program, a jitted function, a module, a logger, code `_walked` states with what it reads, a
    wrapper of the user's code (`custom_rule`), a class a function of Dew's made, or a value its module holds
    under its own name; None for any other."""
    from dew.nn.kernels.options import OuterProgram

    if isinstance(cur, OuterProgram):
        return _rime.StatedNode(_NK.OUTER_PROGRAM, b"", [
            (cur.function, f"{cur_at} (its function)", entry),
            (cur.arguments, f"{cur_at} (its arguments)", entry),
        ], interned=True)
    if isinstance(cur, PjitFunction):
        wrapped_fn = getattr(cur, "__wrapped__", None)
        if wrapped_fn is None:
            raise Unestablished(f"{cur_at}: a jitted {type(cur).__qualname__} recording no function it wraps")
        if not _sources.hand_written(wrapped_fn, _walked) and (named := _named(cur, cur_at)) is not None:
            return _rime.StatedLeaf(_NK.NAMED, f"{named[0]}\0{named[1]}".encode())
        return _rime.StatedNode(_NK.JIT, b"", [
            (wrapped_fn, cur_at, entry),
            *(_named_field(f"opt:{k}".encode(), _jit_option_wrap(v), f"{cur_at} (jit option {k})", entry,
                           cur_at)
              for k, v in sorted(_jit_options(cur).items())),
        ], interned=True)
    if isinstance(cur, types.ModuleType):
        mod_name = _coded(cur.__name__, cur_at)
        if not _walked(cur.__name__):
            return _rime.StatedLeaf(_NK.MODULE, f"{mod_name}\0unwalked".encode())
        return _rime.StatedNode(_NK.MODULE, f"{mod_name}\0walked".encode(), [
            _named_field(f"m:{mname}".encode(), member, f"{cur_at} ({cur.__name__}.{mname})", entry, cur_at)
            for mname, member in _sources.members(cur, _walked)
        ], interned=True)
    if isinstance(cur, logging.Logger):
        return _rime.StatedLeaf(_NK.LOGGER, cur.name.encode())
    if isinstance(cur, types.FunctionType | type) and _walked(cur.__module__):
        return _walked_code(cur, cur_at, entry)
    if (wrapped_rule := _wrapping(cur, cur_at)) is not None:
        rule_kind, rule_parts = wrapped_rule
        return _rime.StatedNode(_NK.CUSTOM_RULE, rule_kind.encode(), [
            _named_field(pname.encode(), pval, f"{cur_at} (its {pname})", entry, cur_at)
            for pname, pval in rule_parts.items()
        ], interned=True)
    if isinstance(cur, type) and "_dew_made" in vars(cur):
        made = (vars(cur)["_dew_made"], f"{cur_at} (what made it)", entry)
        return _rime.StatedNode(_NK.MADE_CLASS, b"", [made], interned=True)
    if (named := _named(cur, cur_at)) is not None:
        return _rime.StatedLeaf(_NK.NAMED, f"{named[0]}\0{named[1]}".encode())
    if isinstance(cur, type):
        _refuse_local(cur, cur_at)
        return _rime.StatedLeaf(_NK.CLASS, f"{_coded(cur.__module__, cur_at)}\0{cur.__qualname__}".encode())
    return None


def _walked_code(cur: types.FunctionType | type, cur_at: str, entry: _Entry | _Bound
                 ) -> _rime.StatedNode:
    """A function or a class whose module `_walked` states with what it reads: a function by its code and
    what it reads, a class by each walked class of its MRO's definition, for the instance its entry binds
    (`_of_instance`), of a plugin's only the members its entry reaches (`_reached`)."""
    mod_name = _coded(cur.__module__, cur_at)
    receiver = entry.receiver if isinstance(entry, _Bound) else None
    entry = entry.entry if isinstance(entry, _Bound) else entry
    if isinstance(cur, types.FunctionType):
        payload = f"fn\0{mod_name}\0{cur.__qualname__}\0{_code(cur.__code__)}".encode()
        reads = (_reads_synthetic(cur, cur_at, entry, receiver), cur_at, entry)
        return _rime.StatedNode(_NK.OWN, payload, [reads], interned=True)
    _refuse_local(cur, cur_at)
    classes = [held for held in cur.__mro__ if _walked(held.__module__)]
    kept_map = None if _sources.own_source(cur.__module__) else _reached(cur, entry)
    defined = [_class_def_synthetic(held, cur_at, entry,
                                    None if kept_map is None else kept_map.get(held, frozenset()), cur,
                                    receiver)
               for held in classes]
    return _rime.StatedNode(_NK.OWN, f"cls\0{mod_name}\0{cur.__qualname__}".encode(),
                            [(each, cur_at, entry) for each in defined], interned=True)


def _refuse_local(cur: type, cur_at: str) -> None:
    """Refuses a class made inside a function, which no module holds."""
    if "<locals>" in cur.__qualname__:
        raise Unestablished(f"{cur_at}: the class {cur.__module__}.{cur.__qualname__}, made inside a "
                            "function")


def _defines(receiver: Receiver, function: types.FunctionType) -> bool:
    """Whether the statement of `receiver`'s class, one of the user's, states `function` called on that, as a
    member it binds so: one bound by hand (`types.MethodType(function, value)`) may be no member, or a class
    method's called on an instance, and an installed class's states only what it is entered by
    (`_reached`)."""
    return _sources.own_source(receiver.kind.__module__) and any(
        member is function and _binds(receiver.kind, held, name) == receiver
        for held in receiver.kind.__mro__ if _walked(held.__module__)
        for name, member in _sources.members(held, _walked))


def _callable(cur, cur_at: str, entry: _Entry
              ) -> _rime.StatedLeaf | _rime.StatedNode | None:
    """A bound method, a function, a value of Rime's, or an instance of a class a generator made; None for
    any other."""
    if ((inspect.isbuiltin(cur) or inspect.ismethodwrapper(cur)) and cur.__self__ is not None
            and not isinstance(cur.__self__, types.ModuleType)):
        return _rime.StatedNode(_NK.METHOD, cur.__name__.encode(), [(cur.__self__, cur_at, entry)],
                                interned=True)
    if isinstance(cur, types.MethodType):
        function, receiver = cur.__func__, Receiver.of(cur.__self__)
        walks = (_INSTALLED.get() and not _sources.own_source(receiver.kind.__module__)
                 and _walked(receiver.kind.__module__) and isinstance(function, types.FunctionType))
        body_names = _dispatched(function.__code__)[0] if walks else set()
        children: list = [(cur.__self__, cur_at, (receiver.kind, frozenset({cur.__name__, *body_names})))]
        if (isinstance(function, types.FunctionType) and _walked(function.__module__)
                and not (_sources.own_source(function.__module__) and _defines(receiver, function))):
            bound = called_on(cur.__self__, function)
            children.append((function, f"{cur_at}.{cur.__name__}", _called_on(bound, function, entry)))
        return _rime.StatedNode(_NK.METHOD, cur.__name__.encode(), children, interned=True)
    if isinstance(cur, types.FunctionType):
        payload = f"{_coded(cur.__module__, cur_at)}\0{cur.__qualname__}\0{_code(cur.__code__)}".encode()
        reads = (_reads_synthetic(cur, cur_at, entry), cur_at, entry)
        return _rime.StatedNode(_NK.FUNCTION, payload, [reads], interned=True)
    named = f"{type(cur).__module__}.{type(cur).__qualname__}"
    if (handle := _rime_facts.target_handle_of(cur)) is not None:
        return _rime.StatedLeaf(_NK.NATIVE, f"{named}\0{handle.semantic_key()}".encode())
    if isinstance(cur, _RIME_VALUE_TYPES):
        return _rime.StatedLeaf(_NK.NATIVE, f"{named}\0{cur!r}".encode())
    if _sources.generated_instance(cur):
        return _record(cur, _sources.field_names(type(cur)), cur_at, entry)
    return None


def _record(cur, names: list[str], cur_at: str, entry: _Entry) -> _rime.StatedNode:
    """An instance of a class a generator made, by its type and its fields `names`."""
    return _rime.StatedNode(_NK.RECORD, b"", [
        (type(cur), cur_at, _of_instance(cur, entry)),
        *(_named_field(name.encode(), getattr(cur, name, None), f"{cur_at}.{name}", entry, cur_at)
          for name in names),
    ], interned=True)


def _library_value(cur, cur_at: str, entry: _Entry
                   ) -> _rime.StatedLeaf | _rime.StatedNode:
    """A value of a library's: a mesh or a sharding by its devices' places (`stated`'s `here`), a value
    `_keys.parameter_key` states, a traceback, a format, a device, a single device's
    sharding, an object of JAX's by its slots, an attrs converter, or an instance holding nothing of its own;
    refused otherwise."""
    if type(cur) is _TUPLE_FIELD:
        # The descriptor's pickle arguments name the tuple index it reads. A
        # different field order changes a named tuple's behavior under indexing.
        return _rime.StatedNode(_NK.OBJECT, b"", [(cur.__reduce__(), cur_at, entry)])
    if _HERE.get() and isinstance(cur, jax.sharding.Mesh | jax.sharding.NamedSharding):
        # Down to its devices, each stated by its place (`stated`).
        parts = (cur.__reduce__()[1] if isinstance(cur, jax.sharding.NamedSharding)
                 else (cur.axis_names, cur.axis_types, cur.devices.shape, *cur.devices.flat))
        return _rime.StatedNode(_NK.OBJECT, b"", [(part, cur_at, entry) for part in (type(cur), *parts)])
    if isinstance(cur, jax.extend.core.Jaxpr):
        try:
            body = _keys.stated_program(cur)
        except _keys.Unstated as error:
            raise Unestablished(f"{cur_at}: {error}") from error
        return _rime.StatedLeaf(_NK.NATIVE, _plain_check(body, cur_at))
    key = _keys.parameter_key(cur)
    if isinstance(key, tuple) and key[0] != "object":
        return _rime.StatedLeaf(_NK.NATIVE, _plain_check(key, cur_at))
    if isinstance(cur, xla_client.Traceback):
        return _rime.StatedLeaf(_NK.TRACEBACK, "\n".join(traceback_frames(cur)).encode())
    if isinstance(cur, Format):
        return _rime.StatedNode(_NK.FORMAT, b"", [(cur.layout, f"{cur_at}.layout", entry),
                                                 (cur.sharding, f"{cur_at}.sharding", entry)])
    if cur is Layout.AUTO:
        return _rime.StatedLeaf(_NK.LAYOUT_AUTO, b"")
    if isinstance(cur, jax.Device):
        here = cur.client.local_devices() if _HERE.get() else []
        name = f"here {here.index(cur)}" if cur in here else cur.id
        return _rime.StatedLeaf(_NK.DEVICE, f"{cur.platform}\0{name}\0{cur.device_kind}".encode())
    if isinstance(cur, jax.sharding.Sharding) and jax.sharding.is_single_device_sharding(cur):
        [device] = cur.device_set
        return _rime.StatedNode(_NK.DEVICE_SHARDING, str(cur.memory_kind).encode(), [(device, cur_at, entry)])
    t_cur = type(cur)
    if t_cur.__module__.partition(".")[0] in ("jax", "jaxlib"):
        slots = [slot for held in t_cur.__mro__ for slot in getattr(held, "__slots__", ())
                 if slot not in ("__weakref__", "__dict__")]
        names = [*slots, *vars(cur)] if hasattr(cur, "__dict__") else slots
        if names:
            unset = [name for name in names if not hasattr(cur, name)]
            if unset:
                raise Unestablished(f"{cur_at}: a {t_cur.__module__}.{t_cur.__qualname__} leaves "
                                    f"{', '.join(sorted(unset))} unset, which has no form an identity can "
                                    "state")
            return _rime.StatedNode(_NK.OBJECT, b"", [
                (t_cur, cur_at, entry),
                *(_named_field(oname.encode(), getattr(cur, oname), f"{cur_at}.{oname}", entry, cur_at)
                  for oname in sorted(names)),
            ], interned=True)
    if (conv := _converter(cur)) is not None:
        conv_fn, takes_self, takes_field = conv
        return _rime.StatedNode(_NK.CONVERTER, bytes([int(takes_self), int(takes_field)]),
                                [(conv_fn, f"{cur_at}'s converter", entry)])
    if _stateless(cur):
        return _rime.StatedNode(_NK.STATELESS, b"", [(t_cur, f"{cur_at} (its type)", entry)])
    raise Unestablished(f"{cur_at}: a {t_cur.__module__}.{t_cur.__qualname__} has no form an identity can "
                        "state")


def _walk(known: Mapping[int, JSON], *, unordered: bool = False) -> _rime.StatedWalk:
    """Rime's walk of a value under this module's policy (`_ask`, `_record_fields`), `known` stating the
    objects its keys are the identities of."""
    return _rime.StatedWalk(_ask, _record_fields, known, Unestablished, unordered=unordered)


def config_key(
    domain: str,
    value,
    at: str,
    known: Mapping[int, JSON] = _NONE_KNOWN,
    *,
    installed: bool = False,
    placed: bool = True,
) -> str:
    """Domain-separated portable canonical config key (`rime-canon::ConfigKey`), refusing graphs
    with non-portable unordered cyclic ties; `placed` as `stated` takes it."""
    with scoped(_INSTALLED, installed), scoped(_PLACED, placed):
        return _walk(known, unordered=True).config_key(domain, value, at, _EMPTY_ENTRY)


def stated_with_stats(value, at: str, known: Mapping[int, JSON] = _NONE_KNOWN, *, installed: bool = False,
                      receiver: Receiver | None = None) -> tuple[str, dict[str, int]]:
    """`value`'s versioned digest and the statistics of its canonicalization (`rime.StatedWalk`)."""
    with scoped(_INSTALLED, installed):
        entry = (_EMPTY_ENTRY if receiver is None else _Bound(receiver, _EMPTY_ENTRY)
                 if isinstance(value, type) else _called_on(receiver, value, _EMPTY_ENTRY))
        return _walk(known).digest(value, at, entry)


def stated(value, at: str, known: Mapping[int, JSON] = _NONE_KNOWN, *, installed: bool = False,
           own: bool = True, here: bool = False, placed: bool = True,
           left: Left | None = None, rows: Rows | None = None,
           receiver: Receiver | None = None) -> str:
    """`value` as a canonical versioned identity string (`canon:v4:<blake3>`) equal in every process that
    holds an equal value iterated alike, computed in `O(V + E + B)` via Rime (`rime.StatedWalk`): a mapping's
    and a set's members in the order they iterate, which code reading them traces in (a set of strings
    iterates as its process's hash seed orders it, so two seeds may state it, and trace from it, apart); a
    config key (`config_key`) states them in no order. With `own` False, a value
    that holds a user's own code has none (`Unestablished`), nor one that holds an array on a device (a
    program closing over a model's weights, which naming it would read whole); with `here`, a device of this
    process's is stated by its place among them, so each process of a run states alike what it does on its
    own devices. With `placed=False`, a data step holds an array's type and values across devices. With
    `left`, what the code reads of annotations and the user's modules it imports are left out and kept there,
    by the function that does: the statement a Dew before it held them made (`dew.data.plan`), a data step's
    found by the parameters its `rows` are handed to (`dew._annotations.rows_of`), and those of a method or a
    class, `value`, by the `receiver` it is bound to, or that is an instance of it (`called_on`)."""
    with (scoped(_OWN, own), scoped(_HERE, here), scoped(_PLACED, placed), scoped(_LEFT, left),
          scoped(_ROWS, NO_STEPS if rows is None else rows)):
        digest, _ = stated_with_stats(value, at, known, installed=installed, receiver=receiver)
    return digest


def tree_shape(tree, at: str, again: Callable[..., JSON]) -> JSON:
    """A tree's structure node by node (retained for `dew.objectives.drawn.held_signature`)."""
    node = tree.node_data()
    if node is None:
        return "leaf" if tree.num_leaves else "none"
    kind, held = node
    return ["node", again(kind, at=at), again(held, at=f"{at} (a {kind.__qualname__}'s node data)"),
            [tree_shape(child, at, again) for child in tree.children()]]
