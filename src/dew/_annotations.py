"""The annotations a function's code reads (`annotation_reads`): `X.__annotations__`, by that name or one
looked up (`getattr(X, "__annotations__")`, `vars(X)["__annotations__"]`), and a call of one of Python's
readers (`typing.get_type_hints(X)`, `inspect.signature(X)`), each answered as the code reads it. What a
class's annotations are is no part of its code: Python 3.14 makes them when they are first read, any module
may assign or edit them, and a hint names what its module holds when it is read. So a statement of a user's
code (`dew._stated`) states what its code reads of them, and a class it reaches otherwise is never asked for
its own (rows 20995, 20996, 21003, 20997).

What a read is asked of is found in the function's bytecode, by a walk of its instructions that knows a value
where the code names one (a global, a closure's cell, a constant, a name assigned once from one, an attribute
of a module or a class, a field of a frozen instance, what a method is called on among them) and nothing of
any other. A read of a value it does not know is told apart
(`Unattributed`), never left out. Code that takes from a value it names an attribute by a name it computes
(`getattr(X, field)`), or its whole namespace (`vars(X).items()`), may take the annotations: they are stated,
where the value has any. Taken so from a value nothing names (`getattr(SCHEMAS[row["kind"]], field)`), they
may be any class's, and the read is told apart too, but from a data step's rows and what they hold, which are
data and no class (`rows_of`), and from what a method is called on (`getattr(self, name)`), where the
statement reaches it by the class it is called on (`Receiver`). A parameter of the step the read hands nothing
holds the step's own default, which is a value the code names (row 21091)."""

from __future__ import annotations

import builtins
import collections
import contextlib
import dis
import functools
import gc
import importlib
import inspect
import operator
import pkgutil
import sys
import types
import typing
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple, Protocol, runtime_checkable

from dew import _imported, _imports, _sources

ANNOTATIONS = "__annotations__"

_NAMES = frozenset((ANNOTATIONS, "__annotations_cache__", "__annotate__", "__annotate_func__"))
"""The names Python keeps annotations by, and from 3.14 what makes them."""


class Unattributed(ValueError):
    """An annotation read of a value the code does not name."""


class Read(NamedTuple):
    """One read of annotations a function's code makes: how it is `spelled`, and what `answers` it."""

    spelled: str
    answers: Callable[[], object]


_READERS = {"typing": ("get_type_hints",),
            "inspect": ("get_annotations", "signature", "getfullargspec"),
            "annotationlib": ("get_annotations", "call_annotate_function"),
            "typing_extensions": ("get_type_hints", "get_annotations")}
"""Python's functions that answer with an object's annotations, those of what a call of it takes among them,
by their modules."""


def _readers() -> tuple[Callable, ...]:
    """`_READERS`, of each module of them loaded."""
    return tuple(reader for module, names in _READERS.items() for name in names
                 if (reader := getattr(sys.modules.get(module), name, None)) is not None)


_BY_NAME: tuple[Callable, ...] = (getattr, hasattr, inspect.getattr_static)
"""Python's functions that look an attribute of a first argument up by a second."""

_WHOLE: tuple[Callable, ...] = (inspect.getmembers, inspect.getmembers_static)
"""Those that answer with every attribute of their argument."""

_LOOKS: tuple[Callable, ...] = (*_BY_NAME, *_WHOLE, vars, globals)
"""Those that look an attribute up, or give every one, of anything they are handed."""

_IMPORTS = (importlib.import_module, __import__)
"""Python's functions that import a module by its name: the first gives the module, the other its top-level
package, or the module where names are taken from it (`fromlist`)."""

_IMPORT_TAKES = (("name", "globals", "locals", "fromlist", "level"), ("name", "package"))
"""What `__import__` and `importlib.import_module` take, in order."""

_FINDS = (
    sys.modules, vars(sys).get("_getframe"), importlib.import_module, importlib.reload, pkgutil.resolve_name,
    __import__, eval, exec, locals, inspect.currentframe, inspect.stack, inspect.trace, gc.get_objects,
    gc.get_referrers)
"""What finds a module, a frame or an object by itself, handed none that holds it."""

_READ_BY = frozenset({*(f"?.{name}" for name in _NAMES), *(
    f"{module}.{name}" for module, names in _READERS.items() for name in names)})
"""What code reads annotations by, each by its full name, or an attribute's own (`dew._module_source`)."""

_FOUND_BY = frozenset({"sys.modules", "builtins.globals", "builtins.vars", *(
    f"{each.__module__}.{each.__name__}" for each in _FINDS
    if isinstance(each, types.FunctionType | types.BuiltinFunctionType))})
"""What code finds a step it is not handed by (`_FINDS`), alike."""

_ABOUT = frozenset(("__name__", "__qualname__", "__module__", "__doc__", "__class__", "__dict__"))
"""The names Python keeps for itself by which a step, its class or an instance says what it is."""

_OUT = frozenset((
    "__globals__", "__builtins__", "__closure__", "__self__", "__func__", "__wrapped__", "__subclasses__",
    "__getattribute__", "__traceback__", "tb_frame", "gi_frame", "cr_frame", "ag_frame", "f_back",
    "f_globals", "f_locals"))
"""The names by which a function, a class or a frame leads to what it runs in, binds or is held by."""

_ASKS = (isinstance, issubclass)
"""Those that say something of what they are handed and keep none of it."""

_OF_ROWS = ("items", "keys", "values", "get", "copy")
"""The methods of a mapping that answer with what it holds, or with a default they are given."""

_OVER: tuple[Callable, ...] = (dict, list, tuple, sorted, enumerate, zip, reversed, iter, next)
"""Those that answer with what their arguments hold."""


class _Known(NamedTuple):
    """A value the code names, spelled as it names it; `received` where it is, or is found from, what a
    method is called on, by its `field` where by one, and `imported` where from a module the code imports as
    it runs."""

    value: object
    spelled: str
    received: bool = False
    imported: bool = False
    field: str | None = None


class _Unloaded(NamedTuple):
    """A package of the user's that the code imports and nothing has loaded, by its full name."""

    name: str


class Fields:
    """What a frozen instance holds by its fields (`dew._sources.frozen_fields`), by their names. One is
    another's equal where it holds the very same values: a statement runs no equality or hash of a user's."""

    def __init__(self, held: Mapping[str, object]):
        self.held = held

    def _told(self) -> tuple[tuple[str, int], ...]:
        return tuple((name, id(value)) for name, value in self.held.items())

    def __eq__(self, other) -> bool:
        return isinstance(other, Fields) and self._told() == other._told()

    def __hash__(self) -> int:
        return hash(self._told())


NO_FIELDS = Fields(types.MappingProxyType({}))


class Receiver(NamedTuple):
    """What a method is called on: an instance of the class `kind`, or the class itself; and of a frozen
    instance, those of its `fields` whose annotations what is stated reads (`fields_read`)."""

    kind: type
    instance: bool
    fields: Fields = NO_FIELDS

    @classmethod
    def of(cls, called) -> Receiver:
        """What a method bound to `called` is called on."""
        return (cls(called, instance=False) if isinstance(called, type) else
                cls(type(called), instance=True))


@runtime_checkable
class _Descriptor(Protocol):
    """A member of a class that an instance of it, or the class, reads as something else."""

    def __get__(self, instance, owner=None, /): ...


class _Namespace(NamedTuple):
    """The attributes by name (`vars(X)`, `X.__dict__`, `globals()`) of a value the code names, or of None."""

    of: _Known | None
    spelled: str


class _Lookup(NamedTuple):
    """A method of a namespace that looks one name up (`vars(X).get`)."""

    names: _Namespace


class _Mark:
    """A place that holds no value the walk names, and says what it is."""


type _Slot = _Known | _Unloaded | _Namespace | _Lookup | Receiver | _Mark | None
"""One place of the walk's stack: a value the code names, the class a method is called on among them, a
package it imports that nothing has loaded, a namespace or its lookup, the instance a method is called on, a
call's empty place (`_NULL`), a data step's row or what it holds (`_ROW`), a lookup in one (`_ROW_METHOD`), or
a value it computes."""

_NULL, _ROW, _ROW_METHOD = _Mark(), _Mark(), _Mark()


class Taken(NamedTuple):
    """What the parameters of a data step's function take as its read calls it (`rows_of`): `rows`, those
    handed its rows, in order; and, where what the function reads of annotations is found by a default alone,
    `defaults`, those handed nothing, which hold their own, with the ones a read is found by (`found_by`). Of
    a method, its `name` and the class its read finds it on (`kind`)."""

    rows: tuple[str, ...] = ()
    defaults: Mapping[str, object] = types.MappingProxyType({})
    found_by: tuple[str, ...] = ()
    kind: type | None = None
    name: str = ""


type Rows = Mapping[types.CodeType, Taken]
"""What a data step's parameters take, by their function's code (`rows_of`)."""

NO_STEPS: Rows = types.MappingProxyType({})
UNTAKEN = Taken()

_TAKE_ROWS = {"map": 1, "random_map": 2, "filter": 1, "flat_map": 1, "map_with_index": 2,
              "random_map_with_index": 3}
"""The methods of Dew's steps and Grain's transforms that take a data step's rows, with how many values a read
hands each; `__call__` takes them too, as many as its stage hands its step (`dew.data.pipeline.Runs`)."""


def rows_of(step: Callable | type, handed: int | None = None, instance=None) -> Rows:
    """What the parameters of the data step `step`, a function or a class, take: a function's, or those past
    the first of the methods that take rows (`_TAKE_ROWS`). A read hands the step it runs `handed` values, by
    position, so its other parameters hold their defaults, where nothing within the step's own `instance`
    could call it otherwise. Of a function other code calls (None), and of a method another overrides, which
    its own code calls, those of no default take the rows, and what the others take is not known."""
    def taken(function: types.FunctionType, handed: int | None, kind: type | None, name: str) -> Taken:
        code, defaults = function.__code__, function.__defaults__ or ()
        places = code.co_varnames[kind is not None:code.co_argcount]
        held = Taken(places[:max(handed or 0, len(places) - len(defaults))], kind=kind, name=name)
        own = dict(zip(code.co_varnames[code.co_argcount - len(defaults):code.co_argcount], defaults,
                       strict=True))
        kept = {name: value for name, value in {**own, **(function.__kwdefaults__ or {})}.items()
                if name not in held.rows}

        receiver = None if kind is None else Receiver(kind, instance=True, fields=Fields(
            _sources.frozen_fields(instance)))

        def told(defaults: Mapping[str, object]) -> bool:
            try:
                annotation_reads(function, _sources.closed_over(function),
                                 receiver=receiver,
                                 taken=held._replace(defaults=defaults))
            except Unattributed:
                return False
            return True

        if handed is None or told({}) or any(_holds(each, code, held) for each in _within(instance)):
            return held
        return held._replace(defaults=kept, found_by=tuple(name for name in kept if not told(
            {other: value for other, value in kept.items() if other != name})))

    if isinstance(step, types.FunctionType):
        return {step.__code__: taken(step, handed, None, "")}
    held: dict[types.CodeType, Taken] = {}
    if not isinstance(step, type):
        return held
    counts: dict[str, int | None] = {} if handed is None else {**_TAKE_ROWS, "__call__": handed}
    for kind in step.__mro__:
        for name, member in vars(kind).items():
            if name in ("__call__", *_TAKE_ROWS) and isinstance(member, types.FunctionType):
                held[member.__code__] = taken(member, counts.pop(name, None), step, name)
    return held


def _is_step(value, code: types.CodeType, taken: Taken) -> bool:
    """Whether `value` is the data step whose read runs `code`: its function, bound or not; or, of a method, a
    class it is found on, or an instance of one."""
    if isinstance(value, types.MethodType):
        value = value.__func__
    if isinstance(value, types.FunctionType):
        return value.__code__ is code
    found = None if taken.kind is None else inspect.getattr_static(
        value if isinstance(value, type) else type(value), taken.name, None)
    return isinstance(found, types.FunctionType) and found.__code__ is code


def _within(value):
    """What code handed `value` may take out of it: what a container, a binding, a library's wrapper, or a
    class, a module or an object of the user's holds. A user's function is walked for itself, its closure and
    defaults with it."""
    if isinstance(value, Mapping):
        return (*value, *value.values())
    if isinstance(value, list | tuple | set | frozenset | collections.deque):
        return tuple(value)
    if isinstance(value, functools.partial):
        return (value.func, *value.args, *value.keywords.values())
    if isinstance(value, types.MethodType):
        return (value.__self__,)
    if isinstance(value, staticmethod | classmethod):
        return (value.__func__,)
    if isinstance(value, type | types.ModuleType):
        own = _sources.own_source(value.__module__) if isinstance(value, type) else _own_module(value)
        return tuple(vars(value).values()) if own else ()
    if isinstance(value, types.FunctionType):
        named = () if _sources.own_source(value.__module__) else (
            *_sources.closed_over(value).values(), *(value.__defaults__ or ()),
            *(value.__kwdefaults__ or {}).values())
        return (*named, *vars(value).values())
    if _sources.own_source(type(value).__module__) or isinstance(value, types.SimpleNamespace):
        return _attributes(value)
    return (_sources.instance_dict(value).get("__wrapped__"),)


def _own_module(module: types.ModuleType) -> bool:
    return _sources.own_source(module.__name__) or _sources.own_namespace(module)


def _attributes(value):
    """What an object holds, by its own namespace and by the slots its classes made, read where Python keeps
    each, so none of the class's code runs."""
    held = [*_sources.instance_dict(value).values()]
    for member in (each for kind in type(value).__mro__ if "__slots__" in vars(kind)
                   for each in vars(kind).values() if isinstance(each, types.MemberDescriptorType)):
        with contextlib.suppress(AttributeError):  # A slot nothing set.
            held.append(member.__get__(value))
    return tuple(held)


def _holds(value, code: types.CodeType, taken: Taken) -> bool:
    """Whether `value`, or anything within it (`_within`), is the data step whose read runs `code`, or finds
    one by itself (`_FINDS`, or what gives the names of the code that calls it: `vars`, `globals`)."""
    met: set[int] = set()
    left = [value]
    while left:
        each = left.pop()
        if id(each) in met:
            continue
        met.add(id(each))
        if _is_step(each, code, taken) or any(each is finds for finds in (*_FINDS, vars, globals)):
            return True
        left += _within(each)
    return False


_TAKES: Mapping[str, Callable[[int], tuple[int, int]]] = {
    **dict.fromkeys(("BUILD_TUPLE", "BUILD_LIST", "BUILD_SET", "BUILD_STRING"), lambda count: (count, 1)),
    "BUILD_MAP": lambda count: (2 * count, 1), "BUILD_CONST_KEY_MAP": lambda count: (count + 1, 1),
    **dict.fromkeys(("BINARY_OP", "BINARY_SUBSCR", "COMPARE_OP", "IS_OP", "CONTAINS_OP"), lambda _: (2, 1)),
    **dict.fromkeys(("POP_TOP", "POP_ITER", "RETURN_VALUE", "POP_JUMP_IF_TRUE", "POP_JUMP_IF_FALSE",
                     "POP_JUMP_IF_NONE", "POP_JUMP_IF_NOT_NONE", "STORE_DEREF", "STORE_GLOBAL",
                     "STORE_NAME"), lambda _: (1, 0)),
    **dict.fromkeys(("GET_ITER", "TO_BOOL", "UNARY_NOT", "UNARY_NEGATIVE", "UNARY_INVERT", "FORMAT_SIMPLE",
                     "CONVERT_VALUE", "MAKE_FUNCTION", "CALL_INTRINSIC_1"), lambda _: (1, 1)),
    **dict.fromkeys(("LIST_APPEND", "SET_ADD", "LIST_EXTEND", "SET_UPDATE", "DICT_UPDATE", "DICT_MERGE"),
                    lambda _: (1, 0)),
    "MAP_ADD": lambda _: (2, 0), "STORE_ATTR": lambda _: (2, 0), "STORE_SUBSCR": lambda _: (3, 0),
    "BINARY_SLICE": lambda _: (3, 1), "UNPACK_SEQUENCE": lambda count: (1, count),
    "RAISE_VARARGS": lambda count: (count, 0), "FOR_ITER": lambda _: (0, 1),
    "FORMAT_VALUE": lambda flags: (2 if flags & 4 else 1, 1), "BUILD_SLICE": lambda count: (count, 1),
    "UNPACK_EX": lambda counts: (1, (counts & 0xFF) + 1 + (counts >> 8)),
    "LOAD_SUPER_ATTR": lambda flags: (3, 1 + (flags & 1)), "MATCH_CLASS": lambda _: (3, 1),
    "CALL_FUNCTION_EX": lambda flags: (4 if sys.version_info >= (3, 14) or flags & 1 else 3, 1),
    **dict.fromkeys(("FORMAT_WITH_SPEC", "SET_FUNCTION_ATTRIBUTE", "CALL_INTRINSIC_2"), lambda _: (2, 1)),
    **dict.fromkeys(("LOAD_CLOSURE", "LOAD_BUILD_CLASS", "LOAD_ASSERTION_ERROR", "LOAD_COMMON_CONSTANT",
                     "LOAD_LOCALS", "GET_LEN", "MATCH_MAPPING", "MATCH_SEQUENCE", "MATCH_KEYS"),
                    lambda _: (0, 1)),
    **dict.fromkeys(("YIELD_VALUE", "GET_YIELD_FROM_ITER", "GET_AWAITABLE", "LOAD_FROM_DICT_OR_DEREF",
                     "LOAD_FROM_DICT_OR_GLOBALS"), lambda _: (1, 1)),
    **dict.fromkeys(("BEFORE_WITH", "LOAD_SPECIAL"), lambda _: (1, 2)),
    "STORE_SLICE": lambda _: (4, 0), "DELETE_SUBSCR": lambda _: (2, 0), "DELETE_ATTR": lambda _: (1, 0),
    **dict.fromkeys(("NOP", "RESUME", "CACHE", "EXTENDED_ARG", "NOT_TAKEN", "MAKE_CELL", "COPY_FREE_VARS",
                     "DELETE_FAST", "DELETE_DEREF", "DELETE_NAME", "DELETE_GLOBAL", "SETUP_ANNOTATIONS",
                     "KW_NAMES", "JUMP_FORWARD", "JUMP_BACKWARD",
                     "JUMP_BACKWARD_NO_INTERRUPT"), lambda _: (0, 0)),
}
"""What each instruction that names no value takes off the stack and leaves on it, by its argument."""

_JUMPS = frozenset((*dis.hasjrel, *dis.hasjabs))
_ENDS = frozenset(("JUMP_FORWARD", "JUMP_BACKWARD", "JUMP_BACKWARD_NO_INTERRUPT", "RETURN_VALUE",
                   "RETURN_CONST", "RAISE_VARARGS", "RERAISE", "RETURN_GENERATOR"))
"""The instructions the next one does not follow."""


def _stored(instruction: dis.Instruction) -> tuple[str, ...]:
    """The locals a store instruction stores, one that stores and loads its first."""
    named = instruction.argval
    if isinstance(named, str):
        return (named,)
    return tuple(named)[:1] if "LOAD_FAST" in instruction.opname else tuple(named)


def _stores(instructions: Sequence[dis.Instruction]) -> Counter[str]:
    """How often code stores each of its locals, but the two stores, past a comprehension and past a failure
    in it, that put back a local it set aside to run within the function (`LOAD_FAST_AND_CLEAR`)."""
    stores = Counter(name for each in instructions
                     if "STORE_FAST" in each.opname or each.opname == "STORE_DEREF" for name in _stored(each))
    stores.subtract(each.argval for each in instructions for _ in range(2)
                    if each.opname == "LOAD_FAST_AND_CLEAR")
    return stores


class _Walk:
    """One walk of a code object's instructions (`annotation_reads`), over the names its function reads,
    `strict` where a read by a computed name of a value nothing names is told apart; `received` says whether
    any was of what a method is called on.

    The data `steps` the code is reached from that read annotations by their own defaults are followed too,
    from where the code names one or a value that holds it (`_named_again`): called again with another value
    for such a default, one would read annotations no read here names. So its function is called by its name
    alone, each argument held to the parameter it takes (`_called_again`); its class, and an instance of it,
    are not called, and are asked for what is no way to it (`_leads_out`); and any other use of them, or of
    what finds one by itself (`_FINDS`), is told apart."""

    def __init__(self, code: types.CodeType, globals_: Mapping[str, object], cells: Mapping[str, object],
                 given: Mapping[str, _Slot], *, strict: bool, steps: Rows):
        self.code, self.globals, self.cells = code, globals_, cells
        self.strict, self.received = strict, False
        self.fields: set[str] = set()
        self.steps = {step: taken for step, taken in steps.items() if taken.found_by}
        self.stack: list[_Slot] = []
        self.reads: list[Read] = []
        self.imports: list[_imported.Import] = []
        self.walked: list[types.ModuleType] = []
        self.readers = _readers()
        self.instructions = list(dis.get_instructions(code))
        # A name the code stores once holds what that one store gave it wherever it is read; an argument
        # holds what its caller gave it.
        self.stores = _stores(self.instructions)
        self.arguments = frozenset(code.co_varnames[:code.co_argcount + code.co_kwonlyargcount
                                                    + bool(code.co_flags & inspect.CO_VARARGS)
                                                    + bool(code.co_flags & inspect.CO_VARKEYWORDS)])
        self.locals: dict[str, _Slot] = dict(given)

    def walk(self) -> list[Read]:
        keywords: tuple[str, ...] = ()
        # The stack each jump ahead arrives with, by where it lands; a jump back finds it as its loop began.
        arriving: dict[int, list[_Slot]] = {}
        follows = True
        for each in self.instructions:
            if (arrived := arriving.pop(each.offset, None)) is not None:
                self._met(arrived, follows=follows)
            elif not follows:
                # A handler of an exception, whose own places name nothing.
                self.stack = []
            follows = each.opname not in _ENDS
            if each.opcode in _JUMPS and each.argval > each.offset:
                self._jumped(each, arriving)
            if each.opname == "KW_NAMES":
                keywords = each.argval
            elif each.opname in ("CALL", "CALL_KW"):
                if each.opname == "CALL_KW":
                    names = self._popped()
                    keywords = tuple(map(str, names.value)) if isinstance(names, _Known) and isinstance(
                        names.value, tuple) else ()
                self._called(each.arg or 0, keywords)
                keywords = ()
            else:
                self._stepped(each)
        return self.reads

    def _jumped(self, each: dis.Instruction, arriving: dict[int, list[_Slot]]) -> None:
        """Keep the stack a jump ahead arrives with, met with any other's that lands there."""
        moved = dis.stack_effect(each.opcode, each.arg, jump=True)
        stack = [*self.stack, *[None] * moved] if moved >= 0 else self.stack[:moved]
        held, self.stack = self.stack, stack
        if each.argval in arriving:
            self._met(arriving[each.argval], follows=True)
        arriving[each.argval], self.stack = self.stack, held

    def _met(self, arrived: list[_Slot], *, follows: bool) -> None:
        """The stack where paths meet: what each holds alike, and values nothing names where they differ."""
        if not follows:
            self.stack = arrived
            return
        for at, (own, other) in enumerate(zip(self.stack, arrived, strict=False)):
            if own is other:
                continue
            if isinstance(own, _Known) and isinstance(other, _Known) and own.value is other.value:
                self.stack[at] = own._replace(received=own.received or other.received)
                continue
            self._used(own), self._used(other)
            self.stack[at] = None

    def _popped(self) -> _Slot:
        return self.stack.pop() if self.stack else None

    def _lost(self, count: int) -> None:
        """The top `count` places as values nothing names, a reader among them read apart from its call."""
        for at in range(max(0, len(self.stack) - count), len(self.stack)):
            self._used(self.stack[at])
            self.stack[at] = None

    def _used(self, slot: _Slot) -> None:
        """`slot` handed on, past what the walk follows: a reader may be asked of anything, and a namespace
        may give up its every value."""
        reads = (*self.readers, *((*_LOOKS, *_IMPORTS) if self.strict else ()))
        if isinstance(slot, _Known) and self._among(slot.value, reads):
            raise Unattributed(f"{slot.spelled} handed on rather than called")
        if self._leads_again(slot):
            raise Unattributed(f"{_spelled(slot)}, which leads to the step, handed on")
        self._refuse_folder(slot)
        self._whole(slot)
        if isinstance(slot, _Lookup):
            slot = slot.names
        if isinstance(slot, _Namespace):
            self._taken(slot.of, slot.spelled, _held_by)

    def _whole(self, slot: _Slot) -> None:
        """A loaded module of the user's that the code imports, used but by an attribute it names: any name of
        it may be read (`*`)."""
        module = _value(slot)
        if (isinstance(slot, _Known) and slot.imported and isinstance(module, types.ModuleType)
                and _sources.own_source(module.__name__)):
            self.imports.append(_imported.Import(module.__name__, ("*",)))

    def _refuse_folder(self, slot: _Slot) -> None:
        """A package of no file, of the user's, used but by an attribute the code names: it holds no code, and
        which of its modules that use reaches nothing says."""
        module = _value(slot)
        if self.strict and (_imported.folder(slot.name) if isinstance(slot, _Unloaded) else
                            isinstance(module, types.ModuleType) and _sources.own_namespace(module)):
            raise Unattributed(f"{_spelled(slot)}, a package of no file, whose modules it takes by no name")

    @staticmethod
    def _among(value, functions: tuple[Callable, ...]) -> bool:
        """Whether `value` is one of `functions`, told by identity: a user's own equality or hash is no code
        a statement runs."""
        return any(value is function for function in functions)

    def _stepped(self, each: dis.Instruction) -> None:
        name = each.opname
        if name in ("LOAD_CONST", "LOAD_SMALL_INT", "RETURN_CONST"):
            self.stack.append(_Known(each.argval, repr(each.argval)))
        elif name in ("LOAD_GLOBAL", "LOAD_NAME"):
            # Python 3.12 puts a call's empty place below the name it calls, later ones above it.
            empty = [_NULL] if name == "LOAD_GLOBAL" and each.arg is not None and each.arg & 1 else []
            self.stack += [*empty, self._global(each.argval)]
        elif name == "LOAD_DEREF":
            known = each.argval in self.cells
            self.stack.append(self._named_again(_Known(self.cells[each.argval], each.argval)) if known else
                              self.locals.get(each.argval))
        elif name.startswith("LOAD_FAST"):
            names = (each.argval,) if isinstance(each.argval, str) else each.argval
            self.stack += [self.locals.get(held) for held in names]
        elif name.startswith("STORE_FAST"):
            self._stores(each)
        elif name == "LOAD_ATTR":
            self._attribute(each)
        elif name == "PUSH_NULL":
            self.stack.append(_NULL)
        elif name == "IMPORT_NAME":
            taken, level = _value(self._popped()), _value(self._popped())
            assert isinstance(level, int) and (taken is None or isinstance(taken, tuple))
            full = _imported.named(each.argval, level, _imported.package(self.globals))
            self.stack.append(None if full is None else self._imports(
                _imported.Import(full, tuple(taken or ())), full if taken else full.partition(".")[0]))
        elif name == "IMPORT_FROM":
            self.stack.append(self._held(self.stack[-1] if self.stack else None, each.argval))
        elif name == "COPY":
            self.stack.append(self.stack[-each.arg] if each.arg and len(self.stack) >= each.arg else None)
        elif name == "SWAP":
            if each.arg and len(self.stack) >= each.arg:
                self.stack[-1], self.stack[-each.arg] = self.stack[-each.arg], self.stack[-1]
            else:
                self._lost(len(self.stack))
        else:
            self._computed(each)

    def _computed(self, each: dis.Instruction) -> None:
        """An instruction that names nothing: what it takes is used, and what it leaves is computed. One of no
        stated shape (`_TAKES`) may touch any place."""
        shape = _TAKES.get(each.opname)
        if each.opname == "END_FOR":
            del self.stack[dis.stack_effect(each.opcode, each.arg):]
            return
        if shape is None:
            self._lost(len(self.stack))
            left = len(self.stack) + dis.stack_effect(each.opcode, each.arg, jump=False)
            self.stack = [None] * max(0, left)
            return
        takes, leaves = shape(each.arg or 0)
        if each.opname == "LOAD_SUPER_ATTR" and self.steps:
            self._above(each.argval)
            self.stack[len(self.stack) - takes:] = [None] * takes
        sets = each.opname in ("STORE_ATTR", "DELETE_ATTR")
        if sets and self.stack and isinstance(self.stack[-1], Receiver):
            # An instance whose own attribute is set is handed to nothing.
            self.stack[-1] = None
        subscript = each.opname == "BINARY_SUBSCR" or (each.opname == "BINARY_OP" and each.argrepr == "[]")
        if subscript or each.opname == "CONTAINS_OP":
            # `names[key]`, or `key in names`.
            above, below = self._popped(), self._popped()
            names, key = (below, above) if subscript else (above, below)
            found = _ROW if names is _ROW else None
            if isinstance(names, _Namespace):
                found = self._looked(names, key)
            else:
                self._used(names), self._used(key)
            self.stack.append(found if subscript else None)
            return
        if (each.opname in ("GET_ITER", "FOR_ITER", "UNPACK_SEQUENCE") and self.stack
                and self.stack[-1] is _ROW):
            # What iterating a row's values gives is theirs.
            del self.stack[len(self.stack) - takes:]
            self.stack += [_ROW] * leaves
            return
        if each.opname != "POP_TOP":
            self._lost(takes)
        for _ in range(takes):
            self._popped()
        self.stack += [None] * leaves

    def _imports(self, asked: _imported.Import, left: str) -> _Slot:
        """The module `left` that an import (`asked`) leaves, where something has loaded it: none is imported
        to be read. One of the user's nothing has loaded is a package whose attributes may be its modules
        (`_Unloaded`), or none."""
        self.imports.append(asked)
        users = _imported.users(asked.module)
        if users and self.strict:
            self._followed(asked)
        if (module := sys.modules.get(left)) is not None:
            return _Known(module, left, imported=True)
        return self._unloaded(left) if users else None

    def _followed(self, asked: _imported.Import) -> None:
        """The modules of the user's that `asked` gives, where what they run may read annotations, or call a
        step of `steps` with values of its own: each is walked as something loaded it (`walked`), and told
        apart where nothing has. Their files say where neither may be."""
        steps = {code.co_filename for code in self.steps}
        if not _imported.reaches([asked], steps, _READ_BY | _FOUND_BY if steps else _READ_BY):
            return
        within = [*filter(_imported.there, (f"{asked.module}.{taken}" for taken in asked.taken))]
        whole = [asked.module] if not asked.taken or len(within) < len(asked.taken) else []
        for name in filter(_imported.there, (*within, *whole)):
            if name not in sys.modules:
                raise Unattributed(f"{name}, a module of the user's nothing has loaded, which may read "
                                   "annotations or call the step")
            self.walked.append(sys.modules[name])

    @staticmethod
    def _unloaded(name: str) -> _Unloaded | None:
        return _Unloaded(name) if _imported.folders(name) is not None else None

    def _imports_by(self, function: _Known, given: Mapping[str, _Slot]) -> _Slot:
        """The module that a call of one of Python's functions that import by a name (`_IMPORTS`) gives, its
        arguments `given` by their names; refused where the code computes one that says which."""
        name, whole, taken = _named(given.get("name")), function.value is _IMPORTS[0], ()
        if whole:
            level = len(name or "") - len((name or "").lstrip("."))
            within = _named(given.get("package"))
        else:
            level = _value(given["level"]) if "level" in given else 0
            within = _package(given.get("globals"))
            if "fromlist" in given:
                taken = _strings(given["fromlist"])
        if name is None or taken is None or not isinstance(level, int) or (level and within is None):
            if self.strict:
                raise Unattributed(f"{function.spelled}({_spelled(given.get('name'))}), a module it imports "
                                   "by a name it computes")
            return None
        full = _imported.named(name.lstrip(".") if whole else name, level, within or "")
        if full is None:
            return None
        return self._imports(_imported.Import(full, taken),
                             full if whole else _imports.returned(name, full, taken))

    def _global(self, name: str) -> _Slot:
        if name in self.globals:
            return self._named_again(_Known(self.globals[name], name))
        if hasattr(builtins, name):
            return self._named_again(_Known(getattr(builtins, name), name))
        if self.steps:
            raise Unattributed(f"{name}, which names nothing yet")
        return None

    def _named_again(self, slot: _Known) -> _Known:
        """`slot`, a value the code names, told apart where it holds a step (`steps`) or what finds one by
        itself (`_holds`): but a step's function or class, a module of the user's, `vars` and `globals`, whose
        every use is told instead."""
        value = slot.value
        used = isinstance(value, types.FunctionType | type | types.ModuleType) and self._leads_again(slot)
        if not used and value is not vars and value is not globals and any(
                _holds(value, code, taken) for code, taken in self.steps.items()):
            raise Unattributed(f"{slot.spelled}, which may call the step with values of its own")
        return slot

    def _leads_again(self, slot: _Slot) -> bool:
        """Whether `slot` is a step (`steps`), its class, an instance of it, or a module that may hold it."""
        held = _value(slot)
        if isinstance(held, types.ModuleType):
            return bool(self.steps) and _own_module(held)
        return any(_is_step(held, code, taken) for code, taken in self.steps.items())

    def _leads_out(self, slot: _Slot, name: str) -> bool:
        """Whether the attribute `name` of `slot` may be a step (`steps`) or lead to one: of its function,
        its class or an instance, any that is one or holds it, and Python's own but what says what it is
        (`_ABOUT`); of anything else but a row, what leads out of it (`_OUT`)."""
        if not self.steps or slot is _ROW:
            return False
        held = _value(slot)
        if isinstance(held, types.ModuleType) or not self._leads_again(slot):
            return name in _OUT
        if name.startswith("__") and name.endswith("__"):
            return name not in _ABOUT
        found = inspect.getattr_static(held, name, None)
        return any(_holds(found, code, taken) for code, taken in self.steps.items())

    def _called_again(self, step: _Known, positional: Sequence[_Slot], named: Mapping[str, _Slot]) -> None:
        """A call of a step's function by its name (`steps`), told apart where it hands a parameter whose
        default the step's reads are found by another value, but a row, or a plain one, which has none."""
        assert isinstance(step.value, types.FunctionType)
        code = step.value.__code__
        taken = self.steps[code]
        handed = {**dict(zip(code.co_varnames[:code.co_argcount], positional, strict=False)), **named}
        for name in taken.found_by:
            slot = handed.get(name, _ROW)
            if not (slot is _ROW or _plain(slot) or (
                    isinstance(slot, _Known) and slot.value is taken.defaults[name])):
                raise Unattributed(f"{name}, which {step.spelled} is called again with")

    def _above(self, name: str) -> None:
        """What `super()` finds by `name`, past the class it is given (below the instance on the stack), told
        apart where that may be a step's method, by that name or another."""
        past = _value(self.stack[-2]) if len(self.stack) > 1 else None
        for code, taken in self.steps.items():
            order = () if taken.kind is None else taken.kind.__mro__
            after = order[order.index(past) + 1:] if past in order else order
            found = next((vars(kind)[name] for kind in after if name in vars(kind)), None)
            if _holds(found, code, taken):
                raise Unattributed(f"super().{name}, which may be the step")

    def _stores(self, each: dis.Instruction) -> None:
        for name in _stored(each):
            value = self._popped()
            if value is not None and self.stores[name] == 1 and name not in self.arguments:
                self.locals[name] = value
            else:
                self._used(value)
        if "LOAD_FAST" in each.opname:
            self.stack.append(self.locals.get(each.argval[1]))

    def _held(self, slot: _Slot, name: str) -> _Slot:
        """The attribute `name` of `slot`, but its annotations: its attributes by name, its class, or, of a
        module or a class the code names, what stands there."""
        spelled = f"{_spelled(slot)}.{name}"
        if self._leads_out(slot, name):
            raise Unattributed(f"{spelled}, which may lead to the step")
        if name == "__dict__":
            return self._namespace(slot, spelled)
        if name == "__class__":
            kind = _class(slot)
            own = kind is not None and inspect.getattr_static(kind, name) is _CLASS
            return self._kind(slot, spelled) if own else None
        if isinstance(slot, _Unloaded):
            self.imports.append(_imported.Import(slot.name, (name,)))
            return self._unloaded(f"{slot.name}.{name}")
        if isinstance(slot, Receiver):
            held = slot.fields.held
            return (self._named_again(_Known(held[name], spelled, received=True, field=name))
                    if name in held else None)
        if not isinstance(slot, _Known):
            return None
        if not isinstance(slot.value, types.ModuleType | type):
            held = _sources.frozen_fields(slot.value)
            return (self._named_again(slot._replace(value=held[name], spelled=spelled))
                    if name in held else None)
        if isinstance(slot.value, types.ModuleType):
            self._of_package(slot.value, name, imported=slot.imported)
        found = inspect.getattr_static(slot.value, name, None)
        if found is None or (isinstance(slot.value, type) and isinstance(found, _Descriptor)):
            return None
        return self._named_again(slot._replace(value=found, spelled=spelled))

    def _of_package(self, module: types.ModuleType, name: str, *, imported: bool) -> None:
        """The attribute `name` of a loaded package of no file, or of a loaded package of the user's that the
        code `imported`, which may be a module of its folder."""
        if _sources.own_namespace(module) or (imported and "__path__" in vars(module)
                                              and _sources.own_source(module.__name__)):
            self.imports.append(_imported.Import(module.__name__, (name,)))

    @staticmethod
    def _kind(slot: _Slot, spelled: str) -> _Known | None:
        """The class of `slot`, a value the code names or the instance a method is called on."""
        kind = _class(slot)
        return None if kind is None else _Known(kind, spelled, _received(slot), field=_field(slot))

    def _attribute(self, each: dis.Instruction) -> None:
        held, name, found = self._popped(), each.argval, None
        if isinstance(held, _Namespace):
            if name in ("get", "__getitem__", "pop", "setdefault"):
                found = _Lookup(held)
            else:
                self._used(held)
        elif name in _NAMES:
            self._read(held, f"{_spelled(held)}.{name}", name, getattr)
        elif name == "__getattribute__" and not self._leads_out(held, name):
            # Of a class, called with what it looks in and the name (`type.__getattribute__(X, name)`).
            found = _Known(getattr, f"{_spelled(held)}.{name}")
        else:
            if not (self._leads_again(held) or isinstance(held, _Unloaded)
                    or isinstance(_value(held), types.ModuleType)):
                self._used(held)
            found = _ROW_METHOD if held is _ROW and name in _OF_ROWS else self._held(held, name)
        # Called at once, it leaves a second place for the object it is a method of, or an empty one.
        self.stack += [found, _NULL] if each.arg is not None and each.arg & 1 else [found]

    def _read(self, slot: _Slot, spelled: str, name: str, look: Callable) -> None:
        """A read of `slot`'s annotations by `name`, answered by the lookup the code makes (`look`), and by
        no other: a static one makes none. What makes them, or keeps them made, is no answer a statement
        holds, as it differs before one is asked and after."""
        self._asks(slot)
        if name != ANNOTATIONS:
            raise Unattributed(f"{spelled}, what makes annotations or keeps them made")
        if isinstance(slot, Receiver):
            # What an instance answers: what a class of it holds itself (Python 3.14 keeps them so for a class
            # whose module writes them as strings), None where none does.
            held = _sources.on_class(slot.kind, ANNOTATIONS)
            self.reads.append(Read(spelled, lambda: held))
        elif isinstance(slot, _Known):
            self.reads.append(Read(spelled, functools.partial(look, slot.value, name)))
        else:
            raise Unattributed(f"{spelled}, of a value it does not name")

    def _asks(self, *slots: _Slot) -> None:
        """A read of annotations asked of `slots`: whether of what a method is called on, and by which of its
        fields."""
        self.received |= any(map(_received, slots))
        self.fields |= {field for field in map(_field, slots) if field is not None}

    def _taken(self, slot: _Slot, spelled: str, look: Callable) -> None:
        """A take by `look` of an attribute the walk does not know the name of, or of every one: a read of the
        value's annotations, or of what makes them, where it has any."""
        self._asks(slot)
        if slot is _ROW:
            return
        if self._leads_again(slot):
            raise Unattributed(f"{spelled}, by a name it computes, which may be the step")
        self._refuse_folder(slot)
        self._whole(slot)
        if isinstance(slot, Receiver):
            if (held := _sources.on_class(slot.kind, ANNOTATIONS)) is not None:
                self.reads.append(Read(f"{spelled}, by any name", lambda: held))
        elif not isinstance(slot, _Known):
            if self.strict:
                raise Unattributed(f"{spelled}, by a name it computes, of a value it does not name")
        elif _annotates(slot.value):
            if look in (_static, _held_by) and _provider(slot.value) is not None:
                # One of the names it may find is what makes them, whose answer differs once it is asked.
                raise Unattributed(f"{spelled}, by any name, what makes annotations among them")
            self.reads.append(Read(f"{spelled}, by any name",
                                   functools.partial(look, slot.value, ANNOTATIONS)))

    def _namespace(self, slot: _Slot, spelled: str) -> _Slot:
        """`slot`'s attributes by name, where they may hold its annotations: a class's or a module's do, an
        instance's or a row's never."""
        if isinstance(slot, _Known):
            holds = isinstance(slot.value, type | types.ModuleType)
        else:
            holds = not (slot is _ROW or isinstance(slot, Receiver))
        return _Namespace(slot if isinstance(slot, _Known) else None, spelled) if holds else None

    def _looked(self, names: _Namespace, key: _Slot) -> _Known | None:
        """`key` looked up in `names`: the annotations as the namespace holds them, which makes none; or what
        stands there, where that may be a step."""
        name = _named(key)
        if not isinstance(key, _Known):
            self._taken(names.of, f"{names.spelled}[...]", _held_by)
        elif name in _NAMES:
            self._read(names.of, f"{names.spelled}[{name!r}]", str(name), _held_by)
        elif names.of is not None and name is not None:
            if isinstance(names.of.value, types.ModuleType):
                self._of_package(names.of.value, name, imported=names.of.imported)
            if self.steps:
                return self._named_again(_Known(_held_by(names.of.value, name), f"{names.spelled}[{name!r}]"))
        return None

    def _called(self, count: int, keywords: tuple[str, ...]) -> None:
        arguments = [self._popped() for _ in range(count)][::-1]
        places = [self._popped(), self._popped()]
        function = next((slot for slot in places if slot is _ROW_METHOD
                         or isinstance(slot, _Known | _Lookup)), None)
        asked = isinstance(function, _Known) and self._among(function.value, (vars, type, *_BY_NAME, *_ASKS))
        for slot in arguments:
            # Asked for what it is, or for what it holds by a name, it is handed to nothing.
            if not (asked and self._leads_again(slot)):
                self._used(slot)
        positional = arguments[:count - len(keywords)]
        if self.steps:
            for slot in filter(self._leads_again, places):
                if not (isinstance(slot, _Known) and isinstance(slot.value, types.FunctionType)):
                    raise Unattributed(f"{_spelled(slot)}, called again on an instance")
                self._called_again(slot, positional,
                                   dict(zip(keywords, arguments[len(positional):], strict=True)))
            if isinstance(function, _Known) and function.value is vars and not arguments:
                raise Unattributed("vars() of the code's own names, which may hold the step")
        first, second, *_ = [*positional, None, None]
        found = None
        if function is _ROW_METHOD:
            # What a row holds, or a plain default it is given.
            found = _ROW if all(slot is _ROW or _plain(slot) for slot in arguments) else None
        elif isinstance(function, _Lookup):
            found = self._looked(function.names, first)
        elif not isinstance(function, _Known):
            pass
        elif function.value is vars and arguments:
            found = self._namespace(first, f"vars({_spelled(first)})")
        elif function.value is globals:
            module = sys.modules.get(str(self.globals.get("__name__")))
            own = module is not None and vars(module) is self.globals
            if self.steps and not own:
                raise Unattributed("globals() of a module nothing loaded")
            found = _Namespace(_Known(module, "its module") if own else None, "globals()")
        elif self._among(function.value, _IMPORTS):
            found = self._imports_by(function, {
                **dict(zip(_IMPORT_TAKES[function.value is _IMPORTS[0]], positional, strict=False)),
                **dict(zip(keywords, arguments[len(positional):], strict=True))})
        elif function.value is type and len(arguments) == 1:
            found = self._kind(first, f"type({_spelled(first)})")
        elif self._among(function.value, _BY_NAME) and len(positional) > 1:
            found = self._by_name(function, first, second)
        elif self._among(function.value, _BY_NAME) or function.value is operator.attrgetter:
            # Bound to what it looks in (`X.__getattribute__(name)`), or to nothing yet.
            if any(_named(slot) in _NAMES or (self.strict and not isinstance(slot, _Known))
                   for slot in positional):
                raise Unattributed(f"{function.spelled}({_spelled(first)}), of a value it does not name")
        elif self._among(function.value, _OVER):
            found = _ROW if arguments and all(slot is _ROW for slot in arguments) else None
        elif self._among(function.value, _WHOLE):
            self._taken(first, f"{function.spelled}({_spelled(first)})",
                        _asked if function.value is inspect.getmembers else _static)
        elif self._among(function.value, self.readers):
            self._answered(function, arguments, keywords)
        self.stack.append(found)

    def _by_name(self, function: _Known, held: _Slot, name: _Slot) -> _Slot:
        """The attribute of `held` that `function` looks up by `name`, as an attribute the code names is."""
        spelled = f"{function.spelled}({_spelled(held)}, {_spelled(name)})"
        known = _named(name)
        if not isinstance(name, _Known):
            self._taken(held, spelled, _static if function.value is inspect.getattr_static else
                        hasattr if function.value is hasattr else _asked)
        elif known in _NAMES:
            assert callable(function.value)
            self._read(held, spelled, str(known), hasattr if function.value is hasattr else
                       functools.partial(_or_none, function.value))
        elif function.value is getattr and known is not None:
            return self._held(held, known)
        elif function.value is not hasattr and self._leads_out(held, str(known)):
            raise Unattributed(f"{spelled}, which may lead to the step")
        return None

    def _answered(self, function: _Known, arguments: list[_Slot], keywords: tuple[str, ...]) -> None:
        """A call of one of Python's readers, answered as the code calls it."""
        assert callable(function.value)
        self._asks(function, *arguments)
        given = [slot for slot in arguments if isinstance(slot, _Known)]
        if len(given) < len(arguments):
            raise Unattributed(f"{function.spelled} of a value it does not name")
        positional, named = given[:len(given) - len(keywords)], given[len(given) - len(keywords):]
        options = dict(zip(keywords, named, strict=True))
        spelled = ", ".join([*(slot.spelled for slot in positional),
                             *(f"{name}={slot.spelled}" for name, slot in options.items())])
        self.reads.append(Read(f"{function.spelled}({spelled})", functools.partial(
            function.value, *(slot.value for slot in positional),
            **{name: slot.value for name, slot in options.items()})))


def _spelled(slot: _Slot) -> str:
    if isinstance(slot, _Known | _Namespace):
        return slot.spelled
    if isinstance(slot, _Unloaded):
        return slot.name
    return "a row" if slot is _ROW else "itself" if isinstance(slot, Receiver) else "a value"


def _received(slot: _Slot) -> bool:
    """Whether `slot` is, or is found from, what a method is called on."""
    return isinstance(slot, Receiver) or (isinstance(slot, _Known) and slot.received)


def _field(slot: _Slot) -> str | None:
    """The field of what a method is called on that `slot` is found from (`_Known.field`)."""
    return slot.field if isinstance(slot, _Known) else None


_CLASS = vars(object)["__class__"]
"""What answers `x.__class__` with the class of `x`, of any class that does not answer otherwise itself."""


def _class(slot: _Slot) -> type | None:
    """The class of a value the code names, or of the instance a method is called on."""
    return type(slot.value) if isinstance(slot, _Known) else slot.kind if isinstance(slot, Receiver) else None


def _named(slot: _Slot) -> str | None:
    """The string a value the code names is, None of any other."""
    return slot.value if isinstance(slot, _Known) and isinstance(slot.value, str) else None


def _strings(slot: _Slot) -> tuple[str, ...] | None:
    """The strings of the sequence, or of the None, that the code names; None of any other value."""
    held = () if isinstance(slot, _Known) and slot.value is None else _value(slot)
    return tuple(map(str, held)) if isinstance(held, tuple | list) else None


def _package(slot: _Slot) -> str | None:
    """The package that relative imports start from by the globals `slot` holds, None of any other value."""
    held = slot.of.value if isinstance(slot, _Namespace) and slot.of is not None else _value(slot)
    if isinstance(held, types.ModuleType) and isinstance(slot, _Namespace):
        held = vars(held)
    return _imported.package(held) if isinstance(held, dict) else None


def _or_none(look: Callable, value, name: str):
    return look(value, name, None)


def _held_by(value, name: str):
    """What `value`'s own namespace holds by `name`, which makes none."""
    return vars(value).get(name)


def _static(value, name: str):
    """What a lookup of `name` that makes nothing finds of `value`."""
    return inspect.getattr_static(value, name, None)


def _asked(value, name: str):
    """What a lookup of `name` finds of `value`, where the code's own may be of another name: a failure is an
    answer, as one by another name meets none."""
    try:
        return getattr(value, name)
    except Exception as failed:
        return ("fails", type(failed).__qualname__)


def _value(slot: _Slot):
    """The value `slot` is, or the class of the instance a method is called on; None of any other."""
    return slot.kind if isinstance(slot, Receiver) else slot.value if isinstance(slot, _Known) else None


def _plain(slot: _Slot) -> bool:
    """Whether `slot` is a value the code names of a plain kind, which no class is."""
    return isinstance(slot, _Known) and type(slot.value) in (str, bytes, int, float, bool, type(None))


_HEAP = 1 << 9
"""CPython's flag of a class made as a program runs (`Py_TPFLAGS_HEAPTYPE`), a statement's among them."""


def _provider(value) -> Callable | None:
    """What makes `value`'s annotations as they are first read (`__annotate__`), itself not called: Python
    3.14's, of a function, a module or a class made as the program runs. None where nothing does."""
    if sys.version_info < (3, 14):
        return None
    if isinstance(value, type) and value.__flags__ & _HEAP:
        return value.__annotate__
    return value.__annotate__ if isinstance(value, types.FunctionType | types.ModuleType) else None


def _annotates(value) -> bool:
    """Whether `value` has annotations to answer with, found with none made: Python 3.14's provider, which
    makes them, is looked for and not called."""
    if isinstance(value, type | types.ModuleType | types.FunctionType):
        return _provider(value) is not None or bool(getattr(value, ANNOTATIONS, None))
    return bool(inspect.getattr_static(value, ANNOTATIONS, None))


def _nested(code: types.CodeType, given: Mapping[str, _Slot]
            ) -> Iterator[tuple[types.CodeType, Mapping[str, _Slot]]]:
    """`code` and the code nested in it, each with what it is `given` by name: its parameters', or those of
    the code around it that it closes over, but one any of them stores again."""
    stores = _stores(list(dis.get_instructions(code)))
    inner = [constant for constant in code.co_consts if isinstance(constant, types.CodeType)]
    given = {name: slot for name, slot in given.items() if not stores[name] and not any(
        each.opname == "STORE_DEREF" and each.argval == name
        for nested in inner if name in nested.co_freevars for each in dis.get_instructions(nested))}
    yield code, given
    for nested in inner:
        yield from _nested(nested, {name: slot for name, slot in given.items() if name in nested.co_freevars})


def _walks(function: types.FunctionType, cells: Mapping[str, object], receiver: Receiver | None,
           taken: Taken = UNTAKEN, steps: Rows = NO_STEPS, *, strict: bool) -> Iterator[_Walk]:
    """The walk of `function`'s code, then of each nested in it, given what its parameters take: a method's
    first what it is called on, and a data step's what its read hands it (`taken`)."""
    given: dict[str, _Slot] = {**{name: _Known(value, name) for name, value in taken.defaults.items()},
                               **dict.fromkeys(taken.rows, _ROW)}
    if receiver is not None and function.__code__.co_argcount:
        given[function.__code__.co_varnames[0]] = (
            receiver if receiver.instance else _Known(receiver.kind, "itself", received=True))
    for code, named in _nested(function.__code__, given):
        held = {name: cells[name] for name in code.co_freevars
                if name in function.__code__.co_freevars and name in cells}
        yield _Walk(code, function.__globals__, held, named, strict=strict, steps=steps)


def annotation_reads(function: types.FunctionType, cells: Mapping[str, object], *,
                     receiver: Receiver | None = None, taken: Taken = UNTAKEN, steps: Rows = NO_STEPS,
                     strict: bool = True) -> list[Read]:
    """Each read of annotations `function`'s code, and the code nested in it, makes, in their order, its
    closure's `cells` by name (`dew._sources.closed_over`), what it is called on `receiver`, where it is
    reached as a method, and its parameters as a data step's read hands them (`taken`), one of the `steps` it
    is reached from (`rows_of`); raised `Unattributed` where one is of a value the code does not name. Where
    not `strict`, one that may be only by a name the code computes, of a value nothing names, is none: a
    library's code, which its version states."""
    return code_reads(function, cells, receiver=receiver, taken=taken, steps=steps, strict=strict).annotations


class CodeReads(NamedTuple):
    """What a function's code reads (`code_reads`): of `annotations` (`annotation_reads`), and the modules it
    `imports`, by a statement, by a call of one of Python's functions that import by a name (`_IMPORTS`), or
    by an attribute of a package of no file (`dew._sources.own_namespace`), those of them `walked` as loaded
    (`_Walk._followed`)."""

    annotations: list[Read]
    imports: list[_imported.Import]
    walked: list[types.ModuleType]


def code_reads(function: types.FunctionType, cells: Mapping[str, object], *,
               receiver: Receiver | None = None, taken: Taken = UNTAKEN, steps: Rows = NO_STEPS,
               strict: bool = True) -> CodeReads:
    """`annotation_reads`, and what else the same code reads that no global of its function states."""
    for default in (*(function.__defaults__ or ()), *(function.__kwdefaults__ or {}).values()):
        if any(_holds(default, code, step) for code, step in steps.items() if step.found_by):
            raise Unattributed("a parameter whose default may call the step with values of its own")
    walks = [*_walks(function, cells, receiver, taken, steps, strict=strict)]
    return CodeReads([read for walk in walks for read in walk.walk()],
                     [each for walk in walks for each in walk.imports],
                     [each for walk in walks for each in walk.walked])


def reads_receiver(function: types.FunctionType, cells: Mapping[str, object], receiver: Receiver) -> bool:
    """Whether the method `function` reads annotations, or may by a name it computes, of what it is called on:
    one that does is stated for each class it is called on."""
    for walk in _walks(function, cells, receiver, strict=False):
        try:
            walk.walk()
        except Unattributed:
            return True
        if walk.received:
            return True
    return False


def fields_read(function: types.FunctionType, cells: Mapping[str, object], receiver: Receiver) -> set[str]:
    """The fields of what the method `function` is called on (`Receiver.fields`) that it reads annotations of,
    or of what stands in one."""
    read: set[str] = set()
    for walk in _walks(function, cells, receiver, strict=False):
        with contextlib.suppress(Unattributed):
            walk.walk()
        read |= walk.fields
    return read


def stated_annotation(annotation):
    """What an annotation read answers with, as a statement holds it: a class, a string or any other value
    as itself, so what the code does with it is stated with it; a generic form by its kind, its origin and
    its arguments, `typing.Annotated` by what it annotates and its metadata; a mapping, a list or a tuple of
    them as one of the same kind; and what `inspect` says a call takes by all it says of each parameter."""
    if type(annotation) is dict:
        return {name: stated_annotation(value) for name, value in annotation.items()}
    if type(annotation) is list:
        return [stated_annotation(value) for value in annotation]
    if type(annotation) is tuple:
        return tuple(map(stated_annotation, annotation))
    if isinstance(annotation, inspect.Signature):
        return ("signature", stated_annotation(annotation.return_annotation), *(
            (each.name, each.kind.name, each.default, stated_annotation(each.annotation))
            for each in annotation.parameters.values()))
    if isinstance(annotation, inspect.FullArgSpec):
        return ("argspec", *map(stated_annotation, annotation))
    if isinstance(annotation, typing.ForwardRef):
        return ("forward", annotation.__forward_arg__)
    if isinstance(annotation, types.GetSetDescriptorType):
        # What a static lookup finds where Python makes them on asking.
        return ("descriptor", annotation.__qualname__)
    origin, arguments = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is None:
        return annotation
    if origin is typing.Annotated:
        return ("annotated", stated_annotation(arguments[0]), *arguments[1:])
    form = type(annotation)
    return ("form", f"{form.__module__}.{form.__qualname__}", origin, *map(stated_annotation, arguments))


def mapping_orders(value, met: set[int] | None = None) -> Iterator[tuple]:
    """The keys of each mapping `value` holds, its containers and its objects' attributes looked through, in
    the order each iterates: what code that iterates one computes by, where a statement in no order
    (`dew._stated.config_key`) holds its entries alone. A set's order is its process's own, and none is
    given."""
    met = set() if met is None else met
    if id(value) in met or isinstance(value, type | types.ModuleType | types.FunctionType):
        return
    met.add(id(value))
    held: Iterable[object] = ()
    if isinstance(value, Mapping):
        yield tuple(value)
        held = value.values()
    elif isinstance(value, list | tuple):
        held = value
    else:
        held = _attributes(value)
    for each in held:
        yield from mapping_orders(each, met)
