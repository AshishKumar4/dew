"""The annotations a function's code reads (`annotation_reads`): `X.__annotations__`, by that name or one
looked up (`getattr(X, "__annotations__")`, `vars(X)["__annotations__"]`), and a call of one of Python's
readers (`typing.get_type_hints(X)`, `inspect.signature(X)`), each answered as the code reads it. What a
class's annotations are is no part of its code: Python 3.14 makes them when they are first read, any module
may assign or edit them, and a hint names what its module holds when it is read. So a statement of a user's
code (`dew._stated`) states what its code reads of them, and a class it reaches otherwise is never asked for
its own (rows 20995, 20996, 21003, 20997).

What a read is asked of is found in the function's bytecode, by a walk of its instructions that knows a value
where the code names one (a global, a closure's cell, a constant, a name assigned once from one, an attribute
of a module or a class) and nothing of any other. A read of a value it does not know is told apart
(`Unattributed`), never left out. Code that takes from a value it names an attribute by a name it computes
(`getattr(X, field)`), or its whole namespace (`vars(X).items()`), may take the annotations: they are stated,
where the value has any. Taken so from a value nothing names (`getattr(SCHEMAS[row["kind"]], field)`), they
may be any class's, and the read is told apart too, but from a data step's rows and what they hold, which are
data and no class (`rows_of`), and from what a method is called on (`getattr(self, name)`), where the
statement reaches it by the class it is called on (`Receiver`)."""

from __future__ import annotations

import builtins
import dis
import functools
import inspect
import operator
import sys
import types
import typing
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple, Protocol, runtime_checkable

ANNOTATIONS = "__annotations__"

_NAMES = frozenset((ANNOTATIONS, "__annotations_cache__", "__annotate__", "__annotate_func__"))
"""The names Python keeps annotations by, and from 3.14 what makes them."""


class Unattributed(ValueError):
    """An annotation read of a value the code does not name."""


class Read(NamedTuple):
    """One read of annotations a function's code makes: how it is `spelled`, and what `answers` it."""

    spelled: str
    answers: Callable[[], object]


def _readers() -> tuple[Callable, ...]:
    """Python's functions that answer with an object's annotations, of each module of them loaded, those of
    what a call of it takes among them."""
    named = {"typing": ("get_type_hints",),
             "inspect": ("get_annotations", "signature", "getfullargspec"),
             "annotationlib": ("get_annotations", "call_annotate_function"),
             "typing_extensions": ("get_type_hints", "get_annotations")}
    return tuple(reader for module, names in named.items() for name in names
                 if (reader := getattr(sys.modules.get(module), name, None)) is not None)


_BY_NAME: tuple[Callable, ...] = (getattr, hasattr, inspect.getattr_static)
"""Python's functions that look an attribute of a first argument up by a second."""

_WHOLE: tuple[Callable, ...] = (inspect.getmembers, inspect.getmembers_static)
"""Those that answer with every attribute of their argument."""

_LOOKS: tuple[Callable, ...] = (*_BY_NAME, *_WHOLE, vars, globals)
"""Those that look an attribute up, or give every one, of anything they are handed."""

_OF_ROWS = ("items", "keys", "values", "get", "copy")
"""The methods of a mapping that answer with what it holds, or with a default they are given."""

_OVER: tuple[Callable, ...] = (dict, list, tuple, sorted, enumerate, zip, reversed, iter, next)
"""Those that answer with what their arguments hold."""


class _Known(NamedTuple):
    """A value the code names, spelled as it names it; `received` where it is, or is found from, what a
    method is called on."""

    value: object
    spelled: str
    received: bool = False


class Receiver(NamedTuple):
    """What a method is called on: an instance of the class `kind`, or the class itself."""

    kind: type
    instance: bool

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


type _Slot = _Known | _Namespace | _Lookup | Receiver | _Mark | None
"""One place of the walk's stack: a value the code names, the class a method is called on among them, a
namespace or its lookup, the instance a method is called on, a call's empty place (`_NULL`), a data step's row
or what it holds (`_ROW`), a lookup in one (`_ROW_METHOD`), or a value it computes."""

_NULL, _ROW, _ROW_METHOD = _Mark(), _Mark(), _Mark()

type Rows = Mapping[types.CodeType, tuple[str, ...]]
"""The parameters that take a data step's rows, by their function's code (`rows_of`)."""

_TAKE_ROWS = ("__call__", "map", "random_map", "filter", "flat_map", "map_with_index",
              "random_map_with_index")
"""The methods a data step's rows are handed to, Dew's steps' and Grain's transforms'."""


def rows_of(step: Callable | type) -> Rows:
    """The parameters of the data step `step`, a function or a class, that the read running it hands its rows
    to: a function's that have no default, or those of the methods that take rows (`_TAKE_ROWS`) past the
    first."""
    def takes(function: types.FunctionType) -> tuple[str, ...]:
        count = function.__code__.co_argcount - len(function.__defaults__ or ())
        return function.__code__.co_varnames[:count]

    if isinstance(step, types.FunctionType):
        return {step.__code__: takes(step)}
    return {member.__code__: takes(member)[1:] for kind in (step.__mro__ if isinstance(step, type) else ())
            for name, member in vars(kind).items()
            if name in _TAKE_ROWS and isinstance(member, types.FunctionType)}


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
    any was of what a method is called on."""

    def __init__(self, code: types.CodeType, globals_: Mapping[str, object], cells: Mapping[str, object],
                 given: Mapping[str, _Slot], *, strict: bool):
        self.code, self.globals, self.cells = code, globals_, cells
        self.strict, self.received = strict, False
        self.stack: list[_Slot] = []
        self.reads: list[Read] = []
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
        reads = (*self.readers, *(_LOOKS if self.strict else ()))
        if isinstance(slot, _Known) and self._among(slot.value, reads):
            raise Unattributed(f"{slot.spelled} handed on rather than called")
        if isinstance(slot, _Lookup):
            slot = slot.names
        if isinstance(slot, _Namespace):
            self._taken(slot.of, slot.spelled, _held_by)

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
            self.stack.append(_Known(self.cells[each.argval], each.argval) if known else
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
            self._popped(), self._popped()
            module = sys.modules.get(each.argval if self._from(each) else each.argval.partition(".")[0])
            self.stack.append(None if module is None else _Known(module, each.argval))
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
        subscript = each.opname == "BINARY_SUBSCR" or (each.opname == "BINARY_OP" and each.argrepr == "[]")
        if subscript or each.opname == "CONTAINS_OP":
            # `names[key]`, or `key in names`.
            above, below = self._popped(), self._popped()
            names, key = (below, above) if subscript else (above, below)
            if isinstance(names, _Namespace):
                self._looked(names, key)
            else:
                self._used(names), self._used(key)
            self.stack.append(_ROW if subscript and names is _ROW else None)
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

    def _from(self, each: dis.Instruction) -> bool:
        """Whether an import names what it takes from its module (`from a.b import c`), whose module it then
        leaves, not the package it is in."""
        after = self.instructions[self.instructions.index(each) + 1]
        return after.opname == "IMPORT_FROM"

    def _global(self, name: str) -> _Known | None:
        if name in self.globals:
            return _Known(self.globals[name], name)
        return _Known(getattr(builtins, name), name) if hasattr(builtins, name) else None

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
        if name == "__dict__":
            return self._namespace(slot, spelled)
        if name == "__class__":
            kind = _class(slot)
            own = kind is not None and inspect.getattr_static(kind, name) is _CLASS
            return self._kind(slot, spelled) if own else None
        if not isinstance(slot, _Known) or not isinstance(slot.value, types.ModuleType | type):
            return None
        found = inspect.getattr_static(slot.value, name, None)
        if found is None or (isinstance(slot.value, type) and isinstance(found, _Descriptor)):
            return None
        return _Known(found, spelled, slot.received)

    @staticmethod
    def _kind(slot: _Slot, spelled: str) -> _Known | None:
        """The class of `slot`, a value the code names or the instance a method is called on."""
        kind = _class(slot)
        return None if kind is None else _Known(kind, spelled, _received(slot))

    def _attribute(self, each: dis.Instruction) -> None:
        held, name, found = self._popped(), each.argval, None
        if isinstance(held, _Namespace):
            if name in ("get", "__getitem__", "pop", "setdefault"):
                found = _Lookup(held)
            else:
                self._used(held)
        elif name in _NAMES:
            self._read(held, f"{_spelled(held)}.{name}", name, getattr)
        elif name == "__getattribute__":
            # Of a class, called with what it looks in and the name (`type.__getattribute__(X, name)`).
            found = _Known(getattr, f"{_spelled(held)}.{name}")
        else:
            self._used(held)
            found = _ROW_METHOD if held is _ROW and name in _OF_ROWS else self._held(held, name)
        # Called at once, it leaves a second place for the object it is a method of, or an empty one.
        self.stack += [found, _NULL] if each.arg is not None and each.arg & 1 else [found]

    def _read(self, slot: _Slot, spelled: str, name: str, look: Callable) -> None:
        """A read of `slot`'s annotations by `name`, answered by the lookup the code makes (`look`), and by
        no other: a static one makes none. What makes them, or keeps them made, is no answer a statement
        holds, as it differs before one is asked and after."""
        self.received |= _received(slot)
        if name != ANNOTATIONS:
            raise Unattributed(f"{spelled}, what makes annotations or keeps them made")
        if isinstance(slot, Receiver):
            held = _own_annotations(slot.kind)
            self.reads.append(Read(spelled, lambda: held))
        elif isinstance(slot, _Known):
            self.reads.append(Read(spelled, functools.partial(look, slot.value, name)))
        else:
            raise Unattributed(f"{spelled}, of a value it does not name")

    def _taken(self, slot: _Slot, spelled: str, look: Callable) -> None:
        """A take by `look` of an attribute the walk does not know the name of, or of every one: a read of the
        value's annotations, or of what makes them, where it has any."""
        self.received |= _received(slot)
        if slot is _ROW:
            return
        if isinstance(slot, Receiver):
            if (held := _own_annotations(slot.kind)) is not None:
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

    def _looked(self, names: _Namespace, key: _Slot) -> None:
        """`key` looked up in `names`: the annotations as the namespace holds them, which makes none."""
        name = _named(key)
        if not isinstance(key, _Known):
            self._taken(names.of, f"{names.spelled}[...]", _held_by)
        elif name in _NAMES:
            self._read(names.of, f"{names.spelled}[{name!r}]", str(name), _held_by)

    def _called(self, count: int, keywords: tuple[str, ...]) -> None:
        arguments = [self._popped() for _ in range(count)][::-1]
        places = [self._popped(), self._popped()]
        function = next((slot for slot in places if slot is _ROW_METHOD
                         or isinstance(slot, _Known | _Lookup)), None)
        for slot in arguments:
            self._used(slot)
        positional = arguments[:count - len(keywords)]
        first, second, *_ = [*positional, None, None]
        found = None
        if function is _ROW_METHOD:
            # What a row holds, or a plain default it is given.
            found = _ROW if all(slot is _ROW or _plain(slot) for slot in arguments) else None
        elif isinstance(function, _Lookup):
            self._looked(function.names, first)
        elif not isinstance(function, _Known):
            pass
        elif function.value is vars and arguments:
            found = self._namespace(first, f"vars({_spelled(first)})")
        elif function.value is globals:
            module = sys.modules.get(str(self.globals.get("__name__")))
            own = module is not None and vars(module) is self.globals
            found = _Namespace(_Known(module, "its module") if own else None, "globals()")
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
        return None

    def _answered(self, function: _Known, arguments: list[_Slot], keywords: tuple[str, ...]) -> None:
        """A call of one of Python's readers, answered as the code calls it."""
        assert callable(function.value)
        self.received |= any(map(_received, (function, *arguments)))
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
    return "a row" if slot is _ROW else "itself" if isinstance(slot, Receiver) else "a value"


def _received(slot: _Slot) -> bool:
    """Whether `slot` is, or is found from, what a method is called on."""
    return isinstance(slot, Receiver) or (isinstance(slot, _Known) and slot.received)


_CLASS = vars(object)["__class__"]
"""What answers `x.__class__` with the class of `x`, of any class that does not answer otherwise itself."""


def _class(slot: _Slot) -> type | None:
    """The class of a value the code names, or of the instance a method is called on."""
    return type(slot.value) if isinstance(slot, _Known) else slot.kind if isinstance(slot, Receiver) else None


def _named(slot: _Slot) -> str | None:
    """The string a value the code names is, None of any other."""
    return slot.value if isinstance(slot, _Known) and isinstance(slot.value, str) else None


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


def _own_annotations(kind: type):
    """What an instance of `kind` answers for its annotations: those a class of it holds itself, by the first,
    None where none does (Python 3.14 keeps them so for a class whose module writes them as strings)."""
    return next((vars(each)[ANNOTATIONS] for each in kind.__mro__ if ANNOTATIONS in vars(each)), None)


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
           rows: tuple[str, ...] = (), *, strict: bool) -> Iterator[_Walk]:
    """The walk of `function`'s code, then of each nested in it, given what its parameters take: a method's
    first what it is called on, and `rows` a data step's."""
    given: dict[str, _Slot] = dict.fromkeys(rows, _ROW)
    if receiver is not None and function.__code__.co_argcount:
        given[function.__code__.co_varnames[0]] = (
            receiver if receiver.instance else _Known(receiver.kind, "itself", received=True))
    for code, named in _nested(function.__code__, given):
        held = {name: cells[name] for name in code.co_freevars
                if name in function.__code__.co_freevars and name in cells}
        yield _Walk(code, function.__globals__, held, named, strict=strict)


def annotation_reads(function: types.FunctionType, cells: Mapping[str, object], *,
                     receiver: Receiver | None = None, rows: tuple[str, ...] = (),
                     strict: bool = True) -> list[Read]:
    """Each read of annotations `function`'s code, and the code nested in it, makes, in their order, its
    closure's `cells` by name (`dew._sources.closed_over`), what it is called on `receiver`, where it is
    reached as a method, and its parameters `rows` a data step's (`rows_of`); raised `Unattributed` where one
    is of a value the code does not name. Where not `strict`, one that may be only by a name the code
    computes, of a value nothing names, is none: a library's code, which its version states."""
    return [read for walk in _walks(function, cells, receiver, rows, strict=strict) for read in walk.walk()]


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
        declared = [vars(kind).get("__slots__", ()) for kind in type(value).__mro__]
        slots = [name for names in declared for name in ((names,) if isinstance(names, str) else names)]
        own = vars(value) if type(value).__dictoffset__ else {}
        held = (*own.values(), *(getattr(value, name, None) for name in slots))
    for each in held:
        yield from mapping_orders(each, met)
