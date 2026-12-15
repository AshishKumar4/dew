"""One statement of a user's code and the values it reads, as plain data equal in every process that holds an
equal value (`stated`): what a rung record's key holds of a model (`dew.training.rungs`), a program's trees as
its digest states them (`dew.nn.kernels.options.program_digest`) and what holds a data step's own code
(`dew.data.plan.StepIdentity`), which reads no training module. A function or a class of the user's own code
(`dew._sources.own_source`) is its name with what it reads, walked through every function, class and module of
the user's it reaches; anything else by its type and value, or refused (`Unestablished`).

This module is the boundary where Dew reads values it has no type for: any object a call names, any module a
process loaded. Its private readers ask each what Python's object model says of it (its module, its name, its
file, its slots) and refuse what answers nothing."""

from __future__ import annotations

import contextvars
import dataclasses
import dis
import functools
import hashlib
import inspect
import logging
import os
import sys
import types
import weakref
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path

import jax
import jax.extend
import numpy as np
from jax._src.named_sharding import UNSPECIFIED
from jax.core import Tracer
from jax.experimental.layout import Format, Layout
from jaxlib import xla_client
from jaxlib._jax import PjitFunction

from dew import _hashing, _sources
from dew._canonical import Graph, Marker, canonical, whole as written_whole
from dew._records import JSON


class Unestablished(ValueError):
    """A value with no stated form (`stated`): a program whose trees hold one is one a save leaves out,
    naming it (`dew.training.ahead.Keeping.refused`), and a handing compiles as without its file."""


def _coded(module: str | None, at: str) -> str:
    """`module`, the module a class or function at `at` is defined in, where its code is a file or a version
    states it: refused where it has none (a notebook's or a shell's
    `__main__`), as its code could change with nothing to show it."""
    # A module with no file of its own is its nearest package's (an extension module's submodule).
    names = (module or "").split(".")
    for parts in range(len(names), 0, -1):
        found = sys.modules.get(".".join(names[:parts]))
        origin = getattr(getattr(found, "__spec__", None), "origin", None)
        if found is not None and (getattr(found, "__file__", None) is not None
                                  or origin in ("built-in", "frozen")):
            return module or ""
    raise Unestablished(f"{at}: defined in {module!r}, which has no source file")


def _library_value(value, at: str, again: Callable[..., JSON]) -> JSON | None:
    """A library's value by the form it has: its parts (`_parts`, JAX's own values), its converter's
    (`_converter`), or, the last fallback, so a value with a form of its own is never stated by its type
    alone, its type if it holds nothing of its own (`_stateless`); None where it has none of them."""
    if (parts := _parts(value, at, again)) is not None:
        return parts
    if (converted := _converter(value, at, again)) is not None:
        return converted
    return _stateless(value, at, again)


class _Bare:
    """A Python class over `object` alone: the layout of an instance holding nothing past its `__dict__`
    (`_stateless`)."""


def _stateless(value, at: str, again: Callable[..., JSON]) -> JSON | None:
    """An instance holding nothing of its own, by its type alone (`again`: a library's by its name, one of
    the user's own code walked), which is all it computes by: a library's sentinel or descriptor (Flax's
    unspecified parent, its module classes' parent descriptor, which every Flax module class of the user's
    holds, so an arm reading one is stated). None for any other: a type of `__main__`, one whose instances
    hold no `__dict__` (a C type's or a slotted one's, a context variable's, holding state no attribute
    shows) or more than a bare Python object's (`_Bare`: a Python subclass of a C type keeping its value
    in the C base, a weak reference's referent among them, row 11772), one defining its own attribute lookup
    (which reading it would run), a Flax module or a dataclass with fields (whose state an empty `__dict__`
    would hide), and an instance whose `__dict__` holds anything."""
    kind = type(value)
    if (kind.__module__ == "__main__" or kind.__dictoffset__ == 0 or kind.__itemsize__
            or kind.__basicsize__ != _Bare.__basicsize__):
        return None
    if any(name in vars(klass) for klass in kind.__mro__[:-1]
           for name in ("__getattr__", "__getattribute__", "__slots__")):
        return None
    flax_module = sys.modules.get("flax.linen.module")
    if (flax_module is not None and issubclass(kind, flax_module.Module)) or (
            dataclasses.is_dataclass(kind) and dataclasses.fields(kind)):
        return None
    # Read as the object holds it, never through its type's lookup.
    if object.__getattribute__(value, "__dict__"):
        return None
    return ["stateless", again(kind, at=f"{at} (its type)")]


def _made_class(value, at: str, again: Callable[..., JSON]) -> JSON | None:
    """A class one of Dew's functions makes, which carries that function and what its making read
    (`_dew_made`), as them: the function by its module's name for it and what it read by value, of which it
    makes one class alike. Such a class carries its model's name and module, which state none of it:
    `dew.lora`'s adapted model's class, of the model and its adapter's settings (row 15376: refused as a
    class its module holds under no name of its own, every value closing over an adapted model held no
    statement), and Qwix's quantized class of a model as `dew.quantization.quantize_with` makes it, of the
    classes it quantizes and what its methods trace under, its provider's kind and its rules' spec. Read
    from the class's own members alone: a subclass of one is another class. None for any other value."""
    if not isinstance(value, type) or "_dew_made" not in vars(value):
        return None
    return ["made class", again(vars(value)["_dew_made"], at=f"{at} (what made it)")]


def _named(value, at: str) -> list | None:
    """`value` as the name its module holds it under (a class, a module's function, a library's jitted one,
    a singleton), where it has one: its definition is its module's code, the process record's. None for a
    value its module does not hold under its own name (a local function, an instance), and for one of
    `__main__`, whose code no process record holds: it is stated by what it is instead, as the user's own
    code is (`_own`)."""
    module, name = getattr(value, "__module__", None), getattr(value, "__qualname__", None)
    if (not isinstance(module, str) or not isinstance(name, str) or module not in sys.modules
            or module == "__main__"):
        return None
    source = sys.modules[module]
    held = source
    for part in name.split("."):
        held = getattr(held, part, None)
    if held is value:
        return ["named", _coded(module, at), name]
    if isinstance(value, type) and str(getattr(source, "__file__", "")).endswith(".py"):
        # A class a Python module holds under no name of its own was made by a function under that name,
        # one of however many it made (Qwix's quantized class of a model carries its model's: two of them
        # stated alike handed one served decoder's compiled arm to another's quantization,
        # test_memory_composition's red; Dew's own are stated by what made them above). `NoneType` and an
        # extension's classes stay their module's by name.
        raise Unestablished(f"{at}: the class {module}.{name}, which its module holds under no name of its "
                            "own (made by a function)")
    return None


_CODES: weakref.WeakKeyDictionary[types.CodeType, str] = weakref.WeakKeyDictionary()
"""Each code object's digest (`_code`), held while the code lives: a run's statements read the same functions
again at every program they key (each candidate of a step's fit search states its closures)."""


def _code(code: types.CodeType) -> str:
    """A function's code as its digest: its instructions with the constants, names and nested code they
    read, so two functions written on one line that differ in a constant are two. Code is immutable, and
    two code objects Python holds equal hold every field read here alike, so each digest is read once."""
    if (digest := _CODES.get(code)) is not None:
        return digest
    constants = [_code(constant) if isinstance(constant, types.CodeType)
                 else sorted(map(repr, constant)) if isinstance(constant, frozenset) else repr(constant)
                 for constant in code.co_consts]
    read = (code.co_code.hex(), constants, code.co_names, code.co_varnames, code.co_freevars,
            code.co_cellvars, code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_flags)
    digest = _CODES[code] = hashlib.sha256(repr(read).encode()).hexdigest()
    return digest


_NONE_KNOWN: Mapping[int, JSON] = types.MappingProxyType({})
"""No value known by its `id` (`stated`'s default)."""


_GRAPH: contextvars.ContextVar[Graph | None] = contextvars.ContextVar("graph", default=None)
_MARKERS: contextvars.ContextVar[list[tuple[int, Marker | None]]] = contextvars.ContextVar("markers")
"""Each node's value (its `id`) and marker of the statement in the making (`_mark`), by its number in its
graph."""
_NODE: contextvars.ContextVar[int] = contextvars.ContextVar("node")
"""The node whose statement is in the making (`_stated`)."""
"""The statement in progress's graph (`stated`, `dew._canonical.Graph`), None outside one."""

_INSTALLED = contextvars.ContextVar("installed", default=False)
"""Whether the statement in progress walks an installed distribution's code as a user's own (`stated`'s
`installed`)."""


def _walked(name: str | None) -> bool:
    """Whether the module `name`'s code is stated with what it reads (`_own`, `_members`): a user's own
    (`dew._sources.own_source`), and under a statement walking installed code (`stated`'s `installed`) an
    installed distribution's (its top-level package a distribution's) unless every distribution whose
    installed files hold its file (`_owners`) is one of Dew's own dependencies (`_dependencies`: their
    versions, which Dew's environment pins, state them). One whose file no distribution's record lists is
    walked (fail closed: no dependency vouches for it); one whose code no statement reads (an extension's,
    one of no file) and no dependency vouches for is refused (`Unestablished`). Dew's own (its package
    digest's) and the interpreter's stay their names."""
    if _sources.own_source(name):
        return True
    if not _INSTALLED.get() or name is None or name not in sys.modules or name.partition(".")[0] == "dew":
        return False
    candidates = _sources.owners(name.partition(".")[0])
    if not candidates:
        return False
    path = _sources.recorded(name)
    owners = _owners(path, tuple(candidates)) if path is not None else ()
    if owners and {_normalized(each) for each in owners} <= _dependencies():
        return False
    if path is None or path.suffix not in (".py", ".pyc"):
        raise Unestablished(f"the installed module {name}, whose state no statement reads (an extension's or "
                            "one of no file) and no dependency of Dew's installed")
    return True


@functools.cache
def _owners(path: Path, candidates: tuple[str, ...]) -> tuple[str, ...]:
    """The distributions among `candidates` (those sharing a module's top-level package) whose installed
    files hold its file `path`: a namespace's submodule is the distribution's that installed it (the confirm
    review: a plugin installed beside a dependency in its namespace was the dependency's); none where no
    record lists it, which no dependency then vouches for."""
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
def _dependencies() -> frozenset[str]:
    """The distributions Dew depends on, its requirements' and theirs, transitively (normalized names), each
    requirement's marker evaluated (`packaging`) for the extras its requirer asked of it, none at the root:
    Dew's metadata's where it is installed (its published distribution, `dewml`), its source tree's
    `pyproject.toml` (its dependencies, no extra's) where it runs from source; a requirement an inactive
    extra or another platform's marker holds is no dependency (the confirm review: every marker stripped
    exempted a plugin an inactive extra named). Unknown, a statement walking installed code is refused
    rather than walking every installed library's."""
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
    """A distribution's name as the packaging standard compares it (PEP 503)."""
    return "-".join(part for part in name.lower().replace("_", "-").replace(".", "-").split("-") if part)


def stated(value, at: str, known: Mapping[int, JSON] = _NONE_KNOWN, *, installed: bool = False,
           whole: bool = False) -> JSON:
    """`value` as an identity states it: a JSON value equal in every process that holds an equal value.

    A class, a module's function or any object its module holds under its own name is that name (`_named`:
    its code named by where it is defined), and one of a user's own code with what it reads (`_own`);
    a function no module holds (a lambda, a local one) is its code (`_code`) with what it reads (`reads`); a
    dataclass its type and fields; a number its type and bits, an array of NumPy's its dtype, shape and
    bytes; a mapping's pairs and a set's members in the order it holds them, which a trace may read; a
    module of the user's everything it holds (`_members`); an enumeration's member,
    a mesh, a sharding and a partition as the algebra's structural key states them
    (`dew.algebra.terms.parameter_key`, the one owner of a placement as plain data); JAX's other values of
    a call's key (an abstract value, a tree's structure node by node, a format, a device) by their parts. A
    value among `known` (by its `id`) is what its caller says of it.

    An array of JAX's is its values and sharding (`_jax_array`); a function `jax.jit` wraps, what it wraps
    and its options (`_jitted`); a program Dew's compile point compiles (`dew.jit`'s), its function and its
    arguments (`_outer_program`). Refused, naming `at` and the value's type, for anything else: an object
    with no such form could differ between two processes with nothing in the identity to show it.

    With `installed`, an installed distribution's code is walked as a user's own is (`_walked`): its
    functions' closures and globals, its modules' state, its classes' members, and a dependency no statement
    holds refused, where a statement names it alone as its version's (a policy plugin whose module data a
    process set apart, the decoding boundary's, `dew.sampling.text.policy_identity`).

    With `whole`, each part is written wherever it is met, as statements were before they shared their parts
    (`dew._canonical.whole`): a function met again within itself is itself, a container a reference back up
    its path (`_mark`), which a position a data plan before 18 saved hashed its step's code by."""
    graph, markers = Graph(), []
    token, held, marking = _INSTALLED.set(installed), _GRAPH.set(graph), _MARKERS.set(markers)
    try:
        root = _stated(value, at, known)
        return written_whole(root, graph, markers) if whole else canonical(root, graph)
    finally:
        _MARKERS.reset(marking)
        _GRAPH.reset(held)
        _INSTALLED.reset(token)


def _mark(marker: Marker) -> None:
    """What the value in the making (`_NODE`) is, written whole (`stated`'s `whole`), where met again on its
    own path, given how many marked parts stand from it up the path."""
    markers, node = _MARKERS.get(), _NODE.get()
    markers[node] = (markers[node][0], marker)


def _stated(value, at: str, known: Mapping[int, JSON]) -> JSON:
    """`stated` within its graph (`_GRAPH`): a value of no parts as itself, any other a node of the graph by
    its `id` and the entry a method's receiver is walked under (`_ENTRY`), stated once however many paths
    reach it (a closure every layer reads), one met again within its own statement (a mapping holding
    itself, a function calling itself) a reference to the node in the making; the graph is written once
    whole (`dew._canonical.canonical`)."""
    if id(value) in known:
        return known[id(value)]
    if (plain := _data(value, at)) is not None:
        return plain
    # A value of exactly Python's own type; a subclass (an enumeration's member) is stated as what it is.
    if value is None or type(value) in (bool, int, str):
        return value
    graph, markers = _GRAPH.get(), _MARKERS.get()
    assert graph is not None, "a statement's parts are stated within its graph (`stated`)"

    def made() -> JSON:
        token = _NODE.set(len(markers))
        markers.append((id(value), None))
        try:
            return _statement(value, at, known)
        finally:
            _NODE.reset(token)

    return graph.node((id(value), _ENTRY.get()), made)


def _statement(value, at: str, known: Mapping[int, JSON]) -> JSON:
    """`_stated`'s statement of `value`, each part it holds stated in turn (`again`)."""
    again = functools.partial(_stated, known=known)
    if (computed := _computed(value, at, again)) is not None:
        return computed
    if isinstance(value, types.ModuleType):
        # A module of the user's is everything it holds: code that names it may read any of it.
        module = _coded(value.__name__, at)
        if not _walked(value.__name__):
            return ["module", module, None]
        _mark(lambda steps: ["module", module, "itself"])
        return ["module", module, _members(value, at, known)]
    if isinstance(value, logging.Logger):
        return ["logger", value.name]
    if isinstance(value, (types.FunctionType, type)) and _walked(value.__module__):
        return _own(value, at, known)
    if (wrapping := _wrapping(value, at, again) or _made_class(value, at, again)) is not None:
        return wrapping
    if (named := _named(value, at)) is not None:
        return named
    if isinstance(value, type):
        # A class its module holds under no name of its own (`NoneType`, an extension's) is still its
        # module's, by its name; one made inside a function is one of however many that function made.
        if "<locals>" in value.__qualname__:
            raise Unestablished(f"{at}: the class {value.__module__}.{value.__qualname__}, made inside a "
                                "function")
        module = _coded(value.__module__, at)
        return ["class", module, value.__qualname__]
    if isinstance(value, (tuple, list, set, frozenset, Mapping, functools.partial, types.MethodType)) or (
            _sources.generated_instance(value)):
        # Written whole, a container met again within itself is a reference back up its path (`stated`).
        kind = f"{type(value).__module__}.{type(value).__qualname__}"
        _mark(lambda steps: ["again", kind, steps])
    if isinstance(value, (tuple, list)):
        # A named tuple's type names its fields, which its parts take in order.
        return ["sequence", again(type(value), at=at),
                [again(each, at=f"{at}[{index}]") for index, each in enumerate(value)]]
    if isinstance(value, (set, frozenset)):
        # In the order it holds them, as a mapping's: a trace that iterates it reads that order, which
        # for strings is another in each process unless its hash seed is set.
        return ["set", again(type(value), at=at), [again(each, at=at) for each in value]]
    if isinstance(value, Mapping):
        # In the order it holds them: a trace that iterates it reads that order.
        return ["map", again(type(value), at=at),
                [[again(key, at=at), again(each, at=f"{at}[{key!r}]")] for key, each in value.items()]]
    if isinstance(value, functools.partial):
        # Its class among it, as a container's: a subclass's own `__call__` computes otherwise (train 1174:
        # a doubling partial took a plain partial's held program).
        return ["partial", again(type(value), at=at), again(value.func, at=at), again(value.args, at=at),
                again(value.keywords, at=at)]
    if isinstance(value, types.MethodType):
        # An installed plugin's object entered by this method (`_reached`, its own class's alone), and the
        # function bound, which a method object may bind apart from its class's (the confirm review); a
        # user's own whole as before, its class stating every member.
        function = value.__func__
        # The class a classmethod binds is its receiver itself, an object's its class (the confirm review).
        receiver = value.__self__ if isinstance(value.__self__, type) else type(value.__self__)
        # The bound body seeds an installed plugin's reachable members alone (`_reached`): a user's own
        # class is stated whole, its methods' bytecode never read for dispatch (the confirm review).
        walks = (_INSTALLED.get() and not _sources.own_source(receiver.__module__)
                 and _walked(receiver.__module__) and isinstance(function, types.FunctionType))
        body = _dispatched(function.__code__)[0] if walks else set()
        token = _ENTRY.set((receiver, frozenset({value.__name__, *body})))
        try:
            held = ["method", again(value.__self__, at=at), value.__name__]
        finally:
            _ENTRY.reset(token)
        if isinstance(function, types.FunctionType) and not _sources.own_source(function.__module__) and (
                _walked(function.__module__)):
            held.append(again(function, at=f"{at}.{value.__name__}"))
        return held
    if isinstance(value, types.FunctionType):
        module = _coded(value.__module__, at)
        _mark(lambda steps: ["itself", value.__qualname__])
        return ["function", module, value.__qualname__, _code(value.__code__),
                reads(value, at, known)]
    if _sources.generated_instance(value):
        # An instance of a class a generator made (a dataclass's, attrs', its validators' among them) by its
        # fields: one unset (an attrs field with no init) is None.
        return ["record", again(type(value), at=at),
                [[name, again(getattr(value, name, None), at=f"{at}.{name}")]
                 for name in _sources.field_names(type(value))]]
    # The algebra read where a value calls for it, never at load: importing any dew.algebra module runs the
    # package's __init__, which imports cost, program and scan, and they reach dew.nn.kernels, whose compile
    # point and coordination read this module (`Unestablished`, `stated`), a cycle at load.
    from dew.algebra import terms

    key = terms.parameter_key(value)
    if isinstance(key, tuple) and key[0] != "object":
        return ["native", _plain(key, at)]
    if (formed := _library_value(value, at, again)) is not None:
        return formed
    raise Unestablished(f"{at}: a {type(value).__module__}.{type(value).__qualname__} has no form an "
                        "identity can state")


def _wrapping(value, at: str, again: Callable[..., JSON]) -> JSON | None:
    """A callable wrapping one of the user's functions (`_wrapping_users`), its `__wrapped__` read as stored,
    never through the object's own lookup, which a Flax module's runs its `setup` by (a `__wrapped__` its
    class declares as a property is that descriptor, no function it wraps); None for any other.
    Refused for a Flax module bound to its variables (within its model's `init` or `apply`): its identity is
    its variables' as well as its fields' (train 1169: stating one ran its `setup`, and a second run found
    its submodules' names in use)."""
    flax_module = sys.modules.get("flax.linen.module")
    if (flax_module is not None and isinstance(value, flax_module.Module)
            and inspect.getattr_static(value, "scope", None) is not None):
        raise Unestablished(f"{at}: a Flax module bound to its variables, which no statement holds")
    if _sources.hand_written(inspect.getattr_static(value, "__wrapped__", None), _walked):
        return _wrapping_users(value, at, again)
    return None


def _wrapping_users(value, at: str, again: Callable[..., JSON]) -> JSON:
    """A callable that is no function and wraps one of the user's, a jitted one aside (`_computed`): a
    function with JAX's custom derivative is its function, its rules and the options a trace reads, as the
    one module naming them reads it (`dew.nn.derivatives.custom_rule`, lint_slop's SLOP026; row 10087: an
    arm holding a test's own rule ran unprepared). Refused for any other: what it holds beside the function
    (a cache's entries) is its type's, which nothing here states."""
    from dew.nn.derivatives import custom_rule

    if (rule := custom_rule(value)) is not None:
        kind, parts = rule
        return [kind, [[name, again(part, at=f"{at} (its {name})")] for name, part in parts.items()]]
    raise Unestablished(f"{at}: a {type(value).__module__}.{type(value).__qualname__} wrapping a "
                        "function of the user's own code")


def _computed(value, at: str, again: Callable[..., JSON]) -> JSON | None:
    """One of JAX's values a program computes from or with: an array (`_jax_array`; a trace's value, none an
    identity states, refused), a function `jax.jit` wraps, by its module's name for it where a library's
    (`_named`), else by what it wraps (`_jitted`), a program Dew's compile point compiles, by its function and
    arguments (`_outer_program`); None for any other."""
    if isinstance(value, Tracer):
        # A value of a trace in progress (a span's enclosing jit's argument): no value to state, and its
        # placement raises as it is read (row 11002's review, F3: `ConcretizationTypeError`).
        raise Unestablished(f"{at}: a value of a trace in progress")
    if isinstance(value, jax.Array):
        return _jax_array(value, at, again)
    if (program := _outer_program(value, at, again)) is not None:
        return program
    if isinstance(value, PjitFunction):
        # A library's jitted function its module names (`jax.nn.silu`) is that name, as the library's code
        # is its version's; one wrapping the user's code is what it wraps, with its options. One that records
        # no function it wraps (JAX 0.12.2's jit of a callable that is no function) states nothing: a test's
        # arm closing over one is its own (main 83c622ee9: test_multimodal_model's trainer step).
        wrapped = getattr(value, "__wrapped__", None)
        if wrapped is None:
            raise Unestablished(f"{at}: a jitted {type(value).__qualname__} recording no function it wraps")
        if not _sources.hand_written(wrapped, _walked) and (named := _named(value, at)) is not None:
            return named
        return _jitted(value, at, again)
    return None


def _outer_program(value, at: str, again: Callable[..., JSON]) -> JSON | None:
    """A program Dew's compile point compiles (`dew.nn.kernels.options.OuterProgram`: `dew.jit`'s,
    `program`'s) by its kind, the function it compiles and the jit arguments it compiles it under (its
    compiler options among them), each stated as any value is, and refused naming that part where it has no
    form: never what it holds as it runs (its jit, its executables, their cache and its lock), which a process
    holds of its own and which two equal programs hold apart. None for any other value."""
    # The kernels' options read where a value calls for them, never at load (the algebra's account below).
    from dew.nn.kernels.options import OuterProgram

    if not isinstance(value, OuterProgram):
        return None
    return ["outer program", again(value.function, at=f"{at} (its function)"),
            again(value.arguments, at=f"{at} (its arguments)")]


def _jitted(value, at: str, again: Callable[..., JSON]) -> JSON:
    """Identify the function and the semantic options JAX used when wrapping it."""
    options = {name: _jit_option(option, f"{at} (jit option {name})", again)
               for name, option in sorted(_jit_options(value).items())}
    return ["jit", again(value.__wrapped__, at=at), options]


def _jit_option(value, at: str, again: Callable[..., JSON]) -> JSON:
    """One option a jit records, a tuple of shardings or layouts entry by entry, JAX's mark of a sharding
    the call left to JAX (`UNSPECIFIED`) as that."""
    if value is UNSPECIFIED:
        return "unspecified"
    if isinstance(value, tuple):
        return [_jit_option(each, f"{at}[{index}]", again) for index, each in enumerate(value)]
    return again(value, at=at)


def _jit_options(value) -> dict:
    """JAX's jit options in the shape saved data positions use. A plain jit has always ignored the
    resource environment. Only a pjit needs to add that distinction to its identity."""
    # Convert JAX's public option trees to the format an existing cursor already records.
    options = dict(jax.extend.jit_options(value))
    given = options["in_shardings"]
    options["user_specified_in_shardings"] = not isinstance(given, (type(None), type(UNSPECIFIED)))
    options["compiler_options_kvs"] = tuple(options.pop("compiler_options").items())
    for name in ("in_shardings", "out_shardings", "in_layouts", "out_layouts"):
        leaves, tree = jax.tree.flatten(options.pop(name), is_leaf=lambda leaf: leaf is None)
        options[name + "_treedef"], options[name + "_leaves"] = tree, tuple(leaves)
    if not options["use_resource_env"]:
        del options["use_resource_env"]
    return options


def _jax_array(value: jax.Array, at: str, again: Callable[..., JSON]) -> JSON:
    """An array of JAX's by its values, fetched to the host, as a NumPy array's (`_data`: its dtype, shape
    and bytes; a typed PRNG key's its key type and key data, `terms.held_bits`), its weak type and its
    sharding: a trace that closes over it bakes all of them into its program, and may branch on its weak
    type. A typed key's dtype is stated as any value is, by its implementation's parts, which its printed
    tag alone does not tell apart (two implementations may print one). Refused where this process holds
    only part of it, whose bytes no one process reads."""
    if not value.is_fully_addressable:
        raise Unestablished(f"{at}: an array of JAX's this process holds only part of")
    # A typed PRNG key's bits are its key data, its dtype the key type, which NumPy cannot read whole.
    from dew.algebra import terms  # read where called, as `_stated` reads it

    dtype, bits = terms.held_bits(value)
    return ["jax array", again(dtype, at=f"{at}.dtype"), jax.typeof(value).weak_type, _data(bits, at),
            again(value.sharding, at=f"{at}.sharding")]


def _data(value, at: str) -> JSON | None:
    """An array or a scalar of NumPy's, a float, a complex, bytes or a dtype by its type and bits: an
    array or a NumPy scalar by its kind and its fingerprint (`_hashing.array_fingerprint`: its dtype, shape
    and bytes), a float by its bits. A scalar and a 0-d array of one value fingerprint alike, and a trace
    may branch on which it holds, so each keeps its own tag: nested in a record no type field beside it
    tells them apart. One whose storage holds pointers (an array of objects, a structured scalar with an
    object field) is refused as that fingerprint refuses it: its bytes stay the same when what it points to
    changes. None for a value that is none of them."""
    # NumPy's scalars first: several are subclasses of Python's own (a float64 is a float).
    if isinstance(value, np.generic | np.ndarray):
        hasher = hashlib.sha256()
        try:
            _hashing.array_fingerprint(hasher, np.asarray(value))
        except TypeError as refusal:
            raise Unestablished(f"{at}: {refusal}") from None
        return ["scalar" if isinstance(value, np.generic) else "array", hasher.hexdigest()]
    if type(value) is float:
        return ["float", value.hex()]
    if type(value) is complex:
        return ["complex", value.real.hex(), value.imag.hex()]
    if type(value) is bytes:
        return ["bytes", hashlib.sha256(value).hexdigest()]
    if isinstance(value, np.dtype):
        return ["dtype", str(value)]
    return None


def _traceback(value) -> JSON | None:
    """A traceback of JAX's by its frames (`traceback_frames`): a checkified program's error tree holds each
    check's in its node data, which tells where a check that fails was; None for any other value."""
    if not isinstance(value, xla_client.Traceback):
        return None
    frames: list[JSON] = list(traceback_frames(value))
    return ["traceback", frames]


def traceback_frames(traceback) -> list[str]:
    """Each frame of a JAX `traceback` as its module, line and function (`dotted.module:12 (function)`), where
    its code is wherever the run is installed: so two programs whose checks sit on other lines are two, and
    one of the same code is one across installs. The one statement of a traceback, a program file's too
    (`dew.training.ahead.HeldTraceback`)."""
    return [f"{_frame_module(frame.file_name)}:{frame.line_num} ({frame.function_name})"
            for frame in traceback.frames]


def _frame_module(file: str) -> str:
    """The module a frame's `file` is, by the longest import path entry it lies under (`a/b.py` under it is
    `a.b`), each entry as Python reads it (`''` the working directory, as under `-c`, a REPL or a notebook),
    else its file's name: no directory where the run is installed, and one module however Python was
    launched."""
    real = os.path.realpath(file)
    roots = [root for entry in sys.path
             if real.startswith(root := os.path.join(os.path.realpath(entry or os.curdir), ""))]
    if not roots:
        return os.path.basename(file)
    relative = os.path.splitext(real[len(max(roots, key=len)):])[0]
    return relative.replace(os.sep, ".").removesuffix(".__init__")


def _parts(value, at: str, again: Callable[..., JSON]) -> JSON | None:
    """One of JAX's values that a call's key holds and the algebra's key does not state, by its parts
    (each through `again`, `stated` as its caller walks): a tree's structure, a format,
    one device's sharding, a device, and any other of JAX's by its attributes where it holds them plainly
    (an axis environment's sizes and names), the layout XLA chooses (`Layout.AUTO`), a traceback
    (`_traceback`). None for a value that is none of them."""
    if (frames := _traceback(value)) is not None:
        return frames
    if isinstance(value, type(jax.tree.structure(()))):
        return tree_shape(value, at, again)
    if isinstance(value, Format):
        return ["format", again(value.layout, at=f"{at}.layout"), again(value.sharding, at=f"{at}.sharding")]
    if value is Layout.AUTO:
        # The layout XLA chooses, one singleton: what a format asks of the compile, not a layout it holds.
        return ["layout", "auto"]
    if isinstance(value, jax.Device):
        return ["device", value.platform, value.id, value.device_kind]
    if isinstance(value, jax.sharding.Sharding) and jax.sharding.is_single_device_sharding(value):
        [device] = value.device_set
        return ["device sharding", again(device, at=at), value.memory_kind]
    if type(value).__module__.partition(".")[0] not in ("jax", "jaxlib"):
        return None
    slots = [slot for held in type(value).__mro__ for slot in getattr(held, "__slots__", ())
             if slot not in ("__weakref__", "__dict__")]
    names = [*slots, *vars(value)] if hasattr(value, "__dict__") else slots
    if not names:
        return None
    unset = [name for name in names if not hasattr(value, name)]
    if unset:
        # A slot its object leaves unset (a trace's equation context) holds no value to state.
        raise Unestablished(f"{at}: a {type(value).__module__}.{type(value).__qualname__} leaves "
                            f"{', '.join(sorted(unset))} unset, which has no form an identity can state")
    return ["object", again(type(value), at=at),
            [[name, again(getattr(value, name), at=f"{at}.{name}")] for name in sorted(names)]]


def _plain(key: Hashable, at: str) -> JSON:
    """The algebra's structural key (`terms.parameter_key`) as JSON, refused where it holds an object it
    keys by itself (its `object` kind), which no other process reads."""
    if isinstance(key, tuple):
        if len(key) == 3 and key[0] == "object":
            raise Unestablished(f"{at}: holds a {key[1]}, which has no form an identity can state")
        return [_plain(part, at) for part in key]
    if key is None or isinstance(key, (bool, int, float, str)):
        return key
    raise Unestablished(f"{at}: holds a {type(key).__module__}.{type(key).__qualname__}, which has no "
                        "form an identity can state")


def reads(function: types.FunctionType, at: str, known: Mapping[int, JSON] = _NONE_KNOWN) -> JSON:
    """What `function`'s body reads outside its arguments (`dew._sources.function_reads`), as an identity
    states it (`stated`): the cells it closed over, its defaults, and each name its code or the code nested
    in it reads that its globals hold or that is a loaded module of the user's. A trace bakes each such
    value into its program, so one that differs is another call. A library's function (a local one
    `_named` cannot name: `jax.checkpoint`'s, `jax.grad`'s) reads its module's globals as its installed
    version holds them, which its module's record states (`_coded`, as a module's function `_named`
    names), so they are not walked (`library_function`): its closure and defaults are, a user's function
    among them (rows 10064 on: a library's caches among its globals, no arm holding Dew's SwiGLU had a
    statement)."""
    named = function.__qualname__
    library = library_function(function)
    cells, read = _sources.function_reads(function)

    def closed(name: str, value) -> JSON:
        if library and type(value) is object:
            # A library's sentinel (`jax.vmap`'s axis name when none is given, its module's `object()`): no
            # state but its identity, which its module's record and its cell's name state.
            return ["a library's sentinel", function.__module__, named, name]
        return _stated(value, f"{at} ({named}'s closure, {name})", known)

    return {"closure": {name: closed(name, value) for name, value in sorted(cells.items())},
            "globals": {name: _stated(value, f"{at} ({named}'s global {name})", known)
                        for name, value in sorted(read.items())} if not library else {},
            "defaults": _stated((function.__defaults__, function.__kwdefaults__),
                                f"{at} ({named}'s defaults)", known)}


def library_function(function: types.FunctionType) -> bool:
    """Whether `function` is a library's: the module whose globals it was defined in one of the user's own
    code is not (`own_source`: an installed distribution's, the standard library's). A script's, a
    notebook's (`__main__` with no file) and one no module holds are the user's. By its globals, not the
    module it names, which `functools.wraps` copies from the function it wraps (row 10554: a user's function
    wrapping a library's was stated without the globals it reads), as `_sources.hand_written` decides."""
    module = function.__globals__.get("__name__")
    return module not in (None, "__main__") and not _walked(module)


def _own(value, at: str, known: Mapping[int, JSON]) -> JSON:
    """A function or a class of a user's own code (`dew._sources.own_source`) by its name there, with what
    it reads: a function's reads (`reads`); a class's data, each attribute its body or other code set on
    it, and its members' reads (`_members`), its bases' of the user's code among them. Such code reaches
    the program through a name alone, and what it reads at run time (a module's setting another module
    assigned) is nothing its source states, so it is walked, through every function, class and module of
    the user's it names in turn, each once (`_stated`'s graph). A class's
    classes are its MRO's in order, each whole (`_class`: its members, its dataclass fields with their
    defaults and factories, a metaclass of the user's; keyed by name alone, a base's members replaced its
    child's of the same name, the child's edit unseen, the base review of 201a04c58). No file's digest is
    part of it: its code and its reads state it completely, a script's (`__main__`) as any module's, and a
    script's other bytes are no step's or program's (an unrelated edit of `__main__` refused a class step's
    exact resume, the same review; a class stated without its fields' defaults and factories handed a
    kept program back over an edit of them, train 947's review)."""
    module = _coded(value.__module__, at)
    stated_name = ["own", module, value.__qualname__]
    _mark(lambda steps: [*stated_name, "itself"])
    if isinstance(value, types.FunctionType):
        # A function made inside another (`<locals>`) among them: its code and what it reads, its closure's
        # cells too, are all it is, however many its maker made.
        return [*stated_name, _code(value.__code__), reads(value, at, known)]
    if "<locals>" in value.__qualname__:
        raise Unestablished(f"{at}: the class {value.__module__}.{value.__qualname__}, made inside a "
                            "function")
    # Every class of its MRO whose code is walked (`_walked`: a user's own, an installed plugin's under
    # `installed`), what a call of its methods runs, an inherited method's class among them; an installed
    # plugin's by the members a call reaches alone (`_reached`).
    classes = [held for held in value.__mro__ if _walked(held.__module__)]
    if _sources.own_source(value.__module__):
        return [*stated_name, [_class(held, at, known) for held in classes]]
    kept = _reached(value)
    return [*stated_name, [_class(held, at, known, kept.get(held, frozenset())) for held in classes]]


_ENTRY: contextvars.ContextVar[tuple[type | None, frozenset[str]]] = contextvars.ContextVar(
    "entry", default=(None, frozenset()))
"""The class a bound method's object is and the names its statement enters it by (`_reached`): the method's
name and every name the bound function's own body reads (an installed function bound to an object of no
such member reaching `self.helper`), beside the methods Python calls by name; that object's class's alone,
never a class another object it holds is."""


def _reached(kind: type) -> dict[type, frozenset[str]]:
    """The members of each class of an installed plugin's `kind`'s MRO a call reaches, as Python dispatches
    it: from the methods Python calls by name (`__call__`, `__post_init__`, any its author wrote) and the
    names a bound method's own body reads on the object it binds (`_ENTRY`), each name a reached
    definition's code reads (`_dispatched`: `self.helper`'s `helper` among them) at its first definition
    in the MRO, a name read through `super()` at its first definition past the reading one's class;
    a class no statement walks (a dependency's) holds its slot, its version stating it. A method no call
    reaches (one reading an opaque sentinel), an override's shadowed base among them, is no part of what
    the plugin computes (the confirm review)."""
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

    receiver, entered = _ENTRY.get()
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
                # A zero-argument super() dispatches past the class its function was written in (its
                # `__class__` cell), whatever slot it was found in (the confirm review).
                lexical = _lexical_class(member)
                if lexical not in order:
                    raise Unestablished(f"{member.__qualname__}'s super(), whose class no closure states "
                                        "within the object's MRO")
                pending.extend((each, order.index(lexical) + 1) for each in above)
    return {owner: frozenset(names) for owner, names in kept.items()}


def _lexical_class(function: types.FunctionType) -> type | None:
    """The class `function` was written in, which a zero-argument `super()` reads (its `__class__` closure
    cell); None where it holds none."""
    names = function.__code__.co_freevars
    if "__class__" not in names or function.__closure__ is None:
        return None
    held = function.__closure__[names.index("__class__")].cell_contents
    return held if isinstance(held, type) else None


def _dispatched(code: types.CodeType) -> tuple[set[str], set[str]]:
    """The names `code` (and the code nested in it) reads by an object's own dispatch, and those it reads
    through a zero-argument `super()` (`LOAD_SUPER_ATTR`), each access by its own receiver (the confirm
    review: one `super()` sent a method's every name past its class). A `super` whose receiver no
    instruction states (two arguments, or one held or passed on rather than read at once) is refused."""
    plain: set[str] = set()
    above: set[str] = set()
    supers = attributes = 0
    for instruction in dis.get_instructions(code):
        if instruction.opname == "LOAD_SUPER_ATTR":
            if instruction.arg is not None and instruction.arg & 2:
                raise Unestablished(f"a two-argument super() reading {instruction.argval} in "
                                    f"{code.co_qualname}, whose dispatch no statement reads")
            above.add(str(instruction.argval))
            attributes += 1
        elif instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME") and instruction.argval == "super":
            supers += 1
        elif instruction.opcode in dis.hasname and isinstance(instruction.argval, str):
            plain.add(instruction.argval)
    if supers != attributes:
        raise Unestablished(f"a super() in {code.co_qualname} held or passed on rather than read at once, "
                            "whose dispatch no statement reads")
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            nested_plain, nested_above = _dispatched(constant)
            plain |= nested_plain
            above |= nested_above
    return plain, above


def _class(held: type, at: str, known: Mapping[int, JSON], kept: frozenset[str] | None = None) -> JSON:
    """One class of a user's own class's MRO, completely: its module and name, its members (`_members`), its
    generated fields (`_field`: a dataclass's or an attrs class's), and its
    metaclass where that is the user's own code too (which runs as the class is made and may set what it
    holds)."""
    fields: list[JSON] = [_field(held, field, at, known)
                          for field in _sources.generated_fields(held)]
    maker = type(held)
    made = (_stated(maker, f"{at} ({held.__name__}'s metaclass)", known)
            if _walked(maker.__module__) else None)
    entry: list[JSON] = [_coded(held.__module__, at), held.__qualname__,
                         _members(held, at, known, kept), fields, made]
    # How its generator made it, as it records its options (`generation_options`).
    options = _sources.generation_options(held)
    return [*entry, dict(options)] if options else entry


def _converter(value, at: str, again: Callable[..., JSON]) -> JSON | None:
    """An `attrs.Converter` (attrs 24.1 and later) by its converter and how it is called, wherever the walk
    meets one: a field's own, or one nested in `attrs.converters.pipe` or `optional`'s closure; None for any
    other value. Unwrapped in a field's own slot alone, a nested one left its step inexact (train 957's
    review)."""
    attr = sys.modules.get("attr")
    converter_type = None if attr is None else vars(attr).get("Converter")
    if converter_type is None or not isinstance(value, converter_type):
        return None
    return ["converter", again(value.converter, at=f"{at}'s converter"), value.takes_self, value.takes_field]


def _field(held: type, field: _sources.GeneratedField, at: str, known: Mapping[int, JSON]) -> JSON:
    """A generated field (`dew._sources.generated_fields`) as an identity states it: its name, default and
    default factory, and every other part its generator recorded of it, each by its part's name."""
    stated: list[JSON] = [field.name,
                          _field_part(field.default, f"{at} ({held.__name__}.{field.name})", known),
                          _field_part(field.factory, f"{at} ({held.__name__}.{field.name} factory)", known)]
    if field.parts:
        stated.append({part: _stated(value, f"{at} ({held.__name__}.{field.name} {part})", known)
                       for part, value in field.parts})
    return stated


def _field_part(value, at: str, known: Mapping[int, JSON]) -> JSON:
    """A generated field's default or default factory as an identity states it, `"missing"` where it has
    none (`dew._sources.MISSING`)."""
    return "missing" if value is _sources.MISSING else _stated(value, at, known)


def _members(held, at: str, known: Mapping[int, JSON], kept: frozenset[str] | None = None) -> JSON:
    """What a class or a module of the user's holds, each under its name (`dew._sources.members`), as an
    identity states it (`stated`): a method by the function its descriptor wraps, anything else by its
    value, a partial or a bound method whole; those `kept` names alone where given (`_reached`)."""
    return {name: _stated(member, f"{at} ({held.__name__}.{name})", known)
            for name, member in _sources.members(held, _walked) if kept is None or name in kept}


def tree_shape(tree, at: str, again: Callable[..., JSON]) -> JSON:
    """A tree's structure node by node: a leaf, or a node's type, the data it holds beside its children (a
    mapping's keys, a custom node's static fields) and its children, each type and datum as `again` states
    it (`stated`'s, or a kept draw's key's, `dew.objectives.drawn.held_signature`). Never as JAX prints it,
    which holds a node's data by its printed form."""
    node = tree.node_data()
    if node is None:
        return "leaf" if tree.num_leaves else "none"
    kind, held = node
    return ["node", again(kind, at=at), again(held, at=f"{at} (a {kind.__qualname__}'s node data)"),
            [tree_shape(child, at, again) for child in tree.children()]]


def source_digest(path: Path) -> str:
    """The digest of the file at `path`'s bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
