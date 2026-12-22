"""One statement of a user's code and the values it reads, as a canonical versioned digest equal in every
process that holds an equal value (`stated`): what a rung record's key holds of a model
(`dew.training.rungs`), a program's trees as its digest states them (`dew.nn.kernels.options.program_digest`)
and what holds a data step's own code (`dew.data.plan.StepIdentity`), which reads no training module.

This module owns the Python reflection and policy boundary (modules, MROs, closures, bytecode reads,
generated fields, `known`/`installed`/`_ENTRY` contexts, and `Unestablished` refusals) using an explicit
iterative stack (no host recursion depth limit). Graph interning, SCC decomposition, acyclic Merkle DAG
hashing, and local-ordinal cyclic topology encoding run in Rime (`rime.CanonSession`) in O(V + E + B).
"""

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
from typing import Literal

import jax
import jax.extend
import numpy as np
import rime as _rime
from jax._src.named_sharding import UNSPECIFIED
from jax.core import Tracer
from jax.experimental.layout import Format, Layout
from jaxlib import xla_client
from jaxlib._jax import PjitFunction

from dew import _hashing, _sources
from dew._canonical import Graph, Marker, canonical as legacy_canonical, whole as written_whole
from dew._records import JSON
from dew._rime import facts as _rime_facts

_RIME_VALUE_TYPES, _NK = _rime_facts.VALUE_TYPES, _rime.NODE_KINDS


class Unestablished(ValueError):
    """A value with no stated form (`stated`): a program whose trees hold one is one a save leaves out,
    naming it (`dew.training.ahead.Keeping.refused`), and a handing compiles as without its file."""


class _Synthetic:
    """Internal marker node pushed onto the iterative walk stack to construct compound Rust nodes."""

    __slots__ = ("children", "kind", "payload")

    def __init__(self, kind: int, payload: bytes, children: list):
        self.kind = kind
        self.payload = payload
        self.children = children


class _Sentinel:
    """Internal leaf marker pushed directly into `CanonSession` without re-inspecting as user data."""

    __slots__ = ("kind", "payload")

    def __init__(self, kind: int, payload: bytes):
        self.kind = kind
        self.payload = payload


def _coded(module: str | None, at: str) -> str:
    """`module`, the module a class or function at `at` is defined in, where its code is a file or a version
    states it: refused where it has none (a notebook's or a shell's `__main__`)."""
    names = (module or "").split(".")
    for parts in range(len(names), 0, -1):
        found = sys.modules.get(".".join(names[:parts]))
        origin = getattr(getattr(found, "__spec__", None), "origin", None)
        if found is not None and (getattr(found, "__file__", None) is not None
                                  or origin in ("built-in", "frozen")):
            return module or ""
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
_EMPTY_ENTRY: tuple[type | None, frozenset[str]] = (None, frozenset())


def _walked(name: str | None) -> bool:
    """Whether module `name`'s code is stated with what it reads (`own_source`, or installed plugin under
    `installed=True`)."""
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
        return _Sentinel(_NK.UNSPECIFIED, b"")
    if isinstance(value, tuple):
        return tuple(_jit_option_wrap(each) for each in value)
    return value


def _array_leaf(value: np.generic | np.ndarray, at: str) -> tuple[int, bytes]:
    raw_array = np.asarray(value)
    if raw_array.dtype.hasobject:
        raise Unestablished(
            f"{at}: an array of {raw_array.dtype} holds pointers, whose bytes fingerprint nothing"
        )
    digest_hex = _rime.blake3_array_fingerprint(
        str(raw_array.dtype),
        [int(dim) for dim in raw_array.shape],
        np.ascontiguousarray(raw_array).tobytes(),
    )
    kind = _NK.SCALAR_ARRAY if isinstance(value, np.generic) else _NK.ND_ARRAY
    return kind, digest_hex.encode()


def _data_leaf(value, at: str) -> tuple[int, bytes] | None:
    if isinstance(value, np.generic | np.ndarray):
        return _array_leaf(value, at)
    if type(value) is float:
        return _NK.FLOAT_BITS, value.hex().encode()
    if type(value) is complex:
        return _NK.COMPLEX_BITS, f"{value.real.hex()}|{value.imag.hex()}".encode()
    if type(value) is bytes:
        return _NK.BYTES, _rime.blake3_domain_bytes("dew.bytes.v1", value).encode()
    if isinstance(value, np.dtype):
        return _NK.DTYPE, str(value).encode()
    return None


def traceback_frames(traceback) -> list[str]:
    """Each frame of a JAX `traceback` as `dotted.module:12 (function)` independent of install root."""
    return [f"{_frame_module(frame.file_name)}:{frame.line_num} ({frame.function_name})"
            for frame in traceback.frames]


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


def _reached(kind: type, entry: tuple[type | None, frozenset[str]]) -> dict[type, frozenset[str]]:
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
    """Validates `terms.parameter_key` output iteratively, refusing `'object'` entries."""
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


def _named_field(tag: bytes, child, child_at: str, entry: tuple[type | None, frozenset[str]],
                 outer_at: str) -> tuple:
    return (_Synthetic(_NK.NAMED_FIELD, tag, [(child, child_at, entry)]), outer_at, entry)


def _reads_synthetic(
    function: types.FunctionType, at: str, entry: tuple[type | None, frozenset[str]]
) -> _Synthetic:
    named = function.__qualname__
    library = library_function(function)
    # A library function's globals its module's digest states: its cells alone are read.
    cells, read = (_sources.closed_over(function), {}) if library else _sources.function_reads(function)
    children: list = []
    for name, cell_val in sorted(cells.items()):
        if library and type(cell_val) is object:
            sentinel_tag = f"{function.__module__}\0{named}\0{name}".encode()
            node_val = _Sentinel(_NK.LIBRARY_SENTINEL, sentinel_tag)
        else:
            node_val = cell_val
        children.append(
            _named_field(f"c:{name}".encode(), node_val, f"{at} ({named}'s closure, {name})", entry, at)
        )
    if not library:
        for name, glob_val in sorted(read.items()):
            children.append(
                _named_field(f"g:{name}".encode(), glob_val, f"{at} ({named}'s global {name})", entry, at)
            )
    children.append(((function.__defaults__, function.__kwdefaults__), f"{at} ({named}'s defaults)", entry))
    return _Synthetic(_NK.FUNCTION_READS, b"", children)


def _class_def_synthetic(
    held: type, at: str, entry: tuple[type | None, frozenset[str]], kept: frozenset[str] | None
) -> _Synthetic:
    children: list = []
    for name, member in _sources.members(held, _walked):
        if kept is None or name in kept:
            children.append(
                _named_field(f"m:{name}".encode(), member, f"{at} ({held.__name__}.{name})", entry, at)
            )
    for field in _sources.generated_fields(held):
        fchildren: list = [
            (_Sentinel(_NK.MISSING, b"") if field.default is _sources.MISSING else field.default,
             f"{at} ({held.__name__}.{field.name})", entry),
            (_Sentinel(_NK.MISSING, b"") if field.factory is _sources.MISSING else field.factory,
             f"{at} ({held.__name__}.{field.name} factory)", entry),
        ]
        for part_name, part_val in field.parts:
            part_at = f"{at} ({held.__name__}.{field.name} {part_name})"
            fchildren.append(_named_field(f"p:{part_name}".encode(), part_val, part_at, entry, at))
        children.append((_Synthetic(_NK.GENERATED_FIELD, field.name.encode(), fchildren), at, entry))
    maker = type(held)
    if _walked(maker.__module__):
        children.append(
            _named_field(b"meta", maker, f"{at} ({held.__name__}'s metaclass)", entry, at)
        )
    options = _sources.generation_options(held)
    opt_payload = "\0".join(f"{k}={v!r}" for k, v in options)
    payload = f"{_coded(held.__module__, at)}\0{held.__qualname__}\0{opt_payload}".encode()
    return _Synthetic(_NK.CLASS_DEF, payload, children)


def _pytreedef_synthetic(tree, at: str, entry: tuple[type | None, frozenset[str]]) -> _Synthetic:
    node = tree.node_data()
    if node is None:
        return _Synthetic(_NK.TREE_LEAF if tree.num_leaves else _NK.TREE_NONE, b"", [])
    kind, held = node
    children: list = [
        (kind, at, entry),
        (held, f"{at} (a {kind.__qualname__}'s node data)", entry),
        *((child, at, entry) for child in tree.children()),
    ]
    return _Synthetic(_NK.TREE_NODE, b"", children)


_TOLD = frozenset(map(id, (_Synthetic, _Sentinel, str, int, bool, float, type(None))))
"""The exact types a walk's first check states (`_CanonWalker._visit_scalar_or_array`), most of its nodes', by
identity: a class need not hash."""

_CONTAINERS = frozenset(map(id, (tuple, list, dict, set, frozenset)))
"""Python's own containers, by identity, whose instances hold no attribute of their own, so no check for a
function, a module or a wrapper answers for one: stated by their members at once."""


def _record_fields(kind: type) -> list[str] | None:
    """The names of the fields that state an instance of `kind`, a class a generator made
    (`_sources.generated`), as `kind` stands now; None where a check the walk makes before a record's may
    answer for an instance: a subclass of a type stated otherwise, a Flax module (refused where bound), what
    JAX takes for an array by its `aval`, or a class naming another or answering for attributes it does not
    hold."""
    from dew.nn.kernels.options import OuterProgram

    names = _sources.field_names(kind) if _sources.generated(kind) else None
    # Flax is loaded where a module of its exists.
    flax_module = sys.modules.get("flax.linen.module")
    stated_otherwise = (np.generic, np.ndarray, np.dtype, Tracer, jax.Array, OuterProgram, PjitFunction,
                        types.ModuleType, logging.Logger, types.FunctionType, type, tuple, list, set,
                        frozenset, Mapping, functools.partial, types.MethodType, _rime_facts.TargetHandle,
                        _rime_facts.TargetView, *_RIME_VALUE_TYPES,
                        *(() if flax_module is None else (flax_module.Module,)))
    answering = ("__wrapped__", "__qualname__", "__getattr__", "__getattribute__")
    if names is not None and (issubclass(kind, stated_otherwise) or "aval" in names or hasattr(kind, "aval")
                              or any(name in vars(held) for held in kind.__mro__[:-1] for name in answering)):
        return None
    return names


def _names_another(value) -> bool:
    """Whether an instance of a plain record's class was itself given the name or the function of another
    (`functools.update_wrapper`), which the walk reads before its fields."""
    held = getattr(value, "__dict__", None)
    return held is not None and ("__wrapped__" in held or "__qualname__" in held)


class _CanonWalker:
    """Iterative reflection walker feeding Rust `CanonSession` in `O(V + E + B)` with zero recursion."""

    def __init__(self, known: Mapping[int, JSON], installed: bool, *, unordered: bool = False) -> None:
        from dew.nn.kernels.options import OuterProgram

        self.known = known
        self.installed = installed
        self.unordered = unordered
        self.outer_program_type = OuterProgram
        self.pytreedef_type = type(jax.tree.structure(()))
        self.session = _rime.CanonSession()
        self.pinned: list = []
        self.ctx_ids: dict[tuple[bool, int, frozenset[str]], int] = {}
        # Each class met, by its identity, with what `_record_fields` finds of it: asked once a walk and held
        # no longer, since a class may be registered as a mapping's or given an attribute between two.
        self.records: dict[int, tuple[type, list[str] | None]] = {}
        self.stack: list[tuple] = []

    def _ctx_id(self, entry: tuple[type | None, frozenset[str]], *, use_known: bool) -> int:
        key = (use_known, 0 if entry[0] is None else id(entry[0]), entry[1])
        cid = self.ctx_ids.get(key)
        if cid is None:
            cid = len(self.ctx_ids) + 1
            self.ctx_ids[key] = cid
        return cid

    def _push_children(self, node_id: int, children: list, *, use_known: bool) -> None:
        if not children:
            return
        slots = [0] * len(children)
        self.stack.append(("finish", node_id, slots))
        for pos in range(len(children) - 1, -1, -1):
            c_val, c_at, c_entry = children[pos]
            self.stack.append(("visit", c_val, c_at, c_entry, use_known, slots, pos))

    def _intern(
        self,
        cur,
        entry: tuple[type | None, frozenset[str]],
        *,
        use_known: bool,
        kind: int,
        payload: bytes,
    ) -> tuple[int, bool]:
        cid = self._ctx_id(entry, use_known=use_known)
        nid, inserted = self.session.intern_or_alloc(id(cur), cid, kind, payload)
        if inserted:
            self.pinned.append(cur)
        return nid, inserted

    def _visit_scalar_or_array(
        self,
        cur,
        cur_at: str,
        entry: tuple[type | None, frozenset[str]],
        *,
        use_known: bool,
    ) -> int | None:
        if isinstance(cur, _Sentinel):
            return self.session.alloc_node(cur.kind, cur.payload)
        if isinstance(cur, _Synthetic):
            nid = self.session.alloc_node(cur.kind, cur.payload)
            self._push_children(nid, cur.children, use_known=use_known)
            return nid
        if use_known and id(cur) in self.known:
            nid = self.session.alloc_node(_NK.KNOWN_OVERRIDE, b"")
            self._push_children(nid, [(self.known[id(cur)], cur_at, entry)], use_known=False)
            return nid
        t_cur = type(cur)
        if t_cur is str:
            return self.session.alloc_node(_NK.STR, cur.encode())
        if cur is None:
            return self.session.alloc_node(_NK.NULL, b"")
        if t_cur is bool:
            return self.session.alloc_node(_NK.BOOL, b"\x01" if cur else b"\x00")
        if t_cur is int:
            return self.session.alloc_node(_NK.INT, str(cur).encode())
        if (leaf := _data_leaf(cur, cur_at)) is not None:
            return self.session.alloc_node(leaf[0], leaf[1])
        if isinstance(cur, Tracer):
            raise Unestablished(f"{cur_at}: a value of a trace in progress")
        if isinstance(cur, jax.Array):
            if not cur.is_fully_addressable:
                raise Unestablished(f"{cur_at}: an array of JAX's this process holds only part of")
            from dew.algebra import terms

            dtype, bits = terms.held_bits(cur)
            bits_kind, bits_payload = _array_leaf(bits, cur_at)
            nid = self.session.alloc_node(_NK.JAX_ARRAY, b"\x01" if jax.typeof(cur).weak_type else b"\x00")
            self._push_children(nid, [
                (dtype, f"{cur_at}.dtype", entry),
                (_Sentinel(bits_kind, bits_payload), cur_at, entry),
                (cur.sharding, f"{cur_at}.sharding", entry),
            ], use_known=use_known)
            return nid
        return None

    def _visit_program_or_code(
        self,
        cur,
        cur_at: str,
        entry: tuple[type | None, frozenset[str]],
        *,
        use_known: bool,
    ) -> int | None:
        if isinstance(cur, self.outer_program_type):
            nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.OUTER_PROGRAM, payload=b"")
            if inserted:
                self._push_children(nid, [
                    (cur.function, f"{cur_at} (its function)", entry),
                    (cur.arguments, f"{cur_at} (its arguments)", entry),
                ], use_known=use_known)
            return nid
        if isinstance(cur, PjitFunction):
            wrapped_fn = getattr(cur, "__wrapped__", None)
            if wrapped_fn is None:
                raise Unestablished(
                    f"{cur_at}: a jitted {type(cur).__qualname__} recording no function it wraps"
                )
            if not _sources.hand_written(wrapped_fn, _walked) and (named := _named(cur, cur_at)) is not None:
                return self.session.alloc_node(_NK.NAMED, f"{named[0]}\0{named[1]}".encode())
            nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.JIT, payload=b"")
            if inserted:
                opts = _jit_options(cur)
                jchildren: list = [
                    (wrapped_fn, cur_at, entry),
                    *(_named_field(f"opt:{k}".encode(), _jit_option_wrap(v),
                                   f"{cur_at} (jit option {k})", entry, cur_at)
                      for k, v in sorted(opts.items())),
                ]
                self._push_children(nid, jchildren, use_known=use_known)
            return nid
        if isinstance(cur, types.ModuleType):
            mod_name = _coded(cur.__name__, cur_at)
            if not _walked(cur.__name__):
                return self.session.alloc_node(_NK.MODULE, f"{mod_name}\0unwalked".encode())
            nid, inserted = self._intern(
                cur, entry, use_known=use_known, kind=_NK.MODULE, payload=f"{mod_name}\0walked".encode()
            )
            if inserted:
                mchildren = [
                    _named_field(f"m:{mname}".encode(), member,
                                 f"{cur_at} ({cur.__name__}.{mname})", entry, cur_at)
                    for mname, member in _sources.members(cur, _walked)
                ]
                self._push_children(nid, mchildren, use_known=use_known)
            return nid
        if isinstance(cur, logging.Logger):
            return self.session.alloc_node(_NK.LOGGER, cur.name.encode())
        if isinstance(cur, types.FunctionType | type) and _walked(cur.__module__):
            return self._visit_walked_code(cur, cur_at, entry, use_known=use_known)
        if (wrapped_rule := _wrapping(cur, cur_at)) is not None:
            rule_kind, rule_parts = wrapped_rule
            nid, inserted = self._intern(
                cur, entry, use_known=use_known, kind=_NK.CUSTOM_RULE, payload=rule_kind.encode()
            )
            if inserted:
                rchildren = [
                    _named_field(pname.encode(), pval, f"{cur_at} (its {pname})", entry, cur_at)
                    for pname, pval in rule_parts.items()
                ]
                self._push_children(nid, rchildren, use_known=use_known)
            return nid
        if isinstance(cur, type) and "_dew_made" in vars(cur):
            nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.MADE_CLASS, payload=b"")
            if inserted:
                made_child = (vars(cur)["_dew_made"], f"{cur_at} (what made it)", entry)
                self._push_children(nid, [made_child], use_known=use_known)
            return nid
        if (named := _named(cur, cur_at)) is not None:
            return self.session.alloc_node(_NK.NAMED, f"{named[0]}\0{named[1]}".encode())
        if isinstance(cur, type):
            if "<locals>" in cur.__qualname__:
                raise Unestablished(
                    f"{cur_at}: the class {cur.__module__}.{cur.__qualname__}, made inside a function"
                )
            cls_tag = f"{_coded(cur.__module__, cur_at)}\0{cur.__qualname__}".encode()
            return self.session.alloc_node(_NK.CLASS, cls_tag)
        return None

    def _visit_walked_code(
        self,
        cur: types.FunctionType | type,
        cur_at: str,
        entry: tuple[type | None, frozenset[str]],
        *,
        use_known: bool,
    ) -> int:
        mod_name = _coded(cur.__module__, cur_at)
        if isinstance(cur, types.FunctionType):
            payload = f"fn\0{mod_name}\0{cur.__qualname__}\0{_code(cur.__code__)}".encode()
            nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.OWN, payload=payload)
            if inserted:
                self._push_children(nid, [(_reads_synthetic(cur, cur_at, entry), cur_at, entry)],
                                    use_known=use_known)
            return nid
        if "<locals>" in cur.__qualname__:
            raise Unestablished(
                f"{cur_at}: the class {cur.__module__}.{cur.__qualname__}, made inside a function"
            )
        payload = f"cls\0{mod_name}\0{cur.__qualname__}".encode()
        nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.OWN, payload=payload)
        if inserted:
            classes = [held for held in cur.__mro__ if _walked(held.__module__)]
            if _sources.own_source(cur.__module__):
                cdefs = [(_class_def_synthetic(held, cur_at, entry, None), cur_at, entry)
                         for held in classes]
            else:
                kept_map = _reached(cur, entry)
                cdefs = [
                    (_class_def_synthetic(held, cur_at, entry, kept_map.get(held, frozenset())),
                     cur_at, entry)
                    for held in classes
                ]
            self._push_children(nid, cdefs, use_known=use_known)
        return nid

    def _visit_container_or_callable(
        self,
        cur,
        cur_at: str,
        entry: tuple[type | None, frozenset[str]],
        *,
        use_known: bool,
    ) -> int | None:
        t_cur = type(cur)
        if isinstance(cur, tuple | list):
            nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.SEQUENCE, payload=b"")
            if inserted:
                self._push_children(nid, [
                    (t_cur, cur_at, entry),
                    *((each, f"{cur_at}[{pos}]", entry) for pos, each in enumerate(cur)),
                ], use_known=use_known)
            return nid
        if isinstance(cur, set | frozenset):
            nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.SET, payload=b"")
            if inserted:
                members = [(each, cur_at, entry) for each in cur]
                if self.unordered:
                    schildren = [
                        (t_cur, cur_at, entry),
                        (_Synthetic(_NK.UNORDERED_SET, b"", members), cur_at, entry),
                    ]
                else:
                    schildren = [(t_cur, cur_at, entry), *members]
                self._push_children(nid, schildren, use_known=use_known)
            return nid
        if isinstance(cur, Mapping):
            nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.MAP, payload=b"")
            if inserted:
                entries = [
                    (_Synthetic(_NK.MAP_ENTRY, b"",
                                [(k, cur_at, entry), (v, f"{cur_at}[{k!r}]", entry)]),
                     cur_at, entry)
                    for k, v in cur.items()
                ]
                if self.unordered:
                    mchildren = [
                        (t_cur, cur_at, entry),
                        (_Synthetic(_NK.UNORDERED_MAP, b"", entries), cur_at, entry),
                    ]
                else:
                    mchildren = [(t_cur, cur_at, entry), *entries]
                self._push_children(nid, mchildren, use_known=use_known)
            return nid
        if isinstance(cur, functools.partial):
            nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.PARTIAL, payload=b"")
            if inserted:
                self._push_children(nid, [
                    (t_cur, cur_at, entry),
                    (cur.func, cur_at, entry),
                    (cur.args, cur_at, entry),
                    (cur.keywords, cur_at, entry),
                ], use_known=use_known)
            return nid
        if isinstance(cur, types.MethodType):
            nid, inserted = self._intern(
                cur, entry, use_known=use_known, kind=_NK.METHOD, payload=cur.__name__.encode()
            )
            if inserted:
                function = cur.__func__
                receiver = cur.__self__ if isinstance(cur.__self__, type) else type(cur.__self__)
                walks = (self.installed and not _sources.own_source(receiver.__module__)
                         and _walked(receiver.__module__) and isinstance(function, types.FunctionType))
                body_names = _dispatched(function.__code__)[0] if walks else set()
                child_entry = (receiver, frozenset({cur.__name__, *body_names}))
                mchildren: list = [(cur.__self__, cur_at, child_entry)]
                if (isinstance(function, types.FunctionType)
                        and not _sources.own_source(function.__module__)
                        and _walked(function.__module__)):
                    mchildren.append((function, f"{cur_at}.{cur.__name__}", entry))
                self._push_children(nid, mchildren, use_known=use_known)
            return nid
        if isinstance(cur, types.FunctionType):
            payload = f"{_coded(cur.__module__, cur_at)}\0{cur.__qualname__}\0{_code(cur.__code__)}".encode()
            nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.FUNCTION, payload=payload)
            if inserted:
                self._push_children(nid, [(_reads_synthetic(cur, cur_at, entry), cur_at, entry)],
                                    use_known=use_known)
            return nid
        if (handle := _rime_facts.target_handle_of(cur)) is not None:
            payload = f"{type(cur).__module__}.{type(cur).__qualname__}\0{handle.semantic_key()}".encode()
            return self.session.alloc_node(_NK.NATIVE, payload)
        if isinstance(cur, _RIME_VALUE_TYPES):
            payload = f"{type(cur).__module__}.{type(cur).__qualname__}\0{cur!r}".encode()
            return self.session.alloc_node(_NK.NATIVE, payload)
        if _sources.generated_instance(cur):
            return self._visit_record(cur, _sources.field_names(t_cur), cur_at, entry, use_known=use_known)
        return None

    def _visit_record(
        self,
        cur,
        names: list[str],
        cur_at: str,
        entry: tuple[type | None, frozenset[str]],
        *,
        use_known: bool,
    ) -> int:
        """An instance of a class a generator made, by its type and its fields `names`."""
        nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.RECORD, payload=b"")
        if inserted:
            self._push_children(nid, [
                (type(cur), cur_at, entry),
                *(_named_field(name.encode(), getattr(cur, name, None), f"{cur_at}.{name}", entry, cur_at)
                  for name in names),
            ], use_known=use_known)
        return nid

    def _visit_library_value(
        self,
        cur,
        cur_at: str,
        entry: tuple[type | None, frozenset[str]],
        *,
        use_known: bool,
    ) -> int:
        from dew.algebra import terms

        key = terms.parameter_key(cur)
        if isinstance(key, tuple) and key[0] != "object":
            return self.session.alloc_node(_NK.NATIVE, _plain_check(key, cur_at))
        if isinstance(cur, xla_client.Traceback):
            return self.session.alloc_node(_NK.TRACEBACK, "\n".join(traceback_frames(cur)).encode())
        if isinstance(cur, self.pytreedef_type):
            syn = _pytreedef_synthetic(cur, cur_at, entry)
            nid = self.session.alloc_node(syn.kind, syn.payload)
            self._push_children(nid, syn.children, use_known=use_known)
            return nid
        if isinstance(cur, Format):
            nid = self.session.alloc_node(_NK.FORMAT, b"")
            self._push_children(nid, [(cur.layout, f"{cur_at}.layout", entry),
                                      (cur.sharding, f"{cur_at}.sharding", entry)], use_known=use_known)
            return nid
        if cur is Layout.AUTO:
            return self.session.alloc_node(_NK.LAYOUT_AUTO, b"")
        if isinstance(cur, jax.Device):
            return self.session.alloc_node(
                _NK.DEVICE, f"{cur.platform}\0{cur.id}\0{cur.device_kind}".encode()
            )
        if isinstance(cur, jax.sharding.Sharding) and jax.sharding.is_single_device_sharding(cur):
            [device] = cur.device_set
            nid = self.session.alloc_node(_NK.DEVICE_SHARDING, str(cur.memory_kind).encode())
            self._push_children(nid, [(device, cur_at, entry)], use_known=use_known)
            return nid
        t_cur = type(cur)
        if t_cur.__module__.partition(".")[0] in ("jax", "jaxlib"):
            slots = [slot for held in t_cur.__mro__ for slot in getattr(held, "__slots__", ())
                     if slot not in ("__weakref__", "__dict__")]
            names = [*slots, *vars(cur)] if hasattr(cur, "__dict__") else slots
            if names:
                unset = [name for name in names if not hasattr(cur, name)]
                if unset:
                    raise Unestablished(
                        f"{cur_at}: a {t_cur.__module__}.{t_cur.__qualname__} leaves "
                        f"{', '.join(sorted(unset))} unset, which has no form an identity can state"
                    )
                nid, inserted = self._intern(cur, entry, use_known=use_known, kind=_NK.OBJECT, payload=b"")
                if inserted:
                    ochildren = [
                        (t_cur, cur_at, entry),
                        *(_named_field(oname.encode(), getattr(cur, oname),
                                       f"{cur_at}.{oname}", entry, cur_at)
                          for oname in sorted(names)),
                    ]
                    self._push_children(nid, ochildren, use_known=use_known)
                return nid
        if (conv := _converter(cur)) is not None:
            conv_fn, takes_self, takes_field = conv
            nid = self.session.alloc_node(_NK.CONVERTER, bytes([int(takes_self), int(takes_field)]))
            self._push_children(nid, [(conv_fn, f"{cur_at}'s converter", entry)], use_known=use_known)
            return nid
        if _stateless(cur):
            nid = self.session.alloc_node(_NK.STATELESS, b"")
            self._push_children(nid, [(t_cur, f"{cur_at} (its type)", entry)], use_known=use_known)
            return nid
        raise Unestablished(
            f"{cur_at}: a {t_cur.__module__}.{t_cur.__qualname__} has no form an identity can state"
        )

    def _build_root(self, value, at: str) -> int:
        root_slot = [0]
        self.stack = [("visit", value, at, _EMPTY_ENTRY, True, root_slot, 0)]
        while self.stack:
            frame = self.stack.pop()
            if frame[0] == "finish":
                _, node_id, slots = frame
                self.session.set_children(node_id, slots)
                continue
            _, cur, cur_at, entry, use_known, target_list, slot_idx = frame
            kind, nid = type(cur), None
            # A value whose type alone settles its case is stated by it at once; any other is asked each
            # check in turn, and one `known` states is stated so first.
            if id(kind) not in _TOLD and not (use_known and id(cur) in self.known):
                if id(kind) in _CONTAINERS:
                    nid = self._visit_container_or_callable(cur, cur_at, entry, use_known=use_known)
                else:
                    if id(kind) not in self.records:
                        self.records[id(kind)] = kind, _record_fields(kind)
                    names = self.records[id(kind)][1]
                    if names is not None and not _names_another(cur):
                        nid = self._visit_record(cur, names, cur_at, entry, use_known=use_known)
            if nid is None:
                nid = self._visit_scalar_or_array(cur, cur_at, entry, use_known=use_known)
            if nid is None:
                nid = self._visit_program_or_code(cur, cur_at, entry, use_known=use_known)
            if nid is None:
                nid = self._visit_container_or_callable(cur, cur_at, entry, use_known=use_known)
            if nid is None:
                nid = self._visit_library_value(cur, cur_at, entry, use_known=use_known)
            target_list[slot_idx] = nid
        return root_slot[0]

    def walk(self, value, at: str) -> tuple[str, dict[str, int]]:
        return self.session.finalize(self._build_root(value, at))

    def walk_config_key(self, domain: str, value, at: str) -> str:
        return self.session.finalize_config_key(domain, self._build_root(value, at))


_LEGACY_CODES: weakref.WeakKeyDictionary[types.CodeType, str] = weakref.WeakKeyDictionary()


def _legacy_code(code: types.CodeType) -> str:
    """SHA-256 code-object digest preserved for pre-plan-19 `stated(..., legacy=...)` resumption."""
    if (digest := _LEGACY_CODES.get(code)) is not None:
        return digest
    constants = [_legacy_code(constant) if isinstance(constant, types.CodeType)
                 else sorted(map(repr, constant)) if isinstance(constant, frozenset) else repr(constant)
                 for constant in code.co_consts]
    read = (code.co_code.hex(), constants, code.co_names, code.co_varnames, code.co_freevars,
            code.co_cellvars, code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_flags)
    digest = _LEGACY_CODES[code] = hashlib.sha256(repr(read).encode()).hexdigest()
    return digest


def _legacy_data(value, at: str) -> JSON | None:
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


def _legacy_plain(key: Hashable, at: str) -> JSON:
    if isinstance(key, tuple):
        if len(key) == 3 and key[0] == "object":
            raise Unestablished(f"{at}: holds a {key[1]}, which has no form an identity can state")
        return [_legacy_plain(part, at) for part in key]
    if key is None or isinstance(key, bool | int | float | str):
        return key
    raise Unestablished(f"{at}: holds a {type(key).__module__}.{type(key).__qualname__}, which has no "
                        "form an identity can state")


class _WholeWalker:
    """Legacy JSON walker preserved for pre-plan-19 (`whole` / `shared`) data position resumption."""

    def __init__(self, known: Mapping[int, JSON], installed: bool) -> None:
        from dew.nn.kernels.options import OuterProgram

        self.known = known
        self.installed = installed
        self.outer_program_type = OuterProgram
        self.pytreedef_type = type(jax.tree.structure(()))
        self.graph = Graph()
        self.markers: list[tuple[int, Marker | None]] = []
        self.current_node = -1

    def _mark(self, marker: Marker) -> None:
        self.markers[self.current_node] = (self.markers[self.current_node][0], marker)

    def visit(self, value, at: str, entry: tuple[type | None, frozenset[str]] = _EMPTY_ENTRY) -> JSON:
        if id(value) in self.known:
            return self.known[id(value)]
        if (plain := _legacy_data(value, at)) is not None:
            return plain
        if value is None or type(value) in (bool, int, str):
            return value

        def made() -> JSON:
            previous = self.current_node
            self.current_node = len(self.markers)
            self.markers.append((id(value), None))
            try:
                return self._statement(value, at, entry)
            finally:
                self.current_node = previous

        return self.graph.node((id(value), entry), made)

    def _jit_option(self, value, at: str, entry: tuple[type | None, frozenset[str]]) -> JSON:
        if value is UNSPECIFIED:
            return "unspecified"
        if isinstance(value, tuple):
            return [self._jit_option(each, f"{at}[{index}]", entry) for index, each in enumerate(value)]
        return self.visit(value, at, entry)

    def _computed(self, value, at: str, entry: tuple[type | None, frozenset[str]]) -> JSON | None:
        if isinstance(value, Tracer):
            raise Unestablished(f"{at}: a value of a trace in progress")
        if isinstance(value, jax.Array):
            if not value.is_fully_addressable:
                raise Unestablished(f"{at}: an array of JAX's this process holds only part of")
            from dew.algebra import terms

            dtype, bits = terms.held_bits(value)
            return ["jax array", self.visit(dtype, f"{at}.dtype", entry), jax.typeof(value).weak_type,
                    _legacy_data(bits, at), self.visit(value.sharding, f"{at}.sharding", entry)]
        if isinstance(value, self.outer_program_type):
            return ["outer program", self.visit(value.function, f"{at} (its function)", entry),
                    self.visit(value.arguments, f"{at} (its arguments)", entry)]
        if isinstance(value, PjitFunction):
            wrapped = getattr(value, "__wrapped__", None)
            if wrapped is None:
                raise Unestablished(
                    f"{at}: a jitted {type(value).__qualname__} recording no function it wraps"
                )
            if not _sources.hand_written(wrapped, _walked) and (named := _named(value, at)) is not None:
                return ["named", named[0], named[1]]
            options = {k: self._jit_option(v, f"{at} (jit option {k})", entry)
                       for k, v in sorted(_jit_options(value).items())}
            return ["jit", self.visit(wrapped, at, entry), options]
        return None

    def _reads(self, fn: types.FunctionType, at: str, entry: tuple[type | None, frozenset[str]]) -> JSON:
        named = fn.__qualname__
        library = library_function(fn)
        cells, read = _sources.function_reads(fn)

        def closed(name: str, bound) -> JSON:
            if library and type(bound) is object:
                return ["a library's sentinel", fn.__module__, named, name]
            return self.visit(bound, f"{at} ({named}'s closure, {name})", entry)

        return {
            "closure": {name: closed(name, bound) for name, bound in sorted(cells.items())},
            "globals": {name: self.visit(bound, f"{at} ({named}'s global {name})", entry)
                        for name, bound in sorted(read.items())} if not library else {},
            "defaults": self.visit((fn.__defaults__, fn.__kwdefaults__), f"{at} ({named}'s defaults)", entry),
        }

    def _members(self, held, at: str, entry: tuple[type | None, frozenset[str]],
                 kept: frozenset[str] | None = None) -> JSON:
        return {name: self.visit(member, f"{at} ({held.__name__}.{name})", entry)
                for name, member in _sources.members(held, _walked) if kept is None or name in kept}

    def _class(self, held: type, at: str, entry: tuple[type | None, frozenset[str]],
               kept: frozenset[str] | None = None) -> JSON:
        fields: list[JSON] = []
        for field in _sources.generated_fields(held):
            row: list[JSON] = [
                field.name,
                "missing" if field.default is _sources.MISSING else self.visit(
                    field.default, f"{at} ({held.__name__}.{field.name})", entry),
                "missing" if field.factory is _sources.MISSING else self.visit(
                    field.factory, f"{at} ({held.__name__}.{field.name} factory)", entry),
            ]
            if field.parts:
                row.append({part: self.visit(part_value, f"{at} ({held.__name__}.{field.name} {part})", entry)
                            for part, part_value in field.parts})
            fields.append(row)
        maker = type(held)
        made = (self.visit(maker, f"{at} ({held.__name__}'s metaclass)", entry)
                if _walked(maker.__module__) else None)
        out: list[JSON] = [_coded(held.__module__, at), held.__qualname__,
                           self._members(held, at, entry, kept), fields, made]
        options = _sources.generation_options(held)
        return [*out, dict(options)] if options else out

    def _own(self, value: types.FunctionType | type, at: str,
             entry: tuple[type | None, frozenset[str]]) -> JSON:
        module = _coded(value.__module__, at)
        stated_name = ["own", module, value.__qualname__]
        self._mark(lambda steps: [*stated_name, "itself"])
        if isinstance(value, types.FunctionType):
            return [*stated_name, _legacy_code(value.__code__), self._reads(value, at, entry)]
        if "<locals>" in value.__qualname__:
            raise Unestablished(f"{at}: the class {value.__module__}.{value.__qualname__}, made inside a "
                                "function")
        classes = [held for held in value.__mro__ if _walked(held.__module__)]
        if _sources.own_source(value.__module__):
            return [*stated_name, [self._class(held, at, entry) for held in classes]]
        kept = _reached(value, entry)
        return [*stated_name, [self._class(held, at, entry, kept.get(held, frozenset())) for held in classes]]

    def _container(self, value, at: str, entry: tuple[type | None, frozenset[str]]) -> JSON | None:
        container_types = (tuple, list, set, frozenset, Mapping, functools.partial, types.MethodType)
        if isinstance(value, container_types) or _sources.generated_instance(value):
            kind = f"{type(value).__module__}.{type(value).__qualname__}"
            self._mark(lambda steps: ["again", kind, steps])
        if isinstance(value, tuple | list):
            return ["sequence", self.visit(type(value), at, entry),
                    [self.visit(each, f"{at}[{index}]", entry) for index, each in enumerate(value)]]
        if isinstance(value, set | frozenset):
            return [
                "set",
                self.visit(type(value), at, entry),
                [self.visit(each, at, entry) for each in value],
            ]
        if isinstance(value, Mapping):
            return [
                "map",
                self.visit(type(value), at, entry),
                [[self.visit(k, at, entry), self.visit(v, f"{at}[{k!r}]", entry)]
                 for k, v in value.items()],
            ]
        if isinstance(value, functools.partial):
            return ["partial", self.visit(type(value), at, entry), self.visit(value.func, at, entry),
                    self.visit(value.args, at, entry), self.visit(value.keywords, at, entry)]
        if isinstance(value, types.MethodType):
            function = value.__func__
            receiver = value.__self__ if isinstance(value.__self__, type) else type(value.__self__)
            walks = (self.installed and not _sources.own_source(receiver.__module__)
                     and _walked(receiver.__module__) and isinstance(function, types.FunctionType))
            body = _dispatched(function.__code__)[0] if walks else set()
            child_entry = (receiver, frozenset({value.__name__, *body}))
            held: list[JSON] = ["method", self.visit(value.__self__, at, child_entry), value.__name__]
            if isinstance(function, types.FunctionType) and not _sources.own_source(function.__module__) and (
                    _walked(function.__module__)):
                held.append(self.visit(function, f"{at}.{value.__name__}", entry))
            return held
        if isinstance(value, types.FunctionType):
            module = _coded(value.__module__, at)
            self._mark(lambda steps: ["itself", value.__qualname__])
            return ["function", module, value.__qualname__, _legacy_code(value.__code__),
                    self._reads(value, at, entry)]
        if _sources.generated_instance(value):
            return ["record", self.visit(type(value), at, entry),
                    [[name, self.visit(getattr(value, name, None), f"{at}.{name}", entry)]
                     for name in _sources.field_names(type(value))]]
        return None

    def _library(self, value, at: str, entry: tuple[type | None, frozenset[str]]) -> JSON:
        from dew.algebra import terms

        key = terms.parameter_key(value)
        if isinstance(key, tuple) and key[0] != "object":
            return ["native", _legacy_plain(key, at)]
        if isinstance(value, xla_client.Traceback):
            return ["traceback", list(traceback_frames(value))]
        if isinstance(value, self.pytreedef_type):
            return tree_shape(value, at, lambda child, at: self.visit(child, at, entry))
        if isinstance(value, Format):
            return ["format", self.visit(value.layout, f"{at}.layout", entry),
                    self.visit(value.sharding, f"{at}.sharding", entry)]
        if value is Layout.AUTO:
            return ["layout", "auto"]
        if isinstance(value, jax.Device):
            return ["device", value.platform, value.id, value.device_kind]
        if isinstance(value, jax.sharding.Sharding) and jax.sharding.is_single_device_sharding(value):
            [device] = value.device_set
            return ["device sharding", self.visit(device, at, entry), value.memory_kind]
        t_val = type(value)
        if t_val.__module__.partition(".")[0] in ("jax", "jaxlib"):
            slots = [slot for held in t_val.__mro__ for slot in getattr(held, "__slots__", ())
                     if slot not in ("__weakref__", "__dict__")]
            names = [*slots, *vars(value)] if hasattr(value, "__dict__") else slots
            if names:
                unset = [name for name in names if not hasattr(value, name)]
                if unset:
                    missing = ", ".join(sorted(unset))
                    raise Unestablished(
                        f"{at}: a {t_val.__module__}.{t_val.__qualname__} leaves {missing} unset, "
                        "which has no form an identity can state"
                    )
                return [
                    "object",
                    self.visit(t_val, at, entry),
                    [[name, self.visit(getattr(value, name), f"{at}.{name}", entry)]
                     for name in sorted(names)],
                ]
        if (conv := _converter(value)) is not None:
            conv_fn, takes_self, takes_field = conv
            return ["converter", self.visit(conv_fn, f"{at}'s converter", entry), takes_self, takes_field]
        if _stateless(value):
            return ["stateless", self.visit(t_val, f"{at} (its type)", entry)]
        raise Unestablished(
            f"{at}: a {t_val.__module__}.{t_val.__qualname__} has no form an identity can state"
        )

    def _statement(self, value, at: str, entry: tuple[type | None, frozenset[str]]) -> JSON:
        if (computed := self._computed(value, at, entry)) is not None:
            return computed
        if isinstance(value, types.ModuleType):
            module = _coded(value.__name__, at)
            if not _walked(value.__name__):
                return ["module", module, None]
            self._mark(lambda steps: ["module", module, "itself"])
            return ["module", module, self._members(value, at, entry)]
        if isinstance(value, logging.Logger):
            return ["logger", value.name]
        if isinstance(value, types.FunctionType | type) and _walked(value.__module__):
            return self._own(value, at, entry)
        if (rule := _wrapping(value, at)) is not None:
            kind, parts = rule
            return [
                kind,
                [[name, self.visit(part, f"{at} (its {name})", entry)] for name, part in parts.items()],
            ]
        if isinstance(value, type) and "_dew_made" in vars(value):
            return ["made class", self.visit(vars(value)["_dew_made"], f"{at} (what made it)", entry)]
        if (named := _named(value, at)) is not None:
            return ["named", named[0], named[1]]
        if isinstance(value, type):
            if "<locals>" in value.__qualname__:
                raise Unestablished(f"{at}: the class {value.__module__}.{value.__qualname__}, made inside a "
                                    "function")
            return ["class", _coded(value.__module__, at), value.__qualname__]
        if (container := self._container(value, at, entry)) is not None:
            return container
        return self._library(value, at, entry)


def _canon_walk(
    value, at: str, known: Mapping[int, JSON], *, installed: bool
) -> tuple[str, dict[str, int]]:
    """Iteratively reflects `value` into Rust `CanonSession` in `O(V + E + B)` with zero recursion."""
    return _CanonWalker(known, installed).walk(value, at)


def config_key(
    domain: str,
    value,
    at: str,
    known: Mapping[int, JSON] = _NONE_KNOWN,
    *,
    installed: bool = False,
) -> str:
    """Domain-separated portable canonical config key (`rime-canon::ConfigKey`), refusing graphs
    with non-portable unordered cyclic ties."""
    token = _INSTALLED.set(installed)
    try:
        return _CanonWalker(known, installed, unordered=True).walk_config_key(domain, value, at)
    finally:
        _INSTALLED.reset(token)


def stated_with_stats(value, at: str, known: Mapping[int, JSON] = _NONE_KNOWN, *,
                      installed: bool = False) -> tuple[str, dict[str, int]]:
    """Canonicalizes `value` in Rust `CanonSession` (`O(V + E + B)`) and returns
    `(versioned_digest, stats)` without materializing an expanded JSON tree."""
    token = _INSTALLED.set(installed)
    try:
        return _canon_walk(value, at, known, installed=installed)
    finally:
        _INSTALLED.reset(token)


def stated(value, at: str, known: Mapping[int, JSON] = _NONE_KNOWN, *, installed: bool = False,
           whole: bool = False, legacy: Literal["whole", "shared"] | None = None) -> JSON:
    """`value` as a canonical versioned identity string (`canon:v4:<blake3>`) equal in every process that
    holds an equal value, computed in `O(V + E + B)` via Rime (`rime.CanonSession`).

    With `whole` (or `legacy="whole"`), writes the legacy expanded JSON form (`dew._canonical.whole`) for
    pre-plan-18 data position resumption; with `legacy="shared"`, writes the plan-18 shared canonical JSON
    form (`dew._canonical.canonical`) for plan-18 data position resumption (`dew.data.plan`)."""
    mode = "whole" if whole else legacy
    if mode is not None:
        if mode not in ("whole", "shared"):
            raise ValueError(f"unknown legacy stated mode: {mode!r}")
        token = _INSTALLED.set(installed)
        try:
            walker = _WholeWalker(known, installed)
            root = walker.visit(value, at)
            return (written_whole(root, walker.graph, walker.markers)
                    if mode == "whole" else legacy_canonical(root, walker.graph))
        finally:
            _INSTALLED.reset(token)
    digest, _ = stated_with_stats(value, at, known, installed=installed)
    return digest


def tree_shape(tree, at: str, again: Callable[..., JSON]) -> JSON:
    """A tree's structure node by node (retained for `dew.objectives.drawn.held_signature`)."""
    node = tree.node_data()
    if node is None:
        return "leaf" if tree.num_leaves else "none"
    kind, held = node
    return ["node", again(kind, at=at), again(held, at=f"{at} (a {kind.__qualname__}'s node data)"),
            [tree_shape(child, at, again) for child in tree.children()]]
