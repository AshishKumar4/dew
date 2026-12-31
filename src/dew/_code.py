"""The digest of the code a record of what Dew computed is a function of (`code_digest`): its producer's
modules and every module of Dew's their code can import (`dew._imports.Walk`, the one reader of the imports a
module's run executes), so a record is computed again where that code changed and kept where Dew changed
elsewhere (row 10743: every record keyed by the whole package, any edit certified every launch again). An
import by a name its code computes is a dynamic site, named by the expression it imports: each of Dew's is
reviewed (`REVIEWED`) or resolved by the literal table it selects from (`SELECTED`), and a closure holding
any other, or a lazy table no literal states, is keyed by the whole package instead (`whole_digest`),
logged, so a site added unreviewed costs warm records, never a stale one.

Every read is of one snapshot of the tree a process takes (`_TREE`: each module's file as it is first
looked up, its bytes as first read), so a closure and its digest state one revision, the one its imports
read, and a digest reads, and lists, its closure's files alone: a test of a kernel's records reads
the files its kernel's code is, not every file of Dew's (2026-11-23: a snapshot that read every file whole
made each such test's CI key every file of Dew's, so any edit anywhere ran 61% of the suite again). A
closure is walked once a tree and kept in Dew's cache, so a start reads its files' bytes, not their syntax:
a walk parses an op's 153 files in about a second.

A process's digests are of its files as it first reads them: a source file of Dew's edited in place inside a
running process is not supported (a module imported before the edit runs code its digest does not state).
Edit a checkout no process runs, or start the process again; a module made a package or a package a module
under a running process is untied, its records keyed by that process alone (`_tied`)."""

import contextlib
import dataclasses
import functools
import hashlib
import inspect
import json
import logging
import os
import re
import sys
import threading
import types
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Protocol, overload, runtime_checkable

import rime as _rime

from dew import _environment
from dew._cache import VERSION_FILE, keep, kept_beside, read_kept
from dew._imports import SeededModule, Walk, beneath
from dew._interrupts import interrupts_held
from dew._records import JSON
from dew._sources import function_reads, own_source

_log = logging.getLogger(__name__)

SOURCE = Path(__file__).resolve().parent.parent
"""The directory holding Dew's packages: a checkout's src, an installation's site-packages."""
_SOURCE_STR = os.fspath(SOURCE)

PACKAGES = ("dew", "_dew_torch")
"""Dew's packages, each a module of which a closure follows; every other import is a library's, which its
release states."""

REVIEWED = {
    "dew._exports:lookup.__getattr__:module":
        "a lazily exporting package's `_EXPORTS` value, each name a closure reads resolved to its module",
    "dew._exports:lookup.__getattr__:modules[name]":
        "a lazily exporting package's own module of an `_EXPORTS` value, resolved as the name is",
    "dew.nn.kernels:__getattr__:f'{__name__}.{module}'":
        "the package's `_NAMED` value, each name a closure reads resolved to its module",
    "dew._devices:cublas_version:f'jax_{build}_plugin._versions'": "JAX's CUDA plugin's version reader",
    "dew.nn.kernels.restarts:_asks:module":
        "the module of a fact a kept program's record names (`_facts.traced_fact`), whose trace read it: the "
        "record is kept under the digest of all of Dew's code (`restarts.place`)",
    "dew.nn.kernels.value_json:_module:module":
        "the module a kernel's stored picks name, an op's class or a hook: a launch's records key on the "
        "code of each (`report.launch_code`)",
    "dew.quantization:_qwix:module": "Qwix's modules, a library's",
    "dew.nn.kernels.lowering_workers:_variable:module":
        "the module of a context variable a shipped launch's recipe names (Dew's or a library's), a lowering "
        "worker imports to set it: it reaches a kernel's body only as a state its launch's identity holds",
    "dew.nn.kernels.lowering_workers:_variable_names:sys.modules":
        "a module already imported: the context variables its namespace holds, which a recipe names",
    "dew.registry:imported:module":
        "a class a record names, a model's: it reaches a kernel's launch only as its op's fields and hooks, "
        "whose code a launch's records key on (`report.launch_code`)",
    "dew.registry:_holds:module": "the base class of a registry's kind, as `dew.registry:imported:module`",
    "dew.registry:import_trusted:package": "a package the run trusts, as `dew.registry:imported:module`",
    "dew.registry:import_trusted:module": "a trusted package's module a record names, as its package",
    "dew.registry:module_from_file:<loader>": "a user's file a run names, the user's code",
    "dew.clusters:tpu_chips:<loader>":
        "JAX's hardware_utils, read by its file to count TPU chips: JAX's code",
    "dew.telemetry.benchmark:_lexer:<loader>":
        "dew/_xla_flags.py beside the instrument, read by its file as the instrument loads into an arm's "
        "process whose Dew may state none: Dew's own module, a closure of Dew's GPU code holding it through "
        "dew._devices",
    "dew.data.sources.codec:_dataclass_decoded:module":
        "a dataclass a stored artifact names, rebuilt as data from its fields, as "
        "`dew.registry:imported:module`",
    "dew.interop.parts:_known_class:module":
        "a library's class a checkpoint's parts name (transformers'), its release stating its code",
    **dict.fromkeys((
        "dew.registry:_importable:sys.modules", "dew._members:declared_type:sys.modules",
        "dew.registry:imported:sys.modules", "dew.registry:module_from_file:sys.modules",
        "dew._members:parameter_type:sys.modules"),
        "a module already imported, by its name or a record-named class's: whether it is, or its namespace, "
        "which a class's annotations are evaluated among, as `dew.registry:imported:module`"),
    **dict.fromkeys((
        "dew._annotations:<module>:sys.modules", "dew._annotations:<module>:importlib.import_module",
        "dew._annotations:<module>:__import__"),
        "what finds a module by name, held to compare what a step's code names with, never looked up here"),
    "dew._annotations:_global:getattr(builtins, name)":
        "one of Python's builtins by the name the code a statement reads loads it by (`dew._annotations`)",
    "dew._stated:_type_ask:getattr(builtins, qualname, None)":
        "one of Python's builtins by its qualname to verify a builtin type's identity (`dew._stated`)",
    **dict.fromkeys((
        "dew._annotations:_called:sys.modules", "dew._annotations:_readers:sys.modules",
        "dew._annotations:_followed:sys.modules", "dew._annotations:_imports:sys.modules",
        "dew._cache:unintercepted:sys.modules", "dew._devices:_seen:sys.modules",
        "dew._devices:backend_open:sys.modules", "dew._devices:flags_hold:sys.modules",
        "dew._code:_tied:sys.modules",
        "dew._sources:file_of:sys.modules", "dew._sources:function_reads:sys.modules",
        "dew._imported:_found:sys.modules", "dew._imported:folders:sys.modules",
        "dew._imported:imported_code:sys.modules", "dew._imported:proves:sys.modules",
        "dew._imported:standing:sys.modules",
        "dew._sources:generated_fields:sys.modules", "dew._sources:own_folder:sys.modules",
        "dew._sources:own_source:sys.modules",
        "dew._sources:recorded:sys.modules", "dew._sources:source_file:sys.modules",
        "dew._stated:_converter:sys.modules", "dew._stated:_function_ask:sys.modules",
        "dew._stated:_has_coded_source:sys.modules", "dew._stated:_named:sys.modules",
        "dew._stated:_named_function_entry:sys.modules", "dew._stated:_record_fields:sys.modules",
        "dew._stated:_record_fields_cached:sys.modules", "dew._stated:_stateless:sys.modules",
        "dew._stated:_walked:sys.modules", "dew._stated:_wrapping:sys.modules",
        "dew.data.pipeline:_main_importable:sys.modules", "dew.nn.dense:providing:sys.modules",
        "dew.nn.qwix_rules:interception_token:sys.modules",
        "dew.nn.programs:_primitive_places:sys.modules",
        "dew.nn.kernels.kept_lowerings:_stated_code:sys.modules",
        "dew.quantization:_quantized_array:sys.modules",
        "dew.data.sources.memory:_table_records:sys.modules", "dew.data.storage:is_filesystem:sys.modules"),
        "a module this process already imported, a library's, the user's or the one defining a value it "
        "holds, read by its variables or the name that value states: it imports none of Dew's"),
}
"""Each dynamic import site of Dew's (`module:function:expression`) whose code a closure need not follow,
and why: a changed or added site is another site, unreviewed until it is."""

SELECTED = {"dew.quantization:_complex_in_float.get_intercept_map:module": "UNQUANTIZED"}
"""Each dynamic import site that imports the modules of the dotted names a literal table of its module holds
(`module.function` keys), which a closure follows as it follows a stated import."""

class Unscoped(Exception):
    """The code a record would key on reaches past what a closure of its modules bounds (`scoped_digest`):
    an import by a computed name not `REVIEWED`, a file gone since the tree was listed, or one no revision
    ties."""


class _Unreviewed(Exception):
    """A closure holding dynamic import sites not `REVIEWED`, which its message names."""


@functools.cache
def _closure_digest(roots: tuple[str, ...], apart: tuple[str, ...] = ()) -> str:
    """The digest of the modules `roots` name and every module of Dew's their code can import (`closure`),
    passing through none `apart` names, each by its path and contents as this process's snapshot of the tree
    holds them (`_digest`); raising `_Unreviewed`, `_Changed` or `_Untied` where no closure bounds it."""
    modules, sites = _kept_closure(roots, apart)
    unreviewed = sorted(set(sites) - REVIEWED.keys())
    if unreviewed:
        raise _Unreviewed(", ".join(unreviewed))
    return _digest(modules)


@functools.cache
def code_digest(*roots: str, apart: tuple[str, ...] | None = None) -> str:
    """The digest of the modules `roots` name and every module of Dew's their code can import (`closure`),
    each by its path and contents as this process's snapshot of the tree holds them (`_TREE`), the
    release's version (`dew._version`) not read: what a record of what those modules computed keys on.
    `apart`, where given, leaves out the modules it names and those the roots reach only through them
    (`closure`'s walk passes through none, nor reads their files or import sites): code whose results the
    record reads only as values its key holds (a certification's
    verdicts, which a stored kernel decision's key holds as the configs refused, `kernel_names.record_code`).
    The whole package's (`whole_digest`) where the closure holds a dynamic import site not `REVIEWED`,
    which is logged (its code could import any module), or where a file the walk reads is gone since the
    tree was listed (`_Changed`): keyed by the snapshot, as the process's imports are by the tree they
    read."""
    try:
        # One call shape a closure's digest is cached by (`scoped_digest`'s, `apart` left out).
        return _closure_digest(roots) if apart is None else _closure_digest(roots, apart)
    except _Unreviewed as unreviewed:
        # Its text: a log that keeps its records keeps what they hold, an exception's every caller's frame
        # with it (a server's step, and the server past its last name).
        _log.warning("the code of %s imports by computed names at %s, none reviewed "
                     "(dew._code.REVIEWED): its records are keyed by all of Dew's code",
                     ", ".join(roots), str(unreviewed))
        return whole_digest()
    except _Changed:
        return whole_digest()
    except _Untied as untied:
        return _untied_digest(str(untied))


@functools.cache
def scoped_digest(*roots: str) -> str:
    """`code_digest` where a closure of `roots` bounds it, refused (`Unscoped`) where that would key on every
    file of Dew's or on this process alone: what a record keyed only by the code it names reads (a rung,
    `dew.training.rungs`), which keeps none rather than one every edit moves (row 15198)."""
    try:
        return _closure_digest(roots)
    except _Unreviewed as unreviewed:
        raise Unscoped(f"the code of {', '.join(roots)} imports by computed names at {unreviewed}, none "
                       "reviewed (dew._code.REVIEWED)") from None
    except (_Changed, _Untied) as unread:
        raise Unscoped(f"the code of {', '.join(roots)} is not the tree this process imported: "
                       f"{unread or 'a file is gone since the tree was listed'}") from None


@functools.cache
def _rime_parts() -> dict[str, str]:
    """The digest of the sources behind each public name of the installed `rime`, as its wheel states them
    (`rime/parts.json`): a release moves the names it changed alone."""
    return json.loads((Path(_rime.__file__).parent / "parts.json").read_text())["names"]


_RIME_IMPORT = re.compile(rb"^[ \t]*import rime(?: as (\w+))?[ \t]*$", re.M)


@functools.cache
def _rime_alias_pattern(alias: bytes) -> re.Pattern[bytes]:
    return re.compile(rb"(?<![\w.`\"'])" + alias + rb"\b(?:\.(\w+))?")


@functools.cache
def _rime_names(relative: str) -> frozenset[str]:
    """The public names of `rime` the file at `relative` takes of it, by its text: each attribute of the
    module it imports, a composite's name (`rime.gemm`) being none of the package's; every one where it uses
    the module without naming an attribute (`getattr`) or imports from it by name."""
    text = _read(relative)
    if b"rime" not in text:
        return frozenset()
    found = {alias or b"rime" for alias in _RIME_IMPORT.findall(text)}
    if not found:
        return frozenset(_rime_parts()) if b"from rime import" in text else frozenset()
    text = _RIME_IMPORT.sub(b"", text)
    if b"from rime import" in text:
        return frozenset(_rime_parts())
    taken = {name for alias in found for name in _rime_alias_pattern(alias).findall(text)}
    if b"" in taken:
        return frozenset(_rime_parts())
    return frozenset(name.decode() for name in taken) & _rime_parts().keys()


@functools.cache
def whole_digest() -> str:
    """The digest of every module of Dew's as this process's snapshot holds them (`_TREE`), the release's
    version not read: what a record of code no closure bounds keys on (a launch with a hook,
    `provenance_code`; a rung, a verified mapping, a saved source's export), which reads every file. A
    file gone since the tree was listed is none of it. Every file of the packages is read, a module's whose
    name is no identifier among them (importlib loads `dew/extra-name.py`), and every name of `rime`'s.
    Where `DEW_CODE_ID` is set, that name's digest and no file read: a run named as no other is, a test's,
    finds the records it and its children made and no other's."""
    if named := _environment.read("DEW_CODE_ID"):
        return hashlib.sha256(f"named\0{named}".encode()).hexdigest()
    digest = hashlib.sha256()
    try:
        for relative in _listed():
            with contextlib.suppress(_Changed):
                digest.update(_module_digest_chunk(relative))
    except _Untied as untied:
        return _untied_digest(str(untied))
    digest.update(f"rime\0{sorted(_rime_parts().items())}\0".encode())
    return digest.hexdigest()


@functools.cache
def _untied_digest(why: str) -> str:
    """A digest no other process computes: this process's code where a file it reads cannot be tied to the
    revision it imported (`_Untied`), so no record it keys is another process's, nor kept for one."""
    _log.warning("%s: records this process computes are keyed by it alone", why)
    return hashlib.sha256(b"untied\0" + os.urandom(16)).hexdigest()


def _digest(modules: Collection[str]) -> str:
    """The digest of `modules` by their paths and contents as this process's snapshot holds them
    (`_contents`): the files of `modules` alone are read, plus the sources of each name of `rime` they take
    (`_rime_names`)."""
    digest = hashlib.sha256()
    taken: set[str] = set()
    for module in sorted(modules):
        relative = _TREE[module]
        digest.update(_module_digest_chunk(relative))
        taken |= _rime_names(relative)
    for name in sorted(taken):
        digest.update(f"rime.{name}\0{_rime_parts()[name]}\0".encode())
    return digest.hexdigest()


def _contents(module: str) -> str:
    """The digest of `module`'s contents as this process's snapshot holds them (`_source`)."""
    return _contents_at(_TREE[module])


@functools.cache
def _contents_at(relative: str) -> str:
    """The digest of the file at `relative` under `SOURCE` as this process first read it (`_read`)."""
    return hashlib.sha256(_read(relative)).hexdigest()


@functools.cache
def _module_digest_chunk(relative: str) -> bytes:
    """Pre-encoded path + content digest frame for `_digest` and `whole_digest`."""
    return f"{relative}\0{_contents_at(relative)}\0".encode()


def provenance(values: Sequence[object]) -> frozenset[str] | None:
    """The modules of Dew's defining `values` and every value they hold (a dataclass's fields', a
    collection's members): a class's own module, any other value's class's, none for a library's or the
    user's own, whose release or source states it. None, the whole package, where any is a callable no class
    of Dew's states (`stated_class`): a function (a hook, a prepared one), a bound method, a library's
    wrapper (a `functools.partial`) or an instance of a class made in a function. A kernel's identity traces
    a hook at one tile alone, and no value names the code a wrapper calls
    (row 10743). A callable instance of a class of Dew's at its module's top level (a Flax module, a
    template's hook such as `Capped`) is its class's code, as any other instance is, its fields walked as
    theirs are."""
    parts = [part for value in values for part in _held(value)]
    if any(callable(part) and not isinstance(part, type) and not stated_class(type(part)) for part in parts):
        return None
    modules = {(part if isinstance(part, type) else type(part)).__module__ for part in parts}
    return frozenset(module for module in modules if _path(module) is not None)


def reached(values: Sequence[object]) -> tuple[frozenset[str], tuple[Callable | types.ModuleType, ...]]:
    """The modules of Dew's whose code `values` can run, and the callables among them whose code none of these
    reads: each value they hold (`_held`) a class's own module, an instance's class's, and a callable's what
    it runs. A function its own module (its code, and every module of Dew's that module imports, which the
    names it reads are) with the values its closure's cells and its defaults hold, and a user's function each
    global it reads too (`function_reads`). A module among the values held, however reached (a global, a
    closure's cell, a default), is its own code: one of Dew's that module, one of the user's, whose calls
    nothing here ties, among the second, a library's none (rows 15198, 15210: a step calling a helper of
    Dew's through a module's alias, global or held, read none of the helper's code); a bound method its
    receiver and its function; a wrapper what it wraps (a `functools.partial`'s function and arguments, a
    wrapped function's `__wrapped__`, a wrapper's class the class it wraps and its wrapper's spec, as
    `Quantization.apply` makes one); a builtin its receiver. A callable that holds none of these (an
    instance of a library's class with no function to read) is among the second, its code none of Dew's
    states: what reads a step's code keys none on it (`dew.training.rungs`). A library's module and a user's
    own are no module of Dew's: its release, or its code as an identity states it, states it."""
    from dew.registry import wrapper_layers

    modules: set[str] = set()
    unread: list[Callable | types.ModuleType] = []
    seen: set[int] = set()
    pending = list(values)
    while pending:
        for part in _held(pending.pop()):
            if id(part) in seen:
                continue
            seen.add(id(part))
            if isinstance(part, types.ModuleType):
                if _path(part.__name__) is not None:
                    modules.add(part.__name__)
                elif own_source(part.__name__):
                    unread.append(part)
                continue
            kind = part if isinstance(part, type) else type(part)
            modules.add(kind.__module__)
            # A wrapper's class (`dew.registry.WrapperClass`: Qwix's subclass a `Quantization` makes) runs the
            # class it wraps under its wrapper's spec: each layer's spec a value it holds, the class within
            # its code.
            kind, layers = wrapper_layers(kind)
            pending.extend(layer._dew_wrapper() for layer in layers)
            modules.add(kind.__module__)
            if isinstance(part, type) or not callable(part) or stated_class(kind):
                continue
            if isinstance(part, types.FunctionType):
                modules.add(part.__module__)
                for cell in part.__closure__ or ():
                    # A cell its function has yet to fill holds nothing.
                    with contextlib.suppress(ValueError):
                        pending.append(cell.cell_contents)
                pending.extend([*(part.__defaults__ or ()), *list((part.__kwdefaults__ or {}).values())])
                if own_source(part.__module__):
                    pending.extend(list(function_reads(part)[1].values()))
            elif isinstance(part, types.MethodType):
                pending.extend([part.__self__, part.__func__])
            elif isinstance(part, functools.partial):
                pending.extend([part.func, *part.args, *list(part.keywords.values())])
            elif isinstance(part, types.BuiltinFunctionType | types.BuiltinMethodType):
                pending.extend([] if isinstance(part.__self__, types.ModuleType) else [part.__self__])
            elif (inner := inspect.unwrap(part)) is not part:
                pending.append(inner)
            else:
                unread.append(part)
    return frozenset(module for module in modules if _path(module) is not None), tuple(unread)


def _slots(kind: type) -> tuple[str, ...]:
    """The attribute slots `kind` and its bases declare (`__slots__`), their own `__dict__` and weak
    reference slots left out."""
    declared = (vars(klass).get("__slots__", ()) for klass in kind.__mro__)
    return tuple(name for names in declared for name in ((names,) if isinstance(names, str) else names)
                 if name not in ("__dict__", "__weakref__"))


def stated_class(kind: type) -> bool:
    """Whether `kind`'s code is a module of Dew's, which defines it at its top level, so an instance's code is
    that module's and what it imports (`code_digest`)."""
    return _path(kind.__module__) is not None and "<locals>" not in kind.__qualname__


def op_provenance(op, arguments: Mapping[str, object]) -> frozenset[str] | None:
    """A kernel launch's provenance (`provenance`): its op's class, its fields' values and the hooks among its
    `arguments` (`op.HOOKS`), which a certification's verdict and an attention choice key on."""
    fields = ([getattr(op, field.name) for field in dataclasses.fields(type(op))]
              if dataclasses.is_dataclass(type(op)) else [])
    return provenance([type(op), *fields, *(value for name, value in arguments.items() if name in op.HOOKS)])


def scoped_code(root: str, modules: Collection[str]) -> list[str]:
    """`provenance_code` of `root` and `modules` by each one's `scoped_digest`: refused (`Unscoped`) where
    any would key on every file of Dew's or this process alone."""
    return [scoped_digest(module) for module in (root, *sorted(modules))]


def provenance_code(root: str, provenance: frozenset[str] | None, *,
                    apart: tuple[str, ...] | None = None) -> list[str]:
    """The digests (`code_digest`) of the code a record of `root`'s, of values whose `provenance` it names,
    keys on: `root`'s and each module's of `provenance`, each but the code `apart` names (`code_digest`'s
    `apart`), or the whole package's (`whole_digest`) where it is None."""
    if provenance is None:
        return [whole_digest()]
    modules = (root, *sorted(provenance))
    return [code_digest(module) if apart is None else code_digest(module, apart=apart) for module in modules]


DATA_PACKAGES = frozenset({"builtins", "numpy", "jax", "jaxlib", "ml_dtypes", "rime"})
"""The packages whose instances a value holds as data, no code of their own run as Dew's code reads them."""


def states_its_code(values: Sequence[object]) -> bool:
    """Whether every value `values` hold (`_held`) is a class, data (`DATA_PACKAGES`) or an instance of a
    class of Dew's (`stated_class`): none a function, a library's wrapper or an instance of a user's class,
    whose code no module of Dew's states."""
    return not any(not isinstance(part, type) and not stated_class(type(part))
                   and type(part).__module__.partition(".")[0] not in DATA_PACKAGES
                   for value in values for part in _held(value))


@runtime_checkable
class _Untraced(Protocol):
    @classmethod
    def _untraced(cls) -> Mapping[str, str]: ...


def _untraced_names(value) -> frozenset[str]:
    return frozenset(type(value)._untraced()) if isinstance(value, _Untraced) else frozenset()


def _held(value) -> Sequence[object]:
    """`value` and every value it holds: a dataclass's fields', a plain class of Dew's attributes, a
    sequence's or a set's members, a mapping's values, each once however often it is held, so a graph that
    holds itself (a cyclic hook graph's) ends."""
    found: list[object] = []
    seen: set[int] = set()
    pending = [value]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        found.append(current)
        if dataclasses.is_dataclass(current) and not isinstance(current, type):
            skipped = _untraced_names(current)
            pending.extend(getattr(current, field.name) for field in dataclasses.fields(current)
                           if field.name not in skipped)
        elif isinstance(current, (tuple, list, frozenset, set)):
            pending.extend(current)
        elif isinstance(current, Mapping):
            pending.extend(list(current.values()))
        elif not isinstance(current, type) and stated_class(type(current)):
            # A plain class of Dew's holds its values as attributes (an objective's criterion, its model): in
            # its `__dict__`, and in the slots its classes declare where they do (a slotted class has none).
            # Respect `Objective._untraced()` exclusions across nested objectives (row 18761).
            skipped = _untraced_names(current)
            if type(current).__dictoffset__:
                pending.extend(val for name, val in list(vars(current).items()) if name not in skipped)
            pending.extend(getattr(current, name) for name in _slots(type(current))
                           if name not in skipped and hasattr(current, name))
    return found


class _Changed(Exception):
    """A source file the tree's listing named is gone (`_TREE`)."""


class _Untied(Exception):
    """A source file of a module this process imported whose bytes are not those it imported (`_tied`)."""


def _listed() -> list[str]:
    """Each Python file of Dew's packages, by its path under `SOURCE`, a module's whose name is no identifier
    among them, but the release's version (`VERSION_FILE`) and a file a link places outside `SOURCE`: a
    listing of the whole tree, which `whole_digest` alone reads (a directory listed is a read of it)."""
    root = os.path.realpath(SOURCE)
    files = []
    for package in PACKAGES:
        found = []
        # A linked directory is not entered, as a recursive glob enters none, and only a linked file can
        # lead outside `SOURCE`: resolving every path stat'ed each of its parts, seconds on a shared mount.
        for directory, _, names in os.walk(SOURCE / package):
            for name in names:
                path = os.path.join(directory, name)
                relative = Path(path).relative_to(SOURCE).as_posix()
                if (name.endswith(".py") and relative != _VERSION_RELATIVE
                        and not (os.path.islink(path)
                                 and not os.path.realpath(path).startswith(root + os.sep))):
                    found.append(relative)
        files.extend(sorted(found, key=lambda each: each.split("/")))
    return files


_VERSION_RELATIVE = f"dew/{VERSION_FILE}"


class _Missing:
    """Sentinel for uncached `_Tree.looked` entries."""


_UNLOOKED = _Missing()


class _Tree(Mapping[str, str]):
    """Dew's modules by name, each looked up as it is asked for, its file's path under `SOURCE`: no directory
    is listed, so a closure's walk reads, and its run is keyed by, the files of its closure alone. Each name's
    answer is the snapshot's (`looked`), the same at every later ask. None is looked for where no directory
    could hold it (`_holds`): a walk asks for each name one module takes of another, and nine in ten of the
    places it looked at were beneath a module that has none."""

    def __init__(self) -> None:
        self.looked: dict[str, str | None] = {}
        self.directories: dict[str, bool] = {}
        self._lock = threading.Lock()

    def _lookup(self, module: str) -> str | None:
        cached = self.looked.get(module, _UNLOOKED)
        if not isinstance(cached, _Missing):
            return cached
        above = module.rpartition(".")[0]
        found = _located(module) if not above or self._holds(above) else None
        with interrupts_held(), self._lock:
            return self.looked.setdefault(module, found)

    def _holds(self, package: str) -> bool:
        """Whether a directory of `package`'s name is there, as this snapshot first found it."""
        above = package.rpartition(".")[0]
        if not above:
            return package in PACKAGES
        if package not in self.directories:
            self.directories[package] = self._holds(above) and os.path.isdir(
                f"{_SOURCE_STR}/{package.replace('.', '/')}")
        return self.directories[package]

    @overload
    def get(self, key: str, /) -> str | None: ...

    @overload
    def get(self, key: str, /, default: str) -> str: ...

    @overload
    def get[T](self, key: str, /, default: T) -> str | T: ...

    def get[T](self, key: str, default: T | None = None) -> str | T | None:
        found = self._lookup(key)
        return default if found is None else found

    def __getitem__(self, module: str) -> str:
        found = self._lookup(module)
        if found is None:
            raise KeyError(module)
        return found

    def __iter__(self):
        named = (".".join(Path(relative).with_suffix("").parts).removesuffix(".__init__")
                 for relative in _listed())
        return iter([name for name in named if name in self])

    def __len__(self) -> int:
        return sum(1 for _ in self)


def _located(module: str) -> str | None:
    """Dew's `module`'s file under `SOURCE`, by its name, or None: a package's `__init__.py` where a module
    file of its name is beside it, as the import system finds it; the release's version (`VERSION_FILE`),
    which no code of Dew's computes from, none, so a release that moves it alone keeps every record."""
    if module.partition(".")[0] not in PACKAGES:
        return None
    parts = module.split(".")
    # Any name importlib takes (`dew.extra-name` among them), none that would leave the package's directory.
    for part in parts:
        if not part or part in (".", "..") or "/" in part or "\\" in part:
            return None
    root = os.fspath(SOURCE)
    joined = "/".join(parts)
    init = f"{joined}/__init__.py"
    if os.path.isfile(f"{root}/{init}"):
        return init
    py = f"{joined}.py"
    if py != _VERSION_RELATIVE and os.path.isfile(f"{root}/{py}"):
        return py
    return None


_TREE = _Tree()
"""One process-wide snapshot, populated on demand when a module is first looked up."""
_cross_seeds: dict[tuple[Path, str], dict[str, JSON] | None] = {}
_making = threading.Lock()


def _record_own(record: dict[str, JSON]) -> str:
    """Content digest of `record` covering its roots, policy, closure, source fingerprints, and
    per-module `entries` payload so altered shared records never match their content-addressed filename."""
    return hashlib.sha256(json.dumps([
        record.get("roots"), record.get("apart", []), record.get("policy"),
        record.get("modules"), record.get("sites"),
        record.get("digests"), record.get("looked"), record.get("entries"),
    ], sort_keys=True).encode()).hexdigest()[:16]


def _kept_closure(roots: tuple[str, ...], apart: tuple[str, ...] = ()
                  ) -> tuple[frozenset[str], tuple[str, ...]]:
    """`closure(*roots, apart=apart)`, kept beside the compilation cache the verdicts it keys live in
    (`kept_beside`), one record a set of roots (the walk's policy, `_policy`, the Python that parsed it and
    the roots naming it), or where `DEW_CODE_DIR` names (a directory many processes and machines share, as
    `DEW_DERIVED_DIR` is the verdicts'), each closure a record of its own, named by its contents too (each
    module's, lookup's, and per-module entry payload), so trees whose closures differ (two commits run side
    by side) keep theirs apart and trees whose closures agree share one; none is removed there (a node may be
    reading it: the shared mount's trim removes them), nor replaced (`keep`'s `once`), nor touched by a read.
    A verified in-process walk (`_WALK.cached_closure`) is authoritative over disk and publishes its record
    when disk is missing or incomplete. Otherwise a start reads its roots' most recently published record
    alone (its modification time, which publication sets and nothing changes after), serving it where its
    tree and content hash hold (`_sound`), walking nothing. Where it does not, unchanged modules in the
    closure are lazily reused from validated per-module `entries` (`_seed_from`) and only edited, unseen, or
    inconsistent modules are parsed. A closure walked apart from code (`closure`'s `apart`) is named apart
    (`~`, and by its exclusions), its entries seeding walks of its scope alone. Where nothing is kept (a
    bucket's cache, a read-only home: `dew._cache.keep`), the walk's closure serves the process."""
    cached_in_memory = _WALK.cached_closure(roots, apart)
    directory = kept_beside("dew-code", variable="DEW_CODE_DIR")
    if directory is None:
        return cached_in_memory if cached_in_memory is not None else closure(*roots, apart=apart)
    shared = bool(_environment.read("DEW_CODE_DIR"))
    prefix = f"{sys.version_info[0]}.{sys.version_info[1]}-{_policy()[:16]}"
    # A closure walked apart from code is named apart and by its exclusions (each record states them), so no
    # walk of the whole package takes one as its seed (`_seed_record`); one walked whole as before.
    identity = json.dumps([roots, apart] if apart else roots)
    named = f"{prefix}{'~' if apart else '-'}{hashlib.sha256(identity.encode()).hexdigest()[:16]}"
    newest = _newest(directory, named) if shared else directory / named
    found = None if newest is None else read_kept(newest)
    sound_disk = (isinstance(found, dict)
                  and _sound(found, roots, apart, path=newest if shared else None))
    if cached_in_memory is not None:
        modules, sites = cached_in_memory
        if sound_disk and isinstance(found, dict):
            held, at = found["modules"], found["sites"]
            assert isinstance(held, list) and isinstance(at, list)
            if set(map(str, held)) == modules and tuple(map(str, at)) == sites:
                return modules, sites
    elif sound_disk and isinstance(found, dict):
        held, at = found["modules"], found["sites"]
        assert isinstance(held, list) and isinstance(at, list)
        return frozenset(map(str, held)), tuple(map(str, at))
    else:
        seed = (found if isinstance(found, dict) and isinstance(found.get("entries"), dict)
                and (not shared or (newest is not None
                                    and newest.name.rsplit("-", 1)[-1] == _record_own(found)))
                else None)
        if seed is None:
            seed = _seed_record(directory, prefix, newest, shared=shared)
        if seed is not None:
            with _WALK.seeding(_seed_from(seed, apart)):
                modules, sites = closure(*roots, apart=apart)
        else:
            modules, sites = closure(*roots, apart=apart)
    sorted_modules = sorted(modules)
    entries: dict[str, JSON] = {module: [[*part] for part in _WALK.module_entry(module, apart)]
                                for module in sorted_modules}
    record: dict[str, JSON] = {"roots": [*roots], **({"apart": [*apart]} if apart else {}),
                               "policy": _policy(),
                               "modules": [*sorted_modules], "sites": [*sites],
                               "digests": {module: _contents(module) for module in sorted_modules},
                               "looked": {name: _TREE.get(name)
                                          for name in sorted(_WALK.footprint(sorted_modules, apart))},
                               "entries": entries}
    kept = directory / f"{named}-{_record_own(record)}" if shared else directory / named
    # Validate an existing shared file at the canonical name before skipping write (reusing `found` when
    # `kept == newest`), so a damaged canonical file is replaced atomically even behind a newer tree's record.
    skip = replaces = False
    if shared and kept.exists():
        if kept == newest:
            skip = sound_disk
        else:
            existing = read_kept(kept)
            skip = isinstance(existing, dict) and _sound(existing, roots, apart, path=kept)
        replaces = not skip
    if not skip:
        keep(kept, record, f"the closure of {', '.join(roots)}", once=shared and not replaces)
    with _making:
        cached = _cross_seeds.get((directory, prefix))
        cached_entries = None if cached is None else cached.get("entries")
        if not apart and (not isinstance(cached_entries, dict) or len(entries) >= len(cached_entries)):
            _cross_seeds[(directory, prefix)] = record
    return modules, sites


def _newest(directory: Path, named: str) -> Path | None:
    """The record of the roots `named` kept in `directory` most recently published, None where none is."""
    if not directory.is_dir():
        return None

    def recency(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return -1.0

    return max(directory.glob(f"{named}-*"), key=recency, default=None)


def _seed_record(directory: Path, prefix: str, tried: Path | None, *, shared: bool = False
                 ) -> dict[str, JSON] | None:
    """The largest kept record of a closure walked whole in `directory` sharing `prefix` (same Python minor
    and `_policy`) but `tried`, selected once per `(directory, prefix)` in this process so multiple new roots
    do not rescan the directory."""
    cache_key = (directory, prefix)
    with _making:
        if cache_key in _cross_seeds:
            return _cross_seeds[cache_key]
    if not directory.is_dir():
        return None
    best_path: Path | None = None
    best_key = (-1, -1.0)
    for path in directory.glob(f"{prefix}-*"):
        if path == tried:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        key = (stat.st_size, stat.st_mtime)
        if key > best_key:
            best_key = key
            best_path = path
    found = None if best_path is None else read_kept(best_path)
    selected = (found if isinstance(found, dict) and isinstance(found.get("entries"), dict)
                and (not shared or (best_path is not None
                                    and best_path.name.rsplit("-", 1)[-1] == _record_own(found)))
                else None)
    with _making:
        _cross_seeds.setdefault(cache_key, selected)
    return selected


def _seed_from(record: dict[str, JSON], apart: tuple[str, ...] = ()) -> Callable[[str], SeededModule | None]:
    """A lazy per-module validator over `record`'s `entries` for a walk apart from the code `apart` names:
    called only for modules the active closure reaches, verifying `module`'s path, contents, looked-up names,
    entry-to-lookup consistency (every existing Dew module looked up by `module` appears in its imports,
    queried tables, or itself), and queried lazy-package tables (in first-read order, so no file is opened
    that a fresh walk of `module` would not open). A record walked apart from other code seeds none; one
    walked whole, no module that read an excluded package's table (`Walk.imports`)."""
    digests = record.get("digests")
    looked_map = record.get("looked")
    entries = record.get("entries")
    recorded = record.get("apart", [])
    if (record.get("policy") != _policy() or not isinstance(digests, dict)
            or not isinstance(looked_map, dict) or not isinstance(entries, dict)
            or recorded not in ([], [*apart])):
        return lambda module: None
    tree = _TREE

    def lookup(module: str) -> SeededModule | None:
        expected = digests.get(module)
        entry = entries.get(module)
        if not isinstance(expected, str) or not isinstance(entry, list) or len(entry) != 4:
            return None
        parts: list[list[str]] = []
        for raw in entry:
            if not isinstance(raw, list):
                return None
            strings = [each for each in raw if isinstance(each, str)]
            if len(strings) != len(raw):
                return None
            parts.append(strings)
        imported, sites, looked_names, tables_used = parts
        if not recorded and any(beneath(package, apart) for package in tables_used):
            return None
        if module not in looked_map or tree.get(module) is None or tree.get(module) != looked_map[module]:
            return None
        if _contents(module) != expected:
            return None
        imported_set, tables_set = frozenset(imported), frozenset(tables_used)
        for name in looked_names:
            if name not in looked_map:
                return None
            where = looked_map[name]
            if where is not None and not isinstance(where, str):
                return None
            if tree.get(name) != where:
                return None
            if where is not None and name != module and name not in imported_set and name not in tables_set:
                return None
        for package in tables_used:
            package_digest = digests.get(package)
            if not isinstance(package_digest, str) or tree.get(package) is None:
                return None
            if _contents(package) != package_digest:
                return None
        return imported_set, tuple(sites), frozenset(looked_names), tuple(tables_used)

    return lookup


@functools.cache
def _policy() -> str:
    """The digest of how a closure is walked: the walker's code (`dew._imports`), the packages it follows
    (`PACKAGES`), and the sites it follows by their tables (`SELECTED`), which a kept closure's name and
    record hold, so a change to any of them walks every closure again, though no closure imports the
    walker."""
    walker = _read("dew/_imports.py")
    return hashlib.sha256(walker + json.dumps([PACKAGES, SELECTED], sort_keys=True).encode()).hexdigest()


def _sound(found: dict[str, JSON], roots: tuple[str, ...], apart: tuple[str, ...] = (), *,
           path: Path | None = None) -> bool:
    """Whether `found` is a closure of `roots` as `_kept_closure` keeps one, the tree as its walk found it:
    each module of it the same file, its contents the same, each name the walk looked up (`_Tree`) found
    where it was, or still absent, and for a shared record (`path`) its filename suffix matching
    `_record_own`.
    A closure's own code states what it imports, by names whose lookups the walk made: where all of those
    find what they found, so does the walk, whatever changed beside it (a file added that a guarded import
    would now find, a module become a package, is a lookup that differs)."""
    if path is not None and path.name.rsplit("-", 1)[-1] != _record_own(found):
        return False
    modules, sites = found.get("modules"), found.get("sites")
    digests, looked = found.get("digests"), found.get("looked")
    if found.get("roots") != list(roots) or found.get("apart", []) != list(apart) \
            or not isinstance(modules, list) or not isinstance(sites, list) \
            or not isinstance(digests, dict) or not isinstance(looked, dict):
        return False
    tree = _TREE
    if not (all(isinstance(site, str) for site in sites) and set(roots) <= set(modules) == set(digests)
            and all(tree.get(name) == where for name, where in looked.items())
            and all(isinstance(module, str) and tree.get(module) is not None for module in modules)):
        return False
    try:
        return all(isinstance(module, str) and _contents(module) == digests[module] for module in modules)
    except _Changed:
        return False


def closure(*roots: str, apart: tuple[str, ...] = ()) -> tuple[frozenset[str], tuple[str, ...]]:
    """The modules of Dew's `roots` name and their code can import, and the dynamic import sites among
    them, through none `apart` names (`dew._imports.Walk.closure` over this process's snapshot of the
    tree). A root naming no module of Dew's is refused."""
    return _WALK.closure(*roots, apart=apart)


def _path(module: str) -> Path | None:
    """The source file of Dew's `module` in this process's snapshot of the tree (`_TREE`), None where
    it holds none (a library's, an absent one)."""
    found = _TREE.get(module)
    return None if found is None else SOURCE / found


def _source(module: str) -> bytes:
    """`module`'s source as this process's snapshot of the tree holds it (`_TREE`, `_read`)."""
    return _read(_TREE[module])


_WALK = Walk(_TREE, _source, SELECTED, packages=PACKAGES)
_reads: dict[str, bytes] = {}
_reading = threading.Lock()


def _read(relative: str) -> bytes:
    """The bytes of the file at `relative` under `SOURCE` as this process first reads them, one read however
    many threads ask at once, so a closure's walk parses and its digest hashes the same bytes; `_Changed`
    where the file is gone since the tree was listed, `_Untied` where its module was imported from another
    file (`_tied`)."""
    if (cached := _reads.get(relative)) is not None:
        return cached
    with _reading:
        if relative not in _reads:
            path_str = f"{_SOURCE_STR}/{relative}"
            try:
                with open(path_str, "rb") as file:
                    source = file.read()
            except FileNotFoundError as missing:
                raise _Changed(f"{path_str} was removed after this process first listed Dew's source") \
                    from missing
            _tied(relative, path_str)
            _reads[relative] = source
        return _reads[relative]


def _tied(relative: str, path_str: str | None = None) -> None:
    """Raise `_Untied` where a module this process imported from another file is now located at `relative`
    (a module made a package, or a package a module, after its import): its imports were read from a file
    its digest does not hash. Only the file the module's name finds now, as an import would (`_located`): a
    module file a package of its name shadows, which `whole_digest` reads too, is no module's. An edit of a
    file in place inside a running process is not checked (see the module's doc)."""
    name = relative.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
    loaded = sys.modules.get(name)
    spec = None if loaded is None else loaded.__spec__
    if spec is None or spec.origin is None:
        return
    if relative == _VERSION_RELATIVE or (
            not relative.endswith("/__init__.py")
            and os.path.isfile(f"{_SOURCE_STR}/{relative[:-3]}/__init__.py")):
        return
    expected = f"{_SOURCE_STR}/{relative}" if path_str is None else path_str
    if spec.origin != expected and os.path.realpath(spec.origin) != os.path.realpath(expected):
        raise _Untied(f"dew's {name} was imported from {spec.origin}, and is now at {relative}")
