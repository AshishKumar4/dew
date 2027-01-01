"""The processes a test file starts, as executed.py's records count them: a native tool's start keeps the
file's key (`TOOLS`), a Python child that records itself is followed, and any other start leaves the
file without a key, as code no event sees ran.

A child is this checkout's Python started with an environment that names DEW_EXECUTED_CHILDREN, the
parent's or one passed on with it. The `.pth` the parent installs in the environment (`installed`)
runs `follow` as the child starts: it logs the checkout's files the child executed and read (`read`, as
the parent logs its own, lifetime.py), the modules it imported, where it read the backend, the processes it
started in turn and the GPU pool it held, each before it happens but the last, and a closing line as its last
atexit runs. A log that never closed (its child killed, or leaving through os._exit) is whole once the child
has ended (`over`); one still running leaves its file no key, as does a start none of whose own children
logged (`gathered`): each log names the process that started it, and says where it is a helper's (`HELPERS`).
It imports the standard library alone, since the `.pth` runs it in every child before the child's own
imports."""

import atexit
import bisect
import contextlib
import dis
import functools
import importlib.machinery
import importlib.util
import inspect
import os
import pathlib
import posix
import stat
import subprocess
import sys
import threading
import time
import types
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

TOOLS = {"git", "nvidia-smi", "uname", "file", "ptxas", "nvdisasm", "ffmpeg", "ffplay", "sleep"}
"""The programs a test file may start and keep its key: git (a run's commit), nvidia-smi (the GPUs), uname and
file (the `platform` module's answers), ptxas and nvdisasm (a GPU kernel's PTX compiled to machine code and
its cubin read back, on the host alone), ffmpeg and ffplay (a media file encoded, decoded or played) and
sleep, each reading only the files it is named and pinned by the lock or the image that installs it. Any
other start, a shell's or a launcher's included, may run the checkout's code or hold the GPU, and a C
compiler reads what a source includes, which nothing here sees. A row whose test started nvdisasm or
imageio-ffmpeg's ffmpeg kept no key and was never reused: 913 of the plan's lookups at main bebce1c53, the
Mosaic GPU compile files' groups and the audio and video files' rows (2026-11-14)."""
SPAWNS = {"subprocess.Popen", "_posixsubprocess.fork_exec", "os.posix_spawn", "os.spawn", "os.exec",
          "os.fork", "os.forkpty"}
"""Audit events of a process start; a multiprocessing child's is executed.py's `CHILD_START`'s."""
FORK = "os.fork"
"""The audit event of a fork: a followed child's own child goes on in what it ran, and records itself
(`Log.begun`)."""
PASSED_ON = "_args_from_interpreter_flags"
"""subprocess's function that gives this interpreter's flags, which multiprocessing starts a child with."""
HELPERS = ("multiprocessing.resource_tracker import main", "get_interpreter_info import main")
"""What a start runs beside its child, by its command: the resource tracker of multiprocessing's first spawn,
and what uv asks an interpreter it runs. Each records itself, and is no start's own child (`gathered`)."""
CHILD_START = os.path.join("multiprocessing", "process.py"), "BaseProcess.start"
"""Where every multiprocessing context starts a child, by its file's end and qualified name: Python 3.12
audits no spawn or forkserver start."""
SPAWNED_BY = os.path.join("multiprocessing", "util.py"), "spawnv_passfds"
"""What starts multiprocessing's interpreters: a child's, counted where it starts (`CHILD_START`), and its
helpers', which record themselves (`HELPERS`). Python 3.14 audits each."""
TAKEN = "object.__getattr__"
"""The audit event of an attribute `object.__getattr__` takes, a function's `__code__` among them."""
HIDDEN_INPUTS = (".github", ".armada.json", ".python-version", ".gitattributes", ".thresh")
"""The checkout's hidden entries a test may read as any of its files (a workflow, the run's settings,
thresh's annotations), each the input of the files that read it alone; any other hidden entry (.git, an
environment, a cache) is none."""
READS = {"open", "os.listdir", "os.scandir"}
"""Audit events of a read: a file opened, a directory listed."""
LOADED = "import"
"""The audit event of an import, which names a file only where the import system loads a native extension
(the dynamic loader opens it, so no `open` names it)."""
LINKER_CACHE = "linker-cache:"
"""The input of a run that listed the environment's linker cache (`ldconfig -p`, as Dew's nvJitLink inventory
and ctypes' `find_library` do), by the path that named its program (`linker_cache`): the file that path
resolves to, its bytes and the cache it reads (digests.py's `contents`), so its row keeps its key and a
lister moved, retargeted or changed, or a changed cache, runs it again. Unkeyed, as any start of a program
not `TOOLS`', its row was never reused: 649 of the 1,893 rows main 66ef73715's CI ran (2026-11-30, row
12947)."""
LISTERS = ("/sbin/ldconfig", "/usr/sbin/ldconfig")
"""The paths a keyed listing of the linker cache names its program by (`linker_cache`), as glibc's ctypes and
Dew's nvJitLink inventory name it in Debian's environment, where /sbin links to /usr/sbin."""
LIMITS = {"cpu.max": "limit:cpu", "memory.max": "limit:memory", "memory.limit_in_bytes": "limit:memory"}
"""The cgroup files that set a process's execution limits, by the input a run that read one keys, which
host.py's `limit` reads the binding value of."""
IMPORTING = {"<frozen importlib._bootstrap>", "<frozen importlib._bootstrap_external>", "<frozen zipimport>"}
"""The import system's frozen modules, which list the directories it imports from and read the modules it
executes: what a run executed of a module is its record's (`code_unit`), the code it entered, not the text
the loader read to compile it."""
CHILDREN = "DEW_EXECUTED_CHILDREN"
"""Where a followed child writes its record and its start mark, and what makes it one."""
FOLLOWER_TOOL = 4
"""The sys.monitoring tool a child records with: executed.py's pytest process holds 3, and a task's
pytest is itself a followed child of a test that runs one."""
FOLLOWER = "dew-followed"
"""The recorder's name for its tool."""
PTH = "dew_followed.pth"
GPUS = ("cuda", "rocm")
OPENED = ("_init_backend", os.path.join("jax", "_src", "xla_bridge.py"))
"""Where jax opens a backend, by its platform argument: a child that opens a GPU's holds a pool there.
jaxlib 0.11.2 announces no backend's opening in public: jax.monitoring records no event for it, and
jax.extend.backend's `backends()` and `get_backend()` open every backend they report, so asking them
would itself take a pool. This private function's name and its `platform` argument are the one private
use of another library in tools/armada; the pool is then read through `jax.devices()`."""
COMPILE_ONLY = {"make_pjrt_topology": OPENED[1],
                "deserialize": os.path.join("jax", "experimental", "topologies.py")}
"""Where jax makes a GPU's topology, or reads one back, whose devices hold no pool and compile alone."""
FRACTION = "XLA_PYTHON_CLIENT_MEM_FRACTION"
SHARED = ""
"""The owner of what runs for every file: before the first test, around them, and after the last."""
HARNESS = "tools/armada/"
"""The harness's directory: the recorder, plugins and cache client every test process runs, this file's."""
CLOSED = "closed"
"""The last line of a log the process wrote to its end: its atexit, registered before any other."""
READ = "read:"
"""What a read of the backend, or a test's mark of invocation.py's `MARKS`, is logged as: the GPU tier's
evidence (ci.py's `gpu_tier`), no input."""
STARTED = "start:"
"""What a process start is logged as: `start:followed` for a child that records itself (followed.py),
`start:unfollowed` for one no event sees."""
PEAK = "peak:"
"""What the most GPU memory the process held is logged as, read before jax's backend closes."""
ARENA = "arena:"
"""Peak allocator pool reservation, including free regions inside the arena (distinct from bytes in use)."""
VISIT = "visit"
"""A switch of the owner of what runs (`switch`): a file's tests begin, or the session's end does."""
UNOPENED = "unopened:"
"""What a process whose GPU backend never opened logs instead of its peak: why, as jax said."""
BOTH = "readwrite:"
"""What an open of a checkout file to read and write ('r+', O_RDWR) is logged as: the file is its run's input,
which the run may have changed in place where no stamp of it shows (a mapped page on a filesystem that stamps
none), so its record keeps no key (`recorded`, row 2559)."""
WHY = "\x00why:"
"""What an unfollowed start is logged beside as: what it started and from where (`described`), the reason its
file keeps no key, evidence and no input; led by a NUL, which no path a run reads holds, so no input is taken
for it (review: `why:` was a name a checkout file could have)."""
ROOT = "\0pid:"
"""What the process whose log it is, is logged as: its children's logs name it as what started them."""
EVIDENCE = (READ, STARTED, PEAK, ARENA, CLOSED, VISIT, UNOPENED, WHY, ROOT)
"""What a log holds beside the record's inputs."""
decided: dict[types.CodeType, bool] = {}
placing = threading.local()
"""Whether the `os.open` this thread is making opens relative to a directory descriptor (`opening`)."""


def checkout(name: str, root: str) -> bool:
    """Whether `name` is a Python file of the checkout at `root`. The environment's packages, which CI
    installs in the checkout, are the locks' to key."""
    return name.startswith(root) and name.endswith(".py") and "site-packages" not in name


GLOBAL_LOADS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS", "STORE_GLOBAL", "DELETE_GLOBAL"})
"""The instructions by which code reads or sets a name of its module (`globals_read`): a function's, a class
body's inside one, and an annotation scope's."""


@functools.cache
def globals_read(code: types.CodeType) -> tuple[str, ...]:
    """The names of its module that code object `code` and the code nested in it (a closure, a comprehension, a
    lambda, a class body) load or set by name (`GLOBAL_LOADS`; `dis`, which reads 3.11's and later's LOAD_GLOBAL
    argument as its name): every one, bound in the module or not, so a builtin the module binds later keys
    again; `BOUND`'s `*` as well where it reads them by a name no instruction gives (`DYNAMIC`)."""
    names, pending = set(), [code]
    while pending:
        each = pending.pop()
        names.update(instruction.argval for instruction in dis.get_instructions(each)
                     if instruction.opname in GLOBAL_LOADS)
        pending.extend(const for const in each.co_consts if isinstance(const, types.CodeType))
    if names & DYNAMIC:
        names.add(BOUND.removeprefix(BIND))
    return tuple(sorted(names))


def code_units(code: types.CodeType, root: str) -> list[str]:
    """What a run of code object `code` of a checkout file holds (`code_unit`): its unit, and, where it is a
    function's of a module (or a lambda's or a generator expression's at its top level), the unit of each name of
    the module it reads by name (`globals_read`). A test file is its code whole, and a module's or a class's body
    its top level, which hold every name they read."""
    unit = code_unit(code, root)
    if unit.endswith(WHOLE):
        return [unit]
    path = unit.partition(CODE)[0]
    if not code.co_flags & OPTIMIZED:
        # A top level reading its own namespace by a name no instruction gives (`globals()`, `vars()`) reads
        # every name it binds.
        dynamic = any(each.opname in GLOBAL_LOADS and each.argval in DYNAMIC for each in dis.get_instructions(code))
        return [unit, f"{path}{CODE}{BOUND}"] if dynamic else [unit]
    return [unit, *(f"{path}{CODE}{BIND}{name}" for name in globals_read(code))]


LOCAL_LOADS = frozenset({"LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_BORROW", "LOAD_FAST_LOAD_FAST",
                         "LOAD_FAST_BORROW_LOAD_FAST_BORROW"})
"""The instructions by which a function loads its locals, two at once in the pairs 3.13 and 3.14 fuse."""
MODULE_LOADS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS", "LOAD_DEREF",
                          "LOAD_FROM_DICT_OR_DEREF", *LOCAL_LOADS})
"""The instructions by which code loads a value by name, a module among them (`module_reads`)."""
STORES = frozenset({"STORE_NAME", "STORE_GLOBAL", "STORE_FAST", "STORE_DEREF"})
"""The instructions by which an import binds the module it loads (`module_reads`)."""


class _Module(NamedTuple):
    """A checkout module a code object reaches (`module_reads`): its file, relative to the checkout, its name,
    and the module itself where one is loaded."""

    path: str
    name: str
    loaded: types.ModuleType | None


def _namespace(module: types.ModuleType) -> dict:
    """`module`'s own namespace, read as the interpreter reads it: no code of the module's runs (a `__getattr__`,
    rime's watched class)."""
    return types.ModuleType.__getattribute__(module, "__dict__")


def _loaded(value: object, root: str) -> _Module | None:
    """`value` as a checkout module (`_Module`), None where it is none."""
    if not isinstance(value, types.ModuleType):
        return None
    held = _namespace(value)
    file, name = held.get("__file__"), held.get("__name__")
    if not isinstance(file, str) or not checkout(file, root):
        return None
    return _Module(file[len(root):], name if isinstance(name, str) else "", value)


def _named(name: str, root: str) -> _Module | None:
    """Checkout module `name`: loaded, or its file, found on the path without importing it (an import its code
    makes as it runs, which has not yet run as it starts); None where the checkout holds none."""
    if (loaded := sys.modules.get(name)) is not None:
        return _loaded(loaded, root)
    parts = name.split(".")
    for entry in sys.path:
        base = os.path.join(os.path.abspath(entry or os.curdir), *parts)
        for file in (f"{base}.py", os.path.join(base, "__init__.py")):
            if checkout(file, root) and _file(file):
                return _Module(file[len(root):], name, None)
    return None


def _file(path: str) -> bool:
    """Whether `path` is a file, asked of the system itself (`posix.stat`): not through the probes a run's record
    keeps (`PROBES`, `opening`), as the recorder's own looking is no read of the run's."""
    try:
        return stat.S_ISREG(posix.stat(path).st_mode)
    except (OSError, ValueError):
        return False


def _below(module: _Module, name: str, root: str) -> _Module | None:
    """What `module`'s `name` is where it is a checkout module (a submodule, one it imported), else None."""
    if module.loaded is not None and (value := _namespace(module.loaded).get(name)) is not None:
        return _loaded(value, root)
    return _named(f"{module.name}.{name}", root) if module.name else None


EXPLAINED = frozenset({"_saferepr", "_should_repr_global_name"})
"""What pytest's assertion rewriting (`@pytest_ar`) passes a module it names in an assert to, to explain the
assert's failure: each reads the module's repr, its name and file, which the import system keeps, no binding of
its code's (`module_reads`)."""


def _explained(instructions: tuple[dis.Instruction, ...], at: int) -> bool:
    """Whether the load at `at` is a module a rewritten assert passes to `EXPLAINED`'s."""
    return (at >= 2 and instructions[at - 2].opname in ("LOAD_GLOBAL", "LOAD_NAME")
            and instructions[at - 2].argval == "@pytest_ar" and instructions[at - 1].opname == "LOAD_ATTR"
            and instructions[at - 1].argval in EXPLAINED)


@functools.cache
def _instructions(code: types.CodeType) -> tuple[dis.Instruction, ...]:
    """`code`'s instructions, the `EXTENDED_ARG`s that widen the next one's argument aside: its argument is read
    whole already, and none stands between a load and what takes its value."""
    return tuple(each for each in dis.get_instructions(code) if each.opname != "EXTENDED_ARG")


def module_reads(code: types.CodeType, frame: types.FrameType, root: str) -> tuple[list[str], bool]:
    """What checkout code object `code`, starting in `frame`, reads of the checkout's modules, read off its
    instructions as it starts, so no code of the recorder's runs as it reads them (a module class's
    `__getattribute__` ran at each read, where a profiler saw it and an interrupt landed, 2027-01-01): each name
    it takes of one (`BIND`), by `from` or as an attribute, of a module a name of it holds or its own imports
    load, down a chain of submodules; and a module's whole namespace (`BOUND`) where it takes the module itself
    as a value (passes, stores, returns, tests it: `vars`, `getattr` and `dir` among them) or reads
    `WHOLE_NAMESPACE`. A module it reaches no such way (a call's return, a container's item) is read where it is
    passed (`module_arguments`) or passed on from its own (`by_key`, `taken_module`), and one
    `importlib.import_module` returns as it returns (`taken_module`). With them, whether each module it imports
    was found: one neither loaded nor a checkout file as it starts (a program that puts its checkout on the path
    first, then imports from it) is found as it returns, when it is read again (`settle`)."""
    found: list[str] = []
    settled = True
    bound: dict[str, _Module] = {}
    package = frame.f_globals.get("__package__") or frame.f_globals.get("__name__", "")
    instructions = _instructions(code)

    def read(module: _Module, name: str) -> None:
        if name in WHOLE_NAMESPACE:
            found.append(f"{module.path}{CODE}{BOUND}")
        elif name not in KEPT_BY_IMPORT:
            found.append(f"{module.path}{CODE}{BIND}{name}")

    def base(load: dis.Instruction, name: str) -> _Module | None:
        if name in bound:
            return bound[name]
        if load.opname in LOCAL_LOADS:
            return None  # an argument's, `module_arguments`; another local holds a module only as an import binds
        held = frame.f_locals if load.opname in ("LOAD_DEREF", "LOAD_FROM_DICT_OR_DEREF") else frame.f_globals
        return _loaded(held.get(name, frame.f_builtins.get(name)), root)

    at = 0
    while at < len(instructions):
        now = instructions[at]
        if now.argval == "TYPE_CHECKING" and now.opname in (*MODULE_LOADS, "LOAD_ATTR"):
            # An `if TYPE_CHECKING:` block, which never runs (digests.py's `_TopLevel.alone` too): past it.
            then = at + 1 + (instructions[at + 1].opname == "TO_BOOL")
            if instructions[then].opname == "POP_JUMP_IF_FALSE":
                at = bisect.bisect_left([each.offset for each in instructions], instructions[then].argval)
                continue
        if now.opname == "IMPORT_NAME":
            # Its level and its names taken (`from`'s, None for a plain import) the two constants before it.
            level, taking = (each.argval for each in instructions[at - 2:at])
            try:
                name = importlib.util.resolve_name("." * level + now.argval, package) if level else now.argval
            except (ImportError, ValueError):
                name = ""
            # What the import leaves: the module itself for `from`, else the top package (`import a.b` gives a).
            target = (_named(name if taking is not None else name.partition(".")[0], root) if name else None)
            settled &= target is not None or name.partition(".")[0] in sys.modules
            after = instructions[at + 1]
            if after.opname == "IMPORT_FROM":
                # `from m import a, b` (each bound by a store), or `import a.b.c as d` (each package's next by a
                # swap): each name taken of the module it is taken of.
                at += 1
                while instructions[at].opname == "IMPORT_FROM":
                    taken, then = instructions[at].argval, instructions[at + 1]
                    below = _below(target, taken, root) if target is not None else None
                    if target is not None:
                        read(target, taken)
                    if then.opname == "SWAP":
                        target, at = below, at + 3
                    else:
                        if then.opname in STORES and below is not None:
                            bound[then.argval] = below
                        at += 2
                continue
            if after.opname in STORES:
                if target is not None:
                    bound[after.argval] = target
                at += 2
                continue
            if target is not None:
                found.append(f"{target.path}{CODE}{BOUND}")  # `*`, or the module taken as a value
            at += 1
            continue
        if (now.opname in MODULE_LOADS and at + 3 < len(instructions) and instructions[at + 1].opname == "LOAD_ATTR"
                and instructions[at + 1].argval == "modules" and frame.f_globals.get(now.argval) is sys):
            # `sys.modules[key]` or `sys.modules.get(key)` by a key it gives (a constant, its own `__name__`): that
            # module taken as a value.
            key, taking = _module_key(instructions, at + 1)
            named = (key.argval if key.opname == "LOAD_CONST" and isinstance(key.argval, str) else
                     frame.f_globals.get("__name__") if key.argval == "__name__" and key.opname in MODULE_LOADS
                     else None)
            if taking and named and (module := _named(named, root)) is not None:
                found.append(f"{module.path}{CODE}{BOUND}")
            at += 2
            continue
        if now.opname in MODULE_LOADS:
            # A fused pair loads two locals: the first a value the next instructions do not read of.
            *passed, last = now.argval if isinstance(now.argval, tuple) else (now.argval,)
            for name in passed:
                if (module := base(now, name)) is not None:
                    found.append(f"{module.path}{CODE}{BOUND}")
            if (subject := base(now, last)) is None or _explained(instructions, at):
                at += 1
                continue
            at += 1
            while subject is not None and at < len(instructions) and instructions[at].opname == "LOAD_ATTR":
                read(subject, instructions[at].argval)
                subject = _below(subject, instructions[at].argval, root)
                at += 1
            if subject is not None:
                found.append(f"{subject.path}{CODE}{BOUND}")
            continue
        at += 1
    return found, settled


def _module_key(instructions: Sequence[dis.Instruction], at: int) -> tuple[dis.Instruction, bool]:
    """Of `sys.modules` loaded at `at` (its `modules` attribute): the instruction after it, or after its `get`,
    which loads the key a module is taken by, and whether a module is taken by it (`sys.modules[key]`,
    `sys.modules.get(key)`), not stored or deleted under it."""
    after = instructions[at + 1]
    if after.opname == "LOAD_ATTR" and after.argval == "get" and at + 2 < len(instructions):
        return instructions[at + 2], True
    then = instructions[at + 2] if at + 2 < len(instructions) else after
    return after, then.opname == "BINARY_SUBSCR" or (then.opname == "BINARY_OP" and then.argrepr == "[]")


IMPORT_NAME = bytes([dis.opmap["IMPORT_NAME"]])


def may_read_modules(code: types.CodeType, frame: types.FrameType, root: str) -> bool:
    """Whether `code`, code outside the checkout (a `-c` program, a library's), may read a checkout module by
    name (`module_reads`): it imports, or a name it loads is one in its globals. One that does neither reads none,
    so its start is seen once; one that may is read as the checkout's code is, at each start."""
    held = frame.f_globals
    return (IMPORT_NAME in code.co_code[::2]
            or any(_loaded(held.get(name), root) is not None for name in code.co_names))


def module_arguments(code: types.CodeType, frame: types.FrameType, root: str) -> list[str]:
    """The whole namespace (`BOUND`) of each checkout module `code` is given as an argument as it starts in
    `frame`, which it may read any way: a module its caller took as a value is its caller's read too
    (`module_reads`), but not one the caller had of code outside the checkout."""
    arguments = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & inspect.CO_VARARGS) + bool(
        code.co_flags & inspect.CO_VARKEYWORDS)
    if not arguments:
        return []
    given = frame.f_locals
    return [f"{module.path}{CODE}{BOUND}" for name in code.co_varnames[:arguments]
            if (module := _loaded(given.get(name), root)) is not None]


def taken_module(value: object, root: str) -> str | None:
    """The whole namespace (`BOUND`) of checkout module `value` where code takes it as a value no instruction
    names (`importlib.import_module`'s return, a call's first argument in code that takes modules by a key it
    does not give, `by_key`): one its taker may read any way; None where it is none."""
    return None if (module := _loaded(value, root)) is None else f"{module.path}{CODE}{BOUND}"


UNSETTLED: dict[int, set[types.CodeType]] = defaultdict(set)
"""By recorder tool, the code objects whose imports were not all found as they started (`started_reads`), read
again as they end (`watch_takes`): changed with the tool's unwinding watched or not under `_settling`, as code
of several threads may start and end at once."""


def started_reads(code: types.CodeType, frame: types.FrameType, root: str, tool: int) -> list[str]:
    """What `code` reads of the checkout's modules as it starts in `frame` (`module_reads`): its calls then
    watched by recorder `tool` where it takes modules by key (`by_key`), and where an import it makes was not
    found as it started, its end, by return or by an exception (a CLI's `SystemExit(helper.STATUS)`), as the
    modules it imported are found (`watch_takes`). An exception's unwinding is an event of every code object at
    once, so it is watched only while such code is running."""
    found, settled = module_reads(code, frame, root)
    if not settled:
        with _settling:
            UNSETTLED[tool].add(code)
            sys.monitoring.set_events(tool, sys.monitoring.get_events(tool) | sys.monitoring.events.PY_UNWIND)
    events = (sys.monitoring.events.CALL if by_key(code) else 0) | (
        0 if settled else sys.monitoring.events.PY_RETURN)
    if events:
        sys.monitoring.set_local_events(tool, code, events)
    return found


def watch_takes(root: str, tool: int, recorded: Callable[[str], None],
                settled: Callable[[types.CodeType, list[str]], None]) -> None:
    """Recorder `tool`'s watch of what code takes of the checkout's modules past its start (`started_reads`):
    a call's first argument (CALL), or the checkout module `importlib.import_module` returned (PY_RETURN), taken
    as a value (`taken_module`), or the one a call of `sys.modules.get` names, passed to `recorded`; and the end (PY_RETURN, PY_UNWIND) of code whose
    imports were not all found as it started (`UNSETTLED`), its reads read again, the modules it imported found
    now, and passed to `settled`."""
    events, unsettled = sys.monitoring.events, UNSETTLED[tool]

    def taken(code, offset, value, *rest) -> None:
        if rest or code is importlib.import_module.__code__:
            if (item := taken_module(rest[0] if rest else value, root)) is not None:
                recorded(item)
            elif rest and getattr(value, "__self__", None) is sys.modules and isinstance(rest[0], str) and (
                    module := _named(rest[0], root)) is not None:
                # `sys.modules.get` held apart and called with the key (pytest's rewritten assert holds each
                # step of its expression apart): the module its key names.
                recorded(f"{module.path}{CODE}{BOUND}")
            return
        if code not in unsettled:  # another code object's unwinding (a global event)
            return
        with _settling:
            unsettled.discard(code)
            if not unsettled:
                sys.monitoring.set_events(tool, sys.monitoring.get_events(tool) & ~events.PY_UNWIND)
        settled(code, module_reads(code, sys._getframe(1), root)[0])
        sys.monitoring.set_local_events(tool, code, events.CALL if by_key(code) else 0)

    for event in (events.PY_RETURN, events.PY_UNWIND, events.CALL):
        sys.monitoring.register_callback(tool, event, taken)
    sys.monitoring.set_local_events(tool, importlib.import_module.__code__, events.PY_RETURN)


@functools.cache
def by_key(code: types.CodeType) -> bool:
    """Whether `code` takes a module of `sys.modules` by a key it does not give itself (`sys.modules[name]`,
    `sys.modules.get(name)`): its calls' first arguments are then watched (`taken_module`), as the module it
    takes is passed to `vars` or `getattr` or kept; one it reads an attribute of directly is not."""
    instructions = _instructions(code)
    return any(now.opname == "LOAD_ATTR" and now.argval == "modules" and instructions[at - 1].argval == "sys"
               and not ((key := _module_key(instructions, at)[0]).opname == "LOAD_CONST" or key.argval == "__name__")
               for at, now in enumerate(instructions[:-1]) if at)


def code_unit(code: types.CodeType, root: str) -> str:
    """How a record names code object `code` of a checkout file run under `root`: a test file whole, as its
    text is the run's; else, a conftest among them, the file, CODE, and the unit holding the code (ci.py's
    `units`): the outermost function it lies in, by its qualified name, whose text holds every function and
    class nested in it, or `TOP`, a module's or a class's body, or a lambda or a generator expression outside
    any function, whose text the module's top level holds. A conftest's fixture or hook is so the input of the
    files whose runs ran it alone (row 4385: every file's key held the whole of tests/conftest.py)."""
    name = code.co_filename[len(root):]
    if os.path.basename(name).startswith("test_"):
        return f"{name}{CODE}{WHOLE}"
    unit = code.co_qualname.split(".<locals>", 1)[0]
    body = not code.co_flags & OPTIMIZED
    return f"{name}{CODE}{TOP if body or unit.split('.')[-1].startswith('<') else unit}"


def coded(event: str, args: tuple, root: str) -> str | None:
    """The unit (`code_unit`) of the checkout function whose code a run took (`object.__getattr__`'s audit of
    `__code__`): its body is then the run's input though it never ran (its constants, its bytecode). A take of
    `inspect`'s for a signature, a code flag or a file (`SIGNED`), which pytest's collection makes of every
    fixture a conftest defines, taken or not, reads what the module's top level holds alone: the function's
    `def` line, its generator's or coroutine's mark (digests.py's `digested`) and its file (row 4385)."""
    if event != TAKEN or args[1] != "__code__" or getattr(taking, "code", False):
        return None
    taking.code = True
    try:
        code = getattr(args[0], "__code__", None)
    finally:
        taking.code = False
    if not isinstance(code, types.CodeType) or not checkout(code.co_filename, root):
        return None
    unit = code_unit(code, root)
    # The frame that took it, beneath this and the audit hook that called it.
    taker = sys._getframe(2).f_code
    if taker.co_filename == INSPECT and taker.co_name in SIGNED and not unit.endswith(WHOLE):
        # A function outside any: its `def` line is its name's binding (`BIND`); a method's, its class's, which
        # the top level holds; a nested function's, the body it lies in.
        if ".<locals>" in code.co_qualname:
            return unit
        own = f"{code.co_filename[len(root):]}{CODE}"
        return f"{own}{TOP}" if "." in code.co_qualname else f"{own}{BIND}{code.co_qualname}"
    return unit


INSPECT = os.path.join(os.path.dirname(os.__file__), "inspect.py")
"""The standard library's `inspect`, by its file, which this module does not import: it imports what it
must."""
SIGNED = frozenset({"_signature_from_function", "_signature_is_functionlike", "_has_code_flag", "getfile"})
"""`inspect`'s functions that take a function's code for what its `def` line and file decide alone, the same
in Python 3.10 to 3.14: a signature (`signature`'s), a code flag (`isgeneratorfunction`'s,
`iscoroutinefunction`'s) and the file (`getfile`'s). Its `findsource` and `getclosurevars` read the body, and
so key it."""


taking = threading.local()
"""Whether `coded` itself takes a function's code, which audits again."""


def reads_backend(code: types.CodeType) -> bool:
    """Whether `code` calls `default_backend` (jax's), by any name table, or reads a device's
    `platform`: an attribute of anything but the `sys` and `platform` modules. Its instructions are read only
    where one of its tables holds either name: disassembling every code object a run entered was 6.7% of a
    short file's task (py-spy, tests/test_config.py, 2026-11-12)."""
    if code not in decided:
        tables = (code.co_names, code.co_varnames, code.co_cellvars, code.co_freevars)
        # A constant is compared as an instruction's argument is, whatever its type.
        named = "platform" in code.co_names or any("default_backend" in table for table in tables) or any(
            constant == "default_backend" for constant in code.co_consts)
        steps = list(dis.get_instructions(code)) if named else []
        decided[code] = any(
            step.argval == "default_backend"
            or (step.opname == "LOAD_ATTR" and step.argval == "platform" and not (
                index and steps[index - 1].opname in ("LOAD_GLOBAL", "LOAD_NAME")
                and steps[index - 1].argval in ("sys", "platform")))
            for index, step in enumerate(steps))
    return decided[code]


def loaded(args: tuple, root: str) -> str | None:
    """The checkout's native extension an import loaded (`LOADED`'s file), relative to `root`, or None: an
    import that names no file (any module's first event) or a file outside the checkout (the environment's)."""
    path = args[1]
    return placed(os.fsdecode(path), root) if isinstance(path, (str, bytes)) else None


def read(event: str, args: tuple, root: str) -> str | None:
    """The checkout's file or directory, relative to `root`, that a read event names, or None: a file
    opened only to read (`open`'s mode, or its flags for `os.open`), or a directory listed but by a
    listing tool (`listing_tool`), the code that listed it two frames up, beneath the audit hook that
    calls this; nor a module's source or bytecode the import system's loader reads to execute it, whose
    record is the code it ran (`code_unit`). An open relative to a directory descriptor is `opening`'s to
    place. The interpreter audits the main script's open from no frame at all."""
    path = args[0]
    if isinstance(path, int):
        return None
    both = False
    if event == "open":
        # An open that reads, whether or not it writes too ('r+', O_RDWR): one only to write is no read.
        mode, flags = args[1], args[2]
        reads = ("r" in mode or "+" in mode) if mode is not None else flags & os.O_ACCMODE != os.O_WRONLY
        both = ("+" in mode) if mode is not None else flags & os.O_ACCMODE == os.O_RDWR
        if not reads or (mode is None and getattr(placing, "relative", False)):
            return None
        # The source loader's read of the module's text on its way to compiling it (its get_code beneath
        # get_data), not a caller's get_source or get_data, nor a sourceless loader's bytecode, nor
        # zipimport's archive, which are the module's only text.
        loader = sys._getframe(1).f_back
        compiling = loader is not None and loader.f_back is not None and \
            loader.f_back.f_code.co_name == "get_code" and \
            isinstance(loader.f_back.f_locals.get("self"), importlib.machinery.SourceFileLoader)
        if compiling and loader is not None and \
                loader.f_code.co_filename == "<frozen importlib._bootstrap_external>":
            return None
        if rewriting():
            return None
    elif listing_tool(sys._getframe(2).f_code.co_filename):
        return None
    name = os.path.abspath(os.fsdecode(path if path is not None else "."))
    if event == "open" and name == f"{root}pyproject.toml" and configuring():
        return None
    if (installed := metadata_of(name)) is not None:
        return installed
    # A cgroup's CPU quota or memory limit read: the run keys the limit that binds it (host.py's `limit`).
    cgroup = os.environ.get("DEW_CGROUP_ROOT", "/sys/fs/cgroup")
    if os.path.basename(name) in LIMITS and name.startswith(cgroup.rstrip(os.sep) + os.sep):
        return LIMITS[os.path.basename(name)]
    place = placed(name, root)
    return f"{BOTH}{place}" if both and place is not None else place


PLUGIN_SEARCH = os.path.join("site-packages", "jax", "_src", "numpy", "array_constructors.py")
"""JAX's module that looks for its ROCm plugin (`naming`)."""
STANDARD = os.path.dirname(os.__file__) + os.sep + "importlib", pathlib.__file__.removesuffix("__init__.py")
"""What the files of the standard library that open an installed distribution's metadata start with."""
PYTEST_CONFIG = f"{os.sep}_pytest{os.sep}config{os.sep}"
"""Where pytest reads its configuration (`configuring`)."""


def metadata_of(name: str) -> str | None:
    """The installed distribution (`DIST`) whose metadata file `name` is (a .dist-info's METADATA, an egg's
    PKG-INFO), or None: importlib.metadata's `version` and `metadata` read it with no import of the
    distribution's modules, and a run that reads a version depends on it as one that imports it does
    (2026-12-13: a read of `version('einops')` keyed no pin of it)."""
    # Its folder is the name, escaped (no "-" in it), then "-" and the version, if any (PEP 427, 376).
    folder, _, file = name.rpartition(os.sep)
    if file not in ("METADATA", "PKG-INFO") or "site-packages" not in folder or naming():
        return None
    held = os.path.basename(folder)
    for suffix in (".dist-info", ".egg-info"):
        if held.endswith(suffix):
            return DIST + normalized(held.removesuffix(suffix).partition("-")[0])
    return None


def naming() -> bool:
    """Whether the open the audit hook reports (`metadata_of`, four frames up) is JAX's, looking as it is
    imported for a ROCm plugin among every installed distribution by the name in its metadata
    (`PLUGIN_SEARCH`): every key holds the names of all its lock installs (digests.py's `shared_part`). Read
    as inputs, they keyed each row that imports JAX by every pin of the lock, so any bump ran the suite cold
    (row 19743)."""
    frame = sys._getframe(4)
    while frame is not None and frame.f_code.co_filename.startswith(STANDARD):
        frame = frame.f_back
    return frame is not None and frame.f_code.co_filename.endswith(PLUGIN_SEARCH)


def configuring() -> bool:
    """Whether the open the audit hook reports (`read`, three frames up) is pytest's own read of its
    configuration, within the few frames between its loader (`PYTEST_CONFIG`) and the open: what of the
    checkout's pyproject.toml a test process runs under every key holds already (digests.py's
    `shared_part`), and a test's own read of it is its input whole (2026-12-13: pytest's read keyed every row
    by the whole file, so a lint table's edit ran the suite cold)."""
    frame = sys._getframe(3)
    for _ in range(4):
        if frame is None:
            return False
        if PYTEST_CONFIG in frame.f_code.co_filename:
            return True
        frame = frame.f_back
    return False


def placed(name: str, root: str) -> str | None:
    """Absolute path `name` relative to the checkout at `root`, its own directory as `.`, or None
    where it is not the checkout's or is never an input (a hidden entry but `HIDDEN_INPUTS`, compiled
    bytecode, the environment's packages)."""
    if name == root.removesuffix(os.sep):
        return "."
    if not name.startswith(root):
        return None
    relative = name[len(root):]
    top = relative.split(os.sep)[0]
    hidden = top.startswith(".") and top not in HIDDEN_INPUTS
    if hidden or "__pycache__" in relative or "site-packages" in relative:
        return None
    return relative


PROBES = ((os, ("stat", "lstat", "access")),
          (os.path, ("exists", "lexists", "isfile", "isdir", "getsize")),
          (pathlib.Path, ("exists", "is_file", "is_dir", "stat")))
"""The existence and size probes a run's record keeps as reads (`opening`), which raise no audit event:
`os`'s stat calls, `os.path`'s (getmtime and islink among them, through os.stat) and `pathlib.Path`'s,
which every test, collection, conftest, loader and followed child calls. A glob's wildcard parts list the
directories they walk (`read`), so a file arriving where a glob looks changes a listing it keyed."""
PROBED = "probe:"
"""What a probed path's name is recorded under: a probe's answer is whether the path is there and of
what kind, and a file's size, so ci.py's `contents` keys a probed directory by its kind, not by the
entries a listing of it reads."""
CODE = "::"
"""How a record names the code a run executed in a checkout module (`code_unit`): the file, CODE, and the unit
the key hashes (ci.py's `contents`), a function its run entered, or the module's top level."""
OPTIMIZED = 0x1
"""A code object's flag that marks a function's body (inspect.CO_OPTIMIZED), which a module's or a class's
body lacks: the child imports no more of the standard library than it must."""
TOP = "<module>"
"""The unit of a module's top level: what importing it does beyond binding a name, the modules it loads in
their order among it (digests.py's `bindings`)."""
BIND = "bind:"
"""The unit of one name a module's top level binds (digests.py's `bindings`): a run holds it where it read the
name, a function of the module's loading it by name (`globals_read`) or any code taking it of the module
(`module_reads`), and no other name the module binds."""
BOUND = f"{BIND}*"
"""Every name a module binds at once: what a run holds that read the module's namespace whole (its `__dict__`,
`__all__` or listing, `module_reads`), or whose function reads its globals by a name no instruction gives
(`DYNAMIC`)."""
DYNAMIC = frozenset({"globals", "vars", "eval", "exec"})
"""The builtins a function reads its module's names by at run time, whichever it reads."""
WHOLE_NAMESPACE = frozenset({"__dict__", "__all__", "__annotations__"})
"""A module's attributes that give every name it binds (`module_reads`)."""
KEPT_BY_IMPORT = frozenset({"__name__", "__qualname__", "__spec__", "__loader__", "__package__", "__path__",
                            "__file__", "__cached__", "__builtins__", "__class__", "__doc__", "__warningregistry__"})
"""A module's attributes the import system and the interpreter keep, which say nothing of what its code binds: a
docstring's wording is no input (digests.py's `_without_wording`). Every other name taken of a module, a dunder
its code binds among them (`__version__`), is that name's binding (`module_reads`)."""
WHOLE = "<file>"
"""The unit of a test file a run executed: its code whole, no comment, docstring or position of it (ci.py's
`code_of`), as the run's tests are all of it; a read of its text, an `inspect` or a traceback's, is its
bytes'."""
LOOKUP = "lookup:"
"""What an import's search of a checkout directory for a name is recorded under (`missed`), the directory
and the name: ci.py's `contents` keys the entries there an import of the name finds (a module, a package, an
extension), so the name's arrival reruns the run whose import of it failed, and no other name's does."""


SHADOWED = f"{LOOKUP}tests/"
"""The prefix every import is recorded under (`shadowing`)."""
DIST = "dist:"
"""What an installed distribution a run imported a module of is recorded under (`distributions`), by its
normalized name (`normalized`): digests.py's `distribution` keys its pins in the locks, so a bump of one
package reruns the runs that imported it, and no other."""


def normalized(name: str) -> str:
    """Distribution `name` as an index and a lock spell it (PEP 503)."""
    return "-".join(filter(None, name.lower().replace("_", "-").replace(".", "-").split("-")))


def distributions(items: Collection[str], owners: Mapping[str, Sequence[str]]) -> set[str]:
    """The installed distributions (`DIST`) owning each top-level module a run imported among `items` (the
    lookups `shadowing` records every import by), as `owners`, the tests' environment's metadata, maps them
    (importlib.metadata's `packages_distributions`, read by its own interpreter: the supervisor runs
    another): what a run imported of a distribution, its native extensions too, goes through an import of
    its top-level module, and a module a test reached without importing it was imported earlier in the
    process, whose record is every later file's. Rime's names stand for its import (`RIME`)."""
    imported = {item.removeprefix(SHADOWED) for item in items if item.startswith(SHADOWED)} - {"rime"}
    return {DIST + normalized(owner) for top in imported for owner in owners.get(top, ())}


RIME = "rime:"
"""What a run took of the `rime` package is recorded under (`watched`): each public name, whose sources its
wheel digests (digests.py's `rime_part`), so a release reruns the runs that took a name it changed and no
other (row 19743: a pin of rime ran the whole suite again); and no name, which is all of it, where the run
listed the module (`WHOLE_RIME`) or took a private one."""
WHOLE_RIME = ("__dict__", "__all__", "__version__")
"""The module's own names that show what it holds: its `vars` or `dir`, a star import's, its release. The rest
(`__spec__`, `__file__`) are the import system's and say nothing of it."""


RIME_LIBRARY = f"{RIME}librime_xla.so"
"""The library of Rime's that XLA's GPU compiler calls, taken by a run that gives a process that compiler
(`gpu`): JAX's CUDA plugin loads it into every process that lists its backends, a CPU's among them, where
nothing calls it."""


def gpu(code: types.CodeType, platform: object) -> str | None:
    """What jax's function `code`, entered with `platform`, gives its process of a GPU: "pool" where it opens
    one, "compiler" where it makes a topology's devices (`COMPILE_ONLY`), "" where it opens another platform's
    backend; None where `code` is no such function."""
    if code.co_name == OPENED[0] and code.co_filename.endswith(OPENED[1]):
        return "pool" if platform in GPUS else ""
    made = COMPILE_ONLY.get(code.co_name)
    return "compiler" if made is not None and code.co_filename.endswith(made) else None


def watched(write: Callable[[str], None], path) -> importlib.machinery.ModuleSpec | None:
    """The spec `rime` is imported by from `path`, whose loader, once it has run it, gives the package and its
    extension a class that passes each name taken of either to `write` (`RIME`): the modules a run holds are
    the ones it would, whichever way it reaches a name (an attribute, `from`, `getattr`, a pickle's)."""

    class Watched(type(sys)):
        def __getattribute__(self, name):
            if not name.startswith("_"):
                write(f"{RIME}{name}")
            elif name in WHOLE_RIME or (not name.startswith("__") and name != "_rime"):
                write(RIME)
            return super().__getattribute__(name)

    spec = importlib.machinery.PathFinder.find_spec("rime", path)
    if spec is None or spec.loader is None:
        return spec
    loader = spec.loader
    run = loader.exec_module

    def executed(module):
        del loader.exec_module
        run(module)
        for each in (module, sys.modules["rime._rime"]):
            each.__class__ = Watched

    loader.exec_module = executed
    return spec


def shadowing(name: str) -> str:
    """What module `name`, which a run imported, is recorded under: the lookup of its top-level name in
    tests/ (`LOOKUP`), which leads sys.path, so a helper of that name arriving there, which would shadow it,
    reruns the run (ci.py's `looked_up`), and one of another name does not."""
    return f"{SHADOWED}{name.partition('.')[0]}"


def opening(recorded: Callable[[str], None], root: str, scope: Callable[[], object] = lambda: None) -> None:
    """`os.open` wrapped, whose audit event names a path relative to `dir_fd` without the descriptor:
    such an open, once it has opened to read, is passed to `recorded` as what the descriptor it
    opened names (`placed`). Each existence or size probe (`PROBES`) is passed to `recorded` as the path it
    asks after (`probed`), there or not, which the record then keys (ci.py's `contents`): a fixture's
    arrival reruns its probers, and no other file. A path is recorded once for
    each `scope` (the record's owner where files share a process: lifetime.py's `owner`)."""
    for owner, names in PROBES:
        for name in names:
            setattr(owner, name, probed(getattr(owner, name), recorded, root, scope))
    plain = os.open

    def opened(path, flags, mode=0o777, *, dir_fd=None):
        if dir_fd is None:
            return plain(path, flags, mode)
        placing.relative = True
        try:
            descriptor = plain(path, flags, mode, dir_fd=dir_fd)
        finally:
            placing.relative = False
        if flags & os.O_ACCMODE != os.O_WRONLY and (name := placed(
                os.readlink(f"/proc/self/fd/{descriptor}"), root)) is not None:
            recorded(f"{BOTH}{name}" if flags & os.O_ACCMODE == os.O_RDWR else name)
        return descriptor

    os.open = opened


REWRITER = f"{os.sep}_pytest{os.sep}assertion{os.sep}rewrite.py"
"""pytest's assertion rewriter, which reads a test file's or a conftest's text to compile it: an import's
read, whose record is the code it ran (`code_unit`)."""


def rewriting() -> bool:
    """Whether the open being audited is pytest's assertion rewriter's read of a module's text on its way to
    compiling it (`REWRITER`), within the few frames between the audit hook and its `_rewrite_test`."""
    frame = sys._getframe(2)
    for _ in range(8):
        if frame is None:
            return False
        if frame.f_code.co_filename.endswith(REWRITER) and frame.f_code.co_name == "_rewrite_test":
            return True
        frame = frame.f_back
    return False


def listing_tool(name: str) -> bool:
    """Whether code in file `name` lists directories for the import system, for its search of the
    installed distributions (the locks' to key) or for pytest's collection, whose listings are no
    test's input: what they find is recorded as it runs. The rest of the standard library's
    frozen modules (`os.walk`'s) list for whoever calls them."""
    return (name in IMPORTING or f"{os.sep}_pytest{os.sep}" in name
            or f"{os.sep}importlib{os.sep}metadata{os.sep}" in name)


def programs(event: str, args: tuple) -> list:
    """The programs a process start of `event` may run, by the paths its audit names: `subprocess`'s
    executable (its command's first word where it names none), `_posixsubprocess`'s candidates, and
    none for a fork, whose child runs this process's own code."""
    if event in ("subprocess.Popen", "os.posix_spawn", "os.exec"):
        return [args[0]]
    if event == "_posixsubprocess.fork_exec":
        return list(args[0] or ())
    if event == "os.spawn":
        return [args[1]]
    return []


def native(names: list) -> bool:
    """Whether every one of `names`, and at least one, is a program of `TOOLS`. A start that names
    its program by a file descriptor (`os.execve`'s), or by nothing, is no tool's."""
    return bool(names) and all(isinstance(name, (str, bytes, os.PathLike))
                               and tool(os.path.basename(os.fsdecode(name))) in TOOLS for name in names)


def tool(base: str) -> str:
    """The tool a program's file name `base` is: itself, or `ffmpeg` for imageio-ffmpeg's bundled build, named
    by its platform and version (ffmpeg-linux-x86_64-v7.0.2)."""
    platform, _, version = base.removeprefix("ffmpeg-").rpartition("-")
    bundled = base.startswith("ffmpeg-") and "-" in platform and version.startswith("v")
    return "ffmpeg" if bundled else base


def linker_cache(event: str, args: tuple) -> str | None:
    """The input (`LINKER_CACHE`) of a start that lists the linker cache: `ldconfig -p` and nothing else, its
    program named as one of `LISTERS`. None for any other start, a lister named on PATH or relatively among
    them, which no lookup could resolve as the start did."""
    if event != "subprocess.Popen":
        return None
    program, argv = args[0], args[1]
    if not isinstance(program, (str, bytes)) or os.fsdecode(program) not in LISTERS:
        return None
    if not isinstance(argv, (list, tuple)) or len(argv) != 2 or not isinstance(argv[1], (str, bytes)) \
            or os.fsdecode(argv[1]) != "-p":
        return None
    return f"{LINKER_CACHE}{os.fsdecode(program)}"


def start(event: str, args: tuple, directory: str) -> str | None:
    """How a process start the audit names counts for its test file: None for none of its own (a
    native tool, or a start beneath the one that counts it, `_beneath`), "followed" for a child that
    records itself into `directory`, else "unfollowed"."""
    if event not in SPAWNS:
        return None
    if event != "subprocess.Popen" and _beneath():
        return None
    if native(programs(event, args)):
        return None
    if event == "subprocess.Popen":
        program, argv, environment = args[0], args[1], args[3]
        named = (os.environ if environment is None else environment).get(CHILDREN)
        if named == directory and _this_python(program):
            return "followed"
        if named == directory and _launched_here(argv):
            return "launched"
    return "unfollowed"


def child_start(code: types.CodeType) -> bool:
    """Whether `code` is multiprocessing's start of a child (`CHILD_START`)."""
    file, name = CHILD_START
    return code.co_qualname == name and code.co_filename.endswith(file)


def child_kind(starting: types.FrameType) -> str | None:
    """How the multiprocessing start in the frame `starting` counts (`start`): "followed" for a child it
    spawns, a fresh interpreter in this process's environment that records itself; None for one it forks,
    which `FORK` counts in a followed child; else "unfollowed", a spawned one whose interpreter runs no
    `.pth` (-S, where a start passes it on) among them."""
    process = starting.f_locals.get("self")
    method = getattr(type(process), "_start_method", None)
    if method is None and (multiprocessing := sys.modules.get("multiprocessing")) is not None:
        method = multiprocessing.get_start_method(allow_none=True)
    if method == "fork":
        return None
    return "followed" if method == "spawn" and "-S" not in vars(subprocess)[PASSED_ON]() else "unfollowed"


def described(root: str, event: str | None = None, args: tuple = (), starting=None) -> str:
    """A start no record follows, as its file's record names it (`WHY`): the multiprocessing process starting
    in the frame `starting` and its start method, or the program the audit `event` names (a descriptor by
    its number), and the first caller outside the standard library's process modules and the recorder, by
    its checkout path or its installed package's. Formatting alone, never failing: no file is probed, and
    anything it cannot read is said so, the start itself counted as before."""
    try:
        if starting is not None:
            process = starting.f_locals.get("self")
            method = getattr(type(process), "_start_method", None)
            if method is None and (multiprocessing := sys.modules.get("multiprocessing")) is not None:
                # The context set, else "default": resolving one would import and probe in the callback.
                method = multiprocessing.get_start_method(allow_none=True) or "default"
            what = f"{type(process).__name__} ({method} start)"
        else:
            names = programs(event, args) if event else []
            name = names[0] if names else None
            program = (f"descriptor {name}" if isinstance(name, int)
                       else os.path.basename(os.fsdecode(name)) if name is not None else "?")
            what = f"{event} {program}"
        frame, caller = sys._getframe(1), "?"
        while frame is not None:
            name = frame.f_code.co_filename
            if not _recorders_or_process_modules(name):
                place = (name[len(root):].lstrip("/") if name.startswith(root)
                         else name.rpartition("site-packages/")[2])
                caller = f"{place}:{frame.f_lineno} {frame.f_code.co_name}"
                break
            frame = frame.f_back
        said = f"{what} from {caller}"
    except Exception as error:  # Evidence only: the start is counted whatever this says.
        said = f"a start not described ({type(error).__name__})"
    return one_line(said)


def noted(writing: Callable[[], None]) -> None:
    """A reason written (`writing`), evidence only: a log that cannot take it (closed, or an encoding it
    refuses) fails nothing, its start's marker written already."""
    with contextlib.suppress(OSError, ValueError):
        writing()


def one_line(said: str) -> str:
    """A reason as a log line holds it: one line, ASCII, anything else escaped, at most 240 characters."""
    return " ".join(said.encode("ascii", "backslashreplace").decode("ascii").split())[:240]


def _recorders_or_process_modules(filename: str) -> bool:
    """Whether code of `filename` is the recorder's or the standard library's that starts a process for its
    caller (multiprocessing, concurrent.futures, subprocess, threading, os), by the modules' own files."""
    for package in ("multiprocessing", "concurrent.futures"):
        where = getattr(sys.modules.get(package), "__file__", None)
        if where is not None and filename.startswith(os.path.dirname(where) + os.sep):
            return True
    files = {getattr(sys.modules.get(name), "__file__", None) for name in ("subprocess", "threading", "os")}
    recorder = {__file__, os.path.join(os.path.dirname(__file__), "lifetime.py")}
    return filename in files | recorder | {"<frozen os>"}


def _launched_here(argv) -> bool:
    """Whether `argv` is uv's run of this very interpreter (`uv run ... --python <this interpreter> ...`),
    which layers a requirement over this environment and runs its Python with it, the `.pth` among its paths,
    so the child records itself as any other does, beside any Python uv starts to ask the interpreter what it
    is (`HELPERS`; tests/release_support.py: a release's code under its own transformers)."""
    if isinstance(argv, (str, bytes, os.PathLike)) or argv is None:
        return False
    words = [os.fsdecode(word) for word in argv if isinstance(word, (str, bytes, os.PathLike))]
    if len(words) < 4 or os.path.basename(words[0]) != "uv" or words[1] != "run" or "--python" not in words:
        return False
    at = words.index("--python") + 1
    return at < len(words) and _this_python(words[at])


def _beneath() -> bool:
    """Whether the start the audit names is `subprocess`'s own beneath the Popen its audit already named, or
    multiprocessing's of an interpreter (`SPAWNED_BY`)."""
    frame, (file, name) = sys._getframe(2), SPAWNED_BY
    while frame is not None:
        made, called = frame.f_code.co_filename, frame.f_code.co_name
        if made == subprocess.__file__ or called == name and made.endswith(file):
            return True
        frame = frame.f_back
    return False


def _this_python(program) -> bool:
    if not isinstance(program, (str, bytes, os.PathLike)):
        return False
    path = os.fsdecode(program)
    return os.path.realpath(path if os.sep in path else os.path.join(sys.prefix, "bin", path)) == \
        os.path.realpath(sys.executable)


@functools.lru_cache(maxsize=1 << 14)
def absolute(path: str, root: str) -> str | None:
    """Absolute path `path` placed in the checkout at `root` (`placed`): a function of its text alone, kept
    for the paths probed most lately, however many a run probes."""
    return placed(os.path.abspath(path), root)


def probed(probe: Callable[..., object], recorded: Callable[[str], None], root: str,
           scope: Callable[[], object] = lambda: None) -> Callable[..., object]:
    """`probe` (`PROBES`), which passes the path it is asked about to `recorded`, as `PROBED` and that path,
    before it answers: but a listing tool's (`listing_tool`), whose probes, as its listings, look for what
    it then records as it runs, and one a probe makes in answering (pathlib's `is_dir` asks `stat`), whose
    caller's probe is already recorded. An absolute path's place is the same whoever asks and wherever
    from, so it is kept (`absolute`), and its asker's frame is read only where it is the checkout's: most
    probes are of the environment's packages, and placing each was 1.3-1.9% of a task (py-spy,
    2026-11-12)."""

    # The checkout paths recorded as probed, by the record they went to (`scope`): a path is recorded once a
    # record, so a probe of one already in it reads no frame and records nothing (2026-12-02: one row's tests
    # spent 21.5 of 111 s here, recording the same paths again on every probe).
    recorded_once: set[tuple[object, str]] = set()

    @functools.wraps(probe)
    def asked(path, *arguments, **keywords):
        if getattr(placing, "probing", False):
            return probe(path, *arguments, **keywords)
        if type(path) is str and (scope(), path) in recorded_once:
            placing.probing = True
            try:
                return probe(path, *arguments, **keywords)
            finally:
                placing.probing = False
        if type(path) is str and path.startswith(os.sep):
            name = absolute(path, root)
            if name is not None and listing_tool(sys._getframe(1).f_code.co_filename):
                name = None
            elif name is not None:
                recorded_once.add((scope(), path))
        else:
            # A path relative to a directory descriptor (os.stat's dir_fd) is placed in the directory it
            # names.
            at = keywords.get("dir_fd")
            base = os.readlink(f"/proc/self/fd/{at}") if at is not None else ""
            listed = isinstance(path, int) or listing_tool(sys._getframe(1).f_code.co_filename)
            name = None if listed or isinstance(path, int) else placed(
                os.path.abspath(os.path.join(base, os.fsdecode(os.fspath(path)))), root)
        if name is not None:
            recorded(PROBED + name)
        placing.probing = True
        try:
            return probe(path, *arguments, **keywords)
        finally:
            placing.probing = False

    return asked


def installed() -> None:
    """The `.pth` that starts `follow` in every Python of this environment launched with
    DEW_EXECUTED_CHILDREN set, and in no other: written once, the same for every checkout, as the
    environment's checkouts share it."""
    # Imported here, once the site has made the environment's paths (lifetime.py boots without it).
    import sysconfig

    line = (f"import os; os.environ.get({CHILDREN!r}) and __import__('runpy').run_path("
            f"os.environ['DEW_EXECUTED_FOLLOWER'], run_name='dew_followed')\n")
    path = Path(sysconfig.get_paths()["purelib"]) / PTH
    if not path.is_file() or path.read_text() != line:
        written = path.with_name(f".{PTH}.{os.getpid()}")
        written.write_text(line)
        written.replace(path)


def closed_imports(seen: set[str], root: str):
    """The import system's first finder once a process's log closed: a module of the checkout at `root` that
    `seen` does not name is not imported, so no code the record misses changes what the process did (a
    finalizer that execs a checkout file by hand past the audit hooks' clearing is
    out of contract)."""

    class Closed:
        @staticmethod
        def find_spec(name, path=None, target=None):
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            origin = getattr(spec, "origin", None) or ""
            if checkout(origin, root) and origin[len(root):] not in seen:
                raise ImportError(f"{origin[len(root):]} was not imported before the run's record closed")

    return Closed


def imports(write: Callable[[str], None]):
    """The import system's first finder that passes each module imported by name, a statement's or
    `importlib.import_module`'s, to `write` as the lookup a helper under tests/ would shadow it at
    (`shadowing`); it finds `rime` alone (`watched`)."""

    class Imports:
        @staticmethod
        def find_spec(name, path=None, target=None):
            write(shadowing(name))
            return watched(write, path) if name == "rime" else None

    return Imports


def missed(write: Callable[[str], None], root: str):
    """The import system's last finder, which an import reaches only where every other finder found nothing:
    it passes each checkout directory the import searched for the name, with the name (`LOOKUP`), to `write`,
    a package's path, or sys.path for a top-level name; it finds nothing itself. An import that fails, or that
    a later finder answers, is then its run's input: a module of that name arriving there reruns it (an
    optional import that now succeeds), and a module of another name does not."""

    class Missed:
        @staticmethod
        def find_spec(name, path=None, target=None):
            leaf = name.rpartition(".")[2]
            for entry in path if path is not None else sys.path:
                if isinstance(entry, str) and (looked := placed(
                        os.path.abspath(os.path.join(entry or os.curdir, leaf)), root)) is not None:
                    write(f"{LOOKUP}{looked}")

    return Missed


class Appended:
    """A record's log at `path`, a line appended at a time as its event happens, so a process killed mid-run
    leaves every line it wrote before. A line the file refuses (the process's own file-size limit, a full disk,
    its descriptor closed under it) is held, in order, and written ahead of the next: writing an event never
    fails the code whose event it is (2027-01-01: a checkpoint test's RLIMIT_FSIZE made the recorder's write the
    save's error). A line still held as the process ends leaves the log without its closing line (`CLOSED`),
    and so its record without a key; and, while any is held, an empty file beside the log says so (`HELD`), as a
    followed child's log is read whole though it never closed (a child killed mid-run, `gathered`)."""

    def __init__(self, path: Path) -> None:
        self.fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC, 0o666)
        self.held = bytearray()
        self.marker, self.marked = f"{path}{HELD}", False

    def write(self, text: str) -> None:
        # One thread at a time (a run's threads each record: one resizing the lines another was writing raised
        # BufferError into a checkpoint test's save); the lines held are taken before they are written, so a
        # line a signal's handler records as they are under way is written after them, and none twice.
        with _appending:
            self.held += text.encode()
            lines, self.held, written = self.held, bytearray(), 0
            try:
                while written < len(lines):
                    written += os.write(self.fd, lines[written:])
            except OSError:  # held for the next line, or none (above)
                self.held[:0] = lines[written:]
            if bool(self.held) != self.marked:
                self.mark()

    def mark(self) -> None:
        # The marker made where lines are held, and gone once they are written. Making it needs no byte written,
        # so a file-size limit, or a descriptor closed under the log, refuses none; where it is refused too (no
        # inode left), the log cannot say it is short. Removing it, refused, leaves the log short: no key.
        with contextlib.suppress(OSError):
            if self.held:
                os.close(os.open(self.marker, os.O_WRONLY | os.O_CREAT | os.O_CLOEXEC, 0o666))
            else:
                os.unlink(self.marker)
            self.marked = bool(self.held)


HELD = ".held"
"""The suffix of the empty file beside a log (`Appended`) while lines it was given are held, not written."""

_appending = threading.RLock()
"""The lock of every record's log (`Appended`)."""
_settling = threading.Lock()
"""The lock of `UNSETTLED` and the unwinding its code's end is watched by (`started_reads`, `watch_takes`)."""


def _locks_forked() -> None:
    # Made anew in a forked child, where the thread that held one is none.
    global _appending, _settling
    _appending, _settling = threading.RLock(), threading.Lock()


os.register_at_fork(after_in_child=_locks_forked)


class Log:
    """A followed child's log in `directory`, by its process's id: each line of a kind and its value once, as
    it happens (`follow`)."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.lines: set[str] = set()
        self.forking = False
        """Whether this process forks a child the audit named (`FORK`)."""
        self.open()

    def open(self) -> None:
        self.file = Appended(self.directory / f"{os.getpid()}.log")

    def write(self, kind: str, value: object) -> None:
        line = f"{kind}\t{value}"
        if line not in self.lines:
            self.lines.add(line)
            self.file.write(line + "\n")

    def born(self) -> None:
        """When this process began, and what started it: where uv ran it, the process that launched uv."""
        self.write("began", time.time())
        parent = os.getppid()
        name, _, rest = Path(f"/proc/{parent}/stat").read_text().partition("(")[2].rpartition(")")
        self.write(*(("launcher", rest.split()[1]) if name == "uv" else ("parent", parent)))

    def start(self, kind: str) -> None:
        """A child started that records itself, by how it counts (`start`)."""
        self.file.write(f"start\t{kind}\n")

    def forks(self) -> None:
        self.forking = True
        self.start("followed")

    def forked(self) -> None:
        self.forking = False

    def begun(self) -> None:
        """In a forked child: a log of its own, which holds all this process ran and read before it, as the
        child goes on from there and nothing that ran here is seen again. A fork of a start's own (a
        `preexec_fn`'s), which no `FORK` named, is no child of this process's to follow."""
        if self.forking:
            before = [line for line in self.lines
                      if not line.startswith(("began\t", "parent\t", "launcher\t"))]
            self.lines.clear()
            self.open()
            self.born()
            for line in before:
                self.write(*line.split("\t", 1))
        self.forked()


def follow() -> None:
    """Log this child for the process that started it, as it runs, once: though the environment processes
    its site-packages' `.pth` files twice (a uv environment's `site` adds the directory again), a second
    start finds the recorder holding its tool and leaves it. Where another tool holds that id the child
    records no files, and says so (`unfollowed`): its file then has no key, and the child starts as it would
    without the recorder."""
    holder = sys.monitoring.get_tool(FOLLOWER_TOOL)
    if holder == FOLLOWER:
        return
    directory, root = Path(os.environ[CHILDREN]), os.environ["DEW_EXECUTED_ROOT"]
    where, log = str(directory), Log(directory)
    write = log.write
    seen: set[str] = set()

    def recorded(name: str) -> None:
        path = name.partition(CODE)[0]
        if checkout(os.path.join(root, path), root):
            seen.add(path)
        write("file", name)

    # A child given its parent's fraction holds one more of the parent's shares where it opens the GPU.
    write("owner", os.environ.get("DEW_EXECUTED_FILE", ""))
    write("inherited", int(os.environ.get(FRACTION, "") == os.environ.get("DEW_EXECUTED_SHARE", "")))
    log.born()
    if any(helper in word for word in sys.orig_argv for helper in HELPERS):
        write("helper", 1)
    for name in list(sys.modules):
        write("file", shadowing(name))

    def started(code, offset):
        if child_start(code):
            starting = sys._getframe(1)
            if (kind := child_kind(starting)) == "followed":
                log.start(kind)
            elif kind is not None:
                write("unfollowed", 1)
                noted(lambda: write("why", described(root, starting=starting)))
            return None
        if (given := gpu(code, sys._getframe(1).f_locals.get("platform"))) is not None:
            if given:
                write("file", RIME_LIBRARY)
            if given == "pool":
                # Registered after jax's own clean-up, so it reads the pool before the backend closes.
                atexit.register(held)
            return None
        name = code.co_filename
        if checkout(name, root):
            frame = sys._getframe(1)
            for unit in (*code_units(code, root), *module_arguments(code, frame, root),
                         *started_reads(code, frame, root, FOLLOWER_TOOL)):
                recorded(unit)
            if reads_backend(code):
                write("read", f"{name[len(root):]}:{code.co_qualname}")
        elif may_read_modules(code, frame := sys._getframe(1), root):
            # Code outside the checkout (a `-c` program, a library's) that may read a checkout module by name.
            for unit in started_reads(code, frame, root, FOLLOWER_TOOL):
                recorded(unit)
        return sys.monitoring.DISABLE

    def held() -> None:
        memory = gpu_memory()
        if isinstance(memory, str):
            write("unopened", memory)
            return
        write("pool", memory[0])
        write("peak", memory[1])

    def audited(event, args):
        # Every audit event of the process arrives here: one of no kind the recorder keeps calls nothing.
        if event in READS:
            name = read(event, args, root)
            if name is not None:
                write("file", name)
        elif event == LOADED:
            if (name := loaded(args, root)) is not None:
                write("file", name)
        elif event == TAKEN:
            if (taken := coded(event, args, root)) is not None:
                recorded(taken)
        elif event == FORK:
            log.forks()
        elif event in SPAWNS:
            if (listed := linker_cache(event, args)) is not None:
                write("file", listed)
                return
            kind = start(event, args, where)
            if kind in ("followed", "launched"):
                log.start(kind)
            elif kind == "unfollowed":
                write("unfollowed", 1)
                noted(lambda: write("why", described(root, event, args)))

    def closing() -> None:
        write("ended", time.time())
        write("closed", 1)
        sys.meta_path.insert(0, closed_imports(seen, root))

    atexit.register(closing)
    if holder is not None:
        write("unfollowed", 1)
        held_by = f"its recorder's monitoring tool {FOLLOWER_TOOL} held by {holder}"
        noted(lambda: write("why", one_line(held_by)))
        return
    sys.meta_path.insert(0, imports(lambda item: write("file", item)))
    sys.meta_path.append(missed(lambda item: write("file", item), root))
    opening(lambda item: write("file", item), root)
    sys.monitoring.use_tool_id(FOLLOWER_TOOL, FOLLOWER)
    sys.monitoring.register_callback(FOLLOWER_TOOL, sys.monitoring.events.PY_START, started)
    sys.monitoring.set_events(FOLLOWER_TOOL, sys.monitoring.events.PY_START)

    def settled(code: types.CodeType, found: list[str]) -> None:
        for unit in found:
            recorded(unit)

    watch_takes(root, FOLLOWER_TOOL, recorded, settled)
    sys.addaudithook(audited)
    os.register_at_fork(after_in_parent=log.forked, after_in_child=log.begun)


def gpu_memory(backend: str = "gpu") -> tuple[int, int] | str:
    """The pool this process held on one of `backend`'s devices and the memory it used there, each the
    most any held, as a lane's share is a fraction of each GPU (`measures.gpu_needs`), read as its last
    atexit before jax's backend closes; or why it cannot say: the backend never opened, as jax said, or no
    device states the most it used (a backend whose allocator keeps no peak), never a peak of 0 it did not
    read."""
    import jax

    try:
        devices = jax.local_devices(backend=backend)
    except RuntimeError as error:  # the backend failed to open, and holds no pool
        return " ".join(str(error).split())
    stats = [device.memory_stats() or {} for device in devices]
    peaks = [stat["peak_bytes_in_use"] for stat in stats if "peak_bytes_in_use" in stat]
    if not peaks:
        return f"no {backend} device states the most memory it used (peak_bytes_in_use)"
    return max(stat.get("peak_pool_bytes", stat.get("bytes_limit", 0)) for stat in stats), max(peaks)


def logged(path: Path) -> dict:
    """A child's log read back: whose it is, what process started it or launched uv for it, whether it is a
    helper's (`HELPERS`), the files it executed and read and the modules it imported, its reads of the
    backend, how many children it followed in turn, whether it started one no event sees or was not followed
    itself, its life, its GPU pool, whether it closed, whether lines it logged were held, never written (`HELD`),
    and whether it ended (`over`), asked before the log is read, so nothing the child logged after is missed."""
    record = {"over": over(int(path.stem)), "pid": int(path.stem), "parent": None, "launcher": None,
              "helper": False, "file": "", "files": set(), "reads": set(), "expected": 0, "launched": 0,
              "unfollowed": False, "why": [], "began": 0.0, "ended": None, "pool": None,
              "peak": None, "inherited": False, "closed": False,
              "held": os.path.exists(f"{path}{HELD}")}
    for line in path.read_text().splitlines():
        kind, _, value = line.partition("\t")
        if kind == "owner":
            record["file"] = value
        elif kind == "file":
            record["files"].add(value)
        elif kind == "read":
            record["reads"].add(value)
        elif kind == "start":
            record["launched" if value == "launched" else "expected"] += 1
        elif kind == "unfollowed":
            record["unfollowed"] = True
        elif kind == "why":
            record["why"].append(value)
        elif kind in ("began", "ended"):
            record[kind] = float(value)
        elif kind in ("pool", "peak", "parent", "launcher"):
            record[kind] = int(value)
        elif kind in ("inherited", "helper", "closed"):
            record[kind] = value == "1"
    return record


def over(pid: int) -> bool:
    """Whether process `pid` has ended: gone, or left unreaped by its parent. One whose state cannot be read
    has not."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return True
    except OSError:
        return False
    return stat.rpartition(")")[2].split()[0] in ("Z", "X")


def gathered(directory: Path, expected: dict[str, int], launched: dict[str, int] | None = None,
             roots: Collection[int] = ()) -> dict[str, dict]:
    """What each test file's children logged in `directory`, by the file that started them (`""`, every
    file's, for those started outside a file's tests), given how many children the files' own processes
    `roots` started (`expected`) and launched through uv (`launched`) for each: their files and reads,
    whether every start was followed, each by a log of its own (`unmatched`), and every child's log closed or
    its child ended, whether every log closed (`closed`), the most GPU memory a child that took the parent's
    fraction held (`peak`), and the GPU pools they held at once, the parent's share counted apart (`shares`,
    the children that took its fraction) from the bytes of those that named their own."""
    records = [logged(path) for path in directory.glob("*.log")] if directory.is_dir() else []
    found: dict[str, dict] = {}
    launched = launched or {}
    for name in {*expected, *launched, *(record["file"] for record in records)}:
        own = [record for record in records if record["file"] == name]
        whole = [record for record in own if record["closed"]]
        running = [record for record in own if not record["closed"] and not record["over"]]
        short = [record for record in own if record["held"]]
        pooled = [record for record in whole if record["pool"]]
        inherited = [record for record in pooled if record["inherited"]]
        lost = unmatched(own, roots, expected.get(name, 0), launched.get(name, 0))
        found[name] = {
            "files": {path for record in own for path in record["files"]},
            "reads": {site for record in own for site in record["reads"]},
            "followed": not running and not lost and not short and not any(r["unfollowed"] for r in own),
            "closed": len(whole) == len(own),
            # Why not, as its file's record says (`recorded`): no part of whether.
            "why": sorted({reason for record in own for reason in record["why"]} | set(lost)
                          | ({f"{len(running)} of {len(own)} children still running"} if running else set())
                          | ({f"{len(short)} of {len(own)} children's logs short of lines they were refused"}
                             if short else set())),
            "peak": max((record["peak"] for record in inherited if record["peak"] is not None), default=None),
            "shares": _most_at_once(inherited, lambda record: 1),
            "pools": _most_at_once([r for r in pooled if not r["inherited"]], lambda record: record["pool"])}
    return found


def unmatched(own: list[dict], roots: Collection[int], expected: int, launched: int) -> list[str]:
    """Where the children's logs `own` are not one for each start, by the process that made it: `expected` of
    `roots`' together and each child's own, each start's child a log that names its starter; and one for each
    launch (uv's run of this interpreter, whose child names who launched uv), `launched` of theirs and each
    child's. A log whose starter is none of these is a child of one that ran with no recorder. A helper's
    (`HELPERS`) is no start's: counted with the rest, the resource tracker's stood for such a child."""
    found = []
    for made, count, by, said in (("expected", expected, "parent", "starts"),
                                  ("launched", launched, "launcher", "launches")):
        owed = {None: count, **{record["pid"]: record[made] for record in own}}
        logs = Counter(None if record[by] in roots else record[by] for record in own
                       if not record["helper"] and (record["launcher"] is None) == (by == "parent"))
        found += [f"{logs[pid]} child logs for {owed.get(pid, 0)} {said} of one process"
                  for pid in {**owed, **logs} if logs[pid] != owed.get(pid, 0)]
    return found


def _most_at_once(records: list[dict], weight) -> int:
    """The most of `weight` the `records` held at once, over their lives."""
    events = sorted([(record["began"], weight(record)) for record in records]
                    + [(record["ended"], -weight(record)) for record in records])
    most = held = 0
    for _, change in events:
        held += change
        most = max(most, held)
    return most


def log_events(path: Path) -> list[list[str]]:
    """The events of the recorder's log at `path` (lifetime.py), each its owner and its item, in the order
    they were written; none where there is no log. A line cut short by a kill names no event."""
    text = path.read_text() if path.is_file() else ""
    return [line.split("\t", 1) for line in text.splitlines() if "\t" in line]


def visited(lines: list[list[str]]) -> list[str]:
    """The test files whose tests ran, in `lines` (`log_events`), one for each visit (executed.py's switch to
    a file as its test starts): the last is the file whose test started last, so the one that was running
    where the process was stopped."""
    return [name for name, item in lines if item == VISIT and name != SHARED]


def _mirrored(item: str, mirrored: Collection[str]) -> bool:
    """Whether `item`, a unit `SHARED` ran, is one of `mirrored` (`recorded`): the unit, its module, or, a name its
    module binds (`BIND`), where its module's top level is."""
    module, _, unit = item.partition(CODE)
    return item in mirrored or module in mirrored or (unit.startswith(BIND) and f"{module}{CODE}{TOP}" in mirrored)


def recorded(path: Path, owners: Mapping[str, Sequence[str]],
             mirrored: Collection[str] = ()) -> dict[str, dict]:
    """Each test file's record in the log at `path` and its children's (followed.py's `gathered`): the files
    it executed and read, every earlier file's up to the end of its last visit, `SHARED`'s whenever, and its
    own and `SHARED`'s children's, with the distributions owning what they imported (`distributions`, by
    `owners`) (`depends`, None for a file without a key); its reads of the backend and its
    marks; and the GPU memory it held, its children's pools and shares. A file the log never names has no
    record. The harness's code `SHARED` ran is an input but where a row's key holds what it decided already:
    `mirrored`, each a module or a unit of one (2026-12-10: session.py's `<module>` and cuts, run in every
    split file's collection, re-keyed 109,000 seconds of rows a train though the group's members, which the
    key holds, stood). A file's own run of the harness's code (a test of it) is its input whole."""
    lines = [[name, item] for name, item in log_events(path)
             if name != SHARED or CODE not in item or not _mirrored(item, mirrored)]
    # A row run past a recycle (recycle.py) is several processes', one after another, each with its own end.
    roots = [int(item[len(ROOT):]) for _, item in lines if item.startswith(ROOT)]
    closed = lines.count([SHARED, CLOSED]) == max(len(roots), 1)
    starts = Counter(name for name, item in lines if item == f"{STARTED}followed")
    launches = Counter(name for name, item in lines if item == f"{STARTED}launched")
    children = gathered(path.with_name(f"{path.name}.children"), dict(starts), dict(launches), roots)
    blank = {"files": set(), "reads": set(), "followed": True, "closed": True, "why": [], "peak": None,
             "shares": 0, "pools": 0}
    shared_child = children.get(SHARED, blank)
    visits = [(index, name) for index, (name, item) in enumerate(lines) if item == VISIT]
    files = list(dict.fromkeys(visited(lines)))
    shared = [item for name, item in lines if name == SHARED]
    peaks = [int(item[len(PEAK):]) for item in shared if item.startswith(PEAK)]
    arenas = [int(item[len(ARENA):]) for item in shared if item.startswith(ARENA)]
    out = {}
    for file in files:
        # Up to the end of its last visit: the next owner's visit, or the log's end.
        last = max(index for index, name in visits if name == file)
        end = next((index for index, _ in visits if index > last), len(lines))
        before = lines[:end]
        child = children.get(file, blank)
        unfollowed = any(item == f"{STARTED}unfollowed" for _, item in before) or \
            f"{STARTED}unfollowed" in shared
        whole = closed and not unfollowed and child["followed"] and shared_child["followed"]
        inputs = {item for _, item in before if not item.startswith(EVIDENCE)} | {
            item for item in shared if not item.startswith(EVIDENCE)}
        held = [each for each in (*peaks, child["peak"], shared_child["peak"]) if each is not None]
        combined = inputs | child["files"] | shared_child["files"]
        combined |= distributions(combined, owners)
        written = {item for item in combined if item.startswith(BOTH)}
        out[file] = {
            "depends": sorted(combined) if whole and not written else None,
            "reads": sorted({item[len(READ):] for name, item in lines if name in (file, SHARED)
                             and item.startswith(READ)} | child["reads"] | shared_child["reads"]),
            "peak": max(held) if len(files) == 1 and whole and child["closed"] and held else None,
            "arena": max(arenas) if len(files) == 1 and whole and arenas else None,
            # Why a file keeps no key: what it or a child started that no record follows, a child still
            # running or uncounted, a checkout file opened to write (no part of whether it keeps one).
            "why": None if whole and not written else sorted(
                {item[len(WHY):] for _, item in before if item.startswith(WHY)}
                | {item[len(WHY):] for item in shared if item.startswith(WHY)}
                | {*child["why"], *shared_child["why"]} | (set() if closed else {"its log unclosed"})
                | {f"opened {item[len(BOTH):]} to write" for item in written})[:12],
            # The shared children may run beside the file's own: their counts together bound both.
            "shares": child["shares"] + shared_child["shares"],
            "pools": child["pools"] + shared_child["pools"]}
    return out


if __name__ == "dew_followed":
    follow()
