"""The test cache's recorder of what a task's pytest process executed, read, imported and started, for its
whole life (row 2560): it starts before the interpreter's site, the environment's `.pth` files and pytest
(`boot`, which invocation.py's `pytest_run` launches with `-S`), and writes each event to an append-only log
as it happens, under the test file it is owed to (`owners`). The supervisor (ci.py's `tested`) reads the log
once the process group has exited (`recorded`), so what ran last, a late sessionfinish hook, an atexit, a
finalizer, is in it however late it ran, with no report frozen at a hook to outlive.

An event's owner is the test file whose tests run (executed.py's hooks switch it), or `SHARED`, the empty
name, for what runs for every file: collection, conftests, session- and package-scoped fixtures, and all
from the session's end on. A file's record (`recorded`) is everything the process did up to the end of the
file's last visit, its owner's and any earlier file's alike, as what ran before it may serve it from a
cache or a module it left, everything `SHARED` did, whenever, and its own children's and `SHARED`'s
children's records (followed.py). A process whose log never closed, or one with a start no event follows,
leaves the files it reached without a key. The standard library alone: it runs before site-packages are
on the path."""

import atexit
import contextlib
import importlib
import os
import runpy
import subprocess
import sys
from multiprocessing.process import BaseProcess
from pathlib import Path

import followed
from followed import ARENA, CLOSED, EVIDENCE, PEAK, READ, ROOT, SHARED, STARTED, UNOPENED, VISIT, WHY
from invocation import DURATIONS

LOG = "DEW_EXECUTED_LOG"
"""Where the recorder writes its log, named by the supervisor (ci.py's `tested`)."""
TOOL = 3
"""sys.monitoring's tool ids 0-2 and 5 are the debugger's, coverage's, the profiler's and the optimizer's;
followed.py's children hold 4."""
CHILD_START = BaseProcess.start.__code__
"""Where every multiprocessing context starts a child: Python 3.12 audits no spawn or forkserver start."""

root = os.getcwd() + os.sep
owners: list[str] = [SHARED]
"""The owner of what runs now: a test file while its tests run (`switch`), with `SHARED` pushed over it while
a session-scoped fixture is made or ended (`push`)."""
readers: list[str] = []
"""Whose evidence a read of the backend is: a test file's, a test module's while it is collected, or every
file's (`SHARED`) where none is set and while a session fixture runs."""
seen: set[str] = set()
"""The checkout's files the log names: after it closes, no other may be imported (`closing`)."""
logged: set[tuple[str, str]] = set()
log = None
importer = None
"""The recorder's import finder (followed.py's `imports`), first in the import system (`leading`)."""
children = ""
"""Where this process's followed children log (`gathered`), beside the log; named in their environment once
the site is made, so the `.pth` that starts `follow` in a child (followed.py) never starts it here."""


def owner() -> str:
    """Whose an event is now."""
    return owners[-1]


def write(name: str, item: str) -> None:
    """Event `item` owed to `name`, as it happens: a line of its own, so a process killed mid-run leaves
    every line it wrote before; once each, but a process start, each of which owes its own record."""
    if (name, item) in logged:
        return
    if not item.startswith(STARTED):
        logged.add((name, item))
    if not item.startswith(EVIDENCE) and checkout_file(path := item.partition(followed.CODE)[0]):
        seen.add(path)
    assert log is not None  # Opened by `start`, before any event.
    log.write(f"{name}\t{item}\n")


def checkout_file(item: str) -> bool:
    return item.endswith(".py") and ":" not in item


def switch(name: str) -> None:
    """The test file `name`'s tests run now (`SHARED` once the session ends), each code object it runs
    recorded again under it, and the visit logged: a file a session parameter revisits holds what ran
    between its visits (`recorded`)."""
    owners[0] = name
    assert log is not None  # Opened by `start`, before any visit.
    log.write(f"{name}\t{VISIT}\n")
    if len(owners) == 1:
        os.environ["DEW_EXECUTED_FILE"] = name
    sys.monitoring.restart_events()


def push(name: str) -> None:
    """`name` owns what runs until the matching `pop`: `SHARED`, over a test file, for a session fixture."""
    owners.append(name)
    os.environ["DEW_EXECUTED_FILE"] = name
    sys.monitoring.restart_events()


def pop() -> None:
    owners.pop()
    os.environ["DEW_EXECUTED_FILE"] = owners[-1]
    sys.monitoring.restart_events()




def kept(read: str | None) -> None:
    # The durations record is split.py's, which cuts a split file from it, read or probed: the file's own
    # entries are its groups' input (ci.py's `cache_key`, `members`), no other file's.
    if read is not None and read.removeprefix(followed.PROBED) != str(DURATIONS):
        write(owner(), read)


module_reads: dict = {}
"""Each checkout code object's reads of the checkout's modules (`followed.module_reads`), by the code object."""


def taken(code, offset, value, *rest) -> None:
    """sys.monitoring's CALL of code that takes modules by key (`followed.by_key`), and PY_RETURN of
    `importlib.import_module`: the call's first argument, or the checkout module it returned, taken as a value
    (`followed.taken_module`), its owner's. PY_RETURN of code whose imports were not all found as it started
    (`read_modules`): its reads read again, the modules it imported found now."""
    if rest or code is importlib.import_module.__code__:
        if (item := followed.taken_module(rest[0] if rest else value, root)) is not None:
            write(owner(), item)
        return
    found, _ = followed.module_reads(code, sys._getframe(1), root)
    module_reads[code] = tuple(found)
    for item in found:
        write(owner(), item)
    sys.monitoring.set_local_events(TOOL, code, sys.monitoring.events.CALL if followed.by_key(code) else 0)


def read_modules(code, frame) -> tuple[str, ...]:
    """What `code`, starting in `frame`, reads of the checkout's modules (`followed.module_reads`), read off it
    once: its calls watched where it takes modules by key, and its return where an import it makes was not found
    as it started (`taken`)."""
    if (reads := module_reads.get(code)) is None:
        found, settled = followed.module_reads(code, frame, root)
        reads = module_reads[code] = tuple(found)
        events = (sys.monitoring.events.CALL if followed.by_key(code) else 0) | (
            0 if settled else sys.monitoring.events.PY_RETURN)
        if events:
            sys.monitoring.set_local_events(TOOL, code, events)
    return reads


def started(code, offset):
    """sys.monitoring's PY_START: the checkout's code a run executes, once an owner, and where it reads the
    backend; a multiprocessing child's start, which one it spawns follows (`followed.child_kind`)."""
    if code is CHILD_START:
        kind = followed.child_kind(sys._getframe(1)) or "unfollowed"
        write(owner(), f"{STARTED}{kind}")
        if kind == "unfollowed":
            noted(starting=True)
        return None
    if (given := followed.gpu(code, sys._getframe(1).f_locals.get("platform"))) is not None:
        if given:
            write(owner(), followed.RIME_LIBRARY)
        if given == "pool":
            # Registered after jax's own clean-up, so it reads the pool before the backend closes.
            atexit.register(peaked)
        return None
    name = code.co_filename
    if not followed.checkout(name, root):
        # Code outside the checkout (a `-c` program, a library's) that may read a checkout module by name is read
        # as the checkout's is, at each start; any other is seen once.
        frame = sys._getframe(1)
        if not followed.may_read_modules(code, frame, root):
            return sys.monitoring.DISABLE
        reads = read_modules(code, frame)
        for item in reads:
            write(owner(), item)
        return None if reads else sys.monitoring.DISABLE
    # A conftest's fixtures and hooks as any module's functions: each file's run that ran one keys it, so no
    # event of it is turned off after its first owner's (`followed.code_unit`); with the names of its module a
    # function reads (`followed.code_units`).
    for unit in followed.code_units(code, root):
        write(owner(), unit)
    # What it reads of the checkout's modules (`followed.module_reads`), read off its code once, and of those it
    # is given each time.
    frame = sys._getframe(1)
    for item in (*read_modules(code, frame), *followed.module_arguments(code, frame, root)):
        write(owner(), item)
    if code.co_name == "<module>":
        # Each module body sees every reader it calls, however many bodies called it before.
        sys.monitoring.restart_events()
    if followed.reads_backend(code):
        site = f"{READ}{name[len(root):]}:{code.co_qualname}"
        if readers:
            write(readers[-1], site)
        # The callback runs in the reader's frame, under the bodies of the modules being imported.
        frame = sys._getframe(1)
        while frame is not None:
            body = frame.f_code.co_filename
            if frame.f_code.co_name == "<module>" and followed.checkout(body, root) and \
                    Path(body).name != "conftest.py":
                if Path(body).name.startswith("test_"):
                    write(body[len(root):], site)
                elif not readers:
                    write(SHARED, site)
            frame = frame.f_back
    return sys.monitoring.DISABLE


def audited(event, args):
    """A read the audit names, kept as the run's input, a native extension the import system loaded among them
    (`followed.loaded`); a listing of the linker cache, kept as its input
    (`followed.linker_cache`); any other process start, kept as how its owner's child ran."""
    if event in followed.READS:
        kept(followed.read(event, args, root))
    elif event == followed.LOADED:
        kept(followed.loaded(args, root))
    elif event == followed.TAKEN:
        if (taken := followed.coded(event, args, root)) is not None:
            write(owner(), taken)
    elif event in followed.SPAWNS and (listed := followed.linker_cache(event, args)) is not None:
        kept(listed)
    elif event in followed.SPAWNS and (kind := followed.start(event, args, children)) is not None:
        write(owner(), f"{STARTED}{kind}")
        if kind == "unfollowed":
            noted(event=event, args=args)


def noted(event: str | None = None, args: tuple = (), starting: bool = False) -> None:
    """Why the start just counted unfollowed is (`followed.described`; where `starting`, the multiprocessing
    start whose frame called `started`), its owner's evidence: nothing it does, a frame read or a line
    written, fails the start, which its marker counted already."""
    # A frame read the stack cannot give or an audit hook refuses, or a line the log cannot take, fails
    # nothing.
    with contextlib.suppress(OSError, ValueError, RuntimeError):
        frame = sys._getframe(2) if starting else None
        write(owner(), f"{WHY}{followed.described(root, event, args, frame)}")


def peaked() -> None:
    memory = followed.gpu_memory()
    if isinstance(memory, str):
        write(SHARED, f"{UNOPENED}{memory}")
    else:
        write(SHARED, f"{PEAK}{memory[1]}")
        write(SHARED, f"{ARENA}{memory[0]}")


def leading() -> None:
    """The recorder's import finder put first again, ahead of one a later import system user put first
    (pytest's assertion rewriter, which finds a module it rewrites itself), so it still sees every import."""
    assert importer is not None  # Made by `start`.
    sys.meta_path.remove(importer)
    sys.meta_path.insert(0, importer)


def closing() -> None:
    """The log's last line, as the last atexit runs; past it, no checkout module it does not name imports."""
    write(SHARED, CLOSED)
    sys.meta_path.insert(0, followed.closed_imports(seen, root))


def boot() -> None:
    """Start recording, then run the module `python -m` would (sys.argv's first argument) with the rest as its
    arguments: the log opened and its closing registered before anything else registers an atexit, monitoring
    and the audit hook in place before the interpreter's site, the environment's `.pth` files and pytest run,
    and the modules already loaded the shared run's."""
    global log, children, importer
    if LOG not in os.environ:
        # A targeted run (ci.py's `targeted`) records nothing: the site, then the module, as `-m` would.
        run()
        return
    # A recorded process is no followed child of one that started it (a test of these tools runs a task):
    # one recorder each, so the `.pth` the site runs leaves this process alone, and the start that made it
    # owes the starter a record it never writes, keeping no key there.
    for name in (followed.CHILDREN, "DEW_EXECUTED_ROOT", "DEW_EXECUTED_FOLLOWER", "DEW_EXECUTED_SHARE"):
        os.environ.pop(name, None)
    path = Path(os.environ[LOG])
    log = followed.Appended(path)
    atexit.register(closing)
    write(SHARED, f"{ROOT}{os.getpid()}")
    directory = path.with_name(f"{path.name}.children")
    directory.mkdir(exist_ok=True)
    children = str(directory)
    # The modules loaded before it, the shared run's: the harness's own (tools/armada/, the recorder's among
    # them) by their code (`followed.WHOLE`), as every key holds them (ci.py's `SHARED`), not by their bytes,
    # which a comment or a docstring moves (2026-11-30: followed.py's and lifetime.py's 26 edits in three
    # weeks keyed every row anew by their bytes, 13 of them no change of code); any other by its bytes.
    for name, module in list(sys.modules.items()):
        write(SHARED, followed.shadowing(name))
        if followed.checkout(file := getattr(module, "__file__", None) or "", root):
            own = file[len(root):]
            write(SHARED, own + (followed.CODE + followed.WHOLE if own.startswith(followed.HARNESS) else ""))
    importer = followed.imports(lambda item: write(owner(), item))
    sys.meta_path.insert(0, importer)
    sys.meta_path.append(followed.missed(lambda item: write(owner(), item), root))
    followed.opening(kept, root, owner)
    sys.monitoring.use_tool_id(TOOL, "dew-test-cache")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_START, started)
    sys.monitoring.set_events(TOOL, sys.monitoring.events.PY_START)
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_RETURN, taken)
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.CALL, taken)
    sys.monitoring.set_local_events(TOOL, importlib.import_module.__code__, sys.monitoring.events.PY_RETURN)
    sys.addaudithook(audited)
    run(followed_children)


def followed_children() -> None:
    """The children this process starts record themselves (followed.py), given the GPU share it was given."""
    os.environ |= {followed.CHILDREN: children, "DEW_EXECUTED_ROOT": root,
                   "DEW_EXECUTED_FOLLOWER": str(Path(followed.__file__).resolve()),
                   "DEW_EXECUTED_SHARE": os.environ.get(followed.FRACTION, ""), "DEW_EXECUTED_FILE": SHARED}
    followed.installed()


def run(installed=lambda: None) -> None:
    """The interpreter's site made, as `python` without -S makes it, `installed` called, and the module
    sys.argv names first run as `python -m` would, with the rest as its arguments. What multiprocessing
    spawns is started without -S too, which it passes on: its site was not made, nor its child recorded."""
    import site

    passed = vars(subprocess)[followed.PASSED_ON]
    setattr(subprocess, followed.PASSED_ON, lambda: [flag for flag in passed() if flag != "-S"])
    site.main()
    installed()
    module, *arguments = sys.argv[1:]
    sys.argv = [module, *arguments]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


# CPython 3.12 keeps its frames in chunks of 16 KiB and unmaps one as its first frame returns, so a call made
# where a chunk ends maps and unmaps memory each time: 5% of the suite's CPU (python/cpython#142183, fixed in
# 3.13 and 3.14 alone). A frame this large takes a chunk of 2 MiB, whose rest holds those of all it calls: a
# thousand, the most Python nests, of 1 KiB each.
run.__code__ = run.__code__.replace(co_stacksize=1 << 17)
