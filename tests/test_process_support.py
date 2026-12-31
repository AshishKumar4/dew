"""Worker reports and cleanup survive failed starts, failed exits and timeouts; a worker forked from a fork
server runs as a fresh interpreter does."""

import contextlib
import errno
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from xml.etree import ElementTree

import process_support
import pytest
from process_support import (
    REPO_ROOT,
    ProcessGroup,
    Stuck,
    an_interrupt_at,
    drained,
    interrupted_wait,
    output,
    run_pool,
    run_pools,
    running,
    start_process,
    terminate,
)


def test_a_run_fails_where_a_session_resource_it_dropped_fails_to_end(tmp_path):
    """Under the suite's own conftest, pytest's collections as a run ends still reach what a session's fixture
    held until then: a resource in a reference cycle whose finalizer raises fails the run that asks for such
    errors, its test having passed, whatever the suite froze before (`rare_collection`, row 21594)."""
    site, report, ended = (tmp_path / name for name in ("test_site.py", "report.xml", "ended"))
    site.write_text(
        "from pathlib import Path\n\n"
        "import pytest\n\n\n"
        "class Resource:\n"
        "    def __init__(self):\n"
        "        self.itself = self\n\n"
        "    def __del__(self):\n"
        f"        Path({str(ended)!r}).touch()\n"
        "        raise RuntimeError\n\n\n"
        "@pytest.fixture(scope='session')\n"
        "def resource():\n"
        "    yield Resource()\n\n\n"
        "def test_reads(resource):\n"
        "    pass\n")
    path = os.pathsep.join([str(REPO_ROOT / "tests"), os.environ.get("PYTHONPATH", "")])
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "conftest", "-p", "no:cacheprovider",
                           "-W", "error::pytest.PytestUnraisableExceptionWarning", f"--junitxml={report}",
                           str(site)], cwd=tmp_path, env={**os.environ, "PYTHONPATH": path})
    (case,) = ElementTree.parse(report).iter("testcase")
    assert case.get("name") == "test_reads" and not list(case)
    assert ended.exists() and done.returncode != 0


def test_finalizer_kills_descendants_after_the_session_leader_exits():
    code = (
        "import os, time\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    time.sleep(600)\n"
        "else:\n"
        "    print(pid, flush=True)\n"
    )
    with ProcessGroup() as pool:
        process = start_process([sys.executable, "-c", code], devices=1)
        pool.running.append(process)
        descendant = int(drained(process).line(0, timeout=60))
        process.wait(timeout=5)
        os.kill(descendant, 0)
    assert not running(descendant)


@pytest.mark.parametrize("forked", [False, True], ids=["owned", "forked"])
def test_a_worker_ends_with_its_owner_however_the_owner_dies(tmp_path, forked):
    """A worker in a session of its own, or forked by the fork server (a script's), and what it started, end
    when the harness that owns them dies, by SIGKILL from outside as by any signal that unwinds nothing: their
    ownership outlives no owner (a worker once outlived its killed owner 43 hours at 195% CPU on the VM;
    armada job 20261028061537-7e66486a). A forked worker's lifeline kills its group, and it dies with its
    fork server."""
    code = ("import os, time\npid = os.fork()\nif pid:\n    print(os.getpid(), pid, flush=True)\n"
            "time.sleep(600)\n")
    command = [str(script(tmp_path, "forks.py", code))] if forked else ["-c", code]
    owner = (
        "import sys, time\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
        "from process_support import drained, start_process\n"
        f"worker = start_process([sys.executable, *{command!r}], devices=1)\n"
        "print(drained(worker).line(0, timeout=300).strip(), worker.pid, flush=True)\n"
        "time.sleep(600)\n"
    )
    for signal_number in (signal.SIGKILL, signal.SIGTERM):
        harness = subprocess.Popen([sys.executable, "-c", owner], stdout=subprocess.PIPE, text=True,
                                   start_new_session=True)
        assert harness.stdout is not None
        *workers, leader = (int(pid) for pid in harness.stdout.readline().split())
        assert len(workers) == 2 and (workers[0] == leader or not forked)
        os.kill(harness.pid, signal_number)
        harness.wait(timeout=30)
        for worker in workers:
            assert gone_within(worker, 30), (signal_number, worker)


def test_a_worker_that_ends_by_itself_leaves_its_owner_nothing_running(tmp_path):
    """A worker that ends on its own, its owner reading its output and never stopping it (a rank that
    finishes), leaves no process of its ownership running beside the owner: its lifeline ends with it and
    kills nothing, as the group's id is then free for another process."""
    before = children()
    process = start_process([sys.executable, "-c", "print('done')"], devices=1)
    assert output(process, 60).strip() == "done"
    assert all(gone_within(pid, 30) for pid in children() - before), children() - before


def children() -> set[int]:
    """This process's live children, every thread's (/proc's children lists): a thread that ends between
    the listing of its process's threads and the read of its children's list has none."""
    found = set()
    for task in Path("/proc/self/task").iterdir():
        try:
            listed = (task / "children").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        found.update(map(int, listed.split()))
    return found


def gone_within(pid: int, seconds: float) -> bool:
    """Whether process `pid` has ended (gone, or a zombie no one reaps yet) within `seconds`: its pidfd is
    readable once it ends. A number that names a thread of another process by now (`pidfd_open`'s EINVAL)
    held a process that ended, its number taken again (a busy fleet node, row 15341's run)."""
    try:
        ended = os.pidfd_open(pid)
    except ProcessLookupError:
        return True
    except OSError as error:
        if error.errno == errno.EINVAL:
            return True
        raise
    try:
        return bool(select.select([ended], [], [], seconds)[0])
    finally:
        os.close(ended)


@pytest.mark.parametrize("case", ["failed", "slow", "jax_slow", "stalled"])
def test_a_pool_waits_on_each_rank_by_its_own_milestones_and_fails_at_its_first_failure(tmp_path, case):
    """A pool of two ranks, each waited on by its own milestones (`progress_of`, `Waited`): the first runs on
    while the second fails at once, and the pool fails as the second does (an AssertionError naming it, never
    `Stuck`), where a deadline of the first's own held the pool its whole timeout; the first works past the
    timeout marking milestones (directly or via `join_pool`'s JAX monitoring listeners), and the pool waits
    on it; or it stalls while the second keeps marking, and the pool is stuck within its timeout, its peer's
    work no reprieve (a graded run's pool, working on a loaded host, failed on its total time)."""
    def marking(out: Path, seconds: float) -> str:
        return (f"import pathlib, time\np = pathlib.Path({str(out)!r})\n"
                f"for _ in range({int(seconds * 2)}):\n    progress_of = p.with_name(p.name + '.progress')\n"
                "    progress_of.touch()\n    time.sleep(0.5)\np.write_text('{}')")

    def jax_marking(out: Path, steps: int) -> str:
        ready = out.with_name(out.name + ".ready")
        go = out.with_name(out.name + ".go")
        return (
            f"import pathlib, sys, time\nsys.path.insert(0, {str(REPO_ROOT / 'tests')!r})\n"
            "import jax, jax.numpy as jnp\nfrom process_support import join_pool, progress_of\n"
            "jax.devices()\n"
            f"out = pathlib.Path({str(out)!r})\njoin_pool(0, 1, '', out)\n"
            "assert not progress_of(out).exists()\n"
            f"pathlib.Path({str(ready)!r}).touch()\n"
            f"go = pathlib.Path({str(go)!r})\n"
            "while not go.exists():\n    time.sleep(0.02)\n"
            "assert not progress_of(out).exists()\n"
            f"for n in range({steps}):\n"
            "    jax.jit(lambda x, k=n: x + k)(jnp.ones((n + 1,))).block_until_ready()\n"
            "    time.sleep(1.1)\n"
            "assert progress_of(out).exists()\nout.write_text('{}')"
        )

    if case == "jax_slow":
        from process_support import ProcessGroup, pool_reports, progress_of

        outs = [tmp_path / "process0.json", tmp_path / "process1.json"]
        ready = outs[0].with_name(outs[0].name + ".ready")
        go = outs[0].with_name(outs[0].name + ".go")
        # Register both workers with ProcessGroup BEFORE waiting for readiness so any timeout or early
        # crash cleans up all children, warm JAX before signaling readiness, and release via `.go` only
        # after `Waited` is armed inside `pool_reports` (row 18001).
        with ProcessGroup() as group:
            group.running.append(start_process([sys.executable, "-c", jax_marking(outs[0], 4)], devices=1))
            group.running.append(start_process([sys.executable, "-c", marking(outs[1], 0)], devices=1))
            deadline = time.monotonic() + 60.0
            while not ready.exists():
                assert group.running[0].poll() is None, (
                    f"jax_slow worker exited early ({group.running[0].returncode})"
                )
                assert time.monotonic() < deadline, "jax_slow worker did not become ready within 60s"
                time.sleep(0.05)
            assert not progress_of(outs[0]).exists()
            armed_at = [0.0]

            def release() -> None:
                armed_at[0] = time.monotonic()
                go.touch()

            assert pool_reports(group.running, outs, timeout=3, on_armed=release) == [{}, {}]
            assert time.monotonic() - armed_at[0] > 3
        return

    def start(mode, out, *, processes, process_id, coordinator):
        sleeping = "import time; time.sleep(120)"
        codes = {"failed": (sleeping, "raise SystemExit(1)"), "slow": (marking(out, 6), marking(out, 0)),
                 "stalled": (sleeping, marking(out, 120))}[case]
        return start_process([sys.executable, "-c", codes[process_id]], devices=1)

    began = time.monotonic()
    if case == "slow":
        assert run_pool("none", tmp_path, 2, timeout=3, start=start) == [{}, {}]
        assert time.monotonic() - began > 3
        return
    with pytest.raises(Stuck if case == "stalled" else AssertionError):
        run_pool("none", tmp_path, 2, timeout=3 if case == "stalled" else 60, start=start)
    assert time.monotonic() - began < 30


QUEUED = """\
import sys, time
sys.path.insert(0, {tests!r})
from process_support import serve_mode, worker_parser
MODES = {{"stall": lambda args: time.sleep(120) or {{}}, "quick": lambda args: {{}}}}
serve_mode(MODES, worker_parser(MODES, None).parse_args())
"""
"""A shared pool's worker of two modes: one that stalls, marking no milestone, one that returns at once."""


def test_a_run_queued_on_a_shared_pool_behind_one_that_stalls_aborts_the_pool_once(tmp_path):
    """Two runs of one shape on one shared pool, in turn (`shared_runs`): the first stalls, and the pool is
    stuck within its timeout, aborted once, its one worker's exit once among the failure's (`Stuck.exits`),
    the run queued behind it never itself stalled (review of train 1763: both runs' deadlines read the one
    pool's ranks, which aborted it twice)."""
    worker = tmp_path / "queued_worker.py"
    worker.write_text(QUEUED.format(tests=str(REPO_ROOT / "tests")))
    flags = {"script": worker, "devices": 1}
    began = time.monotonic()
    with pytest.raises(Stuck) as stuck:
        run_pools(("stall", tmp_path / "first", 1, flags), ("quick", tmp_path / "second", 1, flags),
                  timeout=3)
    assert len(stuck.value.exits) == 1, stuck.value.exits
    assert time.monotonic() - began < 90


FORKED_REPORT = """\
import json, os, sys, time
import jax
print("to stderr", file=sys.stderr, flush=True)
json.dump({"argv": sys.argv, "orig_argv": sys.orig_argv, "name": __name__, "path": sys.path[0],
           "cwd": os.getcwd(), "zone": time.strftime("%z", time.localtime(0)), "parent": os.getppid(),
           "leads": os.getsid(0) == os.getpid(), "rank": os.environ.get("DEW_PROCESS_ID"),
           "devices": jax.device_count(), "x64": jax.config.jax_enable_x64, "dev": sys.flags.dev_mode,
           "hash": hash("dew")}, sys.stdout)
"""
"""A worker script's view of how it was started, printed as JSON."""


def report(process) -> dict:
    """The JSON a worker printed last, once it exited 0."""
    text = output(process, 300)
    assert process.returncode == 0, text
    return json.loads(text.splitlines()[-1])


def script(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_a_forked_worker_runs_its_script_as_a_fresh_interpreter_does(tmp_path):
    """A worker started on a Python script is forked from a fork server that imported what it imports
    (`forked`), and runs as the interpreter `python script args` starts would: its command line, the
    script's directory leading `sys.path`, `__main__`, the checkout as its directory, its own time zone
    and variables, its devices, a session of its own, stdout and stderr merged; its exit as Popen reads it
    (an exit status, an uncaught error's 1 with its traceback, -9 for SIGKILL). With an interpreter option
    before the script, it starts as a fresh interpreter, the option in effect."""
    worker = script(tmp_path, "worker.py", FORKED_REPORT)
    with ProcessGroup() as pool:
        pool.running.append(process := start_process([sys.executable, str(worker), "a", "b"], devices=2,
                                                     environment={"TZ": "ZZZ+11", "DEW_PROCESS_ID": "3"}))
        seen = report(process)
    assert seen["argv"] == [str(worker), "a", "b"] and seen["orig_argv"][1:] == seen["argv"]
    assert (seen["name"], seen["path"], seen["cwd"]) == ("__main__", str(tmp_path), str(REPO_ROOT))
    assert (seen["zone"], seen["rank"], seen["devices"], seen["leads"]) == ("-1100", "3", 2, True)
    assert seen["parent"] != os.getpid(), "the worker was not forked"
    assert "to stderr" in drained(process).text()
    for code, body in ((3, "raise SystemExit(3)"), (1, "raise ValueError('boom')"),
                       (-signal.SIGKILL, "import os, signal; os.kill(os.getpid(), signal.SIGKILL)")):
        ended = start_process([sys.executable, str(script(tmp_path, f"ends{code}.py", body))], devices=2)
        assert ended.wait(300) == code, output(ended, 60)
        if code == 1:
            assert "ValueError: boom" in output(ended, 60)
    fresh = report(start_process([sys.executable, "-X", "dev", str(worker)], devices=2))
    assert fresh["dev"] and fresh["parent"] == os.getpid()


def test_forked_workers_hold_their_own_environments_devices_and_hash_seeds(tmp_path):
    """Workers forked at once come from fork servers of their own, so each has a fresh interpreter's hash
    seed, as a pool's processes each have theirs; a worker whose environment sets what JAX reads as it
    imports (`JAX_ENABLE_X64`), or other devices (XLA_FLAGS), comes from a server of that environment, and
    holds what it set."""
    hold = tmp_path / "hold"
    held = script(tmp_path, "held.py", FORKED_REPORT.replace(
        "import jax\n", "import jax\nwhile not os.path.exists(sys.argv[1]):\n    time.sleep(0.05)\n"))
    with ProcessGroup() as pool:
        pool.running.extend(start_process([sys.executable, str(held), str(hold)], devices=4)
                            for _ in range(2))
        hold.touch()
        first, second = (report(process) for process in pool.running)
    assert first["parent"] != second["parent"] and first["hash"] != second["hash"], (first, second)
    worker = script(tmp_path, "worker.py", FORKED_REPORT)
    wide = report(start_process([sys.executable, str(worker)], devices=1,
                                environment={"JAX_ENABLE_X64": "1"}))
    narrow = report(start_process([sys.executable, str(worker)], devices=1))
    assert (wide["x64"], narrow["x64"], wide["devices"], first["devices"]) == (True, False, 1, 4)
    assert os.getpid() not in (wide["parent"], narrow["parent"]) and wide["parent"] != narrow["parent"]


def test_each_forked_worker_compiles_into_its_own_cache_directory_alone(tmp_path):
    """Two workers forked one after the other from one fork server, each naming its own compilation cache
    directory (as a cold yardstick gives each worker, `cold`), compile the same program: each misses in its
    own directory and writes the program there, reading nothing of the other's or of its server's, which
    imported JAX under neither."""
    compiles = script(tmp_path, "compiles.py", """\
import json, os, sys
import jax, jax.numpy as jnp
events = []
jax.monitoring.register_event_listener(lambda event, **_: events.append(event))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.jit(lambda x: x * 3 + 1)(jnp.ones(5)).block_until_ready()
json.dump({"cache": jax.config.jax_compilation_cache_dir, "parent": os.getppid(),
           "misses": events.count("/jax/compilation_cache/cache_misses"),
           "hits": events.count("/jax/compilation_cache/cache_hits")}, sys.stdout)
""")
    seen, written = [], []
    for name in ("first", "second"):
        directory = tmp_path / name
        directory.mkdir()
        seen.append(report(start_process([sys.executable, str(compiles)], devices=1,
                                         environment={"JAX_COMPILATION_CACHE_DIR": str(directory)})))
        written.append(sorted(path.name for path in directory.iterdir()))
    assert seen[0]["parent"] == seen[1]["parent"] != os.getpid(), seen
    for name, record, files in zip(("first", "second"), seen, written, strict=True):
        assert record["cache"] == str(tmp_path / name) and record["misses"] >= 1 and record["hits"] == 0, seen
        assert files, f"{name} wrote nothing to its own cache directory"
    assert sorted(path.name for path in (tmp_path / "first").iterdir()) == written[0]


def test_terminating_a_forked_worker_kills_what_it_started(tmp_path):
    """A forked worker leads a session of its own: ending it (`terminate`) kills the processes it started
    too, as for an owned one (`test_finalizer_kills_descendants_after_the_session_leader_exits`)."""
    forks = script(tmp_path, "forks.py", "import os, time\npid = os.fork()\n"
                                         "if pid == 0:\n    time.sleep(600)\n"
                                         "print(pid, flush=True)\ntime.sleep(600)\n")
    with ProcessGroup() as pool:
        pool.running.append(process := start_process([sys.executable, str(forks)], devices=1))
        descendant = int(drained(process).line(0, timeout=300))
        terminate([process])
    assert process.returncode == -signal.SIGKILL and gone_within(descendant, 30)


def _light() -> None:
    """A call that makes none."""


def _heavy(then=_light):
    """More calls than a sweep's profile runs through before it rests, on both sides of `then()`."""
    for _ in range(50):
        _light()
    made = then()
    for _ in range(50):
        _light()
    return made


def _missing() -> None:
    raise LookupError


@contextlib.contextmanager
def _entered():
    """Heavy as it opens and as it closes, on a failure of its block too."""
    _heavy()
    try:
        yield
    finally:
        _heavy()


def _each():
    """Heavy before each value it yields."""
    for value in range(2):
        _heavy()
        yield value


def _swept_within() -> None:
    """The other swept function, which a heavy call of the first makes."""
    _light()
    _heavy()
    for _ in range(2):
        _light()


def _swept(profiled: list[bool]) -> None:
    """Calls that end in each way a call can, each making many of its own, `profiled` noting whether a
    profile ran deep in one."""
    _heavy(lambda: profiled.append(sys.getprofile() is not None))
    _heavy(_swept_within)
    with contextlib.suppress(LookupError):
        _heavy(_missing)
    with contextlib.suppress(LookupError), _entered():
        _missing()
    for _ in _each():
        _light()
    sorted((2, 1), key=lambda value: _heavy(lambda: value))
    _light()


def test_an_interrupt_sweep_lands_alike_however_soon_its_profile_rests(monkeypatch):
    """A sweep whose profile rests within a call that makes many (`an_interrupt_at`) lands at the points one
    that never rests does, each interrupt raised through the same lines: past a call that returned, raised or
    yielded, between a builtin's two calls back, as a block opens and closes, and in a swept function a heavy
    call makes. A rest no end of its call woke would leave the points past it unswept and the sweep green."""
    def landings(rested_after: int) -> tuple[list, set[bool]]:
        monkeypatch.setattr(process_support, "RESTED_AFTER", rested_after)
        landed, profiled = [], []
        while True:
            landing = len(landed)
            with an_interrupt_at(landing, _swept, _swept_within) as calls:
                try:
                    _swept(profiled)
                except KeyboardInterrupt as interrupt:
                    landed.append([(frame.name, frame.lineno)
                                   for frame in traceback.extract_tb(interrupt.__traceback__)])
            if calls[0] <= landing:
                return landed, set(profiled)

    rests, rested = landings(5)
    whole, never = landings(sys.maxsize)
    assert (rested, never) == ({False}, {True})
    assert rests == whole and len(whole) > 20


def test_a_wait_that_holds_its_interrupt_fails_wherever_one_lands_before_it_blocks(monkeypatch):
    """`interrupted_wait` over a main thread's wait on a condition (`condition_waited`): one that lets
    interrupts in passes wherever one lands, and one that holds them through its poll fails at each landing
    before it blocks, as its condition is given back among them, and at none after (rows 21517, 21522: what
    it waited for was let go where the interrupt was not yet counted, and it passed)."""
    from dew._interrupts import Letting, interrupts_held, interrupts_let
    from dew._waits import SignalWake, condition_told, condition_waited

    monkeypatch.setattr(process_support, "SEEN_WITHIN", 1.0)

    def holding[T](work: Callable[[], T]) -> T:
        return work()

    def waiting(let: Letting, release: threading.Event) -> tuple[threading.Condition, Callable[[], None]]:
        """A condition, told once `release` is set, and the wait on it for that, its interrupts let in by
        `let`."""
        condition = threading.Condition(threading.Lock())

        def arrived() -> None:
            release.wait()
            with condition:
                condition_told(condition)

        def waited() -> None:
            with interrupts_held(), condition:
                condition_waited(condition, release.is_set, let=let)

        threading.Thread(target=arrived, daemon=True).start()
        return condition, waited

    def outcome(landing: int, let: Letting) -> str:
        release = threading.Event()
        condition, waited = waiting(let, release)
        try:
            ended = interrupted_wait(landing, (SignalWake.wait,), release, lambda on: on is condition, waited)
        except AssertionError:
            return "failed"
        return "interrupted" if ended else "whole"

    def outcomes(let: Letting) -> list[str]:
        found: list[str] = []
        while found[-1:] != ["whole"]:
            found.append(outcome(len(found), let))
        return found

    # The events the wait runs before it polls, counted as it calls its poll.
    before: list[int] = []
    release = threading.Event()

    def counting[T](work: Callable[[], T]) -> T:
        before.append(calls[0])
        release.set()
        return work()

    _, waited = waiting(counting, release)
    with an_interrupt_at(sys.maxsize, SignalWake.wait) as calls:
        waited()

    held, let_in = outcomes(holding), outcomes(interrupts_let)
    assert held[:before[0]] == ["failed"] * before[0] and before[0] > 2
    assert "failed" not in held[before[0]:] and len(held) > before[0] + 1
    assert set(let_in[:-1]) == {"interrupted"} and len(let_in) == len(held)
