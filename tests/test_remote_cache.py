"""The shared layer under JAX's compilation cache (tests/remote_cache.py), each test file's
programs one bundle, against a stand-in for the dew-xla-cache Worker and against no Worker at all.
JAX's cache directory is the boundary: a program JAX compiles is a `<key>-cache` file there, which
`compiled` writes as JAX does where a test needs no real compilation."""

import http.client
import http.server
import json
import logging
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import remote_cache


def compiled(directory: Path, key: str, value: bytes = b"executable") -> None:
    """Program `key` in JAX's cache `directory`, as JAX writes one."""
    (directory / f"{key}{remote_cache.SUFFIX}").write_bytes(value)


def loaded(directory: Path, *keys: str) -> None:
    """Programs `keys` loaded from JAX's cache `directory`, as JAX reads a program it finds there."""
    for key in keys:
        (directory / f"{key}{remote_cache.SUFFIX}").read_bytes()


def programs(directory: Path) -> dict[str, bytes]:
    return {path.name.removesuffix(remote_cache.SUFFIX): path.read_bytes()
            for path in directory.glob(f"*{remote_cache.SUFFIX}")}


def test_a_bundle_is_its_host_class_s_alone_on_every_backend():
    """A bundle is its host class's (`remote_cache.HOST.cpu_class`) whatever the backend: XLA:CPU
    compiles for the host that compiles, and a GPU lane's programs hold CPU executables too (its
    host-side computations), so a program from another class need not link here ("Failed to
    materialize symbols"), after which the process compiles nothing more. On the CPU, whose device kind
    is "cpu" on every host, and on a GPU lane's backend alike."""
    import os
    import subprocess
    import sys

    script = """
import remote_cache
for named in ("AuthenticAMD-25-17", "AuthenticAMD-25-1"):
    remote_cache.HOST.cpu_class = lambda named=named: named
    print(remote_cache.prefix())
"""
    path = os.pathsep.join([os.path.dirname(__file__), os.environ.get("PYTHONPATH", "")])
    for platforms in ({"JAX_PLATFORMS": "cpu"}, {}):
        env = {**os.environ, "PYTHONPATH": path, **platforms}
        done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True,
                              timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        zen4, zen3 = done.stdout.split()
        assert zen4.endswith("/AuthenticAMD-25-17") and zen3.endswith("/AuthenticAMD-25-1"), (platforms, zen4)


def test_a_worker_keeps_the_cache_it_shares_unless_the_shared_cache_is_on(tmp_path):
    """Each xdist worker writes a cache directory of its own only where the shared cache keeps bundles of its
    writes (DEW_XLA_CACHE_URL and DEW_XLA_CACHE_TOKEN both set); a URL alone, which installs no shared cache,
    leaves the workers one cache, so a program one compiled the others read (2026-11-02: a lane's probes
    inherited the repository's URL with no token, and each of 16 workers compiled what another had, 33 s a
    case against 4)."""
    import os
    import subprocess
    import sys

    site = tmp_path / "test_site.py"
    seen = tmp_path / "seen.txt"
    said = f"    open({str(seen)!r}, 'a').write(jax.config.jax_compilation_cache_dir + '\\n')\n"
    site.write_text(f"import jax\n\n\ndef test_one():\n{said}\n\ndef test_two():\n{said}")
    tests = Path(__file__).resolve().parent
    paths = os.pathsep.join([str(tests), os.environ.get("PYTHONPATH", "")])
    environment = {**os.environ, "PYTHONPATH": paths,
                   "JAX_PLATFORMS": "cpu", "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "cache"),
                   "JAX_ENABLE_COMPILATION_CACHE": "true", "DEW_XLA_CACHE_URL": "https://cache.invalid"}
    for name in ("DEW_TEST_NO_CACHE", "DEW_XLA_CACHE_TOKEN"):
        environment.pop(name, None)
    command = [sys.executable, "-m", "pytest", "-q", "-p", "conftest", "-p", "no:cacheprovider", "-n", "2"]
    done = subprocess.run([*command, str(site)], cwd=tmp_path, env=environment, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert set(seen.read_text().split()) == {str(tmp_path / "cache")}, seen.read_text()


def test_a_collection_that_runs_no_test_fetches_no_bundle(cache_worker, tmp_path):
    """Collection and a pooled judge never read or rewrite a draw bundle. A map of the same file does,
    and its records still let the judge distinguish a passing site from a failing one."""
    import os
    import subprocess
    import sys
    import xml.etree.ElementTree as ET

    from check1_wire import DRAWS, POOL, RECORDS

    url, _, seen = cache_worker
    site = tmp_path / "test_site.py"
    site.write_text('''import pytest
from map_judge import sharded

@pytest.mark.parametrize("extra", [0, 1])
def test_total(extra):
    pieces = sharded("sum", lambda start, stop: sum(range(start, stop)) + extra, units=3)
    if pieces is not None:
        assert sum(pieces) == 3
''')
    tests = Path(__file__).resolve().parent
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tests), os.environ.get("PYTHONPATH", "")]),
           "DEW_XLA_CACHE_URL": url, "DEW_XLA_CACHE_TOKEN": "token", "JAX_PLATFORMS": "cpu",
           "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "cache"), "JAX_ENABLE_COMPILATION_CACHE": "true"}
    for word in ("DEW_TEST_NO_CACHE", DRAWS, POOL, RECORDS):
        env.pop(word, None)
    pool = str(tmp_path / "records")
    junit = tmp_path / "judgement.xml"

    def fetched(*options: str, exit_code=0, **role: str) -> list[str]:
        seen.clear()
        command = [sys.executable, "-m", "pytest", "-q", "-p", "conftest", "-p", "no:cacheprovider", *options]
        done = subprocess.run([*command, str(site)], cwd=tmp_path, env={**env, **role}, capture_output=True,
                              text=True, timeout=300)
        assert done.returncode == exit_code, done.stdout[-2000:] + done.stderr[-2000:]
        return [path for path in seen if "/bundles/" in path]

    assert fetched("--collect-only") == []
    assert fetched(**{DRAWS: "0:3", RECORDS: pool})
    assert not fetched(f"--junitxml={junit}", exit_code=1, **{POOL: pool})
    cases = {case.get("name"): case.find("failure") is None for case in ET.parse(junit).iter("testcase")}
    assert cases == {"test_total[0]": True, "test_total[1]": False}


def test_an_unreachable_remote_only_slows_a_task_by_its_first_failed_requests(monkeypatch, tmp_path):
    """No Worker at the URL: each file's bundle fails to arrive or leave until
    `FAILURES` requests have, the remote is then left alone, every program stays
    in the local cache, and no call raises or asks the URL again."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # Each request the cache's sender makes of the URL (r2's, over http.client): its connection's attempt.
    opened = []
    connect = http.client.HTTPConnection.connect
    monkeypatch.setattr(http.client.HTTPConnection, "connect",
                        lambda self, *args, **kwargs: opened.append(args) or connect(self, *args, **kwargs))
    cache = remote_cache.RemoteCache(tmp_path, f"http://127.0.0.1:{port}", "token", "jax/cpu")
    began = time.monotonic()
    for index in range(10):
        cache.opened(f"tests/test_{index}.py")
        compiled(tmp_path, f"jit_step-{index}")
        cache.closed(f"tests/test_{index}.py")
    cache.drain()
    assert time.monotonic() - began < 10
    # An upload already under way as the remote was given up may be one request more.
    assert not cache.available and remote_cache.FAILURES <= len(opened) <= remote_cache.FAILURES + 1
    assert set(programs(tmp_path)) == {f"jit_step-{index}" for index in range(10)}


def test_a_cache_directory_that_cannot_be_written_only_slows_a_task(cache_worker, tmp_path):
    """A bundle that cannot be written into the local cache (here the cache's path is a file) is a
    miss counted against the remote, as a request that fails is: it raises nothing."""
    url, stored, _ = cache_worker
    blocked = tmp_path / "file"
    blocked.write_text("")
    cache = remote_cache.RemoteCache(blocked, url, "token", "jax/cpu")
    for index in range(remote_cache.FAILURES):
        stored[f"/jax/cpu/bundles/tests/test_{index}.py"] = remote_cache.packed([(f"jit_{index}-1", b"x")])
        cache.opened(f"tests/test_{index}.py")
    assert not cache.available and cache.programs_fetched == 0


def test_a_files_programs_reach_the_next_process_in_one_bundle(cache_worker, tmp_path):
    """With jax as Dew pins it: `install` keeps JAX's own cache directory, a
    file's compilations reach the Worker as one bundle under the version and
    device prefix, and a process with an empty local cache reads them back
    instead of compiling, its programs all held, so it writes nothing back,
    under another release of jax with the same jaxlib too (a post-release of
    Dew's patch stack). A program the bundle lacked is written back with the
    rest."""
    import os
    import subprocess
    import sys

    url, stored, _ = cache_worker
    script = """
import sys
import jax
if sys.argv[4] == "bumped":
    jax.__version__ += ".post999"
import remote_cache
from dew._cache import enable_compilation_cache
from dew.telemetry.instrumentation import compilation_cache_counts, count_compilation_cache
enable_compilation_cache(sys.argv[1])
remote = remote_cache.install(sys.argv[2], "token")
assert remote is not None
count_compilation_cache()
remote.opened("tests/test_step.py")
print(float(jax.jit(lambda x: (x * 3.0).sum())(jax.numpy.arange(4.0))))
if sys.argv[3] == "more":
    jax.jit(lambda x: x - 1.0)(1.0)
remote.drain()
counts = compilation_cache_counts()
print(remote.programs_fetched, remote.uploaded, int(counts.get("train/cache_misses", 0)))
"""
    path = os.pathsep.join([os.path.dirname(__file__), os.environ.get("PYTHONPATH", "")])
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": path}

    def run(local, more="-", release="pinned"):
        done = subprocess.run([sys.executable, "-c", script, str(tmp_path / local), url, more, release],
                              env=env, capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        return done.stdout.split()

    value, fetched, uploaded, compiled = run("first")
    assert (value, fetched, uploaded) == ("18.0", "0", "1") and int(compiled) >= 1
    [key] = stored
    assert key.startswith(f"/{remote_cache.FORMAT}/jaxlib{__import__('jaxlib').__version__}/")
    assert key.endswith(f"/cpu/{remote_cache.HOST.cpu_class()}/bundles/tests/test_step.py")
    programs = len(list(remote_cache.unpacked(stored[key])[0]))
    assert programs >= 1
    # Read back, nothing compiles: JAX's persistent cache misses nothing.
    assert run("second") == ["18.0", str(programs), "0", "0"]
    assert run("bumped", release="bumped") == ["18.0", str(programs), "0", "0"]
    assert run("third", "more") == ["18.0", str(programs), "1", "1"]
    assert len(list(remote_cache.unpacked(stored[key])[0])) > programs


def test_a_slow_remote_never_holds_a_process_exit(tmp_path):
    """A bundle queued behind a remote that takes a minute a write does not
    keep the process from exiting: it uploads on a daemon thread, and only the
    drain at the end of pytest's session waits for it, up to its bound."""
    import os
    import subprocess
    import sys

    class Slow(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_PUT(self):
            time.sleep(60)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    script = f"""
import pathlib
import sys
import remote_cache
remote_cache.TIMEOUT_SECONDS = 2
directory = pathlib.Path(sys.argv[1])
url = "http://127.0.0.1:{server.server_address[1]}"
remote = remote_cache.RemoteCache(directory, url, "token", "jax/cpu")
for index in range(20):
    remote.opened(f"tests/test_{{index}}.py")
    (directory / f"jit_step-{{index}}-cache").write_bytes(b"executable")
    remote.closed(f"tests/test_{{index}}.py")
"""
    path = os.pathsep.join([os.path.dirname(__file__), os.environ.get("PYTHONPATH", "")])
    began = time.monotonic()
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": path}, timeout=120)
    server.shutdown()
    assert done.returncode == 0, done.stderr[-2000:]
    assert time.monotonic() - began < 30


class Counted(http.server.BaseHTTPRequestHandler):
    """A remote that fails every request at once, but answers a GET of a `slow` file's bundle once
    `released` is set; it counts the requests that reach it."""

    requests: ClassVar[list[str]] = []
    released: ClassVar[threading.Event] = threading.Event()

    def log_message(self, *args):
        pass

    def answer(self):
        Counted.requests.append(f"{self.command} {self.path}")
        if self.command == "PUT":
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.command == "GET" and "/slow" in self.path:
            Counted.released.wait(60)
            body = remote_cache.packed([("jit_slow-1", b"slow")])
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(500)
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_GET = do_PUT = answer


def counted() -> tuple[http.server.ThreadingHTTPServer, str]:
    Counted.requests = []
    Counted.released = threading.Event()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Counted)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class Refusing(http.server.BaseHTTPRequestHandler):
    """A remote that has no bundle and refuses every upload; it counts the uploads that reach it."""

    uploads: ClassVar[list[str]] = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_PUT(self):
        Refusing.uploads.append(self.path)
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(500)
        self.send_header("Content-Length", "0")
        self.end_headers()


def test_a_remote_given_up_sends_none_of_the_uploads_still_queued(tmp_path):
    """Twenty files' bundles queued behind a remote that refuses each: once
    `FAILURES` uploads have failed, the bundles still queued are dropped unsent,
    and each file's programs stay in the local cache."""
    Refusing.uploads = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Refusing)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/cpu")
    for index in range(20):
        cache.opened(f"tests/test_{index}.py")
        compiled(tmp_path, f"jit_step-{index}")
        cache.closed(f"tests/test_{index}.py")
    cache.drain()
    server.shutdown()
    assert not cache.available
    assert remote_cache.FAILURES <= len(Refusing.uploads) <= remote_cache.FAILURES + 1
    assert set(programs(tmp_path)) == {f"jit_step-{index}" for index in range(20)}


def test_a_remote_given_up_still_counts_the_programs_each_test_compiles(tmp_path):
    """The remote given up (nothing listens where it was), the local watch still tells what a test compiled
    (`mark`, `compiled_since`), so a test that ran cold while the Worker was unreachable is timed cold,
    bundle by bundle (row 7939's review)."""
    cache = remote_cache.RemoteCache(tmp_path, "http://127.0.0.1:1", "token", "jax/cpu")
    for index in range(remote_cache.FAILURES):
        cache.opened(f"tests/test_{index}.py")
    assert not cache.available
    cache.opened("tests/test_after.py")
    mark = cache.mark()
    compiled(tmp_path, "jit_after-1")
    assert cache.compiled_since(mark) == 1
    mark = cache.mark()
    assert cache.compiled_since(mark) == 0
    cache.opened("tests/test_next.py")
    assert cache.compiled_since(mark) is None  # the bundle moved on


def test_an_answer_that_arrives_after_the_remote_was_given_up_does_not_take_it_back(tmp_path):
    """A bundle's fetch under way while other requests fail the remote: its
    programs are kept, but the remote stays given up, and no request reaches it
    after."""
    server, url = counted()
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/cpu")
    slow = threading.Thread(target=cache.opened, args=("tests/slow.py",))
    slow.start()
    try:
        while not Counted.requests:
            time.sleep(0.01)
        for index in range(remote_cache.FAILURES):
            cache.opened(f"tests/fail_{index}.py")
        assert not cache.available
    finally:
        # The slow answer arrives only once the remote was given up.
        Counted.released.set()
    slow.join()
    sent = len(Counted.requests)
    cache.opened("tests/late.py")
    compiled(tmp_path, "jit_late-1")
    cache.closed("tests/late.py")
    cache.drain()
    server.shutdown()
    assert programs(tmp_path)["jit_slow-1"] == b"slow" and not cache.available
    assert len(Counted.requests) == sent


def test_a_bundle_holds_every_program_its_files_tests_compiled_however_they_ran(cache_worker, tmp_path):
    """A file whose tests ran apart, another file's between them, writes back every program its tests
    compiled, not the last run's alone, and a program compiled as a file is collected joins its bundle;
    a split file's groups each keep a bundle of their own, which no other group's replaces; and a
    bundle the Worker answers cut short, past its bound or with a key that is no file name is a miss
    that puts nothing in the local cache."""
    url, stored, _ = cache_worker
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/cpu")
    cache.opened("tests/a.py")
    compiled(tmp_path, "jit_collected-1")
    cache.opened("tests/b.py")
    for file, program in (("tests/a.py", "first"), ("tests/b.py", "other"), ("tests/a.py", "second")):
        cache.opened(file)
        compiled(tmp_path, f"jit_{program}-1")
        cache.closed(file)
    cache.drain()
    [key] = [key for key in stored if key.endswith("/bundles/tests/a.py")]
    assert dict(remote_cache.unpacked(stored[key])[0]) == dict.fromkeys(
        ("jit_collected-1", "jit_first-1", "jit_second-1"), b"executable")
    for group in ("1/2", "2/2"):
        cache.opened(remote_cache.bundle("tests/split.py::test_x", group, None))
        compiled(tmp_path, f"jit_{group[0]}-1")
        cache.closed(remote_cache.bundle("tests/split.py::test_x", group, None))
    cache.drain()
    assert [len(remote_cache.unpacked(stored[f"/jax/cpu/bundles/tests/split.py/{group}-of-2"])[0])
            for group in "12"] == [1, 1]
    whole = remote_cache.packed([("jit_cut-1", b"cut"), ("jit_cut-2", b"cut")])
    for name, body in (("cut", whole[:-3]), ("header", whole + b"\0\0"),
                       ("escape", remote_cache.packed([("../jit_escape-1", b"x")]))):
        stored[f"/jax/cpu/bundles/tests/{name}.py"] = body
        fresh = remote_cache.RemoteCache(tmp_path / name, url, "token", "jax/cpu")
        fresh.opened(f"tests/{name}.py")
        assert programs(tmp_path / name) == {} and fresh.programs_fetched == 0 and fresh.failures == 1
    assert not (tmp_path / "jit_escape-1-cache").exists()


def test_a_bundles_program_whose_bytes_changed_within_its_frame_is_dropped_and_said(caplog):
    """A program whose value is not the bytes it was written with, its frame whole (its lengths and key
    sound), is dropped and a warning logged, so its file compiles it again, the bundle's other programs
    read as they are (row 9797: XLA loads such bytes as they are, and a train's run aborted reading back a
    cached program's result)."""
    bundle = bytearray(remote_cache.packed([("jit_a-1", b"program a"), ("jit_b-1", b"program b")]))
    bundle[-1] ^= 1
    with caplog.at_level(logging.WARNING, logger=remote_cache.logger.name):
        assert remote_cache.unpacked(bytes(bundle)) == ([("jit_a-1", b"program a")], 1)
    assert [record.levelname for record in caplog.records if record.name == remote_cache.logger.name] == [
        "WARNING"]


def run_child(script: str, *arguments: str) -> list[str]:
    """`script` run in a fresh Python with the tests' directory on its path and JAX on the CPU: its
    printed words."""
    import os
    import subprocess
    import sys

    path = os.pathsep.join([os.path.dirname(__file__), os.environ.get("PYTHONPATH", "")])
    done = subprocess.run([sys.executable, "-c", script, *arguments], capture_output=True, text=True,
                          env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": path}, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout.split()


def test_a_recut_group_restores_what_its_overlapping_groups_held(cache_worker, tmp_path):
    """A split file's group whose cut changed (CI's target moved, the record's durations moved) has no bundle
    of its own yet: it seeds the programs of the old cut's groups whose share of the file overlaps its own,
    never another's, and writes its own bundle under its own cut once its tests ran (debugger's measure: 565
    of 1,182 recut groups restored nothing after the 240 to 120 s target)."""
    url, stored, _ = cache_worker
    # The old cut's groups, each in a task of its own.
    for group, program in (("1/2", "jit_front-1"), ("2/2", "jit_back-1")):
        old = tmp_path / f"old-{group[0]}"
        old.mkdir()
        cache = remote_cache.RemoteCache(old, url, "token", "jax/cpu")
        cache.opened(remote_cache.bundle("tests/split.py::test_x", group, None))
        compiled(old, program)
        cache.closed(remote_cache.bundle("tests/split.py::test_x", group, None))
        cache.drain()
    new = tmp_path / "new"
    new.mkdir()
    recut = remote_cache.RemoteCache(new, url, "token", "jax/cpu")
    group = remote_cache.bundle("tests/split.py::test_x", "1/3", None)
    recut.opened(group)
    assert set(programs(new)) == {"jit_front-1"}
    loaded(new, "jit_front-1")
    recut.closed(group)
    recut.drain()
    assert [key for key, _ in remote_cache.unpacked(stored["/jax/cpu/bundles/tests/split.py/1-of-3"])[0]] == [
        "jit_front-1"]


def test_jaxs_own_cache_reset_works_under_the_shared_cache(cache_worker, tmp_path):
    """JAX's public `reset_cache` (jax.experimental.compilation_cache), which a run calls to point the
    cache elsewhere, works with the shared cache installed, and the program compiled before it is
    read back from the local cache after it."""
    url, _, _ = cache_worker
    script = """
import sys
import jax
from jax.experimental.compilation_cache import compilation_cache
import remote_cache
from dew._cache import enable_compilation_cache
from dew.telemetry.instrumentation import compilation_cache_counts, count_compilation_cache
enable_compilation_cache(sys.argv[1])
remote = remote_cache.install(sys.argv[2], "token")
remote.opened("tests/test_reset.py")
step = lambda x: (x * 3.0).sum()
jax.jit(step)(jax.numpy.arange(4.0))
compilation_cache.reset_cache()
jax.clear_caches()
count_compilation_cache()
value = float(jax.jit(step)(jax.numpy.arange(4.0)))
print(value, int(compilation_cache_counts().get("train/cache_misses", 0)))
"""
    assert run_child(script, str(tmp_path / "cache"), url) == ["18.0", "0"]


def test_a_bundle_keeps_what_its_run_loaded_or_compiled_and_drops_the_chunks_it_no_longer_fills(
        cache_worker, tmp_path, monkeypatch):
    """A file's next run that loads one of its bundle's programs and leaves the other unused writes back the
    one it loaded, and deletes the chunk it no longer fills, so the next fetch reads that one alone: a bundle
    that kept every program it ever fetched only grew to its cap (train 796, 2026-11-13: a four-test group
    fetched 6,283 programs, 3.1 GB, and two such groups filled their container's disk). A run that used none
    of them and compiled nothing leaves the bundle as it is."""
    url, stored, _ = cache_worker
    past_the_bound(cache_worker, tmp_path, monkeypatch, "tests/shrinks.py").drain()
    bundle, rest = "/jax/cpu/bundles/tests/shrinks.py", "/jax/cpu/bundles/tests/shrinks.py/=1"
    assert rest in stored
    idle = remote_cache.RemoteCache(tmp_path / "idle", url, "token", "jax/cpu")
    idle.opened("tests/shrinks.py")
    idle.drain()
    assert rest in stored
    after = remote_cache.RemoteCache(tmp_path / "next", url, "token", "jax/cpu")
    after.opened("tests/shrinks.py")
    loaded(tmp_path / "next", "jit_a-1")
    after.drain()
    assert [key for key, _ in remote_cache.unpacked(stored[bundle])[0]] == ["jit_a-1"] and rest not in stored
    again = remote_cache.RemoteCache(tmp_path / "again", url, "token", "jax/cpu")
    again.opened("tests/shrinks.py")
    assert programs(tmp_path / "again") == {"jit_a-1": b"a" * 600}


def closed_and_kept(cache, stored: dict, file: str) -> set[str]:
    """The programs `file`'s bundle keeps once `cache` closed it and sent what it holds."""
    cache.closed(file)
    cache.drain()
    return {key for key, _ in remote_cache.unpacked(stored[f"/jax/cpu/bundles/{file}"])[0]}


def test_a_run_of_part_of_a_files_tests_keeps_its_bundle_whole_and_writes_nothing_it_did_not_compile(
        cache_worker, tmp_path):
    """A run that loads under half of what its file's bundle holds (a part of the file's tests: a test node's
    row, a `-k`) keeps the bundle whole and, compiling nothing, writes nothing: pruned to its part, the next
    part's run compiled the rest again and rewrote it, each part's in turn (2026-11-24: one bundle written
    7,459 times in a day). One that compiles a program keeps every fetched one beside it; one that loaded none
    and compiled as many as the bundle held found it stale, and prunes it."""
    url, stored, _ = cache_worker
    bundle = "/jax/cpu/bundles/tests/part.py"
    stored[bundle] = remote_cache.packed([(f"jit_{name}-1", name.encode()) for name in "abcd"])
    part = remote_cache.RemoteCache(tmp_path / "part", url, "token", "jax/cpu")
    part.opened("tests/part.py")
    loaded(tmp_path / "part", "jit_a-1")
    held = stored[bundle]
    part.closed("tests/part.py")
    part.drain()
    assert stored[bundle] is held  # never written: a write replaces the stored body with its own
    grown = remote_cache.RemoteCache(tmp_path / "grown", url, "token", "jax/cpu")
    grown.opened("tests/part.py")
    loaded(tmp_path / "grown", "jit_b-1")
    compiled(tmp_path / "grown", "jit_e-1")
    grown.closed("tests/part.py")
    grown.drain()
    kept = {key for key, _ in remote_cache.unpacked(stored[bundle])[0]}
    assert kept == {f"jit_{name}-1" for name in "abcde"}
    stale = remote_cache.RemoteCache(tmp_path / "stale", url, "token", "jax/cpu")
    stale.opened("tests/part.py")
    for name in "vwxyz":
        compiled(tmp_path / "stale", f"jit_{name}-2")
    stale.closed("tests/part.py")
    stale.drain()
    kept = {key for key, _ in remote_cache.unpacked(stored[bundle])[0]}
    assert kept == {f"jit_{name}-2" for name in "vwxyz"}


def test_a_kept_bundle_full_makes_room_for_what_its_part_compiled_and_never_for_an_unsendable_program(
        cache_worker, tmp_path, monkeypatch):
    """A part's run whose kept bundle leaves no room for a program it compiled drops what it did not load to
    make room for it; a program too large for any chunk drops nothing; a program evicted between its layout
    and its read sends and holds nothing, the next close sending it; and a run that loaded none and
    compiled none writes nothing, whatever it fetched."""
    url, stored, _ = cache_worker
    value = b"v" * 60
    monkeypatch.setattr(remote_cache, "CHUNKS", 1)
    each_cost = remote_cache.HEADER.size + len("jit_a-1") + len(value)
    monkeypatch.setattr(remote_cache, "MAX_BYTES", 4 * each_cost)
    bundle = "/jax/cpu/bundles/tests/full.py"

    def ran(name: str, load: str, compile_: tuple[str, bytes] | None) -> set[str]:
        stored[bundle] = remote_cache.packed([(f"jit_{each}-1", value) for each in "abcd"])
        cache = remote_cache.RemoteCache(tmp_path / name, url, "token", "jax/cpu")
        cache.opened("tests/full.py")
        if load:
            loaded(tmp_path / name, load)
        if compile_:
            compiled(tmp_path / name, *compile_)
        cache.closed("tests/full.py")
        cache.drain()
        return {key for key, _ in remote_cache.unpacked(stored[bundle])[0]}

    assert ran("room", "jit_a-1", ("jit_e-1", value)) == {"jit_a-1", "jit_e-1"}
    whole = {f"jit_{each}-1" for each in "abcd"}
    assert ran("huge", "jit_a-1", ("jit_x-1", b"x" * remote_cache.MAX_BYTES)) == whole
    held = stored[bundle]
    # A program gone between its layout and its read: nothing sent, nothing held, so the next close sends.
    evicted = remote_cache.RemoteCache(tmp_path / "evicted", url, "token", "jax/cpu")
    evicted.opened("tests/full.py")
    compiled(tmp_path / "evicted", "jit_f-1", value)
    program, read = tmp_path / "evicted" / f"jit_f-1{remote_cache.SUFFIX}", Path.read_bytes

    def evicting(path: Path) -> bytes:
        if path == program:
            path.unlink()  # JAX's cache evicts it after the bundle's layout listed it
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", evicting)
    evicted.closed("tests/full.py")
    assert evicted.failures == 1 and stored[bundle] is held
    monkeypatch.undo()
    monkeypatch.setattr(remote_cache, "CHUNKS", 1)
    monkeypatch.setattr(remote_cache, "MAX_BYTES", 4 * each_cost)
    compiled(tmp_path / "evicted", "jit_f-1", value)
    evicted.closed("tests/full.py")
    evicted.drain()
    assert "jit_f-1" in {key for key, _ in remote_cache.unpacked(stored[bundle])[0]}
    held = stored[bundle]
    idle = remote_cache.RemoteCache(tmp_path / "idle", url, "token", "jax/cpu")
    idle.opened("tests/full.py")
    idle.closed("tests/full.py")
    idle.drain()
    assert stored[bundle] is held


def test_a_bundle_that_runs_again_after_another_keeps_what_it_loaded_in_each_stint(cache_worker, tmp_path):
    """A file's bundle closed, another's run, then the first's again (A, B, A): a fetched program the first
    loads only in its second stint stays in its bundle with the one it loaded in its first (review,
    2026-11-13: a closed bundle ignored its later loads, and the next run compiled a program this one used).
    """
    url, stored, _ = cache_worker
    stored["/jax/cpu/bundles/tests/a.py"] = remote_cache.packed([("jit_x-1", b"x"), ("jit_y-1", b"y")])
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/cpu")
    cache.opened("tests/a.py")
    loaded(tmp_path, "jit_x-1")
    cache.closed("tests/a.py")
    cache.opened("tests/b.py")
    compiled(tmp_path, "jit_b-1")
    cache.closed("tests/b.py")
    cache.opened("tests/a.py")
    loaded(tmp_path, "jit_y-1")
    assert closed_and_kept(cache, stored, "tests/a.py") == {"jit_x-1", "jit_y-1"}


def test_a_later_process_of_one_rows_task_keeps_its_bundles_earlier_programs(
        cache_worker, tmp_path, monkeypatch):
    """A later process of one row's task (tools/armada/recycle.py's `CONTINUES`), whose tests an earlier
    process ran and set aside, keeps in its bundle every program it fetched, the earlier process's among them,
    beside those it compiled: written back as a separate run's would be, it would hold its own alone, and the
    row's next run compile the earlier tests' again."""
    url, stored, _ = cache_worker
    stored["/jax/cpu/bundles/tests/a.py"] = remote_cache.packed([("jit_x-1", b"x")])
    monkeypatch.setenv(remote_cache.RECYCLE.CONTINUES, "1")
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/cpu")
    cache.opened("tests/a.py")
    compiled(tmp_path, "jit_b-1")
    assert closed_and_kept(cache, stored, "tests/a.py") == {"jit_x-1", "jit_b-1"}


def test_a_process_recycle_stopped_keeps_its_bundles_programs_for_the_processes_after_it(
        cache_worker, tmp_path, monkeypatch):
    """A row's process that recycle.py stopped past its bound (its `RECYCLED` marker written) keeps in its
    bundle every program it fetched, those it did not load among them: its row's later processes load them,
    and a bundle pruned to what the stopped process loaded would have them compile again (row 13004). The
    same run unstopped prunes them."""
    url, stored, _ = cache_worker
    marker = tmp_path / "recycled"
    monkeypatch.setenv(remote_cache.RECYCLE.RECYCLED, str(marker))
    kept = {}
    for stopped in (True, False):
        stored["/jax/cpu/bundles/tests/a.py"] = remote_cache.packed([("jit_x-1", b"x"), ("jit_y-1", b"y")])
        marker.unlink(missing_ok=True)
        cache = remote_cache.RemoteCache(tmp_path / str(stopped), url, "token", "jax/cpu")
        cache.opened("tests/a.py")
        loaded(tmp_path / str(stopped), "jit_x-1")
        if stopped:
            marker.write_text("tests/a.py::test_a")
        kept[stopped] = closed_and_kept(cache, stored, "tests/a.py")
    assert kept == {True: {"jit_x-1", "jit_y-1"}, False: {"jit_x-1"}}


def test_installed_file_store_exchanges_an_xla_bundle_between_two_directories(tmp_path):
    script = """
import pathlib,sys
import remote_cache
from dew._cache import enable_compilation_cache
local = sys.argv[1]
enable_compilation_cache(local)
store = remote_cache.install(sys.argv[2], "shared")
assert store is not None
key = "digested/cpu-probe"
store.store.put(key, remote_cache.packed([("jit_x-1", b"compiled")]))
print(remote_cache.unpacked(store.store.get(key))[0][0][1].decode())
"""
    assert "compiled" in run_child(script, str(tmp_path/"local"), (tmp_path/"shared").as_uri())[0]


def test_a_url_that_is_no_address_leaves_the_local_cache_as_it_is(tmp_path):
    """A URL that does not parse (an unclosed IPv6 bracket) or names no port is refused with a warning
    when the cache is installed, as one that is no http(s) address is: the run compiles with JAX's own
    cache and raises nothing."""
    script = """
import sys
import remote_cache
from dew._cache import enable_compilation_cache
enable_compilation_cache(sys.argv[1])
print(*(remote_cache.install(url, "token") is None for url in ("http://[::1", "http://host:port", "ftp://host")))
"""
    assert run_child(script, str(tmp_path / "cache")) == ["True", "True", "True"]


def bundles_while_one_is_on_its_way(tmp_path: Path, meanwhile: Callable[[], None]) -> dict[str, bytes]:
    """The bundles a Worker keeps from a cache whose fetch of tests/slow.py's bundle is held on its way
    while tests/other.py opens, `meanwhile` runs, and tests/other.py closes."""
    server, url = counted()
    stored = {}

    class Keeping(Counted):
        def do_PUT(self):
            stored[self.path] = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(204)
            self.end_headers()

    server.RequestHandlerClass = Keeping
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/cpu")
    slow = threading.Thread(target=cache.opened, args=("tests/slow.py",))
    slow.start()
    while not Counted.requests:
        time.sleep(0.01)
    cache.opened("tests/other.py")
    meanwhile()
    Counted.released.set()
    slow.join()
    cache.closed("tests/other.py")
    cache.drain()
    server.shutdown()
    return stored


def test_a_bundle_fetched_while_another_file_runs_is_not_that_files(tmp_path):
    """A file's bundle that arrives while another file's tests run is the first file's: the second's
    bundle holds only what its own tests compiled."""
    stored = bundles_while_one_is_on_its_way(tmp_path, lambda: compiled(tmp_path, "jit_other-1"))
    assert programs(tmp_path)["jit_slow-1"] == b"slow"
    bundle = stored["/jax/cpu/bundles/tests/other.py"]
    assert [key for key, _ in remote_cache.unpacked(bundle)[0]] == ["jit_other-1"]


def test_a_tasks_switches_of_bundle_list_the_cache_directory_once_and_each_keeps_its_own(cache_worker,
                                                                                          tmp_path):
    """A task's files switch bundles without listing JAX's cache directory each time (watched.py's `Writes`
    reports what arrives in it): one listing as the first bundle opens, however many programs the directory
    holds, and each file's bundle holds the programs its own tests compiled, none compiled under another nor
    restored and left unloaded (row 3496: a 140-file task's 281 listings of 602,483 restored programs took 727
    s of 1,074 s)."""
    import os
    import sys

    url, stored, _ = cache_worker
    for index in range(2000):
        compiled(tmp_path, f"jit_old_{index}-1")
    stored["/jax/cpu/bundles/tests/test_0.py"] = remote_cache.packed([("jit_restored-1", b"r")])
    listed: list[str] = []
    watching = [True]

    def audited(event: str, args: tuple) -> None:
        if watching[0] and event == "os.scandir" and args and os.fspath(args[0]) == str(tmp_path):
            listed.append(event)

    sys.addaudithook(audited)
    try:
        cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/cpu")
        files = [f"tests/test_{index}.py" for index in range(20)]
        for index, file in enumerate(files):
            cache.opened(file)
            compiled(tmp_path, f"jit_{index}-1")
            cache.closed(file)
        cache.drain()
    finally:
        watching[0] = False
    assert len(listed) == 1
    # Each bundle holds what its tests compiled; the restored program its tests never loaded is dropped.
    for index, file in enumerate(files):
        held = {key for key, _ in remote_cache.unpacked(stored[f"/jax/cpu/bundles/{file}"])[0]}
        assert held == {f"jit_{index}-1"}, file


def test_a_map_tasks_bundle_restores_its_certification_store_merged_and_writes_none_outside_the_stores(
        cache_worker, tmp_path, monkeypatch):
    """A check-1 map task's bundle carries the certification store its run wrote (`remote_cache.VERDICTS`, row
    15095), by a key that is a file name in one directory as every bundle key is (`unpacked`): a task on
    another machine's cache restores its programs and merges the store into its own, keeping its own entries;
    a bundle whose store key names a path outside the autotune stores is left out, nothing written there. A
    row's process, which runs once a train, carries no store and restores none."""
    import json

    from check1_wire import DRAWS

    monkeypatch.setenv(DRAWS, "0:1")

    url, stored, _ = cache_worker
    relative = Path("autotune/jaxlib-x/kernels/jax-y/certified_sm90.json")

    def store(directory: Path, *keys: str) -> Path:
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        entries = [{"certified": key, "verdict": {}} for key in keys]
        path.write_text(json.dumps({"target": "sm90", "data": entries}))
        return path

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    cache = remote_cache.RemoteCache(first, url, "token", "jax/cpu")
    cache.opened("tests/test_a.py")
    compiled(first, "jit_a-1")
    store(first, "certified-here")
    cache.drain()
    own = store(second, "certified-there")
    restoring = remote_cache.RemoteCache(second, url, "token", "jax/cpu")
    restoring.opened("tests/test_a.py")
    assert (second / f"jit_a-1{remote_cache.SUFFIX}").read_bytes() == b"executable"
    assert {entry["certified"] for entry in json.loads(own.read_text())["data"]} == {"certified-here",
                                                                                      "certified-there"}
    hostile = remote_cache.VERDICTS + "..%2F..%2Fescaped.json"
    stored["/jax/cpu/bundles/tests/test_b.py"] = remote_cache.packed(
        [(hostile, json.dumps({"target": "sm90", "data": []}).encode())])
    restoring.opened("tests/test_b.py")
    restoring.drain()
    assert not (tmp_path / "escaped.json").exists() and not (tmp_path.parent / "escaped.json").exists()
    monkeypatch.delenv(DRAWS)
    third = tmp_path / "third"
    third.mkdir()
    remote_cache.RemoteCache(third, url, "token", "jax/cpu").opened("tests/test_a.py")
    assert (third / f"jit_a-1{remote_cache.SUFFIX}").is_file() and not (third / relative).exists()


def map_task(url: str, directory: Path) -> tuple[Path, remote_cache.RemoteCache]:
    """A task's cache `directory`, empty, whose shared cache at `url` has opened tests/test_a.py's bundle."""
    directory.mkdir()
    cache = remote_cache.RemoteCache(directory, url, "token", "jax/cpu")
    cache.opened("tests/test_a.py")
    return directory, cache


def test_a_map_task_that_certifies_into_a_restored_store_compiling_nothing_sends_its_bundle_again(
        cache_worker, tmp_path, monkeypatch):
    """A check-1 map task that restores its file's bundle, loads its programs and certifies a verdict into the
    store it restored, compiling no program, sends the bundle again: a store's entry keeps its name as it
    gains verdicts, so the bundle's chunks compare it by what it holds (`RemoteCache._identity`), and the next
    cold task reads both verdicts (row 15209: compared by name, the bundle stayed as fetched, and every cold
    task certified the second verdict again)."""
    import json

    from check1_wire import DRAWS

    monkeypatch.setenv(DRAWS, "0:1")
    url, _, _ = cache_worker
    relative = Path("autotune/jaxlib-x/kernels/jax-y/certified_sm90.json")

    def certified(directory: Path, key: str) -> None:
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        held = json.loads(path.read_text())["data"] if path.is_file() else []
        path.write_text(json.dumps({"target": "sm90", "data": [*held, {"certified": key, "verdict": {}}]}))

    first, cache = map_task(url, tmp_path / "first")
    compiled(first, "jit_a-1")
    certified(first, "verdict-a")
    cache.drain()
    second, cache = map_task(url, tmp_path / "second")
    loaded(second, "jit_a-1")
    certified(second, "verdict-b")
    cache.drain()
    third, _ = map_task(url, tmp_path / "third")
    assert (third / f"jit_a-1{remote_cache.SUFFIX}").is_file()
    assert {entry["certified"] for entry in json.loads((third / relative).read_text())["data"]} == {
        "verdict-a", "verdict-b"}


def test_a_map_task_that_replaces_a_restored_verdict_under_its_key_sends_its_bundle_again(
        cache_worker, tmp_path, monkeypatch):
    """A check-1 map task whose tests replace a verdict its restored store holds under the same key (a cached
    acceptance an enclosing compile's refusal replaced), compiling no program, sends the bundle again: each
    entry the bundle holds is compared with its payload (`remote_cache.stored_payloads`), and the next cold
    task reads the refusal (row 15215: compared by key alone, the bundle kept the acceptance). A task whose
    directory holds the acceptance already reads the restored refusal too, and one whose directory holds the
    refusal keeps it over a bundle's acceptance and sends it, so the next cold task reads the refusal: the
    store's owner keeps a refusal in either order (`tuning.kept_entry`; row 15328: the local entry kept
    whole, a restored refusal was never applied, and a local one never sent)."""
    import json

    from check1_wire import DRAWS

    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import assembled

    monkeypatch.setenv(DRAWS, "0:1")
    url, _, _ = cache_worker
    relative = Path("autotune/jaxlib-x/kernels/jax-y/certified_sm90.json")
    # A kernel that spills nothing, accepted, and one whose frame holds 64 bytes of spills, refused.
    accepted, refused = (tuning.encoded({"kernel": ("module", assembled.Binary(
        "kernel", None, 168, frame, "mosaic_gpu", 1024, sass=None))}) for frame in (0, 64))

    def certified(directory: Path, verdict) -> None:
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"target": "sm90", "data": [{"certified": "launch", "verdict": verdict}]}))

    def task(name: str, held=None, file: str = "tests/test_a.py") -> tuple[Path, remote_cache.RemoteCache]:
        directory = tmp_path / name
        directory.mkdir()
        if held is not None:
            certified(directory, held)
        cache = remote_cache.RemoteCache(directory, url, "token", "jax/cpu")
        cache.opened(file)
        return directory, cache

    def read(directory: Path) -> list:
        return [entry["verdict"] for entry in json.loads((directory / relative).read_text())["data"]]

    first, cache = task("first")
    compiled(first, "jit_a-1")
    certified(first, accepted)
    cache.drain()
    second, cache = task("second")
    loaded(second, "jit_a-1")
    certified(second, refused)
    cache.drain()
    assert read(task("cold")[0]) == [refused]
    assert read(task("holding the acceptance", accepted)[0]) == [refused]
    # The other order: test_b.py's bundle holds the acceptance, and a task holding the refusal restores it.
    first, cache = task("b", file="tests/test_b.py")
    compiled(first, "jit_b-1")
    certified(first, accepted)
    cache.drain()
    holding, cache = task("b holding the refusal", refused, file="tests/test_b.py")
    loaded(holding, "jit_b-1")
    assert read(holding) == [refused]
    cache.drain()
    assert read(task("b cold", file="tests/test_b.py")[0]) == [refused]


def past_the_bound(cache_worker, tmp_path: Path, monkeypatch, file: str) -> remote_cache.RemoteCache:
    """A cache in `tmp_path`/first, under a bound of 1000 bytes, whose `file`'s tests compiled two programs of
    600 bytes, together past it: its bundle holds them in two chunks once the cache closes the file."""
    url, _, _ = cache_worker
    monkeypatch.setattr(remote_cache, "MAX_BYTES", 1000)
    cache = remote_cache.RemoteCache(tmp_path / "first", url, "token", "jax/cpu")
    cache.opened(file)
    compiled(tmp_path / "first", "jit_a-1", b"a" * 600)
    compiled(tmp_path / "first", "jit_b-1", b"b" * 600)
    return cache


def test_a_bundle_past_the_bound_keeps_every_program_in_chunks_each_sent_once(cache_worker, tmp_path,
                                                                             monkeypatch):
    """Two programs that together pass `MAX_BYTES`: the bundle keeps both, a chunk each, each sent once
    and not again by a later close or the drain while its tests compile nothing new; the next process
    restores both (2026-11-08: a bundle at the bound dropped what passed it, compiled afresh every run)."""
    url, stored, seen = cache_worker
    cache = past_the_bound(cache_worker, tmp_path, monkeypatch, "tests/big.py")
    cache.closed("tests/big.py")
    cache.closed("tests/big.py")
    cache.drain()
    bundle, rest = "/jax/cpu/bundles/tests/big.py", "/jax/cpu/bundles/tests/big.py/=1"
    held = [[key for key, _ in remote_cache.unpacked(stored[at])[0]] for at in (bundle, rest)]
    assert held == [["jit_a-1"], ["jit_b-1"]]
    assert seen.count(bundle) == 2 and seen.count(rest) == 1  # its GET and one PUT; one PUT
    after = remote_cache.RemoteCache(tmp_path / "next", url, "token", "jax/cpu")
    after.opened("tests/big.py")
    assert programs(tmp_path / "next") == {"jit_a-1": b"a" * 600, "jit_b-1": b"b" * 600}


def test_a_bundle_that_grows_sends_the_chunks_it_changed_alone(cache_worker, tmp_path, monkeypatch):
    """A file's next run that compiles one more program sends the chunk it lands in, the chunks before it
    left as the Worker holds them."""
    url, stored, seen = cache_worker
    past_the_bound(cache_worker, tmp_path, monkeypatch, "tests/grows.py").drain()
    seen.clear()
    after = remote_cache.RemoteCache(tmp_path / "next", url, "token", "jax/cpu")
    after.opened("tests/grows.py")
    loaded(tmp_path / "next", "jit_a-1", "jit_b-1")
    compiled(tmp_path / "next", "jit_c-1", b"c" * 100)
    after.drain()
    rest = "/jax/cpu/bundles/tests/grows.py/=1"
    assert [key for key, _ in remote_cache.unpacked(stored[rest])[0]] == ["jit_b-1", "jit_c-1"]
    assert seen.count("/jax/cpu/bundles/tests/grows.py") == 1 and seen.count(rest) == 2  # GETs; one PUT


def test_programs_dropped_for_their_bytes_are_counted_by_a_fetch_ahead_and_a_caches_summary(
        cache_worker, tmp_path):
    """A bundle's program dropped as not the bytes written (`unpacked`) is counted where a run reads it: a
    fetch ahead returns it beside the programs it wrote, and a process's cache counts it (`programs_dropped`),
    which its summary says, ending a task's log (row 12021: row 9797's drops were seen in no run)."""
    url, stored, _ = cache_worker
    torn = bytearray(remote_cache.packed([("jit_a-1", b"program a"), ("jit_b-1", b"program b")]))
    torn[-1] ^= 1
    stored["/jax/gpu/bundles/tests/torn.py"] = stored["/jax/cpu/bundles/tests/torn.py"] = bytes(torn)
    assert remote_cache.prefetch(tmp_path / "ahead", url, "token", "jax/gpu", ["tests/torn.py"]) == (1, 1)
    cache = remote_cache.RemoteCache(tmp_path / "run", url, "token", "jax/cpu")
    cache.opened("tests/torn.py")
    cache.closed("tests/torn.py")
    assert cache.programs_dropped == 1


def test_a_bundle_fetched_ahead_is_restored_with_no_request_and_grows_as_one_fetched_would(
        cache_worker, tmp_path, monkeypatch):
    """A prepare's fetch (`prefetch`, on the node's CPU before its run takes the GPU) writes every chunk of a
    file's bundle into the run's cache directory and names it there: the run's process restores the bundle
    with no request to the Worker and sends nothing back while its tests compile nothing new; a program
    they compile goes up in the chunk it lands in, as a fetched bundle's would (Main, 2026-11-08)."""
    url, stored, seen = cache_worker
    monkeypatch.setattr(remote_cache, "MAX_BYTES", 1000)
    key = "/jax/gpu/bundles/tests/ahead.py"
    stored[key] = remote_cache.packed([("jit_a-1", b"a" * 600)])
    stored[f"{key}/=1"] = remote_cache.packed([("jit_b-1", b"b" * 600)])
    assert remote_cache.prefetch(tmp_path, url, "token", "jax/gpu", ["tests/ahead.py"]) == (2, 0)
    seen.clear()
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/gpu")
    cache.opened("tests/ahead.py")
    loaded(tmp_path, "jit_a-1", "jit_b-1")
    cache.closed("tests/ahead.py")
    assert [path for path in seen if "/bundles/" in path] == []
    assert programs(tmp_path) == {"jit_a-1": b"a" * 600, "jit_b-1": b"b" * 600}
    compiled(tmp_path, "jit_c-1", b"c" * 100)
    cache.closed("tests/ahead.py")
    cache.drain()
    assert [found for found, _ in remote_cache.unpacked(stored[f"{key}/=1"])[0]] == ["jit_b-1", "jit_c-1"]
    assert seen.count(key) == 0


def test_a_recut_group_fetched_ahead_restores_its_overlapping_groups_programs_with_no_request(
        cache_worker, tmp_path):
    """A tier's group recut by its GPU seconds has no bundle of its own: a prepare's fetch (`prefetch`)
    seeds its file's other cuts' programs it overlaps, as a run's own open would (`siblings`), and the run
    restores them with no request and writes its own bundle under its own cut (2026-11-08: dc4c223ad's
    A100 tier fetched 0 programs ahead for each of its 30 recut groups)."""
    url, stored, seen = cache_worker
    stored["/jax/gpu/bundles/tests/split.py/1-of-2"] = remote_cache.packed([("jit_front-1", b"f")])
    stored["/jax/gpu/bundles/tests/split.py/2-of-2"] = remote_cache.packed([("jit_back-1", b"b")])
    group = remote_cache.bundle("tests/split.py", "1/3", None)
    assert remote_cache.prefetch(tmp_path, url, "token", "jax/gpu", [group]) == (1, 0)
    seen.clear()
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/gpu")
    cache.opened(group)
    assert [path for path in seen if "/bundles/" in path] == [] and set(programs(tmp_path)) == {"jit_front-1"}
    loaded(tmp_path, "jit_front-1")
    cache.closed(group)
    cache.drain()
    assert [key for key, _ in remote_cache.unpacked(stored["/jax/gpu/bundles/tests/split.py/1-of-3"])[0]] == [
        "jit_front-1"]


def test_a_bundle_fetched_ahead_stands_for_one_run_alone(cache_worker, tmp_path):
    """The run a prepare fetched a bundle for restores it with no request; a later run on the same node's
    directory, which no prepare fetched for, asks the Worker for it again, so it reads what the first run
    wrote back rather than what the prepare saw."""
    url, stored, seen = cache_worker
    stored["/jax/gpu/bundles/tests/again.py"] = remote_cache.packed([("jit_a-1", b"a")])
    remote_cache.prefetch(tmp_path, url, "token", "jax/gpu", ["tests/again.py"])
    seen.clear()
    remote_cache.RemoteCache(tmp_path, url, "token", "jax/gpu").opened("tests/again.py")
    assert seen.count("/jax/gpu/bundles/tests/again.py") == 0
    remote_cache.RemoteCache(tmp_path, url, "token", "jax/gpu").opened("tests/again.py")
    assert seen.count("/jax/gpu/bundles/tests/again.py") == 1


def test_a_program_whose_key_fills_a_file_name_round_trips(cache_worker, tmp_path):
    """A key as long as JAX makes one for a long function's name (`jit_` and the name, `-` and a
    SHA-256 in hex), whose `-cache` file's name is 236 bytes, reaches the local cache from its bundle."""
    url, stored, _ = cache_worker
    key = "jit_" + "f" * 161 + "-" + "0" * 64
    stored["/jax/cpu/bundles/tests/long.py"] = remote_cache.packed([(key, b"executable")])
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/cpu")
    cache.opened("tests/long.py")
    assert programs(tmp_path) == {key: b"executable"} and cache.programs_fetched == 1


def test_a_bundle_whose_program_could_not_be_read_goes_up_once_it_can(cache_worker, tmp_path):
    """A close that cannot read a program the file's tests compiled sends nothing and counts against
    the remote; the next close, once the program reads, sends the bundle."""
    url, stored, _ = cache_worker
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/cpu")
    cache.opened("tests/read.py")
    unreadable = tmp_path / f"jit_read-1{remote_cache.SUFFIX}"
    unreadable.mkdir()
    cache.closed("tests/read.py")
    assert cache.failures == 1 and cache.uploads.unfinished_tasks == 0
    unreadable.rmdir()
    compiled(tmp_path, "jit_read-1")
    cache.closed("tests/read.py")
    cache.drain()
    bundle = stored["/jax/cpu/bundles/tests/read.py"]
    assert [key for key, _ in remote_cache.unpacked(bundle)[0]] == ["jit_read-1"]


def test_a_program_another_file_compiled_while_a_bundle_was_on_its_way_stays_that_files(tmp_path):
    """A file's bundle that brings a program another file's tests compiled while it was on its way
    leaves the program the other file's: its bundle carries it."""
    stored = bundles_while_one_is_on_its_way(tmp_path, lambda: compiled(tmp_path, "jit_slow-1", b"mine"))
    bundle = stored["/jax/cpu/bundles/tests/other.py"]
    assert dict(remote_cache.unpacked(bundle)[0]) == {"jit_slow-1": b"mine"}


def test_a_bundle_takes_what_fits_within_the_workers_bound_and_round_trips(cache_worker, tmp_path):
    """The Worker takes no body past its contract's bound (tools/armada/r2.json, 100 MB): a program just
    over it goes without, and the bundle of the programs that fit reaches the next cache whole. The large
    program's file is sparse, so a close that leaves it out never reads it."""
    url, stored, _ = cache_worker
    bound = json.loads((Path(__file__).resolve().parents[1] / "tools" / "armada" / "r2.json").read_text())
    (tmp_path / "first").mkdir()
    cache = remote_cache.RemoteCache(tmp_path / "first", url, "token", "jax/cpu")
    cache.opened("tests/large.py")
    with (tmp_path / "first" / f"jit_large-1{remote_cache.SUFFIX}").open("wb") as large:
        large.truncate(bound["max_bytes"] - 16)
    compiled(tmp_path / "first", "jit_small-1", b"small")
    cache.closed("tests/large.py")
    cache.drain()
    assert all(len(body) <= bound["max_bytes"] for body in stored.values())
    (tmp_path / "next").mkdir()
    after = remote_cache.RemoteCache(tmp_path / "next", url, "token", "jax/cpu")
    after.opened("tests/large.py")
    assert programs(tmp_path / "next") == {"jit_small-1": b"small"}


def test_a_program_past_the_cap_leaves_its_files_bundle_as_it_was(cache_worker, tmp_path, monkeypatch):
    """A file whose tests compile one program larger than `MAX_BYTES` sends no bundle: the one the
    Worker holds, with the programs that fit, stays."""
    url, stored, seen = cache_worker
    monkeypatch.setattr(remote_cache, "MAX_BYTES", 1000)
    stored["/jax/cpu/bundles/tests/big.py"] = remote_cache.packed([("jit_old-1", b"old")])
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/cpu")
    cache.opened("tests/big.py")
    compiled(tmp_path, "jit_big-1", b"b" * 2000)
    cache.closed("tests/big.py")
    cache.drain()
    assert dict(remote_cache.unpacked(stored["/jax/cpu/bundles/tests/big.py"])[0]) == {"jit_old-1": b"old"}
    assert seen.count("/jax/cpu/bundles/tests/big.py") == 1  # its GET alone


def test_the_token_never_follows_a_redirect(tmp_path):
    """A Worker answering with a redirect to another origin is a failed request: nothing is sent to that
    origin, the bearer token least of all."""
    elsewhere: list[str | None] = []

    class Elsewhere(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            elsewhere.append(self.headers.get("Authorization"))
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Elsewhere)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    target = f"http://127.0.0.1:{other.server_address[1]}"

    class Redirecting(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", target + self.path)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Redirecting)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    cache = remote_cache.RemoteCache(tmp_path, url, "token", "jax/cpu")
    cache.opened("tests/a.py")
    server.shutdown()
    other.shutdown()
    assert elsewhere == [] and cache.failures == 1
