"""A recorder's session with a reference's worker (tools/reference_worker.py): real worker processes run
as a reference's are, in sessions the recorder owns, over both carriers the arrays travel by."""

import contextlib
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from test_process_support import gone_within
from tool_support import load

REPO_ROOT = Path(__file__).resolve().parents[1]
PROBE = REPO_ROOT / "tests" / "reference_worker_probe.py"
protocol = load("reference_worker")
CARRIERS = ["paths", "frames"]


@contextlib.contextmanager
def bounded(seconds: float = 120):
    """The block ended with a TimeoutError once `seconds` have passed, however it waits: a worker that never
    answers is waited on without end by design, and a test that finds one fails here, not at its job's end."""
    def expired(number, frame):
        raise TimeoutError(f"still waiting after {seconds} s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@contextlib.contextmanager
def probing(kind: str, **options):
    """A session with the probe worker `kind` (tests/reference_worker_probe.py), bounded."""
    with bounded(), protocol.session([sys.executable, str(PROBE), kind], **options) as served:
        yield served


@pytest.fixture
def scratch(tmp_path, monkeypatch) -> Path:
    """Where the sessions of a test make their directories, empty."""
    root = tmp_path / "scratch"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


def ask(served, mode: str, **arrays: np.ndarray) -> dict[str, np.ndarray]:
    return served.ask({"mode": np.asarray(mode), **arrays})


def facts(served) -> dict[str, str | int]:
    """The probe worker's pid, its descendant's, its temporary directory and a file it made there."""
    answer = ask(served, "facts")
    return {name: str(answer[name]) if name in ("temporary", "created") else int(answer[name])
            for name in answer}


@pytest.mark.parametrize("carrier", CARRIERS)
@pytest.mark.parametrize("mode", ["exit", "raise", "kill", "close"])
def test_a_worker_that_ends_on_a_request_ends_the_recorders_ask_with_an_error(carrier, mode):
    """A worker that exits, fails, is killed, or closes the pipe it answers by and lives on, ends the
    recorder's ask with an error, as a live process the recorder waits on never does; the session then
    ends it with what it started."""
    with probing(carrier) as served:
        known = facts(served)
        with pytest.raises(RuntimeError):
            ask(served, mode)
        process = served.process
    assert process.returncode is not None
    assert gone_within(known["worker"], 30) and gone_within(known["descendant"], 30)


@pytest.mark.parametrize("ending", [None, ValueError, KeyboardInterrupt])
def test_a_session_ends_its_group_and_removes_its_files_however_its_block_ends(ending, scratch):
    """The worker, what it started, its temporary directory and the files a library made there are gone
    after the block, whether it ends normally or by an error, an interrupt among them; the worker is
    reaped, and the directory the session made is removed."""
    seen = {}

    def block() -> None:
        with probing("paths") as served:
            seen.update(facts(served), process=served.process)
            assert Path(seen["created"]).is_file()
            if ending is not None:
                raise ending("the block's own")

    if ending is None:
        block()
    else:
        with pytest.raises(ending):
            block()
    assert seen["process"].returncode is not None
    assert gone_within(seen["descendant"], 30)
    assert not Path(seen["created"]).exists() and not Path(seen["temporary"]).exists()
    assert list(scratch.iterdir()) == []


RECORDER = """
import sys
import numpy as np
import reference_worker

with reference_worker.session([sys.executable, {probe!r}, "paths"]) as served:
    answer = served.ask({{"mode": np.asarray("facts")}})
    print(int(answer["worker"]), int(answer["descendant"]), flush=True)
    sys.stdin.read()
"""
"""A recorder that opens a session on the probe worker, says which processes it started and waits."""


@pytest.mark.parametrize("number", [signal.SIGKILL, signal.SIGTERM])
def test_a_worker_ends_with_its_recorder_however_the_recorder_dies(number):
    """A recorder killed by SIGKILL, or by a SIGTERM that unwinds nothing, leaves no worker and no process the
    worker started: the group's ownership outlives no owner (a worker outlived its killed owner 43 hours
    at 195% CPU)."""
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(
        (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools")))}
    recorder = subprocess.Popen([sys.executable, "-c", RECORDER.format(probe=str(PROBE))], env=environment,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                start_new_session=True)
    try:
        worker, descendant = (int(pid) for pid in recorder.stdout.readline().split())
        os.kill(recorder.pid, number)
        recorder.wait(timeout=60)
        assert gone_within(worker, 30) and gone_within(descendant, 30)
    finally:
        recorder.kill()
        recorder.wait()
