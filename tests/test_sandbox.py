"""SubprocessEnvironment: real workers, real limits, real cleanup."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from process_support import running


def wait_gone(pids, seconds=5.):
    deadline = time.monotonic() + seconds
    while any(running(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(.02)
    return [pid for pid in pids if running(pid)]


def killing_its_parent_ends(script: Path) -> list[int]:
    """Run `script` as a parent and SIGKILL it once it prints a running process's id: that process, where it
    still runs after, none where its group outlives no owner."""
    root = Path(__file__).resolve().parents[1]
    parent = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True,
                              env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(root / "src")})
    assert parent.stdout is not None
    process = int(parent.stdout.readline())
    assert running(process)
    parent.send_signal(signal.SIGKILL)
    parent.wait()
    return wait_gone([process])

def test_parent_death_kills_the_worker(tmp_path):
    """A SIGKILLed parent takes its worker with it through its group's lifeline (`owned_group`)."""
    script = tmp_path / "parent.py"
    script.write_text(
        "import json, os, sys, time\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from episode_support import environment, IDENTITY\n"
        "with environment()(IDENTITY) as session:\n"
        "    print(json.loads(session.reset().detail)[0], flush=True)\n"
        "    time.sleep(3600)\n")
    assert killing_its_parent_ends(script) == []


