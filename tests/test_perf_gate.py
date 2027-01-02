"""The performance gate's verdict (tools/perf_gate.py), on samples written here."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
import wheels
from tool_support import load, run_from

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def gate():
    return load("perf_gate")


PROJECT = """[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "probe-tree"
version = "0"
"""


def test_a_tree_imports_the_wheels_its_lock_names_and_dew_from_its_own_source(gate, tmp_path):
    """Check each installed wheel and its source tree, including a shared environment. A new environment takes
    the place of those nothing asked for in two days before it installs, but of none a process runs in."""
    trees = {}
    for name, version in (("main", "1.0"), ("head", "2.0"), ("next", "3.0"), ("last", "4.0")):
        tree = trees[name] = tmp_path / name
        (tree / "locks").mkdir(parents=True)
        built = wheels.wheel(tmp_path, "probe-wheel", version)
        # As every lock holds it: each file's sha256, which Dew's installer requires.
        digest = hashlib.sha256(built.read_bytes()).hexdigest()
        (tree / "locks" / "cpu.txt").write_text(f"probe-wheel @ {built.as_uri()} --hash=sha256:{digest}\n")
        (tree / "tools").mkdir()
        shutil.copy(ROOT / "tools" / "install_environment.sh", tree / "tools")
        (tree / ".python-version").write_text("3.12\n")
        (tree / "src" / "dew").mkdir(parents=True)
        (tree / "src" / "dew" / "__init__.py").write_text("")
        (tree / "pyproject.toml").write_text(PROJECT)

    driver = "benchmark_attention.py"
    (trees["main"] / "tools" / driver).write_text("raise RuntimeError('old driver')")
    (trees["head"] / "tools" / driver).write_text(
        "import dew, probe_wheel; print(probe_wheel.__version__, dew.__file__)")

    def imported(tree: Path, python: Path) -> tuple[str, Path]:
        done = gate._run(tree, python, driver, [], trees["head"] / "tools", 600)
        assert done.returncode == 0, done.stderr
        version, source = done.stdout.split()
        return version, Path(source)

    cache = tmp_path / "environments"
    following, last = trees.pop("next"), trees.pop("last")
    pythons = {name: gate.environment(tree, "cpu", cache) for name, tree in trees.items()}
    assert pythons["main"] != pythons["head"]
    # One built before its interpreter held it is given what holds it when it is next asked for, but one made
    # read-only is served as it is.
    [holds] = pythons["head"].parent.parent.glob("lib/*/site-packages/environment_used.pth")
    holds.unlink()
    for sealed in (True, False):
        holds.parent.chmod(0o555 if sealed else 0o755)
        assert gate.environment(trees["head"], "cpu", cache) == pythons["head"]
        assert holds.is_file() is not sealed
    for (name, tree), version in zip(trees.items(), ("1.0", "2.0"), strict=True):
        assert imported(tree, pythons[name]) == (version, tree / "src" / "dew" / "__init__.py")

    shutil.copy(trees["main"] / "locks" / "cpu.txt", trees["head"] / "locks" / "cpu.txt")
    finished = (pythons["main"].parent.parent / "complete").stat().st_mtime_ns
    shared = gate.environment(trees["head"], "cpu", cache)
    assert shared == pythons["main"] and (shared.parent.parent / "complete").stat().st_mtime_ns == finished
    assert imported(trees["head"], shared) == ("1.0", trees["head"] / "src" / "dew" / "__init__.py")

    unused = pythons["head"].parent.parent
    old = (time.time() - 3 * 24 * 3600,) * 2
    with subprocess.Popen([pythons["head"], "-c", "print(1, flush=True); input()"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as running:
        assert running.stdout.readline() == "1\n"
        os.utime(cache / f"{unused.name}.lock", old)
        built = gate.environment(following, "cpu", cache)
        assert (unused / "complete").is_file()
        running.stdin.write("\n")
    # Read-only, another's to remove, it stays, whoever asks; writable, it goes before the next installs.
    unused.chmod(0o555)
    load("environments").evict([(cache / f"{unused.name}.lock", unused)])
    assert (unused / "complete").is_file()
    unused.chmod(0o755)
    install = last / "tools" / "install_environment.sh"
    install.write_text(f"test ! -e '{unused}' || exit 9\n" + install.read_text())
    kept = {shared, built, gate.environment(last, "cpu", cache)}
    assert {path.parent / "bin/python" for path in cache.glob("*/complete")} == kept


def test_a_full_disk_loses_the_environment_least_recently_asked_for_a_call(tmp_path, monkeypatch):
    """What nothing asked for in two days goes. While the disk holds less than the room asked for, so does
    the environment least recently asked for, one a call: never one asked for in the last hour, one a process
    holds, or one its owner made read-only."""
    with run_from("environments", "tools") as environments:
        pass
    now, kept, room = time.time(), {}, [3]
    for name, hours in {"unused": 50, "sealed": 60, "held": 40, "older": 9, "newer": 5, "asked": 0.5}.items():
        # Its lock apart from it, as the CI agent keeps its own.
        lock, folder = tmp_path / "locks" / f"{name}.lock", tmp_path / name
        for made in folder, lock.parent:
            made.mkdir(exist_ok=True)
        (folder / "complete").touch()
        lock.touch()
        os.utime(lock, (now - hours * 3600,) * 2)
        kept[name] = lock, folder
    kept["sealed"][1].chmod(0o555)
    monkeypatch.setattr(environments.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=room[0]))

    def left() -> set[str]:
        environments.evict(kept.values(), 2)
        return {name for name, (_, folder) in kept.items() if folder.exists()}

    with open(tmp_path / "held.used", "w") as used:
        fcntl.flock(used, fcntl.LOCK_SH)
        assert left() == {"sealed", "held", "older", "newer", "asked"}
        room[0] = 1
        assert left() == {"sealed", "held", "newer", "asked"}
        assert left() == left() == {"sealed", "held", "asked"}
    assert left() == left() == {"sealed", "asked"}


TINY = {"architecture": "causal_transformer", "dtype": "bfloat16", "batch_size": 1, "seq_len": 1024,
        "config": {"vocab_size": 96, "emb_features": 128, "num_layers": 1, "num_heads": 2,
                   "mlp_features": 128, "max_seq_len": 1024}}
"""A step small enough to plan and compile ahead in a test, its heads 64 wide over 1024 tokens as lm-dense's
are, which a GPU routes to FlashAttention."""


def test_a_step_compiled_ahead_for_an_absent_gpu_is_a_sample_of_its_planners_seconds(gate, tmp_path):
    import os

    from lane_environment import outside_suite

    script = gate._script(tmp_path / "compiled.json", gate.COMPILED)
    environ = {**outside_suite(os.environ), "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'tools'}"}

    def compiled(attention: str) -> tuple[float, dict, dict | None]:
        argv = [str(script), json.dumps(TINY), "sm90", str(1 << 30), attention, ",".join(gate.SELECTED)]
        done = subprocess.run([sys.executable, *argv], cwd=ROOT, env=environ, capture_output=True, text=True,
                              timeout=900, check=False)
        assert done.returncode == 0, done.stderr[-3000:]
        return gate.compiled_sample(done.stdout)

    seconds, plan, parts = compiled(gate.AHEAD_ATTENTION)
    assert isinstance(seconds, float) and seconds > 0
    assert set(plan) == set(gate.SELECTED) and plan["split"] == 1
    # Its seconds by their parts: JAX's traces, lowerings and compiles, and the algebra's passes.
    assert parts and set(parts) == {"traced", "lowered", "compiled", "start"} and parts["compiled"] > 0
