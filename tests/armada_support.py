"""The tools of the armada CI test modules (tests/test_armada_*.py): Dew's CI on armada
(tools/armada/ci.py) run on small test files written into a checkout of their own."""

import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path

from tool_support import git, load

ROOT = Path(__file__).resolve().parents[1]
TASK = json.loads((ROOT / ".armada.json").read_text())["task"]
"""armada's task as .armada.json gives it: the command a plan entry fills, and its red exit."""


def task_argv(entry: dict, out: Path) -> list[str]:
    """ci.py's argv for plan entry `entry` as armada starts its task: .armada.json's command filled from the
    entry, its verdict at `out`."""
    values = {**entry, "out": out}
    filled = [re.sub(r"\{(\w+)\}", lambda field: str(values[field[1]]), word) for word in TASK["command"]]
    return ["ci.py", *filled[2:]]


def graded_exit(code: int, rows: list[dict]) -> bool:
    """Whether a task's exit `code` says what its `rows` are: its red exit where one is red, else 0."""
    return code == (TASK["redExit"] if any(row["exitCode"] for row in rows) else 0)


def loaded(tmp_path: Path, monkeypatch):
    """tools/armada/ci.py, run from the checkout at `tmp_path`, with no test cache named and none of the
    armada task these tests run in: CI's own environment names the shared test cache, and the task's own
    artifacts (ARMADA_ARTIFACTS), which these runs of the tools must neither read nor write; their own task's
    artifacts under `tmp_path`."""
    module = load("ci", "tools/armada")
    monkeypatch.chdir(tmp_path)
    apart(monkeypatch)
    # Each test's task keeps its artifacts (a stall's record, `stalls.kept`) under its own directory.
    monkeypatch.setenv("ARMADA_ARTIFACTS", str(tmp_path / "artifacts"))
    (tmp_path / "tests").mkdir()
    return module


APART = ("DEW_XLA_CACHE_URL", "DEW_XLA_CACHE_TOKEN", "DEW_XLA_CACHE_READ_TOKEN", "DEW_TEST_CACHE",
         "DEW_CPU_CLASSES", "ARMADA_ARTIFACTS", "DEW_GRADED_RESULT_BASE")
"""What CI's environment names that these tests' runs of its tools must not see (`apart`): the task's own
test cache and artifacts, which a nested run must neither write nor take."""


def apart(monkeypatch) -> None:
    """The environment these tests' runs of CI's tools see: no shared test cache, and none of the armada task
    the tests run in (`loaded`)."""
    for name in APART:
        monkeypatch.delenv(name, raising=False)


def interpreter(root: Path, version: str) -> None:
    """The checkout's `.venv-<version>` python and its py-spy, as the CI image has them: here, this
    interpreter and its environment's."""
    venv = root / f".venv-{version}/bin"
    venv.mkdir(parents=True, exist_ok=True)
    (venv / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (venv / "python").chmod(0o755)
    (venv / "py-spy").symlink_to(Path(sys.executable).with_name("py-spy"))


def written(root: Path, files: dict[str, str]) -> None:
    for name, source in files.items():
        (root / "tests" / name).write_text(source)


def cached(monkeypatch, url: str) -> None:
    """The shared test cache at `url`, as a train's environment names it, its records kept: a suspect's
    word to its own run to keep none (ci.py's `RECORDS`, ops queue/suspect.sh) is no word to the run under
    test, whose records the test reads."""
    monkeypatch.setenv("DEW_XLA_CACHE_URL", url)
    monkeypatch.setenv("DEW_XLA_CACHE_TOKEN", "token")
    monkeypatch.delenv("DEW_RECORDS", raising=False)
    # These tasks simulate different checkouts in one tree. A same-size edit in the same second
    # would let the next branch execute the previous branch's cached module.
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")


def lifetime_task(ci, tmp_path, monkeypatch, cache_worker, files: dict[str, str],
                  sources: dict[str, str], together: bool = False) -> Callable[[], list[bool]]:
    """`files` under tests/ and `sources` under src/ written, run as one 3.12 task with the test cache
    on (`together`: in one pytest, as a census or a coverage run holds several files, else each file in its
    own, as ci.py's `task` runs a task's): whether each test file's row is reused now, in the files'
    order."""
    url, _, _ = cache_worker
    cached(monkeypatch, url)
    written(tmp_path, files)
    (tmp_path / "src").mkdir(exist_ok=True)
    for name, source in sources.items():
        (tmp_path / "src" / name).write_text(source)
    interpreter(tmp_path, "3.12")
    tests = [f"tests/{name}" for name in files if name.startswith("test_")]
    if together:
        ci.tested("3.12", tests, "", tmp_path / "verdict.json", 600.0, "on", ci.session.GRACE,
                  ci.shared("3.12"), {})
    else:
        ci.task("3.12", tests, "", tmp_path / "verdict.json", 600.0)
    rows = json.loads((tmp_path / "verdict.json").read_text())["rows"]
    assert all(row["exitCode"] == 0 for row in rows), rows
    return lambda: reusable_now(ci, tests)


def reusable_now(ci, tests: list[str]) -> list[bool]:
    """Whether each of `tests` would reuse its 3.12 row now."""
    common = ci.shared("3.12")
    return [ci.reused("3.12", name, "", common) is not None for name in tests]


ON_SRC = "import sys\nsys.path.insert(0, 'src')\n"
PASSING = {"test_a.py": "def test_a():\n    pass\n", "test_b.py": "def test_b():\n    pass\n"}


def commit(root: Path, message: str) -> str:
    """Checkout `root`'s changes committed, and the commit's sha: every file at the first, which makes the
    repository, and the tracked and staged changes after, so what a run leaves in the checkout stays out."""
    first = not (root / ".git").exists()
    if first:
        git(root, "init", "-q")
        git(root, "add", "-A")
    git(root, "commit", "-qm" if first else "-qam", message)
    return git(root, "rev-parse", "HEAD").strip()


def armada_task(ci, monkeypatch, out: Path, policy: str = "on", target: float = 300.0,
                census: bool = False, timings: dict | None = None) -> list[dict]:
    """The 3.12 tasks the plan makes under DEW_TEST_CACHE=`policy` for tasks of `target` seconds, from
    armada's `timings` (none by default), the census's with `census` (`plan --census`), each run as armada
    starts it: .armada.json's command filled from its plan entry, in .armada.json's environment, which the
    plan's DEW_TEST_CACHE is not part of. Their rows, in the plan's order."""
    # Run in an environment holding every pin its checkout names, as one built at that checkout does: a
    # scratch checkout's pins name payloads no store holds, and fetching them is no part of what these show.
    monkeypatch.setattr(ci.digests.fetched, "absent", lambda root: {})
    monkeypatch.setenv("DEW_TEST_CACHE", policy)
    entries = [entry for entry in ci.plan(target, timings or {}, census=census) if entry["python"] == "3.12"]
    monkeypatch.delenv("DEW_TEST_CACHE")
    rows = []
    for entry in entries:
        monkeypatch.setattr(sys, "argv", task_argv(entry, out))
        code = ci.main()
        written = json.loads(out.read_text())["rows"]
        # Its exit says whether a row it wrote is red (.armada.json's task.redExit), and nothing else.
        assert graded_exit(code, written)
        rows += written
    return rows


def cached_checkout(ci, root: Path, monkeypatch, cache_worker) -> Path:
    """Checkout `root` run by 3.12 tasks on one CPU class against the shared test cache, and where their
    verdict is written: beside the checkout's entries, not among them (the checkout's own directory is an
    input)."""
    interpreter(root, "3.12")
    url, _, _ = cache_worker
    monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: "GenuineIntel-6-143")
    cached(monkeypatch, url)
    (root / ".verdict").mkdir()
    return root / ".verdict/verdict.json"


def dealt(ci, monkeypatch) -> None:
    """A plan's lookups dealt over processes, two rows being enough for two, as a train's are over a node's
    CPUs: whatever quota the test's task has."""
    monkeypatch.setattr(ci.planning, "EACH_AT_ONCE", 1)
    monkeypatch.setattr(ci.digests.host().cgroups(), "usable_cpus", lambda **_: 4)


def fetcher(root: Path, *, due: bool = False) -> Path:
    """A stand-in tools/fetched_fixtures.py under `root`: its fetch records that it ran, and with `due`
    refuses as the real one does a pin whose upload is due."""
    (root / "tools").mkdir(exist_ok=True)
    (root / "tools/fetched_fixtures.py").write_text(
        "import sys, time\nfrom pathlib import Path\n"
        "assert sys.argv[1:] == ['fetch']\n"
        "Path('fetched').write_text(str(time.monotonic()))\n"
        + ("raise SystemExit('x.npz: pinned with no revision: its upload is due')\n" if due else ""))
    return root / "fetched"


def gpu_driver(root: Path, monkeypatch) -> None:
    """nvidia-smi as the driver answers it, first on PATH, for a GPU that gives a process 80 GiB: 82,488 MiB
    in all, of which its driver keeps 568."""
    tools = root / "bin"
    tools.mkdir()
    (tools / "nvidia-smi").write_text(
        "#!/bin/sh\ncase \"$*\" in *memory.total,memory.reserved*) echo '82488, 568';; "
        "*memory.total*) echo 82488;; *) echo 81920;; esac\n")
    (tools / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")


LANE_TEST = ("import os, subprocess, sys, time\n"
             "from pathlib import Path\n"
             "def test_runs():\n"
             "    began = time.monotonic()\n"
             "    time.sleep(1)\n"
             "    share = os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION']\n"
             "    grown = os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE', 'true')\n"
             "    threads = os.environ.get('OMP_NUM_THREADS', 'all')\n"
             "    Path(f'threads-{Path(__file__).stem}').write_text(threads)\n"
             "    ran = Path(f'ran-{Path(__file__).stem}-{os.getpid()}')\n"
             "    ran.write_text(f'{share} {began} {time.monotonic()} {grown}')\n")
"""A GPU lane's test file standing in: it records the share it was given, when it ran and whether its pool
grows."""


def gpu_lane_at(root: Path, monkeypatch, url: str, files: int) -> list[str]:
    """A GPU lane's machine at `root`: the test cache at `url`, half of one 80 GiB GPU, its session growing
    every job's pool as a GPU node's does (its session's settings), and `files` test files of `LANE_TEST`.
    Their names."""
    cached(monkeypatch, url)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    gpu_driver(root, monkeypatch)
    names = [f"tests/test_file_{index}.py" for index in range(files)]
    for name in names:
        (root / name).write_text(LANE_TEST)
    return names


def cached_runs(ci, root: Path, monkeypatch, cache_worker) -> Callable[[], int]:
    """The checkout's one 3.12 task, run green on one CPU class against the shared test cache as armada
    starts it (`armada_task`) under the cache's policy (`cached_checkout`): each call, how many times its
    test has run, which it counts in `runs`."""
    verdict = cached_checkout(ci, root, monkeypatch, cache_worker)

    def run(policy: str = "on") -> int:
        rows = armada_task(ci, monkeypatch, verdict, policy)
        assert [row["exitCode"] for row in rows] == [0]
        return len((root / "runs").read_text())

    return run


def cached_cgroup_checkout(
    ci, root: Path, monkeypatch, cache_worker, files: dict[str, str],
    *, cgroup: dict[str, str] | None = None,
) -> tuple[Path, Path | None]:
    """Write `files`, open a cached checkout pinned to Intel family 6 model 143 with `ci.READ_TOKEN`
    set, and optionally populate `DEW_CGROUP_ROOT` with `cgroup`."""
    written(root, files)
    out = cached_checkout(ci, root, monkeypatch, cache_worker)
    config = json.loads((ROOT / ".armada.json").read_text())
    config["task"]["cpu"] = {"vendor": "GenuineIntel", "family": 6, "model": 143}
    Path(".armada.json").write_text(json.dumps(config))
    monkeypatch.setenv(ci.READ_TOKEN, "token")
    if cgroup is None:
        return out, None
    parent = root / ".cgroup"
    parent.mkdir()
    monkeypatch.setenv("DEW_CGROUP_ROOT", str(parent))
    for name, text in cgroup.items():
        (parent / name).write_text(text)
    return out, parent
