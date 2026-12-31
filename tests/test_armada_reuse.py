"""Dew's CI on armada (tools/armada/ci.py) reusing a test file's green row: the plan reads the shared test
cache with its read token, keeps the files whose rows ran green on exactly these inputs, spreads their
lookups over tasks of the target's, and a task reuses each kept row it finds fresh and runs the rest; the
inputs a row is keyed by, which a planner's clean checkout and a task's carried one read alike."""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.parse
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest
from armada_support import (
    ROOT,
    armada_task,
    cached_cgroup_checkout,
    cached_checkout,
    dealt,
    graded_exit,
    loaded,
    task_argv,
    written,
)


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


def computed(ci, place: Path, monkeypatch) -> str:
    """What this host, left as the last of these machines of one CPU model, names as computing its rows: each
    what its kernel offers, its first data cache's size and the XLA_FLAGS its task is given, of which the
    machine XLA compiles for, its flag's last value, names another, and no other setting of the tests'."""
    host, named = ci.digests.host(), []
    for name in ("CPUINFO", "L1D"):
        monkeypatch.setattr(host, name, place / name)
    isa = "--xla_cpu_max_isa={}".format
    for offered, cache, flags in (
            ("fpu avx2 fma avx512f", "32K", ""), ("avx2 fma", "48K", ""),
            ("avx2 fma", "32K", f"{isa('AVX')} {isa('AVX2')}"),
            ("avx2 fma", "32K", f"{isa('AVX2')} {isa('AVX')}"),
            ("avx2 fma", "32K", "--xla_cpu_enable_fast_math=true"), ("ibrs avx2 fma", "32K", "")):
        host.CPUINFO.write_text(
            f"vendor_id : AuthenticAMD\ncpu family : 25\nmodel : 17\nflags : {offered}\n")
        host.L1D.write_text(cache)
        monkeypatch.setenv("XLA_FLAGS", flags)
        named.append(host.arithmetic())
    monkeypatch.setenv("JAX_DEFAULT_MATMUL_PRECISION", "tensorfloat")
    named.append(host.arithmetic())
    monkeypatch.delenv("JAX_DEFAULT_MATMUL_PRECISION")
    assert len(set(named)) == 4 and len({named[2], *named[4:]}) == 1
    return named[-1]


def test_a_row_that_read_a_limit_is_reused_where_it_reads_that_limit_and_a_uniform_memory_limit_at_plan_time(
        ci, tmp_path, monkeypatch, cache_worker):
    """A row whose tests read their cgroup's limits is reused only on its actual placement: a planner, which
    reads no destination's limit, defers it (`placement_deferred`), a stale exact-token lookup finds none,
    and a task under another CPU quota runs it again, then reuses its new green. A runner declaring
    `DEW_UNIFORM_LIMITS=limit:memory` lets memory-only records hit at plan time while keeping `limit:cpu`
    deferred and still invalidating if `memory.max` changes. A row names what computed it: machines of one
    CPU model that offer other vector instructions or another data cache are others, as is one task given
    another instruction set to compile for, but not one given the suite's own. A reused row is none of its
    reader's."""
    # The runner this test runs on declares its own.
    monkeypatch.delenv("DEW_UNIFORM_LIMITS", raising=False)
    mem_file, cpu_file = "tests/test_mem_env.py", "tests/test_cpu_env.py"
    out, cgroup = cached_cgroup_checkout(
        ci, tmp_path, monkeypatch, cache_worker,
        {
            "test_mem_env.py": "import os\nfrom pathlib import Path\n"
                               "def test_mem():\n"
                               "    assert (Path(os.environ['DEW_CGROUP_ROOT'])/'memory.max').read_bytes()\n",
            "test_cpu_env.py": "import os\nfrom pathlib import Path\n"
                               "def test_cpu():\n"
                               "    assert (Path(os.environ['DEW_CGROUP_ROOT'])/'cpu.max').read_bytes()\n",
        },
        cgroup={"memory.max": "max\n", "cpu.max": "100000 100000\n"},
    )
    assert cgroup is not None
    ci.task("3.12", [mem_file], "", out, 120)
    ci.task("3.12", [cpu_file], "", out, 120)
    common = ci.shared("3.12")
    assert ci.reused("3.12", cpu_file, "", common) is not None
    # A stale exact-token lookup bundle is not the execution placement for this new sensitive record.
    stale_token = ("GenuineIntel-6-143", "a" * 64)
    assert ci.reused("3.12", cpu_file, "", common, kept=stale_token, replacement=True) is None
    both = [(mem_file, ""), (cpu_file, "")]
    impact: dict = {}
    assert not ci.reusable("3.12", both, common, {}, impact=impact)
    assert sorted(impact["placement_deferred"]) == [f"3.12:{cpu_file}", f"3.12:{mem_file}"]
    monkeypatch.setenv("DEW_UNIFORM_LIMITS", "limit:memory")
    impact = {}
    kept = ci.reusable("3.12", both, common, {}, impact=impact)
    assert list(kept) == [(mem_file, "")]
    assert impact["placement_deferred"] == [f"3.12:{cpu_file}"]
    # Rows enough for several processes, each forked with this one's names as they stand, say the same.
    said: list = []
    for processes in (False, True):
        with monkeypatch.context() as asked:
            if processes:
                dealt(ci, asked)
            missed, changed, impact = {}, {}, {}
            found = ci.reusable("3.12", both, common, missed, changed, impact=impact)
        said.append((found, missed, changed, impact))
    assert said[0] == said[1] and said[1][0] == kept and said[1][1]
    held_cls, held_key = kept[(mem_file, "")].split(":", 1)
    assert ci.reused("3.12", mem_file, "", common, kept=(held_cls, held_key)) is not None
    # The machine's whole memory stated as a limit, as a container that is its machine states it, is none.
    (cgroup / "memory.max").write_text(f"{os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')}\n")
    assert ci.reusable("3.12", [(mem_file, "")], common, {}) == kept
    # A genuine memory limit change must still miss both planner reuse and kept-token validation.
    (cgroup / "memory.max").write_text("4294967296\n")
    assert not ci.reusable("3.12", [(mem_file, "")], common, {})
    assert ci.reused("3.12", mem_file, "", common, kept=(held_cls, held_key)) is None
    # Under another CPU quota the task runs the row again, and reuses that green from then on.
    monkeypatch.delenv("DEW_UNIFORM_LIMITS")
    (cgroup / "cpu.max").write_text("139000 100000")
    here = computed(ci, tmp_path, monkeypatch)
    ci.task("3.12", [cpu_file], "", out, 120)
    fresh, = json.loads(out.read_text())["rows"]
    assert fresh["exitCode"] == 0 and not fresh.get("cached") and fresh["arithmetic"] == here
    ci.task("3.12", [cpu_file], "", out, 120)
    same, = json.loads(out.read_text())["rows"]
    assert same["exitCode"] == 0 and same["cached"] and "arithmetic" not in same


def test_a_task_its_cached_row_and_a_targeted_run_name_the_same_tests_a_cpu_can_run(
        ci, tmp_path, monkeypatch, cache_worker):
    """A task's row, the same row reused, and ci.py's targeted run each name the tests a CPU can run, those
    that need another device and those skipped, alike (tools/armada/eligibility.py)."""
    mix_file = "tests/test_skip_elig.py"
    out, _ = cached_cgroup_checkout(ci, tmp_path, monkeypatch, cache_worker, {
        "test_skip_elig.py": (
            "import pytest\n"
            "def test_ok(): pass\n"
            "def test_skip_cpu(): pytest.skip('needs 8 devices')\n"
            "@pytest.mark.gpu\n"
            "def test_skip_gpu(): pytest.skip('gpu only')\n"
            "@pytest.mark.tpu\n"
            "def test_skip_tpu(): pytest.skip('tpu only')\n"
            "@pytest.mark.parametrize('devs', [1, 8])\n"
            "def test_param(devs):\n"
            "    if devs == 8: pytest.skip('needs 8 devices')\n"
        ),
    })
    ci.task("3.12", [mix_file], "", out, 120)
    fresh_mix, = json.loads(out.read_text())["rows"]
    want_cpu = [
        f"{mix_file}::test_ok",
        f"{mix_file}::test_param[1]",
        f"{mix_file}::test_param[8]",
        f"{mix_file}::test_skip_cpu",
    ]
    want_dev = [f"{mix_file}::test_skip_gpu", f"{mix_file}::test_skip_tpu"]
    want_skip = [f"{mix_file}::test_param[8]", f"{mix_file}::test_skip_cpu", *want_dev]
    assert not fresh_mix.get("cached") and fresh_mix["cpu_eligible"] == want_cpu
    assert fresh_mix["device_only"] == want_dev and fresh_mix["skipped"] == want_skip
    ci.task("3.12", [mix_file], "", out, 120)
    cached_mix, = json.loads(out.read_text())["rows"]
    assert cached_mix["cached"] and cached_mix["cpu_eligible"] == want_cpu
    assert cached_mix["device_only"] == want_dev and cached_mix["skipped"] == want_skip
    elig_path = tmp_path / "targeted-elig.json"
    monkeypatch.setenv("DEW_SKIP_ELIGIBILITY", str(elig_path))
    assert ci.running.targeted("3.12", [mix_file], tmp_path / "targeted-full.xml") == 0
    full_elig = json.loads(elig_path.read_text())
    assert full_elig["cpu_eligible"] == want_cpu and full_elig["device_only"] == want_dev
    assert full_elig["skipped_nodes"] == want_skip
    elig_path.unlink()
    assert ci.running.targeted("3.12", ["-m", "tpu", mix_file], tmp_path / "targeted-tpu.xml") == 0
    tpu_elig = json.loads(elig_path.read_text())
    assert tpu_elig["cpu_eligible"] == [] and tpu_elig["device_only"] == [f"{mix_file}::test_skip_tpu"]
    assert tpu_elig["skipped_nodes"] == [f"{mix_file}::test_skip_tpu"]
    elig_path.unlink()
    # A targeted run takes an installed plugin's option too, as a drawn test's replay does.
    assert ci.running.targeted(
        "3.12", ["--junitprefix=custom", "--hypothesis-seed=0", f"{mix_file}::test_param"],
        tmp_path / "targeted-param.xml",
    ) == 0
    param_elig = json.loads(elig_path.read_text())
    assert param_elig["cpu_eligible"] == [f"{mix_file}::test_param[1]", f"{mix_file}::test_param[8]"]
    assert param_elig["device_only"] == []
    assert param_elig["skipped_nodes"] == [f"{mix_file}::test_param[8]"]


def planned_checkout(ci, root: Path, monkeypatch, cache_worker,
                     *pinned: str) -> tuple[Path, Callable[[], list[str]]]:
    """Three 3.12 test files, each weighing about a task of its own, run green on CPU class
    GenuineIntel-6-143 against the shared test cache (`cached_checkout`), in a checkout whose .armada.json
    pins its tasks to `pinned` (vendor-family-model, one or several), with the cache's read token: where
    their verdict is written, and the plan's 3.12 entries' files, each entry's sorted."""
    verdict = cached_checkout(ci, root, monkeypatch, cache_worker)
    classes = [{"vendor": vendor, "family": int(family), "model": int(model)}
               for vendor, family, model in (each.split("-") for each in pinned)]
    config = json.loads((ROOT / ".armada.json").read_text())
    config["task"]["cpu"] = classes[0] if len(classes) == 1 else classes
    if not classes:
        del config["task"]["cpu"]
    (root / ".armada.json").write_text(json.dumps(config))
    names = ("a", "b", "c")
    written(root, {f"test_{name}.py": "from pathlib import Path\n"
                                     f"def test_{name}():\n"
                                     f"    with Path('runs-{name}').open('a') as runs: runs.write('x')\n"
                   for name in names})
    (root / "tests/test_durations.json").write_text(json.dumps(
        {f"tests/test_{name}.py::test_{name}": 250.0 for name in names}))
    monkeypatch.setenv("DEW_XLA_CACHE_READ_TOKEN", "token")

    def planned() -> list[str]:
        return sorted(" ".join(sorted(ci.kept_of(entry["tests"].split())[0])) for entry in ci.plan(300.0, {})
                      if entry["python"] == "3.12")

    return verdict, planned


def test_a_run_plans_only_the_files_whose_inputs_changed_and_its_verdict_names_every_file(
        ci, tmp_path, monkeypatch, cache_worker):
    """The plan reads the test cache with its read token: the files whose rows ran green on exactly these
    inputs, on the class .armada.json pins the tasks to, share one task, which looks each row up again in
    its container, and only a changed file plans a task of its own, so containers scale with the change;
    the verdict still names every file, the unchanged ones' rows reused (a lane
    run with most files unchanged booted a container a task, each exiting after a lookup). The plan's
    checkout, clean, keys rows as the task's does, though the task's held an editable install's metadata
    under src/ (setuptools' dewml.egg-info) and a fetched fixture's payload, which the planner never
    downloads: a build's output is no input, and a fetched payload is keyed by the digest its manifest pins
    (a one-file change planned 493 tasks, as the planner's src/ listing and walk lacked them)."""
    verdict, planned = planned_checkout(ci, tmp_path, monkeypatch, cache_worker, "GenuineIntel-6-143")
    assert planned() == ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py"]
    payload = tmp_path / "tests/fixtures/model.npz"
    payload.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "tests/fixtures/model.npz.fetched.json").write_text(json.dumps({"sha256": "ab" * 32}))
    built = tmp_path / "src/dewml.egg-info"
    built.mkdir(parents=True)
    (built / "PKG-INFO").write_text("Name: dewml\n")
    payload.write_bytes(b"payload")
    rows = armada_task(ci, monkeypatch, verdict)
    assert len(rows) == 3 and all(row["exitCode"] == 0 for row in rows)
    payload.unlink()
    shutil.rmtree(built)
    (tmp_path / "tests/test_c.py").write_text((tmp_path / "tests/test_c.py").read_text() + "\nCHANGED = 1\n")
    assert planned() == ["tests/test_a.py tests/test_b.py", "tests/test_c.py"]
    impact: dict = {}
    proved: dict = {}
    ci.plan(300.0, {}, key_impact=impact, proved=proved)
    ordinary = impact["3.12"]
    assert (ordinary["kept"], ordinary["planned"], ordinary["observed"]) == (2, 3, 2)
    assert ordinary["missed_by_file"]["tests/test_c.py"] == 1
    own = {"tests/test_a.py", "tests/test_b.py", "tests/test_c.py"}
    assert own.isdisjoint(ordinary["universal_files"])
    # The rows it kept, as a lookup of each finds it.
    assert proved == {f"3.12:{name}": ci.reused("3.12", name, "", ci.shared("3.12"))
                      for name in ("tests/test_a.py", "tests/test_b.py")}
    rows = armada_task(ci, monkeypatch, verdict)
    assert sorted(row["name"] for row in rows) == ["3.12:tests/test_a.py", "3.12:tests/test_b.py",
                                                   "3.12:tests/test_c.py"]
    assert [len((tmp_path / f"runs-{name}").read_text()) for name in ("a", "b", "c")] == [1, 1, 2]


def test_a_plan_reads_and_parses_each_python_file_once_and_none_its_commits_or_mainlines_table_holds(
        ci, tmp_path, monkeypatch, cache_worker):
    """Over every Python's rows and sites, what all of them share, and the processes their lookups are dealt
    to: a plan reuses the rows whose inputs stand and plans the changed one, and parses its text alone."""
    verdict, planned = planned_checkout(ci, tmp_path, monkeypatch, cache_worker, "GenuineIntel-6-143")
    shared = next(path for path in ci.SHARED if path.startswith("src/") and path.endswith(".py"))
    (tmp_path / shared).parent.mkdir(parents=True, exist_ok=True)
    for at in range(16):
        (tmp_path / f"src/m{at}.py").write_text(f"def f():\n    return {at}\n")
    shutil.copy(ROOT / shared, tmp_path / shared)
    assert len(ci.PYTHONS) > 1
    log = tmp_path / "work"

    def noted(kind: str, does: Callable) -> Callable:
        def doing(*given):
            with log.open("a") as said:
                said.write(f"{kind} {given[-1]}\n")
            return does(*given)
        return doing

    monkeypatch.setattr(ci.digests, "compiled", noted("parsed", ci.digests.compiled))
    monkeypatch.setattr(Path, "read_bytes", noted("read", Path.read_bytes))

    def plan(commit: str, mainline: str) -> tuple[list[str], dict[str, int]]:
        monkeypatch.setattr(ci.run_keys, "head_commit", lambda: commit)
        monkeypatch.setenv(ci.run_keys.records.MAINLINE, mainline)
        monkeypatch.setattr(ci.digests, "DIGESTS", {})
        log.write_text("")
        entries = planned()
        done = Counter(log.read_text().splitlines())
        of_shared.append((done[f"read {shared}"], done[f"parsed {shared}"]))
        return entries, Counter({line: count for line, count in done.items()
                                 if re.fullmatch(r"\w+ (tests/test_\w|src/m\d+)\.py", line)})

    of_shared: list[tuple[int, int]] = []
    head, tip = "a" * 40, "b" * 40
    names = [*(f"tests/test_{name}.py" for name in "abc"), *(f"src/m{at}.py" for at in range(16))]
    assert plan(head, head) == ([f"tests/test_{name}.py" for name in "abc"],
                                {f"{kind} {name}": 1 for kind in ("read", "parsed") for name in names})
    armada_task(ci, monkeypatch, verdict)
    (tmp_path / "tests/test_c.py").write_text((tmp_path / "tests/test_c.py").read_text() + "\nCHANGED = 1\n")
    reads = {f"read {name}": 1 for name in names}
    reused = ["tests/test_a.py tests/test_b.py", "tests/test_c.py"]
    assert plan(tip, head) == (reused, {**reads, "parsed tests/test_c.py": 1})
    assert plan(tip, head) == (reused, reads)
    assert of_shared == [(1, 1), (1, 0), (1, 0)]


REFUSED = 7
"""The exit status of a plan's stand-in whose failed process failed it."""


def test_a_plans_processes_need_no_descriptor_each_and_one_that_fails_fails_the_plan():
    """A machine has 360 CPUs, and a process may open 1,024 files: three each were past that."""
    script = f"""import resource, sys
sys.path.insert(0, {str(ROOT / "tools" / "armada")!r})
import ci
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
ci.digests.host().cgroups().usable_cpus = lambda **_: 360
rows = [(str(row), "") for row in range(1440)]
assert sum(len(some) for some, in ci.planning._over_processes(lambda some: (some,), rows)) == len(rows)
def failing(some):
    assert ("7", "") not in some
    return (some,)
try:
    ci.planning._over_processes(failing, rows)
except RuntimeError:
    sys.exit({REFUSED})
"""
    ran = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert ran.returncode == REFUSED, ran.stderr


@pytest.mark.parametrize("call", ["fork", "waitid"])
def test_a_plan_interrupted_as_a_process_begins_or_ends_ends_them_all_and_as_an_interrupt(call):
    """The interrupt comes as `call`, of a process made or of one found ended, returns to the plan."""
    script = f"""import os, signal, sys, time
sys.path.insert(0, {str(ROOT / "tools" / "armada")!r})
import ci
ci.digests.host().cgroups().usable_cpus = lambda **_: 8
called, plan = os.{call}, os.getpid()
def interrupted(*given):
    if (found := called(*given)) and os.getpid() == plan:
        os.kill(plan, signal.SIGINT)
    return found
os.{call} = interrupted
try:
    ci.planning._over_processes(lambda some: (time.sleep(0 if some[0][0] == "0" else 600),),
                                [(str(row), "") for row in range(32)])
except KeyboardInterrupt:
    try:
        os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        sys.exit({REFUSED})
"""
    ran = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert ran.returncode == REFUSED, ran.stderr


@pytest.mark.parametrize("ends", ["os.fork = interrupted", "looked = unheard"])
def test_a_plans_process_ends_where_it_stands_and_never_as_the_plan(ends):
    """An interrupt of the whole process group finds a new process before it runs its own code, and a lookup's
    error finds the log's reader gone: raised in the process, either came out in the plan's code, which killed
    the others and took their answers' directory away."""
    script = f"""import os, signal, sys
sys.path.insert(0, {str(ROOT / "tools" / "armada")!r})
import ci
ci.digests.host().cgroups().usable_cpus = lambda **_: 4
forked, plan, made = os.fork, os.getpid(), []
def interrupted():
    made.append(child := forked())
    if child == 0 and len(made) == 1:
        os.kill(os.getpid(), signal.SIGINT)
    return child
def looked(some):
    return (len(some),)
def unheard(some):
    gone, told = os.pipe()
    os.close(gone)
    sys.stderr = open(told, "w")
    raise OSError("a lookup's")
{ends}
try:
    ci.planning._over_processes(looked, [(str(row), "") for row in range(16)])
except BaseException as error:
    print(type(error).__name__, os.getpid() == plan, flush=True)
"""
    ran = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert ran.stdout.split() == ["RuntimeError", "True"], ran.stdout + ran.stderr


@pytest.mark.parametrize(("store", "width"), [("file:///nowhere", 16), ("http://127.0.0.1:9", 4)],
                         ids=["files", "the Worker"])
def test_a_plan_looks_as_many_rows_up_at_once_as_its_store_answers_best(ci, monkeypatch, store, width):
    """One process's lookups, each of which waits here until `width` are under way."""
    monkeypatch.setenv(ci.READ_TOKEN, "token")
    monkeypatch.setenv("DEW_XLA_CACHE_URL", store)
    monkeypatch.setenv("DEW_CPU_CLASSES", "AuthenticAMD-25-17")
    monkeypatch.setattr(ci.digests.host().cgroups(), "usable_cpus", lambda **_: 1)
    under_way = threading.Barrier(width, timeout=20)
    looked_up: list[tuple[str, str]] = []

    def waits(_, name, group, *given, **__) -> None:
        under_way.wait()
        looked_up.append((name, group))
        given[4].append("no record")

    monkeypatch.setattr(ci, "green_record", waits)
    rows = [(f"tests/test_{at:02}.py", "") for at in range(2 * width)]
    assert ci.reusable("3.12", rows, "common", {}) == {}
    assert sorted(looked_up) == rows


def test_an_inactive_cpu_class_listed_first_never_masks_the_active_class_miss_cause(
        ci, tmp_path, monkeypatch, cache_worker):
    """When .armada.json or CLASSES lists an inactive CPU class ahead of the serving class, an edited
    file's miss still reports the active class's changed input rather than the inactive class's missing
    shared epoch, and asks the store no more than which classes the row ran on and, of each, for its last
    run, a green one of the row's inputs as they are and main's own."""
    assert ci.CLASSES[0] == "GenuineIntel-6-106"
    verdict, _ = planned_checkout(ci, tmp_path, monkeypatch, cache_worker,
                                  "AuthenticAMD-25-17", "GenuineIntel-6-143")
    armada_task(ci, monkeypatch, verdict)
    (tmp_path / "tests/test_c.py").write_text((tmp_path / "tests/test_c.py").read_text() + "\nCHANGED = 1\n")
    common = ci.shared("3.12")
    missed: dict[str, int] = {}
    changed: dict[str, float] = {}
    impact: dict = {}
    _, _, seen = cache_worker
    seen.clear()
    kept = ci.reusable("3.12", [("tests/test_a.py", ""), ("tests/test_b.py", ""), ("tests/test_c.py", "")],
                       common, missed, changed, impact=impact)
    assert len([path for path in seen if "/test_c.py/" in urllib.parse.unquote(path)]) <= 4
    assert sorted(kept) == [("tests/test_a.py", ""), ("tests/test_b.py", "")]
    assert missed == {ci.records.MISSED["inputs"]: 1}
    assert impact["missed_by_file"] == {"tests/test_c.py": 1}
    assert any(part.startswith("tests/test_c.py") for part in changed)
    assert "shared: unrecorded" not in changed


def test_a_row_green_on_a_runner_class_ci_lands_on_is_reused_where_no_class_is_pinned(
        ci, tmp_path, monkeypatch, cache_worker):
    """Where .armada.json pins no class, a row is looked up on every class CI's tasks land on (`CLASSES`), the
    GitHub runners' its stateless shards run on among them: rows green on such a runner's class are reused,
    where a class missing there would have them run again every train."""
    verdict, planned = planned_checkout(ci, tmp_path, monkeypatch, cache_worker)
    monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: "GenuineIntel-6-207")
    armada_task(ci, monkeypatch, verdict)
    # One task holding the three kept rows, none run again.
    assert planned() == ["tests/test_a.py tests/test_b.py tests/test_c.py"]


def test_a_kept_task_runs_a_stale_row_only_within_its_deadline_and_says_the_rest_stale_not_run(
        ci, tmp_path, monkeypatch, cache_worker):
    """Misses fit both a task's cold budget together and its remaining deadline individually.
    A larger set replays in parallel while the hits stay green."""
    verdict, _ = planned_checkout(ci, tmp_path, monkeypatch, cache_worker, "GenuineIntel-6-143")
    _, _, seen = cache_worker
    names = "cde"
    written(tmp_path, {"test_c.py": "from pathlib import Path\n" + "".join(
        f"def test_{name}():\n    Path('runs-{name}').write_text('x')\n" for name in names)})
    groups = " ".join(f"tests/test_c.py#{index}/3@GenuineIntel-6-143:0000" for index in (1, 2, 3))

    def kept_task(seconds: float, deadline: int) -> list[tuple[str, int, str | None]]:
        (tmp_path / "tests/test_durations.json").write_text(json.dumps(
            {f"tests/test_c.py::test_{name}": seconds for name in names}))
        monkeypatch.setattr(sys, "argv", ["ci.py", "task", "--python=3.12", f"--tests={groups}",
                                          f"--out={verdict}", "--cache=on", f"--deadline={deadline}"])
        seen.clear()
        code = ci.main()
        rows = json.loads(verdict.read_text())["rows"]
        # Its red exit where a row it wrote is red (a stale one not run), as task.redExit reads it.
        assert graded_exit(code, rows)
        return [(row["name"], row["exitCode"], row.get("kind")) for row in rows]

    stale = [(f"3.12:tests/test_c.py#{index}/3", 1, ci.STALE) for index in (1, 2, 3)]
    assert kept_task(100.0, 60) == stale
    assert kept_task(ci.planning.wall_budget() / 2, int(ci.session.DEADLINE)) == stale
    assert not any((tmp_path / f"runs-{name}").exists() for name in names)
    assert any("tests/test_c.py/1-of-3" in path for path in seen)
    # A hit in the same bundle takes no cold budget. The two remaining misses fit exactly.
    assert ci.task("3.12", groups.split()[:1], "", verdict, 600) == 0
    assert kept_task(ci.planning.wall_budget() / 2, 600) == [
        (f"3.12:tests/test_c.py#{index}/3", 0, None) for index in (1, 2, 3)]
    assert sum("cached" in row for row in json.loads(verdict.read_text())["rows"]) == 1
    assert all((tmp_path / f"runs-{name}").exists() for name in names)
    # A test the record lacks keys with its group: failing it runs red; passing, it runs once then is kept.
    source = (test_c := tmp_path / "tests/test_c.py").read_text()
    test_c.write_text(source + "def test_f():\n    assert False\n")
    assert sorted(code for _, code, _ in kept_task(0.5, 600)) == [0, 0, 1]
    test_c.write_text(source + "def test_f():\n    Path('runs-f').open('a').write('x')\n")
    assert [code for _ in range(2) for _, code, _ in kept_task(0.5, 600)] == [0] * 6
    assert (tmp_path / "runs-f").read_text() == "x"


def flaky_row(root: Path) -> tuple[Path, str]:
    """tests/test_a.py made flaky: red where FAIL is set, its red run executing a unit its green runs never do
    (src/flaky.py's `failing`), so the red's executed set, and key, are its own: the file and its text."""
    (root / "src").mkdir(exist_ok=True)
    (root / "src/flaky.py").write_text("def failing():\n    raise AssertionError('flaky')\n")
    flaky = ("import os, sys\nfrom pathlib import Path\nsys.path.insert(0, 'src')\nimport flaky\n"
             "def test_a():\n"
             "    with Path('runs-a').open('a') as runs: runs.write('x')\n"
             "    if os.environ.get('FAIL'):\n        flaky.failing()\n")
    (root / "tests/test_a.py").write_text(flaky)
    return root / "tests/test_a.py", flaky


class Cancelled(BaseException):
    """A task ended from outside: nothing it would have done next is done."""


def agent_publishes(stored: dict[str, bytes], artifacts: Path) -> int:
    """How many records the node's agent publishes of what an ended task left it, none over one kept."""
    left = [path for path in (artifacts / "compile-cache-outbox").rglob("*") if path.is_file()]
    for path in left:
        stored.setdefault(f"/{path.relative_to(artifacts / 'compile-cache-outbox')}", path.read_bytes())
        path.unlink()
    return len(left)


def controller_begins(stored: dict[str, bytes], rows: list[dict]) -> None:
    """trainci's controller answering each red's request: the epoch it named begun after earlier reds."""
    for asked in (each for row in rows for each in row["pending_revocations"]):
        before = json.loads(stored["/" + asked["key"]])
        stored["/" + asked["key"]] = json.dumps({
            "epoch": asked["epoch"], "base": before.get("base") or before["epoch"],
            "reds": [*before.get("reds", ()), asked["epoch"]]}).encode()


def evidence_in(stored: dict[str, bytes]) -> dict[str, bytes]:
    """What each red kept of its inputs, by its record's key."""
    return {key: body for key, body in stored.items() if "-reds/" in key}


def flaky_red(ci, monkeypatch, stored: dict[str, bytes], verdict: Path, writer: str) -> None:
    """`flaky_row`'s row run red, its epoch begun by `writer`: the red is told before anything it ran on is
    read, its request with it, and what it ran on is kept by its epoch: sent by its task, whether or not it
    could leave it for its node's agent, or, for a task cancelled before that, published by the agent."""
    artifacts = verdict.parent / ("full" if writer.endswith("full") else "artifacts")
    if writer.endswith("full"):
        artifacts.write_text("no directory: nothing is written beneath it")
    monkeypatch.setenv("ARMADA_ARTIFACTS", str(artifacts))
    monkeypatch.setenv("FAIL", "1")
    verdict.unlink()
    if writer != "task":
        monkeypatch.setenv("DEW_REQUIRED_OUTBOX_STORE", os.environ["DEW_XLA_CACHE_URL"])
        monkeypatch.setenv("DEW_OUTBOX_EPOCHS", "1")
        monkeypatch.setenv("DEW_COMPILE_OUTBOX_STORE", os.environ["DEW_XLA_CACHE_URL"])
    epochs = {key: body for key, body in stored.items() if "-epochs/" in key}
    write, told, kept = ci.running.write_verdict, [], evidence_in(stored)

    def writing(out: Path, rows: list[dict]) -> None:
        # What the agent reads of an attempt ended from here on.
        if not told and any(row["exitCode"] for row in rows):
            told.append(json.loads(json.dumps(rows)))
            read.setattr(ci.run_keys.followed, "recorded", recorded)
        write(out, rows)

    def cancelled(*args, **named) -> None:
        raise Cancelled

    def unread(*args, **named) -> None:
        raise AssertionError("a red's inputs are read before its verdict is written")

    recorded = ci.run_keys.followed.recorded
    with monkeypatch.context() as read, monkeypatch.context() as patched:
        read.setattr(ci.run_keys.followed, "recorded", unread)
        patched.setattr(ci.running, "write_verdict", writing)
        if writer.endswith("cancelled"):
            patched.setattr(ci.run_keys, "kept_evidence", cancelled)
            with pytest.raises(Cancelled):
                armada_task(ci, monkeypatch, verdict, policy="off")
            rows = json.loads(verdict.read_text())["rows"]
            assert evidence_in(stored) == kept and agent_publishes(stored, artifacts) == 1
        else:
            rows = armada_task(ci, monkeypatch, verdict, policy="off")
            assert [row["exitCode"] for row in rows] == [1, 0, 0]
            # Its own upload was taken, so nothing is left for the agent to send again.
            assert agent_publishes(stored, artifacts) == 0
    assert rows[0]["exitCode"] == 1 and len(evidence_in(stored)) == len(kept) + 1
    if writer != "task":
        assert {key: body for key, body in stored.items() if "-epochs/" in key} == epochs
        assert [row["pending_revocations"] for row in told[0]] == [rows[0]["pending_revocations"]]
        controller_begins(stored, rows[:1])
        for name in ("DEW_OUTBOX_EPOCHS", "DEW_REQUIRED_OUTBOX_STORE", "DEW_COMPILE_OUTBOX_STORE"):
            monkeypatch.delenv(name)
    monkeypatch.delenv("FAIL")


@pytest.mark.parametrize("writer", ["task", "controller", "controller of a task cancelled",
                                    "controller of a task whose artifacts are full"])
def test_a_red_on_a_rows_own_inputs_revokes_its_earlier_greens_and_a_red_of_another_trees_change_does_not(
        ci, tmp_path, monkeypatch, cache_worker, writer):
    """A red of a row on another tree, whose change it executed (a train's breaking head), leaves this tree's
    earlier green standing: every input that red ran on is kept with it (`records.red_key`), and here one of
    them differs; a red that kept no evidence, or no digest of an input to tell them apart, revokes, and the
    last green named by its key alone is read where every green is. A red on these very inputs (a flaky one)
    revokes every green run of it recorded before it, on that class and those shared inputs: a plan finds none
    by any executed set, a green run of another tree after the red brings back none of this tree's earlier
    green runs, and a task handed a plan's kept token from before the red runs the row (review, 2026-11-12: a
    red that executed another set revoked nothing by its own key). Each holds whichever begins a red's epoch
    (`writer`): the task, or trainci's controller for one its outbox has authority over, which the task leaves
    every epoch to. The red is told, its request with it, before anything it ran on is read; a task cancelled
    before it sent that leaves it for its node's agent, and one that could not leave it sends it all the
    same."""
    _, stored, _ = cache_worker
    verdict, planned = planned_checkout(ci, tmp_path, monkeypatch, cache_worker, "GenuineIntel-6-143")
    test_a, flaky = flaky_row(tmp_path)
    module = tmp_path / "src/flaky.py"
    here = module.read_text()
    armada_task(ci, monkeypatch, verdict)
    entries = [entry for entry in ci.plan(300.0, {}) if entry["python"] == "3.12"]
    whole, revoked = ["tests/test_a.py tests/test_b.py tests/test_c.py"], ["tests/test_a.py",
                                                                         "tests/test_b.py tests/test_c.py"]
    assert planned() == whole and len(entries) == 1

    # Another tree, its change in the module the red executes: red there, this tree's green stands here.
    module.write_text(here + "BROKEN = 1\n")
    flaky_red(ci, monkeypatch, stored, verdict, writer)
    module.write_text(here)
    assert planned() == whole
    # The same red with its evidence gone: it revokes.
    held = evidence_in(stored)
    for key in held:
        del stored[key]
    assert planned() == revoked
    # Its evidence kept with no digests: nothing proves it ran on other inputs, and it revokes.
    for key, body in held.items():
        stored[key] = json.dumps({**json.loads(body), "parts": {}}).encode()
    assert planned() == revoked
    stored.update(held)
    assert planned() == whole
    # The last green, named by its key alone, is read where every green is: gone from there, or of
    # another row there, nothing stands in for it.
    [hint] = [json.loads(body) for key, body in stored.items()
              if "-last-green/" in key and "test_a.py" in key]
    [green] = [key for key in stored if "-last-green/" not in key and key.endswith("/" + hint["key"])]
    kept = stored.pop(green)
    assert planned() == revoked
    stored[green] = json.dumps({**json.loads(kept),
                                "row": {**json.loads(kept)["row"], "name": "3.12:tests/test_b.py"}}).encode()
    assert planned() == revoked
    stored[green] = kept
    assert planned() == whole
    # The flaky red, on these very inputs: it revokes.
    flaky_red(ci, monkeypatch, stored, verdict, writer)
    assert planned() == revoked
    # Another tree's green run after the red, then this tree again: it brings back none of this tree's green
    # runs from before the red.
    test_a.write_text(flaky + "\nOTHER_TREE = 1\n")
    armada_task(ci, monkeypatch, verdict)
    test_a.write_text(flaky)
    assert planned() == revoked
    # The kept token the plan made before the red, handed to its task now: the row runs, and its green run,
    # after the red, is reused from then on.
    monkeypatch.setattr(sys, "argv", task_argv(entries[0], verdict))
    before = len((tmp_path / "runs-a").read_text())
    assert ci.main() == 0
    assert len((tmp_path / "runs-a").read_text()) == before + 1
    assert planned() == whole


def test_a_red_whose_inputs_cannot_be_read_still_asks_for_its_epoch_and_revokes(
        ci, tmp_path, monkeypatch, cache_worker):
    """A red of another tree's change whose inputs cannot be read: its verdict is written all the same, its
    request in it, the task fails for it, and its epoch, begun with no evidence, revokes this tree's green."""
    _, stored, _ = cache_worker
    verdict, planned = planned_checkout(ci, tmp_path, monkeypatch, cache_worker, "GenuineIntel-6-143")
    flaky_row(tmp_path)
    module = tmp_path / "src/flaky.py"
    here = module.read_text()
    armada_task(ci, monkeypatch, verdict)
    module.write_text(here + "BROKEN = 1\n")

    def unreadable(*args) -> None:
        raise FileNotFoundError(module)

    with monkeypatch.context() as red, pytest.raises(FileNotFoundError):
        red.setenv("FAIL", "1")
        red.setenv("DEW_REQUIRED_OUTBOX_STORE", os.environ["DEW_XLA_CACHE_URL"])
        red.setenv("DEW_OUTBOX_EPOCHS", "1")
        red.setattr(ci.run_keys, "run_of", unreadable)
        ci.task("3.12", ["tests/test_a.py"], "", verdict, 120.0, cache="off")
    [row] = json.loads(verdict.read_text())["rows"]
    assert row["exitCode"] != 0
    controller_begins(stored, [row])
    module.write_text(here)
    assert planned() == ["tests/test_a.py", "tests/test_b.py tests/test_c.py"]


def test_a_red_differing_only_in_a_limit_the_planner_cannot_know_revokes_unplaced(
        ci, tmp_path, monkeypatch, cache_worker):
    """A green that read no limit, then a red on the same checkout whose failing path read the memory limit:
    unplaced (the planner, a kept task), the limit read is no destination's, so the red differing from here
    only there ran on these inputs as far as is known and revokes the green; the task, placed, reads its own
    limit, and there the red, under another, ran on other inputs. A check-1 site's red draw ran on a host no
    lookup of its judge's is on, so its limit tells nothing, placed or declared uniform; a source changed
    since does."""
    # The planner reads no destination's limit (none declared uniform, as a fleet task's environment may).
    monkeypatch.delenv("DEW_UNIFORM_LIMITS", raising=False)
    file = "tests/test_mem_flaky.py"
    out, cgroup = cached_cgroup_checkout(
        ci, tmp_path, monkeypatch, cache_worker,
        {"test_mem_flaky.py": "import os\nfrom pathlib import Path\n"
                              "def test_flaky():\n"
                              "    if os.environ.get('FAIL'):\n"
                              "        limit = Path(os.environ['DEW_CGROUP_ROOT']) / 'memory.max'\n"
                              "        assert not limit.read_bytes()\n"},
        cgroup={"memory.max": "max\n"},
    )
    assert cgroup is not None
    ci.task("3.12", [file], "", out, 120)
    common = ci.shared("3.12")
    assert ci.reusable("3.12", [(file, "")], common, {})
    monkeypatch.setenv("FAIL", "1")
    ci.task("3.12", [file], "", out, 120, cache="off")
    [red] = json.loads(out.read_text())["rows"]
    assert red["exitCode"] != 0
    monkeypatch.delenv("FAIL")
    (cgroup / "memory.max").write_text("4294967296\n")
    assert not ci.reusable("3.12", [(file, "")], common, {})
    assert ci.reused("3.12", file, "", common) is not None

    keys, records = ci.run_keys, ci.run_keys.records
    judge, held = ci.row("3.12", file, "test_flaky"), "GenuineIntel-6-143"
    green = records.begun("3.12", judge, held, common, "token", fresh_only=True)
    drew = keys.Run(judge, {"depends": ["limit:cpu", "limit:memory"]}, [], None)
    keys.kept_evidence("3.12", drew, {held: "red"}, "token", None)
    records.revoked("3.12", judge, held, common, "token", "red")
    # Its write sent again, its answer lost: it finds its own epoch there and begins no second.
    assert records.begun("3.12", judge, held, common, "token", after="replaced", name="red") == "red"
    (cgroup / "memory.max").write_text("max\n")
    monkeypatch.setenv("DEW_UNIFORM_LIMITS", "limit:memory")
    current, _ = records.epoch("3.12", judge, held, common, "token")
    assert current is not None and current.reds == ("red",)

    def stands(placed: bool) -> bool:
        return ci.planning.outlasts({"epoch": green}, current, judge, held, "token", None, placed=placed)

    assert not stands(placed=True) and not stands(placed=False)
    Path(file).write_text(Path(file).read_text() + "    assert True\n")
    assert stands(placed=True) and stands(placed=False)


def test_planner_hashes_an_exact_green_once_and_strict_cpu_classes_isolate_reuse(
        ci, tmp_path, monkeypatch, cache_worker):
    """`reusable` proves an exact green's key once per planner snapshot without re-hashing through
    `exact_hit`/`fresh`, still rejects mismatched row identity, isolates nested tests from an outer
    worker's `DEW_CPU_CLASSES`, and enforces exact `DEW_CPU_CLASSES` admission across planner and worker."""
    from armada_support import apart

    _, stored, _ = cache_worker
    # An outer strict worker's `DEW_CPU_CLASSES` must be cleared by `apart`/`loaded` so nested
    # `cached_checkout` tests faking GenuineIntel-6-143 do not inherit an AMD worker's class filter.
    monkeypatch.setenv("DEW_CPU_CLASSES", "AuthenticAMD-25-1")
    apart(monkeypatch)
    verdict = cached_checkout(ci, tmp_path, monkeypatch, cache_worker)
    written(tmp_path, {"test_a.py": "def test_a(): assert True\n"})
    monkeypatch.setenv(ci.READ_TOKEN, "token")
    armada_task(ci, monkeypatch, verdict)
    common = ci.shared("3.12")
    assert ci.reused("3.12", "tests/test_a.py", "", common) is not None
    monkeypatch.setenv("DEW_CPU_CLASSES", "GenuineIntel-6-143")

    calls = 0
    real_key_parts = ci.run_keys.key_parts

    def counted_key_parts(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_key_parts(*args, **kwargs)

    monkeypatch.setattr(ci.run_keys, "key_parts", counted_key_parts)
    kept = ci.reusable("3.12", [("tests/test_a.py", "")], common, {})
    assert list(kept) == [("tests/test_a.py", "")]
    assert calls == 1
    held_cls, held_key = kept[("tests/test_a.py", "")].split(":", 1)
    assert held_cls == "GenuineIntel-6-143"

    # Cross-cpu_class isolation: another class cannot reuse GenuineIntel-6-143 at plan or worker time.
    monkeypatch.setenv("DEW_CPU_CLASSES", "AuthenticAMD-25-17")
    assert ci.pinned_classes() == ["AuthenticAMD-25-17"]
    assert not ci.reusable("3.12", [("tests/test_a.py", "")], common, {})
    assert ci.reused("3.12", "tests/test_a.py", "", common, kept=(held_cls, held_key)) is None
    assert ci.reused(
        "3.12", "tests/test_a.py", "", common, kept=(held_cls, held_key), replacement=True
    ) is None
    assert ci.reused("3.12", "tests/test_a.py", "", common) is None

    # Empty DEW_CPU_CLASSES disables reuse altogether.
    monkeypatch.setenv("DEW_CPU_CLASSES", "")
    assert ci.pinned_classes() == []
    assert ci.reused_classes() == []
    missed: dict[str, int] = {}
    assert not ci.reusable("3.12", [("tests/test_a.py", "")], common, missed)
    assert missed == {"no class the tasks run on": 1}

    # Back on the matching class: corrupting the stored green's row identity must still miss.
    monkeypatch.setenv("DEW_CPU_CLASSES", "GenuineIntel-6-143")
    assert ci.reused("3.12", "tests/test_a.py", "", common, kept=(held_cls, held_key)) is not None
    stored_key = "/" + ci.green_key("3.12", "3.12:tests/test_a.py", held_cls, held_key)
    corrupt = dict(json.loads(stored[stored_key]))
    corrupt["row"] = {**corrupt["row"], "name": "3.12:tests/test_other.py"}
    stored[stored_key] = json.dumps(corrupt).encode()
    assert not ci.reusable("3.12", [("tests/test_a.py", "")], common, {})
    assert ci.reused("3.12", "tests/test_a.py", "", common, kept=(held_cls, held_key)) is None


def test_compile_invalid_standalone_string_before_future_import_invalidates_cached_row(
        ci, tmp_path, monkeypatch, cache_worker):
    """A module whose edit parses cleanly (`ast.parse`) yet fails compilation (`compile`, such as a
    standalone string before `from __future__ import annotations`) must never strip away the offending
    string to collide with the green module's `code_digest`."""
    verdict = cached_checkout(ci, tmp_path, monkeypatch, cache_worker)
    valid = (
        '"""Module docstring."""\n'
        "from __future__ import annotations\n\n"
        "def test_future():\n"
        "    assert True\n"
    )
    written(tmp_path, {"test_future_key.py": valid})
    file = "tests/test_future_key.py"
    ci.task("3.12", [file], "", verdict, 120)
    common = ci.shared("3.12")
    assert ci.reused("3.12", file, "", common) is not None

    broken = (
        '"""Module docstring."""\n'
        '"extra standalone string before future"\n'
        "from __future__ import annotations\n\n"
        "def test_future():\n"
        "    assert True\n"
    )
    (tmp_path / file).write_text(broken)
    assert ci.digests.code_digest(valid.encode(), file) != ci.digests.code_digest(broken.encode(), file)
    assert ci.reused("3.12", file, "", common) is None
    assert ci.task("3.12", [file], "", verdict, 120) != 0
    row, = json.loads(verdict.read_text())["rows"]
    assert row["exitCode"] != 0 and not row.get("cached")


def test_site_classes_keeps_eager_cell_draw_cpu_classes_while_site_costs_excludes_them(
        ci, tmp_path, monkeypatch):
    """Eager cell-only map tasks write `.seconds.json` with a `cell` key; whole-site cost estimation
    (`site_costs`) continues to exclude cell-only records, while CPU-class provenance (`site_classes`)
    includes every cell-only host class and rejects partial provenance when a cell-only record lacks
    `host`."""
    file = "tests/test_site_prov.py"
    (tmp_path / "tests").mkdir(parents=True, exist_ok=True)
    written(tmp_path, {
        "test_site_prov.py": (
            "import pytest\n\n"
            "@pytest.mark.check1_shards(seeds=16, per_task=8)\n"
            "def test_site():\n"
            "    assert True\n"
        )
    })
    monkeypatch.chdir(tmp_path)
    inputs = tmp_path / "inputs"
    (inputs / "map-0").mkdir(parents=True)
    (inputs / "map-cell").mkdir(parents=True)
    site_id = f"3.12::{file}::test_site::kernel"
    (inputs / "map-0" / "kernel.0-8.seconds.json").write_text(json.dumps({
        "site": site_id, "task_start": 0, "task_stop": 8, "before": 2.0, "draws": 4.0,
        "host": "GenuineIntel-6-143",
    }))
    cell_record = inputs / "map-cell" / "kernel.big.0-8.seconds.json"
    cell_record.write_text(json.dumps({
        "site": site_id, "cell": "big", "task_start": 0, "task_stop": 8, "before": 5.0, "draws": 80.0,
        "host": "AuthenticAMD-25-17",
    }))
    monkeypatch.setenv("ARMADA_INPUTS", str(inputs))

    task_row = ci.run_keys.site_task("3.12", file, "test_site")
    costs = ci.planning.site_costs("3.12", file, "test_site")
    assert costs[ci.costs.costed(task_row, "unit")] == 0.5
    assert costs[ci.costs.costed(task_row, "setup")] == 2.0
    assert all("AuthenticAMD-25-17" not in key for key in costs)
    assert ci.planning.site_classes("3.12", file, "test_site") == ["AuthenticAMD-25-17", "GenuineIntel-6-143"]

    cell_record.write_text(json.dumps({
        "site": site_id, "cell": "big", "task_start": 0, "task_stop": 8, "before": 5.0, "draws": 80.0,
    }))
    assert ci.planning.site_classes("3.12", file, "test_site") == []


def test_the_modules_an_environment_installs_are_owned_as_importlib_tells(ci):
    """The owners that a row's key names its packages by, read without looking for each of their files, are
    those `importlib.metadata.packages_distributions` finds by all of them, in its order."""
    listing = "import importlib.metadata as read, json; print(json.dumps(read.packages_distributions()))"
    told = subprocess.run([sys.executable, "-c", listing], check=True, capture_output=True)
    assert ci.run_keys._installed(Path(sys.prefix)) == json.loads(told.stdout)
