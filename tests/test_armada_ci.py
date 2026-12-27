"""Dew's CI plan and task on armada (tools/armada/ci.py), on small test files written here."""

import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

import pytest
from armada_support import (
    armada_task,
    cached,
    cached_cgroup_checkout,
    cached_checkout,
    cached_runs,
    commit,
    interpreter,
    loaded,
    reusable_now,
    written,
)
from tool_support import git

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


RED_EXIT = json.loads((ROOT / ".armada.json").read_text())["task"]["redExit"]


def test_an_unreaped_deadline_keeps_the_stall_without_claiming_a_signal(ci, tmp_path, monkeypatch):
    name = "tests/test_stalled.py"
    written(tmp_path, {"test_stalled.py": "def test_stalled(): pass\n"})
    interpreter(tmp_path, "3.12")
    monkeypatch.setattr(ci, "ran_pytest", lambda *args: (None, "", True, "blocked read", None, set()))
    out = tmp_path / "verdict.json"
    ci.tested("3.12", [name], "", out, 30, "off", 0, "test", {}, recorded=False)
    row, = json.loads(out.read_text())["rows"]
    assert row["kind"] == "deadline" and row["exitCode"] and "signal" not in row
    stall, = row["artifacts"]
    assert (tmp_path / "artifacts" / stall).read_text().endswith("blocked read")


def test_a_task_whose_fixtures_did_not_arrive_rows_each_file_as_the_machines_fault(ci, tmp_path, monkeypatch):
    """A fixture fetch that may pass again (exit 75) rows every file of its task `fixture_infra`, a kept
    split's under the name the plan gave it (row 19183); a fetch that failed for good raises."""
    interpreter(tmp_path, "3.12")
    out, exits = tmp_path / "verdict.json", [75]
    monkeypatch.setattr(ci.digests.fetched, "absent", lambda root=None: {"tests/fixtures/x.npz": {}})
    monkeypatch.setattr(ci.session.subprocess, "run",
                        lambda command,
                        **named: subprocess.CompletedProcess(command, exits[0], "", "a fetch"))
    kept = ci.run_keys.kept_token
    for tests, names in (
            ("tests/test_a.py", ["tests/test_a.py"]),
            (" ".join((kept("tests/test_split.py", "1/2", "a:key"),
                       kept("tests/test_whole.py", "", "c:key"))),
             ["tests/test_split.py#1/2", "tests/test_whole.py"])):
        monkeypatch.setattr(sys, "argv", ["ci.py", "task", "--python=3.12", f"--tests={tests}", "--split=",
                                          f"--out={out}", "--deadline=60", "--cache=off"])
        assert ci.main() == RED_EXIT
        assert [(row["name"], row["exitCode"], row["kind"])
                for row in json.loads(out.read_text())["rows"]] == [
            (f"3.12:{name}", 75, "fixture_infra") for name in names]
    exits[0] = 1
    with pytest.raises(subprocess.CalledProcessError):
        ci.main()


def test_a_bundle_states_each_files_weight_and_a_kept_one_what_its_rows_cost_where_they_miss(ci, tmp_path,
                                                                                            monkeypatch):
    """Files packed into one task each keep their weight (`row_weights`, row 19193). Rows kept on an earlier
    green are one lookup task of a second each, whose `fallback_weight` says what they cost should they miss,
    an open deadline among them, never its weight (rows 19236, 19259); a kept site's judge,
    which runs nothing on a miss, states none (19255). A deadline's older readings (`extra`)
    each stand with the tests they held (19182)."""
    light, late = [f"tests/test_light_{name}.py" for name in "ab"], "tests/test_late.py"
    written(tmp_path, {**{f"test_light_{name}.py": f"def test_{name}():\n    pass\n" for name in "ab"},
                       "test_late.py": "".join(f"def test_{name}():\n    pass\n" for name in "abc")})
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        f"{light[0]}::test_a": [35.0, None, 0], f"{light[1]}::test_b": [45.0, None, 0],
        **{f"{late}::test_{name}": [20.0, None, 0] for name in "abc"}}))

    def planned(files: list[str], timings: dict) -> list[dict]:
        return [entry for entry in ci.plan(200.0, timings, selected=("3.12", files))
                if entry["python"] == "3.12"]

    def costs(entries: list[dict]) -> list[tuple[float, float | None, int]]:
        return [(entry["weight"], entry.get("fallback_weight"), len(entry["rows"])) for entry in entries]

    [bundled] = planned(light, {})
    assert (bundled["split"], bundled["row_weights"]) == (
        "", {f"3.12:{light[0]}": 35.0, f"3.12:{light[1]}": 45.0})
    held = [f"{late}::test_{name}" for name in "abc"]
    deadlines = {"rows": {f"3.12:{late}#{at}/3": 50.0 for at in (1, 2, 3)}, "active_deadlines": {
        f"3.12:{late}#1/2": {"seconds": 250.0, "members": [held[0], held[2]],
                             "extra": [{"seconds": 300.0, "members": held[:2]}]}}}
    assert [entry["unresolved_deadline"] for entry in planned([late], deadlines)] == [300.0, 300.0, 250.0]

    ran = {"rows": {f"3.12:{light[0]}": 140.0, f"3.12:{light[1]}": 150.0}}
    monkeypatch.setenv("DEW_TEST_CACHE", "on")
    monkeypatch.setattr(ci, "shared", lambda python: "common")
    monkeypatch.setattr(ci, "reusable", lambda python, rows, *rest, **named: dict.fromkeys(rows, "c:k"))
    assert costs(planned(light, ran)) == [(2.0, 290.0, 2)]
    assert costs(planned([late], deadlines)) == [(3.0, 850.0, 3)]
    mark = ci.costs.Mark(64, 16, 1, 64)
    monkeypatch.setattr(ci.run_keys, "sites", lambda name: {"test_a": mark} if name in light else {})
    judges = [entry for entry in planned(light, ran) if any("#test_a" in row for row in entry["rows"])]
    assert costs(judges) == [(2.0, None, 2)]


def test_a_stalled_pytests_threads_say_which_still_compute(ci, tmp_path):
    """A stalled pytest's record tells a process still computing from a stalled one (`stalls.activity`): its
    main thread waiting on another's result, as pytest waits on an XLA computation's buffer, sleeps in the
    kernel and uses next to no CPU over the watch, the thread computing it does (rows 5452, 5454: a dump of
    Python threads alone showed the wait, never whether XLA's threads computed). The computing thread is named
    past the kernel's 15 bytes (prctl's PR_SET_NAME, 15), its name cut mid-character, as a thread's may be.
    What it had printed into a file no name leads to, as pytest holds a test's output, is read too
    (`printed`), and a pipe's bytes are left to their reader."""
    source = ("import ctypes, sys, threading\n\n\ndef spin(started):\n"
              "    ctypes.CDLL(None).prctl(15, ('\\u00e9' * 9).encode())\n    started.set()\n"
              "    while True:\n        pass\n\n\n"
              "started = threading.Event()\n"
              "spinning = threading.Thread(target=spin, args=(started,), daemon=True)\n"
              "spinning.start()\nstarted.wait()\nprint(sys.argv[1], file=sys.stderr, flush=True)\n"
              "print(spinning.native_id, 'piped', sep='\\n', flush=True)\nsys.stdin.read()\n")
    report = "\n".join(f"stream {n} waits for event {n + 1} on device {n % 4}" for n in range(256))
    reader, writer = os.pipe()
    with os.fdopen(reader) as streamed:
        with os.fdopen(writer, "w") as output, tempfile.TemporaryFile() as held:
            process = subprocess.Popen([sys.executable, "-c", source, report], stdin=subprocess.PIPE,
                                       stdout=output, stderr=held)
        try:
            computing = int(streamed.readline())
            pid = tmp_path / "pid"
            pid.write_text(str(process.pid))
            captured = ci.stalls.printed(pid)
            threads = {thread.tid: thread for thread in ci.stalls.activity(pid)}
        finally:
            process.kill()
            process.wait()
        assert (captured, streamed.read()) == (report, "piped\n")
    # The waiting thread sleeps in the kernel, and the computing one used ten times its CPU at least: a
    # sleeping thread may be charged a clock tick (0.01 s) on a busy host, so no reading of its time is
    # exactly none (0.01 s against the computing thread's 1.0).
    waiting, spinning = threads[process.pid], threads[computing]
    assert (waiting.state, waiting.waits != "0") == ("S", True), waiting
    assert spinning.cpu >= 10 * max(waiting.cpu, 0.01), (spinning, waiting)


def test_a_task_rows_each_file_red_where_ci_would_fail_and_none_green_on_tests_that_did_not_run(ci, tmp_path):
    """A failed test, a skip on a missing import, a file that does not collect and one whose tests a hook
    drops unreported each turn their own file's row red, a red row naming the tests that failed where they
    alone turned it red and the whole file otherwise; a passing file, an ordinary skip and a file whose every
    test the selection deselected (`-m "not network"`) stay green, timed. A process that dies after its report
    leaves every row it ran red, and a run that writes no report leaves every file red, pytest's exit 0
    though."""
    files = {
        "test_pass.py": "import pytest\ndef test_ok(): pass\n"
                        "def test_skip(): pytest.skip('a GPU test on a CPU run')\n",
        "test_fail.py": "import pytest\ndef test_ok(): pass\n"
                        "@pytest.fixture\ndef broken():\n    yield\n    raise RuntimeError('teardown')\n"
                        "def test_wrong(broken): assert 2 == 3\n",
        "test_runtime.py": "import pytest\ndef test_dependency():\n"
                           "    pytest.importorskip('no_such_module_anywhere', reason='optional package')\n",
        "test_setup.py": "import pytest\n@pytest.fixture\ndef broken(request):\n"
                         "    def final(): raise RuntimeError('finalizer')\n"
                         "    request.addfinalizer(final)\n    raise ValueError('setup')\n"
                         "def test_case(broken): pass\n",
        "test_missing.py": "import pytest\nmissing = pytest.importorskip('no_such_module_anywhere')\n"
                           "def test_never(): pass\n",
        "test_broken.py": "import no_such_module_anywhere\n",
        "test_online.py": "import pytest\n@pytest.mark.network\ndef test_fetch(): pass\n",
        "test_dropped.py": "def test_one(): pass\ndef test_two(): pass\n",
    }
    written(tmp_path, files)
    (tmp_path / "tests" / "conftest.py").write_text(
        "def pytest_collection_modifyitems(items):\n"
        "    items[:] = [item for item in items if 'test_dropped' not in item.nodeid]\n")
    interpreter(tmp_path, "3.12")
    out = tmp_path / "verdict.json"
    ci.task("3.12", [f"tests/{name}" for name in files], "", out, 600.0)
    rows = {row["name"]: row for row in json.loads(out.read_text())["rows"]}
    assert {name: row["exitCode"] for name, row in rows.items()} == {
        "3.12:tests/test_pass.py": 0, "3.12:tests/test_fail.py": 1, "3.12:tests/test_missing.py": 1,
        "3.12:tests/test_broken.py": 1, "3.12:tests/test_online.py": 0, "3.12:tests/test_dropped.py": 1,
        "3.12:tests/test_runtime.py": 1, "3.12:tests/test_setup.py": 1}
    assert {name: (row["kind"], row["failed"]) for name, row in rows.items() if row["exitCode"]} == {
        "3.12:tests/test_fail.py": ("nodes", ["tests/test_fail.py::test_wrong"]),
        "3.12:tests/test_setup.py": ("nodes", ["tests/test_setup.py::test_case"]),
        "3.12:tests/test_missing.py": ("group", ["tests/test_missing.py"]),
        "3.12:tests/test_broken.py": ("whole", []), "3.12:tests/test_dropped.py": ("whole", []),
        "3.12:tests/test_runtime.py": ("group", ["tests/test_runtime.py::test_dependency"])}
    causes = rows["3.12:tests/test_fail.py"]["failure_causes"]
    assert {(cause["node"], cause["kind"]) for cause in causes} == {
        ("tests/test_fail.py::test_wrong", "failure"), ("tests/test_fail.py::test_wrong", "error")}
    assert len({cause["message"] for cause in rows["3.12:tests/test_setup.py"]["failure_causes"]}) == 2
    assert rows["3.12:tests/test_pass.py"]["timings"].keys() == {"3.12:tests/test_pass.py"}
    assert rows["3.12:tests/test_pass.py"]["tests"].keys() == {"tests/test_pass.py::test_ok",
                                                               "tests/test_pass.py::test_skip"}
    assert ci.node_of(ET.Element("testcase", classname="tests.test_split.TestB", name="test_b")) == \
        "tests/test_split.py::TestB::test_b"
    # Each file of a task runs in a process of its own (ci.py's `task`), so a file beside a dying one stays
    # green.
    # A device error reported at exit may even carry pytest's own no-tests status.
    for status in (3, 5):
        (tmp_path / f"tests/test_dies_{status}.py").write_text(
            f"import atexit, os\natexit.register(os._exit, {status})\ndef test_ok(): pass\n")
    ci.task("3.12", ["tests/test_pass.py", "tests/test_dies_3.py", "tests/test_dies_5.py"], "", out, 600.0)
    assert {row["name"]: (row["exitCode"], row.get("kind"))
            for row in json.loads(out.read_text())["rows"]} == {
        "3.12:tests/test_pass.py": (0, None), "3.12:tests/test_dies_3.py": (1, "whole"),
        "3.12:tests/test_dies_5.py": (1, "whole")}
    assert not ci.collection.selected("3.12", "network", ["tests/test_pass.py"]).nodes
    late = ["tests/test_dies_5.py"]
    with pytest.raises(SystemExit):
        ci.collection.selected("3.12", "", late)
    ci.collect("3.12", late, out, 120.0)
    [collected] = json.loads(out.read_text())["rows"]
    assert collected["exitCode"] == 1 and collected["kind"] == ci.COLLECT
    (tmp_path / "tests" / "conftest.py").write_text(
        "def pytest_configure(config):\n    config.option.xmlpath = None\n")
    ci.task("3.12", ["tests/test_pass.py", "tests/test_online.py"], "", out, 600.0)
    assert {row["name"]: row["exitCode"] for row in json.loads(out.read_text())["rows"]} == {
        "3.12:tests/test_pass.py": 1, "3.12:tests/test_online.py": 1}


def test_a_census_task_runs_its_tests_under_the_census_and_records_no_row(ci, tmp_path, monkeypatch,
                                                                        cache_worker):
    """A census task, run as armada starts it from `plan --census`'s entry, runs its tests with CENSUS set,
    where the accuracy gate compiles check 1's arms with YNNPACK's fusions on (tests/reference_error.py), and
    writes nothing to the test cache: its green row, run in another numerical mode than its inputs say, is
    reused by no later run, and a red one replaces no green. An ordinary task sees no CENSUS, whatever this
    test's own process runs under (the census's whole suite sets it here too: row 4660)."""
    monkeypatch.delenv(ci.check1_wire().CENSUS, raising=False)
    (tmp_path / "tests/test_seen.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def test_seen():\n"
        "    with Path('seen').open('a') as seen: seen.write(os.environ.get('DEW_GATE_CENSUS', '-'))\n")
    interpreter(tmp_path, "3.12")
    url, stored, _ = cache_worker
    cached(monkeypatch, url)
    monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: "GenuineIntel-6-143")
    out = tmp_path / "verdict.json"
    [row] = armada_task(ci, monkeypatch, out, census=True)
    assert row["exitCode"] == 0, row["output"]
    assert (tmp_path / "seen").read_text() == "1"
    assert stored == {}
    # The ordinary run after it finds no row of the census's to reuse, runs the file without CENSUS, and
    # records it; the next ordinary run reuses that.
    armada_task(ci, monkeypatch, out)
    assert (tmp_path / "seen").read_text() == "1-"
    assert stored
    kept = dict(stored)
    armada_task(ci, monkeypatch, out)
    assert (tmp_path / "seen").read_text() == "1-"
    armada_task(ci, monkeypatch, out, census=True)
    assert (tmp_path / "seen").read_text() == "1-1"
    assert stored == kept


def test_a_task_reuses_a_green_row_only_on_the_cpu_class_and_inputs_it_ran_on(ci, tmp_path, monkeypatch,
                                                                                  cache_worker):
    """A file that ran green is reused by a later task on the same CPU class while its inputs are
    unchanged; a task on another class, after its inputs change, or planned with DEW_TEST_CACHE=off
    (a cold run's) runs it again, and once it has run red on those inputs, so does every task
    after, though the red run died before it wrote a report. A commit's retry reuses its green rows,
    and none after a red run on its inputs, though a run of another commit recorded the file since.
    Each task runs as armada starts it: .armada.json's command filled from its plan entry."""
    (tmp_path / "tests/test_counted.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def test_ok():\n"
        "    with Path('runs').open('a') as runs: runs.write('x')\n"
        "    assert not os.environ.get('FAIL')\n"
        "    if os.environ.get('EXIT'): os._exit(3)\n")
    interpreter(tmp_path, "3.12")
    url, _, _ = cache_worker
    cached(monkeypatch, url)
    out = tmp_path / "verdict.json"

    def run(cpu, policy="on"):
        monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: cpu)
        [only] = armada_task(ci, monkeypatch, out, policy)
        assert (only["exitCode"] == 0) == (not os.environ.get("FAIL") and not os.environ.get("EXIT"))
        return len((tmp_path / "runs").read_text())

    assert run("GenuineIntel-6-143") == 1
    assert run("GenuineIntel-6-143") == 1
    assert run("AuthenticAMD-25-1") == 2
    assert run("AuthenticAMD-25-1") == 2
    assert run("AuthenticAMD-25-1", policy="off") == 3
    (tmp_path / "tests/test_counted.py").write_text(
        (tmp_path / "tests/test_counted.py").read_text() + "def test_more(): pass\n")
    assert run("GenuineIntel-6-143") == 4
    # A flaky red on the inputs a green run recorded: the green row is not reused after it.
    monkeypatch.setenv("FAIL", "1")
    assert run("GenuineIntel-6-143", policy="off") == 5
    monkeypatch.delenv("FAIL")
    assert run("GenuineIntel-6-143") == 6
    assert run("GenuineIntel-6-143") == 6
    # A red run that died before it wrote its report.
    monkeypatch.setenv("EXIT", "1")
    assert run("GenuineIntel-6-143", policy="off") == 7
    monkeypatch.delenv("EXIT")
    assert run("GenuineIntel-6-143") == 8
    # Another commit's run between a commit's run and its retry: a file every test process reads
    # (`SHARED`) differs between them, so each has a record of its own.
    shared, options = tmp_path / "pyproject.toml", "[tool.pytest.ini_options]\nmarkers = [\"a\"]\n"
    shared.write_text("")
    assert run("GenuineIntel-6-143") == 9
    shared.write_text(options)
    assert run("GenuineIntel-6-143") == 10
    shared.write_text("")
    assert run("GenuineIntel-6-143") == 10
    monkeypatch.setenv("FAIL", "1")
    assert run("GenuineIntel-6-143", policy="off") == 11
    monkeypatch.delenv("FAIL")
    shared.write_text(options)
    assert run("GenuineIntel-6-143") == 11
    shared.write_text("")
    assert run("GenuineIntel-6-143") == 12


def test_a_failed_exact_green_seal_travels_in_the_result_and_is_not_a_cache_hit(
        ci, tmp_path, monkeypatch, cache_worker, capsys):
    file = "tests/test_late_seal.py"
    out, _ = cached_cgroup_checkout(
        ci, tmp_path, monkeypatch, cache_worker,
        {"test_late_seal.py": "def test_real():\n    assert True\n"},
    )
    commit(tmp_path, "ordinary row before lost seal")
    ci.run_keys.head_commit.cache_clear()
    monkeypatch.setenv("DEW_PUBLISH_RESULT_POINTERS", "1")
    cache_worker[2].refusing.add("-green/")
    ci.task("3.12", [file], "", out, 120)
    row, = json.loads(out.read_text())["rows"]
    request = row["result_pointer"]
    assert row["exitCode"] == 0 and request["record"]["key"] == request["green"]
    common = ci.shared("3.12")
    assert ci.recorded(ci.record_key("3.12", row["name"], request["class"], common), "token")
    assert ci.reused("3.12", file, "", common) is None
    # Even an exact seal at this key must be from the current epoch before the planner can keep it.
    monkeypatch.delenv("DEW_PUBLISH_RESULT_POINTERS")
    cache_worker[2].refusing.clear()
    key = ci.green_key("3.12", row["name"], request["class"], request["green"])
    store = ci.records.store("token")
    record = {**request["record"], "row": {k: v for k, v in row.items() if k != "result_pointer"}}
    store.put(key, json.dumps({**record, "epoch": "revoked"}).encode())
    assert not ci.reusable("3.12", [(file, "")], common, {})
    store.put(key, json.dumps(record).encode())
    assert ci.reusable("3.12", [(file, "")], common, {})
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["ci.py", "plan", "--target=300", f"--timings={tmp_path / 'none.json'}"])
    assert ci.main() == 0
    assert json.loads(capsys.readouterr().out)["result_pointer_outbox"] == 1
    # Reused rows also attach their durable outbox pointer when pointer publication is active.
    monkeypatch.setenv("DEW_PUBLISH_RESULT_POINTERS", "1")
    ci.task("3.12", [file], "", out, 120)
    reused_row, = json.loads(out.read_text())["rows"]
    assert reused_row["cached"] == request["green"]
    assert reused_row["result_pointer"] == {"class": request["class"], "green": request["green"]}


def test_a_direct_main_reuses_the_prior_graded_lineage_hidden_by_a_lane(
        ci, tmp_path, monkeypatch, cache_worker):
    name = "tests/test_lineage.py"
    fixtures = tmp_path / "tests/fixtures"
    fixtures.mkdir()
    for resource in ("main", "lane"):
        (fixtures / resource).write_text("data")
    source = ("from pathlib import Path\ndef test_reads():\n"
              "    assert Path('tests/fixtures/main').read_text()\n")
    written(tmp_path, {"test_lineage.py": source})
    out = cached_checkout(ci, tmp_path, monkeypatch, cache_worker)
    # Two distinct Git writes with the same bytecode cache stamp (whole second and size).
    module = tmp_path / name
    second = int(module.stat().st_mtime)
    os.utime(module, (second, second))
    base = commit(tmp_path, "prior main")
    monkeypatch.setenv("DEW_PUBLISH_RESULT_POINTERS", "1")
    # Each real fleet task starts a fresh interpreter on its own checkout.
    ci.run_keys.head_commit.cache_clear()
    ci.task("3.12", [name], "", out, 120)
    place = ci.row("3.12", name, "")
    row, = json.loads(out.read_text())["rows"]
    request = row["result_pointer"]
    main_key = ci.main_key(base, "3.12", place, request["class"])
    assert ci.recorded(main_key, "token") is None  # the worker only sealed its result row
    green = ci.recorded(ci.green_key("3.12", place, request["class"], request["green"]), "token")
    assert green["row"]["exitCode"] == 0 and "result_pointer" not in green["row"]
    pointer = {"key": request["green"]}
    ci.records.store("token").put(main_key, json.dumps(pointer).encode())
    module.write_text(source.replace("fixtures/main", "fixtures/lane"))
    os.utime(module, (second, second + 0.5))
    commit(tmp_path, "lane reads different inputs")
    ci.run_keys.head_commit.cache_clear()
    ci.task("3.12", [name], "", out, 120)
    module.write_text(source)
    tip = commit(tmp_path, "ungraded main restores its original inputs")
    monkeypatch.setenv("DEW_MAINLINE", tip)
    common = ci.shared("3.12")
    assert ci.reused("3.12", name, "", common) is None
    monkeypatch.setenv("DEW_GRADED_RESULT_BASE", base)
    hit = ci.reused("3.12", name, "", common)
    assert hit and hit["cached"] == pointer["key"] and ci.mainline() == tip
    (fixtures / "main").write_text("real change")
    assert ci.reused("3.12", name, "", common) is None


def test_a_fixture_reruns_only_the_files_that_opened_listed_or_probed_it(ci, tmp_path, monkeypatch,
                                                                         cache_worker):
    """A fixture's arrival reruns the files whose runs opened it, listed its directory, or asked whether it
    exists (`Path.is_file`, `os.path.exists`: recorded as a read, in a test, at collection or in a child it
    started), and no other: an existence probe is a read the record keeps, so a fixture's name is no other
    file's input (train 277 reused 2 of 1967 rows once a head added fixtures;
    train 253's review: a test asserting a fixture's absence must not be reused once it comes)."""
    fixtures = tmp_path / "tests/fixtures"
    (fixtures / "model").mkdir(parents=True)
    (fixtures / "model/config.json").write_text("{}\n")
    (fixtures / "other").mkdir()
    (fixtures / "other/data.json").write_text("{}\n")
    probe = "import os; os.path.exists('tests/fixtures/model/tokenizer.json')"
    sources = {
        "opens": "    Path('tests/fixtures/model/config.json').read_text()\n",
        "probes": "    Path('tests/fixtures/model/weights.bin').is_file()\n",
        "collects": "",
        "child": "    import subprocess, sys\n"
                 f"    subprocess.run([sys.executable, '-c', {probe!r}], check=True)\n",
        "lists": "    [entry.name for entry in Path('tests/fixtures').iterdir()]\n",
        "other": "    Path('tests/fixtures/other/data.json').read_text()\n"}
    for name, body in sources.items():
        found = "[name for name in ('weights.bin',) if Path('tests/fixtures/model', name).exists()]"
        cases = f"{found} or ['none']" if name == "collects" else "['one']"
        (tmp_path / f"tests/test_{name}.py").write_text(
            f"import pytest\nfrom pathlib import Path\n@pytest.mark.parametrize('case', {cases})\n"
            f"def test_{name}(case):\n    with Path('runs-{name}').open('a') as runs: runs.write('x')\n"
            + body)
    run = counted_runs(ci, tmp_path, monkeypatch, cache_worker, tuple(sources))
    test_files = [f"tests/test_{name}.py" for name in sources]
    commit(tmp_path, "base")
    assert run() == [1] * 6
    assert run() == [1] * 6
    (fixtures / "model/weights.bin").write_text("w\n")
    (fixtures / "model/tokenizer.json").write_text("{}\n")
    git(tmp_path, "add", "tests/fixtures")
    commit(tmp_path, "fixtures arrive beside a model's config")
    # Its probers rerun, at their test, their collection and their child; opener, lister and other do not.
    assert run() == [1, 2, 2, 2, 1, 1]
    (fixtures / "later").mkdir()
    (fixtures / "later/config.json").write_text("{}\n")
    # A new model's directory invalidates what listed the directory it arrived in, and nothing else.
    assert reusable_now(ci, test_files) == [True, True, True, True, False, True]
    (fixtures / "later/config.json").unlink()
    (fixtures / "later").rmdir()
    assert reusable_now(ci, test_files) == [True] * 6
    # A probe answers whether the fixture is there, its kind and its size, never its bytes: a probed file's
    # edit of the same size reruns none of its probers, and one that changes its size reruns each.
    (fixtures / "model/weights.bin").write_text("v\n")
    assert reusable_now(ci, test_files) == [True] * 6
    (fixtures / "model/weights.bin").write_text("wider\n")
    assert reusable_now(ci, test_files) == [True, False, False, True, True, True]


def test_a_fixture_reruns_its_readers_alone_though_a_native_reader_reads_it(
        ci, tmp_path, monkeypatch, cache_worker):
    """A fixture is the input of the files that open it, whatever opens it: a tokenizer's JSON that Rust's
    `Tokenizer.from_file` reads, which raises no audit event, runs its test again once changed (tests/
    test_text_data.py reads one so), and no other file; a fixture no test opens runs none (one
    fixture re-recorded reran all 1,300 rows)."""
    tokenizers = pytest.importorskip("tokenizers")

    def tokenizer(vocabulary: dict[str, int]) -> None:
        model = tokenizers.models.WordLevel({**vocabulary, "[UNK]": len(vocabulary)}, unk_token="[UNK]")
        tokenizers.Tokenizer(model).save(str(tmp_path / "tests/fixtures/tok/tokenizer.json"))

    (tmp_path / "tests/fixtures/tok").mkdir(parents=True)
    tokenizer({"a": 0})
    (tmp_path / "tests/fixtures/unread.json").write_text("{}\n")
    written(tmp_path, {
        "test_a_native.py": "from pathlib import Path\nfrom tokenizers import Tokenizer\n"
                            "def test_native():\n"
                            "    with Path('runs-native').open('a') as runs: runs.write('x')\n"
                            "    loaded = Tokenizer.from_file('tests/fixtures/tok/tokenizer.json')\n"
                            "    assert loaded.get_vocab_size()\n",
        "test_b_other.py": "from pathlib import Path\n"
                           "def test_other():\n"
                           "    with Path('runs-other').open('a') as runs: runs.write('x')\n"})
    run = counted_runs(ci, tmp_path, monkeypatch, cache_worker, ("native", "other"))

    assert run() == [1, 1]
    assert run() == [1, 1]
    tokenizer({"a": 0, "b": 1})
    assert run() == [2, 1]
    (tmp_path / "tests/fixtures/unread.json").write_text("[]\n")
    assert run() == [2, 1]


def counted_runs(ci, root: Path, monkeypatch, cache_worker,
                 names: tuple[str, ...]) -> Callable[[], list[int]]:
    """The checkout's 3.12 tasks, run green on one CPU class against the shared test cache as armada starts
    them (`cached_checkout`): each call, how many times each test file named in `names` has run, which it
    counts in runs-<name>."""
    verdict = cached_checkout(ci, root, monkeypatch, cache_worker)

    def run() -> list[int]:
        rows = armada_task(ci, monkeypatch, verdict)
        assert [row["exitCode"] for row in rows] == [0] * len(names)
        return [len((root / f"runs-{name}").read_text()) for name in names]

    return run


def packed(root: Path, names: list[str]) -> None:
    """The durations record timing each of `names` (tests/<name>) at a second, so the plan packs them into one
    task, as CI packs small files."""
    (root / "tests/test_durations.json").write_text(json.dumps(
        {f"tests/{name}::{name[len('test_'):-len('.py')]}": 1.0 for name in names}))


def test_a_reader_files_share_in_one_process_is_every_such_files_input(
        ci, tmp_path, monkeypatch, cache_worker):
    """A data file a reader opens or probes, and code it runs, is the input of every test file its pytest
    process ran after it, not only the one that ran it: a session fixture's lazy reader, a process-lived
    cache (dew.data.text's load_tokenizer, which asks after a tokenizer's optional files), or a module
    imported inside a test, run under one file serves the next without running again, so a change to the
    data, an optional file's arrival or a change to the module reruns both (train 239's review, row 1987;
    the CI bundle's review; row 2228: 256 test files hold ~2,300 imports inside tests)."""
    (tmp_path / "tests/fixtures").mkdir(parents=True)
    (tmp_path / "tests/fixtures/shared.json").write_text("[1]\n")
    (tmp_path / "tests/lazy_values.py").write_text("VALUE = 1\n")
    (tmp_path / "tests/conftest.py").write_text(
        "import functools, pytest, sys\nfrom pathlib import Path\nsys.path.insert(0, 'tests')\n"
        "@pytest.fixture(scope='session')\ndef vocabulary():\n"
        "    return functools.cache(lambda: Path('tests/fixtures/shared.json').read_text()\n"
        "                           + str(Path('tests/fixtures/template.jinja').exists()))\n")
    body = ("from pathlib import Path\ndef test_{0}(vocabulary):\n"
            "    with Path('runs-{0}').open('a') as runs: runs.write('x')\n    assert vocabulary()\n"
            "    import lazy_values\n    assert lazy_values.VALUE\n")
    written(tmp_path, {"test_a.py": body.format("a"), "test_b.py": body.format("b")})
    packed(tmp_path, ["test_a.py", "test_b.py"])
    run = counted_runs(ci, tmp_path, monkeypatch, cache_worker, ("a", "b"))

    assert run() == [1, 1]
    assert run() == [1, 1]
    pair = ["tests/test_a.py", "tests/test_b.py"]
    (tmp_path / "tests/fixtures/shared.json").write_text("[2]\n")
    assert reusable_now(ci, pair) == [False, False]
    (tmp_path / "tests/fixtures/shared.json").write_text("[1]\n")
    assert reusable_now(ci, pair) == [True, True]
    (tmp_path / "tests/fixtures/template.jinja").write_text("{{ x }}\n")
    assert reusable_now(ci, pair) == [False, False]
    (tmp_path / "tests/fixtures/template.jinja").unlink()
    assert reusable_now(ci, pair) == [True, True]
    (tmp_path / "tests/lazy_values.py").write_text("VALUE = 2\n")
    assert run() == [2, 2]


def test_an_open_after_the_tests_ended_is_the_records_input(ci, tmp_path, monkeypatch, cache_worker):
    """A data file opened after the last test ended, by a later session-finish hook, at exit or by a
    thread, is the task's input as well: the task's supervisor reads the watch once pytest and its process
    group stopped, so a change to it reruns the files (train 239's review, row 1988)."""
    (tmp_path / "tests/fixtures").mkdir(parents=True)
    (tmp_path / "tests/fixtures/verdict.txt").write_text("ok\n")
    (tmp_path / "tests/conftest.py").write_text(
        "import pytest\nfrom pathlib import Path\n"
        "@pytest.hookimpl(trylast=True)\ndef pytest_sessionfinish(session):\n"
        "    Path('tests/fixtures/verdict.txt').read_text()\n")
    written(tmp_path, {"test_late.py": "from pathlib import Path\ndef test_late():\n"
                                       "    with Path('runs').open('a') as runs: runs.write('x')\n"})
    run = cached_runs(ci, tmp_path, monkeypatch, cache_worker)
    assert [run(), run()] == [1, 1]
    (tmp_path / "tests/fixtures/verdict.txt").write_text("no\n")
    assert run() == 2


def test_a_watched_directory_lost_mid_run_keeps_no_row(ci, tmp_path, monkeypatch, cache_worker):
    """A directory under tests/ or src/ deleted (or moved, or unmounted) while the task runs takes its
    watch with it, and what is opened in it, or in one made again in its place, is not seen: the task's
    records keep no key, so its rows run every time (train 239's review, row 1989)."""
    (tmp_path / "tests/fixtures/scratch").mkdir(parents=True)
    written(tmp_path, {"test_lost.py": "import shutil\nfrom pathlib import Path\ndef test_lost():\n"
                                       "    with Path('runs').open('a') as runs: runs.write('x')\n"
                                       "    shutil.rmtree('tests/fixtures/scratch')\n"
                                       "    Path('tests/fixtures/scratch').mkdir()\n"})
    run = cached_runs(ci, tmp_path, monkeypatch, cache_worker)
    assert [run(), run()] == [1, 2]


def test_a_reused_row_runs_again_when_a_page_its_tests_read_or_a_directory_they_list_changes(
        ci, tmp_path, monkeypatch, cache_worker):
    """A test's inputs outside tests/ and src/ are its file's inputs too (executed.py): a documentation
    page its test reads, and the pages of a directory it lists, so a green row is reused while they
    stay, and its file runs again once the page it trains from changes or a page is added. So are a
    directory `os.walk` lists, the checkout's own directory listed, and a page opened by its name in
    a directory's descriptor. A file it writes is no input, and nor is what the import system or
    pytest's collection lists."""
    (tmp_path / "docs/guides").mkdir(parents=True)
    (tmp_path / "docs/model.md").write_text("width 4\n")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes/plan.md").write_text("plan\n")
    (tmp_path / "tests/test_pages.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def test_pages():\n"
        "    with Path('runs').open('a') as runs: runs.write('x')\n"
        "    assert Path('docs/model.md').read_text().startswith('width')\n"
        "    assert sorted(path.name for path in Path('docs').glob('*.md'))\n"
        "    assert [folder for folder, _, _ in os.walk('docs')]\n"
        "    assert 'docs' in os.listdir('.')\n"
        "    folder = os.open('notes', os.O_RDONLY)\n"
        "    try:\n"
        "        os.close(os.open('plan.md', os.O_RDONLY, dir_fd=folder))\n"
        "    finally:\n"
        "        os.close(folder)\n")
    run = cached_runs(ci, tmp_path, monkeypatch, cache_worker)
    assert [run(), run()] == [1, 1]
    # Each page changed, added or listed anew invalidates the row; Python bytecode beside a page does not.
    for page, text, expected in (
        ("docs/model.md", "width 8\n", False),
        ("docs/model.md", "width 4\n", True),
        ("docs/serving.md", "serve\n", False),
        ("docs/serving.md", None, True),
        ("docs/__pycache__", "dir", True),
        ("docs/guides/serving.md", "serve\n", False),
        ("docs/guides/serving.md", None, True),
        ("LICENSE", "license\n", False),
        ("LICENSE", None, True),
    ):
        target = tmp_path / page
        if text == "dir":
            target.mkdir()
        elif text is None:
            target.unlink()
        else:
            target.write_text(text)
        assert reusable_now(ci, ["tests/test_pages.py"]) == [expected], page
    (tmp_path / "notes/plan.md").write_text("plan again\n")
    assert [run(), run()] == [2, 2]


def test_a_row_runs_again_only_where_a_module_comes_or_goes_beside_one_its_tests_executed(
        ci, tmp_path, monkeypatch, cache_worker):
    """A train that loses a head loses the test modules and modules the head added, and its other
    files keep their rows (the land queue's recompose after a pull): a test module, a module in a
    package no test imported, or a module of another name beside one a file's tests executed, added or
    taken away runs no other file again (train 668: a module added to nn/backbones re-keyed 589 rows).
    A module of a name an import the file's run tried and failed looks for runs it again, as the import
    now finds it, and only it; so does a package of the name of a module it executed, which shadows it, and an
    __init__.py added to a namespace package on the way to one, and each taken away again; a top-level
    package added under src/, which may shadow any import, runs every file."""
    # src/pkg/space is a namespace package on the way to pkg.space.sub.used: its import executes no file.
    for name, source in {"src/pkg/__init__.py": "", "src/pkg/space/sub/__init__.py": "",
                         "src/pkg/space/sub/used.py": "def value(): return 1\n",
                         "src/other/__init__.py": "", "src/other/lone.py": "def value(): return 2\n",
                         "src/idle/__init__.py": ""}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(source)
    written(tmp_path, {
        # Imported as it runs, not as it is collected, which every file of the task shares.
        f"test_{name}.py": "import sys\nsys.path.insert(0, 'src')\n"
                           f"def test_{name}():\n"
                           f"    from {package} import value\n"
                           f"    with open('runs-{name}', 'a') as runs: runs.write('x')\n"
                           "    assert value()\n"
                           # An optional module it may find, which its run tries.
                           + ("    try:\n        from other import optional\n    except ImportError:\n"
                              "        pass\n" if name == "lone" else "")
        for name, package in (("uses", "pkg.space.sub.used"), ("lone", "other.lone"))})
    interpreter(tmp_path, "3.12")
    url, _, _ = cache_worker
    monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: "GenuineIntel-6-143")
    cached(monkeypatch, url)
    out = tmp_path / "verdict.json"

    def run():
        ci.task("3.12", ["tests/test_uses.py", "tests/test_lone.py"], "", out, 600.0)
        assert [row["exitCode"] for row in json.loads(out.read_text())["rows"]] == [0, 0]
        return [len((tmp_path / f"runs-{name}").read_text()) for name in ("uses", "lone")]

    pair = ["tests/test_uses.py", "tests/test_lone.py"]
    assert run() == [1, 1]
    assert reusable_now(ci, pair) == [True, True]
    for path, source in (
        ("tests/test_added.py", "def test_added(): pass\n"),
        ("src/idle/new.py", "def value(): return 3\n"),
        ("src/other/extra.py", "def value(): return 4\n"),
        ("src/other/extra.py", None),
        ("tests/test_added.py", None),
    ):
        target = tmp_path / path
        if source is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source)
        assert reusable_now(ci, pair) == [True, True], path
    # Taken away again, the file runs again: a lookup keys these inputs with its last run's set
    # alone, and no main of this checkout names an earlier run (`green_record`).
    # test_lone's last run was alone in its process, so its record holds none of test_uses'
    # package lookups: only test_uses runs on src/pkg/space/__init__.py.
    changes = [
        ("src/other/optional.py", "VALUE = 1\n", [1, 2]),
        ("src/other/optional.py", None, [1, 3]),
        ("src/other/lone/__init__.py", "def value(): return 5\n", [1, 4]),
        ("src/other/lone/__init__.py", None, [1, 5]),
        ("src/pkg/space/__init__.py", "", [2, 5]),
        ("src/pkg/space/__init__.py", None, [3, 5]),
        ("src/top/__init__.py", "", [4, 6]),
    ]
    for path, source, runs in changes:
        if source is None:
            (tmp_path / path).unlink()
            # A package taken away whole, as git leaves no empty directory.
            if not any((tmp_path / path).parent.iterdir()):
                (tmp_path / path).parent.rmdir()
        else:
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).write_text(source)
        assert run() == runs, path
        assert reusable_now(ci, pair) == [True, True], path


def public_step(job):
    import yaml

    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    return next(step["run"] for step in workflow["jobs"][job]["steps"] if "run" in step)


def test_public_ci_uses_the_newest_trusted_receipt_at_the_exact_sha(tmp_path, monkeypatch):
    """Another writer and an older success must not mask the newest trusted failure."""
    gh = tmp_path / "gh"
    # Every page of the commit's statuses, as one list of pages (`--paginate --slurp`).
    gh.write_text('#!/bin/sh\nset -eu\ntest "$1 $2 $3" = "api --paginate --slurp"\n'
                  'test "$4" = "repos/$GITHUB_REPOSITORY/commits/$GITHUB_SHA/statuses?per_page=100"\n'
                  'cat "$RECEIPTS"\n')
    gh.chmod(0o755)
    receipts = tmp_path / "receipts.json"
    monkeypatch.setenv("RECEIPTS", str(receipts))
    monkeypatch.setenv("PATH", os.pathsep.join((str(tmp_path), os.environ["PATH"])))
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/project")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)

    def item(owner, state):
        return {"context": "land-queue", "creator": {"login": owner}, "state": state}

    step = public_step("fleet")
    for state in ("failure", "error", "success"):
        # A first page of another writer's and another context's alone; the trusted ones next, newest first.
        other = [item("outside", "success"), {**item("AshishKumar4", "success"), "context": "x"}]
        trusted = [item("AshishKumar4", state), item("AshishKumar4", "success")]
        receipts.write_text(json.dumps([other, trusted]))
        result = subprocess.run(["bash", "-c", step], capture_output=True, text=True, timeout=4)
        assert result.returncode == int(state != "success")


def test_public_pr_lint_uses_the_merge_base_and_surfaces_the_actual_failing_check(tmp_path):
    checkout = tmp_path / "repo"
    tools = checkout / "tools"
    (tools / "armada").mkdir(parents=True)
    (tools / "armada/ci.py").write_text("print('3.12')\n")
    (checkout / ".python-version").write_text("3.12\n")
    (tools / "install_environment.sh").write_text('test -d "$VIRTUAL_ENV"\n')
    (tools / "check.sh").write_text('printf "%s\\n" "$BASE" > seen-base\ncat lint-result\nexit "$RED"\n')
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/sh\nfor last; do :; done\nmkdir -p "$last/bin"\n')
    uv.chmod(0o755)
    git(checkout, "init", "-q", "-b", "main")
    git(checkout, "add", ".")
    git(checkout, "commit", "-qm", "base")
    base = git(checkout, "rev-parse", "HEAD").strip()
    git(checkout, "checkout", "-qb", "head")
    git(checkout, "commit", "--allow-empty", "-qm", "head")
    git(checkout, "checkout", "-q", "main")
    git(checkout, "commit", "--allow-empty", "-qm", "new main")
    git(checkout, "update-ref", "refs/remotes/origin/main", "main")
    git(checkout, "checkout", "-q", "head")
    diagnostics = checkout / "lint-result"
    diagnostics.write_text("file.py:44: actual finding\n")
    env = {**os.environ, "PATH": os.pathsep.join((str(tmp_path), os.environ["PATH"]))}
    step = public_step("lint")
    for red in (0, 1):
        result = subprocess.run(["bash", "-c", step], cwd=checkout, env={**env, "RED": str(red)},
                                capture_output=True, text=True, timeout=8)
        assert result.returncode == red
        assert (checkout / "seen-base").read_text().strip() == base
        assert result.stdout == diagnostics.read_text()


def test_a_test_past_the_group_target_is_flagged_and_a_new_one_fails(ci, tmp_path, monkeypatch, capsys):
    """A test whose own seconds in a task's run pass the group target (.armada.json's `target`) is flagged
    from the verdict's rows, as no cut can bring its group within the target (every test past the
    target is reported); and with main's durations record, a test it lacks fails the check, while one main
    holds already passes (a new slow test fails its lane's check). A slow machine makes no test slow, nor its
    recorded seconds more."""
    interpreter(tmp_path, "3.12")
    written(tmp_path, {"test_slow.py": "import time\nimport pytest\n"
                       "def test_old(): time.sleep(0.4)\n"
                       "def test_new(): time.sleep(0.6)\n"
                       "def test_quick(): pass\n"
                       "@pytest.mark.parametrize('n', [1, pytest.param(2, id='big')])\n"
                       "def test_sized(n): time.sleep(0.3 * n)\n"})
    (tmp_path / ".verdict").mkdir()
    out = tmp_path / ".verdict/verdict.json"
    verdict = tmp_path / "verdict.json"
    verdict.write_text(json.dumps({"rows": armada_task(ci, monkeypatch, out, "off")}))
    (tmp_path / ".armada.json").write_text(json.dumps({"target": 0.2}))
    base = tmp_path / "base.json"
    base.write_text(json.dumps({f"tests/test_slow.py::{name}": 0.4 for name in ("test_old",
                                                                                 "test_sized[1]")}))

    def slow(*options: str) -> tuple[int, list[str]]:
        monkeypatch.setattr(sys, "argv", ["ci.py", "slow", str(verdict), *options])
        code = ci.main()
        printed = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
        return code, sorted(item["test"].partition("::")[2] for item in printed)

    assert slow() == (0, ["test_new", "test_old", "test_sized[1]", "test_sized[big]"])
    assert slow("--new", str(base)) == (1, ["test_new", "test_sized[big]"])

    # A class that takes the tests it shares with another three times as long: a test is slow by what the
    # faster would take, or by what a task may, once the verdicts that say so are named.
    def on(host: str, **tests: float) -> dict:
        return {"name": f"3.12:tests/test_{host}.py", "exitCode": 0, "host": host,
                "tests": {f"tests/test_paced.py::{name}": seconds for name, seconds in tests.items()}}

    shared = {f"test_{at}": 10.0 for at in range(ci.verdicts.PAIRS)}
    beside = tmp_path / "beside.json"
    beside.write_text(json.dumps({"rows": [on("fast", **shared)]}))
    verdict.write_text(json.dumps({"rows": [
        on("slow", **{name: 3 * seconds for name, seconds in shared.items()}, test_even=600.0,
           test_long=780.0, test_past_a_task=690.0), on("fast", test_long_there=250.0),
        {**on("rare"), "tests": {"tests/test_rare.py::test_seldom": 900.0}}], "sha": "0" * 40}))
    (tmp_path / ".armada.json").write_text(json.dumps({"target": 240}))
    assert slow() == (0, ["test_even", "test_long", "test_long_there", "test_past_a_task", "test_seldom"])
    monkeypatch.setenv(ci.verdicts.BESIDE, str(beside))
    assert slow() == (0, ["test_long", "test_long_there", "test_past_a_task", "test_seldom"])
    assert slow("--new", str(base))[0] == 1
    monkeypatch.setattr(sys, "argv", ["ci.py", "paces", str(verdict)])
    assert ci.main() == 0 and json.loads(capsys.readouterr().out) == {"fast": 1.0, "slow": 3.0}
    # Main's durations record takes them as the faster would, too, and none from a class no verdict paces.
    written(tmp_path, {"test_rare.py": "def test_seldom(): pass\n"})
    record = tmp_path / "tests/test_durations.json"
    record.write_text(json.dumps({"tests/test_rare.py::test_seldom": 100.0}))
    monkeypatch.setattr(ci.verdicts.subprocess, "run",
                        lambda *_, **__: subprocess.CompletedProcess([], 0, "", ""))
    monkeypatch.setattr(sys, "argv", ["ci.py", "durations", str(verdict)])
    assert ci.main() == 0
    recorded = json.loads(record.read_text())
    assert (recorded["tests/test_paced.py::test_even"], recorded["tests/test_rare.py::test_seldom"]) == (
        200.0, 100.0)


def test_a_case_that_missed_a_shared_store_is_cold_whether_it_compiled_or_only_derived(ci):
    """The cases a row's `cold` names, whose times its file's durations take as cold: one that compiled what
    the cache lacked, and one that only derived what the store lacked."""
    cases = ET.fromstring("<testsuite>" + "".join(
        f'<testcase classname="tests.test_t" name="{name}"><properties>'
        f'<property name="{held}" value="{count}"/></properties></testcase>' for name, held, count in (
            ("test_warm", "compiled", 0), ("test_derived", "derived", 2), ("test_compiled", "compiled", 1))
    ) + "</testsuite>")
    assert set(ci.grading.compiled_cold(list(cases))) == {"tests/test_t.py::test_compiled",
                                                          "tests/test_t.py::test_derived"}


def test_structured_collection_grades_errors_and_skipped_imports_without_scraping_stdout(
    ci, tmp_path, monkeypatch,
):
    """The newest Python's collect-only task runs no test and turns a file's row red where it does not import
    or skips on a missing import, a collection's red failing no test of its own; selection
    (`collection.selected`) and collection grading (`ci.collect`) read pytest's structured collect reports
    (`pins.py`), so stdout text resembling error/skip headers never poisons sibling files, ordinary skips
    mentioning `could not import` stay green, and truncated, non-UTF-8 or schema-invalid selection files fall
    back to red rows instead of crashing. The GPUs a file's GPU-marked tests need are reported, and a GPU
    tier's run on one of them runs those that need it (`pins.Tier`)."""
    files = {
        "test_fine.py": "def test_never_run(): raise SystemExit('ran')\n",
        "test_class.py": ("import pytest\ndef test_other(): pass\n"
                          "@pytest.fixture\ndef final():\n    yield\n"
                          "    pytest.importorskip('absent_1', reason='dependency')\n"
                          "def test_runtime(final): pytest.importorskip('absent_2', reason='dependency')\n"
                          "class TestCases:\n"
                          "    def pytest_generate_tests(self, metafunc):\n"
                          "        pytest.importorskip('no_such_module_anywhere')\n"
                          "    def test_item(self): pass\n"),
        "test_noisy.py": (
            "print('ERROR collecting tests/test_fine.py')\n"
            "print('SKIPPED [1] tests/test_fine.py:1: could not import \"fake\"')\n"
            "def test_ok(): pass\n"
        ),
        "test_ordinary_skip.py": (
            "import pytest\n"
            "pytest.skip('optional check: could not import helper on this host', allow_module_level=True)\n"
            "def test_skipped(): pass\n"
        ),
        "test_marked.py": (
            "import pytest\n"
            "@pytest.mark.gpu\n@pytest.mark.generations('sm90', 'sm80')\n"
            "@pytest.mark.parametrize('n', [1, 2])\ndef test_pinned(n): pass\n"
            "@pytest.mark.gpu\n@pytest.mark.parametrize('n', [1,"
            " pytest.param(2, marks=pytest.mark.generations('sm100', beside=True)),"
            " pytest.param(3, marks=pytest.mark.mesh(devices=4))])\ndef test_mixed(n): pass\n"
            "@pytest.mark.gpu\n@pytest.mark.prepares\ndef test_every(): pass\n"
            "@pytest.mark.gpu\n@pytest.mark.generations('sm86')\ndef test_native(): pass\n"
            "def test_cpu(): pass\n"
        ),
        "test_broken.py": "import no_such_module_anywhere\n",
        "test_missing.py": (
            "import pytest\n"
            "pytest.importorskip('no_such_module_anywhere', reason='dependency missing')\n"
            "def test_never(): pass\n"
        ),
    }
    written(tmp_path, files)
    interpreter(tmp_path, "3.14")
    names = [f"tests/{name}" for name in files]
    out = tmp_path / "verdict.json"
    # Keep module output visible through this checkout's own pytest configuration.
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -s\n")
    ci.collect("3.14", names, out, 120.0)
    rows = {row["name"]: row for row in json.loads(out.read_text())["rows"]}
    assert {name: row["exitCode"] for name, row in rows.items()} == {
        "3.14:tests/test_fine.py#collect": 0,
        "3.14:tests/test_noisy.py#collect": 0,
        "3.14:tests/test_ordinary_skip.py#collect": 0,
        "3.14:tests/test_marked.py#collect": 0,
        "3.14:tests/test_broken.py#collect": 1,
        "3.14:tests/test_missing.py#collect": 1,
        "3.14:tests/test_class.py#collect": 1,
    }
    class_id = "tests/test_class.py::TestCases"
    for file, failed in (("broken", "tests/test_broken.py"), ("missing", "tests/test_missing.py"),
                         ("class", class_id)):
        row = rows[f"3.14:tests/test_{file}.py#collect"]
        assert row["kind"] == ci.COLLECT and row["failed"] == [failed]
    # A collection runs no test (test_fine's raises if it does), so its rows count no site moved onto
    # YNNPACK's fusions.
    assert all(row["ynn_switched"] == [] for row in rows.values())
    assert "tests/test_class.py" in rows["3.14:tests/test_class.py#collect"]["collectors"]
    assert class_id not in rows["3.14:tests/test_class.py#collect"]["collectors"]
    ci.task("3.14", ["tests/test_ordinary_skip.py", "tests/test_missing.py", "tests/test_class.py"],
            "", out, 120.0, cache="off")
    executed = {row["name"]: row for row in json.loads(out.read_text())["rows"]}
    assert {name: row["exitCode"] for name, row in executed.items()} == {
        "3.14:tests/test_ordinary_skip.py": 0, "3.14:tests/test_missing.py": 1, "3.14:tests/test_class.py": 1}
    class_row = executed["3.14:tests/test_class.py"]
    assert set(class_row["failed"]) == {class_id, "tests/test_class.py::test_runtime"}
    assert rows["3.14:tests/test_class.py#collect"]["failure_causes"][0] in class_row["failure_causes"]
    assert len({cause["message"] for cause in class_row["failure_causes"] if cause["node"] != class_id}) == 2
    selection = ci.collection.selected("3.14", "not network", names, tolerant=True)
    assert selection.errors == ["tests/test_broken.py"]
    assert set(selection.skipped_imports) == {"tests/test_missing.py", class_id}
    assert "tests/test_fine.py" in selection.nodes and "tests/test_noisy.py" in selection.nodes
    prepared = {"test_mixed[1]", "test_mixed[2]", "test_every", "test_native"}
    pinned = {"test_pinned[1]", "test_pinned[2]"}
    choices = {"any": prepared, "sm80x2": pinned, "sm90x2": pinned,
               "sm100x2": {"test_mixed[2]"}, "sm90x4": {"test_mixed[3]"}}
    assert {file: set(needs) for file, needs in selection.gpu.items()} == {
        "tests/test_marked.py": set(choices)}
    for gpu, expected in choices.items():
        report = tmp_path / f"{gpu}.xml"
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "pins", f"--tier-gpu={gpu}",
                        f"--junitxml={report}", "tests/test_marked.py"], check=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "tools/armada")})
        cases = list(ET.parse(report).iter("testcase"))
        assert {case.get("name") for case in cases} == expected
        assert set(selection.gpu["tests/test_marked.py"][gpu]) == {
            f"tests/test_marked.py::{case.get('name')}" for case in cases}
        assert all(case.find("skipped") is None for case in cases)

    bad = {"nodes": {"tests/test_fine.py": {"lane": [123]}}, "gpu": {}, "errors": [[]],
           "diagnostics": {"tests/test_fine.py": 42}, "skipped_imports": {}}
    for index, payload in enumerate((b"{truncated", b"\xff\xfe\x80", json.dumps(bad).encode())):
        def crashed(cmd, *, _payload=payload, **_kwargs):
            sel = next(arg.partition("=")[2] for arg in cmd if arg.startswith("--selection-out="))
            Path(sel).write_bytes(_payload)
            return subprocess.CompletedProcess(cmd, 1, "", "collector failed")

        monkeypatch.setattr(ci.collection.subprocess, "run", crashed)
        report = tmp_path / f"bad-{index}.json"
        assert ci.collect("3.14", ["tests/test_fine.py"], report, 120.0) == 0
        bad_row, = json.loads(report.read_text())["rows"]
        assert bad_row["exitCode"] == 1 and bad_row["kind"] == ci.COLLECT
        assert bad_row["failed"] == ["tests/test_fine.py"] and bad_row["failure_causes"]


def test_a_whole_verdict_whose_rows_are_not_its_files_collected_tests_is_named(
        ci, tmp_path, monkeypatch, capsys):
    """`ci.py partition VERDICT COLLECTED...`: a whole run's rows on the floor Python against what pytest
    collects: green where each collected test is in one row (a split file's groups and a site's judge
    together, a file CI runs apart left out), and exit 1 naming the file and the tests where one is in no row,
    in two, or in a row and not collected."""
    listed = tmp_path / "collected.txt"
    # A file CI runs apart, as ci.py names them (`SKIPPED`), whichever files those are.
    apart = sorted(ci.SKIPPED)[0]
    listed.write_text("tests/test_a.py::test_one\ntests/test_a.py::test_two[x]\ntests/test_b.py::test_site\n"
                      f"{apart}::test_apart\n\n3 tests collected in 1.0s\n")

    def judged(rows: list[dict]) -> tuple[int, list[tuple[str, str]]]:
        """The exit, and each file named with the test at fault."""
        (tmp_path / "verdict.json").write_text(json.dumps({"rows": rows}))
        monkeypatch.setattr(sys, "argv", ["ci.py", "partition", str(tmp_path / "verdict.json"), str(listed)])
        code, said = ci.main(), capsys.readouterr().out.splitlines()[1:]
        return code, [(line.partition(": ")[0], line.rpartition(": ")[2]) for line in said]

    whole = [{"name": "3.12:tests/test_a.py#1/2", "tests": {"tests/test_a.py::test_one": 1.0}},
             {"name": "3.12:tests/test_a.py#2/2", "tests": {"tests/test_a.py::test_two[x]": 1.0}},
             {"name": "3.12:tests/test_b.py#test_site", "tests": {"tests/test_b.py::test_site": 9.0}},
             {"name": "3.14:tests/test_a.py", "tests": {"tests/test_a.py::test_one": 1.0}},
             {"name": "3.12-test_b-0123456789ab-draws-0-8"}]
    assert judged(whole) == (0, [])
    assert judged([whole[0], whole[0], *whole[2:], {"name": "3.12:tests/test_c.py", "tests": {
        "tests/test_c.py::test_gone": 1.0}}]) == (1, [
            ("tests/test_a.py", "test_two[x]"), ("tests/test_a.py", "test_one"),
            ("tests/test_c.py", "test_gone")])
