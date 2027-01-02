"""A train's rows on emulated GPUs (tools/armada/planning.py's `emulated_entries`): each test file
tools/emulated_ci.txt lists runs as a task of its own on a Train CI node's GPU, inside the pinned
nvgpu-lean bundle, and no CPU task of the plan runs it."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from armada_support import interpreter, loaded, written

FILE = "tests/test_gpu_e.py"
ROWS = [f"3.12:{FILE}", f"3.12:{FILE}#@users"]
"""The rows of the emulated file: its own, and its user-process tests'."""

HELD = "emulated-h100"


@pytest.fixture
def ci(tmp_path, monkeypatch):
    """The CI's tools over a checkout of one CPU file and one listed to run on emulated GPUs."""
    module = loaded(tmp_path, monkeypatch)
    written(tmp_path, {"test_a.py": "def test_a():\n    pass\n",
                       "test_gpu_e.py": "import pytest\n\n\ndef test_e():\n    pass\n\n\n"
                                        "@pytest.mark.users_process\ndef test_u():\n    pass\n"})
    (tmp_path / "tests/test_durations.json").write_text(json.dumps(
        {"tests/test_a.py::test_a": 1.0, f"{FILE}::test_e": 1.0, f"{FILE}::test_u": 1.0}))
    interpreter(tmp_path, "3.12")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/emulated_ci.txt").write_text(f"# on emulated GPUs\n{FILE}\n")
    return module


def test_a_listed_file_runs_on_emulated_gpus_alone_as_a_task_of_its_own(ci, tmp_path, monkeypatch):
    """Listed, a file's rows are one task's, on a node with a GPU to give it (`gpu`), CI's GPU lane run in the
    emulator's wrapper: the file's own, and its user-process tests', every row the lane writes; the plan's
    reach holds them. The other files' rows stay on the CPU tasks, as does the listed file's newest-Python
    row, in a whole plan and in one of it alone; and its emulated seconds never fold into the recorded CPU
    durations, once unlisted too. Unlisted, the file is a CPU task's row."""
    def holding(row: str, **scope) -> list[dict]:
        return [entry for entry in ci.plan(30.0, {}, **scope) if row in entry["rows"]]

    [emulated] = holding(ROWS[0])
    assert (emulated["gpu"], emulated["rows"]) == (1, ROWS)
    assert emulated["command"][:7] == ["env", "NVGPU_LEAN_GPU=h100x2", "bash", "tools/nvgpu_lean_run.sh",
                                       "python3", "tools/armada/ci.py", "gpu-lane"]
    assert {f"--task-deadline={int(ci.session.DEADLINE)}",
            f"--expected-rows={' '.join(ROWS)}"} <= set(emulated["command"])
    [other] = holding("3.12:tests/test_a.py")
    assert "gpu" not in other
    planned: dict = {}
    ci.plan(30.0, {}, reach=planned)
    assert {(FILE, ""), (FILE, "@users")} <= set(planned["3.12"][0])

    with monkeypatch.context() as newest:
        newest.setattr(ci, "NEWEST_FILES", (FILE,))
        for scope in ({}, {"selected": ("3.14", [FILE])}):
            [entry] = holding(f"3.14:{FILE}", **scope)
            assert "gpu" not in entry
        assert [entry["gpu"] for entry in ci.plan(30.0, {}, selected=("3.12", [FILE]))] == [1]

    (tmp_path / "tools/emulated_ci.txt").unlink()
    [cpu] = holding(ROWS[0])
    assert "gpu" not in cpu
    green = {"exitCode": 0, "attempt_scope": "full"}
    verdict = {"sha": "0" * 40, "rows": [
        {"name": "3.12:tests/test_a.py", "seconds": 12.0, "tests": {"tests/test_a.py::test_a": 12.0},
         **green},
        {"name": ROWS[0], "seconds": 400.0, "execution_mode": "emulated",
         "tests": {f"{FILE}::test_e": 400.0}, **green}]}
    monkeypatch.setattr(subprocess, "run", lambda *rest, **named: subprocess.CompletedProcess([], 0, "", ""))
    rows = ci.verdict_rows(verdict)
    assert list(rows) == ["tests/test_a.py"]
    record = {"tests/test_a.py::test_a": 1.0, f"{FILE}::test_e": 1.0}
    folded = ci.folded_entries(record, 30.0, rows)
    assert folded[f"{FILE}::test_e"] == 1.0 != folded["tests/test_a.py::test_a"]


@pytest.fixture
def lane(ci, tmp_path, monkeypatch):
    """CI's GPU lane over the emulated file, its machine standing in: a GPU, a clock (`now`), and each program
    it starts answered (`answers`, by a word of its command)."""
    real = subprocess.run
    held = SimpleNamespace(now=0.0, measured_until=[], answers={
        "fetched_fixtures.py": lambda command, timeout: subprocess.CompletedProcess(command, 0, "", "")})

    def run(command, *rest, **named):
        for word, answer in held.answers.items():
            if any(word in str(part) for part in command):
                return answer(command, named.get("timeout"))
        return real(command, *rest, **named)

    def measures(python, units, *rest, until=None):
        held.measured_until.append(until)
        return dict.fromkeys(units)

    def rows(out: str = "lane.json", exits: int = 0, **named) -> list[tuple[str, int, str | None]]:
        """The rows the lane writes within a 1,680 s task."""
        path = tmp_path / out
        assert ci.gpu_lane("3.12", [FILE], path, processes=1, deadline=3600.0, task_deadline=1680.0,
                           **{"cache": "off", **named}) == exits
        return [(row["name"], row["exitCode"], row.get("kind"))
                for row in json.loads(path.read_text())["rows"]]

    held.rows, held.gpu_query = rows, ci.run_keys.gpu_query
    monkeypatch.setenv("DEW_XLA_CACHE_TOKEN", "token")
    monkeypatch.delenv("DEW_TASK_DEADLINE_AT", raising=False)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(ci.run_keys, "gpu_query", lambda *rest, **named: ["81920,0"])
    monkeypatch.setattr(ci.run_keys, "device_class", lambda *rest, **named: HELD)
    monkeypatch.setattr(ci, "lane_measures", measures)
    monkeypatch.setattr(ci.gpu_measures, "prepared_needs", lambda *rest: {})
    monkeypatch.setattr(ci.gpu_measures, "carried_needs", lambda *rest: {})
    monkeypatch.setattr(ci, "lane_inputs", lambda *rest: "common")
    return held


def report(path: Path, failed: bool = False) -> None:
    """The emulated file's one test as pytest reports it."""
    said = '<failure message="boom"/>' if failed else ""
    path.write_text(f'<testsuite><testcase classname="{FILE[:-3].replace("/",
                                                                         ".")}" name="test_e" time="1.0">'
                    f"{said}</testcase></testsuite>")


@pytest.fixture
def recording(ci, monkeypatch):
    """The shared test cache as a recording task sees it, its store standing in, each run's one input the
    emulated file."""
    for name, value in (("DEW_XLA_CACHE_TOKEN", "token"), ("DEW_XLA_CACHE_URL", "https://cache.invalid")):
        monkeypatch.setenv(name, value)
    for name in ("DEW_TASK_DEADLINE_AT", ci.RECORDS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ci.run_keys, "digest_table", lambda *rest, **named: lambda: None)
    monkeypatch.setattr(ci.run_keys, "installed", lambda *rest: {})
    monkeypatch.setattr(ci.run_keys, "written", lambda *rest, **named: True)
    monkeypatch.setattr(ci.run_keys.followed, "recorded", lambda *rest: {
        FILE: {"depends": [FILE], "reads": [], "peak": None, "shares": 0, "pools": 0}})


def test_a_lane_records_each_unit_on_the_inputs_it_ran_before_the_next_one_runs(ci, tmp_path, lane, recording,
                                                                               monkeypatch):
    """A lane asks its device class once, before its units, and looks up, records and points at results by it.
    Each unit's verdict is written and then its row recorded, over its inputs as it ran them, before the next
    unit runs, which may change them. A task that records nothing asks no class."""
    asked, looked, epochs, events, inputs, verdicts = [], [], [], [], {}, []
    source, out = tmp_path / FILE, tmp_path / "lane.json"

    def device_class(network: bool = False, *, timeout: float | None = None) -> str:
        asked.append(network)
        return HELD

    def green_record(python, name, split, common, token, classes, *rest, until=None, **named) -> None:
        looked.append((HELD in classes, until is not None))

    def ran(base, env_of, recycle, root, ends, grace, files, named, *rest):
        events.append(f"ran {named[2]}")
        if named[2]:
            source.write_text(source.read_text() + "\n# changed by the second unit\n")
        report(files[0])
        return ci.Processes(ci.Finished(0, opened=set(), ended=1.0), [], [], 1, [f"{FILE}::test_e"], {})

    def epoch(python, name, held, *rest) -> str:
        events.append(f"recorded {name}")
        inputs[name] = source.read_text()
        verdicts.append([(row["exitCode"], row.get("kind")) for row in json.loads(out.read_text())["rows"]])
        epochs.append(held)
        return "epoch"

    monkeypatch.setenv("DEW_PUBLISH_RESULT_POINTERS", "1")
    monkeypatch.setattr(ci.run_keys, "device_class", device_class)
    monkeypatch.setattr(ci, "green_record", green_record)
    monkeypatch.setattr(ci, "epochs_of", lambda python, rows, common, held, until: epochs.append(held) or {})
    monkeypatch.setattr(ci, "ran_in_processes", ran)
    monkeypatch.setattr(ci.run_keys, "epoch_ran_in", epoch)
    monkeypatch.setattr(ci.run_keys, "write_result", lambda *rest, **named: True)
    before = source.read_text()
    assert lane.rows(cache="on") == [(name, 0, None) for name in ROWS]
    assert events == ["ran ", f"recorded {ROWS[0]}", "ran @users", f"recorded {ROWS[1]}"]
    assert inputs[ROWS[0]] == before != inputs[ROWS[1]]
    assert verdicts == [[(0, None), (1, ci.grading.STALE)], [(0, None), (0, None)]]
    assert epochs == [HELD] * 4 and looked and all(classed and bounded for classed, bounded in looked)
    assert [row["result_pointer"]["class"] for row in json.loads(out.read_text())["rows"]] == [HELD] * 2
    ci.kept_records("3.12", [], [], tmp_path / "none.json", (tmp_path / "l", tmp_path / "u"), "common",
                    network=False, began_in=None, recording=False, reads=(set(), set(), None), reds={},
                    ended=0.0, held_class=None)
    assert asked == [False]


def test_a_red_unit_revokes_its_greens_though_no_verdict_of_it_can_be_written(ci, tmp_path, recording,
                                                                              monkeypatch):
    """A red run begins its row's new epoch where the task's joined verdict cannot be written (row 19207), its
    own cannot (19243), or, under trainci's outbox, whose request no verdict then carries."""
    revoked: list[str] = []

    def ran(base, env_of, recycle, root, ends, grace, files, *rest):
        report(files[0], failed=True)
        return ci.Processes(ci.Finished(1, "boom", opened=set()), [], [], 1, [f"{FILE}::test_e"], {})

    def full(*rest, **named) -> None:
        raise OSError("ENOSPC")

    monkeypatch.setattr(ci, "ran_in_processes", ran)
    monkeypatch.setattr(ci, "epochs_of", lambda *rest, **named: {})
    monkeypatch.setattr(ci.run_keys, "revoked", lambda python, name, *rest: revoked.append(name) or "f" * 32)

    def tested(**named) -> None:
        with pytest.raises(OSError):
            ci.tested("3.12", [FILE], "", tmp_path / "red.json", 60.0, "off", 5.0, "common", {},
                      held_class=HELD,
                      **named)

    tested(on_local_verdict=full)
    monkeypatch.setattr(ci.running, "write_verdict", full)
    tested()
    monkeypatch.setenv("DEW_REQUIRED_OUTBOX_STORE", "https://cache.invalid")
    monkeypatch.setenv("DEW_OUTBOX_EPOCHS", "1")
    tested()
    assert revoked == [ROWS[0]] * 3
