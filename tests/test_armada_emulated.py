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
    folded = ci.folded_entries(record, verdict, 30.0, rows)
    assert folded[f"{FILE}::test_e"] == 1.0 != folded["tests/test_a.py::test_a"]


def test_an_emulated_task_is_priced_by_emulated_runs_alone_and_carries_the_wall_its_parts_may_take(ci):
    """An emulated task weighs what its rows ran emulated, else `EMULATED_SECONDS` each, never a timeout's
    seconds; an open deadline of one part stands beside the weight with the other's seconds before it, as the
    two run in turn. CPU runs and deadlines price none of it, and another interpreter's emulated runs do."""
    each, (own, users) = ci.planning.EMULATED_SECONDS, ROWS
    pair = [(FILE, ""), (FILE, "@users")]
    for timings, rows, target, weight, deadline in (
            ({"rows": {users: 700.0}}, pair, None, 700.0 + each, None),
            ({"rows": {own: 200.0}}, pair, None, 200.0 + each, None),
            ({"rows": {own: 100.0, users: 900.0}, "deadline_rows": [users]}, pair, None, 100.0 + each,
             1000.0),
            ({"rows": {users: 900.0}, "deadline_rows": [users]}, pair, None, 2 * each, each + 900.0),
            ({"files": {own: 900.0}, "deadline_files": [own]}, pair, None, 2 * each, each + 900.0),
            ({"rows": {own: 200.0}, "active_deadlines": {own: {"seconds": 850.0}}}, pair, None, 200.0 + each,
             each + 850.0),
            ({"rows": {own: 900.0}, "deadline_rows": [own], "files": {own: 250.0}}, pair, None, 250.0 + each,
             each + 900.0),
            ({"rows": {own: 400.0}, "deadline_rows": [own]}, pair[:1], 300.0, each, 400.0)):
        [entry] = ci.planning.emulated_entries("3.12", {FILE: rows}, {"emulated": timings}, {},
                                               **({} if target is None else {"target": target}))
        assert (entry["weight"], entry.get("unresolved_deadline")) == (weight, deadline), timings
    cpu = {"rows": {own: 900.0, f"3.14:{FILE}": 180.0}, "deadline_rows": [own],
           "active_deadlines": {own: {"seconds": 900.0}}}
    for timings, weight in ((cpu, 2 * each),
                            ({**cpu, "emulated": {"rows": {f"3.14:{FILE}": 200.0}}}, 200.0 + each)):
        [entry] = [entry for entry in ci.plan(650.0, timings) if entry.get("gpu")]
        assert (entry["weight"], entry.get("unresolved_deadline")) == (weight, None)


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


def test_a_lanes_units_run_in_turn_within_its_tasks_deadline_and_one_left_none_is_stale(ci, tmp_path, lane,
                                                                                        monkeypatch):
    """Each unit is given what its task has left: all of it, then what the first unit left, less what passed
    before the lane started where the task says when it ends (`DEW_TASK_DEADLINE_AT`), a dry prepare's too. A
    unit the first left nothing never starts, its row stale."""
    ran: list[tuple[str, float]] = []
    seconds: list[float | None] = [1000.0, None]

    def tested(python, files, group, out, within, *rest, variant="", **named):
        """One unit: its seconds, or past what it was given."""
        name, took = ci.row(python, files[0], ci.varied(group, variant)), seconds[bool(variant)]
        ran.append((name, within))
        lane.now += within + 5.0 if took is None else took
        row = {"exitCode": 0} if took is not None else {"exitCode": 1, "kind": "deadline"}
        out.write_text(json.dumps({"rows": [{"name": name, "seconds": 1.0, "attempt_scope": "full", **row}]}))
        return 0

    monkeypatch.setattr(ci, "tested", tested)
    monkeypatch.setattr(ci.lanes.time, "monotonic", lambda: lane.now)
    monkeypatch.setattr(ci.lanes.time, "time", lambda: 5000.0)
    for ends, within in ((None, 1680.0), ("6480.0", 1480.0)):
        if ends is not None:
            monkeypatch.setenv("DEW_TASK_DEADLINE_AT", ends)
        ran.clear()
        lane.now = 0.0
        assert lane.rows() == [(ROWS[0], 0, None), (ROWS[1], 1, "deadline")]
        assert ran == [(ROWS[0], within), (ROWS[1], within - 1000.0)]
    assert lane.measured_until[-1] == 1480.0
    seconds[0], lane.now = None, 0.0
    ran.clear()
    assert lane.rows() == [(ROWS[0], 1, "deadline"), (ROWS[1], 1, ci.grading.STALE)] and len(ran) == 1

    prepared: list[float] = []
    monkeypatch.setattr(ci, "gpu_prepared", lambda *rest, deadline, **named: prepared.append(deadline) or 0)
    parser = ci.command_line.parser(ci.PYTHONS, ci.session.DEADLINE)
    asked = parser.parse_args(["gpu-lane", "--prepare", f"--tests={FILE}", f"--out={tmp_path / 'out.json'}",
                               "--processes=1", "--deadline=3600", "--task-deadline=500"])
    assert ci.lane_asked(parser, asked) == 0 and prepared == [500.0]


def test_a_lane_that_cannot_start_rows_every_planned_test_stale_or_its_fixtures_as_the_machines_fault(
        ci, tmp_path, lane, monkeypatch):
    """A lane past its task's end before it starts, or whose GPU does not answer within what is left, writes
    each row its plan names stale and starts nothing more; one whose fixtures did not arrive, or may arrive
    later (exit 75), a dry prepare's too, writes them `fixture_infra` (row 19221)."""
    def late(command, timeout):
        raise subprocess.TimeoutExpired(command, timeout)

    def prepared(**named) -> list[tuple[str, str | None]]:
        out = tmp_path / "prepared.json"
        assert ci.gpu_prepared("3.12", [FILE], out, processes=1, deadline=10.0, **named) == 1
        return [(row["name"], row.get("kind")) for row in json.loads(out.read_text())["rows"]]

    def kinds(exits: int = 0) -> list[tuple[str, str | None]]:
        return [(name, kind) for name, _, kind in lane.rows(exits=exits, expected_rows=ROWS)]

    stale = [(name, ci.grading.STALE) for name in ROWS]
    unfetched = [(name, "fixture_infra") for name in ROWS]
    monkeypatch.setattr(ci.lanes.time, "time", lambda: 5000.0)
    monkeypatch.setattr(ci.lanes.time, "monotonic", lambda: 0.0)
    fetches, asked = lane.answers["fetched_fixtures.py"], []

    monkeypatch.setenv("DEW_TASK_DEADLINE_AT", "4999.0")
    lane.answers[""] = lambda command, timeout: pytest.fail(f"started {command}")
    lane.answers.pop("fetched_fixtures.py")
    assert kinds() == stale
    lane.answers.clear()

    monkeypatch.setenv("DEW_TASK_DEADLINE_AT", "5010.0")
    lane.answers["fetched_fixtures.py"] = late
    assert kinds(exits=3) == unfetched == prepared(expected_rows=ROWS)
    lane.answers["fetched_fixtures.py"] = lambda command, timeout: subprocess.CompletedProcess(command, 75,
                                                                                               "", "")
    assert prepared() == unfetched[:1]

    lane.answers.update({"fetched_fixtures.py": fetches,
                         "nvidia-smi": lambda command,
                         timeout: asked.append(timeout) or late(command, timeout)})
    monkeypatch.setattr(ci.run_keys, "gpu_query", lane.gpu_query)
    assert kinds() == stale and asked == [10.0]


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
    for name in ("DEW_TASK_DEADLINE_AT", ci.RECORDS, ci.run_keys.BASELINES):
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
        return ci.Processes((0, "", False, "", set(), set(), {}), [], [], 1, [f"{FILE}::test_e"], {})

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
                    held_class=None)
    assert asked == [False]


def test_a_red_unit_revokes_its_greens_though_no_verdict_of_it_can_be_written(ci, tmp_path, recording,
                                                                              monkeypatch):
    """A red run begins its row's new epoch where the task's joined verdict cannot be written (row 19207), its
    own cannot (19243), or, under trainci's outbox, whose request no verdict then carries."""
    revoked: list[str] = []

    def ran(base, env_of, recycle, root, ends, grace, files, *rest):
        report(files[0], failed=True)
        return ci.Processes((1, "boom", False, "", set(), set(), {}), [], [], 1, [f"{FILE}::test_e"], {})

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
