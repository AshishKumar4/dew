"""A train's rows on emulated GPUs (tools/armada/planning.py's `emulated_entries`): each test file
tools/emulated_ci.txt lists runs as a task of its own on a Train CI node's GPU, inside the pinned
nvgpu-lean bundle, and no CPU task of the plan runs it."""

import json

import pytest
from armada_support import interpreter, loaded, written


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


EMULATED = """import pytest


def test_e():
    pass


@pytest.mark.users_process
def test_u():
    pass
"""


def test_a_listed_file_runs_on_emulated_gpus_alone_as_a_task_of_its_own(ci, tmp_path, monkeypatch):
    """Listed, a file's rows are one task's, on a node with a GPU to give it (`gpu`), CI's GPU lane run in
    the emulator's wrapper: the file's own, and its user-process tests' (`#@users`), every row the lane
    writes; the plan's reach holds them as it held the file's CPU row. The other files' rows stay on the CPU
    tasks. Unlisted, the file is a CPU task's row."""
    written(tmp_path, {"test_a.py": "def test_a():\n    pass\n", "test_gpu_e.py": EMULATED})
    (tmp_path / "tests/test_durations.json").write_text(json.dumps(
        {"tests/test_a.py::test_a": 1.0, "tests/test_gpu_e.py::test_e": 1.0,
         "tests/test_gpu_e.py::test_u": 1.0}))
    interpreter(tmp_path, "3.12")

    def holding(row: str) -> list[dict]:
        return [entry for entry in ci.plan(30.0, {}) if row in entry["rows"]]

    [cpu] = holding("3.12:tests/test_gpu_e.py")
    assert "gpu" not in cpu
    (tmp_path / "tools").mkdir(exist_ok=True)
    (tmp_path / "tools/emulated_ci.txt").write_text("# on emulated GPUs\ntests/test_gpu_e.py\n")
    [emulated] = holding("3.12:tests/test_gpu_e.py")
    assert emulated["gpu"] == 1
    assert emulated["rows"] == ["3.12:tests/test_gpu_e.py", "3.12:tests/test_gpu_e.py#@users"]
    wrapper, lane = emulated["command"][:4], emulated["command"][4:7]
    assert wrapper == ["env", "NVGPU_LEAN_GPU=h100x2", "bash", "tools/nvgpu_lean_run.sh"]
    assert lane == ["python3", "tools/armada/ci.py", "gpu-lane"]
    assert f"--task-deadline={int(ci.session.DEADLINE)}" in emulated["command"]
    assert f"--expected-rows={' '.join(emulated['rows'])}" in emulated["command"]
    assert len(holding("3.12:tests/test_a.py")) == 1 and "gpu" not in holding("3.12:tests/test_a.py")[0]
    planned: dict = {}
    ci.plan(30.0, {}, reach=planned)
    assert {("tests/test_gpu_e.py", ""), ("tests/test_gpu_e.py", "@users")} <= set(planned["3.12"][0])
    # Emulated pricing consumes only execution-mode-scoped `timings['emulated']` observations (never CPU
    # rows/deadlines, even across `borrowed`), composes serial wall risk across sequential components, and
    # keeps fallback additive weights free of timeout seconds.
    emu_f = "tests/test_gpu_e.py"
    emu_rows = {emu_f: [(emu_f, ""), (emu_f, "@users")]}
    emu_s = ci.planning.EMULATED_SECONDS
    for emu_body, want_w, want_dl in (
        ({"rows": {f"3.12:{emu_f}#@users": 700.0}}, 700.0 + emu_s, None),
        ({"rows": {f"3.12:{emu_f}": 200.0}}, 200.0 + emu_s, None),
        ({"rows": {f"3.12:{emu_f}": 100.0, f"3.12:{emu_f}#@users": 900.0},
          "deadline_rows": [f"3.12:{emu_f}#@users"]}, 100.0 + emu_s, 1000.0),
        ({"rows": {f"3.12:{emu_f}#@users": 900.0}, "deadline_rows": [f"3.12:{emu_f}#@users"]},
         2.0 * emu_s, emu_s + 900.0),
        ({"files": {f"3.12:{emu_f}": 900.0}, "deadline_files": [f"3.12:{emu_f}"]},
         2.0 * emu_s, emu_s + 900.0),
        ({"rows": {f"3.12:{emu_f}": 200.0}, "active_deadlines": {f"3.12:{emu_f}": {"seconds": 850.0}}},
         200.0 + emu_s, emu_s + 850.0),
        ({"rows": {f"3.12:{emu_f}": 900.0}, "deadline_rows": [f"3.12:{emu_f}"],
          "files": {f"3.12:{emu_f}": 250.0}}, 250.0 + emu_s, emu_s + 900.0),
    ):
        [emu_got] = ci.planning.emulated_entries("3.12", emu_rows, {"emulated": emu_body}, {})
        assert emu_got["weight"] == want_w and emu_got.get("unresolved_deadline") == want_dl
    [one_dl] = ci.planning.emulated_entries(
        "3.12", {emu_f: [(emu_f, "")]},
        {"emulated": {"rows": {f"3.12:{emu_f}": 400.0}, "deadline_rows": [f"3.12:{emu_f}"]}},
        {}, target=300.0,
    )
    assert one_dl["weight"] == emu_s and one_dl.get("unresolved_deadline") == 400.0
    cpu_only = {
        "rows": {f"3.12:{emu_f}": 900.0, f"3.14:{emu_f}": 180.0},
        "deadline_rows": [f"3.12:{emu_f}"],
        "active_deadlines": {f"3.12:{emu_f}": {"seconds": 900.0}},
    }
    [iso_emu] = [e for e in ci.plan(650.0, cpu_only) if e.get("gpu") == 1]
    assert iso_emu["weight"] == 2.0 * emu_s and iso_emu.get("unresolved_deadline") is None
    # Mode-scoped borrowing transfers `3.14` emulated observations to `3.12` without reading CPU rows.
    [borrowed_emu] = [
        e for e in ci.plan(650.0, {**cpu_only, "emulated": {"rows": {f"3.14:{emu_f}": 200.0}}})
        if e.get("gpu") == 1
    ]
    assert borrowed_emu["weight"] == 200.0 + emu_s and borrowed_emu.get("unresolved_deadline") is None
    # Retain split-pricing regression coverage on an ordinary CPU file (unproven partial split stays wall
    # risk, complete split coexists with whole-file timeout, completed split supplies additive weight) without
    # fabricating impossible numeric splits on emulated-GPU files (row 19188).
    cpu_f = "tests/test_a.py"
    for split_body, want_w, want_dl in (
        ({"rows": {f"3.12:{cpu_f}#2/3": 900.0}, "unproven_rows": [f"3.12:{cpu_f}#2/3"]},
         None, 900.0),
        ({"rows": {f"3.12:{cpu_f}": 900.0, f"3.12:{cpu_f}#1/2": 120.0, f"3.12:{cpu_f}#2/2": 130.0},
          "deadline_rows": [f"3.12:{cpu_f}"]}, 250.0, 900.0),
        ({"rows": {f"3.12:{cpu_f}#1/2": 700.0, f"3.12:{cpu_f}#2/2": 100.0}}, 800.0, None),
    ):
        obs = ci.packing.row_observations(split_body, "3.12", {cpu_f})
        histories = ci.packing.cut_histories([cpu_f], split_body, "3.12", observations=obs)
        hist = histories[cpu_f]
        mw = ci.packing.measured_weights([cpu_f], split_body, "3.12", histories)[cpu_f]
        assert (None if mw is None else mw.seconds) == want_w
        alt = ci.cuts.deadline_observation(
            ci.session, hist, heavier_than=0.0,
            exclude_cut=(None if mw is None else mw.cut), limit=650.0,
        )
        whole_dl = hist.whole.seconds if (hist.whole is not None and hist.whole.deadline) else None
        alt_dl = None if alt is None else alt.heaviest
        got_dl = max((x for x in (whole_dl, alt_dl) if x is not None), default=None)
        assert got_dl == want_dl
    _assert_emulated_task_deadline(ci, tmp_path, monkeypatch, emu_f)
    _assert_emulated_scope_and_fold(ci, tmp_path, monkeypatch, emu_f)


def _assert_emulated_scope_and_fold(ci, tmp_path, monkeypatch, emu_f: str) -> None:
    """Verify newest-Python scoped planning parity and non-CPU row exclusion from CPU duration folding."""
    # 1. Listing a NEWEST_FILES entry for emulation preserves its 3.14 CPU row in both full and scoped plans.
    with monkeypatch.context() as mp:
        mp.setattr(ci, "NEWEST_FILES", (emu_f,))
        full_314 = [e for e in ci.plan(30.0, {}) if e["python"] == "3.14" and f"3.14:{emu_f}" in e["rows"]]
        scoped_314 = [
            e for e in ci.plan(30.0, {}, selected=("3.14", [emu_f]))
            if e["python"] == "3.14" and f"3.14:{emu_f}" in e["rows"]
        ]
        scoped_312 = ci.plan(30.0, {}, selected=("3.12", [emu_f]))
    assert len(full_314) == 1 and "gpu" not in full_314[0]
    assert len(scoped_314) == 1 and "gpu" not in scoped_314[0] and scoped_314[0]["rows"] == [f"3.14:{emu_f}"]
    assert len(scoped_312) == 1 and scoped_312[0]["gpu"] == 1
    # 2. `verdict_rows` excludes emulated-mode rows from CPU `test_durations.json` even after delisting.
    (tmp_path / "tools/emulated_ci.txt").unlink()
    verdict = {
        "sha": "0" * 40,
        "rows": [
            {"name": "3.12:tests/test_a.py", "exitCode": 0, "seconds": 12.0, "attempt_scope": "full",
             "tests": {"tests/test_a.py::test_a": 12.0}},
            {"name": f"3.12:{emu_f}", "exitCode": 0, "seconds": 400.0, "attempt_scope": "full",
             "execution_mode": "emulated", "tests": {f"{emu_f}::test_e": 400.0}},
        ],
    }
    with monkeypatch.context() as mp:
        import subprocess

        mp.setattr(
            ci.verdicts.subprocess, "run",
            lambda *_a, **_kw: subprocess.CompletedProcess([], 0, "", ""),
        )
        by_file = ci.verdict_rows(verdict)
    assert list(by_file) == ["tests/test_a.py"]
    folded = ci.folded_entries(
        {"tests/test_a.py::test_a": 1.0, f"{emu_f}::test_e": 1.0}, verdict, 30.0, by_file,
    )
    assert folded[f"{emu_f}::test_e"] == 1.0 and folded["tests/test_a.py::test_a"] != 1.0


def _assert_emulated_task_deadline(ci, tmp_path, monkeypatch, emu_f: str) -> None:
    """Verify serial `gpu_lane --task-deadline` budget propagation, bootstrap deduction, and stale rows."""
    clock = [0.0]
    seen_deadlines: list[tuple[str, float]] = []

    def fake_tested(python, files, group, out, unit_dl, *_a, variant="", **_kw):
        row_id = ci.row(python, files[0], ci.varied(group, variant))
        seen_deadlines.append((row_id, unit_dl))
        if not variant:
            clock[0] += 1000.0
            row = {"name": row_id, "exitCode": 0, "seconds": 1000.0, "attempt_scope": "full"}
        else:
            clock[0] += unit_dl
            row = {"name": row_id, "exitCode": 1, "seconds": unit_dl, "kind": "deadline"}
        out.write_text(json.dumps({"rows": [row]}))
        return 0

    with monkeypatch.context() as mp:
        import subprocess

        orig_run = ci.lanes.subprocess.run

        def fake_lane_run(cmd, *a, **kw):
            if any("fetched_fixtures.py" in str(part) for part in cmd):
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return orig_run(cmd, *a, **kw)

        mp.setenv("DEW_XLA_CACHE_TOKEN", "tok")
        mp.delenv("DEW_TASK_DEADLINE_AT", raising=False)
        mp.setattr(ci.lanes.time, "monotonic", lambda: clock[0])
        mp.setattr(ci.lanes.subprocess, "run", fake_lane_run)
        orig_gpu_query = ci.run_keys.gpu_query
        seen_measure_until: list[float | None] = []

        def fake_measures(_p, units, *_a, until=None):
            seen_measure_until.append(until)
            return dict.fromkeys(units)

        mp.setattr(ci.run_keys, "gpu_query", lambda *_a, **_kw: ["81920,0"])
        mp.setattr(ci.run_keys, "device_class", lambda *_a, **_kw: "emulated-h100")
        mp.setattr(ci, "lane_measures", fake_measures)
        mp.setattr(ci.gpu_measures, "prepared_needs", lambda *_a: {})
        mp.setattr(ci.gpu_measures, "carried_needs", lambda *_a: {})
        mp.setattr(ci, "lane_inputs", lambda *_a: "common")
        mp.setattr(ci, "tested", fake_tested)
        def run_lane(out_p, **kw):
            assert ci.gpu_lane(
                "3.12", [emu_f], out_p, cache="off", processes=1, deadline=3600.0,
                task_deadline=1680.0, **kw,
            ) == 0
            return json.loads(out_p.read_text())["rows"]

        published = run_lane(tmp_path / "emu-verdict.json")
        assert seen_deadlines == [(f"3.12:{emu_f}", 1680.0), (f"3.12:{emu_f}#@users", 680.0)]
        assert [(r["name"], r["exitCode"], r.get("kind")) for r in published] == [
            (f"3.12:{emu_f}", 0, None),
            (f"3.12:{emu_f}#@users", 1, "deadline"),
        ]
        # Pre-bootstrap absolute deadline stamped in `DEW_TASK_DEADLINE_AT` bounds the lane,
        # `lane_asked --prepare --task-deadline` honors it, and pre-run expiry / TimeoutExpired emit
        # every planned row (`--expected-rows`) as stale without starting remaining setup stages.
        clock[0] = 0.0
        seen_deadlines.clear()
        mp.setattr(ci.lanes.time, "time", lambda: 5000.0)
        mp.setenv("DEW_TASK_DEADLINE_AT", "6480.0")
        out_boot = tmp_path / "emu-verdict-boot.json"
        run_lane(out_boot)
        assert seen_deadlines == [(f"3.12:{emu_f}", 1480.0), (f"3.12:{emu_f}#@users", 480.0)]
        prep_seen: list[float] = []
        mp.setattr(ci, "gpu_prepared", lambda *_a, deadline, **_kw: (prep_seen.append(deadline), 0)[1])
        parser = ci.command_line.parser(ci.PYTHONS, ci.session.DEADLINE)
        prep_args = parser.parse_args([
            "gpu-lane", "--prepare", f"--tests={emu_f}", f"--out={out_boot}",
            "--processes=1", "--deadline=3600", "--task-deadline=500",
        ])
        assert ci.lane_asked(parser, prep_args) == 0 and prep_seen == [500.0]
        _assert_emulated_preflight_expiry(
            ci, tmp_path, monkeypatch, emu_f, run_lane, fake_lane_run, orig_gpu_query, seen_measure_until,
        )
        mp.delenv("DEW_TASK_DEADLINE_AT", raising=False)
        # When unit 1 exhausts the entire task deadline, unit 2 never starts and emits a stale row.
        clock[0] = 0.0
        seen_deadlines.clear()

        def exhaust_first(python, files, group, out_p, unit_dl, *_a, variant="", **_kw):
            row_id = ci.row(python, files[0], ci.varied(group, variant))
            seen_deadlines.append((row_id, unit_dl))
            clock[0] += unit_dl + 5.0
            out_p.write_text(json.dumps({"rows": [
                {"name": row_id, "exitCode": 1, "seconds": unit_dl, "kind": "deadline"},
            ]}))
            return 0

        mp.setattr(ci, "tested", exhaust_first)
        published2 = run_lane(tmp_path / "emu-verdict2.json")
        assert len(seen_deadlines) == 1
        assert [(r["name"], r.get("kind")) for r in published2] == [
            (f"3.12:{emu_f}", "deadline"),
            (f"3.12:{emu_f}#@users", ci.grading.STALE),
        ]


def _assert_emulated_preflight_expiry(
    ci, tmp_path, monkeypatch, emu_f: str, run_lane, fake_lane_run, orig_gpu_query,
    seen_measure_until: list[float | None],
) -> None:
    """Verify pre-entry expiry, fixture-fetch timeout, and real `gpu_query` `nvidia-smi` timeout all emit
    every planned row as stale and pass `until=task_ends` to `lane_measures`."""
    import subprocess

    planned_rows = [f"3.12:{emu_f}", f"3.12:{emu_f}#@users"]
    want_stale = [(f"3.12:{emu_f}", ci.grading.STALE), (f"3.12:{emu_f}#@users", ci.grading.STALE)]
    assert seen_measure_until and seen_measure_until[-1] == 1480.0
    with monkeypatch.context() as mp:
        mp.setenv("DEW_TASK_DEADLINE_AT", "4999.0")

        def fail_run(*_a, **_kw):
            raise AssertionError("ran")

        mp.setattr(ci.lanes.subprocess, "run", fail_run)
        exp_rows = run_lane(tmp_path / "exp.json", expected_rows=planned_rows)
        assert [(r["name"], r.get("kind")) for r in exp_rows] == want_stale
    with monkeypatch.context() as mp:
        mp.setenv("DEW_TASK_DEADLINE_AT", "5010.0")

        def timeout_fetch(cmd, *_a, **_kw):
            raise subprocess.TimeoutExpired(cmd, 10.0)

        mp.setattr(ci.lanes.subprocess, "run", timeout_fetch)
        to_rows = run_lane(tmp_path / "to.json", expected_rows=planned_rows)
        assert [(r["name"], r.get("kind")) for r in to_rows] == want_stale
    with monkeypatch.context() as mp:
        mp.setenv("DEW_TASK_DEADLINE_AT", "5010.0")
        mp.setattr(ci.run_keys, "gpu_query", orig_gpu_query)
        seen_smi: list[float | None] = []

        def timeout_smi(cmd, *a, **kw):
            if cmd and cmd[0] == "nvidia-smi":
                seen_smi.append(kw.get("timeout"))
                raise subprocess.TimeoutExpired(cmd, 10.0)
            return fake_lane_run(cmd, *a, **kw)

        mp.setattr(ci.run_keys.subprocess, "run", timeout_smi)
        probe_rows = run_lane(tmp_path / "probe.json", expected_rows=planned_rows)
        assert seen_smi == [10.0]
        assert [(r["name"], r.get("kind")) for r in probe_rows] == want_stale
