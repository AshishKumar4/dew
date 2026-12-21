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


def test_a_listed_file_runs_on_emulated_gpus_alone_as_a_task_of_its_own(ci, tmp_path):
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
        ({"rows": {f"3.12:{emu_f}#2/3": 900.0}, "unproven_rows": [f"3.12:{emu_f}#2/3"]},
         2.0 * emu_s, emu_s + 900.0),
        ({"rows": {f"3.12:{emu_f}": 200.0}, "active_deadlines": {f"3.12:{emu_f}": {"seconds": 850.0}}},
         200.0 + emu_s, emu_s + 850.0),
        ({"rows": {f"3.12:{emu_f}": 900.0}, "deadline_rows": [f"3.12:{emu_f}"],
          "files": {f"3.12:{emu_f}": 250.0}}, 250.0 + emu_s, emu_s + 900.0),
        ({"rows": {f"3.12:{emu_f}": 900.0, f"3.12:{emu_f}#1/2": 120.0, f"3.12:{emu_f}#2/2": 130.0},
          "deadline_rows": [f"3.12:{emu_f}"]}, 250.0 + emu_s, emu_s + 900.0),
        ({"rows": {f"3.12:{emu_f}#1/2": 700.0, f"3.12:{emu_f}#2/2": 100.0}}, 800.0 + emu_s, None),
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
