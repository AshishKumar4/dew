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
