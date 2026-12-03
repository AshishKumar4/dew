"""Real pool agreement, variable episode lengths and global-update parity."""

import sys
from pathlib import Path

import pytest
from process_support import run_pool, start_process

WORKER = Path(__file__).with_name("tool_episode_worker.py")
pytestmark = pytest.mark.mesh


def run(directory, processes, mode="ok"):
    def start(mode, out, processes, process_id, coordinator):
        return start_process(
            [sys.executable, str(WORKER), str(process_id), str(processes), coordinator, str(out), mode],
            devices=2 // processes)
    return run_pool(mode, directory, processes, start=start, timeout=120)


def test_inconsistent_cohort_settings_fail_before_creating_environments(tmp_path):
    reports = run(tmp_path / "pool", 2, "mismatch")
    assert all(report["opened"] == report["closed"] == 0 for report in reports)
    # Every rank refuses the cohort before an environment opens, process 1 found to differ (`PoolDiffers`).
    differs = {"type": "PoolDiffers", "phase": "episode cohort (task counts, budgets, sampling and clocks)",
               "named": 1}
    assert all(report["updates"] is None and report["failure"] == differs for report in reports), reports
