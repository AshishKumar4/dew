"""CI's suite gate, tools/ci/suite.sh, as it sends its armada jobs: run from a checkout with the armada CLI
stood in for, each call it makes recorded."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def suite_maps(checkout: Path, tmp_path: Path) -> list[list[str]]:
    """The words of each map tools/ci/suite.sh sends from `checkout`, its gangs run (no PROVEN),
    the armada CLI stood in for: each call's words, one call a line; its verdict green, so no suite runs."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "armada").write_text(f'#!/bin/sh\necho "$*" >> {tmp_path}/calls\ncat > /dev/null\n')
    (bin_dir / "armada").chmod(0o755)
    if not (bin_dir / "python3").exists():
        (bin_dir / "python3").symlink_to(sys.executable)
    (tmp_path / "calls").unlink(missing_ok=True)
    environment = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "ARMADA": "armada",
                   "OUT": str(tmp_path / "out")}
    environment.pop("PROVEN", None)
    ran = subprocess.run(["bash", "tools/ci/suite.sh", "a" * 40], cwd=checkout, capture_output=True,
                         text=True, timeout=300, env=environment)
    maps = [line.split() for line in (tmp_path / "calls").read_text().splitlines() if line.startswith("map ")]
    assert maps, ran.stdout + ran.stderr
    return maps


def test_every_map_of_cis_suite_runs_on_the_cpus_a_pin_names_and_dews_names_none(tmp_path):
    """CI's suite gate (tools/ci/suite.sh) runs every armada job it sends, its multi-host gangs too, on the
    CPUs a checkout's .armada.json pins its tasks to (task.cpu), where it pins any; Dew's pins none (owner,
    2026-12-02: a GPU/TPU library's CI is held by no CPU model), so its maps name none."""
    assert "cpu" not in json.loads((ROOT / ".armada.json").read_text())["task"]
    maps = suite_maps(ROOT, tmp_path / "dew")
    assert not any(word.startswith("--cpu") for words in maps for word in words), maps
    # A checkout of the same tools whose .armada.json pins two classes.
    pinned = tmp_path / "pinned"
    shutil.copytree(ROOT / "tools", pinned / "tools")
    (pinned / "tests").mkdir()
    shutil.copy(ROOT / "tests/test_multihost.py", pinned / "tests/test_multihost.py")
    shutil.copy(ROOT / ".python-version", pinned / ".python-version")
    config = json.loads((ROOT / ".armada.json").read_text())
    config["task"]["cpu"] = [{"vendor": "AuthenticAMD", "family": 25, "model": 17},
                             {"vendor": "AuthenticAMD", "family": 26, "model": 17}]
    (pinned / ".armada.json").write_text(json.dumps(config))
    maps = suite_maps(pinned, tmp_path / "pinned-calls")
    assert all("--cpu=AuthenticAMD/25/17,AuthenticAMD/26/17" in words for words in maps), maps
