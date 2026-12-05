"""Collect actual pytest node IDs, process and generation marks, and file-level errors on the CPU."""

import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple


class Selection(NamedTuple):
    nodes: dict[str, dict[str, list[str]]]
    generations: dict[str, list[str]]
    errors: list[str]

    def counts(self) -> dict[str, int]:
        return {file: sum(map(len, processes.values())) for file, processes in self.nodes.items()}


def selected(python: str, marks: str, files: Sequence[str], within: float | None = None,
             tolerant: bool = False) -> Selection:
    """Tolerant collection still rejects interruption, plugin failure, or errors not attributable to a file."""
    if not files:
        return Selection({}, {}, [])
    with tempfile.TemporaryDirectory() as scratch:
        result = Path(scratch) / "selection.json"
        here = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH")]))
        done = subprocess.run([f".venv-{python}/bin/python", "-m", "pytest", "--collect-only", "-q", "-m", marks,
                               *(["--continue-on-collection-errors"] if tolerant else []), "-p", "pins",
                               f"--selection-out={result}", *files], capture_output=True, text=True, timeout=within,
                              env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": here})
        if result.is_file():
            found = Selection(**json.loads(result.read_text()))
            if not found.errors and done.returncode in (0, 5):
                return found
            if tolerant and done.returncode == 1 and found.errors and set(found.errors).issubset(files):
                return found
        raise SystemExit(f"collecting the tests marked {marks} exited {done.returncode}\n"
                         f"{done.stdout[-4000:]}{done.stderr[-2000:]}")
