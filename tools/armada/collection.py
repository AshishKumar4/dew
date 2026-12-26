"""Collect pytest node IDs, process and GPU marks, and structured file-level errors on the CPU."""

import json
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple


class Selection(NamedTuple):
    nodes: dict[str, dict[str, list[str]]]
    gpu: dict[str, dict[str, dict]]
    errors: list[str]
    diagnostics: Mapping[str, str] = MappingProxyType({})
    skipped_imports: Mapping[str, str] = MappingProxyType({})

    def counts(self) -> dict[str, int]:
        return {file: sum(map(len, processes.values())) for file, processes in self.nodes.items()}


_FIELDS = frozenset(Selection._fields)


def _str_list(value: object) -> list[str] | None:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None
    return value


def _str_map(value: object) -> dict[str, str] | None:
    if not isinstance(value, dict):
        return None
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        return None
    return value


def _nodes_map(value: object) -> dict[str, dict[str, list[str]]] | None:
    if not isinstance(value, dict):
        return None
    for file_name, modes in value.items():
        if not isinstance(file_name, str) or not isinstance(modes, dict):
            return None
        for mode, node_ids in modes.items():
            if not isinstance(mode, str) or _str_list(node_ids) is None:
                return None
    return value


def _gpu_map(value: object) -> dict[str, dict[str, dict]] | None:
    if not isinstance(value, dict):
        return None
    for tests in value.values():
        if not isinstance(tests, dict) or not all(
                isinstance(held, dict) and isinstance(held.get("needs"), list)
                and all(isinstance(need, dict) and _str_list(need.get("generations")) is not None
                        and isinstance(need.get("devices"), int) for need in held["needs"])
                and isinstance(held.get("prepares"), bool) for held in tests.values()):
            return None
    return value


def _parsed(path: Path) -> Selection | str:
    if not path.is_file():
        return "selection report was not written"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        return f"unreadable selection report: {error}"
    if not isinstance(raw, dict) or not set(raw).issubset(_FIELDS):
        return "malformed selection report"
    nodes = _nodes_map(raw.get("nodes"))
    gpu = _gpu_map(raw.get("gpu"))
    errors = _str_list(raw.get("errors"))
    diagnostics = _str_map(raw.get("diagnostics", {}))
    skipped_imports = _str_map(raw.get("skipped_imports", {}))
    if (nodes is None or gpu is None or errors is None
            or diagnostics is None or skipped_imports is None):
        return "malformed selection report"
    return Selection(
        nodes=nodes,
        gpu=gpu,
        errors=errors,
        diagnostics=diagnostics,
        skipped_imports=skipped_imports,
    )


def collected(python: str, files: Sequence[str], within: float | None = None, *, marks: str | None = None,
              tolerant: bool = False) -> tuple[Selection | str, subprocess.CompletedProcess[str]]:
    """Run one structured pytest collection pass via `pins`, `within` seconds at most, and return
    `(Selection | error, done)`."""
    here = os.pathsep.join(
        filter(None, [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH")])
    )
    with tempfile.TemporaryDirectory() as scratch:
        result = Path(scratch, "selection.json")
        done = subprocess.run(
            [f".venv-{python}/bin/python", "-m", "pytest", "--collect-only", "-q",
             *(["-m", marks] if marks else []),
             *(["--continue-on-collection-errors"] if tolerant else []),
             "-p", "pins", f"--selection-out={result}", *files],
            capture_output=True, text=True, errors="replace", check=False, timeout=within,
            env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": here})
        return _parsed(result), done


def selected(python: str, marks: str, files: Sequence[str], within: float | None = None,
             tolerant: bool = False) -> Selection:
    """What one collection pass selected. Tolerant collection still rejects interruption, plugin failure, or
    unattributable errors."""
    if not files:
        return Selection({}, {}, [])
    selection, done = collected(python, files, within, marks=marks or None, tolerant=tolerant)
    if isinstance(selection, Selection):
        if not selection.errors and done.returncode in (0, 5):
            return selection
        if (tolerant and done.returncode == 1 and selection.errors
                and set(selection.errors).issubset(files)):
            return selection
    why = f" ({selection})" if isinstance(selection, str) else ""
    label = f"marked {marks}" if marks else "all"
    raise SystemExit(f"collecting the tests {label} exited {done.returncode}{why}\n"
                     f"{done.stdout[-4000:]}{done.stderr[-2000:]}")
