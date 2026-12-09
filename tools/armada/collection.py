"""Collect pytest node IDs, process and generation marks, and structured file-level errors on the CPU."""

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
    generations: dict[str, list[str]]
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


def _generations_map(value: object) -> dict[str, list[str]] | None:
    if not isinstance(value, dict):
        return None
    for file_name, gens in value.items():
        if not isinstance(file_name, str) or _str_list(gens) is None:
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
    generations = _generations_map(raw.get("generations"))
    errors = _str_list(raw.get("errors"))
    diagnostics = _str_map(raw.get("diagnostics", {}))
    skipped_imports = _str_map(raw.get("skipped_imports", {}))
    if (nodes is None or generations is None or errors is None
            or diagnostics is None or skipped_imports is None):
        return "malformed selection report"
    return Selection(
        nodes=nodes,
        generations=generations,
        errors=errors,
        diagnostics=diagnostics,
        skipped_imports=skipped_imports,
    )


def collected(python: str, files: Sequence[str], within: float | None = None, *, marks: str | None = None,
              tolerant: bool = False, prepare_only: bool = False
              ) -> tuple[Selection | str, subprocess.CompletedProcess[str]]:
    """Run one structured pytest collection pass via `pins` and return `(Selection | error, done)`."""
    with tempfile.TemporaryDirectory() as scratch:
        result = Path(scratch) / "selection.json"
        here = os.pathsep.join(
            filter(None, [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH")])
        )
        command = [f".venv-{python}/bin/python", "-m", "pytest", "--collect-only", "-q",
                   *(["-m", marks] if marks else []),
                   *(["--continue-on-collection-errors"] if tolerant else []),
                   "-p", "pins", f"--selection-out={result}",
                   *(["--prepare-only"] if prepare_only else []), *files]
        done = subprocess.run(command, capture_output=True, text=True, timeout=within,
                              env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": here})
        return _parsed(result), done


def selected(python: str, marks: str, files: Sequence[str], within: float | None = None,
             tolerant: bool = False, *, prepare_only: bool = False) -> Selection:
    """Tolerant collection still rejects interruption, plugin failure, or unattributable errors."""
    if not files:
        return Selection({}, {}, [])
    found, done = collected(
        python, files, within, marks=marks or None, tolerant=tolerant, prepare_only=prepare_only,
    )
    if isinstance(found, Selection):
        if not found.errors and done.returncode in (0, 5):
            return found
        if tolerant and done.returncode == 1 and found.errors and set(found.errors).issubset(files):
            return found
    why = f" ({found})" if isinstance(found, str) else ""
    label = f"marked {marks}" if marks else "for prepare" if prepare_only else "all"
    raise SystemExit(f"collecting the tests {label} exited {done.returncode}{why}\n"
                     f"{done.stdout[-4000:]}{done.stderr[-2000:]}")
