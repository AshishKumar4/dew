"""Collect pytest node IDs, process and generation marks, and structured file-level errors on the CPU."""

import json
import os
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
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


def begun(python: str, files: Sequence[str], within: float | None = None, *, marks: str | None = None,
          tolerant: bool = False, prepare_only: bool = False
          ) -> Callable[[], tuple[Selection | str, subprocess.CompletedProcess[str]]]:
    """One structured pytest collection pass begun via `pins`, and the call that waits for it, `within`
    seconds of its start at most, and returns `(Selection | error, done)`: no thread of this process waits
    on it, so what began it may fork meanwhile (planning.py's `_over_processes`)."""
    scratch = tempfile.TemporaryDirectory()
    result, said, erred = (Path(scratch.name) / each for each in ("selection.json", "stdout", "stderr"))
    here = os.pathsep.join(
        filter(None, [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH")])
    )
    command = [f".venv-{python}/bin/python", "-m", "pytest", "--collect-only", "-q",
               *(["-m", marks] if marks else []),
               *(["--continue-on-collection-errors"] if tolerant else []),
               "-p", "pins", f"--selection-out={result}",
               *(["--prepare-only"] if prepare_only else []), *files]
    started = time.monotonic()
    with said.open("w") as out, erred.open("w") as err:
        process = subprocess.Popen(command, stdout=out, stderr=err,
                                   env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": here})

    def finished() -> tuple[Selection | str, subprocess.CompletedProcess[str]]:
        with scratch:
            try:
                code = process.wait(None if within is None else max(0.0, started + within - time.monotonic()))
            except BaseException:
                process.kill()
                process.wait()
                raise
            return _parsed(result), subprocess.CompletedProcess(
                command, code, said.read_text(errors="replace"), erred.read_text(errors="replace"))

    return finished


def collected(python: str, files: Sequence[str], within: float | None = None, *, marks: str | None = None,
              tolerant: bool = False, prepare_only: bool = False
              ) -> tuple[Selection | str, subprocess.CompletedProcess[str]]:
    """Run one structured pytest collection pass (`begun`) and return `(Selection | error, done)`."""
    return begun(python, files, within, marks=marks, tolerant=tolerant, prepare_only=prepare_only)()


def selecting(python: str, marks: str, files: Sequence[str], within: float | None = None,
              tolerant: bool = False, *, prepare_only: bool = False) -> Callable[[], Selection]:
    """A collection begun (`begun`), and the call that waits for what it selected. Tolerant collection still
    rejects interruption, plugin failure, or unattributable errors."""
    if not files:
        return lambda: Selection({}, {}, [])
    waited = begun(python, files, within, marks=marks or None, tolerant=tolerant, prepare_only=prepare_only)

    def found() -> Selection:
        selection, done = waited()
        if isinstance(selection, Selection):
            if not selection.errors and done.returncode in (0, 5):
                return selection
            if (tolerant and done.returncode == 1 and selection.errors
                    and set(selection.errors).issubset(files)):
                return selection
        why = f" ({selection})" if isinstance(selection, str) else ""
        label = f"marked {marks}" if marks else "for prepare" if prepare_only else "all"
        raise SystemExit(f"collecting the tests {label} exited {done.returncode}{why}\n"
                         f"{done.stdout[-4000:]}{done.stderr[-2000:]}")

    return found


def selected(python: str, marks: str, files: Sequence[str], within: float | None = None,
             tolerant: bool = False, *, prepare_only: bool = False) -> Selection:
    """What one collection pass selected (`selecting`)."""
    return selecting(python, marks, files, within, tolerant, prepare_only=prepare_only)()
