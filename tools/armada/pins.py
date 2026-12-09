"""Pytest's structured selection report for the CPU planner (collection.py)."""

import json
import os
from pathlib import Path

import grading


def pytest_addoption(parser):
    parser.addoption("--selection-out", help="write the selected nodes, GPU generations and file errors here")
    parser.addoption("--prepare-only", action="store_true",
                     help="keep only dry-prepare items (`prepares.is_prepare_item`) without passing -m")


def pytest_configure(config):
    if path := config.getoption("selection_out"):
        config.pluginmanager.register(
            Selected(Path(path), prepare_only=bool(config.getoption("prepare_only")))
        )


class Selected:
    def __init__(self, path: Path, *, prepare_only: bool = False):
        self.path = path
        self.prepare_only = prepare_only
        self.errors: set[str] = set()
        self.diagnostics: dict[str, list[str]] = {}
        self.skipped_imports: dict[str, list[str]] = {}

    def pytest_collectreport(self, report):
        owner = grading.owning(report.nodeid)
        if report.failed:
            self.errors.add(owner)
            if text := report.longreprtext:
                self.diagnostics.setdefault(owner, []).append(text)
        elif report.skipped:
            raw_reason = (
                str(report.longrepr[2])
                if isinstance(report.longrepr, tuple) and len(report.longrepr) >= 3
                else str(report.longreprtext or report.longrepr or "")
            )
            reason = raw_reason.removeprefix("Skipped: ")
            if reason.startswith("could not import"):
                self.skipped_imports.setdefault(owner, []).append(f"SKIPPED on a missing import: {reason}")

    def pytest_collection_finish(self, session):
        pinned: dict[str, set[str] | None] = {}
        nodes: dict[str, dict[str, list[str]]] = {}
        predicate = None
        if self.prepare_only:
            import prepares
            predicate = prepares.is_prepare_item
        for item in session.items:
            name = grading.owning(item.nodeid)
            if name in self.errors:
                continue
            users = bool(item.get_closest_marker("users_process"))
            if predicate is not None and not predicate(item, users=users):
                continue
            mode = "users" if users else "lane"
            nodes.setdefault(name, {}).setdefault(mode, []).append(item.nodeid)
            own = {str(g) for mark in item.iter_markers("generations") for g in mark.args}
            if not own:
                pinned[name] = None
            elif (held := pinned.setdefault(name, set())) is not None:
                held |= own
        payload = json.dumps({
            "nodes": nodes,
            "errors": sorted(self.errors),
            "generations": {n: sorted(gs or ()) for n, gs in pinned.items()},
            "diagnostics": {
                n: "\n".join(parts)[-4000:] for n, parts in sorted(self.diagnostics.items())
            },
            "skipped_imports": {
                n: "\n".join(parts)[-4000:] for n, parts in sorted(self.skipped_imports.items())
            },
        })
        part = self.path.with_suffix(f".{os.getpid()}.tmp")
        part.write_text(payload)
        part.replace(self.path)
