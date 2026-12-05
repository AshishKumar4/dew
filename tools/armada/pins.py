"""Pytest's structured selection report for the CPU planner (collection.py)."""

import json
from pathlib import Path

import grading


def pytest_addoption(parser):
    parser.addoption("--selection-out", help="write the selected nodes, GPU generations and file errors here")


def pytest_configure(config):
    if path := config.getoption("selection_out"):
        config.pluginmanager.register(Selected(Path(path)))


class Selected:
    def __init__(self, path: Path):
        self.path = path
        self.errors: set[str] = set()

    def pytest_collectreport(self, report):
        if report.failed:
            self.errors.add(grading.owning(report.nodeid))

    def pytest_collection_finish(self, session):
        pinned: dict[str, set[str] | None] = {}
        nodes: dict[str, dict[str, list[str]]] = {}
        for item in session.items:
            name = grading.owning(item.nodeid)
            if name in self.errors:
                continue
            mode = "users" if item.get_closest_marker("users_process") else "lane"
            nodes.setdefault(name, {}).setdefault(mode, []).append(item.nodeid)
            own = {str(g) for mark in item.iter_markers("generations") for g in mark.args}
            if not own:
                pinned[name] = None
            elif (held := pinned.setdefault(name, set())) is not None:
                held |= own
        self.path.write_text(json.dumps({"nodes": nodes, "errors": sorted(self.errors),
                                        "generations": {n: sorted(gs or ()) for n, gs in pinned.items()}}))
