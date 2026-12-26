"""Pytest's structured selection report for the CPU planner (collection.py)."""

import json
import os
from pathlib import Path

import grading
import host


def pytest_addoption(parser):
    parser.addoption("--selection-out", help="write the selected nodes, GPU tests and file errors here")


def pytest_configure(config):
    if path := config.getoption("selection_out"):
        config.pluginmanager.register(Selected(Path(path)))


class Selected:
    def __init__(self, path: Path):
        self.path = path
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
        nodes: dict[str, dict[str, list[str]]] = {}
        # Each GPU-marked test: what its parameters need, each need once, the GPU generations one is pinned to
        # (none, every one) and how many GPUs its mesh takes; and whether its run reads what its prepare made
        # (`prepares`).
        gpu: dict[str, dict[str, dict]] = {}
        for item in session.items:
            name = grading.owning(item.nodeid)
            if name in self.errors:
                continue
            mode = "users" if item.get_closest_marker("users_process") else "lane"
            nodes.setdefault(name, {}).setdefault(mode, []).append(item.nodeid)
            if item.get_closest_marker("gpu") is None:
                continue
            mesh = item.get_closest_marker("mesh")
            pins = {str(g) for mark in item.iter_markers("generations") for g in mark.args}
            devices = mesh.kwargs.get("devices", host.lane_environment().MESH_DEVICES) if mesh else 1
            need = {"generations": sorted(pins), "devices": devices}
            held = gpu.setdefault(name, {}).setdefault(item.nodeid.partition("[")[0],
                                                       {"needs": [], "prepares": False})
            held["needs"] += [need] * (need not in held["needs"])
            held["prepares"] |= item.get_closest_marker("prepares") is not None
        payload = json.dumps({
            "nodes": nodes,
            "errors": sorted(self.errors),
            "gpu": gpu,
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
