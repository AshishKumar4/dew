"""Which GPUs each GPU-marked test needs (`gpus`): in pytest's structured selection report for the CPU planner
(collection.py), and in a GPU tier's run on one of them, which keeps the tests that need it (`Tier`)."""

import json
import os
import sys
from pathlib import Path

import grading
import host
import pytest


def pytest_addoption(parser):
    parser.addoption("--selection-out", help="write the selected nodes, GPU tests and file errors here")
    parser.addoption("--tier-gpu", help="run the GPU tests that need this GPU alone, as `gpus` names it")


def pytest_configure(config):
    if path := config.getoption("selection_out"):
        config.pluginmanager.register(Selected(Path(path)))
    if gpu := config.getoption("tier_gpu"):
        config.pluginmanager.register(Tier(gpu))


NATIVE = "sm86"
"""The generation of the one GPU a tier runs `any` GPU's tests on, an A10 of the train CI's nodes."""


def gpus(item) -> set[str]:
    """The GPUs a GPU tier runs `item` on, by its marks: `any` one; those of each generation it is pinned
    to (`generations`; `NATIVE`'s one is `any`'s), two or as many as its `mesh` takes, alone or, where the
    mark says `beside=True`, beside any one's; and, pinned to none, as many H100s as its mesh takes, which
    no one GPU runs."""
    mesh = item.get_closest_marker("mesh")
    devices = mesh.kwargs.get("devices", host.lane_environment().MESH_DEVICES) if mesh else 1
    pinned = list(item.iter_markers("generations"))
    found = {"any" if name == NATIVE and devices == 1 else f"{name}x{max(devices, 2)}"
             for mark in pinned for name in mark.args}
    if all(mark.kwargs.get("beside") for mark in pinned):
        found.add("any" if devices == 1 else f"sm90x{devices}")
    return found


class Tier:
    """A GPU tier's run on `gpu`: the tests that need it (`gpus`), each telling its flow the generations its
    marks name (`gpu_flow.NAMED`), so a cell pinned to another, which no GPU of the tier would run, is red."""

    def __init__(self, gpu: str):
        self.gpu = gpu

    def pytest_collection_modifyitems(self, config, items):
        needed = {id(item) for item in items if item.get_closest_marker("gpu") and self.gpu in gpus(item)}
        config.hook.pytest_deselected(items=[item for item in items if id(item) not in needed])
        items[:] = [item for item in items if id(item) in needed]

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        if flow := sys.modules.get("gpu_flow"):
            flow.NAMED.set(frozenset(name for mark in item.iter_markers("generations") for name in mark.args))
        yield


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
        # A prepare and its run see the same file on the same GPU. Keep every test
        # selected there, including unmarked siblings of a test that needs a prepare.
        gpu: dict[str, dict[str, list[str]]] = {}
        prepared: set[tuple[str, str]] = set()
        for item in session.items:
            name = grading.owning(item.nodeid)
            if name in self.errors:
                continue
            mode = "users" if item.get_closest_marker("users_process") else "lane"
            nodes.setdefault(name, {}).setdefault(mode, []).append(item.nodeid)
            if item.get_closest_marker("gpu") is None:
                continue
            held = gpu.setdefault(name, {})
            prepares = item.get_closest_marker("prepares") is not None
            for on in gpus(item):
                held.setdefault(on, []).append(item.nodeid)
                if prepares:
                    prepared.add((name, on))
        for name, needs in gpu.items():
            for on, members in needs.items():
                if (name, on) not in prepared:
                    members.clear()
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
