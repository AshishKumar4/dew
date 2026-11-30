"""Armada-only probe: name the default and released narrow copies' step dumps by sizing cell."""
import contextlib
import dataclasses
import itertools
import json
import os
import tarfile
import traceback
from pathlib import Path

import jax
import pytest
from arm_arithmetic import summed_as_run
from test_narrow import SGD, _trained

from dew.nn.kernels import options
from dew.training.planning import PlanRefused


def test_sgd_narrow_steps_dump(monkeypatch):
    root = Path(os.environ.get("ARMADA_ARTIFACTS", "."))
    free, limit = 2**39, 2**40

    def stats(device):
        return {"bytes_limit": limit, "bytes_in_use": limit - free}

    monkeypatch.setattr(jax.Device, "memory_stats", stats)
    with tarfile.open(root / "sgd-narrow-dumps.tar.gz", "w:gz", compresslevel=3) as packed:
        def trained(label, **state):
            options.release()
            seen = set((root / "xla").glob("*.txt"))
            try:
                with summed_as_run():
                    _, _, trainer = _trained(SGD, accumulation=2, split=1, remat="full", **state)
                probes = trainer.plan["probes"]
            except PlanRefused as refused:
                probes = [dataclasses.asdict(probe) for probe in refused.probes]
            files = sorted(set((root / "xla").glob("*.txt")) - seen)
            for path in files:
                packed.add(path, arcname=f"{label}/{path.name}")
            print(f"SGD-NARROW {label}: free={free} files={len(files)} probes={json.dumps(probes, default=str)}",
                  flush=True)
            return free - probes[0]["headroom"] if probes[0]["headroom"] is not None else None

        shorter = trained("shorter-copies", copies=True, rows=8, steps=0)
        longer = trained("longer-released", copies=False, rows=64, steps=0)
        trained("longer-copies", copies=True, rows=64, steps=0)
        free = max(shorter, longer)
        trained("alternating", copies=True, rows=8, longer=64, steps=3)
    print("run_tests: evidence sgd-narrow-dumps.tar.gz", flush=True)
    assert False, "probe: read the SGD sizing bytes and pass dumps"


@contextlib.contextmanager
def arm_dumps(narrow):
    root = Path(os.environ.get("ARMADA_ARTIFACTS", "."))
    entries = []
    numbers = itertools.count()
    original = narrow._trained

    def describe(*args, **kwargs):
        seen = set((root / "xla").glob("*before_optimizations.txt"))
        entry = {"call": next(numbers), "inputs": kwargs, "x64": narrow.x64(),
                 "options": options.compiler_options()}
        try:
            result = original(*args, **kwargs)
            entry["probes"] = result[2].plan["probes"]
            return result
        except PlanRefused as refused:
            entry.update({"refused": [probe.record() for probe in refused.probes],
                          "allocators": refused.allocators, "traceback": traceback.format_exc()})
            raise
        finally:
            entry["modules"] = sorted(path.name for path in set((root / "xla").glob(
                "*before_optimizations.txt")) - seen)
            entries.append(entry)

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(narrow, "_trained", describe)
            yield
    finally:
        summary = root / "sgd-arm-sizes.json"
        summary.write_text(json.dumps(sorted(entries, key=lambda entry: entry["call"]), default=str, indent=2))
        with tarfile.open(root / "sgd-arm-dumps.tar.gz", "w:gz", compresslevel=3) as packed:
            packed.add(summary, arcname=summary.name)
            for path in sorted((root / "xla").glob("*.txt")):
                packed.add(path, arcname=path.name)
        print(f"\nSGD-ARM-DUMPS calls={len(entries)}\nrun_tests: evidence sgd-arm-dumps.tar.gz", flush=True)
