"""Armada-only probe: name the default and released narrow copies' step dumps by sizing cell."""
import dataclasses
import json
import os
import tarfile
from pathlib import Path

import jax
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
