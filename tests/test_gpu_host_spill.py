"""On a GPU: a fresh fit whose devices hold its step only with its optimizer state in the host's memory
between steps keeps it there (`dew.training.streaming._spilled_taken`), each fit a process of its own
(`host_spill_fit`) at the pool its share states (`XLA_PYTHON_CLIENT_MEM_FRACTION`, read as a pool opens)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dew._devices import fraction_name, pool_share

pytestmark = [pytest.mark.gpu(reason="a GPU's pool, its state's pinned host memory the commit fetches from")]


def fitted(mode: str, fraction: float) -> dict:
    """The fit script's report in `mode`, a process of its own whose pool is `fraction` of the GPU."""
    script = Path(__file__).with_name("host_spill_fit.py")
    # Calibrate without reserving the whole GPU. The tight pool must have the
    # contiguous free region least_limit priced. A growing BFC pool can strand
    # free bytes in earlier regions and miss both layouts at this same limit.
    env = {**os.environ, fraction_name(): str(fraction), "XLA_PYTHON_CLIENT_ALLOCATOR": "bfc",
           "XLA_PYTHON_CLIENT_PREALLOCATE": "true" if mode == "fit" else "false"}
    done = subprocess.run([sys.executable, str(script), mode], capture_output=True, text=True, timeout=1500,
                          env=env)
    if done.returncode:
        pytest.fail(done.stdout + done.stderr)
    line = next((each for each in done.stdout.splitlines() if each.startswith("SPILL ")), None)
    assert line is not None, done.stdout
    return json.loads(line[len("SPILL "):])


def test_a_fit_its_pool_holds_only_with_its_optimizer_state_on_the_host_keeps_it_there():
    """A fresh fit of no stated layout on a pool between its step's need with Adam's moments on the GPU and
    its need with them in the host's memory, each read off a fit's plan on a roomy pool, takes the layout
    keeping the moments in the host's memory (`Layout(host=("opt_state",))`, its choice's last field set) and
    trains its steps there, where the pool holds no plan of the given layout."""
    roomy = pool_share()
    needs = fitted("needs", roomy)
    assert needs["spilled"] < needs["device"], needs
    memory = needs["limit"] / roomy
    taken = fitted("fit", (needs["spilled"] + needs["device"]) / 2 / memory)
    assert needs["spilled"] <= taken["limit"] < needs["device"], (needs, taken)
    assert taken["host"] == ["opt_state"] and taken["spilled"][-1] == ["opt_state"], (needs, taken)
    assert taken["step"] == 2, taken
