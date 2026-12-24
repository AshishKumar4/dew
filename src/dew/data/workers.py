"""What a loading worker of this process costs to start (`worker_start`): its seconds and the bytes it holds
alone, measured once as Grain's spawned workers run, which automatic loading sizes its workers by
(`dew.data.dataset.Host`, `Loading.resolved`)."""

import base64
import functools
import logging
import math
import pickle
import subprocess
import time

_log = logging.getLogger(__name__)


WORKER_PROCESS_BYTES = 219 * 2**20
"""The memory a loading worker's process takes before it holds a batch where none could be measured
(`worker_start`): each imports the program again. 32 workers of a 100-record pipeline held 7.07 GiB resident
against 0.23 GiB with none, on two cores of a shared workstation (`Loading`), 219 MiB each; a worker of a
decision run on an 8 x H100 node, its training script run again as Grain's spawned workers run it, 0.80 GiB
private (2026-12-02, the median of 1,681)."""


WORKER = """
import base64, pickle, sys
from multiprocessing import spawn
spawn.prepare(pickle.loads(base64.b64decode(sys.argv[1])))
import grain.python, dew.data.lowering, psutil
print(psutil.Process().memory_full_info().uss)
"""
"""What a loading worker runs before its first record, as `worker_start` measures it: prepared as Grain's
spawned workers are (`multiprocessing.spawn.prepare`: this process's import path, directory and start
settings), its main module left out (`MAIN_KEYS`), importing what a worker of a read imports to run its steps
(Grain and Dew's data lowering); then its private bytes (USS), what it holds that no other process shares."""


MAIN_KEYS = frozenset({"init_main_from_name", "init_main_from_path"})
"""What spawn's preparation runs the main module by in a child (`spawn.get_preparation_data`), which the
measure of a worker's start leaves out: a script of no main guard, a quickstart's, run again there trained
itself a second time inside the measure, a sizing of a run its workers might not even read."""


@functools.cache
def worker_start() -> tuple[float, int]:
    """How long a loading worker of this process takes to start and the bytes it then holds alone, measured
    once in a fresh interpreter prepared as a worker of this process's is, its main module never run
    (`WORKER`, `MAIN_KEYS`): its seconds and its private bytes. Where no worker can start here (a sandbox
    refusing a process its start, 2026-12-13: the refused measure failed every training cell; or a child that
    cannot import what a worker imports), infinite seconds, which size no worker (`Loading.resolved`), the run
    reading in its process."""
    from multiprocessing import spawn

    prepared = {key: value for key, value in spawn.get_preparation_data("dew-loading-worker").items()
                if key != "authkey" and key not in MAIN_KEYS}
    began = time.perf_counter()
    try:
        done = subprocess.run([spawn.get_executable(), "-c", WORKER,
                               base64.b64encode(pickle.dumps(prepared)).decode()],
                              check=True, capture_output=True, text=True)
        return time.perf_counter() - began, int(done.stdout.split()[-1])
    except PermissionError as refused:
        _log.info("no loading worker may start here (%s): the run reads in its process", str(refused))
    except subprocess.CalledProcessError as failed:
        said = (failed.stderr or "").strip().splitlines()
        _log.warning("a loading worker cannot start here (%s): the run reads in its process",
                     said[-1] if said else str(failed))
    return math.inf, WORKER_PROCESS_BYTES
