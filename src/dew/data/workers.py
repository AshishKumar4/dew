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
workers are (they are spawned: `multiprocessing.spawn.prepare` runs the run's main module again as
`__mp_main__`), importing what a worker of a read imports to run its steps (Grain and Dew's data lowering);
then its private bytes (USS), what it holds that no other process shares."""


@functools.cache
def worker_start() -> tuple[float, int]:
    """How long a loading worker of this process takes to start and the bytes it then holds alone, measured
    once in a fresh interpreter run as a worker of this process's would be (`WORKER`): its seconds and its
    private bytes. A main module whose run as a worker fails is measured importing alone, its bytes
    `WORKER_PROCESS_BYTES`. Where no process may start (a sandbox that refuses one: the live site's training
    contexts), a worker never starts: infinite seconds, which size no worker (`Loading.resolved`), the run
    reading in its process (2026-12-13: the measure's refused start failed every training cell)."""
    from multiprocessing import spawn

    prepared = {key: value for key, value in spawn.get_preparation_data("dew-loading-worker").items()
                if key != "authkey"}
    began = time.perf_counter()
    try:
        done = subprocess.run([spawn.get_executable(), "-c", WORKER,
                               base64.b64encode(pickle.dumps(prepared)).decode()],
                              check=True, capture_output=True, text=True)
        return time.perf_counter() - began, int(done.stdout.split()[-1])
    except PermissionError as refused:
        _log.info("no loading worker may start here (%s): the run reads in its process", str(refused))
        return math.inf, WORKER_PROCESS_BYTES
    except (subprocess.CalledProcessError, ValueError, IndexError) as error:
        _log.warning("a loading worker's start, its main module run again, failed (%s); measured importing "
                     "alone, at %d MiB", str(error), WORKER_PROCESS_BYTES // 2**20)
        return worker_floor(), WORKER_PROCESS_BYTES


@functools.cache
def worker_floor() -> float:
    """The least a loading worker of this process takes to start: a fresh interpreter importing what a worker
    imports (Grain, Dew's data lowering), the run's main module not run again, which `worker_start`'s
    measure runs. Automatic loading weighs a run's reading against it first (`Loading.resolved`), so a run
    its workers could not pay for never runs its main module again to time one (a script of no main guard
    trained itself twice in that measure). Infinite where no process may start, which sizes no worker."""
    from multiprocessing import spawn

    began = time.perf_counter()
    try:
        subprocess.run([spawn.get_executable(), "-c", "import grain.python, dew.data.lowering"], check=True,
                       capture_output=True)
    except PermissionError as refused:
        _log.info("no loading worker may start here (%s): the run reads in its process", str(refused))
        return math.inf
    return time.perf_counter() - began
