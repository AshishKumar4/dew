"""What a loading worker of this process costs to start (`worker_start`): its seconds and the bytes it holds
alone, measured once as Grain's spawned workers run, which automatic loading sizes its workers by
(`dew.data.dataset.Host`, `Loading.resolved`); and what a read's first real worker holds once it has read
(`first_worker_bytes`), which sizes the read past it."""

import base64
import dataclasses
import functools
import logging
import math
import pickle
import subprocess
import sys
import time
import types
from collections.abc import Mapping
from typing import TYPE_CHECKING

import cloudpickle
import grain.python as pygrain
import numpy as np

if TYPE_CHECKING:
    from dew.data.dataset import DataPartition
    from dew.data.lowering import _Build
    from dew.data.pipeline import Pipeline
    from dew.data.storage import Mirrored

_log = logging.getLogger(__name__)


WORKER_PROCESS_BYTES = 219 * 2**20
"""The memory a loading worker's process takes before it holds a batch where none could be measured
(`worker_start`): each imports the program again. 32 workers of a 100-record pipeline held 7.07 GiB resident
against 0.23 GiB with none, on two cores of a shared workstation (`Loading`), 219 MiB each; a worker of a
decision run on an 8 x H100 node, its training script run again as Grain's spawned workers run it, 0.80 GiB
private (2026-12-02, the median of 1,681)."""


WORKER = """
import ast, base64, importlib.util, pickle, sys
from multiprocessing import spawn
prepared = pickle.loads(base64.b64decode(sys.argv[1]))
name, path = prepared.pop("init_main_from_name", None), prepared.pop("init_main_from_path", None)
spawn.prepare(prepared)
path = importlib.util.find_spec(name).origin if name else path
if path:
    with open(path) as script:
        held = ast.parse(script.read(), path)
    imports = [node for node in held.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(imports, []), path, "exec"),
         {"__name__": "__mp_main__", "__package__": (name or "").rpartition(".")[0]})
import grain.python, dew.data.lowering, psutil
print(psutil.Process().memory_full_info().uss)
"""
"""What a loading worker runs before its first record, as `worker_start` measures it: prepared as Grain's
spawned workers are (`multiprocessing.spawn.prepare`: this process's import path, directory and start
settings), its main module, the one the preparation names by its path or its module's name, never run, only
its top-level imports made, as a worker running a guarded script makes them (a decision run's held 0.80 GiB
private each); then what a worker of a read imports to run its steps (Grain and Dew's data lowering), and its
private bytes (USS), what it holds that no other process shares. A script of no main guard, a quickstart's,
run again there trained itself a second time inside the measure."""


@functools.cache
def worker_start() -> tuple[float, int]:
    """How long a loading worker of this process takes to start and the least bytes it then holds alone,
    measured once in a fresh interpreter prepared as a worker of this process's is, its main module's
    top-level imports made and none of its statements run (`WORKER`): its seconds and its private bytes, a
    floor under a real worker's, whose module tables and read corpus it holds none of (`first_worker_bytes`,
    rows 19856, 19872, 19891). Where no worker can
    start here (a sandbox refusing a process its start, 2026-12-13: the refused measure failed every training
    cell; or a child that cannot import what a worker imports), infinite seconds, which size no worker
    (`Loading.resolved`), the run reading in its process."""
    from multiprocessing import spawn

    try:
        preparation = spawn.get_preparation_data("dew-loading-worker")
    except RuntimeError as starting:
        # A process still importing its main module as a spawned worker does (a read compiled at a script's
        # module scope, which each loading worker runs again, row 19916) may start none, and reads nothing:
        # the main code that would read never runs there.
        _log.info("no loading worker starts while this process starts (%s): the read sizes none",
                  str(starting))
        return math.inf, WORKER_PROCESS_BYTES
    prepared = {key: value for key, value in preparation.items() if key != "authkey"}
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


class _Counted:
    """A file that holds nothing and counts the bytes `written` to it."""

    written = 0

    def write(self, part: bytes) -> None:
        self.written += memoryview(part).nbytes


_ATOMS = frozenset({bool, bytes, complex, float, int, str, type(None)})
_CACHED = frozenset(range(-5, 257))
"""The integers CPython makes once, which every list that holds one shares."""
_NAMED = (type, types.BuiltinFunctionType, types.FunctionType, types.ModuleType, np.dtype)
"""What a pickle names, and the process that reads it holds already."""
_ROUNDED = 8
"""What an allocation rounded up to sixteen bytes takes past its object's own size, on average."""


class _Unpickled(cloudpickle.Pickler):
    """Counts the bytes a read `holds` in a process that unpickles it, by the objects its pickle visits
    (Python's and arrays' data, no more of an extension's own than it pickles): a list of token ids takes
    thirteen times the bytes it is sent in."""

    def __init__(self) -> None:
        super().__init__(_Counted())
        self.holds = 0
        self._flat: dict[int, object] = {}

    def persistent_id(self, pickled) -> int | None:
        """None, which pickles `pickled`; an id where it holds atoms alone, sized here in one pass over
        them: a call for each of a corpus's tokens would cost many times its pickling."""
        boxed = isinstance(pickled, (list, tuple, set, frozenset))
        if boxed and (kinds := {*map(type, pickled)}) <= _ATOMS:
            if id(pickled) not in self._flat:
                self._flat[id(pickled)] = pickled  # Held, so no other object takes its id.
                self.holds += sum(map(sys.getsizeof, pickled), sys.getsizeof(pickled))
                self.holds += _ROUNDED * len(pickled)
                if kinds == {int}:
                    self.holds -= (sys.getsizeof(1) + _ROUNDED) * sum(map(_CACHED.__contains__, pickled))
            return 0
        if isinstance(pickled, pickle.PickleBuffer):
            self.holds += memoryview(pickled).nbytes  # An array's own data, or an Arrow table's.
        elif boxed or isinstance(pickled, dict) or type(pickled) in _ATOMS:
            self.holds += sys.getsizeof(pickled) + _ROUNDED
        elif not isinstance(pickled, _NAMED):
            self.holds += object.__sizeof__(pickled) + 2 * _ROUNDED
        return None


def _sent_bytes(records: pygrain.IterDataset) -> int:
    """The bytes a worker holds of `records` before it reads one: Grain pickles them to it whole, a corpus in
    memory among them, and it keeps the pickle beside what it unpickles from it (row 19943)."""
    sent, unpickled = _Counted(), _Unpickled()
    cloudpickle.dump(records, sent)
    unpickled.dump(records)
    return sent.written + unpickled.holds


def kept_workers(build: "_Build", pipeline: "Pipeline", partition: "DataPartition"
                 ) -> "tuple[_Build, dict[str, float]]":
    """`build` with the automatic workers a reader of `partition` opens, its pool's alike: as many as keep up
    with its run's step (`Loading.kept_up`) and as the memory holds (`Loading.fitted`) of its first, measured
    once it has read where nothing stated a worker's bytes, none where the memory holds not even the read
    that one is sent; and what the measured one's mirrors did. Workers the chain writes are as it writes
    them."""
    if pipeline.writes_workers:
        return build, {}
    loading, mirrored = build.loading.kept_up(partition.step), {}
    if loading.worker_count and loading.sized is not None and not loading.sized.stated:
        with build.serially(pipeline, partition) as records:
            admitted = loading.fitted(loading.sized.worker_bytes + _sent_bytes(records))
            if admitted.worker_count:
                held, mirrored = first_worker_bytes(records)
                loading = loading.fitted(held)
            else:
                loading = admitted
    if loading is build.loading:
        return build, mirrored
    pool = None if build.pool is None else dataclasses.replace(build.pool, count=loading.worker_count)
    return dataclasses.replace(build, loading=loading, pool=pool), mirrored


def first_worker_bytes(records: pygrain.IterDataset) -> tuple[int, dict[str, float]]:
    """The private bytes (USS) a loading worker of `records` holds once it has read: one real worker started
    as Grain starts a read's (`started_worker`, its main module run as Grain's spawned workers run it: its
    module tables, its guarded imports), measured past its first record, `records` and the corpus or tables
    they carry unpickled and read (row 19891: a worker's start holds none of them yet), then closed; and what
    its process's mirrors did in that read (`dew.data.storage.Mirrored`), which the run counts as a loading
    worker's (`dew.data.readers._Statistics.probed`). What automatic loading sizes a read by where nothing
    states a worker's bytes (`Loading.fitted`)."""
    from dew.data.concurrent import absl_flags_parsed, started_worker
    from dew.data.dataset import closed

    # Grain's workers read Abseil's flags as they start, as a read's do (`dew.data.lowering`'s Workers).
    absl_flags_parsed()
    one = pygrain.MultiprocessingOptions(num_workers=1, per_worker_buffer_size=1)
    # Holding no table past the one it reads, as a worker's own bytes, which its share of tables comes after.
    reading = iter(_FirstHeld(records).mp_prefetch(one, worker_init_fn=functools.partial(started_worker,
                                                                                       tables=0)))
    try:
        held = next(reading)
    finally:
        closed(reading)
    return int(held["bytes"]), {name: float(count) for name, count in held["mirrors"].items()}


class _FirstHeld(pygrain.IterDataset):
    """`records` read to its first record in a worker, which then hands on its own private bytes and what its
    mirrors did reading it (`first_worker_bytes`)."""

    def __init__(self, records: pygrain.IterDataset):
        super().__init__(records)
        self._records = records

    def __iter__(self) -> pygrain.DatasetIterator:
        from dew.data.storage import Mirrored

        # From before its read opens: whatever opening it reads counts with its first record.
        since = Mirrored.now()
        return _FirstHeldIterator(iter(self._records), since)


class _FirstHeldIterator(pygrain.DatasetIterator):
    def __init__(self, parent: pygrain.DatasetIterator, since: "Mirrored"):
        super().__init__(parent)
        self._read = parent
        self._mirrored = since
        self._held = False

    def __next__(self) -> dict:
        import psutil

        # One record and its measure, then none: a worker reading on to fill its buffer would read past what
        # it handed on.
        if self._held:
            raise StopIteration
        next(self._read)
        self._held = True
        return {"bytes": np.asarray(psutil.Process().memory_full_info().uss, np.int64),
                "mirrors": {name: np.asarray(count, np.float64)
                            for name, count in self._mirrored.metrics().items()}}

    def get_state(self) -> Mapping[str, object]:
        return self._read.get_state()

    def set_state(self, state: Mapping[str, object]) -> None:
        self._read.set_state(state)
