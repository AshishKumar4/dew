"""What automatic loading sizes its workers for (`dew.data.dataset.Host`): this process's share of its host
among its pool's processes (`dew._pool.share_host`), and a worker's own memory as a worker of this process
holds it (`dew.data.workers.worker_start`)."""

import dataclasses
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import psutil
import pytest

from dew import _pool
from dew.data import workers
from dew.data.dataset import Host


def _key(host: str, allowed, levels=()) -> dict:
    """A pool process's `sharing_key`: its host, the CPUs it is allowed, the cgroup levels bounding it."""
    return {"host": host, "allowed": allowed, "levels": sorted(levels)}


def test_processes_sharing_a_host_each_size_for_their_share_of_it():
    """Eight processes of a pool on one host, allowed the same CPUs under no limit, each size for an eighth of
    its CPUs and of its memory (an 8 x H100 node, 2026-12-02: eight processes each sized its loading workers
    for the whole node and it ran 1.7 TB out of memory); processes pinned to CPUs of their own size for
    theirs, the host's memory shared; processes on another host share nothing of this one; and a process
    alone keeps the host whole."""
    every = list(range(208))
    mine = _key("node", every)
    assert _pool.shared_by(mine, [mine] * 8) == _pool.HostShare(26.0, 8, {})
    pinned = [_key("node", every[26 * rank:26 * (rank + 1)]) for rank in range(8)]
    assert _pool.shared_by(pinned[0], pinned) == _pool.HostShare(26.0, 8, {})
    assert _pool.shared_by(mine, [mine, *[_key("other", every)] * 7]) == _pool.HostShare(208.0, 1, {})


OVERLAPPING = """import json, os, sys
from pathlib import Path
os.sched_getaffinity = lambda pid: {0, 1, 2, 3}
from dew import _pool
from dew.data.dataset import Host
# Its peer as the pool gathers it: this process's keys, pinned to CPU 4 for 3.
_pool.share_host(lambda mine: [mine, json.loads(json.dumps(mine).replace("[0, 1, 2, 3]", "[0, 1, 2, 4]"))])
print(Host.current(Path(sys.argv[1]), Path(sys.argv[2])).cpus)
"""
"""A pool process allowed CPUs {0, 1, 2, 3} whose one peer is allowed {0, 1, 2, 4}, joining its pool in a
process of its own and printing the CPUs it sizes its loading for, under no cgroup limit."""


def test_processes_pinned_to_overlapping_cpus_size_for_their_share_of_each(tmp_path):
    """Two processes of a pool pinned to overlapping CPUs ({0, 1, 2, 3} and {0, 1, 2, 4}) each size for their
    share of each CPU, 2.5 of them, not their four (row 15385: each sized for the four it is allowed, the two
    together for five CPUs' work)."""
    membership = tmp_path / "cgroup"
    membership.write_text("0::/\n")
    paths = (Path(__file__).parents[1] / "src", Path(__file__).parent)
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": os.pathsep.join(map(str, paths))}
    ran = subprocess.run([sys.executable, "-c", OVERLAPPING, str(tmp_path), str(membership)], env=env,
                         capture_output=True, text=True, timeout=120, check=True)
    assert int(ran.stdout.split()[-1]) == 2


def test_processes_under_one_limited_parent_share_it(tmp_path, monkeypatch):
    """Two processes in cgroups of their own under one parent of four CPUs and 8 GiB each size for half the
    parent's, though each child's own limits are looser, three CPUs and 6 GiB (row 15385: each sized for the
    whole of what they shared, together overcommitting it)."""
    parent = tmp_path / "pod"
    for group, cpus, memory in ((parent, 4, 8), (parent / "a", 3, 6), (parent / "b", 3, 6)):
        group.mkdir(parents=True, exist_ok=True)
        (group / "cpu.max").write_text(f"{cpus * 100000} 100000\n")
        (group / "memory.max").write_text(f"{memory * 2**30}\n")
        (group / "memory.current").write_text("0\n")
    membership = tmp_path / "cgroup"
    membership.write_text("0::/pod/a\n")
    # Eight CPUs allowed and 64 GiB free, past both limits, so each bound is the parent's half.
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=64 * 2**30))
    mine = {**_pool.sharing_key(tmp_path, membership), "allowed": list(range(8))}
    theirs = {**mine, "levels": sorted([_pool.level_identity(parent), _pool.level_identity(parent / "b")])}
    share = _pool.shared_by(mine, [mine, theirs])
    assert share.bound == {_pool.level_identity(parent): 2, _pool.level_identity(parent / "a"): 1}
    host = Host.current(tmp_path, membership, share=share)
    assert (host.cpus, host.memory) == (2, 4 * 2**30)


def test_processes_seeing_one_limited_level_at_paths_of_their_own_share_it(tmp_path, monkeypatch):
    """Two processes that see one limited cgroup level at paths of their own (a container's namespace seeing
    its pod's at its root, the host at the pod's path) share it, each sized for half its four CPUs (the
    review of row 15385: levels named by path counted one cgroup as two, each process sized for all four)."""
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=64 * 2**30))
    pod = tmp_path / "host" / "pod"
    pod.mkdir(parents=True)
    (pod / "cpu.max").write_text("400000 100000\n")
    (tmp_path / "container").symlink_to(pod)
    membership = tmp_path / "cgroup"
    membership.write_text("0::/\n")
    host = {**_pool.sharing_key(pod, membership), "allowed": list(range(8))}
    container = {**_pool.sharing_key(tmp_path / "container", membership), "allowed": list(range(8, 16))}
    share = _pool.shared_by(host, [host, container])
    assert Host.current(pod, membership, share=share).cpus == 2


@pytest.fixture
def main_module(tmp_path, monkeypatch):
    """This process's main module, a script at `tmp_path` its test writes, as a run's training script is."""
    def made(source: str) -> None:
        script = tmp_path / "train.py"
        script.write_text(source)
        module = types.ModuleType("__main__")
        module.__file__ = str(script)
        module.__spec__ = None
        monkeypatch.setitem(sys.modules, "__main__", module)
        workers.worker_start.cache_clear()
    yield made
    workers.worker_start.cache_clear()


def test_a_loading_workers_start_makes_its_main_modules_imports_and_runs_none_of_its_statements(
        main_module, tmp_path, monkeypatch):
    """A loading worker's start is measured in an interpreter prepared as a spawned worker is
    (`multiprocessing.spawn.prepare`: this process's import path among it, an entry it added at runtime as a
    notebook or a checkout adds one), its main module's top-level imports made as a worker running a guarded
    script makes them and none of its statements run (`workers.WORKER`): a module importable only through
    that entry is imported there and its 512 MiB counted, and the script's own statement, an unguarded
    training's, never runs (rows 19851, 19852, 19856, 19857)."""
    ran, imported, added = tmp_path / "ran", tmp_path / "imported", tmp_path / "added"
    added.mkdir()
    (added / "dew_held_at_import.py").write_text(
        f"open({str(imported)!r}, 'a').write('imported\\n')\nheld = bytearray(b'\\x01') * (512 * 2**20)\n")
    monkeypatch.syspath_prepend(str(added))
    run = f"open({str(ran)!r}, 'a').write('ran\\n')\n"
    main_module(run)
    _, light = workers.worker_start()
    main_module("import dew_held_at_import\n" + run)
    started, heavy = workers.worker_start()
    # Most of the module's 512 MiB, its own pages, beside what its interpreter shares or gives back.
    assert started < float("inf") and heavy - light >= 384 * 2**20
    assert imported.read_text() == "imported\n" and not ran.exists()


@pytest.mark.parametrize(("memory", "batches"), [(2 * 2**30, 10), (2**20, 10**9)],
                         ids=["no worker pays", "no worker fits"])
def test_a_sized_read_runs_no_main_module_again(main_module, tmp_path, memory, batches):
    """An automatic read sized to read in its process, a short read of cheap batches no worker's start pays
    for, or a long one no worker fits the memory of, runs its main module (a script of no main guard, as a
    quickstart's is) only as itself: the measure of a worker's start runs none (it trained the script a
    second time inside that measure, rows 19851)."""
    import grain.python as pygrain
    import numpy as np

    from dew.data import Loading

    ran = tmp_path / "ran"
    main_module(f"open({str(ran)!r}, 'a').write('ran\\n')\n")
    records = pygrain.MapDataset.source([{"x": np.zeros(4, np.float32)}] * 64).to_iter_dataset()
    loading = Loading(workers="auto", host=Host(64, memory))
    assert loading.resolved(records, reads=1, batches=batches).workers == 0
    assert not ran.exists()


QUICKSTART = """
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from dew import Trainer
from dew.data import Memory
from dew.objectives.base import Aux, Objective

open("ran", "a").write("ran\\n")
x = np.linspace(-1, 1, 32, dtype=np.float32).reshape(32, 1)
data = Memory({"x": x, "y": 2 * x + 1}).shuffle(seed=0).repeat().batch(32)


class Regression(Objective):
    def __init__(self, model):
        self.model = model

    def init(self, key, variables=None):
        return self.model.init(key, jnp.zeros((1, 1), jnp.float32))

    def loss(self, variables, batch, step):
        return self.row_mean((self.model.apply(variables, batch["x"]) - batch["y"]) ** 2, batch), Aux({})


Trainer(Regression(nn.Dense(1)), optax.sgd(0.1), key=jax.random.key(0)).fit(data, steps=20, log_every=10)
open("loaded", "w").write("\\n".join(sys.modules))
"""
"""A training script of no main guard over 32 points in memory, as a quickstart's is, noting each run of its
top level in `ran` and the modules its fit left loaded in `loaded`."""


def test_a_script_of_no_main_guard_training_over_memory_runs_its_top_level_once(tmp_path):
    """`QUICKSTART` run as a script runs its top level once: automatic loading reads its few cheap batches in
    its process, timing no worker's whole start by running the script again (it trained twice, its second
    run inside that measure). Its fit, which launches no kernel and tunes none, loads neither a launch's base
    nor the opt-in tuner."""
    from process_support import fresh_environment

    (tmp_path / "train.py").write_text(QUICKSTART)
    # This checkout's package for the script and the workers it may start, whatever the host installed (row
    # 19854).
    subprocess.run([sys.executable, "train.py"], cwd=tmp_path, env=fresh_environment(), check=True,
                   capture_output=True)
    assert (tmp_path / "ran").read_text() == "ran\n"
    loaded = (tmp_path / "loaded").read_text().split()
    assert "dew.training.trainer" in loaded
    assert not {"dew.nn.kernels.tuning", "dew.nn.kernels.tuning_run"} & {*loaded}


def test_a_host_where_no_process_may_start_reads_in_its_process(main_module, monkeypatch):
    """Where the host refuses a process its start (a sandbox's: the live site's training contexts), automatic
    loading, the measure's first use, reads in the run's process rather than fail the run, and the measure of
    a loading worker's start says none ever starts (2026-12-13: the refused measure failed every training cell
    of the live site; row 19853: a measure cached before the refusal hid it)."""
    import grain.python as pygrain
    import numpy as np

    from dew.data import Loading

    main_module("")

    def refused(*arguments, **options):
        raise PermissionError(1, "Operation not permitted", sys.executable)

    monkeypatch.setattr(workers.subprocess, "run", refused)
    records = pygrain.MapDataset.source([{"x": np.zeros(4, np.float32)}] * 64).to_iter_dataset()
    host = Host(64, 2 * 2**30)
    assert Loading(workers="auto", host=host).resolved(records, reads=1, batches=10**9).workers == 0
    started, held = workers.worker_start()
    assert started == float("inf") and held == workers.WORKER_PROCESS_BYTES


def test_automatic_loading_sizes_its_workers_for_the_bytes_a_worker_holds():
    """A worker's own bytes count against the memory budget in full (`Loading.resolved`): where one holds
    a quarter of the budget, at most four workers start, whatever the CPUs."""
    import grain.python as pygrain
    import numpy as np

    from dew.data import Loading

    records = pygrain.MapDataset.source([{"x": np.zeros(4, np.float32)}] * 64).to_iter_dataset()
    host = Host(64, 2 * 2**30, worker_start=1e-6, worker_bytes=256 * 2**20)
    sized = Loading(workers="auto", host=host).resolved(records, reads=1, batches=10**9)
    assert 1 <= sized.workers <= 4
    roomier = dataclasses.replace(host, worker_bytes=1)
    assert Loading(workers="auto", host=roomier).resolved(records, reads=1, batches=10**9).workers > 4


def test_a_timed_step_takes_its_seconds_less_its_waits_and_other_work():
    """Exclude input waits and other work between drained steps, with a one-microsecond floor."""
    from dew.training.reading import Timing

    timing = Timing(votes=10)
    timing.drained((128.0, 4.0, 2.0))
    timing.drained((128.0625, 4.046875, 2.0))
    timing.drained((128.09375, 4.0703125, 2.00390625))
    timing.drained((128.125, 4.25, 2.00390625))
    assert timing.seconds == [0.015625, 0.00390625, 1e-6], timing.seconds


def slowed(row):
    """`row` after 6 ms of Python, which a read's workers take off its step."""
    time.sleep(0.006)
    return row


def test_a_fit_reopens_its_automatic_read_in_the_workers_that_keep_up_with_its_timed_step():
    """An automatic read that falls behind reopens at the consumed position. Only a full queue and
    a step covering even the slowest sampled batch can spare the extra worker. A read with no content
    identity cannot reopen exactly and starts all four workers immediately."""
    import math

    import grain.python as pygrain
    import jax
    import optax
    from recording import RecordingTracker
    from test_data_mixtures import READ, Indexed, Regression, assert_same, parameters

    from dew.data import Loading, Memory
    from dew.data.compile import compile
    from dew.data.pipeline import Pipeline
    from dew.data.sources.grain import from_grain
    from dew.telemetry.records import ReadTimed
    from dew.training import Layout, Observe, Trainer, TrainerAdvanced
    from dew.training.reading import TIMED_STEPS, _changes

    def chained(source):
        return Pipeline(source).shuffle(1).map(slowed).repeat(4).batch(8)

    chain = chained(Memory(Indexed(1, 512)))
    host = Host(4, 8 * 2**30, worker_start=1e-6, worker_bytes=1)
    automatic = compile(chain, read="memory", loading=Loading(workers="auto", host=host), steps=20)
    assert automatic.reading is not None and automatic.reading.loading.worker_count == 4
    sample = automatic.reading.loading.sized
    assert sample is not None
    assert not _changes(automatic, sample.slowest, TIMED_STEPS)
    assert _changes(automatic, sample.slowest, TIMED_STEPS - 1) == [(2, sample.python)]
    phased = dataclasses.replace(automatic, phases=(automatic, automatic))
    assert _changes(phased, sample.slowest, TIMED_STEPS) == [(2, sample.python)] * 2
    assert _changes(automatic, sample.python / 2, TIMED_STEPS) == [(3, sample.python)]

    def fitted(loader, tracker=None, observe=None):
        trainer = Trainer(Regression(), optax.sgd(0.5), key=jax.random.key(0), tracker=tracker,
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
        return parameters(trainer.fit(loader, steps=20, log_every=1, observe=observe))

    def processes():
        # This process's children at each step: its read's workers beside any it holds throughout.
        return Observe(1, lambda state: len(psutil.Process().children(recursive=True)))

    tracker, opened = RecordingTracker(), processes()
    timed = fitted(automatic, tracker, opened)
    [reopened] = [value for _, value in tracker.artifacts if isinstance(value, ReadTimed)]
    assert reopened.python_seconds > 0.048, reopened
    assert reopened.workers == min(4, math.ceil(reopened.python_seconds / reopened.step_seconds) + 1)
    held = dict(opened.values)
    assert held[20] - held[6] == reopened.workers - 1, held
    assert_same(timed, fitted(compile(chain, read="memory", loading=READ)), "the reopened read")

    unnamed = compile(chained(from_grain(pygrain.MapDataset.source(Indexed(1, 512)))),
                      loading=Loading(workers="auto", host=host), steps=20)
    assert unnamed.reading is not None and unnamed.reading.loading.worker_count == 4
    relaxed, kept = RecordingTracker(), processes()
    fitted(unnamed, relaxed, kept)
    assert not [value for _, value in relaxed.artifacts if isinstance(value, ReadTimed)]
    assert dict(kept.values)[1] - held[1] == 3, (dict(kept.values), held)



def test_automatic_loading_keeps_its_workers_to_its_first_real_workers_bytes(main_module):
    """A read that would start workers keeps them to the bytes its first real worker holds once it has read
    (`dew.data.workers.first_worker_bytes`, `Loading.fitted`): its main module run as Grain runs it, here a
    module table of 192 MiB (row 19872), and the corpus its records carry, 64 MiB read from memory (row
    19891), as many as the memory holds; none where it holds none though it holds the least a worker holds
    (row 19892). Sizing alone starts no worker (row 19916)."""
    import grain.python as pygrain
    import numpy as np

    from dew.data import Loading
    from dew.data.workers import first_worker_bytes

    main_module("held = bytearray(b'\\x01') * (192 * 2**20)\n")
    records = pygrain.MapDataset.source(np.ones((64, 2**18), np.float32)).to_iter_dataset()
    host = Host(8, 64 * 2**30, worker_start=1e-6)
    before = len(psutil.Process().children(recursive=True))
    # Room for two real workers and more of the least, whose bytes are the kernel's count: gVisor's takes the
    # pages a library is mapped in for the worker's own, 520 MiB of them where Linux counts 120.
    automatic = Loading(workers="auto", host=host, ram_budget_mb=1024)
    least = automatic.resolved(records, reads=1, batches=10**6).sized
    assert least is not None
    room = dataclasses.replace(automatic, ram_budget_mb=2 * (least.worker_bytes // 2**20 + 512))
    sized = room.resolved(records, reads=1, batches=10**6)
    assert len(psutil.Process().children(recursive=True)) == before
    assert sized.worker_count > 0 and sized.sized is not None and not sized.sized.stated
    held, _ = first_worker_bytes(records)
    assert held >= (192 + 48) * 2**20, held
    spread = sized.fitted(held)
    assert spread.sized is not None and spread.sized.stated and spread.sized.worker_bytes == held
    assert 0 < spread.worker_count == spread.sized.budget // (held + spread.sized.buffers), held
    assert spread.worker_count < sized.worker_count, (spread.worker_count, sized.worker_count)
    # Room for the least a worker holds, which imports alone, and none for the first real one.
    tight = dataclasses.replace(sized, sized=dataclasses.replace(
        sized.sized, budget=held + sized.sized.buffers - 96 * 2**20))
    assert tight.fitted(held).worker_count == 0


MODULE_SCOPE_READ = """
import jax
import numpy as np
import optax
from affine_run import Regression

from dew.data import Loading, Memory
from dew.data.compile import compile
from dew.data.dataset import Host
from dew.data.pipeline import Pipeline
from dew.training import Trainer

x = np.ones((256, 3), np.float32)
read = compile(Pipeline(Memory({"x": x, "y": 2 * x[:, :2]})).shuffle(0).repeat().batch(16),
               loading=Loading(workers="auto", host=Host(4, 8 * 2**30, worker_start=1e-6)), steps=4)

if __name__ == "__main__":
    Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0)).fit(read, steps=4, log_every=4)
"""
"""A training script that compiles its automatic read at module scope and fits under its main guard, as a
notebook's exported script does."""


def test_a_script_compiling_its_read_at_module_scope_fits_in_its_workers(tmp_path):
    """`MODULE_SCOPE_READ` run as a script fits: its read compiles at module scope, which its loading workers
    run again as Grain spawns them, and no worker starts until the guarded fit's reader opens (row 19916:
    sizing started one, whose module scope compiled the read again during its bootstrap, where Python
    refuses a nested start)."""
    from process_support import fresh_environment

    (tmp_path / "train.py").write_text(MODULE_SCOPE_READ)
    done = subprocess.run([sys.executable, "train.py"], cwd=tmp_path, env=fresh_environment(),
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
