"""What automatic loading sizes its workers for (`dew.data.dataset.Host`): this process's share of its host
among its pool's processes (`dew._pool.share_host`), and a worker's own memory as a worker of this process
holds it (`dew.data.workers.worker_start`)."""

import dataclasses
import os
import subprocess
import sys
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


def test_a_loading_worker_is_measured_as_one_of_its_processes_would_hold_its_main_module(main_module):
    """A loading worker's own memory is measured as a worker of this process would hold it: Grain spawns its
    workers, which run the run's main module again before their first record, so what a training script
    holds as it imports is each worker's too (a decision run's workers held 0.80 GiB private each, against the
    219 MiB a worker of no script measured). A script holding 512 MiB at import measures a worker that much
    heavier than an empty one; a script whose run as a worker fails is measured importing alone."""
    main_module("")
    _, light = workers.worker_start()
    main_module("held = bytearray(b'\\x01') * (512 * 2**20)\n")
    _, heavy = workers.worker_start()
    # Most of the script's 512 MiB, its own pages, beside what its interpreter shares or gives back.
    assert heavy - light >= 384 * 2**20
    main_module("raise SystemExit(3)\n")
    assert workers.worker_start()[1] == workers.WORKER_PROCESS_BYTES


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
