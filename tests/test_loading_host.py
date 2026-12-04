"""What automatic loading sizes its workers for (`dew.data.dataset.Host`): this process's share of its host
among its pool's processes (`dew._pool.share_host`), and a worker's own memory as a worker of this process
holds it (`dew.data.workers.worker_start`)."""

import dataclasses
import sys
import types

import pytest

from dew import _pool
from dew.data import workers
from dew.data.dataset import Host


def test_processes_sharing_a_host_each_size_for_their_share_of_it():
    """Eight processes of a pool on one host, allowed the same CPUs under no limit, each size for an eighth of
    its CPUs and of its memory (an 8 x H100 node, 2026-12-02: eight processes each sized its loading workers
    for the whole node and it ran 1.7 TB out of memory); processes pinned to CPUs of their own share the
    host's memory alone; a process alone keeps the host whole; and the host a process reads is its share."""
    cpus, memory = _pool.sharing_keys()
    mine = [cpus, memory]
    assert _pool.shared_by(mine, [mine] * 8) == _pool.HostShare(8, 8)
    pinned = [[f"{cpus}-{rank}", memory] for rank in range(7)]
    assert _pool.shared_by(mine, [mine, *pinned]) == _pool.HostShare(1, 8)
    assert _pool.shared_by(mine, [mine]) == _pool.HostShare()
    host = Host(208, 1771 * 2**30)
    assert host.shared(_pool.HostShare(8, 8)) == Host(26, 1771 * 2**30 // 8)
    assert host.shared(_pool.HostShare()) == host
    whole = Host.current(share=_pool.HostShare())
    assert Host.current(share=_pool.HostShare(4, 1)).cpus == max(1, whole.cpus // 4)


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
