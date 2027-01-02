"""Compare real process pools started by `dew launch` with one process over the same devices."""

import functools
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from process_support import device_flags
from reference_error import as_given, assert_as_exact

from dew._cli.launch import FAILURE_GRACE
from dew.distributed.placement import parameter_axes
from dew.parity import FEWEST_SEEDS
from dew.parity_stages import staged_units

# Needs the eight simulated CPU devices conftest configures, except the tests
# that name fewer: those of stand-in devices need none, and a four-GPU run
# takes the pool tests of two as one GPU a process.
pytestmark = pytest.mark.mesh

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("distribution_worker.py")
SEEDS = FEWEST_SEEDS
"""The seeds check 1 judges a pool's values by (`launches_as_exact`)."""
DRAWS = staged_units(SEEDS)
"""The independent draws a launch computes for it (a worker's `--draws`): check 1's two stages'."""
DRAW_SECONDS = 20
"""What a launch is given for each of its draws beyond its own run, a bound and no measure: a draw is a fit
of a few steps on the trainer the launch already compiled."""


def launches_as_exact(label: str, dew, reference, truth, *, seeds: int) -> None:
    """Check 1 (`reference_error.assert_as_exact`) over three launches of one worker: `dew`'s values (a
    pool of processes) are as exact as `reference`'s (one process of every device) from `truth`, the same
    runs in float64 in one process. Each is its launch's values by draw, `staged_units(seeds)` of them (the
    worker's `--draws`), a tree of named arrays a draw, `truth`'s float64: draw `d` of every launch starts
    from the one initial state and the one batch that `d` names, so the three differ by their arithmetic
    and their topology alone. The launches are whole runs in processes of their own, so each arm reads its
    launch's values by the draw's index and the gate runs it as given; a second stage reads the further
    draws the launches already hold."""
    def read(launch):
        return as_given(lambda index: launch[int(index)])

    assert_as_exact(read(dew), read(reference), lambda seed: (np.asarray(seed),), label, seeds=seeds,
                    truth_fn=read(truth))


def start(*arguments: str, devices: int) -> subprocess.Popen:
    """`dew launch` on this machine with `devices` devices a process: simulated
    CPU devices, or on a GPU run that many GPUs of the machine's own."""
    import jax

    from dew._devices import is_gpu

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    if is_gpu(jax.default_backend()):
        placement = ["--devices-per-process", str(devices)]
    else:
        env["JAX_PLATFORMS"] = "cpu"
        placement = ["--env", f"XLA_FLAGS={device_flags(devices)}"]
    return subprocess.Popen(
        [sys.executable, "-m", "dew._cli.main", "launch", *placement, *arguments],
        cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def finished(process: subprocess.Popen, timeout: float = 600) -> subprocess.CompletedProcess:
    """A started launch once it has ended, stopping it after `timeout` seconds."""
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # A test deadline is a failed run. A first signal asks the launcher
        # for graceful shutdown. Its second stops every remaining rank's
        # process group, including those that ignore the first signal.
        process.terminate()
        try:
            stdout, stderr = process.communicate(timeout=FAILURE_GRACE)
        except subprocess.TimeoutExpired:
            process.terminate()
            stdout, stderr = process.communicate()
        pytest.fail(f"the pool was still running after {timeout}s\n{stdout}{stderr}")
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


def launch(*arguments: str, devices: int, timeout: float = 600) -> subprocess.CompletedProcess:
    return finished(start(*arguments, devices=devices), timeout)


@functools.cache
def launches() -> ThreadPoolExecutor:
    """Where the pools' launches run (`begun`): beside each other over simulated CPU devices, each launch's
    its own, so a test waits for its slowest launch, not their sum (row 20141: a pool, its reference and
    their truth, launched in turn, were 126 s of the 127 its test took); one at a time on a GPU run, whose
    launches share the machine's GPUs."""
    import jax

    from dew._devices import is_gpu

    return ThreadPoolExecutor(1 if is_gpu(jax.default_backend()) else None, thread_name_prefix="launch")


def begun(tmp_path: Path, mesh: dict, processes: int, devices: int = 8, *, draws: range = range(0),
          float64: bool = False) -> Callable[[], dict]:
    """The worker's run over a pool of `processes` on `devices` devices, begun (`launches`), and what waits
    for its record: its trained parameters split over every parameter axis the mesh has
    (`sharded.assert_sharded`); with `draws`, those further runs' losses too (`Draws`), `float64` the
    float64 truth's."""
    out = tmp_path / f"draws-{draws.start}.json"
    running = launches().submit(
        launch, "--processes-per-host", str(processes), "--",
        sys.executable, str(WORKER), "--out", str(out), "--mesh", json.dumps(mesh),
        "--draws", str(len(draws)), "--first-draw", str(draws.start), *(["--float64"] if float64 else []),
        devices=devices // processes, timeout=600 + DRAW_SECONDS * len(draws))

    def record() -> dict:
        done = running.result()
        assert done.returncode == 0, done.stdout + done.stderr
        record = json.loads(out.read_text())
        wanted = {axis for axis in parameter_axes(record["mesh"]) if record["mesh"][axis] > 1}
        assert wanted <= set(record["split_axes"]), (wanted, record["split_axes"])
        return record
    return record


class Staged[Launched]:
    """A pool's draws as check 1's two stages read them, by a launch of a range of draws begun and what
    waits for what it returns (`begin`): the first SEEDS draws run with the first launch, begun with the
    stages and waited for when first read (`first`), and the further ones, which only the second stage
    reads, in one more launch of the same pool when one is first asked for. A site that passes its first
    stage then costs a fifth of the draws."""

    def __init__(self, begin: Callable[[range], Callable[[], Launched]]):
        self._first = begin(range(SEEDS))
        self._further, self._second = functools.partial(begin, range(SEEDS, DRAWS)), None

    @functools.cached_property
    def first(self) -> Launched:
        return self._first()

    def at(self, draw: int) -> tuple[Launched, int]:
        """The launch that holds `draw`, and the draw's place in it."""
        if draw < SEEDS:
            return self.first, draw
        if self._second is None:
            self._second = self._further()()
        return self._second, draw - SEEDS


class Draws:
    """A launch's losses by draw (`launches_as_exact`), in the dtype the run computed them in, and its
    first launch's record, the draws launched as check 1's stages read them (`Staged`)."""

    def __init__(self, tmp_path: Path, mesh: dict, processes: int, devices: int = 8, *,
                 float64: bool = False):
        self._staged = Staged(lambda draws: begun(tmp_path, mesh, processes, devices, draws=draws,
                                                  float64=float64))

    @property
    def record(self) -> dict:
        return self._staged.first

    def __getitem__(self, draw: int) -> dict[str, np.ndarray]:
        record, at = self._staged.at(draw)
        return {"losses": np.asarray(record["draws"][at], record["loss_dtype"])}


@pytest.fixture(scope="module")
def reference(tmp_path_factory) -> Draws:
    return Draws(tmp_path_factory.mktemp("reference"), {"fsdp": 8}, processes=1)


@pytest.fixture(scope="module")
def truth(tmp_path_factory) -> Draws:
    """The reference's runs in float64, one process: the truth a pool and the reference are held to."""
    return Draws(tmp_path_factory.mktemp("truth"), {"fsdp": 8}, processes=1, float64=True)


@pytest.mark.shared_setup("pools")
def test_hybrid_sharding_groups_hosts_into_replicas_and_trains_like_fsdp(tmp_path, reference, truth):
    """Four processes of two devices, fsdp=2 over replicas=2: each replica is
    two processes and fsdp crosses the pair, where `jax.make_mesh` would put
    every fsdp group on one process. The losses are as exact as plain fsdp's
    over all eight devices (check 1, from the same runs in float64)."""
    pool = Draws(tmp_path, {"fsdp": 2, "replicas": 2}, processes=4)
    assert pool.record["processes"] == 4 and pool.record["mesh"]["data"] == 4
    assert pool.record["fsdp_groups"] == [[0, 1], [0, 1], [2, 3], [2, 3]]
    launches_as_exact("hybrid sharding across four processes", pool, reference, truth, seeds=SEEDS)


@pytest.mark.shared_setup("pools")
@pytest.mark.parametrize("mesh", [{"fsdp": 2, "stage": 2}, {"fsdp": 2, "sequence": 2}],
                         ids=["stage", "sequence"])
def test_processes_that_hold_the_same_rows_read_the_same_share(tmp_path, reference, truth, mesh):
    """Four processes of one device, with the pipeline's stage axis or a split sequence between them: each
    pair holds one row shard, so the pair reads one share of the batch and the pool trains losses as exact as
    one process of every device trains (check 1, both from the same runs in float64, whose losses no mesh
    lays out otherwise). A leaf the sequence axis splits is placed from the share whole. One process over the
    same mesh reads every row, the one share, and places it whole."""
    import jax
    from distribution_worker import placed_whole

    from dew.data.dataset import DataPartition
    from dew.training import MeshSpec

    alone = MeshSpec(**mesh).build(jax.devices()[:4])
    share = DataPartition.of(alone)
    assert (share.count, share.readers) == (1, 1) and placed_whole(alone, share)
    pool = Draws(tmp_path, mesh, processes=4, devices=4)

    assert pool.record["partition"] == {"count": 2, "readers": 2}
    assert pool.record["placed_whole"]
    launches_as_exact(f"four processes that share rows over {sorted(mesh)}", pool, reference, truth,
                      seeds=SEEDS)


STALLED_POOL = """
import sys, threading, time
from pathlib import Path
from dew.runtime_calls import handing
from dew.training import prepare_process

# This pool runs only a reduction. Keep the short execution bound on that
# workload without timing the first use of unrelated BLAS or DNN libraries.
with handing(lambda device: {}, ()):
    prepare_process(xla_flags=f"--xla_gpu_execution_terminate_timeout={sys.argv[2]}")
import jax, numpy as np
from jax.sharding import NamedSharding, PartitionSpec
from dew.training import MeshSpec

mesh = MeshSpec(fsdp=jax.device_count()).build()
rows = NamedSharding(mesh, PartitionSpec("fsdp"))
whole = np.ones((jax.device_count() * 256, 256), np.float32)
x = jax.make_array_from_callback(whole.shape, rows, lambda index: whole[index])
step = jax.jit(lambda x: x / x.sum(), out_shardings=rows)
for _ in range(3):
    x = step(x).block_until_ready()
rank = jax.process_index()
(Path(sys.argv[1]) / str(rank)).write_text(str(time.monotonic()))
if rank == 1:
    threading.Event().wait()
else:
    step(x).block_until_ready()
"""


def a_rank_that_stalls_between_collectives_ends_the_pool(tmp_path):
    """Rank 1 stops before its fourth step without failing, as a rank blocked
    on a read, or on a compile that waits for its peers, does. Rank 0 waits
    inside that step's reduction. Every process stays alive and none fails,
    so only a bound on one execution can end the pool: rank 0's runs past
    the pool's execution timeout, shortened here, and the launch ends."""
    started, bound = time.monotonic(), 20
    done = launch("--processes-per-host", "2", "--", sys.executable, "-c", STALLED_POOL,
                  str(tmp_path), f"{bound}s", devices=1, timeout=600)
    ended = time.monotonic()
    assert done.returncode != 0, done.stdout + done.stderr
    ready = [tmp_path / str(rank) for rank in range(2)]
    assert all(path.is_file() for path in ready), done.stdout + done.stderr
    assert ended - float(ready[0].read_text()) >= bound, done.stdout + done.stderr
    assert ended - started < 150, done.stdout + done.stderr


def a_rank_that_holds_nothing_copies_none_of_the_tree_to_its_host():
    """With held_by="first" only process 0 holds the gathered tree. Process 1
    takes part in every computation and agreement, and copies none of the
    tree's values to its host: its preflight waits on each shard, which raises
    a failed computation's error as a copy would. The copy moved every rank's
    whole replica of a data-parallel policy to its host, 1.2 GiB of
    Qwen3-0.6B's weight push on each of three RTX 3090s. JAX's transfer guard
    logs every implicit device-to-host copy on a GPU, where the count is
    taken; process 0's copies of the tree show that the log is on."""
    program = (
        "import dew.training.runtime as runtime\n"
        "runtime.prepare_process()\n"
        "import jax, jax.numpy as jnp, numpy as np\n"
        "from jax.sharding import NamedSharding, PartitionSpec\n"
        "from dew import distributed as coordination\n"
        "from dew.training import MeshSpec\n"
        "mesh = MeshSpec(fsdp=jax.device_count()).build()\n"
        "def placed(value, spec):\n"
        "    return jax.make_array_from_callback(value.shape, NamedSharding(mesh, spec),"
        " lambda index: value[index])\n"
        "tree = {'sharded': [placed(np.full((2 * jax.device_count(), 37), i, np.float32),"
        " PartitionSpec('fsdp')) for i in range(3)],\n"
        "        'replicated': [placed(np.full((7, 37), i, np.float32), PartitionSpec()) "
        "for i in range(3)],\n"
        "        'local': jnp.ones((5, 37))}\n"
        "with jax.transfer_guard_device_to_host('log_explicit'):\n"
        "    held = coordination.collective_host(tree, phase='t', held_by='first')\n"
        "print('held', jax.process_index(), held is not None, flush=True)\n"
    )
    done = launch("--processes-per-host", "2", "--", sys.executable, "-c", program, devices=1, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    # Every leaf of the tree, and every shard of one, is (n, 37); nothing else the gather moves is.
    copies = {rank: sum(line.startswith(f"[{rank}] ") and "device-to-host transfer: shape=(" in line
                        and ",37)" in line for line in done.stdout.splitlines()) for rank in "01"}
    assert copies["0"] > 0 and copies["1"] == 0, (copies, done.stdout)
