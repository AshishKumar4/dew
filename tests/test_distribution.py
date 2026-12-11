"""Hybrid sharded data parallelism, context parallelism and rollout
scheduling across real processes, started by `dew launch`.

Each pool is two processes of four simulated CPU devices on this machine,
launched the way a two-node run is: `dew launch` puts the coordinator, the
process count and the rank in the environment, and the worker joins through
`prepare_process`. The reference is the same worker as one process of eight
devices on plain fsdp. A mesh whose fsdp axis stays inside one process and
whose data axis crosses the two is hybrid sharding; the losses it trains to
have to be the reference's.
"""

import functools
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from lane_environment import outside_any_cluster
from process_support import coordinator_port, device_flags, raised
from reference_error import as_given, assert_as_exact

from dew.distributed.placement import parameter_axes
from dew.parity import FEWEST_SEEDS
from dew.parity_stages import staged_units

# Needs the eight simulated CPU devices conftest configures, except the tests
# that name fewer: those of stand-in devices need none, and a four-GPU run
# takes the pool tests of two as one GPU a process.
pytestmark = pytest.mark.mesh

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("distribution_worker.py")
SCHEDULER = Path(__file__).with_name("scheduler_worker.py")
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

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    if jax.default_backend() == "gpu":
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
        # SIGTERM, not the SIGKILL a timed-out run sends: the launcher stops
        # its ranks, which run in sessions of their own, before it exits.
        process.terminate()
        stdout, stderr = process.communicate(timeout=60)
        pytest.fail(f"the pool was still running after {timeout}s\n{stdout}{stderr}")
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


def launch(*arguments: str, devices: int, timeout: float = 600) -> subprocess.CompletedProcess:
    return finished(start(*arguments, devices=devices), timeout)


def train(tmp_path: Path, mesh: dict, processes: int, devices: int = 8, *, draws: range = range(0),
          float64: bool = False) -> dict:
    """The worker's record of a pool of `processes` over `devices` CPU devices,
    whose trained parameters are split over every parameter axis the mesh
    has (`sharded.assert_sharded`); with `draws`, of those further runs'
    losses too (`Draws`), `float64` the float64 truth's."""
    out = tmp_path / f"{len(list(tmp_path.iterdir()))}.json"
    done = launch("--processes-per-host", str(processes), "--",
                  sys.executable, str(WORKER), "--out", str(out), "--mesh", json.dumps(mesh),
                  "--draws", str(len(draws)), "--first-draw", str(draws.start),
                  *(["--float64"] if float64 else []),
                  devices=devices // processes, timeout=600 + DRAW_SECONDS * len(draws))
    assert done.returncode == 0, done.stdout + done.stderr
    record = json.loads(out.read_text())
    wanted = {axis for axis in parameter_axes(record["mesh"]) if record["mesh"][axis] > 1}
    assert wanted <= set(record["split_axes"]), (wanted, record["split_axes"])
    return record


class Staged[Launched]:
    """A pool's draws as check 1's two stages read them, by what a launch of a range of draws returns
    (`launched`): the first SEEDS draws run with the first launch (`first`), and the further ones, which
    only the second stage reads, in one more launch of the same pool when one is first asked for. A site
    that passes its first stage then costs a fifth of the draws."""

    def __init__(self, launched: Callable[[range], Launched]):
        self.first = launched(range(SEEDS))
        self._further, self._second = functools.partial(launched, range(SEEDS, DRAWS)), None

    def at(self, draw: int) -> tuple[Launched, int]:
        """The launch that holds `draw`, and the draw's place in it."""
        if draw < SEEDS:
            return self.first, draw
        if self._second is None:
            self._second = self._further()
        return self._second, draw - SEEDS


class Draws:
    """A launch's losses by draw (`launches_as_exact`), in the dtype the run computed them in, and its
    first launch's record, the draws launched as check 1's stages read them (`Staged`)."""

    def __init__(self, tmp_path: Path, mesh: dict, processes: int, devices: int = 8, *,
                 float64: bool = False):
        self._staged = Staged(lambda draws: train(tmp_path, mesh, processes, devices, draws=draws,
                                                  float64=float64))
        self.record = self._staged.first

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


VARIANTS = """
import functools, json, os, sys
from pathlib import Path
mode, base, route = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
os.environ['XDG_CACHE_HOME'] = str(base / 'home')
if route:
    # The cache a launcher names in the environment, which Dew's own preparation finds named.
    os.environ['JAX_COMPILATION_CACHE_DIR'] = str(base / f"own{os.environ['DEW_PROCESS_ID']}")
from dew.training.runtime import prepare_process
prepare_process()
import jax, jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from dew import _cache
from dew.nn.kernels.templates import report
from dew.telemetry.compiles import Compiles
rank, mesh = jax.process_index(), jax.make_mesh((jax.device_count(),), ('data',))
ROWS = {'a': 2, 'b': 3}

def step(x):
    return (x * 2.0).sum()

def lowered(name):
    shape, placed = (ROWS[name] * jax.device_count(), 8), NamedSharding(mesh, P('data'))
    return jax.jit(step).lower(jax.ShapeDtypeStruct(shape, jnp.float32, sharding=placed))

def compiled(names):
    programs = [(lowered(n), None, functools.partial(lowered, n)) for n in names]
    return dict(zip(names, report.compiled_at_once(programs)))

def files(directory):
    return {path.name for path in directory.iterdir() if path.is_file()}

if mode == 'warm':
    cache = base / 'shared'
    _cache.enable_compilation_cache(str(cache), implicit=True)
    jax.config.update('jax_agree_cache_reads_between_hosts', False)
    written = {}
    for name in ROWS:
        before = files(cache)
        compiled([name])
        written[name] = sorted(files(cache) - before)
    (base / f'warm{rank}.json').write_text(json.dumps(written))
else:
    # One CPU: `compiled_at_once` compiles one program at a time, in each process's order (`compile_threads`).
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if not route:
        _cache.enable_compilation_cache(str(base / f'own{rank}'), implicit=True)
    with Compiles(None) as compiles:
        held = compiled(['a', 'b'] if rank == 0 else ['b', 'a'])
    values = {}
    for name in ROWS:
        x = jax.device_put(jnp.ones((ROWS[name] * jax.device_count(), 8)), NamedSharding(mesh, P('data')))
        values[name] = float(held[name](x))
    (base / f'run{rank}.json').write_text(json.dumps({
        'agreed': jax.config.jax_agree_cache_reads_between_hosts, 'values': values,
        'read': sorted(str(program.cache) for program in compiles.programs if program.kind == 'compiled')}))
"""
"""Two specializations of one program, `jit_step` at two shapes, compiled at once through Dew's compile
point (`report.compiled_at_once`) on each process of a pool: warmed into one cache (`warm`, every process
compiling both, process 0 writing them), then run from caches of their own (`run`), a held by both and b
by process 1 alone, process 0 asking a then b and process 1 b then a, each compiling one at a time."""


@pytest.mark.parametrize("shared", [True, False], ids=["shared", "apart"])
def test_a_pool_caches_by_default_only_where_its_processes_share_the_directory(tmp_path, monkeypatch, shared):
    """A pool of two processes caches its compilations under the user's cache directory where both
    read it as one, and leaves the cache off where each has its own: JAX writes entries from process
    0 alone, so caches apart would find a step on one process and compile it on the other. Wherever a
    pool's processes hold different programs in their caches, they agree program by program whether every
    one reads it (`jax_agree_cache_reads_between_hosts`, Dew's for every pool, its cache named by Dew's run or
    in the environment, row 16171): of two variants of one step,
    named alike and asked for in opposite orders, the one both hold is read on both and the one one holds is
    compiled on both, as each compile's ledger says (`Program.cache`), and both processes step them (row
    16011: one process read its step from its cache while the other compiled it, its autotuning spread over
    the hosts, and the pool stood with every GPU idle). Each compiling one at a time, a pool's processes take
    their programs in one order (`report._pool_order`): in orders of their own each would wait on a program
    the other had not begun."""
    program = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "base = Path(sys.argv[1])\n"
        "own = base / os.environ['DEW_PROCESS_ID']\n"
        "os.environ['XDG_CACHE_HOME'] = str(base if sys.argv[3] == 'shared' else own)\n"
        "from dew.training.runtime import prepare_process\n"
        "prepare_process()\n"
        "import jax\n"
        "held = jax.config.jax_compilation_cache_dir\n"
        "Path(sys.argv[2], f'{jax.process_index()}.json').write_text(json.dumps(held))\n"
    )
    out = tmp_path / "out"
    out.mkdir()
    # The user's own default alone: no cache a run or the fleet names (`dew._cache`'s DEW_XLA_CACHE_ROOT).
    for name in ("JAX_COMPILATION_CACHE_DIR", "JAX_ENABLE_COMPILATION_CACHE", "DEW_XLA_CACHE_ROOT"):
        monkeypatch.delenv(name, raising=False)
    done = launch("--processes-per-host", "2", "--", sys.executable, "-c", program,
                  str(tmp_path / "home"), str(out), "shared" if shared else "apart", devices=1, timeout=150)
    assert done.returncode == 0, done.stdout + done.stderr
    directories = [json.loads(path.read_text()) for path in sorted(out.iterdir())]
    if not shared:
        assert directories == [None] * 2
        return
    # One directory both read, under the user's cache: this Python's, and its CUDA plugins' builds where it
    # has any (`dew._cache`'s default).
    minor = f"python{sys.version_info.major}.{sys.version_info.minor}"
    held = Path(directories[0])
    assert directories == [str(held)] * 2
    assert held.parent == tmp_path / "home" / "dew" / "xla" and held.name.startswith(minor)
    variants = tmp_path / "variants"
    variants.mkdir()
    # Warmed once, then run from caches of their own, as Dew's run names them and as the environment does.
    for mode, route in (("warm", []), ("run", []), ("run", ["environment"])):
        if mode == "run":
            written = json.loads((variants / "warm0.json").read_text())
            for rank, names in enumerate((("a",), ("a", "b"))):
                shutil.rmtree(variants / f"own{rank}", ignore_errors=True)
                (variants / f"own{rank}").mkdir()
                for file in (file for name in names for file in written[name]):
                    shutil.copy(variants / "shared" / file, variants / f"own{rank}" / file)
        done = launch("--processes-per-host", "2", "--", sys.executable, "-c", VARIANTS, mode, str(variants),
                      *route, devices=1, timeout=300)
        assert done.returncode == 0, done.stdout + done.stderr
        if mode == "warm":
            continue
        runs = [json.loads((variants / f"run{rank}.json").read_text()) for rank in range(2)]
        read = [(run["agreed"], run["read"]) for run in runs]
        assert read == [(True, ["loaded", "missed"])] * 2, (route, runs)
        # Each variant's ones, two rows a device of two (a) or three (b), eight wide, doubled and summed.
        assert runs[0]["values"] == runs[1]["values"] == {"a": 64.0, "b": 96.0}, runs


def test_hybrid_sharding_groups_hosts_into_replicas_and_trains_like_fsdp(tmp_path, reference, truth):
    """Four processes of two devices, fsdp=2 over replicas=2: each replica is
    two processes and fsdp crosses the pair, where `jax.make_mesh` would put
    every fsdp group on one process. The losses are as exact as plain fsdp's
    over all eight devices (check 1, from the same runs in float64)."""
    pool = Draws(tmp_path, {"fsdp": 2, "replicas": 2}, processes=4)
    assert pool.record["processes"] == 4 and pool.record["mesh"]["data"] == 4
    assert pool.record["fsdp_groups"] == [[0, 1], [0, 1], [2, 3], [2, 3]]
    launches_as_exact("hybrid sharding across four processes", pool, reference, truth, seeds=SEEDS)


@pytest.mark.parametrize("mesh", [{"fsdp": 2, "stage": 2}, {"fsdp": 2, "sequence": 2}],
                         ids=["stage", "sequence"])
def test_processes_that_hold_the_same_rows_read_the_same_share(tmp_path, truth, mesh):
    """Four processes of one device, with the pipeline's stage axis or a split
    sequence between them: each pair holds one row shard, so the pair reads
    one share of the batch and the pool trains losses as exact as one
    process of four devices trains (check 1, held to the runs in float64,
    whose losses no mesh lays out otherwise: the module's `truth`).
    Every process reading its own quarter of the rows, as the loaders once
    did, trained this stage mesh to 4.42, 4.03, 3.91 against 4.60, 3.47,
    2.87, and fed the sequence mesh a batch of half its rows. A leaf the
    sequence axis splits is placed from the share whole."""
    alone = Draws(tmp_path, mesh, processes=1, devices=4)
    pool = Draws(tmp_path, mesh, processes=4, devices=4)

    assert pool.record["partition"] == {"count": 2, "readers": 2}
    assert alone.record["partition"] == {"count": 1, "readers": 1}
    assert pool.record["placed_whole"] and alone.record["placed_whole"]
    launches_as_exact(f"four processes that share rows over {sorted(mesh)}", pool, alone, truth, seeds=SEEDS)


def stepping_pool(rank_one: str, *, execution_timeout: str | None = None) -> str:
    """A program that steps a reduction over every device of the pool, where
    rank 1 runs the statement `rank_one` before its fourth step.
    `execution_timeout` shortens the pool's bound on one execution."""
    shortened = ("import dew.training.runtime as runtime\n"
                 f"runtime.EXECUTION_TIMEOUT = {execution_timeout!r}\n") if execution_timeout else ""
    return (shortened
            + "import threading\n"
            "from dew.training.runtime import prepare_process\n"
            "prepare_process()\n"
            "import jax, numpy as np\n"
            "from jax.sharding import NamedSharding, PartitionSpec\n"
            "from dew.training import MeshSpec\n"
            "mesh = MeshSpec(fsdp=jax.device_count()).build()\n"
            "rows = NamedSharding(mesh, PartitionSpec('fsdp'))\n"
            "whole = np.ones((jax.device_count() * 256, 256), np.float32)\n"
            "x = jax.make_array_from_callback(whole.shape, rows, lambda index: whole[index])\n"
            "step = jax.jit(lambda x: x / x.sum(), out_shardings=rows)\n"
            "for index in range(100000):\n"
            "    if index == 3 and jax.process_index() == 1:\n"
            f"        {rank_one}\n"
            "    x = step(x)\n"
            "    x.block_until_ready()\n")


ONE_SLURM_TASK = {"SLURM_JOB_ID": "4242", "SLURM_NTASKS": "1", "SLURM_PROCID": "0",
                  "SLURM_LOCALID": "0", "SLURM_STEP_NODELIST": "dew-no-such-host",
                  "SLURM_STEP_NUM_NODES": "1"}
"""What srun sets for a step of one task, on a node no container resolves."""


@pytest.mark.mesh(devices=0)
def test_one_slurm_task_joins_no_pool():
    """srun with one task sets SLURM_JOB_ID, and JAX's Slurm detection then
    starts a one-process pool whose coordinator is the node's name. A
    container on the node need not resolve that name (the box's did not):
    the process waited 300 s to register and aborted. One task is no pool,
    so the process starts on its own."""
    env = {**outside_any_cluster(os.environ), **ONE_SLURM_TASK, "PYTHONPATH": str(REPO_ROOT / "src"),
           "JAX_PLATFORMS": "cpu"}
    done = subprocess.run([sys.executable, "-c", JOINED], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert joined(done.stdout) == {"initialized": False, "processes": 1, "rank": 0}, done.stdout


JOINED = ("import json\n"
          "from dew.training.runtime import prepare_process\n"
          "prepare_process()\n"
          "import jax\n"
          "print('JOINED', json.dumps({'initialized': jax.distributed.is_initialized(),\n"
          "                            'processes': jax.process_count(), 'rank': jax.process_index()}))\n")
"""A process that prepares itself and reports the pool it joined: whether it initialized JAX's distributed
runtime, its pool's process count and its own rank (row 4497: an exit status alone said none of it)."""


def joined(stdout: str) -> dict:
    """The pool a `JOINED` program reported."""
    (line,) = [line for line in stdout.splitlines() if line.startswith("JOINED ")]
    return json.loads(line.removeprefix("JOINED "))


@pytest.mark.mesh(devices=0)
def test_an_mpirun_inside_one_slurm_task_forms_its_pool():
    """mpirun started inside a one-task allocation sets Open MPI's rank
    variables beside Slurm's. JAX's detection reads Open MPI's first and
    forms the pool mpirun started, so the one-task rule has to leave the
    process to it, here a pool of one rank."""
    port = coordinator_port()
    env = {**outside_any_cluster(os.environ), **ONE_SLURM_TASK, "PYTHONPATH": str(REPO_ROOT / "src"),
           "JAX_PLATFORMS": "cpu",
           "OMPI_MCA_orte_hnp_uri": "1531576320.0;tcp://127.0.0.1:34911",
           "OMPI_COMM_WORLD_SIZE": "1", "OMPI_COMM_WORLD_RANK": "0",
           "OMPI_COMM_WORLD_LOCAL_RANK": "0", "JAX_COORDINATOR_PORT": str(port)}
    done = subprocess.run([sys.executable, "-c", JOINED], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert joined(done.stdout) == {"initialized": True, "processes": 1, "rank": 0}, done.stdout


def a_rank_that_stalls_between_collectives_ends_the_pool():
    """Rank 1 stops before its fourth step without failing, as a rank blocked
    on a read, or on a compile that waits for its peers, does. Rank 0 waits
    inside that step's reduction. Every process stays alive and none fails,
    so only a bound on one execution can end the pool: rank 0's runs past
    the pool's execution timeout, shortened here, and the launch ends."""
    started = time.monotonic()
    done = launch("--processes-per-host", "2", "--", sys.executable, "-c",
                  stepping_pool("threading.Event().wait()", execution_timeout="20s"),
                  devices=1, timeout=600)
    assert done.returncode != 0, done.stdout + done.stderr
    assert time.monotonic() - started < 150, done.stdout + done.stderr


def test_a_launchs_errors_are_read_past_log_lines_written_amid_a_traceback():
    """A pool's ranks each ending with an error (`raised`), rank 1's traceback broken by its coordination
    agent's log of the service gone, written from another thread before the traceback's closing line, as a
    pool's process 0 that ended first leaves its peers: each rank's error read, rank 1's its own."""
    frames = ["Traceback (most recent call last):", '  File "<string>", line 12, in <module>',
              "    agreed_same(phase, preflight)"]
    failure = "Process phase t failed on rank 1: RuntimeError: gone"
    rank0 = [*frames, f"dew._coordination.PeerFailure: {failure}"]
    # The agent's fatal log and its continuation lines, none indented, before rank 1's closing line.
    agent = ["F0101 00:00:00.000000    1000 client.h:86] Terminating process because the JAX distributed"
             " service detected fatal errors. absl::Status: UNAVAILABLE: Failed to send RPC",
             "Additional GRPC error information from remote target coordination_service:",
             ":UNAVAILABLE:Stream removed (Socket closed)", "=== Source Location Trace: ===",
             "external/xla+/xla/pjrt/error_util.cc:64", ""]
    rank1 = [*frames, *agent, "    raise RuntimeError(phase)", "RuntimeError: gone", failure]
    output = "\n".join([*(f"[0] {line}" for line in rank0), *(f"[1] {line}" for line in rank1)])
    done = subprocess.CompletedProcess(["dew", "launch"], 1, stdout=output, stderr="")
    assert raised(done) == {"dew._coordination.PeerFailure": [failure], "RuntimeError": ["gone"]}


@pytest.mark.mesh(devices=2)
def test_a_rank_whose_leaf_cannot_be_read_reports_at_the_gather_preflight():
    """Rank 1 has lost one of its shards (deleted, as a failed or donated
    computation leaves it). The gather's preflight finds it on rank 1 before
    either rank enters a gather computation, and both ranks end there with
    rank 1's error rather than waiting in a collective rank 1 never joins."""
    program = ("import dew.training.runtime as runtime\n"
               "runtime.prepare_process()\n"
               "import jax, numpy as np\n"
               "from jax.sharding import NamedSharding, PartitionSpec\n"
               "from dew import distributed as coordination\n"
               "from dew.training import MeshSpec\n"
               "mesh = MeshSpec(fsdp=jax.device_count()).build()\n"
               "value = np.arange(4 * jax.device_count(), dtype=np.float32)\n"
               "tree = [jax.make_array_from_callback(value.shape, NamedSharding(mesh, PartitionSpec('fsdp')),"
               " lambda index: value[index]) for _ in range(2)]\n"
               "if jax.process_index() == 1:\n"
               "    tree[1].delete()\n"
               "coordination.collective_host(tree, phase='t')\n")
    done = launch("--processes-per-host", "2", "--", sys.executable, "-c", program, devices=1, timeout=300)
    # Rank 1 ends with its own error, rank 0 with its peer's: neither waits in the gather.
    assert {"RuntimeError", "dew._coordination.PeerFailure"} <= raised(done).keys(), done.stdout + done.stderr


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


def scheduled(tmp_path: Path, mesh: dict, processes: int, *flags: str, draws: range = range(1)
              ) -> tuple[dict, list[dict[str, np.ndarray]]]:
    """The record of a RolloutScheduler run over two devices, a step's rows a draw of `draws` (`draws`),
    and each draw's final parameters."""
    out = tmp_path / f"{len(list(tmp_path.iterdir()))}.json"
    done = launch("--processes-per-host", str(processes), "--", sys.executable, str(SCHEDULER),
                  "--out", str(out), "--mesh", json.dumps(mesh), "--draws", str(len(draws)),
                  "--first-draw", str(draws.start), *flags, devices=2 // processes,
                  timeout=600 + DRAW_SECONDS * len(draws))
    assert done.returncode == 0, done.stdout + done.stderr
    record = json.loads(out.read_text())
    with np.load(out.with_suffix(".npz")) as params:
        finals = [{} for _ in record["draws"]]
        for name in params.files:
            index, path = name.split("/", 1)
            finals[int(index)][path] = params[name]
    return record, finals


def every_row(draw: dict) -> dict[str, np.ndarray]:
    """Every row every process handed a draw's step, sorted: groups complete in any order."""
    stacked = {name: np.concatenate(value) for name, value in draw["rows"].items()}
    order = np.lexsort(stacked["input_ids"].T[::-1])
    return {name: value[order] for name, value in stacked.items()}


def handed(draw: dict, process: int) -> dict[str, np.ndarray]:
    """The rows `process` handed a draw's step."""
    return {name: np.asarray(rows[process]) for name, rows in draw["rows"].items()}


class Updated:
    """A RolloutScheduler launch's values by draw (`launches_as_exact`): its final parameters, and where
    `rows` reads a draw's rows (`every_row`, a process's `handed`) their proximal rescoring
    (`old_log_probs`), each in the dtype the run computed it in; and its first launch's record, the draws
    launched as check 1's stages read them (`Staged`)."""

    def __init__(self, tmp_path: Path, mesh: dict, processes: int, *flags: str,
                 rows: Callable[[dict], dict[str, np.ndarray]] | None = None):
        self._staged = Staged(lambda draws: scheduled(tmp_path, mesh, processes, *flags, draws=draws))
        self.record, self._rows = self._staged.first[0], rows

    def __getitem__(self, draw: int) -> dict[str, object]:
        (record, finals), at = self._staged.at(draw)
        values: dict[str, object] = {"params": finals[at]}
        if self._rows is not None:
            drawn = record["draws"][at]
            rescored = self._rows(drawn)["old_log_probs"]
            values["old_log_probs"] = rescored.astype(drawn["dtypes"]["old_log_probs"])
        return values
