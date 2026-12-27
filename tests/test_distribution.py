"""Compare real process pools started by `dew launch` with one process over the same devices."""

import functools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from lane_environment import outside_any_cluster
from process_support import device_flags, raised
from reference_error import as_given, assert_as_exact

from dew._cli.launch import FAILURE_GRACE, coordinator_port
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
from dew.nn.kernels import report, compiling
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
    return dict(zip(names, compiling.compiled_at_once(programs)))

def files(directory):
    return {path.name for path in directory.iterdir() if path.is_file()}

if mode == 'warm':
    cache = base / 'shared'
    _cache.enable_compilation_cache(str(cache))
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
        _cache.enable_compilation_cache(str(base / f'own{rank}'))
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
point (`compiling.compiled_at_once`) on each process of a pool: warmed into one cache (`warm`, every process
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
    their programs in one order (`compiling._pool_order`): in orders of their own each would wait on a program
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


ONE_SLURM_TASK = {"SLURM_JOB_ID": "4242", "SLURM_NTASKS": "1", "SLURM_PROCID": "0",
                  "SLURM_LOCALID": "0", "SLURM_STEP_NODELIST": "dew-no-such-host",
                  "SLURM_STEP_NUM_NODES": "1"}
"""What srun sets for a step of one task, on a node no container resolves."""


@pytest.mark.mesh(devices=0)
@pytest.mark.parametrize("mpirun", [False, True], ids=["alone", "mpirun"])
def test_one_slurm_task_joins_no_pool_unless_an_mpirun_inside_it_forms_one(mpirun):
    """srun with one task sets SLURM_JOB_ID, and JAX's Slurm detection then starts a one-process pool whose
    coordinator is the node's name. A container on the node need not resolve that name (the box's did not):
    the process waited 300 s to register and aborted. One task is no pool, so the process starts on its own.
    mpirun started inside it sets Open MPI's rank variables beside Slurm's, which JAX's detection reads first:
    the one-task rule leaves the process to the pool mpirun started, here of one rank."""
    started = {"OMPI_MCA_orte_hnp_uri": "1531576320.0;tcp://127.0.0.1:34911", "OMPI_COMM_WORLD_SIZE": "1",
               "OMPI_COMM_WORLD_RANK": "0", "OMPI_COMM_WORLD_LOCAL_RANK": "0",
               "JAX_COORDINATOR_PORT": str(coordinator_port())} if mpirun else {}
    env = {**outside_any_cluster(os.environ), **ONE_SLURM_TASK, "PYTHONPATH": str(REPO_ROOT / "src"),
           "JAX_PLATFORMS": "cpu", **started}
    done = subprocess.run([sys.executable, "-c", JOINED], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert joined(done.stdout) == {"initialized": mpirun, "processes": 1, "rank": 0}, done.stdout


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


@pytest.mark.mesh(devices=3)
def test_a_rank_whose_leaf_cannot_be_read_reports_at_the_gather_preflight():
    """Rank 2 has lost one of its shards (deleted, as a failed or donated
    computation leaves it). The gather's preflight finds it on rank 2 before
    any rank enters a gather computation, and every rank ends there with
    rank 2's error rather than waiting in a collective rank 2 never joins.
    Rank 2 reports its error a second late, its program's own excepthook
    first (an error tracker's upload, say), in a pool running no preemption
    service, so a launcher's SIGTERM ends a rank: no rank leaves before it
    has reported, neither process 0, whose exit ends the coordination
    service and with it, by its coordination agent, rank 2, nor rank 1,
    whose exit has the launcher stop the others."""
    program = ("import jax\n"
               "jax.config.update('jax_enable_preemption_service', False)\n"
               "import dew.training.runtime as runtime\n"
               "runtime.prepare_process()\n"
               "import sys, time, numpy as np\n"
               "from jax.sharding import NamedSharding, PartitionSpec\n"
               "from dew import distributed as coordination\n"
               "from dew.training import MeshSpec\n"
               "mesh = MeshSpec(fsdp=jax.device_count()).build()\n"
               "value = np.arange(4 * jax.device_count(), dtype=np.float32)\n"
               "tree = [jax.make_array_from_callback(value.shape, NamedSharding(mesh, PartitionSpec('fsdp')),"
               " lambda index: value[index]) for _ in range(2)]\n"
               "if jax.process_index() == 2:\n"
               "    tree[1].delete()\n"
               "    pool_hook = sys.excepthook\n"
               "    sys.excepthook = lambda *error: (time.sleep(1), pool_hook(*error))\n"
               "coordination.collective_host(tree, phase='t')\n")
    done = launch("--processes-per-host", "3", "--", sys.executable, "-c", program, devices=1, timeout=300)
    # Rank 2 ends with its own error, ranks 0 and 1 each with its peer's: none waits in the gather. Read by
    # rank, as the launcher prints again the last lines of the rank that ended first.
    closing = dict(re.findall(r"^\[(\d+)\] (RuntimeError|dew\._coordination\.PeerFailure): ",
                              done.stdout + done.stderr, re.MULTILINE))
    assert closing == {"0": "dew._coordination.PeerFailure", "1": "dew._coordination.PeerFailure",
                       "2": "RuntimeError"}, done.stdout + done.stderr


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


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("sequence", [1, 2])
def test_a_batch_splits_its_tokens_only_over_a_sequence_axis_of_more_than_one_device(sequence):
    """Token rows placed on a mesh whose every axis is Explicit (`batch_shardings`): over a sequence axis of
    two devices its tokens split there, and over one of one device only its rows split, as `logical_spec`
    drops an axis that splits nothing (row 17460: every token leaf was typed split over the one-device
    axis, which attention's and a probe's products then named twice); a row's counts the trainer holds
    beside them (`dew.batch.ROW_COUNTS`) split over their rows alone either way."""
    import jax

    from dew.batch import EXAMPLES_CONSUMED, TOKENS
    from dew.distributed.batches import shard_batch
    from dew.mesh import MESH_AXES
    from dew.training import MeshSpec
    from dew.training.model_flops import batch_consumed, batch_tokens

    mesh = MeshSpec(sequence=sequence, explicit=MESH_AXES).build(jax.devices()[:4])
    # Each row's real tokens as the trainer counts them, two words a row (`dew.state.Count`).
    counts = np.asarray([[3, 0], [5, 0], [7, 0], [9, 0]], np.uint32)
    examples = np.asarray([[2**31, 0], [2**31, 0], [3, 1], [1, 0]], np.uint32)
    placed = shard_batch(mesh, {"text": np.zeros((4, 8), np.int32), TOKENS: counts,
                                EXAMPLES_CONSUMED: examples})

    def split(leaf) -> set[str]:
        return {axis for entry in leaf.sharding.spec if entry is not None
                for axis in (entry if isinstance(entry, tuple) else (entry,))}

    assert ("sequence" in split(placed["text"])) == (sequence > 1), placed["text"].sharding.spec
    # A row's token count, two words, splits over its rows alone, and the step sums it (row 17460: a
    # two-device sequence axis split it, and the step's sum of its words was refused).
    assert "sequence" not in split(placed[TOKENS]), placed[TOKENS].sharding.spec
    assert "sequence" not in split(placed[EXAMPLES_CONSUMED])
    with jax.set_mesh(mesh):
        assert np.asarray(jax.jit(batch_tokens)(placed)).tolist() == [24, 0]
        assert np.asarray(jax.jit(batch_consumed)(placed)).tolist() == [4, 2]
