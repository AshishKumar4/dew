"""`dew launch`: the pool it starts, the commands it writes, and how it stops.

Each test runs the launcher as its own process against small Python
programs on this machine, so what is checked is what a shell sees: the exit
code, the output, and which processes are left alive.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from lane_environment import outside_any_cluster
from process_support import drained, output, owned

REPO_ROOT = Path(__file__).resolve().parents[1]
# The launches below stand in for Slurm, Open MPI or a plain host with
# variables of their own, on a machine in no cluster of its own.
ENV = {**outside_any_cluster(os.environ), "PYTHONPATH": str(REPO_ROOT / "src")}

def launcher(*arguments: str, env: dict[str, str] = ENV) -> subprocess.Popen[str]:
    """`dew launch` as a group the test holds (`process_support.owned`), so a test killed while a launch
    runs takes the launch with it."""
    return owned([sys.executable, "-m", "dew._cli.main", "launch", *arguments], env)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def started_ranks(tmp_path: Path, count: int, seconds: float = 60) -> list[int]:
    """The pids the ranks wrote, once all `count` have written one."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        pids = [path.read_text() for path in tmp_path.glob("rank*")]
        if len(pids) == count and all(pids):
            return [int(pid) for pid in pids]
        time.sleep(0.1)
    raise AssertionError(f"{count} ranks did not start")


# Each rank records its pid and then waits the way one blocked in a
# collective does.
WAITING_RANK = ("import os, pathlib, sys, time\n"
                "pathlib.Path(sys.argv[1], 'rank' + os.environ['DEW_PROCESS_ID'])"
                ".write_text(str(os.getpid()))\n"
                "time.sleep(600)\n")


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_a_signalled_launch_stops_its_pool_and_reports_the_signal(tmp_path, signum):
    """A scheduler's SIGTERM, a closed terminal's SIGHUP and a Ctrl-C all
    stop every rank, which sit in sessions of their own that no terminal
    signal reaches, and the launch exits 128 plus the signal."""
    launch = launcher("--processes-per-host", "2", "--port", "1", "--",
                      sys.executable, "-c", WAITING_RANK, str(tmp_path))
    ranks = started_ranks(tmp_path, 2)
    launch.send_signal(signum)
    assert launch.wait(timeout=60) == 128 + signum
    deadline = time.monotonic() + 10
    while any(alive(pid) for pid in ranks) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not any(alive(pid) for pid in ranks)


def test_a_ranks_lines_reach_the_launch_while_the_rank_runs():
    """A Python rank's print arrives while the rank runs on. Its stdout is
    the launcher's pipe, which Python fills in blocks, so without unbuffered
    output a run's step lines would reach the log only when the run ends.
    The launch runs without PYTHONUNBUFFERED, as from a plain shell."""
    program = "import time\nprint('ready')\ntime.sleep(600)\n"
    shell = {name: value for name, value in ENV.items() if name != "PYTHONUNBUFFERED"}
    launch = launcher("--port", "1", "--", sys.executable, "-c", program, env=shell)
    seen = []
    deadline = time.monotonic() + 30
    try:
        while "[0] ready" not in seen:
            left = max(0.0, deadline - time.monotonic())
            seen.append(drained(launch).line(len(seen), timeout=left).rstrip())
    except TimeoutError:
        pytest.fail(f"the rank's line had not arrived after 30 s; the launch printed {seen}")
    finally:
        launch.send_signal(signal.SIGTERM)
        launch.wait(timeout=60)


# Each rank answers for its stacks as a Dew run's ranks do (`dew._faults.owned`), its stall records' channel
# its launcher's (`dew._faults.reports_stalls`), says so in a file, and waits; rank 1, once rank 0 has
# answered, prints XLA's stuck warning's words (no line of its output asks) and writes two participant
# ordinals (`id=0`, `id=1`) of one rendezvous on its stall channel (one ask a rendezvous).
STUCK_RANK = ("import json, os, pathlib, sys, time\n"
              "from dew import _faults\n"
              "_faults.owned()\n"
              "rank, folder = os.environ['DEW_PROCESS_ID'], pathlib.Path(sys.argv[1])\n"
              "(folder / f'answered{rank}').write_text('')\n"
              "while rank == '1' and not (folder / 'answered0').exists():\n"
              "    time.sleep(0.1)\n"
              "if rank == '1':\n"
              "    print('E1203 rendezvous.cc:117] [id=0] This thread has been waiting for `decoy prose` "
              "for 20 seconds and may be stuck.', file=sys.stderr, flush=True)\n"
              "    for participant_id in (0, 1):\n"
              "        payload = json.dumps({'id': participant_id, 'name': 'first call to collective "
              "operation', 'wait_seconds': 20, 'num_threads': 2, 'all_arrived': False}) + '\\n'\n"
              "        os.write(int(os.environ['XLA_RENDEZVOUS_STALL_FD']), payload.encode('utf-8'))\n"
              "time.sleep(600)\n")

SSH = '''import os, pty, socket, subprocess, sys, threading
# ssh as `dew launch` runs it, to a host that is this machine: its -R forward of a unix socket made here,
# and its command run by sh, in a terminal of its own where -tt asks for one.
args, forward, terminal = sys.argv[1:], None, False
while args[0].startswith("-"):
    option = args.pop(0)
    if option == "-tt":
        terminal = True
    elif option == "-R":
        forward = args.pop(0).split(":", 1)
    elif option == "-o":
        args.pop(0)
script = " ".join(args[1:])
if forward is not None:
    there, here = forward
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(there)
    listener.listen(1)

    def carried():
        taken, _ = listener.accept()
        onward = socket.socket(socket.AF_UNIX)
        onward.connect(here)
        while data := taken.recv(65536):
            onward.sendall(data)

    threading.Thread(target=carried, daemon=True).start()
if terminal:
    sys.exit(os.waitstatus_to_exitcode(pty.spawn(["sh", "-c", script])))
sys.exit(subprocess.call(["sh", "-c", script]))
'''
"""A stand-in for ssh to another host (`Launch.remote_argv`, `_over_ssh`): its remote forward of a rank's
stall channel (`_forwarding`), its terminal (-tt) and its command, all on this machine."""


@pytest.mark.parametrize("over", ["here", "ssh"])
def test_a_launch_whose_rank_may_be_stuck_writes_every_ranks_stacks(tmp_path, over):
    """A rank's runtime saying on its stall channel that a device thread may be stuck, a rank of this
    machine's or one over ssh (its channel forwarded by its ssh, `_forwarding`), has the launch write every
    rank's stacks into its own before XLA aborts the ranks (`StackWatch`): each rank's Python stacks, every
    thread's, which it writes on its signal (`faults.answers_stacks`), its main thread blocked as one in a
    collective is; and its native stacks, every OS thread's, read from outside it by the reader it started
    beside it, the one process it allows to trace it (2026-12-03: a two-node start's ranks waited 40 s at
    their first collective and were aborted, and nothing named the thread each device waited on). Once a
    rendezvous, whatever its participants, and never for the words of XLA's warning in a rank's output: a
    remote rank's stalls were read off its output alone (row 20757)."""
    env, hosts = ENV, ()
    if over == "ssh":
        tools = tmp_path / "bin"
        tools.mkdir()
        (tools / "ssh").write_text(f"#!{sys.executable}\n{SSH}")
        (tools / "ssh").chmod(0o755)
        env = {**ENV, "PATH": f"{tools}{os.pathsep}{ENV['PATH']}"}
        hosts = ("--hosts", "node1", "--env", "JAX_PLATFORMS=cpu")
    launch = launcher(*hosts, "--processes-per-host", "2", "--port", "1", "--",
                      sys.executable, "-c", STUCK_RANK, str(tmp_path), env=env)
    seen: list[str] = []
    deadline = time.monotonic() + 120

    def read(rank: int) -> tuple[bool, bool]:
        lines = [line for line in seen if line.startswith(f"[{rank}] ")]
        python = any("(most recent call first)" in line for line in lines)
        native = any(line.startswith(f"[{rank}] native stacks of pid") for line in lines)
        dumped = [line for line in lines if line.startswith(f"[{rank}] | ")]
        return python, native and any("<module>" in line for line in dumped)

    try:
        while not all(all(read(rank)) for rank in (0, 1)):
            left = max(0.0, deadline - time.monotonic())
            seen.append(drained(launch).line(len(seen), timeout=left).rstrip())
    except (TimeoutError, EOFError) as ended:
        pytest.fail(f"both ranks' stacks had not arrived ({ended}): {[read(rank) for rank in (0, 1)]}; "
                    f"the launch printed {seen[-60:]}")
    finally:
        launch.send_signal(signal.SIGTERM)
        launch.wait(timeout=60)
    asks_emitted = [line for line in seen if "asking every rank for its stacks" in line]
    assert len(asks_emitted) == 1, asks_emitted


def test_a_slurm_step_of_a_task_a_gpu_each_bound_to_its_own_runs_in_place(tmp_path):
    """A Slurm step of four tasks on a node of four GPUs, each task bound to its own (its
    CUDA_VISIBLE_DEVICES one GPU), runs its program in place: the node's tasks are held to its allocation
    (SLURM_GPUS_ON_NODE), not to the one GPU a task sees (the review of row 15384: every such step was
    refused)."""
    marker = tmp_path / "ran"
    env = {name: value for name, value in ENV.items() if name != "JAX_PLATFORMS"}
    step = {**env, "CUDA_VISIBLE_DEVICES": "0", "SLURM_JOB_ID": "1", "SLURM_STEP_NODELIST": "node0",
            "SLURM_NTASKS": "4", "SLURM_PROCID": "0", "SLURM_LOCALID": "0", "SLURM_NODEID": "0",
            "SLURM_STEP_TASKS_PER_NODE": "4", "SLURM_GPUS_ON_NODE": "4"}
    placed = launcher("--", sys.executable, "-c", f"open({str(marker)!r}, 'a').write('x')", env=step)
    said = output(placed, timeout=120)
    assert placed.returncode == 0 and marker.read_text() == "x", said


GPU_HOST = {**{name: value for name, value in ENV.items() if name != "JAX_PLATFORMS"},
            "CUDA_VISIBLE_DEVICES": "0,1,2,3"}
"""A machine of four GPUs, as a launch reads it: CUDA_VISIBLE_DEVICES lists them, and nothing keeps the pool
off them."""

PLACED = ("import json, os; print('PLACED', json.dumps({name: os.environ.get(name) for name in ("
          "'DEW_PROCESS_COUNT', 'CUDA_VISIBLE_DEVICES', 'JAX_LOCAL_DEVICE_IDS')}))")
"""A rank that reports the placement its launcher gave it, without opening any GPU."""


def listing_gpus(tmp_path: Path, **env: str) -> dict[str, str]:
    """`GPU_HOST` with `env` over it and an `nvidia-smi` on its PATH whose `-L` lists four H100s."""
    listing = "".join(f"GPU {index}: NVIDIA H100 (UUID: GPU-{index:08d}-0000-0000-0000-{index:012d})\\n"
                      for index in range(4))
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "nvidia-smi").write_text(f"#!/bin/sh\nprintf '{listing}'\n")
    (tools / "nvidia-smi").chmod(0o755)
    return {**GPU_HOST, **env, "PATH": os.pathsep.join((str(tools), GPU_HOST.get("PATH", os.defpath)))}


def test_a_launch_on_a_gpu_host_starts_one_process_that_drives_every_gpu(tmp_path):
    """On a host of four GPUs, which `nvidia-smi -L` lists, `dew launch` with no split named starts one
    process, which sees all four and is pinned to none of them, as JAX's multi-controller runs are (row 15334:
    it started one a GPU, each shown its own)."""
    started = launcher("--", sys.executable, "-c", PLACED, env=listing_gpus(tmp_path))
    said = output(started, timeout=120)
    placed = [line.partition("PLACED ")[2] for line in said.splitlines() if "PLACED " in line]
    assert started.returncode == 0 and placed == [
        '{"DEW_PROCESS_COUNT": "1", "CUDA_VISIBLE_DEVICES": "0,1,2,3", "JAX_LOCAL_DEVICE_IDS": null}'], said


@pytest.mark.parametrize("split, started", [((), 0), (("--devices-per-process", "1"), 0), (None, 1)])
def test_gpus_nothing_can_count_are_split_only_as_the_launch_states(tmp_path, split, started):
    """On a GPU host reached over ssh, where `nvidia-smi` does not answer, a launch of one process starts,
    and one of several with the GPUs each takes; several with no split stated are refused, as each would open
    every GPU."""
    (tmp_path / "ssh").write_text("#!/bin/sh\nexit 127\n")
    (tmp_path / "ssh").chmod(0o755)
    uncounted = {name: value for name, value in GPU_HOST.items() if name != "CUDA_VISIBLE_DEVICES"}
    processes = () if split == () else ("--processes-per-host", "2", *(split or ()))
    launch = launcher("--dry-run", "--hosts", "uncounted", "--port", "1", *processes, "--", "program",
                      env={**uncounted, "PATH": os.pathsep.join((str(tmp_path), os.defpath))})
    said = output(launch, timeout=120)
    assert launch.returncode == started and ("pool: " in said) == (started == 0), said


def test_a_slurm_allocation_starts_one_task_a_node_with_the_nodes_cpus():
    """A Slurm allocation of four GPUs and 64 CPUs a node, which states no tasks per node, starts one task a
    node, which drives the node's GPUs, with every CPU the allocation gives each node, where srun would give
    it one (row 15334: it started a task per GPU)."""
    allocation = {**GPU_HOST, "SLURM_JOB_ID": "1", "SLURM_GPUS_PER_NODE": "4",
                  "SLURM_JOB_CPUS_PER_NODE": "64(x2)"}
    started = launcher("--dry-run", "--", sys.executable, "-c", "pass", env=allocation)
    said = output(started, timeout=120)
    assert started.returncode == 0 and "--ntasks-per-node=1 --cpus-per-task=64 " in said, said
