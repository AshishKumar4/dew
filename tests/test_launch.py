"""`dew launch`: the pool it starts, the commands it writes, and how it stops.

Each test runs the launcher as its own process against small Python
programs on this machine, so what is checked is what a shell sees: the exit
code, the output, and which processes are left alive.
"""

import json
import os
import signal
import socket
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


# Each rank answers for its stacks as a Dew run's ranks do (`dew._faults.owned`), says so in a file, and
# waits; rank 1, once rank 0 has answered, requires `XLA_RENDEZVOUS_STALL_FD` when structured stalls are
# supported, prints decoy XLA `rendezvous.cc` prose first (proving local stderr text is ignored), and writes
# two distinct participant ordinals (`id=0`, `id=1`) for one rendezvous name (proving participant dedup).
STUCK_RANK = ("import json, os, pathlib, sys, time\n"
              "from dew import _faults\n"
              "from dew._cli.launch import _structured_stall_supported\n"
              "_faults.owned()\n"
              "rank, folder = os.environ['DEW_PROCESS_ID'], pathlib.Path(sys.argv[1])\n"
              "(folder / f'answered{rank}').write_text('')\n"
              "while rank == '1' and not (folder / 'answered0').exists():\n"
              "    time.sleep(0.1)\n"
              "if rank == '1':\n"
              "    if _structured_stall_supported():\n"
              "        raw_fd = os.environ.get('XLA_RENDEZVOUS_STALL_FD')\n"
              "        if raw_fd is None:\n"
              "            raise SystemExit('XLA_RENDEZVOUS_STALL_FD missing on post35+')\n"
              "        print('E1203 rendezvous.cc:117] [id=0] This thread has been waiting for `decoy prose` "
              "for 20 seconds and may be stuck.', file=sys.stderr, flush=True)\n"
              "        for participant_id in (0, 1):\n"
              "            payload = json.dumps({'id': participant_id, 'name': 'first call to collective "
              "operation', 'wait_seconds': 20, 'num_threads': 2, 'all_arrived': False}) + '\\n'\n"
              "            os.write(int(raw_fd), payload.encode('utf-8'))\n"
              "    else:\n"
              "        print('E1203 rendezvous.cc:117] [id=0] This thread has been waiting for '\n"
              "              '`first call to collective operation` for 20 seconds and may be stuck.',\n"
              "              file=sys.stderr, flush=True)\n"
              "time.sleep(600)\n")


def test_a_launch_whose_rank_may_be_stuck_writes_every_ranks_stacks(tmp_path):
    """XLA's warning that a device thread may be stuck, in any rank's output, has the launch write every
    rank's stacks into its own before XLA aborts the ranks (`StackWatch`): each rank's Python stacks, every
    thread's, which it writes on its signal (`faults.answers_stacks`), its main thread blocked as one in a
    collective is; and its native stacks, every OS thread's, read from outside it by the reader it started
    beside it, the one process it allows to trace it (2026-12-03: a two-node start's ranks waited 40 s at
    their first collective and were aborted, and nothing named the thread each device waited on)."""
    launch = launcher("--processes-per-host", "2", "--port", "1", "--",
                      sys.executable, "-c", STUCK_RANK, str(tmp_path))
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
    except TimeoutError:
        pytest.fail(f"both ranks' stacks had not arrived after 120 s: {[read(rank) for rank in (0, 1)]}; "
                    f"the launch printed {seen[-60:]}")
    finally:
        launch.send_signal(signal.SIGTERM)
        launch.wait(timeout=60)
    asks_emitted = [line for line in seen if "asking every rank for its stacks" in line]
    assert len(asks_emitted) == 1, asks_emitted


def test_a_line_holding_a_readers_pid_and_xlas_stuck_warning_asks_every_rank():
    """A rank's line holding both its stacks' reader's pid and XLA's warning that a device thread may be
    stuck, either first, as a print of the rank's split around the reader's line joins them (an unbuffered
    print writes its text and its newline apart): the watch reads both, and asks every rank's reader for its
    stacks (row 19359: the line was read as neither, and no rank was asked)."""
    import json
    import socket
    import threading

    from dew._cli.launch import Process, StackWatch, _watch_stalls
    from dew._pool import ANSWERS

    warning = ("E1203 rendezvous.cc:117] [id=0] This thread has been waiting for `first call to collective "
               "operation` for 20 seconds and may be stuck.")
    warning_peer = warning.replace("[id=0]", "[id=1]")

    def asks(*lines: tuple[int, str], expected: int = 2) -> list[tuple[int, int]]:
        # Each rank's reader the watch asks, by rank, once rank 0's reader said its pid and each rank said
        # its `lines`: waited on until the `expected` asks are made, or 30 s (1 s where none is).
        asked: list[tuple[int, int]] = []
        made = threading.Event()

        class Asked(StackWatch):
            def ask(self, process: Process, reader: int) -> None:
                asked.append((process.rank, reader))
                if len(asked) == expected:
                    made.set()

        watch = Asked([Process(rank, "localhost", (), {}, reach=lambda script, options: ())
                       for rank in (0, 1)])
        watch.line(0, f"{ANSWERS} 388 reader 390")
        for rank, text in lines:
            watch.line(rank, text)
        made.wait(timeout=30 if expected else 1)
        return sorted(asked)

    for joined in (f"{ANSWERS} 392 reader 394{warning}", f"{warning}{ANSWERS} 392 reader 394"):
        assert asks((1, joined)) == [(0, 390), (1, 394)], joined
    # An application's line saying the words is no stall of XLA's rendezvous, and asks no rank; each
    # rendezvous the pool stalls at asks every rank once across participant ids, a later one again
    # (row 19440).
    assert asks((1, "loader shard 3 is slow and may be stuck"), expected=0) == []
    later = warning.replace("first call to collective operation", "all-reduce.3")
    stalls = asks((1, f"{ANSWERS} 392 reader 394"), (1, warning), (0, warning_peer), (0, later), expected=4)
    assert stalls == [(0, 390), (0, 390), (1, 394), (1, 394)], stalls

    # Structured ranks ignore log prose and deduplicate by shared rendezvous name across participant ids
    # and across structured + remote-stderr transports.
    structured_asked: list[tuple[int, int]] = []
    structured_done = threading.Event()

    class StructuredAsked(StackWatch):
        def ask(self, process: Process, reader: int) -> None:
            structured_asked.append((process.rank, reader))
            if len(structured_asked) == 4:
                structured_done.set()

    structured = StructuredAsked(
        [Process(rank, "localhost", (), {}, reach=lambda script, options: ()) for rank in (0, 1)],
        structured_ranks=(1,),
    )
    structured.line(0, f"{ANSWERS} 388 reader 390")
    structured.line(1, f"{ANSWERS} 392 reader 394")
    structured.line(1, warning)
    assert not structured_asked
    read_sock, write_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    reader_thread = threading.Thread(target=_watch_stalls, args=(1, read_sock, structured), daemon=True)
    reader_thread.start()
    try:
        for event in (
            {"id": 0, "name": "first call to collective operation", "wait_seconds": 20, "num_threads": 2,
             "all_arrived": False},
            {"id": 1, "name": "first call to collective operation", "wait_seconds": 20, "num_threads": 2,
             "all_arrived": False},
            {"id": 0, "name": "all-reduce.3", "wait_seconds": 20, "num_threads": 2, "all_arrived": False},
        ):
            write_sock.sendall((json.dumps(event) + "\n").encode("utf-8"))
    finally:
        write_sock.close()
    reader_thread.join(timeout=30)
    # Remote rank 0 reporting the same rendezvous over stderr must not trigger a third dump.
    structured.line(0, warning_peer)
    assert structured_done.wait(timeout=30)
    assert sorted(structured_asked) == [(0, 390), (0, 390), (1, 394), (1, 394)]




def test_a_tpu_ranks_stacks_are_asked_for_over_its_workers_gcloud_ssh(tmp_path):
    """A rank on a TPU's worker is asked for its stacks as it was started, over gcloud's ssh to that worker
    of that TPU in its zone, its reader's ask its command: the last rank of two v5e-16 slices, the second's
    second worker (row 15600: asked over plain ssh to its name for the log, `pod-b worker 1`, which names no
    destination, its reader was never asked)."""
    tools, config = tmp_path / "bin", tmp_path / "config"
    tools.mkdir()
    config.mkdir()
    (config / "tpu.toml").write_text('accelerator_type = "v5e-16"\n')
    gcloud = tools / "gcloud"
    gcloud.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$ASKED"\n')
    gcloud.chmod(0o755)
    program = ("from dew._cli.launch import Launch, StackWatch\n"
               "processes = Launch(('python', 'train.py'), tpu=('pod-a', 'pod-b'), zone='us-central2-b',\n"
               "                   dry_run=True).tpu_pool()\n"
               "StackWatch(processes).ask(processes[-1], 4242)\n")
    env = {**ENV, "PATH": f"{tools}{os.pathsep}{ENV['PATH']}", "ASKED": str(tmp_path / "asked"),
           "DEW_CONFIG_DIR": str(config)}
    done = subprocess.run([sys.executable, "-c", program], cwd=REPO_ROOT, env=env, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    asked = (tmp_path / "asked").read_text().splitlines() if (tmp_path / "asked").exists() else []
    assert any(argument.endswith("pod-b") for argument in asked), (asked, done.stdout)
    assert {"--command=kill -USR1 4242", "--worker=1", "--zone=us-central2-b"} <= set(asked), asked


def test_a_gpu_pool_of_more_processes_than_gpus_is_refused_before_any_rank_starts(tmp_path):
    """Nine processes on a host whose CUDA_VISIBLE_DEVICES lists eight GPUs are refused before any rank
    starts, whether `dew launch` splits the host itself or a Slurm step of nine tasks on the node runs it in
    place: each rank would open every GPU, or one past them have none (row 15384). The same pool kept off
    GPUs (JAX_PLATFORMS=cpu), a rehearsal, starts all nine."""
    gpus = ",".join(str(index) for index in range(8))
    env = {name: value for name, value in ENV.items()
           if name not in ("JAX_PLATFORMS", "CUDA_VISIBLE_DEVICES")}
    marker = tmp_path / "ran"
    program = ("--", sys.executable, "-c", f"open({str(marker)!r}, 'a').write('x')")
    refused = launcher("--processes-per-host", "9", "--env", f"CUDA_VISIBLE_DEVICES={gpus}", *program,
                       env=env)
    said = output(refused, timeout=120)
    assert refused.returncode != 0, said
    slurm = {**env, "CUDA_VISIBLE_DEVICES": gpus, "SLURM_JOB_ID": "1", "SLURM_STEP_NODELIST": "node0",
             "SLURM_NTASKS": "9", "SLURM_PROCID": "0", "SLURM_LOCALID": "0", "SLURM_NODEID": "0",
             "SLURM_STEP_TASKS_PER_NODE": "9", "SLURM_GPUS_ON_NODE": "8"}
    placed = launcher(*program, env=slurm)
    said = output(placed, timeout=120)
    assert placed.returncode != 0, said
    assert not marker.exists()
    # Placed in the step, its rehearsal on the CPU is checked in the environment the program runs in (row
    # 16199: refused by the launcher's own GPUs).
    rehearsed = launcher("--env", "JAX_PLATFORMS=cpu", *program, env=slurm)
    said = output(rehearsed, timeout=120)
    assert rehearsed.returncode == 0 and marker.read_text() == "x", said
    rehearsal = launcher("--processes-per-host", "9", "--env", "JAX_PLATFORMS=cpu",
                         "--env", f"CUDA_VISIBLE_DEVICES={gpus}", *program, env=env)
    said = output(rehearsal, timeout=300)
    assert rehearsal.returncode == 0, said
    assert marker.read_text() == "x" * 10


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


def test_a_launch_on_rimes_gpu_platform_places_a_process_on_each_gpu(tmp_path):
    """On a host of four GPUs a pool asking Rime's PJRT plugin for them (`JAX_PLATFORMS=rime_cuda,cpu`) and a
    GPU a process (`--devices-per-process 1`) starts four processes, each shown its own GPU, as one on XLA's
    CUDA backend does: the launch reads every platform that runs on the GPUs (`_pool.GPU_PLATFORMS`), where it
    took Rime's for the CPU's and started one process shown every GPU."""
    started = launcher("--devices-per-process", "1", "--", sys.executable, "-c", PLACED,
                       env=listing_gpus(tmp_path, JAX_PLATFORMS="rime_cuda,cpu"))
    said = output(started, timeout=120)
    placed = [json.loads(line.partition("PLACED ")[2]) for line in said.splitlines() if "PLACED " in line]
    assert started.returncode == 0, said
    assert sorted((each["DEW_PROCESS_COUNT"], each["CUDA_VISIBLE_DEVICES"]) for each in placed) == [
        ("4", str(gpu)) for gpu in range(4)], said


def test_a_slurm_allocation_starts_one_task_a_node_with_the_nodes_cpus():
    """A Slurm allocation of four GPUs and 64 CPUs a node, which states no tasks per node, starts one task a
    node, which drives the node's GPUs, with every CPU the allocation gives each node, where srun would give
    it one (row 15334: it started a task per GPU)."""
    allocation = {**GPU_HOST, "SLURM_JOB_ID": "1", "SLURM_GPUS_PER_NODE": "4",
                  "SLURM_JOB_CPUS_PER_NODE": "64(x2)"}
    started = launcher("--dry-run", "--", sys.executable, "-c", "pass", env=allocation)
    said = output(started, timeout=120)
    assert started.returncode == 0 and "--ntasks-per-node=1 --cpus-per-task=64 " in said, said


def test_an_allocation_stating_one_task_a_node_starts_it_with_the_nodes_cpus():
    """A Slurm allocation that states one task a node itself (`--ntasks-per-node=1`, which srun takes as it
    is) starts its lone task with every CPU the allocation gives each node, as one the launcher counts does
    (row 15500: it kept srun's one CPU); a run that sizes its tasks' CPUs itself (`--env
    SLURM_CPUS_PER_TASK=8`) keeps its own, srun's flag never overriding it."""
    allocation = {**GPU_HOST, "SLURM_JOB_ID": "1", "SLURM_GPUS_PER_NODE": "4",
                  "SLURM_NTASKS_PER_NODE": "1", "SLURM_JOB_CPUS_PER_NODE": "64(x2)"}
    started = launcher("--dry-run", "--", sys.executable, "-c", "pass", env=allocation)
    said = output(started, timeout=120)
    assert started.returncode == 0, said
    assert " --cpus-per-task=64 " in said and "--ntasks-per-node" not in said, said
    sized = launcher("--dry-run", "--env", "SLURM_CPUS_PER_TASK=8", "--", sys.executable, "-c", "pass",
                     env=allocation)
    said = output(sized, timeout=120)
    assert sized.returncode == 0 and "--cpus-per-task" not in said, said


def test_a_slurm_step_of_one_task_a_node_runs_in_place_and_joins_with_every_gpu(tmp_path, monkeypatch):
    """A Slurm step of one task on each of two nodes of four GPUs runs its program in place, and the task
    joins its pool with all four of its node's GPUs (`prepare_process`), where JAX's own detection would give
    it the one at its SLURM_LOCALID; such a step was refused as leaving three GPUs idle (row 15334)."""
    from dew.clusters import Slurm
    from dew.training import runtime

    step = {"SLURM_JOB_ID": "1", "SLURM_STEP_NODELIST": "node[0-1]", "SLURM_NTASKS": "2", "SLURM_PROCID": "0",
            "SLURM_LOCALID": "0", "SLURM_NODEID": "0", "SLURM_STEP_TASKS_PER_NODE": "1(x2)",
            "SLURM_GPUS_ON_NODE": "4"}
    marker = tmp_path / "ran"
    placed = launcher("--", sys.executable, "-c", f"open({str(marker)!r}, 'a').write('x')",
                      env={**GPU_HOST, **step})
    said = output(placed, timeout=120)
    assert placed.returncode == 0 and marker.read_text() == "x", said
    for name in ("JAX_PLATFORMS", "JAX_LOCAL_DEVICE_IDS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {**step, "CUDA_VISIBLE_DEVICES": GPU_HOST["CUDA_VISIBLE_DEVICES"]}.items():
        monkeypatch.setenv(name, value)
    joining = runtime.joining_of(Slurm())
    assert (joining.local_device_ids, joining.detection) == ((0, 1, 2, 3), "slurm")


def test_a_slurm_allocation_kept_off_gpus_starts_its_tasks_with_srun():
    """A Slurm allocation's launch kept off GPUs (JAX_PLATFORMS=cpu) of four tasks a node starts them with
    srun, refusing no task count against GPUs it does not use (the review of row 15384: every count was
    refused)."""
    env = {**{name: value for name, value in ENV.items() if name != "JAX_PLATFORMS"}, "SLURM_JOB_ID": "1"}
    started = launcher("--dry-run", "--processes-per-host", "4", "--env", "JAX_PLATFORMS=cpu", "--",
                       sys.executable, "-c", "pass", env=env)
    said = output(started, timeout=120)
    assert started.returncode == 0 and "--ntasks-per-node=4" in said, said


def test_dew_and_its_launcher_import_where_the_platform_has_no_posix_only_signals():
    """`import dew` reads the signal a launched rank writes its stacks on (`dew._pool.STACKS_SIGNAL`), and the
    launcher the ones that stop its pool (`STOP_SIGNALS`): on Windows, whose `signal` has no SIGUSR2 nor
    SIGHUP, they import, the stacks' signal none and the pool stopped on SIGINT and SIGTERM alone, where the
    import raised AttributeError. A process standing in for Windows: its `signal` without them."""
    probe = ("import signal\n"
             "del signal.SIGUSR2, signal.SIGHUP\n"
             "from dew import _faults, _pool\n"
             "from dew._cli import launch\n"
             "assert _pool.STACKS_SIGNAL is None, _pool.STACKS_SIGNAL\n"
             "assert launch.STOP_SIGNALS == (signal.SIGINT, signal.SIGTERM), launch.STOP_SIGNALS\n"
             "_faults.answers_stacks()\n")
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=300,
                          env={**os.environ, "JAX_PLATFORMS": "cpu"})
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]


def test_a_local_pools_coordinator_port_is_held_until_its_coordinator_binds_it():
    """`dew launch` picks its local pool's coordinator port and holds it as long as it runs (`free_port`):
    another process's bind of that port, at any address, is refused meanwhile, and the coordinator's own bind
    beside the hold (gRPC's, with SO_REUSEPORT, on `[::]`) takes it (row 20350: the launcher released its
    pick, another process of the host bound it before rank 0 did, and rank 0 ended by SIGSEGV)."""
    from dew._cli.launch import free_port

    port = free_port("localhost")
    with socket.socket() as other, pytest.raises(OSError):
        other.bind(("0.0.0.0", port))
    with socket.socket(socket.AF_INET6) as coordinator:
        coordinator.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        coordinator.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        coordinator.bind(("::", port))
