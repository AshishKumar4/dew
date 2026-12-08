"""The multi-process paths across real hosts: an armada gang of ARMADA_WORLD containers.

tests/test_multiprocess.py runs its pools on one host, over a loopback coordinator and one
filesystem. Here every rank of a gang (`{"gang": N}`, one container each, reached as host `rank<r>`)
runs its share of each pool's processes, which join at rank0, so a pool's collectives, its
coordinator and its checkpoints cross separate machines and separate disks. Every rank runs this
module in the same order, so the n-th pool of a run is the same pool on every rank; ranks swap what
their processes reported over the gang (`exchange`), and each asserts on the whole pool. Outside a
gang the module is skipped: CI's multihost job runs it on a gang of four.
"""

import contextlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from itertools import count
from pathlib import Path

import pytest
import test_multiprocess as single
from process_support import output, pool_reports, relayed, spawn, terminate, worker_env

test_a_real_token_budget_agrees_across_processes_after_logging_ticks = (
    single.test_a_real_token_budget_agrees_across_processes_after_logging_ticks)
test_four_processes_build_the_same_mesh_as_two = single.test_four_processes_build_the_same_mesh_as_two
test_processes_read_disjoint_shards_that_cover_the_corpus = (
    single.test_processes_read_disjoint_shards_that_cover_the_corpus)
test_the_global_batch_is_the_union_of_the_process_slices = (
    single.test_the_global_batch_is_the_union_of_the_process_slices)
test_the_mesh_covers_every_process_in_the_pool = single.test_the_mesh_covers_every_process_in_the_pool
two_processes = single.two_processes

RANK, WORLD = int(os.environ.get("ARMADA_RANK", "0")), int(os.environ.get("ARMADA_WORLD", "1"))
MODELS = ("dense", "moe")
"""The models whose layouts cross hosts, each in a gang of CI's own (tools/armada/ci.py gangs)."""
if WORLD < 2:
    pytest.skip("runs across the containers of an armada gang", allow_module_level=True)

POOLS = count()
"""The pools this run has started: the n-th is the same pool on every rank, at the same ports."""
COORDINATOR, EXCHANGE, START = 20000, 21000, 22000
KILL_AFTER = 60
"""Seconds into a pool's run that one of its hosts dies: past the join, in compilation or training."""


ANSWER_SECONDS = 60
"""How long a rank waits on one connection for the whole of an exchange before it asks again: the relay
between containers holds a connection to a port nobody listens on yet open rather than refusing it."""


def exchange(sequence: int, mine: object, base: int = EXCHANGE) -> list:
    """What every rank gave for the `sequence`-th exchange, in rank order, at port `base` + `sequence`: each
    rank hands rank 0 its part, and rank 0 hands every rank the whole, which the rank acknowledges. A rank
    that hears nothing asks again on a new connection, so rank 0 answers every connection it holds once it
    holds every part, and goes on only once every rank acknowledged the whole, or none asked again for twice
    a rank's wait."""
    if RANK == 0:
        return _gathered(base + sequence, mine)
    deadline = time.monotonic() + 900
    while True:
        try:
            with socket.create_connection(("rank0", base + sequence), timeout=ANSWER_SECONDS) as conn:
                sent = json.dumps([RANK, mine]).encode()
                conn.sendall(len(sent).to_bytes(8, "big") + sent)
                whole = json.loads(_read(conn))
                conn.sendall(b"k")
                return whole
        except OSError:
            # Rank 0 has not opened this exchange yet (it may still be in the pool before it), or its answer
            # was lost.
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def _gathered(port: int, mine: object) -> list:
    """Rank 0's side of `exchange`, at `port`."""
    parts, acknowledged, asking = {0: mine}, {0}, []
    listener = (socket.create_server(("", port), family=socket.AF_INET6, dualstack_ipv6=True)
                if socket.has_dualstack_ipv6() else socket.create_server(("0.0.0.0", port)))
    with listener as server:
        server.settimeout(900)
        while len(acknowledged) < WORLD:
            try:
                conn = server.accept()[0]
            except TimeoutError:
                if len(parts) < WORLD:
                    raise
                break
            conn.settimeout(ANSWER_SECONDS)
            try:
                rank, part = json.loads(_read(conn))
            except (OSError, ValueError):
                conn.close()
                continue
            parts[rank] = part
            asking.append((rank, conn))
            if len(parts) < WORLD:
                continue
            whole = json.dumps([parts[rank] for rank in range(WORLD)]).encode()
            for _, conn in asking:
                with contextlib.suppress(OSError):
                    conn.sendall(len(whole).to_bytes(8, "big") + whole)
            for rank, conn in asking:
                with conn, contextlib.suppress(OSError):
                    if _exact(conn, 1) == b"k":
                        acknowledged.add(rank)
            asking = []
            server.settimeout(2 * ANSWER_SECONDS)
    return [parts[rank] for rank in range(WORLD)]


def _read(conn: socket.socket) -> bytes:
    size = int.from_bytes(_exact(conn, 8), "big")
    return _exact(conn, size)


def _exact(conn: socket.socket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = conn.recv(min(size - len(data), 1 << 20))
        if not chunk:
            raise ConnectionError("the exchange closed early")
        data += chunk
    return bytes(data)


def together(sequence: int) -> None:
    """Every rank at the `sequence`-th pool's start before any starts its processes. The ranks come to a test
    apart, by however far one's pytest runs behind another's (rank 0's started a pool 30 s after rank 1's,
    batch ad), and a pool's budget, its processes' timeout or its time to a host's death, counts from each
    rank's own start: a late rank 0, whose process holds the pool's coordinator, spent it for the others."""
    exchange(sequence, None, base=START)


def placed(processes: int) -> list[int]:
    """The pool's processes this rank runs: process p runs on rank p mod WORLD."""
    return [index for index in range(processes) if index % WORLD == RANK]


def gang_pool(mode, directory: Path, processes: int, *, timeout=600, start=spawn, **flags) -> list[dict]:
    """`run_pool` across the gang: this rank's share of the pool's processes, joined at rank0, and every
    process's report, swapped over the gang. A rank whose process fails says so in the swap, so every rank
    fails rather than waiting on a report that will not come."""
    sequence = next(POOLS)
    directory.mkdir(parents=True, exist_ok=True)
    coordinator = f"rank0:{COORDINATOR + sequence}"
    together(sequence)
    outs = {index: directory / f"process{index}.json" for index in placed(processes)}
    running = {index: start(mode, out, processes=processes, process_id=index, coordinator=coordinator,
                            **flags) for index, out in outs.items()}
    mine: dict = {}
    try:
        reports = pool_reports(list(running.values()), list(outs.values()), timeout)
        mine = {"reports": {str(index): report for index, report in zip(outs, reports, strict=True)}}
    except BaseException as failure:
        mine = {"failed": f"rank {RANK}: {failure}"}
        raise
    finally:
        terminate(list(running.values()))
        parts = exchange(sequence, mine)
    failed = [part["failed"] for part in parts if "failed" in part]
    if failed:
        pytest.fail("\n".join(failed))
    reports = {int(index): report for part in parts for index, report in part["reports"].items()}
    return [reports[index] for index in range(processes)]


# Every pool test of tests/test_multiprocess.py imported above runs its pools across the gang.
single.run_pool = gang_pool


@pytest.mark.distributed
def test_losing_one_host_ends_the_pool_on_the_others(tmp_path):
    """A host that dies while its pool trains (its process killed outright) ends the pool's process
    on the other host with an error, rather than leaving it waiting for ever on a peer that is gone.
    Every rank swaps what it saw, a failure on rank 0 or 1 included, so a rank that raised is the
    failure every rank reports, never a wait on an exchange that rank never reached."""
    sequence = next(POOLS)
    together(sequence)
    mine: object = None
    try:
        if RANK < 2:
            mine = lost_host(sequence, tmp_path)
    except BaseException as failure:
        mine = {"failed": f"rank {RANK}: {failure!r}"}
        raise
    finally:
        parts = exchange(sequence, mine)
    failed = [part["failed"] for part in parts if isinstance(part, dict)]
    if failed:
        pytest.fail("\n".join(failed))
    assert [part[0] for part in parts[:2]] == [True, True], "a process ended before rank 1's host died"
    assert parts[0][1] not in (0, None), (
        f"rank 0's process kept waiting {parts[0][2]:.0f} s after rank 1's host died")


def lost_host(sequence: int, tmp_path: Path) -> list:
    """Rank 0's or 1's half of the loss: its process of the pool, rank 1's killed `KILL_AFTER` seconds
    in. Whether it still ran then, how rank 0's ended (None if it outlived ten minutes), and how long
    rank 0's took to end after the kill."""
    process = spawn("tracked", tmp_path / f"process{RANK}.json", processes=2, process_id=RANK,
                    coordinator=f"rank0:{COORDINATOR + sequence}", fsdp_size=2, steps=1_000_000)
    time.sleep(KILL_AFTER)
    alive = process.poll() is None
    killed = time.monotonic()
    if RANK == 1:
        terminate([process])
    outcome = None
    if RANK == 0:
        try:
            output(process, 600)
            outcome = process.returncode
        except subprocess.TimeoutExpired:
            terminate([process])
    return [alive, outcome, time.monotonic() - killed]


def gang_run(command: list[str], *, devices: int, timeout: float = 1800) -> str:
    """`command` as this rank's process of a pool of one process per rank, joined at rank0 as `dew launch`
    leaves a pool (DEW_PROCESS_COUNT, DEW_PROCESS_ID, JAX_COORDINATOR_ADDRESS) on `devices` CPU devices each:
    its output, once it exited 0, relayed to the rank's log as it comes (`relayed`)."""
    sequence = next(POOLS)
    marks = Path(os.environ.get("TMPDIR", "/tmp")) / f"dew-phase-marks-{os.getpid()}-{sequence}"
    marks.unlink(missing_ok=True)
    env = {**worker_env(devices), "DEW_PROCESS_COUNT": str(WORLD), "DEW_PROCESS_ID": str(RANK),
           "JAX_COORDINATOR_ADDRESS": f"rank0:{COORDINATOR + sequence}", "DEW_PHASE_MARKS": str(marks)}
    together(sequence)
    ran = relayed(command, env, timeout=timeout)
    exits = exchange(sequence, ran.returncode)
    # Where a phase failed, this rank's process's phase marks (tools/layout_parity.py's `mark`), each rank's
    # log holding its own: which process lagged, and at which program.
    held = marks.read_text().splitlines()[-40:] if marks.exists() else []
    marks.unlink(missing_ok=True)
    assert exits == [0] * WORLD, f"rank exits {exits}\nrank {RANK}'s phase marks:\n" + "\n".join(held) + (
        f"\n{ran.output[-12000:]}")
    return ran.output

@pytest.mark.distributed
@pytest.mark.parametrize("model", MODELS)
def test_layouts_across_hosts_split_only_data_and_fsdp_and_run_as_one_device_does(model):
    """The parity tool's dense decoder or mixture of experts over one device on each of four hosts:
    the data, fsdp and replica layouts, whose sums cross the relay between containers, each take their
    first step there, its sample one device's and every value finite where one device's is (the tool's
    `--seeds 0`), and an axis inside a model replica (tensor, stage) is refused across hosts, since each
    container is its own slice and only fsdp may cross slices. Their accuracy over many draws is judged
    on a pool of four processes of one host (test_multiprocess.py,
    `test_the_layouts_a_gang_crosses_hosts_with_match_one_device_across_four_processes`), where a draw
    takes a fraction of its time here. One model a test, so CI's gangs run them side by side."""
    if WORLD != 4:
        pytest.skip("one device on each of four hosts")
    output = gang_run([sys.executable, "tools/layout_parity.py", "--models", model,
                       "--seeds", "0", "--layouts", "data4", "fsdp4", "replicas4",
                       "replicas2_fsdp2", "tensor4", "stage4"], devices=1)
    if RANK == 0:
        summary = next(line for line in output.splitlines() if re.fullmatch(r"\w+ \d+(, \w+ \d+)*", line))
        counts = {status: int(count) for status, count in re.findall(r"(\w+) (\d+)", summary)}
        refusals = re.findall(r"^refused (\S+): (.*)$", output, re.M)
        assert counts == {"works": 4, "refused": 2}, output[-4000:]
        assert sorted(name for name, _ in refusals) == [f"{model}/stage4", f"{model}/tensor4"]
        assert all("granules" in reason for _, reason in refusals), refusals
