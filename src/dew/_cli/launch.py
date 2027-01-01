"""dew launch: start one program as a jax.distributed process pool.

Every process of a pool runs the same program and joins through
`dew.training.runtime.prepare_process`, which calls
`jax.distributed.initialize`. That call finds the coordinator, the process
count and its own rank in the environment. A Slurm step, an Open MPI rank, a
Cloud TPU VM and a Kubernetes job leave those where jax's own cluster
detection reads them, and this command then only runs the program. A plain
set of machines leaves nothing, and this command fills the gap: it starts the
processes over ssh, or directly for the machine it runs on, with the three
values in the variables `dew._pool` names. A Cloud TPU named with `--tpu` is
reached through gcloud, one process per worker, and jax reads its metadata.

The launcher imports jax only to ask its cluster detection, and only when no
target is named.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import ipaddress
import json
import os
import re
import secrets
import selectors
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, TextIO

import tyro

from dew import _cgroups as cgroups
from dew._cleanup import exit_code, groups_ended, signal_group, start, stop
from dew._cli import tpu_setup
from dew._cli.gcloud import Tpu, emit
from dew._cli.tpu import reach
from dew._pool import (
    ANSWERS,
    PREEMPTED_EXIT,
    STALLS,
    GpuListing,
    answered,
    listed_gpus,
    local_gpu_count,
    refuse_idle_gpus,
    runs_on_gpu,
    slurm_node_cpus,
    slurm_node_gpus,
    slurm_tasks_here,
    verified_visible,
    visible_list,
)
from dew.clusters import SCHEDULERS, Launched, Scheduler, detected_environment

VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
"""What an `--env` name may be: it lands unquoted in the remote shell line."""
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
POLL_SECONDS = 0.2
TAIL_LINES = 20
FAILURE_GRACE = 10.0
"""Seconds the other ranks of a pool whose rank failed get between SIGTERM and
SIGKILL. They wait in a collective for the failed rank, so none reaches a
preemption checkpoint, and it is the SIGKILL that stops a JAX rank."""
PREEMPTION_GRACE = 300.0
"""Seconds the ranks of a pool the launcher was signalled to stop get between
SIGTERM and SIGKILL: time for `Trainer.fit` to reach the step every rank
agrees on and write its checkpoint and data position. A scheduler's own
grace, often shorter, still ends the pool, and a second signal stops it at
once."""
STOP_SIGNALS = signal.SIGINT, signal.SIGTERM, signal.SIGHUP
"""Lines of a failed rank's output printed again once the pool has stopped."""
MEGASCALE_PORT = "8081"
"""The port slices of a multislice run meet on, the one Ray's TPU support uses."""

Positional = tyro.conf.Positional
Names = Annotated[tuple[str, ...], tyro.conf.arg(metavar="NAME")]
Variables = Annotated[tuple[str, ...], tyro.conf.arg(metavar="NAME=VALUE"), tyro.conf.UseAppendAction]
Address = Annotated[str | None, tyro.conf.arg(metavar="HOST")]
Directory = Annotated[str | None, tyro.conf.arg(metavar="DIR")]
File = Annotated[Path | None, tyro.conf.arg(metavar="FILE")]
Zone = Annotated[str | None, tyro.conf.arg(metavar="ZONE")]
Count = Annotated[int | None, tyro.conf.arg(metavar="N")]


@dataclasses.dataclass(frozen=True)
class Process:
    """One member of the pool: where it runs, named for its log (`host`), the argv that starts it, and how a
    command reaches it (`reach`), which both its start and the launcher's ask of its stacks take."""

    rank: int
    host: str
    argv: tuple[str, ...]
    env: dict[str, str]
    devices: str = ""
    """The GPUs it takes, as its CUDA_VISIBLE_DEVICES lists them; empty where it takes every local device."""
    reach: Callable[[str, tuple[str, ...]], tuple[str, ...]] = dataclasses.field(compare=False, kw_only=True)
    """The argv that runs a shell command where it runs, with ssh's own options (`-tt`, a rank's terminal):
    this machine's shell (`_shell`), a host's ssh (`_over_ssh`) or a TPU worker's gcloud ssh
    (`_over_gcloud`), never by its name for the log, which names no destination (row 15600: a TPU rank's,
    asked over plain ssh, was never asked for its stacks)."""
    stall: str = dataclasses.field(kw_only=True)
    """The socket on this machine the launcher reads the rank's stall records on (`_watch_stalls`), which
    the rank's `STALLS` names, or on another host the one its ssh forwards here (`_forwarding`)."""

    @property
    def local(self) -> bool:
        return self.host in LOCAL_HOSTS


def _shell(script: str, options: tuple[str, ...]) -> tuple[str, ...]:
    """The argv that runs the shell command `script` on this machine, which takes no ssh `options`."""
    return ("sh", "-c", script)


def _over_ssh(host: str, script: str, options: tuple[str, ...]) -> tuple[str, ...]:
    """The argv that runs the shell command `script` on `host` over ssh, with ssh's own `options`."""
    return ("ssh", *options, "-o", "BatchMode=yes", host, script)


def _over_gcloud(tpu: Tpu, worker: int, script: str, options: tuple[str, ...]) -> tuple[str, ...]:
    """The argv that runs the shell command `script` on worker `worker` of `tpu` over gcloud's ssh, with
    ssh's own `options`."""
    return tuple(tpu.ssh_argv(str(worker), script, options))


def _forwarding(there: str, here: str) -> tuple[str, ...]:
    """ssh's options that forward the socket `there` on its host to `here` on this machine: the rank's stall
    channel (`Process.stall`), apart from its terminal's output, its name the launch's own (`_stalls`), so
    no earlier socket holds it. A host that forwards none ends the rank's ssh before it starts
    (`ExitOnForwardFailure`)."""
    return ("-R", f"{there}:{here}", "-o", "ExitOnForwardFailure=yes")


def _stalls(token: str, rank: int) -> tuple[str, str]:
    """Where a rank's stall records land (`Process.stall`), by the launch's `token` and the rank, and the
    socket a rank on another host connects to there, which its ssh forwards here: both in /tmp, whatever
    TMPDIR names, as a socket's path holds at most 107 bytes."""
    return f"/tmp/dew-stall-{token}-{rank}.sock", f"/tmp/dew-rank-{token}-{rank}.sock"


def _reached(host: str) -> Callable[[str, tuple[str, ...]], tuple[str, ...]]:
    """How a command reaches `host` (`Process.reach`): this machine's shell for this machine, else ssh."""
    return _shell if host in LOCAL_HOSTS else functools.partial(_over_ssh, host)


@dataclasses.dataclass(frozen=True)
class Launch:
    """Run a program on every accelerator of a cluster, as one jax.distributed pool.

    dew launch -- python train.py

    dew launch --hosts node0,node1 -- /opt/dew/.venv/bin/python train.py

    dew launch --tpu my-v5e-16 --cwd dew -- python recipes/lm/train.py

    Without --hosts, --hostfile or --tpu it runs the program in place where a
    cluster already started several ranks (a Slurm step, mpirun, a TPU pod
    worker, a Kubernetes job); starts it with srun inside a Slurm
    allocation; and otherwise runs one process on this machine. A host's one
    process drives every GPU it has, as JAX's multi-controller runs do;
    --processes-per-host gives each GPU a process of its own.
    """

    command: Positional[tuple[str, ...]]
    """The program and its arguments; put `--` before it."""
    hosts: Names = ()
    """Machines to run on over ssh, process 0's first, separated by commas or spaces. Each one's sshd forwards
    a socket (OpenSSH's default, `AllowStreamLocalForwarding`): every rank's stalls come back over its own."""
    hostfile: File = None
    """A file of machines to run on, one per line."""
    tpu: Names = ()
    """Cloud TPU VMs to run on, every worker of each; several names make one multislice pool."""
    zone: Zone = None
    """Zone of the --tpu VMs; found from the dew tpu config when unset."""
    processes_per_host: Count = None
    """Processes on each host; unset is one, driving every GPU of its host (a host's GPU count: one each)."""
    devices_per_process: Count = None
    """GPUs each process takes; unset splits a host's GPUs evenly between its processes."""
    port: Count = None
    """Coordinator port on process 0's host; unset takes a free one."""
    coordinator: Address = None
    """Address the other hosts reach process 0's host at; unset is its name."""
    env: Variables = ()
    """A variable every process gets; repeat for more."""
    cwd: Directory = None
    """Directory every process starts in; unset is this one, or the home directory on --tpu."""
    dry_run: bool = False
    """Print what would run, then exit."""

    def __post_init__(self):
        if not self.command:
            raise ValueError("dew launch needs the program to run, after --")
        for name, value in (("processes_per_host", self.processes_per_host),
                            ("devices_per_process", self.devices_per_process)):
            if value is not None and value < 1:
                raise ValueError(f"{name} must be positive, got {value}")
        for variable in self.env:
            name = variable.split("=", 1)[0]
            if "=" not in variable or not VARIABLE_NAME.fullmatch(name):
                raise ValueError(
                    f"--env takes NAME=VALUE with a shell variable name "
                    f"([A-Za-z_][A-Za-z0-9_]*), got {variable!r}")
        if self.hosts and self.hostfile is not None:
            raise ValueError("name the hosts with --hosts or with --hostfile, not both")
        if self.tpu:
            given = [option for option, value in (
                ("--hosts", self.hosts), ("--hostfile", self.hostfile),
                ("--processes-per-host", self.processes_per_host),
                ("--devices-per-process", self.devices_per_process),
                ("--port", self.port), ("--coordinator", self.coordinator)) if value]
            if given:
                raise ValueError(
                    f"--tpu runs one process on every worker and jax finds the coordinator "
                    f"itself; drop {', '.join(given)}")
        elif self.zone is not None:
            raise ValueError("--zone names the zone of the --tpu VMs")

    def extra_env(self) -> dict[str, str]:
        return dict(variable.split("=", 1) for variable in self.env)

    def child_env(self) -> dict[str, str]:
        """The environment the program runs in: this process's, the `--env` variables over it, which what
        is checked of the program (whether it runs on GPUs) and its exec both read (row 16199: a CPU
        rehearsal placed in a Slurm step was refused by the launcher's own GPUs)."""
        return {**os.environ, **self.extra_env()}

    def host_names(self) -> tuple[str, ...]:
        """The --hosts names split at commas, or the first word of each
        hostfile line, so an MPI hostfile's `slots=` is ignored."""
        if self.hostfile is not None:
            lines = (line.split("#", 1)[0].split() for line in self.hostfile.read_text().splitlines())
            return tuple(words[0] for words in lines if words)
        return split_names(self.hosts)

    def run_command(self) -> int:
        if self.tpu:
            return self.start(self.tpu_pool())
        hosts = self.host_names()
        if self.hostfile is not None and not hosts:
            raise ValueError(f"{self.hostfile} names no hosts")
        if hosts:
            return self.start(self.pool(hosts))
        # The schedulers alone: a pool this launcher declares it starts again (`Launched`). One whose size
        # it cannot tell without JAX (a Kubernetes Job's, which JAX reads off its API) runs in place, as
        # JAX places each of its processes.
        cluster = detected_environment(SCHEDULERS)
        count = None if cluster is None else cluster.place().process_count
        if cluster is not None and (count is None or count > 1):
            return self.in_place(cluster)
        if cluster is None and "SLURM_JOB_ID" in os.environ:
            return self.srun()
        # Nothing placed a pool here, or a cluster placed this one process
        # alone, as a one-task Slurm step does: this machine's GPUs are the
        # launcher's to share out.
        return self.start(self.pool(("localhost",)))

    def pool_flags(self) -> list[str]:
        """The flags that shape a pool dew launch starts itself."""
        return [option for option, value in (
            ("--processes-per-host", self.processes_per_host),
            ("--devices-per-process", self.devices_per_process),
            ("--port", self.port), ("--coordinator", self.coordinator)) if value is not None]

    def in_place(self, cluster: Scheduler) -> int:
        """Run the program as this process: whatever started it on every
        node already set what jax reads. A Slurm step of more than one and
        fewer tasks on this node than the GPUs its task sees is refused, as
        srun is; a node's one task drives every GPU it sees."""
        refused = self.pool_flags()
        if refused:
            raise ValueError(f"{cluster.name} already placed this process; jax reads the pool "
                             f"from it, so drop {', '.join(refused)}")
        tasks = slurm_tasks_here()
        if cluster.name == "slurm" and tasks is not None and runs_on_gpu(self.child_env()):
            refuse_idle_gpus(tasks, local_gpu_count(), "this slurm step", node=slurm_node_gpus())
        place = cluster.place()
        process = "a process" if place.process_id is None else f"process {place.process_id}"
        of = "" if place.process_count is None else f" of {place.process_count}"
        emit(f"{cluster.name}: {process}{of}, placed by the cluster; running {shlex.join(self.command)}")
        if cluster.name == "tpu":
            emit("every worker of a Cloud TPU runs it; `dew launch --tpu NAME` starts them all")
        return self.execute(self.command)

    def srun(self) -> int:
        """Start the program with srun in this Slurm allocation: `--processes-per-host` tasks a node, else
        the allocation's own tasks per node, else one, which drives every GPU of its node
        (`prepare_process`) and takes every CPU the allocation gives its node, where srun would give it
        one. Each of several tasks on a node takes the one GPU at its SLURM_LOCALID, as JAX places them,
        so more than one and fewer than the node's GPUs is refused, the rest sitting idle; the GPUs are the
        allocation's per node, else those this node sees, which in a batch step are the ones Slurm gave
        it."""
        if self.devices_per_process is not None or self.port is not None \
                or self.coordinator is not None:
            raise ValueError(
                "under Slurm a task alone on its node drives every GPU there and each of several takes the "
                "one at its SLURM_LOCALID, and jax picks the coordinator; use --processes-per-host for a "
                "task a GPU, and drop --devices-per-process, --port and --coordinator")
        allocation = f"slurm allocation {os.environ['SLURM_JOB_ID']}"
        gpus: int | None = 0
        if runs_on_gpu(self.child_env()):
            per_node = os.environ.get("SLURM_GPUS_PER_NODE")
            # --gpus-per-node reads `[type:]count`, several types separated by commas.
            gpus = (sum(int(part.rsplit(":", 1)[-1]) for part in per_node.split(","))
                    if per_node else local_gpu_count())
        # The allocation's own count, which srun takes as it is, else the run's, else one: one count the
        # idle-GPU refusal and a lone task's CPUs both read (row 15500).
        stated = os.environ.get("SLURM_NTASKS_PER_NODE")
        tasks = (self.processes_per_host if self.processes_per_host is not None
                 else int(stated) if stated is not None else 1)
        refuse_idle_gpus(tasks, gpus, allocation, node=gpus)
        argv = ["srun", "--kill-on-bad-exit=1", "--export=ALL", "--label"]
        if self.processes_per_host is not None or stated is None:
            argv.append(f"--ntasks-per-node={tasks}")
        # A lone task's CPUs where neither the run nor the allocation sizes them (srun reads either from its
        # environment, the run's `--env` among it, and its command line's flag over both).
        sized = {"SLURM_CPUS_PER_TASK", "SLURM_CPUS_PER_GPU"} & {*os.environ, *self.extra_env()}
        if tasks == 1 and not sized and (cpus := slurm_node_cpus()):
            argv.append(f"--cpus-per-task={cpus}")
        emit(f"{allocation}: starting the program with srun")
        return self.execute((*argv, *self.command))

    def execute(self, argv: Sequence[str]) -> int:
        """Replace this process with `argv`, with the `--env` variables and
        in `--cwd`. srun hands its environment to every task with
        --export=ALL, so values holding commas, which Slurm's own --export
        list would cut, arrive whole."""
        extra = self.extra_env()
        if not self.dry_run:
            if self.cwd is not None:
                os.chdir(self.cwd)
            os.execvpe(argv[0], list(argv), self.child_env())
        prefix = [f"cd {shlex.quote(self.cwd)} &&"] if self.cwd else []
        emit(" ".join([*prefix, *(f"{name}={shlex.quote(value)}" for name, value in extra.items()),
                       shlex.join(argv)]))
        return 0

    def coordinator_address(self, hosts: Sequence[str]) -> str:
        """Where every process reaches process 0: this machine's name when it
        is one of several hosts and named as itself. A name that is loopback
        in itself is refused, since every other host would reach itself at
        it. A host given as an ssh destination with a login (`user@host`) is
        reached over ssh at that, and joined at its network name alone."""
        host = self.coordinator or hosts[0].rpartition("@")[2]
        if host in LOCAL_HOSTS and any(name not in LOCAL_HOSTS for name in hosts):
            host = socket.getfqdn()
            if names_loopback(host):
                raise ValueError(
                    f"this machine's name, {host}, is a loopback one, where the other hosts would reach "
                    f"themselves; pass --coordinator with an address they reach this machine at")
        return f"{host}:{self.port if self.port is not None else free_port(hosts[0])}"

    def layout(self, first_host: str) -> tuple[int, int | None]:
        """Processes per host and GPUs per process: one process, holding every GPU of its host and naming
        none, where the flags name no split, so nothing counts them; else the host's GPUs counted on the
        first host, and not at all when JAX_PLATFORMS keeps the pool off GPUs, as a CPU rehearsal on a GPU
        machine does. A pool that names more GPUs than the host shows is refused before any rank starts.
        GPUs are named only where several processes split a host's, and prepare_process keeps a cluster's
        detection from narrowing a pool the launcher placed. A pool on GPUs takes at least one a process:
        several processes on fewer GPUs than they are, or on GPUs nothing could count, would each open every
        one (row 15384), so GPUs that cannot be counted are split only as --devices-per-process states; a
        rehearsal of programs that use none keeps the pool off them (JAX_PLATFORMS=cpu)."""
        processes, devices = self.processes_per_host, self.devices_per_process
        if processes in (None, 1) and devices is None:
            return 1, None
        env = self.host_env(first_host)
        on_gpu = runs_on_gpu(env)
        # None where the GPUs could not be counted, which is not zero of them.
        gpus = gpu_count(first_host, env.get("CUDA_VISIBLE_DEVICES")) if on_gpu else 0
        if processes is None:
            processes = max(1, (gpus or 0) // (devices or 1))
        if devices is None and gpus is not None and 1 < processes <= gpus:
            if gpus % processes:
                raise ValueError(f"{processes} processes do not split {first_host}'s {gpus} "
                                 "GPUs evenly; set --devices-per-process")
            devices = gpus // processes
        if not on_gpu:
            return processes, devices
        each = 1 if devices is None else devices
        if gpus is None:
            uncounted = f"could not count {first_host}'s GPUs (nvidia-smi is missing there or failed)"
            if devices is not None:
                sys.stderr.write(
                    f"{uncounted}; starting {processes} process{'es' if processes > 1 else ''} with "
                    f"{devices} "
                    f"GPU{'s' if devices > 1 else ''} each without checking that they exist\n")
            elif processes > 1:
                raise ValueError(
                    f"{uncounted}, so {processes} processes cannot split them, and each would open every "
                    f"one; state the split with --devices-per-process, or keep the pool off GPUs with "
                    f"--env JAX_PLATFORMS=cpu")
        elif processes * each > gpus:
            raise ValueError(
                f"a pool of {processes} process{'es' if processes > 1 else ''} with {each} "
                f"GPU{'s' if each > 1 else ''} each needs {processes * each} GPUs on "
                f"{first_host}, which shows {gpus}; ask for fewer with --processes-per-host "
                f"or --devices-per-process, or keep the pool off GPUs with "
                f"--env JAX_PLATFORMS=cpu")
        return processes, devices

    def pool(self, hosts: Sequence[str]) -> list[Process]:
        """Every process, in rank order: host by host, then within a host."""
        per_host, devices = self.layout(hosts[0])
        count = len(hosts) * per_host
        address = self.coordinator_address(hosts)
        shared = {**self.extra_env(), **Launched.environ_of(address, count)}
        if devices is not None:
            holds = f"{devices} GPU{'s' if devices > 1 else ''} each"
        else:
            holds = "each with every local device" if per_host > 1 else "with every local device"
        emit(f"pool: {count} process{'es' if count > 1 else ''} on {', '.join(hosts)}, "
             f"{holds}, coordinator {address}")
        processes, token = [], secrets.token_hex(6)
        for rank in range(count):
            host = hosts[rank // per_host]
            first = (rank % per_host) * (devices or 0)
            # A process on GPUs sees its own alone, so it opens none of its neighbours' whatever pool it joins
            # and, holding one, keeps XLA's CUDA graphs (row 12761), JAX numbering them from 0; one off them
            # (JAX_PLATFORMS=cpu, its GPUs hidden) takes its devices by their places, its GPUs as they were.
            mine = None if devices is None else self.pinned(host, first, devices)
            taken = None if devices is None else range(devices) if mine else range(first, first + devices)
            here, there = _stalls(token, rank)
            env = {**shared, **Launched.environ_of(address, count, rank, taken),
                   STALLS: here if host in LOCAL_HOSTS else there}
            if mine:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(mine)
            processes.append(Process(rank, host, self.remote_argv(host, env, here), env,
                                     env.get("CUDA_VISIBLE_DEVICES", ""), reach=_reached(host), stall=here))
        return processes

    def host_env(self, host: str) -> dict[str, str]:
        """What a pool process on `host` sees of its environment: the --env values, and on this machine the
        launcher's own environment, which ssh does not carry."""
        return {**(os.environ if host in LOCAL_HOSTS else {}), **self.extra_env()}

    def pinned(self, host: str, first: int, devices: int) -> list[str] | None:
        """The CUDA ordinals a pool process on `host` taking `devices` GPUs from its host's `first` sees alone
        (`CUDA_VISIBLE_DEVICES`), so it opens none of its neighbours' whether or not it joins them; None for
        a pool kept off its GPUs, which takes its devices by their places. With none stated, the host's own
        ordinals from `first`, as JAX_LOCAL_DEVICE_IDS named them; else its places among the GPUs the pool's
        list (--env, or this machine's own here) shows as CUDA enumerates it on the host (`verified_visible`,
        `listed_on`), refused before any process starts where that enumeration is not known (the host lists
        none of its GPUs, a MIG device, one GPU named twice, indices and UUIDs mixed), as no process could be
        shown its own alone, or where the list shows too few (rows 13104, 13118)."""
        environment = self.host_env(host)
        if not runs_on_gpu(environment):
            return None
        visible = environment.get("CUDA_VISIBLE_DEVICES")
        if visible is None:
            return [str(device) for device in range(first, first + devices)]
        listed = verified_visible(visible, listed_on(host))
        if listed is None:
            raise ValueError(f"CUDA_VISIBLE_DEVICES={visible} cannot be split among {host}'s processes, each "
                             f"shown its own alone: the host did not list its GPUs (nvidia-smi -L), or the "
                             f"list names a MIG device, one GPU twice or mixes indices and UUIDs, whose "
                             f"enumeration CUDA decides; name whole GPUs once each, all by index or all by "
                             f"UUID, or launch one process a host")
        if first + devices > len(listed):
            raise ValueError(f"{host}'s CUDA_VISIBLE_DEVICES={visible} shows {len(listed)} of its GPUs, too "
                             f"few for a process taking {devices} from its {first}th; ask for fewer with "
                             f"--processes-per-host or --devices-per-process")
        return listed[first:first + devices]

    def remote_argv(self, host: str, env: dict[str, str], stall: str) -> tuple[str, ...]:
        """The argv that starts the command on `host`: the command itself
        here, and anywhere else the user's shell over ssh, which is not a
        login shell, so profile setup such as a virtualenv does not run and
        the command's interpreter is best given as an absolute path; its
        ssh forwards the rank's stall channel to `stall` here."""
        if host in LOCAL_HOSTS:
            return self.command
        script = remote_script(self.command, env, self.cwd or os.getcwd())
        # -tt gives the remote shell a terminal, whose signals stop the command (`remote_script`).
        return _over_ssh(host, script, ("-tt", *_forwarding(env[STALLS], stall)))

    def tpu_pool(self) -> list[Process]:
        """One process per worker of every named TPU, each started over
        gcloud ssh in a shell that sources the environment `dew tpu setup`
        wrote. jax reads each worker's rank from the TPU metadata; several
        slices also get the MEGASCALE variables that join them."""
        slices = [reach(name, self.zone, self.dry_run) for name in split_names(self.tpu)]
        processes, token = [], secrets.token_hex(6)
        for slice_id, (tpu, addresses) in enumerate(slices):
            env = self.extra_env()
            if len(slices) > 1:
                env |= {"MEGASCALE_COORDINATOR_ADDRESS": slices[0][1][0],
                        "MEGASCALE_PORT": MEGASCALE_PORT,
                        "MEGASCALE_NUM_SLICES": str(len(slices)),
                        "MEGASCALE_SLICE_ID": str(slice_id)}
            for worker in range(len(addresses)):
                here, there = _stalls(token, len(processes))
                worker_env = {**env, STALLS: there}
                script = tpu_setup.wrap(remote_script(self.command, worker_env, self.cwd))
                reached = functools.partial(_over_gcloud, tpu, worker)
                processes.append(Process(len(processes), f"{tpu.name} worker {worker}",
                                         reached(script, ("-tt", *_forwarding(there, here))), worker_env,
                                         reach=reached, stall=here))
        emit(f"pool: {len(processes)} process{'es' if len(processes) > 1 else ''} on "
             f"{', '.join(tpu.name for tpu, _ in slices)}, one per worker")
        return processes

    def start(self, processes: Sequence[Process]) -> int:
        if not self.dry_run:
            return supervise(processes, self.cwd)
        for process in processes:
            prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in process.env.items())
            emit(f"{prefix} {shlex.join(process.argv)}" if process.local
                 else shlex.join(process.argv))
        return 0


def split_names(entries: Sequence[str]) -> tuple[str, ...]:
    """Names given as `a,b`, `a b` or both."""
    return tuple(name for entry in entries for name in entry.split(",") if name)


STOP_BYTE = "\x03"
"""What the launcher writes to a rank's ssh to stop it: the terminal's interrupt character, which the
line discipline of the terminal ssh -tt gives the remote shell turns into its SIGINT (`remote_script`)."""


def remote_script(command: Sequence[str], env: dict[str, str], cwd: str | None) -> str:
    """The shell line that runs `command` with `env` in `cwd` on another
    machine, a relative `cwd` under the login directory, and stops it as a
    local rank is stopped.

    The ssh that runs it gives it a terminal (-tt). The command runs in a
    session of its own, apart from that terminal, its input /dev/null as a
    local rank's is, and the shell waits on it, so the terminal's signals
    reach the shell: the interrupt the launcher writes to stop the pool
    (`STOP_BYTE`) makes the shell send the command's session SIGTERM, the
    preemption notice a training run checkpoints on, and the connection
    stays open, its output flowing, until the command exits; the connection
    closing, which hangs the terminal up, makes the shell send it SIGHUP. A
    wait a signal cut short is waited again, so the shell exits with the
    command's own code. What the command started and left running in its
    session is stopped then as a local rank's process group is (`_stop`):
    SIGTERM, then SIGKILL after `FAILURE_GRACE`, so nothing outlives the
    connection on a host the launcher no longer reaches."""
    assignments = tuple(f"{name}={value}" for name, value in env.items())
    run = shlex.join(("env", *assignments, *command) if env else command)
    # The socket its ssh forwarded the rank's stall channel at, unlinked as the rank's shell ends.
    forwarded = env.get(STALLS)
    lines = [f"cd {shlex.quote(cwd)} || exit 1"] if cwd else []
    return "; ".join([
        *lines, f"setsid {run} </dev/null & rank=$!",
        "trap 'cut=1; kill -TERM -$rank 2>/dev/null' INT", "trap 'cut=1; kill -HUP -$rank 2>/dev/null' HUP",
        'while :; do cut=0; wait $rank; code=$?; [ "$cut" = 1 ] || break; done',
        "kill -TERM -$rank 2>/dev/null", "waited=0",
        f"while kill -0 -$rank 2>/dev/null && [ $waited -lt {FAILURE_GRACE:.0f} ]; "
        "do sleep 1; waited=$((waited + 1)); done",
        "kill -KILL -$rank 2>/dev/null", *([f"rm -f {shlex.quote(forwarded)}"] if forwarded else ()),
        "exit $code"])


@functools.cache
def listed_on(host: str) -> GpuListing | None:
    """`host`'s GPUs as `nvidia-smi -L` lists them whatever any process's CUDA_VISIBLE_DEVICES (asked over
    ssh of another machine), asked once for the launch; None where it does not answer."""
    argv = ("nvidia-smi", "-L")
    listed = answered(argv if host in LOCAL_HOSTS else ("ssh", "-o", "BatchMode=yes", host, " ".join(argv)))
    return None if listed is None else GpuListing.of(listed)


def gpu_count(host: str, visible: str | None) -> int | None:
    """GPUs a pool process on `host` may use: those `visible` lists when
    the pool sets CUDA_VISIBLE_DEVICES itself, else what `host` shows,
    asked over ssh when it is another machine; None when they could not be
    counted there."""
    if visible is not None:
        # As CUDA enumerates them: up to an entry naming none of the host's own, where it lists them.
        return len(visible_list(visible, listed_on(host)))
    if host in LOCAL_HOSTS:
        return local_gpu_count()
    return listed_gpus(("ssh", "-o", "BatchMode=yes", host, "nvidia-smi -L"))


def names_loopback(host: str) -> bool:
    """Whether `host` is a loopback address by what it says: a local name, a
    name under `localhost.`, or a loopback IP. Each other host resolves a
    name itself, so what this one resolves it to says nothing of theirs
    (Debian gives a machine's own name 127.0.1.1 here, where the cluster's
    DNS gives the other hosts its address)."""
    if host in LOCAL_HOSTS or host.startswith("localhost."):
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


_HELD: list[socket.socket] = []
"""The coordinator ports this process holds (`coordinator_port`), each for as long as it lives."""


def coordinator_port() -> int:
    """A port for a pool's coordinator (JAX's coordination service, a gRPC server that binds with
    SO_REUSEPORT) on this host, held by a socket of this process's bound with SO_REUSEPORT too, not
    listening, for the rest of its life: the coordinator binds it beside the hold, and no other bind of the
    host is handed it meanwhile, as one released at once may be (row 20350: a launcher's pick, released, was
    taken by another process before its pool's rank 0 bound it, and rank 0 ended by SIGSEGV). Held on every
    address of both families (`[::]`, dual-stack), where the coordinator binds: a hold on 127.0.0.1 alone
    left the port to another process's bind of any other address, which the coordinator's bind of `[::]`
    then met. A host with no IPv6 holds it on every IPv4 address."""
    try:
        held = socket.socket(socket.AF_INET6)
        held.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        address: tuple = ("::", 0)
    except OSError:
        held, address = socket.socket(), ("0.0.0.0", 0)
    held.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    held.bind(address)
    _HELD.append(held)
    return held.getsockname()[1]


def free_port(host: str) -> int:
    """A TCP port for a pool's coordinator at `host`: on this machine, one it holds while it runs
    (`coordinator_port`); another host is asked over ssh, with the python3 its shell finds, for one nothing
    listens on there now, which it releases (name one with --port where another process may take it)."""
    if host in LOCAL_HOSTS:
        return coordinator_port()
    probe = "import socket; s = socket.socket(); s.bind(('', 0)); print(s.getsockname()[1])"
    found = subprocess.run(("ssh", "-o", "BatchMode=yes", host, f"python3 -c {shlex.quote(probe)}"),
                           capture_output=True, text=True, timeout=60)
    if found.returncode != 0 or not found.stdout.strip().isdigit():
        raise ValueError(f"no free port found on {host} with python3 over ssh: "
                         f"{found.stderr.strip()[-300:]}; name one with --port")
    return int(found.stdout)


ANSWERED = re.compile(re.escape(ANSWERS) + r" \d+ reader (\d+)")
"""A rank's reader of its stacks saying its pid (`dew._faults.answers_stacks`), wherever it lands in a line
of the rank's output: the rank's own writes share the stream, and a print of the rank's split around the
reader's line (an unbuffered print writes its text and its newline apart) joins them in one (row 19359:
XLA's stuck warning printed as the reader started, the line holding both read as neither)."""

ASK_SECONDS = 30.0
"""How long the watch's ask of a rank's reader may take, over ssh where that is another host
(`StackWatch`)."""


class StackWatch:
    """Every rank's stacks read once a rendezvous, as the pool may be stuck: a rank's runtime that has
    waited on a device thread past its warning (XLA's, 20 s by default, before it aborts the process at its
    termination timeout, 40 s) says so on the rank's stall channel (`stall`, `_watch_stalls`), its own,
    local or forwarded over its ssh, which no line of the rank's output reaches (row 19440); each rank's
    reader of its stacks (`dew._faults.answers_stacks`, its pid said) is then asked for them, on its host,
    over ssh where that is another: the reader has its rank write its Python stacks, every thread's, and
    reads its native stacks, every OS thread's, into the rank's output, before XLA aborts the ranks."""

    def __init__(self, processes: Sequence[Process]):
        self.processes = processes
        self.readers: dict[int, int] = {}
        self.stuck: set[str] = set()
        """The rendezvous a rank reported the pool may be stuck at, its readers asked: under `lock` with
        `readers`, so each reader is asked once a rendezvous, by its stall event where it was ready before
        it, else as it says so."""
        self.lock = threading.Lock()

    def stall(self, rank: int, rendezvous: str) -> None:
        """Ask every rank's reader for its stacks once for `rendezvous`, triggered by `rank`."""
        with self.lock:
            if rendezvous in self.stuck:
                return
            self.stuck.add(rendezvous)
            readers = dict(self.readers)
        emit(f"rank {rank}'s XLA waits on a device thread and may be stuck: asking every rank for its "
             "stacks")
        silent = [process.rank for process in self.processes if process.rank not in readers]
        if silent:
            emit(f"ranks {silent} have said no reader of their stacks yet; each is asked as it says one")
        for each, reader in readers.items():
            threading.Thread(target=self.ask, args=(self.processes[each], reader), daemon=True).start()

    def line(self, rank: int, text: str) -> None:
        """Note what `rank`'s line `text` says of its stacks' reader (`ANSWERED`), wherever it says it."""
        if (said := ANSWERED.search(text)) is not None:
            reader = int(said.group(1))
            with self.lock:
                self.readers[rank] = reader
                late = bool(self.stuck)
            # A reader ready only after the pool's stuck event (a rank's own, its reader still starting) is
            # asked as it says so.
            if late:
                threading.Thread(target=self.ask, args=(self.processes[rank], reader), daemon=True).start()

    def ask(self, process: Process, reader: int) -> None:
        """Ask `process`'s reader of its stacks (pid `reader`) for them, where it runs (`Process.reach`)."""
        try:
            done = subprocess.run(process.reach(f"kill -USR1 {reader}", ()), capture_output=True, text=True,
                                  errors="replace", timeout=ASK_SECONDS, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as error:
            emit(f"[{process.rank}] its stacks were not asked for: {error}")
            return
        if done.returncode:
            emit(f"[{process.rank}] its stacks were not asked for: {(done.stdout + done.stderr).strip()}")


def _relay(rank: int, stream: TextIO, tail: collections.deque[str], watch: StackWatch) -> None:
    for line in stream:
        text = line.rstrip()
        tail.append(text)
        emit(f"[{rank}] {text}")
        watch.line(rank, text)


def _listening(path: str) -> socket.socket:
    """A socket listening at `path` for one rank's stall channels (`Process.stall`), connectable by its
    user alone: made so before it listens, whatever the launcher's umask, as sshd makes a forwarded one."""
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    os.chmod(path, 0o600)
    listener.listen()
    return listener


def _watch_stalls(rank: int, listener: socket.socket, watch: StackWatch, running: socket.socket) -> None:
    """Take every connection `rank`'s `listener` is offered while the launch runs, each the stall channel of
    one Dew process of the rank's command (a command of several in turn, a process one starts) or its ssh's
    forward of one, and read each on a thread of its own (`_read_stalls`). The launch's end closes the other
    end of `running`: shutting a listener, which ends its accept on Linux, fails under gVisor."""
    with selectors.DefaultSelector() as offered:
        offered.register(listener, selectors.EVENT_READ)
        offered.register(running, selectors.EVENT_READ)
        while all(key.fileobj is not running for key, _ in offered.select()):
            sock, _ = listener.accept()
            threading.Thread(target=_read_stalls, args=(rank, sock, watch), daemon=True).start()


def _read_stalls(rank: int, sock: socket.socket, watch: StackWatch) -> None:
    """Read one stall channel of `rank`'s, its rendezvous stall records a line of JSON each, as its runtime
    writes them on `XLA_RENDEZVOUS_STALL_FD` (`dew._faults.reports_stalls`), to its end. XLA's `id` is a
    per-participant ordinal, so its stalls are told apart by the rendezvous `name` all participants share
    (`StackWatch.stall`)."""
    with sock, sock.makefile("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            rendezvous_id = record.get("id")
            name = record.get("name")
            if (isinstance(rendezvous_id, int) and not isinstance(rendezvous_id, bool)
                    and isinstance(name, str) and name):
                watch.stall(rank, name)


def _start_rank(process: Process, cwd: str | None) -> subprocess.Popen:
    """Start one rank process, its output a pipe the launcher relays."""
    # Started with a lifeline (`dew._cleanup.start`), which ends the rank's group when this
    # launcher goes however it goes: one killed outright runs no `_stop`, and its ranks,
    # silent in a collective, kept their accelerators with no one left to stop them.
    return start(
        process.argv, cwd=cwd if process.local else None,
        # Unbuffered, so a local Python rank's prints reach the relay when they happen and in
        # order with its warnings; a remote rank writes to the terminal ssh -tt gives it,
        # which Python line-buffers already.
        env={"PYTHONUNBUFFERED": "1", **os.environ, **process.env} if process.local else None,
        # A rank over ssh is stopped through its terminal, which its ssh's input feeds.
        stdin=subprocess.DEVNULL if process.local else subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace")


def _interrupted(child: subprocess.Popen) -> bool:
    """Stop a rank started over ssh as `remote_script` arranges, by its terminal: whether its ssh was
    still there to carry the interrupt (`STOP_BYTE`)."""
    assert child.stdin is not None
    try:
        child.stdin.write(STOP_BYTE)
        child.stdin.flush()
    except BrokenPipeError:
        return False
    return True


def _stop(running: Sequence[subprocess.Popen], grace: float, forced: threading.Event) -> None:
    """SIGTERM every rank's process group that still holds a process, its rank
    exited or not, or a rank over ssh through its terminal (`remote_script`),
    give them `grace` seconds to exit, or until `forced` is set, and SIGKILL
    those still held, rank 0 last: the ssh of a rank over ssh, which hangs its
    terminal up.

    A JAX process of a pool takes SIGTERM as a preemption notice
    (jax_enable_preemption_service): `Trainer.fit` checkpoints at the step
    every rank agrees on and exits, and any other program runs on, so the
    SIGKILL is what stops it. Rank 0's process holds the pool's coordination
    service, and a rank that outlives it aborts in XLA's error polling, with
    a Check failure that reads as a crash of its own.
    """
    # Each rank leads a session of its own (`supervise`, `dew._cleanup.start`), whose group its pid names.
    for child in running:
        if not (child.stdin is not None and _interrupted(child)):
            signal_group(child, signal.SIGTERM)
    groups_ended(running, grace, forced)
    # Every rank's group killed together and its lifeline let go (`stop`), rank 0's last, then each leader
    # reaped.
    stop([*running[1:], *running[:1]])
    for child in running:
        child.wait()


class Stopped(BaseException):
    """The launcher was told to stop by a signal; `code` is what it exits."""

    def __init__(self, signum: int):
        super().__init__(signum)
        self.code = 128 + signum


def _raise_stopped(signum: int, _frame: types.FrameType | None) -> None:
    raise Stopped(signum)


def _escalate(forced: threading.Event) -> None:
    """Make every stop signal from here set `forced`, which ends a stop's
    grace, instead of raising into the launcher."""
    for signum in STOP_SIGNALS:
        signal.signal(signum, lambda _signum, _frame: forced.set())


def _exit_text(code: int, oom_killed: int = 0) -> str:
    """How a Popen return code reads: a signal by name, else the code. A SIGKILL while the launcher's cgroup
    counted `oom_killed` more OOM kills is said to be the kernel's: the host's memory ran out, which a
    bare SIGKILL, like a scheduler's, does not say (a pool packed beside others past its memory)."""
    if code >= 0:
        return f"exited {code}"
    named = f"was killed by {signal.Signals(-code).name}"
    if code == -signal.SIGKILL and oom_killed:
        return (f"{named} from the kernel's OOM killer: the host ran out of memory ({oom_killed} OOM "
                "kill(s) in the launcher's cgroup since it started)")
    return named


def supervise(processes: Sequence[Process], cwd: str | None) -> int:
    """Run the pool with each line prefixed by its rank, and return the
    first failure's exit code, or 0. A rank killed by signal N counts as
    128 + N, the way a shell reports it.

    A process that fails leaves its peers waiting in a collective for a
    partner that is gone, which on most backends is a hang rather than an
    error. So the first non-zero exit stops the rest, and the failed rank's
    last lines are printed again after the others' shutdown output.

    Every rank runs in a session of its own, so no signal meant for the
    launcher's terminal or process group reaches it, and ends with the
    launcher however that goes (`dew._cleanup.start`'s lifeline). The launcher stops the
    pool itself on SIGINT, SIGTERM (a scheduler's cancel) and SIGHUP (its
    terminal or ssh session closing), giving the ranks PREEMPTION_GRACE to
    checkpoint where a training run agrees, or until a second signal, and
    returns 128 plus the signal, as a shell reports it. A rank that exits
    with PREEMPTED_EXIT stopped at such a checkpoint, and the others get the
    same grace. Any other exception stops the pool before it propagates.
    """
    running: list[subprocess.Popen] = []
    relays: list[threading.Thread] = []
    listeners: list[tuple[str, socket.socket, threading.Thread]] = []
    watched, launch = socket.socketpair()
    tails = [collections.deque[str](maxlen=TAIL_LINES) for _ in processes]
    watch = StackWatch(processes)
    handlers = {signum: signal.signal(signum, _raise_stopped) for signum in STOP_SIGNALS}
    forced = threading.Event()
    # The OOM kills the launcher's cgroup counted before its ranks, so a rank killed by the kernel is said.
    group = cgroups.own()
    kills_before = cgroups.oom_kills(group)
    try:
        for process in processes:
            # Listening before the rank starts, whose processes connect as they start
            # (`dew._faults.reports_stalls`), until the launch ends.
            listener = _listening(process.stall)
            watcher = threading.Thread(target=_watch_stalls, args=(process.rank, listener, watch, watched),
                                       daemon=True)
            watcher.start()
            listeners.append((process.stall, listener, watcher))
            child = _start_rank(process, cwd)
            running.append(child)
            stdout = child.stdout
            if stdout is None:
                raise RuntimeError(f"{process.argv[0]} opened without the pipe it was asked for")
            devices = f", GPU {process.devices}" if process.devices else ""
            emit(f"[{process.rank}] rank {process.rank} of {len(processes)} on "
                 f"{process.host}{devices}, pid {child.pid}")
            relay = threading.Thread(target=_relay, args=(process.rank, stdout, tails[process.rank], watch),
                                     daemon=True)
            relay.start()
            relays.append(relay)
        while True:
            # Read unreaped, so each rank's group keeps its id until `_stop` signals it.
            codes = [exit_code(child) for child in running]
            failed = next(((rank, code) for rank, code in enumerate(codes) if code), None)
            if failed is not None:
                rank, code = failed
                others = sum(1 for other, returned in enumerate(codes) if other != rank and returned is None)
                # A rank preempted at the step the pool agreed on leaves the
                # others writing the same checkpoint.
                preempted = code == PREEMPTED_EXIT
                kills = cgroups.oom_kills(group)
                oom_killed = kills - kills_before if kills is not None and kills_before is not None else 0
                emit(f"rank {rank} on {processes[rank].host} "
                     + ("stopped at a preemption checkpoint" if preempted else _exit_text(code, oom_killed))
                     + (f"; stopping the other {others}" if others else ""))
                _escalate(forced)
                _stop(running, PREEMPTION_GRACE if preempted else FAILURE_GRACE, forced)
                for relay in relays:
                    relay.join(timeout=5)
                emit(f"last lines of rank {rank}:")
                for line in tails[rank]:
                    emit(f"[{rank}] {line}")
                # Popen reports death by signal N as -N; a shell reports 128 + N.
                return 128 - code if code < 0 else code
            if all(code == 0 for code in codes):
                emit(f"all {len(running)} ranks exited 0")
                # What a rank started and left running in its group (a data worker, a server) ends with
                # the pool, as it does when a rank fails.
                _escalate(forced)
                _stop(running, FAILURE_GRACE, forced)
                return 0
            time.sleep(POLL_SECONDS)
    except BaseException as error:
        # From here a signal cuts the stop's grace short, rather than raising
        # into it and leaving the pool half stopped.
        _escalate(forced)
        if isinstance(error, Stopped) and running:
            emit(f"stopping the pool on {signal.Signals(error.code - 128).name}: a training run "
                 f"checkpoints at the step its ranks agree on, within {PREEMPTION_GRACE:.0f} s; "
                 "signal again to stop it now")
        _stop(running, PREEMPTION_GRACE if isinstance(error, Stopped) else FAILURE_GRACE, forced)
        if isinstance(error, Stopped):
            return error.code
        raise
    finally:
        for signum, previous in handlers.items():
            signal.signal(signum, previous)
        for relay in relays:
            relay.join(timeout=5)
        launch.close()
        for path, listener, watcher in listeners:
            watcher.join()
            listener.close()
            Path(path).unlink(missing_ok=True)  # /tmp's own cleanup may have removed it first.
        watched.close()
