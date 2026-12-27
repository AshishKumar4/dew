"""The machine a process pool runs on: its GPUs, as the driver counts them, a Slurm step's tasks on this
node, and whether a process joins a pool at all (`joins_pool`), from the scheduler it runs under
(`dew.clusters`). It imports only the standard library, so `dew launch` reads it without JAX.
"""

from __future__ import annotations

import ctypes
import dataclasses
import logging
import os
import signal
import socket
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from dew import _cgroups as cgroups
from dew.clusters import COORDINATOR, ClusterEnvironment, Scheduler

_log = logging.getLogger(__name__)

PREEMPTED_EXIT = 128 + signal.SIGTERM
"""The exit status of a run stopped at a preemption, SIGTERM's as a shell
reports it: a scheduler reads a stopped job rather than a finished one, and
Kubernetes' pod failure policy can ignore it by this code. `Trainer.fit`
ends with it, and `dew launch` reads a rank's as that rank's preemption."""


def joins_pool(multi_host: bool | None, environment: ClusterEnvironment | None) -> bool:
    """Whether a process joins a pool, read before a backend opens: the run asks for one
    (multi_host=True), or the environment declares one (a scheduler's `environment`, `dew launch`'s among
    them, or a coordinator). A Slurm step of one task forms none unless the run asks, nor any run asking
    for none."""
    one_task = (multi_host is None and isinstance(environment, Scheduler) and environment.name == "slurm"
                and environment.place().process_count == 1)
    if multi_host is False or one_task:
        return False
    return multi_host is True or environment is not None or COORDINATOR in os.environ


def named_platforms(platforms: str | None) -> frozenset[str]:
    """The platforms a JAX_PLATFORMS value (or JAX's `jax_platforms`) names, each as JAX reads it, its
    commas' spaces aside; none where it is unset or empty, which leaves JAX every platform it finds. The
    one reading of it (`runs_on_gpu`, `communicators.needs_of`, row 12083)."""
    return frozenset(name.strip() for name in (platforms or "").split(",") if name.strip())


RIME_PLATFORMS = ('rime_cuda',)
"""The platforms of Rime's PJRT plugins, which compile StableHLO to plans of their own, not XLA."""

XLA_GPU_PLATFORMS = frozenset({"cuda", "gpu"})
"""The JAX_PLATFORMS names of XLA's own GPU backend, whose setup (its pool's share, its communicators, its
CUDA build) no other platform on the GPUs reads."""

GPU_PLATFORMS = XLA_GPU_PLATFORMS | frozenset(RIME_PLATFORMS)
"""The JAX_PLATFORMS names that run on the host's GPUs: XLA's GPU backend's and Rime's PJRT plugin's, which a
launch places on the GPUs alike (`runs_on_gpu`)."""


def runs_on_gpu(env: Mapping[str, str], platforms: frozenset[str] = GPU_PLATFORMS) -> bool:
    """Whether `env` leaves jax the GPUs on one of `platforms` (any that runs on them, `GPU_PLATFORMS`; XLA's
    own, `XLA_GPU_PLATFORMS`, for its setup alone), read before a backend opens: JAX_PLATFORMS unset or
    naming one, and CUDA_VISIBLE_DEVICES, where set, naming some (empty or -1 hides all)."""
    named = named_platforms(env.get("JAX_PLATFORMS"))
    visible = env.get("CUDA_VISIBLE_DEVICES")
    hidden = visible is not None and visible.strip() in ("", "-1")
    return not hidden and (not named or bool(named & platforms))


def answered(argv: Sequence[str], timeout: float = 60) -> str | None:
    """What `argv` (an nvidia-smi query, or one over ssh) printed, or None
    where it did not answer: missing, failing, or not done within `timeout`
    seconds, as over ssh a host whose non-interactive PATH lacks it, or that
    cannot be reached, gives. Each failure is logged at debug level."""
    try:
        found = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as failure:
        _log.debug("%s did not answer: %s", " ".join(argv), str(failure))
        return None
    if found.returncode != 0:
        _log.debug("%s exited %d: %s", " ".join(argv), found.returncode, found.stderr.strip()[-300:])
        return None
    return found.stdout


def listed_gpus(argv: Sequence[str], timeout: float = 60) -> int | None:
    """GPUs in the `nvidia-smi -L` output of `argv`, whose MIG lines are
    indented; None when they could not be counted (`answered`, given `timeout` seconds). None is not
    zero GPUs, and every check that reads a count skips on it."""
    listed = answered(argv, timeout)
    return None if listed is None else sum(line.startswith("GPU ") for line in listed.splitlines())


def visible_gpus(visible: str) -> int:
    """GPUs a CUDA_VISIBLE_DEVICES value lists (`visible_list`)."""
    return len(visible_list(visible))


@dataclasses.dataclass(frozen=True)
class GpuListing:
    """A host's GPUs as `nvidia-smi -L` lists them, whatever any process's CUDA_VISIBLE_DEVICES: each GPU's
    UUID by its index, and each MIG device's."""

    gpus: tuple[str, ...]
    migs: tuple[str, ...] = ()

    @classmethod
    def of(cls, listed: str) -> GpuListing:
        """The listing `nvidia-smi -L` printed: a `GPU i: ... (UUID: GPU-...)` line a GPU, an indented MIG
        line a MIG device."""
        uuids = [(line.lstrip().split()[0], line.rsplit("UUID: ", 1)[1].rstrip(")").strip())
                 for line in listed.splitlines() if "UUID: " in line]
        return cls(tuple(uuid for kind, uuid in uuids if kind == "GPU"),
                   tuple(uuid for kind, uuid in uuids if kind == "MIG"))

    def names(self, entry: str) -> bool:
        """Whether a CUDA_VISIBLE_DEVICES entry names one of these: an index below their count, or a UUID or
        the start of exactly one, as CUDA reads it."""
        if entry.isdigit():
            return int(entry) < len(self.gpus)
        return sum(uuid.startswith(entry) for uuid in (*self.gpus, *self.migs)) == 1

    def gpu(self, entry: str) -> str | None:
        """The whole GPU an entry it names (`names`) is, as its kind names it: an index as its number (`00`
        is `0`), a UUID or its start as the UUID it starts; None for a MIG device, which CUDA enumerates by
        its own rules (at most one compute instance a GPU instance)."""
        if entry.isdigit():
            return str(int(entry))
        found = [uuid for uuid in self.gpus if uuid.startswith(entry)]
        return found[0] if found else None


def visible_list(visible: str, listing: GpuListing | None = None) -> list[str]:
    """The GPUs a CUDA_VISIBLE_DEVICES value makes visible, in order: its entries up to the first that names
    no GPU, past which CUDA enumerates none (row 13104): an empty or negative one (`0,2,-1,1` shows `0` and
    `2` alone), or, where the host's GPUs are listed, one naming none of them (`0,99,1` on two shows `0`
    alone); an entry by UUID is kept as listed where they are not."""
    shown = []
    for entry in (part.strip() for part in visible.split(",")):
        negative = entry.startswith("-") and entry[1:].isdigit()
        if not entry or negative or (listing is not None and not listing.names(entry)):
            break
        shown.append(entry)
    return shown


def verified_visible(visible: str, listing: GpuListing | None) -> list[str] | None:
    """The GPUs `visible` makes visible on a host whose GPUs `listing` lists (`visible_list`), where CUDA's
    enumeration of them is known: each a whole GPU, named once, all by index or all by UUID. None where it
    is not: the host lists none, a MIG device is among them (CUDA shows at most one compute instance a GPU
    instance, whichever it picks), a GPU is named twice, or indices and UUIDs are mixed, as CUDA numbers its
    devices in an order of its own that `nvidia-smi` may not list them in (row 13118: an index and a UUID
    can name one GPU, or two indices' GPUs be told apart from what the list shows)."""
    if listing is None:
        return None
    shown = visible_list(visible, listing)
    gpus = [listing.gpu(entry) for entry in shown]
    if any(gpu is None for gpu in gpus) or len(set(gpus)) < len(gpus):
        return None
    if len({entry.isdigit() for entry in shown}) > 1:
        return None
    return shown


def cuda_driver() -> ctypes.CDLL | None:
    """The CUDA user-mode driver library JAX's CUDA plugin loads, or None where none loads."""
    try:
        return ctypes.CDLL("libcuda.so.1")
    except OSError as error:  # ctypes' answer for a library the loader does not find
        _log.debug("no CUDA driver library loads: %s", str(error))
        return None


NO_DEVICE = 100
"""`CUDA_ERROR_NO_DEVICE` (cuda.h): a driver that starts and finds no GPU this process may use."""


ALL_GPUS = "all"
"""JAX's selection of no particular GPUs (`jax_cuda_visible_devices`'s default): it opens every one the
process may use."""


def selected_gpus(selected: str) -> tuple[int, ...] | None:
    """The GPUs JAX's own selection names (`jax_cuda_visible_devices`, set in the process: a comma list of
    the driver's ordinals, as JAX reads it), or None where it selects `ALL_GPUS`."""
    return None if selected == ALL_GPUS else tuple(int(ordinal) for ordinal in selected.split(","))


def local_gpus(selected: str = ALL_GPUS, environ: Mapping[str, str] | None = None) -> tuple[int, ...] | None:
    """The GPUs a process of JAX's selection `selected` opens, by the CUDA driver's ordinals, which its
    memory and placement reads take (`dew._devices.gpu_memory`): those `selected` names, else every one the
    process may use (`local_gpu_count`, of `environ`, the process's own where None); None where they could
    not be counted."""
    named = selected_gpus(selected)
    if named is not None:
        return named
    count = local_gpu_count(environ)
    return None if count is None else tuple(range(count))


def local_gpu_count(environ: Mapping[str, str] | None = None) -> int | None:
    """GPUs a process of environment `environ` (its own where None) may use: CUDA_VISIBLE_DEVICES when it is
    set, since jax numbers only those, else every GPU the CUDA driver finds
    (`cuDeviceGetCount`), whether or not the host ships nvidia-smi; None
    where no driver library loads or it fails to start. JAX opens those its
    own selection names of them (`local_gpus`)."""
    visible = (os.environ if environ is None else environ).get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return visible_gpus(visible)
    cuda = cuda_driver()
    if cuda is None:
        return None
    started, count = cuda.cuInit(0), ctypes.c_int()
    if started == NO_DEVICE:
        return 0
    return None if started or cuda.cuDeviceGetCount(ctypes.byref(count)) else count.value


def slurm_tasks_here() -> int | None:
    """Tasks the Slurm step or allocation around this process runs on its
    node, from the per-node counts Slurm writes as `4` or `2(x3),1`; None
    where Slurm wrote none."""
    counts = os.environ.get("SLURM_STEP_TASKS_PER_NODE") or os.environ.get("SLURM_TASKS_PER_NODE")
    if not counts:
        return None
    return _per_node(counts)[int(os.environ.get("SLURM_NODEID", "0"))]


def slurm_node_cpus() -> int | None:
    """The fewest CPUs the Slurm allocation around this process gives any of its nodes
    (SLURM_JOB_CPUS_PER_NODE, written as `72` or `72(x2),36`), which a task alone on each node may take on
    every one; None where Slurm wrote none."""
    counts = os.environ.get("SLURM_JOB_CPUS_PER_NODE")
    return None if not counts else min(_per_node(counts))


def _per_node(counts: str) -> list[int]:
    """Slurm's per-node counts, `4` or `2(x3),1`, a count a node."""
    nodes: list[int] = []
    for entry in counts.split(","):
        count, _, repeat = entry.partition("(x")
        nodes += [int(count)] * (int(repeat.rstrip(")")) if repeat else 1)
    return nodes


def refuse_idle_gpus(tasks: int, gpus: int | None, where: str, *, node: int | None = None) -> None:
    """Refuse a Slurm placement of `tasks` tasks a node that leaves a GPU idle or a task with none: a
    node's one task drives every GPU it sees (`dew.training.runtime.prepare_process`), but jax gives each
    of several Slurm tasks the one GPU at its SLURM_LOCALID, so a node running more than one and fewer than
    the `gpus` GPUs its task sees trains on that many, and nothing reports the rest; and a task past the
    node's GPUs (`node`, its allocation's, `slurm_node_gpus`, or those a launch on the node counts) has none
    to open (row 15384). A count unknown (None) or of none (a launch kept off GPUs) refuses nothing: a task
    bound to its own GPU sees one of its node's, which no task count is held to."""
    if gpus and 1 < tasks < gpus:
        raise ValueError(
            f"{where} runs {tasks} tasks on a node of {gpus} GPUs, and jax gives each of several Slurm "
            f"tasks only the GPU at its SLURM_LOCALID, so {gpus - tasks} would sit idle; allocate with "
            f"--ntasks-per-node=1, a task driving every GPU of its node (dew launch's default), or "
            f"--ntasks-per-node={gpus}, a task a GPU")
    if node and tasks > node:
        raise ValueError(
            f"{where} runs {tasks} tasks on a node of {node} GPUs, and jax gives each Slurm task only the "
            f"GPU at its SLURM_LOCALID, so {tasks - node} would have none; allocate with "
            f"--ntasks-per-node={node}, or start it with dew launch --processes-per-host {node}")


def slurm_node_gpus() -> int | None:
    """The GPUs Slurm allocated this node (SLURM_GPUS_ON_NODE), None where it states none."""
    stated = os.environ.get("SLURM_GPUS_ON_NODE")
    return int(stated) if stated else None


STACKS_SIGNAL: signal.Signals | None = getattr(signal, "SIGUSR2", None)
"""The signal on which a rank `dew launch` started writes every thread's Python stack to its standard error
(`dew._faults.answers_stacks`), as its launcher asks when the pool may be stuck
(`dew._cli.launch.StackWatch`); None where the platform has none (Windows), where `import dew` reads this and
no rank answers for its stacks."""

ANSWERS = "dew: stacks on request, pid"
"""What a rank of `dew launch` says once it answers for its stacks (`dew._faults.answers_stacks`), its
pid and its reader's after it, which its launcher asks for them (`dew._cli.launch.StackWatch`)."""

STALLS = "DEW_STALL_SOCKET"
"""The socket a rank of `dew launch` connects its runtime's rendezvous stall records to
(`dew._faults.reports_stalls`, XLA's `XLA_RENDEZVOUS_STALL_FD`): its launcher's own, or on another host the
one the rank's ssh forwards to it (`dew._cli.launch.Process.stall`). A channel apart from the rank's output,
which no line the rank writes reaches (row 19440)."""


@dataclasses.dataclass(frozen=True)
class HostShare:
    """This process's share of its host among its pool's processes there (its kernel's boot), as they stood
    when it joined (`share_host`): `cpus`, its share of the CPUs it is allowed, each over the processes on its
    host allowed that CPU (None where it joined no pool, or its OS keeps no affinity: the CPUs it is allowed
    over `processes`); `processes`, its pool's processes on its host, among which the host's memory is shared;
    and `bound`, each cgroup level that bounds it (a CPU quota's or a memory limit's, by its `level_identity`)
    and how many of those processes it bounds, among which its quota or its limit is shared. A host is sized
    for this share (`dew.data.dataset.Host.current`): eight processes of a node each sized its loading workers
    for the whole node, about 1,670 workers, and the node ran 1.7 TB out of memory (2026-12-02); processes
    pinned to overlapping CPUs, or under one limited parent through cgroups of their own, each sized for the
    whole of what they share (row 15385)."""

    cpus: float | None = None
    processes: int = 1
    bound: Mapping[str, int] = dataclasses.field(default_factory=dict)


SHARE = HostShare()
"""This process's share of its host (`HostShare`): its own whole where it joined no pool, recorded as it joins
one (`share_host`)."""


def sharing_key(root: Path = cgroups.ROOT, membership: Path = cgroups.MEMBERSHIP) -> dict:
    """What bounds a process's CPUs and its memory, as its pool's processes compare it (`shared_by`): its host
    (its kernel's boot id, else its host name), the CPUs it is allowed (None where its OS keeps no
    affinity), and each cgroup level of its own and its ancestors' with a CPU quota or a memory limit."""
    boot = Path("/proc/sys/kernel/random/boot_id")
    host = boot.read_text().strip() if boot.is_file() else socket.gethostname()
    allowed = sorted(os.sched_getaffinity(0)) if sys.platform.startswith("linux") else None
    group = cgroups.own(root, membership)
    quotas = [level_identity(level) for level in cgroups.levels(group, root)
              if cgroups.cpus(level) is not None]
    limits = [level_identity(level) for level, _ in cgroups.memory_limits(root, membership)]
    return {"host": host, "allowed": allowed, "levels": sorted({*quotas, *limits})}


def host_resources(root: Path = cgroups.ROOT, membership: Path = cgroups.MEMBERSHIP,
                   share: HostShare | None = None) -> tuple[int, int]:
    """The CPUs and bytes of memory this process may take of its host, read through the cgroups `membership`
    (/proc/self/cgroup) names it in under `root`, its own and every ancestor of it: a container's limit on a
    parent binds an unlimited child, so each level's CPU quota and the memory its limit leaves
    (`cgroups.memory_limits`, v2's and v1's) bound the host's. Under a memory limit the page cache the kernel
    reclaims first (`inactive_file`) is room, as the kubelet counts a container's working set: a run that has
    read its corpus once holds it in cache, charged to its cgroup, and counting that as taken left room for no
    worker beside it. A level whose charge cannot be read (`cgroups.memory_held`) is bounded by its limit
    alone. Each is this process's share among its pool's processes on its host (`share`, else as it joined
    its pool, `SHARE`): the CPUs it is allowed, each over the processes allowed it; each quota and each limit
    over the processes it bounds; the host's memory over the processes on it; at least one CPU. What a host's
    loading workers (`dew.data.dataset.Host.current`) and its lowering workers
    (`dew.nn.kernels.lowering_workers`) are sized by."""
    import psutil

    share = SHARE if share is None else share
    group = cgroups.own(root, membership)
    cpus = cgroups.allowed_cpus() / share.processes if share.cpus is None else share.cpus
    for level in cgroups.levels(group, root):
        if (quota := cgroups.cpus(level)) is not None:
            cpus = min(cpus, quota / share.bound.get(level_identity(level), 1))
    memory = psutil.virtual_memory().available / share.processes
    for level, limit in cgroups.memory_limits(root, membership):
        left = max(0, limit - (cgroups.memory_held(level) or 0))
        memory = min(memory, left / share.bound.get(level_identity(level), 1))
    return max(1, int(cpus)), int(memory)


def level_identity(level: Path) -> str:
    """A cgroup level as every process on its host names it: its directory's device and inode, which a
    process in a cgroup namespace of its own, seeing its level at another path (/sys/fs/cgroup), shares with
    the others (the review of row 15385: two namespaces' own quotas at one path were counted as one)."""
    held = os.stat(level)
    return f"{held.st_dev}:{held.st_ino}"


def shared_by(mine: Mapping, every: Sequence[Mapping]) -> HostShare:
    """This process's share of its host, its `sharing_key` `mine`, among its pool's every process's, itself
    among them (`every`): each CPU it is allowed over the processes on its host allowed it, and each cgroup
    level bounding it over the processes on its host it bounds."""
    peers = [key for key in every if key["host"] == mine["host"]]
    allowed = mine["allowed"]
    cpus = None if allowed is None else sum(
        1 / sum(1 for key in peers if key["allowed"] is not None and cpu in key["allowed"])
        for cpu in allowed)
    return HostShare(cpus, len(peers),
                     {level: sum(1 for key in peers if level in key["levels"]) for level in mine["levels"]})


_SHARED: list[bool] = []
"""Whether this process has recorded its share of its host (`share_host`), once a process."""


def share_among(mine: Mapping, every: Sequence[Mapping]) -> HostShare:
    """This process's share of its host as its pool recorded it (`share_host`), or, where none has, among the
    processes whose `sharing_key`s are `every`, its own `mine` among them (`shared_by`): those a server spans,
    in a pool JAX's own initialization joined that Dew has not readied."""
    return SHARE if _SHARED else shared_by(mine, every)


def share_host(gathered: Callable[[dict], list[dict]]) -> HostShare:
    """Record this process's share of its host (`SHARE`, `shared_by`), from every process's `sharing_key`,
    which `gathered` takes from every process of the pool in one round
    (`dew._coordination.from_every_process`), called by every process as it joins the pool, or as Dew first
    readies a process of a pool it did not join itself (`share_host_once`)."""
    global SHARE
    mine = sharing_key()
    SHARE = shared_by(mine, gathered(mine))
    _SHARED.append(True)
    if HostShare() != SHARE:
        _log.info("this process shares its host with %d of its pool's processes, itself among them, and "
                  "sizes for its share of its CPUs and of each limit bounding it", SHARE.processes)
    return SHARE


def share_host_once(gathered: Callable[[dict], list[dict]]) -> HostShare:
    """This process's share of its host, recorded where it has not been (`share_host`): a pool JAX's own
    initialization joined (`jax.distributed.initialize` called before Dew) records it as Dew first readies
    its processes, each of which then sizes its loading for its own share, not its host's whole (row
    16179)."""
    return SHARE if _SHARED else share_host(gathered)
