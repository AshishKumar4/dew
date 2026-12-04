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
import subprocess
from collections.abc import Mapping, Sequence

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
    one reading of it (`runs_on_gpu`, `_devices.opens_tpu`, `communicators.needs_of`, row 12083)."""
    return frozenset(name.strip() for name in (platforms or "").split(",") if name.strip())


def runs_on_gpu(env: Mapping[str, str]) -> bool:
    """Whether `env` leaves jax the GPUs: JAX_PLATFORMS unset or naming them,
    and CUDA_VISIBLE_DEVICES, where set, naming some (empty or -1 hides all)."""
    named = named_platforms(env.get("JAX_PLATFORMS"))
    visible = env.get("CUDA_VISIBLE_DEVICES")
    hidden = visible is not None and visible.strip() in ("", "-1")
    return not hidden and (not named or bool(named & {"cuda", "gpu"}))


def answered(argv: Sequence[str], timeout: float = 60) -> str | None:
    """What `argv` (an nvidia-smi query, or one over ssh) printed, or None
    where it did not answer: missing, failing, or not done within `timeout`
    seconds, as over ssh a host whose non-interactive PATH lacks it, or that
    cannot be reached, gives. Each failure is logged at debug level."""
    try:
        found = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as failure:
        _log.debug("%s did not answer: %s", " ".join(argv), failure)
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
        _log.debug("no CUDA driver library loads: %s", error)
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
    if counts is None:
        return None
    nodes: list[int] = []
    for entry in counts.split(","):
        count, _, repeat = entry.partition("(x")
        nodes += [int(count)] * (int(repeat.rstrip(")")) if repeat else 1)
    return nodes[int(os.environ.get("SLURM_NODEID", "0"))]


def refuse_idle_gpus(tasks: int, gpus: int | None, where: str) -> None:
    """Refuse a Slurm placement of `tasks` tasks on a node of `gpus` GPUs
    that leaves some idle: jax gives each Slurm task the one GPU at its
    SLURM_LOCALID, so a node running fewer tasks than it has GPUs trains on
    that many, and nothing reports the rest. A node whose GPUs could not be
    counted (None) is not refused."""
    if gpus is not None and 0 < tasks < gpus:
        raise ValueError(
            f"{where} runs {tasks} task{'s' if tasks > 1 else ''} on a node of {gpus} GPUs, and jax "
            f"gives each Slurm task only the GPU at its SLURM_LOCALID, so {gpus - tasks} would sit "
            f"idle; allocate with --ntasks-per-node={gpus}, or start it with "
            f"dew launch --processes-per-host {gpus}")


STACKS_SIGNAL = signal.SIGUSR2
"""The signal on which a rank `dew launch` started writes every thread's Python stack to its standard error
(`dew.training.faults.answers_stacks`), as its launcher asks when the pool may be stuck
(`dew._cli.launch.StackWatch`)."""

ANSWERS = "dew: stacks on request, pid"
"""What a rank of `dew launch` says once it answers for its stacks (`dew.training.faults.answers_stacks`), its
pid and its reader's after it, which its launcher asks for them (`dew._cli.launch.StackWatch`)."""
