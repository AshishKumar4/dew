"""Process setup that every recipe runs before it builds anything.

Every recipe needs the same setup: the file descriptor limit, the XLA flags,
the compilation cache, the JAX distributed pool, and the environment
variables that wandb and the tokenizers read. So the library does it in
`prepare_process`, and each recipe calls that once at the top of main().
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
import select
import signal
import sys
import threading
import types
from collections.abc import Callable, Iterator
from datetime import datetime
from typing import TYPE_CHECKING

import jax
from jax.experimental import multihost_utils

from dew import communicators
from dew._cache import enable_compilation_cache, persist_compilations
from dew._coordination import (
    broadcast_from_process_zero,
    end_pool_on_failure,
    from_every_process,
    pool_size,
    preemption_service,
)
from dew._devices import (
    DEW_SHARE,
    FRACTIONS,
    apply_xla_flags,
    backend_open,
    cuda_plugin,
    flags_hold,
    flags_set,
    pool_statement,
    preallocate_gpu_pool,
    refuse_cpu_only_jax,
    refuse_unsafe_cublas,
    runtime_started,
    write_share,
    xla_flag,
)
from dew._logging import configure as configure_logging
from dew._pool import (
    PREEMPTED_EXIT,
    joins_pool,
    refuse_idle_gpus,
    runs_on_gpu,
    share_host,
    share_host_once,
    slurm_node_gpus,
    slurm_tasks_here,
)
from dew.clusters import LOCAL_DEVICES, ClusterEnvironment, Joining, Scheduler, detected_environment
from dew.training import faults

_log = logging.getLogger(__name__)

_UNPROVEN: set[str] = set()
"""The run flags a process was told are unproven (`prepare_process`), once each."""

if TYPE_CHECKING:
    from dew.training.tracker import Wandb


EXECUTION_TIMEOUT = "30m"
"""How long one device execution of a process pool may run before XLA ends
its process: the stated bound on a rank that stalls alive.

A rank that stalls without failing, blocked on a read or on a compile that
waits for peers, leaves the other ranks inside a collective or a
communicator's setup. The coordination service knows a process that died (its
heartbeats, `end_pool_on_failure`), not one that is alive and stalled, whose
agent heartbeats on; no GPU backend times that out and no process reports it,
so the pool would hang for ever with every process alive. Each source of such
a stall failing on its own is the cause's fix (row 5402); a data read's
already does (`dew.data.storage.IDLE_SECONDS`). XLA's execution
watchdog ends a process whose execution runs past this, and `dew launch`,
srun or the scheduler then stops the rest. An execution is a whole step or
sampling loop, which can run for minutes, so the bound is generous;
`--xla_gpu_execution_terminate_timeout` in XLA_FLAGS or `xla_flags` sets
another."""


def prepare_process(wandb: Wandb | None = None,
                    multi_host: bool | None = None,
                    xla_flags: str | None = None,
                    compilation_cache_dir: str | None = None,
                    cluster: ClusterEnvironment | None = None) -> None:
    """Set the environment variables and XLA flags, raise the soft file
    descriptor limit, and join the JAX process pool.

    `wandb` is the run's `dew.training.tracker.Wandb`, or None for a run without a
    tracker. Only its offline switch is read, and it has to be read before
    wandb opens a run. `multi_host=True` requires a pool, False never joins
    one, and None joins the pool the environment describes, if any.
    `cluster` is the scheduler that started the run's processes
    (`dew.clusters.ClusterEnvironment`): its pool is joined, whatever
    `multi_host` would detect, and given with multi_host=False it is refused,
    as the two contradict each other. None reads the first of
    `dew.clusters.ENVIRONMENTS` this process runs under, `dew launch`'s first.
    `compilation_cache_dir` names the directory of JAX's persistent
    compilation cache, which a pool across hosts must keep on storage they
    share; without one the process caches under the user's cache directory
    where its pool shares it (`dew._cache.persist_compilations`), and
    JAX_ENABLE_COMPILATION_CACHE=false turns the cache off.

    `xla_flags` reaches XLA through XLA_FLAGS, which XLA parses once per
    runtime it loads, at the first use of its debug options. Flags set here
    before the backend opens are written into XLA_FLAGS, as XLA may not have
    parsed them yet; where `import dew` has loaded jaxlib, it may have, and
    Dew warns that they are unproven (`dew._devices.flags_hold`). Setting
    XLA_FLAGS before the process starts makes them certain, as Dew's command
    line does for a run's `trainer.xla_flags`. Flags asked for after the
    backend opened are refused.
    A state kept on the CPU (`Layout(host=("variables",))`) needs one CPU
    device per local accelerator, which the trainer checks on its own mesh
    (`dew.distributed.host.companion_mesh`).
    """
    if cluster is not None and multi_host is False:
        raise ValueError(f"multi_host=False joins no pool, and the run names {cluster.name!r}'s; drop one")
    environment = cluster if cluster is not None or multi_host is False else detected_environment()
    joins = cluster is not None or joins_pool(multi_host, environment)
    _set_environment(wandb, xla_flags, compilation_cache_dir, joins)
    _raise_limits()
    # Before the pool's join, whose collective may start NCCL's UCX transport (`faults.owned`).
    faults.owned()
    _join_process_pool(environment, joins)
    ready_process()
    _log.info("Number of devices: %s", jax.device_count())


def unprepared(multi_host: bool | None, xla_flags: str | None,
               compilation_cache_dir: str | None) -> list[str]:
    """Which of `prepare_process`'s options a run states that this process does not carry: a flag of
    `xla_flags` XLA_FLAGS did not carry while the backend was closed (`flags_set`), a compilation cache
    JAX keeps elsewhere, a pool it has not joined (`multi_host=True`; False only says never to join one).
    Each acts by the time JAX opens its backend, and `prepare_process` sets none after
    (`_set_environment`), so a run trained in a process no `prepare_process` set up with them would run
    without them."""
    missed = []
    if xla_flags and not flags_set(xla_flags):
        missed.append("xla_flags")
    if compilation_cache_dir and jax.config.jax_compilation_cache_dir != compilation_cache_dir:
        missed.append("compilation_cache_dir")
    if multi_host and not jax.distributed.is_initialized():
        missed.append("multi_host")
    return missed


_POOLED: list[bool] = []
"""Whether this process's pool was decided (`pooled`), by its preparation or its first run."""


def share_pool(share: float) -> None:
    """Hold this process's GPU pool to `share` of each GPU, before its backend opens: a run that leaves the
    rest to another engine on its GPUs (vLLM or SGLang beside the trainer, examples/train_rlvr.py), in
    place of Dew's 95% (`preallocate_gpu_pool`), stated as the run's own (`pool_statement`: `named`). A
    backend already open keeps the pool it took, and is refused here."""
    if not 0 < share <= 1:
        raise ValueError(f"a pool's share of each GPU is in (0, 1], not {share}")
    if backend_open():
        raise RuntimeError("JAX's backend has opened, and its pool is fixed: share the GPU before the "
                           "process's first JAX computation")
    write_share(share, "named")


def pooled(*, joins: bool) -> None:
    """Decide XLA's pool once, before the backend opens: Dew's share written unless the run named a fraction
    (`preallocate_gpu_pool`), sized on a host of several GPUs to leave its communicators room
    (`dew.communicators.sized_pool`) unless the process `joins` a pool of processes, whose communicators
    span hosts. A process whose backend opened first keeps the pool it took, its plans stating it
    (`dew._devices.pool_statement`)."""
    if _POOLED:
        return
    _POOLED.append(True)
    if backend_open():
        if pool_statement()["source"] == "jax":
            _log.warning("JAX's backend opened before Dew sized its GPU pool, so this run's plans are held "
                         "to JAX's 75%% of each GPU; call dew.training.prepare_process() before the "
                         "process's first JAX computation (a key, a model's init), or set %s=%s before it "
                         "starts, for Dew's", FRACTIONS[1], DEW_SHARE)
        return
    preallocate_gpu_pool()
    if not joins:
        communicators.hold(communicators.sized_pool())


def ready_process() -> None:
    """What every Dew run needs of its process and `import dew` leaves alone: its pool decided where nothing
    has (`pooled`: a Trainer's run that opens the backend itself sizes it as `prepare_process` does, one
    that joined a pool of processes itself as a joining process), Dew's
    log handler (`dew._logging.configure`), the persistent compilation cache under the user's cache directory
    (`dew._cache.persist_compilations`), which a run's own directory, a pool whose processes do not
    share it or cannot write it (said once, the run going on uncached), or JAX_ENABLE_COMPILATION_CACHE=false
    leaves alone, and the refusal of a machine with
    an NVIDIA GPU whose JAX opened with none (`dew._devices.refuse_cpu_only_jax`) and of a GPU holding
    tensor memory under a cuBLAS that frees it twice (`dew._devices.refuse_unsafe_cublas`), which open the
    backend, so the cache's flags come first, and then the runtime's handles on each local GPU
    (`dew._devices.runtime_started`); first of all, its fatal signals Python's fault handler's
    (`dew.training.faults.owned`), which a fit's record writes through. `prepare_process` readies the
    process once its flags are set and its pool joined, and `Trainer.fit` readies one no `prepare_process`
    did; each step is idempotent."""
    # Its fatal signals Python's fault handler's before NCCL starts (`faults.owned`).
    faults.owned()
    # A process that joined its pool of processes itself (`jax.distributed.initialize`) joins one.
    pooled(joins=jax.distributed.is_initialized())
    configure_logging()
    persist_compilations()
    refuse_cpu_only_jax()
    refuse_unsafe_cublas()
    # A pool's share of its hosts, whoever joined it: one JAX's own initialization joined records it here.
    if jax.distributed.is_initialized():
        share_host_once(from_every_process)
    # The runtime's handles made on each local GPU before any program is admitted on what its GPUs have
    # free outside XLA's pool (`dew._devices.runtime_started`), which then counts them; none under a trace,
    # each program's admission making those it calls then.
    runtime_started(jax.local_devices())


def _set_environment(wandb: Wandb | None, xla_flags: str | None,
                     compilation_cache_dir: str | None, joins: bool = False) -> None:
    """The env vars wandb and the tokenizers read, the run's XLA flags and
    Dew's defaults beside them, the GPU pool's share sized to leave its
    communicators room (`dew.communicators`, a process that `joins` no pool
    alone), and the compilation cache: everything read before a backend opens."""
    if wandb is not None and wandb.offline:
        os.environ['WANDB_MODE'] = 'offline'
    # HF tokenizers fork a thread pool, and grain's workers fork the process, which deadlocks a pool
    # the parent started; a value the user set is theirs.
    os.environ.setdefault('TOKENIZERS_PARALLELISM', "false")
    if xla_flags and not flags_set(xla_flags):
        if backend_open():
            raise ValueError(f"XLA parsed its flags before JAX's backend opened, and it has: {xla_flags!r} "
                             "would not take effect. Call prepare_process before anything calls JAX, or "
                             "set XLA_FLAGS before the process starts")
        apply_xla_flags(xla_flags)
    if xla_flags and not flags_hold(xla_flags) and xla_flags not in _UNPROVEN:
        _UNPROVEN.add(xla_flags)
        _log.warning("XLA_FLAGS %r cannot be shown to have been set before the process loaded jaxlib, "
                     "whose XLA may have parsed its flags since: they are unproven. Set XLA_FLAGS before "
                     "the process starts, as `dew train` does, to make them certain", xla_flags)
    pooled(joins=joins)
    if compilation_cache_dir:
        enable_compilation_cache(compilation_cache_dir)


_DESCRIPTORS = 65535
"""The open files a run asks room for: data loaders' and checkpoints' descriptors."""


def _raise_limits() -> None:
    """Raise the soft descriptor limit toward `_DESCRIPTORS`, as far as the
    hard limit the process was started with allows. The hard limit, which
    only a privileged process can raise, and a soft limit already higher are
    left as they are. Windows has no RLIMIT_NOFILE to raise (`resource` is
    POSIX's)."""
    if sys.platform == "win32":
        return
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = _DESCRIPTORS if hard == resource.RLIM_INFINITY else min(_DESCRIPTORS, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))


def _join_process_pool(environment: ClusterEnvironment | None, joins: bool) -> None:
    """Join the JAX process pool `environment` describes, where the process `joins` one.

    A scheduler JAX detects joins by JAX's detection of it, named
    (`dew.clusters.Joining.detection`), which derives every fact JAX's way;
    an environment of the user's own states what it knows. `dew launch`
    states its pool whole, and JAX's detection is turned off for it: the
    launcher placed its processes, and a Slurm step around it would otherwise
    pin each to the GPU at SLURM_LOCALID. A process that joins none (no scheduler, no
    coordinator a launcher set) runs alone without asking JAX; every failure
    to join a pool propagates, since a pod run would otherwise continue on
    one host. A Slurm step of one task forms no pool unless the run asks for
    one (`dew._pool.joins_pool`): JAX would still start a pool of that one
    task, at a coordinator named after the node, which a container on the
    node need not resolve. A Slurm step's one task on a node drives every GPU
    it sees, where JAX's detection would give it the one at its SLURM_LOCALID
    alone; one of several tasks on a node takes that one, so a step of more
    than one and fewer than the GPUs its task sees is refused, the others
    sitting idle.
    """
    tasks = slurm_tasks_here()
    slurm = isinstance(environment, Scheduler) and environment.name == "slurm"
    place = environment.place() if slurm and isinstance(environment, Scheduler) else None
    if place is not None and (place.process_count or 0) > 1 and tasks is not None and runs_on_gpu(os.environ):
        # Before joining: a pool whose ranks see GPUs they will not use
        # trains on fewer than it was given, and nothing reports it.
        gpus = communicators.local_gpus()
        refuse_idle_gpus(tasks, None if gpus is None else len(gpus), "this slurm step",
                         node=slurm_node_gpus())
    if not joins:
        return
    joining = joining_of(environment)
    jax.distributed.initialize(
        coordinator_address=joining.coordinator_address, num_processes=joining.process_count,
        process_id=joining.process_id,
        local_device_ids=None if joining.local_device_ids is None else list(joining.local_device_ids),
        cluster_detection_method=joining.detection)
    _joined()


def joining_of(environment: ClusterEnvironment | None) -> Joining:
    """What this process passes `jax.distributed.initialize` to join the pool `environment` describes
    (`Joining`), its environment's own facts: a Slurm task alone on its node with every GPU it opens, by
    JAX's own ordinals, where JAX's detection would pin it to the one at its SLURM_LOCALID (a task a node,
    `dew launch`'s default under Slurm, row 15334), unless JAX_LOCAL_DEVICE_IDS names them."""
    joining = Joining() if environment is None else environment.joining()
    slurm = isinstance(environment, Scheduler) and environment.name == "slurm"
    if slurm and slurm_tasks_here() == 1 and joining.local_device_ids is None \
            and LOCAL_DEVICES not in os.environ and runs_on_gpu(os.environ) \
            and (gpus := communicators.local_gpus()):
        return dataclasses.replace(joining, local_device_ids=gpus)
    return joining


def _joined() -> None:
    """What a process does once it has joined the pool."""
    # Before the backend opens, which can fail on one process of a
    # pool that has formed, a GPU with no memory left for one. The
    # watch leaves through os._exit, past the atexit handlers, which
    # only a peer waiting in a collective justifies; a pool of one
    # process keeps Python's own exit. The count is the pool's as it
    # formed: jax.process_count() would open the backend.
    if pool_size() > 1:
        end_pool_on_failure()
    # XLA parses its flags by the time the backend opens, which the
    # first line below does. The watchdog is the CUDA plugin's, and a TPU
    # host's libtpu need not know its flag.
    if cuda_plugin() and xla_flag("xla_gpu_execution_terminate_timeout") is None:
        apply_xla_flags(f"--xla_gpu_execution_terminate_timeout={EXECUTION_TIMEOUT}")
    _log.info(
        "Joined the JAX process pool: process %s of %s", jax.process_index(), jax.process_count()
    )
    # One collective while the processes are still in lockstep;
    # initialize() returns on every process once the last one has
    # connected. On CPU, collectives rendezvous through the
    # coordinator with a 30 second deadline. Without this the first
    # collective would fall inside orbax's checkpoint-manager barrier
    # in the trainer. By then the processes are as far apart as a
    # wandb init and their model builds, and one that arrives late
    # dies in gloo before the run can report it.
    multihost_utils.sync_global_devices("dew process pool joined")
    # Its share of its host, while every process is in lockstep: what sizes its loading's workers and its
    # pools (`dew.data.dataset.Host.current`).
    share_host(from_every_process)


class Preempted(SystemExit):
    """Raised by `Trainer.fit` when it stops at a preemption notice.

    `step` is the step it stopped at, and `fit` has written that step's
    checkpoint and data position before raising. Uncaught, it ends the
    program with exit status `PREEMPTED_EXIT` and no traceback, as SIGTERM
    itself would have. Run the same program again to resume from the
    checkpoint.
    """

    def __init__(self, step: int):
        super().__init__(PREEMPTED_EXIT)
        self.step = step


class PreemptionNotice:
    """Reports once a step whether a preemption notice has reached the run,
    from its creation until `close`.

    A scheduler stops a job by sending SIGTERM and then SIGKILL after a grace
    period, such as Slurm's KillWait, Kubernetes' termination grace period
    or a spot VM's notice. In a process pool, JAX's preemption service
    receives the SIGTERM; XLA's notifier replaces the signal handler, so the
    process keeps running. The service shares the notice through the
    coordination service, and `reached_preemption_sync_point` picks one step
    that every process agrees on, so the checkpoint written there is
    complete. A process outside any pool has no such service, so the notice
    is SIGTERM itself, which this object catches until `close`. Only the main
    thread can set a signal handler, so a notice created on another thread
    outside a pool leaves SIGTERM's default effect. A pool with the
    preemption service turned off (jax_enable_preemption_service) gets no
    notice, and SIGTERM ends it as usual.
    """

    def __init__(self):
        self._pool = jax.distributed.is_initialized()
        self._signalled = False
        # The notice's checks, each process's in step with its peers': the pool's sync points count
        # them, so a run's cooldown branches ask between their own steps too (`reached`).
        self._asked = 0
        self._reached = False
        self._previous: Callable[[int, types.FrameType | None], object] | int | None = None
        self._installed = False
        # Only the main thread may set a handler; a fit run on another thread
        # keeps the default, as before.
        if not self._pool and threading.current_thread() is threading.main_thread():
            self._previous = signal.signal(signal.SIGTERM, self._caught)
            self._installed = True

    def close(self) -> None:
        """Put back the SIGTERM handler this notice replaced."""
        if self._installed:
            # A handler set outside Python reads back as None, and the
            # default stands in for it.
            signal.signal(signal.SIGTERM, signal.SIG_DFL if self._previous is None else self._previous)
            self._installed = False

    def _caught(self, _signum: int, _frame: types.FrameType | None) -> None:
        self._signalled = True

    def reached(self) -> bool:
        """Return whether to stop here, at this check or at one before it: a notice
        once reached stays reached, a run holding its stop to its update window's
        close (`Trainer.fit`) asking on until then.

        In a pool, that is whether every process agreed to stop at this check,
        the sync point counting each check every process makes in step (each
        step's, and each step of a cooldown branch), so it grows across a
        run however its steps run; a pool without the preemption service
        never stops. A process outside a pool stops once SIGTERM has arrived.
        """
        if not self._reached and not self._pool:
            self._reached = self._signalled
        elif not self._reached and preemption_service():
            self._asked += 1
            self._reached = multihost_utils.reached_preemption_sync_point(self._asked)
        return self._reached


class SignalWake:
    """The main thread's waits on another thread, woken by a signal as by that thread's notice: CPython's
    own mechanism (`signal.set_wakeup_fd`), installed by `fit` from the main thread for its life
    (`installed`).

    CPython runs a signal's Python handler only on the main thread, between bytecodes, and a signal that
    trips as that thread enters a native lock wait leaves the wait blocked, the handler pending: a Ctrl-C
    during a source's restore, which the prefetch worker holds until fit unwinds and asks it to stop,
    never reached fit (rows 5215, 5229; 6 of 200 and 9 of 200 runs before, none after). Here the main
    thread waits in one `select` on a pipe that the C-level handler writes each signal's number to and
    the waited-on thread writes a zero to (`notify`), so a signal however it lands ends the wait and its
    handler runs. A wakeup fd already set, an asyncio loop's, gets every signal's byte as before, each
    forwarded to it as the pipe is read and when the wake is closed (`close`), which puts that fd back."""

    def __init__(self):
        self._read, self._write = os.pipe()
        os.set_blocking(self._read, False)
        os.set_blocking(self._write, False)
        self._previous = signal.set_wakeup_fd(self._write, warn_on_full_buffer=False)
        self._waiting = False
        # poll, which takes any descriptor, where select takes none past FD_SETSIZE and a run raises the
        # descriptor limit far past it (`_raise_limits`).
        self._poll = select.poll()
        self._poll.register(self._read, select.POLLIN)

    def notify(self) -> None:
        """Wake the main thread's wait (`wait`), called holding the condition it waits on: a byte only while
        it waits, so notices never fill the pipe a signal's byte needs room in. A full pipe already holds a
        byte that wakes it."""
        if self._waiting:
            with contextlib.suppress(BlockingIOError):
                os.write(self._write, b"\0")

    def wait(self, condition: threading.Condition, ready: Callable[[], bool]) -> None:
        """Wait, holding `condition`, until `ready()` holds, woken by a notice (`notify`) or a signal, whose
        handler then runs here and may raise."""
        while not ready():
            self._waiting = True
            condition.release()
            try:
                self._poll.poll()
                self._drained()
            finally:
                condition.acquire()
                self._waiting = False

    def _drained(self) -> None:
        """Empty the pipe, each signal's byte forwarded to the wakeup fd set before this one, as CPython's
        own handler writes it: a byte a full fd cannot take is dropped, as CPython drops it."""
        # Read while the pipe holds bytes (`poll` at no wait), so its end is no failure to read.
        while self._poll.poll(0):
            read = os.read(self._read, 512)
            signals = read.replace(b"\0", b"")
            if signals and self._previous != -1:
                with contextlib.suppress(BlockingIOError):
                    os.write(self._previous, signals)

    def close(self) -> None:
        """Put back the wakeup fd this one replaced, the signals it holds forwarded to it."""
        signal.set_wakeup_fd(self._previous)
        self._drained()
        os.close(self._read)
        os.close(self._write)


_WAKES: list[SignalWake] = []


@contextlib.contextmanager
def signal_wake() -> Iterator[None]:
    """A `SignalWake` for the main thread's waits while the block runs (`installed`), closed on every exit;
    on another thread, which no signal's handler runs on, none, and the waits there wait as they do."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    wake = SignalWake()
    _WAKES.append(wake)
    try:
        yield
    finally:
        _WAKES.remove(wake)
        wake.close()


def installed() -> SignalWake | None:
    """The innermost `signal_wake` installed, None where none is."""
    return _WAKES[-1] if _WAKES else None


def run_timestamp() -> str:
    """Return process 0's wall clock as `%Y-%m-%d_%H:%M:%S`, on every process.

    The default run name includes it, and that name is the checkpoint
    directory every process writes into. So a process that read its own
    clock a second later would write into a different directory.
    """
    return broadcast_from_process_zero(datetime.now().strftime("%Y-%m-%d_%H:%M:%S"))


__all__ = ["Preempted", "PreemptionNotice", "prepare_process", "run_timestamp", "unprepared"]
