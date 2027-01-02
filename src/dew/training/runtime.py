"""Process setup that every recipe runs before it builds anything.

Every recipe needs the same setup: the file descriptor limit, the XLA flags,
the compilation cache, the JAX distributed pool, and the environment
variables that wandb and the tokenizers read. So the library does it in
`prepare_process`, and each recipe calls that once at the top of main().
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import logging
import os
import resource
import signal
import threading
import types
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from datetime import datetime
from typing import TYPE_CHECKING

import jax
from jax.experimental import multihost_utils

from dew import _faults, communicators
from dew._cache import enable_compilation_cache, untraced
from dew._coordination import (
    broadcast_from_process_zero,
    end_pool_on_failure,
    participants,
    pool_size,
    preemption_service,
)
from dew._devices import (
    apply_xla_flags,
    backend_open,
    cuda_plugin,
    flags_hold,
    flags_set,
    platform_env,
    write_share,
    xla_flag,
)
from dew._interrupts import interrupts_held, interrupts_let
from dew._pool import (
    PREEMPTED_EXIT,
    joins_pool,
    refuse_idle_gpus,
    runs_on_gpu,
    slurm_node_gpus,
    slurm_tasks_here,
)
from dew._process import pooled, ready_process
from dew._records import scoped
from dew._waits import wake_installed
from dew.clusters import LOCAL_DEVICES, ClusterEnvironment, Joining, Scheduler, detected_environment

_log = logging.getLogger(__name__)

_UNPROVEN: set[str] = set()
"""The run flags a process was told are unproven (`prepare_process`), once each."""

if TYPE_CHECKING:
    from dew.training.tracker import Wandb


EXECUTION_TIMEOUT = "30m"
"""Default timeout for XLA:GPU dispatch and device completion in a process pool.

A rank that stalls without failing, blocked on a read or on a compile that
waits for peers, leaves the other ranks inside a collective or a
communicator's setup. The coordination service knows a process that died (its
heartbeats, `end_pool_on_failure`), not one that is alive and stalled, whose
agent heartbeats on. Without the execution bounds the pool could hang with
every process alive. Each source of such
a stall failing on its own is the cause's fix (row 5402); a data read's
already does (`dew.data.storage.IDLE_SECONDS`). XLA's execution
watchdogs end a process stuck dispatching work or waiting for the GPU, and
`dew launch`, srun or the scheduler then stops the rest. A step or sampling
loop can run for minutes. `--xla_gpu_execution_terminate_timeout` sets both
bounds unless the run sets `--xla_gpu_device_execution_terminate_timeout`
independently."""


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
    # Before the pool's join, whose collective may start NCCL's UCX transport (`dew._faults.owned`).
    _faults.owned()
    _join_process_pool(environment, joins)
    ready_process()
    if joins:
        # This barrier compiles a multi-process program. Agree the cache policy first, even if a
        # rank already enabled read votes through its own compilation_cache_dir. Meet while ranks
        # are together, before model and tracker setup can put them past Gloo's rendezvous deadline.
        communicators.joined(lambda: multihost_utils.sync_global_devices("dew process pool joined"))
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
    left as they are."""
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
    if (place is not None and (place.process_count or 0) > 1 and tasks is not None
            and runs_on_gpu(platform_env())):
        # Before joining: a pool whose ranks see GPUs they will not use
        # trains on fewer than it was given, and nothing reports it.
        gpus = communicators.local_gpus()
        refuse_idle_gpus(tasks, None if gpus is None else len(gpus), "this slurm step",
                         node=slurm_node_gpus())
    if not joins:
        return
    # XLA releases its host watchdog once dispatch finishes. A collective
    # already enqueued on a GPU can still wait forever for a stalled rank.
    if cuda_plugin():
        timeout = xla_flag("xla_gpu_execution_terminate_timeout")
        if timeout is None:
            timeout = EXECUTION_TIMEOUT
            apply_xla_flags(f"--xla_gpu_execution_terminate_timeout={timeout}")
        if xla_flag("xla_gpu_device_execution_terminate_timeout") is None:
            apply_xla_flags(f"--xla_gpu_device_execution_terminate_timeout={timeout}")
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
            and LOCAL_DEVICES not in os.environ and runs_on_gpu(platform_env()) \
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
    pooled(joins=True)
    _log.info(
        "Joined the JAX process pool: process %s of %s", jax.process_index(), jax.process_count()
    )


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


_STARTING: contextvars.ContextVar[PreemptionNotice | None] = untraced(contextvars.ContextVar(
    "dew_starting_notice", default=None))
"""The preemption notice of the fit whose start is planning and compiling its programs (`starting`), which no
trace reads to make its program (`dew._cache.untraced`): held in a trace's key, each process's notice made
every step its start traces another, and none a pool's first process kept was taken."""


class StartupPreempted(Exception):
    """A fit's start stopped at its preemption notice between two programs it plans (`stopping_point`)."""


def starting(notice: PreemptionNotice) -> contextlib.AbstractContextManager[None]:
    """Within the block, a fit's start, whose planning stops at `notice` (`stopping_point`)."""
    return scoped(_STARTING, notice)


def stopping_point() -> None:
    """A point between the programs a fit's start plans and compiles (each candidate its search asks, before
    it compiles, and the start's end, past its last: `FitRun.noticed_start`), which every process of its pool
    passes alike: raises `StartupPreempted` where the fit's preemption notice stops it here
    (`PreemptionNotice.reached`, agreed over the pool), its compiles' programs dropped and nothing trained, so
    the checkpoint it started from is its latest complete state; nothing outside a fit's start. A start held
    past its grace period compiled candidates nobody would run."""
    notice = _STARTING.get()
    if notice is not None and notice.reached():
        raise StartupPreempted


@contextlib.contextmanager
def signal_wake() -> Iterator[None]:
    """A fit's interrupts and its waits' wake: the block runs with interrupts held (`interrupts_held`), let in
    where it waits (a `SignalWake`'s poll, which its main thread's waits on another thread wait in,
    `installed`, and every `interrupts_let` within: a compile, a restore's wait, `waited`, a checkpoint's
    write) and between its updates (`interrupts_landed`). From Python 3.14 one landing past any lock's taking
    or any block's opening the fit makes, before its release was armed, left it taken: its cleanup, or the
    next fit, waited on it for ever (row 20864). The wake is made, installed and closed on every exit, held;
    on another thread, which no signal's handler runs on, none, and the waits there wait as they do.

    A fit of more than one process holds them firm: no wait, compile or write within lets one
    in, a process's compile of a pool's program and its collectives among them, which its peers wait in for
    it, and one lands only where the pool agrees it, in a read it agrees or between its steps
    (`interrupts_landed`, `_fit.FitRun.boundary`; the review of row 20864's head: one held through an
    evaluation's vote landed in the compile past it, and its peer waited in that compile)."""
    with interrupts_held() as firmly:
        if len(participants()) > 1:
            firmly()
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        with wake_installed():
            yield


def waited[T](future: Future[T]) -> T:
    """`future`'s result, waited for with interrupts let in (`interrupts_let`): a fit holds them
    (`signal_wake`), and its state's restore may take minutes."""
    return interrupts_let(future.result)


def run_timestamp() -> str:
    """Return process 0's wall clock as `%Y-%m-%d_%H:%M:%S`, on every process.

    The default run name includes it, and that name is the checkpoint
    directory every process writes into. So a process that read its own
    clock a second later would write into a different directory.
    """
    return broadcast_from_process_zero(datetime.now().strftime("%Y-%m-%d_%H:%M:%S"))


__all__ = ["Preempted", "PreemptionNotice", "prepare_process", "run_timestamp", "unprepared"]
