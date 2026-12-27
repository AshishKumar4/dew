"""A process's readiness, every entry point's before its first backend access (`ready_process`), a trainer's
and a server's alike: its fatal signals Python's fault handler's (`dew._faults.owned`), XLA's GPU pool sized
once (`pooled`), logging, the compilation cache's policy, the refusals of a CPU-only JAX and an unsafe cuBLAS,
and the runtime libraries' handles made outside XLA's pool."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import jax

from dew import _faults, communicators
from dew._cache import persist_compilations
from dew._coordination import from_every_process, pool_size
from dew._devices import (
    DEW_SHARE,
    FRACTIONS,
    backend_open,
    cuda_pool,
    deviceless,
    preallocate_gpu_pool,
    refuse_cpu_only_jax,
)
from dew._logging import configure as configure_logging
from dew._pool import share_host_once
from dew.runtime_calls import refuse_unsafe_cublas, runtime_started

if TYPE_CHECKING:
    from jaxlib._jax import Device

_log = logging.getLogger(__name__)

_POOLED: list[bool] = []
"""Whether this process's pool was decided (`pooled`), by its preparation or its first run."""


def pooled(*, joins: bool) -> None:
    """Decide XLA's pool once, before the backend opens: Dew's share written unless the run named a fraction
    (`preallocate_gpu_pool`). A joining process sizes its own devices once distributed initialization
    sets jax_cuda_visible_devices, before asking the backend for any devices."""
    if joins and not jax.distributed.is_initialized():
        return
    if _POOLED:
        return
    _POOLED.append(True)
    if pool_size() == 1:
        # A process alone bootstraps its devices' NCCL communicators over loopback, its pool's sizing among
        # them: NCCL's own pick can be a link-local interface (a BMC's USB LAN) whose accept never returns.
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
    if backend_open():
        from jax.extend.backend import backends

        # Any backend the process opened, its default or not: a run's mesh may name either's devices.
        if "cuda" in backends() and cuda_pool()["source"] == "jax":
            _log.warning("JAX's backend opened before Dew sized its GPU pool, so this run's plans are held "
                         "to JAX's 75%% of each GPU; call dew.training.prepare_process() before the "
                         "process's first JAX computation (a key, a model's init), or set %s=%s before it "
                         "starts, for Dew's", FRACTIONS[1], DEW_SHARE)
        return
    preallocate_gpu_pool()
    communicators.hold(communicators.sized_pool(processes=pool_size()))


def ready_process(on: Callable[[], Iterable[Device]] = jax.devices) -> None:
    """Settle device memory and cache policy before the first backend access. Safe to call again when
    entering fit on a process that has already joined its pool."""
    # Its fatal signals Python's fault handler's before NCCL starts (`dew._faults.owned`).
    _faults.owned()
    # A process that joined its pool of processes itself (`jax.distributed.initialize`) joins one.
    pooled(joins=jax.distributed.is_initialized())
    configure_logging()
    persist_compilations()
    refuse_cpu_only_jax()
    # Resolve placements after pool setup. A compile-only topology runs no libraries here.
    devices = [device for device in on() if not deviceless(device)]
    refuse_unsafe_cublas(devices)
    # A pool's share of its hosts, whoever joined it: one JAX's own initialization joined records it here.
    if jax.distributed.is_initialized():
        share_host_once(from_every_process)
    # The runtime's handles made on each local GPU before any program is admitted on what its GPUs have
    # free outside XLA's pool (`dew.runtime_calls.runtime_started`), which then counts them; none under a
    # trace, each program's admission making those it calls then.
    runtime_started(devices)
