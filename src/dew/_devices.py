"""The extra XLA flags a run hands to XLA, and what the CUDA driver says of a
GPU.

XLA parses XLA_FLAGS once per runtime it loads (jaxlib's, the CUDA plugin's),
at the first use of its debug options, which can come before any backend opens
(a compile-only topology's compile options). None parses before the process
loads jaxlib, so a run's flags hold for certain where XLA_FLAGS carries them
by then (`flags_hold`). `import dew` imports this module, which writes Dew's
own flags, before anything it imports loads jaxlib.
"""

import ctypes
import dataclasses
import functools
import importlib.util
import logging
import os
import re
import shutil
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from dew import _environment, _pool, _xla_flags
from dew._builds import (
    CUDA_BUILDS,
    LEAST_CUBLAS_BESIDE_TENSOR_MEMORY,
    PACKAGE_INDEX,
    QUERY,
    listed_gpus,
    newest_build,
    runs_on,
)
from dew._pool import answered, cuda_driver, named_platforms, runs_on_gpu
from dew._records import JSON

if TYPE_CHECKING:
    # Imported lazily at run time: `import dew` imports this module before anything loads jaxlib.
    import jax
    from jaxlib._jax import Device

_log = logging.getLogger(__name__)
_late_policy_warned = False


def apply_xla_flags(flags: str | None) -> None:
    """Append flags to XLA_FLAGS, which XLA parses at its first use of its debug options.

    The flags are appended because the environment may already carry some
    (CI sets the host device count). Certain only before the process loads
    jaxlib (`flags_hold`); `dew.training.prepare_process` calls it before the
    backend opens.
    """
    if not flags:
        return
    os.environ['XLA_FLAGS'] = _xla_flags.appended(os.environ.get('XLA_FLAGS', ''), flags)
    _seen()


_UNPARSED: str | None = None
"""XLA_FLAGS as Dew last saw or set them before the process loaded jaxlib, None where it had loaded it
before Dew was imported: flags they carry hold for every runtime XLA loads, provided nothing rewrites
XLA_FLAGS without them after."""

_UNOPENED: str | None = None
"""XLA_FLAGS as Dew last saw or set them while JAX's backend was closed, None where it had opened before
Dew was imported: flags a backend that opened since may have read."""


def _seen() -> None:
    """Record XLA_FLAGS where no XLA runtime can have parsed them yet (`_UNPARSED`) and where no backend
    has opened (`_UNOPENED`), as the flags XLA reads (`_xla_flags.inline`): XLA_FLAGS naming a file of flags
    is set to the file's flags here, read once, so a runtime loaded later reads the flags recorded, whatever
    the file says by then. Where a backend has opened and jaxlib loaded, neither record can change: nothing
    is read."""
    global _UNPARSED, _UNOPENED
    unparsed, unopened = "jaxlib" not in sys.modules, not backend_open()
    if not (unparsed or unopened):
        return
    given = os.environ.get('XLA_FLAGS', '')
    flags = _xla_flags.inline(given)
    if _xla_flags.names_file(given):
        os.environ['XLA_FLAGS'] = flags
    if unparsed:
        _UNPARSED = flags
    if unopened:
        _UNOPENED = flags


def flags_hold(flags: str) -> bool:
    """Whether every flag of `flags` holds for each runtime XLA loads: carried by XLA_FLAGS while the
    process has not loaded jaxlib, or as Dew last saw them before it did (`_UNPARSED`); each flag's
    occurrences read in order as XLA reads them (`_carries`), a bare flag's 'true'. A flag set after jaxlib
    loaded is unproven: XLA may have parsed its flags before, with no public way to tell. Flags that held stay
    certain while nothing rewrites XLA_FLAGS without them before a runtime XLA loads later parses them."""
    parsed = os.environ.get('XLA_FLAGS', '') if "jaxlib" not in sys.modules else _UNPARSED
    return parsed is not None and _carries(parsed, flags)


def flags_set(flags: str) -> bool:
    """Whether XLA_FLAGS carried every flag of `flags` while JAX's backend was closed: now, while it is,
    recorded as Dew saw them (`_seen`), or as Dew last saw or set them before it opened (`_UNOPENED`). A
    backend that opened since may have read them, which `flags_hold` proves where XLA_FLAGS carried them
    before jaxlib loaded."""
    if not backend_open():
        _seen()
    return _UNOPENED is not None and _carries(_UNOPENED, flags)


def hold_xla_flags(flags: str | None) -> None:
    """Make every flag of `flags` hold for each runtime XLA loads (`flags_hold`): where one does not, run
    the process again from its start (`sys.orig_argv`) with XLA_FLAGS carrying them, which its `import dew`
    then sees before anything loads jaxlib. Dew's command line does, as its `import dew` loads jaxlib
    before it reads a run's flags. A process that loaded jaxlib before Dew would load it first again, and
    goes on as it is."""
    if not flags or flags_hold(flags) or _UNPARSED is None:
        return
    held = _xla_flags.appended(os.environ.get('XLA_FLAGS', ''), flags)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, sys.orig_argv, {**os.environ, 'XLA_FLAGS': held})


def _carries(loaded: str, flags: str) -> bool:
    """Whether the XLA_FLAGS `loaded` carry every flag of `flags`, both read as XLA reads them
    (`dew._xla_flags`): each flag's occurrences in `flags`, in order, the last of its occurrences in
    `loaded`. XLA applies a flag's occurrences in turn (a list flag's `+X` and `-X` amend what came before,
    `xla_backend_extra_options` merges them), so a flag's last value alone proves nothing: `flags` asking
    `=FUSION,CUBLAS` then `=-CUBLAS` hold no setting `loaded`'s lone `=-CUBLAS` makes (row 15451). Applied
    again after the same occurrences, they change nothing."""
    asked, carried = _occurrences(flags), _occurrences(loaded)
    return all(carried.get(name, [])[len(carried.get(name, [])) - len(values):] == values
               for name, values in asked.items())


def _occurrences(flags: str) -> dict[str, list[str]]:
    """Each flag `flags` names, its values in the order XLA reads them (`dew._xla_flags.value`)."""
    occurrences: dict[str, list[str]] = {}
    for name, span in _xla_flags.spans(flags):
        if name:
            occurrences.setdefault(name, []).append(_xla_flags.value(name, span))
    return occurrences


def deviceless(device) -> bool:
    """Whether `device` is a compile-only target, no device of a running backend: one of a topology JAX
    compiles for without a device (`compile_only_runtime`, `jax.experimental.topologies`)."""
    return device.client.runtime_type == "compile_only_runtime"


def _lowering_target(device) -> tuple[str | None, str | None]:
    """JAX lowering platform and, only for CUDA, its numeric compute capability.

    This is the PJRT boundary: concrete devices have a client; abstract devices do not.
    Both can carry a backend-specific architecture: CUDA's ``major.minor`` or ROCm's ``gfx...``.
    A generic GPU with neither fact has no identified lowering platform.
    """
    platform = device.platform
    if platform not in ('gpu', 'cuda'):
        return platform, None
    if platform == 'gpu':
        version = str(getattr(getattr(device, 'client', None), 'platform_version', '')).lower()
        if 'rocm' in version:
            return 'rocm', None
        if 'oneapi' in version or 'sycl' in version:
            return 'oneapi', None
        platform = 'cuda' if 'cuda' in version else None
    arch = getattr(device, 'compute_capability', None)
    if isinstance(arch, str) and re.fullmatch(r'[0-9]+\.[0-9]+', arch):
        return 'cuda', arch
    if platform is None and ((isinstance(arch, str) and arch.startswith('gfx'))
                             or device.device_kind.startswith('gfx')):
        return 'rocm', None
    return platform, None

def xla_flag(name: str) -> str | None:
    """The value `--<name>` carries in XLA_FLAGS, or None when it is absent.

    A bare `--<name>` reads as 'true' and the last occurrence wins, which is
    how XLA's own parser resolves a repeated flag. XLA parses the variable
    once, so this reports what the run asked for, not what a live backend was
    built with (`flags_hold`).
    """
    return _flag(os.environ.get('XLA_FLAGS', ''), name)


def run_flag(name: str) -> str | None:
    """The value the run itself names for `--<name>` in XLA_FLAGS (`xla_flag`), None where it names none or
    holds the setting `keep_roundings` appended there (`APPLIED`, inherited by a process `import dew`
    started): an option a program's compiler options may take over
    (`dew.nn.kernels.options.compiler_options`), where a flag the run named wins, though it is Dew's own
    value."""
    value = xla_flag(name)
    policy = _POLICY.get(name)
    applied = (name in (_environment.read(APPLIED) or "").split() and policy is not None
               and _flag(policy, name) == value)
    return None if value is None or applied else value


def _flag(flags: str, name: str) -> str | None:
    """The value `--<name>` carries in `flags`, as `xla_flag` reads it: as XLA does (`dew._xla_flags`), a
    quoted value naming another flag no flag of its own."""
    return _xla_flags.flag(flags, name)


def keep_roundings() -> None:
    """Keep declared narrow-dtype roundings, and XLA:CPU's own dot products, unless the caller names
    XLA's policy for either (`_POLICY`, each setting's reason beside it).

    `import dew` applies both before anything it imports loads jaxlib, before
    which XLA parses no flag (`flags_hold`). In an already-used notebook,
    restart with `XLA_FLAGS` naming both set before importing JAX.
    """
    global _late_policy_warned
    if backend_open():
        if not _late_policy_warned:
            _late_policy_warned = True
            _log.warning(
                "Dew was imported after the JAX backend opened; its numerical policy cannot take effect. "
                "Restart with XLA_FLAGS='%s' set before importing JAX.", " ".join(_POLICY.values()))
        return
    for name, setting in _POLICY.items():
        if xla_flag(name) is None:
            apply_xla_flags(setting)
            os.environ[APPLIED] = " ".join(sorted({*(_environment.read(APPLIED) or "").split(), name}))


# Dew's two departures from XLA's defaults on every platform, each applied by `keep_roundings` only where
# the run names no value of its own. Fusion must not normalize an unrounded fp32 value where the program
# produces a bf16 sum. XLA:CPU's YNNPACK route for a single dot (`individual_dot`, which JAX 0.12.1's XLA
# widened to matrix-vector products) sums measurably further from float64 than an fp32 reference does
# where XLA's own dot holds Dew's accuracy: that route is out, every other YNNPACK fusion kept.
_POLICY = {
    "xla_allow_excess_precision": "--xla_allow_excess_precision=false",
    "xla_cpu_experimental_ynn_fusion_type": "--xla_cpu_experimental_ynn_fusion_type=-individual_dot",
}
APPLIED = "DEW_XLA_POLICY_APPLIED"
"""The names of the `_POLICY` flags `keep_roundings` appended to XLA_FLAGS itself, in the environment its
process's children inherit with them: which of XLA_FLAGS' settings are Dew's defaults (`run_flag`), and which
the run named, a caller's though it names Dew's value."""


def backend_open() -> bool:
    """Whether JAX's backend has opened, after which XLA reads no flag or pool setting again."""
    # Private JAX query pinned by jax<0.11.3; the fresh-process late-import
    # test covers this path without opening a backend just to inspect it.
    bridge = sys.modules.get("jax._src.xla_bridge")
    return bridge is not None and bridge.backends_are_initialized()


def _gpu_default(name: str, assignment: str) -> None:
    """Pass XLA's GPU compiler `assignment` (`--name=value`) before the backend opens, unless the run
    named `name` or a TPU opens (`opens_tpu`): libtpu reads XLA_FLAGS too, and its LLVM, which has no NVPTX
    backend, exits the process on an NVPTX option as it compiles a host-offloaded step (row 12017)."""
    if not backend_open() and cuda_plugin() and not opens_tpu() and xla_flag(name) is None:
        apply_xla_flags(assignment)


def opens_tpu() -> bool:
    """Whether this process's JAX backend will be a TPU's: its platforms name `tpu` (JAX's live
    `jax_platforms` where JAX is imported, a program's update of it before the backend opens among them, row
    12070; else JAX_PLATFORMS, which JAX reads as it imports), or name none on a Cloud TPU VM
    (`cloud_tpu_vm`), where JAX opens the TPU. A CPU process compiling for compile-only GPUs opens none."""
    from dew.clusters import cloud_tpu_vm

    jax = sys.modules.get("jax")
    named = named_platforms(jax.config.jax_platforms if jax is not None else os.environ.get("JAX_PLATFORMS"))
    return "tpu" in named if named else cloud_tpu_vm(os.environ)


def unpartition_gpu_pool() -> None:
    """Turn off XLA's spatial partitioning of a preallocated GPU pool,
    unless the run named it.

    There a step's temporaries can lose their block between steps
    (`dew.training.memory.strands_temporaries`). The partitioning lets the
    pool's upper end hold XLA's collective memory space
    (xla/pjrt/gpu/se_gpu_pjrt_client.cc, `GetStreamExecutorGpuDeviceAllocator`
    at openxla/xla 91888df, the commit jax 0.11.2 builds), which a buffer
    takes only for NCCL user or symmetric buffers, a one-shot ragged
    all-to-all or a Mosaic kernel's symmetric operand
    (xla/service/gpu/gpu_memory_space_assignment.cc); Dew asks for none of
    them. With it off XLA serves that space from an allocator of its own, and
    steps ran as fast on an A100 (a DiT and a decoder alike).

    `import dew` applies it before the process's first JAX computation, as it
    does `keep_roundings`, so a Trainer built without `prepare_process` (a
    notebook, a tool) gets it too. With the partitioning on, the fit check
    holds room for a step's temporaries twice, and a model whose step fits
    beside one copy of them tiled its head where it need not, slower a step
    (docs/performance.md)."""
    _gpu_default("xla_gpu_enable_allocator_spatial_partitioning",
                 "--xla_gpu_enable_allocator_spatial_partitioning=false")


ASYNC_DISPATCH = "PJRT_GPU_ENABLE_ASYNC_DISPATCH"
"""XLA's GPU client's switch, read as it opens: "1" runs each call's work from a thread of the client's own,
anything else from the calling thread (xla/pjrt/gpu/se_gpu_pjrt_client.cc)."""


def dispatch_asynchronously() -> None:
    """Have XLA's GPU client run each call's work from a thread of its own (`ASYNC_DISPATCH`), unless the run
    set the switch itself or the backend has opened; only XLA's GPU client reads it.

    From the calling thread, a call returns only once its program has run as far as its last host-synced
    command (a conditional's predicate, a loop's trip count read back), and a training step's program holds
    them to its end: its host work between one call and the next (its arrays released, the next call's
    arguments gathered) then ran with the GPU idle, at each microbatch's start, where from the client's
    thread it runs while the GPU computes the call before. An error a call's run meets surfaces at the next
    wait on its outputs: a training step's first run is waited for where it is made (`Trainer`'s, and an
    admitted executable's, `dew.communicators.called`), another call's where a later one waits. `import dew`
    sets it before the backend opens, as `unpartition_gpu_pool`."""
    if not backend_open():
        os.environ.setdefault(ASYNC_DISPATCH, "1")


MULTI_GPU_GRAPHED = "--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUDNN"
"""XLA's commands a process of more than one GPU graphs (`graph_multi_gpu`): those each executable records
as it first initializes, before its GPUs' rendezvous (XLA's `RendezvousAfterInitialization`), none that
asks a run of its own first (`requires_warmup`: a custom call's, a collective's, a convolution's), whose
graph is recorded and instantiated at a later run, under no rendezvous."""


def graph_multi_gpu() -> None:
    """Graph only the commands an executable records before its GPUs' rendezvous (`MULTI_GPU_GRAPHED`) in a
    process that drives more than one GPU, unless the run named which commands XLA graphs
    (`--xla_gpu_enable_command_buffer`); a process of one GPU keeps XLA's.

    In one process driving two H100s a sharded model's first validation never ended: as its scores' program
    first ran, both GPUs' host threads were in `cuGraphInstantiateWithFlags`, one spinning with its GPU busy,
    the other waiting on the CUDA driver's lock (row 12714). XLA records a command buffer as its executable
    first initializes and then joins its GPUs' rendezvous, so no GPU instantiates a graph while another runs
    NCCL kernels, except a buffer holding a command that asks a run of its own first (a custom call, a
    collective, a convolution), which runs as thunks, then records and instantiates at a later run with no
    rendezvous: each configuration that hung graphed custom calls. `import dew` sets it before the backend
    opens, as `unpartition_gpu_pool`."""
    if backend_open() or not cuda_plugin():
        return
    if multi_gpu_graphs_held(os.environ, _pool.local_gpus):
        _gpu_default("xla_gpu_enable_command_buffer", MULTI_GPU_GRAPHED)


def multi_gpu_graphs_held(env: Mapping[str, str],
                          opens: Callable[[str, Mapping[str, str]], tuple[int, ...] | None]) -> bool:
    """Whether a CUDA process of environment `env` graphs only `MULTI_GPU_GRAPHED` (`graph_multi_gpu`): its
    XLA_FLAGS name no commands to graph, and it may open more than one GPU, those `opens` counts as its
    restriction already stands (`dew._pool.local_gpus`: its CUDA_VISIBLE_DEVICES, else every GPU its driver
    counts; None uncounted). A place a pool would pin it to (`dew launch`'s JAX_LOCAL_DEVICE_IDS, a Slurm
    task's local rank) narrows nothing: the process takes it only where it joins its pool, which a one-task
    Slurm step and a run stating `multi_host=False` do not, and a process that opens two GPUs alone hung (row
    12761's review)."""
    if _flag(env.get("XLA_FLAGS", ""), "xla_gpu_enable_command_buffer") is not None:
        return False
    gpus = opens(_pool.ALL_GPUS, env)
    return gpus is not None and len(gpus) > 1


def backend_option(name: str) -> str | None:
    """The value XLA's backend option `name` takes in this process's XLA_FLAGS
    (`_xla_flags.backend_option`)."""
    return _xla_flags.backend_option(os.environ.get("XLA_FLAGS", ""), name)


FRACTIONS = ("XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION")
"""The environment variables JAX reads a GPU pool's share from, its current name first; it refuses a run
that sets both (jaxlib's `xla_client.generate_pjrt_gpu_plugin_options`)."""

DEW_SHARE, JAX_SHARE = 0.95, 0.75
"""The share of each GPU XLA's pool takes as Dew prepares a process (`preallocate_gpu_pool`), and as JAX
takes it where nothing writes a fraction (docs.jax.dev, gpu_memory_allocation): a process whose backend
opened before Dew prepared it."""

WRITTEN = "DEW_POOL_WRITTEN"
"""The environment variable naming the fraction Dew wrote and what wrote it (`write_share`), as `share:by`:
`dew`, its own share, `sized`, lowered to leave the host's communicators room
(`dew.communicators.sized_pool`), or `named`, the run's own (`dew.training.share_pool`). In the
environment, so a process started from one Dew prepared (a data worker, a launcher's child) inherits it
beside the fraction, which it states as what wrote it (`pool_statement`)."""


def allocator() -> str:
    """The GPU allocator this process's backend will take, as JAX reads it (`XLA_PYTHON_CLIENT_ALLOCATOR`):
    `default` or `bfc`, XLA's own pool, or `platform`, which holds none."""
    return os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR", "default").lower()


def write_share(share: float, by: str) -> None:
    """Write `share` as the pool's fraction this process's backend will read, and what wrote it
    (`WRITTEN`)."""
    os.environ[fraction_name()] = str(share)
    os.environ[WRITTEN] = f"{share}:{by}"


def pool_statement() -> dict[str, JSON]:
    """The pool's share this process planned against and its source, which a plan records: `named`, a
    fraction the run named; `dew` or `sized`, Dew's share written as Dew prepared the process
    (`write_share`); `jax`, JAX's default, where the backend opened before anything wrote one; `platform`,
    the platform's allocator, which holds no pool and no share; and a process without JAX's CUDA plugin
    (a TPU's, a CPU's, ROCm's), whose devices hold no such share, its platform's name."""
    if not cuda_plugin():
        import jax

        return {"share": None, "source": jax.default_backend()}
    if allocator() == "platform":
        return {"share": None, "source": "platform"}
    named = next((os.environ[name] for name in FRACTIONS if name in os.environ), None)
    if named is None:
        return {"share": JAX_SHARE, "source": "jax"}
    share, _, by = (_environment.read(WRITTEN) or "").partition(":")
    return {"share": float(named), "source": by if share == named else "named"}


def fraction_name() -> str:
    """The variable this run names its pool's share by (`FRACTIONS`), the deprecated one where it names
    none, as Dew's own share is written (`preallocate_gpu_pool`)."""
    return next((name for name in FRACTIONS if name in os.environ), FRACTIONS[1])


def pool_share() -> float:
    """The share of each GPU XLA's allocator is limited to as this run names it, the limit a GPU's
    `bytes_limit` states (its memory times this, `CreateBFCAllocator`'s memory fraction): its fraction
    where it names one (`fraction_name`); Dew's own where it names none, as a prepared training process
    takes it (`preallocate_gpu_pool`), its preallocation or allocator named or not. The platform's
    allocator holds no pool, so no share, and is refused (`pool_statement` says so). This process's own
    GPUs read it (`allocator_limit`); a GPU it does not attach is admitted at the share the run that loads
    its programs states (`StatedGpu.share`), never this process's, which a prepare packed beside another
    job holds of its own GPU alone."""
    named = os.environ.get(fraction_name())
    if named is not None:
        return float(named)
    if allocator() == "platform":
        raise ValueError("XLA_PYTHON_CLIENT_ALLOCATOR=platform holds no pool, so no plan has a limit to be "
                         "made against: name XLA's own allocator, or a fraction")
    return DEW_SHARE


@dataclasses.dataclass(frozen=True)
class StatedGpu:
    """A GPU this process does not attach, as its stater states it (`STATED_GPUS`): its `memory`, its total
    bytes as the GPU states them, and the `share` of it XLA's pool takes in the run that loads its
    programs (`pool_share` there)."""

    memory: int
    share: float


STATED_GPUS: dict = {}
"""Each compile-only GPU (`dew.nn.kernels.generation.compile_only_gpus`, a host's own topology's,
`dew.training.ahead.host_gpus`) and each CPU device standing in for a GPU (`dew.training.ahead.stand_in_gpus`)
whose memory is stated, as stated (`StatedGpu`): the one record every admission and layout check on the
device reads (`device_memory`, `stated_share`), one per device, so two shares are two devices."""


def stated_share(device) -> float | None:
    """The pool share the run loading `device`'s programs states (`StatedGpu.share`), None for a device
    whose memory no one stated, which takes this process's own (`pool_share`)."""
    stated = STATED_GPUS.get(device)
    return stated.share if stated is not None else None


def allocator_limit(memory: int, share: float | None = None) -> int:
    """The bytes XLA's allocator is limited to on a GPU of `memory` bytes, as the run that loads a program
    states it (`bytes_limit`): its memory times the pool's share, the loading run's stated one (`share`,
    `StatedGpu.share`) else this process's (`pool_share`), as a double truncated
    (`CreateBFCAllocator`, xla/pjrt/gpu/gpu_helpers.cc), the one rule a compile for absent GPUs and the
    GPU's own allocator read alike. The GPU's own rounds it up to 2 MiB besides (`RoundUpGpuMemoryLimit`,
    there), so a plan held to this limit is held to at most 2 MiB less than the GPU's, and loads there."""
    return int(memory * (pool_share() if share is None else share))


def device_memory(device, arguments: int = 0) -> Mapping[str, int]:
    """What `device`'s allocator states, in bytes (`Device.memory_stats`' keys). A device whose memory is
    stated (`STATED_GPUS`: a compile-only GPU's, or a CPU device's standing in for a GPU) states a fresh
    BFC pool at its allocator's limit at its stated share (`allocator_limit`) with `arguments` resident:
    its free block and temporary-stranding policy are read exactly as for that allocator. An attached
    device states its own, empty where it states nothing (a CPU's), as does a compile-only GPU whose memory
    no one stated."""
    import jax

    stated = STATED_GPUS.get(device)
    if stated is None:
        return (device.memory_stats() or {}) if device in jax.local_devices() else {}
    return fresh_pool(stated.memory, arguments, stated.share)


def fresh_pool(memory: int, arguments: int = 0, share: float | None = None) -> dict[str, int]:
    """What XLA's BFC pool states on a GPU of `memory` bytes, fresh at its allocator's limit
    (`allocator_limit`, at `share` where the loading run's is stated) with `arguments` resident: the one
    stated memory of a GPU not attached (`device_memory`)."""
    return pool_at(allocator_limit(memory, share), arguments)


def pool_at(limit: int, arguments: int = 0) -> dict[str, int]:
    """What XLA's BFC pool states fresh at an allocator limit of `limit` bytes with `arguments` resident,
    whatever GPU and share it is the limit of (`fresh_pool`): what a program's least limit is searched over
    (`dew.training.memory.least_limit`)."""
    return {"bytes_limit": limit, "bytes_in_use": arguments, "pool_bytes": limit,
            "largest_free_block_bytes": limit - arguments}


def pool_bound(*, cuda: bool) -> float | None:
    """The share of each GPU XLA's pool takes as this run names it (`pool_share`), which Dew may size it
    below and never above (`dew.communicators`): a pool that grows (`XLA_PYTHON_CLIENT_PREALLOCATE=false`)
    among them, which grows to that share, the room outside it its communicators and code take beside it as
    a preallocated pool's. None where the pool holds no share: a process off CUDA, or another allocator than
    XLA's own BFC pool."""
    if not cuda or allocator() not in ("default", "bfc"):
        return None
    return pool_share()


def preallocate_gpu_pool() -> None:
    """Hold XLA's pool to 95% of each GPU (`DEW_SHARE`) for a training process, preallocated, unless the
    run named its fraction (`FRACTIONS`): a run that names its preallocation or its allocator alone keeps
    them and is held to Dew's share, where JAX held a pool that grows to 75%; under the platform's
    allocator, which holds no pool, nothing.

    A pool that grows takes a step's temporaries only in a new region from the part of its limit it has
    not taken (`dew.training.memory.placeable`), so the regions it holds decide what fits: on an H100 SXM,
    Qwen3.5-0.8B at 8 x 3072 found less left to grow than its temporaries, and recomputed under 'minimal';
    with 95% preallocated it ran without, and faster a step. JAX's default 75% holds less than that
    step's peak.

    A training process writes it as it prepares itself (`dew.training.runtime.pooled`:
    `dew.training.prepare_process`, a Trainer's first run), never `import dew`: a process that imports Dew
    and trains nothing, or shares its GPU, keeps JAX's pool (row 15456). One whose backend opened before it
    prepared keeps the pool it took, JAX's 75%, its plans stating it (`pool_statement`) and its run saying
    once how to get Dew's."""
    if backend_open():
        return
    if cuda_plugin() and allocator() != "platform" and not any(name in os.environ for name in FRACTIONS):
        write_share(DEW_SHARE, "dew")


def cuda_builds() -> list[str]:
    """JAX's CUDA builds installed, `cuda12` and `cuda13` by their plugins;
    asked before the backend opens, which no other question can be."""
    if importlib.util.find_spec("jax_plugins") is None:
        return []
    return [build for build, _, _, _ in CUDA_BUILDS
            if importlib.util.find_spec(f"jax_plugins.xla_{build}") is not None]


def cuda_plugin() -> bool:
    """Whether JAX's CUDA plugin is installed, the one reader of XLA's GPU flags."""
    return bool(cuda_builds())


def nvidia_gpus() -> tuple[str, tuple[int, int]] | None:
    """The driver version and the least SM of the GPUs nvidia-smi lists, or
    None where none answers (`dew._pool.answered`, `listed_gpus`)."""
    if shutil.which("nvidia-smi") is None:
        return None
    return listed_gpus(answered(QUERY, 10))


def cuda_driver_version() -> int | None:
    """The CUDA version the user-mode driver this process loads supports, as
    `cuDriverGetVersion` reports it (13.0 as 13000), the library JAX's CUDA
    plugin loads; None where no driver library loads. NVIDIA's
    forward-compatibility package raises it past what the kernel driver's
    major gives (`CUDA_BUILDS`)."""
    cuda = cuda_driver()
    if cuda is None:
        return None
    version = ctypes.c_int()
    return None if cuda.cuDriverGetVersion(ctypes.byref(version)) else version.value


CLOCK_RATE, MEMORY_CLOCK_RATE, GLOBAL_MEMORY_BUS_WIDTH, L2_CACHE_SIZE = 13, 36, 37, 38
"""`CUdevice_attribute`s (cuda.h): the multiprocessors' peak clock and the device memory's peak clock, in
kHz, the device memory bus's width in bits, and the L2 cache's size in bytes."""


def device_handle(ordinal: int) -> tuple[ctypes.CDLL, ctypes.c_int] | None:
    """The CUDA driver (`dew._pool.cuda_driver`) started, and its handle of the visible GPU `ordinal`: the one
    way every driver read here reaches a device. None where no driver library loads (a CPU host); a driver
    error raises."""
    cuda = cuda_driver()
    if cuda is None:
        return None
    device = ctypes.c_int()
    for status in (cuda.cuInit(0), cuda.cuDeviceGet(ctypes.byref(device), ordinal)):
        if status:
            raise RuntimeError(f"CUDA driver error {status}")
    return cuda, device


def gpu_attribute(ordinal: int, attribute: int) -> int | None:
    """The CUDA driver's `attribute` (a `CUdevice_attribute`) of the visible GPU `ordinal`: a device fact
    JAX's Device does not carry, a GPU's clocks above all. None where no driver library loads (a CPU
    host); a driver error raises."""
    handle = device_handle(ordinal)
    if handle is None:
        return None
    cuda, device = handle
    value = ctypes.c_int()
    if status := cuda.cuDeviceGetAttribute(ctypes.byref(value), attribute, device):
        raise RuntimeError(f"CUDA driver error {status}")
    return value.value


def cpu_only_refusal(env: Mapping[str, str], gpus: tuple[str, tuple[int, int]] | None,
                     installed: Sequence[str], cuda: int | None) -> str | None:
    """Why a process would run on the CPU on a machine with an NVIDIA GPU,
    and the command that fixes it; None where it would not. `gpus` is
    `nvidia_gpus()`'s answer, `installed` the CUDA builds of JAX present
    (`cuda_builds`) and `cuda` the CUDA version the user-mode driver reports
    (`cuda_driver_version`), None where no driver library loads. A build runs
    where that version and the GPUs' least SM are the build's or newer, as its
    plugin's start checks. JAX_PLATFORMS naming no GPU asks for the CPU, and
    is not refused."""
    if gpus is None or not runs_on_gpu(env):
        return None
    driver, sm = gpus
    on_cpu = "To run on the CPU instead, set JAX_PLATFORMS=cpu."
    if cuda is None:
        return (f"This machine has an NVIDIA GPU (driver {driver}, SM {sm[0]}.{sm[1]}), and JAX would use "
                "the CPU: no CUDA driver library (libcuda.so.1) loads. Install the NVIDIA driver's user-mode "
                f"libraries, or put them on the loader's path. {on_cpu}")
    if any(runs_on(build, driver, sm, cuda) for build in installed):
        return None
    found = (f"This machine has an NVIDIA GPU (driver {driver}, CUDA {cuda // 1000}.{cuda % 1000 // 10}, "
             f"SM {sm[0]}.{sm[1]}), and JAX would use the CPU")
    build = newest_build(gpus, cuda)
    if build is None:
        needs = ", ".join(f"{name} needs CUDA {version // 1000}.{version % 1000 // 10}+ (driver {major}+, or "
                          f"an older one with NVIDIA's cuda-compat) and SM {least[0]}.{least[1]}+"
                          for name, major, least, version in CUDA_BUILDS)
        return f"{found}: no CUDA build of JAX runs here ({needs}). Update the NVIDIA driver. {on_cpu}"
    # Dew's JAX build is served from its own index only, beside PyPI.
    install = f'uv pip install --extra-index-url {PACKAGE_INDEX} "dewml[{build}]"'
    if not installed:
        return f"{found}: no CUDA build of JAX is installed. Install the one it runs: {install}. {on_cpu}"
    stale = " ".join(f"jax-{name}-plugin jax-{name}-pjrt" for name in installed)
    return (f"{found}: JAX's {' and '.join(installed)} build cannot run on it, and {build} can. "
            f"Replace it: uv pip uninstall {stale} && {install}. {on_cpu}")


class CPUOnlyJax(RuntimeError):
    """A machine with an NVIDIA GPU whose JAX opened with none (`refuse_cpu_only_jax`)."""


def refuse_cpu_only_jax() -> None:
    """Stop a process whose JAX opened with no GPU on a machine with an NVIDIA GPU, with the
    install that fixes it where one would (`cpu_only_refusal`). It reads the devices JAX opened,
    so it asks once the process's XLA flags are set: `prepare_process` asks it, and `Trainer.fit`
    for a program that never called that (`dew.training.runtime.ready_process`). JAX_PLATFORMS
    naming no GPU asks for the CPU, and is not refused."""
    import jax

    if not runs_on_gpu(os.environ) or any(device.platform == "gpu" for device in jax.devices()):
        return
    gpus = nvidia_gpus()
    if gpus is None:
        return
    refusal = cpu_only_refusal(os.environ, gpus, cuda_builds(), cuda_driver_version())
    raise CPUOnlyJax(refusal or (
        f"This machine has an NVIDIA GPU (driver {gpus[0]}), and JAX opened with no GPU beside a CUDA "
        f"build that runs on it: {jax.devices()}. Read the CUDA plugin's warning above, or set "
        "JAX_PLATFORMS=cuda to see why it failed; to run on the CPU instead, set JAX_PLATFORMS=cpu."))


def cublas_version() -> int | None:
    """The version of the cuBLAS JAX's CUDA plugin selects (`cublasGetVersion`, 12.9.2 as 120902), asked of
    the plugin's own version reader, which loads the library as the plugin does, before any program uses
    it; None where no CUDA plugin is installed."""
    for build in cuda_builds():
        reader = importlib.import_module(f"jax_{build}_plugin._versions")
        return reader.cublas_get_version()
    return None


def unsafe_cublas(devices: Sequence, selected: Callable[[], int | None], driver: str | None) -> str | None:
    """Why a process may not run its GPUs (`devices`, JAX's) under the cuBLAS it selected (`selected()`, its
    version: `cublas_version`), with what runs there; None where it may: any whose architecture holds tensor
    memory (`tmem_columns` of the family its compute capability names, `dew.nn.kernels.targets.architecture`,
    as its own target's is) is refused under a cuBLAS below 13.2
    (`dew._builds.LEAST_CUBLAS_BESIDE_TENSOR_MEMORY`). cuBLAS is asked only where a GPU holds tensor memory:
    a process of none never loads it here (an emulated device whose cuBLAS cannot start runs on)."""
    from dew.nn.kernels import targets

    def tensor_memory(device) -> bool:
        _, capability = _lowering_target(device)
        found = None if capability is None else targets.architecture("sm" + capability.replace(".", ""))
        return found is not None and bool(found.tmem_columns)

    holding = sorted({device.device_kind for device in devices
                      if device.platform == "gpu" and tensor_memory(device)})
    if not holding:
        return None
    major, minor = LEAST_CUBLAS_BESIDE_TENSOR_MEMORY
    cublas = selected()
    if cublas is None or cublas >= major * 10000 + minor * 100:
        return None
    driver_least = next(least for name, least, _, _ in CUDA_BUILDS if name == "cuda13")
    install = f'uv pip install --extra-index-url {PACKAGE_INDEX} "dewml[cuda13]"'
    found = f" (this one is {driver})" if driver else ""
    loaded = f"{cublas // 10000}.{cublas // 100 % 100}.{cublas % 100}"
    return (f"{', '.join(holding)} holds tensor memory, and this process selected cuBLAS {loaded}: below "
            f"{major}.{minor}, cuBLAS kernels free their tensor memory twice, which corrupts or hangs a "
            "kernel running beside one, as Dew's kernels on it do. Run JAX's cuda13 build, which needs an "
            f"NVIDIA driver of {driver_least} or newer{found}: {install}.")


class UnsafeCublas(RuntimeError):
    """A GPU holding tensor memory under a cuBLAS that frees it twice (`refuse_unsafe_cublas`)."""


def refuse_unsafe_cublas() -> None:
    """Stop a process whose JAX opened a GPU holding tensor memory under a cuBLAS below 13.2
    (`unsafe_cublas`), where a cuBLAS kernel can corrupt or strand the tensor memory of a kernel beside it.
    It reads the devices JAX opened, as `refuse_cpu_only_jax` does, and asks with it."""
    import jax

    devices = jax.devices()
    if not any(device.platform == "gpu" for device in devices):
        return
    listed = nvidia_gpus()
    refusal = unsafe_cublas(devices, cublas_version, listed[0] if listed else None)
    if refusal:
        raise UnsafeCublas(refusal)


RUNTIME_CALLS = ("__cublas$gemm", "__cublas$lt$matmul", "__cudnn$conv")
"""The library calls whose first run on a GPU makes the runtime's handles there (`runtime_started`): cuBLAS's,
cuBLASLt's and cuDNN's, each with its workspace."""

_MADE: dict[int, set[str]] = {}
"""Each GPU's library calls, by its JAX id, whose handles this process made (`runtime_started`)."""

class _Making(threading.local):
    """Whether this thread is making handles (`runtime_started`): its probes' own admissions
    (`dew.communicators.admit`) ask it again, which then returns."""

    on: bool = False


_MAKING = _Making()


RuntimeProbe = Callable[[str, "Device", str], tuple["jax.stages.Compiled", tuple["jax.Array", ...]]]
"""A program on a device that calls a library call (`RUNTIME_CALLS`) over operands of an element type (XLA's
name of it, `f32`), compiled, and its operands (`runtime_probe`)."""

PROBED_TYPES = ("bf16", "f32")
"""The element types a library call's probe tries where no program states its own (`runtime_started`): a
product XLA lowers to cuBLASLt's call in one and to cuBLAS's in another on some GPUs (a GH200's bfloat16
product is cuBLASLt's with it off)."""

_PROBE_DTYPES = {"bf16": "bfloat16", "f16": "float16", "f32": "float32", "f64": "float64", "s8": "int8"}
"""Each element type a probe takes, XLA's name of it to NumPy's (`runtime_probe`)."""

def runtime_call(target: str) -> str | None:
    """The library call (`RUNTIME_CALLS`) whose handle a custom call's `target` runs on: cuBLASLt's for each
    of its variants (an FP8 or MX product's, a grouped one's), cuBLAS's for each other cuBLAS call (a
    triangular solve's), cuDNN's for each cuDNN call (a convolution's every direction, a fused attention's,
    a norm's); None for any other target."""
    if target.startswith("__cublas$lt$"):
        return "__cublas$lt$matmul"
    if target.startswith("__cublas$"):
        return "__cublas$gemm"
    return "__cudnn$conv" if target.startswith("__cudnn$") else None


def program_calls(program: "jax.stages.Compiled | str") -> dict[str, tuple[str, ...]]:
    """Each library call (`RUNTIME_CALLS`, by `runtime_call`) a compiled program (or a module's HLO text)
    makes, with the element types its calls read (each call's first operand's, as XLA's schema states it,
    by its HLO name), in the order they first appear: the types a probe of that call is tried in first
    (`runtime_started`). Read off the module's instructions as XLA holds them (`dew.telemetry.hlo`), every
    variant of a call's target and whatever its printed text omits."""
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import hlo_module

    module = hlo_module(program)
    if module is None:
        return {}
    names = hlo.pool().FindEnumTypeByName("xla.PrimitiveType").values_by_number
    found: dict[str, list[str]] = {}
    # An `xla.HloModuleProto`, a message class `hlo.pool` makes, which no static type names.
    proto: Any = hlo.module_proto(module)
    for computation in proto.computations:
        # Each instruction's result type by its id, within its computation, whatever order it is listed in.
        typed = {instruction.id: instruction.shape.element_type for instruction in computation.instructions}
        for instruction in computation.instructions:
            call = (runtime_call(instruction.custom_call_target) if instruction.opcode == "custom-call"
                    else None)
            if call is None:
                continue
            types = found.setdefault(call, [])
            element = typed.get(instruction.operand_ids[0]) if instruction.operand_ids else None
            name = names[element].name.lower() if element else ""
            if name and name not in types:
                types.append(name)
    return {call: tuple(types) for call, types in found.items()}


def _convolved(image, kernel):
    """`image` convolved by `kernel`, a cuDNN call on a GPU (`runtime_started`)."""
    import jax

    return jax.lax.conv(image, kernel, (1, 1), "SAME")


def _solved(left, right):
    """`right` solved against `left`'s lower triangle, cuBLAS's own call alone (`runtime_probe`): a product
    beside it may call cuBLASLt's, whose handle the probe was not asked to make (row 15997)."""
    import jax

    return jax.lax.linalg.triangular_solve(left, right, left_side=True, lower=True)


def runtime_probe(call: str, device: "Device", element: str
                  ) -> tuple["jax.stages.Compiled", tuple["jax.Array", ...]]:
    """A program on `device` that calls `call` (`RUNTIME_CALLS`) over operands of `element` (XLA's name of
    their type, `PROBED_TYPES` or a program's own, `program_calls`), compiled through Dew's compile point,
    and the operands it runs on: a matrix product, XLA's Triton GEMMs off so it calls the library, cuBLASLt
    on for its own call and off for cuBLAS's (an int8 one summed in int32), cuBLAS's a triangular solve
    alone for a float type (cuBLAS's own call wherever a product is cuBLASLt's: a GH200's every product is,
    with it off, row 15870, where a step solving a triangular system calls cuBLAS); or a convolution. Which
    call XLA lowers each to is its own choice of the type and the GPU: a probe that calls none of `call`'s
    family (`runtime_call`), or another family beside it, is never run (`runtime_started`), as it would make
    none of its handle, or another's."""
    import contextlib

    import jax
    import jax.numpy as jnp

    from dew.nn.kernels.options import program

    if call == "__cudnn$conv":
        operands = (jax.device_put(jnp.ones((1, 8, 32, 32), jnp.float32), device),
                    jax.device_put(jnp.ones((8, 8, 3, 3), jnp.float32), device))
        return program(_convolved).compiled(*operands), operands
    dtype = jnp.dtype(_PROBE_DTYPES[element])
    options = {"xla_gpu_enable_triton_gemm": False,
               "xla_gpu_enable_cublaslt": call == "__cublas$lt$matmul"}
    summed = jnp.int32 if jnp.issubdtype(dtype, jnp.integer) else None
    # A wide type's product made in x64, which a program reading one runs under.
    with jax.enable_x64(new_val=True) if dtype.itemsize == 8 else contextlib.nullcontext():
        square = jax.device_put(jnp.ones((256, 256), dtype), device)
        product = functools.partial(jnp.matmul, preferred_element_type=summed)
        if call != "__cublas$gemm" or element not in ("f32", "f64"):
            return program(product, step=options).compiled(square, square), (square, square)
        return program(_solved, step=options).compiled(square, square), (square, square)


def runtime_started(devices: Sequence["Device"],
                    calls: Callable[[], Mapping[str, Sequence[str]]] | None = None,
                    probe: RuntimeProbe = runtime_probe) -> dict[int, frozenset[str]]:
    """Make the GPU runtime's handles on each of `devices` that is a GPU of this process, for every library
    call (`RUNTIME_CALLS`) or those `calls()` names (a program's own, read only where one is not yet made,
    each with the element types its calls read, `program_calls`): cuBLAS's, cuBLASLt's and cuDNN's, each by a
    program of its own that calls it run once (`probe`), tried in the program's own types and then in
    `PROBED_TYPES` until one calls it alone, read before it runs, so no probe lowered to another call, to none
    or to one beside it runs (a cuBLASLt handle made where only cuBLAS's was asked, row 15997). The handles
    take their bytes outside XLA's pool from then on, so every later reading of a GPU's free memory
    (`gpu_free_bytes`) counts them.
    Each probe is settled as it completes, or as one never run (`dew.communicators.probed`): its admission
    charges no later one, the next probe's included, and the handle its run made is never measured as
    what loading it took. XLA makes the handles as a GPU's first program calling each runs: a step's
    first run, past the check that admitted it on what was free before them (`dew.communicators.admit`; row
    15870: a first run with too little free outside the pool refused cuBLASLt's). `ready_process` makes every
    one; each program's admission, the ones it calls (a process readied under a trace, an abstract initial
    state's, makes none: its arrays are tracers there). A call no probe of any type lowered to is made by
    none: each GPU's calls it asked and could not make are returned (empty where all were), which an
    admission holding a sizing refuses a program calling one for (`dew.communicators.admit`), and asked
    again at the next."""
    import jax
    from jax._src import core as jax_core

    from dew.communicators import probed

    if _MAKING.on or not jax_core.trace_state_clean():
        return {}
    gpus = [device for device in devices if device.platform == "gpu"
            and device.process_index == jax.process_index()
            and not set(RUNTIME_CALLS) <= _MADE.get(device.id, set())]
    if not gpus:
        return {}
    stated: Mapping[str, Sequence[str]] = dict.fromkeys(RUNTIME_CALLS, ()) if calls is None else calls()
    wanted = set(stated) & set(RUNTIME_CALLS)
    unmade: dict[int, frozenset[str]] = {}
    _MAKING.on = True
    try:
        for device in gpus:
            made = _MADE.setdefault(device.id, set())
            for call in sorted(wanted - made):
                # The program's own types first, then the probes' (a convolution's one probe its own).
                types = [each for each in dict.fromkeys((*stated[call], *PROBED_TYPES))
                         if each in _PROBE_DTYPES]
                for element in types if call != "__cudnn$conv" else types[:1]:
                    compiled, operands = probe(call, device, element)
                    calling = set(program_calls(compiled)) == {call}
                    if calling:
                        jax.block_until_ready(compiled(*operands))
                    probed(compiled)
                    if calling:
                        made.add(call)
                        break
            if missing := frozenset(wanted - made):
                unmade[device.id] = missing
    finally:
        _MAKING.on = False
    return unmade


def deterministic_ops_requested() -> bool:
    """Whether the run asked XLA for deterministic ops.

    `--xla_gpu_deterministic_ops` orders the reductions of a GPU step and
    turns XLA's kernel measurements off, so every compilation picks the same
    kernels (docs/guides/checkpoints.md). Kernel selection reads this flag:
    `dew.nn.attention` keeps cudnn's fused attention away from a run that set
    it, and `dew._cache.enable_compilation_cache` gives it no stored picks.
    """
    return (xla_flag('xla_gpu_deterministic_ops') or '').lower() in ('true', '1')





def primary_context(ordinal: int) -> tuple[ctypes.CDLL, ctypes.c_void_p, ctypes.c_int]:
    """Retain the primary context of the visible CUDA device `ordinal`, the
    one JAX's runtime runs in: the driver library, the context and the
    device, which the caller releases with `cuDevicePrimaryCtxRelease_v2`
    once it is done. Raises OSError where no driver is installed and
    RuntimeError on a driver error."""
    handle = device_handle(ordinal)
    if handle is None:
        raise OSError("no CUDA driver library loads")
    cuda, device = handle
    context = ctypes.c_void_p()
    if status := cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), device):
        raise RuntimeError(f"CUDA driver error {status}")
    return cuda, context, device


def gpu_free_bytes(ordinal: int) -> int | None:
    """The bytes the CUDA driver reports free on the visible GPU `ordinal`,
    every process's allocations counted, or None where no driver answers.

    An allocator's limit is a share of the GPU's memory, not memory it holds:
    a pool that grows takes each new region from what is free when it asks,
    and another process on the same GPU may hold the rest. The read makes the
    device's primary context current on this thread for the call."""
    memory = gpu_memory(ordinal)
    return None if memory is None else memory[0]


def gpu_memory(ordinal: int) -> tuple[int, int] | None:
    """The bytes the CUDA driver reports free and in all on the visible GPU
    `ordinal`, as `gpu_free_bytes` reads them, or None where no driver answers."""
    try:
        cuda, context, device = primary_context(ordinal)
    except (OSError, RuntimeError) as error:
        _log.debug("no free memory read for GPU %d: %s", ordinal, error)
        return None
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    try:
        if cuda.cuCtxPushCurrent_v2(context):
            return None
        try:
            if cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)):
                return None
            return free.value, total.value
        finally:
            cuda.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))
    finally:
        cuda.cuDevicePrimaryCtxRelease_v2(device)


def _reported(ordinal: int, size: int, call: Callable[[ctypes.CDLL], Callable[..., int]]) -> str | None:
    """The text a CUDA driver `call` writes of the visible GPU `ordinal`, at most `size` bytes, None where no
    driver library loads; a driver error raises."""
    handle = device_handle(ordinal)
    if handle is None:
        return None
    cuda, device = handle
    text = ctypes.create_string_buffer(size)
    if status := call(cuda)(text, len(text), device):
        raise RuntimeError(f"CUDA driver error {status}")
    return text.value.decode()


def gpu_name(ordinal: int) -> str | None:
    """The visible GPU `ordinal`'s name, as the CUDA driver reports it (`NVIDIA H100 80GB HBM3`)."""
    return _reported(ordinal, 256, lambda cuda: cuda.cuDeviceGetName)


def gpu_place(ordinal: int) -> str | None:
    """The visible GPU `ordinal`'s PCI bus id, as the CUDA driver reports it (`0000:18:00.0`): where it sits,
    which its links to the other GPUs follow."""
    return _reported(ordinal, 32, lambda cuda: cuda.cuDeviceGetPCIBusId)


def nccl_version() -> int | None:
    """The version of the NCCL library this process would load (`ncclGetVersion`: 23203 for 2.32.3), from the
    nvidia-nccl wheel JAX's CUDA plugin depends on, or the loader's path; None where none loads."""
    # The wheel's directory, where its namespace package is installed, found without importing it.
    namespace = importlib.util.find_spec("nvidia")
    spec = importlib.util.find_spec("nvidia.nccl") if namespace is not None else None
    places = [os.path.join(place, "lib", "libnccl.so.2") for place in (spec.submodule_search_locations or [])
              ] if spec is not None else []
    for place in [*places, "libnccl.so.2"]:
        try:
            library = ctypes.CDLL(place)
        except OSError:
            continue
        version = ctypes.c_int()
        return None if library.ncclGetVersion(ctypes.byref(version)) else version.value
    return None


def connect_at_creation() -> None:
    """Have NCCL connect a communicator's rings, trees and NVLS peers as it
    creates the communicator, unless the run named it (NCCL_RUNTIME_CONNECT=0).

    NCCL connects them lazily by default since 2.22, at a collective's first
    launch, and allocates their buffers then. A rank that fails to allocate
    there leaves its peer inside XLA's first-call rendezvous, which aborts the
    process after 40 seconds (xla/service/rendezvous.cc, LOG(FATAL)).
    Connected at creation, those buffers are allocated as XLA acquires the
    step's communicators, before it runs, and XLA returns a failure there to
    every rank as an error (xla/backends/gpu/collectives/nccl_collectives.cc);
    the cost is their buffers at creation, whether or not the program runs a
    collective that uses them. Point-to-point peers, an all-to-all's and a
    permute's, still connect as each is first sent to, whatever this setting:
    `dew.communicators` holds their room, as the 2xH100 LoRA run whose first
    all-to-all one GPU entered and the other never did needed (ledger 2901).
    NCCL reads the variable as it first starts, so `import dew` sets it."""
    os.environ.setdefault("NCCL_RUNTIME_CONNECT", "0")



# `import dew` imports this module, and writes Dew's own flags (dew/__init__.py), before anything it imports
# loads jaxlib.
_seen()
