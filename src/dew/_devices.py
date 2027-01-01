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
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from dew import _environment, _xla_flags
from dew._builds import CUDA_BUILDS, PACKAGE_INDEX, QUERY, listed_gpus, newest_build, runs_on
from dew._peaks import whole_peak
from dew._pool import (
    GPU_PLATFORMS,
    RIME_PLATFORMS,
    XLA_GPU_PLATFORMS,
    answered,
    cuda_driver,
    named_platforms,
    runs_on_gpu,
    slurm_tasks_here,
)
from dew._records import JSON

_log = logging.getLogger(__name__)
_late_policy_warned = False


def _write_xla_flags(updated: str) -> None:
    """Write `XLA_FLAGS` (clearing the variable when empty) and refresh `_UNPARSED`/`_UNOPENED`, the policy
    flags Dew appended still its own (`_applied`) where they were before the write."""
    held = _applied()
    if updated:
        os.environ['XLA_FLAGS'] = updated
    else:
        os.environ.pop('XLA_FLAGS', None)
    _seen()
    _record_applied(held)


def apply_xla_flags(flags: str | None) -> None:
    """Append flags to XLA_FLAGS, which XLA parses at its first use of its debug options.

    The flags are appended because the environment may already carry some
    (CI sets the host device count). Certain only before the process loads
    jaxlib (`flags_hold`); `dew.training.prepare_process` calls it before the
    backend opens.
    """
    if not flags:
        return
    _write_xla_flags(_xla_flags.appended(os.environ.get('XLA_FLAGS', ''), flags))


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
        # A file of flags is a caller's, whatever it holds: Dew writes its flags themselves, so the
        # provenance a parent's Dew passed of the flags it wrote holds none of these (`_applied`, row 21664).
        _record_applied(set())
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


def attached(device) -> bool:
    """Whether this process runs programs on `device`: addressable on its own client, JAX's default backend's
    or another's (Rime's PJRT plugin's beside XLA's CUDA backend, which JAX's default device list leaves
    out), and no compile-only target (`deviceless`)."""
    return not deviceless(device) and device in device.client.local_devices()


CUDA_LOWERINGS = ('cuda', *RIME_PLATFORMS)
"""The platforms JAX lowers programs for that run on a CUDA GPU: XLA's CUDA backend's, and Rime's PJRT
plugin's (`rime_cuda`), which compile the same programs (`on_cuda`)."""


def cuda_platform(name: str) -> str:
    """`name`, one of `CUDA_LOWERINGS`; another is refused, never compiled for as XLA's CUDA backend."""
    if name not in CUDA_LOWERINGS:
        raise ValueError(f"a GPU's step compiles for one of {CUDA_LOWERINGS}, not {name!r}")
    return name


def cuda_lowering() -> str:
    """The platform of `CUDA_LOWERINGS` a step lowered for a GPU this process need not have is lowered for
    (`dew lower`'s check, `dew.training._candidates.lowered_for`): Rime's PJRT plugin's where it is this
    process's default backend (`JAX_PLATFORMS=rime_cuda,...`), whose routes and composites the run's own
    step there takes, else XLA's CUDA backend's."""
    import jax

    backend = jax.default_backend()
    return backend if backend in RIME_PLATFORMS else 'cuda'


def on_cuda[T](branch: T) -> dict[str, T]:
    """`branch` for each platform of `CUDA_LOWERINGS`, as `jax.lax.platform_dependent` takes branches by
    name: one branch, which JAX joins for both."""
    return dict.fromkeys(CUDA_LOWERINGS, branch)


def is_gpu(platform: str) -> bool:
    """Whether devices of `platform` are GPUs: XLA's (`gpu`, CUDA's and ROCm's) or Rime's PJRT plugin's for
    CUDA (`rime_cuda`)."""
    return platform == 'gpu' or platform in RIME_PLATFORMS


def _lowering_target(device) -> tuple[str | None, str | None]:
    """JAX lowering platform and, only for CUDA, its numeric compute capability.

    This is the PJRT boundary: concrete devices have a client; abstract devices do not.
    Both can carry a backend-specific architecture: CUDA's ``major.minor`` or ROCm's ``gfx...``.
    A generic GPU with neither fact has no identified lowering platform. Rime's PJRT plugin for CUDA
    lowers for its own name (`rime_cuda`).
    """
    platform = device.platform
    if platform not in ('gpu', 'cuda', 'rime_cuda'):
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
        return platform or 'cuda', arch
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
    return _xla_flags.flag(os.environ.get('XLA_FLAGS', ''), name)


def _policy_default(name: str) -> str | None:
    """The single value Dew's policy (`_POLICY` / `_CUDA_POLICY`) appends for `name`, or None."""
    setting = _POLICY.get(name) or _CUDA_POLICY.get(name)
    return None if setting is None else _xla_flags.flag(setting, name)


def run_flag(name: str) -> str | None:
    """The value the run itself names for `--<name>` in XLA_FLAGS (`xla_flag`), None where it names none or
    holds only the single setting `keep_roundings`/`graph_loops` appended there (`APPLIED`, inherited by a
    process `import dew` started): an option a program's compiler options may take over
    (`dew.nn.kernels.options.compiler_options`), where a flag the run named or appended wins, though it
    carries Dew's own value."""
    values = _occurrences(os.environ.get('XLA_FLAGS', '')).get(f"--{name}", [])
    if not values:
        return None
    default = _policy_default(name)
    sole_default = name in _applied() and default is not None and values == [default]
    return None if sole_default else values[-1]


def _applied() -> set[str]:
    """The names of the policy flags Dew appended to XLA_FLAGS as they stand (`APPLIED`): none where XLA_FLAGS
    no longer go on from the flags Dew wrote (`POLICY_FLAGS`), a caller having replaced them (a child given
    flags of its own, or a file of flags, under the variables it inherited), whose settings are its own,
    Dew's values though they carry (row 21664)."""
    written = _environment.read(POLICY_FLAGS)
    flags = os.environ.get("XLA_FLAGS", "")
    if written is None or _xla_flags.names_file(flags):
        return set()
    # Flag by flag, as XLA splits them: a caller's flag running on past one Dew wrote is no flag of Dew's.
    wrote = _xla_flags.spans(written)
    if _xla_flags.spans(flags)[:len(wrote)] != wrote:
        return set()
    return set((_environment.read(APPLIED) or "").split())


def _record_applied(names: set[str]) -> None:
    """Record `names` as the policy flags Dew appended to XLA_FLAGS (`APPLIED`) beside XLA_FLAGS as they
    stand (`POLICY_FLAGS`), or neither where it appended none."""
    if names:
        os.environ[APPLIED] = " ".join(sorted(names))
        os.environ[POLICY_FLAGS] = os.environ.get("XLA_FLAGS", "")
    else:
        os.environ.pop(APPLIED, None)
        os.environ.pop(POLICY_FLAGS, None)


def _apply_policy(policy: Mapping[str, str]) -> None:
    """Append each unset flag in `policy` to `XLA_FLAGS` and record its provenance (`_record_applied`)."""
    applied = _applied()
    for name, setting in policy.items():
        if xla_flag(name) is None:
            apply_xla_flags(setting)
            applied.add(name)
    _record_applied(applied)


def _strip_policy(policy: Mapping[str, str]) -> None:
    """Remove each Dew default in `policy` Dew appended to XLA_FLAGS as they stand (`_applied`: always the
    first occurrence, since `_apply_policy` appends only when unset) from them and from its provenance,
    refreshing `_seen()` and leaving any caller pin, a later caller-appended override, and every flag of
    XLA_FLAGS a caller replaced intact."""
    applied = _applied()
    to_check = applied & policy.keys()
    flags = os.environ.get("XLA_FLAGS", "")
    changed = False
    for name in to_check:
        target = _policy_default(name)
        if flags and target is not None:
            flags, removed = _xla_flags.without_first(flags, name, target)
            changed = changed or removed
    if changed:
        _write_xla_flags(flags)
    _record_applied(applied - to_check)


def keep_roundings() -> None:
    """Apply the compiler defaults in `_POLICY` unless the caller selected its own settings.

    `import dew` puts the flags in XLA_FLAGS before anything it imports loads jaxlib
    (`flags_hold`). In an already-used notebook, restart with those settings before importing JAX.
    """
    global _late_policy_warned
    if backend_open():
        if not _late_policy_warned:
            _late_policy_warned = True
            _log.warning(
                "Dew was imported after the JAX backend opened; its compiler defaults cannot take effect. "
                "Restart with XLA_FLAGS='%s' set before importing JAX.", " ".join(_POLICY.values()))
        return
    _apply_policy(_POLICY)


# Dew's departures from XLA's defaults, each applied by `keep_roundings` only where
# the run names no value of its own. Fusion must not normalize an unrounded fp32 value where the program
# produces a bf16 sum. XLA:CPU's YNNPACK route for a single dot (`individual_dot`, which JAX 0.12.1's XLA
# widened to matrix-vector products) sums measurably further from float64 than an fp32 reference does
# where XLA's own dot holds Dew's accuracy: that route is out, every other YNNPACK fusion kept.
_POLICY = {
    "xla_allow_excess_precision": "--xla_allow_excess_precision=false",
    "xla_cpu_experimental_ynn_fusion_type": "--xla_cpu_experimental_ynn_fusion_type=-individual_dot",
    # nvJitLink assembles relocatable code, which discards setmaxnreg on Hopper.
    # The producer and consumers then spill despite fitting in the block's register pool.
    "xla_gpu_enable_libnvjitlink": "--xla_gpu_enable_libnvjitlink=false",
}
_CUDA_POLICY = {
    "xla_gpu_enable_command_buffer": "--xla_gpu_enable_command_buffer=+WHILE",
}
APPLIED = "DEW_XLA_POLICY_APPLIED"
"""The names of the `_POLICY` / `_CUDA_POLICY` flags `keep_roundings` or `graph_loops` appended to XLA_FLAGS
itself, in the environment its process's children inherit with them: which of XLA_FLAGS' settings are Dew's
defaults (`run_flag`), and which the run named, a caller's though it names Dew's value; while XLA_FLAGS go
on from the flags Dew wrote (`POLICY_FLAGS`, `_applied`)."""

POLICY_FLAGS = "DEW_XLA_POLICY_FLAGS"
"""XLA_FLAGS as Dew last wrote them beside `APPLIED`, inherited with it: a child whose XLA_FLAGS go on from
them (flags appended past them) holds Dew's defaults where Dew appended them, one given flags of its own
none (`_applied`)."""


def backend_open() -> bool:
    """Whether JAX's backend has opened, after which XLA reads no flag or pool setting again."""
    # Private JAX query pinned by jax<0.11.3; the fresh-process late-import
    # test covers this path without opening a backend just to inspect it.
    bridge = sys.modules.get("jax._src.xla_bridge")
    return bridge is not None and bridge.backends_are_initialized()


def platform_env() -> Mapping[str, str]:
    """The process environment with `JAX_PLATFORMS` overlaid by JAX's live `jax_platforms` where JAX is
    imported (`jax.config.update("jax_platforms", ...)` past the environment): the one platform selection a
    process's setup (`compiles_cuda`, `opens_tpu`) and its validation (`refuse_cpu_only_jax`) read."""
    jax = sys.modules.get("jax")
    if jax is None or jax.config.jax_platforms == os.environ.get("JAX_PLATFORMS"):
        return os.environ
    return {**os.environ, "JAX_PLATFORMS": jax.config.jax_platforms or ""}


def opens_tpu() -> bool:
    """Whether this process's JAX backend will be a TPU's: its platforms name `tpu` (`platform_env`),
    or name none on a Cloud TPU VM (`cloud_tpu_vm`), where JAX opens the TPU. A CPU process compiling for
    compile-only GPUs opens none."""
    from dew.clusters import cloud_tpu_vm

    named = named_platforms(platform_env().get("JAX_PLATFORMS"))
    return "tpu" in named if named else cloud_tpu_vm(os.environ)


def compiles_cuda() -> bool:
    """Whether XLA's CUDA compiler may compile this process's programs: JAX's CUDA plugin is installed and the
    process opens no TPU (`opens_tpu`, whose libtpu reads no flag of XLA's GPU compiler), whatever else it
    opens: XLA's CUDA backend, the CPU alone, or Rime's PJRT plugin, each of which compiles for compile-only
    CUDA GPUs (a step compiled ahead on a CPU host, `compile_programs`, for the GPU a run loads it on;
    row 21720). A Rime build's keys state none of XLA's GPU flags
    (`dew.nn.kernels.generation.target_flags`)."""
    return cuda_plugin() and not opens_tpu()


def opens_xla_gpu() -> bool:
    """Whether this process opens XLA's CUDA backend: JAX's CUDA plugin installed, and its live platform
    selection (`platform_env`) naming none or one of XLA's GPU platforms (`cuda`, `gpu`), not the CPU or
    Rime's plugin alone. Where NCCL's communicators are made, so where a pool is sized for them and its
    join measured on CUDA's devices (`dew.communicators.sized_pool`, `needs_of`, `joined`; row 21766)."""
    named = named_platforms(platform_env().get("JAX_PLATFORMS"))
    return cuda_plugin() and (not named or bool(named & XLA_GPU_PLATFORMS))


def graph_loops() -> None:
    """Have XLA's GPU compiler run a while loop as a CUDA command buffer's node (`WHILE` beside XLA's default
    kinds) wherever it may compile the process's programs (`compiles_cuda`), unless the run named the kinds:
    outside one, each trip's predicate is read back to the host before the next trip launches, the GPU idle
    meanwhile (row 15421, row 21577). XLA reads its flags once a process, so a CPU process compiling a step
    ahead for a GPU compiles it as the GPU's run does, both holding the flag (row 21720); XLA's CPU compiler
    reads none of it. Records provenance in `APPLIED` so child processes distinguish Dew's default from an
    explicit user pin and strip inherited Dew defaults when settling a TPU's environment (row 21659)."""
    if backend_open():
        return
    if compiles_cuda():
        _apply_policy(_CUDA_POLICY)
    else:
        _strip_policy(_CUDA_POLICY)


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
    sets it before the backend opens, as it sets `keep_roundings`' flags."""
    if not backend_open():
        os.environ.setdefault(ASYNC_DISPATCH, "1")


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


def pool_statement(device) -> dict[str, JSON]:
    """The pool's share this process planned against on `device` and its source, which a plan records: XLA's
    CUDA pool's (`cuda_pool`) on a device of its CUDA backend; no share, and the platform it lowers for, on
    any other (a CPU's, a TPU's, ROCm's, Rime's plugin's), whatever other backend the process opened beside
    its own and whatever plugins are installed."""
    # JAX says 'gpu' of CUDA's devices and ROCm's alike; the client says whose they are.
    platform = _lowering_target(device)[0] or device.platform
    return cuda_pool() if platform == "cuda" else {"share": None, "source": platform}


def cuda_pool() -> dict[str, JSON]:
    """The share of each GPU this process's CUDA pool takes, and its source: `named`, a fraction the run
    named; `dew` or `sized`, Dew's share written as Dew prepared the process (`write_share`); `jax`, JAX's
    default, where the backend opened before anything wrote one; `platform`, the platform's allocator, which
    holds no pool and no share."""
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
    its free block is read exactly as for that allocator. An attached
    device states its own, empty where it states nothing (a CPU's), as does a compile-only GPU whose memory
    no one stated; a figure a plugin's allocator leaves unstated, which JAX gives as -1, is none of them."""
    stated = STATED_GPUS.get(device)
    if stated is None:
        said = (device.memory_stats() or {}) if attached(device) else {}
        return {name: figure for name, figure in said.items() if figure >= 0}
    return fresh_pool(stated.memory, arguments, stated.share)


def device_peak(device) -> int | None:
    """The most bytes `device`'s client has held at once (`dew._peaks.whole_peak`), None where it does not
    say."""
    return whole_peak(device_memory(device))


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


HOST_PREALLOCATE = "XLA_PJRT_GPU_HOST_MEMORY_PREALLOCATE"
"""PJRT GPU pinned-host preallocation switch: lazy allocation avoids reserving a giant host buffer pool
ahead of time when host activation offloading is configured (row 19027)."""
HOST_LIMIT_MB = "XLA_PJRT_GPU_HOST_MEMORY_LIMIT_MB"
"""PJRT GPU pinned-host memory cap in MiB, derived from available system RAM per local process (19027)."""
HOST_MEMORY_SHARE = 0.75
"""Fraction of process-available system RAM capped for PJRT pinned host offloading by default."""


def host_memory_bytes() -> int:
    """Process-available system RAM in bytes: the minimum of physical RAM, cgroup limits, and RLIMIT_AS."""
    import resource

    from dew import _cgroups

    limits = [os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
              *(limit for _, limit in _cgroups.memory_limits())]
    address, _ = resource.getrlimit(resource.RLIMIT_AS)
    if address != resource.RLIM_INFINITY:
        limits.append(address)
    return min(limits)


def _local_process_count() -> int:
    """Processes sharing this host's system RAM from standard multi-rank launcher environments (PyTorch,
    Slurm, OpenMPI, MVAPICH, MPICH/PALS/PMI), defaulting to 1."""
    for name in ("LOCAL_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_SIZE", "MV2_COMM_WORLD_LOCAL_SIZE",
                 "MPI_LOCALNRANKS", "PALS_LOCAL_SIZE", "PMI_LOCAL_SIZE"):
        raw = os.environ.get(name, "").strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
    if (slurm := slurm_tasks_here()) is not None and slurm > 0:
        return slurm
    slurm_per_node = os.environ.get("SLURM_NTASKS_PER_NODE", "").strip()
    if slurm_per_node:
        leading = slurm_per_node.split("(", 1)[0].strip()
        if leading.isdigit() and int(leading) > 0:
            return int(leading)
    if os.environ.get("SLURM_NNODES") == "1" or os.environ.get("SLURM_STEP_NUM_NODES") == "1":
        slurm_tasks = os.environ.get("SLURM_NTASKS", "").strip()
        if slurm_tasks.isdigit() and int(slurm_tasks) > 0:
            return int(slurm_tasks)
    return 1


def preallocate_gpu_pool() -> None:
    """Hold XLA's pool to 95% of each GPU (`DEW_SHARE`) for a training process, preallocated, unless the
    run named its fraction (`FRACTIONS`), and configure lazy pinned host memory capped from system RAM for
    host activation offloading (`HOST_PREALLOCATE`, `HOST_LIMIT_MB`; row 19027).

    A pool that grows takes a step's temporaries only in a new region from the part of its limit it has
    not taken (`dew.telemetry.room.placeable`), so the regions it holds decide what fits: on an H100 SXM,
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
    if not cuda_plugin():
        return
    if allocator() != "platform" and not any(name in os.environ for name in FRACTIONS):
        write_share(DEW_SHARE, "dew")
    os.environ.setdefault(HOST_PREALLOCATE, "false")
    if HOST_LIMIT_MB not in os.environ:
        local_ranks = _local_process_count()
        limit_mb = max(1, int(host_memory_bytes() * HOST_MEMORY_SHARE) // local_ranks // (1024 * 1024))
        os.environ[HOST_LIMIT_MB] = str(limit_mb)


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


_RELEASE = re.compile(r"\bV(\d+(?:\.\d+)+)\b")

CUDA_ROOTS = ("MOSAIC_GPU_CUDA_ROOT", "CUDA_ROOT", "CUDA_HOME", "CUDA_PATH")
"""The environment variables naming a CUDA toolkit's root: the one Mosaic GPU and XLA share and JAX's own
(`jax._src.lib.cuda_path`: a `MOSAIC_GPU_CUDA_ROOT` its user set, then `CUDA_ROOT`), and a toolkit's usual
two."""


@functools.cache
def nvdisasm() -> Path | None:
    """NVIDIA's nvdisasm, which the SASS rules (`dew.nn.kernels.sass`) and Rime's qualification
    read a kernel's machine code through, found without JAX: the newest release among the NVIDIA wheels'
    (`nvidia/*/bin`: the cu13 wheel's, `nvidia-cuda-nvdisasm`'s under cuda12, which the `ci` extra installs
    in every lock the suite runs on), a CUDA toolkit's the environment names (`CUDA_ROOTS`), Bazel's
    runfiles' (`PYTHON_RUNFILES`) and the PATH's, which reads every architecture an older one does (a host's
    older toolkit on the PATH reads no Blackwell Ultra cubin), passing over one that states no release
    (logged); None where none is installed. Where every one installed fails to state its release, the first's
    failure is raised."""
    spec = importlib.util.find_spec("nvidia")
    roots = [Path(root) for root in (spec.submodule_search_locations or ())] if spec else []
    # Bazel's runfiles' CUDA packages too, as JAX's CUDA directory reads them.
    runfiles = [Path(found) for found in (os.environ.get("PYTHON_RUNFILES"),) if found]
    found = [*(tool for root in roots for tool in sorted(root.glob("*/bin/nvdisasm"))),
             *(Path(os.environ[name]) / "bin" / "nvdisasm" for name in CUDA_ROOTS if os.environ.get(name)),
             *(tool for root in runfiles for tool in sorted(root.glob("*cuda_nvcc*/bin/nvdisasm"))),
             *([Path(path)] if (path := shutil.which("nvdisasm")) else [])]
    released: dict[Path, tuple[int, ...]] = {}
    failed: list[Exception] = []
    for tool in dict.fromkeys(tool.resolve() for tool in found if tool.is_file()):
        try:
            released[tool] = _release(tool)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            _log.warning("the SASS rules pass over %s, which states no release: %s", tool, str(error))
            failed.append(error)
    if failed and not released:
        raise failed[0]
    return max(released, key=released.__getitem__, default=None)


def _release(tool: Path) -> tuple[int, ...]:
    """The CUDA release `tool` states itself of (`--version`'s `V13.4.92`); a ValueError where it runs
    stating none."""
    stated = subprocess.run([str(tool), "--version"], capture_output=True, text=True, timeout=60,
                            check=True).stdout
    if (release := _RELEASE.search(stated)) is None:
        raise ValueError(f"{tool} --version states no CUDA release: {stated.strip()!r}")
    return tuple(map(int, release[1].split(".")))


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
    plugin's start checks. JAX_PLATFORMS naming no GPU of XLA's asks for the CPU
    or another platform (Rime's), and is not refused: XLA's CUDA builds are its own."""
    if gpus is None or not runs_on_gpu(env, XLA_GPU_PLATFORMS):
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
    for a program that never called that (`dew._process.ready_process`). A platform selection naming no GPU
    asks for the CPU, and is not refused: JAX_PLATFORMS's, or the live `jax_platforms` past it
    (`platform_env`, as the process's setup reads it; row 21716)."""
    import jax
    from jax.extend.backend import backends

    # The default client can be the CPU even when a trainer has an explicit GPU mesh.
    selected = platform_env()
    if not runs_on_gpu(selected) or not GPU_PLATFORMS.isdisjoint(backends()):
        return
    gpus = nvidia_gpus()
    if gpus is None:
        return
    refusal = cpu_only_refusal(selected, gpus, cuda_builds(), cuda_driver_version())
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


@functools.lru_cache(maxsize=64)
def _deterministic_ops_inline(raw: str) -> bool:
    return (_xla_flags.flag(raw, 'xla_gpu_deterministic_ops') or '').lower() in ('true', '1')


def deterministic_ops_requested() -> bool:
    """Whether the run asked XLA for deterministic ops.

    `--xla_gpu_deterministic_ops` orders the reductions of a GPU step and
    turns XLA's kernel measurements off, so every compilation picks the same
    kernels (docs/guides/checkpoints.md). Kernel selection reads this flag:
    `dew.nn.attention` keeps cudnn's fused attention away from a run that set
    it, and `dew._cache.enable_compilation_cache` gives it no stored picks.
    """
    raw = os.environ.get('XLA_FLAGS', '')
    if not raw:
        return False
    if _xla_flags.names_file(raw):
        return (_xla_flags.flag(raw, 'xla_gpu_deterministic_ops') or '').lower() in ('true', '1')
    return _deterministic_ops_inline(raw)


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
        _log.debug("no free memory read for GPU %d: %s", ordinal, str(error))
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
