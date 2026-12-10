"""The hardware generation every kernel selector in Dew keys on.

One key, read from the default device: `smXY` from a GPU's compute
capability, `v5e`/`v5p`/`v6e`/`v4` from a TPU's device kind, and the
platform name otherwise. Each generation's facts (`GpuTarget`, its
`Architecture`) are what a selector and a template's derivation read: a GPU
no row names takes its family's facts, so a selector admits an unseen member
of a known family by what its family takes, never by a list of measured
generations.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import functools
import inspect
import itertools
import logging
import os
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

from dew.nn.kernels.targets import (
    TARGETS,
    Architecture,
    GpuTarget,
    architecture,
    capability,
    shared_budget,
    tpu,
)

if TYPE_CHECKING:
    from jax.sharding import AbstractMesh, Mesh

    from dew.nn.derivative_kinds import TangentKind
    from dew.nn.numerics import Numerics

    from .selection import Refusal

_log = logging.getLogger(__name__)

@dataclasses.dataclass(frozen=True)
class Assumption:
    """The device `assumed` stands in for the default device's: its generation, its facts (`target`)
    where it was given them, whether its kernels are `interpreted` on this process's platform, and whether
    the program is compiled for any GPU of its generation (`portable`). Equal wherever the generation,
    every fact and the modes are (`stated`), as JAX's trace key reads it, not by a target's identity or
    its partial hash."""
    generation: str
    target: GpuTarget | None = dataclasses.field(default=None, compare=False, hash=False)
    facts: Hashable = None
    interpreted: bool = False
    portable: bool = False


def assumption() -> Assumption | None:
    """The device `assumed` stands in for in this thread, None outside it: one value, which JAX's trace
    and compile caches key on (`dew._cache.KERNEL_ASSUMED`) and every choice reads."""
    from dew import _cache

    return _cache.KERNEL_ASSUMED.value


@contextlib.contextmanager
def assumed(generation: str | GpuTarget | None, *, interpreted: bool = False,
            portable: bool = False) -> Iterator[None]:
    """Within the block, choose kernels as on a device of `generation` ('sm80'), whatever device this
    process has: `device_generation`, `bf16_dot_runs` and `triton_runs` answer for it, so every
    kernel choice and refusal acts as on that GPU while a step traces and lowers for one on
    a CPU (`dew.training._lowering`). Given a target's facts (a GPU no row names, its multiprocessors,
    shared memory, clock and bandwidth its own), `gpu_target` answers with them, so every launch is sized
    and costed by them alone. `interpreted`, the kernels run where the process places them (`backend` the
    placed platform's) by the device's own bundles and facts, which Mosaic GPU's interpreter runs
    (`interpreted_target`): an interpreted check of that device's route on a CPU. `portable`, the program
    is compiled for any GPU of the generation (a canonical target's compile-only devices,
    `compile_only_gpus`), not one host's own: a kernel whose compiled plan holds to its
    GPU's model alone (cuDNN's) does not lower in it. None assumes nothing. JAX keys its trace and compile
    caches on the device assumed (`dew._cache.KERNEL_ASSUMED`), so a function jitted for one traces again
    for another."""
    from dew import _facts

    if isinstance(generation, GpuTarget):
        value = Assumption(generation.generation, generation, _facts.stated(generation), interpreted,
                           portable)
    else:
        value = None if generation is None else Assumption(generation, interpreted=interpreted,
                                                           portable=portable)
    with reassumed(value):
        yield


@contextlib.contextmanager
def reassumed(value: Assumption | None) -> Iterator[None]:
    """Within the block, the device assumed is `value`, as `assumption` read it where `assumed` held it (a
    launch's placement, `tuning.Placement`): its generation, its target's facts and its modes alike; none
    where None."""
    from dew import _cache

    with _cache.KERNEL_ASSUMED(value), _cross_compiled(value):
        yield


def as_target(target: GpuTarget) -> contextlib.AbstractContextManager:
    """Within the block, the GPU in effect is `target` (`assumed` of it, where it is not the one in effect
    already): what a model asked for a given target reads, whatever target the call is made under (a
    register model's, `resources.register_model`; a launch's register proposal, `templates.base.Template`,
    rows 11987 and 12000)."""
    return contextlib.nullcontext() if target == gpu_target() else assumed(target)


def _cross_compiled(value: Assumption | None) -> contextlib.AbstractContextManager:
    """tokamax's kernels lowered for an assumed GPU on any host: tokamax checks the device a kernel runs on
    against this host's (its Triton attention raised "Not supported on cpu" for a step traced for a
    compile-only sm90 on a CPU, which with its check of the host set aside, `tokamax.config.cross_compile`,
    lowered and compiled for that GPU). Nothing where no GPU is assumed or its kernels run interpreted on
    this host's platform."""
    if value is None or value.interpreted or capability(value.generation) is None:
        return contextlib.nullcontext()
    import tokamax

    return tokamax.config.cross_compile(value=True)


class Choice(enum.StrEnum):
    """A kernel choice, declared once: the name `chosen` reads and a dispatch reports (`route`), which every
    selector (`selection.Op.choice`) and every site deciding without one (`chosen_kernel`) refers to by this
    object, never by its name."""

    ATTENTION = 'attention'
    ATTENTION_MAINLOOP = 'attention_mainloop'
    BLOCKWISE_FP8 = 'blockwise_fp8'
    DECODE = 'decode'
    DELTA_DECODE = 'delta_decode'
    DELTA_GATES = 'delta_gates'
    DIAGONAL_SCAN = 'diagonal_scan'
    GATE_UP = 'gate_up'
    GATED_MLP = 'gated_mlp'
    GATED_DELTA_RULE = 'gated_delta_rule'
    GEMM_EPILOGUE = 'gemm_epilogue'
    GEMM_PROLOGUE = 'gemm_prologue'
    GROUPED_MATMUL = 'grouped_matmul'
    HEAD = 'head'
    LAYER_SCAN = 'layer_scan'
    """How a decoder's stack compiles, decided without a selector (`dew.nn.backbones.decoder_stages.scanned`):
    "scanned" runs each run of like layers and each period's repeats under one scanned body; "plain", the
    default until a scanned step holds and takes no more than it (row 4074), runs every layer unrolled."""
    LINEAR_CE = 'linear_ce'
    LOW_RANK = 'low_rank'
    MEMORY_FORM = 'memory_form'
    """How an in-context memory's call of rows of one document runs, decided without a selector
    (`dew.nn.memory.InContextMemory`): "derived", the default, on its mini-batched form where the memory is
    one (`dew.nn.kernels.recurrence_inner`) and on its general path otherwise; "form" on its form, refusing a
    call the form cannot take; "general" on its general path."""
    MERGE = 'merge'
    """How a split walk's slices merge (`dew.nn.kernels.templates.merged`), decided without a selector:
    "mosaic", Mosaic GPU's launch, or "triton", Pallas Triton's (the default `merged._uses_mosaic` states)."""
    MXFP8 = 'mxfp8'
    NARROW_COPIES = 'narrow_copies'
    NVFP4 = 'nvfp4'
    NVFP4_BLOCK = 'nvfp4_block'
    PAGED_DECODE = 'paged_decode'
    QKV = 'qkv'
    RMS_NORM = 'rms_norm'
    ROUTER = 'router'
    SELECTIVE_SCAN = 'selective_scan'
    SHORT_CONV = 'short_conv'
    SPARSE_ATTENTION = 'sparse_attention'
    SSD = 'ssd'
    SWIGLU = 'swiglu'
    SYRK = 'syrk'
    WKV4 = 'wkv4'


CHOICES = frozenset(choice.value for choice in Choice)
"""The choices' names (`Choice`), those `chosen` may name (`dew.kernels.choices`)."""

PARITY = 1.05
"""The measured ratio to a reference within which a route is at parity with it, unrounded, the one bound every
default selection reads (5% either way is no reason to hold a route off), its peak memory measured beside it:
only a loss past it keeps a route off. A cell timed with no
memory beside it keeps the strict rule until one is measured (`grouped_cells.Scoreboard.at_parity`)."""

SITE_KERNELS: dict[Choice, frozenset[str]] = {Choice.NARROW_COPIES: frozenset({'on', 'off'}),
                                               Choice.LAYER_SCAN: frozenset({'plain', 'scanned'}),
                                               Choice.MERGE: frozenset({'mosaic', 'triton'}),
                                               Choice.MEMORY_FORM: frozenset({'derived', 'form', 'general'})}
"""The kernels of each choice a site decides without a selector (`chosen_kernel`), which `chosen` names
among: a selector's are its op's own, which its selection refuses a name outside of (`selection.select`);
one of these a site reads by name alone, a misspelt name read as not its kernel (`narrow_copies="of"`,
off)."""


@contextlib.contextmanager
def chosen(**kernels: str) -> Iterator[None]:
    """Within the block, a choice named in `kernels` runs that kernel whatever its selector would
    take, for an A/B of two kernels or a test of a kernel the selector does not take on this device.
    Nested blocks keep the outer block's other choices and restore its choices on exit. JAX keys its
    trace and compile caches on the choices (`dew._cache.KERNEL_CHOICES`), so a function jitted
    outside the block traces again within it."""
    from dew import _cache

    if unknown := set(kernels) - CHOICES:
        raise ValueError(f"no kernel choice is named {', '.join(sorted(unknown))}; "
                         f"the choices are {', '.join(sorted(CHOICES))}")
    for choice, kernel in kernels.items():
        if (known := SITE_KERNELS.get(Choice(choice))) is not None and kernel not in known:
            raise ValueError(f"{choice} has no kernel {kernel!r}; its kernels are {', '.join(sorted(known))}")
    named = {str(choice): kernel for choice, kernel in kernels.items()}
    with _cache.KERNEL_CHOICES(tuple(sorted({**dict(_cache.KERNEL_CHOICES.value), **named}.items()))):
        yield


@contextlib.contextmanager
def drawing() -> Iterator[None]:
    """Within the block, a model's draw of its variables (`dew.objectives.base.Objective.init`): its forward
    runs for the variables its modules make, and none of its values reaches the variables drawn, so every
    selector takes its op's generic program and reports no route (`selection.select`): no launch is derived,
    traced or certified at the draw's shapes, a dummy batch no step runs (row 11803: an every-template
    decoder's ahead compile certified its one-row draw's kernels, a large share of its main thread). JAX keys
    its trace and compile caches on it (`dew._cache.DRAWING`)."""
    from dew import _cache

    with _cache.DRAWING(1):
        yield


def draws() -> bool:
    """Whether this thread traces a model's draw of its variables (`drawing`)."""
    from dew import _cache

    return _cache.DRAWING.value > 0


def numerics() -> Numerics:
    """The run's numerics in effect (`run_precision`), the defaults outside any: JAX keys its trace and
    compile caches on them (`dew._cache.NUMERICS`), so a function jitted under one run's traces again
    under another's."""
    from dew import _cache
    from dew.nn.numerics import Numerics

    held = _cache.NUMERICS.value
    return Numerics() if held is None else held


@contextlib.contextmanager
def run_precision(policy: Numerics) -> Iterator[None]:
    """Within the block, programs trace under a run's numerics' products and forms
    (`dew.nn.numerics.Numerics`): every product that states no precision at `policy.matmul`
    (`jax.default_matmul_precision` through `configured_precision`; "default" leaves JAX's configuration
    as it stands), and each op's accurate form where its forms are "accurate", the attention template's
    among them, which reads them here (`numerics`, the one seam of a run's forms). The dtypes are the
    model's and the optimizer's own fields, which the run sets from the numerics: a bf16 operand has
    lost its bits before any product reads it, whatever its precision. A low-precision recipe the projections
    declare none of (`projections.RECIPES`) is refused here, where a run's numerics take effect."""
    from dew import _cache
    from dew.nn.kernels.projections import RECIPES
    from dew.nn.precision import configured_precision

    if policy.low_precision is not None and policy.low_precision.recipe not in RECIPES:
        raise ValueError(f"a low-precision recipe is one of {tuple(RECIPES)}, not "
                         f"{policy.low_precision.recipe!r}")
    with configured_precision(policy.matmul), _cache.NUMERICS(policy):
        yield


PALLAS_CHOICES = frozenset({'pallas', 'fla'})
"""The kernel names that run Dew's Pallas or Triton kernels, which lower through JAX's Pallas
Triton backend for a GPU only: what the CPU dry run lowers (`dew.training._lowering`) and the kernel
lab verifies on the GPU. 'flash' and 'cudnn' name CUDA libraries."""


INTERPRETED_GENERATION = "sm90"
"""The generation whose bundles and facts an interpreted launch takes where no GPU is assumed
(`interpreted_target`): wgmma's, whose producer role, TMA rings and barriers Mosaic GPU's interpreter
models; the algebra pass prices a CPU process's forms by its facts too (`dew.algebra.setting.target`)."""


def interpreted_target() -> GpuTarget:
    """The target an interpreted launch runs a bundle of (`templates.bundles.of`) and is sized by: the GPU
    `assumed` stands in for, else `INTERPRETED_GENERATION`'s, so a CPU's check of a device's route runs
    that device's bundles at its facts (`assumed(..., interpreted=True)`)."""
    found = assumption()
    return gpu_target() if found is not None and found.generation.startswith('sm') else gpu_target(
        INTERPRETED_GENERATION)


def gpu_target(identifier: str | None = None) -> GpuTarget:
    """The target for a generation, reported device kind or case-insensitive lab alias.

    None is this process's first device's (or the facts `assumed` was given): its generation is
    `device_generation`'s, the one seam that `assumed` and tests set, and its
    device kind only picks the SKU's peaks within that generation; a real GPU the table names no SKU of
    keeps its own kind, so its peaks stay unknown, while an assumed or patched
    generation takes the generation's canonical device. SKU queries retain
    that SKU's peaks. Unknown kinds have empty resources.
    """
    if identifier is None and (found := assumption()) is not None and found.target is not None:
        return found.target
    if identifier is None:
        import jax

        # Within `assumed`, the assumed generation's target, this process's own device picking its SKU's
        # peaks where it is of that generation: no device of the call's placement is read, which a
        # compile-only one (an abstract mesh of GPUs a CPU process lowers for) has none of. Else the device
        # the call is placed on (`placed_device`).
        device = jax.local_devices()[0] if assumption() is not None else placed_device()
        # A device of this process's or a compile-only one; an abstract mesh's states its kind alone.
        real = isinstance(device, jax.Device) and device.platform == 'gpu' and assumption() is None
        if real and gpu_placed():
            _one_kind(_run_devices())
        return _resolved(device, device_generation(), real)
    if identifier in TARGETS:
        return TARGETS[identifier]
    for target in TARGETS.values():
        if identifier.lower() in target.aliases:
            return target
    matches = [(len(prefix), target) for target in TARGETS.values()
               for prefix in target.device_kind_prefixes if identifier.startswith(prefix)]
    if matches:
        return dataclasses.replace(max(matches, key=lambda entry: entry[0])[1], device_kind=identifier)
    return GpuTarget(identifier, identifier, host_links={})


def built_target(generation: str, multiprocessors: int | None = None, memory: int | None = None,
                 device_kind: str | None = None) -> GpuTarget:
    """The GPU a program compiled ahead is built for: the CUDA `generation`'s target (`gpu_target`), or where
    the build states the `device_kind` it runs on, that part's within the generation (a GH200's measured
    rates, latencies and peaks against the canonical H100's; a kind the table names no part of keeps the
    generation's canonical target, as a GPU of an unnamed kind does), with the `multiprocessors` its build
    states, where it states them (an H100 PCIe's 114 against the canonical H100's 132), else the target's
    own, and the `memory` a device holds where it states it (an A100 of 40 GB's bytes, a call's footprint
    held to them by `device_memory`), else the least of the target's parts (`GpuTarget.memory`). What a
    build's XLA target (`target_config`), its launches (`assumed`) and the target its loader holds it to
    (`dew.training.ahead.BuildTarget`) all read. Refused where the kind is a part of another generation's."""
    target = gpu_target(generation)
    if device_kind is not None:
        part = gpu_target(device_kind)
        # A kind the table names no part of resolves to a target of no generation of its own, its kind its
        # generation (`gpu_target`'s last branch): such a build keeps the generation's canonical target.
        named = part.generation != part.device_kind
        if named and part.generation != target.generation:
            raise ValueError(f"a {device_kind} is an {part.generation} GPU, not one of {generation}")
        if named:
            target = part
    if multiprocessors is not None and multiprocessors <= 0:
        raise ValueError(f"a GPU states a positive count of multiprocessors, not {multiprocessors}")
    if memory is not None and memory <= 0:
        raise ValueError(f"a GPU states a positive count of bytes, not {memory}")
    return dataclasses.replace(target, multiprocessors=multiprocessors or target.multiprocessors,
                               memory=memory or target.memory)


def gpu_mesh(mesh: Mesh | AbstractMesh, generation: str | GpuTarget) -> AbstractMesh:
    """`mesh`'s axes over abstract devices of the CUDA `generation` ('sm80'), none of which this process
    needs: a program traced on it, under `assumed(generation)`, lowers its Pallas kernels to Triton, and
    its Mosaic GPU kernels to that GPU's instructions, for that GPU on any host (`dew.training.ahead.Lowered`;
    the kernel benchmark's oracle). Its devices state their compute capability, which Mosaic GPU lowers for
    (its `utils._infer_arch`; a device that states none it takes for sm90's, and an sm80 kernel's cp.async
    waits do not lower), as a mesh of compile-only devices of the generation does (`compile_only_gpus`, whose
    `abstract_mesh` a caller holding one takes), so one GPU's programs trace on one abstract mesh (row
    3915). It is the abstract mesh of the generation's compile-only devices with `mesh`'s axes (platform
    `gpu`, the generation's multiprocessors as cores, its device kind and capability), so a program traced
    on it and one traced on those devices key one abstract mesh; an attached GPU's is the same where its kind,
    cores and capability are. A program traced on it lowers with `lowering_platforms=('cuda',)`: JAX resolves
    a `gpu` platform it is not given through the backends this process has."""
    from jax.sharding import AbstractDevice, AbstractMesh
    # A generation's canonical GPU, or a target's own SKU (an attached GPU's facts, `gpu_target()`).
    target = generation if isinstance(generation, GpuTarget) else gpu_target(generation)
    version = capability(target.generation)
    if not target.generation.startswith('sm') or target.shared_limit is None or version is None:
        raise ValueError(f"no CUDA target for {generation!r}")
    device = AbstractDevice(device_kind=target.device_kind, num_cores=target.multiprocessors, platform='gpu',
                            compute_capability='.'.join(map(str, version)))
    return AbstractMesh(mesh.axis_sizes, mesh.axis_names, axis_types=mesh.axis_types, abstract_device=device)


# The first GPU generation with bf16 tensor cores (Ampere). Below it XLA
# rejects the BF16_BF16_F32 dot algorithm at run time ("UNIMPLEMENTED:
# Unsupported algorithm on the current device(s): ALG_DOT_BF16_BF16_F32"),
# cuDNN's fused attention refuses bf16 ("SDPA FP16/BF16 requires SM80"), and
# Triton does not compile; measured on a T4 (sm75), 2026-09-22.
BF16_GPU = 80


def cuda_toolkit() -> str | None:
    """The CUDA toolkit the installed JAX CUDA plugin was built with, as a GPU's device description states
    its runtime and compile-time toolkit versions (`GpuDeviceInfoProto`'s `runtime_version`,
    `compile_time_toolkit_version`: XLA's `ParseCudaVersion` of `1000 * major + 10 * minor`, 12090 as
    '12.9.0'): what a compile-only target compiles for, as its node's run does; None where no CUDA plugin is
    installed."""
    from jax._src.lib import cuda_versions as plugin

    if plugin is None:
        return None
    built = int(plugin.cuda_runtime_build_version())
    return f"{built // 1000}.{built % 1000 // 10}.0" if built > 0 else None


def target_config(target: GpuTarget, memory: int | None = None) -> str:
    """The `gpu_device_info` XLA compiles for, from the GPU `target` a build states (`built_target`: its
    CUDA generation's, its multiprocessors its own where stated): its compute capability, the shared memory
    a block may opt into, its multiprocessors, clock and bandwidth, its multiprocessor's and a block's
    limits (`Multiprocessor`) and its fp32 lanes (`Architecture.vector_per_clock`); CUDA's grid limits for the
    rest. The fields past the capability and shared memory only steer XLA's own fusions, never a Triton
    kernel's code. From Hopper on, its capability states the architecture-specific features (sm_90a,
    sm_100a, sm_120a), which Mosaic GPU's PTX targets: left unspecified, an sm120's assembled for plain
    sm_120 and refused its own PTX ('.target sm_120a cannot be compiled for architecture sm_120'). Its
    device memory `memory` where a build states it, else the least of the target's parts (`GpuTarget.memory`),
    never none: XLA's memory-driven passes compiled a recurrence's gradient for a GPU of 0 bytes to values
    O(1) wrong (a GH200 running a step compiled ahead for compile-only sm90 GPUs of no stated memory, row
    8768). Its L2 where the target states it (`l2_bytes`): XLA fuses by it, and a compile-only A100 stating
    none fused a recurrence gradient's sums apart from its host's compile of it (row 9609). Its CUDA runtime
    and compile-time toolkit versions from the installed CUDA plugin (`cuda_toolkit`): XLA's
    `GemmRewriter` requires runtime >= 12.0.0 to emit `__cublas$lt$matmul$f8`, and a compile-only sm90 stating
    none (`0.0.0`) widened FP8 dots to fp16 `__cublas$lt$matmul` (rows 12983, 12984)."""
    generation = target.generation
    version = capability(generation)
    shared, multiprocessors = target.shared_limit, target.multiprocessors
    clock, bandwidth = target.clock_hz, target.memory_bandwidth
    memory = target.memory if memory is None else memory
    # Its fp32 lanes, two FLOPs a clock each (a fused multiply-add), as its architecture states them.
    fp32 = target.architecture.vector_per_clock
    if (version is None or shared is None or multiprocessors is None or clock is None or bandwidth is None
            or fp32 is None or memory is None):
        raise ValueError(f"no CUDA target states {generation!r}'s compile facts")
    major, minor = version
    multiprocessor = target.multiprocessor
    l2 = "" if target.l2_bytes is None else f"\n  l2_cache_size: {target.l2_bytes}"
    toolkit = cuda_toolkit()
    versions = ("" if toolkit is None else
                f'\n  runtime_version: "{toolkit}"\n  compile_time_toolkit_version: "{toolkit}"')
    return f"""gpu_device_info {{
  threads_per_block_limit: {multiprocessor.block_threads}
  threads_per_warp: {multiprocessor.warp_threads}
  shared_memory_per_block: {multiprocessor.block_shared}
  shared_memory_per_core: {shared + multiprocessor.reserved_shared}
  threads_per_core_limit: {multiprocessor.resident_threads}
  core_count: {multiprocessors}
  fpus_per_core: {int(fp32) // 2}
  block_dim_limit_x: 2147483647
  block_dim_limit_y: 65535
  block_dim_limit_z: 65535
  memory_bandwidth: {int(bandwidth)}{l2}
  device_memory_size: {memory}
  clock_rate_ghz: {clock / 1e9}
  shared_memory_per_block_optin: {shared}
  cuda_compute_capability {{
    major: {major}
    minor: {minor}
    feature_extension: {"ACCELERATED_FEATURES" if major >= 9 else "NONE"}
  }}
  registers_per_core_limit: {multiprocessor.registers}
  registers_per_block_limit: {multiprocessor.block_registers}{versions}
}}
platform_name: "CUDA"
device_description_str: "{target.device_kind}"
"""


def compile_only_gpus(generation: str, count: int = 1, memory: int | None = None,
                      multiprocessors: int | None = None, share: float | None = None) -> tuple:
    """`count` compile-only devices of the CUDA `generation`, none attached: XLA's CUDA backend compiles a
    program over them, a mesh's collectives included, as for that many of the generation's GPUs, of the
    `multiprocessors` a build states where it states them (`built_target`). `memory` states each GPU's
    memory, its total bytes as the GPU states them (`nvidia-smi`'s total): XLA's scheduler and
    rematerialization read it as the target's (`device_memory_size`), and every admission of a program
    compiled for these devices reads the allocator's limit derived from it (`dew._devices.allocator_limit`,
    `dew._devices.STATED_GPUS`), as the GPU's own allocator states it, at `share`, the pool's share in the
    run that loads their programs: Dew's own (`DEW_SHARE`, a constant) where none is given, never this
    process's (`pool_share`). Devices of two shares are two (each its record), however alike otherwise.
    Absent `memory`, the devices state no memory to an admission (a step is compiled ahead for them only where
    it is stated, `compile_ahead`), and XLA compiles for the least of the generation's parts
    (`target_config`)."""
    from dew._devices import DEW_SHARE, STATED_GPUS, StatedGpu

    if memory is not None:
        positive_memory(memory)
    held = DEW_SHARE if share is None else share
    stated = built_target(generation, multiprocessors).multiprocessors
    devices = _compile_only_gpus(generation, count, memory, stated, held)
    if memory is not None:
        STATED_GPUS.update(dict.fromkeys(devices, StatedGpu(memory, held)))
    return devices


def positive_memory(memory: int) -> None:
    """Refuse a GPU's stated memory that is not a positive count of bytes."""
    if memory <= 0:
        raise ValueError(f"a GPU states a positive count of bytes, not {memory}")


@functools.cache
def _compile_only_gpus(generation: str, count: int, memory: int | None,
                       multiprocessors: int | None, share: float) -> tuple:
    """`compile_only_gpus`, one topology for each GPU however a caller states it (the generation's own
    multiprocessors as None or as their count), and for each `share` its loading run takes, which the
    topology does not read: devices of their own, so each holds its own record (`StatedGpu`)."""
    import jax.experimental.topologies as topologies

    config = target_config(built_target(generation, multiprocessors), memory)
    topology = topologies.get_topology_desc("dew-compile", "cuda", target_config=config,
                                            topology=f"1x1x{count}")
    return tuple(topology.devices[:count])


def _multiprocessors(device) -> int | None:
    """`device`'s streaming multiprocessors. jax's Device declares no such
    field, and a CUDA device reports them as its cores, so it is read at this
    boundary; a device without one gives None."""
    return getattr(device, 'core_count', None)


def _shared_memory(device) -> int | None:
    """The shared memory, in bytes, a block of `device` may hold once a kernel opts in. jax's Device
    declares no such field, and a CUDA device reports it among its attributes as XLA describes it
    (`shared_memory_per_block_optin`), so it is read at this boundary; a device without one gives
    None."""
    return getattr(device, 'shared_memory_per_block_optin', None)


@functools.cache
def _driver_facts(ordinal: int, read: Callable[[int, int], int | None]) -> tuple[tuple[str, float], ...]:
    """The visible GPU `ordinal`'s facts jax's Device does not carry, as the CUDA driver reports them
    (`read`: an attribute of a GPU, `dew._devices.gpu_attribute`), read once a process: its
    multiprocessor clock, its device-memory bandwidth (twice the memory clock times the bus's bytes, as
    CUDA's deviceQuery derives it) and its L2 cache's bytes; none where no driver loads."""
    from dew._devices import CLOCK_RATE, GLOBAL_MEMORY_BUS_WIDTH, L2_CACHE_SIZE, MEMORY_CLOCK_RATE

    clock, memory_clock, bus, l2 = (read(ordinal, attribute) for attribute in (
        CLOCK_RATE, MEMORY_CLOCK_RATE, GLOBAL_MEMORY_BUS_WIDTH, L2_CACHE_SIZE))
    clocks = (() if clock is None or memory_clock is None or bus is None else
              (('clock_hz', clock * 1e3), ('memory_bandwidth', 2 * memory_clock * 1e3 * bus / 8)))
    return (*clocks, *(() if l2 is None else (('l2_bytes', l2),)))


def _one_kind(devices) -> None:
    """Refuse a run whose processes read their facts from GPUs of different kinds: every process traces
    the same program, so the kernel choices each makes from the first GPU it places a call on
    (`gpu_target`, `placed_device`) must be the same, which first GPUs of one kind give. A process's other
    GPUs take no part."""
    first = {}
    for device in sorted(devices, key=lambda device: device.id):
        first.setdefault(device.process_index, device.device_kind)
    kinds = sorted(set(first.values()))
    if len(kinds) > 1:
        raise ValueError(f"the run's processes read their kernel facts from GPUs of {len(kinds)} kinds "
                         f"({', '.join(kinds)}); each traces the same program, so their first GPUs must "
                         "be of one kind")


def runtime_facts(target: GpuTarget, device, *, read: Callable[[int, int], int | None] | None = None
                  ) -> GpuTarget:
    """`target` with the facts a real CUDA `device` reports of itself in place of the table's: its
    multiprocessors, its block's shared memory, its clock, memory bandwidth and L2 cache from the CUDA
    driver (`_driver_facts`, read by `read`, `dew._devices.gpu_attribute` by default), read free at
    runtime, its family's facts its capability's (`architecture`). A GPU the table does not name so
    keeps every resource a kernel's requirements and cost read. A compile-only GPU (`compile_only_gpus`, a
    serialized topology's) states its multiprocessors and shared memory itself and has no ordinal the
    driver knows (its `local_hardware_id` None): nothing of it is asked of the driver, which on a host whose
    GPUs are hidden loads with no device to answer (rows 6717, 7924: a build with CUDA_VISIBLE_DEVICES=""
    refused with "CUDA driver error 100")."""
    if read is None:
        from dew._devices import gpu_attribute
        read = gpu_attribute
    ordinal = device.local_hardware_id
    facts = {'multiprocessors': _multiprocessors(device), 'shared_limit': _shared_memory(device),
             **(dict(_driver_facts(ordinal, read)) if ordinal is not None else {})}
    return dataclasses.replace(target, **{name: value for name, value in facts.items() if value is not None})


def fp8_tensor_cores(generation: str) -> bool:
    """Whether `generation`'s tensor cores multiply FP8 (`Architecture.fp8`); none outside every family Dew
    knows."""
    found = architecture(generation)
    return found is not None and found.fp8


def device_generation() -> str:
    """Return the hardware generation of the devices a call is placed on.

    The generation is 'sm89' for a GPU of compute capability 8.9, 'v6e' for a
    TPU v6e, and the platform's name otherwise; within `assumed`, the one it
    names. A call placed off the process's default backend (`placed_platform`),
    as a host-layout run's on a GPU host's CPU, takes its platform's name, so
    every choice keyed on the target follows it there.
    """
    import jax
    if (found := assumption()) is not None:
        return found.generation
    platform = placed_platform()
    if platform != jax.default_backend() and (platform != 'gpu' or
                                               jax.sharding.get_abstract_mesh().abstract_device is None):
        return platform
    return _generation(placed_device())


def _generation(device) -> str:
    """`device`'s own generation: a CUDA device's by its compute capability, a TPU's by its kind, another
    platform's its name."""
    from dew._devices import _lowering_target

    platform, cc = _lowering_target(device)
    if cc is not None:
        return 'sm' + cc.replace('.', '')
    if platform == 'tpu':
        return gpu_target(device.device_kind or 'tpu').generation
    return platform or device.platform


def device_target(device) -> GpuTarget:
    """`device`'s own target, whatever `assumed` says, as `gpu_target` resolves this process's first device
    unassumed (`_resolved`): its generation (`_generation`), its kind's SKU and, a CUDA device's, the facts it
    reports of itself (`runtime_facts`), its multiprocessors among them. What a program compiled for a target
    is checked against before it loads (`dew.training.ahead.BuildTarget`)."""
    import jax

    physical = device.platform == 'gpu' and not isinstance(device, jax.sharding.AbstractDevice)
    return _resolved(device, _generation(device), physical)


@dataclasses.dataclass(frozen=True)
class GpuFacts:
    """The facts Dew's kernels read of a GPU, read-only (`gpu_facts`): its part (the device kind), CUDA
    `generation` and compute `capability`, its `multiprocessors`, their clock (`clock_hz`), its memory's
    bandwidth (bytes a second) and L2 cache (`l2_bytes`), the shared memory a block may stage
    (`shared_per_block`, bytes), a multiprocessor's 32-bit `registers`, the most a thread holds
    (`thread_registers`) and the most threads and blocks resident on it at once, the dense tensor peaks by
    dtype (`dense_peaks`, FLOP a second), and the matrix instruction families it issues and the kernel
    bundles Dew's templates compose there (`bundles`, for bf16 operands). A fact no source states is None."""

    part: str
    generation: str
    capability: tuple[int, int] | None
    multiprocessors: int | None
    clock_hz: float | None
    memory_bandwidth: float | None
    l2_bytes: int | None
    shared_per_block: int
    registers: int | None
    thread_registers: int | None
    resident_threads: int | None
    resident_blocks: int | None
    dense_peaks: Mapping[str, float]
    instruction_families: tuple[str, ...]
    bundles: tuple[str, ...]


def gpu_facts(part: str | None = None) -> GpuFacts:
    """The facts Dew's kernels read of a GPU (`GpuFacts`), read from the target they resolve, never a copy
    of it: the GPU a call is placed on where `part` is None (`placed_device`), what its driver reports of
    itself (multiprocessors, shared memory, clocks and L2, `runtime_facts`), or, within `assumed`, the
    assumed part's; else a named part's, by generation ('sm90'), device kind ('NVIDIA H100 80GB HBM3') or
    alias ('a100'). Raises `ValueError` for a call placed on no GPU and for a part Dew knows nothing of."""
    from dew.nn.kernels.templates import bundles

    if part is None and assumption() is None and (placed := placed_device()).platform != 'gpu':
        raise ValueError(f"the device a call is placed on is a {placed.platform}, not a GPU; "
                         f"name a part to read its facts")
    target = gpu_target(part)
    if capability(target.generation) is None:
        raise ValueError(f"Dew knows no GPU named {part!r}")
    resources = target.architecture.multiprocessor
    return GpuFacts(
        part=target.device_kind, generation=target.generation, capability=capability(target.generation),
        multiprocessors=target.multiprocessors, clock_hz=target.clock_hz,
        memory_bandwidth=target.memory_bandwidth, l2_bytes=target.l2_bytes,
        shared_per_block=shared_budget(target),
        registers=resources and resources.registers,
        thread_registers=resources and resources.thread_registers,
        resident_threads=resources and resources.resident_threads,
        resident_blocks=resources and resources.resident_blocks,
        dense_peaks=MappingProxyType(dict(target._part(target.dense_peaks) or {})),
        instruction_families=target.architecture.issuers,
        bundles=tuple(bundle.name for bundle in bundles.layouts(target.generation, 'bfloat16')))


@functools.lru_cache(maxsize=64)
def _resolved(device, generation: str, real: bool) -> GpuTarget:
    """`device`'s target within `generation`: its kind picks the SKU's peaks within it, and where the table
    names no SKU of that kind of the generation, a `real` device keeps its own kind, so its peaks stay
    unknown, and another takes the generation's canonical device; a `real` one carries the facts it reports
    (`runtime_facts`). Resolved once a device and generation: a device's kind and facts are its own for the
    process, and a trace asks for its target tens of thousands of times."""
    kind = device.device_kind
    target = gpu_target(kind)
    if target.generation != generation:
        canonical = TARGETS.get(generation, GpuTarget(generation, kind, host_links={}))
        target = dataclasses.replace(canonical, device_kind=kind) if real else canonical
    return runtime_facts(target, device) if real and capability(generation) is not None else target


def chosen_kernel(choice: Choice, default: str) -> str:
    """The kernel `chosen` names for `choice` within its block, else `default`: a choice a site decides
    without a selector (a step's narrow copies), its kernels `SITE_KERNELS`' (`default` among them)."""
    from dew import _cache

    assert default in SITE_KERNELS[choice], (choice, default)
    return dict(_cache.KERNEL_CHOICES.value).get(choice, default)


INHERENT = 'inherent'
"""The row of a limit no implementation of the kernel lifts (`Refusal.row`)."""


@dataclasses.dataclass(frozen=True)
class Route:
    """One dispatch's decision, made from the target's facts (`device_generation`, the call's shapes
    and dtypes, the binary's architectures), never the host's placement: `kernel` is what the target
    runs for `choice` at `site` (module:function), `preferred` what it runs where nothing refuses (`chosen`,
    or its selector's preference), `refusal` why `preferred` did not take the
    call, and `forced` the kernel the call named or `chosen` named, which forced the choice (None where the
    selector chose). A route is generic exactly where `kernel != preferred`. The host runs `kernel` or
    refuses the call (`selection.Unlowerable`): no kernel lowers in another's place."""

    choice: Choice
    kernel: str
    preferred: str
    refusal: Refusal | None
    target: str
    site: str
    forced: str | None = None


class _Routes:
    """The routes a `routes` block collected; hashed by identity, as `dew._cache.KERNEL_ROUTES` keys
    on it."""

    def __init__(self) -> None:
        self.found: list[Route] = []


@contextlib.contextmanager
def routes(*, alone: bool = False) -> Iterator[list[Route]]:
    """Collect every `Route` a dispatch reports while code runs or traces in the block, in order: what
    a step's trace within `assumed(target)` on a CPU shows of that target's kernels. Each block is a
    fresh collection JAX keys its traces on (`dew._cache.KERNEL_ROUTES`), so a function traced before
    traces, and reports, again; a block nested in another reports to both, unless `alone` (a decision
    that traces a call it may not take, the compile point's, whose routes no program runs)."""
    from dew import _cache

    collected = _Routes()
    enclosing = () if alone else _cache.KERNEL_ROUTES.value
    with _cache.KERNEL_ROUTES((*enclosing, collected)):
        yield collected.found


def route_marks() -> tuple[tuple[_Routes, int], ...]:
    """Each open `routes` block's collection beside how many routes it holds now: where a trace that may be
    abandoned begins (`withdrawn`)."""
    from dew import _cache

    return tuple((collected, len(collected.found)) for collected in _cache.KERNEL_ROUTES.value)


def withdrawn(marks: tuple[tuple[_Routes, int], ...]) -> None:
    """The routes each collection of `marks` (`route_marks`) recorded since, dropped: an abandoned trace's,
    whose program none runs (a trace a settle refused, `report.settled_trace`)."""
    for collected, held in marks:
        del collected.found[held:]


def reported(found: Sequence[Route]) -> None:
    """Report `found`, routes a trace's dispatches reported, again, each as its dispatch did (`published`): a
    trace held and reused (`dew.algebra.fusion`'s regions, a decision cached by its key) reports the routes it
    took where its program is written."""
    for each in found:
        published(each)


def _site() -> str:
    """The module and function of the first caller outside this module and the selector."""
    frame = inspect.currentframe()
    while frame is not None and frame.f_globals.get('__name__') in (__name__, 'dew.nn.kernels.selection'):
        frame = frame.f_back
    return '?' if frame is None else f"{frame.f_globals.get('__name__')}:{frame.f_code.co_qualname}"


# Each (choice, kernel, refusal) `route` has logged in this process.
_logged: set[tuple[str, str, str]] = set()


def route(choice: Choice, *, kernel: str, preferred: str | None = None, refusal: Refusal | None = None,
          forced: str | None = None) -> Route:
    """Report the dispatch of `choice` to `kernel`, the one call every dispatch site makes once it has
    decided (`dew.nn.kernels.selection.select`): `routed`'s route, `published`."""
    return published(routed(choice, kernel=kernel, preferred=preferred, refusal=refusal, forced=forced))


def routed(choice: Choice, *, kernel: str, preferred: str | None = None, refusal: Refusal | None = None,
           forced: str | None = None) -> Route:
    """The route of a dispatch of `choice` to `kernel`, reported nowhere: what a caller asking which kernel
    would run holds until the dispatch it decides runs (`published`; `selection.decided`). `preferred`
    defaults to the kernel `chosen` names, else `kernel`."""
    from dew import _cache

    preferred = preferred or dict(_cache.KERNEL_CHOICES.value).get(choice) or kernel
    return Route(choice, kernel, preferred, refusal, device_generation(), _site(), forced)


def published(found: Route) -> Route:
    """`found`, a dispatch that runs, reported: every `routes` block open records it, and a call off its
    preferred kernel is logged once a process for each kernel and refusal at INFO, naming both and the
    refusal's reason; one that runs the preferred kernel logs nothing. A draw's dispatch (`drawing`) is none
    of the run's: reported nowhere, whoever publishes it (`selection.select`, a route decided ahead of its
    dispatch, `dew.nn.attention.dispatched_route`)."""
    from dew import _cache

    if draws():
        return found
    choice, kernel, preferred, refusal, generation = (found.choice, found.kernel, found.preferred,
                                                      found.refusal, found.target)
    for collected in _cache.KERNEL_ROUTES.value:
        collected.found.append(found)
    detail = '' if refusal is None else refusal.detail
    if preferred != kernel and (choice, kernel, detail) not in _logged:
        _logged.add((choice, kernel, detail))
        _log.info("%s runs %r, not %r, on %s: %s", choice, kernel, preferred, generation, detail)
    return found


def _held_still(forward: Callable, portable: Callable, kind: TangentKind) -> Callable:
    """`linear_tangent`'s forward without `nested`: run on its operands held still (`stop_gradient`), its
    output alone taking `portable`'s tangent where an outer order differentiates it, what it saves none:
    held still whole, a second order lost its loss's curvature, `J^T H J` (row 8648)."""
    import jax

    from dew.nn.derivatives import contracted, declared_tangent

    def tangent(primals, tangents):
        # The output's own tangent is zero: it is computed from operands held still. Its value the attached
        # output again, so a third order takes its tangent too (8573's head review: 32 where 48). An operand
        # no tangent reaches is held still (a symbolic zero, `symbolic_tangent`), as the nested forward's
        # rule holds it: its zero direction never meets an infinite factor (a square root's at zero, of a
        # side an attention's prologue reads).
        output, *operands = primals
        return attached(output, *operands), symbolic_tangent(portable, tuple(operands), tuple(tangents[1:]),
                                                             output)

    def holding(output, *operands):
        del operands
        return output

    attached = contracted("test_an_embedding_lookup_holds_every_order")(
        declared_tangent(kind, holding, tangent, symbolic_zeros=True))

    def run(*operands, **options):
        output, saved = forward(*jax.lax.stop_gradient(operands), **options)
        return attached(output, *operands), saved

    return run


def symbolic_tangent(portable: Callable, operands, tangents, output):
    """`portable(*operands)`'s tangent along `tangents`, for a custom JVP rule declared with symbolic zeros
    (`dew.nn.derivatives.live_tangent`: `operands` a tree, None leaves dropped as JAX flattens them, the
    moving leaves alone perturbed, none moving `output`'s symbolic zeros). A kernel's portable tangent
    (`linear_tangent`) and a group's exact sum's (`dew.algebra.scan._portable_pair_jvp`) alike."""
    from dew.nn.derivatives import live_tangent

    return live_tangent(portable, operands, tangents, output)


def linear_tangent(forward: Callable, backward: Callable, portable: Callable, *, kind: TangentKind,
                   live_cotangents: bool = False, zero_cotangents: bool = False,
                   primal: Callable | None = None, nested: bool = True,
                   unread: tuple[int, ...] = (), traced: bool = False, live_forward: bool = False,
                   wide_orders: bool = False) -> Callable:
    """A fused kernel as one function of its operands, differentiated at every order through
    `portable`, the same arithmetic in XLA, while every level of it runs the kernels.
    `forward(*operands)` gives the kernel's output and what its backward reads (`saved`, a tree of
    arrays); `backward(saved, operands, cotangent)` gives the operands' cotangents, a tuple; and
    `portable(*operands)` gives the output. The output's derivative is one custom JVP whose tangent is
    `portable`'s, evaluated as a linear map that transposes to `backward` (`linear_map`): forward mode
    (`jax.jvp`, `jax.linearize`) takes the portable tangent however a jit or a scan staged the call, and
    reverse mode runs the backward kernel, through a vjp or through a jvp that a shard_map or a scan then
    transposes. The forward and the backward are custom JVPs of their own whose tangents are
    `portable`'s and its pullback's, so a higher order (`jax.jvp` of `jax.grad`, `jax.grad` of
    `jax.jvp`) differentiates through XLA while each level's value comes from the kernels; what
    `saved` holds is a function of the operands, whose tangents carry it. This composes with
    `jax.vmap` of a gradient, the gradient of a `jax.vmap` and forward over reverse. Each is declared as
    the caller's `kind` (`dew.nn.derivatives.declared_tangent`), which the algebra pass reads: a kernel's
    glue (`KernelGlue`), a rule its numerics need as written (`Protected`) or algebra's own (`Algebra`).

    With `live_cotangents`, `backward(saved, operands, cotangent, live)` gives the cotangents of the operands
    at the indices `live` alone, those a reverse pass differentiates, so a frozen operand's cotangent is never
    formed; with `live_forward` (not `nested`) `forward(*operands, live=live)` is told that tuple, `saved` may
    depend on it and `backward` reads it with it. With `zero_cotangents`, an output no reverse pass reaches
    (its cotangent a symbolic zero) reaches `backward` as None, so a kernel forms nothing for it (an output
    another product reads in place of its derivative, `gemm`'s `applied`); a higher order's pullback reads
    zeros there. The operands at `unread` positions, which no derivative reads (`portable` and `backward`
    alike: a value only the forward multiplies, `gemm`'s `applied`), are no residual of the derivative: it
    holds each as an empty array of its dtype, so a remat policy that saves the other operands recomputes
    nothing to form it. `primal(*operands)` gives the output where no derivative is taken (a kernel that saves
    nothing), `forward`'s where None. Without `nested`, a derivative's level runs `forward` on its operands
    held still (`_held_still`), not as a custom JVP of its own: a value it names (`checkpoint_name`) is a
    residual a remat policy can keep, and no order differentiates the kernels' forward, whose custom VJP takes
    none (what it saves reaches `pulled` alone, whose tangent reads the operands': a jvp of a gradient through
    a named kernel reached Mosaic GPU's call, row 2655). With `traced`, orders past the first differentiate
    `forward` and `backward` as written (row 8656: the turned rule's crossing form). With `wide_orders` (a
    launch the binder binds, `dew.nn.derivatives._launched`, its cotangents live), the pullback whose tangent
    a higher order takes sums its routes as the launch's first order does, wide where routes meet and typed
    elsewhere (`widening.wide_pullback`, row 13588)."""
    import jax
    import jax.numpy as jnp
    from jax.custom_derivatives import SymbolicZero, zero_from_primal

    from dew.nn.derivatives import contracted, declared_tangent, held_tangent

    def produced_jvp(primals, tangents):
        output, saved = produced(*primals)
        moved = symbolic_tangent(portable, primals, tangents, output)
        # `saved` reaches only `pulled`, whose tangent reads the operands' instead.
        return (output, saved), (moved, zero_from_primal(saved))

    def producing(*operands):
        return forward(*operands)

    produced = contracted("test_an_embedding_lookup_holds_every_order")(
        declared_tangent(kind, producing, produced_jvp, symbolic_zeros=True))

    def pulled_by(saved, operands, cotangent, live):
        arguments = (saved, operands, cotangent) if live is None else (saved, operands, cotangent, live)
        return backward(*arguments)

    def pulled_jvp(live, primals, tangents):
        saved, operands, cotangent = primals
        _, doperands, dcotangent = tangents
        pullback = functools.partial(_portable_pullback, portable, live=live, wide=wide_orders,
                                     zero_cotangents=zero_cotangents)
        value = pulled(saved, operands, cotangent, live)
        return value, symbolic_tangent(pullback, (operands, cotangent), (doperands, dcotangent), value)

    pulled = pulled_by if traced else contracted("test_an_embedding_lookup_holds_every_order")(
        declared_tangent(kind, pulled_by, pulled_jvp, nondiff_argnums=(3,), symbolic_zeros=True))
    level = forward if traced else produced if nested else _held_still(forward, portable, kind)

    def bounded_jvp(primals, tangents):
        # Only the perturbed operands are the linear map's: its transpose takes no known zero.
        directions = jax.tree.leaves(tangents, is_leaf=lambda leaf: isinstance(leaf, SymbolicZero))
        live = [index for index, direction in enumerate(directions)
                if not isinstance(direction, SymbolicZero)]
        output, saved = (functools.partial(level, live=tuple(live)) if live_forward else level)(*primals)
        if not live:
            return output, zero_from_primal(output)

        def tangent(residuals, moving):
            return held_tangent(portable, residuals[0], [index in live for index in range(len(directions))],
                                moving, None)

        def transposed(residuals, cotangent):
            operands, saved = residuals
            pulled_back = jax.tree.leaves(pulled(saved, operands, cotangent, tuple(live) if live_cotangents
                                                 else None))
            # Each typed as its operand varies at the map's boundary (`linear_map`'s transpose).
            return pulled_back if live_cotangents else [pulled_back[index] for index in live]

        moving = [directions[index] for index in live]
        # The tangent typed as the output it perturbs, its sharding included: traced from `portable`'s
        # tangent, every reverse pass traced the portable math's forward mode for its type alone (a gated
        # delta net layer's training step's trace on an H100's lowering, row 3142).
        typed = jax.tree.map(lambda leaf: jax.typeof(leaf).to_tangent_aval(), output)
        held = tuple(jnp.zeros((0,), operand.dtype) if index in unread and operand is not None else operand
                     for index, operand in enumerate(primals))
        return output, linear_map(tangent, transposed, (held, saved), moving, out_aval=typed,
                                  zero_cotangents=zero_cotangents)

    def bounding(*operands):
        return forward(*operands)[0] if primal is None else primal(*operands)

    return contracted("test_an_embedding_lookup_holds_every_order")(
        declared_tangent(kind, bounding, bounded_jvp, symbolic_zeros=True))


def _portable_pullback(portable: Callable, operands, cotangent, live: tuple[int, ...] | None, *, wide: bool,
                       zero_cotangents: bool):
    """`portable`'s pullback at `operands` of its outputs' `cotangent`, the function whose tangent
    `linear_tangent`'s pulled rule takes (a higher order's): the cotangents of the operands' leaves at `live`
    (as the reverse pass's `backward` takes them), every operand's where None; an output no reverse pass
    reached (None, with `zero_cotangents`) pulled back as zeros of its type, from the outputs the pullback's
    own vjp traced. The cotangent is read by those outputs' tree (`flatten_up_to`): a structural None output
    (a meaning's `(x * x, None)`) holds no cotangent, an array output one, None where no pass reached it
    (row 15871). `wide` (a bound launch's `wide_orders`, its cotangents live) sums its routes as the launch's
    first order does (`widening.wide_pullback`), JAX's own VJP else."""
    import jax

    from dew.nn import programs, widening

    if not wide or live is None:
        outputs, pull = jax.vjp(portable, *operands)
        whole = pull(_unreached_zeros(cotangent, outputs) if zero_cotangents else cotangent)
        return whole if live is None else tuple(jax.tree.leaves(whole)[index] for index in live)
    count = len(jax.tree.leaves(operands))
    moving, fill = programs.holes(operands, [index in live for index in range(count)])

    def typed(*values):
        return portable(*fill(values))

    return tuple(widening.wide_pullback(typed, moving, cotangent))


def _unreached_zeros(cotangent, outputs):
    """`cotangent` with zeros where no reverse pass reached an output (None), each of its output's full type
    (its sharding and manual axes, `zeros_like` of the output as the portable program traced it), read by the
    outputs' tree (`flatten_up_to`: a structural None holds none)."""
    import jax
    import jax.numpy as jnp

    flat, structure = jax.tree.flatten(outputs)
    arrived = structure.flatten_up_to(cotangent)
    return structure.unflatten([jnp.zeros_like(output) if each is None else each
                                for each, output in zip(arrived, flat, strict=True)])


def linear_map(apply: Callable, pullback: Callable, residuals, moving, *, out_aval=None,
               zero_cotangents: bool = False, traced_tangent: bool = False, summed_first: bool = False,
               residual_tangent: Callable | None = None):
    """`apply(residuals, moving)`, linear in `moving`, whose transpose is `pullback(residuals, cotangent)`
    (the cotangents of `moving`, a tree like it): one `jax.experimental.hijax.HiPrim`, so reverse mode
    runs `pullback` whether it reaches the map through a vjp or through a jvp that a shard_map, a scan
    or `jax.linear_transpose` transposes, and under `jax.vmap` too, where the map is one of `apply` and
    `pullback` mapped over the batch. A pullback reading residuals that vary over a checked map's axes its
    moving operand does not may return each device's partial of that operand's cotangent: the map sums it
    to the operand's type as it accumulates it, once, a batch's each lane before its lanes add
    (`lanes.batched_pullback`).
    Its tangent is the map of the moving tangents plus `apply`'s own derivative in `residuals` (a higher
    order's). `out_aval`, where given, is the output's type (a tree of avals like it), which `apply` is then
    traced for only where forward mode runs it. With `zero_cotangents`,
    a leaf of the cotangent that is a symbolic zero reaches `pullback` as None, not zeros. With
    `traced_tangent`, for an `apply` whose derivatives at every order are declared (an aligned sum's), its
    tangent is one jvp of `apply` in the residuals and moving leaves a tangent reaches, the others held as
    constants, and reverse mode past the map's own transpose (`pullback`'s) that tangent's, `apply`'s
    declared ones: split into the map and its residuals' part, an aligned sum's two parts added overflowed to
    inf - inf, and a zero direction met an infinite factor, NaN (row 8757). With `summed_first`, for a
    pullback that narrows (an exact widening's cast back), a batch that reaches the map through its cotangent
    alone pulls back the batch's cotangent summed in its own type, once: pulled back by element and summed
    after, each element rounded first, and two that cancel overflowed to NaN (base reviews 279405f7f F1 and
    7fa8fe6c2 F1: a general pullback keeps map-then-reduce, its partial sums its own). With
    `residual_tangent`, the map's tangent in its residuals is `residual_tangent(residuals, residual_tangents,
    moving, output)` (None for a residual no direction reaches), a map again, where `apply`'s arithmetic has
    no derivative of its own in them or JAX's of it would lose one (a kernel's, a double-float walk's error
    terms, an exact sum's integer limbs): a walk's the same walk driven by each coefficient's tangent times
    the state it multiplies, a bilinear map's itself with the residual's tangent moving (`bilinear_map`),
    each order again such a map."""
    import jax

    # The output's type as `apply` traces it, its sharding included: a shape and dtype alone
    # (`jax.eval_shape`'s) drop an explicit axis's, and reverse mode would hand the pullback its cotangent
    # unsharded (row 1759).
    if out_aval is None:
        traced, shapes = jax.make_jaxpr(apply, return_shape=True)(residuals, moving)
        out_aval = jax.tree.unflatten(jax.tree.structure(shapes), traced.out_avals)
    in_avals = jax.tree.map(jax.typeof, (residuals, moving))
    primitive = _linear_primitive()(apply, pullback, in_avals, out_aval, zero_cotangents, traced_tangent,
                                    summed_first, residual_tangent)
    return primitive(residuals, moving)


def bilinear_map(apply: Callable, pull_first: Callable, pull_second: Callable, first, second):
    """`apply(first, second)`, linear in each operand apart (a product, an exact pair sum's pullback through
    a matrix's), whose transposes are `pull_first(second, cotangent)` and `pull_second(first, cotangent)`:
    one linear map in `first` (`linear_map`) whose tangent in `second` is the map in `second` again
    (`residual_tangent`), and its in `first` this one, so every order is `apply` of two operands, each a
    point's or a direction's, never JAX's derivative of `apply`'s arithmetic (an exact sum's integer
    limbs), its transposes the stated ones."""
    import jax
    import jax.numpy as jnp

    def held(moved, operand):
        # A leaf no direction reaches (None) a zero of its operand's leaf, so `apply` reads arrays alone.
        return jax.tree.map(lambda leaf, given: jnp.zeros_like(leaf) if given is None else given, operand,
                            moved, is_leaf=lambda leaf: leaf is None)

    def in_first(second, first):
        def crossed(second, moved, first, _):
            return in_second(first, held(moved, second))

        return linear_map(lambda second, first: apply(first, second), pull_first, second, first,
                          residual_tangent=crossed)

    def in_second(first, second):
        def crossed(first, moved, second, _):
            return in_first(second, held(moved, first))

        return linear_map(apply, pull_second, first, second, residual_tangent=crossed)

    return in_first(second, first)


def _zero(leaf) -> bool:
    """Whether a tangent leaf is a symbolic zero (`hijax.Zero`)."""
    from jax.experimental import hijax

    return isinstance(leaf, hijax.Zero)


def _all_zero(tangents) -> bool:
    """Whether every leaf of `tangents` is a symbolic zero."""
    import jax

    return all(_zero(leaf) for leaf in jax.tree.leaves(tangents, is_leaf=_zero))


def _instantiated(tangents):
    """`tangents` with each symbolic zero an array of its tangent type: float0's for an integer leaf."""
    import jax
    from jax.experimental import hijax

    return jax.tree.map(hijax.instantiate_zeros, tangents, is_leaf=_zero)


def _nothing(out_aval):
    """A tangent of `out_aval`'s type no direction reaches: its symbolic zeros."""
    import jax
    from jax.experimental import hijax

    return jax.tree.map(lambda aval: hijax.Zero(aval.to_tangent_aval()), out_aval)


def _held_jvp(apply, structure, primals, tangents, out_aval):
    """`apply(*primals)`'s tangent in the leaves `tangents` reaches (by `structure`), the others held as
    constants (`programs.holes`: a zero beside an infinite one was 0 inf, NaN, row 8757), an output none
    reaches its symbolic zero (`programs.reached_tangent`)."""
    import jax

    from dew.nn import programs

    directions = structure.flatten_up_to(tangents)
    live = [direction is not None and not _zero(direction) for direction in directions]
    moving, fill = programs.holes(primals, live)
    if not moving:
        return _nothing(out_aval)
    return programs.reached_tangent(
        lambda primals, directions: jax.jvp(lambda *moved: apply(*fill(moved)), primals, directions)[1],
        moving, itertools.compress(directions, live), _nothing(out_aval))


def _lanes_tangent(stated: Callable, residual_axes, moving_axes, mapped: dict) -> Callable:
    """A batched linear map's tangent in its residuals (`linear_map`'s `residual_tangent`): each lane's,
    a residual tangent none reaches (None) unmapped beside its lanes', the output batched at its front."""
    import jax

    def batched(residuals, tangents, moving, output):
        axes = jax.tree.map(lambda axis, tangent: None if tangent is None else axis, residual_axes, tangents,
                            is_leaf=lambda leaf: leaf is None)
        return jax.vmap(stated, in_axes=(residual_axes, axes, moving_axes, 0), **mapped)(
            residuals, tangents, moving, output)

    return batched


@functools.cache
def _linear_primitive() -> type:
    """`linear_map`'s primitive, defined at its first call: this module imports no JAX of its own."""
    import jax
    import jax.numpy as jnp
    from jax._src.core import unmapped_aval
    from jax.experimental import hijax

    from dew.nn.kernels import lanes

    class Linear(hijax.HiPrim):
        apply: Callable
        pullback: Callable
        zero_cotangents: bool
        traced_tangent: bool
        summed_first: bool
        residual_tangent: Callable | None
        """`linear_map`'s two functions, its flags (`zero_cotangents`, `traced_tangent`, `summed_first`) and
        its tangent in its residuals (`residual_tangent`), `params` that `HiPrim` makes attributes."""

        def __init__(self, apply, pullback, in_avals, out_aval, zero_cotangents=False, traced_tangent=False,
                     summed_first=False, residual_tangent=None):
            self.in_avals, self.out_aval = in_avals, out_aval
            self.params = {"apply": apply, "pullback": pullback, "zero_cotangents": zero_cotangents,
                           "traced_tangent": traced_tangent, "summed_first": summed_first,
                           "residual_tangent": residual_tangent}
            super().__init__()

        def expand(self, *args):
            residuals, moving = args
            return self.apply(residuals, moving)

        def transpose(self, out_ct, *maybe_accums):
            from dew.nn.sharding import summed_to

            residuals, moving = maybe_accums
            if _all_zero(out_ct):
                return
            held = (jax.tree.map(lambda leaf: None if _zero(leaf) else leaf, out_ct, is_leaf=_zero)
                    if self.zero_cotangents else _instantiated(out_ct))
            pulled = self.pullback(residuals, held)
            accums = jax.tree.leaves(moving, is_leaf=lambda leaf: isinstance(leaf, hijax.GradAccum))
            # Each cotangent summed to its accumulator's type, which JAX's own check reads, once, here: a
            # pullback reading residuals a checked map splits gives each device its partial of a replicated
            # operand's, which the accumulator refuses unsummed.
            for accum, value in zip(accums, jax.tree.leaves(pulled), strict=True):
                if isinstance(accum, hijax.GradAccum):
                    accum.accum(summed_to(value, accum.aval))

        def jvp(self, primals, tangents):
            residuals, moving = primals
            d_residuals, d_moving = tangents
            if self.traced_tangent:
                return self(residuals, moving), _held_jvp(self.apply, self.in_tree, primals, tangents,
                                                         self.out_aval)
            output, terms = self(residuals, moving), []
            if not _all_zero(d_moving):
                terms.append(self(residuals, _instantiated(d_moving)))
            if self.residual_tangent is not None and not _all_zero(d_residuals):
                given = jax.tree.map(lambda leaf: None if _zero(leaf) else leaf, d_residuals, is_leaf=_zero)
                terms.append(self.residual_tangent(residuals, given, moving, output))
            elif not _all_zero(d_residuals):
                # The residuals' own, the moving leaves held still (base review 0c6ef9c11 F2).
                held = (d_residuals, jax.tree.map(lambda _: None, moving))
                terms.append(_held_jvp(self.apply, self.in_tree, primals, held, self.out_aval))
            if not terms:
                return output, _nothing(self.out_aval)
            # A lone part kept, its sign (`0 + -0.0` is +0); a symbolic zero dropped beside any other part.
            return output, jax.tree.map(lambda *parts: functools.reduce(
                jnp.add, [part for part in parts if not _zero(part)] or parts[:1]), *terms, is_leaf=_zero)

        lin, linearized = hijax.linearize_from_jvp
        vjp_fwd, vjp_bwd_retval = hijax.vjp_from_jvp

        def batch(self, axis_data, args, dims):
            # A linear map again, of `apply` and `pullback` mapped, so a batch transposes to the pullback.
            residual_axes, moving_axes = dims
            mapped = {"axis_size": axis_data.size, "axis_name": axis_data.name,
                      "spmd_axis_name": axis_data.spmd_name or axis_data.explicit_mesh_axis}

            def applied(residuals, moving):
                return jax.vmap(self.apply, in_axes=(residual_axes, moving_axes), **mapped)(residuals, moving)


            # The moving operands' types as the batch holds them, every lane together: a batch split over a
            # mesh axis (`spmd_axis_name`) types each lane without the axis (`in_avals`'), which its lanes
            # together vary over.
            types = [jax.typeof(leaf) for leaf in jax.tree.leaves(args[1])]
            pulled = lanes.batched_pullback(self.pullback, types, residual_axes, moving_axes, mapped,
                                            summed_first=self.summed_first)
            # Its type the map's batched at its front, `apply` untraced till forward mode runs it (row 15230).
            size, mesh_axis = axis_data.size, axis_data.explicit_mesh_axis
            batched = jax.tree.map(lambda aval: unmapped_aval(size, 0, aval, mesh_axis), self.out_aval)
            return (linear_map(applied, pulled, *args, out_aval=batched, zero_cotangents=self.zero_cotangents,
                               traced_tangent=self.traced_tangent, summed_first=self.summed_first,
                               residual_tangent=None if self.residual_tangent is None else _lanes_tangent(
                                   self.residual_tangent, residual_axes, moving_axes, mapped)),
                    jax.tree.map(lambda _: 0, self.out_aval))

    return Linear


def bf16_dot_runs() -> bool:
    """Return whether the default device multiplies bf16 operands into an fp32 sum as one dot algorithm.

    That algorithm is BF16_BF16_F32. Every TPU and CPU has it, and so does a
    GPU from generation `BF16_GPU` on.
    """
    generation = device_generation()
    return not generation.startswith('sm') or int(generation[2:]) >= BF16_GPU


LAUNCHED_TRIPS = ('cuda', 'rocm')
"""The lowering platforms whose XLA loops run each trip's kernels as launches of their own (a GPU's: a
binary search's log2(K) trips cost a speculative verify far more than its attention), so a loop unrolled into
one program saves a launch a trip; a CPU's and a TPU's loop runs within its one program."""


def by_trips[T](branch: Callable[..., Callable[[], T]]) -> T:
    """`branch(launched=...)()` for the platform a program lowers for (`jax.lax.platform_dependent`),
    `launched` whether that platform's loop trips are launches of their own (`LAUNCHED_TRIPS`): a loop's
    choice to unroll where that saves the launches, and to stay a loop elsewhere."""
    import jax

    return jax.lax.platform_dependent(**{platform: branch(launched=True) for platform in LAUNCHED_TRIPS},
                                      default=branch(launched=False))


def placed_platform() -> str:
    """The platform of the devices the context places a call on: the set mesh's, else the default
    device's (`jax.default_device`), else `jax.default_backend()`, 'gpu' for CUDA's and ROCm's. A
    host-layout run builds and steps its CPU-owned state on a GPU host's CPU, and every choice keyed
    on the platform follows it there."""
    import jax
    device = jax.sharding.get_abstract_mesh().abstract_device or jax.config.jax_default_device
    if device is None:
        return jax.default_backend()
    platform = device if isinstance(device, str) else device.platform
    return 'gpu' if platform in ('cuda', 'rocm') else platform


def _fact[**Question, Answer](reader: Callable[Question, Answer]) -> Callable[Question, Answer]:
    """`reader` declared a fact a trace reads (`dew._facts.traced_fact`), at its first read: this module
    loads importing neither Dew nor JAX, as tools/reference_runs reads its targets (`reference_source`)."""
    declared: list[Callable[Question, Answer]] = []

    @functools.wraps(reader)
    def read(*question: Question.args, **named: Question.kwargs) -> Answer:
        if not declared:
            from dew import _facts

            declared.append(_facts.traced_fact(reader))
        return declared[0](*question, **named)

    return read


@_fact
def cutlass_built() -> dict[str, str | None]:
    """The generation of the installed dew_cutlass's kernels each CUDA GPU Dew names runs, as the wheel
    dispatches on its compute capability (`dew_cutlass.architecture`, the one statement of it), None for
    one it runs none on or where the wheel is not installed: what CUTLASS's eligibility reads
    (`cutlass_build`). A call's route reads the wheel's presence and its build, so a
    program lowered without it, or with another build, is another program, which no executable kept for the
    first is handed for (training.md §6)."""
    import importlib.util

    spec = importlib.util.find_spec('dew_cutlass')
    return _cutlass_built_by(None if spec is None else spec.origin)


def cutlass_build(target: GpuTarget) -> str | None:
    """The generation of the installed dew_cutlass's kernels `target` runs (`cutlass_built`'s), None where it
    runs none or the wheel is not installed: what CUTLASS's eligibility and tile read."""
    return cutlass_built().get(target.generation)


@functools.cache
def _cutlass_built_by(origin: str | None) -> dict[str, str | None]:
    """`cutlass_built`'s map for the dew_cutlass found at `origin` (None, none installed): read once a
    build."""
    import importlib

    capabilities = {name: found for name in sorted(TARGETS) if (found := capability(name)) is not None}
    if origin is None:
        return dict.fromkeys(capabilities)
    wheel = importlib.import_module('dew_cutlass')
    return {name: wheel.architecture(*found) for name, found in capabilities.items()}


@_fact
def gpu_placed() -> bool:
    """Whether a call runs on this process's own GPU: what a CUDA library call needs, which its trace
    asks the installed plugin about and its lowering the devices, where `backend()` also takes an
    assumed GPU. A step traced for an assumed GPU (`lower_for`) lowers without devices, even on a
    GPU host, so it makes none."""
    import jax
    return assumption() is None and jax.default_backend() == 'gpu' and placed_platform() == 'gpu'


@_fact
@functools.cache
def host_memory_share() -> int:
    """A CPU device's share of the memory this process can hold, in bytes: the least of its host's physical
    memory, its control groups' limits (`_cgroups.memory_limits`: a container's, a service's) and its address
    space's (`RLIMIT_AS`), over the process's CPU devices, which share it (a forced count of them). Read once
    a process, which none of them changes in, where every attention call a trace sized read the files again
    (a measurable share of a U-Net layout cell's draws)."""
    import resource

    import jax

    from dew import _cgroups

    limits = [os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
              *(limit for _, limit in _cgroups.memory_limits())]
    address, _ = resource.getrlimit(resource.RLIMIT_AS)
    if address != resource.RLIM_INFINITY:
        limits.append(address)
    return min(limits) // max(1, jax.local_device_count('cpu'))


@_fact
def device_memory() -> int | None:
    """The bytes one device a call is chosen for holds: the least allocator limit of the devices this
    process places it on (`placed_devices`; `bytes_limit` as `dew._devices.device_memory` states it, what an
    allocation fails against: an attached device's allocator under the process's memory fraction, a
    compile-only GPU's stated memory at its share, none for one whose memory no one stated); an assumed and
    absent GPU's datasheet's (`GpuTarget.memory`); a CPU's share of the process's (`host_memory_share`); None
    where none is known (an assumed TPU, a device that states none)."""
    platform = backend()
    if platform == 'cpu':
        return host_memory_share()
    if assumption() is None:
        import jax

        from dew import _devices

        # An AOT mesh names the target but has no local allocator to query.
        override = _target_override()
        if isinstance(override, jax.sharding.AbstractDevice):
            return None
        devices = (override,) if override is not None else _placed()
        # A compile-only device has no allocator to ask (`Device.memory_stats` refuses one no process
        # addresses): its stated memory, or none.
        limits = [stats['bytes_limit'] for device in devices
                  if 'bytes_limit' in (stats := _devices.device_memory(device))]
        return min(limits, default=None)
    return gpu_target().memory if platform == 'gpu' else None


def placed_devices() -> list:
    """This process's devices the context places a call on, as `placed_platform` reads the context: a set
    mesh's own (`jax.set_mesh`), in its order; else the default device where one is (`jax.default_device`);
    else the local devices of the placed platform."""
    return list(_placed())


def placed_device():
    """The target device for lowering: the concrete placement's first local device,
    unless an explicit abstract mesh replaces its target for this trace."""
    return _target_override() or _placed()[0]


def _target_override():
    """JAX's target in an abstract-only context or one overriding a concrete mesh.

    A matching abstract mesh still refers to the concrete devices (and their own
    resources). An abstract mesh with no device declares no target of its own:
    JAX uses its default device, not the shadowed mesh's device.
    """
    import jax
    from jax._src import mesh as mesh_lib
    from jax.extend.backend import get_default_device

    concrete = mesh_lib.get_concrete_mesh()
    abstract = jax.sharding.get_abstract_mesh().abstract_device
    if concrete is None or concrete.empty:
        return abstract
    if abstract != concrete.abstract_mesh.abstract_device:
        return abstract or get_default_device()
    return None


def _placed() -> Sequence:
    """`placed_devices`, as the context holds them: a set mesh's own devices of this process are its cached
    list, which a trace's tens of thousands of target reads take without a copy."""
    import jax
    from jax._src import mesh as mesh_lib

    mesh = mesh_lib.get_concrete_mesh()
    if mesh is not None and not mesh.empty and mesh.local_devices:
        return mesh.local_devices
    device = jax.config.jax_default_device
    if (jax.sharding.get_abstract_mesh().abstract_device is None and device is not None
            and not isinstance(device, str)):
        return [device]
    return jax.local_devices(backend=placed_platform())


def _run_devices():
    """The devices of every process a call runs on, whose first in each process the kind guard reads
    (`_one_kind`): a set mesh's, else the run's."""
    import jax
    from jax._src import mesh as mesh_lib

    mesh = mesh_lib.get_concrete_mesh()
    return mesh.devices.flat if mesh is not None and not mesh.empty else jax.devices()


def backend() -> str:
    """The platform a call's code is chosen for: `placed_platform()`, or within `assumed` the
    assumed generation's, 'gpu' for an `smXY` and 'tpu' for a TPU's, so a choice keyed on the
    platform acts as on that device while a step traces for it on another; an `interpreted` assumption's
    the placed platform's, where its kernels run."""
    if (found := assumption()) is None or found.interpreted:
        return placed_platform()
    generation = found.generation
    if generation.startswith('sm'):
        return 'gpu'
    if generation in TARGETS and tpu(TARGETS[generation]):
        return 'tpu'
    return generation


def lowering_capability() -> tuple[int, int] | None:
    """The CUDA compute capability a call's kernels lower for, as Mosaic GPU infers its architecture:
    within a non-interpreted `assumed`, its generation's; else the placed device's (`placed_device`,
    concrete or a compile-only mesh's abstract one), whichever backend the process opened. None off a CUDA
    GPU, or interpreted."""
    found = _lowering_generation()
    return None if found is None else capability(found)


def lowering_architecture() -> Architecture | None:
    """The instruction family a call's kernels lower for (`lowering_capability`'s generation's), whose
    lowering's facts a kernel's count reads (`Architecture.control`); None where `lowering_capability` is."""
    found = _lowering_generation()
    return None if found is None else architecture(found)


def _lowering_generation() -> str | None:
    """The assumed or placed GPU target, before any conversion to a CUDA capability.
    A ROCm target is not an SM generation; interpretation targets no GPU compiler."""
    if (found := assumption()) is not None:
        return None if found.interpreted else found.generation
    device = placed_device()
    return _generation(device) if device.platform in ('gpu', 'cuda', 'rocm') else None


def lowering_platform() -> str | None:
    """The platform JAX lowers a call's code for, as `lax.platform_dependent` names it: within a
    non-interpreted `assumed`, its generation's (`cuda` for an `smXY`, `tpu` for a TPU's); else the placed
    platform's (`placed_platform`), a GPU's its device's (`placed_device`, concrete or a compile-only mesh's
    abstract one: `programs.lowering_platform`). None where those facts do not name it (an abstract GPU
    device stating no compute capability)."""
    from dew.nn import programs

    if (platform := backend()) != 'gpu':
        return platform
    if (found := assumption()) is not None and not found.interpreted:
        return 'cuda'
    return programs.lowering_platform(placed_device())


def cuda_at_least(major: int, minor: int) -> bool:
    """Whether this lowering targets CUDA at or above the required compute capability."""
    cc = lowering_capability()
    return cc is not None and cc >= (major, minor)


def triton_runs() -> bool:
    """Whether Pallas Triton lowers portable kernels for this target, not a native qualification.

    The pinned Pallas lowering handles ROCm and CUDA, not oneAPI or an unspecified GPU.
    Its CUDA compiler requires sm80. A schedule using CUDA instructions or CUDA resource
    assumptions checks `cuda_at_least` instead; a ROCm lowering needs its own PJRT to execute.
    """
    name = _lowering_generation()
    if name == 'rocm':
        from jax.experimental.pallas import triton

        try:
            return triton.get_gpu_info().arch_name.startswith('gfx')
        except ValueError:  # No target recognized by the pinned Pallas frontend.
            return False
    cc = capability(name) if name is not None else None
    return cc is not None and cc >= (8, 0)
