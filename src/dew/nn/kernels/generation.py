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
import contextvars
import dataclasses
import enum
import functools
import inspect
import itertools
import logging
import math
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

from dew import _cache, _keys, _xla_flags
from dew._devices import CUDA_LOWERINGS, RIME_PLATFORMS, cuda_platform, is_gpu
from dew._records import scoped
from dew.nn.kernels.targets import (
    TARGETS,
    GpuTarget,
    architecture,
    capability,
    named_target,
    register_bundles,
    shared_budget,
    tpu,
)

if TYPE_CHECKING:
    from jax.sharding import AbstractMesh, Mesh

    from dew._cache import Carried
    from dew.nn.numerics import Numerics

    from .selection import Refusal
    from .tuning import Observed

_log = logging.getLogger(__name__)

@_cache.cached_hash
@dataclasses.dataclass(frozen=True)
class Assumption:
    """The device `assumed` stands in for the default device's: its generation, its facts (`target`)
    where it was given them, whether its kernels are `interpreted` on this process's platform, whether
    the program is compiled for any GPU of its generation (`portable`), and whether Rime's PJRT plugin
    compiles it (`rime`), not XLA (`xla_lowers`). Equal wherever the generation, every fact and the modes
    are (`stated`), as JAX's trace key reads it, not by a target's identity or its partial hash."""
    generation: str
    target: GpuTarget | None = dataclasses.field(default=None, compare=False, hash=False)
    facts: Hashable = None
    interpreted: bool = False
    portable: bool = False
    rime: bool = False


def assumption() -> Assumption | None:
    """The device `assumed` stands in for in this thread, None outside it: one value, which JAX's trace
    and compile caches key on (`dew._cache.KERNEL_ASSUMED`) and every choice reads."""
    from dew import _cache

    return _cache.KERNEL_ASSUMED.value


@contextlib.contextmanager
def assumed(generation: str | GpuTarget | None, *, interpreted: bool = False,
            portable: bool = False, rime: bool = False) -> Iterator[None]:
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
    GPU's model alone (cuDNN's) does not lower in it. `rime`, Rime's PJRT plugin compiles the program for
    that generation (`xla_lowers` false), not XLA. None assumes nothing. JAX keys its trace and compile
    caches on the device assumed (`dew._cache.KERNEL_ASSUMED`), so a function jitted for one traces again
    for another."""
    from dew import _facts

    if isinstance(generation, GpuTarget):
        value = Assumption(generation.generation, generation, _facts.stated(generation), interpreted,
                           portable, rime)
    else:
        value = None if generation is None else Assumption(generation, interpreted=interpreted,
                                                           portable=portable, rime=rime)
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
    """Select `target` while preserving the active execution and interpretation modes."""
    if target == gpu_target():
        return contextlib.nullcontext()
    found = assumption()
    return assumed(target, interpreted=found is not None and found.interpreted,
                   portable=found is not None and found.portable, rime=found is not None and found.rime)


def unplaced[T](work: Callable[[], T],
                within: Sequence[Callable[[], contextlib.AbstractContextManager[None]]] = ()) -> T:
    """`work()` with no mesh in context (`programs.meshless`), on the GPU the call is placed on
    (`as_target`), a compile-only one a mesh alone names among them, in the blocks `within` makes: a launch
    traced there as a device runs it is planned and priced on the facts its call's dispatch reads
    (`dew._rime.rows_dispatch.target_facts`), not on this process's default device's. The target and the
    blocks are taken up within `meshless`'s swaps, set and put back with them, interrupts held, so none
    leaves the call's trace without its mesh, or with this GPU assumed past it."""
    from dew.nn import programs

    target = gpu_target()
    return programs.meshless(work, within=(lambda: as_target(target), *within))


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
    BLOCKWISE_FP8 = 'blockwise_fp8'
    DECODE = 'decode'
    DELTA_DECODE = 'delta_decode'
    DELTA_GATES = 'delta_gates'
    DIAGONAL_SCAN = 'diagonal_scan'
    GATE_UP = 'gate_up'
    GATED_DELTA_RULE = 'gated_delta_rule'
    GATED_MLP = 'gated_mlp'
    GATED_READ = 'gated_read'
    GEMM_EPILOGUE = 'gemm_epilogue'
    GROUPED_MATMUL = 'grouped_matmul'
    INDEXER_SCORES = 'indexer_scores'
    """A lightning indexer's heads' relus of a query's agreements with every key its queries share, summed
    over its heads, in a launch of their own (`dew.nn.sparse_selection.INDEXER_SCORES`)."""
    LAYER_SCAN = 'layer_scan'
    """How a decoder's stack compiles, decided without a selector (`dew.nn.backbones.decoder_stages.scanned`):
    "scanned" runs each run of like layers and each period's repeats under one scanned body; "plain" runs
    every layer unrolled. Where a run names neither, a trainer's state stores its runs stacked
    (`decoder_stages.trained`; a run's config names no other form, `dew.config.Diagnostics`), and every
    stack, a step's and a decode's alike, follows its store (`decoder_stages.scanned`); "plain" named around
    a trainer is a check's reference arm."""
    LINEAR_CE = 'linear_ce'
    LOW_RANK = 'low_rank'
    MEMORY_BLEND = 'memory_blend'
    """A cross-pass memory's lanes mixed by its Sinkhorn-normalized matrix and blended toward the pass's total
    at its rates (`dew.nn.kernels.norm_swiglu.memory_blend`)."""
    MEMORY_FORM = 'memory_form'
    """How an in-context memory's call of rows of one document runs, decided without a selector
    (`dew.nn.memory.InContextMemory`): "derived", the default, on its mini-batched form where the memory is
    one (`dew.nn.kernels.recurrence_inner`) and on its general path otherwise; "form" on its form, refusing a
    call the form cannot take; "general" on its general path."""
    MIXED_SOURCES = 'mixed_sources'
    """A depth read's sources scored and weighed in one pass over them: Rime's launch or XLA's arithmetic
    (`dew.nn.kernels.mixed_sources.MIXED_SOURCES`)."""
    MX_QUANTIZE = 'mx_quantize'
    MXFP8 = 'mxfp8'
    NARROW_COPIES = 'narrow_copies'
    NVFP4 = 'nvfp4'
    NVFP4_BLOCK = 'nvfp4_block'
    NVFP4_QUANTIZE = 'nvfp4_quantize'
    PAGED_DECODE = 'paged_decode'
    PROLOGUE_PULLBACK = 'prologue_pullback'
    """An entrywise GEMM prologue's pullback where no product's epilogue carries it: Rime's row map or XLA's
    fusion (`dew.nn.kernels.templates.gemm.pulled.PULLED`)."""
    QKV = 'qkv'
    RMS_NORM = 'rms_norm'
    ROUTED_SUM = 'routed_sum'
    """A token's routes' rows read at their slots and summed in route order, weighed or not: an expert
    dispatch's combine and its routes' reverse (`dew.nn.kernels.routed.ROUTED`)."""
    ROUTER = 'router'
    SELECTED_BITS = 'selected_bits'
    """A selection of a row's entries packed as each query's keys' bits, the words the attention's walks read
    (`dew.nn.sparse_selection.SELECTED_BITS`)."""
    SELECTIVE_SCAN = 'selective_scan'
    SHORT_CONV = 'short_conv'
    SINKHORN = 'sinkhorn'
    """A hyper-connection's or a cross-pass memory's mixing matrices, their softmax normalized by Sinkhorn's
    alternating sums (`dew.nn.kernels.norm_swiglu.softmax_sinkhorn`)."""
    SPARSE_ATTENTION = 'sparse_attention'
    SSD = 'ssd'
    STREAM_MIX = 'stream_mix'
    """An mHC residual stream write (`dew.nn.hyper_connections.mix_streams`) via `rime.mhc_stream_mix`
    (`dew.nn.kernels.norm_swiglu.mhc_stream_mix`)."""
    SWIGLU = 'swiglu'
    TOP_K = 'top_k'
    WKV4 = 'wkv4'


CHOICES = frozenset(choice.value for choice in Choice)
"""The choices' names (`Choice`), those `chosen` may name (`dew.kernels.choices`)."""

PARITY = 1.05
"""The measured ratio to a reference within which a route is at parity with it, unrounded, the one bound every
default selection reads (5% either way is no reason to hold a route off): only a loss past it keeps a route
off (`routed`'s scheduled sums)."""

SITE_KERNELS: dict[Choice, frozenset[str]] = {Choice.NARROW_COPIES: frozenset({'on', 'off'}),
                                               Choice.LAYER_SCAN: frozenset({'plain', 'scanned'}),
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
    outside the block traces again within it. The facts read within reach every enclosing recording but
    the block's own answers to the choices it sets (`kernel_named`), which the block gives, not the
    context around it: recorded, a value made around a block (a trainer's draw, whose model stages its
    layers under one) held an answer its own context never gives, and was made again at every call."""
    from dew import _cache, _facts

    if unknown := set(kernels) - CHOICES:
        raise ValueError(f"no kernel choice is named {', '.join(sorted(unknown))}; "
                         f"the choices are {', '.join(sorted(CHOICES))}")
    for choice, kernel in kernels.items():
        if (known := SITE_KERNELS.get(Choice(choice))) is not None and kernel not in known:
            raise ValueError(f"{choice} has no kernel {kernel!r}; its kernels are {', '.join(sorted(known))}")
    named = {str(choice): kernel for choice, kernel in kernels.items()}
    # A kernel_named answer is keyed (its fact's name, ((choice,), {})): the choice it asked of the block.
    with (_facts.answering(kernel_named, own=lambda key: _asked(key) in named),
          _cache.KERNEL_CHOICES(tuple(sorted({**dict(_cache.KERNEL_CHOICES.value), **named}.items())))):
        yield


@contextlib.contextmanager
def consumed(*choices: Choice) -> Iterator[None]:
    """Within the block, none of `choices` named, whatever `chosen` named around it: the block's own answer
    to each (`kernel_named`), JAX keying its trace and compile caches on what remains
    (`dew._cache.KERNEL_CHOICES`). A site a name took whole for a call of several parts hands each part to
    its own selector so (an expert layer whose products a run names apart, which its rows' values run as
    products apart, `dew.nn.coded_experts`)."""
    from dew import _cache, _facts

    gone = {str(choice) for choice in choices}
    kept = {choice: kernel for choice, kernel in dict(_cache.KERNEL_CHOICES.value).items()
            if choice not in gone}
    with (_facts.answering(kernel_named, own=lambda key: _asked(key) in gone),
          _cache.KERNEL_CHOICES(tuple(sorted(kept.items())))):
        yield


@contextlib.contextmanager
def drawing() -> Iterator[None]:
    """Within the block, a model's draw of its variables (`dew.objectives.base.Objective.init`): its forward
    runs for the variables its modules make, and none of its values reaches the variables drawn, so every
    selector takes its op's portable program where one takes the call, else its first generic one, and
    reports no route (`selection.select`): no launch is derived,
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
    as it stands), and each op's accurate form where its forms are "accurate", Rime's attention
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
models; a price a CPU process reads is for its facts too (`priced_target`)."""


def interpreted_target() -> GpuTarget:
    """Use the assumed GPU's facts to interpret its launches on the host."""
    found = assumption()
    return gpu_target() if found is not None and found.generation.startswith('sm') else gpu_target(
        INTERPRETED_GENERATION)


def priced_target(named: str | None = None) -> GpuTarget:
    """The device a price is for: the one `named` names, else the process's own or the one it assumes
    (`gpu_target`: a GPU no row names its family's and its runtime's facts); a process of no accelerator
    prices as the interpreted launches' target (`interpreted_target`), as the gate lowers for."""
    if named is None and backend() not in ("gpu", "tpu"):
        return interpreted_target()
    return gpu_target(named)


def destination(device=None) -> GpuTarget:
    """The target a program on `device` derives its launches for: an assumed one where `assumed` holds, else
    `device`'s own (`device_target`) where one is given, whatever JAX's default backend (a CUDA device under
    `jax_platforms="cpu,cuda"`), else this process's (`gpu_target`). What its key and flags state (row
    21769)."""
    return gpu_target() if device is None or assumption() is not None else device_target(device)


def own_device(devices: Iterable):
    """The first of `devices` (a mesh's, a call's) this process holds, else their first: the device a key
    every process of a pool shares resolves its target from (`target_key`, `target_flags`), each process its
    own, whose facts its own driver reports (`runtime_facts`), never one process its device's and the others
    the table's of a device another holds (row 21791)."""
    import jax

    rank, held = jax.process_index(), tuple(devices)
    return next((device for device in held if device.process_index == rank), held[0])


def target_key(device=None) -> str:
    """What a trace here, or one on `device`, derives its launches for, as a key across processes states it:
    a GPU's facts (`destination`'s), its own or an assumed one's, by their digest; any other platform by its
    name (JAX's default backend's where no `device` is given)."""
    import jax

    platform = jax.default_backend() if device is None else device.platform
    if assumption() is not None or is_gpu(platform):
        return destination(device)._rime_handle.semantic_key()
    return platform


def target_flags(target: GpuTarget | None = None, device=None) -> tuple[str, ...]:
    """The XLA flags deciding what `target`'s programs (`device`'s, `destination`, where None) on `device`
    compute (`dew._xla_flags.computation_flags`), XLA's GPU compiler's where it compiles them (no Rime
    plugin's, `dew._cache.rime_build`; XLA's where `device` is None): what a build and its pretrace key, a
    rung, a kept step and a program kept for a restart state, alike on hosts with and without JAX's CUDA
    plugin and its loop default (rows 21720, 21744, 21769)."""
    target = destination(device) if target is None else target
    xla = capability(target.generation) is not None and (device is None or _cache.rime_build(device) is None)
    return _xla_flags.computation_flags(gpu=xla)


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
        real = isinstance(device, jax.Device) and is_gpu(device.platform) and assumption() is None
        if real and is_gpu(jax.default_backend()) and is_gpu(placed_platform()):
            _one_kind(_run_devices())
        return _resolved(device, device_generation(), real)
    return named_target(identifier)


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
    return target.replace(
        multiprocessors=multiprocessors or target.multiprocessors,
        memory=memory or target.memory,
    )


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
    cores and capability are. A program traced on it lowers for a CUDA platform (`lowering_platforms`, XLA's
    `cuda` or Rime's `rime_cuda`, `dew._devices.cuda_lowering`): JAX resolves a `gpu` platform it is not given
    through the backends this process has."""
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
    none (`0.0.0`) widened FP8 dots to fp16 `__cublas$lt$matmul` (rows 12983, 12984). And the cuDNN that
    plugin loads (`dew._cache.cuda_libraries`), without which XLA plans no cuDNN attention for it ("Deviceless
    cuDNN compilation requires cuDNN >= 9.8")."""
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
    from dew._cache import cuda_libraries

    toolkit = cuda_toolkit()
    versions = ("" if toolkit is None else
                f'\n  runtime_version: "{toolkit}"\n  compile_time_toolkit_version: "{toolkit}"')
    if (cudnn := dict(cuda_libraries()).get("cudnn")) is not None:
        versions += f'\n  dnn_version: "{cudnn // 100}.{cudnn % 100}.0"'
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


@functools.cache
def compile_only_tpus(topology: str) -> tuple:
    """The devices of the TPU `topology` ('v5e:4x4', as `jax.experimental.topologies` names one,
    `tpu_topology` one fitting a placement), none attached: libtpu compiles a program over them on any host
    that holds it, as MaxText's train_compile does, a mesh's collectives included, as for that topology's
    TPUs."""
    import jax.experimental.topologies as topologies

    return tuple(topologies.get_topology_desc(topology, "tpu").devices)


def tpu_topology(generation: str, count: int) -> str:
    """The smallest topology of the TPU `generation` holding `count` chips: its catalog's compile-only one
    (`targets.GpuTarget.compile_topology`, 'v5e:2x2'), its smallest axis doubled (the last of those alike)
    until it holds them, as TPU slices grow ('v5e:2x4', '4x4', '4x8'; 'v5p:2x2x2', '2x2x4', '2x4x4'). A
    generation of no compile-only topology (a GPU's) is refused."""
    stated = gpu_target(generation).compile_topology
    if stated is None:
        raise ValueError(f"{generation!r} states no compile-only TPU topology")
    kind, _, shape = stated.partition(":")
    axes = [int(size) for size in shape.split("x")]
    while math.prod(axes) < count:
        smallest = min(axes)
        at = max(index for index, size in enumerate(axes) if size == smallest)
        axes[at] *= 2
    return f"{kind}:{'x'.join(map(str, axes))}"


def compile_only_gpus(generation: str, count: int = 1, memory: int | None = None,
                      multiprocessors: int | None = None, share: float | None = None,
                      device_kind: str | None = None, *, hosts: int = 1, platform: str = "cuda") -> tuple:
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
    (`target_config`). Of `device_kind` where given, a part of the generation (`built_target`): the stand-in
    for an attached GPU of that kind whose devices, and the kernels lowered over them, state its kind
    (`lowering_workers`). Over `hosts` nodes, `count` shared among them alike, each device its node's
    process (`process_index`): XLA compiles a collective across the nodes as for that many hosts' GPUs.
    Rime's PJRT plugin's devices where `platform` names it (`RIME_PLATFORMS`): its plugin makes the same
    part's GPUs offline and compiles over them as over attached ones."""
    from dew._devices import DEW_SHARE, STATED_GPUS, StatedGpu

    if memory is not None:
        positive_memory(memory)
    held = DEW_SHARE if share is None else share
    stated = built_target(generation, multiprocessors).multiprocessors
    if count % hosts:
        raise ValueError(f"{count} GPUs are no whole count on each of {hosts} hosts")
    devices = _compile_only_gpus(generation, count, memory, stated, held, device_kind, hosts,
                                 cuda_platform(platform))
    if memory is not None:
        STATED_GPUS.update(dict.fromkeys(devices, StatedGpu(memory, held)))
    return devices


def positive_memory(memory: int) -> None:
    """Refuse a GPU's stated memory that is not a positive count of bytes."""
    if memory <= 0:
        raise ValueError(f"a GPU states a positive count of bytes, not {memory}")


@functools.cache
def _compile_only_gpus(generation: str, count: int, memory: int | None,
                       multiprocessors: int | None, share: float, device_kind: str | None = None,
                       hosts: int = 1, platform: str = "cuda") -> tuple:
    """`compile_only_gpus`, one topology for each GPU however a caller states it (the generation's own
    multiprocessors as None or as their count), and for each `share` its loading run takes, which the
    topology does not read: devices of their own, so each holds its own record (`StatedGpu`)."""
    import jax.experimental.topologies as topologies

    target = built_target(generation, multiprocessors, device_kind=device_kind)
    if platform in RIME_PLATFORMS:
        # Rime's plugin reads the part's other facts by its name. Each host's GPUs are one slice.
        stated = {"sm_count": target.multiprocessors, "memory_bytes": memory}
        topology = topologies.get_topology_desc(
            target.device_kind, platform, num_devices=count, devices_per_slice=count // hosts,
            **{name: value for name, value in stated.items() if value is not None})
    else:
        topology = topologies.get_topology_desc("dew-compile", "cuda",
                                                target_config=target_config(target, memory),
                                                topology=f"1x{hosts}x{count // hosts}")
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
    return target.replace(**{name: value for name, value in facts.items() if value is not None})


def fp8_tensor_cores(generation: str) -> bool:
    """Whether `generation`'s tensor cores multiply FP8 (`Architecture.fp8`); none outside every family Dew
    knows."""
    found = architecture(generation)
    return found is not None and found.fp8


def device_generation() -> str:
    """Return the hardware generation of the devices a call is placed on.

    The generation is 'sm89' for a GPU of compute capability 8.9, 'v6e' for a
    TPU v6e, and the platform's name otherwise; within `assumed`, the one it
    names. A call placed off the process's default backend (`placed_platform`)
    on another platform than a GPU's, as a host-layout run's on a GPU host's
    CPU, takes its platform's name, so every choice keyed on the target follows
    it there; one placed on a GPU its GPU's own, whatever the default: a GPU
    the process runs on (XLA's CUDA backend or Rime's plugin, which one process
    may hold both of), a compile-only one (`deviceless`: a step compiled ahead
    on a CPU host) or an abstract mesh's.
    """
    import jax
    if (found := assumption()) is not None:
        return found.generation
    platform = placed_platform()
    if platform != jax.default_backend() and not is_gpu(platform):
        return platform
    return _generation(placed_device())


def _generation(device) -> str:
    """`device`'s own generation: a CUDA device's by its compute capability, whichever compiler its programs
    take (XLA's CUDA backend or Rime's PJRT plugin, whose kernels XLA's languages are not: `xla_lowers`), a
    TPU's by its kind, another platform's its name."""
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

    physical = is_gpu(device.platform) and not isinstance(device, jax.sharding.AbstractDevice)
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
    if part is None and assumption() is None and not is_gpu((placed := placed_device()).platform):
        raise ValueError(f"the device a call is placed on is a {placed.platform}, not a GPU; "
                         f"name a part to read its facts")
    target = gpu_target(part)
    if capability(target.generation) is None:
        raise ValueError(f"Dew knows no GPU named {part!r}")
    device = target.architecture
    resources = device.multiprocessor
    # A launch with no accumulator scope keeps its sums in registers.
    bundles = next((names for issuer in device.issuers if (names := register_bundles(device, issuer))), ())
    return GpuFacts(
        part=target.device_kind, generation=target.generation, capability=capability(target.generation),
        multiprocessors=target.multiprocessors, clock_hz=target.clock_hz,
        memory_bandwidth=target.memory_bandwidth, l2_bytes=target.l2_bytes,
        shared_per_block=shared_budget(target),
        registers=resources and resources.registers,
        thread_registers=resources and resources.thread_registers,
        resident_threads=resources and resources.resident_threads,
        resident_blocks=resources and resources.resident_blocks,
        dense_peaks=MappingProxyType(dict(target.peaks)),
        instruction_families=device.issuers, bundles=bundles)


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
        target = canonical.replace(device_kind=kind) if real else canonical
    return runtime_facts(target, device) if real and capability(generation) is not None else target


def chosen_kernel(choice: Choice, default: str) -> str:
    """The kernel `chosen` names for `choice` within its block, else `default`: a choice a site decides
    without a selector (a step's narrow copies), its kernels `SITE_KERNELS`' (`default` among them)."""
    assert default in SITE_KERNELS[choice], (choice, default)
    named = kernel_named(choice)
    return default if named is None else named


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


@dataclasses.dataclass(eq=False)
class _Routes:
    """JAX keys each collection by identity."""
    found: list[Route] = dataclasses.field(default_factory=list)


@contextlib.contextmanager
def routes(*, alone: bool = False) -> Iterator[list[Route]]:
    """Collect the decisions of this trace. A nested scope reports to its ancestors too.
    An isolated probe keeps decisions private until its caller republishes those it uses.
    Defer diagnostics until a trace succeeds, after any withdrawn decisions are gone."""
    from dew import _cache

    collected = _Routes()
    enclosing = () if alone else _cache.KERNEL_ROUTES.value
    try:
        with _cache.KERNEL_ROUTES((*enclosing, collected)):
            yield collected.found
        if not alone and not enclosing:
            for found in collected.found:
                _diagnose(found)
    finally:
        # Its collection, which a cached trace's key keeps past the block, holds none of its routes
        # (`seen`'s).
        collected.found = []


@contextlib.contextmanager
def probing() -> Iterator[list[Route]]:
    """A block tracing a call only to read it (its routes, declarations or types, its trace discarded): the
    routes it selects its own (`routes`' `alone`), yielded; its launches no program's, none recorded as seen
    (`KERNEL_SEEN`). Every shape-only probe of a dispatch's (a capability, a held decision, a fused product's
    discovery, a layer's types) runs so."""
    from dew import _cache

    with routes(alone=True) as found, _cache.KERNEL_SEEN(None):
        yield found


def route_marks() -> tuple[tuple[_Routes, int], ...]:
    """Each open `routes` block's collection beside how many routes it holds now: where a trace that may be
    abandoned begins (`withdrawn`)."""
    from dew import _cache

    return tuple((collected, len(collected.found)) for collected in _cache.KERNEL_ROUTES.value)


def withdrawn(marks: tuple[tuple[_Routes, int], ...]) -> None:
    """The routes each collection of `marks` (`route_marks`) recorded since, dropped: an abandoned trace's,
    whose program none runs (a trace a settle refused, `refusals.settled_trace`)."""
    for collected, held in marks:
        del collected.found[held:]


def reported(found: Sequence[Route]) -> None:
    """Report `found`, routes a trace's dispatches reported, again, each as its dispatch did (`published`): a
    trace held and reused (a span's jit, a decision cached by its key) reports the routes it
    took where its program is written."""
    for each in found:
        published(each)


class Seen(list["Observed"]):
    """The launches traced under `seen`, each as it was observed (`tuning.Observed`), in the order they
    traced."""


class _Seen:
    """The launches a lowering traced under `seen` (`Seen`); hashed by identity, as
    `dew._cache.KERNEL_SEEN` keys on it."""

    def __init__(self) -> None:
        self.found = Seen()


@contextlib.contextmanager
def seen() -> Iterator[Seen]:
    """Each kernel launch traced within whose config is read from picks, as `tuning.Observed` (its op, keyed
    arguments, the config it took and where), recorded as it traces: a fresh collection each time, so a
    trace cached before traces again."""
    collected = _Seen()
    try:
        with _cache.KERNEL_SEEN(collected):
            yield collected.found
    finally:
        # The collection a cached trace's key keeps past the block (JAX's, which keys every trace under it,
        # a library function's too, for as long as that function lives) holds none of its launches: their
        # ops and bound arguments, held otherwise for the process.
        collected.found = Seen()


def noted(found: Seen) -> None:
    """Record `found`, the launches a trace took under `seen` and their configs (`tuning.Observed`), into the
    collection open in this context, as its launches did as they traced: a held, reused trace
    (a marked span's jit) records the launches it holds where its program is written.
    None where no collection is open."""
    if (collected := _cache.KERNEL_SEEN.value) is not None:
        collected.found.extend(found)


def _site() -> str:
    """The module and function of the first caller outside this module and the selector."""
    frame = inspect.currentframe()
    while frame is not None and frame.f_globals.get('__name__') in (__name__, 'dew.nn.kernels.selection'):
        frame = frame.f_back
    return '?' if frame is None else f"{frame.f_globals.get('__name__')}:{frame.f_code.co_qualname}"


@functools.cache
def _fallback(choice: Choice, kernel: str, preferred: str, target: str, detail: str) -> None:
    _log.info("%s selected %r on %s (preferred %r, %s)", choice, kernel, target, preferred, detail)


def _diagnose(found: Route) -> None:
    if found.preferred != found.kernel and _log.isEnabledFor(logging.INFO):
        _fallback(found.choice, found.kernel, found.preferred, found.target,
                  "" if found.refusal is None else found.refusal.detail)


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
    preferred = preferred or kernel_named(choice) or kernel
    return Route(choice, kernel, preferred, refusal, device_generation(), _site(), forced)


def published(found: Route) -> Route:
    """Record a chosen route in active traces. Draws make variables and execute no kernels."""
    from dew import _cache

    if not draws():
        if scopes := _cache.KERNEL_ROUTES.value:
            for scope in scopes:
                scope.found.append(found)
        else:
            _diagnose(found)
    return found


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
    `residual_tangent`, where a direction reaches its residuals the map's whole tangent is
    `residual_tangent(residuals, residual_tangents, moving, output, moving_tangents)` (each tangent None
    where no direction reaches it), maps again, where `apply`'s arithmetic has no derivative of its own in
    them or JAX's of it would lose one (a kernel's, a double-float walk's error terms, an exact sum's integer
    limbs): a walk's the same walk driven by each coefficient's tangent times the state it multiplies beside
    its moving tangents (one walk, one adjoint walk in reverse), a bilinear map's itself in each operand
    (`bilinear_map`), each order again such maps. Each function runs under the trace context the map was
    called in (`_cache.captured`, the states a program's trace reads, `Carried.traced`: a block's kernel
    choices, its numerics, JAX's settings, a projection's role), which its transposition, its lowering and a
    later order are traced outside; within a launch's body (a decode in its prologue), under the launch's
    own, no part of its program's key (a kernel names its body alike under any choices)."""
    import jax

    from dew import _cache
    from dew.nn.kernels import refusals

    # The output's type as `apply` traces it, its sharding included: a shape and dtype alone
    # (`jax.eval_shape`'s) drop an explicit axis's, and reverse mode would hand the pullback its cotangent
    # unsharded (row 1759).
    if out_aval is None:
        traced, shapes = jax.make_jaxpr(apply, return_shape=True)(residuals, moving)
        out_aval = jax.tree.unflatten(jax.tree.structure(shapes), traced.out_avals)
    in_avals = jax.tree.map(jax.typeof, (residuals, moving))
    carried = None if refusals.launch_tracing() else _cache.captured().traced()
    primitive = _linear_primitive()(apply, pullback, in_avals, out_aval, carried, zero_cotangents,
                                    traced_tangent, summed_first, residual_tangent)
    return primitive(residuals, moving)


def bilinear_map(apply: Callable, pull_first: Callable, pull_second: Callable, residuals, first, second):
    """`apply(residuals, first, second)`, linear in each of `first` and `second` apart (a product, an exact
    pair sum's pullback through a matrix's), `residuals` read beside them and held still (a kernel's codes,
    a ragged product's group sizes: arrays of the caller's trace, never closed over), whose transposes are
    `pull_first(residuals, second, cotangent)` and `pull_second(residuals, first, cotangent)`: one linear map
    in `first` (`linear_map`) whose tangent in `second` is the map in `second` again (`residual_tangent`),
    and its in `first` this one; each transpose a bilinear map again, of the three contractions' one adjoint
    relation (`apply`, `pull_first`, `pull_second` each the others' transpose), so every order, forward or
    reverse, is one of the three of two operands, each a point's or a direction's, never JAX's derivative of
    their arithmetic (an exact sum's integer limbs, a kernel's)."""
    import jax
    import jax.numpy as jnp

    def held(moved, operand):
        return jax.tree.map(lambda leaf, given: given if given is not None or leaf is None
                            else jnp.zeros_like(leaf), operand, moved, is_leaf=lambda leaf: leaf is None)

    def in_operand(side, still, other, operand):
        # Always bind one operand as moving. The two transposes and the original
        # product form one adjoint relation, with their arguments in the same order.
        pull, opposite = (pull_first, pull_second) if side == 0 else (pull_second, pull_first)

        def product(fixed, y, x):
            return apply(fixed, x, y) if side == 0 else apply(fixed, y, x)

        def pulled(residual, cotangent):
            fixed, y = residual
            return bilinear_map(pull, lambda fixed, ct, x: opposite(fixed, x, ct),
                                product, fixed, y, cotangent)

        def tangent(residual, moved, x, _, dx):
            fixed, y = residual
            dy = held(moved[1], y)
            cross = in_operand(1 - side, fixed, x, dy)
            if dx is None:
                return cross
            return jax.tree.map(jnp.add, cross, in_operand(side, fixed, y, held(dx, x)))

        return linear_map(lambda residual, x: product(residual[0], residual[1], x), pulled,
                          (still, other), operand, residual_tangent=tangent)

    return in_operand(0, jax.tree.map(jax.lax.stop_gradient, residuals), second, first)


def _zero(leaf) -> bool:
    """Whether a tangent leaf is a symbolic zero (`hijax.Zero`)."""
    from jax.experimental import hijax

    return isinstance(leaf, hijax.Zero)


def _all_zero(tangents) -> bool:
    """Whether every leaf of `tangents` is a symbolic zero."""
    import jax

    return all(_zero(leaf) for leaf in jax.tree.leaves(tangents, is_leaf=_zero))


def _provided(tangents):
    """Absent directions are None at pullback and residual-tangent boundaries."""
    import jax

    return jax.tree.map(lambda leaf: None if _zero(leaf) else leaf, tangents, is_leaf=_zero)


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

    def lanes_of(axes, tangents):
        return None if tangents is None else jax.tree.map(
            lambda axis, tangent: None if tangent is None else axis, axes, tangents,
            is_leaf=lambda leaf: leaf is None)

    def batched(residuals, tangents, moving, output, moved):
        return jax.vmap(stated, in_axes=(residual_axes, lanes_of(residual_axes, tangents), moving_axes, 0,
                                         lanes_of(moving_axes, moved)), **mapped)(
            residuals, tangents, moving, output, moved)

    return batched


def _stated_function(function: Callable, at: str) -> str:
    """`function`, one of a linear map's (`params`), by every binding of it (`dew._stated.stated`: its code,
    the globals it reads and its closure by value, its defaults and keyword defaults), as a key of the map
    reads it (`dew._keys.StatedFunctions`); `_keys.Unstated` where no statement holds it (a value of
    a trace it closes over)."""
    from dew._stated import Unestablished, stated

    try:
        return str(stated(function, at))
    except Unestablished as unstated:
        raise _keys.Unstated(at) from unstated


@functools.cache
def _linear_primitive() -> type:
    """`linear_map`'s primitive, defined at its first call: this module imports no JAX of its own."""
    import jax
    import jax.numpy as jnp
    from jax._src.core import unmapped_aval
    from jax.experimental import hijax

    from dew.nn.kernels import lanes

    class Linear(hijax.HiPrim, _keys.StatedFunctions):
        apply: Callable
        pullback: Callable
        zero_cotangents: bool
        traced_tangent: bool
        summed_first: bool
        residual_tangent: Callable | None
        carried: Carried | None
        """`linear_map`'s two functions, its flags (`zero_cotangents`, `traced_tangent`, `summed_first`), its
        tangent in its residuals (`residual_tangent`) and the context it was called in (`carried`, entered as
        each rule traces; None within a launch's body), `params` that `HiPrim` makes attributes."""

        def __init__(self, apply, pullback, in_avals, out_aval, carried, zero_cotangents=False,
                     traced_tangent=False, summed_first=False, residual_tangent=None):
            self.in_avals, self.out_aval = in_avals, out_aval
            self.params = {"apply": apply, "pullback": pullback, "zero_cotangents": zero_cotangents,
                           "traced_tangent": traced_tangent, "summed_first": summed_first,
                           "residual_tangent": residual_tangent, "carried": carried}
            super().__init__()

        stated = staticmethod(_stated_function)

        def entered(self) -> contextlib.AbstractContextManager[None]:
            """The context the map was called in (`carried`), entered as a declared rule's past its call
            (`_cache.entered_rule`), each rule run as its call ran; none within a launch's body."""
            return contextlib.nullcontext() if self.carried is None else _cache.entered_rule(self.carried)

        def expand(self, *args):
            residuals, moving = args
            with self.entered():
                return _cache.as_carried(self.apply)(residuals, moving)

        def transpose(self, out_ct, *maybe_accums):
            from dew.nn.sharding import summed_to

            residuals, moving = maybe_accums
            if _all_zero(out_ct):
                return
            held = _provided(out_ct) if self.zero_cotangents else _instantiated(out_ct)
            with self.entered():
                pulled = _cache.as_carried(self.pullback)(residuals, held)
            accums = jax.tree.leaves(moving, is_leaf=lambda leaf: isinstance(leaf, hijax.GradAccum))
            # Each cotangent summed to its accumulator's type, which JAX's own check reads, once, here: a
            # pullback reading residuals a checked map splits gives each device its partial of a replicated
            # operand's, which the accumulator refuses unsummed.
            for accum, value in zip(accums, jax.tree.leaves(pulled), strict=True):
                if isinstance(accum, hijax.GradAccum):
                    accum.accum(summed_to(value, accum.aval))

        def jvp(self, primals, tangents):
            with self.entered():
                return _cache.as_carried(self._tangent)(primals, tangents)

        def _tangent(self, primals, tangents):
            residuals, moving = primals
            d_residuals, d_moving = tangents
            if self.traced_tangent:
                return self(residuals, moving), _held_jvp(self.apply, self.in_tree, primals, tangents,
                                                         self.out_aval)
            output, terms = self(residuals, moving), []
            residual_live, operand_live = not _all_zero(d_residuals), not _all_zero(d_moving)
            if self.residual_tangent is not None and residual_live:
                moved = _provided(d_moving) if operand_live else None
                tangent = self.residual_tangent(residuals, _provided(d_residuals), moving, output, moved)
                return output, tangent
            if operand_live:
                terms.append(self(residuals, _instantiated(d_moving)))
            if residual_live:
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
            # A linear map again, of `apply` and `pullback` mapped, so a batch transposes to the pullback,
            # called in the trace context this one was.
            with self.entered():
                return self._batched(axis_data, args, dims)

        def _batched(self, axis_data, args, dims):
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


LAUNCHED_TRIPS = (*CUDA_LOWERINGS, 'rocm')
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
    loads importing neither Dew nor JAX (`reference_source`)."""
    declared: list[Callable[Question, Answer]] = []

    @functools.wraps(reader)
    def read(*question: Question.args, **named: Question.kwargs) -> Answer:
        if not declared:
            from dew import _facts

            declared.append(_facts.traced_fact(reader))
        return declared[0](*question, **named)

    return read


def _asked(key) -> str | None:
    """The choice a recorded `kernel_named` fact asked (its key `(name, ((choice,), {}))`), None for another
    shape of key."""
    match key:
        case (_, ((choice, *_), _)):
            return str(choice)
    return None


@_fact
def kernel_named(choice: Choice) -> str | None:
    """The kernel `chosen` names for `choice` within its block, None outside any: the one reader of the
    choices (`dew._cache.KERNEL_CHOICES`) a trace takes, a fact a held value's making records beside the
    choices its key holds."""
    from dew import _cache

    return dict(_cache.KERNEL_CHOICES.value).get(choice)


@_fact
def gpu_placed() -> bool:
    """Whether a call runs on this process's own GPU: what a CUDA library call needs, which its trace
    asks the installed plugin about and its lowering the devices, where `backend()` also takes an
    assumed GPU. A step traced for an assumed GPU (`lower_for`) lowers without devices, even on a
    GPU host, so it makes none."""
    import jax
    return assumption() is None and jax.default_backend() == 'gpu' and placed_platform() == 'gpu'


@functools.cache
def host_memory_share() -> int:
    """A CPU device's share of the memory this process can hold, in bytes (`dew._devices.host_memory_bytes`),
    over the process's CPU devices, which share it (a forced count of them)."""
    import jax

    from dew._devices import host_memory_bytes

    return host_memory_bytes() // max(1, jax.local_device_count('cpu'))


def device_memory() -> int | None:
    """The bytes one device a call is chosen for holds, a figure to tell: a choice asks `device_holds`. It is
    the least allocator limit of the devices this process places the call on (`placed_devices`; `bytes_limit`
    as `dew._devices.device_memory` states it, what an allocation fails against: an attached device's
    allocator under the process's memory fraction, a compile-only GPU's stated memory at its share, none for
    one whose memory no one stated); an assumed and absent accelerator's stated memory (`GpuTarget.memory`)
    and a CPU's share of the process's (`host_memory_share`). None where the target states no capacity."""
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
    return gpu_target().memory


@_fact
def device_holds(size: int) -> bool:
    """Whether `size` bytes fit the device a call is chosen for (`device_memory`), as any do where the target
    states no capacity: the one fact a trace reads of its device's memory. How many bytes it holds is none:
    a host whose hypervisor adds and takes memory as it is used states another figure at each start, and a
    pool restarted there traced every kept program again though none of its choices had moved."""
    memory = device_memory()
    return memory is None or size <= memory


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
    """The platform a call's code is chosen for: `placed_platform()`, 'gpu' for any GPU's (`is_gpu`), or
    within `assumed` the assumed generation's, 'gpu' for an `smXY` and 'tpu' for a TPU's, so a choice keyed
    on the platform acts as on that device while a step traces for it on another; an `interpreted`
    assumption's the placed platform's, where its kernels run."""
    if (found := assumption()) is None or found.interpreted:
        placed = placed_platform()
        return 'gpu' if is_gpu(placed) else placed
    generation = found.generation
    if generation.startswith('sm'):
        return 'gpu'
    if generation in TARGETS and tpu(TARGETS[generation]):
        return 'tpu'
    return generation


LOWERED_FOR: contextvars.ContextVar[str | None] = contextvars.ContextVar('LOWERED_FOR', default=None)
"""The platform a branch traces for (`lowered_by_each`), whose compiler its kernels' choices are for in place
of the placed platform's; None outside every such branch. A kernel's price states it
(`options.price_context`), as the two compilers' kernels differ."""


def lowered_by_each[**P, R](branch: Callable[P, R]) -> dict[str, Callable[P, R]]:
    """`branch` for each platform of `CUDA_LOWERINGS`, as `jax.lax.platform_dependent` takes branches by name.
    Where this process opened both XLA's CUDA backend and Rime's plugin, either may lower the call (arrays
    committed to Rime's plugin in a CUDA process), so each platform's branch traces as its own compiler
    lowers it (`xla_lowers`): Rime's chooses no kernel in XLA's languages, XLA's any. Elsewhere one branch,
    which JAX joins for both (`on_cuda`): the placed platform's compiler is the only one."""
    from jax._src import xla_bridge

    if not set(CUDA_LOWERINGS) <= set(xla_bridge.backends()):
        return dict.fromkeys(CUDA_LOWERINGS, branch)

    def lowered_by(platform: str) -> Callable[P, R]:
        @functools.wraps(branch)
        def traced(*args: P.args, **kwargs: P.kwargs) -> R:
            with scoped(LOWERED_FOR, platform):
                return branch(*args, **kwargs)

        return traced

    return {platform: lowered_by(platform) for platform in CUDA_LOWERINGS}


def _rime_lowers(platform: str | None) -> bool:
    """Whether Rime's plugin compiles what a call traces where it is placed on `platform`: the platform its
    branch traces for (`lowered_by_each`), else `platform`'s."""
    return (LOWERED_FOR.get() or platform) in RIME_PLATFORMS


def xla_lowers() -> bool:
    """Whether XLA compiles the programs a call traces into, and so lowers its kernel languages (Pallas's
    Mosaic GPU, Triton and TPU, cuDNN, CUTLASS): every backend's but Rime's PJRT plugin's (`RIME_PLATFORMS`),
    which compiles StableHLO itself and runs Rime's composites, within a non-interpreted `assumed` the
    assumed target's, which XLA compiles for unless Rime's plugin is assumed to (`assumed`'s `rime`), and
    within a platform's branch (`lowered_by_each`) that platform's. A selector refuses a kernel of those
    languages where it does not (`selection.Kernel`)."""
    if (found := assumption()) is not None and not found.interpreted:
        return not found.rime
    return not _rime_lowers(placed_platform())


def lowering_capability() -> tuple[int, int] | None:
    """The CUDA compute capability a call's kernels lower for, as Mosaic GPU infers its architecture:
    within a non-interpreted `assumed`, its generation's; else the placed device's (`placed_device`,
    concrete or a compile-only mesh's abstract one), whichever backend the process opened. None off a CUDA
    GPU, or interpreted, and on Rime's PJRT plugin (`RIME_PLATFORMS`), which runs none of XLA's kernel
    languages (Triton, Mosaic GPU, cuDNN): Rime's kernels' is `rime_capability`."""
    found = lowering_generation()
    return None if found is None else capability(found)


def rime_capability() -> tuple[int, int] | None:
    """The CUDA compute capability Rime's kernels (`rime.*` composites) lower for: `lowering_capability`'s,
    which XLA's CUDA backend compiles them for, or the placed device's on Rime's PJRT plugin, which compiles
    the same composites itself."""
    from dew._devices import _lowering_target

    if (found := lowering_capability()) is not None:
        return found
    if (assumed_here := assumption()) is not None:
        return capability(assumed_here.generation) if assumed_here.rime else None
    platform, cc = _lowering_target(placed_device())
    return capability('sm' + cc.replace('.', '')) if _rime_lowers(platform) and cc is not None else None


def lowering_generation() -> str | None:
    """The generation of the GPU a call's kernels lower for: the assumed one's, or the placed device's
    (`placed_device`, concrete or a compile-only mesh's), before any conversion to a CUDA capability
    (`lowering_capability`). A ROCm target is not an SM generation; interpretation targets no GPU compiler."""
    if (found := assumption()) is not None:
        return None if found.interpreted or found.rime else found.generation
    device = placed_device()
    # Within a platform's branch (`lowered_by_each`), the GPU's own where XLA's CUDA backend lowers it.
    if (lowered := LOWERED_FOR.get()) is not None:
        return None if lowered in RIME_PLATFORMS else _generation(device)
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
        return RIME_PLATFORMS[0] if found.rime else 'cuda'
    return LOWERED_FOR.get() or programs.lowering_platform(placed_device())


def cuda_at_least(major: int, minor: int) -> bool:
    """Whether this lowering targets CUDA at or above the required compute capability."""
    cc = lowering_capability()
    return cc is not None and cc >= (major, minor)


def rime_at_least(major: int, minor: int) -> bool:
    """Whether Rime's kernels (`rime_capability`) target CUDA at or above `(major, minor)`."""
    cc = rime_capability()
    return cc is not None and cc >= (major, minor)


def triton_runs() -> bool:
    """Whether Pallas Triton lowers portable kernels for this target, not a native qualification.

    The pinned Pallas lowering handles ROCm and CUDA, not oneAPI or an unspecified GPU.
    Its CUDA compiler requires sm80. A schedule using CUDA instructions or CUDA resource
    assumptions checks `cuda_at_least` instead; a ROCm lowering needs its own PJRT to execute.
    """
    name = lowering_generation()
    if name == 'rocm':
        from jax.experimental.pallas import triton

        try:
            return triton.get_gpu_info().arch_name.startswith('gfx')
        except ValueError:  # No target recognized by the pinned Pallas frontend.
            return False
    cc = capability(name) if name is not None else None
    return cc is not None and cc >= (8, 0)
