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
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jax.sharding import AbstractMesh, Mesh

    from dew.nn.derivatives import TangentKind
    from dew.nn.precision import Numerics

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
    lowered and compiled for that GPU, FS-HOSTED). Nothing where no GPU is assumed or its kernels run
    interpreted on this host's platform."""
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
    LAYER_SCAN = 'layer_scan'
    """How a decoder's stack compiles, decided without a selector (`dew.nn.backbones.decoder_stages.scanned`):
    "scanned", the default (row 4074), runs each run of like layers and each period's repeats under one
    scanned body; "plain" runs every layer unrolled."""
    LINEAR_CE = 'linear_ce'
    LOW_RANK = 'low_rank'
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
    SELECTIVE_SCAN = 'selective_scan'
    SHORT_CONV = 'short_conv'
    SPARSE_ATTENTION = 'sparse_attention'
    SSD = 'ssd'
    SWIGLU = 'swiglu'
    SYRK = 'syrk'
    WKV4 = 'wkv4'


CHOICES = frozenset(choice.value for choice in Choice)
"""The choices' names (`Choice`), those `chosen` may name (`dew.kernels.choices`)."""

SITE_KERNELS: dict[Choice, frozenset[str]] = {Choice.NARROW_COPIES: frozenset({'on', 'off'}),
                                               Choice.LAYER_SCAN: frozenset({'plain', 'scanned'}),
                                               Choice.MERGE: frozenset({'mosaic', 'triton'})}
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
    decoder's ahead compile certified its one-row draw's kernels, 29% of its main thread). JAX keys its
    trace and compile caches on it (`dew._cache.DRAWING`)."""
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
    from dew.nn.precision import Numerics

    held = _cache.NUMERICS.value
    return Numerics() if held is None else held


@contextlib.contextmanager
def run_precision(policy: Numerics) -> Iterator[None]:
    """Within the block, programs trace under a run's numerics' products and forms
    (`dew.nn.precision.Numerics`): every product that states no precision at `policy.matmul`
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


@dataclasses.dataclass(frozen=True)
class RegisterRaises:
    """The register counts a warpgroup's `setmaxnreg` moves a thread's allocation to: from `lowest` to
    `highest` in steps of `step` (PTX ISA, "setmaxnreg": a count in 24 to 256, a multiple of 8, on sm_90a,
    sm_100f and sm_120f)."""

    lowest: int
    highest: int
    step: int

    def below(self, registers: int) -> int:
        """The most a `setmaxnreg` moves a thread to at or below `registers`: a program's entry share, a
        thread's 255 at two warpgroups, is no step (row 6783)."""
        return min(registers, self.highest) // self.step * self.step


SETMAXNREG = RegisterRaises(24, 256, 8)
"""`setmaxnreg`'s range on every architecture that takes it (PTX ISA, "setmaxnreg")."""


@dataclasses.dataclass(frozen=True)
class Control:
    """The instructions a warp issues for each control primitive of a Mosaic GPU kernel beside its arithmetic,
    as its lowering emits them on an architecture (`Architecture.control`, read primitive by primitive from
    executed SASS, each loop's instructions one address group of its execution count): what a walk issues to
    wait, arrive, copy and issue its products, which no unit's rate prices and each takes an issue slot
    (`templates.emission`'s count, `cost.Work.control`). Each a warp's instructions an issue of its
    primitive:
    `wait` a barrier wait's (its try-wait and its branch, `SYNCS.PHASECHK.TRANS64.TRYWAIT`, `BRA`), and a
    `turn` beside it where its barrier is a ring's slot a walk's counter picks (the slot's address and its
    parity: integer and uniform-datapath arithmetic of no other primitive in the loop's group); `arrival` a
    barrier arrival's (`SYNCS.ARRIVE`); `retire` a warpgroup product's wait or its accumulator's read
    (`WARPGROUP.DEPBAR`); `product` a warpgroup product's call or its accumulator's store
    (`WARPGROUP.ARRIVE`); `descriptor` the shared-memory descriptor a call forms of each operand a ring's slot
    holds (`USHF.R.U64`, `ULOP3.LUT`, `UMOV`, `UIADD3`, `UIADD3.X`; one of an operand a walk holds whole is
    formed once, outside its loop) and `advance` its step to each of the call's further instructions
    (`UIADD3.64`), `wide` the no-ops the assembler places after a call 256 columns wide (`NOP`); `copy` a TMA
    copy's (its elected thread, its coordinates moved to uniform registers, `UTMALDG` or `UTMASTG`, its
    expected bytes' arrival and its warpgroup's `BAR.SYNC`); `commit` a fence of shared memory's writes before
    an asynchronous read (`MEMBAR`, `FENCE.VIEW.ASYNC.S`); and `trip` a loop's trip (its back-edge branch)."""

    wait: float
    turn: float
    arrival: float
    retire: float
    product: float
    descriptor: float
    advance: float
    wide: float
    copy: float
    commit: float
    trip: float


@dataclasses.dataclass(frozen=True)
class Multiprocessor:
    """A CUDA multiprocessor's resources, which the templates' register and resource models read
    (`templates.resources`, `templates.cost`) and a compile ahead's target describes (`target_config`): the
    most threads and blocks resident at once (`resident_threads`, `resident_blocks`), its 32-bit `registers`,
    the most a thread holds (`thread_registers`), a block's limits (`block_registers`, `block_threads`,
    `block_shared`, the static shared memory a block declares without opting in), the threads of a warp
    (`warp_threads`), the allocator's `register_step` a thread (256 a warp), the shared memory the driver
    reserves for each resident block (`reserved_shared`), the bytes its shared memory serves a clock
    (`shared_bytes_per_clock`), the threads' instructions its warp schedulers issue a clock
    (`issue_per_clock`: four schedulers, each one warp's instruction a clock, CUDA C++ Programming Guide 12.6
    §16.6.1 to §16.8.1 for compute capabilities 7.x to 9.0; 10.x and 12.x, which no edition of it describes,
    taken alike), the clocks between one warp's issues in a walk (`issue_interval`: its instructions'
    dependent latency over a walk's mix, so `issue_interval` warps a scheduler keep it issuing; measured, None
    where not), whether pricing lets the warps of programs resident beside each other hide each other's
    issue intervals as one program's own warps do (`programs_hide_issue`: a pricing policy, the measured
    walks' conservative reading where they disagree with it, not a stated fact of the hardware), and the
    range its warpgroups' `setmaxnreg` moves a thread's registers in
    (`register_raises`, None before Hopper). The defaults are the facts every CUDA compute capability from 7.5
    to 12.x shares (CUDA C++ Programming Guide §5.1, Tables 33 and 34; 128 bytes a clock measured 126 to 128
    on an A100 and an H800, Luo et al. 2025, "Dissecting the NVIDIA Hopper Architecture through
    Microbenchmarking", Table 3) and setmaxnreg's range, which a target of no architecture (the CPU
    interpreting a launch) reads too, under which every family's launch interprets."""

    resident_threads: int = 1536
    resident_blocks: int = 16
    registers: int = 64 * 1024
    thread_registers: int = 255
    block_registers: int = 64 * 1024
    block_threads: int = 1024
    block_shared: int = 48 * 1024
    warp_threads: int = 32
    register_step: int = 8
    reserved_shared: int = 1024
    shared_bytes_per_clock: int = 128
    issue_per_clock: int = 4 * 32
    issue_interval: float | None = None
    programs_hide_issue: bool = True
    register_raises: RegisterRaises | None = SETMAXNREG

    def raises(self) -> RegisterRaises:
        """The range setmaxnreg moves a thread's registers in (`register_raises`); a multiprocessor before
        Hopper's takes none, which no family raising its consumers runs on."""
        if self.register_raises is None:
            raise ValueError("this multiprocessor takes no setmaxnreg: a family raising its consumers' "
                             "registers runs on Hopper's and Blackwell's")
        return self.register_raises


@dataclasses.dataclass(frozen=True)
class Architecture:
    """The facts every device of one instruction family shares, from its compute capability (a TPU's
    generation), each component a template's bundle composes from stated per device, never implied by a
    generation's number (`templates.bundles.groups`): the matrix instruction families it issues, most capable
    first (`issuers`; the first the family a template's mainloop claims, `family`, and Hopper's warpgroup MMA,
    `wgmma`, one of them), the multiprocessors a cluster's TMA multicast reaches (`cluster`), whether its
    tensor instructions read block-scaled operands (`block_scales`), its dense tensor-core FLOPs per clock per
    multiprocessor by arithmetic mode ('16bit': fp16 or bf16 operands summed in fp32; 'tf32'; '8bit': FP8
    operands, E4M3 or E5M2, where the family's tensor instructions multiply them natively), the elementwise
    fp32 operations its vector units do a clock (`vector_per_clock`: a CUDA multiprocessor's fp32 lanes'
    FLOPs, two a lane for its fused multiply-add, which a dot at Precision.HIGHEST takes there too; a TPU's
    VPU's) and the exponentials its special-function units return a clock (`exponentials_per_clock`: a CUDA
    multiprocessor's, a TPU's transcendental unit's), the 32-bit integer operations its ALU returns a clock
    (`integer_per_clock`: add, shift, logic and comparison, the slowest of them, `INTEGER_PER_CLOCK`) and the
    32-bit integer multiplies and multiply-adds its FMA pipe returns a clock
    (`integer_multiply_adds_per_clock`: the same table's mad.lo.s32 row, a row of its own though its number
    is the ALU's), Blackwell's tensor memory columns (PTX ISA,
    tcgen05.alloc), and on a TPU the scoped VMEM limit at XLA's default and the VMEM a kernel may raise its
    limit to (`vmem_bytes`). `tma`: JAX's Mosaic GPU pipelines move a block into shared memory by TMA, which
    it picks from compute capability 9.0 on (its `emit_pipeline` and `copy_gmem_to_smem`), where below it they
    copy by cp.async. `dependent_launch`: PTX's grid dependency control (`griddepcontrol`, programmatic
    dependent launch), sm_90 on. No issuer is no template's: its devices' facts serve the rest of Dew (MFU's
    peaks). Its CUDA multiprocessor's resources (`multiprocessor`), None on a TPU."""

    issuers: tuple[str, ...]
    tensor_rates: Mapping[str, int] = dataclasses.field(default_factory=dict)
    multiprocessor: Multiprocessor | None = Multiprocessor()
    vector_per_clock: float | None = None
    exponentials_per_clock: float | None = None
    integer_per_clock: float | None = None
    integer_multiply_adds_per_clock: float | None = None
    global_reduction_requests_per_clock: float | None = None
    """The L2 requests a multiprocessor's element-wise reductions into global memory make a clock, each
    lane's a 32-bit word or less (`red.global`, `Work.global_reductions`: a warp instruction's distinct
    32-byte sectors), an effective rate fitted to whole kernels whose adds bound them: on an A100 (M-NA-9,
    A100-SXM4-40GB at 1.095 GHz) the fused attention backward's predicated-on RED.E.ADD.F32 lanes' bytes
    (its dQ, dK and dV adds, four bytes a lane, an mma.sync accumulator's layout: eight half-filled sectors a
    warp's instruction, 16 bytes a request) over its whole kernel's elapsed clocks were 2.97, 3.00 and 3.69
    bytes a clock a multiprocessor at head widths 64, 128 and 256, stated at the two narrower's 3.0, 0.1875
    requests. Its counters beside them, observations rather than a measured ceiling: lg_throttle 38-51% of
    the kernel's not-issued samples, 90-95% of those at the adds, L2's atomic input 26-33% busy. None where
    unmeasured, where the reductions are work at no rate (`dew.algebra.cost.cheaper`: a form adding more of
    them is never cheaper); four words a lane's requests (`Work.quad_reductions`) no part states (row
    14289)."""
    pair_reduction_requests_per_clock: float | None = None
    """The L2 requests a multiprocessor's element-wise reductions into global memory make a clock where each
    lane reduces two 32-bit words (`.v2.f32`, `Work.pair_reductions`), fitted to whole kernels as
    `global_reduction_requests_per_clock` is; None where unmeasured."""
    l2_reduction_bytes_per_clock: float | None = None
    """The bytes a multiprocessor's TMA reductions reduce into global memory a clock (`Work.bulk_reductions`):
    whole sectors at L2's reduction input, its peak. None where unmeasured (a part with no TMA, or one no
    counter has read), where those reductions are work at no rate."""
    control: Control | None = None
    """Its Mosaic GPU kernels' control primitives' instructions a warp (`Control`), as their lowering emits
    them here; None where no SASS has been read (a walk's control unpriced, its issue its arithmetic's and its
    products' alone)."""
    tma: bool = False
    dependent_launch: bool = False
    tmem_columns: int | None = None
    scoped_vmem: int | None = None
    vmem_bytes: int | None = None
    cluster: int = 1
    block_scales: bool = False
    float16: bool = True
    """Whether the device computes in float16: a v5e does not, so its Mosaic lowers no float16 load a TPU
    kernel issues (a sublane-masked load, or a one-head slice, of a 16-bit (8,128)(2,1)-tiled block), where
    bf16 at the same shapes compiles (rows 6993, 7227). Measured False on a v5e (those rows) and True on a
    v6e (control runs of the same cells, colab7062); the default True is the path every device took before
    the v5e refused it, unmeasured on v2, v3, v4, v5p and the GPUs."""
    fp32_by_bf16_precise: bool = True
    """Whether its matrix unit takes an fp32 by bf16 product at fp32 precision, which a default matmul
    precision of 'highest' asks of a kernel's fp32 weights and bf16 values: neither a v5e's nor a v6e's MXU
    does (`paged_attention` at 'highest' fails Mosaic lowering with `Bad rhs type: 128, 128` on v5e, rows
    6994, 7228, and `Bad rhs type: 256, 256` on v6e, NA-PROBE-12040, row 12040). Measured False on both v5e
    and v6e; the default True unmeasured elsewhere."""
    accurate_exp: bool = True
    """Whether its default fp32 exp is within fp32's rounding, as the recurrences' decays need
    (`dew.nn.precision.accurate_exp`, row 7375): a v5e's is 1.6e-6 from float64, its exp of a reduced
    argument alike, measured False (M-JS-135, M-JS-138); a GH200's default is `AccuracyMode.HIGHEST`'s bit
    for bit (M-JS-135), a CPU's float32 exp alike. Unmeasured on a v6e, stated False as the v5e's, as every
    TPU no rule states takes it (`GpuTarget.accurate_exp`)."""

    @property
    def family(self) -> str | None:
        """The instruction family a template's mainloop claims the device by: the most capable it issues."""
        return self.issuers[0] if self.issuers else None

    @property
    def wgmma(self) -> bool:
        """Whether the device issues Hopper's warpgroup MMA."""
        return 'wgmma' in self.issuers

    @property
    def fp8(self) -> bool:
        """Whether its tensor instructions multiply FP8 operands: it states an '8bit' rate (Ada's, Hopper's,
        Blackwell's), as PTX's e4m3 and e5m2 conversions require too."""
        return '8bit' in self.tensor_rates


# Tensor FLOPs per clock per multiprocessor are a datasheet's dense peak over SMs x boost clock: A100 312 TF
# bf16 -> 2048, TF32 156 -> 1024; A10 125/62.5 -> 1024/512; L4 121/60 -> 1024/512; H100 SXM 989/495 ->
# 4096/2048; RTX PRO 6000 Blackwell Server 500/250 -> 1024/512; B200 2250/1125 over 148 SMs at its
# sustained 1.86 GHz -> 8192/4096, Hopper's doubled (the Blackwell whitepaper). IEEE fp32 runs an FMA a
# CUDA-core lane a clock: 64 lanes an SM on GA100 -> 128 (A100 19.5 TF over 108 SMs x 1410 MHz), 128 on
# TU10x, GA10x, AD10x, GH100 and GB10x/GB20x -> 256. GeForce parts of sm86 and sm89 sum 16-bit products in
# fp32 at half the rate (the GA102 and Ada whitepapers), which their catalogued peaks give
# (`GpuTarget.tensor_rate`). FP8 operands multiply natively at twice the 16-bit rate where the family's
# tensor instructions take them: Ada's and consumer Blackwell's mma.sync (L4 242.5 TF over 58 SMs x
# 2040 MHz -> 2048), Hopper's warpgroup MMA (H100 SXM 1979 -> 8192) and Blackwell's tcgen05 (B200 4500 ->
# 16384). Hopper's mma.sync takes none (an m16n8k32 e4m3 assembles to F2FP unpacks and HMMA.16816 on
# sm_90a; the kernel challenge's judge-facts.md:127), nor does Ampere's: there an FP8 product runs as a
# 16-bit one.
# Resident blocks and threads a multiprocessor holds are the CUDA C++ Programming Guide's (§5.1, Table 33):
# 7.5 16 and 1024, 8.0 32 and 2048, 8.6 16 and 1536, 8.9 24 and 1536, 9.0 and 10.0 32 and 2048, 12.x 24 and
# 1536; setmaxnreg is sm_90a's, sm_100f's and sm_120f's (PTX ISA, `SETMAXNREG`).
CUDA_EXPONENTIALS = 16
"""The base-2 exponentials a CUDA multiprocessor's special-function units return a clock, every compute
capability from 7.5 to 12.x alike (the CUDA C++ Best Practices Guide 13's §12.1.1 Table 5, `lg2.approx.f32`'s
row, where CUDA 13 moved the throughput table; 15.97 measured on an H200, the kernel challenge's MUFU.EX2)."""
INTEGER_PER_CLOCK = 64
"""The 32-bit integer operations a CUDA multiprocessor's ALU returns a clock (shift and bitwise logic, the
slowest of add, shift, logic and comparison) and the integer multiply-adds its FMA pipe does (mad.lo.s32),
every compute capability from 7.5 to 12.1 alike (the CUDA C++ Best Practices Guide 13.5's §12.1.1 Table 5:
shl.b32, xor.b32 and mad.lo.s32 at 64; add.s32 at 128, min.s32 at 64 to 128)."""
_AMPERE = Architecture(('mma.sync',), {'16bit': 2048, 'tf32': 1024},
                       # A warp's issue interval in a walk, 8.7 clocks on an A100: M-NA-9's attention
                       # backwards under ncu (sm__inst_executed a multiprocessor a clock over the warps each
                       # scheduler held), the template's at one warp a scheduler and FA2's at two alike, d64
                       # 6.9 and 6.6, d128 9.1 and 8.0, d256 12.0 and 11.0: their geometric mean, the
                       # interval growing with the head width's mix. Its resident programs are priced at one
                       # program's warps, a pricing policy pending M-FS-93 (row 5274), which separates
                       # residency from issue: two decode walks a multiprocessor ran 1.54x the interval priced
                       # over both programs' warps, where one program's warps priced right (M-NA-27c-a100:
                       # B1/K32768/d128 at one program 113.7 us walked, 108.9 priced; at two 140.3, 91.2).
                       Multiprocessor(resident_threads=2048, resident_blocks=32, register_raises=None,
                                      issue_interval=8.7, programs_hide_issue=False),
                       vector_per_clock=128, exponentials_per_clock=CUDA_EXPONENTIALS,
                       integer_per_clock=INTEGER_PER_CLOCK, integer_multiply_adds_per_clock=INTEGER_PER_CLOCK,
                       global_reduction_requests_per_clock=3.0 / 16)
_AMPERE_CONSUMER = Architecture(('mma.sync',), {'16bit': 1024, 'tf32': 512},
                                Multiprocessor(register_raises=None),
                                vector_per_clock=256, exponentials_per_clock=CUDA_EXPONENTIALS,
                                integer_per_clock=INTEGER_PER_CLOCK,
                                integer_multiply_adds_per_clock=INTEGER_PER_CLOCK)
_ADA = Architecture(('mma.sync',), {'16bit': 1024, 'tf32': 512, '8bit': 2048},
                    Multiprocessor(resident_blocks=24, register_raises=None),
                    vector_per_clock=256, exponentials_per_clock=CUDA_EXPONENTIALS,
                    integer_per_clock=INTEGER_PER_CLOCK, integer_multiply_adds_per_clock=INTEGER_PER_CLOCK)
# Turing's MMA takes no bf16 operands, which every template computes in: it is outside every family.
_TURING = Architecture((), {'16bit': 1024}, Multiprocessor(resident_threads=1024, register_raises=None),
                       vector_per_clock=128, exponentials_per_clock=CUDA_EXPONENTIALS,
                       integer_per_clock=INTEGER_PER_CLOCK, integer_multiply_adds_per_clock=INTEGER_PER_CLOCK)
# Hopper issues wgmma (sm_90a) and mma.sync, its TMA multicast to a pair of multiprocessors a cluster (the
# pair CUTLASS's grouped GEMM and cuBLASLt take on an H100).
_HOPPER = Architecture(('wgmma', 'mma.sync'), {'16bit': 4096, 'tf32': 2048, '8bit': 8192},
                       # A warp's issue interval in a walk, 4.6 clocks on a GH200: M-NA-21's decode walk
                       # (Q16/K128, three stages, one warpgroup a program and one resident, one warp a
                       # scheduler) 345.1 us over its 75.66 us of issue slots, 4.56; M-FS-70's KDA intra
                       # launch at two warps a scheduler 57% not issued, 2 / 0.43 = 4.65. Not a serial walk's at
                       # two warps a scheduler or more (row 14308): the d64 forward's six arms of M-FS-121b
                       # (64 x 64, 64 x 128 on three consumers and 64 x 256, causal and full; ncu) took their
                       # tensor pipe's active cycles plus 1.21 to 1.29 clocks an instruction a scheduler, which
                       # its serial price orders as measured, where this interval over two warps (2.3 slots an
                       # instruction) priced the causal 64 x 256 walk above 64 x 128's, which ran 16% slower.
                       Multiprocessor(resident_threads=2048, resident_blocks=32, issue_interval=4.6),
                       vector_per_clock=256, exponentials_per_clock=CUDA_EXPONENTIALS,
                       integer_per_clock=INTEGER_PER_CLOCK, integer_multiply_adds_per_clock=INTEGER_PER_CLOCK,
                       # Element-wise reductions: scalar `red.global.add.f32` of a wgmma accumulator's layout
                       # (two lanes' adjacent columns half a sector each, eight sectors a warp's instruction),
                       # 2.23G sectors at L2's reduction input for 35.7 GB of payload in 33.2 ms on a GH200's
                       # 132 multiprocessors at 1.83 GHz, 0.278 requests a clock, a whole kernel's fit as
                       # Ampere's is (M-NA-66r-gh200: attention_dkv_shared at width 256, bound by its
                       # load-store unit's throttle, not by L2).
                       global_reduction_requests_per_clock=2.23e9 / (33.2e-3 * 132 * 1.83e9),
                       # The same kernel's adds two words a lane (`red.global.add.v2.f32`, fork post5): one
                       # request a sector, whole sectors, eight a warp's instruction, 1.116G of them over
                       # 35.76M cycles on each of its 132 multiprocessors, 0.236 a clock (M-NA-68p-gh200, ncu
                       # at 1.83 GHz, lg_throttle its first stall).
                       pair_reduction_requests_per_clock=1.1157e9 / (35.76e6 * 132),
                       # TMA reductions: L2's reduction input at its peak, whole 32-byte sectors, 163.6 a
                       # nanosecond at 1.824 GHz over 132 multiprocessors (M-NA-67-gh200, ncu
                       # lts__t_sectors_srcunit_tex_op_red); a whole kernel's TMA reduce ran 44% of it.
                       l2_reduction_bytes_per_clock=21.7,
                       # Hopper's, from a GH200's executed SASS at Dew's 0.12.1 build (M-FS-123-gh200 20261130T052515Z,
                       # M-FS-123b 20261130T061947Z, M-FS-121b 20261130T055557Z; ncu source counts, each loop's address
                       # group): the attention forward's consumer step at 64 x 64, 64 x 128 and 64 x 256 (66, 69 and 83
                       # instructions a warp past its arithmetic and HGMMAs: four waits on ring slots and their four
                       # arrivals, two calls and an accumulator's store, three waits and two accumulator reads, the
                       # keys' and values' descriptors and their 9, 13 and 21 advances, the queries' formed once), the
                       # dense GEMM's at 64 x 128 (85: three calls of both operands from slots, 18 advances) and 128 x
                       # 256 and the grouped forward's (both 3 no-ops a 256-wide call); a ring slot's address and parity
                       # 6 a wait in both kernels (24 and 26 instructions of their groups no other primitive issues); a
                       # copy 24.5 to 29.5 a warp in the forward's producer (two a step) and 33.5 in the dense GEMM's.
                       control=Control(wait=2, turn=6, arrival=1, retire=1, product=1, descriptor=5.5, advance=1,
                                       wide=3, copy=28, commit=2, trip=1),
                       tma=True, dependent_launch=True, cluster=2)
# Blackwell's tcgen05 family: tcgen05 (sm_100a) and mma.sync, no wgmma; tensor memory, a pair's 2-CTA
# products and multicast, block-scaled operands (PTX ISA, tcgen05.mma's kind::mxf8f6f4 and mxf4nvf4).
_BLACKWELL = Architecture(('tcgen05', 'mma.sync'), {'16bit': 8192, 'tf32': 4096, '8bit': 16384},
                          Multiprocessor(resident_threads=2048, resident_blocks=32),
                          vector_per_clock=256, exponentials_per_clock=CUDA_EXPONENTIALS, tmem_columns=512,
                          integer_per_clock=INTEGER_PER_CLOCK,
                          integer_multiply_adds_per_clock=INTEGER_PER_CLOCK, tma=True, dependent_launch=True,
                          cluster=2, block_scales=True)
# Consumer Blackwell (RTX 50, RTX PRO 6000) runs sm80's mma.sync forms, its blocks moved by TMA: Ada's rates.
# Its components are those PTX's forward compatibility gives every NVIDIA GPU after it too: mma.sync and
# cp.async from sm_80, TMA and grid dependency control from sm_90, no arch-specific instruction (wgmma's
# sm_90a, tcgen05's sm_100a), which no capability implies.
_BLACKWELL_CONSUMER = Architecture(('mma.sync',), {'16bit': 1024, 'tf32': 512, '8bit': 2048},
                                   Multiprocessor(resident_blocks=24), vector_per_clock=256,
                                   exponentials_per_clock=CUDA_EXPONENTIALS,
                                   integer_per_clock=INTEGER_PER_CLOCK,
                                   integer_multiply_adds_per_clock=INTEGER_PER_CLOCK, tma=True,
                                   dependent_launch=True)
# A TPU's: its MXU's FLOPs a clock (v5e 197 TF over 1.5 GHz -> 131072) and the scoped VMEM limit at XLA's
# default, read from a Mosaic kernel's refusal of a scratch it uses whole (a flag such as
# --xla_tpu_scoped_vmem_limit_kib moves it): v5e 16 MiB ("limit 16.00M"); v6e 32 MiB ("Scoped allocation with
# size 32.01M and limit 32.00M", M-EM-37: TPU v6 lite, jax 0.11.2, libtpu 0.0.50, XLA's default flags).
# v6e: two 256x256 MXUs, 918 TF over its clock -> 524288. T4: 65 TF fp16 summed in fp32 and 8.1 TF fp32
# over 40 SMs at 1590 MHz -> 1024 and 128.
# VMEM capacity: v6e 128 MiB from an allocation refusal ("would exceed memory (size=134217728)",
# GEMMTPU-GRIDSTEP@v6e1); v5e 128 MiB by Google's specification, pending GEMMTPU-VMEM@v5e1's refusal.
# Its VPU's fp32 operations and its transcendental unit's exponentials a clock, measured (Google's pages state
# neither): a Pallas kernel's chain over one VMEM-resident 512 x 1024 fp32 block, the slope of its wall time
# over 256 to 4096 iterations, each iteration one step or four, over the clock its MXU's peak gives (the
# tpu_rates script on Colab TPUs, colab7062's rates2 and rates3, two rounds each, at most 1% from the line).
# An iteration costs the block's VMEM read and write (v5e 0.65 us, v6e 0.28) beside its steps, so a unit's own
# rate is the four-step iteration's excess over the one-step's, a third of it a step: the VPU's a
# multiply-add's, two operations an element (v5e 0.627 us a step, 1.67e12 operations a second; v6e 0.370,
# 2.83e12, where an add alone takes 0.138), and the exponentials an exp2's (v5e 0.341 us, 1.54e12 a second;
# v6e 0.293, 1.79e12). That read and write is 4 MiB an iteration, 6.5e12 bytes a second on a v5e and 1.5e13
# on a v6e, which a TPU states no rate of (no shared memory, `templates.cost.rates`): the unit rates hold none
# of it, and nothing prices a form's VMEM traffic there. A step (`step_seconds`) holds its body's own, once: a
# substitution row reads its chunk's 64 x 128 fp32 values and writes a row, 33 KiB, 5 ns at that rate of a
# v5e's 0.89 us step, the rest the chain's latency.
_TPUS = {'v5e': Architecture(('tpu',), {'16bit': 131072}, None, scoped_vmem=16 * 2 ** 20,
                             vmem_bytes=128 * 2 ** 20, vector_per_clock=1.67e12 / (197e12 / 131072),
                             exponentials_per_clock=1.54e12 / (197e12 / 131072), float16=False,
                             fp32_by_bf16_precise=False, accurate_exp=False),
         'v6e': Architecture(('tpu',), {'16bit': 524288}, None, scoped_vmem=32 * 2 ** 20,
                             vmem_bytes=128 * 2 ** 20, vector_per_clock=2.83e12 / (918e12 / 524288),
                             exponentials_per_clock=1.79e12 / (918e12 / 524288),
                             fp32_by_bf16_precise=False, accurate_exp=False),
         # A v5p device is a chip, its two TensorCores one megacore (libtpu's `v5p:2x2x1` describes four
         # devices of two cores each), each core four 128 x 128 MXUs (cloud.google.com/tpu/docs/v5p,
         # /tpu/docs/system-architecture-tpu-vm): 2 x 4 x 128 x 128 multiply-adds a clock. A TPU7x device
         # is one of a chip's two TensorCores (`tpu7x:2x2x1`: eight devices of one core), its MXUs 256 x 256
         # (/tpu/docs/tpu7x, the system architecture page), how many a core no page states: no rate. Read
         # from a compile-only TPU of each (the pinned libtpu): its scoped VMEM from a Mosaic kernel's
         # refusal of its pipelined blocks ("size 16.50M and limit 16.00M exceeded scoped vmem limit" on a
         # v5p, as on a v5e; "47.50M and limit 32.00M" on a TPU7x, as on a v6e: FS-9026-VMEM4, VMEM5), its
         # VMEM from an allocation refusal ("would exceed memory (size=67108864)", VMEM1), its MXU's tile
         # from its refusal of an fp32-by-bf16 product ("Bad rhs type: 128, 128" and "256, 256") and its
         # float16 from its refusal of a float16 load ("Invalid vector type for load", FACTS1); its exp
         # unmeasured, the v5e's as every TPU's no rule measures.
         'v5p': Architecture(('tpu',), {'16bit': 2 * 4 * 128 * 128 * 2}, None, scoped_vmem=16 * 2 ** 20,
                             vmem_bytes=64 * 2 ** 20, float16=False, fp32_by_bf16_precise=False,
                             accurate_exp=False),
         'tpu7x': Architecture(('tpu',), {}, None, scoped_vmem=32 * 2 ** 20, vmem_bytes=64 * 2 ** 20,
                               float16=False, fp32_by_bf16_precise=False, accurate_exp=False)}


def architecture(generation: str) -> Architecture | None:
    """The instruction family `generation` belongs to, from its compute capability alone, one rule a
    capability (a TPU's generation), so a device no row names (B300, sm103) takes its family's facts, and
    an NVIDIA GPU past every rule (a capability Dew states none for yet) takes consumer Blackwell's, whose
    components PTX's forward compatibility gives it (mma.sync, cp.async and TMA): the Mosaic templates run
    wherever CUDA does (row 4727). None outside every family Dew knows (a GPU before Ampere, a TPU no rule
    states, a CPU)."""
    found = capability(generation)
    if found is None:
        return _TPUS.get(generation)
    major, minor = found
    if (major, minor) == (7, 5):
        return _TURING
    if major == 8:
        return {0: _AMPERE, 9: _ADA}.get(minor, _AMPERE_CONSUMER)
    if (major, minor) == (9, 0):
        return _HOPPER
    from dew._builds import TENSOR_MEMORY_SMS

    if major in TENSOR_MEMORY_SMS:
        return _BLACKWELL
    return _BLACKWELL_CONSUMER if major >= 9 else None


def family(generation: str) -> str | None:
    """The instruction family a template's mainloop claims `generation` by ('mma.sync', 'wgmma',
    'tcgen05', 'tpu'), seen or unseen (an NVIDIA GPU past every rule claimed by mma.sync, `architecture`):
    a claim is a family, never a list of devices; None outside every family (a Turing GPU, a CPU)."""
    found = architecture(generation)
    return None if found is None else found.family


@dataclasses.dataclass(frozen=True)
class Measured:
    """One part's memory-system facts as its kernels meet them, measured (tools/device_facts.py), each the
    part's own (`GpuTarget.measured`: two parts of one die differ in memory and power): its device-memory read
    against its bytes, cold (one kernel streaming N bytes after the L2 is evicted, the least-squares line over
    1 MiB to 1 GiB), `fixed` seconds before the stream (launch and first byte) and `bytes_per_second` after,
    the plateau a long transfer reaches, below what the memory clock and bus give; `launch`, the seconds a
    kernel launch adds to a program that runs kernels one after another; and `handoff`, a GPU-scope semaphore
    signal another program of the same launch waits on, where the part's ring families fix tiles up across
    programs (the balanced tail's partials); `loaded_clock`, the multiprocessors' clock in Hz while a
    training step's large products load the tensor cores, below the boost clock the driver states where the
    part's power limit holds it there. None where not measured."""

    fixed: float | None = None
    bytes_per_second: float | None = None
    launch: float | None = None
    handoff: float | None = None
    loaded_clock: float | None = None
    l2_bytes_per_second: float | None = None
    """The L2's read plateau: bytes a second a read of an array the L2 holds streams at
    (tools/device_facts.py's warm reads past a launch's floor), the rate a tile's repeated reads meet
    (`templates.cost.Work.l2_bytes`, rows 12699, 14180). None where not measured."""
    copy: tuple[float, float] | None = None
    """A tile copy into shared memory waited on, read from device memory past an L2 eviction (a tile walk's
    step's, `templates.cost.Chain`, `chained`): its fixed seconds and its seconds a byte. None where not
    measured."""


@dataclasses.dataclass(frozen=True)
class Clocked:
    """A die's step latencies at its clock, measured, which every part of that die at that clock shares
    (`GpuTarget.clocked`: an A100-SXM4's 40 GB and 80 GB parts, one GA100 at one 1410 MHz boost; never a part
    of another clock or power limit, a Workstation RTX PRO 6000's beside a Server Edition's). None where not
    measured."""

    step: float | None = None
    """The least one step of a form's dependent chain costs on XLA's path (the work-span model's step,
    `templates.cost.Work.span`), each step reading the last: the slope over its iterations of a loop XLA
    lowers, measured per device (FS-STEP-SECONDS1's script). A span counts dependent steps, a chunk's
    forward-substitution row (64 rows of 128 values) two of them on every device, its contraction and its set
    (`dew.algebra.linear_scan`'s `Chunk.substituted`). What bounds a step is the device's: on a GPU each
    iteration's launch, a one-element loop's launch and predicate; on a TPU, whose iterations launch nothing
    (a one-element loop's slope zero within 1e-9 s), its body, half the substitution row's slope, a step of
    two vector operations: a form whose iteration body is longer is priced approximately there until measured
    as its own. None where none was measured, so a form's span there is priced by no time."""
    kernel_step: float | None = None
    """One dependent step's latency within a kernel: a tile's 128-lane reduction broadcast into the next
    step's operand, in one program, each reading the last (a template walk's span, `templates.cost.walked`),
    measured as the slope over 1,024 to 16,384 steps (FS-STEP-SECONDS1's kernel path)."""
    product: tuple[float, float] | None = None
    """A tile walk's warpgroup product waited on (`templates.cost.Chain`, `chained`): its fixed seconds and
    its seconds a column (a 64 x N product of 16-bit operands 64 deep)."""
    barrier: float | None = None
    """Two warpgroups' round trip through a block's barriers (`templates.cost.chained`)."""


UNCLOCKED = Clocked()
"""A die no one measured at its clock: every latency None."""


class Frozen(Mapping):
    """A mapping no one changes: its own copy of the items it is given, held behind a read-only view and
    pickled as a copy of them, so a cache may hold it as a value (`tuning.holdable`, which trusts this type
    alone, no subclass), where a read-only view of a dict its caller keeps changes with the dict. A GPU
    target's mappings (`GpuTarget.__post_init__`)."""

    __slots__ = ("_items",)

    def __new__(cls, entries: Mapping | Iterable = ()):
        # Made once: its items set here alone, as it is made, never again (`__setattr__`); `__init__` sets
        # none, so a second one leaves it as it was.
        made = super().__new__(cls)
        object.__setattr__(made, "_items", MappingProxyType(dict(entries)))
        return made

    def __init__(self, entries: Mapping | Iterable = ()):
        del entries  # its items, made with it (`__new__`)

    def __setattr__(self, name: str, value) -> None:
        raise TypeError(f"a Frozen mapping's {name} is never set")

    def __delattr__(self, name: str) -> None:
        raise TypeError(f"a Frozen mapping's {name} is never deleted")

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self) -> Iterator:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"Frozen({self._items!r})"

    def __reduce__(self) -> tuple:
        return Frozen, (dict(self._items),)


def _frozen(value):
    """`value` unchangeable: a mapping as a `Frozen` copy of its items, each frozen in turn."""
    if isinstance(value, Mapping):
        return Frozen({key: _frozen(entry) for key, entry in value.items()})
    return value


@dataclasses.dataclass(frozen=True)
class GpuTarget:
    """One generation's device prefixes, dense peaks, block memory and measured kernel row.

    `dense_peaks` maps reported device-kind prefixes to precision rates, so
    PCIe/SXM and GeForce/data-center variants retain their own peaks. `device_kind`
    is the canonical device for a generation, or the reported SKU a reader asked
    for. Empty resources remain unknown. The standard-library-only table can
    also be read by a Torch reference's environment without importing JAX.

    `multiprocessors` is the canonical device's streaming multiprocessors, a real
    device's own where it reports them (`gpu_target`), which a launch sizes its
    programs by (`dew.nn.kernels.decode_attention`). `clock_hz` and
    `memory_bandwidth` are the canonical device's boost clock and device-memory
    bytes per second, a real device's own likewise; `measured` maps device-kind
    prefixes to the facts a part was measured to (`part`): its stream, which
    prices its device bytes (`memory_rate`), and its launches' and hand-offs'
    fixed seconds (`launch_seconds`, `handoff_seconds`). Every other fact a kernel's
    cost model reads (`dew.nn.kernels.templates.cost`) is its instruction
    family's (`architecture`): its tensor rates, warpgroup MMA and tensor memory. A row
    states a device's datasheet, its peaks, which MFU reads, and what a compile-only
    target of it needs, beside the few facts measured on the part itself. This
    table and `architecture` are the one
    place a choice is keyed on the hardware; any other code reads their facts, a
    library's support rule the compute capability (`capability`), and a launch
    config its launch's rule from those facts (`dew.nn.kernels.tuning`), as
    tools/lint_slop.py's SLOP016 holds.
    """

    generation: str
    device_kind: str
    shared_limit: int | None = None
    # Out of the hash (still compared), so a target keys a cache: a template's launches lowered once each
    # (`mainloop.lowered_once`).
    dense_peaks: Mapping[str, Mapping[str, float]] = dataclasses.field(default_factory=dict, hash=False)
    aliases: tuple[str, ...] = ()
    multiprocessors: int | None = None
    clock_hz: float | None = None
    memory_bandwidth: float | None = None
    memory: int | None = None
    """The memory in bytes of the least of the parts the target covers (`dense_peaks`' parts, their
    datasheets'), which a call's footprint is held to where the device is assumed and absent
    (`device_memory`) and a build states none (`built_target`): a program compiled for an A100 may run on
    one of 40 GB, so a plan for the 80 GB part's memory kept an attention whose peak only that part holds
    and failed to load on the other. An attached device states its allocator's own limit."""
    l2_bytes: int | None = None
    """The L2 cache's bytes, which a launch whose operands are re-read across its programs (a split
    contraction's) holds its re-read footprint against: the datasheet's, where NVIDIA's tuning guide states
    it, else unknown; a real device's own (`runtime_facts`)."""
    measured: Mapping[str, Measured] = dataclasses.field(default_factory=dict, hash=False)
    clocked: Mapping[str, Clocked] = dataclasses.field(default_factory=dict, hash=False)
    int8_triton_gemm: bool = False
    """Whether XLA's Triton GEMM fusion computes int8 dots right on this GPU: on none measured, an
    A100 and an RTX PRO 6000 Blackwell, at jaxlib 0.11.2 (openxla/xla#51016;
    `dew.nn.kernels.templates.report.triton_wrong`)."""
    triton_gemm_fusions: bool = True
    """Whether a training step keeps XLA's Triton GEMM fusions on this GPU (`dew.training.memory`): off
    where a step measured cuBLAS's GEMMs faster with them off, an A100's (26a01bc18), an L4's
    (71966bcea) and an H100's (0fb7f065e), unless a module the step runs keeps them (`TritonGemm`)."""
    vmem_rate: float | None = None
    """A TPU's VMEM bytes a second, read and written by its vector unit: what XLA's path moves between its
    vector registers and VMEM costs (`templates.cost.Work.kept_bytes`, `templates.cost.rates`), measured as a
    Pallas chain's fixed cost an iteration of reading and writing one 2 MiB fp32 block (4 MiB an iteration)
    beside its steps, on Colab's TPUs, two rounds each (rows 7201 and 7283, colab7062's rates2 and rates3);
    None where none was, so those bytes are priced by no time there."""
    compile_topology: str | None = None
    """A TPU's compile-only topology, as libtpu names one (`jax.experimental.topologies.get_topology_desc`):
    a host's chips, a program compiled ahead for one of their devices (`dew.training.ahead.compile_only_tpus`,
    the kernel compile gate); None off a TPU, or where libtpu describes none."""
    host_links: Mapping[str, float] = dataclasses.field(kw_only=True, hash=False)
    """Each part's link to its host's memory (by the device-kind prefixes `dense_peaks` keys), in bytes a
    second one way, its datasheet's peak: PCIe's x16 lanes or NVLink-C2C, whose sheets state both ways
    together (an H100's "PCIe Gen5: 128 GB/s" is 64e9 here, a GH200's 900 GB/s C2C 450e9). What a step that
    streams its parameters from the host moves them over (`dew.training.memory.streamed_seconds`); a part
    this states none of streams nothing priced (`host_link_rate`)."""
    clocks: Clocked = dataclasses.field(init=False, repr=False, compare=False, hash=False, default=UNCLOCKED)
    """The step latencies of this device's die at its clock (`clocked`, under the longest device-kind prefix
    it starts with), resolved as the target is made, a price reading them on every walk; `UNCLOCKED` where
    none was measured."""

    def __post_init__(self) -> None:
        # Its mappings its own and unchangeable, nested ones too (`Frozen`): a launch's cache holds a target
        # whole as its key does (`tuning.holdable`, which refuses what may change after it is held).
        for name in ("dense_peaks", "measured", "clocked", "host_links"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        object.__setattr__(self, "clocks", self._part(self.clocked) or UNCLOCKED)

    @property
    def architecture(self) -> Architecture:
        """The target's instruction family's facts (`architecture`), none where it belongs to none."""
        return architecture(self.generation) or Architecture(())

    @property
    def reference_workspace(self) -> int | None:
        """The nominal ceiling XLA sets for one cuBLAS GEMM's workspace on this GPU, its library's rule by
        compute capability: 32 MiB from Hopper on, 4 MiB before (xla/service/gpu/matmul_utils.h's
        `kHopperWorkspace` and `kDefaultWorkspace`, applied by xla/backends/gpu/transforms/gemm_rewriter.cc,
        which clamps a legacy GEMM's to its operands' bytes): a template launch's scratch budget's floor
        beside its operands and outputs (a split's fp32 partials, a balanced tail's whose output as stored
        is larger may take as much, `pricing.within_budget`); its peak-memory parity with the reference
        (kernel-templates.md §1) is measured apart. None off a CUDA GPU."""
        found = capability(self.generation)
        if found is None:
            return None
        return (32 if found >= (9, 0) else 4) * 2**20

    @property
    def tensor_rates(self) -> Mapping[str, int]:
        return self.architecture.tensor_rates

    @property
    def wgmma(self) -> bool:
        """Whether the GPU's matmuls run Hopper's warpgroup MMA, which Pallas Triton pipelines by holding
        every stage of a tile in shared memory (`dew.nn.kernels.grouped_matmul`)."""
        return self.architecture.wgmma

    @property
    def tmem_columns(self) -> int | None:
        """A Blackwell multiprocessor's tensor memory columns, the bound a kernel's tensor memory takes
        (tests/kernel_compile.py); None on a GPU without it."""
        return self.architecture.tmem_columns

    @property
    def scoped_vmem(self) -> int | None:
        """A TPU's scoped VMEM limit in bytes at XLA's default, past which a Mosaic kernel refuses to
        compile (`dew.nn.kernels.splash.block_sizes`); None where no rule states it."""
        return self.architecture.scoped_vmem

    @property
    def float16(self) -> bool:
        """Whether the device computes in float16 (`Architecture.float16`)."""
        return self.architecture.float16

    @property
    def accurate_exp(self) -> bool:
        """Whether its default fp32 exp is within fp32's rounding (`Architecture.accurate_exp`): a TPU no
        rule states, its kind's or a generic one assumed (`assumed('tpu')`), takes the v5e's measured
        False."""
        if architecture(self.generation) is None and (tpu(self) or self.generation == 'tpu'):
            return False
        return self.architecture.accurate_exp

    @property
    def fp32_by_bf16_precise(self) -> bool:
        """Whether its matrix unit takes an fp32 by bf16 product at fp32 precision
        (`Architecture.fp32_by_bf16_precise`)."""
        return self.architecture.fp32_by_bf16_precise

    @property
    def vmem_bytes(self) -> int | None:
        """A TPU's VMEM capacity in bytes, the most a Mosaic kernel may raise its scoped limit to
        (`vmem_limit_bytes`); None on GPUs and where no rule states it."""
        return self.architecture.vmem_bytes

    @property
    def multiprocessor(self) -> Multiprocessor:
        """The resources of this target's CUDA multiprocessor (`Architecture.multiprocessor`); a TPU has
        none, which no CUDA launch's derivation reads."""
        if self.architecture.multiprocessor is None:
            raise ValueError(f"a {self.generation} target has no CUDA multiprocessor")
        return self.architecture.multiprocessor

    @property
    def device_kind_prefixes(self) -> tuple[str, ...]:
        return tuple(self.dense_peaks)

    def _part[Fact](self, by_part: Mapping[str, Fact]) -> Fact | None:
        """The fact `by_part` states for this device, under the longest device-kind prefix it starts with."""
        keys = [prefix for prefix in by_part if self.device_kind.startswith(prefix)]
        return by_part[max(keys, key=len)] if keys else None

    @property
    def peaks(self) -> Mapping[str, float]:
        return self._part(self.dense_peaks) or {}

    @property
    def host_link_rate(self) -> float | None:
        """This part's host link in bytes a second one way (`host_links`), None where none is stated."""
        return self._part(self.host_links)

    @property
    def part(self) -> Measured | None:
        """The facts this device's part was measured to (`measured`); None for a part no one measured."""
        return self._part(self.measured)

    @property
    def memory_rate(self) -> float | None:
        """Device-memory bytes a second a long transfer streams at: the part's measured plateau (`part`),
        else its clocks' bandwidth (`memory_bandwidth`)."""
        return self._measured('bytes_per_second', self.memory_bandwidth)

    @property
    def loaded_clock_hz(self) -> float | None:
        """The multiprocessors' clock under a training step's tensor-core load: the part's measured one
        (`Measured.loaded_clock`), else the clock it states (`clock_hz`)."""
        return self._measured('loaded_clock', self.clock_hz)

    def _measured(self, fact: str, stated: float | None) -> float | None:
        """The part's measured `fact` (`Measured`'s field), else the `stated` one."""
        measured = None if self.part is None else getattr(self.part, fact)
        return stated if measured is None else measured

    @property
    def step_seconds(self) -> float | None:
        """A dependent step's least cost on XLA's path on this die at its clock (`Clocked.step`)."""
        return self.clocks.step

    @property
    def kernel_step_seconds(self) -> float | None:
        """A dependent step's latency within a kernel on this die at its clock (`Clocked.kernel_step`)."""
        return self.clocks.kernel_step

    @property
    def product_latency(self) -> tuple[float, float] | None:
        """A waited warpgroup product's fixed seconds and seconds a column on this die at its clock
        (`Clocked.product`); None where unmeasured."""
        return self.clocks.product

    @property
    def barrier_seconds(self) -> float | None:
        """Two warpgroups' round trip through a block's barriers on this die at its clock
        (`Clocked.barrier`); None where unmeasured."""
        return self.clocks.barrier

    @property
    def l2_rate(self) -> float | None:
        """The L2's read plateau on the part (`Measured.l2_bytes_per_second`); None where unmeasured."""
        return None if self.part is None else self.part.l2_bytes_per_second

    @property
    def copy_latency(self) -> tuple[float, float] | None:
        """A waited tile copy's fixed seconds and seconds a byte from device memory on the part
        (`Measured.copy`); None where unmeasured."""
        return None if self.part is None else self.part.copy

    @property
    def fixed_seconds(self) -> float | None:
        """The seconds a kernel's stream spends before its bytes arrive, its launch and first byte, measured
        on the part (`Measured.fixed`); None where no one measured it."""
        part = self.part
        return None if part is None else part.fixed

    @property
    def launch_seconds(self) -> float | None:
        """The seconds a kernel launch adds to a program of kernels one after another, measured on the part
        (`Measured.launch`); None where no one measured it."""
        part = self.part
        return None if part is None else part.launch

    @property
    def handoff_seconds(self) -> float | None:
        """A GPU-scope semaphore hand-off's seconds between two programs of one launch, measured on the
        part (`Measured.handoff`); None where no one measured it."""
        part = self.part
        return None if part is None else part.handoff

    @property
    def bf16_peak(self) -> float | None:
        return self.peaks.get('bf16')

    @property
    def fp8_peak(self) -> float | None:
        return self.peaks.get('fp8')

    def tensor_rate(self, mode: str) -> float | None:
        """Dense tensor-core FLOPs per clock per multiprocessor in arithmetic `mode`, or None where
        the generation states none: the generation's, lowered where the SKU's catalogued dense bf16 peak
        is below what its multiprocessors and clock give at that rate, as a GeForce part's half-rate
        fp32 accumulation reads. A part reporting fewer multiprocessors than its catalogue counts (a MIG
        slice) keeps the generation's rate: the catalogue never raises it."""
        rate = self.tensor_rates.get(mode)
        peak = self.bf16_peak
        if rate is None or not (peak and self.multiprocessors and self.clock_hz):
            return rate
        return rate * min(1.0, peak / (self.tensor_rates['16bit'] * self.multiprocessors * self.clock_hz))


# CUDA datasheets give sparse tensor peaks; the dense figures below are half.
# A100 bf16 624; H100 SXM bf16/FP8 1979/3958, PCIe 1513/3026, NVL 1671/3341;
# H200 SXM 1979/3958, NVL 1671/3341; GH200 (its H100 die) 1979/3958, its SMs, clock and HBM3 (4 TB/s)
# or HBM3e (4.9) bandwidth a run reads of itself (`runtime_facts`); L4 242/485; RTX PRO 6000 Blackwell
# Server 1000/2000 TF/s.
# Existing rounded bf16 rates remain the baseline; FP8 uses the stated dense half.
# https://i.dell.com/sites/csdocuments/App-Merchandizing_Documents/en/us/h100-gpu.pdf
# https://www.nvidia.com/en-us/data-center/h100/
# https://www.megware.com/fileadmin/user_upload/LandingPage%20NVIDIA/NVIDIA_H200_Datasheet.pdf (Jul24)
# https://www.nvidia.com/en-us/data-center/l4/
# https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/
# GeForce bf16 is dense fp32-accumulate throughput: RTX4080 97.5 (Ada whitepaper),
# RTX3090 71 (GA102 whitepaper), half the fp16-accumulator rate.
# TPU per-chip bf16: v2/v3 45/123 (two JAX devices/chip, halved); v4 275;
# v5e 197, v5p459, v6e918 from Google's architecture and generation pages.
# Streaming multiprocessors of each canonical device: T4 40, A100 108, A10 72, L4 58, H100 SXM 132,
# RTX PRO 6000 Blackwell Server 188, from NVIDIA's architecture whitepapers and datasheets.
# Boost clock (MHz) and memory bandwidth (GB/s) of each canonical device, from the same datasheets:
# A100 SXM4 40GB 1410/1555, A10 1695/600, L4 2040/300, H100 SXM 1830/3350, RTX PRO 6000 Blackwell
# Server 2617/1597. The rates, latencies and L2 a family shares are `architecture`'s.
# Opted-in shared memory per block, in KiB: Turing64, A100163, Ampere/Ada/RTX
# Blackwell99, Hopper227. The SM reservation is already excluded:
# https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html
# https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html
# https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html
# Attention and grouped products against tokamax 0.0.15's kernels, bf16, causal 2x4096, 16 query over
# 8 key heads, fwd/step ms (bench_tokamax.py; float64-gated, every arm within it). A100: width 128,
# the FA wheel 0.96/4.15, tokamax Triton 1.44/6.73, cuDNN 1.36/5.57; width 64, 0.80/2.44, 0.93/3.55,
# 0.84/3.44; 8 packed documents, the FA wheel's varlen 0.50/1.44 against tokamax Triton's key ranges
# 0.52/7.00. H100: width 128, the FA wheel (FA3) 0.30/1.03, tokamax Mosaic 0.37/1.28, Triton
# 0.55/2.00, cuDNN 0.37/1.28; width 64, 0.25/0.68, 0.30/0.93, 0.40/1.30, 0.30/0.91; packed,
# 0.17/0.60 against Triton's 0.22/1.88. A10 (sm86), causal 2x2048: width 64, the FA wheel
# 0.46/1.32, Triton 0.51/1.51, cuDNN 0.58/1.97; width 32, 0.23/0.82, 0.28/0.99, 0.47/1.67. Grouped
# products, 8192 tokens x 2048 -> 768 over 64 experts: Dew's Pallas grouped matmul 0.60/2.41 on an
# A100 and 0.27/0.86 on an H100, XLA's ragged dot 7.54/33.99 and 2.62/14.51. tokamax 0.0.15's
# ragged_dot ships a Triton backend (TritonRaggedDot: plain, transposed and ragged-contracting products,
# its VJP through them) that needs the triton and jax-triton packages, which Dew's locks do not carry
# (locks/cuda12.txt, cuda13.txt), so it was not measured here; its Mosaic one's backward takes no mixed
# dtypes. Requalifying that Triton backend as a comparator is ledger 153. No tokamax implementation is
# a row's kernel; Dew calls its own through tokamax's Op. Decode (bf16, one query,
# A100-SXM4-40GB, 2026-10-21, 79d8a3abf, synchronized ms by dew.telemetry.benchmark.samples): Qwen3-0.6B's
# 16/8 heads of 128 at 1 to 128 rows over 2048 to 131072 keys, the decode kernel 1.57x faster than
# cuDNN in geometric mean over the 28 shapes, faster in 21, at most 1.19x the fastest arm (cuDNN
# 2.78 ms and the decode kernel 0.42 at one row of 131072 keys; cuDNN's 7 wins at 4, 16 and 128 rows
# by 0.7 to 18%, 0.56 ms against 0.47 at 16 rows of 8192); Qwen3.5-0.8B's 8/2 heads of 256,
# which cuDNN does not take on sm80, the decode kernel at 1.04x the fastest in geometric mean.
TARGETS = {target.generation: target for target in (
    # T4: 40 SMs at a 1590 MHz boost, 320 GB/s (the T4 datasheet).
    GpuTarget('sm75', 'Tesla T4', 64 * 1024, dense_peaks={'Tesla T4': {}, 'NVIDIA Tesla T4': {}},
              aliases=('gpu:t4', 't4'), multiprocessors=40, clock_hz=1590e6, memory_bandwidth=320e9,
              memory=16 * 10 ** 9,
              # PCIe Gen3 x16, the T4 datasheet's 32 GB/s both ways.
              host_links={'Tesla T4': 16e9, 'NVIDIA Tesla T4': 16e9}),
    GpuTarget('sm80', 'NVIDIA A100-SXM4-80GB', 163 * 1024,
              {'NVIDIA A100': {'bf16': 312e12}}, ('gpu:a100', 'a100'), multiprocessors=108, clock_hz=1410e6,
              # The A100 40 GB's, the least an A100 holds and streams: 1215 MHz HBM2 over 5120 bits, 1555
              # GB/s (the 80 GB part's 2039 priced the fleet's 40 GB A100s 1.31x too fast; their clocks.json).
              memory_bandwidth=1555e9, memory=40 * 10 ** 9, triton_gemm_fusions=False,
              # The Ampere Tuning Guide's "Increased L2 Capacity": A100's 40 MB.
              l2_bytes=40 * 2 ** 20,
              # An A100-SXM4-40GB's steps, its 80 GB part's alike (one GA100 at one 1410 MHz boost): on
              # XLA's path a loop iteration, 5.96 us (FS-STEP-SECONDS1-a100, its one-element loop's slope over
              # 64 to 1024 iterations, 0.4% from the line); in-kernel a dependent lane reduction's 225.3 ns
              # (its two rounds 225.32 and 225.25).
              clocked={'NVIDIA A100-SXM4': Clocked(step=5.96e-6, kernel_step=225.3e-9)},
              # tools/device_facts.py on an A100-SXM4-40GB: its stream FS-DEVICEFACTS2-a100's (1.555 TB/s by
              # its clocks), its launch FS-DEVICEFACTS4-a100's; its L2's warm read 2.827 TB/s over 256 KiB to
              # 16 MiB, 5.23 us fixed, 1.9 times its cold stream's 1.492 (M-FS-116-a100, two rounds within
              # 0.05%).
              measured={'NVIDIA A100-SXM4-40GB': Measured(6.04e-6, 1.486e12, launch=2.11e-6,
                                                          l2_bytes_per_second=2.827e12)},
              # PCIe Gen4 x16, the A100 datasheet's 64 GB/s both ways (SXM4 and PCIe parts alike).
              host_links={'NVIDIA A100': 32e9}),
    GpuTarget('sm86', 'NVIDIA A10', 99 * 1024,
              # The RTX A6000's 154.8 TF dense (its datasheet's 309.7 with sparsity; the RTX PRO Blackwell
              # architecture whitepaper's Table 4), a real one's other facts its driver's (`runtime_facts`).
              {'NVIDIA A10': {}, 'NVIDIA GeForce RTX 3090': {'bf16': 71e12},
               'NVIDIA RTX A6000': {'bf16': 154.8e12}}, multiprocessors=72,
              clock_hz=1695e6, memory_bandwidth=600e9, memory=24 * 10 ** 9,
              # PCIe Gen4 x16 each (the A10, RTX 3090 and RTX A6000 datasheets' 64 GB/s both ways).
              host_links={'NVIDIA A10': 32e9, 'NVIDIA GeForce RTX 3090': 32e9, 'NVIDIA RTX A6000': 32e9}),
    GpuTarget('sm89', 'NVIDIA L4', 99 * 1024,
              {'NVIDIA L4': {'bf16': 121e12, 'fp8': 242.5e12},
               'NVIDIA GeForce RTX 4080': {'bf16': 97.5e12}}, ('gpu:l4', 'l4'), multiprocessors=58,
              # The RTX 4080's 16 GB, the least of the parts it covers (the L4's 24).
              clock_hz=2040e6, memory_bandwidth=300e9, memory=16 * 10 ** 9, triton_gemm_fusions=False,
              # PCIe Gen4 x16 each (the L4 datasheet's 64 GB/s both ways; the RTX 4080's Gen4 x16).
              host_links={'NVIDIA L4': 32e9, 'NVIDIA GeForce RTX 4080': 32e9}),
    GpuTarget('sm90', 'NVIDIA H100 80GB HBM3', 227 * 1024, {
        'NVIDIA H100': {'bf16': 989e12, 'fp8': 1979e12},
        'NVIDIA H100 PCIe': {'bf16': 756e12, 'fp8': 1513e12},
        'NVIDIA H100 NVL': {'bf16': 835e12, 'fp8': 1670.5e12},
        'NVIDIA H200': {'bf16': 989e12, 'fp8': 1979e12},
        'NVIDIA H200 NVL': {'bf16': 835e12, 'fp8': 1670.5e12},
        'NVIDIA GH200': {'bf16': 989e12, 'fp8': 1979e12}}, multiprocessors=132,
              clock_hz=1830e6, memory_bandwidth=3350e9, memory=80 * 10 ** 9, triton_gemm_fusions=False,
              # The Hopper Tuning Guide's "Increased L2 Capacity": H100's 50 MB.
              l2_bytes=50 * 2 ** 20,
              # A step whose head takes its gradient in the backward a tile at a time, unfused, compiled for
              # an H100: Qwen3.5-4B's at 2 x 4096 tokens under 'full' holds 36.6 GiB of temporaries, 29
              # layers' four [8192, 9216] product operands at its peak and no layer's gradient, its weight
              # gradients run after the backward; Qwen3.5-0.8B's at 8 x 3072, 32.1. For an A100 they hold
              # 10.8 and 8.5, each layer's weight gradient run in its backward, and the 0.8B's 8.6 for an
              # RTX PRO 6000 (row 3341's calibration, compile-only; an L4's attention kernel compiles
              # for none).
              # An H100 80GB HBM3's steps: on XLA's path a loop iteration, 4.93 us (FS-STEP-SECONDS1-h100's
              # second round, 0.3% from the line; its first's 4.80 us lay 17% from it); in-kernel a dependent
              # lane reduction's 142.7 ns (its two rounds 142.72 and 142.61). A GH200's, its own power
              # limit's: on XLA's path a one-element loop's iteration, 3.00 us (M-FS-114-gh200's second
              # round, 1.2% from the line; its first's 3.07 us 1.7%), in-kernel a dependent lane
              # reduction's 153.7 ns (its two rounds 153.69 and 153.75), its graphics clock locked at 1.98
              # GHz, its SM clock sampled at 1.83 before and after the rounds; its products 20.6 ns and
              # 1.156 ns a column over N 64 to 256 and a barrier round trip 85.0 ns, its clock locked at
              # 1.98 GHz (1.83 GHz at its end; FS-4123-LATENCIES2-gh200, M-FS-19, two rounds within 0.5%;
              # its first rounds, unlocked: products 12.9 ns and 1.194 ns a column, a barrier 80.1 ns).
              clocked={'NVIDIA H100 80GB HBM3': Clocked(step=4.93e-6, kernel_step=142.7e-9),
                       'NVIDIA GH200 480GB': Clocked(step=3.00e-6, kernel_step=153.7e-9,
                                                     product=(20.6e-9, 1.156e-9), barrier=85.0e-9)},
              # tools/device_facts.py on an H100 SXM and a GH200: their streams FS-DEVICEFACTS2-h100's and
              # -gh200's, their launches and hand-offs FS-DEVICEFACTS4's; the H200's stream the same line
              # through the kernel challenge's best read at each size, 16.8 MB to 805 MB, cold L2 under graph
              # replay (judge-facts.md:3-18).
              # The H100 PCIe's two rounds of tools/device_facts.py agreed to 1% (ET-DEVICEFACTS-h100pcie),
              # its hand-off 0.695 us in both; its launch fit no line (negative slopes).
              measured={'NVIDIA H100 80GB HBM3': Measured(1.87e-6, 3.190e12, launch=1.02e-6, handoff=0.78e-6),
                        'NVIDIA H100 PCIe': Measured(2.11e-6, 1.980e12, handoff=0.695e-6),
                        # Its multiprocessors' clock under the 4B's large products: 1.496 GHz, the
                        # time-weighted mean of sm__cycles_elapsed.avg.per_second over 18 GEMM launches under
                        # ncu (1.476 to 1.522; the template's, cuBLASLt's and a pair's alike; M-EM-36-gh200),
                        # against its 1.98 GHz clock locked.
                        # A tile copied from device memory past an L2 eviction, waited on: 464.5 ns and
                        # 5.17 ps a byte over 4 to 64 KiB (from L2, 203.1 ns and 5.06 ps;
                        # FS-4123-LATENCIES2-gh200).
                        'NVIDIA GH200 480GB': Measured(2.51e-6, 3.812e12, launch=0.86e-6, handoff=0.71e-6,
                                                       loaded_clock=1.496e9, copy=(464.5e-9, 5.17e-12)),
                        'NVIDIA H200': Measured(2.81e-6, 4.617e12)},
              # PCIe Gen5 x16 (the H100 and H200 datasheets' 128 GB/s both ways, SXM, PCIe and NVL alike);
              # the GH200's NVLink-C2C to its Grace (the GH200 datasheet's 900 GB/s both ways).
              host_links={'NVIDIA H100': 64e9, 'NVIDIA H200': 64e9, 'NVIDIA GH200': 450e9}),
    # Datasheet facts and a B200's measured steps, L2, stream, launch and hand-off, no routes: what a
    # compile-only sm100 device needs (`tests/kernel_compile.py`), its peaks the scoreboard's MFU; a B200
    # run states its own clock and bandwidth (`runtime_facts`). Its clock is the busy SM's under NVML, 1965
    # MHz at every sample (60), and its steps and L2 a B200's (2026-11-12: the step probes' two rounds,
    # tools/device_facts.py).
    GpuTarget('sm100', 'NVIDIA B200', 227 * 1024,
              dense_peaks={'NVIDIA B200': {'bf16': 2.25e15, 'fp8': 4.5e15}}, multiprocessors=148,
              # HGX B200's 1,440 GB of HBM3e over its 8 GPUs.
              clock_hz=1965e6, memory_bandwidth=8e12, memory=180 * 10 ** 9,
              # A B200's L2 as its driver states it (cudaDevAttrL2CacheSize, 126.5 MiB).
              l2_bytes=132_644_864,
              # A B200's steps: on XLA's path a loop iteration, 5.41 us (a one-element loop's slope over 64
              # to 1024 iterations, its second round 1.1% from the line; its first's 5.30 us 1.3%); in-kernel
              # a dependent lane reduction's 144.0 ns (its two rounds 144.05 and 144.04).
              clocked={'NVIDIA B200': Clocked(step=5.41e-6, kernel_step=144.0e-9)},
              # tools/device_facts.py on a B200: its stream's line over 1 MiB to
              # 1 GiB, 6.43 TB/s read at 1 GiB, as HS-CAL-b200's dram read of its 1.07 GB (6.40); its
              # launch HS-CAL-b200's, a kernel after another with no programmatic dependent launch (1.20 us);
              # its hand-off device_facts' (0.651 us a round trip). Its multiprocessors' clock under a
              # step's large products: 1.549 GHz, the time-weighted mean of sm__cycles_elapsed.avg.per_second
              # over the 15 GEMM launches of 0.1 ms or more in the 4B's one-row Muon step under ncu (1.520 to
              # 1.600; the driver's software power capping counter running at the default 1,000 W limit),
              # where its idle-sampled 1965 MHz above stands.
              measured={'NVIDIA B200': Measured(4.29e-6, 6.593e12, launch=1.20e-6, handoff=0.651e-6,
                                                loaded_clock=1.549e9)},
              # HGX B200's PCIe Gen5 x16 a GPU (its datasheet's 128 GB/s both ways); GB200's NVLink-C2C to
              # its Grace (the GB200 NVL72 datasheet's 900 GB/s both ways).
              host_links={'NVIDIA B200': 64e9, 'NVIDIA GB200': 450e9}),
    # Blackwell Ultra, datasheet alone and unmeasured, a compile-only sm103 device's facts: 160 SMs and
    # 8 TB/s (NVIDIA, "Inside NVIDIA Blackwell Ultra"), HGX B300's 2.25/4.5 PF dense bf16/fp8 a GPU (the
    # HGX table's sparse figures halved over 8 GPUs). No source states its clock: B200's, which steers
    # only XLA's own fusions in a compile-only target; a B300 run reads its own (`runtime_facts`).
    GpuTarget('sm103', 'NVIDIA B300', 227 * 1024,
              dense_peaks={'NVIDIA B300': {'bf16': 2.25e15, 'fp8': 4.5e15}}, multiprocessors=160,
              # HGX B300's 2.3 TB of HBM3e over its 8 GPUs, 288 GB each (NVIDIA's HGX table).
              clock_hz=1965e6, memory_bandwidth=8e12, memory=288 * 10 ** 9,
              # PCIe Gen5 x16 a GPU: "Eight Gen5 x16 links ... per NVIDIA HGX B300 baseboard" (NVIDIA's
              # Enterprise Reference Architecture, HGX AI Factory, Components).
              host_links={'NVIDIA B300': 64e9}),
    GpuTarget('sm120', 'NVIDIA RTX PRO 6000 Blackwell Server Edition', 99 * 1024,
              dense_peaks={'NVIDIA RTX PRO 6000 Blackwell': {'bf16': 500e12, 'fp8': 1000e12}},
              # The Server Edition's 1.597 TB/s (NVIDIA's RTX PRO 6000 Blackwell Server Edition page and
              # datasheet); 1.792 TB/s is the Workstation part's (the RTX PRO Blackwell architecture
              # whitepaper, p.12).
              aliases=('gpu:g4', 'g4'), multiprocessors=188, clock_hz=2617e6, memory_bandwidth=1597e9,
              # Its 96 GB of GDDR7 (the Server Edition's datasheet).
              memory=96 * 10 ** 9,
              # The Server Edition's steps, its clock unlocked at 2.27 to 2.28 GHz, a Workstation part's
              # clock and power its own: on XLA's path a loop iteration, 3.68 us; in-kernel a dependent lane
              # reduction's 137.7 ns (FS-STEP-SECONDS1-g4, its two rounds 137.68 and 137.66); the slope of a
              # chain of 256 to 4,096 waited steps (M-NG-69Lb-g4, tools' latencies chains at main a10579a293):
              # mma.sync products (64 x 64 by 64 x N, each onto the last's register accumulator) 38.1 ns and
              # 3.607 ns a column over N 64 to 256, a warpgroup barrier round trip 140.0 ns, every fit within
              # 2.5%.
              clocked={'NVIDIA RTX PRO 6000 Blackwell Server Edition': Clocked(
                  step=3.68e-6, kernel_step=137.7e-9, product=(38.08e-9, 3.607e-9), barrier=140.0e-9)},
              # Its memory's: tools/device_facts.py's read stream past an L2 eviction, 2.877 us and 1.535 TB/s
              # over 1 MiB to 1 GiB, its L2's warm read 6.74 TB/s over 4 to 64 MiB (6.737 and 6.751, each
              # within 2.5% of its line), its launch 1.19 us and its hand-off 0.50 us (M-FS-113-g4, two rounds
              # within 0.2%; its copy fit, L2-resident below 128 MiB, is none); a tile copied by TMA from
              # device memory past an L2 eviction, waited on, 476.5 ns and 12.90 ps a byte over 4 to 64 KiB
              # (from L2, 199.5 ns and 13.71 ps; M-NG-69Lb-g4).
              measured={'NVIDIA RTX PRO 6000 Blackwell Server Edition': Measured(
                  2.877e-6, 1.535e12, launch=1.19e-6, handoff=0.50e-6, l2_bytes_per_second=6.74e12,
                  copy=(476.5e-9, 12.90e-12))},
              # PCIe Gen5 x16 (the Server Edition's datasheet, 128 GB/s both ways).
              host_links={'NVIDIA RTX PRO 6000 Blackwell': 64e9}),
    # A TPU's host link is stated where a primary source states it: v6e's alone (below); the others stream
    # no parameter priced (`host_links`).
    GpuTarget('v2', 'TPU v2', dense_peaks={'TPU v2': {'bf16': 22.5e12}}, host_links={}),
    GpuTarget('v3', 'TPU v3', dense_peaks={'TPU v3': {'bf16': 61.5e12}}, host_links={}),
    GpuTarget('v4', 'TPU v4', dense_peaks={'TPU v4': {'bf16': 275e12}}, host_links={}),
    # One TensorCore a chip, of four 128 x 128 MXUs, each 16K multiply-adds a cycle, and 800 GiB/s of HBM
    # (cloud.google.com/tpu/docs/v5e, /tpu/docs/system-architecture-tpu-vm); the clock is 197e12 / 131072,
    # derived from the peak, no stated clock. Its scoped VMEM and MXU rate are its family's (`_TPUS`).
    GpuTarget('v5e', 'TPU v5 lite', dense_peaks={'TPU v5 lite': {'bf16': 197e12}}, multiprocessors=1,
              clock_hz=197e12 / 131072, memory_bandwidth=800 * 2 ** 30, host_links={},
              compile_topology='v5e:2x2',
              # A step of a form's chain on XLA's path, 0.89 us: half the substitution row's slope over 64 to
              # 1024 iterations, a row two steps (FS-STEP-SECONDS1's script on a Colab v5e, colab7062's
              # steps-v5e1, its two rounds 1.772 and 1.770 us a row, 1.8% from the line); its one-element
              # loop's slopes +-1e-9 s, zero. In-kernel: a dependent lane reduction's 133.8 ns (its two rounds
              # 133.78 and 133.70).
              clocked={'TPU v5 lite': Clocked(step=1.77e-6 / 2, kernel_step=133.8e-9)},
              # 0.65 us an iteration of 4 MiB (`vmem_rate`).
              vmem_rate=6.5e12),
    # A chip a device (its megacore), 459 TF of bf16 and 2765 GB/s of HBM (cloud.google.com/tpu/docs/v5p); the
    # clock derived from the peak, as v5e's.
    GpuTarget('v5p', 'TPU v5', dense_peaks={'TPU v5': {'bf16': 459e12}, 'TPU v5p': {'bf16': 459e12}},
              multiprocessors=1, clock_hz=459e12 / (2 * 4 * 128 * 128 * 2), memory_bandwidth=2765e9,
              host_links={}, compile_topology='v5p:2x2x1'),
    # One TensorCore a chip, of two 256 x 256 MXUs, 918 TF of bf16 and 1638 GB/s of HBM
    # (cloud.google.com/tpu/docs/v6e); the clock is 918e12 / 524288, derived from the peak as v5e's. Its host
    # link is "PCIe Gen5 x8 per chip" (the same page's system architecture): half a Gen5 x16's 64 GB/s each
    # way.
    GpuTarget('v6e', 'TPU v6 lite', dense_peaks={'TPU v6 lite': {'bf16': 918e12}}, multiprocessors=1,
              clock_hz=918e12 / 524288, memory_bandwidth=1638e9, host_links={'TPU v6 lite': 32e9},
              # A step of a form's chain on XLA's path, 1.23 us: half the substitution row's slope, a row two
              # steps (colab7062's steps-v6e1, its two rounds 2.452 and 2.445 us a row); its one-element
              # loop's slopes 6e-9 and 2e-10 s. In-kernel: a dependent lane reduction's 141.1 ns (its two
              # rounds 141.12 and 141.07).
              clocked={'TPU v6 lite': Clocked(step=2.45e-6 / 2, kernel_step=141.1e-9)},
              # 0.28 us an iteration of 4 MiB (`vmem_rate`).
              vmem_rate=1.5e13, compile_topology='v6e:2x2'),
    # A TensorCore a device, half a chip's 2307 TF of bf16, 4614 TF of fp8 and 7380 GB/s of HBM
    # (cloud.google.com/tpu/docs/tpu7x; libtpu's `tpu7x:2x2x1` describes two devices a chip); no clock.
    GpuTarget('tpu7x', 'TPU7x', dense_peaks={'TPU7x': {'bf16': 2307e12 / 2, 'fp8': 4614e12 / 2}},
              multiprocessors=1, memory_bandwidth=7380e9 / 2, host_links={}, compile_topology='tpu7x:2x2x1'),
)}


def capability(generation: str) -> tuple[int, int] | None:
    """The CUDA compute capability a generation names, `(8, 9)` for 'sm89', or None for a TPU's or a
    platform's: what a library states its support by."""
    digits = generation.removeprefix('sm')
    if digits == generation or not digits.isdigit():
        return None
    return int(digits[:-1]), int(digits[-1])


INTERPRETED_GENERATION = "sm90"
"""The generation whose bundles and facts an interpreted launch takes where no GPU is assumed
(`interpreted_target`): wgmma's, whose producer role, TMA rings and barriers Mosaic GPU's interpreter
models; the algebra pass prices a CPU process's forms by its facts too (`dew.algebra.cost.target`)."""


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


SHARED_BUDGET = 99 * 1024
"""The shared memory a block holds where a target reports none: the least of any CUDA GPU Dew's Pallas
launches run on (sm86, sm89 and sm120 hold 99 KiB), so a launch sized by it fits wherever it runs."""


def tpu(target: GpuTarget) -> bool:
    """Whether `target` is a TPU's: its device kind names one ('TPU v5 lite', 'TPU7x')."""
    return target.device_kind.startswith('TPU')


def shared_budget(target: GpuTarget) -> int:
    """The scratch memory, in bytes, a program on `target` may stage: a GPU block's shared memory, which a
    real device reports (`runtime_facts`), else `SHARED_BUDGET`; a TPU core's scoped VMEM
    (`Architecture.scoped_vmem`), where it is known."""
    if tpu(target) and target.scoped_vmem is not None:
        return target.scoped_vmem
    return target.shared_limit or SHARED_BUDGET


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
    if (platform := placed_platform()) != jax.default_backend():
        return platform
    return _generation(placed_device())


def _generation(device) -> str:
    """`device`'s own generation: a CUDA device's by its compute capability, a TPU's by its kind, another
    platform's its name."""
    from dew._devices import _compute_capability

    capability = _compute_capability(device) if device.platform == 'gpu' else None
    if capability:
        return 'sm' + capability.replace('.', '')
    if device.platform == 'tpu':
        kind = device.device_kind or 'tpu'
        return gpu_target(kind).generation
    return device.platform


def device_target(device) -> GpuTarget:
    """`device`'s own target, whatever `assumed` says, as `gpu_target` resolves this process's first device
    unassumed (`_resolved`): its generation (`_generation`), its kind's SKU and, a CUDA device's, the facts it
    reports of itself (`runtime_facts`), its multiprocessors among them. What a program compiled for a target
    is checked against before it loads (`dew.training.ahead.BuildTarget`)."""
    return _resolved(device, _generation(device), device.platform == 'gpu')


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
    return runtime_facts(target, device) if real else target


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
    took where its program is written (train 1095's review F1: a second appender beside `published`)."""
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
    dispatch, `dew.nn.attention.dispatched_route`; train 1440's review)."""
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
        # output again, so a third order takes its tangent too (8573's head review: 32 where 48).
        output, *operands = primals
        return attached(output, *operands), jax.jvp(portable, tuple(operands), tuple(tangents[1:]))[1]

    def holding(output, *operands):
        del operands
        return output

    attached = contracted("test_an_embedding_lookup_holds_every_order")(
        declared_tangent(kind, holding, tangent))

    def run(*operands):
        output, saved = forward(*jax.lax.stop_gradient(operands))
        return attached(output, *operands), saved

    return run


def symbolic_tangent(portable: Callable, operands, tangents, output):
    """`portable(*operands)`'s tangent along `tangents`, for a custom JVP rule declared with symbolic zeros:
    `operands` a tree (a call's arguments, None leaves dropped as JAX flattens them) and `tangents` a tree
    like it whose `SymbolicZero` leaves hold their operands still, the moving operands alone perturbed, so a
    held one's zero direction never meets an infinite factor (`_perturbed_tangent`); with none moving,
    `output`'s symbolic zero (`zero_from_primal`). A kernel's portable tangent (`linear_tangent`) and a
    group's exact sum's (`dew.algebra.scan._portable_pair_jvp`) alike."""
    import jax
    from jax.custom_derivatives import SymbolicZero

    directions = jax.tree.leaves(tangents, is_leaf=lambda leaf: isinstance(leaf, SymbolicZero))
    live = [not isinstance(direction, SymbolicZero) for direction in directions]
    return _perturbed_tangent(portable, operands, live, itertools.compress(directions, live), output)


def _perturbed_tangent(portable: Callable, operands, live: Sequence[bool], moving, output=None):
    """`portable`'s tangent at `operands` along `moving`, the directions of the leaves `live` masks alone,
    the others held as constants: a zero direction would meet an infinite factor (inf * 0, NaN, where a
    bias's own tangent was 1: rows 8757, 6740). With none live, `output`'s symbolic zeros, in its dtypes:
    an instantiated zero met the next infinite factor past the rule (a held group of
    `scan._portable_pairs`, its pairs zero, through a `sqrt`: 0 * (0.5 / 0), NaN; train 1484's K-F2)."""
    import jax
    from jax.custom_derivatives import zero_from_primal

    from dew.nn import programs

    if not any(live):
        return zero_from_primal(output, symbolic_zeros=True)
    perturbed, fill = programs.holes(operands, live)
    return jax.jvp(lambda *values: portable(*fill(values)), tuple(perturbed), tuple(moving))[1]


def linear_tangent(forward: Callable, backward: Callable, portable: Callable, *, kind: TangentKind,
                   live_cotangents: bool = False, zero_cotangents: bool = False,
                   primal: Callable | None = None, nested: bool = True,
                   unread: tuple[int, ...] = (), traced: bool = False) -> Callable:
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

    With `live_cotangents`, `backward(saved, operands, cotangent, live)` gives the cotangents of the
    operands at the indices `live` alone, those a reverse pass differentiates, so a frozen operand's
    cotangent is never formed. With `zero_cotangents`, an output no reverse pass reaches (its cotangent a
    symbolic zero) reaches `backward` as None, so a kernel forms nothing for it (an output another product
    reads in place of its derivative, `gemm`'s `applied`); a higher order's pullback reads zeros there. The
    operands at `unread` positions, which no derivative reads (`portable` and `backward` alike: a value only
    the forward multiplies, `gemm`'s `applied`), are no residual of the derivative: it holds each as an empty
    array of its dtype, so a remat policy that saves the other operands recomputes nothing to form it.
    `primal(*operands)` gives the output where no derivative is taken (a kernel that saves nothing),
    `forward`'s where None. Without `nested`, a derivative's level runs `forward` on its operands held
    still (`_held_still`), not as a custom JVP of its own: a value it names (`checkpoint_name`) is a
    residual a remat policy can keep, and no order differentiates the kernels' forward, whose custom VJP
    takes none (what it saves reaches `pulled` alone, whose tangent reads the operands': a jvp of a
    gradient through a named kernel reached Mosaic GPU's call, row 2655). With `traced`, orders past the
    first differentiate `forward` and `backward` as written (row 8656: the turned rule's crossing form)."""
    import jax
    import jax.numpy as jnp
    from jax.custom_derivatives import SymbolicZero, zero_from_primal

    from dew.nn.derivatives import contracted, declared_tangent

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

        def pullback(operands, cotangent):
            outputs, pull = jax.vjp(portable, *operands)
            whole = pull(_instantiated(cotangent, outputs))
            # `live` indexes the operands' leaves, as the reverse pass's `backward` takes them.
            return whole if live is None else tuple(jax.tree.leaves(whole)[index] for index in live)

        value = pulled(saved, operands, cotangent, live)
        return value, symbolic_tangent(pullback, (operands, cotangent), (doperands, dcotangent), value)

    pulled = pulled_by if traced else contracted("test_an_embedding_lookup_holds_every_order")(
        declared_tangent(kind, pulled_by, pulled_jvp, nondiff_argnums=(3,), symbolic_zeros=True))
    level = forward if traced else produced if nested else _held_still(forward, portable, kind)

    def bounded_jvp(primals, tangents):
        output, saved = level(*primals)
        # Only the perturbed operands are the linear map's: its transpose takes no known zero.
        directions = jax.tree.leaves(tangents, is_leaf=lambda leaf: isinstance(leaf, SymbolicZero))
        live = [index for index, direction in enumerate(directions)
                if not isinstance(direction, SymbolicZero)]
        if not live:
            return output, zero_from_primal(output)

        def tangent(residuals, moving):
            operands, _ = residuals
            return _perturbed_tangent(portable, operands, [index in live for index in range(len(directions))],
                                      moving)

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

    def _instantiated(cotangent, outputs):
        """`cotangent` with zeros where no reverse pass reached an output (None), each of its output's full
        type (its sharding and manual axes, `zeros_like` of the output as `portable` traced it)."""
        if not zero_cotangents:
            return cotangent
        return jax.tree.map(lambda each, output: jnp.zeros_like(output) if each is None else each,
                            cotangent, outputs, is_leaf=lambda each: each is None)

    return contracted("test_an_embedding_lookup_holds_every_order")(
        declared_tangent(kind, bounding, bounded_jvp, symbolic_zeros=True))


def linear_map(apply: Callable, pullback: Callable, residuals, moving, *, out_aval=None,
               zero_cotangents: bool = False, traced_tangent: bool = False, summed_first: bool = False):
    """`apply(residuals, moving)`, linear in `moving`, whose transpose is `pullback(residuals, cotangent)`
    (the cotangents of `moving`, a tree like it): one `jax.experimental.hijax.HiPrim`, so reverse mode
    runs `pullback` whether it reaches the map through a vjp or through a jvp that a shard_map, a scan
    or `jax.linear_transpose` transposes, and under `jax.vmap` too, where the map is one of `apply` and
    `pullback` mapped over the batch. A pullback reading residuals that vary over a checked map's axes its
    moving operand does not may return each device's partial of that operand's cotangent: the map sums it
    to the operand's type as it accumulates it, once, a batch's each lane before its lanes add
    (`_batched_pullback`).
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
    7fa8fe6c2 F1: a general pullback keeps map-then-reduce, its partial sums its own)."""
    import jax

    # The output's type as `apply` traces it, its sharding included: a shape and dtype alone
    # (`jax.eval_shape`'s) drop an explicit axis's, and reverse mode would hand the pullback its cotangent
    # unsharded (row 1759).
    if out_aval is None:
        traced, shapes = jax.make_jaxpr(apply, return_shape=True)(residuals, moving)
        out_aval = jax.tree.unflatten(jax.tree.structure(shapes), traced.out_avals)
    in_avals = jax.tree.map(jax.typeof, (residuals, moving))
    primitive = _linear_primitive()(apply, pullback, in_avals, out_aval, zero_cotangents, traced_tangent,
                                    summed_first)
    return primitive(residuals, moving)


def _unmapped(*axes) -> bool:
    """Whether a batch rule's operands' batch axes (trees of axes, None where unbatched) map none of them."""
    import jax

    return all(axis is None for axis in jax.tree.leaves(axes, is_leaf=lambda axis: axis is None))


def _batch_summed(leaf):
    """A cotangent leaf's batch (its first axis) summed in its own type (`lax.reduce_sum`, as JAX's own
    transpose of a broadcast sums it), whatever x64 scope a pullback runs in: a float64 cotangent an exact
    widening's pullback forms, summed outside x64, is never asked for as float32 first (two of 2^127 an
    infinity; row 14083's review); a `float0` leaf's zeros."""
    import jax
    import numpy as np

    if leaf.dtype == jax.dtypes.float0:
        return np.zeros(leaf.shape[1:], jax.dtypes.float0)
    return jax.lax.reduce_sum(leaf, (0,))


@functools.cache
def _linear_primitive() -> type:
    """`linear_map`'s primitive, defined at its first call: this module imports no JAX of its own."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import hijax

    from dew.nn import programs

    def zero(leaf) -> bool:
        return isinstance(leaf, hijax.Zero)

    def all_zero(tangents) -> bool:
        return all(zero(leaf) for leaf in jax.tree.leaves(tangents, is_leaf=zero))

    def instantiated(tangents):
        """`tangents` with each symbolic zero an array of its tangent type: float0's for an integer leaf."""
        return jax.tree.map(hijax.instantiate_zeros, tangents, is_leaf=zero)

    def nothing(out_aval):
        """A tangent of `out_aval`'s type no direction reaches: its symbolic zeros."""
        return jax.tree.map(lambda aval: hijax.Zero(aval.to_tangent_aval()), out_aval)

    def held_jvp(apply, structure, primals, tangents, out_aval):
        """`apply(*primals)`'s tangent in the leaves `tangents` reaches (neither None nor a symbolic zero,
        paired by `structure`, the primals' own the primitive holds, which raises where theirs differs),
        the others held as constants: a zero tangent's leaf beside an infinite one was a 0 inf, NaN (row
        8757). The primals are flattened once, by `programs.holes`, which selects and rebuilds them."""
        directions = structure.flatten_up_to(tangents)
        live = [direction is not None and not zero(direction) for direction in directions]
        moving, fill = programs.holes(primals, live)
        if not moving:
            return nothing(out_aval)
        return jax.jvp(lambda *moved: apply(*fill(moved)), tuple(moving),
                       tuple(itertools.compress(directions, live)))[1]

    class Linear(hijax.HiPrim):
        apply: Callable
        pullback: Callable
        zero_cotangents: bool
        traced_tangent: bool
        summed_first: bool
        """`linear_map`'s two functions and its flags (`zero_cotangents`, `traced_tangent`, `summed_first`),
        `params` that `HiPrim` makes attributes."""

        def __init__(self, apply, pullback, in_avals, out_aval, zero_cotangents=False, traced_tangent=False,
                     summed_first=False):
            self.in_avals, self.out_aval = in_avals, out_aval
            self.params = {"apply": apply, "pullback": pullback, "zero_cotangents": zero_cotangents,
                           "traced_tangent": traced_tangent, "summed_first": summed_first}
            super().__init__()

        def expand(self, *args):
            residuals, moving = args
            return self.apply(residuals, moving)

        def transpose(self, out_ct, *maybe_accums):
            from dew.nn.sharding import summed_to

            residuals, moving = maybe_accums
            if all_zero(out_ct):
                return
            held = (jax.tree.map(lambda leaf: None if zero(leaf) else leaf, out_ct, is_leaf=zero)
                    if self.zero_cotangents else instantiated(out_ct))
            pulled = self.pullback(residuals, held)
            accums = jax.tree.leaves(moving, is_leaf=lambda leaf: isinstance(leaf, hijax.GradAccum))
            # Each cotangent summed to its accumulator's type, which JAX's own check reads, once, here: a
            # pullback reading residuals a checked map splits gives each device its partial of a replicated
            # operand's, which the accumulator refuses unsummed (train 1511's K-F2: Parallax's second
            # products replicated beside split values).
            for accum, value in zip(accums, jax.tree.leaves(pulled), strict=True):
                if isinstance(accum, hijax.GradAccum):
                    accum.accum(summed_to(value, accum.aval))

        def jvp(self, primals, tangents):
            residuals, moving = primals
            d_residuals, d_moving = tangents
            if self.traced_tangent:
                return self(residuals, moving), held_jvp(self.apply, self.in_tree, primals, tangents,
                                                         self.out_aval)
            terms = []
            if not all_zero(d_moving):
                terms.append(self(residuals, instantiated(d_moving)))
            if not all_zero(d_residuals):
                # The residuals' own, the moving leaves held still (base review 0c6ef9c11 F2).
                held = (d_residuals, jax.tree.map(lambda _: None, moving))
                terms.append(held_jvp(self.apply, self.in_tree, primals, held, self.out_aval))
            if not terms:
                return self(residuals, moving), nothing(self.out_aval)
            # Added only where two parts are: a lone part's sign kept (`0 + -0.0` is positive zero).
            return self(residuals, moving), jax.tree.map(lambda *parts: functools.reduce(jnp.add, parts),
                                                         *terms)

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
            pulled = _batched_pullback(self.pullback, [jax.typeof(leaf) for leaf in jax.tree.leaves(args[1])],
                                       residual_axes, moving_axes, mapped, summed_first=self.summed_first)
            return (linear_map(applied, pulled, *args, zero_cotangents=self.zero_cotangents,
                               traced_tangent=self.traced_tangent, summed_first=self.summed_first),
                    jax.tree.map(lambda _: 0, self.out_aval))

    return Linear


def _batched_pullback(pullback: Callable, types: list, residual_axes, moving_axes, mapped: dict, *,
                      summed_first: bool) -> Callable:
    """A batched linear map's pullback (`linear_map`'s batch rule) of its lane's `pullback`, the moving
    operands' types `types` as the batch holds them, its lanes together (a batch split over a mesh axis,
    `spmd_axis_name`, types each lane without the axis: summed to a lane's type, each device's own lanes were
    summed across the mesh and the accumulator refused them, batch 23's head review), and their batch axes
    (`moving_axes`, None where unbatched): each lane's
    cotangents summed to their operand's type (`sharding.summed_to`) before a shared operand's lanes add, as
    the map's transpose sums an unbatched pullback's, so each lane cancels across devices before the lanes
    sum (a lane's partials `2^127` and `-2^127` read 0, not `inf - inf`). Its lanes mapped under the batch's
    name (`mapped`'s `axis_name`), so a pullback reads its lane (`lax.axis_index`), but for a name a mesh
    axis in scope holds, mapped unnamed: the mesh's sums of every level's pullback, an inner batch's within
    it, read the mesh's axes, where a batch named as one of them took them for its own (train 1511's
    reviews), a pullback's own sums to its operand's type among them (a factored GEMM's, a scan's: under
    the name a checked map refused them, batch 25's head review). Mapped unnamed, a pullback reading the
    batch's name otherwise than by a reduction over the mesh would read the device's place for its lane,
    so such a pullback is refused (`_shadowed`, row 14278). With `summed_first`, a batch reaching the map
    through its cotangent alone pulled back once, its cotangent summed (`linear_map`)."""
    import jax
    import jax.numpy as jnp

    from dew.nn.sharding import summed_to

    def pulled(residuals, cotangent):
        if summed_first and _unmapped(residual_axes, moving_axes):
            return pullback(residuals, jax.tree.map(_batch_summed, cotangent))
        name = mapped.get("axis_name")
        shadows = name in jax.sharding.get_abstract_mesh().axis_names
        named = {key: value for key, value in mapped.items() if key != "axis_name" or not shadows}
        batched = jax.vmap(pullback, in_axes=(residual_axes, 0), **named)
        operands = (residuals, cotangent)
        back = _shadowed(batched, operands, name) if shadows else batched(*operands)
        leaves, tree = jax.tree.flatten(back)
        axes = jax.tree.leaves(moving_axes, is_leaf=lambda axis: axis is None)
        typed = [summed_to(leaf, aval) for leaf, aval in zip(leaves, types, strict=True)]
        return jax.tree.unflatten(tree, [
            _batch_summed(leaf) if axis is None else jnp.moveaxis(leaf, 0, axis)
            for leaf, axis in zip(typed, axes, strict=True)])

    return pulled


def _shadowed(batched: Callable, operands: tuple, name: Hashable):
    """`batched(*operands)`, a batched pullback whose lanes are mapped unnamed where the batch's `name` is a
    mesh axis's in scope (`_batched_pullback`), traced once and run as traced; refused where its program
    reads the axis as a device's place: an equation naming it in `axis_name`, the parameter by which JAX's
    collectives that read a device's place name their axes (`lax.axis_index`, `ppermute`, a gather, a
    scatter, an all-to-all), at any depth: a call's program, a loop's, a branch's, a Pallas kernel's (Mosaic
    GPU reads a mesh axis's name in a kernel as the device's place, whatever its grid names; a kernel whose
    own grid binds the name is refused with it). The batch's own apply reads its lane there, each lane's
    gradient wrong (Train 1518's review, row 14278). JAX's reductions and typings over the mesh name theirs
    in `axes` (`lax.psum`'s, beside positional dimensions): each device's value alike on every lane, they
    read the mesh's axis as they mean to (a pullback's sums to its operand's type, `sharding.summed_to`; an
    aligned sum's digits' range and a factored GEMM's exponents, agreed across the devices before their one
    rounding, `aligned._levels`, `factored._shared_max`). The program is read with every high-level
    operation in it expanded as JAX lowers it (`partial_eval.lower_jaxpr2`: a nested linear map's apply,
    traced at its operands' own types in the axes and mesh its equation is staged in, a shard map's within
    it among them). `lax.axis_size` is read as the program is traced, no equation holding it, and a custom
    derivative's rule runs only where the pullback is differentiated again, so neither is seen."""
    import jax
    from jax._src.interpreters import partial_eval
    from jax.core import eval_jaxpr
    from jax.extend.core import jaxprs_in_params

    def read(jaxpr) -> None:
        for equation in jaxpr.eqns:
            named = equation.params.get("axis_name")
            if name in (named if isinstance(named, tuple) else (named,)):
                raise NotImplementedError(
                    f"a batch named {name!r} within the mesh axis of that name pulls a linear map back "
                    f"through {equation.primitive.name} over {name!r}, which its lanes mapped unnamed read "
                    "as the device's place, not the lane's (`generation._batched_pullback`): name the "
                    "batch's axis apart from the mesh's (`jax.vmap`'s `axis_name`)")
            for inner in jaxprs_in_params(equation.params):
                read(inner)

    traced, shapes = jax.make_jaxpr(batched, return_shape=True)(*operands)
    read(partial_eval.lower_jaxpr2(traced) if traced.is_high else traced)
    return jax.tree.unflatten(jax.tree.structure(shapes),
                              eval_jaxpr(traced.jaxpr, traced.consts, *jax.tree.leaves(operands)))


def bf16_dot_runs() -> bool:
    """Return whether the default device multiplies bf16 operands into an fp32 sum as one dot algorithm.

    That algorithm is BF16_BF16_F32. Every TPU and CPU has it, and so does a
    GPU from generation `BF16_GPU` on.
    """
    generation = device_generation()
    return not generation.startswith('sm') or int(generation[2:]) >= BF16_GPU


LAUNCHED_TRIPS = ('cuda', 'rocm')
"""The lowering platforms whose XLA loops run each trip's kernels as launches of their own (a GPU's: a binary
search's log2(K) trips cost a speculative verify 284 us beside its 22 us attention, M-DD-10), so a loop
unrolled into one program saves a launch a trip; a CPU's and a TPU's loop runs within its one program."""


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
    (`grouped_cutlass.cutlass_built_for`). A call's route reads the wheel's presence and its build, so a
    program lowered without it, or with another build, is another program, which no executable kept for the
    first is handed for (training.md §6)."""
    import importlib.util

    spec = importlib.util.find_spec('dew_cutlass')
    return _cutlass_built_by(None if spec is None else spec.origin)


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
    (a U-Net layout cell's draws, 15 s of 178)."""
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
    process places it on (`placed_devices`; `Device.memory_stats`' `bytes_limit`, what an allocation fails
    against, under the process's memory fraction); an assumed and absent GPU's datasheet's
    (`GpuTarget.memory`); a CPU's share of the process's (`host_memory_share`); None where none is known (an
    assumed TPU, a device that states none)."""
    platform = backend()
    if platform == 'cpu':
        return host_memory_share()
    if assumption() is None:
        limits = [stats['bytes_limit'] for device in placed_devices()
                  if 'bytes_limit' in (stats := device.memory_stats() or {})]
        return min(limits, default=None)
    return gpu_target().memory if platform == 'gpu' else None


def placed_devices() -> list:
    """This process's devices the context places a call on, as `placed_platform` reads the context: a set
    mesh's own (`jax.set_mesh`), in its order; else the default device where one is (`jax.default_device`);
    else the local devices of the placed platform."""
    return list(_placed())


def placed_device():
    """The device a call's target and generation are read from (`gpu_target`, `device_generation`): the
    first its context places it on (`placed_devices`), so a call on a second local GPU reads that GPU's
    instruction family and resources; where the context places it on an abstract mesh alone (devices none
    of this process's, a compile-only lowering's, `jax.sharding.use_abstract_mesh`), that mesh's abstract
    device, whose kind names its SKU."""
    import jax
    from jax._src import mesh as mesh_lib

    concrete = mesh_lib.get_concrete_mesh()
    abstract = jax.sharding.get_abstract_mesh().abstract_device
    if abstract is not None and (concrete is None or concrete.empty):
        return abstract
    return _placed()[0]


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
    """The generation a call's kernels lower for (`lowering_capability`): a non-interpreted assumption's, else
    a placed CUDA device's; None off a CUDA GPU, or interpreted."""
    if (found := assumption()) is not None:
        return None if found.interpreted else found.generation
    device = placed_device()
    return _generation(device) if device.platform == 'gpu' else None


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


def triton_runs() -> bool:
    """Return whether Dew's Pallas GPU (Triton) kernels can run here.

    This is the one eligibility rule for those kernels: a GPU of compute
    capability 8.0 or later, the same bound JAX's own Pallas lowerings apply.
    A T4 fails to compile them ("Triton support is only enabled for
    cc>=8.0"). Within `assumed`, the GPU is the assumed generation's.
    """
    # JAX's bound is `_backend_supports_triton`.
    return backend() == 'gpu' and bf16_dot_runs()
