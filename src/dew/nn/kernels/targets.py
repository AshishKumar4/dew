"""The GPUs' and TPUs' facts kernels are derived, sized and priced by: each architecture's multiprocessor and
its throughputs (`Architecture`), each target's measured peaks, clocks and links (`GpuTarget`, `TARGETS`), and
the lookups of them by name (`capability`, `architecture`, `family`, `tpu`, `shared_budget`).

A leaf: it reads no device, no placement and no choice in effect (`dew.nn.kernels.generation` resolves the
device a call is placed on, or the one `assumed` names, to one of these), and imports nothing of Dew's but the
multiprocessor's model and the builds' facts, so a derivation priced by a target's facts (the algebra's,
`dew.algebra.work`) is keyed by these and not by the kernels' dispatch or report (the derivation store's
code digest, `dew._code`)."""

import dataclasses
from collections.abc import Iterable, Iterator, Mapping
from types import MappingProxyType

from dew.nn.kernels.multiprocessor import Control, Multiprocessor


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
    multiprocessor: Multiprocessor | None = dataclasses.field(default_factory=Multiprocessor)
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
    whole_reduction_requests_per_clock: float | None = None
    """The L2 requests a multiprocessor's element-wise reductions into global memory make a clock where an
    instruction's lanes cover each 32-byte sector whole (a warp's 32 consecutive floats of a row, 4 sectors),
    the faster of it and the half-filled rate (`global_reduction_requests_per_clock`) every element-wise
    request's rate (`Work.global_reductions`), each of the slower kind taking the rest of its own rate's time
    (`Work.partial_reductions`, `Work.whole_reductions`): on an A100 measured higher than the half-filled
    rate, a kernel its coalesced fp32 adds bound through Mosaic GPU's own atomic add, at 1 to 4 warpgroups a
    program and 1 to 4 programs a multiprocessor; on consumer Blackwell the half-filled accumulator layout
    measured higher. None where unmeasured, every request then at the half-filled rate."""
    pair_reduction_requests_per_clock: float | None = None
    """The L2 requests a multiprocessor's element-wise reductions into global memory make a clock where each
    lane reduces two 32-bit words (`.v2.f32`, `Work.pair_reductions`), fitted to whole kernels as
    `global_reduction_requests_per_clock` is; None where unmeasured."""
    l2_reduction_bytes_per_clock: float | None = None
    """The bytes a multiprocessor's TMA reductions reduce into global memory a clock (`Work.bulk_reductions`):
    whole sectors at L2's reduction input, its peak. None where unmeasured (a part with no TMA, or one no
    counter has read), where those reductions are work at no rate."""
    l2_shares_reductions: bool = False
    """Whether its L2's slices take a launch's device traffic and its reductions into L2 one after the other,
    as measured (`cost.grouped`): an H100's every multiprocessor loading from HBM beside reducing into tiles
    L2 holds took near the sum of either's time. Unmeasured, the longer."""
    control: Control | None = None
    """Its Mosaic GPU kernels' control primitives' instructions a warp (`Control`), as their lowering emits
    them here; None where no SASS has been read (a walk's control unpriced, its issue its arithmetic's and its
    products' alone)."""
    tma: bool = False
    dependent_launch: bool = False
    tmem_columns: int | None = None
    scoped_vmem: int | None = None
    vmem_bytes: int | None = None
    deep_left_copy: float = 1.0
    """The left blocks a TPU core's matmul lowering holds once more at steps deeper than
    `mosaic_tpu.COPY_DEPTH`, measured on a compile-only v5e's scoped VMEM (row 10152); 1.0 where it holds
    none past the base copy."""
    cluster: int = 1
    block_scales: bool = False
    float16: bool = True
    """Whether the device computes in float16: a v5e does not, so its Mosaic lowers no float16 load a TPU
    kernel issues (a sublane-masked load, or a one-head slice, of a 16-bit (8,128)(2,1)-tiled block), where
    bf16 at the same shapes compiles (rows 6993, 7227). Measured False on a v5e (those rows) and True on a
    v6e (control runs of the same cells); the default True is the path every device took before the v5e
    refused it, unmeasured on v2, v3, v4, v5p and the GPUs."""
    fp32_by_bf16_precise: bool = True
    """Whether its matrix unit takes an fp32 by bf16 product at fp32 precision, which a default matmul
    precision of 'highest' asks of a kernel's fp32 weights and bf16 values: neither a v5e's nor a v6e's MXU
    does (`paged_attention` at 'highest' fails Mosaic lowering with `Bad rhs type: 128, 128` on v5e, rows
    6994, 7228, and `Bad rhs type: 256, 256` on v6e, row 12040). Measured False on both v5e
    and v6e; the default True unmeasured elsewhere."""
    accurate_exp: bool = True
    """Whether its default fp32 exp is within fp32's rounding, as the recurrences' decays need
    (`dew.nn.precision.accurate_exp`, row 7375): a v5e's is measured outside it, its exp of a reduced
    argument alike, measured False; a GH200's default is `AccuracyMode.HIGHEST`'s bit for bit, a CPU's
    float32 exp alike. Unmeasured on a v6e, stated False as the v5e's, as every TPU no rule states takes it
    (`GpuTarget.accurate_exp`)."""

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
# sm_90a), nor does Ampere's: there an FP8 product runs as a 16-bit one.
# Resident blocks and threads a multiprocessor holds are the CUDA C++ Programming Guide's (§5.1, Table 33):
# 7.5 16 and 1024, 8.0 32 and 2048, 8.6 16 and 1536, 8.9 24 and 1536, 9.0 and 10.0 32 and 2048, 12.x 24 and
# 1536; setmaxnreg is sm_90a's, sm_100f's and sm_120f's (PTX ISA, `SETMAXNREG`).
CUDA_EXPONENTIALS = 16
"""The base-2 exponentials a CUDA multiprocessor's special-function units return a clock, every compute
capability from 7.5 to 12.x alike (the CUDA C++ Best Practices Guide 13's §12.1.1 Table 5, `lg2.approx.f32`'s
row, where CUDA 13 moved the throughput table; matches the measured MUFU.EX2 rate on an H200), but B300's
twice it (`_B300`)."""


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
                       # interval growing with the head width's mix. Another resident program's warps hide
                       # about a sixth of a program's intervals, where its own would hide them whole: a
                       # coefficient calibrated on the d256 attention dQ's issue rate at one resident program
                       # and at two (ncu); two decode walks a multiprocessor likewise ran 1.54x the interval
                       # priced over both programs' warps (M-NA-27c-a100: B1/K32768/d128 at one program 113.7
                       # us walked, 108.9 priced; at two 140.3, 91.2).
                       Multiprocessor(resident_threads=2048, resident_blocks=32, register_raises=None,
                                      issue_interval=8.7, resident_issue_share=0.17),
                       vector_per_clock=128, exponentials_per_clock=CUDA_EXPONENTIALS,
                       integer_per_clock=INTEGER_PER_CLOCK, integer_multiply_adds_per_clock=INTEGER_PER_CLOCK,
                       global_reduction_requests_per_clock=3.0 / 16, whole_reduction_requests_per_clock=0.34)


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
                       # A warp's issue interval in a walk, 4.6 clocks on a GH200, as measured on a
                       # decode walk (Q16/K128, three stages, one warpgroup a program and one resident,
                       # one warp a scheduler) and on a KDA intra launch at two warps a scheduler. Not a
                       # serial walk's at two warps a scheduler or more (row 14308): the d64 forward's six
                       # arms (64 x 64, 64 x 128 on three consumers and 64 x 256, causal and full; ncu)
                       # took their tensor pipe's active cycles plus a little over a clock an instruction
                       # a scheduler, which its serial price orders as measured, where this interval over
                       # two warps (2.3 slots an instruction) priced the causal 64 x 256 walk above 64 x
                       # 128's, which ran slower.
                       Multiprocessor(resident_threads=2048, resident_blocks=32, issue_interval=4.6),
                       vector_per_clock=256, exponentials_per_clock=CUDA_EXPONENTIALS,
                       integer_per_clock=INTEGER_PER_CLOCK, integer_multiply_adds_per_clock=INTEGER_PER_CLOCK,
                       # Element-wise reductions: scalar `red.global.add.f32` of a wgmma accumulator's layout
                       # (two lanes' adjacent columns half a sector each, eight sectors a warp's instruction),
                       # 2.23G sectors at L2's reduction input in 33.2 ms on a GH200's 132 multiprocessors
                       # at 1.83 GHz, a whole kernel's fit as Ampere's is (attention_dkv_shared at width 256,
                       # bound by its load-store unit's throttle, not by L2).
                       global_reduction_requests_per_clock=2.23e9 / (33.2e-3 * 132 * 1.83e9),
                       # The same kernel's adds two words a lane (`red.global.add.v2.f32`): one request a
                       # sector, whole sectors, eight a warp's instruction, 1.116G of them over 35.76M cycles
                       # on each of its 132 multiprocessors, lg_throttle its first stall.
                       pair_reduction_requests_per_clock=1.1157e9 / (35.76e6 * 132),
                       # TMA reductions (cp.reduce.async.bulk add of fp32 tiles) into tiles L2 holds (a
                       # program's own one or four in turn, as a walk adds into its gradient's), every
                       # multiprocessor streaming them: 3.01 to 3.18 TB/s on an H100 at 1980 MHz, at one or
                       # two programs a multiprocessor, one or four in flight, 16 or 32 KiB tiles alike, 80%
                       # of its TMA stores' into them; its input's peak, 21.7, priced them at half their time.
                       # A fresh tile's reduction reads its lines from HBM: 1.1 TB/s, which device memory's
                       # bytes price.
                       l2_reduction_bytes_per_clock=11.8, l2_shares_reductions=True,
                       # Hopper's, from a GH200's executed SASS at Dew's 0.12.1 build (ncu source counts, each
                       # loop's address group): the attention forward's consumer step at 64 x 64, 64 x 128 and
                       # 64 x 256 (past its arithmetic and HGMMAs: four waits on ring slots and their four
                       # arrivals, two calls and an accumulator's store, three waits and two accumulator
                       # reads, the keys' and values' descriptors and their advances, the queries' formed
                       # once), the dense GEMM's at 64 x 128 (three calls of both operands from slots) and 128
                       # x 256 and the grouped forward's (both with no-ops per 256-wide call); a ring slot's
                       # address and parity per wait in both kernels (instructions of their groups no other
                       # primitive issues). Each tiled load issues the coordinate workaround's two votes, bit
                       # reverse, first-set-bit and subtract; the lane ID both copies read is shared.
                       # Descriptor and coordinate register moves vary even at one rank.
                       control=Control(wait=2, turn=6, arrival=1, retire=1, product=1, descriptor=5.5,
                                       advance=1, wide=3, load_coordinates=5, commit=2, trip=1),
                       tma=True, dependent_launch=True, cluster=2)


# Blackwell's tcgen05 family: tcgen05 (sm_100a) and mma.sync, no wgmma; tensor memory, a pair's 2-CTA
# products and multicast, block-scaled operands (PTX ISA, tcgen05.mma's kind::mxf8f6f4 and mxf4nvf4).
_BLACKWELL = Architecture(('tcgen05', 'mma.sync'), {'16bit': 8192, 'tf32': 4096, '8bit': 16384},
                          # A warp's issue interval in a walk Hopper's (4.6 clocks, `_HOPPER`), its schedulers
                          # alike (four a multiprocessor, a warp's instruction a clock each); unstated, a
                          # B200's one-warpgroup walks priced no latency, their issuers ranked by throughput.
                          Multiprocessor(resident_threads=2048, resident_blocks=32, issue_interval=4.6),
                          vector_per_clock=256, exponentials_per_clock=CUDA_EXPONENTIALS, tmem_columns=512,
                          integer_per_clock=INTEGER_PER_CLOCK,
                          integer_multiply_adds_per_clock=INTEGER_PER_CLOCK, tma=True, dependent_launch=True,
                          cluster=2, block_scales=True)


_B200_CLOCKS = 1965 / 2032
"""A B200's in-kernel seconds at a B300's clock: its clocks (1965 MHz) at the B300's 2,032 MHz, the same
multiprocessors (`GpuTarget('sm103')`'s latencies, until a B300 measures its own)."""


# HGX B200 and B300 state 36 dense PF8 per eight GPUs. Dense NVFP4 doubles that rate on
# B200 (72 PF4) and triples it for B300's K96 instruction (108 PF4). Keep the ordinary SKU cap.
# https://www.nvidia.com/en-us/data-center/hgx/
_B200 = dataclasses.replace(_BLACKWELL, tensor_rates={**_BLACKWELL.tensor_rates, 'nvfp4': 32768})
# B300 doubles the special-function units' throughput for attention's exponentials ("SFU throughput has been
# doubled for key instructions used in attention"; its table's SFU EX2, 5 TeraExponentials/s on B200 and 10.7
# on B300), Inside NVIDIA Blackwell Ultra:
# https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/
_B300 = dataclasses.replace(_B200, tensor_rates={**_B200.tensor_rates, 'nvfp4_k96': 49152},
                            exponentials_per_clock=2 * CUDA_EXPONENTIALS)


# Consumer Blackwell (RTX 50, RTX PRO 6000) runs sm80's mma.sync forms, its blocks moved by TMA: Ada's rates.
# Its components are those PTX's forward compatibility gives every NVIDIA GPU after it too: mma.sync and
# cp.async from sm_80, TMA and grid dependency control from sm_90, no arch-specific instruction (wgmma's
# sm_90a, tcgen05's sm_100a), which no capability implies.
# Reductions into global memory, each a Mosaic GPU kernel bound by them over every multiprocessor of an RTX
# PRO 6000, its programs each adding into a slot of its own, the slope of its time over its iterations (its
# PTX unread): an accumulator layout's scalar adds (half-filled sectors), whole sectors' scalar and pair adds,
# and TMA reductions of a 64 x 64 fp32 tile; programs sharing slots run slower under contention.
_BLACKWELL_CONSUMER = Architecture(('mma.sync',), {'16bit': 1024, 'tf32': 512, '8bit': 2048},
                                   Multiprocessor(resident_blocks=24), vector_per_clock=256,
                                   exponentials_per_clock=CUDA_EXPONENTIALS,
                                   integer_per_clock=INTEGER_PER_CLOCK,
                                   integer_multiply_adds_per_clock=INTEGER_PER_CLOCK,
                                   global_reduction_requests_per_clock=0.2695,
                                   whole_reduction_requests_per_clock=0.2192,
                                   pair_reduction_requests_per_clock=0.2190,
                                   l2_reduction_bytes_per_clock=7.04, tma=True, dependent_launch=True)


# A TPU's: its MXU's FLOPs a clock (v5e 197 TF over 1.5 GHz -> 131072) and the scoped VMEM limit at XLA's
# default, read from a Mosaic kernel's refusal of a scratch it uses whole (a flag such as
# --xla_tpu_scoped_vmem_limit_kib moves it): v5e 16 MiB; v6e 32 MiB.
# v6e: two 256x256 MXUs, 918 TF over its clock -> 524288. T4: 65 TF fp16 summed in fp32 and 8.1 TF fp32
# over 40 SMs at 1590 MHz -> 1024 and 128.
# VMEM capacity: v6e 128 MiB from an allocation refusal; v5e 128 MiB by Google's specification, pending a
# refusal.
# Its VPU's fp32 operations and its transcendental unit's exponentials a clock, measured (Google's pages state
# neither): a Pallas kernel's chain over one VMEM-resident 512 x 1024 fp32 block, the slope of its wall time
# over 256 to 4096 iterations, each iteration one step or four, over the clock its MXU's peak gives.
# An iteration costs the block's VMEM read and write beside its steps, so a unit's own rate is the four-step
# iteration's excess over the one-step's, a third of it a step: the VPU's a multiply-add's, two operations an
# element, and the exponentials an exp2's. That read and write is 4 MiB an iteration, which a TPU states no
# rate of (no shared memory, `templates.cost.rates`): the unit rates hold none of it, and nothing prices a
# form's VMEM traffic there. A step (`step_seconds`) holds its body's own, once: a substitution row reads its
# chunk's 64 x 128 fp32 values and writes a row, 33 KiB, a small part of a v5e's step, the rest the chain's
# latency.
_TPUS = {'v5e': Architecture(('tpu',), {'16bit': 131072}, None, scoped_vmem=16 * 2 ** 20,
                             vmem_bytes=128 * 2 ** 20, deep_left_copy=1.25,
                             vector_per_clock=1.67e12 / (197e12 / 131072),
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
         # refusal of its pipelined blocks ("limit 16.00M exceeded scoped vmem limit" on a v5p, as on a
         # v5e; on a TPU7x as on a v6e), its VMEM from an allocation refusal ("would exceed memory"), its
         # MXU's tile from its refusal of an fp32-by-bf16 product ("Bad rhs type: 128, 128" and "256, 256")
         # and its float16 from its refusal of a float16 load ("Invalid vector type for load"); its exp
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
        return {(10, 0): _B200, (10, 3): _B300}.get((major, minor), _BLACKWELL)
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
    summed_walks: bool = False
    """Whether a paired A/B on the part timed a grouped launch's exactly summed walks against its tensor-core
    sums at every shape its pricing sums exactly, each within 5%, so an fp32 output at the default precision
    sums exactly there where that prices no slower (`grouped_mosaic._Mosaic.sums_exactly`, row 15359)."""


@dataclasses.dataclass(frozen=True)
class Clocked:
    """A die's step latencies at its clock, measured, which every part of that die at that clock shares
    (`GpuTarget.clocked`: an A100-SXM4's 40 GB and 80 GB parts, one GA100 at one 1410 MHz boost; never a part
    of another clock or power limit, a Workstation RTX PRO 6000's beside a Server Edition's). None where not
    measured."""

    step: float | None = None
    """The least one step of a form's dependent chain costs on XLA's path (the work-span model's step,
    `templates.cost.Work.span`), each step reading the last: the slope over its iterations of a loop XLA
    lowers, measured per device. A span counts dependent steps, a chunk's forward-substitution row (64 rows of
    128 values) two of them on every device, its contraction and its set (`dew.algebra.linear_scan`'s
    `Chunk.substituted`). What bounds a step is the device's: on a GPU each iteration's launch, a one-element
    loop's launch and predicate; on a TPU, whose iterations launch nothing (a one-element loop's slope
    indistinguishable from zero), its body, half the substitution row's slope, a step of two vector
    operations: a form whose iteration body is longer is priced approximately there until measured as its own.
    None where none was measured, so a form's span there is priced by no time."""
    kernel_step: float | None = None
    """One dependent step's latency within a kernel: a tile's 128-lane reduction broadcast into the next
    step's operand, in one program, each reading the last (a template walk's span, `templates.cost.walked`),
    measured as the slope over 1,024 to 16,384 steps."""
    product: tuple[float, float] | None = None
    """A tile walk's warpgroup product waited on (`templates.cost.Chain`, `chained`): its fixed seconds and
    its seconds a column (a 64 x N product of 16-bit operands 64 deep)."""
    barrier: float | None = None
    """Two warpgroups' round trip through a block's barriers (`templates.cost.chained`)."""
    copy: tuple[float, float] | None = None
    """A tile one warpgroup copies from the L2 into shared memory, waited on: its fixed seconds and seconds a
    byte, the multiprocessor's and the L2's, which every part of the die shares; the latency of the copies a
    walk waits on where the L2 serves them (`GpuTarget.copy_latency`, where its part measured none of its own
    from device memory). Measured beside its serial programs' turns (M-NA-154): a serial launch's programs
    priced overlapping each other's turns, and a lone one waiting out its whole copies, only on a die that
    states it (`templates.cost.launch_seconds`)."""
    mma: tuple[float, float] | None = None
    """A synchronous warp product (`mma.sync`) waited on, each reading the last's accumulator through
    registers (`templates.cost.Chain.mma_products`): its fixed seconds and its seconds a column (a 64 x N
    product of 16-bit operands 64 deep, four warps), a fact of its own beside a warpgroup product's
    (`product`)."""
    fence: tuple[float, float] | None = None
    """A warpgroup's stores to shared memory made visible to its next product (`commit_smem`) and waited on
    (`templates.cost.Chain.fences`): its fixed seconds and its seconds a byte stored since its last fence (an
    accumulator restaged as the next product's operand), past the product and barrier it sits between."""
    store: tuple[float, float] | None = None
    """A tile one warpgroup stores from shared memory to device memory by TMA (`plgpu.copy_smem_to_gmem`),
    waited on (`wait_smem_to_gmem`, whole or for its reads alike; `templates.cost.Chain.stores`): its fixed
    seconds and its seconds a byte."""
    store_reduce: tuple[float, float] | None = None
    """The same store reducing into its destination (`reduction_op`, cp.reduce.async.bulk;
    `templates.cost.Chain.reduced_stores`), waited on: its fixed seconds and its seconds a byte."""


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
    l2_partitions: int | None = None
    """The partitions its L2 (`l2_bytes`) is split into, each caching for the multiprocessors attached to it
    (a GA100's two, the Ampere architecture whitepaper's "L2 cache partitions"), so the L2 a partition's
    programs keep is its share, whatever the part's own L2 (`runtime_facts`); None where unmeasured."""
    measured: Mapping[str, Measured] = dataclasses.field(default_factory=dict, hash=False)
    clocked: Mapping[str, Clocked] = dataclasses.field(default_factory=dict, hash=False)
    int8_triton_gemm: bool = False
    """Whether XLA's Triton GEMM fusion computes int8 dots right on this GPU: on none measured, an
    A100 and an RTX PRO 6000 Blackwell, at jaxlib 0.11.2 (openxla/xla#51016;
    `dew.nn.kernels.templates.compiling.triton_wrong`)."""
    triton_gemm_fusions: bool = True
    """Whether a training step keeps XLA's Triton GEMM fusions on this GPU (`dew.training.memory`): off
    where a step measured cuBLAS's GEMMs faster with them off, an A100's (26a01bc18), an L4's
    (71966bcea) and an H100's (0fb7f065e), unless a module the step runs keeps them (`TritonGemm`)."""
    dot_merger: bool = False
    """Whether a training step keeps XLA's dot merger on this generation (`dew.training.memory`): on for
    sm80 and sm90, whose training steps measured on par with and without it on an A100 and a GH200 (within
    0.7% of step time; row 15446), so XLA's default stands there, every part of the generation alike;
    off, the dots that share an input run apart, where a step measured faster apart (an RTX 4080's, every
    full step 3.8-4.1%, docs/performance.md) or none was measured."""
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
    def kernel_vmem(self) -> int | None:
        """The VMEM a Dew kernel on a TPU core may scope (`shared_budget`): half its VMEM (`vmem_bytes`), a
        stated rule rather than a measurement, the other half headroom for what its compiler holds beside a
        kernel's buffers and for XLA's own fusions. A kernel past XLA's default (`scoped_vmem`) states its own
        limit at its launch's statement (`mosaic_tpu.VmemRings.kernel`). None on GPUs and where no rule
        states the core's VMEM."""
        return None if self.vmem_bytes is None else self.vmem_bytes // 2

    @property
    def deep_left_copy(self) -> float:
        """The left blocks a TPU core's matmul lowering holds once more past `mosaic_tpu.COPY_DEPTH`
        (`Architecture.deep_left_copy`)."""
        return self.architecture.deep_left_copy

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
    def mma_latency(self) -> tuple[float, float] | None:
        """A waited synchronous warp product's fixed seconds and seconds a column on this die at its clock
        (`Clocked.mma`); None where unmeasured, never a warpgroup product's (`product_latency`)."""
        return self.clocks.mma

    @property
    def store_latency(self) -> tuple[float, float] | None:
        """A waited TMA store's fixed seconds and seconds a byte on this die at its clock (`Clocked.store`);
        None where unmeasured."""
        return self.clocks.store

    @property
    def store_reduce_latency(self) -> tuple[float, float] | None:
        """A waited TMA reduction's fixed seconds and seconds a byte on this die at its clock
        (`Clocked.store_reduce`); None where unmeasured."""
        return self.clocks.store_reduce

    @property
    def fence_latency(self) -> tuple[float, float] | None:
        """A warpgroup's shared-memory fence's fixed seconds and seconds a byte stored since its last on this
        die at its clock (`Clocked.fence`); None where unmeasured."""
        return self.clocks.fence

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
        """A waited tile copy's fixed seconds and seconds a byte: from device memory on the part
        (`Measured.copy`), else from the L2 on its die (`Clocked.copy`); None where neither was measured."""
        measured = None if self.part is None else self.part.copy
        return measured if measured is not None else self.clocks.copy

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
    def summed_walks(self) -> bool:
        """Whether a grouped fp32 output at the default precision may sum exactly on this part where that
        prices no slower (`Measured.summed_walks`); False where no one measured it."""
        part = self.part
        return part is not None and part.summed_walks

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
# 8 key heads (float64-gated, every arm within it). On an A100 and an A10 (sm86) the FA wheel measured
# faster at each width than tokamax's Triton and cuDNN, on an H100 than those and tokamax's Mosaic, and
# over packed documents on an A100 and an H100 than tokamax Triton's key ranges. Grouped products,
# 8192 tokens x 2048 -> 768 over 64 experts: Dew's Pallas grouped matmul measured many times faster
# than XLA's ragged dot on an A100 and an H100. tokamax 0.0.15's ragged_dot ships a Triton backend
# (TritonRaggedDot: plain, transposed and ragged-contracting products, its VJP through them) that
# needs the triton and jax-triton packages, which Dew's locks do not carry (locks/cuda12.txt,
# cuda13.txt), so it was not measured here; its Mosaic one's backward takes no mixed dtypes. No
# tokamax implementation is a row's kernel; Dew calls its own through tokamax's Op. Decode (bf16, one
# query, A100-SXM4-40GB, synchronized by dew.telemetry.benchmark.samples): Qwen3-0.6B's 16/8 heads of
# 128 at 1 to 128 rows over 2048 to 131072 keys, the decode kernel measured faster than cuDNN in
# geometric mean and in most shapes, widest at one row of 131072 keys, and close behind where cuDNN
# wins; Qwen3.5-0.8B's 8/2 heads of 256, which cuDNN does not take on sm80, the decode kernel within a
# few percent of the fastest in geometric mean.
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
              memory_bandwidth=1555e9, memory=40 * 10 ** 9, triton_gemm_fusions=False, dot_merger=True,
              # The Ampere Tuning Guide's "Increased L2 Capacity": A100's 40 MB.
              l2_bytes=40 * 2 ** 20,
              l2_partitions=2,
              # An A100-SXM4-40GB's steps, its 80 GB part's alike (one GA100 at one 1410 MHz boost): on
              # XLA's path a loop iteration, 5.96 us (its one-element loop's slope over 64 to 1024
              # iterations, close to the line); in-kernel a dependent lane reduction's 225.3 ns. A tile one
              # warpgroup copies by cp.async from the L2, waited on: a fixed latency plus a per-byte cost,
              # the line close at large tiles and well off at small ones; from device memory past an
              # eviction, a higher latency and per-byte cost. The L2 serves the copies a walk waits on: d256
              # attention's dQ and dK/dV launches read nearly all of their tiles' sectors from it, their
              # DRAM reads a small fraction of their tiles' bytes.
              clocked={'NVIDIA A100-SXM4': Clocked(step=5.96e-6, kernel_step=225.3e-9,
                                                   copy=(41.1e-9, 18.22e-12))},
              # tools/device_facts.py on an A100-SXM4-40GB: its stream (1.555 TB/s by its clocks), its
              # launch; its L2's warm read over 256 KiB to 16 MiB, with a fixed cost, well above its cold
              # stream (two rounds within a few percent).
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
              dot_merger=True,
              # The Hopper Tuning Guide's "Increased L2 Capacity": H100's 50 MB.
              l2_bytes=50 * 2 ** 20,
              # A step whose head takes its gradient in the backward a tile at a time, unfused, compiled for
              # an H100: Qwen3.5-4B's at 2 x 4096 tokens under 'full' holds many layers' product operands at
              # its peak and no layer's gradient, its weight gradients run after the backward. For an A100
              # each layer's weight gradient runs in its backward (row 3341, compile-only; an L4's attention
              # kernel compiles for none).
              # An H100 80GB HBM3's steps: on XLA's path a loop iteration, 4.93 us; in-kernel a dependent lane
              # reduction's 142.7 ns, both within a few percent across rounds. A GH200's are measured at its
              # own power limit, its graphics clock locked: on XLA's path a one-element loop's iteration and
              # in-kernel a dependent lane reduction, its products and a barrier round trip within a few
              # percent across rounds.
              # An H100's in-kernel latencies, each the slope over 256 to 4,096 dependent steps at its
              # 1980 MHz (REC-latencies-h100-e81d55e9, two rounds within 1%): a waited warpgroup product
              # 25.6 ns and 1.099 ns a column over N 64 to 256; a barrier round trip 62.8 ns; a synchronous
              # warp product reading the last's accumulator 1.675 ns a column through the origin over N 64
              # and 128; an accumulator restaged through shared memory as the next product's operand 47 ns
              # and 5.2 ps a byte past its product and barrier, over 8 and 16 KiB. Its tile copies, measured
              # (from device memory past an L2 eviction 461 ns and 4.67 ps a byte, from the L2 209 ns at 4 KiB
              # to 502 at 64 KiB), are stated for neither: a walk's whole-waited copies are priced at none
              # until a walk tells the copies its working set holds in the L2 from the cold ones, whose cold
              # line priced a recurrence's reverse, its reloads in the L2, at 1.37x its time. A tile stored
              # from shared memory by TMA and waited, 32.5 ns and 15.8 ps a byte, a reduction into device
              # memory 36.7 ns and 19.74 ps a byte, over 4 to 64 KiB, fresh or one place and whole or for its
              # reads alike (two rounds within 3 ns, its clock at 1980 MHz).
              clocked={'NVIDIA H100 80GB HBM3': Clocked(step=4.93e-6, kernel_step=142.7e-9,
                                                        product=(25.6e-9, 1.099e-9), barrier=62.8e-9,
                                                        mma=(0.0, 1.675e-9), fence=(47e-9, 5.2e-12),
                                                        store=(32.5e-9, 15.8e-12),
                                                        store_reduce=(36.7e-9, 19.74e-12)),
                       'NVIDIA GH200 480GB': Clocked(step=3.00e-6, kernel_step=153.7e-9,
                                                     product=(20.6e-9, 1.156e-9), barrier=85.0e-9)},
              # tools/device_facts.py on an H100 SXM and a GH200: their streams, launches and hand-offs; the
              # H200's stream fit the same way.
              # The H100 PCIe's two rounds of tools/device_facts.py agreed within a few percent, its hand-off
              # the same in both; its launch fit no line (negative slopes).
              measured={'NVIDIA H100 80GB HBM3': Measured(1.87e-6, 3.190e12, launch=1.02e-6, handoff=0.78e-6),
                        'NVIDIA H100 PCIe': Measured(2.11e-6, 1.980e12, handoff=0.695e-6),
                        # Its multiprocessors' clock under a training step's sustained tensor-core load is
                        # held down, a long back-to-back stream of the 4B's up kernel gradient running under
                        # the software power cap throughout. A short launch runs faster before the cap bites,
                        # the clock a few timed rounds meet; ncu's base-clock control reads between the two. A
                        # tile copied from device memory past an L2 eviction, waited on, is latency-bound over
                        # 4 to 64 KiB, and only somewhat faster from L2.
                        'NVIDIA GH200 480GB': Measured(2.51e-6, 3.812e12, launch=0.86e-6, handoff=0.71e-6,
                                                       loaded_clock=1.358e9, copy=(464.5e-9, 5.17e-12),
                                                       summed_walks=True),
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
              # to 1024 iterations, its rounds within a few percent of the line); in-kernel a dependent lane
              # reduction's 144.0 ns.
              # In-kernel at 1965 MHz, a chained step each (the H100's probes, two rounds within 1%): a
              # tcgen05 product's 198, 259 and 398 ns at 64, 128 and 256 columns, 131.3 ns and 1.042 ns a
              # column; mma.sync's 145 and 311 ns at 64 and 128, 2.397 ns a column; a barrier's hand-off
              # 63 ns; a TMA copy from L2 into shared memory, issue to its barrier's completion, 221 to 474
              # ns over 4 to 64 KiB, 204.1 ns and 4.118 ps a byte; a product restaged (its accumulator loaded
              # from tensor memory, stored to shared memory and fenced before the next reads it) 238, 406 and
              # 705 ns past an unrestaged one at 64, 128 and 256 columns of bf16, 82.3 ns and 9.50 ps a byte.
              clocked={'NVIDIA B200': Clocked(step=5.41e-6, kernel_step=144.0e-9,
                                             product=(131.3e-9, 1.042e-9), mma=(0.0, 2.397e-9), barrier=63e-9,
                                             fence=(82.3e-9, 9.50e-12), copy=(204.1e-9, 4.118e-12))},
              # tools/device_facts.py on a B200: its stream's line over 1 MiB to 1 GiB, matching the dram
              # read of its 1 GiB; its launch a kernel after another with no programmatic dependent
              # launch (1.20 us); its hand-off device_facts' (0.651 us a round trip). Its multiprocessors'
              # clock under a step's large products: the time-weighted mean of
              # sm__cycles_elapsed.avg.per_second over the long GEMM launches in the 4B's one-row Muon
              # step under ncu (the driver's software power capping counter running at the default
              # 1,000 W limit), where its idle-sampled clock above stands.
              measured={'NVIDIA B200': Measured(4.29e-6, 6.593e12, launch=1.20e-6, handoff=0.651e-6,
                                                loaded_clock=1.549e9)},
              # HGX B200's PCIe Gen5 x16 a GPU (its datasheet's 128 GB/s both ways); GB200's NVLink-C2C to
              # its Grace (the GB200 NVL72 datasheet's 900 GB/s both ways).
              host_links={'NVIDIA B200': 64e9, 'NVIDIA GB200': 450e9}),
    # Blackwell Ultra, a compile-only sm103 device's facts as the shipping part states them: an HGX B300's
    # "NVIDIA B300 SXM6 AC", CC 10.3, 148 SMs at 2.032 GHz, 7.672 TB/s and 287.4 GB, each of its 8 GPUs'
    # device attributes alike as its CUDA driver states them, where the full die's 160 SMs and 8 TB/s
    # ("Inside NVIDIA Blackwell Ultra") overstate it; HGX B300's 2.25/4.5 PF dense bf16/fp8 a GPU (the HGX
    # table's sparse figures halved over 8 GPUs). A B300 run reads its own (`runtime_facts`).
    GpuTarget('sm103', 'NVIDIA B300', 227 * 1024,
              dense_peaks={'NVIDIA B300': {'bf16': 2.25e15, 'fp8': 4.5e15}}, multiprocessors=148,
              clock_hz=2032e6, memory_bandwidth=7.67232e12, memory=287428640768,
              # Its steps and waited copy a B200's (above), its multiprocessors Blackwell's alike: XLA's loop
              # iteration as measured, in-kernel the reduction's and the copy's clocks at its own 2,032 MHz,
              # until a B300 measures its own. Unstated, every walk's path on it priced nothing, its issuers
              # ranked by throughput alone (its gated delta solve, its GDN step's longest launch).
              clocked={'NVIDIA B300': Clocked(step=5.41e-6, kernel_step=144.0e-9 * _B200_CLOCKS,
                                             product=(131.3e-9 * _B200_CLOCKS, 1.042e-9 * _B200_CLOCKS),
                                             mma=(0.0, 2.397e-9 * _B200_CLOCKS), barrier=63e-9 * _B200_CLOCKS,
                                             fence=(82.3e-9 * _B200_CLOCKS, 9.50e-12 * _B200_CLOCKS),
                                             copy=(204.1e-9 * _B200_CLOCKS, 4.118e-12 * _B200_CLOCKS))},
              # PCIe Gen5 x16 a GPU: "Eight Gen5 x16 links ... per NVIDIA HGX B300 baseboard" (NVIDIA's
              # Enterprise Reference Architecture, HGX AI Factory, Components).
              host_links={'NVIDIA B300': 64e9}),
    GpuTarget('sm120', 'NVIDIA RTX PRO 6000 Blackwell Server Edition', 99 * 1024,
              dense_peaks={'NVIDIA RTX PRO 6000 Blackwell': {'bf16': 500e12, 'fp8': 1000e12}},
              # The Server Edition's 1.597 TB/s (NVIDIA's RTX PRO 6000 Blackwell Server Edition page and
              # datasheet); 1.792 TB/s is the Workstation part's (the RTX PRO Blackwell architecture
              # whitepaper, p.12).
              aliases=('gpu:g4', 'g4'), multiprocessors=188, clock_hz=2617e6, memory_bandwidth=1597e9,
              # Its 96 GB of GDDR7 (the Server Edition's datasheet) and 128 MB L2 cache (full GB202, NVIDIA
              # RTX PRO Blackwell GPU Architecture Whitepaper).
              memory=96 * 10 ** 9, l2_bytes=128 * 2 ** 20,
              # The Server Edition's steps, its clock unlocked, a Workstation part's clock and power its own:
              # on XLA's path a loop iteration; in-kernel a dependent lane reduction; the slope of a chain of
              # 256 to 4,096 waited steps: mma.sync products (64 x 64 by 64 x N, each onto the last's
              # register accumulator) and a column over N 64 to 256, a warpgroup barrier round trip, every fit
              # within a few percent.
              clocked={'NVIDIA RTX PRO 6000 Blackwell Server Edition': Clocked(
                  step=3.68e-6, kernel_step=137.7e-9, product=(38.08e-9, 3.607e-9), barrier=140.0e-9)},
              # Its memory's: tools/device_facts.py's read stream past an L2 eviction over 1 MiB to 1 GiB,
              # its L2's warm read over 4 to 64 MiB, its launch and its hand-off (its copy fit, L2-resident
              # below 128 MiB, is none); a tile copied by TMA from device memory past an L2 eviction, waited
              # on, over 4 to 64 KiB, and from L2.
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
              # 1024 iterations, a row two steps (close to the line); its one-element loop's slopes
              # indistinguishable from zero. In-kernel: a dependent lane reduction's 133.8 ns.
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
              # A step of a form's chain on XLA's path: half the substitution row's slope, a row two steps.
              # In-kernel: a dependent lane reduction's 141.1 ns.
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


SHARED_BUDGET = 99 * 1024
"""The shared memory a block holds where a target reports none: the least of any CUDA GPU Dew's Pallas
launches run on (sm86, sm89 and sm120 hold 99 KiB), so a launch sized by it fits wherever it runs."""


def tpu(target: GpuTarget) -> bool:
    """Whether `target` is a TPU's: its device kind names one ('TPU v5 lite', 'TPU7x')."""
    return target.device_kind.startswith('TPU')


def shared_budget(target: GpuTarget) -> int:
    """The scratch memory, in bytes, a program on `target` may stage: a GPU block's shared memory, which a
    real device reports (`runtime_facts`), else `SHARED_BUDGET`; the VMEM a TPU core's kernel may scope
    (`GpuTarget.kernel_vmem`), else its scoped VMEM at XLA's default (`Architecture.scoped_vmem`), where it
    is known."""
    if tpu(target) and target.scoped_vmem is not None:
        return target.kernel_vmem or target.scoped_vmem
    return target.shared_limit or SHARED_BUDGET
