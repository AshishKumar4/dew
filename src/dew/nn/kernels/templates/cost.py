"""The kernel cost vocabulary (`Work`) and the template's tile walk over it (`walked`), from a GPU's facts
(`targets.GpuTarget`): docs/design/algebra.md §6.5, kernel-templates.md's toolkit. A program of a tile walk
does tensor-core FLOPs, stages bytes through shared memory (its operand tiles written there and read back by
its matrix instructions), evaluates special-function exponentials and does fp32 operations on the vector units
(the CUDA cores', a TPU's VPU: the algebra between its products); its units overlap, so its time is the
longest unit's at its rate (`walked`, ties broken by the units in series, `dew.algebra.cost.Walk`). The tensor
cores' rate is the generation's (`GpuTarget.tensor_rate`), the vector and special-function rates its
architecture's (`targets.Architecture.vector_per_clock`, `exponentials_per_clock`), shared memory's its
multiprocessor's (`Multiprocessor.shared_bytes_per_clock`). Nothing ranks a launch's configs by it
(kernel-templates.md §7: configs are derived); the derivation prices a form a template's algebra takes by it
(`dew.algebra.derive`, `dew.algebra.carry`)."""


import dataclasses
import functools
import itertools
import math
import operator
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels import targets

if TYPE_CHECKING:
    import numpy as np


def estimate(flops: float, *arrays, transcendentals: float = 0) -> pl.CostEstimate:
    """A launch's cost as it states it to XLA and to Dew's FLOP count (the custom call's cost estimate,
    `dew.telemetry.instrumentation.sizes`): its `flops`, its `transcendentals`, and the bytes each of
    `arrays`, its operands and outputs, takes in memory once (`stored`)."""
    return pl.CostEstimate(flops=round(flops), transcendentals=round(transcendentals),
                           bytes_accessed=stored(*arrays))


def stored_bytes(shape: tuple, dtype) -> int:
    """The bytes an array of `shape` and `dtype` takes in memory, a packed dtype's two elements a byte."""
    return math.prod(shape) * itemsize_bits(dtype) // 8


@functools.cache
def itemsize_bits(dtype) -> int:
    """`jax.dtypes.itemsize_bits` of `dtype`, once a dtype: a derivation sizes every array of each config it
    prices."""
    return jax.dtypes.itemsize_bits(dtype)


def stored(*arrays) -> int:
    """The bytes `arrays` take in memory, each once (`stored_bytes`: a packed dtype's two elements a byte); a
    semaphore's or a barrier's none, an extended dtype of no data (a GEMM's tail flags)."""
    return int(sum(stored_bytes(array.shape, array.dtype) for array in arrays
                   if not jnp.issubdtype(array.dtype, jax.dtypes.extended)))


@dataclasses.dataclass(frozen=True)
class SegmentSteps:
    """Actual steps of each segment, summed over all roles and programs (not per-role shares)."""

    counts: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class Stated:
    """What a launch states of its cost beside its kernel's emission, which counts the rest
    (`emission.costed`): the steps of its walks, every consumer's over the call's batch and heads (`steps`,
    attention's `walks`, the recurrence's `launch_kernel`'s: a laid call's mean chunks a sequence over
    its sequences), the trips its data decides, which the count multiplies a step's work by; the bytes it
    reads and writes where it reads a part of a buffer (`bytes_accessed`: a laid recurrence's operand at the
    extent it reads), None where they are each buffer its body touches once, which its count finds
    (`emitted.Emitted.touched`; audit C3, row 14238: a statement of its arrays left a backward's row
    statistics unpriced); the most steps one of its programs walks (`longest`, its critical path) where its
    programs walk unequal shares (a causal walk's tiles), None where each walks their mean; the output tiles a
    persistent launch's programs visit together (`tiles`, `persistent.tiled`'s), each role's work a tile its
    visit's (`emitted.Role.tiled`), None where each program visits one; and the steps of `steps` whose
    consumer's share issues its products (`issued`: a share past its group's rows issues none,
    `mosaic.Issuer.issued_unless`), the work under that predicate counted that many steps, the rest every
    step, None where every share issues (row 14227); and the share of `steps` each segment of a walking
    warpgroup's walk takes (`segments`, in the order its body walks them, each an equal run of its loops: a
    causal walk's tiles it sees whole, then its masked ones, `emitted.Emitted.stepped`), None where its
    loops step alike, their mean (row 14308: a causal forward's masked loop, a step in 32 of its walk, was
    counted as half of it)."""

    steps: float
    bytes_accessed: int | None = None
    longest: float | None = None
    tiles: float | None = None
    issued: float | None = None
    segments: tuple[float, ...] | SegmentSteps | None = None
    bounded: bool = False
    """Whether its `steps` are the most its data takes, not its count (a grouped GEMM's walk, whose groups'
    sizes are data, `gemm.pricing.walked_tiles`): its call declares its stated work a bound's
    (`instrumentation.BOUNDED`, `emission.costed`), Dew's FLOP count then an upper bound's (row 14274)."""
    common: bool = False
    """Whether what it states is its common walk's alone, its data deciding what else it walks (a chained
    launch's bounded walk, which walks again the rare tiles its flagged walk flags, `chained.guarded_walk`):
    XLA's scheduler reads that common walk, and its call declares its work its data's
    (`instrumentation.UNSIZED`), which Dew's FLOP count leaves unsized, never exact (row 15428)."""
    streamed: float | None = None
    """The steps its producers stream, every program's, summed as `steps` is, where its walking warpgroups
    do not each read every step they load (a role-placed walk, whose issuer walks its products' steps beside
    its consumers, each consumer a share of a step's rows or columns: attention's `Walked.streamed`); None
    where its walking consumers share its producers' ring, each reading every step it loads, a walking
    consumer's share of `steps` (`emitted.Emitted.streams`)."""
    alike: tuple[tuple[int, ...], ...] | None = None
    """Classes of its programs' places that count alike (`emission.emitted`'s places, CTA by CTA, each CTA's
    warpgroups in turn): each class counted at its first place, its others that count's role. Its template
    states them from its schedule's facts (a GEMM's consumers walking alike, its CTAs issuing alike); None
    counts every place. A class whose places count apart misprices: a witness counts every place beside."""

    @property
    def segment_shares(self) -> tuple[float, ...] | None:
        """Weights for issue and endpoints. Only `SegmentSteps` also constrains the aggregate reads."""
        if isinstance(self.segments, SegmentSteps):
            return tuple(count / self.steps for count in self.segments.counts) if self.steps else None
        return self.segments


class Unpriced(ValueError):
    """A primitive in a kernel's body no rule of a count prices (`emission.emitted`), or a product or copy of
    no array (`transfer_work.unreffed`)."""


@dataclasses.dataclass(frozen=True)
class Chain:
    """One dependent path through a tile walk, counted, its latencies a part's (`chained`): its dependent
    reductions (`span`, each `GpuTarget.kernel_step_seconds`), the warpgroup products it waits on (`products`)
    and their columns (`columns`, each a 16-bit step of 64 of their depth), the synchronous warp products it
    waits on, each reading the last's accumulator (`mma_products`, `mma_columns`, at `GpuTarget.mma_latency`),
    the shared-memory fences it waits on and the bytes stored since each (`fences`, `fence_bytes`, at
    `GpuTarget.fence_latency`), the TMA stores to device memory it waits on and their bytes (`stores`,
    `store_bytes`, at `GpuTarget.store_latency`) and those reducing into it (`reduced_stores`,
    `reduced_store_bytes`, at `GpuTarget.store_reduce_latency`; `transfer_work.StoreGroups`), its warpgroups'
    barrier round trips (`barriers`), the tile copies it waits on (`copies`, their `copy_bytes`) through a
    ring of `stages`, two or more, whose S - 1 steps ahead hide what of a copy a step outlasts, and those it
    waits on whole (`whole_copies`, their `whole_copy_bytes`: a copy no slot ahead hides, landing on a barrier
    of its own or waited at once, `emission._Counting.waited`), and the seconds it waits on copies past the
    work they ran under (`exposed`: a one-slot ring's copy issued before its step's last products, priced at
    the part it is counted for, `emission._Counting.exposed`); and `seconds` already priced, paths of launches
    one after another each priced at its own rings (`path`), whatever events they were. A walk of K such steps
    counts K times each and keeps its stages. A ring's copies at one stage are refused (`ValueError`): a path
    of them followed by a walk's ring read that ring at one stage (row 14308: a GH200 forward's queries' copy
    read its walk's copies through its three-stage ring as waited whole, its 64-key tiles priced far past
    their time)."""

    span: float = 0.0
    products: float = 0.0
    columns: float = 0.0
    mma_products: float = 0.0
    mma_columns: float = 0.0
    fences: float = 0.0
    fence_bytes: float = 0.0
    barriers: float = 0.0
    copies: float = 0.0
    copy_bytes: float = 0.0
    whole_copies: float = 0.0
    whole_copy_bytes: float = 0.0
    stores: float = 0.0
    store_bytes: float = 0.0
    reduced_stores: float = 0.0
    reduced_store_bytes: float = 0.0
    exposed: float = 0.0
    seconds: float = 0.0
    stages: int = 1

    def __post_init__(self):
        if self.copied and self.stages < 2:
            raise ValueError(f"a ring's copies through {self.stages} stage hide nothing: whole_copies")

    def then(self, other: "Chain") -> "Chain":
        """This path followed by `other`: their events one after another, waited through the one ring a walk's
        loops share (the shallower one's where both wait on copies through rings apart, which hides less)."""
        stages = (min(self.stages, other.stages) if self.copied and other.copied
                  else self.stages if self.copied else other.stages)
        return Chain(**{name: getattr(self, name) + getattr(other, name) for name in _COUNTED}, stages=stages)

    def whole(self) -> "Chain":
        """This path with its ring's copies waited whole (a slot waited on right after its own copy, no turn
        of the ring between, `emission._Counting.waited`)."""
        return dataclasses.replace(self, copies=0.0, copy_bytes=0.0, stages=1,
                                   whole_copies=self.whole_copies + self.copies,
                                   whole_copy_bytes=self.whole_copy_bytes + self.copy_bytes)

    @property
    def copied(self) -> bool:
        """Whether the path waits on a tile copy through a ring (`stages`)."""
        return bool(self.copies or self.copy_bytes)

    def times(self, count: float) -> "Chain":
        """This path walked `count` times: each event's count multiplied, its ring the same."""
        return dataclasses.replace(self, **{name: getattr(self, name) * count for name in _COUNTED})

    def outlasts(self, other: "Chain") -> bool:
        """Whether this path surely takes at least `other`'s time at every part's latencies (a sufficient
        test, `_kept`'s): at least as many of each event, and, where `other` waits on a ring's copies, its own
        through no more stages."""
        counted = all(getattr(self, name) >= getattr(other, name) for name in _COUNTED)
        return counted and (self.stages <= other.stages or not other.copied)


_COUNTED = tuple(field.name for field in dataclasses.fields(Chain) if field.name != "stages")
"""A path's counts, every field of `Chain` but its ring's `stages`: what `then` sums, `times` multiplies and
`outlasts` compares."""


def _kept(chains: tuple[Chain, ...]) -> tuple[Chain, ...]:
    """`chains` but each another outlasts (`Chain.outlasts`), in their order, one of equal chains kept: the
    longest of them at any part's latencies is the longest of these, so the pruning prices nothing less."""
    kept: list[Chain] = []
    for chain in chains:
        if any(held.outlasts(chain) for held in kept):
            continue
        kept = [held for held in kept if not chain.outlasts(held)] + [chain]
    return tuple(kept)


def _parallel(left: tuple[Chain, ...], right: tuple[Chain, ...]) -> tuple[Chain, ...]:
    """Keep exactly the paths that may dominate at some device's latencies."""
    return _kept(left + right) if left and right else left or right


def followed(first: tuple[Chain, ...], then: tuple[Chain, ...]) -> tuple[Chain, ...]:
    """The paths of `first`'s work followed by `then`'s, run one after the other: each of the one's paths
    then each of the other's (`Chain.then`), each another outlasts left out; either's where the other has
    none."""
    if not (first and then):
        return first or then
    return _kept(tuple(one.then(other) for one in first for other in then))


_NOT_ISSUED = {"issued": False}
"""A `Work` field no kernel body issues instruction by instruction (its device bytes, span, dependent paths,
fused kernels and kept bytes): every other field is a unit a body issues (`ISSUED_UNITS`)."""


@dataclasses.dataclass(frozen=True)
class Work:
    """Work shared by algebra terms and template instructions (docs/design/algebra.md §6.5).
    Tensor work is split by instruction mode, including each native NVFP4 length. CUDA cores
    perform the IEEE fp32 products and conversions. Traffic is split by memory level.

    A schedule prices the longer of unit time and dependent steps at their latency. For XLA fusions
    (`dew.algebra.cost.Fused`), each kernel pays the target's launch cost. A template walk (`walked`)
    prices the waits on its dependent paths (`Chain`) where the target has measured them."""

    flops: float = 0.0
    operations: float = 0.0
    exponentials: float = 0.0
    conversions: float = 0.0
    device_bytes: float = dataclasses.field(default=0.0, metadata=_NOT_ISSUED)
    l2_bytes: float = dataclasses.field(default=0.0, metadata=_NOT_ISSUED)
    """The bytes a launch's copies read from device memory past each buffer's whole, its own reads of it
    past it (`emission.launch_work`), so at most its rereads: a tile's repeated reads of an operand other
    programs read, met in the L2 (`GpuTarget.l2_rate`), the device memory's own unit's rate a level up
    (`units`: row 14180, the two-level memory a launch's body counts)."""
    device_reads: tuple[float, ...] = dataclasses.field(default=(), metadata=_NOT_ISSUED)
    """The bytes of a body's `device_bytes` its copies into shared memory read on every path its data may
    take (no store or reduction, nor a copy under a conditional its data decides), each buffer's at its place
    among the body's inputs (`count_refs.Buffer`), which a launch's `l2_bytes` reads past that buffer's whole
    (`emission.launch_work`): summed, repeated and taken at their most buffer by buffer, so one buffer's
    rereads hide no other's reads."""
    shared_bytes: float = 0.0
    tf32_flops: float = 0.0
    span: float = dataclasses.field(default=0.0, metadata=_NOT_ISSUED)
    fp8_flops: float = 0.0
    nvfp4_flops: float = 0.0
    nvfp4_k96_flops: float = 0.0
    """Native block-scaled E2M1 FLOPs, separately for the K64 and K96 instructions.
    A decoded product contributes to the mode its tensor cores issue."""
    kernels: float = dataclasses.field(default=0.0, metadata=_NOT_ISSUED)
    kept_bytes: float = dataclasses.field(default=0.0, metadata=_NOT_ISSUED)
    """The bytes XLA's fusion moves between the vector registers and the on-chip memory its kernels keep their
    operands and results in (`dew.algebra.cost.work`'s: a leaf's read once, a reduction's and a product's
    result written once and read once): a TPU's VMEM, at its rate (`GpuTarget.vmem_rate`); a GPU's on-chip
    copies, which no rate prices (`rates`)."""
    integer_operations: float = 0.0
    """32-bit integer operations a CUDA multiprocessor's ALU issues (add, shift, logic, comparison), beside
    its fp32 lanes at its own rate (`Architecture.integer_per_clock`)."""
    integer_multiply_adds: float = 0.0
    """32-bit integer multiplies and multiply-adds (IMAD, which a bit form's left shift by a multiply is too,
    `dew.algebra.bits.BitForm.work`), issued on the FMA pipe beside the fp32 lanes' FFMA at their own rate
    (`Architecture.integer_multiply_adds_per_clock`), their seconds the fp32 lanes' unit's (`units`)."""
    unpriced_operations: float = 0.0
    """Elementwise operations no rule prices (`operation_work.operation_work`: an atan2's, an erf_inv's,
    which no kernel's body holds and no probe has measured), one an output element, at no rate (`units`): a
    form taking more of them is never cheaper (`dew.algebra.cost.cheaper`), its price never a guess."""
    fused_multiply_adds: float = 0.0
    """The adds the assembler fuses into the multiply each alone reads (FFMA, ptxas's --fmad, its default),
    an element each, their multiplies among `operations`: a body's multiply whose one use is an add of its
    shape (`emission`), a product's on the CUDA cores (`Precision.HIGHEST`'s FLOPs, an FFMA two,
    `multiplied`). A CUDA multiprocessor's lanes run each within its multiply's instruction, a TPU's VPU as
    an operation of its own (`Rates.fused`); counted apart, so every field stays work a unit issues and a
    branch's or a role's most of each unit is never another's credit (the review of lane/toolkit
    5cbbe66c586)."""
    issue_excess: float = 0.0
    """The issue slots `issued` counts of a most taken unit by unit (a conditional's branches', `emission`'s
    envelope; its walking roles', a launch's) beyond the most any one of them issues: none of them issues
    another's mix (the review of lane/toolkit c9307c11146), so `issued` takes it off."""
    shuffles: float = 0.0
    """The lane instructions exchanging values among a warp's lanes (SHFL: an inline body's `shfl.sync`, its
    PTX's `shfl.`), each an issue slot a lane (`issued`); the shuffle pipe's own rate, a quarter of a
    multiprocessor's issue (32 lanes a clock), unpriced. A kernel's reductions' butterflies are not counted
    here: the lanes a row spans are its layout's, which its jaxpr does not state (row 12889)."""
    global_reductions: float = 0.0
    """The L2 requests a body's element-wise reductions into global memory make (`red.global`, `atom.global`:
    mma.sync's dQ adds, `atomic_store_p`) where each lane reduces a 32-bit word or less (a scalar, a packed
    pair): a warp instruction's distinct 32-byte sectors its lanes reach (`inline_work._reduced`, read from
    the code Mosaic GPU emits), at the rate its multiprocessor's requests reach L2's reduction input where
    each sector's bytes are reduced whole or in part, whichever is the faster
    (`Architecture.whole_reduction_requests_per_clock`, `global_reduction_requests_per_clock`), those of the
    slower kind (`partial_reductions`, `whole_reductions`) priced the rest of their own rate's time; their
    instructions' issue slots are `control`'s, a TMA reduction's bytes `bulk_reductions` (row 14289: a rate
    in bytes priced a scalar add and a vector one alike)."""
    partial_reductions: float = 0.0
    """Of `global_reductions`, the requests whose sector the instruction's lanes fill only in part (an
    mma.sync accumulator's 4 lanes' pairs, half a sector), each priced at
    `Architecture.global_reduction_requests_per_clock` with the faster rate's share in `global_reductions`
    where it is the slower: a subset, so an envelope of branches or origins (`most`) keeps its every arm's
    requests and the larger arm's partial ones, each priced at a positive rate (a bound)."""
    whole_reductions: float = 0.0
    """Of `global_reductions`, the requests whose sector the instruction's lanes fill whole, priced as
    `partial_reductions` are where the whole rate is the slower (an RTX PRO 6000's, row 16024): the
    requests and either subset an envelope's bound, whichever of a part's two rates is the faster."""
    pair_reductions: float = 0.0
    """The L2 requests of element-wise reductions into global memory whose lanes each reduce two 32-bit
    words (`.v2.f32`, PTX's `.vec_32_bit` adds of fp32 from sm_90; `.v2.bf16x2`), counted as
    `global_reductions` are, at their own rate (`Architecture.pair_reduction_requests_per_clock`)."""
    quad_reductions: float = 0.0
    """The L2 requests of element-wise reductions into global memory whose lanes each reduce four 32-bit
    words or more (`.v4.f32`), counted as `global_reductions` are, at a rate no part states (row 14289: no
    receipt has read one), so a form making more of them is never cheaper (`dew.algebra.cost.cheaper`)."""
    bulk_reductions: float = 0.0
    """The bytes a body reduces into global memory a tile at a time (a TMA reduction, `copy_smem_to_gmem`'s
    `reduction_op`: attention's dQ adds from a staged chunk), whole sectors at L2's reduction input
    (`Architecture.l2_reduction_bytes_per_clock`), none of a lane's instructions; priced at nothing before
    row 14290, so a launch reducing by TMA priced its adds free beside one adding element-wise."""
    control: float = 0.0
    """The instructions a body's warps issue that compute on no unit `units` prices, a lane's slot each (32 a
    warp's instruction), issue slots alone (`issued`): a warpgroup product's tensor-core instructions, each of
    its warps issuing each (`emission._product`), and its walks' own control, their loops' trips, their
    rings' waits and arrivals, their copies and their products' calls, descriptors and waits, each primitive's
    instructions as its architecture lowers it (`multiprocessor.Control`, `emission._Counting.controlled`; row
    14322: a GH200 forward's consumer warp issued them each step beside its arithmetic and HGMMAs), and its
    reductions into global memory, whose L2 requests are their own unit's (`global_reductions`)."""
    chains: tuple[Chain, ...] = dataclasses.field(default=(), metadata=_NOT_ISSUED)

    def __add__(self, other: "Work") -> "Work":
        # Works summed side by side: each path no other outlasts, the side with none's kept as the other's.
        return self._joined(other, _parallel(self.chains, other.chains))

    def then(self, other: "Work") -> "Work":
        """This work followed by `other`'s on one warpgroup: their units summed as `+` sums them, their paths
        followed (`followed`), one work made, as a count's warpgroup chains its equations' works."""
        return self._joined(other, followed(self.chains, other.chains))

    def _joined(self, other: "Work", chains: tuple[Chain, ...]) -> "Work":
        """This work's and `other`'s units summed, their span the longer one's (a chain of works' span is its
        path's sum, which the term that chains them states: `dew.algebra.linear_scan`), their reads buffer by
        buffer, and `chains` their paths."""
        # Read from each work's own dictionary, every field's (`_work_of`): a count joins its equations' works
        # some 200k times a cold step, each field's `getattr` a lookup through the class first.
        mine, theirs = self.__dict__, other.__dict__
        summed = {name: mine[name] + theirs[name] for name in SUMMED_UNITS}
        summed["span"] = max(mine["span"], theirs["span"])
        summed["chains"] = chains
        reads, other_reads = mine["device_reads"], theirs["device_reads"]
        summed["device_reads"] = (by_buffer(operator.add, reads, other_reads) if reads and other_reads
                                  else reads or other_reads)
        return _work_of(summed)


SUMMED_UNITS = tuple(field.name for field in dataclasses.fields(Work)
                     if field.name not in ("span", "chains", "device_reads"))
"""The fields of `Work` two works side by side sum (`Work.__add__`): every field but the span, the paths and
the reads by buffer (`Work.device_reads`), each of which it takes as its own."""


def by_buffer(combined: Callable[[float, float], float], *reads: tuple[float, ...]) -> tuple[float, ...]:
    """`reads` (`Work.device_reads`), each buffer's `combined` (a sum's, a most's, a least's), a buffer one
    reads none of its 0."""
    return tuple(functools.reduce(combined, each) for each in itertools.zip_longest(*reads, fillvalue=0.0))


def _work_of(values: dict) -> Work:
    """The `Work` of `values`, every field's, the dictionary its own, made past the frozen `__init__`'s
    setattr a field: an extraction's prices add works hundreds of thousands of times (row 14214), an add
    through `__init__` measured slower than one made so. `Work` states no `__post_init__` and no slots,
    which this would pass by (its sum's test holds it so)."""
    made = object.__new__(Work)
    object.__setattr__(made, "__dict__", values)
    return made


ISSUED_UNITS = tuple(field.name for field in dataclasses.fields(Work) if field.metadata.get("issued", True))
"""The units of `Work` a kernel's body issues, which its emission counts instruction by instruction: every
field not marked otherwise (`_NOT_ISSUED`). A launch's work from its emission takes each
(`emission.launch_work`), and a launch's programs share each alike beside its device bytes (a program's
share of a launch's work), so a unit added to `Work` is counted and shared wherever these are with no list
to update (row 10793)."""


class Rates(NamedTuple):
    """A target's rate of each unit `units` prices, per second (`rates`), read by name: the tensor cores'
    16-bit, TF32, FP8 and NVFP4 modes, CUDA cores, special-function units, shared memory, the on-chip memory
    XLA's fusion keeps its kernels' operands and results in, the integer units (a CUDA multiprocessor's
    ALU), its FMA pipe's integer multiply-adds, device memory, the element-wise reductions' requests (a
    word a lane's, a pair's) and the TMA reductions' bytes into global memory and a multiprocessor's
    schedulers' issue slots, and the adds fused into multiplies (none of a CUDA multiprocessor's time,
    infinite; a TPU's at its vector units'); None where the target states none.
    Named, so a unit added among them misreads no consumer."""

    tensor: float | None
    tf32: float | None
    eight: float | None
    nvfp4: float | None
    nvfp4_k96: float | None
    cuda: float | None
    special: float | None
    shared: float | None
    kept: float | None
    integer: float | None
    multiply_adds: float | None
    device: float | None
    l2: float | None
    reductions: float | None
    partial_reductions: float
    whole_reductions: float
    pair_reductions: float | None
    bulk_reductions: float | None
    issue: float | None
    fused: float | None


@functools.cache
def rates(target: targets.GpuTarget, *, device: bool) -> Rates:
    """`target`'s rate of each unit `units` prices, per second: the tensor cores' 16-bit, TF32 and FP8 modes
    (FP8's the 16-bit one's where the generation states none, its codes unpacked into 16-bit products), the
    vector units (the CUDA cores, a TPU's VPU), the special-function units, shared memory, the on-chip memory
    XLA's fusion keeps its kernels' operands and results in (`Work.kept_bytes`), the integer units (a CUDA
    multiprocessor's ALU, `Architecture.integer_per_clock`), its FMA pipe's integer multiply-adds
    (`Architecture.integer_multiply_adds_per_clock`), device memory, the element-wise reductions' requests
    into global memory (`Architecture.global_reduction_requests_per_clock`, a pair's
    `pair_reduction_requests_per_clock`), the TMA ones' bytes (`Architecture.l2_reduction_bytes_per_clock`)
    and the instructions its schedulers issue (`Multiprocessor.issue_per_clock`). A CUDA multiprocessor's
    vector units are its fp32 lanes, an instruction a lane a clock (`Architecture.vector_per_clock` their
    FLOPs, two a lane). Each is a multiprocessor's at the clock the target holds under a step's tensor-core
    load (`GpuTarget.loaded_clock_hz`: a B200's measured clock, not its 1.965 GHz boost), or with `device`
    the whole device's (its multiprocessors at that clock, the tensor cores at its datasheet's dense peak
    where it states no clock), where a tile walk's device bytes and XLA's fusion's staged bytes cost nothing
    (infinite), and the issue slots (each kernel of XLA's fusion runs its units in series,
    `dew.algebra.cost.Fused`, which no slot shares), as on a target of no CUDA multiprocessor. What XLA's
    fusion keeps on chip is a TPU's VMEM traffic, with `device` at its VMEM rate (`GpuTarget.vmem_rate`), and
    nothing a GPU's or a tile walk's (infinite); a TPU tile walk's staged bytes are its VMEM's too, at that
    rate (its shared memory's slot). None for a unit the target states no rate of (a TPU's vector and
    transcendental units, an unmeasured TPU's VMEM, a datasheet's missing clock, an integer rate unread)."""
    clock = target.loaded_clock_hz
    if not device:
        each = clock
    else:
        each = clock * target.multiprocessors if clock and target.multiprocessors else None

    def rate(per_clock: float | None) -> float | None:
        return None if per_clock is None or each is None else per_clock * each

    # A TPU has no CUDA multiprocessor, nor its shared memory's rate: its one VMEM is the on-chip memory a
    # Pallas template stages its tiles in (`Work.shared_bytes`), at the chip's VMEM rate (its one core a tile
    # walk's multiprocessor, `multiprocessors=1`), where it was work no rate priced and a TPU template's
    # forms were compared without it (row 8729); an unmeasured TPU's is none.
    architecture, held, tpu = target.architecture, target.architecture.multiprocessor, targets.tpu(target)
    tensor = rate(target.tensor_rate("16bit"))
    eight = rate(target.tensor_rate("8bit"))
    if device:
        # Whole-device pricing where no rate a clock is stated (a TPU7x's): its catalogued peaks.
        tensor = tensor if tensor is not None else target.bf16_peak
        eight = eight if eight is not None else target.fp8_peak
    eight = eight or tensor
    kept = target.vmem_rate if device and tpu else math.inf
    staged = target.vmem_rate if tpu else rate(None if held is None else held.shared_bytes_per_clock)
    vector = architecture.vector_per_clock
    lanes = vector / 2 if vector is not None and held is not None else vector
    # Every element-wise reduction's request at the faster of a whole sector's rate and a half-filled one's,
    # each of the slower kind the rest of its own rate's time (`Work.partial_reductions` where a half-filled
    # sector is the slower, `Work.whole_reductions` where a whole one is): none past it where the part states
    # no whole rate.
    half = architecture.global_reduction_requests_per_clock
    whole = architecture.whole_reduction_requests_per_clock
    fast = max(half or 0.0, whole or 0.0)
    partial, filled = (rate(1 / (1 / slower - 1 / fast)) if slower and slower < fast else None
                       for slower in (half, whole))
    issue = math.inf if device or held is None else rate(held.issue_per_clock)
    return Rates(tensor=tensor, tf32=rate(target.tensor_rate("tf32")), eight=eight,
                 nvfp4=rate(target.tensor_rate("nvfp4")), nvfp4_k96=rate(target.tensor_rate("nvfp4_k96")),
                 cuda=rate(lanes), special=rate(architecture.exponentials_per_clock),
                 shared=math.inf if device else staged, kept=kept,
                 integer=rate(architecture.integer_per_clock),
                 multiply_adds=rate(architecture.integer_multiply_adds_per_clock),
                 device=target.memory_rate if device else math.inf,
                 # A TPU has no L2 cache: every device reread crosses HBM at `memory_rate`. A GPU with no
                 # measured L2 rate prices its rereads at none rather than leave candidates unpriced.
                 l2=(target.memory_rate if tpu else (target.l2_rate or math.inf)) if device else math.inf,
                 reductions=rate(fast or None), partial_reductions=partial or math.inf,
                 whole_reductions=filled or math.inf,
                 pair_reductions=rate(architecture.pair_reduction_requests_per_clock),
                 bulk_reductions=rate(architecture.l2_reduction_bytes_per_clock), issue=issue,
                 fused=rate(vector) if held is None else math.inf)


def nvfp4_product(rows_columns: int, depth: int, *, wide: bool) -> Work:
    """JAX Mosaic GPU's tcgen05.mma emits K96 where supported, then K64, inside each
    128-byte K tile. A full tile therefore takes 96+96+64 or four 64s."""
    extended = depth // 256 * 192 if wide else 0
    return Work(nvfp4_flops=2 * rows_columns * (depth - extended),
                nvfp4_k96_flops=2 * rows_columns * extended)


class UnitSeconds(NamedTuple):
    """`units`' seconds on each unit, in its order."""

    tensor: float
    cuda: float
    special: float
    on_chip: float
    device: float
    integer: float
    reductions: float
    issue: float
    unpriced: float


def units(work: Work, at: Rates) -> tuple[UnitSeconds, tuple[float, ...]]:
    """Price work in seconds on each unit and return the amounts with no known rate.
    Sum modes on the same tensor cores, including K64 and K96 on NVFP4. Shared and on-chip
    traffic share a unit, as do compulsory and L2 traffic. Atomics and TMA reductions both
    use the L2 reduction input. Every issuing instruction also pays for its issue slot."""
    grouped = {"tensor": ((work.flops, at.tensor), (work.tf32_flops, at.tf32), (work.fp8_flops, at.eight),
                          (work.nvfp4_flops, at.nvfp4), (work.nvfp4_k96_flops, at.nvfp4_k96)),
               "cuda": ((work.operations + work.conversions, at.cuda), (work.fused_multiply_adds, at.fused),
                        (work.integer_multiply_adds, at.multiply_adds)),
               "special": ((work.exponentials, at.special),),
               "on_chip": ((work.shared_bytes, at.shared), (work.kept_bytes, at.kept)),
               "device": ((work.device_bytes, at.device), (work.l2_bytes, at.l2)),
               "integer": ((work.integer_operations, at.integer),),
               # Element-wise and TMA reductions both reach L2's reduction input, each at its own rate; four
               # words a lane's requests at none, unmeasured (row 14289).
               "reductions": ((work.global_reductions, at.reductions),
                              (work.partial_reductions, at.partial_reductions),
                              (work.whole_reductions, at.whole_reductions),
                              (work.pair_reductions, at.pair_reductions), (work.quad_reductions, None),
                              (work.bulk_reductions, at.bulk_reductions)),
               "issue": ((issued(work), at.issue),),
               "unpriced": ((work.unpriced_operations, None),)}
    priced = UnitSeconds(**{name: sum((amount / per_second for amount, per_second in unit
                                       if amount and per_second is not None), 0.0)
                            for name, unit in grouped.items()})
    unpriced = tuple(amount if per_second is None else 0.0 for unit in grouped.values()
                     for amount, per_second in unit)
    return priced, unpriced



def repeated(work: Work, count: float) -> Work:
    """`work` repeated `count` times in a chain: its every unit's, its span and each of its paths'; its
    kernels its own (a loop's trips run in one), `emission`'s and `inline_work`'s alike."""
    values = {name: getattr(work, name) * count for name in SUMMED_UNITS if name != "kernels"}
    values.update(span=work.span * count, kernels=work.kernels,
                  device_reads=tuple(read * count for read in work.device_reads),
                  chains=tuple(chain.times(count) for chain in work.chains))
    return _work_of(values)


def most(works: Sequence[Work]) -> Work:
    """The most of each unit any of `works` holds, alternatives of which one runs (a conditional's branches,
    `emission`'s and `inline_work`'s; none, `Work()`): its span the longest, every path none of the others
    outlasts (as works side by side keep them), and its issue slots the most any one of them issues
    (`Work.issue_excess`), none issuing another's mix."""
    if not works:
        return Work()
    # Only the paths sum in parallel. Summing every field here would discard all those sums.
    values = {name: max(getattr(work, name) for work in works)
              for name in (*SUMMED_UNITS, "span") if name != "issue_excess"}
    values.update(issue_excess=0., device_reads=by_buffer(max, *(work.device_reads for work in works)),
                  chains=functools.reduce(_parallel, (work.chains for work in works)))
    excess = issued(_work_of(values)) - max(map(issued, works))
    return _work_of({**values, "issue_excess": max(0.0, excess)})


def latency_bound(work: Work, at: Rates, target: targets.GpuTarget, *, held: float) -> float:
    """`work`'s issue slots (`issued`) at the rate `at` takes them, when a multiprocessor's schedulers hold
    `held` warps issuing it: a warp issues once a `Multiprocessor.issue_interval` clocks, so a scheduler of
    fewer warps than that interval issues that share of its clocks (`issue_interval / warps` the issue
    slots' seconds over); 0 where the target states no interval or no warps are held."""
    multiprocessor = target.architecture.multiprocessor
    if (multiprocessor is None or multiprocessor.issue_interval is None or held <= 0
            or at.issue in (None, math.inf)):
        return 0.0
    interval = multiprocessor.issue_interval
    # Each scheduler issues one warp's instruction a clock, 32 threads' (`Multiprocessor.issue_per_clock`).
    schedulers = multiprocessor.issue_per_clock / 32
    return issued(work) / at.issue * max(1.0, interval / (held / schedulers))


def multiplied(field: str, flops: float) -> Work:
    """A product's `flops` in the unit its mode takes (`product_modes.product_mode`'s field): on the CUDA
    cores (`operations`, `Precision.HIGHEST`'s fp32), each multiply an operation and its add fused into it,
    an FFMA a pair (`Work.fused_multiply_adds`)."""
    if field != "operations":
        return dataclasses.replace(Work(), **{field: flops})
    return Work(operations=flops / 2, fused_multiply_adds=flops / 2)

def issued(work: Work) -> float:
    """The instructions `work`'s threads issue on a CUDA multiprocessor's units, each taking one of its
    schedulers' slots (`Multiprocessor.issue_per_clock`): its fp32 lanes' (`units`' CUDA cores'), its integer
    ALU's and FMA pipe's, its special-function units', its shuffles and its warps' control, tensor-core and
    global reduction instructions (`Work.control`), less
    what a most taken unit by unit counts beyond any one alternative's (`Work.issue_excess`); a copy's
    instructions, each a warp's work of a tile, none."""
    return (work.operations + work.conversions + work.integer_operations + work.integer_multiply_adds
            + work.exponentials + work.shuffles + work.control
            - work.issue_excess)

def spanned(work: Work, latency: float | None) -> tuple[float, float]:
    """`work`'s span at a dependent step's `latency` (`Work.span`), and its span at no latency stated
    (`GpuTarget.step_seconds` None), which no time prices (0 where one does)."""
    if not work.span:
        return 0.0, 0.0
    return (0.0, work.span) if latency is None else (work.span * latency, 0.0)


def step_latency(target: targets.GpuTarget, *, device: bool) -> float | None:
    """A dependent step's latency on a schedule's path: XLA's loop iteration (`GpuTarget.step_seconds`) for
    the whole device's; a template's in-kernel step, a tile's dependent reduction within a program
    (`GpuTarget.kernel_step_seconds`), for a tile walk's. None where the GPU's was not measured."""
    return target.step_seconds if device else target.kernel_step_seconds


def path(work: Work, target: targets.GpuTarget) -> float:
    """The seconds of `work`'s longest dependent path in a template's walk: its span at an in-kernel step's
    latency (`spanned`) or its longest chain at the part's latencies (`chained`), the larger; the one peak
    every price of a walk reads, the greedy (`walked`) and the algebra's exact extractor's
    (`dew.algebra.cost.Walk.spanned`) alike."""
    return max(spanned(work, step_latency(target, device=False))[0], chained(work, target))


def chained(work: Work, target: targets.GpuTarget) -> float:
    """The longest of `work`'s paths (`Work.chains`) at `target`'s part's latencies: a path's events waited
    one after another, C, its copies waited whole among them (none fewer than none: a walk's end trips
    counted in place of steady ones subtract a steady trip's, `_Counting`'s corrections, as a ring's copies'
    max does), and its ring's copies, L, waited past what its ring hides, max(C, (L + C) / stages), and its
    seconds already priced after them; an event the part measured no latency of priced by none
    (`GpuTarget.product_latency`, `barrier_seconds`, `copy_latency`, `kernel_step_seconds`)."""
    step = target.kernel_step_seconds or 0.0
    fixed, per_column = target.product_latency or (0.0, 0.0)
    mma_fixed, mma_per_column = target.mma_latency or (0.0, 0.0)
    fence, per_fenced = target.fence_latency or (0.0, 0.0)
    stored, per_stored = target.store_latency or (0.0, 0.0)
    reduced, per_reduced = target.store_reduce_latency or (0.0, 0.0)
    barrier = target.barrier_seconds or 0.0
    copied, per_byte = target.copy_latency or (0.0, 0.0)

    def seconds(chain: Chain) -> float:
        waited = (chain.span * step + chain.products * fixed + chain.columns * per_column
                  + chain.mma_products * mma_fixed + chain.mma_columns * mma_per_column
                  + chain.fences * fence + chain.fence_bytes * per_fenced
                  + chain.stores * stored + chain.store_bytes * per_stored
                  + chain.reduced_stores * reduced + chain.reduced_store_bytes * per_reduced
                  + chain.barriers * barrier + chain.exposed
                  + max(0.0, chain.whole_copies * copied + chain.whole_copy_bytes * per_byte))
        # Seconds already priced (`Chain.seconds`: launches one after another, each at its own rings) wait
        # beside the ring's overlap, none of them hidden by it.
        return (max(waited, (chain.copies * copied + chain.copy_bytes * per_byte + waited) / chain.stages)
                + chain.seconds)

    return max(map(seconds, work.chains), default=0.0)


def waited_whole(work: Work, target: targets.GpuTarget) -> float:
    """The seconds the longest of `work`'s paths waits on copies no slot of a ring hides
    (`Chain.whole_copies`, their bytes) at the part's latencies (`GpuTarget.copy_latency`), and past the work
    they ran under (`Chain.exposed`); 0 where the part measured none."""
    copied, per_byte = target.copy_latency or (0.0, 0.0)
    return max((chain.whole_copies * copied + chain.whole_copy_bytes * per_byte + chain.exposed
                for chain in work.chains), default=0.0)


@functools.cache
def core_rates(target: targets.GpuTarget) -> Rates:
    """One program's rates on `target` (`rates` but the device's): a GPU multiprocessor's, its device memory
    the launch's whole to price (`seconds`), none of a program's own; a TPU core's with its HBM copies at its
    share of the device's bandwidth, which its DMA engines copy at for its program alone."""
    at = rates(target, device=False)
    if not targets.tpu(target) or (whole := rates(target, device=True).device) is None:
        return at
    return at._replace(device=whole / (target.multiprocessors or 1))


def core_computed(work: Work, target: targets.GpuTarget) -> float:
    """A TPU core's seconds computing `work`: its MXU's or its vector and transcendental units' together
    (`grouped`), at its rates (`core_rates`), the longer."""
    ran = grouped(units(work, core_rates(target))[0], target)
    return max(ran.tensor, ran.cuda)


def copy_exposed(copied: float, ran: float, target: targets.GpuTarget) -> float:
    """The seconds a TPU core's program waits on a copy of `copied` bytes past the `ran` seconds it computed
    beside it since its start (`core_computed`): the copy's time at its core's HBM rate (`core_rates`) less
    those, none less than none. A copy waited at once (a walk's first block, a load or a store its next
    statement reads) waits its whole time; one a step ahead, what of it outlasts the step."""
    rate = core_rates(target).device
    return max(0.0, copied / rate - ran) if rate else 0.0


def grouped(on_units: UnitSeconds, target: targets.GpuTarget) -> UnitSeconds:
    """`on_units` as the units that issue apart take them (`overlapped`, an algebra walk's pieces): each its
    own on a GPU but its L2's where its slices take a launch's device traffic and its reductions into L2 (each
    a sector's read-modify-write there) one after the other (`Architecture.l2_shares_reductions`), stated as
    device memory's: every multiprocessor
    of an H100 loading fresh tiles from HBM beside reducing into tiles L2 holds by TMA took 4.47 us a step,
    2.64 and 2.76 apart, near their sum; priced as the longer, a gated delta query/key gradient's walk adding
    0.40 GB into L2 beside 0.42 GB of device traffic priced at half the 279 us it ran. A program's own units
    hold no device traffic (`rates`' `device`), its reductions their own. On a TPU core its vector and
    transcendental units' together (one VLIW sequencer issuing both), stated as the vector unit's."""
    if not targets.tpu(target):
        shared = target.architecture.l2_shares_reductions
        return on_units._replace(device=on_units.device + on_units.reductions) if shared else on_units
    return on_units._replace(cuda=on_units.cuda + on_units.special, special=0.0)


def overlapped(on_units: UnitSeconds, target: targets.GpuTarget, waited: float = 0.0) -> float:
    """A program's seconds over its units (`units`, at one multiprocessor's rates, a TPU core's or the
    device's): the longest unit's on a GPU, whose units issue apart; on a TPU core the longest of its groups
    (`grouped`: its MXU's, its vector and transcendental units' together, the MXU's pushes beneath them, its
    HBM copies', which its DMA engines run beside its compute), past the copies' seconds it waits on with
    nothing beside them (`waited`, `copy_exposed`), which add."""
    issued = grouped(on_units, target)
    if not targets.tpu(target):
        return max(issued)
    return max(issued._replace(device=max(0.0, issued.device - waited))) + waited


def walked(work: Work, target: targets.GpuTarget) -> float:
    """The seconds a program of a template's tile walk spends on `work` by the work-span model: its units'
    work overlapped, each at its rate on one multiprocessor (`units`, `overlapped`), or its span at an
    in-kernel step's latency where longer (`spanned`); its device bytes the launch's, which a form of its
    algebra does not change; or its longest dependent path where longer (`path`)."""
    return max(overlapped(units(work, rates(target, device=False))[0], target), path(work, target))


def seconds(work: Work, target: targets.GpuTarget) -> float:
    """The seconds a step of launches one after another spends on `work` on `target` by the work-span model:
    its units' work overlapped at the whole device's rates (`units`), or its span at an in-kernel step's
    latency where longer (`spanned`), and each of its kernels' launch (`GpuTarget.launch_seconds`, none
    where unmeasured): a server's price of a step (`attention_decode.priced_step`), where `walked` is one
    program's."""
    launch = target.launch_seconds or 0.0
    worked = max(overlapped(units(work, rates(target, device=True))[0], target), path(work, target))
    return worked + work.kernels * launch


def wave(multiprocessors: int | None, resident: int) -> int:
    """The programs one wave of a launch runs at once: `resident` on each of `multiprocessors`, one where no
    fact states them (a target's, `GpuTarget.multiprocessors`)."""
    return (multiprocessors or 1) * max(resident, 1)


def spread[Count: (int, "np.ndarray")](programs: Count, over: int) -> Count:
    """How many of `programs` the busiest of `over` runs, as a launch's blocks go to its multiprocessors in
    turn (or its waves, `over` a wave's programs: how many waves it runs); each of an array of counts so."""
    return -(-programs // over)


def waved_spans(blocks: int, programs: int, wave: int, fewest: int = 1) -> int:
    """The spans a walk of `blocks` blocks is split into, `programs` programs walking each span (a launch's
    rows by its other axes), whose launch finishes soonest as its waves run: the count `s` in `[fewest,
    blocks]` (`fewest` the spans that leave each within what its program holds) least in
    `spread(programs * s, wave)` waves of `ceil(blocks / s)` blocks each, the fewest programs among those.
    The fewest programs that fill a wave once, rounded up, left a tail wave running each span's walk
    again: a row of Qwen3.5-9B's 12,288 tokens took a B300's short conv backward ten spans of 32 programs
    for its 296-program wave, a wave and 24 programs over (row 15422); sixty-four, seven waves of three
    blocks a span, walk it within a few percent of the least any split takes."""
    return min(range(fewest, blocks + 1), key=lambda count: (spread(programs * count, wave)
                                                              * -(-blocks // count), count))


def sharing(programs: int, resident: int, target: targets.GpuTarget) -> int:
    """The programs of a launch of `programs`, `resident` a multiprocessor at most, each multiprocessor of
    `target` runs at once: no more than its programs spread over the multiprocessors where it knows them
    (`spread`); `resident` where it knows none."""
    if target.multiprocessors is None:
        return resident
    return min(resident, spread(programs, target.multiprocessors))


def busiest_programs(programs: int, wave: int, multiprocessors: int) -> int:
    """The programs the busiest of `multiprocessors` runs over a launch of `programs`, `wave` of them at once:
    each wave's share of a full wave (`spread` of `min(n, wave)`), the last priced at a full wave's sharing.
    Priced at `ceil(n / SMs)` instead, four sm80 kernel gradients' split counts halved and ran measured
    slower (row 10865), where this one's ran as priced."""
    count = max(programs, 1)
    return spread(count, wave) * spread(min(count, wave), multiprocessors)


def streamed(per_program_bytes: float, busiest: int, bandwidth: float, multiprocessors: int) -> float:
    """The seconds the busiest multiprocessor streams its `busiest` programs' `per_program_bytes` each from
    device memory at its share of `bandwidth`, its programs' shares in turn: a launch of fewer programs
    than multiprocessors streams each at its multiprocessor's share, not the device's whole rate."""
    return busiest * per_program_bytes * multiprocessors / bandwidth


@dataclasses.dataclass(frozen=True)
class Serial:
    """A serial launch's chain (`launch_seconds`): its issued instructions wait on its products and its
    products on them, a step at a time, in each of its `consumers` warpgroups; `ahead`, the share of its
    tensor seconds a consumer issues a step ahead of the issue work that waits on them (an attention walk's
    logits product, issued before the softmax of the tile before it, `Tiles.ahead`), none where it issues
    none ahead."""

    consumers: int = 1
    ahead: float = 0.0

    def hidden(self, tensor: float, issue: float) -> float:
        """The seconds of its chain the launch hides: the products it issues ahead, past its issue work, run
        under another consumer's issue where a third or more keeps the tensor pipe fed while two issue
        (`(consumers - 2) / (consumers - 1)` of them); with two, the other's products already keep it busy
        and nothing more hides (an H100's d64 forward: two consumers ahead or not alike, three ahead 0.83 of
        three not, ATTN-h100-c3-cal)."""
        if self.consumers < 3:
            return 0.0
        return min(tensor * self.ahead, issue) * (self.consumers - 2) / (self.consumers - 1)


def launch_seconds(work: Work, programs: int, target: targets.GpuTarget, *,
                   resident: int = 1, warps: float = 0.0, serial: Serial | None = None) -> float:
    """One kernel launch's seconds on `target` for `programs` programs at `resident` programs per
    multiprocessor, each issuing over `warps` warps (`emission.warps_of`; 0 where unknown): the longer of
    the busiest multiprocessor's throughput work (`ceil(n / SMs)` programs sharing one multiprocessor's
    units), its overlapped latency waves (`ceil(n / wave)` waves of `path`), plus launch latency, against
    the whole launch's device bound (`seconds`). Co-resident programs share one multiprocessor's throughput
    units rather than multiplying its peak by `resident`, while overlapping their dependent paths (rows
    6216, 10809, 10810). Its issue slots take a warp's issue interval (`Multiprocessor.issue_interval`) over
    the warps each scheduler holds, where fewer warps than that interval leave it idle between a warp's
    instructions (`latency_bound`: rows 5274, 4123): a program's own warps and each other resident program's
    at the share its programs' warps hide each other's intervals by (`Multiprocessor.resident_issue_share`).
    A `serial` launch's issued instructions wait on its products and its products on them, a step at a time,
    so its tensor cores' seconds and its issue slots' add, less what its consumers hide (`Serial.hidden`),
    where another launch's take the longer: a GH200
    ran the attention forward at B2 S8192 32/8 d128 causal at 1.930 ms on 64 x 128 tiles of two consumers,
    2.143 on 64 x 64 of two and 2.311 on 64 x 64 of three (M-NA-41d), the order its longer-of price
    inverted (NA41). On a die whose serial programs' turns are measured (`Clocked.copy`, an A100's), programs
    of it held together on a multiprocessor overlap each other's turns, each wave at the programs it holds
    (`resident_wave`): one alone adds its two and the copies it waits whole (`waited_whole`), two or more
    share each unit and compute through each other's waits; elsewhere each program its two added, as before
    (unmeasured: a Hopper's WGMMA forward at two resident programs kept at its sum). A program issuing from
    no more warps than its multiprocessor's schedulers (`warps`, a recurrence's one warpgroup) has no warp of
    its own to issue while its dependent path waits: each wave at least its own issue, at its own warps'
    interval, and then its path, which only another program beside it issues through: an H100's gated delta
    solve on warpgroup MMAs, 264 programs two to a multiprocessor, ran 241 us, priced at 157, the longer of
    its issue and its path, where on mma.sync, 6,144 programs of all but no path, it ran 158 us, priced at
    193, so the slower issuer was taken (REC-states-ab3-h100). A program of more warps hides its path behind
    theirs (`path`'s waves). Its busiest multiprocessor streams its programs' device bytes at its share of
    the device's rate (`_streamed_busiest`), which a launch its multiprocessors take unevenly waits on past
    the device's whole rate."""
    count = max(programs, 1)
    shared = {unit: getattr(work, unit) / count for unit in (*ISSUED_UNITS, "device_bytes")}
    per_program = dataclasses.replace(work, **shared, kernels=0)
    per_sm = spread(count, target.multiprocessors or 1)
    waves = spread(count, wave(target.multiprocessors, resident))
    at = core_rates(target)
    on_units = units(per_program, at)[0]
    turns = serial is not None and target.clocks.copy is not None
    exposed = waited_whole(per_program, target) if turns else 0.0
    # A TPU core's copies its program waits on with nothing beside them (`Chain.exposed`, `copy_exposed`).
    taken = overlapped(on_units, target, waited_whole(per_program, target) if targets.tpu(target) else 0.0)
    chain = (0.0 if serial is None
             else on_units.tensor + on_units.issue - serial.hidden(on_units.tensor, on_units.issue))
    throughput = max(taken, chain)

    multiprocessor = target.architecture.multiprocessor
    share = 1.0 if multiprocessor is None else multiprocessor.resident_issue_share
    walked = path(per_program, target)
    # Its own issue, at its own warps' interval, and its path one after the other where each scheduler holds
    # at most one of its warps.
    lone = (max(throughput, latency_bound(per_program, at, target, held=warps)) + walked
            if multiprocessor is not None and 0 < warps <= multiprocessor.issue_per_clock / 32 else 0.0)

    def resident_wave(held: int) -> float:
        # `held` programs at once on a multiprocessor: their units shared, their warps hiding each other's
        # issue intervals at their share (each program past the first counted at it: past two, a linear
        # approximation, unmeasured). A serial launch's programs each wait out their own
        # products and their issue in turn, while another's take the units it leaves: held together, each
        # unit's whole share, never less than one program's tensor and issue seconds one after another; a
        # program alone waits out the copies no slot ahead hides too, which another beside it computes
        # through (M-NA-154 on an A100, d256: its dQ launch at two resident programs and one stage 25.5 ms,
        # at one program and two stages 30.8; its dK/dV at one program, one stage 50.9, two 40.1).
        bound = latency_bound(per_program, at, target, held=(1 + share * (held - 1)) * warps)
        if not turns:
            return max(held * max(throughput, bound), lone)
        alone = chain + (exposed if held == 1 else 0.0)
        return max(held * max(taken, bound), alone)

    # Its full waves at the residency it holds, then its last at the programs left (the review of
    # lane/toolkit 61dd3c7d2: three programs at two resident are a wave of two and one of one).
    full, left = divmod(per_sm, max(1, min(resident, per_sm)))
    busiest = full * resident_wave(min(resident, per_sm)) + (resident_wave(left) if left else 0.0)
    wave_seconds = max(busiest, waves * walked, _streamed_busiest(per_program, count, resident, target))
    return max(wave_seconds + (target.launch_seconds or 0.0), seconds(work, target))


def _streamed_busiest(per_program: Work, programs: int, resident: int, target: targets.GpuTarget) -> float:
    """The seconds a GPU launch's busiest multiprocessor streams its programs' device bytes at its share of
    the device's rate (`streamed`, `busiest_programs`): a launch of programs its multiprocessors take
    unevenly waits on its busiest's, past the whole launch's bytes at the device's rate (a B200's decode step
    at 192 programs, two on some of its 148, ran 200 us, at 256 164, priced alike at the device bound); 0
    where the target states no multiprocessors or device rate, or is a TPU's, whose cores' copies its
    programs' price holds (`overlapped`)."""
    multiprocessors, bandwidth = target.multiprocessors, rates(target, device=True).device
    if targets.tpu(target) or not multiprocessors or not bandwidth:
        return 0.0
    busiest = busiest_programs(programs, wave(multiprocessors, resident), multiprocessors)
    return streamed(per_program.device_bytes, busiest, bandwidth, multiprocessors)
