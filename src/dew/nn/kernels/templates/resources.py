"""The templates' Mosaic GPU resources, one owner for every template (attention, GEMM, recurrence): what a
program asks of a multiprocessor and what a family's registers and shared memory hold. A program's shared
memory, from its allocations by lifetime (`Scope`, `shared_bytes`, `allocated`); a consumer's registers over
its live set (`live_registers`, `tile_registers`) and the budgets its roles run at (`raised_registers`,
`producer_floor`); the capacity those give a derivation (`held_area`, `held_rows`, `program_shared`); and
the derivation's shared steps (`deepest`, `band`). Compiled kernels' own reports are the authority over these
estimates (`report`)."""

import dataclasses
import functools
import math
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple, Protocol, Self

import jax
import jax.numpy as jnp
from jax._src import core as jax_core
from jax._src.pallas import mpmd
from jax._src.pallas.mosaic_gpu import core as plgpu_core, lowering as plgpu_lowering
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.mosaic.gpu import utils as mgpu_utils
from jax.experimental.pallas import mosaic_gpu as plgpu, triton as pltriton

from dew._rime.facts import Multiprocessor, itemsize_bits, stored_bytes
from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import copies
from dew.nn.kernels.templates.axes import whole

if TYPE_CHECKING:
    from dew.nn.kernels.targets import GpuTarget
    from dew.nn.kernels.templates import emission
    from dew.nn.kernels.templates.mosaic import Family


CONTROL_REGISTERS = 16
"""The registers a consumer thread keeps for its walk's control (indices, barrier phases, addresses) beside
its accumulators where no step's operand descriptors are live: in an epilogue, or between a step's scoped
products. The relocatable compile's needs at sm90 (ptxas's least spill-free cap): a plain mainloop the
accumulator and 32 (its step's descriptors too), exact sums two accumulators and 16, an epilogue with a column
vector the accumulator, the vector and 16."""

def facts() -> Multiprocessor:
    """The resources of the multiprocessor the launches derive for (`multiprocessor.Multiprocessor`): the
    context's target's, an assumed one's or the device's, which every function here reads."""
    return generation.gpu_target().multiprocessor


def producer_floor() -> int:
    """The registers a thread of a cooperative block's producer warpgroup lowers to (`set_max_registers`):
    setmaxnreg's least (`Multiprocessor.register_raises`, 24), beside two consumers' raise 240 (FlashAttention
    3's). A producer's rule is the least of setmaxnreg's steps that holds its issue loop's live set, which the
    assembler alone knows: what a jaxpr holds live is alike where ptxas's need is not (the B200's natural d256
    forward's producer holds the same live words at 4,096 and 12,288 tokens and spills at the first alone,
    row 6010). So a launch's producer starts at the least and its derivation raises it where a compile found
    it spilling there (`Producers`)."""
    return facts().raises().lowest


@dataclasses.dataclass(frozen=True)
class ByLaunch:
    """A config's caps on some of its launches, by launch (a kernel's name, `assembled.Binary.kernel`), where
    a compile found one spilling: every other launch's its derivation's own. A dimension of the config its
    launches derive, refused and stepped as a compile or its certification refuses a spilling config."""

    caps: tuple[tuple[str, int], ...] = ()

    def of(self, launch: str) -> int | None:
        """`launch`'s cap, None where its derivation alone decides."""
        return dict(self.caps).get(launch)

    def only(self, launches: Collection[str]) -> Self:
        """The caps of `launches` alone, what they read of these."""
        return type(self)(tuple((name, cap) for name, cap in self.caps if name in launches))

    def without(self, launches: Collection[str]) -> Self:
        """These but `launches`', each its derivation's own again."""
        return type(self)(tuple((name, cap) for name, cap in self.caps if name not in launches))

    def held(self, stepped: Mapping[str, int]) -> Self:
        """These with each of `stepped`'s launches at its cap there."""
        return type(self)(tuple(sorted({**dict(self.caps), **stepped}.items())))


@dataclasses.dataclass(frozen=True)
class Producers(ByLaunch):
    """The registers a config's launches lower their producers to (`ByLaunch`), where a compile found one
    spilling at the least (its derivation's raise, the recurrence's `Mosaic._raised`): every other launch's
    at the least (`producer_floor`), so the assembler derives a producer's registers, a rung at a time (the
    B200's natural d256 forward over 4,096 tokens and sm100's recurrence states, scan and reverse launches
    each spilled at the least, rows 6010 and 5357)."""

    def stepped(self, tops: Mapping[str, int], stated: Mapping[str, int] | None = None) -> "Producers | None":
        """These, with each of `tops`' launches' producers at the next rung of its ladder: from the least, its
        `stated` cap where given (where its consumers' statement leaves the producer more than the least,
        `stated_producer`), then its top (its
        program's entry share, where every role holds the same and no register moves: past it the roles'
        setmaxnreg moves invert, the producer's drop a rise, and the assembler rejects the kernel), then down
        a setmaxnreg step at a time past the stated cap, asked already, to a step above the least; None where
        one is a step above the least already, or its top is not above it."""
        steps, rungs = facts().raises(), {}
        for launch, top in tops.items():
            cap, start, first = self.of(launch), steps.below(top), (stated or {}).get(launch)
            if cap is None:
                lower = start if first is None else first
            else:
                lower = start if cap == first != start else cap - steps.step
                if lower == first != start:
                    lower -= steps.step
            if lower <= steps.lowest:
                return None
            rungs[launch] = lower
        return self.held(rungs)


@dataclasses.dataclass(frozen=True)
class Residents(ByLaunch):
    """The programs a multiprocessor holds of a config's launches at most (`ByLaunch`), where a compile found
    one spilling with its producer's ladder run out (its derivation's step, the recurrence's
    `Mosaic._fewer`): every other launch's as many as its registers and shared memory hold (`plan`). A program
    fewer gives every role of the launch a larger share, where the assembler may hold what it spilled at more,
    which no model of a launch's live values states (Mamba-2's query/key walk, row 6718: its consumers spilled
    two table reads at three programs at every rung of its producer's ladder, its live values well under
    their share, and held them at two programs)."""

    def fewer(self, planned: Mapping[str, int]) -> "Residents | None":
        """These, with each of `planned`'s launches held to a program fewer than the programs it plans now;
        None where one plans one already."""
        if any(programs <= 1 for programs in planned.values()):
            return None
        return self.held({launch: programs - 1 for launch, programs in planned.items()})


THREADS = mgpu_utils.WARPGROUP_SIZE
"""The threads of a role: a warpgroup's, each family's compute and producer roles alike."""

COPIED_REGISTERS = 32
"""The registers a thread holds for one copy of an output's rows out through registers (no TMA store before
Hopper: `templates.swizzling.copied`), which bounds its rows (`copied_rows`): a whole 128 x 128 fp32
tile's 128 beside the next tile's accumulator spilled on sm86 and sm89 at some shapes and held at others."""


def copied_rows(columns: int, dtype) -> int:
    """The most rows of `columns` columns of `dtype` one copy through registers moves (`COPIED_REGISTERS` a
    thread of a role's): a power of two, at least one."""
    rows = COPIED_REGISTERS * 4 * THREADS // (columns * jnp.dtype(dtype).itemsize)
    return 1 << max(0, rows.bit_length() - 1)


SMEM_ALIGNMENT = plgpu_core.SMEM_ALIGNMENT
"""The bytes each shared-memory allocation of a Mosaic GPU kernel starts at a multiple of (its lowering's
`SMEM_ALIGNMENT`)."""


BARRIER_BYTES = mgpu_utils.MBARRIER_BYTES
"""A barrier's shared memory."""

TMEM_ADDRESS_BYTES = 4
"""The shared memory a tensor memory allocation keeps its address in (Mosaic GPU's `tcgen05.alloc` writes the
column it allocated to a 32-bit word there), unaligned as a barrier is."""


def allocated(*sizes: int) -> int:
    """The shared memory allocations of `sizes` bytes take, each rounded up to `SMEM_ALIGNMENT`."""
    return sum(whole(size, SMEM_ALIGNMENT) for size in sizes)


def _register_words(tiles) -> float:
    return sum(rows * columns * itemsize_bits(dtype) / 32 for rows, columns, dtype in tiles)


def largest_live_set(*phases):
    """The largest of disjoint register live sets, by their 32-bit words."""
    return max(phases, key=_register_words)


def peak_registers(carried: float, *phases: float, overhead: int) -> int:
    """Distribute the warpgroup's 32-bit words over its threads, rounding the live
    total once. Each thread also holds its own scalar and control registers."""
    return overhead + math.ceil((carried + max(phases, default=0.0)) / THREADS)


def live_registers(family: "Family", carried, *phases, addressed=()) -> int:
    """The registers a consumer thread of `family` holds over a live set: the tiles it carries across its
    walk (`carried`, each `(rows, columns, dtype)`: its accumulators, a running statistic) and the largest
    of its `phases`' tiles held at once (a step's operand fragments, a rewrite's operands), each tile's
    32-bit words spread over a role's threads, and what it holds beside them: its scalars and its
    addresses into the shared tiles it reads and writes itself (`addressed`, each `(shape, dtype)`:
    `Family.scalar_registers`) and the issuer's product state (`Family.product_control`).
    The one register estimate every Mosaic template's launches state (`base.Template.registers`), which
    a legal config holds within a thread's budget (`base.Template.legal`)."""
    return peak_registers(_register_words(carried), *map(_register_words, phases),
                          overhead=family.scalar_registers(addressed) + family.product_control)


class Stored(Protocol):
    """A launch's operand as it holds it (a recurrence `mainloop.Operand`'s): the dtype it stores and the
    16-bit parts an fp32 value takes."""

    @property
    def stored(self) -> jnp.dtype: ...

    @property
    def parts(self) -> int: ...


class OperandRead(NamedTuple):
    """How a product reads one operand: its `dtype` (its issuer's, `Family.for_dtype`), the 16-bit `parts`
    an fp32 value is split into (none where it is already held), its stage's `swizzle` (bytes; the
    family's default where None), whether it stays live across products (`retained`: its whole loaded
    granule) or is staged for this product from registers (`staged`: dead before the product reloads its
    fragments), and, a right operand's, whether its storage is transposed and whether this product alone
    reads it (`alone`: no later product reads its fragments, `product_phases`' single readers)."""

    dtype: jnp.dtype
    parts: int = 1
    swizzle: int | None = None
    retained: bool = False
    staged: bool = False
    transposed: bool = False
    alone: bool = False

    @classmethod
    def of(cls, operand: Stored, **read) -> "OperandRead":
        """A launch's operand (`Stored`) read so: its stored dtype and its parts, and `read`'s facts."""
        return cls(operand.stored, operand.parts, **read)


def operand_fragments(family: "Family", rows: int, depth: int, columns: int, lhs: OperandRead,
                      rhs: OperandRead) -> list:
    """The register live set of a product `[rows, depth] @ [depth, columns]`'s operands, each read as `lhs`
    and `rhs` state: their issuer at the operand's dtype, the slices consumed and loaded ahead within a
    stage's granule (`Family.operand_live_depth`), the right one's columns its loads feed at once where it
    loads an instruction's depth for this product alone (`Issuer.fed_columns`), each operand's replicating
    warps and parts. An operand retained across products keeps its whole loaded granule. A value staged for
    its product dies before the product reloads its fragments: those are separate phases, whose larger set
    is returned. Where products read shared memory, only that staging phase holds registers."""
    staged = ([(rows, depth, lhs.dtype)] * lhs.parts if lhs.staged else [])
    staged += ([(depth, columns, rhs.dtype)] * rhs.parts if rhs.staged else [])
    if not family.operands_in_registers:
        return staged
    left_issuer, right_issuer = family.for_dtype(lhs.dtype), family.for_dtype(rhs.dtype)
    left_depth = left_issuer.operand_live_depth(
        depth, left_issuer.lhs_fragment_depth(depth, swizzle=lhs.swizzle), retained=lhs.retained)
    right_loaded = right_issuer.rhs_fragment_depth(depth, transposed=rhs.transposed, swizzle=rhs.swizzle)
    right_depth = right_issuer.operand_live_depth(depth, right_loaded, retained=rhs.retained,
                                                  transposed=rhs.transposed)
    # A right operand loaded an instruction's depth at a time that this product alone reads (`alone`) feeds
    # its instructions a few columns at once (`Issuer.fed_columns`); one another product reads, or loaded
    # deeper than an instruction (a granule the next instructions read too), is live over every column
    # (a 64 x 192 forward's keys at the widest swizzle held over half of its registers).
    fed = (right_issuer.fed_columns(rows, columns)
           if rhs.alone and not rhs.retained and right_loaded <= right_issuer.fragment_depth(depth)
           else columns)
    fragments = ([(rows * family.lhs_copies, left_depth, lhs.dtype)] * lhs.parts
                 + [(right_depth, fed * family.rhs_copies, rhs.dtype)] * rhs.parts)
    # A value staged into shared memory dies before its product loads the fragments back.
    return largest_live_set(staged, fragments) if staged else fragments


class Product(NamedTuple):
    """One product a launch issues (`product_phases`): `[rows, depth] @ [depth, columns]`, the register
    tiles live `beside` it, whether its left value is already `held` in registers (no fragments of its
    own), whether its right operand's storage is `transposed`, the right operand's `source`: products
    naming one source read one staged value, live from its first reader through its last; and whether a
    step issues this product alone against its right operand (`alone`: one left operand, no parts of it each
    issued against the same fragments, as an fp32 call's weights' parts, fp16's dropped weights' two and a
    scaled walk's small weights are), whose loads then feed its instructions a few columns at once
    (`OperandRead.alone`)."""

    rows: int
    depth: int
    columns: int
    beside: Sequence[tuple] = ()
    held: bool = False
    transposed: bool = False
    source: Hashable | None = None
    alone: bool = False


def product_phases(family: "Family", dtype, *products: Product, lhs_swizzle: int | None = None,
                   rhs_swizzle: int | None = None) -> list:
    """`products`' operand live sets beside their register tiles, a phase each. A right operand several
    products read (one `Product.source`) is retained from its first reader through its last, including
    intervening products, at the largest of its readers' register forms."""
    if not family.operands_in_registers:
        return []
    sources = [product.source for product in products]
    retained = {}
    for source in dict.fromkeys(source for source in sources
                                if source is not None and sources.count(source) > 1):
        readers = [i for i, own in enumerate(sources) if own == source]
        forms = [operand_fragments(family, products[i].rows, products[i].depth, products[i].columns,
                                   OperandRead(dtype, parts=0),
                                   OperandRead(dtype, swizzle=rhs_swizzle, retained=True,
                                               transposed=products[i].transposed))
                 for i in readers]
        retained[source] = (readers[0], readers[-1], largest_live_set(*forms))
    phases = []
    for i, product in enumerate(products):
        left = OperandRead(dtype, parts=0 if product.held else 1, swizzle=lhs_swizzle)
        alone = product.alone and product.source not in retained
        right = OperandRead(dtype, parts=0 if product.source in retained else 1, swizzle=rhs_swizzle,
                            transposed=product.transposed, alone=alone)
        fragments = operand_fragments(family, product.rows, product.depth, product.columns, left, right)
        live = [tile for first, last, tiles in retained.values() if first <= i <= last for tile in tiles]
        phases.append([*product.beside, *fragments, *live])
    return phases


def tile_registers(family: "Family", consumers: int, block: tuple[int, int, int], dtype, *,
                   accumulator_columns: int | None = None, stored=(), rhs_transposed: bool = False,
                   lhs_retained: bool = False) -> int:
    """The registers a consumer thread holds at a `(rows, columns, depth)` GEMM tile of `consumers` roles
    of `family` (`live_registers`): its share of the fp32 accumulator carried, and a step's operand
    fragments where its products read registers (`Family.operands_in_registers`; the right operand's in
    each of its replicating warps: `lhs_copies`, `rhs_copies`), the right one's a sub-step deep where
    it loads it so (`Family.rhs_fragment_depth`), or held whole when its transposed storage requires it.
    Where the family copies its outputs out through its registers (`Family.stores_through_registers`),
    its epilogue holds one copy's rows (`copied_rows`) in the widest `stored` dtype beside the accumulator.
    `accumulator_columns`, where given, the columns of a tensor-memory accumulator its consumer reads out at
    once (a hook's narrowed read-out, `hooks.read_out`), in place of the issuer's native chunk."""
    rows, columns, depth = block
    share = rows // consumers
    fragments = operand_fragments(family, share, depth, columns, OperandRead(dtype, retained=lhs_retained),
                                  OperandRead(dtype, transposed=rhs_transposed))
    # The accumulator's columns its consumer holds at once: all of them, or an epilogue's chunk of one held
    # in tensor memory (`Issuer.chunk_columns`, or the narrower read-out its caller states).
    held = family.chunk_columns(columns) if accumulator_columns is None else accumulator_columns
    accumulator = (share, held, jnp.float32)
    walk = live_registers(family, [accumulator], fragments)
    if not (family.stores_through_registers and stored):
        return walk
    widest = max(stored, key=itemsize_bits)
    copied = (min(share, copied_rows(columns, widest)), columns, widest)
    return max(walk, live_registers(family, [accumulator, copied]))


def program_shared(block: int, programs: int) -> int:
    """The shared memory each of `programs` programs a multiprocessor runs at once may stage, on a GPU whose
    block holds `block` bytes: the multiprocessor's (the block's and one reservation,
    `Multiprocessor.reserved_shared`) split between them, less each one's own reservation; one program's
    the whole block (a TPU core's, whose scoped VMEM no reservation shares)."""
    if programs == 1:
        return block
    reserved = facts().reserved_shared
    return (block + reserved) // programs - reserved


@functools.lru_cache(maxsize=256)
def _tensor_columns(groups) -> int:
    """Mosaic's physical columns. Union members alias but each group's allocations are aligned apart."""
    from jax._src.pallas.mosaic_gpu import lowering

    if len(groups) == 1 and len(groups[0]) == 1:
        size = lowering._tmem_cols_for_ref(groups[0][0].get_ref_aval())
        return plgpu_core.align_to(size, plgpu_core.TMEM_COL_ALIGNMENT)
    union = plgpu.RefUnion(*groups)
    return lowering._tmem_ref_union_layout(union.get_ref_aval())[0]


def tensor_memory_columns(allocations) -> int:
    """Physical tensor memory for a scope, keyed by the refs in each allocation group in order."""
    def groups(ref):
        if isinstance(ref, plgpu.RefUnion):
            return tuple(tuple(jax.tree.leaves(group)) for group in ref.refs)
        return ((ref,),)

    return sum(_tensor_columns(groups(ref)) for ref in jax.tree.leaves(allocations))


def tensor_memory_allocated(columns: int) -> int:
    """The tensor memory a kernel allocates for `columns` of its scopes' (`tensor_memory_columns`, at most a
    multiprocessor's): tcgen05.alloc's power of two, 32 at least (Mosaic GPU's `tmem_alloc_exact_ncols`),
    which bounds the programs a multiprocessor holds of it (`register_model`'s `tmem`); none for none."""
    from jax.experimental.mosaic.gpu import tcgen05

    return tcgen05.tmem_alloc_exact_ncols(columns, exact=False) if columns else 0


def halved_blocks(width: int, unit: int) -> list[int]:
    """The blocks of `width` columns a launch may walk apart, narrowest last: `width` halved while a block
    divides it and stays whole `unit`s (a forward's value columns, `Tiles.columns`)."""
    return [width >> halved for halved in range(1, width.bit_length())
            if width % (1 << halved) == 0 and (width >> halved) % unit == 0]


def shared_programs(most: int, shared: int, block: int) -> int:
    """The most programs, of `most`, a multiprocessor holds at once whose each stages `shared` bytes on a GPU
    whose block holds `block` (`program_shared`'s reservations): 0 where none fits."""
    if shared > block or most <= 0:
        return 0
    if not shared or most == 1:
        return most
    reserved = facts().reserved_shared
    return min(most, (block + reserved) // (shared + reserved))


def held_area(family: "Family", consumers: int) -> int:
    """The fp32 accumulator elements `consumers` consumers of `family` hold beside what they hold besides
    (`Family.scalar_registers`): a derived tile's rows times columns at most (`held_rows` at any columns); a
    family's own where its values live in a core's scratch memory (`Issuer.held_area`: a TPU's VMEM,
    tcgen05's tensor memory)."""
    area = family.held_area(consumers)
    if area is not None:
        return area
    return (family.registers(consumers) - family.scalar_registers()) * THREADS * consumers


def held_rows(family: "Family", consumers: int, columns: int) -> int:
    """The most rows, in whole roles of `consumers` consumers of `family` (`Family.role_rows` each), whose
    fp32 accumulator of `columns` columns their threads hold beside what they hold besides
    (`Family.scalar_registers`): the rows a derived tile's registers bound (docs/design/kernel-templates.md
    §7). A family whose products read registers holds a step's fragments too (`tile_registers`), which
    its derivation checks at each step."""
    share = held_area(family, consumers) // consumers // columns
    return share // family.role_rows * family.role_rows * consumers


def band(multiprocessors: int, rows: int, columns: int, column_tiles: int, *, row_tiles: int,
         grouped: bool = False, cluster: int = 1) -> int:
    """The planar snake's column tiles a band for a wave of one program a multiprocessor sharing its
    blocks in the L2 (`grid_block_n`). A grouped walk's every column tile: each row tile's columns walked
    by one wave reads each block of a group's rows from the device once, as a ragged group's rows are read
    by no other group's tiles, where a narrower band walks every row tile again a band (Mixtral's down on a
    GH200 read fewer device bytes at each wider band, through every column tile, and its forward ran
    within a few percent of CUTLASS's at either; row 4053's H100 forward's three or six column tiles read
    its tokens twice in bands of two or four, more bytes than CUTLASS's). A dense walk's the power of two,
    at most `column_tiles`, nearest below the band that reads each operand fewest times, the rows' and the
    columns' blocks balanced (a wave as near a square of output tiles as their sides allow: √(programs ·
    rows / columns)). A wave that already spans every one of the walk's `row_tiles` (programs over them)
    reads each row block once whatever the band, so its band takes the columns a wave reaches (a decode
    step's one row tile: Llama-3-8B's NVFP4 projections on a GH200 measured slower at the balanced band of
    8 than at 64 or 128, their tile alike, row 5874). The band is a power of two, as its snake's division
    by another count took the registers a 128 x 256 kernel gradient had left (it spilled at a band of
    three), which the register model does not see. `rows` and `columns` are a cluster tile's extents
    (`gemm.pricing.cluster_rows`, `gemm.pricing.cluster_columns`), `row_tiles` and `column_tiles` its
    walk's counts of them; `cluster`, the multiprocessors a cluster's one program spans, which divides the
    wave's `multiprocessors` into its programs."""
    if grouped:
        return column_tiles
    programs = multiprocessors // cluster
    balanced = math.sqrt(programs * rows / columns)
    spanning = programs / max(row_tiles, 1)
    wide = max(1, min(int(max(balanced, spanning)), column_tiles))
    return 1 << (wide.bit_length() - 1)


def entry_registers(warpgroups: int, programs: int = 1) -> int:
    """The registers a thread of a program of `warpgroups` warpgroups launches with, `programs` of it held by
    a multiprocessor at once (`thread_share`): 168 at three warpgroups and one program, 128 at two
    warpgroups and two."""
    return thread_share(warpgroups * THREADS, programs)


def thread_share(threads: int, programs: int = 1) -> int:
    """The registers a thread of a program of `threads` threads launches with, `programs` of it held by a
    multiprocessor at once: their threads' share of its registers (`Multiprocessor.registers`, 64K) in the
    allocator's steps (8), at most the thread's (255)."""
    held = facts()
    share = held.registers // (programs * threads)
    return min(held.thread_registers, share // held.register_step * held.register_step)


def thread_programs(target: "GpuTarget", threads: int, registers: int) -> int:
    """Block, thread and register limits for a program with a uniform allocation.
    Zero live registers leaves only the thread and block limits."""
    held = target.multiprocessor
    capacity = min(held.resident_blocks, held.resident_threads // threads)
    allocated = whole(registers, held.register_step) * threads
    return min(capacity, held.registers // allocated) if allocated else capacity


def raise_ceiling() -> int:
    """The most a consumer's registers are raised to: the largest of setmaxnreg's steps within the registers a
    thread addresses (`Multiprocessor.register_raises`, `thread_registers`: 248 of 255), not the instruction's
    256, which ptxas plans past those it can use: the 27B gated delta net's packed output launch, one consumer
    at one program, spilled at a raise of 256 and not at the lower steps."""
    held = facts()
    return held.raises().below(held.thread_registers)


JoinedShares = tuple[tuple[float, int], ...]
"""A program's joined raised warpgroup roles beside its consumers (`handoffs.Joined`, by
`Family.joined_shares`), each its weight and its count of warpgroups: a correction warpgroup at half a
consumer's share, `((0.5, 1),)`."""


def raised_registers(consumers: int, programs: int = 1, producer: int | None = None,
                     joined: JoinedShares = ()) -> int:
    """The registers each of `consumers` consumer warpgroups raises a thread's to beside a producer that
    lowers to `producer` a thread (`producer_floor`, a model's own where it states another,
    `RegisterModel.cap`) and the `joined` roles: `role_registers` of the consumers' equal weights beside
    theirs (one consumer's 248 at one program and 232 at two; two consumers' 240 at one)."""
    return role_registers(_raised_weights(consumers, joined), programs, floor=producer)[0]


def _raised_weights(consumers: int, joined: JoinedShares) -> tuple[float, ...]:
    """The weights of a program of `consumers` consumer warpgroups beside the `joined` roles and its producer
    (`raised_registers`'s split)."""
    return (*(1,) * consumers, *(weight for weight, count in joined for _ in range(count)), 0)


def joined_warpgroups(joined: JoinedShares) -> int:
    """The warpgroups `joined`'s roles run."""
    return sum(count for _, count in joined)


def role_registers(weights: tuple[float, ...], programs: int = 1,
                   floor: int | None = None) -> tuple[int, ...]:
    """The registers a thread of each of a program's warpgroups is moved to by setmaxnreg: `_role_split`
    on the multiprocessor the launches derive for (`facts`), the floor a producer lowers to `producer_floor`
    where none is given; refused where no split holds."""
    floor = producer_floor() if floor is None else floor
    if (split := _role_split(weights, programs, floor, facts())) is None:
        raise ValueError(f"warpgroups of weights {weights} at floor {floor} split past setmaxnreg's range or "
                         f"the {entry_registers(len(weights), programs)} registers a thread launches with")
    return split


def role_split_holds(weights: tuple[float, ...], programs: int = 1, floor: int | None = None) -> bool:
    """Whether a program's warpgroups of `weights` split its registers at `programs` a multiprocessor
    (`role_registers`, which refuses a split that does not)."""
    return _role_split(weights, programs, producer_floor() if floor is None else floor, facts()) is not None


@functools.lru_cache(maxsize=1024)
def _role_split(weights: tuple[float, ...], programs: int, floor: int,
                multiprocessor: Multiprocessor) -> tuple[int, ...] | None:
    """The registers a thread of each of a program's warpgroups is moved to by setmaxnreg
    (`handoffs.Schedule`'s roles), `programs` programs held by a multiprocessor at once: a warpgroup of weight
    0 lowers to `floor` (`producer_floor`), and the rest of the program's launch pool is shared among the
    others by weight, in setmaxnreg's steps and at most `raise_ceiling`, a share past the ceiling given back
    to the rest. The pool is what the program launches with (`entry_registers`), which setmaxnreg moves
    between a program's warps and never past ("The total number of registers allocated to all warps in the CTA
    cannot exceed the initial CTA launch", NVIDIA forums 302068): four consumers' 640 threads launch at 96 a
    thread, so they hold 104, where the multiprocessor's share would ask 112 and wait for registers no warp
    gives back. Each warpgroup moves one way from the entry share to its own budget (`handoffs.Schedule.run`:
    setmaxnreg.inc to one at or above it, .dec to one below, PTX ISA 9.7.21.5), a lowered warpgroup's
    `floor` too, above the entry share where its warps hold more; None where no split holds: a share off
    setmaxnreg's steps or outside its range, or the budgets past the pool."""
    # The facts `role_registers` keys this call on are the context's (`facts`), which `raise_ceiling` and
    # `entry_registers` read.
    steps, ceiling, entry = multiprocessor.raises(), raise_ceiling(), entry_registers(len(weights), programs)
    step = steps.step
    pool = (entry * len(weights) - floor * weights.count(0)) * THREADS
    # Each weight as the ratio of small counts it states (a dQ reader's 64 of a consumer's 144), so a share
    # its budget derives exactly is not floored a step short by a float's last place.
    raised = {index: Fraction(weight).limit_denominator(1 << 16)
              for index, weight in enumerate(weights) if weight}
    held = {}
    while raised:
        share = pool // (sum(raised.values()) * THREADS)
        capped = [index for index, weight in raised.items() if share * weight >= ceiling]
        if not capped:
            held |= {index: int(share * weight // step * step) for index, weight in raised.items()}
            break
        for index in capped:
            held[index] = ceiling
            pool -= ceiling * THREADS
            del raised[index]
    budgets = tuple(held.get(index, floor) for index in range(len(weights)))
    if (sum(budgets) > entry * len(weights)
            or any(budget % step or not steps.lowest <= budget <= steps.highest for budget in budgets)):
        return None
    return budgets


@dataclasses.dataclass(frozen=True)
class Scope:
    """A program's shared-memory allocations by lifetime, as its kernel scopes them (`shared_bytes`): those
    live for the whole `program` (arrays, barriers, unions, a ring's: `plgpu.SMEM`, `plgpu.RefUnion`,
    `plgpu.Barrier`, `plgpu.ClusterBarrier`, nested in sequences and mappings); each walk's own, one after
    another (`walks`: an `emit_pipeline`'s slots); tiles scoped `after` the walks, each `(shape, dtype)`;
    whether the program `reduces` across warps, reserving its family's scratch (`Family.reduction_scratch`);
    and its `reducing_warpgroups`, each reserving its share where its arithmetic reduces implicitly
    (`Family.warpgroup_reduction_scratch`, the kernel's); and its `addresses`, the unaligned words its
    kernel keeps beside them (a tensor memory allocation's address, `TMEM_ADDRESS_BYTES`)."""
    program: tuple = ()
    walks: tuple = ()
    after: tuple = ()
    reduces: bool = False
    reducing_warpgroups: int = 0
    addresses: int = 0




def vector_registers(layout, length: int, dtype) -> int:
    """The 32-bit registers a thread holds for a vector of `length` entries of `dtype` in `layout` (a family's
    `row` or `column`, Pallas' reduction of its accumulator's layout): its share of the vector's entries as
    JAX lays them out (`registers_shape` times `vector_length`), the vector padded to whole tiles of the
    layout, packed `dtype` entries sharing a register."""
    tiled = layout.to_mgpu()
    tile = tiled.tiling.tiles[0][0]
    entries = math.prod(tiled.registers_shape((whole(length, tile),))) * tiled.vector_length
    return -(-entries * itemsize_bits(dtype) // 32)


def _storage(family: "Family", scope: Scope) -> tuple[int, int]:
    """Walk each allocation once. A union reuses its widest member's scratch. Walks
    share space with one another, while barrier slots stay allocated for the program."""
    barriers = 0

    def size(tree) -> int:
        nonlocal barriers
        total = 0
        for leaf in jax.tree.leaves(tree, is_leaf=lambda x: isinstance(x, plgpu.RefUnion)):
            if isinstance(leaf, plgpu.RefUnion):
                total += max(map(size, leaf.refs))
            elif isinstance(leaf, plgpu.Barrier | plgpu.ClusterBarrier):
                count = leaf.num_barriers
                barriers += math.prod(count) if isinstance(count, Sequence) else int(count)
            elif not (isinstance(leaf, plgpu.CtaBarrier)
                      or jnp.issubdtype(leaf.dtype, jax.dtypes.extended)):
                total += whole(stored_bytes(leaf.shape, leaf.dtype), SMEM_ALIGNMENT)
        return total

    fixed = size(scope.program)
    peak = max(map(size, scope.walks), default=0)
    after = [stored_bytes(shape, dtype) for shape, dtype in scope.after]
    if family.walks_scoped:
        peak = max(peak, allocated(max(after, default=0)))
    else:
        fixed += allocated(*after)
    if scope.reduces:
        fixed += allocated(family.reduction_scratch)
    if scope.reducing_warpgroups:
        fixed += allocated(family.warpgroup_reduction_scratch * scope.reducing_warpgroups)
    return fixed + peak, barriers * BARRIER_BYTES + scope.addresses


def scratch_bytes(family: "Family", scope: Scope) -> int:
    """The aligned array and reduction scratch Mosaic reports apart from barrier and address storage."""
    return _storage(family, scope)[0]


def shared_bytes(family: "Family", scope: Scope) -> int:
    """Total shared memory required per program, including barriers and tensor memory addresses."""
    return sum(_storage(family, scope))


def shared_bytes_of(kernel: jax_core.JaxprEqn) -> int | None:
    """Exact per-CTA shared memory bytes via Mosaic GPU's own `lowering._estimate_resources` (handling
    barrier multisets, both `while` regions, TMEM pooling, `RefUnion`s, and `reduction_scratch_bytes`;
    `None` for Triton or non-Mosaic backends whose SMEM is compiler-internal; row 19242)."""
    params = kernel.params.get("compiler_params")
    triton_params = (
        None
        if kernel.primitive is mpmd.mpmd_map_p
        else (params.get("triton") if isinstance(params, Mapping) else params)
    )
    if isinstance(triton_params, pltriton.CompilerParams):
        return None
    mosaic_params = params.get("mosaic_gpu") if isinstance(params, Mapping) else params
    if kernel.primitive is mpmd.mpmd_map_p:
        resolved_params = (
            mosaic_params
            if isinstance(mosaic_params, plgpu_core.CompilerParams)
            else plgpu_core.CompilerParams()
        )
        (mesh,) = kernel.params["meshes"]
        axis_names = plgpu_lowering._AxisNames(
            mesh.grid_names, mesh.cluster_names, mesh.thread_name
        ).reverse()
        body = kernel.params["jaxprs"][0]
    elif isinstance(mosaic_params, plgpu_core.CompilerParams):
        resolved_params = mosaic_params
        grid = kernel.params["grid_mapping"].grid
        axis_names = plgpu_lowering._AxisNames(
            tuple(f"grid_{index}" for index in range(len(grid)))
        ).reverse()
        body = kernel.params["jaxpr"]
    else:
        return None
    estimator_context = plgpu_lowering.ResourceEstimatorContext(
        reduction_scratch_bytes=resolved_params.reduction_scratch_bytes,
        axis_names=axis_names,
        lowering_semantics=resolved_params.lowering_semantics,
    )
    estimated = plgpu_lowering._estimate_resources(estimator_context, body)
    barrier_bytes = sum(
        barrier.num_barriers * BARRIER_BYTES
        for barrier in estimated.barriers
        if isinstance(barrier, mgpu.Barrier | mgpu.ClusterBarrier)
    )
    tmem_bytes = (
        TMEM_ADDRESS_BYTES
        if (estimated.tmem_scratch_cols + estimated.tmem_collective_scratch_cols) > 0
        else 0
    )
    return estimated.smem_scratch_bytes + barrier_bytes + tmem_bytes


MOST_STAGES = 8
"""The deepest ring a launch streams at: deeper rings cover no latency a GPU's loads have (`Launch.most`, the
recurrence's derived ring)."""


@dataclasses.dataclass(frozen=True)
class Launch:
    """One launch a derivation plans (`plan`): its program's allocations at a ring depth (`scope`), its
    consumer roles, the registers a consumer thread of it holds (`live_registers`, `tile_registers`; None on
    a core that budgets none, `Family.budgets_registers`), and the fewest and most stages it streams at
    (`floor`: two keep one stage loading beside the one consumed; `most`: deeper rings cover no latency a
    GPU's loads have)."""
    scope: Callable[[int], Scope]
    consumers: int
    registers: int | None
    floor: int = 2
    most: int = MOST_STAGES
    producer: int | None = None
    """The registers its producer role is lowered to where its issue loop holds more than the family's
    least (`Family.roles`; None: `producer_floor`), as its schedule runs it."""
    entry: int = 0
    """The registers a thread of its program launches with at least (`entry_registers`), whatever its roles'
    raises: ptxas assembles its products within the program's launch share (`Issuer.entry_floor`)."""
    most_programs: int | None = None
    """The most programs a multiprocessor holds of it, its config's (`Residents`); None where its registers
    and shared memory alone decide."""


@dataclasses.dataclass(frozen=True)
class LaunchPlan:
    """A launch's plan: its ring depth, the programs a multiprocessor runs of it, and its shared bytes."""
    stages: int
    programs: int
    shared: int


def _register_allocation(registers: int, consumers: int, producer: int, step: int,
                         joined: JoinedShares = ()) -> int:
    """What a program allocates of a multiprocessor's registers: its consumers' `registers` a thread, each
    `joined` role's its weight's share of them (`role_registers`' rule), and its producer's, in `step`s."""
    def stepped(held: float) -> int:
        return math.ceil(held / step) * step

    held = consumers * stepped(registers) + stepped(producer)
    return (held + sum(count * stepped(weight * registers) for weight, count in joined)) * THREADS


def resident_warpgroups() -> int:
    """The most programs of one warpgroup a multiprocessor holds at once: its resident threads' warpgroups
    within its resident blocks (`Multiprocessor.resident_threads`, `resident_blocks`: sixteen on sm80 to
    sm100, twelve on sm86, sm89 and sm120), the bound `register_programs` searches from."""
    return thread_programs(generation.gpu_target(), THREADS, 0)


def _producer_registers(groups: int, raised: int, producer: int | None) -> int:
    """No producer takes a share when every warpgroup is a consumer or a joined role."""
    if groups <= raised:
        return 0
    return producer_floor() if producer is None else producer


def register_programs(family: "Family", consumers: int, registers: int | None = None,
                      producer: int | None = None, joined: tuple = (), moves: bool | None = None) -> int:
    """Bound residency by thread slots and rounded allocation before pricing role transfers.
    A configuration still has to fit the hardware cap at that residency, including joined roles."""
    if not family.budgets_registers:
        return 1
    groups = family.warpgroups(consumers, joined=joined)
    shares = family.joined_shares(joined)
    need = family.registers(consumers, producer=producer, joined=joined) if registers is None else registers
    floor = _producer_registers(groups, consumers + joined_warpgroups(shares), producer)
    held = _register_allocation(need, consumers, floor, family.register_step, shares)
    most = resident_warpgroups() // groups
    if held:
        most = min(most, facts().registers // held)
    needs = [*(role.registers for role, _ in joined if role.registers is not None), floor]

    def holds(n: int) -> bool:
        # A residency whose entry share holds every role's need runs every warpgroup there, moving none
        # (`moves_registers`), whatever a split would give, and a launch forcing none takes no other; one past
        # it moves registers, which only a split of its roles that holds (`role_split_holds`: a producer's
        # floor past what its pool leaves the consumers, a joined role's share below setmaxnreg's least hold
        # none) can, as a launch forcing moves does; a program with no producer splits nothing.
        entry = entry_registers(groups, n)
        unmoved = need <= entry and all(held <= entry for held in needs)
        if moves is False or (moves is None and floor and unmoved):
            return unmoved
        return ((not floor or role_split_holds(_raised_weights(consumers, shares), n, producer))
                and need <= family.registers(consumers, n, producer, joined=joined))

    return next((n for n in range(most, 0, -1) if holds(n)), 0)


@dataclasses.dataclass(frozen=True)
class RegisterModel:
    """A launch's register decision as its template's model states it, which its derivation proposes and its
    certification judges (`report.certified`): a consumer thread's registers (None where a case
    states only its budget), the family's budget for them at its consumers (`Family.registers`), its
    consumer warpgroups, the most programs its family runs a multiprocessor (`Family.programs`), the
    allocator's step (`Family.register_step`), a producer warpgroup's registers a thread (0 without one),
    the scratch its planner sized (`scratch_bytes`, None where unstated) and the GPU it runs on (`target`),
    whose multiprocessor every residency and cap it states reads, whatever GPU is in effect where it is
    asked (row 12028: a cap asked after `register_model` returned read the GPU in effect then); and whether
    its program moves registers between its roles (`moves`, `moves_registers`), every warpgroup at the
    program's entry share where it does not."""
    registers: int | None
    budget: int
    consumers: int
    most: int
    step: int
    producer: int
    shared: int | None = None
    family: "Family | None" = dataclasses.field(default=None, compare=False, repr=False)
    target: targets.GpuTarget = dataclasses.field(kw_only=True, compare=False, repr=False)
    moves: bool = dataclasses.field(default=True, kw_only=True)
    joined: JoinedShares = dataclasses.field(default=(), kw_only=True)
    """Its raised roles beside its consumers (`JoinedShares`: a correction warpgroup's weight and count), each
    holding its weight's share of a consumer's registers."""
    emitted: bool = dataclasses.field(default=False, kw_only=True)
    """Whether its consumer registers are its emission's count (`Counted`), its proposal's until counted."""

    def counting(self, took: str | None) -> "Callable[[emission.Launched], None] | None":
        """Where its registers take its emission's count (`emitted`), what each count of the kernel `took`
        records (`emission.costed`'s `counting`): its consumer warpgroups' most live registers
        (`Launched.live`, consumers first, `handoffs.Schedule`) beside the scalars its family holds
        (`Family.scalar_registers`), on the launch tracing it (`launch_names.counted`); else None."""
        from dew.nn.kernels.templates import launch_names

        if took is None or not self.emitted or self.family is None:
            return None
        scalars = self.family.scalar_registers()

        def counted(launched: "emission.Launched") -> None:
            held = max(launched.live[:self.consumers], default=0)
            launch_names.counted(took, dataclasses.replace(self, registers=held + scalars))

        return counted

    def cap(self, programs: int) -> int:
        """A consumer's cap at this residency on the launch's GPU. The compiler
        assembles a whole PTX module, so role-specific register transfers apply."""
        with generation.as_target(self.target):
            if self.producer and self.moves:
                return raised_registers(self.consumers, programs, self.producer, self.joined)
            groups = self.consumers + joined_warpgroups(self.joined) + bool(self.producer)
            return entry_registers(groups, programs)

    def record(self) -> dict:
        """The model's numeric facts (the compile gate's record of a launch's stated models); its live family
        supplies rules and its target the GPU, neither serialized state."""
        return {field.name: getattr(self, field.name) for field in dataclasses.fields(self)
                if field.name not in ("family", "target")}


def stated_producer(registers: int | None, warpgroups: int, consumers: int, programs: int = 1) -> int | None:
    """The registers a producer lowers to where each of its program's `consumers` consumer warpgroups holds
    its stated `registers` a thread (a program of `warpgroups` warpgroups, `programs` of it a multiprocessor):
    the most of setmaxnreg's steps below the program's entry share that leaves the consumers that many
    (`raised_registers`), the rest of the pool the producer's; None where none above the least does, or the
    registers are unstated. A launch spilling at the least takes it before its top: a consumer may spill at a
    higher step where a lower one holds, and a producer at the least where a higher step holds. Not before
    the least: a statement short of what ptxas holds spills at its share where the least holds."""
    if registers is None:
        return None
    steps = facts().raises()
    producer = steps.below(entry_registers(warpgroups, programs))
    while producer > steps.lowest:
        if raised_registers(consumers, programs, producer) >= registers:
            return producer
        producer -= steps.step
    return None


def moves_registers(registers: int | None, warpgroups: int, consumers: int, programs: int = 1,
                    needs: Collection[int] = ()) -> bool:
    """Whether a program of `warpgroups` warpgroups, `consumers` of them its raised roles and `programs` of
    it a multiprocessor at once, moves registers between its roles (setmaxnreg, `handoffs.Schedule.run`):
    where it has a producer and its consumer thread's `registers` pass the program's entry share
    (`entry_registers`), or are unstated, or a joined role's own `needs` pass it (a dQ reader holding its
    block of dQ twice, `handoffs.Role.registers`). A move that buys nothing holds the values
    formed both sides of the producer's drop across it: a B200's d256 forward over two rows, its consumers
    needing 154 of the 168 a thread launches with, spilled its row's 64-bit offset at the drop under ptxas
    12.9 and held it with no register moved."""
    if warpgroups <= consumers:
        return False
    entry = entry_registers(warpgroups, programs)
    return registers is None or registers > entry or any(need > entry for need in needs)


def role_moves(family: "Family", warpgroups: int, consumers: int, registers: int | None, programs: int = 1, *,
               needs: Collection[int] = (), stated: bool | None = None) -> bool:
    """Whether a program of `family` moves registers between its roles (setmaxnreg), the one rule its register
    model (`register_model`) and a producer's ladder (`gemm.producers.rungs`) read: never where its consumers
    issue no products (`Family.issues_in_consumers`: a tensor-memory epilogue and its issuing warpgroup) and a
    thread enters at the raise ceiling or past it (`raise_ceiling`), every role already holding its most and
    each `setmaxnreg` rung compiling the same program; else as `stated`, else `moves_registers`."""
    if not family.issues_in_consumers and entry_registers(warpgroups, programs) >= raise_ceiling():
        return False
    if stated is not None:
        return stated
    return moves_registers(registers, warpgroups, consumers, programs, needs=needs)


@dataclasses.dataclass(frozen=True)
class Counted:
    """A launch's consumer registers as its emission counts its body (`Family.kernel`'s `registers`): its
    residency, producer and register moves decided from the count it `proposed` as for one it states (none
    where it proposed none), its model's registers the most a consumer warpgroup holds at once
    (`emission.Launched.live`) beside the scalars its family holds (`Family.scalar_registers`), recorded once
    its body is counted (`RegisterModel.counting`)."""

    proposed: int | None = None


StatedRegisters = int | Counted | None
"""A launch's consumer registers as it states them: a count, its emission's (`Counted`), or none."""


def register_model(family: "Family", consumers: int, registers: StatedRegisters, *,
                   target: "GpuTarget", shared: int | None = None, tmem: int = 0, producer: int | None = None,
                   programs: int = 1, moves: bool | None = None, joined: tuple = ()) -> RegisterModel:
    """Evaluate the register proposal on the target, preserving each producer and joined role.
    Shared and tensor memory can cap residency below the register limit. The allocator rounds
    TMEM columns to a power of two. A Counted proposal will be replaced by its emitted usage."""
    live = registers.proposed if isinstance(registers, Counted) else registers
    with generation.as_target(target):
        groups = family.warpgroups(consumers, joined=joined)
        shares = family.joined_shares(joined)
        raised = consumers + joined_warpgroups(shares)
        most = family.programs(consumers, live, producer, joined=joined, moves=moves)
        if shared is not None:
            most = shared_programs(most, shared, targets.shared_budget(target))
        if tmem:
            most = min(most, (target.tmem_columns or 0) // tensor_memory_allocated(tmem))
        # A tensor-memory epilogue and its issuing warpgroup can each enter with the full register file
        # share: a forced raise only caps the consumer and drops the producer to its minimum (`role_moves`).
        # Else the joined roles' needs where they state them, and the lowered warpgroup's floor, which a
        # move raises past the entry share where its warps hold more (a fused pair's issuer).
        needs = [role.registers for role, _ in joined if role.registers is not None]
        moves = role_moves(family, groups, raised, live, programs, stated=moves,
                           needs=[*needs, producer] if producer is not None else needs)
        floor = _producer_registers(groups, raised, producer)
        budget = family.registers(consumers, producer=producer, joined=joined)
        return RegisterModel(live, budget, consumers, most, family.register_step, floor, shared, family,
                             target=target, moves=moves, joined=shares,
                             emitted=isinstance(registers, Counted))


def placed(launches_of: Callable, layouts: tuple["Family", ...], target, *,
           programs: int | None = None) -> tuple["Family", tuple[LaunchPlan, ...]] | None:
    """Try layouts in preference order. Derive the launches on the same target that prices them."""
    with generation.as_target(target):
        for layout in layouts:
            launches = launches_of(layout)
            if launches is None:
                continue
            if (found := plan(launches, layout, target, programs=programs)) is not None:
                return layout, found
    return None


def hidden(family: "Family", consumers: int) -> Callable[[int, int], tuple[int, int]]:
    """Rank plans by latency hiding. A separate producer overlaps ring loads with products,
    so prefer more resident stages, then more programs. Consumers issuing their own loads
    need resident warps first. See the GH200 and B200 comparisons in row 5720."""
    if family.warpgroups(consumers) > consumers:
        return lambda programs, stages: (programs * stages, programs)
    return lambda programs, stages: (programs, stages)


def plan(launches, family: "Family", target, *, programs: int | None = None) -> tuple[LaunchPlan, ...] | None:
    """Each launch must fit at some residency. Use the named target for both registers and staging. Each
    launch planned once a kernel call's making (`tuning.once_a_call`), however many of its derivations ask:
    a cold hybrid step's grouped derivations planned 11,500 launches, 7 s of its trace."""
    from dew.nn.kernels import tuning

    plans = []
    with generation.as_target(target):
        block = targets.shared_budget(target)
        for launch in launches:
            chosen = tuning.once_a_call(launch, ("planned", family, target, programs),
                                        lambda launch=launch: _plan(launch, family, block, programs))
            if chosen is None:
                return None
            plans.append(chosen)
    return tuple(plans)


def _plan(launch: Launch, family: "Family", block: int, programs: int | None) -> LaunchPlan | None:
    count = launch.consumers
    most = family.programs(count, launch.registers, launch.producer)
    if launch.most_programs is not None:
        most = min(most, launch.most_programs)
    if not most or (programs is not None and not 0 < programs <= most):
        return None
    order = hidden(family, count)
    best = None
    # As residency falls, shared memory per program only grows. Carry the depth forward
    # and read each scope once, including the first one that didn't fit.
    stages, size, following = launch.floor - 1, 0, None
    for resident in range(most, 0, -1) if programs is None else (programs,):
        if (launch.entry and family.budgets_registers
                and entry_registers(family.warpgroups(count), resident) < launch.entry):
            continue
        share = program_shared(block, resident)
        while stages < launch.most:
            if following is None:
                following = shared_bytes(family, launch.scope(stages + 1))
            if following > share:
                break
            stages, size, following = stages + 1, following, None
        if stages < launch.floor:
            continue
        if best is None or order(resident, stages) > order(best.programs, best.stages):
            best = LaunchPlan(stages, resident, size)
        if stages == launch.most:
            break
    return best


def widest_swizzle(dtype, columns: int) -> int:
    """The widest swizzle, in bytes, a row of `columns` elements of `dtype` fills (`plgpu.find_swizzle`): the
    one a block staged at its rows' width takes, as layout inference and jax's Ampere examples stage it."""
    return plgpu.find_swizzle(columns * itemsize_bits(dtype))


def addresses(tiles) -> int:
    """The registers a thread holds for its own addresses into the shared-memory tiles `tiles` (each
    `(shape, dtype)`) it reads or writes through registers: one for each swizzle pattern its accesses to a
    tile take, the swizzle its rows' width fills (`widest_swizzle`) over the bytes one pattern covers, and
    one for a vector. A 16-bit tile moves in ldmatrix or stmatrix rows, two patterns at a 128-byte swizzle
    and one at 64; a 32-bit one in each lane's own columns (an accumulator's), four at 128 bytes. A ring
    slot's offset is an immediate, so a tile costs this once whatever its stages. A tile read by descriptor
    or TMA costs none: its base is a uniform register (3117's census on the sm90 recurrence and GEMM kernel
    gradient: the SSD, GDN and KDA states launches' staging and landing tiles 5 to 10, the exact normed
    kernel gradient's rewrite 8, its statistics vector 1 and its output staging 4, each a SASS address
    register of one pattern)."""
    def patterns(shape: tuple, dtype) -> int:
        itemsize = jnp.dtype(dtype).itemsize
        # A vector, or rows of no whole 16-byte chunk, stage unswizzled: one pattern.
        if len(shape) < 2 or not copies.whole_rows(shape[-1], dtype):
            return 1
        return max(1, widest_swizzle(dtype, shape[-1]) // (64 if itemsize == 2 else 32))

    return sum(patterns(tuple(shape), dtype) for shape, dtype in tiles)
