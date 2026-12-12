"""The templates' Mosaic GPU resources, one owner for every template (attention, GEMM, recurrence): what a
program asks of a multiprocessor and what a family's registers and shared memory hold. A program's shared
memory, from its allocations by lifetime (`Scope`, `shared_bytes`, `allocated`); a consumer's registers over
its live set (`live_registers`, `tile_registers`) and the budgets its roles run at (`consumer_registers`,
`producer_floor`); the capacity those give a derivation (`held_area`, `held_rows`, `program_shared`); and
the derivation's shared steps (`deepest`, `band`). Compiled kernels' own reports are the authority over these
estimates (`report`)."""

import dataclasses
import functools
import math
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple, Protocol, Self

import jax
import jax.numpy as jnp
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import generation, targets
from dew.nn.kernels.multiprocessor import Multiprocessor
from dew.nn.kernels.templates import copies
from dew.nn.kernels.templates.axes import whole
from dew.nn.kernels.templates.cost import itemsize_bits, stored_bytes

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


THREADS = 128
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


SMEM_ALIGNMENT = 1024
"""The bytes each shared-memory allocation of a Mosaic GPU kernel starts at a multiple of (its lowering's
`SMEM_ALIGNMENT`)."""


BARRIER_BYTES = 8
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


def live_registers(family: "Family", carried, *phases, addressed=()) -> int:
    """The registers a consumer thread of `family` holds over a live set: the tiles it carries across its
    walk (`carried`, each `(rows, columns, dtype)`: its accumulators, a running statistic) and the largest
    of its `phases`' tiles held at once (a step's operand fragments, a rewrite's operands), each tile's
    32-bit words spread over a role's threads, and what it holds beside them: its scalars and its
    addresses into the shared tiles it reads and writes itself (`addressed`, each `(shape, dtype)`:
    `Family.scalar_registers`) and the issuer's product state (`Family.product_control`).
    The one register estimate every Mosaic template's launches state (`base.Template.registers`), which
    a legal config holds within a thread's budget (`base.Template.legal`)."""
    phase = max((_register_words(tiles) for tiles in phases), default=0.0)
    return (family.scalar_registers(addressed) + family.product_control
            + int(-(-(_register_words(carried) + phase) // THREADS)))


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
                   stored=(), rhs_transposed: bool = False, lhs_retained: bool = False) -> int:
    """The registers a consumer thread holds at a `(rows, columns, depth)` GEMM tile of `consumers` roles
    of `family` (`live_registers`): its share of the fp32 accumulator carried, and a step's operand
    fragments where its products read registers (`Family.operands_in_registers`; the right operand's in
    each of its replicating warps: `lhs_copies`, `rhs_copies`), the right one's a sub-step deep where
    it loads it so (`Family.rhs_fragment_depth`), or held whole when its transposed storage requires it.
    Where the family copies its outputs out through its registers (`Family.stores_through_registers`),
    its epilogue holds one copy's rows (`copied_rows`) in the widest `stored` dtype beside the accumulator."""
    rows, columns, depth = block
    share = rows // consumers
    fragments = operand_fragments(family, share, depth, columns, OperandRead(dtype, retained=lhs_retained),
                                  OperandRead(dtype, transposed=rhs_transposed))
    # The accumulator's columns its consumer holds at once: all of them, or an epilogue's chunk of one held
    # in tensor memory (`Issuer.chunk_columns`).
    accumulator = (share, family.chunk_columns(columns), jnp.float32)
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


def tensor_memory_columns(allocations) -> int:
    """The columns of tensor memory a launch's `allocations` take where one scope holds them (a tree of its
    scratch's `plgpu.TMEM`s and their unions), as Pallas counts them for the kernel's one allocation (its
    lowering's `_tmem_cols_for_ref`, each aligned, and `_tmem_ref_union_layout`): each ref its layout's
    columns for its shape (16-bit elements two to a column, 4-bit eight, a block-scale ring's rows past 128
    its own columns), its leading axes laid side by side, aligned to `TMEM_COL_ALIGNMENT`; a `plgpu.RefUnion`
    its widest group's, the groups aliasing one another (a union is a leaf of its tree: JAX
    0.12.2.post17 flattens none)."""
    from jax._src.pallas.mosaic_gpu import core as plgpu_core

    def held(ref) -> int:
        shape = tuple(ref.shape)
        if len(shape) > 2:
            shape = (shape[-2], math.prod(shape[:-2]) * shape[-1])
        columns = ref.layout.cols_in_shape(shape, itemsize_bits(ref.dtype))
        return plgpu_core.align_to(columns, plgpu_core.TMEM_COL_ALIGNMENT)

    def taken(tree) -> int:
        return sum(max(map(taken, leaf.refs), default=0) if isinstance(leaf, plgpu.RefUnion) else held(leaf)
                   for leaf in jax.tree.leaves(tree, is_leaf=lambda x: isinstance(x, plgpu.RefUnion)))

    return taken(allocations)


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
    return next((count for count in range(most, 0, -1) if shared <= program_shared(block, count)), 0)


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


RAISES_HONORED = True
"""Whether the GPU's compile of a Mosaic GPU kernel honors its warpgroups' register raises (setmaxnreg): Dew's
JAX build from 0.12.0.1.post43 compiles each kernel whole in its PJRT plugin (Mosaic GPU's nvJitLink off,
jax-ml/jax f365a65e3a, issue 42094), so a raise holds; post42's stock PJRT compiled relocatably, where ptxas
ignores it (the raised D256 forward spilled). Under post44 a program launches with its raises' pool: a
one-consumer launch raised to the whole multiprocessor's share held one program where it had held two
(Nemotron-H 30B's SSD query/key launch, measured slower at one), so a raise is its residency's share
(`raised_registers`)."""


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
    weights = (1,) * consumers + tuple(weight for weight, count in joined for _ in range(count))
    return role_registers((*weights, 0), programs, floor=producer)[0]


def joined_warpgroups(joined: JoinedShares) -> int:
    """The warpgroups `joined`'s roles run."""
    return sum(count for _, count in joined)


def role_registers(weights: tuple[float, ...], programs: int = 1,
                   floor: int | None = None) -> tuple[int, ...]:
    """The registers a thread of each of a program's warpgroups is moved to by setmaxnreg: `_role_registers`
    on the multiprocessor the launches derive for (`facts`), the floor a producer lowers to `producer_floor`
    where none is given."""
    return _role_registers(weights, programs, producer_floor() if floor is None else floor, facts())


@functools.lru_cache(maxsize=1024)
def _role_registers(weights: tuple[float, ...], programs: int, floor: int,
                    multiprocessor: Multiprocessor) -> tuple[int, ...]:
    """The registers a thread of each of a program's warpgroups is moved to by setmaxnreg
    (`handoffs.Schedule`'s roles), `programs` programs held by a multiprocessor at once: a warpgroup of weight
    0 lowers to `floor` (`producer_floor`), and the rest of the program's launch pool is shared among the
    others by weight, in setmaxnreg's steps and at most `raise_ceiling`, a share past the ceiling given back
    to the rest. The pool is what the program launches with (`entry_registers`), which setmaxnreg moves
    between a program's warps and never past ("The total number of registers allocated to all warps in the CTA
    cannot exceed the initial CTA launch", NVIDIA forums 302068): four consumers' 640 threads launch at 96 a
    thread, so they hold 104, where the multiprocessor's share would ask 112 and wait for registers no warp
    gives back."""
    # The facts `role_registers` keys this call on are the context's (`facts`), which `raise_ceiling` and
    # `entry_registers` read.
    step, ceiling = multiprocessor.raises().step, raise_ceiling()
    pool = (entry_registers(len(weights), programs) * len(weights) - floor * weights.count(0)) * THREADS
    raised = {index: weight for index, weight in enumerate(weights) if weight}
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
    return tuple(held.get(index, floor) for index in range(len(weights)))


def consumer_registers(consumers: int, programs: int = 1, producer: int | None = None,
                       joined: JoinedShares = ()) -> int:
    """The registers a thread of each of `consumers` consumer warpgroups holds, `programs` programs a
    multiprocessor, beside a producer lowered to `producer` (`producer_floor` where None) and the `joined`
    roles: its raise (`raised_registers`) where the GPU's compile honors it (`RAISES_HONORED`), its
    program's entry's otherwise."""
    return (raised_registers(consumers, programs, producer, joined) if RAISES_HONORED
            else entry_registers(consumers + joined_warpgroups(joined) + 1, programs))


def producer_registers(consumers: int, programs: int = 1, producer: int | None = None,
                       joined: JoinedShares = ()) -> int:
    """The registers a thread of a program's producer beside `consumers` consumer warpgroups and the `joined`
    roles holds, `programs` programs a multiprocessor: what it lowers to, `producer` (`producer_floor` where
    None), where the GPU's compile honors the program's raises, its entry's otherwise."""
    lowered = producer_floor() if producer is None else producer
    return (lowered if RAISES_HONORED
            else entry_registers(consumers + joined_warpgroups(joined) + 1, programs))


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


def _count(barriers) -> int:
    """The barriers an allocation's `num_barriers` (an int, or a shape of them) states."""
    return math.prod(barriers) if isinstance(barriers, tuple) else int(barriers)


def _barrier(leaf) -> bool:
    return isinstance(leaf, (plgpu.Barrier, plgpu.ClusterBarrier))


def _named_barrier(leaf) -> bool:
    """Whether a scope's `leaf` is a named CTA barrier (`plgpu.CtaBarrier`, PTX's `barrier.arrive` and
    `barrier.sync`): the block's hardware barrier, no byte of its shared memory."""
    return isinstance(leaf, plgpu.CtaBarrier)


def _semaphore(leaf) -> bool:
    """Whether a scope's `leaf` is a semaphore (a TPU core's DMA or regular one, `pltpu.SemaphoreType`): an
    extended dtype held in the core's semaphore memory, no byte of its VMEM."""
    return jnp.issubdtype(leaf.dtype, jax.dtypes.extended)


def vector_registers(layout, length: int, dtype) -> int:
    """The 32-bit registers a thread holds for a vector of `length` entries of `dtype` in `layout` (a family's
    `row` or `column`, Pallas' reduction of its accumulator's layout): its share of the vector's entries as
    JAX lays them out (`registers_shape` times `vector_length`), the vector padded to whole tiles of the
    layout, packed `dtype` entries sharing a register."""
    tiled = layout.to_mgpu()
    tile = tiled.tiling.tiles[0][0]
    entries = math.prod(tiled.registers_shape((whole(length, tile),))) * tiled.vector_length
    return -(-entries * itemsize_bits(dtype) // 32)


def scratch_bytes(family: "Family", scope: Scope) -> int:
    """The shared memory a program of `scope` asks for besides its barriers (`_named_barrier`'s none) and
    semaphores (`_semaphore`), as Mosaic GPU's resource estimate counts it (its `smem_scratch_bytes`): every
    array rounded up to `SMEM_ALIGNMENT` (`allocated`), a `plgpu.RefUnion` as large as its largest member
    (`after_walk`, row 8800), the walks the largest of them, the tiles scoped after the walks the larger of
    them and the walks on a family that scopes its walks apart (`Family.walks_scoped`), and beside the
    program's otherwise, and the family's reduction scratch where the program reduces
    (`Family.reduction_scratch`) and its warpgroups' shares where they reduce implicitly
    (`Family.warpgroup_reduction_scratch`)."""
    def arrays(tree) -> list[int]:
        sizes = []
        for leaf in jax.tree.leaves(tree, is_leaf=lambda x: isinstance(x, plgpu.RefUnion)):
            if isinstance(leaf, plgpu.RefUnion):
                sizes.append(max(allocated(*arrays(member)) for member in leaf.refs))
            elif not _barrier(leaf) and not _named_barrier(leaf) and not _semaphore(leaf):
                sizes.append(stored_bytes(leaf.shape, leaf.dtype))
        return sizes

    sizes = arrays(scope.program)
    walks = [allocated(*arrays(walk)) for walk in scope.walks]
    after = [stored_bytes(shape, dtype) for shape, dtype in scope.after]
    if family.walks_scoped:
        walks += [allocated(size) for size in after]
    else:
        sizes += after
    scratch = [family.reduction_scratch] if scope.reduces and family.reduction_scratch else []
    if scope.reducing_warpgroups:
        scratch.append(family.warpgroup_reduction_scratch * scope.reducing_warpgroups)
    return allocated(*sizes, *scratch) + max([0, *walks])


def shared_bytes(family: "Family", scope: Scope) -> int:
    """The shared memory a program of `scope` asks for: its scratch (`scratch_bytes`), then every barrier
    (`BARRIER_BYTES`) and every address word (`Scope.addresses`)."""
    barriers = sum(_count(leaf.num_barriers) for tree in (scope.program, scope.walks)
                   for leaf in jax.tree.leaves(tree) if _barrier(leaf))
    return scratch_bytes(family, scope) + BARRIER_BYTES * barriers + scope.addresses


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
    held = facts()
    return min(held.resident_threads // THREADS, held.resident_blocks)


def register_programs(family: "Family", consumers: int, registers: int | None = None,
                      producer: int | None = None, joined: tuple = ()) -> int:
    """The most programs of a launch of `consumers` consumer roles a multiprocessor's registers hold at once,
    each consumer thread holding `registers` (None: the family's budget at one program, `Family.registers`):
    the most at whose share (`Family.registers` at that residency, a raise's where the family's roles raise)
    its consumers hold them, beside its producer's where its layout has one. A launch's own need sets its
    residency: two programs of a one-consumer launch ran its walk measured faster than one. A core whose
    family budgets no registers (a TPU's, `Family.budgets_registers`) runs one. Its producer lowers to
    `producer` (`producer_floor` where None); its `joined` roles (`Family.role_schedule`'s) take their share
    beside its consumers."""
    if not family.budgets_registers:
        return 1
    warpgroups = family.warpgroups(consumers, joined=joined)
    shares = family.joined_shares(joined)
    need = family.registers(consumers, producer=producer, joined=joined) if registers is None else registers
    for programs in range(resident_warpgroups() // warpgroups, 0, -1):
        lowered = (producer_registers(consumers, programs, producer, shares)
                   if warpgroups > consumers + joined_warpgroups(shares) else 0)
        held = programs * _register_allocation(need, consumers, lowered, family.register_step, shares)
        budget = family.registers(consumers, programs, producer, joined=joined)
        if need <= budget and held <= facts().registers:
            return programs
    return 0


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
        (`Family.scalar_registers`), on the launch tracing it (`report.counted`); else None."""
        from dew.nn.kernels.templates import report

        if took is None or not self.emitted or self.family is None:
            return None
        scalars = self.family.scalar_registers()

        def counted(launched: "emission.Launched") -> None:
            held = max(launched.live[:self.consumers], default=0)
            report.counted(took, dataclasses.replace(self, registers=held + scalars))

        return counted

    def resident(self, registers: int, *, honored: bool = RAISES_HONORED) -> int:
        """Residency at this consumer allocation, bounded by the launch's other resources."""
        producer = self.producer if (honored and self.moves) or not self.producer else registers
        allocated = _register_allocation(registers, self.consumers, producer, self.step, self.joined)
        return min(self.most, self.target.multiprocessor.registers // allocated) if allocated else self.most

    def cap(self, programs: int, *, honored: bool = RAISES_HONORED) -> int:
        """The consumer cap that leaves room for `programs` copies of this launch: the registers the launch
        gives a consumer thread there, its raise (`raised_registers`) where the compile honors raises and
        the program moves them (`moves`), its program's entry share otherwise (`entry_registers`, every
        warpgroup's alike), and without a producer its consumers' share. A cap of the multiprocessor's share
        less the producer's passed a kernel past its launch's raise (one consumer at three programs). On its
        own GPU (`target`)."""
        with generation.as_target(self.target):
            if not self.producer:
                return entry_registers(self.consumers + joined_warpgroups(self.joined), programs)
            if honored and self.moves:
                return raised_registers(self.consumers, programs, self.producer, self.joined)
            return entry_registers(self.consumers + joined_warpgroups(self.joined) + 1, programs)

    def record(self) -> dict:
        """The model's numeric facts (the compile gate's record of a launch's stated models); its live family
        supplies rules and its target the GPU, neither serialized state."""
        return {field.name: getattr(self, field.name) for field in dataclasses.fields(self)
                if field.name not in ("family", "target")}


def stated_producer(registers: int | None, warpgroups: int, consumers: int, programs: int = 1) -> int | None:
    """The registers a producer lowers to where each of its program's `consumers` consumer warpgroups holds
    its stated `registers` a thread (a program of `warpgroups` warpgroups, `programs` of it a multiprocessor):
    the most of setmaxnreg's steps below the program's entry share that leaves the consumers that many
    (`consumer_registers`), the rest of the pool the producer's; None where none above the least does, or the
    registers are unstated. A launch spilling at the least takes it before its top: a consumer may spill at a
    higher step where a lower one holds, and a producer at the least where a higher step holds. Not before
    the least: a statement short of what ptxas holds spills at its share where the least holds."""
    if registers is None:
        return None
    steps = facts().raises()
    producer = steps.below(entry_registers(warpgroups, programs))
    while producer > steps.lowest:
        if consumer_registers(consumers, programs, producer) >= registers:
            return producer
        producer -= steps.step
    return None


def moves_registers(registers: int | None, warpgroups: int, consumers: int, programs: int = 1) -> bool:
    """Whether a program of `warpgroups` warpgroups, `consumers` of them its compute roles and `programs` of
    it a multiprocessor at once, moves registers from its producer to its consumers (setmaxnreg,
    `handoffs.Schedule.run`): where it has a producer and its consumer thread's `registers` pass the
    program's entry share (`entry_registers`), or are unstated. A move that buys nothing holds the values
    formed both sides of the producer's drop across it: a B200's d256 forward over two rows, its consumers
    needing 154 of the 168 a thread launches with, spilled its row's 64-bit offset at the drop under ptxas
    12.9 and held it with no register moved."""
    if warpgroups <= consumers:
        return False
    return registers is None or registers > entry_registers(warpgroups, programs)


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
    """`family`'s register decision on `target` for a launch of `consumers` whose consumer thread holds
    `registers` (`RegisterModel`): its producer's registers where its layout has one
    (`Family.warpgroups`), lowered to `producer` (`producer_floor` where None), and the most programs a
    multiprocessor holds of it at those registers (`register_programs`), its `shared` bytes and its `tmem`
    columns (`tensor_memory_columns`), as its plan's. Every term reads `target`'s multiprocessor (`facts`),
    whatever target the call is made under (a derivation for one generation's GPU under another's read the
    file and setmaxnreg steps of the one in effect, which an sm80 has none of, and raised). A residency its
    staging forbids is no launch's (a B200's gathered input gradient staging 230,580 bytes runs one
    program, where its registers held three and its gathering producer spilled at three's raise, row 5523);
    and whether its program moves registers at its plan's residency, `programs` (`moves_registers`), or as
    its launch states (`moves`, if given). Its `joined` roles (`Family.role_schedule`'s: a correction
    warpgroup) take their share beside its consumers. Registers its emission counts (`Counted`) are decided
    from the count it proposed, the model marked to take its emission's."""
    emitted = isinstance(registers, Counted)
    with generation.as_target(target):
        model = _register_model(family, consumers, registers.proposed if emitted else registers, target,
                                shared, tmem, producer, programs, moves, joined)
    return dataclasses.replace(model, emitted=True) if emitted else model


def _register_model(family: "Family", consumers: int, registers: int | None, target: "GpuTarget",
                    shared: int | None, tmem: int, producer: int | None, programs: int, moves: bool | None,
                    joined: tuple) -> RegisterModel:
    """`register_model`'s decision, under `target`."""
    warpgroups = family.warpgroups(consumers, joined=joined)
    shares = family.joined_shares(joined)
    most = family.programs(consumers, registers, producer, joined=joined)
    if shared is not None or tmem:
        if shared is not None:
            most = shared_programs(most, shared, targets.shared_budget(target))
        if tmem:
            # A program allocates its columns' power of two (`tensor_memory_allocated`): 160 columns hold two
            # programs on a B200's 512, not three.
            most = min(most, (target.tmem_columns or 0) // tensor_memory_allocated(tmem))
    raised = consumers + joined_warpgroups(shares)
    return RegisterModel(registers, family.registers(consumers, producer=producer, joined=joined), consumers,
                         most, family.register_step,
                         producer_registers(consumers, producer=producer, joined=shares)
                         if warpgroups > raised else 0,
                         shared, family, target=target,
                         moves=(moves_registers(registers, warpgroups, raised, programs) if moves is None
                                else moves),
                         joined=shares)


def placed(launches_of: Callable, layouts: tuple["Family", ...], target, *,
           programs: int | None = None) -> tuple["Family", tuple[LaunchPlan, ...]] | None:
    """The layout a program runs on, and its launches' plans: the first of `layouts` (an instruction family's
    bundles in `bundles.layouts`' order, a producer's first) whose plan holds every launch it takes there
    (`launches_of(layout)`, None where the layout takes none of them; `plan`). A program whose consumers'
    registers a producer's layout holds keeps its producer, whose loads overlap no consumer's issue; one
    whose consumers need more than a producer leaves them runs on a layout without it, its first consumer
    issuing the loads (`fed.ConsumerFed`). None where no layout holds them."""
    for layout in layouts:
        launches = launches_of(layout)
        planned = None if launches is None else plan(launches, layout, target, programs=programs)
        if planned is not None:
            return layout, planned
    return None


def hidden(family: "Family", consumers: int) -> Callable[[int, int], tuple[int, int]]:
    """The order of a launch's plans, the most latency hidden first, each by its programs a multiprocessor
    runs at once and its stages a program (its ring's depth): residency and depth are one choice.

    A family whose producer issues a program's loads and whose products run asynchronously to its consumers'
    warps (warpgroup MMA beside a TMA producer) hides its loads' latency by the bytes it holds in flight, its
    programs times its stages (a stage's bytes are the launch's own at every plan): an H100 ran the 27B gated
    delta net's states launch one program five deep, where its most programs, two one deep, measured slower
    on the forward; Nemotron-H 30B's SSD query/key launch, one stage, ran faster at two programs than at one.
    At as many bytes in flight it takes more programs, whose warps hide the issue latency a deeper ring does
    not: a B200's 27B gated delta training launches at two programs one deep against one two deep, its solve
    and Kimi delta attention's output measured faster, each launch latency-bound (row 5720). A family whose
    consumers issue their own loads and synchronous products (mma.sync, no producer) hides their issue
    latency by its resident warps, its programs first, then its ring: an A100 held its states launch at three
    programs where its deepest ring alone held one."""
    if family.warpgroups(consumers) > consumers:
        return lambda programs, stages: (programs * stages, programs)
    return lambda programs, stages: (programs, stages)


def plan(launches, family: "Family", target, *, programs: int | None = None) -> tuple[LaunchPlan, ...] | None:
    """Each of `launches`' plan on `target` (a GPU's, or the one a CPU process states), or None where any
    launch holds at no plan: within its family's registers (`Family.registers`), of the residencies a
    multiprocessor's registers hold of it at its own registers (`Family.programs`; `programs` where the
    caller fixes the residency, which its registers must hold), at most its `most_programs`, whose share
    of its shared memory (`program_shared`) holds the launch at its `floor`, each at the deepest ring that
    share holds, the one that hides the most latency (`hidden`). Each launch plans at its own residency and
    depth; a template's legality is that every launch holds."""
    block = targets.shared_budget(target)
    plans = []
    for launch in launches:
        if (family.budgets_registers and launch.registers is not None
                and launch.registers > family.registers(launch.consumers, producer=launch.producer)):
            return None
        most = family.programs(launch.consumers, launch.registers, launch.producer)
        while most and family.budgets_registers and entry_registers(
                family.warpgroups(launch.consumers), most) < launch.entry:
            most -= 1
        most = most if launch.most_programs is None else min(most, launch.most_programs)
        residencies = range(most, 0, -1) if programs is None else (programs,) if programs <= most else ()
        order = hidden(family, launch.consumers)
        # Each ring depth's shared memory once a launch, however many residencies read it.
        staged = functools.cache(lambda stages, launch=launch: shared_bytes(family, launch.scope(stages)))
        found = None
        for held in residencies:
            share = program_shared(block, held)
            if staged(launch.floor) > share:
                continue
            stages = launch.floor
            while stages < launch.most and staged(stages + 1) <= share:
                stages += 1
            if found is None or order(held, stages) > order(found.programs, found.stages):
                found = LaunchPlan(stages, held, staged(stages))
        if found is None:
            return None
        plans.append(found)
    return tuple(plans)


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
