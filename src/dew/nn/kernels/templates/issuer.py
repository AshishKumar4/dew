"""How a family's products issue: the instruction issuer a `mosaic.Family` composes with its transport
(`mosaic.Transport`), the products it issues (`Product`), their operands' layouts, columns and registers, and
the accounting of the tensor-core commits and predicated groups its issue leaves pending (`committed`,
`sure_commits`, `committed_here`, `predicated`), a product's issue refused while a family's staged tiles are
unpublished (`issuing`, `STAGING`)."""

import abc
import contextlib
import contextvars
import dataclasses
import functools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import ClassVar, NamedTuple, Self

import jax
from jax import lax, numpy as jnp
from jax._src import core as jax_core
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax._src.state import types as state_types
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew import _cache, _records
from dew.nn import derivative_kinds, derivatives
from dew.nn.kernels.templates import product, resources, swizzling
from dew.nn.kernels.templates.product import Support
from dew.nn.kernels.templates.rings import Ref
from dew.nn.kernels.templates.stores import written

Operand = Ref | jax.Array
"""A product's operand: a tile in shared memory (a ref) or in registers (an array)."""


STAGING: contextvars.ContextVar[bool] = _cache.outside_pricing(
    contextvars.ContextVar("staging", default=False))
"""Whether a consumer's staged tiles are stored unpublished (`Family.staged_together`)."""


def issuing() -> None:
    """A product about to read shared memory asynchronously (warpgroup MMA, tcgen05): refused within
    `Family.staged_together`, whose stores its read would take unfenced."""
    if STAGING.get():
        raise ValueError("a product is issued within `staged_together`, before its staged tiles are "
                         "published")


HOOK_COLUMNS = 64
"""The columns of a register accumulator an epilogue's hook takes at a time (`Issuer.hook_columns`): whole
tiles of every family's accumulator layout (WGMMA's 8 columns, mma.sync's 8 a warp along them) and a wide
gated product's gate and up runs a pair (`templates.gemm.wide.UNIT`)."""

ACCUMULATOR_COLUMNS = 8
"""The columns an MMA accumulator's register fragment holds together (mma.sync's n8, a warpgroup MMA's
8-column tiles): a slice of the accumulator takes whole fragments (`Issuer.sliced_columns`), so an fp32
staged chunk of 4 columns, whole TMA stores, is still none (`gemm.tiling.Tiles.staging_refusal`)."""


class RegisterHome(NamedTuple):
    """The register layouts a tile formed outside its products' accumulators lives in
    (`Issuer.prologue_home`): its tile's, its rows' and its columns' (None: its family's own, `tile_of`'s,
    `rows_of`' and `columns_of`' defaults), the rows it forms at once (None: its tile's whole) and the columns
    a slice of it takes whole (`Issuer.sliced_columns`)."""
    layout: plgpu_core.SomeLayout | None
    row: plgpu_core.SomeLayout | None
    column: plgpu_core.SomeLayout | None
    rows: int | None
    sliced_columns: int


_COMMITTED = _cache.untraced(contextvars.ContextVar("committed", default=0))
"""The product groups an asynchronous issuer has committed as a program traces (`committed`): a count traces
add to, whose differences across a walk's step are its groups (`commits`), its own value no trace's program
reads (`dew._cache.untraced`)."""


_PREDICATED = _cache.untraced(contextvars.ContextVar("predicated", default=0))
"""How many predicates a run decides products are issued under (`Issuer.issued_when`), one within another."""


_UNSURE = _cache.untraced(contextvars.ContextVar("unsure", default=0))
"""The product groups `_COMMITTED` counts that were committed under a predicate a run decides
(`_PREDICATED`), which a run may commit none of (`sure_commits`)."""


_ONCE_PREDICATED = _cache.untraced(contextvars.ContextVar("once_predicated", default=0))
"""The product groups committed under one predicate alone, none within it (`issued_one_of`'s cases' own)."""


_HERE = _cache.untraced(contextvars.ContextVar[tuple[list, ...]]("here", default=()))
"""The blocks counting the product groups committed in their own trace (`committed_here`), each its trace
and its count so far."""


def then_read(read: Callable, after: Callable | None) -> Callable:
    """`read`, then `after` of its value where given (`Issuer.summed_together`'s `then`)."""
    return read if after is None else lambda: after(read())


def committed() -> None:
    """One product group committed by an asynchronous issuer (a warpgroup MMA, which `Issuer.settled` waits
    on by groups): counted as the program traces, so a walk knows a step's groups (`commits`); a product
    reading shared memory asynchronously, so refused within `Family.staged_together` (`issuing`)."""
    issuing()
    _COMMITTED.set(_COMMITTED.get() + 1)
    if _PREDICATED.get():
        _UNSURE.set(_UNSURE.get() + 1)
    if _PREDICATED.get() == 1:
        _ONCE_PREDICATED.set(_ONCE_PREDICATED.get() + 1)
    if (blocks := _HERE.get()) and not _PREDICATED.get():
        here = jax_core.find_top_trace(())
        for block in blocks:
            if block[0] is here:
                block[1] += 1


def commits() -> int:
    """The product groups committed so far in this trace (`committed`): a walk's completion tokens, the
    difference across a step its groups."""
    return _COMMITTED.get()


def sure_commits() -> int:
    """The product groups `commits` counts that every run commits, none under a predicate a run decides
    (`predicated`): a wait leaving as many of them in flight as were committed after a group waits on that
    group, whichever predicated ones a run commits too, as groups complete in their order (a wait counting a
    predicated group a run skipped read the group before it unfinished)."""
    return _COMMITTED.get() - _UNSURE.get()


@contextlib.contextmanager
def committed_here() -> Iterator[Callable[[], int]]:
    """Within the block, the product groups committed in its own trace (`committed`), a count read by the
    callable it yields: none in a trace inside it (a branch's or a loop's, which a run may take none or many
    of; a scope's too, which runs once but traces apart) nor under a predicate a run decides
    (`predicated`), so every run of the block commits each it counts. A read of a product leaving that many
    groups in flight waits on the product's own (`Issuer.product_with`), where a declared count a branch
    committed fewer than read the product unfinished (row 10851)."""
    block = [jax_core.find_top_trace(()), 0]
    with _records.scoped(_HERE, (*_HERE.get(), block)):
        yield lambda: block[1]


def stored_view(ref):
    """`(stored, transposed)`: the block a view of a product's operand reads (`ref` itself, or the block a
    view read as its transpose stores, its last transform `.transpose((1, 0))`) and whether it reads it
    transposed."""
    transforms = ref.transforms if isinstance(ref, state_types.TransformedRef) else ()
    if transforms and isinstance(transforms[-1], state_types.TransposeTransform) and (
            transforms[-1].permutation == (1, 0)):
        return (state_types.TransformedRef(ref.ref, transforms[:-1]) if transforms[:-1] else ref.ref), True
    return ref, False


def _depths(ref, start: int, size: int, *, left: bool):
    """An operand's depths `[start, start + size)` of a product's contraction: a right operand's rows, a left
    operand's columns, the rows of the block a left operand read transposed stores (`stored_view`)."""
    span = pl.ds(start, size)
    if not left:
        return ref.at[span]
    stored, transposed = stored_view(ref)
    return stored.at[span].T if transposed else ref.at[:, span]


def predicated(issue: Callable):
    """`issue()`, its groups committed under a predicate a run decides, within any it is issued under
    (`sure_commits`)."""
    with _records.scoped(_PREDICATED, _PREDICATED.get() + 1):
        return issue()


def issued_in_place(issuing: jax.Array, acc, issue: Callable):
    """`acc` as `issue()`'s products write it in place under a branch on `issuing` (traced): an accumulator a
    ref holds (a warpgroup's, tensor memory), the value it returns no branch's (`Issuer.issued_when`)."""
    @pl.when(issuing)
    def _():
        predicated(issue)

    return acc


share_issues = derivatives.marked(derivative_kinds.Issued(), jnp.logical_not)
"""Whether a consumer's share issues its products, of whether it is `idle` (`Issuer.issued_unless`), through
its mark (`derivative_kinds.Issued`), its negation inlined as it lowers: the predicate a count of its
launch's work takes at the steps its launch states issue (`cost.Stated.issued`, row 14227)."""


@dataclasses.dataclass(frozen=True)
class Product:
    """A walk step's product declared as data (row 5368), which its family places (`Issuer.scored`,
    `Issuer.accumulating`, `Issuer.issuing`): `left @ right` into the program's accumulator `into`
    (`Family.scoped`'s `products`), its right operand a slot of stream `right` (read transposed where
    `transposed`, the keys of `Q Kᵀ`), its left the program's tile named `left` (the query's stage) or, where
    None, the one the consumer gives it each step (its weights); onto its accumulator across the walk
    (`accumulate`: the weighted values' sums) or fresh each step (the logits); and, `ahead`, issued a step
    before the step that reads it, its operands the program's own (the logits, whose right stream the walk
    then reads a step early, `Slots.following`). A register family issues each where the step reaches it; a
    family whose products a warp issues (`Issuer.places_on_role`, tcgen05's rows) issues them on that warp's
    role, a step ahead of the consumer that reads them (FlashAttention 4's structure)."""
    right: str
    into: str
    left: str | None = None
    transposed: bool = False
    accumulate: bool = False
    ahead: bool = False


class Issuer[Accumulator](abc.ABC):
    """An instruction family's issuer and accumulator home (design §6): its products (`product` into a fresh
    accumulator, `products`, `register_products` and `issued` in place, `settled`), the accumulator's home and
    its layouts (`layout`, `row`, `column`, which `zeros`, `full`, `iota`, `rows_of`, `columns_of`,
    `column_sums` and `as_row` read), how an operand reaches a product (`held`, `staged`), and the facts its
    instructions decide (row units, fragments, register costs). A `Family` composes it with a `Transport`.
    Generic in the accumulator its products issue into in place (`Accumulator`: a warpgroup accumulator ref,
    or a register array)."""

    name: ClassVar[str]
    """The family's name (`bundles.named`), which its refusals state."""

    rows: int

    role_rows: int
    """The rows a consumer role's products cover at least: one warpgroup's (wgmma's one MMA of 64 rows,
    mma.sync's four warps of 16 each)."""

    @property
    def atom_columns(self) -> int:
        """The columns its accumulator layout tiles a value in, which a tile's columns fill whole: mma.sync's
        warps along its columns (`specialized`), none finer elsewhere."""
        return 1

    @property
    def sliced_columns(self) -> int:
        """The columns a slice of its accumulator comes in whole: its register fragments'
        (`ACCUMULATOR_COLUMNS`) and its layout's atoms' (`atom_columns`): a staged chunk's
        (`gemm.tiling.Tiles.staging_refusal`) and a merged partial's span (`across.merge_spans`), which a
        layout casts to no tile otherwise (an 80-column span of mma.sync's 32-column atoms, row 14073)."""
        return math.lcm(ACCUMULATOR_COLUMNS, self.atom_columns)

    @property
    def walked_rows(self) -> int:
        """The rows a walked tile (a forward's keys) comes in whole multiples of: the products' rows, which a
        consumer's weights' product takes as its depth (wgmma's and the chunks' 64, mma.sync's 16); a family
        whose products a role issues takes its weights from tensor memory, a swizzle tile's 64 rows of a
        16-bit stream (`placed.Tcgen05Placed`)."""
        return self.rows

    @property
    def transposed_rows(self) -> int:
        """The rows a step of an operand its products read from registers transposed (a kernel gradient's
        `[rows, depth]` stage) takes at least: a role's (`role_rows`)."""
        return self.role_rows

    def specialized(self, rows: int, columns: int) -> Self:
        """The issuer for a consumer role's `rows` x `columns` share of a tile: itself, unless its layout
        arranges its warps by the share (mma.sync's)."""
        del rows, columns
        return self

    def takes_right(self, rows: int, columns: int) -> bool:
        """Whether its products take a right operand of `rows` (their depth) x `columns` from shared memory:
        any, unless they pad a narrow one in a tile of their own (`Tcgen05ChunksIssuer`)."""
        del rows, columns
        return True

    def relay_shape(self, rows: int, depth: int) -> tuple[int, ...]:
        """The shared-memory tile, `(rows, depth)` of the operand's dtype, staged at `relay_swizzle`, a
        consumer's register left operand of `rows` x `depth` (an accumulator's value a product reads) crosses
        on its way to the product's layout (`relaying`); `()` where it stays put."""
        del rows, depth
        return ()

    relay_swizzle = swizzling.UNSWIZZLED
    """The staging its relay tile is allocated at (`swizzling.staged`'s `swizzle`): plain unless its issuer
    states its own."""

    @property
    def rows_whole(self) -> bool:
        """Whether each warp of a consumer holds whole rows of its tiles, a row's reduction its own."""
        return True

    def row_shifted(self, tile, shift, *, period: int, interpret: bool) -> jax.Array:
        """`tile` (a register tile in the accumulator's layout, `tile_of`'s) with each row `i` holding row `i
        - shift`'s values within its `period`-row group, any value where that row leaves the group (a caller's
        mask), `shift` traced: read at a row offset in registers by the layout's own lane permutation (Mosaic
        GPU's `FragmentedArray.row_shifted`, a warp's shuffles), not through shared memory, whose shifted
        plain reads conflict on every bank (row 5305); interpreted, the tile's own rows gathered. A layout
        whose warps hold no whole groups of `period` rows takes none."""
        if interpret:
            rows = lax.broadcasted_iota(jnp.int32, tile.shape, 0)
            group = rows - rows % period
            taken = group + jnp.clip(rows % period - shift, 0, period - 1)
            return jnp.take_along_axis(tile, taken, axis=0)

        returned = plgpu.ShapeDtypeStruct(tile.shape, tile.dtype, layout=self.layout)
        return plgpu.inline_mgpu(arg_types=(self.layout, plgpu.Layout.WG_SPLAT(())), return_type=returned)(
            RowShifted(period))(tile, jnp.asarray(shift, jnp.int32))

    def entry_floor(self, tiles) -> int:
        """The least registers a thread a program issuing products into a consumer's fp32 `tiles` (each
        `(rows, columns, dtype)`, its accumulators among them) launches with (`resources.Launch.entry`). It
        binds at the kernel's entry register target, whatever its consumers' setmaxnreg raises them to after:
        the assembler compiles the products within the entry's share. None of the family's own (tcgen05's
        accumulators live in tensor memory)."""
        del tiles
        return 0

    def relaying(self, tile) -> Self:
        """The issuer whose register left operands relay through `tile`, a consumer's own plain
        shared-memory tile (`plain`) of `relay_shape`, read through its first `[rows, depth]`: itself where
        none do."""
        del tile
        return self

    staged_ordered: ClassVar[bool] = False
    """Whether a tile staged for its products (`Family.staged_together`) is stored with no barrier of its own:
    its products read shared memory asynchronously, so its family's publish fences the stores and ends on
    the warpgroup's barrier (`plgpu.commit_smem`), which orders them before any thread's read too
    (warpgroup MMA's, tcgen05's); not mma.sync's, whose consumers read the tile through their own loads."""

    scalars_whole: bool = False
    """Whether `scalar_registers` is a measured whole of a consumer thread's scalars, its addresses, indices
    and a select's predicates among them, which a launch's own scalar terms do not add to (mma.sync's)."""

    def scalar_registers(self, addressed=()) -> int:
        """The registers a consumer thread holds beside its tiles that its launch states: its addresses into
        the shared tiles it reads and writes through registers (`addressed`, each `(shape, dtype)`,
        `resources.addresses`). Its other scalars (indices, the walk's carry, a select's predicates) no
        constant states where its products read shared memory (warpgroup MMA's, tcgen05's): the derivations
        hold without one, and the model they sit in misses ptxas by up to a hundred registers either way (row
        7095)."""
        return resources.addresses(addressed)

    operands_in_registers: bool
    """Whether a product reads its operands from registers a consumer loads them into (mma.sync's), where
    warpgroup MMA reads both from shared memory."""

    in_flight: int = 0
    """The steps whose products a walk keeps running past their step (`walk`'s `in_flight`), each holding its
    stage: none where products are synchronous; one where they run asynchronously (CUTLASS's sm90
    `K_PIPE_MMAS`), a step's issue overlapping the previous step's products; none for register-A products a
    family retires (`retires_register_products`)."""

    retires_register_products: bool = False
    """Whether `register_products` retires each part's product as it issues it, so no register-A product runs
    past its issue where products run asynchronously and read operand A from registers until their group
    retires (warpgroup MMA's), registers the walk's next step then writes (row 5416). A register model prices
    its register-A products one at a time, none overlapping what the walk forms after them."""

    read_out_issue: float = 1.0
    """The cycles a consumer warp waits between its epilogue's issues as it reads its tile out (`pricing.
    SplitWalk.finished`): one where each scheduler issues the epilogue's work every cycle, as its device's
    rates price it, its values in registers as the products leave them; more where each chunk waits on its
    own read."""

    products_overlap: bool
    """Whether a warpgroup's products run asynchronously, an issued product's accumulator held while the
    program goes on (warpgroup MMA's), where each mma.sync product completes before the next: a launch's
    products issued in turn hold their accumulators at once on the one, one at a time on the other."""

    def shared_reads(self, rows: int) -> tuple[int, int]:
        """The times a consumer's products of `rows` rows read a step's left block (its rows' share) and its
        right block from shared memory: an issuer reading its operands into registers loads each fragment
        once a warp holding it (`lhs_copies`, `rhs_copies`, reused across the products that read it); one
        reading them by descriptor (warpgroup MMA's, tcgen05's) reads the left block once and the right once
        an instruction of its `rows` (a 128-row consumer's two m64 warpgroup MMAs read it twice)."""
        if self.operands_in_registers:
            return self.lhs_copies, self.rhs_copies
        return 1, -(-rows // self.rows)

    @property
    def lhs_copies(self) -> int:
        """The warps of a role each holding the left operand's fragment for the same rows (mma.sync's warps
        along a tile's columns, JAX's `MMALayouts`' `lhs` replicated over them): one, unless replicated."""
        return 1

    @property
    def rhs_copies(self) -> int:
        """The warps of a role each holding the right operand's fragment for the same columns (mma.sync's
        warps along a tile's rows, JAX's `MMALayouts`' `rhs` replicated over them): one, unless replicated."""
        return 1

    def for_dtype(self, dtype) -> Self:
        """The issuer its products use for operands of `dtype`, whose instruction depths their model reads."""
        del dtype
        return self

    operand_steps_ahead: int = 0
    """The instruction slices loaded before the slice being consumed finishes."""

    def operand_live_depth(self, depth: int, loaded: int, *, retained: bool = False,
                           transposed: bool = False) -> int:
        """An operand's live depth (`loaded` its granule at its storage orientation, `transposed` where its
        rows are its depth, `rhs_fragment_depth`): a retained value keeps its loaded granule and instruction
        lookahead; a granule of several instructions that another granule of the product follows (`loaded`
        short of its `depth`) its whole granule, loaded ahead of the later one's first product while the last
        slice of the one before is in flight; otherwise only its consumed slices within that granule, as a
        product's one granule at its whole depth holds."""
        del transposed
        consumed = (1 + self.operand_steps_ahead) * self.fragment_depth(depth)
        if retained:
            return min(depth, max(loaded, consumed))
        return loaded if depth > loaded > self.fragment_depth(depth) else min(loaded, consumed)

    def fragment_depth(self, depth: int) -> int:
        """The depth consumed by one instruction: the step's where its issuer does not split products."""
        return depth

    def fed_columns(self, rows: int, columns: int) -> int:
        """The columns of a right operand's fragments live at once in a product of `rows` rows where each load
        takes one instruction's depth of `columns` and no later product reads it
        (`resources.operand_fragments`): every one, unless each fragment feeds one instruction, whose loads
        then feed them a few at a time."""
        del rows
        return columns

    def rhs_fragment_depth(self, depth: int, *, transposed: bool = False, swizzle: int | None = None) -> int:
        """The right operand's loaded depth at its storage orientation and swizzle (bytes). The model's
        `operand_live_depth` reads which slices of that granule stay live."""
        del transposed, swizzle
        return self.fragment_depth(depth)

    def lhs_fragment_depth(self, depth: int, *, swizzle: int | None = None) -> int:
        """The left operand's load granule at its stage's swizzle (bytes; the family's default where None)."""
        del swizzle
        return depth

    widest_product: int | None = None
    """The most columns one product spans (warpgroup MMA's 256, wgmma's widest N), which a tile's columns
    are at most; None where a tile's columns are many products' (mma.sync's 8 each), held by its
    registers alone (`resources.tile_registers`)."""

    def holds_columns(self, columns: int) -> bool:
        """Whether a tile `columns` wide is one this family issues: any width its products and accumulator
        turns take; a family issuing its whole tile as one product, none past that product
        (`mosaic_sm100.Tcgen05Rings64`). The one width rule every tile meets as it is made
        (`gemm.tiling.Tiles`): a derived one, a pinned or stored one, and a direct product's or gradient's."""
        del columns
        return True

    takes_tf32: bool = False
    """Whether its products take fp32 operands, as TF32 (warpgroup MMA's kind::tf32: Mosaic's wgmma issues
    fp32 shared-memory operands so; mma.sync's m16n8k8.tf32, the fork's from 0.12.0.1.post42); where not, a
    template splits fp32 operands into bf16 parts instead."""

    fp8_formats: tuple = ()
    """The 8-bit float formats its products take (`product_modes.eight`), both operands read K-major as
    Hopper's warpgroup MMA reads them: PTX's e4m3 and e5m2 on warpgroup MMA and tcgen05; none on mma.sync,
    whose FP8 forms (Ada's, consumer Blackwell's) no bundle of Dew's runs yet (row 3620)."""

    block_formats: tuple = ()
    """The operand formats its block-scaled products take, each block of their depth scaled in the
    instruction (an MX or NVFP4 product's, `scaled_products`): tcgen05's (kind::mxf8f6f4's e4m3 and e5m2,
    kind::mxf4nvf4's e2m1); none on any other family (row 4519)."""

    def scaled_products(self, acc, lhs, rhs, scales: tuple):
        """`products` of block-scaled operands (`block_formats`), `scales` the step's two scale slots."""
        raise NotImplementedError(f"{self.name}'s products take no block scales")

    def first_fragments(self, lhs, rhs):
        """The fragments `products(acc, lhs, rhs)` reads first from its operands' slots, read now: what a walk
        prefetches of a step's slots under the step before's last products (`products_across`,
        `Transport.prefetches_fragments`)."""
        raise NotImplementedError(f"{self.name} prefetches no fragments")

    def products_across(self, acc, lhs, rhs, prefetched, boundary: Callable):
        """`products(acc, lhs, rhs)` from its `prefetched` first fragments (`first_fragments`), `boundary()`
        called once before its last product issues, which waits for the next step's slots and returns their
        first fragments: `(acc, next_prefetched)`, the next step's first loads under this step's last product
        (`emit_pipeline`'s `prefetch`, CUTLASS's multistage order across a step)."""
        raise NotImplementedError(f"{self.name} prefetches no fragments")

    transposes_tf32: bool = False
    """Whether its TF32 products take an operand read transposed (`takes_tf32`): mma.sync's, whose threads
    load each fragment's elements themselves; not warpgroup MMA's ('Only f16 WGMMA supports transposes'), so
    a product of transposed fp32 operands there takes bf16 parts."""

    rounds_tf32: bool = False
    """Whether its TF32 products round each fp32 operand to TF32 first (`takes_tf32`; `cvt.rna.tf32.f32`, to
    nearest, a tie away from zero): mma.sync's, the fork's lane-level `mma` rounding it (`_rounded_to_tf32`);
    else the instruction reads the fp32 operand as TF32 itself (warpgroup MMA's)."""

    takes_prologue_tiles: bool = True
    """Whether its kernels lower a prologue over a side operand's tile (a SwiGLU gate's): mma.sync's do not
    (a kernel gradient's 'layout casts are unsatisfiable', and a forward's 64 x 192 x 32 spilled at its
    launch's cap where it held none at a lower one), such a call not its launch's."""

    accumulator_rows: int | None = None
    """The rows of a consumer's accumulator its products issue into, where the family fixes them (tcgen05's
    M on one CTA); None where a tile takes any whole roles of rows."""

    operand_dtypes: tuple | None = None
    """The 16-bit dtypes its products multiply where not every one (a v5e's MXU, bf16 alone)."""

    def side_tile(self, ref, held_axes: tuple):
        """A side operand's staged tile or vector (`ref`, along `held_axes`) read for an epilogue beside its
        accumulator: as its loads lay it out (a warpgroup's inferred from the accumulator's use)."""
        del held_axes
        return ref[...]

    def held_area(self, consumers: int) -> int | None:
        """The fp32 accumulator elements `consumers` consumers hold where scratch memory rather than registers
        bounds them (`resources.held_area`: a TPU core's VMEM, tcgen05's tensor memory); None where registers
        do."""
        return None

    def value_scratch(self, blocks: dict, outputs: tuple, *, summed: tuple = (), held: tuple = ()) -> tuple:
        """The `(shape, dtype)` stand-ins of the values it keeps in scratch memory beside a program's
        allocations (`gemm.allocations.Allocations.scope`): its operand `blocks` held once more, its
        `outputs`' accumulators carried as values, `summed` the outputs a launch sums its products into in
        place, `held` the accumulators a persistent launch holds in scratch memory itself (`Family.persist`'s
        `accumulators`): none where they live in registers."""
        del blocks, outputs, summed, held
        return ()
    issues_in_consumers: bool = True
    """Whether a walk's step runs in the consumer that issues its products, so it can prepare their operands
    first (a prologue's rewrite, a kernel gradient's zeroed neighbouring rows, an exactly summed step's own
    product); where not (tcgen05's: one warp issues them), a call needing that is no template's launch there.
    """

    product_control: int = 0
    """The registers a consumer thread keeps beside its walk's control (`resources.CONTROL_REGISTERS`) for the
    products' state the issuer holds itself: none where a product's accumulator is the walk's own registers;
    tcgen05's chunks' tensor-memory address a width, its staged left tile's and its commit barrier's phase
    (`Tcgen05ChunksIssuer.product_control`)."""

    takes_register_left: bool = True
    """Whether its product takes its left operand from a consumer's registers (`register_products`: wgmma's
    RS form, mma.sync's fragments); a family without it takes a register value staged into a shared tile
    first (`staged`, tcgen05's issuers)."""

    takes_pairs: bool = True
    """Whether a launch on it takes a paired product whole, its model pricing the second accumulator beside
    the first (`column_registers`: in a consumer's registers, or tcgen05's, whose accumulators stay in tensor
    memory side by side, read out a chunk of each at once); where not, its two products run apart."""

    rewrites_in_persist: bool = False
    """Whether its persistent walk rewrites a step's slots in a role of its own before the products read them
    (`persist`'s `prepared`: a kernel gradient's neighbouring groups' rows zeroed, in `rewriting`'s
    layouts), its consumers issuing no product a rewrite could precede."""

    rewrite_producer: int | None = None
    """The registers its producer warpgroup holds where it rewrites each step's slots behind its loads for
    consumers that issue the products (`persist`'s `prepared`, `rings.loads_rewritten`): a launch so rewriting
    lowers its producer no further (`roles`' floor); None where its producer rewrites none."""

    @property
    def rewriting(self) -> "Issuer":
        """The issuer whose layouts a rewrite of a step's slots reads their tiles in: its own."""
        return self

    sums_in_persist: bool = False
    """Whether its persistent walk sums an exactly summed launch's steps a window at a time itself
    (`persist`'s `summed`), each window's products in an accumulator of their own promoted into the running
    sum by an IEEE add: a step then needs no consumer issuing its products (`summed_apart`)."""

    takes_exact_sums: bool = True
    """Whether it sums an exactly summed launch's steps exactly at all (in its persist or its walk): a 64-row
    tcgen05 tile's half-lane accumulators hold no running sums (`mosaic_sm100.Tcgen05Rings64`)."""

    serial_sums: bool = False
    """Whether an exactly summed walk outside its persist (no `sums_in_persist`) waits on each step's products
    before adding their partial into its running sum in fp32 (`mosaic_gpu._walked_products`), its step priced
    as its products waited on, then the add (`pricing.step_seconds`'s `summed`). Stated only where a
    measurement shows it: elsewhere an exactly summed step is priced as its tensor-core sums' step."""

    def tensor_columns(self, columns: int, accumulators: int, summed: bool = False) -> int:
        """The tensor memory columns a program's `accumulators` fp32 accumulators of `columns` columns each
        take (`targets.GpuTarget.tmem_columns` bounds them), exactly summed (`summed`, its windows'
        partials beside the running sums) or not: none where its consumers hold them in registers."""
        del columns, accumulators, summed
        return 0

    def stream_tensor_columns(self, blocks: dict, stages: int) -> int:
        """The tensor memory columns its streams of `blocks` (`streams`') take at `stages` beside its
        accumulators (tcgen05's block-scale rings, each slot's scales copied there): none where no stream
        keeps tensor memory."""
        del blocks, stages
        return 0

    def column_registers(self, columns: int, dtype) -> int:
        """The registers a consumer thread holds for a vector of `columns` entries of `dtype` in the
        accumulator's column layout (`column`), broadcast over its rows: its share as JAX lays the vector
        out (`resources.vector_registers`), which a register model prices (a hook's, a template's per-row
        statistics; ptxas held an fp32 column vector's epilogue in more registers than a row vector's)."""
        return resources.vector_registers(self.column, columns, dtype)

    def row_registers(self, rows: int, dtype) -> int:
        """The registers a consumer thread holds for a vector of `rows` entries of `dtype` in the
        accumulator's row layout (`row`), broadcast over its columns: its share as JAX lays the vector out
        (`resources.vector_registers`; the fast attention backward's dQ consumer's fp32 row vectors)."""
        return resources.vector_registers(self.row, rows, dtype)

    def narrowest_columns(self, dtype) -> int:
        """The fewest columns a staged operand block of `dtype` takes: a row of the narrowest swizzle
        (`NARROWEST_SWIZZLE_BYTES`), 16 bf16 columns, which both families' products read (wgmma's N in
        eights, mma.sync's n of 8 twice through ldmatrix). A template splitting its columns finer than its
        stores' `column_unit` to fill the multiprocessors (the recurrence's value blocks) steps by it."""
        return self.narrowest_depth(dtype)

    def narrowest_depth(self, dtype) -> int:
        """The fewest columns of `dtype` a staged block takes where a product contracts over them (its
        depth): a row of the narrowest swizzle (`NARROWEST_SWIZZLE_BYTES`), 16 bf16 columns, every family's
        products' depth (wgmma's and tcgen05's K of 16, mma.sync's k of 16). A family whose products split
        their N columns between lane groups (tcgen05's `narrowest_columns`) splits no depth."""
        return swizzling.swizzle_columns(dtype, swizzling.NARROWEST_SWIZZLE_BYTES)

    @property
    @abc.abstractmethod
    def layout(self) -> plgpu_core.SomeLayout:
        """The accumulator's register layout, which its layout members (`zeros` to `as_row`) read."""

    @property
    @abc.abstractmethod
    def row(self) -> plgpu_core.SomeLayout:
        """A row vector's layout: the accumulator's reduced over its columns."""

    @property
    @abc.abstractmethod
    def column(self) -> plgpu_core.SomeLayout:
        """A column vector's layout: the accumulator's reduced over its rows."""

    @property
    def prologue_home(self) -> "RegisterHome":
        """Where a tile formed before its walk's products lives in registers (a forward's staged query
        prologue, `attention_mosaic_forward._prologued`): its family's own layouts (a TPU core's, which holds
        none, as a GPU accumulator's), a tile whole. A home whose accumulators live in tensor memory forms it
        in a register layout of its own (`placed.Tcgen05Placed`'s)."""
        return RegisterHome(None, None, None, None, self.sliced_columns)

    def right_swizzle(self, dtype, columns: int) -> int:
        """The widest swizzle, in bytes, a product's right operand of `columns` columns of `dtype` may be
        staged at: the one its rows fill (`resources.widest_swizzle`)."""
        from dew.nn.kernels.templates import resources

        return resources.widest_swizzle(dtype, columns)

    def product_scratch(self, consumers: int, widths: tuple[int, ...], lefts: tuple = (),
                        ahead: tuple[int, ...] = (), sums: tuple[int, ...] = (),
                        together: tuple[int, ...] = (), tmem_limit: int | None = None) -> tuple | dict:
        """The memory a program's products take where the issuer keeps each product's accumulator itself
        (tcgen05's chunks: tensor memory of each product width in `widths` and a tensor-core barrier, a
        consumer role each), and stages a register left operand of each `(depth, dtype)` in `lefts` where it
        takes none in registers (`takes_register_left`: a shared tile a role), allocated at the program's
        scope, as a role's own scope may not allocate (Mosaic GPU's thread-collective allocations wait for
        every warpgroup); none where its products need none. A product of each width in `ahead` a role issues
        a step before it reads it (`issued_ahead`) takes two accumulators and a barrier each; a walk's sums of
        each width in `sums` an accumulator of the issuer's across the walk (`accumulated`), a role each,
        where it keeps them so; groups of `together`'s widths a role sums together (`summed_together`) an
        accumulator each where the issuer awaits them as one."""
        del consumers, widths, lefts, ahead, sums, together, tmem_limit
        return ()

    def keeps_sums(self, width: int) -> bool:
        """Whether a walk's sums `width` columns wide stay in the issuer's own memory across the walk
        (`product_scratch`'s `sums`, `accumulated`), carried in no register: none of a register home's."""
        del width
        return False

    def corrects(self, consumers: int, tmem_columns: int, tmem_limit: int) -> bool:
        """Whether a launch of `consumers` rescales its kept sums on a warpgroup of their own
        (`corrections.CORRECTION`), its products' `tmem_columns` of `tmem_limit`: none of a home whose sums
        no other warpgroup reaches (a register home's)."""
        del consumers, tmem_columns, tmem_limit
        return False

    issues_ahead: bool = False
    """Whether a role issues a product into an accumulator of its own a step before it reads it
    (`issued_ahead`, `taken`), the walk's next logits running while its softmax does: tcgen05's chunks (row
    5368); wgmma's, two register accumulators across the walk (`ahead_scoped`)."""

    def ahead_scoped[T](self, shape: tuple[int, int], walk: Callable[[], T]) -> T:
        """`walk()`, the role's two accumulators of `shape` for its products `issued_ahead` scoped across it:
        none here where the program's product scratch holds them (tcgen05's, `product_scratch`'s `ahead`)."""
        del shape
        return walk()

    def issued_ahead(self, lhs, rhs, shape: tuple[int, int], buffer) -> None:
        """`lhs @ rhs` of `shape` issued into the building role's accumulator `buffer` (0 or 1, traced) of
        the products it reads a step later (`product_scratch`'s `ahead`), unawaited (`taken`)."""
        raise NotImplementedError(f"{self.name} issues no product ahead of its read")

    def taken(self, shape: tuple[int, int], buffer, *, pending: int, first) -> jax.Array:
        """The product of `shape` `issued_ahead` into accumulator `buffer`, awaited, its value: an issuer
        awaiting its products by their count in flight (wgmma's groups, retired in order) leaves `pending`
        of the groups committed after it in flight, none where `first` (its walk's first step issued it, no
        group after it)."""
        raise NotImplementedError(f"{self.name} issues no product ahead of its read")

    addresses_threads: bool = True
    """Whether a body may address its threads (`plgpu.inline_mgpu`, warp shuffles); where not (a TPU core's
    vector units), a template takes the whole-tile form it takes for the Mosaic GPU interpreter too."""

    def fenced[T](self, values: T, interpret: bool) -> T:
        """`values` computed as written, none of them reassociated with what follows (a scale kept before
        the add after it): `lax.optimization_barrier`'s fence, which an interpreted program's XLA keeps."""
        del interpret
        return lax.optimization_barrier(values)

    places_on_role: bool = False
    """Whether its products are issued by a role of their own (`issuing`, `Family.scheduled`'s `issuer`), a
    step ahead of the consumers that read their results and give them their left operands (`scored`,
    `accumulating`), rather than by the consumers inline: tcgen05's rows, FlashAttention 4's product warp."""

    rescales_kept: bool = False
    """Whether a walk's sums its issuer keeps in its own memory (`keeps_sums`) take a step's factor there, an
    inference walk's among them (tcgen05's rows, a row a lane, a block of its columns at a time); else only a
    walk whose sums take no factor keeps them (the training walk's split sums, tcgen05's chunks)."""

    rescale_columns: int | None = None
    """The kept sums' columns an in-place rescale takes at once (`corrections.rescaled`): a block where a
    thread holds its rows' columns beside a step's other values (tcgen05's rows), None where the whole tile
    is read and stored at once (tcgen05's chunks, whose tile's columns are no column slice of it)."""

    rewalks: bool = True
    """Whether its program takes the fold's masked natural rewalk in place (`algebra.walked_launches`'
    `in_place`, its outputs' rows written where a flag keeps them); else the rewalk runs on the device's
    register family (`Tiles.relaunch_family`)."""

    def scored(self, declared: Product, lhs, index, slots, shape: tuple[int, int], *, pending: int
               ) -> jax.Array:
        """Step `index`'s value of the fresh product `declared` (`left @ right`, issued `ahead`: the logits)
        of `shape`, its left `lhs`: issued into one of the consumer's two accumulators by the step before it,
        or by itself where it is its range's first (`Slots.opened`), awaited and read, `pending` of the
        products the step before committed after it left in flight (`taken`); then the next step's issued
        into the other (`Slots.following`), which runs under this one's softmax (`issued_ahead`, tcgen05's
        chunks, wgmma's). A family placing its products on a role reads the result its issuer signals
        (`places_on_role`)."""
        buffer = lax.rem(index, 2)

        def issue(right, at) -> None:
            self.issued_ahead(lhs, right.transpose((1, 0)) if declared.transposed else right, shape, at)

        pl.when(slots.first)(lambda: issue(slots.opened(declared.right), buffer))
        value = self.taken(shape, buffer, pending=pending, first=slots.first)
        pl.when(slots.more)(lambda: issue(slots.following(declared.right), 1 - buffer))
        return value

    def accumulating(self, declared: Product | None, slots, inline: Callable) -> Callable:
        """The step's `algebra.Keys.accumulate` for the product `declared` whose left the consumer gives (its
        weights onto the values' sums): `inline`, the consumer's own issue, on a register family; a family
        placing its products on a role (`places_on_role`) takes the weights and the step's factor and gives
        them to its issuer (`slots` the step's place)."""
        del declared, slots
        return inline

    def issuing(self, streams, products: Sequence[Product], lo, hi, *, first, lefts: Sequence[Mapping],
                ready: Sequence, reaches: Sequence[tuple] | None = None) -> None:
        """The issuing role's walk of steps `lo` to `hi` (the streams' steps counted from `first`): each of
        `products` issued as its consumer's walk reads it (`places_on_role`), its left operands the program's
        tiles `lefts` names (one a consumer) once `ready` are done, each consumer's at its `reaches`."""
        del streams, products, lo, hi, first, lefts, ready, reaches
        raise NotImplementedError(f"{self.name}'s consumers issue their own products")

    def product_columns(self, products: tuple | None) -> int:
        """The tensor-memory columns `Family.scoped`'s `products` take (`product_scratch`'s): none where the
        issuer keeps no accumulator there."""
        del products
        return 0

    def product_shared(self, scratch) -> tuple:
        """Of a program's product scratch (`product_scratch`'s), what a multiprocessor's shared memory holds:
        all of it, but what the issuer keeps in tensor memory."""
        return tuple(jax.tree.leaves(scratch))

    @contextlib.contextmanager
    def products_in(self, refs):
        """Within the block, the program's product scratch (`product_scratch`'s, scoped) its products take."""
        del refs
        yield

    def product_held(self, products: tuple | None) -> tuple:
        """What `Family.scoped`'s `products` (`(consumers, widths, lefts)`) hold in shared memory
        (`product_shared` of `product_scratch`): a launch's account of them, the tuple its scope takes."""
        return () if products is None else self.product_shared(self.product_scratch(*products))

    def product_addresses(self, products: tuple | None) -> int:
        """The unaligned shared-memory words `Family.scoped`'s `products` keep beside what they hold
        (`resources.Scope.addresses`): none, but where the issuer keeps its products in tensor memory, whose
        allocation keeps its address in one (`resources.TMEM_ADDRESS_BYTES`)."""
        del products
        return 0

    def summed(self, shape: tuple[int, int], issue) -> jax.Array:
        """`issue(acc) -> acc` issuing products in place (`products`) into a fresh fp32 accumulator of
        `shape` (zero), its value once they are done: a register accumulator's, which a family whose
        accumulator is a ref scopes (wgmma's)."""
        return issue(self.zeros(shape))

    def summed_together(self, shapes: tuple[tuple[int, int], ...], issues: tuple, *, apart: bool = False,
                        then: tuple[Callable | None, ...] | None = None) -> tuple[Callable, ...]:
        """Groups of products none of which reads another's sum, each `issues[i](acc) -> acc` into a fresh
        fp32 accumulator of `shapes[i]`: a reader of each group's value, `then[i]` of it where given (any
        tree), which its caller calls where it uses it, so no more sums are held in registers at once than
        it reads together. Where the issuer awaits its products (tensor memory's), every group is issued
        before any is awaited, one wait for them all, and a reader reads its group's accumulator
        (`Tcgen05ChunksIssuer`'s); where it reads them as each completes (a warpgroup MMA's), every group is
        issued, each read in turn as its own completes, `then[i]` run on it while the later groups run on
        (`WgmmaIssuer`'s: a backward's weights made while its value products run, row 10734); `apart`, each
        group's products awaited before the next group issues, as groups that stage their operands into
        shared tiles need (a group's staging would overwrite a tile another group's product in flight
        reads). Elsewhere a reader sums its group where it is read (`summed`), then `then[i]` of it, in the
        caller's order, each group done before the next."""
        del apart
        after = (None,) * len(shapes) if then is None else then
        return tuple(then_read(functools.partial(self.summed, shape, issue), each)
                     for shape, issue, each in zip(shapes, issues, after, strict=True))

    def _updated(self, acc: Accumulator, update: Callable, interpret: bool) -> Accumulator:
        """Transform an accumulator in its own storage, after any asynchronous reads have finished."""
        return update(acc)

    def added_into(self, acc: Accumulator, value: jax.Array, interpret: bool) -> Accumulator:
        """Add a restored fp32 partial to a carried accumulator."""
        return self._updated(acc, lambda previous: previous + value, interpret)

    def written(self, smem, value: jax.Array, *, optimized: bool = True, ordered: bool = False) -> None:
        """`value`, a tile in the issuer's register layout, written to the shared buffer `smem` in its dtype
        (an output's staging): by an optimized transfer where the layout takes one and `optimized`, else as
        it lies; `ordered`, taking no store barrier of its own, its caller's ordering every other access of
        `smem` around it (`stores.written`)."""
        written(smem, value, ordered=ordered, optimized=optimized)

    def chunk_columns(self, columns: int) -> int:
        """The columns of a tile's accumulator a consumer holds in registers at once (`chunks`): all of them,
        where the issuer accumulates in registers or in a ref its walk reads out whole."""
        return columns

    def hook_columns(self, columns: int) -> int:
        """The columns of a tile's accumulator an epilogue's hook takes at once (`chunks`' `columns`, the
        hook's temporaries one chunk's, as `pricing.epilogue_registers` counts them): its read-out chunk
        (`chunk_columns`) where the issuer reads out no fewer."""
        return self.chunk_columns(columns)

    def shared_chunk(self, columns: int, held: int) -> int:
        """The columns of a `columns`-wide tile's accumulators a consumer reads out at once where a hook
        holds `held` fp32 tiles of each chunk beside each other (its accumulators and its side tiles of the
        tile's shape, `gemm.pricing.hook_stagings`): its read-out chunk (`chunk_columns`), whatever it holds,
        where its accumulators are in registers whole or read out so."""
        del held
        return self.chunk_columns(columns)

    def chunks(self, accumulators: tuple, columns: int | None = None) -> Iterator[tuple[int, tuple]]:
        """A tile's accumulators (its walk's) as its consumer reads them out: `(first_column, values)` a chunk
        of `chunk_columns` columns each, `values` each accumulator's, each chunk's load issued as it is taken,
        after the consumer is done with the chunk before (the live set one chunk's, as the register model
        counts it): the accumulators themselves, one chunk, where the walk returns their values; `columns` of
        them a chunk where given (`hook_columns`), each a selection of the registers holding them in their own
        layout (Mosaic GPU's tiled slices), the accumulators live whole."""
        width = accumulators[0].shape[1]
        if columns is None or columns >= width:
            yield 0, accumulators
            return
        for first in range(0, width, columns):
            yield first, tuple(acc[:, first:first + columns] for acc in accumulators)

    def rolled_chunks(self, accumulators: tuple, columns: int | None = None) -> tuple[int, int] | None:
        """`chunks`' count and their columns where its consumer reads them out in a loop, each at a traced
        first column (`read`), one chunk's code in place of each chunk's: None where it reads them unrolled,
        its accumulators in registers (a fragment no traced column slices) or one chunk."""
        del accumulators, columns
        return None

    def started(self, shapes: tuple, initial: tuple | None = None) -> tuple[jax.Array, ...]:
        """Register accumulators of `shapes` as a walk starts: their `initial` values, zero where None."""
        initial = (None,) * len(shapes) if initial is None else initial
        return tuple(self.zeros(shape) if value is None else value
                     for shape, value in zip(shapes, initial, strict=True))

    def accumulated[C](self, segments, start: C, shapes: tuple, interpret: bool, initial: tuple | None = None
                       ) -> tuple[C, tuple[jax.Array, ...]]:
        """A walk of `segments` (`Loop`s) in turn, with the family's accumulators of `shapes` held across it
        from their `initial` values (`walk`): in registers, the walk's loop carrying them (mma.sync's), unless
        the issuer's home is a ref it scopes (wgmma's)."""
        del interpret
        both = (start, self.started(shapes, initial))
        for loop in segments:
            both = lax.fori_loop(loop.lo, loop.hi, lambda index, both, step=loop.step: step(index, *both),
                                 both)
            if loop.finish is not None:
                both = loop.finish(*both)
            if loop.then is not None:
                loop.then()
        return both

    def held(self, ref: Ref) -> Operand:
        """An operand every step reads (`ref`, in shared memory) where the family keeps it: in shared memory,
        which its products read, not beside every loop carry."""
        return ref

    def stored_row(self, vector: jax.Array, smem) -> jax.Array:
        """`vector` `[rows]` in the layout the epilogue's `stored` callback reads: unchanged where the family
        scales in place, or relayed through `smem` where its sums live in tensor memory (`placed.py`)."""
        del smem
        return vector

    @abc.abstractmethod
    def product_with[T](self, lhs, rhs, shape: tuple[int, int], between: Callable[[], T]
                        ) -> tuple[T, jax.Array]:
        """`lhs @ rhs` into a fresh fp32 accumulator of `shape`, running `between()` while the product runs
        and returning `(between(), product)` out of the accumulator's scope (`WgmmaIssuer`): the product read
        once at most the groups `between()` committed in its own trace are in flight (`committed_here`), so
        those run on past it; a synchronous issuer's done as it is issued."""

    def product(self, lhs, rhs, shape: tuple[int, int]) -> jax.Array:
        """`lhs @ rhs` into a fresh fp32 accumulator of `shape` (`product_with` with no overlapped work)."""
        return self.product_with(lhs, rhs, shape, lambda: None)[1]

    def registers_product(self, lhs: jax.Array, rhs) -> jax.Array:
        """`lhs @ rhs` into a fresh fp32 accumulator, `lhs` in registers (16-bit), its value."""
        return self.summed((lhs.shape[0], rhs.shape[1]), lambda acc: self.register_products(acc, (lhs,), rhs))

    sums_in_windows: bool = False
    """Whether an exactly summed walk's partial may span several steps before its add into the running sum
    (`summed_window`): an accumulator carried as a value across a window's steps (mma.sync's), or a turn of
    tensor memory its epilogue promotes a window at a time (tcgen05's); where not (warpgroup MMA's), each
    step's partial is added apart."""

    def summed_window(self, block_k: int) -> int:
        """The steps of `block_k` depths an exactly summed kernel gradient's partial covers before it is
        added into the running sum (`gemm.mosaic_tgmm._walked_gradient`): `product.SUMMED_DEPTH` of them,
        its truncating in-order adds no deeper than a promoted FP8 product's step, where its family sums in
        windows (`sums_in_windows`); one, each step's partial apart, otherwise."""
        return max(1, product.SUMMED_DEPTH // block_k) if self.sums_in_windows else 1

    def summed_apart(self, running: jax.Array, lhs, rhs, scale: Callable | None = None
                     ) -> jax.Array:
        """`running` plus `lhs @ rhs` summed apart (exact sums, `templates.product.promoted`): the step's own
        fp32 sum of its products, scaled by `scale(start, columns, partial)` where given (its columns' scaling
        of the partial from `start`, which takes the partial so it can order its scales to keep the
        intermediate normal: a blockwise-scaled FP8 product's, `mosaic_gpu.gmm`'s `step_scales`, row 13257),
        added into `running` by an IEEE add."""
        rows, columns = running.shape
        fresh = self.product(lhs, rhs, (rows, columns))
        return running + (fresh if scale is None else scale(0, columns, fresh))

    @abc.abstractmethod
    def products(self, acc: Accumulator, lhs, rhs, *, accumulate: bool = True,
                 support: Support | None = None) -> Accumulator:
        """`acc` with `lhs @ rhs` issued into it in place, both operands in shared memory (a GEMM's step);
        unless `accumulate`, the accumulator started from zero (a walk's own fresh product, `read` once
        done); of `support`'s terms alone where given, which only an issuer whose instructions each take a
        tile of their own (`term_tile`) issues, its others refusing it (`whole_products`)."""

    @property
    def term_tile(self) -> tuple[int, int] | None:
        """The tile of a product's outputs each of its instructions takes, rows by columns, every thread's
        share of it issued together, so an instruction skipped is skipped for every thread alike (`products`'
        `support`); None where its instructions take the whole product at once (a warpgroup's, a CTA's)."""
        return None

    def issued_unless(self, idle: jax.Array, acc, issue: Callable):
        """`issue()`'s accumulator, its products issued only where `idle` (traced, one value across the
        issuing warpgroup) is false: `acc` as it was where true. A consumer whose share of a tile's rows lies
        outside its group multiplies nothing (row 5623), whatever form its products take: a stage's
        (`products`), a prologue's registers' (`register_products`) or an exact sum's (`summed_apart`, row
        7139). A value accumulator's (mma.sync's, a running sum's, an interpreted walk's) by a branch on
        `idle`; an issuer whose accumulator is a place its instructions write states its own (`WgmmaIssuer`).
        The walk's ring waits and releases are its own, outside it. The predicate is marked (`share_issues`),
        so a count of the launch's work takes what it guards at the steps whose share issues, which the launch
        states (`cost.Stated.issued`)."""
        return self.issued_when(share_issues(idle), acc, issue)

    bound_registers: int = 0
    """The registers a consumer thread holds beside its tile where its products take a row bound (`bounded`):
    none where its instructions take none."""

    def side_bytes(self, dtype) -> int:
        """The bytes a register holds a value of an epilogue's `[rows, columns]` side tile of `dtype` in, as
        `side_tile` loads it: its own width in Mosaic GPU's fragmented arrays (a bf16 tile two values a
        register: an H100's gated blockwise chain's bf16 gate, row 12689)."""
        return jnp.dtype(dtype).itemsize

    def bounded(self, rows: jax.Array) -> Self:
        """This issuer, its products issued for a tile's rows before `rows` alone (an int32, one value across
        the issuing warpgroup: a ragged group's rows in its last tile), the accumulator's rows kept past it,
        where its instructions take a bound (mma.sync's, `MmaIssuer`); one whose instructions take none is
        itself, issuing every row, those past `rows` its tile's store writes none of (row 7091). A consumer's
        whole share past it is `issued_unless`'s. The bound is the issuer's own, as an operand of every
        product it makes, however a trace nests them (row 12108)."""
        del rows
        return self

    def issued_when(self, issuing: jax.Array, acc, issue: Callable):
        """`issue()`'s accumulator, its products issued only where `issuing` (traced, one value across the
        issuing threads, the same at every step of a walk) is true, `acc` as it was elsewhere:
        `issued_unless`'s branch the other way, stated positively, as a warp's own code lowers a predicate (no
        boolean `not` there); a value accumulator's by a branch, one its instructions write in place by its
        issuer's own (`WgmmaIssuer`, `Tcgen05Issuer`). Its groups count as committed either way (`commits`),
        which a walk's waits meet where no step issues them, though not as committed by every run
        (`sure_commits`); a choice among products that varies by step is `issued_one_of`'s."""
        return lax.cond(issuing, functools.partial(predicated, issue), lambda: acc)

    def issued_one_of(self, which: jax.Array, accumulators: Sequence, issue: Callable) -> tuple:
        """Each of `accumulators` as `issue(case, acc)`'s products into it leave it where `which` (traced, one
        value across the issuing threads, at every step one of their indices) names it, as it was elsewhere:
        one case's products a step (a chained walk's, `gemm.chained`). Its groups count as one case's
        (`commits`), each case committing as many: counted as every case traced, a walk's wait for a step's
        groups left a step of its ring in flight past its slot's release."""
        before, unsure, once = commits(), _UNSURE.get(), _ONCE_PREDICATED.get()
        issued, groups, sure = [], set(), []
        for case, acc in enumerate(accumulators):
            began, began_once = commits(), _ONCE_PREDICATED.get()
            issued.append(self.issued_when(which == case, acc, functools.partial(issue, case, acc)))
            groups.add(commits() - began)
            # The case's groups no predicate within it guards, which a run choosing it commits.
            sure.append(_ONCE_PREDICATED.get() - began_once)
        if len(groups) > 1:
            raise ValueError(f"a choice among products commits one count of groups whichever it issues, not "
                             f"{sorted(groups)}")
        # One case's groups, as sure as the choice's own issue is: those every case commits whatever a
        # predicate within it decides (an inner predicate's groups are never read as sure).
        count = max(groups, default=0)
        _COMMITTED.set(before + count)
        _UNSURE.set(unsure + (count if _PREDICATED.get() else count - min(sure, default=0)))
        _ONCE_PREDICATED.set(once)
        return tuple(issued)

    def added_onto(self, acc, adds: jax.Array):
        """`acc` as a step's products into it write it, where `adds` (traced) tells whether they add onto it
        or begin its sum: an accumulator a walk zeroes before its first step (a warpgroup MMA's, a value's)
        takes its products onto those zeros, as it is; one whose first product overwrites it states its own
        (`Tcgen05Issuer`). Products of several sums in one walk, each its own accumulator from its own first
        step on (`gemm.chained.guarded_walk`), tell each where its sum begins."""
        del adds
        return acc

    def looped_products(self, acc: Accumulator, lhs, rhs, *, accumulate: bool = True) -> Accumulator:
        """`products`, its instruction steps issued in a loop of their own where the issuer reads its
        operands' fragments in registers, each step's loaded within it, so a product beside others holds no
        fragment of theirs (`MmaIssuer.looped_products`); a shared-memory issuer's `products`."""
        return self.products(acc, lhs, rhs, accumulate=accumulate)

    def looped_product(self, lhs, rhs, shape: tuple[int, int]) -> jax.Array:
        """`looped_products` into a fresh accumulator, returned as a value (`product`'s)."""
        return self.product(lhs, rhs, shape)
    def read(self, acc: Accumulator, *, first: int | jax.Array = 0, columns: int | None = None,
             pending: int = 0) -> jax.Array:
        """The accumulator's columns `first` to `first + columns` (all of them where None), once at most
        `pending` of the program's product groups are still in flight: a register home's value sliced, its
        products done as they are issued."""
        del pending
        value = jnp.asarray(acc)
        if first == 0 and columns is None:
            return value
        return value[:, first:first + (value.shape[1] - first if columns is None else columns)]

    def issued(self, acc: Accumulator, left: tuple, right: tuple, interpret: bool, *,
               support: Support | None = None, descending: bool = False,
               terms: Sequence[tuple[int, int]] | None = None) -> Accumulator:
        """`acc` with the products of `left`'s and `right`'s parts (`product.formed`, each a part's
        shared-memory tile) issued into it in place, the pairs `product.terms` gives, smallest first
        (`products`), or `terms` of them alone (an accumulator's of `apart`), of `support`'s terms alone
        where given (a part of a zero is zero); each pair's depths from its last where `descending`
        (`descended`, `product.Descending`)."""
        terms = product.terms(len(left), len(right)) if terms is None else terms
        return self._terms(left, right, terms, acc, support, descending=descending)

    def descended(self, acc: Accumulator, lhs, rhs, *, support: Support | None = None) -> Accumulator:
        """`products` of one pair of parts, its contraction's depths issued from its last instruction's step
        to its first (`product.Descending`): an instruction's depth (`product.STEP_BYTES` of its operands'
        widest) a product, as many instructions as one product's: mma.sync's and tcgen05's, which commit no
        group a product, and a warpgroup MMA's, a group a step (Pallas commits each product's instructions,
        `plgpu.wgmma`, ascending over its depth), each counted as the walk's waits read them (`committed`):
        one accumulator's instructions run in their issue order, so its sum is the steps' last first however
        they are grouped. The MXU's reads its tiles last first in one product (`MxuIssuer.descended`)."""
        depth = lhs.shape[1]
        step = product.STEP_BYTES // max(jnp.dtype(lhs.dtype).itemsize, jnp.dtype(rhs.dtype).itemsize)
        for start in range(depth - step, -1, -step):
            acc = self.products(acc, _depths(lhs, start, step, left=True),
                                _depths(rhs, start, step, left=False), support=support)
        return acc

    def _terms(self, left, right, terms, acc: Accumulator, support: Support | None = None, *,
               descending: bool = False) -> Accumulator:
        for i, j in terms:
            issue = self.descended if descending else self.products
            acc = issue(acc, left[i], right[j], support=support)
        return acc

    def apart(self, shape: tuple[int, int], parts: tuple[int, int],
              issue: Callable[[Sequence[tuple[int, int]], Accumulator], Accumulator], *,
              grouped: bool = False) -> jax.Array:
        """A contraction of operands of `parts` (its left's and its right's) term by term (`product.terms`),
        each term's products, `issue(terms, acc)` (`issued`'s, of one product or of a sum's), into its own
        fresh fp32 accumulator of `shape` (`summed`), added left to right in `product.terms`' order, so the
        smallest meet first: a tensor core's accumulation truncates (mma.sync's), so a part accumulated onto a
        larger one loses its last bit where a sum rounds it. `grouped`, the products of one order
        (`product.orders`: terms of one magnitude) share an accumulator, three for three parts' six: a term
        accumulated onto its own order's loses its last bit at that order, far below the result's own fp32
        rounding, where six fresh sums held an fp32 output's registers past its cap (row 15347)."""
        groups = product.orders(*parts) if grouped else tuple((term,) for term in product.terms(*parts))
        return functools.reduce(jnp.add, (self.summed(shape, functools.partial(issue, terms))
                                          for terms in groups))

    @abc.abstractmethod
    def register_products(self, acc: Accumulator, parts, rhs) -> Accumulator:
        """`acc` with `parts`' products with `rhs` issued into it in place, each part's left operand in
        registers, `parts` an iterable that may form each as it is taken
        (`attention_algebra.formed_parts`)."""

    def deferred_products(self, acc: Accumulator, lhs: jax.Array, rhs) -> Accumulator:
        """`register_products` of `lhs` with `rhs`, retired by a later `settled` (a deferred walk's)."""
        return self.register_products(acc, (lhs,), rhs)

    def rescaled_products(self, acc: Accumulator, scale, parts, rhs, interpret: bool) -> Accumulator:
        """Rescale the existing sum before issuing the next register products."""
        return self.register_products(self._updated(acc, scale, interpret), parts, rhs)

    @abc.abstractmethod
    def settled(self, pending: int = 0) -> None:
        """Every product issued so far done, but the last `pending` issued."""

    def zeros(self, shape: tuple[int, ...]) -> jax.Array:
        """fp32 zeros in the accumulator's layout (two-dimensional) or a row's (one-dimensional)."""
        return self.full(shape, 0.0)

    def full(self, shape: tuple[int, ...], value: float, dtype=jnp.float32) -> jax.Array:
        """`value` in `dtype` (fp32 unless given), a splat whose layout inference takes from its uses (the
        accumulator's or a row's)."""
        return jnp.full(shape, value, dtype)

    def iota(self, shape: tuple[int, ...], dimension: int) -> jax.Array:
        """Indices along `dimension` of a tile or a row, laid out by inference from the values they meet. An
        iota nothing reads fails inference (Mosaic's iota is not pure, so it survives the cast it would
        have), so a template forms only the indices it reads."""
        return plgpu.broadcasted_iota(jnp.int32, shape, dimension)

    @staticmethod
    def folds_indices(columns: int) -> bool:
        """Whether a tile `columns` wide forms its indices (`iota`, `column_offsets`) as a register's constant
        beside the part its thread decides: Mosaic GPU's layouts (`TiledLayout.thread_idxs`) divide each
        register's linear index by the row's length and take its remainder, which splits the constant off only
        where the length is a power of two. Elsewhere each entry's index is formed apart, an int32 tile each
        index a step reads, whose instructions and live registers grow with it."""
        return columns & (columns - 1) == 0

    @property
    @abc.abstractmethod
    def lane_columns(self) -> int:
        """The bits of a column's index in a tile in the accumulator's layout that a thread's lane and warp
        decide; the others are the element's place among the thread's registers (`column_offsets`)."""

    def column_offsets(self, shape: tuple[int, int]) -> tuple[jax.Array, jax.Array]:
        """Each column index of a `shape` tile (`iota(shape, 1)`) as `(base, offsets)`, their sum the index:
        `base` the bits the thread's lane and warp decide (`lane_columns`), equal across a thread's elements,
        so a row's bound takes it once (`offsets <= bound - base`); `offsets` the bits its register decides, a
        constant the compiler folds into each comparison (FA3's causal mask, against a column index formed
        whole per element). Any layout inference gives the iota keeps the sum exact."""
        columns = self.iota(shape, 1)
        return columns & self.lane_columns, columns & ~self.lane_columns

    def rows_of(self, ref, layout=None) -> jax.Array:
        """A row vector read from `ref` (`[rows]`) in a row's layout, or `layout` where given."""
        return plgpu.load(ref, layout=self.row if layout is None else layout, optimized=False)

    def columns_of(self, ref, layout=None) -> jax.Array:
        """A column vector read from `ref` (`[columns]`) in a column's layout (a tile's keys'), or `layout`
        where given."""
        return plgpu.load(ref, layout=self.column if layout is None else layout, optimized=False)

    def tile_of(self, ref, layout=None) -> jax.Array:
        """A tile read from `ref` (`[rows, columns]`) in the accumulator's layout, or `layout` where given."""
        return plgpu.load(ref, layout=self.layout if layout is None else layout, optimized=False)

    def fragment_swizzle(self, shape: tuple[int, int], dtype) -> int:
        """The swizzle a `[rows, columns]` tile of `dtype` written and read in the accumulator's layout stages
        at (`written`, `tile_of`): its 8 x 8 fragments' fewest bank passes (`swizzling.fragment_swizzle`),
        every GPU issuer's read-out alike; a TPU core's VMEM takes none (`Transport.staged_memory`)."""
        return swizzling.fragment_swizzle(*shape, jnp.dtype(dtype).itemsize)

    def strided(self, shape: tuple[int, ...], vec_size: int) -> plgpu_core.SomeLayout | None:
        """A row-major layout over `shape` (a scratch tile's rows, a vector's lanes): on a GPU each thread's
        runs of `vec_size` elements (`plgpu.Layout.WG_STRIDED`), on a TPU core none."""
        return plgpu.Layout.WG_STRIDED(shape, vec_size=vec_size)

    def cast(self, value: jax.Array, layout) -> jax.Array:
        """`value` in `layout`, whatever its own."""
        return plgpu.layout_cast(value, layout)

    def left_of(self, ref) -> jax.Array:
        """A product's left operand read straight from shared memory `ref` in the issuer's own operand
        layout (e.g. a backward step's prescaled queries); defaults to `tile_of` (accumulator's layout)."""
        return self.tile_of(ref)

    def scalar_of(self, ref) -> jax.Array:
        """The scalar at `ref[0]` (a block's index a launch reads from global memory): a GPU thread's load, a
        TPU core's copy into its scalar memory."""
        return ref[0]

    def vector_of(self, ref) -> jax.Array:
        """`ref`'s whole value from global memory: a GPU thread's load, a TPU core's copy into its VMEM."""
        return ref[...]

    def vector_written(self, ref, value: jax.Array) -> None:
        """`value` written whole to `ref` in global memory: a GPU thread's store, a TPU core's copy out."""
        ref[...] = value

    def entry_of(self, row, index) -> jax.Array:
        """One entry of a 1-D integer table. A GPU loads the scalar; a TPU stages its containing word."""
        return row[index]

    def keys_read(self, tile) -> tuple[jax.Array, int]:
        """A values tile `tile` `[keys, columns]` in shared memory read for its keys' largest magnitudes, and
        the axis its columns lie along, which the one rule reduces (`attention_algebra.magnitudes`): read
        transposed, its keys an accumulator tile's columns, so the reduction over its columns is in a
        column's layout (`column`, a logits tile's keys'), as `attention_algebra.weighed_reach` reads it; no
        pass over the values outside the launch. In the values' own dtype (a magnitude's maximum is exact in
        any), so the tile holds half an fp32 tile's registers. A value narrower than the accumulator layout's
        rows is read in four warps of a quarter of its rows each, whose column vector is the accumulator's
        (`swizzling.rows_read`): a 32-wide value is no 64-row tile of an H100's mma.sync, wgmma or tcgen05
        layout."""
        layout = swizzling.rows_read(self.layout, tile.shape[1])
        return plgpu.load(tile.transpose((1, 0)), layout=layout, optimized=False), 0

    column_scratch: int
    """The fp32 entries of shared memory a consumer's `column_sums` takes: a reduction across the warps
    holding a tile's rows takes one register's partial sums at a time."""

    reduction_scratch: int = 0
    """The bytes of shared memory the family's kernels reserve for Mosaic GPU's implicit reductions across
    warps (its compiler parameters' `reduction_scratch_bytes`) where they reduce (`resources.Scope.reduces`):
    none where a reduction takes the consumer's own (`column_sums`)."""

    warpgroup_reduction_scratch: int = 0
    """The bytes of Mosaic GPU's reduction scratch a warpgroup of a kernel whose arithmetic reduces across
    warps implicitly takes as its share (`kernel`'s `reducing_warpgroups`, `resources.Scope`'s): a family
    whose kernels reserve no scratch by default (`reduction_scratch`)."""

    def column_sums(self, value: jax.Array, scratch, interpret: bool) -> jax.Array:
        """The sums of `value`'s columns `[columns]` in a column's layout, `value` `[rows, columns]` in the
        accumulator's layout: across the warps holding its rows, through the consumer's own `scratch`
        (`column_scratch` fp32 entries), as the block's other warpgroups reduce at once."""
        if interpret:
            return value.sum(axis=0)
        # Mosaic GPU's own reduction across the warps, through the given scratch; inline_mgpu passes the
        # launch context first and takes the tile and its scratch.
        summed: Callable[..., jax.Array] = plgpu.inline_mgpu(
            arg_types=(self.layout, plgpu.RefType()),
            return_type=plgpu.ShapeDtypeStruct((value.shape[1],), jnp.dtype(jnp.float32),
                                               layout=self.column))(ColumnSums())
        return summed(value, scratch)

    def as_row(self, vector: jax.Array) -> jax.Array:
        """`vector` `[rows]` in a row's layout, whatever its own."""
        return self.cast(vector, self.row)

    def as_tile(self, value: jax.Array) -> jax.Array:
        """`value` `[rows, columns]` in the accumulator's layout, whatever its own (a walk's carry, a TF32
        product's accumulator on mma.sync)."""
        return self.cast(value, self.layout)


@dataclasses.dataclass(frozen=True)
class RowShifted:
    """`Family.row_shifted`'s body (`plgpu.inline_mgpu`'s): a tile's rows read `by` rows back within their
    `period`-row groups (`FragmentedArray.row_shifted`). A form of its own type, so a launch holding it is
    keyed by its fields (`kept_lowerings`), not its identity."""

    period: int

    def __call__(self, ctx, array, by):
        del ctx
        [value] = by.registers.flat
        return array.row_shifted(value, self.period)


@dataclasses.dataclass(frozen=True)
class ColumnSums:
    """`Family.column_sums`' body (`plgpu.inline_mgpu`'s, `_column_sums`). A form of its own type, so a
    launch holding it is keyed by it (`kept_lowerings`), not its identity."""

    def __call__(self, ctx, tile, scratch):
        return _column_sums(ctx, tile, scratch)


def _column_sums(ctx, tile, scratch):
    """A tile's column sums across the warps holding its rows (`Issuer.column_sums`), inlined: a reduction,
    one addition an element, its warps' partials exchanged through `scratch`."""
    del ctx
    return tile.reduce("add", axis=0, scratch=scratch)
