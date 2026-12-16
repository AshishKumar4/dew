"""A shared-memory block's layout as the Mosaic GPU templates stage it: its swizzle, the bytes a row of it
spans before the pattern repeats (`SWIZZLE_BYTES` at widest, `swizzle_for` a block's contractions), its tiles
(`swizzle_transforms`), plain where a step reads it a row at a time (`UNSWIZZLED`, `plain`), declared on a
block (`staged`) and read back from a ref (`swizzle_of`); the copies between shared memory and registers
or global memory that read that layout (`copied`, `coalesced`, `copied_swizzle`); and a narrow tile's read
into an accumulator's column vector (`rows_read`)."""

import contextlib
import contextvars
import dataclasses
import functools
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

import jax
from jax import dtypes, numpy as jnp
from jax._src import core as jax_core
from jax._src.pallas import core as pallas_core
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax._src.state import types as state_types
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import fragmented_array as mgpu_fragments
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew import _cache
from dew.nn.kernels.templates import resources

SWIZZLE_BYTES = 128
"""The widest swizzle a shared-memory block's rows are staged at, which an MMA reads conflict-free."""

NARROWEST_SWIZZLE_BYTES = 32
"""The narrowest swizzle Mosaic GPU stages a block's rows at (`plgpu.find_swizzle`'s least)."""

UNSWIZZLED = 0
"""A stream's swizzle (`Family.streams`' `swizzles`) where a step reads its tile a row at a time, at a traced
row (a scan's tokens): staged plain, no tiling or swizzle, which Mosaic GPU indexes at any row."""


@functools.cache
def swizzle_columns(dtype, swizzle: int) -> int:
    """The elements of `dtype` a row of a `swizzle`-byte swizzle spans: a swizzled tile's width, so the least
    slice a load of a block swizzled along that axis takes (a packed dtype's two a byte)."""
    return swizzle * 8 // dtypes.itemsize_bits(dtype)


def swizzle_for(dtype, *contractions: int) -> int:
    """The widest swizzle, in bytes, a shared-memory block of `dtype` takes whose group of elements (the
    swizzle over the itemsize: Mosaic's wgmma issues a product's contraction in groups of it, one swizzle
    for both its shared operands, wgmma.py's `k_group_elems`) divides each of `contractions`, the elements
    the products it takes part in contract over a step. A product contracting over 32 rows of 16-bit
    operands so stages them at 64 bytes, at which its partner block must stage too (K32SWZ3: S = K Qᵀ
    over a 128-wide head lowers with both at 64 and both at 128, not mixed; dV += P dO over 32 rows lowers
    at 64, not 128)."""
    return next((swizzle for swizzle in (SWIZZLE_BYTES, SWIZZLE_BYTES // 2, NARROWEST_SWIZZLE_BYTES)
                 if all(contraction % swizzle_columns(dtype, swizzle) == 0 for contraction in contractions)),
                NARROWEST_SWIZZLE_BYTES)


TILING: Callable[[tuple[int, int]], object] = plgpu.TilingTransform
SWIZZLE: Callable[[int], object] = plgpu.SwizzleTransform
"""Mosaic GPU's tile transforms, which it declares as protocol classes (a type checker takes them for
uninstantiable)."""


TILE_ROWS = 8
"""The rows of a swizzled shared-memory tile (`swizzle_transforms`): a block's rows are sliced in whole
multiples of them (a ring slot's `Pieces`)."""


def swizzle_transforms(dtype, swizzle: int) -> tuple:
    """A shared-memory tile's transforms at `swizzle` bytes: `TILE_ROWS`-row tiles a swizzle's row wide,
    swizzled; a row narrower than the narrowest swizzle (16 bytes: an NVFP4 stage's block scales, row 3621)
    tiled alone, a 16-byte swizzle being no permutation, which Mosaic GPU's swizzle transform refuses."""
    tiling = TILING((TILE_ROWS, swizzle_columns(dtype, swizzle)))
    return (tiling,) if swizzle < NARROWEST_SWIZZLE_BYTES else (tiling, SWIZZLE(swizzle))


BANKS = 32
"""Shared memory's banks, each 4 bytes wide: a warp's access takes one pass through them a phase of its lanes
(`wavefronts`)."""


def staged_address(row: int, column_bytes: int, row_bytes: int, swizzle: int) -> int:
    """The byte offset of a block's `row` at `column_bytes` into it, its rows `row_bytes` long, staged at
    `swizzle` bytes (`swizzle_transforms`: `TILE_ROWS`-row tiles a swizzle's row wide, laid row-major, each
    16-byte chunk of a tile's row XORed by the row's place in the swizzle's span, TMA's and Mosaic GPU's
    swizzle: address bits 4 up XORed by bits 7 up, as many as a swizzle's row holds chunks); plain where
    `UNSWIZZLED`."""
    if swizzle == UNSWIZZLED:
        return row * row_bytes + column_bytes
    tile = ((row // TILE_ROWS) * (row_bytes // swizzle) + column_bytes // swizzle) * TILE_ROWS * swizzle
    offset = tile + (row % TILE_ROWS) * swizzle + column_bytes % swizzle
    return offset ^ (((offset >> 7) & (swizzle // 16 - 1)) << 4)


@dataclasses.dataclass(frozen=True)
class TracedStaging:
    """`staged_address` traced in a kernel's Mosaic GPU MLIR, of a block whose rows are `row_bytes` long
    staged at `swizzle` bytes: the one traced form of the rule, its row's part apart (`anchor`, loop-invariant
    where a loop walks the rows below one) from a row's place below it (`address`), as a drain reads a staged
    tile row by row (`gathered.row_pieces`, the GEMM's transposed drain; three copies of the rule agreed only
    because each kept within one tile)."""

    row_bytes: int
    swizzle: int

    def anchor(self, row, column_bytes) -> tuple:
        """The loop-invariant part of the address of `row` (an i32) at `column_bytes` (an i32): its tile's
        base and the column's place within a swizzle's row, with the row's place in its `TILE_ROWS`-row tile;
        the plain address where `UNSWIZZLED`."""
        from jax.experimental.mosaic.gpu import utils as mgpu_utils
        from jax.extend.mlir import ir
        from jax.extend.mlir.dialects import arith

        i32 = ir.IntegerType.get_signless(32)
        if self.swizzle == UNSWIZZLED:
            return arith.addi(arith.muli(row, mgpu_utils.c(self.row_bytes, i32)), column_bytes), None, None
        tiles = arith.addi(arith.muli(arith.divui(row, mgpu_utils.c(TILE_ROWS, i32)),
                                      mgpu_utils.c(self.row_bytes // self.swizzle, i32)),
                           arith.divui(column_bytes, mgpu_utils.c(self.swizzle, i32)))
        return (arith.muli(tiles, mgpu_utils.c(TILE_ROWS * self.swizzle, i32)),
                arith.remui(column_bytes, mgpu_utils.c(self.swizzle, i32)),
                arith.remui(row, mgpu_utils.c(TILE_ROWS, i32)))

    def address(self, anchor: tuple, below=None):
        """The byte offset of the row `below` (an i32; none, the anchor's own) the anchor's row at its
        column (`anchor`), within the anchor's `TILE_ROWS`-row tile: each 16-byte chunk XORed by the row's
        place in the swizzle's span, as `staged_address` states it."""
        from jax.experimental.mosaic.gpu import utils as mgpu_utils
        from jax.extend.mlir import ir
        from jax.extend.mlir.dialects import arith

        i32 = ir.IntegerType.get_signless(32)
        base, within, in_tile = anchor
        if self.swizzle == UNSWIZZLED:
            if below is None:
                return base
            return arith.addi(base, arith.muli(below, mgpu_utils.c(self.row_bytes, i32)))
        if below is not None:
            in_tile = arith.addi(in_tile, below)
        # A row's place in the swizzle's span: its place in the tile less the bits the swizzle's row spans.
        span = arith.shrui(in_tile, mgpu_utils.c((SWIZZLE_BYTES // self.swizzle).bit_length() - 1, i32))
        chunk = arith.shli(arith.andi(span, mgpu_utils.c(self.swizzle // 16 - 1, i32)), mgpu_utils.c(4, i32))
        return arith.addi(arith.addi(base, arith.muli(in_tile, mgpu_utils.c(self.swizzle, i32))),
                          arith.xori(within, chunk))


def wavefronts(addresses: Sequence[int], width: int) -> int:
    """The passes through shared memory's banks a warp's access of `width` bytes a lane at `addresses` (one a
    lane, in lane order) takes: its lanes in phases of a bank row's bytes (`BANKS` words) each, and a phase as
    many passes as the most distinct words any one bank holds among its lanes' (a word two lanes share is
    one, a broadcast). Its lanes' count of phases where no two words of a phase share a bank."""
    phase = BANKS * 4 // width
    passes = 0
    for start in range(0, len(addresses), phase):
        held: dict[int, set[int]] = {}
        for address in addresses[start:start + phase]:
            for word in range(address // 4, (address + width) // 4):
                held.setdefault(word % BANKS, set()).add(word)
        passes += max(len(words) for words in held.values())
    return passes


@functools.cache
def fragment_swizzle(rows: int, columns: int, itemsize: int) -> int:
    """The swizzle a `rows` x `columns` tile of `itemsize`-byte elements stages at where a warp writes and
    reads it a GPU accumulator's fragment at a time (an 8-row slab by 8 columns, lane `l` two adjacent
    elements of row `l // 4` at column `2 (l % 4)`: mma.sync's, wgmma's and tcgen05's read-out layouts
    alike): of the swizzles its rows fill whole (`SWIZZLE_BYTES` down to the narrowest) and plain, the one
    those accesses pass the banks fewest times at (`wavefronts`, by `staged_address`), the widest on a tie.
    Plain, a slab's 8 rows of 64 16-bit or fp32 columns share their banks: 8 passes a 16-bit store (row
    5271), 4 an fp32 sum's read or write, which 32-byte tiles take in one (B200 recurrence_keys_back: 30% of
    its shared wavefronts). Once a tile's shape: a derivation asks it of the same few tiles at every
    candidate (an sm80 GEMM's derivation spent most of its time here)."""
    stagings = [swizzle for swizzle in (SWIZZLE_BYTES, SWIZZLE_BYTES // 2, NARROWEST_SWIZZLE_BYTES)
                if (columns * itemsize) % swizzle == 0 and rows % TILE_ROWS == 0]
    stagings.append(UNSWIZZLED)

    def passes(swizzle: int) -> int:
        row_bytes = columns * itemsize
        return sum(wavefronts(
            [staged_address(slab + lane // 4, (block + 2 * (lane % 4)) * itemsize, row_bytes, swizzle)
             for lane in range(32)], 2 * itemsize)
            for slab in range(0, rows, TILE_ROWS) for block in range(0, columns, 8))

    return min(stagings, key=lambda swizzle: (passes(swizzle), -swizzle))


def plain(shape: tuple, dtype):
    """A shared-memory block laid out plainly, neither tiled nor swizzled, stated so (`plgpu.PlainTransform`):
    one read at row offsets no tiling divides, which layout inference would otherwise search every tiling
    and swizzle for, each subview of it apart (a Kimi delta attention intra launch's out of its fuel at 32-
    and 64-key blocks on an H100)."""
    return plgpu.SMEM(shape, dtype, transforms=(plgpu.PlainTransform(),))


def swizzle_of(ref) -> int:
    """The swizzle, in bytes, a shared-memory ref's rows are staged at (`staged`, read by `staging_of`): 0
    where it is staged plain (`UNSWIZZLED`)."""
    return max((transform.swizzle for transform in staging_of(ref)
                if isinstance(transform, plgpu_core.UnswizzleRef)), default=UNSWIZZLED)


def swizzle_in(transforms: tuple) -> int:
    """The swizzle, in bytes, a shared-memory tile staged through `transforms` takes (an allocation's, as
    `swizzle_of` reads it off the staged ref): 0 where they swizzle none (`UNSWIZZLED`)."""
    return max((transform.swizzle for transform in transforms
                if isinstance(transform, plgpu.SwizzleTransform)), default=UNSWIZZLED)


def staging_of(ref) -> tuple[state_types.Transform, ...]:
    """The transforms `ref` reads its memory through, its allocation's staging undone first (an
    `UntilingTransform` and an `UnswizzleRef` of a tiled, swizzled block; a ref union's member's after the
    member's selection, `ExtractAliasedRef`) and then each view's (`.at[]`, a transpose), as JAX 0.12.0
    states them on a staged ref itself. JAX 0.12.1 hands a body its refs' logical avals alone, their staging
    a `run_scoped` equation's parameter, so a ref states none of it as it traces: its allocation's staging
    is the one Dew noted as it allocated it (`run_scoped`, `launches.kernel`'s scratch, `noting`), the views
    on it composed after; none where Dew noted none."""
    base, selected, views = _decomposed(ref)
    noted = (_STAGING.get() or {}).get(_key(base, selected))
    head = () if selected is None else (selected,)
    if noted is None or noted[0] is not base:
        return (*head, *views)
    staging = noted[1]
    # A ref that states its staging itself (JAX 0.12.0's) holds it first among its transforms.
    return (*head, *(views if views[:len(staging)] == staging else (*staging, *views)))


def _decomposed(ref) -> tuple[jax_core.Tracer, pallas_core.ExtractAliasedRef | None,
                              tuple[state_types.Transform, ...]]:
    """`ref` as its base ref (the one a body's allocation handed it, under every view), the member of a ref
    union it selects (`ExtractAliasedRef`, its first transform; None for a ref of its own) and the
    transforms after it, outermost view last: what `noting` keys a ref's staging by and `staging_of` reads
    it back by."""
    base, transforms = ref, ()
    while isinstance(base, state_types.TransformedRef):
        base, transforms = base.ref, (*base.transforms, *transforms)
    if transforms and isinstance(transforms[0], pallas_core.ExtractAliasedRef):
        return base, transforms[0], transforms[1:]
    return base, None, transforms


def _key(base: jax_core.Tracer, selected: pallas_core.ExtractAliasedRef | None
         ) -> tuple[int, tuple[int, int] | None]:
    """A noted ref's key (`_STAGING`): its base's identity and the union member it is (its group and its
    index among the union's members), None for a ref of its own."""
    return id(base), None if selected is None else (selected.alias_group_idx, selected.idx)


_STAGING: contextvars.ContextVar[Mapping[tuple[int, tuple[int, int] | None],
                                         tuple[object, tuple[state_types.Transform, ...]]] | None] = (
    _cache.outside_pricing(contextvars.ContextVar("dew_staging", default=None)))
"""Each ref an allocation of the trace in progress made (`noting`), by its base ref's identity and the union
member it is (`_key`, None for a ref of its own), with its base (so its identity is its own while it is
noted) and its staging's undoing (`staging_of`); none outside any."""


@contextlib.contextmanager
def noting(allocated: Iterable[tuple[object, object]]) -> Iterator[None]:
    """Within the block, each ref of `allocated`'s `(ref, type)` pairs (a ref and the memory type it was
    allocated as, `plgpu.SMEM`'s and its kin's; a ref union's each member, as the union hands it out)
    noted with its type's staging undone (`staging_of`), as JAX 0.12.0's `get_ref_aval` undid it: the block
    a body's trace, its allocations' refs alive within it, none noted past it."""
    noted = dict(_STAGING.get() or {})
    for ref, kind in _members(allocated):
        # A staged allocation's type alone states transforms (a barrier's, a TPU's, an accumulator's none).
        if not isinstance(kind, plgpu_core.GPUMemoryRef) or not (transforms := tuple(kind.transforms)):
            continue
        base, selected, _ = _decomposed(ref)
        aval = jax_core.ShapedArray(kind.shape, kind.dtype)
        noted[_key(base, selected)] = base, tuple(pallas_core.undo_transforms(aval, transforms))
    token = _STAGING.set(noted)
    try:
        yield
    finally:
        _STAGING.reset(token)


def _members(allocated: Iterable[tuple[object, object]]) -> Iterator[tuple[object, object]]:
    """Each `(ref, type)` of `allocated`, a ref union's each member as the union hands it out (its ref one
    whose iteration selects its members, `ExtractAliasedRef`, paired with the union's member types in their
    order)."""
    for ref, kind in allocated:
        if not isinstance(kind, plgpu.RefUnion):
            yield ref, kind
            continue
        if not isinstance(ref, jax_core.Tracer):
            raise TypeError(f"a ref union's allocation is a ref of its members, not {type(ref).__name__}")
        for group, kinds in zip(list(iter(ref)), kind.refs, strict=True):
            views = jax.tree.leaves(group, is_leaf=lambda leaf: isinstance(leaf, state_types.TransformedRef))
            yield from zip(views, jax.tree.leaves(kinds), strict=True)


def allocated(refs, kinds) -> list[tuple[object, object]]:
    """The `(ref, type)` pairs of a body's allocated `refs` and the `kinds` they were allocated as, a ref
    union one of each (`noting` reads its members)."""
    return list(zip(jax.tree.leaves(refs), jax.tree.leaves(kinds), strict=True))


def run_scoped(body: Callable, *types, collective_axes=(), **kw_types):
    """`pl.run_scoped(body, *types, collective_axes=collective_axes, **kw_types)`, each ref it allocates
    noted with its staging while `body` traces (`noting`, `staging_of`)."""
    def noted(*refs, **kw_refs):
        pairs = allocated(refs, types) + [pair for name, kind in kw_types.items()
                                          for pair in allocated(kw_refs[name], kind)]
        with noting(pairs):
            return body(*refs, **kw_refs)

    return pl.run_scoped(noted, *types, collective_axes=collective_axes, **kw_types)


def staged(shape: tuple, dtype, swizzle: int | None = None):
    """A shared-memory block of `shape` whose rows are staged at `swizzle` bytes: as layout inference stages
    them where unstated (the widest that fits); otherwise in 8-row tiles of the swizzle's row, explicitly,
    which inference does not take for a block whose products contract over fewer elements than the widest
    swizzle's row (K32SWZ5: a register operand at a 32-row contraction lowered only so); plain where
    `UNSWIZZLED`."""
    return _staged(tuple(shape), dtype, swizzle)


@functools.cache
def _staged(shape: tuple, dtype, swizzle: int | None):
    """`staged`, once a block: its allocation immutable, which a derivation scopes for each config it
    prices."""
    if swizzle == UNSWIZZLED:
        return plain(shape, dtype)
    if swizzle is None:
        return plgpu.SMEM(shape, dtype)
    return plgpu.SMEM(shape, dtype, transforms=swizzle_transforms(dtype, swizzle))


def copied(source, destination) -> None:
    """`source` (in shared memory) to `destination` (in global memory) through registers: a GPU without
    TMA's `store_rows` copy, explicitly unoptimized. JAX 0.12 takes a transfer with no `optimized` flag as
    optimized-only (0.11 downgraded it), which a ladder rung of a row or two cannot be, so its layout
    inference searched every rung's layouts to exhaustion (ns-gate1: the sm80 forward failed after about
    1000 s; without the ladder, or with these transfers unoptimized, it lowers in seconds:
    ns-noladder2, ns-abort1). A block whose elements no warpgroup's strided layout holds, a multiple of its
    threads (a ragged store's one row of an odd multiple of 64 columns, as every tile of gpt-oss's 2880-wide
    outputs: row 4474), is copied in a row's layout (`_row_layout`)."""
    plgpu.store(destination, plgpu.load(source, layout=_copied_layout(source), optimized=False),
                optimized=False)


def _copied_layout(source) -> plgpu_core.SomeLayout | None:
    """`copied`'s layout of `source`: the warpgroup's strided one where its threads divide the block's
    elements (None, the layout inference's), else a row's (`_row_layout`)."""
    strided = math.prod(source.shape) % resources.THREADS == 0
    return None if strided else _row_layout(source.shape, source.dtype)


def narrowed(source, destination) -> None:
    """`source` (in shared memory) to `destination` (in global memory) of a narrower dtype through registers,
    in `coalesced`'s layout where `source` tiles it, else `copied`'s, each row block rounded to
    `destination`'s dtype in turn: a wider tile stored in its output's dtype holding no narrow copy of the
    whole tile beside it (the recurrence query/key sums' fp32 landing, `mainloop_backward._query_key_landing`,
    whose whole tile rounded first took Nemotron-H 4B's query_key on an A100 past the register limit).
    `copied` and `coalesced` refuse a dtype mismatch as the store does."""
    layout = _copy_layout(source.shape, source.dtype)
    layout = _copied_layout(source) if layout is None else layout
    plgpu.store(destination, plgpu.load(source, layout=layout, optimized=False).astype(destination.dtype),
                optimized=False)


def _row_layout(shape: tuple[int, ...], dtype) -> plgpu_core.SomeLayout:
    """A `[rows, columns]` block's layout a row at a time (`copied`'s): each row's columns over a warp's
    lanes, as many adjacent ones a lane as a whole number of them takes up to 16 bytes, and every warp of
    the warpgroup holding the same; their stores race, writing the same values, which the CUDA memory model
    allows (`fragmented_array`'s tiled store). `columns` a multiple of a warp's lanes."""
    lanes = mgpu_fragments.WARP_SIZE
    vector = math.gcd(shape[-1] // lanes, 16 // jnp.dtype(dtype).itemsize)
    return plgpu.Layout.TILED(mgpu_fragments.Tiling(((1, lanes * vector), (vector,))),
                              warp_dims=(mgpu_fragments.Replicated(mgpu_fragments.WARPS_IN_WARPGROUP),),
                              lane_dims=(-2,), vector_dim=-1)


def coalesced(source, destination) -> None:
    """`copied`, through registers in Mosaic GPU's shared-to-global copy layout (`Layout.SMEM_GMEM_COPY`)
    where `source` tiles it: each lane 16 bytes of a row, a warp's lanes along tiles of 8 rows and the
    widest swizzle a row's bytes are a multiple of, so its stores write whole sectors. The layout
    inference's own choice was the MMA fragment's, a lane's 4 bytes a row, so a warp wrote half sectors: an
    A100's forward of Qwen3.5-27B's gated delta net took 1.162 ms against 0.941 with every store so, its
    states launch 0.422 against 0.314 and its output launch 0.299 against 0.258, the port's 0.984
    (JS-a100copy-a100-0b4eb412b). A walk's 16-bit stores alone (`Mma.stored`): the attention template's
    forward, whose `persist` stores its output so, took 19% longer (JS-2075cells-a100-491c05798), and an fp32
    tile's copy so spilled 48 bytes in the training query/key launch (the recurrence resource gate, sm80)."""
    layout = _copy_layout(source.shape, source.dtype)
    if layout is None:
        copied(source, destination)
    else:
        plgpu.store(destination, plgpu.load(source, layout=layout, optimized=False), optimized=False)


def _copy_layout(shape: tuple[int, ...], dtype) -> plgpu_core.SomeLayout | None:
    """`coalesced`'s layout for a 16-bit tile of `shape`, None where the copy layout tiles none of it."""
    if len(shape) != 2 or jnp.dtype(dtype).itemsize != 2:
        return None
    swizzle = next((swizzle for swizzle in (128, 64, 32, 16) if copy_tiles(shape, dtype, swizzle)), None)
    return None if swizzle is None else plgpu.Layout.SMEM_GMEM_COPY(tuple(shape), jnp.dtype(dtype), swizzle)


def copy_tiles(shape: tuple[int, ...], dtype, swizzle: int) -> bool:
    """Whether Mosaic GPU's tiled copy layout (cp.async's into a swizzled block, and `coalesced`'s) tiles a
    `[rows, columns]` block of `dtype` staged at `swizzle` bytes: its 8-row tiles as wide as the swizzle,
    a warpgroup's four warps' tiles four down the rows, two by two, or four across
    (fragmented_array.tiled_copy_smem_gmem_layout, which refuses any other)."""
    rows, width = shape[-2], shape[-1] * jnp.dtype(dtype).itemsize
    if rows % 8 or width % swizzle:
        return False
    row_tiles, column_tiles = rows // 8, width // swizzle
    return row_tiles % 4 == 0 or (row_tiles % 2 == 0 and column_tiles % 2 == 0) or column_tiles % 4 == 0


def copied_swizzle(shape: tuple[int, ...], dtype) -> int:
    """The swizzle, in bytes, a `[rows, columns]` block of `dtype` a program copies in with cp.async stages
    at: its rows' widest (`resources.widest_swizzle`), or the widest narrower one the copy layout tiles the
    block at (`copy_tiles`) where it tiles none at that, as an A100's key memory backward's 8 rows of 64 bf16
    columns, one tile at 128 bytes, four at 32 (a decay a key dimension 16 wide, the recurrence stability
    sites)."""
    widest = resources.widest_swizzle(dtype, shape[-1])
    narrower = (swizzle for swizzle in (widest, widest // 2, widest // 4)
                if swizzle >= NARROWEST_SWIZZLE_BYTES)
    return next((swizzle for swizzle in narrower if copy_tiles(shape, dtype, swizzle)), widest)


def rows_read(layout: plgpu_core.SomeLayout, rows: int) -> plgpu_core.SomeLayout:
    """`layout`, an accumulator's whose warps lie along its rows, for a tile of `rows` rows: itself where
    they fill its row tile, else its warps each a share of `rows` where a share is whole lane tiles, else
    every warp all of them, in its lane tile and vector, whose column vector is the accumulator's own
    (`reduce(0)`), so a reduction over a narrow tile's rows reads as a wide one's: a 32-wide value read
    transposed in a 64-row accumulator's four warps, eight rows each; a 16-column block (a B200's fp32
    decode, `Tiles.columns`) in every warp. None such where `rows` is no whole lane tile."""
    wide = layout.to_mgpu()
    if not isinstance(wide, mgpu_fragments.TiledLayout):
        raise NotImplementedError(f"{wide} is no tiled accumulator layout a tile of {rows} rows reads into")
    planar = [tile for tile in wide.tiling.tiles if len(tile) == 2]
    vector = tuple(tile for tile in wide.tiling.tiles if len(tile) == 1)
    if rows % planar[0][0] == 0:
        return layout
    warps, lane = planar[0][0] // planar[1][0], planar[-1]
    share = rows // warps
    if rows % lane[0] or wide.warp_dims != (-(2 * len(planar) + 1),):
        raise NotImplementedError(f"no tile of {rows} rows reads into the column vector of {wide}")
    if rows % warps == 0 and share % lane[0] == 0:
        # Its warps along its rows, a share each.
        tiles = ((rows, planar[0][1]), *(((share, planar[1][1]),) if share != lane[0] else ()), lane, *vector)
        warp_dims = (-(2 * sum(len(tile) == 2 for tile in tiles) + 1),)
    else:
        # Fewer rows than a lane tile a warp: every warp holds them all.
        tiles = ((rows, planar[0][1]), lane, *vector)
        warp_dims = (mgpu_fragments.Replicated(warps),)
    narrow = mgpu_fragments.TiledLayout(mgpu_fragments.Tiling(tiles), warp_dims=warp_dims,
                                        lane_dims=wide.lane_dims, vector_dim=wide.vector_dim)
    if narrow.reduce((0,)) != wide.reduce((0,)):
        raise NotImplementedError(f"no tile of {rows} rows reads into the column vector of {wide}")
    return plgpu.Layout.TILED(narrow.tiling, warp_dims=narrow.warp_dims, lane_dims=narrow.lane_dims,
                              vector_dim=narrow.vector_dim)
