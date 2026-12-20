"""Dew: what a GEMM launch allocates at its tile (`Allocations`): its streams' blocks, which of them a
cluster's programs load once between them (`multicast`) and a producer gathers (`GATHERED_STREAMS`,
`gathered_rings`), its side operands' staging, its outputs' tiles and the fp32 accumulators its products sum
into: one statement its kernels scope (`mosaic_gpu.gmm`, `tgmm`, `linear_ce`, `syrk`) and its planner counts
(`grouped_matmul._Mosaic.staged_bytes`)."""

import dataclasses
import math
from typing import NamedTuple

import jax
from jax import numpy as jnp
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels.templates import axes, mosaic, mosaic_sm90, mosaic_sm100, resources, stores, swizzling
from dew.nn.kernels.templates.gemm import packed as packing, quantized, step_scales as scales_of
from dew.nn.kernels.templates.gemm.pricing import tile_columns
from dew.nn.kernels.templates.gemm.tiling import Tiles
from dew.nn.kernels.templates.product import block_format

JOINED = 'joined'
"""The stream of a joined product's second rows (`gmm`'s `joined`), each step's block multiplied by the paired
matrix's into the one accumulator."""

GATHERED_STREAMS = ('rows',)
"""The streams a gathered product's producer gathers (`gmm`'s `gather`): its rows' (`gathered_streams`)."""


def gathered_streams(gathered: bool, ranges: int = 1) -> tuple[str, ...]:
    """Dew: the streams a gathered product's producer gathers (`gmm`'s `gather`): its rows' and their further
    column ranges' (`hooks.launch_parts`: its first `ranges - 1` prologue sides, each read at the table's
    entries as the rows are, `mosaic_gpu.GatheredRange`); none ungathered."""
    return (*GATHERED_STREAMS, *(f'side_{i}' for i in range(ranges - 1))) if gathered else ()

TAIL = 'ring_1_tail'
"""The stream of a kernel gradient's cotangent columns past its block's widest swizzle's whole rows
(`column_parts`), staged at its own swizzle beside the rest (`ring_1`)."""

MATRIX_TAIL = 'matrix_tail'
"""The stream of a product's matrix columns past its block's widest swizzle's whole rows (`column_parts`),
staged at its own swizzle beside the rest (`matrix`), its products into an accumulator of its own."""


def formed_streams(count: int | None) -> tuple[str, ...]:
    """Dew: the streams of an fp32 product's matrix's bf16 parts past its first (`mosaic_gpu.formed_count`,
    `count` of them; none where None), each step's block of each staged beside `matrix`'s, its products
    summed with the first's into its one accumulator."""
    return tuple(f'matrix_{part}' for part in range(1, count or 1))


@dataclasses.dataclass(frozen=True)
class Allocations:
    """Dew: a GEMM launch's shared memory at its tile, as its kernel scopes it (`gmm_allocations`,
    `tgmm_allocations`): its streams' blocks `(shape, dtype)` by name (`mosaic.Family.streams`), what it
    scopes beside them in the kernel's order (`staged`: side operands' staging, `mosaic.Transport.staging`,
    a meeting's barriers, `mosaic.Transport.meeting`), its outputs' tiles `(shape, dtype)`, which the
    family stages (`mosaic.Family.persist`), and the fp32 accumulators its products sum into."""
    blocks: dict
    staged: tuple
    outputs: tuple
    accumulators: tuple
    """The fp32 tiles its products sum into, `(shape, dtype)` each: the one statement its kernel's walks
    sum into (`Family.persist`'s `accumulators`, `held`'s shapes) and its planner counts, which a core
    holding its values in scratch memory holds (`Issuer.value_scratch`'s `held`, or its `outputs` where
    `carried`): a product's one whatever outputs its epilogue makes of it, a pair's or a joined product's two,
    a guarded chained walk's one a product, a fused cross-entropy's logits, which it stores none of (row
    14327: an epilogue's two outputs were planned two held tiles where its walk holds one)."""
    shared: tuple = ()
    """The streams a cluster's programs read alike, which they load once between them (`multicast`): `gmm`'s
    matrices, each row tile's the same column block; `tgmm`'s cotangent, each depth tile's the same rows and
    columns."""
    gathered: tuple = ()
    """The streams a producer gathers (`GATHERED_STREAMS`, a kernel gradient's `gathered_rings`;
    `mosaic.Family.streams`' `gathered`): their load barriers its family's own (`gathered.ring`'s 8-byte
    words at a 1024-byte alignment, which the planner counted as plain barriers: 976 bytes short of a B200's
    gathered input gradient's, row 5358, and of its gathered kernel gradients')."""
    summed: bool = False
    """Whether its launch sums its products into its outputs' tiles in place across its steps (`tgmm`'s), so
    a core holding its values in scratch memory holds each once more (`Issuer.value_scratch`'s `summed`)."""
    copied: tuple = ()
    """The blocks its products hold once more, which a core holding its values in scratch memory counts
    (`Issuer.value_scratch`'s `blocks`), each `(shape, dtype)` as they hold it, its rows by the depth they
    contract: its products' left block, read transposed and held as its transpose (the MXU contracts it over
    its columns alone) or held as it lies (a v5e's matmul lowering's)."""
    carried: bool = False
    """Whether its walk carries its sums as values (an exactly summed walk's running sums,
    `mosaic_gpu._summed`), which a core holding its values in scratch memory holds beside each step's
    product, not in place."""
    scale_loads: scales_of.ScaleLoads | None = None
    """A windowed step-scaled launch's loads of its scales (`step_scales.loads_of`), which its staged
    buffers hold (`window_buffers`) and its epilogue issues (`step_scales.persisted`); None where it loads
    none."""
    whole: bool = False
    """Whether every store its launch makes is a whole tile from its window's first row (`Family.persist`'s
    and `output_staging`'s `whole`), as its tiling decides it (`stores_whole`): its planner's scope and its
    kernel's persist read it alike, a family reading a store's window back first staging each output once."""
    exchanged: bool = False
    """Whether its launch's balanced tail moves its partials in bulk (`Family.persist`'s and
    `persist_scratch`'s `exchanged`, `RingFamily.fixed_up`'s exchange): its planner's scope and its kernel's
    persist read it alike, the exchange's barriers in both."""
    parts: tuple[int, int] | None = None
    """Its streamed block's columns in parts where it stages them so (`parts_staged`: a forward's matrix, a
    kernel gradient's cotangent), an accumulator each, stored side by side; None where whole."""
    apart: bool = False
    """Whether a core holding its values in scratch memory holds a step's product beside its accumulators
    (`Issuer.value_scratch`'s `summed`), not added into them in place: a kernel gradient whose stages its
    walk rewrites (not read as loaded, `mosaic_tgmm.rows_unstaged`), which on a v6e held one fp32 tile more
    than one read as loaded at every tile, its step count traced alike in both (row 14327), for a reason not
    established."""

    @property
    def held(self) -> tuple:
        """Its accumulators' shapes, as its kernel's persist states them (`Family.persist`'s
        `accumulators`)."""
        return tuple(shape for shape, _ in self.accumulators)

    def scope(self, family: mosaic.Family, tiles: "Tiles", steps: int | None = None,
              rewritten: bool = False, *, reduces: bool = False,
              reducing_warpgroups: int = 0, epilogue_scratch: int = 0) -> resources.Scope:
        """Its allocations by lifetime (`resources.shared_bytes`): its streams where its family places them
        (`mosaic.Family.lifetimes`, in no more slots than a walk's `steps` where they are known), and each
        output staged as its family stages it (`mosaic.Family.output_staging`, the allocations `persist`
        makes), after the walks where the family scopes them apart, its pipeline's memory reused; with
        `rewritten`, its streams' slots rewritten by its family's own role (`persist`'s `prepared`), whose
        publish barriers `persist` scopes too. A staged output whose write reduces each block of a row
        (`stores.Output.reduces`) reserves its family's reduction scratch, as Mosaic GPU's lowering does at
        any reduction, where its epilogue's own reductions do not already (`epilogue_scratch`)."""
        consumers = tiles.warpgroups
        reduces = reduces or (not epilogue_scratch and any(stores.Output.of(output).reduces
                                                            for output in self.outputs))
        staging = tuple(family.output_staging(self.outputs, consumers, tiles.staging, whole=self.whole))
        rewrites = tuple(tiles.stages for _ in self.blocks) if rewritten else ()
        # A claimed tile's launch scopes its claims and the launch control's answers (`Tiles.claimed`).
        claimed = ("tiles",) if tiles.claimed else ()
        persisted, addresses = family.persist_scratch(consumers, rewrites, pingpong=tiles.pingpong,
                                                      exchanged=self.exchanged, claimed=claimed)
        streams = family.streams(self.blocks, tiles.stages, tiles.sharing,
                                 multicast=multicast(tiles, family, self.shared), gathered=self.gathered,
                                 joined=operand_streams(rewritten))
        held, walks = family.lifetimes(streams, steps)
        # A core holding its values in scratch memory holds them beside (`mosaic.Issuer.value_scratch`): its
        # accumulators held in place by its persistent launch (`Family.persist`'s), or carried.
        stepped = self.accumulators if self.apart and not self.carried else ()
        values = family.value_scratch(dict(enumerate(self.copied)),
                                      self.accumulators if self.carried else (),
                                      summed=(*(self.outputs if self.summed else ()), *stepped),
                                      held=() if self.carried else self.accumulators)
        finish = (jax.ShapeDtypeStruct((epilogue_scratch,), jnp.uint8),) if epilogue_scratch else ()
        if walks:
            # CpAsync.persist finishes after its walk: one consumer scopes each store after the hook;
            # multiple consumers enter one collective output scope before running the hook.
            if finish:
                walks = (*walks, (*staging, *finish) if consumers > 1 else finish)
            return resources.Scope(program=(*held, self.staged, persisted, values), walks=walks,
                                   after=tuple((buffer.shape, buffer.dtype) for buffer in staging),
                                   addresses=addresses, reduces=reduces,
                                   reducing_warpgroups=reducing_warpgroups)
        return resources.Scope(program=(*held, self.staged, persisted, staging, values, *finish),
                               addresses=addresses, reduces=reduces,
                               reducing_warpgroups=reducing_warpgroups)


def typed(dtype) -> jax.ShapeDtypeStruct:
    """A stand-in for an operand of `dtype`, as `mosaic.Transport.staging` reads an operand's dtype."""
    return jax.ShapeDtypeStruct((), dtype)


def gmm_allocations(tiles: "Tiles", family: mosaic.Family, *, dtype, rhs_dtype, transpose_rhs: bool,
                    prologue_axes: tuple, prologue_dtypes: tuple, epilogue_axes: tuple,
                    epilogue_dtypes: tuple, dtypes: tuple, paired: bool = False,
                    transpose_lhs: bool = False, packed: bool = False, step_scaled: bool = False,
                    scale_loads: scales_of.ScaleLoads | None = None,
                    block_scaled: bool = False, interpret: bool = False, gathered: bool = False,
                    packed_rows: bool = False, joined: bool = False,
                    packed_format: str | None = None, forms: tuple = (), products: int | None = None,
                    whole: bool = False, parts: tuple[int, int] | None = None,
                    read: int | None = None, formed: int | None = None, ranges: int = 1) -> Allocations:
    """Dew: `gmm`'s allocations at `tiles` (`Allocations`), for rows of `dtype` and a matrix of `rhs_dtype`
    (two with `paired`), its side operands' axes and dtypes and its outputs' dtypes: a stream for the rows,
    each matrix and each prologue side operand that follows the steps (`stepped_sides`), each epilogue side
    operand's staging at a consumer's share of the tile, each prologue side operand without depth's at the
    tile's rows; a `transpose_lhs` call's rows stream their `[depth, rows]` blocks. A `packed` matrix (an
    NVFP4 one's, `scales`' in `gmm`, or a word-packed matrix's, `packed_format`) streams each group's
    sixteen uint32 words (`words_{q}`, a 64-byte row, which cp.async's two-dimensional copies take and a
    register tile loads whole) and (for NVFP4) its block scales K-major, decoded a stage at a time into
    bfloat16 buffers (`packed.stage_decoded` / `packed.stage_decoded_words`), as a matrix of 8-bit codes
    beside 16-bit rows is converted (`converted`). Its outputs stored as `forms`
    states each (`quantized.outputs`: a tile, or one value a row each `divisor` columns, row 8547). Its
    accumulators a consumer's share of the tile each, one a matrix it multiplies (a pair's or a joined
    product's two), or one each of `products` where a guarded chained walk sums each apart
    (`chained.guarded_walk`); `whole`, whether every store is a whole tile (`stores_whole`). `parts`, its
    matrix's columns in parts (`parts_staged`): a block (`MATRIX_TAIL` the rest's) and an accumulator each.
    `read`, the columns its epilogue reads out at a time (`hooks.read_out`), which its side tiles' staging
    follows where its family loads them as it finishes (`side_plan`: each side along the tile's columns a
    chunk at a time, in the tile's `Tiles.side_slots`; each other once a tile). `formed`, an fp32 product's
    bf16 parts (`mosaic_gpu.formed_count`): its rows staged fp32, `rhs_dtype` its matrix's parts', a stream
    each (`formed_streams`). `step_scaled`, a step's rows' and columns' scales streamed beside its rings, or
    loaded by its epilogue where it scales each window (`step_scales.windowed`) as `scale_loads` plans those
    loads (its launch's planner's, `grouped_quantized.MosaicStepScaledGmm._scale_loads`), staged
    (`window_buffers`) and stated to its epilogue (`Allocations.scale_loads`)."""
    block_m, block_n, block_k = tiles.block_m, tiles.block_n, tiles.block_k
    # A consumer's accumulators: its share of the rows by the tile's columns, a pair's both where its products
    # span it (`tile_columns`); each stream's slot a multiprocessor's block.
    part = (tiles.share, tile_columns(tiles, family))
    stepped, _, fixed = stepped_sides(family, prologue_axes, 'depth')
    extent = {'rows': block_m, 'depth': block_k}
    rhs_block = (block_n, block_k) if transpose_rhs else (block_k, block_n)
    lhs_block = (block_k, block_m) if transpose_lhs else (block_m, block_k)
    loads = scale_loads if step_scaled and scales_of.windowed(family) else None
    if step_scaled and scales_of.windowed(family) and scale_loads is None:
        raise ValueError("a launch scaling each window in its epilogue states its scale loads "
                         "(`step_scales.loads_of`)")

    def words(across: int) -> dict:
        if packed_format is not None:
            # Its blocks of sixteen words a column, and its meta halves where its format reads them.
            desc = packing.weight_format(packed_format)
            meta = {'scales': ((across, desc.meta_columns(block_k)), jnp.uint16)} if desc.meta else {}
            return {**{f'words_{q}': ((across, 16), jnp.uint32)
                       for q in range(packing.packed_blocks(packed_format, block_k))}, **meta}
        return {**{f'words_{q}': ((across, 16), jnp.uint32) for q in range(block_k // 128)},
                'scales': ((across, block_k // 16), jnp.float8_e4m3fn)}

    is_packed = packed or packed_format is not None
    converted = packing.converted(dtype, rhs_dtype)  # 8-bit codes beside 16-bit rows (row 8548)
    matrix = words(block_n) if is_packed and not packed_rows else {'matrix': (rhs_block, rhs_dtype)}
    blocks = {**(words(block_m) if packed_rows else {'rows': (lhs_block, dtype)}), **matrix,
              **({'paired': (rhs_block, rhs_dtype)} if paired else {}),
              **dict.fromkeys(formed_streams(formed), (rhs_block, rhs_dtype)),
              **({JOINED: (lhs_block, dtype)} if joined else {}),
              **(scales_of.blocks(block_m, block_n) if step_scaled and loads is None else {}),
              # A block-scaled product's rows' and matrix's scales, a step's tiles of each (`gmm`'s
              # `mx_scales`), four scales a tile's row (`product.block_format`): the matrix's for every column
              # its accumulators hold (a CTA pair's both, `mosaic_sm100.PairedScaleRing`).
              **(_scale_tiles(block_m, part[1], block_k, dtype) if block_scaled else {}),
              **{f'side_{i}': (axes.named(axes.held(prologue_axes[i]), extent), prologue_dtypes[i])
                 for i in stepped}}
    plan, side_tiles = side_shapes(family, part, read, epilogue_axes)
    sides = family.staging('side', [(shape, typed(side))
                                    for shape, side in zip(side_tiles, epilogue_dtypes, strict=True)],
                            tiles.warpgroups, plan.slots(tiles.side_slots),
                            pieces=plan.copies if family.copies_vectors else (0,) * len(side_tiles))
    held = family.staging('fixed', [(axes.named(axes.held(prologue_axes[i]), extent),
                                     typed(prologue_dtypes[i])) for i in fixed], tiles.warpgroups)
    shared = packing.shared_decode(tiles, interpret=interpret)
    # A swapped call's rows of codes beside a 16-bit matrix, each consumer's converted on its own (row 5387).
    own_rows = packing.converted(rhs_dtype, dtype)
    into = dtype if converted else rhs_dtype if own_rows else jnp.bfloat16
    decoded = ([plgpu.SMEM((tiles.warpgroups, family.in_flight + 1, tiles.share, block_k), into)] if own_rows
               else [] if not (is_packed or converted) or packed_rows
               else [plgpu.SMEM((family.in_flight + 2, block_n, block_k), into),
                     plgpu.CtaBarrier(num_arrivals=tiles.warpgroups)]
               if shared else [plgpu.SMEM((tiles.warpgroups, family.in_flight + 1, block_n, block_k), into)])
    count = (2 if paired or joined else 1) if products is None else products
    accumulators = ((part, jnp.float32),) * count
    if parts is not None:
        blocks = {**blocks, 'matrix': ((block_k, parts[0]), rhs_dtype),
                  MATRIX_TAIL: ((block_k, parts[1]), rhs_dtype)}
        accumulators = tuple(((part[0], width), jnp.float32) for width in parts)
    windows = [] if loads is None else scales_of.window_buffers(family, tiles, block_n, loads)
    return Allocations(blocks, (sides['side_smems'], sides['side_barriers'], held['fixed_smems'],
                                held['fixed_barriers'], decoded, windows),
                       quantized.outputs(part, dtypes, forms, family.sliced_columns), accumulators,
                       tuple(name for name in ('matrix', MATRIX_TAIL, 'paired', *formed_streams(formed))
                             if name in blocks),
                       () if interpret else gathered_streams(gathered, ranges),
                       copied=tuple(((block_m, block_k), dtype)
                                    for name in ('rows', JOINED) if name in blocks), whole=whole,
                       exchanged=True, parts=parts, scale_loads=loads)


def _scale_tiles(block_m: int, block_n: int, block_k: int, dtype) -> dict:
    """Dew: a block-scaled step's scale streams (`gmm_allocations`'): its `block_m` rows' and its matrix's
    `block_n` columns' scales of its `block_k` depths, one a block (`product.block_format`), in their tiles
    (`mosaic_sm100.scale_tiles`)."""
    scale, per = block_format(dtype)
    return {'a_scales': (mosaic_sm100.scale_tiles(block_m, block_k // per), scale),
            'b_scales': (mosaic_sm100.scale_tiles(block_n, block_k // per), scale)}


def takes_parts(family: mosaic.Family) -> bool:
    """Dew: whether `family` stages a block wider than its widest swizzle in parts (`column_parts`): WGMMA,
    which reads it by descriptor at the swizzle its rows take."""
    return isinstance(family, mosaic_sm90.WgmmaIssuer)


def column_parts(family: mosaic.Family, columns: int, dtype) -> tuple[int, int] | None:
    """Dew: the column parts a block of `columns` its columns minor (a forward's matrix as it lies `[depth,
    width]`, a kernel gradient's cotangent) stages in on WGMMA, which reads it by descriptor at the swizzle
    its rows take: where they are wider than the
    widest swizzle but no whole number of them (160 bf16 columns, 320 bytes, which take a narrower), its
    widest swizzle's whole rows (128 columns) and the rest (32), each its own stream at its own swizzle
    (`TAIL`), a step's products one a part. None where its rows take the widest swizzle whole or fit in
    one, or on any other family (row 15790)."""
    widest = swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES)
    rest = columns % widest
    if not takes_parts(family) or columns < widest or not rest:
        return None
    return columns - rest, rest


def parts_staged(family: mosaic.Family, tiles: "Tiles", dtype, *, plain: bool) -> tuple[int, int] | None:
    """Dew: the column parts a tile stages its streamed block in (`column_parts`: a forward's matrix, a
    kernel gradient's cotangent), where its walk is `plain` (its stages read as loaded, summed by the tensor
    cores, stored once each, its outputs its products: a step's products then one a part, each stored as it
    is) and its output's chunks divide each part (`stores.staged_chunks`' `within` stores a part from its
    first chunk on; `parts_staging`, the staging that does); None where it stages it whole. The kernels
    (`mosaic_gpu.gmm`, `mosaic_tgmm.tgmm`) and their planner (`grouped_mosaic._Mosaic._parts`) read it
    alike."""
    parts = column_parts(family, tiles.block_n, dtype) if plain else None
    if parts is None or tiles.staging is None or any(part % tiles.staging[0] for part in parts):
        return None
    return parts


def parts_staging(parts: tuple[int, int], buffers: int = 2) -> tuple[int, int]:
    """Dew: an output staging (`Tiles.staging`) whose chunks divide each of a tile's column `parts`
    (`parts_staged`): their greatest common width a chunk, in `buffers` buffers."""
    return math.gcd(*parts), buffers


def side_columns(family: mosaic.Family, columns: int, read: int | None, axes_of: tuple) -> int:
    """The columns of a consumer's `columns`-wide tile each epilogue side operand stages at a time: the
    tile's where its walk copies them before its products (`mosaic_gpu._SideAwaits`, their latency under the
    products), or its epilogue reads out whole (`read` None) or a side runs (`axes.RUNS`); else, a family
    issuing its products apart from its consumers (tcgen05's, which loads them as it finishes), its
    read-out's chunk (`Issuer.chunks` at `read`), each chunk's copied as it is read out. Staged whole, a
    CTA pair's two 256-column side tiles held a mixture's down projection's gated pullback (its input
    gradient's epilogue) to a single CTA's 128 x 64 tile (row 16796)."""
    if family.issues_in_consumers or read is None or any(axes.RUNS in side_axes for side_axes in axes_of):
        return columns
    return min(read, family.chunk_columns(columns))


def side_boxes(family: mosaic.Family, side_axes: tuple) -> tuple:
    """Selections along a side's leading whole axis. Register loads take one entry
    in its own vector or tile layout. A tensor map takes as many as its box holds.
    None denotes a single copy of the entire view."""
    entries = axes.whole_of(side_axes[0]) if side_axes else None
    if entries is not None:
        if not family.copies_vectors:
            return tuple(range(entries))
        limit = family.copy_extent
        if limit is not None and entries > limit:
            return tuple(slice(i, i + n) for i, n in stores.column_spans(entries, limit))
    return (None,)


class SidePlan(NamedTuple):
    """How a consumer stages its tile's epilogue side operands (`side_plan`): the columns of the tile it
    stages a side along them at a time (`staged`: the tile's where it stages each whole), and whether it
    stages each so (`chunked`), a read-out chunk at a time, every other once a tile."""

    staged: int
    chunked: tuple[bool, ...]
    copies: tuple[int, ...]

    @property
    def whole(self) -> bool:
        """Whether it stages every side whole, once a tile."""
        return not any(self.chunked)

    def pieces(self, columns: int) -> list[tuple[int, int]]:
        """The pieces, each its first column and its columns, a `columns`-wide tile's chunked sides are copied
        in, each as its read-out reaches it: its issuer's read-out chunks (`stores.column_spans`, as
        `Tcgen05Issuer.chunks` reads them out), as its launch copies them and its price reads them
        (`pricing.side_awaits`): a 160-column tile staged 64 at a time 64, 64 and 32."""
        return stores.column_spans(columns, self.staged)

    def slots(self, slots: int) -> tuple[int, ...]:
        """Each side's stagings: a chunked side's the tile's `slots` (`Tiles.side_slots`), another's one."""
        return tuple(slots if chunked else 1 for chunked in self.chunked)


def side_plan(family: mosaic.Family, columns: int, read: int | None, axes_of: tuple) -> SidePlan:
    """How a consumer of a `columns`-wide tile read out `read` columns at a time stages each epilogue side
    operand on `axes_of` (`SidePlan`), as its launch allocates (`gmm_allocations`), copies
    (`mosaic_gpu._finished`) and prices them (`pricing.side_awaits`): a side along the tile's columns a
    read-out chunk at a time where its family loads them so (`side_columns`), each next chunk's copied as
    the last one's is read out, in its tile's slots (`Tiles.side_slots`); a side not along them (a row's
    value, a group's) whole, once a tile, one copy beside its first chunk's. Restaged a chunk at a time, a
    B300's adapted shift copied each of its six sources' shares, a row's value each, into two slots once a
    chunk (row 17914's review)."""
    staged = side_columns(family, columns, read, axes_of)
    chunked = tuple(staged < columns and 'columns' in axes.held(side_axes) for side_axes in axes_of)
    return SidePlan(staged if any(chunked) else columns, chunked,
                    tuple(len(side_boxes(family, side)) for side in axes_of))


def side_shapes(family: mosaic.Family, part: tuple[int, int], read: int | None, axes_of: tuple
                ) -> tuple[SidePlan, tuple[tuple[int, ...], ...]]:
    """A consumer's staging of each epilogue side operand on `axes_of` at its `part` of a tile (rows,
    columns): its plan (`side_plan`) and each side's staged shape, a chunked side's a chunk's columns, an
    axis held whole its whole extent (`axes.whole_axis`), as its launch allocates it (`gmm_allocations`) and
    its price reads it (`pricing.side_awaits`)."""
    plan = side_plan(family, part[1], read, axes_of)
    return plan, tuple(axes.named(axes.held(side_axes), {**axes.run_columns(
        {'rows': part[0], 'columns': plan.staged}, side_axes), **axes.whole_extents(side_axes)})
        for side_axes in axes_of)


def copied_early(family: mosaic.Family, *, whole: bool) -> bool:
    """Whether a tile's epilogue side tiles are copied under its products (`mosaic_gpu._SideAwaits.early`):
    staged whole (`whole`), in a role that finishes the tile issuing them before it awaits the products:
    tcgen05's epilogue at any turns, a family whose consumers issue their own products at one accumulator
    turn. A balanced tail's tile more than one program walks (`tail.Tail.segment`'s walkers) is the
    exception, whichever program combines it loading its own as it finishes (`_SideAwaits.awaited`)."""
    return whole and (not family.issues_in_consumers or family.turns == 1)


def tgmm_allocations(tiles: "Tiles", family: mosaic.Family, *, lhs_dtype, rhs_dtype,
                     prologue_axes: tuple, prologue_dtypes: tuple, out_dtype, k_major: bool = False,
                     step_scaled: bool = False, block_scaled: bool = False, unstaged: bool = False,
                     gathered: tuple[bool, ...] = (False, False), interpret: bool = False,
                     whole: bool = False, parts: tuple[int, int] | None = None,
                     formed: int | None = None, ranges: int = 1, epilogue_axes: tuple = (),
                     epilogue_dtypes: tuple = (),
                     scale_loads: scales_of.ScaleLoads | None = None) -> Allocations:
    """Dew: `tgmm`'s allocations at `tiles` (`Allocations`): a ring for the rows, the cotangent and each
    prologue side operand with rows that follows the steps (`stepped_sides`), each side operand without rows'
    staging, each epilogue side operand's staging at a consumer's share of the tile (`epilogue_axes` its
    axes over the gradient's depth rows and width columns, `epilogue_dtypes` theirs), the consumers' meeting
    where they prepare their stages (not `unstaged`, `rows_unstaged`), and its output's share of the tile; a
    cluster's depth tiles reading the cotangent's blocks alike, which they load once between them
    (`Allocations.shared`), but where its rows are gathered; the rings a producer
    gathers compiled (`gathered`: whether the rows' and the cotangent's are a table's, `gathered_rings`); its
    one fp32 accumulator a consumer's share of the tile, held apart from a step's product where its stages
    are rewritten (`unstaged` false, `Allocations.apart`), and `whole`, whether every store is a whole tile
    (`stores_whole`). `parts`, its cotangent's columns in parts (`column_parts`): a block and an
    accumulator each. `step_scaled`, a step's row of scales streamed beside its rings, or loaded by its
    epilogue as `scale_loads` plans (`gmm_allocations`'); `block_scaled`, both
    operands' block-scale tiles (a rows-contiguous call's, `_scale_tiles`). `formed`, an fp32 product's bf16
    parts (`mosaic_gpu.formed_count`), which each consumer forms of its depth share of the rows' stage and of
    the cotangent's whole, staged in buffers of its own (`mosaic_tgmm._formed_stages`)."""
    block_m, block_n, block_k = tiles.block_m, tiles.block_n, tiles.block_k
    stepped, _, fixed = stepped_sides(family, prologue_axes, 'rows')
    extent = {'rows': block_k, 'depth': block_m}
    # A rows-contiguous call's blocks lie depth (or width) by rows, the rows their minor axis.
    blocks = {'ring_0': ((block_m, block_k) if k_major else (block_k, block_m), lhs_dtype),
              'ring_1': ((block_n, block_k) if k_major else (block_k, block_n), rhs_dtype),
              **(scales_of.blocks(block_m, block_n) if step_scaled and scale_loads is None else {}),
              **(_scale_tiles(block_m, tile_columns(tiles, family), block_k, lhs_dtype)
                 if block_scaled else {}),
              **{f'ring_{2 + position}': (axes.named(axes.held(prologue_axes[i]), extent),
                                          prologue_dtypes[i]) for position, i in enumerate(stepped)}}
    if step_scaled and scales_of.windowed(family) and scale_loads is None:
        raise ValueError("a launch scaling each window in its epilogue states its scale loads "
                         "(`step_scales.loads_of`)")
    held = family.staging('fixed', [(axes.named(axes.held(prologue_axes[i]), extent),
                                     typed(prologue_dtypes[i])) for i in fixed], tiles.warpgroups)
    # Two consumers meet at their halves' boundaries (`_staged_halves`); one meets none, nor do two reading
    # their stages as loaded.
    meeting = (family.meeting(tiles.warpgroups),) if tiles.warpgroups > 1 and not unstaged else ()
    # A consumer's share of the tile's rows by the columns its accumulators hold: a pair's both
    # (`tile_columns`), each stream's slot a multiprocessor's block.
    part = (tiles.share, tile_columns(tiles, family))
    columns = (part[1],) if parts is None else parts
    if parts is not None:
        blocks = {**blocks, 'ring_1': ((block_k, parts[0]), rhs_dtype),
                  TAIL: ((block_k, parts[1]), rhs_dtype)}
    shared = () if gathered[1] else ('ring_1',) if parts is None else ('ring_1', TAIL)
    parted = () if formed is None else tuple(
        family.staged_memory((tiles.warpgroups, formed, block_k, columns), jnp.bfloat16)
        for columns in (tiles.share, block_n))
    sides = family.staging('side', [(axes.named(axes.held(side_axes), {'rows': part[0], 'columns': part[1]}),
                                     typed(side)) for side_axes, side in zip(epilogue_axes, epilogue_dtypes,
                                                                             strict=True)], tiles.warpgroups)
    windows = [] if scale_loads is None else scales_of.window_buffers(family, tiles, part[1], scale_loads)
    return Allocations(blocks, (sides['side_smems'], sides['side_barriers'], held['fixed_smems'],
                                held['fixed_barriers'], list(parted), windows, *meeting),
                       ((part, jnp.dtype(out_dtype)),),
                       tuple(((tiles.share, width), jnp.float32) for width in columns),
                       shared, () if interpret else gathered_rings(gathered, ranges),
                       summed=True, copied=(((block_m, block_k), lhs_dtype),), whole=whole,
                       apart=not unstaged, exchanged=True, parts=parts, scale_loads=scale_loads)


def stores_whole(rows: int, row_tile: int, *, dense: bool = True, scattered: bool = False) -> bool:
    """Whether every store a launch makes of its outputs' `rows` (as it allocates them: a product's walked
    rows, `row_tiles.output_rows`; a kernel gradient's depth) is a whole tile from its window's first row
    (`Allocations.whole`): a dense call's, each tile from its own first row (a kernel gradient's every tile,
    each group's gradient its own), whose rows are whole tiles of `row_tile` rows (a product's cluster's row
    tiles side by side, `mosaic_gpu._stored_rows`; a kernel gradient's tile, `mosaic_tgmm._tgmm_place`), its
    rows landing where they are walked (no scatter); a grouped product's tiles store their group's rows from
    wherever the group starts in them."""
    return dense and not scattered and rows % row_tile == 0


def stepped_sides(family: mosaic.Family, axes_of: tuple, stepping: str) -> tuple[tuple, tuple, tuple]:
    """Dew: which side operands a launch streams with its steps (each with the `stepping` axis, but a vector a
    family does not copy, `mosaic.Family.copies_vectors`, its tile's axes those it holds, `axes.held`), which
    its step reads from global memory (such a vector), and which it loads once a tile (none with the
    `stepping` axis)."""
    stepped = tuple(i for i, side_axes in enumerate(axes_of)
                    if stepping in side_axes and (len(axes.held(side_axes)) > 1 or family.copies_vectors))
    read = tuple(i for i, side_axes in enumerate(axes_of) if stepping in side_axes and i not in stepped)
    fixed = tuple(i for i, side_axes in enumerate(axes_of) if stepping not in side_axes)
    return stepped, read, fixed


def operand_streams(rewritten: bool) -> tuple[str, ...]:
    """Dew: the streams of a product's operands, one barrier pair between them (`Family.streams`' `joined`,
    CUTLASS's PipelineTmaAsync for A and B): `gmm`'s rows and matrices, `tgmm`'s rows (`ring_0`) and cotangent
    (`ring_1`; each one's tail too where in parts); a step's loads of them awaited once and their slots
    given back once, where two pairs a step took the consumers two waits and two arrivals (row 5666); none
    where a role of the family's own `rewritten` rewrites a slot, its release its own."""
    return () if rewritten else ('rows', JOINED, 'matrix', MATRIX_TAIL, 'paired', 'ring_0', 'ring_1', TAIL)


def multicast(tiles: Tiles, family: mosaic.Family, matrices: tuple[str, ...]) -> tuple[str, ...]:
    """Dew: the streams a cluster's programs share (`mosaic.Family.streams`' multicast): its `matrices`, the
    group's blocks its row tiles load once between them, where its cluster's programs each run a tile of
    their own; none on a family whose products span the pair (`mosaic.Transport.pairs_product`, each CTA
    loading its half of the pair's block) or of one program a cluster. The one statement the kernel's
    streams and the planner's (`Allocations.scope`) both read: the planner's multicast a pair's streams
    refused, so no pair's tile was ever legal."""
    return matrices if tiles.cluster > 1 and not family.pairs_product else ()


def gathered_rings(gathered: tuple[bool, ...], ranges: int = 1) -> tuple[str, ...]:
    """Dew: a kernel gradient's gathered rings, `ring_0` the rows', `ring_1` the cotangent's, of whether each
    is a table's, and the rows' further column ranges' where the rows are (`ring_{2 + i}`, its first
    `ranges - 1` stepped prologue sides, `gathered_streams`')."""
    held = tuple(name for name, taken in zip(('ring_0', 'ring_1'), gathered, strict=True) if taken)
    return (*held, *(f'ring_{2 + i}' for i in range(ranges - 1) if gathered[0]))
