"""A tile's rows on their way to global memory, every Mosaic family's (`mosaic`): the output staged a
swizzle's row of columns at a time through two chunk buffers (`output_staging`), a value written to its shared
buffer and its rows stored by a ladder of static-extent copies (`staged_rows`, `store_rows`), or scattered
row by row where a table says (`Scattered`)."""

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels.templates import copies, resources, swizzling

if TYPE_CHECKING:
    from dew.nn.kernels.templates.rings import Ref


@dataclasses.dataclass(frozen=True)
class Scattered:
    """An output whose row `i` lands at row `table[i]` of `ref` (a product's rows written where a
    permutation says, `staged_rows`: a mixture of experts' slots in token order, row 1376), `table` an int32
    ref over the stored rows, a negative entry a row stored nowhere (padding); `interpreted`, copied a row at
    a time, where no lane-level code runs."""

    ref: Any
    table: Any
    interpreted: bool = False


STAGED_BYTES = 128
"""The widest row, in bytes, a consumer stages an output in at a time: a swizzle's row. A consumer's 256
bf16 columns written to shared memory as one 512-byte row conflicted on its banks far more often than in
two 256-byte halves, the kernel measured slower; 128-byte chunks, two of them buffered (`output_staging`),
stage a 256-column bf16 tile in half its width, which leaves the ring a stage more (unmeasured for
conflicts at 128 bytes)."""

OUTPUT_BUFFERS = 2
"""The chunk buffers a consumer stages an output tile through: one written while the last one's store
reads it."""


@dataclasses.dataclass(frozen=True)
class Registers:
    """A staged chunk's copy out through the warpgroup's registers where its GPU has no TMA store
    (`mosaic_sm80.Mma`'s, `swizzling.copied`), each copy done as it returns: Mosaic GPU orders no thread's
    shared-memory accesses against another's, so the warpgroup meets (`synced`, `mosaic.synced`) before a
    buffer another thread may still read is written, and once it is written before any thread copies it."""

    synced: Callable[[], None]



class Output(NamedTuple):
    """An output tile a family stages (`Family.output_staging`, `persist`'s stores): its `shape` (its rows and
    tile columns) and stored `dtype`, `divisor` tile columns a stored column (a packed form's: NVFP4's codes
    two to a byte, its scales one a 16-column block), each staged chunk written into its buffer by
    `write(buffer, piece)` from the chunk's tile columns (its issuer's `written` where None: a packed form's
    packing). `transposed`, stored `[columns // divisor, rows]`, its rows contiguous (a block-scaled
    product's scales as its consumer reads them: a 128-row share's 128 bytes of E8M0 or 512 of fp32 a
    stored row, whatever the tile's width): its chunk's buffer `[chunk // divisor, rows]`, stored whole at
    its share's first row, the tensor's bound clipping the rows past its last (`transposed_rows`), or, a
    share of a grouped tile's rows or one passing the rows' end where no bound clips it (`clipped_rows`),
    those rows alone by its threads (`staged`). `narrowed`, its value
    already a `divisor`-th of the tile's columns as its epilogue computes it (a wide gated product's hidden
    activation, one of each gate and up column pair, `templates.gemm.wide`), stored as computed, a chunk's
    `chunk // divisor` columns, placed in its own columns (its caller's `place`). `reduces`, its `write`
    reduces each block of a row's columns (a reduced or summed form's, `quantized.BlockRows`), for which
    Mosaic GPU's lowering reserves its kernel's reduction scratch (`Family.reduction_scratch`)."""

    shape: tuple[int, int]
    dtype: jax.typing.DTypeLike
    divisor: int = 1
    write: Callable | None = None
    transposed: bool = False
    narrowed: bool = False
    reduces: bool = False

    @classmethod
    def of(cls, output: "Output | tuple[tuple[int, int], jax.typing.DTypeLike]") -> "Output":
        """`output` as an `Output`: a plain `(shape, dtype)` pair stored as it is computed."""
        return output if isinstance(output, cls) else cls(output[0], output[1])


def staged_columns(columns: int, dtypes, *, swizzle: int = STAGED_BYTES,
                   packed: tuple[Output, ...] = (), piece: int | None = None) -> int:
    """The columns of each chunk a consumer stages a `columns`-wide output tile in: the most that divide the
    tile within `swizzle` bytes of the widest output, a swizzled row's (`STAGED_BYTES` by default; a
    192-column tile's bf16 output in chunks of 64); where outputs are stored packed (`packed`, each
    `Output`'s divisor and form), the least multiple of it dividing the tile whose stored rows each stage
    (`_packed_refusal`: a 128-column tile's NVFP4 scales, 8 bytes a row, stage at 256) within the `piece`
    its issuer emits at once (`Issuer.chunk_columns`: a tcgen05 tile's 64), the tile's width where none does
    (which `staging_refusal` refuses)."""
    within = columns if piece is None else math.gcd(columns, piece)
    if not packed:
        return math.gcd(within, swizzle // max(jnp.dtype(dtype).itemsize for dtype in dtypes))
    # A narrowed output stores a swizzle's row of its own columns a chunk where the tile holds one, its
    # tile columns that many times its divisor; staged beside any other output, a chunk is bounded by each
    # one's own row, the least of them.
    narrowing = (min(output.divisor for output in packed)
                 if len(dtypes) == len(packed) and all(output.narrowed for output in packed) else 1)
    chunk = math.gcd(within, narrowing * swizzle // max(jnp.dtype(dtype).itemsize for dtype in dtypes))
    return next((wider for wider in range(chunk, within + 1, chunk)
                 if not within % wider and _packed_refusal(wider, packed) is None), columns)


def _packed_refusal(chunk: int, packed: tuple[Output, ...]) -> str | None:
    """Why a chunk of `chunk` tile columns stores no whole rows of each of `packed`'s outputs, None where
    it does: each one's divisor dividing the chunk; its buffer (`[rows, chunk // divisor]`, a transposed
    one's `[chunk // divisor, rows]`, `Output.transposed`) at most `copies.BOX_ELEMENTS` along each axis, its
    stored row (the inner axis) whole `copies.ROW_BYTES`-byte units by its dtype's bits (a packed fp4's half
    byte), and the buffer whole `copies.SHARED_ALIGNMENT`-byte units, so each buffer of their stack starts
    aligned for its tensor copy."""
    for output in packed:
        name, bits = jnp.dtype(output.dtype).name, jax.dtypes.itemsize_bits(output.dtype)
        rows = output.shape[0]
        if chunk % output.divisor:
            return f"a chunk of {chunk} columns holds no whole {output.divisor}-column blocks"
        stored = chunk // output.divisor
        outer, inner = (stored, rows) if output.transposed else (rows, stored)
        if not copies.whole_rows(inner, output.dtype):
            return (f"a chunk of {chunk} columns stored {output.divisor} a column in {name} is no whole "
                    f"{copies.ROW_BYTES}-byte TMA rows")
        if max(outer, inner) > copies.BOX_ELEMENTS:
            return (f"a chunk of {chunk} columns stages a {outer} x {inner} {name} buffer, past a tensor "
                    f"map's {copies.BOX_ELEMENTS} a dimension")
        if outer * inner * bits % (8 * copies.SHARED_ALIGNMENT):
            return (f"a chunk of {chunk} columns stages a {outer} x {inner} {name} buffer of no whole "
                    f"{copies.SHARED_ALIGNMENT} bytes, so its stack's next starts unaligned")
    return None


def output_staging(columns: int, dtypes, staging: tuple[int, int] | None = None, *,
                   piece: int | None = None, packed: tuple[Output, ...] = ()) -> tuple[int, int]:
    """The columns of each chunk a consumer stages a `columns`-wide output tile in (`staged_columns`) and
    the chunk buffers it holds (`OUTPUT_BUFFERS`, at most its chunks), or `staging`'s (chunk columns,
    buffers) where a launch states them: the tile's output staged in its chunks' shared memory rather than
    its whole width, CUTLASS's sub-tiled epilogue, which leaves the mainloop's ring the rest of the block
    (its StageCountAutoCarveout). Fewer buffers or narrower chunks leave the ring a stage more where the
    block falls a stage short (an sm120 GEMM's 128 x 256 tile, row 5634). Refused where it holds no
    staging (`staging_refusal`). The chunk is in tile columns; an output stored packed (`packed`,
    `Output.divisor`) holds its chunk's stored columns."""
    if (refusal := staging_refusal(columns, dtypes, staging, piece=piece, packed=packed)) is not None:
        raise ValueError(refusal)
    chunk, buffers = ((staged_columns(columns, dtypes, packed=packed, piece=piece), OUTPUT_BUFFERS)
                      if staging is None else staging)
    return chunk, min(columns // chunk, buffers)


def chunk_staging(output: Output, consumers: int, staging: tuple[int, int] | None = None, *,
                  piece: int | None = None):
    """Each of `consumers`' chunk buffers of `output` (`output_staging`'s chunks and buffers, `staging`'s
    where stated), not its whole tile: `[consumers, buffers, *block]`, a packed output's block its chunk's
    stored columns (`Output.divisor`), a transposed one's `[columns, rows]` (`staged_chunks`' buffers)."""
    rows, columns = output.shape
    packed = (output,) if output.divisor > 1 or output.transposed else ()
    chunk, count = output_staging(columns, (output.dtype,), staging, piece=piece, packed=packed)
    stored = chunk // output.divisor
    return plgpu.SMEM((consumers, count, *((stored, rows) if output.transposed else (rows, stored))),
                      output.dtype)


def staging_refusal(columns: int, dtypes, staging: tuple[int, int] | None = None, *,
                    piece: int | None = None, packed: tuple[Output, ...] = ()) -> str | None:
    """Why a `columns`-wide output tile of `dtypes` stages in no chunks of `staging`'s (chunk columns,
    buffers), its derived ones where none is stated (`output_staging`), None where it does: what a launch's
    candidate asks of a pin before it takes it (a GEMM's tile's). A chunk divides the tile and the `piece`
    its issuer emits at once (`Issuer.chunk_columns`, the tile's width where none is given): a tcgen05 tile
    of 128 columns emits pieces of 64, which a 128-column chunk does not hold. A stated chunk stores whole
    TMA rows in each of `dtypes` (`copies.ROW_BYTES`), by each dtype's bits (a packed fp4's half byte): a bf16
    output's chunk of 4 columns, 8 bytes a row, is refused here rather than by the tensor map it lowers
    to. Outputs stored packed (`packed`, whose dtypes `dtypes` are) are refused where a chunk, stated or
    derived, stores no whole rows of them (`_packed_refusal`): a 128-column tile's NVFP4 scales. A chunk's
    rows of no whole 128-byte units stored from a group's first row, and a transposed output's share passing
    the rows' end, store whatever their chunk (`staged`)."""
    chunk, buffers = ((staged_columns(columns, dtypes, packed=packed, piece=piece), OUTPUT_BUFFERS)
                      if staging is None else staging)
    if chunk < 1 or columns % chunk or (piece or columns) % chunk or buffers < 1:
        return (f"a {columns}-column output tile emitted {piece or columns} columns at once stages in no "
                f"{buffers} buffers of {chunk} columns")
    partial = [jnp.dtype(dtype).name for dtype in dtypes if not copies.whole_rows(chunk, dtype)]
    if staging is not None and not packed and partial:
        return (f"a stated chunk of {chunk} columns stores no whole {copies.ROW_BYTES}-byte TMA rows in "
                f"{', '.join(partial)}")
    return _packed_refusal(chunk, packed)


def clipped_rows(ref, rows: int, columns: int, registers: Registers | None) -> bool:
    """Whether a transposed output's whole shares of `rows` rows, `columns` stored columns a chunk, may pass
    the rows' end of `ref` (`[columns, extent]`) where no copy's bound clips them: a copy through registers
    (`Registers`), or one column a chunk, one contiguous run, which Mosaic GPU copies by a linear bulk copy
    clamped at the whole tensor's end, not its row's (`launch_context.async_copy`), which would write the
    next column's first rows (row 14312: a 136-row output's one-column chunk at 128-row shares). Such a
    share's rows within the tensor are stored by the warpgroup's threads (`staged`)."""
    return ref.shape[-1] % rows != 0 and (registers is not None or columns == 1)


def written(smem, value: jax.Array, *, ordered: bool = False, optimized: bool = True) -> None:
    """`value` written to the shared buffer `smem` in its dtype: by an optimized transfer from its layout
    where `optimized`, else as it lies (a plain tile, which no optimized transfer takes the warpgroup's
    layout into: a scratch tile's rows, a split row's halves, an fp32 sum's own tile); `ordered`, taking none
    of the warpgroup barriers Pallas puts before and after a store (`unsafe_no_auto_barrier`), where its
    caller orders every other access of `smem` around it: a wait's barrier before it, past every earlier
    read of `smem`, and `plgpu.commit_smem`'s fence and barrier after it, before any copy or thread reads it
    (`stored`, `staged`)."""
    if ordered or not optimized:
        plgpu.store(smem, value.astype(smem.dtype), optimized=optimized, unsafe_no_auto_barrier=ordered)
    else:
        smem[...] = value.astype(smem.dtype)


def buffer_waits(chunks: int, buffers: int) -> tuple[int, ...]:
    """For each of a tile's `chunks` chunks staged through `buffers` buffers in turn (chunk c in buffer
    c % buffers, `output_staging`), the TMA store groups that may still be reading shared memory as the
    chunk's buffer is written again (`plgpu.wait_smem_to_gmem`'s count): the fewest groups any run issues
    after that buffer's last store, each chunk at least one group (`staged_rows`: a group a copy its rows
    take; a share storing no rows stages no chunk, `staged_chunks`). Before a buffer is rewritten its last
    group is older than those, so it has been read; another output's groups between them only make it older. A
    chunk past the first `buffers` (c >= buffers) wrote its buffer `buffers` chunks before, `buffers - 1`
    groups since; one of the first rewrites the buffer the tile before last stored, at its chunk L (the last
    of that buffer's, `L % buffers == c`), `chunks - 1 - L` of that tile's groups and this tile's `c` since.
    Every tile of a launch stages the same chunks (its value's static width: a ragged last tile's rows and
    columns clipped by TMA, not fewer chunks), and a tile that stores nothing (an inactive one, or a share of
    no rows) stages no chunk and issues no group, so the tile before is the last that stored. Waiting for none
    (each chunk's count 0) drained both buffers before every write: a pair of 32-column chunks of an emulated
    B200's gathered kernel gradient waited on the other buffer's store too."""
    waits = []
    for chunk in range(chunks):
        if chunk >= buffers:
            waits.append(buffers - 1)
            continue
        last = chunk + buffers * ((chunks - 1 - chunk) // buffers)
        waits.append(chunks - 1 - last + chunk)
    return tuple(waits)


def column_spans(columns: int, width: int) -> list[tuple[int, int]]:
    """`columns` `width` at a time, each span its first column and its width, the last clipped to what is
    left, one span of all of them where they are no wider: the partition `column_chunks` slices a value by,
    its shape alone (a plan's, before any value), and a dQ reducer's chunks (`_PlacedDq.pieces`, row
    8813)."""
    if width >= columns:
        return [(0, columns)]
    return [(first, min(width, columns - first)) for first in range(0, columns, width)]


def chunked(value: jax.Array, view, smem) -> list[tuple[jax.Array, "Ref"]]:
    """`value` and its `view` a chunk of `smem`'s columns at a time (`column_chunks`), the last chunk's place
    clipped as its piece is."""
    width = smem.shape[-1]
    if width >= value.shape[-1]:
        return [(value, view)]
    return [(piece, view.at[..., pl.ds(first, piece.shape[-1])])
            for first, piece in column_chunks(value, width)]

@dataclasses.dataclass(frozen=True)
class StagedWriter:
    """A staged epilogue writer passed to `stored` / `Family.stored` in place of a register array:
    `write(smem)` populates the shared staging buffer `smem` (or writes directly when `smem is None`).
    `ordered`: its writes take none of Pallas's store barriers (`written`'s `ordered`, `Issuer.written`'s),
    `stored`'s own ordering them as it orders a register array's."""

    write: Callable[["Ref | None"], None]
    ordered: bool = False


def stored(parts, views, *, smem, wait: bool = True, entered: bool = False) -> None:
    """Each of `parts` (a register array or a `StagedWriter`) written whole to its view of `views` through
    shared memory: through the one buffer `smem` in turn, a chunk of its columns at a time where `smem` is
    narrower (`chunked`), the buffer reused once its copy has read it; or, `smem` a tuple of distinct tiles
    one a part, each whole in its own, every part written before one fence and barrier and their copies one
    store group (`_stored_apart`). The last copies' reads waited for unless `wait` is false, when they stay
    in flight, one store group (`Family.store_wait`). A write takes no barrier of its own (`written`'s
    `ordered`): one barrier before the first orders it after every earlier access of its buffer (the one
    ending the caller's wait just before, `entered`, else its own), a wait's between two parts through one
    buffer, and `plgpu.commit_smem`'s fence and barrier the copies after it (Pallas's barrier before and
    after each store, and the commit's, met a GDN states walk's chunk 18 times). Its writes to global memory
    land on their own: a reader of them within the launch waits for them where it makes them visible
    (`Family.visible`, `kept`, a partial's exchange), so no wait for them follows every store (on a B200 a
    full wait's L1 invalidate, `CCTL.IVALL`, took 1.5% to 7% of the recurrence launches' warp stalls)."""
    if isinstance(smem, tuple):
        _stored_apart(parts, views, smem, wait=wait, entered=entered)
        return
    pieces = [piece for part, view in zip(parts, views, strict=True)
              for piece in ([(part, view)] if isinstance(part, StagedWriter) else chunked(part, view, smem))]
    last = len(pieces) - 1
    for index, (part, view) in enumerate(pieces):
        _staged(part, smem, entered=entered or index > 0)
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(smem, view)
        if index < last or wait:
            plgpu.wait_smem_to_gmem(0, wait_read_only=True)


def _stored_apart(parts, views, tiles: tuple, *, wait: bool, entered: bool) -> None:
    """`stored` through a tile of each part's own (`tiles`): every part written whole into its tile, one
    fence and barrier past them all (`plgpu.commit_smem`), their copies issued together and committed as
    one store group, its reads waited for unless `wait` is false. A part wider than its tile raises
    (`ValueError`): its chunks would take its tile in turn, a wait between each."""
    for index, (part, view, tile) in enumerate(zip(parts, views, tiles, strict=True)):
        if not isinstance(part, StagedWriter) and len(chunked(part, view, tile)) > 1:
            raise ValueError(f"a part of {part.shape[-1]} columns fits no tile of {tile.shape[-1]} whole")
        _staged(part, tile, entered=entered or index > 0)
    plgpu.commit_smem()
    last = len(tiles) - 1
    for index, (view, tile) in enumerate(zip(views, tiles, strict=True)):
        plgpu.copy_smem_to_gmem(tile, view, commit_group=index == last)
    if wait:
        plgpu.wait_smem_to_gmem(0, wait_read_only=True)


def _staged(part, smem, *, entered: bool) -> None:
    """`part` written into `smem` for its copy (`stored`), its write taking no barrier of its own
    (`written`'s `ordered`, a `StagedWriter`'s own): past a barrier of its threads first unless one has just
    ordered it after every earlier access of `smem` (`entered`). A writer whose writes take Pallas's
    barriers (`StagedWriter.ordered` false) meets them alone."""
    if isinstance(part, StagedWriter):
        if part.ordered and not entered:
            _met()
        part.write(smem)
        return
    if not entered:
        _met()
    written(smem, part, ordered=True)


def _met() -> None:
    """The warpgroup's threads past every access of shared memory before it (`mosaic.synced`)."""
    from dew.nn.kernels import launches
    from dew.nn.kernels.templates import mosaic  # it builds on this module

    mosaic.synced(bool(launches.interpreting()))


EXCHANGED_COLUMNS = 32
"""An fp32 partial's columns a chunk of its bulk exchange moves (`PartialBuffers`): 128 bytes a row, the
widest TMA swizzle's, whose box a row of it fills."""


class PartialBuffers(NamedTuple):
    """A consumer's shared buffers a tile's fp32 partial moves through in bulk (`Family.fixed_up`'s exchange,
    a balanced tail's): two chunks of `EXCHANGED_COLUMNS` of its rows (`smem`, swizzled as TMA copies them)
    and a barrier each, which a chunk's load from the workspace arrives on: the consumers' barriers
    (`barriers`) from its own first (`base`), a barrier array taking one index."""

    smem: Any
    barriers: Any
    base: Any


@dataclasses.dataclass(frozen=True)
class Stores:
    """A consumer's `store(output, value, ref, place, within=None)` (what a persistent launch's `finish`
    takes, `Family.persist`), and the buffers its tile's partial moves through in bulk (`partials`,
    `Family.fixed_up`'s `exchange`), None where its family moves partials as its threads' loads and stores."""

    write: Callable
    partials: PartialBuffers | None = None

    def __call__(self, output, value, ref, place, within=None):
        return self.write(output, value, ref, place, within=within)


def exchanged_staging(staging, consumers: int, rows: int):
    """`staging`, a launch's first output's chunk buffers (`output_staging`'s, `[consumers, ...]`), allocated
    with the fp32 partial's exchange chunks (`plgpu.RefUnion`: an exchange and its consumer's stores never
    live at once, the exchange done before its tile's stores and after its last tile's), where a consumer's
    staging is exactly a consumer's chunks' bytes, so each consumer's exchange lies in its own staging, not a
    neighbour's, and its shared memory is as its planner sized it; None where it is not (the partials then
    moved by the threads' loads and stores)."""
    chunks = plgpu.SMEM((consumers, 2, rows, EXCHANGED_COLUMNS), jnp.float32,
                        transforms=swizzling.swizzle_transforms(jnp.float32, 128))
    # A packed dtype's bytes as its allocator counts them (two 4-bit elements a byte).
    held = math.prod(staging.shape[1:]) * jax.dtypes.itemsize_bits(staging.dtype) // 8
    if staging.shape[0] != consumers or held != 2 * rows * EXCHANGED_COLUMNS * 4:
        return None
    return plgpu.RefUnion(staging, chunks)


def exchange_barriers(consumers: int):
    """The exchange's barriers (`PartialBuffers.barriers`), a pair a consumer, which a persistent launch of a
    family moving partials in bulk scopes (`RingFamily.persist_scratch`, `persist`)."""
    return plgpu.Barrier(num_barriers=2 * consumers)


def column_chunks(value: jax.Array, width: int) -> list[tuple[int, jax.Array]]:
    """`value` `width` of its columns at a time, each chunk with its first column, the whole where it is no
    wider (`column_spans`): a stage narrower than the tile it moves (CUTLASS's sub-tiled epilogue,
    `staged_columns`)."""
    spans = column_spans(value.shape[-1], width)
    if len(spans) == 1:
        return [(0, value)]
    return [(first, value[..., first:first + span]) for first, span in spans]


def staged_chunks(smem, value: jax.Array, ref, place: tuple, *, write: Callable = written,
                  waits: tuple[int, ...] | None = None, divisor: int = 1, transposed: bool = False,
                  narrowed: bool = False, within: tuple[int, int] | None = None,
                  registers: Registers | None = None) -> None:
    """A consumer's share `value` of an output tile staged through its chunk buffers (`smem`, `[buffers,
    rows, columns]`) a buffer's columns at a time (`column_chunks`) and stored to `ref` at `place`
    (`(row_start, first, stored, column, *ladder)`, `staged_rows`), each chunk's buffer written once the
    store groups `waits` leave in flight no longer read it: the caller's own schedule of them, where its
    chunks' groups run otherwise than one output's tiles in turn, else `buffer_waits`'. A share storing no
    rows (a ragged last tile's second consumer's) stages nothing: no buffer written, no group issued, so
    every chunk staged commits at least one (`buffer_waits`). An output stored packed (`divisor`,
    `Output.divisor`) stages a buffer's columns times it of the tile a chunk, stored at its tile column over
    it; `transposed` (`Output.transposed`), its buffer `[columns, rows]`, stored whole (`transposed_rows`),
    or, a share of its tile's rows alone (a grouped tile's), those rows by its threads;
    `narrowed` (`Output.narrowed`), its value and `place` already its stored columns, a buffer's at a time.
    `within` (the value's first column in its tile and the tile's columns, where an epilogue reads its tile
    out a part at a time, `hooks.ReadOut.columns`): its chunks the tile's from that column on, each in its
    turn's buffer, waiting as the tile's whole sequence of chunks does. With `registers`, each chunk copied
    out through the warpgroup's registers (`Registers`), not by TMA."""
    pl.when(place[2] > 0)(functools.partial(staged, smem, value, ref, place, write=write, waits=waits,
                                            divisor=divisor, transposed=transposed, narrowed=narrowed,
                                            within=within, registers=registers))


def staged(smem, value: jax.Array, ref, place: tuple, *, write: Callable = written,
           waits: tuple[int, ...] | None = None, divisor: int = 1, transposed: bool = False,
           narrowed: bool = False, within: tuple[int, int] | None = None,
           registers: Registers | None = None) -> None:
    """`staged_chunks`' chunks staged whatever rows `place` stores: each its buffer's wait, its write and
    its stores."""
    buffers, width = smem.shape[0], smem.shape[-2 if transposed else -1]
    row_start, first, stored, column, *ladder = place
    # A transposed share's rows stored whole by one copy, or, a share of its tile's rows alone (a grouped
    # tile's, from mid-tile), by its threads (`gathered.transposed_share`).
    partial = transposed and not stored_whole(first, stored, smem.shape[-1])
    if isinstance(ref, Scattered):
        if registers is not None:
            raise ValueError("a scattered output's rows land through a table no copy through registers takes")
        if divisor > 1 or transposed:
            raise ValueError("a scattered output's rows land a row at a time as computed, none packed")
    elif not narrowed and not transposed:
        if divisor > 1 and (ladder[1] if len(ladder) > 1 else 1) == 1 and ref.shape[-1] % width:
            # A rung of one row is one contiguous run, which Mosaic GPU copies by a linear bulk copy clamped
            # at the whole tensor's end, not its row's (`launch_context.async_copy`): a last chunk past the
            # row's end would write into the next row.
            raise ValueError(f"a packed chunk of {width} columns copied a row at a time over "
                             f"{ref.shape[-1]} columns runs its last chunk into the next row")
    # A narrowed value and its place are its stored columns already (its caller's: a tile's column over the
    # divisor is no multiple of the stores' tiling the lowering can prove); a packed one's its tile's.
    chunks = column_chunks(value, width if narrowed else width * divisor)
    # A part of its tile (`within`): its chunks the tile's from its first column's on, in that turn; from a
    # traced column (a rolled read-out's, `Issuer.rolled_chunks`), each chunk's wait its own count of the
    # tile's schedule (`buffer_waits`), chosen by its traced place (`_scheduled_wait`).
    offset, total = (0, len(chunks)) if within is None else (
        within[0] // (width * divisor), -(-within[1] // (width * divisor)))
    scheduled = buffer_waits(total, buffers) if waits is None else ()
    if waits is None and isinstance(offset, int):
        waits = scheduled[offset:]
    threaded = (not isinstance(ref, Scattered) and not narrowed and not transposed and registers is None
                and _unaligned(width * jax.dtypes.itemsize_bits(smem.dtype) // 8, first, stored, ladder))
    if threaded and divisor > 1:
        raise ValueError("a packed output's rows land from a share's first row alone (whole shares, "
                         "`quantized.forms_refusal`), its copies starting at aligned addresses")
    # Where a tile's chunks issue a TMA group on some tiles and none on others (`_counted`), a count of
    # groups names no buffer's last store: every group drained before a buffer is written again (row 17739).
    counted = _counted(smem, ref, registers, threaded=threaded, partial=partial, transposed=transposed)
    for chunk, (start, piece) in enumerate(chunks):
        if registers is None and not counted:
            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
        elif registers is None and waits is not None:
            plgpu.wait_smem_to_gmem(waits[chunk], wait_read_only=True)
        elif registers is None:
            _scheduled_wait(scheduled, offset + chunk)
        elif chunk == 0 or buffers == 1:
            # The buffer's last copy (the tile before's, or the last chunk's) read by every thread; past the
            # first, two buffers' last copy precedes the meeting after the chunk between.
            registers.synced()
        at = column + start if narrowed else (column + start) // divisor
        buffer = smem.at[(offset + chunk) % buffers]
        if partial:
            _transposed_share(buffer, piece, ref, row_start, first, stored, at, write=write)
            continue
        if transposed:
            _transposed_whole(buffer, piece, ref, row_start, at, write=write, registers=registers)
            continue
        if threaded:
            _rows_share(buffer, piece, ref, row_start, first, stored, at)
            continue
        staged_rows(buffer, piece, ref, row_start, first, stored, at, *ladder, write=write,
                    registers=registers)
    if registers is not None:
        # Every thread's copies read before any goes on (a scoped buffer's memory taken by its next owner).
        registers.synced()


def _counted(smem, ref, registers, *, threaded: bool, partial: bool, transposed: bool) -> bool:
    """Whether each of a tile's chunks issues one TMA store group on every tile, as `buffer_waits`' counts
    take them: a share its threads store issues none (`_rows_share`'s short of its tile's rows,
    `_transposed_share`), so a launch whose tiles' shares are stored so on some tiles and by copies on
    others (a threaded share, a transposed share past the rows' end where a copy's bound clips it,
    `clipped_rows`) issues one on some tiles and none on others. A pair of 32-column buffers, a tile's full
    share copied then the next tile's partial one stored by its threads, waited for one group outstanding on
    its second chunk: the first tile's last copy, still reading the buffer the second chunk wrote."""
    if threaded or partial:
        return False
    if not transposed:
        return True
    buffer = smem.at[0]
    return clipped_rows(ref, buffer.shape[-1], buffer.shape[0], registers) is False


def _scheduled_wait(scheduled: tuple[int, ...], index: jax.Array | int) -> None:
    """A chunk's wait at its traced place `index` in its tile (a rolled read-out's, `staged`): the count its
    place takes in the tile's schedule (`buffer_waits`), each count a branch of one switch on the place, so
    no chunk waits on stores its own place leaves in flight (a 192-column tile's three chunks over two
    buffers wait for 0, 2 and 1 groups, where the fewest of them, 0, drained both buffers twice a tile)."""
    counts = tuple(dict.fromkeys(scheduled))
    if len(counts) == 1:
        plgpu.wait_smem_to_gmem(counts[0], wait_read_only=True)
        return
    jax.lax.switch(index, [functools.partial(plgpu.wait_smem_to_gmem, count, wait_read_only=True)
                           for count in scheduled])


def _unaligned(row_bytes: int, first, stored, ladder: list) -> bool:
    """Whether a compiled chunk's row ladder (`store_rows`, its rungs `ladder`'s first two) of `row_bytes`
    rows, from `first` for `stored` rows (each where known as it traces), may start a tensor copy at no
    aligned shared address (`row_starts_aligned`; row 14182: an ordinary 32-column bf16 chunk of a grouped
    tile started its copy 64 bytes into a row, which faults on an RTX PRO 6000), so its share stores by
    `_rows_share`; an interpreted ladder copies from any row."""
    from dew.nn.kernels import launches

    most = ladder[0] if ladder else 1
    least = ladder[1] if len(ladder) > 1 else 1
    return launches.interpreting() is False and not row_starts_aligned(
        row_bytes, first if isinstance(first, int) else None, least, most,
        stored if isinstance(stored, int) else None)


def _rows_share(buffer, piece: jax.Array, ref, row_start, first, stored, column) -> None:
    """A chunk `piece` of a share whose row ladder may start a copy off an aligned address (`_unaligned`),
    written to `buffer` as it lies (no optimized transfer: the threads read its plain addresses) and its
    rows `first` to `first + stored` stored to `ref` at `column` and row `row_start + first`: by one tensor
    copy from the buffer's first row where the share stores its every row, else by the warpgroup's threads,
    whose stores start anywhere (`swizzled_rows_out`, a share of a grouped tile beside another group's)."""
    rows = buffer.shape[0]
    plgpu.store(buffer, piece.astype(buffer.dtype), optimized=False)
    whole = jnp.logical_and(first == 0, stored == rows)

    @pl.when(whole)
    def _():
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(buffer, ref.at[pl.ds(row_start, rows), pl.ds(column, buffer.shape[1])])

    @pl.when(jnp.logical_not(whole))
    def _():
        swizzled_rows_out(buffer, ref, row_start, first, stored, column, swizzle=swizzling.UNSWIZZLED)


def _transposed_share(buffer, piece: jax.Array, ref, row_start, first, stored, column, *,
                      write: Callable) -> None:
    """A transposed output's chunk `piece` written to `buffer` and its share's rows `first` to `first +
    stored` alone stored to `ref` at `column` and `row_start` by the warpgroup's threads
    (`gathered.transposed_share`)."""
    from dew.nn.kernels.templates import gathered  # it builds on `Ring`

    write(buffer, piece)
    gathered.transposed_share(buffer, ref, row_start, first, stored, column)


def _transposed_whole(buffer, piece: jax.Array, ref, row_start, column, *, write: Callable,
                      registers: Registers | None) -> None:
    """A transposed output's whole share's chunk `piece` stored at `column` and `row_start`
    (`transposed_rows`), or, a share passing the rows' end where no copy's bound clips it (`clipped_rows`),
    its rows within them by the warpgroup's threads (`_transposed_share`)."""
    rows, extent = buffer.shape[-1], ref.shape[-1]
    past = clipped_rows(ref, rows, buffer.shape[0], registers) and row_start + rows > extent
    if isinstance(past, bool):
        if past:
            _transposed_share(buffer, piece, ref, row_start, 0, extent - row_start, column, write=write)
        else:
            transposed_rows(buffer, piece, ref, row_start, column, write=write, registers=registers)
        return

    @pl.when(past)
    def _():
        _transposed_share(buffer, piece, ref, row_start, 0, extent - row_start, column, write=write)

    @pl.when(jnp.logical_not(past))
    def _():
        transposed_rows(buffer, piece, ref, row_start, column, write=write, registers=registers)


def stored_whole(first, stored, rows: int) -> bool:
    """Whether a store from row `first` of `stored` rows writes its `rows`-row window whole, both known as it
    traces: the Python ints 0 and `rows`."""
    return isinstance(first, int) and first == 0 and isinstance(stored, int) and stored == rows


def rungs(most: int, least: int = 1) -> list[int]:
    """The rungs a ladder of row copies takes (`store_rows`), largest first: each power of two from the
    largest no more than `most` down to `least`, each copied once, by its bit of the rows stored."""
    found, size = [], most
    while size >= least:
        found.append(1 << int(math.log2(size)))
        size //= 2
    return found


def row_starts_aligned(row_bytes: int, first: int | None, least: int = 1, most: int = 1,
                       stored: int | None = None) -> bool:
    """Whether every copy of a chunk's row ladder (`store_rows`, its `rungs`) from row `first` (None where
    known only as it runs, a grouped tile's group) starts its shared source at a `copies.SHARED_ALIGNMENT`-
    byte address: a bulk tensor copy's (the CUDA Programming Guide's asynchronous copies, Tables 26 and 28;
    a store from another faults on an RTX PRO 6000), every rung held to it, a one-row rung too (Mosaic GPU
    copies one linearly only where its source is unswizzled and contiguous, which a ladder's staging does
    not state). With `stored`, the rows known as it traces, the copies its bits take (each rung at `first`
    plus the larger rungs taken); else every count's, a rung below the largest starting at `first` plus a
    multiple of twice its rows. From an unknown first row, only where its rows are whole units (row 14182: a
    grouped tile's 32-column bf16 chunk started a copy 64 bytes into a row). A derivation reads it to derive
    no tile whose store a trace refuses (`_unaligned`, `staged`)."""
    unit = copies.SHARED_ALIGNMENT
    if row_bytes % unit == 0:
        return True
    if first is None:
        return False
    ladder = rungs(most, least)
    if stored is not None:
        starts, at = [], first
        for rung in ladder:
            if stored & rung:
                starts.append(at)
                at += rung
        return all(start * row_bytes % unit == 0 for start in starts)
    return first * row_bytes % unit == 0 and all(2 * rung * row_bytes % unit == 0 for rung in ladder[1:])


def transposed_rows(smem, value: jax.Array, o_gmem, row_start, column, *, write: Callable = written,
                    registers: Registers | None = None) -> None:
    """`value`, a chunk of a share's tile columns, written to the shared buffer `smem` (`[columns, rows]`,
    the share's rows contiguous, `write`'s packing: `Output.transposed`) and stored whole to `o_gmem`
    (`[columns, rows]`) at `column` and the share's first row `row_start`, one TMA copy its own store group:
    its rows its box's inner extent, which no partial ladder takes in whole 16-byte units, so a share stores
    all its rows, the tensor's bound clipping those past its last. Its caller (`staged`) stores a share
    whose first row and rows are not the static 0 and the share's (a grouped tile's, a share ending
    mid-tensor) by its threads, and one passing the rows' end where no bound clips it (`clipped_rows`). With
    `registers`, copied through them (`Registers`)."""
    write(smem, value)
    view = o_gmem.at[pl.ds(column, smem.shape[0]), pl.ds(row_start, smem.shape[1])]
    if registers is not None:
        registers.synced()
        swizzling.copied(smem, view)
        return
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(smem, view)


def staged_rows(smem, value: jax.Array, o_gmem, row_start, first, stored, column, most: int,
                least: int = 1, *, write: Callable = written, registers: Registers | None = None) -> None:
    """`value` written to the shared buffer `smem` in its dtype (`write`: its issuer's, `Issuer.written`),
    made visible to TMA, and its rows `first` to `first + stored` stored to `o_gmem` at row
    `row_start + first` and `column` (`store_rows`), each copy its own TMA store group, as CUTLASS's
    epilogue commits each of its stores (`tma_store_arrive`): a chunk of rows commits at least one
    (`buffer_waits` counts a chunk's stores so). One group over a chunk's
    ladder (its copies uncommitted, one commit after them) left Hopper's warpgroup-MMA consumer a register
    short under CUDA 13's ptxas at 128x256 tiles, the persistent walk's bound spilled (row 8669). The
    copies stay in flight (the caller waits before `smem` is written again). A
    `Scattered` output's rows each land where its table says, copied by the warpgroup's threads
    (`gathered.scattered_rows`), done when it returns, its value written unoptimized (no TMA copy reads the
    buffer, whose plain layout has no optimized transfer from a warpgroup MMA's). With `registers`, its rows
    copied through them (`Registers`, `swizzling.copied`), at most a copy's rows at a time
    (`resources.copied_rows`)."""
    if isinstance(o_gmem, Scattered):
        plgpu.store(smem, value.astype(smem.dtype), optimized=False)
        plgpu.commit_smem()
        from dew.nn.kernels.templates import gathered  # it builds on `Ring`

        gathered.scattered_rows(smem, o_gmem, row_start, first, stored, column)
        return
    write(smem, value)
    if registers is not None:
        registers.synced()
        store_rows(smem, o_gmem, row_start, first, stored, column, most, least, copy=swizzling.copied,
                   widest=resources.copied_rows(smem.shape[1], smem.dtype))
        return
    plgpu.commit_smem()
    store_rows(smem, o_gmem, row_start, first, stored, column, most, least)


def store_rows(o_smem, o_gmem, row_start, first, stored, column, most: int, least: int = 1,
               copy: Callable = plgpu.copy_smem_to_gmem, widest: int | None = None) -> None:
    """Rows `first` to `first + stored` of `o_smem` to `o_gmem` at row `row_start + first` and `column`, in a
    power-of-two ladder of static-size `copy`s (a TMA store's descriptor has static extents; `copied`
    moves the rows through registers where a GPU has no TMA), the largest `most` rows', the smallest
    `least` (`stored` a multiple of it: a rung below it is never taken, and none is emitted); with
    `widest`, in copies of at most `widest` rows, whole ones first (a copy through registers holds its
    rows: `resources.copied_rows`)."""
    start, size = first, most
    if widest is not None and widest < most:
        for whole in range(most // widest):
            @pl.when(stored // widest > whole)
            def _(whole=whole):
                copy(o_smem.at[pl.ds(first + whole * widest, widest)],
                     o_gmem.at[pl.ds(row_start + first + whole * widest, widest),
                               pl.ds(column, o_smem.shape[1])])

        start, size = first + stored // widest * widest, widest - 1
    for rung in rungs(size, least):
        @pl.when(stored & rung != 0)
        def _(start=start, rung=rung):
            copy(o_smem.at[pl.ds(start, rung)],
                 o_gmem.at[pl.ds(row_start + start, rung), pl.ds(column, o_smem.shape[1])])

        start = start + (stored & rung)


def swizzled_rows_out(smem, o_gmem, row_start, first, stored, column, *, swizzle: int) -> None:
    """Rows `first` to `first + stored` of `smem` (`[rows, width]`, staged at `swizzle` bytes:
    `swizzling.staged`) to `o_gmem` at row `row_start + r` and `column`, by the warpgroup's threads, each a
    16-byte piece of a row at a time read where the staging's swizzle put it (`rime.schedule_staged_address`)
    and its global store predicated on its row being stored: the copy reads whole swizzled tiles, where a
    ladder of row copies (`store_rows`) would slice a tile at any row, which a swizzled staging refuses
    below its 8-row tiles (CUTLASS's sm80 epilogue's predicated stores). Done when it returns: the threads
    meet before and after it."""
    scalar = plgpu.Layout.WG_SPLAT(())
    dest = o_gmem.at[:, pl.ds(column, smem.shape[1])]
    transforms = () if swizzle == swizzling.UNSWIZZLED else swizzling.swizzle_transforms(smem.dtype, swizzle)
    plgpu.inline_mgpu(arg_types=(plgpu.RefType(transforms), plgpu.RefType(), scalar, scalar, scalar))(
        SwizzledPieces(swizzle))(smem, dest, jnp.asarray(row_start, jnp.int32), jnp.asarray(first, jnp.int32),
                                 jnp.asarray(stored, jnp.int32))


@dataclasses.dataclass(frozen=True)
class SwizzledPieces:
    """`swizzled_rows_out`'s body (`plgpu.inline_mgpu`'s, `gathered.swizzled_pieces` at `swizzle`): a form of
    its own type, so a launch holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    swizzle: int

    def __call__(self, ctx, smem, dest, start, first, stored) -> None:
        del ctx
        from dew.nn.kernels.templates import gathered  # its lane-level helpers build on `Ring`

        gathered.swizzled_pieces(smem, dest, gathered.splat_value(start), gathered.splat_value(first),
                                 gathered.splat_value(stored), swizzle=self.swizzle)
