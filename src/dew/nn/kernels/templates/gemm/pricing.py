"""Dew: a GEMM tile's facts and its walk's prices on a device (`mosaic_gpu`'s launches): the bundle a tile
runs on and the rows and columns it spans (`family_of`, `tile_rows`, `tile_columns`), one step's time on a
multiprocessor (`step_seconds`, its shared memory's bytes `step_shared_bytes`), and the walks the derivation
prices from them: a launch's walk (`Walk`, its split `best_splits`) and a dense product's balanced last
wave (`balanced_tail`, `handoff_steps`, `fixes_up`)."""

import contextlib
import dataclasses
import fractions
import functools
import itertools
import math
import operator
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import jax.numpy as jnp
from jax import dtypes

from dew._rime import facts as unit_cost
from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import bundles, fed, mosaic, mosaic_sm90, product as product_of, tail as tail_of
from dew.nn.kernels.templates.gemm.boundaries import zeroed_atoms
from dew.nn.kernels.templates.gemm.tiling import Tiles, TilesTemplate as TilesTemplate

if TYPE_CHECKING:
    from dew.nn.kernels.templates.gemm.row_tiles import Census


def family_of(tiles: "Tiles", dtype, target: targets.GpuTarget | None = None) -> mosaic.Family:
    """The bundle a tile runs on: the one it names (`Tiles.family`, `bundles.named`) for `target` (the active
    GPU `generation.gpu_target()` where None), at the accumulator turns and scale span the tile holds
    (`turned`), specialized for a consumer's share of the tile's rows and the columns its accumulators hold
    (`tile_columns`, `mosaic.Issuer.specialized`, rows 11885, 12011)."""
    family = turned(bundles.named(tiles.family, dtype, generation.gpu_target() if target is None else target),
                    tiles)
    if family is None:
        raise ValueError(f"{tiles}: its bundle holds no {tiles.turns} accumulator turns or scale span "
                         f"{tiles.scale_span}")
    return family.specialized(tiles.share, tile_columns(tiles, family))


def turned(family: mosaic.Family, tiles: "Tiles") -> mosaic.Family | None:
    """`family`, a tile's bundle, at the accumulator turns (`Tiles.turns`, `mosaic.Family.turned`) and the
    scale span (`Tiles.scale_span`, `mosaic.Family.spanned`) the tile holds: itself where the tile states
    neither; None where it takes no such count."""
    turned = family if tiles.turns is None else family.turned(tiles.turns)
    if turned is None:
        return None
    issued = turned.staging_chunks(tiles.staging)
    return issued.spanned(tiles.scale_span, (tiles.block_m, tile_columns(tiles, issued)))


def tile_columns(tiles: "Tiles", family: mosaic.Family) -> int:
    """The output columns a tile's accumulators hold (`cluster_columns` of its shape)."""
    return cluster_columns(tiles.block_n, tiles.cluster, family)


def entry_floor(tiles: "Tiles", family: mosaic.Family) -> int:
    """The registers a thread of a launch at `tiles` launches with at least (`resources.Launch.entry`): its
    consumers' products into their fp32 accumulators assemble within the program's launch share, whatever a
    consumer's raise (`Issuer.entry_floor`): an H100's 192 x 256 tile over three consumers, each product 64
    x 256, took 154 registers of the 128 its four warpgroups launch with, and ptxas refused it (C7602)."""
    return family.entry_floor([(tiles.share, tile_columns(tiles, family), jnp.float32)])


def cluster_columns(block_n: int, cluster: int, family: mosaic.Family) -> int:
    """The output columns the accumulators of a tile `block_n` wide on a cluster of `cluster` CTAs hold: its
    `block_n`, or both CTAs' of a pair whose family's products span it (`mosaic.Transport.pairs_product`,
    tcgen05's pair: its tile twice a CTA's rows and columns, each CTA's accumulators its own rows by all
    the pair's columns)."""
    return block_n * (cluster if family.pairs_product else 1)


def tile_rows(tiles: "Tiles", family: mosaic.Family) -> int:
    """The output rows a cluster's tile spans (`cluster_rows` of its shape)."""
    del family
    return cluster_rows(tiles.block_m, tiles.cluster)


def row_grid(tiles: "Tiles", family: mosaic.Family, rows: int, groups: int = 0) -> int:
    """Cluster tiles over the output rows, including the possible group boundaries
    and unrouted tail. Use the same slot count as the table read by the launch."""
    from dew.nn.kernels.templates.gemm.row_tiles import row_slots

    return row_slots(rows, tile_rows(tiles, family), groups)


def cluster_rows(block_m: int, cluster: int) -> int:
    """The output rows a cluster of `cluster` CTAs' tile spans: each CTA's `block_m` its own, side by side,
    whether a pair's products span them (`cluster_columns`) or its CTAs multicast the blocks they read
    alike."""
    return block_m * cluster


def walked_tiles(extent: int, tile: int, groups: int | None, rows: int | None = None) -> int:
    """The tiles a walk over `extent` rows takes, `tile` a tile: every row's, or each of `groups`' rows its
    own tiles, each group past the first starting at most one tile more and no more groups starting than
    the call's `rows` (`extent` where None; their sizes the data's, so a statement of the most: a grouped
    launch's, `Walk.bounded`)."""
    whole = -(-extent // tile)
    return whole if groups is None else whole + max(min(groups, extent if rows is None else rows) - 1, 0)


def walked_shares(tiles: "Tiles", walked: int) -> int:
    """The consumer shares of `walked` tiles, each on every multiprocessor of its cluster and shared by
    `Tiles.sharing` consumers (a ping-pong's tile one consumer's), each walking the tile's steps: every share
    the walk schedules, one past its rows among them, whose loads and prologue run and whose products a
    predicate skips (`_idle`), which the emission counts as emitted."""
    return walked * tiles.cluster * tiles.sharing


def alike(tiles: "Tiles", family: mosaic.Family, *, rewriting: int, tail: bool, gradient=None
          ) -> tuple[tuple[int, ...], ...] | None:
    """Dew: the classes of a launch's places that count alike (`cost.Stated.alike`: each CTA's warpgroups in
    turn, its consumers then its producer). On warpgroup MMA's producer-fed rings (`mosaic_sm90.Wgmma`) each
    consumer issues and stores its own share and each CTA of a cluster loads its share of a multicast block,
    so the consumers across the cluster are one class and the producers another: one count each (row 16062).
    A kernel gradient's (`gradient`: its cotangent's dtype) consumers dividing its stage's zeroed atoms
    unevenly (`boundaries.zeroed_atoms`: 128 x 192's three 64-column atoms two and one, row 16238) count each
    in its own class across the cluster. None, every place counted, where a place's work is its own:
    ping-pong's consumers waiting apart on alternate tiles, a role rewriting the stage beside them, a balanced
    tail, consumer-fed rings (one consumer loads), and every other family (tcgen05's leader CTA issues a
    pair's products)."""
    if (not isinstance(family, mosaic_sm90.Wgmma) or isinstance(family, fed.ConsumerFed) or tiles.pingpong
            or rewriting or tail or family.pairs_product):
        return None
    roles, ctas, consumers = tiles.warpgroups + 1, range(tiles.cluster), range(tiles.warpgroups)
    atom, atoms_each = zeroed_atoms(family, jnp.bfloat16 if gradient is None else gradient, tiles.block_n,
                                    tiles.warpgroups)
    uneven = gradient is not None and atoms_each * tiles.warpgroups > tiles.block_n // atom
    shares = ((tuple(cta * roles + wg for cta in ctas) for wg in consumers) if uneven
              else (tuple(cta * roles + wg for cta in ctas for wg in consumers),))
    classes = (*shares, tuple(cta * roles + tiles.warpgroups for cta in ctas))
    return classes if any(len(each) > 1 for each in classes) else None


@dataclasses.dataclass(frozen=True)
class Walk:
    """Dew: a GEMM launch's walk at its tile, the one description its kernel states (`stated`, its
    `cost.Stated`: kernel-templates.md §6, a kernel's work read from what it emits) and its planner prices
    (`priced`, a `SplitWalk`), both from the same grid (row 14274): `grid`, the cluster tiles its rows take
    (`row_grid`) by the column tiles (`tile_columns`) of one of its outputs (a kernel gradient's groups,
    each its own); the cluster tiles it walks, `walked`, each `steps` deep (a kernel gradient's
    every set's steps together), a grouped walk's the most its groups take (`walked_tiles`: which rows they
    route and where each starts are the data's, so `bounded`); the tiles an even routing walks (`routed`,
    every set's together, a grouped walk's groups each its rows' own tiles), each `routed_steps` deep, which
    its planner prices (a grouped launch's typical walk, where its statement is its most); the tiles its
    programs finish (`slots`); the shares that issue (`issued`, where a predicate skips a shared tile's idle
    consumer) and its family's accumulator turns (`turns`, `SplitWalk.turns`). Where its call states its
    groups' sizes, their `census` (`row_tiles.Census`) gives both the statement and the planner the work
    of the products and stores
    (`stores`, the tiles it stores and finishes as `routed` counts its products'; `unread`, the bytes of its
    operands it reads none of), its grid its slots."""

    tiles: "Tiles"
    grid: tuple[int, int]
    walked: int
    steps: int
    routed: int
    routed_steps: int
    slots: int
    issued: int | None = None
    bounded: bool = False
    turns: int = 1
    census: "Census | None" = None
    stores: int | None = None
    unread: float = 0.0
    group_steps: tuple[int, ...] = ()
    """A kernel gradient's stated steps per group, including empty groups that still store."""

    def stated(self, *arrays, alike: tuple[tuple[int, ...], ...] | None = None) -> unit_cost.Stated:
        """The launch's statement of its cost (`cost.Stated`): the steps its walk takes, every share of its
        walked tiles (`walked_shares`) each `steps` deep, its loads and prologue every share's, a stated
        census's routed tiles' (`census`, its slots' work alone, row 17903); the steps its issuing shares
        take (`issued`, every share's where None); the tiles its programs finish (`slots`, each its finish's
        work once, row 14189; a census's stored tiles); the bytes each of `arrays`, the operands it is
        called with and its outputs, takes in memory once (`cost.stored`), but the bytes of them its census
        reads none of (`unread`, `Census.unread`); and whether its counts are the most its data takes
        (`bounded`, a census's its data's own); its places that count `alike` (`alike`). The model's share of
        its work its launch declares apart (`Family.kernel`'s `model_flops`)."""
        issued = None if self.issued is None else self.issued * self.steps
        if self.census is None:
            walked, finished = self.walked, self.slots
        else:
            walked = self.census.tiles * self.grid[1]
            finished = self.census.stores * self.grid[1] * self.tiles.splits
        steps = walked_shares(self.tiles, walked) * self.steps
        return unit_cost.Stated(steps, round(unit_cost.stored(*arrays) - self.unread), tiles=finished,
                                issued=issued, bounded=self.bounded and self.census is None, alike=alike)

    def priced(self, *, operand_bytes: float, held: int, width: int, stored: float, uniform_depth: bool,
               itemsizes: tuple[float, float], multiprocessors: int, step_seconds: float | None,
               bandwidth: float | None, launch_seconds: float | None,
               target: targets.GpuTarget | None = None,
               partial_bytes: float | None = None, serial: float = 0.0,
               tail: tail_of.Quote | None = None, finishing: float = 0.0, loaded: float = 0.0,
               awaited: "Awaits | None" = None, copied: float = 0.0,
               partial_load: float = 0.0, transpose_seconds: float = 0.0, clipped: tuple = (),
               tmem: float = 0.0, partial_tmem: float = 0.0) -> "SplitWalk | None":
        """Its routed walk as the planner prices it (`SplitWalk`), None where the device states no rate or it
        walks no tile: its CTAs' routed tiles over a wave of every program its multiprocessors run at once,
        each `routed_steps` at a multiprocessor's whole rate (`step_seconds`), its operands' `operand_bytes`
        streamed once at `bandwidth`, its `held` output rows by `width` stored at `stored` bytes an element
        and, split, their fp32 partials' passes (`partial_bytes` a slice's, `held` rows' by `width` where
        None) and their sum's launch (`launch_seconds`); `serial`, the seconds each step waits past its
        products on its program's chain (`summed_seconds`). `uniform_depth` means every store follows a full
        depth walk, not a typical group's estimated share of it; `tail`, its last wave's balanced tail where
        its launch takes one (`dense_tail`), whose saving its walk deducts (`SplitWalk.saved`); `finishing`,
        the seconds its epilogue's own work takes over the whole output at its device's rates (a fused loss's
        reduction of every logit), which its consumers issue tile by tile (`SplitWalk.finished`); `loaded`,
        the wait for a tile's tensor loads and store fences (`read_out_seconds`); `awaited`,
        the seconds a tile's consumer waits on its epilogue side tiles' copies past its products and the
        tiles of a program that wait so, every one where None (`side_awaits`); `copied`, the bytes an element
        of its output its finish's copies read of its side tiles (`Awaits.moved`'s, which `stored` leaves
        out), as its stored stream reads its sides (`SplitWalk.copied`). Its stored tiles its census's
        (`stores`: a call routing none of its rows stores and finishes them, row 17902), else its routed
        ones."""
        output = self.tiles.cluster * self.routed
        stores = output if self.stores is None else self.tiles.cluster * self.stores
        if step_seconds is None or bandwidth is None or stores == 0:
            return None
        awaits = Awaits() if awaited is None else awaited
        return SplitWalk(output, unit_cost.wave(multiprocessors, self.tiles.programs), self.routed_steps,
                         multiprocessors, operand_bytes, bandwidth, step_seconds,
                         held * width * 4 / bandwidth / step_seconds,
                         0.0 if launch_seconds is None else launch_seconds / step_seconds,
                         held * width * stored / bandwidth / step_seconds,
                         held * width * 4.0 if partial_bytes is None else partial_bytes, target, self.turns,
                         itemsizes, self.routed_steps if uniform_depth else 0, serial / step_seconds,
                         0.0 if tail is None else tail.saved, finishing / step_seconds, loaded / step_seconds,
                         self.tiles.warpgroups, awaited=awaits.seconds / step_seconds,
                         awaited_tiles=awaits.tiles, awaited_early=awaits.early,
                         awaited_pieces=awaits.pieces, awaited_bytes=awaits.moved, stores=stores,
                         copied=held * width * copied / bandwidth / step_seconds,
                         partial_load=partial_load / step_seconds, group_steps=self.group_steps,
                         transpose_seconds=transpose_seconds, clipped=clipped,
                         tmem=tmem / step_seconds, partial_tmem=partial_tmem / step_seconds)


def gmm_walk(tiles: "Tiles", family: mosaic.Family, *, rows: int, called: int | None, width: int,
             depth: int, groups: int | None, stated: "Census | None" = None) -> Walk:
    """`gmm`'s walk (`Walk`) over `rows` (its walked rows, padded to whole units; `called`, the call's,
    where fewer): its grid's cluster tiles over its rows, one more for each of `groups` (a grouped walk's
    boundaries and unrouted rows; None, a dense walk's) by its column tiles over `width`, each slice of a
    split tile its own slot; its pairs' row tiles walked (`walked_tiles`: a grouped walk's the most its
    groups take, no more of them nonempty than the call's rows), a column of tiles each, `depth` its steps'
    rows; routed, each nonempty group's rows (the call's split evenly among at most as many groups as rows)
    its own row tiles; its shares that issue where a tile is shared (`Tiles.sharing`): the call's rows
    walked a share's rows at a time, a grouped walk's one share more where a group past the first starts
    inside one (row 14227). Where the call states its groups' sizes (known on the host, `row_tiles.static`),
    its routing their `stated` census (`row_tiles.census`): the row tiles its table lays for them, not the
    call's rows split evenly (a skewed MoE's few full experts, row 17884), its shares that issue those
    holding a routed row (`Census.shares`, the rest idle: none of a group's bound past its last tile), and
    apart from them the tiles it stores, its unrouted rows' too (row 17902)."""
    columns = -(-width // tile_columns(tiles, family))
    grid = (row_grid(tiles, family, rows, 0 if groups is None else groups), columns)
    walked = walked_tiles(rows, tile_rows(tiles, family), groups, called) * columns
    routed_rows = rows if called is None else called
    # A bounded load supplies zeros past a short last column tile. Its MMA still runs in full.
    active = 1 if groups is None else min(groups, routed_rows)
    census = (active * row_grid(tiles, family, -(-routed_rows // max(active, 1))) if stated is None
              else stated.tiles)
    routed = census * columns
    issued = (None if tiles.sharing == 1
              else (walked_tiles(routed_rows, tiles.share, groups, routed_rows) if stated is None
                    else stated.shares) * columns)
    steps = -(-depth // tiles.block_k)
    return Walk(tiles, grid, walked, steps, routed, steps, grid[0] * grid[1] * tiles.splits, issued=issued,
                bounded=groups is not None, turns=walk_turns(tiles, family),
                census=stated, stores=None if stated is None else stated.stores * columns)


def read_out_seconds(tiles: Tiles, family: mosaic.Family, target, *, dtypes: tuple = (), forms=(),
                     read: int | None = None, accumulators: int = 1) -> float:
    """Charge each accumulator read and each output buffer's commit separately. A read
    piece can fill several store buffers, including a short final piece."""
    from dew.nn.kernels.templates import stores
    from dew.nn.kernels.templates.gemm import quantized

    columns = tile_columns(tiles, family)
    if not family.tensor_columns(columns, 1):
        return 0.0
    native = family.chunk_columns(columns)
    chunk = native if read is None else min(native, read)
    pieces = stores.column_spans(columns, chunk)
    size = tiles.share * columns
    seconds = 0.0
    if target.tmem_load_latency is not None:
        fixed, per_byte = target.tmem_load_latency
        seconds = accumulators * (len(pieces) * fixed + size * 4 * per_byte)
    if dtypes and target.fence_latency is not None:
        fixed, per_byte = target.fence_latency
        outputs = quantized.outputs((tiles.share, columns), dtypes, forms, family.sliced_columns)
        buffers = family.output_staging(outputs, tiles.warpgroups, tiles.staging)
        for output, buffer in zip(map(stores.Output.of, outputs), buffers, strict=True):
            span = buffer.shape[-2 if output.transposed else -1] * output.divisor
            commits = sum(-(-width // span) for _, width in pieces)
            seconds += commits * fixed + size * jnp.dtype(output.dtype).itemsize / output.divisor * per_byte
    return seconds


def finishing_seconds(work: unit_cost.Work | None, values: int, target) -> float:
    """Time for the epilogue's arithmetic over all its values at the device's rates."""
    if work is None:
        return 0.0
    units, _ = unit_cost.units(unit_cost.repeated(work, values), unit_cost.rates(target, device=True))
    return unit_cost.overlapped(units, target)


def walk_turns(tiles: "Tiles", family: mosaic.Family) -> int:
    """The turns a walk at `tiles` takes a tile's accumulator in (`SplitWalk.turns`): two where its consumers
    alternate whole tiles (`Tiles.pingpong`, CUTLASS's sm90 ping-pong: each consumer's epilogue stores its
    tile while the other's products fill its own), as tcgen05's two accumulators in tensor memory do; else
    the tile's own where it holds fewer (`Tiles.turns`), else its family's (`Family.turns`)."""
    return 2 if tiles.pingpong else family.turns if tiles.turns is None else tiles.turns


def tiled_walk(tiles: "Tiles", family: mosaic.Family, walked: int, steps: int) -> Walk:
    """A launch's walk (`Walk`) of `walked` tiles each `steps` deep, each its own slot, its tiles counted by
    the launch (a SYRK's triangle, a fused linear cross-entropy's vocabulary blocks), none of them priced by
    the GEMM planner."""
    return Walk(tiles, (walked, 1), walked, steps, walked, steps, walked, turns=walk_turns(tiles, family))


def tgmm_walk(tiles: "Tiles", family: mosaic.Family, *, rows: int, width: int, depth: int,
              called: int, groups: int, per: int | None, bounded: bool,
              group_steps: tuple[int, ...] = ()) -> Walk:
    """`tgmm`'s walk (`Walk`) of `groups` output sets each `rows` by `width`, its grid a set's cluster row
    tiles by its column tiles, every grid tile walked over the steps all its sets take together: `depth`
    rows (`called`, the call's) in steps, whole ones where no group starts within a step, else at most one
    more for each group past the first of `per` (`walked_tiles`; None, a run's whole steps or a
    rows-contiguous layout's), its statement `bounded` where those starts are the data's; routed, each set's
    tiles over an even share of the call's rows, each set its own slot."""
    grid = (row_grid(tiles, family, rows), width // tile_columns(tiles, family))
    steps = walked_tiles(depth, tiles.block_k, per, called)
    count = grid[0] * grid[1]
    sets = count * groups
    if group_steps:
        return Walk(tiles, grid, count, sum(group_steps), count * sum(n > 0 for n in group_steps),
                    max(group_steps), sets, turns=walk_turns(tiles, family), stores=sets,
                    group_steps=group_steps)
    routed_steps = -(-called // max(groups, 1) // tiles.block_k)
    return Walk(tiles, grid, grid[0] * grid[1], steps, sets, routed_steps, sets, bounded=bounded,
                turns=walk_turns(tiles, family))


class Piece(NamedTuple):
    """A piece of a tile's side tiles copied as its epilogue reaches it (`Awaits.pieces`): the bytes its
    copies move and the tile's columns it spans (`allocations.SidePlan.pieces`), whose epilogue the next
    piece's copies run under."""

    moved: float
    columns: int
    copies: int


class Awaits(NamedTuple):
    """A tile's wait on its epilogue side tiles' copies (`side_awaits`): its `seconds` (each copy's latency,
    and, copied before its products, its bytes at a copy's own rate), the `tiles` of a program that wait so
    in series (every tile of the busiest multiprocessor's over its programs where None), whether its copies
    were issued `early`, before its products, which its own walk then hides, the `pieces` they are staged
    in, each next piece's copied as the last one's is read out, which its epilogue hides
    (`SplitWalk.finished`): each piece's bytes and columns (`Piece`), its first's bytes carrying its sides
    held whole across its pieces, copied once beside its first chunk's, a ragged width's last piece its
    narrower columns (`allocations.SidePlan.pieces`), none where its pieces are copied in turn; and the bytes
    it copies as it
    finishes (`moved`), read on its finish's chain at its share of the memory's rate
    (`SplitWalk.awaited_bytes`), which its launch's stored stream then holds none of (each byte charged
    once), an overlapped walk's stream carrying them apart (`SplitWalk.copied`)."""

    seconds: float = 0.0
    tiles: int | None = None
    early: bool = False
    pieces: tuple[Piece, ...] = ()
    moved: float = 0.0


def side_awaits(family: mosaic.Family, part: tuple[int, int], read: int | None, sides: tuple, target, *,
                turns: int, slots: int = 1, tail: tail_of.Tail | None = None,
                during_finish: bool = False) -> Awaits:
    """The seconds a consumer's tile waits on its epilogue side tiles' copies past its products and the tiles
    of a program that wait so (`SplitWalk.awaited`, `awaited_tiles`), `sides` each side operand's axes and
    dtype, staged at its `part` of a tile at its read-out's `read` columns as its launch stages them
    (`allocations.side_plan`, `side_shapes`), at the target's measured seconds of a copy and of its bytes
    (`copy_latency`). Where staged a read-out chunk at a time, its chunked sides' pieces copied as it
    finishes, each next one's as the last one's is read out where it holds two `slots`
    (`Tiles.side_slots`), else in turn, its other sides once, beside its first piece's; staged whole, on
    every tile where they are copied as it finishes, and where they are copied before its products are
    awaited (`allocations.copied_early`) but its walk takes its accumulators in two `turns`: its finish,
    behind the last tile's, finds the products done, its copies' wait its own still (a B300's gated read at
    a one-CTA 128 x 64 tile, its sides copied so: 327 us against 329 us copied as it finished, wave 26).
    Copied as it finishes, its bytes are its finish's (`Awaits.moved`), at its share of the memory's rate
    among the copies its wave issues at once (`SplitWalk.finished`). At one turn its next products wait on
    its finish, its copies issued before its own products (`early`), which hide what of them they last (a
    rank-64 read's one step hides little, row 17895), their bytes its stored stream's; and on the tiles of
    its balanced `tail` that several programs walk, which whichever arrives last loads as it combines them:
    as many as the busiest program's range reaches (`_shared_reached`), in full. None where the target
    measures no copy (row 17645)."""
    from dew.nn.kernels.templates.gemm import allocations

    if not sides or target.copy_latency is None:
        return Awaits()
    plan, shapes = allocations.side_shapes(family, part, read, tuple(side_axes for side_axes, _ in sides))
    fixed, per_byte = target.copy_latency
    sized = [math.prod(shape) * jnp.dtype(dtype).itemsize
             for shape, (_, dtype) in zip(shapes, sides, strict=True)]
    # Independent sides load together. A side longer than its transport's
    # box issues several copies into distinct slices of its staging.
    first_copies = max(plan.copies)
    if not plan.whole:
        # Each piece's chunked bytes at its own columns, as its launch copies them (`SidePlan.pieces`: a
        # ragged width's last piece narrower).
        chunks = sum(size for size, chunked in zip(sized, plan.chunked, strict=True) if chunked)
        once = sum(sized) - chunks
        repeated = max(n for n, chunked in zip(plan.copies, plan.chunked, strict=True) if chunked)
        pieces = tuple(Piece(chunks * span // plan.staged + (once if first == 0 else 0),
                             span, repeated if first else first_copies)
                       for first, span in plan.pieces(part[1]))
        return Awaits(sum(piece.copies for piece in pieces) * fixed, pieces=pieces if slots > 1 else (),
                      moved=sum(piece.moved for piece in pieces))
    fixed *= first_copies
    if during_finish or turns > 1 or not allocations.copied_early(family, whole=True):
        return Awaits(fixed, moved=sum(sized))
    seconds = fixed + per_byte * sum(sized)
    return Awaits(seconds, early=True) if tail is None else Awaits(seconds, _shared_reached(tail))


def _shared_reached(tail: tail_of.Tail) -> int:
    """The most tail tiles several programs walk that one program's range reaches (`tail.Tail.bounds`), each
    of which it may combine, arriving last: a tile several walk is one an interior bound of the ranges falls
    within, off its edges (ranges [0, 2), [2, 5) and [5, 8) over two four-step tiles: the middle one
    reaches both)."""
    bounds = [int(bound) for bound in tail.bounds()]
    shared = {bound // tail.steps for bound in bounds[1:-1] if bound % tail.steps}
    return max((len(shared & set(range(lo // tail.steps, -(-hi // tail.steps))))
                for lo, hi in itertools.pairwise(bounds) if hi > lo), default=0)


class Decoded(NamedTuple):
    """An operand's decoded stage (`step_shared_bytes`' and `step_seconds`' `decoded`): the decoded `itemsize`
    its products read (0: decoded in registers into them, read from shared memory never), the `copies` of
    the stage its consumers decode a step, and a staged element's decode `work` (`templates.cost.Work`, its
    bit forms' issues by pipe, `BitForm.work`), None where its decode is unpriced. A plain `(itemsize,
    copies)` pair reads as one with no work."""

    itemsize: float
    copies: int
    work: unit_cost.Work | None = None


def scale_streams(tiles: "Tiles", family: mosaic.Family, dtype):
    """Scale ring spans and bytes per step on one CTA. A pair splits the
    left rows and replicates the right scales for all its columns."""
    scale, depth = product_of.block_format(dtype)
    per_row = tiles.block_k // depth * scale.itemsize
    return ((family.scale_spans.a_scales, tiles.block_m * per_row),
            (family.scale_spans.b_scales, tile_columns(tiles, family) * per_row))


class ScaleTraffic(NamedTuple):
    """Bytes through shared memory, copy work and the shared load warp's deadlines."""
    shared: float = 0.0
    work: float = 0.0
    base: float = 0.0
    mean: float = 0.0
    boundary: float = 0.0
    fraction: float = 0.0

    def overlapped(self, step: float) -> float:
        """Only the steps opening a scale box pay its exposed latency."""
        if step <= self.base:
            return self.mean
        return step + self.fraction * max(0.0, self.boundary - step)


UNSCALED = ScaleTraffic()


def scale_traffic(tiles: "Tiles", family: mosaic.Family, dtype, target, walks) -> ScaleTraffic:
    """Each box writes the whole slot, including a ragged tail. Only live
    steps move to tensor memory. The load warp visits the operand rings
    before the scales at each step. At a box boundary it must transfer
    the operands and both boxes within the operand ring's producer lead.
    A wider box saves issues but does not extend that lead."""
    fixed, per_byte = target.copy_latency or (0.0, 0.0)
    shared = copied = work = every = burst = fraction = 0.0
    for span, size in scale_streams(tiles, family, dtype):
        shared += size
        if walks is None:
            copied += size
            continue
        count = walks.boxes(span)
        if count:
            box = span * size
            copied += count * box / walks.total
            work += count * (fixed + box * per_byte)
            if span == 1:
                every += box
            else:
                # Both spanned streams use the tile's span and open together.
                burst += box
                fraction = count / walks.total
    if walks is None or not walks.total:
        return ScaleTraffic(shared + copied)
    operands = sum(step_staged_elements(tiles)) * dtypes.itemsize_bits(dtype) // 8
    lead = tiles.stages - 1
    base = (fixed + (operands + every) * per_byte) / lead
    mean = (fixed + (operands + copied) * per_byte) / lead
    return ScaleTraffic(shared + copied, work, base, mean, base + burst * per_byte / lead, fraction)


def step_seconds(tiles: "Tiles", target, itemsizes: tuple[float, float],
                 decoded: tuple = (None, None), *, issued, terms: int = 1,
                 gathered_dtypes: tuple = ((), ()), gathered_steps: bool = False,
                 scales: ScaleTraffic = UNSCALED
                 ) -> float | None:
    """One step of `tiles` on one multiprocessor, in seconds, the unit a launch's walk
    (`Walk.priced`) and a balanced tail (`handoff_steps`) price their walks in: the longer of its products'
    FLOPs at the multiprocessor's tensor rate for the dtype its MMA issues (`issued`, its caller's: an FP8
    operand's `Rates.eight` (`product_modes.eight`), fp32's TF32, every other the 16-bit rate, which packed
    operands decoded before their products take) and its operands' bytes through its shared memory at
    that memory's rate (`templates.cost.rates`, each the architecture's a clock at the part's clock; their
    units overlapped, `cost.units`), a step's `step_shared_bytes` of operands of `itemsizes` (the left's
    and the right's) in their `decoded` forms, and those forms' decodes on their busiest unit
    (`decode_seconds`); None where the target states no tensor rate. A pair's step is a CTA's: its rows by
    the pair's columns (`tile_columns`). `terms`, the products a step issues (an fp32 product's parts', each
    pair `product.terms` gives, `mosaic_gpu.formed_count`). `gathered_dtypes`, each operand's (the left's,
    the right's) gathered streams' element dtypes, one a stream its rings fill at their tables' rows (a
    product's rows and each further column range of theirs a stream, `allocations.gathered_streams`), none
    where ungathered,
    a kernel gradient's step's rows where `gathered_steps`: where its family fills them by four-row gathers
    (`mosaic.Transport.gathers_four_rows`), their instructions (`step_gathers`) a unit of their own at the
    die's measured seconds an instruction (`targets.GpuTarget.gather_latency`; its fixed seconds a latency the
    ring's stages overlap, as a step's copies'), none where it states none."""
    rates = unit_cost.rates(target, device=False)
    tensor = _tensor_rate(rates, issued, tiles.block_k)
    shared = rates.shared
    if tensor is None:
        return None
    family = family_of(tiles, jnp.bfloat16, target)
    columns = tile_columns(tiles, family)
    products = terms * 2 * tiles.block_m * columns * tiles.block_k / tensor
    moved = step_shared_bytes(tiles, family, itemsizes, decoded) + scales.shared
    if targets.tpu(target):
        # A TPU core (`multiprocessors == 1`, no inter-SM L2) DMAs each step's operand blocks from HBM into
        # VMEM, moves its fp32 accumulator through VMEM beside the operands, and pays per-step loop overhead.
        left, right = itemsizes
        dma_bytes = (tiles.block_m * left + columns * right) * tiles.block_k
        dma = dma_bytes / target.memory_rate if target.memory_rate else 0.0
        vmem = (moved + 2 * tiles.block_m * columns * 4) / shared if shared is not None else 0.0
        return max(products, dma, vmem) + (target.kernel_step_seconds or 0.0)
    staged = () if shared is None else (moved / shared,)
    gathers = any(gathered_dtypes) and family.gathers_four_rows
    gather = target.gather_latency if gathers else None
    if gather is not None:
        staged = (*staged, step_gathers(tiles, family, gathered_dtypes, target, steps=gathered_steps))
    return scales.overlapped(max(products, decode_seconds(tiles, decoded, rates), *staged))


def summed_seconds(tiles: "Tiles", target) -> float:
    """The seconds an exactly summed step of `tiles` waits past its products, on its program's chain, where
    its family waits on them before their partial's add (`mosaic.Issuer.serial_sums`): the waited product's
    fixed latency (`GpuTarget.product_latency`) and the add of every accumulator element, an fp32 instruction
    a lane (`Rates.cuda`); none on any other family. No stream hides it (`SplitWalk.serial`): a GH200's
    kernel gradients of the failing cell's six groups at one tile ran behind their tensor-core sums',
    which a wait hidden under the operands' stream priced equal."""
    family = family_of(tiles, jnp.bfloat16, target)
    if not family.serial_sums:
        return 0.0
    rates = unit_cost.rates(target, device=False)
    fixed, _ = target.product_latency or (0.0, 0.0)
    return fixed + (0.0 if rates.cuda is None else tiles.block_m * tile_columns(tiles, family) / rates.cuda)


def decode_seconds(tiles: "Tiles", decoded: tuple, rates: unit_cost.Rates) -> float:
    """A step's decodes (`step_seconds`), in seconds on the multiprocessor's busiest unit (`cost.units`: the
    integer ALU, the FMA pipe's integer multiply-adds and the issue slots they take), each decoded operand's
    staged elements `copies` times over at its form's `work` (`Decoded`), its units overlapped with the
    products' and the shared bytes' as theirs are with each other: the integer pipes a packed matrix's decode
    takes beside the tensor cores, which a step's price had left out (row 14106, algebra.md 7.4's consumer
    pricing a bit form through `Work`). Both operands' decodes summed before their units are priced, as
    they share each pipe; 0 where no form states its work. On an H100's legal packed tiles the decode is no
    bottleneck: it ties the shared bytes at the narrowest, two consumers decoding 8 tokens' rows."""
    elements = (tiles.block_m * tiles.block_k, tiles.block_n * tiles.block_k)
    stages = [(count, Decoded(*form)) for count, form in zip(elements, decoded, strict=True)
              if form is not None]
    works = [unit_cost.repeated(stage.work, count * stage.copies) for count, stage in stages
             if stage.work is not None]
    if not works:
        return 0.0
    priced, _ = unit_cost.units(functools.reduce(operator.add, works), rates)
    return max(priced)


def _tensor_rate(rates, issued, depth: int) -> float | None:
    """A step's throughput at the precision issued. Native NVFP4 issues both lengths in sequence."""
    if jnp.dtype(issued) == jnp.float4_e2m1fn and rates.nvfp4 is not None:
        product = unit_cost.nvfp4_product(1, depth, wide=rates.nvfp4_k96 is not None)
        return 2 * depth / unit_cost.units(product, rates)[0].tensor
    if product_of.eight(issued):
        return rates.eight or rates.tensor
    return (rates.tf32 or rates.tensor) if jnp.dtype(issued) == jnp.float32 else rates.tensor


def step_staged_elements(tiles: "Tiles") -> tuple[int, int]:
    """The elements a step of `tiles` stages on one CTA, its rows' block and its matrix's (a pair's CTA's
    half of the pair's columns, `block_n`)."""
    return tiles.block_m * tiles.block_k, tiles.block_n * tiles.block_k


GATHER_ROWS = 4
"""The rows one TMA gather instruction copies (`cp.async.bulk.tensor.2d...tile::gather4`)."""


def gather_load(block, dtype, family, target, *, right: bool) -> tuple[bool, float]:
    """Compare issue time for TMA gathers and aligned warp copies in one step.
    A warp owns complete eight-row tiles. In the vector layout every lane
    copies 16 bytes, and no lane can reach into another warp's rows."""
    from dew.nn.kernels.templates import gathered, swizzling

    height, width = block
    stated = family.right_swizzle(dtype, width) if right else None
    layout = family.stream_swizzle(block, dtype, stated)
    swizzle = gathered.swizzled(block, dtype) if layout is None else layout
    span = swizzling.swizzle_columns(dtype, swizzle)
    count = height // GATHER_ROWS * -(-width // span)
    gather = target.gather_latency
    if gather is None:
        return False, 0.0
    issued = count * gather[1]
    rate = target.copy_latency
    size = width * jnp.dtype(dtype).itemsize
    if (right and not family.pairs_product and rate is not None
            and size * swizzling.TILE_ROWS % (16 * target.multiprocessor.warp_threads) == 0):
        copied = height * size * rate[1]
        if copied < issued:
            return True, copied
    return False, issued


def step_gathers(tiles: "Tiles", family: mosaic.Family, gathered_dtypes: tuple, target, *, steps: bool
                 ) -> float:
    """The time a CTA spends issuing loads of a step's gathered blocks of `tiles`, each operand's
    gathered streams of their `gathered_dtypes` (the left's, the right's: a dtype a stream, each stream its
    own block of the operand's, `step_seconds`'; none where ungathered): `GATHER_ROWS` rows an
    instruction a piece of a row, its pieces the spans of the ring's own swizzle its row takes
    (`gathered.Gathers`: two an 8-row tile at the slot's swizzle, `gathered.swizzled`: a 192-byte row three
    of 64 bytes); a product's rows its tile's (`block_m`, each `block_k` deep), a kernel gradient's (`steps`)
    its step's (`block_k`, each the operand's `block_m` or a CTA's `block_n` wide)."""
    blocks = (((tiles.block_k, tiles.block_m), (tiles.block_k, tiles.block_n)) if steps
              else ((tiles.block_m, tiles.block_k), (tiles.block_n, tiles.block_k)))
    return sum(gather_load(blocks[index], dtype, family, target, right=steps and index == 1)[1]
               for index, streams in enumerate(gathered_dtypes) for dtype in streams)


def step_shared_bytes(tiles: "Tiles", family: mosaic.Family, itemsizes: tuple[float, float],
                      decoded: tuple = (None, None)) -> float:
    """The bytes a step of `tiles` passes through one multiprocessor's shared memory: its rows' and its
    matrix's blocks staged once (each CTA its own: a pair's CTA half the pair's columns), then read by its
    products as its issuer reads them (`Issuer.shared_reads`: a fragment's warps' loads, or a descriptor's
    reads an instruction), each consumer sharing the tile its share of the rows and the matrix's block (a
    ping-pong consumer the whole tile's, `Tiles.sharing`, read by no other). A pair's CTA's half of
    the matrix is counted read by both CTAs' products (`Transport.pairs_product`): an assumption of this
    model, not a measured fact, which a pinned one-CTA arm against the derived pair tests (rows 5671,
    5363). An operand whose stage is decoded (`decoded`, each operand's `Decoded` form, its
    decode `packed.lanes`) is read from its stage by its decoders, `copies` times whole (`packed.decoding`:
    once where its consumers share the decode, `shared_decode`, each its columns; each consumer the whole
    stage where not), then written as `copies` stages of the decoded `itemsize` the products read (an NVFP4
    matrix's bf16 stage, `gmm`'s `scales`), or, at itemsize 0, decoded in registers into the products,
    which read it from shared memory never (`gmm`'s `packed_rows`); None, read as staged."""
    share = tiles.share
    lhs_reads, rhs_reads = family.specialized(share, tile_columns(tiles, family)).shared_reads(share)
    readers = tiles.sharing * (2 if family.pairs_product else 1)
    moved = 0.0
    for count, staged, form, reads in zip(step_staged_elements(tiles), itemsizes, decoded,
                                          (lhs_reads, rhs_reads * readers),
                                          strict=True):
        if form is None:
            moved += count * staged * (1 + reads)
            continue
        itemsize, copies, _ = Decoded(*form)
        moved += count * (staged + copies * (staged + itemsize) + itemsize * reads)
    return moved


def merges(tiles: "Tiles", dtype, *, dense: bool, target: targets.GpuTarget | None = None) -> bool:
    """Whether a launch at `tiles` would balance its last wave over the programs, each adding another's
    partial (`tail.balanced`), where its registers hold the merge (`grouped_matmul._Mosaic.balanced`): a dense
    call of one product (`dense`), its products on one CTA (`not family.pairs_product`: Hopper's 2-CTA
    multicast cluster pairs two independent tiles and balances across cluster pairs), and its depth unsplit,
    its steps no span of a scale ring's slots parts (`Tiles.scale_span` one), on a family that fixes a tile up
    across programs (`fixes_up`)."""
    family = family_of(tiles, dtype, target)
    return (dense and tiles.splits == 1 and tiles.scale_span == 1 and not family.pairs_product
            and fixes_up(tiles, dtype, target))


def fixes_up(tiles: "Tiles", dtype, target: targets.GpuTarget | None = None) -> bool:
    """Whether a tile's steps may be walked by several programs at `tiles`, each leaving its partial and the
    last to arrive adding them (`mosaic.Family.fixed_up`): its family's, where its consumers hold the tile's
    accumulator in registers, which `fixed_up` leaves and adds whole, or in tensor memory where its family
    moves the partials a chunk of columns at a time (`Family.fixes_up_in_tensor_memory`: tcgen05's, M-HS-60's
    B200 tail of 13.5% at 4096 x 4096); not a ping-pong tile's, whose consumers each finish their own tiles,
    which no last wave's partials share, nor a claimed one's, a program a tile."""
    family = family_of(tiles, dtype, target)
    in_tensor_memory = bool(family.tensor_columns(tiles.block_n, 1))
    return (family.fixes_up and not tiles.pingpong and not tiles.claimed
            and (not in_tensor_memory or family.fixes_up_in_tensor_memory))


def balanced_tail(tiles: "Tiles", grid: tuple[int, int], steps: int, itemsizes: tuple[int, int], target,
                  programs: int, *, dtype=jnp.bfloat16) -> tail_of.Quote | None:
    """A dense product's last wave balanced over `programs // tiles.cluster` cluster pairs (`tail.balanced`)
    at `tiles` over its output tiles' `grid` and `steps` a tile, priced from the target's facts: its MMA step
    (`step_seconds`), its memory's rate and L2 (`GpuTarget.memory_rate`, `l2_bytes`), its operands' blocks a
    step (`itemsizes`, each CTA's row block and the cluster's multicast column block), its semaphore hand-off
    (`handoff_steps`), its `fixed_up` partials' bytes (each tile's fp32 block) and whether its family's walk
    is scoped to its block, which a balanced tail launches persistent (`mosaic.Family.walks_scoped`), each
    priced by `tail.balanced`; None where the target states no rate or walking beats balancing."""
    step, rate = step_seconds(tiles, target, itemsizes, issued=dtype), target.memory_rate
    pairs = programs // tiles.cluster
    if step is None or rate is None or pairs <= 0:
        return None
    family = family_of(tiles, dtype, target)
    left, right = itemsizes
    mp = (target.multiprocessors // tiles.cluster) if target.multiprocessors else pairs
    traffic = tail_of.Traffic(grid, tiles.grid_block_n, tile_rows(tiles, family) * tiles.block_k * left,
                              tiles.block_n * tiles.block_k * right, step, mp, rate, target.l2_bytes)
    return tail_of.balanced(grid[0] * grid[1], steps, pairs, traffic,
                            handoff_steps=handoff_steps(tiles, target, itemsizes, issued=dtype),
                            scoped=family.walks_scoped,
                            partial_bytes=tile_rows(tiles, family) * tile_columns(tiles, family) * 4)


class TimedTail(NamedTuple):
    """A dense launch a receipt timed with its last wave balanced split alike (each tail tile's depth in
    `partitions // tiles` parts, `tail._partitions`) against the same tile walked, which takes that tail
    where `dense_tail` refuses one (kernel-templates.md §7: a default follows the shapes its receipt
    measured): the part and cluster pairs it ran on (`device`, its `GpuTarget.device_kind`, and `pairs`: a
    measurement's provenance), whether it is a kernel gradient, its `(m, n, k)` extents as called (before a
    launch aligns them to its tiles), operands' dtype and output's bytes an element, its whole tile
    configuration (`Tiles`, its output's chunk staging among it), the partitions it ran and its receipt;
    plain, as it ran: its rows read as loaded (no prologue) and its sums the tensor cores' (no exact sums)."""
    device: str
    pairs: int
    gradient: bool
    extents: tuple[int, int, int]
    dtype: str
    stored: int
    tile: "Tiles"
    partitions: int
    evidence: str


TAILS_TIMED = "a GH200's receipt, CUPTI medians"
_GH200_DW = Tiles(128, 256, 64, 4, 8, warpgroups=2, cluster=2, family="wgmma")
TIMED_TAILS = (
    TimedTail("NVIDIA GH200 480GB", 66, gradient=True, extents=(2560, 9216, 8192), dtype="bfloat16",
              stored=4, tile=_GH200_DW, partitions=60,
              evidence=f"{TAILS_TIMED}: Qwen3.5-4B's up projection's kernel gradient at 8192 tokens into "
              "fp32, 5 waves and 30 tiles over 66 pairs, its tail's tiles split in two 0.946x walked, 0.966x "
              "XLA's"),
    TimedTail("NVIDIA GH200 480GB", 66, gradient=True, extents=(5120, 10240, 8192), dtype="bfloat16",
              stored=4, tile=_GH200_DW, partitions=64,
              evidence=f"{TAILS_TIMED}: Qwen3-32B's query-key-value projection's kernel gradient at 8192 "
              "tokens into fp32, 12 waves and 8 tiles, its tail's tiles split in eight 0.958x walked, 1.043x "
              "XLA's"),
)
"""The dense launches whose split-alike tails a receipt timed against their last waves walked, each
past `dense_tail`'s cluster rule (`TimedTail`); until a balanced tail's price meets its absolute time
(its saving within reach, its time well short of the measured, the partials' exchange on each tile's
critical path, `mosaic.Family.fixed_up`) no other launch takes one by its price."""


def _timed_tail(tiles: "Tiles", dtype, called: tuple[int, int, int], target, pairs: int, *, stored: float,
                gradient: bool, plain: bool) -> TimedTail | None:
    """The receipt that timed this launch's split-alike tail (`TIMED_TAILS`), if one did: its part, the
    product it makes, its extents as called and its arithmetic, its whole tile, and a plain launch as it
    ran (an H100 of as many pairs, a width aligned to the receipt's or another staging is no timed
    launch)."""
    launch = (target.device_kind, pairs, gradient, tuple(called), jnp.dtype(dtype).name, stored, tiles)
    return None if not plain else next(
        (timed for timed in TIMED_TAILS
         if (timed.device, timed.pairs, timed.gradient, timed.extents, timed.dtype, timed.stored,
             timed.tile) == launch), None)


def _split_alike(rem: int, pairs: int, steps: int, gradient: bool, plain: bool) -> int | None:
    """A product's multi-wave cluster launch's last wave split alike by its own wave count where no receipt
    timed it (`TIMED_TAILS`): its `rem` tail tiles, no more than half the `pairs` a wave holds, each tile's
    depth in the largest equal split the pairs and its steps hold (`min(pairs // rem, steps)`, a step a part
    at least: `tail._partitions`' bound, a part of no step leaving its tile a walker that never arrives),
    some pairs idle where `rem` divides them unevenly; None for a kernel gradient (its
    tails by receipt alone), a call that is no plain launch, a last wave more than half full, or a tile too
    shallow to split in two. A 4B step's
    2560-wide input gradients ran 7.27 waves of 128 x 256 cluster tiles over a GH200's 66 pairs, their last
    wave walked by 18, slower a FLOP than the widths filling theirs (row 15736)."""
    split = min(pairs // rem, steps) if 0 < rem <= pairs // 2 else 0
    if gradient or not plain or split < 2:
        return None
    return split * rem


def dense_tail(tiles: "Tiles", dtype, extents: tuple[int, int, int], itemsizes: tuple[int, int],
               target, programs: int, *, stored: float, dense: bool = True, gradient: bool = False,
               plain: bool = False, called: tuple[int, int, int] | None = None) -> tail_of.Quote | None:
    """The one balanced-tail decision for a dense GEMM over `(m, n, k)` `extents` (as called, its depth
    unpadded) at `tiles` on `target`, its tail quoted beside its saving (`tail.Quote`: the kernel takes its
    geometry alone): shared by planner (`grouped_matmul._Mosaic`) and kernel
    (`mosaic_gpu._dense_tail`, row 11945); `stored`, the bytes its outputs store an element of its `(m, n)`
    output, as its launch declares them (padded); `gradient` and `plain`, whether it is a kernel gradient
    and one whose rows no prologue forms (a kernel gradient's read as loaded) and the tensor cores sum, and
    `called`, its extents as its call states them where its launch aligned them (`TIMED_TAILS`' launches)."""
    if not merges(tiles, dtype, dense=dense, target=target):
        return None
    family = family_of(tiles, dtype, target)
    m, n, k = extents
    grid = (row_grid(tiles, family, m), -(-n // tile_columns(tiles, family)))
    pairs = programs // tiles.cluster
    if pairs <= 0:
        return None
    # A cluster's multi-wave launch, or one whose last wave is more than half full, takes no priced balanced
    # tail: a kernel gradient's but one a receipt timed (`TIMED_TAILS`), a product's split alike by its own
    # wave count (`_split_alike`). The rule's basis: on a GH200 stream-K tails, every program a range, ran
    # slower than none on such launches, most at three waves and more, before a tail's tiles could be split
    # alike, and split-alike tails ran faster on two multi-wave kernel gradients (row 15736). It stands until
    # the tail's price meets its absolute time.
    waves, rem = divmod(grid[0] * grid[1], pairs)
    steps = -(-k // tiles.block_k)
    partitions = None
    if tiles.cluster > 1 and (waves > 1 or rem > pairs // 2):
        timed = _timed_tail(tiles, dtype, extents if called is None else called, target, pairs,
                            stored=stored, gradient=gradient, plain=plain)
        partitions = (timed.partitions if timed is not None
                      else _split_alike(rem, pairs, steps, gradient, plain))
        if partitions is None or not rem:
            return None
    # Its partials' workspace is the launch's beside its operands and output, within its budget
    # (`within_budget`): the output it writes, as stored, the bound past the reference's 32 MiB that a
    # GH200's 128 x 256 tiles' tail reaches (held to cuBLAS's, they ran slower).
    quote = (tail_of.Quote(tail_of.Tail(waves, rem * steps, partitions, steps)) if partitions is not None
             else balanced_tail(tiles, grid, steps, itemsizes, target, programs, dtype=dtype))
    held = None if quote is None else math.prod(tail_workspace(tiles, family, programs, quote.tail)) * 4
    if held is None or not within_budget(target, held, m * n * stored):
        return None
    return quote


def tail_workspace(tiles: "Tiles", family: mosaic.Family, programs: int,
                   tail: tail_of.Tail) -> tuple[int, ...]:
    """A balanced tail's fp32 partials' shape, the one its planner bounds (`dense_tail`) and its launches
    allocate (`mosaic_gpu._workspace`): a slot each of a launch's `programs` (cluster pairs of
    `tiles.cluster`), the partial of the tile its range starts inside, then one each of the tail's tiles
    (`tail.Tail.tiles`), its first program's partial of it (`Family.fixed_up`'s `firsts`), each a consumer's
    share of the tile's rows by its columns (a tail's tile is no ping-pong one, `fixes_up`): a slot a tile,
    not a second one a program, where the tail's tiles are fewer than its programs (a GH200's 128 x 256
    outlier's 66 pairs and 14 tiles: two slots a program held more than cuBLAS's workspace)."""
    return (tiles.cluster, programs // tiles.cluster + tail.tiles, tiles.warpgroups, tiles.share,
            tile_columns(tiles, family))


def within_budget(target: targets.GpuTarget | None, held: float, written: float) -> bool:
    """Whether a launch's `held` bytes beside its operands and outputs (a split's fp32 partials, a balanced
    tail's) are within its scratch budget on `target`: the CUDA libraries' nominal ceiling for one GEMM's
    workspace (`GpuTarget.reference_workspace`) or the `written` bytes of its outputs as its launch stores
    them, whichever is more: a bound on the one buffer, not on a step's peak, whose parity with the
    reference is measured apart (kernel-templates.md §1, §7). None off a CUDA GPU."""
    bound = None if target is None else target.reference_workspace
    return bound is None or held <= max(bound, written)


def within_split_budget(target: targets.GpuTarget | None, held: float) -> bool:
    """`within_budget` of a split's slices: `splits` fp32 copies of its output, past the output as stored
    whatever its dtype, so their budget is the reference workspace's alone."""
    return within_budget(target, held, 0)


def handoff_steps(tiles: "Tiles", target, itemsizes: tuple[int, int], *, issued) -> float:
    """A balanced tail's hand-off of a partial between programs (`GpuTarget.handoff_seconds`) in MMA steps
    of `tiles` (`step_seconds`), as `tail.balanced` prices it; none where the part's hand-off or its rate is
    unmeasured."""
    step, handoff = step_seconds(tiles, target, itemsizes, issued=issued), target.handoff_seconds
    return 0.0 if step is None or handoff is None else handoff / step


def best_splits(walk: "SplitWalk | None", stages: int) -> int:
    """The split count `walk` prices least among whole-step shares keeping at least `stages + 1` steps whose
    partials the launch holds within the reference's workspace (`SplitWalk.holds`: an A100's 2048 x 2048
    kernel gradient at 4,096 rows split two ways held fp32 partials past cuBLAS's workspace, and a four-layer
    step's peak past XLA's, row 12850)."""
    if walk is None:
        return 1
    steps = walk.steps
    counts = sorted({-(-steps // -(-steps // count)) for count in range(1, steps // (stages + 1) + 1)})
    return min([1, *filter(walk.holds, counts)], key=walk.seconds)


def hook_stagings(tiles: "Tiles", family: mosaic.Family, held: int, forms: tuple = (),
                  unit: int = 1) -> tuple[tuple[int, int] | None, ...]:
    """The stagings a column-local hook (`hooks.ColumnLocal`) may read its tile out at on a family reading
    its accumulators out of tensor memory (`mosaic.Issuer.tensor_columns`: tcgen05's), widest first: from
    the chunk its `held` fp32 `[rows, columns]` tiles of each chunk beside each other share (its
    accumulators, a paired product's two, and its side tiles of the tile's shape: `Issuer.shared_chunk`),
    None where that is the tile's own read-out or stated chunk, halving down to the narrowest its issuer
    reads out at once (`shared_chunk` of a chunk's every column: tcgen05's one 32-column load), each
    whole units of its outputs' forms (`read_holds`) and of the hook's own (`unit`, `hooks.local_unit`: a
    hook its restriction proves local at a block of columns, its tile's own read-out among them only where it
    holds whole blocks too), its buffers the tile's (`stores.OUTPUT_BUFFERS` where it states none); none on
    a family holding its accumulators in registers. The launch takes the first
    whose hook's traced live set its registers hold (`grouped_mosaic._Mosaic._read_out`): under JAX
    0.12.1.post4 a B200's gated NVFP4 up projection (its product beside its gate's tile, the activation
    quantized in its epilogue) spilled read out 64 columns at a time, and a paired SwiGLU at 128 x 128 too,
    each none read out 32 at a time (compile-only sm100); a B300's combined mixture's input gradient through
    its SwiGLU's pullback, its weights' sums beside (`hooks.PulledCombined`), spilled 300 to 1376 bytes at
    every tcgen05 tile read out 64 columns at a time."""
    from dew.nn.kernels.templates import stores

    columns = tile_columns(tiles, family)
    native = family.chunk_columns(columns)
    if not family.tensor_columns(columns, 1):
        return ()
    stated, buffers = tiles.staging or (native, stores.OUTPUT_BUFFERS)
    least, first = family.shared_chunk(columns, columns), family.shared_chunk(columns, held)
    chunks = (first >> shift for shift in range(first.bit_length()) if first >> shift >= least)
    narrowest = min(native, stated)
    held_units = (chunk for chunk in chunks if (chunk >= narrowest or read_holds(chunk, forms))
                  and min(chunk, narrowest) % unit == 0)
    return tuple(dict.fromkeys(None if chunk >= narrowest else (chunk, buffers) for chunk in held_units))


def summed_block(tiles: "Tiles", family: mosaic.Family, dtype) -> int:
    """The columns a launch at `tiles` on `family` sums a summed output's blocks over (`quantized.Form`'s
    `summed`) where its outputs stage in `dtype`: the widest dividing its output's staged chunk
    (`stores.staged_columns` at its issuer's piece) and the narrowest chunk a column-local hook reads out at
    once (`Issuer.shared_chunk` of a chunk's every column: tcgen05's 32), so every chunk its staging and its
    hook's read-out take holds whole blocks (`stores._packed_refusal`)."""
    from dew.nn.kernels.templates import stores

    columns = tile_columns(tiles, family)
    staged = stores.staged_columns(columns, (dtype,), piece=family.chunk_columns(columns))
    return math.gcd(staged, family.shared_chunk(columns, columns))


def read_holds(chunk: int, forms: tuple) -> bool:
    """Whether an epilogue reading `chunk` columns at a time keeps each output's form whole
    (`quantized.Form`): whole `unit`s a chunk (a wide gated product's gate and up runs, a block scale's
    columns, a summed output's blocks)."""
    return all(form is None or chunk % form.unit == 0 for form in forms)


def read_out_columns(family: mosaic.Family, columns: int, staging: tuple[int, int] | None, forms: tuple = (),
                     *, local: int | None) -> int:
    """The columns of a `columns`-wide tile's accumulators a consumer holds at once as its epilogue reads
    them out (`Issuer.chunks`): its issuer's chunk (`chunk_columns`: a register accumulator's whole,
    tcgen05's 64), or a local hook's (`local`, the columns it computes its own slices of in whole multiples
    of: `hooks.local_unit`, None where it is not) reading tensor memory out at a stated narrower
    staging's chunk, no narrower than its issuer reads out at least (`Issuer.shared_chunk` of a chunk's every
    column: tcgen05's one 32-column load, so a hook's 16-column NVFP4 blocks stay whole under an 8-column
    staging), where its outputs' forms hold it (`hook_stagings`, `read_holds`): the one read-out the kernel's
    hook takes (`hook_chunk`) and its register model holds."""
    native = family.chunk_columns(columns)
    if local is None or not family.tensor_columns(columns, 1) or staging is None or staging[0] >= native:
        return native
    read = max(staging[0], family.shared_chunk(columns, native))
    return read if read < native and read_holds(read, forms) and read % local == 0 else native


def hook_chunk(family: mosaic.Family, share: int, columns: int, dtypes: tuple = (), forms: tuple = (),
               staging: tuple[int, int] | None = None, *, local: int | None = None) -> int:
    """The columns an epilogue's hook takes at a time on `family` (`hooks.read_out`, the one decision its
    kernel and its register model read): a column-local hook's tensor-memory read-out at its stated
    narrower staging (`read_out_columns`, at whole units of a hook local at a block of columns); where the
    hook is column-local at any slice (`local` of one, `hooks.ColumnLocal`) and
    its family's stores take chunks (`mosaic.Transport.stores_chunks`), a
    hook's chunk (`Issuer.hook_columns`) widened to whole staged chunks of each of its outputs (each output's
    own `stores.output_staging` of its dtype and form, `share` rows a consumer's), so a chunk's values fill
    whole buffers; elsewhere, an output a form narrows or transposes among them, or no such chunk dividing
    the tile, the issuer's own read-out (`chunk_columns`: a register accumulator's whole, tcgen05's 64)."""
    from dew.nn.kernels.templates import stores

    native = family.chunk_columns(columns)
    forms = forms or (None,) * len(dtypes)
    if (read := read_out_columns(family, columns, staging, forms, local=local)) < native:
        return read
    chunk = family.hook_columns(columns)
    if (local != 1 or not family.stores_chunks or chunk >= native or not dtypes
            or any(form is not None and (form.narrowed or form.transposed) for form in forms)):
        return native
    piece = native
    for dtype, form in zip(dtypes, forms, strict=True):
        dtype = jnp.dtype(dtype)
        packed = () if form is None else (stores.Output((share, columns), dtype, divisor=form.divisor),)
        if stores.staging_refusal(columns, (dtype,), staging, piece=piece, packed=packed) is not None:
            return native
        chunk = math.lcm(chunk, stores.output_staging(columns, (dtype,), staging, piece=piece,
                                                      packed=packed)[0])
    return chunk if chunk < native and native % chunk == 0 else native


TRACED_HELD = fractions.Fraction(2, 5)
"""The share of an epilogue's traced fp32 live registers (`hooks.epilogue_live_registers`: Mosaic's program,
each operation over its whole chunk in turn, the chunk's peak, `READ_OUTS_HELD` of them where it reads side
tiles) ptxas keeps live at once: its scheduler interleaves the elements' chains. Compiled for a compile-only
B300 at 64-column chunks, traced past the accumulators a chunk: a mixture's down projection's input
gradient through its SwiGLU prologue's pullback (the gate's and up's tiles beside it), one CTA's tile of
one chunk, 384, 320 and 256, held 255 and spilled none, one of two chunks spilled 184 and 156 bytes past
255 at 384 and 256, the pair's tile of four 224, 308 and 300 at 384, 320 and 256; an NVFP4 block-scaled
product's tensor scales (row vectors, no side tile), two chunks of 320, held 171; its forward's paired gated
MLP, 128 (four chunks), held 254; for a B200, a row's partial sums, 128, held 218; the delayed NVFP4 up
projection's quantizer, 96 at 32 columns, held 186."""

READ_OUTS_HELD = 2
"""The chunks of a tile's read-out whose traced epilogue ptxas holds at once where the epilogue reads side
tiles (`TRACED_HELD`): the one its program runs on and the next, its side tiles loaded beside it. A tile of
one chunk holds its own alone, where two or four held the pullback's past 255 registers at every chunk's
peak measured; an epilogue of no side tile holds its own chunk's at two."""


def epilogue_registers(family: mosaic.Family, share: int, columns: int, stored: tuple, *,
                       vectors: int = 0, tiles: tuple = (), has_hook: bool = False,
                       staging: tuple[int, int] | None = None, hooked: int | None = None,
                       traced: int = 0, written: int = 0, forms: tuple = ()) -> int:
    """Extra consumer-thread registers held across epilogue hook evaluation and staged stores:
    the single owner shared by `_Mosaic._epilogue_registers` and `syrk_registers` (row 11982). `tiles`,
    the dtypes of the `[rows, columns]` tiles beside the accumulator's chunk while its hook runs, each at the
    width its issuer loads it in (`Issuer.side_bytes`, row 12689). A hook's temporaries are a chunk's:
    `hooked` columns where its kernel takes them so (`hook_chunk`), its issuer's read-out (`chunk_columns`)
    elsewhere, beside the accumulator the mainloop's model holds whole. `traced`, the fp32 registers the
    hook's program holds at once past its accumulators as Mosaic emits it, a chunk's
    (`hooks.epilogue_live_registers`), a share of which ptxas keeps live (`TRACED_HELD`), two chunks' where
    `tiles` are read beside them (`READ_OUTS_HELD`): no fewer than the tiles it states. `written`, the
    registers a reduced or summed output's write forms beside its stored values (the slices a block's
    columns touch, masked: `quantized.written_registers`)."""
    from dew.nn.kernels.templates import resources, stores

    scalar = family.scalar_registers()
    def _staging(dtype, *, divisor: int = 1) -> int:
        if family.stores_through_registers:
            return 0
        chunk = stores.output_staging(columns, (dtype,), staging, piece=family.chunk_columns(columns))[0]
        return (-(-share * chunk * jnp.dtype(dtype).itemsize // (4 * resources.THREADS * divisor))
                + resources.CONTROL_REGISTERS)

    if not has_hook:
        return max(0, max((_staging(dtype) for dtype in stored), default=0) - scalar)
    chunk = family.chunk_columns(columns) if hooked is None else hooked
    accumulator = -(-share * chunk // resources.THREADS)
    held = sum(-(-accumulator * family.side_bytes(dtype) // 4) for dtype in tiles)
    # A transposed scale is one broadcast value per block. Unlike summands, it does
    # not keep a vector of independent values live through the stores.
    divisors = tuple(form.divisor if form is not None and form.transposed and not form.summed else 1
                     for form in forms or (None,) * len(stored))
    live = [-(-accumulator * jnp.dtype(dtype).itemsize // (4 * divisor))
            for dtype, divisor in zip(stored, divisors, strict=True)]
    stated = max(0, resources.CONTROL_REGISTERS + vectors + held - scalar) + sum(live[1:]) + written
    read_outs = min(-(-columns // chunk), READ_OUTS_HELD) if tiles else 1
    hook = max(stated, resources.CONTROL_REGISTERS - scalar + math.ceil(traced * read_outs * TRACED_HELD))
    staged = max((max(0, _staging(dtype, divisor=divisors[i]) - scalar) + sum(live[i + 1:])
                  for i, dtype in enumerate(stored)), default=0)
    return max(hook, staged)


def max_programs(family: mosaic.Family, consumers: int, target=None) -> int:
    """Most resident programs/SM for `consumers` warpgroups at `family`'s scalar-register floor, evaluated
    under `target` when given (shared by `granular_tile` and `MosaicGmm._tile`)."""
    ctx = contextlib.nullcontext() if target is None else generation.as_target(target)
    with ctx:
        return family.programs(consumers, family.scalar_registers() if family.budgets_registers else None)


def gemm_consumers(family: mosaic.Family) -> int:
    """The compute roles a GEMM tile may name a program (`Tiles.warpgroups`), which its
    launch then names: the most its family runs where a launch names them (`Family.shared_consumers`:
    mma.sync's two over one collective cp.async pipeline on an A100), held legal so a tile pinned there runs
    (cuBLAS's 256 x 128 tiles two warpgroups each; one program at one warpgroup ran its tensor pipe far
    less active than two programs'). A derivation picks among its family's own (`Family.consumers`,
    `derivation.derived`), which stays one on an A100 until a receipt times the two (its price ties them,
    every A100 cell's derivation moving to two untimed)."""
    return family.shared_consumers


def granular_tile(family: mosaic.Family, config: "Tiles", dtype, *, target,
                  steps: tuple[int, ...] | None = None, accumulators: int = 1, exact_sums: bool = False,
                  stream_blocks: Callable[[], dict[str, tuple[tuple[int, ...], object]]] | None = None
                  ) -> bool:
    """Whether `config` satisfies `family`'s granularity, register-program residency, fixed accumulator rows,
    its consumers' shares of each step's copies (`Family.shares`, which builds `stream_blocks` where it reads
    them, once whatever else reads them), and power-of-two tensor-memory column budget (shared by `_Mosaic`
    and `MosaicSyrk`, rows 11982, 12302)."""
    from dew.nn.kernels.templates import resources

    if (config.warpgroups > gemm_consumers(family)
            or config.programs > max_programs(family, config.warpgroups, target) or config.stages < 2
            or config.block_m % (family.role_rows * config.sharing)
            or config.block_n % family.staged_column_unit(dtype)
            or config.block_k not in (steps or family.depths(dtype))
            or family.accumulator_rows not in (None, config.share)):
        return False
    blocks = None if stream_blocks is None else functools.cache(stream_blocks)
    if config.sharing > 1 and blocks is not None and not family.shares(blocks, config.sharing):
        return False
    tensor = family.tensor_columns(tile_columns(config, family), accumulators, exact_sums)
    if tensor and blocks is not None:
        tensor += family.stream_tensor_columns(blocks(), config.stages)
    limit = target.tmem_columns or 0
    return tensor <= limit and resources.tensor_memory_allocated(tensor) * config.programs <= limit


def panel_share(block_m: int, block_n: int, depth: int | None, itemsize: int, target) -> float | None:
    """A tile's operand panels, its rows' and its columns' blocks over the call's whole `depth`, as a share
    of one L2 partition of `target` (its L2 over `GpuTarget.l2_partitions`); None where either is unknown.
    On an A100 a 128 x 128 tile's bf16 panels past a whole partition ran its 32-deep steps' walk far slower
    than its 64-deep one's, its L2 hits falling and its DRAM bytes rising: `derivation.derived` takes the
    deepest step past one. The 64-deep tile's panels pass a partition too and hold, so what the cliff is
    beyond the partition's bytes is not established."""
    if depth is None or target.l2_bytes is None or target.l2_partitions is None:
        return None
    return (block_m + block_n) * depth * itemsize / (target.l2_bytes // target.l2_partitions)


PREFETCHED_SHARE = 0.5
"""The most of an L2 partition a tile's panels may take (`panel_share`) for a gradient's walk to read a
step's first fragments under the step before's last product where an operand is read transposed
(`mosaic_gpu.prefetches`). On an A100 at 8192 tokens every kernel gradient (a quarter of a partition) and
the input gradients to 10,240 deep (a quarter) ran faster with the prefetch, those from 24,576 deep (past
half) slower, the prefetching walk's L2 hits falling and its DRAM bytes rising (row 14427). Why a
prefetching walk loses its L2 sooner is not established; the share sits between the measured sides."""


def prefetch_held(config: "Tiles", depth: int | None, dtype, target) -> bool:
    """Whether a walk of `config`'s tile over `depth` keeps its panels within `PREFETCHED_SHARE` of an L2
    partition, so a transposed operand's walk prefetches its fragments (`mosaic_gpu.prefetches`)."""
    share = panel_share(config.block_m, config.block_n, depth, jnp.dtype(dtype).itemsize, target)
    return share is not None and share <= PREFETCHED_SHARE


def prefetch_registers(family: mosaic.Family, config: "Tiles", *, ba, target) -> int:
    """Extra registers held across a prefetching `mma.sync` step boundary (`products_across`): +16 regs at
    32-deep steps, or +32 regs at 64-deep steps (rows 5271, 11986), where a `gmm` walk prefetches
    (`mosaic_gpu.prefetches`)."""
    from . import mosaic_gpu

    if not family.prefetches_fragments:
        return 0
    interpret = bool(ba.arguments['interpret'])
    summed = bool(ba.arguments.get('exact_sums')) and not family.sums_in_persist
    scaled = bool(ba.arguments.get('scales')) or bool(ba.arguments.get('step_scales'))
    hooks = ba.arguments['hooks']
    trans_lhs = (bool(ba.arguments.get('packed_rows')) or bool(ba.arguments.get('trans_lhs'))
                 or config.swapped)
    trans_rhs = bool(ba.arguments.get('trans_rhs')) or config.swapped
    tokens = ba.arguments['tokens']
    active = mosaic_gpu.prefetches(
        family, matrices=1 + (ba.arguments.get('paired') is not None), prologue=hooks.prologue,
        scaled=scaled, chained=bool(ba.arguments.get('chained')), interpret=interpret,
        transposed=(trans_lhs, trans_rhs), summed=summed,
        held=prefetch_held(config, tokens.shape[-1], tokens.dtype, target))
    return _prefetched_registers(config) if active else 0


def tgmm_prefetch_registers(family: mosaic.Family, config: "Tiles", *, ba, target) -> int:
    """`prefetch_registers` of a `tgmm` walk, where it prefetches (`mosaic_gpu.tgmm_prefetches`): a dense
    call's, its rows (`ba`'s tokens) filling its steps whole."""
    from . import mosaic_gpu

    if not family.prefetches_fragments:
        return 0
    tokens = ba.arguments['tokens']
    rows = tokens.shape[0]
    # A split kernel gradient's runs are whole steps no dense call states (`mosaic_tgmm._tgmm_split`), so
    # its walk prefetches nothing.
    active = mosaic_gpu.tgmm_prefetches(
        family, config, rows, tokens.dtype, target,
        dense=bool(ba.arguments.get('dense')) and config.splits == 1,
        prologue=ba.arguments['hooks'].prologue, scaled=bool(ba.arguments.get('step_scales')),
        exact_sums=bool(ba.arguments.get('exact_sums')), interpret=bool(ba.arguments['interpret']))
    return _prefetched_registers(config) if active else 0


def _prefetched_registers(config: "Tiles") -> int:
    """The registers a prefetching step boundary holds beyond its tile's (`prefetch_registers`)."""
    return 32 if config.block_k > 32 else 16


def bounded_registers(family: mosaic.Family, config: "Tiles", dtype, *, dense: bool,
                      staged_rows: bool) -> int:
    """A consumer's registers for its row bound (`mosaic.Issuer.bound_registers`) where its launch takes one
    (`mosaic_gpu.uses_row_bound`, the one decision its kernel reads too, row 12304)."""
    from . import mosaic_gpu

    return family.bound_registers if mosaic_gpu.uses_row_bound(
        family, config, dtype, dense=dense, staged_rows=staged_rows) else 0


def _busiest_gradient(steps: tuple[int, ...], stores: int, splits: int, wave: int, sms: int, *,
                      per_step: float = 1, clipped: tuple = (), commit: float = 0, load: float = 0):
    """The longest CTA walk on a stated gradient. Split runs differ by at most one step
    (`row_tiles.sliced`). The schedule orders them longest first and reflects alternate
    waves (`mosaic_tgmm._segmented`). Count full waves once and only visit the two ends
    of each remaining interval, even for large matrices."""
    per_group = stores // len(steps)
    runs: dict[int, list] = {}

    def add(length, count, cut=0):
        if count:
            group = runs.setdefault(length, [])
            value = length * per_step - cut + commit + (load if length else 0)
            if group and group[-1][1] == value:
                count += group.pop()[0]
            group.append((count, value))

    # The final run always receives a longest slice (floor divisions
    # in row_tiles.sliced). Only its last copy can hit the operand end.
    for index, count in enumerate(steps):
        each, extra = divmod(count, splits)
        add(each, splits - extra - (extra == 0))
        add(each + 1, max(0, extra - 1))
        add(each + (extra > 0), 1, clipped[index] if clipped else 0)
    slots = min(wave, stores * splits)
    deltas = [0] * (slots + 1)
    first = common = 0
    for count, value in itertools.chain.from_iterable(runs[n] for n in sorted(runs, reverse=True)):
        end = first + count * per_group
        while first < end:
            turn, lo = divmod(first, slots)
            if lo == 0 and end - first >= slots:
                rounds = (end - first) // slots
                common += rounds * value
                first += rounds * slots
                continue
            size = min(slots, stores * splits - turn * slots)
            hi = min(size, end - turn * slots)
            first += hi - lo
            if turn % 2:
                lo, hi = size - hi, size - lo
            deltas[lo] += value
            deltas[hi] -= value
    loads = [0] * min(slots, sms)
    for program, extra in enumerate(itertools.accumulate(deltas[:-1])):
        loads[program % sms] += common + extra
    return max(loads)


@dataclasses.dataclass(frozen=True)
class SplitWalk:
    """Dew: a contraction's walk at a tile as its planner prices it (`Walk.priced`): its `output` tiles
    over a wave of `wave` programs (`multiprocessors` x the tile's programs), `steps` MMA steps a tile, each
    `step_seconds` long at a multiprocessor's whole tensor rate, its operands' `operand_bytes` streamed once
    at `bandwidth`, its epilogue's store of the output (`stored` steps), and, split, its fp32 partials'
    passes over the output (`passes` steps each) and their sum's `launch` (in steps)."""

    output: int
    wave: int
    steps: int
    multiprocessors: int
    operand_bytes: float
    bandwidth: float
    step_seconds: float
    passes: float
    launch: float
    stored: float
    partial_bytes: float = 0.0
    """One slice's fp32 partials of the output as its launch declares them (its rows padded, gathered or
    scattered), which a split launch holds `splits` of until their sum."""
    target: "targets.GpuTarget | None" = None
    """The GPU the walk runs on, whose scratch budget a split's partials stay within (`best_splits`,
    `within_split_budget`); None where none is stated."""
    turns: int = 1
    """The accumulator turns its tiles take (`walk_turns`): at two, a tile's epilogue stores it while the
    next tile's products fill the other turn (`Tcgen05Rings`' tensor memory, a ping-pong tile's other
    consumer)."""
    itemsizes: tuple[float, float] = (2, 2)
    """The bytes an element of its left and right operands moves (`step_shared_bytes`'s: a decoded form's a
    fraction of a byte)."""

    first_steps: int = 0
    """Steps before *any* output can be stored; zero when a routed group's depth is data-dependent."""
    serial: float = 0.0
    """What each step of the busiest program waits past its products, in steps (`summed_seconds`): on its
    chain after the stream it walks beside, which hides none of it."""
    saved: float = 0.0
    """The seconds its last wave's balanced tail saves against walking it (`tail.Quote.saved`, the tail's own
    pricing), which its unsplit walk takes less: none where it takes no tail."""
    finishing: float = 0.0
    """Its epilogue's own work over the whole output at its device's rates, in steps (`finished`: as its
    consumers issue it)."""
    loaded: float = 0.0
    """The waits on one tile's tensor loads and store fences in steps (`read_out_seconds`)."""
    consumers: int = 1
    """The consumer warpgroups of each of its programs (`Tiles.warpgroups`)."""
    awaited: float = 0.0
    """The steps a tile's consumer waits on its epilogue side tiles' copies past its products, which they
    run after (`side_awaits`), in turn with its other tiles' on its program."""
    awaited_tiles: int | None = None
    """The tiles of one program's walk that wait so, in series (`side_awaits`: a balanced tail's tiles its
    busiest combiner loads), every tile of the busiest multiprocessor's over its programs where None."""
    awaited_early: bool = False
    """Whether its side tiles' copies are issued before each tile's products, so each tile's own walk hides
    what of their wait it lasts (`Awaits.early`)."""
    awaited_pieces: tuple[Piece, ...] = ()
    """Each piece a tile's side tiles are staged in, its bytes and columns, each next one's copied as the
    last one's is read out, so each piece's epilogue hides what of the next one's wait it lasts
    (`Awaits.pieces`: a ragged width's last piece narrower); none where they are copied in turn."""
    awaited_bytes: float = 0.0
    """The bytes a tile's consumer copies of its side tiles as it finishes (`Awaits.moved`), past their
    latency (`awaited`), at its share of the memory's rate (`finished`)."""
    stores: int = 0
    """The tiles its programs store and finish (`Walk.priced`): its `output` tiles', and a stated census's
    unrouted rows' past them, which multiply nothing (row 17902)."""
    copied: float = 0.0
    """Its finish's copies of its side tiles (`awaited_bytes`) as its stored stream reads its sides
    (`stored`'s rate an element of its output), in steps: an overlapped walk's memory stream carries them
    beside its reads and stores, where a serial walk's chain waits on them (`finished`)."""
    partial_load: float = 0.0
    """A split's bare fp32 accumulator read and store fences, in steps per consumer tile."""
    group_steps: tuple[int, ...] = ()
    transpose_seconds: float = 0.0
    """Time to restore output layout after a kernel gradient walked in swapped orientation."""
    clipped: tuple[float, ...] = ()
    """Per group, bytes not transferred by the final bounded copy. A gathered stream is uncut."""
    tmem: float = 0.0
    partial_tmem: float = 0.0
    """Tensor loads within loaded and partial_load. Empty groups only commit zeros."""

    def holds(self, splits: int) -> bool:
        """Whether `splits` slices' partials stay within their budget (`within_split_budget`): one slice
        holds none, its tile summed in registers."""
        return splits == 1 or within_split_budget(self.target, splits * self.partial_bytes)

    def walk(self, splits: int) -> float:
        """The busiest program's walk at `splits` slices a tile, in steps: its waves' share of every tile's
        slices, each step at its share of its multiprocessor's tensor rate (the programs a wave runs on each
        at once), or its multiprocessor's share of the operands' stream where that is longer: each
        multiprocessor streams at its share of the memory's rate, its programs' shares in turn, so a wave of
        more programs than multiprocessors but not twice them streams two shares on some. Priced at a rate
        shared by programs instead, an A100's 2048 x 2048 decode product at 16 rows took a seven-way split of
        its 16 tiles (112 programs on 108 multiprocessors) over the six-way swapped walk (96 programs), which
        ran faster in kernel and call at the same DRAM bytes. Priced at the whole rate, two programs a
        multiprocessor read as twice the part's peak: an RTX PRO 6000's dense 64 x 64 walks at two programs
        priced a fraction of their measured time, where an underfilled wave, one program a multiprocessor,
        runs at the whole rate."""
        return max(self._walked(splits))

    def busiest(self, splits: int) -> int:
        """The steps the busiest multiprocessor's programs walk at `splits` slices a tile, each at its share
        of the multiprocessor's rate (`walk`'s products, at any step's own price)."""
        if not self.output:
            return 0
        if self.group_steps:
            return _busiest_gradient(self.group_steps, self.stores, splits, self.wave, self.multiprocessors)
        running = unit_cost.busiest_programs(self.output * splits, self.wave, self.multiprocessors)
        return running * -(-self.steps // splits)

    def _walked(self, splits: int) -> tuple[float, float]:
        """The busiest program's walk at `splits` slices a tile (`walk`): its steps' products, and its
        multiprocessor's share of the operands' stream, in steps."""
        programs = self.output * splits
        if not programs:
            return 0.0, 0.0
        busiest = self.busiest(splits)
        if self.group_steps:
            per_step = (self.operand_bytes + sum(self.clipped)) / sum(self.group_steps)
            moved = _busiest_gradient(self.group_steps, self.stores, splits, self.wave,
                                       self.multiprocessors, per_step=per_step, clipped=self.clipped)
            per_tile = moved / (self.stores // len(self.group_steps))
            return busiest, unit_cost.streamed(per_tile, 1, self.bandwidth,
                                               self.multiprocessors) / self.step_seconds
        running = unit_cost.busiest_programs(programs, self.wave, self.multiprocessors)
        # The busiest multiprocessor's programs' shares of the operands, at its share of the memory's rate.
        stream = unit_cost.streamed(self.operand_bytes / programs, running, self.bandwidth,
                                    self.multiprocessors) / self.step_seconds
        return busiest, stream

    def _readout(self, tiles: int, splits: int = 1) -> float:
        full, load = ((self.loaded, self.tmem) if splits == 1 else (self.partial_load, self.partial_tmem))
        if not self.group_steps or not load:
            return tiles * full
        return _busiest_gradient(self.group_steps, self.stores, splits, self.wave, self.multiprocessors,
                                  per_step=0, commit=full - load, load=load)

    def finished(self, *, copies: bool = True) -> float:
        """Its epilogue's work as the busiest multiprocessor's consumers issue it, in steps: its tiles' shares
        of the work over the whole output (`finishing`, at the device's rates) each at one multiprocessor's
        rates, issued by the consumer warps of the programs a wave holds on it at once (`facts.sharing`: an
        underfilled wave's one a multiprocessor, however many its tile admits). Independent consumers can
        hide one another's read-out waits up to the issue rate. Its tiles are the output's, once each
        whatever its slices (a split's epilogue runs once on their sum), each tile it stores (`stores`: an
        unrouted row's too, row 17902). Each of its programs' tiles waits on its side tiles' copies in turn
        past its products (`awaited`; copies issued before them, past its own walk, `awaited_early`; staged
        in pieces, its first piece's and each next one's past the last one's epilogue, `awaited_pieces`), the
        programs a wave holds waiting apart, but a balanced tail's that one program combines
        (`awaited_tiles`), in series; the bytes they copy as it finishes (`awaited_bytes`) at the copies'
        share of the memory's rate (`_copied`), their latency alone without `copies` (an overlapped walk's
        stream carrying their bytes, `seconds`)."""
        if not self.stores:
            return 0.0
        tiles = unit_cost.busiest_programs(self.stores, self.wave, self.multiprocessors)
        held = self.wave // self.multiprocessors
        resident = held if self.target is None else unit_cost.sharing(self.stores, held, self.target)
        share = self.finishing * self.multiprocessors * tiles / self.stores
        # Every tile's waits, the busiest multiprocessor's spread over its resident programs; a tail's, the
        # one program's that combines them, in series whatever shares its multiprocessor.
        waiting = tiles / resident
        waiting = waiting if self.awaited_tiles is None else min(waiting, self.awaited_tiles)
        copied = self._copied(resident) if copies else 0.0
        awaited = self.awaited + copied
        if self.awaited_early:
            # Copies issued before a tile's products wait past them only as long as they outlast its walk:
            # its program's share of the busiest multiprocessor's products or stream, a tile at a time (its
            # own steps: the other programs' products run while it waits, row 17895).
            awaited = max(0.0, awaited - max(self._walked(1)) / max(tiles, 1))
        finish = max(share, (share + self._readout(tiles)) / (resident * self.consumers))
        if len(self.awaited_pieces) > 1:
            # A piece's copies run under the last piece's epilogue, its program's share of its
            # multiprocessor's finish (`mosaic_gpu._finished`): a tile waits on its first piece's (its sides
            # held whole besides), then on each next one's only as long as it outlasts the epilogue of the
            # piece before it, each at its own bytes and that epilogue at its piece's columns (a ragged
            # width's last narrower, its own epilogue under no copy: row 18002; row 17914).
            pieces = self.awaited_pieces
            moved, columns = sum(piece.moved for piece in pieces), sum(piece.columns for piece in pieces)
            work = finish * resident / tiles / columns
            fixed = self.awaited / sum(piece.copies for piece in pieces)
            waits = [fixed * piece.copies
                     + (copied * piece.moved / moved if moved else copied / len(pieces)) for piece in pieces]
            awaited = waits[0] + sum(max(0.0, wait - work * before.columns)
                                     for wait, before in zip(waits[1:], pieces, strict=False))
        return finish + waiting * awaited

    def _copied(self, resident: int) -> float:
        """The steps a tile's consumer takes to copy its side tiles' `awaited_bytes` as it finishes: each byte
        at its share of the memory's rate among the copies its wave runs at once, every consumer of the
        `resident` programs of each multiprocessor its stored tiles populate, no faster than a copy's own
        (`copy_latency`). A B300's copy alone moves 251 GB/s, nearly five times its share of a full wave's,
        at which a one-CTA 128 x 256 tile's seven sides of an adapted shift priced under its memory's floor's
        quote and ran at 0.60x XLA's (row 17914); a wave of fewer tiles than multiprocessors copies at its
        tiles' shares, its programs a multiprocessor as configured or not."""
        if not self.awaited_bytes:
            return 0.0
        copies = min(self.stores, self.multiprocessors * resident) * self.consumers
        own = 0.0 if self.target is None or self.target.copy_latency is None else self.target.copy_latency[1]
        return self.awaited_bytes * max(own, copies / self.bandwidth) / self.step_seconds

    def seconds(self, splits: int) -> float:
        """The call's time at `splits` slices a tile: its busiest program's walk, its epilogue's store of the
        output after its products (`stored`: a consumer stores its tile once its products are done), and,
        split, its partials' 2s passes over the output and their sum's launch. Priced at its walk alone, a
        GH200's input gradient of three 1024- and 4096-deep products chained through their fp32 output
        (each adding the last's in its epilogue) took longer than its walks priced, where one 6144-deep
        product, its output stored once, took near its walk's price. Where
        its tiles take two accumulator turns (`turns`) and a program walks several (more than one wave),
        unsplit, each tile is stored while the next one's products fill the other turn: its products and its
        last wave's stores after them (150 tiles over 148 multiprocessors drain two tiles). All stores
        also follow the first tile's products and share bandwidth with operand reads. Those two bounds
        overlap: reads may run before the first store (row 14189). One wave stores after its products
        as one turn does, and a split's partials and their sum pass after its walk, then its replay's
        launch, idle but for a tile a run flagged (`mosaic_gpu._split_merged`). Each step's wait past its
        products (`serial`) follows on its program's chain, whatever the stream. Its epilogue's work as its
        consumers issue it (`finished`) runs on their chain after each tile's products and reads: at one turn,
        one wave or split, after the walk (a one-wave call bound by its stream finishes each tile's reads
        before its epilogue); at two turns over several waves, each tile's beside the next tile's products in
        the other turn, the first tile's products before any (its fill) and the last wave's after every
        product and every read (its drain). A multiprocessor of several programs at one turn each overlaps
        alike, one program's finish beside another's products (a B300's one-CTA 128 x 64 read at two programs
        ran 343.8 us at one turn against 332 at two, wave 28, where its one turn priced 600). One wave is
        quoted serially, a conservative quote: each program walks one tile, and the programs a
        multiprocessor holds start together, their products sharing its tensor cores, so no measured
        overlap of one's finish beside another's products stands for it. Unsplit, a balanced tail's saving
        (`saved`) comes off it. The side tiles a finish copies (`awaited_bytes`) wait on its chain at their
        copies' share of the memory (`finished`); overlapped, the memory's stream carries them too beside
        its reads and stores, at the rate its stored stream reads sides (`copied`: a B300's one-CTA 128 x 64
        read at two turns priced 229 us with its sides' 537 MB at the memory's whole rate and 302 at the
        stored stream's, against 332 measured, wave 26, and 343.8 beside 332 at one turn, wave 28), serially
        their chain's alone (row 17914's review)."""
        added = 2 * splits * self.passes + 2 * self.launch if splits > 1 else 0.0
        waited = self.busiest(splits) * self.serial
        walked = self.stores if self.group_steps else self.output
        waves = unit_cost.spread(walked * splits, self.wave)
        saved = self.saved if splits == 1 else 0.0
        if splits > 1:
            # Each slice emits a bare fp32 partial. Its read-out and fences run once per
            # partial tile, at the partial launch's residency. XLA runs any hook once, after
            # combining them, with its sides read from the stream, no tiled copies or TMEM.
            count = self.stores * splits
            tiles = unit_cost.busiest_programs(count, self.wave, self.multiprocessors)
            held = self.wave // self.multiprocessors
            resident = held if self.target is None else unit_cost.sharing(count, held, self.target)
            finished = (self._readout(tiles, splits) / (resident * self.consumers)
                        + self.finishing + self.copied)
        else:
            finished = self.finished()
        overlapped = self.turns >= 2 or self.wave >= 2 * self.multiprocessors
        if not overlapped or waves < 2 or splits > 1:
            seconds = (self.walk(splits) + finished + waited + self.stored + added) * self.step_seconds
            return seconds - saved + self.transpose_seconds
        products, stream = self._walked(splits)
        drained = self.stored * (walked - (waves - 1) * self.wave) / walked
        consumed = max(products + finished / waves, finished + products / waves)
        # The memory's stream carries the copies' bytes (`copied`); their latency alone on its finish.
        latency = self.finished(copies=False)
        walked = max(consumed + drained,
                     max(stream, self.first_steps) + latency / waves + self.stored + self.copied)
        return (walked + waited) * self.step_seconds - saved + self.transpose_seconds

    def idles(self, splits: int) -> bool:
        """Whether a multiprocessor idles while the busiest runs the walk at `splits` slices a tile: its
        programs no even share of every multiprocessor's (a short wave, or a last one)."""
        programs = self.output * splits
        busiest = unit_cost.busiest_programs(programs, self.wave, self.multiprocessors) if programs else 0
        return busiest * self.multiprocessors > programs

    def underfills(self, splits: int) -> bool:
        """Whether the call's programs at `splits` slices a tile fill less than one wave, so its time is its
        busiest program's walk, not its tiles' reads a FLOP, which `derived` balances for a full one."""
        return self.output * splits < self.wave
