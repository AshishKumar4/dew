"""A kernel gradient (`grouped_matmul.tgmm_call`'s) through the template's mainloop (`mosaic_tgmm.tgmm`):
`MosaicTgmm`, the grouped product launch of `grouped_mosaic`'s whose rows the steps run over."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar

import jax
import jax.numpy as jnp

from . import generation
from .grouped_launch import INTERPRETED, _gradient_sides, walked_rows
from .grouped_mosaic import (
    Extents,
    SpanWalks,
    _beside_widths,
    _epilogue_sides,
    _hook_work,
    _Mosaic,
    _multiprocessors,
    _PaddedArgument,
    _ranged_dims,
    _rows_bytes,
    _side_bytes,
    _side_dims,
    _width,
)
from .templates.gemm import tiling
from .templates.gemm.hooks import NO_HOOKS, Hooks

if TYPE_CHECKING:
    from .templates import mosaic
    from .templates.gemm import allocations, pricing


@dataclasses.dataclass(frozen=True)
class MosaicTgmm(_Mosaic):
    """A kernel gradient (`grouped_matmul.tgmm_call`'s) through the template's mainloop
    (`mosaic_tgmm.tgmm`) on a GPU family's bundle or a TPU core's:
    `block_m` x `block_n` tiles of each group's gradient, its rows `block_k` at a time."""

    ROWS: ClassVar[tuple[str, ...]] = ('tokens', 'cotangent')
    GROUP_TILES: ClassVar[bool] = True
    KERNEL: ClassVar[str] = tiling.TGMM

    def output_sides(self, ba) -> tuple[int, int]:
        return _gradient_sides(ba)

    EXACT_SUMS: ClassVar[bool] = True
    STAGED_ROWS: ClassVar[bool] = True
    CLAIMS: ClassVar[bool] = False

    def _allocations(self, ba, config: tiling.Tiles, family: mosaic.Family) -> allocations.Allocations:
        return self._allocated(ba, config, family, None)

    def _allocated(self, ba, config: tiling.Tiles, family, scale_loads) -> allocations.Allocations:
        """`_allocations` with its epilogue's scale loads as `scale_loads` plans them (none of its own)."""
        from .templates.gemm import allocations

        return allocations.tgmm_allocations(
            config, family, lhs_dtype=ba.arguments['tokens'].dtype,
            rhs_dtype=ba.arguments['cotangent'].dtype, prologue_axes=ba.arguments['hooks'].prologue_axes,
            prologue_dtypes=tuple(side.dtype for side in ba.arguments['prologue_operands']),
            out_dtype=ba.arguments['out_dtype'], k_major=self.K_MAJOR,
            step_scaled=self.K_MAJOR and not self.BLOCK_SCALED, block_scaled=self.BLOCK_SCALED,
            unstaged=self.unstaged(ba), interpret=bool(ba.arguments['interpret']),
            gathered=tuple(table is not None for table in ba.arguments.get('gather') or (None, None)),
            whole=allocations.stores_whole(self._generated_extents(ba)[0], config.block_m),
            parts=self._parts(ba, config, family), formed=self._formed(ba),
            ranges=ba.arguments['hooks'].ranges, epilogue_axes=ba.arguments['hooks'].epilogue_axes,
            epilogue_dtypes=tuple(side.dtype for side in ba.arguments.get('epilogue_operands', ())),
            scale_loads=scale_loads)

    def _plain(self, ba) -> bool:
        # Its stages read as loaded (`unstaged`), summed by its tensor cores, unscaled, no cotangents beside,
        # ungathered (`unstaged`'s): its cotangent in parts (`_parts`).
        call = ba.arguments
        return (self.unstaged(ba) and not call.get('exact_sums') and not call.get('beside')
                and not call.get('epilogue_operands') and not self._scaled)

    def _parted(self, ba):
        # Its cotangent, the block whose columns its tile stages (`allocations.parts_staged`).
        return ba.arguments['cotangent'].dtype

    def _steps(self, ba, config: tiling.Tiles, family: mosaic.Family, *, tailed: bool) -> int | None:
        # The steps its kernel states its ring by, by its kernel's own rule and walk (`mosaic_tgmm.tgmm`'s:
        # `tgmm_states_steps`, `tgmm_walked`): a dense call's walk's, its last wave unbalanced and no table
        # gathering its rows, its ring no deeper than them (`mosaic_sm80._depth`); every other's trips traced,
        # its ring whole, a split's runs' among them (`_ran`: each run a group of its own). Row 15607: a rule
        # of the planner's own read an empty pair of tables as a gather.
        from .templates.gemm import mosaic_tgmm

        call = ba.arguments
        dense, whole_steps = bool(call.get('dense')), bool(call.get('whole_steps'))
        if not mosaic_tgmm.tgmm_states_steps(dense=dense, tailed=tailed, gather=call.get('gather')):
            return None
        groups = call['sizes'].shape[0]
        m, _, n = self._generated_extents(ba)
        rows = walked_rows(call['tokens'], call.get('gather'), gradient=True)
        return mosaic_tgmm.tgmm_walked(config, family, rows=rows, m=m, n=n,
                                      groups=groups, per=None if self.K_MAJOR or whole_steps else groups,
                                      dense=dense, whole_steps=whole_steps, unstaged=self.unstaged(ba),
                                      interpret=bool(call['interpret'])).steps

    def launch_family(self, ba, config: tiling.Tiles, target) -> mosaic.Family:
        # Its walks' slots each its own (`mosaic_tgmm.walked_family`), as its launch schedules them.
        from .templates.gemm import mosaic_tgmm

        return mosaic_tgmm.walked_family(config, self._operand_dtype(ba), target)

    def _stated_walks(self, ba, tile: tiling.Tiles, target) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Each group's walk's whole steps at `tile` where the call states its sizes (host constants, read
        from the call as bound), and the first row of each walk, else two empty tuples:
        the one statement its span's candidates (`_spanned_steps`) and its price (`_span_walks`) read."""
        from .templates.gemm import boundaries, row_tiles

        sizes = ba.arguments['sizes']
        if ba.arguments.get('dense') or not row_tiles.static(sizes):
            return (), ()
        family = self.launch_family(ba, tile, target)
        unit = row_tiles.row_unit(family, ba.arguments['tokens'].dtype)
        origin = boundaries.step_origin(family, unit, tile.block_k,
                                        whole=self.K_MAJOR or bool(ba.arguments.get('step_scales')),
                                        sides=ba.arguments.get('prologue_operands', ()),
                                        sides_axes=ba.arguments['hooks'].prologue_axes)
        _, _, steps, starts = row_tiles.group_blocks(sizes, tile.block_k, origin)
        return tuple(map(int, steps)), tuple(map(int, starts))

    def _span_walks(self, ba, tile: tiling.Tiles, steps: int, target) -> SpanWalks:
        # A tile's walks: a dense call's one of its stated steps; a grouped call's each group's rows its own
        # whole steps from its first, stated where its sizes are constants of the call (`_stated_walks`),
        # else their total the rows' steps (`walked_rows`), each walk's length set as it runs.
        if ba.arguments.get('dense'):
            return SpanWalks((steps,), steps, 1)
        if stated := self._stated_walks(ba, tile, target)[0]:
            return SpanWalks(stated, sum(stated), len(stated))
        ran, tile = self._ran(ba, tile, target)
        rows = walked_rows(ran.arguments['tokens'], ran.arguments.get('gather'), gradient=True)
        return SpanWalks(None, -(-rows // tile.block_k), ran.arguments['sizes'].shape[0])

    def _spanned_steps(self, ba, tile: tiling.Tiles, target) -> int | None:
        # A dense call's walk's steps, which its kernel states (`_steps`, a spanned tile balancing no tail:
        # `mosaic_tgmm.tgmm_stated`); a grouped call's a group's on average, whose rows set its walks as they
        # run, each walk's slots its own (`mosaic.ScaleSpans.ragged`).
        if walks := self._stated_walks(ba, tile, target)[0]:
            # Stated groups: spans up to the longest walk's steps, each walk's slots its own.
            return max(walks) or None
        ran, tile = self._ran(ba, tile, target)
        family = self.launch_family(ran, tile, target)
        if (stated := self._steps(ran, tile, family, tailed=False)) is not None:
            return stated
        rows = walked_rows(ran.arguments['tokens'], ran.arguments.get('gather'), gradient=True)
        return rows // tile.block_k // max(ran.arguments['sizes'].shape[0], 1) or None

    def _scale_spans(self, ba, walks: SpanWalks) -> tuple[int, ...]:
        # A dense call's whole divisors of its stated steps; a grouped call's the spans its walks' boxes take
        # (each walk's slots its own, its last box read whole: `SpanWalks.spans`), each a tensor map's box.
        from .templates import copies
        from .templates.mosaic_sm100 import scale_spans

        if ba.arguments.get('dense'):
            return scale_spans(walks.total)
        return walks.spans(copies.BOX_ELEMENTS)

    def _generated_extents(self, ba) -> tuple[int, int | None, int]:
        # A gradient tile's rows are the tokens' width; its steps run over a group's rows, padded to whole
        # steps (`mosaic_tgmm.tgmm`); its columns every cotangent's side by side (`tgmm_call`'s `beside`).
        # Rows in column ranges (`Hooks.ranges`) one range's width, their prologue's operand's.
        cotangents = (ba.arguments['cotangent'], *(ba.arguments.get('beside') or ()))
        rows = ba.arguments['tokens'].shape[1] // ba.arguments['hooks'].ranges
        return rows, None, sum(each.shape[1] for each in cotangents)

    def _depth_unit(self, ba, family: mosaic.Family, dtype) -> int:
        # A tile's rows take whole roles of the depth, but where its last row tile may be partial
        # (`_ragged`): there whole swizzled rows of the output's, which a TMA store's tiled view takes no
        # fewer of ("dimension 1 must have size smaller or a multiple of its tiling 64, but got 200", a
        # 200-deep kernel gradient on sm90 and sm120, in the compile gate).
        from .templates import swizzling
        from .templates.gemm import row_tiles

        if self._ragged(ba, family):
            return math.lcm(row_tiles.TMA_ROWS, swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES))
        return family.role_rows

    def _padded_extents(self, ba) -> Extents:
        if self.K_MAJOR and not self.BLOCK_SCALED:  # a step-scaled call's lie as its scales do: not padded
            return {}
        depth, _, width = self._generated_extents(ba)
        if ba.arguments.get('beside'):
            # Cotangents side by side each its own width (`_beside_widths`), their rows the call's.
            return {'depth': depth, **{('width', at): each for at, each in enumerate(self._widths(ba))}}
        return {'depth': depth, 'width': width}

    @staticmethod
    def _widths(ba) -> tuple[int, ...]:
        """The widths of the call's cotangent and of each cotangent side by side with it (`tgmm_call`'s
        `beside`)."""
        return tuple(each.shape[1] for each in (ba.arguments['cotangent'], *ba.arguments['beside']))

    def _padded_dims(self, ba) -> list[_PaddedArgument]:
        hooks, beside = ba.arguments['hooks'], ba.arguments.get('beside') or ()
        widths = tuple({1: ('width', at)} for at in range(1, 1 + len(beside)))
        return _ranged_dims([('tokens', ba.arguments['tokens'], {1: 'depth'}),
                             ('cotangent', ba.arguments['cotangent'],
                              {1: ('width', 0) if beside else 'width'}),
                             ('prologue_operands', ba.arguments['prologue_operands'],
                              _side_dims(ba.arguments['prologue_operands'], hooks.prologue_axes,
                                         {'depth': 'depth'})),
                             # The epilogue's sides lie on the gradient's depth rows and width columns.
                             ('epilogue_operands', ba.arguments.get('epilogue_operands', ()),
                              _side_dims(ba.arguments.get('epilogue_operands', ()), hooks.epilogue_axes,
                                         {'rows': 'depth', 'columns': 'width'})),
                             *([('beside', beside, widths)] if beside else [])], hooks.ranges)

    def _tile(self, ba, target) -> tiling.Tiles | None:
        # The derived tile, split where its output tiles underfill a wave (`_split_tile`). An exact sum splits
        # too, its runs summed exactly and their partials by IEEE adds (`mosaic_tgmm.tgmm`): unsplit,
        # Qwen3.5-4B's key kernel gradient ran far behind the tensor cores' split sums on a GH200.
        tile = self._split_tile(ba, target)
        # A call whose programs fill less than a wave (its output tiles, each split as deep as its ring
        # allows) takes as long as its busiest program's walk, not its reads a FLOP, which the derived width
        # balances for a full wave: its width narrows while that walk, its partials' passes and their sum's
        # launch take less (`pricing.SplitWalk`). An A100's 64 x 256 gradient over 4096 rows split 16 ways
        # at 64 x 128 ran behind 64 x 64 split 11 ways, four groups' 200 x 100 over 1024 rows a group behind
        # unsplit at 64 x 128 against 64 x 64 split 3 ways.
        while tile is not None and not self.balanced(ba, tile, target):
            walk = self._priced(ba, tile, target)
            if walk is None or not walk.underfills(tile.splits):
                break
            narrower = self._split_tile(ba, target, lambda _, block_n, below=tile.block_n: block_n < below)
            if narrower is None:
                break
            walked = self._priced(ba, narrower, target)
            if walked is None or walked.seconds(narrower.splits) >= walk.seconds(tile.splits):
                break
            tile = narrower
        if tile is None:
            return tile
        # A dense walk whose last wave leaves a multiprocessor idle: the least walk of its smaller tiles'
        # that fill them (`_filling`).
        smaller = self._filling(ba, target, tile, lambda fits: self._split_tile(ba, target, fits))
        # Where the derived tile's waves leave multiprocessors idle (`_idles`), its swapped tile besides, each
        # priced as it walks: a balanced tail's merge against the swapped tile's one wave and transpose (the
        # 4B key kernel gradient's at 8,192 to 24,576 rows priced the swapped tile below its balanced pair's).
        swapped = self._swapped_tile(ba, target) if tile.splits > 1 or self._idles(ba, tile, target) else None
        return min((tile, *smaller, *(() if swapped is None else (swapped,))),
                   key=lambda each: self._walk_seconds(ba, each, target))

    def _idles(self, ba, tile: tiling.Tiles, target) -> bool:
        """Whether the launch at `tile`, unsplit, leaves a wave's share of its multiprocessors idle
        (`pricing.SplitWalk.idles`): its only wave short, or its last, balanced or not."""
        walk = self._priced(ba, tile, target)
        return walk is not None and walk.idles(tile.splits)

    def _swapped(self, ba, target):
        """The dense kernel gradient `ba` as its swapped tile runs it (`Tiles.swapped`: `(dy.T x).T`, the
        cotangent its rows' operand and its rows the cotangent's, its output transposed after, `_fwd`),
        where its output's tiles fill its waves otherwise: a GH200's key kernel gradient, 2560 x 1024, takes
        nvjet's 128 x 160 over its 1024 x 2560 swapped, one wave of 128 tiles, where unswapped 160 divides no
        1024 (row 15790). An unsplit transpose also competes with the partials of a split walk.
        Both orders must read plain dense operands and round the output alike."""

        call = ba.arguments
        if (self.K_MAJOR or self._scaled or not call.get('dense') or call.get('whole_steps')
                or call.get('exact_sums') or call['hooks'] != NO_HOOKS or call.get('beside')
                or call.get('gather') is not None or call.get('prologue_operands')
                or not any(family.products_overlap and family.bounded_loads
                           for family in self._families(ba, target))):
            return None
        return self.bind(call['cotangent'], call['tokens'], call['sizes'], out_dtype=call['out_dtype'],
                         interpret=call['interpret'], dense=True)

    def _swapped_tile(self, ba, target) -> tiling.Tiles | None:
        """The tile `ba` runs swapped (`_swapped`), derived as the swapped call's own, unsplit, of those not
        refused on the call as bound (`_refused`, where its launch's faults are recorded); None where it runs
        as it is."""
        swapped = self._swapped(ba, target)
        if swapped is None:
            return None

        def unrefused(tile: tiling.Tiles) -> bool:
            # As its launch runs and records it: staged as the swapped call's
            # (`_staged`), swapped.
            staged = dataclasses.replace(self._staged(swapped, tile, target), swapped=True)
            return self._swaps_at(ba, tile, target) and not self._refused(ba, staged, target)

        tile = self._derived(swapped, target, unrefused)
        return None if tile is None else dataclasses.replace(tile, swapped=True)

    def _swaps_at(self, ba, tile: tiling.Tiles, target) -> bool:
        """Whether the tile issues asynchronous products as the swapped walk prices them."""
        from .templates.gemm import pricing

        family = pricing.family_of(tile, self._operand_dtype(ba), target)
        return family.products_overlap and family.bounded_loads

    def _split_tile(self, ba, target, fits: Callable[[int, int], bool] | None = None) -> tiling.Tiles | None:
        """The derived tile for `ba` at `target` (of the shapes `fits` takes, where given), split across depth
        where unsplit underfills a wave and the single-pass split walk (`pricing.best_splits`) prices
        cheaper; a rows-contiguous call's never (`mosaic_tgmm.tgmm`: its whole steps of a group unsplit)."""
        from .templates.gemm import pricing

        tile = self._derived(ba, target, fits=fits)
        if (tile is None or self._unsplit(ba) or self.balanced(ba, tile, target)
                or self._splits(ba, tile, target) == 1):
            return tile
        partials, d = self._partials(ba), self._operand_dtype(ba)
        sliced = self._derived(partials, target, lambda each: not self._pair_refuses(
            partials, dataclasses.replace(each, splits=2), pricing.family_of(each, d, target)), fits=fits)
        if sliced is None:
            return tile
        walk = self._priced(ba, sliced, target)
        if walk is None or (splits := pricing.best_splits(walk, sliced.stages)) == 1:
            return tile
        # Splitting can change the tile. Compare with the original launch, including its tail,
        # before committing to the partials' stores and their reduction.
        if walk.seconds(splits) >= self._walk_seconds(ba, tile, target):
            return tile
        split = dataclasses.replace(sliced, splits=splits)
        return tile if self._refused(ba, split, target) else split

    def _unsplit(self, ba) -> bool:
        """Whether the call runs unsplit, its tile derived and taken so: a rows-contiguous one's, cotangents
        side by side (`beside.refusal`), rows in column ranges (`Hooks.ranges`, `mosaic_gpu.ranged_refused`:
        a range's split runs would read another's)."""
        return self.K_MAJOR or bool(ba.arguments.get('beside')) or ba.arguments['hooks'].ranges > 1

    def _splits(self, ba, tile: tiling.Tiles, target) -> int:
        from .templates.gemm import pricing

        return pricing.best_splits(self._priced(ba, tile, target), tile.stages)

    def _priced(self, ba, tile: tiling.Tiles, target) -> pricing.SplitWalk | None:
        """The walk `tile` runs the call in (`pricing.tgmm_walk`), split or not, priced (`Walk.priced`): the
        call as a launch at `tile` runs it (`_aligned`), its depth and width padded to whole tiles (a 100-wide
        gradient's 128 columns), its output stored at the call's own dtype, a split's fp32 partials priced by
        their passes (`SplitWalk.passes`), its balanced tail's saving the call's own (`_tail`); its epilogue's
        side operands' bytes an output element beside it (a momentum's fp32 tile, a column's vectors: read
        whatever hides their latency), and each tile's wait on them, staged whole a share a tile
        (`mosaic_tgmm._side_tiles`), where its family copies them as it finishes (`pricing.side_awaits`)."""
        from .templates.gemm import mosaic_gpu, mosaic_tgmm, pricing, row_tiles
        from .templates.gemm.locality import effective_hooks

        transpose_seconds = 0.0
        if tile.swapped:
            # As _fwd executes it: align and walk the exchanged operands, then
            # transpose the unpadded result. Both selectors use this one quote.
            swapped = self._swapped(ba, target)
            if swapped is None or target.memory_rate is None:
                return None
            depth, _, width = self._generated_extents(ba)
            stored = jnp.dtype(ba.arguments['out_dtype']).itemsize
            moved = 2 * ba.arguments['sizes'].shape[0] * depth * width * stored
            transpose_seconds = moved / target.memory_rate + (target.launch_seconds or 0.0)
            ba, tile = swapped, dataclasses.replace(tile, swapped=False)
        tail = self._planned_tail(ba, tile, target)
        ba = self._aligned(ba, target, config=tile)
        depth, _, width = self._generated_extents(ba)
        # The rows' bytes their prologue's side tiles' too (`_rows_bytes`: a parted prologue's ranges).
        itemsizes = (_rows_bytes(ba), jax.dtypes.itemsize_bits(ba.arguments['cotangent'].dtype) / 8)
        step = pricing.step_seconds(tile, target, itemsizes, issued=self._operand_dtype(ba),
                                    terms=mosaic_gpu.formed_terms(self._formed(ba)),
                                    gathered_dtypes=self._gathered_dtypes(ba), gathered_steps=True)
        rows = walked_rows(ba.arguments['tokens'], ba.arguments.get('gather'), gradient=True)
        groups = ba.arguments['sizes'].shape[0]
        whole_steps = bool(ba.arguments.get('whole_steps'))
        # Its steps whole where its runs' are or its operands lie rows-contiguous (`mosaic_tgmm.tgmm`'s).
        whole = whole_steps or self.K_MAJOR
        family = self.launch_family(ba, tile, target)
        counts, starts = self._stated_walks(ba, tile, target)
        layout = {'unstaged': self.unstaged(ba), 'interpret': bool(ba.arguments['interpret'])}
        walk = mosaic_tgmm.tgmm_walked(
            tile, family, rows=rows, m=depth, n=width, groups=groups, per=None if whole else groups,
            dense=bool(ba.arguments.get('dense')), whole_steps=whole_steps, group_steps=counts, **layout)
        row_bytes = depth * itemsizes[0], width * itemsizes[1]
        operands = rows * sum(row_bytes)
        clipped = ()
        if counts:
            # Neighbouring groups can read the same rows at a boundary. Count both
            # windows, clipped at the padded extent where a bounded copy reads zeros.
            multiple = mosaic_tgmm.tgmm_row_multiple(tile, family, **layout)
            limit = -(-rows // multiple) * multiple
            direct, _ = row_tiles.gradient_reads(counts, starts, tile.block_k, limit)
            # The gather's table extends through the last step. Its clamped
            # entries still issue loads even where a bounded direct copy ends.
            gathered = ba.arguments.get('gather') or (None, None)
            bounded = sum(size for size, table in zip(row_bytes, gathered, strict=True) if table is None)
            clipped = tuple((n * tile.block_k - read) * bounded
                            for n, read in zip(counts, direct, strict=True))
            operands = sum(counts) * tile.block_k * sum(row_bytes) - sum(clipped)
        part = (tile.share, pricing.tile_columns(tile, family))
        hooks = effective_hooks(ba)
        dtype = jnp.dtype(ba.arguments['out_dtype'])
        columns = mosaic_tgmm.gradient_read_columns(family, tile, dtype, hooks.after())
        loaded = pricing.read_out_seconds(tile, family, target, read=columns, dtypes=(dtype,))
        finishing = pricing.finishing_seconds(_hook_work(hooks, 'epilogue', family), groups * depth * width,
                                              target)
        awaits = pricing.side_awaits(family, part, None, _epilogue_sides(ba), target,
                                     turns=pricing.walk_turns(tile, family),
                                     tail=None if tail is None else tail.tail)
        # Its sides' bytes the stored stream's, but where its finish's copies charge them (`Awaits.moved`).
        read = _side_bytes(ba, groups * depth, width)
        return walk.priced(operand_bytes=operands, clipped=clipped,
                           tmem=pricing.read_out_seconds(tile, family, target, read=columns),
                           partial_tmem=pricing.read_out_seconds(tile, family, target),
                           held=groups * depth, width=width, uniform_depth=bool(ba.arguments.get('dense')),
                           transpose_seconds=transpose_seconds,
                           stored=dtype.itemsize + (0.0 if awaits.moved else read),
                           copied=read if awaits.moved else 0.0,
                           itemsizes=itemsizes, multiprocessors=_multiprocessors(target), step_seconds=step,
                           bandwidth=target.memory_rate, launch_seconds=target.launch_seconds, target=target,
                           partial_bytes=self._slice_bytes(ba, tile, target),
                           serial=pricing.summed_seconds(tile, target) if ba.arguments.get('exact_sums')
                           else 0.0, tail=tail, awaited=awaits, finishing=finishing, loaded=loaded,
                           partial_load=pricing.read_out_seconds(tile, family, target, dtypes=(jnp.float32,)))

    def _partials(self, ba):
        """The call `ba` writing fp32 partials, as a split's slices do (`mosaic_tgmm.tgmm`): each slice a
        group of its own, so no dense call's; a dense call's slices whole steps from its first row
        (`whole_steps`), their stages read as loaded as its own (`unstaged`)."""
        return self.bind(*ba.args, **{**ba.kwargs, 'out_dtype': 'float32', 'dense': False,
                                      'whole_steps': bool(ba.arguments.get('dense'))})

    def _stages_narrower(self, ba, family: mosaic.Family) -> bool:
        # A plain dense walk's cotangent in parts on a family taking them (`_parts`): its widths at the
        # family's staged unit whole.
        from .templates.gemm import allocations

        return self._plain(ba) and bool(ba.arguments.get('dense')) and allocations.takes_parts(family)

    def _ran(self, ba, config: tiling.Tiles, target) -> tuple:
        """The call and tile a launch at `config` runs (`_aligned`): a split one's fp32 partials, unsplit; a
        swapped one's swapped call (`_swapped`) at the tile unswapped."""
        # A swapped tile of a call that runs none stays swapped, refused as a candidate (`candidate`).
        if config.swapped and (swapped := self._swapped(ba, target)) is not None:
            return self._ran(swapped, dataclasses.replace(config, swapped=False), target)
        ba = self._aligned(ba, target, config=config)
        if config.splits == 1:
            return ba, config
        return self._partials(ba), dataclasses.replace(config, splits=1)

    def _divides(self, ba, config: tiling.Tiles, target) -> bool:
        from .templates.gemm import pricing

        rows, _, width = self._generated_extents(ba)  # a pair's tile both CTAs' (`pricing.tile_rows`)
        family = pricing.family_of(config, self._operand_dtype(ba), target)
        whole = (rows % pricing.tile_rows(config, family) == 0
                 or (self._ragged(ba, family) and config.cluster == 1))
        return whole and width % pricing.tile_columns(config, family) == 0

    def _ragged(self, ba, family: mosaic.Family) -> bool:
        # A depth no cooperative tile's rows divide takes a partial last row tile where the family's loads
        # past the depth read zeros (TMA's, `Family.bounded_loads`; row 2295: GPT-OSS's 2880, which held one
        # consumer's 64 x 192 tile alone, far behind Triton's time on an H100, where every other model's
        # kernel gradient, a cooperative tile, ran ahead of it).
        # A depth some count of consumers' cooperative tile divides keeps its whole tiles.
        from .templates.gemm import mosaic_tgmm

        rows, _, _ = self._generated_extents(ba)
        counts = range(min(2, family.consumers), family.consumers + 1)
        prologue, ranges = ba.arguments['hooks'].prologue, ba.arguments['hooks'].ranges
        # Rows in column ranges (`Hooks.ranges`) take whole row tiles: a partial one would read the next.
        return (family.bounded_loads and ranges == 1
                and all(rows % (family.role_rows * count) for count in counts)
                and mosaic_tgmm.ragged_rows(rows, prologue=prologue, k_major=self.K_MAJOR))

    def _legal(self, ba, config: tiling.Tiles, target) -> bool:
        from .templates.gemm import pricing

        # A swapped tile only a swappable call's (`_swapped`), unsplit, and not refused on the call as bound
        # (`_refused`: its launch's faults recorded under it, not under the swapped call it runs).
        if config.swapped and (config.splits > 1 or self._swapped(ba, target) is None
                               or not self._swaps_at(ba, config, target)
                               or self._refused(ba, config, target)):
            return False
        # A split judged as its unsplit runs (`_ran`), so refused here what those cannot see: a call that
        # runs unsplit (`_unsplit`), a pair's products', past the workspace budget.
        if config.splits > 1 and (
                self._unsplit(ba)
                or pricing.family_of(config, self._operand_dtype(ba), target).pairs_product
                or not pricing.within_split_budget(target,
                                                   config.splits * self._slice_bytes(ba, config, target))):
            return False
        return super()._legal(ba, config, target)

    def _slice_bytes(self, ba, config: tiling.Tiles, target) -> int:
        """One depth slice's fp32 partials as a split launch declares them (`_partials`: each group's `[depth,
        width]` at the call's whole extents, `_whole_extents`, as `_aligned` pads them; none padded here),
        the bound a pinned or cached split holds as a derived one does (`pricing.within_split_budget`, row
        12850)."""
        del config
        depth, _, width = self._generated_extents(ba)
        if (layouts := self._families(ba, target)) and not self.K_MAJOR:
            whole = self._whole_extents(ba, layouts[0])[1]
            depth, width = whole['depth'], _width(whole, width)
        return ba.arguments['sizes'].shape[0] * depth * width * 4

    def candidate(self, ba, config: tiling.Tiles, target) -> bool:
        """`_Mosaic.candidate` on a family whose products read registers loading its transposed stage in whole
        row atoms of its products (the step, `block_k`, in `Family.transposed_rows`)."""
        from .templates.gemm import pricing

        if not super().candidate(ba, config, target):
            return False
        if ba.arguments.get('beside') and not self._takes_beside(ba, config, target):
            return False
        family = pricing.family_of(config, self._operand_dtype(ba), target)
        return not (family.operands_in_registers and config.block_k % family.transposed_rows)

    def _takes_beside(self, ba, config: tiling.Tiles, target=None) -> bool:
        """Whether `config` runs the call's cotangents side by side (`tgmm_call`'s `beside`), as the launch
        refuses them (`beside.refusal`: the parts `mosaic_tgmm.tgmm` reads besides, a prologue, the
        cotangents' table and a rows-contiguous layout's, and a pair's products, `Beside.gradients`); the
        rows' table reads them once for every cotangent."""
        from .templates.gemm import beside, pricing

        arguments = ba.arguments
        # Each width as the launch pads it (`_aligned_extents`).
        widths = _beside_widths(self._widths(ba), config, self._operand_dtype(ba), target)
        tables = arguments.get('gather') or (None, None)
        parts = (arguments['hooks'].prologue, tables[1], self.K_MAJOR or None)
        family = pricing.family_of(config, self._operand_dtype(ba), target)
        return beside.refusal(config, family, widths, parts=parts) is None

    BLOCKS: ClassVar[dict[str, str]] = {'rows': 'block_k', 'depth': 'block_m'}
    EPILOGUE_BLOCKS: ClassVar[dict[str, str] | None] = {'rows': 'block_m', 'columns': 'block_n'}

    def _fwd(self, tokens: jax.Array, cotangent: jax.Array, sizes: jax.Array,
             prologue_operands: tuple = (), gather: tuple | None = None, beside: tuple = (),
             epilogue_operands: tuple = (), *,
             out_dtype: str, interpret: bool, hooks: Hooks = NO_HOOKS,
             exact_sums: bool = False, dense: bool = False, config: tiling.Tiles,
             return_residuals: bool = False,
             whole_steps: bool = False, step_scales: tuple = (), mx_scales: tuple = ()
             ) -> tuple[jax.Array | tuple[jax.Array, ...], None]:
        # The call as the launch runs it, its depth and width padded to whole tiles (`_aligned_operands`), its
        # output sliced back. `whole_steps`, a dense call's split runs (`_partials`), as `mosaic_tgmm.tgmm`'s;
        # `beside`, cotangents side by side, an output each (their widths whole column tiles, unpadded).
        from .templates.gemm import mosaic_tgmm

        if config.swapped:
            # Swapped (`_swapped`): the cotangent the rows' operand and the rows the cotangent's, at the tile
            # unswapped, its output transposed back.
            out, _ = self._fwd(cotangent, tokens, sizes, out_dtype=out_dtype, interpret=interpret, dense=True,
                               config=dataclasses.replace(config, swapped=False))
            assert not isinstance(out, tuple)  # one gradient: no cotangents side by side swap
            return jnp.swapaxes(out, 1, 2), None
        target = generation.gpu_target()
        depth, width = tokens.shape[1] // hooks.ranges, cotangent.shape[1]
        # Its launch's statement read from the call as bound (`_stated` aligns it as the planner does): a
        # receipt's timed tail matches the call's own extents, not its padded ones.
        bound = self.bind(tokens, cotangent, sizes, prologue_operands, gather, beside, epilogue_operands,
                          out_dtype=out_dtype, interpret=interpret, hooks=hooks, exact_sums=exact_sums,
                          dense=dense, whole_steps=whole_steps, step_scales=step_scales, mx_scales=mx_scales)
        call = self._aligned_operands(bound, target, config=config).arguments
        # Bind every product in logical row order. A scale block contracts contiguous rows, so
        # its two physical code arrays enter the walk transposed.
        lhs, rhs = call['tokens'], call['cotangent']
        programs = self._launched(config, self.K_MAJOR and interpret, target)
        # The gradient, or with cotangents side by side one each (a tuple, `mosaic_tgmm.tgmm`'s `beside`).
        out = mosaic_tgmm.tgmm(
            lhs.T if self.K_MAJOR else lhs, rhs.T if self.K_MAJOR else rhs, sizes,
            tiles=config, out_dtype=out_dtype, k_major=self.K_MAJOR,
            step_scales=tuple(step_scales) or None, mx_scales=tuple(mx_scales) or None,
            multiprocessors=programs, interpret=INTERPRETED if interpret else False,
            prologue=hooks.before(), prologue_operands=call['prologue_operands'],
            prologue_axes=hooks.prologue_axes, exact_sums=exact_sums, dense=dense, gather=gather,
            whole_steps=whole_steps, beside=tuple(call.get('beside') or ()), ranges=hooks.ranges,
            epilogue=None if hooks.epilogue is None else hooks.after(),
            epilogue_operands=tuple(call.get('epilogue_operands') or ()), epilogue_axes=hooks.epilogue_axes,
            **self._stated(bound, config, target))
        if isinstance(out, tuple):
            # Each cotangent's gradient its own columns, padded to whole tiles as the launch ran it.
            widths = (width, *(each.shape[1] for each in beside))
            return tuple(each[:, :depth, :own] for each, own in zip(out, widths, strict=True)), None
        return out[:, :depth, :width], None
