# Copyright 2025 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dew: the one tile a GEMM mainloop runs (`derived`): its shape, consumers, programs, step and stages from
the instruction family's facts, the device's and the call's extents alone (docs/design/kernel-templates.md
§7), for `mosaic_gpu.gmm` and `tgmm`."""

import dataclasses
import enum
import functools
import math
from collections.abc import Callable

from jax import numpy as jnp

from dew._rime.facts import stored_bytes
from dew.nn.kernels import generation
from dew.nn.kernels.templates import axes, bundles, issuer, mosaic, resources, stores, swizzling
from dew.nn.kernels.templates.gemm import pricing
from dew.nn.kernels.templates.gemm.tiling import PINGPONG_CONSUMERS, Tiles


class Gathered(enum.Enum):
    """The rows a call reads at its tables (`gather`), as its tile's cluster and band take them."""

    ROWS = enum.auto()
    """A product's own rows, each program's apart: a pair of them multicasts nothing to them (`_shaped`)."""
    STEPS = enum.auto()
    """A kernel gradient's steps, the contraction's rows, which both programs of a pair read alike."""


def derived(layouts: tuple, *, rows: int, depth: int | None, width: int, dtype, multiprocessors: int, target,
            candidate, launch_of, grouped: bool, depths: tuple[int, ...] | None = None, ragged: bool = False,
            units: tuple[int, int, int] = (1, 1, 1), dense: bool = False,
            programs: int | None = None, outputs: tuple = (), hooked: bool = False,
            operands: Callable | None = None, walked_rows: int | None = None,
            walk: Callable | None = None, narrower: bool = False,
            turns_walk: Callable | None = None, gathered: Gathered | None = None,
            gathered_dtypes: tuple = ((), ()),
            fits: Callable[[int, int], bool] | None = None, placed: dict | None = None) -> Tiles | None:
    """The one tile a GEMM mainloop runs on an instruction family's `layouts` (`bundles.layouts`, its bundles
    in preference order, which share its facts but their loaders and registers) for a call whose output has
    `rows` rows (a group's, on average, where `grouped`: a product's rows split among its groups) and `width`
    columns and whose steps run over `depth` (None: a group's rows, padded to whole steps), from the family's
    facts, the call's extents and the device's multiprocessors alone (no table, no ranking;
    docs/design/kernel-templates.md §7); `depths`, where given, the steps the launch's stage takes in place of
    the family's (a packed matrix's decode, `NVFP4_STEP`); `ragged`, rows a tile need not divide (a kernel
    gradient's whose last row tile is partial, `tgmm`); `units`, what the rows, the columns and the step are
    whole multiples of besides (a call's side vectors' copy units, `mosaic.Transport.vector_unit`); `dense`, a
    call whose rows are one group's (`gmm`'s `dense`), its walk banded as a dense walk's (`resources.band`).
    `candidate(tile)` is the launch's legality apart from its resources (its granularity, its blocks dividing
    the call, its side operands' copies), and `launch_of(tile)` the launch whose ring and residency the
    planner sizes (`resources.plan`: its allocations a stage, its registers within a consumer's) on `target`;
    `outputs`, the dtypes its tiles store, where the derivation states their staging (`_ring_staged`);
    `hooked`, whether a column-local epilogue's hook computes them, its tile read out a chunk at a time
    (`hooks.ColumnLocal`: its side tiles and outputs a chunk's beside the ring); `operands(tile)`, the
    launch's operands' bytes and decoded forms its tiles are priced by (`_step_seconds`), else `dtype`'s;
    `gathered_dtypes`, each operand's gathered streams' element dtypes (the left's, the right's, one a
    stream its rings fill; none where ungathered), a unit of each step its tiles are priced by
    (`pricing.step_seconds`');
    `walked_rows`, the rows its launch walks where fewer than `rows` (`linear_ce`'s), which its band reads;
    `walk(tile)`, a dense call's walk's seconds (`pricing.SplitWalk`), ranks a ping-pong family's tiles alone,
    at staged widths too where the launch stages them whole (`narrower`, `_derived_columns`); `turns_walk`,
    where no `walk` is given, the walk a call of one product a step compares its tiles' turns by (a grouped
    or block-scaled call's, `_fewer_turns`); `fits(rows, columns)`, where given, the tile shapes it takes (a
    smaller tile filling a wave's, `grouped_mosaic._filling`), read on a tile's shape alone; `placed`, the
    rows of tiles it placed (`_held_row`), which a caller holds across its derivations of one call that
    answer `candidate`, `launch_of`, `operands` and `walk` alike, so each derivation, however its `fits`
    bounds it, places each row once (a cold hybrid step's derivations placed 43,052 rows, 16.9 s of its
    trace, where each placed once a call: 5,407, 8.8 s).

    - Layout: at each shape and step, the first layout whose planner holds it (`resources.placed`): a
      producer's where its consumers' registers hold the tile, else one whose first consumer issues the
      loads, its consumers holding the program's entry registers (`fed.ConsumerFed`).
    - Shape: the balanced tile within its consumers' registers: an accumulator of `resources.held_area`
      elements A reads its operands 1/rows + 1/columns times a FLOP, least at rows = columns = sqrt(A), which
      whole roles and the family's widths come near rather than reach. So the rows are sqrt(A) in whole roles
      (no more than the call's, below; `_balanced_side`; a grouped call's weigh its groups' padding,
      `_padded_side`); the columns the widest dividing the call's width in its column unit, at most the
      family's one product's (`Family.widest_product`), that A holds at those rows; the rows then the most its
      registers hold at those columns (`resources.held_rows`). mma.sync's one consumer so takes 128 x 128
      where it took 64 x 256, whose four warps, splitting its rows, each read the columns' block whole,
      far more of the shared memory a FLOP. A tile its registers or a block cannot stage
      busy at its balanced rows (`holds`, `resources.tile_registers`) gives way to the next narrower one, and
      where none does, to shorter rows.
    - Consumers: each count the family takes (`Family.consumers`), a warpgroup each, whose cooperative tile
      holds each consumer's registers, so its balanced side and its reads a FLOP are at least one consumer's,
      the held tile the cost model prices least (`_tile_cost`; of a tie, the most consumers'); one where rows
      a tile must divide (not grouped) take no whole role for each, where a group averages fewer rows than
      one role (grouped), or where no cooperative tile holds.
    - Programs: the most a multiprocessor runs at once that the family's registers hold at those
      consumers (`Family.programs`) and whose share of its shared memory (`resources.program_shared`)
      stages the balanced tile busy (`tiled`'s balanced pass); where no count does, the most whose share
      holds a tile, one at least; a wave is all of them. Fewer programs before a smaller tile: programs
      share the multiprocessor's tensor rate (`pricing.SplitWalk.walk`), so a second one adds overlap, never a
      product's rate, where a halved share halves the tile and doubles its reads a FLOP (an RTX PRO 6000's
      64 x 64 tiles at two programs ran behind 128 x 64, whose stages stay busy).
    - Rows: no more than the call's rows rounded up to a role's or, where grouped, half a group's in
      whole roles, at least one role (each group takes a partial tile more, so at half its rows that tile
      adds at most a third of its work).
    - Step: the family's widest depth dividing the call's (`Family.depths`) at those rows, a shallower
      one before fewer rows (a family whose products read registers holds a step's fragments).
    - Stages: the deepest its program's share of shared memory holds at those programs (`resources.plan`, the
      planner every template's derivation reads), at least those the walk keeps busy (those loading ahead,
      `Family.loads_ahead`, beside the one consumed and those whose products the family keeps in flight,
      `Family.in_flight`); a tile that cannot stage that deep gives way to the next narrower or shorter one,
      or a shallower step. A ring its consumers feed held at that least depth is deepened where a smaller
      output staging leaves it room (`_ring_staged`).
    - Cluster: where the call's rows (a group's on average, a kernel gradient's output rows) hold a tile's
      on a family whose cluster takes a pair (`Family.cluster`), a pair of multiprocessors whose row tiles
      load the block they share once (a matrix, a kernel gradient's cotangent: cuBLASLt's cluster on the
      4B's up dW read far less from device memory, its tensor pipe busier), unless its own rows are
      `gathered` (`Gathered.ROWS`: each program's read where they lie, none multicast, the pair's every
      step in lockstep for nothing: an H100's routed gate and up 14% slower at 128 x 64 and their input
      gradient 6-9% at 128 x 256; a kernel gradient's gathered steps, both programs' alike, keep it, its
      cotangent multicast: at 64 experts' 4096 x 1024 one alone ran 40% slower); each multiprocessor's
      tile as alone. On layouts whose products span a pair (tcgen05's
      2-SM MMA, tried first where the rows hold its two row tiles, `paired_first`), every tile the pair's.
    - Band: the planar snake's column tiles a band (`resources.band`), the rows' and the columns' blocks
      balanced over a wave or, grouped, wider while a wave spans each group's row tiles whole, a
      cluster's tiles one program's; a kernel gradient's whose steps are gathered (`Gathered.STEPS`) one,
      each column tile's band walked down every row tile (an H100's 256-expert gate and up gradient
      1978 us at one against 2615 at two; at 128 and 64 experts within 1.3% either way).
    - Turns: the tile at one accumulator turn too where the family takes fewer than its own (`_turned`), the
      one whose walk prices less (`_fewer_turns`).

    None where no tile holds."""
    # The call's one derivation on a set of layouts (`_derived_on`), its family's turns' and one turn's.
    on = functools.partial(_derived_on, rows=rows, depth=depth, width=width, dtype=dtype,
                           multiprocessors=multiprocessors, target=target, candidate=candidate,
                           launch_of=launch_of, grouped=grouped, depths=depths, ragged=ragged, units=units,
                           dense=dense, programs=programs, outputs=outputs, hooked=hooked, operands=operands,
                           walked_rows=walked_rows, walk=walk, narrower=narrower, gathered=gathered,
                           gathered_dtypes=gathered_dtypes, fits=fits,
                           placed={} if placed is None else placed)
    held = on(layouts)
    turned = None if held is not None and _widest(held, layouts[0]) else _turned(layouts)
    taken = held if turned is None else _fewer_turns(held, on(turned), walk or turns_walk)
    # A gathered product's pair whose whole swizzle's widths hold no tile: its half's (`_derived_columns`).
    if taken is None and layouts[0].pairs_product and gathered is Gathered.ROWS:
        return on(layouts, halved=True)
    return taken


def _derived_on(layouts: tuple, *, rows: int, depth: int | None, width: int, dtype, multiprocessors: int,
                target, candidate, launch_of, grouped: bool, depths: tuple[int, ...] | None, ragged: bool,
                units: tuple[int, int, int], dense: bool, programs: int | None, outputs: tuple, hooked: bool,
                operands: Callable | None, walked_rows: int | None, walk: Callable | None,
                narrower: bool, gathered: Gathered | None, gathered_dtypes: tuple,
                fits: Callable[[int, int], bool] | None, placed: dict, halved: bool = False) -> Tiles | None:
    """Dew: `derived`'s tile on `layouts` at their accumulator turns, at the widths below the widest
    swizzle's where `halved` (`_derived_columns`)."""
    # The facts the layouts share (their instruction family's); each layout's registers bound the shapes.
    family = layouts[0]
    # The walk ranks a ping-pong family's tiles alone (mma.sync's: row 15790).
    ranked = walk if any(layout.takes_pingpong for layout in layouts) else None
    columns = _derived_columns(family, width, dtype, units[1], staged=ranked is not None and narrower,
                               halved=halved)
    steps = _steps(family, depths, depth, dtype, units[2])
    if not steps:
        return None  # no step the call's depth takes, so no tile (a 64-deep NVFP4 product on tcgen05's 256)

    padded = grouped and not dense
    # Every cost of its tiles reads one step's price (`_step_seconds`).
    step = functools.partial(_step_seconds, target=target, dtype=dtype, operands=operands,
                             gathered_dtypes=gathered_dtypes, gathered_steps=gathered is Gathered.STEPS)
    price_of = functools.cache(functools.partial(  # each tile priced once (`_best_width`, `_scheduled`)
        _tile_cost, family=family, rows=rows, width=width, padded=padded, step=step, walk=ranked))
    # What a row of its tiles reads besides the callables its caller answers alike (`derived`'s `placed`).
    facts = (layouts, rows, depth, width, dtype, multiprocessors, target, grouped, depths, ragged, units,
             dense, outputs, hooked, walked_rows, narrower, gathered, gathered_dtypes, walk is None,
             operands is None)

    def tiled(consumers: int, programs: int, sharing: int, layouts: tuple) -> tuple[Tiles | None, bool]:
        """The tile `consumers` take at `programs` a multiprocessor on `layouts`, `sharing` of them splitting
        its rows (`Tiles.sharing`: every one, or one where each takes tiles of its own), and whether it is the
        balanced one staged busy: at the widest width its registers hold, its rows at their balance."""
        role = math.lcm(family.role_rows * sharing, units[0])
        most_rows = max(role, rows // 2 // role * role if grouped else axes.whole(rows, role))
        shaped = functools.partial(_shaped, consumers=consumers, programs=programs, rows=rows, width=width,
                                   multiprocessors=multiprocessors, grouped=padded, walked=walked_rows,
                                   pingpong=sharing < consumers, gathered=gathered)
        row = functools.partial(_held_row, steps=steps, shaped=shaped, depth=depth,
                                itemsize=jnp.dtype(dtype).itemsize, candidate=candidate, launch_of=launch_of,
                                layouts=layouts, target=target, programs=programs, price_of=price_of,
                                outputs=outputs, hooked=hooked)
        def bound(block_m: int, block_n: int) -> tuple[float, float] | None:
            # The least price of a row's tiles at every step on every layout, its placement's none: a tile's
            # price reads its shape (`_tile_cost`), never its ring or its staging. None where the launch's
            # walk ranks the tiles (its waves read the ring), or the target states no rate.
            if ranked is not None:
                return None
            prices = [price_of(shaped(layout, block_m, block_n, step))
                      for layout in layouts for step in steps]
            priced = [each for each in prices if each is not None]
            return min(priced) if len(priced) == len(prices) else None

        held_tile = functools.partial(_held_tile, role=role, row=row, fits=fits, bound=bound,
                                      placed=placed.setdefault((facts, layouts, consumers, programs, sharing),
                                                               {}))
        # Qwen3-8B's gate/up so takes 128 x 128, its 192-wide tile's rows shortened to 64 by its stages
        # (64 x 192 ran slower than 128 x 128). Where no width
        # stages busy at its balance, the widest staging busy at all, then the widest that holds.
        side = _side(layouts, consumers, role, most_rows, columns, rows, steps, padded=padded, step=step,
                     sharing=sharing)
        widths = _held_widths(layouts, consumers, columns, role, most_rows, side, sharing=sharing)
        return _best_width(widths, held_tile, side, price_of=price_of, walked=ranked is not None)

    scheduled = functools.partial(_scheduled, tiled, layouts, priced=None if ranked is None else price_of)
    # whose groups average fewer rows than one role (a decode step's experts, a few routed rows each), whose
    # further consumers would compute padding alone; where groups average a role's rows, a routing's groups
    # past it keep the further consumers' rows real. Row 3622, H100: one consumer ran faster than the
    # cooperative tile at 1 to 32 rows a group, and slower at 64.
    def whole(consumers: int) -> bool:
        return rows >= family.role_rows if grouped else ragged or rows % (family.role_rows * consumers) == 0

    # balanced side, and with it each operand's reads a FLOP, at least one consumer's (CUTLASS's split,
    # faster on every H100 scoreboard row); where no tile of theirs holds, one. Each at the most programs
    counts = [count for count in range(family.consumers, 1, -1) if whole(count)] + [1]
    with generation.as_target(target):
        tiles = [_first_held(scheduled, family, (count,), programs) for count in counts]
        return _cheapest([tile for tile in tiles if tile is not None], price_of)


def _cheapest(held: list[Tiles], price_of: Callable) -> Tiles | None:
    """Dew: of `held` (each consumer count's tile, the most consumers' first), the one the cost model prices
    least (`_tile_cost`), the first of a tie; the first where the target states no rate."""
    if not held:
        return None
    prices = [price_of(tile) for tile in held]
    if any(price is None for price in prices):
        return held[0]
    return held[min(range(len(held)), key=prices.__getitem__)]


def _turned(layouts: tuple) -> tuple | None:
    """Dew: `layouts` at one accumulator turn (`mosaic.Family.turned`) where their family holds its
    accumulators in more (tcgen05's two turns in tensor memory, a tile's epilogue reading one while the next
    tile's products fill the other) and every layout takes one, which `derived` derives on beside them: the
    wider tile tensor memory holds at one turn alone (an MXFP8 pair's 256 columns beside its scale rings, as
    CUTLASS's block-scaled 256-wide tiles take one accumulator stage), its epilogue then holding the
    products; None elsewhere, or where the family's tile is already its widest product's."""
    if layouts[0].turns <= 1:
        return None
    turned = tuple(layout.turned(1) for layout in layouts)
    return None if any(layout is None for layout in turned) else turned


def _widest(tile: Tiles, family: mosaic.Family) -> bool:
    """Dew: whether `tile` is as wide as its family's one product (`Family.widest_product`, a CTA's columns
    of a pair's), which no fewer turns widen."""
    return tile.block_n == family.widest_product


def _fewer_turns(held: Tiles | None, fewer: Tiles | None, walk: Callable | None) -> Tiles | None:
    """Dew: `derived`'s tile of its family's accumulator turns (`held`) or of one turn (`fewer`, `_turned`):
    the one either derives; of both, the one-turn tile where the launch prices its walk (`walk`, whose
    one-turn tile's epilogue holds its products, `pricing.SplitWalk.turns`) and it prices less, else the
    family's turns (a tie, or a call whose walk no launch prices: a paired or chained one's)."""
    if held is None or fewer is None:
        return held or fewer
    return fewer if walk is not None and walk(fewer) < walk(held) else held


def _first_held(tiled: Callable, family: mosaic.Family, consumers_tried,
                programs: int | None) -> Tiles | None:
    """Dew: `derived`'s tile: at each consumer count in turn, the first program count's (the family's
    register-budget counts, most first, or the call's `programs`) tile staged busy at its balance, else the
    first that holds at all; None where none does. Raising cooperative wgmma/tgmm to scalar-floor 2 programs
    drops caps to 80/56 registers, fatal ptxas C7602; `MosaicGmm._tile` probes higher one-consumer
    residencies via `pricing.max_programs` and prices plans together."""
    for consumers in consumers_tried:
        program_counts = range(family.programs(consumers), 0, -1) if programs is None else (programs,)
        fallback = None
        for count in program_counts:
            tile, balanced = tiled(consumers, count)
            if tile is not None and balanced:
                return tile
            fallback = fallback or tile
        if fallback is not None:
            return fallback
    return None


def _scheduled(tiled: Callable, layouts: tuple, consumers: int, programs: int, *,
               priced: Callable | None) -> tuple[Tiles | None, bool]:
    """Dew: `derived`'s tile of `consumers` at `programs` a multiprocessor (`tiled(consumers, programs,
    sharing, layouts)`): their cooperative tile, each consumer a share of its rows; or, where the launch
    prices its walk (`priced`, `_tile_cost` of `derived`'s `walk`) and a layout's producer loads every tile
    (`Family.takes_pingpong`), two consumers' ping-pong tile on those layouts (`Tiles.pingpong`: each its own
    tile from one consumer's registers, its epilogue under the other's products, CUTLASS's sm90 ping-pong),
    where its walk prices less, the busy (balanced) one first. A walk prices its last wave at a full wave's
    sharing (`cost.busiest_programs`) and a cooperative tile's epilogue after its products, where a ping-pong
    tile's two turns store it under the next tile's (`pricing.walk_turns`, `pricing.SplitWalk.seconds`),
    neither of which a FLOP's reads price: a 4096 x 2560 output walks 320 tiles of 128 x 256 over a GH200's
    132 multiprocessors, 2.42 waves taking three, and a cooperative tile's epilogue holds its tensor cores
    idle while it stores."""
    cooperative = tiled(consumers, programs, consumers, layouts)
    alternating = tuple(layout for layout in layouts if layout.takes_pingpong)
    if priced is None or consumers != PINGPONG_CONSUMERS or not alternating:
        return cooperative
    held = [(tile, balanced) for tile, balanced in (cooperative, tiled(consumers, programs, 1, alternating))
            if tile is not None]
    busy = [each for each in held if each[1]] or held
    prices = [(price, each) for each in busy if (price := priced(each[0])) is not None]
    if not prices or len(prices) < len(busy):
        return cooperative
    return min(prices, key=lambda priced_tile: priced_tile[0])[1]


def paired_first(layouts: tuple, rows: int, *, narrower: bool = False) -> tuple[tuple, ...]:
    """Dew: `derived`'s layouts in the order it tries them: those whose products span a pair
    (`mosaic.Transport.pairs_product`, tcgen05's 2-SM MMA) apart and first, where the call's rows hold a
    pair's two row tiles (each CTA's role), then the rest; each its own derivation, the first that holds a
    tile taken. A pair's product reads each CTA's half of the right operand's block, so a step stages half
    its columns a CTA. Measured: the 4B's dense products on a B200 ran well below the MMA's rate on one
    CTA's 128 x 128 and 128 x 192 tiles. A hypothesis, not yet measured (rows 5671 and 5363): that one CTA's
    step is shared memory's, its operands passing it twice (staged, then read) at 128 bytes a clock, which
    the pair halves for the right operand. Where its launch runs them (`narrower`: a GEMM's), one CTA's
    layouts of a narrower role (`Issuer.role_rows`: tcgen05's 64-row tiles, `mosaic_sm100.RINGS_64`) apart
    and first where the call's rows fill none of the others' roles (a decode step's experts' few rows a
    group, which a 128-row tile issues twice the products of), none elsewhere (row 17329)."""
    paired = tuple(layout for layout in layouts if layout.pairs_product)
    alone = tuple(layout for layout in layouts if not layout.pairs_product)
    widest = max((layout.role_rows for layout in alone), default=0)
    narrow = tuple(layout for layout in alone if narrower and layout.role_rows < widest)
    alone = tuple(layout for layout in alone if layout not in narrow)
    if narrow and rows < widest:
        return narrow, alone
    if not paired or rows < 2 * paired[0].role_rows:
        return (alone,) if alone else ()
    return (paired, alone) if alone else (paired,)


def _derived_columns(family: mosaic.Family, width: int, dtype, unit_of_call: int, *,
                     staged: bool = False, halved: bool = False) -> list[int]:
    """Dew: `derived`'s widths, widest first: whole rows of the widest swizzle, as well as its column unit,
    where the call's width has one (the objective prices reads, not a narrower staging swizzle's, and an
    A100's 160-wide forward tiles, staged at a 64-byte swizzle, ran slower than its 128-wide ones where the
    reads favoured them); a narrower call (a swapped decode product's few rows) at its column unit; each a
    whole number of the call's own unit (`unit_of_call`, its side vectors'). `staged`, where the launch's walk
    ranks the widths (`derived`'s `walk`) of a right operand it stages at any of them whole (`derived`'s
    `narrower`: blocks lying depth-major, each block's swizzle along its depth, which no width narrows; a
    Hopper forward's matrix or kernel gradient's cotangent in parts, `allocations.column_parts`), the widths
    its family stages at a narrower step besides (`Family.staged_column_unit`): a GH200's input gradient into
    2,560 columns at 160, two 64 x 160 accumulators a consumer and 256 rows a tile. A width an odd number of
    the widest swizzle's rows, the widths its family stages narrower besides (`Family.staged_column_unit`:
    a TMA ring's half swizzle, a register-operand family's own unit): every width the widest swizzle divides
    it by is an odd number of its rows, so its widest-swizzle tiles are one swizzle's width at most where a
    half swizzle's are wider (gpt-oss's 2880, 45 of them: an A100's grouped forward at 64 x 160 ran faster
    than at 64 x 192 or 128 x 96; a B300's kernel gradient into 320 columns priced 221 us at 128 x 64 and
    146.5 at 128 x 160, its last read-out chunk ragged, `stores.column_spans`, row 17930). `halved`, the
    widths below the widest swizzle's alone, at the half swizzle's step: a gathered product's pair where none
    of the widest swizzle's holds a tile (`derived`), its epilogue holding two accumulators' read-outs beside
    each other (a fused gate and up's SwiGLU: 368 registers a thread at a pair's 64 columns, past 255), so
    its CTAs walk the call's gathered rows halved rather than one CTA alone (a B300's 256-expert MoE layer's
    gate and up, top-8 of 32768 tokens, 2048 -> 512: the pair's 32 columns priced 616 us, one CTA's 128 x 64
    2035)."""
    widest = min(width, family.widest_product or width)
    unit = family.column_unit(dtype)
    swizzled = math.lcm(unit, swizzling.SWIZZLE_BYTES // jnp.dtype(dtype).itemsize)
    if halved:  # the half swizzle's own rows, below the family's column unit where that is the whole's
        step = swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES // 2)
        return [block_n for block_n in range(min(widest, swizzled - 1) // step * step, 0, -step)
                if width % block_n == 0 and block_n % unit_of_call == 0]
    columns = ([block_n for block_n in range(widest - widest % swizzled, 0, -swizzled)
                if width % block_n == 0]
               or [block_n for block_n in range(widest - widest % unit, 0, -unit) if width % block_n == 0])
    odd = width % swizzled == 0 and width // swizzled % 2 == 1
    # A pair's block-scaled call stages narrower too: at 128 columns a CTA two accumulator turns of the pair's
    # 256 fill tensor memory before its scale rings (64 a CTA of an MXFP8 matrix's rows), which one turn
    # holds (`_turned`).
    scaled_pair = family.pairs_product and jnp.dtype(dtype) in family.block_formats
    narrower = family.staged_column_unit(dtype) if staged or scaled_pair or odd else swizzled
    # An odd width's narrower widths those wider than its widest swizzle's (a 320-column call's 160 beside
    # 64; a 64-column call's none), but on a family whose tiles hold one swizzle's width at most (its products
    # read registers), every one.
    floor = 0 if staged or scaled_pair or family.operands_in_registers else max(columns, default=0)
    if narrower < swizzled:
        columns = sorted({*columns, *(block_n for block_n in range(widest - widest % narrower, 0, -narrower)
                                      if width % block_n == 0 and block_n > floor)}, reverse=True)
    return [block_n for block_n in columns if block_n % unit_of_call == 0]


def _step_seconds(tile: Tiles, *, target, dtype, operands: Callable | None,
                  gathered_dtypes: tuple, gathered_steps: bool) -> float | None:
    """One step of `tile` on `target` (`pricing.step_seconds`), the one step price every cost of a
    derivation's tiles reads (`_tile_cost`, `_padded_side`): its operands' bytes and decoded forms
    `operands(tile)`'s where given (`grouped_matmul.MosaicGmm._operand_bytes`: a packed or converted
    matrix's, row 5387), else `dtype`'s, its gathered operands' fills of `gathered_dtypes`; None where
    `target` states no tensor rate."""
    itemsize = jnp.dtype(dtype).itemsize
    itemsizes, decoded = ((itemsize, itemsize), (None, None)) if operands is None else operands(tile)
    return pricing.step_seconds(tile, target, itemsizes, decoded, issued=dtype,
                                gathered_dtypes=gathered_dtypes, gathered_steps=gathered_steps)


def _tile_cost(tile: Tiles, *, family: mosaic.Family, rows: int, width: int, padded: bool, step: Callable,
               walk: Callable | None = None) -> tuple[float, float] | None:
    """One tile's seconds per useful output element-step (`step(tile)`, `_step_seconds`, weighted by tile
    padding as `_padded_side` weighs grouped rows, tie-broken by operand reads per FLOP `1/M + 1/N`): the
    single cost model every family's derivation reads (docs/design/kernel-templates.md §7, rows 11944,
    11983); None where its step states none. Leaving out the call's constant `rows` factor lets even
    `rows == 0` rank its tiles alike. `walk(tile)`, where given, the launch's walk's seconds at the tile
    (`derived`'s `walk`: its waves and its epilogue), which then stands for its seconds per element-step,
    infinite where the device states no rate."""
    row_tile, columns = pricing.tile_rows(tile, family), pricing.tile_columns(tile, family)
    if walk is not None:
        walked = walk(tile)
        return None if math.isinf(walked) else (walked, 1.0 / tile.block_m + 1.0 / columns)
    seconds = step(tile)
    if seconds is None:
        return None
    row_work = (rows + row_tile / 2) if padded else (axes.whole(rows, row_tile))
    col_pad = (axes.whole(width, columns)) / max(width, 1)
    return (seconds * row_work * col_pad / (tile.block_m * columns * tile.block_k),
            1.0 / tile.block_m + 1.0 / columns)


def _held_tile(block_n: int, held_rows: int, *, role: int, row: Callable, placed: dict,
               fits: Callable[[int, int], bool] | None = None, bound: Callable | None = None,
               ceiling: tuple[float, float] | None = None) -> tuple["Tiles | None", bool]:
    """`derived`'s tile at a width: of the rows its registers or VMEM hold there (`held_rows`) and each
    shorter by a role, those of a shape `fits` takes where given, the least-priced busy tile their rows place
    (`row`, `_held_row`, each placed once into `placed`) under the shared cost model (`_tile_cost`), and
    whether it stages deep enough to stay busy; else the first tile a row places short of busy. A row whose
    every tile prices at least the least found (`bound(block_m, block_n)`, its price before any placement:
    a tile's price reads its shape, never its ring), here or across the widths before (`ceiling`), is
    placed never: no tile of it is taken, so the planner's placements a derivation spends on its rows
    (`resources.placed`: 18 of a decode's 22 compile-ahead seconds) go to rows that can win alone."""
    fallback = None
    best: tuple[tuple[float, float], Tiles] | None = None
    for block_m in range(held_rows, 0, -role):
        if fits is not None and not fits(block_m, block_n):
            continue
        least = best[0] if best is not None else ceiling
        if least is not None and bound is not None and (low := bound(block_m, block_n)) is not None \
                and low >= least:
            continue
        if (block_m, block_n) not in placed:
            placed[block_m, block_n] = row(block_m, block_n)
        short, busy = placed[block_m, block_n]
        if busy is not None:
            tile, price = busy
            if price is None:
                return tile, True
            if best is None or price < best[0]:
                best = (price, tile)
        fallback = fallback or short
    if best is not None:
        return best[1], True
    return fallback, False


def _held_row(block_m: int, block_n: int, *, steps: list[int], shaped: Callable, candidate: Callable,
              launch_of: Callable, layouts: tuple, target, programs: int, price_of: Callable,
              outputs: tuple = (), hooked: bool = False, depth: int | None = None,
              itemsize: int = 2) -> tuple["Tiles | None", tuple["Tiles", tuple[float, float] | None] | None]:
    """`_held_tile`'s row of `block_m` rows at `block_n` columns: the first tile it places short of busy, and
    the tile at the first step that plans busy with its price (`price_of`, None where the target states no
    tensor rate), staging deep enough to stay busy (those its family loads ahead, beside the one consumed and
    those it keeps in flight); a column-local epilogue's ring short of that depth, or one its consumers feed
    at it on a synchronous issuer, deepened where a smaller staging of its outputs leaves room
    (`_ring_staged`). A deep walk, whose operand panels outgrow what L2 keeps for the walks beside it
    (`pricing.panel_share` past one), takes the deepest step whose ring holds the depth the shallowest step's
    busy ring holds: an A100's deep input gradient at 128 x 128 ran far faster at 64-deep steps, two stages,
    than at 32-deep, five."""
    family = layouts[0]
    busy = busy_stages(family)
    share = pricing.panel_share(block_m, block_n, depth, itemsize, target)
    deep = share is not None and share > 1
    short = None
    for step in steps:
        def launches_of(layout, step=step):
            shape = shaped(layout, block_m, block_n, step)
            return [launch_of(shape)] if candidate(shape) else None

        found = resources.placed(launches_of, layouts, target, programs=programs)
        if found is None:
            continue
        layout, planned = found
        tile = dataclasses.replace(shaped(layout, block_m, block_n, step), stages=planned[0].stages)
        if not candidate(tile):
            # A tile a compile of this process found spilling (`refusals.refused`) gives way to the next.
            continue
        if outputs and ((tile.stages < busy and hooked and layout.stores_chunks)
                        or (tile.stages == busy and layout.feeds_itself and not layout.in_flight)):
            # A column-local epilogue's ring short of busy where its outputs stage in chunks (its
            # outputs and side tiles beside it: the paired backward's pulled launch, three outputs and two
            # sides, row 1958), or one its consumers feed at its least busy depth on a synchronous issuer
            # (mma.sync's, row 5634's input gradient), deepened by a smaller staging of its outputs. An
            # epilogue read out whole is not (the lightning flow's paired gate/up, three outputs at
            # 128 x 128 staged (64, 1), spilled); nor a fed ring whose products
            # stay in flight (warpgroup MMA's: a swapped NVFP4 decode at 128 x 64 x 256 ran slower at
            # four stages staged (32, 1) than at three unstaged on a GH200, row 5874).
            least = issuer.HOOK_COLUMNS if tile.stages < busy else issuer.ACCUMULATOR_COLUMNS
            tile = _ring_staged(tile, layout, outputs, candidate=candidate, launch_of=launch_of,
                                target=target, programs=programs, least=least)
        if tile.stages >= busy or (deep and tile.stages * step >= busy * steps[-1]):
            return short, (tile, price_of(tile))
        short = short or tile
    return short, None


def busy_stages(family: mosaic.Family) -> int:
    """The ring a tile of `family` stages to keep its products fed (`_held_row`'s busy tiles): those its
    family loads ahead, beside the one consumed and those it keeps in flight."""
    return 1 + family.loads_ahead + family.in_flight


def _ring_staged(tile: Tiles, layout: mosaic.Family, outputs: tuple, *, candidate: Callable,
                 launch_of: Callable, target, programs: int,
                 least: int = issuer.ACCUMULATOR_COLUMNS) -> Tiles:
    """`tile`, whose ring is short of busy or its consumers feed (`mosaic.Transport.feeds_itself`) at its
    least busy depth, with its outputs (`outputs`, their dtypes) staged in smaller buffers where that leaves
    the ring deeper: of
    the stagings at the widest output's unstated chunk (`stores.output_staging`) and its halvings, in one
    buffer or two, legal for the tile's issuer as the tile specializes it and each output
    (`Tiles.staging_refusal`: whole accumulator atoms, whole TMA rows) and its buffers
    (`Family.output_staging`) smaller than the unstated ones, the most bytes first and one buffer before
    two on a tie, the first the planner places deeper, at the deepest ring it holds there
    (`resources.plan`) and no compile of this process refused (`candidate`). Its loading consumer issues a
    step's loads between its own products, no producer running ahead, so a ring at its least busy depth
    leaves a load's latency no slack: an RTX PRO 6000's input gradient at 128 x 256 x 32, two stages beside
    32 KB of output staging, slept on its full barriers in many of its samples. The ring
    serves every step and the staging a tile's store once, CUTLASS's order (StageCountAutoCarveout: the
    epilogue's shared memory carved out first, the ring the rest). One buffer first: sm120's three-stage
    128 x 256 forward compiled spill-free at (64, 1) and (32, 1), where CUDA 12.9's
    allocator spilled at (32, 2), its live values no more (row 12667). The tile as
    it was where no smaller staging deepens it. Its chunks no narrower than `least` columns: a hooked
    epilogue's short ring no narrower than a hook's chunk (`issuer.HOOK_COLUMNS`), where an 8-column
    staging deepened a row-scaled forward's ring past the registers its schedule left a consumer."""
    columns = pricing.tile_columns(tile, layout)
    piece = layout.chunk_columns(columns)
    shapes = tuple(((tile.share, columns), dtype) for dtype in outputs)

    def staged_bytes(staging: tuple[int, int] | None) -> int:
        return resources.allocated(*(stored_bytes(buffer.shape, buffer.dtype)
                                     for buffer in layout.output_staging(shapes, tile.warpgroups, staging)))

    widest = max(stores.output_staging(columns, (dtype,), piece=piece)[0] for dtype in outputs)
    issuer = layout.specialized(tile.share, columns)
    halved = [(widest >> shift, count) for shift in range(widest.bit_length()) for count in (1, 2)
              if widest >> shift >= least]
    legal = [staging for staging in halved
             if dataclasses.replace(tile, staging=staging).staging_refusal(outputs, issuer) is None]
    unstated = staged_bytes(None)
    sized = {staging: size for staging in legal if (size := staged_bytes(staging)) < unstated}
    for staging in sorted(sized, key=lambda staging: (-sized[staging], staging[1])):
        staged = dataclasses.replace(tile, staging=staging)
        planned = resources.plan([launch_of(staged)], layout, target, programs=programs)
        if planned is None or planned[0].stages <= tile.stages:
            continue
        deeper = dataclasses.replace(staged, stages=planned[0].stages)
        if candidate(deeper):
            return deeper
    return tile


def _best_width(widths: list[tuple[int, int]], held_tile: Callable, side: int, *,
                price_of: Callable, walked: bool = False) -> tuple[Tiles | None, bool]:
    """Pick the least-priced busy tile across `widths` under the shared cost model (`_tile_cost`), or the
    first balanced busy tile where the target states no tensor rate; balanced where it is the widest held
    width's tile at its balanced rows or, priced by the launch's walk (`walked`), one whose walk prices less
    than that tile's (a narrower tile filling the waves the widest leaves short). The widest held width is
    the widest the call's tile takes at all, not the widest its registers hold: an exactly summed tcgen05
    call's turns and running sums take three times its columns of tensor memory, so 128 columns, not the
    256 its accumulator area holds (row 15674: its 128-column tile read as unbalanced, a narrower one at
    more programs taken)."""
    busy_at, fallback = None, None
    best: tuple[tuple[float, float], Tiles] | None = None
    balanced_price, widest = None, None
    for block_n, held_rows in widths:
        # A width's rows that price no less than the least already found are never placed (`_held_tile`).
        tile, staged = held_tile(block_n, held_rows, ceiling=None if best is None else best[0])
        widest = block_n if widest is None and tile is not None else widest
        if tile is not None and staged:
            price = price_of(tile)
            if price is None:
                if tile.block_m >= min(held_rows, side):
                    return tile, block_n == widest
                busy_at = busy_at or tile
                continue
            if block_n == widest and tile.block_m >= min(held_rows, side):
                balanced_price = price
            if best is None or price < best[0]:
                best = (price, tile)
        else:
            fallback = fallback or tile
    if best is not None:
        price, chosen = best
        balanced = balanced_price is not None and (price == balanced_price
                                                   or (walked and price < balanced_price))
        return chosen, balanced
    return busy_at or fallback, False


def _held_widths(layouts: tuple, consumers: int, columns: list[int], role: int, most_rows: int,
                 side: int, *, sharing: int) -> list[tuple[int, int]]:
    """`derived`'s widths at `consumers` and the rows each holds in its consumers' registers (its Shape):
    every column width up to the widest the area holds at the rows `side` (`_balanced_side`,
    `_padded_side`), each holding a role's rows, its registers the most generous of `layouts`' (a layout
    holding fewer gives way at placement, `resources.placed`); `sharing` of them splitting a tile's rows
    (`_held_area`), each consumer's share no more than the rows a family fixes its accumulators at
    (`Family.accumulator_rows`, tcgen05's 128, which no other share's tile is granular at)."""
    if not columns:
        return []
    area = max(_held_area(layout, consumers, sharing) for layout in layouts)
    widest = next((block_n for block_n in columns if block_n * side <= area), columns[-1])
    fixed = layouts[0].accumulator_rows
    tallest = most_rows if fixed is None else min(most_rows, fixed * sharing)

    def held(block_n: int) -> int:
        return min(tallest, max(resources.held_rows(layout, consumers, block_n) // consumers * sharing
                                for layout in layouts))

    return [(block_n, held(block_n)) for block_n in columns if block_n <= widest and held(block_n) >= role]


def _held_area(layout: mosaic.Family, consumers: int, sharing: int) -> int:
    """The fp32 accumulator elements a tile of `consumers` consumers of `layout` holds, `sharing` of them
    splitting its rows (`Tiles.sharing`): every consumer's registers (`resources.held_area`) where they
    share each tile, one consumer's where each holds a tile of its own (ping-pong)."""
    return resources.held_area(layout, consumers) // consumers * sharing


def _steps(family: mosaic.Family, depths: tuple[int, ...] | None, depth: int | None, dtype,
           unit: int) -> list:
    """`derived`'s steps: the family's depths (or `depths`, a stage's own) the call's depth (where it has
    one) and the step `unit` divide, widest first as the family states them."""
    return [step for step in depths or family.depths(dtype)
            if (depth is None or depth % step == 0) and step % unit == 0]


def _side(layouts: tuple, consumers: int, role: int, most_rows: int, columns: list[int], rows: int,
          steps: list[int], *, padded: bool, step: Callable, sharing: int) -> int:
    """`derived`'s rows at `consumers`, `sharing` of them splitting a tile's rows: a grouped call's weighing
    its groups' padding (`_padded_side`, its tiles' steps priced by `step`), every other call's balancing
    its reads (`_balanced_side`)."""
    if padded:
        return _padded_side(layouts, consumers, role, most_rows, columns, rows, steps, step)
    return _balanced_side(layouts, consumers, role, most_rows, sharing=sharing)


def _balanced_side(layouts: tuple, consumers: int, role: int, most_rows: int, *, sharing: int) -> int:
    """`derived`'s balanced rows at `consumers`, `sharing` of them splitting a tile's rows: the square root
    of the accumulator area their registers hold (`_held_area`, `layouts`' most generous), which reads each
    operand fewest times a FLOP (1/rows + 1/columns at rows x columns = area), in whole roles, at least one,
    no more than the call's."""
    area = max(_held_area(layout, consumers, sharing) for layout in layouts)
    return max(role, min(most_rows, math.isqrt(area) // role * role))


def _padded_side(layouts: tuple, consumers: int, role: int, most_rows: int, columns: list[int], rows: int,
                 steps: list[int], step: Callable) -> int:
    """`derived`'s rows at `consumers` for a grouped call of `rows` rows a group on average: each group's
    last row tile holds half a tile of rows of padding on average, which its products multiply as any
    rows, so a tile of m rows does r / (r + m/2) of its products' work for the group's rows; the rows, in
    whole roles up to `most_rows`, whose step (`step`, `_step_seconds`: its products at the tensor rate or
    its operands through shared memory, the longer), at the widest of `columns` the
    consumers' accumulator area holds at those rows, costs least a row and a column of that useful work;
    the longest rows among equals. A tensor-bound step so takes shorter rows as a group's padding weighs
    more, where a step its shared memory bounds keeps the balanced side's fewer reads. An A100's mma.sync
    prices 64 x 256 and 128 x 128 alike a FLOP, its warps split to read their operands fewest times
    (`mosaic_sm80` `specialized`: 64 x 256 one warp a row block, 832 elements read a step of depth one
    against 768), so its groups' padding takes 64 rows: its grouped forwards so ran faster than 128 x 128
    at Qwen3-30B-A3B's and GPT-OSS-20B's routings. The balanced side
    (`_balanced_side`) where the target states no tensor rate."""
    balanced = _balanced_side(layouts, consumers, role, most_rows, sharing=consumers)
    area = max(resources.held_area(layout, consumers) for layout in layouts)
    best: tuple[float, int] | None = None
    # No rows past those the narrowest width's accumulator area holds: a taller tile holds no width.
    tallest = min(most_rows, area // columns[-1]) if columns else 0
    for block_m in range(role, tallest + 1, role):
        block_n = next(block_n for block_n in columns if block_n * block_m <= area)
        tiles = Tiles(block_m, block_n, steps[0], 2, 1, warpgroups=consumers, family=layouts[0].name)
        price = _tile_cost(tiles, family=layouts[0], rows=rows, width=block_n, padded=True, step=step)
        if price is None:
            return balanced
        if best is None or price[0] <= best[0]:
            best = (price[0], block_m)
    return balanced if best is None else best[1]


def _shaped(layout, block_m: int, block_n: int, step: int, *, consumers: int, programs: int, rows: int,
            width: int, multiprocessors: int, grouped: bool, walked: int | None = None,
            pingpong: bool = False, gathered: Gathered | None = None) -> Tiles:
    """`derived`'s tile of a shape and step on `layout`: a pair of multiprocessors a cluster runs two row
    tiles of one group where its layout's loads multicast and the call's rows (a group's on average, a
    kernel gradient's output rows) hold a tile's, not its own rows `gathered` (`Gathered.ROWS`: each
    program's, read where they lie), which then read the block they share once (a product's matrix, a
    kernel gradient's cotangent); a pair is two consumers' (`Tiles`), so a one-consumer tile, the fallback,
    runs alone; a layout whose products span a pair (`mosaic.Transport.pairs_product`, tcgen05's 2-SM MMA)
    runs every tile on its pair; `pingpong`, its consumers each taking tiles of their own; a kernel
    gradient's gathered steps (`Gathered.STEPS`) walk one column tile a band."""
    multicast = consumers > 1 and rows >= block_m and gathered is not Gathered.ROWS
    cluster = layout.cluster if layout.pairs_product or multicast else 1
    # The cluster tile's extents, the one statement the scheduler, its pricing and its launch read
    # (`pricing.cluster_rows`, `pricing.cluster_columns`: a pair's products both CTAs' columns): its band
    # walks the column tiles of the width its launch rounds up to them and the row tiles of the rows the
    # launch walks (`walked`).
    tile_rows = pricing.cluster_rows(block_m, cluster)
    tile_columns = pricing.cluster_columns(block_n, cluster, layout)
    column_tiles, row_tiles = -(-width // tile_columns), -(-(walked or rows) // tile_rows)
    band = (1 if gathered is Gathered.STEPS
            else resources.band(multiprocessors * programs, tile_rows, tile_columns, column_tiles,
                                row_tiles=row_tiles, grouped=grouped, cluster=cluster))
    # Its turns where fewer than its bundle's (`_turned`'s layouts).
    turns = None if layout.turns == bundles.named(layout.name, jnp.bfloat16, None).turns else layout.turns
    return Tiles(block_m, block_n, step, 2, band, warpgroups=consumers, cluster=cluster, family=layout.name,
                 programs=programs, pingpong=pingpong, turns=turns)
