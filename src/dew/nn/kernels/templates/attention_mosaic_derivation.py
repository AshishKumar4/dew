"""The attention template's Mosaic GPU mainloop's derivation (`attention_mosaic`'s `derived`, design §7): a
launch's config from its family's facts and the call's extents (`_derived`), the value columns and stages it
walks, and the facts its priced choices read (`_priced`)."""

import collections
import dataclasses
import functools
from collections.abc import Callable, Hashable, Iterable, Sequence

import jax
import jax.numpy as jnp
import tokamax

from dew import _cache
from dew._facts import Held
from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import assembled, band, cost, emission, mosaic, report, resources, swizzling
from dew.nn.kernels.templates.attention import Kind
from dew.nn.kernels.templates.attention_mosaic_fused import dq_summed
from dew.nn.kernels.templates.attention_mosaic_program import (
    BackwardTiles,
    Tiles,
    _width,
    extents,
    few_rows,
    fewer_rows,
    most_consumers,
    query_rows,
    stagings,
    walked_extents,
)
from dew.nn.kernels.templates.base import DERIVATIONS_HELD, derivation_contexts

WARPGROUP_WARPS = 4
"""The warps of a consumer role, a warpgroup's."""


def _pages_hold(page: int, tile: int, family: mosaic.Family) -> bool:
    """Whether a paged call's key tiles of `tile` keys lie in its pages of `page`: whole tiles a page, each
    read where it lies (`attention_mosaic_launch._paged_views`), or whole pages a tile, any page, its rows
    gathered through the table where `family` gathers rows (`attention_mosaic_forward.paged_reads`)."""
    return page % tile == 0 or (tile % page == 0 and family.gathers_rows)


def _keys(ba: tokamax.BoundArguments) -> int:
    """A call's keys, from its arrays: its key rows, or a paged call's table's slots, its pages a row times
    its pools' page (`forward`'s `table`)."""
    page = _page(ba)
    return ba.arguments["key"].shape[1] if page is None else ba.arguments["table"].shape[1] * page


def _computed(ba: tokamax.BoundArguments):
    """The dtype a call's values are read in: the query's where they are quantized codes (their `scales`
    given, `_codes_of`), their own otherwise."""
    query, value = ba.arguments["query"], ba.arguments["value"]
    return query.dtype if ba.arguments.get("scales") is not None else value.dtype


def _page(ba: tokamax.BoundArguments) -> int | None:
    """A paged call's keys a page, its pools' own (`forward`'s `table`); None for a call of rows of keys."""
    return None if ba.arguments.get("table") is None else ba.arguments["key"].shape[2]


def _band_held(kinds: tuple[Kind, ...], config: Tiles | BackwardTiles) -> bool:
    """Whether every tile `config`'s launches read a band side of (`Kind.BAND`) lies within one of its
    origins' groups and wholly within its band or wholly past it: a program's query rows (its consumers')
    dividing `band.BAND_GROUP`, a tile's origin one scalar (`attention_mosaic_program._param`), and each key
    tile dividing `band.BAND_ALIGN` (`band.band_column`: a 192-key tile from key 192 straddles an origin of
    256, and read as past the band dropped keys 256 to 383's biases, head review), the forward's, the dQ
    launch's and the dK/dV launch's own (`BackwardTiles.dkv`)."""
    if Kind.BAND not in kinds:
        return True
    tiles = (config, config.dkv) if isinstance(config, BackwardTiles) else (config,)
    return all(band.BAND_GROUP % (tile.consumers * tile.block_q) == 0 and band.BAND_GROUP % tile.block_q == 0
               and band.BAND_ALIGN % tile.block_k == 0 for tile in tiles)


def _column_blocks_of(family: mosaic.Family, dtype, value_width: int) -> list[int | None]:
    """The value columns a forward launch walks at once, widest first: the whole (None), then halved while a
    block stays whole swizzled columns, each block a launch (`Tiles.columns`), for a call no tile holds whole
    (an fp32 call's parts at width 128 on an H100: 64 x 64 staged 283,744 bytes of its 232,448, one
    consumer, et-fp32derive). A family that stages its operands swizzled takes a block at the narrowest
    swizzle its staged dtype has (`swizzling.NARROWEST_SWIZZLE_BYTES`, `swizzling.swizzle_for`'s least: a
    B200's scaled fp32 forward at width 128 holds 64 x 64 over 16 columns in 224 registers, where 32 spilled
    176 bytes, et-sneedfp32c); one whose products read registers, its own unit (`Family.column_unit`)."""
    whole = _width(value_width, family, dtype)
    # An fp32 call's operands stage as their bf16 parts (`MosaicForward.parts`).
    staged = jnp.bfloat16 if jnp.dtype(dtype) == jnp.dtype(jnp.float32) else dtype
    unit = (family.column_unit(dtype) if family.operands_in_registers
            else swizzling.swizzle_columns(staged, swizzling.NARROWEST_SWIZZLE_BYTES))
    return [None, *resources.halved_blocks(whole, unit)]


def _planned_stages(family: mosaic.Family, scope_of: Callable[[int], resources.Scope],
                    target: targets.GpuTarget, *, consumers: int, registers: int | None,
                    floor: int, most: int, resident: int) -> int:
    """Deepest ring in `[floor, most]` whose `scope_of(stages)` fits `target`'s share at `resident`
    programs per SM via `resources.plan` (rows 10948, 10962, 10993), every register fact `target`'s whatever
    GPU is in effect (an H100's backward deepened with an A100 in effect read the A100's setmaxnreg and
    raised, row 12800)."""
    if most <= floor or not family.budgets_registers:
        return floor
    with generation.as_target(target):
        capped = None if registers is None else min(registers, family.registers(consumers))
        launch = resources.Launch(scope=scope_of, consumers=consumers, registers=capped,
                                  floor=floor, most=most)
        planned = resources.plan((launch,), family, target, programs=resident)
    return floor if planned is None else planned[0].stages


def ranks(candidates: Sequence, target: targets.GpuTarget) -> bool:
    """Whether `candidates` are priced on `target` rather than taking the first."""
    return (len(candidates) > 1 and bool(target.multiprocessors)
            and bool(cost.rates(target, device=False).tensor))


def _price_key[T](price: Callable[[T], tuple | float | None], candidate: T) -> tuple:
    """Ordering key for a candidate's `price`: priced before unpriced (`None`)."""
    each = price(candidate)
    return (each is None, () if each is None else each)


def cheapest[T](candidates: Sequence[T], price: Callable[[T], tuple | float | None]) -> T:
    """The candidate `price` prices least, every one it prices before any it cannot (`None`), order breaking
    ties alone: an unpriced candidate wins only where none is priced, never by its place in the list, which
    states no measured speed."""
    return min(candidates, key=functools.partial(_price_key, price))


def cheapest_category[T, K: Hashable](candidates: Sequence[T], price: Callable[[T], tuple | float | None],
                                      category: Callable[[T], K]) -> K:
    """`category(cheapest(candidates, price))`, short-circuiting when all candidates share one category or
    an earlier rival beats every candidate of the competing category."""
    groups: dict[K, list[tuple[int, T]]] = {}
    for index, candidate in enumerate(candidates):
        groups.setdefault(category(candidate), []).append((index, candidate))
    if len(groups) == 1:
        return next(iter(groups))
    ordered = sorted(groups.items(), key=lambda group: len(group[1]))
    winner, first_group = ordered[0]
    best = min((*_price_key(price, candidate), index) for index, candidate in first_group)
    if len(ordered) == 2:
        other_category, other_group = ordered[1]
        for index, candidate in other_group:
            if (*_price_key(price, candidate), index) < best:
                return other_category
        return winner
    for each_category, group in ordered[1:]:
        for index, candidate in group:
            key = (*_price_key(price, candidate), index)
            if key < best:
                best, winner = key, each_category
    return winner


def _priced(target: targets.GpuTarget) -> targets.GpuTarget:
    """The facts a derivation's priced choice reads on `target`: its generation's canonical part's
    (`targets.TARGETS`) at `target`'s size (its multiprocessors and shared memory), as a launch's identity
    reads it (`report._identity`), so the config a priced choice takes on one part is the one every part of
    its generation and size takes (row 8372: a GH200's own prices took 64-key tiles where the H100's took 128
    and named its kernels apart). A build of a stated part (`training.ahead.BuildTarget.device_kind`) prices
    as one of its generation still: a run of a canonical build reads the part it runs on, and a part's own
    facts priced there named a GH200's kernels apart from the H100 build it ran (row 13252, reopened).
    Pricing alone: a launch's other schedule decisions that read a part's live facts
    (`attention_mosaic_forward.rewalks_in_place`'s bandwidth and launch latency) still may differ. Its L2's
    read plateau none: a part's own (`Measured.l2_bytes_per_second`), which no other part of its generation
    reads (kernel-templates.md §6: a part no measurement names states none; Train 1508's F2, a Workstation
    part priced at the Server Edition's L2). The canonical part's other measured facts it reads still (row
    14210)."""
    canonical = targets.TARGETS.get(target.generation)
    if canonical is None:
        return target
    measured = {kind: dataclasses.replace(part, l2_bytes_per_second=None)
                for kind, part in canonical.measured.items()}
    return dataclasses.replace(canonical, multiprocessors=target.multiprocessors,
                               shared_limit=target.shared_limit, measured=measured)


def _derived[Config: (Tiles, BackwardTiles)](family: mosaic.Family, dtype, held: int, walked: int,
                                             tiles: Callable[[int, int, int], Config],
                                             fits: Callable[[Config], bool], *,
                                             overlapped: bool, walks: Callable = extents,
                                             rows: int | None = None,
                                             least_walked: Callable[[int], int] = lambda rows: 1,
                                             least_held: Callable[..., int] = query_rows,
                                             choose: Callable[[list[Config]], Config] | None = None
                                             ) -> Config | None:
    """A launch's config from its family's facts and the call's extents (design §7): its
    consumers up to the family's count (`Family.consumers`, at most a launch's `most_consumers`)
    which runs under its partner's products as the consumers take turns, FlashAttention-3's), else one (a
    step issuing its products back to back, which turns only make wait); fewer where the `held` rows a
    consumer accumulates (a forward's queries, a dK/dV launch's keys) fill fewer of the family's units; each
    consumer's rows the family's unit (`_extents`' least: the rows its products cover, `Family.role_rows`, in
    whole swizzled rows); the tile it walks the largest of its extents (`walks`: a backward's the family's
    unit, `extents`, its walked tiles' weights and cotangents feeding products from registers, which at fewer
    rows than the unit cross warps (fs-backward-specialized: mma.sync at 32-row shares, no relayout lowers);
    a forward's `walked_extents`, a product's depth in whole swizzled rows) within the `walked` extent (at
    least `least_walked(rows)`, the walked tile a consumer of `rows` rows takes at least) whose live set a
    consumer's registers hold and
    whose two stages the block holds (`fits`), two the ring's busy depth, a slot loading while one is read;
    where its family's products read operands from registers, a tile its transposed streams staged at the
    family's own swizzle do not fit fits them staged narrowest (`Tiles.narrow`), a wide stage's bandwidth
    traded for the larger tile; fewer consumers where no tile of the family's count holds the block (a GPU
    of a smaller one). Where an `overlapped` step's program runs one consumer on registers its family
    budgets (no partner whose products a softmax runs under: a family of one, or a family whose products read
    registers falling back to one, `wide`), its consumer's rows twice the unit too, each warp two of the
    products' row tiles, FlashAttention 2's 128-row tile on one warpgroup, first among one consumer's tiles,
    where its first key tile holds, each key tile's loads and fragments read once for twice the queries (an
    A100 at width 128, 128 x 32 against 64 x 64, ptxas 250 and 189 registers spilling none; width 64, 128 x
    64 against 64 x 128, two programs a multiprocessor against one, et-a100tile2); then the unit, then
    fewer rows. `tiles(rows, walked, consumers)` builds the config; `rows` a consumer's where given
    (a backward's `fewer_rows`), else `least_held`'s for the `held` rows: a forward's least query tile
    (`query_rows`: the issuer's rows for a decode step's few), a backward's a role's rows (`_role_rows`).
    None where no tile fits."""
    unit = least_held(family, dtype, held) if rows is None else rows
    most = min(most_consumers(family, tiles(unit, family.rows, 1)), family.consumers) if overlapped else 1
    # Twice the unit a consumer where the program runs one: a family of one consumer, or a family whose
    # products read registers at its fallback to one (a fed mma.sync's two consumers that hold no tile, its
    # one then FlashAttention 2's 128 rows, as a family of one derives it).
    wide = (rows is None and overlapped and family.budgets_registers
            and (most == 1 or family.operands_in_registers))

    def padded(rows: int, consumers: int) -> int:
        return -(-held // (rows * consumers)) * rows * consumers

    def counts(rows: int) -> range:
        return range(max(1, min(most, -(-held // rows))), 0, -1)

    def first(groups: Iterable[tuple[int, Iterable[int]]]) -> Config | None:
        picked: list[Config] = []
        for grp_rows, tried in groups:
            for consumers in tried:
                if (consumers > 1
                        and padded(grp_rows, consumers) - padded(grp_rows, consumers - 1) > held // 8):
                    # A count whose tile pads the held rows by more than an eighth of them beyond the next
                    # count's (a 192-row tile of 3 consumers over a 256-row shard pads it by half, where
                    # 2 consumers' 128 pad none): the call's padding is a copy and its last tile wasted.
                    continue
                # Each walked tile that fits, at its first staging, priced against the rest where `choose`
                # prices: a larger tile is not the faster at every call (M-NA-11b-gh200: a T512 training
                # walk of d128 with sinks at 64 x 128 took 72.80 us, at 64 x 64 47.49, the same residency).
                for extent in walks(family, dtype, max(walked, least_walked(grp_rows))):
                    for narrow in stagings(family):
                        config = dataclasses.replace(tiles(grp_rows, extent, consumers), narrow=narrow)
                        if fits(config):
                            if choose is None:
                                return config
                            picked.append(config)
                            break
        if not picked:
            return None
        return picked[0] if len(picked) == 1 or choose is None else choose(picked)

    # The unit at the counts above one first (FlashAttention 3's consumers); then one consumer's heights:
    # twice the unit where `wide` and the held rows take it, padding them by no more than an eighth beyond
    # the unit's, then the unit (priced together by `choose` so e.g. 64x64 can beat 128x32 on sm80, row
    # 6216); then, for a call of fewer rows than a role's, fewer of them a tile at every count, its issuer's
    # rows at least, where no tile of them all holds.
    top = (held if rows is None and not family.budgets_registers
           else 2 * unit if wide else unit)
    heights = ([] if rows is not None or top <= unit else
               [h for h in extents(family, dtype, top)
                if h > unit and padded(h, 1) - padded(unit, 1) <= held // 8])
    heights.append(unit)
    fewer = range(unit - family.rows, 0, -family.rows) if rows is None and few_rows(family, held) else ()
    tiers = (
        ((unit, [count for count in counts(unit) if count > 1]),),
        tuple((height, [1]) for height in heights),
        *(((r, counts(r)),) for r in fewer),
    )
    return next((config for config in (first(tier) for tier in tiers) if config is not None), None)


def _role_rows(family: mosaic.Family, dtype, held: int) -> int:
    """A backward launch's least held tile: a role's rows in whole swizzled rows (`extents`), however few
    the call's keys. Its two launches transpose its tiles (`backward_family`: dQ's rows its queries, dK/dV's
    its keys), so a side of fewer rows is both sides' (`fewer_rows`, `_sides`); the issuer's rows a forward
    takes for a few queries (`query_rows`) gave a 16-token training step's keys 16 rows under 64 queries, and
    neither launch lowered on mma.sync ("Cannot cast to layout" of the 16 key rows to the 64 a consumer's
    fragments tile; at 32 tokens the one launch's "cannot relayout", et-detbwd)."""
    return extents(family, dtype, held)[-1]


def _least_keys(family: mosaic.Family, rows: int) -> int:
    """The key tile a forward consumer of `rows` rows walks at least: a tile of fewer rows than a role's lays
    its warps along its keys, a whole 16-key product's columns each (`MosaicForward._launch_legal`), so a
    call of fewer keys pads to them (a 3-query call's 16-row tile over its 3 keys derived only 32-key tiles,
    each refused)."""
    return WARPGROUP_WARPS * 16 if rows < family.role_rows else 1


def _fewer_hooked(score_mod, family: mosaic.Family) -> bool:
    """Whether a backward of `score_mod` takes fewer rows a consumer than a role's on `family` (`fewer_rows`):
    a call of no score hook, or one whose family reads its products' fragments from registers
    (`Family.operands_in_registers`, mma.sync's), where `_score_logits` places query coordinates in the
    accumulator's layout so row-indexed hooks (`q_pos[:, :1]`) lower at 32-row tiles too (rows 7279, 7280,
    7360)."""
    return score_mod is None or family.operands_in_registers


def _sides(rows: int, family: mosaic.Family, dtype, extent: int) -> tuple[int, ...]:
    """A backward's walked tile of a consumer's `rows` below a role's (`fewer_rows`): whole multiples of them
    and of its swizzled rows, a launch's walked tile the other's consumer rows (`extents`' bounds)."""
    return tuple(side for side in walked_extents(family, dtype, extent) if side % rows == 0)


def _query_walk(rows: int | None) -> Callable[..., tuple[int, ...]]:
    """The query blocks a backward walks for a consumer of `rows` rows, largest first: a role's (None)
    `extents`, fewer rows' (`fewer_rows`) `_sides`; its derivation's walk and its ladder's (`ladder`)."""
    return extents if rows is None else functools.partial(_sides, rows)


def _columns_legal(ba: tokamax.BoundArguments, config: BackwardTiles, family: mosaic.Family, dtype) -> bool:
    """Whether a backward config's consumers and programs split the call's widths as `family` stages them
    (`MosaicBackward.legal`'s last part): a shared key block's consumers each their share of the columns, a
    width split among programs its shares."""
    def unit(width: int) -> int:
        if not family.operands_in_registers:
            return family.column_unit(dtype)
        tile = swizzling.swizzle_columns(dtype, swizzling.swizzle_for(dtype, width))
        return max(family.column_unit(dtype), tile)

    if config.shared_keys:
        # Every consumer's share of the keys whole rows of a swizzle the exchange stages them at
        # (`swizzling.swizzle_for`), its share of the columns whole swizzled rows (and whole swizzle tiles of
        # the full-width operand on register-operand families, `unit`, `attention_mosaic_coop`).
        q_width = _width(ba.arguments["query"].shape[-1], family, dtype)
        share = q_width // config.consumers
        narrowest = family.narrowest_columns(dtype)
        return (config.fused and config.queries_first and config.consumers > 1 and config.columns == 1
                and (config.block_k // config.consumers) % narrowest == 0
                and share % unit(q_width) == 0)
    # A width split among programs adds its dQ once, in no fused launch, each share whole swizzled rows
    # and, where its family's products read their right operand's columns from a block staged at its
    # whole width (`Family.operands_in_registers`), whole swizzle tiles of that block: an A100's accurate
    # dQ under a score hook split 64 columns in two, its keys' 64-column tile sliced at 32, and failed to
    # lower ("slice size (32) divisible by the tile size (64)", FS-A100CHECK1d, acchook3).
    widths = [_width(ba.arguments[name].shape[-1], family, dtype) for name in ("query", "value")]
    units = [unit(width) for width in widths]
    return config.columns == 1 or (not config.fused and all(
        (width / config.columns) % unit == 0 for width, unit in zip(widths, units, strict=True)))


_BACKWARD_PRICE_WORK: collections.OrderedDict[
    Hashable, Held[tuple[tuple[bool, emission.Work, int, int | None, float], ...] | None]
] = collections.OrderedDict()
"""Hookless backward pricing work keyed by `(hookless_op, operand_specs, config, target, contexts)` so
paramless score-hook variants reuse the plain backward's traced kernel work."""


def backward_price_work(
    hookless,
    ba: tokamax.BoundArguments,
    operands: tuple,
    config: BackwardTiles,
    target: targets.GpuTarget,
    dq_prefix: str,
) -> tuple[tuple[bool, emission.Work, int, int | None, float], ...] | None:
    """Trace `hookless`'s backward launch at `config` and return `(is_dq, work, programs, held, warps)` per
    emitted kernel, cached across calls sharing the same hookless launch, operand shapes, config, target
    and derivation contexts (`_cache.holding`)."""
    leaves, structure = jax.tree.flatten(operands)
    operand_specs = (structure, tuple((tuple(leaf.shape), str(leaf.dtype))
                                      if hasattr(leaf, "dtype") and hasattr(leaf, "shape") else leaf
                                      for leaf in leaves))
    work_key = (hookless, operand_specs, config, target, derivation_contexts())

    def trace_work() -> tuple[tuple[bool, emission.Work, int, int | None, float], ...] | None:
        identity = report._identity(hookless, ba, target)

        def priced(*args):
            return hookless._fwd(*args, interpret=False, config=config)[0]

        priced.__name__ = priced.__qualname__ = (
            f"priced_{type(hookless).__name__}_l{report._digest(identity)}_c{report._digest(repr(config))}")
        with report.launching(hookless, ba, config):
            traced = jax.make_jaxpr(priced)(*operands)
        if not (found := emission.launched_kernels(traced.jaxpr)):
            return None
        return tuple(
            (assembled.kernel_of(kernel.params.get("name") or "")[0].startswith(dq_prefix),
             launched.work, emission.launch_programs(kernel), emission.held_of(kernel, target),
             launched.warps)
            for kernel, launched in found)

    return _cache.holding(_BACKWARD_PRICE_WORK, work_key, trace_work, DERIVATIONS_HELD)


def derive_backward_rows(family: mosaic.Family, dtype, keys: int, queries: int,
                         make: Callable[[int, int, int], BackwardTiles],
                         fits: Callable[[BackwardTiles], bool]) -> BackwardTiles | None:
    """Derive a backward tile config on `family`, trying the role's rows then each `fewer_rows` step."""
    for rows in (None, *fewer_rows(family)):
        if config := _derived(family, dtype, keys, queries, make, fits,
                              overlapped=False, rows=rows, walks=_query_walk(rows), least_held=_role_rows):
            return config
    return None


def shared_candidates(family: mosaic.Family, dtype, keys: int, queries: int, stages: int,
                      fits: Callable[[BackwardTiles], bool]) -> list[BackwardTiles]:
    """Shared-keys fused backward candidates on a register-operand family whose consumers share keys
    (`Family.shared_consumers`): at `stages`, plus a wider-tile single-stage candidate when `stages == 2`."""
    if not (family.operands_in_registers and family.shared_consumers > family.consumers):
        return []

    def at(depth: int) -> BackwardTiles | None:
        def sharing(rows: int, walked: int, _consumers: int) -> BackwardTiles:
            return BackwardTiles(walked, rows, depth, family.shared_consumers, fused=True,
                                 family=family.name, shared_keys=True)

        return derive_backward_rows(family, dtype, keys, queries, sharing, fits)

    found = [c for c in (at(stages),) if c is not None]
    if stages == 2 and (wider := at(1)) is not None and (
            not found or wider.block_q * wider.block_k > found[0].block_q * found[0].block_k):
        found.append(wider)
    return found


def one_launch(family: mosaic.Family, dtype, keys: int, queries: int, fed: Sequence[mosaic.Family],
               dkv: dict, *, stages: int, raised: bool,
               fits: Callable[[BackwardTiles], bool]) -> BackwardTiles | None:
    """`derived`'s one launch at `stages`: on the fed layout with its consumers (FlashAttention 3's CTA),
    keys first on the dQ launch's layout, or a key block its consumers share; None where none holds."""
    derive = functools.partial(_derived, least_held=_role_rows)
    producer = [family] if fed and raised else []
    layouts = (*producer, *(layout for layout in fed if layout.name != family.name))
    for layout in layouts:
        def fed_fused(rows: int, walked: int, consumers: int, layout=layout) -> BackwardTiles:
            return BackwardTiles(walked, rows, stages, consumers, fused=True, family=layout.name)

        config = derive(layout, dtype, keys, queries, fed_fused, fits, overlapped=True)
        if config is not None and config.consumers > 1:
            return config
    if dq_summed(family, family.shared_consumers) and family.shared_consumers > family.consumers:
        def paired(rows: int, walked: int, _consumers: int) -> BackwardTiles:
            return BackwardTiles(walked, rows, stages, family.shared_consumers, fused=True,
                                 family=family.name)

        if config := derive_backward_rows(family, dtype, keys, queries, paired, fits):
            return config
    for shared in [*({**dkv, "staged_logits": staged} for staged in (False, True) if dkv), {}]:
        def fused(rows: int, walked: int, consumers: int, shared=shared) -> BackwardTiles:
            return BackwardTiles(walked, rows, stages, consumers, fused=True, family=family.name, **shared)

        if config := derive_backward_rows(family, dtype, keys, queries, fused, fits):
            return config
    for layout in layouts:
        def sharing(rows: int, walked: int, consumers: int, layout=layout) -> BackwardTiles:
            return BackwardTiles(walked, rows, stages, consumers, fused=True, family=layout.name,
                                 shared_keys=True)

        if config := derive(layout, dtype, keys, queries, sharing, fits, overlapped=True):
            return config
    return None
