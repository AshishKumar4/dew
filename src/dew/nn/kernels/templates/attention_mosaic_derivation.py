"""The attention template's Mosaic GPU mainloop's derivation (`attention_mosaic`'s `derived`, design §7): a
launch's config from its family's facts and the call's extents (`_derived`), the value columns and stages it
walks, and the facts its priced choices read (`_priced`)."""

import collections
import dataclasses
import functools
import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import Literal

import jax
import jax.numpy as jnp
import tokamax
from jax._src.pallas import mpmd
from jax._src.state import types as state_types
from jax.core import ShapedArray

from dew import _cache
from dew._facts import Held
from dew.nn.kernels import generation, launches, targets
from dew.nn.kernels.templates import (
    assembled,
    attention_algebra as algebra,
    axes,
    band,
    cost,
    emission,
    mosaic,
    mosaic_sm80,
    report,
    resources,
    swizzling,
)
from dew.nn.kernels.templates.attention import Kept, Kind
from dew.nn.kernels.templates.attention_mosaic_fused import dq_summed
from dew.nn.kernels.templates.attention_mosaic_program import (
    BackwardTiles,
    Tiles,
    TileWalk,
    _width,
    bundle_of,
    extents,
    few_rows,
    fewer_rows,
    most_consumers,
    query_rows,
    stagings,
    stated,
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
    tile dividing `band.BAND_ALIGN` (`band.band_column`), across the forward, dQ, and dK/dV launches
    (`BackwardTiles.dkv`)."""
    if Kind.BAND not in kinds:
        return True
    tiles = (config, config.dkv) if isinstance(config, BackwardTiles) else (config,)
    return all(band.BAND_GROUP % (tile.consumers * tile.block_q) == 0 and band.BAND_GROUP % tile.block_q == 0
               and band.BAND_ALIGN % tile.block_k == 0 for tile in tiles)


def _column_blocks_of(family: mosaic.Family, dtype, value_width: int) -> list[int | None]:
    """The value columns a forward launch walks at once, widest first: the whole (None), then halved while a
    block stays whole swizzled columns, each block a launch (`Tiles.columns`), for calls no tile holds whole.
    A family staging operands swizzled steps down to `swizzling.NARROWEST_SWIZZLE_BYTES` at the staged dtype;
    register-operand families step down to `Family.column_unit`."""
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
    programs per SM via `resources.plan`, with every register fact read under `target` rather than the
    ambient GPU."""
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
    """The facts a derivation's priced choice reads on `target`: its generation's canonical part
    (`targets.TARGETS`) at `target`'s size (multiprocessors and shared memory), matching `report._identity`
    so every part of the same generation and size selects the same priced config. Drops part-specific
    `l2_bytes_per_second` (kernel-templates.md §6) while keeping canonical measured rates; live schedule
    choices outside pricing (`rewalks_in_place`) still read `target`'s own facts."""
    canonical = targets.TARGETS.get(target.generation)
    if canonical is None:
        return target
    measured = {kind: dataclasses.replace(part, l2_bytes_per_second=None)
                for kind, part in canonical.measured.items()}
    return dataclasses.replace(canonical, multiprocessors=target.multiprocessors,
                               shared_limit=target.shared_limit, measured=measured)


def _derived[Config: (Tiles, BackwardTiles)](family: mosaic.Family, dtype, held: int, walked: int,
                                             tiles: Callable[[int, int, int, bool], Config],
                                             fits: Callable[[Config], bool], *,
                                             overlapped: bool, walks: Callable = extents,
                                             rows: int | None = None,
                                             least_walked: Callable[[int], int] = lambda rows: 1,
                                             least_held: Callable[..., int] = query_rows,
                                             choose: Callable[[list[Config]], Config] | None = None
                                             ) -> Config | None:
    """A launch's config from its family's facts and the call's extents (design §7): up to `Family.consumers`
    (capped by `most_consumers`) when `overlapped`, else one; fewer where `held` rows fill fewer units.
    Each consumer's rows start at the family's unit (`Family.role_rows`, in whole swizzled rows) and walk
    the largest legal extent (`walks`: `extents` for backward register-fed tiles, `walked_extents` for
    forward) within `walked` (at least `least_walked(rows)`) whose registers and stages satisfy `fits`,
    trying narrow swizzle fallback (`Tiles.narrow`) on register-operand families. Single-consumer register-
    budgeted `overlapped` launches also consider twice the unit height (FlashAttention-2's 128-row tile)
    alongside the unit height when `choose` ranks them, before stepping down to fewer rows. `tiles(rows,
    walked, consumers, narrow)` builds each candidate; `rows` fixes the consumer height, else `least_held`
    chooses it (`query_rows` forward, `_role_rows` backward). Returns None if no tile fits."""
    unit = least_held(family, dtype, held) if rows is None else rows
    stages_list = stagings(family)
    most = (min(most_consumers(family, tiles(unit, family.rows, 1, stages_list[0])),
                family.shared_consumers) if overlapped else 1)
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
            walked_sizes = walks(family, dtype, max(walked, least_walked(grp_rows)))
            for consumers in tried:
                if (consumers > 1
                        and padded(grp_rows, consumers) - padded(grp_rows, consumers - 1) > held // 8):
                    # A count whose tile pads the held rows by more than an eighth of them beyond the next
                    # count's (a 192-row tile of 3 consumers over a 256-row shard pads it by half, where
                    # 2 consumers' 128 pad none): the call's padding is a copy and its last tile wasted.
                    continue
                # Each walked tile that fits, at its first staging, priced against the rest where `choose`
                # prices: a larger tile is not faster for every call shape.
                for extent in walked_sizes:
                    for narrow in stages_list:
                        config = tiles(grp_rows, extent, consumers, narrow)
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
    # the unit's, then the unit (priced together by `choose` so smaller tiles can win when cheaper); then, for
    # a call of fewer rows than a role's, fewer of them a tile at every count, its issuer's rows at least,
    # where no tile of them all holds.
    top = (held if rows is None and not family.budgets_registers
           else 2 * unit if wide else unit)
    heights = ([] if rows is not None or top <= unit else
               [h for h in extents(family, dtype, top)
                if h > unit and padded(h, 1) - padded(unit, 1) <= held // 8])
    heights.append(unit)
    fewer = range(unit - family.rows, 0, -family.rows) if rows is None and few_rows(family, held) else ()
    above = [count for count in counts(unit) if count > 1]
    single = tuple((height, [1]) for height in heights)
    # Families whose collective multi-consumer pipeline is optional (`shared_consumers > consumers`, e.g.
    # cp.async's 2-consumer shared K/V walk) price shared and single-consumer candidates in the same tier.
    if family.shared_consumers > family.consumers and above:
        top_tiers = ((*single, (unit, above)),) if choose is not None else (single, ((unit, above),))
    else:
        top_tiers = (((unit, above),), single)
    tiers = (*top_tiers, *(((r, counts(r)),) for r in fewer))
    return next((config for config in (first(tier) for tier in tiers) if config is not None), None)


def _role_rows(family: mosaic.Family, dtype, held: int) -> int:
    """A backward launch's least held tile: a role's rows in whole swizzled rows (`extents`), however few
    the call's keys. Its two launches transpose tiles (`backward_family`), so a smaller row tile must be
    shared across both sides (`fewer_rows`, `_query_walk`) rather than shrinking one side independently."""
    return extents(family, dtype, held)[-1]


def _fewer_hooked(score_mod, family: mosaic.Family) -> bool:
    """Whether a backward of `score_mod` takes fewer rows a consumer than a role's on `family` (`fewer_rows`):
    a call of no score hook, or one whose family reads its products' fragments from registers
    (`Family.operands_in_registers`, mma.sync's), where `_score_logits` places query coordinates in the
    accumulator's layout so row-indexed hooks (`q_pos[:, :1]`) lower at 32-row tiles too."""
    return score_mod is None or family.operands_in_registers


def _query_walk(rows: int | None) -> Callable[..., tuple[int, ...]]:
    """The query blocks a backward walks for a consumer of `rows` rows, largest first: `extents` for a full
    role (None), else `walked_extents` filtered to multiples of `rows` (`fewer_rows`)."""
    if rows is None:
        return extents
    return lambda family, dtype, extent: tuple(
        side for side in walked_extents(family, dtype, extent) if side % rows == 0)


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
    # and, where its family reads right-operand columns from a full-width staged block
    # (`Family.operands_in_registers`), whole swizzle tiles of that block so slicing stays aligned.
    if config.columns == 1:
        return True
    if config.fused:
        return False
    widths = [_width(ba.arguments[name].shape[-1], family, dtype) for name in ("query", "value")]
    units = [unit(width) for width in widths]
    return all((width / config.columns) % u == 0 for width, u in zip(widths, units, strict=True))


_FORWARD_PRICE_WORK: collections.OrderedDict[
    Hashable, Held[tuple[tuple[emission.Work, int, int | None, float], ...] | None]
] = collections.OrderedDict()
"""Hookless forward pricing work keyed by `(hookless_op, operand_specs, residuals, config, target,
contexts)` so repeated `price_config` calls and paramless hook variants reuse one traced launch."""

_FORWARD_SPLIT_EMITTED: collections.OrderedDict[
    Hashable, Held[tuple[tuple, ...] | Literal[False] | None]
] = collections.OrderedDict()
"""Split-invariant `Emitted` templates traced once at `splits=2` for full-form split inference forwards
(`splits >= 2`, `Kept.NONE` or `Kept.OUTPUT`).

Why `Emitted` does not depend on the numeric value of `splits >= 2`:
- `q_tiles` is absent from `emission._Counting.place`, so `program.split()`, `program.query_tile()` and
  `slice_of` see an opaque `axis_index_p` and `splits` enters only as an integer divisor/remainder literal
  with identical `operation_work`.
- Every `program.splits == 1` branch (`_stored_walk`, `persists`, causal grid order) is false for all
  `splits >= 2`.
- Output buffers scale only along `rows_out = queries * splits` while every store tile remains fixed at
  `block_q`.
- Full-form inference launches are unsegmented (`stated.segment_shares is None`, `stated.issued is None`).
A future template that branches on `splits` past 1, changes tile shapes with `splits`, or adds `q_tiles`
to `_Counting.place` breaks this invariance and must not enter `_FORWARD_SPLIT_EMITTED`."""


def _trace_forward_direct(hookless, ba: tokamax.BoundArguments, operands: tuple, residuals: Kept,
                          config: Tiles, target: targets.GpuTarget
                          ) -> tuple[tuple[emission.Work, int, int | None, float], ...] | None:
    identity = report._identity(hookless, ba, target)

    def priced(*args):
        return hookless._main_launch(*args, residuals=residuals, interpret=False, config=config,
                                     pricing=True)

    priced.__name__ = priced.__qualname__ = (
        f"priced_{type(hookless).__name__}_l{report._digest(identity)}_c{report._digest(repr(config))}")
    with generation.assumed(target), report.launching(hookless, ba, config):
        traced = launches.priced_trace(priced, *operands)
    if not (found := emission.launched_kernels(traced.jaxpr)):
        return None
    return tuple(
        (launched.work, emission.launch_programs(kernel), emission.held_of(kernel, target), launched.warps)
        for kernel, launched in found)


def _split_forward_templates(base_op, ba: tokamax.BoundArguments, operands: tuple, residuals: Kept,
                             config: Tiles, target: targets.GpuTarget
                             ) -> tuple[tuple, ...] | Literal[False] | None:
    """Trace `base_op` (at `splits=2`) once and extract each `mpmd_map_p` kernel's split-invariant
    `Emitted` template; returns `False` if any emitted kernel is not split-repriceable."""
    q_in = ba.arguments["query"]
    raw_keys = _keys(ba)
    if q_in.shape[1] <= 0 or raw_keys <= 0:
        return False
    identity = report._identity(base_op, ba, target)

    def priced(*args):
        return base_op._main_launch(*args, residuals=residuals, interpret=False, config=config,
                                    pricing=True)

    priced.__name__ = priced.__qualname__ = (
        f"priced_{type(base_op).__name__}_l{report._digest(identity)}_c{report._digest(repr(config))}")
    with generation.assumed(target), report.launching(base_op, ba, config):
        traced = launches.priced_trace(priced, *operands)
        if not (found := emission.launched_kernels(traced.jaxpr)):
            return None
        family = bundle_of(config, q_in.dtype, target=target)
        if q_in.shape[0] % base_op.parts:
            return False
        # Match `_launch_flops`'s canonical logical batch (`packed // parts`).
        batch, heads = q_in.shape[0] // base_op.parts, q_in.shape[2]
        keys_count = axes.whole(raw_keys, config.block_k)
        spec = algebra.Forward("full", raw_keys, ids=False, scale=1.0)
        templates = []
        for kernel, traced_launched in found:
            if kernel.primitive is not mpmd.mpmd_map_p:
                return False
            (mesh,) = kernel.params["meshes"]
            if "q_tiles" not in mesh.grid_names:
                return False
            q_tiles = mesh.grid[mesh.grid_names.index("q_tiles")]
            base_programs = math.prod(mesh.grid)
            if q_tiles % 2 or base_programs % 2:
                return False
            if kernel.params.get("input_output_aliases"):
                return False
            num_inputs = len(kernel.invars)
            buffers = emission.buffers_of(kernel)
            output_avals: dict[int, ShapedArray] = {}
            for at, (buf, aval) in buffers.items():
                if at >= num_inputs:
                    inner = aval.inner_aval if isinstance(aval, state_types.AbstractRef) else aval
                    if (buf < num_inputs or not isinstance(inner, ShapedArray)
                            or jnp.issubdtype(inner.dtype, jax.dtypes.extended)
                            or math.prod(inner.shape) % 2):
                        return False
                    output_avals[at] = inner
            queries = (q_tiles // 2) * config.consumers * config.block_q
            tile_walk = TileWalk((queries, keys_count), (config.block_q, config.block_k), config.consumers,
                                 common=family.feeds_itself, splits=2)
            stated_2 = stated(spec, batch, heads, tile_walk=tile_walk)
            if stated_2 is None:
                return False
            counted = emission.emitted_of(kernel, stated_2)
            # Reject template extraction if the reconstructed `Stated` disagrees with the traced launch.
            if emission.launched_from(counted, stated_2, base_programs, buffers,
                                      mosaic=True) != traced_launched:
                return False
            cluster_size = math.prod(mesh.cluster)
            templates.append((counted, base_programs, cluster_size, buffers, output_avals,
                              emission.held_of(kernel, target), spec, batch, heads, tile_walk))
        return tuple(templates)


def forward_price_work(
    hookless,
    ba: tokamax.BoundArguments,
    operands: tuple,
    residuals: Kept,
    config: Tiles,
    target: targets.GpuTarget,
) -> tuple[tuple[emission.Work, int, int | None, float], ...] | None:
    """Trace `hookless`'s forward launch at `config` and return `(work, programs, held, warps)` per emitted
    kernel, cached across calls sharing the same hookless launch, typed operand signature, residuals, config,
    target and derivation contexts (`_cache.holding`). For full-form split inference launches (`splits >= 2`),
    reuses one `splits=2` `Emitted` template via `emission.launched_from` so sweeping split counts traces
    and emits the kernel body once."""
    from dew.nn.kernels.options import abstract_signature

    sig = abstract_signature(operands)
    contexts = derivation_contexts()
    work_key = (hookless, sig, residuals, config, target, contexts)

    def compute() -> tuple[tuple[emission.Work, int, int | None, float], ...] | None:
        if hookless.splits >= 2 and residuals is not Kept.SPLIT and hookless.form == "full":
            base_op = dataclasses.replace(hookless, splits=2)
            split_key = (base_op, sig, residuals, config, target, contexts)
            templates = _cache.holding(
                _FORWARD_SPLIT_EMITTED, split_key,
                lambda: _split_forward_templates(base_op, ba, operands, residuals, config, target),
                DERIVATIONS_HELD)
            if templates is None:
                return None
            if templates is not False:
                splits = hookless.splits
                priced_launches = []
                for (counted, base_programs, cluster_size, buffers, output_avals, held, spec, batch, heads,
                     tile_walk) in templates:
                    stated_s = stated(spec, batch, heads, tile_walk=tile_walk._replace(splits=splits))
                    if stated_s is None:
                        return _trace_forward_direct(hookless, ba, operands, residuals, config, target)
                    programs_s = (base_programs // 2) * splits
                    buffers_s = {
                        at: (buf, ShapedArray((math.prod(out.shape) // 2 * splits,), out.dtype)
                             if (out := output_avals.get(at)) is not None else aval)
                        for at, (buf, aval) in buffers.items()}
                    launched = emission.launched_from(counted, stated_s, programs_s, buffers_s, mosaic=True)
                    priced_launches.append((launched.work, programs_s * cluster_size, held, launched.warps))
                return tuple(priced_launches)
        return _trace_forward_direct(hookless, ba, operands, residuals, config, target)

    return _cache.holding(_FORWARD_PRICE_WORK, work_key, compute, DERIVATIONS_HELD)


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
    emitted kernel, cached across calls sharing the same hookless launch, typed operand signature
    (`options.abstract_signature`), config, target and derivation contexts (`_cache.holding`)."""
    from dew.nn.kernels.options import abstract_signature

    work_key = (hookless, abstract_signature(operands), config, target, derivation_contexts())

    def trace_work() -> tuple[tuple[bool, emission.Work, int, int | None, float], ...] | None:
        identity = report._identity(hookless, ba, target)

        def priced(*args):
            return hookless._fwd(*args, interpret=False, config=config)[0]

        priced.__name__ = priced.__qualname__ = (
            f"priced_{type(hookless).__name__}_l{report._digest(identity)}_c{report._digest(repr(config))}")
        with report.launching(hookless, ba, config):
            traced = launches.priced_trace(priced, *operands)
        if not (found := emission.launched_kernels(traced.jaxpr)):
            return None
        return tuple(
            (assembled.kernel_of(kernel.params.get("name") or "")[0].startswith(dq_prefix),
             launched.work, emission.launch_programs(kernel), emission.held_of(kernel, target),
             launched.warps)
            for kernel, launched in found)

    return _cache.holding(_BACKWARD_PRICE_WORK, work_key, trace_work, DERIVATIONS_HELD)


def derive_backward_rows(family: mosaic.Family, dtype, keys: int, queries: int,
                         make: Callable[[int, int, int, bool], BackwardTiles],
                         fits: Callable[[BackwardTiles], bool]) -> BackwardTiles | None:
    """Derive a backward tile config on `family`, trying the role's rows then each `fewer_rows` step."""
    for rows in (None, *fewer_rows(family)):
        if config := _derived(family, dtype, keys, queries, make, fits,
                              overlapped=False, rows=rows, walks=_query_walk(rows), least_held=_role_rows):
            return config
    return None


def shared_candidates(family: mosaic.Family, dtype, keys: int, queries: int, stages: int,
                      fits: Callable[[BackwardTiles], bool]) -> list[BackwardTiles]:
    """Shared-keys fused backward candidates on `CpAsync` whose consumers share keys
    (`Family.shared_consumers`): at `stages`, plus a wider-tile single-stage candidate when `stages == 2`."""
    if not (isinstance(family, mosaic_sm80.CpAsync) and family.shared_consumers > family.consumers):
        return []

    def at(depth: int) -> BackwardTiles | None:
        def sharing(rows: int, walked: int, _consumers: int, narrow: bool) -> BackwardTiles:
            return BackwardTiles(walked, rows, depth, family.shared_consumers, fused=True,
                                 family=family.name, shared_keys=True, narrow=narrow)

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
    layouts = (*producer, *(layout for layout in fed if layout not in producer))
    for layout in layouts:
        def fed_fused(rows: int, walked: int, consumers: int, narrow: bool, layout=layout) -> BackwardTiles:
            return BackwardTiles(walked, rows, stages, consumers, fused=True, family=layout.name,
                                 narrow=narrow)

        for rows in (None, *fewer_rows(layout)):
            config = derive(layout, dtype, keys, queries, fed_fused, fits, overlapped=True,
                            rows=rows, walks=_query_walk(rows))
            if config is not None and config.consumers > 1:
                return config
    if dq_summed(family, family.shared_consumers) and family.shared_consumers > family.consumers:
        def paired(rows: int, walked: int, _consumers: int, narrow: bool) -> BackwardTiles:
            return BackwardTiles(walked, rows, stages, family.shared_consumers, fused=True,
                                 family=family.name, narrow=narrow)

        if config := derive_backward_rows(family, dtype, keys, queries, paired, fits):
            return config
    for shared in [*({**dkv, "staged_logits": staged} for staged in (False, True) if dkv), {}]:
        def fused(rows: int, walked: int, consumers: int, narrow: bool, shared=shared) -> BackwardTiles:
            return BackwardTiles(walked, rows, stages, consumers, fused=True, family=family.name,
                                 narrow=narrow, **shared)

        if config := derive_backward_rows(family, dtype, keys, queries, fused, fits):
            return config
    for layout in layouts:
        def sharing(rows: int, walked: int, consumers: int, narrow: bool, layout=layout) -> BackwardTiles:
            return BackwardTiles(walked, rows, stages, consumers, fused=True, family=layout.name,
                                 shared_keys=True, narrow=narrow)

        for rows in (None, *fewer_rows(layout)):
            if config := derive(layout, dtype, keys, queries, sharing, fits, overlapped=True,
                                rows=rows, walks=_query_walk(rows)):
                return config
    return None
