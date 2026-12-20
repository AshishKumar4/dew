"""Mosaic GPU attention tile derivation, staging budgets, and cached pricing work."""

import collections
import dataclasses
import functools
import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple

import jax
import jax.numpy as jnp
import tokamax
from jax._src.pallas import mpmd
from jax._src.state import types as state_types
from jax.core import ShapedArray

from dew import _cache
from dew._facts import Held
from dew._rime import facts as cost
from dew.nn.kernels import generation, launches, targets
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    axes,
    band,
    emission,
    kernel_names,
    mosaic,
    mosaic_sm80,
    refusals,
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
    alike_places,
    bundle_of,
    extents,
    few_rows,
    fewer_rows,
    query_rows,
    stagings,
    stated,
    walked_extents,
)
from dew.nn.kernels.templates.base import DERIVATIONS_HELD, derivation_contexts

if TYPE_CHECKING:
    from dew.nn.kernels.templates.attention_mosaic_launch import Named

WARPGROUP_WARPS = 4
"""The warps of a consumer role, a warpgroup's."""


def _pages_hold(page: int, tile: int, family: mosaic.Family) -> bool:
    """Whether key tiles of `tile` align with `page` (dividing a page, or gathering whole pages)."""
    return page % tile == 0 or (tile % page == 0 and family.gathers_rows)


def _keys(ba: tokamax.BoundArguments) -> int:
    """Key count from `key` or paged `table` slots."""
    page = _page(ba)
    return ba.arguments["key"].shape[1] if page is None else ba.arguments["table"].shape[1] * page


def _computed(ba: tokamax.BoundArguments):
    """Effective value compute dtype (`query.dtype` for quantized caches, else `value.dtype`)."""
    query, value = ba.arguments["query"], ba.arguments["value"]
    return query.dtype if ba.arguments.get("scales") is not None else value.dtype


def _page(ba: tokamax.BoundArguments) -> int | None:
    """Keys per page when `table` is present, else None."""
    return None if ba.arguments.get("table") is None else ba.arguments["key"].shape[2]


def _band_held(kinds: tuple[Kind, ...], config: Tiles | BackwardTiles) -> bool:
    """Whether `config`'s query/key tiles divide `band.BAND_GROUP` and `band.BAND_ALIGN` for `Kind.BAND`."""
    if Kind.BAND not in kinds:
        return True
    tiles = (config, config.dkv) if isinstance(config, BackwardTiles) else (config,)
    return all(band.BAND_GROUP % (tile.consumers * tile.block_q) == 0 and band.BAND_GROUP % tile.block_q == 0
               and band.BAND_ALIGN % tile.block_k == 0 for tile in tiles)


def _column_blocks_of(family: mosaic.Family, dtype, value_width: int) -> list[int | None]:
    """Candidate value column widths, widest first (`None` whole, then halved to swizzle/column unit)."""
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
    """Candidate with lowest `price` (priced before unpriced, list order breaks ties)."""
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
    """Canonical generation target at `target`'s SM/SMEM size without part-specific `l2_bytes_per_second`."""
    canonical = targets.TARGETS.get(target.generation)
    if canonical is None:
        return target
    measured = {kind: dataclasses.replace(part, l2_bytes_per_second=None)
                for kind, part in canonical.measured.items()}
    return canonical.replace(
        multiprocessors=target.multiprocessors,
        shared_limit=target.shared_limit,
        measured=measured,
    )


def _candidates[Config: (Tiles, BackwardTiles)](
    family: mosaic.Family, dtype, held: int, walked: int, tiles: Callable[[int, int, int, bool], Config],
    fits: Callable[[Config], bool], *, overlapped: bool, walks: Callable = extents, rows: int | None = None,
    least_walked: Callable[[int], int] = lambda rows: 1, least_held: Callable[..., int] = query_rows,
    priced: bool = False,
) -> list[Config]:
    """The first viable tier. Without pricing, stop as soon as a tile fits."""
    unit = least_held(family, dtype, held) if rows is None else rows
    stages_list = stagings(family)
    most = family.shared_consumers if overlapped else 1
    # Twice the unit a consumer where the program runs one: a family of one consumer, or a family whose
    # products read registers at its fallback to one (a fed mma.sync's two consumers that hold no tile, its
    # one then FlashAttention 2's 128 rows, as a family of one derives it).
    wide = (rows is None and overlapped and family.budgets_registers
            and (most == 1 or family.operands_in_registers))

    def padded(rows: int, consumers: int) -> int:
        return -(-held // (rows * consumers)) * rows * consumers

    def counts(rows: int) -> range:
        return range(max(1, min(most, -(-held // rows))), 0, -1)

    def first(groups: Iterable[tuple[int, Iterable[int]]]) -> list[Config]:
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
                # Price each walked extent at the first staging that fits.
                for extent in walked_sizes:
                    for narrow in stages_list:
                        config = tiles(grp_rows, extent, consumers, narrow)
                        if fits(config):
                            if not priced:
                                return [config]
                            picked.append(config)
                            break
        return picked

    # The unit at the counts above one first (FlashAttention 3's consumers); then one consumer's heights:
    # twice the unit where `wide` and the held rows take it, padding them by no more than an eighth beyond
    # the unit's, then the unit (priced together so smaller tiles can win when cheaper); then, for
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
        top_tiers = ((*single, (unit, above)),) if priced else (single, ((unit, above),))
    else:
        top_tiers = (((unit, above),), single)
    tiers = (*top_tiers, *(((r, counts(r)),) for r in fewer))
    return next(filter(bool, map(first, tiers)), [])


def _role_rows(family: mosaic.Family, dtype, held: int) -> int:
    """Backward least held tile: a role's rows in whole swizzled rows (`extents`)."""
    return extents(family, dtype, held)[-1]


def _fewer_hooked(score_mod, family: mosaic.Family) -> bool:
    """Whether a backward of `score_mod` permits `fewer_rows` on `family`: a tile whose smaller side holds
    fewer rows than its role's (`MosaicBackward.legal`). A role-placed walk holds its role's rows whole
    (`MosaicBackward._walked_legal`), its walked extent its products' columns, which no fewer-rows
    specialization reads, so the rule reads no placed walk (a B200's softcapped training backward took no
    tcgen05 walk, its walked keys 96 against its 128 rows, and ran on mma.sync)."""
    return score_mod is None or family.operands_in_registers


def _query_walk(rows: int | None) -> Callable[..., tuple[int, ...]]:
    """The query blocks a backward walks for a consumer of `rows` rows, largest first: `extents` for a full
    role (None), else `walked_extents` filtered to multiples of `rows` (`fewer_rows`)."""
    if rows is None:
        return extents
    return lambda family, dtype, extent: tuple(
        side for side in walked_extents(family, dtype, extent) if side % rows == 0)


def _columns_legal(ba: tokamax.BoundArguments, config: BackwardTiles, family: mosaic.Family, dtype) -> bool:
    """Whether `config`'s `shared_keys` or `columns` split aligns with `family`'s swizzle/column units."""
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


class ForwardLaunchWork(NamedTuple):
    """Typed emitted launch metrics for a priced Mosaic attention forward kernel (row 18914)."""

    work: emission.Work
    programs: int
    held: int | None
    warps: float
    live: tuple[int, ...]
    compiled_resident: int
    name: str
    named: "Named | None"


class BackwardLaunchWork(NamedTuple):
    """Typed emitted launch metrics for a priced Mosaic attention backward kernel (row 18914)."""

    is_dq: bool
    work: emission.Work
    programs: int
    held: int | None
    warps: float
    live: tuple[int, ...]
    compiled_resident: int
    name: str


_FORWARD_PRICE_WORK: collections.OrderedDict[Hashable, Held[tuple[ForwardLaunchWork, ...] | None]] = (
    collections.OrderedDict())

_FORWARD_SPLIT_EMITTED: collections.OrderedDict[
    Hashable, Held[tuple[tuple, ...] | Literal[False] | None]
] = collections.OrderedDict()
"""For full inference at two or more splits the program sees opaque q_tiles indices and
the same tile shapes. Only the grid, work per slice and output lengths change with the divisor.
"""


def _trace_priced(op, ba: tokamax.BoundArguments, operands: tuple, config, target: targets.GpuTarget,
                  residuals: Kept | None = None):
    """Count the primary forward or backward launches at the op's typed operands."""
    from dew.nn.kernels.templates import launch_names

    def call(*args):
        if residuals is None:
            return op._fwd(*args, interpret=False, config=config)[0]
        *_, dispatch = op._dispatched(*args, residuals=residuals, interpret=False, config=config,
                                     pricing=True)
        return dispatch()

    identity = refusals._identity(op, ba, target)
    call.__name__ = call.__qualname__ = (
        f"priced_{type(op).__name__}_l{refusals._digest(identity)}_c{refusals._digest(repr(config))}")
    with launch_names.launching(op, ba, config):
        return emission.launched_kernels(launches.priced_trace(call, *operands).jaxpr)


def _metrics(kernel, launched, target: targets.GpuTarget
             ) -> tuple[emission.Work, int, int | None, float, tuple[int, ...], int, str]:
    name = kernel_names.kernel_of(kernel.params.get("name") or "")[0]
    compiled_resident = emission.resident_at(kernel, emission.resident_of(kernel), target)
    return (launched.work, emission.launch_programs(kernel), emission.held_of(kernel, target),
            launched.warps, launched.live, compiled_resident, name)


def _named(kernel):
    """The forward launch a traced kernel is (`attention_mosaic_launch.Named`, read off its name), or None for
    a kernel no forward launch names."""
    from dew.nn.kernels.templates.attention_mosaic_launch import Named

    name = (kernel.params["meshes"][0].kernel_name if kernel.primitive is mpmd.mpmd_map_p
            else kernel.params.get("name"))
    return Named.read(kernel_names.kernel_of(name)[0]) if isinstance(name, str) else None


def _trace_forward_direct(hookless, ba: tokamax.BoundArguments, operands: tuple, residuals: Kept,
                          config: Tiles, target: targets.GpuTarget) -> tuple[ForwardLaunchWork, ...] | None:
    with generation.assumed(target):
        found = _trace_priced(hookless, ba, operands, config, target, residuals)
        return (tuple(ForwardLaunchWork(*_metrics(kernel, launch, target), _named(kernel))
                      for kernel, launch in found) if found else None)


def _split_forward_templates(base_op, ba: tokamax.BoundArguments, operands: tuple, residuals: Kept,
                             config: Tiles, target: targets.GpuTarget
                             ) -> tuple[tuple, ...] | Literal[False] | None:
    """Trace `base_op` (at `splits=2`) once and extract each `mpmd_map_p` kernel's split-invariant
    `Emitted` template; returns `False` if any emitted kernel is not split-repriceable."""
    q_in = ba.arguments["query"]
    raw_keys = _keys(ba)
    if q_in.shape[1] <= 0 or raw_keys <= 0 or q_in.shape[0] % base_op.parts:
        return False
    with generation.assumed(target):
        if not (found := _trace_priced(base_op, ba, operands, config, target, residuals)):
            return None
        family = bundle_of(config, q_in.dtype, target=target)
        batch, heads = q_in.shape[0] // base_op.parts, q_in.shape[2]
        keys_count = axes.whole(raw_keys, config.block_k)
        spec = algebra.Forward("full", raw_keys, ids=False, scale=1.0)
        templates = []
        for kernel, traced_launched in found:
            if kernel.primitive is not mpmd.mpmd_map_p:
                return False
            (mesh,) = kernel.params["meshes"]
            if "q_tiles" not in mesh.grid_names or kernel.params.get("input_output_aliases"):
                return False
            q_tiles = mesh.grid[mesh.grid_names.index("q_tiles")]
            base_programs = math.prod(mesh.grid)
            if q_tiles % 2 or base_programs % 2:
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
            turns = family.takes_pingpong and config.turns is not False
            stated_2 = stated(spec, batch, heads, tile_walk=tile_walk,
                              alike=alike_places(family, config.consumers, turning=turns),
                              on_role=family.places_on_role)
            if stated_2 is None:
                return False
            counted = emission.emitted_of(kernel, stated_2)
            if emission.launched_from(counted, stated_2, base_programs, buffers,
                                      mosaic=True) != traced_launched:
                return False
            templates.append((counted, base_programs, math.prod(mesh.cluster), buffers, output_avals,
                              emission.held_of(kernel, target),
                              emission.resident_at(kernel, emission.resident_of(kernel), target),
                              kernel_names.kernel_of(kernel.params.get("name") or "")[0],
                              spec, batch, heads, tile_walk, family.places_on_role, _named(kernel)))
        return tuple(templates)


def forward_price_work(
    hookless,
    ba: tokamax.BoundArguments,
    operands: tuple,
    residuals: Kept,
    config: Tiles,
    target: targets.GpuTarget,
) -> tuple[ForwardLaunchWork, ...] | None:
    """Trace `hookless`'s forward launch at `config` and return `(work, programs, held, warps, named)` per
    emitted kernel (`named`, the launch it is: `attention_mosaic_launch.Named`), cached across calls sharing
    the same hookless launch, typed operand signature, residuals, config, target and derivation contexts
    (`_cache.holding`). For full-form split inference launches (`splits >= 2`),
    reuses one `splits=2` `Emitted` template via `emission.launched_from` so sweeping split counts traces
    and emits the kernel body once."""
    from dew.nn.kernels.options import abstract_signature

    # A role-placed training walk finds its peaks at its relaunch's tiles (`peaks_tiles`), a launch its main
    # one's trace takes: its relaunch kept, every other walk's dropped from the key prices share.
    placed = residuals is Kept.SPLIT and bundle_of(config, operands[0].dtype, target=target).places_on_role
    config = dataclasses.replace(config, mode=None) if placed else config.scheduled()
    sig = abstract_signature(operands)
    contexts = derivation_contexts()
    work_key = (hookless, sig, residuals, config, target, contexts)

    def compute() -> tuple[ForwardLaunchWork, ...] | None:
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
                for (counted, base_programs, cluster_size, buffers, output_avals, held, compiled_resident,
                     kernel_name, spec, batch, heads, tile_walk, on_role, named) in templates:
                    stated_s = stated(spec, batch, heads, tile_walk=tile_walk._replace(splits=splits),
                                      on_role=on_role)
                    if stated_s is None:
                        return _trace_forward_direct(hookless, ba, operands, residuals, config, target)
                    programs_s = (base_programs // 2) * splits
                    buffers_s = {
                        at: (buf, ShapedArray((math.prod(out.shape) // 2 * splits,), out.dtype)
                             if (out := output_avals.get(at)) is not None else aval)
                        for at, (buf, aval) in buffers.items()}
                    launched = emission.launched_from(counted, stated_s, programs_s, buffers_s, mosaic=True)
                    priced_launches.append(ForwardLaunchWork(
                        launched.work, programs_s * cluster_size, held, launched.warps,
                        launched.live, compiled_resident, kernel_name, named))
                return tuple(priced_launches)
        return _trace_forward_direct(hookless, ba, operands, residuals, config, target)

    return _cache.holding(_FORWARD_PRICE_WORK, work_key, compute, DERIVATIONS_HELD)


_BACKWARD_PRICE_WORK: collections.OrderedDict[
    Hashable, Held[tuple[BackwardLaunchWork, ...] | None]
] = collections.OrderedDict()


def backward_price_work(
    hookless,
    ba: tokamax.BoundArguments,
    operands: tuple,
    config: BackwardTiles,
    target: targets.GpuTarget,
    dq_prefix: str,
) -> tuple[BackwardLaunchWork, ...] | None:
    """Trace `hookless`'s backward launch at `config` and return typed `BackwardLaunchWork` per emitted
    kernel, cached across calls sharing the same hookless launch, typed operand signature
    (`options.abstract_signature`), config, target and derivation contexts (`_cache.holding`)."""
    from dew.nn.kernels.options import abstract_signature

    work_key = (hookless, abstract_signature(operands), config, target, derivation_contexts())

    def trace_work() -> tuple[BackwardLaunchWork, ...] | None:
        if not (found := _trace_priced(hookless, ba, operands, config, target)):
            return None
        return tuple(BackwardLaunchWork(
            kernel_names.kernel_of(kernel.params.get("name") or "")[0].startswith(dq_prefix),
            *_metrics(kernel, launch, target)) for kernel, launch in found)

    return _cache.holding(_BACKWARD_PRICE_WORK, work_key, trace_work, DERIVATIONS_HELD)


def scaled_calibrated_seconds(
    target: targets.GpuTarget, family: str, sched_seconds: float,
    metrics: Sequence[ForwardLaunchWork | BackwardLaunchWork],
) -> float:
    """Scale scheduling-aware `sched_seconds` by the canonical `emission.quote_emitted` Layer 2 calibration
    ratio only when Layer 2 calibration is active for `(target, family)` (rows 18913, 18914)."""
    if not cost.calibration_active(target, family):
        return sched_seconds
    emitted = tuple(
        cost.EmittedLaunch(m.name, m.work, m.programs, m.compiled_resident, m.warps, m.live)
        for m in metrics
    )
    native = cost.quote_emitted(emitted, target)
    if native.seconds <= 0.0:
        return sched_seconds
    cal = native.calibrated(target, family)
    return sched_seconds if cal == native.seconds else sched_seconds * (cal / native.seconds)


def derive_backward_rows(family: mosaic.Family, dtype, keys: int, queries: int,
                         make: Callable[[int, int, int, bool], BackwardTiles],
                         fits: Callable[[BackwardTiles], bool], *,
                         overlapped: bool = False) -> BackwardTiles | None:
    """Derive a backward tile config on `family`, trying the role's rows then each `fewer_rows` step."""
    for rows in (None, *fewer_rows(family)):
        if found := _candidates(family, dtype, keys, queries, make, fits, overlapped=overlapped,
                                rows=rows, walks=_query_walk(rows), least_held=_role_rows):
            return found[0]
    return None


def shared_candidates(family: mosaic.Family, dtype, keys: int, queries: int, stages: int,
                      fits: Callable[[BackwardTiles], bool]) -> list[BackwardTiles]:
    """Shared-keys fused backward candidates on `CpAsync` at `stages` (plus a wider 1-stage option)."""
    if not (isinstance(family, mosaic_sm80.CpAsync) and family.shared_consumers > family.consumers):
        return []

    def at(depth: int) -> BackwardTiles | None:
        return derive_backward_rows(
            family, dtype, keys, queries,
            lambda rows, walked, _, narrow: BackwardTiles(walked, rows, depth, family.shared_consumers,
                                                          fused=True, family=family.name, shared_keys=True,
                                                          narrow=narrow), fits)

    found = [c for c in (at(stages),) if c is not None]
    if stages == 2 and (wider := at(1)) is not None and (
            not found or wider.block_q * wider.block_k > found[0].block_q * found[0].block_k):
        found.append(wider)
    return found


def keys_first_launch(family: mosaic.Family, dtype, keys: int, queries: int, dkv: dict, *, stages: int,
                      fits: Callable[[BackwardTiles], bool]) -> BackwardTiles | None:
    """The fused backward keys first at `stages`: its dK/dV walk on the fed layout `dkv` names (its consumers
    splitting a slot's queries, each its tile's Pᵀ and dSᵀ in registers the left operands of dV's and dK's
    products, `attention_mosaic_dkv._dkv_step`), dQ added from its staged dSᵀ; its logits staged where its
    queries' stream does not fit beside it. None where `dkv` names no fed layout or no tile fits."""
    for staged in (False, True) if dkv else ():
        if config := derive_backward_rows(
                family, dtype, keys, queries,
                lambda rows, walked, consumers, narrow, staged=staged: BackwardTiles(
                    walked, rows, stages, consumers, fused=True, family=family.name, narrow=narrow, **dkv,
                    staged_logits=staged), fits):
            return config
    return None


def producer_raised(family: mosaic.Family, target: targets.GpuTarget) -> bool:
    """Whether `family` runs a lowered producer warpgroup donating registers to consumers on `target`."""
    warpgroups = family.roles(family.consumers).roles
    if not any(role.weight == 0 and not role.warp for role in warpgroups):
        return False
    held = sum(role.count for role in warpgroups if not role.warp)
    with generation.as_target(target):
        return family.registers(family.consumers) > resources.entry_registers(held)


def one_launch(family: mosaic.Family, dtype, keys: int, queries: int, fed: Sequence[mosaic.Family],
               dkv: dict, *, stages: int, raised: bool,
               fits: Callable[[BackwardTiles], bool]) -> BackwardTiles | None:
    """Derive a single-launch fused backward config at `stages` across fed, paired, keys-first, and shared."""
    producer = [family] if fed and raised else []
    layouts = (*producer, *(layout for layout in fed if layout not in producer))
    for layout in layouts:
        if config := derive_backward_rows(
                layout, dtype, keys, queries,
                lambda rows, walked, consumers, narrow, layout=layout: BackwardTiles(
                    walked, rows, stages, consumers, fused=True, family=layout.name, narrow=narrow),
                lambda config: config.consumers > 1 and fits(config), overlapped=True):
            return config
    if (dq_summed(family, family.shared_consumers) and family.shared_consumers > family.consumers
            and (config := derive_backward_rows(
                family, dtype, keys, queries,
                lambda rows, walked, _, narrow: BackwardTiles(
                    walked, rows, stages, family.shared_consumers, fused=True, family=family.name,
                    narrow=narrow), fits))):
        return config
    if config := keys_first_launch(family, dtype, keys, queries, dkv, stages=stages, fits=fits):
        return config
    if config := derive_backward_rows(
            family, dtype, keys, queries,
            lambda rows, walked, consumers, narrow: BackwardTiles(
                walked, rows, stages, consumers, fused=True, family=family.name, narrow=narrow), fits):
        return config
    for layout in layouts:
        if config := derive_backward_rows(
                layout, dtype, keys, queries,
                lambda rows, walked, consumers, narrow, layout=layout: BackwardTiles(
                    walked, rows, stages, consumers, fused=True, family=layout.name, shared_keys=True,
                    narrow=narrow), fits, overlapped=True):
            return config
    return None
