"""Attention decode via the Mosaic forward template over a split work list (kernel-templates.md §§5-6):
GQA query packing (`packed`), cost-ranked split planning (`plan`), and deterministic split merging."""

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Literal, NamedTuple, overload

import jax
import jax.numpy as jnp

from dew._rime import facts as cost
from dew._rime.facts import Work
from dew.algebra import means
from dew.nn import programs
from dew.nn.decode_geometry import grouped_rows, ungrouped_rows
from dew.nn.kernels import generation, launches, targets, tuning
from dew.nn.kernels.templates import attention_algebra as algebra, attention_mosaic, axes, emission, merged
from dew.nn.kernels.templates.attention import (
    Hooks,
    Initial,
    Kept,
    KeySpans,
    Kind,
    prologues_taken,
    spans as key_spans,
)
from dew.nn.kernels.templates.attention_mosaic_forward import NATURAL_NAME, folded_form
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side


def packable(hooks: Hooks | None) -> bool:
    """Whether `hooks` can run on GQA-packed rows: score sides of the queries (`packed_side`), which each
    packed row holds its own of, no dropout and an admissible output hook."""
    if hooks is None:
        return True
    if hooks.drop is not None or any("queries" not in side.axes for side in hooks.score.sides):
        return False
    return merged.output_hook_refusal(hooks.output) is None


def _head_rows(x: jax.Array, kv_heads: int) -> jax.Array:
    """What each query head's positions hold, `[B, H, T, ...]`, at the packed rows `grouped_rows` gives them,
    `[B, KV, T*G, ...]`."""
    batch, heads, positions, *rest = x.shape
    group = heads // kv_heads
    return jnp.swapaxes(x.reshape(batch, kv_heads, group, positions, *rest), 2, 3).reshape(
        batch, kv_heads, positions * group, *rest)


def packed_side(side: Side, heads: int, kv_heads: int) -> Side:
    """A score side of the call's queries (`Kind.QUERY`, `TILE` or `BAND`, `[B, H, T, ...]`) at its packed
    rows, one every head shares (`H` 1) at each head's row."""
    if side.value.shape[1] > 1:
        return Side(_head_rows(side.value, kv_heads), side.axes)
    return Side(jnp.repeat(side.value, heads // kv_heads, axis=2), side.axes)


def serves(query: jax.Array, key: jax.Array, hooks: Hooks | None, *, natural: bool,
           target: targets.GpuTarget) -> bool:
    """Whether inference routes through the packed decode work list on `target`."""
    heads, kv_heads = query.shape[2], key.shape[2]
    if natural or heads % kv_heads or not packable(hooks):
        return False
    batch, positions, _, width = query.shape
    rows = jax.ShapeDtypeStruct((batch, positions * (heads // kv_heads), kv_heads, width), query.dtype)
    return attention_mosaic.streams(rows, target)


def unpacked_places(score_mod: Callable, group: int, scores, q_pos, k_pos, *params):
    """Apply `score_mod` to packed rows at their unpacked query positions (`q_pos // group`)."""
    return score_mod(scores, q_pos // group, k_pos, *params)


def packed(query: jax.Array, spans: KeySpans, kv_heads: int, initial: Initial | None = None
           ) -> tuple[jax.Array, KeySpans, Initial | None]:
    """Pack `[B, T, H, D]` query heads onto `[B, T*G, KV, D]` rows with matching `spans` and `initial`."""
    group = query.shape[2] // kv_heads
    rows = grouped_rows(query, kv_heads)
    if spans.form != "full" and spans.query_ids is None and spans.start.ndim == 2:
        spans = KeySpans(spans.start, spans.end, None, spans.key_ids, spans.keys, "spans",
                         spans.per_span * group, spans.excluded, lengths=spans.lengths)
    else:
        start, end = (jnp.repeat(x, group, axis=1) for x in (spans.start, spans.end))
        form = "full" if spans.form == "full" else "spans"
        query_ids = None if spans.form == "full" or spans.query_ids is None else jnp.repeat(
            spans.query_ids, group, axis=1)
        spans = KeySpans(start, end, query_ids, spans.key_ids, spans.keys, form, excluded=spans.excluded)
    if initial is not None:
        initial = jax.tree.map(functools.partial(_head_rows, kv_heads=kv_heads), initial)
    return rows, spans, initial


@dataclasses.dataclass(frozen=True)
class Finish:
    """Explicit finish action owned by `Plan` and shared by admission and execution: direct ungrouped output
    (`direct`), single-slice unfinished algebra merge (`algebra_state`, never launching `MergedPadded`),
    native/padded unfinished merge (`merged_state`), or finished merge with optional output hook
    (`merged_finished`)."""

    kind: Literal["direct", "algebra_state", "merged_state", "merged_finished"]
    spec: algebra.Forward | None = None


@dataclasses.dataclass(frozen=True)
class Plan:
    """The certified walk and its single explicit `finish` action shared between admission and execution."""

    config: attention_mosaic.Tiles
    slices: int
    decides: bool
    finish: Finish

    @property
    def partial(self) -> bool:
        """Whether the walk keeps its unfinished state (`Kept.OUTPUT`) for its finish to merge: every finish
        but the direct output's."""
        return self.finish.kind != "direct"


class _ExhaustedMerge:
    """Sentinel returned by `_priced_slices` when every candidate walk+merge had its native merge refused."""


_EXHAUSTED_MERGE = _ExhaustedMerge()


class Walk(NamedTuple):
    """Forward walk scaling mode (`scaled`, `bounded`)."""

    scaled: bool = False
    bounded: bool = False


WALKS: Mapping[str, Walk] = MappingProxyType({"plain": Walk(), "scaled": Walk(scaled=True),
                                              "bounded": Walk(bounded=True)})


def launched(query: jnp.dtype, value: jnp.dtype, *, coded: bool, accurate: bool | None = None
             ) -> tuple[str, ...]:
    """Walk modes for a query and values of dtypes `query` and `value`, `coded` where the values are a
    quantized cache's codes, read out in the query's: `('scaled', 'bounded')` where a step rescues its sums
    past fp32's range (`attention_mosaic.rescues`: the accurate form's, `accurate` the call's where it states
    one, and fp32's) and its values have the headroom to need it, else `('plain',)`: a fast form's 16-bit
    step walks once, deciding no scaling in-kernel, FlashAttention's way, as its forward does."""
    if attention_mosaic.rescues(query, accurate) and algebra.headroom(query if coded else value):
        return ("scaled", "bounded")
    return ("plain",)


def _split_deciding_feasible(op: attention_mosaic.MosaicForward, ba, config: attention_mosaic.Tiles,
                             bound: Callable, counts: list[int], dtype,
                             target: targets.GpuTarget) -> bool:
    """Whether a split launch on `target` can decide scaling in-kernel (`plan(..., require_decides=True)`)."""
    if not attention_mosaic.bundle_of(config, dtype, target=target).budgets_registers:
        return False
    if op.deciding(ba, config, target=target):
        return True
    if not counts:
        return False
    probe_op, probe_ba = bound(splits=counts[0])
    probe_derived = probe_op.derived(probe_ba, target)
    return probe_derived is not None and any(
        probe_op.deciding(probe_ba, tile, target=target)
        for tile in probe_op.streamings(probe_ba, probe_derived, target))


def _admitted_plan(
    query: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None,
    cfg: attention_mosaic.Tiles, run_op: attention_mosaic.MosaicForward, run_ba, slices: int, *,
    scale: float | None, target: targets.GpuTarget, finished: tuple[Hook, int] | None,
) -> Plan | None:
    """Build `Plan` with its explicit `Finish` action, probing `MergedPadded` only when that action actually
    launches a native merge (never rejecting single-slice unfinished `algebra.merged_state`)."""
    partial = run_ba.arguments["residuals"] is Kept.OUTPUT
    if not partial:
        return Plan(cfg, slices, run_op.deciding(run_ba, cfg, target=target), Finish("direct"))
    spec = merge_spec(query, spans, hooks, scale=scale)
    if slices == 1 and finished is None:
        return Plan(cfg, slices, run_op.deciding(run_ba, cfg, target=target), Finish("algebra_state", spec))
    launch = merge_launch_for(query, value, spans, hooks, cfg, slices,
                              staged=run_ba.arguments["query"].dtype, scale=scale, target=target,
                              finished=finished, spec=spec)
    if launch.native and merged.priced_launch(launch, target, calibrated=False) is None:
        return None
    kind: Literal["merged_finished", "merged_state"] = (
        "merged_finished" if finished is not None else "merged_state")
    return Plan(cfg, slices, run_op.deciding(run_ba, cfg, target=target), Finish(kind, spec))


def _unpriced_split_plan(
    *, bound: Callable, chosen_by_caller: bool, streamed: Callable, planned: Callable,
    single: Callable, target: targets.GpuTarget, processors: int, programs: int,
    longest: int, counts: list[int],
) -> Plan | None:
    """Unpriced decode fallback: size preferred slices by `MosaicForward.streamed`, trying alternate legal
    split counts when a specific split's merge is refused before falling back to `single()`."""
    sizing_op, sizing_ba = bound(splits=1)
    sizing = None if chosen_by_caller else sizing_op.remaining(sizing_ba)
    found = (streamed() if sizing is None
             else (sizing_op.streaming(sizing_ba, sizing, target), sizing_op, sizing_ba))
    slices = 1 if found is None else max(1, min(
        processors * found[1].streamed(found[2], found[0], target) // programs, longest))
    if slices > 1:
        order = [slices, *(c for c in sorted(counts, key=lambda c: (abs(c - slices), -c))
                           if c != slices)]
        for count in order:
            candidate = streamed(splits=count)
            if candidate is not None and (done := planned(*candidate, count)) is not None:
                return done
    return single()


def plan(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None, *,
         scale: float | None, target: targets.GpuTarget, table: jax.Array | None = None,
         sources: jax.Array | None = None, scales: tuple[jax.Array, jax.Array] | None = None,
         walk: str = "plain", in_key: bool = False, defer_output: bool = False,
         finished: tuple[Hook, int] | None = None, require_decides: bool = False,
         accurate: bool | None = None) -> Plan | None:
    """Derive a certified plan for a packed decode walk on `target`, or None; `accurate` the call's form
    where it states one (`launched`)."""
    with generation.as_target(target):
        bind = functools.partial(_stream_op, query, key, value, scale=scale, table=table, sources=sources,
                                 scales=scales, chosen=WALKS[walk], in_key=in_key, accurate=accurate)
        op, ba = bind(spans, hooks, partial=defer_output)
        # A walk its launch refuses (operands of mixed dtypes, a family loading no fp32 parts) plans nothing,
        # its caller admitting the step another way (`attention_route._planned`, the paged selector).
        if op._family(ba, target) is None:
            return None
        # A config its caller chooses (a pin or opted-in tuning picks) is retiled, never priced over.
        chosen = op.chosen(ba)
        chosen_by_caller = chosen is not None
        # Certify the one-slice config only where the plan takes it (`single`), avoiding compiling an unused
        # launch when the step splits.
        derived = None if chosen_by_caller else op.remaining(ba)
        config = (_certified_stream(op, ba, target, chosen) if derived is None
                  else op.streaming(ba, derived, target))
        if config is None:
            return None

        def planned(cfg, run_op, run_ba, slices: int) -> Plan | None:
            return _admitted_plan(query, value, spans, hooks, cfg, run_op, run_ba, slices,
                                  scale=scale, target=target, finished=finished)

        def single() -> Plan | None:
            if require_decides and not chosen_by_caller and not op.deciding(ba, config, target=target):
                return None
            certified = config if derived is None else _certified_stream(op, ba, target)
            return None if certified is None else planned(certified, op, ba, 1)

        processors = target.multiprocessors or 1
        programs = launch_programs(query, config)
        if programs >= processors:
            return single()

        bound = functools.partial(bind, spans, hooks, partial=True)

        def streamed(splits: int = 1):
            run_op, run_ba = bound(splits=splits)
            if require_decides and not chosen_by_caller:
                rem = run_op.remaining(run_ba)
                if rem is not None and not run_op.deciding(
                        run_ba, run_op.streaming(run_ba, rem, target), target=target):
                    return None
            cfg = _certified_stream(run_op, run_ba, target)
            return None if cfg is None else (cfg, run_op, run_ba)

        # A priced plan's slices walk a key tile each at least, its price weighing a slice's exposed ring
        # fill against the programs it adds (`_priced_slices`); the unpriced fallback's walk twice its ring's
        # stages of key tiles each, so their prologue loads stay hidden. Either at the programs a
        # multiprocessor holds of the launch at most (`resident`), so slices queue no extra waves.
        resident = op.resident(ba, config, target)
        tiles = math.ceil(spans.keys / config.block_k)
        longest = tiles // (2 * min(config.stages, 2))
        # At least the slices whose programs fill the multiprocessors once (`fill`), whatever one program's
        # tile holds of them (a B200's B8 K32768 width-128 step's 210 KB ring holds one: its 2 slices' 128
        # programs of 148 ran 336 us against cuDNN's 153); a sliced walk's own tile prices its waves.
        fill = -(-processors // programs)
        most = min(longest if chosen_by_caller else tiles, max(2, resident * processors // programs, fill))
        # Powers of two, the counts filling each of a multiprocessor's resident programs in turn, and `fill`.
        counts = sorted({count for count in (
            *(1 << power for power in range(1, most.bit_length())),
            *(held * processors // programs for held in range(1, resident + 1)), fill)
            if 2 <= count <= most})
        if require_decides and not chosen_by_caller and not _split_deciding_feasible(
                op, ba, config, bound, counts, query.dtype, target):
            return None
        # A memory-bound walk of fewer programs than multiprocessors leaves the others' loads idle, which a
        # walk's price does not state (a B200's B8 K32768 width-128 step priced 2 slices, 128 programs of
        # 148, at 166 us and ran 336): the counts that fill them priced alone, where any do.
        filling = [count for count in counts if count * programs >= processors]
        priced = None
        if not chosen_by_caller:
            every = priced_spans(query, spans)
            single_call = (op, ba) if every is spans else bind(every, hooks, partial=defer_output)
            proxy = None if every is spans else functools.partial(bind, every, hooks, partial=True)
            priced = _priced_slices(
                query, value, every, hooks, config, filling or counts, scale=scale, target=target,
                bound=bound, proxy=proxy,
                single_launch=single_call, finished=finished, alone=not filling)
        if priced is _EXHAUSTED_MERGE:
            return single()
        if isinstance(priced, tuple):
            slices, tile = priced
            if slices == 1:
                return single()
            # Complete and certify the priced tile unless the live split already has a pin or stored pick.
            sliced_op, sliced_ba = bound(splits=slices)
            if sliced_op.chosen(sliced_ba) is None:
                launched = sliced_op._launchable(sliced_ba, tile, target)
                if launched is not None:
                    if require_decides and not sliced_op.deciding(sliced_ba, launched, target=target):
                        return None
                    certified = sliced_op._certified(sliced_ba, launched)
                    if (isinstance(certified, attention_mosaic.Tiles)
                            and sliced_op.takes(sliced_ba, certified, target)
                            and sliced_op.pinnable(sliced_ba, certified)
                            and (done := planned(certified, sliced_op, sliced_ba, slices)) is not None):
                        return done
        else:
            return _unpriced_split_plan(
                bound=bound, chosen_by_caller=chosen_by_caller, streamed=streamed, planned=planned,
                single=single, target=target, processors=processors, programs=programs,
                longest=longest, counts=counts)
        found = None if slices == 1 else streamed(splits=slices)
        if found is not None and (done := planned(*found, slices)) is not None:
            return done
        return single()


def _priced_slices(query, value, spans: KeySpans, hooks: Hooks | None, single: attention_mosaic.Tiles,
                   counts: list[int], *, scale: float | None, target: targets.GpuTarget,
                   bound: Callable, proxy: Callable | None, single_launch: tuple,
                   finished: tuple[Hook, int] | None, alone: bool = True
                   ) -> tuple[int, attention_mosaic.Tiles] | _ExhaustedMerge | None:
    """Rank `counts` slices with their streaming key tiles by walk and merge cost, and one slice where
    `alone`. Returns `None` only when walk pricing is unavailable for `target`, and `_EXHAUSTED_MERGE` when
    every candidate walk had its native merge refused (row 19119)."""
    merge_cache: dict[tuple, float | None] = {}
    merge_calibrated = cost.calibration_active(target, "attention")

    def merge_seconds(tile: attention_mosaic.Tiles, slices: int, staged) -> float | None:
        launch = merge_launch_for(query, value, spans, hooks, tile, slices, staged=staged, scale=scale,
                                  target=target, finished=finished)
        if not launch.native:
            return 0.0
        key_m = (launch.padded.shape, launch.stacked.shape)
        if key_m not in merge_cache:
            merge_cache[key_m] = merged.priced_launch(launch, target, calibrated=merge_calibrated)
        return merge_cache[key_m]

    # The single tile priced, where the plan may take it (`alone`), as its one-slice launch runs
    # (`single_launch`: its hooks, its initial state among them, and the dtype it writes, `plan`'s), only
    # where it launches at these spans too. Every launch's warps' issue hidden where the target states its
    # interval, priced without it elsewhere: an sm100 states none,
    # and its plan fell back to sizing slices unpriced (a B8 K32768 width-128 step 2, its 128 programs short
    # of 148 multiprocessors).
    multiprocessor = target.architecture.multiprocessor
    issued = multiprocessor is not None and multiprocessor.issue_interval is not None
    prices: dict[tuple[int, attention_mosaic.Tiles], float] = {}
    merge_refused = False

    def price_single() -> bool:
        nonlocal merge_refused
        op, ba = single_launch
        one = (None if op._launchable(ba, single, target) is None
               else op.price_config(ba, single, target, issued=issued))
        if one is None:
            return False
        # A deferred one-slice finish uses the same merge as a split walk; exhausted native merges are
        # unavailable and must never be ranked at 0.0 s (row 19119).
        if finished is not None and ba.arguments["residuals"] is Kept.OUTPUT:
            merge_cost = merge_seconds(single, 1, ba.arguments["query"].dtype)
            if merge_cost is None:
                merge_refused = True
                return True
            one += merge_cost
        prices[1, single] = one
        return True

    if alone and not price_single():
        return None
    for count in counts:
        sliced_op, sliced_ba = bound(splits=count)
        # Resolve candidates on the call as launched. The full-key proxy
        # estimates its work but has different span operands and a different key.
        if (chosen := sliced_op.chosen(sliced_ba)) is not None:
            candidates = (sliced_op.streaming(sliced_ba, chosen, target),)
        else:
            derived = sliced_op.derived(sliced_ba, target)
            if derived is None:
                continue
            candidates = sliced_op.streamings(sliced_ba, derived, target)
        staged = sliced_ba.arguments["query"].dtype
        priced_op, priced_ba = (sliced_op, sliced_ba) if proxy is None else proxy(splits=count)
        for tile in candidates:
            walk = priced_op.price_config(priced_ba, tile, target, issued=issued)
            if walk is None:
                return None
            merge_cost = merge_seconds(tile, count, staged)
            if merge_cost is None:
                merge_refused = True
                continue
            prices[count, tile] = walk + merge_cost
    if prices:
        return least_plan(prices)
    if merge_refused:
        if not alone and price_single() and prices:
            return least_plan(prices)
        return _EXHAUSTED_MERGE
    return None


def least_plan(prices: Mapping[tuple[int, attention_mosaic.Tiles], float]
               ) -> tuple[int, attention_mosaic.Tiles]:
    """Cheapest `(slices, tile)`, breaking ties by fewer slices then larger `block_k`."""
    return min(prices, key=lambda plan: (prices[plan], plan[0], -plan[1].block_k))


def launch_programs(rows: jax.Array, config: attention_mosaic.Tiles) -> int:
    """Program count per slice for packed `rows` `[B, T, Hk, D]` at `config`."""
    padded = axes.whole(max(rows.shape[1], 1), config.query_multiple)
    return rows.shape[0] * rows.shape[2] * (padded // (config.consumers * config.block_q))


def priced_spans(query, spans: KeySpans) -> KeySpans:
    """Full-key pricing proxy for data-dependent spans, preserving `excluded`."""
    if spans.form == "full":
        return spans
    return dataclasses.replace(key_spans(query.shape[1], spans.keys, query.shape[0]), excluded=spans.excluded)


def merge_spec(query, spans: KeySpans, hooks: Hooks | None, *, scale: float | None) -> algebra.Forward:
    """Finished stateless walk spec shared by merge planning and launch."""
    spec, _ = folded_form(spans.form, spans.keys, ids=spans.query_ids is not None, dtype=query.dtype,
                          width=query.shape[3], scale=scale, natural=False,
                          score_mod=None if hooks is None else hooks.score.fn, subtracted=True,
                          initial=False, excluded=spans.excluded)
    return algebra.finished_form(spec)


def merge_launch_for(query, value, spans: KeySpans, hooks: Hooks | None, config: attention_mosaic.Tiles,
                     slices: int, *, staged, scale: float | None, target: targets.GpuTarget,
                     finished: tuple[Hook, int] | None,
                     spec: algebra.Forward | None = None) -> merged.MergeLaunch:
    """Price the merge at the same padded extents and output hook as its walk."""
    spec = merge_spec(query, spans, hooks, scale=scale) if spec is None else spec
    batch, queries, heads = query.shape[:3]
    if slices == 1:
        rows, width = queries, value.shape[-1]
        value_rows = rows
    else:
        # As the launch pads its call (`padded_call`: its queries at its consumers' tiles) and its columns
        # (`attention_mosaic._width`: `head_width`'s, then its family's column unit at the dtype it stages,
        # `_columns`; an fp32 step's bf16 parts pad 32 columns to 64).
        rows = axes.whole(max(queries, 1), config.query_multiple)
        family = attention_mosaic.bundle_of(config, staged, target=target)
        value_rows = config.split_value_rows(family, spec, queries) or rows
        width = attention_mosaic._width(value.shape[-1], family, staged)
    padded = jax.ShapeDtypeStruct((batch, slices, value_rows, heads, width), jnp.float32)
    stacked = jax.ShapeDtypeStruct((batch, 2, heads, slices, rows), jnp.float32)
    output, out_heads = (NO_HOOK, None) if finished is None else finished
    return merged.merge_launch(spec, padded, stacked, queries=queries, width=value.shape[-1],
                               initial=None if hooks is None else hooks.initial,
                               out_dtype=None if finished is None else query.dtype, out_heads=out_heads,
                               output=output)


def _stream_op(query, key, value, spans: KeySpans, hooks: Hooks | None, *, scale: float | None, table,
               sources, partial: bool, scales=None, splits: int = 1, chosen: Walk = WALKS["plain"],
               in_key: bool = False, interpret: bool = False, accurate: bool | None = None) -> tuple:
    """Bind exactly the walk priced, certified and launched by packed decode."""
    if partial:
        spans = dataclasses.replace(spans, excluded=True)
        if hooks is not None:
            hooks = dataclasses.replace(hooks, initial=None, output=NO_HOOK)
    return attention_mosaic.bind_forward(
        query, key, value, spans, hooks, scale=scale, natural=False, table=table, sources=sources,
        residuals=Kept.OUTPUT if partial else Kept.NONE, out_dtype=jnp.float32 if partial else None,
        masked=hooks is None or hooks.output.fn is None, splits=splits, subtracted=True, scales=scales,
        scaled=chosen.scaled, bounded=chosen.bounded, in_key=in_key, interpret=interpret, accurate=accurate)


def _certified_stream(op: attention_mosaic.MosaicForward, ba, target: targets.GpuTarget, config=None
                      ) -> attention_mosaic.Tiles | None:
    """Certify `op.streaming(ba, config, target)` starting from `op.taken(ba)`, or return None."""
    if config is None:
        config = op.taken(ba)
    if not isinstance(config, attention_mosaic.Tiles):
        return None
    first = op.streaming(ba, config, target)
    if first == config:
        return config
    found = op._certified(ba, first, offered=lambda: op.streaming(ba, config, target), decided=config)
    return found if isinstance(found, attention_mosaic.Tiles) else None


def planned(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
            scale: float | None = None, table: jax.Array | None = None, sources: jax.Array | None = None,
            scales: tuple[jax.Array, jax.Array] | None = None, in_key: bool = False, finished: bool = True,
            accurate: bool | None = None) -> tuple[Mapping[str, Plan] | None, jax.Array, KeySpans, Hooks]:
    """Pack query/spans/hooks and plan every launched walk; shared by `attend` and cache selection."""
    kv_heads = key.shape[2] if table is None else key.shape[0]
    rows, row_spans, initial = packed(query, spans, kv_heads, hooks.initial)
    group = query.shape[2] // kv_heads
    defer_merge = (initial is not None and initial.normalized) or (hooks.output.fn is not None and any(
        (p.axes == Kind.HEAD and group > 1) or p.axes == Kind.QUERY for p in hooks.output.sides))
    if defer_merge:
        whole = dataclasses.replace(hooks, initial=initial, output=NO_HOOK)
    else:
        # Pack `Kind.OUTPUT` onto grouped rows; `Kind.HEAD` passes through ungrouped (grouped `HEAD` and
        # `QUERY` defer above to `merged_finished`).
        packed_out = tuple(
            param if param.axes == Kind.HEAD else Side(grouped_rows(param.value, kv_heads), Kind.OUTPUT)
            for param in hooks.output.sides)
        whole = dataclasses.replace(hooks, initial=initial,
                                    output=dataclasses.replace(hooks.output, sides=packed_out))
    if hooks.score.fn is not None and group > 1:
        # Each packed row's hook at its own query's place (`unpacked_places`), its sides its own.
        whole = dataclasses.replace(whole, score=Hook(
            functools.partial(unpacked_places, hooks.score.fn, group),
            tuple(packed_side(side, query.shape[2], kv_heads) for side in hooks.score.sides)))
    target = generation.gpu_target()
    # Its merge priced as the step's launch merges: a finished step's under the call's own output hook over
    # its heads (`merged_finished`), an unfinished one's to its state (`merged_padded`).
    planned_walk = functools.partial(plan, rows, key, value, row_spans, whole, scale=scale, target=target,
                                     table=table, sources=sources, scales=scales, in_key=in_key,
                                     accurate=accurate, defer_output=defer_merge or not finished,
                                     finished=(hooks.output, query.shape[2]) if finished else None)
    # values' bounds choose between (`WALKS`), the one fallback of a launch whose scaled walk's registers its
    # unscaled walk's config does not hold (`MosaicForward.decided`).
    walks = launched(query.dtype, value.dtype, coded=scales is not None, accurate=accurate)
    plain = planned_walk(walk="plain", require_decides=walks != ("plain",))
    if plain is not None and plain.decides:
        return {"plain": plain}, rows, row_spans, whole
    work = {}
    for walk in walks:
        found = plain if walk == "plain" else planned_walk(walk=walk)
        if found is None:
            return None, rows, row_spans, whole
        work[walk] = found
    return work, rows, row_spans, whole


def _planned_step(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                  hooks: Hooks | None, *, scale: float | None, interpret: bool, table: jax.Array | None,
                  sources: jax.Array | None, scales: tuple[jax.Array, jax.Array] | None,
                  finished: bool, in_key: bool, accurate: bool | None = None
                  ) -> tuple[Callable[[], jax.Array | Initial], Callable[[], jax.Array | Initial]] | None:
    """`attend`'s step planned once (`planned`): `(run, common)`, where `run` executes the full step and
    `common` executes its unscaled/bounded common arm for pricing (`priced_step`); None where its walks
    derive no config on the target."""
    hooks = Hooks() if hooks is None else hooks
    if hooks.key.fn is not None and (table is not None or scales is not None):
        raise ValueError("a paged or quantized cache holds its keys under their prologue, taken as they were "
                         "cached: a call over its pages or codes takes no key prologue")
    in_key = attention_mosaic.reads_in_key(in_key, key, value, hooks, table=table, scales=scales)
    query, key, hooks = prologues_taken(query, key, hooks)
    if not finished and hooks.output.fn is not None:
        raise ValueError("an unfinished decode step returns a partial state and takes no output hook")
    if not packable(hooks):
        raise NotImplementedError("the template's decode packs no score parameter but the queries' own, "
                                  "unsupported output parameter or dropout (`packable`)")
    heads = query.shape[2]
    work, rows, row_spans, whole = planned(query, key, value, spans, hooks, scale=scale, table=table,
                                           sources=sources, scales=scales, in_key=in_key, finished=finished,
                                           accurate=accurate)
    initial = whole.initial
    if work is None:
        return None

    def walked(walk: str) -> jax.Array | Initial:
        at = work[walk]
        op, ba = _stream_op(rows, key, value, row_spans, whole, scale=scale, table=table, sources=sources,
                            scales=scales, splits=at.slices, chosen=WALKS[walk], in_key=in_key,
                            interpret=interpret, partial=at.partial, accurate=accurate)
        with tuning.pinned({attention_mosaic.MosaicForward: at.config}):
            walked_out = op.run_bound(ba)
        if at.finish.kind == "direct":
            return ungrouped_rows(walked_out, heads)
        spec = at.finish.spec
        assert spec is not None
        queries, width = rows.shape[1], value.shape[-1]
        if at.slices == 1:
            # One slice's outputs `[B, Q, KV, Dv]` and rows `[B, KV, Q]`, a slice axis of one.
            assert not isinstance(walked_out, attention_mosaic.SplitOutput)
            out, maximum, total = walked_out[:3]
            padded, stacked = out[:, None], jnp.stack([maximum[:, :, None], total[:, :, None]], axis=1)
        else:
            # The slices where the launch wrote them, padded, any output hook fused into the merge's store.
            assert isinstance(walked_out, attention_mosaic.SplitOutput)
            padded, stacked = walked_out.padded, walked_out.stacked
        if at.finish.kind == "merged_finished":
            # A row of no mass NaN where the call reads it so, before the hook the merge fuses
            # (`merged.merge_launch`'s `massless`).
            return merged.merged_finished(spec, padded, stacked, queries=queries, width=width,
                                          out_dtype=query.dtype, out_heads=heads, initial=initial,
                                          output=hooks.output)
        if at.finish.kind == "algebra_state":
            state = algebra.merged_state(spec, padded, stacked[:, 0], stacked[:, 1], initial)
        else:
            state = merged.merged_padded(spec, padded, stacked, queries=queries, width=width,
                                         initial=initial)
        # An unfinished step's state unpacked from `[B, T·G, KV]` to `[B, H, T]` / `[B, H, T, Dv]`.
        resumed = resumable(spec, state)
        acc = jnp.swapaxes(ungrouped_rows(resumed.acc, heads), 1, 2)
        m, total = (jnp.swapaxes(ungrouped_rows(part[..., None], heads)[..., 0], 1, 2)
                    for part in (resumed.m, resumed.total))
        return Initial(m, total, acc, normalized=True)

    def common() -> jax.Array | Initial:
        return walked("plain" if "plain" in work else "bounded")

    def run() -> jax.Array | Initial:
        if "plain" in work:
            return walked("plain")
        init_acc = None if initial is None else initial.acc
        if table is None and scales is None and sources is None:
            may = algebra.may_scale(value, keys_axis=1, initial=init_acc)
        else:
            largest = _largest(value, table, sources, scales)
            may = algebra.bounded_past(largest, keys_axis=-1, initial=init_acc)
        return jax.lax.cond(may, lambda: walked("scaled"), lambda: walked("bounded"))

    return run, common


def priced_step(target: targets.GpuTarget, *, rows: int, queries: int, keys: int, heads: int,
                kv_heads: int, width: int, dtype, page_size: int | None = None) -> Work | None:
    """Emission-derived `Work` (walk + native `merged_padded`) for a dense or paged decode step."""
    query = jax.ShapeDtypeStruct((rows, queries, heads, width), dtype)
    pages = None if page_size is None else -(-keys // page_size)
    key = (jax.ShapeDtypeStruct((rows, keys, kv_heads, width), dtype) if pages is None
           else jax.ShapeDtypeStruct((kv_heads, rows * pages, page_size, width), dtype))
    table = None if pages is None else jax.ShapeDtypeStruct((rows, pages), jnp.int32)

    def step(q, k, v, t):
        # Its spans are arrays, made within the trace: the caller's mesh may be abstract, which runs nothing.
        spans = key_spans(queries, keys, rows)
        # Price the common arm alone (never summing exclusive scaled/bounded fallback arms).
        found = _planned_step(q, k, v, spans, None, scale=None, interpret=False, table=t, sources=None,
                              scales=None, finished=True, in_key=False)
        return None if found is None else found[1]()

    with generation.assumed(target):
        traced = launches.priced_trace(step, query, key, key, table)
    walks: list[Work] = []
    merges: list[Work] = []
    for equation in programs.equations(traced.jaxpr):
        if equation.primitive in programs.NATIVE_KERNELS and NATURAL_NAME not in equation.params["name"]:
            launch = emission.work_of(equation)
            if launch is None:
                return None
            walks.append(launch)
        elif equation.primitive is merged.merged_padded_p:
            if (work := merged.launch_work(equation, target)) is None:
                return None
            merges.append(work)
    if not walks:
        return None
    all_launches = walks + merges
    work = sum(all_launches, Work()).replace(span=sum(each.span for each in all_launches))
    return work.replace(chains=(cost.Chain(seconds=sum(cost.path(each, target)
                                                       for each in all_launches)),))

@overload
def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None, *,
           scale: float | None = None, interpret: bool = False, table: jax.Array | None = None,
           sources: jax.Array | None = None, scales: tuple[jax.Array, jax.Array] | None = None,
           finished: Literal[True] = True, in_key: bool = False,
           accurate: bool | None = None) -> jax.Array: ...


@overload
def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None, *,
           scale: float | None = None, interpret: bool = False, table: jax.Array | None = None,
           sources: jax.Array | None = None, scales: tuple[jax.Array, jax.Array] | None = None,
           finished: Literal[False], in_key: bool = False,
           accurate: bool | None = None) -> Initial: ...


@tuning.one_call
def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None, *,
           scale: float | None = None, interpret: bool = False, table: jax.Array | None = None,
           sources: jax.Array | None = None, scales: tuple[jax.Array, jax.Array] | None = None,
           finished: bool = True, in_key: bool = False,
           accurate: bool | None = None) -> jax.Array | Initial:
    """Decode attention over dense, source-indexed, paged, or quantized caches via packed Mosaic walks and
    split merging; returns `[B, T, H, Dv]` when `finished=True` or a normalized `Initial` state. `accurate`
    the call's form where it states one, else the run's (`launched`)."""
    found = _planned_step(query, key, value, spans, hooks, scale=scale, interpret=interpret, table=table,
                          sources=sources, scales=scales, finished=finished, in_key=in_key,
                          accurate=accurate)
    if found is None:
        raise NotImplementedError(f"the template's decode derives no config on {generation.gpu_target()}")
    return found[0]()


def stepped(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
            scale: float | None, in_key: bool, accurate: bool | None = None
            ) -> Callable[[], jax.Array | Initial] | None:
    """A finished step over a dense cache (`attend`'s) planned now, its launch run when called: None where
    its packed walks derive no config, the call then another launch's to admit (`attention_route`)."""
    found = _planned_step(query, key, value, spans, hooks, scale=scale, interpret=False, table=None,
                          sources=None, scales=None, finished=True, in_key=in_key,
                          accurate=accurate)
    return None if found is None else found[0]


def resumable(spec: algebra.Forward, state: algebra.Partial) -> algebra.Partial:
    """Convert a finished merged state into a normalized `Initial`-compatible `Partial` without overflowing
    `acc * total` near fp32 max."""
    held = means.holding(state.total)
    return algebra.Partial(state.acc, jnp.where(held, spec.naturalized(state.m), algebra.LEAST), state.total)


def _held(leaf: jax.Array, table: jax.Array | None, sources: jax.Array | None) -> jax.Array:
    """Gather a per-key head-major leaf (`[R, KV, K]`, `[B, KV, K]`, or `[KV, P, page]`) into `[B, KV, K]`."""
    if table is not None:
        return jnp.moveaxis(leaf[:, table].reshape(leaf.shape[0], table.shape[0], -1), 0, 1)
    return leaf if sources is None else leaf[sources]


def _largest(value: jax.Array, table: jax.Array | None, sources: jax.Array | None,
             scales: tuple[jax.Array, jax.Array] | None) -> jax.Array:
    """Per-key maximum value magnitudes `[B, KV, K]` (scaled by `scales[1]` for quantized caches)."""
    magnitudes = jnp.max(jnp.abs(value.astype(jnp.float32)), axis=-1)
    largest = _held(magnitudes if table is not None else jnp.moveaxis(magnitudes, 1, 2), table, sources)
    if scales is None:
        return largest
    value_scale = scales[1] if table is not None else _held(scales[1], None, sources)
    return largest * jnp.abs(value_scale.astype(jnp.float32))
