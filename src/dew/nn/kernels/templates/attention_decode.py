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
from jax.core import ShapedArray

from dew.algebra import means
from dew.nn import programs
from dew.nn.decode_geometry import grouped_rows, ungrouped_rows
from dew.nn.kernels import generation, targets, tuning
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    attention_mosaic,
    axes,
    cost,
    emission,
    merged,
)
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
from dew.nn.kernels.templates.cost import Work
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side


def packable(hooks: Hooks | None) -> bool:
    """Whether `hooks` can run on GQA-packed rows (no score params, no dropout, admissible output hook)."""
    if hooks is None:
        return True
    if hooks.score.sides or hooks.drop is not None:
        return False
    return merged.output_hook_refusal(hooks.output) is None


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
    batch, positions, heads, _ = query.shape
    group = heads // kv_heads
    rows = grouped_rows(query, kv_heads)
    if spans.form != "full" and spans.query_ids is None and spans.start.ndim == 2:
        spans = KeySpans(spans.start, spans.end, None, spans.key_ids, spans.keys, "spans",
                         spans.per_span * group, spans.excluded)
    else:
        start, end = (jnp.repeat(x, group, axis=1) for x in (spans.start, spans.end))
        form = "full" if spans.form == "full" else "spans"
        query_ids = None if spans.form == "full" or spans.query_ids is None else jnp.repeat(
            spans.query_ids, group, axis=1)
        spans = KeySpans(start, end, query_ids, spans.key_ids, spans.keys, form, excluded=spans.excluded)
    if initial is not None:
        def heads_rows(x):
            return jnp.swapaxes(x.reshape(batch, kv_heads, group, positions, *x.shape[3:]), 2, 3).reshape(
                batch, kv_heads, positions * group, *x.shape[3:])

        initial = dataclasses.replace(initial, m=heads_rows(initial.m), total=heads_rows(initial.total),
                                      acc=heads_rows(initial.acc))
    return rows, spans, initial


@dataclasses.dataclass(frozen=True)
class Plan:
    """Derived decode forward config, split slice count, and in-kernel scaling decision flag."""

    config: attention_mosaic.Tiles
    slices: int
    decides: bool = False


class Walk(NamedTuple):
    """Forward walk scaling mode (`scaled`, `bounded`)."""

    scaled: bool = False
    bounded: bool = False


WALKS: Mapping[str, Walk] = MappingProxyType({"plain": Walk(), "scaled": Walk(scaled=True),
                                              "bounded": Walk(bounded=True)})


def launched(query: jax.Array, value: jax.Array,
             scales: tuple[jax.Array, jax.Array] | None) -> tuple[str, ...]:
    """Walk modes for `query`/`value` (`('scaled', 'bounded')` when headroom applies, else `('plain',)`)."""
    if algebra.headroom(query.dtype if scales is not None else value.dtype):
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


def plan(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None, *,
         scale: float | None, target: targets.GpuTarget, table: jax.Array | None = None,
         sources: jax.Array | None = None, scales: tuple[jax.Array, jax.Array] | None = None,
         walk: str = "plain", in_key: bool = False, defer_output: bool = False,
         finished: tuple[Hook, int] | None = None, require_decides: bool = False) -> Plan | None:
    """Derive a certified `(Tiles, slices, decides)` plan for a packed decode walk on `target`, or None."""
    with generation.as_target(target):
        chosen = WALKS[walk]
        single_hooks = (None if hooks is None else dataclasses.replace(
            hooks, initial=None, output=NO_HOOK)) if defer_output else hooks
        op, ba = _stream_op(query, key, value, spans, single_hooks, scale=scale, table=table, sources=sources,
                            out_dtype=jnp.float32 if defer_output else None, scales=scales, chosen=chosen,
                            in_key=in_key)
        # A config its caller chooses (a pin or opted-in tuning picks) is retiled, never priced over.
        chosen_by_caller = op.pinned(ba) is not None or tuning.reads_picks()
        # Certify the one-slice config only where the plan takes it (`single`), avoiding compiling an unused
        # launch when the step splits.
        derived = None if chosen_by_caller else op.remaining(ba)
        config = (_certified_stream(op, ba, target) if chosen_by_caller or derived is None
                  else op.streaming(ba, derived, target))
        if config is None:
            return None

        def planned(cfg, run_op, run_ba, slices: int) -> Plan:
            return Plan(cfg, slices, run_op.deciding(run_ba, cfg, target=target))

        def single() -> Plan | None:
            if require_decides and not chosen_by_caller and not op.deciding(ba, config, target=target):
                return None
            certified = config if chosen_by_caller or derived is None else _certified_stream(op, ba, target)
            return None if certified is None else planned(certified, op, ba, 1)

        processors = target.multiprocessors or 1
        programs = launch_programs(query, config)
        if programs >= processors:
            return single()

        walked = None if hooks is None else dataclasses.replace(hooks, initial=None, output=NO_HOOK)
        bound = functools.partial(_stream_op, query, key, value, spans, walked, scale=scale, table=table,
                                  sources=sources, out_dtype=jnp.float32, scales=scales, chosen=chosen,
                                  in_key=in_key)

        def streamed(splits: int = 1):
            run_op, run_ba = bound(splits=splits)
            if require_decides and not chosen_by_caller:
                rem = run_op.remaining(run_ba)
                if rem is not None and not run_op.deciding(
                        run_ba, run_op.streaming(run_ba, rem, target), target=target):
                    return None
            cfg = _certified_stream(run_op, run_ba, target)
            return None if cfg is None else (cfg, run_op, run_ba)

        # Each slice walks at least twice its ring's stages of key tiles so prologue loads stay hidden;
        # cap at four programs a multiprocessor so slices do not queue extra waves.
        longest = math.ceil(spans.keys / config.block_k) // (2 * min(config.stages, 2))
        most = min(longest, max(2, 4 * processors // programs))
        # Powers of two plus wave-filling counts at 1..4 programs per multiprocessor.
        counts = sorted({count for count in (
            *(1 << power for power in range(1, most.bit_length())),
            *(resident * processors // programs for resident in range(1, 5)))
            if 2 <= count <= most})
        if require_decides and not chosen_by_caller and not _split_deciding_feasible(
                op, ba, config, bound, counts, query.dtype, target):
            return None
        every = priced_spans(query, spans)
        priced = None if chosen_by_caller else _priced_slices(
            query, key, value, every, walked, config, counts, scale=scale, target=target, table=table,
            sources=sources, scales=scales, chosen=chosen, in_key=in_key,
            initial=None if hooks is None else hooks.initial,
            single_launch=(single_hooks, jnp.float32 if defer_output else None), deferred=defer_output,
            finished=finished)
        if priced is not None:
            slices, tile = priced
            if slices == 1:
                return single()
            # Complete and certify the priced tile at the call's bound arguments; fall back to `streamed`.
            sliced_op, sliced_ba = bound(splits=slices)
            launched = sliced_op._launchable(sliced_ba, tile, target)
            if launched is not None:
                if require_decides and not sliced_op.deciding(sliced_ba, launched, target=target):
                    return None
                certified = sliced_op._certified(sliced_ba, launched)
                if (isinstance(certified, attention_mosaic.Tiles)
                        and sliced_op.takes(sliced_ba, certified, target)
                        and sliced_op.pinnable(sliced_ba, certified)):
                    return planned(certified, sliced_op, sliced_ba, slices)
        else:
            # Unpriced fallback: size slices by `MosaicForward.streamed` at the stateless walk's tile.
            sizing_op, sizing_ba = bound(splits=1)
            sizing = None if chosen_by_caller else sizing_op.remaining(sizing_ba)
            found = (streamed() if sizing is None
                     else (sizing_op.streaming(sizing_ba, sizing, target), sizing_op, sizing_ba))
            slices = 1 if found is None else max(1, min(
                processors * found[1].streamed(found[2], found[0], target) // programs, longest))
        found = None if slices == 1 else streamed(splits=slices)
        return single() if found is None else planned(*found, slices)


def _priced_slices(query, key, value, spans: KeySpans, hooks: Hooks | None, single: attention_mosaic.Tiles,
                   counts: list[int], *, scale: float | None, target: targets.GpuTarget, table, sources,
                   scales, chosen: Walk, in_key: bool, initial: Initial | None, single_launch: tuple,
                   deferred: bool = False, finished: tuple[Hook, int] | None = None
                   ) -> tuple[int, attention_mosaic.Tiles] | None:
    """Rank 1 and `counts` slices with their streaming key tiles by walk + merge cost on `target`."""
    bound = functools.partial(_stream_op, query, key, value, spans, hooks, scale=scale, table=table,
                              sources=sources, out_dtype=jnp.float32, scales=scales, chosen=chosen,
                              in_key=in_key)
    merge_cache: dict[tuple[int, int, int], float] = {}

    def merge_seconds(tile: attention_mosaic.Tiles, slices: int, staged) -> float:
        launch = merge_launch_for(query, value, spans, hooks, tile, slices, staged=staged, scale=scale,
                                  target=target, initial=initial, finished=finished, deferred=deferred)
        if launch is None:
            return 0.0
        # All other MergeLaunch fields are loop-invariant across `(slices, tile)`.
        key_m = (slices, launch.padded.shape[2], launch.padded.shape[4])
        if key_m not in merge_cache:
            seconds = merged.priced_launch(launch, target)
            merge_cache[key_m] = 0.0 if seconds is None else seconds
        return merge_cache[key_m]

    # The single tile priced as its one-slice launch runs (`single_launch`: its hooks, its initial state
    # among them, and the dtype it writes, `plan`'s), only where it launches at these spans too.
    single_hooks, single_out = single_launch
    op, ba = _stream_op(query, key, value, spans, single_hooks, scale=scale, table=table, sources=sources,
                        out_dtype=single_out, scales=scales, chosen=chosen, in_key=in_key)
    alone = None if op._launchable(ba, single, target) is None else op.price_config(ba, single, target,
                                                                                     issued=True)
    if alone is None:
        return None
    # Its finish the merge's past the walk at one slice where `attend` defers it (`planned`'s deferral: a
    # resumed state, a hook its packed rows cannot read), a launch of its own (`merge_branch`).
    alone += merge_seconds(single, 1, ba.arguments["query"].dtype)
    prices = {(1, single): alone}
    for count in counts:
        sliced_op, sliced_ba = bound(splits=count)
        derived = sliced_op.derived(sliced_ba, target)
        if derived is None:
            continue
        staged = sliced_ba.arguments["query"].dtype
        for tile in sliced_op.streamings(sliced_ba, derived, target):
            walk = sliced_op.price_config(sliced_ba, tile, target, issued=True)
            if walk is None:
                return None
            prices[count, tile] = walk + merge_seconds(tile, count, staged)
    return least_plan(prices)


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


def merge_branch(slices: int, *, finished: bool, deferred: bool) -> str:
    """Select merge branch (`'none'`, `'state'`, `'finished'`, or `'split'`) for `slices`."""
    if slices == 1:
        if finished and not deferred:
            return "none"
        return "finished" if finished else "state"
    return "finished" if finished else "split"


def merge_spec(query, spans: KeySpans, hooks: Hooks | None, *, scale: float | None) -> algebra.Forward:
    """Finished stateless walk spec shared by merge planning and launch."""
    stateless = Hooks() if hooks is None else dataclasses.replace(hooks, initial=None, output=NO_HOOK)
    return _spec(query, spans, stateless, scale=scale)


def merge_launch_for(query, value, spans: KeySpans, hooks: Hooks | None, config: attention_mosaic.Tiles,
                     slices: int, *, staged, scale: float | None, target: targets.GpuTarget,
                     initial: Initial | None, finished: tuple[Hook, int] | None, deferred: bool
                     ) -> merged.MergeLaunch | None:
    """Construct the `MergeLaunch` priced and executed for `slices`, or None when unmerged."""
    branch = merge_branch(slices, finished=finished is not None, deferred=deferred)
    if branch in ("none", "state"):
        return None
    batch, queries, heads = query.shape[0], query.shape[1], query.shape[2]
    if slices == 1:
        rows, width = queries, value.shape[-1]
    else:
        # As the launch pads its call (`padded_call`: its queries at its consumers' tiles) and its columns
        # (`attention_mosaic._width`: `head_width`'s, then its family's column unit at the dtype it stages,
        # `_columns`; an fp32 step's bf16 parts pad 32 columns to 64).
        rows = axes.whole(max(queries, 1), config.query_multiple)
        family = attention_mosaic.bundle_of(config, staged, target=target)
        width = attention_mosaic._width(value.shape[-1], family, staged)
    padded = jax.ShapeDtypeStruct((batch, slices, rows, heads, width), jnp.float32)
    stacked = jax.ShapeDtypeStruct((batch, 2, heads, slices, rows), jnp.float32)
    output, out_heads = (NO_HOOK, None) if finished is None else finished
    spec = merge_spec(query, spans, hooks, scale=scale)
    return merged.merge_launch(spec, padded, stacked, queries=queries, width=value.shape[-1], initial=initial,
                               out_dtype=None if finished is None else query.dtype, out_heads=out_heads,
                               output=output)


def _stream_op(query, key, value, spans: KeySpans, hooks: Hooks | None, *, scale: float | None, table,
               sources, out_dtype, scales=None, splits: int = 1, chosen: Walk = WALKS["plain"],
               in_key: bool = False) -> tuple:
    """Build `(MosaicForward, BoundArguments)` for a packed decode walk without deriving."""
    masked = hooks is None or hooks.output.fn is None
    if out_dtype is not None:
        spans = dataclasses.replace(spans, excluded=True)
    op, args = attention_mosaic._forward_call(query, key, value, spans, hooks, scale=scale, natural=False,
                                              out_dtype=out_dtype, masked=masked, splits=splits, table=table,
                                              sources=sources, subtracted=True, scales=scales,
                                              scaled=chosen.scaled, bounded=chosen.bounded, in_key=in_key)
    return op, op.bind(*args, residuals=Kept.OUTPUT if out_dtype is not None else Kept.NONE, interpret=False)


def _certified_stream(op: attention_mosaic.MosaicForward, ba, target: targets.GpuTarget
                      ) -> attention_mosaic.Tiles | None:
    """Certify `op.streaming(ba, config, target)` starting from `op.taken(ba)`, or return None."""
    config = op.taken(ba)
    if not isinstance(config, attention_mosaic.Tiles):
        return None
    first = op.streaming(ba, config, target)
    if first == config:
        return config
    found = op._certified(ba, first, offered=lambda: op.streaming(ba, config, target), decided=config)
    return found if isinstance(found, attention_mosaic.Tiles) else None


def _spec(query: jax.Array, spans: KeySpans, hooks: Hooks, *, scale: float | None) -> algebra.Forward:
    """Finished folded-subtracted forward spec for decode merge units."""
    spec, _ = folded_form(spans.form, spans.keys, ids=spans.query_ids is not None, dtype=query.dtype,
                          width=query.shape[3], scale=scale, natural=False, score_mod=hooks.score.fn,
                          subtracted=True, initial=hooks.initial is not None, excluded=spans.excluded)
    return algebra.finished_form(spec)


def _defers_merge(initial: Initial | None, output_hook: Hook, group: int) -> bool:
    """Whether finish must defer to the merge launch (normalized initial state or ungrouped output hook)."""
    return (initial is not None and initial.normalized) or (output_hook.fn is not None and any(
        (param.axes == Kind.HEAD and group > 1) or param.axes == Kind.QUERY for param in output_hook.sides))


def planned(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
            scale: float | None = None, table: jax.Array | None = None, sources: jax.Array | None = None,
            scales: tuple[jax.Array, jax.Array] | None = None, in_key: bool = False, finished: bool = True
            ) -> tuple[Mapping[str, Plan] | None, jax.Array, KeySpans, Hooks]:
    """Pack query/spans/hooks and plan every launched walk; shared by `attend` and cache selection."""
    kv_heads = key.shape[2] if table is None else key.shape[0]
    rows, row_spans, initial = packed(query, spans, kv_heads, hooks.initial)
    group = query.shape[2] // kv_heads
    defer_merge = _defers_merge(initial, hooks.output, group)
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
        # Each packed row's hook at its own query's place (`unpacked_places`).
        whole = dataclasses.replace(whole, score=dataclasses.replace(
            whole.score, fn=functools.partial(unpacked_places, hooks.score.fn, group)))
    target = generation.gpu_target()
    # Its merge priced as the step's launch merges: a finished step's under the call's own output hook over
    # its heads (`merged_finished`), an unfinished one's to its state (`merged_split`).
    planned_walk = functools.partial(plan, rows, key, value, row_spans, whole, scale=scale, target=target,
                                     table=table, sources=sources, scales=scales, in_key=in_key,
                                     defer_output=defer_merge or not finished,
                                     finished=(hooks.output, query.shape[2]) if finished else None)
    # values' bounds choose between (`WALKS`), the one fallback of a launch whose scaled walk's registers its
    # unscaled walk's config does not hold (`MosaicForward.decided`).
    walks = launched(query, value, scales)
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
                  bounds: jax.Array | None, finished: bool,
                  in_key: bool
                  ) -> tuple[Callable[[], jax.Array | Initial], Callable[[], jax.Array | Initial]]:
    """`attend`'s step planned once (`planned`): `(run, common)`, where `run` executes the full step and
    `common` executes its unscaled/bounded common arm for pricing (`priced_step`)."""
    hooks = Hooks() if hooks is None else hooks
    if hooks.key.fn is not None and (table is not None or scales is not None):
        raise ValueError("a paged or quantized cache holds its keys under their prologue, taken as they were "
                         "cached: a call over its pages or codes takes no key prologue")
    in_key = attention_mosaic.reads_in_key(in_key, key, value, hooks, table=table, scales=scales)
    query, key, hooks = prologues_taken(query, key, hooks)
    if not finished and hooks.output.fn is not None:
        raise ValueError("an unfinished decode step returns a partial state and takes no output hook")
    if not packable(hooks):
        raise NotImplementedError("the template's decode packs no score parameter, unsupported output "
                                  "parameter or dropout (`packable`)")
    heads = query.shape[2]
    work, rows, row_spans, whole = planned(query, key, value, spans, hooks, scale=scale, table=table,
                                           sources=sources, scales=scales, in_key=in_key, finished=finished)
    initial = whole.initial
    if work is None:
        raise NotImplementedError(f"the template's decode derives no config on {generation.gpu_target()}")
    launch = functools.partial(attention_mosaic.forward, scale=scale, natural=False, interpret=interpret,
                               table=table, sources=sources, subtracted=True, scales=scales, in_key=in_key)

    def walked(walk: str) -> jax.Array | Initial:
        # The step's walk (`WALKS`) at its own plan: scaled or unscaled as it names, else a cache call's own
        # (`MosaicForward.cached`).
        chosen, at = WALKS[walk], work[walk]
        # Its finish the merge's past the walk (`planned`'s deferral: a hook the packed rows cannot read, or a
        # resumed state's output, `Initial.normalized`).
        defer_merge = (initial is not None and initial.normalized) or (
            hooks.output.fn is not None and whole.output.fn is None)
        # The merge its plan priced (`merge_branch`, `merge_launch_for`).
        branch = merge_branch(at.slices, finished=finished, deferred=defer_merge)
        if branch == "none":
            # A row's walk from the initial state, finished in the query's dtype with any output hook fused
            # in-kernel, avoiding a separate merge launch and fp32 state round-trip.
            with tuning.pinned({attention_mosaic.MosaicForward: at.config}):
                out = launch(rows, key, value, row_spans, whole, residuals=Kept.NONE, scaled=chosen.scaled,
                             bounded=chosen.bounded, masked=hooks.output.fn is None)
            return ungrouped_rows(out, heads)
        stateless = dataclasses.replace(whole, initial=None, output=NO_HOOK)
        # Each slice's state as it is, as its plan's op takes them (`_stream_op`).
        sliced = dataclasses.replace(row_spans, excluded=True)
        with tuning.pinned({attention_mosaic.MosaicForward: at.config}):
            walked_out = launch(rows, key, value, sliced, stateless, residuals=Kept.OUTPUT,
                                out_dtype=jnp.float32, splits=at.slices, scaled=chosen.scaled,
                                bounded=chosen.bounded, masked=True)
        spec = merge_spec(rows, row_spans, whole, scale=scale)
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
        if branch == "finished":
            # A row of no mass NaN where the call reads it so, before the hook the merge fuses
            # (`merged.merge_launch`'s `massless`).
            return merged.merged_finished(spec, padded, stacked, queries=queries, width=width,
                                          out_dtype=query.dtype, out_heads=heads, initial=initial,
                                          output=hooks.output)
        if branch == "state":
            state = algebra.merged_state(spec, padded, stacked[:, 0], stacked[:, 1], initial)
        else:
            state = merged.merged_split(spec, padded, stacked, queries=queries, width=width, initial=initial)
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
        if bounds is None and table is None and scales is None and sources is None:
            may = algebra.may_scale(value, keys_axis=1, initial=init_acc)
        else:
            largest = _largest(value, table, sources, scales) if bounds is None else _held(
                bounds, table, sources)
            may = algebra.bounded_past(largest, keys_axis=-1, initial=init_acc)
        return jax.lax.cond(may, lambda: walked("scaled"), lambda: walked("bounded"))

    return run, common


def priced_step(target: targets.GpuTarget, *, rows: int, queries: int, keys: int, heads: int,
                kv_heads: int, width: int, dtype, page_size: int | None = None) -> Work | None:
    """Emission-derived `Work` (walk + native `merged_padded`) for a dense or paged decode step."""
    query = jax.ShapeDtypeStruct((rows, queries, heads, width), dtype)
    spans = key_spans(queries, keys, rows)
    pages = None if page_size is None else -(-keys // page_size)
    key = (jax.ShapeDtypeStruct((rows, keys, kv_heads, width), dtype) if pages is None
           else jax.ShapeDtypeStruct((kv_heads, rows * pages, page_size, width), dtype))
    table = None if pages is None else jax.ShapeDtypeStruct((rows, pages), jnp.int32)

    def step(q, k, v, t):
        # Price the common arm alone (never summing exclusive scaled/bounded fallback arms).
        _, common = _planned_step(q, k, v, spans, None, scale=None, interpret=False, table=t, sources=None,
                                  scales=None, bounds=None, finished=True, in_key=False)
        return common()

    with generation.assumed(target):
        traced = jax.make_jaxpr(step)(query, key, key, table)
    found: list[Work | None] = []
    merges: list[Work] = []
    for equation in programs.equations(traced.jaxpr):
        if equation.primitive in programs.NATIVE_KERNELS and NATURAL_NAME not in equation.params["name"]:
            found.append(emission.work_of(equation))
        elif equation.primitive is merged.merged_padded_p:
            padded_aval, stacked_aval = equation.invars[0].aval, equation.invars[1].aval
            if (isinstance(padded_aval, ShapedArray) and isinstance(stacked_aval, ShapedArray)
                    and stacked_aval.dtype == jnp.float32):
                merges.append(merged.launch_work(
                    equation.params["units"], jax.ShapeDtypeStruct(padded_aval.shape, padded_aval.dtype),
                    jax.ShapeDtypeStruct(stacked_aval.shape, stacked_aval.dtype),
                    equation.params["queries"], equation.params["width"], target,
                    has_initial=len(equation.invars) > 2, raw_scale=equation.params.get("raw_scale"),
                    out_dtype=equation.params.get("out_dtype"), out_heads=equation.params.get("out_heads"),
                    normalized=equation.params.get("normalized", False), traced=True,
                    merge=equation.params.get("merge")))
    launches = [each for each in found if each is not None]
    if not launches or len(launches) < len(found):
        return None
    all_launches = launches + merges
    work = dataclasses.replace(sum(all_launches, Work()), span=sum(each.span for each in all_launches))
    return dataclasses.replace(work, chains=(cost.Chain(seconds=sum(cost.path(each, target)
                                                                    for each in all_launches)),))

@overload
def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None, *,
           scale: float | None = None, interpret: bool = False, table: jax.Array | None = None,
           sources: jax.Array | None = None, scales: tuple[jax.Array, jax.Array] | None = None,
           bounds: jax.Array | None = None, finished: Literal[True] = True, in_key: bool = False
           ) -> jax.Array: ...


@overload
def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None, *,
           scale: float | None = None, interpret: bool = False, table: jax.Array | None = None,
           sources: jax.Array | None = None, scales: tuple[jax.Array, jax.Array] | None = None,
           bounds: jax.Array | None = None, finished: Literal[False], in_key: bool = False) -> Initial: ...


@tuning.one_call
def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None, *,
           scale: float | None = None, interpret: bool = False, table: jax.Array | None = None,
           sources: jax.Array | None = None, scales: tuple[jax.Array, jax.Array] | None = None,
           bounds: jax.Array | None = None, finished: bool = True, in_key: bool = False
           ) -> jax.Array | Initial:
    """Decode attention over dense, source-indexed, paged, or quantized caches via packed Mosaic walks and
    split merging; returns `[B, T, H, Dv]` when `finished=True` or a normalized `Initial` state."""
    return _planned_step(query, key, value, spans, hooks, scale=scale, interpret=interpret, table=table,
                         sources=sources, scales=scales, bounds=bounds, finished=finished, in_key=in_key)[0]()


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
