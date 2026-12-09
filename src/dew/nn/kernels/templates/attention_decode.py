"""The attention template's decode: a few query positions a row over that row's keys, through the template's
own forward over a work list the step builds (kernel-templates.md §5 and §6).

A decode step reads, for every row, many keys for a few queries. The template's forward walks a query
tile's keys with the algebra's online softmax; two builders shape the step for it, and a merge ends it:

- `packed`: a key head's group of query heads become its rows, one (query, head-in-group) pair a row, so
  a step of one query position fills a tile with the group and reads each key tile once for all of it.
  The same builder takes a prefill call: a call's rows are its rows whatever their count (§5: GQA packing
  is structure, one builder for prefill and decode).
- `plan`: each query tile's keys cut into contiguous slices, each slice a program of its own on the
  template forward's grid (`MosaicForward.splits`), as many as the GPU holds at once (the derived
  config's resident programs a multiprocessor, from its registers and its shared memory, times the
  multiprocessors; no fitted table), so one row's long cache fills the GPU. No query or span is copied.
- the merge: the slices' softmax states combined with the call's initial state (a sink, `Initial`), in
  a fixed order, deterministic: one shared launch over the slices where the walk wrote them, an initial
  state merged beside them in it (`merged.merged_split`). A merge inside the walk's launch is open to
  measurement against this one.

No arithmetic of its own: the walk, the hooks, the guards and the merge are the template forward's and its
algebra's.
"""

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
    """Whether a call's query heads can become its rows (`packed`): no score parameter (a packed row's is
    its pair's, not its query's) and no dropout; a score hook reads each row's own query's place
    (`unpacked_places`), a softcap (the scaled logits alone), sinks (an initial state a head), and output
    hooks admitted by `merged.output_hook_refusal` pack."""
    if hooks is None:
        return True
    if hooks.score.sides or hooks.drop is not None:
        return False
    return merged.output_hook_refusal(hooks.output) is None


def serves(query: jax.Array, key: jax.Array, hooks: Hooks | None, *, natural: bool,
           target: targets.GpuTarget) -> bool:
    """Whether a call's inference runs as this work list (`attend`) rather than the template's forward: its
    hooks pack (`packable`), its key heads divide its query heads, its form the fold's (the work list folds,
    its natural rewalk its own), and its packed rows a key head too few for the device's products to bound
    its walk (`attention_mosaic.streams`): a decode step's, a speculative verify block's. Its walk derives a
    config wherever the template's forward takes the call (`plan`). A speculative verify block packs its
    query heads onto rows so each key head reads its keys once."""
    heads, kv_heads = query.shape[2], key.shape[2]
    if natural or heads % kv_heads or not packable(hooks):
        return False
    batch, positions, _, width = query.shape
    rows = jax.ShapeDtypeStruct((batch, positions * (heads // kv_heads), kv_heads, width), query.dtype)
    return attention_mosaic.streams(rows, target)

def unpacked_places(score_mod: Callable, group: int, scores, q_pos, k_pos, *params):
    """`score_mod` on a packed step's rows (`packed`) at each row's own query's place: row `t·G + g` is
    position `t`'s (`grouped_rows`), so the hook reads `q_pos // G` at every traced tile shape."""
    return score_mod(scores, q_pos // group, k_pos, *params)


def packed(query: jax.Array, spans: KeySpans, kv_heads: int, initial: Initial | None = None
           ) -> tuple[jax.Array, KeySpans, Initial | None]:
    """`query` `[B, T, H, D]` as `[B, T·G, KV, D]` over its `kv_heads` key heads (`grouped_rows`), and `spans`
    `[B, T]` and `initial` `[B, H, T]` alike: each packed row sees its query's keys and starts from its head's
    state; `ungrouped_rows` takes an output back. A full call's rows a full call's, its form kept, so its
    launches price it as one; a call of one run's position's interval holds its G rows (`KeySpans.per_span`),
    read by position in the program; a call of several runs or documents an interval a row."""
    batch, positions, heads, _ = query.shape
    group = heads // kv_heads
    rows = grouped_rows(query, kv_heads)
    if spans.form == "full":
        # A full call's rows see every key still: a full call of G rows a position, its launches priced so.
        start, end = (jnp.repeat(x, group, axis=1) for x in (spans.start, spans.end))
        spans = KeySpans(start, end, None, spans.key_ids, spans.keys, "full", excluded=spans.excluded)
    elif spans.query_ids is None and spans.start.ndim == 2:
        spans = KeySpans(spans.start, spans.end, None, spans.key_ids, spans.keys, "spans",
                         spans.per_span * group, spans.excluded)
    else:
        start, end = (jnp.repeat(x, group, axis=1) for x in (spans.start, spans.end))
        query_ids = None if spans.query_ids is None else jnp.repeat(spans.query_ids, group, axis=1)
        spans = KeySpans(start, end, query_ids, spans.key_ids, spans.keys, "spans", excluded=spans.excluded)
    if initial is not None:
        def heads_rows(x):
            # [B, H, T, ...] as [B, KV, T·G, ...].
            shaped = x.reshape(batch, kv_heads, group, positions, *x.shape[3:])
            shaped = jnp.swapaxes(shaped, 2, 3)
            return shaped.reshape(batch, kv_heads, positions * group, *x.shape[3:])

        initial = dataclasses.replace(initial, m=heads_rows(initial.m), total=heads_rows(initial.total),
                                      acc=heads_rows(initial.acc))
    return rows, spans, initial


@dataclasses.dataclass(frozen=True)
class Plan:
    """A decode walk's work list as the derivation shapes it: the forward's config (`attention_mosaic.Tiles`)
    and the slices each query tile's keys are cut into (`MosaicForward.splits`), the config the launch's own
    op's at those slices, and whether its launch decides its scaled walk itself (`MosaicForward.deciding`),
    the step's one walk then."""

    config: attention_mosaic.Tiles
    slices: int
    decides: bool = False


class Walk(NamedTuple):
    """A decode step's walk as the forward's op names it (`attention_mosaic.forward`'s `scaled` and
    `bounded`)."""

    scaled: bool = False
    bounded: bool = False


WALKS: Mapping[str, Walk] = MappingProxyType({"plain": Walk(), "scaled": Walk(scaled=True),
                                              "bounded": Walk(bounded=True)})
"""The walks a decode step launches (`attend`): a call whose rows can pass fp32's largest the scaled walk and
the unscaled one, which its values' bounds choose between, any other the plain one."""


def launched(query: jax.Array, value: jax.Array,
             scales: tuple[jax.Array, jax.Array] | None) -> tuple[str, ...]:
    """The walks (`WALKS`) a decode step of `query` over `value` (codes where `scales`) launches: the scaled
    and the bounded ones where its rows' sums can pass fp32's largest (`algebra.headroom`, of the dtype its
    walk reads its values in), else the plain one."""
    if algebra.headroom(query.dtype if scales is not None else value.dtype):
        return ("scaled", "bounded")
    return ("plain",)


def _split_deciding_feasible(op: attention_mosaic.MosaicForward, ba, config: attention_mosaic.Tiles,
                             bound: Callable, counts: list[int], dtype,
                             target: targets.GpuTarget) -> bool:
    """Whether a split launch on `target` can decide scaling in-kernel (`plan(..., require_decides=True)`)."""
    family = attention_mosaic.bundle_of(config, dtype, target=target)
    if not family.budgets_registers or family.places_on_role:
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
    """The work list of a packed call (`packed`) under its `hooks` (its initial state among them) on `target`,
    its `walk` (`WALKS`): the forward's derived config at the key tile its memory-bound walk streams at least
    (`MosaicForward.streaming`) and its slices; None where no launch of it derives. Each config is derived
    for the op its launch runs (its walk, its output's dtype and residuals, its slices), so it reads that
    op's refusals (`report.refuse_launch`): a scaled launch ptxas refused steps down at its own config, never
    at the plain op's, which a pin would hold it to.
    One where the programs already fill the multiprocessors (a slice's merge would cost and its keys gain
    nothing). Else the count of slices whose step the cost model prices least, walk and merge
    (`_priced_slices`), each slice at least twice its ring's stages of key tiles so prologue loads stay hidden
    by product steps; where it prices none, as many as keep the device's stream in flight
    (`MosaicForward.streamed`, at most those its residency holds). Each slice writes its fp32 state,
    which the step merges with the initial state (`merged.merged_split`), at a config derived for them; its
    merge priced as the step's launch runs it (`merge_launch_for`: a finished step's, `finished` the call's
    output hook and heads, else to its fp32 state). When `require_decides` is set, returns None early if no
    candidate launch can decide its own scaled rewalk (`MosaicForward.deciding`), avoiding pricing or
    certifying a plain walk the caller will discard."""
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
    """The slice count of `counts` (one beside them, at the derived `single` tile as `single_launch`'s hooks
    and written dtype run it, the plan's one-slice launch) and key tile whose step the cost model prices
    least over `spans`: its walk (`MosaicForward.price_config`, including its programs' issue intervals
    alongside device bytes so wave-filling split counts rank accurately) and, past one slice, the merge of
    its slices (`merge_launch_for`, its passes' waited loads: the state form's merge, a proxy of a finished
    step's, its cast, its heads' layout and its output hook aside). Each further count prices the tiles its
    derived config's walk may stream at (`MosaicForward.streamings`), uncertified here; the caller certifies
    the chosen one at its own launch. None where the model prices some step none."""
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
    """The plan, a slice count and key tile, of the least of `prices`, then of the fewer slices, then of the
    larger key tile: a walk bounded by device bytes prices key tiles alike, and at equal slice counts the
    larger key tile takes fewer steps' waits and issue."""
    return min(prices, key=lambda plan: (prices[plan], plan[0], -plan[1].block_k))


def launch_programs(rows: jax.Array, config: attention_mosaic.Tiles) -> int:
    """A walk's programs a slice, its launch's grid (`attention_mosaic_launch._launched`): a row's key
    heads' tiles of their packed query rows `rows` `[B, T, Hk, D]` (`_rows`). A float32 call's parts stack
    within its programs' rows (`MosaicForward.parts`, `_extents`' batch its rows less their parts) rather
    than launching separate programs of their own."""
    padded = axes.whole(max(rows.shape[1], 1), config.query_multiple)
    return rows.shape[0] * rows.shape[2] * (padded // (config.consumers * config.block_q))


def priced_spans(query, spans: KeySpans) -> KeySpans:
    """The spans a step's plan prices its launches over (`plan`'s): every key a row holds (`spans.keys`),
    since data-dependent intervals leave a launch unpriced; a row of no mass read as the call reads it
    (`excluded`: its merge's finish, `merged.merge_launch`'s `massless`)."""
    if spans.form == "full":
        return spans
    return dataclasses.replace(key_spans(query.shape[1], spans.keys, query.shape[0]), excluded=spans.excluded)


def merge_branch(slices: int, *, finished: bool, deferred: bool) -> str:
    """The merge a step of `slices` takes (`attend`'s `walked`): "none" where one slice finishes in its walk's
    own launch, "state" where one slice's rows merge with the initial state by the law
    (`algebra.merged_state`), "finished" where a merge launch finishes them (`merged.merged_finished`), and
    "split" where it merges them to a state (`merged.merged_split`)."""
    if slices == 1:
        if finished and not deferred:
            return "none"
        return "finished" if finished else "state"
    return "finished" if finished else "split"


def merge_spec(query, spans: KeySpans, hooks: Hooks | None, *, scale: float | None) -> algebra.Forward:
    """The walk a step's merge finishes (`merged.merge_launch`'s `spec`): its stateless walk's
    (`attend`'s, its score hook and scale the call's own, no initial state or output hook), finished
    (`algebra.finished_form`)."""
    stateless = Hooks() if hooks is None else dataclasses.replace(hooks, initial=None, output=NO_HOOK)
    return _spec(query, spans, stateless, scale=scale)


def merge_launch_for(query, value, spans: KeySpans, hooks: Hooks | None, config: attention_mosaic.Tiles,
                     slices: int, *, staged, scale: float | None, target: targets.GpuTarget,
                     initial: Initial | None, finished: tuple[Hook, int] | None, deferred: bool
                     ) -> merged.MergeLaunch | None:
    """The merge launch (`merged.MergeLaunch`) a step of the packed `query` rows takes over its walk's
    `slices` at `config` (`merge_branch`), as `attend` lays its operands out: one slice's outputs trimmed
    `[B, 1, Q, H, Dv]` and rows `[B, H, 1, Q]`, a split walk's padded `[B, S, Qp, H, Dvp]` and
    `[B, H, S, Qp]` (`attention_mosaic_forward.SplitOutput`), fp32, its columns at the dtype its bound
    walk staged its operands at, `staged` (its op's query's: an fp32 step's bf16 parts'); finished under
    `finished`'s output hook over its heads writing the query's dtype, from `initial`. None where it launches
    none."""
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
    stacked = jax.ShapeDtypeStruct((2, batch, heads, slices, rows), jnp.float32)
    output, out_heads = (NO_HOOK, None) if finished is None else finished
    spec = merge_spec(query, spans, hooks, scale=scale)
    return merged.merge_launch(spec, padded, stacked, queries=queries, width=value.shape[-1], initial=initial,
                               out_dtype=None if finished is None else query.dtype, out_heads=out_heads,
                               output=output)


def _stream_op(query, key, value, spans: KeySpans, hooks: Hooks | None, *, scale: float | None, table,
               sources, out_dtype, scales=None, splits: int = 1, chosen: Walk = WALKS["plain"],
               in_key: bool = False) -> tuple:
    """The op a packed call's launch of the walk `chosen` names runs, writing `out_dtype` (the query's where
    None) over `splits` slices (`in_key` its values' stream or the key's slot), and its bound arguments,
    deriving none."""
    masked = hooks is None or hooks.output.fn is None
    if out_dtype is not None:
        # A merge's slices (`Kept.OUTPUT`) keep each slice's state, a row of no mass the merge's to read
        # (`merged.merge_launch`'s `massless`): planned and launched as one op (`walked`'s pin).
        spans = dataclasses.replace(spans, excluded=True)
    op, args = attention_mosaic._forward_call(query, key, value, spans, hooks, scale=scale, natural=False,
                                              out_dtype=out_dtype, masked=masked, splits=splits, table=table,
                                              sources=sources, subtracted=True, scales=scales,
                                              scaled=chosen.scaled, bounded=chosen.bounded, in_key=in_key)
    return op, op.bind(*args, residuals=Kept.OUTPUT if out_dtype is not None else Kept.NONE, interpret=False)


def _certified_stream(op: attention_mosaic.MosaicForward, ba, target: targets.GpuTarget
                      ) -> attention_mosaic.Tiles | None:
    """The config a decode launch of `ba` runs, which its plan pins: the forward's own as certification holds
    it (`taken`: a pin, a tuned pick, else the first derived config whose kernels hold), at the key tile a
    decode step's few rows a key head stream at (`MosaicForward.streaming`), that tile certified in turn
    (`KernelOp._certified`): one that spills is refused, which `streaming`'s legality reads, so the launch
    offers its next tile, a held rung of it taken first, else `taken`'s config itself, uncertified here as a
    pick is. None where certification refuses every config."""
    config = op.taken(ba)
    if not isinstance(config, attention_mosaic.Tiles):
        return None

    # `op.streaming` steps down to `config` itself as its terminal offer: a pin or tuned pick is a measured
    # choice `_certified` leaves to its program's compile (`report.settled`), a derived one `taken` certified.
    first = op.streaming(ba, config, target)
    if first == config:
        return config
    found = op._certified(ba, first, offered=lambda: op.streaming(ba, config, target), decided=config)
    return found if isinstance(found, attention_mosaic.Tiles) else None


def _spec(query: jax.Array, spans: KeySpans, hooks: Hooks, *, scale: float | None) -> algebra.Forward:
    """The call's form as the template's forward builds it (`attention_mosaic_forward.folded_form`), its fold
    of raw products (`algebra.Forward.subtracted`): the units its finished rows' maxima are in
    (`algebra.finished_form`), which its merge takes."""
    spec, _ = folded_form(spans.form, spans.keys, ids=spans.query_ids is not None, dtype=query.dtype,
                          width=query.shape[3], scale=scale, natural=False, score_mod=hooks.score.fn,
                          subtracted=True, initial=hooks.initial is not None, excluded=spans.excluded)
    return algebra.finished_form(spec)


def planned(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
            scale: float | None = None, table: jax.Array | None = None, sources: jax.Array | None = None,
            scales: tuple[jax.Array, jax.Array] | None = None, in_key: bool = False, finished: bool = True
            ) -> tuple[Mapping[str, Plan] | None, jax.Array, KeySpans, Hooks]:
    """A decode step's work list as `attend` takes the step (its operands as `attend`'s): its query rows
    packed with their spans and initial state (`packed`), the hooks that read them, and the plan of each walk
    it launches (`launched`, `plan`), None where some walk derives none on the GPU. `attend` launches them; a
    cache's selector asks of the same step's operands whether they derive (`dew.nn.kv_cache._template_tiles`):
    one planning of one call. Its merges priced as the step's launch merges, a `finished` step's output or
    an unfinished one's state."""
    kv_heads = key.shape[2] if table is None else key.shape[0]
    rows, row_spans, initial = packed(query, spans, kv_heads, hooks.initial)
    group = query.shape[2] // kv_heads
    # A resumed state (`Initial.normalized`) the merge past a stateless walk takes as it is, its finish
    # the hook's, as a hook the walk's packed rows cannot read is.
    defer_merge = (initial is not None and initial.normalized) or (hooks.output.fn is not None and any(
        (param.axes == Kind.HEAD and group > 1) or param.axes == Kind.QUERY
        for param in hooks.output.sides))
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
            padded, stacked = out[:, None], jnp.stack([maximum[:, :, None], total[:, :, None]])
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
            state = algebra.merged_state(spec, padded, stacked[0], stacked[1], initial)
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
    """A decode step's work as `attend` launches it on `target` (for choosing between a dense and a paged
    cache): `rows` rows of `queries` query positions, `heads` query heads over `kv_heads` key heads
    `width` wide in `dtype`, over `keys` keys of a dense cache or, with `page_size`, of a paged pool's pages
    that long. Each Mosaic launch's work as its emission counts it (`emission.work_of`), the launches in
    sequence (their spans summed, their paths one after another), and a split step's native `merged_padded`
    launch from `merged.launch_work`
    (leaving unobserved XLA merge work unpriced); None where some launch's work its emission does not
    count."""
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
    # A step whose walks derive no config refuses as it traces (`_planned_step`).
    kernels = (equation for equation in programs.equations(traced.jaxpr)
               if equation.primitive in programs.NATIVE_KERNELS
               and NATURAL_NAME not in equation.params["name"])
    found = [emission.work_of(kernel) for kernel in kernels]
    launches = [each for each in found if each is not None]
    if not launches or len(launches) < len(found):
        # A launch whose work its emission does not count leaves the step's price unknown, never 0.
        return None
    merges: list[Work] = []
    for equation in programs.equations(traced.jaxpr):
        if equation.primitive is not merged.merged_padded_p:
            continue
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
    all_launches = launches + merges
    # The launches one after another: their counters summed, and the step's dependent path theirs added,
    # each launch's priced at its own rings (`cost.path`), in seconds (a launch's rings are its own: one
    # chain of the launches' copies would wait them through the shallowest), whatever in-kernel step the
    # part measured or did not.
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
    """A decode step's attention through the template: `query` `[B, T, H, D]` over `key` `[B, K, KV, D]` and
    `value` `[B, K, KV, Dv]` (`[R, K, KV, D]` with `sources`, batch row `b` reading key row `sources[b]`;
    or a paged cache's pools `[KV, P, page, D]` and their page table, `table`: each
    row's keys where it maps them), the keys `spans` `[B, T]` leaves each query under `hooks` (`packable`), as
    `attention.reference` computes it, `[B, T, H, Dv]` in the query's dtype: packed (`packed`), its keys
    sliced over the derived work list (`plan`) on the template's forward (`attention_mosaic.forward`'s
    `splits`), the slices merged with the initial state from their fp32 states (`merged.merged_split`),
    and unpacked. Its logits folded where the algebra folds them, the rows the
    fold's reach rewalks walked again natural over those rows alone, with no branch read on the host
    (`MosaicForward.masked`). A quantized cache's keys and values are its codes (int8 or an FP8)
    and `scales` their keys' and values' `[B, KV, K]` fp32 in each row's key order (a dense cache's
    head-major scales, a paged pool's gathered by its table), dequantized in the walk
    (`attention_mosaic.forward`'s `scales`). `bounds` holds each key's largest value magnitude,
    head-major as the scales are (`[R, KV, K]`, `[B, KV, K]` with no `sources`, a pool's `[KV, P, page]`): a
    cache's, which states it as it writes each key, so the call launches the walk its rows need, unscaled
    unless some row can pass fp32's largest (`algebra.bounded_past`, as a training call's `may_scale`),
    reading no value to choose it; given none, the call takes each key's from the values it reads, one pass
    over them (a quantized cache's codes times their scales), avoiding the extra rescaling work of the
    unchosen scaled walk (`MosaicForward.cached`). The prologues are taken
    as XLA's program before the launch; a paged or quantized cache's keys none (its pages and codes hold
    them under their prologue, taken as they were cached). A caller whose dense keys already hold their
    prologue passes none. Not `finished`, the step's rows' state in place of their output, the softmax over
    its keys and its initial state as its output, total and natural maximum (`Initial.normalized`, `[B, H,
    T]` and `[B, H, T, Dv]` fp32, `resumable`): another decode step over other keys that takes it as its
    initial state (`Hooks.initial`) merges the two past its own walk (kernel-templates.md §A rows 19 and 63:
    a window's walk merged with a sparse part's)."""
    return _planned_step(query, key, value, spans, hooks, scale=scale, interpret=interpret, table=table,
                         sources=sources, scales=scales, bounds=bounds, finished=finished, in_key=in_key)[0]()


def resumable(spec: algebra.Forward, state: algebra.Partial) -> algebra.Partial:
    """A finished state (`algebra.finished_merged`'s: its output normalized, its maximum in `spec`'s units)
    as a call's initial state takes it, normalized (`Initial.normalized`): its output, total and natural
    maximum, a state of no mass the walk's start, which adds nothing to a merge. Its numerator, the output
    times its total, passes fp32's range where the output nears its largest (2^127 over two keys): held so,
    two finite outputs resumed as one (2^127 and 1.5 x 2^127 each +inf), a power of two taken off it lost a
    small channel beside a large one, and one folded into its maximum lost its mass beside another slice's."""
    held = means.holding(state.total)
    return algebra.Partial(state.acc, jnp.where(held, spec.naturalized(state.m), algebra.LEAST), state.total)


def _held(leaf: jax.Array, table: jax.Array | None, sources: jax.Array | None) -> jax.Array:
    """Each call row's keys' entries of a head-major per-key `leaf` (`[R, KV, K]`, `[B, KV, K]`, or a pool's
    `[KV, P, page]`), `[B, KV, K]`, as the row reads its keys: by its source row, or its table's pages. An
    unwritten key's bound is 0, and a key past a row's span counts too, which only raises its bound."""
    if table is not None:
        return jnp.moveaxis(leaf[:, table].reshape(leaf.shape[0], table.shape[0], -1), 0, 1)
    return leaf if sources is None else leaf[sources]


def _largest(value: jax.Array, table: jax.Array | None, sources: jax.Array | None,
             scales: tuple[jax.Array, jax.Array] | None) -> jax.Array:
    """Each call row's keys' largest value magnitudes, `[B, KV, K]`, from the values it reads (`attend`'s
    `value`, by its source rows or its table's pages): a quantized cache's codes' times their scales, which
    a dense cache holds by its storage rows and a paged call in its rows' key order (`attend`'s `scales`)."""
    magnitudes = jnp.max(jnp.abs(value.astype(jnp.float32)), axis=-1)
    # A dense cache's `[R, K, KV]` head-major as its leaves are; a pool's `[KV, P, page]` is.
    largest = _held(magnitudes if table is not None else jnp.moveaxis(magnitudes, 1, 2), table, sources)
    if scales is None:
        return largest
    value_scale = scales[1] if table is not None else _held(scales[1], None, sources)
    return largest * jnp.abs(value_scale.astype(jnp.float32))
