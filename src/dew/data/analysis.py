"""What a pipeline's stages mean, analyzed once before anything reads them.

`_analyzed` walks a pipeline once and returns `_Lowering`: whether its order
is cut into shares at the read or kept global and cut just before batching,
where its cache and interleave stand, the eager stages a memory read runs
over the whole source, where its order repeats, the canonical order a
resume checks, and whether the order ever ends, with the same for each
corpus it mixes. The same walk (`_checked`) refuses, where it stands, any
stage no lowering takes. The memory executor (`dew.data.materialize`), the
Grain lowering (`dew.data.lowering`) and the plan `compile` saves read this
analysis instead of deriving it again.

The stage facts they share are here too: a pipeline's corpora and steps, a
step's identity and the manifest a plan or a cache's fill records
(`_manifest`), which stages draw from the record rng, which drop or make
rows, which a cache can hold (`_cacheable`), and which run inside a cache's or
a shard's reader. `_capabilities` and `_preferred_read` ask a run's sources
which reads they support and which they prefer.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import inspect
import itertools
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Literal, get_args

import grain.python as pygrain
import numpy as np

from dew._records import JSON, json_value, record
from dew.data.compilation import once
from dew.data.completion import cuts
from dew.data.pipeline import (
    TOKEN_FIELDS,
    Artifact,
    Batched,
    BatchStage,
    Bound,
    Combined,
    Concatenated,
    Configured,
    Expansion,
    External,
    Filter,
    FlatMap,
    Interleave,
    Limit,
    Map,
    MapBatch,
    MapWithIndex,
    MarkConsumed,
    MarkCounted,
    Measure,
    Mixture,
    Native,
    Pack,
    Phases,
    Pipeline,
    Prefetch,
    RandomMap,
    Repeat,
    Shuffle,
    Slice,
    Stage,
    TokenBudget,
    TokenSplit,
    Volatile,
    Windows,
    Workers,
    _declares_rejects,
    chains,
    children,
    examples_bound,
    record_stage,
    runs,
    with_children,
)
from dew.data.plan import (
    Manifest,
    StepIdentity,
    _changed,
    _semantic,
    identified,
    streams_parquet,
    structured,
)
from dew.data.sources.base import (
    READS,
    SAME_ROWS,
    Read,
    Source,
    View,
    _consumed,
    asked,
    beneath,
    counted_field,
    materialized,
    memory_records,
)
from dew.data.sources.memory import Memory
from dew.data.sources.provisioning import provisioner
from dew.data.steps.text import ValidTargets, weighed_field

if TYPE_CHECKING:
    from dew.data.generation import Generation

_STAGES = get_args(Stage.__value__)


def _store(source: Source) -> Source:
    """The store under the views whose rows are its own, or some of them (`SAME_ROWS`): holdouts,
    a compile's pinned read, a decision table."""
    *_, store = beneath(source, SAME_ROWS)
    return store


@once
def _opened(store: Source) -> set[int]:
    """The stores a whole read of `store` opens, by identity: those its fields hold (a concatenation's, a
    view's source), each in turn, else itself (`dew.data.compile._pin_sources` reads apart only stores no
    other read opens)."""
    if type(store) is Memory:
        return {id(store)}  # Its tuple of example records is not a collection of child stores.
    held = [] if not dataclasses.is_dataclass(store) else [
        each for field in dataclasses.fields(store) for value in [getattr(store, field.name)]
        for each in (value if isinstance(value, tuple) else (value,)) if isinstance(each, Source)]
    return set().union(*map(_opened, held)) if held else {id(store)}


def _in_memory(source: Source) -> bool:
    """Whether a source holds its records in memory (`Memory`), itself or
    through the sources that wrap it."""
    return isinstance(_store(source), Memory)


@dataclasses.dataclass(frozen=True)
class Measuring:
    """A fact a configured step measures (`Configured.measures`) and the stages before it, which
    make the records it reads from the store's."""

    measure: Measure
    before: tuple[Stage, ...]


def _stated(source: Source, read: Read, measuring: Sequence[Measuring] = ()) -> Mapping[str, object] | None:
    """Pin this view's facts after reading its rows; measure transformed prefixes below its holdouts."""
    from dew.data.holdout import SelectedGeneration
    from dew.data.lowering import prepared_rows

    if read != "memory":
        return source.metadata() if measuring else None
    memory_records(source)  # Some stores infer facts during the read.
    metadata = source.metadata()
    if not measuring:
        return metadata
    store = _store(source)
    rows = memory_records(store.whole if isinstance(store, SelectedGeneration) else store)
    return {**metadata, **{need.measure.fact: need.measure(prepared_rows(rows, need.before))
                         for need in measuring}}


def _measures(stages: Sequence[Stage]) -> tuple[Measuring, ...]:
    """The facts the configured steps among `stages` measure (`Configured.measures`), each once,
    with the stages before each."""
    found: dict[str, Measuring] = {}
    for index, stage in enumerate(stages):
        if isinstance(stage, Configured) and stage.measures is not None:
            found.setdefault(stage.measures.fact, Measuring(stage.measures, tuple(stages[:index])))
    return tuple(found.values())


def _prefix_manifest(source: Source, prefix: Sequence[Stage], read: Read) -> Manifest:
    """The manifest of what a cache after `prefix` over `source` holds, as a
    publication records it (`dew.data.compile.publish`): the source as `read`
    consumes it, and the configured steps bound to the facts it states."""
    consumed = _consumed(source, read)
    pipeline = Pipeline(consumed, tuple(prefix))
    if any(isinstance(stage, Configured) for stage in prefix):
        held = _stated(consumed, read, _measures(prefix))
        stated = consumed.metadata() if held is None else held
        pipeline = _configured(pipeline, stated, stated=stated)
    return _cache_manifest(consumed, pipeline.stages, read)


def _in_place(generation: Generation, source: Source | Combined,
              prefix: Sequence[Stage]) -> tuple[Source | None, tuple[str, ...]]:
    """The rows of `generation` in place of `prefix` over `source`, or None
    and the fields of its manifest that differ: in place of the source it
    was published from, `source` itself or one its holdout selections select
    from, read as it was filled; under selections above that source, the
    rows of the inputs they keep, each picked from that source as it is
    uncached (`SelectedGeneration`), where no step before the cache reads its
    record's index (which the selections number otherwise than that source)
    and a records holdout numbers that source's inputs as the fill did (by
    index, or by a stream that reads them in index order). Its rows are its
    source, steps, tokenizers and fill (`Manifest.semantic`); the code and
    machine that filled it (`Manifest.environment`) do not change them. A
    step bound to the whole run's facts (scope='run') binds to another run's
    facts in a generation than in this run, and a step no cache can key
    (`_keyed`) is in no generation's prefix, so no generation stands for
    either."""
    from dew.data.holdout import RecordSlice, SelectedGeneration, selecting

    dependency = record(generation.manifest["dependency"], "generation dependency")
    fill = record(dependency.get("fill", {}), "generation fill")
    if fill.get("read") not in READS:
        return None, ("fill",)
    read = READS[READS.index(fill["read"])]
    published = dependency.get("source")
    found = None if isinstance(source, Combined) else next(
        ((above, candidate) for above, candidate in selecting(source)
         if json_value(_consumed(candidate, read).fingerprint(), "source") == published), None)
    if found is None:
        return None, ("source",)
    selections, stored = found
    unkeyed = [_identity(stage).name for stage in prefix if not _keyed(stage)
               or (isinstance(stage, Configured) and stage.scope == "run")]
    if unkeyed:
        return None, (f"steps ({', '.join(unkeyed)} bind to one run's facts or have no "
                      "identity='name@version', which no generation holds)",)
    changes = _changed(_semantic(dependency), _prefix_manifest(stored, prefix, read).semantic())
    if changes:
        return None, changes
    if not selections:
        return generation.source(), ()
    if any(isinstance(stage, MapWithIndex) for stage in prefix):
        raise ValueError(
            f"a step before generation {generation.url} reads its record's index, which the holdout written "
            "before the cache numbers otherwise than the source the generation was published from; cache "
            "the part with a Cache(url), which fills from the part's own records")
    placed = _consumed(stored, read)
    # The fill numbered its inputs by their place where it read them in memory or by index, else by
    # its stream (`_source_ids`).
    placing: Read = ("streamed" if read == "streamed"
                     else "indexed" if placed.supports("indexed") else "memory")
    if (placing == "streamed" and any(isinstance(selection, RecordSlice) for selection in selections)
            and not placed.manifest().index_ordered):
        raise ValueError(
            f"a records holdout numbers its inputs by index, and generation {generation.url} numbers them by "
            f"the shards a stream of {placed.describe()} read, which it doesn't state is the index order; "
            "publish it from a memory read, or an indexed one (provision=True)")
    return SelectedGeneration(generation, selections, placed, placing), ()


def _standing_in(generation: Generation, pipeline: Pipeline, source: Source | Combined,
                 prefix: Sequence[Stage]) -> Source:
    """The rows of `generation` in place of `prefix` over `source`
    (`_in_place`). A generation holding other rows than the steps before it
    make is refused, naming what differs."""
    replacement, changed = _in_place(generation, source, prefix)
    if replacement is None:
        raise ValueError(
            f"generation {generation.url} does not hold the rows the steps before it in {_name(pipeline)} "
            f"make: their {', '.join(changed)} differ; cache it after the source and steps it was published "
            "from, or read it as a source of its own (`Pipeline(generation.source())`)"
        )
    return replacement


def _promoted(pipeline: Pipeline) -> Pipeline:
    """The pipeline as the run reads it. Each published generation it caches
    is read as a source, in place of the steps the generation already ran
    (`_standing_in`), with its published packing in place of the pack stage
    that follows it. A first-fit pack of tokens alone directly on a source that reads its
    documents by index and states their lengths reads that source's planned windows
    (`PackedSource.planned`), by the plan a published generation stores, so
    the windows are indexed and the order is global in every read; a chunk
    step that cuts documents as the plan does (`chunks_for`) may come between,
    and the plan then cuts them, which it otherwise refuses. A source read
    only as a stream, such as one filtered by a predicate, is packed as its
    rows arrive, and so are documents counted by a role or a pad id (`_ruled`),
    whose windows a plan of their lengths does not count."""
    from dew.data.generation import Generation, _GenerationSource
    from dew.data.sources.tokens import TokenFiles
    from dew.data.steps.windows import WindowSource

    def cutting(stages: Sequence[Stage]) -> int | None:
        """The overlap of a chunk step that cuts documents as the pack after it plans them
        (`chunks_for`), or None where none comes first."""
        if len(stages) > 1 and isinstance(stages[0], FlatMap) and isinstance(stages[1], Pack):
            # The packer imported where a pack is promoted: a chain that packs nothing imports none.
            from dew.data.packing import chunks_for

            return chunks_for(stages[0].step, stages[1])
        return None

    pipeline = with_children(pipeline, _promoted)
    source, stages = pipeline.source, pipeline.stages
    for index, stage in enumerate(stages):
        if isinstance(stage, Artifact) and isinstance(stage.cache, Generation):
            # The views of the inputs written before the generation read its rows as they read the
            # inputs, where it holds one row for each input, in their order (`_one_to_one`).
            views = tuple(earlier for earlier in stages[:index] if isinstance(earlier, _VIEWS))
            if views and not _one_to_one(stages[:index]):
                raise ValueError(
                    f"generation {stage.cache.url} holds the rows its steps kept, not one for each input, "
                    f"so the views written before it in {_name(pipeline)} can't read it by input; give "
                    "the cache that published it, Cache(url), which reads each input's rows")
            source = _standing_in(stage.cache, pipeline, source, stages[:index])
            stages = (*views, *stages[index + 1 :])
            plans = record(stage.cache.manifest.get("plan", {}), "published plans")
            overlap = cutting(stages)
            at = int(overlap is not None)
            packing = stages[at] if len(stages) > at else None
            # A published plan cuts a document as a window-long chunk step without overlap does, but places
            # an empty document, which a chunk step after the generation drops (`chunk_table`): under a
            # chunk step, a plan stands in only for a generation holding none, as its lengths state, and a
            # best-fit plan, which places documents whole, never; elsewhere that step runs as written (rows
            # 9053, 10736).
            if isinstance(source, _GenerationSource) and isinstance(packing, Pack):
                # The packer imported where a published generation is packed.
                from dew.data.packing import PackedSource, plan_name

                if (plan_name(packing, "accepted") in plans and overlap in (None, 0)
                        and (overlap is None or (packing.policy != "best-fit" and _none_empty(source)))
                        and not _ruled(source)):
                    source = PackedSource.published(source, stage.cache, packing, chunked=overlap is not None)
                    stages = stages[at + 1 :]
            break
    overlap = cutting(stages)
    at = int(overlap is not None)
    pack = stages[at] if len(stages) > at else None
    if (
        isinstance(pack, Pack)
        # A best-fit pack of whole documents planned as a first-fit one is (`placement.BestFit`), one
        # placement whatever reads it, grain's packer its test's oracle alone (row 10737).
        and (pack.policy == "first-fit" or (pack.policy == "best-fit" and overlap is None))
        and not pack.along
        and not isinstance(source, Combined)
        and source.supports("indexed")
        and source.lengths() is not None
        and not _ruled(source)
    ):
        from dew.data.packing import PackedSource

        source, stages = PackedSource.planned(source, pack, overlap=overlap), stages[at + 1 :]
    first = stages[0] if stages else None
    if isinstance(first, Windows) and first.fields == TOKEN_FIELDS and isinstance(source, TokenFiles):
        # A token store's own stream, cut where the windows are written: read by index.
        stride = first.seq_len if first.stride is None else first.stride
        source, stages = WindowSource(source, source.tokens, first.seq_len, stride), stages[1:]
    return pipeline if source is pipeline.source and stages is pipeline.stages else dataclasses.replace(
        pipeline, source=source, stages=stages)


def _none_empty(source: Source) -> bool:
    """Whether every document `source` holds has a token, as its lengths state (`Source.lengths`): False
    where they state none."""
    lengths = source.lengths()
    return lengths is not None and bool(np.all(np.asarray(lengths) > 0))


def _ruled(source: Source) -> bool:
    """Whether `source`'s documents may have been counted by a role or a pad id (`CountRule`), whose
    windows that rule counts and a plan of document lengths, counting every target, does not. A
    store certifies the rules its rows were counted by (`count_rules`): a generation and an export
    write them, a store held in memory reads them off its rows, a token store's spans hold none,
    and a store made of others gathers theirs. A store that certifies none may hold any, and its
    rows are counted as they arrive."""
    stated = source.metadata()
    return "count_rules" not in stated or bool(stated["count_rules"])


def _preferred_read(pipelines: Sequence[Pipeline], *, provision: bool) -> Read:
    """The read a run of `pipelines` takes when it states none, decided here
    once for compile, a held pass and an export.

    Each store the run reads, after its published generations are promoted,
    prefers memory for records held in memory (`Memory`, through any source
    that wraps one), indexed for a store that reads by index or can provision
    only that read, and streamed otherwise, and a mixture takes the least eager
    of its corpora's preferences. The run reads by the first read, from that preference toward
    the more eager ones, that it can take.

    A source that cannot take the preferred read until it is provisioned
    stops the walk there, so the preparation refuses it and names
    provisioning: a token store without its length index prefers a stream it
    cannot read, and provision=True builds the index rather than reading the
    store whole into memory. Past the preference, where the stages need a
    more eager read than the sources prefer, a read a source takes only once
    provisioned is passed over: JSON lines with a token split, which needs a
    finite indexed order, and a CSV with a records= holdout, which cannot be
    streamed, read into memory when they have no index. When no read is
    left, the preference stands, and the preparation refuses it with its own
    remedy.
    """
    promoted = tuple(_promoted(pipeline) for pipeline in pipelines)
    chosen: list[Read] = []
    for source in (source for pipeline in promoted for _, source in _leaves(pipeline)):
        source = _store(source)
        if _in_memory(source):
            chosen.append("memory")
        else:
            indexed = source.supports("indexed") or (
                not source.supports("streamed") and provisioner(source, "streamed") is None
                and provisioner(source, "indexed") is not None
            )
            chosen.append("indexed" if indexed else "streamed")
    preferred = READS.index(max(chosen, key=READS.index))
    for read in READS[preferred::-1]:
        missing = _unsupported(promoted, read)
        provisionable = all(provisioner(source, read) is not None for source in missing)
        if read == READS[preferred] and missing and provisionable and not provision:
            return read
        if (not missing or (provision and provisionable)) and _lowers(promoted, read):
            return read
    return READS[preferred]


def _lowers(pipelines: Sequence[Pipeline], read: Read) -> bool:
    """Whether the analysis lowers every stage of `pipelines` at `read`, the
    first as the run trains it and the rest as scored branches. Its refusals
    are the one statement of what a read takes, so this asks them and states
    none of its own."""
    try:
        for index, pipeline in enumerate(pipelines):
            _analyzed(pipeline, read, validation=index > 0)
    except ValueError:
        return False
    return True


def _unsupported(pipelines: Sequence[Pipeline], read: Read) -> list[Source]:
    """The sources under `pipelines` that cannot take `read`, asked together."""
    sources = list({id(source): source for branch in pipelines for _, source in _leaves(branch)}.values())
    if len(sources) < 2:
        return [source for source in sources if not source.supports(read)]
    with ThreadPoolExecutor(max_workers=min(8, len(sources))) as readers:
        supported = readers.map(lambda source: source.supports(read), sources)
        return [source for source, ok in zip(sources, supported, strict=True) if not ok]


def _at(stages: Sequence[Stage], kinds: type | tuple[type, ...]) -> int | None:
    """The index of the first of `stages` that is one of `kinds`, if any."""
    return next((index for index, stage in enumerate(stages) if isinstance(stage, kinds)), None)


def _until(stages: Sequence[Stage], kinds: type | tuple[type, ...]) -> int:
    """How many of `stages` come before the first one of `kinds`."""
    at = _at(stages, kinds)
    return len(stages) if at is None else at


def _leaves(pipeline: Pipeline) -> Iterator[tuple[Pipeline, Source]]:
    """Each corpus under a pipeline's mixtures and phases, with the source it reads."""
    return ((chain, chain.source) for chain in chains(pipeline)
            if not isinstance(chain.source, Combined))


def position_span(stages: Sequence[Stage], carry: bool, *, global_layout: bool = True
                  ) -> tuple[int, int, int]:
    """Last indexed map, last composite row to number for a parent, and last consumer of root positions."""
    last = max((i for i, stage in enumerate(stages) if isinstance(stage, MapWithIndex)), default=-1)
    layout = max((i for i, stage in enumerate(stages) if isinstance(stage, (Pack, Windows, Batched, Native))),
                 default=-1) if carry else -1
    if layout >= 0 and not global_layout:
        raise ValueError("indexed map over a member layout needs one global order; number the rows "
                         "before the layout or form the member windows in memory")
    return len(stages) if carry else last, layout, len(stages) if carry and layout < 0 else last


def positioned_leaves(pipeline: Pipeline, carry: bool = False) -> Iterator[tuple[Pipeline, Source, bool]]:
    """The source manifests a read uses, including positions read above a mix."""
    positioned = position_span(pipeline.stages, carry)[2] >= 0
    if isinstance(pipeline.source, Combined):
        for child in children(pipeline):
            yield from positioned_leaves(child, positioned)
    else:
        yield pipeline, pipeline.source, positioned


def _steps(pipeline: Pipeline) -> Iterator[Stage]:
    """Every stage of a pipeline's tree, each corpus's before the chain that mixes them (`chains`)."""
    return (stage for chain in chains(pipeline) for stage in chain.stages)


def _name(pipeline: Pipeline) -> str:
    return _called(pipeline, lambda source: source.describe())


def _label(pipeline: Pipeline) -> str:
    """The short name a corpus's metrics go by: the one it was given (`named`), else its store's
    (`Source.label`); its identity (`_name`) stays the plan's and the saved position's."""
    return _called(pipeline, lambda source: source.label())


def _called(pipeline: Pipeline, store: Callable[[Source], str]) -> str:
    """The name `pipeline` was given (`named`), a mixture's, a concatenation's (its members' in order, as
    a store of stores goes by its stores'), or what `store` calls its store."""
    if pipeline.name is not None:
        return pipeline.name
    source = pipeline.source
    if isinstance(source, Concatenated):
        return "concat[" + ",".join(_called(child, store) for child in source.pipelines) + "]"
    return "mixture" if isinstance(source, Combined) else store(source)


def _members(pipelines: Sequence[Pipeline]) -> list[str]:
    """The names a mixture's members go by, for their draws and in its plan: the one each was given
    (`Pipeline.named`, as `name:<name>`), else its place among the members given none (`place:0`,
    `place:1`, ...), which no mount, read or preparation of its source changes; the two kinds never
    meet, whatever a name holds. A member keeps its draws and its place across a member joining or
    leaving by its name; one without keeps them while no other unnamed member joins or leaves ahead
    of it."""
    unnamed = itertools.count()
    return [f"name:{pipeline.name}" if pipeline.name is not None else f"place:{next(unnamed)}"
            for pipeline in pipelines]


def _member_keys(members: Sequence[str]) -> tuple[str, ...]:
    """Each mixture member's key: the name it goes by (`_members`), as the plan's order records it
    for every read alike, with its place among the members of that name, so two such members are
    apart. A member's draws and its saved position are keyed by it, so adding or removing another
    member leaves them as they were. Keyed once for a mixture's members (`_keys_of`): each member's read
    asks its own, so a mixture of a thousand members keyed them a million times (row 7840)."""
    return _keys_of(tuple(members))


@functools.lru_cache(maxsize=64)
def _keys_of(members: tuple[str, ...]) -> tuple[str, ...]:
    seen: collections.Counter[str] = collections.Counter()
    keys = []
    for name in members:
        keys.append(f"{seen[name]}:{name}")
        seen[name] += 1
    return tuple(keys)


def same_stage(made: Stage, held: Stage) -> bool:
    """Whether two stages are one: the same kind, running the same step, and equal in every other field
    (a map's `rejects`, a filter's reason, a batch's size). Their steps are the same where a plan's
    identity states them wholly and alike (`StepIdentity.exact`: a function a module names, a frozen
    step by its fields), or they are equal as values; a step a plan names by its kind alone (a partial,
    a closure) is the same only as the same object. A plan's identity names what a stage runs, and two
    kinds of stage may run one step (a map and a filter over one function), so it alone does not say a
    stage is the one a call made."""
    stated = _identity(made)
    if type(made) is not type(held) or stated != _identity(held):
        return False
    ran_made, ran_held = runs(made), runs(held)
    if ran_made is None or ran_held is None or not dataclasses.is_dataclass(made):
        return made == held
    return all((stated.exact and getattr(made, field.name) is ran_made.step
                and getattr(held, field.name) is ran_held.step)
               or getattr(made, field.name) == getattr(held, field.name)
               for field in dataclasses.fields(made))


def _described(config: str) -> JSON:
    """A step's configuration as a structured plan nests it: its structure where it is one (`structured`),
    the name it is given otherwise (a function's, a declared identity)."""
    try:
        return json_value(json.loads(config), "configuration")
    except ValueError:
        return config


def _identity(stage: Stage, *, cache: bool = False) -> StepIdentity:
    """What a stage runs, as the plan's manifest and a cache's key record it,
    refused for a cache's key where none can key it (`StepIdentity.of`). A
    cache stage is its kind alone. The plan names the rows a cache serves by
    their key (`Cache.reference`), and where the cache lives is no part of
    the data, so a run resumes against the same rows cached anywhere. A step
    a `Configured` stage resolved names its factory by what it computes and
    carries the factory's modules after its own."""
    if isinstance(stage, Artifact):
        return StepIdentity(f"dew.data.cache.{type(stage.cache).__name__}", "", exact=True)
    ran = runs(stage)
    if ran is None:
        return StepIdentity.of(stage)
    identity = StepIdentity.of(ran.step, ran.identity, cache=cache, handed=ran.handed)
    if ran.configured is not None:
        bound = ran.configured
        factory = _identity(bound.step)

        binding = {"factory": factory.semantic(), "scope": bound.step.scope, "values": bound.values}
        identity = identity.composed(
            factory, json.dumps({"step": _described(identity.config), "configured": binding}, sort_keys=True))
    if isinstance(stage, Batched):
        # The group size and whether the rows keep their count decide what a resume reads.
        shape = f"[batched {stage.size}, {'same rows' if stage.same_rows else 'any rows'}]"
        grouped = json.dumps({"step": _described(identity.config),
                              "batched": {"size": stage.size, "same_rows": stage.same_rows}}, sort_keys=True)
        identity = dataclasses.replace(identity, name=identity.name + shape, config=grouped)
    return identity


def _configured(
    pipeline: Pipeline,
    shared: Mapping[str, object],
    scope: Literal["source", "run"] | None = None,
    *,
    stated: Mapping[str, object] | None = None,
) -> Pipeline:
    """`pipeline` with its configured steps bound: a source-scoped one to the facts its source
    states, or `stated` (what `_stated` reads of it, measured facts included), a run-scoped one to
    the run's (`shared`)."""
    pipeline = with_children(pipeline, functools.partial(_configured, shared=shared, scope=scope))
    source = pipeline.source
    local = shared if isinstance(source, Combined) else stated
    changed: list[Stage] | None = None
    for at, stage in enumerate(pipeline.stages):
        if not isinstance(stage, Configured) or (scope is not None and stage.scope != scope):
            continue
        if local is None and not isinstance(source, Combined) and stage.scope == "source":
            local = source.metadata()
        metadata = shared if stage.scope == "run" or local is None else local
        missing = sorted(set(stage.needs) - metadata.keys())
        if missing:
            raise ValueError(
                f"{_name(pipeline)} step {_identity(stage).name} needs metadata {missing}; "
                "provide producer metadata, the step's settings or read='memory'"
            )
        if changed is None:
            changed = list(pipeline.stages)
        changed[at] = _bind(stage, metadata)
    return pipeline if changed is None else dataclasses.replace(pipeline, stages=tuple(changed))


def _bind(stage: Configured, metadata: Mapping[str, object]) -> Map | RandomMap | FlatMap | MapWithIndex:
    """The record step `stage` resolves to from the facts `metadata` states."""
    binding = Bound(stage, {key: metadata[key] for key in stage.needs})
    resolved = stage.factory(metadata)
    if isinstance(resolved, pygrain.RandomMapTransform) != stage.random:
        raise ValueError(f"Configured {_identity(stage).name} random={stage.random} disagrees with its step")
    if isinstance(resolved, Expansion) != stage.expands:
        raise ValueError(f"Configured {_identity(stage).name} expands={stage.expands} disagrees with its "
                         "step")
    if stage.one_to_one and (isinstance(resolved, Expansion) or _declares_rejects(resolved)):
        raise ValueError(f"Configured {_identity(stage).name} states one_to_one=True and binds to a step "
                         "that drops or expands records")
    bound = record_stage(resolved, configured=binding)
    # An objective's expansion keeps the mark its configured step carried (`Configured.examples`).
    return dataclasses.replace(bound, examples=True) if stage.examples else bound


def _keyed(stage: Stage) -> bool:
    """Whether a cache can key what `stage` runs (`StepIdentity.keyable`):
    the step `runs` gives, and a configured one's factory beside it. A cache
    prefix is refused by it (`_in_place`, `_cacheable`), where a configured
    factory's own identity is no cache key of its own."""
    ran = runs(stage)
    if ran is None:
        return True
    function = inspect.isfunction(ran.step)
    external = not (ran.step if function else type(ran.step)).__module__.startswith("dew.")
    identity = StepIdentity.of(ran.step, ran.identity, handed=ran.handed)
    keyable = identity.keyable(function=function, external=external)
    return keyable and (ran.configured is None or _keyed(ran.configured.step))


def _manifest(
    snapshot: Mapping[str, object],
    sources: Sequence[Source],
    steps: Sequence[StepIdentity],
    *,
    fill: Mapping[str, object] | None = None,
) -> Manifest:
    """The manifest of the rows `sources` hold, named by `snapshot`, through
    `steps`. A source a memory read made
    (`materialized`) names the steps it already ran by what they compute; their modules join the environment
    here, and the manifest holds which of `sources` they are, each by its place and the memory reads around
    its store (`Manifest.made`), what a plan's reader reads its facts by."""
    ran = tuple(_identity(stage) for source in sources for stage in _written(source, ()))
    made = {place: reads for place, source in enumerate(sources)
            if (reads := sum(1 for _ in beneath(source, ("materialized",))) - 1)}
    return Manifest.of(snapshot, steps, ran=ran, fill=fill, made=made)


def _cache_manifest(source: Source, prefix: Sequence[Stage], read: Read) -> Manifest:
    """The key of a cache of `prefix` over `source`: the source's content and
    the record steps, without the views of its inputs (`_VIEWS`), which order or select what it holds and
    make none of it. A store given no name states no content (`Manifest.exact`), and its cache would serve
    any other's rows."""
    manifest = _cache_key(source, prefix, read)
    if manifest is None:
        raise ValueError(f"a cache keys its store's content, which {source.describe()} doesn't "
                         "state: name it (from_grain(..., identity=), from_iter(..., identity=), "
                         "from_torch(..., identity=), or a TFDS decoder's function by its identity "
                         "attribute, 'name@version')")
    return manifest


def _cache_key(source: Source, prefix: Sequence[Stage], read: Read) -> Manifest | None:
    """`_cache_manifest`, or None where `source` states no content of its own to key. A stream's fill
    numbers its rows by its shards, which a Parquet store's are its files (`shards`)."""
    stated = source.fingerprint()
    if not identified(json_value(stated, "source")):
        return None
    return _manifest(
        stated,
        (source,),
        tuple(_identity(stage, cache=True) for stage in _cache_steps(prefix)),
        fill={"read": read, "row_ids": "sharded" if read == "streamed" else "indexed",
              **({"shards": "files"} if read == "streamed"
                 and streams_parquet(json_value(stated, "source")) else {})},
    )


_EAGER = (Map, MapWithIndex, Filter, FlatMap, Pack, Windows, TokenSplit)
"""The stages a memory read runs over the whole source before the first other stage."""


def _held_bound(stages: Sequence[Stage], at: int) -> int:
    """The stages of a bound in examples standing at `at` before a pack a memory read runs over its whole
    source, or a layout a shuffle draws after (`_drawn_cut`) (`dew.data.bounds._bounded`: a repeat without
    a count where it reads on, its limit and its marks): the memory read runs them as it holds the rest,
    the source examples cycled to the limit and marked before the layout lays them out, so its windows
    carry the examples they consume. None (0) where no such bound stands there."""
    first = stages[at] if at < len(stages) else None
    repeats = int(isinstance(first, Repeat) and first.epochs is None)
    bound = stages[at + repeats:at + repeats + 3]
    marked = (len(bound) == 3 and isinstance(bound[0], Limit) and isinstance(bound[1], Map)
              and isinstance(bound[1].step, MarkConsumed) and not isinstance(bound[1].step, MarkCounted)
              and (isinstance(bound[2], Pack) or _drawn_cut(stages, at + repeats + 2)))
    return repeats + 2 if marked else 0


def _drawn_cut(stages: Sequence[Stage], at: int) -> bool:
    """Whether the stage at `at` lays its examples across windows (`completion.cuts`) and a shuffle draws
    the windows after it, before the batch: where a bound in examples stands before such a layout, a
    memory read holds the bound and each share lays its own examples, so each example's windows are one
    share's, whose shuffle releases its count once it draws them all (`dew.data.completion`)."""
    if at >= len(stages) or not cuts((stages[at],)):
        return False
    batched = _until(stages, (BatchStage, TokenBudget))
    return any(isinstance(stage, Shuffle) for stage in stages[at + 1:batched])


_LOCAL = (Map, MapWithIndex, Filter, FlatMap)
"""The deterministic record steps that run before a cache or an interleave,
inside the reader of each input or shard."""

_ROOTED = (*_LOCAL, Configured, Artifact, Interleave, Shuffle, Pack, Windows, Prefetch, Workers)
"""The stages a streamed read's repeat can move before, to its root: none
counts the rows or draws from the record rng, so they read one continuous
stream whose shards reshuffle each epoch."""


_VIEWS = (Shuffle, Repeat, Slice, Limit)
"""The stages that order or select a source's inputs and change none: a cache keyed by each input's
place in its source holds what the record steps make of it whatever view reads it, so these may
stand before a cache (`_cache_view`) and are no part of its key (`_cache_manifest`)."""


def _cache_steps(prefix: Sequence[Stage]) -> tuple[Stage, ...]:
    """What a cache after `prefix` holds and is keyed by: the record steps written before it, without
    the views of its inputs (`_VIEWS`), which every read applies to the inputs (`_Build.viewed`)."""
    return tuple(stage for stage in prefix if not isinstance(stage, _VIEWS))


def _cache_view(stages: Sequence[Stage]) -> str | None:
    """Why a cache after `stages` cannot hold what they make of each input, or None where it can: its
    stages are deterministic record steps and views of the inputs (`_VIEWS`), and a step before a
    view keeps one record for each input, so a view of the inputs reads what the written chain
    does (a record dropped, kept twice or replaced by pieces before a view would change which
    inputs the view orders)."""
    last = max((index for index, stage in enumerate(stages) if isinstance(stage, _VIEWS)), default=-1)
    for index, stage in enumerate(stages):
        if isinstance(stage, _VIEWS):
            continue
        if not _cacheable(stage):
            return f"{type(stage).__name__} is no deterministic record step a cache can key"
        if index < last and (_drops(stage) or isinstance(stage, FlatMap)):
            view = type(stages[last]).__name__
            return (f"{type(stage).__name__} before {view} drops or expands records, so the view orders "
                    "other rows than the source's inputs (expansions and drops before a view: roadmap 803b)")
    return None


def _cacheable(stage: Stage) -> bool:
    """Whether a cache can hold what `stage` makes: a deterministic record
    step, or a configured one, which binds to such a step, that a cache can
    key (`_keyed`)."""
    return isinstance(stage, (*_LOCAL, Configured)) and not _random(stage) and _keyed(stage)


def _one_to_one(stages: Sequence[Stage]) -> bool:
    """Whether a cache after `stages` holds one record for each of its inputs: none of them drops
    or expands records. Such a cache reads as the source's own rows do, by index and in one global
    order (`dew.data.lowering._Inputs`); one that drops or expands is read as a stream, per share. A
    step a run's facts haven't bound yet (`Configured`) may drop records once bound, so it counts as
    one that does unless it states it keeps one for each (`Configured.one_to_one`)."""
    return not any(_drops(stage) or (isinstance(stage, Configured) and not stage.one_to_one)
                   for stage in stages)


def _indexed_cache(prefix: Sequence[Stage], read: Read) -> bool:
    """Whether a cache after `prefix` reads as the source's rows do, by index and in one global order:
    one that holds one record for each input (`_one_to_one`), in a memory or indexed read; a
    streamed read fills its cache shard by shard."""
    return read != "streamed" and _one_to_one(prefix)


def _random(stage: Stage) -> bool:
    """Whether a stage draws from the record rng, so what it makes differs
    each epoch and no cache can hold it."""
    return isinstance(stage, RandomMap) or (isinstance(stage, Configured) and stage.random)


def draws(pipeline: Pipeline) -> bool:
    """Whether a pass of `pipeline` draws from its records' rngs: a random step anywhere in its tree, a
    mixed chain's or a configured one's (`_random`)."""
    return any(_random(stage) for stage in _steps(pipeline))


def _external(stage: Stage) -> bool:
    """Whether `stage` reads storage its record names by path (a step that says it is `External`), which
    the record's content does not key, so no automatic cache stands for it."""
    return (isinstance(stage, (Map, MapWithIndex)) and isinstance(stage.step, External)
            and stage.step.external)


def _volatile(stage: Stage) -> bool:
    """Whether `stage` reads what may change between reads (a step that says it is `Volatile`, as a
    live fetch does), so neither a cache nor a second reader may stand for it: the one test the
    cache prefix and the plan read, of whatever step the stage runs (`runs`), a predicate, an
    expansion or a random step's as a map's (row 4120)."""
    ran = runs(stage)
    return ran is not None and isinstance(ran.step, Volatile) and ran.step.volatile


def _drops(stage: Stage) -> bool:
    """Whether a stage can drop or make rows, so the rows after it are not
    the rows before it, one for one: a batched step that keeps its rows' count (`Batched.same_rows`) is
    none, its groups formed in the order's own consecutive records (rows 9007, 9784), so its rows are the
    same at any share count, however a shuffle after it reads them."""
    if isinstance(stage, Batched):
        return not stage.same_rows
    return isinstance(stage, (Filter, FlatMap, Pack, Windows, Native)) or rejects(stage)


def groups_held(after: Sequence[Stage], size: int, threads: int) -> int:
    """The groups of `size` a same-rows batched step's read holds at once (`dew.data.lowering._GroupedRows`):
    a window shuffle's after it and the read's threads'. A global shuffle after it the analysis refused
    (`_regrouped`)."""
    threaded = 2 * max(1, threads)
    windows = [stage.window for stage in after if isinstance(stage, Shuffle) and stage.window is not None]
    return threaded if not windows else -(-windows[0] // size) + 1 + threaded


def _regrouped(pipeline: Pipeline, read: Read, eager: int) -> None:
    """Refuse a global shuffle after a same-rows batched step a reader runs over its order's rows, not one a
    memory read's eager pass ran (before `eager`): it would draw each row's group anew, a group a draw
    (`dew.data.lowering._GroupedRows`), naming the remedies its read has (row 9784). Refused as `compile`
    analyzes the chain, where a reader lowering its stages refused it."""
    grouped = False
    for index, stage in enumerate(pipeline.stages):
        grouped = grouped or (index >= eager and isinstance(stage, Batched) and stage.same_rows)
        if grouped and isinstance(stage, Shuffle) and stage.window is None:
            remedies = (*(("read it in memory (read='memory')",) if read != "memory" else ()),
                        "shuffle within a window (window=)", "shuffle before the map")
            raise ValueError(f"the global shuffle in {_name(pipeline)} after a batched map would read each "
                             f"row's group anew: {', or '.join(remedies)}")


def indexable(stages: Sequence[Stage]) -> bool:
    """Whether `stages` make one record of each, in any order alike: maps alone, none dropping a record it
    cannot make (`rejects`), none on a pool of its own, none reading what may change (`_volatile`), which
    a read by index may run in its window's order (`dew.data.lowering._ShardSteps.indexed`,
    `dew.data.shards.IndexedMap`)."""
    return all(type(stage) is Map and not stage.rejects and stage.pool is None and not _volatile(stage)
               for stage in stages)


def rejects(stage: Stage) -> bool:
    """Whether `stage` drops a record it cannot make (`rejects`: a decode's failure), keeping every other
    one for one."""
    return isinstance(stage, (Map, MapWithIndex, RandomMap)) and stage.rejects


def _written(source: Source | Combined, stages: Sequence[Stage]) -> tuple[Stage, ...]:
    """A corpus's stages as its pipeline wrote them: the ones a memory read
    already ran (`materialized`), then the ones left to lower, without a cache
    the compiler placed (`written`). A combined chain's own stages follow its members as written."""
    if isinstance(source, Combined):
        return tuple(stages)
    while materialized(source):
        stages = (*source.ran, *stages)
        source = source.source
    return written(stages)


def written(stages: Sequence[Stage]) -> tuple[Stage, ...]:
    """`stages` as a chain wrote them: without a cache the compiler placed (`Artifact.automatic`),
    which holds what the stages before it make and is no step of the chain's identity, plan or
    layout."""
    return tuple(stage for stage in stages if not (isinstance(stage, Artifact) and stage.automatic))


@dataclasses.dataclass(frozen=True)
class _Lowering:
    """What a pipeline's stages mean for its lowering, analyzed once in one
    walk (`_analyzed`), which also refuses what no lowering takes. The memory
    executor, the Grain lowering and the plan read these decisions and scan
    the stages for none of them.

    `per_share` cuts the order into shares at the read, for an iterator order
    that cannot keep the global contract; otherwise one global order is cut
    just before batching, after every stage that defines it, so a prefetch
    never moves the cut and a limit counts the whole order. `children` are the
    analyses of a mixture's, phases' or a concatenation's pipelines, in order, each cut where
    the order that combines them is (`_cut`); a concatenation's each read once (`_once`), the join
    its root (`joined`).

    `cache` is the cache stage, once every step before it is bound, and the
    stages before `eager` (after that cache) are the ones a memory read runs
    over the whole source. `interleave` is the interleave a streamed read
    flattens its shards at, after running the record steps before it inside
    each shard.

    `repeated` says whether any of its steps repeats the order; a training
    read of an order that repeats nowhere repeats it for ever, at its root.
    A streamed read repeats at its root in place of the first written repeat
    (`absorbed`) when only stages it can move across (`_ROOTED`) come before
    it, and its root reads `epochs` epochs when it trains: the absorbed
    repeat's, one when a repeat stays where it is written, and endless when
    none is written.

    `splits` are the positions of the token splits that run in the lowered
    order rather than in a memory read's eager pass, and `split` says whether
    any does, here or in a corpus it mixes; the plan takes the spans each
    keeps through this tree (`dew.data.lowering._split_spans`). `order` is the
    canonical order a resume must find unchanged. `parts_unending` says whether
    its source never ends: a mix of parts whose orders never end (`unending`),
    or a source a training read cut per share repeats at its root where its
    order repeats nowhere (`_Build.shared`, `_Build.streamed`); `unending`
    whether its order, its stages read in turn from there, never ends
    (`reach`), so a part repeated at its root and then cut by a limit ends;
    `records_unending` whether its records before its batch never end, and
    `onward` whether they are read on without end anywhere on the way; and
    `rooted` whether a training read repeats it at its root, as it does where
    nothing in it repeats or ends it. A training stream is `endless` where its
    order or that root repeat never ends. `stages` are its own stages, from
    which a cut restates these (`_cut`).
    """

    per_share: bool
    children: tuple[_Lowering, ...]
    cache: int | None
    eager: int
    interleave: int | None
    repeated: bool
    absorbed: int | None
    epochs: int | None
    splits: tuple[int, ...]
    order: Mapping[str, object]
    parts_unending: bool
    unending: bool
    records_unending: bool
    onward: bool
    rooted: bool
    indexed: bool
    """Whether its rows are read by index past its stages (`_checked`), as a global shuffle of them needs."""
    one_to_one: bool
    """Whether the cache holds one record for each input (`_indexed_cache`), so a memory or indexed
    read reads it by index, in the order the uncached stages would make (`dew.data.lowering._Inputs`)."""
    passes_at: int
    """Where a training read cut per share repeats this order where it repeats nowhere
    (`dew.data.lowering._Build.shared`), as the index of the stage it comes before (`_checked`)."""
    stages: tuple[Stage, ...]
    draws: tuple[float, ...] = ()
    """A mixture's draw weights as its read draws its members (`priced`): its weights, or by tokens of
    stated counts, the shares those counts make; empty for any other source. Recorded nowhere: what a
    mixture's members share its loading workers by (`dew.data.lowering._Build.child`)."""
    needs_index: str | None = None
    """The first of its stages that took its rows by index (`_checked`): a whole shuffle, a slice or a token
    split, refused where its draws, once priced, stream them (`priced`)."""

    @property
    def split(self) -> bool:
        return bool(self.splits) or any(child.split for child in self.children)

    @property
    def joined(self) -> bool:
        """Whether it reads a concatenation (`Concatenated`): its members each read once, to their ends, and
        their join its root, which repeats and ends as a store's rows do, by its own stages alone."""
        return "concat" in self.order

    @property
    def endless(self) -> bool:
        """Whether a training order never runs out: its own, or the repeat a training read adds at its
        root (`rooted`)."""
        return self.unending or self.rooted


def ends(stage: Stage) -> bool:
    """Whether `stage` ends the order it reads: a limit, or a slice with an end."""
    return isinstance(stage, Limit) or (isinstance(stage, Slice) and stage.selection.stop is not None)


def reach(stages: Sequence[Stage], unending: bool) -> tuple[bool, bool]:
    """Whether an order read through `stages` in turn, from one that never ends where `unending`,
    never ends, and whether it reads on without end anywhere on the way: a repeat without a count
    makes it endless, and a stage that `ends` it ends it again, as a Grain transformation of its own
    (`Native`) may, which nothing says it doesn't. The analysis's one reading of an order's
    finiteness, which its lowering states (`_Lowering`)."""
    onward = unending
    for stage in stages:
        if isinstance(stage, Repeat) and stage.epochs is None:
            unending = True
        elif ends(stage) or isinstance(stage, Native):
            unending = False
        onward = onward or unending
    return unending, onward


def _analyzed(
    pipeline: Pipeline, read: Read, *, validation: bool = False, promotion: bool = False, bound: bool = False,
    sealing: bool = False,
) -> _Lowering:
    return _lowering(pipeline, read, validation, promotion, bound, sealing)


@once
def _lowering(pipeline: Pipeline, read: Read, validation: bool, promotion: bool, bound: bool,
              sealing: bool) -> _Lowering:
    """Analyze one chain. A training token split in a per-share order is refused
    once the steps are bound, since an unbound configured step may still be
    one a memory read runs eagerly; a scored branch reads its whole order in
    one canonical pass, so its split is whole. With `bound`, a cache after
    configured steps is analyzed as it is once they bind: each binds to the
    step its declaration states (`_bind`), and a prefix no cache can key is
    refused, so the cache holds what they make; and a memory read runs a configured step that binds to
    an eager one (any that draws nothing) as it holds its rows, as it will once the step binds, so the
    order after it is the held rows' (a global shuffle of a table a holdout selects)."""
    source = pipeline.source
    nested = children(pipeline)
    joined = isinstance(source, Concatenated)
    if isinstance(source, (Mixture, Concatenated)):
        # A mixture or a concatenation reads its members' records and makes one batch of its own, so a
        # member's batch, and every stage after it, would never run.
        batched = next((child for child in nested if child.batched), None)
        if batched is not None:
            kind, verb = ("concatenation", "concat") if joined else ("mixture", "mix")
            raise ValueError(f"{kind} member {_name(batched)} is batched; a {kind} batches once, after "
                             f"{verb}: move the member's batch and the stages after it onto the {kind}")
    lowered = tuple(_analyzed(child, read, validation=validation, promotion=promotion, sealing=sealing)
                    for child in nested)
    # A concatenation's members each end where they are read, so the join is finite where its own stages
    # leave it so: a member's repeat repeats that member alone.
    ancestry = tuple(stage for child in nested for stage in _steps(child)
                     if not (joined and isinstance(stage, Repeat)))
    stages = pipeline.stages
    cache = _at(stages, Artifact)
    if nested or (cache is not None and not bound
                  and any(isinstance(stage, Configured) for stage in stages[:cache])):
        cache = None
    # A view of the inputs before a cache leaves the cache to the lowering, which reads it by input
    # as an indexed read does; a memory read runs the steps before the first view over the whole
    # source first, as it does without a cache, and the cache holds the rest.
    viewed = cache is not None and any(isinstance(stage, _VIEWS) for stage in stages[:cache])
    eager = 0 if cache is None or viewed else cache + 1
    ran = _written(source, ())
    while read == "memory" and not nested and eager < len(stages):
        if _drawn_cut(stages, eager) and examples_bound((*ran, *stages[:eager])) is not None:
            # A shuffle draws the windows a layout cuts counted examples across: each share lays its own.
            break
        # Analyzed `bound`, a configured step counts as the step it binds to, eager unless it draws.
        stage = stages[eager]
        once_bound = bound and isinstance(stage, Configured) and not stage.random
        # A batched step that keeps its rows runs here too, its groups the source's own records, which a
        # global shuffle after it then reads in memory (row 9784).
        grouped = isinstance(stage, Batched) and stage.same_rows
        held = 1 if isinstance(stage, _EAGER) or once_bound or grouped else _held_bound(stages, eager)
        if not held:
            break
        eager += held
    tokens = source.tokens if isinstance(source, Mixture) else None
    stated = tokens is not None and all(_states_its_targets(child, weighed_field(tokens)) for child in nested)
    # A mixture or a concatenation is read by index only where each member is; a mixture by tokens only where
    # its draws are a fixed schedule, its members' targets stated or a memory read's to measure: one drawing
    # by its deficit as its members stream (`dew.data.lowering._Build.combined`, `TokenDeficit`) spans none.
    indexed = (read != "streamed" and all(child.indexed for child in lowered)
               and not (tokens is not None and not stated and read != "memory"))
    per_share, indexed, passes_at, needs_index = _checked(
        pipeline, read, ancestry, eager, indexed=indexed, validation=validation, promotion=promotion,
        sealing=sealing)
    if read != "streamed":
        _regrouped(pipeline, read, eager)
    per_share = per_share or (tokens is not None and not stated)
    per_share = per_share or any(child.per_share for child in lowered)
    lowered = tuple(_cut(child, per_share, validation) for child in lowered)
    if joined:
        lowered = tuple(map(_once, lowered))
        endless = next((child for child, held in zip(nested, lowered, strict=True) if held.unending), None)
        if endless is not None:
            raise ValueError(f"concatenation member {_name(endless)} reads on without end, so the members "
                             "after it are never read: bound it (take), or repeat the concatenation")
    # The stages a memory read already ran over its rows read its order too: a bound it held with its
    # pack (`_held_bound`) repeats and ends it before the rows it holds. A concatenation's are its own: a
    # member's repeat or bound repeats or ends that member alone.
    steps = (*(() if joined else ancestry), *ran, *stages)
    repeats = [stage.epochs for stage in steps if isinstance(stage, Repeat)]
    parts_unending, unending, records_unending, onward = _finiteness(
        stages, () if joined else lowered, per_share and not validation and not repeats)
    repeat = pipeline.repeat_at
    written = None if repeat is None else (repeat, stages[repeat])
    # A concatenation's repeat stays where it is written: its root is a join, which no shard reader repeats.
    absorbed = (
        written
        if read == "streamed"
        and not joined
        and written is not None
        and all(isinstance(stage, _ROOTED) and not _random(stage) for stage in stages[: written[0]])
        else None
    )
    repeated_stage = None if absorbed is None else absorbed[1]
    epochs = None if written is None else repeated_stage.epochs if isinstance(repeated_stage, Repeat) else 1
    lowering = _Lowering(
        per_share,
        lowered,
        cache,
        eager,
        _at(stages, Interleave),
        bool(repeats),
        None if absorbed is None else absorbed[0],
        epochs,
        tuple(at for at, stage in enumerate(stages) if at >= eager and isinstance(stage, TokenSplit)),
        _order(source, lowered, stages, stated=stated),
        parts_unending,
        unending,
        records_unending,
        onward,
        not repeats and not any(ends(stage) for stage in steps),
        indexed,
        cache is not None and _indexed_cache(stages[:cache], read),
        passes_at,
        tuple(stages),
        needs_index=needs_index,
    )
    configured = any(isinstance(stage, Configured) for stage in steps)
    if per_share and lowering.split and not validation and not configured:
        raise ValueError(f"token split in {_name(pipeline)} needs a global record order, not one per share")
    return lowering


def priced(pipeline: Pipeline, lowering: _Lowering, *, training: bool) -> _Lowering:
    """Bind mixture weights after materialization and inherited per-share cuts, not during capability
    analysis. Only the actual read knows if a draw indexes all rows or asks for the next accepted one."""
    source = pipeline.source
    if not isinstance(source, Combined):
        return lowering
    nested = tuple(priced(child, held, training=training)
                   for child, held in zip(source.pipelines, lowering.children, strict=True))
    order = dict(lowering.order)
    member_orders = ("corpora" if isinstance(source, Mixture) else
                     "concat" if isinstance(source, Concatenated) else "phases")
    order[member_orders] = [child.order for child in nested]
    draws = ()
    if isinstance(source, Mixture):
        draws = source.weights
        if order["shares"] == STATED_SHARES:
            from dew.data.mixing import target_draws

            stated, draws = target_draws(source, accepted=lowering.per_share, training=training)
            if not stated:
                order["shares"] = "tokens"
    # Its rows reach its stages by index only where its draws are a fixed schedule: a mixture by tokens
    # whose stated counts price none draws by its deficit as its members stream
    # (`dew.data.lowering._Build.combined`), as does a chain over a member read by index that now streams,
    # so a stage its analysis took by their index (`_Lowering.needs_index`) is refused as its draws are
    # priced.
    deficit = isinstance(source, Mixture) and source.tokens is not None and order["shares"] != STATED_SHARES
    streams = deficit or any(held.indexed and not child.indexed
                             for held, child in zip(lowering.children, nested, strict=True))
    if streams and lowering.needs_index is not None:
        raise ValueError(f"{lowering.needs_index} needs an indexed pipeline, and its mixture by tokens draws "
                         "by its deficit, its stated counts pricing no draw: give window= or streamed=")
    return dataclasses.replace(lowering, children=nested, order=order, draws=tuple(draws),
                               indexed=lowering.indexed and not streams)


STATED_SHARES = "tokens, by stated counts"
"""How a streamed token mixture whose every member states its rows and valid targets (`_states_its_targets`)
shares its windows (`_Lowering.order`'s `shares`): by weights those counts make (`token_weights`), as an
indexed read's do, where one whose counts are not stated keeps a deficit of each member's targets
(`dew.data.mixing.TokenDeficit`; row 9010: a streamed read kept the deficit whatever its members stated)."""


def _order(source: Source | Combined, lowered: Sequence[_Lowering], stages: Sequence[Stage], *,
           stated: bool) -> Mapping[str, object]:
    """The canonical order a resume must find unchanged (`_Lowering.order`): what `source` reads, a store by
    its description, phases, a mixture or a concatenation by its members' orders (`lowered`) and the names
    they go by (`_members`), then the stages that order its rows, a memory read's own among them
    (`_written`), each the stage itself, which a plan describes (`dew.data.plan.described`) and records by
    its manifest's steps (`referenced`)."""
    if isinstance(source, Phases):
        return {
            "phases": [child.order for child in lowered],
            "members": _members(source.pipelines),
            # A run's phases on the step clock keep the key their plans were written with.
            "until_steps" if source.clock == "steps" else "until_tokens": list(source.ends),
        }
    if isinstance(source, Mixture):
        read_of: Mapping[str, object] = {
            "corpora": [child.order for child in lowered],
            "members": _members(source.pipelines),
            "weights": list(source.weights),
            "shares": "accepted rows" if source.tokens is None else STATED_SHARES if stated else "tokens",
            # The rule its shares count targets by where it is not the text's own (`ValidTargets`), whose
            # deficits a position of another rule holds: another order, which an exact resume refuses.
            **({} if source.tokens in (None, ValidTargets()) else {"counted": structured(source.tokens)}),
            # The seed of the mix's corpus order where it has one, which another plan's is not.
            **({} if source.seed is None else {"selection_seed": source.seed}),
        }
    elif isinstance(source, Concatenated):
        read_of = {"concat": [child.order for child in lowered], "members": _members(source.pipelines)}
    else:
        read_of = {"source": source.describe()}
    written = _written(source, stages)
    kept = (Shuffle, Repeat, Slice, Limit, TokenSplit, Pack, Windows, BatchStage)
    return {**read_of, "stages": [stage for stage in written if isinstance(stage, kept)]}


def _states_its_targets(pipeline: Pipeline, field: str | None) -> bool:
    """Whether a corpus a mixture weighs by the tokens of its `field` delivers the rows its source's stated
    rows and valid targets count, so a weight from them holds its share of the targets (`token_weights`):
    a source that states that field's (`counted_field`), whose stages only order, repeat and place those rows
    (`_KEEPS_TARGETS`), and after its repeat may take a window of the repeated rows, as a phase
    does. A step still to run over them, a random crop or a filter, before its repeat or after
    it, or a slice, limit or token split that takes a part of one epoch, delivers other rows than
    the stated ones, so that corpus's targets are counted as its rows arrive (`TokenDeficit`)."""
    source, at = pipeline.source, _until(pipeline.stages, (Repeat,))
    return (not isinstance(source, Combined) and "valid_targets" in asked(source, ("valid_targets",))
            and all(isinstance(stage, _KEEPS_TARGETS) for stage in pipeline.stages[:at])
            and all(isinstance(stage, (*_KEEPS_TARGETS, Slice, Limit)) for stage in pipeline.stages[at:])
            and counted_field(source) == field)


_KEEPS_TARGETS = (Shuffle, Repeat, Prefetch, Workers, Interleave, Artifact)
"""The stages that order, repeat or place a corpus's rows, each row and its targets as they
arrive; a mixture's members are not batched, so these are all a member's stages may be."""


def _finiteness(stages: Sequence[Stage], children: Sequence[_Lowering], repeated_at_root: bool
                ) -> tuple[bool, bool, bool, bool]:
    """An order's `parts_unending`, `unending`, `records_unending` and `onward` (`_Lowering`): read
    through `stages` from a source that never ends where it is a mix or a run of phases none of whose
    parts ends, or a source the read repeats at its root (`repeated_at_root`), as a training read cut
    per share repeats one whose order repeats nowhere (`_Build.shared`, `_Build.streamed`)."""
    parts_unending = all(child.unending for child in children) if children else repeated_at_root
    unending, _ = reach(stages, parts_unending)
    records_unending, onward = reach(stages[:_until(stages, (BatchStage, TokenBudget))], parts_unending)
    return parts_unending, unending, records_unending, onward


def _cut(lowering: _Lowering, per_share: bool, validation: bool = False) -> _Lowering:
    """A mixed corpus's analysis, cut where the order that mixes it is cut:
    per share when that order is, so each corpus reads only its share, and its
    finiteness restated for that read, which repeats at its root a corpus whose
    order repeats nowhere (a store's rows, or a concatenation's join), and so every
    order that mixes it."""
    children = tuple(_cut(child, per_share, validation) for child in lowering.children)
    parts_unending, unending, records_unending, onward = _finiteness(
        lowering.stages, () if lowering.joined else children,
        per_share and not validation and not lowering.repeated)
    return dataclasses.replace(lowering, per_share=per_share, children=children,
                               parts_unending=parts_unending, unending=unending,
                               records_unending=records_unending, onward=onward)


def _once(lowering: _Lowering) -> _Lowering:
    """`lowering` read once through, every chain of its tree: without the repeat a training read adds at a
    root that repeats nowhere (`_Build.shared`, `_Build.streamed`), its finiteness restated for that read;
    the repeats written in it stay. A concatenation's member's, which the join repeats in its place (a mix
    in it ends where its first member does, a concatenation in it at its last member's end), and a
    diagnostic pass's. A stream's root reads one epoch where no repeat is written, and an absorbed
    repeat's as before."""
    children = tuple(map(_once, lowering.children))
    parts_unending, unending, records_unending, onward = _finiteness(
        lowering.stages, () if lowering.joined else children, repeated_at_root=False)
    epochs = 1 if lowering.epochs is None and lowering.absorbed is None else lowering.epochs
    return dataclasses.replace(lowering, children=children, repeated=True, epochs=epochs, rooted=False,
                               parts_unending=parts_unending, unending=unending,
                               records_unending=records_unending, onward=onward)


def _cache_constraints(pipeline: Pipeline, read: Read, index: int, prefix: Sequence[Stage],
                       random: str | None) -> None:
    if random is not None:
        raise ValueError(f"cache prefix in {_name(pipeline)} contains random step {random}; "
                         "cache before stochastic steps")
    for earlier in _cache_steps(prefix):
        _identity(earlier, cache=True)
    refused = None if isinstance(pipeline.source, Combined) else _cache_view(pipeline.stages[:index])
    if refused is None and read == "streamed" and any(isinstance(stage, _VIEWS) for stage in prefix):
        refused = "a streamed cache fills shard by shard; read views by index or put them after the cache"
    if refused is not None:
        raise ValueError(f"cache prefix in {_name(pipeline)} must hold deterministic record steps and views "
                         f"of the inputs: {refused}")
    processes = [_identity(stage).name for stage in prefix
                 if isinstance(stage, (Map, FlatMap)) and stage.pool == "processes"]
    if processes:
        raise ValueError(f"cache prefix in {_name(pipeline)} holds {processes} on processes of their own; "
                         "declare the pool after the cache, or run those steps on threads (pool='threads')")


def _checked(
    pipeline: Pipeline,
    read: Read,
    ancestry: tuple[Stage, ...],
    eager: int,
    *,
    indexed: bool,
    validation: bool,
    promotion: bool,
    sealing: bool = False,
) -> tuple[bool, bool, int, str | None]:
    """Walk the stages once, from rows read by index where `indexed`, refusing what no lowering takes where
    it stands, and say whether the order must be cut per share, whether it is still read by index past
    them, and where a read cut per share that repeats it nowhere repeats it: past the last whole shuffle
    its rows reach by index, each kept in its place before it, so each pass draws each of the share's
    rows once in an order of its own, as `shuffle(seed).repeat()` reads them, where a shuffle of the
    endless repeat would draw them with replacement; else at its root (0); and the first stage that took its
    rows by index (`_Lowering.needs_index`).
    A `sealing` pass (a snapshot's) is a scored one whose draws stand as its records do in the one order
    it seals: no draw of its is held to the canonical index (row 10567)."""
    from dew.data.handoff import pooled
    random = next((_identity(stage).name for stage in ancestry if isinstance(stage, RandomMap)), None)
    batched, workers, host = False, False, False
    canonical = True
    finite = not any(isinstance(stage, Repeat) for stage in ancestry)
    source = pipeline.source
    combined = None
    per_share = read == "streamed"
    prefix = list(ancestry)
    # Where a memory read's share lays the examples a bound counts across windows (`_drawn_cut`), it holds
    # them all to draw them in any order (`dew.data.completion.released`).
    ran = _written(source, ())
    laid, keeping, passes_at = False, True, 0
    needs_index: str | None = None
    for index, stage in enumerate(pipeline.stages):
        if not isinstance(stage, _STAGES):
            raise ValueError(f"{type(stage).__name__} in {_name(pipeline)} is not a pipeline stage "
                             "and has no lowering")
        if isinstance(stage, TokenSplit) and not (indexed and finite):
            raise ValueError(
                f"token split in {_name(pipeline)} needs a finite indexed order: read='memory' or 'indexed', "
                "before repeat and any streaming stage"
            )
        if isinstance(stage, TokenSplit):
            needs_index = needs_index or f"token split in {_name(pipeline)}"
        if isinstance(stage, MapWithIndex) and combined is not None:
            raise ValueError(
                f"map_with_index in {_name(pipeline)} follows {combined}, whose rows have no single "
                "source position"
            )
        if isinstance(stage, Interleave) and (
            read != "streamed" or any(not isinstance(step, (*_LOCAL, Artifact)) for step in prefix)
        ):
            raise ValueError(
                f"interleave in {_name(pipeline)} needs a shard-manifest source and only record steps "
                "before it, "
                "which run inside each shard"
            )
        layout = isinstance(stage, (Pack, Windows, BatchStage, TokenBudget, Native)) or (
            isinstance(stage, Batched) and not stage.same_rows)
        combined = combined or (type(stage).__name__ if layout else None)
        finite = finite and not isinstance(stage, Repeat)
        if _random(stage):
            random = _identity(stage).name
            if validation and not canonical and not sealing:
                raise ValueError(f"validation random step {random} must use the canonical record index")
        drops = _drops(stage)
        reorders = isinstance(stage, (Shuffle, Repeat, Slice, Limit)) or drops
        canonical = canonical and not reorders
        if isinstance(stage, Artifact):
            _cache_constraints(pipeline, read, index, prefix, random)
        laid = laid or (read == "memory" and cuts((stage,)) and examples_bound((*ran, *prefix)) is not None)
        if (isinstance(stage, Shuffle) and stage.window is None and stage.streamed is None and not promotion
                and not laid):
            if not indexed:
                raise ValueError(f"global shuffle in {_name(pipeline)} needs an indexed pipeline; "
                                 "give window= or streamed=")
            needs_index = needs_index or f"global shuffle in {_name(pipeline)}"
        if isinstance(stage, Slice) and not promotion:
            if not indexed:
                raise ValueError(f"{type(stage).__name__} in {_name(pipeline)} needs an indexed pipeline")
            needs_index = needs_index or f"{type(stage).__name__} in {_name(pipeline)}"
        # A stage on a pool of its own hands its records on as its pool makes them: a stream, cut per
        # share.
        on_pool = pooled(stage) and index >= eager
        # Each row kept in its place before a whole shuffle its rows reach by index: a map, a cache of
        # one record an input, on no pool of its own.
        whole = isinstance(stage, Shuffle) and stage.window is None and stage.block_shards is None
        if keeping and indexed and whole:
            passes_at = index + 1
        kept = isinstance(stage, (Map, RandomMap, MapWithIndex)) or (
            isinstance(stage, Artifact) and _indexed_cache(prefix, read))
        keeping = keeping and (whole or (kept and not drops and not on_pool))
        streams = isinstance(stage, (Interleave, Workers, BatchStage, TokenBudget)) or (
            drops and index >= eager
        ) or on_pool
        # A cache reads as the stages it holds would: by index and in one order where they keep one
        # record for each input, as a stream and per share where they drop or expand them.
        streamed_cache = isinstance(stage, Artifact) and not _indexed_cache(prefix, read)
        indexed = indexed and not (streams or (streamed_cache and read != "memory"))
        shared = drops or isinstance(stage, (Interleave, TokenBudget)) or streamed_cache or on_pool
        per_share = per_share or shared or (isinstance(stage, Workers) and not batched)
        if isinstance(stage, (BatchStage, TokenBudget)):
            if batched:
                raise ValueError(f"pipeline {_name(pipeline)} is already batched")
            batched = True
        if isinstance(stage, Workers):
            if workers:
                raise ValueError(f"pipeline {_name(pipeline)} contains workers more than once")
            workers = True
        if isinstance(stage, MapBatch):
            if not batched:
                raise ValueError(f"the host batch step in {_name(pipeline)} must follow batch")
            host = True
        elif host and not isinstance(stage, (Workers, Prefetch)):
            raise ValueError(f"{type(stage).__name__} in {_name(pipeline)} follows a host batch step")
        prefix.append(stage)
    return per_share, indexed, passes_at, needs_index


def _capabilities(pipelines: Sequence[Pipeline], read: Read, provision: bool,
                  ending: Sequence[Pipeline] = ()) -> None:
    """Refuse a read the sources under `pipelines` cannot take, provisioning each where `provision` asks;
    and of a streamed read of `ending` (the reads that end, no training read's), the indexed read whose
    length each member of an unseeded mix needs (`_measured_members`), which ends the mix at its members'
    share-spans (data.md §3)."""
    missing: list[tuple[Source, Read]] = [(source, read) for source in _unsupported(pipelines, read)]
    if read == "streamed":
        measured = [source for pipeline in ending for source in _measured_members(pipeline)]
        indexed: Read = "indexed"
        missing.extend((source, indexed) for source in measured if not source.supports(indexed))
    prepared = False
    if provision:
        for source, needed in missing:
            preparer = provisioner(source, needed)
            if preparer is not None:
                preparer.provision()
                prepared = True
    refused: dict[str, list[str]] = {}
    for source, needed in missing:
        # Asked again only where a preparer ran, which may have made any of them readable (a concatenation
        # of the source it prepared among them); else nothing it was asked has changed.
        if not prepared or not source.supports(needed):
            why = _refusal(source, needed, provision=provision)
            if needed != read:
                why = f"an unseeded mix's end needs its length, from an indexed read: {why}"
            refused.setdefault(why, []).append(source.describe())
    if refused:
        raise ValueError(f"read={read!r} is unavailable: "
                         + "; ".join(f"{', '.join(names)}: {why}" for why, names in refused.items()))


def _measured_members(pipeline: Pipeline) -> list[Source]:
    """The sources of `pipeline`'s unseeded mixes (by records) whose lengths their end needs: each member
    read once, one record a record (no repeat, nothing dropped or made), its source's own length its
    length. A member of unknown length (one a step changes) ends its mix at its first failed pull."""
    found: list[Source] = []
    source = pipeline.source
    if isinstance(source, Combined):
        for child in source.pipelines:
            found += _measured_members(child)
    if isinstance(source, Mixture) and source.seed is None and source.tokens is None:
        found += [child.source for child in source.pipelines
                  if not isinstance(child.source, Combined)
                  and not any(isinstance(stage, Repeat) or _drops(stage) for stage in child.stages)]
    return found


def _refusal(source: Source, read: Read, *, provision: bool) -> str:
    """Why `source` cannot take `read`: a holdout or slice over its store that
    reads no such way, which says what does, else its store, which a run
    that did not provision may prepare."""
    for view in beneath(source, SAME_ROWS):
        if isinstance(view, View) and read not in view.reads:
            return view.refusal
    if provision:
        return "its store takes no such read, and provisioning prepared none"
    preparer = provisioner(source, read)
    if preparer is None:
        # Nothing prepares this read of it (a Hub split with no Parquet or JSON files streams none).
        return f"its store holds nothing a {read} read takes, and no preparation makes it: read it otherwise"
    size = preparer.preparation_bytes()
    stated = "its size not stated" if size is None else f"{size / 2**20:.1f} MiB to read"
    return f"provision the named artifact ({stated}) with dew data provision or provision=True"
