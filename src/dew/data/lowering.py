"""The Grain lowering of an analyzed pipeline.

Each stage kind has one definition here, which every read applies and the
memory executor (`dew.data.materialize`) calls for the stages it runs over
the whole source: `_outputs` for a record step, `_reordered` for an order
stage over indexed rows, `_TokenSplit` for a token split, `dew.data.packing.packed_documents`
for a pack's packer, and `_fill` with `CachedOutputs` for opening a cache and
reading what it holds.

`_Build` lowers a pipeline's stages in the order they are written, as the
analysis (`dew.data.analysis`) says to cut them, each run of adjacent record
steps as one Grain operator (`_run`). A global order is built
indexed and whole, and `batches` cuts it into shares just before the batch;
a per-share order is cut at its read and streams this share's accepted
rows. A row carries its source position in a private field from the read to
the last `map_with_index`, which is the only step that reads it.
"""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import functools
import hashlib
import itertools
import logging
import math
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Protocol, TypedDict, Unpack, overload, runtime_checkable

import grain.experimental as gx
import grain.python as pygrain
import numpy as np

from dew._records import integer, record, strings
from dew.batch import DRAWS, EXAMPLES_CONSUMED, Batch, Draws
from dew.data import balance as balancing, shards as passes
from dew.data.analysis import (
    _LOCAL,
    _VIEWS,
    STATED_SHARES,
    _at,
    _cache_manifest,
    _cache_steps,
    _drops,
    _identity,
    _in_memory,
    _label,
    _Lowering,
    _member_keys,
    _name,
    _steps,
    _volatile,
    _written,
    groups_held,
    indexable,
    position_span,
    reach as order_reach,
)
from dew.data.cache import _closing, _Filled, _fills, _Mapped
from dew.data.completion import (
    BATCHES,
    HOLDING,
    ROWS,
    Completed,
    Held,
    Numbered,
    earlier,
    evenly,
    held,
    released,
    released_in_place,
)
from dew.data.concurrent import Concurrently, Made, Pool, absl_flags_parsed, hold_tables, started_worker
from dew.data.dataset import (
    SHARED_BYTES,
    DataPartition,
    FilledBatch,
    IndexedRows,
    Loading,
    Lowered,
    Ranges,
    Records,
    record_batch,
    stacked,
    take_batch,
)
from dew.data.elastic_order import _InputOrder, _StreamOrder
from dew.data.handoff import (
    EXPANDED_DRAWS,
    RecordStage,
    _carried,
    _elastic_cut,
    _Ended,
    _Grouped,
    _handoff,
    _Spread,
    _Ungrouped,
    _Unspread,
    declared_pool,
    draws_after_expansion,
    fetches_on_own_threads,
    pool_of,
    record_stage_of,
)
from dew.data.mixing import (
    Accepted,
    Chunked,
    CorpusCounts,
    KeyedMix,
    ProportionalSelection,
    Streak,
    TokenDeficit,
    mixed_indexed,
)
from dew.data.ordering import PassWindows, Places, Skipping, WindowShuffle
from dew.data.passes import Cut, Drawn, IndexedStream, Passes, barren_bound, drawn_native, joined_moves, moved
from dew.data.pipeline import (
    ACCOUNTS,
    CONSUMED,
    DOCUMENT,
    DRAWN,
    MEMBER,
    MEMBERS,
    POSITION,
    Artifact,
    Batched,
    BatchedGroups,
    BatchStage,
    CachedOne,
    CachedOutputs,
    Combined,
    Concatenated,
    Documents,
    Expansion,
    Filter,
    FlatMap,
    Interleave,
    Limit,
    Map,
    MapBatch,
    MapWithIndex,
    Mixture,
    Native,
    Pack,
    Pipeline,
    Prefetch,
    RandomMap,
    Record,
    Rejected,
    Repeat,
    Shuffle,
    Slice,
    Stage,
    TokenSplit,
    Windows,
    Workers,
    accounts,
    allocation,
    chains,
    children,
    consumed_by,
    drawn_of,
    examples_bound,
    examples_limit,
    joined,
    member_of,
    member_record,
    members_held,
    namespaced,
)
from dew.data.plan import DRAW_RULES, PASSES, STREAM_PASSES, Manifest
from dew.data.readers import WorkerMirrors
from dew.data.shards import _Sequential, bounded as shards_bounded, bounded_places, cut, fills, streamed
from dew.data.sources import base
from dew.data.sources.base import Read, Shard, ShardManifest, ShardOpener, Source, materialized, records_of
from dew.data.steps.text import LayoutRule, ValidTargets, counted_window, recounted
from dew.data.text import Chunks

if TYPE_CHECKING:
    from dew.data.cache import Cache

type Rows = pygrain.MapDataset | pygrain.IterDataset

_log = logging.getLogger(__name__)


@runtime_checkable
class _Locality(Protocol):
    """A source that states the rows of each of its physical shards and
    whether they are remote, which a block shuffle reads."""

    def locality(self) -> tuple[tuple[int, ...], bool]: ...


def _dropping(pipeline: Pipeline, lowering: _Lowering) -> bool:
    """Whether a read can drop records before its batch: a step that drops or expands records, a
    Grain step of the caller's, or a cache read as each input's outputs, in it or in a corpus it mixes."""
    cache = lowering.cache
    if cache is not None and not lowering.one_to_one and not _transparent(pipeline.stages[cache]):
        # A transparent cache drops what the steps it stands for drop, which the stages below count.
        return True
    if any(_dropping(child, analyzed)
           for child, analyzed in zip(children(pipeline), lowering.children, strict=True)):
        return True
    batched = pipeline.batch_at
    return any(_drops(stage) or isinstance(stage, Native) for stage in pipeline.stages[:batched])


def _streamed_take(pipeline: Pipeline, read: str) -> bool:
    """Whether a streamed read takes a count of its rows before its batch (`.take(n)`), in it or in a
    corpus it mixes: each of its loading workers reads its own slice of the shards, so the take counts
    the rows they hand on together, in the reading process (`_Build.pooled`), where a worker's own take
    would read that many of its slice. A run's bound in examples is dealt to the workers' slices as a
    pool's shares are dealt theirs (`dew.data.shards`), so it is no such take."""
    if read != "streamed":
        return False
    if any(_streamed_take(child, read) for child in children(pipeline)):
        return True
    bound = examples_limit(pipeline.stages)
    batched = pipeline.batch_at
    return any(isinstance(stage, Limit) and at != bound for at, stage in enumerate(pipeline.stages[:batched]))


class _Marked(IndexedRows[Record]):
    """Indexed records with a marker (`Rejected(reason)`) in place of each that reads as None, a
    store's missing input or one a Grain step dropped, which Grain would pass over unseen: a loading
    worker whose inputs are all None still hands one on for each (`_Build.pooled`)."""

    def __init__(self, records: pygrain.MapDataset, reason: str = "missing"):
        super().__init__(records)
        self._records, self._reason = records, reason

    def __len__(self) -> int:
        return len(self._records)

    def record(self, index: int) -> Record:
        value = self._records[index]
        return Rejected(self._reason) if value is None else value


def prepared_rows(rows: Records, stages: Sequence[Stage]) -> list[Batch | bytes]:
    """`rows`, a store's records by index, through the record steps among `stages` as a read makes
    them, for a fact measured over what reaches a configured step (`Configured.measures`). A step
    drawing from a record's generator, a configured or Grain step, or one that lays records out
    makes rows no measure before the run can read, and is refused; a view of the inputs changes no
    record and is passed over, so the measure reads them all."""
    views = (Shuffle, Repeat, Slice, Limit, Prefetch, Workers)
    steps = tuple(stage for stage in stages if not isinstance(stage, views))
    if not steps:
        return [value for i in range(len(rows)) if isinstance(value := rows[i], (Mapping, bytes))]
    for stage in steps:
        if not isinstance(stage, (Map, MapWithIndex, Filter, FlatMap)):
            raise ValueError(f"a fact measured after {_identity(stage).name} reads rows that step makes "
                             "only as the run reads them; give the fact itself")
    return [output for position in range(len(rows)) for output in _chained(steps, position, rows[position])
            if isinstance(output, (Mapping, bytes))]


def _cache_inputs(source: Source, records: Records) -> pygrain.MapDataset:
    """The records a cache over `source` reads by index, the rows a memory read made each at the
    source position it came from (`_Placed`), where a step among the cached ones that reads its
    record's index (`map_with_index`) reads it, as it does without the cache."""
    stored = pygrain.MapDataset.source(records)
    if materialized(source) and source.identifiers:
        return stored.map_with_index(_Placed(identifiers=source.identifiers, rows=len(stored)))
    return stored


def _keyed(source: Source) -> Source:
    """The source a cache over `source` keys its inputs by: under the memory reads that ran no step
    over its rows (a compile may materialize a source twice, `_prepared` and `_staged`), the source
    they hold the rows of, as an indexed read and a publication key it; else `source` itself, the
    rows a memory read made of it before the first view of its inputs (`_analyzed`)."""
    while materialized(source) and not source.ran:
        source = source.source
    return source


def _outputs(
    stage: Stage, position: int | None, value: Record, rng: np.random.Generator | None = None,
    *, counts: CorpusCounts | None = None,
) -> tuple[Record, ...]:
    """What a record stage makes of one row, the single definition the cache
    fill, memory materialization and Grain lowering all apply: its outputs,
    with a `Rejected` marker in place of each row it drops, each carrying the
    targets counted on the row as `recounted` keeps them. A marker passes
    through and a missing row is rejected. `position` is the row's source
    position, as `Pipeline.map_with_index` defines it. When `counts` is given,
    a chunk expansion counts its document and fan-out as it runs. A step that
    raises raises its own error, noting the step and the row's source position
    where the read knows it (row 4117).
    """
    try:
        return _made(stage, position, value, rng, counts=counts)
    except Exception as error:
        at = position if position is not None else _position(value)
        error.add_note(f"in data step {_identity(stage).name}"
                       + ("" if at is None else f", on the record at source position {at}"))
        raise


def _made(
    stage: Stage, position: int | None, value: Record, rng: np.random.Generator | None,
    *, counts: CorpusCounts | None,
) -> tuple[Record, ...]:
    """`_outputs`' outputs, as its step makes them."""
    if isinstance(value, Rejected):
        return (value,)
    if value is None:
        return (Rejected("missing"),)
    if isinstance(stage, Filter):
        return (value if stage.predicate(record(value, "filter input")) else Rejected(stage.reason),)
    if isinstance(stage, FlatMap):
        element = record(value, "flat_map input")
        outputs = stage.step.flat_map(element) if isinstance(stage.step, Expansion) else stage.step(element)
        outputs = tuple(outputs)
        if counts is not None and isinstance(stage.step, Chunks):
            counts.expanded(outputs)
        if not outputs:
            return (Rejected("empty_expansion"),)
        return tuple(_counted(element, output) for output in outputs)
    if isinstance(stage, RandomMap):
        if rng is None:
            raise ValueError(f"random step {_identity(stage).name} needs a record rng")
        step = stage.step
        output = (step.random_map(value, rng) if isinstance(step, pygrain.RandomMapTransform)
                  else step(record(value, "random map input"), rng))
    elif isinstance(stage, Map):
        step = stage.step
        output = step.map(value) if isinstance(step, pygrain.MapTransform) else step(record(value, "map"))
    elif isinstance(stage, MapWithIndex):
        if position is None:
            raise ValueError(f"map_with_index step {_identity(stage).name} read a row without its position")
        output = stage.step(position, record(value, "indexed map input"))
    else:
        raise ValueError(f"{type(stage).__name__} is not a record stage")
    if isinstance(output, Rejected) and not stage.rejects:
        raise ValueError(f"step {_identity(stage).name} dropped a record ({output.reason}) under map, which "
                         "keeps every record; apply a step that drops records with filter_map")
    return (_counted(value, output),)


def _counted(given: Record, output: Record) -> Record:
    """`output` as `recounted` carries the targets counted on `given`, where both are records."""
    if (given is None or output is None or isinstance(given, (bytes, Rejected))
            or isinstance(output, (bytes, Rejected))):
        return output
    return recounted(given, output)


def _placed(value: Record, position: int) -> Record:
    match value:
        case bytes():
            return {POSITION: position, "_dew_encoded": value}
        case None | Rejected():
            return value
        case _:
            return {**value, POSITION: position}


def _position(value: Record) -> int | None:
    if value is None or isinstance(value, (bytes, Rejected)) or POSITION not in value:
        return None
    return int(value[POSITION])


def _counts_own_rows(pipeline: Pipeline) -> bool:
    """Whether a per-share read counts `pipeline`'s rows as they leave it: a corpus does, and a
    mixture does only where a Grain step of its own may drop rows, which no count of its own
    follows; else its rows are its corpora's, each counted."""
    if not isinstance(pipeline.source, Combined):
        return True
    return any(isinstance(stage, Native) for stage in pipeline.stages)


def _counts_rows(pipeline: Pipeline, at: int) -> bool:
    """Whether a counter of `pipeline`'s rows before its stage at `at` counts those it keeps as the
    corpus's rows: not past an objective's step that makes rows of source examples, which the corpus
    counted before it (`FlatMap.examples`, `CorpusCounts.rows`), a memory read's as it held them where it
    ran the step (`_written`)."""
    ran = _written(pipeline.source, pipeline.stages[:at])
    return not any(isinstance(stage, FlatMap) and stage.examples for stage in ran)


def _unplaced(value: Record) -> Record:
    if value is None or isinstance(value, (bytes, Rejected)) or POSITION not in value:
        return value
    if "_dew_encoded" in value:
        return value["_dew_encoded"]
    return {name: column for name, column in value.items() if name != POSITION}


@dataclasses.dataclass(frozen=True)
class _Placed:
    """The source position of each row a read numbers from `start`, or of each
    output a cache holds for it; a materialized source states its rows'
    positions (`identifiers`). An indexed root numbers `rows` rows, and Grain
    counts its index on across the epochs a repeat reads, so the position is
    that of the row the index reads in its epoch."""

    start: int = 0
    identifiers: tuple[tuple[int, ...], ...] = ()
    rows: int | None = None

    def __call__(self, index: int, value: Record | tuple[Record, ...]) -> Record | tuple[Record, ...]:
        index = index if self.rows is None else index % self.rows
        position = self.identifiers[index][0] if self.identifiers else self.start + index
        if isinstance(value, tuple):
            return tuple(_placed(output, position) for output in value)
        return _placed(value, position)


@dataclasses.dataclass(frozen=True)
class _Rest:
    """The first batch of a resumed read without its first `read` rows, which the run read before
    it saved; the batches after it whole."""

    read: int

    def __call__(self, index: int, batch: Batch) -> Batch:
        return take_batch(batch, slice(self.read, None)) if index == 0 else batch


@dataclasses.dataclass(frozen=True)
class _PlacedShards:
    reader: ShardOpener
    starts: Mapping[str, int]

    def __call__(self, shard: Shard, options: pygrain.ReadOptions | None = None) -> pygrain.IterDataset:
        return self.reader(shard, options).map_with_index(_Placed(self.starts[shard.id]))


def _positioned(manifest: ShardManifest, partition: DataPartition, loading: Loading) -> ShardManifest:
    manifest = cut(manifest.sized(loading.threads), partition=partition, loading=loading)  # Those it reads.
    rows = [shard.rows for shard in manifest.shards if shard.rows is not None]
    if len(rows) != len(manifest.shards):
        raise ValueError("map_with_index over a streamed read needs every shard to state its rows")
    shards = Ranges(tuple(rows))
    placed = {shard.id: shards.start(index) for index, shard in enumerate(manifest.shards)}
    return dataclasses.replace(manifest, reader=_PlacedShards(manifest.reader, placed))


def _chained(
    stages: Sequence[Stage], position: int | None, value: Record, rng: np.random.Generator | None = None,
    *, counts: CorpusCounts | None = None,
) -> tuple[Record, ...]:
    """What adjacent record `stages` make of one row: each stage's `_outputs` over every output of
    the one before, a marker passing through the rest, each row's consumed source examples carried to
    the last output a stage makes of it (`consumed_by`)."""
    held: tuple[Record, ...] = (value,)
    for stage in stages:
        step = functools.partial(_outputs, stage, position, rng=rng, counts=counts)
        held = (consumed_by(held[0], step) if len(held) == 1 else
                tuple(made for given in held for made in consumed_by(given, step)))
    return held


def _consumes(pipeline: Pipeline) -> bool:
    """Whether `pipeline`'s rows carry the source examples they consume (`CONSUMED`): a run bounded in
    examples marks each where its bound is (`examples_bound`), among its stages or those a memory read ran
    as it held its rows (`_written`), so every row after it holds a count. A phase whose mix other phases
    read on counts its draws too (`_Build.counting`)."""
    return examples_bound(_written(pipeline.source, pipeline.stages)) is not None


def _bound(pipeline: Pipeline, at: int) -> int:
    """The examples of the bound's limit at `at`, the stage before its marks (`examples_bound`)."""
    stage = pipeline.stages[at]
    assert isinstance(stage, Limit), "a bound in examples is the limit before its marks"
    return stage.count


type Share = Callable[[int], int | None] | None
"""A per-share read's part of the pool's first examples, as its root deals its source to the shares
(`DataPartition.bounded`, `dew.data.shards.bounded`); None, or a part of None, where the root deals no
count known ahead."""


def _run(
    stages: Sequence[Stage], start: int, stop: int, *, marked: bool, indexed: bool
) -> tuple[RecordStage, ...]:
    """The run of adjacent record stages from `start`, before `stop`, that lowers as one Grain
    operator (`_Rows`), as tf.data fuses adjacent maps and filters: one call per record for the
    run, not an operator and a copy of the record for each step. A step written after a filter
    then runs where the steps before it do, on the read's threads or in its workers.

    The run's one random stage draws from the rng Grain hands its operator, keyed by the record's
    place in what that operator reads, as it would lowered alone: so a stage before it that drops
    records (counted out by `Accepted`, unless they go on `marked`) or expands them ends the run,
    as does a second random stage. A fetch with threads of its own runs alone on them (`pool_of`); a run
    of stages that declare one pool (`Map.pool`) runs on one pool of it, each record crossing to it once,
    and a stage that declares none, or another, ends it.
    Over `indexed` rows the steps before an expansion run by index, on the read's threads, and the
    expansion and the steps after it read them as a stream (`_expanded`)."""
    run: list[RecordStage] = []
    drawn = counted = False
    for stage in stages[start:stop]:
        if not record_stage_of(stage):
            break
        if fetches_on_own_threads(stage):
            return tuple(run) or (stage,)
        if run and declared_pool(stage) != declared_pool(run[0]):
            break
        if isinstance(stage, RandomMap):
            if drawn or counted:
                break
            drawn = True
        if isinstance(stage, FlatMap):
            # A corpus counts its source examples before an objective's step makes rows of them.
            if drawn or (indexed and run) or (stage.examples and run):
                break
            counted = True
        elif not marked and _drops(stage):
            counted = True
        run.append(stage)
    return tuple(run)


@dataclasses.dataclass(frozen=True)
class _Rows(gx.FlatMapTransform):
    """Grain's form of a run of adjacent record stages (`_run`): `_chained` over each element,
    keeping the source position an element carries out of the steps' sight, and dropping it after
    the run where it holds the last step that reads it (`unplaced`)."""

    stages: tuple[RecordStage, ...]
    counts: CorpusCounts | None = None
    unplaced: bool = False

    def __call__(self, element: Record, rng: np.random.Generator | None = None) -> Record:
        return self.flat_map(element, rng)[0]

    def flat_map(self, element: Record, rng: np.random.Generator | None = None) -> tuple[Record, ...]:
        position = _position(element)
        if position is None:
            return _chained(self.stages, None, element, rng, counts=self.counts)
        outputs = _chained(self.stages, position, _unplaced(element), rng, counts=self.counts)
        return outputs if self.unplaced else tuple(_placed(output, position) for output in outputs)


def _expanded(rows: pygrain.IterDataset, stages: tuple[RecordStage, ...], name: str, label: str, *,
              unplaced: bool = False) -> pygrain.IterDataset:
    """`rows` through a run of record stages that expands them, one Grain flat map; a chunk
    expansion's counted at its fan-out (`Chunked`)."""
    expand = functools.partial(_Rows, stages, unplaced=unplaced)
    if any(isinstance(stage, FlatMap) and isinstance(stage.step, Chunks) for stage in stages):
        return Chunked(rows, name, label, expand)
    return gx.FlatMapIterDataset(rows, expand())


def _through(rows: Rows, run: tuple[RecordStage, ...], name: str, label: str, loading: Loading, *,
             seed: int | None = None, unplaced: bool = False) -> Rows:
    """`rows` through a run of record stages (`_run`) as one Grain operator: on the pool of its
    fetch, as an expansion, as a draw from `seed` where it holds its random stage, or as a map."""
    lowered = _Rows(run, unplaced=unplaced)
    pool = pool_of(run)
    if pool is not None:
        # A step with a pool of its own: its records in flight at once, delivered in order.
        if any(isinstance(stage, FlatMap) for stage in run):
            # An expansion's records each come back as the tuple it made of them, handed on one by one.
            return gx.FlatMapIterDataset(Concurrently(_as_iter(rows, loading), lowered.flat_map, pool),
                                         Made())
        return Concurrently(_as_iter(rows, loading), lowered, pool)
    if any(isinstance(stage, FlatMap) for stage in run):
        return _expanded(_as_iter(rows, loading), run, name, label, unplaced=unplaced)
    if seed is None and isinstance(rows, pygrain.IterDataset) and indexable(run):
        # One record of each, so a window shuffle after it can read its window by index through it.
        return passes.IndexedMap(rows, lowered, functools.partial(passes.made_one, lowered))
    return rows.map(lowered) if seed is None else rows.random_map(lowered, seed=seed)


@dataclasses.dataclass(frozen=True)
class _PerInput:
    """A run of record stages from an expansion over one input in a read's workers (`_Build.spreads`):
    `_chained`'s rows and markers. It holds no random stage: one after the expansion draws in the reading
    process by the row's place among the rows handed on, Grain's draw (`_handoff`). A marker of an input
    dropped before the run goes on as it is."""

    rows: _Rows

    def __call__(self, element: Record) -> Record | _Spread:
        return element if isinstance(element, Rejected) else _Spread(self.rows.flat_map(element))


@dataclasses.dataclass(frozen=True)
class _Prefix:
    stages: tuple[Stage, ...]

    @property
    def pool(self) -> Pool | None:
        """The pool a stage among these steps runs its records on (`pool_of`): a fetch's own threads, or a
        declared pool."""
        return pool_of(self.stages)

    @property
    def volatile(self) -> bool:
        return any(_volatile(stage) for stage in self.stages)

    def __call__(self, index: int, raw: Record) -> tuple[Record, ...]:
        position = _position(raw)
        if position is not None:
            index, raw = position, _unplaced(raw)
        return _chained(self.stages, index, raw)


@dataclasses.dataclass(frozen=True)
class _ShardSteps:
    """A shard reader that runs the record steps written before an interleave
    inside each shard, after flattening a cache's outputs, so the interleave
    flattens the shards where it stands. Rejected rows stay marked for the accepting reader after it."""

    reader: ShardOpener
    stages: tuple[Map | MapWithIndex | Filter | FlatMap, ...]
    cached: bool
    name: str
    label: str
    loading: Loading
    transparent: bool = False
    """Whether its cache is read as the steps it stands for are, an output an input (`_transparent`)."""

    def __call__(self, shard: Shard, options: pygrain.ReadOptions | None = None) -> pygrain.IterDataset:
        rows = self.reader(shard, options)
        if self.cached and self.transparent:
            rows = rows.map(CachedOne())
        elif self.cached:
            rows = gx.FlatMapIterDataset(rows, CachedOutputs())
        start = 0
        while start < len(self.stages):
            run = _run(self.stages, start, len(self.stages), marked=True, indexed=False)
            rows = _as_iter(_through(rows, run, self.name, self.label, self.loading), self.loading)
            start += len(run)
        return rows

    def indexed(self, shard: Shard) -> base.ShardRows | None:
        """The shard's records by index through these steps (`base.ShardRows`), where its reader serves them
        so and every step is a map, none drawing, reading a record's place or on a pool of its own: one
        record of each, the stream's count kept. None for a cached shard or any other step's, a stream."""
        plain = not self.cached and indexable(self.stages)
        rows = self.reader.indexed(shard) if plain and isinstance(self.reader, base.IndexedShards) else None
        return rows if rows is None or not self.stages else base.MappedRows(
            rows, functools.partial(passes.made_one, _Rows(self.stages)))


def _transparent(cache: Stage) -> bool:
    """Whether a read takes `cache` as the steps it stands for read: a run's automatic cache
    (`dew.data.compile._automatic`), whose steps keep or reject each input, so a position saved with it
    resumes without it and the reverse, by index and by stream (rows 803, 4217)."""
    return isinstance(cache, Artifact) and cache.automatic


def _filled(stage: Artifact) -> Cache:
    """The cache an artifact stage fills. A generation is read as a source,
    which `_promoted` puts in its place before anything opens."""
    from dew.data.cache import Cache

    if not isinstance(stage.cache, Cache):
        raise ValueError(f"generation {stage.cache.url} must be promoted to a source before it is read")
    return stage.cache


def _fill(pipeline: Pipeline, source: Source, at: int, read: Read) -> tuple[Cache, Manifest, _Prefix]:
    """The cache stage at `at`, its fill's key, and the record steps that fill it."""
    artifact, prefix = pipeline.stages[at], pipeline.stages[:at]
    if not isinstance(artifact, Artifact):
        raise ValueError(f"stage {at} of {_name(pipeline)} is not a cache")
    return _filled(artifact), _cache_manifest(source, prefix, read), cache_prefix(pipeline, at)


def cache_prefix(pipeline: Pipeline, at: int) -> _Prefix:
    """The record steps that fill the cache stage at `at` of `pipeline` (`_fill`), and the pool they run on
    (`_Prefix.pool`), which a read sizes its threads by (`dew.data.compile._build`)."""
    return _Prefix(_cache_steps(pipeline.stages[:at]))


def _token_spans(documents: Iterable[Record], split: TokenSplit) -> list[tuple[int, int, int]]:
    """The documents a token split keeps, in the order it reads them, as
    (document, first, last) token spans. The held side is the first
    `fraction` of all their tokens and the trained side the rest, so the two
    are disjoint and together are the corpus."""
    sizes = []
    for document in documents:
        columns = [np.asarray(record(document, "token split document")[name]) for name in split.fields]
        if any(column.ndim != 1 for column in columns):
            raise ValueError("token split fields must be one-dimensional token arrays")
        sizes.append(len(columns[0]))
    total = sum(sizes)
    boundary = min(int(total * split.fraction), max(0, total - 1))
    start, stop = (0, boundary) if split.held else (boundary, total)
    spans = []
    offset = 0
    for index, size in enumerate(sizes):
        first, last = max(0, start - offset), min(size, stop - offset)
        if first < last:
            spans.append((index, first, last))
        offset += size
    return spans


class _GroupedRows(IndexedRows[Batch]):
    """A same-rows batched step over an indexed order: each record as its group of `size` consecutive
    records makes it (`BatchedGroups`; 9007), at most `held` kept (`groups_held`), each made once (9711)."""

    def __init__(self, parent: pygrain.MapDataset, groups: BatchedGroups, size: int, held: int):
        super().__init__(parent)
        self._groups, self._size, self._held = groups, size, max(2, held)
        self._made: collections.OrderedDict[int, concurrent.futures.Future] = collections.OrderedDict()
        self._lock = threading.Lock()

    def __getstate__(self) -> dict:
        # Its grouping alone pickles to a worker (`mp_prefetch`), each making its groups and lock (row 10781).
        return {name: value for name, value in self.__dict__.items() if name not in ("_made", "_lock")}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state, _made=collections.OrderedDict(), _lock=threading.Lock())

    def __len__(self) -> int:
        return len(self._parent)

    def record(self, index: int) -> Batch:
        index %= len(self)
        group = index // self._size
        with self._lock:
            made = self._made.get(group)
            owner = made is None
            if made is None:
                self._made[group] = made = concurrent.futures.Future()
                if len(self._made) > self._held:
                    self._made.popitem(last=False)
            else:
                self._made.move_to_end(group)
        if owner:
            try:
                first = group * self._size
                made.set_result(self._groups.flat_map([self._parent[place] for place in range(
                    first, min(first + self._size, len(self)))]))
            except BaseException as error:
                made.set_exception(error)
                with self._lock:
                    if self._made.get(group) is made:
                        del self._made[group]
                raise
        return record(made.result()[index % self._size], "batched row")


class _TokenSplit(IndexedRows[Batch]):
    """A token split of a finite indexed order: the spans `_token_spans` keeps, or those resolved already."""

    def __init__(self, parent: pygrain.MapDataset, split: TokenSplit,
                 spans: list[tuple[int, int, int]] | None = None):
        super().__init__(parent)
        self._split = split
        self.spans = (_token_spans((parent[index] for index in range(len(parent))), split) if spans is None
                      else spans)

    def __len__(self) -> int:
        return len(self.spans)

    def record(self, index: int) -> Batch:
        document, first, last = self.spans[index % len(self)]
        return {
            key: np.asarray(column)[first:last] if key in self._split.fields else column
            for key, column in record(self._parent[document], "token split document").items()
        }


def _as_iter(rows: Rows, loading: Loading) -> pygrain.IterDataset:
    """`rows` read in order, as every stage that streams them reads them: indexed rows become an
    iterator here and nowhere else, read a pass at a time (`IndexedStream`), which owns the cache fills they
    read (`_Filled`) as Grain carries it into each loading worker."""
    if not isinstance(rows, pygrain.MapDataset):
        return rows
    iterated = IndexedStream(rows, pygrain.ReadOptions(loading.threads, loading.read_buffer))
    fills = _fills(rows)
    return _Filled(iterated, fills) if fills else iterated


class _Inputs(IndexedRows[Record | tuple[Record, ...]]):
    """A cache read by input, as the source's rows are: by index, at `positions` (the inputs a store
    holds, those it misses skipped, as an uncached read skips them), each input's outputs, or the
    one output of each where the cache holds one record for each input (`single`). The cache writes
    the missing inputs' completions itself as its fill starts (`Cache.mapped(missing=)`)."""

    def __init__(self, cached: _Mapped, positions: np.ndarray | None, *, single: bool):
        super().__init__(cached)
        self._cached, self._positions, self._single = cached, positions, single

    def __len__(self) -> int:
        return len(self._cached) if self._positions is None else len(self._positions)

    def record(self, index: int) -> Record | tuple[Record, ...]:
        position = index if self._positions is None else int(self._positions[index % len(self)])
        outputs = self._cached[position]
        return outputs[0] if self._single and isinstance(outputs, tuple) else outputs


class _Ruled(pygrain.IterDataset):
    """The windows a pack or windows stage makes of `documents`, each counted by the one rule its
    documents' targets were counted by (`counted_window`), as a memory read counts them
    (`materialize._targeted`): a document's count describes no window. Where the documents carry
    the source examples they consume (`consumed`, `CONSUMED` and `REFUSED`), each document's counts stand
    at its last token, fields the stage lays out beside its tokens, and a window's are what it holds of
    them (`_ConsumedAt`); a mixture's documents (`members`) each say which they are (`DOCUMENT`), so a
    window completes the examples of its members the documents that end in it complete, and is its
    member's where its documents are all one member's (`Documents`)."""

    def __init__(self, documents: pygrain.IterDataset, stage: Pack | Windows, consumed: bool = False,
                 members: bool = False, drawn: bool = False):
        super().__init__(documents)
        self._documents, self._stage, self._consumed, self._members = documents, stage, consumed, members
        self._drawn = drawn

    def __iter__(self) -> pygrain.DatasetIterator:
        # Imported where a pack or windows lower, so a chain that packs nothing imports no packer.
        from dew.data.packing import packed_documents
        from dew.data.steps.windows import CausalWindows

        seen = LayoutRule()
        held = Documents() if self._consumed and (self._members or self._drawn) else None
        stage, transforms, named = _layout(self._stage, self._consumed, held)
        documents = self._documents.map(seen)
        for transform in transforms:
            documents = documents.map(transform)
        windows = (packed_documents(documents, stage, consumed=self._consumed)
                   if isinstance(stage, Pack) else CausalWindows(documents, stage, held))
        return _RuledIterator(iter(windows), seen, stage.fields[0], documents=held, drawn=self._drawn,
                              named=named)


def _layout[Layout: Pack | Windows](stage: Layout, counted: bool, held: Documents | None = None
                                   ) -> tuple[Layout, list[Callable[[Batch], Batch]],
                                              Callable[[Batch], Batch] | None]:
    """The fields and transforms a layout applies to its documents and windows, in either read mode."""
    from dew.data.packing import numbering

    stage, identify, named = numbering(stage)
    transforms: list[Callable[[Batch], Batch]] = [] if identify is None else [identify]
    if counted:
        transforms.append(_ConsumedAt(stage.fields[0], held))
        fields = (*stage.fields, *ACCOUNTS, *(() if held is None else (DOCUMENT,)))
        stage = dataclasses.replace(stage, fields=fields)
    if isinstance(stage, Pack):
        transforms.append(stage.document)
    return stage, transforms, named


@dataclasses.dataclass(frozen=True)
class _ConsumedAt:
    """A document's counts of source examples (`CONSUMED`, `REFUSED`) as fields beside its `field`'s
    tokens: each count at its last token, none at the rest, so the window that holds that token holds
    it; a mixture's document's id at each token (`DOCUMENT`, negated at the last), under which `documents`
    hold its member and the examples it completes by member."""

    field: str
    documents: Documents | None = None

    def __call__(self, document: Batch) -> Batch:
        length = len(document[self.field])
        laid = {}
        for name, count in zip(ACCOUNTS, accounts(document), strict=True):
            held = np.zeros(length, np.int32)
            if length:
                held[-1] = count
            laid[name] = held
        if self.documents is not None:
            member = member_of(document)
            laid_id = self.documents.laid(member, members_held(document, member), drawn_of(document))
            ids = np.full(length, laid_id, np.int64)
            if length:
                ids[-1] = -ids[-1]
            laid[DOCUMENT] = ids
        unseen = {name: value for name, value in document.items() if name not in (MEMBER, MEMBERS, DRAWN)}
        return {**unseen, **laid}


class _RuledIterator(pygrain.DatasetIterator):
    def __init__(self, windows: pygrain.DatasetIterator, seen: LayoutRule, field: str, *,
                 documents: Documents | None = None, drawn: bool = False,
                 named: Callable[[Batch], Batch] | None = None):
        super().__init__(windows)
        self._windows, self._seen, self._field = windows, seen, field
        self._documents, self._drawn, self._named = documents, drawn, named

    def __next__(self) -> Batch:
        window = counted_window(next(self._windows), self._seen.rule, self._field)
        if self._named is not None:
            window = self._named(window)
        if self._documents is None:
            return window
        # A mixture's: the examples by member the documents that end in it complete, and its member where its
        # documents are all one member's.
        ids = np.asarray(window[DOCUMENT])
        held = self._documents.held
        present, ends = np.unique(np.abs(ids[ids != 0])).tolist(), np.unique(-ids[ids < 0]).tolist()
        owners = {held[document][0] for document in present if document in held}
        ended = [held.pop(document) for document in ends if document in held]
        owner = owners.pop() if len(owners) == 1 else None
        # The draws of the documents that end in it (`DRAWN`), where the run draws any.
        drawn = {DRAWN: tuple(draw for _, _, draws in ended for draw in draws)} if self._drawn else {}
        counted = dict(window)
        del counted[DOCUMENT]
        counted[MEMBERS] = joined(*(members for _, members, _ in ended))
        if owner is not None:
            counted[MEMBER] = owner
        counted.update(drawn)
        return counted

    def get_state(self) -> Mapping[str, object]:
        # A mixture's documents' next id: a packer restored lays the documents it reads again anew.
        laid = {} if self._documents is None else {"documents": self._documents.next}
        return {"windows": self._windows.get_state(), "rule": self._seen.state(), **laid}

    def set_state(self, state: Mapping[str, object]) -> None:
        # The rule first: a packer restored reads its held documents again.
        self._seen.restore(record(state["rule"], "layout count rule"))
        if self._documents is not None:
            self._documents.next = integer(state["documents"], "a layout's next document")
        self._windows.set_state(record(state["windows"], "layout windows"))

    def close(self) -> None:
        self._windows.close()


@overload
def _repeated(rows: pygrain.MapDataset, epochs: int | None, name: str, loading: Loading, *,
              reseed: bool = True, certain: bool = True, barren: bool = False,
              varying: tuple[str, ...] = (), advancing: bool = False) -> pygrain.MapDataset: ...


@overload
def _repeated(rows: Rows, epochs: int | None, name: str, loading: Loading, *,
              reseed: bool = True, certain: bool = True, barren: bool = False,
              varying: tuple[str, ...] = (), advancing: bool = False) -> Rows: ...


def _repeated(rows: Rows, epochs: int | None, name: str, loading: Loading, *, reseed: bool = True,
              certain: bool = True, barren: bool = False, varying: tuple[str, ...] = (),
              advancing: bool = False) -> Rows:
    """`rows` read `epochs` times over, or endlessly, by Grain's repeat. An indexed repeat draws
    each pass afresh (`reseed`) as Grain's does, unless it stands for a repeat of a stream that replays
    its first pass. A stream's passes each read their own pass of the indexed rows under it where
    `advancing` (`Passes`), as an indexed repeat draws them, and replay the first otherwise. An endless
    repeat of a pass that holds nothing is refused, as it would read nothing forever: an indexed pass by
    its length, a stream's when a pass ends without a row and nothing before the repeat drops one, or none
    before it may make another row on a later pass (`certain`, `dew.data.passes.moved`): a share whose
    records a filter or a rejecting step keeps none of, which read on forever. A pass a step emptied that
    may yield rows next time (a fetch that failed for now, a draw, `varying` naming those steps) is read
    on, saying so at each empty pass after the first: the share, the passes so far and those steps. Every
    pass of a stream goes on counting its corpus (`Passes`). A worker's pass of its inputs and the markers
    of what they dropped that holds nothing (`barren`) holds no input at all, which ends it (`_Barren`)."""
    if isinstance(rows, pygrain.MapDataset):
        if epochs is None and not len(rows):
            raise ValueError(f"a pass of {name} holds no rows, so repeating it reads nothing forever")
        # An endless read repeated is itself, Grain refusing it: a continued corpus under its phases' repeat.
        return rows if len(rows) == sys.maxsize else rows.repeat(epochs, reseed_each_epoch=reseed)
    parent = _as_iter(rows, loading)
    passes = Passes(parent, name, endless=epochs is None, certain=certain, barren=barren, varying=varying,
                    advancing=advancing)
    return gx.RepeatIterDataset(passes, epochs)


class _ElasticBatches(pygrain.IterDataset):
    """An elastic read's batches (`_Build.elastic_batches`): `rows`, the order one reader reads,
    taken a whole batch's `size` at a time, of which this reader keeps its share (`partition.held`),
    each through `maps` on `threads` threads, batched by `batch_fn`. A last batch of fewer rows is
    dropped where `drop`, or else filled to the share's rows (`FilledBatch`), its rows not real where
    the share holds none of them, so every reader reads a batch where any does. Its position is the
    order's, the same on every reader at every batch, so any reader count resumes it."""

    def __init__(self, rows: pygrain.IterDataset, maps: tuple[Map, ...], partition: DataPartition, size: int,
                 *, drop: bool, fill: bool, batch_fn: _Batched, threads: int):
        super().__init__(rows)
        self.rows, self.maps, self.partition, self.size = rows, maps, partition, size
        self.drop, self.fill, self.batch_fn, self.threads = drop, fill, batch_fn, threads

    def mapped(self, row: Record) -> Batch:
        (made,) = _chained(self.maps, None, row)
        assert isinstance(made, Mapping), "a row a batch stacks is a record of fields"
        return made

    def __iter__(self) -> pygrain.DatasetIterator:
        return _ElasticIterator(self.rows.__iter__(), self)


class _ElasticIterator(pygrain.DatasetIterator):
    def __init__(self, parent: pygrain.DatasetIterator, batches: _ElasticBatches):
        super().__init__(parent)
        self._rows, self._batches = parent, batches
        threads = batches.threads if batches.maps else 1
        self._pool = (None if threads <= 1
                      else concurrent.futures.ThreadPoolExecutor(threads, thread_name_prefix="dew-elastic"))

    def __next__(self) -> Batch:
        batches = self._batches
        group = list(itertools.islice(self._rows, batches.size))
        if not group or (batches.drop and len(group) < batches.size):
            raise StopIteration
        held, real = batches.partition.held(len(group))
        mine = group[held]
        pool = self._pool
        made = [batches.mapped(row) for row in mine] if pool is None else list(pool.map(batches.mapped, mine))
        batch = batches.batch_fn(made)
        if any(isinstance(row, Mapping) and DRAWN in row for row in group):
            # Every reader's rows of the step are trained with its own: the draws of the whole step's
            # (`DRAWS`), so each reader's phases continue a shared corpus where the run left it.
            batch = {**batch, DRAWS: Draws(tuple(draw for row in group if isinstance(row, Mapping)
                                                 for draw in drawn_of(row)))}
        if not batches.fill:
            return batch
        return FilledBatch(batches.partition.rows(batches.size), real=real).map(batch)

    def get_state(self) -> Mapping[str, object]:
        return self._rows.get_state()

    def set_state(self, state: Mapping[str, object]) -> None:
        self._rows.set_state(state)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        self._rows.close()


def _for_read(pipeline: Pipeline, read: Read) -> Pipeline:
    """`pipeline` as a `read` lowers it: a streamed read's shuffles of every record (`Shuffle.streamed`)
    within their streamed windows (`Shuffle.streaming`), so its loading workers hand on where a window
    shuffle stands (`_carried`)."""
    if read != "streamed":
        return pipeline
    return dataclasses.replace(pipeline, stages=tuple(
        stage.streaming() if isinstance(stage, Shuffle) else stage for stage in pipeline.stages))


def _reordered(stage: Shuffle | Slice | Limit, rows: pygrain.MapDataset) -> pygrain.MapDataset:
    """An order stage over an indexed dataset, a window shuffle's windows each pass's own (`PassWindows`,
    Grain's alike where they divide it or it never ends)."""
    if isinstance(stage, Shuffle):
        if stage.window is None:
            return rows.shuffle(stage.seed)
        return PassWindows(rows, stage.window, stage.seed)
    if isinstance(stage, Slice):
        return rows.slice(stage.selection)
    return rows[: min(stage.count, len(rows))]


_MOVES, _UNPLACED = (Shuffle, Slice, Limit, Repeat), (Prefetch, Workers, MapBatch)
"""The stages after a batch that move its batches in a global order (the others that hold a place make each
batch's payload), and those that hold no place in it: they buffer, move or host its batches, so a resume cuts
the batches before them (`_Build.batched`)."""


def _member_key(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")


class _Counter(TypedDict, total=False):
    """What a read's counter of a stage's rows takes beside its rows and corpus (`Accepted`)."""

    tokens: Callable[[Batch], int] | None
    streak: Streak | None
    rows: bool
    examples: bool
    members: Sequence[tuple[str, str, str]]
    credits: bool


@dataclasses.dataclass(frozen=True)
class _Build:
    read: Read
    loading: Loading
    seed: int
    batch: int
    lowering: _Lowering
    training: bool
    corpus: tuple[int, ...] = ()
    """The key of the corpus this builds in each mixture above it (`_member_key`)."""
    elastic: bool = False
    """Whether the training read is elastic (`Pipeline.elastic`): every reader reads the order one
    reader reads, and keeps its share of each batch (`elastic_batches`)."""
    pool: Workers | None = None
    """The loading workers of a read whose steps drop records (`pooled`), each a process that reads
    its corpus's steps up to the first that can't carry a dropped record as a marker (`_carried`),
    so a worker whose inputs are all dropped still delivers; the reading process drops the markers
    and runs the rest. A mixture's corpora each read in a share of them, or in the workers a corpus
    writes itself. None where the workers read the whole order after its batch, as a read that drops
    nothing is read."""
    named: int | None = None
    """The key of the chain this builds, read outside any mixture, where it was given a name: the key a
    mixture keys it by as its first member of that name (`dew.data.compile._own_key`), which its shuffles
    draw by (`ordered`)."""
    grouped: int | None = None
    """The rows its loading workers hand on a group at a time (`handed`) where phases share its corpora:
    every such phase's alike (the first's batch), so a member's position one phase leaves is a position in
    the next phase's read of it; None for its own batch."""
    stamped: frozenset[str] = frozenset()
    """The keys of its mix's members that later phases read on, read on their own streams (`StepPhases`):
    each draw of them says which it is (`DRAWN`, `dew.data.mixing.Stamping`), so the phase that reads one
    next continues it from the draws the run trained. Empty for any other read."""
    skipped: Mapping[tuple[int, ...], tuple[int, Places]] = dataclasses.field(default_factory=dict)
    """A phase of a global order's corpora, each by its place among its mixes (`corpus`: a name a store's
    preparation may change), it continues from where an earlier phase read it out of order (a shuffle after
    its mix: `dew.data.compile`'s continuation): where it starts its corpus (the slice after its first repeat)
    and the places past it the run trained already, which it draws past (`dew.data.ordering.Skipping`)."""
    spans: dict[tuple[tuple[int, ...], int, TokenSplit, int], list[tuple[int, int, int]]] = dataclasses.field(
        default_factory=dict, compare=False, hash=False, repr=False)
    """Each token split's spans (`_TokenSplit`), resolved once for every copy of this build (row 9011)."""
    tables: int = 0
    """Each reading process's bytes of decoded tables (`concurrent.TABLES`), as `made` shares them out."""
    reordering: set[tuple[int, int]] = dataclasses.field(default_factory=set, compare=False, hash=False,
                                                         repr=False)
    """Each shuffle this build and its copies lowered over indexed rows, by its pipeline (`id`) and its place
    in it: an order that reads the rows' pass, which a stream's repeat moves on where it advances
    (`dew.data.passes.moved`)."""
    noted: dict[str, str] = dataclasses.field(default_factory=dict, compare=False, hash=False, repr=False)
    """The rules this build and its copies took making a read (`made`, `dew.data.plan.LOWERED`), which its
    reader names and compares: a window shuffle's (`reordered`), a hold's (`holding`)."""
    unnamed: frozenset[str] = frozenset()
    """The rules the position it reads on from names none of (`dew.data.plan.SINCE`), read as they were."""
    DRAWN: ClassVar[str] = "drawn"
    """The `phases` rule a phase of a global order records where it continues a corpus past places the run
    trained out of order (`skipped`): where an earlier phase read it, as the order's twin of draws traces
    (docs/design/data.md, the rules). A phase that skips none records no rule, where it reads on from the
    count of records its mix drew, as every phase did before (a plan of 13 still does)."""

    def rules(self, pipeline: Pipeline) -> dict[str, str]:
        """Rules deciding row order for `pipeline` (`Plan.rules`, docs/design/data.md)."""
        from dew.data.balance import balance_rules
        from dew.data.elastic_order import DEALING
        from dew.data.mixing import MIX
        from dew.data.plan import IDENTITY

        mixed = any(isinstance(chain.source, Mixture) for chain in chains(pipeline))
        shuffled = any(isinstance(stage, Shuffle) for stage in _steps(pipeline))
        batched = any(isinstance(stage, Batched) for stage in _steps(pipeline))
        # A memory read's held layouts have left the stage list (`_written`).
        ranked = any(isinstance(stage, Pack) and stage.along and stage.policy == "best-fit"
                     and (stage.numbered or _consumes(chain) or (chain is pipeline and self.stamped))
                     for chain in chains(pipeline) for stage in _written(chain.source, chain.stages))
        drawn = self.in_order and draws_after_expansion(pipeline)[1]
        return {"identity": IDENTITY, **({"shuffle": self.SHUFFLE} if shuffled else {}),
                **({"mix": MIX} if mixed else {}), **({"dealing": DEALING} if self.in_order else {}),
                **({"phases": self.DRAWN} if self.skipped else {}),
                **({"batched": BatchedGroups.REFUSALS} if batched else {}),
                **({"best_fit": Pack.RANKING} if ranked else {}),
                **({"expanded_draws": EXPANDED_DRAWS} if drawn else {}),
                **(balance_rules(pipeline) if self.training else {})}

    def accepted(self, parent: pygrain.IterDataset, name: str, label: str, **counter: Unpack[_Counter]
                 ) -> Accepted:
        """`parent`'s accepted rows, counted (`Accepted`), warned of past `Loading.warn_over`."""
        return Accepted(parent, name, label, warn_over=self.loading.warn_over, **counter)

    def counting(self, pipeline: Pipeline) -> bool:
        """Whether `pipeline`'s rows carry the source examples they consume (`CONSUMED`): a run bounded in
        examples marks them (`_consumes`), and a phase's mix whose members other phases read on marks each
        of its draws (`stamped`, `dew.data.mixing.Stamping`)."""
        return _consumes(pipeline) or bool(self.stamped)

    def reordered(self, stage: Shuffle | Slice | Limit, rows: pygrain.MapDataset) -> pygrain.MapDataset:
        """`rows` through an order stage (`_reordered`), noted where its windows are not Grain's."""
        length = len(rows)
        if isinstance(stage, Shuffle) and stage.window and length != sys.maxsize and length % stage.window:
            self.noted["windows"] = PassWindows.WINDOWS
        return _reordered(stage, rows)

    def holding(self, pipeline: Pipeline, at: int, hold: Held, *, apart: bool) -> Held:
        """`hold` at `at`, noted (`HOLDING`) where it holds otherwise than before (`completion.earlier`)."""
        written = _written(pipeline.source, pipeline.stages[:at])
        if apart or at > pipeline.batch_at or hold != earlier(pipeline.stages[:at], written,
                                                             counting=self.counting(pipeline)):
            self.noted["completion"] = HOLDING
        return hold

    def held(self, pipeline: Pipeline, at: int) -> Held | None:
        """How a reorder at `at` holds its units' counts (`completion.held`) over the stages written before
        it (`_written`): counted past the bound's marks there, or from a root whose mix stamps its draws."""
        written = _written(pipeline.source, pipeline.stages[:at])
        return held(written, counting=examples_bound(written) is not None or bool(self.stamped))

    @property
    def global_order(self) -> bool:
        return not self.lowering.per_share

    def spreads(self, rows: Rows) -> bool:
        """Whether its workers run its expansion and the record steps after it over each input (`_PerInput`),
        handing on each input's rows in its order: a training read cut per share, over indexed rows."""
        return not self.elastic and self.in_order and isinstance(rows, pygrain.MapDataset)

    @property
    def in_order(self) -> bool:
        """Whether its loading workers read its inputs in their order (`_InputOrder`, `_StreamOrder`), so
        its rows and its position are those a read in none makes, whatever their count: an elastic read's, and
        a training read cut per share of indexed inputs. A stream cut per share reads its
        shards in its workers' own, each worker's shards its own, as a stream is read through and never by
        index: in order, every worker would read the whole stream (`_StreamOrder`). So does a cache of
        steps that drop records, which its workers read as a stream of each input's outputs, its views'
        repeat that stream's (`_carried`), where a read in none repeats the views over its inputs; an
        automatic cache's, which keeps or rejects each input (`_transparent`), is read by index, one output
        an input, as the run without it reads them, so a position either saves resumes in the other."""
        cache = self.lowering.cache
        cached = (cache is not None and not self.lowering.one_to_one
                  and not _transparent(self.lowering.stages[cache]))
        streams = self.read == "streamed" or cached
        return self.elastic or (self.training and not self.global_order and not streams)

    def child(self, index: int) -> _Build:
        """The build of the `index`th corpus a mixture, phases or a concatenation reads, by its own
        analysis, keyed by the name it goes by there (`_member_key`), at its share of the pool."""
        return self._member(index, None if self.pool is None else self._shares[index])

    def member_builds(self, capacities: Sequence[int | None]) -> list[_Build]:
        """All members with their shares of the pool, capped by the shards they can read."""
        if self.pool is None or not capacities:
            return [self.child(index) for index in range(len(self.keys))]
        counts = allocation(self.pool.count, self._weights, tuple(capacities))
        return [self._member(i, Workers(count, self.pool.buffer)) for i, count in enumerate(counts)]

    @functools.cached_property
    def keys(self) -> tuple[str, ...]:
        return _member_keys(strings(self.lowering.order["members"], "mixture members"))

    @functools.cached_property
    def _weights(self) -> tuple[float, ...]:
        return self.lowering.draws or (1.0,) * len(self.keys)

    @functools.cached_property
    def _shares(self) -> tuple[Workers, ...]:
        assert self.pool is not None
        return tuple(Workers(count, self.pool.buffer) for count in allocation(self.pool.count, self._weights))

    def _member(self, index: int, pool: Workers | None) -> _Build:
        loading = self.loading if pool is None else dataclasses.replace(self.loading, workers=pool.count)
        return dataclasses.replace(self, lowering=self.lowering.children[index], loading=loading, pool=pool,
                                   corpus=(*self.corpus, _member_key(self.keys[index])), stamped=frozenset())

    def pooled(self, pipeline: Pipeline) -> _Build:
        """This build with its loading workers moved before the first step that can't carry what it
        drops (`pool`), for a training read cut per share whose steps can drop records: a worker
        whose share of the inputs was all dropped would deliver nothing, and Grain's workers take
        turns, so the read would wait on it forever. Grain advises a read that filters in its
        workers to filter after them instead (`MapDataset.mp_prefetch`). The workers are the ones
        written (`.workers(n)`), else the loading's; a corpus of a mixture that writes its own reads
        in those."""
        count = worker_stage(pipeline, self.loading).count
        written = any(isinstance(stage, Workers) for stage in _steps(pipeline))
        # An elastic read reads its inputs as workers do, by index (`_InputOrder`) or as a stream
        # (`_StreamOrder`), none of them too, so its position is the same whatever their count; after its
        # batch they would read every count-th of its rows.
        pooled = (count or written) and (_dropping(pipeline, self.lowering)
                                         or _streamed_take(pipeline, self.read))
        ordered = self.in_order
        if self.global_order or not self.training or not (ordered or pooled):
            return self
        pool = worker_stage(pipeline, self.loading)
        return dataclasses.replace(self, loading=dataclasses.replace(self.loading, workers=count), pool=pool)

    def owning(self, pipeline: Pipeline) -> _Build:
        """This build reading `pipeline` in the workers it writes, a corpus or a mixture whose
        corpora share them, or else in its share of the read's (`pool`)."""
        written = next((stage for stage in pipeline.stages if isinstance(stage, Workers)), None)
        if self.pool is None or written is None:
            return self
        loading = dataclasses.replace(self.loading, workers=written.count)
        return dataclasses.replace(self, pool=written, loading=loading)

    def pools(self, pipeline: Pipeline, partition: DataPartition) -> dict[str, int]:
        """The loading workers each corpus reads in, as `pooled` shares them out for `partition`'s share
        (`capacities`), by the corpus's place among the mixtures above it, which a position saved under one
        sharing restores only under the same, a corpus a mixture keeps across an edit included."""
        return {key: stage.count for key, stage in self.pool_stages(pipeline, partition).items()}

    def pool_stages(self, pipeline: Pipeline, partition: DataPartition,
                    files: Mapping[tuple, tuple[int | None, ...]] | None = None) -> dict[str, Workers]:
        """The worker stage each corpus reads in (`pools`), its count and the buffer its reader is built
        with: a corpus's own written stage, else its share of its mixture's, by each mixture's whole-file
        shards (`whole_files`) as `files` holds them where given (`whole_files_of`), read where not."""
        build = self.owning(pipeline)
        source = pipeline.source
        if build.pool is None or build.in_order:
            return {}
        if not isinstance(source, Combined):
            return {"/".join(str(key) for key in build.corpus): build.pool}
        shards = build.whole_files(pipeline) if files is None else files.get(build.corpus, ())
        builds = build.member_builds(_capacities(shards, partition))
        return {key: stage for child, member in zip(source.pipelines, builds, strict=True)
                for key, stage in member.pool_stages(child, partition, files).items()}

    def whole_files_of(self, pipeline: Pipeline) -> dict[tuple, tuple[int | None, ...]]:
        """Each mixture's whole-file shards `pipeline` reads (`whole_files`), by the corpus key its build
        reads them under: what `pool_stages` deals any share's workers by, read once."""
        build = self.owning(pipeline)
        source = pipeline.source
        if build.pool is None or build.in_order or not isinstance(source, Combined):
            return {}
        shards = build.whole_files(pipeline)
        found = {build.corpus: shards}
        for child, member in zip(source.pipelines, build.member_builds(_capacities(shards, DataPartition())),
                                 strict=True):
            found.update(member.whole_files_of(child))
        return found

    def whole_files(self, pipeline: Pipeline) -> tuple[int | None, ...]:
        """The shards each corpus `pipeline` mixes is read in where its read streams and its store cannot cut
        them finer (whole compressed files, each a worker's own), so no corpus is dealt more workers than it
        holds shards for each, which the cut refuses (`dew.data.shards._shards`); None for a corpus of
        mixtures or one whose shards subdivide; none where the read is not a streamed mixture's in workers."""
        if self.pool is None or self.read != "streamed" or not isinstance(pipeline.source, Combined):
            return ()
        found: list[int | None] = []
        for child in pipeline.source.pipelines:
            if isinstance(child.source, Combined):
                found.append(None)
                continue
            manifest = base.stream_manifest(child.source, positioned=False)
            found.append(None if manifest.subdivide is not None else len(manifest.shards))
        return tuple(found)

    def stage_seed(self, pipeline: Pipeline, at: int, partition: DataPartition) -> int:
        """The seed of the random stage written at `at` in `pipeline`: the run's seed, the corpus's
        key in each of its mixtures and how many random stages its corpus wrote before this one. No stage
        a read leaves out or runs ahead draws (a cache's prefix, a published generation's steps,
        the steps a memory read runs over the whole source), so this count is the same in every
        read. Grain's default seed counts the datasets between a step and the nearest seeded one
        instead, which those reads and the wrappers a read adds change. A native step is a random
        stage too: the dataset it is handed seeds the random steps it adds by that default.

        A stage after the batch draws for this share's part of each batch, which other shares'
        parts must not repeat, so its seed adds the share where there is more than one."""
        drawn = sum(isinstance(stage, (RandomMap, Native)) for stage in pipeline.stages[:at])
        batched = pipeline.batch_at < at
        share = (partition.index, partition.count) if batched and partition.count > 1 else ()
        key = (self.seed, *self.corpus, drawn, *share)
        return int(np.random.SeedSequence(key).generate_state(1, np.uint32)[0])

    def members(self, pipeline: Pipeline, partition: DataPartition, positioned: bool, *,
                token_bounds: bool = False) -> Iterator[tuple[_Build, Rows, Streak | None]]:
        """The build and the rows of each chain `pipeline` mixes or joins, each by its own analysis
        (`child`). They share its read budget, each reading with its share of the threads and the
        read-ahead: a mix of hundreds of corpora holds what a read of one does, and a corpus whose share
        is no thread reads on the thread that draws from it."""
        nested = children(pipeline)
        builds = self.member_builds(_capacities(self.whole_files(pipeline), partition))
        for build, child in zip(builds, nested, strict=True):
            loading = dataclasses.replace(build.loading, threads=build.loading.threads // len(nested),
                                          read_buffer=build.loading.read_buffer // len(nested))
            build = dataclasses.replace(build, loading=loading)
            rows, streak = build._records(child, partition, carry=positioned, token_bound=token_bounds)
            yield build, namespaced(rows, build.corpus), streak

    def concatenated(self, pipeline: Pipeline, partition: DataPartition, positioned: bool) -> Rows:
        """The rows of the chains `pipeline` joins (`Concatenated`), one member after another: each as its
        own build reads it once through (`dew.data.analysis._once`), joined by index where every member's
        rows are indexed (Grain's concatenation) and read in turn on the reading thread where one is a
        stream (`dew.data.shards._Sequential`, whose position is the member it reads and that member's).
        The join is the read's root: a training read cut per share repeats it unless the pipeline does,
        as it repeats a store's share (`shared`), past its whole shuffle only where the join is read by
        index, which a member cut per share into the streams it counts (a mix's) is not."""
        members = list(self.members(pipeline, partition, positioned))
        indexed = [parent for _, parent, _ in members if isinstance(parent, pygrain.MapDataset)]
        if len(indexed) == len(members):
            rows: Rows = pygrain.MapDataset.concatenate(indexed)
        else:
            streams = [_as_iter(parent, build.loading) for build, parent, _ in members]
            rows = _Sequential(pygrain.MapDataset.range(len(streams)), streams.__getitem__, self.loading)
        if self.share_repeat == 0 or (self.share_repeat and not isinstance(rows, pygrain.MapDataset)):
            rows = self.repeated_after(rows, None, pipeline, 0, _name(pipeline))
        return rows

    def combined(self, pipeline: Pipeline, partition: DataPartition, positioned: bool) -> Rows:
        source = pipeline.source
        if isinstance(source, Concatenated):
            return self.concatenated(pipeline, partition, positioned)
        if not isinstance(source, Mixture):
            raise ValueError("phases need the global phased lowering")
        stated = self.lowering.order.get("shares") == STATED_SHARES
        deficit = source.tokens is not None and not stated
        members = list(self.members(pipeline, partition, positioned, token_bounds=deficit))
        # A run bounded in examples counts each member's where its rows are delivered: each row says the
        # member it was drawn from (`MEMBER`, `counted_members`).
        keys = self.keys
        tagged = bool(self.counted_members(pipeline))
        # A mix whose members later phases read on draws each by its own read, whose positions it saves by
        # key and whose draws it stamps (`Stamping`).
        if not self.stamped and not deficit:
            indexed = [parent for _, parent, _ in members if isinstance(parent, pygrain.MapDataset)]
            if len(indexed) == len(members):
                if not self.training and any(not len(parent) for parent in indexed):
                    return pygrain.MapDataset.source(())
                if tagged:
                    indexed = [parent.map(functools.partial(member_record, member=key))
                               for key, parent in zip(keys, indexed, strict=True)]
                return mixed_indexed(indexed, self.lowering.draws, source.seed)
        # Each member's position under its key; its targets weighed as accepted.
        weighed: _Counter = {"tokens": source.tokens} if source.tokens is not None and stated else {}
        streams = [build.accepted(_as_iter(parent, build.loading), _name(child), _label(child), **weighed)
                   for (build, parent, _), child in zip(members, source.pipelines, strict=True)]
        if tagged:
            streams = [stream.map(functools.partial(member_record, member=key))
                       for key, stream in zip(keys, streams, strict=True)]
        if source.tokens is not None and not stated:
            return TokenDeficit(
                streams,
                source.weights,
                keys,
                tokens=source.tokens,
                names=[_name(child) for child in source.pipelines],
                labels=[_label(child) for child in source.pipelines],
                streaks=[streak for _, _, streak in members],
                stamped=self.stamped,
            )
        # An unseeded mix's end is its members' share-spans, which its indexed read ends at:
        # read as a stream, each member's length is counted at the start (data.md §3). A seeded mix ends
        # before a member is read past its records, where its read's failed pull ends it, so it counts none.
        lengths = ([self.member_records(child, index) for index, child in enumerate(children(pipeline))]
                   if source.seed is None and partition.count == 1 else [None])
        known = [length for length in lengths if length is not None]
        weights = self.lowering.draws
        if not self.training and 0 in known:
            return pygrain.MapDataset.source(())
        end = len(ProportionalSelection(known, weights)) if len(known) == len(lengths) else None
        # A token mix whose members state their counts weighs each by them (`STATED_SHARES`), as its indexed
        # read does (`mixed_indexed`); a record mix by its weights: the draws its workers are shared by
        # (`_Lowering.draws`).
        return KeyedMix(streams, weights, keys, source.seed, stamped=self.stamped, end=end)

    def member_records(self, member: Pipeline, index: int) -> int | None:
        """The records the `index`th member of a mix, `member`, reads before it ends (`dew.data.epochs`),
        counted by an indexed read of it (a JSON lines or CSV file's provisioned offset index, a Parquet
        file's footer); None for one read on without end or of no indexed read, which ends its mix at its
        first failed pull."""
        analyzed = self.lowering.children[index]
        if (isinstance(member.source, Combined) or not member.source.supports("indexed") or analyzed.unending
                or any(isinstance(stage, Repeat) for stage in member.stages)):
            return None
        from dew.data.epochs import held_records

        child = self.child(index)
        # Counted by index in one order, as an epoch is, whatever order the member is read in.
        counting = dataclasses.replace(child, read="indexed", training=False,
                                       lowering=dataclasses.replace(child.lowering, per_share=False),
                                       loading=dataclasses.replace(self.loading, workers=0))
        return held_records(member, counting)

    def counted_members(self, pipeline: Pipeline) -> tuple[tuple[str, str, str], ...]:
        """The members of `pipeline`'s mixture, each's key (`_member_keys`), name and label, where a read
        per share counts each member's source examples where its rows are delivered (a run bounded in
        examples, `_consumes`); none elsewhere, a global order's counting nothing as it reads."""
        source = pipeline.source
        if self.global_order or not isinstance(source, Mixture) or not self.counting(pipeline):
            return ()
        return tuple((key, _name(child), _label(child))
                     for key, child in zip(self.keys, source.pipelines, strict=True))

    def indexed(
        self, pipeline: Pipeline, source: Source, partition: DataPartition, last: int, *, marked: bool = False
    ) -> tuple[Rows, int, Share]:
        """The root of an indexed read, cut to its share by index (`shared`),
        and through its cache when it has one, with the stages it consumed
        and the share's part of a bound in examples over its records (`Share`).

        Without a cache the root is dense: an order batched by index needs a
        record at every position. A source held in memory may hold missing
        records (None), so its root is the records it holds, each keeping its
        source position (`_Present`); a cache rejects a missing record as it reads it (`CachedOutputs`)."""
        records = records_of(source, self.read)
        stored = pygrain.MapDataset.source(records)
        cache = self.lowering.cache
        if cache is None:
            identifiers = source.identifiers if materialized(source) else ()
            present = _Present.of(records) if _in_memory(source) else None
            if present is not None:
                stored = pygrain.MapDataset.source(present)
                identifiers = tuple((int(position),) for position in present.positions)
            elif marked:
                stored = _Marked(stored)
            placed = _Placed(identifiers=identifiers, rows=len(stored))
            rows = stored.map_with_index(placed) if last >= 0 else stored
            def count() -> int | None:
                # A missing record held as a marker is dropped later: a source held in memory, or rows a
                # memory read made, counts its records ahead, and a store's pass holds no count known ahead.
                if present is not None or not marked:
                    return len(stored)
                if _in_memory(source) or materialized(source):
                    return sum(records[index] is not None for index in range(len(records)))
                return None

            return self.shared(rows, pipeline, partition), 0, self.dealt(partition, count)
        keyed = _keyed(source)
        if materialized(source) and keyed is not source:
            # A memory read that ran no step before the cache holds the rows of the source it keys,
            # at the places there it states: the cache reads those, its missing inputs skipped.
            records = records_of(keyed, self.read)
            held = np.asarray([identifier[0] for identifier in source.identifiers], np.int64)
            positions = None if len(held) == len(records) else held
        else:
            present = _Present.of(records) if _in_memory(keyed) else None
            positions = None if present is None else present.positions
        stored = _cache_inputs(keyed, records)
        filled, manifest, prefix = _fill(pipeline, keyed, cache, self.read)
        # Read by input, as the source's own rows are: its missing inputs skipped, as the uncached
        # root skips them, and written by the fill; one record for each input reads by index and in
        # the uncached chain's order, the rest as a stream of each input's outputs.
        missing = () if positions is None else np.setdiff1d(np.arange(len(stored)), positions).tolist()
        cached = filled.mapped(stored, manifest, transform=prefix, source=keyed, missing=missing)
        inputs = _Inputs(cached, positions, single=self.lowering.one_to_one)
        identifiers = source.identifiers if materialized(source) else ()
        if positions is not None:
            identifiers = tuple((int(position),) for position in positions)
        placed = (inputs.map_with_index(_Placed(identifiers=identifiers, rows=len(inputs)))
                  if last > cache else inputs)
        view = self.viewed(self.shared(placed, pipeline, partition), pipeline, partition, cache)
        if self.lowering.one_to_one:
            return view, cache + 1, self.dealt(partition, lambda: len(inputs))
        if _transparent(pipeline.stages[cache]):
            # An automatic cache's maps keep or reject each input, one output an input, a record or its
            # marker, read as the uncached run's rows are read and dropped (`record_stage`), so a position
            # either saves resumes in the other, the cache on or off (row 803); a chain's own cache keeps
            # the form its positions saved.
            single = view.map(CachedOne())
            if self.in_order:
                # Read by index in its inputs' order, as the uncached run's workers read them (`in_order`).
                return single, cache + 1, None
            kept = (_as_iter(single, self.loading) if marked
                    else self.accepted(_as_iter(single, self.loading), _name(pipeline), _label(pipeline)))
            return kept, cache + 1, None
        # A stage on a thread pool of its own among the cached steps reads that many inputs at once, as the
        # read's threads do (`dew.data.compile._build`).
        flat = gx.FlatMapIterDataset(_as_iter(view, self.loading), CachedOutputs())
        return (flat if marked else self.accepted(flat, _name(pipeline), _label(pipeline))), cache + 1, None

    @property
    def stream_loading(self) -> Loading:
        """The loading a stream's shards are cut and read by: an elastic read's every loading worker reads
        the whole stream (`_StreamOrder`), so its shards are cut and dealt as one reader without workers
        cuts them, whatever their count, and a store of one shard admits them; any other read's its own,
        each worker its own shards (row 1896)."""
        return dataclasses.replace(self.loading, workers=0) if self.elastic else self.loading

    def sharded(
        self, pipeline: Pipeline, source: Source, partition: DataPartition, last: int, *, marked: bool = False
    ) -> tuple[pygrain.IterDataset, int, Share]:
        """The root of a streamed read, the stages it consumed and the share's part of a bound in examples
        over its shards (`Share`): the cache prefix runs inside the cache's shard readers, and the record
        steps before an interleave run inside each shard, which the interleave flattens where it is
        written."""
        stages = pipeline.stages
        cache, interleave = self.lowering.cache, self.lowering.interleave
        start = 0 if cache is None else cache + 1
        transparent = cache is not None and _transparent(pipeline.stages[cache])
        shards = base.stream_manifest(source, positioned=last >= 0 and (cache is None or last < cache))
        if cache is not None:
            filled, manifest, prefix = _fill(pipeline, source, cache, self.read)
            cut_for = _positioned(shards, partition, self.stream_loading) if 0 <= last < cache else shards
            # A stream cut finer than its store for its readers fills none (`fills`, row 11948).
            shards = dataclasses.replace(cut_for, reader=filled.streamed(
                cut_for.reader, manifest, transform=prefix, pool=prefix.pool, source=source,
                transparent=transparent, shard_count=len(cut_for.shards), writes=fills(shards, cut_for)))
        shards = _positioned(shards, partition, self.stream_loading) if last >= start else shards
        written = stages[start : start if interleave is None else interleave]
        local = tuple(stage for stage in written if isinstance(stage, _LOCAL))
        steps = _ShardSteps(shards.reader, local, cache is not None, _name(pipeline), _label(pipeline),
                            self.stream_loading, transparent)
        shards = dataclasses.replace(shards, reader=steps)
        consumed = start if interleave is None else interleave + 1
        # A shard's stated rows are the examples it holds where the bound is only where nothing before
        # the bound drops any: a cache's own steps, which its shards' readers run, among them.
        ran = (*stages[:cache], *local) if cache is not None else local
        dropping = any(_drops(stage) for stage in ran)
        examples = None if dropping else self.dealt_examples(pipeline, partition, consumed)
        places, held = None, None
        if examples is not None:
            # An endless read's places among the bound, which its interleave reads alone; a read a later
            # repeat replays, its rows of every pass the bound reaches (`dew.data.shards`).
            places = bounded_places(shards, partition=partition, seed=self.seed, loading=self.stream_loading,
                                    epochs=self.lowering.epochs, examples=examples)
            held = sum(taken for _, taken in places) if places is not None else shards_bounded(
                shards, partition=partition, seed=self.seed, loading=self.stream_loading,
                epochs=self.lowering.epochs, examples=examples)
        # Shards that state no rows hand out a bound held in examples by example, as a pool deals its shares
        # theirs (`DataPartition.bounded`), each loading worker reading its own part of it.
        quota = None if examples is None or held is not None else partition.bounded(examples)
        rows = self.streamed(shards, pipeline, partition, places, quota)
        if not marked and dropping:
            rows = self.accepted(rows, _name(pipeline), _label(pipeline))
        return rows, consumed, None if held is None else (lambda _: held)

    def dealt(self, partition: DataPartition, records: Callable[[], int | None]) -> Share:
        """A per-share training read's part of a bound in examples over an indexed root of `records()` a
        pass, each share cut its records `index :: count` (`shared`), counted only where a bound asks;
        None for a read in one order, which takes the bound before it cuts its shares. A pass of no count
        known ahead deals the examples themselves (`DataPartition.bounded`)."""
        if self.global_order or not self.training:
            return None
        return lambda examples: partition.bounded(examples, records())

    def bound_at(self, pipeline: Pipeline, partition: DataPartition) -> int | None:
        """Where a per-share training read of several shares holds a run's bound in examples, the limit
        before its marks (`examples_bound`), which each share reads its part of (`DataPartition.bounded`);
        None for a read in one order, or of one share read by fewer than two loading workers, which takes
        the bound whole before it cuts its shares. Each loading worker reads its own slice of its share's
        root (`dew.data.shards`), a copy of the stages after it, so a bound the workers would each take whole
        is dealt to their slices as a pool's shares are dealt theirs."""
        one_reader = partition.count == 1 and worker_stage(pipeline, self.loading).count < 2
        if self.global_order or not self.training or one_reader:
            return None
        return examples_limit(pipeline.stages)

    def dealt_examples(self, pipeline: Pipeline, partition: DataPartition, consumed: int) -> int | None:
        """The bound's examples (`bound_at`) where the root deals them to the shares as it deals its source:
        no stage between the root's `consumed` stages and the bound drops a record, and none before the
        bound, a cache's included, changes the pass a repeat reads (a slice or a take); None otherwise,
        where the examples themselves are dealt."""
        at = self.bound_at(pipeline, partition)
        if at is None or any(_drops(stage) for stage in pipeline.stages[consumed:at]) or any(
                isinstance(stage, (Slice, Limit)) for stage in pipeline.stages[:at]):
            return None
        return _bound(pipeline, at)

    def shared(
        self, rows: pygrain.MapDataset, pipeline: Pipeline, partition: DataPartition
    ) -> pygrain.MapDataset:
        """The share of an indexed root that a per-share training read takes,
        repeated unless the pipeline repeats it, here or past the whole shuffle it begins with
        (`share_repeat`). Both are views by index, so a cache under them still keys each row by its place in
        the source."""
        if self.global_order or not self.training:
            return rows
        rows = rows[partition.cut()]
        if self.share_repeat == 0:
            rows = _repeated(rows, None, _name(pipeline), self.loading)
        return rows

    @property
    def share_repeat(self) -> int | None:
        """Where a training read cut per share repeats an order that repeats nowhere (`shared`,
        `concatenated`), as the index of the stage it comes before (`_Lowering.passes_at`): past the whole
        shuffle its rows reach by index, else at its root (0), as a read restored to a position naming no
        such repeat (`unnamed`, `dew.data.plan.SINCE`) goes on reading; None where it repeats none."""
        if self.global_order or not self.training or self.lowering.repeated:
            return None
        return 0 if "passes" in self.unnamed else self.lowering.passes_at

    def passing(self, rows: Rows, pipeline: Pipeline, at: int) -> Rows:
        """`rows` past `pipeline`'s stage `at`, repeated where a share's repeat stands after it
        (`share_repeat`): each pass then draws each of the share's rows once in an order of its own, which
        its positions name (`PASSES`)."""
        if self.share_repeat != at + 1:
            return rows
        self.noted["passes"] = PASSES
        return self.repeated_after(rows, None, pipeline, at + 1, _name(pipeline))

    def repeated_after(self, rows: Rows, epochs: int | None, pipeline: Pipeline, at: int, name: str) -> Rows:
        """`rows`, read through `pipeline`'s first `at` steps, repeated (`repeated`), written or a share's
        own (`share_repeat`): a stream's passes replay its first (`PassesIterator`) but for their own pass of
        the indexed rows under it where they advance, so only a step that varies, or then a cut past a
        shuffle of those rows, may make another row on a later pass (`moved`), the chains it reads in place
        of a store among them (`joined_moves`), and a pass that yields none is certain to repeat where every
        pass is empty where the first is (`Moves.empties`: row 21532's review, a join's own repeat, which no
        step writes, was certain whatever its members did; row 21596, a join's members filtered before its
        cut were read as a pass a later one might fill)."""
        joined = joined_moves(pipeline, self.reordered_at, advancing=self.advancing)
        moves = moved(pipeline.stages[:at], advancing=self.advancing, reordered=self.reordered_at(pipeline),
                      joined=joined)
        certain = not moves.empties
        return self.repeated(rows, epochs, name, certain=certain, varying=() if certain else moves.varying)

    def reordered_at(self, pipeline: Pipeline) -> frozenset[int]:
        """The places in `pipeline`'s steps of the shuffles this build lowered over its indexed rows
        (`reordering`)."""
        return frozenset(place for owner, place in self.reordering if owner == id(pipeline))

    @property
    def advancing(self) -> bool:
        """Whether a stream this build repeats reads each pass as its own pass of the indexed rows under it
        (`dew.data.plan.STREAM_PASSES`): not where the position it reads on from names none (`unnamed`)."""
        return "stream_passes" not in self.unnamed

    def counts_draws(self, rule: str = "stream_draws") -> bool:
        """Whether draws over a stream count on past a repeat's pass by `rule` (`STREAM_DRAWS`, Dew's random
        steps'; `NATIVE_DRAWS`, a program's Grain step's), named so: not where the position it reads on from
        names none, whose passes drew as the first did (the review of row 21652's fix; row 21676)."""
        counts = rule not in self.unnamed
        self.noted.update({rule: DRAW_RULES[rule]} if counts else {})
        return counts

    def repeated(self, rows: Rows, epochs: int | None, name: str, *, certain: bool = True,
                 barren: bool = False, varying: tuple[str, ...] = ()) -> Rows:
        """`rows` repeated (`_repeated`): a stream's passes each its own pass of the indexed rows under it
        where this build is `advancing`, which its positions name (`STREAM_PASSES`)."""
        advancing = self.advancing and not isinstance(rows, pygrain.MapDataset)
        if advancing:
            self.noted["stream_passes"] = STREAM_PASSES
        return _repeated(rows, epochs, name, self.loading, certain=certain, barren=barren, varying=varying,
                         advancing=advancing)

    def streamed(
        self, shards: ShardManifest, pipeline: Pipeline, partition: DataPartition,
        places: Sequence[tuple[Shard, int]] | None = None, quota: int | None = None,
    ) -> pygrain.IterDataset:
        interleave = None if self.lowering.interleave is None else pipeline.stages[self.lowering.interleave]
        return streamed(
            shards,
            name=_label(pipeline),
            partition=partition,
            seed=self.seed if self.training else None,
            cycle_length=interleave.cycle_length if isinstance(interleave, Interleave) else 1,
            loading=self.stream_loading,
            epochs=self.lowering.epochs if self.training else 1,
            places=places,
            quota=quota,
        )

    def root(self, pipeline: Pipeline, partition: DataPartition, last: int, pooled: bool
             ) -> tuple[Rows, int, Share]:
        source = pipeline.source
        if isinstance(source, Combined):
            return self.owning(pipeline).combined(pipeline, partition, last >= 0), 0, None
        if self.read == "streamed":
            return self.sharded(pipeline, source, partition, last, marked=pooled)
        native = next((isinstance(stage, Native) for stage in pipeline.stages
                       if not isinstance(stage, (Shuffle, Slice, Limit, Repeat))), False)
        return self.indexed(pipeline, source, partition, last, marked=pooled and not native)

    def records(self, pipeline: Pipeline, partition: DataPartition, *, carry: bool = False,
                over: DataPartition | None = None) -> Rows:
        """The rows before the batch. A global order comes back indexed,
        whole, for `batches` to cut into shares; a per-share order comes back
        as this share's stream of accepted rows, an elastic read's as the whole order its readers' partition
        (`over`) cuts."""
        return self._records(pipeline, partition, carry=carry, token_bound=False, over=over)[0]

    def _records(self, pipeline: Pipeline, partition: DataPartition, *, carry: bool, token_bound: bool,
                 over: DataPartition | None = None) -> tuple[Rows, Streak | None]:
        pipeline = _for_read(pipeline, self.read)
        source = pipeline.source
        last, layout, root_last = position_span(pipeline.stages, carry,
                                                global_layout=self.global_order or self.elastic)
        # This corpus's own workers, where they read its first steps (`pooled`): those steps keep
        # each record they drop as a marker, which the reading process drops after them.
        pool = self.owning(pipeline).pool
        pooled = (pool is not None and (pool.count > 0 or self.in_order)
                  and not isinstance(source, Combined))
        rows, consumed, share = self.root(pipeline, partition, root_last, pooled)
        # This share's part of a run's bound in examples: as the root deals it where it can
        # (`dealt_examples`), else the examples themselves dealt every count-th. A share it deals none reads
        # none, and its pool steps it emptied (`dew.training._fit.pooled_read`).
        at, quota = self.bound_at(pipeline, partition), None
        if at is not None:
            examples = _bound(pipeline, at)
            dealt = share if self.dealt_examples(pipeline, partition, consumed) is not None else None
            held = None if dealt is None else dealt(examples)
            quota = partition.bounded(examples) if held is None else held
            if not quota:
                # Nothing to read, counted as the share's rows are, so every share's position is alike.
                empty = pygrain.MapDataset.source(()).to_iter_dataset()
                return self.delivered(empty, pipeline, counting=False, examples=False), None
        # A cache read as a stream of each input's outputs marks what it drops from the start, as do
        # the steps a streamed read runs inside each shard.
        marked = self.lowering.cache is not None and (self.read == "streamed" or not self.lowering.one_to_one)
        marked = marked or any(_drops(stage) for stage in pipeline.stages[:consumed])
        carried = (_carried(pipeline, consumed, marked=marked, windows=self.in_order and not self.elastic)
                   if pooled and pool is not None else -1)
        carried, spreading = self.hand_off(pipeline, consumed, carried, rows, marked=marked)
        # Where its workers expand each input and whether the reading process counts its inputs as source
        # examples (`unspread`): None where they spread nothing yet.
        spread: tuple[int, bool] | None = None
        ran, counting, examples = consumed, _counts_own_rows(pipeline), False
        # Where an endless repeat of indexed rows is written, and the rows of each of its passes.
        passes: tuple[int, int] | None = None
        for index, stage in enumerate(pipeline.stages[consumed:], start=consumed):
            if index < ran:
                continue
            streamed = not isinstance(rows, pygrain.MapDataset)
            taken = isinstance(stage, Limit) and index != examples_limit(pipeline.stages)
            if index < carried and (isinstance(stage, Native) or taken) and streamed:
                # What a Grain step drops from a stream leaves no marker, and a take of a stream counts
                # what every worker reads (`_streamed_take`): the workers hand on before either.
                carried = index
            if index == carried and pool is not None:
                rows = self.handed_on(rows, pipeline, partition, pool, carried, spread,
                                      streak=self.barren_bound(pipeline, passes, carried, partition))
            if isinstance(stage, (BatchStage, MapBatch)):
                break
            if index == self.lowering.absorbed:
                continue
            if isinstance(stage, Prefetch) and self.global_order:
                continue
            if isinstance(stage, Workers) and pool is not None:
                continue
            if spreading and isinstance(stage, FlatMap) and index < carried:
                # The expansion and the record steps after it, to the hand-off, over each input in the
                # workers; the reading process counts what they hand on (`unspread`).
                rows, spread, examples, counting, ran = self.spread(
                    rows, pipeline, index, carried, last, examples=examples, counting=counting)
                continue
            if isinstance(stage, FlatMap) and stage.examples and not self.global_order and counting:
                # The corpus's counts are of its source examples (`FlatMap.examples`): a run bounded in
                # examples counts each where its last row is delivered, as the row says (`CONSUMED`, less
                # those it carries for refused ones, `REFUSED`), in the reading process; any other counts
                # each before the objective's step makes rows of it, and not again after, nor where a
                # memory read made rows of them before (`_counts_rows`).
                examples, counting = True, self.counting(pipeline)
                rows = rows if counting else self.accepted(_as_iter(rows, self.loading), _name(pipeline),
                                                      _label(pipeline), rows=_counts_rows(pipeline, index))
            if record_stage_of(stage):
                # The record steps from here run as one operator (`_run`), up to where the workers
                # hand their rows on.
                run = _run(pipeline.stages, index, carried if index < carried else len(pipeline.stages),
                           marked=index < carried, indexed=isinstance(rows, pygrain.MapDataset))
                ran = index + len(run)
                rows = self.record_stage(rows, run, pipeline, partition, index, marked=index < carried,
                                         unplaced=index <= last < ran,
                                         streak=self.barren_bound(pipeline, passes, ran, partition))
            elif index < carried and isinstance(stage, Repeat) and not isinstance(rows, pygrain.MapDataset):
                # A worker's inputs hold a marker for each record dropped, so a pass with nothing
                # in it holds no input: that worker reads no more, and the others read on.
                repeated = self.repeated(rows, stage.epochs, _name(pipeline), barren=True)
                rows = _Ended(_as_iter(repeated, self.loading))
            elif index < carried and isinstance(stage, Native):
                rows = self.stage(rows, stage, pipeline, partition, index)
                if isinstance(rows, pygrain.MapDataset):
                    # What a Grain step drops from indexed rows reads as None, which a marker stands for.
                    rows = _Marked(rows, "grain")
                elif pool is not None:
                    # It made a stream, whose drops leave no marker: the workers hand on after it, and
                    # a worker whose inputs it drops whole holds the others up (docs/design/data.md).
                    rows = self.handed(rows, pipeline, partition, pool, index + 1)
                    carried = -1
            else:
                endless = isinstance(stage, Repeat) and stage.epochs is None
                if endless and isinstance(rows, pygrain.MapDataset):
                    passes = index, len(rows)
                if index == at and quota is not None:
                    stage = Limit(quota)
                rows = self.stage(rows, stage, pipeline, partition, index)
                if index == layout:
                    rows = rows.map_with_index(_Placed(rows=len(rows) if isinstance(rows, pygrain.MapDataset)
                                                       else None))
        if carried == len(pipeline.stages) and pool is not None:
            rows = self.handed_on(rows, pipeline, partition, pool, carried, spread,
                                  streak=self.barren_bound(pipeline, passes, carried, partition))
        streak = self.token_streak(pipeline, partition, passes) if token_bound else None
        batching = pipeline.batching
        if (self.training and isinstance(batching, BatchStage) and batching.balance is not None
                and not (isinstance(rows, pygrain.MapDataset) and self.global_order)):
            # A global order's indexed rows are balanced whole by block as they are batched (`batch_order`).
            rows = balancing.streamed(self, _as_iter(rows, self.loading), pipeline, partition, over)
        return self.delivered(rows, pipeline, counting=counting, examples=examples), streak

    def skipping(self, rows: pygrain.MapDataset, pipeline: Pipeline, at: int) -> pygrain.MapDataset:
        """`rows` at `pipeline`'s stage `at`, past the places of its corpus the run trained already where the
        stage is the slice a phase continues it from (`skipped`, written after its first repeat)."""
        skips = self.skipped.get(self.corpus)
        repeat = None if skips is None else pipeline.repeat_at
        return rows if skips is None or repeat is None or at != repeat + 1 else Skipping(rows, *skips)

    def hand_off(self, pipeline: Pipeline, consumed: int, carried: int, rows: Rows, *,
                 marked: bool) -> tuple[int, bool]:
        """Where a pooled read's workers hand its rows on, `carried` (`_carried`) at the latest, an in-order
        read's before what its workers can't read in its order (`_handoff`); and whether they spread each
        input (`spreads`)."""
        spreading = self.spreads(rows)
        if self.in_order and carried >= 0:
            # A read cut per share runs its Grain steps in its workers over its indexed rows, as a read in
            # none does, and hands on after one that makes a stream (`records`); an elastic read before it.
            carried = min(carried, _handoff(pipeline.stages, consumed, marked=marked, elastic=self.elastic,
                                            spread=spreading))
        return carried, spreading

    def spread(self, rows: Rows, pipeline: Pipeline, at: int, carried: int, last: int, *, examples: bool,
               counting: bool) -> tuple[Rows, tuple[int, bool], bool, bool, int]:
        """`rows` through the record stages from the expansion at `at` to the hand-off at `carried`, over
        each input in its workers (`_PerInput`), none of them drawing (`_handoff`); the spread `handed_on`
        reads, whether the read counts its examples and its rows (`records`), an
        objective's expansion counting the source examples it makes rows of (`FlatMap.examples`), and the
        stage the read goes on from."""
        stage = pipeline.stages[at]
        counted = isinstance(stage, FlatMap) and stage.examples and counting
        examples, counting = (True, self.counting(pipeline)) if counted else (examples, counting)
        # The hand-off ends a spread at its first stage that is no record step (`_handoff`).
        run = tuple(stage for stage in pipeline.stages[at:carried] if record_stage_of(stage))
        assert len(run) == carried - at, "a spread runs record steps alone"
        assert isinstance(rows, pygrain.MapDataset), "a spread read's rows are indexed to its expansion"
        spread = rows.map(_PerInput(_Rows(run, unplaced=at <= last < carried)))
        return spread, (at, counted and not counting), examples, counting, carried

    def handed_on(self, rows: Rows, pipeline: Pipeline, partition: DataPartition, pool: Workers, carried: int,
                  spread: tuple[int, bool] | None, *, streak: Streak | None) -> Rows:
        """`rows` handed on by its workers at `carried` (`handed`), each spread input as its rows where the
        workers spread them from the expansion `spread` names (`unspread`)."""
        rows = self.handed(rows, pipeline, partition, pool, carried, streak=streak)
        if spread is None:
            return rows
        at, counted_inputs = spread
        return self.unspread(rows, pipeline, at, carried, counted_inputs, streak=streak)

    def unspread(self, rows: Rows, pipeline: Pipeline, at: int, carried: int, counted_inputs: bool, *,
                 streak: Streak | None) -> pygrain.IterDataset:
        """A spread read's inputs (`_PerInput`) as the reading process reads them: counted as source examples
        where its expansion is an objective's and the run counts them before it (`counted_inputs`), as a read
        that expands in the reading process counts them, then as their rows, what the steps from the
        expansion at `at` to the hand-off at `carried` dropped counted after them as theirs are."""
        if counted_inputs:
            rows = self.accepted(_as_iter(rows, self.loading), _name(pipeline), _label(pipeline),
                            rows=_counts_rows(pipeline, at))
        rows = gx.FlatMapIterDataset(_as_iter(rows, self.loading), _Unspread())
        if any(_drops(stage) for stage in pipeline.stages[at:carried]):
            rows = self.accepted(rows, _name(pipeline), _label(pipeline), streak=streak,
                            rows=_counts_rows(pipeline, carried), members=self.counted_members(pipeline))
        return rows

    def delivered(self, rows: Rows, pipeline: Pipeline, *, counting: bool, examples: bool) -> Rows:
        """`rows` as `pipeline` delivers them to its batch, counted where it counts its own (`counting`, of
        the source examples they complete where `examples`); a mixture a run bounds in examples counts
        each member's here (`counted_members`)."""
        if self.global_order:
            return rows
        if counting:
            rows = self.accepted(_as_iter(rows, self.loading), _name(pipeline), _label(pipeline),
                            rows=examples or _counts_rows(pipeline, len(pipeline.stages)), examples=examples)
        if members := self.counted_members(pipeline):
            # Its members' counts, beside what the mixture counts of its own (behind a step of Grain's).
            rows = self.accepted(_as_iter(rows, self.loading), _name(pipeline), _label(pipeline), rows=False,
                            members=members, credits=True)
        return rows

    SHUFFLE: ClassVar[str] = "corpus-key"
    """The `shuffle` rule a plan of a shuffled read records (`ordered`): each shuffle's seed keyed by its
    corpus's own key. A behaviour change of it is a new value (docs/design/data.md, the rules)."""

    def ordered(self, stage: Shuffle) -> Shuffle:
        """`stage` as this build reads it: a shuffle draws from its seed and its corpus's own key, the one
        it goes by in the mixture that reads it (`corpus`'s last), or, read outside any, its name's where it
        was given one (`named`), so corpora of one length shuffled by one seed read in orders of their own,
        and a named corpus reads one order whichever others a mixture holds, however deep, and alone, as a
        later phase continues it (row 3840); an unnamed chain read outside any mixture, by its seed alone."""
        key = self.corpus[-1] if self.corpus else self.named
        if key is None:
            return stage
        keyed = hashlib.blake2b(repr((stage.seed, key)).encode(), digest_size=4).digest()
        return dataclasses.replace(stage, seed=int.from_bytes(keyed, "big"))

    def cut_after(self, partition: DataPartition) -> int:
        """The shares `partition`'s cut takes of the rows a read's stages make (`_same_each_pass`): its count
        where the read cuts one global order after them, 1 where it reads per share, cutting its inputs
        before any stage, so its passes hold its own records whatever a shuffle draws."""
        return partition.count if self.global_order else 1

    def token_streak(self, pipeline: Pipeline, partition: DataPartition, passes: tuple[int, int] | None
                     ) -> Streak | None:
        """An endless member's complete local pass, as seen by the token filter after its last stage."""
        if (passes is None and self.training and self.read != "streamed" and not self.global_order
                and not self.lowering.repeated and not isinstance(pipeline.source, Combined)):
            raw = base.asked(pipeline.source, ("rows",)).get("rows")
            if isinstance(raw, int):
                passes = -1, len(range(raw)[partition.cut()])
        streak = self.barren_bound(pipeline, passes, len(pipeline.stages), partition)
        pool = self.owning(pipeline).pool
        if streak is not None and pool is not None and not self.in_order:
            size = partition.rows(self.grouped or self.batch)
            streak = streak.reordered(pool.count, size)
        return streak

    def barren_bound(self, pipeline: Pipeline, passes: tuple[int, int] | None, ran: int,
                     partition: DataPartition) -> Streak | None:
        """The rejection bound for this stage and the share its root deals."""
        return barren_bound(pipeline.stages, passes, ran, self.cut_after(partition))

    def stage(self, rows: Rows, stage: Stage, pipeline: Pipeline, partition: DataPartition, at: int, *,
              counted: bool = True) -> Rows:
        """`rows` through `stage`, written at `at` in `pipeline`, a shuffle as this build orders it
        (`ordered`): a shuffle of every record (`Shuffle.streamed`) within its streamed window where `rows`
        stream (`Shuffle.streaming`), whole where they are indexed, holding the counts of the examples its
        units carry where `held` says (an order of what the units are, `counted` False, holds none)."""
        if isinstance(stage, Shuffle):
            if isinstance(rows, pygrain.MapDataset):  # Whole, in windows or by blocks: each reads its epoch.
                self.reordering.add((id(pipeline), at))
            stage = self.ordered(stage if isinstance(rows, pygrain.MapDataset) else stage.streaming())
        if record_stage_of(stage):
            return self.record_stage(rows, (stage,), pipeline, partition, at)
        if isinstance(stage, Shuffle) and (blocks := stage.block_shards) is not None:
            return self.block_shuffle(rows, stage, blocks, pipeline, partition)
        if isinstance(stage, Repeat):
            share = f"{_name(pipeline)} (share {partition.index} of {partition.count})"
            return self.repeated_after(rows, stage.epochs, pipeline, at, share)
        if isinstance(stage, Shuffle) and counted and (hold := self.held(pipeline, at)) is not None:
            # Each example's count waits for every unit holding a piece of it (`dew.data.completion`): a row
            # before the batch, a batch after it; an indexed order's in place, a window's table at a time.
            units = BATCHES if at > pipeline.batch_at else ROWS
            if isinstance(rows, pygrain.MapDataset) and (stage.window or len(rows) != sys.maxsize):
                order = functools.partial(self.reordered, stage)
                hold = self.holding(pipeline, at, hold, apart=True)
                held_rows = released_in_place(rows, order, hold, units, blocks=evenly(stage.window))
                return self.passing(self.skipping(held_rows, pipeline, at), pipeline, at)
            hold = self.holding(pipeline, at, hold, apart=False)
            numbered = Numbered(_as_iter(rows, self.loading), reach=hold.reach, units=units)
            ends = not order_reach(pipeline.stages[:at], self.lowering.parts_unending)[0]
            if self.read == "memory" and ends:  # Its stream read through once, as before, placing each count.
                return released(numbered, stage.window, stage.seed, units)
            if stage.window is not None:  # Released as each is drawn, however far the stream reads.
                return Completed(WindowShuffle(numbered, window=stage.window, seed=stage.seed), units)
            raise ValueError(f"the shuffle of every row in {_name(pipeline)} never ends: shuffle in a window")
        if isinstance(stage, (Shuffle, Slice, Limit)) and isinstance(rows, pygrain.MapDataset):
            return self.passing(self.skipping(self.reordered(stage, rows), pipeline, at), pipeline, at)
        if isinstance(stage, Shuffle) and stage.window is not None:
            rows = WindowShuffle(_as_iter(rows, self.loading), window=stage.window, seed=stage.seed)
        elif isinstance(stage, (Shuffle, Slice)):
            if not isinstance(rows, pygrain.MapDataset):
                raise ValueError(f"{type(stage).__name__} in {_name(pipeline)} needs an indexed pipeline")
        elif isinstance(stage, Limit):
            rows = Cut(_as_iter(rows, self.loading), stage.count)
        elif isinstance(stage, Prefetch):
            rows = gx.ThreadPrefetchIterDataset(
                _as_iter(rows, self.loading), prefetch_buffer_size=stage.buffer
            )
        elif isinstance(stage, Workers):
            # A column too small for a shared segment of its own crosses pickled (`SHARED_BYTES`).
            options = gx.DatasetOptions(min_shm_size=SHARED_BYTES)
            mirrored = WorkerMirrors(_as_iter(rows, self.loading))
            absl_flags_parsed()
            rows = gx.WithOptionsIterDataset(mirrored, options).mp_prefetch(
                pygrain.MultiprocessingOptions(
                    num_workers=stage.count, per_worker_buffer_size=stage.buffer
                ),
                worker_init_fn=functools.partial(started_worker, tables=self.tables),
            )
        elif isinstance(stage, Native):
            # Cache fills read through an iterator owning them (`_Filled`); its draws count on (row 21676).
            given = _as_iter(rows, self.loading) if _fills(rows) else rows
            rows = drawn_native(given, stage.function, self.stage_seed(pipeline, at, partition),
                                ruled=self.counts_draws, name=_identity(stage).name)
        elif isinstance(stage, Batched) and stage.same_rows and isinstance(rows, pygrain.MapDataset):
            # Its groups the order's own records (rows 9007, 9784), as many held as its reads hold (9711).
            rows = _GroupedRows(rows, BatchedGroups(stage), stage.size,
                                groups_held(pipeline.stages[at + 1:], stage.size, self.loading.threads))
        elif isinstance(stage, Batched):
            groups = _as_iter(rows, self.loading).batch(stage.size, drop_remainder=False, batch_fn=list)
            rows = gx.FlatMapIterDataset(groups, BatchedGroups(stage))
            # A group it makes no rows of is refused and counted here, its examples carried to the next row.
            rows = self.accepted(rows, _name(pipeline), _label(pipeline), rows=False,
                            members=self.counted_members(pipeline))
        else:
            return self.layout_stage(rows, stage, pipeline, at)
        return rows

    def layout_stage(self, rows: Rows, stage: Stage, pipeline: Pipeline, at: int) -> Rows:
        """`rows` through `stage`, a layout step written at `at` in `pipeline`."""
        if isinstance(stage, TokenSplit):
            if not isinstance(rows, pygrain.MapDataset):
                raise ValueError(f"token split in {_name(pipeline)} needs a finite indexed order")
            resolved = (self.corpus, at, stage, len(rows))
            rows = _TokenSplit(rows, stage, self.spans.get(resolved))
            self.spans.setdefault(resolved, rows.spans)
        elif isinstance(stage, (Pack, Windows)):
            ruled = _Ruled(_as_iter(rows, self.loading), stage, consumed=self.counting(pipeline),
                           members=bool(self.counted_members(pipeline)), drawn=bool(self.stamped))
            rows = self.targeted(ruled, stage.fields[0], pipeline, at + 1)
        elif isinstance(stage, Artifact):
            if not isinstance(rows, pygrain.MapDataset) or isinstance(pipeline.source, Combined):
                raise ValueError("a cache belongs on each corpus's indexed rows, before mix, concat and "
                                 "interleave")
            prefix = pipeline.stages[: pipeline.stages.index(stage)]
            manifest = _cache_manifest(pipeline.source, prefix, self.read)
            rows = _filled(stage).mapped(rows, manifest)
        elif not isinstance(stage, Interleave):
            raise ValueError(f"{type(stage).__name__} in {_name(pipeline)} has no lowering here")
        return rows

    def targeted(self, windows: pygrain.IterDataset, field: str, pipeline: Pipeline,
                 at: int) -> pygrain.IterDataset:
        """The windows that hold a target of their token `field`, as a memory read's and a packing
        plan's are (`materialize._targeted`, `packing.plan_windows`): one with nothing to predict
        is counted as zero_targets and left out, so how a run reads does not change its steps. Its
        counter stands before the stage at `at` (`_counts_rows`)."""
        return self.accepted(windows, _name(pipeline), _label(pipeline), tokens=ValidTargets(field),
                        rows=_counts_rows(pipeline, at), members=self.counted_members(pipeline))

    def block_shuffle(self, rows: Rows, stage: Shuffle, blocks: int, pipeline: Pipeline,
                      partition: DataPartition) -> Rows:
        """`stage`'s shuffle of `rows` by blocks of `blocks` physical shards (`Shuffle.block_shards`)."""
        from dew.data.ordering import BlockShuffle

        if not isinstance(rows, pygrain.MapDataset) or not isinstance(pipeline.source, _Locality):
            raise ValueError(
                f"block shuffle of {_name(pipeline)} needs an indexed source with physical shard counts"
            )
        sizes, _ = pipeline.source.locality()
        if not self.global_order and self.training:
            # Each shard's records this share holds: every count-th from its index on.
            shards = Ranges(tuple(sizes))
            sizes = tuple(
                max(
                    0,
                    math.ceil((shards.start(index) + size - partition.index) / partition.count)
                    - math.ceil((shards.start(index) - partition.index) / partition.count),
                )
                for index, size in enumerate(sizes)
            )
        return BlockShuffle(rows, sizes, blocks, stage.seed)

    def viewed(self, rows: Rows, pipeline: Pipeline, partition: DataPartition, cache: int) -> Rows:
        """`rows`, a cache's inputs, through the views of them written before the cache
        (`_VIEWS`: shuffles, repeats, slices, takes), where and as the uncached chain applies them:
        each input's cached outputs follow it, as its record steps would make them after the view."""
        for at, stage in enumerate(pipeline.stages[:cache]):
            if isinstance(stage, _VIEWS):
                viewed = self.stage(rows, stage, pipeline, partition, at)
                if not isinstance(viewed, pygrain.MapDataset):
                    raise ValueError(f"{type(stage).__name__} before the cache of {_name(pipeline)} reads "
                                     "its inputs as a stream, and the cache is read by index: write it "
                                     "after the cache")
                rows = viewed
        return rows

    def handed(self, rows: Rows, pipeline: Pipeline, partition: DataPartition, pool: Workers, at: int, *,
               streak: Streak | None = None) -> pygrain.IterDataset:
        """`rows`, read by this corpus's loading workers (`pool`), each handing on every row with a marker in
        place of each record its steps dropped, which the reading process drops here, before the stage at `at`
        (`_counts_rows`), counting each by its reason, and refusing a run of rejections of inputs read in
        order two passes long (`Streak`) as certain to go on forever."""
        # A worker hands on its rows and markers a share's batch count at a time, the fields that
        # stack stacked as a batch's are, as many groups in flight as it had batches; an elastic read's
        # a whole batch's count, the same on every topology.
        batch = self.batch if self.grouped is None else self.grouped
        size = batch if self.elastic else partition.rows(batch)
        read = functools.partial(self.read_in, pipeline=pipeline, partition=partition, pool=pool)
        if self.in_order and not isinstance(rows, pygrain.MapDataset):
            # Its rows come as a stream (a streamed read, a cache of each input's outputs), which every
            # worker reads whole, keeping its groups (`_StreamOrder`), and the reading process alone
            # keeps every group: one position, whatever the count of workers it is read in.
            ordered = _StreamOrder(_as_iter(rows, self.loading), size, read, _Grouped,
                                   _Ungrouped(size).flat_map, alone=not pool.count,
                                   carries=self.counts_draws("native_draws"))
            return self.accepted(ordered, _name(pipeline), _label(pipeline), streak=streak,
                            rows=_counts_rows(pipeline, at))
        if self.in_order and isinstance(rows, pygrain.MapDataset):
            handed = _InputOrder(rows, size, read, _Grouped)
        else:
            grouped = _as_iter(rows, self.loading).batch(size, drop_remainder=False, batch_fn=_Grouped())
            handed = self.read_in(grouped, pipeline=pipeline, partition=partition, pool=pool)
            if streak is not None:
                # Each of Grain's W workers reads every W-th input a group at a time, and the reading
                # process takes their groups in turn, so each round of W groups holds W consecutive
                # groups' inputs in another order: a run of rejections spans two rounds more.
                streak = streak.reordered(pool.count, size)
        flat = gx.FlatMapIterDataset(_as_iter(handed, self.loading), _Ungrouped(size))
        return self.accepted(flat, _name(pipeline), _label(pipeline), streak=streak,
                        rows=_counts_rows(pipeline, at))

    def read_in(self, groups: Rows, *, pipeline: Pipeline, partition: DataPartition,
                pool: Workers) -> pygrain.IterDataset:
        """`groups` (`_Grouped`) read by the loading workers of `pool`."""
        return _as_iter(self.stage(_as_iter(groups, self.loading), pool, pipeline, partition,
                                   len(pipeline.stages)), self.loading)

    def record_stage(
        self, rows: Rows, run: tuple[RecordStage, ...], pipeline: Pipeline, partition: DataPartition, at: int,
        *, marked: bool = False, unplaced: bool = False, streak: Streak | None = None,
    ) -> Rows:
        """`rows` through a run of adjacent record stages written from `at` (`_run`), as one Grain
        operator. A run that can drop records drops them after it, counted (`Accepted`), unless its
        rows are `marked`: then each dropped record goes on as a marker for the reading process to
        drop (`handed`). Its random stage draws with the seed it has lowered alone (`stage_seed`)."""
        drawn = next((offset for offset, stage in enumerate(run) if isinstance(stage, RandomMap)), None)
        seed = None if drawn is None else self.stage_seed(pipeline, at + drawn, partition)
        rows = _through(rows, run, _name(pipeline), _label(pipeline), self.loading, seed=seed,
                        unplaced=unplaced)
        if seed is not None and isinstance(rows, pygrain.IterDataset) and self.counts_draws():
            rows = Drawn(rows)  # Its draws over a stream counted on past a repeat's pass.
        if not marked and any(_drops(stage) for stage in run):
            rows = self.accepted(_as_iter(rows, self.loading), _name(pipeline), _label(pipeline),
                            streak=streak, rows=_counts_rows(pipeline, at + len(run)),
                            members=self.counted_members(pipeline))
        return rows

    def batches(self, pipeline: Pipeline, partition: DataPartition, *, fill: bool = True
                ) -> pygrain.DatasetIterator[Batch]:
        """This share's batches, through the stages after the batch."""
        return iter(self.made(pipeline, partition, fill=fill).read)

    def made(self, pipeline: Pipeline, partition: DataPartition, offset: int = 0,
             unnamed: frozenset[str] = frozenset(), *, fill: bool = True) -> Lowered:
        """This share's batches past its batch, as datasets none started, with the rules its lowering took."""
        tables = self.loading.tables_share(pipeline)
        making = dataclasses.replace(self, noted={}, unnamed=unnamed, tables=tables)
        stream, after = making.batched(pipeline, partition, offset, fill=fill)
        return Lowered(making.after_batch(stream, after, pipeline, partition), making.noted)

    def tuned(self, pipeline: Pipeline, *, batches: int | None = None) -> _Build:
        """This build with automatic loading resolved on the whole order from the host's CPUs and
        memory and, over a run of `batches`, the Python its batches take (`Loading.resolved`), its workers
        the same rows in any count
        (`in_order`), and at most one worker per batch of a pass that ends where its rows are indexed
        (`pass_batches`). Each worker past the last batch reads nothing, yet starts a process that imports
        the program and keeps about six pipes open until the reader is collected."""
        loading = self.loading
        if loading.workers != "auto" and not loading.worker_count:
            return self
        if loading.workers == "auto" and not (self.global_order or self.in_order):
            # A read whose rows are its workers' count's (`in_order`) reads in the process, so its rows and
            # its position are one host's and another's alike.
            loading = dataclasses.replace(loading, workers=0)
        if loading.workers == "auto":
            # A global order is read by the batch, as an elastic read is, a batch's count of its inputs a
            # group (`_InputOrder`, `_StreamOrder`); any other order by the record (`batch_order`).
            grouped = self.global_order or self.elastic
            with _closing(self._serial().batched(pipeline, DataPartition())[0]) as sampled:
                loading = loading.resolved(sampled, reads=1 if grouped else self.batch, batches=batches)
        if loading.worker_count and (passed := self.pass_batches(pipeline)) is not None:
            loading = dataclasses.replace(loading, workers=min(loading.worker_count, passed))
        return self if loading is self.loading else dataclasses.replace(self, loading=loading)

    def first_worker(self, pipeline: Pipeline, partition: DataPartition) -> tuple[int, dict[str, float]]:
        """What a loading worker of this read holds once read and what its mirrors did (`first_worker_bytes`):
        one real worker over this share's batches, which its reader starts as it opens (`Loading.fitted`)."""
        from dew.data.workers import first_worker_bytes

        with _closing(self._serial().batched(pipeline, partition)[0]) as rows:
            return first_worker_bytes(rows)

    def _serial(self) -> _Build:
        # In the process, no worker (a pool's too) nor thread: a worker's read starts no process of its own.
        return dataclasses.replace(self, loading=dataclasses.replace(self.loading, workers=0, threads=0,
                                                                     read_buffer=0), pool=None)

    def pass_batches(self, pipeline: Pipeline) -> int | None:
        """The batches one pass over `pipeline` reads, where it ends (a pass that is no endless training
        order's) and its rows are indexed; None otherwise."""
        if self.training and self.lowering.endless:
            return None
        with _closing(self._serial().records(pipeline, DataPartition())) as rows:
            return -(-len(rows) // self.batch) if isinstance(rows, pygrain.MapDataset) else None

    def batched(
        self, pipeline: Pipeline, partition: DataPartition, offset: int = 0, *, fill: bool = True
    ) -> tuple[pygrain.IterDataset, tuple[int, ...]]:
        """This share's batches as the reader reads them (`batch_order`), read in turn, a global
        order's with the prefetch its stages before the batch name, and where the stages after the
        batch left to run on them stand."""
        batches, after = self.batch_order(pipeline, partition, offset, fill=fill)
        if not isinstance(batches, pygrain.MapDataset):
            return batches, after
        stream = _as_iter(batches, self.loading)
        for at, stage in enumerate(pipeline.stages[:pipeline.batch_at]):
            if isinstance(stage, Prefetch):
                stream = _as_iter(self.stage(stream, stage, pipeline, partition, at), self.loading)
        return stream, after

    def batch_order(
        self, pipeline: Pipeline, partition: DataPartition, offset: int = 0, *, fill: bool = True
    ) -> tuple[pygrain.MapDataset | pygrain.IterDataset, tuple[int, ...]]:
        """This share's batches as the reader reads them, which automatic
        loading also sizes its buffers by (`Loading.resolved`), and where the
        stages after the batch left to run on them stand. A global order is batched by
        index before the reader starts, as Grain's own indexed pipelines are,
        so each read in flight is a whole batch and each worker reads whole
        batches of its own; any other order is batched as its rows arrive.

        A global order also runs by index every stage after the batch that
        holds a place in its order (all but `_UNPLACED`), so a resume `offset`
        records in seeks into its batches as the run read them: past a limit's
        count, a window shuffle's draws and a repeat's passes. A repeat there
        replays its first pass, as a repeat of the batched stream does."""
        if self.elastic and self.training and not self.global_order:
            return self.elastic_batches(pipeline, partition, fill=fill)
        canonical = not self.training and not self.global_order
        rows = self.records(pipeline, DataPartition() if canonical else partition)
        batch_stage = pipeline.fixed_batch
        size = batch_stage.size if canonical else partition.rows(batch_stage.size)
        drop = batch_stage.drop_remainder if self.training else False
        after = pipeline.after_batch
        if not isinstance(rows, pygrain.MapDataset):
            stream = _as_iter(rows, self.loading).batch(
                size, drop_remainder=drop, batch_fn=_Batched(batch_stage.batch_fn)
            )
            if not drop and fill:
                filled = (functools.partial(partition.filled, rows=partition.rows(size)) if canonical
                          else FilledBatch(size))
                stream = stream.map(filled)
            return stream, after
        if self.training and self.lowering.rooted:
            rows = _repeated(rows, None, _name(pipeline), self.loading)
        elif self.training and not (self.lowering.records_unending or self.lowering.rooted) and drop:
            rows = rows[: len(rows) // batch_stage.size * batch_stage.size]
        if self.training and batch_stage.balance is not None:
            rows, after = balancing.delivered(self, rows, pipeline, partition, batch_stage.size)
            rows = balancing.ordered(self, rows, pipeline, partition)
        whole = rows
        # The records after a resume's count go to the shares in turn from the first of them on
        # (`GlobalStream`), so a count that ends inside a batch hands this share the rows the share
        # that many places on holds.
        share = partition.first(offset)
        held, real = (partition.cut(offset), True) if self.training else partition.held(len(whole), offset)
        rows = whole[held]
        batches = rows.batch(size, drop_remainder=drop, batch_fn=_Batched(batch_stage.batch_fn))
        if not drop and fill:
            # A pool's shares of a global order that ends step together, a share past the order's last
            # batch with batches of no real row (`_evened`), so each marks its rows, filled or whole.
            evened = self.training and partition.count > 1 and not self.lowering.records_unending
            batches = batches.map(FilledBatch(size, real=real, marked=evened))
            if evened and len(whole):
                batches = _evened(batches, whole, -(-len(whole) // batch_stage.size), size, batch_stage)
        batches = self.placed(batches, pipeline, partition, after)
        batches = batches[offset // batch_stage.size :]
        # A count of records that ends inside a batch, as a batch ramp saves, resumes past the
        # records of that batch the run read, in the order it read its batches: the share's rows
        # among the batch's first `read`, which the shares hold in turn.
        read = offset % batch_stage.size
        if read > share:
            batches = batches.map_with_index(_Rest(-(-(read - share) // partition.count)))
        return batches, tuple(at for at in after if isinstance(pipeline.stages[at], _UNPLACED))

    def elastic_batches(
        self, pipeline: Pipeline, partition: DataPartition, *, fill: bool = True
    ) -> tuple[pygrain.IterDataset, tuple[int, ...]]:
        """An elastic read's batches (`Pipeline.elastic`) and the stages after its batch. Every reader
        reads the order one reader reads (`DataPartition()`) through the last step that decides which
        rows there are, what they draw or what their place gives them (`_elastic_cut`), and keeps its
        share of each batch's rows, every count-th (`DataPartition.cut`), as a validation pass keeps
        them; the maps written after that step run on those rows alone (`_ElasticBatches`)."""
        batch_stage, batched_at = pipeline.fixed_batch, pipeline.batch_at
        # A balanced read's maps run before its rows' work is read, which they may make (a text field).
        cut = batched_at if batch_stage.balance is not None else _elastic_cut(pipeline.stages[:batched_at])
        # Its batch and, under a ramp, the stages moving its batches kept: balanced in their delivery order,
        # the rest run on the batches its balance deals, in their written order (`balancing.dealt_after`).
        placing, dealt = balancing.dealt_after(pipeline, ramped=bool(partition.ramp))
        drop = batch_stage.drop_remainder
        kept = (*pipeline.stages[:cut], batch_stage, *(pipeline.stages[at] for at in placing))
        rows = self.records(dataclasses.replace(pipeline, stages=kept), DataPartition(), over=partition)
        maps = tuple(stage for stage in pipeline.stages[cut:batched_at] if isinstance(stage, Map))
        stream = _ElasticBatches(_as_iter(rows, self.loading), maps, partition, batch_stage.size, drop=drop,
                                 fill=fill and not drop, batch_fn=_Batched(batch_stage.batch_fn),
                                 threads=self.loading.threads)
        return stream, dealt

    def placed[Item](self, batches: pygrain.MapDataset[Item], pipeline: Pipeline, partition: DataPartition,
                     after: tuple[int, ...], *, counted: bool = True) -> pygrain.MapDataset[Item]:
        """A global order's `batches` through the stages after its batch at `after` that hold a
        place in it (all but `_UNPLACED`), by index: a repeat replaying its first pass, a slice, a
        limit, a window shuffle. A run's batches and their sizes (`_order_records`) go through it, the
        sizes, or any order of what the batches are (`counted` False), holding no count (`stage`), no map."""
        for at in after:
            stage = pipeline.stages[at]
            if isinstance(stage, _UNPLACED) or not (counted or isinstance(stage, _MOVES)):
                continue
            ordered = (_repeated(batches, stage.epochs, _name(pipeline), self.loading, reseed=False)
                       if isinstance(stage, Repeat)
                       else self.stage(batches, stage, pipeline, partition, at, counted=counted))
            if not isinstance(ordered, pygrain.MapDataset):
                raise ValueError(f"{type(stage).__name__} after the batch of {_name(pipeline)} has no "
                                 "place in a global order")
            batches = ordered
        return batches

    def after_batch(
        self, stream: pygrain.IterDataset, after: tuple[int, ...], pipeline: Pipeline,
        partition: DataPartition,
    ) -> pygrain.IterDataset:
        """The stages after the batch at `after`, those `batched` left, each as `stage` lowers it,
        with the loading's own workers last when the pipeline names none. Host steps run in the
        reader that wraps this stream."""
        stages = [(at, pipeline.stages[at]) for at in after]
        if self.pool is None and _at(pipeline.stages, Workers) is None:
            if self.loading.workers:
                stages.append((len(pipeline.stages), Workers(self.loading.worker_count, self.loading.ahead)))
            else:
                hold_tables(self.tables)
        for at, stage in stages:
            # A pooled read's workers read before its batch (`pooled`).
            if not isinstance(stage, MapBatch) and not (isinstance(stage, Workers) and self.pool is not None):
                stream = _as_iter(self.stage(stream, stage, pipeline, partition, at), self.loading)
        return stream


def _evened(batches: pygrain.MapDataset, whole: pygrain.MapDataset, count: int, size: int,
            stage: BatchStage) -> pygrain.MapDataset:
    """A share's `batches` of a pool's global order of `count` batches, as many as every share steps: a
    share whose rows the order's last batch ends before reads on with batches of no real row (a row of
    the order's repeated, `FilledBatch` with no real rows), so the pool's shares end at one step and its
    steps are planned as one process's are (`Loader.example_steps`), each share's batch of the pool's
    tree, none consuming an example or counting a token."""
    missing = count - len(batches)
    if missing <= 0:
        return batches
    empty = whole[:1].batch(1, batch_fn=_Batched(stage.batch_fn)).map(FilledBatch(size, real=False))
    return pygrain.MapDataset.concatenate([batches, empty.repeat(missing)])


def _split_spans(pipeline: Pipeline, build: _Build) -> Iterator[list[tuple[int, int, int]]]:
    """The spans each token split in the lowered order keeps
    (`_Lowering.splits`), those of the corpora a pipeline mixes first: the
    lowering's own split (`_TokenSplit`) of the indexed order before it, built
    with the analysis of the pipeline it is written in, so they are the
    documents and token offsets a reader of the plan trains on."""
    for index, child in enumerate(children(pipeline)):
        yield from _split_spans(child, build.child(index))
    for at, split in enumerate(pipeline.stages):
        if at in build.lowering.splits and isinstance(split, TokenSplit):
            before = dataclasses.replace(pipeline, stages=pipeline.stages[:at])
            rows = build.records(before, DataPartition())
            if not isinstance(rows, pygrain.MapDataset):
                raise ValueError(f"token split in {_name(pipeline)} needs a finite indexed order")
            resolved = (build.corpus, at, split, len(rows))
            with _closing(rows) as read:
                spans = build.spans.get(resolved) or _TokenSplit(read, split).spans
            build.spans.setdefault(resolved, spans)
            yield spans


def _capacities(shards: tuple[int | None, ...], partition: DataPartition) -> tuple[int | None, ...]:
    """The most of a pool's workers (`allocation`) a share's reader deals each corpus: its whole-file shards
    (`_Build.whole_files`) over `partition`'s shares."""
    return tuple(None if count is None else count // partition.count for count in shards)


def worker_stage(pipeline: Pipeline, loading: Loading) -> Workers:
    """The worker stage a read of `pipeline` runs in, as its reader is built: the one it writes
    (`.workers(n, buffer=)`), its count and buffer, else `loading`'s count, each worker holding the batches
    its loading holds ready (`Loading.ahead`)."""
    return next((stage for stage in pipeline.stages if isinstance(stage, Workers)),
                Workers(loading.worker_count, loading.ahead))


@dataclasses.dataclass(frozen=True)
class _Payload:
    """A row without the private fields Dew's own steps carry to the batch, the source examples it
    consumes (`CONSUMED`) its batch's column of them (`EXAMPLES_CONSUMED`)."""

    def __call__(self, row: Batch) -> Batch:
        payload = {name: value for name, value in row.items() if not name.startswith("_dew_")}
        if CONSUMED in row:
            payload[EXAMPLES_CONSUMED] = np.uint64(accounts(row)[0])
        return payload


@dataclasses.dataclass(frozen=True)
class _Present:
    """The records a source holds at `positions`, those not missing, read
    densely by index."""

    records: Records
    positions: np.ndarray

    @classmethod
    def of(cls, records: Records) -> _Present | None:
        """The present records of `records`, or None when none is missing."""
        held = [index for index in range(len(records)) if records[index] is not None]
        positions = np.asarray(held, np.int64)
        return None if len(positions) == len(records) else cls(records, positions)

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, index: int) -> Batch | bytes | None:
        return self.records[int(self.positions[index])]


@runtime_checkable
class _SharedOutput(Protocol):
    """A batch function that can write its batches into shared memory, which
    Grain asks of a batch read by worker processes."""

    def enable_shared_memory_output(self) -> None: ...


@dataclasses.dataclass
class _Batched:
    """The batch step: each row's private fields dropped (`_Payload`), then
    the rows stacked (`stacked`) by the pipeline's `batch_fn`, or by
    `record_batch`, into shared memory once Grain asks for it. The strip runs
    inside the batch, so it adds no Grain stage of its own; rows carry their
    private fields up to it, for the grouping and counting that read them."""

    batch_fn: Callable[[Sequence[Batch]], Batch] | None
    shared: bool = False

    def enable_shared_memory_output(self) -> None:
        if self.batch_fn is None:
            self.shared = True
        elif isinstance(self.batch_fn, _SharedOutput):
            self.batch_fn.enable_shared_memory_output()

    def __call__(self, rows: Sequence[Batch]) -> Batch:
        if any(row is None for row in rows):
            raise ValueError(
                "an order batched by index read a missing record; a source read by index must hold "
                "every record, or be read with read='memory', which leaves missing records out"
            )
        payload = [_Payload()(row) for row in rows]
        if any(EXAMPLES_CONSUMED in row for row in payload):
            # A row a run bounded in examples reads without a count of its own consumes none.
            payload = [{EXAMPLES_CONSUMED: np.uint64(0), **row} for row in payload]
        batch = (stacked(payload, self.batch_fn) if self.batch_fn is not None
                 else stacked(payload, functools.partial(record_batch, shared=self.shared)))
        if not any(DRAWN in row for row in rows):
            return batch
        # The draws of a phase's shared corpora its rows are the last of, which no device holds (`DRAWS`).
        return {**batch, DRAWS: Draws(tuple(draw for row in rows for draw in drawn_of(row)))}
