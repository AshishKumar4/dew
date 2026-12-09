"""A memory read's eager stages, run once over the whole source.

`_materialize` runs the stages a memory read holds before its first other
stage (`_Lowering.eager`): the record steps, token splits, packing and
windows, after filling the cache before them when there is one. It keeps
the accepted rows, each with the source position it came from, as a
`_Memory` source, which the Grain lowering then reads by index like any
other. Record steps, token splits, packers and cache reads run by
the Grain lowering's own definitions (`dew.data.lowering`); first-fit
packing and windows run by their indexed plans (`plan_windows`, read as
`PackedSource` reads it, and `IndexedWindows`), so the plan can
fingerprint them. It counts what it attempted, accepted and rejected, and
records the derived order facts a resume checks.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import ClassVar

import grain.python as pygrain
import numpy as np

from dew._records import record
from dew.batch import Batch
from dew.data.analysis import _analyzed, _identity, _label, _name, written
from dew.data.concurrent import Concurrently, Pool
from dew.data.dataset import Ranges, Records
from dew.data.facts import largest_bounds
from dew.data.handoff import pool_of
from dew.data.lowering import (
    _cache_inputs,
    _ConsumedAt,
    _counts_rows,
    _fill,
    _Locality,
    _outputs,
    _TokenSplit,
)
from dew.data.mixing import CorpusCounts
from dew.data.pipeline import (
    ACCOUNTS,
    CONSUMED,
    DOCUMENT_INDEX,
    Artifact,
    Batched,
    BatchedGroups,
    CachedOutputs,
    Combined,
    Concatenated,
    FlatMap,
    Limit,
    Map,
    Mixture,
    Owed,
    Pack,
    Phases,
    Pipeline,
    Record,
    Rejected,
    Repeat,
    Stage,
    TokenSplit,
    Windows,
    accounts,
    consumed_by,
    with_children,
)
from dew.data.plan import fingerprint
from dew.data.sources.base import Read, Rows, ShardManifest, Source, Stated, View, _uncounted
from dew.data.steps.text import CountRule, CountTargets, LayoutRule, ValidTargets, counted_window

_log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _Memory(View[Source]):
    """Accepted rows and their facts, keeping measured targets through field projections: the rows
    a memory read of `source` made by running the pipeline's first stages (`ran`) over its rows."""

    rows: ClassVar[Rows] = "materialized"
    source: Source
    held: tuple[Batch | bytes, ...]
    measured: np.ndarray | None
    derived: Mapping[str, str]
    facts: Mapping[str, object] = dataclasses.field(default_factory=dict)
    identifiers: tuple[tuple[int, ...], ...] = ()
    inputs: int = 0
    ran: tuple[Stage, ...] = ()
    segments: int | None = None
    """The most documents a window holds where `ran` packs them, which its
    batches declare (`Coordinates.max_segments`)."""

    def fingerprint(self) -> Mapping[str, object]:
        """The rows as a memory read made them: the source it read, the
        derived order facts and the steps it ran, by what they compute. The
        manifest records those steps' modules in its environment."""
        return {
            "materialized": self.source.fingerprint(),
            "derived": self.derived,
            "steps": [_identity(stage).semantic() for stage in self.ran],
        }

    def supports(self, read: Read) -> bool:
        return read in ("memory", "indexed")

    def records(self, read: Read) -> tuple[Batch | bytes, ...]:
        return self.held

    def _viewed(self, facts: Mapping[str, object]) -> Mapping[str, object]:
        """Its source's facts, the counts only where it ran no stage over the source's rows, then the
        counts it measured, held already."""
        return {**(_uncounted(facts) if self.ran else facts), **self.facts}

    def _own(self) -> Mapping[str, Callable[[], Stated]]:
        """Its rows, as it holds them."""
        return {"rows": lambda: len(self.held), "accepted": lambda: len(self.held)}

    def lengths(self) -> np.ndarray | None:
        return self.measured

    def locality(self) -> tuple[tuple[int, ...], bool]:
        if not isinstance(self.source, _Locality) or any(
            len(identifier) != 1 for identifier in self.identifiers
        ):
            raise ValueError("block shuffle needs an unchanged physical shard index")
        sizes, remote = self.source.locality()
        shards = Ranges(tuple(sizes))
        selected = np.bincount([shards.holding(identifier[0]) for identifier in self.identifiers],
                               minlength=len(sizes))
        return tuple(int(size) for size in selected), remote

    def manifest(self) -> ShardManifest:
        raise ValueError("materialized records are read by index")


def _materialize(
    pipeline: Pipeline,
    counts: dict[str, CorpusCounts],
    *,
    training: bool = True,
    sealing: bool = False,
) -> Pipeline:
    if isinstance(pipeline.source, Phases):
        raise ValueError("materialize each phase before constructing its global order")
    if isinstance(pipeline.source, Concatenated):
        # Each member held as its own read holds it; the join reads them where it stands.
        return with_children(
            pipeline, lambda child: _materialize(child, counts, training=training, sealing=sealing))
    if isinstance(pipeline.source, Combined):
        return _memory_mixture(pipeline, pipeline.source, counts, training=training, sealing=sealing)
    source = pipeline.source
    stored = source.records("memory")
    counter = counts.setdefault(_name(pipeline), CorpusCounts(_name(pipeline), _label(pipeline)))
    if not isinstance(source, _Memory):
        counter.attempted = len(stored)
    # A sealing pass's draws stand as its records do (`compile._prepared`'s `sealing`).
    lowering = _analyzed(pipeline, "memory", validation=not training, sealing=sealing)
    # A cache among the eager stages fills over the whole source here; one after a view of the
    # inputs is the lowering's, which reads it by input (`_Build.indexed`).
    eager = lowering.cache if lowering.cache is not None and lowering.eager > lowering.cache else None
    rows, consumed = _memory_inputs(pipeline, source, stored, counter, eager)
    return _memory_stages(
        pipeline, source, stored, rows, consumed, lowering.eager, counter, training=training
    )


def _memory_inputs(
    pipeline: Pipeline, source: Source, stored: Records, counter: CorpusCounts, artifact_at: int | None
) -> tuple[list[tuple[tuple[int, ...], Record]], int]:
    rows: list[tuple[tuple[int, ...], Record]] = []
    consumed = 0
    if artifact_at is not None:
        # A cache the compiler placed numbers its rows as the maps it stands for do (`_memory_stages`):
        # by input, as no map expands one (`dew.data.compile._automatic`).
        stage = pipeline.stages[artifact_at]
        automatic = isinstance(stage, Artifact) and stage.automatic
        # A memory read's fill keys its rows by place.
        filled, manifest, prefix = _fill(pipeline, source, artifact_at, "memory")
        cached = filled.mapped(_cache_inputs(source, stored), manifest, transform=prefix, source=source)
        try:
            pooled = prefix.pool
            # A stage on a pool of its own among the cached steps fills that many inputs at once.
            filling = ((cached.record(index) for index in range(len(cached))) if pooled is None
                       else _on_pool(pooled, cached.record, range(len(cached))))
            for index, outputs in enumerate(filling):
                if not isinstance(outputs, tuple):
                    raise TypeError("cached input must return its tuple of expansion outputs")
                for child, value in enumerate(CachedOutputs().flat_map(outputs)):
                    if isinstance(value, Rejected):
                        counter.dropped(value)
                    elif automatic:
                        rows.append((source.identifiers[index] if isinstance(source, _Memory) else (index,),
                                     value))
                    else:
                        rows.append(((index, child), value))
            cached.finish()
        finally:
            cached.close()
        consumed = artifact_at + 1
    else:
        for index in range(len(stored)):
            value = stored[index]
            if value is None:
                counter.rejected["missing"] += 1
            else:
                identifier = source.identifiers[index] if isinstance(source, _Memory) else (index,)
                rows.append((identifier, value))
    return rows, consumed


def _on_pool[Element, Result](pool: Pool, step: Callable[[Element], Result], elements: Sequence[Element]
                              ) -> Iterator[Result]:
    """`step` over each of `elements` on `pool`, as a stream's stage runs it (`Concurrently`): at most the
    pool's size in flight, each result handed on in the elements' order, the pool stopped once they are
    handed on or the reading stops."""
    with contextlib.closing(iter(Concurrently(pygrain.MapDataset.source(elements).to_iter_dataset(), step,
                                              pool))) as made:
        yield from made


@dataclasses.dataclass(frozen=True)
class _Fetched:
    """What a stage makes of one identified row, run on a fetch's own pool."""

    stage: Stage

    def __call__(self, row: tuple[tuple[int, ...], Record]) -> tuple[Record, ...]:
        return consumed_by(row[1], functools.partial(_outputs, self.stage, row[0][0]))


def _memory_stages(
    pipeline: Pipeline,
    source: Source,
    stored: Records,
    rows: list[tuple[tuple[int, ...], Record]],
    consumed: int,
    eager: int,
    counter: CorpusCounts,
    *,
    training: bool,
) -> Pipeline:
    derived: dict[str, str] = {}
    targets: Mapping[str, int] | None = None
    # The source examples an objective's expansion read, where one ran here (`FlatMap.examples`).
    examples: list[tuple[tuple[int, ...], Record]] | None = None
    documents = source.segments if isinstance(source, _Memory) else None
    # Whether the rows' targets are counted, which they carry (`recounted`, `counted_window`): by the
    # memory read this one reads on from, a count step or a layout.
    counting = isinstance(source, _Memory) and any(
        isinstance(value, Mapping) and "_dew_valid_targets" in value for value in source.held)
    # A count step a cache ran before the stages left (`_memory_inputs`) counted these rows too.
    counting = counting or any(isinstance(stage, Map) and isinstance(stage.step, CountTargets)
                               for stage in pipeline.stages[:consumed])
    # The layout facts are numbered by the stages the chain wrote, a cache the compiler placed none.
    placed = consumed - len(written(pipeline.stages[:consumed]))
    # The rows a bound's repeat reads on over, which its limit cycles (`analysis._held_bound`).
    cycled: list[tuple[tuple[int, ...], Record]] | None = None
    for stage in pipeline.stages[consumed:eager]:
        counting = counting or isinstance(stage, (Windows, Pack)) or (
            isinstance(stage, Map) and isinstance(stage.step, CountTargets))
        if isinstance(stage, Repeat):
            cycled = rows
        elif isinstance(stage, Limit):
            rows, pipeline = _limited(pipeline, consumed, rows, cycled)
        elif isinstance(stage, TokenSplit):
            split = _TokenSplit(pygrain.MapDataset.source([value for _, value in rows]), stage)
            spans = enumerate(split.spans)
            rows = [((*rows[row][0], first, last), split[index]) for index, (row, first, last) in spans]
        elif isinstance(stage, Windows):
            from dew.data.steps.windows import IndexedWindows

            derived[f"accepted_before_windows_{consumed - placed}"] = fingerprint(
                [list(identifier) for identifier, _ in rows]
            )
            rule = LayoutRule.of(record(value, "layout document") for _, value in rows)
            windows = IndexedWindows.from_records(
                tuple(record(value, "window document") for _, value in rows), stage
            )
            derived["windows"] = fingerprint([windows.size, stage.seq_len, stage.stride])
            rows, targets = _targeted([((index,), windows[index]) for index in range(len(windows))], counter,
                                      stage.fields[0], rule)
        elif isinstance(stage, Pack):
            rows, targets, documents = _memory_pack(stage, rows, source, counter, derived, consumed - placed)
        elif isinstance(stage, Batched):
            # A same-rows batched step (`analysis` runs no other here) over the source's own consecutive
            # records, each row keeping its identity, so a global shuffle after it reads them (row 9784).
            groups = BatchedGroups(stage)
            rows = [(identifier, value) for start in range(0, len(rows), stage.size)
                    for (identifier, _), value in zip(
                        rows[start:start + stage.size],
                        groups.flat_map([value for _, value in rows[start:start + stage.size]]), strict=True)]
        else:
            if isinstance(stage, FlatMap) and stage.examples and examples is None:
                # The corpus counts its source examples, so its counts are taken here, before an
                # objective's step makes rows of them (`FlatMap.examples`), and not of the rows after.
                examples = list(rows)
            expanded: list[tuple[tuple[int, ...], Record]] = []
            pool = pool_of((stage,))
            # A stage with a pool of its own runs that many records at once, handed on in their order as
            # each is made (`_on_pool`). The examples a row marked consumed (a run counting its passes,
            # `dew.data.bounds._counted`) go to the last row a step makes of it (`consumed_by`), and a
            # dropped row's to the next row kept (`Owed`), the last kept taking what none after holds.
            made = (_on_pool(pool, _Fetched(stage), rows) if pool is not None else (
                consumed_by(value, functools.partial(_outputs, stage, identifier[0], counts=counter))
                for identifier, value in rows))
            owed = Owed()
            for (identifier, _), outputs in zip(rows, made, strict=True):
                for child, output in enumerate(outputs):
                    if isinstance(output, Rejected):
                        counter.dropped(output)
                        owed.owe(output.consumed, output.drawn)
                    else:
                        output_id = (*identifier, child) if isinstance(stage, FlatMap) else identifier
                        kept = owed.paid(output) if isinstance(output, Mapping) else output
                        expanded.append((output_id, kept))
            if (owed.examples or owed.drawn) and expanded:
                identifier, last = expanded[-1]
                expanded[-1] = (identifier, owed.paid(record(last, "kept row")))
            rows = expanded
        consumed += 1
    if counting:
        targets = {"valid_targets": sum(ValidTargets()(record(value, "counted row")) for _, value in rows)}
    if targets is not None and targets["valid_targets"] == 0 and training:
        raise ValueError(f"corpus {_name(pipeline)} has zero valid target tokens")
    inputs = source.inputs if isinstance(source, _Memory) else len(stored)
    # Rows the memory read this one reads on from made of the corpus's source examples (`FlatMap.examples`)
    # are not the corpus's, nor what a step makes of them here: the count it took of those examples
    # stands (`_counts_rows`).
    counted = (rows if examples is None else examples) if _counts_rows(pipeline, 0) else None
    return _memory_order(pipeline, rows, consumed, source, inputs, counter, derived, targets, documents,
                         counted=counted)


def _memory_pack(stage: Pack, rows: list[tuple[tuple[int, ...], Record]], source: Source,
                 counter: CorpusCounts, derived: dict[str, str], at: int,
                 ) -> tuple[list[tuple[tuple[int, ...], Record]], Mapping[str, int] | None, int]:
    """A memory read's windows of `rows` as `stage`, the `at`-th stage the chain wrote, packs them, their
    targets' counts, and the most documents a window holds; the plan's facts go into `derived`."""
    from dew.data.packing import (
        _Held,
        _PackedRows,
        identified,
        named_window,
        packed_documents,
        refuse_overlong,
    )

    derived[f"accepted_before_pack_{at}"] = fingerprint([list(identifier) for identifier, _ in rows])
    rule = LayoutRule.of(record(value, "layout document") for _, value in rows)
    marked = any(isinstance(value, Mapping) and CONSUMED in value for _, value in rows)
    named = None
    if stage.numbered:
        # A numbered pack's documents lay their ids beside their tokens, as a streamed read's (`identified`).
        rows = [(identifier, identified(record(value, "numbered document"), stage.fields[0]))
                for identifier, value in rows]
        named = functools.partial(named_window, field=stage.fields[0], slots=stage.slots)
        stage = dataclasses.replace(stage, fields=(*stage.fields, DOCUMENT_INDEX))
    stage, documents = _documents(stage, rows, marked=marked)
    sizes = np.asarray([len(value[stage.fields[0]]) for value in documents], np.int64)
    refuse_overlong(sizes, stage, source.describe())
    if stage.policy in ("first-fit", "best-fit") and not stage.along:
        # The plan and windows reader of an indexed read of documents that state
        # their lengths (`PackedSource.planned`): it reads the windows that hold a
        # target, and the plan counts the rest as zero_targets.
        plan = _Held(_Memory(source, documents, sizes, {}), stage)
        planned = plan.arrays
        derived["packing"] = fingerprint([planned["order"].tolist(), planned["starts"].tolist()])
        packed = _PackedRows(documents, plan)
        counter.rejected.update(["zero_targets"] * plan.at("totals", 1))
        # The plan counts every target a window holds; windows of documents counted by a
        # rule are counted by it (`_targeted`), as an indexed or streamed read's are. A window the
        # plan leaves out passes the examples its documents end to the next it keeps (`_owed`).
        owed = _owed(planned, documents) if marked else None
        rows, targets = _targeted([((plan.at("accepted", index),), packed[index] if owed is None
                                    else _credited(packed[index], owed[index]))
                                   for index in range(len(packed))], counter, stage.fields[0], rule)
    else:
        # Only first-fit of tokens alone has an indexed plan; the rest is packed once over
        # the corpus as an indexed read streams it (`packed_documents`).
        packed = list(packed_documents(pygrain.MapDataset.source(documents).to_iter_dataset(), stage))
        packed = packed if named is None else [named(window) for window in packed]
        derived["packing"] = fingerprint(sizes)
        rows, targets = _targeted([((index,), value) for index, value in enumerate(packed)], counter,
                                  stage.fields[0], rule)
    ids = f"{stage.fields[0]}_segment_ids"
    most = max((int(np.asarray(record(value, "packed window")[ids]).max(initial=0)) for _, value in rows),
               default=0)
    return rows, targets, most


def _limited(pipeline: Pipeline, at: int, rows: list[tuple[tuple[int, ...], Record]],
             cycled: list[tuple[tuple[int, ...], Record]] | None,
             ) -> tuple[list[tuple[tuple[int, ...], Record]], Pipeline]:
    """The rows a bound's limit at `at` keeps, as a memory read holds them (`analysis._held_bound`): its
    count of the rows, or of the rows a repeat before it reads on over (`cycled`), pass after pass, each
    pass's rows numbered by it; a run of epochs's limit its passes over them (`Limit.passes`), which the
    stages the read ran state as the count it resolves to."""
    stage = pipeline.stages[at]
    assert isinstance(stage, Limit)
    held = rows if cycled is None else cycled
    count = stage.count if stage.passes is None else stage.passes * len(held)
    if stage.passes is not None:
        pipeline = dataclasses.replace(pipeline, stages=(*pipeline.stages[:at], Limit(count),
                                                         *pipeline.stages[at + 1:]))
    if cycled is None:
        return rows[:count], pipeline
    turns = -(-count // len(held)) if held else 0
    passes = [((*identifier, turn), value) for turn in range(turns) for identifier, value in held]
    return passes[:count], pipeline


def _owed(planned: Mapping[str, np.ndarray], documents: Sequence[Batch]) -> list[int]:
    """For each window a first-fit plan keeps (`accepted`), the examples ended by the documents of the
    windows it leaves out before it (`order`, `starts`), the last kept also owed those of the windows it
    leaves out after every kept one, so the kept windows consume every example, each owed one refused
    (`Owed`). A window holds pieces (`order`), each a slice of one document (`documents`, `offsets`,
    `sizes`), whose counts stand at its document's last token (`_ConsumedAt`)."""
    kept = [int(window) for window in planned["accepted"]]
    starts, order = planned["starts"], planned["order"]
    pieces, offsets, sizes = planned["documents"], planned["offsets"], planned["sizes"]
    owed, pending, at = [], 0, 0
    for window in range(len(starts) - 1):
        if at < len(kept) and window == kept[at]:
            owed.append(pending)
            pending, at = 0, at + 1
            continue
        for piece in order[int(starts[window]):int(starts[window + 1])]:
            document, offset = documents[int(pieces[piece])], int(offsets[piece])
            pending += int(np.sum(np.asarray(document[CONSUMED])[offset:offset + int(sizes[piece])]))
    if owed:
        owed[-1] += pending
    return owed


def _credited(window: Batch, owed: int) -> Batch:
    """`window` owed `owed` more examples, each refused (`_owed`, `Owed`), at its last token, which its
    sums take (`_targeted`)."""
    if not owed:
        return window
    credited = dict(window)
    for name in ACCOUNTS:
        held = np.array(window[name], copy=True)
        held[-1] += owed
        credited[name] = held
    return credited


def _documents(stage: Pack, rows: list[tuple[tuple[int, ...], Record]], *, marked: bool,
               ) -> tuple[Pack, tuple[Batch, ...]]:
    """The documents a held pack lays out, and the pack that lays them: where a bound marked the rows
    (`analysis._held_bound`), each document's marks ride its last token (`_ConsumedAt`), packed beside
    its fields, which the window that holds it sums."""
    if not marked:
        return stage, tuple(stage.document(record(value, "packing document")) for _, value in rows)
    laid = _ConsumedAt(stage.fields[0])
    carried = dataclasses.replace(stage, fields=(*stage.fields, *ACCOUNTS))
    return carried, tuple(carried.document(record(laid(record(value, "packing document")), "marked document"))
                          for _, value in rows)


def _targeted(
    rows: list[tuple[tuple[int, ...], Record]], counter: CorpusCounts, field: str, rule: CountRule | None
) -> tuple[list[tuple[tuple[int, ...], Record]], Mapping[str, int]]:
    """The windows a pack or windows stage made that hold a valid target of
    their token `field`, each counted by the rule their documents were (`counted_window`),
    and their total, as an indexed or streamed read accepts them. Windows of documents a bound in
    examples marked (`ACCOUNTS`, at each document's last token) hold their sums, one count a window, and
    a window left out owes the examples it ends to the next kept, each refused as a row a step drops
    owes them (`Owed`), the last kept taking what none after holds, so the kept windows consume every
    example the bound read."""

    kept, total, owed = [], 0, Owed()
    for identifier, value in rows:
        window = counted_window(record(value, "packed window"), rule, field)
        if CONSUMED in window:
            window = {**window, **{name: int(np.sum(window[name])) for name in ACCOUNTS}}
        count = ValidTargets(field)(window)
        if count:
            kept.append((identifier, owed.paid(window) if CONSUMED in window else window))
            total += count
        else:
            counter.rejected["zero_targets"] += 1
            owed.owe(accounts(window)[0])
    if owed.examples and kept:
        identifier, last = kept[-1]
        kept[-1] = (identifier, owed.paid(last))
    return kept, {"valid_targets": total}


def _measured_targets(child: Pipeline, mixture: Mixture) -> Pipeline:
    """A corpus a mixture weighs by tokens (`Mixture.tokens`), its valid targets measured where the
    memory read ran steps over its source's rows, whose stated counts then describe other rows
    (`_Memory.metadata`): the read holds every row the mixture reads, so it counts their targets
    by the mixture's own rule, and the mixture weighs the corpus by them as by a source's stated
    counts."""
    source = child.source
    if (mixture.tokens is None or not isinstance(source, _Memory) or "valid_targets" in source.metadata()
            or any(isinstance(value, bytes) for value in source.held)):
        return child
    counted = sum(mixture.tokens(record(value, "mixed row")) for value in source.held)
    return dataclasses.replace(child, source=dataclasses.replace(source, facts={**source.facts,
                                                                              "valid_targets": counted}))


def _memory_mixture(
    pipeline: Pipeline,
    mixture: Mixture,
    counts: dict[str, CorpusCounts],
    *,
    training: bool,
    sealing: bool = False,
) -> Pipeline:
    children = tuple(_measured_targets(_materialize(child, counts, training=training, sealing=sealing),
                                       mixture)
                     for child in mixture.pipelines)
    # A mix ends at its first exhausted member, as an online read of it does (docs/design/data.md, combine):
    # a member that accepted no row ends it before its first row, every member kept with its weight
    # (row 9008: the member and its weight were dropped, and the read went on past that end).
    empty = [child for child in children
             if not isinstance(child.source, Combined) and not len(child.source.records("memory"))]
    if empty and training:
        raise ValueError(f"no accepted row of {', '.join(_name(child) for child in empty)}: a mix ends at "
                         "its first exhausted member, so it reads none; raise the row budgets, or mix "
                         "without the member")
    if empty:
        return dataclasses.replace(empty[0], stages=(*empty[0].stages, *pipeline.stages))
    return dataclasses.replace(pipeline, source=dataclasses.replace(mixture, pipelines=children))


def _memory_order(
    pipeline: Pipeline,
    collected: Sequence[tuple[tuple[int, ...], Record]],
    consumed: int,
    source: Source,
    inputs: int,
    counter: CorpusCounts,
    derived: dict[str, str],
    packed: Mapping[str, int] | None,
    documents: int | None,
    *,
    counted: Sequence[tuple[tuple[int, ...], Record]] | None,
) -> Pipeline:
    rows = [
        (identifier, value if isinstance(value, bytes) else record(value, "materialized record"))
        for identifier, value in collected
    ]
    remaining = pipeline.stages[consumed:]
    lengths = source.lengths() if consumed == 0 else None
    fanouts = np.zeros(inputs, np.int64)
    for identifier, _ in rows:
        if identifier[0] < len(fanouts):
            fanouts[identifier[0]] += 1
    derived["fanouts"] = fingerprint(fanouts)
    if lengths is not None:
        derived["lengths"] = fingerprint(lengths)
    if counted is not None:
        counter.counted_anew()
        for _, value in counted:
            counter.delivered(value if isinstance(value, bytes) else record(value, "counted record"))
    facts: Batch = _measured_bounds(
        [record(value, "measured row") for _, value in rows if not isinstance(value, bytes)]
    )
    if packed is not None:
        facts = {**facts, **packed}
        derived["valid_targets"] = fingerprint(facts)
    derived["accepted_ids"] = fingerprint([list(identifier) for identifier, _ in rows])
    return dataclasses.replace(
        pipeline,
        source=_Memory(
            source,
            tuple(value for _, value in rows),
            lengths,
            derived,
            facts,
            tuple(identifier for identifier, _ in rows),
            inputs,
            written(pipeline.stages[:consumed]),
            documents,
        ),
        stages=remaining,
    )


def _measured_bounds(rows: Sequence[Batch]) -> Mapping[str, object]:
    """The bounds the rows state, each the largest of theirs (`largest_bounds`)."""
    return largest_bounds(record(row.get("_dew_bounds", {}), "record bounds") for row in rows)
