"""What a pipeline reads from: a store, its identity, and how it can be read.

A `Source` names a store (records in memory, files at a URL, a Hub dataset,
a prepared TFDS build, a torch dataset, a catalogue of URLs) and says which of
the three read modes it supports (`Read`). Memory and indexed reads hand over
records by index (`dew.data.dataset.Records`); a streamed read hands over a
`ShardManifest`, the store's physical shards with one reader each, which the
pipeline slices over its readers and workers and interleaves.

A source states facts about itself (`metadata`, `lengths`) and never scans to
find them: a step that needs a global fact reads it here or from config, and
a streamed source without it is refused before the run opens. `describe` and
`fingerprint` are its identity: the first is what a saved position names, the
second what a cache's key and a run's plan record (the URI, the resolved
revision, each file's size and ETag). `label` is the short name a person reads
in a run's metrics, never its identity.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import itertools
import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, Self, TypeGuard, runtime_checkable

from dew._records import JSON, integer, json_value
from dew.data.compilation import once
from dew.data.pipeline import Dataset
from dew.data.text import same_tokenizer

if TYPE_CHECKING:
    import grain.python as pygrain
    import numpy as np

    from dew.batch import Batch
    from dew.data.dataset import Records
    from dew.data.pipeline import Stage

type Read = Literal["memory", "indexed", "streamed"]
"""How a run reads every source it names: `memory` reads each whole into RAM
(and may materialize its deterministic stages, design §10.3), `indexed` reads
records by index through an index the store holds, `streamed` reads shards in
order with no index."""

READS: tuple[Read, ...] = ("memory", "indexed", "streamed")

TOKENIZER_CONTRACT = ("tokenizer", "vocab_size", "eos_id", "tokenizer_revision")
"""The facts of a store of token ids that say what its ids mean, which every corpus a run reads
together, and every store a concatenation joins, must state alike where they state them:
`tokenizer_revision` the identity its tokenizer resolved to as it was written (a hub name's commit and
each file's digest, `dew.data.text.export_tokens`), which a store written before it stated one leaves out.
A tokenizer is what its files are, as a run's is (`dew.data.text.same_tokenizer`): stores that state its
files compare by them alone, one tokenizer under two names, at two places, or written again by
transformers (a release's) alike."""


def stated_revision(metadata: Mapping[str, object]) -> Mapping[str, object] | None:
    """A store's tokenizer identity (`tokenizer_revision`) where it states its files' hashes, or None."""
    match metadata.get("tokenizer_revision"):
        case Mapping() as revision if "files" in revision:
            return {str(key): value for key, value in revision.items()}
        case _:
            return None


def tokenizer_contract(stated: Iterable[tuple[str, Mapping[str, object]]]) -> dict[str, JSON]:
    """The tokenizer contract (`TOKENIZER_CONTRACT`) of stores read together, each `(name,
    metadata)`: every fact any of them states, as the first states it, which every other that states it
    states alike; a tokenizer by its files where both state them (`stated_revision`, `same_tokenizer`),
    its name and revision then no part of it. Raises ValueError naming the store whose fact differs from
    the first's."""
    declared: dict[str, JSON] = {}
    first: Mapping[str, object] | None = None
    for name, metadata in stated:
        revision = stated_revision(metadata)
        by_files = revision is not None and first is not None
        if revision is not None and first is not None and not same_tokenizer(revision, first):
            raise ValueError(f"{name}'s tokenizer files differ from the first store's; stores read together "
                             "must share the tokenizer contract, whose ids they hold")
        for key in TOKENIZER_CONTRACT:
            if key not in metadata:
                continue
            value = json_value(metadata[key], key)
            if (key in declared and value != declared[key]
                    and not (by_files and key in ("tokenizer", "tokenizer_revision"))):
                raise ValueError(f"{name} has {key}={value!r}, expected {declared[key]!r}; stores read "
                                 "together must share the tokenizer contract, whose ids they hold")
            declared.setdefault(key, value)
        first = revision if first is None else first
    return declared


@dataclasses.dataclass(frozen=True)
class Shard:
    """One piece of a streamed source: a file, a byte or row range of one,
    a Parquet row group, or a disjoint row share. `id` is immutable across runs
    (path and range, or a Hub revision and path), so a cache keys rows by `(id, row)`."""

    id: str
    uri: str
    start: int = 0
    stop: int | None = None
    rows: int | None = None


def preparing(source: Source, size: int | None, into: str) -> None:
    """Log the one line a source logs as it prepares a read: what, how large (its `preparation_bytes`),
    and where."""
    stated = "size not stated" if size is None else f"{size / 2**20:.1f} MiB"
    logging.getLogger("dew.data").warning("preparing %s (%s) into %s", source.describe(), stated, into)


_COUNTS = ("rows", "accepted", "accepted_rows", "windows", "valid_targets", "zero_target_windows")
"""The `metadata` facts that count a source's rows and their target tokens."""
COUNTED = (*_COUNTS, "held_out")
"""The facts that count a store's records, which records read one after another add (`counted`)."""


def counted(stated: Collection[Mapping[str, object]]) -> dict[str, int]:
    """The counts (`COUNTED`) of records read one after another, a concatenation's stores' or its datasets':
    each the sum of what every one of `stated` states of its own; a count one of them leaves unstated is no
    count of the whole."""
    return {key: sum(integer(given[key], key) for given in stated) for key in COUNTED
            if all(isinstance(given.get(key), int) for given in stated)}


def stated(source: Source) -> Mapping[str, object]:
    """What `source` states of its records without reading them (`dew.data.pipeline.Stated`), none
    where it states nothing so."""
    from dew.data.pipeline import Stated

    return source.stated() if isinstance(source, Stated) else {}


type Stated = int | float | str | bool | None | Sequence[Stated] | Mapping[str, Stated]
"""A fact a store or a view states of itself (`Source.metadata`): a count, a name, or those nested."""


def _uncounted(metadata: Mapping[str, object]) -> Mapping[str, object]:
    """`metadata` without its counts (`_COUNTS`): the facts a source that reads part of another's
    rows, or rows made from them, keeps of the other's. Its own counts, where it knows them, it
    states itself; a weight or a check that reads another's would describe rows it never reads."""
    return {name: value for name, value in metadata.items() if name not in _COUNTS}


class ShardOpener(Protocol):
    """Opens a shard (`ShardManifest.reader`): its records in order, read under the grain `ReadOptions` its
    reading gives (`dew.data.shards`: the run's loading, or a mix member's share of it), Grain's own where
    it gives none."""

    def __call__(self, shard: Shard, options: pygrain.ReadOptions | None = None) -> pygrain.IterDataset: ...


class ShardRows(Protocol):
    """A shard's records by index, as its stream (`ShardOpener`) gives them in order, none read until asked:
    a window shuffle reads the records it gives where a stream would read the window ahead of them
    (`dew.data.ordering.WindowShuffle`, `dew.data.shards._SequentialIterator.window`)."""

    def rows(self, limit: int) -> int:
        """How many records the shard holds, at most `limit`: read only as far as `limit` needs."""
        ...

    def __getitem__(self, index: int) -> Batch:
        """The `index`th record the shard's stream gives."""
        ...

    def state_at(self, index: int) -> Mapping[str, object]:
        """The position its stream's iterator saves once it gave `index` records (`get_state`)."""
        ...

    def index_of(self, state: Mapping[str, object]) -> int:
        """How many records its stream's iterator gave at `state`, the inverse of `state_at`."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class IndexedShards(Protocol):
    """A shard opener that serves a shard's records by index too (`ShardRows`), None for a shard whose stream
    it cannot (a compressed file, a record format read whole)."""

    def indexed(self, shard: Shard) -> ShardRows | None: ...


@dataclasses.dataclass
class MappedRows:
    """`held` with `step` made of each record, one record of each: what a stream of them through `step`
    gives, at its stream's positions (a map holds none of its own)."""

    held: ShardRows
    step: Callable[[Batch], Batch]

    def rows(self, limit: int) -> int:
        return self.held.rows(limit)

    def __getitem__(self, index: int) -> Batch:
        return self.step(self.held[index])

    def state_at(self, index: int) -> Mapping[str, object]:
        return self.held.state_at(index)

    def index_of(self, state: Mapping[str, object]) -> int:
        return self.held.index_of(state)

    def close(self) -> None:
        self.held.close()


@dataclasses.dataclass(frozen=True)
class ShardManifest:
    """A streamed source's shards, in canonical order, and the reader that
    opens one: a picklable function of a shard and the grain `ReadOptions` its
    reading reads it under (None for Grain's own), returning a checkpointable
    grain `IterDataset` over the shard's records in order.

    When physical shards cannot fill the readers and workers, `subdivide`
    receives the needed count and returns exactly that many `Shard`s, each
    a disjoint part of these records with an exact per-part position read
    by the same `reader`. None keeps the physical-shard requirement.

    `index_ordered` states that the shards, one after another, read the
    records in their index order, as a store read by index streams them
    (`_indexed_manifest`).

    `counted`, where the shards state no rows that their store can count,
    returns each one's rows, given the reads it may make at once, which a read
    that needs them reads then (`sized`): a streamed Parquet store's files'
    from their footers, which a read that needs none never reads.

    `fixed_parts` states that `subdivide` cuts the same parts whatever its
    count, the store's own finer shards (a Parquet store's row groups): a
    stream read by them keys its fill by them, which its publication reads as
    the store's (`parts`, `dew.data.generation`)."""

    shards: tuple[Shard, ...]
    reader: ShardOpener
    subdivide: Callable[[int], tuple[Shard, ...]] | None = None
    index_ordered: bool = False
    counted: Callable[[int], tuple[int, ...]] | None = None
    fixed_parts: bool = False
    subdivided_by: str | None = None
    """The rule its `subdivide` cuts by where that rule changed from its first (`EVEN_CUT`), None where it
    cuts as it always has: a read that cuts by it holds it in its position (`cut`)."""
    cut: str | None = None
    """The rule its shards were cut finer by, where they were by a changed one (`subdivided_by`,
    `dew.data.shards.cut`): a read's position names its places in the shards it was dealt, so one saved
    under another cut is refused where it resumes (`dew.data.shards._Passing`), and one of a read its store
    cut by an unchanged rule, or not at all, resumes as it was."""
    alike: str | None = None
    """The rule its shards were cut finer by where it cut them as the first rule does (`cut` none): a
    position an earlier Dew saved naming it reads the same rows (`dew.data.shards._Passing`)."""

    @property
    def digest(self) -> str:
        """The shards' ids in their order as one digest: what a stream reads in turn, which a plan records
        as its `shards` rule's fact (`dew.data.compile._derived`) and a resume compares."""
        return hashlib.sha256("\n".join(shard.id for shard in self.shards).encode()).hexdigest()[:16]

    def parts(self) -> tuple[Shard, ...]:
        """The store's finer shards its subdivision always cuts (`fixed_parts`), as a read by more readers
        than its shards cuts them; none where it cuts by count, or cuts none."""
        if not self.fixed_parts or self.subdivide is None:
            return ()
        return self.subdivide(len(self.shards) + 1)

    def parted(self, reads: int) -> dict[str, tuple[Shard, ...]]:
        """Each shard's parts (`parts`), in order, by the shard's id: the run of parts whose rows make its
        own (`sized`, `reads` at once), every shard's in turn; none where a shard or a part states no rows
        (a filtered store's), or the parts make no shard's rows."""
        parts = self.parts()
        if not parts:
            return {}
        shards = self.sized(reads).shards
        if any(shard.rows is None for shard in (*shards, *parts)):
            return {}
        # A part of no rows holds no record any shard reads: the walk takes those that hold some.
        holding = [part for part in parts if part.rows]
        held: dict[str, tuple[Shard, ...]] = {}
        at = 0
        for shard in shards:
            taken = 0
            first = at
            while at < len(holding) and taken < (shard.rows or 0):
                taken += holding[at].rows or 0
                at += 1
            if taken != shard.rows:
                return {}
            held[shard.id] = tuple(holding[first:at])
        return held if at == len(holding) else {}

    def sized(self, reads: int) -> ShardManifest:
        """The manifest with each shard's rows its store counts (`counted`), `reads` at once (its reading's
        `Loading.threads`), as a read that needs them reads them (a bound in examples dealt by its shards'
        rows, a read placed by index, a pass's count); itself where its store counts none."""
        if self.counted is None:
            return self
        rows = self.counted(reads)
        return dataclasses.replace(self, shards=tuple(
            dataclasses.replace(shard, rows=count) for shard, count in zip(self.shards, rows, strict=True)),
            counted=None)


@runtime_checkable
class Source(Protocol):
    """A store a pipeline reads, and the read modes it supports."""

    def describe(self) -> str:
        """A stable description: store, URI, revision and split, never an address."""
        ...

    def label(self) -> str:
        """The store's short name in a run's metrics: its dataset, builder or file name."""
        ...

    def fingerprint(self) -> Mapping[str, object]:
        """The store's identity for a cache key and a run's plan: the URI, the
        resolved revision, and each file's size and ETag or generation."""
        ...

    def supports(self, read: Read) -> bool:
        """Whether the source can be read this way without provisioning."""
        ...

    def records(self, read: Read) -> Records:
        """The records by index, for a memory or an indexed read."""
        ...

    def manifest(self) -> ShardManifest:
        """The shards and their reader, for a streamed read."""
        ...

    def metadata(self) -> Mapping[str, object]:
        """Facts the store states about itself (class names, a mixture's
        shares, slot maxima, per-corpus token counts), never found by a scan."""
        ...

    def lengths(self) -> np.ndarray | None:
        """Each record's length when the store states it (a producer's index),
        which length grouping ranks by; None when it does not."""
        ...


class Provider(Dataset):
    """An external dataset: record lengths are unknown unless its provider supplies them."""

    def lengths(self) -> None:
        return None

    @staticmethod
    def _held_rows(rows: Records, read: Read) -> Records:
        return tuple(rows[index] for index in range(len(rows))) if read == "memory" else rows


_UNNAMED = itertools.count()
"""The places the stores a program makes without a name take in the order it makes them, which tell
apart two such stores read in one run (`unnamed`)."""


def unnamed() -> int:
    """The next place among the stores a program makes without a name: in its run, the key its
    counters and phases keep apart, the same in every run of the program, and no content
    version, which a store without a name has none of (`dew.data.plan.identified`)."""
    return next(_UNNAMED)


def url_label(url: str) -> str:
    """The name a store at `url` goes by: its last path part that is no pattern, without extensions
    (`s3://corpus/forum/*.jsonl` is `forum`, `data/train.jsonl.gz` is `train`)."""
    parts = [part for part in url.split("://", 1)[-1].split("/") if part and not set(part) & set("*?[{")]
    return parts[-1].split(".", 1)[0] if parts else url


@runtime_checkable
class Consumed(Protocol):
    """A source whose read of a given kind goes through another source.

    Wrappers rebuild over their consumed children, retaining their own policy.
    """

    def consumed(self, read: Read) -> Source:
        """The source a read of this one reads its records from."""
        ...


def _consumed(source: Source, read: Read) -> Source:
    return source.consumed(read) if isinstance(source, Consumed) else source


type Rows = Literal["read", "selected", "described", "materialized", "derived"]
"""How a view's rows stand to its source's (`View.rows`): its source's rows as a read took them, its
facts pinned (`read`); some of them, unchanged (`selected`); all of them with facts of its own
added (`described`); rows a memory read made by running a pipeline's first stages over them
(`materialized`); or rows another layout makes of them, windows or a cache's outputs
(`derived`)."""

SAME_ROWS: tuple[Rows, ...] = ("read", "selected", "described")
"""The views whose rows are their source's, or some of them: a walk to the store a run's records
come from (`dew.data.analysis._store`) passes through them."""


class View[S: Source]:
    """A source made of another's rows, `source`: a holdout's selection of them, a compile's read of
    them pinned, a memory read's materialized rows, windows packed of them. Every view names the
    source it reads `source`, so one walk reaches the sources beneath it (`beneath`), and says how
    its rows stand to that source's (`rows`), which decides what it keeps of the source unless it
    states its own: its name, how it is read (of its source's reads, those in `reads`, fewer where
    a selection takes fewer, `refusal` saying why and what reads instead), its records, shards and
    lengths; its facts (`metadata`, `stated`) whole
    where its rows are the source's, without their counts (`_uncounted`) where they are not; and a
    consumed read (`consumed`) taken through the source where its rows are the source's as read,
    or held as they are where it already holds what it read. Its identity (`fingerprint`) is its
    own. A store of several sources (a concatenation) or one that stands in for another when read
    (a Hub dataset's files) is no view."""

    source: S
    rows: ClassVar[Rows]
    memory_count: int | None = None  # A pinned read can keep its extent without keeping its rows.
    reads: ClassVar[tuple[Read, ...]] = READS
    refusal: ClassVar[str] = ""
    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[object]]]
    """Every view is a dataclass, which `consumed` rebuilds over its consumed source."""

    def label(self) -> str:
        return self.source.label()

    def describe(self) -> str:
        return self.source.describe()

    def supports(self, read: Read) -> bool:
        return read in self.reads and self.source.supports(read)

    def records(self, read: Read) -> Records:
        return records_of(self.source, read)

    def manifest(self) -> ShardManifest:
        return self.source.manifest()

    def lengths(self) -> np.ndarray | None:
        return self.source.lengths()

    def metadata(self) -> Mapping[str, object]:
        own = {key: read() for key, read in self._own().items()}
        stated = {key: value for key, value in own.items() if value is not None}
        return {**self._viewed(self._inherited().metadata()), **stated}

    def asked(self, keys: frozenset[str]) -> Mapping[str, object]:
        """Those of its facts named by `keys`: its store's asked alone (`asked`), taken as `metadata` takes
        all of them (`_viewed`), and those of its own asked, each read alone (`_own`; row 11638's review: a
        view's own facts were dropped, then read whole for any key)."""
        own = {key: read() for key, read in self._own().items() if key in keys}
        stored = {key: value for key, value in self._viewed(asked(self._inherited(), keys)).items()
                  if key in keys}
        return {**stored, **{key: value for key, value in own.items() if value is not None}}

    def _inherited(self) -> Source:
        """The source whose facts it states its own over (`_viewed`): its store, where it states no other."""
        return self.source

    def _viewed(self, facts: Mapping[str, object]) -> Mapping[str, object]:
        """Its store's facts as it states them (`facts`, all of them or those asked), its counts dropped
        where its rows are not its store's (`_uncounted`)."""
        return facts if self.rows in ("read", "described") else _uncounted(facts)

    def _own(self) -> Mapping[str, Callable[[], Stated]]:
        """The facts it states of its own over its store's, each by the read that states it, None where it
        states none: the one place a view states them, read only where asked (`asked`)."""
        return {}

    def stated(self) -> Mapping[str, object]:
        return _uncounted(stated(self.source)) if self.rows == "selected" else {}

    def _over_source(self, source: Source) -> Self:
        return dataclasses.replace(self, source=source)

    def consumed(self, read: Read) -> Self:
        if self.rows in ("selected", "described"):
            return self._over_source(_consumed(self.source, read))
        return self


@once
def memory_records(source: Source) -> Records:
    """Read this source once per compilation, running its own metadata inference before returning its rows."""
    return source.records("memory")


def records_of(source: Source, read: Read) -> Records:
    return memory_records(source) if read == "memory" else source.records(read)


def record_count(source: Source, read: Read) -> int:
    if read == "memory" and isinstance(source, View) and source.memory_count is not None:
        return source.memory_count
    return len(records_of(source, read))


def beneath(source: Source, through: Collection[Rows]) -> Iterator[Source]:
    """`source`, then the source each view reads, down through every view whose rows are of a kind
    in `through`, ending at the first source that is not one."""
    yield source
    while isinstance(source, View) and source.rows in through:
        source = source.source
        yield source


class Materialized(Source, Protocol):
    """A memory read's rows (`dew.data.materialize`): the source it read, the stages it ran over its
    rows and the source position each row came from."""

    source: Source
    ran: tuple[Stage, ...]
    identifiers: tuple[tuple[int, ...], ...]


def materialized(source: Source) -> TypeGuard[Materialized]:
    """Whether `source` holds rows a memory read made (`View.rows`)."""
    return isinstance(source, View) and source.rows == "materialized"


def _indexed_manifest(source: Source, uri: str, rows: int, reader: ShardOpener | None = None,
                      count: int | None = None, *, subdivides: bool = False) -> ShardManifest:
    """The records `source` reads by index as a stream: consecutive ranges of
    at most `rows` records, each `Shard` named by the record it starts at,
    which no copy of the source names otherwise, wherever it is, and read at
    `uri` as that slice of its indexed records (`_IndexedSlice`), or by
    `reader`, which reads the same slice with less than `source` to pickle; `count` its records, where its
    caller counted them. A manifest that `subdivides` (a positioned stream's fixed ranges) is cut, where
    more readers × workers read it than it holds ranges, into ranges of as many records as fill them all,
    each named alike by the record it starts at (docs/design/data.md: a store of fewer shards than its
    readers × workers is cut into that many)."""
    count = len(source.records("indexed")) if count is None else count
    subdivide = functools.partial(_even_ranges, uri, count, lambda start, end: f"records:{start}")
    return ShardManifest(_ranges(uri, count, rows), _IndexedSlice(source) if reader is None else reader,
                         subdivide=subdivide if subdivides else None,
                         subdivided_by=EVEN_CUT if subdivides else None,
                         index_ordered=True)


def _ranges(uri: str, count: int, size: int) -> tuple[Shard, ...]:
    """`count` records at `uri` in consecutive ranges of `size`, each named by the record it starts at."""
    return tuple(Shard(f"records:{start}", uri, start, min(start + size, count), min(size, count - start))
                 for start in range(0, count, size))


EVEN_CUT = "even"
"""The rule a store's ranges are cut finer by (`_even_ranges`): exactly the readers' count of ranges, their
sizes differing by one record at most, where its first cut ranges of `count // required` records, more of
them than readers; a read that cut its store holds it in its position
(`ShardManifest.cut`), so a position the first cut saved is refused, never read at other rows."""


def _even_ranges(uri: str, count: int, name: Callable[[int, int], str], required: int) -> tuple[Shard, ...]:
    """`count` records at `uri` cut into exactly `required` consecutive ranges, their sizes differing by one
    at most, each named by `name(start, end)` (`ShardManifest.subdivide`); none where it holds fewer
    records than ranges."""
    if count < required:
        return ()
    step, remainder = divmod(count, required)
    bounds = [index * step + min(index, remainder) for index in range(required + 1)]
    return tuple(Shard(name(start, end), uri, start, end, end - start)
                 for start, end in itertools.pairwise(bounds))


@runtime_checkable
class AsksFacts(Protocol):
    """A store that can state some of its facts without the work of stating them all (a raw Parquet store's,
    which opens no file for a fact its schema cannot state, `dew.data.sources.Files.asked`)."""

    def asked(self, keys: frozenset[str]) -> Mapping[str, object]:
        """Those of its facts (`Source.metadata`) named by `keys`."""
        ...


@runtime_checkable
class CommitsFacts(Protocol):
    """A store whose commitment (its manifest) states facts of its records, read with none of its records'
    files opened (`committed_facts`)."""

    def committed_facts(self) -> Mapping[str, object]:
        """What its commitment states of its records (its `stated` facts, of a committed store); none where
        it holds no commitment."""
        ...


def committed_facts(source: Source) -> Mapping[str, object]:
    """What `source` states of its records from its commitment alone (`CommitsFacts`), none of its
    records' files opened, through views whose rows are some of their source's as `View.stated` takes them;
    none of any other (the facts a stream states of a member it draws only as it reads it,
    `dew.data.compile._Facts.stated`; row 21818: a mix of committed stores read as a stream stated no
    field's shape)."""
    if isinstance(source, CommitsFacts):
        return source.committed_facts()
    if isinstance(source, View) and source.rows == "selected":
        return _uncounted(committed_facts(source.source))
    return {}


def asked(source: Source, keys: Iterable[str]) -> Mapping[str, object]:
    """Those of `source`'s facts named by `keys`: as it states them where it can ask for them alone
    (`AsksFacts`), else off all of them (`Source.metadata`); the one read a compile asks some facts of a
    store by (row 11638)."""
    wanted = frozenset(keys)
    if isinstance(source, AsksFacts):
        return source.asked(wanted)
    return {key: value for key, value in source.metadata().items() if key in wanted}


@runtime_checkable
class CountsField(Protocol):
    """A source that names the token field the valid targets it states count."""

    @property
    def counted(self) -> str | None: ...


def counted_field(source: Source) -> str | None:
    """The token field whose next tokens `source`'s stated valid targets count: the one it or the store under
    its views names (`CountsField`), else "text"."""
    if isinstance(source, CountsField):
        return source.counted
    return counted_field(source.source) if isinstance(source, View) else "text"


@runtime_checkable
class PositionedShards(Protocol):
    """A store whose stream can number its rows as its indexed read does, in shards of other bounds than
    its own (a text store's offset index, `dew.data.sources.Files.positioned_manifest`)."""

    def positioned_manifest(self) -> ShardManifest:
        """Its shards for a stream that numbers its rows (`stream_manifest`)."""
        ...


def stream_manifest(source: Source, *, positioned: bool) -> ShardManifest:
    """The shards a streamed read of `source` reads: where its rows are numbered (`positioned`, a
    `map_with_index` among its steps), those it numbers them by where it states them (`PositionedShards`),
    else its own (`Source.manifest`)."""
    if positioned and isinstance(source, PositionedShards):
        return source.positioned_manifest()
    return source.manifest()


def _single_indexed_manifest(source: Source, uri: str) -> ShardManifest:
    """One whole-store shard `(0..count)` for a single-reader stream, preserving the single-shard
    positions earlier runs saved, with row-wise `subdivide` when readers × workers exceed one."""
    count = len(source.records("indexed"))
    return ShardManifest(
        (Shard(uri, uri, 0, count, count),),
        _IndexedSlice(source),
        # Cut by its first rule, its ranges and their names as earlier runs saved them: no cut to name.
        subdivide=functools.partial(_even_ranges, uri, count, lambda start, end: f"{uri}:{start}:{end}"),
        index_ordered=True,
    )


@dataclasses.dataclass(frozen=True)
class _IndexedSlice:
    """Reads a shard of `_indexed_manifest` as the slice of `source`'s indexed
    records it spans. It pickles with its source, as Grain's worker processes
    need."""

    source: Source

    def __call__(self, shard: Shard, options: pygrain.ReadOptions | None = None) -> pygrain.IterDataset:
        import grain.python as pygrain

        records = pygrain.MapDataset.source(self.source.records("indexed"))
        return records[shard.start : shard.stop].to_iter_dataset(options)


__all__ = ["READS", "Consumed", "Read", "Shard", "ShardManifest", "Source"]


def source_record(value: object) -> Batch | bytes | None:
    """`value` as a source's record: a mapping of named fields, bytes, or None for a missing one; any other
    refused. The one rule every source boundary reads (memory, Hugging Face, TFDS, an iterator's rows, a
    decoded ArrayRecord)."""
    if value is None or isinstance(value, bytes):
        return value
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return value
    raise TypeError(f"source feature record must have named fields or bytes, got {type(value).__name__}")
