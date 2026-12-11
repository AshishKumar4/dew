"""Corpora phases share (`dew.data.pipeline.Phases`): what a phase reads (`_corpora`) and where among its
mixes (`_placed`), a corpus by its content however a chain names it (`_corpus_key`), and the members each
phase on its own stream continues another's by (`_shared_streams`); of phases read in one global order, each corpus by its name
(`_order_keys`), what those before one trained of it (`_Trained`, `_delivered`) and the phase reading it
on past it (`_continued`)."""

from __future__ import annotations

import dataclasses
import functools
import json
from collections.abc import Callable, Iterator, Mapping

from dew._records import JSON, json_value
from dew.data.analysis import _drops, _member_keys, _members, _name, _until, same_stage
from dew.data.lowering import _member_key
from dew.data.mixing import Proportions, stated_weights
from dew.data.ordering import Places, place_of
from dew.data.pipeline import (
    BatchStage,
    Combined,
    Interleave,
    Limit,
    Mixture,
    Phases,
    Pipeline,
    Repeat,
    Shuffle,
    Slice,
    Stage,
    TokenBudget,
    TokenSplit,
    with_children,
)
from dew.data.plan import fingerprint, identified, structured


def _corpus_key(chain: Pipeline, *, local: bool = False) -> str:
    """A corpus (`_corpora`) as phases share it, whatever a chain names it: its store's content
    (`Source.fingerprint`); a concatenation's, its members' in order, each what it reads and the steps it
    reads it through (`dew.data.plan.structured`). With `local`, a store whose content only its name states
    (a Grain dataset, a torch dataset, an iterator), given none, is besides the one object it is in this
    process (its `id`), which `_corpus_keys` reads its run's corpora apart by and no saved key states: its
    description names an unnamed store by its type alone, alike for two torch datasets of one class (train
    1490's P-F7)."""
    def read_of(pipeline: Pipeline) -> JSON:
        source = pipeline.source
        if not isinstance(source, Combined):
            stated = json.loads(json.dumps(source.fingerprint(), sort_keys=True, default=str))
            if local and not identified(stated):
                stated = {"unnamed": id(source), **stated}
            return stated
        weights = {"weights": list(source.weights)} if isinstance(source, Mixture) else {}
        members = [[read_of(child), [structured(stage) for stage in child.stages]]
                   for child in source.pipelines]
        return json_value({type(source).__name__: members, **weights}, "a corpus's key")

    return fingerprint(read_of(chain))


def _corpus_keys(phases: Phases) -> Callable[[Pipeline], str]:
    """The first local store with a content keeps the original cursor key. Other anonymous stores
    stating that same content receive stable ordinals in phase order, even if later phases are appended."""
    names: dict[str, dict[str, str]] = {}
    assigned: dict[int, str] = {}
    for pipeline in phases.pipelines:
        for chain in _corpora(pipeline):
            identity = id(chain.source)
            if identity in assigned:
                continue
            content = _corpus_key(chain)
            pool = names.setdefault(content, {})
            local = _corpus_key(chain, local=True)
            if local not in pool:
                pool[local] = content if not pool else fingerprint({"content": content, "place": len(pool)})
            assigned[identity] = pool[local]
    return lambda chain: assigned[id(chain.source)]


def _order_keys(phases: Phases, records: Callable[[Pipeline], int | None]) -> _OrderKeys:
    """Key a corpus by its name, splitting distinct content and views in first-use order. Take the
    keys lazily, after the first phase may have provisioned its store, and keep them when later phases
    provision theirs. Coordinates translate bounded places back to that corpus's whole order."""
    @functools.cache
    def keys() -> dict[int, str]:
        # By name, each content and view in the order the phases first read them, a view told from another
        # by its steps' equivalence (`_same_view`), never by a description of them; each written chain's key
        # kept by the chain itself, which the phases hold for the read (no key states it).
        stores: dict[str, list[tuple[str, tuple[Stage, ...]]]] = {}
        assigned: dict[int, str] = {}
        for pipeline in phases.pipelines:
            for chain in _corpora(pipeline):
                name, view, content = _name(chain), _view(chain), _corpus_key(chain, local=True)
                contents = stores.setdefault(name, [])
                place = next((at for at, (stated, seen) in enumerate(contents)
                              if stated == content and _same_view(seen, view)), None)
                if place is None:
                    place = len(contents)
                    contents.append((content, view))
                assigned.setdefault(id(chain), name if place == 0 else fingerprint({"name": name,
                                                                                    "place": place}))
        return assigned

    def key(chain: Pipeline) -> str:
        return keys()[id(chain)]

    return _OrderKeys(key, records)


class _OrderKeys:
    """Each corpus of phases read in one global order by its key (`_order_keys`; called), and where each chain
    the phases wrote places it among its whole's places (`coordinates`), each found once."""

    def __init__(self, key: Callable[[Pipeline], str], records: Callable[[Pipeline], int | None]):
        self._key, self._records = key, records
        self._placed: dict[int, tuple[Pipeline, _Coordinates]] = {}

    def __call__(self, chain: Pipeline) -> str:
        return self._key(chain)

    def coordinates(self, chain: Pipeline) -> _Coordinates:
        """Where `chain` places its corpus among its whole's places (`_Coordinates`): through the first bound
        it cuts its view to before it places its records (`_bound`), its whole's records a pass counted where
        a place past the bound asks (`records`), once; its whole's own places where it bounds none."""
        if id(chain) not in self._placed:
            bound = _bound(chain)
            whole = (_Coordinates() if bound is None else _Coordinates(
                bound[1], functools.cache(functools.partial(
                    self._records, dataclasses.replace(chain, stages=chain.stages[:bound[0]]))),
                _name(chain)))
            self._placed[id(chain)] = chain, whole
        return self._placed[id(chain)][1]


def _bound(chain: Pipeline) -> tuple[int, tuple[int, ...]] | None:
    """The bounds `chain` cuts its view (`_view`) to before it places its records (`_placing`), the takes and
    slices from its start there: the stage of its first, before which its view is whole, and the records each
    keeps of what reaches it, in order, a negative one all but that many (`_Coordinates.limit`); None where it
    cuts none. A take of passes (`Limit.passes`) bounds no prefix."""
    bounds = []
    for at in range(len(_view(chain)), _placing(chain)):
        match chain.stages[at]:
            case Limit(count=count, passes=None):
                bounds.append((at, count))
            case Slice(selection=selection) if selection.stop is not None:
                bounds.append((at, selection.stop))
    return (bounds[0][0], tuple(kept for _, kept in bounds)) if bounds else None


@dataclasses.dataclass(frozen=True)
class _Coordinates:
    """Where a chain's places (its first repeat's rows, `place_of`) stand among its whole's (the same view's,
    bound by nothing): a chain that bounds its view to its first `limit` records before it repeats them (a
    take, a slice from its start) places its `k`th row at its whole's place `k // limit * length + k % limit`,
    `length` its whole's records a pass (`length`, counted only where a place past the bound asks): the same
    record in the same pass of the whole, so phases reading one corpus through other bounds continue each
    other's places, each once, where a bound's passes had placed its rows past its records into records of
    the whole no phase read (row 15073: two passes of a take of two, four places, continued a whole of eight
    at its fifth record). Its whole's own places where it bounds none, or its bound holds its whole."""

    bounds: tuple[int, ...] = ()
    length: Callable[[], int | None] = dataclasses.field(default=lambda: None, compare=False)
    name: str = ""

    @functools.cached_property
    def limit(self) -> int | None:
        """The records a pass of the chain reads (`bounds`, each of what reaches it in turn, a negative one
        all but that many: the whole's records a pass counted where the first is); None where it bounds
        none."""
        kept = None
        for bound in self.bounds:
            if bound < 0:
                whole = self._whole()
                kept = max((whole if kept is None else min(whole, kept)) + bound, 0)
            else:
                kept = bound if kept is None else min(kept, bound)
        return kept

    def _whole(self) -> int:
        """The whole's records a pass, refused where its read counts none."""
        length = self.length()
        if length is None:
            raise ValueError(f"a phase reads {self.name} through bounds of {list(self.bounds)} records a "
                             "pass and past them, placing its rows by its whole's records a pass, which its "
                             "read counts none of: read it by index, or within its first pass")
        return length

    def whole(self, place: int) -> int:
        """The whole's place of this chain's `place`."""
        if self.limit is None or place < self.limit:
            return place
        length = self._whole()
        return place if length <= self.limit else place // self.limit * length + place % self.limit

    def chain(self, trained: _Trained) -> _Trained:
        """`trained`, places of the whole, as this chain's places: its first place whose whole's place they
        hold not, and those past it they hold, each a record its passes read (`Places.kept`)."""
        limit = self.limit
        if limit is None or (trained.low <= limit and not trained.past.above(limit)):
            return trained
        length = self._whole()
        if length <= limit:
            return trained
        passes, record = divmod(trained.low, length)
        return _Trained(passes * limit + min(record, limit)).joined(trained.past.kept(limit, of=length))

    def drawn(self, before: _Trained, count: int) -> _Trained:
        """`before`, places of the whole, and the next `count` rows this chain draws reading on in order from
        where they leave it (`_Trained.drawn`), as places of the whole: past the bound's first pass, its
        places from where `before` leaves it to where the draw does, the first `limit` records of each pass
        of the whole they reach, as one row of passes (`Places.kept`), those `before` held among them."""
        mine = self.chain(before)
        after = mine.drawn(count)
        limit = self.limit
        # A chain that bounds none places its records as the whole does (`chain`).
        if limit is None or (mine is before and (after.low <= limit or self._whole() <= limit)):
            # The whole's own places, read in order within the bound's first pass or a bound holding it all.
            return after
        drew = Places.of([(mine.low, after.low)], limit)
        return before.joined(drew.kept(self._whole(), of=limit))


def _view(chain: Pipeline) -> tuple[Stage, ...]:
    """The program that puts each of `chain`'s records where it places them for the phases that continue it
    (`_placing`): its steps before those places through the last that puts a record at another place than
    the one it read it at (`_moves`). Every step before that one shapes what it moves (a prefix before a
    token holdout cuts another order's tokens, a step on each record their lengths), so all of them are the
    view; the steps after it that keep every place (a prefix, a step on each record) and those after the
    places (a batch, a repeat) are none of it: a prefix continues its whole. Places
    count records, not tokens: a token holdout's either part is a view of its own, its records spans of the
    store's documents (`dew.data.lowering._token_spans`: the one it cuts in two in each part, a document of
    no tokens in neither), so the whole read after one part reads from its own start."""
    for at in range(_placing(chain) - 1, -1, -1):
        if _moves(chain.stages[at]):
            return chain.stages[:at + 1]
    return ()


def _same_view(left: tuple[Stage, ...], right: tuple[Stage, ...]) -> bool:
    """Whether two views (`_view`) are one: step for step the same (`same_stage`), a step whose identity a
    plan states wholly by its code and what it closes over (a function a factory made) equal to another's
    alike, one it names by its kind alone (a lambda, a partial) the same only as the same object, so two
    views no identity tells apart are two, as two of one factory's functions over other lengths are."""
    return len(left) == len(right) and all(same_stage(made, kept) for made, kept in zip(left, right,
                                                                                        strict=True))


def _moves(stage: Stage) -> bool:
    """Whether `stage` puts a record at another place than the one it reads it at: it drops or makes records
    (`_drops`; a token holdout's spans, either part's), reorders them (a shuffle, an interleave) or skips
    some first (a slice from past its start or by a stride)."""
    match stage:
        case Shuffle() | Interleave() | TokenSplit():
            return True
        case Slice(selection=selection):
            return (selection.start or 0) != 0 or (selection.step or 1) != 1
        case _:
            return _drops(stage)


def _placing(chain: Pipeline) -> int:
    """Where `chain` places its records for the phases that continue it: at its first repeat
    (`dew.data.ordering.place_of`), else where a repeat its continuation writes goes, before its batch (a
    repeat after a batch would read on in batches)."""
    repeat = place_of(chain)
    return _until(chain.stages, (BatchStage, TokenBudget)) if repeat is None else repeat


def _shared_streams(phases: Phases) -> tuple[Phases, tuple[dict[str, str], ...]]:
    """Bind recurring corpora to their member keys before building the per-phase streams.

    A phase reading a shared store alone reads it as a singleton mix. Its batch and later steps remain
    outside the mix. Every occurrence must draw the same rows under the same key for a cursor to pass
    from one phase to the next.
    """
    chains = list(phases.pipelines)
    by_phase: list[dict[str, str]] = [{} for _ in chains]
    reads: dict[str, list[tuple[int, Pipeline]]] = {}
    key = _corpus_keys(phases)
    for i, pipeline in enumerate(chains):
        for corpus in _corpora(pipeline):
            reads.setdefault(key(corpus), []).append((i, corpus))

    @functools.cache
    def direct(i: int) -> dict[int, str]:
        # Built once per mix, not once per member. A repeated object is reached by its first key,
        # as in the original cursor format.
        source = chains[i].source
        if not isinstance(source, Mixture):
            return {}
        names = _member_keys(_members(source.pipelines))
        keys: dict[int, str] = {}
        for part, name in zip(source.pipelines, names, strict=True):
            keys.setdefault(id(part), name)
        return keys

    for corpus, occurrences in reads.items():
        first = occurrences[0][0]
        if occurrences[-1][0] == first:
            continue
        previous = None
        for i, chain in occurrences:
            if chain is chains[i] and not isinstance(chain.source, Combined):
                at = _until(chain.stages, (BatchStage, TokenBudget))
                member = Pipeline(chain.source, chain.stages[:at], chain.name)
                chains[i] = dataclasses.replace(chain, source=Mixture((member,), (1.0,)),
                                                stages=chain.stages[at:])
                chain = member
            name = direct(i).get(id(chain))
            if name is None:
                other = next(index for index, _ in occurrences if index != i)
                raise ValueError(f"phases {min(i, other)} and {max(i, other)} share {_name(chain)}, but phase "
                                 f"{i} reads it inside another chain; use a direct mix member in each phase")
            if previous is not None:
                stages, key_name = previous
                if not _same_view(stages, chain.stages):
                    raise ValueError(f"phases {first} and {i} read {_name(chain)} through different steps; "
                                     "place the different steps after their mix")
                if name != key_name:
                    raise ValueError(f"phases {first} and {i} read {_name(chain)} by different member keys "
                                     f"({key_name}, {name}); name it alike in both phases")
            else:
                previous = chain.stages, name
            by_phase[i][name] = corpus
    return dataclasses.replace(phases, pipelines=tuple(chains)), tuple(by_phase)


def _corpora(pipeline: Pipeline) -> Iterator[Pipeline]:
    """Each corpus a phase's order places records of (`_Trained`): a chain under `pipeline`'s mixtures that
    reads a store, or a concatenation, whose join is one corpus (`_continued` reads the join on)."""
    if isinstance(pipeline.source, Mixture | Phases):
        for child in pipeline.source.pipelines:
            yield from _corpora(child)
    else:
        yield pipeline


def _placed(pipeline: Pipeline, place: tuple[int, ...] = ()) -> Iterator[tuple[tuple[int, ...], Pipeline]]:
    """Each corpus under `pipeline`'s mixes (`_corpora`), by its place among them: its member's key in each
    mix above it (`dew.data.lowering._member_key`), as a phase's read keys a corpus's draws and skips
    (`_Build.corpus`). Its members' names or places, which no preparation of a store changes, where a
    store's own name (`_name`) a promoted generation's or a pinned store's may."""
    source = pipeline.source
    if isinstance(source, Mixture | Phases):
        for key, child in zip(_member_keys(_members(source.pipelines)), source.pipelines, strict=True):
            yield from _placed(child, (*place, _member_key(key)))
    else:
        yield place, pipeline


@dataclasses.dataclass(frozen=True)
class _Trained:
    """What the phases before one trained of a corpus, by its places, where its whole's first repeat reads
    it (its rows where it repeats nothing; a chain bounding it places its rows among them, `_Coordinates`):
    every place before `low`, and `past`, each past it, by runs of passes (`Places`): a phase that read a
    bound prefix pass after pass one row for them all."""

    low: int = 0
    past: Places = dataclasses.field(default_factory=Places)

    def drawn(self, count: int) -> _Trained:
        """These and the next `count` places not among them, as a phase that reads on in order draws them."""
        reach = self.past.free(self.low, count)
        return _Trained(reach).joined(self.past.above(reach))

    def joined(self, places: Places) -> _Trained:
        """These and `places` (none before `low`): `low` on past those they hold from it."""
        held = self.past.union(places)
        low = held.free(self.low, 1) - 1
        return _Trained(low, held.above(low))

    def union(self, other: _Trained) -> _Trained:
        """These and `other`'s places: what two reads of one corpus trained, each from where the phases
        before left it (two members of a mix reading it under two names)."""
        low = max(self.low, other.low)
        return _Trained(low).joined(self.past.union(other.past).above(low))

    def skipped(self) -> tuple[int, Places]:
        """Where a phase continuing the corpus starts it, and the places past it it draws past
        (`_Build.skipped`, `dew.data.ordering.Skipping`)."""
        return self.low, self.past


def _continued(pipeline: Pipeline, consumed: Mapping[str, _Trained], key: _OrderKeys) -> Pipeline:
    """`pipeline` reading each corpus on from where the phases before left it (`consumed`, places of each
    whole): from the first of its chain's places whose whole's place they did not train (a slice after its
    first repeat, `_OrderKeys.coordinates`), the places past it they did drawn past by its build
    (`dew.data.compile._skipping`)."""
    if isinstance(pipeline.source, Phases):
        raise ValueError("nested phases are not an indexed record order")
    if not consumed:
        return pipeline
    if isinstance(pipeline.source, Mixture):
        return with_children(pipeline, functools.partial(_continued, consumed=consumed, key=key))
    trained = key.coordinates(pipeline).chain(consumed.get(key(pipeline), _Trained()))
    offset = trained.low
    if not offset and not trained.past:
        return pipeline
    repeat = place_of(pipeline)
    if repeat is None:
        # A chain that repeats nothing read on past its end, its records repeated before its batch.
        repeat = _placing(pipeline)
        pipeline = dataclasses.replace(pipeline, stages=(*pipeline.stages[:repeat], Repeat(None),
                                                         *pipeline.stages[repeat:]))
    continuation = (*pipeline.stages[:repeat + 1], Slice(slice(offset, None)), *pipeline.stages[repeat + 1:])
    return dataclasses.replace(pipeline, stages=continuation)


def _delivered(staged: Pipeline, pipeline: Pipeline, count: int, before: Mapping[str, _Trained],
               consumed: dict[str, _Trained], key: _OrderKeys) -> None:
    """Into `consumed`, the next `count` records of each corpus a phase's order reads of `staged`, the chain
    `pipeline` as staged, each by its written chain's key (`key`, `dew.data.compile._consumed_by`): a mix's
    members' by the counts its indexed read draws them by (`ProportionalSelection`), its weights as staged.
    Each read of a corpus draws on from where the phases `before` this one left it, two reads of it (two
    members of a mix under two names) the union of their places, not one read on past the other's, each
    place its whole's (`_OrderKeys.coordinates`)."""
    match staged.source, pipeline.source:
        case Phases(), _:
            raise ValueError("nested phases have no single corpus share")
        case Mixture() as mix, Mixture() as written:
            weights = mix.weights if mix.tokens is None else stated_weights(mix)
            counts = Proportions.of(weights, mix.seed).counts(count)
            for child, member, taken in zip(mix.pipelines, written.pipelines, counts, strict=True):
                _delivered(child, member, taken, before, consumed, key)
        case (Mixture(), _) | (_, Mixture()):
            raise TypeError("a phase staged reads the mixes it was written with")
        case _:
            corpus = key(pipeline)
            drawn = key.coordinates(pipeline).drawn(before.get(corpus, _Trained()), count)
            consumed[corpus] = consumed.get(corpus, _Trained()).union(drawn)


def _reorders(pipeline: Pipeline) -> bool:
    """Whether `pipeline`'s order moves its rows past the places its corpora are drawn at (`_Trained`): a
    shuffle, slice, take or repeat after a mix, or a shuffle after a corpus's first repeat, where the records
    it read hold no prefix of each corpus's draws."""
    source = pipeline.source
    if isinstance(source, Mixture):
        return (any(isinstance(stage, (Shuffle, Slice, Limit, Repeat)) for stage in pipeline.stages)
                or any(_reorders(child) for child in source.pipelines))
    repeat = place_of(pipeline)
    return repeat is not None and any(isinstance(stage, Shuffle) for stage in pipeline.stages[repeat + 1:])
