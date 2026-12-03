"""Corpora phases share (`dew.data.pipeline.Phases`): what a phase reads (`_corpora`) and where among its
mixes (`_placed`), a corpus by its content however a chain names it (`_corpus_key`), and the members each
phase on its own stream continues another's by (`_shared`), a corpus a phase reads alone read as the one
member of a mix (`_alone_mixed`); of phases read in one global order, each corpus by its name
(`_order_keys`), what those before one trained of it (`_Trained`, `_delivered`) and the phase reading it
on past it (`_continued`)."""

from __future__ import annotations

import bisect
import dataclasses
import functools
import json
from collections.abc import Callable, Iterable, Iterator, Mapping

from dew._records import JSON, json_value
from dew.data.analysis import _drops, _member_keys, _members, _name, _until, same_stage
from dew.data.lowering import _member_key
from dew.data.mixing import Proportions, _weights
from dew.data.ordering import place_of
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
    """The key each corpus `phases` read is shared and saved by: its content's (`_corpus_key`), the key a
    run's saved cursor names, for the first corpus in phase order that states that content, an unnamed
    store reused across phases among them; for each later corpus of one content (another unnamed store
    alike in every stated field), the content's with its place among them, so they share no corpus (row
    14119) and no saved cursor's key moves, a phase appended after them included (train 1484: a reused
    unnamed store's moved, its phase read again from its start). A corpus's own place in the process
    (`_corpus_key`'s `local`) tells a repeat of it from another; no key states it."""
    chains = [chain for pipeline in phases.pipelines for chain in (pipeline, *_corpora(pipeline))]
    seen: dict[str, list[str]] = {}
    for chain in chains:
        held = seen.setdefault(_corpus_key(chain), [])
        if (local := _corpus_key(chain, local=True)) not in held:
            held.append(local)

    def key(chain: Pipeline) -> str:
        content = _corpus_key(chain)
        place = seen[content].index(_corpus_key(chain, local=True))
        return content if place == 0 else fingerprint({"content": content, "place": place})

    return key


def _order_keys(phases: Phases, records: Callable[[Pipeline], int | None]) -> _OrderKeys:
    """The key one global order's continuation tallies each corpus `phases` read by
    (`dew.data.compile._consumed_by`, `_continued`): the name its phase reads it under (`_name`), as a
    mix's member's draws and shuffles are keyed by it, so a store read under two names is two corpora, and
    one read under one name in two phases one, continued past what the first trained; a later store of a
    name that reads another content, or an unnamed store alike in every stated field (two torch datasets of
    one class, whose descriptions are their class's: train 1490's P-F7, 1504's F5), or one read in another
    view of its places (`_view`, `_same_view`: the trained side of a token holdout beside the held, row
    14641), the name with its place among them, an ordinal of the order the phases read them in, which a
    saved key states with no object of the process. Taken once, where a later phase first asks (its first
    phase prepared, so a store it provisioned in place states its index for every copy, as a resume's does:
    taken before, a copy's facts were held without it and its plan moved on resuming; the review of train
    1504's F5), and kept by each chain the phases wrote, which every reader of the order asks by (a store a
    later phase provisions in place keeps its chain's key); with where each chain places its corpus among
    its whole's places (`_OrderKeys.coordinates`), `records` counting a chain's records a pass."""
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
                # All but `-bound` of what reaches it: of the whole's records, or of fewer a bound kept.
                kept = max(min(self._whole(), self._whole() if kept is None else kept) + bound, 0)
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
        hold not, and those past it they hold, each a record its passes read."""
        limit = self.limit
        if limit is None or (trained.low <= limit and all(held < limit for held in trained.past)):
            return trained
        length = self._whole()
        if length <= limit:
            return trained
        passes, record = divmod(trained.low, length)
        held = {place // length * limit + place % length for place in trained.past if place % length < limit}
        low = passes * limit + min(record, limit)
        while low in held:
            low += 1
        return _Trained(low, frozenset(place for place in held if place > low))

    def drawn(self, before: _Trained, count: int) -> _Trained:
        """`before`, places of the whole, and the next `count` rows this chain draws reading on in order from
        where they leave it (`_Trained.drawn`), as places of the whole."""
        mine = self.chain(before)
        after = mine.drawn(count)
        limit = self.limit
        if mine is before and (limit is None or after.low <= limit or self._whole() <= limit):
            # The whole's own places, read in order within the bound's first pass or a bound holding it all.
            return after
        drew = (place for place in range(mine.low, after.low) if place not in mine.past)
        return before.joined(map(self.whole, drew))


def _view(chain: Pipeline) -> tuple[Stage, ...]:
    """The program that puts each of `chain`'s records where it places them for the phases that continue it
    (`_placing`): its steps before those places through the last that puts a record at another place than
    the one it read it at (`_moves`). Every step before that one shapes what it moves (a prefix before a
    token holdout cuts another order's tokens, a step on each record their lengths), so all of them are the
    view; the steps after it that keep every place (a prefix, a step on each record) and those after the
    places (a batch, a repeat) are none of it: a prefix continues its whole (train 1504's F5 review). Places
    count records, not tokens: a token holdout's either part is a view of its own, its records spans of the
    store's documents (`dew.data.lowering._token_spans`: the one it cuts in two in each part, a document of
    no tokens in neither), so the whole read after one part reads from its own start."""
    placed = chain.stages[:_placing(chain)]
    moved = [at for at, stage in enumerate(placed) if _moves(stage)]
    return tuple(placed[:moved[-1] + 1]) if moved else ()


def _same_view(left: tuple[Stage, ...], right: tuple[Stage, ...]) -> bool:
    """Whether two views (`_view`) are one: step for step the same (`same_stage`), a step whose identity a
    plan states wholly by its code and what it closes over (a function a factory made) equal to another's
    alike, one it names by its kind alone (a lambda, a partial) the same only as the same object, so two
    views no identity tells apart are two (train 1575's F1: told by a description that leaves out what a
    function closes over, two of one factory's functions over other lengths were one)."""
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
    repeat after a batch would read on in batches; train 1504's F5 review)."""
    repeat = place_of(chain)
    return _until(chain.stages, (BatchStage, TokenBudget)) if repeat is None else repeat


def _alone_mixed(phases: Phases) -> Phases:
    """`phases`, read each on its own stream (`StepPhases`), with each phase that reads a corpus another
    phase reads too, and reads it alone (the phase's chain a store's), reading it as the one member of a
    mix of its own: its steps before its batch the member's, the batch and the steps after it the mix's.
    A phase on its own stream continues a corpus it shares by its member's draws (`_shared`), so a corpus
    read alone continues as `mix([(corpus, 1.0)])` written in each phase does, where it was refused. A
    phase that reads it otherwise (in a mix of its own, a concatenation) stays as written. Every phase of a
    read on its own streams is staged from the phases so read (`dew.data.compile._compile_phases`)."""
    key = _corpus_keys(phases)
    keys = [{key(chain) for chain in _corpora(pipeline)} for pipeline in phases.pipelines]
    shared = {key for index, held in enumerate(keys) for key in held
              if any(key in others for at, others in enumerate(keys) if at != index)}

    def mixed(pipeline: Pipeline) -> Pipeline:
        if isinstance(pipeline.source, Combined) or key(pipeline) not in shared:
            return pipeline
        cut = _until(pipeline.stages, (BatchStage, TokenBudget))
        # The member the corpus and its steps, named as the phase names it; its read and loading the phase's.
        member = Pipeline(pipeline.source, pipeline.stages[:cut], pipeline.name)
        return dataclasses.replace(pipeline, source=Mixture((member,), (1.0,)), stages=pipeline.stages[cut:])

    return dataclasses.replace(phases, pipelines=tuple(mixed(pipeline) for pipeline in phases.pipelines))



def _shared(phases: Phases) -> tuple[dict[str, str], ...]:
    """Each phase's mix members a phase on its own stream (`StepPhases`) reads on from another phase, by
    member key, and the corpus each is (`_corpus_key`; a concatenation is one, its join): the next phase
    that reads a corpus continues it from the draws the run trained of it (`dew.data.mixing.Stamping`).
    Refuses a shared corpus a phase reads other than as a member of its own mix, whose position no key
    names, and one two phases read through other steps before their mixes, where the earlier's draws are
    no draws of the later's."""
    key = _corpus_keys(phases)
    reads: dict[str, list[tuple[int, Pipeline]]] = {}
    for index, pipeline in enumerate(phases.pipelines):
        for chain in _corpora(pipeline):
            reads.setdefault(key(chain), []).append((index, chain))
    shared = {corpus: read for corpus, read in reads.items() if len({index for index, _ in read}) > 1}
    members: list[dict[str, str]] = [{} for _ in phases.pipelines]
    keyed: dict[str, str] = {}
    for corpus, read in shared.items():
        (first, chain), *_ = read
        for index, held in read:
            mix = phases.pipelines[index].source
            if not isinstance(mix, Mixture) or not any(held is child for child in mix.pipelines):
                # The phase that reads it otherwise may be the first that reads it: name another beside it.
                other = next(at for at, _ in read if at != index)
                raise ValueError(f"phases {min(index, other)} and {max(index, other)} both read "
                                 f"{_name(held)}, and phase {index} reads it other than as a member of its "
                                 "own mix, where a phase continues a corpus it shares by the member's key: "
                                 f"read it as one (`mix([({_name(held)}, 1.0)])` where the phase reads it "
                                 "alone)")
            if len(held.stages) != len(chain.stages) or not all(
                    same_stage(made, kept) for made, kept in zip(held.stages, chain.stages, strict=True)):
                raise ValueError(f"phases {first} and {index} read {_name(held)} through other steps "
                                 "before their mixes, so where the one left it is no place in the other's "
                                 "read: give it the same steps in each, and the steps that differ after the "
                                 "mix")
            place = next(at for at, child in enumerate(mix.pipelines) if child is held)
            member = _member_keys(_members(mix.pipelines))[place]
            # A member's draws and its steps' randomness are keyed by its key in its mix (`_member_key`).
            if keyed.setdefault(corpus, member) != member:
                raise ValueError(f"phases {first} and {index} read {_name(held)} under other keys in their "
                                 f"mixes ({keyed[corpus]}, {member}), which key its shuffles and draws: name "
                                 "it (`.named(...)`) alike in each, or keep its place among the unnamed")
            members[index][member] = corpus
    return tuple(members)


def _corpora(pipeline: Pipeline) -> Iterator[Pipeline]:
    """Each corpus a phase's order places records of (`_Trained`): a chain under `pipeline`'s mixtures that
    reads a store, or a concatenation, whose join is one corpus (`_continued` reads the join on)."""
    return (chain for _, chain in _placed(pipeline))


def _placed(pipeline: Pipeline, place: tuple[int, ...] = ()) -> Iterator[tuple[tuple[int, ...], Pipeline]]:
    """Each corpus under `pipeline`'s mixes (`_corpora`), by its place among them: its member's key in each
    mix above it (`dew.data.lowering._member_key`), as a phase's read keys a corpus's draws and skips
    (`_Build.corpus`). Its members' names or places, which no preparation of a store changes, where a
    store's own name (`_name`) a promoted generation's or a pinned store's may (train 1504's F5 review)."""
    source = pipeline.source
    if isinstance(source, Mixture | Phases):
        members = _members(source.pipelines)
        for index, child in enumerate(source.pipelines):
            yield from _placed(child, (*place, _member_key(members, index)))
    else:
        yield place, pipeline


@dataclasses.dataclass(frozen=True)
class _Trained:
    """What the phases before one trained of a corpus, by its places, where its whole's first repeat reads
    it (its rows where it repeats nothing; a chain bounding it places its rows among them, `_Coordinates`):
    every place before `low`, and `past`, each past it."""

    low: int = 0
    past: frozenset[int] = frozenset()

    def drawn(self, count: int) -> _Trained:
        """These and the next `count` places not among them, as a phase that reads on in order draws them."""
        skipped = sorted(place - self.low for place in self.past)
        # The fewest places from `low` that hold `count` not trained already.
        reach = count
        while (moved := count + bisect.bisect_left(skipped, reach)) != reach:
            reach = moved
        return _Trained(self.low + reach).joined(place for place in self.past if place >= self.low + reach)

    def joined(self, places: Iterable[int]) -> _Trained:
        """These and `places` (none before `low`)."""
        held, low = set(self.past).union(places), self.low
        while low in held:
            held.discard(low)
            low += 1
        return _Trained(low, frozenset(held))

    def union(self, other: _Trained) -> _Trained:
        """These and `other`'s places: what two reads of one corpus trained, each from where the phases
        before left it (two members of a mix reading it under two names)."""
        low = max(self.low, other.low)
        return _Trained(low).joined(place for place in (*self.past, *other.past) if place >= low)

    def skipped(self) -> tuple[int, ...]:
        """The places past `low` a phase continuing the corpus draws past, counted from `low`
        (`_Build.skipped`)."""
        return tuple(sorted(place - self.low for place in self.past))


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
    members of a mix under two names) the union of their places, not one read on past the other's (train
    1504's F5 review), each place its whole's (`_OrderKeys.coordinates`)."""
    match staged.source, pipeline.source:
        case Phases(), _:
            raise ValueError("nested phases have no single corpus share")
        case Mixture() as mix, Mixture() as written:
            counts = Proportions.of(_weights(mix), mix.seed).counts(count)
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
