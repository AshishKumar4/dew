"""A stream a repeat reads pass after pass (`dew.data.lowering._repeated`), each pass going on counting its
corpus and reading the indexed rows under it as its own pass of them (`IndexedStream`), a pass that yields
no row refused where that is certain to repeat."""

from __future__ import annotations

import copy
import logging
import operator
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from typing import NamedTuple

import grain.experimental as gx
import grain.python as pygrain
from grain._src.python.dataset.transformations.prefetch import PrefetchIterDataset

from dew._records import integer
from dew.data.analysis import _drops, _identity, _volatile
from dew.data.handoff import _Barren
from dew.data.mixing import (
    COUNTS_DRAWS,
    COUNTS_NATIVE_DRAWS,
    CUT,
    DRAWN_INPUT,
    DRAWS_HIDDEN,
    INPUT_DRAWS,
    PASS,
    Streak,
    drawn_onto,
    passed,
    rewound,
    sliced,
)
from dew.data.ordering import PassRows
from dew.data.pipeline import (
    Artifact,
    Batched,
    Configured,
    Filter,
    Limit,
    Map,
    MapWithIndex,
    Native,
    Pack,
    Pipeline,
    Prefetch,
    RandomMap,
    Shuffle,
    Slice,
    Stage,
    Windows,
    Workers,
    children,
)

_log = logging.getLogger("dew.data.lowering")


def varies(stage: Stage) -> bool:
    return (isinstance(stage, (RandomMap, Native)) or (isinstance(stage, Configured) and stage.random)
            or _volatile(stage))


class Moves(NamedTuple):
    """What a chain's rows do on a later pass of a stream's repeat over them (`moved`): the steps that make
    other rows each pass (`varying`), the shuffles that order indexed rows by their pass whose order reaches
    past them (`ordering`), which a cut or a grouping past them turns into other rows, and whether a pass of
    them may be empty where another is not (`empties`)."""

    varying: tuple[str, ...] = ()
    ordering: tuple[str, ...] = ()
    empties: bool = False


STORED = Moves()
"""The moves of the rows a chain reads from a store, none: nothing it reads moves past its own steps."""


def moved(stages: Sequence[Stage], *, advancing: bool, reordered: Set[int] = frozenset(),
          joined: Moves = STORED) -> Moves:
    """What `stages`, those a stream's repeat reads each pass through, make on a later pass (`Moves`), one
    walk of them (row 21619: two walks of the same steps, each reading a part of it):
    - the steps that may make another row (`varying`): a step that varies, and where each pass reads its own
      pass of the indexed rows (`advancing`), a shuffle that orders those rows, one lowered over them
      (`reordered`, by its place in `stages`), at a cut or a grouping past it (`grouped`), which keeps or
      groups other rows each pass. A shuffle of the stream (a window of it,
      `dew.data.ordering.WindowShuffle`) draws each pass as it drew the first, so a cut past it keeps the
      same rows;
    - the shuffles whose order reaches past them (`ordering`);
    - whether a pass may be empty where another is not (`empties`): where a step that drops or makes rows
      (`dew.data.analysis._drops`), or a slice, which keeps rows by their number, reads rows that may differ
      from pass to pass, or a grouping that may make none of a group (`grouped_emptying`) reads rows so
      ordered. The steps that drop rows of the same rows drop the same each pass, and a cut to its first
      rows, or a pack, of rows a pass holds keeps some, whatever their order (row 21596).
    The chains `stages` read in place of a store come before them (`joined`, `joined_moves`). A stage that
    keeps no row (`barren`) leaves every pass empty, whatever came before it, and so does every stage past
    it that makes its rows of those it reads, till a native step (`Native`), which may make rows of none
    (row 21617: a member cut to none past its shuffle was read as other rows each pass, and the repeat read
    on for ever past its empty passes; its review: a native step past the cut may make a row each pass)."""
    varying: list[str] = list(joined.varying)
    ordering: list[str] = list(joined.ordering) if advancing else []
    empties = joined.empties
    none = False  # Whether every pass holds no row here, whatever its order.
    for at, stage in enumerate(stages):
        if barren(stage):
            varying, ordering, empties, none = [], [], False, True
            continue
        if none and not isinstance(stage, Native):
            continue
        none = False
        if varies(stage):
            varying.append(_identity(stage).name)
        if _drops(stage) or isinstance(stage, Slice):
            empties = empties or bool(varying) or (bool(ordering) and grouped_emptying(stage))
        if isinstance(stage, (Slice, Limit)) or grouped(stage):
            varying.extend(ordering)
        elif advancing and isinstance(stage, Shuffle) and at in reordered:
            ordering.append(_identity(stage).name)
    return Moves(tuple(dict.fromkeys(varying)), tuple(dict.fromkeys(ordering)), empties)


def barren(stage: Stage) -> bool:
    """Whether `stage` keeps no row of any pass: a cut to none (`take(0)`), a slice whose bounds, counted from
    the rows' start, hold none."""
    if isinstance(stage, Limit):
        return stage.count == 0
    if not isinstance(stage, Slice):
        return False
    start, stop, step = stage.selection.start or 0, stage.selection.stop, stage.selection.step or 1
    return stop is not None and step > 0 and 0 <= stop <= start


def grouped(stage: Stage) -> bool:
    """Whether `stage` makes each of its rows of several it reads in their order: a pack's or windows' first
    fit, a batched step's consecutive records, a native step, whose rows the order it reads its own in
    decides (row 21596's review: a pack past a shuffle made other windows each pass, which a filter past it
    could keep or drop)."""
    return isinstance(stage, (Pack, Windows, Batched, Native))


def grouped_emptying(stage: Stage) -> bool:
    """Whether `stage` groups the rows it reads in their order (`grouped`) and may make none of a group that
    holds some: a batched step that makes its own rows of each group (`Batched.same_rows` false), a native
    step. A pack or windows make rows of whatever they read, the documents a pack drops each one's own (row
    21596's review: a batched expansion past a shuffle could make no row of a pass's groups and some of a
    later one's)."""
    return isinstance(stage, Native) or (isinstance(stage, Batched) and not stage.same_rows)


def joined_moves(pipeline: Pipeline, reordered: Callable[[Pipeline], Set[int]], *, advancing: bool) -> Moves:
    """What the chains `pipeline` mixes, reads in phases or joins make on a later pass of a stream's repeat
    over it (`Moves`): each member's (`moved`, over its own steps and the chains it reads in turn), its
    shuffles at their places in its steps the build lowered over indexed rows (`reordered`,
    `dew.data.lowering._Build.reordering`). Row 21532: a shuffle inside a joined member, read past a cut the
    join's chain wrote, was no step of the chain's, and the repeat refused the read at its empty first pass,
    which a later one fills; its review: a member's filter, no step of the chain, left the repeat certain
    every pass would be as empty as the first."""
    varying: list[str] = []
    ordering: list[str] = []
    empties = False
    for child in children(pipeline):
        member = moved(child.stages, advancing=advancing, reordered=reordered(child),
                       joined=joined_moves(child, reordered, advancing=advancing))
        varying += member.varying
        ordering += member.ordering
        empties = empties or member.empties
    return Moves(tuple(dict.fromkeys(varying)), tuple(dict.fromkeys(ordering)), empties)


def barren_bound(stages: Sequence[Stage], passes: tuple[int, int] | None, ran: int,
                 shares: int) -> Streak | None:
    """Prove a bound only for an endless indexed pass with record-preserving geometry. A shuffle
    changes order, but not membership unless a subsequent cut depends on physical places. A volatile
    step can make a later pass differ: warn on its streak, never reject it as permanently empty."""
    if passes is None:
        return None
    at, rows = passes
    before = stages[:max(at, 0)]  # -1 is an implicit repeat at the root.
    eligible = (Shuffle, Slice, Limit, Map, MapWithIndex, Filter, Prefetch, Workers, Artifact)
    if not rows or not all(isinstance(stage, eligible) for stage in before):
        return None
    # Each window permutes only its own rows. The two ends of a rejection streak may each move
    # by at most window - 1 places; the displacements add across successive shuffles.
    slack = 0
    for stage in stages[at + 1:ran]:
        if isinstance(stage, Shuffle) and stage.window is not None:
            slack += 2 * (stage.window - 1)
        elif not isinstance(stage, (Map, Filter, Prefetch)) or _volatile(stage):
            return None
    shuffled, certain = False, True
    for stage in before:
        if isinstance(stage, Shuffle):
            shuffled = True
        elif varies(stage) or (shuffled and isinstance(stage, (Slice, Limit))):
            certain = False
    varying = () if certain and (not shuffled or shares == 1) else tuple(
        _identity(stage).name for stage in before if varies(stage) or isinstance(stage, Shuffle))
    return Streak(rows, varying, slack)


class IndexedStream(pygrain.IterDataset):
    """Indexed `rows` read in order a pass at a time, the stream every stage that streams them reads
    (`dew.data.lowering._as_iter`): pass p reads the rows' places from p·len(rows) on, as Grain's repeat of
    indexed rows reads its later passes, each place past the rows' end a later epoch's (a shuffle's draw, a
    random step's), on `options`' threads. Its position is Grain's and the pass (`PASS`), which a repeat
    reading each pass as its own moves on (`dew.data.mixing.rewound`), or, rows that never end, none
    (`dew.data.mixing.ENDLESS`), whatever slice of them a loading worker reads."""

    def __init__(self, rows: pygrain.MapDataset, options: pygrain.ReadOptions, *,
                 allow_nones: bool = False):
        super().__init__(rows)
        self._rows, self._options, self._allow_nones = rows, options, allow_nones
        self._endless = len(rows) == sys.maxsize

    def set_slice(self, selection: slice, sequential_slice: bool = False) -> None:
        """A loading worker's copy cut to its `selection`, as Grain cuts its own read of indexed rows
        (`PrefetchIterDataset.set_slice`): its rows sliced, each pass its slice of theirs, or each source cut
        in place where `sequential_slice`."""
        if sequential_slice:
            sliced(self._rows, selection, sequential_slice)
        else:
            self._rows = self._rows.slice(selection)

    def __iter__(self) -> pygrain.DatasetIterator:
        view = PassRows(self._rows)
        read = view.to_iter_dataset(self._options, allow_nones=self._allow_nones)
        return IndexedStreamIterator(read.__iter__(), view, self._endless)


class IndexedStreamIterator(pygrain.DatasetIterator):
    """Grain's read of a pass of indexed rows (`IndexedStream`) and its pass, which a restore sets before
    Grain's position, Grain dropping every row it read ahead as it restores."""

    def __init__(self, parent: pygrain.DatasetIterator, view: PassRows, endless: bool):
        super().__init__(parent)
        self._rows, self._view, self._endless = parent, view, endless

    def __next__(self):
        return next(self._rows)

    def get_state(self):
        return {**self._rows.get_state(), **passed(self._view.number, endless=self._endless)}

    def set_state(self, state) -> None:
        self._view.number = integer(state.get(PASS, 0), "a pass of indexed rows")
        self._rows.set_state(state)


class Cut(gx.LimitIterDataset):
    """A stream cut to its first `count` rows (`Limit`), as Grain's limit cuts it, its position saying so
    beside Grain's (`CUT`): where what it cuts never ends, a repeat reading each pass as its own restarts its
    count and reads what it cuts on (`dew.data.mixing.rewound`, `dew.data.mixing.opened`)."""

    def __iter__(self) -> pygrain.DatasetIterator:
        return CutIterator(super().__iter__())


class CutIterator(pygrain.DatasetIterator):
    """Grain's limit's read (`Cut`) and its position, which names it a cut."""

    def __init__(self, limited: pygrain.DatasetIterator):
        super().__init__(limited)
        self._limited = limited

    def __next__(self):
        return next(self._limited)

    def get_state(self):
        return {**self._limited.get_state(), CUT: True}

    def set_state(self, state) -> None:
        self._limited.set_state(state)


class Carrier:
    """The counts a program's Grain step's stream hands its input (`INPUT_DRAWS`), held by the one read of the
    step's stream that holds the input's own copy (`DrawnIterator`, `owned`), which takes them as it opens on
    whatever thread opens it, none past that read's next row (the review of row 21691's fix: a read's
    context reached no input a thread of the step's own opened)."""

    def __init__(self):
        self.handed: Mapping[str, object] | None = None


class Drawn(pygrain.IterDataset):
    """A stream whose position is marked (`mark`) beside Grain's: Dew's own random step's draws over it
    (`COUNTS_DRAWS`), a program's Grain step's, however deep among its datasets (`COUNTS_NATIVE_DRAWS`), or
    that step's input, where those end (`DRAWN_INPUT`). A repeat that reads each pass as its own goes on
    counting the rows each drew for (`dew.data.mixing.rewound`, `dew.data.mixing.opened`), so each pass draws
    anew, as the read's own repeat draws (`dew.data.plan.STREAM_DRAWS`, `NATIVE_DRAWS`). A Grain step's stream
    whose input opens afresh within it (`input`) reads each pass through datasets of its own read's
    (`owned`), its input's copy taking the counts that read hands it (`carrier`)."""

    def __init__(self, rows: pygrain.IterDataset, mark: str = COUNTS_DRAWS, *,
                 input: Drawn | None = None, name: str = "a program's Grain step",
                 carrier: Carrier | None = None):
        super().__init__(rows)
        self._rows, self.mark, self.input, self.name, self.carrier = rows, mark, input, name, carrier

    def __iter__(self) -> pygrain.DatasetIterator:
        if self.input is None:
            drawn = DrawnIterator(self._rows.__iter__(), self)
            if self.carrier is not None and self.carrier.handed is not None:
                drawn.set_state(drawn_onto(drawn.get_state(), self.carrier.handed))
            return drawn
        carrier = Carrier()
        own = Drawn(self.input._rows, self.input.mark, name=self.input.name, carrier=carrier)
        return DrawnIterator(owned(self._rows, self.input, own).__iter__(), self, carrier)


def drawn_native(rows: pygrain.MapDataset | pygrain.IterDataset,
                 function: Callable[[pygrain.MapDataset | pygrain.IterDataset],
                                    pygrain.MapDataset | pygrain.IterDataset],
                 seed: int, *, ruled: Callable[[str], bool], name: str
                 ) -> pygrain.MapDataset | pygrain.IterDataset:
    """`function`, a program's Grain step, of `rows` seeded `seed`, the stream it makes, whether it reads one
    or makes one of indexed rows (`to_iter_dataset`), marked for every random map's draws among its datasets
    (`COUNTS_NATIVE_DRAWS`) where those count on past a pass (`counts`, which names the rule,
    `dew.data.plan.NATIVE_DRAWS`; row 21676), and a stream it reads marked where its datasets end
    (`DRAWN_INPUT`); indexed rows hold no draws' count to end (the review of row 21676's fix: a step making
    its stream of indexed rows was counted nowhere). Where its passes are each its own (`ruled`, which names
    the rule, `dew.data.plan.NATIVE_PASSES`), its input, opened afresh within it, draws on from the counts a
    rewind hands it (row 21691), and each of Grain's conversions of indexed rows within it reads them a pass
    at a time as Dew's own do (`passing`, row 21695)."""
    given: pygrain.MapDataset | pygrain.IterDataset = rows
    if isinstance(rows, pygrain.IterDataset) and ruled("native_draws"):
        given = Drawn(rows, DRAWN_INPUT)
    made = function(given.seed(seed))
    if isinstance(made, pygrain.IterDataset) and ruled("native_passes"):
        made = passing(made, given)
    if not isinstance(made, pygrain.IterDataset) or not ruled("native_draws"):
        return made
    opened = given if isinstance(given, Drawn) and ruled("native_passes") else None
    return Drawn(made, COUNTS_NATIVE_DRAWS, input=opened, name=name)


def passing(made: pygrain.IterDataset, given: pygrain.MapDataset | pygrain.IterDataset
            ) -> pygrain.IterDataset:
    """`made`, a program's Grain step's stream over `given`, each of Grain's conversions of indexed rows
    within it (`MapDataset.to_iter_dataset`) read a pass at a time as Dew's own are (`IndexedStream`, with the
    conversion's read options), so a random map over those rows draws each pass anew, as Grain's repeat of
    them draws (row 21695: Grain keys such a draw by the row's place, which each pass of its conversion read
    from 0 again), rebuilt as `owned` rebuilds a step's datasets."""
    held = {id(node): IndexedStream(node.parents[0], node._read_options, allow_nones=node._allow_nones)
            for node in _graph(made, given) if isinstance(node, PrefetchIterDataset)
            and len(node.parents) == 1 and isinstance(node.parents[0], pygrain.MapDataset)}
    return _rebuilt(made, given, held) if held else made


def owned(made: pygrain.IterDataset, given: pygrain.MapDataset | pygrain.IterDataset,
          own: pygrain.IterDataset) -> pygrain.IterDataset:
    """`made`, a program's Grain step's stream over `given`, its streams above `given` copied for one read of
    it, with `own` in place of `given` wherever they hold it (`_rebuilt`)."""
    return _rebuilt(made, given, {id(given): own})


def _rebuilt(made: pygrain.IterDataset, given: pygrain.MapDataset | pygrain.IterDataset,
             swaps: Mapping[int, pygrain.IterDataset]) -> pygrain.IterDataset:
    """`made`'s streams above `given` each copied alone (`copy.copy`), holding the copies of those it holds
    (`_swapped`), each of `swaps` in place of the one its key names; indexed rows, everything beneath `given`
    and whatever else a stream holds (a counter, a tokenizer, a lock) shared as they are (the review of row
    21691's fix: each read's deep copy of the step copied what it holds, and a program's own counts of its
    reads counted none)."""
    above = [node for node in _graph(made, given) if isinstance(node, pygrain.IterDataset)
             and id(node) not in swaps]
    copies = {**swaps, **{id(node): copy.copy(node) for node in above}}
    for node in above:
        vars(copies[id(node)]).update((key, _swapped(held, copies)) for key, held in vars(node).items())
    return copies.get(id(made), made)


def _swapped(value, copies: Mapping[int, pygrain.IterDataset]):
    """`value`, held by a stream `_rebuilt` copies, as its copy holds it: the copy of a stream it is, or a
    list, tuple or dict of the copies of those it holds; itself where it holds none."""
    if id(value) in copies:
        return copies[id(value)]
    if type(value) in (list, tuple):
        swapped = [_swapped(held, copies) for held in value]
        return value if all(map(operator.is_, swapped, value)) else type(value)(swapped)
    if type(value) is dict:
        keyed = {key: _swapped(held, copies) for key, held in value.items()}
        return value if all(map(operator.is_, keyed.values(), value.values())) else keyed
    return value


def _graph(made: pygrain.MapDataset | pygrain.IterDataset, given: pygrain.MapDataset | pygrain.IterDataset
           ) -> Iterator[pygrain.MapDataset | pygrain.IterDataset]:
    """Every dataset of `made`'s graph above `given`, through each one's parents."""
    seen: set[int] = set()
    pending = [made]
    while pending:
        node = pending.pop()
        if node is given or id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        pending.extend(node.parents)


class DrawnIterator(pygrain.DatasetIterator):
    """A marked stream's read (`Drawn`) and its position, which names its mark: a program's Grain step's
    stream, rewound with its input unopened, holds the counts that input held in its own `carrier`
    (`INPUT_DRAWS`), which its position names until its next row is read and its input's copy takes as it
    opens, on whatever thread opens it, each restore replacing them; and says a count it holds above the
    input, which the pass replays (`DRAWS_HIDDEN`), once (the review of row 21691's fix: held by the shared
    dataset, a second read of it took them, a restore left them armed, and a thread of the step's own opened
    the input past the read's own context)."""

    def __init__(self, rows: pygrain.DatasetIterator, drawn: Drawn, carrier: Carrier | None = None):
        super().__init__(rows)
        self._rows, self._drawn, self._mark, self._carrier = rows, drawn, drawn.mark, carrier
        self._said = False

    def __next__(self):
        value = next(self._rows)
        if self._carrier is not None:
            # The input, opened afresh for this row or open before it, holds its counts either way.
            self._carrier.handed = None
        return value

    def get_state(self):
        handed = None if self._carrier is None else self._carrier.handed
        return {**self._rows.get_state(), self._mark: True,
                **({} if handed is None else {INPUT_DRAWS: handed})}

    def set_state(self, state) -> None:
        # Its own mark taken off, the stream it wraps given its own position, a mark of a stream beneath it
        # kept for that stream (the review of row 21676's fix: a program's iterator was handed the mark). The
        # counts handed a step's input (`dew.data.mixing.drawn_onto`) are a Grain step's stream's own unless
        # its input's mark stands beside them, its input open within its own position, whose step beneath
        # takes them (row 21741: the input of a lazy step read through another dropped those handed it).
        takes = self._mark == COUNTS_NATIVE_DRAWS and DRAWN_INPUT not in state
        if takes and DRAWS_HIDDEN in state and not self._said:
            self._said = True
            _log.warning("%s holds a random map's draws within a part of its position that opens afresh "
                         "each pass, past any step of Dew's, so each pass draws as the first did",
                         self._drawn.name)
        if self._carrier is not None:
            handed = state.get(INPUT_DRAWS) if takes else None
            self._carrier.handed = handed if isinstance(handed, Mapping) else None
        taken = (self._mark, INPUT_DRAWS, DRAWS_HIDDEN) if takes else (self._mark,)
        self._rows.set_state({key: part for key, part in state.items() if key not in taken})


class Passes(pygrain.IterDataset):
    """A stream a repeat reads pass after pass, each going on counting its corpus and, where the repeat
    reads each pass as its own (`advancing`), reading the next pass of the indexed rows under it
    (`IndexedStream`), as a repeat of those rows reads them; every other step restarts each pass as it
    started the first.
    Endlessly read (`endless`), a pass that yields no row is refused where that is certain to repeat
    (`certain`), and said at each empty pass after the first otherwise, naming the steps that may yield
    another row on a later pass (`varying`)."""

    def __init__(self, parent: pygrain.IterDataset, name: str, *, endless: bool, certain: bool,
                 barren: bool = False, varying: tuple[str, ...] = (), advancing: bool = False):
        super().__init__(parent)
        self._rows, self._name, self._endless, self._certain = parent, name, endless, certain
        self._barren, self._varying, self._advancing = barren, varying, advancing

    def __iter__(self) -> pygrain.DatasetIterator:
        return PassesIterator(self._rows.__iter__(), self._name, self._endless, self._certain, self._barren,
                               self._varying, self._advancing)


class PassesIterator(pygrain.DatasetIterator):
    """Its parent's rows and position. The repeat restarts a pass by restoring, right after one
    ends, the very position it took as the first pass's start (Grain's `_parent_starting_state`,
    the first this iterator gives), the indexed rows under it on their next pass where it `advancing`;
    any other restore, a checkpoint's even once the last pass ended, lands where its position says, with
    the counts and the pass it holds."""

    def __init__(self, parent: pygrain.DatasetIterator, name: str, endless: bool, certain: bool,
                 barren: bool = False, varying: tuple[str, ...] = (), advancing: bool = False):
        super().__init__(parent)
        self._rows, self._name, self._endless, self._certain = parent, name, endless, certain
        self._barren, self._varying, self._advancing = barren, varying, advancing
        self._yielded = self._ended = False
        self._empty = 0
        self._opening: object | None = None

    def __next__(self):
        try:
            value = next(self._rows)
        except StopIteration:
            if not self._yielded and self._barren:
                raise _Barren(self._name) from None
            if not self._yielded and self._endless:
                if self._certain:
                    raise ValueError(f"a pass of {self._name} yields no rows, so repeating it reads "
                                     "nothing forever") from None
                self._empty += 1
                # Every empty pass after the first, loudly: a read that is not moving says why it reads on.
                if self._empty > 1:
                    _log.warning("%s yielded no row in its last %d passes; it reads on, as %s may make "
                                 "a row on a later pass", self._name, self._empty,
                                 ", ".join(self._varying) or "a step before its repeat")
            self._ended = True
            raise
        self._yielded, self._empty = True, 0
        return value

    def get_state(self):
        state = self._rows.get_state()
        if self._opening is None:
            self._opening = state
        return state

    def set_state(self, state) -> None:
        # The repeat rewinding the pass that just ended keeps the corpus's counts.
        rewinding = self._ended and state is self._opening
        self._rows.set_state(rewound(state, self._rows.get_state(), advancing=self._advancing) if rewinding
                             else state)
        self._yielded, self._ended = not rewinding, False
