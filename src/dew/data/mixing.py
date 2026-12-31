"""Accepted-row accounting and mixtures measured in valid target tokens."""

from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
import logging
import math
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from typing import Protocol, TypeGuard, runtime_checkable

import grain.experimental as gx
import grain.python as pygrain
import numpy as np

from dew._records import JSON, boolean, integer, integers, json_value, listed, record, text
from dew.batch import Batch
from dew.data.dataset import LONG_RUN, logged_run
from dew.data.pipeline import (
    CONSUMED,
    DRAWN,
    REFUSED,
    Combined,
    Drawn,
    Mixture,
    Owed,
    Record,
    Rejected,
    accounts,
    drawn_of,
    member_of,
    members_of,
)
from dew.data.shared import SharedMapping
from dew.data.sources.base import asked
from dew.data.storage import without_mirrors

_log = logging.getLogger(__name__)


COUNT = {"count": "number"}
"""A `CorpusCounts` counter that counts (`counters`): a number a position keeps as it is."""

KINDS = {"count": "kinds"}
"""A `CorpusCounts` counter by kind (`counters`): a `Counter` a position keeps as a record of its kinds."""


@dataclasses.dataclass
class CorpusCounts:
    """What one corpus's read counted, under its identity (`name`, which plans and saved positions
    key it by) and the short name its metrics go by (`label`). `accepted` counts the rows it
    delivered and `truncated` those of them cut short, its source examples where an objective makes
    several rows of each (`FlatMap.examples`): in a run bounded in examples, those whose last rows it
    delivered, as each row says (`examples`), an example a step refused or made no row of counted as
    refused; in any other, those it read before the objective's step made rows of them; `cut_examples`,
    `cut_rows` and
    `cut_removed` count, by what each cut (a decision row's instructions, options, state, or a context it
    did not read), the delivered rows a cut shortened, the rows it shortened of them, and the tokens it
    removed (characters, for a kind that names them: `state_characters`), as the delivered rows report
    them (`delivered`); a rejection counts what the step that
    drops it reads, a record or a piece or window a step made of one, a member a delivered row left out
    among them. `declined` counts, by the reason its layout refuses it, the delivered rows whose
    augmentation a training read declines where it draws it (a decision row's "none of the above",
    `_dew_declined`), each then read as it was admitted. `attempted` counts what its last
    filter read, for its own warning; it describes no one unit of the corpus, so no metric shows it.
    A counter past an objective's step that makes rows of the source examples it counted before
    (`rows` false) counts the rows it delivers, cut short and cut, and what it rejects of them, but no
    example: a corpus none of whose counters counts its examples shows no `data/rows`. `delivered_rows`
    counts the rows it delivered, which the share of them cut short is of: `accepted`'s count where each
    row is one, not where a row stands for the examples it completes (`examples`) or for none. A
    mixture's members count their records as the mix draws them; one a run bounds in examples counts each
    member's where their rows are delivered, and what a step after the mix refuses of a member's rows
    under that member (`MEMBER`, `MEMBERS`): a step of Grain's own after the mix, which no row's member
    goes through, refuses under the mixture's name."""

    name: str
    label: str
    rows: bool = True
    examples: bool = False
    """Whether the rows it counts delivered stand for the corpus's source examples their last rows
    complete, as each says (`CONSUMED`, less those it carries for examples a step refused or made no row
    of, `REFUSED`): a run bounded in examples counts them so where its rows are delivered, in the reading
    process (`dew.data.lowering._Build.records`)."""
    attempted: int = dataclasses.field(default=0, metadata=COUNT)
    accepted: int = dataclasses.field(default=0, metadata=COUNT)
    truncated: int = dataclasses.field(default=0, metadata=COUNT)
    delivered_rows: int = dataclasses.field(default=0, metadata=COUNT)
    chunks: int = dataclasses.field(default=0, metadata=COUNT)
    chunk_records: int = dataclasses.field(default=0, metadata=COUNT)
    rejected: Counter[str] = dataclasses.field(default_factory=Counter, metadata=KINDS)
    cut_examples: Counter[str] = dataclasses.field(default_factory=Counter, metadata=KINDS)
    cut_rows: Counter[str] = dataclasses.field(default_factory=Counter, metadata=KINDS)
    cut_removed: Counter[str] = dataclasses.field(default_factory=Counter, metadata=KINDS)
    left_out: Counter[str] = dataclasses.field(default_factory=Counter, metadata=KINDS)
    """The members delivered rows left out, by reason (`_dew_rejected`), counted apart from the records
    the corpus rejected whole, so a recount of the delivered rows (`counted_anew`) starts them over."""
    rejected_cut: Counter[str] = dataclasses.field(default_factory=Counter, metadata=KINDS)
    """The tokens the cuts of the records the corpus rejected whole removed, by what each cut
    (`Rejected.cut`), counted with their rejections."""
    left_out_cut: Counter[str] = dataclasses.field(default_factory=Counter, metadata=KINDS)
    """The tokens the cuts of the members delivered rows left out removed, by what each cut
    (`_dew_left_out_cut`), counted with them."""
    declined: Counter[str] = dataclasses.field(default_factory=Counter, metadata=KINDS)
    tokens: int = dataclasses.field(default=0, metadata=COUNT)
    """The valid target tokens of the rows its reader weighed as it accepted them, under its member where a
    mixture's rows are (row 4119): what a mixture measured in tokens (`mix(..., by="tokens")`) drew of each
    member, the shares it balances, or a layout's windows that hold a target. A step after the weighing
    that refuses a weighed row counts it under `data/rejected`, its tokens staying weighed."""

    def delivered(self, element: Batch | bytes, examples: int | None = None,
                  tokens: int | None = None) -> None:
        """Count one row the corpus delivered: accepted, cut short where it says it was
        (`_dew_truncated`), each cut it reports (`_dew_cut`: by what it cut, the rows it shortened and
        the tokens it removed), the members it left out by reason (`_dew_rejected`) and the tokens their
        cuts removed (`_dew_left_out_cut`), and the augmentation a read declines for it, by reason
        (`_dew_declined`). A mixture's counter counts the `examples` of this corpus the row completes
        (`MEMBERS`), and a counter that weighs rows its valid target `tokens`."""
        self.delivered_rows += 1
        self.tokens += tokens or 0
        is_record = isinstance(element, Mapping)
        if examples is not None:
            self.accepted += examples
        elif is_record and self.examples:
            consumed, refused = accounts(element)
            self.accepted += consumed - refused
        else:
            self.accepted += int(self.rows)
        if not is_record:
            return
        self.truncated += int(bool(element.get("_dew_truncated", False)))
        for kind, (rows, removed) in element.get("_dew_cut", {}).items():
            self.cut_examples[kind] += 1
            self.cut_rows[kind] += int(rows)
            self.cut_removed[kind] += int(removed)
        for reason, count in element.get("_dew_rejected", {}).items():
            self.left_out[reason] += int(count)
        if cuts := element.get("_dew_left_out_cut"):
            self.left_out_cut.update(cuts)
        for reason, count in element.get("_dew_declined", {}).items():
            self.declined[reason] += int(count)

    def dropped(self, rejected: Rejected) -> None:
        """Count one record the corpus rejected whole, under its reason, with the tokens its cuts
        removed (`Rejected.cut`)."""
        self.rejected[rejected.reason] += 1
        self.rejected_cut.update(rejected.cut)

    def counted_anew(self) -> None:
        """Start over the counts of delivered rows, for a read that counts them again whole (a memory
        read's rows, read once more as it holds them)."""
        self.accepted, self.truncated, self.delivered_rows, self.tokens = 0, 0, 0, 0
        for counted in (self.cut_examples, self.cut_rows, self.cut_removed, self.left_out, self.left_out_cut,
                        self.declined):
            counted.clear()

    @property
    def refused(self) -> Counter[str]:
        """What the corpus left out, by reason: the records it rejected whole and the members its
        delivered rows left out (`left_out`)."""
        return self.rejected + self.left_out

    @property
    def refused_cut(self) -> Counter[str]:
        """The tokens the cuts of what the corpus left out removed, by what each cut: of the records it
        rejected whole and of the members its delivered rows left out."""
        return self.rejected_cut + self.left_out_cut

    def metrics(self, label: str) -> dict[str, float]:
        """The metrics a run logs of this corpus under `label`, each exact in one unit: the rows it
        delivered, its rejections and the augmentation it declined by reason as integers, the share
        of those rows cut short and the chunks per chunked record."""
        examples = {f"data/rows/{label}": self.accepted} if self.rows else {}
        tokens = {f"data/weighed_tokens/{label}": self.tokens} if self.tokens else {}
        return {
            **examples,
            **tokens,
            f"data/truncated/{label}": self.truncated / max(1, self.delivered_rows),
            f"data/chunks_per_record/{label}": self.chunks / max(1, self.chunk_records),
            **{f"data/rejected/{label}/{reason}": count for reason, count in self.refused.items()},
            **{f"data/cut_examples/{label}/{kind}": count for kind, count in self.cut_examples.items()},
            **{f"data/cut/{label}/{kind}": count for kind, count in self.cut_rows.items()},
            **{f"data/cut_removed/{label}/{kind}": count for kind, count in self.cut_removed.items()},
            **{f"data/cut_refused/{label}/{kind}": count for kind, count in self.refused_cut.items()},
            **{f"data/declined/{label}/{reason}": count for reason, count in self.declined.items()},
        }

    def state(self) -> Mapping[str, object]:
        """Its counters (`counters`) as a saved position keeps them."""
        return {**{name: getattr(self, name) for name in NUMBERS},
                **{name: dict.copy(getattr(self, name)) for name in BY_KIND}}

    def restore(self, state: Mapping[str, object]) -> None:
        """Its counters read back from a saved position (`state`), each by its codec."""
        for name in NUMBERS:
            setattr(self, name, integer(state[name], name))
        for name in BY_KIND:
            values = record(state[name], name)
            setattr(self, name, Counter({kind: integer(value, kind) for kind, value in values.items()}))

    def add(self, counts: CorpusCounts) -> None:
        """Add `counts`, another iterator's of the records it read, to its counters."""
        for name in NUMBERS:
            setattr(self, name, getattr(self, name) + getattr(counts, name))
        for name in BY_KIND:
            getattr(self, name).update(getattr(counts, name))

    def followed(self, reader: CorpusCounts) -> CorpusCounts:
        """These counts of the prefix a memory read ran, followed by `reader`'s of the stages it
        read after them: the reader delivered the rows and counted those cut short, and its examples
        where it counts them (`rows`), else the prefix did, and the two dropped and chunked apart; the
        tokens are the first weighing's, whichever weighed."""
        examples = {} if reader.rows else {
            "rows": self.rows, "examples": self.examples, "accepted": self.accepted}
        return dataclasses.replace(
            reader, **examples, attempted=max(self.attempted, reader.attempted),
            chunks=self.chunks + reader.chunks, chunk_records=self.chunk_records + reader.chunk_records,
            rejected=self.rejected + reader.rejected, rejected_cut=self.rejected_cut + reader.rejected_cut,
            tokens=max(self.tokens, reader.tokens))

    def expanded(self, outputs: Sequence[Record]) -> None:
        """Count one chunked document and its fan-out before later stages can reject chunks."""
        self.chunk_records += 1
        self.chunks += sum(value is not None and not isinstance(value, Rejected) for value in outputs)


_REJECTED_MANY = "corpus %s rejected more than %.1f%% of attempted records (%s)"
"""What a read says of a corpus that rejected more of its records than `Loading.warn_over`."""


def warn_rejections(counts: Mapping[str, CorpusCounts], warn_over: float) -> None:
    """Warn, once each, of the corpora of a memory read's preparation (`dew.data.materialize`) that rejected
    more than `warn_over` of the records they attempted (`Loading.warn_over`), as a streamed read's counter
    warns as it reads (`_KeepAccepted`; row 9057: a memory read warned of none)."""
    for counted in counts.values():
        rejected = sum(counted.rejected.values())
        if counted.attempted and rejected / counted.attempted > warn_over:
            reason = counted.rejected.most_common(1)[0][0]
            _log.warning(_REJECTED_MANY, counted.label, warn_over * 100, reason)

@dataclasses.dataclass(frozen=True)
class Streak:
    """A run of rejections of the records an endless repeat reads in order
    (`dew.data.passes.barren_bound`): two whole passes of `rows` each, and `slack` more where loading
    workers read them in another order (`after`). Where no step before the repeat may keep another record
    on a later pass (`varying` empty) such a run is certain to go on, and is refused; otherwise it is said
    at every pass's worth past it, naming those steps."""

    rows: int
    varying: tuple[str, ...] = ()
    slack: int = 0

    def reordered(self, workers: int, batch: int) -> Streak:
        """Two extra rounds cover the groups buffered out of order across loading workers."""
        return dataclasses.replace(self, slack=self.slack + 2 * workers * batch)

    @property
    def after(self) -> int:
        return 2 * self.rows + self.slack


class _KeepAccepted:
    def __init__(self, counts: CorpusCounts, tokens: Callable[[Batch], int] | None,
                 streak: Streak | None = None, members: Mapping[str, CorpusCounts] | None = None,
                 credits: bool = False, warn_over: float = 0.01):
        self.counts, self.tokens, self.streak, self.warn_over = counts, tokens, streak, warn_over
        self.members, self.credits = dict(members or {}), credits
        """A mixture's members' counts, under which it counts what it rejects of each member's rows
        (`Rejected.member`, `MEMBER`), and, where it `credits` them (its last counter), the examples each
        member's rows complete as it delivers them (`MEMBERS`)."""
        self.consecutive = 0
        self.warned = False
        self.owed = Owed()
        """The source examples the rows it rejected since the last it kept were the last of (`CONSUMED`),
        which that next row carries on (`_AcceptedIterator`)."""
        self.rejections = 0
        """How many records it rejected, its own and its members', counted as it rejects them."""
        self._states: SharedMapping[Mapping[str, object]] | None = None
        self._touched: dict[str, None] = dict.fromkeys(self.members)
        """The members whose counts moved since `_states` was made, which alone a capture makes again: first
        every one, in the order the mix declares them, which each capture keeps."""

    def _of(self, member: str | None) -> CorpusCounts:
        """The counts a row of `member` (`MEMBER`) is counted under: its member's, else the counter's own."""
        if member is None or not self.members:
            return self.counts
        self._touched[member] = None
        return self.members[member]

    def _refusing(self, member: str | None, members: Mapping[str, int]) -> list[CorpusCounts]:
        """The counts a refused row is counted under: its member's (`MEMBER`), or, a row of several members'
        examples (`MEMBERS`), each of theirs (row 5716), else the counter's own."""
        if member is not None or not members or not self.members:
            return [self._of(member)]
        return [self._of(key) for key in sorted(members)]

    def member_states(self) -> SharedMapping[Mapping[str, object]]:
        """Each member's counts as they stand, by member key (`MEMBERS`): the states captured before, the
        members' that moved since made again, the rest shared with them (`SharedMapping`), so a capture before
        each record costs it the members it counted, not every member (row 4079)."""
        touched = {key: {"corpus": self.members[key].name, "label": self.members[key].label,
                         "counts": self.members[key].state()} for key in self._touched}
        self._states = SharedMapping.of(touched) if self._states is None else self._states.replaced(touched)
        self._touched.clear()
        return self._states

    def restored(self, rejections: int | None) -> None:
        """Every member's counts and the rejections as a restore left them: each member's state made again
        at its next capture, the rejected rows as the position saved them, or, of a position that holds
        none, counted afresh, one a refusal, as each was before a row of several members' was refused under
        each (row 5716)."""
        self._touched = dict.fromkeys(self.members)
        self.rejections = rejections if rejections is not None else sum(
            sum(counts.rejected.values()) for counts in (self.counts, *self.members.values()))

    def __call__(self, element: Batch | Rejected) -> TypeGuard[Batch]:
        self.counts.attempted += 1
        if isinstance(element, Rejected):
            reason = element.reason
            self.owed.owe(element.consumed, element.drawn)
            self.rejections += 1
            for counts in self._refusing(element.member, element.members):
                counts.dropped(element)
        else:
            count = None if self.tokens is None else self.tokens(element)
            if count is not None and count < 0:
                raise ValueError(f"corpus {self.counts.name} has a negative valid-target count: {count}")
            if count != 0:
                self._delivered(element, count)
                self.consecutive = 0
                return True
            reason = "zero_targets"
            self.owed.owe(accounts(element)[0], drawn_of(element))
            self.rejections += 1
            for counts in self._refusing(member_of(element), members_of(element)):
                counts.rejected[reason] += 1
        self.consecutive += 1
        if not self.warned and self.rejections / self.counts.attempted > self.warn_over:
            _log.warning(_REJECTED_MANY, self.counts.label, self.warn_over * 100, reason)
            self.warned = True
        if self.streak is not None and self.consecutive >= self.streak.after and self.streak.varying:
            if (self.consecutive - self.streak.after) % self.streak.rows == 0:
                # Every pass's worth past two, loudly: a read that is not moving says why it reads on.
                _log.warning("corpus %s rejected its last %d records, %d passes of what it reads; it reads "
                             "on, as %s may keep a record on a later pass", self.counts.label,
                             self.consecutive, self.consecutive // self.streak.rows,
                             ", ".join(self.streak.varying))
        elif self.streak is not None and self.consecutive >= self.streak.after:
            reasons = ", ".join(f"{name} {count}" for name, count in self._rejected().most_common(3))
            raise ValueError(
                f"corpus {self.counts.label} rejected its last {self.consecutive} records, every record of "
                f"two whole passes of what it reads ({reasons}), and its steps reject the same records each "
                "pass, so the read would read nothing forever. A read per share filters each share's own "
                "records: read it with fewer shares, or elastically (`.elastic()`), every reader filtering "
                "every record")
        if logged_run(self.consecutive, LONG_RUN):
            rejected = self._rejected()
            reasons = ", ".join(f"{name} {count}" for name, count in rejected.most_common(3))
            # What it kept, which a counter past an objective's expansion reads but counts as no rows.
            kept = self.counts.attempted - sum(rejected.values())
            _log.warning("corpus %s rejected its last %d records and has kept %d; the read goes on until "
                         "one is kept (most rejected: %s)", self.counts.label, self.consecutive, kept,
                         reasons)
        return False


    def _rejected(self) -> Counter:
        """What it rejected by reason, its own and its members' (a mixture's counter past the mix): merged
        only where a raise or a log names the reasons, never a row at a time (row 3531)."""
        return sum((counts.rejected for counts in self.members.values()), self.counts.rejected.copy())

    def _delivered(self, element: Batch, tokens: int | None) -> None:
        """Count a row delivered, of `tokens` valid targets where the counter weighs them: under its member
        where a mixture's last counter credits its members, each member the examples its rows complete
        (`MEMBERS`), the row's own counts its member's."""
        if not self.credits:
            self.counts.delivered(element, tokens=tokens)
            return
        own = member_of(element)
        completed = members_of(element)
        owner = self._of(own)
        for member, examples in completed.items():
            if member != own:
                self._touched[member] = None
                self.members[member].accepted += examples
        owner.delivered(element, 0 if own is None else completed.get(own, 0), tokens)


COUNTER = "dew.corpus_counts"
"""A corpus counter's key in its Grain position."""
PASS = "dew.pass"
"""The pass of indexed rows a stream reads in its position (`dew.data.passes.IndexedStream`): from 0, which a
position before it was named holds."""
ENDLESS = "dew.endless"
"""In place of its pass (`PASS`), where a stream's indexed rows never end, as Grain's repeat states them
(`sys.maxsize` rows): they have no later pass, a repeat of them being the read itself
(`dew.data.lowering._repeated`), so a lazy reader opens a part that reads them, read each pass as its own,
where the part last stood, whole (`frontier`, `RESUMED`, `opened`), and a cut of them restarts its count over
them read on (`CUT`). A later pass of them, `sys.maxsize` places on, read the first pass's draws again behind
a row or two of another (row 21235's review: a cut mix repeated read its members' first passes again)."""
RESUMED = "dew.resumed"
"""In a lazy reader's frontier (`READ`, `frontier`), a part reading rows that never end of its own
(`ENDLESS`): opened again where it last stood, whole, its buffers and its counts with it (`opened`), from the
position its lazy reader holds of it closed (a mix member's, `_MixRead`; a sequence's, `STOOD`)."""
CUT = "dew.cut"
"""In a stream's cut's position (`dew.data.passes.Cut`, beside Grain's limit's), that it cuts its rows to a
count, and in a projection of one over rows that never end (`reached`): its count restarts each pass while
what it cuts reads on where it stood, held open (`rewound`) or reopened (`opened`), so a part it bounds is
no part that never ends (the review of row 21235's fix: a member cutting endless rows, reopened whole, began
its next pass at the count the last left)."""
STOOD = "dew.stood"
"""In a sequential read's position (`dew.data.shards._SequentialIterator`), the whole position of each part
whose frontier opens it where it stood (`RESUMED`, `CUT`), by its place, as it stood when it ended or a
repeat's rewind closed it: kept apart from its frontier, so a position holds it once."""
READ = "dew.read"
"""In the position of a reader that opens its parts as it reads them, a lazy reader (a mix's member,
`_MixRead`; a sequential read's places, `dew.data.shards._SequentialIterator`), the passes of indexed rows
each part reached when it was last read (`reached`): one for a mix's member, one a place for a sequential
read, its open part's as it stands among them. Where a repeat reads each pass as its own, its rewind marks
the lazy reader so (`ADVANCING`), and each part it opens from then on reads past them (`opened`)."""
ADVANCING = "dew.advancing"
"""Whether a lazy reader's parts open past the passes they last reached (`READ`), as a repeat's rewind that
reads each pass as its own marks it (`rewound`)."""
COUNTS_DRAWS = "dew.drawn"
"""In a stream's draws' position (`dew.data.passes.Drawn`, beside Grain's random map's), that it counts the
rows it drew for (`DRAWS`) on past a pass, as a read of indexed rows and the read's own repeat count them:
a repeat that reads each pass as its own rewinds every other part of it and goes on counting (`rewound`), and
a lazy reader keeps the count of each part it reads (`reached`) and opens the part afresh past it
(`_placed`), so each pass draws anew (`dew.data.plan.STREAM_DRAWS`; row 21652: every pass of a written
repeat drew the first pass's draws again)."""
COUNTS_NATIVE_DRAWS = "dew.drawn.native"
"""In the position of a stream a program's Grain step makes (`dew.data.passes.drawn_native`), that each of
Grain's random maps among its datasets, however deep down to its input (`DRAWN_INPUT`), counts the rows it
drew for on past a pass (`_draws`), as `COUNTS_DRAWS` has Dew's own random step's count
(`dew.data.plan.NATIVE_DRAWS`; row 21676)."""
DRAWN_INPUT = "dew.drawn.input"
"""In the position of the stream a program's Grain step reads (its input), where the datasets the step makes
end: the counts its draws carry stop there (`_draws`; the review of row 21676's fix: they claimed the counts
of the datasets before it, an earlier main's position carrying a count it had replayed)."""
_ENDS = (DRAWN_INPUT, COUNTS_DRAWS)
"""The marks a program's Grain step's datasets end at, its input's and a stream marked for draws of Dew's own
random step (`_draws`)."""
STREAM_AT = "stream"
"""An elastic order's position of the stream it reads (`dew.data.elastic_order._StreamOrder`): None at the
stream's start, before its first group."""
DRAWN_STREAM = "dew.drawn.stream"
"""An elastic order's mark in its position, where its read carries a pass's draws to its stream opened at its
start (`DRAWN_START`, `dew.data.plan.NATIVE_DRAWS`): Dew's own, which no program's position holds, so a rewind
carries them there alone (the review of row 21676's fix: a program's iterator whose position named its rows
`stream` was handed the carry)."""
INPUT_DRAWS = "dew.drawn.pending"
"""In the position a repeat's rewind hands a program's Grain step's stream (`COUNTS_NATIVE_DRAWS`) whose own
position holds the step's input unopened at its start (a program's lazy iterator: None before it opens), the
counts the input's draws marks held at the pass's end (`_draws`), which the input, opened afresh, draws on
from (`dew.data.passes.Drawn`; row 21691: every pass of a Grain step read through a lazy iterator replayed
the first's draws)."""
DRAWS_HIDDEN = "dew.drawn.hidden"
"""In that position, that a count of the step's own, above its input, stood in a part its position holds
unopened, which nothing of Dew's opens again, so the pass replays it, said (`dew.data.passes.DrawnIterator`;
row 21691)."""
DRAWN_START = "dew.drawn.start"
"""In place of an elastic order's stream at its start (`STREAM_AT`), as a repeat's rewind leaves it
(`rewound`), the counts the stream's draws marks carry at the pass's end (`_draws`), which the stream opened
at its start draws on from (`drawn_start`; the review of row 21676's fix: the order opened its stream afresh
each pass, and a program's Grain step's draws replayed)."""
DRAWS = "index_for_rng"
"""Grain's count, in its random map's position over a stream, of the rows it drew for (grain 0.2.18's
`_RandomMapDatasetIterator`), which keys its next draw (`COUNTS_DRAWS`)."""

type Parts = Mapping[str, object] | Sequence[object]
"""A reader's position as Grain states it (`get_state`), or a part of it holding others: the mappings and the
lists and tuples (a named tuple's among them) its passes of indexed rows and its lazy readers' frontiers are
read out of; every other part is the iterator's own, kept as it is."""


def passed(number: int, *, endless: bool) -> dict[str, int]:
    """A stream of indexed rows reading their pass `number`, as its position names it: that pass (`PASS`), or,
    rows that never end (`endless`), none (`ENDLESS`)."""
    return {ENDLESS: True} if endless else {PASS: number}


def reached(state: Parts) -> Parts | None:
    """The passes of indexed rows a position holds (`PASS`), every other part of it left out, the mappings and
    sequences leading to them kept, a read of rows that never end as such (`ENDLESS`), a cut of such rows as
    such (`CUT`), and the rows a stream's draws counted (`COUNTS_DRAWS`); a lazy reader's its parts' frontier
    (`READ`) as it holds it, its open part's among it, forwarded, not copied (a stamped mix reads it at every
    draw); None where it holds none. The one compact projection a lazy reader keeps of what each part read,
    open or ended."""
    if isinstance(state, Mapping) and READ in state:
        return {READ: state[READ]} if state[READ] else None
    if isinstance(state, Mapping) and ENDLESS in state:
        return {ENDLESS: True}
    if isinstance(state, Mapping):
        kept = {key: part if key == PASS else reached(part) if isinstance(part, Mapping | list | tuple)
                else None for key, part in state.items()}
        if CUT in state and isinstance(cut := kept.get("parent"), Mapping | list | tuple) and _endless(cut):
            return {CUT: True}
        held = {key: part for key, part in kept.items() if part is not None}
        if COUNTS_DRAWS in state:  # The draws it counted, which a part opened afresh counts on from.
            held[COUNTS_DRAWS] = state[DRAWS]
        if COUNTS_NATIVE_DRAWS in state:
            held[COUNTS_NATIVE_DRAWS] = _draws(state)
        return held or None
    parts = [reached(part) if isinstance(part, Mapping | list | tuple) else None for part in state]
    return parts if any(part is not None for part in parts) else None


def _draws(state: Parts, *, scoped: bool = False, passes: bool = False) -> Parts | None:
    """The counts of the rows each random map a draws mark in `state`, a position, covers drew for (`DRAWS`),
    however deep, the mappings and sequences leading to them kept, every other part left out; None where it
    holds none. Dew's own random step's mark covers its own count (`COUNTS_DRAWS`); a program's Grain step's,
    each of Grain's random maps among the step's datasets (`COUNTS_NATIVE_DRAWS`, `scoped`), which end at the
    step's input and at a stream Dew's own mark covers (`_ENDS`; the review of row 21676's fix: they claimed
    the counts of the datasets before the step). With `passes`, the pass after the one each conversion of
    indexed rows among the step's datasets read (`PASS`, `dew.data.passes.passing`) too, which a stream
    opened at its start reads on to (row 21695)."""
    if isinstance(state, Mapping):
        scoped = COUNTS_NATIVE_DRAWS in state or (scoped and not any(mark in state for mark in _ENDS))
        held: dict[str, object] = {}
        for key, part in state.items():
            if key == DRAWS and (scoped or COUNTS_DRAWS in state):
                held[key] = part
            elif key == PASS and scoped and passes:
                held[key] = integer(part, "a pass of indexed rows") + 1
            elif isinstance(part, Mapping | list | tuple) and (
                    found := _draws(part, scoped=scoped, passes=passes)) is not None:
                held[key] = found
        return held or None
    parts = [_draws(part, scoped=scoped, passes=passes) if isinstance(part, Mapping | list | tuple) else None
             for part in state]
    return parts if any(part is not None for part in parts) else None


def _unopened(kept: Mapping[str, object], current: Mapping[str, object], found: Mapping[str, object]
              ) -> Mapping[str, object]:
    """For a program's Grain step's stream `current`, rewound to `kept`, whose draws' counts are `found`
    (`_draws`): where a part holding some of them stands unopened in `kept` (`_gaps`), the counts the step's
    input held (`INPUT_DRAWS`), where it lies within that part, and whether a count above the input stood
    there (`DRAWS_HIDDEN`)."""
    gaps = list(_gaps(kept, found, ()))
    if not gaps:
        return {}
    entry = _input_at(current, ())
    held: dict[str, object] = {}
    within = [gap for gap in gaps if entry is not None and entry[0][:len(gap)] == gap]
    if within and entry is not None and (counts := _draws(entry[1], passes=True)) is not None:
        held[INPUT_DRAWS] = _handing(entry[1], counts)
    if any(gap not in within or (entry is not None and _above(_at(found, gap), entry[0][len(gap):]))
           for gap in gaps):
        held[DRAWS_HIDDEN] = True
    return held


def _handing(state: Parts | None, found: Parts) -> Parts:
    """`found`, the counts `state`'s marks carry (`_draws`), with each program's Grain step's stream's
    input's beside its own (`INPUT_DRAWS`), which that stream, opened at its start (an elastic order's
    restart, `drawn_start`), hands its input as the input opens (the review of row 21691's fix: a lazy
    iterator's input under an elastic order opened at its first pass each pass)."""
    if isinstance(state, Mapping) and isinstance(found, Mapping):
        held: dict[str, object] = {
            key: _handing(part, counted) if isinstance(part := state.get(key), Mapping | list | tuple)
            and isinstance(counted, Mapping | list | tuple) else counted for key, counted in found.items()}
        entry = _input_at(state, ()) if COUNTS_NATIVE_DRAWS in state else None
        if entry is not None and (counts := _draws(entry[1], passes=True)) is not None:
            held[INPUT_DRAWS] = _handing(entry[1], counts)
        return held
    if isinstance(state, list | tuple) and not isinstance(found, Mapping) and len(state) == len(found):
        return [_handing(each, counted) if isinstance(each, Mapping | list | tuple)
                and isinstance(counted, Mapping | list | tuple) else counted
                for each, counted in zip(state, found, strict=True)]
    return found


def _gaps(kept: Parts | None, found: Parts, path: tuple[str | int, ...]) -> Iterator[tuple[str | int, ...]]:
    """The places in `kept` that hold no part where `found` holds counts beneath them."""
    if isinstance(found, Mapping):
        for key, part in found.items():
            if isinstance(part, Mapping | list | tuple):
                held = kept.get(key) if isinstance(kept, Mapping) else None
                if isinstance(held, Mapping | list | tuple):
                    yield from _gaps(held, part, (*path, key))
                else:
                    yield (*path, key)
    elif isinstance(kept, list | tuple) and len(found) == len(kept):
        for index, (held, part) in enumerate(zip(kept, found, strict=True)):
            if isinstance(part, Mapping | list | tuple):
                within = held if isinstance(held, Mapping | list | tuple) else None
                yield from _gaps(within, part, (*path, index))


def _input_at(state: Parts, path: tuple[str | int, ...]) -> tuple[tuple[str | int, ...], Parts] | None:
    """The place and position of the first stream beneath `state` marked as a Grain step's input
    (`DRAWN_INPUT`)."""
    if isinstance(state, Mapping) and path and DRAWN_INPUT in state:
        return path, state
    parts = state.items() if isinstance(state, Mapping) else enumerate(state)
    return next((found for key, part in parts if isinstance(part, Mapping | list | tuple)
                 and (found := _input_at(part, (*path, key))) is not None), None)


def _at(state: Parts, path: tuple[str | int, ...]) -> Parts | None:
    """The part of `state` at `path`."""
    held: object = state
    for key in path:
        held = (held.get(key) if isinstance(held, Mapping) and isinstance(key, str) else held[key]
                if isinstance(held, list | tuple) and isinstance(key, int) else None)
    return held if isinstance(held, Mapping | list | tuple) else None


def _above(counts: Parts | None, inner: tuple[str | int, ...]) -> bool:
    """Whether `counts` holds a count outside the part at `inner` (the input's place within them)."""
    if not inner or counts is None:
        return False
    within = _at(counts, inner[:1])
    if isinstance(counts, Mapping):
        return any(key != inner[0] for key in counts) or _above(within, inner[1:])
    return any(part is not None and index != inner[0] for index, part in enumerate(counts)) or _above(
        within, inner[1:])


def drawn_start(position: Mapping[str, object], start: Callable[[], Mapping[str, object]]
                ) -> Mapping[str, object]:
    """`position`, of a stream an elastic order opens; where it stands for the stream at its start with the
    counts its draws marks carried at a pass's end (`DRAWN_START`), the stream's own position at its start
    (`start`) with those counts (`drawn_onto`)."""
    counted = position.get(DRAWN_START)
    return drawn_onto(start(), counted) if isinstance(counted, Mapping) else position


def drawn_onto(state: Mapping[str, object], draws: Mapping[str, object]) -> Mapping[str, object]:
    """`state` with each count `draws` holds (`_draws`) where it holds one, an elastic order's stream at its
    start in place the counts beneath it, which the stream takes as it opens (`DRAWN_START`, as `rewound`
    leaves them; the review of row 21691's fix: a Grain step's input reading its rows through such an order
    opened them at their first pass each pass), every other part as it is."""
    held = {key: _drawn_on(part, found) if isinstance(part, Mapping | list | tuple)
            and isinstance(found := draws.get(key), Mapping | list | tuple) else part
            for key, part in state.items()}
    if DRAWN_STREAM in state and state.get(STREAM_AT) is None and isinstance(
            found := draws.get(STREAM_AT), Mapping):
        held[STREAM_AT] = {DRAWN_START: found}
    return {**held, **{key: draws[key] for key in (DRAWS, PASS, INPUT_DRAWS) if key in draws}}


def _drawn_on(part: Parts, draws: Parts) -> Parts:
    """`drawn_onto` of a part of a position, a mapping or a sequence of them, every other part as it is."""
    if isinstance(part, Mapping):
        return drawn_onto(part, draws) if isinstance(draws, Mapping) else part
    if isinstance(draws, list | tuple) and len(part) == len(draws):
        parts = [_drawn_on(each, found) if isinstance(each, Mapping | list | tuple)
                 and isinstance(found, Mapping | list | tuple) else each
                 for each, found in zip(part, draws, strict=True)]
        return (parts if isinstance(part, list) else part._make(parts) if isinstance(part, _NamedTuple)
                else tuple(parts))
    return part


def _following(passes: Parts) -> Parts:
    """`passes` (`reached`), each pass of indexed rows the one after it; a lazy reader's frontier as it is,
    which the reader moves past itself as it opens each part (`opened`)."""
    if isinstance(passes, Mapping) and (READ in passes or CUT in passes):
        return passes
    if isinstance(passes, Mapping):
        return {key: integer(part, "a pass of indexed rows") + 1 if key == PASS
                else _following(part) if isinstance(part, Mapping | list | tuple) else part
                for key, part in passes.items()}
    return [_following(part) if isinstance(part, Mapping | list | tuple) else part for part in passes]


def _placed(state: Parts, passes: Parts, whole: Parts | None) -> Parts:
    """`state`, a part just opened, at `passes` (`_following`): each pass of indexed rows they name where they
    name it, a lazy reader within it given its frontier to read past (`READ`, `ADVANCING`), a cut of rows
    that never end (`CUT`) at its first count, what it cuts as `whole`, the part's whole position as it last
    stood, holds it, and a stream's draws counted on from those it reached (`COUNTS_DRAWS`)."""
    if isinstance(state, Mapping) and isinstance(passes, Mapping) and READ in passes:
        # A lazy reader within, rewound against where it stood as `whole` holds it: its parts that open
        # where they stood with it (`STOOD`, `_UNOPENED`).
        return (rewound(state, whole, advancing=True) if isinstance(whole, Mapping)
                else {**state, READ: passes[READ], ADVANCING: True})
    if isinstance(state, Mapping) and isinstance(passes, Mapping) and CUT in passes:
        return {**state, "parent": record(whole, "a cut part's position")["parent"]}
    if isinstance(state, Mapping) and isinstance(passes, Mapping):
        placed = {key: passes[key] if key == PASS and key in passes
                  else _placed(part, held, _within(whole, key)) if key in passes
                  and isinstance(part, Mapping | list | tuple)
                  and isinstance(held := passes[key], Mapping | list | tuple) else part
                  for key, part in state.items()}
        placed = {**placed, DRAWS: passes[COUNTS_DRAWS]} if COUNTS_DRAWS in passes else placed
        drawn = passes.get(COUNTS_NATIVE_DRAWS)
        return drawn_onto(placed, drawn) if isinstance(drawn, Mapping) else placed
    if isinstance(state, list | tuple) and isinstance(passes, list | tuple) and len(state) == len(passes):
        parts = [_placed(part, held, _within(whole, index)) if isinstance(part, Mapping | list | tuple)
                 and isinstance(held, Mapping | list | tuple) else part
                 for index, (part, held) in enumerate(zip(state, passes, strict=True))]
        return (parts if isinstance(state, list) else state._make(parts) if isinstance(state, _NamedTuple)
                else tuple(parts))
    return state


def _within(whole: Parts | None, key: str | int) -> Parts | None:
    """The part of a whole position at `key`, where it holds one."""
    part = (whole.get(str(key)) if isinstance(whole, Mapping)
            else whole[key] if isinstance(whole, list | tuple) and isinstance(key, int) else None)
    return part if isinstance(part, Mapping | list | tuple) else None


def _endless(passes: Parts | None) -> bool:
    """Whether a projection (`reached`) holds a read of rows that never end (`ENDLESS`) of its own: a lazy
    reader within it keeps its parts' (`READ`), which are its own, and a cut bounds what it cuts (`CUT`)."""
    if isinstance(passes, Mapping) and (READ in passes or CUT in passes):
        return False
    parts = passes.values() if isinstance(passes, Mapping) else passes or ()
    return (isinstance(passes, Mapping) and ENDLESS in passes) or any(
        _endless(part) for part in parts if isinstance(part, Mapping | list | tuple))


def frontier(state: Parts) -> Parts | None:
    """What a lazy reader keeps of a part it reads (`READ`) as `state`, its position, stands: the passes of
    indexed rows it reached (`reached`), or, a part reading rows that never end of its own (`ENDLESS`), that
    it does (`RESUMED`), which has no later pass (the review of row 21235's fix: a concatenation's repeated
    member, read on whole, held its sequence at it, past the members before it). Compact: the part's whole
    position, which such a part opens at again, the reader holds once, as it closes the part (`stood`)."""
    passes = reached(state)
    return {RESUMED: True} if _endless(passes) else passes


def stood(passes: Parts | None) -> bool:
    """Whether a part with frontier `passes`, or a part of a lazy reader within it, opens again where it last
    stood (`RESUMED`, `CUT`), so its lazy reader keeps its whole position as it closes it, the one a lazy
    reader within rewinds against (`_placed`; the review of row 21235's fix: a nested concatenation, reopened
    past its frontier alone, found no position for its endless member)."""
    if isinstance(passes, Mapping) and (RESUMED in passes or CUT in passes):
        return True
    parts = passes.values() if isinstance(passes, Mapping) else passes or ()
    return any(stood(part) for part in parts if isinstance(part, Mapping | list | tuple))


def opened[Opened: pygrain.DatasetIterator](reader: Opened, read: Parts | None, advancing: bool,
                                            position: Parts | None = None) -> Opened:
    """`reader`, a part a lazy reader opens, past the passes of indexed rows it reached when last `read`
    (`frontier`) where its lazy reader is `advancing`, a lazy reader within it past its own parts', a part
    whose rows never end at `position`, the whole position it last stood at (`RESUMED`), a cut of such rows
    at its first count over them as `position` holds them (`CUT`), and a stream's draws counted on from those
    it reached (`COUNTS_DRAWS`): the one way a part a repeat reopens reads its own next passes, as a part the
    repeat holds open throughout its pass is moved on by the repeat's rewind (`rewound`)."""
    if advancing and read is not None:
        placed = (position if isinstance(read, Mapping) and RESUMED in read
                  else _placed(reader.get_state(), _following(read), position))
        reader.set_state(record(placed, "a reopened part's position"))
    return reader


NUMBERS = tuple(field.name for field in dataclasses.fields(CorpusCounts) if field.metadata == COUNT)
BY_KIND = tuple(field.name for field in dataclasses.fields(CorpusCounts) if field.metadata == KINDS)


class _CountedIterator[Element](pygrain.DatasetIterator[Element]):
    """Checkpoint a corpus counter with its parent, including replay during parent restoration."""

    def __init__(self, parent: pygrain.DatasetIterator, counts: CorpusCounts):
        super().__init__(parent)
        self._read, self._counts = parent, counts

    def __next__(self) -> Element:
        return next(self._read)

    def get_state(self) -> Mapping[str, object]:
        return {"parent": self._read.get_state(), COUNTER: self._counted()}

    def _counted(self) -> Mapping[str, object]:
        # A counter that counts no rows says so (`CorpusCounts.rows`); any other counts them.
        rowless = {} if self._counts.rows else {"rows": False}
        return {"corpus": self._counts.name, "label": self._counts.label, "counts": self._counts.state(),
                **rowless}

    def set_state(self, state: Mapping[str, object]) -> None:
        self._read.set_state(record(state["parent"], "counted parent"))
        self._restore(record(state[COUNTER], "corpus counter"))

    def _restore(self, counted: Mapping[str, object]) -> None:
        self._counts.restore(record(counted["counts"], "corpus counts"))

    def close(self) -> None:
        self._read.close()


class Chunked(pygrain.IterDataset[Record]):
    """A chunk expansion counted at its fan-out, with counters in the iterator position: its documents
    and their chunks, and no row (`CorpusCounts.rows`), which the counters about it count."""

    def __init__(self, parent: pygrain.IterDataset[Record], name: str, label: str,
                 expand: Callable[[CorpusCounts], gx.FlatMapTransform]):
        super().__init__(parent)
        self._records, self._name, self._label, self._expand = parent, name, label, expand

    def __iter__(self) -> pygrain.DatasetIterator[Record]:
        counts = CorpusCounts(self._name, self._label, rows=False)
        return _CountedIterator(iter(gx.FlatMapIterDataset(self._records, self._expand(counts))), counts)


class _AcceptedIterator(_CountedIterator[Batch]):
    _read: pygrain.DatasetIterator[Batch]

    def __init__(self, parent: pygrain.DatasetIterator[Batch], predicate: _KeepAccepted):
        super().__init__(parent, predicate.counts)
        self._predicate = predicate

    def __next__(self) -> Batch:
        # The examples the rows rejected before it were the last of are consumed where this row is.
        return self._predicate.owed.paid(next(self._read))

    def _counted(self) -> Mapping[str, object]:
        # A mixture's counter keeps its members' counts beside its own, by member key (`MEMBERS`).
        return {**super()._counted(), "consecutive": self._predicate.consecutive,
                "warned": self._predicate.warned, "consumed": self._predicate.owed.examples,
                "rejections": self._predicate.rejections,
                **self._predicate.owed.saved_draws(), "members": self._predicate.member_states()}

    def _restore(self, counted: Mapping[str, object]) -> None:
        super()._restore(counted)
        self._predicate.consecutive = integer(counted["consecutive"], "consecutive")
        self._predicate.warned = boolean(counted["warned"], "warned")
        self._predicate.owed = Owed.restored(integer(counted["consumed"], "consumed examples pending"),
                                             json_value(counted.get("drawn"), "draws pending"))
        # A member that joined since starts its counts; one that left takes its counts with it.
        members = record(counted["members"], "a mixture counter's members")
        for key, counts in self._predicate.members.items():
            if key in members:
                counts.restore(record(record(members[key], "member counter")["counts"], "member counts"))
        held = counted.get("rejections")
        self._predicate.restored(None if held is None else integer(held, "rejected rows"))


class Accepted(pygrain.IterDataset[Batch]):
    """Grain's filter, with checkpointed counts. A filter of an endless repeat whose passes it
    rejects alike refuses a run of rejections two whole passes long (`Streak`), as reading nothing
    forever; past a repeat whose steps may keep another record on a later pass it says so at every
    pass's worth of such a run, naming them; any other run of rejections it logs and reads on. One
    past an objective's step that makes rows of source examples counts none of the rows it keeps
    (`rows` false, `CorpusCounts.rows`). A mixture's counter past the mix counts what it rejects of each
    member's rows under that member (`members`, each's name and label), and its last counter, which
    `credits` them, the examples each member's rows complete as it delivers them (`MEMBERS`); each
    member is its key, name and label. It warns of a corpus that rejects more than `warn_over` of its
    records (`Loading.warn_over`)."""

    def __init__(
        self,
        parent: pygrain.IterDataset[Batch | Rejected] | pygrain.IterDataset[Batch],
        name: str,
        label: str,
        *,
        tokens: Callable[[Batch], int] | None = None,
        streak: Streak | None = None,
        rows: bool = True,
        examples: bool = False,
        members: Sequence[tuple[str, str, str]] = (),
        credits: bool = False,
        warn_over: float = 0.01,
    ):
        super().__init__(parent)
        self._records, self._name, self._label = parent, name, label
        self._tokens, self._streak, self._rows, self._examples = tokens, streak, rows, examples
        self._members, self._credits, self._warn_over = tuple(members), credits, warn_over

    def __iter__(self) -> pygrain.DatasetIterator[Batch]:
        counts = CorpusCounts(self._name, self._label, rows=self._rows, examples=self._examples)
        members = {key: CorpusCounts(name, label, examples=True) for key, name, label in self._members}
        predicate = _KeepAccepted(counts, self._tokens, self._streak, members, self._credits, self._warn_over)
        return _AcceptedIterator(iter(self._records.filter(predicate)), predicate)


def token_weights(
    names: Sequence[str], weights: Sequence[float], windows: Sequence[int], targets: Sequence[int]
) -> tuple[float, ...]:
    """Window shares for authoritative per-corpus valid-target counts."""
    adjusted = []
    for name, weight, rows, tokens in zip(names, weights, windows, targets, strict=True):
        if tokens <= 0:
            raise ValueError(
                f"corpus {name} has zero valid target tokens"
                if tokens == 0
                else f"corpus {name} has a negative valid-target count"
            )
        if rows <= 0:
            raise ValueError(f"corpus {name} has no accepted windows")
        adjusted.append(weight * rows / tokens)
    return tuple(adjusted)


class _MixIterator(pygrain.DatasetIterator[Batch]):
    """The member readers and cursor shared by both selection policies. An omitted member opens afresh."""

    def __init__(self, reads: Mapping[str, _MixRead], stamping: Stamping | None):
        super().__init__(tuple(reads.values()))
        self._reads, self._keys = reads, tuple(reads)
        self._stamping = stamping
        self._held: SharedMapping[Mapping[str, object]] | None = None
        # First every member, in the order the mix declares them, which each capture keeps: a position is the
        # same bytes in every process.
        self._moved: dict[str, None] = dict.fromkeys(reads)

    def _draw(self, index: int) -> Batch:
        key = self._keys[index]
        self._moved[key] = None
        return next(self._reads[key])

    def _snapshot(self, **values) -> Mapping[str, object]:
        stamped = {} if self._stamping is None else {STAMPING: self._stamping.state()}
        changed = {key: copy.deepcopy(self._reads[key].get_state()) for key in self._moved}
        self._held = SharedMapping.of(changed) if self._held is None else self._held.replaced(changed)
        self._moved.clear()
        return {"parents": self._held, **values, **stamped}

    def _restore(self, state: Mapping[str, object], parents: Mapping[str, object]) -> None:
        self._moved = dict.fromkeys(self._keys)
        for key, read in self._reads.items():
            read.set_state(record(parents[key], "mixed corpus") if key in parents else {_UNOPENED: None})
        restamped(self._stamping, state)

    def close(self) -> None:
        for read in self._reads.values():
            read.close()


class _DeficitIterator(_MixIterator):
    """Each row from the corpus furthest below its share of the targets delivered, each corpus read
    as it is drawn (`_MixRead`)."""

    def __init__(
        self,
        reads: Mapping[str, _MixRead],
        weights: tuple[int, ...],
        tokens: Callable[[Batch], int],
        stamping: Stamping | None = None,
    ):
        super().__init__(reads, stamping)
        self._weights, self._tokens, self._scale = weights, tokens, sum(weights)
        self._delivered = [0] * len(reads)
        self._total = 0
        # The targets each corpus delivered as a position holds them, the one corpus a row read replaced.
        self._sent: SharedMapping[int] = SharedMapping(self._keys, self._delivered)
    def __next__(self) -> Batch:
        total = self._total
        scale = self._scale
        # The first corpus furthest behind its share, scored in one pass: a key function called for each
        # of a thousand corpora took a tenth of such a mix's read (row 7840).
        deficits = [weight * total - delivered * scale
                    for weight, delivered in zip(self._weights, self._delivered, strict=True)]
        chosen = deficits.index(max(deficits))
        value = self._draw(chosen)
        tokens = self._tokens(value)
        if tokens <= 0:
            raise RuntimeError(
                "token deficit mix received a window without valid targets; filter it before mixing"
            )
        self._total += tokens
        self._delivered[chosen] += tokens
        self._sent = self._sent.replaced({self._keys[chosen]: self._delivered[chosen]})
        return value

    def get_state(self) -> Mapping[str, object]:
        return self._snapshot(delivered=self._sent)

    def set_state(self, state: Mapping[str, object]) -> None:
        """Restore each corpus the state keeps by its key, and start one it keeps none of where its
        weight's share of the targets the others delivered stands, so it joins at its share rather
        than read alone until it catches up. A corpus the state keeps and this mix has not is
        dropped."""
        parents = record(state["parents"], "token deficit corpora")
        delivered = {key: integer(count, "delivered targets")
                     for key, count in record(state["delivered"], "delivered targets").items()}
        if set(delivered) != set(parents):
            raise ValueError("token deficit state keeps positions and deliveries of other corpora")
        if any(count < 0 for count in delivered.values()):
            raise ValueError("token deficit state has negative delivered targets")
        kept = [key in parents for key in self._keys]
        self._restore(state, parents)
        restored = [delivered[key] for key in self._keys if key in parents]
        total, weight = sum(restored), sum(w for w, held in zip(self._weights, kept, strict=True) if held)
        self._delivered = [delivered[key] if held else (w * total // weight if weight else 0)
                           for key, w, held in zip(self._keys, self._weights, kept, strict=True)]
        self._total = sum(self._delivered)
        self._sent = SharedMapping(self._keys, self._delivered)


MIX = "declared-order"
"""The `mix` rule a plan of a weighted mix records (`Proportions`): Grain's whole proportions of its weights,
its members in the order the mix declares them, each window's choices permuted by its seed. A behaviour
change of it is a new value (docs/design/data.md, the rules)."""


@dataclasses.dataclass(frozen=True)
class Proportions:
    """A weighted mix's selection policy, Grain's (`MapDataset.mix`): the weights scaled so the least
    is 100 and truncated to whole proportions, and position k of the mix read from the corpus whose
    count of records a prefix holds grows from k to k + 1. That schedule repeats every window of the
    mix, its proportions' sum of positions, in which each corpus reads its proportion; a `seed`
    permutes the corpus choices within each window by a permutation of its own (`window`), so the
    mix reads its corpora in no fixed order and every window still holds each at its share. A phase
    counts its prefix by it (`counts`) as the mix reads by it (`ProportionalSelection`), so the two
    never disagree."""

    proportions: tuple[int, ...]
    seed: int | None = None

    @classmethod
    def of(cls, weights: Sequence[float], seed: int | None = None) -> Proportions:
        """`weights` as Grain's mixes take them (`_float_to_int_proportions`), with `seed`."""
        from grain._src.python.dataset.transformations.mix import _float_to_int_proportions

        return cls(tuple(_float_to_int_proportions(weights)), seed)

    def window(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """The `index`th window of the mix: the corpus each of its positions reads, and how many of that
        corpus's records the window read before it. Unseeded, every window is Grain's schedule; seeded,
        window `index` is it permuted by `np.random.default_rng([seed, index])`, as a shard order's
        epochs are (`dew.data.ordering`)."""
        return _window(self.proportions, self.seed, index)

    def counts(self, records: int) -> tuple[int, ...]:
        """How many records of each corpus the first `records` positions of the mix read."""
        if self.seed is not None:
            windows, offset = divmod(records, sum(self.proportions))
            read = np.bincount(self.window(windows)[0][:offset], minlength=len(self.proportions))
            return tuple(windows * proportion + int(count)
                         for proportion, count in zip(self.proportions, read, strict=True))
        return tuple(self._split(records))

    def _split[Left: (int, np.ndarray)](self, left: Left) -> Iterator[Left]:
        """The unseeded mix's records of each corpus among its first `left` positions, a corpus at a time
        in its order: of `left`, the corpus takes `left - rest` and leaves `rest = left (remaining -
        proportion) // remaining` to the corpora after it. `left` a count, or an array of counts, each
        split alike."""
        remaining = sum(self.proportions)
        for proportion in self.proportions:
            rest = left * (remaining - proportion) // remaining
            yield left - rest
            left, remaining = rest, remaining - proportion

    def covering(self, sizes: Sequence[int]) -> int:
        """The fewest positions of the mix in which every corpus reads `sizes` of its records, its
        size: the pass in which each repeated corpus has come round once."""
        def covers(positions: int) -> bool:
            return all(count >= size for count, size in zip(self.counts(positions), sizes, strict=True))

        high = 1
        while not covers(high):
            high *= 2
        low = high // 2
        while low < high:
            middle = (low + high) // 2
            low, high = (middle + 1, high) if not covers(middle) else (low, middle)
        return low

    def at(self, position: int) -> tuple[int, int]:
        """The corpus position `position` of the mix reads, the one whose count grows with it, and
        which of that corpus's records: the next it hasn't read."""
        if self.seed is not None:
            windows, offset = divmod(position, sum(self.proportions))
            corpora, before = self.window(windows)
            corpus = int(corpora[offset])
            return corpus, windows * self.proportions[corpus] + int(before[offset])
        before, after = self.counts(position), self.counts(position + 1)
        grown = (corpus for corpus, (was, now) in enumerate(zip(before, after, strict=True)) if now != was)
        corpus = next(grown)
        return corpus, before[corpus]

    def run(self, start: int, positions: int) -> tuple[np.ndarray, np.ndarray] | None:
        """`at` of `positions` positions in a row from `start`, as two arrays, corpus and record:
        `counts`' split taken for every position at once, a corpus at a time, so a run costs what one
        position does in Python and a corpus's arithmetic in its vector. None where a position's
        products would leave 64-bit integers, which `at` reads exactly."""
        remaining = sum(self.proportions)
        if (start + positions + 1) * remaining >= 2**62:
            return None
        if self.seed is not None:
            place = np.arange(start, start + positions, dtype=np.int64)
            windows, offsets = np.divmod(place, remaining)
            corpus, record = np.empty(positions, np.int64), np.empty(positions, np.int64)
            for index in np.unique(windows):
                held = windows == index
                corpora, before = self.window(int(index))
                corpus[held] = corpora[offsets[held]]
                record[held] = (int(index) * np.asarray(self.proportions, np.int64)[corpus[held]]
                                + before[offsets[held]])
            return corpus, record
        corpus = np.full(positions, -1, np.int64)
        record = np.zeros(positions, np.int64)
        for index, taken in enumerate(self._split(np.arange(start, start + positions + 1, dtype=np.int64))):
            # The position's corpus is the first whose count grows from it to the next position.
            grows = (corpus < 0) & (np.diff(taken) > 0)
            corpus[grows], record[grows] = index, taken[:-1][grows]
            if (corpus >= 0).all():
                break
        return corpus, record


@functools.lru_cache(maxsize=8)
def _window(proportions: tuple[int, ...], seed: int | None, index: int) -> tuple[np.ndarray, np.ndarray]:
    """`Proportions.window`: the corpus each position of window `index` reads, and how many of its
    corpus's records the window read before it."""
    size = sum(proportions)
    run = Proportions(proportions).run(0, size)
    if run is None:
        raise ValueError(f"a mix of proportions {proportions} counts past 64-bit integers in one window")
    corpora = run[0] if seed is None else run[0][np.random.default_rng([seed, index]).permutation(size)]
    before = np.empty(size, np.int64)
    for corpus in range(len(proportions)):
        places = np.flatnonzero(corpora == corpus)
        before[places] = np.arange(len(places))
    return corpora, before


class ProportionalSelection(pygrain.DatasetSelectionMap):
    """Grain's weighted mix of corpora of `lengths` records as a selection map
    (`MapDataset.select_from_datasets`), by `Proportions`, its corpus choices permuted within each
    window by `seed` where one is given: as long as the mix reads no record of any corpus twice."""

    RUN = 4096
    """The positions read ahead together once a reader reads one after another (`Proportions.run`)."""

    def __init__(self, lengths: Sequence[int], weights: Sequence[float], seed: int | None = None):
        self._proportions = Proportions.of(weights, seed)
        total = sum(self._proportions.proportions)
        spans = [length / (proportion / total)
                 for length, proportion in zip(lengths, self._proportions.proportions, strict=True)]
        if any(span == 0 for span in spans):
            raise ValueError("every corpus of a mix needs a record")
        self._length = min(sys.maxsize, int(min(spans)))
        if seed is not None:
            # A seeded window may draw a corpus's records sooner than its share: the mix ends before
            # the first position that would read past a corpus, the most positions whose counts every
            # corpus holds (`Proportions.counts`, monotone in its positions).
            low, high = 0, min(sys.maxsize, self._length + total)
            while low < high:
                middle = (low + high + 1) // 2
                held = all(count <= length for count, length
                           in zip(self._proportions.counts(middle), lengths, strict=True))
                low, high = (middle, high) if held else (low, middle - 1)
            self._length = low
        self._run: tuple[int, np.ndarray, np.ndarray] | None = None
        self._last = -2
        self._lock = threading.Lock()

    def __getstate__(self) -> dict:
        """What a worker process the selection is sent to reads: no run and no lock, its own."""
        return {"_proportions": self._proportions, "_length": self._length}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state, _run=None, _last=-2, _lock=threading.Lock())

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> tuple[int, int]:
        """`Proportions.at` of `index`: read from a run of positions where a reader reads them one
        after another, as a loader does, at a corpus's Python cost a run rather than a position; a
        position reached otherwise (a resume, a seek, a shuffled read) is read alone."""
        with self._lock:
            held = self._run
            if held is not None and held[0] <= index < held[0] + len(held[1]):
                start, corpora, records = held
            elif index == self._last + 1 and (run := self._proportions.run(index, self.RUN)) is not None:
                start, (corpora, records) = index, run
                self._run = start, corpora, records
            else:
                self._last = index
                return self._proportions.at(index)
            self._last = index
            return int(corpora[index - start]), int(records[index - start])

    def __repr__(self) -> str:
        return (f"ProportionalSelection(proportions={self._proportions.proportions}, "
                f"seed={self._proportions.seed}, length={self._length})")


@runtime_checkable
class _SlicedInPlace(Protocol):
    """A dataset a loading worker's copy slices itself (Grain's `SupportsInPlaceSlicing`)."""

    def set_slice(self, selection: slice, sequential_slice: bool = False) -> None: ...


def sliced(dataset: pygrain.IterDataset | pygrain.MapDataset, selection: slice,
           sequential_slice: bool) -> None:
    """A loading worker's copy of `dataset` cut to its `selection` in place, as Grain cuts a worker's
    (`prefetch._set_slice_iter_dataset`): by the first dataset on each path from it toward its sources that
    slices itself. A mix that slices itself to name its draws hands its corpora on so (row 12843: it called
    a `set_slice` Grain's datasets do not define)."""
    if isinstance(dataset, _SlicedInPlace):
        dataset.set_slice(selection, sequential_slice)
        return
    if not dataset.parents:
        raise ValueError(f"a loading worker cannot cut {type(dataset).__name__}, a source that slices "
                         "nothing")
    for parent in dataset.parents:
        sliced(parent, selection, sequential_slice)


class _MemberMix(pygrain.IterDataset[Batch]):
    """A worker slices its members together; each iterator opens only the members its schedule draws."""

    def __init__(self, parents: Sequence[pygrain.IterDataset[Batch]], keys: Sequence[str],
                 stamped: frozenset[str]):
        super().__init__(parents)
        self._corpora, self._keys, self._stamped = tuple(parents), tuple(keys), stamped
        self._slice: slice | None = None

    def set_slice(self, selection: slice, sequential_slice: bool = False) -> None:
        self._slice = selection
        for corpus in self._corpora:
            sliced(corpus, selection, sequential_slice)

    def _reads(self) -> tuple[dict[str, _MixRead], Stamping | None]:
        stamping = (Stamping(self._stamped.intersection(self._keys), node_of(self._slice))
                    if self._stamped else None)
        return {key: _MixRead(parent, key, stamping)
                for key, parent in zip(self._keys, self._corpora, strict=True)}, stamping


class TokenDeficit(_MemberMix):
    """Pick the corpus furthest below its token share, with index-order ties."""

    def __init__(self, parents: Sequence[pygrain.IterDataset[Batch]], weights: Sequence[float],
                 keys: Sequence[str], *, tokens: Callable[[Batch], int], names: Sequence[str],
                 labels: Sequence[str], streaks: Sequence[Streak | None],
                 stamped: frozenset[str] = frozenset()):
        inputs = zip(parents, names, labels, streaks, strict=True)
        super().__init__([Accepted(parent, name, label, tokens=tokens, streak=streak)
                          for parent, name, label, streak in inputs], keys, stamped)
        ratios = tuple(Fraction(weight) for weight in weights)
        scale = math.lcm(*(ratio.denominator for ratio in ratios))
        self._weights = tuple(ratio.numerator * (scale // ratio.denominator) for ratio in ratios)
        self._tokens = tokens

    def __iter__(self) -> pygrain.DatasetIterator[Batch]:
        reads, stamping = self._reads()
        return _DeficitIterator(reads, self._weights, self._tokens, stamping)


_UNOPENED = "unopened"
"""The key of a mix's corpus's position where the mix has not opened it (`_MixRead`)."""


class Stamping:
    """A mix read's draws of the members other phases read on (`keys`), each stamped as it is drawn
    (`DRAWN`): the read's `node` (its loading worker's slice, `node_of`), the member's key, its pull's
    number (`pulled` counting each member's pulls) and the member's position after it. A phase that
    continues a member from an earlier one (`dew.data.dataset.StepPhases`) starts it at the position
    after the last pull the run trained before an untrained one, its counter there, and draws past the
    pulls past it the run trained already (`skips`), stamping each it passes on the next row it hands on.
    Saved and restored with the mix's position, so a position the mix restores draws its pulls again under
    their numbers."""

    def __init__(self, keys: Iterable[str], node: str):
        self.keys = frozenset(keys)
        self.node = node
        self.pulled = dict.fromkeys(self.keys, 0)
        self.skips: dict[str, set[int]] = {key: set() for key in self.keys}
        # The skips as a position holds them, made again only where a draw moves past one.
        self._held: dict[str, list[int]] = {key: [] for key in self.keys}

    def read(self, key: str, pull: Callable[[], Batch], position: Callable[[], JSON]) -> Batch:
        """Member `key`'s next draw by `pull`, one consumed source example (`CONSUMED`), stamped where it is
        a member other phases read on (`DRAWN`), with each pull it drew past before it, each beside the
        member's `position` after it: every row of the mix holds the same counting fields."""
        if key not in self.keys:
            return _marked(key, pull(), ())
        skips, passed = self.skips[key], []
        while self.pulled[key] in skips:
            # A pull an earlier phase's step trained: drawn past, never handed on again. The skips a position
            # holds are its own: a new mapping each time one is passed.
            pull()
            passed.append((self.node, key, self.pulled[key], position()))
            skips.discard(self.pulled[key])
            self._held = {**self._held, key: sorted(skips)}
            self.pulled[key] += 1
        row = pull()
        draw = (self.node, key, self.pulled[key], position())
        self.pulled[key] += 1
        return _marked(key, row, (*passed, draw))

    def state(self) -> Mapping[str, object]:
        return {"node": self.node, "pulled": dict(self.pulled), "skips": self._held}

    def restore(self, state: Mapping[str, object]) -> None:
        """The draws as `state` held them (`state`): its node, each member's pulls and skips."""
        self.node = text(state["node"], "a mix's node")
        pulled = record(state["pulled"], "a mix's pulls")
        skips = record(state["skips"], "a mix's skipped pulls")
        self.pulled = {key: integer(pulled.get(key, 0), f"member {key}'s pulls") for key in self.keys}
        self.skips = {key: set(integers(skips.get(key, []), f"member {key}'s skipped pulls"))
                      for key in self.keys}
        self._held = {key: sorted(held) for key, held in self.skips.items()}


def node_of(selection: slice | None) -> str:
    """A mix read's node (`Stamping.node`): the slice of the order its loading worker reads (Grain's
    `set_slice`), the whole order's where it reads in no worker, so every reader of an elastic read, and a
    read restored, names its mix reads alike."""
    if selection is None:
        return "0:1"
    return f"{selection.start or 0}:{selection.step or 1}"


def _marked(key: str, row: object, drawn: Drawn) -> Batch:
    """A mix's draw of member `key` as one consumed source example, its draws `drawn`."""
    if not isinstance(row, Mapping):
        raise TypeError(f"mixture member {key!r} gives {type(row).__name__} records, which carry no draw; "
                        "a member of a mix other phases read on gives records")
    return {**row, CONSUMED: 1, REFUSED: 0, DRAWN: drawn}


STAMPING = "stamping"
"""The key a mix that stamps its draws saves them under in its position (`Stamping.state`)."""


def restamped(stamping: Stamping | None, state: Mapping[str, object]) -> None:
    """`stamping` as the mix position `state` saved it, where it saved any: a mix that stamps nothing, or a
    position saved before it stamped, starts its draws' numbers afresh."""
    if stamping is not None and STAMPING in state:
        stamping.restore(record(state[STAMPING], "a mix's draws"))


@dataclasses.dataclass(frozen=True)
class Left:
    """Where the run left a member of a mix, one mix read's: the member's `position` after the last pull the
    run trained before one it did not, the `low` pull there, and the pulls past it the run trained
    (`past`), which a phase that continues the member draws past (`dew.data.dataset.StepPhases`). A saved
    position holds its record, the registry's (`dew.registry.to_record`)."""

    position: JSON
    low: int
    past: tuple[int, ...]


@dataclasses.dataclass
class _Frontier:
    """Where the run stands on one member of one mix read in a phase (`dew.data.dataset.StepPhases`): from
    `low`, the pull after the last the run trained before one it did not, and the member's position there
    (`at`), the pulls at or past it the run trained (`trained`: those an earlier phase did, or this one did
    out of order behind a packer or a shuffle), and the member's position after each this phase trained
    (`positions`), which moves `low` on as the run trains every pull before one."""

    low: int
    at: JSON
    trained: set[int] = dataclasses.field(default_factory=set)
    positions: dict[int, JSON] = dataclasses.field(default_factory=dict)

    @classmethod
    def started(cls, left: Left) -> _Frontier:
        """The frontier of a member a phase starts at `left` (`mix_reads`)."""
        return cls(left.low, left.position, set(left.past))

    def add(self, pull: int, position: JSON) -> None:
        """A pull the run trained, the member's `position` after it."""
        self.trained.add(pull)
        self.positions[pull] = position
        moved, at = self.low, self.low
        while at in self.trained:
            at += 1
            if at - 1 in self.positions:
                moved = at
        if moved > self.low:
            self.at = self.positions[moved - 1]
            self.low = moved
            self.trained = {held for held in self.trained if held >= moved}
            self.positions = {held: where for held, where in self.positions.items() if held >= moved}

    def left(self) -> Left:
        """Where a phase continuing the member starts it (`Left`)."""
        return Left(self.at, self.low, tuple(sorted(self.trained)))

    def record(self) -> dict[str, JSON]:
        trained: list[JSON] = [*sorted(self.trained)]
        positions: list[JSON] = [[pull, where] for pull, where in sorted(self.positions.items())]
        return {"low": self.low, "at": self.at, "trained": trained, "positions": positions}

    @classmethod
    def of(cls, saved: Mapping[str, JSON]) -> _Frontier:
        positions = listed(saved["positions"], "trained positions", read=json_value, what="a list of pulls")
        held: dict[int, JSON] = {}
        for entry in positions:
            match entry:
                case [int(pull), where]:
                    held[pull] = where
                case _:
                    raise ValueError(f"a trained pull's position is its pull and the position, got {entry!r}")
        return cls(integer(saved["low"], "a frontier's low pull"), json_value(saved["at"], "its position"),
                   set(integers(saved["trained"], "its trained pulls")), held)


def mix_reads(state: JSON, members: Mapping[str, str], carried: Mapping[str, Sequence[Left]]
              ) -> dict[str, dict[str, Left]]:
    """Continue each shared member in every saved copy of its mix, and return its starting frontier.
    Copies under a packer or shuffle replay the same node; node order is the saved reader order."""
    groups: dict[str, list[tuple[dict[str, JSON], dict[str, JSON], dict[str, JSON]]]] = {}
    pending = [state]
    while pending:
        match pending.pop():
            case dict() as mix:
                if STAMPING in mix and "parents" in mix:
                    match mix[STAMPING], mix["parents"]:
                        case ({"node": str(node), "pulled": dict() as pulled, "skips": dict() as skips},
                              dict() as parents):
                            groups.setdefault(node, []).append((parents, pulled, skips))
                        case _:
                            raise ValueError("a stamped mix needs a node, member positions, pulls and skips")
                pending.extend(reversed(mix.values()))
            case list() as children:
                pending.extend(reversed(children))
    continuing = {member: carried[corpus] for member, corpus in members.items() if corpus in carried}
    for member, positions in continuing.items():
        if len(positions) != len(groups):
            raise ValueError(f"this phase reads its shared corpora in {len(groups)} mix reads and the phase "
                             f"that left {members[member]} read it in {len(positions)}: read the phases "
                             "that share a corpus in the same loading workers")
    reads = {}
    for index, (node, copies) in enumerate(groups.items()):
        for parents, pulled, skips in copies:
            if continuing:
                for member, held in continuing.items():
                    where = held[index]
                    parents[member] = uncounted(where.position)
                    pulled[member], skips[member] = where.low, list(where.past)
            if node not in reads:
                reads[node] = {member: Left(json_value(parents[member], "a member's initial frontier"),
                                            integer(pulled[member], "a member's pulls"),
                                            tuple(integers(skips.get(member, []), "skipped pulls")))
                               for member in members}
            if not continuing:
                break
    return reads


def unmirrored(position: Mapping[str, object]) -> JSON:
    """Detach the iterator's opaque position as JSON, then empty only its process-local counters."""
    saved = json_value(position, "a corpus's position")
    pending = [saved]
    while pending:
        match pending.pop():
            case dict() as fields:
                emptied = without_mirrors(fields)
                if emptied is not fields:
                    fields.update(emptied)
                pending.extend(fields.values())
            case list() as children:
                pending.extend(children)
    return saved


def uncounted(position: JSON) -> JSON:
    """`position`, a corpus's, with every counter it keeps (`COUNTER`) at no counts: a corpus a later phase
    reads on from an earlier phase's position counts what that phase reads of it, the earlier's counts
    being the earlier phase's own."""
    match position:
        case list():
            return [uncounted(part) for part in position]
        case dict():
            held: dict[str, JSON] = {key: uncounted(part) for key, part in position.items()}
            match held.get(COUNTER):
                case {"corpus": str(corpus), "label": str(label), "counts": _} as counter:
                    held[COUNTER] = {**counter, "counts": json_value(CorpusCounts(corpus, label).state(),
                                                                     "no counts")}
            return held
    return position


class _MixRead(pygrain.DatasetIterator[Batch]):
    """One lazy member and its cached checkpoint. An unopened member can carry the counters of a rewind."""

    def __init__(self, parent: pygrain.IterDataset[Batch], key: str, stamping: Stamping | None):
        super().__init__()
        self._source, self._key, self._stamping = parent, key, stamping
        self._opened: pygrain.DatasetIterator[Batch] | None = None
        self._cached: Mapping[str, object] | None = None
        self._counted: Mapping[str, object] | None = None
        self._last: Parts | None = None
        """The passes of indexed rows its member reached when last read (`READ`), and whether it opens past
        them (`ADVANCING`), as a repeat's rewind marks it."""
        self._advancing = False

    def _open(self) -> pygrain.DatasetIterator[Batch]:
        if self._opened is None:
            self._opened = iter(self._source)
            counted, self._counted = self._counted, None
            if counted is not None:
                self._opened.set_state(rewound(self._opened.get_state(), counted))
            # A member that opens where it stood reads its whole position the rewind carried here.
            opened(self._opened, self._last, self._advancing, counted)
        return self._opened

    def _read(self) -> Batch:
        self._cached = None
        return next(self._open())

    def __next__(self) -> Batch:
        if self._stamping is None:
            return self._read()
        return self._stamping.read(self._key, self._read, lambda: unmirrored(self.get_state()))

    def get_state(self) -> Mapping[str, object]:
        if self._opened is None:
            return {_UNOPENED: self._counted, READ: self._last, ADVANCING: self._advancing}
        if self._cached is None:
            self._cached = self._opened.get_state()
        return {"parent": self._cached, READ: frontier(self._cached), ADVANCING: self._advancing}

    def set_state(self, state: Mapping[str, object]) -> None:
        read = state.get(READ)
        self._last = None if read is None else record(read, "a member's frontier")
        self._advancing = bool(state.get(ADVANCING, False))
        if _UNOPENED in state:
            held = state[_UNOPENED]
        else:
            parent = record(state["parent"], "mixed corpus")
            if not set(parent) <= {COUNTER}:
                # An opened member's position is whole, none of a reopened part's to place (`opened`).
                if self._opened is None:
                    self._opened = iter(self._source)
                self._opened.set_state(parent)
                self._cached = self._counted = None
                return
            held = parent if parent.get(COUNTER) is not None else None
        self.close()
        self._counted = None if held is None else record(held, "mixed corpus")

    def close(self) -> None:
        if self._opened is not None:
            self._opened.close()
        self._opened, self._cached, self._counted = None, None, None


class KeyedMix(_MemberMix):
    """Grain's weighted mix of corpora, each read as it is drawn (`_MixRead`), and
    each keyed by its member's key (`keys`): its positions saved by key as Grain saves a keyed mix's,
    restoring those it finds, so a member that joins starts at its first row and one that left is
    dropped while the others resume where they were. The corpus each position reads is
    `Proportions(seed=...)`'s (`_ProportionalMix`), its windows' choices permuted where a `seed` is
    given, over the members in the order the mix declares them, the order a phase's prefix counts them in
    (`dew.data.compile._delivered`)."""

    def __init__(self, parents: Sequence[pygrain.IterDataset[Batch]], weights: Sequence[float],
                 keys: Sequence[str], seed: int | None = None, *, stamped: frozenset[str] = frozenset(),
                 end: int | None = None):
        super().__init__(parents, keys, stamped)
        self._proportions, self._end = Proportions.of(weights, seed), end

    def __iter__(self) -> pygrain.DatasetIterator[Batch]:
        reads, stamping = self._reads()
        return _ProportionalMix(reads, self._proportions, stamping, self._end)


class _ProportionalMix(_MixIterator):
    """A keyed mix's reads (`KeyedMix`) in the corpus order its `Proportions` gives each position,
    its position saved as Grain saves its own mix's: each corpus's under its key, the positions read
    and whether a corpus ended the mix, so a restore finds the corpora it holds and starts the rest."""

    def __init__(self, reads: Mapping[str, _MixRead], proportions: Proportions,
                 stamping: Stamping | None = None, end: int | None = None):
        super().__init__(reads, stamping)
        self._proportions, self._end = proportions, end
        self._index, self._stop = 0, False

    def __next__(self) -> Batch:
        # A mix whose members' lengths are known ends where its indexed selection ends; one of a
        # member of unknown length, at its first failed pull.
        if self._stop or (self._end is not None and self._index >= self._end):
            raise StopIteration
        corpus, _ = self._proportions.at(self._index)
        self._index += 1
        try:
            return self._draw(corpus)
        except StopIteration:
            self._stop = True
            raise

    def get_state(self) -> Mapping[str, object]:
        return self._snapshot(index=self._index, stop=self._stop)

    def set_state(self, state: Mapping[str, object]) -> None:
        self._restore(state, record(state["parents"], "seeded mix"))
        self._index = integer(state["index"], "seeded mix index")
        self._stop = boolean(state["stop"], "seeded mix stop")


@runtime_checkable
class _NamedTuple(Protocol):
    """A named tuple, which its documented `_make` rebuilds from its fields' values."""

    _fields: tuple[str, ...]

    def _make(self, iterable: Sequence[object]) -> Sequence[object]: ...


def rewound(start: Mapping[str, object], current: Mapping[str, object], *,
            advancing: bool = False) -> Mapping[str, object]:
    """`start`, the position a repeat rewinds its pass to, with each counter's counts as `current`
    holds them (`COUNTER`: its counts, run of rejections and warning): a pass read again goes on
    counting the corpus, where a restored position replaces its counts. Where the repeat reads each pass
    as its own (`advancing`), the indexed rows under it read the pass after the one `current` holds
    (`PASS`), a stream's draws go on counting the rows they drew for (`COUNTS_DRAWS`), a cut of rows that
    never end restarts its count over them read on (`CUT`), and a lazy reader under it opens each of its
    parts afresh past the passes it last reached (`READ`, `ADVANCING`), which it keeps itself, open or ended,
    a part that never ends where it stood (`RESUMED`, `STOOD`). Every other part of a position is the
    iterator's own and is left as `start` has it. A mix's corpus the pass had not opened
    at its start (`_MixRead`'s `_UNOPENED`) is rewound to that, carrying the position it holds now, open or
    not, whose counters, every one its stages keep, it takes on as it opens again."""
    if advancing and CUT in start and isinstance(cut := current.get("parent"), Mapping) and _endless(
            reached(cut)):
        return {**start, "parent": cut}  # Its count from the pass's start, what it cuts read on.
    if advancing and READ in start:
        # A lazy reader: each part opens afresh past what it read, open or ended, as `current` holds it.
        marked = {READ: current.get(READ), ADVANCING: True}
        if "place" in start:  # A sequential read, at its first place, its open part kept where it stands.
            return {**start, **marked, **_stood_open(current)}
        return {_UNOPENED: current.get("parent", current.get(_UNOPENED)), **marked}
    if _UNOPENED in start:
        return {_UNOPENED: current.get("parent", current.get(_UNOPENED))}
    shared = [key for key in start if key in current]
    parts = _rewound_parts([start[key] for key in shared], [current[key] for key in shared], advancing)
    kept = {**start, **dict(zip(shared, parts, strict=True))}
    if COUNTER in start and COUNTER in current:
        kept[COUNTER] = current[COUNTER]
    if advancing and PASS in start and PASS in current:
        kept[PASS] = integer(current[PASS], "a pass of indexed rows") + 1
    if advancing and COUNTS_DRAWS in start and COUNTS_DRAWS in current:
        kept[DRAWS] = current[DRAWS]
    if (advancing and COUNTS_NATIVE_DRAWS in start and COUNTS_NATIVE_DRAWS in current
            and isinstance(found := _draws(current, passes=True), Mapping)):
        kept = {**drawn_onto(kept, found), **_unopened(kept, current, found)}
    if (advancing and DRAWN_STREAM in start and start.get(STREAM_AT) is None
            and isinstance(stream := current.get(STREAM_AT), Mapping)
            and (found := _draws(stream, passes=True)) is not None):
        found = _handing(stream, found)
        # An elastic order's stream at its start, which opens afresh: its draws' counts carried to it.
        kept[STREAM_AT] = {DRAWN_START: found}
    return kept


def _stood_open(current: Mapping[str, object]) -> Mapping[str, object]:
    """A sequential read's `STOOD`, as a repeat's rewind leaves it: the whole position of each part it holds
    one of, and of its open part where that part's frontier opens it where it stood."""
    held = record(current.get(STOOD) or {}, "a sequential read's parts stood")
    read, rows = record(current.get(READ) or {}, "a sequential read's places read"), current.get("rows")
    place = str(current.get("place"))
    if isinstance(rows, Mapping) and isinstance(passes := read.get(place), Mapping | list | tuple) and stood(
            passes):
        held = {**held, place: rows}
    return {STOOD: held}


def _rewound_parts(start: Sequence[object], current: Sequence[object], advancing: bool) -> Sequence[object]:
    """Each part of a position rewound against its place in `current` (`rewound`): the mappings and
    the lists and tuples of one length are walked, rebuilt as what they were, and anything else
    is the iterator's own and kept."""
    parts: list[object] = []
    for value, now in zip(start, current, strict=True):
        if isinstance(value, Mapping) and isinstance(now, Mapping):
            parts.append(rewound(value, now, advancing=advancing))
        elif isinstance(value, (list, tuple)) and isinstance(now, (list, tuple)) and len(value) == len(now):
            inner = _rewound_parts(value, now, advancing)
            parts.append(list(inner) if isinstance(value, list)
                         else value._make(inner) if isinstance(value, _NamedTuple) else tuple(inner))
        else:
            parts.append(value)
    return parts


def state_counts(state: Mapping[str, object]) -> dict[str, CorpusCounts]:
    """Read per-corpus counters through Grain's nested iterator checkpoints.

    Within one iterator a corpus's counters are its stages': the outermost
    counts the rows it delivered and those of them cut short, and each its
    own rejections. The iterators Grain interleaves, its worker processes or a
    corpus's shards, each read records of their own, so their counts add,
    a shard waiting past the cycle (a future state) included."""

    def visit(branch) -> dict[str, CorpusCounts]:
        counted: dict[str, CorpusCounts] = {}
        rowless: CorpusCounts | None = None
        if isinstance(branch, Mapping):
            node = branch.get(COUNTER)
            if isinstance(node, Mapping):
                corpus = text(node["corpus"], "corpus")
                counts = CorpusCounts(corpus, text(node["label"], "label"),
                                      rows=boolean(node.get("rows", True), "counter rows"))
                counts.restore(record(node["counts"], "corpus counts"))
                if counts.rows:
                    counted[corpus] = counts
                else:
                    rowless = counts
                # A mixture's counter past the mix holds its members' counts beside its own (a chunk
                # counter holds none).
                for member in record(node.get("members", {}), "a mixture counter's members").values():
                    saved = record(member, "member counter")
                    held = CorpusCounts(text(saved["corpus"], "member corpus"),
                                        text(saved["label"], "member label"), examples=True)
                    held.restore(record(saved["counts"], "member counts"))
                    _nested(counted, {held.name: held})
            interleaved = branch.get("iterators_in_use_states")
            if isinstance(interleaved, list):
                # A restored interleave keeps the positions of shards past its cycle as future states.
                future = branch.get("future_states") or {}
                independent: dict[str, CorpusCounts] = {}
                for child in (*interleaved, *(future.values() if isinstance(future, Mapping) else ())):
                    for counts in visit(child).values():
                        _added(independent, counts)
                _nested(counted, independent)
            for name, child in branch.items():
                if name not in ("iterators_in_use_states", "future_states", COUNTER):
                    _nested(counted, visit(child))
        elif isinstance(branch, (tuple, list)):
            for child in branch:
                _nested(counted, visit(child))
        if rowless is not None:
            _past(counted, rowless)
        return counted

    return visit(state)


def data_metrics(counts: Iterable[CorpusCounts]) -> dict[str, float]:
    """The metrics a run logs of its corpora (`CorpusCounts.metrics`), each under its label; corpora
    that share one are numbered in the order of their identities, past every label a corpus has."""
    corpora = sorted(counts, key=lambda counted: counted.name)
    shared = Counter(counted.label for counted in corpora)
    taken = set(shared)
    metrics: dict[str, float] = {}
    for counted in corpora:
        label = counted.label
        if shared[label] > 1:
            label = next(numbered for place in itertools.count(1)
                         if (numbered := f"{label}-{place}") not in taken)
            taken.add(label)
        metrics.update(counted.metrics(label))
    return metrics


def _nested(counted: dict[str, CorpusCounts], inner: Mapping[str, CorpusCounts]) -> None:
    """Fold the counters of a corpus's inner stages into its outer ones', in one iterator: the
    outermost delivered the rows and counted those cut short."""
    for corpus, counts in inner.items():
        if corpus not in counted:
            counted[corpus] = counts
            continue
        combined = counted[corpus]
        combined.attempted = max(combined.attempted, counts.attempted)
        combined.chunks = max(combined.chunks, counts.chunks)
        combined.chunk_records = max(combined.chunk_records, counts.chunk_records)
        # Counters inside one iterator weigh the same rows, a later one those an earlier left: the first
        # weighing is the corpus's.
        combined.tokens = max(combined.tokens, counts.tokens)
        # Members a row left out travel with the row, as its cuts do: the outermost counts them.
        combined.rejected.update(counts.rejected)
        combined.rejected_cut.update(counts.rejected_cut)


def _past(counted: dict[str, CorpusCounts], outer: CorpusCounts) -> None:
    """Fold a counter past an objective's step that makes rows of its corpus's source examples (`rows`
    false) over the counters inside it: they counted the examples, it the rows made of them, which it
    delivered, cut short and cut, and the rejections of both."""
    inner = counted.get(outer.name)
    counted[outer.name] = outer if inner is None else dataclasses.replace(
        outer, rows=inner.rows, examples=inner.examples, accepted=inner.accepted,
        attempted=max(inner.attempted, outer.attempted), chunks=max(inner.chunks, outer.chunks),
        chunk_records=max(inner.chunk_records, outer.chunk_records), rejected=inner.rejected + outer.rejected,
        rejected_cut=inner.rejected_cut + outer.rejected_cut, tokens=max(inner.tokens, outer.tokens))


def _added(counted: dict[str, CorpusCounts], counts: CorpusCounts) -> None:
    """Add a corpus's counts from an iterator that read records of its own."""
    if counts.name not in counted:
        counted[counts.name] = CorpusCounts(counts.name, counts.label, rows=counts.rows)
    counted[counts.name].add(counts)


def mixed_indexed(members: Sequence[pygrain.MapDataset], weights: Sequence[float],
                  seed: int | None) -> pygrain.MapDataset:
    """Draw indexed members with the weights the plan derived for this mix."""
    return pygrain.MapDataset.select_from_datasets(
        members, ProportionalSelection([len(member) for member in members], weights, seed))


def target_draws(mixture: Mixture, *, accepted: bool = False, training: bool = True
                 ) -> tuple[bool, tuple[float, ...]]:
    """A fixed schedule prices each member's target mass per draw. A per-share reader discards
    zero-target rows *before* choosing the next member. If the stated mean includes any such rows, or
    does not say, charge delivered targets instead. An empty validation member ends the mix unpriced."""
    from dew.data.analysis import _name

    keys = ("rows", "valid_targets", "zero_target_windows")
    facts = [asked(child.source, keys) for child in mixture.pipelines
             if not isinstance(child.source, Combined)]
    rows = [integer(fact["rows"], "rows") for fact in facts]
    targets = [integer(fact["valid_targets"], "valid_targets") for fact in facts]
    if not training and (0, 0) in zip(rows, targets, strict=True):
        return True, mixture.weights
    if accepted and min(targets) > 0 and any(fact.get("zero_target_windows") != 0 for fact in facts):
        return False, mixture.weights
    return True, token_weights([_name(child) for child in mixture.pipelines], mixture.weights, rows, targets)
