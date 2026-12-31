"""Immutable record pipelines, lowered to Grain by :func:`compile`."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import io
import itertools
import math
import pickle
import sys
import time
import types
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Concatenate,
    Literal,
    Protocol,
    TypeGuard,
    overload,
    runtime_checkable,
)

import grain.python as pygrain
import numpy as np

from dew._records import ADDED, JSON, integer, json_value, record, text
from dew.batch import DOCUMENTS_FIELD, POSITIONS_FIELD, SEGMENTS_FIELD, Batch
from dew.data.concurrent import PoolKind
from dew.data.dataset import WORKER_BUFFER, Records, closed, phase_ends

if TYPE_CHECKING:
    import jax

    from dew.data.dataset import Loading
    from dew.data.generation import DependencyManifest
    from dew.data.sinks import Writer
    from dew.data.sources.base import Read, Source
    from dew.data.text import NearDuplicates


@dataclasses.dataclass(frozen=True)
class Rejected:
    reason: str
    permanent: bool = True
    consumed: int = 0
    """The source examples a rejected row was the last of (`CONSUMED`), which the next row its corpus keeps
    carries on (`dew.data.mixing.Accepted`)."""
    cut: Mapping[str, int] = dataclasses.field(default_factory=dict)
    """The tokens the cuts of the refused rows removed, by what each cut, which its corpus counts beside
    the refusal (`dew.data.mixing.CorpusCounts.dropped`)."""
    member: str | None = None
    """The mixture member the rejected row was drawn from (`MEMBER`), which its refusal is counted under."""
    members: Mapping[str, int] = dataclasses.field(default_factory=dict)
    """The source examples by mixture member a rejected row holding several members' was the last of
    (`MEMBERS`, a window of several members' documents), each member counting the refusal (row 5716)."""
    drawn: Drawn = ()
    """The draws of a phase's shared corpora the rejected row was the last of (`DRAWN`), carried on with
    `consumed`."""


@dataclasses.dataclass(frozen=True)
class CachedOutputs:
    """What a cache holds for one input, as rows: its outputs, a missing one
    and an empty expansion each rejected, which every read of a cache uses."""

    def flat_map(self, outputs: Sequence[Record]) -> tuple[Record, ...]:
        held = tuple(Rejected("missing") if value is None else value for value in outputs)
        return held if held else (Rejected("empty_expansion"),)


class CachedOne:
    """What a cache of steps that keep or reject each input holds for one, as the uncached steps make
    it: its record, or the marker of its rejection; a missing one rejected (`CachedOutputs`)."""

    def __call__(self, outputs: Record | tuple[Record, ...]) -> Record:
        (value,) = outputs if isinstance(outputs, tuple) else (outputs,)
        return Rejected("missing") if value is None else value


CONSUMED = "_dew_consumed"
"""A row's count of the source examples it is the last row of, set on each source example a run bounded in
examples reads (`MarkConsumed`) and carried through every step to the batch: each example's count goes to the
last row a step makes of it, the next row kept where a step rejects or makes none of it (`Owed`), and a packed
window's is its rows' sum. A batch's sum is the source examples its dispatch consumes
(`dew.batch.EXAMPLES_CONSUMED`)."""

REFUSED = "_dew_refused"
"""The part of a row's `CONSUMED` that are source examples a step rejected or made no row of, which the row
carries on (`Owed`): consumed, and none of them trained. It travels with `CONSUMED` through every step, so a
count of the examples delivered rows complete takes their difference (`dew.data.mixing.CorpusCounts`)."""

DRAWN = "_dew_drawn"
"""The draws of a mix's corpora that phases share a row is the last of, each `(node, member, pull)`: the mix
read it was drawn by (its node, `dew.data.mixing.Stamping`), the member's key and its pull's number there.
Set with its `CONSUMED` where the mix draws it, and carried wherever that count goes, so the batch says the
draws its step trains (`dew.batch.DRAWS`): a phase on its own stream continues each shared corpus from them
(`dew.data.dataset.StepPhases`)."""

type Draw = tuple[str, str, int, JSON]
"""A draw of a phase's shared corpus (`DRAWN`): its mix read's node, the member's key, its pull, and the
member's position after it, which a phase continuing the member past the draw starts it at."""

type Drawn = tuple[Draw, ...]

ACCOUNTS = (CONSUMED, REFUSED)
"""A row's two counts of source examples, which every step carries together, as integers no batch stacks."""

MEMBER = "_dew_member"
"""The mixture member a row was drawn from, by its key (`dew.data.analysis._member_keys`), which a member
keeps when another joins or leaves, set where a mixture a run bounds in examples draws it
(`dew.data.lowering._Build.mixed`) and carried to every row a step makes of it, its rejection's marker too
(`Rejected.member`)."""

MEMBERS = "_dew_members"
"""The source examples a row completes, delivered (`CONSUMED` less `REFUSED`), by the mixture member each
was drawn from (`MEMBER`), set where a member's row first holds counts (`consumed_by`)
and carried wherever its counts go, so a mixture counts each member's examples where they are delivered
(`dew.data.mixing.CorpusCounts`). Examples a step refused are carried on as refused (`Owed`) and complete
no member's: what is refused of a member is counted where it is refused (`Rejected.member`)."""

COUNTING = (*ACCOUNTS, MEMBER, MEMBERS, DRAWN)
"""A row's fields the run counts it by, which every step carries out of its sight."""

type Members = Mapping[str, int]
"""The source examples a row completes by mixture member (`MEMBERS`)."""


def member_of(row: Batch) -> str | None:
    """The mixture member `row` was drawn from (`MEMBER`), none for a row of none or of several: every read
    of a row's member."""
    return None if MEMBER not in row else text(row[MEMBER], "a row's mixture member")


def members_of(row: Batch) -> Members:
    """`row`'s completed examples by mixture member (`MEMBERS`), none where it holds no member's."""
    held = row.get(MEMBERS, {})
    if not isinstance(held, Mapping):
        raise ValueError(f"a row's examples by mixture member are a mapping, got {type(held).__name__}")
    return held


def joined(*members: Members) -> dict[str, int]:
    """Completed examples by mixture member, summed member by member, none for a member of none."""
    total: dict[str, int] = {}
    for held in members:
        for member, count in held.items():
            total[member] = total.get(member, 0) + int(count)
    return {member: count for member, count in total.items() if count}


DOCUMENT = "_dew_document"
"""A layout's field beside its tokens that says, by an id, the document each token is of (`Documents`), the
id negated at the document's last token, so a window says which documents it holds and which end in it."""

DOCUMENT_INDEX = "_dew_document_index"
"""A numbered pack's field beside its tokens (`Pack.numbered`): each token's document's id plus one, 0 where a
window lays no document, which a window's documents are read from (`dew.batch.document_slots`) and which no
batch holds."""

DOCUMENT_ID = "_dew_document_id"
"""A document's id, its source position (`document_ids`), which a numbered pack names it by
(`Pack.numbered`): every piece cut of it carries it too, a flat_map's outputs sharing their input's position,
however shuffled."""


def document_ids(index: int, element: Batch) -> Batch:
    """`element` with its source position `index` as its document's id (`DOCUMENT_ID`): the step a numbered
    pack's documents are stamped by (`Pipeline.map_with_index(document_ids)`), the same in every read, under
    a cache, on resume and at any share or worker count, as a position is."""
    return {**element, DOCUMENT_ID: index}


def namespaced(rows, corpus: tuple[int, ...]):
    """`rows` (a dataset of them) each with the documents it names under a mixture member's `corpus` key
    (`_namespaced_row`), so two corpora's documents never share an id; `rows` as they are under none."""
    return rows if not corpus else rows.map(functools.partial(_namespaced_row, corpus=corpus))


POSITION = "_dew_position"


def _member_position(corpus: tuple[int, ...], position: int) -> int:
    key = hashlib.blake2b(repr((corpus, position)).encode(), digest_size=8).digest()
    return int.from_bytes(key, "big") >> 2


def _keyed(ids: np.ndarray, corpus: tuple[int, ...]) -> np.ndarray:
    """Each of `ids` hashed with `corpus` below 2**62."""
    return np.fromiter((_member_position(corpus, int(ident)) for ident in ids.flat),
                       dtype=np.int64, count=ids.size).reshape(ids.shape)


def _namespaced_row(row, corpus: tuple[int, ...]):
    """`row` with its document's id (`DOCUMENT_ID`) and the documents it names (`DOCUMENTS_FIELD`, a slot of
    none staying none) under `corpus` (`_keyed`); a row of neither, or no mapping (a raw record a step
    decodes after the mix), as it is."""
    if not isinstance(row, Mapping) or not (DOCUMENT_ID in row or DOCUMENTS_FIELD in row or POSITION in row):
        return row
    row = dict(row)
    if DOCUMENT_ID in row:
        row[DOCUMENT_ID] = _member_position(corpus, int(row[DOCUMENT_ID]))
    if POSITION in row:
        row[POSITION] = _member_position(corpus, int(row[POSITION]))
    if DOCUMENTS_FIELD in row:
        halves = np.asarray(row[DOCUMENTS_FIELD])
        ids = (halves[..., 0].astype(np.int64) << 32) | halves[..., 1].view(np.uint32).astype(np.int64)
        present = halves[..., 0] >= 0
        keyed = np.where(present, _keyed(np.where(present, ids, 0), corpus), -1)
        low = (keyed & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
        held = np.stack([(keyed >> 32).astype(np.int32), low], -1)
        row[DOCUMENTS_FIELD] = np.where(present[..., None], held, -1).astype(np.int32)
    return row



@dataclasses.dataclass
class Documents:
    """The documents a layout lays out of a mixture's rows, each under the id its tokens carry (`DOCUMENT`):
    the member it was drawn from (`MEMBER`, none for one of several members' rows), the examples it
    completes by member (`MEMBERS`) and the draws of shared corpora it is the last of (`DRAWN`), until the
    window that holds its last token takes them."""

    next: int = 1
    held: dict[int, tuple[str | None, dict[str, int], Drawn]] = dataclasses.field(default_factory=dict)

    def laid(self, member: str | None, members: Members, drawn: Drawn = ()) -> int:
        """The id of a document of `member` that completes `members` and is the last of `drawn`."""
        document, self.next = self.next, self.next + 1
        self.held[document] = (member, dict(members), drawn)
        return document

    def saved(self, documents: Iterable[int]) -> dict[str, JSON]:
        """`documents`' members, examples and draws as a saved position holds them, by id: the draws only
        where it holds any, so a position of a run that draws none reads as before."""
        saved: dict[str, JSON] = {}
        for document in sorted(set(documents)):
            if document in self.held:
                member, members, drawn = self.held[document]
                saved[str(document)] = [member, dict(members), *([[list(draw) for draw in drawn]] if drawn
                                                                 else [])]
        return saved

    def restore(self, saved: JSON) -> None:
        """Hold the documents a saved position held (`saved`) again."""
        for document, entry in record(saved, "held documents").items():
            if not document.isdecimal():
                raise ValueError(f"a held document's id is a whole number, got {document!r}")
            match entry:
                # A position saved before documents held draws holds none.
                case [member, {**members}, *drawn] if (member is None or isinstance(member, str)) and len(
                        drawn) <= 1:
                    examples = {str(key): integer(count, "a held document's examples")
                                for key, count in members.items()}
                    draws = drawn_of({DRAWN: drawn[0]}) if drawn else ()
                    self.held[int(document)] = (member, examples, draws)
                case _:
                    raise ValueError(f"a held document is its member, examples by member and draws, got "
                                     f"{entry!r}")


def drawn_of(row: Batch | Rejected) -> Drawn:
    """The draws `row` is the last of (`DRAWN`), none where it holds none."""
    if isinstance(row, Rejected):
        return row.drawn
    held = row.get(DRAWN, ())
    if not isinstance(held, (list, tuple)):
        raise ValueError(f"a row's draws are a list of (node, member, pull, position), got "
                         f"{type(held).__name__}")
    return tuple((text(node, "a draw's node"), text(member, "a draw's member"),
                  integer(pull, "a draw's pull"), json_value(position, "a draw's position"))
                 for node, member, pull, position in held)


def accounts(row: Batch | Rejected) -> tuple[int, int]:
    """The source examples `row` consumes and the part of them refused (`CONSUMED`, `REFUSED`), none where
    it holds neither: a rejected row's are all refused, as the row kept after it is paid them (`Owed`)."""
    if isinstance(row, Rejected):
        return row.consumed, row.consumed
    return (integer(row.get(CONSUMED, 0), "a row's consumed examples"),
            integer(row.get(REFUSED, 0), "a row's refused examples"))


@dataclasses.dataclass(frozen=True)
class MarkConsumed:
    """The step that marks each source example a run bounded in examples reads as one consumed by the row it
    is read in (`CONSUMED`), set where the bound is (`dew.data.compile`)."""

    def __call__(self, element: Batch) -> Batch:
        return {**element, CONSUMED: 1, REFUSED: 0}


class MarkCounted(MarkConsumed):
    """The mark of a run bounded in steps that counts its passes (`dew.data.bounds._counted`), which bounds
    nothing: no limit before it is the run's bound (`examples_limit`), a take of the chain's own standing
    there reading as it does counting none."""


@dataclasses.dataclass
class Owed:
    """The source examples rows a step dropped or made none of were the last of (`Rejected.consumed`),
    owed to the next row kept: the one carrier the reading process's (`dew.data.mixing.Accepted`), a
    batched step's (`BatchedGroups`, its counter's) and a loading worker's group (`dew.data.lowering`) use."""

    examples: int = 0
    drawn: Drawn = ()
    """The draws the dropped rows were the last of (`DRAWN`), owed with their examples."""

    @classmethod
    def restored(cls, examples: int, saved: JSON | None) -> Owed:
        """Examples owed and the draws a position saved beside them (`saved_draws`), none where it saved
        none, as a position saved before draws were owed does."""
        return cls(examples, drawn_of({DRAWN: saved}) if saved is not None else ())

    def saved_draws(self) -> dict[str, JSON]:
        """The draws owed as a position saves them, under `drawn`, nothing where it owes none."""
        return {"drawn": [list(draw) for draw in self.drawn]} if self.drawn else {}

    def owe(self, consumed: int, drawn: Drawn = ()) -> None:
        """Owe `consumed` more examples, and the draws `drawn`, to the next row kept."""
        self.examples += consumed
        self.drawn = (*self.drawn, *drawn)

    def paid(self, row: Batch) -> Batch:
        """`row`, kept, taking the examples owed (`CONSUMED`), every one refused (`REFUSED`), and the draws
        owed (`DRAWN`), none owed after it."""
        owed, drawn, self.examples, self.drawn = self.examples, self.drawn, 0, ()
        if not owed and not drawn:
            return row
        consumed, refused = accounts(row)
        paid = {**row, CONSUMED: owed + consumed, REFUSED: owed + refused}
        return {**paid, DRAWN: (*drawn, *drawn_of(row))} if drawn else paid


def consumed_by(given: Record, step: Callable[[Record], tuple[Record, ...]]) -> tuple[Record, ...]:
    """`step`'s outputs of `given`, the fields the run counts it by (`COUNTING`) kept out of the step's
    sight: the mixture member it was drawn from (`MEMBER`) on every output, a rejected row's marker too
    (`Rejected.member`), and the source examples it consumes (`CONSUMED`, and of them those it carries for
    refused ones, `REFUSED`, those it completes by member, `MEMBERS`) carried to its last output: a row's
    counts beside its own, a rejected row's on its marker (`Rejected.consumed`, every one of them refused
    now, completing no member's), which the corpus's next kept row carries on (`Accepted`). Every other row
    holds none, so the rows of one read hold the same fields. A member's row that first holds counts (the
    bound's marks, `MarkConsumed`) completes them as its member's."""
    if given is None or isinstance(given, (bytes, Rejected)) or not any(name in given for name in COUNTING):
        return step(given)
    unseen = {name: column for name, column in given.items() if name not in COUNTING}
    return _assigned(given, step(unseen))


def _assigned(given: Batch, outputs: tuple[Record, ...]) -> tuple[Record, ...]:
    """Tag every output with the input's member and assign its consumption to the final output."""
    member = member_of(given)
    if member is not None:
        outputs = tuple(as_member(output, member) for output in outputs)
    if CONSUMED not in given:
        return outputs
    consumed, refused = accounts(given)
    members = members_held(given, member)
    split = {MEMBERS: {}} if MEMBERS in given else {}
    drawn = drawn_of(given)
    none = {DRAWN: ()} if DRAWN in given else {}
    *rest, last = outputs
    rest = [{CONSUMED: 0, REFUSED: 0, **split, **none, **row} if isinstance(row, Mapping) else row
            for row in rest]
    if isinstance(last, Rejected):
        # A row of several members' (no `MEMBER`) leaves its refusal to each member it completes examples of.
        held = {} if last.member is not None else joined(last.members, members)
        carried: Record = dataclasses.replace(last, consumed=last.consumed + consumed, members=held,
                                              drawn=(*last.drawn, *drawn))
    elif isinstance(last, Mapping):
        own, owned = accounts(last)
        carried = {**last, CONSUMED: consumed + own, REFUSED: refused + owned}
        if split or MEMBERS in last:
            carried[MEMBERS] = joined(members_of(last), members)
        if none or DRAWN in last:
            carried[DRAWN] = (*drawn_of(last), *drawn)
    else:
        raise ValueError(f"a row of a run bounded in examples became {type(last).__name__}, which carries no "
                         "count of the examples it consumes; a step after the bound returns records")
    return (*rest, carried)


@overload
def as_member(made: Batch, member: str | None) -> Batch: ...


@overload
def as_member(made: Record, member: str | None) -> Record: ...


def as_member(made: Record, member: str | None) -> Record:
    """A step's output of a mixture member's row as that member's (`MEMBER`, `Rejected.member`), the
    examples it completes its member's where it first holds counts (the bound's marks). A record of raw
    bytes holds no field to say it and passes as it is: the mixture refuses a member's bytes where it tags
    its records (`member_record`), and a step after the bound that makes bytes of a row is refused where its
    counts are carried (`consumed_by`)."""
    if member is None or made is None or isinstance(made, bytes):
        return made
    if isinstance(made, Rejected):
        return made if made.member is not None else dataclasses.replace(made, member=member)
    tagged = {**made, MEMBER: member}
    if CONSUMED in made and MEMBERS not in made:
        tagged[MEMBERS] = members_held(made, member)
    return tagged


@overload
def member_record(made: Batch, member: str) -> Batch: ...


@overload
def member_record(made: Record, member: str) -> Record: ...


def member_record(made: Record, member: str) -> Record:
    """A mixture member's record as the mix reads it, tagged its member's (`as_member`). A member's raw
    bytes hold no field to say it, so its examples, which a mixture counting its members' would credit to
    none, are refused, not passed on untagged: a mixture's members are decoded before the mix (row 3746)."""
    if isinstance(made, bytes):
        raise TypeError(f"mixture member {member!r} gives raw byte records, which carry no member, while the "
                        "run counts its members' examples: decode each member's records before the mix")
    return as_member(made, member)


def members_held(row: Batch, member: str | None) -> dict[str, int]:
    """The examples `row` completes by mixture member (`MEMBERS`): of its member alone, the consumed it
    has not refused, where it states no split."""
    if MEMBERS in row:
        return dict(members_of(row))
    consumed, refused = accounts(row)
    return {} if member is None else joined({member: consumed - refused})


@dataclasses.dataclass(frozen=True)
class BatchedGroups:
    """A `map_batches` step over one group: its records, as Grain's flat map takes them, the run's counts of
    them carried out of the step's sight as `consumed_by` carries a record's (`dew.data.lowering`), and a
    group it makes no rows of refused (`REFUSALS`)."""

    REFUSALS: ClassVar[str] = "counted"
    """The `batched` rule a plan of a read through a batched step records (docs/design/data.md, the rules):
    a group the step makes no rows of is refused as an empty expansion and counted where the step stands
    (row 5717), which a reader's position holds; a position of a read before it holds no such count."""

    stage: Batched
    max_fan_out: int = 1 << 20

    def flat_map(self, group: list[Record]) -> Sequence[Record]:
        rows = [record(value, "batched input") for value in group]
        columns = {name: [row[name] for row in rows] for name in rows[0] if name not in COUNTING}
        made = self.stage.step(columns)
        counts = {len(values) for values in made.values()}
        if len(counts) > 1:
            raise ValueError(f"a batched step returned columns of different lengths, {sorted(counts)}")
        count = counts.pop() if counts else 0
        if self.stage.same_rows and count != len(rows):
            raise ValueError(f"map(batched=True) keeps the {len(rows)} rows it reads, and its step "
                             f"returned {count}; flat_map(batched=True) changes the count")
        outputs = [{name: values[index] for name, values in made.items()} for index in range(count)]
        counted = [row for row in rows if CONSUMED in row]
        split = any(MEMBERS in row or MEMBER in row for row in counted)
        drawing = any(DRAWN in row for row in counted)
        if self.stage.same_rows:
            for row, output in zip(rows, outputs, strict=True):
                # A same-row map adds the columns it returned; the run's fields remain the input's.
                for name, value in row.items():
                    if name not in output or name in COUNTING:
                        output[name] = value
                if CONSUMED in row:
                    output[CONSUMED], output[REFUSED] = accounts(row)
                    if split:
                        output[MEMBERS] = members_held(row, member_of(row))
                    if drawing:
                        output[DRAWN] = drawn_of(row)
            return outputs
        owners = {member_of(row) for row in rows}
        common = owners.pop() if len(owners) == 1 else None
        given: dict = {} if common is None else {MEMBER: common}
        if counted:
            consumed, refused = zip(*(accounts(row) for row in counted), strict=True)
            given.update({CONSUMED: sum(consumed), REFUSED: sum(refused)})
            if split:
                given[MEMBERS] = joined(*(members_held(row, member_of(row)) for row in counted))
            if drawing:
                given[DRAWN] = tuple(draw for row in counted for draw in drawn_of(row))
            # The group's accounts supersede any columns the step returned at their private names.
            for name in made.keys() & given.keys():
                for output in outputs:
                    del output[name]
        expanded = tuple(outputs) or (Rejected("empty_expansion"),)
        return _assigned(given, expanded) if given else expanded


def consumed_forward(elements: Sequence[Record]) -> list[Record]:
    """`elements` in their order, each rejected row's consumed examples (`Rejected.consumed`) carried on
    to the next row kept after it, as the corpus's reading carries them (`Accepted`), so a group that
    holds its markers apart from its rows (`_Grouped`) moves none to an earlier row: only a marker no row
    follows in the group keeps its count, which `_Ungrouped` hands on after the group's rows; the row it
    moves to carries it as refused (`REFUSED`)."""
    carried: list[Record] = []
    markers: list[int] = []
    owed = Owed()
    for element in elements:
        if isinstance(element, Rejected) and (element.consumed or element.drawn):
            markers.append(len(carried))
            owed.owe(element.consumed, element.drawn)
        elif markers and isinstance(element, Mapping) and CONSUMED in element:
            # The markers' counts move to this row; none follows them in the group otherwise.
            for at in markers:
                marker = carried[at]
                assert isinstance(marker, Rejected)
                carried[at] = dataclasses.replace(marker, consumed=0, drawn=())
            element, markers = owed.paid(element), []
        carried.append(element)
    return carried


type Cuts = Mapping[str, tuple[int, int]]
"""A record's cut record (`_dew_cut`): by what each cut, the rows it shortened and the tokens it removed;
characters where the kind names them (`<kind>_characters`), as a cut of text encoded whole is measured."""


def cut(element: Batch, removed: Mapping[str, int]) -> Batch:
    """`element` cut short by a step that removed `removed` of it (by what it cut, the tokens), its cut
    record composed with what earlier steps recorded (`composed`)."""
    if not any(removed.values()):
        return element
    made = {kind: (1, tokens) for kind, tokens in removed.items() if tokens}
    return {**element, "_dew_truncated": True, "_dew_cut": composed(element.get("_dew_cut", {}), made)}


def composed(earlier: Cuts, later: Cuts) -> dict[str, tuple[int, int]]:
    """Two cut records of the same rows, one step after another: a kind both cut counts its rows once,
    the most either shortened, and adds what each removed; a 100-token text cut to 80, then to 60,
    removed 40 of one row."""
    kinds = {**earlier, **later}
    return {kind: (max(earlier.get(kind, (0, 0))[0], later.get(kind, (0, 0))[0]),
                   earlier.get(kind, (0, 0))[1] + later.get(kind, (0, 0))[1]) for kind in kinds}


def cut_unit(kind: str) -> str | None:
    """The unit a cut of `kind` removes: characters for a kind that names them (`<kind>_characters`,
    a text encoded whole), none for an event that removes nothing (`options_alike`, a row whose cut
    left two options alike), else tokens."""
    if kind == "options_alike":
        return None
    return "characters" if kind.endswith("_characters") else "tokens"


def cut_counts(cuts: Iterable[Mapping[str, int]]) -> dict[str, tuple[int, int]]:
    """Several rows' cuts (each the tokens a cut removed of the row, by what it cut) as one record's
    `_dew_cut`, which `dew.data.mixing.CorpusCounts.delivered` counts: by what each cut, the rows it
    shortened and the tokens it removed; distinct rows add, where `composed` adds one row's successive
    cuts."""
    found: dict[str, tuple[int, int]] = {}
    for row in cuts:
        for kind, tokens in row.items():
            shortened, removed = found.get(kind, (0, 0))
            found[kind] = (shortened + 1, removed + tokens)
    return found


class Refused(ValueError):
    """A request a served task refuses, under the reason its training would reject the same record
    under (`Rejected`), which a server counts as a run's data counters count rejections
    (`dew.data.mixing.CorpusCounts`)."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


type Record = Batch | bytes | Rejected | None


type RecordStep = pygrain.MapTransform | Callable[[Batch], Batch | Rejected]
type RandomStep = pygrain.RandomMapTransform | Callable[[Batch, np.random.Generator], Batch | Rejected]
type HostStep = Callable[[Batch], Batch] | pygrain.MapTransform
type ColumnStep = Callable[[dict[str, list]], Mapping[str, Sequence]]
"""A function of records read as a dict of columns, each a list, as Hugging
Face's `map(batched=True)` reads them."""


@runtime_checkable
class Rejecting(Protocol):
    rejects: bool


@runtime_checkable
class Reasoned(Protocol):
    """A predicate that names what it drops (`images.MinSide`'s "too_small")."""

    reason: str


PACK_POLICY: Literal["first-fit", "best-fit", "concat"] = "first-fit"
"""How a pack fills its rows where none is asked for."""
DROP_REMAINDER = True
"""Whether a batch a training pass fills only in part is dropped, where none is asked for. Grain keeps it
(`drop_remainder=False`); Dew drops it because the training step is compiled for one batch shape, and a
short batch would compile a second program and take an update over fewer rows. A validation pass never
drops one (`dew.data.lowering._Build.batch_order`), and a run bounded in examples keeps its last batch,
filled and marked (`dew.data.bounds._bounded`)."""
TOKEN_FIELDS = ("text",)
"""The per-token fields a pack or a window lays out where none are named."""
PACK_BINS = 32
"""The rows a pack holds open at once where none is asked for."""
INTERLEAVE = 16
"""The sources an interleave reads at once where none is asked for."""
PREFETCH = 64
"""The records a prefetch reads ahead where none is asked for."""


@runtime_checkable
class Shortest(Protocol):
    """A record step that states the fewest tokens any of its draws makes of a record along a packed ids
    field (`shortest`): a random step's floor, which a memory read that holds its inputs bounds the documents
    a window packs by (`dew.data.compile._coordinated`). A step that can drop a record states the floor of
    what it keeps."""

    def shortest(self, record: Batch, field: str) -> int: ...


@runtime_checkable
class Volatile(Protocol):
    volatile: bool


@runtime_checkable
class External(Protocol):
    """A step that reads the storage a record names by path, as a media decoder does when its field
    holds a path rather than bytes: what it makes is keyed by the path, not by what the path holds, so
    no automatic cache's prefix runs past it (`dew.data.compile._automatic`), a file replaced at the same
    path reading anew; a chain's own `cache=` keeps what it made, as it is told to."""

    external: bool


@runtime_checkable
class Costly(Protocol):
    """A step that costs more to run on a record than reading what it made back from a cache costs,
    as measured (docs/design/data.md, section 8), and makes it from the record alone: so a
    chain that runs it first caches what it makes with no `cache=` (`dew.data.compile._automatic`).
    An image decode is not one: an image a record names by path is read from storage the record's
    content does not key."""

    costly: bool


@runtime_checkable
class SingleReader(Protocol):
    single_reader: bool


@runtime_checkable
class TokenGeometry(Protocol):
    """A record step, or a stage that lays rows out (`Pack`, `Windows`), whose rows each hold
    `max_length` tokens, which a token budget divides into rows (`TokenBudget`)."""

    @property
    def max_length(self) -> int: ...


@runtime_checkable
class PackedLayout(Protocol):
    """A source that reads windows packed by a plan (`dew.data.packing.PackedSource`): its pack and the most
    documents a window it reads holds, which a batch's coordinates declare (`compile._coordinated`)."""

    def packed_layout(self) -> tuple[Pack, int]: ...


@dataclasses.dataclass(frozen=True)
class TokenBudget:
    """A batch of `tokens` tokens: as many rows as the pipeline's fixed row
    length (`TokenGeometry`) divides it into, resolved when it compiles."""

    tokens: int
    drop_remainder: bool = DROP_REMAINDER
    batch_fn: Callable[[Sequence[Batch]], Batch] | None = None

    def rows(self, length: int) -> int | None:
        """The rows of `length` tokens a batch of `tokens` holds, None where it is not whole rows of them:
        the one reading of a budget's rows, the batch its chain states (`dew.data.facts.folded`) and the one
        it compiles to (`dew.data.compile._budgeted`), each of the length the chain's rows hold
        (`dew.data.facts.row_lengths`)."""
        return None if self.tokens % length else self.tokens // length

    def __post_init__(self) -> None:
        if self.tokens <= 0:
            raise ValueError("a token budget must be positive")


@runtime_checkable
class Expansion(Protocol):
    def flat_map(self, element: Batch, /) -> Sequence[Batch | Rejected]: ...


type ExpandStep = Expansion | Callable[[Batch], Iterable[Batch | Rejected]]


@runtime_checkable
class Declares(Protocol):
    """A step, or a stage, that says what it makes of the facts of the records it reads
    (`Dataset.facts`): the fields it writes and their shapes, the tokenizer it encodes with."""

    def declared(self, facts: Mapping[str, object], /) -> Mapping[str, object]: ...


@runtime_checkable
class Stated(Protocol):
    """A store that states facts of its records without reading them (`Dataset.facts`): a token
    store's tokenizer and vocabulary, say."""

    def stated(self) -> Mapping[str, object]: ...


@runtime_checkable
class Measure(Protocol):
    """A fact a configured step needs that a memory read measures over a store's records where the
    store states none (`Configured.measures`): `fact` names it, and calling it on the records gives
    its value."""

    fact: str

    def __call__(self, records: Records, /) -> int: ...


@dataclasses.dataclass(frozen=True)
class Configured:
    """Resolve one record step from source facts before any record reader opens. `one_to_one`
    states that the step keeps one record for each input whatever the facts, which a cache after it
    reads before it binds; binding it to a step that drops or expands records is refused.
    `measures` measures a fact it needs over each store it reads, in a memory read: the whole store,
    below any holdout, so the parts a run trains and scores on agree; a store's own statement of it
    gives way to the measure, and a mixture's step binds the largest of its stores'. `random` and
    `expands` state what the step it binds to is, before it binds: a random map's, and an expansion's
    of a record into several (`Expansion`); binding to another is refused. An objective's step that
    expands is marked as one that makes several rows of each source example (`examples`, set where the
    objective places it): it runs after the chain's record order, a run's `examples=` bound stands
    before it, and the expansion it binds to carries the mark (`FlatMap.examples`)."""

    factory: Callable[[Mapping[str, object]], RecordStep | pygrain.RandomMapTransform | Expansion]
    needs: tuple[str, ...]
    scope: Literal["source", "run"] = "source"
    random: bool = False
    one_to_one: bool = False
    measures: Measure | None = None
    expands: bool = False
    examples: bool = False


@dataclasses.dataclass(frozen=True)
class Bound:
    """The configured step a record step was resolved from, with the
    metadata values its factory read."""

    step: Configured
    values: Mapping[str, object]


@dataclasses.dataclass(frozen=True)
class Batched:
    """A function of `size` records at a time, read as a dict of columns, each
    a list, as Hugging Face's `map(batched=True)`: with `same_rows`, its
    columns of as many rows join the records' own; otherwise they are the
    records that replace the group. The last group of a finite pass may be
    smaller."""

    step: ColumnStep
    size: int
    identity: str | None = None
    same_rows: bool = True

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError(f"a batched step reads at least one record at a time, not {self.size}")


@dataclasses.dataclass(frozen=True)
class Native:
    """A function of the Grain dataset the stages before it make, for a Grain
    operation Dew does not name; the rows after it are read per share."""

    function: Callable[[pygrain.MapDataset | pygrain.IterDataset], pygrain.MapDataset | pygrain.IterDataset]
    identity: str | None = None


@dataclasses.dataclass(frozen=True)
class Map:
    step: RecordStep
    identity: str | None = None
    rejects: bool = False
    configured: Bound | None = None
    pool: PoolKind | None = None
    """The pool its step runs on, several records at once (`dew.data.concurrent.Pool`); None where it runs
    where its read runs. How it runs, no part of what it computes or its identity."""


def _pooled(steps: Sequence[_Step], pool: PoolKind | None) -> None:
    """Refuse, as the stage is declared, a pool its steps cannot run on: a process pool for a step no process
    it starts could be handed (a configuration that cannot run): one that does not pickle, or one that
    pickles by a name in `__main__` where that is no module a process started afresh can import (a
    notebook's cell, `python -c`: `_main_named`); or any pool for a cut into chunks, whose counts the
    reading process keeps (`Chunked`), or a configured step."""
    from dew.data.text import Chunks

    if pool is None:
        return
    for step in steps:
        if isinstance(step, (Configured, Chunks)):
            raise ValueError(f"{_named_step(step)} runs where its read runs; it takes no pool")
        if pool == "processes":
            try:
                named = _main_named(step)
            except (pickle.PicklingError, TypeError, AttributeError) as error:
                raise ValueError(f"{_named_step(step)} runs on processes (pool='processes'), and it does not "
                                 f"pickle ({error}); run it on threads (pool='threads'), or define it at a "
                                 "module's top level") from error
            if named and not _main_importable():
                raise ValueError(f"{_named_step(step)} runs on processes (pool='processes'), and it reaches "
                                 f"{named} of __main__, which no process it starts can import (a notebook's "
                                 "cell, python -c); define them in a module, or run it on threads "
                                 "(pool='threads')")


class _MainNames(pickle.Pickler):
    """A pickler noting each class and function it pickles by its name in `__main__` (`named`), which a
    process unpickling it imports `__main__` to find."""

    def __init__(self, file: io.BytesIO):
        super().__init__(file)
        self.named: list[str] = []

    def persistent_id(self, pickled) -> None:
        # Every object pickled passes here first; None pickles it as pickle would.
        if isinstance(pickled, type | types.FunctionType) and pickled.__module__ == "__main__":
            self.named.append(pickled.__qualname__)


def _main_named(step: _Step) -> list[str]:
    """The classes and functions of `__main__` that `step` pickles by name (`_MainNames`)."""
    pickler = _MainNames(io.BytesIO())
    pickler.dump(step)
    return pickler.named


def _main_importable() -> bool:
    """Whether a process started afresh imports this one's `__main__`, as `multiprocessing.spawn` prepares a
    child: by its module's name where it has one, but a package's `__main__` (run with `-m`), which spawn
    does not import again, else by its file, which a notebook and `python -c` have none of. Read without
    asking spawn, which would fix the process's start method. A name defined only
    under `if __name__ == "__main__":` passes here and fails the read as its process dies
    (`dew.data.concurrent._Processes`)."""
    main = vars(sys.modules["__main__"])
    spec = main.get("__spec__")
    if spec is not None:
        return not (spec.name == "__main__" or spec.name.endswith(".__main__"))
    return main.get("__file__") is not None


UNCOUNTED = 1 << 62
"""A bound in examples past any count: a run's bound before a memory read holds the examples it counts
(`dew.data.compile._rebound`), set to its epochs' passes once it holds them."""


def examples_limit(stages: Sequence[object]) -> int | None:
    """Where a run bounded in examples stops reading (the limit before its mark, `examples_bound`): its index
    in `stages`, None for a read a run counting its passes marks (`MarkCounted`), or a read with no mark."""
    at = examples_bound(stages)
    mark = stages[at] if at is not None else None
    if at is None or at == 0 or (isinstance(mark, Map) and isinstance(mark.step, MarkCounted)):
        return None
    return at - 1 if isinstance(stages[at - 1], Limit) else None


def examples_bound(stages: Sequence[object]) -> int | None:
    """Where a run bounded in examples marks the source examples it reads (`MarkConsumed`), the stage
    after the bound's limit (`dew.data.bounds._bounded`): its index in `stages`, None for a read the run
    bounds otherwise. The one locator of the bound every compile and lowering step asks."""
    return next((index for index, stage in enumerate(stages)
                 if isinstance(stage, Map) and isinstance(stage.step, MarkConsumed)), None)


@dataclasses.dataclass(frozen=True)
class RandomMap:
    step: RandomStep
    identity: str | None = None
    rejects: bool = False
    configured: Bound | None = None


@dataclasses.dataclass(frozen=True)
class MapWithIndex:
    step: Callable[[int, Batch], Batch | Rejected]
    identity: str | None = None
    rejects: bool = False


@dataclasses.dataclass(frozen=True)
class Filter:
    predicate: Callable[[Batch], bool]
    reason: str = "filtered"
    identity: str | None = None


@dataclasses.dataclass(frozen=True)
class FlatMap:
    step: ExpandStep
    identity: str | None = None
    configured: Bound | None = None
    examples: bool = False
    """Whether this is an objective's step that makes several rows of each source example (a decision
    layout's row a question): a corpus counts its source examples before it (`Accepted`), and a run's
    `examples=` bound stands before it (`dew.data.bounds._bounded`)."""
    pool: PoolKind | None = None
    """The pool its step runs on (`Map.pool`)."""


@dataclasses.dataclass(frozen=True)
class Shuffle:
    seed: int
    window: int | None = None
    block_shards: int | None = None
    streamed: int | None = dataclasses.field(default=None, repr=False, metadata={ADDED: True})
    """Where `window` is None, the records a streamed read draws its order from, whose records no index
    permutes whole (`Pipeline.shuffle`); None for a shuffle a streamed read refuses."""

    def streaming(self) -> Shuffle:
        """This shuffle as a read that streams takes it: within its `streamed` window where it states one,
        as a window shuffle, so its loading workers hand on where it stands; itself otherwise. Every
        lowering of a streamed read resolves it here (`dew.data.lowering`)."""
        if self.streamed is None:
            return self
        return dataclasses.replace(self, window=self.streamed, streamed=None)


@dataclasses.dataclass(frozen=True)
class Repeat:
    epochs: int | None = None


@dataclasses.dataclass(frozen=True)
class Slice:
    selection: slice


@dataclasses.dataclass(frozen=True)
class Interleave:
    cycle_length: int = INTERLEAVE


@dataclasses.dataclass(frozen=True)
class WorkBalance:
    """A packed read's rows dealt so each microbatch of a step holds rows of like attention work on every
    data-parallel rank (`dew.data.balance`), so no rank's long documents hold the others at a microbatch's
    collectives: over each window of `steps` steps' rows, ranked by the sum of their documents' squared
    lengths along `field` (its segment ids; where None, the pack's first token field, under the name the rows
    reach the batch holding it by, `CARRIED`), every step takes
    rows of like work, and each place on a device's rows holds a stratum of like work on every device the
    read's rows are sharded over (its partition's row shards). A device's microbatch is its rows at every
    `split`th place, so every microbatch is balanced at whatever split the trainer runs. A window's rows are
    its own, reordered; a stream's last rows short of a step are given in order. `seed` draws the order a
    window's steps take and how each stratum is dealt among the shards, alike on every host."""

    steps: int = 8
    field: str | None = None
    seed: int = 0

    DEALING: ClassVar[str] = "contiguous-shard-strata"
    """How a balance deals a window's rows (docs/design/data.md, the rules): each step one contiguous block
    of `batch` like-ranked rows cut into contiguous strata of like rows across the row shards. Recorded in
    the plan of a balanced read; a saved position naming another, or none, is refused."""

    LAID: ClassVar[str] = "laid-documents"
    """How a balance naming no field reads the work of windows a step lays out itself (`LaysOutWindows`):
    by the documents the step laid them out in (`dew.data.balance.RowWork.laid`, `LAID_DOCUMENTS`), a grouped
    decision window's rows among them, where an earlier Dew read such a window as one document. Recorded in
    the plan of such a balanced read (its `balance_work` rule). A read restored to a saved position naming
    none, which dealt its windows by the earlier work, deals the rest of its order by that work too, and names
    none (`dew.data.plan.SINCE`, `dew.data.balance.earlier_work`)."""

    CARRIED: ClassVar[str] = "stated-fields"
    """How a balance naming no field names the token field it reads its rows' work along, and the columns of
    its layout it reads: by the name the rows reach the batch holding it, or its layout, under, past every
    column step, each column projected as the step projects a record (`rename_columns`, `remove_columns`,
    `select_columns`: `dew.data.balance.arriving_work`), reading those of its own layout's columns that reach
    the batch (`dew.data.balance.RowWork.layout`); past every step that states its facts, the fields it holds
    as the rows' facts state them, one it leaves of no fixed shape among them (`dew.data.facts.UNSHAPED`), a
    token field it makes from a column of another name that field (row 21559). Where an earlier Dew read a
    pack's field by the name it was
    packed under, and its layout by whatever columns the batch held under its name. Recorded in the plan of
    such a balanced read wherever it reads otherwise than a position naming no rule would (its
    `balance_fields` rule): a read restored to a saved position naming none reads as the Dew that saved it
    did, a pack's field by that earlier name where the rows still hold it, else as `ARRIVING` reads, and names
    none (`dew.data.plan.SINCE`, `dew.data.balance.unmarked_field`)."""

    LAYOUTS: ClassVar[str] = "projected-layouts"
    """`CARRIED`'s reading as the Dew that recorded it before row 21559 read it, past a step that states its
    facts each field given it with None for its shape and one it left of no fixed shape gone, a token field it
    made from a column of another name of no origin. A read restored to a position naming it reads on so, and
    names it (`dew.data.plan.EARLIER`)."""

    ARRIVING: ClassVar[str] = "arriving-names"
    """`CARRIED`'s reading as the Dew that first recorded it read it, each column projected alone, so a column
    a rename wrote over kept its origin beside the one that took its name, a step stating fields other than it
    was given left every column unknown, a pack's windows taken to hold segment ids and positions of each of
    its fields, and the field's layout read by its name. A read restored to a position naming it reads on so,
    and names it (`dew.data.plan.EARLIER`, `dew.data.balance.row_work_of`)."""

    PROJECTED: ClassVar[str] = "projected-names"
    """`CARRIED`'s reading as the Dew that next recorded it read it, the field named as `CARRIED` names it and
    its layout read by whatever columns the batch holds under that name, another field's among them. A read
    restored to a position naming it reads on so, and names it (`dew.data.plan.EARLIER`)."""

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"a balance deals a window of at least one step's rows, not steps={self.steps}")


@dataclasses.dataclass(frozen=True)
class BatchStage:
    size: int
    drop_remainder: bool = DROP_REMAINDER
    batch_fn: Callable[[Sequence[Batch]], Batch] | None = None
    balance: WorkBalance | None = dataclasses.field(default=None, repr=False, metadata={ADDED: True})
    """How the rows a batch holds are dealt among a step's microbatches (`WorkBalance`); None, in their
    order."""

    def declared(self, facts: Mapping[str, object]) -> Mapping[str, object]:
        """The same records, `size` of them a batch."""
        return {**facts, "batch": self.size}


@runtime_checkable
class LaysOutWindows(Protocol):
    """A step over each packed window (`ObjectiveData.packed`) that lays its documents out itself, as its
    model reads them (a decision's rows, `dew.decision.rows.PackedRows`): the read then states the bound of
    its windows' documents alone (`dew.data.steps.generic.Coordinated`). Stated by the step's class, so no
    recorded plan changes. Its windows hold each token's document under `LAID_DOCUMENTS`, which a balance
    reads their work by (`dew.data.balance.row_work`)."""

    lays_out_windows: ClassVar[bool]


def lays_out_windows(stages: Iterable[Stage]) -> bool:
    """Whether a step among `stages` lays its windows out itself (`LaysOutWindows`)."""
    return any(isinstance(stage, Map) and isinstance(stage.step, LaysOutWindows) for stage in stages)


LAID_DOCUMENTS = "segments"
"""The field a window laid out by its own step (`LaysOutWindows`) holds each token's document in, from 1 in
the order they stand and 0 for padding, as the decoder's coordinates name them (`dew.layout.Coordinates`'
`segments`): a grouped decision window's rows, which no token field's segment ids state."""


@dataclasses.dataclass(frozen=True)
class Pack:
    """Documents packed into windows of `seq_len` tokens along `fields`.

    `along` packs other fields on axes of their own, each to its own length,
    and `segments` bounds the documents a window holds. A first-fit or
    best-fit window closes when any of them is full, as Grain's packer does
    with its `length_struct` and `max_sequences_per_bin`.

    A concatenating pack cuts documents where its windows end; `overlap` is
    how many tokens before a cut through a document the next window holds
    again, so 1 keeps the next-token target at every cut. Each piece counts
    against `segments` and holds its document's `along` entries whole, as
    Grain's concatenating packer holds a feature it never cuts
    (`dew.data.packing._ConcatPacking`). A fitting pack cuts no document:
    one longer than a window is cut before it, into pieces that overlap as
    `dew.data.text.Chunks` says.
    """

    RANKING: ClassVar[str] = "declared-fields"
    seq_len: int
    fields: tuple[str, ...] = TOKEN_FIELDS
    bins: int = PACK_BINS
    policy: Literal["first-fit", "best-fit", "concat"] = PACK_POLICY
    segments: int | None = None
    along: tuple[tuple[str, int], ...] = ()
    overlap: int = 0
    numbered: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether each window says which documents it holds, by their ids, a slot a segment
    (`dew.batch.DOCUMENTS_FIELD`, `slots` of them): what a draw a document makes once is keyed by
    (`dew.objectives.base.Step.sample`'s `documents`), a refinement term's times among them
    (`dew.objectives.refinement`). Its documents carry their ids (`DOCUMENT_ID`, stamped by
    `map_with_index(document_ids)`, as `presets.lm(numbered=True)` stamps them), or are refused. A window
    says none by default, and costs nothing."""

    @property
    def slots(self) -> int:
        """The documents a numbered window names (`DOCUMENTS_FIELD`): `segments`, else as many as a window of
        `seq_len` tokens holds."""
        return self.segments or self.seq_len

    @property
    def packed(self) -> tuple[str, ...]:
        """Every field a window holds: `fields` and those `along` axes of their own."""
        return (*self.fields, *(name for name, _ in self.along))

    def document(self, element: Batch) -> Batch:
        """`element` as a document a window packs: its `packed` fields alone, its token `fields` of one
        length (`dew.data.steps.generic.aligned`), its `along` fields beside them."""
        from dew.data.steps.generic import aligned

        return aligned(element, self.fields, tuple(name for name, _ in self.along))

    def declared(self, facts: Mapping[str, object]) -> Mapping[str, object]:
        """Rows of `seq_len` tokens along `fields`, the last of them a target: `seq_len - 1` inputs, and the
        segment ids and positions of the fields it lays out (`segmented`), each as long as its field."""
        from dew.data.facts import windowed

        return windowed(facts, self.seq_len - 1, self.fields, packed=True, along=self.along,
                        laid=self.segmented())

    def segmented(self) -> tuple[str, ...]:
        """The fields its windows state segment ids and positions of: the first token field, whose layout
        the others share, and each `along` field, on an axis of its own (`dew.data.packing.window_fields`)."""
        return (self.fields[0], *(name for name, _ in self.along))

    def columns(self) -> tuple[str, ...]:
        """The columns its windows hold: each token field and each `along` field, and the segment ids and
        positions of those it lays out (`segmented`)."""
        laid = (f"{field}_{part}" for field in self.segmented() for part in (SEGMENTS_FIELD, POSITIONS_FIELD))
        return (*self.fields, *(name for name, _ in self.along), *laid)

    @property
    def max_length(self) -> int:
        """The inputs each window holds, its last token their target, which a token budget divides
        into rows (`TokenGeometry`)."""
        return self.seq_len - 1

    def __post_init__(self) -> None:
        if self.policy != "concat" and self.overlap:
            raise ValueError(f"a {self.policy} pack cuts no document, so no cut overlaps; cut a long "
                             "document before it with Chunks(overlap=...)")
        if not 0 <= self.overlap < self.seq_len:
            raise ValueError(f"a cut overlaps by 0 to {self.seq_len - 1} tokens of a {self.seq_len}-token "
                             f"window, not {self.overlap}")
        if self.segments is not None and self.segments < 1:
            raise ValueError(f"a window holds at least one document, not {self.segments}")


@dataclasses.dataclass(frozen=True)
class Windows:
    seq_len: int
    stride: int | None = None
    fields: tuple[str, ...] = TOKEN_FIELDS

    def declared(self, facts: Mapping[str, object]) -> Mapping[str, object]:
        """Windows of `seq_len` inputs and their targets along `fields`."""
        from dew.data.facts import windowed

        return windowed(facts, self.seq_len, self.fields, packed=False)

    @property
    def max_length(self) -> int:
        """The inputs each window holds, which a token budget divides into rows (`TokenGeometry`)."""
        return self.seq_len

    def __post_init__(self) -> None:
        if self.seq_len < 1 or (self.stride is not None and self.stride < 1) or not self.fields:
            raise ValueError("causal windows need fields and positive lengths and strides")


@dataclasses.dataclass(frozen=True)
class TokenSplit:
    fraction: float
    held: bool
    fields: tuple[str, ...] = TOKEN_FIELDS

    def __post_init__(self) -> None:
        if not 0 <= self.fraction < 1:
            raise ValueError("token holdout fraction must be in [0, 1)")


@dataclasses.dataclass(frozen=True)
class Prefetch:
    buffer: int = PREFETCH


@dataclasses.dataclass(frozen=True)
class Workers:
    count: int
    buffer: int = WORKER_BUFFER

    def shared(self, weights: Sequence[float], index: int, capacities: Sequence[int | None] = ()) -> Workers:
        """The workers the `index`th corpus reads in, of these shared by corpora read at `weights` (a
        mixture's draw weights; equal for phases or a concatenation), each at this buffer (`allocation`)."""
        return Workers(allocation(self.count, tuple(weights), tuple(capacities))[index], self.buffer)


@functools.lru_cache(maxsize=256)
def allocation(count: int, weights: tuple[float, ...], capacities: tuple[int | None, ...] = ()
               ) -> tuple[int, ...]:
    """Share the pool by largest remainder in corpus order, giving each drawn corpus a worker when
    possible. Capacity is the number of whole shards a reader can deal; a capped corpus's excess goes
    to the heaviest members with room. A member with no worker reads in the parent."""
    drawn = [i for i, weight in enumerate(weights) if weight > 0]
    held = [0] * len(weights)
    if count < len(drawn):
        for i in sorted(drawn, key=weights.__getitem__, reverse=True)[:count]:
            held[i] = 1
    else:
        largest = max(weights)
        scaled = [weight / largest for weight in weights]
        total = sum(scaled)
        shares = [count * value / total for value in scaled]
        held = [math.floor(value) for value in shares]
        for i in sorted(drawn, key=lambda i: held[i] - shares[i])[:count - sum(held)]:
            held[i] += 1
        for i in drawn:
            if not held[i]:
                held[max(drawn, key=held.__getitem__)] -= 1
                held[i] = 1
    spare = 0
    for i, cap in zip(range(len(held)), capacities, strict=False):
        if cap is not None and held[i] > cap:
            spare += held[i] - cap
            held[i] = cap
    if spare:
        for i in sorted(drawn, key=weights.__getitem__, reverse=True):
            limit = capacities[i] if i < len(capacities) else None
            room = spare if limit is None else min(spare, limit - held[i])
            held[i] += room
            spare -= room
            if not spare:
                break
    return tuple(held)


@dataclasses.dataclass(frozen=True)
class Limit:
    count: int
    passes: int | None = None
    """Where set, the limit is that many passes over the rows reaching it, which a memory read that holds
    them counts as it holds them and sets `count` to (`dew.data.materialize`): a run of epochs's bound
    (`dew.data.bounds._bounded`), the stages the read ran stating the count it resolved to."""

    def __repr__(self) -> str:
        # A limit of a count is recorded as it always was, in a saved plan's order among them.
        return f"Limit(count={self.count})" if self.passes is None else (
            f"Limit(count={self.count}, passes={self.passes})")


class DeviceStep:
    """A step over the training batch that runs inside the compiled training
    step, on the accelerator, rather than in the reader: pure and traceable,
    a batch of arrays in and out, its randomness only from per-record key
    fields (`images.AugmentationKey`), so its draws are the same at any
    split, microbatch or pool size and on resume. The reader leaves the fields
    it reads in the batch it delivers (`Loader.device`)."""

    def __call__(self, batch: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
        raise NotImplementedError

    @staticmethod
    def identity_of(steps: Sequence[DeviceStep]) -> tuple[int, ...]:
        """What tells a phase's device steps apart, the one rule every program keyed by them reads (a trace's,
        `dew.training.compiler`; a phase's passes, `dew.training.phase_passes.PhasePasses.devices`): each
        step's object, as a program that runs them is kept by (`Objective.program`'s `holds`), since a step
        is compared by no value of its own."""
        return tuple(map(id, steps))


@dataclasses.dataclass(frozen=True)
class MapBatch:
    step: HostStep | DeviceStep
    identity: str | None = None


@runtime_checkable
class Cached(Protocol):
    """What a cache stage fills and reads, a `dew.data.cache.Cache`, or the published generation
    it stands in for, a `dew.data.generation.Generation`: each says where it lives and which rows
    a plan reads from it."""

    @property
    def url(self) -> str: ...

    def reference(self, manifest: DependencyManifest, /) -> str: ...


@dataclasses.dataclass(frozen=True)
class Artifact:
    cache: Cached
    automatic: bool = False
    """Whether the compiler placed it (`dew.data.compile._automatic`) rather than the chain: it holds
    the records its prefix makes, so a run reads the same records with or without it and its plan
    names none (`dew.data.cache.automatic_root`)."""


type Stage = (
    Map
    | RandomMap
    | MapWithIndex
    | Filter
    | FlatMap
    | Shuffle
    | Repeat
    | Slice
    | Interleave
    | BatchStage
    | Pack
    | Prefetch
    | Workers
    | Limit
    | MapBatch
    | Artifact
    | Windows
    | Configured
    | TokenSplit
    | TokenBudget
    | Native
    | Batched
)

type Step = (
    RecordStep
    | RandomStep
    | ExpandStep
    | HostStep
    | DeviceStep
    | ColumnStep
    | Callable[[int, Batch], Batch | Rejected]
    | Callable[[Batch], bool]
    | Callable[[pygrain.MapDataset | pygrain.IterDataset], pygrain.MapDataset | pygrain.IterDataset]
    | Callable[[Mapping[str, object]], RecordStep | pygrain.RandomMapTransform | Expansion]
)
"""What a stage runs and its identity names (`dew.data.plan.StepIdentity`): a record, random,
indexed, expanding, batch or column step, a predicate, a Grain function or a configured step's
factory."""


@dataclasses.dataclass(frozen=True)
class Runs:
    """What a stage runs (`runs`): its callable, the identity written for it, the configured step it was
    bound from, and how many values its read hands it, by position and none by name: a row, a batch or a
    dataset, and beside a row its generator or its place. The one description its plan identity, its cache
    keyability and `show` read."""

    step: Step
    identity: str | None = None
    configured: Bound | None = None
    handed: int = 1


def runs(stage: Stage) -> Runs | None:
    """What `stage` runs, None for a stage that runs no step of its own (an order, a batch, a cache)."""
    if isinstance(stage, Configured):
        return Runs(stage.factory)
    if isinstance(stage, (Map, RandomMap, FlatMap)):
        return Runs(stage.step, stage.identity, stage.configured, 2 if isinstance(stage, RandomMap) else 1)
    if isinstance(stage, (MapWithIndex, MapBatch, Batched)):
        return Runs(stage.step, stage.identity, handed=2 if isinstance(stage, MapWithIndex) else 1)
    if isinstance(stage, Filter):
        return Runs(stage.predicate, stage.identity)
    if isinstance(stage, Native):
        return Runs(stage.function, stage.identity)
    return None


@dataclasses.dataclass(frozen=True)
class Mixture:
    pipelines: tuple[Pipeline, ...]
    weights: tuple[float, ...]
    tokens: Callable[[Batch], int] | None = None
    seed: int | None = dataclasses.field(default=None, metadata={ADDED: True})
    """The seed whose permutation of each window's corpus choices the mix reads in (`Proportions`):
    None reads Grain's schedule, the same every window in the members' order."""

    def __post_init__(self) -> None:
        if not self.pipelines:
            raise ValueError("mix needs at least one dataset")
        if len(self.weights) != len(self.pipelines):
            raise ValueError(f"mix has {len(self.pipelines)} datasets and {len(self.weights)} weights")
        if any(not math.isfinite(weight) or weight <= 0 for weight in self.weights):
            raise ValueError("mix weights must be finite and positive")


@dataclasses.dataclass(frozen=True)
class Phases:
    """Pipelines a run reads one after another, each to its end (`ends`), each in batches of its own: a
    phase's end on the step clock is the records of the phases before it and its own steps in its own
    rows, and a phase of another batch than the one before it begins where an update does
    (`dew.data.dataset.PhasedStream`; rows 3940, 4812)."""

    pipelines: tuple[Pipeline, ...]
    ends: tuple[int | None, ...]
    """Where each phase ends, as `clock` counts them: at the training step it names (`phases`), or at
    the run's committed tokens (`Tokens`, `phases`). The last runs on (None); on the token clock it may end
    instead, where the data ends."""
    clock: Literal["steps", "tokens"] = "steps"

    def __post_init__(self) -> None:
        if len(self.pipelines) != len(self.ends):
            raise ValueError(f"phases need one end per pipeline: {len(self.pipelines)} pipelines and "
                             f"{len(self.ends)} ends")
        if self.clock == "steps":
            phase_ends(self.ends, "step")
        else:
            phase_ends(self.ends if self.ends[-1] is None else (*self.ends, None), "token")


@dataclasses.dataclass(frozen=True)
class Concatenated:
    """Datasets with steps of their own read one after another, each to its end, as one corpus (`concat`):
    its rows are its members' joined in their order, each member's as its own steps make them, and the
    steps written after it read the join. A member ends (one that reads on without end is refused, which
    the members after it would never follow), a training read repeats the join where a store's rows
    would repeat, and a place in it is a place in the join: a phase that reads it on continues the join.
    Stores alone are joined as one store (`dew.data.sources.concatenate.Concatenate`)."""

    pipelines: tuple[Pipeline, ...]

    def __post_init__(self) -> None:
        if not self.pipelines:
            raise ValueError("concat needs at least one dataset")


Combined = Mixture | Phases | Concatenated
"""What a chain reads in place of a store: other chains, mixed, read in phases or joined. The one name a
chain's source is asked by whether it reads a store."""


def children(pipeline: Pipeline) -> tuple[Pipeline, ...]:
    """The chains `pipeline`'s mixture, phases or concatenation read, none where it reads a store."""
    source = pipeline.source
    return source.pipelines if isinstance(source, Combined) else ()


def chains(pipeline: Pipeline) -> Iterator[Pipeline]:
    """Every chain of `pipeline`'s tree, children first: each corpus under its mixtures, phases and
    concatenations, then the chain that combines them, and `pipeline` last."""
    for child in children(pipeline):
        yield from chains(child)
    yield pipeline


def with_children(pipeline: Pipeline, rewrite: Callable[[Pipeline], Pipeline]) -> Pipeline:
    """`pipeline` with each chain it combines (`Combined`) rewritten by `rewrite`; `pipeline` itself
    where it reads a store, or `rewrite` leaves every chain as it was."""
    source = pipeline.source
    if not isinstance(source, Combined):
        return pipeline
    rewritten = tuple(rewrite(child) for child in source.pipelines)
    if all(now is was for now, was in zip(rewritten, source.pipelines, strict=True)):
        return pipeline
    return dataclasses.replace(pipeline, source=dataclasses.replace(source, pipelines=rewritten))


def with_stores(pipeline: Pipeline, store: Callable[[Source], Source]) -> Pipeline:
    """`pipeline` with each store under the chains it combines read through `store`, every step as it
    was."""
    if isinstance(pipeline.source, Combined):
        return with_children(pipeline, functools.partial(with_stores, store=store))
    source = store(pipeline.source)
    return pipeline if source is pipeline.source else dataclasses.replace(pipeline, source=source)


class Dataset:
    """Records a run reads: a store (`Files`, `Hub`, `TFDS`, `Memory`,
    `Torch`), or a store with the steps the verbs added, in the order they
    are written. A dataset never changes; every verb returns a new one.
    `Trainer.fit` and `iterate` lower it to Grain.

    The verb shows the cardinality: `map` is one record to one, `random_map`
    one to one with a generator, `filter` one to none or one, `flat_map`
    one to many; dataset-level stages, such as `text.pack`, are functions
    of a dataset applied with `pipe`. The compiler takes each stage where it
    stands or refuses it before a reader opens.
    """

    @property
    def phase_count(self) -> int:
        """The phases a run reads this dataset in: its `Phases`' pipelines (`phases`), one for a
        dataset read whole."""
        source = self._chain().source
        return len(source.pipelines) if isinstance(source, Phases) else 1

    def _then(self, *stages: Stage) -> Pipeline:
        """This dataset with `stages` after its own."""
        chain = self._chain()
        return dataclasses.replace(chain, stages=(*chain.stages, *stages))

    def _chain(self) -> Pipeline:
        """This dataset as a store and its stages, a store's being none."""
        from dew.data.sources.base import Source

        if not isinstance(self, Source):
            raise TypeError(f"{type(self).__name__} is a Dataset that is neither a store nor a chain")
        return Pipeline(self)

    def holdout(self, fraction: float | None = None, *, key: str | None = None, records: int | None = None,
                split: str | tuple[str, ...] | None = None, tokens: float | None = None,
                fields: tuple[str, ...] = TOKEN_FIELDS, **named: float) -> tuple[Dataset, ...]:
        """This dataset split into the records a run trains on and the ones it
        scores, with the steps it has replayed on each, so hold out before
        preparing.

        `holdout(0.01)` returns (train, held), and `holdout(val=0.0005,
        test=0.0005)` the remainder and one dataset per name, in order: a
        record goes to the part its identity hashes into, the same in every
        run, on every machine and after every resume. `key` names the field
        that identifies a document (an id or a url), so its versions and
        chunks land together; without one, a record's identity is its whole
        content. `records=n` holds out the first n records, and
        `split="validation"` the store's own split, or
        `split=("validation", "test")` each of them, in order, after the
        records the store reads by default. `tokens=0.01` holds out the first
        hundredth of the tokens of the order the steps so far read, cutting at
        most one document in two, so the parts are disjoint and together the
        corpus; it reads a finite indexed order, before any repeat, and cuts the
        per-token `fields` together, counting the first.
        """
        if tokens is not None:
            if fraction is not None or key is not None or records is not None or split is not None or named:
                raise ValueError("holdout(tokens=) holds out a share of the tokens alone")
            chain = self._chain()
            return (chain._then(TokenSplit(tokens, held=False, fields=fields)),
                    chain._then(TokenSplit(tokens, held=True, fields=fields)))
        from dew.data.holdout import holdout

        return holdout(self, fraction, key=key, records=records, split=split, **named)

    def facts(self) -> Mapping[str, object]:
        """What this dataset's records are, read without opening a reader: the facts its stores
        state (a token store's tokenizer and vocabulary), then what each step makes of them in
        order: `fields`, each field's shape a record holds; `seq_len` and `packed` for token rows;
        `tokenizer`, `vocab_size`; `batch` once batched. A step that changes records and doesn't
        say how leaves their fields unknown."""
        from dew.data.facts import folded

        return folded(self._chain())

    def named(self, name: str) -> Pipeline:
        """This dataset under `name`, which its counts log under in a mix."""
        chain = self._chain()
        return dataclasses.replace(chain, name=name)

    def pipe[**Options](self, stages: Callable[Concatenate[Dataset, Options], Dataset],
                        *args: Options.args, **kwargs: Options.kwargs) -> Dataset:
        """`stages(self, *args, **kwargs)`: a dataset-level stage, such as `text.pack`. The chain
        it returns keeps the call beside the stages it made (`Piped`), which a run's record writes
        in their place (`dew.data.records`)."""
        before = self._chain()
        after = stages(self, *args, **kwargs)
        if not isinstance(after, Pipeline):
            return after
        called = Piped(stages, args, tuple(kwargs.items()), len(before.stages), len(after.stages))
        kept = tuple(entry for entry in after.piped if entry.end <= len(after.stages))
        if after.source is before.source and len(after.stages) >= len(before.stages) and all(
                made is had for made, had in zip(after.stages, before.stages, strict=False)):
            # The call extends its input: what the input kept still stands, and the call covers the rest.
            inherited = tuple(entry for entry in before.piped if all(entry is not other for other in kept))
            return dataclasses.replace(after, piped=(*inherited, *kept, called))
        # The call made another store of its input: it stands for its input and all it made.
        return dataclasses.replace(after, piped=(*kept, dataclasses.replace(called, start=0, input=before)))

    def map(self, *steps: RecordStep | Configured | HostStep, batched: bool = False, batch_size: int = 1000,
            identity: str | None = None, pool: PoolKind | None = None) -> Pipeline:
        """One record to one: each step returns its record's replacement. A
        step that drops records (returns `Rejected`) goes through `filter_map`.

        With `batched`, a step reads `batch_size` records at a time as a dict
        of columns, each a list, and returns columns of as many rows, which
        replace or join the record's own (Hugging Face's `map(batched=True)`).
        After `batch`, a step reads each training batch on the host.

        With `pool`, a record step runs on a pool of its own, several records at
        once, delivered in their order (data.md §10): `"threads"` for a step that
        waits on IO, `"processes"` for one that holds the CPU (its step must pickle).
        """
        if pool is not None and (batched or self.batched):
            raise ValueError("pool= runs a record step on a pool of its own; a batched step or one after "
                             "batch runs where its read runs")
        if self.batched:
            if batched:
                raise ValueError("after batch, map already reads the training batch")
            hosts = [step for step in steps if _host(step)]
            if len(hosts) < len(steps):
                raise TypeError("after batch, map takes functions of the training batch that keep every row")
            # A device step runs in the compiled training step, after every host step the reader runs:
            # a host step written after one would read what it had not yet made. The objective's own
            # batch steps read the fields it leaves alone, and attach after it (`compile`).
            written = [stage.step for stage in self._chain().stages if isinstance(stage, MapBatch)] + hosts
            first = next((index for index, step in enumerate(written) if isinstance(step, DeviceStep)), None)
            if first is not None and not all(isinstance(step, DeviceStep) for step in written[first:]):
                raise ValueError(f"{type(written[first]).__name__} runs in the compiled training step, after "
                                 "every host step of the batch; map the host steps before it")
            return self._then(*(MapBatch(step, identity) for step in hosts))
        if batched:
            return self._then(*(Batched(step, batch_size, identity) for step in _columns(steps)))
        for step in steps:
            if isinstance(step, pygrain.RandomMapTransform):
                raise TypeError(f"{_named_step(step)} draws from a generator; apply it with random_map")
            if not isinstance(step, Configured) and _declares_rejects(step):
                raise TypeError(f"{_named_step(step)} drops records; apply it with filter_map")
        _pooled(steps, pool)
        return self._then(*(step if isinstance(step, Configured) else Map(step, identity, pool=pool)
                            for step in steps))

    def random_map(self, *steps: RandomStep, identity: str | None = None) -> Pipeline:
        """One record to one, each step drawing from the record's generator
        (`fn(record, rng)` or a `grain.RandomMapTransform`). A draw is keyed by
        the record's place in the run's order, its epoch included: the same in
        every read mode and reader for one order, and on resume; a different
        shuffle draws differently, and a read cut per share (one that drops
        records, or a streamed one) keys it by the record's place in its share,
        counted on through every pass of a repeat, written or the read's own
        (`dew.data.plan.STREAM_DRAWS`)."""
        for step in steps:
            if _declares_rejects(step):
                raise TypeError(f"{_named_step(step)} drops records; apply it with random_filter_map")
        return self._then(*(RandomMap(step, identity) for step in steps))

    def filter_map(self, *steps: RecordStep, identity: str | None = None,
                   pool: PoolKind | None = None) -> Pipeline:
        """One record to none or one: each step returns its record's
        replacement or `Rejected(reason)`, which drops it, counted by reason
        in the reader's checkpointed counts, as `images.fetch` and
        `images.DecodeImage` do. `pool` runs it on a pool of its own (`map`)."""
        for step in steps:
            if isinstance(step, pygrain.RandomMapTransform):
                raise TypeError(f"{_named_step(step)} draws from a generator; "
                                "apply it with random_filter_map")
        _pooled(steps, pool)
        return self._then(*(Map(step, identity, rejects=True, pool=pool) for step in steps))

    def random_filter_map(self, *steps: RandomStep, identity: str | None = None) -> Pipeline:
        """One record to none or one, each step drawing from the record's
        generator (`fn(record, rng)` or a `grain.RandomMapTransform`) and
        returning its record's replacement or `Rejected(reason)`, which drops
        it, counted by reason, as `video.PickClip` drops a clip shorter than
        its window. Its draws are keyed as `random_map`'s are, by the record's
        place in the run's order."""
        return self._then(*(RandomMap(step, identity, rejects=True) for step in steps))

    def map_with_index(
        self, step: Callable[[int, Batch], Batch | Rejected], *, identity: str | None = None
    ) -> Pipeline:
        """Map each row with its position in its source, as the read numbers it.

        That is the index of an indexed source, the rows of the earlier shards
        plus the row's place in its own for a streamed source, and a cache's
        input index. A filter keeps it, so a rejected row leaves a gap, a
        flat_map's outputs share their input's, and shuffles, repeats and
        slices carry it with the row, so it is the same in every read, under
        a cache, on resume and at any share or worker count. A row built from
        several (after pack, windows, group or batch) has no single source
        position. A mix or concatenation names each member's positions in its
        own namespace. Member windows count by their place in a globally
        formed layout; number source rows before a per-share layout. A step that
        drops rows says so with `rejects = True` and returns `Rejected(reason)`.
        """
        return self._then(MapWithIndex(step, identity, _declares_rejects(step)))

    def filter(
        self, predicate: Callable[[Batch], bool], *, reason: str | None = None, identity: str | None = None
    ) -> Pipeline:
        """Keep the records `predicate` accepts; the rest are counted under
        `reason`, by default the predicate's own (`images.MinSide`'s "too_small")."""
        return self._then(Filter(predicate, reason or _reason(predicate), identity))

    def flat_map(self, step: ExpandStep | ColumnStep, *, batched: bool = False,
                 batch_size: int = 1000, identity: str | None = None,
                 pool: PoolKind | None = None) -> Pipeline:
        """One record to any number: the step returns a record's records. With
        `batched`, it reads `batch_size` records at a time as a dict of columns
        and returns columns of any length, the records that replace them.
        `pool` runs a record step on a pool of its own (`map`)."""
        if pool is not None and batched:
            raise ValueError("pool= runs a record step on a pool of its own; a batched step runs where its "
                             "read runs")
        if batched:
            (columns,) = _columns((step,))
            return self._then(Batched(columns, batch_size, identity, same_rows=False))
        if not _expands(step):
            raise TypeError(f"{_named_step(step)} is not a record expansion function or transform")
        _pooled((step,), pool)
        return self._then(FlatMap(step, identity, pool=pool))

    @property
    def batched(self) -> bool:
        """Whether this chain has made its training batch, after which `map` reads batches."""
        return isinstance(self, Pipeline) and self.batch_at < len(self.stages)

    def shuffle(
        self, seed: int = 0, *, window: int | None = None, block_shards: int | None = None,
        streamed: int | None = None,
    ) -> Pipeline:
        """The records in an order drawn from `seed`: whole, within a `window` of records, or by blocks of
        `block_shards` physical shards; or whole where the read is indexed and within `streamed` records
        where it streams, as the read the run takes decides. The seed is 0 where none is given, where Grain
        derives an unseeded shuffle from its pipeline's seed (`ds.seed`), in Dew the run's
        (`compile(seed=)`): this stage's
        order is the chain's own, the one every run of the chain reads and its saved plan names, so a run's
        seed changes neither it nor what a resume reads by it. What the run's seed does draw are its random
        steps and the order a streamed read deals its physical shards in (`dew.data.shards.streamed`)."""
        if sum(given is not None for given in (window, block_shards, streamed)) > 1:
            raise ValueError("shuffle uses a window, physical shard blocks or a streamed read's window, "
                             "one of them")
        if any(given is not None and given < 1 for given in (block_shards, streamed)):
            raise ValueError("block_shards and streamed are counts of at least one")
        return self._then(Shuffle(seed, window, block_shards, streamed))

    def repeat(self, epochs: int | None = None) -> Pipeline:
        return self._then(Repeat(epochs))

    def interleave(self, cycle_length: int = INTERLEAVE) -> Pipeline:
        return self._then(Interleave(cycle_length))

    def batch(
        self,
        size: int | None = None,
        *,
        tokens: int | None = None,
        drop_remainder: bool = DROP_REMAINDER,
        batch_fn: Callable[[Sequence[Batch]], Batch] | None = None,
        balance: WorkBalance | None = None,
    ) -> Pipeline:
        """Rows in batches of `size` rows, or of as many rows as hold `tokens` tokens; a batch of rows
        deals them among a step's microbatches by their work where `balance` says how (`WorkBalance`)."""
        if (size is None) == (tokens is None):
            raise ValueError("batch needs exactly one of row size or tokens")
        if tokens is not None:
            if balance is not None:
                raise ValueError("a balance deals a step's rows among its microbatches, and a token budget's "
                                 "batches hold no set count of rows; batch by size")
            return self._then(TokenBudget(tokens, drop_remainder, batch_fn))
        if size is None or size < 1:
            raise ValueError("batch size must be positive")
        return self._then(BatchStage(size, drop_remainder, batch_fn, balance))

    def pack(
        self,
        seq_len: int,
        *,
        fields: tuple[str, ...] = TOKEN_FIELDS,
        bins: int = PACK_BINS,
        policy: Literal["first-fit", "best-fit", "concat"] = PACK_POLICY,
        segments: int | None = None,
        along: tuple[tuple[str, int], ...] = (),
        overlap: int = 0,
    ) -> Pipeline:
        """Records laid end to end in rows of `seq_len` tokens: each row holds
        the per-token `fields` of the records it packs, each `along` field on
        an axis of its own, and at most `segments` records; a field that is
        one value a record has no place in a row of several and is left out.
        A concatenating pack's row starts again `overlap` tokens before a cut
        through a record (`Pack`)."""
        return self._then(Pack(seq_len, fields, bins, policy, segments, along, overlap))

    def windows(
        self, seq_len: int, *, stride: int | None = None, fields: tuple[str, ...] = TOKEN_FIELDS
    ) -> Pipeline:
        return self._then(Windows(seq_len, stride, fields))

    def prefetch(self, buffer: int = PREFETCH) -> Pipeline:
        return self._then(Prefetch(buffer))

    def workers(self, count: int, *, buffer: int = WORKER_BUFFER) -> Pipeline:
        return self._then(Workers(count, buffer))

    def take(self, count: int) -> Pipeline:
        return self._then(Limit(count))

    def cache(self, cache: str | Cached) -> Pipeline:
        """Fill `cache` with the deterministic record steps before it, or read a
        published `Generation` as the source in their place, with its published
        packing in place of a `pack` that follows."""
        from dew.data.cache import Cache

        return self._then(Artifact(Cache(cache) if isinstance(cache, str) else cache))

    def snapshot(self, url: str, *, format: Literal["array_record", "parquet"] | Writer = "array_record",
                 rows_per_shard: int = 100_000, deduplicate: NearDuplicates | None = None,
                 seed: int = 0) -> Mapping[str, object]:
        """Run this dataset once over every record and seal what it makes at
        `url`: immutable shards and their committed manifest, which
        `Files(url)` reads back, written as ArrayRecord, as Parquet or by a
        native writer (`dew.data.sinks.Writer`). A fetch's outcomes are sealed with it, and a random
        step's draws (`random_map`, a video's clips, say) drawn once under `seed`, which the manifest's
        metadata records, so a run that reads the snapshot resumes exactly. With `deduplicate`
        (`dew.data.text.NearDuplicates`, the `curation` extra), each group of
        near-duplicates in that one pass is sealed as one record, and the
        manifest's metadata records the rule, DataTrove's release and the
        records removed. Returns the manifest."""
        from dew.data.analysis import draws
        from dew.data.sinks import export, passed

        chain = self._chain()
        # The seed is the sealed rows' fact only where a step drew under it, anywhere in the chain's tree.
        drawn = {"seed": seed} if draws(chain) else {}

        def rows() -> Iterator[Batch]:
            # The pass opened once `export` has checked where and how it writes, as it opens a chain, and
            # closed however it ends, a row that fails to read among them.
            opened = passed(chain, seed)
            try:
                yield from opened
            finally:
                closed(opened)

        if deduplicate is None:
            return export(rows(), url, format=format, rows_per_shard=rows_per_shard, metadata=drawn or None)
        import tempfile
        from importlib.metadata import version

        from dew.data.sources import Files
        from dew.data.text import near_duplicates_removed

        # The one pass sealed first, so every later read of it reads the same records in one order,
        # whatever a fetch makes of them the next time.
        with tempfile.TemporaryDirectory(prefix="dew-deduplicate-") as sealed:
            # A pass that kept no record seals none, and has none to deduplicate.
            if export(rows(), sealed, format="array_record", rows_per_shard=rows_per_shard)["rows"]:
                kept, removed = near_duplicates_removed(lambda: passed(Files(sealed)), deduplicate)
            else:
                kept, removed = iter(()), 0
            rule = {**dataclasses.asdict(deduplicate), "datatrove": version("datatrove"), "removed": removed}
            return export(kept, url, format=format, rows_per_shard=rows_per_shard,
                          metadata={"near_duplicates": rule, **drawn})

    def rename_columns(self, names: Mapping[str, str]) -> Pipeline:
        """Each record with its fields renamed, as `rename_columns({"txt": "caption"})`."""
        from dew.data.steps.generic import Fields

        moves = tuple(names.items())
        return self.map(Fields(rename=moves, bookkeeping=True),
                        identity=f"dew.rename_columns:{sorted(moves)}")

    def select_columns(self, *names: str) -> Pipeline:
        """Each record with the fields `names` alone."""
        from dew.data.steps.generic import Fields

        return self.map(Fields(names, bookkeeping=True), identity=f"dew.select_columns:{list(names)}")

    def remove_columns(self, *names: str) -> Pipeline:
        """Each record without the fields `names`."""
        from dew.data.steps.generic import Fields

        return self.map(Fields(remove=names, bookkeeping=True), identity=f"dew.remove_columns:{list(names)}")

    def grain(self, function: Callable[[pygrain.MapDataset | pygrain.IterDataset],
                                            pygrain.MapDataset | pygrain.IterDataset],
                   *, identity: str | None = None) -> Pipeline:
        """`function` of the Grain dataset this chain makes, for a Grain
        operation Dew does not name (`zip`, Grain's own interleave,
        `FlatMapMapDataset`). The chain after it is read per share and
        checkpoints through Grain's own state; `identity` names it in a run's
        plan, its code and closure by default."""
        return self._then(Native(function, identity))

    def stats(self, records: int = 1000) -> dict[str, float]:
        """The counts a run logs from a fresh, lazy pass over at most `records` accepted records:
        the rows delivered and the drops by reason (`dew.data.mixing.CorpusCounts`), the rows the
        pass read a second once its reader was open (`data/records_per_second`: the loading
        settings default to none, while workers or prefetching the chain writes run as written),
        and for token rows, under "text", the tokens they hold (`data/tokens`) and the share of
        their places that pad a row (`data/padding`)."""
        from dew._records import record
        from dew.data.compile import _diagnostic
        from dew.data.mixing import data_metrics, state_counts

        chain = self._chain()
        if chain.batched:
            raise ValueError("stats counts records; take them before the batch")
        if records < 0:
            raise ValueError("stats records must be nonnegative")
        if records == 0:
            return {}
        reader = _diagnostic(chain, records=records)
        rows = places = padding = 0
        started = time.perf_counter()
        try:
            for batch in reader:
                rows += 1
                held, padded = _token_places(batch)
                places, padding = places + held, padding + padded
            seconds = time.perf_counter() - started
            metrics = data_metrics(state_counts(record(reader.get_state(), "diagnostic state")).values())
        finally:
            reader.close()
        metrics["data/records_per_second"] = rows / seconds if seconds > 0 else math.inf
        if places:
            metrics["data/tokens"] = places - padding
            metrics["data/padding"] = padding / places
        return metrics

    def read(self, mode: Read) -> Pipeline:
        """Read the stores this way, rather than as they prefer: "memory" holds
        every record and runs the deterministic steps once, "indexed" reads by
        index, "streamed" reads shards in order."""
        chain = self._chain()
        return dataclasses.replace(chain, mode=mode)

    def elastic(self) -> Pipeline:
        """Read it for training so a run resumes on any number of readers that splits its batch, as
        a global order does, where its own order is read per share (a stream, or steps that drop,
        expand, pack or draw). Every reader reads the order one reader reads, through its last step
        that is not a map of each record alone, and keeps every count-th row of each batch, its
        share; the maps written after that step run on its own rows alone, on its read threads. So
        its rows are a one-reader run's, and its position, the same on every reader, resumes on any
        count, as HF's `split_dataset_by_node` reads a stream on every node; each reader reads the
        steps before those maps over every record. Its loading workers read its inputs in their
        order, by index or each reading the whole stream and keeping its groups
        (`dew.data.elastic_order`), so their count is no part of its position either."""
        return dataclasses.replace(self._chain(), _elastic=True)

    def loading(self, loading: Loading) -> Pipeline:
        """Read with these workers, threads and buffers (`Loading`), rather than the measured
        defaults, recorded with the chain: the one owner of how the chain loads, as `workers` and
        `prefetch` are stages of it where they stand."""
        return dataclasses.replace(self._chain(), _loading=loading)

    def __iter__(self) -> Iterator[Batch]:
        """This dataset's records, or its batches where it batches: one pass,
        or the passes its `repeat` asks for, with training's random draws
        (`for record in dataset`)."""
        from dew.batch import VALID_ROWS
        from dew.data.compile import _batch_steps, _diagnostic
        from dew.data.dataset import take_batch

        chain = self._chain()
        batched = chain.batched
        # Device steps run here, on the batches read, as the compiled training step runs them.
        _, device = _batch_steps(chain)
        chain = dataclasses.replace(chain, stages=tuple(
            stage for stage in chain.stages
            if not (isinstance(stage, MapBatch) and isinstance(stage.step, DeviceStep))))
        reader = _diagnostic(chain)
        try:
            for batch in reader:
                for step in device:
                    batch = step(batch)
                yield batch if batched else take_batch(
                    {name: value for name, value in batch.items() if name != VALID_ROWS}, 0)
        finally:
            reader.close()

    def show(self, count: int = 8) -> None:
        """Print the chain, each verb and step a preset or function expanded to in order, then
        its first `count` records."""
        from dew.data.show import shown

        shown(self._chain(), itertools.islice(self, count))


@dataclasses.dataclass(frozen=True)
class Piped:
    """A call of `Dataset.pipe` and what it made: `function(input, *args, **settings)` made the
    stages `start` to `end` of the chain that keeps it, or, where it made another store of its
    input (a token store's windows), the store and the stages to `end` from `input`."""

    function: Callable[..., Dataset]
    args: tuple[object, ...]
    settings: tuple[tuple[str, object], ...]
    start: int
    end: int
    input: Pipeline | None = None


@dataclasses.dataclass(frozen=True)
class Pipeline(Dataset):
    """A dataset's store and the stages its verbs added; what every verb returns."""

    source: Source | Combined
    stages: tuple[Stage, ...] = ()
    name: str | None = None
    mode: Read | None = None
    _loading: Loading | None = None
    _elastic: bool = False
    """Whether a training run reads it elastically (`Dataset.elastic`)."""
    piped: tuple[Piped, ...] = dataclasses.field(default=(), compare=False, repr=False)
    """The calls of `pipe` that made its stages (`Piped`), outermost last, which a run's record writes. No
    plan's identity holds them."""

    @functools.cached_property
    def _batching(self) -> tuple[int, BatchStage | TokenBudget | None]:
        return next(((at, s) for at, s in enumerate(self.stages) if isinstance(s, (BatchStage, TokenBudget))),
                    (len(self.stages), None))

    @property
    def batch_at(self) -> int:
        return self._batching[0]

    @property
    def batching(self) -> BatchStage | TokenBudget | None:
        return self._batching[1]

    @property
    def fixed_batch(self) -> BatchStage:
        """The batch of a prepared, batched chain, after token budgets have been resolved."""
        stage = self.batching
        if not isinstance(stage, BatchStage):
            raise ValueError("this read needs a resolved batch of rows")
        return stage

    @functools.cached_property
    def after_batch(self) -> tuple[int, ...]:
        return tuple(range(self.batch_at + 1, len(self.stages)))

    @functools.cached_property
    def repeat_at(self) -> int | None:
        """Where a corpus starts its next pass, if it repeats."""
        return next((at for at, stage in enumerate(self.stages) if isinstance(stage, Repeat)), None)

    @property
    def writes_workers(self) -> bool:
        """Whether it writes its workers (`.workers(n)`), which no run's step keeps
        (`dew.data.Loading.kept_up`)."""
        return any(isinstance(stage, Workers) for stage in self.stages)

    def readers(self, pool: int) -> int:
        """The processes reading its records beside one another: the workers each of its chains writes
        (`.workers(n)`) and `pool`, its loading's, where it writes none itself; else this process alone."""
        written = sum(stage.count for chain in chains(self) for stage in chain.stages
                      if isinstance(stage, Workers))
        return max(1, written + (0 if self.writes_workers else pool))

    def _chain(self) -> Pipeline:
        return self


def concat(datasets: Sequence[Dataset]) -> Pipeline:
    """The records of `datasets` read one after another, as one dataset: each dataset's rows as its own
    steps make them, to its end, then the next's (`Concatenated`); stores alone are joined as one store
    (`Concatenate`), read by index as a store is."""
    from dew.data.sources.base import Source
    from dew.data.sources.concatenate import Concatenate

    stores = tuple(dataset for dataset in datasets if isinstance(dataset, Source))
    if len(stores) == len(datasets):
        return Pipeline(Concatenate(stores))
    return Pipeline(Concatenated(tuple(dataset._chain() for dataset in datasets)))


def _token_places(batch: Batch) -> tuple[int, int]:
    """The places a batch's token rows under "text" hold, and those of them that pad a row, as a
    model reads them (`dew.layout.real_slots`): segment 0 of a packed row and the places its
    validity marks invalid, in its `text_coordinates` or in stored `text_segment_ids` and
    `text_attention_mask`; none where it holds no token ids."""
    tokens = batch.get("text")
    if not isinstance(tokens, np.ndarray) or tokens.dtype.kind not in "iu":
        return 0, 0
    from dew.layout import real_slots, token_fields

    real = real_slots(token_fields(batch, "text"), tokens.shape, xp=np)
    return int(tokens.size), int(tokens.size - np.count_nonzero(real))


def mix(datasets: Sequence[Dataset], weights: Sequence[float] | None = None, *,
        by: Literal["records", "tokens"] = "records", field: str = "text",
        seed: int | None = None) -> Pipeline:
    """`datasets` read together, each filling its share of a step, as Grain's
    `mix`: `weights` are the shares, equal by default, counted in records,
    or with `by="tokens"` in the valid target tokens of each member's `field`.
    Each member logs under its name, its store's by default (`Dataset.named`).
    Counted in records, the mix reads its members in Grain's schedule, which every window of
    the mix (its proportions' sum of positions) repeats in the members' order; a `seed`
    permutes each window's choices by a permutation of its own, every window still holding
    each member at its share (`dew.data.mixing.Proportions`)."""
    tokens = None
    if by == "tokens":
        from dew.data.steps.text import ValidTargets

        tokens = ValidTargets(field)
    elif by != "records":
        raise ValueError(f"mix weighs records or tokens, not {by!r}")
    if tokens is not None and seed is not None:
        raise ValueError("a mix by tokens reads the member furthest below its share next, which no seed "
                         "orders; seed a mix by records")
    shares = (1.0,) * len(datasets) if weights is None else tuple(float(weight) for weight in weights)
    chains = tuple(dataset._chain() for dataset in datasets)
    return Pipeline(Mixture(chains, shares, tokens, seed))


@dataclasses.dataclass(frozen=True)
class Steps:
    """A phase's end on the run's step clock: the training step it reads until (`Phase.until`)."""

    count: int


@dataclasses.dataclass(frozen=True)
class Tokens:
    """A phase's end on the run's committed-token clock, the clock `fit(tokens=)` counts: the valid target
    tokens the run's commits reach before the next phase reads (`Phase.until`)."""

    count: float


@dataclasses.dataclass(frozen=True)
class Phase:
    """One dataset of `phases`, read until the run reaches `until` on its clock, the steps it trains
    (`Steps`) or the tokens it commits (`Tokens`); the last phase's None reads until the run ends."""

    data: Dataset
    until: Steps | Tokens | None = None


def phases(*entries: Phase) -> Pipeline:
    """Datasets read one after another, each phase until the run reaches its end (`Phase.until`), the
    last until the run ends: on the step clock, each until the training step it names; on the
    committed-token clock, each until the run's commits reach its tokens, on every process alike, so a
    phase's last step may commit past them and one that a single step's commit passes reads nothing; a
    corpus that an earlier phase read continues from where it left it, and what the run had read ahead
    of a phase's end is not trained on. Every phase's end is on one clock, each past the one before it.
    Each phase is a whole chain, laid out and batched as it reads, each in its own batch (`Phases`)."""
    if not entries:
        raise ValueError("phases need at least one Phase(data, until)")
    ends = [entry.until for entry in entries]
    if any(end is None for end in ends[:-1]):
        raise ValueError("every phase but the last ends where the run reaches its Steps or Tokens")
    clocks = {type(end) for end in ends if end is not None}
    if len(clocks) > 1:
        raise ValueError("phases end on one clock, the steps a run trains or the tokens it commits; got both")
    counts = [None if end is None else end.count for end in ends]
    stated = [count for count in counts if count is not None]
    if any(not (math.isfinite(count) and count >= 1) for count in stated) or any(
            later <= earlier for earlier, later in itertools.pairwise(stated)):
        raise ValueError(f"each phase ends at a positive count past the one before it; got {counts}")
    tokens = clocks == {Tokens}
    until = tuple(None if count is None else int(count) for count in counts)
    return Pipeline(Phases(tuple(entry.data._chain() for entry in entries), until,
                           *(("tokens",) if tokens else ())))


type _ObjectiveStep = RecordStep | Expansion | Configured | MapWithIndex
"""A step an objective's records take (`ObjectiveData`): by record, expansion, configuration or position."""


@dataclasses.dataclass(frozen=True)
class ObjectiveData:
    train: tuple[_ObjectiveStep | pygrain.RandomMapTransform, ...] = ()
    evaluate: tuple[_ObjectiveStep, ...] = ()
    pack: Pack | None = None
    packed: tuple[RecordStep, ...] = ()
    train_batch: tuple[HostStep, ...] = ()
    evaluate_batch: tuple[HostStep, ...] = ()
    geometry: RecordStep | None = None
    """The rows the objective reads where a chain lays out none of its own, after its other record
    steps; rows a chain packs or cuts into windows (`Pack`, `Windows`) keep the length it gives them, as
    a schedule's stages each give theirs (`dew.data.compile.objective_steps`)."""


type _Step = RecordStep | RandomStep | HostStep | Configured | ExpandStep | ColumnStep


def record_stage(step: RecordStep | pygrain.RandomMapTransform | Expansion | MapWithIndex, *,
                 identity: str | None = None, configured: Bound | None = None
                 ) -> Map | RandomMap | FlatMap | MapWithIndex:
    """The stage a record step is applied by where no verb names it, from what the step says it is:
    an expansion's records (`FlatMap`), a generator's draws (`RandomMap`), or one record's
    replacement (`Map`), dropping records where it says it does (`rejects`); a stage by position
    (`MapWithIndex`) as it is. An objective's steps
    and a configured step's binding are read through it; a verb (`map`, `random_map`, `filter_map`,
    `random_filter_map`, `flat_map`) builds the stage its name states, which a step of another
    kind is refused."""
    if isinstance(step, MapWithIndex):
        return step
    if isinstance(step, Expansion):
        return FlatMap(step, identity, configured)
    if isinstance(step, pygrain.RandomMapTransform):
        return RandomMap(step, identity, _declares_rejects(step), configured)
    return Map(step, identity, _declares_rejects(step), configured)


def _named_step(step: _Step) -> str:
    if isinstance(step, types.FunctionType | types.MethodType | types.BuiltinFunctionType):
        return step.__qualname__
    return type(step).__name__


def _reason(predicate: Callable[[Batch], bool]) -> str:
    return predicate.reason if isinstance(predicate, Reasoned) else "filtered"


def _host(step: RecordStep | Configured | HostStep) -> TypeGuard[HostStep]:
    """Whether `step` can read a training batch: a function or a Grain map that
    neither drops rows nor waits on a source's facts."""
    return not isinstance(step, Configured | pygrain.RandomMapTransform) and not _declares_rejects(step)


def _columns(steps: Sequence[_Step]) -> list[ColumnStep]:
    """`steps` as functions of columns, refusing a record transform."""
    columns = [step for step in steps if _reads_columns(step)]
    if len(columns) < len(steps):
        raise TypeError("a batched step is a function of columns, not a record transform")
    return columns


def _reads_columns(step: _Step) -> TypeGuard[ColumnStep]:
    return callable(step) and not isinstance(
        step, pygrain.MapTransform | pygrain.RandomMapTransform | Configured | Expansion)


def _expands(step: ExpandStep | ColumnStep) -> TypeGuard[ExpandStep]:
    return isinstance(step, Expansion) or _reads_columns(step)


def _declares_rejects(step: _Step | Callable[[int, Batch], Batch | Rejected]) -> bool:
    """Whether `step` says it drops records, with a `rejects` flag (`images.fetch`, `images.DecodeImage`).
    A step that says nothing keeps every record, whatever its signature reads."""
    return isinstance(step, Rejecting) and bool(step.rejects)
