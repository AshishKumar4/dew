"""Where a data stream stopped, as the bytes a checkpoint stores.

A stream reports one of two kinds of position. A *global* one counts the
records the whole run has read: one number, the same on every process, with
no shard in it, over an order that is the same order at any process count.
A position two processes wrote is then where one process or four resume. A
*per-process* one is where one process's own shard stopped, which is what
grain reports for a pipeline whose windows are built out of a shard's own
records; only the count that wrote it can read it back.

`dew.checkpoints` decides whether a resume may change the process count, and
it holds the saved bytes without the iterator that wrote them, so which kind
a position is has to be readable from the bytes. A global one is dew's
envelope under one namespaced key; anything else, grain's own states
included, is a shard offset. This module is where the two layers agree on
that: `dew.data` writes the envelope and `dew.checkpoints` reads it.
"""

from __future__ import annotations

import base64
import dataclasses
import functools
import json
from collections.abc import Callable, Mapping

from dew._records import JSON, boolean, integer, json_value, listed, record, text

ENVELOPE = "dew_global_position"
"""The key a global position is written under.

Namespaced because a stream's state is any JSON object grain or a custom
source cares to report, and one of those must not be mistaken for dew's.
"""


PER_SHARE = ("a per-share read resumes only on the shares, workers and cycle length that saved it, so "
             "resume this checkpoint there. A new run resumes on any partition when it reads a global "
             "order: publish its filtered or packed prefix (with a terminal pack's plan) once, by "
             "`dew data publish` or `publish(chain, Cache(url))`, and read it by index with "
             "`.cache(generation)`; provisioning a source's index (`dew data provision`) lets it be read by "
             "index, which is global only where every later step keeps a global order (no filter, flat "
             "map, windows, online packing or workers before the batch); or read the chain elastically "
             "(`.elastic()`), which every reader reads whole and keeps its share of")
"""What a refusal of a per-share position on another topology tells its reader (docs/design/data.md §10,
the provisioned lowering)."""


STAGES = "every phase"
"""The rule a run of phases on the step clock stages its updates by, which a position this Dew writes records
(`Global.stages`, `dew.data.dataset.StepPhases`' envelope): every phase begins a stage, where an update
begins (`dew.data.staging.PhaseStaging`). A position that records none an earlier Dew wrote, which began one
only at a phase of other batch or device steps (row 15638)."""


@dataclasses.dataclass(frozen=True)
class Global:
    """`records` records of `order` have been read, by every process together.

    `order` describes the record order that count indexes into, as JSON, its
    sources among it (`unplaced`). The same
    offset into another corpus, another record count or another shuffle seed
    is another place, and nothing in the offset itself says which order it
    came from: grain's DataLoader compared the repr of its sampler and its
    source to catch that, and an elastic iterator's state is a bare offset.
    """

    records: int
    order: str
    completed: tuple[tuple[str, int], ...] = ()
    """The orders a phased run read before `order`, each with the global
    record count it ended at, oldest first; empty for a run of one order.
    `records` counts every record of the run, the completed phases' too."""

    plan: Mapping[str, object] | None = None
    tokens: tuple[int, ...] = ()
    """The committed tokens each phase of `completed` ended at, for a run on the committed-token clock
    (`dew.data.phases` on `Tokens`), which no record count of a phase states; empty on the record clock."""
    origin: int = 0
    """How many of `records` the current order's own reader had not read when it was opened: the run's
    count less its phase's start, less the order's own records, so a stream opened at its own start
    partway through a phase (a resume that starts its data again) keeps the run's count; 0 for one opened
    where its phase starts, as every stream opens but a restart's."""
    shifts: tuple[int, ...] = ()
    """The `origin` each phase of `completed` was opened past, a restart's, so a resume opens each where the
    run read it; empty where every one opened where its phase starts."""
    stages: str | None = STAGES
    """The rule the run staged its phases by, this Dew's (`STAGES`); None in a position an earlier Dew wrote
    (`decode`)."""

    @property
    def shifted(self) -> dict[int, int]:
        """The records a restart opened each phase's order's reader past, by phase: the completed phases'
        (`shifts`) and its own (`origin`), none for a phase read from its start."""
        held = [*enumerate(self.shifts), (len(self.completed), self.origin)]
        return {index: shift for index, shift in held if shift}


def encode(place: Global) -> bytes:
    """`place` as the bytes a checkpoint stores for it."""
    return json.dumps({ENVELOPE: dataclasses.asdict(place)}).encode()


class PlanChanged(ValueError):
    """A saved data position whose plan this read does not make again: each part that differs by name
    (`differs`: "version", "rules.mix", "derived.0/shards", "manifest.steps", "order.seed", "topology"),
    which a relaxed resume names where it starts the data again and an exact one refuses by
    (`dew.training.TrainerConfig.data_resume`); `dew.data.plan` names it."""

    def __init__(self, differs: tuple[str, ...], message: str):
        self.differs = differs
        super().__init__(message)


class MalformedPosition(ValueError):
    """A saved data position whose own cursor, the one Dew writes for its readers, lacks what every such
    cursor holds (a sequential pass's `place` and `rows`): a corrupt position, which no resume reads, relaxed
    or exact, never a plan or a version that changed (`PlanChanged`)."""


def decode(position: bytes) -> Global | None:
    """The global position `position` holds, or None when it is a shard offset.

    Anything that is not dew's envelope is a shard offset, including bytes
    that are not JSON at all: a stream may report its state as any bytes it
    likes, and only this envelope carries the promise that no shard is in it.
    """
    envelope = _enveloped(position, ENVELOPE)
    return None if envelope is None else _global(envelope)


def _global(envelope: dict) -> Global:
    """The global position `envelope` holds (`ENVELOPE`'s record), damaged ones refused."""
    fields = {"records", "order", "completed"}
    if fields - set(envelope):
        raise ValueError(
            f"a saved global data position is missing {sorted(fields - set(envelope))}; "
            f"the checkpoint's position was written by dew and is damaged")
    if "tokens" not in envelope:
        from dew.data.plan import PLAN_VERSIONS

        # Every position of a plan this Dew reads holds them; one whose plan is of another version, or
        # names none (before plans were saved in positions), an earlier Dew wrote.
        plan = envelope.get("plan")
        version = plan.get("version") if isinstance(plan, dict) else None
        if version in PLAN_VERSIONS:
            raise ValueError("a saved global data position of this Dew's data plan holds no committed "
                             "tokens its phases ended at; the checkpoint's position was written by dew "
                             "and is damaged")
        raise PlanChanged(("version",), f"the saved global data position was written under data plan "
                                        f"version {version}, by an earlier Dew: resume it with the Dew that "
                                        "wrote it, or relaxed (`data_resume='relaxed'`), its data started "
                                        "again")
    completed = tuple((str(order), int(end)) for order, end in envelope["completed"])
    plan = envelope.get("plan")
    # A position of plan 13, which knew no restart, holds no origin: its streams opened where their phases
    # start.
    # A position written before its run's stages were recorded (row 15638) names none: an earlier Dew's,
    # which staged a phase only where its batch or device steps changed (`STAGES`).
    stages = envelope.get("stages")
    return Global(records=int(envelope["records"]), order=str(envelope["order"]),
                  completed=completed, plan=None if plan is None else record(plan, "data plan"),
                  tokens=tuple(int(end) for end in envelope["tokens"]),
                  origin=int(envelope.get("origin", 0)), stages=None if stages is None else str(stages),
                  shifts=tuple(int(shift) for shift in envelope.get("shifts", ())))


def read(position: bytes) -> Global:
    """The global position `position` holds, for a stream that resumes from
    one; a shard offset is refused, since there is no conversion."""
    place = decode(position)
    if place is None:
        raise ValueError(
            "this training stream resumes from a global record count, and the "
            "saved position is one process's own offset into its shard, from a "
            "stream that batches its own records. There is no conversion; resume "
            "the run that wrote it with the dataset that wrote it")
    return place


REPLICATED = "dew_replicated_position"
"""The key an elastic read's position is written under (`dew.data.Pipeline.elastic`): where the order
one reader reads stopped, which every reader reads whole and keeps its share of, so every process
writes the same one and any process count reads it back."""


PLAN = "dew_data_plan"
"""The key an elastic read's position holds its data plan's record under (`dew.data.plan.Plan.record`)."""

SHARE_COUNTERS = "counters"
"""The key a per-share read's cursor states its counters' format under (`dew.data.readers`), beside its plan
(`PLAN`) and its Grain iterator."""

SHARE_READ = "dew_share_read"
"""The key a bare per-share read's cursor Dew writes marks itself by (`dew.data.readers`; an elastic read's
envelope, `REPLICATED`, marks its own), its format's whatever else it lost (`_dew_read`): a cursor that lost
its plan is still Dew's (row 17824)."""


def replicated(position: bytes) -> Mapping[str, object] | None:
    """The elastic read's position `position` holds (`REPLICATED`), or None for any other kind."""
    return _enveloped(position, REPLICATED)


def share_parts(held: Mapping[str, object]) -> tuple[Mapping[str, object], Mapping[str, object]]:
    """A per-share or elastic read's saved position's data plan record (`PLAN`) and Grain iterator, the
    fields Dew writes there checked as written: the plan a record of an integer version (one this Dew reads
    none of is the plan's change, `dew.data.plan.Plan.check`), its counters' format an integer where held,
    and the iterator a record holding its read's frame, never empty (row 17475: an empty one was taken for
    another lowering's position). The one parse its reader restores by (`dew.data.readers`), by which an
    elastic read's position is told whole from a damaged one (`elastic_read`); the iterator's values are
    its read's own, which only a read of its lowering restores."""
    plan = record(held.get(PLAN), "saved data plan")
    integer(plan.get("version"), "saved data plan version")
    if SHARE_COUNTERS in held:
        integer(held[SHARE_COUNTERS], "saved counters' format")
    iterator = record(held.get("iterator"), "saved Grain iterator")
    if not iterator:
        raise ValueError("the saved position's Grain iterator holds nothing, where its read writes its "
                         "frame: it is damaged; resume the run that wrote it with the dataset that wrote it")
    return plan, iterator


def elastic_read(position: bytes) -> Mapping[str, object] | None:
    """The elastic read's position `position` holds (`replicated`), whole (`share_parts`): None for any other
    kind, one whose plan or iterator is damaged refused, which a read of another kind takes for no other
    lowering's (row 17437)."""
    held = replicated(position)
    if held is not None:
        share_parts(held)
    return held


RAMPED = "dew_ramped_position"
"""The key a batch ramp over an elastic read writes its position under (`dew.data.ramp.RampedStream`):
the read's own position where the ramp last read (`source`, an elastic read's, `REPLICATED`), the
records of that read its steps had handed over (`skip`), and every record they had (`records`), all
counted over the one order every reader reads, so every process writes the same one and any process
count reads it back."""


@dataclasses.dataclass(frozen=True)
class Ramped:
    """A batch ramp's place over an elastic read (`RAMPED`): its read restored at `source`, and its next
    read's first `skip` records skipped, it has handed over `records`; the read's first record the run's
    `origin`th, where a restart opened it at its start partway through the run (its steps the ramp's from
    there, `dew.data.ramp.RampedStream`), 0 for one read from the run's start."""

    source: bytes
    skip: int
    records: int
    origin: int = 0


type Cursor = Global | Ramped
"""A stream's place typed, as it stands after a batch (`dew.data.dataset.Cursored`): encoded only where a
checkpoint stores it or a stream is restored to it (`stored`), not after every batch the stream reads."""

type Place = bytes | Cursor | None
"""A run's data position as its prefetch hands it on: a stream's bytes, its typed place, or none."""


def encoded(place: Cursor) -> bytes:
    """`place` as the bytes a checkpoint stores for it, either kind's (`encode`, `encode_ramped`)."""
    return encode_ramped(place) if isinstance(place, Ramped) else encode(place)


def stored(place: Place) -> bytes | None:
    """`place` as the bytes a checkpoint stores and a stream restores (`encoded`), bytes and none as they
    are: the one encoding of a run's typed place."""
    return encoded(place) if isinstance(place, (Global, Ramped)) else place


def global_of(place: bytes | Cursor) -> Global:
    """The global place a run's place stands at: typed (`Cursor`) or read from its bytes, a ramp's over an
    elastic read refused as `read` refuses one."""
    if isinstance(place, Global):
        return place
    return read(encoded(place) if isinstance(place, Ramped) else place)


def encode_ramped(place: Ramped) -> bytes:
    """`place` as the bytes a checkpoint stores for it."""
    return json.dumps({RAMPED: {"source": json.loads(place.source), "skip": place.skip,
                                "records": place.records,
                                **({"origin": place.origin} if place.origin else {})}}).encode()


def ramped(position: bytes) -> Ramped | None:
    """The ramp's place `position` holds (`RAMPED`), or None for any other kind."""
    held = _enveloped(position, RAMPED)
    return None if held is None else _ramped(held)


def _ramped(held: Mapping[str, object]) -> Ramped:
    """The ramp's place `held` states (`RAMPED`'s record), its read's position whole, damaged ones refused."""
    source = json.dumps(record(held.get("source"), "ramped read's position")).encode()
    # Its read's position an elastic read's, whole (`elastic_read`): a damaged one refused here, where a
    # read of another kind would take it for another lowering's (row 17437).
    if elastic_read(source) is None:
        raise ValueError("the saved ramp's position holds no elastic read's position as its read's")
    return Ramped(source, integer(held.get("skip"), "records skipped"),
                  integer(held.get("records"), "records handed over"),
                  integer(held.get("origin", 0), "the run's record the read's first is"))


STEP_PHASES = "dew_step_phases"
"""The key a read of phases each its own stream writes its position under (`dew.data.dataset.StepPhases`):
the phase it stands in, the steps it has read, the phases it finished and how, and that phase's own
reader's position (`position`, base64), which is what a process count reads."""


@dataclasses.dataclass(frozen=True)
class Phased:
    """A read of phases' saved place (`STEP_PHASES`, `dew.data.dataset.StepPhases`): the phase it stands in,
    the steps each phase it finished ended at (`ends`), each finished phase's plan identity as saved
    (`identities`), its phase's own reader's position (None for a phase it has read nothing of) and whether
    that position is its reader's bytes as they are (`encoded`) or their JSON, the steps it has read and the
    committed tokens each finished phase ended at (`tokens`); and the count of shares the checkpoint holding
    it proves it was read over (`shares`, `dew.data.balance.shares_held`), None where none states it."""

    phase: int
    ends: tuple[int, ...]
    identities: tuple[str, ...]
    position: bytes | None
    encoded: bool
    steps: int
    tokens: tuple[int, ...]
    shares: int | None = None


def phased(held: Mapping[str, object]) -> Phased:
    """The place a read of phases saved (`STEP_PHASES`'s record), read whole, a damaged one refused: the one
    structure its own restore (`StepPhases.set_state`) and a read of another kind (`per_share_read`) read."""
    phase = integer(held.get("phase"), "the saved phase")
    ends = tuple(listed(held.get("ends"), "saved phase ends", read=integer, what="a list of steps"))
    identities = tuple(listed(held.get("identities"), "saved phase identities", read=text,
                              what="a list of plan identities"))
    if "position" not in held:
        raise MalformedPosition("a saved phases' position names no position of its phase's reader, none or "
                                "one: it was written by dew and is damaged")
    position = held["position"]
    own = None if position is None else base64.b64decode(text(position, "the saved phase's position"),
                                                          validate=True)
    encoded = own is not None and boolean(held.get("encoded"), "the saved position's encoding")
    if own is not None:
        # The phase's own reader's position read whole as that reader reads it: a Dew read's by its own
        # decoder (`reader_position`), a stream's of its own as the JSON it wrote (row 17501: a damaged one
        # inside a whole envelope was taken for another lowering's position).
        if encoded:
            reader_position(own)
        elif not isinstance(json.loads(own), dict):
            # A stream's position is the mapping of its state it wrote (`StepPhases.get_state`); JSON of
            # anything else (`null`, a list) is damage, never another process count's plan (row 17543).
            raise MalformedPosition("a saved phase's stream position holds no mapping of its reader's state: "
                                    "it was written by dew and is damaged")
    steps = integer(held.get("steps"), "the saved steps")
    tokens = tuple(listed(held.get("tokens", []), "saved phase tokens", read=integer,
                          what="a list of committed tokens"))
    if own is None and not (0 < phase == len(ends) == len(identities) == len(tokens) and steps == ends[-1]):
        # No reader's position stands only for a phase on the committed-token clock the run had read
        # nothing of, saved at the step that opened it, its identities the finished phases' (`get_state`).
        raise MalformedPosition(f"a saved position of phase {phase} at step {steps} holds no position of its "
                                "reader: it was written by dew and is damaged")
    shares = held.get("shares")
    return Phased(phase, ends, identities, own, encoded, steps, tokens,
                  None if shares is None else integer(shares, "the saved count of shares"))


def shares_proven(position: bytes, count: int) -> bytes:
    """`position`, a read of phases' (`STEP_PHASES`), holding `count`, the shares the checkpoint holding it
    was read over (`Phased.shares`), which its finished phases' identities an earlier Dew saved without it
    are read by (`dew.data.dataset.StepPhases`); whatever reader's position it holds, none on a token
    clock's boundary among them. A position of any other kind, or one stating the count it was read over, as
    it is."""
    if (held := _enveloped(position, STEP_PHASES)) is None or "shares" in held:
        return position
    return json.dumps({STEP_PHASES: {**held, "shares": count}}).encode()


def per_share(position: bytes) -> Mapping[str, object]:
    """A per-share read's saved position (`dew.data.readers`): its data plan's record (`PLAN`) and its
    iterator, under an elastic read's envelope (`REPLICATED`) or bare, as the share wrote it; nothing for a
    position of another kind (`per_share_read`)."""
    read = per_share_read(position)
    return {} if read is None else read[1]


OTHER_READS = (ENVELOPE, RAMPED, STEP_PHASES)
"""The keys of the positions Dew writes of reads other than a per-share one: a global order's (`decode`), a
ramp's over an elastic read (`ramped`) and phases' (`phased`)."""


def reader_position(position: bytes) -> None:
    """`position`, one a Dew read wrote, read whole by its own decoder (`per_share_read`'s for another
    read's, `share_parts` for a share's own), a damaged one refused."""
    held = per_share_read(position)
    if held is not None:
        share_parts(held[1])


def per_share_read(position: bytes) -> tuple[bool, Mapping[str, object]] | None:
    """A per-share read's saved `position`, its bytes parsed once: whether it is an elastic read's
    (`REPLICATED`), and what it holds (its plan's record and iterator, which `share_parts` reads whole); None
    for a position of another read Dew writes (`OTHER_READS`), read whole by its own parser, a damaged one
    refused, which a per-share read takes for another lowering's (`dew.data.readers`). Bytes of no JSON
    object are no position a Dew read writes, refused (row 17475's review: any other kind was taken for a
    share's own)."""
    try:
        stored = record(json.loads(position), "saved per-share position")
    except (UnicodeDecodeError, json.JSONDecodeError) as unread:
        raise ValueError("the saved data position is no JSON a Dew read writes: it is damaged; resume the "
                         "run that wrote it with the dataset that wrote it") from unread
    if ENVELOPE in stored:
        _global(dict(record(stored[ENVELOPE], "saved global data position")))
    elif RAMPED in stored:
        _ramped(record(stored[RAMPED], "saved ramp's position"))
    elif STEP_PHASES in stored:
        phased(record(stored[STEP_PHASES], "saved phases' position"))
    else:
        held = stored.get(REPLICATED)
        return (False, stored) if held is None else (True, record(held, "saved elastic position"))
    return None


def saved_plan(position: bytes) -> Mapping[str, object] | None:
    """The data plan's record a reader's `position` holds (`dew.data.plan.Plan.record`): a global position's,
    or a per-share or elastic one's (`per_share`, `PLAN`); None where it holds none."""
    place = decode(position)
    if place is not None:
        return place.plan
    plan = per_share(position).get(PLAN)
    return plan if isinstance(plan, Mapping) else None


def phase_of(place: bytes | Cursor) -> int:
    """The phase a read of phases' `place` stands in: the saved phase of phases each on its own stream
    (`STEP_PHASES`), else the phases a global place completed (`global_of`)."""
    if not isinstance(place, (Global, Ramped)) and (held := _enveloped(place, STEP_PHASES)) is not None:
        return integer(held["phase"], "the saved phase")
    return len(global_of(place).completed)


def unplaced(order: dict[str, JSON] | list[JSON] | str | int | float | bool | None) -> JSON:
    """`order` without its sources' descriptions, which name where a host
    mounted them, its corpora's and phases' included."""
    if isinstance(order, dict):
        return {name: unplaced(value) for name, value in order.items() if name != "source"}
    if isinstance(order, list):
        return [unplaced(value) for value in order]
    return order


def place(position: bytes) -> Mapping[str, object]:
    """The place a position any process count reads (`translates`) names, as every process that wrote it
    holds it: the position with each order in it, a global position's, its finished phases' and its
    data plan's, an elastic read's plan's, without its sources' descriptions (`unplaced`). Processes
    that mount one dataset at different paths read one order (`dew.data.plan.Plan.identity`) to one
    place, and save positions whose bytes differ only there; a ramp's read and a read of phases' own
    reader's position are read the same way."""
    return _walked(position, None)[1]()


def replanned(position: bytes, rewrite: Callable[[Mapping[str, object]], Mapping[str, object]]) -> bytes:
    """`position` with each data plan's record it holds (`dew.data.plan.Plan.record`) rewritten by `rewrite`,
    through every envelope a Dew read writes, as `place` reads them: a read of phases' own reader's
    (`phased`), a global position's (`decode`; a read of phases' plans each, `_replanned`), a ramp's read's
    (`ramped`), an elastic or per-share read's (`PLAN`, `per_share_read`); one that holds none, or whose
    plans `rewrite` leaves as they are, as it is, byte for byte (row 17627: a share's own position read back
    from its checkpoint was another's bytes)."""
    return _walked(position, lambda plan, _: rewrite(plan))[0]


type _RewriteAt = Callable[[Mapping[str, object], int | None], Mapping[str, object]]


def replanned_at(position: bytes, rewrite: _RewriteAt) -> bytes:
    """`replanned` passing each data plan alongside its ramp origin offset in records (`Global.origin`, each
    phase's `start + shift` in a global phases cursor, or `Ramped.origin` for an elastic ramped cursor; None
    for non-ramped envelopes), preserving exact bytes when `rewrite` leaves every plan unchanged."""
    return _walked(position, rewrite)[0]


def _replanned_global(globally: Global, rewrite: _RewriteAt) -> Mapping[str, object]:
    assert globally.plan is not None
    held = record(globally.plan, "saved data plan")
    if "phases" in held:
        shifts = globally.shifted

        def phased_at(index: int, phase: JSON, key: str) -> Mapping[str, object] | None:
            if phase is None:
                return None
            start = (globally.completed[index - 1][1]
                     if index and index - 1 < len(globally.completed) else 0)
            return rewrite(record(phase, key), start + shifts.get(index, 0))

        raw = listed(held["phases"], "saved phase plans", read=lambda value, _: value,
                     what="phases' data plans")
        return {"phases": [phased_at(index, value, f"saved phase plans[{index}]")
                           for index, value in enumerate(raw)]}
    return rewrite(held, globally.origin)


def _walked(position: bytes, rewrite: _RewriteAt | None,
            offset: int | None = None) -> tuple[bytes, Callable[[], dict]]:
    """The one walk of `position` through every envelope a Dew read writes (a read of phases' own reader's,
    `phased`; a global position's, `decode`; a ramp's read's, `ramped`; an elastic or per-share read's,
    `PLAN`, `per_share_read`), each child walked as its envelope holds it: its bytes with each data plan's
    record rewritten by `rewrite` (`replanned`/`replanned_at`; byte for byte where none changes, or `rewrite`
    is None), and its place, read where asked (`place`): every field its read restores by, each order and
    plan in it unplaced (row 17823: the two walked it apart, and the ramp's place left out its origin)."""
    if (held := _enveloped(position, STEP_PHASES)) is not None:
        # Its phase's reader's position read whole as its own restore reads it (`phased`), so a checkpoint's
        # position table on another process count refuses a damaged one as the read would (row 17501).
        own = phased(held).position
        if own is None:
            return position, lambda: {STEP_PHASES: {**held, "position": None}}
        moved, placed = _walked(own, rewrite, None)
        if moved != own:
            written = {**held, "position": base64.b64encode(moved).decode()}
            position = json.dumps({STEP_PHASES: written}).encode()
        return position, lambda: {STEP_PHASES: {**held, "position": placed()}}
    if (globally := decode(position)) is not None:
        if globally.plan is not None and rewrite is not None:
            plan = _replanned_global(globally, rewrite)
            if plan != globally.plan:
                globally = dataclasses.replace(globally, plan=plan)
                position = encode(globally)
        return position, functools.partial(_global_place, globally)
    if (read := ramped(position)) is not None:
        source, placed = _walked(read.source, rewrite, read.origin)
        if source != read.source:
            read = dataclasses.replace(read, source=source)
            position = encode_ramped(read)
        return position, lambda: {RAMPED: {**dataclasses.asdict(read), "source": placed()}}
    if rewrite is not None and _dew_read(position) and (shared := per_share_read(position)) is not None and (
            PLAN in shared[1]):
        elastic, state = shared
        plan = record(state[PLAN], "saved data plan")
        if (rewritten := rewrite(plan, offset)) != plan:
            state = {**state, PLAN: rewritten}
            position = json.dumps({REPLICATED: state} if elastic else state).encode()
    return position, functools.partial(_shared_place, position)


def _global_place(globally: Global) -> dict:
    """A global position's place (`place`): its order, each finished phase's and its plan's unplaced."""
    completed = [[unplaced(json.loads(order)), end] for order, end in globally.completed]
    return {ENVELOPE: {**dataclasses.asdict(globally), "order": unplaced(json.loads(globally.order)),
                       "completed": completed,
                       "plan": None if globally.plan is None else _unplaced_plan(globally.plan)}}


def _shared_place(position: bytes) -> dict:
    """An elastic read's place (`place`): its plan's order unplaced."""
    return {REPLICATED: {name: _unplaced_plan(value) if name == PLAN else value
                         for name, value in _held(position, REPLICATED).items()}}


def _replanned(plan: Mapping[str, object], rewrite: Callable[[Mapping[str, object]], Mapping[str, object]]
               ) -> Mapping[str, object]:
    """A data plan's record rewritten by `rewrite`, or a read of phases' plans
    (`dew.data.dataset.PhasedStream`: each phase's, None where it states none), each so."""
    held = record(plan, "saved data plan")
    if "phases" in held:
        def phased(phase: JSON, key: str) -> Mapping[str, object] | None:
            return None if phase is None else _replanned(record(phase, key), rewrite)

        return {"phases": listed(held["phases"], "saved phase plans", read=phased, what="phases' data plans")}
    return rewrite(held)


def _unplaced_plan(plan: Mapping[str, object]) -> Mapping[str, object]:
    """A data plan's record (`dew.data.plan.Plan.record`) with its order unplaced (`unplaced`), or a
    read of phases' plans, each so (`_replanned`)."""
    def unplacing(held: Mapping[str, object]) -> Mapping[str, object]:
        return {**held, "order": unplaced(json_value(held["order"], "saved plan order"))}

    return _replanned(plan, unplacing)


def _held(position: bytes, key: str) -> dict:
    """The object `position` holds under dew's `key`, which its kind was read by."""
    held = _enveloped(position, key)
    if held is None:
        raise ValueError(f"a saved data position holds no {key}; it was written by dew and is damaged")
    return held


def _json_object(position: bytes) -> dict | None:
    """The JSON object `position` holds, None where its bytes are no JSON or JSON of anything else: what each
    reading of a position by the envelopes it names reads (`_dew_read`, `dew_owned`, `_enveloped`)."""
    try:
        stored = json.loads(position)
    except (UnicodeDecodeError, json.JSONDecodeError):
        # Bytes that are no JSON take the path JSON that is no object takes: no envelope a Dew read writes, a
        # reader's own (the one `decode` promises).
        stored = None
    return stored if isinstance(stored, dict) else None


def _dew_read(position: bytes) -> bool:
    """Whether `position` is a per-share or elastic read's of Dew's own (an object naming its plan, `PLAN`, an
    elastic read's envelope, `REPLICATED`, or Dew's mark of its share reads, `SHARE_READ`, which a cursor
    that lost its plan still holds), which its parser reads strictly (`per_share_read`, `reader_position`), a
    damaged one refused; not a reader's own cursor of another format, a handed batch's count of steps or a
    custom reader's (whatever names it gives its fields), which holds no mark of Dew's and is its reader's to
    read, nor an earlier Dew's cursor that lost both its plan and any mark, which no byte of it tells from one
    (row 17627's review: a share's own cursor was refused; row 17824: a share's cursor that lost its plan was
    taken for a reader's own)."""
    stored = _json_object(position)
    return stored is not None and not stored.keys().isdisjoint((PLAN, REPLICATED, SHARE_READ))


def dew_owned(position: bytes) -> bool:
    """Whether `position` is read by a Dew read's own parser, strictly, a damaged one refused
    (`reader_position`): any Dew read's, an object naming one of its envelopes (a global order's, a ramp's, a
    phases' or a per-share or elastic read's, `_dew_read`), or bytes of no JSON at all, which no read Dew
    writes nor a handed batch's count is, read as one cut short or replaced (rows 17437, 17475); not JSON of
    another format (a handed batch's count of steps, a custom reader's object holding no mark of Dew's),
    which another read takes for another lowering's (row 17579's review: a handed batch's count resumed
    under a ramp was read as a damaged share's; its train: bytes of no JSON were taken for another
    lowering's)."""
    try:
        stored = json.loads(position)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return True
    return isinstance(stored, dict) and (_dew_read(position) or not stored.keys().isdisjoint(
        (ENVELOPE, RAMPED, STEP_PHASES)))


def _enveloped(position: bytes, key: str) -> dict | None:
    """The object `position` holds under dew's `key`, None where it is not JSON or holds no such key (the
    path bytes that are not JSON take too, the one `decode` promises); a key it holds of anything but an
    object refused, a damaged position of that kind, never another kind's (row 17501's review:
    `{"dew_step_phases": null}` was taken for one share's own offset)."""
    stored = _json_object(position)
    if stored is None or key not in stored:
        return None
    return dict(record(stored[key], f"the saved data position's {key}"))


def translates(position: bytes) -> bool:
    """Whether a process count other than the one that wrote `position` can
    read it: true for a global position, an elastic read's and a ramp's over
    one, false for one shard's own offset; a read of phases' as its phase's
    own reader's (`phased`, read whole) where the draws it carries for later phases are the pool's, and not
    where a phase read per share left any of them (`apart`), which hold that share's alone; one standing in
    a phase it has read nothing of, whose reader it holds none of, as the reader of the phase it read last
    said (`translates`)."""
    if (held := _enveloped(position, STEP_PHASES)) is not None:
        own = phased(held).position
        read = bool(held.get("translates")) if own is None else translates(own)
        return read and not held.get("apart")
    # A global position by its envelope alone: one a reader refuses (`decode`) still translates.
    return (_enveloped(position, ENVELOPE) is not None or replicated(position) is not None
            or ramped(position) is not None)
