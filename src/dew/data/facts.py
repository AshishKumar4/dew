"""What a chain's records are, read without opening a reader (`Dataset.facts`): its stores' stated
facts, folded through its stages in the order they run, each step that knows what it makes saying so
(`Declares`)."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import TypeGuard

from dew._records import JSON, integer, record, strings
from dew.batch import POSITIONS_FIELD, SEGMENTS_FIELD
from dew.data.pipeline import (
    Artifact,
    Combined,
    Concatenated,
    Declares,
    Filter,
    Interleave,
    Limit,
    Map,
    Pipeline,
    Prefetch,
    RandomMap,
    Repeat,
    Shuffle,
    Slice,
    Stage,
    Step,
    TokenBudget,
    TokenGeometry,
    TokenSplit,
    Workers,
    children,
    runs,
)
from dew.data.sources.base import COUNTED, beneath, counted, stated

UNSHAPED = "unshaped"
"""The facts' list of the fields records hold of no fixed shape (`unshaped`), beside `fields`, which maps
each field of a fixed shape to it."""

IMAGE_FIELDS = ("jpg", "png", "image")
"""The fields a record holds its image in by convention (docs/design/data.md, the steps), the first a step's
default."""
TEXT_FIELDS = ("text", "txt", "caption")
"""The fields a record holds its text in by convention, the first a step's default."""


def conventional(held: Collection[str], field: str, convention: Sequence[str]) -> str:
    """The field of `held` a step reads that names `field`: `field` itself where `held` holds it; where
    `convention` names `field`, the first of `convention` `held` holds (row 5757); else `field`, which the
    step's read refuses as missing. A field the convention names and a record lacks thus reads by the
    convention (a prepared record's `jpg` for a step given `image`), and any other the step was given is read
    as it is named."""
    if field in held or field not in convention:
        return field
    return next((name for name in convention if name in held), field)


# Stages that order, select, drop, repeat or place records, and change none of them.
_KEEPS = (Shuffle, Repeat, Slice, Limit, Filter, Prefetch, Workers, Interleave, Artifact, TokenSplit)


def folded(pipeline: Pipeline) -> Mapping[str, object]:
    """The facts of `pipeline`'s records: its store's stated facts (`Stated`), or its corpora's
    merged (`merge_facts`; a concatenation's counts added), then each stage's in order. A stage that
    changes records and doesn't say how (`Declares`) leaves their fields unknown, so `fields` goes; the
    rest stays."""
    source = pipeline.source
    facts = combined_facts(source) if isinstance(source, Combined) else dict(stated(source))
    for stage in pipeline.stages:
        if isinstance(stage, TokenBudget):
            # Its batch is rows of the one length the chain's rows hold, where it is whole rows of it.
            lengths = row_lengths(pipeline)
            length = next(iter(lengths)) if len(lengths) == 1 else None
            rows = None if length is None else stage.rows(length)
            facts = facts if rows is None else {**facts, "batch": rows}
        else:
            facts = _after(stage, facts)
    return facts


def combined_facts(source: Combined) -> Mapping[str, object]:
    """The facts a combination's records hold before its own stages: its corpora's merged (`merge_facts`),
    and, of a join, which holds its members' records one after another, each count every member states added
    (`counted`), none of a count one of them leaves unstated. The one fold of a combination's facts, every
    reader's (`folded`, `dew.data.balance`; row 21657: the balance merged a join's counts as a mixture's)."""
    held = [folded(child) for child in source.pipelines]
    facts = merge_facts(held)
    if isinstance(source, Concatenated):
        facts = {**{name: value for name, value in facts.items() if name not in COUNTED}, **counted(held)}
    return facts


def laid_out(pipeline: Pipeline) -> TokenGeometry | None:
    """The rows `pipeline`'s source reads laid out, a token store's windows or a planned pack's
    (`TokenGeometry`), through the views that keep its rows as they are (a compile's pinned read, a
    holdout's selection), or None."""
    if isinstance(pipeline.source, Combined):
        return None
    laid = beneath(pipeline.source, ("read", "selected"))
    return next((source for source in laid if isinstance(source, TokenGeometry)), None)


def row_lengths(pipeline: Pipeline) -> frozenset[int | None]:
    """The tokens each row of `pipeline` holds: as its last record step or layout declaring them states
    (`TokenGeometry`), a source that reads them laid out first (`laid_out`), or each of its corpora's, and
    None for a chain nothing states them of. The one reading of a chain's token geometry, which a token
    budget's rows are of: the batch its chain states (`folded`) and the one it compiles to
    (`dew.data.compile._budgeted`)."""
    steps = (stage.step if isinstance(stage, (Map, RandomMap)) else stage for stage in pipeline.stages)
    declared = [step for step in (laid_out(pipeline), *steps) if isinstance(step, TokenGeometry)]
    if declared:
        return frozenset({declared[-1].max_length})
    nested = children(pipeline)
    return frozenset().union(*map(row_lengths, nested)) if nested else frozenset({None})


def fields_past(stage: Stage, fields: Collection[str]) -> frozenset[str] | None:
    """The fields records holding `fields` hold past `stage` as the readings of a balance's fields before
    `WorkBalance.CARRIED` read them (`_after`), each given among `fields` with None for its shape and one
    left of no fixed shape read as gone; None where it changes records without saying how. What a position
    naming such a reading restores by alone (`declared_opaquely`; row 21559's review)."""
    held = _after(stage, {"fields": dict.fromkeys(fields)}).get("fields")
    return frozenset(held) if isinstance(held, Mapping) else None


def facts_past(stage: Stage, facts: Mapping[str, object]) -> Mapping[str, object] | None:
    """The facts of records `facts` states past `stage` (`_after`): an order, a selection or a placement keeps
    them, a step that declares what it makes says what; None where it changes records without saying how,
    which leaves their fields unknown."""
    after = _after(stage, facts)
    return after if isinstance(after.get("fields"), Mapping) else None


def facts_through(facts: Mapping[str, object], stages: Iterable[Stage]) -> Mapping[str, object]:
    """The facts of records `facts` states past each of `stages` in turn (`_after`)."""
    for stage in stages:
        facts = _after(stage, facts)
    return facts


def seeded(facts: Mapping[str, object], names: Iterable[str]) -> Mapping[str, object]:
    """`facts` of records holding `names` alone: each of the shape `facts` state of it, the others held of no
    fixed shape (`UNSHAPED`), none promised a shape no stage stated (row 21559's review)."""
    shapes = record(facts.get("fields", {}), "fields")
    names = tuple(names)
    return _holding(facts, {name: shapes[name] for name in names if name in shapes},
                    (name for name in names if name not in shapes))


def declared_opaquely(stage: Stage) -> bool:
    """Whether `stage` says what it makes by code of the program's own (`Declares`, a class outside Dew),
    which an earlier reading of a balance's fields (`fields_past`) gives its fields with None for their
    shapes, a protocol Dew's own steps read and one of the program's own may not (row 21559's review)."""
    if isinstance(stage, _KEEPS):
        return False
    step = stage if _declares(stage) else _declaring(stage)
    return step is not None and not type(step).__module__.startswith("dew.")


def fields_held(facts: Mapping[str, object]) -> tuple[str, ...]:
    """The fields `facts` say records hold: each of a fixed shape (`fields`), then each of none
    (`UNSHAPED`)."""
    return (*record(facts.get("fields", {}), "fields"), *_unshaped(facts))


def _after(stage: Stage, facts: Mapping[str, object]) -> Mapping[str, object]:
    if isinstance(stage, _KEEPS):
        return facts
    if _declares(stage):
        return stage.declared(facts)
    declaring = _declaring(stage)
    if declaring is not None:
        return declaring.declared(facts)
    return {name: value for name, value in facts.items() if name not in ("fields", UNSHAPED)}


def _declaring(stage: Stage) -> Declares | None:
    """What says the facts a stage makes: the step it runs (`runs`: a record step, a configured
    step's factory, a batch step), or a stage that runs none, a device step, itself, where it
    declares them."""
    ran = runs(stage)
    step = stage if ran is None else ran.step
    return step if _declares(step) else None


def _declares(step: Stage | Step) -> TypeGuard[Declares]:
    """Whether `step` says what it makes (`Declares`): its `declared` a method, not a field of that name
    (`dew.data.images.EncodeCaptions.declared`, its identity), which the protocol's check alone admits."""
    return isinstance(step, Declares) and callable(step.declared)


class PerMember(dict):
    """A fact each corpus states of its own member of a mixture, keyed by the member (a mixture's weight of
    each corpus, `dew.decision.data.mixture`): the corpora a run reads together state it joined, each
    member's value its own corpus's (`merge_facts`), where a whole copy in each corpus held a mixture's
    size a corpus, its square a mixture (row 4079)."""


def merge_facts(facts: Iterable[Mapping[str, object]], *,
                measured: frozenset[str] = frozenset()) -> Mapping[str, object]:
    """Facts several stores or corpora state, as one run reads them together: a fact they state
    alike, slot maxima and `measured` facts as their largest, a field's shape where every one of
    them states it alike, and a fact of each member (`PerMember`) joined; a fact two state differently
    is no fact of the run, whatever a third states."""
    facts = list(facts)
    combined: dict[str, object] = {}
    # A fact of each member joined in a mapping of the merge's own, each corpus's added in place.
    joined: dict[str, PerMember] = {}
    conflicted: set[str] = set()
    stated_slots: list[Mapping[str, object]] = []
    for given in facts:
        for key, value in given.items():
            if key == "slots":
                stated_slots.append(record(value, "slots"))
            elif key in ("fields", UNSHAPED):
                continue
            elif key in measured:
                combined[key] = max(integer(value, key), integer(combined.get(key, 0), key))
            elif isinstance(value, PerMember) and isinstance(prior := combined.get(key), PerMember):
                # Each member's value its own corpus's; a member two state otherwise is no fact of the run.
                if key not in joined:
                    joined[key] = PerMember(prior)
                held = joined[key]
                if any(held[member] != stated for member, stated in value.items() if member in held):
                    conflicted.add(key)
                held.update(value)
                combined[key] = held
            elif key not in combined:
                combined[key] = value
            elif combined[key] != value:
                conflicted.add(key)
    shared = {key: value for key, value in combined.items() if key not in conflicted}
    slots = largest_bounds(stated_slots)
    return {**shared, **({"slots": slots} if slots else {}), **merged_fields(facts)}


def merged_fields(facts: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    """The fields several stores or corpora read together hold, as every join of them states them (a chain
    join's `merge_facts`, a store join's `dew.data.sources.concatenate.Concatenate`): each field's shape
    where every one of them states it alike, and a field every one holds in no shape they all state alike
    held of no fixed shape (`UNSHAPED`; row 21723: a store join of texts of two shapes stated no field)."""
    shapes = [record(given.get("fields", {}), "fields") for given in facts]
    shaped = ({name: shape for name, shape in shapes[0].items()
               if all(other.get(name) == shape for other in shapes[1:])} if shapes else {})
    members = [frozenset(fields_held(given)) for given in facts]
    unfixed = sorted(frozenset.intersection(*members) - frozenset(shaped)) if members else []
    return {**({"fields": shaped} if shaped else {}), **({UNSHAPED: unfixed} if unfixed else {})}


def largest_bounds(stated: Iterable[Mapping[str, object]]) -> dict[str, JSON]:
    """The bounds of rows read together: each bound the largest any of `stated` gives it, a nested
    mapping's bounds each its own (a decision row's `slots.questions`, `slots.options`). The one
    reduction of a slot bound, which a merge of facts and a measure of rows both read."""
    bounds: dict[str, JSON] = {}
    for given in stated:
        for key, value in given.items():
            if isinstance(value, Mapping):
                bounds[key] = largest_bounds([record(bounds.get(key, {}), key), value])
            else:
                bounds[key] = max(integer(value, key), integer(bounds.get(key, 0), key))
    return bounds


def shaped(facts: Mapping[str, object], field: str, shape: list[int | None]) -> Mapping[str, object]:
    """`facts` with `field` holding arrays of `shape`."""
    fields = {**record(facts.get("fields", {}), "fields"), field: shape}
    return _holding(facts, fields, (name for name in _unshaped(facts) if name != field))


def unshaped(facts: Mapping[str, object], *names: str) -> Mapping[str, object]:
    """`facts` with `names` held of no fixed shape (`UNSHAPED`): fields a step makes or replaces with values
    of no fixed shape, which the records still hold (row 21559: a field left with no shape was read as gone).
    A step that drops a field says so apart (`removed`)."""
    fields = record(facts.get("fields", {}), "fields")
    return _holding(facts, {name: shape for name, shape in fields.items() if name not in names},
                    dict.fromkeys((*_unshaped(facts), *names)))


def removed(facts: Mapping[str, object], *names: str) -> Mapping[str, object]:
    """`facts` without `names`, fields a step drops from its records (one it reads and makes others of)."""
    fields = record(facts.get("fields", {}), "fields")
    return _holding(facts, {name: shape for name, shape in fields.items() if name not in names},
                    (name for name in _unshaped(facts) if name not in names))


def projected_fields(facts: Mapping[str, object],
                     project: Callable[[Mapping[str, object]], Mapping[str, object]]) -> Mapping[str, object]:
    """`facts` as a column step that keeps, renames or removes fields (`project`, over a mapping of each
    field) leaves them: those of a fixed shape and those of none (`UNSHAPED`) projected as one, so a rename
    onto a field overwrites it whichever it held."""
    marked = {**dict.fromkeys(_unshaped(facts), _UNFIXED), **record(facts.get("fields", {}), "fields")}
    after = project(marked)
    return _holding(facts, {name: shape for name, shape in after.items() if shape is not _UNFIXED},
                    (name for name, shape in after.items() if shape is _UNFIXED))


_UNFIXED = object()
"""A field of no fixed shape as `projected_fields` projects it beside the shapes of the others."""


def _unshaped(facts: Mapping[str, object]) -> tuple[str, ...]:
    """The fields `facts` hold of no fixed shape (`UNSHAPED`)."""
    return strings(facts.get(UNSHAPED, []), UNSHAPED)


def _holding(facts: Mapping[str, object], fields: Mapping[str, object],
             unfixed: Iterable[str]) -> Mapping[str, object]:
    """`facts` holding `fields` and `unfixed` (`UNSHAPED`), none of the latter where it is empty."""
    names = list(unfixed)
    rest = {key: value for key, value in facts.items() if key != UNSHAPED}
    return {**rest, "fields": dict(fields), **({UNSHAPED: names} if names else {})}


def windowed(facts: Mapping[str, object], seq_len: int, fields: Sequence[str], *, packed: bool,
             along: Sequence[tuple[str, int]] = (), laid: Sequence[str] = ()) -> Mapping[str, object]:
    """The facts of token rows of `seq_len` inputs and one more token, their targets, along `fields`,
    and of the fields `along` axes of their own, each its own length, and the segment ids and positions of
    the fields `laid` out, each as long as its field. A row holds those alone: a window's other fields are
    no record's, so their shapes go."""
    shapes = {name: [seq_len + 1] for name in fields}
    shapes.update({name: [length] for name, length in along})
    shapes.update({f"{name}_{part}": shapes[name] for name in laid
                   for part in (SEGMENTS_FIELD, POSITIONS_FIELD)})
    return _holding({**facts, "seq_len": seq_len, "packed": packed}, shapes, ())


def resized(facts: Mapping[str, object], field: str, height: int, width: int) -> Mapping[str, object]:
    """`facts` with the images in `field` `height` by `width`, their channels as many as they held,
    where the facts say how many, and their shape unknown where they don't."""
    shape = record(facts.get("fields", {}), "fields").get(field)
    if not (isinstance(shape, list) and len(shape) == 3 and isinstance(shape[2], int)):
        return unshaped(facts, field)
    return shaped(facts, field, [height, width, shape[2]])
