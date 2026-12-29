"""What of two models' fields says what they compute, those that say how they run left out at every depth: the
one reading a resume, an average of runs and an export compare models by (`computing_differences`)."""

import types
import weakref
from collections.abc import Callable, Collection, Mapping
from typing import NamedTuple

from dew import _records
from dew._records import class_record
from dew.registry import (
    Annotation,
    Configured,
    RecordRead,
    constructor_fields,
    declared_type,
    parameter_type,
    parameters,
    record_class,
    record_read,
    to_record,
)

_DESCENDED = frozenset({"bound", "built", "called", "constructed", "unnamed"})
"""How a field reads a mapping that is a record of a member (`RecordRead.how`): what a comparison descends."""


class MemberSchema(NamedTuple):
    """A member's fields as a comparison reads them (`member_schema`): each one's annotation by name, in order
    (None where its module cannot resolve it), and a dataclass's field's metadata (`dew._records.RUNS`)."""

    annotations: Mapping[str, Annotation]
    metadata: Mapping[str, Mapping[str, object]]


_SCHEMAS: weakref.WeakKeyDictionary[Callable[..., Configured], MemberSchema] = weakref.WeakKeyDictionary()
"""Each member's schema (`member_schema`), once its every annotation resolved."""


def member_schema(member: type | Callable[..., Configured]) -> MemberSchema:
    """`member`'s fields' annotations and marks (`MemberSchema`), no default made: a dataclass's
    constructor's (`registry.record_class`), or the arguments a record of a function or another class states
    (all but what the caller builds, the model first), as `registry.member_fields` reads them. Read once a
    member, but where an annotation's module cannot resolve it yet, as `registry.declared_type` reads each
    class's field (row 21111: a comparison read each part's fields, its defaults made, for every part)."""
    if (kept := _SCHEMAS.get(member)) is not None:
        return kept
    held = record_class(member)
    annotations: dict[str, Annotation] = {}
    metadata: dict[str, Mapping[str, object]] = {}
    resolved = True
    if held is not None:
        for field in constructor_fields(held):
            annotations[field.name] = declared_type(held, field.name)
            metadata[field.name] = field.metadata
            resolved = resolved and annotations[field.name] is not None
    else:
        for name, (parameter, owner) in parameters(member)[0].items():
            if parameter.kind is parameter.POSITIONAL_OR_KEYWORD and parameter.default is parameter.empty:
                continue  # what the caller builds, the model first
            try:
                annotations[name] = parameter_type(owner, name)
            except ValueError:
                annotations[name], resolved = None, False
    schema = MemberSchema(types.MappingProxyType(annotations), types.MappingProxyType(metadata))
    if resolved:
        _SCHEMAS[member] = schema
    return schema


def computing_fields(member: type | Callable[..., Configured], *, kept: Collection[str] = ()
                     ) -> tuple[str, ...]:
    """The fields of `member`, a model's class, that say what it computes (`member_schema`): every one but
    those it marks `dew._records.RUNS`, which say how it runs or trains (its dtype, precision and kernels,
    remat, dropout, the initialization loaded weights replace), a field also marked one of the metadata
    keys `kept` (`_records.NUMBERS`, `_records.ROUNDS`) among them. The one statement of what makes two
    models one (`computing_differences`)."""
    schema = member_schema(member)
    marked = {name: field.get(_records.RUNS) and not any(field.get(key) for key in kept)
              for name, field in schema.metadata.items()}
    return tuple(name for name in schema.annotations if not marked.get(name))


def computing_differences(member: type | Callable[..., Configured], ours: Mapping[str, object],
                          theirs: Mapping[str, object], *, kept: Collection[str] = ()
                          ) -> dict[str, tuple[object, object]]:
    """Each field of `member` that says what a model computes (`computing_parts`, with `kept`) on which
    `ours` and `theirs`, two models' fields by name, differ, as its two values, ours first; a field one of
    them lacks is None there. Empty where the two are one model, whatever runs or trains them: a saved run's
    weights average with another's, an export reads back as the model, a run resumes on other devices,
    keeping the numbers it trains in."""
    mine, other = computing_parts(member, ours, theirs, kept=kept)
    return {name: (ours.get(name), theirs.get(name)) for name in computing_fields(member, kept=kept)
            if mine.get(name) != other.get(name)}


def computing_parts(member: type | Callable[..., Configured], ours: Mapping[str, object],
                    theirs: Mapping[str, object], *, kept: Collection[str] = ()
                    ) -> tuple[Mapping[str, object], Mapping[str, object]]:
    """`ours` and `theirs`, two models' fields of `member` by name, each without those that say how it runs
    (`computing_fields`, with `kept`), and so each part one field of both holds as one class, at any depth: a
    multimodal model's decoder, whose layers a fit's ladder climbs to recompute (row 21096). A part is a
    record its field reads as one (`registry.record_read`) or the value itself; one they hold as two
    classes, or one its field reads as data, is left whole."""
    declared = member_schema(member).annotations
    runs = declared.keys() - {*computing_fields(member, kept=kept)}
    mine, other = ({name: value for name, value in fields.items() if name not in runs}
                   for fields in (ours, theirs))
    # A field added after records were written (`ADDED`) that one of them predates is its default there,
    # as the record it holds reads back (a loop's `pass_kv_window` beside a record written before it).
    for name, default in _added_defaults(member).items():
        for held, lacking in ((mine, other), (other, mine)):
            if name in held and name not in lacking and name not in runs:
                lacking[name] = default
    for name in mine.keys() & other.keys():
        mine[name], other[name] = _computing_part(declared.get(name), mine[name], other[name], kept)
    return mine, other


def _added_defaults(member: type | Callable[..., Configured]) -> Mapping[str, object]:
    """Each field of `member`'s record class added after records of it were written (`ADDED`), by name, at its
    default as a record writes it (`to_record`); none for a member of no record class."""
    held = record_class(member)
    if held is None:
        return {}
    return {field.name: to_record(field.default_factory() if callable(field.default_factory)
                                  else field.default, declared_type(held, field.name))
            for field in constructor_fields(held) if field.metadata.get(_records.ADDED)}


def _computing_part[Held](annotation: Annotation, ours: Held, theirs: Held, kept: Collection[str]
                          ) -> tuple[Held | Mapping[str, object], Held | Mapping[str, object]]:
    """What one field, declared `annotation`, holds in two models (`computing_parts`): a record of one member
    in both, read alike, as the reader reads the field (`record_read`: never a mapping it reads as data, row
    21109), or a live model of one class, by its parts."""
    if isinstance(ours, Mapping) and isinstance(theirs, Mapping):
        mine, other = _read(annotation, ours), _read(annotation, theirs)
        if (mine.how not in _DESCENDED or mine.how != other.how or mine.member is None
                or mine.member is not other.member):
            return ours, theirs
        parts = computing_parts(mine.member, mine.fields, other.fields, kept=kept)
        named, names = class_record(ours), class_record(theirs)
        if named is None or names is None:
            return parts
        return {"class": named[0], "fields": parts[0]}, {"class": names[0], "fields": parts[1]}
    kind: type = type(ours)
    if kind is type(theirs) and (held := record_class(kind)) is not None and ours != theirs:
        mine, other = ({field.name: getattr(value, field.name) for field in constructor_fields(held)}
                       for value in (ours, theirs))
        return computing_parts(held, mine, other, kept=kept)
    return ours, theirs


def _read(annotation: Annotation, value: Mapping[str, object]) -> RecordRead:
    """How a field declared `annotation` reads `value` (`record_read`), an Optional's own field's read."""
    read = record_read(annotation, value)
    while read.how == "inner":
        read = record_read(read.inner, value)
    return read
