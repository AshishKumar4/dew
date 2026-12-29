"""What of two models' fields says what they compute, those that say how they run left out at every depth: the
one reading a resume, an average of runs and an export compare models by (`computing_parts`)."""

from collections.abc import Callable, Collection, Mapping

from dew._records import ADDED, class_record
from dew.registry import (
    Annotation,
    Configured,
    computing_fields,
    constructor_fields,
    declared_type,
    imported,
    member_fields,
    record_class,
    recorded_class,
    to_record,
)


def computing_parts(member: type | Callable[..., Configured], ours: Mapping[str, object],
                    theirs: Mapping[str, object], *, kept: Collection[str] = ()
                    ) -> tuple[Mapping[str, object], Mapping[str, object]]:
    """`ours` and `theirs`, two models' fields of `member` by name, each without those that say how it runs
    (`computing_fields`, with `kept`), and so each part one field of both holds as one class, at any depth: a
    multimodal model's decoder, whose layers a fit's ladder climbs to recompute (row 21096). A part is a
    record as `to_record` writes one or the value itself; one they hold as two classes is left whole, as
    another model is."""
    declared = {name: annotation for name, _, annotation in member_fields(member)}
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
            for field in constructor_fields(held) if field.metadata.get(ADDED)}


def _computing_part[Held](annotation: Annotation, ours: Held, theirs: Held, kept: Collection[str]
                          ) -> tuple[Held | Mapping[str, object], Held | Mapping[str, object]]:
    """What one field, declared `annotation`, holds in two models (`computing_parts`)."""
    if isinstance(ours, Mapping) and isinstance(theirs, Mapping):
        named, names = class_record(ours), class_record(theirs)
        if named is not None and names is not None and named[0] == names[0]:
            mine, other = computing_parts(imported(named[0]), named[1], names[1], kept=kept)
            return {"class": named[0], "fields": mine}, {"class": named[0], "fields": other}
        held = recorded_class(annotation)
        if named is None and names is None and held is not None and record_class(held) is not None:
            return computing_parts(held, ours, theirs, kept=kept)
        return ours, theirs
    kind: type = type(ours)
    if kind is type(theirs) and (held := record_class(kind)) is not None and ours != theirs:
        mine, other = ({field.name: getattr(value, field.name) for field in constructor_fields(held)}
                       for value in (ours, theirs))
        return computing_parts(held, mine, other, kept=kept)
    return ours, theirs
