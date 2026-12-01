"""How a decision row writes a value as text (`dew.decision.layout`'s segments): a state, instructions and
descriptions by their `Render` policy and `Values`, a conversation by its `Turns`, an option's name
normalized, a long list's entries with their places, and how an option line compares a name with its
description."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Literal

from dew._records import JSON

if TYPE_CHECKING:
    from dew.decision.layout import Render, Specials, State, Turns, Values


def render(value: JSON) -> str:
    """Return a value as the model reads it: text as it is, and anything structured as JSON."""
    match value:
        case str():
            return value
        case _:
            return json.dumps(value, ensure_ascii=False)


_WORDS = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|[\s_\-]+")


def normalized(name: str, policy: Literal["as_is", "words", "lower"]) -> str:
    """An option's `name` as `policy` writes it (`Values.names`): `words` splits it at its separators and
    camel-case humps, `lower` also lowers it; a name of separators alone stays as it is."""
    if policy == "as_is":
        return name
    words = " ".join(word for word in _WORDS.split(name) if word)
    return (words.lower() if policy == "lower" else words) or name


def empty_value(value: JSON) -> bool:
    """Whether `value` is empty, as `Values.empty` reads it: None, a string of whitespace, or a list or
    mapping holding nothing."""
    match value:
        case None:
            return True
        case str():
            return not value.strip()
        case list() | dict():
            return not value
        case _:
            return False


def rendered(value: JSON, policy: Render, specials: Specials, values: Values | None = None) -> str:
    """`value` as a segment writes it: `question`, a question layout's text (`render`) without the
    marker's text; `compact`, a joint row's sorted compact JSON; `entry`, a release's entry (a string
    stripped, any other value indented JSON, None nothing); `state`, a release's state (a string as
    it is, any other value indented JSON, None nothing); and as fastino GLiDE's prompt writes them:
    `json`, its state (a string as it is, any other value JSON, `render`); `plain`, an option's description
    (`json`'s, None and the empty string nothing); `fields`, its instructions (an object a `key: value`
    line each, a value not a string as JSON, None nothing, any other value as `render` writes it); `text`,
    a score's level (Python's `str` of it). `values` first (`Values`): an empty value as its substitute, a
    list of more entries than it indexes as one indexed line each, each entry written by `policy`."""
    if values is not None and values.empty is not None and empty_value(value):
        return values.empty
    if values is not None and values.positions is not None:
        value = positioned(value, values.positions)
    match value:
        case list() if values is not None and values.indexed is not None and len(value) > values.indexed:
            return "\n".join(values.item.format(index=at, value=rendered(entry, policy, specials))
                             for at, entry in enumerate(value, start=values.start))
    if policy == "question":
        return render(value).replace(specials.marker_text, " ")
    if policy == "compact":
        return compact(value)
    if policy == "json":
        return render(value)
    if policy == "text":
        return str(value)
    if policy == "plain":
        return "" if value is None or value == "" else render(value)
    if policy == "fields":
        match value:
            case dict():
                return "\n".join(f"{key}: {render(entry)}" for key, entry in value.items())
            case None:
                return ""
            case _:
                return render(value)
    match value:
        case None:
            return ""
        case str():
            return value.strip() if policy == "entry" else value
        case _:
            return json.dumps(value, ensure_ascii=False, indent=2)


def turned(value: JSON, turns: Turns, values: Values, specials: Specials) -> str:
    """`value`, a conversation, as `turns` writes it, its turns one after another: nothing for an empty
    state, or `values.empty` where that is given; a state that is no list of `{"role", "content"}` turns
    is refused (ValueError)."""
    if empty_value(value):
        return "" if values.empty is None else values.empty
    match value:
        case list() if all(isinstance(turn, dict) and {"role", "content"} <= turn.keys() for turn in value):
            written = []
            for turn in value:
                assert isinstance(turn, dict)
                role = turns.roles.get(str(turn["role"]), str(turn["role"]))
                content = rendered(turn["content"], turns.content, specials)
                written.append(turns.open.format(role=role) + content + turns.close.format(role=role))
            return "".join(written)
        case _:
            raise ValueError("a state written as turns is a list of {'role': ..., 'content': ...} turns, "
                             f"not {json.dumps(value, ensure_ascii=False)[:80]}")


def written_state(value: JSON, segment: State, specials: Specials) -> str:
    """`value`, the state, as `segment` writes it: as chat turns where it has them (`State.turns`), else
    by its `render` (`rendered`), either under its `values`."""
    if segment.turns is not None:
        return turned(value, segment.turns, segment.values, specials)
    return rendered(value, segment.render, specials, segment.values)


def compact(value: JSON) -> str:
    """A value as the joint layout renders it: text as it is, anything else as compact JSON with
    sorted keys."""
    match value:
        case str():
            return value
        case _:
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


LABEL_LIKE = re.compile(r"^(?:\(?[A-Za-z][\).]?|\(?\d{1,3}[\).]?|option[_ ]?\d{1,3}|opt[_ ]?\d{1,3})$", re.I)
"""An option name that is a label itself (`OptionLines.unnamed`): a letter or a number of up to three digits,
in brackets or before `)` or `.`, or `option` or `opt` and a number."""


def alike(text: str, name: str) -> bool:
    """Whether a description `text` reads as its option's `name` (`OptionLines.alike`): alike once each is
    lowered and its runs of spaces, `_` and `-` are one space."""
    def spelled(value: str) -> str:
        return re.sub(r"[\s_\-]+", " ", value).strip().lower()

    return spelled(text) == spelled(name)


def positioned(value: JSON, least: int) -> JSON:
    """`value` with every list of at least `least` entries written with each entry's place
    (`Values.positions`): an object's first key `_index`, any other entry, an object of an `_index` of its
    own among them, `{"_index": place, "value": entry}`."""
    match value:
        case list():
            entries = [positioned(entry, least) for entry in value]
            if len(entries) < least:
                return entries
            # An object of its own `_index` keeps it, its place beside it as any other entry's is.
            return [{"_index": at, **entry} if isinstance(entry, dict) and "_index" not in entry
                    else {"_index": at, "value": entry} for at, entry in enumerate(entries)]
        case dict():
            return {key: positioned(entry, least) for key, entry in value.items()}
        case _:
            return value
