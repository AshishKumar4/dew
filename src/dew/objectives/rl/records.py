"""JSON-compatible episode records for interchange and turn-boundary recovery."""

import functools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass

from dew._records import finite, listed, record as section
from dew.inference.rollouts import Draw, routing_json
from dew.registry import from_record, to_record
from dew.sampling.text import Sampling

from .episodes import Episode
from .sessions import json_object

reals = functools.partial(listed, read=finite, what="a list of finite numbers")
"""One list of finite numbers: a row's likelihoods (`listed`), as an interchange record states them."""

messages = functools.partial(listed, read=json_object, what="a list of chat messages")
"""A list of chat messages, each a JSON object (`listed`, `json_object`)."""


_ABSENT = {"head_ids": -1, "head_log_probs": -math.inf}
"""A draw's head entry no candidate fills, by the field that holds it: a sampler keeping fewer candidates than
its head (a greedy step, a top-k under the head) pads its row so, and a record holds null for both, since JSON
holds no infinity (row 17694: a greedy draw's padded head refused its journal's write)."""

_NULL = dict.fromkeys(_ABSENT)


def _heads(draw: Mapping, held: Mapping[str, float | None], written: Mapping[str, float | None]
           ) -> Mapping[str, object]:
    """`draw`'s fields, each head entry `held` names by its field as `written` has it."""
    return {**draw, **{name: [[written[name] if entry == held[name] else entry for entry in row]
                              for row in rows]
                       for name in _ABSENT if (rows := draw.get(name)) is not None}}


def _plain(value) -> Mapping[str, object] | Sequence:
    """What JSON writes of a record's value it has no form for: a policy as the registry records it (a
    function by its import path), another dataclass its fields, a draw's absent head entries null, and an
    array, a draw's routing, as `routing_json` does (nested lists, an object of them by site)."""
    if isinstance(value, Sampling):
        return to_record(value, Sampling)
    if not is_dataclass(value):
        return routing_json(value)
    held = {each.name: getattr(value, each.name) for each in fields(value)}
    return _heads(held, _ABSENT, _NULL) if isinstance(value, Draw) else held


def record_json(value: Episode | Draw) -> str:
    """`value` as the JSON text `episode_from_record` and `draw_record` read back: each field of it and of the
    dataclasses it holds (`_plain`)."""
    return json.dumps(value, allow_nan=False, default=_plain)


def draw_record(value: Mapping[str, object], sampling: Sampling) -> Draw:
    """Read a draw `record_json` wrote, through its declaration (`from_record`), checked to end as `sampling`,
    its episode's policy, ends one."""
    return from_record(Draw, _heads(section(value, "draw"), _NULL, _ABSENT), dtypes=False).checked(sampling)


def episode_from_record(value: Mapping[str, object]) -> Episode:
    """Read an episode `record_json` wrote, through its declaration (`from_record`), without reconstructing
    actions from rendered text: each action checked to end as the episode's sampling ends one."""
    held = dict(section(value, "episode"))
    if isinstance(transitions := held.get("transitions"), list):
        # A record lacking them is refused by its declaration, never read as no history.
        held["transitions"] = [{**turn, "action": _heads(turn["action"], _NULL, _ABSENT)}
                               for turn in transitions]
    episode = from_record(Episode, held, dtypes=False)
    for transition in episode.transitions:
        transition.action.checked(episode.sampling)
    return episode
