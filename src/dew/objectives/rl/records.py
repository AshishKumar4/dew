"""JSON-compatible episode records for interchange and turn-boundary recovery."""

import functools
import json
import math
from collections.abc import Mapping
from dataclasses import asdict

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


_ABSENT = (-1, -math.inf)
"""A draw's head entry no candidate fills (`Draw.head_ids`, `Draw.head_log_probs`): a sampler keeping fewer
candidates than its head (a greedy step, a top-k under the head) pads its row so."""

_NULL = (None, None)
"""An absent head entry as a JSON record holds it (`_heads`)."""


def _heads(draw: Mapping, absent, written) -> dict:
    """A draw's fields (`asdict`'s, or a draw record read back) with its head entries that are `absent` (an id
    and a likelihood) as `written`: JSON null alike where a record is written, since JSON holds no infinity
    (row 17694: a greedy draw's padded head refused its journal's write), and the draw's own `(-1, -inf)`
    where one is read; every other field as it is."""
    fields = dict(draw)
    ids, likelihoods = fields.get("head_ids"), fields.get("head_log_probs")
    if ids is None or likelihoods is None:
        return fields
    rows = [[written if (index, likelihood) == absent else (index, likelihood)
             for index, likelihood in zip(row_ids, row_likelihoods, strict=True)]
            for row_ids, row_likelihoods in zip(ids, likelihoods, strict=True)]
    fields["head_ids"] = [[entry[0] for entry in row] for row in rows]
    fields["head_log_probs"] = [[entry[1] for entry in row] for row in rows]
    return fields


def _actions_heads(episode: Mapping, absent, written) -> dict:
    """An episode's fields with each of its transitions' action as `_heads` writes or reads a draw's, its
    observations and every other field as they are."""
    fields = dict(episode)
    if "transitions" in fields:
        # A record lacking them is refused by its declaration (`from_record`), never read as no history.
        fields["transitions"] = [{**transition, "action": _heads(transition["action"], absent, written)}
                                 for transition in fields["transitions"]]
    return fields


def record_json(value: Episode | Draw) -> str:
    """`value` as JSON, its fields as `asdict` writes them and its arrays, a draw's routing among them, as
    `routing_json` writes a routing record (nested lists, an object of them by site), an episode's policy as
    the registry records it (`to_record`: a function by its import path): the text
    `episode_from_record` and `draw_record` read back."""
    fields = asdict(value)
    if isinstance(value, Episode):
        fields["sampling"] = to_record(value.sampling, Sampling)
    written = (_actions_heads(fields, _ABSENT, _NULL) if isinstance(value, Episode)
               else _heads(fields, _ABSENT, _NULL))
    return json.dumps(written, allow_nan=False, default=routing_json)


def draw_record(value: Mapping[str, object], sampling: Sampling) -> Draw:
    """Read a draw `asdict` wrote, through its declaration (`from_record`), checked to end as `sampling`,
    its episode's policy, ends one."""
    return from_record(Draw, _heads(section(value, "draw"), _NULL, _ABSENT), dtypes=False).checked(sampling)


def episode_from_record(value: Mapping[str, object]) -> Episode:
    """Read an episode `asdict` wrote, through its declaration (`from_record`), without reconstructing
    actions from rendered text: each action checked to end as the episode's sampling ends one."""
    episode = from_record(Episode, _actions_heads(section(value, "episode"), _NULL, _ABSENT), dtypes=False)
    for transition in episode.transitions:
        transition.action.checked(episode.sampling)
    return episode
