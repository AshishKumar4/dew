"""Walkers stating a value by its parts (a fact's answer, a hook's key, a static's holding) take a part the
value holds again once, and a part holding itself as itself: a graph sharing its parts at every level is
stated in its parts' size, not its paths' (a run's state walked by its paths held a host 38 minutes and
249 GB), and a cycle ends."""

import dataclasses

from dew import _facts
from dew.nn.kernels import value_json


@dataclasses.dataclass(frozen=True)
class _Pair:
    left: object
    right: object


def _shared(depth: int, pair=lambda left, right: (left, right)):
    """A graph `depth` levels deep, each level holding the one below twice: 2 ** depth paths, few parts."""
    part = pair(1, 2)
    for _ in range(depth):
        part = pair(part, part)
    return part


def test_a_fact_answer_sharing_its_parts_at_every_level_states_in_its_parts_size():
    stated = _facts.stated(_shared(18))
    assert len(repr(stated)) < 2_000, len(repr(stated))
    assert stated == _facts.stated(_shared(18))
    assert stated != _facts.stated(_shared(17))


def test_a_fact_answers_mappings_state_their_shared_parts_alike_whatever_order_built_them():
    """Two equal mappings built in two orders, each holding a part again, state alike, and unequal ones
    apart: their entries are taken in one order before a part held again is numbered."""
    shared, other = (1, 2), (3, 4)
    first = _facts.stated({"a": shared, "b": other, "c": shared})
    assert first == _facts.stated({"c": shared, "b": other, "a": shared})
    assert first != _facts.stated({"b": other, "a": shared, "c": other})


def test_a_fact_answer_holding_itself_states_by_itself():
    held: list = [1]
    held.append(held)
    stated = _facts.stated(held)
    assert stated[0] == 1 and stated[1] != _facts.stated([1, [1]])


def test_a_hook_bundle_sharing_its_parts_at_every_level_keys_in_its_parts_size():
    key = value_json.held_key(_shared(18, _Pair), [])
    assert len(repr(key)) < 4_000, len(repr(key))
    assert key == value_json.held_key(_shared(18, _Pair), [])
    assert key != value_json.held_key(_shared(17, _Pair), [])
