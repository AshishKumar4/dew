"""Qwix's rule a quantized site reads, as Qwix's providers decide it (`qwix_rule`): read at the calling
module where Qwix intercepts this thread's products, held by a declared derivative's call for its reverse
(`held_rules`, `dew._cache.QWIX_RULES`), and a fact of the scope it answers in (`_rule_here`), each recording
asking it again where it places the path read (`_from_begin`); where a program begins as Qwix decides its
products, an entry fact (`qwix_entry`). Reads Qwix only where some code imported it."""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Hashable

from dew import _facts

_RULED = ("dot_general", "einsum", "dot")
"""Every op of JAX's a quantized site reads Qwix's rule of (`qwix_rule`, `_REACHED`)."""


def interception_token():
    """The providers of Qwix's whose interception this thread is within (`qwix.active_interception_token`:
    one per provider entered, whatever rules they answer, a provider intercepting Qwix's rule queries alone
    among them), None where none is; none where no code imported Qwix, which no provider enters unimported."""
    qwix = sys.modules.get("qwix")
    return None if qwix is None else qwix.active_interception_token()


@dataclasses.dataclass(frozen=True)
class HeldRules:
    """Qwix's rule of each op a quantized site reads, as a declared call held them (`held_rules`), none
    among them as authoritative as the rest: equal, and hashed, by their statement (`dew._facts.stated`: a
    rule's lists and mappings stated canonically), so a trace's key holds them; the rules themselves beside
    it."""

    statement: Hashable
    rules: tuple = dataclasses.field(compare=False)


def _rules_held(token) -> HeldRules | None:
    """The rules a declared derivative's call held (`dew._cache.QWIX_RULES`) within its rule where no
    provider entered or left since it began (`token` the one it began within, `QWIX_AROUND`); else None."""
    from dew._cache import QWIX_AROUND, QWIX_RULES

    held = QWIX_RULES.value
    return held if held is not None and token == QWIX_AROUND.value else None


def _path(token) -> tuple | None:
    """The calling module's path as Qwix's providers match their rules against it
    (`qwix.pallas.current_module_path`) where they intercept (`token`) and no declared call's rules answer
    (`_rules_held`); else None."""
    if token is None or _rules_held(token) is not None:
        return None
    from qwix import pallas as qwix_pallas

    return qwix_pallas.current_module_path()


def _answered(op: str, token, path: tuple | None):
    """Qwix's rule for `op` within `token`'s providers at the module `path` names: a declared call's held
    one where it answers (`_rules_held`), else the providers' own, read only (`qwix.pallas.get_rule_at`), None
    where none intercepts."""
    held = _rules_held(token)
    if held is not None:
        return next(rule for name, rule in held.rules if name == op)
    if path is None:
        return None
    from qwix import pallas as qwix_pallas

    return qwix_pallas.get_rule_at(op, path)


def held_rules() -> HeldRules:
    """Each op's rule a quantized site reads (`_RULED`) as Qwix's rule answers here (`qwix_rule`), read only:
    what a declared derivative's call holds for its rule, which JAX may trace past Qwix's interception or
    within another provider's module (`dew._cache.QWIX_RULES`); its call's own reads reach the recordings
    around it, as its rule runs outside what it holds."""
    token = interception_token()
    path = _path(token)
    rules = tuple((op, _answered(op, token, path)) for op in _RULED)
    return HeldRules(_facts.stated(rules), rules)


def suspended_rules() -> HeldRules:
    """`held_rules` read through the rule's fact in the caller's scope (`_rule_here`): what a call Qwix's
    dispatch is suspended around holds within it (`dew._cache.unintercepted`), where every read answers
    them and none reaches a recording around the call, which holds on these instead."""
    place = None if (path := _path(interception_token())) is None else ("here", path)
    rules = tuple((op, _rule_here(op, place)) for op in _RULED)
    return HeldRules(_facts.stated(rules), rules)


def _scope() -> tuple:
    """The scope Qwix's rule answers in: this thread's providers (`interception_token`) and the rules a
    declared call held where they answer (`_rules_held`)."""
    token = interception_token()
    return token, _rules_held(token)


def qwix_rule(op: str = "dot_general"):
    """Qwix's rule for `op` at the calling module where Qwix intercepts this thread's products, or as a
    declared derivative's call held it for its reverse (`held_rules`), None elsewhere and where none matches:
    every quantized site's one read of its rule (`dew.nn.attention_quantized.owner`, `dew.nn.dense`'s
    layers, `_quantized`), alike under Dew's quantization and a model Qwix quantizes directly, unmatched and
    unintercepted as matched. A fact (`_rule_here`) whose answers hold within the scope they are read in
    (`_scope`), each recording asking it again at the module it was read at as placed from where that
    recording began (`_from_begin`): a held span taken in a sibling module asks at the sibling's, a
    restarted program at the child root it applies wherever it is called; two providers' entries two scopes,
    a program holding where it began (`qwix_entry`); a value made outside Qwix's interception holds on its
    None, asked again where one opens; a trace around a quantized model's call (a `dew.jit` step) holds on
    what it reads itself, never on the rules the call's provider answers."""
    token = interception_token()
    rule = _rule_here(op, None if (path := _path(token)) is None else ("here", path))
    if token is None or _rules_held(token) is not None:
        return rule
    from qwix import pallas as qwix_pallas

    # The providers' own selection, counted as Qwix's ops count theirs (`get_unused_rules`): the rule read.
    return qwix_pallas.get_current_rule(op)


def _placed_path(token, place: tuple | None) -> tuple | None:
    """The module path `place` names (`_rule_here`'s): `("here", path)` the calling module's own, as read,
    and `("at", path)` that path, `("within", suffix)` the calling module's path and `suffix` beneath it,
    None the calling module's (`_path`), as a read where no path answers (outside Qwix's interception, a
    declared call's held rules) is asked again."""
    here = _path(token)
    if place is None or place[0] != "within":
        return here if place is None else place[1]
    return None if here is None else (*here, *place[1])


@_facts.noted
def _root():
    """The root of the calling module's tree where Qwix intercepts (`qwix.pallas.current_module_root`), None
    elsewhere: an identity each recording notes as it opens, which tells a path read in its own tree from
    one read in a model applied afresh within it (`_from_begin`), both paths counting from ()."""
    if interception_token() is None:
        return None
    from qwix import pallas as qwix_pallas

    return qwix_pallas.current_module_root()


def _from_begin(question: tuple, opened) -> tuple:
    """`_rule_here`'s question as a recording that opened as `opened` holds it (`dew._facts.Located`): a
    path read in the tree the recording began in (`_root`) beneath the module it began at (`_entry`'s
    path) as `("within", suffix)`, asked again beneath wherever its value is taken (a held span's
    sibling); any other, read in a model applied afresh (its own root) or outside where it began, `("at",
    path)`, asked there wherever it is taken. A question placed `at` stays so."""
    op, place = question
    path = _placed_path(interception_token(), place)
    if place is None or path is None or place[0] == "at":
        return question
    begun = opened.get(_entry)
    start = None if begun is None else begun[1]
    if (start is None or _root() is not opened.get(_root)
            or tuple(path[:len(start)]) != tuple(start)):
        return op, ("at", tuple(path))
    return op, ("within", tuple(path[len(start):]))


@_facts.scoped_fact(_scope, located=_from_begin)
def _rule_here(op: str, place: tuple | None):
    """Qwix's rule for `op` as it answers at the module `place` names (`_placed_path`, `_answered`), read
    only: what a recording holds and asks again (`qwix_rule`'s fact), placed from where it began
    (`_from_begin`)."""
    token = interception_token()
    return _answered(op, token, _placed_path(token, place))


_UNSTATED = "unstated"
"""The providers' stack as `_entry` answers it where one of them states none of what decides its ops: what
a program made under it is made under is held for no later call (`dew._facts.unreused`)."""


def _entry() -> tuple:
    """Where a program begins as Qwix decides its products: the active providers' dispatch keys (their kinds,
    rules and own options) in the order their dispatch falls through them (`qwix.pallas.active_rules`), the
    calling module's path (`_path`), and a declared call's held rules (`_rules_held`), each stated, none where
    there is none."""
    token = interception_token()
    held = _rules_held(token)
    statement = None if held is None else held.statement
    if token is None:
        return (), None, statement
    from qwix import pallas as qwix_pallas

    stack = qwix_pallas.active_rules()
    # A provider stating none of what decides its ops (`dispatch_key`: routines injected, arrays held).
    stated = _UNSTATED if any(key is None for key in stack) else _facts.stated(stack)
    return stated, _path(token), statement


@_facts.entry_fact
@_facts.scoped_fact(_entry)
def qwix_entry() -> tuple:
    """Where a program begins as Qwix decides its products (`_entry`): a fact each program's trace reads as
    it begins (`dew._facts.entry_fact`), so a program made under one provider stack, at one module, holds
    there alone, though its rule reads within a child's or another provider's scope never reach it; held by
    the recordings opened where it answers alike (its own scope), never by one enclosing it elsewhere. Under
    a provider stating none of what decides its ops, what the trace makes is held for no later call."""
    entry = _entry()
    if entry[0] == _UNSTATED:
        _facts.unreused()
    return entry
