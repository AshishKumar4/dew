"""Qwix's rule a quantized site reads, as Qwix's providers decide it (`qwix_rule`): read at the calling
module where Qwix intercepts this thread's products, held by a declared derivative's call for its reverse
(`held_rules`, `dew._cache.QWIX_RULES`), and a fact of the scope it answers in (`_rule_here`), each recording
asking it again where it places the path read (`_from_begin`); where a program begins as Qwix decides its
products, an entry fact (`qwix_entry`). Reads Qwix only where some code imported it."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import sys
from collections.abc import Hashable, Iterator
from typing import TYPE_CHECKING, Protocol

from dew import _cache, _facts

if TYPE_CHECKING:
    from qwix import QuantizationRule

_RULED = ("dot_general", "einsum", "dot")
"""Every op of JAX's a quantized site reads Qwix's rule of (`qwix_rule`, `_REACHED`)."""


def interception_token():
    """The providers of Qwix's whose interception this thread is within (`qwix.active_interception_token`:
    one per provider entered, whatever rules they answer, a provider intercepting Qwix's rule queries alone
    among them), None where none is; none where no code imported Qwix, which no provider enters unimported."""
    qwix = sys.modules.get("qwix")
    return None if qwix is None else qwix.active_interception_token()


class _Tree:
    """The module tree a declared call stood in, as its held rules carry it (`_Located.root`): an identity
    alone, holding nothing of the tree (a Linen scope, an nnx model, their parameters), which a cached
    program's rule context would keep alive."""

    __slots__ = ()


class _Captured(Protocol):
    """The providers' rules as Qwix captured them (`qwix.pallas.CapturedRules`)."""

    def rule_at(self, op_name: str, module_path: tuple[str, ...]) -> QuantizationRule | None: ...


@dataclasses.dataclass(frozen=True)
class _Located:
    """Where a declared call's held rules answer from: its providers' `get_rule_at` handlers captured
    (`qwix.pallas.captured_rules`), which answer at any module whenever they are asked, and the module the
    call stood in (`root`, an identity of its tree holding none of it, `_Tree`; `path`), where a read its
    rule makes in no module of its own is placed (`_here`)."""

    captured: _Captured
    root: _Tree
    path: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class HeldRules:
    """Qwix's rules as a declared call held them (`held_rules`): where they answer from (`located`, None
    where no provider intercepted the call) and its providers' dispatch keys stated (`stack`, `_stack`).
    Equal, and hashed, by their statement (`dew._facts.stated`): each op's rule a quantized site reads
    (`_RULED`) at the call and those dispatch keys, which decide every answer, so a trace's key holds
    them."""

    statement: Hashable
    located: _Located | None = dataclasses.field(compare=False)
    stack: Hashable = dataclasses.field(compare=False)


def _rules_held(token) -> HeldRules | None:
    """The rules a declared derivative's call held (`dew._cache.QWIX_RULES`) within its rule where no
    provider entered or left since it began (`token` the one it began within, `QWIX_AROUND`); else None."""
    held = _cache.QWIX_RULES.value
    return held if held is not None and token == _cache.QWIX_AROUND.value else None


_ENTERED: contextvars.ContextVar[tuple | None] = _cache.untraced(
    contextvars.ContextVar("dew_qwix_rule_entered", default=None))
"""The module the rules held now were bound in (`entered`): its root and path, live while they are; no part
of a trace's key (`dew._cache.untraced`), which the facts read beside it place (`_here`)."""


@contextlib.contextmanager
def entered() -> Iterator[None]:
    """Within the block, the rules held as it begins (`dew._cache.QWIX_RULES`) answer for the module it is
    entered in, whoever's, as for the module they were held at (`_here`): a declared call's rule traced past
    the call (a caller's module taking the pullback, none at transposition), a suspended dispatch's call
    (its own module). Bound with every binding of held rules, so each answers for the module its own binding
    was entered in, a module entered within it its own; read only where they hold a located capture, Qwix's
    providers having intercepted their call."""
    held = _cache.QWIX_RULES.value
    bound = _ENTERED.set(None if held is None or held.located is None else _frame())
    try:
        yield
    finally:
        _ENTERED.reset(bound)


def _here(token) -> tuple | None:
    """The calling module's root and path as Qwix's providers match their rules against it
    (`qwix.pallas.current_module_root`, `current_module_path`) where they answer: where they intercept
    (`token`), or a declared call's captured providers where its rules answer (`_rules_held`). There a read
    in the module its rules were bound in (`entered`), or in none, is the call's own module's (`HeldRules`);
    one in any other module is that module's own: a model the rule applies afresh, and a module it enters
    there, whose rule, read where the rule is taken, its transform's trace notes (`watched`). None where
    none answers."""
    held = _rules_held(token)
    if held is None:
        if token is None:
            return None
        frame = _frame()
        _taken_here(frame)
        return frame
    located = held.located
    if located is None:
        return None
    frame = _frame()
    if frame is None:
        return located.root, located.path
    entered = _ENTERED.get()
    if entered is not None and frame[0] is entered[0]:
        if frame[1] == entered[1]:
            return located.root, located.path
        _taken_here(frame)
    return frame


def _frame() -> tuple | None:
    """The current module's root and path as Qwix's providers match their rules against it
    (`qwix.pallas.current_module_root`, `current_module_path`), None outside every module."""
    from qwix import pallas as qwix_pallas

    root = qwix_pallas.current_module_root()
    return None if root is None else (root, qwix_pallas.current_module_path())


_WATCHED: contextvars.ContextVar[tuple[list, ...]] = _cache.untraced(
    contextvars.ContextVar("dew_qwix_rules_watched", default=()))
"""The notes of the transforms this thread is tracing (`watched`), innermost last."""


@contextlib.contextmanager
def watched() -> Iterator[list]:
    """Within the block, a note (truthy once taken) of whether a rule was read in a module it runs in, as
    that module's own (`_here`): a read Qwix's providers answer live there, or one a held binding answers
    in a module entered within the one it was bound in. A transform traced within (a marked call's JVP,
    linearization or transpose, `dew.nn.derivatives._framed`) that took one answers where it is taken."""
    note: list = []
    watching = _WATCHED.set((*_WATCHED.get(), note))
    try:
        yield note
    finally:
        _WATCHED.reset(watching)


def _taken_here(frame: tuple | None) -> None:
    """Note, for every transform being traced (`watched`), that a rule was read at `frame`'s module."""
    if frame is not None:
        for note in _WATCHED.get():
            note.append(frame[1])


def frame_key() -> Hashable:
    """Where a transform traced now is taken, as a rule read in a module of its own answers by it
    (`watched`): the current module's path and the providers' statement (`_stack`); None outside every
    module, and where no code imported Qwix."""
    if sys.modules.get("qwix") is None or (frame := _frame()) is None:
        return None
    return frame[1], _stack(interception_token())


def _path(token) -> tuple | None:
    """The calling module's path as Qwix's providers match their rules against it (`_here`), else None."""
    return None if (here := _here(token)) is None else here[1]


def _answered(op: str, token, path: tuple | None):
    """Qwix's rule for `op` within `token`'s providers at the module `path` names, read only: as a declared
    call's providers answered where its rules answer (`_rules_held`, `CapturedRules.rule_at`), else as the
    providers answer now (`qwix.pallas.get_rule_at`); None where none intercepts."""
    if path is None:
        return None
    held = _rules_held(token)
    if held is not None:
        return None if held.located is None else held.located.captured.rule_at(op, path)
    from qwix import pallas as qwix_pallas

    return qwix_pallas.get_rule_at(op, path)


def held_rules() -> HeldRules:
    """Qwix's rules as they answer here (`qwix_rule`), captured to answer at any module (`HeldRules`): what a
    declared derivative's call holds for the parts of its rule JAX traces past it, past Qwix's interception
    or within another provider's module, and a call Qwix's dispatch is suspended around holds within it
    (`dew._cache.QWIX_RULES`, `dew._cache.unintercepted`), where every read answers them at the module it is
    made in. Each op's rule here and the providers' statement are read through their facts in the caller's
    scope (`_rule_here`, `_providers`): a recording around the call holds on what the rules it holds answer,
    placed from where it began (`_from_begin`), as the reads they answer never reach it."""
    token = interception_token()
    held = _rules_held(token)
    here = _here(token)
    place = None if here is None else ("here", here[1])
    rules = tuple((op, _rule_here(op, place)) for op in _RULED)
    stack = _providers()
    statement = _facts.stated((rules, stack))
    if here is None:
        return HeldRules(statement, None, stack)
    root, path = here
    outer = None if held is None else held.located
    if outer is None:
        from qwix import pallas as qwix_pallas

        captured = qwix_pallas.captured_rules()
    else:
        captured = outer.captured
    # A tree's own identity, never the tree: the call's held one where it stood in that.
    tree = root if isinstance(root, _Tree) else _Tree()
    return HeldRules(statement, _Located(captured, tree, path), stack)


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
    """The root of the calling module's tree as Qwix's providers match their rules against it (`_here`), None
    where none answers: an identity each recording notes as it opens, which tells a path read in its own
    tree from one read in a model applied afresh within it (`_from_begin`), both paths counting from ()."""
    return None if (here := _here(interception_token())) is None else here[0]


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
    return _stack(token), _path(token), statement


def _stack(token) -> Hashable:
    """The dispatch keys of `token`'s providers (their kinds, rules and own options) in the order their
    dispatch falls through them (`qwix.pallas.active_rules`), stated; `_UNSTATED` where one of them states
    none of what decides its ops (`dispatch_key`: routines injected, arrays held), () where none
    intercepts."""
    if token is None:
        return ()
    from qwix import pallas as qwix_pallas

    stack = qwix_pallas.active_rules()
    return _UNSTATED if any(key is None for key in stack) else _facts.stated(stack)


@_facts.scoped_fact(_scope)
def _providers() -> Hashable:
    """The providers whose rules a declared call holds (`held_rules`), stated (`_stack`), as the rules a call
    holds state them where they answer (`_rules_held`): what decides every answer they give, at each module.
    Under a provider stating none of it, what the trace makes is held for no later call."""
    token = interception_token()
    held = _rules_held(token)
    stack = _stack(token) if held is None else held.stack
    if stack == _UNSTATED:
        _facts.unreused()
    return stack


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
