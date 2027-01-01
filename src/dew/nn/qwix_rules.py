"""Qwix's rule a quantized site reads, as Qwix's providers decide it (`qwix_rule`): read at the calling
module where Qwix intercepts this thread's products, held by a declared derivative's call for its reverse
(`held_rules`, `dew._cache.QWIX_RULES`), and a fact of the scope it answers in (`_rule_here`), each recording
asking it again where it places the path read (`_from_begin`); where a program begins as Qwix decides its
products, an entry fact (`qwix_entry`). Reads Qwix only where some code imported it. A rule's query reads
the module at the layers the model stores it at (`stored_rule`), and a decoder's layers run as the rules
select them (`selected_at`)."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Protocol

from dew import _cache, _facts

if TYPE_CHECKING:
    from qwix import QuantizationRule

    from dew.quantization import QuantizedTrace

_RULED = ("dot_general", "einsum", "dot", "ragged_dot")
"""Every op of JAX's a quantized site reads Qwix's rule of (`qwix_rule`, `_REACHED`)."""


def interception_token():
    """The providers of Qwix's whose interception this thread is within (`qwix.active_interception_token`:
    one per provider entered, whatever rules they answer, a provider intercepting Qwix's rule queries alone
    among them), None where none is; none where no code imported Qwix, which no provider enters unimported
    (`dew._cache.qwix_module`, which waits for an import another thread began)."""
    interception = _cache.qwix_module()
    return None if interception is None else interception.active_interception_token()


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


def _here(token) -> tuple | None:
    """The calling module's root and path as Qwix's providers match their rules against it
    (`qwix.pallas.current_module_root`, `current_module_path`) where they answer: where they intercept
    (`token`), or a declared call's captured providers where its rules answer (`_rules_held`). There every
    read is the call's own module's (`HeldRules`), in whichever module of whichever tree it is made and
    wherever the rule is taken: a part of the rule JAX traces once for every call of a span holding it reads
    alike (its transforms cached by the span's body); a model applied there under a provider of its own
    reads live, as that provider's entering ends the held rules' answering (`_rules_held`). None where none
    answers."""
    held = _rules_held(token)
    if held is None:
        return None if token is None else _frame()
    located = held.located
    return None if located is None else (located.root, located.path)


def _frame() -> tuple | None:
    """The current module's root and path as Qwix's providers match their rules against it
    (`qwix.pallas.current_module_root`, `current_module_path`), None outside every module."""
    from qwix import pallas as qwix_pallas

    root = qwix_pallas.current_module_root()
    return None if root is None else (root, qwix_pallas.current_module_path())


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
    calling module's path as their rules are read there (`_path`: a declared call's own where its held rules
    answer, past Qwix's interception too), a declared call's held rules (`_rules_held`), each stated, none
    where there is none, and whether their dispatch stands suspended there (`dew._cache.suspending`: a
    declared backward's held span, whose products no provider takes): a rule read where the program began
    placed beneath it (`_from_begin`), asked again beneath wherever the program is taken, another call's held
    rules answering at that call."""
    token = interception_token()
    held = _rules_held(token)
    return (() if token is None else _stack(token), _path(token), None if held is None else held.statement,
            token is not None and _cache.suspending())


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


@_facts.scoped_fact(_entry)
def qwix_entry() -> tuple:
    """Where a program begins as Qwix decides its products (`_entry`): a fact each program's trace reads as
    it begins, by name (an outer program's, `dew.nn.kernels.options._read_by`; a held span's,
    `dew.nn.derivatives.recorded`), so a program made under one provider stack, at one module, holds there
    alone, though its rule reads within a child's or another provider's scope never reach it; held by
    the recordings opened where it answers alike (its own scope), never by one enclosing it elsewhere. Under
    a provider stating none of what decides its ops, what the trace makes is held for no later call."""
    entry = _entry()
    if entry[0] == _UNSTATED:
        _facts.unreused()
    return entry


_APPLIED_AT: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("dew_rules_applied_at",
                                                                             default=())


@contextlib.contextmanager
def applied_at(path: Sequence[str]) -> Iterator[None]:
    """Within the block, a module applied afresh (its own root: a layer's shape probe,
    `CausalTransformer.residual_dtype`) reads each rule beneath `path`, the scope its model holds it at, as
    its products there do (`stored_rule`): from its own root a rule naming the layer matched nothing."""
    token = _APPLIED_AT.set(tuple(path))
    try:
        yield
    finally:
        _APPLIED_AT.reset(token)


def selected_at(scope: Sequence[str], scopes: Iterable[tuple[str, ...]]) -> tuple[tuple[str, ...], ...]:
    """Which of `scopes`, the modules beneath the one at `scope` (each as its own suffix), the quantization
    the call runs under selects (`QUANTIZED_TRACE`'s policy, `Quantization.rule_for`): what a decoder's
    layer runs as beside its spec and its variables, so like layers a policy selects otherwise run apart
    (`CausalTransformer.scan_keys`, row 21832), one program running a run's. None selected without a
    policy naming its patterns."""
    trace: QuantizedTrace | None = _cache.QUANTIZED_TRACE.value
    policy = None if trace is None else trace.policy
    if policy is None:
        return ()
    return tuple(sorted(each for each in set(scopes) if policy.rule_for((*scope, *each)) is not None))


_DRAWING: contextvars.ContextVar[bool] = contextvars.ContextVar("dew_rules_drawing", default=False)


@contextlib.contextmanager
def drawn_alike() -> Iterator[None]:
    """Within the block, like layers draw their variables fresh under one scan (`decoder_stages`'
    initialization, `CausalTransformer.drawn_like`), whose forward keeps nothing a rule changes: no stored
    variable exists yet to select their rules by (`selected_at`), so a run of them reads its first layer's
    rule (`stored_rule`), where a call over variables runs layers selected otherwise apart."""
    token = _DRAWING.set(True)
    try:
        yield
    finally:
        _DRAWING.reset(token)


def stored_rule(index: Callable[[str], int | None], path: str,
                alike: Callable[[int, int], bool]) -> int | None:
    """The rule `index` gives the module at `path` as the model stores it (`sharding.stored_paths`, beneath
    the scope a module applied afresh is held at, `applied_at`): a scanned run's or a pipeline stage's its
    layers' rule, which their initialization quantized them by (rows 21804, 21830, 21831: a rule naming
    layers by index matched none of a run's, whose products then took none, a float product reading the
    banks stored quantized), the first of rules that quantize alike (`alike`, row 21832: each layer's own
    pattern of one recipe); a run whose layers read rules quantizing otherwise is refused, one program
    running them all, but in a fresh draw (`drawn_alike`)."""
    from dew.nn.sharding import stored_paths

    path = "/".join((*_APPLIED_AT.get(), *([path] if path else [])))
    first, *rest = (index("/".join(each)) for each in stored_paths(tuple(path.split("/")) if path else ()))
    if _DRAWING.get() or all(rule == first or (rule is not None and first is not None and alike(rule, first))
                             for rule in rest):
        return first
    raise ValueError(f"the layers of the scanned run at {path} read quantization rules that quantize "
                     f"otherwise ({', '.join(map(str, sorted({first, *rest}, key=str)))}), where one program "
                     "runs them all: select every layer of a run alike")
