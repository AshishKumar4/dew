"""The facts a trace reads of the process or its host (`traced_fact`), recorded as they are read
(`recording`), so a value made from them holds where each answers as it did (`still`) and is read again
wherever it is taken (`replay`): what `dew._cache.holding` holds a value with. Imports no JAX as it loads,
as the device module that declares most facts (`dew.nn.kernels.generation`) does not."""

import contextlib
import contextvars
import dataclasses
import enum
import functools
import threading
from collections.abc import Callable, Hashable, Iterator, Mapping
from types import MappingProxyType
from typing import NamedTuple

from dew._interrupts import interrupts_held
from dew._records import scoped

type Facts = Mapping[Hashable, tuple[Callable[[], Hashable], Hashable]]
"""The facts a making read (`recording`): each by its reader and question, with a reader asking it again
and the answer it got."""

type Held[Value] = tuple[Value, Facts]
"""A held value with the facts its making read (`holding`)."""

type Scope = Callable[[], Hashable]
"""What names the context a scoped fact's answers hold in (`scoped_fact`): a token, None outside it."""


class _Open(NamedTuple):
    """An open `recording`: the facts read within it, and each scope's token as it opened (`_SCOPES`)."""

    reads: dict[Hashable, tuple[Callable[[], Hashable], Hashable]]
    opened: Mapping[Scope, Hashable]


_RECORDINGS: contextvars.ContextVar[tuple[_Open, ...]] = contextvars.ContextVar("fact_recordings", default=())
"""Each open `recording`, innermost last: what a trace records into, no trace reads, so a trace held by its
state (`dew.nn.kernels.options.trace_context`) is held in any recording's scope (`recording` registers it
`dew._cache.untraced` as it first sets it: this module imports no JAX as it loads)."""

_SCOPES: dict[Scope, None] = {}
"""Every scoped fact's scope (`scoped_fact`), in declaration order: what a recording notes as it opens."""

_SCOPED: dict[str, Scope] = {}
"""Each scoped fact's scope by the fact's name, as its recorded keys lead with it (`replay`)."""

type Located = Callable[[tuple, Mapping[Scope, Hashable]], tuple]
"""A scoped fact's question as a recording opened as `opened` holds it (`scoped_fact`'s `located`), from its
question as read here: what it asks again where that recording's value is taken."""

_LOCATED: dict[str, tuple[Located, Callable]] = {}
"""Each fact whose question a recording holds as it was placed (`Located`), its reader beside it, by the
fact's name: what `replay` places each one again by."""

_LOCK = threading.Lock()
"""Guards concurrent reads and writes of shared `Facts` recording dicts when a block's context is copied
into worker threads."""


_PLAIN = frozenset({str, int, float, bool, bytes, type(None)})
"""The types whose values state themselves (`stated`), told by the type alone: most of what a fact is asked
and answers is made of them."""
_JAX = None
_STATED_DEPS: tuple[type, type, type] | None = None


def _jax():
    """Lazily import `jax` once, keeping module import free of JAX and avoiding per-call `sys.audit` hooks."""
    global _JAX
    if _JAX is None:
        import jax

        _JAX = jax
    return _JAX


def _stated_deps() -> tuple[type, type, type]:
    """Lazily resolve `(jax.Array, dew._cache.Same, dew.nn.kernels.targets.GpuTarget)` once, avoiding
    per-call `import` statements (and `sys.audit` hooks) while keeping module import free of JAX."""
    global _STATED_DEPS
    if _STATED_DEPS is None:
        jax = _jax()

        from dew._cache import Same
        from dew.nn.kernels.targets import GpuTarget

        _STATED_DEPS = (jax.Array, Same, GpuTarget)
    return _STATED_DEPS


def _plain(members: tuple) -> bool:
    return all(type(member) in _PLAIN for member in members)


_LAST_STATED_RULES: tuple[tuple, tuple] | None = None


def _is_plain_rules(rules) -> bool:
    """Whether `rules` is an immutable tuple of `(str, str | None | tuple[str, ...])` pairs."""
    if type(rules) is not tuple:
        return False
    for pair in rules:
        if type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str:
            return False
        axis = pair[1]
        if axis is None or type(axis) is str:
            continue
        if type(axis) is not tuple:
            return False
        for axis_name in axis:
            if type(axis_name) is not str:
                return False
    return True


def stated_rules(rules) -> tuple:
    """`tuple(map(stated, rules))`, fast-pathed by identity for immutable plain logical-axis rules."""
    global _LAST_STATED_RULES
    cached = _LAST_STATED_RULES
    if cached is not None and cached[0] is rules:
        return cached[1]
    if _is_plain_rules(rules):
        _LAST_STATED_RULES = (rules, rules)
        return rules
    return tuple(map(stated, rules))


def stated(value) -> Hashable:
    """`value` as a fact's answer or question is held and compared: by its contents, equal wherever they
    are however often its holder is built anew (a reader returning a fresh mapping): a hashable value by
    itself, a mapping, sequence or set by its members, a dataclass by its type and fields; an array, which a
    program reading it closes over, by itself (`Same`), as an object that states none of these is. A part
    it holds again (a graph sharing a part) is stated whole once and then by its place among those first
    stated (`Again`), so a graph sharing its parts at every level states in time and size linear in its
    parts, not in its paths (an answer two levels of which shared each part grew exponentially); a part
    holding itself, which no contents state, by itself (`Same`). A plain value (`_PLAIN`), an `Enum`, and a
    flat tuple of plain values state themselves wherever they sit, told before any part is walked."""
    top = type(value)
    if top in _PLAIN:
        return value
    if top is tuple and _plain(value):
        return value
    if isinstance(value, enum.Enum):
        return value
    jax_array, same_cls, gpu_target = _stated_deps()
    if top is gpu_target:
        return value._rime_handle

    # Keep each part alive while walking the graph. Its index becomes readable once
    # stated, so a back edge to an unfinished part still means the object itself.
    first: dict[int, tuple[object, int | None]] = {}

    def state(value) -> Hashable:
        kind = type(value)
        # A plain value, Enum, and a tuple of them state themselves wherever they sit, never a place among
        # parts (`Again`): a question a restart asks again holds them as its arguments (a module's path).
        if kind in _PLAIN:
            return value
        if kind is tuple:
            if _plain(value):
                return value
        elif kind is not list and kind is not dict:
            if isinstance(value, enum.Enum):
                return value
            if kind is gpu_target:
                return value._rime_handle
            if isinstance(value, jax_array):
                return same_cls(value)
            if (kind is not set and kind is not frozenset and kind is not MappingProxyType
                    and not isinstance(value, Mapping | list | tuple | set | frozenset)
                    and (not dataclasses.is_dataclass(value) or isinstance(value, type))):
                return value if kind.__hash__ is not None else same_cls(value)
        at = id(value)
        if (held := first.get(at)) is not None:
            return same_cls(value) if held[1] is None else Again(held[1])
        position = len(first)
        first[at] = (value, None)
        if isinstance(value, dict | MappingProxyType | Mapping):
            # Sort before numbering the parts, independently of insertion order.
            statement = tuple((key, state(answer)) for key, answer in sorted(
                value.items(), key=lambda entry: repr(entry[0])))
        elif isinstance(value, list | tuple):
            statement = tuple(map(state, value))
        elif isinstance(value, set | frozenset):
            statement = frozenset(map(state, sorted(value, key=repr)))
        else:
            fields = dataclasses.fields(value)
            statement = kind, tuple(state(getattr(value, field.name)) for field in fields)
        first[at] = (value, position)
        return statement

    return state(value)


@dataclasses.dataclass(frozen=True)
class Again:
    """A part `stated` holds again: the place of its whole statement among the parts first stated."""

    place: int


@contextlib.contextmanager
def recording(*, alone: bool = False) -> Iterator[Facts]:
    """Each fact read within the block (`traced_fact`), by its reader and question, with the answer it got
    (`stated`): what a trace kept for a later one read, which holds where each answers as it did (`still`).
    Reads reach every enclosing recording unless `alone` starts a new stack. Validation of a provisional
    disk entry uses that scope and replays its reads only if the entry is accepted."""
    from dew import _cache

    _cache.untraced(_RECORDINGS)
    opened = _Open({}, MappingProxyType({scope: scope() for scope in _SCOPES}))
    with scoped(_RECORDINGS, (opened,) if alone else (*_RECORDINGS.get(), opened)):
        yield opened.reads


UNREUSED = "dew._facts.unreused"
"""The key a recording holds where what it makes may be held for no later call (`unreused`)."""


def unreused() -> None:
    """Hold what each open recording makes for no later call: its trace read what no fact states (a
    provider stating none of what decides its ops, `dew.nn.qwix_rules.qwix_entry`). Such a recording never
    holds (`still`, `reusable`): a program made within it is kept neither for a later call nor for another
    process, made again at each."""
    with interrupts_held(), _LOCK:
        for each in _RECORDINGS.get():
            each.reads[UNREUSED] = (lambda: True, False)


def reusable(reads: Facts) -> bool:
    """Whether what a recording made (`reads`, its facts) may be held for a later call (`unreused`)."""
    return UNREUSED not in copied(reads)


def _reaching(scope: Scope | None) -> tuple[_Open, ...]:
    """The open recordings a fact of `scope` read now reaches: every one for an unscoped fact, a scoped one's
    those opened within the scope it answers in now (its token as they opened as now), so an answer a
    library gives within its own call never reaches a recording around the call."""
    recordings = _RECORDINGS.get()
    if scope is None or not recordings:
        return recordings
    now = scope()
    return tuple(filter(lambda each: scope in each.opened and each.opened[scope] == now, recordings))


def _key(name: str, question: tuple, named: Mapping) -> tuple:
    """A fact's key in a recording: its name and question. A positional question made of scalars has no
    shared parts; its empty keyword mapping states as (), just as a restored recording expects."""
    return name, (question, ()) if not named and _plain(question) else stated((question, named))


def _placed(held: Mapping[Hashable, tuple[Callable[[], Hashable], Hashable]],
            opened: Mapping[Scope, Hashable]) -> Mapping[Hashable, tuple[Callable[[], Hashable], Hashable]]:
    """`held`, facts a recording read, as a recording opened as `opened` holds them: each fact whose question
    a recording holds as it was placed (`_LOCATED`) placed for this one, asked again as it places it;
    `held` itself where it holds none such."""
    has_located = False
    if _LOCATED:
        for key in held:
            if isinstance(key, tuple) and isinstance(key[0], str) and key[0] in _LOCATED:
                has_located = True
                break
    if not has_located:
        return held
    placed = {}
    for key, answered in held.items():
        if not (isinstance(key, tuple) and isinstance(key[0], str) and key[0] in _LOCATED):
            placed[key] = answered
            continue
        located, reader = _LOCATED[key[0]]
        question, named = key[1]
        asked, named = located(tuple(question), opened), dict(named)
        placed[_key(key[0], asked, named)] = (
            lambda asked=asked, named=named, reader=reader: stated(reader(*asked, **named))), answered[1]
    return placed


def detached() -> contextlib.AbstractContextManager[None]:
    """Detach this thread's context from any enclosing `recording` stacks so background workers neither
    pollute nor concurrently mutate a caller's live `Facts` dicts."""
    return scoped(_RECORDINGS, ())


def copied(reads: Facts) -> Facts:
    """Read-only snapshot of `reads` (`Facts`) taken once under `_LOCK`; already-frozen snapshots return in
    O(1) without recopying."""
    if isinstance(reads, MappingProxyType):
        return reads
    with interrupts_held(), _LOCK:
        return MappingProxyType(dict(reads))


def is_recording() -> bool:
    """Whether any `recording` scope is open in this context."""
    return bool(_RECORDINGS.get())


def typed(answer: Hashable) -> Hashable:
    """`answer` (a stated one, `stated`) with each member's type beside it, its tuples' and sets' members'
    too: an equal value of another type (`1` and `True`, `(1,)` and `(True,)`, `0` and `0.0`), which a
    program reading it computes otherwise with, is another answer. The identity a fact's answer is compared
    (`alike`) and keyed (`still_or_answered`, `answered`, `recorded`) by (row 21717)."""
    kind = type(answer)
    if isinstance(answer, tuple) and kind is tuple:
        return tuple, tuple(map(typed, answer))
    if isinstance(answer, frozenset) and kind is frozenset:
        return frozenset, frozenset(map(typed, answer))
    return kind, answer


def alike(now: Hashable, held: Hashable) -> bool:
    """Whether a fact answering `now` answers as it did when it answered `held`: their `typed` identities
    equal, the same answer at once and a tuple member by member, building none on the common path."""
    if now is held:
        return True
    kind = type(now)
    if kind is not type(held):
        return False
    if isinstance(now, tuple) and isinstance(held, tuple) and kind is tuple:
        return len(now) == len(held) and all(map(alike, now, held))
    return typed(now) == typed(held) if kind is frozenset else now == held


def _matches(entry: tuple[Callable[[], Hashable], Hashable]) -> bool:
    return alike(entry[0](), entry[1])


def still(reads: Facts) -> bool:
    """Whether each fact of `reads` (a `recording`'s) answers now as it did when it was read."""
    held = copied(reads)
    return UNREUSED not in held and all(map(_matches, held.values()))


def still_or_answered(reads: Facts) -> frozenset[tuple[Hashable, Hashable]] | None:
    """Return None when every fact of `reads` still matches its recorded answer (`alike`, without allocating
    sets), else the frozenset of current `(question, current_answer)` pairs, each answer `typed`
    (`answered`)."""
    frozen = copied(reads)
    if not frozen:
        return None
    entries = tuple(frozen.items())
    for index, (question, (asked, answer)) in enumerate(entries):
        current = asked()
        if not alike(current, answer):
            out: list[tuple[Hashable, Hashable]] = [(q, typed(a)) for q, (_, a) in entries[:index]]
            out.append((question, typed(current)))
            for q, (fn, _) in entries[index + 1:]:
                out.append((q, typed(fn())))
            return frozenset(out)
    return None


def answered(reads: Facts) -> frozenset[tuple[Hashable, Hashable]]:
    """Each fact of `reads` (a `recording`'s) by its question with what it answers now: where a value made
    under other answers is held apart (`dew._cache.holding`, a program's compiles), and held still where these
    are `recorded`'s."""
    return frozenset((question, typed(asked())) for question, (asked, _) in copied(reads).items())


def recorded(reads: Facts) -> frozenset[tuple[Hashable, Hashable]]:
    """Each fact of `reads` (a `recording`'s) by its question with the answer it was read with: `answered`'s
    where every one answers alike (`still`)."""
    return frozenset((question, typed(answer)) for question, (_, answer) in copied(reads).items())


def of(fact: Callable, reads: Facts) -> Facts:
    """The facts of `reads` that `fact`, a declared fact (`traced_fact`), answered: what a holder judges
    of a value by one fact alone (a program's executables by the refusals of the launches its trace read,
    `dew.nn.kernels.options`)."""
    name = f"{fact.__module__}.{fact.__qualname__}"
    return MappingProxyType({key: answered for key, answered in copied(reads).items()
                             if isinstance(key, tuple) and key[0] == name})


def replay(reads: Facts) -> None:
    """`reads`, a held value's (`recording`'s), recorded into each open recording a read of each now reaches
    (`_reaching`), as if read again: a trace taking a held value read what its making read."""
    recordings = _RECORDINGS.get()
    if not recordings:
        return
    frozen = copied(reads)
    if not frozen:
        return
    # Avoid generator expressions (`any(...)`) here: short-circuiting closes the generator under GC, and an
    # interrupt landing inside `gen.close()` is swallowed as an unraisable exception on Python 3.14.
    special = False
    if _SCOPED or _LOCATED:
        for key in frozen:
            if isinstance(key, tuple) and isinstance(key[0], str) and (
                    key[0] in _SCOPED or key[0] in _LOCATED):
                special = True
                break
    if not special:
        with interrupts_held(), _LOCK:
            for open_rec in recordings:
                open_rec.reads.update(frozen)
        return
    by_scope: dict[Scope | None, dict[Hashable, tuple[Callable[[], Hashable], Hashable]]] = {}
    for key, answered in frozen.items():
        scope = _SCOPED.get(key[0]) if isinstance(key, tuple) and isinstance(key[0], str) else None
        by_scope.setdefault(scope, {})[key] = answered
    placed = [(each.reads, _placed(held, each.opened))
              for scope, held in by_scope.items() for each in _reaching(scope)]
    with interrupts_held(), _LOCK:
        for recorded, held in placed:
            recorded.update(held)


@contextlib.contextmanager
def answering(*facts: Callable, own: Callable[[Hashable], bool] = lambda key: True) -> Iterator[None]:
    """Within the block, which sets what `facts` (declared facts, `traced_fact`) answer, the facts read reach
    every enclosing recording but the block's own answers of each of `facts` (each whose recorded key `own`
    takes): those the block gives, not the context around it, each asked again once the block has restored
    its caller's (`still`'s question) and dropped where that answers otherwise. Recorded, a value made around
    the block held an answer its own context never gives: taken again where its caller's context answered as
    the block did, or made again at every call. An answer the block gave as its caller does (a loop's part
    within a loop's) stays the caller's, so a value held between the two holds on it."""
    with recording(alone=True) as reads:
        yield
    captured = copied(reads)
    set_here = {key for fact in facts for key, (asked, answer) in of(fact, captured).items()
                if own(key) and not alike(asked(), answer)}
    replay(MappingProxyType({key: answered for key, answered in captured.items() if key not in set_here}))


@contextlib.contextmanager
def answering_restored(enter: Callable[[], contextlib.AbstractContextManager]) -> Iterator[None]:
    """Within the block, under the states `enter()` sets again (a context carried to a rule JAX traces
    later, `dew._cache.Carried`), the facts read reach every enclosing recording but those these states
    answer: a read that answers otherwise once the caller's states stand again, and as it did under
    `enter()` asked once more, is the block's own (a choice's kernel, a projection's role, JAX's matmul
    precision, whichever state a fact reads: none is listed); one that answers otherwise there too changed
    with time, not with the states (a refusal its launch met), and reaches the recordings as it was read.
    Both askings record into no recording (`detached`): a fact read through another would record that one's
    answer where it was asked. A fact reading both such states
    and an input none of them sets reads that input through a fact of its own (`dew.nn.kernels.report`'s
    `named_certifying_kind`), which no state moves, so the recordings around keep it."""
    with recording(alone=True) as reads, enter():
        yield
    captured = copied(reads)
    with detached():
        moved = {key: answered for key, answered in captured.items() if not alike(answered[0](), answered[1])}
        own: set[Hashable] = set()
        if moved:
            with enter():
                own = {key for key, (asked, answer) in moved.items() if alike(asked(), answer)}
    replay(MappingProxyType({key: answered for key, answered in captured.items() if key not in own}))


def traced_fact[**Question, Answer](reader: Callable[Question, Answer]) -> Callable[Question, Answer]:
    """Declare `reader` a fact a trace reads of the process or its host (the memory a device holds, a wheel's
    presence, a launch config a compile refused), where it is defined: a program compiled under one answer
    is another under the next (a route taken, a kernel refused). Its reader is the fact's one accessor: a
    read records its question and answer into each open `recording`, so a held value holds where each answer
    its making read holds (`still`). A fact read but by its reader is an input no recording holds, a stale
    value's."""
    return _declared(reader, None)


def noted(value: Scope) -> Scope:
    """Declare `value` one each `recording` notes as it opens (`_Open.opened`), beside the scopes of scoped
    facts: what a fact's `located` places its question by (a module tree's root, `dew.nn.precision`)."""
    _SCOPES[value] = None
    return value


def scoped_fact[**Question, Answer](scope: Scope, *, located: Located | None = None
                                    ) -> Callable[[Callable[Question, Answer]], Callable[Question, Answer]]:
    """Declare a reader a fact (`traced_fact`) whose answers hold within the context `scope` names (a
    library's call that sets them: Qwix's rule within its interception, `dew.nn.qwix_rules.qwix_rule`): a read
    records into the recordings opened within the scope it is read in alone (`_reaching`), as a replay does,
    so a value made around the call holds on what it reads itself, never on the call's own answers. With
    `located`, each recording holds its question as placed for it (a module's path from where the recording
    opened), so a value taken elsewhere asks it again where it is taken; `replay` places it again."""
    _SCOPES[scope] = None
    return lambda reader: _declared(reader, scope, located)


def _declared[**Question, Answer](reader: Callable[Question, Answer], scope: Scope | None,
                                  located: Located | None = None) -> Callable[Question, Answer]:
    """`reader` declared a fact (`traced_fact`) of `scope` (`scoped_fact`), None for none, each recording
    holding its question as `located` places it for that recording where given."""
    name = f"{reader.__module__}.{reader.__qualname__}"
    if scope is not None:
        _SCOPED[name] = scope
    if located is not None:
        _LOCATED[name] = (located, reader)

    zero_key: Hashable = (name, ((), ()))
    raw_reader: Callable[..., Answer] = reader

    def zero_ask() -> Hashable:
        return stated(raw_reader())

    @functools.wraps(reader)
    def read(*question: Question.args, **named: Question.kwargs) -> Answer:
        answer = reader(*question, **named)
        if not (recordings := _reaching(scope)):
            return answer
        held = answer if type(answer) in _PLAIN else stated(answer)
        if located is None:
            if not question and not named:
                key, ask = zero_key, zero_ask
            else:
                key = ((name, (question, ()))
                       if not named and len(question) == 1 and type(question[0]) in _PLAIN
                       else _key(name, question, named))

                def ask() -> Hashable:
                    return stated(raw_reader(*question, **named))
            already = True
            for each in recordings:
                prev = each.reads.get(key)
                if prev is None or (prev[1] is not held and not alike(held, prev[1])):
                    already = False
                    break
            if already:
                return answer
            answered = (ask, held)
            with interrupts_held(), _LOCK:
                for each in recordings:
                    each.reads[key] = answered
            return answer
        placed = [(each.reads, located(question, each.opened)) for each in recordings]
        with interrupts_held(), _LOCK:
            for recorded, asked in placed:
                recorded[_key(name, asked, named)] = (
                    lambda asked=asked: stated(reader(*asked, **named))), held
        return answer

    return read


@traced_fact
def matmul_precision() -> str | None:
    """JAX's matmul precision as the process holds it now (`jax_default_matmul_precision`), the one a product
    stating none multiplies at: a fact a trace reads where what it makes depends on it (a launch's derived
    config, `dew.nn.kernels.templates.base`), so a value made under one precision holds under it alone."""
    return _jax().config.jax_default_matmul_precision


@contextlib.contextmanager
def at_matmul_precision(name: str | None) -> Iterator[None]:
    """JAX's matmul precision `name` (None, its default) within the block (`jax.default_matmul_precision`),
    its own answers of `matmul_precision` kept from the recordings around it (`answering`): a value made
    reading its caller's precision and the block's held the block's alone, and was taken under a caller at
    the block's."""
    with answering(matmul_precision), _jax().default_matmul_precision(name):
        yield


@traced_fact
def x64() -> bool:
    """Whether JAX makes arrays 64 bits wide as the process holds it now (`jax_enable_x64`): a fact a trace
    reads, as `matmul_precision` is."""
    return bool(_jax().config.jax_enable_x64)
