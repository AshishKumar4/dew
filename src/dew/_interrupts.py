"""The main thread's interrupt holds: blocks within which no SIGINT lands (`interrupts_held`), and the calls
within them that let one in (`interrupts_let`). A leaf of Dew's, importing none of it, so every module whose
locks the main thread takes holds them so, the fact records and held values a trace takes
(`dew._facts`, `dew._cache`) among them."""

import contextlib
import dataclasses
import signal
import threading
import types
from collections.abc import Callable, Iterator
from typing import Protocol

HEARD = "dew_pool_heard"
"""The mark an error this process raised at an agreement its peers heard carries (`dew._coordination._agree`,
in its `__dict__`), which leaving the program on it (`dew._coordination.end_pool_on_failure`) reads to
publish it no more: the pool knows it, and its service may be gone. On the error itself, so no list keeps
errors and their tracebacks alive. Here, a leaf's, as a hold hands an interrupt on over a failure carrying it
(`interrupts_held`)."""


@contextlib.contextmanager
def interrupts_held(*, shared: bool = False) -> Iterator[Callable[[], None]]:
    """Within the block, no interrupt lands on this thread: on the main thread, where Python runs a signal's
    handler, the interrupt's (SIGINT's: Python's `KeyboardInterrupt`, or the one the program set) is set
    aside for one that keeps what arrives, and handed what arrived as the block ends, as if it had landed
    there; elsewhere none lands, nor where the program set no handler of Python's. So what a block publishes
    for another thread and what it starts to end that (a count's future and its thread,
    `dew.telemetry.instrumentation.counting`; a rung record's pending write and what writes it,
    `dew.training.rungs.kept_counted`; a thread's start and its registration,
    `dew._coordination.begun_behind`) stands whole or not at all, never a future nothing ends or a wait
    nothing wakes. A lock the main thread takes with `with` is taken so too (`with interrupts_held(), lock:`:
    a thread's start's, a rung record's, a prefetch's, a trace's fact records' and held values'): from
    Python 3.14 the statement
    calls the lock's `__enter__` as a call, past which Python runs a signal's handler before the block's exit
    is armed, and an interrupt landing there leaves the lock held for ever. A block inside another keeps what
    arrives for the outer one, the holds' one handler (`_Interrupts`) routing it.

    The block is given what makes its own hold firm from there to its end: whatever a call within it then lets
    in (`interrupts_let`), a compile's among them, lets none in. So one past which its process does with
    others what it told them it would keeps it from leaving them waiting (`dew._coordination.admitting`), and
    none but the block that opened a hold changes it. One `shared`, an operation's of several processes, lets
    in by what the operation itself lets in, and by no compile within it (`interrupts_let_compiling`)."""
    if threading.current_thread() is not threading.main_thread():
        yield _Hold().keep
        return
    standing = signal.getsignal(signal.SIGINT)
    if isinstance(standing, _Interrupts):
        interrupts, outermost = standing, False
    elif callable(standing):
        # One handler for every hold, the outermost's: an inner hold, and a block it lets interrupts into
        # (`interrupts_let`), only switches what it does, never the handler itself.
        interrupts, outermost = _Interrupts(standing), True
    else:
        yield _Hold().keep
        return
    hold, heard = _Hold(shared=shared), None
    try:
        interrupts.holds.append(hold)
        if outermost:
            signal.signal(signal.SIGINT, interrupts)
        yield hold.keep
    except BaseException as failure:
        heard = vars(failure).get(HEARD)
        raise
    finally:
        try:
            if outermost:
                # The program's handler put back while this hold still keeps what arrives: CPython runs one
                # pending as a handler changes by the handler it replaces, which keeps it here. Put back, the
                # holds' handler is held by this call alone, and the program's handler by it, however the
                # rest of this ends.
                signal.signal(signal.SIGINT, interrupts.program)
        finally:
            if hold in interrupts.holds:
                interrupts.holds.remove(hold)
        # Handed on past the hold: to the enclosing one, or to the program's handler, back in its place.
        if hold.arrived:
            try:
                (interrupts.program if outermost else interrupts)(signal.SIGINT, hold.arrived[0])
            except BaseException as landed:
                # Over a failure the pool heard, heard with it: the others unwind it as this rank does its
                # interrupt, and meet it at no further agreement (`dew._coordination._unheard`).
                if heard is not None:
                    vars(landed)[HEARD] = heard
                raise


@contextlib.contextmanager
def interrupts_firm() -> Iterator[None]:
    """A block held (`interrupts_held`) to its end, whatever a call within it lets in, its compiles among
    them: a change that stands whole or not at all (a server's snapshot, `Server.prepared`), or a step the
    other processes of a pool are in, which one landing in this one's compile would leave there."""
    with interrupts_held() as firmly:
        firmly()
        yield


def interrupts_let[T](work: Callable[[], T]) -> T:
    """`work()`, called within a block the innermost hold encloses (`interrupts_held`), interrupts landing in
    it as they would outside it, handed to the handler the holds set aside, what any of them kept before it
    among them as it begins, and held again as its call returns or raises: the hold's one handler switched,
    never swapped. So an operation that owns what it begins (a build's drain, `StepCompiler.kept_after` of
    `dew.training.compiler`) holds interrupts from before it begins anything and lets them in for its work
    alone: one lands in the work, or past the drain, never between, where it would leave the work to the
    next operation's drain. A call, not a block: a block's exit is a call of its own, as it begins one
    landing still let in, raised there before the block's own code runs again (row 20855: a generator's
    block, its exit begun, skipped its drain, and the interrupt's traceback kept the suspended drain)."""
    main = threading.current_thread() is threading.main_thread()
    standing = signal.getsignal(signal.SIGINT) if main else None
    if not isinstance(standing, _Interrupts) or not standing.holds or standing.firm:
        return work()
    hold = standing.holds[-1]
    # An attribute's read and store call nothing, so no interrupt lands before the protected call begins.
    # A let within another's work on the same hold (a fit's start inside its loop's) leaves it letting them in
    # as it found it: one ending it held, and a later step's interrupt waited for the next let or the fit's
    # end (the review of row 20855's landing).
    was, hold.forwarding = hold.forwarding, True
    try:
        # What any enclosing hold kept lands here, the first point any of them lets one in, as one arriving
        # now would: kept by the outer one alone, it waited for it to end, the work blocked till then (the
        # review of row 20854's head: a compile interrupted as it took its slot waited for another's).
        _landed(standing)
        return work()
    finally:
        hold.forwarding = was


def interrupts_let_compiling[T](work: Callable[[], T]) -> T:
    """`interrupts_let` for a compile's own work, its trace, its lowering and its waits, wherever a program is
    met first: let in, but within an operation several processes share (`interrupts_held(shared=True)`,
    `dew._coordination.together`), whose peers may be entering that very program, or waiting for this
    process in its compile. There one lands where the operation lets it in, around the compile or at its
    end."""
    main = threading.current_thread() is threading.main_thread()
    standing = signal.getsignal(signal.SIGINT) if main else None
    if isinstance(standing, _Interrupts) and any(
            hold.shared and not hold.forwarding for hold in standing.holds):
        return work()
    return interrupts_let(work)


class Letting(Protocol):
    """What `interrupts_held_but` gives its block: a call of `work` that lets interrupts in."""

    def __call__[T](self, work: Callable[[], T]) -> T: ...


@contextlib.contextmanager
def interrupts_held_but() -> Iterator[Letting]:
    """A block held (`interrupts_held`) but for the work it calls by what it is given, in which one lands as
    it would around the block: let in (`interrupts_let`), or kept where an enclosing hold keeps it. For an
    operation whose long work an interrupt may end, where what it says of that work, done or not, stands
    whole: a server's push and the version it then serves."""
    kept = interrupts_keep()

    def let[T](work: Callable[[], T]) -> T:
        return work() if kept else interrupts_let(work)

    with interrupts_held():
        yield let


def interrupts_let_within[T](
        context: contextlib.AbstractContextManager[bool | None] | contextlib.ExitStack[bool | None],
        work: Callable[[], T]) -> T:
    """`work()` within `context` (a lock, or a setting put back), entered and left with interrupts held, so
    none leaves this thread in a context half set or half put back, or a lock taken for ever; one landing in
    `work` lands as it would around the call: let in, or kept where an enclosing hold keeps it. A call, not a
    block, as `interrupts_let` is."""
    with interrupts_held_but() as let, context:
        return let(work)


def interrupts_landed() -> None:
    """What any hold kept lands here, as one arriving now would, firm or not (`_Hold.firm`): a held block's
    point between its work its peers agree as it lands, a pool's (a fit's read, `dew.training._fit._Landing`,
    inside the read's agreed operation), where an interrupt is every process's failure of that work. Never
    within an admitted collective (`dew._coordination.admitting`), whose firm hold keeps one from landing on
    one process between the vote and the collective."""
    main = threading.current_thread() is threading.main_thread()
    standing = signal.getsignal(signal.SIGINT) if main else None
    if isinstance(standing, _Interrupts):
        _landed(standing)


def interrupts_keep() -> bool:
    """Whether a hold of the main thread's keeps an interrupt arriving now, one that a block within it would
    hand on to it (`interrupts_held`)."""
    main = threading.current_thread() is threading.main_thread()
    standing = signal.getsignal(signal.SIGINT) if main else None
    return isinstance(standing, _Interrupts) and standing.keeps


def interrupts_kept() -> bool:
    """Whether any hold of the main thread's keeps an interrupt (`interrupts_landed` lands it)."""
    main = threading.current_thread() is threading.main_thread()
    standing = signal.getsignal(signal.SIGINT) if main else None
    return isinstance(standing, _Interrupts) and any(hold.arrived for hold in standing.holds)


def _landed(standing: "_Interrupts") -> None:
    """What the holds of `standing` kept, handed to the program's handler as it arrived first."""
    if arrived := [frame for each in standing.holds for frame in each.arrived]:
        for each in standing.holds:
            each.arrived.clear()
        standing.program(signal.SIGINT, arrived[0])


class _Interrupts:
    """SIGINT's handler while any hold stands (`interrupts_held`), the holds' own, owning the program's
    handler it stands in for and the holds, the innermost last: an interrupt is kept by the innermost hold,
    or handed to the program's handler where the innermost lets them in (`interrupts_let`). Nothing else
    holds it, so the program's handler is let go with it once put back."""

    def __init__(self, program: Callable[[int, types.FrameType | None], None]):
        self.program = program
        self.holds: list[_Hold] = []

    @property
    def firm(self) -> bool:
        """Whether any hold keeps what arrives whatever a call within it lets in (`_Hold.firm`)."""
        return any(hold.firm for hold in self.holds)

    @property
    def keeps(self) -> bool:
        """Whether an interrupt that arrives now is kept, and not the program's handler's."""
        return bool(self.holds) and (self.firm or not self.holds[-1].forwarding)

    def __call__(self, number: int, frame: types.FrameType | None) -> None:
        if self.keeps:
            self.holds[-1].arrived.append(frame)
        else:
            self.program(number, frame)


@dataclasses.dataclass(eq=False)
class _Hold:
    """An interrupt hold of the main thread's (`interrupts_held`): the frames the interrupts it kept arrived
    in, whether a block within it lets them in (`interrupts_let`), whether it is `firm`, keeping them to its
    end whatever a call within it lets in (`keep`), and whether it is an operation's several processes share,
    in which no compile lets one in (`interrupts_let_compiling`)."""

    arrived: list[types.FrameType | None] = dataclasses.field(default_factory=list)
    forwarding: bool = False
    firm: bool = False
    shared: bool = False

    def keep(self) -> None:
        """Let none in from here to the block's end."""
        self.firm = True
