"""A program's first compile begun in a thread of its own, beside the work of the thread that lowered it
(`compiling`), and taken where Dew's compile point compiles the same program (`attempting`): a run compiled
ahead begins its start's compile beside its step's planning, a checkpoint save its restore's programs."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import logging
import threading
from collections.abc import Callable, Hashable, Iterator

import jax

from dew import _cache, _facts, _records
from dew._coordination import Produced, begun_behind
from dew._facts import Facts
from dew._interrupts import interrupts_held, interrupts_let_compiling
from dew.nn.kernels.options import OuterProgram, compiler_policy, pallas_backends_imported, taken

_log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Compiling:
    """A program's first compile running in a thread of its own (`compiling`): the program, what its call
    lowered from (`OuterProgram.abstract_of`, None for a plain jit) and its lowering, which Dew's compile
    point takes where it compiles the same program over the same, lowering nothing again, else where it
    lowers the same program (`program_key`) (`attempting`); and whether a call has taken its lowering
    (`taken`), exposing a start that lowered again."""

    program: Callable
    abstract: Hashable | None
    lowered: jax.stages.Lowered
    attempt: Produced
    offline: bool
    policy: tuple
    options_key: str = ""
    taken: threading.Event = dataclasses.field(default_factory=threading.Event, compare=False)
    refused: tuple | None = None
    """The launches refused as its trace traced (`refusals.refusal_snapshot`), a Dew program's; None for
    another's."""
    reads: Facts = dataclasses.field(default_factory=dict)
    """The facts its trace read (`_facts.recording`), a Dew program's."""


def compiling(program: OuterProgram, *args, _pre_admit: bool | None = None, **kwargs) -> Compiling:
    """`program` lowered here over these arguments (arrays or shapes), its first compile begun in a daemon
    thread of its own (`compiling.attempted`: XLA's compile alone, which releases the GIL) so it compiles
    while this thread runs on. `attempting` takes it; the process's exit waits for it where it still runs,
    saying so (`dew._coordination.begun_behind`), so a run refused or stopped before taking it exits once
    the compile ends, never through a compile XLA's exit tears down under it. A program a block hands
    compiled (`taking`: a file of programs compiled ahead) is that executable, its thread none."""
    from dew.nn.kernels import admission, compiling

    pallas_backends_imported()
    # Dew's program's trace, the launches it refused and the facts it read, its lowering taken by (`_holds`).
    traced, refused, reads = interrupts_let_compiling(
        lambda: program._snapshot_trace(args, kwargs) if isinstance(program, OuterProgram)
        else (program.trace(*args, **kwargs), None, {}))
    lowered = interrupts_let_compiling(traced.lower)
    abstract = program.abstract_of(args, kwargs) if isinstance(program, OuterProgram) else None
    offline = compiling.offline(compiling.devices_of(lowered) or ())
    policy = compiler_policy(compiling.overrides(lowered, None))
    options_key = compiling.option_key(lowered, None)
    if (ahead := taken(lowered, None)) is not None:
        return Compiling(program, abstract, lowered, admission.Behind.settled(compiling.Attempt(ahead())),
                         offline, policy, options_key=options_key, refused=refused, reads=reads)
    attempt = admission.Behind()
    admit_now = compiling.is_collective(lowered) if _pre_admit is None else _pre_admit
    # In this thread's context: the compile's target reads it (`compiling.for_devices`).
    context, enter = contextvars.copy_context(), _cache.carried()

    # Its compile runs inside jaxlib: the process's exit waits for it (`begun_behind`), so neither JAX's
    # exit cleanup nor the C runtime's exit tears XLA down under it.
    def said() -> None:
        _log.warning("the process waits to exit for a program's compile it began beside its work, still "
                     "running")

    # Acquire the SlotTicket and hand it to the spawned worker under one interrupt hold so a pending SIGINT
    # cannot unwind between acquisition and handoff leaving an unreleased reservation.
    with interrupts_held():
        ticket = None
        if admit_now:
            slots = admission.compile_slots()
            ticket = slots.acquire_for_lowered(lowered, None)

        def attempted() -> None:
            attempt.set_running_or_notify_cancel()
            try:
                with enter():
                    def _run():
                        with (_facts.detached(), admission.behind(attempt),
                              contextlib.nullcontext() if ticket is None
                              else admission.using_ticket(ticket)):
                            return compiling.attempted(lowered, None)

                    attempt.set_result(context.run(_run))
            except BaseException as error:
                # Its reader raises it (`attempting`).
                attempt.set_exception(error)
            finally:
                if ticket is not None:
                    ticket.release()

        try:
            begun_behind(attempted, name="dew-compile-ahead", waiting=said)
        except BaseException:
            if ticket is not None:
                ticket.release()
            raise
    return Compiling(program, abstract, lowered, attempt, offline, policy, options_key=options_key,
                     refused=refused, reads=reads)


_ATTEMPTING: contextvars.ContextVar[Compiling | None] = _cache.untraced(
    contextvars.ContextVar("dew_attempting", default=None))


@contextlib.contextmanager
def attempting(begun: Compiling | None) -> Iterator[None]:
    """Within the block, a program compiled through Dew's compile point whose lowering is `begun`'s takes
    its first compile from that thread (`compiling`), waiting for it there, and keeps it as one it compiled
    itself (`compiling.compiled`'s `first`): the same program over the same abstract inputs takes the begun
    lowering too, tracing nothing again; any other compiles as it would. None begins nothing."""
    with _records.scoped(_ATTEMPTING, begun):
        yield


def attempted_here() -> Compiling | None:
    """The begun compile a call within `attempting` takes (Dew's compile point's), or None."""
    return _ATTEMPTING.get()
