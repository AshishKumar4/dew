"""Local and multi-process compile admission, CPU slot and host-RAM budgeting, and async worker lifetimes.

`CompileSlots` is the single owner of this process's compile CPU slots and conservative host-RAM
reservations across foreground compiles, background compiles (`Behind`), and distributed collective
compiles (`Admission`, `acquire_collective`). All waits use `dew._waits` signal-aware primitives so main-
thread interrupts wake cleanly without holding locks.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import hashlib
import itertools
import threading
import weakref
from collections.abc import Callable, Iterator
from typing import Protocol

import jax

from dew import _cache, _records
from dew._coordination import Produced
from dew._interrupts import interrupts_held, interrupts_let_compiling
from dew._waits import condition_told, condition_waited

_CHANGED = threading.Condition(threading.RLock())
"""Held to read or change who holds a compile slot (`CompileSlots`), and what a step waits on (`Behind`),
each change waking waits via `dew._waits.condition_told` (`_woken`)."""


def _host_cpu_compile_slots() -> int:
    from dew import _pool
    from dew.nn.kernels.compiling import compile_threads

    return compile_threads(allowed=_pool.host_resources()[0])


def _host_available_memory() -> int:
    from dew import _pool

    return _pool.host_resources()[1]


def _host_process_memory() -> int:
    import psutil

    return int(psutil.Process().memory_info().rss)


class Behind[T](Produced[T]):
    """What work that no step waits on leaves (`behind`): once one waits on it (`ended`, for its result or its
    failure among them), the work's compiles are a step's own (`CompileSlots`), as are those of the work it
    is part of (`within`, held while it runs by that work alone: a program holds its compile for the
    process, and must not hold with it what a server's work left). Waited on as an interrupt lands
    (`Produced`), its wait said before it blocks (row 20854)."""

    def __init__(self, within: Behind | None = None) -> None:
        super().__init__()
        self.awaited, self.within = False, (lambda: None) if within is None else weakref.ref(within)

    def _waited_on(self) -> None:
        # The waiting thread's, the main one among them: `_CHANGED` taken with interrupts held.
        with interrupts_held():
            if not self.done():
                with _CHANGED:
                    self.awaited = True
                    _woken()
                if (within := self.within()) is not None:
                    within._waited_on()

    def ended(self, timeout: float | None = None) -> bool:
        self._waited_on()
        return super().ended(timeout)


_BEHIND: contextvars.ContextVar[Behind | None] = _cache.untraced(
    contextvars.ContextVar("dew_compiles_behind", default=None))


@contextlib.contextmanager
def behind(leaves: Behind) -> Iterator[None]:
    """Work no step waits on, until one waits on what it `leaves`: each compile within the block, on this
    thread or one it starts, takes a slot only where one is free, and holds none from a compile a step waits
    on (`CompileSlots`)."""
    with _records.scoped(_BEHIND, leaves):
        yield


def reserved() -> Behind:
    """What a program's compile begun here leaves, part of the work behind the steps it is begun in."""
    return Behind(_BEHIND.get())


@dataclasses.dataclass(eq=False)
class _Cancel:
    """Identity-tracked cancellation token read and updated under `_CHANGED` with interrupts held."""

    stopped: bool = False


_CANCELLED: contextvars.ContextVar[_Cancel | None] = _cache.untraced(
    contextvars.ContextVar("dew_compile_cancelled", default=None))


class _Skipped(Exception):
    """Internal signal that a queued speculative compile was cancelled before entering XLA."""


@contextlib.contextmanager
def _cancellable(cancel: _Cancel) -> Iterator[None]:
    with _records.scoped(_CANCELLED, cancel):
        yield


class SlotTicket:
    """An already-admitted CPU slot and host-RAM reservation transferable across threads (`acquire`)."""

    def __init__(self, slots: CompileSlots, reserved: int, *, behind: bool) -> None:
        self._slots, self._reserved, self._behind = slots, reserved, behind
        self._released = False

    def _release_locked(self) -> bool:
        """Release this ticket's counters while the caller holds `_CHANGED`; return whether it changed."""
        if self._released:
            return False
        self._released = True
        if self._behind:
            self._slots._behind -= 1
        else:
            self._slots._waited -= 1
        self._slots._reserved = max(0, self._slots._reserved - self._reserved)
        if self._slots._total_active() == 0:
            self._slots._reset_wave_if_idle_locked()
        elif self._slots._process_memory is not None:
            # Advance the RSS baseline so a completed compile's retained executable/allocator pages
            # never credit a still-running sibling's unallocated reservation.
            self._slots._rss_baseline = self._slots._process_memory()
        return True

    def release(self) -> None:
        """Release this reservation exactly once (`interrupts_held`, `_CHANGED`)."""
        with interrupts_held(), _CHANGED:
            if self._release_locked():
                _woken()


_ADMITTED: contextvars.ContextVar[SlotTicket | None] = _cache.untraced(
    contextvars.ContextVar("dew_compile_ticket", default=None))


@contextlib.contextmanager
def using_ticket(ticket: SlotTicket) -> Iterator[None]:
    """Bind an already-acquired `SlotTicket` for `xla_compiled` to use directly, releasing on exit."""
    try:
        with _records.scoped(_ADMITTED, ticket):
            yield
    finally:
        ticket.release()


type OrderKey = tuple[int, str, str]
"""Cross-rank identical priority key ordering concurrent collective streams `(priority, stream, tag)`."""


class AgreeAll(Protocol):
    """Cross-rank 3-bit vote returning `(all_acquired, all_fits_committed, any_cancelled)`."""

    def __call__(self, phase: str, *, acquired: bool, fits_committed: bool,
                 cancelled: bool = False) -> tuple[bool, bool, bool]: ...


def _agree_all(phase: str, *, acquired: bool, fits_committed: bool,
               cancelled: bool = False) -> tuple[bool, bool, bool]:
    from dew._coordination import agreed_values, participants

    if len(participants()) <= 1:
        return acquired, fits_committed, cancelled
    _, votes = agreed_values(phase, lambda: (acquired, fits_committed, cancelled),
                             lambda triple: [triple[0], triple[1], triple[2]])
    return (all(isinstance(vote, list) and bool(vote[0]) for vote in votes),
            all(isinstance(vote, list) and bool(vote[1]) for vote in votes),
            any(isinstance(vote, list) and bool(vote[2]) for vote in votes))


def _collective_admit_stream(order_key: OrderKey) -> str:
    digest = hashlib.blake2b(
        f"{order_key[0]}\0{order_key[1]}\0{order_key[2]}".encode(), digest_size=16,
    ).hexdigest()
    return f"compile-admit/{digest}"


def _collective_vote(
    order_key: OrderKey, *, peers: tuple[int, ...] | None, agree_all: AgreeAll | None = None,
) -> AgreeAll:
    """Build a rank-scoped, stream-isolated 3-bit vote for `CompileSlots.acquire_collective`."""
    voter = _agree_all if agree_all is None else agree_all
    admit_stream = "" if agree_all is not None else _collective_admit_stream(order_key)

    def vote(phase: str, *, acquired: bool, fits_committed: bool,
             cancelled: bool = False) -> tuple[bool, bool, bool]:
        if peers is not None and len(peers) <= 1:
            return acquired, fits_committed, cancelled
        from dew._coordination import agreeing_apart, within

        with (contextlib.nullcontext() if peers is None else within(peers),
              agreeing_apart(admit_stream) if admit_stream else contextlib.nullcontext()):
            return voter(phase, acquired=acquired, fits_committed=fits_committed, cancelled=cancelled)

    return vote


class Admission:
    """Staging-to-completion handoff for an asynchronous collective compile (`engine.compiled_behind`).

    The calling thread awaits `ready.ended()` instead of full XLA compilation. Every collective ticket
    acquisition — both the first phase (before `ready` wakes) and any larger subsequent phase — goes through
    `CompileSlots.acquire_collective` with a rank-identical `order_key` so concurrent pooled streams and
    foreground compiles break symmetry identically on every rank without deadlocking, livelocking, or
    exceeding host RAM. Subsequent compiles fitting inside the held reservation reuse the ticket directly;
    `close` releases any held ticket and wakes `ready` if no collective compile ran."""

    def __init__(self, *, force_collective: bool = False,
                 order_key: tuple[int, str] = (1, ""),
                 agree_all: AgreeAll | None = None) -> None:
        self.ready: Produced[None] = Produced()
        self.force_collective = force_collective
        self.order_key = order_key
        self._agree_all = agree_all
        self.ticket: SlotTicket | None = None
        self._lock = threading.Lock()

    def _commit(self, ticket: SlotTicket) -> None:
        with interrupts_held(), self._lock:
            self.ticket = ticket
            if not self.ready.done():
                self.ready.set_result(None)

    def acquire_for(self, slots: CompileSlots, need: int, *,
                    peers: tuple[int, ...] | None = None, tag: str = "") -> SlotTicket:
        """Return the active ticket if it covers `need`; otherwise atomically register this stream's
        `order_key`, release any smaller prior ticket, and admit a fresh collective ticket through
        `slots.acquire_collective`."""
        held: SlotTicket | None = None
        try:
            with interrupts_held(), self._lock:
                held = self.ticket
                if held is not None and held._reserved >= need:
                    return held
                self.ticket = None
            full_key: OrderKey = (self.order_key[0], self.order_key[1], tag)
            return slots.acquire_collective(
                reserved=need, order_key=full_key,
                vote=_collective_vote(full_key, peers=peers, agree_all=self._agree_all),
                on_commit=self._commit, replace=held,
            )
        except BaseException:
            if held is not None:
                held.release()
            raise

    def release_ticket(self) -> None:
        """Release any held ticket early (e.g. before draining spawned local compiles in a mixed batch)."""
        with interrupts_held(), self._lock:
            ticket, self.ticket = self.ticket, None
        if ticket is not None:
            ticket.release()

    def close(self) -> None:
        """Release any held ticket and wake the caller if no collective compile ran."""
        with interrupts_held(), self._lock:
            ticket, self.ticket = self.ticket, None
            if not self.ready.done():
                self.ready.set_result(None)
        if ticket is not None:
            ticket.release()


_ADMISSION: contextvars.ContextVar[Admission | None] = _cache.untraced(
    contextvars.ContextVar("dew_compile_admission", default=None))


@contextlib.contextmanager
def admitting_behind(admission: Admission) -> Iterator[None]:
    """Scope an `Admission` handoff for an async collective worker, releasing on exit."""
    try:
        with _records.scoped(_ADMISSION, admission):
            yield
    finally:
        admission.close()


class CompileSlots:
    """Single owner of this process's compile CPU slots and host-RAM reservations.

    Every compile — foreground, background (`behind`), and multi-process (`collective`) — obeys both the CPU
    slot cap (`_active() < _slots`) and conservative whole host-RAM reservations (`_fits_memory(need)`), with
    a lone compile (`_active() == 0`) always admitted. Callers launching asynchronous collective compiles
    (`begun.compiling`, `engine.compiled_behind`) hand off an admitted `SlotTicket` before XLA runs so no
    two ranks can admit conflicting collective jobs in opposite order. Queued speculative (`behind` +
    `_CANCELLED`) compiles abort cleanly via `_Skipped` before entering XLA when cancelled.
    """

    def __init__(
        self, capacity: Callable[[], int], *,
        available_memory: Callable[[], int] | None = None,
        process_memory: Callable[[], int] | None = None,
    ):
        self._slots, self._waited, self._behind, self._waiting = 1, 0, 0, 0
        self._capacity: Callable[[], int] | None = capacity
        self._available_memory = available_memory
        self._process_memory = process_memory
        self._wave_available: int | None = None
        self._rss_baseline: int | None = None
        self._reserved = 0
        self._tentative_active = 0
        self._tentative_reserved = 0
        self._pending_collective: dict[int, tuple[OrderKey, int, bool]] = {}
        self._pending_id = itertools.count()

    def slot_limit(self) -> int:
        """Resolved CPU slot capacity of this owner."""
        with interrupts_held(), _CHANGED:
            if self._capacity is not None:
                self._slots, self._capacity = max(1, self._capacity()), None
            return self._slots

    def estimate(self, lowered: jax.stages.Lowered) -> int:
        """Return conservatively estimated host RAM bytes for compiling `lowered`."""
        from dew.nn.kernels.compiling import compile_bytes

        return compile_bytes(lowered)

    def _active(self) -> int:
        return self._waited + self._behind

    def _total_active(self) -> int:
        return self._waited + self._behind + self._tentative_active

    def _total_reserved(self) -> int:
        return self._reserved + self._tentative_reserved

    def _ensure_slots_locked(self) -> None:
        """Resolve lazy CPU slot capacity once any compile is active (`_CHANGED` held)."""
        if self._total_active() >= self._slots and self._capacity is not None:
            self._slots, self._capacity = max(1, self._capacity()), None

    def _anchor_wave_locked(self) -> None:
        """Anchor wave headroom and process RSS at idle (`_total_active() == 0`) so live allocations of
        active compiles are never double-charged while external memory shrinks remain deducted."""
        if self._total_active() == 0:
            if self._available_memory is not None:
                self._wave_available = self._available_memory()
            if self._process_memory is not None:
                self._rss_baseline = self._process_memory()

    def _reset_wave_if_idle_locked(self) -> None:
        if self._total_active() == 0:
            self._wave_available = None
            self._rss_baseline = None

    def _fits_budget_locked(self, reserved_total: int, need: int) -> bool:
        if self._available_memory is None or need <= 0:
            return True
        live = self._available_memory()
        if self._wave_available is None:
            self._wave_available = live
        spent = 0
        if self._process_memory is not None and self._reserved > 0:
            rss = self._process_memory()
            if self._rss_baseline is None or rss < self._rss_baseline:
                self._rss_baseline = rss
            spent = min(self._reserved, rss - self._rss_baseline)
        remaining_reserved = reserved_total - spent
        return (self._wave_available >= reserved_total + need
                and live >= remaining_reserved + need)

    def _fits_memory(self, need: int) -> bool:
        return self._fits_budget_locked(self._reserved, need)

    def _fits_committed(self, need: int) -> bool:
        self._ensure_slots_locked()
        return self._active() == 0 or (self._active() < self._slots and self._fits_memory(need))

    def _fits_with_tentative(self, need: int) -> bool:
        self._ensure_slots_locked()
        total_active = self._total_active()
        if total_active == 0:
            return True
        if total_active >= self._slots:
            return False
        return self._fits_budget_locked(self._total_reserved(), need)

    def _ordered_ready(self, need: int, order_key: OrderKey) -> bool:
        if not self._fits_with_tentative(need):
            return False
        # Yield only to a globally eligible higher-priority pending collective that fits committed work, so a
        # large job blocked on any peer never head-of-line blocks a smaller job that fits on every rank.
        return not any(
            eligible and other_key < order_key and self._fits_committed(other_need)
            for other_key, other_need, eligible in self._pending_collective.values()
        )

    def _drop_tentative_locked(self, need: int) -> None:
        self._tentative_active -= 1
        self._tentative_reserved = max(0, self._tentative_reserved - need)
        self._reset_wave_if_idle_locked()

    def _commit_tentative_locked(self, need: int, token: int) -> SlotTicket:
        """Promote a tentative collective reservation to committed (`_CHANGED` held)."""
        self._tentative_active -= 1
        self._tentative_reserved = max(0, self._tentative_reserved - need)
        self._waited += 1
        self._reserved += need
        self._pending_collective.pop(token, None)
        ticket = SlotTicket(self, need, behind=False)
        _woken()
        return ticket

    def acquire_collective(
        self, *, reserved: int, order_key: OrderKey, vote: AgreeAll,
        on_commit: Callable[[SlotTicket], None] | None = None,
        replace: SlotTicket | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> SlotTicket:
        """Admit any collective compile (foreground or background, first or later phase) across all
        participating ranks via globally-eligible priority-ordered two-phase commit with rank-agreed
        pre-XLA cancellation."""
        need = max(0, reserved)
        with interrupts_held(), _CHANGED:
            self._ensure_slots_locked()
            token = next(self._pending_id)
            self._pending_collective[token] = (order_key, need, True)
            if replace is not None:
                replace._release_locked()
            _woken()
        committed_ticket: SlotTicket | None = None
        tentative = False
        try:
            while True:
                with interrupts_held(), _CHANGED:
                    stopped = cancelled is not None and cancelled()
                    fits_committed = self._fits_committed(need)
                    if not stopped and self._ordered_ready(need, order_key):
                        self._anchor_wave_locked()
                        self._tentative_active += 1
                        self._tentative_reserved += need
                        _woken()
                        tentative = True
                all_acquired, all_fits_committed, any_cancelled = vote(
                    "collective compile admission", acquired=tentative,
                    fits_committed=fits_committed, cancelled=stopped)
                if any_cancelled:
                    raise _Skipped
                if all_acquired:
                    assert tentative
                    with interrupts_held():
                        with _CHANGED:
                            tentative = False
                            committed_ticket = self._commit_tentative_locked(need, token)
                        if on_commit is not None:
                            on_commit(committed_ticket)
                    break
                with interrupts_held(), _CHANGED:
                    acquired_here = tentative
                    if tentative:
                        self._drop_tentative_locked(need)
                        tentative = False
                    if not all_fits_committed:
                        self._pending_collective[token] = (order_key, need, False)
                    _woken()
                if not all_fits_committed:
                    with interrupts_held(), _CHANGED:
                        if not self._fits_committed(need) and not (cancelled is not None and cancelled()):
                            _waited_for(lambda: self._fits_committed(need)
                                        or (cancelled is not None and cancelled()))
                elif not acquired_here:
                    with interrupts_held(), _CHANGED:
                        _waited_for(
                            lambda: self._ordered_ready(need, order_key)
                            or not self._fits_committed(need)
                            or (cancelled is not None and cancelled()))
                _, _, retry_cancelled = vote(
                    "collective compile retry", acquired=True, fits_committed=True,
                    cancelled=cancelled is not None and cancelled())
                if retry_cancelled:
                    raise _Skipped
                with interrupts_held(), _CHANGED:
                    self._pending_collective[token] = (order_key, need, True)
                    _woken()
        except BaseException:
            if committed_ticket is not None:
                committed_ticket.release()
            raise
        finally:
            with interrupts_held(), _CHANGED:
                changed = False
                if tentative:
                    self._drop_tentative_locked(need)
                    changed = True
                if self._pending_collective.pop(token, None) is not None:
                    changed = True
                if changed:
                    _woken()
        assert committed_ticket is not None
        return committed_ticket

    def acquire_for_lowered(
        self, lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None = None, *,
        reserved: int | None = None, agree_all: AgreeAll | None = None,
    ) -> SlotTicket:
        """Admit a foreground collective lowering through the single `acquire_collective` owner."""
        from dew._coordination import agreement_stream
        from dew.nn.kernels.compiling import _collective_tag, _peer_processes

        del options
        need = self.estimate(lowered) if reserved is None else reserved
        peers = _peer_processes(lowered)
        tag = _collective_tag(lowered, peers)
        order_key: OrderKey = (0, agreement_stream() or "", tag)
        return self.acquire_collective(
            reserved=need, order_key=order_key,
            vote=_collective_vote(order_key, peers=peers or None, agree_all=agree_all),
        )

    @contextlib.contextmanager
    def held_collective(
        self, *, reserved: int, order_key: OrderKey,
        peers: tuple[int, ...] | None = None, agree_all: AgreeAll | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[None]:
        """Hold and bind an ordered collective `SlotTicket` for the block (`acquire_collective`)."""
        ticket: SlotTicket | None = None
        try:
            with interrupts_held():
                ticket = self.acquire_collective(
                    reserved=reserved, order_key=order_key,
                    vote=_collective_vote(order_key, peers=peers, agree_all=agree_all),
                    cancelled=cancelled,
                )
            with _records.scoped(_ADMITTED, ticket):
                yield
        finally:
            if ticket is not None:
                ticket.release()

    def acquire(self, *, reserved: int = 0) -> SlotTicket:
        """Acquire a transferable local `SlotTicket` enforcing CPU and host-RAM budgets."""
        leaves = _BEHIND.get()
        cancelled = _CANCELLED.get()
        need = max(0, reserved)
        ticket: SlotTicket | None = None
        try:
            with interrupts_held(), _CHANGED:
                # One compile fits on every host. Read the quota only when another compile wants its slot.
                self._ensure_slots_locked()
                if leaves is not None:
                    _waited_for(lambda: leaves.awaited
                                or (cancelled is not None and cancelled.stopped)
                                or (self._waiting == 0 and self._fits_with_tentative(need)))
                    if not leaves.awaited and cancelled is not None and cancelled.stopped:
                        raise _Skipped
                behind = leaves is not None and not leaves.awaited
                try:
                    if behind:
                        self._anchor_wave_locked()
                        self._behind += 1
                    else:
                        self._waiting += 1
                        try:
                            _waited_for(lambda: self._fits_with_tentative(need))
                        finally:
                            self._waiting -= 1
                        self._anchor_wave_locked()
                        self._waited += 1
                    self._reserved += need
                finally:
                    # Each change, a slot taken or a wait's place given up as an interrupt ends it:
                    # every wait looks again, one behind the steps that waited for no step's compile.
                    _woken()
                ticket = SlotTicket(self, need, behind=behind)
        except BaseException:
            if ticket is not None:
                ticket.release()
            raise
        return ticket

    @contextlib.contextmanager
    def held(self, *, reserved: int = 0) -> Iterator[None]:
        """Hold a local CPU slot and host-RAM reservation for the block (`interrupts_held`, `_waited_for`)."""
        with interrupts_held():
            ticket = self.acquire(reserved=reserved)
            try:
                yield
            finally:
                ticket.release()


def _woken() -> None:
    """Wake every slot wait (`_waited_for`); called holding `_CHANGED`."""
    condition_told(_CHANGED)


def _waited_for(ready: Callable[[], bool]) -> None:
    """Wait, holding `_CHANGED`, until `ready()` holds, using `dew._waits.condition_waited` with
    `interrupts_let_compiling` so a signal landing on the main thread wakes cleanly with zero lock race."""
    condition_waited(_CHANGED, ready, let=interrupts_let_compiling)


_COMPILE_SLOTS = CompileSlots(
    _host_cpu_compile_slots, available_memory=_host_available_memory, process_memory=_host_process_memory)

_SLOTS: contextvars.ContextVar[CompileSlots] = _cache.untraced(
    contextvars.ContextVar("dew_compile_slots", default=_COMPILE_SLOTS))


def _cpu_compile_slots() -> int:
    scoped = _SLOTS.get()
    if scoped is not _COMPILE_SLOTS:
        return scoped.slot_limit()
    return _host_cpu_compile_slots()


def compile_slots() -> CompileSlots:
    """The active single owner of compile CPU slots and host-RAM reservations."""
    return _SLOTS.get()


@contextlib.contextmanager
def using_slots(slots: CompileSlots) -> Iterator[None]:
    """Scope an alternate `CompileSlots` budget for this block and threads spawned from it."""
    with _records.scoped(_SLOTS, slots):
        yield
