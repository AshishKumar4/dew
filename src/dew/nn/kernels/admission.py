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
import functools
import hashlib
import itertools
import threading
import weakref
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Protocol

from dew import _cache, _records
from dew._coordination import Produced
from dew._interrupts import interrupts_held, interrupts_let_compiling
from dew._waits import condition_told, condition_waited

COMPILE_BYTES = 3 << 29
"""Default host RAM budgeted per worker when no lowered module is given (1.5 GiB, matching
`lowering_workers.WORKER_BYTES`)."""

MIN_COMPILE_BYTES = 64 << 20
"""Minimum host RAM reserved per concurrent XLA compile (64 MiB)."""

BYTES_PER_OP = 64 << 10
"""Initial host RAM estimate per StableHLO op (64 KiB/op), refined by measured solo-compile RSS growth."""

_CHANGED = threading.Condition(threading.RLock())
"""Held to read or change who holds a compile slot (`CompileSlots`), and what a step waits on (`Behind`),
each change waking waits via `dew._waits.condition_told` (`_woken`)."""


def compile_threads(group: Path | None = None, root: Path | None = None, *,
                    allowed: int | None = None) -> int:
    """The most programs `compiled_at_once` compiles at once, and launches `certifying_aside` compiles: half
    the CPUs this process may use (`cgroups.usable_cpus` over its cgroup `group` up to `root`, its own by
    default, and the CPUs it is `allowed`, its affinity by default), a compile threading its LLVM passes over
    about two, so more at once only slows each: a 4-vCPU container's two, a 72-core Grace's 36. A process
    allowed three CPUs or fewer compiles one at a time whatever its quota, which a quota can only lower: its
    cgroup's files are not read."""
    from dew import _cgroups as cgroups

    allowed = cgroups.allowed_cpus() if allowed is None else allowed
    if allowed < 4:
        return 1
    return max(1, cgroups.usable_cpus(group, cgroups.ROOT if root is None else root, allowed=allowed) // 2)


def compile_workers(*, per_compile: int = COMPILE_BYTES,
                    resources: Callable[[], tuple[int, int]] | None = None) -> int:
    """Host-thread concurrency for parallel XLA compiles, bounded by both this process's share of the host's
    CPUs (`compile_threads`) and its share of available host/cgroup memory (`dew._pool.host_resources`,
    `per_compile` per concurrent compile), at least one."""
    if resources is None and (scoped := _SLOTS.get()) is not _COMPILE_SLOTS:
        by_cpu = scoped.slot_limit()
        if by_cpu <= 1 or per_compile <= 0 or scoped._available_memory is None:
            return max(1, by_cpu)
        return max(1, min(by_cpu, scoped._available_memory() // per_compile))
    from dew import _pool

    cpus, memory = _pool.host_resources() if resources is None else resources()
    by_cpu = compile_threads(allowed=cpus)
    if by_cpu <= 1 or per_compile <= 0:
        return 1
    return max(1, min(by_cpu, memory // per_compile))


def _host_cpu_compile_slots() -> int:
    from dew import _pool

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
        self._awaited = False
        self.within = (lambda: None) if within is None else weakref.ref(within)
        self._tickets: set[SlotTicket] = set()

    @property
    def awaited(self) -> bool:
        return self._awaited

    @awaited.setter
    def awaited(self, value: bool) -> None:
        with interrupts_held(), _CHANGED:
            self._awaited = value
            if value:
                self._promote_tickets_locked()
                _woken()

    def _promote_tickets_locked(self) -> None:
        while self._tickets:
            self._tickets.pop()._promote_locked()

    def _waited_on(self) -> None:
        # The waiting thread's, the main one among them: `_CHANGED` taken with interrupts held.
        with interrupts_held():
            if not self.done():
                with _CHANGED:
                    self._awaited = True
                    self._promote_tickets_locked()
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
class CancelToken:
    """Identity-tracked cancellation token read and updated under `_CHANGED` with interrupts held."""

    stopped: bool = False

    def is_stopped(self) -> bool:
        """Read cancellation state atomically under `_CHANGED` with interrupts held."""
        with interrupts_held(), _CHANGED:
            return self.stopped


_CANCELLED: contextvars.ContextVar[CancelToken | None] = _cache.untraced(
    contextvars.ContextVar("dew_compile_cancelled", default=None))


class Skipped(Exception):
    """Internal signal that a queued speculative compile was cancelled before entering XLA."""


@contextlib.contextmanager
def cancellable(token: CancelToken) -> Iterator[None]:
    """Scope `token` so queued local behind compiles abort cleanly with `Skipped` when cancelled."""
    with _records.scoped(_CANCELLED, token):
        yield


def cancel_tokens(tokens: Collection[CancelToken]) -> None:
    """Atomically mark every token in `tokens` stopped and wake waiting compile slots."""
    if not tokens:
        return
    with interrupts_held(), _CHANGED:
        for token in tokens:
            token.stopped = True
        _woken()


class SlotTicket:
    """An already-admitted CPU slot and host-RAM reservation transferable across threads (`acquire`)."""

    def __init__(
        self, slots: CompileSlots, reserved: int, *, behind: bool, promoted: bool = False,
        leaves: Behind | None = None,
    ) -> None:
        self._slots, self._reserved, self._behind, self._promoted = slots, reserved, behind, promoted
        self._released = False
        self._leaves: Behind | None = leaves if (behind and not promoted) else None
        if self._leaves is not None:
            self._leaves._tickets.add(self)

    def _promote_locked(self) -> None:
        """Retain logical foreground occupancy when a `Behind` becomes awaited after commit
        (`_CHANGED` held; caller drains `Behind._tickets`)."""
        self._promoted = True
        self._slots._promoted_behind += 1
        self._leaves = None

    def _release_locked(self) -> bool:
        """Release this ticket's counters while the caller holds `_CHANGED` and wake waiters even if the
        post-release RSS sample fails; return whether it changed."""
        if self._released:
            return False
        self._released = True
        if self._leaves is not None:
            self._leaves._tickets.discard(self)
            self._leaves = None
        if self._behind:
            self._slots._behind -= 1
            if self._promoted:
                self._slots._promoted_behind -= 1
        else:
            self._slots._waited -= 1
        self._slots._reserved = max(0, self._slots._reserved - self._reserved)
        try:
            if self._slots._total_active() == 0:
                self._slots._reset_wave_if_idle_locked()
            elif self._slots._process_memory is not None:
                # Clear the pre-release baseline before sampling so a transient sampler failure never lets a
                # subsequent admission credit this retired compile's retained pages against a live sibling.
                self._slots._rss_baseline = None
                self._slots._rss_baseline = self._slots._process_memory()
        finally:
            _woken()
        return True

    def release(self) -> None:
        """Release this reservation exactly once (`interrupts_held`, `_CHANGED`)."""
        with interrupts_held(), _CHANGED:
            self._release_locked()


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


@contextlib.contextmanager
def bind_ticket(ticket: SlotTicket | None) -> Iterator[None]:
    """Bind `ticket` without releasing it on exit (caller owns release)."""
    if ticket is None:
        yield
        return
    with _records.scoped(_ADMITTED, ticket):
        yield


@contextlib.contextmanager
def without_admission() -> Iterator[None]:
    """Run local sibling compiles without inheriting a parent collective ticket or `Admission`."""
    with _records.scoped(_ADMITTED, None), _records.scoped(_ADMISSION, None):
        yield


type OrderKey = tuple[int, str, str]
"""Cross-rank identical priority key ordering concurrent collective streams `(priority, stream, tag)`, a
step's own at priority 0."""


def _ordered_behind(order_key: OrderKey) -> bool:
    """Whether the collective compile of `order_key` is one behind the steps."""
    return order_key[0] > 0


type _Vote = tuple[bool, bool, bool, bool]
type _AgreedRound = Callable[[str, Callable[[], _Vote]], _Vote]


class AgreeAll(Protocol):
    """Cross-rank round transport exchanging one encoded agreement `word` per rank
    (`dew._coordination.round_through`), sitting below `_coordination.agreed_values`'s outcome handling."""

    def __call__(self, phase: str, word: str) -> list[str]: ...


def _collective_admit_stream(order_key: OrderKey) -> str:
    digest = hashlib.blake2b(
        f"{order_key[0]}\0{order_key[1]}\0{order_key[2]}".encode(), digest_size=16,
    ).hexdigest()
    return f"compile-admit/{digest}"


def _collective_vote(
    order_key: OrderKey, *, peers: tuple[int, ...] | None, agree_all: AgreeAll | None = None,
) -> _AgreedRound:
    """Build a rank-scoped, stream-isolated ranked-outcome voter for `CompileSlots.acquire_collective`.
    Both the pool's coordination service and any injected round transport (`agree_all`) share the same
    `within(peers)` participant scope and run the fallible local operation inside
    `dew._coordination.agreed_values` so readiness or reservation failures unwind every peer identically."""
    admit_stream = "" if agree_all is not None else _collective_admit_stream(order_key)

    def vote(phase: str, operation: Callable[[], _Vote]) -> _Vote:
        if agree_all is None and peers is not None and len(peers) <= 1:
            return operation()
        from dew._coordination import agreed_values, agreeing_apart, participants, round_through, within

        with (contextlib.nullcontext() if peers is None else within(peers),
              agreeing_apart(admit_stream) if admit_stream else contextlib.nullcontext(),
              contextlib.nullcontext() if agree_all is None else round_through(agree_all)):
            if agree_all is None and len(participants()) <= 1:
                return operation()
            _, votes = agreed_values(phase, operation, lambda bits: [*bits])
        return (all(isinstance(vote, list) and bool(vote[0]) for vote in votes),
                all(isinstance(vote, list) and bool(vote[1]) for vote in votes),
                any(isinstance(vote, list) and bool(vote[2]) for vote in votes),
                any(isinstance(vote, list) and bool(vote[3]) for vote in votes))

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


def forcing_collective() -> bool:
    """Whether an enclosing `Admission` forces collective admission for its batch."""
    active = _ADMISSION.get()
    return active is not None and active.force_collective


@dataclasses.dataclass(eq=False)
class _Pending:
    """A collective compile waiting for its admission on this process (`CompileSlots.acquire_collective`):
    its place among them, its host RAM, what it leaves for a step where it runs behind the steps, whether it
    is a step's own by its order or by the processes' vote, and whether every process has the room and the
    slot for it as far as this one knows."""

    order_key: OrderKey
    need: int
    leaves: Behind | None
    stepped: bool
    eligible: bool = True

    def waited(self) -> bool:
        """Whether a step waits for it."""
        return self.stepped or (self.leaves is not None and self.leaves.awaited)


class CompileSlots:
    """Single owner of this process's compile CPU slots and host-RAM reservations.

    A compile a step waits on, of one process or several, counts its own kind alone against the CPU slots:
    one behind the steps (`behind`, or a collective one ordered behind them) is never preempted and holds no
    slot from it, or a step would wait out work no one asked for on a host of one slot. One behind the steps
    waits for both kinds, until a step waits on it (`Behind.awaited`), and is a step's own from then on. The
    host-RAM reservations count every compile of either kind (`_fits_memory(need)`), and a lone one
    (`_active() == 0`) is always admitted.

    Callers launching asynchronous collective compiles (`begun.compiling`, `engine.compiled_behind`) hand off
    an admitted `SlotTicket` before XLA runs so no two ranks can admit conflicting collective jobs in opposite
    order. Queued speculative (`behind` + `_CANCELLED`) compiles abort cleanly via `Skipped` before entering
    XLA when cancelled.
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
        self._promoted_behind = 0
        self._tentative_waited = 0
        self._tentative_behind = 0
        self._tentative_reserved = 0
        self._pending_collective: dict[int, _Pending] = {}
        self._pending_id = itertools.count()

    def slot_limit(self) -> int:
        """Resolved CPU slot capacity of this owner."""
        with interrupts_held(), _CHANGED:
            if self._capacity is not None:
                self._slots, self._capacity = max(1, self._capacity()), None
            return self._slots

    def _active(self) -> int:
        return self._waited + self._behind

    def _slots_taken(self, *, behind: bool) -> int:
        """The slots held from a compile behind the steps (every one) or one a step waits on (its kind's,
        including any promoted collective physically parked in `_behind`)."""
        return self._active() if behind else self._waited + self._promoted_behind

    def _tentative_active(self) -> int:
        return self._tentative_waited + self._tentative_behind

    def _tentative_taken(self, *, behind: bool) -> int:
        """Tentative slots held from a compile behind the steps (every one) or a step's (waited only)."""
        return self._tentative_active() if behind else self._tentative_waited

    def _total_active(self) -> int:
        return self._waited + self._behind + self._tentative_active()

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

    def _fits_committed(self, need: int, *, behind: bool) -> bool:
        self._ensure_slots_locked()
        return self._active() == 0 or (
            self._slots_taken(behind=behind) < self._slots and self._fits_memory(need))

    def _has_cpu_slot(self, *, behind: bool) -> bool:
        """Whether a compile of this kind has a free CPU slot (committed + tentative of its kind)."""
        return self._slots_taken(behind=behind) + self._tentative_taken(behind=behind) < self._slots

    def _fits_with_tentative(self, need: int, *, behind: bool) -> bool:
        self._ensure_slots_locked()
        if self._total_active() == 0:
            return True
        if not self._has_cpu_slot(behind=behind):
            return False
        return self._fits_budget_locked(self._total_reserved(), need)

    def _ordered_ready(self, pending: _Pending) -> bool:
        if not self._fits_with_tentative(pending.need, behind=not pending.waited()):
            return False
        # Yield only to a globally eligible higher-priority pending collective that fits committed work, so a
        # large job blocked on any peer never head-of-line blocks a smaller job that fits on every rank.
        return not any(
            other.eligible and other.order_key < pending.order_key
            and self._fits_committed(other.need, behind=not other.waited())
            for other in self._pending_collective.values()
        )

    def _reserve_tentative_locked(self, need: int, *, behind: bool) -> bool:
        """Anchor wave memory and record a tentative slot; returns `behind` only after incrementing."""
        self._anchor_wave_locked()
        if behind:
            self._tentative_behind += 1
        else:
            self._tentative_waited += 1
        self._tentative_reserved += need
        _woken()
        return behind

    def _drop_tentative_locked(self, need: int, *, behind: bool) -> None:
        if behind:
            self._tentative_behind -= 1
        else:
            self._tentative_waited -= 1
        self._tentative_reserved = max(0, self._tentative_reserved - need)
        self._reset_wave_if_idle_locked()

    def _commit_tentative_locked(
        self, need: int, token: int, *, from_behind: bool, behind: bool, promoted: bool = False,
        leaves: Behind | None = None,
    ) -> SlotTicket:
        """Promote a unanimously admitted tentative collective reservation to committed (`_CHANGED` held).
        Phase 2 commits without blocking so overlapping peer subsets with opposite delivery orders never
        AB-BA deadlock. When a promoted background reservation finds the foreground lane already full
        (`not _has_cpu_slot(behind=False)`), the ticket stays in its physical background lane (`behind=True`)
        while retaining logical promoted occupancy (`_promoted_behind`) until released, keeping physical caps,
        foreground blocking after release, and shared RAM intact."""
        if from_behind:
            self._tentative_behind -= 1
        else:
            self._tentative_waited -= 1
        self._tentative_reserved = max(0, self._tentative_reserved - need)
        if behind:
            self._behind += 1
            if promoted:
                self._promoted_behind += 1
        else:
            self._waited += 1
        self._reserved += need
        self._pending_collective.pop(token, None)
        ticket = SlotTicket(self, need, behind=behind, promoted=promoted, leaves=leaves)
        _woken()
        return ticket

    def _wait_retry_round(
        self, pending: _Pending, need: int, *, all_fits_committed: bool, acquired_here: bool,
        cancelled: Callable[[], bool] | None,
    ) -> _Vote:
        if not all_fits_committed:
            with interrupts_held(), _CHANGED:
                if not (self._fits_committed(need, behind=not pending.waited())
                        or (cancelled is not None and cancelled())):
                    _waited_for(lambda: self._fits_committed(need, behind=not pending.waited())
                                or (cancelled is not None and cancelled()))
        elif not acquired_here:
            with interrupts_held(), _CHANGED:
                _waited_for(
                    lambda: self._ordered_ready(pending)
                    or not self._fits_committed(need, behind=not pending.waited())
                    or (cancelled is not None and cancelled()))
        return True, True, cancelled is not None and cancelled(), pending.waited()

    def acquire_collective(
        self, *, reserved: int, order_key: OrderKey, vote: _AgreedRound,
        on_commit: Callable[[SlotTicket], None] | None = None,
        replace: SlotTicket | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> SlotTicket:
        """Admit any collective compile (foreground or background, first or later phase) across all
        participating ranks via globally-eligible priority-ordered two-phase commit with rank-agreed
        pre-XLA cancellation. One ordered behind the steps is a step's own once a step waits on what it leaves
        (`Behind.awaited`), as a step of every process comes to, each in its own time: a process whose own is
        yet to hears of a peer's as they vote, so all count the slot it takes alike."""
        need = max(0, reserved)
        pending = _Pending(order_key, need, _BEHIND.get(), stepped=not _ordered_behind(order_key))
        token: int | None = None
        committed_ticket: SlotTicket | None = None
        tentative_behind: bool | None = None

        def try_admit() -> _Vote:
            nonlocal token, tentative_behind
            with interrupts_held(), _CHANGED:
                if token is None:
                    token = next(self._pending_id)
                    self._pending_collective[token] = pending
                    if replace is not None:
                        replace._release_locked()
                    else:
                        _woken()
                stopped, awaited = cancelled is not None and cancelled(), pending.waited()
                fits_committed = self._fits_committed(need, behind=not awaited)
                if not stopped and self._ordered_ready(pending):
                    tentative_behind = self._reserve_tentative_locked(need, behind=not awaited)
                return tentative_behind is not None, fits_committed, stopped, awaited

        try:
            while True:
                all_acquired, all_fits_committed, any_cancelled, any_waited = vote(
                    "collective compile admission", try_admit)
                pending.stepped |= any_waited
                if any_cancelled:
                    raise Skipped
                if all_acquired:
                    assert token is not None and tentative_behind is not None
                    with interrupts_held():
                        with _CHANGED:
                            pending.stepped |= pending.waited()
                            from_behind, tentative_behind = tentative_behind, None
                            commit_behind = (not pending.stepped) or (
                                from_behind and not self._has_cpu_slot(behind=False))
                            committed_ticket = self._commit_tentative_locked(
                                need, token, from_behind=from_behind, behind=commit_behind,
                                promoted=commit_behind and pending.stepped,
                                leaves=pending.leaves if commit_behind and not pending.stepped else None)
                        if on_commit is not None:
                            on_commit(committed_ticket)
                    break
                with interrupts_held(), _CHANGED:
                    acquired_here = tentative_behind is not None
                    if tentative_behind is not None:
                        self._drop_tentative_locked(need, behind=tentative_behind)
                        tentative_behind = None
                    if not all_fits_committed:
                        pending.eligible = False
                    _woken()
                _, _, retry_cancelled, any_waited = vote(
                    "collective compile retry",
                    functools.partial(
                        self._wait_retry_round, pending, need, all_fits_committed=all_fits_committed,
                        acquired_here=acquired_here, cancelled=cancelled))
                pending.stepped |= any_waited
                if retry_cancelled:
                    raise Skipped
                with interrupts_held(), _CHANGED:
                    pending.eligible = True
                    _woken()
        except BaseException:
            if committed_ticket is not None:
                committed_ticket.release()
            raise
        finally:
            with interrupts_held(), _CHANGED:
                changed = False
                if tentative_behind is not None:
                    self._drop_tentative_locked(need, behind=tentative_behind)
                    changed = True
                if token is not None and self._pending_collective.pop(token, None) is not None:
                    changed = True
                if changed:
                    _woken()
        assert committed_ticket is not None
        return committed_ticket

    def acquire_foreground(
        self, *, reserved: int, peers: tuple[int, ...] | None = None, tag: str = "",
        agree_all: AgreeAll | None = None,
    ) -> SlotTicket:
        """Admit a foreground collective compile through `acquire_collective`."""
        from dew._coordination import agreement_stream

        order_key: OrderKey = (0, agreement_stream() or "", tag)
        return self.acquire_collective(
            reserved=reserved, order_key=order_key,
            vote=_collective_vote(order_key, peers=peers, agree_all=agree_all),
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
                                or (self._waiting == 0 and self._fits_with_tentative(need, behind=True)))
                    if not leaves.awaited and cancelled is not None and cancelled.stopped:
                        raise Skipped
                behind_flag = leaves is not None and not leaves.awaited
                try:
                    if behind_flag:
                        self._anchor_wave_locked()
                        self._behind += 1
                    else:
                        self._waiting += 1
                        try:
                            _waited_for(lambda: self._fits_with_tentative(need, behind=False))
                        finally:
                            self._waiting -= 1
                        self._anchor_wave_locked()
                        self._waited += 1
                    self._reserved += need
                finally:
                    # Each change, a slot taken or a wait's place given up as an interrupt ends it:
                    # every wait looks again, one behind the steps that waited for no step's compile.
                    _woken()
                ticket = SlotTicket(self, need, behind=behind_flag,
                                    leaves=leaves if behind_flag else None)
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


def cpu_compile_slots() -> int:
    """Active CPU slot limit, respecting any scoped `using_slots` budget."""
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


def admit_compile(estimate: Callable[[], int], *, peers: tuple[int, ...], tag: str
                  ) -> contextlib.AbstractContextManager[None]:
    """Return a context manager admitting one XLA compile under the active ticket, `Admission`, or slots."""
    if _ADMITTED.get() is not None:
        return contextlib.nullcontext()
    slots = _SLOTS.get()
    reserved_bytes = estimate()
    active = _ADMISSION.get()
    collective = len(peers) > 1
    admit_collective = collective or (active is not None and active.force_collective)
    vote_peers = peers if (collective or not admit_collective) and peers else None
    if active is not None and (admit_collective or active.ticket is not None):
        active.acquire_for(slots, reserved_bytes, peers=vote_peers, tag=tag)
        return contextlib.nullcontext()
    if collective:
        from dew._coordination import agreement_stream

        return slots.held_collective(
            reserved=reserved_bytes, order_key=(0, agreement_stream() or "", tag), peers=peers)
    return slots.held(reserved=reserved_bytes)


def acquire_batch_ticket(
    reserved: int, *, peers: tuple[int, ...] | None, tag: str, agree_all: AgreeAll | None,
) -> tuple[SlotTicket, bool, Admission | None]:
    """Acquire or reuse the collective `SlotTicket` for an ordered batch of collective compiles."""
    active = _ADMISSION.get()
    if (pre_admitted := _ADMITTED.get()) is not None:
        return pre_admitted, False, active
    slots = _SLOTS.get()
    if active is not None:
        return active.acquire_for(slots, reserved, peers=peers, tag=tag), False, active
    with interrupts_held():
        ticket = slots.acquire_foreground(reserved=reserved, peers=peers, tag=tag, agree_all=agree_all)
    return ticket, True, None
