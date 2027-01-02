"""Serving for scoring: requests answered by forward passes over their rows, batched as they arrive.

A scoring request reads no cache: a classifier's answer, a decision's, a reward or an embedding is a
forward over its rows, and a text-to-image request a walk over its prompts whose draws are its own key's
(`dew.inference.images.TextToImage.scoring`). `ScoringServer` queues such requests and runs one pass of the
task's (`Scoring`) a `step`: the waiting rows oldest first, as many as the task says one pass holds
(`Scoring.planned`), its compiled shapes bucketed so a compile is reused across passes. A request whose
rows outrun one pass carries its rows not yet scored to the next step, and is answered once its last
row is. The task lays out each request as it is submitted, so a request it refuses is refused there,
alone, and the server only batches what it admitted.

It is a serving kind as `dew.inference.serving.Server`, autoregressive generation's, is
(`dew.inference.engine.Kind`): one bounded device call a `step`, so an `Engine` serves it beside other
kinds from one thread without starving them. The weights are placed on their mesh at the storage the
task hands them in, and reloaded as generation's are. A request's future records when it was
submitted, its first row was taken into a pass, and it was answered. `run` steps until no request
waits.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import itertools
import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import NamedTuple, Protocol, runtime_checkable

import jax

from dew import _cache
from dew._coordination import PoolDiffers, agreed, agreed_values, participants, spanned, together, within
from dew._interrupts import Letting, interrupts_firm, interrupts_held, interrupts_held_but
from dew._records import JSON, scoped
from dew.batch import Variables
from dew.inference.engine import (
    Timed,
    Waiting,
    admitted,
    checked,
    compiled_behind,
    reloaded,
    settled,
    stream_behind,
)
from dew.inference.tasks import held, held_devices
from dew.nn.inputs import mesh_of
from dew.nn.protocols import StagedStacks
from dew.nn.sharding import FORWARD, placing
from dew.telemetry.records import traceback_text

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScoringRequest[Row, Payload]:
    """A request as its task admitted it: its rows, each scored in one of the task's passes, and what
    the task's answer reads of it besides their outputs."""

    rows: tuple[Row, ...]
    payload: Payload


@runtime_checkable
class PassPlan[Row](Protocol):
    """A pass a server grows a row at a time (`Scoring.planned`)."""

    def add(self, row: Row) -> bool:
        """Take `row` into the pass where it holds every row so far and it; False where not, which ends
        the plan: it takes no row after."""
        ...

    def taken(self) -> int:
        """How many of the rows it holds, the first by the order they were added, the pass runs now: all,
        or fewer where the rest in a pass of their own compute fewer padded tokens; a later pass takes the
        rest first."""
        ...


@runtime_checkable
class PlacedPlan[Row](PassPlan[Row], Protocol):
    """A pass plan that places its pass's rows itself, once (a decision's), which its task's `forward` and
    `compile_passes` read rather than place them again (`finalized`)."""

    def final(self, rows: Sequence[Row]) -> Sequence[Row]:
        """The pass of `rows`, the first `taken` it holds as the server holds them, as its task runs it."""
        ...


def finalized[Row](plan: PassPlan[Row] | None, rows: Sequence[Row]) -> Sequence[Row]:
    """`rows`, a pass `plan` grew, as its task runs them: placed by the plan where it places them itself
    (`PlacedPlan.final`), else as they are, as a plan of `add` and `taken` alone (or none) leaves them."""
    return plan.final(rows) if isinstance(plan, PlacedPlan) else rows


class Scoring[Request, Row, Payload, Output, Answer](Protocol):
    """A task served by forward passes over its requests' rows (`ScoringServer`). It holds no weights
    of its own: the server holds them resident, and hands them to every pass, so a task and the weights
    it scores with are one pair the server swaps whole (`ScoringServer.reload`)."""

    def admit(self, request: Request) -> ScoringRequest[Row, Payload]:
        """`request` laid out as the rows the task's passes read; raises ValueError for a request it
        refuses."""
        ...

    def planned(self) -> PassPlan[Row]:
        """An empty pass of the task's, which takes rows one at a time while they are one pass: within
        its budget, and alike enough for one compiled forward."""
        ...

    def forward(self, variables: Variables, rows: Sequence[Row]) -> Sequence[Output]:
        """One pass over `rows` (as its plan finalized them, `finalized`) with `variables`: each row's
        output, in order."""
        ...

    def compile(self, variables: Variables) -> Sequence[object]:
        """Compile every program the task's passes run with `variables`, up front, so a server
        compiles none while it serves; returns the shapes it serves at, one program each."""
        ...

    def compile_passes(self, variables: Variables, passes: Sequence[Sequence[Row]]) -> Sequence[object]:
        """Compile the program each of `passes` (each a pass's rows, as a server's plan finalized them,
        `finalized`) runs with `variables`, each once; returns their shapes, one program each
        (`ScoringServer.compile_waiting`)."""
        ...

    def answer(self, payload: Payload, outputs: Sequence[Output]) -> Answer:
        """A request's answer from what it admitted and its rows' outputs, in its rows' order."""
        ...


@runtime_checkable
class ModelScoring(Protocol):
    """A scoring task that names the model its passes read (a decision's), through which a stage-local
    run's store is read on its stored layers (`ScoringServer.reload`, `stored_layers`)."""

    @property
    def model(self) -> StagedStacks:
        """The model whose weights the task's passes read."""
        ...


@runtime_checkable
class Metered(Protocol):
    """A scoring task that reports what its passes cost (`ScoringServer.metrics`): a `Decide` task's
    share of its passes' tokens its rows held, per pass shape (`dew.decision.passes.PassTokens`)."""

    def metrics(self) -> dict[str, float]:
        """Its passes' metrics so far, by name; none before a pass."""
        ...


@runtime_checkable
class PooledScoring[Row](Protocol):
    """A scoring task that says what its pass has the processes of a pool run together, over weights they
    hold together, so they enter none of them alone (`ScoringServer._agreed`). Of a task that says nothing,
    they agree whether each has a row."""

    def enters(self, rows: Sequence[Row], *, called: bool) -> JSON:
        """What every process beside this one's pass of `rows` (as its plan finalized them, `finalized`)
        enters alike: its program, and, of a pass `called` rather than compiled ahead, whatever the call takes
        that is not a process's own rows. Of no rows, what a process with none left enters beside its peers'
        pass, where the task pads its part of it (`Scoring.forward` and `compile_passes` of none), else
        None."""
        ...


class _Served(NamedTuple):
    """A task and the weights it scores with, one pair, and its `version` among those a server has served,
    the same on every process, which reload together (`ScoringServer.reload`)."""

    task: Scoring
    variables: Variables
    version: int


class _Request[Row, Payload, Output, Answer]:
    def __init__(self, scored: ScoringRequest[Row, Payload], served: _Served) -> None:
        self.scored = scored
        self.served = served
        """The task that laid the request out, and its weights: the pair that scores it."""
        self.outputs: list[Output | None] = [None] * len(scored.rows)
        self.taken = 0
        """The rows taken into a pass so far."""
        self.future: Timed[Answer] = Timed()


class ScoringServer[Request, Row, Payload, Output, Answer]:
    """Answers scoring requests through one task's passes, one pass a step.

    A pass takes the waiting rows oldest first, as many as the task's plan takes (`planned`), all
    laid out by one task: a request admitted before a reload is scored by the task and weights that
    admitted it.
    A step looks at every waiting request while the pass's plan takes their rows, or at most `rows`,
    cancelled ones among them: a pass that looks no further than a few requests leaves the windows of a
    larger shape part empty: over a set of 17.5M real tokens, passes of 64 requests at most computed
    22.3M tokens in 389 passes, passes over every waiting request 20.1M in 308, the same programs.
    Build one with `from_task`.
    """

    def __init__(self, task: Scoring[Request, Row, Payload, Output, Answer], variables: Variables, *,
                 rows: int | None = None) -> None:
        from dew._process import ready_process

        if rows is not None and rows < 1:
            raise ValueError(f"a step looks at a request or more, not {rows}")
        self.rows = rows
        # Placed as given: the task's pass reads the weights at the storage it was handed them in.
        ready_process(lambda: held_devices(variables))
        placed = held(variables)
        self._served = _Served(task, placed, 0)
        """The task and the weights it scores with, one pair: a request keeps the pair that admitted
        it, and a reload replaces both at once, so an answer never pairs one task with another's
        weights."""
        self.mesh = mesh_of(placed)
        self._waiting: Waiting[_Request[Row, Payload, Output, Answer]] = Waiting(
            "the server stopped after a step failed")
        """The requests waiting for a pass, or for the rest of their rows."""
        self.arrived: Callable[[], None] = _nothing
        self.admitting: Callable[[], contextlib.AbstractContextManager[None]] = contextlib.nullcontext
        self._processes = spanned(self.mesh)
        self.pooled = len(self._processes) > 1
        """Whether its weights' mesh spans several processes (`Kind.pooled`), which an `Engine`, stepping a
        kind of one process, refuses."""
        self.programs: tuple[object, ...] = ()
        """The shapes of the programs compiled ahead of the passes that run them, one each: every pass's up
        front (`from_task`), and those the requests waiting run (`compile_waiting`)."""
        self._stream = stream_behind("scoring-compiles-behind", self._processes)
        """The stream its compiles behind the passes agree in, over several processes (`_compile_behind`)."""
        self._behind: tuple[threading.Thread, Future] | None = None
        """The thread compiling the programs a warm-up compiles behind its first pass's
        (`compile_waiting(behind=True)`), or every program the task states behind a lazy server's first
        answer (`from_task`), and the future it settles, which `run` waits on as it ends."""
        self._lazy = False
        """Whether every program the task states compiles behind the first pass once it has answered,
        whoever steps it (`from_task`)."""

    @classmethod
    def from_task(cls, task: Scoring[Request, Row, Payload, Output, Answer], variables: Variables, *,
                  rows: int | None = None, ahead: bool = False
                  ) -> ScoringServer[Request, Row, Payload, Output, Answer]:
        """Serve resident variables. By default the first answer waits only on its own programs.
        Then warm the rest on a background thread. Pass `ahead=True` to warm all known shapes
        before returning, or use `compile_waiting` for an offline queue. Kept programs are reused
        when their lowerings match."""
        server = cls(task, variables, rows=rows)
        if ahead:
            # Under the context its passes run in (`_context`), so the programs compiled are the ones they
            # run.
            with server._context():
                server.programs = tuple(task.compile(server.variables))
        server._lazy = not ahead
        return server

    @property
    def task(self) -> Scoring[Request, Row, Payload, Output, Answer]:
        return self._served.task

    @property
    def variables(self) -> Variables:
        return self._served.variables

    def metrics(self) -> dict[str, float]:
        """What the task it serves reports of its passes so far (`Metered`), the share of their tokens its
        rows held among them; none for a task that reports nothing."""
        task = self.task
        return task.metrics() if isinstance(task, Metered) else {}

    @property
    def queued(self) -> int:
        return len(self._waiting.queue)

    @property
    def busy(self) -> bool:
        """Whether a request waits for a pass, or for the rest of its rows."""
        return bool(self._waiting.queue)

    @property
    def awaiting(self) -> bool:
        """A pass waits for nothing but its requests."""
        return False

    def submit(self, request: Request) -> Timed[Answer]:
        """Queue one request and return its future answer. The task lays it out here, so a request it
        refuses raises its ValueError here, and the others go on."""
        # Laid out by the task served now, which scores it with its weights, whatever reloads meanwhile.
        served = self._served
        waiting: _Request[Row, Payload, Output, Answer] = _Request(served.task.admit(request), served)
        # Queued under an engine's fence (`dew.inference.engine.Kind.admitting`), refused once it closes: the
        # queue alone changes under it, an answer and its callbacks after it.
        # Held until whoever steps the server is told of what waits.
        with interrupts_held():
            with self.admitting():
                if waiting.scored.rows:
                    self._waiting.append(waiting)
                else:
                    self._waiting.check()
            if waiting.scored.rows:
                self.arrived()
        if not waiting.scored.rows:
            # A request of no rows needs no pass: it is answered as it is admitted.
            waiting.future.set_running_or_notify_cancel()
            waiting.future.admitted = waiting.future.finished = time.perf_counter()
            settled(waiting.future, served.task.answer(waiting.scored.payload, []))
        return waiting.future

    def step(self) -> None:
        """Run one pass over the waiting rows, and answer every request whose last row it scores. On the main
        thread an interrupt lands as it returns, so a request whose rows it took is answered."""
        self._waiting.check()
        with interrupts_held(), within(self._processes):
            self._passed(_nothing)

    def _passed(self, landing: Callable[[], None]) -> _Served | None:
        """Run one pass over the waiting rows (`step`), with interrupts held, chosen past `landing` and
        entered by every process of the server's alike (`_agreed`): the pair it scored by, None where no row
        waited on any."""
        chosen: list[tuple[_Request[Row, Payload, Output, Answer], int]] = []

        def taken() -> list[tuple[_Served, Sequence[Row]]]:
            landing()
            # Past the requests cancelled as they waited, which take a whole look where they are its first.
            while self._waiting.queue:
                held, plan = self._chosen()
                if held:
                    chosen.extend(held)
                    rows = [request.scored.rows[index] for request, index in held]
                    return [(held[0][0].served, finalized(plan, rows))]
            return []

        try:
            entered = self._agreed("scoring pass", taken, called=True)
            if not entered:
                return None
            (served, ran), = entered
            waiting = self._behind[0] if self.pooled and self._behind is not None else None
            with (interrupts_firm() if self.pooled else interrupts_held(), self._context(),
                  scoped(_WARMING, waiting)):
                for (request, index), output in zip(chosen, served.task.forward(served.variables, ran),
                                                    strict=True):
                    request.outputs[index] = output
                done = [request for request in dict.fromkeys(request for request, _ in chosen)
                        if request.taken == len(request.outputs)]
                answers = [served.task.answer(request.scored.payload, request.outputs) for request in done]
        except BaseException as failure:
            # The pass's requests, waiting until it answers them, and every other learn why, as for an output
            # too few or too many; the step's caller does too.
            self.fail(failure)
            raise
        now = time.perf_counter()
        for request, answer in zip(done, answers, strict=True):
            self._waiting.queue.remove(request)
            request.future.finished = now
            settled(request.future, answer)
        if self._lazy:
            self._lazy = False
            self._compile_behind(lambda: served.task.compile(served.variables))
        return served

    def _agreed(self, phase: str, find: Callable[[], list[tuple[_Served, Sequence[Row]]]], *,
                called: bool, behind: bool = False) -> list[tuple[_Served, Sequence[Row]]]:
        """The passes this process runs, or compiles where none is `called`, of those it `find`s, each a
        served pair's and its rows: over several processes as many as any has, one with fewer entering the
        rest with no row, over the pair served as it began. What they ask of each (`PooledScoring.enters`),
        its pair and whether it runs `behind` are held to one another's before any enters it: a pass is one
        program over the weights they share, and one that ran another beside it would hold the rest in a
        collective it never came to."""
        if not self.pooled:
            return find()
        idle: tuple[_Served, Sequence[Row]] = (self._served, ())

        def asked(served: _Served, rows: Sequence[Row]) -> JSON:
            task = served.task
            enters = (task.enters(rows, called=called) if isinstance(task, PooledScoring)
                      else "rows" if rows else None)
            return [served.version, enters, behind]

        # A process's own passes, then what it asks of one it has no row for.
        own, words = agreed_values(phase, find, lambda own: [asked(*each) for each in (*own, idle)])
        every = [each for each in words if isinstance(each, list)]
        most = max(len(each) for each in every) - 1
        for index in range(most):
            asks = [each[min(index, len(each) - 1)] for each in every]
            other = next((rank for rank, ask in enumerate(asks) if ask != asks[0]), None)
            if other is not None:
                ranks = participants()
                raise PoolDiffers(f"the {phase} differs between the processes: process {ranks[other]} enters "
                                  f"{asks[other]}, and process {ranks[0]} {asks[0]}", phase=phase,
                                  process=ranks[other])
        return [*own, *[idle] * (most - len(own))]

    def _chosen(self) -> tuple[list[tuple[_Request[Row, Payload, Output, Answer], int]],
                               PassPlan[Row] | None]:
        """The rows of one pass, each with its request, oldest first, and the plan that took them
        (`_selected`), at most `rows` requests looked at: a request runs from its first row's pass on, and
        one cancelled before then leaves the queue as it is looked at."""
        now = time.perf_counter()

        def admitted(request: _Request[Row, Payload, Output, Answer]) -> bool:
            if request.future.running():
                return True
            if not request.future.set_running_or_notify_cancel():
                self._waiting.queue.remove(request)
                return False
            request.future.admitted = now
            return True

        taken: dict[_Request[Row, Payload, Output, Answer], int] = {}
        placed, plan = self._selected(list(itertools.islice(self._waiting.queue, self.rows)), taken, admitted)
        for request, count in taken.items():
            request.taken = count
        return placed, plan

    def compile_waiting(self, behind: bool = False) -> None:
        """Warm the programs needed by the queue now without consuming any rows. The warm-up uses
        the same finalized pass shapes as `step`, including the widths of individual requests.
        With `behind=True`, compile the first pass here and the rest in the background. `run`
        waits for that block to finish and propagates its failure before returning. The processes of
        a server over several warm the passes they run together (`_agreed`), as one operation
        (`together`)."""
        from dew.nn.kernels.options import compiling_together

        if compiling_together():
            raise ValueError("a warm-up compiles its programs before it returns, or behind its steps on a "
                             "thread of its own; within a block compiling at once (compiled_together) it "
                             "compiles none before the block ends")

        def warmed() -> None:
            # Let in where one process compiles alone, and none in a pool's shared hold: its peers wait for
            # this one in their compiles of the programs they share.
            with interrupts_held_but() as let:
                self._warmed(let, behind)

        with within(self._processes):
            together("scoring programs ahead", warmed)

    def _warmed(self, let: Letting, behind: bool) -> None:
        """Compile the programs the queue needs now (`compile_waiting`), interrupts `let` in as it does."""
        if (unmade := self._joined(let)) is not None:
            raise unmade
        # The known workload is the server's preparation: no ladder of shapes its passes do not take compiles
        # behind its steps (`from_task`'s), a later request's pass compiling its own as it runs.
        self._lazy = False
        # The queue as each step finds it, over counts of its own: a request leaves it when its rows are all
        # taken (a step answers it), and one cancelled as a step drops it, at its first row.
        left = collections.deque(self._waiting.queue)
        taken: dict[_Request[Row, Payload, Output, Answer], int] = {}
        dropped: list[_Request[Row, Payload, Output, Answer]] = []

        def admitted(request: _Request[Row, Payload, Output, Answer]) -> bool:
            if request.future.cancelled():
                dropped.append(request)
                return False
            return True

        def found() -> list[tuple[_Served, Sequence[Row]]]:
            passes: list[tuple[_Served, Sequence[Row]]] = []
            while left:
                placed, plan = self._selected(itertools.islice(left, self.rows), taken, admitted)
                for request in dropped:
                    left.remove(request)
                dropped.clear()
                while left and taken.get(left[0], left[0].taken) == len(left[0].scored.rows):
                    left.popleft()
                if placed:
                    rows = [request.scored.rows[index] for request, index in placed]
                    passes.append((placed[0][0].served, finalized(plan, rows)))
            return passes

        # Each pair's passes, a task's and the weights it scores with (one a request keeps), the passes of a
        # pair whose requests a reload's interleaved compiled together. One of no row here is its task's to
        # lay beside its peers' (`Scoring.compile_passes`).
        warmed: dict[int, tuple[_Served, list[Sequence[Row]]]] = {}
        for served, rows in self._agreed("scoring passes to warm", found, called=False, behind=behind):
            own = warmed.setdefault(served.version, (served, []))[1]
            if rows:
                own.append(rows)
        pairs = list(warmed.values())
        if behind and pairs:
            (served, own), *later = pairs
            self._held(let(lambda: self._compiled([(served, own[:1])])))
            self._compile_behind(lambda: self._compiled([(served, own[1:]), *later]))
        else:
            self._held(let(lambda: self._compiled(pairs)))

    def _compile_behind(self, compiling: Callable[[], Sequence[object]]) -> None:
        """Run `compiling` behind the passes (`compiled_behind`), the server's until it has ended (`_joined`),
        its votes over several processes beside the passes' own; the shapes it compiled are among `programs`
        as it ends."""
        self._behind = compiled_behind(self._context, lambda: self._held(compiling()),
                                       name="scoring-compiles-behind", stream=self._stream,
                                       collective=self.pooled)
        self._behind[1].add_done_callback(lambda ended: (failed := ended.exception()) is None or _log.warning(
            "a scoring server's programs did not compile behind its passes, which compile their own\n%s",
            traceback_text(failed)))

    def _compiled(self, pairs: Sequence[tuple[_Served, Sequence[Sequence[Row]]]]) -> list:
        """Compile each pair's passes' programs (`Scoring.compile_passes`) under the server's context: their
        shapes, for `programs` once their compiles settle (`_held`), which within a block compiling them at
        once (`compiled_together`) is as it ends, after the shapes are stated. Over several processes a pair
        of no pass here too, whose task agrees with its peers' how many they compile."""
        shapes: list = []
        with self._context():
            for served, rows in pairs:
                if rows or self.pooled:
                    shapes.extend(served.task.compile_passes(served.variables, rows))
        return shapes

    def _held(self, shapes: Sequence[object]) -> None:
        """`shapes`, programs compiled, among `programs`, each once."""
        for program in shapes:
            # Matched by equality, as a task states them (`Scoring.compile`), hashable or not.
            if program not in self.programs:
                self.programs += (program,)

    def _joined(self, let: Letting) -> BaseException | None:
        """Wait, interrupts held but `let` in as it does, for the programs a warm-up compiles behind
        (`_compile_behind`), and give what they failed by: the server's until they have ended, so a wait an
        interrupt ends leaves them for the next."""
        if self._behind is None:
            return None
        thread, settled_by = self._behind
        failure = let(settled_by.exception)
        thread.join()
        self._behind = None
        return failure

    def _selected(self, requests: Iterable[_Request[Row, Payload, Output, Answer]],
                  taken: dict[_Request[Row, Payload, Output, Answer], int],
                  admitted: Callable[[_Request[Row, Payload, Output, Answer]], bool]
                  ) -> tuple[list[tuple[_Request[Row, Payload, Output, Answer], int]], PassPlan[Row] | None]:
        """Choose one pass in submission order without mixing weight versions. Advance `taken`
        only through the prefix the final plan admits. Cancelling a request before its first
        row rebuilds the plan without it. Steps and warm-ups share this selection."""
        # Each row the plan holds, with its request, in the order the plan took them.
        placed: list[tuple[_Request[Row, Payload, Output, Answer], int]] = []
        plan: PassPlan[Row] | None = None
        for request in requests:
            if placed and request.served is not placed[0][0].served:
                break
            task = request.served.task
            taken.setdefault(request, request.taken)
            while taken[request] < len(request.scored.rows):
                # The pass grows a row at a time, each placed once (`Scoring.planned`); its first row
                # runs whatever the plan says of it, a pass of its own.
                plan = task.planned() if plan is None else plan
                if not plan.add(request.scored.rows[taken[request]]) and placed:
                    return self._kept(placed, plan, taken), plan
                # A request dropped at its first row: the plan made again over the rows placed without its
                # row, so the pass is costed as it runs (`PassPlan.taken`) and, where none is placed, the
                # next request, perhaps another task's after a reload, starts a plan of its own.
                if taken[request] == 0 and not admitted(request):
                    plan = self._replanned(task, placed)
                    break
                placed.append((request, taken[request]))
                taken[request] += 1
        return self._kept(placed, plan, taken), plan

    @staticmethod
    def _replanned(task: Scoring[Request, Row, Payload, Output, Answer],
                   placed: Sequence[tuple[_Request[Row, Payload, Output, Answer], int]]
                   ) -> PassPlan[Row] | None:
        """A plan of `placed`'s rows alone, in their order, or None where none is placed."""
        if not placed:
            return None
        plan = task.planned()
        for request, index in placed:
            plan.add(request.scored.rows[index])
        return plan

    @staticmethod
    def _kept(placed: list[tuple[_Request[Row, Payload, Output, Answer], int]], plan: PassPlan[Row] | None,
              taken: dict[_Request[Row, Payload, Output, Answer], int]
              ) -> list[tuple[_Request[Row, Payload, Output, Answer], int]]:
        """`placed`'s rows the plan runs now (`PassPlan.taken`: the first it added, the first always): a
        request whose row the pass leaves takes it and its rows after first in the next pass (`taken`),
        running already (its first row's pass may be the next)."""
        run = len(placed) if plan is None else max(plan.taken(), 1)
        for request, index in placed[run:]:
            taken[request] = min(taken[request], index)
        return placed[:run]

    def run(self) -> None:
        """Step until no request waits, and wait on the programs a warm-up compiles behind
        (`compile_waiting`), or a lazy server's every other once its first pass answered (`from_task`),
        raising where they failed; a step that raises leaves them settled too, its own failure raised. What
        ends it otherwise, an interrupt, stops the server as a step's failure does, every waiting request
        settled with it (`fail`), what compiles behind left the server's. The processes of a server over
        several run it as one operation (`together`), each pass entered by all of them or none (`_agreed`),
        and an interrupt any takes lands between two passes, as it waits for the programs behind, or as they
        end, on each."""
        with interrupts_held_but() as let, within(self._processes):
            def passed() -> BaseException | None:
                while self._passed(lambda: let(_nothing)) is not None:
                    pass
                return self._joined(let)

            try:
                unmade = together("scoring run", passed)
            except BaseException as failure:
                self.fail(failure)
                if isinstance(failure, Exception):
                    self._joined(let)
                raise
        if unmade is not None:
            raise unmade

    def warmed(self) -> None:
        """Wait for the programs compiling behind the passes, raising what they failed by, as `run` does
        where it ends: an engine's close (`dew.inference.engine.Warming`)."""
        if (unmade := self._joined(lambda work: work())) is not None:
            raise unmade

    def reload(self, task: Scoring[Request, Row, Payload, Output, Answer], variables: Variables) -> None:
        """Serve `task` with `variables` in place of the current pair, both at once, for every request
        submitted after: a request is scored by the pair that laid it out, so its answer pairs one
        task with its own weights, as a task's calibration is fitted to the weights it came with.
        The tree must match the served one (`dew.inference.engine.checked`), and its leaves are
        copied onto the served placement before the swap. Safe against a `step` on another thread. The
        processes of a server over several reload it at one point between their steps, as one operation
        (`together`): each or none (`dew.inference.engine.admitted`), an interrupt one takes landing past the
        swap on all."""
        # A stage-local run's store is read on its stored layers, as the served tree holds them, by the
        # layers its task's model names.
        from dew.nn.backbones.layer_names import stacked_by_stage, stored_layers

        def laid() -> Variables:
            if not stacked_by_stage(variables) or stacked_by_stage(self.variables):
                return checked(variables, self.variables)
            if not isinstance(task, ModelScoring):
                raise ValueError(f"a stage-local run's store reloads into a scoring task that names the "
                                 f"model its passes read (ModelScoring); a {type(task).__name__} names none")
            return checked(stored_layers(task.model, variables, lazily=True), self.variables)

        def swapped() -> None:
            incoming = admitted(laid, pooled=self.pooled)
            held = agreed("reloaded weights", lambda: reloaded(incoming, self.variables, pooled=self.pooled))
            self._served = _Served(task, held, self._served.version + 1)

        with within(self._processes):
            together("a scoring server's reload", swapped)

    @contextlib.contextmanager
    def _context(self) -> Iterator[None]:
        """The mesh the task's pass traces under, and its projections' weights each whole (`placing`,
        `dew.nn.sharding.FORWARD`), so a projection mapped per shard takes a launch on each device's rows."""
        with (within(self._processes),
              contextlib.nullcontext() if self.mesh is None else jax.set_mesh(self.mesh),
              placing(None if self.mesh is None else FORWARD)):
            yield

    def fail(self, failure: BaseException) -> None:
        """Stop serving after `failure`: every waiting request, one a pass took among them, settles with it,
        and a later submission or step is refused."""
        for request in self._waiting.failed(failure):
            settled(request.future, failure)


def _nothing() -> None:
    """No engine to wake (`ScoringServer.arrived`), or nothing to do but let an interrupt in."""


_WARMING: contextvars.ContextVar[threading.Thread | None] = _cache.untraced(
    contextvars.ContextVar("scoring_warmup", default=None))


def before_admission() -> None:
    """Serialize new admission votes with a pool's warm-up. Steps over ready programs never
    wait here. The caller of `run` observes a warm-up failure after settling the live requests."""
    if (worker := _WARMING.get()) is not None:
        worker.join()
