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
import functools
import itertools
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import jax

from dew.batch import Variables
from dew.inference.engine import Timed, Waiting, normalized, reloaded, settled
from dew.inference.tasks import held
from dew.nn.inputs import mesh_of
from dew.nn.protocols import StagedStacks
from dew.nn.sharding import FORWARD, placing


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
    share of its passes' tokens its rows held, per pass shape (`dew.decision.task.PassTokens`)."""

    def metrics(self) -> dict[str, float]:
        """Its passes' metrics so far, by name; none before a pass."""
        ...


class _Request[Row, Payload, Output, Answer]:
    def __init__(self, scored: ScoringRequest[Row, Payload], served: tuple[Scoring, Variables]) -> None:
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
        if rows is not None and rows < 1:
            raise ValueError(f"a step looks at a request or more, not {rows}")
        self.rows = rows
        # Placed as given: the task's pass reads the weights at the storage it was handed them in.
        placed = held(variables)
        self._served = (task, placed)
        """The task and the weights it scores with, one pair: a request keeps the pair that admitted
        it, and a reload replaces both at once, so an answer never pairs one task with another's
        weights."""
        self.mesh = mesh_of(placed)
        # Read off the leaves, which a call's server is built over: no program traced, and no reference
        # held to the weights a reload replaces.
        self._source_shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), placed)
        self._waiting: Waiting[_Request[Row, Payload, Output, Answer]] = Waiting(
            "the server stopped after a step failed")
        """The requests waiting for a pass, or for the rest of their rows."""
        self.arrived: Callable[[], None] = _nothing
        """Called after each submission: an `Engine` serving this kind wakes to it."""
        self.pooled = self.mesh is not None and not jax.sharding.NamedSharding(
            self.mesh, jax.sharding.PartitionSpec()).is_fully_addressable
        """Whether its weights' mesh spans several processes (`Kind.pooled`), which an `Engine`, stepping a
        kind of one process, refuses."""
        self.programs: tuple[object, ...] = ()
        """The shapes of the programs compiled ahead of the passes that run them, one each: every pass's up
        front (`from_task`), and those the requests waiting run (`compile_waiting`)."""
        self._behind: tuple[threading.Thread, Future[None]] | None = None
        """The thread compiling the programs a warm-up compiles behind its first pass's
        (`compile_waiting(behind=True)`), or every program the task states behind a lazy server's first
        answer (`from_task`), and the future it settles, which `run` waits on as it ends."""
        self._lazy = False
        """Whether every program the task states compiles behind the first pass once it has answered
        (`from_task`)."""

    @classmethod
    def from_task(cls, task: Scoring[Request, Row, Payload, Output, Answer], variables: Variables, *,
                  rows: int | None = None, ahead: bool = False
                  ) -> ScoringServer[Request, Row, Payload, Output, Answer]:
        """A server over `task`'s passes with `variables`, held resident; a step looks at every waiting
        request, or at most `rows`. Its first pass compiles its own programs as it runs, and once it has
        answered, every other program the task states (`Scoring.compile`) compiles behind the steps of its
        `run` on a thread of its own, so a cold start's first answer waits on its own pass's programs
        alone, never every shape's. `ahead` compiles every program before it returns (the shapes
        `ScoringServer.programs` holds), for an offline job compiling none while it serves. Built within
        `dew.training.ahead.kept`, with the file an earlier process of this task kept its programs in
        (`dew.training.ahead.keeping`), it loads each program the file holds for a pass in place of
        compiling it, its trace and lowering proving it. The process's GPU pool is Dew's where JAX has not
        opened it (`ready_process`)."""
        from dew.training.runtime import ready_process

        ready_process()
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
        return self._served[0]

    @property
    def variables(self) -> Variables:
        return self._served[1]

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

    def submit(self, request: Request) -> Timed[Answer]:
        """Queue one request and return its future answer. The task lays it out here, so a request it
        refuses raises its ValueError here, and the others go on."""
        # Laid out by the task served now, which scores it with its weights, whatever reloads meanwhile.
        served = self._served
        waiting: _Request[Row, Payload, Output, Answer] = _Request(served[0].admit(request), served)
        if waiting.scored.rows:
            self._waiting.append(waiting)
        else:
            self._waiting.check()
            # A request of no rows needs no pass: it is answered as it is admitted.
            waiting.future.set_running_or_notify_cancel()
            waiting.future.admitted = waiting.future.finished = time.perf_counter()
            settled(waiting.future, served[0].answer(waiting.scored.payload, []))
            return waiting.future
        self.arrived()
        return waiting.future

    def step(self) -> None:
        """Run one pass over the waiting rows, and answer every request whose last row it scores."""
        self._waiting.check()
        chosen, plan = self._chosen()
        if not chosen:
            return
        task, variables = chosen[0][0].served
        rows = [request.scored.rows[index] for request, index in chosen]
        requests = list(dict.fromkeys(request for request, _ in chosen))
        with self._context():
            try:
                ran = finalized(plan, rows)
                for (request, index), output in zip(chosen, task.forward(variables, ran), strict=True):
                    request.outputs[index] = output
                done = [request for request in requests if request.taken == len(request.outputs)]
                answers = [task.answer(request.scored.payload, request.outputs) for request in done]
            except BaseException as failure:
                # The pass's requests and every waiting one learn why, as for an output too few or too
                # many; the step's caller does too.
                self.fail(failure, requests)
                raise
        now = time.perf_counter()
        for request, answer in zip(done, answers, strict=True):
            self._waiting.queue.remove(request)
            request.future.finished = now
            settled(request.future, answer)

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
        """Compile the program each pass over the requests waiting now runs, as the steps would take them
        (`_selected`: oldest first, at most `rows` requests looked at a pass), each once and before any
        step, so serving them compiles none: a known offline workload, submitted whole, then run
        (`run`), compiles its own passes' programs alone, not every shape the task serves at (row
        15396), whether the server was built to compile the task's whole ladder behind its first answer
        (`from_task`) or not: the workload, once known, is its preparation. The task says which programs
        (`Scoring.compile_passes`): a decision's text passes', a pass of images compiling on its first.
        `programs` holds their shapes beside those compiled up front.

        `behind`, the first pass's program alone before it returns, so the first step scores at once, and
        every other pass's on a thread of its own, under one block that compiles them at once
        (`compiled_together`), behind the steps: a step whose program the block holds waits on the block,
        never compiling it again, and `run` waits on the block as it ends, raising where it failed. Their
        shapes join no `programs`: the block answers a program another thread is compiling by its shapes
        alone, neither owning nor waiting on that compile, so none it states is known compiled; `programs`
        holds the first pass's. Refused within a block compiling at once, whole or behind: there it would
        compile nothing before that block ends, and its thread would share that block's calls."""
        from dew.nn.kernels.options import compiling_together

        if compiling_together():
            raise ValueError("a warm-up compiles its programs before it returns, or behind its steps on a "
                             "thread of its own; within a block compiling at once (compiled_together) it "
                             "compiles none before the block ends")
        self._joined()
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

        # Each pair's passes, a task's and the weights it scores with, by the pair (one a request keeps), the
        # passes of a pair whose requests a reload's interleaved compiled together.
        passes: dict[int, tuple[tuple[Scoring, Variables], list[Sequence[Row]]]] = {}
        while left:
            placed, plan = self._selected(itertools.islice(left, self.rows), taken, admitted)
            for request in dropped:
                left.remove(request)
            dropped.clear()
            while left and taken.get(left[0], left[0].taken) == len(left[0].scored.rows):
                left.popleft()
            if placed:
                served = placed[0][0].served
                rows = [request.scored.rows[index] for request, index in placed]
                passes.setdefault(id(served), (served, []))[1].append(finalized(plan, rows))
        pairs = list(passes.values())
        if behind and pairs:
            (served, (first, *rest)), *later = pairs
            self._held(self._compiled([(served, [first])]))
            self._behind = _behind(self, lambda: self._compiled([(served, rest), *later]))
        else:
            self._held(self._compiled(pairs))

    def _compiled(self, pairs: Sequence[tuple[tuple[Scoring, Variables], Sequence[Sequence[Row]]]]) -> list:
        """Compile each pair's passes' programs (`Scoring.compile_passes`) under the server's context: their
        shapes, for `programs` once their compiles settle (`_held`), which within a block compiling them at
        once (`compiled_together`) is as it ends, after the shapes are stated."""
        shapes: list = []
        with self._context():
            for (task, variables), rows in pairs:
                if rows:
                    shapes.extend(task.compile_passes(variables, rows))
        return shapes

    def _held(self, shapes: Sequence[object]) -> None:
        """`shapes`, programs compiled, among `programs`, each once."""
        for program in shapes:
            # Matched by equality, as a task states them (`Scoring.compile`), hashable or not.
            if program not in self.programs:
                self.programs += (program,)

    def _joined(self, raising: bool = True) -> None:
        """Wait on the programs a warm-up compiles behind (`compile_waiting(behind=True)`), raising where they
        failed and `raising`."""
        behind, self._behind = self._behind, None
        if behind is None:
            return
        thread, settled_by = behind
        thread.join()
        if raising and (failure := settled_by.exception()) is not None:
            raise failure

    def _selected(self, requests: Iterable[_Request[Row, Payload, Output, Answer]],
                  taken: dict[_Request[Row, Payload, Output, Answer], int],
                  admitted: Callable[[_Request[Row, Payload, Output, Answer]], bool]
                  ) -> tuple[list[tuple[_Request[Row, Payload, Output, Answer], int]], PassPlan[Row] | None]:
        """The rows of one pass over `requests`, each with its request, oldest first: while the task says
        they fit, from requests of one pair, a request's rows in order from the `taken` it has taken so
        far, as many of them as the plan runs now (`PassPlan.taken`), the rest first in the next pass;
        `taken` advanced past the pass's (a request's own `taken` where it holds none yet). A request is
        `admitted` at its first row (False drops it, the plan made again without it); and the plan that took
        them, which finalizes the pass (`finalized`), None where none is placed. The one selection of a
        pass, a step's (`_chosen`) and a warm-up's (`compile_waiting`)."""
        # Each row the plan holds, with its request, in the order the plan took them.
        placed: list[tuple[_Request[Row, Payload, Output, Answer], int]] = []
        plan: PassPlan[Row] | None = None
        for request in requests:
            if placed and request.served is not placed[0][0].served:
                break
            task = request.served[0]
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
        raising where they failed; a step that raises leaves them settled too, its own failure raised."""
        try:
            while self._waiting.queue:
                self.step()
                if self._lazy:
                    # The first pass answered: every other program the task states compiles behind the
                    # steps, which this run waits on as it ends (a step driven elsewhere compiles each pass's
                    # own as it runs), after a warm-up's own compiles behind (`compile_waiting`), which it
                    # settles first, so their failure is this run's.
                    self._lazy = False
                    task, variables = self._served
                    compiling = functools.partial(task.compile, variables)
                    self._behind = _behind(self, functools.partial(_after, self._behind, compiling))
        except BaseException:
            self._joined(raising=False)
            raise
        self._joined()

    def reload(self, task: Scoring[Request, Row, Payload, Output, Answer], variables: Variables) -> None:
        """Serve `task` with `variables` in place of the current pair, both at once, for every request
        submitted after: a request is scored by the pair that laid it out, so its answer pairs one
        task with its own weights, as a task's calibration is fitted to the weights it came with.
        The tree must match the served one (`dew.inference.engine.normalized`), and its leaves are
        copied onto the served placement before the swap. Safe against a `step` on another thread."""
        # A stage-local run's store is read on its stored layers, as the served tree holds them, by the
        # layers its task's model names.
        from dew.nn.backbones.layer_names import stage_count, stored_layers

        if stage_count(variables) > 1:
            if not isinstance(task, ModelScoring):
                raise ValueError(f"a stage-local run's store reloads into a scoring task that names the "
                                 f"model its passes read (ModelScoring); a {type(task).__name__} names none")
            variables = stored_layers(task.model, variables)
        self._served = (task, reloaded(normalized(variables, self._source_shapes), self.variables))

    @contextlib.contextmanager
    def _context(self) -> Iterator[None]:
        """The mesh the task's pass traces under, and its projections' weights each whole (`placing`,
        `dew.nn.sharding.FORWARD`), so a projection mapped per shard takes a launch on each device's rows."""
        with (contextlib.nullcontext() if self.mesh is None else jax.set_mesh(self.mesh),
              placing(None if self.mesh is None else FORWARD)):
            yield

    def fail(self, failure: BaseException, taken: Sequence[_Request[Row, Payload, Output, Answer]] = ()
             ) -> None:
        """Stop serving after `failure`: every waiting request, and `taken`'s, settles with it, and a
        later submission or step is refused."""
        for request in self._waiting.failed(failure, *taken):
            settled(request.future, failure)


def _nothing() -> None:
    """No engine to wake."""


def _after(earlier: tuple[threading.Thread, Future[None]] | None, compiling: Callable[[], Iterable]
           ) -> Iterable:
    """`compiling()`'s programs once the compiles behind `earlier` (`_behind`'s) settled, raising where they
    failed."""
    if earlier is not None:
        thread, settled_by = earlier
        thread.join()
        if (failure := settled_by.exception()) is not None:
            raise failure
    return compiling()


def _behind(server: ScoringServer, compiling: Callable[[], Iterable]
            ) -> tuple[threading.Thread, Future[None]]:
    """`compiling()`'s programs compiled on a thread of their own under the server's context and one block of
    its own (`compiled_together`, which compiles them at once; the caller holds none open, `compile_waiting`,
    `from_task`): the thread, started, and the future it settles once the block settled, or with its
    failure."""
    from dew.nn.kernels.options import compiled_together

    settled_by: Future[None] = Future()
    context = contextvars.copy_context()

    def compiled() -> None:
        try:
            with server._context(), compiled_together():
                compiling()
        except BaseException as failure:
            settled_by.set_exception(failure)
        else:
            settled_by.set_result(None)
    thread = threading.Thread(target=context.run, args=(compiled,), name="scoring-compiles-behind",
                              daemon=True)
    thread.start()
    return thread, settled_by
