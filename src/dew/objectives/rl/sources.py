"""Session sources over a `RolloutServer`: in-process environments and single-turn prompts.

Both implement `SessionSource` for `RolloutScheduler`, drawing every model
call from a versioned `RolloutServer` (Dew's native server, vLLM or SGLang)
one request at a time, so turns of different sessions interleave in the
engine's continuous batch instead of waiting on a lock-step cohort.

`EnvironmentSource` runs the in-process `Environment` protocol that
`EpisodeCollector` runs, one session per sample on a worker thread, through
the same per-episode state, `EpisodeProgress`: its context limit, its
record of each call with the observation that followed it, and its finite
verifier reward. Each turn submits the observation's context and steps the
environment with the drawn action; the episode becomes a `Session` through
`session_of`, as `EpisodeCollector`'s do, so both feed one packer. Each
call keeps the version its draw reports (`Draw.version`), so a session that
spans a weight push carries both versions.

The statuses follow the scheduler's failure policy. An infrastructure
failure is an INFRA_ERROR session, retried and never scored: a draw the
server cancelled, an environment that reports ERROR, and an
`InfrastructureError` or `OSError` that the draw, the environment, the
verifier or the reward fails with. Those are an engine that cannot be
reached, times out or answers 5xx or 429 (the remote rollout servers), a
lost connection, a sandbox past its wall clock or with a dead worker
(`SubprocessEnvironment`), a container runtime that starts no container or
stalls removing one (`ContainerRunner`), and any boundary failure a
callback reports as an `InfrastructureError`. A context, token or turn
limit truncates, and only COMPLETED and TRUNCATED sessions reach the
verifier. Any other error is broken code or a broken contract, such as a
non-finite reward or likelihood, or an environment that returns no
`Observation`: it fails the rollout's future, and the scheduler raises it.

`PromptSource` is the single-turn case: one call per sample, scored on
decoded text by a reward on scorer threads as each draw finishes, so
verification overlaps generation.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from uuid import uuid4

import jax

from dew.inference.engine import settled
from dew.inference.rollouts import INFRASTRUCTURE, DatedDraws, Draw, RolloutServer, SessionServer, counted

from .episodes import (
    Environment,
    Episode,
    EpisodeId,
    EpisodeProgress,
    EpisodeStatus,
    ending,
    session_of,
    step_action,
)
from .rollout import PromptTask, Reward, scored_draw
from .sessions import Call, Session, Status, Task


def _failure(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _draw_failure(drawn: Future[Draw]) -> str | None:
    """Why the server returned no draw on the finished `drawn`, or None when it returned one.

    A draw the server cancelled, or one its infrastructure failed, is
    missing; any other failure is a broken server or policy, and is raised.
    """
    if drawn.cancelled():
        return "draw: cancelled by the server"
    failure = drawn.exception()
    if failure is None:
        return None
    if isinstance(failure, INFRASTRUCTURE):
        return f"draw: {_failure(failure)}"
    raise failure


def _drawn_by(server: RolloutServer, draw: Future[Draw], submitted: int) -> int | None:
    """The version `draw`, of a session submitted under `submitted`, is being drawn by or was: as `server`
    says where it can (`DatedDraws`), else `submitted`. None for one its engine gave nothing of."""
    if not draw.done():
        return server.drawing_version(draw) if isinstance(server, DatedDraws) else submitted
    return None if draw.cancelled() or draw.exception() is not None else draw.result().version


@dataclass
class _Handle:
    version: int
    """The version the session was submitted under."""
    wake: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    first: Future[Draw] | None = None
    """The session's first call, None before it."""
    binding: str = field(default_factory=lambda: uuid4().hex)
    """What names the session: its record, and its calls' session on a server that keeps one."""


class EnvironmentSource:
    """Runs `Environment` sessions against a `RolloutServer`, each on its own worker thread.

    `environment(task, identity)` enters one environment per session, and
    `verifier(task, episode)` scores completed and truncated episodes. Both
    read the task's own payload, and `identity.task` is the submission's
    serial number. `workers` is the most sessions that run at once, and the
    server batches their calls. Over a server that keeps a session's cache
    between its draws (`SessionServer`), an episode's calls go on one session
    of the episode's own, which ends with it. The server's sampling policy must set an EOS
    id or a stop string. `cancel` stops a session at its next turn or during a draw, but
    never inside `environment.step`. So an environment must bound its own
    step time, as `SubprocessEnvironment` does with its wall clock, or a hung
    step holds its worker until it returns. An action carries the draw's raw
    likelihoods when the server reports them, and None when it does not.
    """

    def __init__(self, server: RolloutServer,
                 environment: Callable[[Task, EpisodeId], AbstractContextManager[Environment]],
                 verifier: Callable[[Task, Episode], float], *, max_prompt_tokens: int, max_new_tokens: int,
                 max_turns: int, workers: int = 64):
        for name, value in (("max_prompt_tokens", max_prompt_tokens), ("max_new_tokens", max_new_tokens),
                            ("max_turns", max_turns), ("workers", workers)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        ending(server.sampling)
        self.server, self.environment, self.verifier = server, environment, verifier
        self.max_prompt_tokens, self.max_new_tokens, self.max_turns = (
            max_prompt_tokens,
            max_new_tokens,
            max_turns,
        )
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dew-episode")
        self._lock = threading.Lock()
        self._handles: dict[Future[Session], _Handle] = {}
        self._serial = 0

    def submit(self, task: Task, samples: int, *, version: int, key: jax.Array,
               loop_passes: int | None = None) -> list[Future[Session]]:
        """`samples` episodes of `task` under policy `version`, each turn drawn at a looped model's
        `loop_passes` where given (`RolloutServer.submit`'s), the count asked of the server only where one is
        set, refused before any session is numbered or opens where the server takes none
        (`rollouts.counted`)."""
        counted_by = counted(self.server.submit, loop_passes, "a rollout server's submit")
        with self._lock:
            serial = self._serial
            self._serial += 1
        futures = []
        for sample in range(samples):
            handle = _Handle(version)
            drawn = jax.random.fold_in(key, sample)
            identity = EpisodeId(serial, 0, sample, tuple(int(word) for word in jax.random.key_data(drawn)))
            future = self._pool.submit(self._episode, task, identity, version, drawn, handle, counted_by)
            with self._lock:
                self._handles[future] = handle
            future.add_done_callback(self._forget)
            futures.append(future)
        return futures

    def cancel(self, futures: Sequence[Future[Session]]) -> None:
        """Stop the given sessions at their next turn, or during a draw. Queued sessions never start."""
        for future in futures:
            if future.cancel():
                continue
            with self._lock:
                handle = self._handles.get(future)
            if handle is not None:
                handle.cancelled = True
                handle.wake.set()

    def oldest_version(self, future: Future[Session]) -> int | None:
        """The version an unfinished session's first call is or was drawn by: the server's only rises."""
        with self._lock:
            handle = self._handles.get(future)
        return None if handle is None or handle.first is None else _drawn_by(
            self.server, handle.first, handle.version)

    def close(self) -> None:
        """Cancel every session and wait for the running ones to release their environments."""
        with self._lock:
            running = list(self._handles)
        self.cancel(running)
        self._pool.shutdown(wait=True, cancel_futures=True)

    def _forget(self, future: Future[Session]) -> None:
        with self._lock:
            self._handles.pop(future, None)

    @property
    def _sessions(self) -> SessionServer | None:
        """The server where it keeps a session's cache between its draws, else None."""
        return self.server if isinstance(self.server, SessionServer) else None

    def _draw(self, context: tuple[int, ...], key: jax.Array, handle: _Handle,
              counted_by: Mapping[str, int]) -> Future[Draw] | None:
        """One call on the server, with the count of a looped model's passes `submit` admitted
        (`counted_by`), on the handle's session where the server keeps one, finished, or None when the session
        is cancelled while it runs."""
        handle.wake.clear()
        if handle.cancelled:
            return None
        sessions, tokens = self._sessions, self.max_new_tokens
        pending = (self.server.submit(context, tokens, key=key, **counted_by) if sessions is None else
                   sessions.submit(context, tokens, key=key, session_id=handle.binding, **counted_by))
        handle.first = handle.first or pending
        pending.add_done_callback(lambda _: handle.wake.set())
        handle.wake.wait()
        if handle.cancelled and not pending.done():
            # Its draw withdrawn too, where the server can (`RolloutServer.submit`'s future).
            pending.cancel()
            return None
        return pending

    def _play(self, episode: EpisodeProgress, environment: Environment, key: jax.Array,
              handle: _Handle, counted_by: Mapping[str, int]) -> None:
        """Run the episode's turns, each a draw on the server with its admitted count (`counted_by`) and an
        environment step."""
        episode.begin(environment.reset())
        for turn in range(self.max_turns):
            context = episode.next_context(max_prompt_tokens=self.max_prompt_tokens)
            if context is None:
                return
            drawn = self._draw(context, jax.random.fold_in(key, turn), handle, counted_by)
            if drawn is None:
                episode.stop(EpisodeStatus.CANCELLED, "cancelled by the scheduler")
                return
            failed = _draw_failure(drawn)
            if failed is not None:
                episode.stop(EpisodeStatus.ERROR, failed)
                return
            draw = drawn.result().checked(self.server.sampling)
            if draw.prompt != context:
                raise ValueError("the server returned a draw for another context")
            episode.pending = draw
            episode.commit(draw, step_action(environment, draw))

    def _episode(self, task: Task, identity: EpisodeId, version: int, key: jax.Array, handle: _Handle,
                 counted_by: Mapping[str, int]) -> Session:
        """One episode's session (`_run`), the server's own of it ended before its future settles, so what
        waits for the episodes and then for the server (its engines' sleep) finds it ended."""
        try:
            return self._run(task, identity, version, key, handle, counted_by)
        finally:
            if handle.first is not None and (sessions := self._sessions) is not None:
                sessions.close_session(handle.binding)

    def _run(self, task: Task, identity: EpisodeId, version: int, key: jax.Array, handle: _Handle,
             counted_by: Mapping[str, int]) -> Session:
        episode = EpisodeProgress(identity, self.server.sampling)
        binding = handle.binding
        broken = False
        try:
            with self.environment(task, identity) as environment:
                try:
                    self._play(episode, environment, key, handle, counted_by)
                except INFRASTRUCTURE:
                    raise
                except BaseException:
                    broken = True
                    raise
            if episode.status not in (EpisodeStatus.ERROR, EpisodeStatus.CANCELLED):
                episode.score(lambda finished: self.verifier(task, finished), version, binding)
        except INFRASTRUCTURE as error:
            if broken:
                # The environment's exit failed while broken code was raising: the failure carries
                # that error as its context and is raised, not retried.
                raise
            # The draw's, the environment's or the verifier's boundary failed: infrastructure, retried.
            episode.abort(EpisodeStatus.ERROR, _failure(error))
        # Each call keeps its draw whole, the engine's routing and sampling support with it.
        return replace(session_of(episode.episode(version, binding), group=""), task=task.id)


class _Rollout:
    """One of a `PromptSource`'s rollouts: its `future`, the draw it scores and the version it was submitted
    under. Its future settles once: claimed for its reward, or cancelled and its waiters told, which
    `concurrent.futures.wait` counts a cancelled future done by."""

    def __init__(self, drawn: Future[Draw], version: int) -> None:
        self.future: Future[Session] = Future()
        self.drawn, self.version = drawn, version
        self._lock = threading.Lock()
        self._claimed = False

    def claim(self) -> bool:
        """Whether the rollout is the caller's to settle, as the first claim of one still wanted is alone;
        the first of a cancelled one tells its waiters."""
        with self._lock:
            if self._claimed:
                return False
            self._claimed = True
            return self.future.set_running_or_notify_cancel()

    def withdraw(self) -> None:
        """Cancel the rollout unless its reward is running: as where its holder cancels it, its waiters are
        told and its draw withdrawn where the server can (`RolloutServer.submit`'s future)."""
        self.future.cancel()


class PromptSource:
    """Draws one completion per sample of a `prompt_tasks` task and scores its decoded text.

    `decode` turns the sampled ids into text, and `reward` scores that text,
    without the EOS id a draw ended on but with a stop string it ended on
    (`Draw.response`), on `scorers` threads as soon as each draw finishes. A
    draw that ends on its token budget is TRUNCATED and still scored. A
    draw the server cancelled, and an `InfrastructureError` or `OSError`
    the draw or the reward fails with, such as an unreachable engine or a
    container runtime that started no container, give an INFRA_ERROR
    session. A non-finite reward and any other error of the draw, the
    decode or the reward resolve the rollout's future with the exception, so
    no future is left pending.
    """

    def __init__(
        self,
        server: RolloutServer,
        reward: Reward,
        *,
        decode: Callable[[Sequence[int]], str],
        max_new_tokens: int,
        scorers: int = 16,
    ):
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("a rollout generates at least one token")
        self.server, self.reward, self.decode, self.max_new_tokens = server, reward, decode, max_new_tokens
        self._scorers = ThreadPoolExecutor(max_workers=scorers, thread_name_prefix="dew-reward")
        self._lock = threading.Lock()
        self._closed = False
        self._rollouts: dict[Future[Session], _Rollout] = {}
        """Each unfinished rollout, by its future."""

    def submit(self, task: Task, samples: int, *, version: int, key: jax.Array,
               loop_passes: int | None = None) -> list[Future[Session]]:
        """`samples` draws of `task`'s prompt under policy `version`, at a looped model's `loop_passes`
        where given (`RolloutServer.submit`'s)."""
        if self._closed:
            raise RuntimeError("the prompt source is closed")
        prompt = PromptTask.of(task)
        keywords = counted(self.server.submit, loop_passes, "a rollout server's submit")
        return [self._scored(task, prompt, version, self.server.submit(
            prompt.ids, self.max_new_tokens, key=jax.random.fold_in(key, k), **keywords))
                for k in range(samples)]

    def cancel(self, futures: Sequence[Future[Session]]) -> None:
        """Cancel the rollouts' futures and their draws, none scored: a draw withdrawn where its server can
        (`RolloutServer.submit`'s future; Dew's own frees its slot and its pages, row 17628: a lookahead
        batch drawn again at another count left its draws holding them to their budgets' end), and finished
        on any other server."""
        for future in futures:
            rollout = self._rollouts.get(future)
            if rollout is not None:
                rollout.withdraw()

    def oldest_version(self, future: Future[Session]) -> int | None:
        """The version an unfinished rollout is or was drawn by."""
        held = self._rollouts.get(future)
        return None if held is None else _drawn_by(self.server, held.drawn, held.version)

    def close(self) -> None:
        """Stop the source: a reward running finishes, and a rollout whose reward has not started is
        cancelled, its draw withdrawn with it. The caller closes the server; this method does not."""
        with self._lock:
            self._closed = True
            outstanding = list(self._rollouts.values())
        for rollout in outstanding:
            rollout.withdraw()
        self._scorers.shutdown(wait=True, cancel_futures=True)

    def _rollout(self, task: Task, prompt: PromptTask, version: int, drawn: Future[Draw]) -> Session:
        source = prompt.record.data_source
        failed = _draw_failure(drawn)
        if failed is not None:
            return Session(task.id, "", 0, 0, (), Status.INFRA_ERROR, None, {}, failed, source)
        draw = drawn.result().checked(self.server.sampling)
        if draw.version < version:
            return Session(task.id, "", 0, 0, (), Status.INFRA_ERROR, None, {},
                           f"draw: served by version {draw.version}, submitted under {version}", source)
        return scored_draw(task.id, 0, Call.of(draw), self.decode(draw.response(self.server.sampling)),
                           prompt.record, self.reward)

    def _scored(self, task: Task, prompt: PromptTask, version: int, drawn: Future[Draw]) -> Future[Session]:
        """The draw's future, chained into its reward on a scorer thread."""
        rollout = _Rollout(drawn, version)
        scored = rollout.future

        def score() -> None:
            if not rollout.claim():
                return
            try:
                session = self._rollout(task, prompt, version, drawn)
            except BaseException as failure:
                # Broken code or a broken contract, not infrastructure: the scheduler raises it.
                settled(scored, failure)
                return
            settled(scored, session)

        def chained(_: Future[Draw]) -> None:
            try:
                job = self._scorers.submit(score)
            except Exception as failure:
                # Closed, its draw is no longer to be scored; else no thread started for it, a fault of its
                # own, and the job it may have left queued finds the rollout claimed.
                if self._closed:
                    rollout.withdraw()
                elif rollout.claim():
                    settled(scored, failure)
                return
            job.add_done_callback(lambda job: rollout.withdraw() if job.cancelled() else None)

        def ended(done: Future[Session]) -> None:
            with self._lock:
                del self._rollouts[done]
            if done.cancelled():
                # Cancelled here or by its holder: its waiters told whatever its draw does, withdrawn too.
                rollout.claim()
                drawn.cancel()

        with self._lock:
            self._rollouts[scored] = rollout
            closed = self._closed
        scored.add_done_callback(ended)
        drawn.add_done_callback(chained)
        if closed:
            rollout.withdraw()
        return scored
