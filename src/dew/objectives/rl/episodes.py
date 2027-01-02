"""Tool episodes collected outside jit, each a session the rollout scheduler packs.

Execution belongs to a user-supplied, context-managed environment. Dew has
no default executor. Each model call retains its exact context and sampled
likelihoods; observations are inputs to later calls and never loss targets.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from asyncio import CancelledError as AsyncCancelledError
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import CancelledError
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import TYPE_CHECKING, ParamSpec, Protocol, TypeVar, runtime_checkable
from uuid import uuid4

import jax
import jax.numpy as jnp
import numpy as np

from dew._coordination import (
    PeerCancelled,
    PeerFailure,
    agree_process_phase,
    agreed,
    agreed_same,
    broadcast_from_process_zero,
)
from dew._records import JSON, integer, integers, text
from dew.batch import Variables, token_id
from dew.data.dataset import DataPartition
from dew.inference.rollouts import Draw, counted
from dew.layout import token_validity
from dew.nn.inputs import ModelInputs, mesh_of, pad_token_rows
from dew.nn.progress import Progress
from dew.registry import to_record
from dew.sampling.text import Generation, Sampling, policy_identity

from .sessions import Call, Session, Snapshot, Status, Task, Transcript, finite_reward, json_objects

if TYPE_CHECKING:
    from dew.inference.serving import Server
    from dew.inference.serving_caches import PagedKV
    from dew.inference.tasks import TextGeneration

    from .journal import EpisodeJournal, JournalRun

_log = logging.getLogger(__name__)

class EpisodeStatus(IntEnum):
    RUNNING = 0
    COMPLETED = 1
    TRUNCATED = 2
    CANCELLED = 3
    ERROR = 4


@dataclass(frozen=True)
class EpisodeId:
    """The identity of one sample within an attempt, reproducible from checkpointed work.

    `task` is the task id, `attempt` the trainer step that collected the
    sample, `sample` its global index, `seed` the key data drawn for it, and
    `branch` the cooldown branch that drew it (`Snapshot.branch`), None for
    the run's own: a branch draws at the run's steps and keys under other
    weights, and its episodes are its own.
    The harness can use this identity for its own idempotency records. Dew
    does not guarantee exactly-once external effects across process failure.
    """

    task: int
    attempt: int
    sample: int
    seed: tuple[int, ...]
    branch: str | None = None

    def __post_init__(self) -> None:
        integer(self.task, "task")
        integer(self.attempt, "attempt")
        integer(self.sample, "sample")
        object.__setattr__(self, "seed", integers(self.seed, "seed"))
        if self.branch is not None:
            text(self.branch, "branch")


@dataclass(frozen=True)
class Observation:
    """The exact next model context, or a terminal environment result.

    The harness handles chat formatting, tool-call parsing and context
    compaction. A terminal observation's context may be empty, but a running
    one needs a context. `detail` can hold a verifier result or an artifact
    reference without encoding it into device arrays. `reward` is what the
    environment paid for the action that led here, a step reward, or None
    where it pays only through the verifier at the end. `messages` are the
    chat messages, as JSON, the environment's context holds that it added
    here (a tool's result, a user's turn), which each later call's
    `Transcript` lists; the context's ids stay what the model reads.
    `compacted` marks a context the harness compacted: it replaces the
    history before it, so a later call's transcript lists this
    observation's messages and none before them, and its ids start a chain
    of their own (`sessions.pack`), the lineage the record keeps.
    `request` is the structured assistant message the environment parsed
    from the action that led here (its tool calls, as JSON): the call's
    transcript gives it as its response, and later calls' list it before
    this observation's messages.
    """

    context: tuple[int, ...]
    status: EpisodeStatus = EpisodeStatus.RUNNING
    detail: str = ""
    reward: float | None = None
    messages: tuple[Mapping[str, JSON], ...] = ()
    compacted: bool = False
    request: Mapping[str, JSON] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, EpisodeStatus):
            raise TypeError("observation status must be an EpisodeStatus")
        text(self.detail, "an observation's detail")
        if not isinstance(self.compacted, bool):
            raise TypeError("an observation's compacted is a bool")
        if self.reward is not None:
            object.__setattr__(self, "reward", finite_reward(self.reward))
        object.__setattr__(self, "messages", json_objects(self.messages, "an observation's messages"))
        if self.request is not None:
            (request,) = json_objects((self.request,), "an observation's request")
            object.__setattr__(self, "request", request)
        object.__setattr__(self, "context", tuple(token_id(token, where="an observation's context")
                                                  for token in self.context))
        if self.status == EpisodeStatus.RUNNING and not self.context:
            raise ValueError("a running environment must supply a model context")


@dataclass(frozen=True)
class Transition:
    """One model call of an episode, the `Draw` its environment acted on, and the observation that
    followed it."""

    action: Draw
    observation: Observation


@dataclass(frozen=True)
class Episode:
    """One episode as its driver ran it: its identity, the policy version every call was drawn
    under, the `sampling` policy that drew them, the environment's first observation, every call
    with the observation after it, and how it ended.

    An action ends as `sampling` ends a draw (`dew.inference.rollouts.check_ending`). EOS or a
    stop string ends the model turn, not the episode."""

    identity: EpisodeId
    policy_step: int
    sampling: Sampling
    initial: Observation | None
    transitions: tuple[Transition, ...]
    status: EpisodeStatus
    detail: str = ""
    reward: float | None = None
    # A collection binds exactly once. Its private origin is independent of
    # clocks, which can coincide across different runs or parameter trees.
    # Exclude the origin from value equality so replayed numerical records
    # remain comparable; the journal checks it before resuming a cohort.
    _binding_id: str = field(default="", repr=False, compare=False, kw_only=True)

    def __post_init__(self) -> None:
        integer(self.policy_step, "policy_step")
        if not isinstance(self.status, EpisodeStatus):
            raise TypeError("episode status must be an EpisodeStatus")
        text(self.detail, "an episode's detail")
        text(self._binding_id, "_binding_id")
        if self.reward is not None:
            object.__setattr__(self, "reward", finite_reward(self.reward))


class Environment(Protocol):
    """Executes one episode's tool calls for the caller.

    `reset` returns the first observation, and `step` returns the
    observation that follows an action. The caller provides each
    environment through a context manager and releases its resources when
    the context exits.
    """

    def reset(self) -> Observation: ...

    def step(self, action: Draw) -> Observation: ...


@runtime_checkable
class RecoverableEnvironment(Environment, Protocol):
    """Saves and restores its tool state as an opaque snapshot, so a resume replays no completed call.

    `get_state` returns the snapshot as bytes, and `set_state` restores it.
    `EpisodeJournal` needs an environment of this kind.
    """

    def get_state(self) -> bytes: ...

    def set_state(self, state: bytes) -> None: ...

EnvironmentFactory = Callable[[EpisodeId], AbstractContextManager[Environment]]
Verifier = Callable[[Episode], float]
EpisodeRecorder = Callable[[Episode], None]


class EpisodeInference(Protocol):
    """Draws actions from a bound policy and returns the actual sampling likelihoods.

    `bind(variables, progress)` returns an inference that generates from that one
    weight snapshot, at the run's `progress` a model that reads one draws at (`dew.nn.progress`), or at
    its own where none is given.
    """

    def bind(self, variables: Variables, /, progress: Progress | None = None) -> EpisodeInference: ...

    def __call__(self, inputs: ModelInputs | Sequence[Sequence[int]], max_new_tokens: int, /,
                 *, key: jax.Array, sampling: Sampling, loop_passes: int | None = None) -> Generation: ...


class EpisodeFailure(RuntimeError):
    """Reports a failed collection and keeps the partial episode in `episode` for the caller."""

    def __init__(self, episode: Episode):
        self.episode = episode
        super().__init__(f"episode {episode.identity}: {episode.status.name.lower()}: {episode.detail}")


class EpisodeCancelled(CancelledError):
    def __init__(self, episode: Episode):
        self.episode = episode
        super().__init__(f"episode {episode.identity} cancelled: {episode.detail}")


_T = TypeVar("_T")
_P = ParamSpec("_P")


class _StatusStop(RuntimeError):
    """An environment returned an explicit error or cancellation outcome."""


@dataclass
class EpisodeProgress:
    """One episode while a driver runs it: what its environment showed, its calls and how it ended.

    `EpisodeCollector` advances a cohort of these in lock step, and
    `EnvironmentSource` one per session. Both adopt observations, apply the
    turn and context limits, record each call with the observation that
    followed it and score finished episodes through it. Each keeps its own
    failure policy.
    """

    identity: EpisodeId
    sampling: Sampling
    environment: Environment | None = None
    initial: Observation | None = None
    observation: Observation | None = None
    transitions: list[Transition] = field(default_factory=list)
    pending: Draw | None = None
    """A call already drawn whose observation is not in yet."""
    status: EpisodeStatus = EpisodeStatus.RUNNING
    detail: str = ""
    reward: float | None = None
    error: BaseException | None = None

    def invoke(self, operation: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs) -> _T:
        """Call `operation`, remembering the error it raised on this slot.

        The abort path names the slot that failed first, which is what
        separates the one true error from the cancellations beside it.
        """
        try:
            return operation(*args, **kwargs)
        except BaseException as error:
            self.error = error
            raise

    def observe(self, observation: Observation) -> None:
        """Adopt an environment's observation as this episode's current state.

        Anything but an `Observation` raises TypeError.
        """
        if not isinstance(observation, Observation):
            raise TypeError("environment methods must return an Observation")
        self.observation = observation
        self.status, self.detail = observation.status, observation.detail

    def begin(self, observation: Observation) -> None:
        """Adopt the environment's first observation."""
        self.observe(observation)
        self.initial = observation

    def next_context(self, *, max_prompt_tokens: int) -> tuple[int, ...] | None:
        """Return the context of the episode's next call, or None when it makes no more calls.

        A context longer than `max_prompt_tokens` truncates the episode here
        instead of being drawn from. The driver bounds the number of calls,
        and `score` truncates an episode that is still running after its
        last one.
        """
        if self.status != EpisodeStatus.RUNNING:
            return None
        observation = self.observation
        assert observation is not None
        if len(observation.context) > max_prompt_tokens:
            self.stop(EpisodeStatus.TRUNCATED, "next context exceeds max_prompt_tokens")
            return None
        return observation.context

    def commit(self, action: Draw, observation: Observation) -> None:
        """Record `action`, the pending call, with the observation that followed it, and adopt that."""
        self.observe(observation)
        self.transitions.append(Transition(action, observation))
        self.pending = None

    def stop(self, status: EpisodeStatus, detail: str) -> None:
        """End the episode at `status` without an observation, as a limit or a driver does."""
        self.status, self.detail = status, detail

    def abort(self, status: EpisodeStatus, detail: str) -> None:
        """End the episode at a failure `status`, unscored. A pending call stays
        on the record with the failure it met."""
        self.stop(status, detail)
        self.reward = None
        if self.pending is not None:
            self.transitions.append(Transition(self.pending, Observation((), status, detail)))
            self.pending = None

    def score(self, verifier: Verifier, policy_step: int, binding_id: str) -> None:
        """Score the finished episode with `verifier`.

        An episode still running made its last allowed call, so it is
        truncated first and scored as the episode it produced. A
        non-finite reward raises ValueError.
        """
        if self.status == EpisodeStatus.RUNNING:
            self.stop(EpisodeStatus.TRUNCATED, "episode turn limit reached")
        self.reward = finite_reward(verifier(self.episode(policy_step, binding_id)))

    def episode(self, policy_step: int, binding_id: str) -> Episode:
        """Freeze this slot's progress into an `Episode` record."""
        return Episode(self.identity, policy_step, self.sampling, self.initial, tuple(self.transitions),
                       self.status, self.detail, self.reward, _binding_id=binding_id)


def _counted(draw: Draw, loop_passes: int | None) -> Draw:
    """`draw`, recovered from a cohort's journal, at the count of passes the cohort was verified to draw at
    (`loop_passes`) where it states none: a journal written before draws stated their count holds them at
    none (row 17699's review); a cohort at every pass keeps them so."""
    if loop_passes is None or draw.loop_passes is not None:
        return draw
    return replace(draw, loop_passes=loop_passes)


def _halted(slot: EpisodeProgress) -> None:
    """Abort the cohort at an explicit error or cancellation, instead of sampling another turn."""
    if slot.status in (EpisodeStatus.ERROR, EpisodeStatus.CANCELLED):
        raise _StatusStop(slot.detail)


def ending(sampling: Sampling) -> Sampling:
    """`sampling`, the policy a tool episode's turns draw under, refused where it names no EOS id and no stop
    string: nothing would tell a turn that ended from one cut at its token limit."""
    if not sampling.stops and not sampling.stop:
        raise ValueError("tool episodes need an EOS id or a stop string to tell a turn that ended "
                         "from one cut at its token limit")
    return sampling


def step_action(environment: Environment, action: Draw) -> Observation:
    """Step the environment with an action that ended its turn, on EOS or a
    stop string; one that hit its token limit truncates instead."""
    if action.terminated:
        return environment.step(action)
    return Observation((), EpisodeStatus.TRUNCATED, "model turn reached its token limit")


@dataclass(frozen=True)
class EpisodeCollector:
    """Collects tool episodes in lock step under the trainer's own snapshot (`sessions.Collector`).

    Its tasks are integer task ids (`scheduler.task_ids`). The `environment`
    factory resolves each task and is responsible for its tools, timeouts
    and isolation. Completed and truncated episodes need a finite reward
    from `verifier`. An error or a cancellation aborts the whole cohort
    before a `Trainer` update, and `record` receives the partial episodes
    before the exception propagates. `sampling` must set an EOS id or a stop
    string.

    A call whose context extends the previous call's context and actions
    merges into that call's chain (`sessions.pack`), and chains share rows
    of `max_prompt_tokens + max_new_tokens` ids, so set the objective's
    `seq_len` one below that. A collection packs into one row per possible
    call, so it always fits and its shapes stay fixed. An episode's return
    is the verifier's reward plus the step rewards its observations carry
    (`Observation.reward`). Each episode becomes a `Session` (`session_of`).
    Host records and numeric rows record the trainer's committed update
    count. Raw and behavior likelihoods come from the actual draws.

    `policy.bind` fixes the snapshot's variables for the whole collection,
    and the policy must generate from them, not from a mutable serving
    default. The `Trainer` cannot update or donate the tree until the
    collection returns. An `EpisodeJournal` (`journal`) saves each turn
    durably for environments that provide `get_state` and `set_state`. The
    environment itself must make pending external effects idempotent; the
    optimizer still recovers only from `Trainer` checkpoints.
    """

    policy: EpisodeInference
    environment: EnvironmentFactory
    verifier: Verifier
    max_prompt_tokens: int
    max_new_tokens: int
    max_turns: int
    sampling: Sampling
    record: EpisodeRecorder | None = None
    journal: EpisodeJournal | None = None
    cache: PagedKV | None = None
    """The paged cache the cohort's turns are served over (`dew.inference.serving_caches.PagedKV`, as
    `Server.from_task` takes it: one name for a served cache): its
    `TextGeneration` policy, bound to the snapshot, is served by a `dew.inference.serving.Server` in
    process, whose prefix cache keeps each row's history, so a turn whose context continues its row's
    last reads that history's full pages from the cache and prefills only the rest (the history's tokens
    past its last full page among them, and, over a recurrent mixer, those past the last page its state is
    held at), a group's shared prompt once, and a row whose context does not continue its last prefills it
    whole, saying so (a warning naming the row); its pages, states and copy of the weights are released
    when the cohort's collection returns (`Server.release`). One server serves the collector's cohorts,
    each later one's snapshot reloaded into it (`Server.reload`), what it planned and compiled kept (a
    server made a cohort was most of a served cohort's host time: row 14230). None draws each turn from
    the policy whole, as a cache of whole rows would: a server's dense rows keep no history to read back.
    A served turn draws what the policy's draws: every row's tokens and likelihoods, the key folded by its
    global row."""
    repeatable: bool = True
    """Whether a served cohort is stepped as a new server would step its turns (`Server.from_task`), so its
    likelihoods, which training weighs the episodes by, do not hang on what the server compiled or served
    before; False waits on no compile, and lets `cache` name a `prefix_store`, whose pages earlier runs
    left."""
    served: _CohortServer = field(default_factory=lambda: _CohortServer(), init=False, repr=False,
                                  compare=False)
    """The server `cache`'s cohorts share (`_ServedTurns.over`)."""

    def __post_init__(self) -> None:
        for name in ("max_prompt_tokens", "max_new_tokens", "max_turns"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        ending(self._effective(self.policy))
        if self.repeatable and self.cache is not None:
            self.cache.check_repeatable()
        if self.journal is not None:
            # A journal records each episode's policy (`records.record_json`): a component it cannot
            # record is refused here, by name, not at its first turn's commit.
            to_record(self.sampling, Sampling)

    @property
    def width(self) -> int:
        """A packed row's ids: the longest context and the most one turn draws."""
        return self.max_prompt_tokens + self.max_new_tokens

    def rows(self, tasks: int, samples: int) -> int:
        """One row per possible call of every episode, so a collection always fits."""
        return tasks * samples * self.max_turns

    def _persist(self, slot: EpisodeProgress, run: JournalRun | None, policy_step: int, binding: str) -> None:
        """Commit one slot's turn and environment snapshot, when a journal is open."""
        if run is not None:
            environment = slot.environment
            if not isinstance(environment, RecoverableEnvironment):
                raise TypeError("EpisodeJournal requires get_state/set_state on the environment")
            snapshot = slot.invoke(environment.get_state)
            if not isinstance(snapshot, bytes):
                raise TypeError("environment get_state must return bytes")
            slot.invoke(run.save, slot.episode(policy_step, binding), slot.pending, snapshot)

    def _open(self, slots: list[EpisodeProgress], stack: ExitStack, run: JournalRun | None,
              policy_step: int, binding: str, loop_passes: int | None) -> None:
        """Enter every slot's environment and put it at its starting observation.

        A journalled slot with a saved turn restores that snapshot instead
        of resetting, so a resumed cohort never repeats a completed call; its
        draws at the count of passes the cohort was verified to draw at
        (`loop_passes`) where they state none (`_counted`).
        """
        for slot in slots:
            slot.environment = slot.invoke(
                lambda slot=slot: stack.enter_context(self.environment(slot.identity))
            )
            saved = None if run is None else slot.invoke(run.load, slot.identity)
            if saved is None:
                observation = slot.invoke(slot.environment.reset)
                slot.invoke(slot.begin, observation)
                slot.invoke(_halted, slot)
                self._persist(slot, run, policy_step, binding)
            else:
                if not isinstance(slot.environment, RecoverableEnvironment):
                    raise TypeError("EpisodeJournal requires get_state/set_state on the environment")
                slot.invoke(slot.environment.set_state, saved.snapshot)
                episode = saved.episode
                slot.initial = episode.initial
                slot.transitions = [replace(transition, action=_counted(transition.action, loop_passes))
                                    for transition in episode.transitions]
                slot.pending = None if saved.pending is None else _counted(saved.pending, loop_passes)
                slot.reward = episode.reward
                slot.observation = (
                    episode.transitions[-1].observation if episode.transitions else episode.initial
                )
                slot.status, slot.detail = episode.status, episode.detail

    def _inputs(self, slots: list[EpisodeProgress], turn: int, pad: int) -> ModelInputs:
        """Pack this turn's contexts into one right-aligned cohort of rows, padded by `pad`, the id of the
        policy the cohort draws under (`_effective`).

        A slot that is finished, or whose context does not fit, still
        occupies its row: the shapes have to match across ranks, and its
        draw is discarded rather than skipped.
        """
        contexts = []
        for slot in slots:
            context = None
            if len(slot.transitions) == turn and slot.pending is None:
                context = slot.next_context(max_prompt_tokens=self.max_prompt_tokens)
            # A finished slot keeps its row, one padding id, so global row indices and collective
            # shapes stay stable. Its draw is discarded, never executed or trained.
            contexts.append([pad] if context is None or not len(context) else context)
        tokens, fields = pad_token_rows(contexts, pad_id=pad, width=self.max_prompt_tokens)
        return ModelInputs(jnp.asarray(tokens), {name: jnp.asarray(value) for name, value in fields.items()})

    def _advance(self, slots: list[EpisodeProgress], generation: Generation, policy_step: int,
                 binding_id: str, turn: int, run: JournalRun | None, sampling: Sampling,
                 loop_passes: int | None) -> None:
        """Record this turn's draws, each at the count of a looped policy's passes it was drawn at
        (`loop_passes`, None for every pass), then step each slot's environment with them.

        A model turn that stopped on its token limit instead of EOS or a stop
        string truncates the episode rather than calling the environment.
        """
        if not isinstance(generation, Generation):
            raise TypeError("tool episodes require an autoregressive Generation")
        rows = generation.host()
        if rows.tokens.shape[0] != len(slots):
            raise TypeError("tool episodes require one autoregressive Generation row per slot")
        # Record every actual draw before invoking any tool. A tool failure
        # must not erase the other requests already sampled in this cohort.
        for row, slot in enumerate(slots):
            if (
                slot.status == EpisodeStatus.RUNNING
                and len(slot.transitions) == turn
                and slot.pending is None
            ):
                observation = slot.observation
                assert observation is not None
                slot.pending = slot.invoke(self._action, rows, row, observation.context, policy_step,
                                           sampling, loop_passes)
                self._persist(slot, run, policy_step, binding_id)
        for slot in slots:
            action = slot.pending
            if action is None or len(slot.transitions) != turn:
                continue
            environment = slot.environment
            assert environment is not None
            observation = slot.invoke(step_action, environment, action)
            slot.invoke(slot.commit, action, observation)
            slot.invoke(_halted, slot)
            self._persist(slot, run, policy_step, binding_id)

    def _verify(
        self, slots: list[EpisodeProgress], policy_step: int, binding_id: str, run: JournalRun | None
    ) -> None:
        """Score every unscored slot with the verifier and persist the reward.

        A slot still running when the turn budget ran out is truncated
        first, so it is scored as the episode it actually produced.
        """
        for slot in slots:
            if slot.reward is None:
                slot.invoke(slot.score, self.verifier, policy_step, binding_id)
                self._persist(slot, run, policy_step, binding_id)

    def _failed(self, slots: list[EpisodeProgress], error: BaseException,
                policy_step: int, binding_id: str) -> None:
        """Abort the whole cohort and raise for the slot that failed first.

        One slot carries the error and the rest are cancelled, so a
        partial group never reaches an update. Every started slot is
        recorded before the exception propagates.
        """
        started = [slot for slot in slots if slot.environment is not None or slot.error is not None]
        if not started:
            raise error
        primary = next((slot for slot in started if slot.error is not None), started[0])
        cancelled = isinstance(error, (AsyncCancelledError, CancelledError, KeyboardInterrupt, PeerCancelled,
                                       PeerFailure))
        explicit = isinstance(error, _StatusStop)
        if explicit:
            cancelled = primary.status == EpisodeStatus.CANCELLED
        for slot in started:
            slot.abort(EpisodeStatus.ERROR if slot is primary and not cancelled else EpisodeStatus.CANCELLED,
                       str(error) if explicit else f"{type(error).__name__}: {error}")
        records = tuple(slot.episode(policy_step, binding_id) for slot in started)
        def record() -> None:
            if self.record is not None:
                for episode in records:
                    self.record(episode)
        agreed("episode abort recording", record)
        episode = records[started.index(primary)]
        failure = EpisodeCancelled(episode) if cancelled else EpisodeFailure(episode)
        if explicit:
            raise failure from None
        raise failure from error

    def _action(
        self,
        generation: Generation[np.ndarray],
        row: int,
        context: tuple[int, ...],
        policy_step: int,
        sampling: Sampling,
        loop_passes: int | None,
    ) -> Draw:
        """Read one cohort row as a `Draw`, validating its provenance first, against `sampling`, the policy
        the cohort drew under (`_effective`), at the count of passes it was drawn at (`loop_passes`; row
        17699: every action stated every pass).

        The environment acts on this record, so the row has to carry back
        the exact context that was requested.
        """
        tokens = np.asarray(generation.tokens)[row]
        lengths, ended = np.asarray(generation.lengths), np.asarray(generation.terminated)
        raw, behavior = (
            np.asarray(generation.raw_log_probs)[row],
            np.asarray(generation.behavior_log_probs)[row],
        )
        width = self.max_prompt_tokens
        expected = np.full(width, sampling.pad, np.int32)
        expected[-len(context):] = context
        if (tokens.shape != (width + self.max_new_tokens,)
                or not np.issubdtype(tokens.dtype, np.integer)
                or not np.array_equal(tokens[:width], expected)):
            raise ValueError("inference must retain the exact requested context in integer tokens")
        if (lengths.ndim != 1 or not np.issubdtype(lengths.dtype, np.integer)
                or not 0 < lengths[row] <= self.max_new_tokens):
            raise ValueError("inference must return a valid sampled action length")
        if raw.shape != (self.max_new_tokens,) or behavior.shape != raw.shape:
            raise ValueError("inference must record raw and behavior likelihoods for every output slot")
        if ended.shape != lengths.shape or ended.dtype != np.bool_:
            raise ValueError("inference must record a boolean EOS termination flag")
        return Draw.generated(context, generation, row, policy_step, loop_passes).checked(sampling)

    def _effective(self, policy: EpisodeInference) -> Sampling:
        """The policy the cohort draws under and its draws are checked against: the collector's sampling over
        a bound text task's own (`Sampling.with_defaults_of`: its ids, stopping and strategy the task's where
        the collector's leaves them at their defaults), the collector's alone over any other policy; the one
        its cohort's fingerprint states, so a resume under another (other stop strings, a task's inherited
        criteria) is no cohort the journal holds (the API02 review)."""
        from dew.inference.tasks import TextGeneration

        return (self.sampling.with_defaults_of(policy.sampling) if isinstance(policy, TextGeneration)
                else self.sampling)

    def _slots(self, tasks: np.ndarray, samples: int, snapshot: Snapshot, rank: int,
               sampling: Sampling) -> list[EpisodeProgress]:
        """Build one session per task and sample, each with its own identity, under `sampling`, the policy
        the cohort draws under (`_effective`), which its episodes record and its journal persists.

        The identity is drawn from the cohort key and the sample's global
        index, so a rank's slots are reproducible from checkpointed work.
        """
        slots = []
        for index, task in enumerate(tasks):
            for group in range(samples):
                sample = (rank * tasks.size + index) * samples + group
                draw = jax.random.fold_in(snapshot.key, sample)
                slots.append(EpisodeProgress(EpisodeId(int(task), snapshot.step, int(sample),
                    tuple(int(value) for value in np.asarray(jax.random.key_data(draw))), snapshot.branch),
                    sampling))
        return slots

    def _bound_journal(self, journal_stack: ExitStack, snapshot: Snapshot, tasks: np.ndarray,
                       signature, processes: int, rank: int, binding: str) -> tuple[JournalRun, str]:
        """Open this cohort's journal and agree on the binding it records under.

        A journal that already holds this cohort's turns keeps its own
        binding, so the resumed run stays the collection the stored actions
        were drawn from.
        """
        journal = self.journal
        assert journal is not None

        def open_journal():
            from .journal import policy_digest

            clock = (snapshot.step, tuple(np.asarray(jax.random.key_data(snapshot.key)).tolist()))
            # A cooldown branch's cohorts are its own, apart from the run's at the same step and key.
            cohort = repr(clock if snapshot.branch is None else (snapshot.branch, *clock))
            fingerprint = repr((signature.tobytes().hex(), tasks.tolist(), processes, rank,
                                policy_digest(snapshot.variables)))
            return journal_stack.enter_context(journal.open(cohort, fingerprint, binding))

        run = agreed("episode journal open", open_journal)
        bound = broadcast_from_process_zero(run.binding)
        agreed("episode journal binding", lambda: run.align(bound))
        return run, bound

    def _turns(self, slots: list[EpisodeProgress], policy: EpisodeInference, key: jax.Array,
               run: JournalRun | None, policy_step: int, binding_id: str, sampling: Sampling,
               counted_by: Mapping[str, int]) -> None:
        """Run the cohort turn by turn until every rank's slots are finished, each generation at a looped
        model's count of passes where one is set (`counted_by`, `rollouts.counted`'s keywords).

        A turn packs the contexts, agrees on whether any slot is still
        running, generates for the whole cohort and steps the environments.
        Every environment entered here is released before returning, and
        the slots are verified once the loop ends.
        """
        with ExitStack() as stack:
            agreed("episode reset", lambda: self._open(slots, stack, run, policy_step, binding_id,
                                                      counted_by.get("loop_passes")))
            for turn in range(self.max_turns):
                inputs = agreed("episode context preparation",
                                lambda turn=turn: self._inputs(slots, turn, sampling.pad))
                active = any(slot.status == EpisodeStatus.RUNNING for slot in slots)
                if not agree_process_phase(None, phase="episode availability", available=active):
                    break
                generation = agreed("episode generation", lambda inputs=inputs, turn=turn: policy(
                    inputs, self.max_new_tokens,
                    key=jax.random.fold_in(key, turn), sampling=sampling, **counted_by))
                agreed("episode tool step", lambda generation=generation, turn=turn: self._advance(
                    slots, generation, policy_step, binding_id, turn, run, sampling,
                    counted_by.get("loop_passes")))
            agreed("episode verification", lambda: self._verify(slots, policy_step, binding_id, run))

    def collect(self, snapshot: Snapshot, tasks: Sequence[Task], samples: int) -> list[list[Session]]:
        """`samples` episodes of each task under `snapshot` (`episodes`), as sessions by task
        (`session_of`)."""
        sessions = [session_of(episode, group="") for episode in self.episodes(snapshot, tasks, samples)]
        return [sessions[index * samples:(index + 1) * samples] for index in range(len(tasks))]

    def episodes(self, snapshot: Snapshot, tasks: Sequence[Task], samples: int) -> tuple[Episode, ...]:
        """Collect `samples` episodes of each task under `snapshot`, task by task.

        The cohorts have fixed shapes, and every process agrees on each host
        phase before each generation. `record`, when set, receives every
        episode. Replicated readers of one data share are refused before any
        environment is opened.
        """
        def prepare():
            mesh = mesh_of(snapshot.variables)
            if mesh is not None and DataPartition.of(mesh).readers > 1:
                raise ValueError("native episodes do not support replicated data-share readers")
            if not all(task.id.removeprefix("-").isdigit() for task in tasks):
                raise ValueError("an episode collection's tasks are integer task ids (`task_ids`)")
            ids = np.asarray([int(task.id) for task in tasks], np.int64)
            # The policy the step's loss reads, at the updates the run committed (`Objective.progress`).
            policy = self.policy.bind(snapshot.variables, Progress(jnp.asarray(snapshot.updates, jnp.int32)))
            sampling = ending(self._effective(policy))
            if self.journal is not None:
                # The journal records the policy the cohort draws under (`records.record_json`), the
                # task's inherited controls among it: one it cannot record is refused before it opens.
                to_record(sampling, Sampling)
            key_words = tuple(np.asarray(jax.random.key_data(snapshot.key)).tolist())
            # The policy the cohort draws under (`_effective`), by its components' identity, which every
            # process states alike (`policy_identity`), never its text, which a function's address enters,
            # with its pad id and its stop strings, which no component holds: stated where processes agree on
            # it or a journal keeps it, whose statement asks each function's code of a file, where a cohort of
            # one process keeps it in memory alone and a notebook's function, which has none, draws (the
            # models review).
            stated = jax.process_count() > 1 or self.journal is not None
            # The count of a looped model's passes the cohort draws at and the head each draw records, where
            # either is set, among what names it, so a journal keeps a cohort of another count or head apart
            # (`Snapshot.loop_passes`, `Sampling.head`); a cohort setting neither names itself as a Dew
            # before them named it, so a journal one wrote recovers (row 17568).
            controls = tuple((name, value) for name, value in (("loop_passes", snapshot.loop_passes),
                                                               ("head", sampling.head)) if value)
            signature = (ids.size, samples, self.max_turns, self.max_prompt_tokens, self.max_new_tokens,
                         policy_identity(sampling) if stated else None, sampling.pad, sampling.stop,
                         snapshot.step, snapshot.updates, key_words, self.journal is not None,
                         *((controls,) if controls else ()))
            return ids, policy, sampling, repr(signature)
        try:
            ids, policy, sampling, described = agreed("episode preparation", prepare)
            described = agreed_same("episode cohort (task counts, budgets, sampling and clocks)",
                                    lambda: described)
            if self.cache is not None:
                policy = _ServedTurns.over(policy, self, sampling, rows=ids.size * samples)
            # A count asked of the policy that draws alone where one is set (the cohort's, agreed above),
            # refused on every process before any environment opens where one's takes none
            # (`rollouts.counted`, row 17569); a default cohort asks none and agrees nothing more.
            counted_by = {} if snapshot.loop_passes is None else agreed(
                "episode count admission", lambda: counted(policy, snapshot.loop_passes, "an episode policy"))
        except BaseException:
            # Every process meets a failed or differing preparation or server: none holds a server for a
            # later cohort, which every process then makes alike.
            self.served.dropped()
            raise
        signature = np.frombuffer(hashlib.sha256(described.encode()).digest(), np.uint8)
        processes, rank = jax.process_count(), jax.process_index()
        binding_id = broadcast_from_process_zero(uuid4().hex if rank == 0 else None)
        policy_step = snapshot.updates
        slots = self._slots(ids, samples, snapshot, rank, sampling)
        error = None
        try:
            with ExitStack() as journal_stack:
                run = None
                if self.journal is not None:
                    run, binding_id = self._bound_journal(
                        journal_stack, snapshot, ids, signature, processes, rank, binding_id)
                self._turns(slots, policy, snapshot.key, run, policy_step, binding_id, sampling, counted_by)
        except BaseException as failure:
            error = failure
        try:
            agree_process_phase(error, phase="episode resource release")
        except BaseException as failure:
            # A cohort any process failed: its server, taken for it, held for no later one on any.
            self._failed(slots, failure, policy_step, binding_id)
        else:
            if isinstance(policy, _ServedTurns):
                policy.released()
        records = tuple(slot.episode(policy_step, binding_id) for slot in slots)

        def record() -> None:
            if self.record is not None:
                for episode in records:
                    self.record(episode)
        agreed("episode recording", record)
        return records


def session_of(episode: Episode, *, group: str) -> Session:
    """Return `episode` as an engine-style `Session` in the advantage group `group`.

    Each transition's draw becomes one call (`Call.of`), its reward the step
    reward the observation after it carries and its transcript the messages
    the observations before it carried since the last compacted one, each
    earlier call's parsed request before its observation's (none where
    they carried none), its response its own parsed request. An
    error the environment reports becomes `INFRA_ERROR`, because the
    verifier's reward, not the status, says how well the agent did.
    """
    status = {
        EpisodeStatus.COMPLETED: Status.COMPLETED,
        EpisodeStatus.TRUNCATED: Status.TRUNCATED,
        EpisodeStatus.ERROR: Status.INFRA_ERROR,
        EpisodeStatus.CANCELLED: Status.CANCELLED,
    }[episode.status]
    said = list(() if episode.initial is None else episode.initial.messages)
    calls = []
    for turn in episode.transitions:
        request = turn.observation.request
        calls.append(Call.of(turn.action, reward=turn.observation.reward,
                             transcript=Transcript(tuple(said), request)
                             if said or request is not None else None))
        # A compacted context replaces the history, the transcript restarting from its messages; another
        # extends it with the call's request and what the environment answered.
        if turn.observation.compacted:
            said = list(turn.observation.messages)
        else:
            said = [*said, *([] if request is None else [request]), *turn.observation.messages]
    identity = episode.identity
    return Session(str(identity.task), group, identity.sample, identity.attempt, tuple(calls), status,
                   episode.reward, detail=episode.detail)


class _CohortServer:
    """The released server an episode collector's served cohorts share (`EpisodeCollector.cache`): made for
    the first, each later cohort's snapshot reloaded into it, and released between them, held here only
    while no cohort holds it, so a cohort serves on a server of its own; made again for a cohort it was not
    made for (`made_for`: its slots, capacity and cache, its sampling, the trace states and XLA options it
    serves under, and the snapshot's tree, each leaf's shape, dtype and placement), and held by no process
    once a cohort fails on any, which may leave a request in it. The record is taken and published under a
    lock: a host thread's cohort never takes a server another's comparison was made against."""

    def __init__(self) -> None:
        self._held: tuple[tuple, Server] | None = None
        self._lock = threading.Lock()

    @property
    def server(self) -> Server | None:
        """The server held for a later cohort, released, or None."""
        with self._lock:
            return None if self._held is None else self._held[1]

    def taken(self, made_for: tuple | None) -> Server | None:
        """The server held for a cohort `made_for` alike, no longer held while that cohort runs; None where
        none is, or the cohort's snapshot is served apart (`made_for` None)."""
        with self._lock:
            if made_for is None or self._held is None or self._held[0] != made_for:
                return None
            server, self._held = self._held[1], None
            return server

    def held(self, made_for: tuple, server: Server) -> None:
        """Hold `server`, released (`Server.release`), for a later cohort `made_for` alike."""
        with self._lock:
            self._held = (made_for, server)

    def dropped(self) -> None:
        """Hold no server: a cohort failed on some process, which every process then makes alike."""
        with self._lock:
            self._held = None


class _ServedTurns:
    """A cohort's turns served in process (`EpisodeCollector.cache`): its bound `TextGeneration` as a
    `dew.inference.serving.Server` over the paged cache, each turn a call of every row, row `i` folding the
    turn's key by its global row as the policy's own call folds it: where its context continues the history
    its last turn left, the server reads that history's full pages and its state where it ends at a page's
    end, which it named as the turn finished (`PagedRows.finished`), and prefills the rest; a row whose
    context does not continue it is prefilled whole, the reset logged as a warning naming the row."""

    def __init__(self, server: Server, sampling: Sampling, first: int, shared: _CohortServer,
                 made_for: tuple | None) -> None:
        self.server, self.sampling, self.first = server, sampling, first
        self.shared, self.made_for = shared, made_for
        self.histories: dict[int, np.ndarray] = {}
        self.turns = ExitStack()
        """The cohort's turns as one batch of its server's, whose later ones read the earlier ones' pages."""
        self.turns.enter_context(server.batch())

    @classmethod
    def over(cls, policy: EpisodeInference, collector: EpisodeCollector, sampling: Sampling, *,
             rows: int) -> _ServedTurns:
        """`policy`, a bound `TextGeneration`, served for a cohort of `rows` rows of this process under
        `sampling`, the policy the cohort draws under (`EpisodeCollector._effective`): a slot a row, each
        holding the cohort's whole allowed context and draw, its pool's pages the cache's. Every process
        checks the policy and takes the server it holds for the cohort, or none, in one agreed round
        (`_taken`): a process refusing the policy stops every process there, where one refusing alone left
        the others waiting at the agreement; where some hold a server and others none, every process is
        refused and none holds one after (`episodes`)."""
        from dew.inference.serving import Server

        capacity = collector.max_prompt_tokens + collector.max_new_tokens
        taken: list[tuple[TextGeneration, int, tuple | None, Server | None]] = []

        def take() -> bool:
            taken.append(cls._taken(policy, collector, sampling, rows, capacity))
            return taken[0][3] is not None

        agreed_same("episode cohort server", take)
        [(task, slots, made_for, held)] = taken
        if held is not None:
            # The cohort's snapshot into the server the last cohort released (`Server.release`), borrowed: the
            # cohort runs whole before its trainer's next update and releases the server after, so the
            # trainer's tree is served where it lies, checked as any reload's, where laid out as the server
            # holds it (a one-stage trainer's runs stacked by stage); a tree a layer at a time has its runs
            # stacked into the server's banks (`Server.reload`), its other leaves borrowed.
            agreed("episode cohort server reload",
                   lambda: held.reload(task.served, task.progress, borrowed=True))
            server = held
        else:
            server = agreed("episode cohort server", lambda: Server.from_task(
                task, slots=slots, capacity=capacity, cache=collector.cache,
                repeatable=collector.repeatable))
        # A pool's rows fold by their global row, this process's from its rank's first on.
        first = jax.process_index() * rows if server.pooled else 0
        return cls(server, sampling, first, collector.served, made_for)

    @staticmethod
    def _taken(policy: EpisodeInference, collector: EpisodeCollector, sampling: Sampling, rows: int,
               capacity: int) -> tuple[TextGeneration, int, tuple | None, Server | None]:
        """`policy` checked and under `sampling` (the task the cohort serves), its slots, what a server made
        for it over `capacity` tokens a slot is made for, and the server `collector` holds made so
        (`_CohortServer.taken`), no longer held."""
        from dataclasses import replace

        from dew import _cache
        from dew.inference.serving import row_groups
        from dew.inference.tasks import TextGeneration
        from dew.nn.kernels.options import compiler_options
        from dew.nn.projections import holds_packed

        if not isinstance(policy, TextGeneration):
            raise TypeError(f"a served cohort serves a TextGeneration policy, not a {type(policy).__name__}")
        if policy.n != 1:
            # `_advance`'s rule, which the cohort's server would otherwise meet only after drawing n rows a
            # slot.
            raise TypeError(f"tool episodes require one autoregressive Generation row per slot; this policy "
                            f"draws {policy.n} continuations a prompt (TextGeneration.n)")
        # The task under the cohort's policy, the collector's over the task's (`_effective`).
        task = replace(policy, sampling=sampling)
        # A slot a row of every process the weights' mesh spans (one pool's), as many as its row groups
        # divide.
        mesh = task.mesh
        processes = 1 if mesh is None else len({device.process_index for device in mesh.devices.flat})
        groups = row_groups(mesh)
        slots = -(-rows * processes // groups) * groups
        # What a server made for the snapshot is made for: its slots, its capacity and cache, the task it
        # serves but for its weights, every field `Server.from_task` builds from (the model with its static
        # settings, the processor, the sampling, the lengths; `reload` takes weights alone, so a policy whose
        # `bind` hands its snapshot to another model over a tree of the same shapes was served by the model
        # before it), the trace states its programs are traced and its host leaves
        # placed under (`_cache.trace_states`: the kernel choices, the PRNG its rows' keys are drawn by, the
        # default device among them) and the XLA options they compile with (`options.compiler_options`), and
        # the snapshot's tree as a server takes it (`TextGeneration.served`: a load's device copy where its
        # saved weights are held apart), each leaf's shape, dtype and placement, which choose its mesh, rows
        # and storage, and whether it is a tree split for training, which a server serves where it lies
        # (`borrowed`); a snapshot holding a projection group packed (a loaded task's) is served by a server
        # of its own, which `reload`, taking a tree as it is stored, does not take.
        leaves, structure = jax.tree.flatten(task.served)
        # The settings `Server.from_task` builds from, the model and processor by themselves (`_cache.Same`):
        # neither states an equality of its own to compare by (a processor's lookup arrays among its fields),
        # and a policy's `bind` keeps them; a subclass's fields of its own the server reads none of. The run's
        # numerics and kernel pins the server's steps trace under (`InItsForm`, `Programs.context`) are the
        # task's own, set on its server as it is made and never by `reload`, so a policy bound to other ones
        # over the same model and tree is served by a server of its own: its
        # numerics, and its pins as they hold where a server is made (`InItsForm.pinned`, a caller's own
        # choices over them), among the trace states. Of the progress it draws at, the kind alone, the run's
        # end or a run's progress, which a server serves as it was built (`Server.reload`); the updates a
        # reload hands it.
        served = (_cache.Same(task.model), _cache.Same(task.processor), sampling, task.max_new_tokens,
                  task.max_length, task.n, task.prefix, task.precision, task.borrowed,
                  task.progress.updates is None)
        with task.pinned():
            states = _cache.trace_states()
        made_for = (None if holds_packed(task.model, task.served) else
                    (slots, capacity, collector.cache, served, states, compiler_options(),
                     structure,
                     tuple((np.shape(leaf), jnp.result_type(leaf), getattr(leaf, "sharding", None))
                           for leaf in leaves)))
        return task, slots, made_for, collector.served.taken(made_for)

    def released(self) -> None:
        """The cohort's collection returned on every process, its requests drained: the server's cache,
        states and weights released (`Server.release`, which every process the server spans takes together)
        and held for the next cohort to reload, where it can be shared."""
        self.turns.close()
        if self.made_for is not None:
            self.server.release()
            self.shared.held(self.made_for, self.server)

    def bind(self, variables: Variables, /, progress: Progress | None = None) -> EpisodeInference:
        raise TypeError("a served cohort is bound to its snapshot when it is made; bind the policy instead")

    def __call__(self, inputs: ModelInputs | Sequence[Sequence[int]], max_new_tokens: int, /,
                 *, key: jax.Array, sampling: Sampling, loop_passes: int | None = None) -> Generation:
        if sampling != self.sampling:
            raise ValueError("a served cohort draws under the policy its server was made with, the "
                             "collector's over its task's")
        held = inputs if isinstance(inputs, ModelInputs) else ModelInputs.from_value(inputs)
        tokens = np.asarray(held.tokens)
        validity = token_validity(held.token_fields)
        valid = np.ones(tokens.shape, bool) if validity is None else np.asarray(validity) != 0
        contexts = [tokens[row][valid[row]] for row in range(tokens.shape[0])]
        for row, context in enumerate(contexts):
            history = self.histories.get(row)
            continues = (history is not None and 0 < len(history) < len(context)
                         and np.array_equal(context[:len(history)], history))
            # A finished slot's stand-in, one padding id (`EpisodeCollector._inputs`), continues nothing.
            standing = len(context) == 1 and int(context[0]) == sampling.pad
            if history is not None and not continues and not standing:
                _log.warning("served episode row %d's context does not continue its last turn's history; "
                             "it is prefilled whole", row)
        drawn = self.server(held, max_new_tokens, key=key, first=self.first, loop_passes=loop_passes)
        out = np.full((len(drawn), max_new_tokens), sampling.pad, np.int32)
        behavior = np.zeros((len(drawn), max_new_tokens), np.float32)
        raw = np.zeros((len(drawn), max_new_tokens), np.result_type(
            np.float32, *(generation.raw_log_probs.dtype for generation in drawn)))
        lengths = np.zeros(len(drawn), np.int32)
        ended = np.zeros(len(drawn), bool)
        # Each drawn slot's head where the policy asks for one (`Sampling.head`), -1 and -inf past a row's
        # draws, as the server's rows hold theirs.
        heads = {} if not sampling.head else {
            "head_ids": np.full((len(drawn), max_new_tokens, sampling.head), -1, np.int32),
            "head_log_probs": np.full((len(drawn), max_new_tokens, sampling.head), -np.inf, np.float32)}
        for row, generation in enumerate(drawn):
            count = int(np.asarray(generation.lengths)[0])
            response = np.asarray(generation.tokens)[0, -np.asarray(generation.raw_log_probs).shape[1]:]
            out[row, :count] = response[:count]
            behavior[row, :count] = np.asarray(generation.behavior_log_probs)[0, :count]
            raw[row, :count] = np.asarray(generation.raw_log_probs)[0, :count]
            for name, held_heads in heads.items():
                held_heads[row, :count] = np.asarray(getattr(generation, name))[0, :count]
            lengths[row], ended[row] = count, bool(np.asarray(generation.terminated)[0])
            # The history the server named: the prompt and every draw its cache holds, all but the last.
            if not (len(contexts[row]) == 1 and int(contexts[row][0]) == sampling.pad):
                self.histories[row] = np.concatenate([contexts[row], response[:max(count - 1, 0)]])
        return Generation(*(jnp.asarray(value) for value in (
            np.concatenate([tokens.astype(np.int32), out], axis=1), lengths, ended, behavior, raw)),
            rows=len(drawn), **{name: jnp.asarray(value) for name, value in heads.items()})
