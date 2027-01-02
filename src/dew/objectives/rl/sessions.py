"""Engine-sourced sessions and the strict prefix-merge packer.

A `Call` is one model call of a session, its `Draw` (`dew.inference.rollouts`)
as any recording gateway can supply it: the prompt ids the engine read, the
ids it sampled, their behavior log-probabilities, the finish reason and the
policy version served when the request was submitted. A `Session` is one harness session: its calls in
submission order, with the verifier's verdict. A `SessionSource` turns tasks
into sessions; Harbor runners, Polar clients and the in-process episode
collector all sit behind it.

`pack` turns sessions into one fixed-shape training batch. It merges call
k + 1 into the row of call k only when call k + 1's prompt ids start with
every id of that row so far: call 1's prompt, then each sampled id and each
interstitial id (tool output, template glue) since. Any other history starts
a new chain; nothing is re-tokenized and no lenient rule is tried, because a
prompt-only prefix check splices sampled ids into a context the model did
not see (research memo section 6). Chains are then packed first-fit into
`[rows, width]` with per-chain segment ids and positions, the layout
`LMObjective.token_scores` reads for packed documents.

Only sampled ids of trained sessions carry loss mass. `COMPLETED` and
`AGENT_ERROR` sessions (the agent broke; the verifier's reward says how
badly) always train on their reward. `INFRA_ERROR` and `CANCELLED` sessions
never do: they take no rows and enter no baseline, and the scheduler retries
them. A `TRUNCATED` session follows the `truncation` policy:

- `mask` (the default) drops it like an infrastructure failure. A context,
  turn or wall-clock limit says little about the task, so agentic runs mask
  them (DeepSWE's compact filtering, SkyRL-Agent, memo section 1.3).
- `score` trains it on its verifier reward, as a completed session. Fits
  single-turn RLVR where a budget-hit completion can still hold a gradable
  answer, and keeps short-budget runs from training on nothing.
- `zero` trains it on reward 0 whatever the verifier said, a penalty on
  running long (SkyRL's `zero_reward_on_non_stop`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, SupportsFloat, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from dew import _cache
from dew._records import JSON, finite, json_value, record as section, text
from dew.batch import Variables
from dew.data.forked_rows import ForkedRows, token_keys, windows_needed
from dew.inference.rollouts import Draw, Routing, routing_rows
from dew.layout import Coordinates, Forks, coordinates
from dew.nn.inputs import aligned_local_chunks, local_rows
from dew.nn.protocols import RoutingEntries
from dew.objectives.base import joined_moments
from dew.rl import group_advantage, rloo_advantage

if TYPE_CHECKING:
    from dew.objectives.base import Objective

IDS_KEY = "input_ids"
RESPONSE_MASK_KEY = "response_mask"
"""1 on every sampled id of a session that trains, the tokens that carry loss mass."""
OLD_LOG_PROBS_KEY = "old_log_probs"
"""The proximal policy's log-probabilities, recorded or rescored before the update.

GRPO's PPO ratio compares the current raw policy with this one. When a batch
has none, the behavior log-probabilities stand in.
"""
BEHAVIOR_LOG_PROBS_KEY = "behavior_log_probs"
"""Actual sampling log-probabilities, including temperature/top-k and greedy selection."""
ADVANTAGES_KEY = "advantages"
TOKEN_REWARDS_KEY = "token_rewards"
"""On a sampled id, the reward that lands on it: each call's step reward on its last sampled id, and
the session's trained reward (`pack`'s `truncation`) on its last call's; 0 elsewhere. verl's
token_level_rewards, which a critic's GAE reads."""
SEGMENT_IDS_KEY = "text_segment_ids"
"""Which document of its row each token belongs to, from 1; 0 is padding: a chain's, or with shared prompts
(`pack`'s `share`) a prompt its group's chains share and each chain's rest continuing it
(`FORK_PARENTS_KEY`)."""
POSITIONS_KEY = "text_positions"
"""Each token's position inside its chain, from 0."""
FORK_PARENTS_KEY = "fork_parents"
"""`[rows, documents]`: the document each of a row's documents continues, 0 for none (`dew.layout.Forks`), its
`documents` the most a row holds; present wherever `pack` shares its chains' prompts (`share`), whether or
not its rows share one, so every share of a rollout packs one schema, its documents the pool's agreed most
(`agreed_records`)."""
VERSIONS_KEY = "versions"
"""On a sampled id, the policy version its call reports (`Draw.version`); -1 elsewhere."""
SESSION_INDEX_KEY = "session_index"
"""Which of `pack`'s sessions each chain token comes from; -1 on padding."""
CALL_INDEX_KEY = "call_index"
"""On a sampled id, which call of its session sampled it; -1 elsewhere."""
SESSION_WEIGHTS_KEY = "session_weights"
"""On a trainable id, one over its session's trainable-id count; 0 elsewhere.
Summed over a batch it counts sessions, so `sum(weights * terms)` over
`sum(weights)` is the mean over sessions of each session's token mean."""
ROUTED_EXPERTS_KEY = "routed_experts"
"""`[rows, width, layers, top_k]` expert ids the engine routed each id to, for replay. Where the calls'
records are keyed by site (`Routing`), one such array a routed site under `routed_experts/<its path>`
(`routing_of`)."""
ROUTED_KEY = "routed"
"""Where `routed_experts` holds a record; elsewhere the trainer's router chooses."""
SUPPORT_KEY = "support_ids"
"""`[rows, capacity]`: each row's kept ids of its filtered sampled ids, back to
back, padded with -1."""
SUPPORT_COLUMNS_KEY = "support_columns"
"""`[rows, capacity]`: for each `support_ids` entry, the column of the sampled
id whose support it belongs to; -1 on padding. A sampled id with no entry was
drawn from the whole vocabulary."""
DISTILLED_SUPPORT_KEY = "oprd_ids"
"""`[rows, width, K]`: the student's top-K ids at each id's prediction, which on-policy reverse distillation
moves the policy within (`GRPOObjective.oprd_lambda`), aligned with `input_ids` as the policy's
log-probabilities are (`onto_ids`); -1 on padding."""
TEACHER_LOG_PROBS_KEY = "oprd_teacher_log_probs"
"""`[rows, width, K]`: the teacher's log-probabilities of each `oprd_ids` entry, renormalized on them where
they are read."""
HEAD_IDS_KEY = "head_ids"
"""`[rows, width, K]`: at each sampled id's column, the likeliest ids of the distribution that drew it
(`Draw.head_ids`), which score centering reads (`GRPOObjective.score_centering`); -1 past them, at every
other column and in a pack none of whose calls recorded a head of its `K`."""
HEAD_LOG_PROBS_KEY = "head_log_probs"
"""`[rows, width, K]`: each `head_ids` entry's log-probability under the distribution that drew its column's
id (`Draw.head_log_probs`); -inf where `head_ids` is -1."""

Layout = Mapping[str, tuple[tuple[int, ...], np.dtype]]
"""A batch's routing records laid out by their batch keys (`_layout`): each one's `[layers, top_k]`
and dtype."""

TRUNCATIONS = ("mask", "score", "zero")
"""What a `TRUNCATED` session trains on; see the module docstring."""
ESTIMATORS = ("group", "mean", "rloo", "global")
"""Advantage families: `group` centres on the group mean and divides by its
deviation (GRPO), `mean` only centres (Dr.GRPO), `rloo` subtracts the mean
of the other members, and `global` centres on the group mean and then
whitens across every compared member of the batch (REINFORCE++ with a
baseline, arXiv:2501.03262 equations 6-7)."""
GLOBAL_EPSILON = 1e-8
"""The `global` estimator's deviation floor (REINFORCE++'s epsilon)."""


@dataclass(frozen=True)
class Moments:
    """The count, mean and summed squared deviation (`m2`) of the `global` estimator's group-centred
    advantages over one data share's compared members (`centred_moments`); `pooled` joins every share's
    into the batch's mean and deviation."""

    count: int
    mean: float
    m2: float


def pooled(shares: Sequence[Moments]) -> tuple[float, float]:
    """The mean and (population) deviation of the members of every share together, joined pairwise in
    float64 (`dew.objectives.base.joined_moments`), so no share's sum of squares cancels against its mean."""
    count, mean, m2 = 0.0, 0.0, 0.0
    for share in shares:
        if share.count:
            count, mean, delta, weight = joined_moments(count, mean, share.count, share.mean)
            m2 += share.m2 + weight * delta ** 2
    return mean, float(np.sqrt(m2 / count)) if count else 0.0
CREDITS = ("session", "turn")
"""What an advantage is computed over: `session`, one per session from its
return, every call alike; `turn`, one per call from the return still ahead of
it, compared with the group's members' at the same turn."""



def finite_reward(value: SupportsFloat) -> float:
    """A verifier's or reward's score as a float: anything `float` takes (a bool's 1.0 and 0.0, a
    NumPy or JAX scalar), refused unless finite (`records.finite`)."""
    return finite(float(value), "a reward")


def local_task_ids(batch: Mapping[str, ArrayLike]) -> np.ndarray:
    """This process's `task_id` rows of `batch`, refused unless a nonempty vector of integers: the
    rollout's task boundary, which the scheduler and native episode collection both read."""
    ids = local_rows(batch["task_id"])
    if ids.ndim != 1 or not ids.size or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("task_id must be a nonempty vector of integer task identities")
    return ids

class Status(Enum):
    """How a session ended, which decides whether it trains.

    `COMPLETED` and `AGENT_ERROR` sessions always train on their reward; an
    agent error means the agent broke, and the verifier's reward says how
    badly. `INFRA_ERROR` and `CANCELLED` sessions never train, and the
    scheduler retries them. A `TRUNCATED` session follows `pack`'s
    `truncation` policy.
    """

    COMPLETED = "completed"
    TRUNCATED = "truncated"
    AGENT_ERROR = "agent_error"
    INFRA_ERROR = "infra_error"
    CANCELLED = "cancelled"

    @property
    def trainable(self) -> bool:
        """Whether a session with this status is scored and always carries loss mass.

        It is False for `TRUNCATED`, because whether a truncated session
        trains depends on `pack`'s `truncation` policy.
        """
        return self in (Status.COMPLETED, Status.AGENT_ERROR)


@dataclass(frozen=True)
class Transcript:
    """One call's conversation in the structure the harness spoke it, as JSON.

    `messages` are the chat messages the call was asked with, those the
    harness sent or those the environment's observations carried so far, and
    `response` is the message the engine answered with, tool calls included,
    or None where the source holds no structured answer (its sampled ids
    are the answer). The call's ids stay its training record: nothing is
    tokenized from a transcript, and it is kept for reading a session, not
    for scoring it.
    """

    messages: tuple[Mapping[str, JSON], ...]
    response: Mapping[str, JSON] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "messages", json_objects(self.messages, "a transcript's messages"))
        if self.response is not None:
            object.__setattr__(self, "response", json_objects((self.response,), "a transcript's response")[0])


def json_object(value: JSON | Mapping[str, object], name: str) -> Mapping[str, JSON]:
    """`value`, a JSON object in any `Mapping`, as a plain JSON tree (`json_value`), which journals copy
    and write as it is; ValueError for anything else."""
    held = json_value(section(value, name), name)
    if not isinstance(held, dict):
        raise ValueError(f"{name} is a JSON object")
    return held


def json_objects(values: object, name: str) -> tuple[Mapping[str, JSON], ...]:
    """`values`, a tuple of JSON objects (`json_object`); ValueError for anything else."""
    if not isinstance(values, tuple):
        raise ValueError(f"{name} are a tuple of JSON objects")
    return tuple(json_object(value, name) for value in values)


@dataclass(frozen=True)
class Call(Draw):
    """One model call of a session: its `Draw` as the engine served it, with what the environment
    paid for it and the conversation it was asked in.

    `reward` is what the environment paid for this call, a step reward, or
    None. `transcript` is the call's conversation in the structure the
    harness spoke it (`Transcript`), where the source has one.
    """

    reward: float | None = None
    transcript: Transcript | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.reward is not None:
            object.__setattr__(self, "reward", finite(self.reward, "a call's reward"))

    @classmethod
    def of(cls, draw: Draw, *, reward: float | None = None, transcript: Transcript | None = None) -> Call:
        """`draw` as a session's call, paid `reward` and asked in `transcript`."""
        return cls(**{name.name: getattr(draw, name.name) for name in fields(Draw)}, reward=reward,
                   transcript=transcript)


@dataclass(frozen=True)
class Task:
    """One unit of work a session source runs, with its id and a source-specific payload in `data`."""

    id: str
    data: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class Session:
    """One harness session, with its calls in submission order and how it ended.

    `(task, group)` names the advantage group, and `sample` and `attempt`
    tell its members and their retries apart. `reward` is the verifier's
    score, required when the status is trainable (`Status.trainable`).
    `components` holds the verifier's sub-scores for logging, and `detail`
    says where the verdict or the failure came from. `source` names the
    dataset or rule its task came from, a prompt's `data_source`
    (`PromptRecord`), which `session_metrics` reports each one's rewards
    and statuses under; empty where the task names none.
    """

    task: str
    group: str
    sample: int
    attempt: int
    calls: tuple[Call, ...]
    status: Status
    reward: float | None
    components: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    detail: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.status, Status):
            raise TypeError("session status must be a Status")
        if not isinstance(self.calls, tuple) or not all(isinstance(call, Call) for call in self.calls):
            raise TypeError("session calls must be a tuple of Call records")
        if self.reward is not None:
            object.__setattr__(self, "reward", finite(self.reward, "a session reward"))
        if self.status.trainable and self.reward is None:
            raise ValueError(f"a {self.status.name} session is scored, so it needs a reward")
        for name in ("sample", "attempt"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"session {name} must be a nonnegative integer")
        for name in ("task", "group", "detail", "source"):
            text(getattr(self, name), f"session {name}")
        for name, value in self.components.items():
            finite(value, f"session component {text(name, 'a session component name')}")


@dataclass(frozen=True)
class Snapshot:
    """The trainer's state at one rollout call, as an acquisition reads it: the `variables` the
    step trains, its attempted `step` and committed `updates`, the call's `key`, the `branch` it
    is drawn on, a cooldown branch's name (`RolloutScheduler.branch`) or None for the run's own, which
    keeps what a collector records of a branch's calls apart from the run's at the same step and key
    (an `EpisodeJournal`'s cohorts), and the `objective` the step trains, its phase's (a looped model's
    pass count, `dew.training.phase_passes`), whose policy a collector draws from: None for a snapshot
    no step took, whose collector draws from no policy (a scripted one's). `loop_passes` is the count of a
    looped model's passes the call's batch draws at, the run's sampled one (`RolloutScheduler.draws_passes`);
    None for every pass."""

    variables: Variables
    step: int
    updates: int
    key: jax.Array
    branch: str | None = None
    objective: Objective[Any, Any] | None = None
    loop_passes: int | None = None


class Collector(Protocol):
    """Draws a call's sessions from the trainer's own variables (`RolloutScheduler.collected`).

    `collect` draws `samples` sessions of each task from `snapshot.variables`
    in one program every process of their mesh enters in the same order, and
    returns them by task; every call it records was drawn under
    `snapshot.updates`, with the raw likelihoods of exactly those variables,
    the proximal policy. A failure that is not the drawn sessions' own (a
    broken environment) raises on every process, and an infrastructure
    failure of a session's reward or environment is that session's
    INFRA_ERROR. On a data share's later reader it enters the draw but
    neither scores nor returns it, an empty list: the share trains on its
    first reader's sessions (`first_reader_batch`). `width` is the packed
    row's ids and `rows(tasks, samples)` the rows a call of that many
    sessions packs into.
    """

    @property
    def width(self) -> int: ...

    def rows(self, tasks: int, samples: int) -> int: ...

    def collect(self, snapshot: Snapshot, tasks: Sequence[Task],
                samples: int) -> Sequence[Sequence[Session]]: ...


@runtime_checkable
class DatedSessions(Protocol):
    """What a session source that can say how old an unfinished session is has beside `SessionSource`'s
    methods: `oldest_version`, the version of the oldest policy the session has drawn by, None while its
    first call waits for the engine, which draws it by the version served then."""

    def oldest_version(self, future: Future[Session]) -> int | None: ...


class SessionSource(Protocol):
    """Anything that turns tasks into sessions.

    `submit` starts `samples` sessions of one task under the served policy
    `version` and returns one future per session. A source that makes its
    sessions' draws makes session k's under `fold_in(key, k)` and no other
    seed, so the trainer's checkpointed key is the one authority over what
    a run samples; an external harness's draws (Harbor) are its own. A
    source given `loop_passes` draws every call of its sessions at that count
    of a looped model's passes (`RolloutServer.submit`'s), which a run that
    samples its count hands it (`RolloutScheduler.draws_passes`).
    `cancel` stops the sessions whose results are no longer wanted. A source
    may also say which policy an unfinished session draws by
    (`DatedSessions`); a session of one that does not counts from the version
    it was submitted under.
    """

    def submit(self, task: Task, samples: int, *, version: int, key: jax.Array,
               loop_passes: int | None = None) -> Sequence[Future[Session]]: ...

    def cancel(self, futures: Sequence[Future[Session]]) -> None: ...


@dataclass
class _Chain:
    """One append-only token chain of a session, as it is being built."""

    session: int
    tokens: list[int] = field(default_factory=list)
    behavior: list[float] = field(default_factory=list)
    versions: list[int] = field(default_factory=list)
    calls: list[int] = field(default_factory=list)
    """Per token, the call that sampled it, or -1 for a prompt or interstitial id."""
    members: list[tuple[int, int, int]] = field(default_factory=list)
    """Each call this chain holds: its index, where its sampled ids start in
    the chain and how many it sampled, which may be none."""
    routing: Routing | None = None
    """The latest recorded call's `routed_experts`. Once a call is appended
    the chain is exactly that call's ids, so its record row p is chain
    token p, and it covers every row an earlier call's record did."""
    supports: list[tuple[int, ...] | None] = field(default_factory=list)
    """Per token, the ids its sampler kept, or None."""
    heads: list[tuple[tuple[int, ...], tuple[float, ...]] | None] = field(default_factory=list)
    """Per token, the likeliest ids of the distribution that drew it and their log-probabilities, or None."""

    def continues(self, call: Call) -> bool:
        """Whether the token prefix and its recorded routing agree with `call`."""
        return (merges(self.tokens, call)
                and (self.routing is None or call.routed_experts is None
                     or _extends(self.routing, call.routed_experts)))

    def extend(self, call: Call, index: int, start: int) -> None:
        """Append `call`'s prompt from `start`, then its sampled ids."""
        tail = len(call.prompt) - start
        self.tokens.extend(call.prompt[start:])
        self.behavior.extend([0.0] * tail)
        self.versions.extend([-1] * tail)
        self.calls.extend([-1] * tail)
        self.tokens.extend(call.tokens)
        self.behavior.extend(call.behavior_log_probs)
        self.versions.extend([call.version] * len(call.tokens))
        self.calls.extend([index] * len(call.tokens))
        self.members.append((index, len(self.tokens) - len(call.tokens), len(call.tokens)))
        self.supports.extend([None] * tail)
        self.supports.extend(call.support if call.support is not None else [None] * len(call.tokens))
        self.heads.extend([None] * tail)
        self.heads.extend(zip(call.head_ids, call.head_log_probs, strict=True)
                          if call.head_ids is not None and call.head_log_probs is not None
                          else [None] * len(call.tokens))
        if call.routed_experts is not None:
            self.routing = call.routed_experts


def _extends(held: np.ndarray | Mapping[str, np.ndarray],
             record: np.ndarray | Mapping[str, np.ndarray]) -> bool:
    """Whether `record` routes every id `held` covers as `held` does, site by site where they are keyed."""
    if isinstance(held, Mapping) or isinstance(record, Mapping):
        return (isinstance(held, Mapping) and isinstance(record, Mapping) and held.keys() == record.keys()
                and all(_extends(held[site], record[site]) for site in held))
    return np.array_equal(held, record[:len(held)])


def merges(chain: Sequence[int], call: Call) -> bool:
    """Whether `call` continues `chain` under the strict rule.

    The call's prompt must start with every id of the chain, sampled ids
    included. A prompt that only starts with the previous prompt is refused.
    """
    size = len(chain)
    return len(call.prompt) >= size and tuple(call.prompt[:size]) == tuple(chain)


def chains(session: Session, index: int, width: int) -> list[_Chain]:
    """Split one session's calls into strict append-only chains no wider than `width`.

    Each chain records `index`, the session's number among those `pack`
    reads. A call that does not continue the current chain starts a new
    chain from its own full prompt. A single call wider than `width` is
    refused: dropping it would hide a session the scheduler admitted. A
    merged chain is never wider than its last call, whose prompt holds the
    whole chain, so fitting each call fits the chain.
    """
    built: list[_Chain] = []
    for number, call in enumerate(session.calls):
        size = len(call.prompt) + len(call.tokens)
        if size > width:
            raise ValueError(
                f"session {session.task}/{session.group}/{session.sample} call {number} holds "
                f"{size} ids, wider than the {width}-id row")
        current = built[-1] if built else None
        if current is not None and current.continues(call):
            current.extend(call, number, len(current.tokens))
        else:
            chain = _Chain(index)
            chain.extend(call, number, 0)
            built.append(chain)
    return built


def check_truncation(truncation: str) -> None:
    """Refuse a truncation policy `pack` does not apply."""
    if truncation not in TRUNCATIONS:
        raise ValueError(f"truncation must be one of {TRUNCATIONS}, got {truncation!r}")


def _trains(status: Status, truncation: str) -> bool:
    """Whether a session that ended with `status` trains under `truncation`: a trainable status
    always, a truncated one unless its truncation policy masks it."""
    return status.trainable or (status is Status.TRUNCATED and truncation != "mask")


def trained_reward(session: Session, truncation: str) -> float | None:
    """The reward `session` trains on under `truncation`, or None when it carries no loss."""
    if session.status.trainable:
        return session.reward
    if not _trains(session.status, truncation):
        return None
    if truncation == "zero":
        return 0.0
    if session.reward is None:
        raise ValueError(f"truncation='score' trains session {session.task}/{session.group}/{session.sample} "
                         "on its reward, and it has none")
    return session.reward


def check_estimator(estimator: str) -> None:
    """Refuse an advantage family `advantages` does not compute."""
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}, got {estimator!r}")


def check_credit(credit: str) -> None:
    """Refuse a credit `advantages` does not assign."""
    if credit not in CREDITS:
        raise ValueError(f"credit must be one of {CREDITS}, got {credit!r}")


def overlong_penalty(length: int, overlong: tuple[int, int]) -> float:
    """DAPO's soft overlong punishment (arXiv:2503.14476, equation 13) of a response `length` tokens
    long under `overlong`, its budget `L_max` and the cache `L_cache` before it: none up to
    `L_max - L_cache`, falling linearly to -1 at `L_max`, and -1 past it."""
    budget, cache = overlong
    if length <= budget - cache:
        return 0.0
    return (budget - cache - length) / cache if length <= budget else -1.0


def _comparisons(sessions: Sequence[Session], truncation: str, credit: str,
                 overlong: tuple[int, int] | None, shaping: Mapping[int, Sequence[float]] | None
                 ) -> tuple[dict[int, list[float]], dict[tuple[str, str, int], list[tuple[int, int]]]]:
    """The trained sessions' returns from each call on, by session, and who is compared with whom:
    each comparison's `(session, turn)` members, compared on `returns[session][turn]`."""
    check_truncation(truncation)
    check_credit(credit)
    # DAPO's soft overlong punishment joins the reward of a response's sampled tokens (`overlong`).
    shaped = {index: reward + (0.0 if overlong is None else
                               overlong_penalty(sum(len(call.tokens) for call in session.calls), overlong))
              for index, session in enumerate(sessions)
              if (reward := trained_reward(session, truncation)) is not None}
    ahead = {index: _returns_ahead(sessions[index], reward, None if shaping is None else shaping.get(index))
             for index, reward in shaped.items()}
    compared: dict[tuple[str, str, int], list[tuple[int, int]]] = {}
    for index in ahead:
        session = sessions[index]
        # A session without calls has no turn to compare, and its return stands only for itself.
        turns = range(len(session.calls)) if credit == "turn" else (0,)
        for turn in turns:
            compared.setdefault((session.task, session.group, turn), []).append((index, turn))
    return ahead, compared


def varies(sessions: Sequence[Session], *, truncation: str = "mask", credit: str = "session",
           overlong: tuple[int, int] | None = None, min_spread: float = 0.0) -> bool:
    """Whether some comparison among `sessions` holds two trained members whose returns differ by more than
    `min_spread`, the returns `advantages` compares: a group of which none does gives every member a zero
    advantage (DAPO's dynamic sampling, `RolloutScheduler.varied`), as one whose returns differ by a float
    reward's rounding alone (a sum of components in another order) does, which normalizing by its spread
    would inflate to whole advantages."""
    ahead, compared = _comparisons(sessions, truncation, credit, overlong, None)
    # Compare the same fp32 returns the estimator consumes (_compared).
    # Absolute thresholds alone discard genuine variation at small reward scales.
    returns = ([np.float32(ahead[index][turn]) for index, turn in members] for members in compared.values())
    return any(float(max(values)) - float(min(values)) > min_spread for values in returns if values)


def _compared(sessions: Sequence[Session], estimator: str, truncation: str, credit: str,
              overlong: tuple[int, int] | None, shaping: Mapping[int, Sequence[float]] | None
              ) -> tuple[set[int], dict[tuple[int, int], float], list[tuple[int, int]]]:
    """The trained sessions, each `(session, turn)` member's value by `estimator` within its
    comparison (`global`'s group-centred, before the batch whitens it), and the members compared with
    at least one other, whose values the estimator wrote."""
    check_estimator(estimator)
    ahead, compared = _comparisons(sessions, truncation, credit, overlong, shaping)
    values = {key: 0.0 for members in compared.values() for key in members}
    by_size: dict[int, list[list[tuple[int, int]]]] = {}
    for members in compared.values():
        if len(members) >= 2:
            by_size.setdefault(len(members), []).append(members)
    for size, groups in by_size.items():
        order = [member for members in groups for member in members]
        rewards = jnp.asarray([ahead[index][turn] for index, turn in order], jnp.float32)
        if estimator == "rloo":
            computed = rloo_advantage(rewards, size)
        else:
            computed = group_advantage(rewards, size, normalise_by_std=estimator == "group")
        values.update(zip(order, np.asarray(jax.device_get(computed), np.float32).tolist(), strict=True))
    members = [member for groups in by_size.values() for group in groups for member in group]
    return set(ahead), values, members


class SampledCalls:
    """The sampled positions in a fixed pack and the calls that own them."""

    def __init__(self, packed: Mapping[str, np.ndarray]):
        self.packed = packed
        self.sampled = np.asarray(packed[RESPONSE_MASK_KEY]) > 0
        self.owners = (np.asarray(packed[SESSION_INDEX_KEY])[self.sampled],
                       np.asarray(packed[CALL_INDEX_KEY])[self.sampled])

    def sampled_ratios(self, reference: np.ndarray) -> np.ndarray:
        """Proximal/reference log-ratio at sampled positions in float64, computed once per batch (19005)."""
        old = np.asarray(self.packed[OLD_LOG_PROBS_KEY])[self.sampled].astype(np.float64)
        return old - np.asarray(reference)[self.sampled].astype(np.float64)

    def penalties(self, sessions: Sequence[Session], ratios: np.ndarray, weight: float):
        """Sum the proximal/reference log-ratio per call in float64 (RLOO, eq. 3)."""
        calls = max((len(session.calls) for session in sessions), default=0)
        summed = np.zeros((len(sessions), calls), np.float64)
        np.add.at(summed, self.owners, ratios)
        return {i: (-weight * summed[i, :len(session.calls)]).tolist() for i, session in enumerate(sessions)}

    def placed(self, values: Sequence[np.ndarray]) -> np.ndarray:
        """Write the new advantages to exactly those positions, leaving other entries alone."""
        table = np.zeros((len(values), max(map(len, values), default=0)), np.float32)
        for index, value in enumerate(values):
            table[index, :len(value)] = value
        column = np.array(self.packed[ADVANTAGES_KEY], np.float32, copy=True)
        column[self.sampled] = table[self.owners]
        return column


def centred_moments(sessions: Sequence[Session], *, truncation: str = "mask", credit: str = "session",
                    overlong: tuple[int, int] | None = None,
                    shaping: Mapping[int, Sequence[float]] | None = None) -> Moments:
    """The `global` estimator's group-centred advantages' `Moments` over `sessions`' compared members,
    one data share's part of the batch that whitens them (`pooled`)."""
    _, values, members = _compared(sessions, "global", truncation, credit, overlong, shaping)
    centred = np.asarray([values[key] for key in members], np.float64)
    if not len(centred):
        return Moments(0, 0.0, 0.0)
    return Moments(len(centred), float(centred.mean()), float(np.sum(np.square(centred - centred.mean()))))


def advantages(sessions: Sequence[Session], estimator: str = "group", *,
               truncation: str = "mask", credit: str = "session",
               overlong: tuple[int, int] | None = None, shaping: Mapping[int, Sequence[float]] | None = None,
               whitening: tuple[float, float] | None = None) -> list[np.ndarray]:
    """Each session's advantage at each of its calls, from the returns of its `(task, group)`.

    A session's return is the reward it trains on plus every reward its
    calls earned (`Call.reward`) and `shaping` adds to them (each call's, by
    session: a reference penalty in the reward, `GRPOObjective.reward_kl`);
    from a call on, it is that reward plus the rewards of that call and the
    ones after it. With `credit="session"` the
    estimator compares sessions' returns and every call of a session takes
    its session's advantage; with `credit="turn"` it compares the members'
    returns from their call `t` on, for each turn `t`, and each call takes
    its own. The baseline reads the trained members only, each at its
    trained return. A masked member has no score to compare against, and a
    comparison of fewer than two members has no baseline, so every member
    there gets zero.

    `global` whitens the group-centred values with the batch's mean and
    deviation (`whitening`): where a batch is packed over several data
    shares, every share's pooled (`centred_moments`, `pooled`), and by
    default these sessions' own.
    """
    trained, values, members = _compared(sessions, estimator, truncation, credit, overlong, shaping)
    if estimator == "global" and members:
        # REINFORCE++'s equation 7: the group-centred values less the batch's mean, over its deviation
        # with the paper's epsilon.
        mean, deviation = whitening or pooled([centred_moments(sessions, truncation=truncation,
                                                               credit=credit, overlong=overlong,
                                                               shaping=shaping)])
        centred = np.asarray([values[key] for key in members], np.float64)
        whitened = (centred - mean) / (deviation + GLOBAL_EPSILON)
        values.update(zip(members, whitened.astype(np.float32).tolist(), strict=True))
    per_call = []
    for index, session in enumerate(sessions):
        calls = len(session.calls)
        if index not in trained:
            per_call.append(np.zeros(calls, np.float32))
        elif credit == "turn":
            per_call.append(np.asarray([values[(index, turn)] for turn in range(calls)], np.float32))
        else:
            per_call.append(np.full(calls, values[(index, 0)], np.float32))
    return per_call


def _returns_ahead(session: Session, reward: float, shaping: Sequence[float] | None = None) -> list[float]:
    """From each call on, the session's trained `reward` plus the rewards of that call and every
    call after it, each call's `shaping` with its own; a session without calls returns `reward`
    alone, at turn 0."""
    remaining, returns = reward, []
    added = [0.0] * len(session.calls) if shaping is None else list(shaping)
    for call, extra in zip(reversed(session.calls), reversed(added), strict=True):
        remaining += (0.0 if call.reward is None else call.reward) + extra
        returns.append(remaining)
    return returns[::-1] or [reward]


def _owners(chain: _Chain) -> np.ndarray:
    """Per chain id, the call it belongs to: its sampled ids, and the prompt ids before them that
    no earlier call of the chain holds."""
    owners = np.empty(len(chain.tokens), np.int64)
    start = 0
    for call, first, count in chain.members:
        owners[start:first + count] = call
        start = first + count
    owners[start:] = chain.members[-1][0]
    return owners


def _built(sessions: Sequence[Session], width: int, truncation: str) -> list[_Chain]:
    """The chains of every session that trains under `truncation`, in session order."""
    return [
        chain
        for index, session in enumerate(sessions)
        if trained_reward(session, truncation) is not None
        for chain in chains(session, index, width)
    ]


def _chain_rows(built: Sequence[_Chain], layout: Layout | None
                ) -> tuple[list[list[int]], dict[str, list[np.ndarray]]]:
    """Each chain's ids, and the per-token fields a shared prompt agrees on (`ForkedRows.pack`'s `fields`):
    its sampled ids' chain, so no two chains share a sampled id, and its routing records laid out by the
    batch's `layout` (`_routed`), where any call of the batch recorded one, so a prompt shares only where
    its chains' engines routed it alike: a chain that recorded none holds zeros, not routed."""
    # A sampled id is its chain's own: two chains of one session may sample alike after one prompt.
    sampled = [np.where(np.asarray(chain.calls) >= 0, number, -1).astype(np.int64)
               for number, chain in enumerate(built)]
    carried: dict[str, list[np.ndarray]] = {"sampled": sampled}
    if layout is not None:
        for name in layout:
            carried[name] = []
        carried[ROUTED_KEY] = []
        for chain in built:
            length = len(chain.tokens)
            covered = 0 if chain.routing is None else routing_rows(chain.routing)
            held = {} if chain.routing is None else dict(_routing_keys(chain.routing))
            for name, (dims, dtype) in layout.items():
                laid = np.zeros((length, *dims), dtype)
                if name in held:
                    laid[:covered] = held[name]
                carried[name].append(laid)
            carried[ROUTED_KEY].append(np.arange(length) < covered)
    return [list(chain.tokens) for chain in built], carried


def _routed(built: Sequence[_Chain]) -> Layout | None:
    """The routing layout of `built`'s recorded calls (`_layout`), None where no call recorded one."""
    records = [chain.routing for chain in built if chain.routing is not None]
    return _layout(records) if records else None


class Planned:
    """Sessions' chains as `pack` lays them, read once (`planned`): each chain's length, and where their
    prompts are shared the chains themselves, whose token keys (`forked_rows.token_keys`), which a shared
    prefix compares, depend on the routing layout of the whole batch they are packed in (`_chain_rows`):
    held for each layout they were planned under, so a scheduler admitting group after group builds a
    group's keys once, and once more if a later group's records first lay routing out (`planned_rows`)."""

    def __init__(self, built: Sequence[_Chain], first: int, share: bool):
        self.lengths = tuple(len(chain.tokens) for chain in built)
        self.layout = _routed(built) if share else None
        # Held for their keys alone, which a plan whose prompts are not shared never reads.
        self._built = tuple(built) if share else ()
        self._first, self.shared = first, share and bool(built)
        self._keys: dict[tuple | None, tuple[list[bytes], ...]] = {}

    def keys(self, layout: Layout | None) -> tuple[list[bytes], ...]:
        """Each chain's token keys in a batch whose routing is laid out by `layout`, its sampled ids numbered
        from the plan's `first`."""
        held = None if layout is None else tuple(
            (name, dims, np.dtype(dtype).str) for name, (dims, dtype) in sorted(layout.items()))
        if held not in self._keys:
            rows, carried = _chain_rows(self._built, layout)
            carried["sampled"] = [np.where(chain >= 0, chain + self._first, chain)
                                  for chain in carried["sampled"]]
            self._keys[held] = tuple(
                token_keys(np.asarray(row, np.int64), np.arange(len(row)),
                           [carried[name][number] for name in carried])
                for number, row in enumerate(rows))
        return self._keys[held]


def planned(sessions: Sequence[Session], width: int, *, truncation: str, share: bool = False,
            first: int = 0) -> Planned:
    """`sessions`' chains under `truncation`, read for `planned_rows`: their chains held for their keys only
    where `share`, each chain's sampled ids its own as `pack` holds them (`_chain_rows`), numbered from
    `first`, so no chain of another plan read with it shares one."""
    return Planned(_built(sessions, width, truncation), first, share)


def planned_rows(plans: Sequence[Planned], width: int) -> int:
    """How many `width`-id rows `pack` fills with the chains of `plans` together, their groups' prompts
    shared where they were read to be (`planned`), each group's keys under the routing layout of them all, as
    `pack` lays them."""
    lengths = [length for plan in plans for length in plan.lengths]
    if not lengths:
        return 0
    shared = [plan for plan in plans if plan.shared]
    if not shared:
        return windows_needed(lengths, width, keys=None)
    layouts = [plan.layout for plan in shared if plan.layout is not None]
    layout = _merged(layouts) if layouts else None
    return windows_needed(lengths, width, keys=[key for plan in shared for key in plan.keys(layout)])


def per_entry_routing(session: Session, decoder: RoutingEntries, passes: int | None, *,
                      capacity: RoutingEntries | None = None) -> Session:
    """`session` with each call's routing record (`Draw.routed_experts`, each site's where it is keyed) an
    entry each time a layer of the policy runs, `physical` the stack layer each runs
    (`dew.nn.protocols.RoutingEntries`): a record of one entry a stack layer (an engine's that replays a
    layer's choice on every pass, a run's an earlier Dew recorded so and a journal restores) takes each
    entry's layer's (`looping.per_entry`), as the policy replays it. A cohort mixing such records with
    fresh ones then chains, plans, packs and agrees on one layout (`_merged`, `agreed_records`), which
    records of two forms disagree on (row 19904)."""
    from dew.nn.backbones.looping import per_entry

    if not any(call.routed_experts is not None for call in session.calls):
        return session
    physical = decoder.routing_entries()
    if physical is None:
        return session
    served = physical if passes is None else decoder.routing_entries(passes)
    if served is None or len(served) > len(physical):
        raise ValueError(f"the policy cannot replay a draw of {passes} passes")
    layers = max(physical) + 1
    engine = decoder if capacity is None else capacity

    def read(record: np.ndarray) -> np.ndarray:
        # The engine may have allocated more passes than this call ran.
        # Each repeated block, including an exit coda, has its own slots
        # for all those passes. Select by (layer, occurrence), not prefix.
        width = record.shape[-2]
        if width == layers:
            return per_entry(np.asarray(record), physical)
        slots = served
        if width != len(served):
            # The slots of one pass (the stack's, a prelude's laps) and each later pass's (row 21947).
            one, two = engine.routing_entries(1), engine.routing_entries(2)
            added = 0 if one is None or two is None else len(two) - len(one)
            if one is None or not added or width < len(served) or (width - len(one)) % added:
                raise ValueError(f"the routing record's {width} slots do not hold the served visits")
            slots = engine.routing_entries(1 + (width - len(one)) // added)
            if slots is None or len(slots) != width:
                raise ValueError(f"the routing record's {width} slots disagree with the loop schedule")
        if slots == served == physical:
            return record
        visits: dict[int, list[int]] = {}
        for index, layer in enumerate(slots):
            visits.setdefault(layer, []).append(index)
        by_layer: dict[int, list[int]] = {}
        for layer in served:
            selected = by_layer.setdefault(layer, [])
            selected.append(visits[layer][len(selected)])
        for selected in by_layer.values():
            selected.reverse()
        places = [by_layer[layer].pop() if by_layer[layer] else layer for layer in physical]
        return record[..., places, :]

    def entered(call: Call) -> Call:
        record = call.routed_experts
        if record is None:
            return call
        held = ({site: read(value) for site, value in record.items()} if isinstance(record, Mapping)
                else read(record))
        return replace(call, routed_experts=held)

    return replace(session, calls=tuple(entered(call) for call in session.calls))


def packed_rows(sessions: Sequence[Session], width: int, *, truncation: str, share: bool = False) -> int:
    """How many `width`-id rows `pack` fills with `sessions`' chains under `truncation`, their group's
    prompts shared where `share` (`pack`)."""
    return planned_rows([planned(sessions, width, truncation=truncation, share=share)], width)


def pack(sessions: Sequence[Session], width: int, *, rows: int | None = None,
         estimator: str = "group", truncation: str = "mask", credit: str = "session",
         support_capacity: int | None = None, overlong: tuple[int, int] | None = None,
         shaping: Mapping[int, Sequence[float]] | None = None,
         whitening: tuple[float, float] | None = None, share: bool = False,
         centered: bool = False, estimate: bool = True) -> dict[str, np.ndarray]:
    """Strictly merge each trained session's calls, then pack the chains into `[rows, width]`.

    A call joins the chain of the call before it only when its prompt ids
    start with every id of that chain so far, sampled ids included;
    otherwise it starts a new chain. Nothing is re-tokenized, and a single
    call wider than `width` raises `ValueError`.

    Every array but the engine records below is `[rows, width]` and aligned
    with `input_ids`, so entry t describes id t. `text_segment_ids` numbers
    the chains of a row from 1, with 0 on padding, and `text_positions`
    counts each chain's positions from 0. `response_mask` is 1 on sampled
    ids alone, and `behavior_log_probs`, `versions` and `call_index` are set
    on those ids. `advantages` holds, on each sampled id, its call's
    advantage, which `estimator` computes within its `(task, group)` over
    `credit` (`advantages`, which reads `overlong`, `shaping` and
    `whitening`), and `token_rewards` the rewards that land on
    each sampled id (`TOKEN_REWARDS_KEY`).
    `session_weights` is one over the session's number of sampled ids on
    each of them and 0 elsewhere. It sums to the number of sessions, so
    `sum(weights * terms) / sum(weights)` is the mean over sessions of each
    session's token mean. Chains are placed first-fit in decreasing length,
    a stable order. `rows` pads the batch to a fixed count and raises
    `ValueError` when the chains need more (`packed_rows` counts them).

    `share` lays the prompt a group's chains begin with once (`ForkedRows`):
    each chain's rest is a document continuing it (`FORK_PARENTS_KEY`), at
    the positions its chain gives it, so the policy scores every sampled id
    as its chain alone does, and the chains' columns stand on the ids they
    sampled as ever. A shared prompt id carries the columns of the first
    chain laid over it, none of which a loss reads there, its response mask
    0; it is shared only where its chains' routing records agree.

    `truncation` decides what a `TRUNCATED` session trains on: `mask` (default) drops it, `score` trains
    it on its verifier reward, and `zero` trains it on reward 0. `COMPLETED` and `AGENT_ERROR` always train;
    `INFRA_ERROR` and `CANCELLED` never do.

    Calls that recorded `routed_experts` add `[rows, width, layers, top_k]` (one per routed site when keyed
    by site, `ROUTED_EXPERTS_KEY`) and `routed` where a call's record covers the id. Recorded `support` adds
    `support_ids` and `support_columns` padded with -1 to `support_capacity` (required when any call
    recorded a support so shapes stay fixed). With `centered=True` (`GRPOObjective.score_centering`), every
    trained sampled id must carry its sampler's head (`Sampling.head`, validated by `centered_heads`).
    """
    if type(width) is not int or width < 2:
        raise ValueError("a packed row holds at least two ids")
    if rows is not None and (type(rows) is not int or rows < 1):
        raise ValueError("rows is a positive integer, or None for as many as the chains need")
    values = (advantages(sessions, estimator, truncation=truncation, credit=credit, overlong=overlong,
                         shaping=shaping, whitening=whitening) if estimate else None)
    built = _built(sessions, width, truncation)
    trainable = np.zeros(len(sessions), np.int64)
    for chain in built:
        trainable[chain.session] += sum(1 for call in chain.calls if call >= 0)
    if built:
        chained, carried = _chain_rows(built, _routed(built))
        # Planned once: the rows the chains need, or refused past `rows` (`ForkedRows.pack`).
        laid = ForkedRows.pack(chained, width, windows=rows, share=share, fields=carried)
        shape = (int(laid.tokens.shape[0]), int(laid.tokens.shape[1]))
    else:
        laid, shape = None, (max(rows or 1, 1), width)
    ids = np.zeros(shape, np.int32) if laid is None else np.asarray(laid.tokens, np.int32)
    segments = (np.zeros(shape, np.int32) if laid is None
                else np.asarray(laid.coordinates.segments, np.int32))
    positions = (np.zeros(shape, np.int32) if laid is None
                 else np.asarray(laid.coordinates.positions, np.int32))
    mask = np.zeros(shape, np.float32)
    behavior = np.zeros(shape, np.float32)
    versions = np.full(shape, -1, np.int32)
    session_index = np.full(shape, -1, np.int32)
    call_index = np.full(shape, -1, np.int32)
    advantage = np.zeros(shape, np.float32)
    token_rewards = np.zeros(shape, np.float32)
    weights = np.zeros(shape, np.float32)
    slots = [] if laid is None else _chain_slots(laid, built, width)
    # The chains in reverse, so a shared prompt id keeps the first chain's columns.
    for number in reversed(range(len(built))):
        chain, (row, columns) = built[number], slots[number]
        sampled = np.asarray(chain.calls) >= 0
        mask[row, columns] = sampled
        behavior[row, columns] = chain.behavior
        versions[row, columns] = chain.versions
        session_index[row, columns] = chain.session
        call_index[row, columns] = chain.calls
        if values is not None:
            advantage[row, columns] = values[chain.session][_owners(chain)]
        weights[row, columns] = sampled / max(int(trainable[chain.session]), 1)
        session = sessions[chain.session]
        for call, first, count in chain.members:
            if count:
                paid = session.calls[call].reward
                trained = trained_reward(session, truncation) if call == len(session.calls) - 1 else None
                token_rewards[row, columns[first + count - 1]] = ((0.0 if paid is None else paid)
                                                                  + (0.0 if trained is None else trained))
    packed = {
        IDS_KEY: ids, SEGMENT_IDS_KEY: segments, POSITIONS_KEY: positions,
        RESPONSE_MASK_KEY: mask, BEHAVIOR_LOG_PROBS_KEY: behavior, VERSIONS_KEY: versions,
        SESSION_INDEX_KEY: session_index, CALL_INDEX_KEY: call_index,
        ADVANTAGES_KEY: advantage, TOKEN_REWARDS_KEY: token_rewards, SESSION_WEIGHTS_KEY: weights,
        **_engine_records(laid, built, slots, shape, support_capacity, _head_size(sessions)),
    }
    if share:
        # The parents of a pack that shares no prompt are none, of as many documents as its rows hold.
        forks = None if laid is None else laid.coordinates.forks
        documents = 1 if laid is None else laid.coordinates.max_segments
        packed[FORK_PARENTS_KEY] = (np.zeros((shape[0], documents), np.int32) if forks is None
                                    else np.asarray(forks.parents, np.int32))
    if centered:
        centered_heads(packed, require_columns=False)
    return packed


def _chain_slots(laid: ForkedRows, built: Sequence[_Chain], width: int) -> list[tuple[int, np.ndarray]]:
    """Each chain's row and the columns its ids stand at there (`ForkedRows.index`), its prompt's in its
    group's shared document."""
    index = np.asarray(laid.index)
    placed = []
    for number, chain in enumerate(built):
        flat = index[number, :len(chain.tokens)]
        placed.append((int(flat[0] // width), flat % width))
    return placed


def packed_coordinates(batch: Mapping[str, object], stop: int | None = None) -> Coordinates:
    """A packed batch's layout as the model reads it (`Coordinates`), its slots before `stop`: its
    documents and positions, and the documents its shared prompts' chains continue where `pack` shared
    them (`FORK_PARENTS_KEY`)."""
    from dew.nn.scatter import slice_sequence

    segments = slice_sequence(jnp.asarray(batch[SEGMENT_IDS_KEY], jnp.int32), None, stop)
    positions = slice_sequence(jnp.asarray(batch[POSITIONS_KEY], jnp.int32), None, stop)
    if FORK_PARENTS_KEY not in batch:
        return coordinates(segments.shape, segments=segments, positions=positions)
    parents = jnp.asarray(batch[FORK_PARENTS_KEY], jnp.int32)
    laid = coordinates(segments.shape, segments=segments, positions=positions, max_segments=parents.shape[1])
    # A shared prompt's chains each continue it, a prompt continuing nothing: at most half a row's documents
    # are continued (`Forks.held`).
    return replace(laid, forks=Forks(parents, depth=1, held=max(parents.shape[1] // 2, 1)))


def routing_of[Leaf](batch: Mapping[str, Leaf]) -> Leaf | dict[str, Leaf] | None:
    """A packed batch's routing record as the trainer replays it (`dew.nn.inputs.LayerInputs.experts`):
    its one array, or one a routed site by its path where the calls' records are keyed by site
    (`ROUTED_EXPERTS_KEY`); None without one."""
    if ROUTED_EXPERTS_KEY in batch:
        return batch[ROUTED_EXPERTS_KEY]
    prefix = f"{ROUTED_EXPERTS_KEY}/"
    sites = {name.removeprefix(prefix): value for name, value in batch.items() if name.startswith(prefix)}
    return sites or None


def _routing_keys(record: np.ndarray | Mapping[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    """A routing record's arrays under the batch keys `pack` lays them out at (`ROUTED_EXPERTS_KEY`)."""
    if isinstance(record, Mapping):
        return [(f"{ROUTED_EXPERTS_KEY}/{site}", held) for site, held in record.items()]
    return [(ROUTED_EXPERTS_KEY, record)]


def _empty_routing(shape: tuple[int, int], layout: Layout) -> dict[str, np.ndarray]:
    """The routing record's empty form over packed rows of `shape`: under each of `layout`'s keys (one
    a routed site where the records are keyed by site, `ROUTED_EXPERTS_KEY`), expert ids of zero
    `[*shape, layers, top_k]` in the engines' dtype, and `routed` false, which the trainer reads as
    no record."""
    return {**{name: np.zeros((*shape, *dims), dtype) for name, (dims, dtype) in layout.items()},
            ROUTED_KEY: np.zeros(shape, bool)}


def _layout(records: Sequence[Routing]) -> Layout:
    """The `[layers, top_k]` and dtype of the calls' routing records by their batch keys
    (`_routing_keys`), which every call's must agree on: their sites, and each site's (`_merged`)."""
    return _merged([{name: (array.shape[1:], array.dtype) for name, array in _routing_keys(record)}
                    for record in records])


def _merged(layouts: Sequence[Layout]) -> Layout:
    """The one layout `layouts` agree on: the same sites, each of one `[layers, top_k]`, in the dtype that
    holds them all."""
    names = {tuple(sorted(layout)) for layout in layouts}
    if len(names) != 1:
        raise ValueError(f"routed_experts disagree on their routed sites across calls: {sorted(names)}")

    def held(name: str) -> tuple[tuple[int, ...], np.dtype]:
        dims = {layout[name][0] for layout in layouts}
        if len(dims) != 1:
            raise ValueError(f"routed_experts disagree on [layers, top_k] across calls at {name}: "
                             f"{sorted(dims)}")
        return dims.pop(), np.result_type(*(layout[name][1] for layout in layouts))

    return {name: held(name) for name in names.pop()}


def _empty_support(rows: int, capacity: int) -> dict[str, np.ndarray]:
    """The support record's empty form: `rows` rows of `capacity` kept ids and their columns, -1."""
    return {SUPPORT_KEY: np.full((rows, capacity), -1, np.int32),
            SUPPORT_COLUMNS_KEY: np.full((rows, capacity), -1, np.int32)}


def _engine_records(laid: ForkedRows | None, built: Sequence[_Chain], slots: Sequence[tuple[int, np.ndarray]],
                    shape: tuple[int, int], support_capacity: int | None, head: int | None
                    ) -> dict[str, np.ndarray]:
    """The packed routing and support arrays, present only when a call recorded them.

    `routed_experts` is `[rows, width, layers, top_k]` in the engines' dtype,
    one a routed site where the records are keyed by site (`_routing_keys`),
    with `routed` true where a call's record covers the id. The supports are
    ragged within each row, as vLLM's `sampling_mask` and slime's
    `top_p_token_ids` with offsets keep them: row r of `support_ids` holds the
    kept ids of row r's filtered sampled ids back to back and row r of
    `support_columns` the column each belongs to, both padded with -1 to
    `support_capacity`, so the arrays shard with the rows they describe.
    """
    records = [chain.routing for chain in built if chain.routing is not None]
    # The routing records laid out with the ids they cover (`_chain_rows`, `ForkedRows.fields`).
    out = {} if not records or laid is None else {
        name: np.asarray(value) for name, value in laid.fields.items() if name != "sampled"}
    kept: list[list[tuple[int, ...]]] = [[] for _ in range(shape[0])]
    owners: list[list[int]] = [[] for _ in range(shape[0])]
    # Supports in each row's column order, as a row's ids stand.
    standing = sorted((row, int(columns[position]), ids)
                      for (row, columns), chain in zip(slots, built, strict=True)
                      for position, ids in enumerate(chain.supports) if ids is not None)
    for row, column, ids in standing:
        kept[row].append(ids)
        owners[row].append(column)
    out.update(_heads(built, slots, shape, head))
    if any(kept):
        totals = [sum(len(group) for group in groups) for groups in kept]
        if support_capacity is None:
            raise ValueError(
                "recorded supports pack to [rows, support_capacity]; pass a support_capacity "
                "(at least top_k times the sampled ids a row holds) so every batch has one shape"
            )
        if max(totals) > support_capacity:
            raise ValueError(f"a row's recorded supports keep {max(totals)} ids, "
                             f"more than support_capacity {support_capacity}")
        support = _empty_support(shape[0], support_capacity)
        for row, (groups, total) in enumerate(zip(kept, totals, strict=True)):
            support[SUPPORT_KEY][row, :total] = np.fromiter((token for group in groups for token in group),
                                                            np.int32, total)
            support[SUPPORT_COLUMNS_KEY][row, :total] = np.repeat(
                np.asarray(owners[row], np.int32), [len(group) for group in groups]
            )
        out.update(support)
    return out


def _head_size(sessions: Sequence[Session]) -> int | None:
    """The one size of the heads the sessions' calls recorded (`Sampling.head`), every call's, a call no pack
    trains on among them; None where none recorded one."""
    sizes = {len(call.head_ids[0]) for session in sessions for call in session.calls
             if call.head_ids is not None and len(call.head_ids)}
    if len(sizes) > 1:
        raise ValueError(f"the pack's calls recorded heads of {sorted(sizes)} ids, which pack to one size")
    return sizes.pop() if sizes else None


def _heads(built: Sequence[_Chain], slots, shape: tuple[int, int], size: int | None) -> dict[str, np.ndarray]:
    """The packed heads (`HEAD_IDS_KEY`, `HEAD_LOG_PROBS_KEY`), each sampled id's at its column, of `size` ids
    where the sessions' calls recorded heads (`_head_size`), a call no pack trains on among them: a pack of
    none but masked sessions keeps the columns, of no mass (row 17700: it dropped them, and score centering
    refused the batch)."""
    if size is None:
        return {}
    ids, log_probs = _empty_heads(shape, size)
    for (row, columns), chain in zip(slots, built, strict=True):
        for position, head in enumerate(chain.heads):
            if head is not None:
                ids[row, columns[position]], log_probs[row, columns[position]] = head
    return {HEAD_IDS_KEY: ids, HEAD_LOG_PROBS_KEY: log_probs}


def _shape_of(value) -> tuple[int, ...]:
    """Shape of an array or abstract `ShapeDtypeStruct` without materializing concrete values."""
    shape = getattr(value, "shape", None)
    return np.asarray(value).shape if shape is None else tuple(shape)


def _dtype_of(value) -> np.dtype:
    """Dtype of an array or abstract `ShapeDtypeStruct` without materializing concrete values."""
    dtype = getattr(value, "dtype", None)
    return np.asarray(value).dtype if dtype is None else np.dtype(dtype)


def _centered_head_invalid(xp, packed: Mapping[str, object], vocab_size: int | None):
    """Per-position boolean mask of trained sampled ids whose sampler head lacks finite mass, carries
    NaN/+inf at a nonnegative id, or indexes past `vocab_size` (shared by host `centered_heads` and
    traced `centered_heads_valid`)."""
    from dew.batch import VALID_ROWS

    trained = xp.asarray(packed[RESPONSE_MASK_KEY]) != 0
    if VALID_ROWS in packed:
        trained = trained & xp.asarray(packed[VALID_ROWS], bool).reshape(-1, 1)
    return trained & invalid_support(xp, packed[HEAD_IDS_KEY], packed[HEAD_LOG_PROBS_KEY],
                                     vocab_size, allow_zero=True)


def invalid_support(xp, ids, log_probs, vocab_size: int | None, *, allow_zero: bool):
    """Positions with no finite mass, a missing score or an out-of-vocabulary index. A sampler
    head can give a named id zero mass. Reverse KL needs positive mass on every named id."""
    ids, log_probs = xp.asarray(ids), xp.asarray(log_probs)
    finite_mass = (ids >= 0) & xp.isfinite(log_probs)
    nonfinite_entry = (ids >= 0) & ~xp.isfinite(log_probs)
    if allow_zero:
        nonfinite_entry &= ~xp.isneginf(log_probs)
    invalid = ~xp.any(finite_mass, axis=-1) | xp.any(nonfinite_entry, axis=-1)
    if vocab_size is not None:
        invalid = invalid | xp.any(ids >= vocab_size, axis=-1)
    return invalid


def centered_heads_schema(packed: Mapping[str, object], *, require_columns: bool = True) -> bool:
    """Validate score-centering column presence and `[rows, width, K]` shapes on concrete or abstract
    (`ShapeDtypeStruct`) batches. Returns False only when `require_columns` is False, both head columns are
    omitted, and no token trains (`pack(..., centered=True)` on empty/all-masked inputs)."""
    from dew.batch import VALID_ROWS

    if RESPONSE_MASK_KEY not in packed:
        raise ValueError(f"score centering reads {RESPONSE_MASK_KEY!r} beside {HEAD_IDS_KEY!r} and "
                         f"{HEAD_LOG_PROBS_KEY!r}")
    mask_shape = _shape_of(packed[RESPONSE_MASK_KEY])
    missing = [key for key in (HEAD_IDS_KEY, HEAD_LOG_PROBS_KEY) if key not in packed]
    if missing:
        if not require_columns and len(missing) == 2:
            trained = np.asarray(packed[RESPONSE_MASK_KEY]) != 0
            if VALID_ROWS in packed:
                trained &= np.asarray(packed[VALID_ROWS], bool).reshape(-1, 1)
            if not trained.any():
                return False
        raise ValueError(f"score centering reads each trained sampled id's sampler head, which the batch's "
                         f"{missing} columns carry: roll out under Sampling(head=K)")
    ids_shape, lp_shape = _shape_of(packed[HEAD_IDS_KEY]), _shape_of(packed[HEAD_LOG_PROBS_KEY])
    if len(ids_shape) != 3 or ids_shape != lp_shape or ids_shape[:2] != mask_shape:
        raise ValueError(f"score centering expects [rows, width, K] sampler head columns beside "
                         f"{RESPONSE_MASK_KEY} {mask_shape}; got {ids_shape} and {lp_shape}")
    ids_dtype = _dtype_of(packed[HEAD_IDS_KEY])
    if not np.issubdtype(ids_dtype, np.integer):
        raise ValueError(f"score centering expects integer {HEAD_IDS_KEY!r} indices; got {ids_dtype}")
    return True


def centered_heads_valid(packed: Mapping[str, object], *, vocab_size: int | None = None) -> jax.Array:
    """Traced boolean scalar asserting `centered_heads` value invariants on a post-`DeviceStep` batch
    without moving rows to host or re-running transforms (rows 18750, 18751)."""
    centered_heads_schema(packed, require_columns=True)
    return ~jnp.any(_centered_head_invalid(jnp, packed, vocab_size))


def centered_heads(packed: Mapping[str, object], *, require_columns: bool = True,
                   vocab_size: int | None = None) -> None:
    """Refuse a packed batch a step centering its scores (`GRPOObjective.score_centering`) cannot read:
    missing head columns (`HEAD_IDS_KEY`, `HEAD_LOG_PROBS_KEY`, required by learner admission whenever
    `require_columns` is True and whenever any token trains), malformed `[rows, width, K]` shapes, or a
    trained sampled id (`RESPONSE_MASK_KEY`, of a real row) whose head holds no finite mass, holds NaN/+inf
    at a nonnegative id (legitimate `-inf` absence is allowed), or indexes past `vocab_size` (the policy's
    declared scored logits width; rows 17775, 17793, 17838, 18750). Shared by `pack(..., centered=True)` and
    learner admission (`GRPOObjective.admit`)."""
    from dew.batch import VALID_ROWS

    if not centered_heads_schema(packed, require_columns=require_columns):
        return
    needed = (HEAD_IDS_KEY, HEAD_LOG_PROBS_KEY, RESPONSE_MASK_KEY, VALID_ROWS,
              SESSION_INDEX_KEY, CALL_INDEX_KEY)
    present = {k: packed[k] for k in needed if k in packed}
    if (not _cache.in_executable_only() and present
            and all(isinstance(v, jax.Array) for v in present.values())
            and bool(jax.device_get(centered_heads_valid(present, vocab_size=vocab_size)))):
        return
    named = SESSION_INDEX_KEY in present and CALL_INDEX_KEY in present
    owners_set: set[tuple[int, int]] = set()
    for box_slices, chunk in aligned_local_chunks(present):
        rows, columns = np.nonzero(_centered_head_invalid(np, chunk, vocab_size))
        if not rows.size:
            continue
        r0 = int(box_slices[0].start or 0) if len(box_slices) >= 1 else 0
        c0 = int(box_slices[1].start or 0) if len(box_slices) >= 2 else 0
        for row, column in zip(rows.tolist(), columns.tolist(), strict=True):
            if named:
                owners_set.add((int(chunk[SESSION_INDEX_KEY][row, column]),
                                int(chunk[CALL_INDEX_KEY][row, column])))
            else:
                owners_set.add((r0 + row, c0 + column))
    if owners_set:
        owners = sorted(owners_set)
        bound = "" if vocab_size is None else f" within scored vocabulary {vocab_size}"
        raise ValueError(f"score centering reads each trained sampled id's sampler head{bound}, which the "
                         f"{'(session, call)s' if named else '(row, column)s'} {owners} recorded none of, or "
                         "nonfinite, out-of-vocabulary, or empty mass: roll out under Sampling(head=K)")


def _empty_heads(shape: tuple[int, int], size: int) -> tuple[np.ndarray, np.ndarray]:
    """The heads' empty form: `size` ids of no mass at every column, -1 and -inf."""
    return np.full((*shape, size), -1, np.int32), np.full((*shape, size), -np.inf, np.float32)


def agreed_records(packed: dict[str, np.ndarray], support_capacity: int | None) -> dict[str, np.ndarray]:
    """`packed`, holding every engine record any process of the pool packed.

    `pack` adds a record only where a call recorded it, so a data share whose
    calls recorded none (all of them truncated, say) packs a different tree
    than a share whose calls did, and the step cannot place the pool's rows
    (`shard_batch` takes one tree from every process). A record another
    process packed and this one did not holds its empty form here: `routed`
    false over expert ids of zero, and supports of -1, which the trainer
    reads as no record. The routing's `[layers, top_k]` and dtype, a routed
    site's each where the records are keyed by site, come from the processes
    that packed it, which must agree. A shared pack's parents
    (`FORK_PARENTS_KEY`) are padded with documents of no parent to the most
    any process's rows hold. A process that packed
    nothing, a share's later reader, keeps nothing. Every process calls
    this, in the order of its other coordination rounds.
    """
    from dew._coordination import from_every_process

    routed = {name: [*map(int, value.shape[2:]), value.dtype.name] for name, value in packed.items()
              if name == ROUTED_EXPERTS_KEY or name.startswith(f"{ROUTED_EXPERTS_KEY}/")}
    documents = int(np.shape(packed[FORK_PARENTS_KEY])[1]) if FORK_PARENTS_KEY in packed else None
    head = int(np.shape(packed[HEAD_IDS_KEY])[-1]) if HEAD_IDS_KEY in packed else None
    pool = from_every_process({"routing": routed or None, "support": SUPPORT_KEY in packed,
                               "documents": documents, "head": head})
    layouts = [share["routing"] for share in pool if share["routing"] is not None]
    if any(layout != layouts[0] for layout in layouts[1:]):
        raise ValueError(f"the pool's routed_experts disagree on their sites, [layers, top_k] or dtype: "
                         f"{layouts}")
    if not packed:
        return packed
    shape = np.shape(packed[IDS_KEY])
    filled = dict(packed)
    if layouts and not routed:
        filled.update(_empty_routing(shape, {name: (tuple(held[:-1]), np.dtype(held[-1]))
                                             for name, held in layouts[0].items()}))
    if any(share["support"] for share in pool) and SUPPORT_KEY not in packed:
        assert support_capacity is not None, "a peer packed supports, which need a support_capacity"
        filled.update(_empty_support(shape[0], support_capacity))
    heads = {share["head"] for share in pool if share["head"] is not None}
    if len(heads) > 1:
        raise ValueError(f"the pool's heads disagree on their size: {sorted(heads)}")
    if heads and head is None:
        filled.update(zip((HEAD_IDS_KEY, HEAD_LOG_PROBS_KEY), _empty_heads(shape, heads.pop()), strict=True))
    most = max((share["documents"] for share in pool if share["documents"] is not None), default=None)
    if most is not None:
        parents = np.asarray(packed.get(FORK_PARENTS_KEY, np.zeros((shape[0], 0), np.int32)), np.int32)
        filled[FORK_PARENTS_KEY] = np.pad(parents, ((0, 0), (0, most - parents.shape[1])))
    return filled


def sampled_values(batch: Mapping[str, np.ndarray],
                   values: Callable[[int, int], Sequence[float]]) -> np.ndarray:
    """Scatter per-call host values, one per sampled id, into the packed layout.

    `values(index, call)` returns one float per sampled id of call `call`
    of the `index`-th session handed to `pack`, such as the raw-policy
    log-probabilities an in-process sampler recorded. A call's sampled ids
    sit in one chain in order, so row-major order of its
    `(session_index, call_index)` positions is their order in the call.
    """
    session_index = np.asarray(batch[SESSION_INDEX_KEY])
    call_index = np.asarray(batch[CALL_INDEX_KEY])
    out = np.zeros(session_index.shape, np.float32)
    flat_session, flat_call = session_index.reshape(-1), call_index.reshape(-1)
    where = np.flatnonzero(flat_call >= 0)
    keys = flat_session[where].astype(np.int64) * (1 << 32) + flat_call[where]
    order = np.argsort(keys, kind="stable")
    boundaries = np.flatnonzero(np.diff(keys[order])) + 1
    flat = out.reshape(-1)
    for group in np.split(order, boundaries):
        if not group.size:
            continue
        position = where[group[0]]
        given = np.asarray(values(int(flat_session[position]), int(flat_call[position])), np.float32)
        if given.shape != (group.size,):
            raise ValueError("values must return one float per sampled id of the call")
        flat[where[group]] = given
    return out


def source_metrics(sessions: Sequence[Session], truncation: str = "mask") -> dict[str, float]:
    """Each source's share of its sessions per status, `source/<source>/status/<name>`, and the mean
    reward its trained sessions train on, `source/<source>/reward/mean`, for every `Session.source`
    named, where the sessions come from more than one source (sessions naming none count as one).
    A source is a prompt's `data_source`, so two mixture members sharing one report together,
    and sessions whose tasks name none (an environment's, a harness's) report under no source."""
    by_source: dict[str, list[Session]] = {}
    for session in sessions:
        by_source.setdefault(session.source, []).append(session)
    if len(by_source) < 2:
        return {}
    metrics: dict[str, float] = {}
    for source, mine in sorted(by_source.items()):
        if not source:
            continue
        for status in Status:
            metrics[f"source/{source}/status/{status.value}"] = (
                sum(session.status == status for session in mine) / len(mine))
        trained = [reward for session in mine
                   if (reward := trained_reward(session, truncation)) is not None]
        if trained:
            metrics[f"source/{source}/reward/mean"] = float(np.mean(trained))
    return metrics


def session_metrics(sessions: Sequence[Session], batch: Mapping[str, np.ndarray], *,
                    latencies: Sequence[float] | None = None,
                    version: int | None = None, truncation: str = "mask") -> dict[str, float]:
    """Host-side agentic telemetry for one packed batch and the sessions behind it.

    - `merge/calls_per_chain`: trainable calls over packed chains, each a document
      no other continues (a shared prompt is none), 1.0 when nothing merged;
      `pack/fill` is the share of row slots holding ids.
    - `status/<name>`: share of sessions per status, and
      `masked/<name>`: share of all sampled ids that status masked, under
      the `truncation` policy `pack` used.
    - `reward/mean` over trained sessions at their trained reward, and
      `reward/component/<name>` per verifier component; `reward/observed`
      the mean of every verifier score, whatever the session trains on, 0.0
      where none was scored.
    - `length/mean`, the mean count of sampled ids per session.
    - Per `Session.source` that names one, where the sessions come from
      more than one: `source/<source>/reward/mean` as `reward/mean` over that
      source's sessions, and `source/<source>/status/<name>` as `status/<name>`.
    - `latency/p50`, `p90`, `p99`, `max` over `latencies`, seconds per session.
    - `lag/mean`, `lag/max`: `version` minus each trainable id's version.

    Trainer-versus-engine mismatch is the loss's own metric (`mismatch/*`),
    computed where the proximal policy is known.
    """
    rewards_of = [trained_reward(session, truncation) for session in sessions]
    metrics: dict[str, float] = {}
    total = max(len(sessions), 1)
    sampled = dict.fromkeys(Status, 0)
    for session in sessions:
        sampled[session.status] += sum(len(call.tokens) for call in session.calls)
    everything = max(sum(sampled.values()), 1)
    for status in Status:
        metrics[f"status/{status.value}"] = sum(session.status == status for session in sessions) / total
        if not _trains(status, truncation):
            metrics[f"masked/{status.value}"] = sampled[status] / everything
    segments = np.asarray(batch[SEGMENT_IDS_KEY])
    # Each chain ends in a document no other continues; a shared prompt (`FORK_PARENTS_KEY`) is none.
    parents = batch.get(FORK_PARENTS_KEY)
    chain_count = sum(len(set(np.unique(row[row > 0]).tolist())
                           - (set() if parents is None else set(np.asarray(parents)[at].tolist())))
                      for at, row in enumerate(segments))
    calls = sum(len(session.calls) for session, reward in zip(sessions, rewards_of, strict=True)
                if reward is not None)
    metrics["merge/calls_per_chain"] = calls / chain_count if chain_count else 0.0
    metrics["pack/fill"] = float(np.mean(segments > 0))
    scored = [(session, reward) for session, reward in zip(sessions, rewards_of, strict=True)
              if reward is not None]
    observed = [session.reward for session in sessions if session.reward is not None]
    metrics["reward/observed"] = float(np.mean(observed, dtype=np.float32)) if observed else 0.0
    metrics["length/mean"] = float(np.mean([sum(len(call.tokens) for call in session.calls)
                                            for session in sessions])) if sessions else 0.0
    if scored:
        metrics["reward/mean"] = float(np.mean([reward for _, reward in scored]))
        components: dict[str, list[float]] = {}
        for session, _ in scored:
            for name, value in session.components.items():
                components.setdefault(name, []).append(float(value))
        metrics.update(
            {f"reward/component/{name}": float(np.mean(values)) for name, values in components.items()}
        )
    metrics.update(source_metrics(sessions, truncation))
    if latencies:
        seconds = np.asarray(latencies, np.float64)
        for label, quantile in (("p50", 50), ("p90", 90), ("p99", 99)):
            metrics[f"latency/{label}"] = float(np.percentile(seconds, quantile))
        metrics["latency/max"] = float(seconds.max())
    mask = np.asarray(batch[RESPONSE_MASK_KEY]) != 0
    if version is not None and mask.any():
        lag = version - np.asarray(batch[VERSIONS_KEY])[mask]
        metrics["lag/mean"], metrics["lag/max"] = float(lag.mean()), float(lag.max())
    return metrics
