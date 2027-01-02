"""Rollout servers: one submission interface over Dew's own server and OpenAI-compatible engines.

A `RolloutServer` takes one prompt of token ids at a time and resolves a
future `Draw` with the sampled ids, their likelihoods and the version of the
policy that drew the first of them. `load(variables, version)` pushes new
weights while requests wait and run. One that has drawn nothing yet is drawn
from the new weights; one that has goes on from whichever weights are
resident as each token is drawn, so a draw's version is the oldest weights
that may have produced any of its tokens.

A draw ends where its policy ends one (`check_ending`): on one of the
`Sampling`'s EOS ids, on the id that completes one of its stop strings, or
at its budget. vLLM and SGLang both return the ids through the one that
completes a stop string and say which string matched; Dew's own server keeps
them too (`dew.sampling.decoding.StopStrings`).

`NativeRolloutServer` drives Dew's continuous-batching `Server` on a
background thread and loads weights in process. `OpenAIRolloutServer` posts
token ids to a vLLM or SGLang completions endpoint, and `SafetensorsReload`
publishes weights to it through disk. A remote engine reports one
log-probability per token in its own numerics; the draw records it as the
behavior likelihood when that is the sampling distribution, and no raw-policy
likelihood, which only the trainer's rescoring has.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import itertools
import logging
import math
import socket
import threading
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import FrozenDict

from dew._coordination import agreed, agreed_reads, agreed_same, producing, spanned, together, within
from dew._interrupts import interrupts_held, interrupts_held_but, interrupts_let
from dew._records import JSON, finite, record as section
from dew._waits import Notice, condition_told, condition_waited, futures_waited
from dew.batch import Variables, thaw, token_id
from dew.collective import reading_home
from dew.nn.inputs import key_seed, mesh_of, request_key
from dew.nn.progress import Progress, progressed
from dew.sampling.decoding import EndOfSequence, StopStrings
from dew.sampling.text import Generation, Sampling

from .clients import (
    ENGINE_PROVIDERS,
    UNMATCHED,
    EngineProvider,
    OpenAICompletion,
    _engine_stops,
    decode_routed_experts,
    listed_ids,
    matched_stop,
    reported_log_probs,
)
from .engine import Engine, settled
from .serving import Server

if TYPE_CHECKING:
    import httpcore
    import httpx

    from dew.interop.pretrained import Pretrained

    from .serving_rows import Ticket


class InfrastructureError(RuntimeError):
    """A rollout's infrastructure failed: a connection, an engine, a sandbox, a runtime or a service.

    A session source turns it, like any `OSError`, into an `INFRA_ERROR`
    session, which the scheduler retries; any other error is broken code or
    a broken contract and fails the rollout. The remote rollout servers
    raise it when the engine cannot be reached, times out, or answers 5xx
    or 429, and Dew's sandbox runners when they cannot run a program. An
    environment, verifier or reward raises it for a failure of its own
    external boundary that is not an `OSError`, such as an httpx transport
    error.
    """


INFRASTRUCTURE = (InfrastructureError, OSError)
"""What a rollout's external boundary, not its code, fails with (`InfrastructureError`, any `OSError`):
what a session source, a reward or a harness trial turns into an `INFRA_ERROR` session."""


_log = logging.getLogger(__name__)

FINISH_REASONS = frozenset({"stop", "tool_calls", "length", "abort"})
"""How a model call ended: on an EOS id or a stop string (`stop`), on a tool call the harness reads
(`tool_calls`), at its budget or a criterion that truncates it (`length`), or cut off (`abort`)."""


def _token_ids(name: str, ids: object) -> tuple[int, ...]:
    """`ids`, a tuple, each read by `dew.batch.token_id`'s law."""
    if not isinstance(ids, tuple):
        raise ValueError(f"{name} must be a tuple of token ids, got {type(ids).__name__}")
    return tuple(token_id(token, where=name) for token in ids)


def _likelihoods(name: str, values: object, count: int) -> tuple[float, ...]:
    """`values`, one finite log-probability per sampled id."""
    if not isinstance(values, tuple) or len(values) != count:
        raise ValueError(f"a draw needs one {name} log-probability per sampled id")
    return tuple(finite(value, f"a {name} log-probability") for value in values)


type Routing = np.ndarray | Mapping[str, np.ndarray]
"""An engine's routing record (`Draw.routed_experts`): `[forwarded ids, layers, top_k]` expert ids, one
array for a model whose layers route at one site, or one a routed site keyed by its path, as the trainer
replays it (`dew.nn.inputs.LayerInputs.experts`: `feedforward`, `mixer`, a composed mixer's
`mixer/<branch>`); a looped model's `layers` an entry each time a layer runs, its later passes' blocks
after its own layers (`dew.nn.backbones.looping.routed_layers`)."""


def _routing(record: Routing, forwarded: int) -> Routing:
    """`record` checked against a draw that forwarded `forwarded` ids (`Routing`), its arrays and its
    sites read only."""
    if not isinstance(record, Mapping):
        return _routed("routed_experts", record, forwarded)
    return FrozenDict({site: _routed(f"routed_experts[{site!r}]", value, forwarded)
                       for site, value in _sited(record).items()})


def _sited[Held](record: Mapping[str, Held]) -> Mapping[str, Held]:
    """A routing record keyed by site (`Routing`), refused unless it names one routed site's path a record,
    at least one."""
    if not record or not all(isinstance(site, str) and site for site in record):
        raise ValueError("a routing record keyed by site names one routed site's path a record, at least one")
    return record


def routing_rows(record: Routing) -> int:
    """The forwarded ids a routing record covers, every site's alike (`Draw`)."""
    return len(next(iter(record.values())) if isinstance(record, Mapping) else record)


def routing_head(record: Routing, rows: int) -> Routing:
    """A routing record's first `rows` forwarded ids, every site's."""
    if isinstance(record, Mapping):
        return {site: held[:rows] for site, held in record.items()}
    return record[:rows]


def routing_json(record: Routing) -> list | dict[str, list]:
    """A routing record as JSON: nested lists of expert ids, an object of them by site where it is keyed
    (`routing_record` reads it back)."""
    if isinstance(record, Mapping):
        return {site: held.tolist() for site, held in record.items()}
    return record.tolist()


def routing_record(value: object) -> Routing:
    """A routing record `routing_json` wrote, as `Draw` checks it: nested lists of expert ids, or an
    object of them by site."""
    if isinstance(value, Mapping):
        return {site: np.asarray(held) for site, held in _sited(section(value, "routed_experts")).items()}
    if not isinstance(value, list):
        raise ValueError(f"routed_experts={value!r}: a routing record is nested lists of expert ids, or an "
                         f"object of them by routed site")
    return np.asarray(value)


def _routed(name: str, value: np.ndarray, forwarded: int) -> np.ndarray:
    """One site's routing record (`Routing`), `[forwarded, layers, top_k]` nonnegative expert ids."""
    routed = np.array(value)
    if routed.ndim != 3 or routed.shape[0] != forwarded or not np.issubdtype(routed.dtype, np.integer):
        raise ValueError(f"{name} is [forwarded ids, layers, top_k] expert ids, {forwarded} rows for this "
                         f"draw; got {routed.dtype} {routed.shape}")
    if routed.size and routed.min() < 0:
        raise ValueError(f"{name} holds expert ids, which are nonnegative")
    routed.setflags(write=False)
    return routed


@dataclass(frozen=True)
class Draw:
    """One model call as the engine served it: the one record a server, an environment, a session
    and the packer read.

    `prompt` are the ids the engine read and `tokens` the ids it sampled,
    with the id that ended the draw included when it stopped: an EOS id, or
    the id completing a stop string (`check_ending`). `behavior_log_probs`
    is each sampled id's likelihood under the distribution that drew it, and
    `raw_log_probs` the unmodified model's, or None where the backend cannot
    report it (vLLM, SGLang, a recording gateway). `finish_reason` is one of
    `FINISH_REASONS`, and the draw `terminated` where it is `stop` or
    `tool_calls`. `version` is the policy that drew its first id, the oldest
    that may have produced any of them: the one it was submitted under, or a
    later one loaded before it began.

    Two engine records are optional. `routed_experts` is the mixture's
    routing for every id the engine forwarded, as
    `[len(prompt) + len(tokens) - 1, layers, top_k]` expert ids in the dtype
    the engine sent; the last sampled id is never forwarded. vLLM calls this
    record `routed_experts` and SGLang `meta_info.routed_experts`, and the
    trainer replays it (`dew.nn.protocols.Routes`). A model whose layers
    route at several sites, a routed mixer beside a routed feed-forward,
    records one such array a site, keyed by its path (`Routing`). `support` holds, for
    each sampled id, the token ids the sampler's top-k/top-p filters kept
    (vLLM's `sampling_mask`). With a support, the behavior log-probability
    is the filtered one, and the trainer renormalizes over the same support.
    None means no filter. `head_ids` and `head_log_probs` hold, for each
    sampled id, the likeliest ids of the distribution that drew it and their
    log-probabilities, as many for every id (`Sampling.head`), -1 and -inf
    past the ids it gave mass, which score centering reads
    (`dew.rl.surrogate.score_centering_terms`); None where the engine records
    none. `loop_passes` is the count of a looped model's passes the engine
    ran the call at (`Server.submit`'s), which its scoring runs too; None for
    every pass. Ids, likelihoods and records that do not match the sampled ids
    one to one, or are not finite, raise ValueError.
    """

    prompt: tuple[int, ...]
    tokens: tuple[int, ...]
    behavior_log_probs: tuple[float, ...]
    finish_reason: str
    version: int
    raw_log_probs: tuple[float, ...] | None = None
    routed_experts: Routing | None = field(default=None, compare=False)
    support: tuple[tuple[int, ...], ...] | None = None
    head_ids: tuple[tuple[int, ...], ...] | None = None
    head_log_probs: tuple[tuple[float, ...], ...] | None = None
    loop_passes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt", _token_ids("a draw's prompt", self.prompt))
        object.__setattr__(self, "tokens", _token_ids("a draw's tokens", self.tokens))
        if not self.prompt:
            raise ValueError("a draw continues a nonempty prompt")
        count = len(self.tokens)
        object.__setattr__(self, "behavior_log_probs",
                           _likelihoods("behavior", self.behavior_log_probs, count))
        if self.raw_log_probs is not None:
            object.__setattr__(self, "raw_log_probs", _likelihoods("raw", self.raw_log_probs, count))
        if self.finish_reason not in FINISH_REASONS:
            raise ValueError(f"finish_reason must be one of {sorted(FINISH_REASONS)}, "
                             f"got {self.finish_reason!r}")
        if type(self.version) is not int or self.version < 0:
            raise ValueError("a draw's policy version is a nonnegative integer")
        if self.loop_passes is not None and (type(self.loop_passes) is not int or self.loop_passes < 1):
            raise ValueError(f"a draw's count of passes is a positive integer, got {self.loop_passes!r}")
        if self.routed_experts is not None:
            object.__setattr__(self, "routed_experts",
                               _routing(self.routed_experts, len(self.prompt) + count - 1))
        if self.support is not None:
            if not isinstance(self.support, tuple) or len(self.support) != count:
                raise ValueError("support holds one tuple of kept ids per sampled id")
            object.__setattr__(self, "support",
                               tuple(_token_ids("each support", kept) for kept in self.support))
            for kept, token in zip(self.support, self.tokens, strict=True):
                if token not in kept:
                    raise ValueError(f"sampled id {token} lies outside its recorded support")
        if (self.head_ids is None) != (self.head_log_probs is None):
            raise ValueError("a draw's head holds its ids and their log-probabilities together")
        if self.head_ids is not None and self.head_log_probs is not None:
            object.__setattr__(self, "head_ids", tuple(map(tuple, self.head_ids)))
            object.__setattr__(self, "head_log_probs",
                               tuple(tuple(map(float, each)) for each in self.head_log_probs))
            sizes = {len(each) for each in (*self.head_ids, *self.head_log_probs)}
            if len(self.head_ids) != count or len(self.head_log_probs) != count or len(sizes) > 1:
                raise ValueError("a draw's head holds as many ids and log-probabilities for every sampled id")
            for ids, logs in zip(self.head_ids, self.head_log_probs, strict=True):
                for token, value in zip(ids, logs, strict=True):
                    held = token != -1
                    if held and (token_id(token, where="a draw's head") < 0 or not value <= 0.0):
                        raise ValueError(f"a head's id {token} holds log-probability {value}, a finite "
                                         "value at most zero")
                    if not held and value != -math.inf:
                        raise ValueError("a head's id of no mass (-1) holds log-probability -inf")

    @property
    def terminated(self) -> bool:
        """Whether the draw ended itself, on an EOS id, a stop string or a tool call, rather than being
        cut at its budget or aborted."""
        return self.finish_reason in ("stop", "tool_calls")

    @classmethod
    def generated(cls, prompt: Sequence[int], generation: Generation[np.ndarray], row: int,
                  version: int, loop_passes: int | None = None) -> Draw:
        """The draw a host generation's `row` holds after `prompt`, the ids it read: the first `lengths[row]`
        ids past the row's padded prompt (`Generation.prompt_width`), each one's behavior and raw
        likelihood, and `stop` where a criterion ended it, else `length`, under policy `version` at a
        looped model's `loop_passes`."""
        count, width = int(generation.lengths[row]), generation.prompt_width
        heads = ({} if generation.head_ids is None or generation.head_log_probs is None else {
            "head_ids": tuple(tuple(int(token) for token in ids) for ids in generation.head_ids[row, :count]),
            "head_log_probs": tuple(tuple(float(value) for value in logs)
                                    for logs in generation.head_log_probs[row, :count])})
        return cls(tuple(prompt), tuple(int(token) for token in generation.tokens[row, width:width + count]),
                   tuple(float(value) for value in generation.behavior_log_probs[row, :count]),
                   "stop" if bool(generation.terminated[row]) else "length", version,
                   tuple(float(value) for value in generation.raw_log_probs[row, :count]), **heads,
                   loop_passes=loop_passes)

    def checked(self, sampling: Sampling) -> Draw:
        """Admit a nonempty sampled action ending as `sampling` ends one (`check_ending`).
        Imported call records may be empty, but an action presented by a sampling server may not."""
        if not self.tokens:
            raise ValueError("a sampled action contains at least one token")
        check_ending(self.tokens, self.terminated, sampling)
        return self

    def response(self, sampling: Sampling) -> tuple[int, ...]:
        """The drawn ids a reward reads decoded (`response`)."""
        return response(self.tokens, sampling)


def response(tokens: Sequence[int], sampling: Sampling) -> tuple[int, ...]:
    """A draw's ids without the EOS id it ended on, as a reward reads them decoded: a stop string's ids
    stay, as the engines return them and Dew's own tasks keep them."""
    ids = tuple(tokens)
    return ids[:-1] if ids and ids[-1] in sampling.stops else ids


def through_stop(tokens: Sequence[int], decode: Callable[[Sequence[int]], str],
                 strings: Sequence[str]) -> int:
    """The length of the shortest prefix of `tokens` whose decoded text holds one of `strings`: where a
    draw that a stop string ended ends, as the engines end one in the step whose text first holds it.

    Every prefix is decoded whole, from the first, since a tokenizer's text for a longer prefix need
    not extend a shorter one's (Transformers' cleanup turns " ." into "."), and ids that decode to
    nothing may sit inside a string. Raises ValueError where no prefix holds one: the engine and the
    tokenizer disagree."""
    for count in range(1, len(tokens) + 1):
        text = decode(tokens[:count])
        if any(string in text for string in strings):
            return count
    raise ValueError(f"the engine ended the draw on one of {list(strings)}, which no prefix of its "
                     f"{len(tokens)} ids decodes to; is `decode` the served model's tokenizer?")

def check_ending(tokens: Sequence[int], terminated: bool, sampling: Sampling) -> None:
    """Raise ValueError unless a draw of `tokens` that `terminated` or not ends as `sampling` ends one.

    An EOS id (`Sampling.stops`) ends a draw, so it is only ever the draw's last id, and a draw that
    ends on one terminated. A stop string (`Sampling.stop`) ends a draw on the id that completes it,
    which may be any id, so a terminated draw that ends on no EOS id needs a policy with stop
    strings. A draw that did not terminate ran to its budget, or a criterion that truncates it cut it.
    """
    stops = sampling.stops
    if any(token in stops for token in tokens[:-1]):
        raise ValueError("a draw continues past one of its policy's EOS ids")
    on_eos = bool(tokens) and tokens[-1] in stops
    if on_eos and not terminated:
        raise ValueError("a draw that ends on one of its policy's EOS ids terminated")
    if terminated and not on_eos and not sampling.stop:
        raise ValueError("a terminated draw ends on one of its policy's EOS ids or completes one of its "
                         "stop strings, and this policy has no stop strings")


def counted(call: Callable, passes: int | None, what: str) -> dict[str, int]:
    """The keywords a call into `what` (a policy's draws, a session source's or a rollout server's `submit`,
    each a protocol an implementation written before a looped model's counts may hold without
    `loop_passes`) takes for a looped model's count of `passes`: none where no count is set, so such an
    implementation takes the call as it always did; `loop_passes` where one is, refused (`TypeError`, at the
    call admitting the counted request) where `call` takes no such keyword: it names `loop_passes` as a
    keyword, or names none and takes any keywords; a positional-only `loop_passes` takes none, the keyword
    passing it by into the others (row 17569: a default rollout passed `loop_passes=None` to every one and
    failed on such an implementation)."""
    if passes is None:
        return {}
    parameters = inspect.signature(call).parameters
    named = parameters.get("loop_passes")
    keyword = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    if not (named.kind in keyword if named is not None
            else any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())):
        raise TypeError(f"a request at {passes} passes of a looped model needs {what} that takes "
                        f"loop_passes by keyword; {call!r} takes none")
    return {"loop_passes": passes}


@runtime_checkable
class DatedDraws(Protocol):
    """What a rollout server that can say how old a pending draw is has beside `RolloutServer`'s methods:
    `drawing_version`, the version `draw` reports once it ends, None while a load would still change it. A
    draw of a server without it counts from the version it was submitted under."""

    def drawing_version(self, draw: Future[Draw]) -> int | None: ...


class RolloutServer(Protocol):
    """Samples continuations of token prompts under a versioned policy whose weights can be reloaded.

    `submit` returns a future without waiting for generation, at a looped
    model's `loop_passes` where given (`Draw.loop_passes`); cancelling it
    withdraws the draw where the server can: Dew's own
    (`NativeRolloutServer`) frees its slot and its pages, and
    `VLLMGenerateServer` disconnects its request, which vLLM aborts. `load`
    replaces the served weights and sets `version`, every process of a pool
    calling it at one point of its run, and draws submitted after it report
    that version or a later one. Every server of Dew's also says which one a
    pending draw reports (`DatedDraws`), which a server of your own may leave out.
    """

    @property
    def sampling(self) -> Sampling: ...

    @property
    def version(self) -> int: ...

    def submit(self, prompt: Sequence[int], max_new_tokens: int, *, key: int | jax.Array,
               loop_passes: int | None = None) -> Future[Draw]: ...

    def load(self, variables: Variables, version: int) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class SessionServer(Protocol):
    """What a rollout server that keeps a session's cache between its draws has beside `RolloutServer`'s
    methods: `submit` takes the `session_id` a draw goes on, a conversation or an agent between its tools'
    calls, by any nonempty string its every draw names, and `close_session` has what is kept for it let go,
    waiting for no engine to do it. The draws are the same without one. A server without it keeps nothing by
    session."""

    def submit(self, prompt: Sequence[int], max_new_tokens: int, *, key: int | jax.Array,
               loop_passes: int | None = None, session_id: str | None = None) -> Future[Draw]: ...

    def close_session(self, session_id: str) -> None: ...


def _session(session_id: str) -> str:
    if not session_id:
        raise ValueError(f"a session is named by a nonempty string, got {session_id!r}")
    return session_id


def _prompt(prompt: Sequence[int]) -> tuple[int, ...]:
    ids = tuple(token_id(token, where="a rollout prompt") for token in prompt)
    if not ids:
        raise ValueError("a rollout prompt is a nonempty row of token ids")
    return ids


def _budget(max_new_tokens: int) -> int:
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("a rollout draws at least one token")
    return max_new_tokens


class NativeRolloutServer:
    """Serves rollouts from Dew's `Server`, stepped by an `Engine` of its own, or where the server's mesh
    spans several processes (`pooled`) by the run itself, every process together (`waited`).

    The engine orders weight loads with the server's steps, so a load happens
    between two steps. A submission waits for a load in progress but not for a
    step. The server takes it while a step runs and seats it at the next one.
    The server's own sampling policy and transforms decide the draws, and a
    draw keeps both the raw and the behavior likelihoods the server records.
    The engine's thread starts at the first submission, so constructing the
    server starts nothing. If the program ends without `close`, the engine
    stops after the step in progress.

    A draw ends on one of the policy's EOS ids or on the id completing one of
    its stop strings, and `Draw.terminated` tells those from a draw cut at its
    budget or by a criterion that truncates it (`MaxNewTokens`). A server
    whose task ends rows on a criterion of its own besides those, which a
    draw's policy cannot name, raises ValueError.

    `deferred` builds one whose server is built from the first version it is
    loaded with, as a run that builds its rollout before its weights are drawn
    serves them (`RolloutScheduler.served`).
    """

    def __init__(self, server: Server, *, version: int = 0):
        self._build: Callable[[Variables, int], Server] | None = None
        self._sampling = server.sampling
        self._failure: BaseException | None = None
        self._woken = Notice()
        """Set by a pooled server's submissions and by the futures it waits on (`waited`)."""
        self._served(self._checked(server, version), version)
        self._loading = threading.Lock()
        self._futures = threading.Lock()
        self._outstanding: dict[Future[Draw], Ticket | None] = {}
        """Each unfinished draw's request, None until the server has taken it."""
        self._reported: dict[Ticket, int] = {}
        """The version each unfinished request reports: the one its first id is drawn under."""
        self._closed = False
        self._started = False

    @classmethod
    def deferred(cls, build: Callable[[Variables, int], Server], sampling: Sampling) -> NativeRolloutServer:
        """A server that draws nothing until its first `load`, which builds its `Server` with `build` from
        the loaded variables and version, the policy drawing under `sampling`: a run's rollout built before
        the run draws its weights. Its version before then is -1, behind every update."""
        server = cls.__new__(cls)
        server._build, server._sampling, server._server, server._engine = build, sampling, None, None
        server._version, server._failure, server._woken = -1, None, Notice()
        server._loading, server._futures = threading.Lock(), threading.Lock()
        server._outstanding, server._reported = {}, {}
        server._closed, server._started = False, False
        return server

    @staticmethod
    def _checked(server: Server, version: int) -> Server:
        """`server`, its weights at `version`, refused where a request draws several continuations, which one
        draw holds one of, where its draws would end on a criterion no draw's policy names, or where it would
        draw a model that reads the run's progress at the run's end."""
        if server.n != 1:
            raise ValueError("a rollout server answers a request with one draw, and this server's task draws "
                             f"{server.n} a prompt (TextGeneration.n); serve it at n=1, a request a draw")
        ending, sampling = server.programs.stopping.ending, server.sampling
        eos = [criterion for criterion in ending if isinstance(criterion, EndOfSequence)]
        strings = [criterion for criterion in ending if isinstance(criterion, StopStrings)]
        ids = {token for criterion in eos for token in np.asarray(criterion.eos).reshape(-1).tolist()}
        # The policy's EOS ids, in however many criteria, and the criterion its stop strings compile to, and
        # nothing beside them.
        if ids != set(sampling.stops) or len(strings) != int(bool(sampling.stop)) or (
                len(ending) != len(eos) + len(strings)):
            raise ValueError("a rollout's draws end on its policy's EOS ids or stop strings, or are cut "
                             "short; this server's task also ends rows on criteria of its own, which no "
                             "draw's policy names")
        reads = bool(progressed(server.model, Progress(jnp.asarray(version, jnp.int32))))
        if reads and server.progress.updates is None:
            raise ValueError("a run's versions draw a model that reads the run's progress at their updates "
                             "(`load`), and this server draws at the run's end; build it from the task at "
                             "the version's progress (LMObjective.policy(..., Progress(version)), "
                             "Server.from_task)")
        return server

    def _served(self, server: Server, version: int) -> None:
        """Serve `server` (`_checked`), its weights at `version`."""
        self._version = version
        # A server whose mesh spans several processes is stepped by every one of them together, on the
        # run's own thread (`waited`); one of one process by an engine's thread.
        self._engine: Engine | None = None if server.pooled else Engine(server, name="dew-rollout-server")
        if server.pooled:
            server.arrived = self._woken.set
        # Last: a load on another thread takes a server it finds here as one that serves.
        self._server: Server | None = server

    @property
    def sampling(self) -> Sampling:
        return self._sampling

    @property
    def engine(self) -> Engine | None:
        """The engine that steps the server, and orders a load with its steps; None for a deferred server
        not yet loaded, and for a pooled one, which the run steps (`waited`)."""
        return self._engine

    @property
    def pooled(self) -> bool:
        """Whether the server's mesh spans several processes, which step it together (`waited`)."""
        return self._server is not None and self._server.pooled

    @property
    def version(self) -> int:
        return self._version

    def submit(self, prompt: Sequence[int], max_new_tokens: int, *, key: int | jax.Array,
               loop_passes: int | None = None, session_id: str | None = None) -> Future[Draw]:
        """Queue one draw and return its future, at a looped model's `loop_passes` where given
        (`Server.submit`'s). Cancelling the future withdraws the draw (`Server.cancel`): one waiting never
        seats, and one running gives its slot and its pages back at the server's next step. Where the server
        keeps its prefix pages by session (`_keeps_sessions`), the draw goes on the session `session_id`
        names, whose pages stay until `close_session`.

        A request the server refuses raises here, and the other requests keep
        running.
        """
        request = request_key(key)
        ids, budget = _prompt(prompt), _budget(max_new_tokens)
        session = None if session_id is None else _session(session_id)
        future: Future[Draw] = Future()
        # Held from the draw's entry among those outstanding until what settles it is in place: an interrupt
        # past its ticket's queueing left a draw no callback would settle.
        with interrupts_held():
            with self._futures:
                if self._server is None:
                    raise RuntimeError("a deferred rollout server draws once its first version is loaded")
                failure = self._failure if self._engine is None else self._engine.failure
                if failure is not None:
                    raise RuntimeError("the rollout server stopped") from failure
                if self._closed:
                    raise RuntimeError("the rollout server is closed")
                if self._engine is not None and not self._started:
                    self._engine.start()
                    self._started = True
                self._outstanding[future] = None
                server = self._server
            try:
                with self._loading:
                    ticket = server.submit(np.asarray(ids, np.int32), budget, key=request,
                                           loop_passes=loop_passes,
                                           session_id=session if self._keeps_sessions(server) else None)
                    with self._futures:
                        self._reported[ticket] = self._version
                        if future in self._outstanding:
                            self._outstanding[future] = ticket
            except BaseException:
                self._claimed(future)
                raise

            @interrupts_held()
            def resolve(done: Future[Generation[np.ndarray]]) -> None:
                with self._futures:
                    version = self._reported.pop(ticket)
                if not self._claimed(future):  # settled by `close`, or cancelled
                    return
                try:
                    draw = Draw.generated(ids, done.result(), 0, version, loop_passes).checked(self.sampling)
                except BaseException as failure:
                    # The generation's own failure, or a draw that fails its checks, such as non-finite
                    # likelihoods: the claimed future takes it, since a done-callback's error reaches no one.
                    settled(future, failure)
                    return
                settled(future, draw)

            @interrupts_held()
            def withdrawn(done: Future[Draw]) -> None:
                # Cancelled by its caller (a rollout its scheduler cancelled, `PromptSource.cancel`): this
                # owner of the future tells its waiters (`concurrent.futures.wait` counts a cancelled future
                # done once told), and withdraws its request from the server, which no later step settles
                # here.
                if done.cancelled() and self._claimed(done):
                    done.set_running_or_notify_cancel()
                    server.cancel(ticket)

            ticket.add_done_callback(resolve)
            future.add_done_callback(withdrawn)
        return future

    @staticmethod
    def _keeps_sessions(server: Server) -> bool:
        """Whether `server` keeps prefix pages by the session whose draws read them: one with a prefix cache,
        stepped by this process alone. A pool's processes step theirs together, and a session ends on each
        when its own caller says so, so its pages give way there as any prefix's do."""
        return server.reuses_prefixes and not server.pooled

    def close_session(self, session_id: str) -> None:
        """End the session `session_id` (`Server.close_session`): the pages its draws alone read are the
        first to give way."""
        named, server = _session(session_id), self._server
        if server is not None and self._keeps_sessions(server):
            server.close_session(named)

    def _claimed(self, future: Future[Draw]) -> bool:
        """Whether this call takes `future` from the outstanding draws. The one
        caller that takes it completes it, and the rest leave it."""
        with interrupts_held(), self._futures:
            if future not in self._outstanding:
                return False
            del self._outstanding[future]
            return True

    def drawing_version(self, draw: Future[Draw]) -> int | None:
        with interrupts_held(), self._futures:
            ticket = self._outstanding.get(draw)
            return None if ticket is None or ticket.first is None else self._reported.get(ticket)

    def load(self, variables: Variables, version: int) -> None:
        if (build := self._build) is not None and self._server is None:
            def made() -> Server:
                # A copy of its own, as every later load copies its weights (`Server.reload`): the trainer
                # donates the arrays it hands over to its next update.
                owned = jax.tree.map(lambda leaf: jnp.array(leaf, copy=True), thaw(variables))
                return self._checked(build(owned, version), version)

            def built() -> bool:
                with interrupts_held_but() as let, self._futures:
                    if self._closed:
                        raise RuntimeError("the rollout server is closed")
                    # Another thread's load may have built the server by now, which takes these weights next.
                    if self._server is not None:
                        return False
                    # Built on every process before any takes its own: one whose build failed past the last
                    # vote in it would build again at the next load, beside a peer that reloads. `let` lets an
                    # interrupt in where one process builds alone, and none in a pool's shared hold.
                    self._served(agreed("a rollout server's first build", lambda: let(made)), version)
                    return True

            # The processes its weights lie on build it together, so each holds one or none does.
            with within(spanned(mesh_of(variables))):
                if together("a rollout server's first load", built):
                    return
        server, engine = self._server, self._engine
        assert server is not None
        # A version is the updates the run committed (`Snapshot.updates`), which a model that reads the
        # run's progress draws at (`Server.reload`).
        at = Progress(jnp.asarray(version, jnp.int32))
        progress = at if progressed(server.model, at) else None

        def named() -> None:
            self._version = version
            # Between two steps, the last one's draws read and every seated row to prefill again: a request
            # that has drawn nothing is drawn from these weights whole.
            with self._futures:
                self._reported.update({ticket: version for ticket in self._reported if ticket.first is None})

        def loading() -> None:
            with interrupts_held_but() as let, self._loading:
                let(lambda: server.reload(thaw(variables), progress, then=named))

        if engine is None:
            # A pooled server reloads on the run's thread, between the steps it takes there (`waited`), at
            # the same point of the run on every process, as one operation of theirs.
            with within(server.programs.processes):
                together("a rollout server's load", loading)
        else:
            engine.reload(loading)

    def waited(self, pending: Callable[[], Sequence[Future]]) -> None:
        """Return once `pending`, read afresh as draws finish, gives no future: as each finishes where an
        engine steps the server, and for a pooled server stepped with every process of its mesh, on the
        calling thread, until no process waits on one. Every process calls it at the same point of its run
        with the futures it waits on, none for a process that waits on nothing. Each round agrees whether
        any process's server holds work, which every process then steps (`Server.step`), and else waits
        for its own futures' work beside the server (a reward scored, an environment stepped) to finish one
        or to submit a draw. The steps run where the run's other programs run, in the same order on every
        process: a thread of their own would enter the mesh's collectives in another order on each, and
        its agreements interleave with the run's (ledger 4279). The rounds are one operation of the server's
        processes (`together`), each step's outcome agreed before the next (`agreed`): a step that fails on
        any, or an interrupt one takes in its own part of a round, as it waits or as they end, stops the
        server on every one, each request it holds and the draw it is for settled with the failure
        (`Server.fail`)."""
        server = self._server
        if server is None or not server.pooled:
            futures_waited(pending)
            return
        watched: set[Future] = set()

        def waiting() -> Sequence[Future]:
            live = pending()
            for future in live:
                if future not in watched:
                    watched.add(future)
                    future.add_done_callback(lambda _: self._woken.set())
            return live

        def word() -> dict[str, JSON]:
            return {"busy": server.busy, "waits": bool(waiting())}

        def stepped() -> None:
            server.step()
            server.wait_for_reads()

        def rounds() -> None:
            while True:
                # Cleared before the round reads its futures and its server, so a draw finished or submitted
                # after the read wakes the wait below.
                self._woken.clear()
                held, said = agreed_reads("rollout round", (let(word) for _ in range(1)), lambda held: held)
                words = [each for each in said if isinstance(each, dict)]
                assert held is not None and len(words) == len(said), "a round's word is read on every process"
                if not any(each["waits"] for each in words):
                    return
                if any(each["busy"] for each in words):
                    # Its outcome agreed before any process reads the next round: a step that fails on one
                    # process fails on every one (`agreed`).
                    agreed("rollout step", stepped)
                elif held["waits"]:
                    self._woken.wait()

        with interrupts_held_but() as let, within(server.programs.processes):
            try:
                together("rollout rounds", rounds)
            except BaseException as failure:
                self._failure = failure
                server.fail(failure)
                raise

    def close(self) -> None:
        """Stop after the step in progress; every draw still outstanding fails."""
        # Held from the close's mark until each draw is settled, which nothing else would settle past it, an
        # interrupt let in only as the engine's step in progress is waited for (`Engine.stop`).
        with interrupts_held():
            with self._futures:
                self._closed = True
            try:
                if self._engine is not None:
                    self._engine.stop()
            finally:
                with self._futures:
                    detached = list(self._outstanding)
                    self._outstanding.clear()
                cancelled = RuntimeError("the rollout server closed before this draw finished")
                for future in detached:
                    settled(future, cancelled)


def _served(variables: Variables, dtype: jnp.dtype) -> Variables:
    """Cast floating leaves to the serving dtype as a checkpoint stored at it holds them
    (`dew.interop.weights.Storage`): integer state as it is, and the leaves storage keeps at fp32 at least
    (a loop's residual reads, its routers' per-pass deltas, a delta net's `A_log` and `dt_bias`, a head's
    bias) kept so, as an engine loading that checkpoint serves them."""
    from dew.interop.weights import Storage

    storage = Storage(param_dtype=np.dtype(dtype))

    def cast(path: tuple[jax.tree_util.KeyEntry, ...], leaf):
        if not jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf
        target = storage.leaf(path, np.dtype(leaf.dtype))
        return leaf if np.dtype(leaf.dtype) == target else leaf.astype(target)

    return jax.tree_util.tree_map_with_path(cast, thaw(variables))


def _published(source: Pretrained, variables: Variables, dtype: jnp.dtype) -> Pretrained:
    """`source` holding `variables` in place of its own tree, its release written in the serving `dtype`
    (`Pretrained.export_dtype`), a tensor at a time, each cast on its devices and read home by the pool
    together inside `reading_home` as the writer reads it, so no host holds the whole tree (ledger 4370) and
    no device a second copy of a run; any other tree of a composite release's, the readout beside its
    backbone (`Pretrained.map_variables`), cast where it is placed. Every process of a pool exports it alike.
    The cast comes once the export has merged an adapter, whose base and factors rounded apart would round the
    sum twice, and holds a residual-read loop's own parameters apart, which its release writes in float32."""
    others = replace(source, variables={}).map_variables(lambda tree: _served(tree, dtype))
    return replace(others, variables=thaw(variables), export_dtype=dtype.name)


@dataclass(frozen=True)
class SafetensorsReload:
    """Publishes a policy version to engine replicas through safetensors on disk.

    `source.save` writes the weights, the derived config and the tokenizer
    files into `directory`, the directory every replica was launched on (a
    shared one when replicas span hosts). Floating-point leaves are cast to
    `dtype` first. The source's writers replace each file whole (`dew._files.replacing`) and
    publish a sharded index last, so no engine reads a half-written file. `engines` are the
    replicas' root URLs, not their `/v1` API URLs, and `timeout` bounds each
    HTTP call in seconds. The push fails if a call answers with any status
    but 200, or, for a call that reports its outcome, with a `success` that
    is not true. Both engines report some failures as a 200 with
    `{"success": false}`.

    For vLLM (`engine="vllm"`, v0.35.0, `VLLM_SERVER_DEV_MODE=1`), the push
    reloads the directory through `/collective_rpc` inside the publication
    lifecycle it shares with `NCCLPush`: every replica pauses with
    `mode=wait`, takes the weights, resets its prefix cache, sets the weight
    version and resumes, and a phase that fails on any replica stops the
    push before the next phase, leaving the paused replicas paused until a
    later push succeeds. In-flight draws therefore finish entirely on
    the old weights, and no cached prefix outlives them. For SGLang
    (`engine="sglang"`, v0.5.20), the push is one `/update_weights_from_disk`
    call, which waits for in-flight requests, holds new ones and flushes the
    radix cache. A failed SGLang load rolls back by re-reading the same
    directory.

    A failed push raises an error that names every replica that did not take
    the version. Every process of a pool calls the push: each runs the same
    writer over the served tree and every other tree the source writes beside
    it (a decision release's readout, `_published`), reading each tensor home
    together as it is written (`reading_home`), and process 0 alone writes the
    weights and publishes them; an agreement point raises a failure on every
    process, so the others do not hang at the next collective.
    """

    source: Pretrained
    directory: Path
    engines: tuple[str, ...]
    engine: EngineProvider
    dtype: str = "bfloat16"
    timeout: float = 600.0

    def __post_init__(self) -> None:
        if self.engine not in ENGINE_PROVIDERS:
            raise ValueError(f"engine must be one of {', '.join(ENGINE_PROVIDERS)}")

    def write(self, variables: Variables) -> None:
        """Write `variables` into `directory`, replacing each file atomically.

        Every process of a pool calls it, and an interrupt one takes ends it on every one of them or on none
        (`together`): one kept past its last agreement lands past its reading scope, whose failure would end
        a pool that wrote it whole.
        """
        from dew.interop.releases import pooled_destination

        published = _published(self.source, variables, jnp.dtype(self.dtype))
        publishes = jax.process_index() == 0
        # The pool's other processes read every tensor as the publisher does and write their small files to a
        # directory discarded, so none touches the live one the engine reads, every step of it agreed, the
        # write's among them (`pooled_destination`, as a saved run's export is).
        def written() -> None:
            with reading_home("weight export", writes=publishes):
                pooled_destination(self.directory, published.save, publishes=publishes)

        together("weight export", written)

    def __call__(self, variables: Variables, version: int) -> None:
        def published() -> None:
            # An interrupt one process takes as they write ends the push on every one there, before a replica
            # pauses or loads (row 21032).
            self.write(variables)
            _own_part("weight publication",
                      lambda: self._publish(version) if jax.process_index() == 0 else None)

        together("weight publication", published)

    def _publish(self, version: int) -> None:
        def reload(root: str) -> None:
            _post(root, "/collective_rpc", {"method": "reload_weights"}, self.timeout)

        def load(root: str) -> None:
            _post(root, "/update_weights_from_disk", {
                "model_path": str(Path(self.directory).resolve()), "flush_cache": True,
                "abort_all_requests": False, "weight_version": str(version)}, self.timeout, reports=True)

        if self.engine == "vllm":
            _vllm_publication(self.engines, version, self.timeout, lambda: _on_every(self.engines, reload))
        else:
            _refused(version, self.engines, _on_every(self.engines, load))


def _own_part[T](phase: str, operation: Callable[[], T]) -> T:
    """`operation` agreed by the pool (`agreed`), interrupts let in as it runs, within an operation of several
    rounds that holds them between (`together`): one landing in it is heard by every process there."""
    return agreed(phase, lambda: interrupts_let(operation))


def _on_every(engines: Sequence[str], call: Callable[[str], None]) -> dict[str, BaseException]:
    """Run `call` on every replica root at once, and return each failure by its replica."""
    with producing(max(1, len(engines)), "dew-weight-push") as begin:
        runs = {root: begin(functools.partial(call, root)) for root in engines}
    return {root: failure for root, run in runs.items() if (failure := run.exception()) is not None}


def _refused(version: int, engines: Sequence[str], failures: Mapping[str, BaseException]) -> None:
    """Raise an error naming every replica in `failures` that did not take `version`, if any."""
    if failures:
        raise RuntimeError(f"version {version} did not reach {len(failures)} of {len(engines)} replicas: "
                           + "; ".join(f"{root}: {failure}" for root, failure in failures.items()))


def _stamp_versions(engines: Sequence[str], version: int, timeout: float) -> None:
    """Establish the version of every replica before admitting its first draw."""
    def stamp(root: str) -> None:
        _post(root, "/update_weight_version", {"new_version": str(version)}, timeout, reports=True)

    _refused(version, engines, _on_every(engines, stamp))


def _vllm_publication(engines: Sequence[str], version: int, timeout: float,
                      deliver: Callable[[], Mapping[str, BaseException]], *, stamped: bool = False) -> None:
    """Publish `version` to vLLM replicas (v0.35.0, `VLLM_SERVER_DEV_MODE=1`) around a transport's `deliver`.

    Every replica pauses with `mode=wait`, so its in-flight draws finish on
    the old weights and no new one starts. `deliver` then loads the weights
    into every replica and returns the failures by replica. Each replica
    resets its prefix cache, takes the version through
    `/update_weight_version` unless the transport `stamped` it while
    delivering, and resumes. The reset and the stamp must answer
    `{"success": true}`, which vLLM withholds from one that did not happen.

    A phase that fails on any replica raises before the next phase starts,
    naming every replica it failed on. So no replica resumes on weights the
    others may not hold, and a replica the push paused stays paused until a
    later push succeeds.
    """
    def pause(root: str) -> None:
        _post(root, "/pause?mode=wait", None, timeout)

    def reset(root: str) -> None:
        _post(root, "/reset_prefix_cache", None, timeout, reports=True)

    def resume(root: str) -> None:
        _post(root, "/resume", None, timeout)

    _refused(version, engines, _on_every(engines, pause))
    _refused(version, engines, deliver())
    _refused(version, engines, _on_every(engines, reset))
    if not stamped:
        _stamp_versions(engines, version, timeout)
    _refused(version, engines, _on_every(engines, resume))


def _vllm_sleep(engines: Sequence[str], level: int, timeout: float) -> None:
    """Put every vLLM replica to sleep at `level` (1 offloads its weights to the host, 2 discards them), each
    once its own requests have ended (`mode=wait`)."""
    def sleep(root: str) -> None:
        _post(root, f"/sleep?level={level}&mode=wait", None, timeout)

    _refused(-1, engines, _on_every(engines, sleep))


def _vllm_wake(engines: Sequence[str], tags: Sequence[str], timeout: float) -> None:
    """Wake every vLLM replica's `tags` (`weights`, `kv_cache`)."""
    suffix = "?" + "&".join(f"tags={tag}" for tag in tags)

    def wake(root: str) -> None:
        _post(root, f"/wake_up{suffix}", None, timeout)

    _refused(-1, engines, _on_every(engines, wake))


def _vllm_set_loop_passes(engines: Sequence[str], passes: int, timeout: float) -> None:
    """Have every vLLM replica run a looped model's block `passes` times a request, its caches reset."""
    def switch(root: str) -> None:
        _post(root, "/set_loop_passes", {"num_passes": passes}, timeout, reports=True)

    _refused(-1, engines, _on_every(engines, switch))


def _authoritative_version(spans: object, tokens: int, expected: int, *, required: bool,
                           unstamped: bool) -> int:
    """The one weight version vLLM says drew a draw of `tokens` ids (`weight_versions`: spans covering
    `[0, tokens)` in order, each naming the version that drew it), refused where the spans leave an id
    uncovered, overlap, name two versions or another than the `expected` one the draw was sent under (where
    it names one, from zero). `expected` where vLLM states none and none is `required`."""
    if spans is None:
        if required:
            raise ValueError("vLLM returned no weight_versions; start it reporting a draw's weight version")
        return expected
    if not isinstance(spans, list) or not all(isinstance(span, Mapping) for span in spans):
        raise ValueError(f"vLLM returned malformed weight_versions: {spans!r}")
    if not spans:
        if tokens:
            raise ValueError(f"vLLM returned no weight_versions span for {tokens} drawn ids")
        return expected
    cursor, named = 0, set()
    for span in spans:
        start, end, version = span.get("start"), span.get("end"), span.get("version")
        if type(start) is not int or type(end) is not int or version is None:
            raise ValueError(f"malformed weight_versions span {span!r} in {spans!r}")
        if start != cursor or end <= start:
            raise ValueError(f"weight_versions spans {spans!r} leave or overlap the ids from {cursor}")
        cursor = end
        named.add(str(version))
    if cursor != tokens:
        raise ValueError(f"weight_versions spans {spans!r} end at id {cursor} of {tokens} drawn")
    if len(named) != 1:
        raise ValueError(f"one draw drawn by several weight versions: {spans!r}")
    (version,) = named
    # EngineCore starts at "default". It can name the declared launch
    # checkpoint only until a first publication, even at the same version.
    if unstamped and version == "default":
        return expected
    try:
        drawn = int(version)
    except ValueError as error:
        raise ValueError(f"vLLM named weight version {version!r}, no integer, in {spans!r}") from error
    if expected >= 0 and drawn != expected:
        raise ValueError(f"vLLM drew under weight version {drawn}, the draw sent under {expected}")
    return drawn


def _authoritative_passes(choice: Mapping[str, object], expected: int | None) -> int | None:
    """Keep the engine's actual count, checking it against the requested one."""
    returned = choice.get("loop_passes")
    if returned is None and expected is None:
        return None
    if type(returned) is not int or returned < 1 or (expected is not None and returned != expected):
        raise ValueError(f"vLLM drew at loop_passes={returned!r}, the draw sent for {expected}")
    return returned


class _Request:
    """One draw's HTTP request, which `abort` ends from any thread while its engine still draws it.

    A blocking client waits in its read until the engine answers, up to a
    whole budget later, and closing the client from another thread leaves
    that read waiting. So the request keeps a handle of its own on the
    connection (`traced`) and shuts the connection down there: the read fails
    at once, and the engine sees the disconnect and stops drawing. A request
    aborted before it connects ends as it connects. Its route calls `taken`
    once the engine has said it has the request, before it ends. It is sent
    for the `session` its draw goes on (`VLLMGenerateServer.submit`),
    and a looped model's count of `passes` the engine runs it at, None where
    neither is stated.
    """

    def __init__(self, taken: Callable[[_Request], None], *, session: str | None = None,
                 passes: int | None = None) -> None:
        self.taken = functools.partial(taken, self)
        self.session, self.passes = session, passes
        self.version: int | None = None
        self._holding = threading.Lock()
        self._connection: socket.socket | None = None
        self.aborted = False

    def __enter__(self) -> _Request:
        return self

    def __exit__(self, *_exc) -> None:
        self._hold(None)

    def traced(self, event: str, reported: Mapping[
            str, httpcore.NetworkStream | httpcore.Request | Exception | None]) -> None:
        """httpx's `trace` extension, called at each event of the request: keep the connection one opened."""
        import httpcore

        del event
        opened = reported.get("return_value")
        if isinstance(opened, httpcore.NetworkStream):
            connection = opened.get_extra_info("socket")
            self._hold(socket.fromfd(connection.fileno(), connection.family, connection.type))

    def abort(self) -> None:
        with interrupts_held(), self._holding:
            self.aborted = True
            self._shut()

    def _hold(self, connection: socket.socket | None) -> None:
        """Hold `connection` in place of the one held, which is let go."""
        with interrupts_held(), self._holding:
            earlier, self._connection = self._connection, connection
            if self.aborted:
                self._shut()
        if earlier is not None:
            earlier.close()

    def _shut(self) -> None:
        if self._connection is not None:
            # An engine that hung up first leaves no connection to shut down.
            with contextlib.suppress(OSError):
                self._connection.shutdown(socket.SHUT_RDWR)


class AbsentRoute(RuntimeError):
    """An engine answered that it serves no such route (404 or 405)."""


def _post(root: str, path: str, body: JSON, timeout: float, *, reports: bool = False,
          request: _Request | None = None, headers: Mapping[str, str] | None = None) -> httpx.Response:
    """POST `body` with `headers`, refusing any answer but 200 and, when the call `reports`, a `success` that
    is not true.

    An engine that cannot be reached, times out, or answers 5xx or 429 raises
    `InfrastructureError`, as a `request` aborted while it waits does; one
    that serves no such route raises `AbsentRoute`, and any other refusal
    RuntimeError.
    """
    import httpx

    route = path.split("?")[0]
    extensions = None if request is None else {"trace": request.traced}
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(root.rstrip("/") + path, json=body, headers=headers, extensions=extensions)
    except httpx.TransportError as error:
        raise InfrastructureError(f"{route} failed: {type(error).__name__}: {error}") from error
    if response.status_code >= 500 or response.status_code == 429:
        raise InfrastructureError(f"{route} answered {response.status_code}: {response.text}")
    if response.status_code in (404, 405):
        raise AbsentRoute(f"{route} answered {response.status_code}: {response.text}")
    if response.status_code != 200 or (reports and not _succeeded(response)):
        raise RuntimeError(f"{route} answered {response.status_code}: {response.text}")
    return response


def _succeeded(response: httpx.Response) -> bool:
    """Whether the answer is a JSON object whose `success` is true."""
    if not response.headers.get("content-type", "").startswith("application/json"):
        return False
    answer = response.json()
    return isinstance(answer, dict) and answer.get("success") is True


class WeightSync(Protocol):
    """Make the engines serve `variables` as policy `version`."""

    def __call__(self, variables: Variables, version: int) -> None: ...


class Publication:
    """Publishes weights to an engine fleet under a version, for use as a scheduler's `Publisher`.

    `load(variables, version)` pushes the weights, stamps the version, then
    updates `version`. `weights` does the push (`SafetensorsReload`, or any
    `WeightSync`). `stamp`, when set, labels later calls with a version, as
    a recording gateway does (`dew.interop.gateway.Gateway.stamp`). The stamp
    runs only after every replica serves the new version, because a gateway
    stamps a call when it arrives, and a stamp ahead of a replica would claim
    weights the call was not sampled from. A failed push or stamp raises and
    leaves `version` unchanged. The launch `version` is stamped when the
    version is first read, which a scheduler does before it submits a draw
    under it, so a gateway left at a higher version by an earlier run cannot
    mislabel this run's first calls, and constructing the publication touches
    no gateway. Every process calls `load` at one version, else each raises and
    `version` stays, and process 0 stamps.
    """

    def __init__(self, weights: WeightSync, *, version: int = 0, stamp: Callable[[int], None] | None = None):
        self._weights = weights
        self._stamp = stamp
        self._version = version
        # One lock orders the launch stamp against a load, so the gateway always ends at the version
        # the engines hold.
        self._published = threading.Lock()
        self._launch: int | None = version

    @property
    def version(self) -> int:
        with interrupts_held_but() as let, self._published:
            if self._launch is not None:
                let(functools.partial(self._stamped, self._launch))
                self._launch = None
            return self._version

    def load(self, variables: Variables, version: int) -> None:
        def pushed() -> None:
            self._weights(variables, version)
            self._stamped(version)

        def loaded() -> None:
            with interrupts_held_but() as let, self._published:
                agreed_same("version a publication loads", lambda: version)
                let(pushed)
                self._launch = None
                self._version = version

        together("a publication's load", loaded)

    def _stamped(self, version: int) -> None:
        stamp = self._stamp
        if stamp is not None:
            _own_part("version stamp", lambda: stamp(version) if jax.process_index() == 0 else None)


# The request field that makes each engine return the sampled ids themselves.
_RETURN_IDS: dict[EngineProvider, dict[str, JSON]] = {"vllm": {"return_tokens_as_token_ids": True},
                                           "sglang": {"return_token_ids": True}}


@runtime_checkable
class _Replicas(Protocol):
    """A weight push naming the engine replicas it reaches (`SafetensorsReload`, `NCCLPush`)."""

    engines: tuple[str, ...]


class _RequestServer:
    """The request pool, version and weight sync the HTTP rollout servers share.

    A draw's future stays pending until its request ends, so its caller can
    cancel it at any point: a draw still queued for a request thread is never
    sent, and one in flight ends (`_Request.abort`), its thread free for the
    next. A draw reports the version served as it is sent, not as it was
    queued, and no push overtakes it: `load` waits until the engine has each
    draw sent before it, and none is sent until the new weights serve; a load
    another thread begins meanwhile waits for that one's push to end. vLLM
    answers a draw once, as it ends, so a push waits for its draws in flight,
    as the engine's own pause does; SGLang streams one, which its first chunk
    says it has.

    A push that fails may leave some replicas on the new weights, some on the
    old and some paused, which no one version names. So the draws queued
    behind it, and every later one, fail with `InfrastructureError` until a
    push succeeds.

    A server whose engines run a looped model's block a stated count of
    passes (`passes`, `VLLMGenerateServer(loop_passes=True)`) takes a draw's
    `loop_passes`: a count other than the one they run switches them
    (`_switch_passes`) once no draw is outstanding, as a cohort of draws at
    one count ends before the next begins.
    """

    def __init__(self, sampling: Sampling, weights: WeightSync, version: int, workers: int, *,
                 passes: bool = False):
        if sampling.temperature == 0:
            raise ValueError("a rollout samples; greedy decoding gives every group member the same draw")
        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be a positive number of concurrent requests")
        if sampling.head:
            raise ValueError(f"Sampling(head={sampling.head}) records each draw's likeliest ids with their "
                             "filtered log-probabilities, which no remote engine's route returns for its own "
                             "sampler; serve the rollouts natively (NativeRolloutServer)")
        self._sampling = sampling
        self._weights = weights
        self._version = version
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dew-rollout-request")
        self._changed = threading.Condition()
        """Told as any of what follows changes, which it guards."""
        self._outstanding: dict[Future[Draw], _Request] = {}
        """Requests in submission order through their last network operation."""
        self._enqueue = threading.Lock()
        """Register and enqueue in one order so a waiter never occupies an earlier draw's worker."""
        self._sent: set[_Request] = set()
        """The requests sent whose engine has not said it has them."""
        self._pushing = False
        self._publishing = threading.Lock()
        """Held by the one load that pushes, from before it holds draws back until its version is served."""
        self._unserved: str | None = None
        """What failed the last push, None where it succeeded."""
        self._passes = passes
        self._running: int | None = None
        """The count last set on every replica. None means no confirmed count."""
        self._switching = False
        self._depth_changed = False
        self._launch: Callable[[], None] | None = None
        self._cohort: int | None = None
        """The scheduler's agreed depth, fixed for every turn of every admitted session."""

    @property
    def sampling(self) -> Sampling:
        return self._sampling

    @property
    def version(self) -> int:
        return self._version

    def _switch_passes(self, passes: int) -> None:
        """Have the engines run a looped model's block `passes` times a draw (`passes` servers only)."""
        raise NotImplementedError

    def _run_at(self, loop_passes: int | None) -> int | None:
        """Admit the requested count without waiting for an earlier cohort to drain."""
        if self._cohort is not None:
            if loop_passes is not None and loop_passes != self._cohort:
                raise ValueError(f"the current rollout runs {self._cohort} passes, got {loop_passes}")
            return self._cohort
        if loop_passes is None:
            if self._depth_changed or any(r.passes is not None for r in self._outstanding.values()):
                raise ValueError("after switching engine depth, give the full count for an unabridged draw")
            return None
        if not self._passes:
            raise ValueError(f"loop_passes={loop_passes} runs a looped model's block that many passes, which "
                             "this server's engines are not stated to switch; serve the rollouts natively "
                             "(NativeRolloutServer), or from engines that switch (VLLMGenerateServer's "
                             "loop_passes)")
        if type(loop_passes) is not int or loop_passes < 1:
            raise ValueError(f"loop_passes is a positive count of passes, got {loop_passes!r}")
        return loop_passes

    def _ready(self, future: Future[Draw], request: _Request) -> bool:
        """The first contiguous cohort can draw together. Later ones wait for
        all earlier requests, including any still disconnecting on cancellation.
        """
        if future.cancelled():
            return True
        if self._switching or self._pushing:
            return False
        for older in self._outstanding.values():
            if older is request:
                # A switch reaches every engine, so the sessions ended before it are let go first.
                return request.passes == self._running or not self._releases()
            if older.passes != request.passes:
                return False
        return False

    def _dispatch(self, future: Future[Draw], request: _Request) -> int:
        """Reserve the served version and any fleet change in submission order.
        Only the request worker waits or talks to engines. A publisher waits
        for this request to arrive before changing its version.
        """
        with interrupts_held(), self._changed:
            self._until(lambda: self._ready(future, request))
            if future.cancelled():
                raise CancelledError
            if self._unserved is not None:
                raise InfrastructureError("no version is served whole, the last push of weights having "
                                          f"failed: {self._unserved}")
            version = request.version = self._version
            self._sent.add(request)
            launch, passes = self._launch, request.passes
            if launch is None and self._running == passes:
                return version
            self._switching = True
        with self._switched(passes):
            if launch is not None:
                launch()
                self._launch = None
            if passes is not None and passes != self._running:
                self._switch_passes(passes)
        return version

    @contextlib.contextmanager
    def _switched(self, passes: int | None) -> Iterator[None]:
        """Complete a reserved switch. No following draw sees a partial fleet."""
        if passes is not None:
            # Even a failed switch can change a subset of the engines.
            # A later publication restores weights, never their depth.
            self._depth_changed = True
        try:
            yield
        except BaseException as error:
            with interrupts_held(), self._changed:
                if self._launch is not None:
                    self._unserved = f"{type(error).__name__}: {error}"
                self._running = self._cohort = None
            raise
        else:
            with interrupts_held(), self._changed:
                self._running = passes
        finally:
            with interrupts_held(), self._changed:
                self._switching = False
                self._told()

    def drain(self, timeout: float | None = None) -> None:
        """Wait until no draw is outstanding, each ended, failed or cancelled with its request, and every
        session ended so far is let go (`SessionServer.close_session`); TimeoutError past `timeout`
        seconds."""
        with interrupts_held(), self._changed:
            self._drained(timeout)

    def _unfinished(self) -> dict[str, int]:
        """What the server's engines still have to finish (`_drained`), counted by kind."""
        return {"rollout draws": len(self._outstanding), "sessions' releases": self._releases()}

    def _releases(self) -> int:
        """The sessions ended whose release some engine has still to answer: none, where none keeps one."""
        return 0

    def _drained(self, timeout: float | None) -> None:
        """`drain`, for a caller that holds `_changed`, which it takes no second time: the wait gives it back
        whole, so the draws it waits for end."""
        if not self._until(lambda: not any(self._unfinished().values()), timeout):
            left = " and ".join(f"{count} {kind}" for kind, count in self._unfinished().items() if count)
            raise TimeoutError(f"{left} outstanding after {timeout} s")

    def _until(self, ready: Callable[[], bool], timeout: float | None = None) -> bool:
        """Wait, holding `_changed` once, until `ready()` holds, or `timeout` seconds at most; whether it
        holds. Every block taking `_changed`, `_enqueue` or `_publishing` takes it with interrupts held, and
        the main thread lets one in here alone, as it waits (`condition_waited`): from Python 3.14 one landing
        past a lock's taking, before its block armed its release, left it taken, and the request workers,
        which take it to end their draws, waited on it for ever."""
        return condition_waited(self._changed, ready, timeout)

    def _told(self) -> None:
        """Wake every wait on `_changed`, holding it (`_until`)."""
        condition_told(self._changed)

    def after_rollout(self) -> None:
        """Told once a rollout's draws are admitted, before the step trains on them: nothing here
        (`VLLMGenerateServer(colocated_sleep=True)` puts its engines to sleep)."""

    def submit(self, prompt: Sequence[int], max_new_tokens: int, *, key: int | jax.Array,
               loop_passes: int | None = None) -> Future[Draw]:
        return self._queued(prompt, max_new_tokens, key=key, loop_passes=loop_passes)

    def _queued(self, prompt: Sequence[int], max_new_tokens: int, *, key: int | jax.Array,
                loop_passes: int | None, session: str | None = None) -> Future[Draw]:
        """`submit`'s draw, sent for `session` where the server's engines keep one's cache."""
        seed = key_seed(key)
        assert seed is not None
        ids, budget = _prompt(prompt), _budget(max_new_tokens)
        request = _Request(self._taken, session=session)
        future: Future[Draw] = Future()

        def drawn() -> Draw:
            try:
                version = self._dispatch(future, request)
                if future.cancelled():
                    raise CancelledError
                with request:
                    return self._draw(ids, budget, seed, version, request)
            finally:
                self._taken(request)

        def retired() -> None:
            with interrupts_held(), self._changed:
                self._outstanding.pop(future, None)
                self._told()

        @interrupts_held()
        def ended(sent: Future[Draw]) -> None:
            if sent.cancelled():
                future.cancel()
                future.set_running_or_notify_cancel()
            else:
                failure = sent.exception()
                settled(future, sent.result() if failure is None else failure)
            if future.cancelled():
                # A cancellation that interrupted a running request settled
                # its public future before the worker left the network.
                retired()

        @interrupts_held()
        def finished(done: Future[Draw]) -> None:
            if sending.done():
                retired()
            elif done.cancelled() and not sending.cancel():
                request.abort()
                with self._changed:
                    self._told()

        # Held from the draw's entry among those outstanding until what settles and retires it is in place.
        with interrupts_held():
            with self._enqueue:
                with self._changed:
                    request.passes = self._run_at(loop_passes)
                    self._outstanding[future] = request
                # The pool holds its own lock as it cancels the queued, each of
                # which takes the condition to retire.
                try:
                    sending = self._pool.submit(drawn)
                except RuntimeError:
                    retired()
                    raise
            future.add_done_callback(finished)
            sending.add_done_callback(ended)
        return future

    def _draw(self, prompt: tuple[int, ...], budget: int, seed: int, version: int, request: _Request) -> Draw:
        raise NotImplementedError

    def _taken(self, request: _Request) -> None:
        """The engine has `request`, or it ended: no push overtakes it."""
        with interrupts_held(), self._changed:
            self._sent.discard(request)
            self._told()

    def drawing_version(self, draw: Future[Draw]) -> int | None:
        with interrupts_held(), self._changed:
            request = self._outstanding.get(draw)
            return None if request is None else request.version

    def load(self, variables: Variables, version: int) -> None:
        together("a rollout engine's load", lambda: self._load(variables, version))

    def _load(self, variables: Variables, version: int) -> None:
        def sent() -> int:
            with self._changed:
                self._pushing = True
                self._until(lambda: not self._sent)
            return version

        # Interrupts let in as it waits and as it pushes; what the push came to is told whole, so draws go on.
        with interrupts_held_but() as let, self._publishing:
            try:
                # A pool's first process pushes for every one, whose draws its engines draw too: the version
                # each of them loads, or none, where threads of two processes met here with two.
                agreed_same("version a rollout engine loads", sent)
            except BaseException:
                self._pushed(self._version, self._unserved)
                raise
            try:
                let(lambda: self._publish(variables, version))
            except BaseException as failure:
                self._pushed(self._version, f"{type(failure).__name__}: {failure}")
                raise
            self._launch = None
            self._pushed(version, None)

    def _publish(self, variables: Variables, version: int) -> None:
        """One publication, with new draws held back until every replica is ready."""
        self._weights(variables, version)

    def _pushed(self, version: int, unserved: str | None) -> None:
        """A push ended, its engines serving `version`, or none whole for `unserved`: draws go on, or fail."""
        with interrupts_held(), self._changed:
            self._version, self._unserved, self._pushing = version, unserved, False
            self._told()

    def close(self) -> None:
        """Cancel every draw still outstanding, those in flight with the queued, and wait for each to end."""
        # Held but as it waits for the draws (`drain`), every one of them cancelled by then; past them no
        # worker has work, so the pool's end is short.
        with interrupts_held():
            self._pool.shutdown(wait=False, cancel_futures=True)
            with self._changed:
                outstanding = list(self._outstanding)
            for future in outstanding:
                future.cancel()
            self.drain()
            self._pool.shutdown(wait=True)


class OpenAIRolloutServer(_RequestServer):
    """Serves rollouts from the OpenAI-compatible completions endpoint of a vLLM or SGLang engine.

    Each submission is one completion request with token ids as the prompt.
    It includes the `Sampling` policy and a seed, and asks for one
    log-probability per sampled token and for the sampled ids themselves.
    Up to `workers` requests are in flight at once. The engine is
    `completion.provider`, which must be `vllm` or `sglang`.

    The reported log-probabilities are behavior likelihoods only for some
    policies. vLLM reports raw ones unless started with
    `--logprobs-mode processed_logprobs`; pass `processed_logprobs=True`
    when it is. vLLM returns a filtering policy's kept ids only on its token
    route, so use `VLLMGenerateServer` for a filtering policy. SGLang's
    `/v1/completions` reports the temperature-scaled distribution before its
    filters, so with SGLang any temperature works but no filter does, and
    `SGLANG_RETURN_ORIGINAL_LOGPROB` must stay unset. An SGLang draw streams,
    drawn as the policy without its EOS ids and cut at the first of them
    (`_streamed`). Both engines end a draw on the policy's stop strings
    themselves, matched on the text they decode, and return its ids through
    the one completing the string, but vLLM keeps a speculative block's ids
    past it (vllm/v1/engine/detokenizer.py:118-131 at v0.30.0). So a policy
    with stop strings takes `decode`, the policy's tokenizer's, and its draws
    are cut at the first id whose text completes one (`through_stop`). The
    constructor raises
    ValueError for the combinations these rules exclude, and for a
    temperature of zero. SGLang honors a seed only under
    `--enable-deterministic-inference`.

    A cancelled SGLang draw ends its stream at the next chunk. vLLM's
    completions route answers once, through the caller's client, so a
    cancelled draw there runs to its end; `VLLMGenerateServer` disconnects
    its own.

    With `routing=True`, every draw records vLLM's routed experts for
    routing replay (`dew.nn.protocols.Routes`); the engine must run with
    `--enable-return-routed-experts`.
    """

    def __init__(self, completion: OpenAICompletion, sampling: Sampling, weights: WeightSync, *,
                 version: int = 0, workers: int = 64, processed_logprobs: bool = False,
                 routing: bool = False, decode: Callable[[Sequence[int]], str] | None = None):
        engine = completion.provider
        if engine == "openai":
            raise ValueError(f"token rollouts need a provider of {', '.join(ENGINE_PROVIDERS)}: ids, seeds "
                             "and EOS controls are engine request fields")
        if engine == "vllm" and replace(sampling, temperature=1.0).transforms():
            raise ValueError("a filtering Sampling trains on the kept ids of every draw, which vLLM returns "
                             "only on its token route; use VLLMGenerateServer")
        if engine == "vllm" and sampling.transforms() and not processed_logprobs:
            raise ValueError(
                "vLLM reports raw log-probabilities by default, which are not the behavior likelihoods "
                "of a transforming Sampling; start it with --logprobs-mode processed_logprobs and pass "
                "processed_logprobs=True, or sample at temperature one without filters")
        if engine == "sglang" and processed_logprobs:
            raise ValueError("processed_logprobs names a vLLM mode; SGLang's completions route has none")
        if engine == "sglang" and replace(sampling, temperature=1.0).transforms():
            raise ValueError(
                "SGLang's /v1/completions reports log-probabilities before top-k, top-p and min-p, "
                "which are not the behavior likelihoods of a filtering Sampling, and has no field "
                "for the filtered ones (native /generate's return_sampling_mask does); "
                "sample without filters"
            )
        if routing and engine != "vllm":
            raise ValueError(
                "routing reads vLLM's per-choice routed_experts (--enable-return-routed-experts)"
            )
        if sampling.stop and decode is None:
            raise ValueError("a stop string ends a draw where its decoded text completes it; pass "
                             "decode=, the policy's tokenizer's, to find that id")
        super().__init__(sampling, weights, version, workers)
        self._completion = completion
        self._return_ids = _RETURN_IDS[engine]
        self._routing = routing
        self._decode = decode

    def _draw(self, prompt: tuple[int, ...], budget: int, seed: int, version: int, request: _Request) -> Draw:
        import openai

        try:
            if self._completion.provider == "sglang":
                return self._streamed(prompt, budget, seed, version, request)
            completion = self._completion(
                [list(prompt)],
                budget,
                key=seed,
                sampling=replace(self._sampling, stop=()),
                logprobs=0,
                extra_body=self._return_ids,
                **self._strings(),
            )
        except (openai.APIConnectionError, openai.InternalServerError, openai.RateLimitError) as error:
            # Unreachable, timed out, or 5xx or 429 after the client's own retries.
            raise InfrastructureError(f"the completion failed: {type(error).__name__}: {error}") from error
        tokens, probabilities = completion.tokens[0], completion.log_probs[0]
        if tokens is None or probabilities is None:
            raise ValueError(f"the engine reported no sampled token ids; is it {self._completion.provider}?")
        (answer,) = completion.responses
        assert isinstance(answer, openai.types.Completion)
        (choice,) = answer.choices
        matched = matched_stop(choice.to_dict())
        return _drawn(prompt, tokens, probabilities, version, self._sampling, budget,
                      completion.finish_reasons[0], matched, decode=self._decode,
                      routed=completion.routed_experts[0] if completion.routed_experts else None,
                      routing=self._routing)

    def _strings(self) -> dict[str, JSON]:
        """The request field that ends a draw on the policy's stop strings, which the engine matches on
        the text it decodes. Dew's text completions refuse `Sampling.stop`, since the engine cuts the
        string from the text it returns; a rollout reads the ids, which run through it."""
        return {"stop": list(self._sampling.stop)} if self._sampling.stop else {}

    def _streamed(self, prompt: tuple[int, ...], budget: int, seed: int, version: int,
                  request: _Request) -> Draw:
        """One SGLang draw, streamed, and cut at the policy's first EOS id.

        SGLang ends a request that names stop ids on its model's EOS ids as
        well, and its one field that turns those off, `ignore_eos`, turns off
        the named stops too (sglang/srt/managers/schedule_batch.py:1707-1729
        at v0.5.20). So the policy is drawn as one without EOS ids, which ends
        on its budget or a stop string, and the draw is cut where the policy
        stops: the same distribution, since no later id shapes an earlier one.
        `ignore_eos` leaves the stop strings to end the request
        (`_check_str_based_finish`, beside the token check it skips, at
        v0.5.20). The draw is streamed so that closing the stream at the stop
        ends the request there, rather than when the budget runs out: SGLang
        aborts a request whose client disconnects.
        """
        import openai

        stops = self._sampling.stops
        tokens: list[int] = []
        probabilities: list[float] = []
        reason: str | None = None
        matched: str | int | None = None
        ended: int | None = None
        unstopped = replace(self._sampling, eos_token_ids=None, stop=())
        with self._completion.stream([list(prompt)], budget, key=seed, sampling=unstopped, logprobs=0,
                                     extra_body=self._return_ids, **self._strings()) as chunks:
            for chunk in _engine_chunks(chunks, openai.APIError):
                request.taken()
                if request.aborted:
                    raise CancelledError
                # A chunk's ids may run ahead of its log-probabilities (SGLang slices the two apart),
                # so each is read whole and they are matched by position.
                for entry in chunk.choices:
                    choice = entry.to_dict()
                    ids, reported = listed_ids(choice), reported_log_probs(choice)
                    if ids is None:
                        raise ValueError("SGLang streamed no sampled token ids; is return_token_ids set?")
                    if ended is None:
                        stopped = next((index for index, token in enumerate(ids) if token in stops), None)
                        ended = None if stopped is None else len(tokens) + stopped
                    tokens.extend(ids)
                    probabilities.extend(() if reported is None else reported[1])
                    reason = entry.finish_reason or reason
                    reported_stop = matched_stop(choice)
                    matched = matched if reported_stop is None else reported_stop
                if ended is not None and len(probabilities) > ended:
                    break
        return _drawn(prompt, tokens, probabilities, version, self._sampling, budget, reason, matched,
                      ended=ended, decode=self._decode)


def _finished(reason: str | None, matched: str | int | None, tokens: Sequence[int], budget: int,
              sampling: Sampling) -> bool:
    """Whether an engine's draw of `tokens` terminated, read from its finish reason and the stop it says
    matched (vLLM's `stop_reason`, SGLang's `matched_stop`): a stopped draw ends on an EOS id of the
    policy or on one of its stop strings, and a draw that did not stop ran to its budget."""
    if reason == "length" and len(tokens) == budget:
        return False
    if reason == "stop" and ((tokens and tokens[-1] in sampling.stops) or matched in sampling.stop):
        return True
    raise ValueError(f"finish reason {reason!r}, matching {matched!r}, disagrees with {len(tokens)} drawn "
                     f"ids ending {list(tokens[-1:])} under a budget of {budget}")


def _drawn(prompt: tuple[int, ...], tokens: Sequence[int], probabilities: Sequence[float],
           version: int, sampling: Sampling, budget: int, reason: str | None, matched: str | int | None, *,
           ended: int | None = None, decode: Callable[[Sequence[int]], str] | None = None,
           routed=None, routing: bool = False, support: tuple[tuple[int, ...], ...] | None = None,
           loop_passes: int | None = None) -> Draw:
    """Apply the engine stop or a streamed EOS to the entire action, including its replay data; drawn at a
    looped model's `loop_passes` where stated."""
    terminated = ended is not None or _finished(reason, matched, tokens, budget, sampling)
    if routing and routed is None:
        raise ValueError("vLLM returned no routed_experts; start it with --enable-return-routed-experts")
    if ended is None and terminated and matched in sampling.stop and decode is not None:
        ended = through_stop(tokens, decode, sampling.stop) - 1
    if ended is not None:
        kept = ended + 1
        tokens, probabilities = tokens[:kept], probabilities[:kept]
        routed = None if routed is None else routed[:len(prompt) + kept - 1]
        support = None if support is None else support[:kept]
    return Draw(prompt, tuple(tokens), tuple(probabilities), "stop" if terminated else "length", version,
                routed_experts=routed if routing else None, support=support,
                loop_passes=loop_passes).checked(sampling)


def _engine_chunks[Chunk](chunks: Iterable[Chunk], failure: type[Exception]) -> Iterator[Chunk]:
    """`chunks` as a stream yields them; a `failure` while it streams (its connection dropped, or
    the engine's error event, which SGLang sends for an abort, a timeout or an out-of-memory) is
    an infrastructure failure."""
    try:
        yield from chunks
    except failure as error:
        raise InfrastructureError(f"the stream failed: {type(error).__name__}: {error}") from error


class VLLMGenerateServer(_RequestServer):
    """Serves rollouts from vLLM's token route, `POST /inference/v1/generate`.

    This is the one vLLM route that returns, beside the sampled ids and
    their likelihoods, the ids the sampler kept for each of them
    (`GenerateResponseChoice.sampling_mask`). So a top-k or top-p policy
    trains on its recorded support (`support_log_probs`). Start the engine
    with:

    - `--enable-scale-out` (or `--tokens-only`);
    - `--return-sampling-mask`, which needs Model Runner V2 and no
      speculative decoding;
    - `--logprobs-mode processed_logprobs`, so the reported likelihoods are
      the filtered ones;
    - `--enable-return-routed-experts` when `routing` is set.

    vLLM builds the mask only under a finite top-k, so a `Sampling` without
    `top_k` raises ValueError. The route draws under temperature, top-k,
    top-p and min-p alone, so a `Sampling` that sets a repetition, presence
    or frequency penalty, `no_repeat_ngram_size`, `min_new_tokens`,
    `typical_p` or `stop` raises ValueError too.

    Cancelling a draw's future disconnects its request. vLLM then aborts it,
    so a weight push, which waits for the draws in flight, waits for no draw
    its caller gave up.

    `base_url` names one replica, or several: a draw submitted for a session
    (`submit`'s `session_id`) goes to the one its name hashes to, whose cache
    keeps the session's blocks until `close_session`, any other to each in turn.
    The fleet's control calls (a pass count's switch, sleep, wake, a
    session's release) reach every replica: `control_engines`, else those the
    weights push reaches (`SafetensorsReload.engines`, `NCCLPush.engines`),
    else `base_url`'s. With `loop_passes`, a looped model's draws take their
    `loop_passes`, its replicas switched to a count between cohorts
    (`/set_loop_passes`), and each draw's answer must state the count it ran.
    With `require_version`, each draw's answer must state the one weight
    version that drew it (`weight_versions`), the one it was sent under;
    a stated one is checked wherever given. A token-only service needs no
    dev routes: one without `/close_session` still draws a session on its one
    replica, and ends it by its own eviction. Its initial `default` spans name the launch checkpoint until
    the first push. Version stamping, pass switching, explicit controls and
    replica weight pushes use vLLM's RL routes (VLLM_SERVER_DEV_MODE=1).
    With `colocated_sleep`, its
    replicas sleep at `sleep_level` once a rollout's draws are admitted
    (`after_rollout`), freeing their GPUs to the training step beside them,
    and wake as the next weights are pushed, their weights before the push
    and their cache after it: for a run that draws nothing between a
    rollout and the next push.
    """

    def __init__(self, base_url: str | Sequence[str], sampling: Sampling, weights: WeightSync, *,
                 version: int = 0, workers: int = 64, routing: bool = False, timeout: float = 600.0,
                 require_version: bool = False, loop_passes: bool = False,
                 control_engines: Sequence[str] = (), colocated_sleep: bool = False, sleep_level: int = 1):
        if sampling.top_k is None:
            raise ValueError("vLLM returns a sampling mask only under a finite top-k")
        unmatched = sampling.active(UNMATCHED)
        if unmatched:
            raise ValueError(f"the token route draws under temperature, top-k, top-p and min-p alone; "
                             f"{unmatched} would neither shape its draws nor be recorded with them")
        if sleep_level not in (1, 2):
            raise ValueError(f"vLLM sleeps at level 1 or 2, got {sleep_level!r}")
        roots = tuple(url.rstrip("/") for url in ((base_url,) if isinstance(base_url, str) else base_url))
        if not roots or not all(roots):
            raise ValueError(f"base_url names one engine or more, got {base_url!r}")
        super().__init__(sampling, weights, version, workers, passes=loop_passes)
        self._roots = roots
        self._turn = itertools.count()
        self._routing = routing
        self._timeout = timeout
        self._require_version = require_version
        replicas = tuple(control_engines) or (weights.engines if isinstance(weights, _Replicas) else ())
        self._control = tuple(root.rstrip("/") for root in (replicas or roots))
        self._releasing = self._control
        """The replicas a session's release reaches: all but those that answered it has no such route."""
        self._ended: deque[str] = deque()
        """The sessions ended and not yet let go on every replica, in order (`close_session`)."""
        self._letting_go = False
        """Whether a thread is letting go of them (`_let_go`)."""
        self._launch_agreed = False
        controlled = replicas or require_version or loop_passes or colocated_sleep
        self._unstamped = version >= 0 and not controlled
        if version >= 0 and controlled:
            self._launch = functools.partial(_stamp_versions, self._control, version, timeout)
        self._colocated_sleep, self._sleep_level = colocated_sleep, sleep_level
        self._sleeping = False

    def launched(self) -> None:
        """Stamp the launch weights once across all data shares. A load
        already stamped its own version, so this only runs when a scheduler
        starts from the very checkpoint its replicas already serve.
        """
        def stamped() -> int:
            # An individual process may already have warmed up its server.
            # That local draw cannot decide who joins the agreement.
            if jax.process_index() == 0 and self._launch is not None:
                self._launch()
            return self._version

        def launching() -> None:
            with interrupts_held(), self._publishing:
                if not self._launch_agreed:
                    agreed_same("stamp rollout launch", lambda: interrupts_let(stamped))
                    self._launch = None
                    self._launch_agreed = True

        together("the rollout launch's stamp", launching)

    def _root(self, session: str | None) -> str:
        """The replica a draw of `session` is sent to: its name's 4-byte BLAKE2b digest, little-endian, modulo
        the replicas, every draw of it the same one's, as the earlier server placed a session, so a run's
        sessions keep their replicas across it; each in turn where it states none."""
        if session is None:
            return self._roots[next(self._turn) % len(self._roots)]
        hashed = hashlib.blake2b(session.encode("utf-8"), digest_size=4).digest()
        return self._roots[int.from_bytes(hashed, "little") % len(self._roots)]

    def _switch_passes(self, passes: int) -> None:
        _vllm_set_loop_passes(self._control, passes, self._timeout)

    @property
    def switches_passes(self) -> bool:
        """Whether each scheduler cohort sets a single depth across the engines."""
        return self._passes

    def cohort(self, passes: int, sessions: Callable[[], None]) -> None:
        """Switch once on behalf of all data shares. Each finishes its earlier
        sessions, including turns still running tools, before any engine switches.
        Request workers never enter a process collective.
        """
        def switched() -> None:
            agreed_same("rollout cohort depth", lambda: (passes, self._cohort))
            if self._cohort == passes:
                return
            _own_part("finish previous rollout sessions", sessions)
            with interrupts_held(), self._publishing:
                with self._changed:
                    agreed("drain previous rollout draws", lambda: self._drained(self._timeout))
                    self._cohort = passes
                    self._switching = True
                with self._switched(passes):
                    _own_part("set rollout cohort depth", lambda: self._switch_passes(passes)
                              if jax.process_index() == 0 else None)

        together("a rollout cohort's depth", switched)

    def _publish(self, variables: Variables, version: int) -> None:
        # A draw may proceed only after both the push and the KV cache wakeup.
        if self._sleeping:
            _own_part("vllm wake weights", lambda: _vllm_wake(self._control, ("weights",), self._timeout)
                      if jax.process_index() == 0 else None)
        super()._publish(variables, version)
        self._unstamped = False
        if self._sleeping:
            _own_part("vllm wake cache", lambda: _vllm_wake(self._control, ("kv_cache",), self._timeout)
                      if jax.process_index() == 0 else None)
            self._sleeping = False

    def after_rollout(self, sessions: Callable[[], None] | None = None) -> None:
        if self._colocated_sleep:
            together("the rollout engines' sleep", lambda: self._asleep(sessions))

    def _asleep(self, sessions: Callable[[], None] | None) -> None:
        if sessions is not None:
            _own_part("finish rollout sessions before sleep", sessions)
        with interrupts_held(), self._publishing, self._changed:
            if self._sleeping:
                return
            agreed("drain rollout draws before sleep", lambda: self._drained(self._timeout))
            # No version is available during sleep. The next acquisition must
            # publish even when its ordinary synchronization interval is longer.
            self._sleeping = True
            self._version = -1
            self._unserved = "the rollout engines are asleep"
            _own_part("vllm sleep", lambda: _vllm_sleep(self._control, self._sleep_level, self._timeout)
                      if jax.process_index() == 0 else None)

    def submit(self, prompt: Sequence[int], max_new_tokens: int, *, key: int | jax.Array,
               loop_passes: int | None = None, session_id: str | None = None) -> Future[Draw]:
        """`RolloutServer.submit`, each draw of the session `session_id` sent to one replica and named to it
        (`X-Session-Id`), whose cache then holds the session's earlier turns."""
        return self._queued(prompt, max_new_tokens, key=key, loop_passes=loop_passes,
                            session=None if session_id is None else _session(session_id))

    def close_session(self, session_id: str) -> None:
        """Have every replica release what it keeps for session `session_id`: its idle blocks and its host
        cache's. One thread tells them, session after session, and this returns at once: `drain`, a
        cohort's switch and the engines' sleep wait for every session ended before them, as for the draws. A
        replica started without vLLM's RL routes (`VLLM_SERVER_DEV_MODE=1`) has none to release it by: it is
        asked once, which is logged, and its own eviction ends each session there. One that cannot be told is
        logged, and keeps those blocks until it evicts them."""
        named = _session(session_id)
        with interrupts_held(), self._changed:
            self._ended.append(named)
            if not self._letting_go:
                self._letting_go = True
                threading.Thread(target=self._let_go, name="dew-session-release").start()

    def _releases(self) -> int:
        return len(self._ended)

    def _let_go(self) -> None:
        """Release every session ended (`_ended`) in turn, until none is left."""
        while True:
            with interrupts_held(), self._changed:
                if not self._ended:
                    self._letting_go = False
                    return
                named = self._ended[0]
            try:
                self._released(named)
            except Exception as error:  # No caller is left to raise it to, and the next session's turn comes.
                _log.warning("%s: %s", type(error).__name__, str(error))
            finally:
                with interrupts_held(), self._changed:
                    self._ended.popleft()
                    self._told()

    def _released(self, named: str) -> None:
        """Release session `named` on every replica that has the route (`close_session`)."""
        if not self._releasing:
            return

        def close(root: str) -> None:
            _post(root, "/close_session", {"session_id": named}, self._timeout, reports=True)

        failures = _on_every(self._releasing, close)
        without = [root for root, failure in failures.items() if isinstance(failure, AbsentRoute)]
        if without:
            self._releasing = tuple(root for root in self._releasing if root not in without)
            _log.info("%s answered no /close_session, one of vLLM's RL routes (VLLM_SERVER_DEV_MODE=1): each "
                      "session's blocks there end by the engine's own eviction", ", ".join(without))
        failed = {root: failure for root, failure in failures.items() if root not in without}
        if failed:
            raise InfrastructureError(f"session {named} was not released on {len(failed)} of "
                                      f"{len(self._control)} replicas: "
                                      + "; ".join(f"{root}: {failure}" for root, failure in failed.items()))

    def _draw(self, prompt: tuple[int, ...], budget: int, seed: int, version: int, request: _Request) -> Draw:
        sampling = self._sampling
        parameters: dict[str, JSON] = {"temperature": sampling.temperature, "top_p": sampling.top_p,
                                       "top_k": sampling.top_k, "min_p": sampling.min_p,
                                       "max_tokens": budget, "seed": seed, "logprobs": 0,
                                       **_engine_stops(sampling, "vllm")}
        response = _post(self._root(request.session), "/inference/v1/generate",
                         {"token_ids": list(prompt), "sampling_params": parameters}, self._timeout,
                         request=request,
                         headers=None if request.session is None else {"X-Session-Id": request.session})
        (choice,) = response.json()["choices"]
        tokens = tuple(int(token) for token in choice["token_ids"])
        probabilities = _sampled_log_probs(tokens, choice["logprobs"]["content"])
        drawn_by = _authoritative_version(choice.get("weight_versions"), len(tokens), version,
                                          required=self._require_version, unstamped=self._unstamped)
        passes = _authoritative_passes(choice, request.passes)
        # vLLM defines sampling_mask in entrypoints/scale_out/token_in_token_out (at 1c0eee9).
        mask = choice.get("sampling_mask")
        if mask is None:
            raise ValueError("vLLM returned no sampling_mask; start it with --return-sampling-mask")
        routed = choice.get("routed_experts")
        return _drawn(prompt, tokens, probabilities, drawn_by, sampling, budget,
                      choice["finish_reason"], matched_stop(choice),
                      routed=None if routed is None else decode_routed_experts(routed), routing=self._routing,
                      support=tuple(tuple(kept) for kept in mask), loop_passes=passes)


def _sampled_log_probs(tokens: tuple[int, ...], entries: Sequence[Mapping]) -> tuple[float, ...]:
    """Each drawn id's log-probability as vLLM's token route reports it, one entry an id: refused where the
    entries are another count, one names another id than the one drawn, or holds none, a non-finite one or
    vLLM's stand-in for one it lost (-9999), which no likelihood the sampler drew from is."""
    if len(entries) != len(tokens):
        raise ValueError(f"vLLM returned {len(entries)} log-probabilities for {len(tokens)} drawn ids")
    found = []
    for place, (token, entry) in enumerate(zip(tokens, entries, strict=True)):
        named, value = entry.get("token_id"), entry.get("logprob")
        if named is not None and int(named) != token:
            raise ValueError(f"vLLM's log-probability {place} is of id {named!r}, the draw's id {token}")
        if value is None or not math.isfinite(float(value)) or float(value) <= -9999.0:
            raise ValueError(f"vLLM returned log-probability {value!r} for drawn id {place}")
        found.append(float(value))
    return tuple(found)
