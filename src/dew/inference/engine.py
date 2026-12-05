"""What every serving kind shares, and the engine that serves kinds together.

A serving kind (`Kind`) admits the requests waiting for it within its own bounds, runs them with one
device call a `step`, and settles their futures: `dew.inference.serving.Server` is autoregressive
generation's kind, a slot scheduler over a resident cache, and `dew.inference.scoring.ScoringServer`
scoring's, one forward a batch, which a text-to-image task's walks are served by too
(`TextToImage.scoring`). A kind of block or masked generation joins as one more. Each holds its
weights resident on its mesh (`dew.inference.tasks.resident`), reloads new weights through
`normalized` and `reloaded`, and answers each request through a `Timed` future that `settled`
completes. `Engine` serves kinds from one thread, a bounded step of each busy kind a turn, so none
starves another.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np

from dew._coordination import stop_at_exit
from dew.batch import Variables


class Timed[T](Future[T]):
    """A request's future, with when it was submitted, admitted to a step and finished, in
    `time.perf_counter` seconds; `admitted` and `finished` are None until they happen."""

    def __init__(self) -> None:
        super().__init__()
        self.submitted = time.perf_counter()
        self.admitted: float | None = None
        self.finished: float | None = None


def settled[T](future: Future[T], outcome: T | BaseException) -> None:
    """Complete `future` with `outcome`, a result or an error, unless its caller cancelled it first.

    A future its owner claimed (`set_running_or_notify_cancel`) can no
    longer be cancelled; one still pending is claimed here.
    """
    if not future.running() and not future.set_running_or_notify_cancel():
        return
    if isinstance(outcome, BaseException):
        future.set_exception(outcome)
    else:
        future.set_result(outcome)


def normalized(variables: Variables, source: list) -> Variables:
    """`variables` checked against the served tree's leaves `source` (`tree_flatten_with_path` of
    their shapes): the tree must match leaf for leaf in path and shape, and a leaf that is not floating
    point must match its dtype too, so the compiled programs keep running without a recompile. Each leaf
    is cast to the served dtype where it is, a host leaf on the host and a device array on its devices:
    nothing is placed here, `reloaded` placing each leaf once, on the served placement (row 10799)."""
    # A frozen and a plain mapping flatten to different tree structures but
    # the same leaf paths, so the paths are what must match.
    incoming, incoming_structure = jax.tree_util.tree_flatten_with_path(variables)
    if [path for path, _ in incoming] != [path for path, _ in source]:
        raise ValueError("reloaded variables must have the served tree structure")
    for (_, new), (_, old) in zip(incoming, source, strict=True):
        kind, served_kind = jnp.result_type(new), old.dtype
        if np.shape(new) != np.shape(old) or (kind != served_kind and not (
                jnp.issubdtype(kind, jnp.floating) and jnp.issubdtype(served_kind, jnp.floating))):
            raise ValueError(
                f"a reloaded leaf is {kind}{list(np.shape(new))}, "
                f"the served leaf {served_kind}{list(np.shape(old))}")
    return jax.tree.unflatten(
        incoming_structure, [jnp.asarray(new, dtype=old.dtype) if isinstance(new, jax.Array)
                             else np.asarray(new, dtype=old.dtype)
                             for (_, new), (_, old) in zip(incoming, source, strict=True)])


def _plain(tree: Mapping[str, object]) -> Mapping[str, object]:
    """`tree` with each mapping a plain dict, a frozen one's and a plain one's nodes alike, every other node
    and leaf as it is (`reloaded`)."""
    return {key: _plain(value) if isinstance(value, Mapping) else value for key, value in tree.items()}


def reloaded(incoming: Variables, served: Variables, *, borrowed: bool = False) -> Variables:
    """`incoming`, a tree of `served`'s leaves (`normalized`), copied onto `served`'s placement and
    dtypes, so the caller may donate its buffers right after: `served` its arrays, or their shapes, dtypes
    and placements alone (`jax.ShapeDtypeStruct`, a released server's, `Server.release`). `borrowed`, each
    leaf is placed and cast with no copy of its own, an array already on that placement and in that dtype
    taken as it is: the caller holds the tree unchanged while it is served (`Server.reload`). Refused,
    before any leaf is copied, where `incoming`'s nodes are not `served`'s, a frozen and a plain mapping
    alike: a node's static fields hold what its leaves are (a packed matrix's `form`, the encoder that
    packed its words, `dew.nn.kernels.formats.NvFp4`), so leaves rebuilt into `served`'s nodes would be
    read by another node's fields."""
    if jax.tree.structure(_plain(incoming)) != jax.tree.structure(_plain(served)):
        raise ValueError("reloaded variables must have the served tree's nodes, their static fields (a "
                         "packed matrix's form) among them")
    leaves = []
    incoming_leaves, _ = jax.tree_util.tree_flatten_with_path(incoming)
    served_leaves, structure = jax.tree_util.tree_flatten_with_path(served)
    for (_, new), (_, old) in zip(incoming_leaves, served_leaves, strict=True):
        served_kind = old.dtype if isinstance(old, jax.ShapeDtypeStruct) else jnp.result_type(old)
        placement = old.sharding if isinstance(old, (jax.Array, jax.ShapeDtypeStruct)) else None
        if not isinstance(new, jax.Array):
            # A host leaf placed once, from a buffer of its own unless borrowed: a placement on a CPU may
            # alias the host array it is given, which the caller may change after the reload.
            host = np.array(new, dtype=served_kind, copy=None if borrowed else True)
            leaves.append(jax.device_put(host, placement))
            continue
        # A placement can alias a shard of the caller's array; the copy
        # owns its buffer whatever the caller donates next, unless borrowed.
        placed = jax.device_put(new, placement)
        leaves.append(jnp.asarray(placed, dtype=served_kind) if borrowed
                      else jnp.array(placed, dtype=served_kind, copy=True))
    return jax.tree.unflatten(structure, leaves)


class Waiting[T]:
    """A kind's waiting requests, oldest first, and the failure that stopped it: a submission appends
    unless the kind failed, and a failure sweeps what waits, under one lock, so no request queues past
    the sweep unsettled. A step takes from the left while a submission appends on the right, so a
    submitting thread never waits for a step (a deque's append and popleft are atomic)."""

    def __init__(self, stopped: str) -> None:
        self.queue: deque[T] = deque()
        self.failure: BaseException | None = None
        self._stopped = stopped
        self._lock = threading.Lock()

    def append(self, request: T) -> None:
        """Queue `request`; refused once the kind failed."""
        with self._lock:
            self.check()
            self.queue.append(request)

    def check(self) -> None:
        """Refuse a submission or a step once the kind failed, naming the failure."""
        if self.failure is not None:
            raise RuntimeError(self._stopped) from self.failure

    def failed(self, failure: BaseException, *held: T) -> list[T]:
        """Record `failure` and return every request it settles, `held` (those a step took) and those
        waiting, each once, the queue left empty."""
        with self._lock:
            self.failure = failure
            # Each once by identity: a request taken into a step may wait for the rest of its rows too.
            waiting = list({id(request): request for request in (*held, *self.queue)}.values())
            self.queue.clear()
        return waiting


class Kind(Protocol):
    """One serving kind, as `Engine` drives it."""

    arrived: Callable[[], None]
    """Called after each submission, so an engine waiting for work wakes to it."""

    pooled: bool
    """Whether its steps span several processes, which step it together (`dew.inference.Server.run`); an
    engine steps a kind of one process, as only that process's submissions wake it."""

    @property
    def busy(self) -> bool:
        """Whether a request waits for, or runs in, a step."""
        ...

    def step(self) -> None:
        """One bounded device call: admit what fits, run it, settle what finished."""
        ...

    def fail(self, failure: BaseException) -> None:
        """Stop after `failure`: every waiting and running request settles with it."""
        ...


class Engine:
    """Serves `kinds` from one thread of its own between `start` and `close`: each turn, every busy
    kind takes one step, so a kind's long queue never starves another's; with none busy the thread
    waits for a submission. A step that fails stops every kind, each request settled with the
    failure, as one device's failure is every kind's.

    A request's callback runs on the serving thread, inside its kind's step, and may `reload` or
    `close` from there. A program that ends without `close` stops the thread after the step in
    progress (`dew._coordination.stop_at_exit`)."""

    def __init__(self, *kinds: Kind, name: str = "serving-engine") -> None:
        if not kinds:
            raise ValueError("an engine serves one kind or more")
        if any(kind.pooled for kind in kinds):
            raise ValueError("an engine steps kinds of one process; a server whose mesh spans several is "
                             "stepped on each of them together, by its own run")
        self.kinds = kinds
        self.name = name
        self._arrived = threading.Event()
        # Reentrant, so a request's callback may reload from inside its kind's step.
        self._stepping = threading.RLock()
        """Held for each step and each `reload`, which a kind serializes with its steps."""
        self._closed = False
        self._stopped = False
        self._lifecycle = threading.Lock()
        """Orders a start with the thread's own end, which clears what the start set."""
        self._thread: threading.Thread | None = None
        self._withdraw: Callable[[], None] | None = None
        self.failure: BaseException | None = None
        for kind in kinds:
            kind.arrived = self._arrived.set

    def start(self) -> None:
        with self._lifecycle:
            if self._thread is not None:
                raise RuntimeError("the engine is serving already")
            self._closed = self._stopped = False
            thread = threading.Thread(target=self._serve, name=self.name, daemon=True)
            # A step under way at exit runs to its end inside jaxlib, so exit waits for the thread rather
            # than finalizing under it; the hook is in place before the thread runs a callback that
            # could end it.
            self._withdraw = stop_at_exit(thread, self._halt, timeout=None)
            self._thread = thread
            thread.start()

    def close(self) -> None:
        """Stop serving once what waits is answered."""
        self._closed = True
        self._ended()

    def stop(self) -> None:
        """Stop serving after the step in progress; what waits is left to its kind's owner."""
        self._halt()
        self._ended()

    def reload(self, reloading: Callable[[], None]) -> None:
        """Run `reloading`, a kind's reload, between two steps."""
        with self._stepping:
            reloading()

    def _halt(self) -> None:
        self._stopped = True
        self._arrived.set()

    def _ended(self) -> None:
        """Wake the thread and wait for it to end, unless this is the thread, whose own callback
        closed it: it ends once its turn returns, and its end clears what its start set (`_left`)."""
        self._arrived.set()
        with self._lifecycle:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def _left(self) -> None:
        """The thread's last act: the exit hook withdrawn and the engine free to start again, so
        nothing keeps it or its kinds' weights alive past its end."""
        with self._lifecycle:
            withdraw, self._withdraw, self._thread = self._withdraw, None, None
        if withdraw is not None:
            withdraw()

    def _serve(self) -> None:
        try:
            while True:
                # Cleared before the look, so a submission after it wakes the wait; and closing is
                # read before it, so a request that waits once closing is seen is seen too.
                self._arrived.clear()
                closed = self._closed
                busy = [kind for kind in self.kinds if kind.busy]
                for kind in busy:
                    with self._stepping:
                        # Read under the lock: a stop while a reload held it ends the turn here.
                        if self._stopped:
                            return
                        kind.step()
                if self._stopped or (closed and not busy):
                    return
                if not busy:
                    self._arrived.wait()
        except BaseException as failure:
            # One device serves every kind: a failed step stops them all, each request told why.
            self.failure = failure
            for kind in self.kinds:
                kind.fail(failure)
        finally:
            self._left()
