"""JAX compile-or-load work in a fleet pytest process, without counting overlapping CPU spans twice."""

import json
import logging
import os
import sys
import threading
import time
import uuid
import weakref
from collections import Counter
from pathlib import Path

from jax import config, monitoring
from jax._src import cache_key

from dew.telemetry.compiles import BACKEND, CacheReads

FIELD = "get_cache_key hash of serialized %s: %s"
"""JAX's debug record of one field of a cache key, hashed alone (`cache_key._log_cache_key_hash`)."""
ASKED = 4
"""The keys a thread computed last that are kept with their arguments: a compile request computes at most two
(AutoPGLE its optimized key, then its first pass's) before it reads one."""


class Fields(logging.Filter):
    """The one owner of the cache-key logger's debug records: `of` recomputes a key with them on, one thread
    at a time, and takes that thread's field hashes, every record dropped from the log."""

    def __init__(self):
        super().__init__()
        self.logger = logging.getLogger(cache_key.__name__)
        self.lock = threading.Lock()
        self.thread, self.taken = None, {}

    def filter(self, record):
        if record.thread == self.thread and record.msg == FIELD:
            self.taken[record.args[0]] = record.args[1]
        return False

    def of(self, compute, args, kwargs) -> dict[str, str]:
        with self.lock:
            self.thread, self.taken, level = threading.get_ident(), {}, self.logger.level
            self.logger.addFilter(self)
            self.logger.setLevel(logging.DEBUG)
            try:
                compute(*args, **kwargs)
            finally:
                self.logger.setLevel(level)
                self.logger.removeFilter(self)
                self.thread = None
            return self.taken


class MissKeys(logging.Filter):
    """JAX's emitted lookup keys, only for the agent-managed cache, and each missed key's fields hashed alone
    (`fields`), so a miss under another key than an earlier run's names what moved: its computation, flags,
    options, versions or devices. Do not enable debug output globally."""

    def __init__(self):
        super().__init__()
        self.origin = os.environ.get("DEW_XLA_CACHE_ROOT")
        self.by_path = Counter()
        self.fields: dict[str, dict[str, str]] = {}
        # The keys each thread computed last (`ASKED`), their arguments kept to hash a missed one's fields
        # again, each weakly where it can be (`get`).
        self.asked = threading.local()
        self.hashing = Fields()
        self.computed = cache_key.get
        cache_key.get = self.get
        self.logger = logging.getLogger("jax._src.compiler")
        self.level = self.logger.level
        self.threshold = self.logger.getEffectiveLevel()
        self.pid = os.getpid()
        self.lock = threading.Lock()
        self.logger.addFilter(self)
        self.logger.setLevel(min(logging.DEBUG, self.threshold))

    def filter(self, record):
        if (self.origin and os.getpid() == self.pid and record.msg ==
                "PERSISTENT COMPILATION CACHE MISS for '%s' with key %r"):
            path = Path(config.jax_compilation_cache_dir or ".")
            if path.is_relative_to(self.origin):
                relative = str(path.relative_to(self.origin) / (record.args[1] + "-cache"))
                fields = self.hashed(record.args[1])
                with self.lock:
                    self.by_path[relative] += 1
                    if fields:
                        self.fields[relative] = fields
        return record.levelno >= self.threshold

    def get(self, *args, **kwargs):
        """`cache_key.get`, its arguments kept, by key, for a miss of it in this thread (`hashed`): each
        weakly where it can be (`_weakly`), so a key that never misses, a load from the cache, keeps no
        program alive past its compile (its module, and the digests that hold it), nor the executable JAX
        keeps while that program lives (`pxla._cached_compilation`, keyed by it weakly: a released step's
        executable outlived it on a warm cache)."""
        key = self.computed(*args, **kwargs)
        asked = getattr(self.asked, "keys", None)
        if asked is None:
            asked = self.asked.keys = {}
        asked.pop(key, None)
        asked[key] = tuple(map(_weakly, args)), {name: _weakly(value) for name, value in kwargs.items()}
        while len(asked) > ASKED:
            del asked[next(iter(asked))]
        return key

    def hashed(self, key: str) -> dict[str, str]:
        """Each field of `key` hashed alone, as JAX's debug log states it: the key computed again with that
        log on (`Fields`), whichever of the request's keys missed (AutoPGLE's optimized one too), its
        arguments then released. A miss compiles; hashing its key again is small beside."""
        asked = getattr(self.asked, "keys", {}).pop(key, None)
        if asked is None:
            return {}
        args, kwargs = [_strongly(kept) for kept in asked[0]], {name: _strongly(kept)
                                                                for name, kept in asked[1].items()}
        if any(value is _GONE for value in (*args, *kwargs.values())):
            return {}
        return self.hashing.of(self.computed, args, kwargs)

    def close(self):
        cache_key.get = self.computed
        self.logger.removeFilter(self)
        self.logger.setLevel(self.level)


_GONE = weakref.ref(Counter)
"""What `_strongly` reads of an argument whose referent is gone (a placeholder no argument is)."""


def _weakly(value):
    """`value` by a weak reference where it takes one, else itself: what `MissKeys` keeps of an argument."""
    try:
        return weakref.ref(value)
    except TypeError:
        return value


def _strongly(kept):
    """The argument `_weakly` kept, `_GONE` where its referent is gone."""
    if isinstance(kept, weakref.ref):
        value = kept()
        return _GONE if value is None else value
    return kept


def stored() -> dict[str, int]:
    """This process's stored-derivation lookups by outcome, every scope's
    (`dew.telemetry.derivations.stored`'s `process`: a `refusals` scope's own view keeps its lookups from the
    registry's); none where it never imported the algebra's records, which are not initialized here just to
    report zero lookups."""
    records = sys.modules.get("dew.telemetry.derivations")
    return dict(records.stored(process=True)) if records is not None else {}


class CompileAccounting:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{uuid.uuid4().hex}.json"
        self.pid = os.getpid()
        self.lock = threading.Lock()
        self.active = 0
        self.began_cpu = 0
        self.cpu_ns = 0
        self.wall_s = 0.0
        self.requests = 0
        self.lookup = MissKeys()
        self.miss_cpu = self.hit_cpu = self.unknown_cpu = 0
        # Each request of the current busy period, its wall seconds and outcome, and each thread's request in
        # flight: a compile pool's requests overlap, and their process CPU is shared by their walls (`end`).
        self.period: list[tuple[float, str | None]] = []
        self.cache = CacheReads()
        # A process killed before cleanup leaves an explicit incomplete receipt.
        self.path.write_text(json.dumps({"pid": self.pid, "complete": False}))
        monitoring.register_event_listener(self.cache_event)
        monitoring.register_scalar_listener(self.begin)
        monitoring.register_event_duration_secs_listener(self.end)

    def sample(self) -> tuple[int, int]:
        """This pytest process's misses so far, completed or in flight, not other workers' cache writes: its
        eligible native compile-cache misses, and the stored derivations it derived afresh (`stored`). A case
        whose run raises either missed a shared store (tests/conftest.py)."""
        requests, hits, _ = self.cache.counts()
        return requests - hits, stored().get("miss", 0)

    def cache_event(self, event, **_):
        if os.getpid() == self.pid:
            self.cache.event(event)

    def begin(self, event, value, **_):
        if event != BACKEND or os.getpid() != self.pid:
            return
        # The cache's events for this request come on its own thread, between its begin and end.
        self.cache.take()
        with self.lock:
            if not self.active:
                self.began_cpu = time.process_time_ns()
                self.period = []
            self.active += 1
            self.requests += 1

    def end(self, event, duration, **_):
        if event != BACKEND or os.getpid() != self.pid:
            return
        kind = self.cache.take()
        with self.lock:
            if self.active:
                self.active -= 1
                self.wall_s += duration
                self.period.append((duration, kind))
                if not self.active:
                    # The busy period's process CPU, each request its share by its wall: a pool's overlapping
                    # misses are misses, its hits hits, a request the cache was not asked of unattributed.
                    elapsed = time.process_time_ns() - self.began_cpu
                    self.cpu_ns += elapsed
                    total = sum(seconds for seconds, _ in self.period)
                    for seconds, kind in self.period:
                        share = elapsed * seconds / total if total > 0 else elapsed / len(self.period)
                        if kind == "loaded":
                            self.hit_cpu += share
                        elif kind == "missed":
                            self.miss_cpu += share
                        else:
                            self.unknown_cpu += share

    def finish(self):
        if os.getpid() != self.pid:
            return
        self.lookup.close()
        monitoring.unregister_scalar_listener(self.begin)
        monitoring.unregister_event_duration_listener(self.end)
        monitoring.unregister_event_listener(self.cache_event)
        eligible, hits, writes = self.cache.counts()
        with self.lock:
            end_cpu = time.process_time_ns() - self.began_cpu if self.active else 0
            result = {"pid": self.pid, "complete": not self.active, "requests": self.requests,
                      "cache_requests": eligible, "cache_hits": hits,
                      "cache_misses": eligible - hits, "cache_write_events": writes,
                      "compile_or_load_wall_s": self.wall_s,
                      "native_misses": dict(self.lookup.by_path), "miss_fields": self.lookup.fields,
                      "cpu_during_hit_s": self.hit_cpu / 1e9,
                      "cpu_during_miss_s": self.miss_cpu / 1e9,
                      "cpu_during_unattributed_s": (self.unknown_cpu + end_cpu) / 1e9,
                      "cpu_during_compile_or_load_s": (self.cpu_ns + end_cpu) / 1e9}
        found = stored()
        hits, misses, unstorable = (found.get(k, 0) for k in ("hit", "miss", "unstorable"))
        result.update(derivation_hits=hits, derivation_misses=misses, derivation_unstorable=unstorable)
        print(f"derivation store: {hits} hits, {misses} misses, {unstorable} unstorable", flush=True)
        # The exact extractions' solves by their verdicts' outcome (`dew.telemetry.derivations.verdicts`): a
        # warm store's reuse apart from a cold solve, a refused verdict's and an unkeyable one's.
        algebra_records = sys.modules.get("dew.telemetry.derivations")
        verdicts = algebra_records.verdicts(process=True) if algebra_records is not None else {}
        held, solved, refused, unkeyable, write_failed = (
            verdicts.get(outcome, 0)
            for outcome in ("held", "solved", "refused", "unkeyable", "write_failed"))
        result.update(oracle_held=held, oracle_solved=solved, oracle_refused=refused,
                      oracle_unkeyable=unkeyable, oracle_write_failed=write_failed)
        suffix = f", {write_failed} write_failed" if write_failed else ""
        print(
            f"oracle verdicts: {held} held, {solved} solved, "
            f"{refused} refused, {unkeyable} unkeyable{suffix}",
            flush=True,
        )
        # The marked spans that fell short of being shared (`dew.telemetry.derivations.spans`): each traced
        # afresh.
        spans = algebra_records.spans(process=True) if algebra_records is not None else {}
        unkeyed, unheld, identified, undeclared = (
            spans.get(outcome, 0) for outcome in ("unkeyed", "unheld", "identified", "undeclared"))
        result.update(spans_unkeyed=unkeyed, spans_unheld=unheld, spans_identified=identified,
                      spans_undeclared=undeclared)
        print(f"unshared spans: {unkeyed} unkeyed, {unheld} unheld, {identified} identified, "
              f"{undeclared} undeclared", flush=True)
        writer = sys.modules.get("compile_evidence")
        result.update(optional_compile_writes_queued=writer.WRITES.queued if writer else 0,
                      optional_compile_writes_skipped=writer.WRITES.skipped if writer else 0)
        pending = self.path.with_suffix(".tmp")
        pending.write_text(json.dumps(result))
        pending.replace(self.path)
