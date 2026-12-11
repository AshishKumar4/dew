"""JAX compile-or-load work in a fleet pytest process, without counting overlapping CPU spans twice."""

import json
import logging
import os
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

from jax import config, monitoring
from jax._src import cache_key

BACKEND = "/jax/core/compile/backend_compile_duration"
CACHE = "/jax/compilation_cache/"


FIELD = "get_cache_key hash of serialized %s: %s"
"""JAX's debug record of one field of a cache key, hashed alone (`cache_key._log_cache_key_hash`)."""


class MissKeys(logging.Filter):
    """JAX's emitted lookup keys, only for the agent-managed cache, and each missed key's fields hashed alone
    (`fields`), so a miss under another key than an earlier run's names what moved: its computation, flags,
    options, versions or devices. Do not enable debug output globally."""

    def __init__(self):
        super().__init__()
        self.origin = os.environ.get("DEW_XLA_CACHE_ROOT")
        self.by_path = Counter()
        self.fields: dict[str, dict[str, str]] = {}
        # The last key each thread computed, its arguments kept to hash its fields again on a miss alone.
        self.asked = threading.local()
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
        """`cache_key.get`, its arguments kept for this thread's next miss (`hashed`)."""
        key = self.computed(*args, **kwargs)
        self.asked.last = key, args, kwargs
        return key

    def hashed(self, key: str) -> dict[str, str]:
        """Each field of `key` hashed alone, as JAX's debug log states it: the key computed again with that
        log on, its records taken by this thread alone. A miss compiles; hashing its key again is small
        beside."""
        asked = getattr(self.asked, "last", None)
        if asked is None or asked[0] != key:
            return {}
        fields, thread = {}, threading.get_ident()
        logger = logging.getLogger(cache_key.__name__)

        class Taken(logging.Filter):
            def filter(self, record):
                if record.thread == thread and record.msg == FIELD:
                    fields[record.args[0]] = record.args[1]
                return False

        taken, level = Taken(), logger.level
        logger.addFilter(taken)
        logger.setLevel(logging.DEBUG)
        try:
            self.computed(*asked[1], **asked[2])
        finally:
            logger.setLevel(level)
            logger.removeFilter(taken)
        return fields

    def close(self):
        cache_key.get = self.computed
        self.logger.removeFilter(self)
        self.logger.setLevel(self.level)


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
        self.requests = self.eligible = self.hits = self.writes = 0
        self.lookup = MissKeys()
        self.miss_cpu = self.hit_cpu = self.unknown_cpu = 0
        self.span = None
        # A process killed before cleanup leaves an explicit incomplete receipt.
        self.path.write_text(json.dumps({"pid": self.pid, "complete": False}))
        monitoring.register_event_listener(self.cache_event)
        monitoring.register_scalar_listener(self.begin)
        monitoring.register_event_duration_secs_listener(self.end)

    def misses(self) -> int:
        """Completed or in-flight eligible misses in this pytest process, not other workers' cache writes."""
        with self.lock:
            return self.eligible - self.hits


    def cache_event(self, event, **_):
        if os.getpid() != self.pid or not event.startswith(CACHE):
            return
        with self.lock:
            if event == CACHE + "compile_requests_use_cache":
                self.eligible += 1
            elif event == CACHE + "cache_hits":
                self.hits += 1
            elif event == CACHE + "cache_misses":
                # post9 emits this when writing an entry, not on every unsuccessful lookup.
                self.writes += 1

    def begin(self, event, value, **_):
        if event != BACKEND or os.getpid() != self.pid:
            return
        with self.lock:
            if not self.active:
                self.began_cpu = time.process_time_ns()
                self.span = self.eligible, self.hits
            else:
                self.span = None  # process CPU during concurrent requests cannot be apportioned
            self.active += 1
            self.requests += 1

    def end(self, event, duration, **_):
        if event != BACKEND or os.getpid() != self.pid:
            return
        with self.lock:
            if self.active:
                self.active -= 1
                self.wall_s += duration
                if not self.active:
                    elapsed = time.process_time_ns() - self.began_cpu
                    self.cpu_ns += elapsed
                    if self.span is None or self.eligible != self.span[0] + 1:
                        self.unknown_cpu += elapsed
                    elif self.hits == self.span[1] + 1:
                        self.hit_cpu += elapsed
                    else:
                        self.miss_cpu += elapsed

    def finish(self):
        if os.getpid() != self.pid:
            return
        self.lookup.close()
        monitoring.unregister_scalar_listener(self.begin)
        monitoring.unregister_event_duration_listener(self.end)
        monitoring.unregister_event_listener(self.cache_event)
        with self.lock:
            end_cpu = time.process_time_ns() - self.began_cpu if self.active else 0
            result = {"pid": self.pid, "complete": not self.active, "requests": self.requests,
                      "cache_requests": self.eligible, "cache_hits": self.hits,
                      "cache_misses": self.eligible - self.hits, "cache_write_events": self.writes,
                      "compile_or_load_wall_s": self.wall_s,
                      "native_misses": dict(self.lookup.by_path), "miss_fields": self.lookup.fields,
                      "cpu_during_hit_s": self.hit_cpu / 1e9,
                      "cpu_during_miss_s": self.miss_cpu / 1e9,
                      "cpu_during_unattributed_s": (self.unknown_cpu + end_cpu) / 1e9,
                      "cpu_during_compile_or_load_s": (self.cpu_ns + end_cpu) / 1e9}
        # A pytest that never imports the template registry made no stored derivations. Do not
        # initialize the algebra at process shutdown just to report zero lookups.
        report = sys.modules.get("dew.nn.kernels.templates.report")
        stored = report.stored() if report is not None else {}
        hits, misses, unstorable = (stored.get(k, 0) for k in ("hit", "miss", "unstorable"))
        result.update(derivation_hits=hits, derivation_misses=misses, derivation_unstorable=unstorable)
        print(f"derivation store: {hits} hits, {misses} misses, {unstorable} unstorable", flush=True)
        # The exact extractions' solves by their verdicts' outcome (`dew.algebra.records.verdicts`): a warm
        # store's reuse apart from a cold solve, a refused verdict's and an unkeyable one's.
        algebra_records = sys.modules.get("dew.algebra.records")
        verdicts = algebra_records.verdicts() if algebra_records is not None else {}
        held, solved, refused, unkeyable = (verdicts.get(outcome, 0)
                                            for outcome in ("held", "solved", "refused", "unkeyable"))
        result.update(oracle_held=held, oracle_solved=solved, oracle_refused=refused,
                      oracle_unkeyable=unkeyable)
        print(f"oracle verdicts: {held} held, {solved} solved, {refused} refused, {unkeyable} unkeyable",
              flush=True)
        writer = sys.modules.get("compile_evidence")
        result.update(optional_compile_writes_queued=writer.WRITES.queued if writer else 0,
                      optional_compile_writes_skipped=writer.WRITES.skipped if writer else 0)
        pending = self.path.with_suffix(".tmp")
        pending.write_text(json.dumps(result))
        pending.replace(self.path)
