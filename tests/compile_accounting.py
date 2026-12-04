"""JAX compile-or-load work in a fleet pytest process, without counting overlapping CPU spans twice."""

import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path

from jax import monitoring

BACKEND = "/jax/core/compile/backend_compile_duration"
CACHE = "/jax/compilation_cache/"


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
                    self.cpu_ns += time.process_time_ns() - self.began_cpu

    def finish(self):
        if os.getpid() != self.pid:
            return
        monitoring.unregister_scalar_listener(self.begin)
        monitoring.unregister_event_duration_listener(self.end)
        monitoring.unregister_event_listener(self.cache_event)
        with self.lock:
            end_cpu = time.process_time_ns() - self.began_cpu if self.active else 0
            result = {"pid": self.pid, "complete": not self.active, "requests": self.requests,
                      "cache_requests": self.eligible, "cache_hits": self.hits,
                      "cache_misses": self.eligible - self.hits, "cache_write_events": self.writes,
                      "compile_or_load_wall_s": self.wall_s,
                      "cpu_during_compile_or_load_s": (self.cpu_ns + end_cpu) / 1e9}
        # A pytest that never imports the template registry made no stored derivations. Do not
        # initialize the algebra at process shutdown just to report zero lookups.
        report = sys.modules.get("dew.nn.kernels.templates.report")
        stored = report.stored() if report is not None else {}
        hits, misses, unstorable = (stored.get(k, 0) for k in ("hit", "miss", "unstorable"))
        result.update(derivation_hits=hits, derivation_misses=misses, derivation_unstorable=unstorable)
        print(f"derivation store: {hits} hits, {misses} misses, {unstorable} unstorable", flush=True)
        pending = self.path.with_suffix(".tmp")
        pending.write_text(json.dumps(result))
        pending.replace(self.path)
