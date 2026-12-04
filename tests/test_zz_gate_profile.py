"""Scratch: where one generation's compile gate spends its time, and how much of it repeats: each phase timed
(the cases' derivation, each build's run, its trace and lowering, XLA's compile, ptxas through the shared
evidence store, the reports), the evidence store's hits and misses, and how many lowered programs and PTX
modules are distinct. Prints PROFILE; fails."""
import collections
import functools
import hashlib
import json
import time

import compile_evidence
import jax
import kernel_compile
import pytest
import test_kernel_configs as kc
from compile_evidence import evidence as _evidence

TIMES: dict = collections.defaultdict(float)
COUNTS: collections.Counter = collections.Counter()
LOWERED: list = []


def _timed(name, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.process_time()
        try:
            return fn(*args, **kwargs)
        finally:
            TIMES[name] += time.process_time() - start
            COUNTS[name] += 1
    return wrapper


@pytest.mark.parametrize("generation_name", ["sm90", "sm80"])
def test_profile(generation_name, monkeypatch):
    from jax._src import compiler

    monkeypatch.setattr(kernel_compile, "_run", _timed("run (a build)", kernel_compile._run))
    monkeypatch.setattr(kernel_compile, "lowered_for", _timed("trace and lower", kernel_compile.lowered_for))
    if hasattr(kernel_compile, "_selected_alike"):
        monkeypatch.setattr(kernel_compile, "_selected_alike",
                            _timed("selected alike", kernel_compile._selected_alike))
        judged = kernel_compile._judged_alike

        def judged_alike(first, certified, judge):
            out = judged(first, certified, judge)
            reason = ("held" if out is not None else "failed first" if ("error" in first or "shared" in first)
                      else "stored" if any(found.stored for found in certified)
                      else "unjudged" if judge.unjudged else "rejected" if judge.rejected else "verdict differs")
            COUNTS[f"alike: {reason}"] += 1
            return out

        monkeypatch.setattr(kernel_compile, "_judged_alike", judged_alike)
    monkeypatch.setattr(kernel_compile, "_compiled_reports",
                        _timed("reports", kernel_compile._compiled_reports))
    monkeypatch.setattr(compiler, "backend_compile_and_load",
                        _timed("xla compile", compiler.backend_compile_and_load))

    def evidence(key, made):
        def counted():
            COUNTS["ptxas made"] += 1
            start = time.process_time()
            try:
                return made()
            finally:
                TIMES["ptxas made"] += time.process_time() - start
        COUNTS["evidence asked"] += 1
        return _evidence(key, counted)

    monkeypatch.setattr(compile_evidence, "evidence", evidence)
    original_compiled = kernel_compile._compiled

    def compiled(case, generation, record, *args, **kwargs):
        out = original_compiled(case, generation, record, *args, **kwargs)
        LOWERED.append((case.name, record.get("lowered"), "same" in record))
        return out

    monkeypatch.setattr(kernel_compile, "_compiled", compiled)
    forms = tuple(sorted(kc._gate_forms(generation_name) - set(kc.CROSSED_FORMS)))
    start, cpu = time.perf_counter(), time.process_time()
    derive = time.process_time()
    cases = sum(len(kc._gate_cases(generation_name, form)) for form in forms)
    TIMES["derive cases"] += time.process_time() - derive
    try:
        kc.test_each_gemm_mainloop_compiles_at_its_picks_within_each_gpus_resources(generation_name, forms)
        passed = True
    except AssertionError as error:
        passed = repr(error)[:300]
    ptx = dict(kernel_compile.PTX)
    digests = collections.Counter(hashlib.sha256(text.encode()).hexdigest() for text in ptx.values())
    lowered = collections.Counter(digest for _, digest, _ in LOWERED if digest)
    print("PROFILE " + json.dumps({
        "generation": generation_name, "passed": passed, "forms": len(forms), "cases": cases,
        "wall": time.perf_counter() - start, "cpu": time.process_time() - cpu,
        "times": {k: round(v, 1) for k, v in TIMES.items()}, "counts": dict(COUNTS),
        "builds": kernel_compile.judged_builds(generation_name),
        "programs_lowered": len(LOWERED), "programs_distinct": len(lowered),
        "programs_reused_by_digest": sum(1 for *_, same in LOWERED if same),
        "ptx_modules": len(ptx), "ptx_distinct": len(digests), "jax": jax.__version__}))
    assert False, "probe printed"
