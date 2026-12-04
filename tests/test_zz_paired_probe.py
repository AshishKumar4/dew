"""Scratch: whether a recurrence gate's second build pairs with its first (`kernel_compile._paired`), and why
not where it does not: counts by outcome, and the time each build's calls take. Prints PAIRED; fails."""
import collections
import json
import time

import jax.numpy as jnp
import kernel_compile as kc
import pytest
import test_recurrence_mosaic as rm


@pytest.mark.parametrize("target, group", [("sm120", ("qwen3.5-27b-gdn", jnp.bfloat16, True, False, None))])
def test_probe(target, group, monkeypatch):
    counts, seconds = collections.Counter(), collections.defaultdict(float)
    paired, alike, compiled_here = kc._paired, kc._judged_alike, kc._compiled_here

    def counting_paired(test, generation, judged, names):
        out = paired(test, generation, judged, names)
        key = (test, generation, judged[0]) if judged else None
        counts[f"paired {judged}: {'pair' if out is not None else 'none'} at {kc._PAIRED.get(key)}"] += 1
        if out is None and judged and judged[0] not in kc.cuda_builds():
            calls = kc._FIRST_CALLS.get((test, generation), [])
            counts[f"  first calls {len(calls)}, names {names[:2]} vs "
                   f"{[list(c)[:2] for c in calls[:3]]}"] += 1
        return out

    def counting_alike(first, certified, judge):
        out = alike(first, certified, judge)
        counts["alike held" if out is not None else
               f"alike failed (unjudged {len(judge.unjudged)}, rejected {len(judge.rejected)})"] += 1
        return out

    def timed(cases, generation, builds=None, *, test=None):
        start = time.process_time()
        try:
            return compiled_here(cases, generation, builds, test=test)
        finally:
            seconds[str(builds)] += time.process_time() - start

    monkeypatch.setattr(kc, "_paired", counting_paired)
    monkeypatch.setattr(kc, "_judged_alike", counting_alike)
    monkeypatch.setattr(kc, "_compiled_here", timed)
    rm.test_the_mosaic_mainloop_compiles_within_each_gpus_resources_as_its_model_decides(target, group)
    print("PAIRED " + json.dumps({"counts": dict(counts), "seconds": {k: round(v, 1) for k, v in seconds.items()}}))
    assert False, "probe printed"
