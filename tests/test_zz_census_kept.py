"""Scratch: the attention census (`kernel_matrix.supported_pairs`) cold and then warm, each a fresh process over
one cache directory, its wall, the pairs it found and every config its templates derived. Prints CENSUS; fails."""
import json
import os
import subprocess
import sys
import textwrap

SCRIPT = textwrap.dedent('''
    import collections, json, sys, time
    sys.path.insert(0, "tests")
    from dew import _cache
    _cache.persist_compilations()
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import base
    import gpu_flow, kernel_matrix
    counts = collections.Counter()
    keyed = getattr(base, "_derivation_key", None)
    if keyed is not None:
        def counted_key(derive, op, ba, inputs, contexts):
            key = keyed(derive, op, ba, inputs, contexts)
            counts["keyed" if key is not None else "unkeyed"] += 1
            if key is None:
                for name, part in (("target", inputs[1]), ("refusals", inputs[2]), ("numerics", contexts[0]),
                                   ("algebra", contexts[1]), ("choices", contexts[2])):
                    try:
                        tuning.encoded(part)
                    except TypeError as error:
                        counts[f"unencoded {name}: {str(error)[:120]}"] += 1
            return key
        base._derivation_key = counted_key
    stored = tuning.stored_choice
    def counted_stored(target, key):
        found = stored(target, key)
        counts["hit" if found is not None else "miss"] += 1
        return found
    tuning.stored_choice = counted_stored
    started = time.time()
    held = set().union(*(gpu_flow.held(combination, values=False)
                         for _, combination in kernel_matrix.covered("attention")))
    pairs = kernel_matrix.supported_pairs("attention", already=held)
    seconds = time.time() - started
    derived = sorted(f"{key[0].__qualname__}|{key[1][0]}|{held[0]!r}" for key, held in base._DERIVED.items())
    print("CENSUS " + json.dumps({"seconds": round(seconds, 1), "pairs": sorted(map(repr, pairs)),
                                  "derived": derived, "counts": dict(counts)}), flush=True)
''')


def test_probe(tmp_path):
    runs = []
    environment = {**os.environ, "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "cache")}
    for _ in ("cold", "warm"):
        done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=3000,
                              env=environment)
        line = next((each for each in done.stdout.splitlines() if each.startswith("CENSUS ")), None)
        assert line is not None, done.stderr[-3000:]
        runs.append(json.loads(line[7:]))
    cold, warm = runs
    print("CENSUS " + json.dumps({
        "cold_seconds": cold["seconds"], "warm_seconds": warm["seconds"],
        "cold_counts": cold["counts"], "warm_counts": warm["counts"],
        "pairs_same": cold["pairs"] == warm["pairs"], "derived_same": cold["derived"] == warm["derived"],
        "derived": len(cold["derived"]), "pairs": len(cold["pairs"]),
        "derived_differ": sorted(set(cold["derived"]) ^ set(warm["derived"]))[:6]}))
    assert False, "probe printed"
