"""Scratch: what the compile record store would save the attention certification tests' fresh processes
(`CERTIFIED_FORWARD`, an H100 forward certifying its launches cold): each process's CPU plain, with the store
filling and with it warm (`kernel_compile._certifications_kept` over a file store). Prints CERTSTORE; fails."""
import json
import resource

from process_support import fresh
from test_attention_mosaic_certification import CERTIFIED_FORWARD

KEPT = CERTIFIED_FORWARD.replace(
    'with report.certifying(compile_only_gpus("sm90")[0]):',
    'import compile_records, kernel_compile, os\n'
    'store = json.load(open(os.environ["STORE"])) if os.path.exists(os.environ["STORE"]) else {}\n'
    'compile_records.STORE[:] = [store.get, store.__setitem__]\n'
    'with kernel_compile._certifications_kept("sm90"), report.certifying(compile_only_gpus("sm90")[0]):', 1
).replace("for found in report.certifications()]))",
          "for found in report.certifications()]))\njson.dump(store, open(os.environ['STORE'], 'w'))", 1)


def _cpu(script: str, tmp_path, name: str, **variables) -> tuple[float, list]:
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    found = fresh(script, cache_dir=tmp_path / name, variables=variables)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime), found


def test_probe(tmp_path):
    store = str(tmp_path / "store.json")
    plain, cold = _cpu(CERTIFIED_FORWARD, tmp_path, "plain")
    filling, filled = _cpu(KEPT, tmp_path, "fill", STORE=store)
    warm, kept = _cpu(KEPT, tmp_path, "hit", STORE=store)
    print("CERTSTORE " + json.dumps({"plain": plain, "filling": filling, "warm": warm,
                                     "same": [[op, modules] for op, _, modules in cold]
                                     == [[op, modules] for op, _, modules in kept],
                                     "launches": len(cold)}))
    assert False, "probe printed"
