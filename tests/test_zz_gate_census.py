"""Scratch: the GEMM compile gate's case census by generation and form (derived tiles, no compile)."""
import json
from collections import defaultdict

import test_kernel_configs as kc
from kernel_compile import gate_generations


def test_census():
    out = {"gen": {}, "form": defaultdict(lambda: [0, 0, 0]), "shape": defaultdict(int)}
    for param in kc.generations(*gate_generations(stated=True)):
        for name in param.values:
            keys, tiles, bounds, contract = set(), set(), set(), 0
            for form in sorted(kc._gate_forms(name) - set(kc.CROSSED_FORMS)):
                kept = {}
                for shape in kc.GEMM_SHAPES:
                    for case in kc._gemm_mainloop_cases(name, shape, form=form):
                        key = kc._gate_key(kc.GEMM_SHAPES[shape], case.tile)
                        if key not in kept:
                            kept[key] = shape
                            out["shape"][shape] += 1
                keys |= {(form, *k) for k in kept}
                tiles |= {(form, k[0]) for k in kept}
                bounds |= {(form, k[0], k[1]) for k in kept}
                f = out["form"][form]
                f[0] += len(kept); f[1] += len({k[0] for k in kept}); f[2] += len({(k[0], k[1]) for k in kept})
                if form in kc._family_forms(name):
                    contract += len(kc._contract_cases(name, form))
            out["gen"][name] = [len(keys), len(bounds), len(tiles), contract]
    print("CENSUS " + json.dumps(out))
    assert False, "census printed"
