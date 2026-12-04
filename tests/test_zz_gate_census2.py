"""Scratch: the reduced compile gate's case census by generation and form (derived tiles, no compile)."""
import json

import test_kernel_configs as kc
from kernel_compile import gate_generations


def test_census():
    out = {}
    for param in kc.generations(*gate_generations(stated=True)):
        for name in param.values:
            forms = sorted(kc._gate_forms(name))
            per = {}
            for form in forms:
                shapes = kc.GATE_SHAPES if form in kc.PLAIN_GATE_FORMS else (kc.CROSSING_SHAPE,)
                kept = set()
                for shape in shapes:
                    for case in kc._gemm_mainloop_cases(name, shape, form=form):
                        kept.add(kc._gate_key(kc.GEMM_SHAPES[shape], case.tile))
                contract = (len(kc._contract_cases(name, form))
                            if kc._family_first(name) and form in kc._family_forms(name) else 0)
                per[form] = [len(kept), contract]
            out[name] = {"first": kc._family_first(name), "cases": sum(v[0] for v in per.values()),
                         "contract": sum(v[1] for v in per.values()), "per": per}
    print("CENSUS " + json.dumps(out))
    assert False, "census printed"
