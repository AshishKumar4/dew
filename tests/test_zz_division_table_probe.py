"""Scratch: emission's count of software division at every target, forms kind, dtype pair and broadcast pattern,
for the stated table. Prints DIVTABLE; fails."""
import dataclasses
import json

import numpy as np

from dew.nn.kernels import targets
from dew.nn.kernels.templates import emission

DTYPES = ("float32", "bfloat16", "float16")
SHAPES = {"same8": ((8,), (8,)), "same16": ((16,), (16,)), "scalar_divisor": ((8,), ()),
          "row": ((4, 8), (1, 8)), "scalar_numerator": ((), (8,))}


def _work(work):
    return {field.name: getattr(work, field.name) for field in dataclasses.fields(work)
            if getattr(work, field.name)}


def test_probe():
    out = {}
    for name, target in sorted(targets.TARGETS.items()):
        for kind in (None, *emission._KERNEL_FORMS):
            for top in DTYPES:
                for bottom in DTYPES:
                    for label, (a, b) in SHAPES.items():
                        if label != "same8" and (top, bottom) != ("float32", "float32"):
                            continue
                        work = emission._software_division(((a, np.dtype(top)), (b, np.dtype(bottom))), target, kind)
                        out[f"{name}|{kind}|{top}|{bottom}|{label}"] = _work(work)
    print("DIVTABLE " + json.dumps(out))
    assert False, "probe printed"
