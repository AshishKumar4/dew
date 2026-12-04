"""Scratch: three of test_gemm_template's interpreted v5e launch sites (forward and both gradients), as the
installed JAX runs them: each output leaf's SHA-256 and the median of five warm calls, printed as one WHEEL
line a site, so two environments' runs (an unpatched and a patched wheel) compare bit for bit and by time.
Fails, to print."""
import hashlib
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_gemm_template import CASES, _dew, _draw, _gradient_draw, _gradients

from dew.nn.kernels import generation


@pytest.mark.parametrize("case", ["norm and bias", "gated prologue", "dense norm and bias"])
def test_probe(case):
    def drawn(seed):
        x, w, *rest = _draw(seed)
        return (x, w.astype(jnp.bfloat16), *rest)

    args = _gradient_draw(CASES[case], drawn)(0)
    with (generation.assumed("v5e"), jax.default_matmul_precision("default"),
          generation.chosen(grouped_matmul="mosaic")):
        fn = jax.jit(_gradients(_dew(CASES[case], interpret_on_cpu=True)))
        out = jax.block_until_ready(fn(*args))
        walls, cpus = [], []
        for _ in range(5):
            start, cpu = time.perf_counter(), time.process_time()
            jax.block_until_ready(fn(*args))
            walls.append(time.perf_counter() - start)
            cpus.append(time.process_time() - cpu)
    leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(out)]
    print("WHEEL " + json.dumps({
        "case": case, "jax": jax.__version__, "jaxlib": jax.lib.__version__,
        "leaves": [[str(leaf.dtype), list(leaf.shape), hashlib.sha256(leaf.tobytes()).hexdigest()]
                   for leaf in leaves],
        "median_wall": float(np.median(walls)), "median_cpu": float(np.median(cpus))}))
    assert False, "probe printed"
