"""Scratch: the TPU interpreter's callbacks handed NumPy inputs (`io_callback_numpy_inputs`, as the fork's
GPU interpreter's are) against today's, unprofiled, at three of test_gemm_template's TPU launch sites: the
forward and both gradients compared bit for bit, each arm timed over the same inputs. Prints PROBE; fails."""
import json
import time
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import callback as jax_callback
from jax._src.pallas.mosaic.interpret import interpret_pallas_call
from test_gemm_template import CASES, _dew, _draw, _gradient_draw, _gradients

from dew.nn.kernels import generation

TODAY = interpret_pallas_call.callback
NUMPY = types.SimpleNamespace(**{name: getattr(jax_callback, name) for name in dir(jax_callback)
                                 if not name.startswith("__")})
NUMPY.io_callback = jax_callback.io_callback_numpy_inputs


def _arm(case, module, args, calls):
    interpret_pallas_call.callback = module
    try:
        jax.clear_caches()
        with (generation.assumed("v5e"), jax.default_matmul_precision("default"),
              generation.chosen(grouped_matmul="mosaic")):
            fn = jax.jit(_gradients(_dew(CASES[case], interpret_on_cpu=True)))
            out = jax.block_until_ready(fn(*args))
            walls, cpus = [], []
            for _ in range(calls):
                start, cpu = time.perf_counter(), time.process_time()
                jax.block_until_ready(fn(*args))
                walls.append(time.perf_counter() - start)
                cpus.append(time.process_time() - cpu)
    finally:
        interpret_pallas_call.callback = TODAY
    return jax.tree.map(np.asarray, out), float(np.median(walls)), float(np.median(cpus))


@pytest.mark.parametrize("case", ["norm and bias", "gated prologue", "dense norm and bias"])
def test_probe(case):
    def drawn(seed):
        x, w, *rest = _draw(seed)
        return (x, w.astype(jnp.bfloat16), *rest)

    args = _gradient_draw(CASES[case], drawn)(0)
    today, wall_today, cpu_today = _arm(case, TODAY, args, 5)
    numpy_, wall_numpy, cpu_numpy = _arm(case, NUMPY, args, 5)
    again, wall_again, cpu_again = _arm(case, TODAY, args, 5)
    equal = all(np.array_equal(a, b, equal_nan=True) and a.dtype == b.dtype
                for a, b in zip(jax.tree.leaves(today), jax.tree.leaves(numpy_), strict=True))
    stable = all(np.array_equal(a, b, equal_nan=True)
                 for a, b in zip(jax.tree.leaves(today), jax.tree.leaves(again), strict=True))
    print("PROBE " + json.dumps({"case": case, "bit_identical": equal, "today_repeatable": stable,
                                 "leaves": len(jax.tree.leaves(today)),
                                 "today": [wall_today, cpu_today], "numpy": [wall_numpy, cpu_numpy],
                                 "today_again": [wall_again, cpu_again]}))
    assert False, "probe printed"
