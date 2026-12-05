"""Scratch probe (row 15428): a chained launch's flagged walk's and its guarded replay's stated costs."""
import jax
import jax.numpy as jnp
import numpy as np

from dew.nn import programs
from dew.nn.kernels import generation
from test_gemm_paired import CHAINED, FEATURES, _chained_call


def test_costs():
    rows = 1024
    products = [(jax.ShapeDtypeStruct((rows, width), jnp.bfloat16),
                 jax.ShapeDtypeStruct((2, FEATURES, width), jnp.bfloat16)) for width in CHAINED]
    for interpret in (False,):
        launch, operands = _chained_call(products, (512, 512), jnp.bfloat16, interpret=interpret)
        with generation.assumed("sm90"):
            traced = jax.make_jaxpr(launch)(*operands)
        for equation in programs.equations(traced.jaxpr):
            if "cost_estimate" in equation.params:
                names = {k: str(v)[:80] for k, v in equation.params.items() if "name" in k}
                print("COST", interpret, names, equation.params["cost_estimate"])
