"""GEMM template rules composed in a gated MLP for compile-only GPUs: `gemm`'s `applied` operands,
entrywise prologue VJPs in the transposed product's epilogue, unreached outputs unformed."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU

from dew.nn.gated_mlp import fused_products
from dew.nn.kernels import generation

ROWS, FEATURES, HIDDEN = 136, 128, 256
"""Rows no tile divides, the features a gated MLP reads and writes, its hidden width."""


def _draw(seed, dtype=jnp.bfloat16):
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.normal(size=(ROWS, FEATURES)), dtype),
            jnp.asarray(rng.normal(size=(FEATURES, HIDDEN)) / np.sqrt(FEATURES), dtype),
            jnp.asarray(rng.normal(size=(FEATURES, HIDDEN)) / np.sqrt(FEATURES), dtype),
            jnp.asarray(rng.normal(size=(HIDDEN, FEATURES)) / np.sqrt(HIDDEN), dtype),
            jnp.asarray(rng.normal(size=(ROWS, FEATURES)), dtype))


def _composed(x, gate, up, down, *, names=None, interpret: bool = False):
    """The paired gated MLP through the same projection and retention boundaries as the model."""
    return fused_products(x, (gate, up, down), "swiglu", names=names, interpret_on_cpu=interpret)


@COMPILES_ON_CPU
@pytest.mark.parametrize("generation_name", ["sm90", "sm100"])
def test_a_composed_mlps_training_step_compiles_within_its_resources(generation_name):
    """`_composed` at the 4B's MLP. On sm100 the input gradient's VJP epilogue runs in XLA (no tile);
    the down product's kernel gradient, tcgen05's taking none of its prologue, multiplies XLA's operand."""
    import fla_gdn_support as support
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)

    def step(x, gate, up, down, cotangent):
        out, pull = jax.vjp(_composed, x, gate, up, down)
        return out, pull(cotangent)

    operands = (shaped((2048, 2560)), shaped((2560, 9216)), shaped((2560, 9216)), shaped((9216, 2560)),
                shaped((2048, 2560)))
    with generation.chosen(grouped_matmul="mosaic"):
        found = compile_mosaic_kernels([support.KernelCase("composed MLP step", lambda: (step, operands))],
                                       generation_name)
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


