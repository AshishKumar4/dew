"""A hyper-connection's gated read as Rime's launch each way (dew.nn.kernels.gated_read), lowered for the
Blackwell GPUs a hyper-connected model's step runs on."""

import jax
import jax.numpy as jnp
import pytest
from generation_support import COMPILES_ON_CPU
from kernel_compile import lowered_for

from dew.nn import hyper_connections
from dew.nn.kernels import gated_read, generation
from dew.nn.kernels.lowered import kernel_calls

pytestmark = [pytest.mark.kernel, COMPILES_ON_CPU]


@pytest.mark.parametrize("chip", ["sm100", "sm103"])
def test_a_hyper_connected_sites_read_lowers_to_one_launch_each_way(chip):
    """A gated site's read at a hyper-connected model's width (32768 tokens, four bf16 streams of 2048),
    forward and reverse, lowered for a compile-only B200 and B300: Rime's read each way, and no XLA
    operation over the gate beside them (the slope XLA's reverse saved in fp32 and read twice, row 17769)."""
    from test_lowering import _operations

    def step(up, streams, cotangent):
        read, pull = jax.vjp(lambda up, streams: gated_read.read(
            up, streams, 4, lambda up, streams: hyper_connections._gated_read(4, up, streams)), up, streams)
        return read, pull(cotangent)

    specs = tuple(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in ((32768, 8192), (32768, 8192),
                                                                           (32768, 2048)))
    with generation.assumed(chip):
        lowered = lowered_for(step, specs, chip)
    calls = [(call.kind, call.name) for call in kernel_calls(lowered, unrun=True)]
    assert calls == [("rime", "gated_read")] * 2, calls
    exponentials = [op for op in _operations(lowered)
                    if op[0] in ("stablehlo.exponential", "stablehlo.logistic")]
    assert not exponentials, exponentials
