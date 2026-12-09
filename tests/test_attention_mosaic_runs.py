"""The attention template's forward over a call of several key runs a query as its register model prices it,
compiled for a compile-only GPU (row 6766)."""

import jax
import jax.numpy as jnp
import pytest
from generation_support import COMPILES_ON_CPU

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import generation

pytestmark = [pytest.mark.kernel, COMPILES_ON_CPU]


def test_a_forward_over_several_runs_compiles_every_config_it_certifies_spill_free(without_deterministic_ops):
    """A causal forward over 1, 2, and 3 key runs a query (eight heads 64 wide over 2 x 2,048 tokens, runs
    traced as a call's operand) compiles on a compile-only H100 with no kernel its derivation certifies
    spilled or refused: its runs' union counted, one select an entry (`attention_algebra.seen`), each run's
    bounds priced as the rows its walk holds (`attention_mosaic_registers._runs_bounds`), its two-sided
    interval mask priced as a predicate tile, and two runs' walk charged a logits tile more (row 6766)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    q = jax.ShapeDtypeStruct((2, 2048, 8, 64), jnp.bfloat16)

    def forward(q, k, v, runs):
        return scaled_dot_product_attention(q, k, v, causal=True, key_runs=runs, implementation="template")

    cases = [KernelCase(f"{count} runs", lambda count=count: (
        forward, (q, q, q, jax.ShapeDtypeStruct((2, 2048, count, 2), jnp.int32)))) for count in (1, 2, 3)]
    with generation.assumed("sm90"):
        found = compile_mosaic_kernels(cases, "sm90")
    assert not (failed := mosaic_failures(found)), "\n".join(failed)
    # Each count's record certifies its own MosaicForward configs (`kernel_compile._certified_since`); main's
    # walk at 64 x 128 refused at 244 bytes, eleven configs certified on its way down.
    for record in found:
        forwards = [certified for certified in record.get("certifications", [])
                    if certified["op"] == "MosaicForward"]
        spilled = {name: kernel for certified in forwards for name, kernel in certified["kernels"].items()
                   if kernel[1] or kernel[2]}
        assert forwards and not spilled, (record["name"], forwards)
