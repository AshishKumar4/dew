"""The template's query and key prologues compiled for a B200 (`test_attention_prologues`): a module of their
own, so a process compiling them compiled no other GPU's kernels before them, and no cell takes a process of
its own again (`kernel_compile.compile_mosaic_kernels`; row 12638: one took 127 s beside the H100's cells)."""

import jax
import jax.numpy as jnp
import pytest
from generation_support import COMPILES_ON_CPU
from test_attention_prologues import PROLOGUES, hooks

from dew.nn.kernels import generation
from dew.nn.kernels.templates import attention as template, attention_mosaic


@COMPILES_ON_CPU
@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_prologued_forward_compiles_spill_free_at_its_derived_config_on_a_b200(generation_name):
    """An attention forward under its query and key prologues over causal tokens (both `Kept.SPLIT` training
    and `Kept.NONE` inference) at the config its derivation gives on a compile-only B200 and B300 (16 query
    heads over 4 key heads, 256 wide, 12,288 tokens): every launch compiled by ptxas spilling nothing
    (`compile_mosaic_kernels`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    tokens, heads, kv_heads, width = 12288, 16, 4, 256
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)
    weight = jax.ShapeDtypeStruct((1, width), jnp.float32)

    def make_case(name: str, kept: template.Kept) -> KernelCase:
        fn = PROLOGUES[name]

        def forward(query, key, value, query_weight, key_weight):
            return attention_mosaic.forward(query, key, value, spans,
                                            hooks(query_weight, key_weight, width, fn), residuals=kept)

        return KernelCase(f"{generation_name} {name} {kept.name.lower()}",
                          lambda: (forward, (query, key, key, weight, weight)))

    cases = [make_case(name, kept)
             for kept in (template.Kept.SPLIT, template.Kept.NONE) for name in PROLOGUES]
    with generation.assumed(generation_name):
        found = compile_mosaic_kernels(cases, generation_name)
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)
