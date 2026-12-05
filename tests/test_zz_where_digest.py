"""Scratch probe (row 15468): where 0ee7's program_digest refusal meets the fp32 sm100 forward's derivation."""
import traceback

import jax.numpy as jnp

from dew._stated import Unestablished
from dew.nn.kernels import generation, options
from dew.nn.kernels.templates import attention as template, attention_mosaic


def test_where():
    raised = []
    original = options.program_digest

    def watched(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except Unestablished:
            raised.append("".join(traceback.format_stack(limit=40)))
            raise

    options.program_digest = watched
    try:
        spans = template.spans(512, 512, 1, causal=True)
        arrays = [jnp.zeros((1, 512, heads, 128), jnp.float32) for heads in (4, 2, 2)]
        with generation.assumed("sm100"):
            op, args = attention_mosaic._forward_call(*arrays, spans, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            print("DERIVED", op.derived(ba, generation.gpu_target()))
    finally:
        options.program_digest = original
    print("RAISED", len(raised))
    for stack in raised[:2]:
        print("STACK", stack)
