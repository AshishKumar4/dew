"""Scratch probe (row 15468): the fp32 sm100 forward's derivation at 0ee7 through the store, with an empty
store, and with an empty store under the default precision; where a digest refusal meets it."""
import traceback

import jax
import jax.numpy as jnp

from dew._stated import Unestablished
from dew.nn.kernels import generation, options, tuning
from dew.nn.kernels.templates import attention as template, attention_mosaic, base


def test_where(tmp_path):
    raised = []
    original = options.program_digest

    def watched(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except Unestablished:
            raised.append("".join(traceback.format_stack(limit=40)))
            raise

    options.program_digest = watched
    print("PRECISION", jax.config.jax_default_matmul_precision)
    try:
        spans = template.spans(512, 512, 1, causal=True)
        arrays = [jnp.zeros((1, 512, heads, 128), jnp.float32) for heads in (4, 2, 2)]
        with generation.assumed("sm100"):
            op, args = attention_mosaic._forward_call(*arrays, spans, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
            ba, target = op.bind(*args, residuals=template.Kept.NONE, interpret=False), generation.gpu_target()
            print("THROUGH-STORE", op.derived(ba, target))
            for precision in (None, "default", "highest"):
                base._DERIVED.clear()
                tuning._CHOICES.clear()
                with tuning.verdicts_kept_in(str(tmp_path / str(precision))), jax.default_matmul_precision(precision):
                    print("EMPTY-STORE", precision, op.derived(ba, target))
    finally:
        options.program_digest = original
    print("RAISED", len(raised))
    for stack in raised[:2]:
        print("STACK", stack)
