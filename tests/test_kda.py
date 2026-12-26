"""Kimi Delta Attention against Transformers' published rules and their JAX transcription.

`oracle_chunk` is `chunk_kimi_delta_attention` (modeling_glm5_next.py:482-578)
transcribed into JAX at any precision, the sequential row correction loop
included, and `oracle_recurrent` is `recurrent_kimi_delta_attention`
(modeling_glm5_next.py:428-478), both in tools/kda_reference.py; `oracle_layer`
composes `Glm5NextTextLinearAttention.forward` (modeling_glm5_next.py:628-733)
over them with the forget gate (319-335) and the gated norm (346-358).
tools/kda_reference.py also executes the pinned upstream torch functions on CPU
over check 1's seeds, in float32 and float64, and records each rule's outputs
and gradients; the transcription in float64 is the truth the recording is held
to. Every output and gradient is on par with the upstream rules' or the
transcription's at float32 from the float64 transcription, over drawn operands
and inputs (check 1, tests/reference_error.py); a per-head scalar decay in
place of the per-dimension one moves the layer by 1.06.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact, declared_seeds, indexed_recording, recording

from dew.nn.kernels.recurrence_chunk import chunk_gated_delta_rule, recurrent_delta_rule
from dew.nn.precision import l2norm as jax_l2norm
from tools.kda_reference import RECORDED, oracle_rule, rule_gradients, rule_inputs


def dew_rule(rule: str):
    """Dew's `rule` as the oracle's signature takes it, its queries and keys normalized first as
    the layer normalizes them."""
    def run(q, k, v, g, beta, state):
        q, k = jax_l2norm(q), jax_l2norm(k)
        if rule == "chunk":
            return chunk_gated_delta_rule(q, k, v, g, beta, state, chunk_size=4)
        return recurrent_delta_rule(q, k, v, g, beta, state)
    return run


@pytest.mark.parametrize("rule", ["chunk", "recurrent"])
def test_the_rule_and_all_operand_gradients_match_the_executed_torch_reference(rule):
    """Each rule's output, final state and six operand gradients on par with the published torch
    rule's in float32 from its float64 run, recorded over the declared seeds (tools/kda_reference.py),
    the truth the JAX transcription in float64, held to the recording's sketch."""
    label = f"{rule} rule"
    seeds = declared_seeds(RECORDED)[label]
    draw, recorded, truth = indexed_recording(recording(RECORDED), label, seeds, inputs_of=rule_inputs,
                                              truth_fn=jax.jit(partial(rule_gradients, oracle_rule(rule))))
    dew = jax.jit(partial(rule_gradients, dew_rule(rule)))
    assert_as_exact(lambda index, inputs: dew(inputs), recorded, draw, label, seeds=seeds, truth_fn=truth)


def test_a_decode_token_on_the_fused_step_is_the_layers_own():
    """A Kimi delta attention layer's decode tokens through the recurrence's fused step (the decode kernel
    named 'fused', interpreted on a CPU, its conv, gates and update in one launch), on par (check 1) with the
    layer's own unfused tokens, from the float64 layer's: the decode matrix's cell on a CPU
    (`delta_decode_matrix.on_par`)."""
    import delta_decode_matrix

    delta_decode_matrix.on_par(('sm90', 'kimi delta attention', 'fused', 'float32'))


def test_the_decay_clamps_derivative_passes_at_and_above_the_fp32_floor():
    """The port's log decay clamp (`fla_gdn.clamped`) at fp32 values about its floor (`fla_gdn.DECAY_FLOOR`):
    a decay below it raised to it, one at it and above kept, and its derivative (`jax.grad` of the clamp) zero
    below the floor and one at it and above, so a decay at the floor keeps its gradient (row 12104)."""
    from dew.nn.kernels import fla_gdn

    floor = np.float32(fla_gdn.DECAY_FLOOR)
    below, above = np.nextafter(floor, np.float32(-np.inf)), np.nextafter(floor, np.float32(0))
    points = jnp.asarray([2 * floor, below, floor, above, floor / 2], jnp.float32)
    assert np.array_equal(fla_gdn.clamped(points), jnp.maximum(points, floor))
    passed = [float(jax.grad(fla_gdn.clamped)(point)) for point in points]
    assert passed == [0.0, 0.0, 1.0, 1.0, 1.0], passed
