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

import dataclasses
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact, declared_seeds, indexed_recording, recording, with_gradients

from dew.nn.kernels.recurrence_chunk import chunk_gated_delta_rule, recurrent_delta_rule
from dew.nn.precision import l2norm as jax_l2norm
from tools.kda_reference import RECORDED, oracle_rule, rule_gradients, rule_inputs

B, S, H, D, E, K = 2, 7, 2, 4, 8, 4  # batch, tokens, heads, head dim, model width, conv kernel


def operands(seed: int):
    """A seed's float32 rule operands: decays below zero, gates in (0, 1), a nonzero initial state."""
    rng = np.random.RandomState(seed)
    q, k, v = (rng.randn(B, S, H, D) for _ in range(3))
    g = -np.abs(rng.randn(B, S, H, D)) * 0.7
    beta = 1 / (1 + np.exp(-rng.randn(B, S, H)))
    state = rng.randn(B, H, D, D) * 0.3
    return tuple(np.asarray(x, np.float32) for x in (q, k, v, g, beta, state))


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


@pytest.mark.check1_shards(seeds=40, per_task=8)
def test_an_unbounded_steep_decay_keeps_the_mild_pairs_after_it_interpreted():
    """Kimi delta attention without a decay bound (`KimiDeltaAttention(lower_bound=None)`, Kimi Linear's
    config) in bf16 on the recurrence template under the run's fast forms, interpreted, a key dimension's log
    decay of -2^26 at a token and mild ones (about -1) after it: its output, final memory and every operand's
    gradient, the steep token's log decay's among them (the clamp's, zero), on par from float64 (check 1)
    with fla's on the same draw, its steep decay -200 (as zero a decay in fp32 and in float64; at -2^26
    fla's one fp32 cumulative sum rounds the mild decays after it away). Its prefix is its rounded sum
    alone, its decays clamped where every pair across a token decays to zero (`mainloop.LOG2_DECAY_FLOOR`).
    Unclamped, the rounded prefix put -2^26 and a later -1 at one fp32 value, that pair's decay one where it
    is exp(-1) (row 12067). An fp32 call under the fast forms keeps the same rounded sum, clamped; under
    the accurate forms the compensated pair (`mainloop.prefix_limbs`). Its fast forms' reference is recorded
    fla-core (`fla_sites`): fla's port interpreted holds IEEE fp32, 50 to 85 times tighter than either's TF32
    (jsf-kdaplus3)."""
    from test_recurrence_chunk import chunk_on, formed, token_by_token

    from dew.nn.kernels import recurrence
    from dew.nn.kernels.recurrence_chunk import Chunk

    width, length = 16, 80
    hooks = recurrence.Hooks(decay='vector', scale=width ** -0.5, write_bound=1.0, unit_queries=True)

    def draw(seed):
        rng = np.random.default_rng([12067, seed])
        g = -rng.uniform(0.5, 1.5, (1, length, 1, width))
        # The steep token inside a chunk, mild tokens after it in the same chunk and the next.
        g[0, int(rng.integers(2, 48))] = -2.0 ** 26
        shape = (1, length, 1, width)
        query, key = (x / np.linalg.norm(x, axis=-1, keepdims=True) for x in rng.normal(size=(2, *shape)))
        query, key, value = (np.asarray(x, jnp.bfloat16) for x in (query, key, rng.normal(size=shape)))
        gate = np.asarray(1 / (1 + np.exp(-rng.normal(size=(1, length, 1)))), jnp.bfloat16)
        operands = Chunk(query, key, value, state=np.zeros((1, 1, width, width), np.float32),
                         log_decay=np.asarray(g, np.float32), beta=gate)
        return operands, (np.asarray(rng.normal(size=shape), jnp.bfloat16),
                          np.asarray(rng.normal(size=(1, 1, width, width)), np.float32))

    def floored(operands):
        return dataclasses.replace(operands, log_decay=jnp.maximum(operands.log_decay, -200.0))

    mosaic = formed('fast', partial(chunk_on, 'mosaic_gpu', hooks))
    fla = partial(chunk_on, 'fla', hooks)
    label = "kimi delta attention's unbounded steep then mild decays"
    assert_as_exact(jax.jit(with_gradients(mosaic)), jax.jit(with_gradients(lambda o: fla(floored(o)))), draw,
                    label, seeds=8, truth_fn=jax.jit(with_gradients(partial(token_by_token, hooks))))


def test_a_kimi_decays_gradient_of_a_small_cross_term_is_exact_interpreted():
    """Kimi delta attention's own pairs' log decay gradient on the recurrence template, interpreted, over
    two bf16 tokens of unit-basis keys `e0` (scale one, a zero memory and decays): the first writing `e0`
    under a gate of 2^-k (k drawn from 20 to 40), the second reading with `e0` and writing `e0` under a gate
    of one, a cotangent of one power of two on its output's first entry alone. The second token's write
    erases what the first left, so its decay's gradient is exactly zero and every log decay's gradient
    float64's exactly (powers of two throughout), which check 1 holds against the recurrence a token at a
    time: a token's own
    scores pair taken out of the decay's terms after they were summed in fp32 lost the cross term's 2^-k
    with it (base review 29b07fb60 F1, row 7906; restored beside the faint cross site's recording, row
    9073)."""
    from test_recurrence_chunk import chunk_on, token_by_token

    from dew.nn.kernels import recurrence
    from dew.nn.kernels.recurrence_chunk import Chunk

    hooks = recurrence.Hooks(decay='vector', scale=1.0)
    width = 16

    def draw(seed):
        rng = np.random.default_rng([9073, seed])
        basis = np.zeros((1, 2, 1, width), np.float32)
        basis[..., 0] = 1.0
        query = basis.copy()
        query[0, 0] = 0.0
        gates = jnp.asarray([[[2.0 ** -int(rng.integers(20, 41))], [1.0]]], jnp.float32)
        operands = Chunk(jnp.asarray(query, jnp.bfloat16), jnp.asarray(basis, jnp.bfloat16),
                         jnp.asarray(basis, jnp.bfloat16), state=jnp.zeros((1, 1, width, width), jnp.float32),
                         log_decay=jnp.zeros((1, 2, 1, width), jnp.float32), beta=gates)
        # The output's cotangent in its dtype (the operands' bf16), the final memory's in fp32.
        read = jnp.zeros((1, 2, 1, width), jnp.bfloat16).at[0, 1, 0, 0].set(2.0 ** -int(rng.integers(0, 8)))
        return operands, (read, jnp.zeros((1, 1, width, width), jnp.float32))

    def decays_gradient(run):
        # The log decays' gradient alone: the template's corrected values in its fast forms' bf16 leave
        # its final memory 1 + 2^-k where the recurrence's is one, which this cell does not hold.
        def gradient(operands, seeded):
            return with_gradients(lambda o: run(hooks, o))(operands, seeded)[1].log_decay
        return jax.jit(gradient)

    assert_as_exact(decays_gradient(partial(chunk_on, 'mosaic_gpu')), decays_gradient(token_by_token), draw,
                    "kimi delta attention's small cross term's decay gradient", seeds=8)


def test_a_decode_token_on_the_fused_step_is_the_layers_own():
    """A Kimi delta attention layer's decode tokens through the recurrence's fused step (the decode kernel
    named 'fused', interpreted on a CPU, its conv, gates and update in one launch), on par (check 1) with the
    layer's own unfused tokens, from the float64 layer's: the decode matrix's cell on a CPU
    (`delta_decode_matrix.on_par`)."""
    import delta_decode_matrix

    delta_decode_matrix.on_par(('sm90', 'kimi delta attention', 'fused', 'float32'))


def test_the_decay_clamps_derivative_is_its_forwards_at_and_around_the_fp32_floor():
    """The template's log decay clamp (`mainloop.clamped`) and the derivative its backward applies
    (`mainloop.clamped_gradient`) at fp32 values about its floor: the derivative is the forward's
    (`jax.grad` of the clamp) at every one, the floor's among them (a decay there kept, its gradient passed),
    and zero below, where the clamp moves the decay (row 12104)."""
    from dew.nn.kernels.templates.recurrence import mainloop

    floor = np.float32(mainloop.DECAY_FLOOR)
    below, above = np.nextafter(floor, np.float32(-np.inf)), np.nextafter(floor, np.float32(0))
    points = jnp.asarray([2 * floor, below, floor, above, floor / 2], jnp.float32)
    assert np.array_equal(mainloop.clamped(points), jnp.maximum(points, floor))
    passed = np.asarray(mainloop.clamped_gradient(points, jnp.ones_like(points)))
    assert np.array_equal(passed, [0.0, 0.0, 1.0, 1.0, 1.0]), passed
    for at, point in enumerate(points):
        assert passed[at] == jax.grad(mainloop.clamped)(point), (point, passed[at])
