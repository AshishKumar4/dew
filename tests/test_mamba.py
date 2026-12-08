"""Mamba's selective scan and a `MambaForCausalLM` checkpoint against
transformers 5.16.1: tools/mamba_reference.py writes tests/fixtures/hf/mamba-tiny."""

import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from forks_support import LAYOUTS, assert_forks_as_own_rows
from reference_error import FEWEST_SEEDS, assert_as_exact
from selective_support import RATES_PAST_THE_RANGE, rate_past_the_range, stepwise

from dew.interop import Pretrained
from dew.nn.kernels import recurrence_algebra, recurrence_chunk
from dew.nn.mixers.mamba import Mamba, selective_scan

ROOT = Path(__file__).parent / 'fixtures' / 'hf'
TINY = ROOT / 'mamba-tiny'


def load():
    return Pretrained.load(TINY, dtype='float32')


def operands(length=11, channels=16, state=4, seed=0):
    keys = jax.random.split(jax.random.key(seed), 6)
    return (jax.random.normal(keys[0], (2, length, channels)),
            jax.nn.softplus(jax.random.normal(keys[1], (2, length, channels))),
            -jnp.exp(jax.random.normal(keys[2], (channels, state))),
            jax.random.normal(keys[3], (2, length, state)), jax.random.normal(keys[4], (2, length, state)),
            jax.random.normal(keys[5], (channels,)))


def decayed(fn):
    """`fn(x, dt, A, B, C, D, state)` as `run(x, dt, A, B, C, D, state, cotangent)`, which returns its output
    and the gradients of the decay's step and rate `(dt, A)` under the cotangent: the operands a decay's form
    reaches."""
    def run(x, dt, A, B, C, D, state, cotangent):
        out, pull = jax.vjp(lambda dt, A: fn(x, dt, A, B, C, D, state), dt, A)
        return out, *pull(cotangent)

    return run


def channelled(fn, leaf):
    """`fn(x, dt, A, B, C, D, state)` as `run(x, dt, A, B, C, D, state, cotangent)`, which returns the
    gradient of `B` or of `C` (`leaf`) under the cotangent alone: each a sum over the channels of its own
    transpose, measured apart (row 8563)."""
    def run(x, dt, A, B, C, D, state, cotangent):
        moving = {"B": B, "C": C}

        def scanned(value):
            given = {**moving, leaf: value}
            return fn(x, dt, A, given["B"], given["C"], D, state)

        _, pull = jax.vjp(scanned, moving[leaf])
        return pull(cotangent)[0]

    return run


@pytest.mark.parametrize('leaf', ['B', 'C'])
@pytest.mark.parametrize('case', RATES_PAST_THE_RANGE)
def test_a_scans_b_and_c_gradients_sum_their_channels_as_the_recurrence(case, leaf):
    """The gradient of B and of C, each apart (`channelled`), of the chunked scan at a rate past float32's
    range (`rate_past_the_range`, 128 channels): on par from float64 with the recurrence a token at a time
    (`stepwise`, check 1), their channel sums paired as its autodiff's. C's: where the readout's transpose
    summed 128 channels in a dot, red here (row 8563). B's: a parity guard on the write's spread, which
    XLA:CPU's reduce of a broadcast's transpose held before too."""
    def scan(x, dt, A, B, C, D, state):
        return selective_scan(x, dt, A, B, C, D, state=state, chunk_size=16)

    exact = jax.jit(channelled(stepwise, leaf))
    assert_as_exact(jax.jit(channelled(scan, leaf)), exact, functools.partial(rate_past_the_range, case),
                    f"the chunked scan's {leaf} gradient at a rate past float32's range, {case}",
                    seeds=FEWEST_SEEDS, truth_fn=exact)


@pytest.mark.parametrize('case', RATES_PAST_THE_RANGE)
@pytest.mark.parametrize('chunk', [16, 64])
def test_a_rate_past_float32s_range_scans_as_the_recurrence(chunk, case):
    """A scan whose rate `A log2(e)` passes float32's range over a ragged chunk (`rate_past_the_range`): its
    output, final state and its decay's step's and rate's gradients (`decayed`) on par from float64 with the
    recurrence a token at a time (`stepwise`, check 1), where the rate taken to base 2 before the step was
    -inf and a padded token's zero step made its decay NaN (row 8491), and under steps of 2^-126 each decay
    e^-3, which no clamp of that rate gives (row 8609). Its B's and C's gradients there are their own cell's
    (`test_a_scans_b_and_c_gradients_sum_their_channels_as_the_recurrence`)."""
    def scan(x, dt, A, B, C, D, state):
        return selective_scan(x, dt, A, B, C, D, state=state, chunk_size=chunk)

    exact = jax.jit(decayed(stepwise))
    assert_as_exact(jax.jit(decayed(scan)), exact, functools.partial(rate_past_the_range, case),
                    f"the chunked scan at a rate past float32's range, {case}, chunks of {chunk}",
                    seeds=FEWEST_SEEDS, truth_fn=exact)


DECODE_SEEDS = 8
"""The layer's cached decode's declared check-1 seeds against its parallel forward at each step's width,
sized by `seeds_for` on armada."""


SPLIT_SEEDS = {"all_valid": 64, "right_padded": 64, "left_padded": 64, "gaps": 64, "packed": 64,
               "empty_shard": 64, "empty_shard_packed": 64}
"""Each row's declared draws."""


FORKED_GRADIENT_SEEDS = {"permuted": 64, "one token each": 64, "tree": 64}
"""Check 1's declared seeds for the Mamba layer's gradients over forks by layout (`forks_support`), sized by
`seeds_for` on armada."""


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_documents_that_continue_another_read_its_state_and_history_as_their_own_rows_do(layout):
    """The Mamba layer over forks (`dew.batch.Forks`) gives each document's tokens, and the gradients
    through them, what its own row of its ancestors and itself gives (check 1; `forks_support`): its
    selective scan enters each document's own state (`recurrence_chunk.selective_scan`'s `entered`). Over 32
    rows, where JAX's own fp32 sum of its skip's gradient parted the arms (`D` 1.63 to 1.78 times its own
    rows' error), which Dew's one broadcast sums alike (`precision.broadcast_summed`, row 14320); at widths
    whose step projection's gradient check 1 resolves at its declared seeds under the gate's switch (its
    kernel `[2, 16]` sized 128 to over 512 seeds there, `[8, 32]` 32)."""
    mixer = Mamba(emb_features=16, intermediate_size=32, state_size=4, time_step_rank=8, chunk_size=4)
    variables = jax.jit(mixer.init)(jax.random.key(0), jnp.ones((1, 4, 16), jnp.float32))
    assert_forks_as_own_rows(mixer, variables, 16, layout, "Mamba", rows=32,
                             gradient_seeds=FORKED_GRADIENT_SEEDS[layout])


def test_a_step_formed_in_the_scan_is_the_step_formed_before_it():
    """The selective scan given the step's pre-activation and its bias (`recurrence_chunk.selective_scan`'s
    `dt_bias`, row 15339) on the portable math: its output, final state and every input's gradient, the
    pre-activation's and the bias's (summed over every token in fp32, `precision.biased`, row 14320)
    included, those of the step `recurrence_algebra.selective_step` formed before it, bit for bit, at bf16
    pre-activations as a 16-bit layer's `dt_proj` gives them: a layer's forward and gradients as they were
    where its step projection formed the step."""
    x, _, A, B, C, D = operands(length=24)
    pre = jax.random.normal(jax.random.key(15339), x.shape).astype(jnp.bfloat16)
    bias = jax.random.normal(jax.random.key(15340), (x.shape[-1],)) - 3.0

    def stepped(x, pre, A, B, C, D, bias):
        return recurrence_chunk.selective_scan(x, pre, A, B, C, D, None, None, portable=selective_scan,
                                               dt_bias=bias)

    def formed(x, pre, A, B, C, D, bias):
        step = recurrence_algebra.selective_step(pre, bias)
        return recurrence_chunk.selective_scan(x, step, A, B, C, D, None, None, portable=selective_scan)

    given = (x, pre, A, B, C, D, bias)
    shapes = jax.eval_shape(formed, *given)
    cotangent = tuple(jax.random.normal(jax.random.key(seed), shape.shape, shape.dtype)
                      for seed, shape in enumerate(shapes))
    def pulled(fn):
        out, pull = jax.vjp(fn, *given)
        return (*out, *pull(cotangent))

    for found, expected in zip(pulled(stepped), pulled(formed), strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
