"""Selective scan gradients, step formation and forked Mamba continuations."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from forks_support import LAYOUTS, assert_forks_as_own_rows

from dew.nn.kernels import recurrence_algebra, recurrence_selective
from dew.nn.mixers.mamba import Mamba, selective_scan


def operands(length=11, channels=16, state=4, seed=0):
    keys = jax.random.split(jax.random.key(seed), 6)
    return (jax.random.normal(keys[0], (2, length, channels)),
            jax.nn.softplus(jax.random.normal(keys[1], (2, length, channels))),
            -jnp.exp(jax.random.normal(keys[2], (channels, state))),
            jax.random.normal(keys[3], (2, length, state)), jax.random.normal(keys[4], (2, length, state)),
            jax.random.normal(keys[5], (channels,)))


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_documents_that_continue_another_read_its_state_and_history_as_their_own_rows_do(layout):
    """The Mamba layer over forks (`dew.layout.Forks`) gives each document's tokens, and the gradients through
    them, what its own row of its ancestors and itself gives (check 1; `forks_support`): its selective scan
    enters each document's own state (`recurrence_selective.selective_scan`'s `entered`). Over 32 rows, where
    JAX's own fp32 sum of its skip's gradient parted the arms (`D` 1.63 to 1.78 times its own rows' error),
    which Dew's one broadcast sums alike (`precision.broadcast_summed`, row 14320); at widths whose step
    projection's gradient check 1 resolves at its declared seeds under the gate's switch (its kernel `[2, 16]`
    sized 128 to over 512 seeds there, `[8, 32]` 32)."""
    mixer = Mamba(emb_features=16, intermediate_size=32, state_size=4, time_step_rank=8, chunk_size=4)
    variables = jax.jit(mixer.init)(jax.random.key(0), jnp.ones((1, 4, 16), jnp.float32))
    assert_forks_as_own_rows(mixer, variables, 16, layout, "Mamba", rows=32,
                             gradient_seeds=64)


def test_a_step_formed_in_the_scan_is_the_step_formed_before_it():
    """The selective scan given the step's pre-activation and its bias
    (`recurrence_selective.selective_scan`'s `dt_bias`, row 15339) on the portable math: its output, final
    state and every input's gradient, the pre-activation's and the bias's (summed over every token in fp32,
    `precision.biased`, row 14320) included, those of the step `recurrence_algebra.selective_step` formed
    before it, bit for bit, at bf16 pre-activations as a 16-bit layer's `dt_proj` gives them: a layer's
    forward and gradients as they were where its step projection formed the step."""
    x, _, A, B, C, D = operands(length=24)
    pre = jax.random.normal(jax.random.key(15339), x.shape).astype(jnp.bfloat16)
    bias = jax.random.normal(jax.random.key(15340), (x.shape[-1],)) - 3.0

    def stepped(x, pre, A, B, C, D, bias):
        return recurrence_selective.selective_scan(x, pre, A, B, C, D, None, None, portable=selective_scan,
                                                   dt_bias=bias)

    def formed(x, pre, A, B, C, D, bias):
        step = recurrence_algebra.selective_step(pre, bias)
        return recurrence_selective.selective_scan(x, step, A, B, C, D, None, None, portable=selective_scan)

    given = (x, pre, A, B, C, D, bias)
    shapes = jax.eval_shape(formed, *given)
    cotangent = tuple(jax.random.normal(jax.random.key(seed), shape.shape, shape.dtype)
                      for seed, shape in enumerate(shapes))
    def pulled(fn):
        out, pull = jax.vjp(fn, *given)
        return (*out, *pull(cotangent))

    for found, expected in zip(pulled(stepped), pulled(formed), strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
