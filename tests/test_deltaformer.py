"""DeltaFormer's attention on the attention template (row 1450, `dew.nn.kernels.deltaformer`)."""

import functools

import jax
import jax.numpy as jnp
import pytest
from reference_error import FEWEST_SEEDS, assert_as_exact, with_gradients

from dew.nn.kernels import deltaformer

DOCUMENTS = {0: (0, 5, 16, 33), 1: (0, 21)}
"""Each packed row's documents' first tokens: one on a step's first token (16), the others inside a step."""


@pytest.mark.parametrize('packed', [False, True], ids=['one', 'packed'])
def test_deltaformer_on_the_template_trains_as_the_recurrence(packed):
    """`deltaformer` over steps of 16 tokens (40 tokens, the last step ragged), one sequence and packed
    documents (`DOCUMENTS`): its output and every operand's gradient on par with the recurrence a token at a
    time's (`recurrent_deltaformer`) from float64 (check 1): each step's earlier tokens one attention call
    (`attention_route.attend`'s rows' maximum and denominator) joined with its own pairs into one softmax,
    and a document starting inside a step reading none of the tokens before it."""
    batch, length, heads, width = 2, 40, 2, 16
    starts = None
    if packed:
        starts = jnp.zeros((batch, length), bool)
        for row, firsts in DOCUMENTS.items():
            starts = starts.at[row, list(firsts)].set(True)

    def drawn(seed):
        keys = jax.random.split(jax.random.key(seed), 5)
        q, k, v, cotangent = (jax.random.normal(key, (batch, length, heads, width))
                              for key in (*keys[:3], keys[4]))
        return q, k, v, jax.nn.sigmoid(jax.random.normal(keys[3], (batch, length, heads))), cotangent

    def run(fn):
        return jax.jit(with_gradients(functools.partial(fn, starts=starts)))

    assert_as_exact(run(functools.partial(deltaformer.deltaformer, chunk=16)),
                    run(deltaformer.recurrent_deltaformer), drawn,
                    f"DeltaFormer on the template, packed={packed}", seeds=FEWEST_SEEDS)
