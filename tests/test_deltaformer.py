"""DeltaFormer's attention on the attention template (row 1450, `dew.nn.kernels.deltaformer`)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from reference_error import FEWEST_SEEDS, assert_as_exact, with_gradients

from dew.nn.kernels import deltaformer, generation

DOCUMENTS = {0: (0, 5, 16, 33), 1: (0, 21)}
"""Each packed row's documents' first tokens: one on a step's first token (16), the others inside a step."""


@pytest.mark.parametrize(('packed', 'dtype'),
                         [(False, jnp.float32), (True, jnp.float32), (True, jnp.bfloat16)],
                         ids=['one', 'packed', 'packed-bf16'])
def test_deltaformer_on_the_template_trains_as_the_recurrence(packed, dtype):
    """`deltaformer` over steps of 16 tokens (40 tokens, the last step ragged), one sequence and packed
    documents (`DOCUMENTS`), fp32 and bf16: its output and every operand's gradient on par with the
    recurrence a token at a time's (`recurrent_deltaformer`) from float64 (check 1), each step's earlier
    tokens one attention call joined with its own pairs into one softmax, a document starting inside a step
    reading none of the tokens before it. A score hidden from its row (a later token's, 100 where the row's
    visible ones are 0) weighs nothing in either direction: every gradient finite. A bf16 call keeps its
    corrected values wide: a correction of 1/512 of a value reads through to the output's rounding as the
    recurrence's (its corrected values rounded to bf16 read it as nothing)."""
    batch, length, heads, width = 2, 40, 2, 16
    starts = None
    if packed:
        starts = jnp.zeros((batch, length), bool)
        for row, firsts in DOCUMENTS.items():
            starts = starts.at[row, list(firsts)].set(True)

    def drawn(seed):
        keys = jax.random.split(jax.random.key(seed), 5)
        q, k, v, cotangent = (jax.random.normal(key, (batch, length, heads, width), dtype)
                              for key in (*keys[:3], keys[4]))
        return q, k, v, jax.nn.sigmoid(jax.random.normal(keys[3], (batch, length, heads))), cotangent

    def run(fn):
        return jax.jit(with_gradients(functools.partial(fn, starts=starts)))

    ours = run(functools.partial(deltaformer.deltaformer, chunk=16))
    assert_as_exact(ours, run(deltaformer.recurrent_deltaformer), drawn,
                    f"DeltaFormer on the template, packed={packed}, {jnp.dtype(dtype).name}",
                    seeds=FEWEST_SEEDS)
    hidden = jnp.zeros((batch, length, heads, width), dtype)
    q, k = hidden.at[:, 0].set(5), hidden.at[:, 1].set(5)
    leaves = ours(q, k, hidden.at[:, :, :, 0].set(1), jnp.full((batch, length, heads), 0.5), hidden + 1)
    assert all(np.isfinite(np.asarray(leaf, np.float32)).all() for leaf in jax.tree.leaves(leaves))
    if dtype == jnp.bfloat16:
        values = hidden.at[:, :3, :, 0].set(jnp.asarray([1, 1, -2], dtype)[None, :, None])
        gates = jnp.zeros((batch, length, heads)).at[:, 1].set(2.0 ** -9)
        for out in (ours(hidden, hidden, values, gates, hidden)[0],
                    run(deltaformer.recurrent_deltaformer)(hidden, hidden, values, gates, hidden)[0]):
            assert float(out[0, 2, 0, 0]) != 0.0, out[0, :3, 0, 0]


@COMPILES_ON_CPU
@pytest.mark.parametrize('target', ['sm80', 'sm90'])
def test_a_deltaformers_training_step_lowers_for_a_gpu_whose_rime_attention_declines_it(target):
    """DeltaFormer's attention, its forward and its gradient, lowered for a compile-only A100 and H100
    (`kernel_compile.lowered_for`): its attends, fp32 prefills Rime's attention declines on every GPU, walk
    that launch's meaning in XLA (`composites.meaning`), each reporting its route, the attention's Rime
    launch or that walk (`blockwise`); a declined launch traced for the GPU raised there
    (`composites.CompositeDeclined`), every DeltaFormer call on an sm80 or later GPU."""
    from kernel_compile import lowered_for

    shaped = jax.ShapeDtypeStruct((1, 96, 2, 32), jnp.bfloat16)

    def loss(query, key, value):
        return jnp.sum(deltaformer.deltaformer(query, key, value).astype(jnp.float32))

    with generation.routes() as found:
        lowered_for(jax.grad(loss, argnums=(0, 1, 2)), (shaped, shaped, shaped), target)
    attended = {route.kernel for route in found if route.choice == generation.Choice.ATTENTION}
    assert attended and attended <= {'rime', 'blockwise'}, found
