"""PaTH attention (`dew.nn.kernels.path_attention`): its gate's running sums in either numerics form."""

import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import generation
from dew.nn.kernels.path_attention import path_attention
from dew.nn.numerics import Numerics


@pytest.mark.parametrize("forms", ["fast", "accurate"])
def test_a_packed_documents_gates_decay_its_own_keys_after_large_ones(forms):
    """Two packed documents of 8 tokens, the first's gates `-2^30` and the second's `-1`, no score but the
    gates' (zero queries and keys, an identity transform) and each value its own token's axis: each query
    of the second document weighs its own keys alone, the nearer the more (`e^-(i - j)`), its running sums
    restarting at its first token, where a whole row's would round each to `-2^33` and weigh them alike."""
    length = 16
    query = key = jnp.zeros((1, length, 1, 8))
    w = jnp.ones((1, length, 1, 8))
    beta = jnp.zeros((1, length, 1))
    value = jnp.eye(length)[None, :, None, :]
    gate = jnp.where(jnp.arange(length) < 8, -2.0 ** 30, -1.0)[None, :, None]
    starts = jnp.zeros((1, length), bool).at[:, 0].set(True).at[:, 8].set(True)
    with generation.run_precision(Numerics(forms=forms)):
        weights = np.asarray(path_attention(query, key, value, w, beta, gate, starts=starts))[0, :, 0]
    for i in range(9, length):
        assert (weights[i, :8] == 0).all() and (weights[i, i + 1:] == 0).all(), weights[i]
        assert (np.diff(weights[i, 8:i + 1]) > 0).all(), weights[i]
