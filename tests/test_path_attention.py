"""PaTH attention (`dew.nn.kernels.path_attention`): its gate's running sums in the fast forms."""

import jax.numpy as jnp
import numpy as np

from dew.nn.kernels.path_attention import _restarted_sums


def test_the_fast_forms_gate_sums_restart_at_each_packed_document():
    """Two packed documents, the first's gates `-2^30`: the second's running sums are its own alone, exact
    (integers fp32 holds), where a whole row's would round each to `-2^33` and every difference within the
    second document to 0."""
    gate = jnp.concatenate([jnp.full((8,), -2.0 ** 30), -jnp.arange(1.0, 9.0)])[None]
    starts = jnp.zeros((1, 16), bool).at[:, 0].set(True).at[:, 8].set(True)
    sums = np.asarray(_restarted_sums(gate, starts))
    expected = np.concatenate([-(2.0 ** 30) * np.arange(1, 9), -np.cumsum(np.arange(1.0, 9.0))])[None]
    assert np.array_equal(sums, expected), sums
