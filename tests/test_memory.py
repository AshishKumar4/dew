"""The in-context memory (`dew.nn.memory`, ledger 1645) as a function: each configuration against its
paper's update equations, written out token by token (`memory_support.written`), at check 1 against
float64; the chunk-parallel computation against the token-by-token one; the linear memories on the
shared recurrence against their general path; packed documents as each alone; a decode, and a cached
packed prefill, as the full pass; the outer gradients through a self-generated target; a zero step size
reading the initial network; and an orthogonalized step. Its compositions are
`test_memory_composition`'s."""


import jax
import jax.numpy as jnp
from flax import linen as nn

from dew.nn.memory import ResidualMemory


def test_a_residual_memory_built_by_position_reads_its_fields_as_given():
    """`ResidualMemory(None, "gelu", True, dtype)` is a linear memory with its layer norm, its fourth field
    its dtype and its bias at its default (train 1484's review: a bias field ahead of `dtype` took the
    fourth, a None dropping the bias, a bfloat16 computing in float32)."""
    # The fields an earlier memory was given by position: `hidden`, `activation`, `norm` and `dtype`.
    earlier = (None, "gelu", True)
    params = ResidualMemory(*earlier, None).init(jax.random.key(0), jnp.ones((1, 4)))
    assert set(params["params"]["down"]) == {"kernel", "bias"}
    narrow = ResidualMemory(*earlier, jnp.bfloat16)
    x = jnp.ones((1, 4), jnp.bfloat16)
    assert jnp.result_type(narrow.apply(narrow.init(jax.random.key(0), x), x)) == jnp.bfloat16
