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
from flax.typing import Dtype
from memory_support import GRADIENT_SEEDS

from dew.nn.memory import ResidualMemory

SEEDS = {"self-generated gradients": 512, "decoded gated_linear_attention": 32,
         **{f"{name} gradients": seeds for name, seeds in GRADIENT_SEEDS.items()}}
"""The sites' declared seeds where `seeds_for` on armada, each reference compared with itself, sizes them
past `MEMORY_SEEDS`: the self-modifying memory's gradients, every parameter's leaf, at 512, a linear
memory with retention decoding token by token at 32, and the linear memories' gradients over calls of one
document (`GRADIENT_SEEDS`)."""


class Product(nn.Module):
    """`k W`, a linear memory's function as a network of this test's own, which the layer runs on its
    general path rather than the shared recurrence."""

    dtype: Dtype | None = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        kernel = self.param("kernel", nn.initializers.lecun_normal(), (x.shape[-1], x.shape[-1]))
        return jnp.dot(x, kernel.astype(self.dtype or x.dtype))


def formed(run):
    """`run` with an in-context memory's call of one document chosen onto its mini-batched form
    (`generation.Choice.MEMORY_FORM`), which refuses a call the form cannot take: a site's arm that runs the
    form, configured, not derived."""
    from dew.nn.kernels import generation

    def chosen(*args):
        with generation.chosen(memory_form="form"):
            return run(*args)
    return chosen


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


