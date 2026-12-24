"""`gemm.gemm` under `jax.vmap`: batch dimensions folded into one launch's groups, singleton-group
sides and named kernel kept, an unfolded call's named kernel lowered."""


import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook


@jax.custom_vjp
def _reverse_only(acc):
    """An identity epilogue that defines reverse mode alone: its pullback `acc * dy`, no forward mode."""
    return acc


_reverse_only.defvjp(lambda acc: (acc, acc), lambda acc, dy: (acc * dy,))


def test_a_vmapped_products_reverse_only_epilogue_takes_its_own_pullback():
    """A `Hook` epilogue, `_reverse_only` a custom_vjp identity: the batch traced its forward derivative for
    its output's type and refused the hook (row 15230)."""
    rng = np.random.default_rng(15230)
    x = jnp.asarray(rng.integers(-2, 3, size=(3, 128, 64)), jnp.float32)
    w = jnp.asarray(rng.integers(-2, 3, size=(64, 128)), jnp.float32)

    def one(rows):
        return gemm.gemm(rows, w, epilogue=Hook(_reverse_only), out_dtype=jnp.float32, interpret_on_cpu=True)

    mapped = jax.vmap(one)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        got = jax.grad(lambda x: jnp.sum(mapped(x)))(x)
    weights = np.asarray(w, np.float64)
    want = np.asarray(x, np.float64) @ weights @ weights.T
    np.testing.assert_array_equal(np.asarray(got, np.float64), want)
