"""DEX, the differential extension on chosen heads (`dew.nn.dex`, arXiv 2505.16333): its equations
against a plain float64 reference, forward and gradients, its annealed lambda, and the public path, a
loaded source with the extension attached."""


import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict

HEADS = (1, 3)


def draw(seed):
    rng = np.random.default_rng([0xDE, seed])
    attention = rng.standard_normal((4, 64, 4, 16)).astype(np.float32)
    projection = (rng.standard_normal((len(HEADS), 16, 16)) / np.sqrt(16)).astype(np.float32)
    strength = np.float32(rng.uniform(0.1, 0.9))
    cotangent = rng.standard_normal(attention.shape).astype(np.float32)
    return attention, projection, strength, cotangent


def moved_draw(variables, value_dim: int):
    """A draw of the extended decoder's variables with lambda and the projections moved off their start,
    beside a row of tokens and a cotangent on its logits."""
    variables = nn.unbox(variables)

    def draw(seed):
        rng = np.random.default_rng([0xDEC, seed])
        flat = flatten_dict(variables["params"])
        for key in flat:
            if key[-1] == "dex_lambda":
                flat[key] = jnp.asarray(rng.uniform(0.2, 0.8), flat[key].dtype)
            elif key[-1] == "dex_projection":
                drawn = rng.standard_normal(flat[key].shape) / np.sqrt(value_dim)
                flat[key] = jnp.asarray(drawn, flat[key].dtype)
        ids = jnp.asarray(rng.integers(0, 256, (2, 7)), jnp.int32)
        cotangent = jnp.asarray(rng.standard_normal((2, 7, 256)), jnp.float32)
        return {**variables, "params": unflatten_dict(flat)}, ids, cotangent
    return draw


