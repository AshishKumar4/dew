"""A whole decoder layer's fusion plan (`dew.nn.kernels.templates.layers`, row 9038): each body as the pass
weighs it, the layer flattened with each boundary a region crosses stated, and the checked-in plans as
planning makes them."""

import jax
import jax.numpy as jnp


def _gated(x, w):
    """A product and an activation behind its own custom derivative (`jax.nn.relu`'s), as a layer's MLP
    writes them."""
    return jax.nn.relu(x @ w)


def _shapes():
    return (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 1024), jnp.bfloat16))


