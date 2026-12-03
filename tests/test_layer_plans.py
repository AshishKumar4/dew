"""A whole decoder layer's fusion plan (`dew.nn.kernels.templates.layers`, row 9038): each body as the pass
weighs it, the layer flattened with each boundary a region crosses stated, and the checked-in plans as
planning makes them."""

import jax
import jax.numpy as jnp

from dew.nn.kernels import generation
from dew.nn.kernels.templates import layers


def _gated(x, w):
    """A product and an activation behind its own custom derivative (`jax.nn.relu`'s), as a layer's MLP
    writes them."""
    return jax.nn.relu(x @ w)


def _shapes():
    return (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 1024), jnp.bfloat16))


def _scaled_by_an_array(x, w, scale):
    """A projection times a scalar array: an epilogue the template refuses (`fused_gemm`'s
    'value_off_axes'), so the pass fuses the product alone."""
    return (x @ w) * scale


def test_a_forced_epilogue_the_template_refuses_is_reported_with_its_stage_and_refusal():
    """A projection times a scalar array with its epilogue forced to the template's (`gemm_epilogue`
    'fused'), which refuses it before any route is chosen (`fused_gemm.Analysis.refused`): its variant
    holding the multiply reports the epilogue stage and the refusal, not a bare product with none."""
    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16),
              jax.ShapeDtypeStruct((), jnp.bfloat16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gemm_epilogue="fused"):
        (found,) = layers.plan(jax.make_jaxpr(_scaled_by_an_array)(*shapes).jaxpr).today
    whole = found.variants[0]
    assert whole.stages == ("product", "epilogue") and whole.refused and not whole.takes, whole


