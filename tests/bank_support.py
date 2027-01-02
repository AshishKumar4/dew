"""Nested decoder-bank fixtures and sources that record selected layer reads."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from dew.batch import merge
from dew.inference.banks import at_namespace, entry_tree, in_namespace, narrowed
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.multimodal import MultimodalTransformer
from dew.nn.vision import GemmaProjector, SiglipVision


def fixture(kind):
    """`kind`'s banked model ('root' a decoder, else its Gemma 3 multimodal wrapper), its variables, a
    prompt's tokens, its image indices and media: a decoder of runs of two layers, which its test runs
    scanned (`scanned_stacks`), as its banks read them. Its init is one program, where op by op each
    primitive compiled apart."""
    text = CausalTransformer(vocab_size=32, emb_features=16, num_layers=4,
                             num_heads=2, num_kv_heads=2, head_dim=8, mlp_features=32,
                             max_seq_len=16, bank_layers=2,
                             dtype=jnp.float32)
    tokens = jnp.asarray([[2, 1, 3, 4]], jnp.int32)
    indices = jnp.asarray([[-1, 0, -1, -1]], jnp.int32)
    media = {"pixel_values": jnp.linspace(-0.5, 0.5, 3 * 8 * 8).reshape(1, 1, 3, 8, 8)}
    if kind == "root":
        return text, nn.unbox(jax.jit(text.init)(jax.random.key(0), tokens)), tokens, indices, media
    vision = SiglipVision(hidden_size=16, intermediate_size=32, num_layers=1,
                         num_heads=2, image_size=8, patch_size=4)
    projection = GemmaProjector(text_width=16,
                               patches_per_side=2, tokens_per_side=1)
    model = MultimodalTransformer(text, vision, projection, family="gemma3", image_token_id=1,
                                  dtype=jnp.float32)
    variables = jax.jit(model.init)(jax.random.key(0), tokens, image_indices=indices, conditioning=media)
    return model, nn.unbox(variables), tokens, indices, media


def identical(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for value, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert value.dtype == reference.dtype
        np.testing.assert_array_equal(value, reference)


def unpack(store, sites, shapes):
    logical = narrowed(store, entry_tree(shapes, sites))
    for site in sites:
        logical = merge(logical, at_namespace(
            site.view.unstack(in_namespace(store, site.namespace)), site.namespace))
    return logical


def scores(model, variables, tokens, indices, media):
    if isinstance(model, MultimodalTransformer):
        return model.apply(variables, tokens, image_indices=indices, conditioning=media)
    return model.apply(variables, tokens)
