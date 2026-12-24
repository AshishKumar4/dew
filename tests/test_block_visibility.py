"""Block-causal attention layers (`AttentionMixer.bidirectional_blocks`, `bidirectional_images`): each token
of a block (`AttentionMetadata.block_groups`, `image_groups`) sees the block's later tokens too, within its
document, on the layers that read them, and every other layer stays causal; a window bounds an image's keys
behind the query and not a block's. A layer reads exactly the keys the rule keeps, written out here apart
from Dew (`block_causal`), its QK-Clip maxima taken over them: over packed documents, over windows shorter
than a block or an image, with padding inside the row, and on a layer reading both groups. A cached rollout
decodes on par with the full pass (check 1), its cache keeping each slot's groups, so a block's token reads
the block's earlier keys past the window from any earlier call. A non-causal kind keeps its kernel, a
server keeps a block layer's prefill apart, and a prediction depth reads the groups of the tokens it reads.
"""

import jax
import jax.numpy as jnp
import numpy as np
from block_support import VOCAB, model
from model_support import attending

from dew.layout import coordinates
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels import generation
from dew.nn.mixers import AttentionMixer

LENGTH = 8


SEGMENTS = np.asarray([[1, 1, 1, 2, 2, 2, 2, 0], [1, 1, 1, 1, 2, 2, 2, 2]], np.int32)


def rollout(decoder, calls, **groups):
    """`decoder`'s logits over a row's tokens fed through its cache in `calls`, each a slice of the tokens
    with its slice of `groups`, as a function of its variables and tokens, compiled."""
    def run(params, ids):
        _, made = decoder.apply(params, ids.shape[0], method="init_cache", mutable=["cache"])
        cache, logits = made["cache"], []
        for lo, hi in calls:
            out, mutated = decoder.apply({**params, "cache": cache}, ids[:, lo:hi], decode=True,
                                         mutable=["cache"], **{name: value[:, lo:hi]
                                                               for name, value in groups.items()})
            cache = mutated["cache"]
            logits.append(out)
        return jnp.concatenate(logits, axis=1)
    return jax.jit(run)


WHOLE = np.asarray([[0, 0, 0, 1, 1, 1, 1, -1], [2, 2, 2, 2, 3, 3, 3, 3]], np.int32)
"""`SEGMENTS`' documents each one whole block, its padding in none."""


def test_whole_blocks_route_as_the_non_causal_call_by_documents():
    """A block layer reading whole blocks (`AttentionMetadata.whole_blocks`) computes bitwise what a
    non-causal decoder computes over the documents, and its fp32 call routes as that decoder's does on an
    H100 (its fp32 cell's kernel, `attention_kernels.DECLARED`, which takes a non-causal call by documents,
    where block groups' spans fall outside every receipt's timed calls to Rime's launch; its bf16 cell holds
    no call of documents)."""
    kinds = {"full_attention": {"mixer": AttentionMixer(bidirectional_blocks=True)}}
    decoder = model(**kinds)
    ids = jax.random.randint(jax.random.key(0), (2, LENGTH), 0, VOCAB)
    params = attending("xla")(decoder.init)(jax.random.key(1), ids)
    segments, blocks = jnp.asarray(SEGMENTS), jnp.asarray(WHOLE)

    @attending("xla")
    def states(decoder, **fields):
        return np.asarray(decoder.apply(params, ids, coordinates=coordinates(ids.shape, segments=segments),
                                        method=CausalTransformer.hidden_states, **fields))

    np.testing.assert_array_equal(states(decoder, block_groups=blocks, whole_blocks=True),
                                  states(decoder.clone(causal=False)))

    def routes(decoder, **fields):
        # Its fp32 products declared TF32's, as Rime's attention computes them (`TF32_PRODUCTS`), the
        # suite's run declaring IEEE fp32's: a call spans alone take reaches Rime's launch.
        wide = decoder.clone(dtype="float32", head_dim=64)
        shapes = jax.eval_shape(lambda: wide.init(jax.random.key(1), ids))
        with (generation.assumed("sm90"), jax.default_matmul_precision("tensorfloat32"),
              generation.routes() as found):
            laid = coordinates(ids.shape, segments=segments)
            jax.jit(lambda params: wide.apply(params, ids, coordinates=laid,
                                              method=CausalTransformer.hidden_states, **fields)).trace(shapes)
        return [(route.choice, route.kernel) for route in found]

    assert routes(decoder, block_groups=blocks, whole_blocks=True) == routes(decoder.clone(causal=False))
    assert routes(decoder, block_groups=blocks) != routes(decoder.clone(causal=False))
