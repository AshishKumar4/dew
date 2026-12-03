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
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from block_support import VOCAB, block_causal, model
from model_support import attending

from dew.batch import coordinates
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels import generation
from dew.nn.mixers import AttentionMixer

LENGTH = 8


BLOCKS = np.asarray([[-1, 0, 0, 0, -1, 1, 1, -1], [2, 2, -1, 3, 3, 3, 3, -1]], np.int32)
IMAGES = np.asarray([[4, 4, 4, 4, 4, -1, -1, -1], [-1, -1, -1, -1, -1, 5, 5, 5]], np.int32)
SEGMENTS = np.asarray([[1, 1, 1, 2, 2, 2, 2, 0], [1, 1, 1, 1, 2, 2, 2, 2]], np.int32)
GAPS = np.asarray([[1, 0, 0, 1, 1, 1, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1]], bool)
WINDOWED = np.asarray([[-1, -1, -1, 0, 0, -1, -1, -1], [0, 0, 0, -1, 1, 1, -1, -1]], np.int32)

LAYOUTS = {
    "blocks": ({"full_attention": {"mixer": AttentionMixer(bidirectional_blocks=True)}},
               {"block_groups": BLOCKS}, block_causal(BLOCKS)),
    "blocks-across-documents": ({"full_attention": {"mixer": AttentionMixer(bidirectional_blocks=True)}},
                                {"block_groups": BLOCKS, "segment_ids": SEGMENTS},
                                block_causal(BLOCKS, segments=SEGMENTS)),
    "images-and-blocks": ({"full_attention": {"mixer": AttentionMixer(bidirectional_images=True,
                                                                      bidirectional_blocks=True)}},
                          {"block_groups": BLOCKS, "image_groups": IMAGES}, block_causal(BLOCKS, IMAGES)),
    "images-and-blocks-past-a-window": (
        {"sliding_attention": {"window": 2, "mixer": AttentionMixer(bidirectional_images=True,
                                                                    bidirectional_blocks=True)}},
        {"block_groups": BLOCKS, "image_groups": IMAGES}, block_causal(BLOCKS, IMAGES, window=2)),
    "window-over-padding": ({"sliding_attention": {"window": 2,
                                                   "mixer": AttentionMixer(bidirectional_blocks=True)}},
                            {"block_groups": WINDOWED, "attention_mask": GAPS},
                            block_causal(WINDOWED, valid=GAPS, window=2)),
    "images-over-padding": ({"sliding_attention": {"window": 2,
                                                   "mixer": AttentionMixer(bidirectional_images=True)}},
                            {"image_groups": WINDOWED, "attention_mask": GAPS},
                            block_causal(images=WINDOWED, valid=GAPS, window=2)),
}
"""Each layout's kind, call fields and the keys the rule keeps. Past a window of two, the first row's image
of five tokens sees only its keys ahead and the one behind, and its second row's block of four sees all of
itself. Over padding, the first row holds padding between query 3 and key 0, which a window of two real
tokens keeps, where one of two slots would drop it; the second row's three-token run is a block read whole
or an image its window cuts."""


HF = Path(__file__).parent / "fixtures" / "hf"
BLOCKED = {"attention": {"full_attention": "block_bidirectional"}}


CALLS = ((0, 4), (4, 8), (8, 9), (9, 10), (10, 11), (11, 12))
"""A cached rollout's calls over twelve tokens: a prefill of four, a cached call of four, then single
steps."""
"""Blocks and images inside each call, as a cached rollout reads them: a block a call splits sees, in its
earlier call, none of its later tokens, which that call does not hold."""
CACHED_SEEDS = 16
"""Check 1's declared seeds for the cached rollout, sized by `seeds_for`."""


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


"""Calls over a row, its blocks, which run past the window of two from earlier calls into the last, and
where the last call begins."""


WHOLE = np.asarray([[0, 0, 0, 1, 1, 1, 1, -1], [2, 2, 2, 2, 3, 3, 3, 3]], np.int32)
"""`SEGMENTS`' documents each one whole block, its padding in none."""
PADDED = np.asarray([[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0]], bool)
"""Right-padded rows, each one document."""
"""Calls whose blocks are each a document's whole real tokens, each its kinds, fields and whether the decoder
is causal: packed documents, read under a window of two the blocks pass, rows of one document each,
right-padded, named by no segment ids, and a non-causal decoder's layer keeping its window both ways, which
reads no blocks, whole or not."""


def test_whole_blocks_route_as_the_non_causal_call_by_documents():
    """A block layer reading whole blocks (`AttentionMetadata.whole_blocks`) computes bitwise what a
    non-causal decoder computes over the documents, and its fp32 call routes as that decoder's does on an
    H100 (its fp32 cell's kernel, `attention_kernels.DECLARED`, which takes a non-causal call by documents
    and refuses block groups' spans; its bf16 cell holds no call of documents)."""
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
        wide = decoder.clone(dtype="float32", head_dim=64)
        shapes = jax.eval_shape(lambda: wide.init(jax.random.key(1), ids))
        with generation.assumed("sm90"), generation.routes() as found:
            laid = coordinates(ids.shape, segments=segments)
            jax.jit(lambda params: wide.apply(params, ids, coordinates=laid,
                                              method=CausalTransformer.hidden_states, **fields)).trace(shapes)
        return [(route.choice, route.kernel) for route in found]

    assert routes(decoder, block_groups=blocks, whole_blocks=True) == routes(decoder.clone(causal=False))
    assert routes(decoder, block_groups=blocks) != routes(decoder.clone(causal=False))
