"""A looped block's later pass reading its first pass's keys beside its own (the Loop-Pass Transformer's,
arXiv 2610.02383): `MixerContext.pass_kv`, `PassKV`, `CausalSelfAttention._sourced`."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.layout import coordinates
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.mixer_base import MixerContext, PassKV
from dew.nn.mixers.attention import CausalSelfAttention
from tests.reference_error import FEWEST_SEEDS, assert_as_exact, with_gradients

ROWS, LENGTH, FEATURES = 2, 12, 64
SEGMENTS = np.array([[1] * 5 + [2] * 7, [1] * 9 + [0] * 3])
"""Two rows of packed documents, the second's last tokens padding."""
NAME = "pass_kv_0"


def _places(segments: np.ndarray) -> np.ndarray:
    """Each token's place within its document, counted from 0."""
    places = np.zeros_like(segments)
    for row in range(segments.shape[0]):
        for at in range(1, segments.shape[1]):
            same = segments[row, at] == segments[row, at - 1]
            places[row, at] = places[row, at - 1] + 1 if same else 0
    return places


def _visible(window: int | None) -> np.ndarray:
    """`[B, S, S]` which of a row's tokens each query reads within its document, causally, and within
    `window` tokens back where given; padding reads and is read by nothing."""
    index = np.arange(LENGTH)
    near = index[:, None] >= index[None, :]
    if window is not None:
        near &= index[:, None] - index[None, :] <= window
    same = (SEGMENTS[:, :, None] == SEGMENTS[:, None, :]) & (SEGMENTS[:, :, None] != 0)
    return near[None] & same


def _layer(window: int, **fields) -> CausalSelfAttention:
    return CausalSelfAttention(ctx=MixerContext(
        emb_features=FEATURES, num_heads=4, num_kv_heads=2, head_dim=16, max_seq_len=2 * LENGTH,
        pass_kv=NAME, pass_kv_window=window, **fields))


def _passes(layer: CausalSelfAttention, *, pairwise: bool):
    """The output of a later pass over `later` after the first pass ran over `first`, its documents its
    rows' packing's, or stated as a caller's pairwise mask (`pairwise`)."""
    tokens = coordinates(segments=jnp.asarray(SEGMENTS), positions=jnp.asarray(_places(SEGMENTS)))
    metadata = (AttentionMetadata(coordinates=coordinates(positions=jnp.asarray(_places(SEGMENTS))),
                                  pairwise_mask=jnp.asarray(_visible(None)))
                if pairwise else AttentionMetadata(coordinates=tokens))

    def run(variables, first, later):
        store = {}
        layer.apply(variables, first, MixerCall(metadata=metadata, kv_store=store))
        assert isinstance(store[NAME], PassKV)
        return layer.apply(variables, later, MixerCall(metadata=metadata, kv_store=store))

    return run


def _joined(layer: CausalSelfAttention):
    """The dense two-source oracle: one call over both passes' tokens laid one after the other, each half at
    its own tokens' places, whose second half's queries read the first half's keys of their causal prefix
    and the second half's of the last `pass_kv_window + 1` tokens within their document (a pairwise mask);
    its second half's output."""
    plain = layer.clone(ctx=dataclasses.replace(layer.ctx, pass_kv=None, pass_kv_window=None))
    causal, near = _visible(None), _visible(layer.ctx.pass_kv_window)
    mask = np.concatenate([np.concatenate([causal, np.zeros_like(causal)], axis=-1),
                           np.concatenate([causal, near], axis=-1)], axis=1)
    places = np.concatenate([_places(SEGMENTS)] * 2, axis=1)
    metadata = AttentionMetadata(coordinates=coordinates(positions=jnp.asarray(places)),
                                 pairwise_mask=jnp.asarray(mask))

    def run(variables, first, later):
        both = jnp.concatenate([first, later], axis=1)
        return plain.apply(variables, both, MixerCall(metadata=metadata))[:, LENGTH:]

    return run


@pytest.mark.parametrize(("window", "fields", "pairwise"), [
    (0, {}, False), (2, {}, False), (2, {"attention_sinks": True, "output_gate": True}, False),
    (2, {}, True)], ids=["a window of its own token", "a window of three", "sinks and a gate",
                         "documents a caller's mask states"])
def test_a_later_pass_attends_one_softmax_over_its_first_passs_prefix_and_its_own_window(window, fields,
                                                                                       pairwise):
    """A later pass's query reads one softmax over two sources of keys (`_sourced`): the first pass's at its
    document's tokens up to its own, and its own pass's at its last `pass_kv_window + 1` tokens of its
    document, its own among them at a window of 0. It computes, as exactly, and differentiates (the
    layer's parameters, both passes' inputs) as the dense oracle laying both passes' keys one after the
    other under a pairwise mask; its sinks and its output gate taken once."""
    layer = _layer(window, **fields)
    variables = layer.init(jax.random.key(0), jnp.zeros((ROWS, LENGTH, FEATURES)))

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        drawn = jax.tree.map(lambda leaf, at: jax.random.normal(at, leaf.shape, leaf.dtype) * 0.2,
                             variables, _keyed(variables, keys[0]))
        first, later, cotangent = (jax.random.normal(at, (ROWS, LENGTH, FEATURES)) for at in keys[1:])
        return drawn, first, later, cotangent

    assert_as_exact(jax.jit(with_gradients(_passes(layer, pairwise=pairwise))),
                    jax.jit(with_gradients(_joined(layer))), draw,
                    f"a later pass over its first pass's keys, {window} back", seeds=FEWEST_SEEDS)


def _keyed(tree, key):
    """A key for each leaf of `tree`, laid as it."""
    leaves, laid = jax.tree.flatten(tree)
    return jax.tree.unflatten(laid, list(jax.random.split(key, len(leaves))))

