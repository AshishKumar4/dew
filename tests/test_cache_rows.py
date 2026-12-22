"""Reindexing a decode cache has to move whole prefixes, not tree shapes.

`gather_cache_rows` is the contract beam branching and speculative rollback
rest on. The check is behavioural: build rows from different prompts, gather
them into a duplicated and reordered set, keep decoding, and require every
gathered row to produce what the prompt it came from produces on its own.
Every mixer keeps different state, so each one is exercised: dense attention
scanned and unscanned, a gated delta net's convolution and recurrent summary,
latent attention's compressed cache and the sparse indexer's keys beside it,
an image-aware attention, whose cached calls read their own groups beside the
cache, and a multimodal wrapper's next position.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import compiled_init, decoder, greedy_walk as walk

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.inputs import ModelInputs
from dew.nn.programs import equations
from dew.sampling import Sampling, generate
from dew.sampling.text import decode_ops, prefill_state

VOCAB = 13


def multimodal():
    """A text-only multimodal wrapper: its cache adds the next position."""
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.vision import GemmaProjector, SiglipVision

    return MultimodalTransformer(
        decoder(), SiglipVision(hidden_size=16, intermediate_size=32, num_layers=1, num_heads=2,
                                image_size=8, patch_size=4),
        GemmaProjector(text_width=16, patches_per_side=2, tokens_per_side=1),
        family="gemma3", image_token_id=1)


def sparse_mla():
    """Latent attention with the V3.2 indexer: its cache adds the index keys."""
    from dew.nn.mla import MLAMixer

    return CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=1, num_heads=2,
                             head_dim=8, mlp_features=32, max_seq_len=12, dtype="float32",
                             mixer=MLAMixer(q_lora_rank=8, kv_lora_rank=8, qk_nope_head_dim=4,
                                            qk_rope_head_dim=4, v_head_dim=8, index_n_heads=2,
                                            index_head_dim=8, index_topk=4))


def image_aware():
    """Attention that makes image blocks bidirectional: a cached call reads its own tokens' groups."""
    from dew.nn.mixers.attention import AttentionMixer

    return CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=1, num_heads=2,
                             head_dim=8, mlp_features=32, max_seq_len=12, dtype="float32",
                             mixer=AttentionMixer(bidirectional_images=True))


MODELS = {
    "attention": lambda: decoder(),
    "scanned": lambda: CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=2,
                                         num_heads=2, head_dim=8, mlp_features=32, max_seq_len=12,
                                         dtype="float32"),
    "mla": lambda: decoder("mla"),
    "sparse_mla": sparse_mla,
    "recurrent": lambda: decoder("recurrent"),
    "image_aware": image_aware,
    "multimodal": multimodal,
}





@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("kind", list(MODELS))
def test_gathered_cache_rows_decode_like_the_prefixes_they_came_from(kind):
    """Duplicated and reordered rows keep their own history: after the gather
    each row's greedy continuation is the continuation of the prompt that row
    was copied from, which a cache that mixed rows cannot produce."""
    model = MODELS[kind]()
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], jnp.int32)
    params = compiled_init(model, jax.random.key(0), prompts[:1])
    rows = jnp.asarray([2, 0, 2, 1], jnp.int32)

    def continue_from(cache_rows):
        ops = decode_ops(model, params, 0, 0)
        state, _ = prefill_state(model, params, ModelInputs(prompts), ops)
        state = ops.reindex(state, cache_rows)
        drawn = []
        for _ in range(4):
            token = jnp.argmax(state.logits, axis=-1).astype(jnp.int32)
            drawn.append(token)
            state = ops.advance(state, token, jnp.ones(cache_rows.shape[0], bool))
        return jnp.stack(drawn, axis=1)

    gathered = np.asarray(jax.jit(continue_from)(rows))
    expected = walk(model, params, prompts, 4)[:, 3:]
    np.testing.assert_array_equal(gathered, expected[np.asarray(rows)])
    # The duplicated rows agree with each other and the reordering is real.
    np.testing.assert_array_equal(gathered[0], gathered[2])
    assert not np.array_equal(gathered[0], gathered[1])


def test_beam_branching_reuses_one_prefill_without_mixing_prompts():
    """Beam search copies a prompt's cache row into every beam. Each returned
    row still starts from its own prompt, which is what a gather that dropped
    a leaf would break."""
    model = decoder()
    prompts = jnp.asarray([[1, 2, 3], [7, 8, 9]], jnp.int32)
    params = compiled_init(model, jax.random.key(0), prompts[:1])
    from dew.sampling import Beam

    found = generate(model, params, prompts, 4, key=jax.random.key(0),
                     sampling=Sampling(pad_token_id=0, strategy=Beam(width=1)), n=1)
    np.testing.assert_array_equal(np.asarray(found.tokens)[:, :3], np.asarray(prompts))
    # Width one is the greedy walk, so a mixed prefix shows up immediately.
    np.testing.assert_array_equal(np.asarray(found.tokens)[:, 3:], walk(model, params, prompts, 4)[:, 3:])


def test_a_multimodal_cache_continues_each_row_where_its_response_does():
    """The wrapper's cache cursor after a prefill is where each row's response continues
    (`next_position`): past its last real token's position, which a document reset lowered in the
    first row, as `ModelInputs.extended` continues it, not past the row's largest."""
    model = multimodal()
    tokens = jnp.asarray([[2, 3, 4, 5], [6, 7, 8, 9]], jnp.int32)
    positions = jnp.asarray([[5, 6, 7, 0], [0, 1, 2, 3]], jnp.int32)
    variables = compiled_init(model, jax.random.key(0), tokens, decode=True)
    _, state = model.apply(variables, tokens, positions=positions, decode=True, mutable=["cache"])
    response = ModelInputs(tokens, {"positions": positions}).extended(jnp.zeros((2, 1), jnp.int32))
    np.testing.assert_array_equal(state["cache"]["next_position"],
                                  np.asarray(response.token_fields["positions"])[:, -1])


def test_a_multimodal_prefill_padded_either_way_continues_where_its_real_tokens_end():
    """A multimodal wrapper's cached prefill of a row whose last two slots are padding, laid out as its
    documents' 0 (`coordinates(segments=..., max_segments=1)`, no mask) or masked (`valid`), keeps the
    language model's next position where the row alone does, past its last real token, and its next step
    draws what the unpadded row's does (the wrapper's cursor read its trunk's real slots,
    `layout.cached_coordinates`, where it counted the padding's slot and stood one place short)."""
    from dew.layout import coordinates

    model = multimodal()
    tokens = jnp.asarray([[2, 3, 0, 0]], jnp.int32)
    variables = compiled_init(model, jax.random.key(0), tokens, decode=True)
    padded = {"segments": coordinates(segments=jnp.asarray([[1, 1, 0, 0]]), max_segments=1),
              "masked": coordinates(valid=jnp.asarray([[True, True, False, False]]))}

    def stepped(prompt, laid):
        _, state = model.apply(variables, prompt, coordinates=laid, decode=True, mutable=["cache"])
        logits, _ = model.apply({**variables, **state}, jnp.asarray([[4]], jnp.int32), decode=True,
                                mutable=["cache"])
        return np.asarray(state["cache"]["next_position"]), np.asarray(logits)

    position, alone = stepped(tokens[:, :2], None)
    np.testing.assert_array_equal(position, [2])
    for name, laid in padded.items():
        held, logits = stepped(tokens, laid)
        np.testing.assert_array_equal(held, position, err_msg=name)
        np.testing.assert_array_equal(logits, alone, err_msg=name)


REGROUPED = {
    "attention": lambda: CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=3, num_heads=2,
                                           head_dim=8, mlp_features=32, max_seq_len=16, dtype="float32"),
    "gated delta net": lambda: CausalTransformer(
        vocab_size=VOCAB, emb_features=16, num_layers=3, num_heads=2, head_dim=8, mlp_features=32,
        max_seq_len=16, dtype="float32",
        mixer={"class": "gated_delta_net", "fields": {
            "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 8,
            "linear_value_head_dim": 8, "linear_conv_kernel_dim": 3}}),
    "looped": lambda: CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=6, num_heads=2,
                                        head_dim=8, mlp_features=32, max_seq_len=16, dtype="float32",
                                        loop=Loop(2, layers=(1, 4))),
}
"""Decoders of like layers, which a scanned stack runs as banks: attention's keys and values (a bank it
reads and writes in place), a gated delta net's memory and convolution history (each layer's slice), and a
loop whose passes read their banks under one run's names, which the regrouped call leaves to the two calls
apart."""
FUSED = {"attention": True, "gated delta net": True, "looped": False}
"""Whether the regrouped call gathers each bank in its scan (no gather of a bank whole in its program)."""


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("kind", list(REGROUPED))
def test_a_regrouped_step_is_its_reindex_and_advance_exactly(kind):
    """A step that regroups its rows and feeds their tokens in one call (`DecodeOps.regrouped`, a beam's:
    each scanned layer gathering its own bank slice as it steps, row 14271) leaves the state the two apart
    leave (`reindex`, then `advance`), bit for bit: its logits, every cache leaf (each bank whole, the
    rows an inactive child holds its gathered parent's) and the logits of the step after it, over two
    steps in a row of duplicated, reordered parents, an inactive child among them; a regrouping that
    changes the row count runs the two apart."""
    from dew.nn.kv_cache import deferred_runs, row_axis

    model = REGROUPED[kind]()
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], jnp.int32)
    params = compiled_init(model, jax.random.key(0), prompts[:1])
    parents = (jnp.asarray([3, 3, 0, 1], jnp.int32), jnp.asarray([2, 0, 0, 3], jnp.int32))
    actives = (jnp.asarray([True, False, True, True]), jnp.ones(4, bool))

    def steps(*, fused: bool):
        ops = decode_ops(model, params, 0, None)

        def regrouped(state, rows, token, active):
            if fused:
                return ops.regrouped(state, rows, token, active)
            return ops.advance(ops.reindex(state, rows), token, active)

        state, _ = prefill_state(model, params, ModelInputs(prompts), ops)
        assert deferred_runs(state.cache)
        seen = []
        for rows, active in zip(parents, actives, strict=True):
            state = regrouped(state, rows, jnp.argmax(state.logits, axis=-1).astype(jnp.int32), active)
            seen.append((state.logits, state.cache))
        greedy = jnp.argmax(state.logits, axis=-1).astype(jnp.int32)
        following = ops.advance(state, greedy, jnp.ones(4, bool))
        shrunk = regrouped(state, jnp.asarray([1, 1, 2], jnp.int32), greedy[:3], jnp.ones(3, bool))
        return seen, following.logits, shrunk.logits, shrunk.cache

    fused, apart = (jax.jit(functools.partial(steps, fused=fused))() for fused in (True, False))
    for (path, leaf), other in zip(jax.tree_util.tree_leaves_with_path(fused), jax.tree.leaves(apart),
                                   strict=True):
        np.testing.assert_array_equal(leaf, other, err_msg=jax.tree_util.keystr(path))
    # A regrouped step's program gathers no bank whole, where the two apart gather each (as many states).
    cache = fused[0][0][1]
    banks = {leaf.size for path, leaf in jax.tree_util.tree_leaves_with_path(cache) if row_axis(path)}
    ops = decode_ops(model, params, 0, None)
    prefilled = jax.jit(lambda: prefill_state(model, params, ModelInputs(prompts), ops)[0])()

    def whole_gathers(*, fused: bool) -> int:
        token = jnp.zeros(4, jnp.int32)
        step = ((lambda state: ops.regrouped(state, parents[0], token, actives[0])) if fused
                else (lambda state: ops.advance(ops.reindex(state, parents[0]), token, actives[0])))
        program = jax.make_jaxpr(step)(prefilled)
        return sum(math.prod(getattr(eqn.outvars[0].aval, "shape", ())) in banks
                   for eqn in equations(program.jaxpr) if eqn.primitive.name == "gather")

    assert whole_gathers(fused=False) > 0
    assert (whole_gathers(fused=True) == 0) == FUSED[kind]
