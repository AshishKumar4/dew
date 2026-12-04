"""Tree speculative decoding (ledger 4527): a tree verified in one pass, its acceptance and its draws."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify
from model_support import decoder

from dew.nn.inputs import ModelInputs
from dew.sampling.text import decode_ops, prefill_state
from dew.sampling.trees import TreeShape


def _model(kind: str, max_seq_len: int):
    """The tiny decoder of `kind` (`KINDS`) holding `max_seq_len` tokens a row."""
    from dew.nn.backbones.layer_plan import LayerKind

    model = decoder("attention").clone(max_seq_len=max_seq_len)
    if kind == "windowed":
        return model.clone(layer_types=("windowed",), kinds={"windowed": LayerKind(window=3)})
    return model


def _tree_generated(model, params, prompts, budget: int, sampling, shape: TreeShape, drafting, key):
    """`generate`'s draws under `TreeSpeculative(shape)`, its tree drafted by `drafting(ops)` (a
    `DecodeOps.draft_tree`), as `generate` runs a strategy: the prompt's prefill, then the strategy's loop."""
    from dew.sampling import TreeSpeculative, decoding
    from dew.sampling.decoding import StepState

    searched = dataclasses.replace(sampling, strategy=TreeSpeculative(shape))
    transforms, stopping, strategy = searched.components()
    ops = decode_ops(model, params, 0, 0)
    ops = dataclasses.replace(ops, draft_tree=drafting(ops))

    def run(prompts, key):
        state, real = prefill_state(model, params, ModelInputs(prompts), ops)
        rows, width = prompts.shape
        start = StepState(tokens=jnp.concatenate([prompts, jnp.zeros((rows, budget), jnp.int32)], axis=1),
                          valid=jnp.concatenate([jnp.ones((rows, width), bool),
                                                 jnp.zeros((rows, budget), bool)], axis=1),
                          step=jnp.zeros(rows, jnp.int32), active=real, keys=jax.random.split(key, rows),
                          prompt_width=width, budget=jnp.full(rows, budget, jnp.int32))
        return strategy(state, start, ops, decoding.chain(transforms), decoding.finish(stopping), budget, 1)

    # Its device checks discharged into a returned error, as `generate` discharges them.
    error, drawn = jax.jit(checkify.checkify(run, errors=checkify.user_checks))(jnp.asarray(prompts), key)
    error.throw()
    return drawn


def _ranked(ranks):
    """A tree drafter (`DecodeOps.draft_tree`) picking each node's children as the target ranks the tokens
    after their parent's path: the `j`-th child at rank `ranks[depth - 1][j]` (0 the most probable), each a
    pick (one-hot `q`); the target's own walk over each path, so its picks are the target's."""
    from dew.sampling.trees import TreeDraft

    def drafting(ops):
        def draft(state, root, shape, keys, base):
            # The target's own walk places each token by its cache.
            del keys, base
            every = jnp.ones(root.shape[0], bool)
            held = [ops.advance(state, root, every)]
            tokens = []
            for node, parent in enumerate(shape.parents):
                order = jnp.argsort(-held[parent + 1].logits, axis=-1)
                index = shape.children[parent + 1].index(node)
                token = order[:, ranks[shape.depths[node] - 1][index]].astype(jnp.int32)
                tokens.append(token)
                held.append(ops.advance(held[parent + 1], token, every))
            return TreeDraft(jnp.stack(tokens, axis=1), None)

        return draft

    return drafting


def _sampled(sharpness: float):
    """A tree drafter drawing each node's children independently from the target's distribution after
    their parent's path sharpened by `sharpness` (off the target's law at any other value than 1), each
    with that distribution as its `q`."""
    from dew.sampling.trees import TreeDraft

    def drafting(ops):
        def draft(state, root, shape, keys, base):
            del base
            every = jnp.ones(root.shape[0], bool)
            held = [ops.advance(state, root, every)]
            tokens, log_q = [], []
            for node, parent in enumerate(shape.parents):
                logq = jax.nn.log_softmax(held[parent + 1].logits.astype(jnp.float32) * sharpness, axis=-1)
                token = jax.vmap(lambda key, row, node=node: jax.random.categorical(
                    jax.random.fold_in(key, node), row))(keys, logq).astype(jnp.int32)
                tokens.append(token)
                log_q.append(logq)
                held.append(ops.advance(held[parent + 1], token, every))
            return TreeDraft(jnp.stack(tokens, axis=1), jnp.stack(log_q, axis=1))

        return draft

    return drafting


@pytest.mark.parametrize("drafter", ["picked", "sampled"])
def test_a_trees_first_two_tokens_are_drawn_as_the_target_draws_them(drafter):
    """A tree changes how a token is drawn, never its law: a block's root and the token after it (a child
    the walk accepts by recursive rejection, or the residual's draw) are drawn as the target alone draws
    them, the pair at the chance the target's float64 run gives the first token times the second's given
    it, over every pair of the vocabulary (the sampling gate). The picked drafter offers the target's
    second- and third-ranked tokens (one-hot `q`), the sampled one draws children from a sharpened
    distribution (its own `q`), both off the target's law."""
    from sampling_gate import assert_draws_as_declared
    from test_speculative import LAW_ROWS, LAW_SEEDS, LAW_TEMPERATURE, pair_law

    from dew.sampling import Sampling

    model = _model("attention", 16)
    prompt, params, chances = pair_law(model)
    vocab = model.vocab_size

    shape = TreeShape.widths(2, 1)
    drafting = _ranked([(1, 2), (0,)]) if drafter == "picked" else _sampled(3.0)
    rows = np.broadcast_to(np.asarray(prompt), (LAW_ROWS, 3))

    def counts(seed):
        drawn = _tree_generated(model, params, rows, 2, Sampling(temperature=LAW_TEMPERATURE), shape,
                                drafting, jax.random.key(seed))
        tokens = np.asarray(drawn.tokens)
        return np.bincount(tokens[:, 0] * vocab + tokens[:, 1], minlength=vocab * vocab)

    assert_draws_as_declared(counts, chances, f"a tree's first two tokens, {drafter} children",
                             seeds=LAW_SEEDS)


