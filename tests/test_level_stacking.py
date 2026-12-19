"""A pretrained decoder's own feed-forward blocks stepped in context (dew.objectives.lm.stacking, Nested
Learning's ad-hoc level stacking, arXiv 2512.24695 section 7.3): the chunked pass through the decode cache
on par with a literal loop that reruns every chunk's prefix whole, each token's blocks at its own window's
version, and the blocks at rate zero the decoder's own forward."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import attending, stacked as stack_scanned
from reference_error import assert_as_exact, with_gradients

from dew.layout import Coordinates
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import stack_layers
from dew.nn.continuum import feedforward_levels
from dew.nn.mixers import AttentionMixer
from dew.objectives.lm.adaptation import ChunkAdaptation
from dew.objectives.lm.stacking import stacked_scores

VOCAB, FEATURES, LENGTH, ROWS = 16, 16, 12, 4

STACKED = CausalTransformer(vocab_size=VOCAB, emb_features=FEATURES, num_layers=2, num_heads=2,
                            head_dim=16, mlp_features=16, max_seq_len=32)
"""A two-layer test decoder, its feed-forward blocks the levels: its heads 16 wide, so a query or key
norm's gradient, one sum over every token the draw holds, has 16 elements a draw for check 1 to pool."""

TRUTH = STACKED.clone(dtype=jnp.float64)
"""The decoder in float64, on the reference kernel as every float64 attention is (`dew.nn.attention`'s
narrowing rule): the loops' truth."""
BLOCKED = STACKED.clone(layer_types=("full_attention",) * 2,
                        kinds={"full_attention": {"mixer": AttentionMixer(bidirectional_blocks=True)}})
"""`STACKED` whose attention reads a row's blocks whole (`AttentionMixer.bidirectional_blocks`), as a prefix
run's decoder does, and its float64 truth."""
BLOCKED_TRUTH = BLOCKED.clone(dtype=jnp.float64)

STACKING_SEEDS = {"zero": 8, ((1,), (3,)): 8, ((0, 1), (3, 6)): 8, ((1, 0), (6, 3)): 8, "gradient": 512,
                  "blocks": 8}
"""Check 1's declared seeds for the stacked sites, by their layers and windows; the gradient's sized
paired by `seeds_for` on armada (job 20261102200705-e3d60ec1), drawn by CI's map tasks
(`check1_shards`)."""


def draw(seed: int, scale: float = 0.25, model=STACKED):
    """A seed's variables of `model` at `scale` N(0, 1) and `[ROWS, LENGTH + 1]` tokens."""
    rng = np.random.default_rng(seed)
    shapes = jax.eval_shape(lambda: model.init(jax.random.key(0), jnp.zeros((1, LENGTH), jnp.int32)))
    variables = jax.tree.map(lambda leaf: (scale * rng.standard_normal(leaf.shape)).astype(np.float32),
                             shapes)
    return variables, rng.integers(0, VOCAB, (ROWS, LENGTH + 1)).astype(np.int32)


def token_losses(logits, targets, *, truth: bool):
    """Each target's next-token loss: its log-softmax, or with `truth` the float64 form check 1 holds
    both arms to (`test_chunk_adaptation.equation_71`'s)."""
    if truth:
        picked = jnp.take_along_axis(logits, targets[..., None], axis=-1)
        others = jnp.where(jnp.arange(logits.shape[-1]) == targets[..., None], -jnp.inf, logits - picked)
        return jnp.log1p(jnp.sum(jnp.exp(others), axis=-1))
    return -jnp.take_along_axis(jax.nn.log_softmax(logits), targets[..., None], axis=-1)[..., 0]


def chunk_loop(model, variables, tokens, adaptation: ChunkAdaptation, *, truth: bool = False,
               blocks=None):
    """Section 7.3 read literally, chunk by chunk along each row, a chunk the least window: each chunk's
    tokens read every level at the version its window opened with; the row runs whole again for every
    chunk, its slots past the chunk invalid, each earlier token's blocks at the versions its own chunk read
    (an interceptor applies each block at each version and keeps a token's own); a level's window gradient
    sums its chunks' loss gradients in it, the earlier chunks' versions fixed; at a window's end its level
    steps by its rate times it. A row's `blocks` `[B, S]` (-1 for none), each read whole, put a block's
    tokens in the chunk its first token is in, every other token in its own. The decoder runs the plain
    loop (`stack_scanned`), as the interceptor reads each layer's feed-forward by its own module (`layers_N`),
    which a scan runs as one body of its run."""
    with stack_scanned(scanned=False):
        layers = adaptation.layers
        windows, rates = adaptation.windows(len(layers)), adaptation.rates(len(layers))
        chunk = min(windows)
        starts = feedforward_levels(model.stored_view(variables), variables, layers)
        names = tuple(starts)
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        length = targets.shape[1]
        slots = jnp.arange(length)
        blocks = jnp.full(targets.shape, -1, jnp.int32) if blocks is None else jnp.asarray(blocks, jnp.int32)

        def logits_at(history, which, row_tokens, row_blocks, valid):
            def versions(next_fun, args, kwargs, context):
                path = context.module.path
                if (context.method_name != "__call__" or len(path) < 2 or path[-1] != "mlp"
                        or path[-2] not in names):
                    return next_fun(*args, **kwargs)
                alone = context.module.clone(parent=None)
                read = [alone.apply({"params": levels[path[-2]]}, *args, **kwargs) for levels in history]
                kept = read[0]
                for at, alternative in enumerate(read[1:], start=1):
                    kept = jnp.where((which == at)[None, :, None], alternative, kept)
                return kept

            with nn.intercept_methods(versions):
                return model.apply(variables, row_tokens[None], coordinates=Coordinates(valid=valid[None]),
                                   block_groups=row_blocks[None])[0]

        def row(row_inputs, row_targets, row_blocks):
            # A token continuing the block of the token before it is in that block's first token's chunk.
            continues = jnp.concatenate([jnp.zeros(1, bool),
                                         (row_blocks[1:] >= 0) & (row_blocks[1:] == row_blocks[:-1])])
            which = jax.lax.cummax(jnp.where(continues, 0, slots)) // chunk
            levels, history, losses = dict(starts), [], jnp.zeros(length)
            partials = jax.tree.map(jnp.zeros_like, starts)
            for index in range(-(-length // chunk)):
                for at, name in enumerate(names):
                    if index and index % (windows[at] // chunk) == 0:
                        levels[name] = jax.tree.map(lambda leaf, grad, rate=rates[at]: leaf - rate * grad,
                                                    levels[name], partials[name])
                        partials[name] = jax.tree.map(jnp.zeros_like, partials[name])

                def chunk_loss(current, index=index):
                    logits = logits_at([*history, current], which, row_inputs, row_blocks, which <= index)
                    losses_here = token_losses(logits, row_targets, truth=truth)
                    chunk_losses = jnp.where(which == index, losses_here, 0)
                    return jnp.sum(chunk_losses), chunk_losses

                (_, chunk_losses), gradient = jax.value_and_grad(chunk_loss, has_aux=True)(dict(levels))
                partials = jax.tree.map(jnp.add, partials, gradient)
                history.append(dict(levels))
                losses = losses + chunk_losses
            return losses

        return jax.vmap(row)(inputs, targets, blocks)


def stacked(adaptation: ChunkAdaptation, model=STACKED, store=None):
    """Dew's arm: the stacked pass's losses (`stacked_scores`) of `model` over a draw's tokens and their
    blocks where it holds them, every target weighed alike, its variables as `store` holds them."""
    def losses(variables, tokens, blocks=None):
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        fields = {} if blocks is None else {"block_groups": blocks}
        _, adapted = stacked_scores(model, variables if store is None else store(variables), inputs, targets,
                                    jnp.ones(targets.shape), fields, adaptation, predict=False, logits=False)
        return adapted.losses
    return losses


def banked(variables):
    """`variables` with the decoder's two like layers stored as one run's bank, `layers_0_1`, as a store
    built bank by bank holds them (`CausalTransformer.banked_collections`)."""
    params = dict(variables["params"])
    params["layers_0_1"] = stack_layers(params.pop("layers_0"), params.pop("layers_1"))
    return {**variables, "params": params}


def blocked_draw(seed: int):
    """A draw (`draw`) and each row's blocks: a prefix of the row a block (none, within the first chunk,
    across one bound or several), and a later run a block of its own, across a bound or within a chunk."""
    variables, tokens = draw(seed, model=BLOCKED)
    rng = np.random.default_rng([seed, 0xB10C])
    blocks = np.full((ROWS, LENGTH), -1, np.int32)
    for at, prefix in enumerate((0, 2, 5, 10)[:ROWS]):
        blocks[at, :prefix] = 1
        first = int(rng.integers(prefix + 1, LENGTH))
        blocks[at, first:int(rng.integers(first + 1, LENGTH + 1))] = 2
    return variables, tokens, jnp.asarray(blocks)


@pytest.mark.check1_shards(seeds=512, per_task=128)
def test_training_differentiates_through_the_blocks_steps():
    """The outer loss's gradient flows through every chunk's steps of the blocks to their starts, the
    meta-gradient continued pre-training trains (section 7.3): the gradient of the summed losses, second
    order through the steps, on par with the literal chunk loop's (check 1)."""
    adaptation = ChunkAdaptation(window=(3, 6), rate=(0.1, 0.05), layers=(0, 1))

    def gradient_draw(seed):
        variables, tokens = draw(seed)
        return variables, tokens, np.float32(1.0)

    def summed(arm):
        return with_gradients(lambda variables, tokens: jnp.sum(arm(variables, tokens)))

    def literal(model, *, truth):
        def losses(variables, tokens):
            return chunk_loop(model, variables, tokens, adaptation, truth=truth)
        return jax.jit(lambda variables, tokens, cotangent: summed(losses)(variables, tokens, cotangent)[:2])

    def dew(variables, tokens, cotangent):
        return summed(stacked(adaptation))(variables, tokens, cotangent)[:2]

    assert_as_exact(jax.jit(dew), literal(STACKED, truth=False), gradient_draw,
                    "the gradient through stacked blocks' steps", seeds=STACKING_SEEDS["gradient"],
                    truth_fn=literal(TRUTH, truth=True))


@attending("xla")
def test_a_stacked_row_refuses_several_packed_documents():
    """A stacked pass refuses a row of several packed documents: its levels are one level a row, so a later
    document's windows would read the levels an earlier one's tokens stepped (ValueError, its own refusal:
    the decode cache keeps each key's document since the workaround audit's group 84, and refuses none)."""
    adaptation = ChunkAdaptation(window=3, rate=0.1, layers=(0,))
    variables, tokens = draw(0)
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    documents = jnp.asarray(np.repeat([[1] * (LENGTH // 2) + [2] * (LENGTH - LENGTH // 2)], ROWS, axis=0))
    with pytest.raises(ValueError):
        stacked_scores(STACKED, variables, inputs, targets, jnp.ones(targets.shape),
                       {"segment_ids": documents}, adaptation, predict=False, logits=False)


@attending("xla")
def test_probability_weighted_stacked_adaptation_matches_explicit_weighted_update():
    """A probability-weighted language-model objective with stacked `ChunkAdaptation(layers=...)` applies
    the detached probability weight inside each stacked block's inner chunk update."""
    from dew.batch import TEXT_KEY
    from dew.nn.continuum import with_feedforward_levels
    from dew.objectives.base import Step
    from dew.objectives.lm import LMObjective
    from dew.objectives.lm.chunked import ProbabilityWeights, logits_cross_entropy

    window, seq_len, rate = 3, 6, 0.5
    weighing = ProbabilityWeights(floor=0.1)
    adaptation = ChunkAdaptation(window=window, rate=rate, layers=(0,))
    objective = LMObjective(STACKED, seq_len, adaptation=adaptation, token_weights=weighing, ema_decay=None)
    unweighted = LMObjective(STACKED, seq_len, adaptation=adaptation, ema_decay=None)
    variables, full_tokens = draw(2, scale=0.35)
    tokens = jnp.asarray(full_tokens[:2, :seq_len + 1])
    step = Step(jnp.asarray(0), jax.random.key(0), None)

    def explicit_second_window(params):
        view = STACKED.stored_view(params)
        starts = feedforward_levels(view, params, (0,))
        targets = tokens[:, 1:]

        def row_chunk(level, cache, tok):
            held = {**with_feedforward_levels(view, params, level), "cache": cache}
            (_, logits), mutated = STACKED.apply(
                held, tok[None], decode=True, train=False, mutable=["cache"], method="states_and_logits")
            return logits[0], mutated["cache"]

        def chunk0_loss(batched_levels, caches):
            logits0, caches0 = jax.vmap(row_chunk)(batched_levels, caches, tokens[:, :window])
            ce, _, _ = logits_cross_entropy(logits0, targets[:, :window], predict=False)
            return jnp.sum(weighing.held(ce) * ce), (logits0, caches0)

        cache0 = STACKED.apply(params, 1, method="init_cache", mutable=["cache"])[1]["cache"]
        caches = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (2, *leaf.shape)), cache0)
        batched = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (2, *leaf.shape)), starts)
        (_, (logits0, caches0)), grad0 = jax.value_and_grad(chunk0_loss, has_aux=True)(batched, caches)
        stepped = jax.tree.map(lambda p, g: p - rate * g, batched, grad0)
        logits1, _ = jax.vmap(row_chunk)(stepped, caches0, tokens[:, window:seq_len])
        all_logits = jnp.concatenate([logits0, logits1], axis=1)
        ce, _, _ = logits_cross_entropy(all_logits, targets, predict=False)
        return jnp.sum(weighing.held(ce) * ce) / ce.size, logits1

    def dew_loss(params):
        stats, _, pred = objective.predict(params, {TEXT_KEY: tokens}, step, train=True, logits=True)
        loss, _ = objective.reduce_loss(stats)
        assert pred.logits is not None
        return loss, pred.logits[:, window:]

    (got_loss, got_logits1), got_grad = jax.value_and_grad(dew_loss, has_aux=True)(variables)
    (exp_loss, exp_logits1), exp_grad = jax.value_and_grad(explicit_second_window, has_aux=True)(variables)
    plain_logits1 = unweighted.token_scores(variables, tokens, logits=True).logits[:, window:]
    assert not np.allclose(np.asarray(got_logits1), np.asarray(plain_logits1), atol=1e-4)
    np.testing.assert_allclose(np.asarray(got_logits1), np.asarray(exp_logits1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(got_loss), np.asarray(exp_loss), rtol=1e-5, atol=1e-5)
    for g_got, g_exp in zip(jax.tree.leaves(got_grad), jax.tree.leaves(exp_grad), strict=True):
        np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_exp), rtol=1e-4, atol=1e-4)
