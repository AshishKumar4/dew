"""Support replay: filtered sampling becomes trainable.

A top-k/top-p sampler draws from the renormalized kept set, and the engine
reports that filtered log-probability as the behavior likelihood. The trainer
reproduces it by renormalizing over the recorded support (DeepSeek-V3.2
section 3.1, "keep sampling mask"; slime `_build_topp_keep_mask`). The
fixture is Dew's own sampler: its decode loop reports the filtered
likelihoods, and the packed GRPO scoring of the same draws with the recorded
supports must match them, softcapped models included.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from affine_run import dataset
from flax import linen as nn

from dew.batch import FROZEN
from dew.lora import LoRA
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.objectives.lm.chunked import model_logits
from dew.objectives.rl.grpo import GRPOObjective
from dew.objectives.rl.sessions import Call, Session, Status, pack, packed_rows
from dew.sampling.text import Sampling
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

VOCAB, PROMPT, NEW = 48, 3, 6


def sampled(softcap=None, temperature=0.7, adapted=False):
    """Draws at `temperature` with top-k 12 and top-p 0.8, and each drawn
    id's support, read off the same logits the sampler filtered. `adapted`
    puts LoRA factors on the head, moved off zero, so no matrix alone is it."""
    sampling = Sampling(temperature=temperature, top_k=12, top_p=0.8)
    model = CausalTransformer(vocab_size=VOCAB, emb_features=32, num_layers=2, num_heads=2,
                              num_kv_heads=1, mlp_features=64, max_seq_len=16,
                              final_logit_softcap=softcap, tie_embeddings=False)
    variables = None
    if adapted:
        adapter = LoRA(rank=2, modules=("lm_head",)).apply(model, model.init(jax.random.key(0), jnp.zeros(
            (1, 4), jnp.int32)), key=1)
        model, variables = adapter.model, adapter.variables
    obj = LMObjective(model, PROMPT + NEW - 1, variables=variables)
    params = nn.unbox(obj.init(jax.random.key(0)))
    if softcap is not None:
        # Large enough logits that the cap bends them.
        params = jax.tree.map(lambda leaf: leaf * 3.0, params)
    if adapted:
        params = {**params, "params": jax.tree.map(
            lambda leaf: jax.random.normal(jax.random.key(2), leaf.shape, leaf.dtype), params["params"])}
    drawn = obj.policy(params, sampling)([[1, 2, 3], [4, 5, 6]], NEW, key=7).host()
    assert (drawn.lengths == NEW).all(), "the fixture wants full-length draws"
    tokens = jnp.asarray(drawn.tokens)
    hidden = obj.token_scores(params, tokens).hidden
    logits = model_logits(model, params, hidden)
    flat = logits.reshape(-1, VOCAB)
    for transform in sampling.transforms():
        flat = transform(None, flat)
    kept = np.isfinite(np.asarray(flat)).reshape(logits.shape)
    rollouts = []
    for row in range(tokens.shape[0]):
        ids = [int(token) for token in np.asarray(tokens[row])]
        support = tuple(tuple(int(token) for token in np.flatnonzero(kept[row, position - 1]))
                        for position in range(PROMPT, PROMPT + NEW))
        call = Call(
            tuple(ids[:PROMPT]),
            tuple(ids[PROMPT:]),
            tuple(float(value) for value in drawn.behavior_log_probs[row]),
            "length",
            0,
            support=support,
        )
        rollouts.append(Session("t", "g", row, 0, (call,), Status.COMPLETED, float(row)))
    return obj, params, drawn, sampling, rollouts


def test_an_adapted_head_rescores_its_support_and_trains_its_factors_alone():
    """No matrix alone is a head with LoRA factors on it, so the packed GRPO
    scoring renormalizes the whole exact logits over each recorded support:
    the sampler's own filtered likelihoods. A Trainer step on GRPO's loss
    moves every factor and leaves the frozen base as it was."""
    obj, params, _, sampling, rollouts = sampled(adapted=True)
    grpo = GRPOObjective(obj.model, obj.seq_len, sampling_temperature=sampling.temperature,
                         variables=params)
    # As many rows as the chains need, in whole rows for every device.
    needed = packed_rows(rollouts, PROMPT + NEW, truncation="mask")
    rows = -(-needed // jax.device_count()) * jax.device_count()
    batch = pack(rollouts, PROMPT + NEW, rows=rows, support_capacity=12 * NEW)
    drawn_ids = batch["response_mask"] != 0
    scored = np.asarray(grpo.packed_log_probs(params, batch))[drawn_ids]
    np.testing.assert_allclose(scored, batch["behavior_log_probs"][drawn_ids], atol=2e-5)

    data = dataset(lambda: iter([batch]), batch=rows)
    trainer = Trainer(grpo, optax.sgd(0.1), key=jax.random.key(3), mesh=MeshSpec(),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)))
    initial = trainer.initial_state()
    state = trainer.fit(data, steps=1)
    leaves = {name: [jax.tree.leaves(tree.variables[name]) for tree in (initial, state)]
              for name in (FROZEN, "params")}
    for before, after in zip(*leaves[FROZEN], strict=True):
        np.testing.assert_array_equal(before, after)
    assert all(np.any(before != after) for before, after in zip(*leaves["params"], strict=True))


