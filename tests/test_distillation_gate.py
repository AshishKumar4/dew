"""A distillation's gate on its student's cross entropy (`DistillationObjective(ce_gate=...)`) over a student
that weighs its targets by their probability, normalized (`ProbabilityWeights(normalized=True)`)."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from reference_error import assert_rows_near

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives import DistillationObjective
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective, ProbabilityWeights


def test_a_gated_student_normalizing_its_targets_weights_averages_its_gated_ce_over_its_gated_mass():
    """A distillation gating its student's cross entropy by each target's probability (`ce_gate=
    'probability'`), the student weighing its targets by their probabilities, normalized: its gated cross
    entropy is an average over its own gated mass, as an earlier Dew's was, so a student predicting every
    token uniformly (each target's cross entropy log V) scores log V whatever its gate (row 19305: the
    average was taken over the ungated mass, scaling the loss by the gate on a resume)."""
    vocab = 32
    model = CausalTransformer(vocab_size=vocab, num_layers=1, emb_features=16, num_heads=2, num_kv_heads=2,
                              head_dim=8, mlp_features=32, max_seq_len=16)
    drawn = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 8), jnp.int32)))
    # Its tables zero: every logit zero, every target's probability 1/V.
    tables = ("embed_tokens", "lm_head")
    uniform = jax.tree_util.tree_map_with_path(
        lambda path, leaf: jnp.zeros_like(leaf) if any(getattr(key, "key", None) in tables for key in path)
        else leaf, drawn)
    student = LMObjective(model, 8, ema_decay=None, variables=uniform,
                          token_weights=ProbabilityWeights(floor=0.1, normalized=True))
    teacher = LMObjective(model, 8, ema_decay=None, variables=drawn)
    distilled = DistillationObjective(student, teacher, alpha=0.0, ce_gate="probability", additive=True)
    batch = {"text": jax.random.randint(jax.random.key(1), (2, 9), 0, vocab)}
    step = Step(jnp.zeros((), jnp.int32), jax.random.key(2), None)
    loss = distilled.scalar_loss(nn.unbox(distilled.init(jax.random.key(3))), batch, step)[0]
    assert_rows_near(np.asarray([[float(loss)]]), np.asarray([[np.log(vocab)]]),
                     "a uniform student's gated normalized cross entropy", scaled=1e-5)
