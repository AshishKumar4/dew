"""Multi-token-prediction depths: tree, head sharing, the shift, the loss term.

`num_nextn_predict_layers` stacks MTP depths after the final norm; 0 leaves
the tree unchanged. Depth d pairs the previous depth's state at position p
with the embedding of the token at p + d and scores the token after p + d
through the shared head (arXiv 2412.19437, section 2.2), so each depth is one
position shorter than the last. A plain init holds every depth: Flax creates
parameters where a call reaches them, and the forward reaches the depths
while initializing, so no caller has to know a second init method.

`LMObjective(mtp_weight=lambda)` adds lambda times the mean over the depths
of each depth's cross entropy to the training loss (eq. 24 of the paper);
unset, the loss is the plain shifted cross entropy and the depths get no
gradient.
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from lm_support import token_batch_of
from model_support import TINY_DECODER

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective

VOCAB = 37
SEQ = 8


def tiny(**overrides):
    return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, **overrides})


# --------------------------------------------------------------------------
# The loss term
# --------------------------------------------------------------------------

def step_at(key=1):
    return Step(step=jnp.asarray(0), key=jax.random.key(key), ema=None)


def token_batch(batch=4, seed=0):
    return token_batch_of(VOCAB, SEQ, batch, seed)


def test_the_term_is_off_by_default():
    """Without mtp_weight the loss is the shifted cross entropy alone, the
    same number a depth-less model computes on the same trunk, and the
    depths receive no gradient."""
    model = tiny(num_nextn_predict_layers=1)
    objective = LMObjective(model, SEQ)
    params = nn.unbox(objective.init(jax.random.key(0)))
    batch = token_batch()

    (loss, aux), grads = jax.value_and_grad(
        lambda p: objective.scalar_loss(p, batch, step_at()), has_aux=True)(params)

    assert float(loss) == float(aux.metrics["ce"])
    assert "mtp_ce" not in aux.metrics
    plain = {"params": {key: value for key, value in params["params"].items()
                        if key != "mtp_0"}}
    (plain_loss, _), _ = jax.value_and_grad(
        lambda p: LMObjective(tiny(), SEQ).scalar_loss(p, batch, step_at()), has_aux=True)(plain)
    # The same trunk and head compute the same loss: the unused depths change no operation it takes.
    assert float(loss) == float(plain_loss)
    assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(grads["params"]["mtp_0"]))


