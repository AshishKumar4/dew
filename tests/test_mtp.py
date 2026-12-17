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


def test_a_gated_depth_recorded_before_its_own_norm_reads_back_as_its_trunk_normed_it():
    """A decoder record an earlier Dew wrote of a prediction depth over a gated head's streams
    (`HyperConnections.head`, Qwen4-Exp's) under a trunk of no final norm, stating no `mtp_final_norm`, given
    or defaulted: read back as a resume and a served run read it (`tasks.earlier_model`), its depth holds no
    final norm, as it was built, so a resume stating the depth's norm off changes nothing of its model
    (`config._model_changes`) and the model's tree is the one its checkpoint holds; a record stating the
    depth's norm keeps it, and a decoder of plain depths reads as its default normed them (row 17555: such a
    run resumed changed and served asking a norm its depth never held)."""
    import functools
    import json

    from dew.config import _model_changes
    from dew.inference.tasks import earlier_model
    from dew.nn.hyper_connections import HyperConnections
    from dew.registry import ModelConfig, from_record, to_record

    gated = HyperConnections(hc_mult=2, hc_lowrank=8, head="gated")

    def recorded(**fields):
        # A gated head's streams norm in their read: no pre norms, as Qwen4-Exp's trunk holds none.
        model = functools.partial(CausalTransformer, vocab_size=VOCAB, **TINY_DECODER, final_norm=False,
                                  num_nextn_predict_layers=1, pre_norms=not fields, **fields)
        return json.loads(json.dumps(to_record(ModelConfig(model), ModelConfig)))

    def earlier(record):
        # The record as a Dew before the depth's own norm wrote it: none, given or defaulted.
        return {**record, **{part: {name: value for name, value in record[part].items()
                                    if name != "mtp_final_norm"} for part in ("fields", "defaults")}}

    def read(record):
        return from_record(ModelConfig, earlier_model({"model": record})["model"])

    now = recorded(hyper_connections=gated, mtp_hyper_connections=gated, mtp_final_norm=False)
    saved = read(earlier(now))
    assert saved.build().mtp_final_norm is False
    assert _model_changes(saved, to_record(saved, ModelConfig), now) == []
    tokens = jnp.zeros((1, SEQ), jnp.int32)
    trees = [jax.tree.structure(jax.eval_shape(model.build().init, jax.random.key(0), tokens))
             for model in (saved, from_record(ModelConfig, now))]
    assert trees[0] == trees[1]
    stated = recorded(hyper_connections=gated, mtp_hyper_connections=gated, mtp_final_norm=True)
    assert read(stated).build().mtp_final_norm is True
    assert read(earlier(recorded())).build().mtp_final_norm is True
