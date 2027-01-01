"""Router losses and bias effects over the real queries of packed documents."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from flax.core import unfreeze
from model_support import decoder

from dew.batch import TEXT_KEY
from dew.layout import coordinates
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.inputs import ModelInputs
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.objectives.routing import ExpertBalance


@pytest.fixture(scope="module", params=[0, 1], ids=["trunk", "mtp"])
def routed(request):
    model = decoder().clone(mixture=Mixture(experts=2, top_k=1, bias=True), qk_norm=False,
                            num_nextn_predict_layers=request.param)
    # Its one expert's renormalized weight is 1 (`dew.nn.moe.weighs_one`): the balance loss trains its router.
    drawn = LMObjective(model, 8, balance=ExpertBalance(aux_loss_alpha=0.2)).init(jax.random.key(0))
    variables = unfreeze(dict(nn.unbox(drawn)))
    params = variables["params"]
    embedding = jnp.zeros_like(params["embed_tokens"]["embedding"])
    params["embed_tokens"]["embedding"] = (embedding.at[:, 1].set(1)
                                           .at[1, 0].set(1).at[2, 0].set(-1))
    layer = params["layers_0"]
    layer["self_attn"] = jax.tree.map(jnp.zeros_like, layer["self_attn"])
    kernel = jnp.zeros_like(layer["mlp"]["gate"]["kernel"])
    layer["mlp"]["gate"]["kernel"] = kernel.at[0].set(jnp.asarray([0.5, -0.5]))
    return model, variables, {"mtp_weight": 0.3} if request.param else {}


def step(*, training=True):
    return Step(step=jnp.asarray(0), key=jax.random.key(3), ema=None, training=training)


def padded(kind, extra, *, empty=False):
    fill = 0 if kind == "pad_id" else 3
    ids = jnp.asarray([[fill] * (5 + extra) if empty else [1, 2, 2, 2] + [fill] * (1 + extra)])
    valid = jnp.zeros_like(ids, bool) if empty else jnp.arange(ids.shape[1])[None, :] < 4
    batch: dict = {TEXT_KEY: ids}
    if kind == "attention_mask":
        batch[TEXT_KEY] = ModelInputs(ids, {"attention_mask": valid})
    elif kind == "segments":
        batch["text_coordinates"] = coordinates(segments=valid.astype(jnp.int32), max_segments=1,
                                                 right_padded=True)
    elif kind == "coordinates.valid":
        batch["text_coordinates"] = coordinates(valid=valid, right_padded=True)
    return batch, 0 if kind == "pad_id" else None


# Each padding, each head and each way of the sequence's balance once: the twelve cells went red at once in
# each of three runs (Nov 13, one error), each value a path of its own.
@pytest.mark.parametrize(("routed", "kind", "seq_aux"), [
    pytest.param(0, "pad_id", False, id="trunk-pad_id-False"),
    pytest.param(1, "attention_mask", True, id="mtp-attention_mask-True"),
    pytest.param(0, "segments", True, id="trunk-segments-True")], indirect=["routed"])
def test_all_padding_has_no_router_support_or_bias_effect(routed, seq_aux, kind):
    model, variables, depths = routed
    batch, pad_id = padded(kind, 0, empty=True)
    balance = ExpertBalance(aux_loss_alpha=0.2, seq_aux=seq_aux, router_z_loss=0.1, balance_rate=0.05)
    objective = LMObjective(model, 4, balance=balance, pad_id=pad_id, **depths)
    statistics, aux = objective.loss(variables, batch, step())
    value, supported = objective.reduce_loss(statistics)
    assert value.shape == supported.shape == ()
    assert not bool(supported)
    assert float(value) == 0
    assert all(np.isfinite(float(value)) for value in aux.metrics.values())
    assert aux.effects is not None
    assert all(not np.any(count) for count in jax.tree.leaves(aux.effects))
    moved = objective.apply_effects(variables, aux.effects)
    for before, after in zip(jax.tree.leaves(variables["moe"]), jax.tree.leaves(moved["moe"]),
                             strict=True):
        np.testing.assert_array_equal(before, after)
