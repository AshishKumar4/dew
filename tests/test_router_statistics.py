"""Router losses and bias effects over the real queries of packed documents."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from flax.core import unfreeze
from model_support import decoder

from dew.batch import TEXT_KEY, freeze
from dew.layout import coordinates
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.inputs import ModelInputs
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.objectives.routing import ExpertBalance, UntrainedRouter
from dew.training import TrainerAdvanced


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


def lowered(objective: LMObjective) -> None:
    """Lower one training step of `objective` through a trainer (`lower_for`, its trace alone): returns where
    the step traces, raises where it refuses."""
    import optax

    from dew.training import Layout, MeshSpec, Trainer
    from dew.training._lowering import Lowered

    trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(0), mesh=MeshSpec(),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=64)))
    trainer.lower_for = "sm90"
    with pytest.raises(Lowered):
        trainer.compile(trainer.initial_state(), {TEXT_KEY: jnp.zeros((8, 9), jnp.int32)})


def _fixed(**mixture) -> nn.Module:
    """A decoder whose mixture routes each token to one of two experts (`Mixture`'s other settings)."""
    return decoder().clone(mixture=Mixture(**{"experts": 2, "top_k": 1, "bias": True, **mixture}))


def _weighed() -> nn.Module:
    """`_fixed` weighing its expert by its score (`norm_topk_prob=False`)."""
    return _fixed(norm_topk_prob=False)


def _frozen_but(name: str) -> LMObjective:
    """`_fixed`'s objective over its drawn tree frozen everywhere but the leaves whose path names `name`."""
    drawn = nn.unbox(LMObjective(_weighed(), 8).init(jax.random.key(0)))
    return LMObjective(_fixed(), 8, variables=freeze(drawn, lambda path: name not in map(str, path)))


def _changing_by_pass(delta: str, **fields) -> LMObjective:
    """A loop of `_fixed`'s layer twice, its later pass's router its rows of change (`Loop.router_deltas`),
    GPT OSS's biased router where `fields` name its feed-forward, its drawn tree frozen but those rows
    (`delta`): a step trains them alone, and its loss reaches them no more than the router they change."""
    from dew.nn.backbones.decoder_stack import Loop

    looped = decoder().clone(loop=Loop(2, layers=(0, 1), step_norm=False, router_deltas=True),
                             mixture=Mixture(experts=2, top_k=1, bias=not fields), **fields)
    drawn = nn.unbox(LMObjective(looped, 8).init(jax.random.key(0)))
    return LMObjective(looped, 8, variables=freeze(drawn, lambda path: delta in map(str, path)))


def _routed_mixer(parallel: bool) -> nn.Module:
    """A decoder whose router sits in the mixer's slot: an MLP's there (Nemotron-H's), or a parallel mixer's
    routed branch."""
    from dew.nn.mixers import AttentionMixer
    from dew.nn.mixers.mlp import MLPMixer
    from dew.nn.mixers.parallel import ParallelBranch, ParallelMixer

    routed = MLPMixer(intermediate_size=16, mixture=Mixture(experts=2, top_k=1))
    if not parallel:
        return decoder().clone(layer_types=("routed",), kinds={"routed": {"mixer": routed}})
    branches = (ParallelBranch("attention", AttentionMixer(), 0.8, 0.6),
                ParallelBranch("experts", routed, 1.3, 0.7))
    return decoder().clone(mixer=ParallelMixer(branches=branches))


ROUTERS = {
    "fixed": (lambda: LMObjective(_fixed(), 8), True),
    "fixed beside a balance rate": (
        lambda: LMObjective(_fixed(), 8, balance=ExpertBalance(balance_rate=0.05)), True),
    "a fixed sigmoid": (lambda: LMObjective(_fixed(bias=False, score_function="sigmoid"), 8), True),
    "weighed by its score": (lambda: LMObjective(_weighed(), 8), False),
    "a balance loss": (lambda: LMObjective(_fixed(), 8, balance=ExpertBalance(aux_loss_alpha=0.2)), False),
    "a z-loss": (
        lambda: LMObjective(_fixed(), 8, balance=ExpertBalance(router_z_loss=0.1, balance_rate=0.05)), False),
    "its router frozen": (lambda: _frozen_but("gate"), False),
    "top-2": (lambda: LMObjective(_fixed(bias=False, top_k=2), 8), False),
    # A split that freezes something else still trains the router.
    "something else frozen": (lambda: _frozen_but("embed_tokens"), True),
    "an MLP in the mixer's slot": (lambda: LMObjective(_routed_mixer(parallel=False), 8), True),
    "a parallel mixer's routed branch": (lambda: LMObjective(_routed_mixer(parallel=True), 8), True),
    # A softmax over a single expert weighs it by 1, normalized or not.
    "one expert": (lambda: LMObjective(_fixed(bias=False, experts=1, norm_topk_prob=False), 8), True),
    "a looped router's rows of change alone": (lambda: _changing_by_pass("pass_delta"), True),
    "GPT OSS's looped router's rows of change alone": (
        lambda: _changing_by_pass("router_pass_delta", mlp="swigluoai"), True),
}
"""Each router's objective and whether a training step over it is refused."""


@pytest.mark.parametrize("case", sorted(ROUTERS))
def test_a_router_no_loss_term_reaches_is_refused_where_its_run_trains(case):
    """A top-1 router renormalized over its one expert weighs it by 1 whatever it scores (`weighs_one`,
    softmax's and a sigmoid's alike), so no term of a plain loss reaches it: a training step that trains it
    with no balance loss or z-loss is refused where the trainer traces it, naming norm_topk_prob=False
    (ledgers 4551, 4591-4593), wherever the router sits (a feed-forward's mixture, an MLP in the mixer's
    slot, a parallel mixer's routed branch), and a loop's rows of change of its router trained alone, GPT
    OSS's too (row 16910); every way its router learns or is left alone is not: weighed by its score, a
    balance loss, a z-loss, its router frozen, top-2 routing. Each its own case (row 7469: the fifteen
    lowerings in one case took 141 s alone)."""
    build, refused = ROUTERS[case]
    if refused:
        with pytest.raises(UntrainedRouter):
            lowered(build())
    else:
        lowered(build())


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
