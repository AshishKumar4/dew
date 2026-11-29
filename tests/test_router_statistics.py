"""Router losses and bias effects over the real queries of packed documents."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from flax.core import unfreeze
from model_support import decoder

from dew import Evaluation
from dew.batch import TEXT_KEY, VALID_ROWS, coordinates, freeze
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.inputs import ModelInputs
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.objectives.routing import ExpertBalance, RoutedStatistics, UntrainedRouter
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
}
"""Each router's objective and whether a training step over it is refused."""


@pytest.mark.parametrize("case", sorted(ROUTERS))
def test_a_router_no_loss_term_reaches_is_refused_where_its_run_trains(case):
    """A top-1 router renormalized over its one expert weighs it by 1 whatever it scores (`weighs_one`,
    softmax's and a sigmoid's alike), so no term of a plain loss reaches it: a training step that trains it
    with no balance loss or z-loss is refused where the trainer traces it, naming norm_topk_prob=False
    (ledgers 4551, 4591-4593), wherever the router sits (a feed-forward's mixture, an MLP in the mixer's
    slot, a parallel mixer's routed branch); every way its router learns or is left alone is not: weighed
    by its score, a balance loss, a z-loss, its router frozen, top-2 routing. Each its own case (row 7469:
    the fifteen lowerings in one case took 141 s alone)."""
    build, refused = ROUTERS[case]
    if refused:
        with pytest.raises(UntrainedRouter):
            lowered(build())
    else:
        lowered(build())


def test_a_scored_model_trains_no_router_and_is_not_refused():
    """A model scored, which trains nothing, is not refused, its router fixed."""
    scorer = LMObjective(_fixed(), 8)
    variables = nn.unbox(scorer.init(jax.random.key(1)))
    batch = {TEXT_KEY: jnp.zeros((2, 9), jnp.int32)}
    scored, _ = scorer.scalar_loss(variables, batch, Step(jnp.asarray(0), jax.random.key(2), None))
    assert np.isfinite(float(scored))


def refused_where_traced(objective, batch) -> bool:
    """Whether one differentiated pass of `objective`'s loss over `batch`, as a training step realizes it,
    trains a router no term of its loss reaches (`refuse_fixed_routers`), whatever its routers' paths."""
    from dew.nn.moe import fixed_routers
    from dew.objectives.routing import refuse_fixed_routers

    variables = nn.unbox(objective.init(jax.random.key(0)))
    with fixed_routers() as found:
        # Traced, as a training step realizes it, and run nothing: its eager dispatch compiled each of the
        # model's operations alone (176 compiles, row 8419).
        jax.eval_shape(lambda params: jax.vjp(
            lambda params: objective.scalar_loss({**variables, "params": params}, batch, step())[0], params),
            variables["params"])
    try:
        refuse_fixed_routers(found)
    except UntrainedRouter:
        return True
    return False


def _stacked(*, periodic: bool) -> None:
    """A scanned stack's fixed router, its layers one stacked run or, `periodic`, a period's run (its period's
    layer inside the run's scan, its routing as sown): refused unbalanced, as a layer at a time's is, and
    balanced alike."""
    stack = decoder().clone(mixture=Mixture(experts=2, top_k=1, bias=True), num_layers=4)
    if periodic:
        stack = stack.clone(layer_types=("sliding_attention", "full_attention") * 2,
                            kinds={"sliding_attention": {"window": 4}})
    with pytest.raises(UntrainedRouter):
        lowered(LMObjective(stack, 8))
    lowered(LMObjective(stack, 8, balance=ExpertBalance(aux_loss_alpha=0.2)))


def _distilled() -> None:
    """A distillation's teacher, whose frozen router the student's step never differentiates, is not refused
    beside a student weighed by its score; a student with the fixed router is."""
    from objective_cases import SEQ_LEN, decoder as case_decoder

    from dew.objectives.distillation import DistillationObjective

    window = {TEXT_KEY: jnp.ones((2, SEQ_LEN + 1), jnp.int32)}
    weighed = case_decoder().clone(mixture=Mixture(experts=2, top_k=1, norm_topk_prob=False))
    teacher = case_decoder().clone(mixture=Mixture(experts=2, top_k=1))
    taught = DistillationObjective(LMObjective(weighed, SEQ_LEN), LMObjective(teacher, SEQ_LEN))
    assert not refused_where_traced(taught, window)
    assert refused_where_traced(DistillationObjective(LMObjective(teacher, SEQ_LEN),
                                                      LMObjective(weighed, SEQ_LEN)), window)


def _acted() -> None:
    """A PPO actor's fixed router is refused unbalanced and trained by its balance loss, the actor's own,
    which balances none of a critic's fixed router beside it."""
    from objective_cases import decoder as case_decoder
    from rl_cases import packed

    from dew.objectives.rl import PPOObjective, ValueHead

    teacher = case_decoder().clone(mixture=Mixture(experts=2, top_k=1))

    def ppo(seq_len, *, balance, critic=None):
        return PPOObjective(teacher, seq_len, critic=ValueHead(critic or case_decoder()), balance=balance)

    def rollout(objective_for):
        """`objective_for`'s objective and packed rows with the rollout's baseline and returns, aligned with
        its responses, which PPO's loss reads."""
        objective, rows = packed(objective_for)
        mask = np.asarray(rows["response_mask"], np.float32)
        return objective, {**rows, "old_values": np.zeros_like(mask), "returns": mask}

    for balance, refused in ((None, True), (ExpertBalance(aux_loss_alpha=0.2), False)):
        assert refused_where_traced(*rollout(functools.partial(ppo, balance=balance))) is refused
    assert refused_where_traced(*rollout(functools.partial(
        ppo, balance=ExpertBalance(aux_loss_alpha=0.2), critic=teacher)))


STORES = {
    "scanned stack": lambda: _stacked(periodic=False),
    "periodic run": lambda: _stacked(periodic=True),
    "distillation": _distilled,
    "ppo actor": _acted,
}
"""Each place a fixed router is stored and trained from, checked as its own case (row 14233: the four in one
case took 145 s)."""


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("store", sorted(STORES))
def test_a_fixed_router_is_found_by_what_its_step_differentiates_wherever_it_is_stored(store):
    """A fixed router is trained where the step differentiates its scores' parameters, whatever path a
    store holds them under, and a loss balances it where any term of it reads the routers, the objective's
    own or a model's within it: a scanned stack's router, its layers one stacked run or a period's, is
    refused as a layer at a time's is, and balanced alike; a distillation's teacher, whose frozen router
    the student's step never differentiates, is not, beside a student weighed by its score; and a PPO
    actor's balance loss, its actor's own, trains the actor's router and not a critic's (review of
    4591-4593)."""
    STORES[store]()


@pytest.mark.parametrize("seq_aux", [False, True])
@pytest.mark.parametrize("kind", ["pad_id", "attention_mask", "segments", "coordinates.valid"])
def test_router_terms_and_bias_updates_ignore_appended_padding(routed, seq_aux, kind):
    model, variables, depths = routed
    outcomes = []
    for extra in (0, 4):
        batch, pad_id = padded(kind, extra)
        balance = ExpertBalance(aux_loss_alpha=0.2, seq_aux=seq_aux, router_z_loss=0.1, balance_rate=0.05)
        objective = LMObjective(model, 4 + extra, balance=balance, pad_id=pad_id, **depths)
        _, aux = objective.scalar_loss(variables, batch, step())
        assert aux.effects is not None
        outcomes.append((aux, objective.apply_effects(variables, aux.effects)))
    first, last = outcomes
    for name in ("aux_loss", "router_z_loss", "moe/max_load", "moe/min_load"):
        np.testing.assert_allclose(first[0].metrics[name], last[0].metrics[name], rtol=1e-5, atol=1e-6)
    for before, after in zip(jax.tree.leaves(first[0].effects), jax.tree.leaves(last[0].effects),
                             strict=True):
        assert jnp.issubdtype(before.dtype, jnp.integer)
        np.testing.assert_array_equal(before, after)
    for before, after in zip(jax.tree.leaves(first[1]), jax.tree.leaves(last[1]), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("seq_aux", [False, True])
@pytest.mark.parametrize("kind", ["pad_id", "attention_mask", "segments"])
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


def test_global_router_validation_is_scalar_and_ignores_repeated_rows(routed):
    model, variables, depths = routed
    objective = LMObjective(model, 8, balance=ExpertBalance(aux_loss_alpha=0.2, seq_aux=False), **depths)
    batch = {TEXT_KEY: jnp.asarray([[1, 1, 2, 2, 2, 3, 3, 3, 3],
                                   [2, 2, 1, 1, 1, 3, 3, 3, 3],
                                   [1, 1, 1, 1, 1, 1, 1, 1, 1]]),
             "text_coordinates": coordinates(segments=jnp.asarray([[1, 1, 2, 2, 2, 0, 0, 0, 0],
                                                                   [1, 1, 2, 2, 2, 0, 0, 0, 0],
                                                                   [1, 1, 1, 1, 1, 1, 1, 1, 1]]),
                                               max_segments=2, right_padded=True)}
    real = jax.tree.map(lambda value: value[:2], batch)
    expected, _ = objective.scalar_loss(variables, real, step(training=False))
    batch = jax.tree.map(lambda value: value[jnp.asarray([0, 1, 2, 2, 2, 2, 2, 2])], batch)
    batch[VALID_ROWS] = jnp.arange(8) < 2
    result = Evaluation.run(objective, variables, lambda partition: iter([batch]), key=3, loss=True)
    assert result.records == 2
    assert result.scores["val/loss"] == pytest.approx(float(expected), rel=1e-5)
    statistics, _ = objective.loss(variables, batch, step(training=False))
    assert isinstance(statistics, RoutedStatistics)
    value, supported = objective.reduce_loss(statistics)
    assert value.shape == supported.shape == ()
    assert all(term.positions.shape == () for term in statistics.global_routers)
    assert float(statistics.global_routers[0].positions) == 10


def test_sequence_balance_normalizes_each_packed_document(routed):
    model, variables, depths = routed
    packed = {TEXT_KEY: jnp.asarray([[1, 1, 1, 2, 2, 2, 2, 2, 0]]),
              "text_coordinates": coordinates(segments=jnp.asarray([[1, 1, 1, 2, 2, 2, 2, 2, 0]]),
                                                max_segments=2, right_padded=True)}
    separate = {TEXT_KEY: jnp.asarray([[1, 1, 1, 0, 0, 0], [2, 2, 2, 2, 2, 0]]),
                "text_coordinates": coordinates(segments=jnp.asarray([[1, 1, 1, 0, 0, 0],
                                                                       [1, 1, 1, 1, 1, 0]]),
                                                  max_segments=1, right_padded=True)}
    readings = []
    for batch in (packed, separate):
        objective = LMObjective(model, batch[TEXT_KEY].shape[1] - 1, pad_id=0, **depths,
                                balance=ExpertBalance(aux_loss_alpha=0.2, seq_aux=True))

        def balance(params, objective=objective, batch=batch):
            return objective.scalar_loss(params, batch, step())[1].metrics["aux_loss"]

        readings.append(jax.value_and_grad(balance)(variables))
        statistics, _ = objective.loss(variables, batch, step())
        assert isinstance(statistics, RoutedStatistics)
        assert all(float(term.mass) == 2 for term in statistics.sequence)
    assert float(readings[0][0]) > 0.35
    np.testing.assert_allclose(readings[0][0], readings[1][0], rtol=1e-5, atol=1e-6)
    for packed_grad, separate_grad in zip(jax.tree.leaves(readings[0][1]),
                                           jax.tree.leaves(readings[1][1]), strict=True):
        np.testing.assert_allclose(packed_grad, separate_grad, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("term", [
    {"balance_rate": 0.0}, {"balance_rate": -0.1}, {"balance_rate": float("inf")},
    {"balance_rate": float("nan")}, {"aux_loss_alpha": 0.0}, {"aux_loss_alpha": -0.2},
    {"aux_loss_alpha": float("nan")}, {"router_z_loss": -0.1}, {"router_z_loss": float("inf")},
    {"router_z_loss": float("nan")},
])
def test_expert_balance_refuses_a_term_it_cannot_weight(term):
    """A balance rate and a balance loss weight are positive and finite, and the z-loss weight finite and
    nonnegative, so a term that cannot carry its weight is refused at construction. The valid setup
    differs from the refused one only in that term."""
    valid = {"balance_rate": 0.01, "aux_loss_alpha": 0.1, "router_z_loss": 0.0}
    ExpertBalance(**valid)
    with pytest.raises(ValueError):
        ExpertBalance(**{**valid, **term})
