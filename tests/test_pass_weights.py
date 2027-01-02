"""Training a looped model at every pass count at once (`pass_weights`, ledger 5480/5481) and its pass count
grown phase by phase (`Trainer`'s `phase_passes`): each loss and gradient is the passes' own models' at
their weights, on par from float64 (check 1), and a phased run steps each phase at its own count."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from decision_support import brief_joint_row, decision_rows, fitted
from flax import linen as nn
from model_support import attending, float64_twin
from reference_error import assert_as_exact, dew_path

from dew.data import Phase as DataPhase, Steps
from dew.data.dataset import DataPartition
from dew.data.text import ByteTokenizer
from dew.decision import Choice, DecisionObjective, Example, Specials
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.objectives.base import Step
from dew.objectives.lm.objective import LMObjective

PASS_SEEDS = 64
"""Draws of each check-1 site here: tiny models, whose losses' errors settle well inside it."""

STEPS = 3
"""Passes the looped block runs."""


def drawn(init, *inputs):
    """A check's draw of variables: `init` (an objective's or a model's, over `inputs`) at each seed's key,
    one program."""
    compiled = jax.jit(init)

    def draw(seed):
        return (nn.unbox(compiled(jax.random.key(seed), *inputs)),)
    return draw


def loss_and_gradient(objective, batch, step):
    """`objective`'s scalar loss over `batch` at `step` and its parameters' gradient, as a function of its
    variables: what a check here compares."""
    def run(variables):
        return jax.value_and_grad(lambda params: objective.scalar_loss(
            {**variables, "params": params}, batch, step)[0])(variables["params"])
    return run


def looped(implicit: bool = False, steps: int = STEPS) -> CausalTransformer:
    """A tiny decoder whose middle layer runs `steps` passes before its last layer, a coda every pass
    exits through; `implicit` takes each later pass by the θ-method (`Loop.implicit`), which reads each
    pass's state un-normed (no `step_norm`)."""
    return CausalTransformer(vocab_size=256, emb_features=32, num_layers=3, num_heads=2, mlp_features=48,
                             max_seq_len=128,
                             loop=Loop(steps, layers=(1, 2), implicit=implicit, step_norm=not implicit))


SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)


@attending("xla")
@pytest.mark.parametrize("weights, given", [((0.2, 0.3, 0.5), None), ("mean", 2)],
                         ids=["stated-its-count", "mean-a-count-given"])
def test_a_pass_weighted_loss_fuses_its_tiled_head_each_pass_at_its_weight_the_z_loss_the_last_passs(weights,
                                                                                                   given):
    """A loss weighing a looped decoder's passes (`pass_weights`) beside a z-loss, its head tiled, fuses the
    head (`fuses_head`): the step a fit search prices takes no pass's logits whole (`head_program`), each
    pass's cross entropy summed at its weight through the head a chunk at a time and the last pass's z-loss
    at its targets' whole weight beside it, and its loss and every parameter's gradient are on par from
    float64 with the same loss through the unfused tiled head (check 1), at the loop's own count and at a
    count given per call (`LOOP_PASSES`), whose weights, the mean over the passes run, the step traces
    (`PassWeights.ran`)."""
    from dew.batch import LOOP_PASSES

    model = looped()
    fused, unfused, truth = (LMObjective(each, 16, pass_weights=weights, z_loss=1e-2, head_tile=(8, 64))
                             for each in (model, model, float64_twin(model)))
    unfused.head_fused = truth.head_fused = False
    assert fused.head_program(model).head_fused and not unfused.head_program(model).head_fused
    text = jnp.asarray((np.arange(2 * 17).reshape(2, 17) * 7) % 256, jnp.int32)
    batch = {"text": text, **({} if given is None else {LOOP_PASSES: jnp.full((2,), given, jnp.int32)})}
    step = Step(jnp.asarray(0), jax.random.key(0), None)

    def scored(objective):
        return jax.jit(loss_and_gradient(objective, batch, step))

    assert_as_exact(scored(fused), dew_path(scored(unfused)), drawn(fused.init), "a pass-weighted fused head",
                    seeds=PASS_SEEDS, truth_fn=scored(truth))


@attending("xla")
def test_a_decision_loss_weighing_its_passes_is_each_pass_models_loss_at_its_weight():
    """`pass_weights` over a decision model's looped backbone, a consistency term beside the label loss
    over a group of two questions, one negated, whose divergence is nonzero: the loss and every parameter's
    gradient on par from float64 with each `with_passes(k)` backbone's own decision loss at its weight
    (check 1), over a window no longer than its row (row 7291). One task draws its 64 seeds: they take the
    time its programs take to compile, which each of several tasks would again (row 19740)."""
    from dew.decision import Group, JointSchemaHead

    asked = {"a": Choice("Billing?", ["y", "n"]), "b": Choice("Other?", ["y", "n"])}
    negated = Example("charged twice", asked, {"a": "y", "b": "n"}, groups=(
        Group("billing", {"a": {"y": "yes", "n": "no"}, "b": {"y": "no", "n": "yes"}}),))
    layout = fitted(brief_joint_row(), ByteTokenizer(), SPECIALS, [negated])
    model = looped().clone(max_seq_len=layout.max_len)
    weights = (0.2, 0.3, 0.5)
    head = JointSchemaHead(32, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)

    def objective_of(backbone, stated, head=head):
        return DecisionObjective(backbone, tokenizer=ByteTokenizer(), specials=SPECIALS, layout=layout,
                                 head=head, consistency=0.5, pass_weights=stated)

    weighed = objective_of(model, weights)
    reader = decision_rows([negated, negated], None, objective=weighed.data(), tokens=layout.max_len)
    [batch] = list(itertools.islice(reader.train(DataPartition()), 1))
    step = Step(jnp.asarray(0), jax.random.key(0), None)
    draw = drawn(weighed.init)
    (variables,) = draw(0)
    # Compiled as the step runs it: called eagerly, its every operation compiled apart (a thousand compiles,
    # 80 s of the site's first run on a CPU).
    stats, _ = jax.jit(lambda variables: weighed.loss(variables, batch, step))(variables)
    assert float(stats.terms[1].total) > 0.0, "the group's divergence has support"

    def loss_of(objective):
        return loss_and_gradient(objective, batch, step)

    def apart(backbone, head=head):
        def run(variables):
            found = [loss_of(objective_of(backbone.with_passes(k, exits=False), None, head))(variables)
                     for k in range(1, STEPS + 1)]
            loss = sum(weight * value for weight, (value, _) in zip(weights, found, strict=True))
            grad = jax.tree.map(
                lambda *leaves: sum(w * leaf for w, leaf in zip(weights, leaves, strict=True)),
                *(gradient for _, gradient in found))
            return loss, grad
        return run

    # Each pass's own model is Dew's (`dew_path`): an invariance claim, held against it compiled alike.
    assert_as_exact(jax.jit(loss_of(weighed)), dew_path(jax.jit(apart(model))), draw,
                    "pass-weighed decision loss", seeds=PASS_SEEDS,
                    truth_fn=jax.jit(apart(float64_twin(model), float64_twin(head))))


def corpus(tag: int):
    """Thirty-two rows of 17 tokens, read on in batches of eight, each `tag`'s own."""
    from dew.data import Memory

    rows = [{"text": (np.arange(17, dtype=np.int32) * (tag + 3) + index) % 256} for index in range(32)]
    return Memory(rows).repeat().batch(8)


def remade(state, batch, key, *, objective):
    """A rollout that makes its batch afresh of the rows it reads, as a sampler's does: none of the read's
    own fields (its phase among them) on what it makes."""
    return {"text": np.asarray(batch["text"])}


@attending("xla")
@pytest.mark.parametrize("rollout", [None, remade], ids=["read", "rollout"])
def test_a_phased_fit_steps_each_phase_as_a_run_of_its_own_pass_count_does(tmp_path, rollout):
    """A fit over two phases of data on the step clock, its loop one pass in the first (two steps) and
    three in the second (`phase_passes`), each step's count read off its batch's phase: its parameters
    after four steps are the same bits as a one-pass run's two steps resumed by a three-pass run's two. A
    rollout's batch, made afresh of the read's rows, is stepped at the phase its read was (`carried`)."""
    import optax
    from test_data_mixtures import READ, assert_same, parameters

    from dew.data import phases
    from dew.data.compile import compile
    from dew.training import Checkpoints, Layout, Trainer

    data = compile(phases(DataPhase(corpus(1), Steps(2)), DataPhase(corpus(2))), read="indexed", loading=READ)
    model = looped()

    def trainer_of(model, directory, **phased):
        return Trainer(LMObjective(model, 16), optax.sgd(0.1), key=jax.random.key(0),
                       layout=Layout(min_shard=1, tolerance=1.0), rollout=rollout,
                       checkpoints=Checkpoints(str(directory), keep=8), **phased)

    whole = trainer_of(model, tmp_path / "phased", phase_passes=(1, STEPS)).fit(
        data, steps=4, log_every=100, checkpoint_every=None)
    trainer_of(model.with_passes(1), tmp_path / "apart").fit(data, steps=2, log_every=100, checkpoint_every=1)
    apart = trainer_of(model, tmp_path / "apart").fit(data, steps=4, log_every=100, checkpoint_every=1)
    assert int(apart.step) == 4
    assert_same(parameters(whole), parameters(apart), "the phased fit is not its phases' runs")
