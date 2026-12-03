"""Training a looped model at every pass count at once (`pass_weights`, ledger 5480/5481) and its pass count
grown phase by phase (`Trainer`'s `phase_passes`): each loss and gradient is the passes' own models' at
their weights, on par from float64 (check 1), and a phased run steps each phase at its own count."""

import dataclasses
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from decision_support import decision_rows
from flax import linen as nn
from model_support import attending, float64_twin
from reference_error import assert_as_exact, dew_path

from dew.batch import PHASE, VALID_ROWS, Phase
from dew.data import Phase as DataPhase, Steps
from dew.data.dataset import DataPartition
from dew.data.text import ByteTokenizer
from dew.decision import Choice, DecisionObjective, Example, Specials
from dew.decision.layout import SegmentLayout
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.protocols import EXITS
from dew.objectives.base import Step
from dew.objectives.lm.objective import LMObjective
from dew.objectives.passes import PassWeights, exiting
from dew.training import TrainerAdvanced

PASS_SEEDS = 64
"""Draws of each check-1 site here: tiny models, whose losses' errors settle well inside it."""

STEPS = 3
"""Passes the looped block runs."""

INTENT = Choice("Which team?", {"billing": "payments", "technical": "outages", "sales": "pricing"})
EXAMPLES = [Example(state, {"team": INTENT}, {"team": label})
            for state, label in (("charged twice", "billing"), ("site is down", "technical"),
                                 ("how much is pro", "sales"), ("refund please", "billing"),
                                 ("error 500", "technical"), ("upgrade cost", "sales"),
                                 ("double charge", "billing"), ("cannot log in", "technical"))]


def drawn(init, *inputs):
    """A check's draw of variables: `init` (an objective's or a model's, over `inputs`) at each seed's key,
    one program."""
    compiled = jax.jit(init)

    def draw(seed):
        return (nn.unbox(compiled(jax.random.key(seed), *inputs)),)
    return draw


def looped(implicit: bool = False, steps: int = STEPS) -> CausalTransformer:
    """A tiny decoder whose middle layer runs `steps` passes before its last layer, a coda every pass
    exits through; `implicit` takes each later pass by the θ-method (`Loop.implicit`), which reads each
    pass's state un-normed (no `step_norm`)."""
    return CausalTransformer(vocab_size=256, emb_features=32, num_layers=3, num_heads=2, mlp_features=48,
                             max_seq_len=128,
                             loop=Loop(steps, layers=(1, 2), implicit=implicit, step_norm=not implicit))


def lm_loss(model, weights, tokens):
    """The loss and gradient of the LM objective over `model` with `weights`, `tokens` its one batch."""
    objective = LMObjective(model, tokens.shape[1] - 1, pass_weights=weights)

    def run(variables):
        def loss(params):
            return objective.scalar_loss({**variables, "params": params}, {"text": tokens},
                                         Step(jnp.asarray(0), jax.random.key(0), None))[0]
        return jax.value_and_grad(loss)(variables["params"])
    return run


def by_passes(model, weights, tokens):
    """The same loss as each pass count's model's own (`with_passes(k)`) at its weight, every `k`, its
    gradient theirs alike: what pass weights mean."""
    def run(variables):
        found = [lm_loss(model.with_passes(k, exits=False), None, tokens)(variables)
                 for k in range(1, len(weights) + 1)]
        loss = sum(weight * value for weight, (value, _) in zip(weights, found, strict=True))
        grad = jax.tree.map(lambda *leaves: sum(w * leaf for w, leaf in zip(weights, leaves, strict=True)),
                            *(gradient for _, gradient in found))
        return loss, grad
    return run


@attending("xla")
@pytest.mark.parametrize("implicit", [False, True], ids=["explicit", "theta"])
@pytest.mark.parametrize("weights", ["mean", (0.1, 0.3, 0.6)], ids=["mean", "stated"])
def test_an_lm_loss_weighing_its_passes_is_each_pass_models_loss_at_its_weight(weights, implicit):
    """`pass_weights` over a looped decoder whose block a coda follows, each pass leaving through it as the
    last does, under the explicit step and the θ-method's: the loss and every parameter's gradient (θ's
    among them) on par from float64 with each `with_passes(k)` model's own loss at its weight, the passes'
    own models run apart (check 1)."""
    model = looped(implicit)
    stated = PassWeights.of(weights).over(STEPS)
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, 256, (2, 17)), jnp.int32)
    draw = drawn(model.init, tokens[:, :-1])

    label = f"pass-weighed LM loss ({weights}, {'θ' if implicit else 'explicit'})"
    assert_as_exact(jax.jit(lm_loss(model, weights, tokens)), jax.jit(by_passes(model, stated, tokens)), draw,
                    label, seeds=PASS_SEEDS, truth_fn=jax.jit(by_passes(float64_twin(model), stated, tokens)))


@attending("xla")
def test_weights_on_the_last_pass_alone_are_the_models_own_loss():
    """Weights all on the last pass score its output alone, the model's own loss: the same program as
    no pass weights, so its loss and gradient are the same bits."""
    model = looped()
    tokens = jnp.asarray(np.random.default_rng(1).integers(0, 256, (2, 17)), jnp.int32)
    variables = nn.unbox(jax.jit(model.init)(jax.random.key(0), tokens[:, :-1]))
    last = jax.jit(lm_loss(model, (0.0, 0.0, 1.0), tokens))(variables)
    plain = jax.jit(lm_loss(model, None, tokens))(variables)
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(np.array_equal(a, b)), last, plain))


SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)


def decision_objective(model, weights):
    """A decision objective over the looped `model` with `weights`, its rows the eight intents'."""
    layout = SegmentLayout.state_first_row(max_len=96, head_max_len=48, option_tokens=8)
    return DecisionObjective(model, tokenizer=ByteTokenizer(), specials=SPECIALS, layout=layout,
                             shuffle_options=False, pass_weights=weights)


@attending("xla")
@pytest.mark.check1_shards(seeds=64, per_task=16)
def test_a_decision_loss_weighing_its_passes_is_each_pass_models_loss_at_its_weight():
    """`pass_weights` over a decision model's looped backbone, a consistency term beside the label loss
    over a group of two questions, one negated, whose divergence is nonzero: the loss and every parameter's
    gradient on par from float64 with each `with_passes(k)` backbone's own decision loss at its weight
    (check 1). The two questions' options are named, not described, so the joint row fits in 512 tokens,
    where `test_decision_consistency.NEGATED`'s described nouls and a third question took 959 and the
    test set its CI train's wall (row 7291). Its 64 seeds are drawn by CI's map tasks, 16 a task: drawn
    whole they took 251 s (row 8406)."""
    from dew.decision import Group, JointSchemaHead
    from dew.decision.layout import SegmentLayout

    layout = SegmentLayout.joint_row(max_len=512)
    asked = {"a": Choice("Billing?", ["y", "n"]), "b": Choice("Other?", ["y", "n"])}
    negated = Example("charged twice", asked, {"a": "y", "b": "n"}, groups=(
        Group("billing", {"a": {"y": "yes", "n": "no"}, "b": {"y": "no", "n": "yes"}}),))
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
    stats, _ = weighed.loss(variables, batch, step)
    assert float(stats.terms[1].total) > 0.0, "the group's divergence has support"

    def loss_of(objective):
        def run(variables):
            return jax.value_and_grad(lambda params: objective.scalar_loss(
                {**variables, "params": params}, batch, step)[0])(variables["params"])
        return run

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


@attending("xla")
@pytest.mark.parametrize("loss", [False, True], ids=["metrics alone", "with the loss"])
def test_a_validation_reports_each_pass_beside_the_run(loss):
    """A pass-weighed run's validation reports each pass's metrics under `val/pass_<k>/` beside the run's
    own, whether or not it scores the loss (each pass's loss too where it does), the run's metrics staying
    the last pass's: the last pass's accuracy is the run's, and each pass's the accuracy of that pass's own
    model (`with_passes(k)`). Each pass's loss is the training loss's term, which
    `test_a_decision_loss_weighing_its_passes_is_each_pass_models_loss_at_its_weight` holds."""
    from dew.decision import Accuracy
    from dew.training.evaluation import Evaluation

    model = looped()
    objective = decision_objective(model, "mean")
    data = decision_rows(EXAMPLES, 8, EXAMPLES, objective=objective.data())
    variables = objective.init(jax.random.key(0))
    metrics = (Accuracy(),)
    scores = Evaluation.run(objective, variables, data.val, key=0, metrics=metrics, loss=loss).scores
    assert ({f"val/pass_{k}/loss" for k in range(1, STEPS + 1)} <= set(scores)) == loss
    assert {f"val/pass_{k}/accuracy" for k in range(1, STEPS + 1)} <= set(scores)
    assert scores[f"val/pass_{STEPS}/accuracy"] == scores["val/accuracy"]
    for k in range(1, STEPS + 1):
        own = decision_objective(model.with_passes(k, exits=False), None)
        alone = Evaluation.run(own, variables, data.val, key=0, metrics=metrics, loss=loss).scores
        assert scores[f"val/pass_{k}/accuracy"] == alone["val/accuracy"]


@attending("xla")
@pytest.mark.parametrize("stated", [(0.5, 0.6, 0.0), (0.5, 0.5), "max", (-0.1, 0.5, 0.6)],
                         ids=["over one", "two of three passes", "no rule", "negative"])
def test_pass_weights_that_mean_no_mixture_of_the_loops_passes_are_refused(stated):
    """Weights that do not sum to one, name another count of passes than the loop runs, name no rule or
    weigh a pass below zero are refused when the objective is built."""
    with pytest.raises(ValueError):
        LMObjective(looped(), 16, pass_weights=stated)


@attending("xla")
def test_pass_weights_over_a_model_with_no_loop_are_refused():
    """A model that runs no loop has one pass, its output: pass weights over it are refused, naming it."""
    plain = CausalTransformer(vocab_size=256, emb_features=32, num_layers=2, num_heads=2, mlp_features=48,
                              max_seq_len=128)
    with pytest.raises(ValueError):
        LMObjective(plain, 16, pass_weights="mean")


@attending("xla")
def test_a_phased_run_steps_each_phase_at_its_own_pass_count():
    """A run whose loop runs 1 pass in its first phase and 3 in its second (`phase_passes`) steps each phase
    as a run of the model with that many passes steps it: from the same state over the same batch, its loss
    and its stepped parameters the same bits as that run's, each phase its own program over the one state;
    between steps the objective holds the last phase's model, the one the run hands on and validates."""
    from dew.training import Layout, Trainer

    model = looped()
    tokens = jnp.asarray(np.random.default_rng(2).integers(0, 256, (jax.device_count() * 2, 17)), jnp.int32)
    batch = {"text": tokens}

    def trainer_of(model, advanced=None, **phased):
        return Trainer(LMObjective(model, 16), optax.sgd(0.1), key=jax.random.key(0),
                       advanced=dataclasses.replace(advanced or TrainerAdvanced(), layout=Layout(min_shard=1,
                                                                                                 tolerance=1.0)),
                       **phased)

    phased = trainer_of(model, advanced=TrainerAdvanced(phase_passes=(1, STEPS)))
    for phase, passes in enumerate((1, STEPS)):
        # The phase the batch was read in, as a phased stream marks it (`dew.batch.PHASE`).
        assert phased.phase_passes.at({**batch, PHASE: Phase(phase)}) == passes
        state, _, _ = phased.place()
        stepped, loss, *_ = phased.compile(state, batch)(state, batch)
        assert phased.objective.model.loop.steps == STEPS
        alone = trainer_of(model.with_passes(passes))
        start, _, _ = alone.place()
        own, own_loss, *_ = alone.compile(start, batch)(start, batch)
        assert np.array_equal(np.asarray(loss), np.asarray(own_loss))
        assert jax.tree.all(jax.tree.map(lambda a, b: bool(np.array_equal(a, b)),
                                         jax.device_get(stepped.variables), jax.device_get(own.variables)))


PHASED_ROWS = 2
"""The rows a device reads a step in the phased runs' checks."""


def phased_draw(seed):
    """A draw of the phased runs' checks: their batch's tokens and the key their model is drawn by."""
    rows = jax.device_count() * PHASED_ROWS
    return np.random.default_rng(seed).integers(0, 256, (rows, 17)).astype(np.int32), np.int32(seed)


class PhasedTokens:
    """`tokens` every step, its first two steps read in phase 0 and the rest in phase 1 (`dew.batch.PHASE`),
    a stream that keeps its place (`dew.data.dataset.Checkpointable`): the steps it handed over."""

    def __init__(self, tokens):
        self.tokens, self.steps = jnp.asarray(tokens), 0

    def __iter__(self):
        return self

    def __next__(self):
        self.steps += 1
        return {"text": self.tokens, PHASE: Phase(0 if self.steps <= 2 else 1)}

    def get_state(self) -> bytes:
        return str(self.steps).encode()

    def set_state(self, state: bytes) -> None:
        self.steps = int(state)


def phased_loader(tokens):
    """The phased runs' data (`PhasedTokens`)."""
    from dew.data.dataset import Loader

    return Loader(train=lambda partition: PhasedTokens(tokens), val=None, records=None, batch=len(tokens))


def phased_trainer(model, seed, phases: tuple[int, ...] | None = (1, STEPS), advanced=None, **options):
    """A trainer of `model`'s LM over 16 tokens, its loop at 1 pass in phase 0 and STEPS in phase 1 (none
    where `phases` is None)."""
    from dew.training import Layout, Trainer

    return Trainer(LMObjective(model, 16), optax.sgd(0.1), key=jax.random.key(int(seed)),
                   advanced=dataclasses.replace(advanced or TrainerAdvanced(), layout=Layout(min_shard=1,
                                                                                             tolerance=1.0),
                                                phase_passes=phases),
                   **options)


def phased_params(trainer, tokens, steps: int = 4, **fitted) -> dict:
    """The weights `trainer` lands at after `steps` steps of `phased_loader(tokens)`."""
    state = trainer.fit(phased_loader(tokens), steps=steps, log_every=100, **fitted)
    return {"params": state.variables["params"]}


def phase_needs(monkeypatch, tokens) -> tuple[int, int, int]:
    """The bytes a phased run's steps need on a device, each measured as in a process apart (the runs after
    compile nothing of them): its first phase's of one pass, its state's bytes beside it, as a plan made
    before its state is placed counts them (`StepCompiler.planned_unplaced`), and its second phase's
    whole and in halves."""
    from test_plan import LIMIT, free

    from dew.distributed.placement import placed_bytes

    def needed(model, split, *, startup=False):
        free(monkeypatch, LIMIT)
        trainer = phased_trainer(model, 0, None, split=split)
        state, _, _ = trainer.place()
        trainer.compile(state, {"text": jnp.asarray(tokens)})
        return LIMIT - trainer.plan["probes"][0]["headroom"] + (placed_bytes(state) if startup else 0)

    return needed(looped(steps=1), 1, startup=True), needed(looped(), 1), needed(looped(), 2)


@attending("xla")
def test_each_phase_of_a_phased_run_is_planned_at_its_own_split(monkeypatch, tmp_path):
    """A run whose loop runs 1 pass in its first phase and 3 in its second (`phase_passes`), on devices with
    room for the one-pass step whole and for the three-pass step only in two microbatches, plans each phase
    when it begins, at an update's end: its first phase reads its batch whole, its second in two
    microbatches (row 5558), where binding the first plan's split would have run the second out of
    memory. Its boundary compiles nothing: the second phase's plan off the loop held each executable it
    compiled, the whole batch's that missed among them (`FitSearch.provisional`), which the boundary judges
    again in place of compiling it (train 967's F6). It is, bit for bit, the run read whole through its
    first phase, stopped there and resumed in two microbatches: each step the same program over the same
    state."""
    from recording import bits
    from test_plan import LIMIT, free

    from dew.checkpoints import Checkpoints

    tokens, _ = phased_draw(0)

    # The first phase is planned before its state is placed, the state's bytes beside its step
    # (`StepCompiler.planned_unplaced`), and the run keeps that plan: the devices' free bytes, which
    # `free` states, do not fall as the state is placed, so its room counts the state's bytes.
    once, whole, halves = phase_needs(monkeypatch, tokens)
    assert max(once, halves) < whole, (once, halves, whole)
    free(monkeypatch, (max(once, halves) + whole) // 2)
    planned = phased_trainer(looped(), 0)
    landed = phased_params(planned, tokens)
    assert planned.plan["split"] == 2
    assert [(probe["split"], probe["ahead"]) for probe in planned.plan["probes"]] == [(1, True), (2, True)]
    free(monkeypatch, LIMIT)
    directory = str(tmp_path / "pinned")
    phased_params(phased_trainer(looped(), 0, split=1, checkpoints=Checkpoints(directory)),
                  tokens, steps=2, checkpoint_every=2)
    pinned = phased_params(phased_trainer(looped(), 0, split=2,
                                          checkpoints=Checkpoints(directory)), tokens)
    for mine, theirs in zip(bits(landed), bits(pinned), strict=True):
        np.testing.assert_array_equal(mine, theirs)


@attending("xla")
def test_a_later_phases_search_off_the_loop_keeps_no_program_its_boundary_passes_over(monkeypatch):
    """A later phase planned off the loop (`dew.training.ahead.LaterPlans`) whose search compiled the step
    whole, which missed, and in halves, which fit, holds both until its boundary takes a plan, then keeps
    that plan's alone: each other program it compiled dropped, by the release its boundary takes
    (`LaterPlans.waited`), whose executable would hold its code and collectives' room outside XLA's pool
    while it lives (review of row 12131: a later phase's search was never released)."""
    import gc

    from test_plan import free

    from dew.nn.kernels import options
    from dew.training import _candidates

    tokens, _ = phased_draw(0)

    once, whole, halves = phase_needs(monkeypatch, tokens)
    assert max(once, halves) < whole, (once, halves, whole)
    free(monkeypatch, (max(once, halves) + whole) // 2)
    options.release()
    gc.collect()
    planned = phased_trainer(looped(), 0)
    phased_params(planned, tokens)
    assert [(probe["split"], probe["ahead"]) for probe in planned.plan["probes"]] == [(1, True), (2, True)]
    gc.collect()
    # The first phase's plan and the second's, one program each, kept; the second's whole step dropped.
    assert len(planned._compiler._executables) == 2, list(planned._compiler._executables)
    assert len(_candidates._CANDIDATES) <= 2, list(_candidates._CANDIDATES)


def test_a_phased_runs_later_phase_is_compiled_off_its_loop(monkeypatch, tmp_path):
    """A run whose loop runs 1 pass in its first phase and 3 in its second plans its second phase's step on
    a thread of its own once its first step is dispatched (`dew.training.ahead.LaterPlans`): the plan at the
    phase's boundary, made there against the devices, takes the executable that thread compiled, compiling
    none of its own (`Probe.ahead`), where a 4B decision run's GPUs idled 336 s while its second phase
    compiled at its boundary (M-MC-3q). The thread traces under the states the loop traces under, which
    JAX holds per thread (`dew._cache.carried`): a run with x64 on, its numerics and a kernel choice of its
    own.
    It lands where the run stopped at the end of its first phase and resumed lands, bit for bit, that run's
    second phase planned and compiled as it resumes."""
    from recording import bits
    from test_plan import LIMIT, free

    from dew.checkpoints import Checkpoints
    from dew.nn.kernels import generation
    from dew.nn.precision import Numerics

    free(monkeypatch, LIMIT)
    tokens, _ = phased_draw(0)
    the_runs = Numerics(matmul="highest", forms="accurate")
    trainer = phased_trainer(looped(), 0)
    with jax.enable_x64(new_val=True), generation.run_precision(the_runs), generation.chosen(rms_norm="xla"):
        landed = phased_params(trainer, tokens)
    assert [probe["ahead"] for probe in trainer.plan["probes"]] == [True]
    directory = str(tmp_path / "stopped")
    with jax.enable_x64(new_val=True), generation.run_precision(the_runs), generation.chosen(rms_norm="xla"):
        phased_params(phased_trainer(looped(), 0, checkpoints=Checkpoints(directory)), tokens, steps=2,
                      checkpoint_every=2)
        # The resumed run as a process of its own, which plans and compiles its second phase as it resumes.
        resumed = phased_trainer(looped(), 0, checkpoints=Checkpoints(directory))
        planned = phased_params(resumed, tokens)
    assert [probe["ahead"] for probe in resumed.plan["probes"]] == [False]
    for mine, theirs in zip(bits(landed), bits(planned), strict=True):
        np.testing.assert_array_equal(mine, theirs)


@attending("xla")
def test_a_phase_whose_program_plans_other_copies_counts_them_built_in_its_fit(monkeypatch):
    """A run whose loop runs 3 passes in its first phase and 1 in its second, in bf16 over fp32 weights with
    narrow copies on: the second phase's program plans other copies than the first's, which its step makes
    as it is handed the state, the first's let go, so its plan's fit counts them built, as a fresh state's
    step's does (train 769's review: the fit counted them only where the state held none, and a tight
    phase could run out of memory the plan said it fit)."""
    import gc

    from model_support import allocating
    from test_plan import LIMIT

    from dew.nn.kernels.generation import chosen

    tokens, _ = phased_draw(0)
    narrow = looped(steps=1).clone(dtype=jnp.bfloat16)
    # Each run on an allocator counting what it places (its copies as its plan's search builds them, or
    # beside its step where its compile builds none), nothing of the run before it live.
    allocating(monkeypatch, LIMIT, LIMIT)
    with chosen(narrow_copies="on"):
        phased = phased_trainer(narrow, 0, (3, 1))
        phased_params(phased, tokens)
        gc.collect()
        allocating(monkeypatch, LIMIT, LIMIT)
        fresh = phased_trainer(narrow, 0, None)
        state, _, _ = fresh.place()
        fresh.compile(state, {"text": jnp.asarray(tokens)})
    # The fresh state's step counts the copies it makes; the phase's counts them too, with no more headroom.
    assert phased.plan["probes"][0]["headroom"] <= fresh.plan["probes"][0]["headroom"]


def cut_loop_loss(model, weights, tokens):
    """The stated program of pass weights under a cut: the cut loop's every exit, one forward, each through
    the head as its last pass's output is, their cross entropies weighed before the mean; the loss and its
    gradient."""
    passing = exiting(model)
    inputs, targets = tokens[:, :-1], tokens[:, 1:]

    def run(variables):
        def loss(params):
            held = {**variables, "params": params}
            hidden, sown = passing.apply(held, inputs, method="hidden_states", mutable=[EXITS])
            earlier = passing.exit_passes(sown).states
            terms = [optax.softmax_cross_entropy_with_integer_labels(
                passing.apply(held, states, method="logits_from_hidden"), targets)
                for states in (*earlier, hidden)]
            return jnp.mean(sum(weight * term for weight, term in zip(weights, terms, strict=True)))
        return jax.value_and_grad(loss)(variables["params"])
    return run


@attending("xla")
def test_an_lm_loss_weighing_a_cut_loops_passes_is_its_exits_loss_at_their_weights():
    """Under a cut (`backprop_steps=1` of 3 passes) the passes' terms are the cut loop's exits, one forward,
    a held-back pass's exit training its coda and the head alone: the loss and every parameter's gradient on
    par from float64 with that stated program, the exits read off the loop's `exits` (check 1)."""
    model = looped().clone(loop=Loop(STEPS, layers=(1, 2), backprop_steps=1))
    weights = (0.2, 0.3, 0.5)
    tokens = jnp.asarray(np.random.default_rng(3).integers(0, 256, (2, 17)), jnp.int32)
    draw = drawn(model.init, tokens[:, :-1])

    assert_as_exact(jax.jit(lm_loss(model, weights, tokens)), jax.jit(cut_loop_loss(model, weights, tokens)),
                    draw, "pass-weighed LM loss under a cut", seeds=PASS_SEEDS,
                    truth_fn=jax.jit(cut_loop_loss(float64_twin(model), weights, tokens)))


@attending("xla")
def test_a_pass_count_a_phase_whose_last_is_not_the_models_is_refused():
    """The last phase's count is the one the model holds and the run hands on: another is refused."""
    from dew.training import Trainer

    with pytest.raises(ValueError):
        Trainer(LMObjective(looped(), 16), optax.sgd(0.1), key=jax.random.key(0),
                advanced=TrainerAdvanced(phase_passes=(1, 2)))


@attending("xla")
def test_a_phases_objective_is_its_own_whatever_objectives_it_holds():
    """A distillation of a looped student (its student and teacher objectives inside it): the objective a
    first phase's step is built from runs its student one pass while the run's own, which validation and
    the handed-on model read, still runs three, neither sharing the other's student or teacher."""
    from dew.objectives.distillation import DistillationObjective
    from dew.training.phase_passes import PhasePasses

    teacher = CausalTransformer(vocab_size=256, emb_features=32, num_layers=2, num_heads=2, mlp_features=48,
                                max_seq_len=128)
    run = DistillationObjective(LMObjective(looped(), 16, ema_decay=None),
                                LMObjective(teacher, 16, ema_decay=None), alpha=0.5, temperature=1.0)
    phases = PhasePasses.of(run, (1, STEPS))
    first = phases.objective_for(1)
    assert first.student.model.loop.steps == 1 and run.student.model.loop.steps == STEPS
    assert first.student is not run.student and first.teacher is not run.teacher
    assert phases.objective_for(1) is first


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

    def trainer_of(model, directory, advanced=None, **phased):
        return Trainer(LMObjective(model, 16), optax.sgd(0.1), key=jax.random.key(0),
                       advanced=dataclasses.replace(advanced or TrainerAdvanced(), layout=Layout(min_shard=1,
                                                                                                 tolerance=1.0),
                                                    rollout=rollout),
                       checkpoints=Checkpoints(str(directory), keep=8), **phased)

    whole = trainer_of(model, tmp_path / "phased", advanced=TrainerAdvanced(phase_passes=(1, STEPS))).fit(
        data, steps=4, log_every=100, checkpoint_every=None)
    trainer_of(model.with_passes(1), tmp_path / "apart").fit(data, steps=2, log_every=100, checkpoint_every=1)
    apart = trainer_of(model, tmp_path / "apart").fit(data, steps=4, log_every=100, checkpoint_every=1)
    assert int(apart.step) == 4
    assert_same(parameters(whole), parameters(apart), "the phased fit is not its phases' runs")


@attending("xla")
def test_a_one_phase_fit_over_a_loader_that_marks_no_phase_trains_past_its_first_step():
    """A looped LM's fit whose one phase states its pass count (`phase_passes`) over a loader of one reader,
    which marks no phase on its batches (`dew.batch.PHASE`: such a batch is its one phase's), trains on past
    its first step, no later phase to plan off the loop (row 15192: the phase read off its first batch as
    marked raised once it had stepped)."""
    from affine_run import Replaying

    from dew.data.dataset import Loader
    from dew.training import Layout, Trainer

    rows = jax.device_count() * PHASED_ROWS
    tokens = np.random.default_rng(4).integers(0, 256, (rows, 17)).astype(np.int32)
    loader = Loader(lambda partition: Replaying(lambda position: {"text": tokens}), None, batch=rows,
                    records=None)
    advanced = TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0), phase_passes=(STEPS,))
    trainer = Trainer(LMObjective(looped(), 16), optax.sgd(0.1), key=jax.random.key(0), advanced=advanced)
    assert int(trainer.fit(loader, steps=3, log_every=100, checkpoint_every=None).step) == 3


class Flops:
    """A tracker of each logged step's `train/flops`."""

    def __init__(self):
        self.at: dict[int, float] = {}

    def log(self, scalars, step: int) -> None:
        if "train/flops" in scalars:
            self.at[step] = scalars["train/flops"]

    def artifact(self, value, step: int) -> None:
        pass

    def close(self) -> None:
        pass


def phased_fit(directory, phases: tuple[int, ...] | None, steps: int, **options):
    """A phased run (`phased_trainer`) fitted to `steps` over `phased_loader`'s draw, checkpointed at every
    step in `directory`."""
    from dew.training import Checkpoints

    tokens, _ = phased_draw(0)
    return phased_trainer(looped(), 0, phases, checkpoints=Checkpoints(str(directory), keep=8)).fit(
        phased_loader(tokens), steps=steps, log_every=100, checkpoint_every=1, **options)


@attending("xla")
def test_a_phased_run_resumed_under_other_phase_passes_is_refused(tmp_path):
    """A phased run's checkpoint records the passes each phase ran (`PhasePasses.training_record`): a resume
    whose phases run other counts, the first phase's 1 now 2, or none, the loop's own count throughout,
    computes another step and is refused, where a resume under its own counts goes on (row 14126: resumed
    without detection)."""
    fitted = functools.partial(phased_fit, tmp_path)
    fitted((1, STEPS), 2)
    # Other counts, or none: the same model at its loop's own count throughout (review).
    for phases in ((2, STEPS), None):
        with pytest.raises(ValueError):
            fitted(phases, 3, resume="require")
    assert int(fitted((1, STEPS), 3, resume="require").step) == 3
@attending("xla")
def test_a_phased_run_resumed_with_its_unread_phases_changed_goes_on(tmp_path):
    """A phased run's checkpoint records the passes of the phases its run trained (`PhasePasses.trained`): a
    resume whose data appends a phase, under counts that change a phase its run has not reached and count
    the appended one, goes on into it, as its data's position allows, where one that changes a phase its
    run trained is refused (train 1490's P-F3: the whole list compared, a phase appended refused)."""
    from dew.data import phases

    exact_fit(tmp_path, phases(DataPhase(corpus(1), Steps(2)), DataPhase(corpus(2))), (1, STEPS), 2)
    # Step 2 read phase 0 alone: phase 1 now ends at step 4 at 2 passes, a third phase after it read at 5.
    appended = phases(DataPhase(corpus(1), Steps(2)), DataPhase(corpus(2), Steps(4)), DataPhase(corpus(3)))
    assert int(exact_fit(tmp_path, appended, (1, 2, STEPS), 5, resume="require").step) == 5
    # Phase 1 read at 2 passes: another count there is refused, its own goes on.
    with pytest.raises(ValueError):
        exact_fit(tmp_path, appended, (1, STEPS, STEPS), 6, resume="require")
    assert int(exact_fit(tmp_path, appended, (1, 2, STEPS), 6, resume="require").step) == 6


@attending("xla")
def test_a_phase_a_token_clock_step_crossed_unread_resumes_under_any_count(tmp_path):
    """A phased run on the token clock whose first step's commits (eight rows of 16 targets, 128) pass two
    phases' ends at once steps next in the third: its checkpoint records the passes of the phases it trained,
    the first and the third, and none of the second (`PhasePasses.trained`), so a resume that changes the
    second's count goes on, and one that changes the first's or the third's is refused (train 1504's F4;
    its review: held by the record's own test alone)."""
    from dew.data import Tokens, phases

    data = phases(DataPhase(corpus(1), Tokens(64)), DataPhase(corpus(2), Tokens(96)), DataPhase(corpus(3)))
    exact_fit(tmp_path / "run", data, (1, 2, STEPS), 2)
    for counts in ((2, 2, STEPS), (1, 2, 2)):
        # Each a run of its own counts (a fresh one trains under them), refused by the checkpoint alone.
        assert int(exact_fit(tmp_path / "-".join(map(str, counts)), data, counts, 1).step) == 1
        with pytest.raises(ValueError):
            exact_fit(tmp_path / "run", data, counts, 3, resume="require")
    assert int(exact_fit(tmp_path / "run", data, (1, STEPS, STEPS), 3, resume="require").step) == 3


def exact_fit(directory, data, counts: tuple[int, ...], steps: int, **options):
    """A run of `looped` over `data`, its phases' passes `counts` (its loop's own the last's), fitted to
    `steps` and checkpointed at every step in `directory`: its data restored exactly where it stopped, or the
    resume refused, none restarting it."""
    from test_data_mixtures import READ

    from dew.data.compile import compile
    from dew.training import Checkpoints, Layout, Trainer

    advanced = TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0), phase_passes=counts,
                               data_resume="exact")
    trainer = Trainer(LMObjective(looped(steps=counts[-1]), 16), optax.sgd(0.1), key=jax.random.key(0),
                      advanced=advanced, checkpoints=Checkpoints(str(directory), keep=8))
    return trainer.fit(compile(data, read="indexed", loading=READ, resume="exact"), steps=steps,
                       log_every=100, checkpoint_every=1, **options)


def test_a_runs_trained_phases_are_those_it_stepped_or_resumed():
    """The phases whose passes a checkpoint records (`PhasePasses.trained`): none for a fresh state before
    its first step, so a checkpoint of no step records none and binds no count, its record an empty list,
    which no checkpoint written before they were recorded holds (train 1519's P-F2); every one for a state
    the fit was handed; then each its main loop's batches were read in (`took`) and those the checkpoint it
    resumed recorded (an older one's full list each of its phases), so a resume that moves its data back a
    phase forgets none it trained, while a batch it only compiles or a cooldown reads (`at`) adds none, and
    a phase a step crossed into the next of is recorded null; a resume's counts compare at the trained
    phases alone (`trained_counts`) (reviews of train 1490's P-F3, train 1504's F4)."""
    from dew.training.phase_passes import PhasePasses, trained_counts
    from dew.training.startup import training_differs

    objective = LMObjective(looped(), 16)
    passes = PhasePasses.of(objective, (1, 2, STEPS))

    def recorded() -> list | None:
        return passes.training_record(objective, trained=passes.trained).get("phase_passes")

    passes.began(handed=False)
    assert recorded() == []
    # It binds no count: a run that states none, or other counts, resumes it.
    for now in ({}, {"phase_passes": [2, 2, STEPS]}):
        assert training_differs({"phase_passes": recorded()}, now) == []
    passes.at({PHASE: Phase(1)})
    passes.took({PHASE: Phase(0)})
    passes.took({PHASE: Phase(2)})
    assert recorded() == [1, None, STEPS]
    assert trained_counts([1, None, STEPS], [1, 5, STEPS, 4]) == [1, None, STEPS]
    assert trained_counts([1, None, STEPS], [2, 2, STEPS]) != [1, None, STEPS]
    passes.began(handed=False)
    passes.resumed({"phase_passes": [1, 2]})
    passes.took({PHASE: Phase(0)})
    assert recorded() == [1, 2]
    passes.began(handed=True)
    assert recorded() == [1, 2, STEPS]


def test_a_phased_runs_work_counts_each_step_at_its_phases_pass_count():
    """A fit over two phases, its loop one pass in the first and three in the second (`phase_passes`),
    counts each step's work (`train/flops`, which train/mfu divides) as a run of its phase's pass count
    counts the same step: the first phase's at one pass, not the model the run hands on."""
    import optax
    from test_data_mixtures import READ

    from dew.data import phases
    from dew.data.compile import compile
    from dew.training import Layout, Trainer

    def counted(model, data, steps, advanced=None, **phased):
        flops = Flops()
        Trainer(LMObjective(model, 16), optax.sgd(0.1), key=jax.random.key(0), tracker=flops,
                advanced=dataclasses.replace(advanced or TrainerAdvanced(), layout=Layout(min_shard=1,
                                                                                          tolerance=1.0)),
                **phased).fit(
            compile(data, read="indexed", loading=READ), steps=steps, log_every=1, checkpoint_every=None)
        return flops.at

    phased = counted(looped(), phases(DataPhase(corpus(1), Steps(2)), DataPhase(corpus(2))), 4,
                     advanced=TrainerAdvanced(phase_passes=(1, STEPS)))
    one = counted(looped().with_passes(1), corpus(1), 1)
    three = counted(looped(), corpus(2), 1)
    assert one[1] < three[1]
    assert [phased[step] for step in (1, 2, 3, 4)] == [one[1], one[1], three[1], three[1]]


@attending("xla")
def test_an_lm_validation_of_metrics_alone_reports_each_pass():
    """A pass-weighed LM's validation of its perplexity alone (no loss asked) reports each pass's under
    `val/pass_<k>/perplexity`, the last pass's the run's own."""
    from dew.objectives.lm.objective import Perplexity
    from dew.training.evaluation import Evaluation

    objective = LMObjective(looped(), 16, pass_weights="mean")
    rows = np.random.default_rng(4).integers(0, 256, (2, jax.device_count(), 17), dtype=np.int32)
    variables = objective.init(jax.random.key(0))

    def split(partition):
        return iter([{"text": rows[index]} for index in range(2)])

    scores = Evaluation.run(objective, variables, split, key=1, metrics=(Perplexity(),)).scores
    assert {f"val/pass_{k}/perplexity" for k in range(1, STEPS + 1)} <= set(scores)
    assert scores[f"val/pass_{STEPS}/perplexity"] == scores["val/perplexity"]


@attending("xla")
def test_a_qk_clip_reads_every_scored_exits_head():
    """A decision loss weighing a looped backbone's passes, the first weighed and the last not, sows for
    QK-Clip its head's logit maxima at every scored exit, a call each (`dew.batch.sown_calls`), which the
    clip reads at their largest: each row and head's the largest any pass count's own model's head reads
    (`with_passes(k)`), on par from float64 (check 1), the first pass's among them (row 7909)."""
    import functools

    from flax.traverse_util import flatten_dict

    from dew.decision.task import laid_out
    from dew.nn.inspection import QK

    model = looped()
    weighed = decision_objective(model, (1.0, 0.0, 0.0))
    (batch,) = list(decision_rows(EXAMPLES, 8, EXAMPLES, objective=weighed.data()).val(DataPartition()))
    batch = {name: value for name, value in batch.items() if name != VALID_ROWS}
    inputs = laid_out(batch, weighed.bounds.segments)
    step = Step(jnp.asarray(0), jax.random.key(0), None, qk_stats=True)

    def maxima(tree):
        """The logit maxima a QK-Clip reads of the head's attention layers, by their paths: each layer's
        largest over its calls."""
        return {"/".join(path): functools.reduce(jnp.maximum, calls)
                for path, calls in flatten_dict(tree).items() if path[-1] == "max_logits"}

    def sown(variables):
        _, aux = weighed.loss(variables, batch, step)
        calls = {len(calls) for path, calls in flatten_dict(aux.qk_stats["head"]).items()
                 if path[-1] == "max_logits"}
        assert calls == {STEPS}, f"a call of the head a scored exit, not {calls}"
        return maxima(aux.qk_stats["head"])

    def apart(backbone):
        def run(variables):
            found = [decision_objective(backbone.with_passes(k, exits=False), None).model.observed_logits(
                variables, inputs, opened=[QK])[1][QK]["head"] for k in range(1, STEPS + 1)]
            return jax.tree.map(lambda *leaves: jnp.max(jnp.stack(leaves), axis=0), *map(maxima, found))
        return run

    draw = drawn(weighed.init)

    assert_as_exact(jax.jit(sown), jax.jit(apart(model)), draw, "every exit's head QK maxima",
                    seeds=PASS_SEEDS, truth_fn=jax.jit(apart(float64_twin(model))))
