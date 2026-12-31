"""Training a looped model at every pass count at once (`pass_weights`, ledger 5480/5481) and its pass count
grown phase by phase (`Trainer`'s `phase_passes`): each loss and gradient is the passes' own models' at
their weights, on par from float64 (check 1), and a phased run steps each phase at its own count."""

import dataclasses
import itertools
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from decision_support import brief_joint_row, decision_rows, fitted
from flax import linen as nn
from model_support import attending, float64_twin
from reference_error import assert_as_exact, dew_path

from dew.batch import PHASE, Phase
from dew.data import Phase as DataPhase, Steps
from dew.data.dataset import DataPartition
from dew.data.text import ByteTokenizer
from dew.decision import Choice, DecisionObjective, Example, Specials
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.objectives import DistillationObjective
from dew.objectives.base import Step
from dew.objectives.distillation import TEACHER
from dew.objectives.lm.objective import LMObjective
from dew.objectives.passes import exiting, exits_weighed
from dew.objectives.refinement import RefinementLoss
from dew.training import TrainerAdvanced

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


def test_an_objective_names_the_loop_its_step_runs_over_that_decoders_own_variables():
    """`Objective.looped`, what a plan prices a loop's gathered passes by: an LM objective whose loss weighs
    each pass's exit names its decoder with every pass exiting (`exiting`), one scoring the last pass alone
    the decoder as built, each over the objective's tree whatever its leaves; a decision objective weighing
    its passes names its backbone so, over the backbone's part of every collection; and an objective over a
    decoder that loops no one block (several blocks, or none) names none (row 15418)."""
    from dew.decision import JointSchemaHead
    from dew.decision.layout import SegmentLayout

    model = looped()
    tree = {"params": {"layers_0": jax.ShapeDtypeStruct((2,), jnp.float32)}}
    decoder, variables = LMObjective(model, 8, pass_weights="mean").looped(tree)
    assert isinstance(decoder, CausalTransformer) and variables is tree
    assert decoder.loop == dataclasses.replace(model.loop, exits=True)
    decoder, _ = LMObjective(model, 8).looped(tree)
    assert isinstance(decoder, CausalTransformer) and decoder.loop == model.loop
    for unlooped in (model.with_loop(None), model.with_loop(Loop(2, blocks=((0, 1), (1, 2))))):
        assert LMObjective(unlooped, 8).looped(tree) is None
    # A distillation names its student's, over the student's own tree, its parameters the objects the
    # objective holds, which a plan finds where they are stored by (row 17557: it named none).
    distilled = DistillationObjective(LMObjective(model, 8), LMObjective(model.with_loop(None), 8))
    decoder, variables = distilled.looped({**tree, TEACHER: {"params": {}}})
    assert isinstance(decoder, CausalTransformer) and decoder.loop == model.loop
    assert variables["params"] is tree["params"] and TEACHER not in variables
    layout = SegmentLayout.joint_row(max_len=512)
    decision = DecisionObjective(model.clone(max_seq_len=layout.max_len), tokenizer=ByteTokenizer(),
                                 specials=SPECIALS, layout=layout, pass_weights=(0.2, 0.3, 0.5),
                                 head=JointSchemaHead(32, width=16, routing_layers=1, layers=1, heads=2,
                                                      feedforward=32))
    backbone, part = decision.looped({"params": {"backbone": "trained", "head": "its own"},
                                      "frozen": {"backbone": "base"}})
    assert isinstance(backbone, CausalTransformer)
    assert backbone.loop == dataclasses.replace(model.loop, exits=True)
    assert part == {"params": "trained", "frozen": "base"}



class _EveryExit(LMObjective):
    """An LM whose step runs every pass's exit whatever its weights (`passes.exiting` of none, as a
    validation's): the reference a zero-weight pass's skipped exit is held against."""

    def _weighing(self, *, train: bool) -> None:
        return None

@attending("xla")
def test_a_pass_of_weight_zero_runs_no_exit_and_leaves_the_loss_as_it_was():
    """`pass_weights` with a pass of weight zero runs no exit there (`Loop.exits` naming the earlier passes of
    a nonzero weight, so its coda is never run), a loop stating every pass's exit too, and the loss and every
    parameter's gradient are on par from float64 with the same weights' over a loop whose every pass exits
    (check 1; row 16509). A refinement
    toward each document's best pass reads every pass's scores, so beside it every pass exits."""
    model = looped()
    weights = (0.25, 0.0, 0.75)
    skipping, every = (objective(model, 16, pass_weights=weights) for objective in (LMObjective, _EveryExit))
    decoder, _ = skipping.looped({})
    assert isinstance(decoder, CausalTransformer) and decoder.loop.exits == (0,)
    # A loop stating every pass's exit runs no zero-weight one in training either, and a validation, which
    # reports each pass, runs every one.
    stated = LMObjective(model.with_passes(exits=True), 16, pass_weights=weights)
    decoder, _ = stated.looped({})
    assert isinstance(decoder, CausalTransformer) and decoder.loop.exits == (0,)
    validated = exiting(stated.model, exits_weighed(stated.pass_weights, every=True, exit_entropy=None,
                                                    refinement=None))
    assert isinstance(validated, CausalTransformer) and validated.loop.exits is True
    # A loop stating its scored passes keeps them, not every pass (train 1734's review F3).
    decoder, _ = LMObjective(model.with_passes(exits=(0,)), 16, pass_weights=weights).looped({})
    assert isinstance(decoder, CausalTransformer) and decoder.loop.exits == (0,)
    reads = model.with_loop(Loop(STEPS, layers=(1, 2), step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    best = LMObjective(reads, 16, pass_weights=weights, refinement=RefinementLoss(0.5, target="best"))
    decoder, _ = best.looped({})
    assert isinstance(decoder, CausalTransformer) and decoder.loop.exits is True
    batch = {"text": jnp.asarray((np.arange(2 * 17).reshape(2, 17) * 7) % 256, jnp.int32)}
    step = Step(jnp.asarray(0), jax.random.key(0), None)

    def scored(objective):
        return jax.jit(loss_and_gradient(objective, batch, step))

    truth = _EveryExit(float64_twin(model), 16, pass_weights=weights)
    assert_as_exact(scored(skipping), dew_path(scored(every)), drawn(every.init), "a zero-weight pass's exit",
                    seeds=PASS_SEEDS, truth_fn=scored(truth))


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


@pytest.mark.parametrize("weights", [None, (0.0, 0.0, 1.0)], ids=["unweighed", "the-last-alone"])
def test_a_loss_weighing_no_earlier_pass_scores_every_exit_beside_its_fused_last_pass(weights):
    """An objective whose loss weighs no pass before the last (no `pass_weights`, or weights on the last
    alone), its head tiled, asked for every exit's scores beside its fused sum (`token_scores`' `exits` and
    `z_loss`, a diagnostic reading of the loop): it scores each pass's exit through the unfused head and
    sums the last pass's alone, weighing no pass (`_exited`)."""
    model = looped()
    objective = LMObjective(model, 16, pass_weights=weights, head_tile=(8, 64))
    (variables,) = drawn(objective.init)(0)
    text = jnp.asarray((np.arange(2 * 17).reshape(2, 17) * 7) % 256, jnp.int32)
    scores = objective.token_scores(variables, text, exits=True, z_loss=0.0)
    assert scores.total is not None and scores.exits is not None
    assert len(scores.exits[0]) == STEPS and np.isfinite(np.asarray(scores.total))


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


def phased_trainer(model, seed, phases: tuple[int, ...] | None = (1, STEPS), advanced=None, pass_weights=None,
                   **options):
    """A trainer of `model`'s LM over 16 tokens, its passes weighed by `pass_weights`, its loop at 1 pass in
    phase 0 and STEPS in phase 1 (none where `phases` is None)."""
    from dew.training import Layout, Trainer

    return Trainer(LMObjective(model, 16, pass_weights=pass_weights), optax.sgd(0.1),
                   key=jax.random.key(int(seed)),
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


def test_a_phased_runs_later_phase_is_compiled_off_its_loop(monkeypatch, tmp_path):
    """A run whose loop runs 1 pass in its first phase and 3 in its second plans its second phase's step on
    a thread of its own once its first step is dispatched (`dew.training.ahead.LaterPlans`): the plan at the
    phase's boundary, made there against the devices, takes the executable that thread compiled, compiling
    none of its own (`Probe.ahead`), where a decision run's GPUs idled while its second phase compiled at
    its boundary. The thread traces under the states the loop traces under, which
    JAX holds per thread (`dew._cache.carried`): a run with x64 on, its numerics and a kernel choice of its
    own.
    It lands where the run stopped at the end of its first phase and resumed lands, bit for bit, that run's
    second phase planned and compiled as it resumes; a resume under another share of its first pass is
    refused before it reopens the run (its objective's training record states its pass weights,
    `PassWeights.setting_record`; row 16521: one trained on unrefused)."""
    from recording import bits
    from test_plan import LIMIT, free

    from dew.checkpoints import Checkpoints
    from dew.nn.kernels import generation
    from dew.nn.numerics import Numerics

    free(monkeypatch, LIMIT)
    tokens, _ = phased_draw(0)
    the_runs = Numerics(matmul="highest", forms="accurate")
    share = {"first": 0.2}
    trainer = phased_trainer(looped(), 0, pass_weights=share)
    with jax.enable_x64(new_val=True), generation.run_precision(the_runs), generation.chosen(rms_norm="xla"):
        landed = phased_params(trainer, tokens)
    assert [probe["ahead"] for probe in trainer.plan["probes"]] == [True]
    directory = str(tmp_path / "stopped")
    with jax.enable_x64(new_val=True), generation.run_precision(the_runs), generation.chosen(rms_norm="xla"):
        phased_params(phased_trainer(looped(), 0, pass_weights=share, checkpoints=Checkpoints(directory)),
                      tokens, steps=2, checkpoint_every=2)
        with pytest.raises(ValueError):
            phased_params(phased_trainer(looped(), 0, pass_weights={"first": 0.8},
                                         checkpoints=Checkpoints(directory)), tokens)
        # The resumed run as a process of its own, which plans and compiles its second phase as it resumes:
        # from a copy of its directory, as a run started again in its own takes the step it kept there.
        copied = shutil.copytree(directory, tmp_path / "copied")
        resumed = phased_trainer(looped(), 0, pass_weights=share, checkpoints=Checkpoints(str(copied)))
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


def test_the_allocator_counts_no_buffer_of_an_array_deleted_while_it_is_read(monkeypatch):
    """The allocator a memory test reads (`model_support.allocating`: every buffer placed on it counted by its
    storage, gone once deleted) counts an array placed on it, and none of it where it is deleted between the
    allocator's listing the live arrays and its reading their storage: a step on the main thread donating
    its state while a later phase's plan reads the allocator beside it (`ahead`'s "dew-later-phases"), whose
    read of the deleted array's storage raised (row 20324)."""
    from model_support import allocating

    device = jax.devices()[0]
    allocating(monkeypatch, 1 << 30, 1 << 30)
    held = jax.device_put(np.ones((256, 256), np.float32), device)
    placed = device.memory_stats()["bytes_in_use"]
    # The live arrays as the plan's thread lists them, then the step's donation of one before it reads it.
    listed = jax.live_arrays()
    held.delete()
    monkeypatch.setattr(jax, "live_arrays", lambda: listed)
    assert placed >= held.nbytes and device.memory_stats()["bytes_in_use"] == placed - held.nbytes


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
