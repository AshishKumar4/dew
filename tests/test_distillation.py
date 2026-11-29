"""Knowledge distillation from a frozen teacher: the MaxText loss, its
schedules, the feature pairs, and the objective through the trainer.

The arithmetic is checked against MaxText 0.2.4's
`CombinedDistillationStrategy.compute_loss`, transcribed in float64 torch
in tools/distillation_reference.py and run on two tiny fixed-seed decoders
into tests/fixtures/distillation: the loss, its reported terms, and the
gradient with respect to the student's parameters, which the test chains
from the reference's logit and feature cotangents through the models with
`jax.vjp`. The rest runs through the objective on the same decoders: the
weights at the schedules' ends, a projection only where widths differ, the
refusal of a vocabulary mismatch, and a real trainer run on CPU where the
teacher never moves and a resumed run lands where the straight one does.
"""

import dataclasses
import functools
import itertools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from arm_forms import dew_path
from flax import linen as nn
from flax.traverse_util import unflatten_dict
from model_support import attending
from reference_error import as_given, assert_as_exact, widened
from test_model_flops import forward_products

from dew.batch import TEXT_KEY
from dew.data import Memory
from dew.data.dataset import DataPartition, Loader, replayed
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives import DistillationObjective
from dew.objectives.base import EMASpec, Step, head_tile_of
from dew.objectives.distillation import PROJECTIONS, TEACHER
from dew.objectives.lm import LMObjective
from dew.objectives.routing import ExpertBalance, RoutedStatistics
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "distillation"
META = json.loads((FIXTURES / "meta.json").read_text())
SEQ = META["seq_len"]
VOCAB = META["vocab"]
TINY_SHARD = 256


def fixture() -> dict:
    with np.load(FIXTURES / "fixture.npz") as data:
        return dict(data.items())


def tree(arrays: dict, prefix: str) -> dict:
    """The variables the fixture stores under `prefix`, nested again."""
    return unflatten_dict({tuple(name[len(prefix):].split("/")): jnp.asarray(value)
                           for name, value in arrays.items() if name.startswith(prefix)})


def models():
    return CausalTransformer(**META["student"]), CausalTransformer(**META["teacher"])


def fixture_objective(arrays: dict, student_type=LMObjective, teacher_type=LMObjective,
                      **overrides) -> tuple[DistillationObjective, dict]:
    """The objective over the fixture's variables, its projections included, its student a `student_type`
    and its teacher a `teacher_type`."""
    student_model, teacher_model = models()
    student = student_type(student_model, SEQ, pad_id=META["pad_id"], ema_decay=None,
                          variables=tree(arrays, "student/"))
    teacher = teacher_type(teacher_model, SEQ, ema_decay=None, variables=tree(arrays, "teacher/"))
    settings = {"alpha": META["alpha"], "temperature": META["temperature"], "beta": META["beta"],
                "features": [tuple(pair) for pair in META["pairs"]], **overrides}
    objective = DistillationObjective(student, teacher, **settings)
    params = nn.unbox(objective.init(jax.random.key(0)))
    if PROJECTIONS in params["params"]:
        projections = {name: jnp.asarray(arrays[name]) for name in params["params"][PROJECTIONS]}
        params["params"] = {**params["params"], PROJECTIONS: projections}
    return objective, params


def fixture_batch(arrays: dict) -> dict:
    return {TEXT_KEY: jnp.asarray(arrays["tokens"])}


def step_at(index=0, key=1, ema=None) -> Step:
    return Step(step=jnp.asarray(index), key=jax.random.key(key), ema=ema)


def teacher_outputs(arrays: dict, variables=None) -> tuple[np.ndarray, np.ndarray]:
    """The teacher's logits and its paired layers' outputs, `[L, B, T, D]`, from the float32
    forward the objective runs, over `variables` (by default the fixture's teacher). The fixture
    stores none: the outputs its generator saw were another XLA's rounding of that forward (up to
    2.7e-6 off in states of about 8), which, fed to the reference, would leave that rounding in
    Dew's distance from float64 alone. A float64 truth's widened variables run in float32 too:
    the teacher's outputs are the reference's data, not what it computes."""
    variables = {"params": tree(arrays, "teacher/")["params"]} if variables is None else variables
    variables = jax.tree.map(lambda leaf: np.asarray(leaf, np.float32), variables)
    with jax.enable_x64(new_val=False):
        logits, states = teacher_forward()(variables, jnp.asarray(arrays["tokens"][:, :-1]))
        return np.asarray(logits), np.stack([np.asarray(state) for state in states])


@functools.cache
def teacher_forward():
    """The teacher's float32 forward `teacher_outputs` reads, compiled once for every draw."""
    from tools.distillation_reference import dew_outputs

    teacher, layers = models()[1], [layer for layer, _ in META["pairs"]]
    return jax.jit(lambda variables, ids: dew_outputs(teacher, variables, ids, layers))


DISTILLATION_SEEDS = {"terms": 64, "gradient": 16, "wide temperature": 8}
"""Check 1's declared seeds, each sized by `seeds_for` on armada at the suite's host level: the loss's terms
and the student's gradient (2026-10-21), and the wide temperature's (2026-11-22), 8 for its tiled arm paired
with the whole logits' as the gate compiles them."""

TILE = (6, META["student"]["vocab_size"])
"""A tiled head whose full KL takes 3 of a row's positions a slice (`chunked.head_divergence`), which do not
divide the fixture's 8."""


def drawn_parameters(params):
    """`draw(seed)` over the objective's whole tree, the teacher's and the projections included:
    seed 0 the fixture's, each other seed every leaf moved by a relative 1e-2 of its own."""
    def draw(seed):
        if seed == 0:
            return (params,)
        keys = iter(jax.random.split(jax.random.key(seed), len(jax.tree.leaves(params))))
        return (jax.tree.map(lambda leaf: np.asarray(
            leaf * (1 + 1e-2 * jax.random.normal(next(keys), leaf.shape, leaf.dtype)), leaf.dtype), params),)

    return draw


def reference_run(arrays: dict, kind: str, outputs, teacher, dtype: str, *, cotangents: bool):
    """The reference transcription run in torch at the `dtype` named, on the student's `outputs`,
    its logits and projected features, beside the `teacher`'s (`teacher_outputs`): its loss, its
    terms, and, where `cotangents`, its cotangents on those outputs (None otherwise)."""
    import torch

    from tools.distillation_reference import distillation_loss

    targets = arrays["tokens"][:, 1:]
    logits, features = (torch.tensor(np.asarray(value), requires_grad=cotangents) for value in outputs)
    teacher_logits, teacher_features = (torch.tensor(value) for value in teacher)
    loss, terms = distillation_loss(
        logits, teacher_logits, torch.tensor(targets, dtype=torch.int64),
        torch.tensor((targets != META["pad_id"]).astype(np.float32)), features, teacher_features,
        META["alpha"], META["temperature"], META["beta"], kind, dtype=getattr(torch, dtype))
    reported = {name: value.item() for name, value in terms.items()}
    if not cotangents:
        return loss.item(), reported, None
    d_logits, d_features = torch.autograd.grad(loss, (logits, features))
    return loss.item(), reported, (d_logits.numpy(), d_features.numpy())


def student_outputs(model, trainable, ids):
    """The student's logits and its paired layers' outputs projected, as the reference reads them
    (`tools/distillation_reference.py:dew_outputs`)."""
    from tools.distillation_reference import dew_outputs

    variables = {"params": {name: value for name, value in trainable.items() if name != PROJECTIONS}}
    logits, states = dew_outputs(model, variables, ids, [layer for _, layer in META["pairs"]])
    projections = trainable[PROJECTIONS]
    return logits, jnp.stack([state @ projections[f"projection_{index}"]
                              for index, state in enumerate(states)])


@functools.cache
def student_forward(*, wide: bool):
    """The student's outputs (`student_outputs`), compiled once for every draw: in float64 where
    `wide`, over float64 leaves under `jax.enable_x64`."""
    model = models()[0]
    model = model.clone(dtype=jnp.float64) if wide else model
    return jax.jit(lambda trainable, ids: student_outputs(model, trainable, ids))


@functools.cache
def student_pullback(*, wide: bool):
    """The pullback of the student's outputs (`student_forward`) of `cotangents`, compiled once."""
    model = models()[0]
    model = model.clone(dtype=jnp.float64) if wide else model
    return jax.jit(lambda trainable, ids, cotangents: jax.vjp(
        lambda leaves: student_outputs(model, leaves, ids), trainable)[1](cotangents)[0])


# --------------------------------------------------------------------------
# The loss against the reference
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tiled", [False, True], ids=["whole", "tiled"])
@pytest.mark.parametrize("kind", ["cosine", "l2"])
def test_the_loss_and_its_terms_match_the_maxtext_reference(kind, tiled):
    """Loss and every reported term on par with the reference's own float32
    run over drawn students, teachers and projections (check 1): the truth
    runs the reference in float64 on the student's float64 forward, the
    reference in float32 on its float32 one, both beside the teacher's
    forward that Dew runs (`teacher_outputs`). Padding sits in the batch, so
    the mask is part of what agrees. With the student's head tiled (row 9067), the full KL reads both
    models' logits a tile of positions at a time, and the terms agree as they do whole."""
    arrays = fixture()
    objective, params = fixture_objective(arrays, feature_loss=kind)
    if tiled:
        assert objective.tile_head(TILE) is not None
    ids = jnp.asarray(arrays["tokens"][:, :-1])
    named = {"loss": "loss", "ce": "hard_loss", "distill/soft_loss": "soft_loss", "distill/kl": "kl_div_at_T",
             "distill/feature": "feature", "distill/teacher_loss": "teacher_loss"}

    @jax.jit
    def dew(params):
        loss, aux = objective.scalar_loss(params, fixture_batch(arrays), step_at())
        return {metric: {**aux.metrics, "loss": loss}[metric] for metric in named}

    @as_given
    def reference(params, dtype="float32"):
        wide = dtype == "float64"
        trainable = widened(params["params"]) if wide else params["params"]
        outputs = student_forward(wide=wide)(trainable, ids)
        loss, terms, _ = reference_run(arrays, kind, outputs, teacher_outputs(arrays, params[TEACHER]), dtype,
                                       cotangents=False)
        return {metric: np.float64({**terms, "loss": loss}[name]) for metric, name in named.items()}

    assert_as_exact(dew, reference, drawn_parameters(params), f"{kind} distillation terms",
                    seeds=DISTILLATION_SEEDS["terms"],
                    truth_fn=as_given(lambda params: reference(params, "float64")))


@pytest.mark.parametrize("kind", ["cosine", "l2"])
def test_a_float64_distillation_computes_its_terms_in_float64(kind):
    """A distillation of float64 models computes every term in float64: its loss and terms within
    float64 rounding of the reference transcription in float64 on the same models' float64 forwards
    (`assert_computes_the_oracle`), where a term narrowed to fp32 would sit fp32's rounding away."""
    from reference_error import assert_computes_the_oracle

    from tools.distillation_reference import dew_outputs

    arrays = fixture()
    _, params = fixture_objective(arrays, feature_loss=kind)
    ids = jnp.asarray(arrays["tokens"][:, :-1])
    named = {"loss": "loss", "ce": "hard_loss", "distill/soft_loss": "soft_loss", "distill/kl": "kl_div_at_T",
             "distill/feature": "feature", "distill/teacher_loss": "teacher_loss"}
    student_model, teacher_model = (model.clone(dtype=jnp.float64) for model in models())
    with jax.enable_x64(new_val=True):
        wide = widened(params)
        student = LMObjective(student_model, SEQ, pad_id=META["pad_id"], ema_decay=None,
                              variables=widened(tree(arrays, "student/")))
        teacher = LMObjective(teacher_model, SEQ, ema_decay=None, variables=widened(tree(arrays, "teacher/")))
        objective = DistillationObjective(student, teacher, alpha=META["alpha"],
                                          temperature=META["temperature"], beta=META["beta"],
                                          features=[tuple(pair) for pair in META["pairs"]], feature_loss=kind)
        loss, aux = jax.jit(objective.scalar_loss)(wide, fixture_batch(arrays), step_at())
        ran = {metric: np.float64({**aux.metrics, "loss": loss}[metric]) for metric in named}
        outputs = student_forward(wide=True)(wide["params"], ids)
        logits, states = dew_outputs(teacher_model, wide[TEACHER], ids, [layer for layer, _ in META["pairs"]])
        held = (np.asarray(logits), np.stack([np.asarray(state) for state in states]))
    reference_loss, terms, _ = reference_run(arrays, kind, outputs, held, "float64", cotangents=False)
    oracle = {metric: np.float64({**terms, "loss": reference_loss}[name]) for metric, name in named.items()}
    # The longest chain of roundings a term goes through: each teacher layer's attention, projections and
    # MLP (its sequence, twice its width and its MLP's width), the head over the vocabulary, a paired
    # state's projection and distance over the widest width, and the mean over the batch's positions.
    layers, width = META["teacher"]["num_layers"], META["teacher"]["emb_features"]
    roundings = (layers * (SEQ + 2 * width + META["teacher"]["mlp_features"]) + META["teacher"]["vocab_size"]
                 + 2 * width + ids.size)
    for metric in named:
        assert_computes_the_oracle(ran[metric], oracle[metric], f"{kind} {metric} in float64",
                                   roundings=roundings)


@pytest.mark.parametrize("tiled", [False, True], ids=["whole", "tiled"])
@pytest.mark.parametrize("kind", ["cosine", "l2"])
def test_the_student_gradient_matches_the_reference_cotangents(kind, tiled):
    """The gradient with respect to every trainable leaf, the projections
    included, on par with the reference's own float32 run over drawn
    students, teachers and projections (check 1): the truth pulls the
    reference's float64 cotangents at the student's float64 forward back
    through that forward, and the reference pulls its float32 cotangents at
    the float32 forward back through the student in float32, both beside the
    teacher's forward that Dew runs (`teacher_outputs`). With the student's head tiled, the full KL's
    slices of positions do not divide the rows' (`TILE`), so the last slice runs past them (row 10978's
    review: a tail at temperature 0 left the head's gradient NaN)."""
    arrays = fixture()
    objective, params = fixture_objective(arrays, feature_loss=kind)
    if tiled:
        assert objective.tile_head(TILE) is not None
    batch = fixture_batch(arrays)
    ids = jnp.asarray(arrays["tokens"][:, :-1])

    @jax.jit
    def dew(params):
        return jax.grad(lambda trainable: objective.scalar_loss(
            {**params, "params": trainable}, batch, step_at())[0])(params["params"])

    @as_given
    def pulled(params, dtype="float32"):
        wide = dtype == "float64"
        trainable = widened(params["params"]) if wide else params["params"]
        outputs = student_forward(wide=wide)(trainable, ids)
        teacher = teacher_outputs(arrays, params[TEACHER])
        _, _, cotangents = reference_run(arrays, kind, outputs, teacher, dtype, cotangents=True)
        return student_pullback(wide=wide)(trainable, ids, tuple(jnp.asarray(value) for value in cotangents))

    assert_as_exact(dew, pulled, drawn_parameters(params), f"{kind} student gradient",
                    seeds=DISTILLATION_SEEDS["gradient"],
                    truth_fn=as_given(lambda params: pulled(params, "float64")))
    truth = pulled(params)
    assert jax.tree.structure(dew(params)) == jax.tree.structure(truth)
    assert all(float(np.abs(leaf).max()) > 0 for leaf in jax.tree.leaves(truth))


# --------------------------------------------------------------------------
# Schedules, endpoints and the feature pairs through the objective
# --------------------------------------------------------------------------


def test_a_scheduled_weight_reads_the_step():
    """alpha annealed 0.6 to 0.1 over 100 steps: at step 0 the loss is the
    constant-0.6 loss, at step 100 the constant-0.1 one, and a step in
    between is neither."""
    arrays = fixture()
    batch = fixture_batch(arrays)
    scheduled, params = fixture_objective(arrays, alpha=optax.linear_schedule(0.6, 0.1, 100))
    at_start = float(scheduled.scalar_loss(params, batch, step_at(0))[0])
    at_end = float(scheduled.scalar_loss(params, batch, step_at(100))[0])
    between = float(scheduled.scalar_loss(params, batch, step_at(50))[0])

    first, _ = fixture_objective(arrays, alpha=0.6)
    last, _ = fixture_objective(arrays, alpha=0.1)
    assert at_start == pytest.approx(float(first.scalar_loss(params, batch, step_at(0))[0]), rel=1e-6)
    assert at_end == pytest.approx(float(last.scalar_loss(params, batch, step_at(0))[0]), rel=1e-6)
    assert min(at_start, at_end) < between < max(at_start, at_end)


def test_a_student_that_reads_the_runs_progress_is_passed_it_and_the_teacher_reads_the_runs_end():
    """A distillation passes its student the run's progress as the student's own loss does
    (`DistillationObjective.passes_progress`; review of ledger 2537), so a DEX student trains through its
    anneal, its loss half way through it no longer its loss at the start, where the step refused it; the
    frozen teacher, a finished run, reads the run's end at every step."""
    from dew.nn.dex import DifferentialExtension

    extension = DifferentialExtension(((0, (0, 1)),), anneal_steps=10)
    batch = fixture_batch(fixture())

    def losses(student_model: CausalTransformer, teacher_model: CausalTransformer) -> list[float]:
        objective = DistillationObjective(LMObjective(student_model, SEQ, ema_decay=None),
                                          LMObjective(teacher_model, SEQ, ema_decay=None))
        params = nn.unbox(objective.init(jax.random.key(0)))
        return [float(objective.scalar_loss(params, batch, dataclasses.replace(
            step_at(), committed=jnp.asarray(updates, jnp.int32)))[0]) for updates in (0, 5)]

    student, teacher = models()
    started, halfway = losses(student.with_dex(extension), teacher)
    assert started != halfway
    started, halfway = losses(student, teacher.with_dex(extension))
    assert started == halfway


def test_a_pair_of_equal_widths_needs_no_projection():
    """Teacher and student of the same width: no `distillation` leaves in
    the params, and the feature term still reaches the loss."""
    student_model = CausalTransformer(**{**META["student"], "num_layers": 3})
    student = LMObjective(student_model, SEQ, ema_decay=None)
    teacher = LMObjective(CausalTransformer(**META["student"]), SEQ, ema_decay=None)
    objective = DistillationObjective(student, teacher, features=[(1, 2)], beta=1.0)
    params = nn.unbox(objective.init(jax.random.key(0)))
    assert PROJECTIONS not in params["params"]

    batch = fixture_batch(fixture())
    with_feature, aux = objective.scalar_loss(params, batch, step_at())
    without, _ = DistillationObjective(student, teacher).scalar_loss(params, batch, step_at())
    assert float(aux.metrics["distill/feature"]) > 0
    assert float(with_feature) == pytest.approx(
        float(without) + float(aux.metrics["distill/feature"]), rel=1e-6
    )


def test_a_validation_pass_scores_with_the_teacher_the_trainer_substituted():
    """A validation loss is compiled once per set of modules the objective
    runs: once the trainer swaps the teacher (`substitute`, as remat does),
    the next pass scores with the new one, as an objective built over it
    does, and not with the program compiled for the old one."""
    from dew.training import Evaluation

    arrays = fixture()
    objective, params = fixture_objective(arrays, features=[], beta=0.0)
    tokens = np.asarray(arrays["tokens"])
    # One row per device of the lane's eight.
    batch = {TEXT_KEY: np.resize(tokens, (8, *tokens.shape[1:]))}

    def scored(held):
        return Evaluation.run(held, params, lambda partition: iter([batch]), key=3,
                              loss=True).scores["val/loss"]

    before = scored(objective)
    softened = [program.module.clone(final_logit_softcap=2.0) if not program.trained else program.module
                for program in objective.program_key()]
    objective.substitute(softened)
    built, _ = fixture_objective(arrays, features=[], beta=0.0)
    built.substitute(softened)
    after = scored(objective)

    assert after != before
    assert after == scored(built)


def test_a_distillation_step_fuses_no_head_and_has_none_to_unfuse():
    """The step reads the student's whole logits (`predict`), so a tiled student head is no fused
    head: the program says so and the fit ladder has no rung to unfuse."""
    student, teacher = (LMObjective(model, SEQ, ema_decay=None, head_tile=(4, 16)) for model in models())
    objective = DistillationObjective(student, teacher)
    assert student.program_key()[0].head_fused
    assert not any(program.head_fused for program in objective.program_key())
    assert objective.unfuse_head() is None


def test_a_layer_the_model_does_not_have_is_named_at_init():
    student = LMObjective(CausalTransformer(**META["student"]), SEQ, ema_decay=None)
    teacher = LMObjective(CausalTransformer(**META["teacher"]), SEQ, ema_decay=None)
    with pytest.raises(ValueError):
        nn.unbox(DistillationObjective(student, teacher, features=[(0, 5)]).init(jax.random.key(0)))


def test_beta_without_pairs_and_weights_outside_their_range_are_refused():
    student_model, teacher_model = models()
    student = LMObjective(student_model, SEQ, ema_decay=None)
    teacher = LMObjective(teacher_model, SEQ, ema_decay=None)
    with pytest.raises(ValueError):
        DistillationObjective(student, teacher, beta=0.5)
    with pytest.raises(ValueError):
        DistillationObjective(student, teacher, alpha=1.5)
    with pytest.raises(ValueError):
        DistillationObjective(student, teacher, temperature=0.0)


@pytest.mark.parametrize("student_vocab, teacher_vocab", [(VOCAB, VOCAB + 5), (1, 3)])
def test_a_vocabulary_mismatch_is_refused_with_the_reason(student_vocab, teacher_vocab):
    """A one-id student would broadcast against the teacher's columns into a
    wrong KL instead of failing, so the mismatch is refused by name."""
    student = LMObjective(CausalTransformer(**{**META["student"], "vocab_size": student_vocab}), SEQ,
                          ema_decay=None, head_chunks=1)
    teacher = LMObjective(CausalTransformer(**{**META["teacher"], "vocab_size": teacher_vocab}), SEQ,
                          ema_decay=None, head_chunks=1)
    objective = DistillationObjective(student, teacher)
    params = nn.unbox(objective.init(jax.random.key(0)))
    tokens = jnp.zeros_like(fixture_batch(fixture())[TEXT_KEY])
    with pytest.raises(ValueError):
        objective.scalar_loss(params, {TEXT_KEY: tokens}, step_at())


def test_a_routed_students_balance_and_z_loss_train_beside_the_distilled_loss():
    """A mixture-of-experts student whose loss adds DeepSeek V2's balance loss and ST-MoE's router z-loss
    distills with them (row 9071: refused): the distilled statistics hold the student's own router terms,
    each over its own count, to the bit as the student's own loss computes them, which its reduction adds
    to the token mix as the student's does."""
    from dew.nn.backbones.decoder_block import Mixture

    model = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, mlp_features=32,
                              max_seq_len=SEQ, qk_norm=False,
                              mixture=Mixture(experts=4, top_k=2, norm_topk_prob=False,
                                              score_function="softmax"))
    balance = ExpertBalance(aux_loss_alpha=0.05, seq_aux=False, router_z_loss=0.001)
    routed = LMObjective(model, SEQ, ema_decay=None, balance=balance)
    tokens = jax.random.randint(jax.random.key(1), (2, SEQ + 1), 0, VOCAB)
    step = step_at()

    objective = DistillationObjective(routed, LMObjective(model, SEQ, ema_decay=None), alpha=0.5)
    params = nn.unbox(objective.init(jax.random.key(0)))
    mixed = objective.loss(params, {TEXT_KEY: tokens}, step)[0]
    own = routed.loss(objective.student_variables(params), {TEXT_KEY: tokens}, step)[0]
    assert isinstance(mixed, RoutedStatistics) and isinstance(own, RoutedStatistics)
    assert jax.tree.all(jax.tree.map(jnp.array_equal, (mixed.global_routers, mixed.router_z),
                                     (own.global_routers, own.router_z)))
    assert mixed.global_routers and mixed.router_z


# --------------------------------------------------------------------------
# Through the trainer
# --------------------------------------------------------------------------


def fixed(batch):
    """The one fixed batch, endlessly, as the trainer's dataset contract,
    declared to replay so a resumed run continues it."""
    return Loader(replayed(lambda partition: itertools.repeat(batch)), None, batch=batch[TEXT_KEY].shape[0],
                  records=None)


def make_trainer(arrays, tmp_path=None):
    objective, _ = fixture_objective(arrays)
    return Trainer(objective, optax.adam(3e-3), key=jax.random.key(0), mesh=MeshSpec(),
                   advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD)),
                   checkpoints=None if tmp_path is None else Checkpoints(str(tmp_path / "distill")))


@pytest.mark.mesh
def test_the_teacher_never_moves_and_the_student_learns(tmp_path):
    """Five steps on one batch: the teacher collection is bitwise what init
    gave, the projections and the student moved, the loss on that batch fell,
    and a run killed at step 3 and resumed to 5 lands where the straight run
    lands."""
    arrays = fixture()
    # The fixture's two rows on every one of the eight data-parallel devices.
    batch = {TEXT_KEY: jnp.tile(fixture_batch(arrays)[TEXT_KEY], (4, 1))}
    trainer = make_trainer(arrays)
    initial = trainer.initial_state()
    before = float(trainer.objective.scalar_loss(initial.variables, batch, step_at())[0])

    state = trainer.fit(fixed(batch), steps=5, log_every=1)

    for path, leaf in jax.tree_util.tree_leaves_with_path(state.variables[TEACHER]):
        assert np.array_equal(np.asarray(leaf), np.asarray(dict(
            jax.tree_util.tree_leaves_with_path(initial.variables[TEACHER]))[path])), path
    for name, kernel in state.variables["params"][PROJECTIONS].items():
        assert not np.array_equal(
            np.asarray(kernel), np.asarray(initial.variables["params"][PROJECTIONS][name])
        ), name
    after = float(trainer.objective.scalar_loss(state.variables, batch, step_at())[0])
    assert after < before, (before, after)

    make_trainer(arrays, tmp_path).fit(fixed(batch), steps=3, log_every=1)
    resumed = make_trainer(arrays, tmp_path).fit(fixed(batch), steps=5, log_every=1)
    for straight, again in zip(jax.tree.leaves(state.variables),
                               jax.tree.leaves(resumed.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(straight), np.asarray(again))
    assert Checkpoints(str(tmp_path / "distill")).latest == 5


def test_a_wrapped_student_averages_on_the_runs_progress_as_it_does_alone():
    """A student whose EMA follows the run's progress (`EMASpec.progressed`), its decay falling from 1 to 0
    over it, keeps that clock once distilled: in a run bounded to 16 rows, two updates of 8, the second
    update, at progress 8/16, averages each of its leaves half and half with the update's weights, exactly,
    where an update count would read 1 and take the weights whole (row 4404)."""
    arrays = fixture()
    objective, _ = fixture_objective(arrays)
    objective.student.ema = EMASpec(lambda progress: 1 - progress, progressed=True)
    objective = DistillationObjective(objective.student, objective.teacher, alpha=META["alpha"],
                                      temperature=META["temperature"], beta=META["beta"],
                                      features=[tuple(pair) for pair in META["pairs"]])
    trainer = Trainer(objective, optax.sgd(0.1), key=0)
    start = jax.tree.map(np.asarray, trainer.initial_state().ema["params"])
    rows = Memory({TEXT_KEY: np.tile(arrays["tokens"], (8, 1))})
    # Streamed, so no plan counts its steps ahead and the run reads its progress off its examples clock.
    state = trainer.fit(rows.read("streamed").batch(8), examples=16, log_every=1, checkpoint_final=False)
    assert int(state.updates) == 2
    half = np.float32(0.5)
    for averaged, began, now in zip(jax.tree.leaves(state.ema["params"]), jax.tree.leaves(start),
                                    jax.tree.leaves(state.variables["params"]), strict=True):
        np.testing.assert_array_equal(np.asarray(averaged), half * began + half * np.asarray(now))


def test_a_distillations_work_is_its_models_and_every_product_it_adds():
    """The distilled step's forward work (`model_flops`) is its student's and its frozen teacher's, each as
    that model's own objective counts it, plus every product the distillation's loss traces beyond theirs
    (the feature projections); its training work the student's forward and backward, the projections' three
    passes and the teacher's forward alone, whose collection takes no gradient (row 776: it reported
    none). Each model's own count stands on its own tests (test_model_flops)."""
    arrays = fixture()
    objective, params = fixture_objective(arrays)
    tokens = np.random.default_rng(776).integers(1, VOCAB, arrays["tokens"].shape, dtype=np.int32)
    batch = {TEXT_KEY: jnp.asarray(tokens)}

    def traced(scored, tree):
        return forward_products(lambda value: scored.scalar_loss(value, batch, step_at())[0], tree)

    student, teacher = objective.student.model_flops(None, batch), objective.teacher.model_flops(None, batch)
    added = (traced(objective, params) - traced(objective.student, objective.student_variables(params))
             - traced(objective.teacher, params[TEACHER]))
    assert added > 0 and objective.model_flops(None, batch) == student + teacher + added
    assert objective.training_flops(None, batch) == (objective.student.training_flops(None, batch) + teacher
                                                     + 3 * added)


def test_the_student_tree_is_what_a_plain_student_run_reads():
    """`student_variables` strips the teacher and the projections, and the
    student objective scores that tree as it scores its own."""
    arrays = fixture()
    objective, params = fixture_objective(arrays)
    own = objective.student_variables(params)
    assert TEACHER not in own and PROJECTIONS not in own["params"]
    batch = fixture_batch(arrays)
    _, aux = objective.scalar_loss(params, batch, step_at())
    loss, _ = objective.student.scalar_loss(own, batch, step_at())
    assert float(loss) == pytest.approx(float(aux.metrics["ce"]), rel=1e-6)
    assert objective.ema is None


def test_a_saved_distillation_loads_as_its_student_and_reads_the_students_data(tmp_path):
    """A distillation reads its batches through the student's data steps, so a token budget the
    student's loader takes is one it takes too, and a saved run of it loads (`dew.pipeline`) as the
    student's task, generating what the student's own task over the trained student tree does."""
    from token_support import write_token_corpus

    import dew
    from dew.data import presets
    from dew.data.compile import compile
    from dew.data.sources.tokens import TokenFiles

    arrays = fixture()
    objective, _ = fixture_objective(arrays)
    corpus = write_token_corpus(tmp_path / "corpus", np.arange(4 * SEQ * 8, dtype=np.uint16) % 50)
    windows = TokenFiles(corpus.train).pipe(presets.token_windows, seq_len=SEQ, batch=None)
    loaded = [compile(windows.batch(tokens=2 * SEQ), read="memory", objective=chosen.data())
              for chosen in (objective.student, objective)]
    batches = [next(data.train(DataPartition())) for data in loaded]
    np.testing.assert_array_equal(batches[0][TEXT_KEY], batches[1][TEXT_KEY])
    # The fixture's two rows on every data-parallel device.
    batch = {TEXT_KEY: jnp.tile(fixture_batch(arrays)[TEXT_KEY], (max(1, jax.device_count() // 2), 1))}
    state = Trainer(objective, optax.adam(3e-3), key=0, checkpoints=Checkpoints(str(tmp_path / "run"))).fit(
        fixed(batch), steps=2, log_every=1, checkpoint_every=2)
    task = dew.pipeline(str(tmp_path / "run"))
    own = objective.student.build_task(objective.student_variables(state.variables))
    prompt = np.asarray(batch[TEXT_KEY])[:1, :4]
    np.testing.assert_array_equal(task(prompt, 3, key=0).tokens, own(prompt, 3, key=0).tokens)
    # The load restores the student alone, onto a mesh as on the host, its projections packed as a
    # loaded task holds them: the teacher and the distillation's projections stay unread.
    from flax.core import unfreeze

    from dew.inference import TextGeneration
    from dew.nn.backbones.layer_names import stored_layers
    from dew.nn.projections import inference_projections

    # A loaded task holds its runs stacked as its scan reads them, read by layer through `stored_layers`.
    packed = own.bind(inference_projections(own.model, own.variables))
    student = jax.tree.structure(unfreeze(packed.variables))
    for loaded in (task, TextGeneration.from_run(str(tmp_path / "run"), mesh=MeshSpec())):
        assert isinstance(loaded, TextGeneration)
        assert jax.tree.structure(unfreeze(stored_layers(loaded.model, loaded.variables))) == student


def test_a_distillation_trains_for_a_count_of_its_students_tokens():
    """A run's length in tokens (`fit(tokens=)`) counts the student's, the batches both models
    score: the run stops at the first step that reaches the count, as the student's own run does."""
    arrays = fixture()
    objective, _ = fixture_objective(arrays)
    # The fixture's two rows on every data-parallel device.
    batch = {TEXT_KEY: jnp.tile(fixture_batch(arrays)[TEXT_KEY], (max(1, jax.device_count() // 2), 1))}
    tokens = int(np.sum(objective.student.scored_tokens(batch)))
    distilled = Trainer(objective, optax.sgd(0.0), key=0).fit(fixed(batch), tokens=3 * tokens, log_every=1)
    alone = Trainer(objective.student, optax.sgd(0.0), key=0).fit(fixed(batch), tokens=3 * tokens,
                                                                  log_every=1)
    assert int(distilled.step) == int(alone.step) == 3


def test_selected_distillation_weights_each_sampled_tokens_score_by_its_reverse_kl_reward():
    """On-policy distillation at the tokens the batch holds (`divergence='selected'`, alpha 1): its
    gradient is the score function of each sampled token weighted by its log-ratio
    log pi_s(y) - log pi_t(y), the teacher frozen, as the hand formula over the two models' own
    log-likelihoods gives it, bit for bit, each scored as its loss scores it with no whole logits held
    (`predict`'s `logits`); the reported estimate is that log-ratio's mean. A temperature, and a teacher
    of another vocabulary size, are refused."""
    arrays = fixture()
    objective, params = fixture_objective(arrays, alpha=1.0, temperature=1.0, beta=0.0, features=[],
                                          divergence="selected")
    batch = fixture_batch(arrays)
    student, teacher = objective.student, objective.teacher

    def by_hand(student_params):
        _, _, own = student.predict(objective.student_variables({**params, "params": student_params}), batch,
                                    step_at(), train=False, logits=False)
        _, _, held = teacher.predict(params[TEACHER], batch, step_at(), train=False, logits=False)
        assert own.logits is None and held.logits is None
        ratio = jax.lax.stop_gradient(held.losses - own.losses)
        weights = own.weights.astype(jnp.float32)
        return jnp.sum(ratio * -own.losses * weights) / jnp.sum(weights)

    found = jax.grad(lambda p: objective.scalar_loss({**params, "params": p}, batch, step_at())[0])(
        params["params"])
    expected = jax.grad(by_hand)(params["params"])
    jax.tree.map(np.testing.assert_array_equal, objective.student_variables({"params": found})["params"],
                 objective.student_variables({"params": expected})["params"])
    with pytest.raises(ValueError):
        DistillationObjective(student, teacher, divergence="selected", temperature=2.0)
    # A teacher scoring another vocabulary's ids: the selected term, holding no logits, reads the sizes.
    wider = LMObjective(teacher.model.clone(vocab_size=teacher.model.vocab_size + 1), SEQ, ema_decay=None)
    with pytest.raises(ValueError):
        DistillationObjective(student, wider, divergence="selected")


@pytest.mark.parametrize("tiled", [False, True], ids=["whole", "tiled"])
@pytest.mark.parametrize("scores", [True, False], ids=["scores and states", "states alone"])
def test_a_teacher_position_given_non_finitely_is_counted_and_never_trained_on(scores, tiled):
    """A teacher whose paired layers' states, and its scores too or not, are NaN at one position (row
    0's last) leaves that position out of every distillation term, the soft one and the features': the
    loss and the student's gradient (its projections' included) equal, bit for bit, those the intact
    teacher gives with that position's label padded out, and the excluded weight is reported. With the
    heads tiled its scores are its final states, which the full KL reads a slice at a time (row 10984)."""
    arrays = fixture()
    objective, params = fixture_objective(arrays, alpha=1.0)
    if tiled:
        assert objective.tile_head(TILE) is not None
    batch = fixture_batch(arrays)
    padded = {TEXT_KEY: batch[TEXT_KEY].at[0, SEQ].set(META["pad_id"])}
    original = objective.teacher.predict

    def broken(variables, held, step, **kwargs):
        statistics, aux, prediction = original(variables, held, step, **kwargs)

        def failed(value):
            return value.at[0, SEQ - 1].set(jnp.nan)

        hidden = tuple(failed(state) for state in prediction.hidden)
        if not scores:
            return statistics, aux, dataclasses.replace(prediction, hidden=hidden)
        if prediction.logits is None:
            assert prediction.final is not None
            return statistics, aux, dataclasses.replace(
                prediction, final=failed(prediction.final), losses=failed(prediction.losses), hidden=hidden)
        return statistics, aux, dataclasses.replace(
            prediction, logits=failed(prediction.logits), losses=failed(prediction.losses), hidden=hidden)

    def distilled(batch):
        def total(trained):
            loss, aux = objective.loss({**params, "params": trained}, batch, step_at())
            return loss.total, aux.metrics

        (loss, metrics), gradient = jax.value_and_grad(total, has_aux=True)(params["params"])
        return loss, metrics["distill/teacher_nonfinite"], gradient

    intact = distilled(padded)
    objective.teacher.predict = broken
    failed = distilled(batch)
    assert len(objective.features) == 2
    assert (float(intact[1]), float(failed[1])) == (0.0, 1.0)
    np.testing.assert_array_equal(failed[0], intact[0])
    jax.tree.map(np.testing.assert_array_equal, failed[2], intact[2])


def test_a_teacher_with_another_tokenizer_of_the_same_size_is_refused(tmp_path):
    """Two tokenizers whose vocabularies are the same size but map two strings to each other's ids are
    refused: the term compares one id's probabilities on both sides. The same tokenizer twice is not."""
    import shutil

    student, teacher = (LMObjective(model, SEQ, ema_decay=None) for model in models())
    chat = Path(__file__).resolve().parent / "fixtures" / "tokenizers" / "tiny-chat"
    swapped = tmp_path / "swapped"
    shutil.copytree(chat, swapped)
    spec = json.loads((swapped / "tokenizer.json").read_text())
    vocabulary = spec["model"]["vocab"]
    first, second = sorted(vocabulary, key=vocabulary.get)[100:102]
    vocabulary[first], vocabulary[second] = vocabulary[second], vocabulary[first]
    (swapped / "tokenizer.json").write_text(json.dumps(spec))
    DistillationObjective(student, teacher, tokenizers=(str(chat), str(chat)))
    with pytest.raises(ValueError):
        DistillationObjective(student, teacher, tokenizers=(str(chat), str(swapped)))


def test_a_tiled_heads_full_kl_holds_no_whole_logits_of_either_model():
    """A distillation whose student's head is tiled, by the tile rung or as its student was stated
    (`head_tile`), computes its full KL's gradient holding no `[B, S, vocab]` logits of either model, where
    whole its program holds them (row 9067: both whole logits tensors were materialized whatever the rung
    said; row 10978's confirm review: a student stated tiled beside a whole teacher read both whole)."""
    arrays = fixture()
    objective, params = fixture_objective(arrays)
    batch = fixture_batch(arrays)
    rows, positions = batch[TEXT_KEY].shape[0], batch[TEXT_KEY].shape[1] - 1
    vocab = META["student"]["vocab_size"]

    from dew.nn.programs import equations

    whole = {(rows, positions, vocab), (rows * positions, vocab)}

    def holds_whole(program) -> bool:
        """Whether any value `program` computes, in any of its nested programs, is a whole logits tensor."""
        traced = jax.make_jaxpr(program)(params).jaxpr
        return any(tuple(getattr(var.aval, "shape", ())) in whole
                   for equation in equations(traced) for var in equation.outvars)

    def gradient(objective):
        return lambda params: jax.grad(lambda held: objective.scalar_loss(held, batch, step_at())[0])(params)

    tiled, _ = fixture_objective(arrays)
    assert tiled.tile_head((3, vocab)) is not None
    stated, _ = fixture_objective(arrays, student_type=functools.partial(LMObjective, head_tile=(3, vocab)))
    assert holds_whole(gradient(objective)) and not holds_whole(gradient(tiled))
    assert not holds_whole(gradient(stated))


def _kl_heads(vocab: int, width: int, rows: int, positions: int):
    """A student's and a teacher's head (`[width, vocab]` tables), their final states `[rows, positions,
    width]`, and the full KL of the two at temperature 2 through `head_divergence`, a slice of 3 positions'
    worth of logits at a time."""
    from dew.nn.protocols import OutputTable
    from dew.objectives.lm.chunked import head_divergence

    keys = jax.random.split(jax.random.key(0), 4)
    tables = [jax.random.normal(key, (width, vocab)) for key in keys[:2]]
    states = [jax.random.normal(key, (rows, positions, width)) for key in keys[2:]]

    def divergence(student_table, teacher_table, student_states, teacher_states):
        student, teacher = (OutputTable(table, vocab_major=False) for table in (student_table, teacher_table))
        return head_divergence(student_states, student, teacher_states, teacher,
                               jnp.ones(student_states.shape[:2], bool), 2.0, tile=(3, vocab))[0]

    return tables, states, divergence


def test_a_tiled_full_kl_leaves_out_the_positions_whose_teacher_logits_are_not_finite():
    """The tiled full KL (`chunked.head_divergence`) gives, beside each position's KL, whether the teacher's
    logits there are all finite: a teacher head with a column at -inf, whose cross entropy stays finite,
    leaves every position out, its KL finite, as the whole logits' policy leaves them out and counts them
    (`distill/teacher_nonfinite`); a finite head leaves none out (row 10984: the tiled KL read only the
    teacher's losses, and trained on such positions uncounted)."""
    from dew.nn.protocols import OutputTable
    from dew.objectives.lm.chunked import head_divergence

    vocab, width, rows, positions = 16, 8, 2, 5
    tables, states, _ = _kl_heads(vocab, width, rows, positions)
    student = OutputTable(tables[0], vocab_major=False)
    kept = jnp.ones((rows, positions), bool)
    for bias, held in ((jnp.zeros(vocab), True), (jnp.zeros(vocab).at[3].set(-jnp.inf), False)):
        teacher = OutputTable(tables[1], vocab_major=False, bias=bias)
        divergence, finite = head_divergence(states[0], student, states[1], teacher, kept, 2.0,
                                             tile=(3, vocab))
        assert bool(jnp.all(finite == held)) and bool(jnp.all(jnp.isfinite(divergence))), (held, finite)


def test_a_tiled_full_kl_divides_by_a_wide_temperature_at_its_own_width():
    """Under x64, float32 states and heads over a float64 temperature float32 rounds (1 + 2**-40, to 1): the
    tiled full KL (`chunked.head_divergence`) divides by it at float64, as the whole logits' KL divides
    (`categorical.kl_divergence`), finite, other than at a temperature of 1, and on par with the whole
    logits' KL at that temperature over drawn heads (check 1; row 10978's review: cast to the states'
    float32, a float64 temperature of 1e-50 became 0)."""
    from dew.nn import categorical
    from dew.nn.protocols import OutputTable
    from dew.objectives.lm.chunked import head_divergence

    vocab, width, rows, positions = 16, 8, 2, 5
    wide = 1 + 2.0**-40

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        tables = (np.asarray(jax.random.normal(key, (width, vocab)), np.float32) for key in keys[:2])
        states = (np.asarray(jax.random.normal(key, (rows, positions, width)), np.float32)
                  for key in keys[2:])
        return (*tables, *states)

    def tiled(student_table, teacher_table, student_states, teacher_states, temperature=wide):
        student, teacher = (OutputTable(table, vocab_major=False) for table in (student_table, teacher_table))
        return head_divergence(student_states, student, teacher_states, teacher,
                               jnp.ones((rows, positions), bool), jnp.asarray(temperature, jnp.float64),
                               tile=(3, vocab))[0]

    def whole(student_table, teacher_table, student_states, teacher_states):
        student, teacher = (OutputTable(table, vocab_major=False) for table in (student_table, teacher_table))
        over = jnp.asarray(wide, jnp.float64)
        return categorical.kl_divergence(student.logits(student_states) / over,
                                         teacher.logits(teacher_states) / over)

    with jax.enable_x64(new_val=True):
        inputs = draw(0)
        at_wide, at_one = np.asarray(tiled(*inputs)), np.asarray(tiled(*inputs, temperature=1.0))
        assert at_wide.dtype == np.float64 and np.all(np.isfinite(at_wide)), at_wide
        assert not np.array_equal(at_wide, at_one), (at_wide, at_one)
        assert_as_exact(tiled, dew_path(whole), draw, "the tiled KL over a wide temperature",
                        seeds=DISTILLATION_SEEDS["wide temperature"])


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("axes", [{}, {"sequence": 2}], ids=["rows", "rows-and-positions"])
def test_a_tiled_full_kl_over_tokens_split_across_devices_gathers_no_states(axes):
    """The tiled full KL (`chunked.head_divergence`) over final states whose rows, or rows and positions, are
    split across four devices compiles with no all-gather of either model's states: each device runs the
    slices of its own tokens (row 9067: a slice of the flattened token axis gathered `[B*S, D]` onto every
    device, and a slice of the positions gathered a device's `[B/dp, S, D]` where the positions were split).
    The KL's agreement with the whole logits' is the reference test's, tiled."""
    import math

    from sharded import collectives

    from dew.training import MeshSpec

    vocab, width, rows, positions = META["student"]["vocab_size"], 8, 4, 12
    tables, states, divergence = _kl_heads(vocab, width, rows, positions)
    mesh = MeshSpec(**axes).build(jax.devices()[:4])
    split = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(
        "data", "sequence" if "sequence" in axes else None))

    with jax.set_mesh(mesh):
        compiled = jax.jit(functools.partial(divergence, *tables), in_shardings=(split, split)).lower(
            *states).compile()
    gathered = [shape for kind, shapes in collectives(compiled) if kind == "all-gather" for shape in shapes]
    local = rows * positions * width // 4
    assert not any(math.prod(shape) > local for shape in gathered), gathered


@pytest.mark.mesh(devices=2)
def test_a_full_kl_over_a_vocabulary_split_head_differentiates_gathering_no_states():
    """The full KL of a student whose head is split over the vocabulary on the axis that splits the tokens
    runs, its value and its head's and states' gradients finite, with no all-gather of the states: the
    head is gathered whole inside the token split, which a whole row reads, and its gradient summed back
    onto its shards (row 10978: the tiled KL closed over the head, outside the split's own gather). Its
    values' agreement with the whole logits' is the reference test's."""

    from jax.sharding import NamedSharding, PartitionSpec as P
    from sharded import collectives

    from dew.training import MeshSpec

    vocab, width, rows, positions = 64, 8, 4, 6
    tables, states, divergence = _kl_heads(vocab, width, rows, positions)

    def run(student_table, student_states):
        def total(table, own):
            return jnp.sum(divergence(table, tables[1], own, states[1]))

        return divergence(student_table, tables[1], student_states, states[1]), jax.grad(total, (0, 1))(
            student_table, student_states)

    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
    with jax.set_mesh(mesh):
        placed = (jax.device_put(tables[0], NamedSharding(mesh, P(None, "fsdp"))),
                  jax.device_put(states[0], NamedSharding(mesh, P("fsdp"))))
        compiled = jax.jit(run).lower(*placed).compile()
        values = compiled(*placed)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(values))
    # The heads are gathered whole, `[vocab, width]`; the states never.
    gathered = {shape for kind, shapes in collectives(compiled) if kind == "all-gather" for shape in shapes}
    assert not gathered & {(rows, positions, width), (rows * positions, width)}, gathered


@pytest.mark.mesh(devices=4)
def test_a_full_kl_where_diloco_holds_its_axis_manual_scores_each_groups_own_tokens():
    """The full KL (`chunked.head_divergence`) taken inside a map that holds DiLoCo's replica axis manual,
    as a DiLoCo step runs its groups' losses (`dew.training.diloco`), runs with no all-gather of a group's
    states, each group's tokens split over the axes left (row 10978: the tiled KL's map named every axis
    of the mesh, DiLoCo's manual one too)."""

    from jax.sharding import PartitionSpec as P
    from sharded import collectives

    from dew.mesh import DILOCO_AXIS
    from dew.training import MeshSpec

    vocab, width, rows, positions = 32, 8, 8, 6
    tables, states, divergence = _kl_heads(vocab, width, rows, positions)
    mesh = MeshSpec(diloco=2).build(jax.devices()[:4])
    with jax.set_mesh(mesh):
        compiled = jax.jit(jax.shard_map(functools.partial(divergence, *tables), mesh=mesh,
                                         axis_names={DILOCO_AXIS}, in_specs=P(DILOCO_AXIS),
                                         out_specs=P(DILOCO_AXIS), check_vma=False)).lower(*states).compile()
        grouped = compiled(*states)
    assert grouped.shape == (rows, positions) and bool(jnp.all(jnp.isfinite(grouped)))
    # A group's states, `[rows / 2, positions, width]`, are never gathered; its heads may be.
    gathered = {shape for kind, shapes in collectives(compiled) if kind == "all-gather" for shape in shapes}
    assert not gathered & {(rows // 2, positions, width), (rows // 2 * positions, width)}, gathered


@attending("xla")
def test_a_full_kl_distillation_of_an_adapted_student_plans_on_no_head_tile(monkeypatch):
    """A full-KL distillation whose student adapts in context (`ChunkAdaptation`, which scores through more
    than its head, `predicts_by_head`), fit on devices with room for no step, walks its whole ladder without
    a head tile and compiling no rung twice: its step reads both models' whole logits whatever their heads'
    tile (row 10997: the tile rung tiled both heads and reported a move, a compile of the same program)."""
    from test_chunk_adaptation import LENGTH, VOCAB, decoder
    from test_plan import free

    from dew.objectives.lm.adaptation import ChunkAdaptation
    from dew.training.planning import PlanRefused

    student = LMObjective(decoder(), LENGTH, ema_decay=None, adaptation=ChunkAdaptation(window=1, rate=0.5))
    teacher = LMObjective(decoder(continuum=None), LENGTH, ema_decay=None)
    trainer = Trainer(DistillationObjective(student, teacher), optax.sgd(0.1), key=jax.random.key(0),
                      mesh=MeshSpec().build(jax.devices()[:1]),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
    batch = {TEXT_KEY: jax.random.randint(jax.random.key(1), (2, LENGTH + 1), 1, VOCAB)}
    free(monkeypatch, 1)
    with pytest.raises(PlanRefused) as refused:
        trainer.fit(fixed(batch), steps=1)
    rungs = [json.dumps({"split": probe.split, **probe.rung}, sort_keys=True, default=str)
             for probe in refused.value.probes]
    assert len(rungs) > 1 and all(probe.rung["head_tile"] is None for probe in refused.value.probes), rungs
    assert len(set(rungs)) == len(rungs), rungs


def test_a_selected_distillation_beside_a_model_scoring_through_more_than_its_head_tiles_its_own():
    """A distillation that reads the sampled ids' likelihoods alone (`selected`), its teacher scoring
    through more than its head (`predicts_by_head`), tiles the student's head on the tile rung: each model's
    own loss scores its head as it trains, the divergence reading no logits (the decline of row 10997 is the
    full KL's)."""

    class Adapted(LMObjective):
        """An LM objective whose prediction, as an adapted model's, states no final states or head."""

        @property
        def predicts_by_head(self) -> bool:
            return False

    arrays = fixture()
    objective, params = fixture_objective(arrays, teacher_type=Adapted, divergence="selected",
                                          temperature=1.0)
    tile = (3, META["student"]["vocab_size"])
    assert objective.tile_head(tile) is not None and head_tile_of(objective.student) == tile
    loss, _ = objective.scalar_loss(params, fixture_batch(arrays), step_at())
    assert np.isfinite(float(loss))
