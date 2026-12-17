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

import functools
import itertools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from flax.traverse_util import flatten_dict as flax_flatten
from flax.traverse_util import unflatten_dict
from reference_error import as_given, assert_as_exact, widened

from dew.batch import TEXT_KEY
from dew.data.dataset import Loader, replayed
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives import DistillationObjective
from dew.objectives.base import Step
from dew.objectives.distillation import PROJECTIONS, TEACHER
from dew.objectives.lm import LMObjective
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
"""A tiled head whose full KL takes 3 of a row's positions a slice (`chunked.head_distillation`), which do not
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


def test_a_looped_student_distills_from_a_teacher_of_no_loop_at_its_microbatchs_drawn_count():
    """A looped student whose microbatch draws its pass count (`LOOP_PASSES`, as a run drawing them per
    microbatch hands it) distilled from a teacher of no loop: the teacher runs its own model, never handed
    the student's count, and the distillation's loss is finite (row 17327: the teacher was handed the
    student's batch whole and refused the count)."""
    from dew.batch import LOOP_PASSES
    from dew.nn.backbones.decoder_stack import Loop

    shape = {"vocab_size": 64, "emb_features": 32, "num_layers": 2, "num_heads": 2, "mlp_features": 64,
             "max_seq_len": 8}
    student = LMObjective(CausalTransformer(**shape, loop=Loop(3, step_norm=False)), 8, ema_decay=None)
    teacher = LMObjective(CausalTransformer(**shape), 8, ema_decay=None)
    objective = DistillationObjective(student, teacher)
    params = nn.unbox(objective.init(jax.random.key(0)))
    tokens = jax.random.randint(jax.random.key(1), (2, 9), 0, 64, jnp.int32)
    stats = objective.loss(params, {TEXT_KEY: tokens, LOOP_PASSES: jnp.int32(2)}, step_at())[0]
    assert np.isfinite(float(objective.reduce_loss(stats)[0]))


def test_a_run_drawing_its_students_pass_count_leaves_a_teacher_of_another_loop_its_own_passes():
    """A trainer of a distillation whose student loops 3 passes and whose frozen teacher loops 5, drawing the
    student's count per microbatch up to 3 (`SampledPasses`): its admission checks the student's loop alone,
    and its objective at each count, which a batch's work is priced at (`PhasePasses.counted`), runs the
    student that many passes and the teacher its own 5 (`ProgramModule.counted`, row 17327: the
    teacher's 5 refused the cap of 3, and at equal depths the teacher was priced at the student's count)."""
    import optax

    from dew.nn.backbones.decoder_stack import Loop
    from dew.training import Trainer
    from dew.training.phase_passes import SampledPasses

    def looped(steps: int) -> CausalTransformer:
        return CausalTransformer(vocab_size=64, emb_features=32, num_layers=3, num_heads=2, mlp_features=48,
                                 max_seq_len=16, loop=Loop(steps, layers=(1, 2)))

    objective = DistillationObjective(LMObjective(looped(3), 16, ema_decay=None),
                                      LMObjective(looped(5), 16, ema_decay=None))
    trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(0), advanced=TrainerAdvanced(
        sampled_passes=SampledPasses(mean=2.0, dispersion=0.5, cap=3)))
    counted = trainer.phase_passes.counted()
    assert counted is not None
    passes = [[entry.module.loop.steps for entry in priced.program_key()] for priced in counted]
    assert passes == [[count, 5] for count in (1, 2, 3)], passes


def test_a_looped_teacher_distills_at_its_own_depth_whatever_count_its_student_draws():
    """A looped student whose microbatch draws 1 pass of its 3 (`LOOP_PASSES`, as a run drawing them per
    microbatch hands it), distilled from a teacher that loops 3 passes of its own: its KL and the teacher's
    loss are those of a student built to run 1 pass beside the same teacher run whole, the teacher's targets
    its full depth's (row 17353: a teacher that loops was handed the student's count)."""
    from dew.batch import LOOP_PASSES
    from dew.nn.backbones.decoder_stack import Loop

    def looped(steps: int) -> CausalTransformer:
        return CausalTransformer(vocab_size=64, emb_features=32, num_layers=3, num_heads=2, mlp_features=48,
                                 max_seq_len=16, loop=Loop(steps, layers=(1, 2)))

    teacher = LMObjective(looped(3), 8, ema_decay=None)
    drawn = DistillationObjective(LMObjective(looped(3), 8, ema_decay=None), teacher)
    built = DistillationObjective(LMObjective(looped(1), 8, ema_decay=None), teacher)
    params = nn.unbox(drawn.init(jax.random.key(0)))
    tokens = jax.random.randint(jax.random.key(1), (2, 9), 1, 64, jnp.int32)
    metrics = [objective.loss(params, batch, step_at())[1].metrics for objective, batch in (
        (drawn, {TEXT_KEY: tokens, LOOP_PASSES: jnp.int32(1)}), (built, {TEXT_KEY: tokens}))]
    for name in ("distill/kl", "distill/teacher_loss"):
        held, expected = (metric[name] for metric in metrics)
        np.testing.assert_allclose(float(held.total / held.mass), float(expected.total / expected.mass),
                                   rtol=1e-6, err_msg=name)


def test_a_resume_of_a_run_that_ran_its_teacher_at_the_students_count_is_another_computation():
    """A run drawing its student's passes beside a looped teacher records the teacher's own passes, so a
    checkpoint written before row 17327, whose run ran the teacher at the student's count and recorded
    nothing of it, differs from it as another computation, which an exact resume refuses; the run's own
    record does not (row 17351: the two read as one)."""
    import optax

    from dew.nn.backbones.decoder_stack import Loop
    from dew.training import Trainer
    from dew.training.phase_passes import SampledPasses
    from dew.training.startup import training_differs

    def looped(steps: int) -> CausalTransformer:
        return CausalTransformer(vocab_size=64, emb_features=32, num_layers=3, num_heads=2, mlp_features=48,
                                 max_seq_len=16, loop=Loop(steps, layers=(1, 2)))

    objective = DistillationObjective(LMObjective(looped(3), 16, ema_decay=None),
                                      LMObjective(looped(3), 16, ema_decay=None))
    trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(0), advanced=TrainerAdvanced(
        sampled_passes=SampledPasses(mean=2.0, dispersion=0.5, cap=3)))
    record = trainer.phase_passes.training_record(objective)
    earlier = {name: value for name, value in record.items() if name != "own_passes"}
    assert training_differs(earlier, record) and not training_differs(record, record)


def head_products(jaxpr, vocab: int) -> int:
    """The products of `jaxpr`, at any depth, that make a row of logits over the `vocab` (a head's)."""
    count = 0
    for equation in jaxpr.eqns:
        if equation.primitive.name == "dot_general" and equation.outvars[0].aval.shape[-1:] == (vocab,):
            count += 1
        for param in equation.params.values():
            for held in param if isinstance(param, (tuple, list)) else (param,):
                inner = getattr(held, "jaxpr", held)
                if hasattr(inner, "eqns"):
                    count += head_products(inner, vocab)
    return count


def test_a_tiled_distillation_reads_each_head_once_and_scores_as_its_whole_logits():
    """A tiled distillation scores the student's loss (its z-loss among it), the teacher's and the full KL in
    one pass over the two heads, each head's product traced once (row 17327: four, the student's loss, the
    teacher's and the KL's two), and its loss, terms and student gradient are the whole logits' (within
    float32's rounding of their order of sums): over a prompt every row starts with, whose slice of
    positions weighs nothing and is skipped, and positions where the teacher's states are not finite (a
    token it embeds as NaN), which every term leaves out."""
    arrays = fixture()
    tokens = np.array(arrays["tokens"])
    # A prompt of 3 targets weighed at nothing in every row: the first slice of positions (`TILE`'s 3).
    tokens[:, 1:4] = META["pad_id"]
    batch = {TEXT_KEY: jnp.asarray(tokens)}
    objective, params = fixture_objective(arrays, student_type=functools.partial(LMObjective, z_loss=1e-2))
    flat = dict(flax_flatten(params[TEACHER]))
    embedded = next(path for path, leaf in flat.items()
                    if leaf.shape == (VOCAB, META["teacher"]["emb_features"]) and "embed" in "/".join(path))
    flat[embedded] = flat[embedded].at[int(tokens[1, 5])].set(jnp.nan)
    params = {**params, TEACHER: unflatten_dict(flat)}
    named = ("ce", "z_loss", "distill/kl", "distill/soft_loss", "distill/teacher_loss",
             "distill/teacher_nonfinite", "distill/feature")

    def scored(params):
        loss, aux = objective.scalar_loss(params, batch, step_at())
        return loss, {name: aux.metrics[name] for name in named}

    def read():
        loss, metrics = jax.jit(scored)(params)
        gradient = jax.jit(jax.grad(lambda trainable: objective.scalar_loss(
            {**params, "params": trainable}, batch, step_at())[0]))(params["params"])
        return loss, metrics, gradient

    whole = read()
    assert objective.tile_head(TILE) is not None
    tiled = read()
    assert head_products(jax.make_jaxpr(lambda params: scored(params)[0])(params).jaxpr, VOCAB) == 2
    assert float(whole[1]["distill/teacher_nonfinite"]) > 0
    np.testing.assert_allclose(float(tiled[0]), float(whole[0]), rtol=2e-6)
    for name in named:
        held, expected = (float(np.asarray(getattr(value, "total", value))) for value in
                          (tiled[1][name], whole[1][name]))
        np.testing.assert_allclose(held, expected, rtol=2e-6, atol=1e-7, err_msg=name)
    for held, expected in zip(jax.tree.leaves(tiled[2]), jax.tree.leaves(whole[2]), strict=True):
        assert np.all(np.isfinite(held))
        np.testing.assert_allclose(held, expected, rtol=2e-5, atol=1e-7)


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
