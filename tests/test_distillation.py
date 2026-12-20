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
from flax.traverse_util import flatten_dict, unflatten_dict
from reference_error import as_given, assert_as_exact, equations, widened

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
    terms, and, where `cotangents`, its cotangents on those outputs (None otherwise). A position where the
    teacher reads no finite value is taught nothing (`distillation_loss`' `taught`), its outputs there
    zeros."""
    import torch

    from tools.distillation_reference import distillation_loss

    targets = arrays["tokens"][:, 1:]
    logits, features = (torch.tensor(np.asarray(value), requires_grad=cotangents) for value in outputs)
    finite = taught_positions(teacher)
    teacher_logits = torch.tensor(np.where(finite[..., None], teacher[0], 0))
    teacher_features = torch.tensor(np.where(finite[None, ..., None], teacher[1], 0))
    scored = targets != META["pad_id"]
    loss, terms = distillation_loss(
        logits, teacher_logits, torch.tensor(targets, dtype=torch.int64),
        torch.tensor(scored.astype(np.float32)), features, teacher_features,
        META["alpha"], META["temperature"], META["beta"], kind, dtype=getattr(torch, dtype),
        taught=torch.tensor((scored & finite).astype(np.float32)))
    reported = {name: value.item() for name, value in terms.items()}
    if not cotangents:
        return loss.item(), reported, None
    d_logits, d_features = torch.autograd.grad(loss, (logits, features))
    return loss.item(), reported, (d_logits.numpy(), d_features.numpy())


def taught_positions(teacher) -> np.ndarray:
    """The positions the teacher's outputs (`teacher_outputs`) are finite at, its logits and every paired
    layer's states."""
    return np.all(np.isfinite(teacher[0]), axis=-1) & np.all(np.isfinite(teacher[1]), axis=(0, -1))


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
    dew = jax.jit(lambda params: student_gradient(objective, params, batch))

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


def looped(steps: int) -> CausalTransformer:
    """A decoder looping its last two of three layers `steps` passes."""
    from dew.nn.backbones.decoder_stack import Loop

    return CausalTransformer(vocab_size=64, emb_features=32, num_layers=3, num_heads=2, mlp_features=48,
                             max_seq_len=16, loop=Loop(steps, layers=(1, 2)))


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

    from dew.training import Trainer
    from dew.training.phase_passes import SampledPasses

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
    microbatch hands it), distilled from a teacher that loops 3 passes of its own: the teacher's loss is the
    one beside a student built to run 1 pass, its teacher run whole, so its targets are its full depth's
    (row 17353: a teacher that loops was handed the student's count)."""
    from dew.batch import LOOP_PASSES

    teacher = LMObjective(looped(3), 8, ema_decay=None)
    drawn = DistillationObjective(LMObjective(looped(3), 8, ema_decay=None), teacher)
    built = DistillationObjective(LMObjective(looped(1), 8, ema_decay=None), teacher)
    params = nn.unbox(drawn.init(jax.random.key(0)))
    tokens = jax.random.randint(jax.random.key(1), (2, 9), 1, 64, jnp.int32)
    metrics = [objective.loss(params, batch, step_at())[1].metrics for objective, batch in (
        (drawn, {TEXT_KEY: tokens, LOOP_PASSES: jnp.int32(1)}), (built, {TEXT_KEY: tokens}))]
    held, expected = (float(np.asarray(metric["distill/teacher_loss"])) for metric in metrics)
    # The one teacher's forward in both, the same products in the same order: equal.
    assert held == expected


@pytest.mark.parametrize("own", [None, [0]], ids=["unnamed", "others"])
def test_a_run_resumes_a_checkpoint_whose_teacher_ran_its_own_passes_and_no_other(tmp_path, monkeypatch, own):
    """A run drawing its 3-pass student's count beside a frozen teacher looping 5, resumed from a checkpoint
    whose record names the modules that ran their own passes otherwise than this run derives (`own_passes`):
    one that names none, as a run written after row 17327 and before its record named them did, resumes,
    its teacher run its own passes as this one's is (row 17392: refused as another computation); one that
    names other modules ran another computation, which a resume refuses (row 17351)."""
    from dew.training.phase_passes import PhasePasses, SampledPasses

    written = PhasePasses.training_record

    def writing(self, objective, **trained):
        record = {name: value for name, value in written(self, objective, **trained).items()
                  if name != "own_passes"}
        return record if own is None else {**record, "own_passes": own}

    objective = DistillationObjective(LMObjective(looped(3), 16, ema_decay=None),
                                      LMObjective(looped(5), 16, ema_decay=None))
    tokens = {TEXT_KEY: jax.random.randint(jax.random.key(1), (jax.device_count(), 9), 1, 64, jnp.int32)}
    optimizer = optax.sgd(0.1)

    def trainer() -> Trainer:
        return Trainer(objective, optimizer, key=jax.random.key(0), checkpoints=Checkpoints(str(tmp_path)),
                       advanced=TrainerAdvanced(sampled_passes=SampledPasses(2.0, 0.5, 3)))

    with monkeypatch.context() as patched:
        patched.setattr(PhasePasses, "training_record", writing)
        trainer().fit(fixed(tokens), steps=1, checkpoint_every=1, log_every=100)
    if own is None:
        assert int(trainer().fit(fixed(tokens), steps=2, resume="require", log_every=100).step) == 2
        return
    with pytest.raises(ValueError):
        trainer().fit(fixed(tokens), steps=2, resume="require", log_every=100)


@pytest.mark.parametrize("recorded", [True, False], ids=["no weighting", "no training"])
@pytest.mark.parametrize("distilled", [False, True], ids=["its own", "a distillation's student's"])
def test_a_checkpoint_recording_no_weighting_of_its_targets_resumes_unweighed_and_refuses_a_weighing(
        tmp_path, monkeypatch, distilled, recorded):
    """A checkpoint whose training record states no weighting of its targets (`token_weights`), as one a Dew
    wrote before records stated it, of a language model's loss or of a distillation's student's, or that
    holds no training record at all, as one a Dew wrote before it recorded any, resumes a run that weighs
    none and refuses one weighing its targets by their probability (`ProbabilityWeights`) as another
    computation (row 17658's reviews: a record stating none was compared on no key both held, and a record
    held by none on no key at all, and a run weighing its targets resumed it)."""
    import dew.checkpoints
    from dew.checkpoints._step_records import step_record
    from dew.objectives.base import Objective
    from dew.objectives.lm import ProbabilityWeights

    def objective(weighing: ProbabilityWeights | None) -> Objective:
        student = LMObjective(looped(3), 16, ema_decay=None, token_weights=weighing)
        if not distilled:
            return student
        return DistillationObjective(student, LMObjective(looped(3), 16, ema_decay=None))

    def trainer(weighing: ProbabilityWeights | None = None) -> Trainer:
        return Trainer(objective(weighing), optax.sgd(0.1), key=jax.random.key(0),
                       checkpoints=Checkpoints(str(tmp_path)))

    def earlier(self) -> dict:
        written = Objective.training_record(self)
        return {name: value for name, value in written.items() if name != "token_weights"}

    def unrecorded(*fields) -> dict:
        return {name: value for name, value in step_record(*fields).items() if name != "training"}

    tokens = {TEXT_KEY: jax.random.randint(jax.random.key(1), (jax.device_count(), 9), 1, 64, jnp.int32)}
    with monkeypatch.context() as patched:
        if recorded:
            patched.setattr(LMObjective, "training_record", earlier)
        else:
            patched.setattr(dew.checkpoints, "step_record", unrecorded)
        trainer().fit(fixed(tokens), steps=1, checkpoint_every=1, log_every=100)
    assert (Checkpoints(str(tmp_path)).training(1) is None) is not recorded
    with pytest.raises(ValueError):
        trainer(ProbabilityWeights()).fit(fixed(tokens), steps=2, resume="require", log_every=100)
    assert int(trainer().fit(fixed(tokens), steps=2, resume="require", log_every=100).step) == 2


def head_product(equation) -> bool:
    """Whether `equation` is a head's product, its states against a tile of a head's table
    (`chunked._tile_logits`): `[tokens, features] @ [columns, features].T`, contracted on both operands' last
    axis."""
    shapes = [variable.aval.shape for variable in equation.invars]
    return (equation.primitive.name == "dot_general" and [len(shape) for shape in shapes] == [2, 2]
            and equation.params["dimension_numbers"] == (((1,), (1,)), ((), ())))


def head_products(graph) -> int:
    """The head products a call of `graph` runs (`head_product`), through the shared walk of its equations
    (`reference_error.equations`), a `cond`'s branches each counted apart and the most of them taken, as one
    of them runs."""
    def cond(equation) -> bool:
        return equation.primitive.name == "cond"

    return sum(max(head_products(branch) for branch in equation.params["branches"]) if cond(equation)
               else head_product(equation) for equation in equations(graph, prune=cond))


def test_a_tiled_distillation_teaches_nothing_where_its_teacher_reads_no_finite_value():
    """A tiled distillation over a prompt every row starts with, whose slice of positions weighs nothing and
    is skipped, and a teacher that embeds one row's token as NaN, so its outputs from that token on are not
    finite: its soft loss and the student's gradient are on par with the reference's own float32 run that
    teaches nothing at those positions, each mean still over every scored position (check 1, the truth the
    reference in float64), and it counts those positions as the teacher's non-finite ones (row 17438: a soft
    loss summed over every scored position, none of the teacher's left out, held too)."""
    arrays = fixture()
    tokens = np.array(arrays["tokens"])
    # A prompt of 3 targets weighed at nothing in every row: the first slice of positions (`TILE`'s 3).
    tokens[:, 1:4] = META["pad_id"]
    arrays = {**arrays, "tokens": tokens}
    batch, ids = {TEXT_KEY: jnp.asarray(tokens)}, jnp.asarray(tokens[:, :-1])
    objective, params = fixture_objective(arrays, feature_loss="cosine")
    flat = dict(flatten_dict(params[TEACHER]))
    embedded = next(path for path, leaf in flat.items()
                    if np.shape(leaf) == (VOCAB, META["teacher"]["emb_features"])
                    and "embed" in "/".join(path))
    flat[embedded] = jnp.asarray(flat[embedded]).at[int(tokens[1, 5])].set(jnp.nan)
    params = {**params, TEACHER: unflatten_dict(flat)}
    assert objective.tile_head(TILE) is not None

    @jax.jit
    def dew(params):
        def loss(trainable):
            total, aux = objective.scalar_loss({**params, "params": trainable}, batch, step_at())
            return total, aux.metrics
        gradient, metrics = jax.grad(loss, has_aux=True)(params["params"])
        return {"soft_loss": metrics["distill/soft_loss"], "nonfinite": metrics["distill/teacher_nonfinite"],
                "gradient": gradient}

    @as_given
    def reference(params, dtype="float32"):
        wide = dtype == "float64"
        trainable = widened(params["params"]) if wide else params["params"]
        teacher = teacher_outputs(arrays, params[TEACHER])
        outputs = student_forward(wide=wide)(trainable, ids)
        _, terms, cotangents = reference_run(arrays, "cosine", outputs, teacher, dtype, cotangents=True)
        untaught = (tokens[:, 1:] != META["pad_id"]) & ~taught_positions(teacher)
        return {"soft_loss": np.float64(terms["soft_loss"]), "nonfinite": np.float64(np.sum(untaught)),
                "gradient": student_pullback(wide=wide)(trainable, ids,
                                                        tuple(jnp.asarray(value) for value in cotangents))}

    assert_as_exact(dew, reference, drawn_parameters(params), "masked teacher terms and gradient",
                    seeds=DISTILLATION_SEEDS["gradient"],
                    truth_fn=as_given(lambda params: reference(params, "float64")))
    # The student's loss (its z-loss among it), the teacher's and the KL read off one pass over the two
    # heads, each head's product traced once (row 17327: each traced its own; row 17473: the check went with
    # its walker), over the same prompt and teacher.
    pooled, _ = fixture_objective(arrays, student_type=functools.partial(LMObjective, z_loss=1e-2),
                                  feature_loss="cosine")
    assert pooled.tile_head(TILE) is not None

    def forward(params):
        total, aux = pooled.scalar_loss(params, batch, step_at())
        return total, aux.metrics["distill/teacher_loss"]

    assert head_products(jax.make_jaxpr(forward)(params)) == 2


def collected_dtypes(jaxpr, collective: str, size: int) -> set:
    """The dtypes `jaxpr` moves by `collective` at any depth (`all_gather`, or its transpose
    `reduce_scatter`), of a head's table as each device holds its share of it, two dimensions of `size`
    elements: the gather's operand, the scatter's result."""
    held = [(equation.invars if collective == "all_gather" else equation.outvars)[0].aval
            for equation in equations(jaxpr) if equation.primitive.name == collective]
    return {aval.dtype for aval in held if aval.ndim == 2 and aval.size == size}


def tiled_distillation(tied: bool, dtype=jnp.bfloat16) -> DistillationObjective:
    """A distillation whose models compute in `dtype`, its student's head tiled (tied to its embeddings
    where `tied`): what the mesh witnesses below score, and in float64 their truth."""
    def model(width):
        return CausalTransformer(vocab_size=64, emb_features=width, num_layers=2, num_heads=2,
                                 mlp_features=2 * width, max_seq_len=16, tie_embeddings=tied, dtype=dtype)

    objective = DistillationObjective(LMObjective(model(32), 8, ema_decay=None),
                                      LMObjective(model(48), 8, ema_decay=None))
    assert objective.tile_head((4, 64)) is not None
    return objective


def mesh_distillation(tied: bool):
    """A bf16 tiled distillation (`tiled_distillation`) over fp32 parameters and a batch of four rows."""
    objective = tiled_distillation(tied)
    params = nn.unbox(objective.init(jax.random.key(0)))
    tokens = jax.random.randint(jax.random.key(1), (4, 9), 1, 64, jnp.int32)
    return objective, params, {TEXT_KEY: tokens}


def student_gradient(objective, params, batch):
    """The gradient of `objective`'s loss over `batch` with respect to its trainable parameters."""
    return jax.grad(lambda trainable: objective.scalar_loss(
        {**params, "params": trainable}, batch, step_at())[0])(params["params"])


@pytest.mark.mesh(devices=2)
def test_a_tiled_distillation_scores_on_a_mesh_whose_every_axis_is_explicit():
    """A tiled distillation at its scalar temperature, its rows split over two devices of a mesh whose every
    axis is Explicit (`jax.make_mesh`'s data axis alone, which the head's map makes manual whole, where a
    `MeshSpec`'s size-one axes stay Auto), its parameters replicated: its loss and gradient finite (row
    17396: the temperature spread over the tokens entered the head's map replicated where its spec split it,
    which a map whose every axis is Explicit refuses)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    objective, params, batch = mesh_distillation(tied=False)
    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
        params = jax.device_put(params, NamedSharding(mesh, P()))
        batch = jax.device_put(batch, NamedSharding(mesh, P("data")))
        loss, gradient = jax.jit(jax.value_and_grad(lambda trainable: objective.scalar_loss(
            {**params, "params": trainable}, batch, step_at())[0]))(params["params"])
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves((loss, gradient)))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
@pytest.mark.parametrize("precision", ["default", "highest"])
def test_a_tiled_distillation_gathers_its_students_table_as_its_products_read_it(tied, precision):
    """A bf16 tiled distillation over fp32 parameters, its student's head its embeddings or a table of its
    own, split over two devices: at the default precision, a bf16 product's own, its head gathers the
    table's shards as its products read them, in bf16, and its gradient's transpose of that gather sums the
    ranks' cotangents at the fp32 parameter's width, none rounded to bf16 before they meet; at the highest,
    whose product reads fp32, it gathers fp32. The narrow gather moves the bits the product reads
    (`narrowly`), so its gradient is the unsplit step's either way, on par from float64 (check 1,
    `layouts_agree`) (row 17397: the distillation gathered the fp32 parameter whole; its review: the narrow
    read gathered, each rank's cotangent rounded first; row 17558: an untied fp32 table read no narrow copy,
    and gathered fp32)."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from placement_parity import layouts_agree, x64

    objective, params, batch = mesh_distillation(tied=tied)
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])

    def placed(params, batch):
        def leaf_placed(leaf):
            spec = [None] * leaf.ndim
            if 64 in leaf.shape:
                spec[leaf.shape.index(64)] = "fsdp"
            return jax.device_put(leaf, NamedSharding(mesh, P(*spec)))
        return jax.tree.map(leaf_placed, params), jax.device_put(batch, NamedSharding(mesh, P("fsdp")))

    gradient = functools.partial(student_gradient, objective)
    with jax.default_matmul_precision(precision), jax.set_mesh(mesh):
        traced = jax.make_jaxpr(gradient)(*placed(params, batch))
    # The student's 64 x 32 table, half of it on each device, and the frozen teacher's 64 x 48, gathered as
    # its own product reads it too and taking no gradient. Each model's input embedding takes its few rows
    # off its fp32 table gathered whole (`blocks._table_rows`, whose rows weigh less than a shard of it), so
    # an fp32 gather of that size is the lookup's.
    fp32, narrow = jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16 if precision == "default" else jnp.float32)
    for size in (64 * 32 // 2, 64 * 48 // 2):
        gathered = collected_dtypes(traced.jaxpr, "all_gather", size)
        assert narrow in gathered and gathered <= {narrow, fp32}, (size, gathered)
    scattered = collected_dtypes(traced.jaxpr, "reduce_scatter", 64 * 32 // 2)
    assert scattered == {fp32}, scattered

    # The split step against the unsplit one, the truth the unsplit step of the models computing in float64.
    @functools.cache
    def stepping(wide: bool):
        return jax.jit(functools.partial(student_gradient, tiled_distillation(tied, jnp.float64) if wide
                                         else objective))

    def run(layout: str, params, batch):
        step = stepping(wide=x64())
        with jax.default_matmul_precision(precision):
            if layout == "whole":
                return step(params, batch)
            with jax.set_mesh(mesh):
                return step(*placed(params, batch))

    drawn = drawn_parameters(params)
    layouts_agree(run, lambda seed: (*drawn(seed), batch),
                  f"a tiled distillation's gradient split over two devices, {'tied' if tied else 'untied'}, "
                  f"{precision} precision", "split", "whole")


def test_a_distillation_over_held_trees_draws_both_models_axes():
    """A distillation whose student and teacher hold their trees (pretrained weights, unboxed) reads its
    parameters' axes off a draw of both models anew (`Objective.parameter_axes`, an empty tree): every
    matrix of each names its axes, as a run's placement and Muon's banks read them (row 17556: the draw took
    each model's held, unboxed tree, and an expert bank's rank-3 kernel lost its axes); a tree naming the
    student's alone draws the teacher from its held one, as before."""
    objective, params = fixture_objective(fixture())
    # A tree naming the student's alone keeps the teacher's held one.
    student = {name: tree for name, tree in params.items() if name != TEACHER}
    drawn = nn.unbox(objective.init(jax.random.key(1), student))
    for got, held in zip(jax.tree.leaves(drawn[TEACHER]), jax.tree.leaves(params[TEACHER]), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(held))
    axes = objective.parameter_axes
    matrices = {path for path, leaf in flatten_dict(params).items()
                if np.ndim(leaf) >= 2 and PROJECTIONS not in path}
    assert any(path[0] == TEACHER for path in matrices), sorted(matrices)
    assert matrices <= axes.keys(), sorted(matrices - axes.keys())


def test_a_distillations_record_holds_its_students_and_teachers_settings():
    """A distillation's training record holds its student's and its teacher's own (`training_record`):
    a resume of one whose student's loss scores another role differs (row 17556: the record held neither,
    and a run resumed past a changed `loss_role`)."""
    from dew.data.chat import Role
    from dew.training.startup import training_differs

    def distilled(role):
        student_model, teacher_model = models()
        return DistillationObjective(LMObjective(student_model, SEQ, ema_decay=None, loss_role=role),
                                     LMObjective(teacher_model, SEQ, ema_decay=None))

    record = distilled(Role.ASSISTANT).training_record()
    assert record["student"]["loss_role"] == int(Role.ASSISTANT) and "teacher" in record, record
    assert training_differs(record, distilled(Role.USER).training_record()), record
    assert not training_differs(record, distilled(Role.ASSISTANT).training_record())


def test_a_distillations_frozen_teacher_computes_in_no_low_precision_recipe():
    """Under a run's low-precision recipe (FP8's blockwise projections), a distillation's student's
    projections take the recipe and its frozen teacher's none, its targets at its own precision: the
    distillation's step takes the recipe's products the student's own step takes, no more (row 17561: the
    teacher's projections were quantized too, and the KL's targets moved). A resume of a step whose record
    names no teacher's recipe, a Dew's before it named one, computes the teacher in the recipe its numerics
    state, as that step's did, and records it so, which the saved record reads as (`resumed`, row 17612: such
    a run, resumed as it was configured, was refused as another computation); one naming none, in none."""
    from dew.nn.kernels import generation
    from dew.nn.numerics import FP8

    def model():
        return CausalTransformer(vocab_size=256, emb_features=128, num_layers=1, num_heads=2,
                                 mlp_features=256, max_seq_len=16, dtype=jnp.bfloat16)

    objective = DistillationObjective(LMObjective(model(), 8, ema_decay=None),
                                      LMObjective(model(), 8, ema_decay=None))
    params = jax.eval_shape(lambda: nn.unbox(objective.init(jax.random.key(0))))
    batch = {TEXT_KEY: jnp.ones((2, 9), jnp.int32)}

    def taken(loss, variables):
        with (generation.run_precision(FP8), generation.chosen(qkv="apart", gate_up="apart"),
              generation.routes() as found):
            jax.eval_shape(lambda variables: loss(variables, batch, step_at()), variables)
        return [route for route in found if route.choice == "blockwise_fp8" and route.kernel != "unquantized"]

    own = taken(objective.student.loss, objective.student_variables(params))
    assert own and len(taken(objective.loss, params)) == len(own), own
    from dew.nn.numerics import Numerics
    from dew.training.phase_passes import numerics_record
    from dew.training.startup import training_differs

    now = objective.training_record()
    legacy = {name: value for name, value in now.items() if name != "teacher_recipe"}
    assert now["teacher_recipe"] is None
    # Each saved record, the numerics it was saved under, and whether its teacher computed in their recipe.
    for written, policy, in_recipe in ((legacy, FP8, True), (legacy, Numerics("bf16-mixed"), False),
                                       (now, FP8, False)):
        with generation.run_precision(policy):
            saved = {**written, **numerics_record()}
            resumed = objective.resumed(saved)
            assert training_differs(saved, resumed.training_record()) == [], policy
        assert len(taken(resumed.loss, params)) == (2 if in_recipe else 1) * len(own), policy
    # The objective a resume continues by is its own copy: the one it was taken of computes as it did.
    assert len(taken(objective.loss, params)) == len(own)


@pytest.mark.parametrize("named", [False, True], ids=["before its record named it", "since"])
def test_a_distillation_resumed_under_its_recipe_computes_its_teacher_as_its_step_did(tmp_path, monkeypatch,
                                                                                      named):
    """A distillation trained under a low-precision recipe (FP8) and resumed as it was configured: a step a
    Dew saved before its record named its teacher's recipe, whose teacher computed in the run's, resumes
    (`dew.training.restoring.admit_checkpoint`, `DistillationObjective.resumed`), its teacher computing in
    that recipe and its later steps recording it so; one saved since, its teacher in none, resumes in none.
    The same objective handed to a new run afterwards trains its teacher in none, the resume's computation
    bound to its own fit (row 17612: the first was refused as another computation; its review: the resume
    changed the objective it was handed for every run after)."""
    from dew.nn.numerics import FP8
    from dew.training.phase_passes import PhasePasses

    written = PhasePasses.training_record

    def unnamed(self, objective, **trained):
        return {name: value for name, value in written(self, objective, **trained).items()
                if name != "teacher_recipe"}

    model = CausalTransformer(vocab_size=256, emb_features=128, num_layers=1, num_heads=2, mlp_features=256,
                              max_seq_len=16, dtype=jnp.bfloat16)
    objective = DistillationObjective(LMObjective(model, 8, ema_decay=None),
                                      LMObjective(model.clone(), 8, ema_decay=None))

    def trainer(directory: str) -> Trainer:
        advanced = TrainerAdvanced(numerics=FP8)
        return Trainer(objective, optax.sgd(0.1), key=jax.random.key(0), advanced=advanced,
                       checkpoints=Checkpoints(str(tmp_path / directory)))

    import shutil

    tokens = {TEXT_KEY: jax.random.randint(jax.random.key(1), (jax.device_count(), 9), 1, 256, jnp.int32)}
    with monkeypatch.context() as patched:
        if not named:
            patched.setattr(PhasePasses, "training_record", unnamed)
        trainer("run").fit(fixed(tokens), steps=1, checkpoint_every=1, log_every=100)
    shutil.copytree(tmp_path / "run", tmp_path / "legacy_step1")
    resumed = trainer("run").fit(fixed(tokens), steps=2, resume="require", checkpoint_every=1, log_every=100)
    trainer("new").fit(fixed(tokens), steps=1, checkpoint_every=1, log_every=100)
    recorded = [Checkpoints(str(tmp_path / directory)).training(step)["teacher_recipe"]
                for directory, step in (("run", 2), ("new", 1))]
    assert int(resumed.step) == 2 and [entry is None for entry in recorded] == [named, True], recorded
    # A trainer placing the step, then placed afresh with no checkpoint, binds the objective it was handed
    # again, its teacher in no recipe, while carrying the resumed objective with each state's lineage so
    # compiling either state after both placements (and after stepping) uses its own teacher recipe.
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import _element, hlo_module
    from dew.training.distributed import under_numerics

    placing = trainer("run")
    placed, states = [], []
    for checkpoints in (placing.checkpoints, None):
        placing.checkpoints = checkpoints
        state, _, _ = placing.place()
        states.append(state)
        # Its record as the run's own numerics state it, which a step records under.
        with under_numerics(placing.numerics):
            placed.append(placing.phase_passes.training_record(placing.objective)["teacher_recipe"] is None)
    assert placed == [named, True], placed

    def fp8_ops(compiled_exe) -> int:
        module = hlo_module(compiled_exe)
        assert module is not None
        return sum(1 for inst in hlo.instructions(module) if _element(inst.proto.shape) == "f8e4m3fn")

    step_resumed = placing.compile(states[0], tokens)
    resumed_fp8 = fp8_ops(placing.executable)
    placing.compile(states[1], tokens)
    fresh_fp8 = fp8_ops(placing.executable)
    next_resumed = step_resumed(states[0], tokens)[0]
    placing.compile(next_resumed, tokens)
    stepped_fp8 = fp8_ops(placing.executable)
    assert fresh_fp8 > 0 and stepped_fp8 == resumed_fp8, (resumed_fp8, fresh_fp8, stepped_fp8)
    assert (resumed_fp8 == fresh_fp8) if named else (resumed_fp8 > fresh_fp8), (
        named, resumed_fp8, fresh_fp8)
    _check_handoff_and_ahead(tmp_path, objective, FP8, next_resumed, states[1], tokens, fp8_ops,
                             resumed_fp8, fresh_fp8, unnamed, named=named)


def _check_handoff_and_ahead(tmp_path, objective, numerics, resumed_state, fresh_state, tokens, fp8_ops,
                             resumed_fp8: int, fresh_fp8: int, unnamed, *, named: bool) -> None:
    """Verify cross-trainer state handoff (`compile` and `fit(state=...)`), direct step-1 compiled reuse on
    explicit step 2 across the legacy->explicit record transition, and deterministic compile-ahead save/load
    reuse (`program` and unpickled `(in_tree, out_tree)`) across that transition."""
    from model_support import memory_limited_to

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.training import MeshSpec
    from dew.training.ahead import AheadOfTime, compile_ahead

    receiver = Trainer(objective, optax.sgd(0.1), key=jax.random.key(0),
                       advanced=TrainerAdvanced(numerics=numerics))
    receiver.compile(resumed_state, tokens)
    assert fp8_ops(receiver.executable) == resumed_fp8
    receiver.compile(fresh_state, tokens)
    assert fp8_ops(receiver.executable) == fresh_fp8
    expected_provenance = resumed_state.checkpoint_training
    handed = receiver.fit(fixed(tokens), steps=int(resumed_state.step) + 1, state=resumed_state,
                          log_every=100)
    assert fp8_ops(receiver.executable) == resumed_fp8
    assert handed.checkpoint_training == expected_provenance

    def cpu_trainer(directory: str) -> Trainer:
        return Trainer(objective, optax.sgd(0.1), key=jax.random.key(0),
                       advanced=TrainerAdvanced(numerics=numerics),
                       checkpoints=Checkpoints(str(tmp_path / directory)))

    step1_trainer = cpu_trainer("legacy_step1")
    step1_state, _, _ = step1_trainer.place()
    step2_a, _, _ = cpu_trainer("run").place()
    step2_b, _, _ = cpu_trainer("run").place()
    assert step1_state.checkpoint_training == step2_a.checkpoint_training == handed.checkpoint_training
    assert jax.tree_util.tree_structure(step1_state) == jax.tree_util.tree_structure(step2_a)
    step1_compiled = step1_trainer.compile(step1_state, tokens)
    out_from_step1, loss_from_step1, *_ = step1_compiled(step2_a, tokens)
    direct_step2 = cpu_trainer("run").compile(step2_b, tokens)
    out_from_direct, direct_loss, *_ = direct_step2(step2_b, tokens)
    assert int(out_from_step1.step) == int(out_from_direct.step)
    np.testing.assert_array_equal(np.asarray(loss_from_step1), np.asarray(direct_loss))

    one_row = {TEXT_KEY: tokens[TEXT_KEY][:1]}

    def aot_trainer(directory: str | None) -> Trainer:
        mesh = MeshSpec().build(compile_only_gpus("sm90", 1, memory_limited_to(2**36)))
        checkpoints = Checkpoints(str(tmp_path / directory)) if directory is not None else None
        return Trainer(objective, optax.sgd(0.1), key=jax.random.key(0), mesh=mesh,
                       advanced=TrainerAdvanced(numerics=numerics), checkpoints=checkpoints)

    ahead_path = tmp_path / "resumed.dew-aot"
    reused = aot_trainer("legacy_step1")
    compile_ahead(reused, one_row).save(ahead_path)
    reloaded = AheadOfTime.load(ahead_path)
    rebuilt_step2 = compile_ahead(aot_trainer("run"), one_row)
    assert reloaded.program == rebuilt_step2.program
    assert reloaded.executable.trees == rebuilt_step2.executable.trees
    # Reusing the same trainer after a legacy AOT build must clear provenance for a fresh AOT build.
    reused.checkpoints = None
    fresh_reused = compile_ahead(reused, one_row)
    fresh_clean = compile_ahead(aot_trainer(None), one_row)
    assert fresh_reused.program == fresh_clean.program
    assert fresh_reused.executable.trees == fresh_clean.executable.trees
    if not named:
        assert reloaded.program != fresh_clean.program
        _check_looped_resumed_ahead(tmp_path, numerics, tokens, one_row, unnamed)
        _check_custom_resumed_handoff(tmp_path)


def _check_custom_resumed_handoff(tmp_path) -> None:
    """A `DistillationObjective` subclass overriding `Objective.resumed` keeps the full saved training
    record on both the producing trainer and a cold receiving trainer (unchanged settings, checkpoint-level
    `numerics`, and private checkpoint keys) and never coalesces distinct resumed bindings in one trainer."""
    import copy
    import dataclasses

    from dew.objectives.base import Ratio
    from dew.training.phase_passes import PhasePasses

    class CustomResumedDistillation(DistillationObjective):
        def __init__(self, student, teacher, *, marker: int = 7, mode: str = "default"):
            super().__init__(student, teacher)
            self.marker = marker
            self.mode = mode
            self._resumed_scale = 1.0

        def resumed(self, training):
            base = super().resumed(training)
            if not isinstance(training, dict) or training.get("mode") != "legacy":
                return base
            if training.get("marker") != self.marker:
                raise KeyError(f"missing unchanged marker={self.marker}: {training!r}")
            if not isinstance(training.get("numerics"), dict):
                raise KeyError(f"missing checkpoint numerics: {training!r}")
            scale = training.get("custom_scale")
            if not isinstance(scale, int | float):
                raise KeyError(f"missing checkpoint custom_scale: {training!r}")
            variant = copy.copy(base)
            variant.mode = "legacy"
            variant._resumed_scale = float(scale)
            return variant

        def loss(self, variables, batch, step):
            stats, aux = super().loss(variables, batch, step)
            assert isinstance(stats, Ratio)
            return dataclasses.replace(stats, total=stats.total * self._resumed_scale), aux

    tiny = CausalTransformer(vocab_size=32, emb_features=16, num_layers=1, num_heads=1, mlp_features=32,
                             max_seq_len=16, dtype=jnp.float32)
    obj = CustomResumedDistillation(LMObjective(tiny, 8, ema_decay=None),
                                    LMObjective(tiny.clone(), 8, ema_decay=None))
    batch = {TEXT_KEY: jax.random.randint(jax.random.key(3), (jax.device_count(), 9), 1, 32, jnp.int32)}
    written = PhasePasses.training_record
    states = {}
    for label, scale in (("a", 2.0), ("b", 4.0)):
        directory = tmp_path / f"custom_{label}"
        with pytest.MonkeyPatch.context() as patched:
            def legacy(self, objective, *, _scale=scale, **trained):
                return {**written(self, objective, **trained), "mode": "legacy", "custom_scale": _scale}

            patched.setattr(PhasePasses, "training_record", legacy)
            Trainer(obj, optax.sgd(0.0), key=jax.random.key(0),
                    checkpoints=Checkpoints(str(directory))).fit(fixed(batch), steps=1, checkpoint_every=1,
                                                                 log_every=100)
        states[label], _, _ = Trainer(obj, optax.sgd(0.0), key=jax.random.key(0),
                                      checkpoints=Checkpoints(str(directory))).place()
    receiver = Trainer(obj, optax.sgd(0.0), key=jax.random.key(0))
    fresh_state, _, _ = receiver.place()
    assert states["a"].checkpoint_training != states["b"].checkpoint_training
    fresh_loss = float(receiver.compile(fresh_state, batch)(fresh_state, batch)[1])
    loss_a = float(receiver.compile(states["a"], batch)(states["a"], batch)[1])
    loss_b = float(receiver.compile(states["b"], batch)(states["b"], batch)[1])
    assert loss_a == 2.0 * fresh_loss and loss_b == 4.0 * fresh_loss, (fresh_loss, loss_a, loss_b)
    _check_resumed_student_handoff(tmp_path, tiny, batch)


_PROGRESS_ACTIVE = [False]


class _ProgressCausalTransformer(CausalTransformer):
    """Module-level `CausalTransformer` subclass whose `reads_progress` toggles for resume handoff tests."""

    def reads_progress(self) -> bool:
        return _PROGRESS_ACTIVE[0]


class _ResumedStudent(LMObjective):
    """Module-level objective subclass whose `resumed` hook scales loss, enables `passes_progress`, and
    updates `ema`."""

    def __init__(self, model, token_count, *, student_mode: str = "fresh", **kw):
        super().__init__(model, token_count, **kw)
        self.student_mode = student_mode
        self._student_scale = 1.0
        self.passes_progress = False

    def resumed(self, training):
        import copy

        from dew.objectives.base import EMASpec

        if not isinstance(training, dict) or training.get("student_mode") != "legacy":
            return self
        variant = copy.copy(self)
        variant.student_mode = "legacy"
        variant._student_scale = float(training.get("student_scale", 1.0))
        variant.passes_progress = True
        variant.ema = EMASpec(optax.constant_schedule(0.99), select=lambda path: path[-1] != "bias")
        return variant

    def resumed_training(self, training):
        assert isinstance(training, dict) and isinstance(training.get("numerics"), dict), training
        return {"student_mode": "legacy", "student_scale": training["student_scale"]}

    def predict(self, variables, batch, step, *, train, layers=(), logits=False):
        import dataclasses

        from dew.objectives.base import Ratio

        stats, aux, pred = super().predict(variables, batch, step, train=train, layers=layers,
                                           logits=logits)
        assert isinstance(stats, Ratio)
        return dataclasses.replace(stats, total=stats.total * self._student_scale), aux, pred


class _ShadowedNumericsDistillation(DistillationObjective):
    """Module-level `DistillationObjective` subclass carrying a public `numerics` attribute (row 17996)."""

    def __init__(self, student, teacher, *, numerics: str = "custom", **kw):
        super().__init__(student, teacher, **kw)
        self.numerics = numerics


class _StudentOwnNumerics(_ResumedStudent):
    """Module-level student objective subclass saving its own `numerics` field under `student`."""

    def __init__(self, model, token_count, *, numerics: str = "fresh-student", **kw):
        super().__init__(model, token_count, **kw)
        self.numerics = numerics

    def resumed(self, training):
        import copy

        if not isinstance(training, dict) or training.get("numerics") != "student-saved":
            return self
        variant = copy.copy(self)
        variant.numerics = "student-saved"
        variant._student_scale = 2.0
        return variant

    def resumed_training(self, training):
        assert isinstance(training, dict) and training.get("numerics") == "student-saved", training
        return {"numerics": training["numerics"]}


def _check_resumed_student_handoff(tmp_path, tiny: CausalTransformer, batch: dict) -> None:
    """A student whose own `resumed` hook changes its loss, enables `passes_progress`, and updates `ema`
    has every wrapper capability rebound by plain `DistillationObjective` on producing and receiving
    trainers."""
    from dew.training.phase_passes import PhasePasses

    written = PhasePasses.training_record
    _PROGRESS_ACTIVE[0] = False
    progress_tiny = _ProgressCausalTransformer(vocab_size=32, emb_features=16, num_layers=1, num_heads=1,
                                               mlp_features=32, max_seq_len=16, dtype=jnp.float32)
    wrapped = DistillationObjective(_ResumedStudent(progress_tiny, 8, ema_decay=0.9),
                                    LMObjective(tiny.clone(), 8, ema_decay=None), alpha=0.0)
    assert wrapped.passes_progress is False and wrapped.ema is not None
    assert wrapped.ema.follows(("params", "bias"))
    wrapped_dir = tmp_path / "wrapped_student"
    with pytest.MonkeyPatch.context() as patched:
        def legacy_student(self, objective, **trained):
            record = written(self, objective, **trained)
            student_rec = record["student"]
            assert isinstance(student_rec, dict)
            return {
                **record, "passes_progress": True,
                "student": {**student_rec, "passes_progress": True,
                            "student_mode": "legacy", "student_scale": 4.0},
            }

        patched.setattr(PhasePasses, "training_record", legacy_student)
        Trainer(wrapped, optax.sgd(0.0), key=jax.random.key(0),
                checkpoints=Checkpoints(str(wrapped_dir))).fit(fixed(batch), steps=1, checkpoint_every=1,
                                                               log_every=100)
    producer_wrapped = Trainer(wrapped, optax.sgd(0.0), key=jax.random.key(0),
                               checkpoints=Checkpoints(str(wrapped_dir)))
    wrapped_state_prod, _, _ = producer_wrapped.place()
    wrapped_state_cold, _, _ = producer_wrapped.place()
    assert producer_wrapped.objective.passes_progress is True
    assert producer_wrapped.objective.ema is not None
    assert not producer_wrapped.objective.ema.follows((TEACHER, "kernel"))
    assert not producer_wrapped.objective.ema.follows(("params", "bias"))
    assert producer_wrapped.objective.ema.follows(("params", "kernel"))
    cold_wrapped = Trainer(wrapped, optax.sgd(0.0), key=jax.random.key(0))
    fresh_wrapped, _, _ = cold_wrapped.place()
    fresh_w_loss = float(cold_wrapped.compile(fresh_wrapped, batch)(fresh_wrapped, batch)[1])
    _PROGRESS_ACTIVE[0] = True
    try:
        prod_w_loss = float(producer_wrapped.compile(wrapped_state_prod, batch)(wrapped_state_prod, batch)[1])
        cold_w_loss = float(cold_wrapped.compile(wrapped_state_cold, batch)(wrapped_state_cold, batch)[1])
    finally:
        _PROGRESS_ACTIVE[0] = False
    assert prod_w_loss == 4.0 * fresh_w_loss and cold_w_loss == 4.0 * fresh_w_loss, (
        fresh_w_loss, prod_w_loss, cold_w_loss)

    # 17996: a DistillationObjective subclass carrying a public `numerics` attribute must not mask the
    # authoritative checkpoint `numerics` field handed to `self.student.resumed` / `resumed_training`.
    shadowed = _ShadowedNumericsDistillation(_ResumedStudent(progress_tiny, 8, ema_decay=0.9),
                                             LMObjective(tiny.clone(), 8, ema_decay=None), alpha=0.0)
    shadowed_dir = tmp_path / "shadowed_student"
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(PhasePasses, "training_record", legacy_student)
        Trainer(shadowed, optax.sgd(0.0), key=jax.random.key(0),
                checkpoints=Checkpoints(str(shadowed_dir))).fit(fixed(batch), steps=1, checkpoint_every=1,
                                                                log_every=100)
    shadowed_prod = Trainer(shadowed, optax.sgd(0.0), key=jax.random.key(0),
                            checkpoints=Checkpoints(str(shadowed_dir)))
    shadowed_state, _, _ = shadowed_prod.place()
    assert shadowed_prod.objective.passes_progress is True
    shadowed_cold = Trainer(shadowed, optax.sgd(0.0), key=jax.random.key(0))
    _PROGRESS_ACTIVE[0] = True
    try:
        shadowed_loss = float(shadowed_cold.compile(shadowed_state, batch)(shadowed_state, batch)[1])
    finally:
        _PROGRESS_ACTIVE[0] = False
    assert shadowed_loss == 4.0 * fresh_w_loss, (fresh_w_loss, shadowed_loss)

    # A student subclass saving its own `numerics` field under `student` must keep that saved value even when
    # the trainer writes a top-level `numerics` dict and the wrapper also defines `numerics`.
    colliding = _ShadowedNumericsDistillation(
        _StudentOwnNumerics(tiny.clone(), 8, numerics="student-saved", ema_decay=None),
        LMObjective(tiny.clone(), 8, ema_decay=None), alpha=0.0)
    colliding_dir = tmp_path / "colliding_student"
    Trainer(colliding, optax.sgd(0.0), key=jax.random.key(0),
            checkpoints=Checkpoints(str(colliding_dir))).fit(fixed(batch), steps=1, checkpoint_every=1,
                                                             log_every=100)
    resumed_colliding = _ShadowedNumericsDistillation(
        _StudentOwnNumerics(tiny.clone(), 8, numerics="fresh-student", ema_decay=None),
        LMObjective(tiny.clone(), 8, ema_decay=None), alpha=0.0)
    col_prod = Trainer(resumed_colliding, optax.sgd(0.0), key=jax.random.key(0),
                       checkpoints=Checkpoints(str(colliding_dir)))
    col_state, _, _ = col_prod.place()
    col_state_cold, _, _ = col_prod.place()
    col_fresh_state, _, _ = Trainer(resumed_colliding, optax.sgd(0.0), key=jax.random.key(0)).place()
    col_cold = Trainer(resumed_colliding, optax.sgd(0.0), key=jax.random.key(0))
    col_fresh_loss = float(col_cold.compile(col_fresh_state, batch)(col_fresh_state, batch)[1])
    col_prod_loss = float(col_prod.compile(col_state, batch)(col_state, batch)[1])
    col_cold_loss = float(col_cold.compile(col_state_cold, batch)(col_state_cold, batch)[1])
    assert col_prod_loss == 2.0 * col_fresh_loss and col_cold_loss == 2.0 * col_fresh_loss, (
        col_fresh_loss, col_prod_loss, col_cold_loss)


def _check_looped_resumed_ahead(tmp_path, numerics, tokens, one_row, unnamed) -> None:
    """A legacy resumed looped distillation AOT build preserves fixed `phase_passes` alongside its admitted
    teacher recipe and reuses the same canonical program across legacy->explicit saves and phases."""
    import shutil

    from model_support import memory_limited_to

    from dew.batch import PHASE, Phase
    from dew.nn.backbones.looping import Loop
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.training import MeshSpec
    from dew.training.ahead import compile_ahead
    from dew.training.phase_passes import PhasePasses

    looped = CausalTransformer(vocab_size=256, emb_features=128, num_layers=1, num_heads=2, mlp_features=256,
                               max_seq_len=16, dtype=jnp.bfloat16, loop=Loop(2, step_norm=False))
    loop_obj = DistillationObjective(LMObjective(looped, 8, ema_decay=None),
                                     LMObjective(looped.clone(), 8, ema_decay=None))
    loop_dir = tmp_path / "looped_run"
    phase_one = {**tokens, PHASE: Phase(1)}
    phased = Loader(replayed(lambda _partition: itertools.chain((tokens,), itertools.repeat(phase_one))),
                    None, batch=tokens[TEXT_KEY].shape[0], records=None)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(PhasePasses, "training_record", unnamed)
        Trainer(loop_obj, optax.sgd(0.1), key=jax.random.key(0),
                advanced=TrainerAdvanced(numerics=numerics, phase_passes=(1, 2)),
                checkpoints=Checkpoints(str(loop_dir))).fit(
            phased, steps=1, checkpoint_every=1, log_every=100)
    shutil.copytree(loop_dir, tmp_path / "looped_step1")
    Trainer(loop_obj, optax.sgd(0.1), key=jax.random.key(0),
            advanced=TrainerAdvanced(numerics=numerics, phase_passes=(1, 2)),
            checkpoints=Checkpoints(str(loop_dir))).fit(phased, steps=2, resume="require", checkpoint_every=1,
                                                        log_every=100)

    def looped_aot(directory):
        mesh = MeshSpec().build(compile_only_gpus("sm90", 1, memory_limited_to(2**36)))
        return Trainer(loop_obj, optax.sgd(0.1), key=jax.random.key(0), mesh=mesh,
                       advanced=TrainerAdvanced(numerics=numerics, phase_passes=(1, 2)),
                       checkpoints=Checkpoints(str(directory)))

    aot_step1 = compile_ahead(looped_aot(tmp_path / "looped_step1"), one_row)
    aot_one = compile_ahead(looped_aot(loop_dir), one_row)
    aot_two = compile_ahead(looped_aot(loop_dir), {**one_row, PHASE: Phase(1)})
    assert aot_step1.program == aot_one.program and aot_step1.executable.trees == aot_one.executable.trees
    assert aot_one.program != aot_two.program
    assert aot_one.flops is not None and aot_two.flops is not None
    assert aot_one.flops.model < aot_two.flops.model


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
