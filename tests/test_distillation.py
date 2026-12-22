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
from reference_error import as_given, assert_as_exact, assert_fp32_reduction_bound, equations, widened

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

    def unrecorded(*fields, **kwargs) -> dict:
        return {name: value for name, value in step_record(*fields, **kwargs).items() if name != "training"}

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

    # Divisible position/vocab tiles trace 1 product per head (2); a non-divisible tile adds 1 remainder (4).
    rows_b = batch[TEXT_KEY].shape[0]
    pos_tile = max(1, TILE[0] // rows_b)
    expected_products = 2 * (1 + int(SEQ % pos_tile != 0)) * (1 + int(VOCAB % TILE[1] != 0))
    assert head_products(jax.make_jaxpr(forward)(params)) == expected_products
    pooled_even, _ = fixture_objective(arrays, student_type=functools.partial(LMObjective, z_loss=1e-2),
                                       feature_loss="cosine")
    assert pooled_even.tile_head((rows_b * SEQ, VOCAB)) is not None
    assert head_products(jax.make_jaxpr(lambda p: pooled_even.scalar_loss(p, batch, step_at()))(params)) == 2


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


def _placed_axis_tree(params, batch, mesh, axis: str):
    """Shard leaves with an extent of 64 along `axis` and batch rows along `axis`."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    def put_leaf(leaf):
        spec = [None] * leaf.ndim
        if 64 in leaf.shape:
            spec[leaf.shape.index(64)] = axis
        return jax.device_put(leaf, NamedSharding(mesh, P(*spec)))

    return jax.tree.map(put_leaf, params), jax.device_put(batch, NamedSharding(mesh, P(axis)))


def _assistant_role_batch():
    """Return `(arrays, tokens, roles, batch)` from the shared fixture with assistant targets from index 5."""
    from dew.data.chat import ROLES_KEY, Role

    arrays = fixture()
    tokens = jnp.asarray(arrays["tokens"])
    roles = np.full(tokens.shape, int(Role.USER), dtype=np.int32)
    roles[:, 5:] = int(Role.ASSISTANT)
    return arrays, tokens, roles, {TEXT_KEY: tokens, ROLES_KEY: jnp.asarray(roles)}


def _eval_loss_and_grads(obj, variables, batch):
    """Evaluate scalar loss and flattened parameter gradients for `obj` on `batch`."""
    def loss_fn(p):
        stats, _ = obj.loss({**variables, "params": p}, batch, step_at(0))
        return obj.reduce_loss(stats)[0]
    val, grads = jax.value_and_grad(loss_fn)(variables["params"])
    return (val, *jax.tree.leaves(grads))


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
    from placement_parity import layouts_agree, x64

    objective, params, batch = mesh_distillation(tied=tied)
    # Use a long batch (`state_bytes >= table_bytes`) so `_sharded_head` takes the narrow table-gather route
    # (short batches keep both tables vocab-sharded, covered by `test_expert_axis_distillation_*`).
    gather_batch = {TEXT_KEY: jnp.tile(batch[TEXT_KEY], (4, 1))}
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])

    gradient = functools.partial(student_gradient, objective)
    with jax.default_matmul_precision(precision), jax.set_mesh(mesh):
        traced = jax.make_jaxpr(gradient)(*_placed_axis_tree(params, gather_batch, mesh, "fsdp"))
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
                return step(*_placed_axis_tree(params, batch, mesh, "fsdp"))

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


@pytest.mark.parametrize("named", [False, True], ids=["before its record named it", "since"])
def test_a_distillation_resumed_under_its_recipe_computes_its_teacher_as_its_step_did(tmp_path, monkeypatch,
                                                                                      named):
    """A distillation trained under a low-precision recipe (FP8) and resumed as it was configured: a fresh
    objective computes its frozen teacher outside the FP8 recipe, matching an independently BF16-evaluated
    teacher's loss and student parameter updates; a legacy checkpoint saved before `teacher_recipe` was
    recorded resumes with the teacher in the saved recipe (and in none under BF16), and a fresh run on the
    same objective still runs its teacher outside the recipe (rows 17561, 17612, 17956)."""
    from dew.nn.kernels import generation
    from dew.nn.numerics import FP8, Numerics
    from dew.training.phase_passes import PhasePasses, numerics_record
    from dew.training.startup import training_differs

    written = PhasePasses.training_record

    def unnamed(self, objective, **trained):
        return {name: value for name, value in written(self, objective, **trained).items()
                if name != "teacher_recipe"}

    model = CausalTransformer(vocab_size=256, emb_features=128, num_layers=1, num_heads=2, mlp_features=256,
                              max_seq_len=16, dtype=jnp.bfloat16)
    objective = DistillationObjective(LMObjective(model, 8, ema_decay=None),
                                      LMObjective(model.clone(), 8, ema_decay=None), alpha=1.0)
    now = objective.training_record()
    assert now["teacher_recipe"] is None
    legacy_record = {name: value for name, value in now.items() if name != "teacher_recipe"}
    for saved_fields, policy, expected_none in ((legacy_record, FP8, False),
                                                (legacy_record, Numerics("bf16-mixed"), True),
                                                (now, FP8, True)):
        with generation.run_precision(policy):
            saved = {**saved_fields, **numerics_record()}
            restored = objective.resumed(saved)
            assert training_differs(saved, restored.training_record()) == [], policy
            assert (restored.training_record()["teacher_recipe"] is None) is expected_none, policy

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
    step_fresh = placing.compile(states[1], tokens)
    fresh_fp8 = fp8_ops(placing.executable)
    # Snapshot initial states before donated step calls mutate buffers in place.
    ref_state0 = jax.tree.map(lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x, states[0])
    initial_fresh_params = jax.tree.map(np.asarray, states[1].variables["params"])
    with generation.run_precision(Numerics("bf16-mixed")):
        bf16_teacher_logits = objective.teacher.model.apply(
            states[1].variables["teacher"], tokens[TEXT_KEY][:, :-1], train=False)
    with generation.run_precision(FP8):
        fp8_teacher_logits = objective.teacher.model.apply(
            states[1].variables["teacher"], tokens[TEXT_KEY][:, :-1], train=False)
        fresh_student_logits = objective.student.model.apply(
            objective.student_variables(states[1].variables), tokens[TEXT_KEY][:, :-1], train=True)
    # Compare teacher-dependent loss and student parameter updates against an explicit reference teacher
    # run under BF16 (matching fresh/named) vs FP8 (matching legacy unnamed resume).
    with generation.run_precision(FP8):
        ref_obj = objective if named else objective.resumed({**legacy_record, **numerics_record()})
    _, ref_loss_resumed, *_ = Trainer(
        ref_obj, optax.sgd(0.1), key=jax.random.key(0), advanced=TrainerAdvanced(numerics=FP8)
    ).compile(ref_state0, tokens)(ref_state0, tokens)
    next_resumed, resumed_loss, *_ = step_resumed(states[0], tokens)
    next_fresh, fresh_loss, *_ = step_fresh(states[1], tokens)
    np.testing.assert_array_equal(np.asarray(resumed_loss), np.asarray(ref_loss_resumed))
    t_f32 = jnp.asarray(bf16_teacher_logits, jnp.float32)
    s_f32 = jnp.asarray(fresh_student_logits, jnp.float32)
    expected_kl = jnp.mean(jnp.sum(
        jax.nn.softmax(t_f32) * (jax.nn.log_softmax(t_f32) - jax.nn.log_softmax(s_f32)), axis=-1))
    assert_fp32_reduction_bound(
        float(fresh_loss), float(expected_kl), max(abs(float(expected_kl)), 1.0), t_f32.size)
    assert not np.array_equal(np.asarray(bf16_teacher_logits), np.asarray(fp8_teacher_logits))
    assert any(not np.array_equal(a, np.asarray(b)) for a, b in zip(
        jax.tree.leaves(initial_fresh_params),
        jax.tree.leaves(next_fresh.variables["params"]), strict=True))
    placing.compile(next_resumed, tokens)
    stepped_fp8 = fp8_ops(placing.executable)
    assert fresh_fp8 > 0 and stepped_fp8 == resumed_fp8, (resumed_fp8, fresh_fp8, stepped_fp8)
    assert (resumed_fp8 == fresh_fp8) if named else (resumed_fp8 > fresh_fp8), (
        named, resumed_fp8, fresh_fp8)
    _check_handoff_and_ahead(tmp_path, objective, FP8, next_resumed, next_fresh, tokens, fp8_ops,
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


def test_held_pretrained_moe_loop_distillation_preserves_parameter_axes_for_muon_and_resume_record():
    """Held pretrained student + teacher trees must still recover boxed logical `parameter_axes` for
    both sides (required by Muon for rank-3 MoE expert & residual-read adapter kernels) and bind nested
    child objective settings (`z_loss`, `mtp_weight`) in `training_record()`."""
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.optim import Muon, OptimConfig
    from dew.training.startup import training_differs

    arrays = fixture()
    base_student, base_teacher = models()
    moe = Mixture(experts=4, top_k=2, expert_features=16)
    rule = ResidualReads(
        block_size=1,
        read_at=TimeReads(knots=2, anchor_shift=True),
        previous_weight=0.0,
        adapter_rank=4,
    )
    loop_cfg = Loop(
        steps=2, layers=(0, base_student.num_layers), step_norm=False, backprop_steps=2, rule=rule)
    s_model = base_student.clone(mixture=moe, loop=loop_cfg)
    t_model = base_teacher.clone(mixture=moe)

    s_init = LMObjective(s_model, SEQ, pad_id=META["pad_id"], ema_decay=None).init(jax.random.key(13))
    s_held = nn.unbox(s_init)
    t_held = nn.unbox(LMObjective(t_model, SEQ, ema_decay=None).init(jax.random.key(17)))

    s_obj = LMObjective(s_model, SEQ, pad_id=META["pad_id"], ema_decay=None,
                        head_tile=TILE, variables=s_held, z_loss=0.0)
    t_obj = LMObjective(t_model, SEQ, ema_decay=None, head_tile=TILE, variables=t_held)
    dist = DistillationObjective(s_obj, t_obj, alpha=0.1, temperature=1.0, divergence="full")

    axes = dist.parameter_axes
    assert any(path[0] == "params" and "experts" in path for path in axes), "missing student MoE axes"
    assert any(path[0] == TEACHER and "experts" in path for path in axes), "missing teacher MoE axes"
    assert any(path[0] == "params" and any("adapter" in part for part in path) for path in axes), (
        "missing student residual-read adapter axes")

    tokens = jnp.asarray(arrays["tokens"])
    batch = {TEXT_KEY: jnp.tile(tokens, (max(1, jax.device_count() // 2), 1))}
    muon = OptimConfig(lr=1e-3, optimizer=Muon(weight_decay=0.01, consistent_rms=0.2))
    trainer = Trainer(
        dist, muon, key=jax.random.key(19), mesh=MeshSpec(),
        advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD)),
    )
    state = trainer.fit(fixed(batch), steps=1, log_every=1)
    assert int(state.step) == 1

    from dew.data.chat import Role

    s_role = LMObjective(s_model, SEQ, pad_id=META["pad_id"], ema_decay=None,
                         head_tile=TILE, variables=s_held, z_loss=0.0, loss_role=Role.ASSISTANT)
    dist_role = DistillationObjective(s_role, t_obj, alpha=0.1, temperature=1.0, divergence="full")
    rec_base = dist_role.training_record()
    assert "student" in rec_base and "teacher" in rec_base
    assert rec_base["student"]["loss_role"] == int(Role.ASSISTANT.value)
    s_changed = LMObjective(s_model, SEQ, pad_id=META["pad_id"], ema_decay=None,
                            head_tile=TILE, variables=s_held, z_loss=1e-4, loss_role=None)
    dist_changed = DistillationObjective(s_changed, t_obj, alpha=0.1, temperature=1.0, divergence="full")
    diffs = training_differs(rec_base, dist_changed.training_record())
    assert "training.student.z_loss" in diffs, f"expected student z_loss mismatch, got {diffs}"
    assert "training.student.loss_role" in diffs, f"expected student loss_role mismatch, got {diffs}"


def _ref_gate_f64(logits: jax.Array, ce: jax.Array, gate_kind: str) -> jax.Array:
    """Independent float64 EAFT/ASFT gate computed directly from sorted log-softmaxes."""
    if gate_kind == "probability":
        return jnp.exp(-ce)
    kept = min(20, logits.shape[-1])
    scale = float(np.log(kept))
    if gate_kind == "entropy_top20":
        top_lp = jax.nn.log_softmax(jnp.sort(logits, axis=-1)[..., -kept:], axis=-1)
        entropy = -jnp.sum(jnp.exp(top_lp) * top_lp, axis=-1)
        return jnp.clip(entropy / scale, 0.0, 1.0)
    if gate_kind == "entropy_full":
        log_p = jax.nn.log_softmax(logits, axis=-1)
        entropy = -jnp.sum(jnp.where(jnp.isfinite(logits), jnp.exp(log_p) * log_p, 0.0), axis=-1)
        return jnp.clip(entropy / scale, 0.0, 1.0)
    raise ValueError(gate_kind)


def _check_gated_distill_gate(student_model, teacher_model, student_vars, teacher_vars,
                              tokens, roles, batch, gate_kind: str, lam: float) -> None:
    """Check 1 frozen-gate float64 parity for tiled vs whole-logit additive gated distillation."""
    from dew.data.chat import Role
    from dew.nn import categorical

    s_whole = LMObjective(student_model, SEQ, loss_role=Role.ASSISTANT, head_tile="whole",
                          ema_decay=None, variables=student_vars)
    t_whole = LMObjective(teacher_model, SEQ, loss_role=Role.ASSISTANT, head_tile="whole",
                          ema_decay=None, variables=teacher_vars)
    obj_whole = DistillationObjective(
        s_whole, t_whole, alpha=lam, temperature=1.0, divergence="full",
        ce_gate=gate_kind, additive=True,
    )
    s_tiled = LMObjective(student_model, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB),
                          ema_decay=None, variables=student_vars)
    t_tiled = LMObjective(teacher_model, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB),
                          ema_decay=None, variables=teacher_vars)
    obj_tiled = DistillationObjective(
        s_tiled, t_tiled, alpha=lam, temperature=1.0, divergence="full",
        ce_gate=gate_kind, additive=True,
    )
    base_vars = nn.unbox(obj_whole.init(jax.random.key(0)))

    def _eval_obj(obj, variables):
        def loss_fn(p):
            val, aux = obj.scalar_loss({**variables, "params": p}, batch, step_at(0))
            return val, (aux.metrics["distill/gate_mean"], aux.metrics["ce"])
        (val, (gm, ce)), grads = jax.value_and_grad(loss_fn, has_aux=True)(variables["params"])
        return (val, gm, ce, *jax.tree.leaves(grads))

    s64 = student_model.clone(dtype=jnp.float64)
    t64 = teacher_model.clone(dtype=jnp.float64)

    @jax.jit
    def _frozen_gate_f64(variables):
        inp, tgt = tokens[:, :-1], tokens[:, 1:]
        mask = (jnp.asarray(roles[:, 1:]) == int(Role.ASSISTANT)).astype(jnp.float64)
        t_logits = jnp.asarray(t64.apply(variables[TEACHER], inp, train=False), jnp.float64)
        s_logits0 = jnp.asarray(
            s64.apply(obj_whole.student_variables(variables), inp, train=True), jnp.float64)
        ce0 = categorical.cross_entropy(s_logits0, tgt)
        w_frozen = jax.lax.stop_gradient(_ref_gate_f64(s_logits0, ce0, gate_kind))
        mass = jnp.sum(mask)

        def loss_fn(p):
            sv = obj_whole.student_variables({**variables, "params": p})
            s_logits = jnp.asarray(s64.apply(sv, inp, train=True), jnp.float64)
            ce = categorical.cross_entropy(s_logits, tgt)
            kl = categorical.kl_divergence(s_logits, t_logits)
            total = jnp.sum(mask * (w_frozen * ce + lam * kl)) / mass
            return total, (jnp.sum(mask * w_frozen) / mass, jnp.sum(mask * ce) / mass)

        (val, (gm, ce)), grads = jax.value_and_grad(loss_fn, has_aux=True)(variables["params"])
        return (val, gm, ce, *jax.tree.leaves(grads))

    @as_given
    def _frozen_gate_truth(variables):
        with jax.enable_x64(new_val=True):
            return _frozen_gate_f64(widened(variables))

    def _draw_gate_inputs(seed):
        k_raw, k_tgt = jax.random.split(jax.random.key(seed))
        rand = 1.5 * jax.random.normal(k_raw, (3, 32, VOCAB), jnp.float32)
        raw = jnp.concatenate([jnp.zeros((1, 32, VOCAB), jnp.float32), rand], axis=0)
        tgt = jax.random.randint(k_tgt, (4, 32), 0, VOCAB)
        return raw, categorical.cross_entropy(raw, tgt)

    @as_given
    def _gate_truth(raw, ce):
        with jax.enable_x64(new_val=True):
            return _ref_gate_f64(raw.astype(jnp.float64), ce.astype(jnp.float64), gate_kind)

    assert_as_exact(
        jax.jit(lambda raw, ce: categorical.token_gate(raw, ce, gate_kind)),
        as_given(jax.jit(lambda raw, ce: _ref_gate_f64(raw, ce, gate_kind))),
        _draw_gate_inputs,
        f"token_gate {gate_kind} independent oracle",
        seeds=16,
        truth_fn=_gate_truth,
    )

    assert_as_exact(
        jax.jit(functools.partial(_eval_obj, obj_tiled)),
        as_given(jax.jit(functools.partial(_eval_obj, obj_whole))),
        drawn_parameters(base_vars),
        f"gated additive {gate_kind} tiled vs whole",
        seeds=24,
        truth_fn=_frozen_gate_truth,
    )


def _check_gated_resume_and_aux(student_model, teacher_model, student_vars, teacher_vars, batch) -> None:
    """Verify resume checks in both directions, preserved z_loss under gating, and pass_weights refusal."""
    from dew.data.chat import Role
    from dew.objectives.lm.objective import ChunkAdaptation, ProbabilityWeights
    from dew.training.startup import differing_records, predated

    s0 = LMObjective(student_model, SEQ, loss_role=Role.ASSISTANT, ema_decay=None, variables=student_vars)
    t0 = LMObjective(teacher_model, SEQ, loss_role=Role.ASSISTANT, ema_decay=None, variables=teacher_vars)
    def_rec = DistillationObjective(s0, t0, alpha=0.03, temperature=1.0).training_record()
    assert def_rec["ce_gate"] == "none" and def_rec["additive"] is False
    gated_rec = DistillationObjective(
        s0, t0, alpha=0.03, temperature=1.0,
        ce_gate="entropy_top20", additive=True, student_validation=True,
    ).training_record()
    assert gated_rec["ce_gate"] == "entropy_top20" and gated_rec["additive"] is True
    assert "student_validation" not in gated_rec
    legacy_rec = {k: v for k, v in def_rec.items() if k not in ("ce_gate", "additive")}
    assert differing_records(None, None, predated(legacy_rec, def_rec), def_rec) == []
    assert {"training.ce_gate", "training.additive"}.issubset(
        differing_records(None, None, predated(legacy_rec, gated_rec), gated_rec))
    assert {"training.ce_gate", "training.additive"}.issubset(
        differing_records(None, None, predated(gated_rec, def_rec), def_rec))

    # Compose `ce_gate` with `ProbabilityWeights(floor=..., normalized=True)`: CE is gated while non-CE
    # terms (`z_loss`) stay on their original ungated mass (not amplified when the gate drops tokens).
    tw = ProbabilityWeights(floor=0.1, normalized=True)
    s_tw0 = LMObjective(student_model, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB),
                        ema_decay=None, variables=student_vars, token_weights=tw, z_loss=0.0)
    s_twz = LMObjective(student_model, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB),
                        ema_decay=None, variables=student_vars, token_weights=tw, z_loss=1e-2)
    d_tw0 = DistillationObjective(s_tw0, t0, alpha=0.03, temperature=1.0, ce_gate="entropy_top20",
                                  additive=True)
    d_twz = DistillationObjective(s_twz, t0, alpha=0.03, temperature=1.0, ce_gate="entropy_top20",
                                  additive=True)
    v_tw = nn.unbox(d_twz.init(jax.random.key(6)))
    lv_tw0, g_tw0 = jax.value_and_grad(
        lambda p: d_tw0.scalar_loss({**v_tw, "params": p}, batch, step_at(0))[0])(v_tw["params"])
    lv_twz, g_tw = jax.value_and_grad(
        lambda p: d_twz.scalar_loss({**v_tw, "params": p}, batch, step_at(0))[0])(v_tw["params"])
    assert np.isfinite(float(lv_twz)) and all(
        np.all(np.isfinite(np.asarray(g))) for g in jax.tree.leaves(g_tw))
    ungated_0, sg_tw0 = jax.value_and_grad(
        lambda p: s_tw0.scalar_loss({**student_vars, "params": p}, batch, step_at(0))[0])(
        student_vars["params"])
    ungated_z, sg_twz = jax.value_and_grad(
        lambda p: s_twz.scalar_loss({**student_vars, "params": p}, batch, step_at(0))[0])(
        student_vars["params"])
    from reference_error import assert_rows_near

    assert_rows_near(np.asarray([[float(lv_twz - lv_tw0)]]),
                     np.asarray([[float(ungated_z - ungated_0)]]),
                     "normalized ProbabilityWeights z_loss stays ungated under ce_gate", scaled=1e-5)
    for dg_z, dg_0, sg_z, sg_0 in zip(
        jax.tree.leaves(g_tw), jax.tree.leaves(g_tw0),
        jax.tree.leaves(sg_twz), jax.tree.leaves(sg_tw0), strict=True,
    ):
        a = np.asarray(dg_z - dg_0, np.float64)
        b = np.asarray(sg_z - sg_0, np.float64)
        assert_rows_near(a.reshape(-1, a.shape[-1]) if a.ndim else a.reshape(1, 1),
                         b.reshape(-1, b.shape[-1]) if b.ndim else b.reshape(1, 1),
                         "normalized ProbabilityWeights z_loss grad stays ungated under ce_gate",
                         scaled=1e-4)

    # Reject `val_passes` / `val_primary_pass` on exit-threshold loops, kv-shared coda loops, and
    # `ChunkAdaptation(layers=...)`.
    from dew.nn.backbones.decoder_stack import Loop

    exit_loop = student_model.clone(loop=Loop(steps=3, layers=(0, 2), exit_gate=True, exit_threshold=0.6))
    with pytest.raises(ValueError):
        LMObjective(exit_loop, SEQ, val_passes=(1, 2))
    kv_loop = student_model.clone(num_layers=4, kv_shared_layers=(3,),
                                  loop=Loop(steps=2, layers=(1, 3), step_norm=False))
    with pytest.raises(ValueError):
        LMObjective(kv_loop, SEQ, val_passes=(1, 2))
    loop_ok = student_model.clone(loop=Loop(steps=2, layers=(0, 2), step_norm=False))
    with pytest.raises(ValueError):
        LMObjective(loop_ok, SEQ, adaptation=ChunkAdaptation(layers=(0,)), val_passes=(1, 2))

    s_z = LMObjective(student_model, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB),
                      ema_decay=None, variables=student_vars, z_loss=1e-2)
    s_no_z = LMObjective(student_model, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB),
                         ema_decay=None, variables=student_vars, z_loss=0.0)
    d_z = DistillationObjective(s_z, t0, alpha=0.03, temperature=1.0, ce_gate="entropy_top20", additive=True)
    d_no_z = DistillationObjective(
        s_no_z, t0, alpha=0.03, temperature=1.0, ce_gate="entropy_top20", additive=True)
    v_z = nn.unbox(d_z.init(jax.random.key(5)))
    lv_z, g_z = jax.value_and_grad(lambda p: d_z.scalar_loss({**v_z, "params": p}, batch, step_at(0))[0])(
        v_z["params"])
    lv_0, g_0 = jax.value_and_grad(lambda p: d_no_z.scalar_loss({**v_z, "params": p}, batch, step_at(0))[0])(
        v_z["params"])
    assert float(lv_z) > float(lv_0)
    assert any(float(jnp.max(jnp.abs(a - b))) > 0.0 for a, b in zip(
        jax.tree.leaves(g_z), jax.tree.leaves(g_0), strict=True))

    _check_gated_looped_objectives(student_model, t0, batch)


def _check_gated_looped_objectives(student_model, t0, batch) -> None:
    """`ce_gate` composes with student `pass_weights` (fixed last-only and `mean`) and `exit_entropy`
    without rejecting them at construction, gating CE before pass/exit combination."""
    from reference_error import assert_rows_near

    from dew.data.chat import ROLES_KEY, Role
    from dew.nn import categorical
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.backbones.looping import exit_objective
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.nn.protocols import EXITS

    rule = ResidualReads(block_size=1, read_at=TimeReads(knots=2), memory_lanes=0)
    loop_m = student_model.clone(loop=Loop(steps=2, layers=(0, 2), step_norm=False, exits=True, rule=rule))
    exit_m = student_model.clone(loop=Loop(steps=2, layers=(0, 2), step_norm=False, exits=True,
                                           exit_gate=True, rule=rule))
    tokens, roles = batch[TEXT_KEY], batch[ROLES_KEY]
    inp, tgt = tokens[:, :-1], tokens[:, 1:]

    # 1. `pass_weights=(0.0, 1.0)` + `ce_gate="probability"` matches plain gated distillation.
    s_last = LMObjective(loop_m, SEQ, loss_role=Role.ASSISTANT, ema_decay=None, pass_weights=(0.0, 1.0))
    s_plain = LMObjective(loop_m, SEQ, loss_role=Role.ASSISTANT, ema_decay=None)
    d_last = DistillationObjective(s_last, t0, alpha=0.03, ce_gate="probability", additive=True)
    d_plain = DistillationObjective(s_plain, t0, alpha=0.03, ce_gate="probability", additive=True)
    v_last = nn.unbox(d_last.init(jax.random.key(11)))
    lv_last, g_last = jax.value_and_grad(
        lambda p: d_last.scalar_loss({**v_last, "params": p}, batch, step_at(0))[0])(v_last["params"])
    lv_plain, g_plain = jax.value_and_grad(
        lambda p: d_plain.scalar_loss({**v_last, "params": p}, batch, step_at(0))[0])(v_last["params"])
    assert_rows_near(np.asarray([[float(lv_last)]]), np.asarray([[float(lv_plain)]]),
                     "pass_weights=(0,1) gated prob loss", scaled=1e-5)
    for a, b in zip(jax.tree.leaves(g_last), jax.tree.leaves(g_plain), strict=True):
        a2, b2 = np.asarray(a, np.float64).reshape(-1, a.shape[-1] if a.ndim else 1), (
            np.asarray(b, np.float64).reshape(-1, b.shape[-1] if b.ndim else 1))
        assert_rows_near(a2, b2, "pass_weights=(0,1) gated prob grad", scaled=1e-4)

    # 2. `pass_weights="mean"` + `ce_gate="entropy_top20"` matches dense float64 oracle.
    s_mean = LMObjective(loop_m, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB), ema_decay=None,
                         pass_weights="mean")
    d_mean = DistillationObjective(s_mean, t0, alpha=0.03, ce_gate="entropy_top20", additive=True)
    v_mean = nn.unbox(d_mean.init(jax.random.key(12)))
    lv_mean, g_mean = jax.value_and_grad(
        lambda p: d_mean.scalar_loss({**v_mean, "params": p}, batch, step_at(0))[0])(v_mean["params"])
    with jax.enable_x64(new_val=True):
        mask = (jnp.asarray(roles[:, 1:]) == int(Role.ASSISTANT)).astype(jnp.float64)
        mass = jnp.sum(mask)
        lm64, tm64 = loop_m.clone(dtype=jnp.float64), t0.model.clone(dtype=jnp.float64)
        vw = widened(v_mean)
        t_lg = jnp.asarray(tm64.apply(vw[TEACHER], inp, train=False), jnp.float64)

        def _pw_oracle(p):
            h_last, sown = lm64.apply(d_mean.student_variables({**vw, "params": p}), inp, train=True,
                                      mutable=[EXITS], method="hidden_states")
            ex = lm64.exit_passes(sown)
            lgs = [jnp.asarray(lm64.apply(d_mean.student_variables({**vw, "params": p}), st,
                                          method="logits_from_hidden"), jnp.float64)
                   for st in (*ex.states, h_last)]
            ces = [categorical.cross_entropy(lg, tgt) for lg in lgs]
            gate = jax.lax.stop_gradient(_ref_gate_f64(lgs[-1], ces[-1], "entropy_top20"))
            kl = categorical.kl_divergence(lgs[-1], t_lg)
            return jnp.sum(mask * (gate * 0.5 * (ces[0] + ces[1]) + 0.03 * kl)) / mass

        ref_lv, ref_g = jax.value_and_grad(_pw_oracle)(vw["params"])
    assert_rows_near(np.asarray([[float(lv_mean)]]), np.asarray([[float(ref_lv)]]),
                     "pass_weights=mean ce_gate=entropy_top20 loss", scaled=1e-4)
    for a, b in zip(jax.tree.leaves(g_mean), jax.tree.leaves(ref_g), strict=True):
        a2 = np.asarray(a, np.float64).reshape(-1, a.shape[-1] if a.ndim else 1)
        b2 = np.asarray(b, np.float64).reshape(-1, b.shape[-1] if b.ndim else 1)
        assert_rows_near(a2, b2, "pass_weights=mean ce_gate=entropy_top20 grad", scaled=1e-3)

    # 3. `exit_entropy=0.1` + `ce_gate="probability"` gates expected CE while keeping entropy ungated.
    s_exit = LMObjective(exit_m, SEQ, loss_role=Role.ASSISTANT, ema_decay=None, exit_entropy=0.1)
    d_exit = DistillationObjective(s_exit, t0, alpha=0.03, ce_gate="probability", additive=True)
    v_exit = nn.unbox(d_exit.init(jax.random.key(13)))
    lv_exit, g_exit = jax.value_and_grad(
        lambda p: d_exit.scalar_loss({**v_exit, "params": p}, batch, step_at(0))[0])(v_exit["params"])
    with jax.enable_x64(new_val=True):
        em64, tm64 = exit_m.clone(dtype=jnp.float64), t0.model.clone(dtype=jnp.float64)
        vw = widened(v_exit)
        t_lg = jnp.asarray(tm64.apply(vw[TEACHER], inp, train=False), jnp.float64)

        def _exit_oracle(p):
            h_last, sown = em64.apply(d_exit.student_variables({**vw, "params": p}), inp, train=True,
                                      mutable=[EXITS], method="hidden_states")
            ex = em64.exit_passes(sown)
            lgs = [jnp.asarray(em64.apply(d_exit.student_variables({**vw, "params": p}), st,
                                          method="logits_from_hidden"), jnp.float64)
                   for st in (*ex.states, h_last)]
            ces = [categorical.cross_entropy(lg, tgt) for lg in lgs]
            _, expected, ent = exit_objective(ces, ex.logits, 0.1, jnp.float64)
            gate = jax.lax.stop_gradient(_ref_gate_f64(lgs[-1], ces[-1], "probability"))
            kl = categorical.kl_divergence(lgs[-1], t_lg)
            return jnp.sum(mask * (gate * expected - 0.1 * ent + 0.03 * kl)) / mass

        ref_ex_lv, ref_ex_g = jax.value_and_grad(_exit_oracle)(vw["params"])
    assert_rows_near(np.asarray([[float(lv_exit)]]), np.asarray([[float(ref_ex_lv)]]),
                     "exit_entropy ce_gate=probability loss", scaled=1e-4)
    for a, b in zip(jax.tree.leaves(g_exit), jax.tree.leaves(ref_ex_g), strict=True):
        a2 = np.asarray(a, np.float64).reshape(-1, a.shape[-1] if a.ndim else 1)
        b2 = np.asarray(b, np.float64).reshape(-1, b.shape[-1] if b.ndim else 1)
        assert_rows_near(a2, b2, "exit_entropy ce_gate=probability grad", scaled=1e-3)


def test_gated_additive_distillation_and_depth_validation():
    """Additive gated distillation (`entropy_top20`/`entropy_full`/`probability`, `additive=True`) matches
    an independent frozen-gate float64 oracle in tiled and whole-logit heads (including skipped all-masked
    tiles), protects resume records in both directions, preserves auxiliary student losses, and validates
    student-only explicit `val_passes`, standalone `val_primary_pass`, and `warmed_ahead`."""
    from dew.batch import LOOP_PASSES
    from dew.data.chat import Role
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.kernels.options import collecting, shapes_of
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.objectives.lm import Perplexity
    from dew.training.evaluation import Evaluation, warmed_ahead

    arrays, tokens, roles, batch = _assistant_role_batch()

    student_model, teacher_model = models()
    student_vars = tree(arrays, "student/")
    teacher_vars = tree(arrays, "teacher/")

    _check_gated_resume_and_aux(student_model, teacher_model, student_vars, teacher_vars, batch)
    for gate_kind in ("entropy_top20", "entropy_full", "probability"):
        _check_gated_distill_gate(
            student_model, teacher_model, student_vars, teacher_vars, tokens, roles, batch, gate_kind, 0.03,
        )

    rule = ResidualReads(block_size=1, read_at=TimeReads(knots=2), memory_lanes=0, previous_weight=0.25)
    looped_student = student_model.clone(loop=Loop(steps=4, layers=(0, 2), step_norm=False, rule=rule))
    s_loop = LMObjective(
        looped_student, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB),
        ema_decay=None, val_passes=(1, 2, 4), val_primary_pass=2,
    )
    t_loop = LMObjective(teacher_model, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB),
                         ema_decay=None, variables=teacher_vars)
    d_loop = DistillationObjective(
        s_loop, t_loop, alpha=0.5, temperature=1.0, divergence="full",
        ce_gate="entropy_top20", additive=True, student_validation=True,
    )
    v_loop = nn.unbox(d_loop.init(jax.random.key(3)))
    mesh1 = MeshSpec().build(jax.devices()[:1])
    with collecting() as collected:
        warmed_ahead(
            d_loop, shapes_of(v_loop), replayed(lambda _: iter([batch, batch])), mesh1,
            key=shapes_of(jax.random.key(4)), schedule=shapes_of(jnp.int32(0)),
            averaged=None, metrics=(Perplexity(),), loss=True,
        )
    assert collected
    scores = Evaluation.run(
        d_loop, v_loop, replayed(lambda _: iter([batch])),
        key=4, metrics=(Perplexity(),), step=0, mesh=mesh1, split="val", loss=True,
    ).scalars
    want_keys = {
        "val/loss", "val/perplexity",
        "val/pass_1/loss", "val/pass_2/loss", "val/pass_4/loss",
        "val/pass_1/perplexity", "val/pass_2/perplexity", "val/pass_4/perplexity",
    }
    assert want_keys.issubset(scores), sorted(scores)
    assert "val/pass_3/loss" not in scores
    assert float(scores["val/pass_2/loss"]) != float(scores["val/pass_4/loss"])
    assert float(scores["val/pass_2/perplexity"]) != float(scores["val/pass_4/perplexity"])
    sv_loop = d_loop.student_variables(v_loop)
    st_k2, _ = s_loop.validation_loss(sv_loop, {**batch, LOOP_PASSES: jnp.int32(2)}, step_at(0, key=4))
    ce_k2 = float(s_loop.reduce_loss(st_k2)[0])
    np.testing.assert_array_equal(np.asarray(scores["val/loss"], np.float32), np.asarray(ce_k2, np.float32))
    p2_loss = np.asarray(scores["val/pass_2/loss"], np.float32)
    np.testing.assert_array_equal(p2_loss, np.asarray(ce_k2, np.float32))

    s_prim = LMObjective(looped_student, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB),
                         ema_decay=None, val_passes=(), val_primary_pass=2)
    prim_scores = Evaluation.run(
        s_prim, sv_loop, replayed(lambda _: iter([batch])),
        key=4, metrics=(Perplexity(),), step=0, mesh=mesh1, split="val", loss=False,
    ).scalars
    np.testing.assert_array_equal(
        np.asarray(prim_scores["val/perplexity"], np.float32),
        np.asarray(scores["val/pass_2/perplexity"], np.float32),
    )

    # Loss-only validation (`metrics=()`, `evaluate=False`) still emits every requested `val_passes` loss.
    loss_only = Evaluation.run(
        s_loop, sv_loop, replayed(lambda _: iter([batch])),
        key=4, metrics=(), step=0, mesh=mesh1, split="val", loss=True,
    ).scalars
    for k_pass in (1, 2, 4):
        assert f"val/pass_{k_pass}/loss" in loss_only, sorted(loss_only)
    np.testing.assert_array_equal(
        np.asarray(loss_only["val/pass_2/loss"], np.float32), p2_loss)

    _check_mixed_depth_validation(s_loop, s_prim, t_loop, v_loop, batch, mesh1, want_keys)
    _check_fixed_pass_weights_warmup_and_evaluate(student_model, t_loop, batch, mesh1)


def _check_fixed_pass_weights_warmup_and_evaluate(student_model, t_loop, batch, mesh1) -> None:
    """Fixed `pass_weights` vector composes with `val_passes`, `evaluate` honors batch
    `LOOP_PASSES`, and `IndexerTraining('warmup')` honors `val_passes`/`val_primary_pass`."""
    from reference_error import assert_rows_near

    from dew.batch import LOOP_PASSES
    from dew.data.chat import Role
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.objectives.lm import IndexerTraining, Perplexity
    from dew.training.evaluation import Evaluation

    rule = ResidualReads(block_size=1, read_at=TimeReads(knots=2), memory_lanes=0, previous_weight=0.25)
    loop2 = student_model.clone(loop=Loop(steps=2, layers=(0, 2), step_norm=False, exits=True, rule=rule))
    s_fixed = LMObjective(loop2, SEQ, loss_role=Role.ASSISTANT, ema_decay=None,
                          pass_weights=(0.5, 0.5), val_passes=(1, 2), val_primary_pass=1)
    v_fixed = nn.unbox(s_fixed.init(jax.random.key(21)))
    fixed_loss = Evaluation.run(s_fixed, v_fixed, replayed(lambda _: iter([batch])),
                                key=4, metrics=(), step=0, mesh=mesh1, split="val", loss=True).scalars
    fixed_joint = Evaluation.run(s_fixed, v_fixed, replayed(lambda _: iter([batch])),
                                 key=4, metrics=(Perplexity(),), step=0, mesh=mesh1, split="val",
                                 loss=True).scalars
    assert float(fixed_loss["val/pass_1/loss"]) != float(fixed_loss["val/pass_2/loss"])
    np.testing.assert_array_equal(np.asarray(fixed_loss["val/loss"], np.float32),
                                  np.asarray(fixed_loss["val/pass_1/loss"], np.float32))
    np.testing.assert_array_equal(np.asarray(fixed_joint["val/pass_1/loss"], np.float32),
                                  np.asarray(fixed_loss["val/pass_1/loss"], np.float32))
    assert_rows_near(np.asarray([[float(fixed_joint["val/pass_2/perplexity"])]]),
                     np.asarray([[float(np.exp(fixed_joint["val/pass_2/loss"]))]]),
                     "fixed pass_weights val/pass_2 perplexity matches exp(loss)", scaled=1e-5)
    d_fixed = DistillationObjective(s_fixed, t_loop, alpha=0.5, ce_gate="probability", additive=True,
                                    student_validation=False)
    v_df = nn.unbox(d_fixed.init(jax.random.key(22)))
    df_loss = Evaluation.run(d_fixed, v_df, replayed(lambda _: iter([batch])),
                             key=4, metrics=(), step=0, mesh=mesh1, split="val", loss=True).scalars
    assert float(df_loss["val/pass_1/loss"]) != float(df_loss["val/pass_2/loss"])

    # `evaluate` preserves explicit `LOOP_PASSES` from the batch.
    s_plain = LMObjective(loop2, SEQ, loss_role=Role.ASSISTANT, ema_decay=None)
    eval_k1 = s_plain.evaluate(v_fixed, {**batch, LOOP_PASSES: jnp.int32(1)}, step_at(0, key=4))
    eval_k2 = s_plain.evaluate(v_fixed, {**batch, LOOP_PASSES: jnp.int32(2)}, step_at(0, key=4))
    ppl = Perplexity()
    ppl_k1 = ppl.finalize(ppl(eval_k1, batch))
    ppl_k2 = ppl.finalize(ppl(eval_k2, batch))
    assert ppl_k1 != ppl_k2
    assert_rows_near(np.asarray([[ppl_k1]]), np.asarray([[float(fixed_joint["val/pass_1/perplexity"])]]),
                     "evaluate LOOP_PASSES=1 perplexity matches val/pass_1", scaled=1e-5)

    # `IndexerTraining("warmup")` honors `val_passes` / `val_primary_pass` across loss-only and joint eval.
    mla_loop = CausalTransformer(
        vocab_size=VOCAB, emb_features=32, num_layers=2, num_heads=2, head_dim=16, mlp_features=64,
        max_seq_len=SEQ, loop=Loop(steps=2, layers=(0, 2), step_norm=False, rule=rule),
        mixer={"class": "mla", "fields": {
            "q_lora_rank": 8, "kv_lora_rank": 8, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8,
            "v_head_dim": 8, "index_topk": None, "index_n_heads": 2, "index_head_dim": 16}},
    )
    s_warm = LMObjective(mla_loop, SEQ, ema_decay=None, indexer=IndexerTraining("warmup"),
                         val_passes=(1, 2), val_primary_pass=1)
    v_warm = nn.unbox(s_warm.init(jax.random.key(23)))
    text_batch = {TEXT_KEY: batch[TEXT_KEY]}
    warm_loss = Evaluation.run(s_warm, v_warm, replayed(lambda _: iter([text_batch])),
                               key=4, metrics=(), step=0, mesh=mesh1, split="val", loss=True).scalars
    warm_joint = Evaluation.run(s_warm, v_warm, replayed(lambda _: iter([text_batch])),
                                key=4, metrics=(Perplexity(),), step=0, mesh=mesh1, split="val",
                                loss=True).scalars
    w_k1 = float(s_warm.reduce_loss(
        s_warm.validation_loss(v_warm, {**text_batch, LOOP_PASSES: jnp.int32(1)}, step_at(0, key=4))[0])[0])
    w_k2 = float(s_warm.reduce_loss(
        s_warm.validation_loss(v_warm, {**text_batch, LOOP_PASSES: jnp.int32(2)}, step_at(0, key=4))[0])[0])
    assert w_k1 != w_k2
    for res in (warm_loss, warm_joint):
        assert_rows_near(np.asarray([[float(res["val/loss"])]]), np.asarray([[w_k1]]),
                         "warmup val/loss matches pass 1", scaled=1e-5)
        assert_rows_near(np.asarray([[float(res["val/pass_1/loss"])]]), np.asarray([[w_k1]]),
                         "warmup val/pass_1/loss", scaled=1e-5)
        assert_rows_near(np.asarray([[float(res["val/pass_2/loss"])]]), np.asarray([[w_k2]]),
                         "warmup val/pass_2/loss", scaled=1e-5)
    assert float(warm_joint["val/pass_1/perplexity"]) != float(warm_joint["val/pass_2/perplexity"])


def _check_mixed_depth_validation(s_loop, s_prim, t_loop, v_loop, batch, mesh1, want_keys) -> None:
    """Default mixed validation (`student_validation=False`) uses `val_primary_pass`, emits per-pass
    losses in both loss-only and metric+loss modes, and warms ahead abstractly with zero host allocation."""
    from dew.batch import LOOP_PASSES
    from dew.nn.kernels.options import collecting, shapes_of
    from dew.objectives.lm import Perplexity
    from dew.training.evaluation import Evaluation, warmed_ahead

    d_mixed = DistillationObjective(
        s_loop, t_loop, alpha=0.5, temperature=1.0, divergence="full",
        ce_gate="entropy_top20", additive=True, student_validation=False,
    )
    mixed_k2, _ = d_mixed.validation_loss(v_loop, {**batch, LOOP_PASSES: jnp.int32(2)}, step_at(0, key=4))
    mixed_default, _ = d_mixed.validation_loss(v_loop, batch, step_at(0, key=4))
    mixed_k2_val = np.asarray(d_mixed.reduce_loss(mixed_k2)[0], np.float32)
    np.testing.assert_array_equal(
        np.asarray(d_mixed.reduce_loss(mixed_default)[0], np.float32), mixed_k2_val)
    with collecting() as mixed_collected:
        warmed_ahead(
            d_mixed, shapes_of(v_loop), replayed(lambda _: iter([batch, batch])), mesh1,
            key=shapes_of(jax.random.key(4)), schedule=shapes_of(jnp.int32(0)),
            averaged=None, metrics=(), loss=True,
        )
    assert mixed_collected
    mixed_loss_only = Evaluation.run(
        d_mixed, v_loop, replayed(lambda _: iter([batch])),
        key=4, metrics=(), step=0, mesh=mesh1, split="val", loss=True,
    ).scalars
    for k_pass in (1, 2, 4):
        assert f"val/pass_{k_pass}/loss" in mixed_loss_only, sorted(mixed_loss_only)
    np.testing.assert_array_equal(
        np.asarray(mixed_loss_only["val/pass_2/loss"], np.float32), mixed_k2_val)
    assert float(mixed_loss_only["val/pass_2/loss"]) != float(mixed_loss_only["val/pass_4/loss"])
    mixed_with_ppl = Evaluation.run(
        d_mixed, v_loop, replayed(lambda _: iter([batch])),
        key=4, metrics=(Perplexity(),), step=0, mesh=mesh1, split="val", loss=True,
    ).scalars
    assert want_keys.issubset(mixed_with_ppl), sorted(mixed_with_ppl)
    np.testing.assert_array_equal(
        np.asarray(mixed_with_ppl["val/pass_2/loss"], np.float32), mixed_k2_val)
    d_mixed_prim = DistillationObjective(
        s_prim, t_loop, alpha=0.5, temperature=1.0, divergence="full",
        ce_gate="entropy_top20", additive=True, student_validation=False,
    )
    with collecting() as prim_collected:
        warmed_ahead(
            d_mixed_prim, shapes_of(v_loop), replayed(lambda _: iter([batch, batch])), mesh1,
            key=shapes_of(jax.random.key(4)), schedule=shapes_of(jnp.int32(0)),
            averaged=None, metrics=(), loss=True,
        )
    assert prim_collected


@pytest.mark.mesh(devices=2)
def test_gated_tiled_distillation_matches_unsharded_on_fsdp_mesh():
    """Sharded 2-device FSDP tiled `head_distillation` with `ce_gate='entropy_top20'` matches unsharded
    execution (verifying `_sharded_head`'s 4-output reference spec and skipped all-masked tile)."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.data.chat import Role
    from dew.nn import categorical

    arrays, tokens, roles, batch = _assistant_role_batch()

    student_model, teacher_model = models()
    s_sh = LMObjective(student_model, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB),
                       ema_decay=None, variables=tree(arrays, "student/"))
    t_sh = LMObjective(teacher_model, SEQ, loss_role=Role.ASSISTANT, head_tile=(4, VOCAB),
                       ema_decay=None, variables=tree(arrays, "teacher/"))
    lam = 0.03
    obj = DistillationObjective(
        s_sh, t_sh, alpha=lam, temperature=1.0, divergence="full",
        ce_gate="entropy_top20", additive=True,
    )
    base_vars = nn.unbox(obj.init(jax.random.key(0)))
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])

    s64 = student_model.clone(dtype=jnp.float64)
    t64 = teacher_model.clone(dtype=jnp.float64)
    placed_batch = jax.device_put(batch, NamedSharding(mesh, P("fsdp")))
    eval_jitted = jax.jit(functools.partial(_eval_loss_and_grads, obj))

    @as_given
    def _sharded(variables):
        placed_vars = jax.device_put(variables, NamedSharding(mesh, P()))
        with jax.set_mesh(mesh):
            return eval_jitted(placed_vars, placed_batch)

    def _alone(variables):
        return eval_jitted(variables, batch)

    @jax.jit
    def _truth_f64(variables):
        inp, tgt = tokens[:, :-1], tokens[:, 1:]
        mask = (jnp.asarray(roles[:, 1:]) == int(Role.ASSISTANT)).astype(jnp.float64)
        t_logits = jnp.asarray(t64.apply(variables[TEACHER], inp, train=False), jnp.float64)
        s_logits0 = jnp.asarray(
            s64.apply(obj.student_variables(variables), inp, train=True), jnp.float64)
        w_frozen = jax.lax.stop_gradient(
            _ref_gate_f64(s_logits0, categorical.cross_entropy(s_logits0, tgt), "entropy_top20"))
        mass = jnp.sum(mask)

        def loss_fn(p):
            s_logits = jnp.asarray(
                s64.apply(obj.student_variables({**variables, "params": p}), inp, train=True), jnp.float64)
            ce = categorical.cross_entropy(s_logits, tgt)
            kl = categorical.kl_divergence(s_logits, t_logits)
            return jnp.sum(mask * (w_frozen * ce + lam * kl)) / mass

        val, grads = jax.value_and_grad(loss_fn)(variables["params"])
        return (val, *jax.tree.leaves(grads))

    @as_given
    def _truth(variables):
        with jax.enable_x64(new_val=True):
            return _truth_f64(widened(variables))

    assert_as_exact(_sharded, as_given(_alone), drawn_parameters(base_vars),
                    "sharded gated additive distillation", seeds=DISTILLATION_SEEDS["gradient"],
                    truth_fn=_truth)


def _dense_distill_oracle(hidden, table, ref_in, ref_tbl, targets, weights, kept,
                          vocab: int, gate: str, temp: float, excl, *, wide: bool):
    """Independent dense student/teacher logit oracle masking `excl` columns directly."""
    import contextlib

    from dew.nn import categorical

    ctx = jax.enable_x64(new_val=True) if wide else contextlib.nullcontext()
    with ctx:
        dt = jnp.float64 if wide else jnp.float32
        h_in, w_in = hidden.astype(dt), table.astype(dt)
        rh_in, rw_in = ref_in.astype(dt), ref_tbl.astype(dt)
        wts = weights.astype(dt)
        cols = jnp.arange(vocab, dtype=jnp.int32)

        def _loss(x, y):
            s_lg = jnp.einsum("bsd,vd->bsv", x, y, precision=jax.lax.Precision.HIGHEST)
            t_lg = jnp.einsum("bsd,vd->bsv", rh_in, rw_in, precision=jax.lax.Precision.HIGHEST)
            if excl is not None:
                s_lg = jnp.where(cols == excl, jnp.asarray(-jnp.inf, dt), s_lg)
                t_lg = jnp.where(cols == excl, jnp.asarray(-jnp.inf, dt), t_lg)
            t_fin = kept & jnp.all(
                jnp.isfinite(t_lg) if excl is None else jnp.where(
                    cols == excl, jnp.ones((), bool), jnp.isfinite(t_lg)),
                axis=-1)
            t_safe = jnp.where(jnp.isfinite(t_lg), t_lg, jnp.zeros((), dt))
            if excl is not None:
                t_safe = jnp.where(cols == excl, jnp.asarray(-jnp.inf, dt), t_safe)
            losses = categorical.cross_entropy(s_lg, targets)
            log_z = jax.nn.logsumexp(s_lg, axis=-1)
            div = categorical.kl_divergence(
                s_lg / dt(temp), t_safe / dt(temp),
                where=None if excl is None else (cols != excl))
            g_val = (jnp.ones_like(losses) if gate == "none"
                     else jax.lax.stop_gradient(_ref_gate_f64(s_lg, losses, gate).astype(dt)))
            total = jnp.sum(wts * (g_val * losses + dt(0.05) * log_z**2
                                   + dt(0.2) * jnp.where(t_fin, div, jnp.zeros((), dt))))
            return total, (losses, log_z, div, t_fin, g_val)

        (_, aux), grads = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(h_in, w_in)
        losses, log_z, div, fin, g_val = aux
        return (losses[:, 2:], log_z[:, 2:], jnp.where(fin[:, 2:], div[:, 2:], 0.0),
                g_val[:, 2:], *grads), fin


def test_vocab_tiled_distillation_and_expert_axis_head_gather():
    """Vocab-tiled `head_distillation` matches an independent dense logit oracle across all gates, non-unit
    temperature, excluded tail column, and nonfinite teacher rows, and skips zero-weight prompt slices and
    CE-only teacher backward matmuls."""
    from dew.nn import programs as _programs
    from dew.nn.protocols import OutputTable
    from dew.objectives.lm import chunked

    key = jax.random.key(77)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    rows, pos, s_dim, t_dim, vocab = 4, 6, 8, 13, 37
    h = jax.random.normal(k1, (rows, pos, s_dim), jnp.float32) * 0.4
    w = jax.random.normal(k2, (vocab, s_dim), jnp.float32) * 0.4
    ref_h = jax.random.normal(k3, (rows, pos, t_dim), jnp.float32) * 0.4
    ref_w = jax.random.normal(k4, (vocab, t_dim), jnp.float32) * 0.4
    targets = jnp.asarray([[0, 5, 17, 29, 35, 2], [11, 22, 33, 4, 15, 26],
                           [3, 9, 14, 21, 28, 34], [7, 13, 19, 25, 31, 1]], jnp.int32)
    weights = jnp.broadcast_to(jnp.asarray([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0]], jnp.float32), (rows, pos))
    kept = jnp.ones((rows, pos), bool).at[0, 3].set(False)
    ref_h_nan = ref_h.at[1, 4, 0].set(jnp.nan)

    def _run_case(hidden, table, ref_in, ref_tbl, tile, gate, temp, excl):
        ht = OutputTable(table, vocab_major=True, precision=jax.lax.Precision.HIGHEST)
        rt = OutputTable(ref_tbl, vocab_major=True, precision=jax.lax.Precision.HIGHEST)
        (losses, _, log_z), dist = chunked.head_distillation(
            hidden, ht, targets, weights, ref_in, rt, kept, temp,
            tile=tile, predict=True, excluded=excl, gate=gate)
        g_val = jnp.ones_like(losses) if dist.gate is None else dist.gate
        total = jnp.sum(weights * (g_val * losses + 0.05 * log_z**2 + 0.2 * jnp.where(
            dist.finite, dist.divergence, 0.0)))
        return total, (losses, log_z, dist.divergence, dist.finite, g_val)

    for gate in ("none", "probability", "entropy_top20", "entropy_full"):
        for temp, excl in ((1.0, None), (1.7, None), (1.0, vocab - 1)):
            def _eval(hidden, table, *, _tile, _gate=gate, _temp=temp, _excl=excl):
                (_, aux), grads = jax.value_and_grad(
                    _run_case, argnums=(0, 1), has_aux=True)(
                    hidden, table, ref_h_nan, ref_w, _tile, _gate, _temp, _excl)
                losses, log_z, div, fin, g_val = aux
                return (losses[:, 2:], log_z[:, 2:], jnp.where(fin[:, 2:], div[:, 2:], 0.0),
                        g_val[:, 2:], *grads), (losses[:, :2], fin)

            def _ref(hidden, table, *, _gate=gate, _temp=temp, _excl=excl, _wide: bool = False):
                return _dense_distill_oracle(
                    hidden, table, ref_h_nan, ref_w, targets, weights, kept, vocab,
                    _gate, _temp, _excl, wide=_wide)[0]

            def _draw(seed):
                dk1, dk2 = jax.random.split(jax.random.key(seed + 100))
                return (h * (1.0 + 0.05 * jax.random.normal(dk1, h.shape, h.dtype)),
                        w * (1.0 + 0.05 * jax.random.normal(dk2, w.shape, w.dtype)))

            tiled_out, (skip_loss, fin_t) = _eval(h, w, _tile=(8, 12))
            oracle_out, fin_o = _dense_distill_oracle(
                h, w, ref_h_nan, ref_w, targets, weights, kept, vocab, gate, temp, excl, wide=False)
            np.testing.assert_array_equal(np.asarray(skip_loss), np.zeros_like(np.asarray(skip_loss)))
            np.testing.assert_array_equal(np.asarray(fin_t), np.asarray(fin_o))
            eval_tiled = jax.jit(lambda x, y, _e=_eval: _e(x, y, _tile=(8, 12))[0])
            ref_narrow = jax.jit(lambda x, y, _r=_ref: _r(x, y, _wide=False))
            ref_wide = jax.jit(lambda x, y, _r=_ref: _r(x, y, _wide=True))
            assert_as_exact(
                as_given(eval_tiled),
                as_given(ref_narrow),
                _draw,
                f"vocab-tiled distillation gate={gate} temp={temp} excl={excl}",
                seeds=8,
                truth_fn=as_given(ref_wide),
            )
            assert all(np.all(np.isfinite(np.asarray(x))) for x in tiled_out)
            assert all(np.all(np.isfinite(np.asarray(x))) for x in oracle_out)

    # Confirm `excluded` masking non-vacuously changes losses, KL, and gradients vs unmasked.
    out_none = _eval(h, w, _tile=(8, 12), _gate="none", _temp=1.0, _excl=None)[0]
    out_excl = _eval(h, w, _tile=(8, 12), _gate="none", _temp=1.0, _excl=vocab - 1)[0]
    assert not np.array_equal(np.asarray(out_none[0]), np.asarray(out_excl[0]))
    assert not np.array_equal(np.asarray(out_none[2]), np.asarray(out_excl[2]))
    assert not np.array_equal(np.asarray(out_none[4]), np.asarray(out_excl[4]))

    def ce_only(hidden, table):
        ht = OutputTable(table, vocab_major=True, precision=jax.lax.Precision.HIGHEST)
        rt = OutputTable(ref_w, vocab_major=True, precision=jax.lax.Precision.HIGHEST)
        (losses, _, _), _ = chunked.head_distillation(
            hidden, ht, targets, weights, ref_h, rt, kept, 1.0,
            tile=(4, 12), predict=False, gate="none")
        return jnp.sum(weights * losses)

    _, ce_pull = jax.vjp(ce_only, h, w)
    bwd_jaxpr = jax.make_jaxpr(ce_pull)(jnp.ones((), jnp.float32))
    from jax.core import ShapedArray

    for eqn in _programs.equations(bwd_jaxpr.jaxpr):
        if eqn.primitive.name == "dot_general":
            for v in eqn.invars:
                if isinstance(v.aval, ShapedArray):
                    assert t_dim not in v.aval.shape, (eqn, [
                        x.aval.shape for x in eqn.invars if isinstance(x.aval, ShapedArray)])

    _check_vocab_tiled_jvp_and_token_tile(_run_case, h, w, ref_h_nan, ref_w, rows, pos, vocab)


def _check_vocab_tiled_jvp_and_token_tile(run_case, h, w, ref_h_nan, ref_w, rows: int, pos: int,
                                          vocab: int) -> None:
    """Forward-mode JVP and `rows > tile[0]` strictly obey `(token_tile, vocab_tile)` without materializing
    full `[..., vocab]` logits."""
    import contextlib

    from reference_error import dew_path

    from dew.nn import programs as _programs

    dh = jax.random.normal(jax.random.key(91), h.shape, h.dtype) * 0.1
    dw = jax.random.normal(jax.random.key(92), w.shape, w.dtype) * 0.1

    def jvp_case(hidden, table, *, tile, wide: bool = False):
        ctx = jax.enable_x64(new_val=True) if wide else contextlib.nullcontext()
        with ctx:
            dt = jnp.float64 if wide else hidden.dtype

            def terms_fn(x, y):
                _, (losses, log_z, div, fin, _) = run_case(
                    x, y, ref_h_nan.astype(dt), ref_w.astype(dt), tile, "entropy_top20", 1.5, None)
                return losses[:, 2:], log_z[:, 2:], jnp.where(fin[:, 2:], div[:, 2:], 0.0)

            primals, tangents = jax.jvp(
                terms_fn, (hidden.astype(dt), table.astype(dt)), (dh.astype(dt), dw.astype(dt)))
            return (*primals, *tangents)

    jvp_tiled = jvp_case(h, w, tile=(3, 12))
    jvp_small_fn = jax.jit(lambda x, y: jvp_case(x, y, tile=(3, 12)))
    jvp_ref_fn = jax.jit(lambda x, y: jvp_case(x, y, tile=(rows * pos, vocab)))
    jvp_wide_fn = jax.jit(lambda x, y: jvp_case(x, y, tile=(rows * pos, vocab), wide=True))
    assert_as_exact(
        as_given(jvp_small_fn),
        dew_path(as_given(jvp_ref_fn)),
        lambda seed: (jax.random.normal(jax.random.key(seed + 300), h.shape, h.dtype) * 0.5,
                      jax.random.normal(jax.random.key(seed + 301), w.shape, w.dtype) * 0.5),
        "vocab-tiled JVP with rows > token_tile", seeds=16,
        truth_fn=as_given(jvp_wide_fn),
    )
    assert np.all(np.isfinite(np.asarray(jvp_tiled[1])))
    from jax.core import ShapedArray

    jvp_jaxpr = jax.make_jaxpr(lambda x, y: jvp_case(x, y, tile=(3, 12)))(h, w).jaxpr
    for eqn in _programs.equations(jvp_jaxpr):
        if eqn.primitive.name == "dot_general":
            out_aval = eqn.outvars[0].aval
            assert isinstance(out_aval, ShapedArray)
            out_shape = out_aval.shape
            assert vocab not in out_shape, (eqn, out_shape)
            assert out_shape[0] <= 3 and out_shape[1] <= 12, (eqn, out_shape)


@pytest.mark.mesh(devices=2)
def test_expert_axis_distillation_gathers_sharded_tables_in_bf16():
    """On an expert-sharded mesh (`fsdp=1, expert=2`), `_sharded_head` keeps both tables vocab-sharded when
    exchanging states is cheaper (short-token regime) and gathers bf16 tables when tokens dominate, plus
    compiles cleanly for Blackwell `sm103` with narrow collectives and zero full-vocab logits."""
    objective, params, batch = mesh_distillation(tied=False)
    mesh = MeshSpec(expert=2).build(jax.devices()[:2])
    bf16, fp32 = jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)

    # 1. Short-token regime (`state_bytes < table_bytes`): tables stay vocab-sharded (zero table gather).
    with jax.default_matmul_precision("default"), jax.set_mesh(mesh):
        short_placed = _placed_axis_tree(params, batch, mesh, "expert")
        traced_short = jax.make_jaxpr(functools.partial(student_gradient, objective))(*short_placed)
        sh_g = jax.jit(functools.partial(student_gradient, objective))(*short_placed)
    ref_g = jax.jit(functools.partial(student_gradient, objective))(params, batch)
    assert collected_dtypes(traced_short.jaxpr, "all_gather", 64 * 32 // 2) == set()
    assert collected_dtypes(traced_short.jaxpr, "reduce_scatter", 64 * 32 // 2) == set()
    from reference_error import assert_rows_near

    for a, b in zip(jax.tree.leaves(sh_g), jax.tree.leaves(ref_g), strict=True):
        arr_a, arr_b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        a2 = arr_a.reshape(-1, arr_a.shape[-1]) if arr_a.ndim else arr_a.reshape(1, 1)
        b2 = arr_b.reshape(-1, arr_b.shape[-1]) if arr_b.ndim else arr_b.reshape(1, 1)
        assert_rows_near(a2, b2, "vocab-split short-token distillation grad", scaled=1e-2)

    # 2. Long-token regime (`state_bytes >= table_bytes`): gathers bf16 tables and reduce-scatters fp32.
    long_tokens = jnp.tile(batch[TEXT_KEY], (4, 1))
    long_batch = {TEXT_KEY: long_tokens}
    with jax.default_matmul_precision("default"), jax.set_mesh(mesh):
        traced_long = jax.make_jaxpr(functools.partial(student_gradient, objective))(
            *_placed_axis_tree(params, long_batch, mesh, "expert"))
    for size in (64 * 32 // 2, 64 * 48 // 2):
        gathered = collected_dtypes(traced_long.jaxpr, "all_gather", size)
        assert bf16 in gathered and gathered <= {bf16, fp32}, (size, gathered)
    assert collected_dtypes(traced_long.jaxpr, "reduce_scatter", 64 * 32 // 2) == {fp32}

    # 3. Sharded JVP (`pmax` detached), softcap grad parity, and multi-tile streamed FSDP parity.
    _check_sharded_jvp_and_softcap_grad(mesh)
    _check_streamed_fsdp_multi_tile_parity(MeshSpec(fsdp=2).build(jax.devices()[:2]))
    # 4. Off-GPU Blackwell `sm103` compiled HLO verification for BOTH long-token gather and short-token split.
    _check_sm103_distillation_hlo(batch, long_batch)


def _check_streamed_fsdp_multi_tile_parity(fsdp_mesh) -> None:
    """Long-token streamed FSDP table collectives (`tile[1] < vocab`) match unsharded outputs, argmax,
    excluded-column masking, column/softcap/table gradients, and JVP with zero full-table collectives."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.nn.protocols import OutputTable
    from dew.objectives.lm.chunked import head_distillation

    rows, pos, vocab, d_s, d_t = 8, 8, 32, 16, 24
    k = jax.random.key(601)
    h = jax.random.normal(jax.random.fold_in(k, 1), (rows, pos, d_s), jnp.bfloat16) * jnp.bfloat16(0.2)
    w = jax.random.normal(jax.random.fold_in(k, 2), (vocab, d_s), jnp.float32) * 0.2
    sc = 1.0 + 0.1 * jax.random.normal(jax.random.fold_in(k, 3), (vocab,), jnp.float32)
    bs = 0.1 * jax.random.normal(jax.random.fold_in(k, 4), (vocab,), jnp.float32)
    rh = jax.random.normal(jax.random.fold_in(k, 5), (rows, pos, d_t), jnp.bfloat16) * jnp.bfloat16(0.2)
    rw = jax.random.normal(jax.random.fold_in(k, 6), (vocab, d_t), jnp.float32) * 0.2
    tgt = jax.random.randint(jax.random.fold_in(k, 7), (rows, pos), 0, vocab - 1, jnp.int32)
    wts = jnp.ones((rows, pos), jnp.float32).at[:, :2].set(0.0)
    kept = jnp.ones((rows, pos), jnp.bool_).at[0, 3].set(False)
    cap = jnp.float32(15.0)
    excl = vocab - 1

    def core(x, tbl, scale, bias, c, ref_h, ref_w, labels, weights, mask):
        ht = OutputTable(tbl, vocab_major=True, scale=scale, bias=bias, softcap=c)
        rt = OutputTable(ref_w, vocab_major=True)
        (losses, top, log_z), dist = head_distillation(
            x, ht, labels, weights, ref_h, rt, mask, 1.4, tile=(4, 8), predict=True, excluded=excl,
            gate="entropy_top20")
        assert top is not None and dist.gate is not None
        total = jnp.sum(weights * (dist.gate * losses + 0.05 * log_z**2 + 0.2 * dist.divergence))
        return total, (losses, top, log_z, dist.divergence, dist.finite)

    def run_vg(x, tbl, scale, bias, c, ref_h, ref_w, labels, weights, mask):
        return jax.value_and_grad(core, argnums=(0, 1, 2, 3, 4), has_aux=True)(
            x, tbl, scale, bias, c, ref_h, ref_w, labels, weights, mask)

    (ref_val, ref_aux), ref_grads = jax.jit(run_vg)(h, w, sc, bs, cap, rh, rw, tgt, wts, kept)
    p_row = NamedSharding(fsdp_mesh, P("fsdp"))
    p_v = NamedSharding(fsdp_mesh, P("fsdp", None))
    p_rep = NamedSharding(fsdp_mesh, P())
    sh_args = (jax.device_put(h, p_row), jax.device_put(w, p_v), jax.device_put(sc, p_row),
               jax.device_put(bs, p_row), jax.device_put(cap, p_rep), jax.device_put(rh, p_row),
               jax.device_put(rw, p_v), jax.device_put(tgt, p_row), jax.device_put(wts, p_row),
               jax.device_put(kept, p_row))
    with jax.default_matmul_precision("default"), jax.set_mesh(fsdp_mesh):
        traced = jax.make_jaxpr(run_vg)(*sh_args).jaxpr
        # Every table collective is strictly tile-bounded (`4 * d_s`, `4 * d_t`), never full shard (`16 * d`).
        assert collected_dtypes(traced, "all_gather", 16 * d_s) == set()
        assert collected_dtypes(traced, "all_gather", 16 * d_t) == set()
        assert collected_dtypes(traced, "reduce_scatter", 16 * d_s) == set()
        assert jnp.dtype(jnp.bfloat16) in collected_dtypes(traced, "all_gather", 4 * d_s)
        assert jnp.dtype(jnp.bfloat16) in collected_dtypes(traced, "all_gather", 4 * d_t)
        assert collected_dtypes(traced, "reduce_scatter", 4 * d_s) == {jnp.dtype(jnp.float32)}
        (sh_val, sh_aux), sh_grads = jax.jit(run_vg)(*sh_args)
    assert_rows_near(np.asarray([[float(sh_val)]]), np.asarray([[float(ref_val)]]),
                     "streamed fsdp multi-tile val", scaled=1e-4)
    np.testing.assert_array_equal(np.asarray(sh_aux[1]), np.asarray(ref_aux[1]))
    np.testing.assert_array_equal(np.asarray(sh_aux[4]), np.asarray(ref_aux[4]))
    for a, b in zip(sh_grads, ref_grads, strict=True):
        a2 = np.asarray(a, np.float64).reshape(-1, a.shape[-1] if a.ndim else 1)
        b2 = np.asarray(b, np.float64).reshape(-1, b.shape[-1] if b.ndim else 1)
        assert_rows_near(a2, b2, "streamed fsdp multi-tile grad", scaled=1e-2)


def _check_sharded_jvp_and_softcap_grad(mesh) -> None:
    """Verify vocab-group sharded JVP (`pmax` shift detachment) and softcap `d_cap` match unsharded."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.nn.protocols import OutputTable
    from dew.objectives.lm.chunked import head_distillation

    rows, pos, vocab, d_s, d_t = 2, 4, 32, 16, 24
    k = jax.random.key(501)
    h = jax.random.normal(jax.random.fold_in(k, 1), (rows, pos, d_s), jnp.float32) * 0.2
    w = jax.random.normal(jax.random.fold_in(k, 2), (vocab, d_s), jnp.float32) * 0.2
    rh = jax.random.normal(jax.random.fold_in(k, 3), (rows, pos, d_t), jnp.float32) * 0.2
    rw = jax.random.normal(jax.random.fold_in(k, 4), (vocab, d_t), jnp.float32) * 0.2
    tgt = jax.random.randint(jax.random.fold_in(k, 5), (rows, pos), 0, vocab, jnp.int32)
    wts = jnp.ones((rows, pos), jnp.float32)
    kept = jnp.ones((rows, pos), jnp.bool_)
    cap = jnp.float32(15.0)

    def core(x, tbl, c, ref_h, ref_w, labels, weights, mask):
        (losses, _, _), dist = head_distillation(
            x, OutputTable(tbl, vocab_major=True, softcap=c), labels, weights,
            ref_h, OutputTable(ref_w, vocab_major=True), mask, 1.5, tile=(4, 8), predict=False)
        return jnp.sum(losses + dist.divergence)

    p_row = NamedSharding(mesh, P("expert"))
    p_v = NamedSharding(mesh, P("expert", None))
    p_rep = NamedSharding(mesh, P())
    sh_fixed = (jax.device_put(rh, p_row), jax.device_put(rw, p_v), jax.device_put(tgt, p_row),
                jax.device_put(wts, p_row), jax.device_put(kept, p_row))
    dh = jax.random.normal(jax.random.fold_in(k, 6), h.shape, jnp.float32) * 0.1
    dw = jax.random.normal(jax.random.fold_in(k, 7), w.shape, jnp.float32) * 0.1
    dc = jnp.float32(0.1)
    _, jvp_ref = jax.jvp(lambda x, tbl, c: core(x, tbl, c, rh, rw, tgt, wts, kept),
                         (h, w, cap), (dh, dw, dc))
    with jax.set_mesh(mesh):
        sh_args = (jax.device_put(h, p_row), jax.device_put(w, p_v), jax.device_put(cap, p_rep),
                   jax.device_put(dh, p_row), jax.device_put(dw, p_v), jax.device_put(dc, p_rep),
                   *sh_fixed)

        def sh_jvp(x, tbl, c, dx, dtbl, dc_, ref_h, ref_w, labels, weights, mask):
            return jax.jvp(lambda a, b, g: core(a, b, g, ref_h, ref_w, labels, weights, mask),
                           (x, tbl, c), (dx, dtbl, dc_))[1]

        traced_jvp = jax.make_jaxpr(sh_jvp)(*sh_args).jaxpr
        assert collected_dtypes(traced_jvp, "all_gather", vocab * d_s // 2) == set()
        jvp_sh = jax.jit(sh_jvp)(*sh_args)
        dcap_sh = jax.jit(lambda x, tbl, c, *fx: jax.grad(lambda g: core(x, tbl, g, *fx))(c))(
            jax.device_put(h, p_row), jax.device_put(w, p_v), jax.device_put(cap, p_rep), *sh_fixed)
    assert_rows_near(np.asarray([[float(jvp_sh)]]), np.asarray([[float(jvp_ref)]]),
                     "vocab-sharded distillation JVP", scaled=1e-4)
    dcap_ref = jax.grad(lambda g: core(h, w, g, rh, rw, tgt, wts, kept))(cap)
    assert_rows_near(np.asarray([[float(dcap_sh)]]), np.asarray([[float(dcap_ref)]]),
                     "vocab-sharded softcap d_cap", scaled=1e-4)


def _check_sm103_distillation_hlo(short_batch, long_batch) -> None:
    """Verify compiled Blackwell `sm103` HLO for both long-token BF16 table gather and short-token
    vocab-split state exchange (tiled contractions active, zero full-vocab logits, bounded scratch)."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.nn.kernels import generation
    from dew.telemetry.instrumentation import hlo_instructions

    sm103_devs = generation.compile_only_gpus("sm103", 2)
    vocab_hlo = 80
    hlo_obj = DistillationObjective(
        LMObjective(CausalTransformer(vocab_size=vocab_hlo, emb_features=32, num_layers=2, num_heads=2,
                                      mlp_features=64, max_seq_len=16, tie_embeddings=False,
                                      dtype=jnp.bfloat16), 8, ema_decay=None),
        LMObjective(CausalTransformer(vocab_size=vocab_hlo, emb_features=48, num_layers=2, num_heads=2,
                                      mlp_features=96, max_seq_len=16, tie_embeddings=False,
                                      dtype=jnp.bfloat16), 8, ema_decay=None),
    )
    assert hlo_obj.tile_head((4, 20)) is not None
    hlo_params = nn.unbox(hlo_obj.init(jax.random.key(2)))

    def compile_on(obj, mesh, axis: str, b):
        def _spec(a):
            if a.ndim == 2 and a.shape[1] == vocab_hlo:
                return P(None, axis)
            return P(axis) if a.ndim >= 2 and a.shape[0] % 2 == 0 else P()

        abs_p = jax.tree.map(
            lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=NamedSharding(mesh, _spec(a))),
            hlo_params)
        abs_b = jax.tree.map(
            lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=NamedSharding(mesh, P(axis))), b)
        with jax.default_matmul_precision("default"), generation.assumed("sm103"), jax.set_mesh(mesh):
            return jax.jit(functools.partial(student_gradient, obj)).lower(abs_p, abs_b).compile()

    def assert_tiled_contractions(instrs, forbidden_vocab: set[int]):
        distill_ops = [
            (n, i.op, i.dims) for n, i in instrs.items()
            if (i.op == "dot" or "dot" in i.fused
                or (i.op == "custom-call" and i.flops is not None and i.flops > 0))
            and any("distill_tiled" in t for t in i.traced)
            and i.dims
        ]
        assert distill_ops, "expected traced distill_tiled contractions in compiled sm103 HLO"
        assert any(20 in dims and any(d <= 4 for d in dims) for _, _, dims in distill_ops), distill_ops
        bad = [(n, op, dims) for n, op, dims in distill_ops if forbidden_vocab.intersection(dims)]
        assert not bad, bad

    # Long-token streamed table-gather regime on `fsdp=2`: every table collective and scratch allocation
    # inside `distill_tiled` stays strictly tile-bounded (`vocab_tile=20`), never full-vocab (`80`).
    fsdp_mesh = MeshSpec(fsdp=2).build(sm103_devs)
    wide_long = {TEXT_KEY: jnp.tile(long_batch[TEXT_KEY], (2, 1))}
    c_long = compile_on(hlo_obj, fsdp_mesh, "fsdp", wide_long)
    in_long = hlo_instructions(c_long)
    ag_long = [
        (el, tuple(shape)) for i in in_long.values()
        if i.op in ("all-gather", "all-gather-done") and any("distill_tiled" in t for t in i.traced)
        for el, shape in zip(i.arrays, i.shapes, strict=True)
    ]
    rs_long = [
        (el, tuple(shape)) for i in in_long.values()
        if i.op in ("reduce-scatter", "reduce-scatter-done") and any("distill_tiled" in t for t in i.traced)
        for el, shape in zip(i.arrays, i.shapes, strict=True)
    ]
    assert ("bf16", (20, 32)) in ag_long and ("bf16", (20, 48)) in ag_long, ag_long
    assert not any(
        el == "bf16" and shape in {(vocab_hlo, 32), (vocab_hlo, 48)} for el, shape in ag_long
    ), ag_long
    assert ("f32", (10, 32)) in rs_long, rs_long
    assert not any(shape == (vocab_hlo // 2, 32) for _, shape in rs_long), rs_long
    distill_long = [i for i in in_long.values() if any("distill_tiled" in t for t in i.traced)]
    assert not any(
        i.element == "f32" and tuple(i.dims) == (vocab_hlo, 32) for i in distill_long
    ), [(i.op, i.element, i.dims) for i in distill_long if tuple(i.dims) == (vocab_hlo, 32)]
    assert_tiled_contractions(in_long, {vocab_hlo})
    an_long = c_long.memory_analysis()
    assert an_long is not None and 0 < an_long.temp_size_in_bytes < 16 * 1024 * 1024, an_long

    # Short-token vocab-split regime on `expert=2`: exchanges states, zero full-table gathers.
    c_short = compile_on(hlo_obj, MeshSpec(expert=2).build(sm103_devs), "expert", short_batch)
    in_short = hlo_instructions(c_short)
    assert not any(
        i.op == "all-gather" and tuple(i.dims) in {(vocab_hlo, 32), (vocab_hlo, 48)}
        for i in in_short.values())
    assert any(i.op in ("all-gather", "reduce-scatter", "all-reduce") for i in in_short.values())
    assert_tiled_contractions(in_short, {vocab_hlo, vocab_hlo // 2})
    an_short = c_short.memory_analysis()
    assert an_short is not None and 0 < an_short.temp_size_in_bytes < 16 * 1024 * 1024, an_short


def test_a_distillation_sharing_its_students_frozen_leaves_holds_one_copy_and_trains_alike():
    """Explicit `shared_frozen` omits declared frozen leaves from `teacher['params']` deterministically
    across concrete, abstract (`ShapeDtypeStruct`), and host-backed trees without materializing shared
    teacher leaves, preserves exact loss/gradient/axes/student-export parity, and validates mismatches."""
    from flax.traverse_util import flatten_dict

    from dew.batch import FROZEN, freeze, leaves_by_path
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.base import TEACHER, Step
    from dew.objectives.distillation import DistillationObjective
    from dew.objectives.lm.objective import LMObjective
    from dew.training.startup import training_differs

    model = CausalTransformer(
        vocab_size=32, num_layers=2, emb_features=16, num_heads=2, num_kv_heads=2,
        head_dim=8, mlp_features=32, max_seq_len=16, dtype="bfloat16",
    )
    base_vars = nn.unbox(model.init(jax.random.key(3), jnp.ones((1, 8), jnp.int32)))
    student_vars = freeze(base_vars, lambda path: "layers_0" not in path)
    shared_paths = tuple(sorted(leaves_by_path(student_vars[FROZEN]).keys()))
    assert shared_paths

    student_obj = LMObjective(model, 8, ema_decay=None, variables=student_vars)
    teacher_obj = LMObjective(model, 8, ema_decay=None, variables=base_vars)

    unshared = DistillationObjective(student_obj, teacher_obj, alpha=0.25)
    shared = DistillationObjective(student_obj, teacher_obj, alpha=0.25, shared_frozen=shared_paths)

    v_unshared = unshared.init(jax.random.key(0))
    v_shared = shared.init(jax.random.key(0))
    t_unshared = flatten_dict(dict(v_unshared[TEACHER]["params"]), keep_empty_nodes=True)
    t_shared = flatten_dict(dict(v_shared[TEACHER]["params"]), keep_empty_nodes=True)
    assert set(shared_paths).isdisjoint(t_shared)
    assert set(shared_paths) <= set(t_unshared)
    # No empty dicts left behind in pruned teacher params (Orbax contract).
    assert all(not isinstance(v, dict) for v in t_shared.values())

    # Student-only export tree is identical.
    assert (jax.tree.structure(shared.student_variables(v_shared))
            == jax.tree.structure(unshared.student_variables(v_unshared)))

    # Parameter axes align exactly with stored leaves (omitting boxed shared teacher leaves).
    axes_un = unshared.parameter_axes
    axes_sh = shared.parameter_axes
    shared_boxed = {(TEACHER, "params", *path) for path in shared_paths
                    if (TEACHER, "params", *path) in axes_un}
    assert shared_boxed
    assert shared_boxed.isdisjoint(axes_sh)
    assert {k: v for k, v in axes_un.items() if k not in shared_boxed} == axes_sh

    # Bit-for-bit loss & gradient parity through reduce_loss.
    batch = {"text": jax.random.randint(jax.random.key(5), (2, 9), 0, 32)}
    step = Step(jnp.zeros((), jnp.int32), jax.random.key(6), None)

    def loss_fn(obj, full_vars):
        def inner(trainable):
            stats, _ = obj.loss({**full_vars, "params": trainable}, batch, step)
            return obj.reduce_loss(stats)[0]
        return inner

    l_un, g_un = jax.value_and_grad(loss_fn(unshared, v_unshared))(v_unshared["params"])
    l_sh, g_sh = jax.value_and_grad(loss_fn(shared, v_shared))(v_shared["params"])
    np.testing.assert_array_equal(np.asarray(l_sh), np.asarray(l_un))
    for p_u, p_s in zip(jax.tree.leaves(g_un), jax.tree.leaves(g_sh), strict=True):
        np.testing.assert_array_equal(np.asarray(p_s), np.asarray(p_u))

    # Deterministic identical pytree across AOT (`ShapeDtypeStruct`), live host-backed, and resumed runs.
    def _to_abstract(tree):
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    aot_shared = DistillationObjective(
        LMObjective(model, 8, ema_decay=None, variables=_to_abstract(student_vars)),
        LMObjective(model, 8, ema_decay=None, variables=_to_abstract(base_vars)),
        alpha=0.25, shared_frozen=shared_paths,
    )
    v_aot = jax.eval_shape(aot_shared.init, jax.random.key(0))
    assert jax.tree.structure(v_aot) == jax.tree.structure(v_shared)

    # Host-backed teacher leaf at a shared path is dropped in `held_variables()` without reading it.
    class _UnreadHostLeaf:
        def __init__(self, shape, dtype):
            self.shape, self.dtype = shape, dtype
            self.ndim = len(shape)

        def read(self, _index=None):
            raise AssertionError("shared frozen teacher leaf must never be materialized")

    lazy_teacher = jax.tree_util.tree_map_with_path(
        lambda p, x: _UnreadHostLeaf(x.shape, x.dtype)
        if tuple(k.key for k in p[1:]) in shared_paths else x,
        base_vars,
    )
    lazy_shared = DistillationObjective(
        student_obj, LMObjective(model, 8, ema_decay=None, variables=lazy_teacher),
        alpha=0.25, shared_frozen=shared_paths,
    )
    held_lazy = lazy_shared.held_variables()
    assert held_lazy is not None
    assert set(shared_paths).isdisjoint(leaves_by_path(held_lazy[TEACHER]["params"]))

    # Resume record compatibility: pre-shared_frozen checkpoint matches default (); mismatches refuse.
    def_rec = unshared.training_record()
    sh_rec = shared.training_record()
    legacy_rec = {k: v for k, v in def_rec.items() if k != "shared_frozen"}
    assert training_differs(legacy_rec, def_rec) == []
    assert training_differs(legacy_rec, sh_rec)
    assert training_differs(sh_rec, sh_rec) == []
    assert training_differs(sh_rec, def_rec)

    _check_shared_frozen_refused(model, student_obj, teacher_obj, base_vars, shared_paths)
    _check_shared_frozen_hosted_and_featured(model, base_vars, student_obj, teacher_obj, shared_paths, batch)


def _check_shared_frozen_refused(model, student_obj, teacher_obj, base_vars, shared_paths) -> None:
    """A declared shared leaf the teacher holds at another shape or dtype is refused at once; so is a student
    holding its leaves trainable (no `FROZEN`), held or drawn anew, which shares none with its teacher."""
    bad_teacher = jax.tree.map(lambda x: x.astype(jnp.bfloat16) if x.dtype == jnp.float32 else x, base_vars)
    bad_obj = DistillationObjective(
        student_obj, LMObjective(model, 8, ema_decay=None, variables=bad_teacher),
        alpha=0.25, shared_frozen=shared_paths,
    )
    with pytest.raises(ValueError):
        bad_obj.held_variables()
    unfrozen = DistillationObjective(LMObjective(model, 8, ema_decay=None, variables=base_vars), teacher_obj,
                                     alpha=0.25, shared_frozen=shared_paths)
    for draw in (unfrozen.held_variables, lambda: unfrozen.init(jax.random.key(0))):
        with pytest.raises(ValueError):
            draw()


def _check_shared_frozen_hosted_and_featured(model, base_vars, student_obj, teacher_obj, shared_paths, batch
                                              ) -> None:
    """A run whose CPU owns its variables (`Layout(host=...)`) of a student freezing its leaves outside its
    banked layer stack, its tied embedding among them, steps with the teacher reading them from it; paired
    features discover their axes and projections over a fresh draw, its frozen leaves among its
    parameters, the teacher's drawn alike and held once."""
    from dew.batch import FROZEN, freeze, leaves_by_path
    from dew.nn.kernels import generation

    outside = freeze(base_vars, lambda path: path[1].startswith("layers_"))
    unstacked = tuple(sorted(leaves_by_path(outside[FROZEN])))
    featured = DistillationObjective(student_obj, teacher_obj, alpha=0.25, beta=0.5, features=((1, 1),),
                                     shared_frozen=shared_paths)
    assert featured.parameter_axes
    v_featured = featured.init(jax.random.key(0))
    assert set(shared_paths).isdisjoint(flatten_dict(dict(v_featured[TEACHER]["params"])))

    with generation.chosen(layer_scan="scanned"):
        hosted = Trainer(
            DistillationObjective(LMObjective(model, 8, ema_decay=None, variables=outside), teacher_obj,
                                  alpha=0.25, shared_frozen=unstacked),
            optax.sgd(0.01), key=jax.random.key(7), mesh=MeshSpec().build(jax.devices()[:1]),
            advanced=TrainerAdvanced(layout=Layout(host=("variables",), min_shard=1, tolerance=1.)))
        assert int(hosted.fit(batch, steps=1, log_every=100).step) == 1


def paired_distillation(tiled: bool) -> tuple[DistillationObjective, dict]:
    """A float32 distillation whose teacher reads up to 16 tokens, its student 8 (`TEACHER_TEXT`'s witnesses
    below), its student's head tiled where `tiled`, and its drawn parameters."""
    def model(width):
        return CausalTransformer(vocab_size=64, emb_features=width, num_layers=2, num_heads=2,
                                 mlp_features=2 * width, max_seq_len=32, dtype=jnp.float32)

    objective = DistillationObjective(LMObjective(model(32), 8, ema_decay=None),
                                      LMObjective(model(48), 16, ema_decay=None))
    if tiled:
        assert objective.tile_head((4, 64)) is not None
    return objective, nn.unbox(objective.init(jax.random.key(0)))


def prefixed_batch(tokens: np.ndarray, contexts: np.ndarray) -> dict:
    """`tokens`' rows each after its row of `contexts`, the teacher's view (`Prefixed`), batched."""
    from dew.data.steps.text import Prefixed

    rows = [Prefixed(context=tuple(int(token) for token in context)).map({TEXT_KEY: row})
            for row, context in zip(tokens, contexts, strict=True)]
    return {name: jnp.asarray(np.stack([row[name] for row in rows])) for name in rows[0]}


def paired_kl(objective, params, batch, at: np.ndarray) -> tuple[float, float]:
    """The KL a paired distillation reports, from each model's own prediction: the student's over its tokens,
    the teacher's over its view, read at `at` (each student position's paired teacher position, -1 none),
    over the student's targets, and the student targets' weight no teacher position is paired with."""
    from dew.batch import TEACHER_TEXT
    from dew.nn import categorical

    _, _, student = objective.student.predict(objective.student_variables(params),
                                              {TEXT_KEY: batch[TEXT_KEY]}, step_at(), train=True, logits=True)
    _, _, teacher = objective.teacher.predict(objective._teacher_variables(params),
                                              {TEXT_KEY: batch[TEACHER_TEXT]}, step_at(), train=False,
                                              logits=True)
    aligned = at >= 0
    paired = np.take_along_axis(np.asarray(teacher.logits), np.maximum(at, 0)[..., None], axis=1)
    kl = np.asarray(categorical.kl_divergence(student.logits, jnp.asarray(paired)))
    weights = np.asarray(student.weights)
    return float(np.sum(kl * weights * aligned) / np.sum(weights)), float(np.sum(weights * ~aligned))


@pytest.mark.parametrize("tiled", [False, True], ids=["whole", "tiled"])
def test_a_teacher_reading_its_own_view_distills_each_student_position_toward_its_paired_one(tiled):
    """A distillation whose batch carries the teacher's own view of its rows (`TEACHER_TEXT`), a context only
    the teacher reads before the student's tokens (`Prefixed`): the KL it reports is the student's predictions
    against the teacher's at each position's paired one, past the context, over the student's targets, whole
    or a slice of positions at a time; a position paired with none (-1) is taught nothing and counted apart
    (`distill/teacher_unaligned`), its gradient the student's own loss's alone; and a view that is the
    student's own tokens, each paired with itself, distills exactly as reading them does."""
    from dew.batch import TEACHER_POSITIONS, TEACHER_TEXT

    objective, params = paired_distillation(tiled)
    rng = np.random.default_rng(19340)
    tokens = rng.integers(1, 64, (4, 9)).astype(np.int32)
    batch = prefixed_batch(tokens, rng.integers(1, 64, (4, 4)).astype(np.int32))
    places = np.asarray(batch[TEACHER_POSITIONS]).copy()
    places[1, 2], places[3, 5] = -1, -1
    batch = {**batch, TEACHER_POSITIONS: jnp.asarray(places)}

    def run(batch):
        def loss(trainable):
            total, aux = objective.scalar_loss({**params, "params": trainable}, batch, step_at())
            return total, aux.metrics
        return jax.jit(jax.value_and_grad(loss, has_aux=True))(params["params"])

    (_, metrics), _ = run(batch)
    kl, unaligned = paired_kl(objective, params, batch, places[:, :-1])
    reported = metrics["distill/kl"]
    np.testing.assert_allclose(float(reported.total / reported.mass), kl, rtol=1e-5)
    assert float(metrics["distill/teacher_unaligned"]) == unaligned == 2.0
    assert float(metrics["distill/teacher_nonfinite"]) == 0.0
    own = {TEXT_KEY: jnp.asarray(tokens), TEACHER_TEXT: jnp.asarray(tokens),
           TEACHER_POSITIONS: jnp.broadcast_to(jnp.arange(9, dtype=jnp.int32), (4, 9))}
    (alone, _), learned = run({TEXT_KEY: jnp.asarray(tokens)})
    (viewed, _), taught = run(own)
    np.testing.assert_array_equal(np.asarray(viewed), np.asarray(alone))
    jax.tree.map(np.testing.assert_array_equal, taught, learned)


def test_a_teacher_view_whose_paired_position_predicts_another_token_is_refused_on_the_host():
    """The host's admission of a batch carrying the teacher's view (`DistillationObjective.admit`) refuses a
    position whose paired teacher position's next token is not the student's target, naming the row and
    position; a position paired with none, or whose target is padding of no document, is not read."""
    from dew.batch import TEACHER_POSITIONS, TEACHER_TEXT

    objective, _ = paired_distillation(tiled=False)
    rng = np.random.default_rng(193400)
    batch = {name: np.asarray(value)
             for name, value in prefixed_batch(rng.integers(1, 64, (2, 9)).astype(np.int32),
                                               rng.integers(1, 64, (2, 3)).astype(np.int32)).items()}
    objective.admit(batch)
    wrong = batch[TEACHER_TEXT].copy()
    wrong[1, 3 + 6] = (wrong[1, 3 + 6] % 63) + 1
    with pytest.raises(ValueError, match="row 1's position 5"):
        objective.admit({**batch, TEACHER_TEXT: wrong})
    unread = batch[TEACHER_POSITIONS].copy()
    unread[1, 5] = -1
    objective.admit({**batch, TEACHER_TEXT: wrong, TEACHER_POSITIONS: unread})


def test_packed_teacher_views_pair_each_document_with_its_own_through_the_data_chain():
    """Documents each with a context only the teacher reads (`Prefixed`'s `context_field`), packed two to a
    window, the teacher's views along an axis of their own (`Pack.along`) and each token's place in its own
    document's view beside the student's tokens: the host admits every window (each paired position predicts
    the student's target), and the KL the distillation reports is each document's own, read alone, summed
    over the windows' targets (its views' documents found at their first slots, `Coordinates.firsts`)."""
    import contextlib

    from dew.batch import TEACHER_POSITIONS, TEACHER_TEXT
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition, Loading
    from dew.data.sources.memory import Memory
    from dew.data.steps.text import Prefixed

    rng = np.random.default_rng(1934)
    docs = [{TEXT_KEY: rng.integers(1, 64, size).astype(np.int32),
             "hint": rng.integers(1, 64, hint).astype(np.int32)}
            for size, hint in ((4, 2), (4, 3), (5, 2), (3, 4))]
    chain = (Memory(docs).map(Prefixed(context_field="hint"))
             .pack(9, fields=(TEXT_KEY, TEACHER_POSITIONS), along=((TEACHER_TEXT, 16),)).repeat(1).batch(2))
    loader = compile(chain, read="streamed", steps=1,
                     loading=Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1))
    with contextlib.closing(loader.train(DataPartition())) as windows:
        batch = next(iter(windows))
    objective, params = paired_distillation(tiled=False)
    objective.admit(batch)
    (_, metrics) = jax.jit(lambda trainable: objective.scalar_loss(
        {**params, "params": trainable}, jax.tree.map(jnp.asarray, batch), step_at()))(params["params"])

    total = mass = 0.0
    for doc in docs:
        alone = prefixed_batch(doc[TEXT_KEY][None], doc["hint"][None])
        kl, _ = paired_kl(objective, params, alone, np.asarray(alone[TEACHER_POSITIONS])[:, :-1])
        targets = len(doc[TEXT_KEY]) - 1
        total, mass = total + kl * targets, mass + targets
    reported = metrics["distill/kl"]
    np.testing.assert_allclose(float(reported.total), total, rtol=1e-5)
    assert float(reported.mass) == mass


@pytest.mark.mesh(devices=4)
def test_a_paired_teacher_view_distills_alike_on_an_explicit_mesh_splitting_its_sequences():
    """A tiled distillation reading the teacher's own view, its rows split over fsdp and their positions over
    a sequence axis, every axis Explicit: the teacher's states read at the student's paired positions are laid
    as the student's tokens lie (`dew.nn.scatter.gather_positions`), and its loss and gradient are one
    device's."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    objective, params = paired_distillation(tiled=True)
    rng = np.random.default_rng(19341)
    batch = prefixed_batch(rng.integers(1, 64, (4, 9)).astype(np.int32), rng.integers(1, 64, (4, 4)).astype(
        np.int32))

    def learned(params, batch):
        return jax.jit(jax.value_and_grad(lambda trainable: objective.scalar_loss(
            {**params, "params": trainable}, batch, step_at())[0]))(params["params"])

    alone = learned(params, batch)
    mesh = jax.make_mesh((2, 2), ("fsdp", "sequence"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:4])
    with jax.set_mesh(mesh):
        placed = learned(jax.device_put(params, NamedSharding(mesh, P())),
                         jax.device_put(batch, NamedSharding(mesh, P("fsdp"))))
    jax.tree.map(lambda one, other: np.testing.assert_allclose(np.asarray(one), np.asarray(other), rtol=2e-5,
                                                               atol=1e-6), placed, alone)


def test_a_distillations_teacher_flops_count_its_own_views_tokens():
    """A distillation's FLOPs count its teacher's forward over the teacher's own view where the batch carries
    one (`TEACHER_TEXT`), a context before the student's tokens adding to it, its student's over its own."""
    from dew.batch import TEACHER_TEXT

    objective, _ = paired_distillation(tiled=False)
    rng = np.random.default_rng(19342)
    tokens = rng.integers(1, 64, (2, 9)).astype(np.int32)
    batch = {name: np.asarray(value) for name, value in prefixed_batch(
        tokens, rng.integers(1, 64, (2, 4)).astype(np.int32)).items()}
    student = objective.student.training_flops(None, {TEXT_KEY: tokens})
    teacher = objective.teacher.model_flops(None, {TEXT_KEY: batch[TEACHER_TEXT]})
    assert objective.training_flops(None, batch) == pytest.approx(
        student + teacher + 3 * objective._projected_flops(batch))
    assert teacher > objective.teacher.model_flops(None, {TEXT_KEY: tokens})


def test_a_read_resumed_under_another_teacher_view_is_refused():
    """A read of rows with the teacher's view (`Prefixed`) saved its position under that view's context; a
    read under another context refuses it (`PlanChanged`), its rows not the rows the saved one would have
    read on."""
    import contextlib

    from dew.data.compile import compile
    from dew.data.dataset import DataPartition, Loading
    from dew.data.plan import PlanChanged
    from dew.data.sources.memory import Memory
    from dew.data.steps.text import Prefixed

    docs = [{TEXT_KEY: np.arange(index, index + 9, dtype=np.int32)} for index in range(1, 9)]

    def read(context: tuple[int, ...]):
        loader = compile(Memory(docs).map(Prefixed(context=context)).repeat(1).batch(2), read="streamed",
                         steps=2, loading=Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1))
        return loader.train(DataPartition())

    with contextlib.closing(read((1, 2))) as first:
        next(iter(first))
        saved = first.get_state()
    with contextlib.closing(read((3,))) as other, pytest.raises(PlanChanged):
        other.set_state(saved)
