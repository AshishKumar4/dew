"""Knowledge distillation from a frozen teacher: its loss against MaxText's, what a checkpoint's record
resumes, its two heads read in tiles and over devices, its gate, its validation, and a teacher sharing its
student's frozen leaves.

The reference is MaxText 0.2.4's `CombinedDistillationStrategy.compute_loss`, transcribed in float64 torch in
tools/distillation_reference.py and run on two tiny fixed-seed decoders into tests/fixtures/distillation; its
logit and feature cotangents are pulled back through the student with `jax.vjp`.
"""

import copy
import dataclasses
import functools
import itertools
import json
import math
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.extend import core as jcore
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
from model_support import memory_limited_to
from placement_parity import layouts_agree, x64
from reference_error import as_given, assert_as_exact, assert_rows_near, equations, widened

from dew.batch import FROZEN, LOOP_PASSES, PHASE, TEXT_KEY, Phase, freeze, leaves_by_path
from dew.data.chat import ROLES_KEY, Role
from dew.data.dataset import Loader, replayed
from dew.mesh import spec_axes
from dew.nn import categorical, programs
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.looping import exit_objective
from dew.nn.kernels import generation, selection
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels.options import collecting, shapes_of
from dew.nn.numerics import FP8, Numerics
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.nn.protocols import EXITS, OutputTable
from dew.objectives import DistillationObjective
from dew.objectives.base import EMASpec, Ratio, Step
from dew.objectives.distillation import PROJECTIONS, TEACHER
from dew.objectives.lm import IndexerTraining, LMObjective, Perplexity, ProbabilityWeights, chunked
from dew.objectives.lm.objective import ChunkAdaptation
from dew.optim import Muon, OptimConfig
from dew.telemetry.instrumentation import hlo_instructions
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced
from dew.training.ahead import AheadOfTime, compile_ahead
from dew.training.distributed import held_shapes, placed_held
from dew.training.evaluation import Evaluation, warmed_ahead
from dew.training.phase_passes import SampledPasses, numerics_record
from dew.training.restoring import objective_for
from dew.training.startup import training_differs

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "distillation"
META = json.loads((FIXTURES / "meta.json").read_text())
SEQ = META["seq_len"]
VOCAB = META["vocab"]
SGD = optax.sgd(0.1)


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


def teacher_outputs(arrays: dict, variables) -> tuple[np.ndarray, np.ndarray]:
    """The teacher's logits and its paired layers' outputs, `[L, B, T, D]`, from the float32 forward the
    objective runs, over `variables`: the reference's data, not what it computes, so a float64 truth's
    widened variables run in float32 too."""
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


DISTILLATION_SEEDS = {"terms": 64, "gradient": 16}
"""Check 1's declared seeds, each sized by `seeds_for` on armada at the suite's host level (2026-10-21)."""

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


def reference_run(arrays: dict, kind: str, outputs, teacher, dtype: str):
    """The reference transcription run in torch at the `dtype` named, on the student's `outputs`,
    its logits and projected features, beside the `teacher`'s (`teacher_outputs`): its loss, its terms and
    its cotangents on those outputs. A position where the teacher reads no finite value is taught nothing
    (`distillation_loss`' `taught`), its outputs there zeros."""
    import torch

    from tools.distillation_reference import distillation_loss

    targets = arrays["tokens"][:, 1:]
    logits, features = (torch.tensor(np.asarray(value), requires_grad=True) for value in outputs)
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


def scored(objective, params, batch):
    """`((loss, metrics), gradient)` of `objective` over `batch`, by its trainable parameters."""
    def loss(trainable):
        total, aux = objective.scalar_loss({**params, "params": trainable}, batch, step_at())
        return total, aux.metrics

    return jax.value_and_grad(loss, has_aux=True)(params["params"])


def student_gradient(objective, params, batch):
    return scored(objective, params, batch)[1]


def trees_near(actual, expected, label: str, *, scaled: float) -> None:
    """Each leaf's rows within `scaled` of the other tree's (`assert_rows_near`), a scalar one row of one."""
    def rows(leaf):
        return np.asarray(leaf, np.float64).reshape(-1, leaf.shape[-1] if leaf.ndim else 1)

    for got, held in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_rows_near(rows(jnp.asarray(got)), rows(np.asarray(held)), label, scaled=scaled)


def fixed(batch):
    """The one fixed batch, endlessly, as the trainer's dataset contract, declared to replay so a resumed run
    continues it."""
    return Loader(replayed(lambda partition: itertools.repeat(batch)), None, batch=batch[TEXT_KEY].shape[0],
                  records=None)


def token_batch(rows: int, vocab: int) -> dict:
    return {TEXT_KEY: jax.random.randint(jax.random.key(1), (rows, 9), 1, vocab, jnp.int32)}


# --------------------------------------------------------------------------
# The loss against the reference
# --------------------------------------------------------------------------

REPORTED = {"loss": "loss", "ce": "hard_loss", "distill/soft_loss": "soft_loss", "distill/kl": "kl_div_at_T",
            "distill/feature": "feature", "distill/teacher_loss": "teacher_loss"}
"""Each metric the objective reports, by the reference's name for it."""


@pytest.mark.parametrize(("kind", "tiled", "untaught"), [
    ("cosine", False, False), ("l2", True, False), ("cosine", True, True),
], ids=["cosine", "l2, tiled", "cosine, tiled, a teacher of no finite value"])
def test_the_loss_its_terms_and_the_students_gradient_match_the_maxtext_reference(kind, tiled, untaught):
    """The loss, its reported terms and every trainable leaf's gradient, the projections' included, on par
    with the reference's own float32 run over drawn students, teachers and projections (check 1): the truth
    runs the reference in float64 on the student's float64 forward and pulls its cotangents back through it.
    A tiled head's slices of positions do not divide the rows' (`TILE`; row 10978's review: the tail left the
    head's gradient NaN). `untaught`: every row starts with a prompt that weighs nothing, and the teacher
    embeds one row's token as NaN, so nothing is taught from there on, each mean still over every scored
    position (row 17438)."""
    arrays = fixture()
    tokens = np.array(arrays["tokens"])
    if untaught:
        tokens[:, 1:4] = META["pad_id"]
    arrays = {**arrays, "tokens": tokens}
    batch, ids = fixture_batch(arrays), jnp.asarray(tokens[:, :-1])
    objective, params = fixture_objective(arrays, feature_loss=kind)
    if untaught:
        flat = dict(flatten_dict(params[TEACHER]))
        table = next(path for path, leaf in flat.items() if "embed" in "/".join(path)
                     and np.shape(leaf) == (VOCAB, META["teacher"]["emb_features"]))
        flat[table] = jnp.asarray(flat[table]).at[int(tokens[1, 5])].set(jnp.nan)
        params = {**params, TEACHER: unflatten_dict(flat)}
    assert not tiled or objective.tile_head(TILE) is not None
    reported = {"distill/soft_loss": "soft_loss"} if untaught else REPORTED

    @jax.jit
    def dew(params):
        (loss, metrics), gradient = scored(objective, params, batch)
        return {**{name: {**metrics, "loss": loss}[name] for name in reported},
                "untaught": metrics["distill/teacher_nonfinite"], "gradient": gradient}

    @as_given
    def reference(params, dtype="float32"):
        wide = dtype == "float64"
        trainable = widened(params["params"]) if wide else params["params"]
        teacher = teacher_outputs(arrays, params[TEACHER])
        loss, terms, cotangents = reference_run(
            arrays, kind, student_forward(wide=wide)(trainable, ids), teacher, dtype)
        silent = (tokens[:, 1:] != META["pad_id"]) & ~taught_positions(teacher)
        return {**{name: np.float64({**terms, "loss": loss}[theirs]) for name, theirs in reported.items()},
                "untaught": np.float64(np.sum(silent)),
                "gradient": student_pullback(wide=wide)(trainable, ids, tuple(map(jnp.asarray, cotangents)))}

    assert_as_exact(dew, reference, drawn_parameters(params), f"{kind} distillation",
                    seeds=DISTILLATION_SEEDS["gradient" if untaught else "terms"],
                    truth_fn=as_given(lambda params: reference(params, "float64")))
    gradient = dew(params)["gradient"]
    assert jax.tree.structure(gradient) == jax.tree.structure(params["params"])
    assert untaught or all(float(np.abs(leaf).max()) > 0 for leaf in jax.tree.leaves(gradient))


TABLE_VIEWS = frozenset({"slice", "dynamic_slice", "convert_element_type", "transpose", "reshape", "squeeze",
                         "expand_dims", "copy", "copy_p", "pad", "concatenate", "reduce_precision",
                         "optimization_barrier", "stop_gradient"})
"""What a head's table is read through on its way to a product: its tiles, casts, layouts and paddings, and a
frozen teacher's held from its gradient."""


def table_work(jaxpr, marked) -> tuple[float, list[bool]]:
    """The matmul work (2 * rows * columns * depth a product) `jaxpr` runs on a table, the values `marked`
    holds and their views (`TABLE_VIEWS`), however its products are cut or outlined: a call's program and a
    high-level operation's expansion read through (`programs.called`, `programs.high_expansion`), a scan's
    body weighed by its length, a cond by its costliest branch; and which of its outputs are its views."""
    marked, work = set(marked), 0.0

    def inner(sub, reads) -> tuple[float, list[bool]]:
        return table_work(sub, {var for var, read in zip(sub.invars, reads, strict=True) if read})

    for equation in jaxpr.eqns:
        reads = [isinstance(var, jcore.Var) and var in marked for var in equation.invars]
        params, name, outs = equation.params, equation.primitive.name, None
        if name == "dot_general" and any(reads):
            lhs, rhs = (var.aval.shape for var in equation.invars)
            (_, contracted), (_, batched) = params["dimension_numbers"]
            work += 2 * math.prod(lhs) * math.prod(size for axis, size in enumerate(rhs)
                                                   if axis not in (*contracted, *batched))
        elif name == "cond":
            found = [inner(branch.jaxpr, reads[1:]) for branch in params["branches"]]
            work += max(each for each, _ in found)
            outs = [any(flags) for flags in zip(*(flags for _, flags in found), strict=True)]
        elif name == "while":
            spent, _ = inner(params["body_jaxpr"].jaxpr, reads[params["cond_nconsts"]:])
            assert not spent, "a while loop's trips are unknown"
        elif name in ("scan", "shard_map"):
            spent, outs = inner(getattr(params["jaxpr"], "jaxpr", params["jaxpr"]), reads)
            work += spent * params.get("length", 1)
        elif (sub := programs.called(equation)) is not None:
            spent, outs = inner(sub, reads)
            work += spent
        elif (sub := programs.high_expansion(equation)) is not None:
            spent, outs = inner(sub, [read for var, read in zip(equation.invars, reads, strict=True)
                                      if not isinstance(var, jcore.Literal)])
            work += spent
        elif name in TABLE_VIEWS and any(reads):
            outs = [True] * len(equation.outvars)
        marked |= {var for var, out in zip(equation.outvars, outs or (), strict=False) if out}
    return work, [isinstance(var, jcore.Var) and var in marked for var in jaxpr.outvars]


def test_a_tiled_distillation_reads_each_head_once():
    """The student's loss, its z-loss, the teacher's loss and the KL of a tiled distillation come off one
    pass over the two heads (row 17327: each traced its own): each head's table takes the products of one
    read of it at every position, however its tiles are cut, its remainder merged or its products outlined
    (row 19684: a count of one form of product), and no other vocabulary table takes any."""
    arrays = fixture()
    objective, params = fixture_objective(arrays, student_type=functools.partial(LMObjective, z_loss=1e-2))
    assert objective.tile_head((2 * SEQ, VOCAB)) is not None
    graph = jax.make_jaxpr(lambda params: objective.scalar_loss(params, fixture_batch(arrays), step_at()))
    jaxpr = graph(params).jaxpr
    rows = arrays["tokens"].shape[0] * SEQ
    read = {}
    for position, (path, leaf) in enumerate(jax.tree_util.tree_leaves_with_path(params)):
        if np.ndim(leaf) == 2 and VOCAB in np.shape(leaf):
            once = 2 * rows * np.size(leaf)
            read[jax.tree_util.keystr(path)] = table_work(jaxpr, {jaxpr.invars[position]})[0] / once
    assert all(times == 0 or 1 <= times < 2 for times in read.values()), read
    assert sum(times >= 1 for times in read.values()) == 2, read


# --------------------------------------------------------------------------
# Loops, and what a checkpoint's record resumes
# --------------------------------------------------------------------------


def decoder(**settings) -> CausalTransformer:
    """A one-layer decoder of 16 features, or as `settings` states it."""
    return CausalTransformer(**{"vocab_size": 32, "emb_features": 16, "num_layers": 1, "num_heads": 1,
                                "mlp_features": 32, "max_seq_len": 16, **settings})


def looped(steps: int | None) -> CausalTransformer:
    """A decoder looping its last two of three layers `steps` passes, or of no loop."""
    return decoder(num_layers=3, loop=None if steps is None else Loop(steps, layers=(1, 2)))


def distilled(student, teacher, student_type=LMObjective, objective_type=DistillationObjective, *,
              ema_decay=None, **settings):
    """The distillation of two decoders over 8 tokens."""
    return objective_type(student_type(student, 8, ema_decay=ema_decay),
                          LMObjective(teacher, 8, ema_decay=None), **settings)


def trainer_of(objective, checkpoints=None, *, optimizer=SGD, mesh=None, **advanced) -> Trainer:
    return Trainer(objective, optimizer, key=jax.random.key(0), checkpoints=checkpoints,
                   mesh=MeshSpec() if mesh is None else mesh, advanced=TrainerAdvanced(**advanced))


class Recorded(Checkpoints):
    """The checkpoints in `directory`, the training record of the first step read as `edit` leaves it: what a
    Dew that recorded that step otherwise left."""

    def __init__(self, directory, edit):
        super().__init__(str(directory))
        self.edit = edit

    def training(self, step: int):
        held = super().training(step)
        return self.edit(held) if step == 1 else held


def without_fields(record: dict, *fields: str) -> dict:
    return {name: value for name, value in record.items() if name not in fields}


@pytest.mark.parametrize("own", [None, 3, 5])
def test_a_teacher_runs_its_own_passes_whatever_count_its_student_draws(own):
    """A looped student whose microbatch draws 1 pass of its 3 (`LOOP_PASSES`) reads the teacher's loss a
    student built to run 1 pass reads, its teacher of no loop, of a loop as deep as the student's or of a
    deeper one run whole (rows 17327, 17353: the teacher was handed the student's count), and a run drawing
    the count prices each at the student's passes and the teacher's own (`PhasePasses.counted`)."""
    drawn, built = (distilled(looped(steps), looped(own)) for steps in (3, 1))
    params = nn.unbox(drawn.init(jax.random.key(0)))
    batch = token_batch(2, 32)
    read, whole = (float(objective.loss(params, given, step_at())[1].metrics["distill/teacher_loss"])
                   for objective, given in ((drawn, {**batch, LOOP_PASSES: jnp.int32(1)}), (built, batch)))
    # The one teacher's forward in both, the same products in the same order: equal.
    assert read == whole
    counted = trainer_of(drawn, sampled_passes=SampledPasses(2.0, 0.5, 3)).phase_passes.counted()
    assert [[entry.module.loop and entry.module.loop.steps for entry in priced.program_key()]
            for priced in counted] == [[count, own] for count in (1, 2, 3)]


@pytest.mark.parametrize("distills", [False, True], ids=["its own", "a distillation's student's"])
def test_a_step_recorded_before_a_setting_was_resumes_only_at_what_it_then_ran(tmp_path, distills):
    """A step whose training record names no weighting of its targets (`token_weights`), or that holds no
    record at all, resumes a run that weighs none and refuses one that does (row 17658's reviews); one that
    names no `own_passes` resumes beside a teacher looping its own passes (row 17392), and one that names
    another module's refuses (row 17351)."""
    def run(edit, weighing=None) -> Trainer:
        objective = LMObjective(looped(3), 8, ema_decay=None, token_weights=weighing)
        if distills:
            objective = DistillationObjective(objective, LMObjective(looped(5), 8, ema_decay=None))
        return trainer_of(objective, Recorded(tmp_path, edit), sampled_passes=SampledPasses(2.0, 0.5, 3))

    def unweighed(record):
        if distills:
            return {**record, "student": without_fields(record["student"], "token_weights")}
        return without_fields(record, "token_weights")

    def resumed(*settings) -> int:
        return int(run(*settings).place()[0].step)

    run(dict).fit(fixed(token_batch(jax.device_count(), 32)), steps=1, checkpoint_every=1, log_every=100)
    for edit in (unweighed, lambda record: None):
        assert resumed(edit) == 1
        with pytest.raises(ValueError):
            resumed(edit, ProbabilityWeights())
    if distills:
        assert resumed(lambda record: without_fields(record, "own_passes")) == 1
        with pytest.raises(ValueError):
            resumed(lambda record: {**record, "own_passes": [0]})


def test_a_distillations_record_tells_the_computation_it_trained():
    """A resume differs where the student's loss (row 17556), the gate on it or the leaves the teacher shares
    changed, either way; a record written before the gate or the sharing was stated is one of neither; how a
    run validates is none of it; and a teacher's recipe reads as its step ran it: the run's where the record
    states none (row 17561), its own where it does."""
    def objective(loss_role=None, z_loss=0.0, **settings):
        model = decoder(dtype=jnp.bfloat16)
        student = LMObjective(model, 8, ema_decay=None, loss_role=loss_role, z_loss=z_loss)
        return DistillationObjective(student, LMObjective(model, 8, ema_decay=None), **settings)

    plain = objective()
    record = plain.training_record()
    gated = {"ce_gate": "entropy_top20", "additive": True}
    for settings, prefix, predates in (
            ({"loss_role": Role.ASSISTANT, "z_loss": 1e-4}, "training.student", False),
            (gated, "training", True), ({"shared_frozen": (("layers_0", "kernel"),)}, "training", True)):
        changed, names = objective(**settings).training_record(), {f"{prefix}.{name}" for name in settings}
        assert training_differs(changed, changed) == training_differs(record, record) == []
        assert all(names <= set(training_differs(*sides)) for sides in ((record, changed), (changed, record)))
        if predates:
            assert training_differs(without_fields(record, *settings), record) == []
            assert names <= set(training_differs(without_fields(record, *settings), changed))
    assert (objective(**gated, student_validation=True).training_record()
            == objective(**gated).training_record())

    unnamed = without_fields(record, "teacher_recipe")
    for fields, recipe, outside in ((unnamed, FP8, False), (unnamed, Numerics("bf16-mixed"), True),
                                    (record, FP8, True)):
        with generation.run_precision(recipe):
            saved = {**fields, **numerics_record()}
            restored = plain.resumed(saved).training_record()
            assert training_differs(saved, restored) == []
        assert (restored["teacher_recipe"] is None) is outside


def stepped(trainer: Trainer, state, batch) -> tuple:
    """The state and the loss `trainer`'s step gives of `state`, whose buffers the step does not take."""
    after, loss, *_ = trainer.compile(state, batch)(jax.tree.map(jnp.copy, state), batch)
    return after, float(loss)


@pytest.mark.parametrize("named", [False, True], ids=["before its record named it", "since"])
def test_a_resumed_distillation_computes_its_teacher_as_its_step_did(tmp_path, named):
    """A distillation trained under a low-precision recipe (FP8) computes its frozen teacher outside it; one
    resumed from a step recorded before `teacher_recipe` was computes it in the step's recipe. Each state
    keeps its own through the trainer that placed it, once that trainer places a fresh one, through one it is
    handed to, a run it continues and a step compiled at the first checkpoint's (rows 17561, 17612, 17956).
    """
    model = decoder(vocab_size=256, emb_features=128, num_heads=2, mlp_features=256, dtype=jnp.bfloat16)
    objective, batch = distilled(model, model.clone(), alpha=1.0), token_batch(jax.device_count(), 256)
    bf16 = Numerics("bf16-mixed")

    def run(directory: str) -> Trainer:
        dropped = () if named else ("teacher_recipe",)
        return trainer_of(objective, Recorded(
            tmp_path / directory, lambda record: without_fields(record, *dropped)), numerics=FP8)

    def taught(state, recipe) -> float:
        """The KL that a student in the run's recipe is taught by a teacher computing in `recipe`."""
        ids = batch[TEXT_KEY][:, :-1]
        with generation.run_precision(recipe):
            theirs = model.apply(state.variables[TEACHER], ids, train=False)
        with generation.run_precision(FP8):
            own = model.apply(objective.student_variables(state.variables), ids, train=True)
        theirs, own = (jax.nn.log_softmax(jnp.asarray(logits, jnp.float32)) for logits in (theirs, own))
        return float(jnp.mean(jnp.sum(jnp.exp(theirs) * (theirs - own), axis=-1)))

    run("run").fit(fixed(batch), steps=1, checkpoint_every=1, log_every=100)
    shutil.copytree(tmp_path / "run", tmp_path / "first")
    run("run").fit(fixed(batch), steps=2, resume="require", checkpoint_every=1, log_every=100)
    assert (Checkpoints(str(tmp_path / "run")).training(2)["teacher_recipe"] is None) is named

    producing, handed = run("run"), trainer_of(objective, numerics=FP8)
    resumed = producing.place()[0]
    producing.checkpoints = None
    fresh = producing.place()[0]
    for trainer in (producing, handed):
        for state, (recipe, other) in ((resumed, (bf16, FP8) if named else (FP8, bf16)),
                                       (fresh, (bf16, FP8))):
            after, loss = stepped(trainer, state, batch)
            assert after.checkpoint_training == state.checkpoint_training
            assert min((recipe, other), key=lambda each: abs(loss - taught(state, each))) == recipe, loss
    first = run("first")
    started = first.place()[0]
    assert jax.tree.structure(started) == jax.tree.structure(resumed)
    held = jax.tree.map(jnp.copy, resumed)
    assert float(first.compile(started, batch)(held, batch)[1]) == stepped(producing, resumed, batch)[1]
    provenance = resumed.checkpoint_training
    assert handed.fit(fixed(batch), steps=3, state=resumed, log_every=100).checkpoint_training == provenance


def test_a_resumed_loops_step_compiled_ahead_is_its_runs_at_each_phases_passes(tmp_path):
    """A looped distillation resumed from a step recorded before `teacher_recipe` was compiles ahead for a
    GPU to one program from that step and from the next, which names the recipe, saved and read back; its
    second phase's passes to another; and, once its trainer holds no checkpoint, to a fresh run's."""
    model = decoder(vocab_size=256, emb_features=128, num_heads=2, mlp_features=256, dtype=jnp.bfloat16,
                    loop=Loop(2, step_norm=False))
    objective, batch = distilled(model, model.clone()), token_batch(jax.device_count(), 256)
    later = {**batch, PHASE: Phase(1)}
    phased = Loader(replayed(lambda _partition: itertools.chain((batch,), itertools.repeat(later))), None,
                    batch=batch[TEXT_KEY].shape[0], records=None)

    def run(directory: str | None, **settings) -> Trainer:
        checkpoints = None if directory is None else Recorded(
            tmp_path / directory, lambda record: without_fields(record, "teacher_recipe"))
        return trainer_of(objective, checkpoints, numerics=FP8, phase_passes=(1, 2), **settings)

    def ahead(directory: str | None) -> Trainer:
        return run(directory, mesh=MeshSpec().build(compile_only_gpus("sm90", 1, memory_limited_to(2**36))))

    run("run").fit(phased, steps=1, checkpoint_every=1, log_every=100)
    shutil.copytree(tmp_path / "run", tmp_path / "first")
    run("run").fit(phased, steps=2, resume="require", checkpoint_every=1, log_every=100)
    row = {TEXT_KEY: batch[TEXT_KEY][:1]}
    first = ahead("first")
    compile_ahead(first, row).save(tmp_path / "step.dew-aot")
    saved, second = AheadOfTime.load(tmp_path / "step.dew-aot"), compile_ahead(ahead("run"), row)
    assert (saved.program, saved.executable.trees) == (second.program, second.executable.trees)
    deeper = compile_ahead(ahead("run"), {**row, PHASE: Phase(1)})
    assert deeper.program != second.program and deeper.flops.model > second.flops.model
    first.checkpoints = None
    released, fresh = compile_ahead(first, row), compile_ahead(ahead(None), row)
    assert (released.program, released.executable.trees) == (fresh.program, fresh.executable.trees)
    assert fresh.program != second.program


class ResumedStudent(LMObjective):
    """A student whose `resumed` hook takes a loss scale its record holds, passes its model the run's
    progress, averages by another rule, and keeps the `numerics` its record reads (`read`): the checkpoint's,
    or its own where it saved one."""

    scale, passes_progress, read = 1.0, False, None

    def resumed(self, training):
        if not isinstance(training, dict) or "student_scale" not in training:
            return self
        variant = copy.copy(self)
        variant.scale, variant.read = training["student_scale"], training["numerics"]
        variant.passes_progress = True
        variant.ema = EMASpec(optax.constant_schedule(0.99), select=lambda path: path[-1] != "bias")
        return variant

    def resumed_training(self, training):
        return {name: training[name] for name in ("student_scale", "numerics")}

    def predict(self, variables, batch, step, **reads):
        stats, *rest = super().predict(variables, batch, step, **reads)
        assert isinstance(stats, Ratio)
        return dataclasses.replace(stats, total=stats.total * self.scale), *rest


class NamedNumerics(DistillationObjective):
    """A distillation with a public `numerics` of its own, which is not the checkpoint's (row 17996)."""

    def __init__(self, student, teacher, **settings):
        super().__init__(student, teacher, **settings)
        self.numerics = "custom"


class ResumedDistillation(DistillationObjective):
    """A distillation whose own `resumed` hook reads a scale, an unchanged setting (`marker`) and the
    checkpoint's numerics off the whole saved record."""

    def __init__(self, student, teacher, **settings):
        super().__init__(student, teacher, **settings)
        self.marker, self._scale = 7, 1.0

    def resumed(self, training):
        resumed = super().resumed(training)
        if not isinstance(training, dict) or "scale" not in training:
            return resumed
        assert training["marker"] == 7 and isinstance(training["numerics"], dict), training
        variant = copy.copy(resumed)
        variant._scale = training["scale"]
        return variant

    def loss(self, variables, batch, step):
        stats, aux = super().loss(variables, batch, step)
        assert isinstance(stats, Ratio)
        return dataclasses.replace(stats, total=stats.total * self._scale), aux


@pytest.mark.parametrize(("wrapper", "own"), [
    (NamedNumerics, None), (NamedNumerics, "student-saved"), (ResumedDistillation, None),
], ids=["its student's", "its student's, of numerics of its own", "its own"])
def test_a_resume_hook_binds_each_state_to_its_own_record(tmp_path, wrapper, own):
    """Two states resumed from records of two loss scales step at each its own, a fresh one at none, on the
    trainer that placed it and on one it is handed to, never one for the other: a hook of the distillation's
    student or of the distillation itself. The student's reads the checkpoint's numerics, or its own where it
    saved some, whatever the distillation calls its own `numerics`, and the distillation takes up what it
    changed: the progress it passes and the average it keeps, which follows no teacher."""
    hooked = wrapper is ResumedDistillation
    objective = distilled(decoder(), decoder(), LMObjective if hooked else ResumedStudent, wrapper,
                          ema_decay=0.9, alpha=0.0)
    batch = token_batch(jax.device_count(), 32)

    def saying(scale: float):
        def edit(record):
            if hooked:
                return {**record, "scale": scale}
            named = {} if own is None else {"numerics": own}
            return {**record, "passes_progress": True, "student": {
                **record["student"], "passes_progress": True, "student_scale": scale, **named}}
        return edit

    def run(edit) -> Trainer:
        return trainer_of(objective, Recorded(tmp_path, edit), optimizer=optax.sgd(0.0))

    run(dict).fit(fixed(batch), steps=1, checkpoint_every=1, log_every=100)
    handed = trainer_of(objective, optimizer=optax.sgd(0.0))
    plain = stepped(handed, handed.place()[0], batch)[1]
    for scale in (2.0, 4.0):
        producing = run(saying(scale))
        state = producing.place()[0]
        assert [stepped(trainer, state, batch)[1] for trainer in (producing, handed)] == [scale * plain] * 2
        if not hooked:
            for bound in (objective_for(trainer, state) for trainer in (producing, handed)):
                assert isinstance(bound, DistillationObjective) and isinstance(bound.student, ResumedStudent)
                assert bound.passes_progress and not objective.passes_progress
                assert bound.student.read == own if own else isinstance(bound.student.read, dict)
                assert [bound.ema.follows(path) for path in (
                    ("params", "kernel"), ("params", "bias"), (TEACHER, "kernel"))] == [True, False, False]


def test_a_distillation_trains_for_a_count_of_its_students_tokens():
    """A run's length in tokens (`fit(tokens=)`) counts the student's, the batches both models score: the run
    stops at the first step that reaches the count, as the student's own run does."""
    objective, batch = distilled(decoder(), decoder()), token_batch(jax.device_count(), 32)
    tokens = 3 * int(np.sum(objective.student.scored_tokens(batch)))
    assert [int(trainer_of(trained).fit(fixed(batch), tokens=tokens, log_every=1).step)
            for trained in (objective, objective.student)] == [3, 3]


def test_a_distillation_of_held_moe_trees_names_every_matrixs_axes_and_trains_under_muon():
    """A distillation whose student and teacher hold their pretrained trees, unboxed, reads its parameters'
    axes off a draw of both models anew: every matrix of each names them, an expert bank's rank-3 kernels and
    a residual read's adapters among them, which Muon steps by (row 17556: the held tree's were read, which
    names none); a tree naming the student's alone draws the teacher from its held one."""
    student, teacher = models()
    moe = Mixture(experts=4, top_k=2, expert_features=16)
    rule = ResidualReads(block_size=1, read_at=TimeReads(knots=2, anchor_shift=True), previous_weight=0.0,
                         adapter_rank=4)
    student = student.clone(mixture=moe, loop=Loop(2, layers=(0, student.num_layers), step_norm=False,
                                                   backprop_steps=2, rule=rule))
    teacher = teacher.clone(mixture=moe)

    def held(model, key: int, **settings):
        objective = functools.partial(LMObjective, model, SEQ, ema_decay=None, **settings)
        return objective(head_tile=TILE, variables=nn.unbox(objective().init(jax.random.key(key))))

    objective = DistillationObjective(held(student, 13, pad_id=META["pad_id"]), held(teacher, 17), alpha=0.1)
    params = nn.unbox(objective.init(jax.random.key(0)))
    drawn = nn.unbox(objective.init(jax.random.key(1), without_fields(params, TEACHER)))
    jax.tree.map(np.testing.assert_array_equal, drawn[TEACHER], params[TEACHER])
    matrices = {path for path, leaf in flatten_dict(params).items()
                if np.ndim(leaf) >= 2 and path[-1] != "bias"}
    assert matrices <= objective.parameter_axes.keys(), sorted(matrices - objective.parameter_axes.keys())
    for root, name in (("params", "experts"), (TEACHER, "experts"), ("params", "adapter")):
        assert any(path[0] == root and any(name in part for part in path) for path in matrices), (root, name)
    batch = {TEXT_KEY: jnp.tile(fixture_batch(fixture())[TEXT_KEY], (max(1, jax.device_count() // 2), 1))}
    muon = OptimConfig(lr=1e-3, optimizer=Muon(weight_decay=0.01, consistent_rms=0.2))
    trainer = trainer_of(objective, optimizer=muon, layout=Layout(min_shard=256))
    assert int(trainer.fit(fixed(batch), steps=1, log_every=1).step) == 1


# --------------------------------------------------------------------------
# Over devices
# --------------------------------------------------------------------------


def moved_dtypes(jaxpr, collective: str, *shape: int) -> set:
    """The dtypes `jaxpr` moves by `collective` at any depth of an array of `shape` elements, two dimensions
    of a head's table as each device holds its share: a gather's operand, a scatter's result."""
    held = [(equation.invars if collective == "all_gather" else equation.outvars)[0].aval
            for equation in equations(jaxpr) if equation.primitive.name == collective]
    return {aval.dtype for aval in held if aval.ndim == 2 and aval.size == np.prod(shape)}


def tiled_distillation(tied: bool, dtype=jnp.bfloat16) -> DistillationObjective:
    """A distillation in `dtype`, its student's head tiled, which is its embeddings where `tied`."""
    objective = distilled(*(decoder(vocab_size=64, emb_features=width, num_layers=2, num_heads=2,
                                    mlp_features=2 * width, tie_embeddings=tied, dtype=dtype)
                            for width in (32, 48)))
    assert objective.tile_head((4, 64)) is not None
    return objective


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("axis", "tied"), [
    ("fsdp", True), ("fsdp", False), ("expert", False), ("data", False),
], ids=["tied", "untied", "over experts", "every axis Explicit"])
def test_a_tiled_distillation_steps_over_two_devices_as_on_one(axis, tied):
    """A bf16 tiled distillation of fp32 parameters, its tables split over two devices, or whole on a mesh
    whose every axis is Explicit (row 17396: refused), trains on par from float64 with the unsplit step
    (check 1). Of tokens enough to outweigh its tables each device gathers their shards as the head's
    product reads them, in bf16 at the default precision (rows 17397, 17558: whole in fp32) and fp32 at the
    highest, and its gradient sums the ranks' cotangents in fp32, none rounded before they meet; of fewer it
    splits the vocabulary and gathers no table."""
    objective, batch = tiled_distillation(tied), token_batch(4, 64)
    params = nn.unbox(objective.init(jax.random.key(0)))
    devices = jax.devices()[:2]
    mesh = (jax.make_mesh((2,), (axis,), axis_types=(AxisType.Explicit,), devices=devices) if axis == "data"
            else MeshSpec(**{axis: 2}).build(devices))

    def placed(params, batch):
        def put(leaf):
            spec = [axis if axis != "data" and size == 64 else None for size in leaf.shape]
            return jax.device_put(leaf, NamedSharding(mesh, P(*spec)))
        return jax.tree.map(put, params), jax.device_put(batch, NamedSharding(mesh, P(axis)))

    def moved(rows: int, precision: str, collective: str, width: int) -> set:
        gradient = functools.partial(student_gradient, objective)
        with jax.default_matmul_precision(precision), jax.set_mesh(mesh):
            graph = jax.make_jaxpr(gradient)(*placed(params, token_batch(rows, 64))).jaxpr
        return moved_dtypes(graph, collective, 32, width)

    fp32 = jnp.dtype(jnp.float32)
    if axis != "data":
        for precision, narrow in (("default", jnp.dtype(jnp.bfloat16)), ("highest", fp32)):
            for width in (32, 48):
                # An embedding takes its few rows off its fp32 table gathered whole (`blocks._table_rows`).
                gathered = moved(16, precision, "all_gather", width)
                assert narrow in gathered and gathered <= {narrow, fp32}, (precision, width, gathered)
            assert moved(16, precision, "reduce_scatter", 32) == {fp32}
    if axis == "expert":
        assert moved(4, "default", "all_gather", 32) == moved(4, "default", "reduce_scatter", 32) == set()

    @functools.cache
    def stepping(wide: bool):
        return jax.jit(functools.partial(student_gradient, tiled_distillation(tied, jnp.float64) if wide
                                         else objective))

    def run(layout: str, params):
        if layout == "whole":
            return stepping(wide=x64())(params, batch)
        with jax.set_mesh(mesh):
            return stepping(wide=x64())(*placed(params, batch))

    layouts_agree(run, drawn_parameters(params), f"a tiled distillation over {axis}, tied {tied}", "split",
                  "whole")


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("axis", "rows", "positions", "dtype", "scaled"), [
    ("fsdp", 8, 8, jnp.bfloat16, 1e-2), ("expert", 2, 4, jnp.float32, 1e-4),
], ids=["its tables gathered a tile at a time", "its vocabulary split"])
def test_a_distilling_head_split_over_two_devices_reads_as_one(axis, rows, positions, dtype, scaled):
    """Both heads read a tile of columns at a time off tables split over two devices: the loss, its argmax,
    the positions taught, every gradient (the scale's, bias's and softcap's among them) and a forward tangent
    are the unsplit heads', a column excluded and a prompt weighing nothing; no device gathers more of a
    table than a tile's columns."""
    vocab, student, teacher, tile = 32, 16, 24, (4, 8)
    keys = iter(jax.random.split(jax.random.key(601), 7))

    def normal(*shape, dtype=jnp.float32):
        return 0.2 * jax.random.normal(next(keys), shape, dtype)

    trained = (normal(rows, positions, student, dtype=dtype), normal(vocab, student), 1 + normal(vocab),
               normal(vocab), jnp.float32(15.0))
    given = (normal(rows, positions, teacher, dtype=dtype), normal(vocab, teacher),
             jax.random.randint(next(keys), (rows, positions), 0, vocab - 1, jnp.int32),
             jnp.ones((rows, positions)).at[:, :2].set(0.0),
             jnp.ones((rows, positions), bool).at[0, 3].set(False))

    def loss(trained, given):
        states, table, scale, bias, softcap = trained
        reference, reference_table, targets, weights, kept = given
        (losses, top, log_z), distilled = chunked.head_distillation(
            states, OutputTable(table, vocab_major=True, scale=scale, bias=bias, softcap=softcap), targets,
            weights, reference, OutputTable(reference_table, vocab_major=True), kept, 1.4, tile=tile,
            predict=True, excluded=vocab - 1, gate="entropy_top20")
        total = weights * (distilled.gate * losses + 0.05 * log_z**2 + 0.2 * distilled.divergence)
        # The prompt's top columns, which no one reads, are a skipped tile's zeros.
        return jnp.sum(total), (top[:, 2:], distilled.finite)

    def run(trained, given):
        moved = jax.tree.map(lambda leaf: 0.1 * jnp.cos(leaf), trained)
        tangent = jax.jvp(lambda trained: loss(trained, given)[0], (trained,), (moved,))[1]
        (value, read), gradient = jax.value_and_grad(loss, has_aux=True)(trained, given)
        return value, (gradient, tangent), read

    held = jax.jit(run)(trained, given)
    mesh = MeshSpec(**{axis: 2}).build(jax.devices()[:2])
    split = jax.tree.map(lambda leaf: jax.device_put(
        leaf, NamedSharding(mesh, P(axis) if leaf.ndim else P())), (trained, given))
    with jax.default_matmul_precision("default"), jax.set_mesh(mesh):
        graph = jax.make_jaxpr(run)(*split).jaxpr
        got = jax.jit(run)(*split)
    for width in (student, teacher):
        assert not moved_dtypes(graph, "all_gather", vocab // 2, width)
        assert not moved_dtypes(graph, "reduce_scatter", vocab // 2, width)
        assert axis == "expert" or jnp.dtype(dtype) in moved_dtypes(graph, "all_gather", tile[1] // 2, width)
    assert axis == "expert" or moved_dtypes(graph, "reduce_scatter", tile[1] // 2, student) == {
        jnp.dtype(jnp.float32)}
    trees_near(got[0], held[0], "a split distilling head's loss", scaled=1e-4)
    trees_near(got[1], held[1], "a split distilling head's gradient and tangent", scaled=scaled)
    jax.tree.map(np.testing.assert_array_equal, got[2], held[2])


@pytest.mark.parametrize(("axis", "rows"), [("fsdp", 32), ("expert", 4)],
                         ids=["its tables gathered a tile at a time", "its vocabulary split"])
def test_a_tiled_distillation_on_two_b300s_multiplies_and_gathers_no_head_whole(axis, rows):
    """A bf16 tiled distillation's step compiled for two B300s, its tables split over them: every product and
    gather of its two heads takes a tile of the vocabulary's columns, the student's product a fused kernel's,
    whether the tokens outweigh the tables, whose tiles are gathered, or not, the vocabulary then split; its
    student's gradients take Rime's products too, a vocabulary shard's tiles reading their rows' whole terms,
    so a `linear_ce='rime'` pin refuses neither (row 20138)."""
    vocab = 80
    objective = distilled(*(decoder(vocab_size=vocab, emb_features=width, num_layers=2, num_heads=2,
                                    mlp_features=2 * width, tie_embeddings=False, dtype=jnp.bfloat16)
                            for width in (32, 48)))
    assert objective.tile_head((4, 20)) is not None
    mesh = MeshSpec(**{axis: 2}).build(generation.compile_only_gpus("sm103", 2))

    def shaped(leaf):
        spec = (P(None, axis) if leaf.ndim == 2 and leaf.shape[1] == vocab else
                P(axis) if leaf.ndim >= 2 and leaf.shape[0] % 2 == 0 else P())
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=NamedSharding(mesh, spec))

    params = nn.unbox(jax.eval_shape(objective.init, jax.random.key(0)))
    given = jax.tree.map(shaped, (params, token_batch(rows, vocab)))
    # Rime's attention named: a B300's default is cuDNN's, which a host whose cuDNN plans with no device
    # alone lowers (`dew._cache.deviceless_cudnn`), and the heads' products are this witness's.
    with (jax.default_matmul_precision("default"), generation.assumed("sm103"), jax.set_mesh(mesh),
          generation.chosen(attention="rime")):
        compiled = jax.jit(functools.partial(student_gradient, objective)).lower(*given).compile()
        with generation.chosen(linear_ce="rime"):
            jax.jit(functools.partial(student_gradient, objective)).trace(*given)
    every = hlo_instructions(compiled)
    heads = [each for each in every.values() if any("distill_tiled" in traced for traced in each.traced)]
    # The fused kernels: Rime's launches (`__rime$kernel`, its work sized or not), sized calls.
    kernels = [each for each in heads
               if each.op == "custom-call" and (each.flops or each.target == "__rime$kernel")]
    products = kernels + [each for each in heads if each.op == "dot" or "dot" in each.fused]

    def whole(each) -> list:
        """Each array `each` stores or reads that spans the whole vocabulary: every result of a launch's
        tuple (its stored logits after its terms) and every operand."""
        read = [every[name].shapes or (every[name].dims,) for name in each.operands]
        return [dims for dims in (*(each.shapes or (each.dims,)), *itertools.chain(*read)) if vocab in dims]

    assert kernels and not [(each.op, whole(each)) for each in products if whole(each)], products
    # A gather bundled with the embedding's, which reads its fp32 table whole, holds that one's array too.
    gathered = [(element, shape) for each in heads if each.op in ("all-gather", "all-gather-done")
                for element, shape in zip(each.arrays, each.shapes, strict=True)]
    assert not [shape for element, shape in gathered if element == "bf16" and vocab in shape], gathered
    assert axis == "expert" or {("bf16", (20, width)) for width in (32, 48)} <= set(gathered), gathered


# --------------------------------------------------------------------------
# The gate on the student's cross entropy
# --------------------------------------------------------------------------


def gate_of(logits, losses, gate: str):
    """EAFT's and ASFT's weight of each token's cross entropy, written out: the target's probability, or the
    entropy of the 20 likeliest columns or of every one over ln 20, at most 1."""
    if gate == "none":
        return jnp.ones_like(losses)
    if gate == "probability":
        return jnp.exp(-losses)
    kept = min(20, logits.shape[-1])
    log_p = jax.nn.log_softmax(jnp.sort(logits, axis=-1)[..., -kept:] if gate == "entropy_top20" else logits)
    return jnp.clip(-jnp.sum(jnp.exp(log_p) * log_p, axis=-1) / np.log(kept), 0.0, 1.0)


@pytest.mark.parametrize(("gate", "tile"), [
    ("none", (8, 12)), ("probability", (3, 12)), ("entropy_top20", (3, 12)), ("entropy_full", (8, 12))])
def test_a_head_tiled_by_columns_distills_as_its_whole_logits_do(gate, tile):
    """Both heads read a tile of columns at a time (`chunked.head_distillation`), tiles that divide neither
    the vocabulary nor, at 3 tokens, a row of positions, give each token's cross entropy, log normalizer,
    temperature-1.7 KL and gate, their gradient and a forward tangent on par with the whole logits written
    out without the excluded column (check 1, the truth in float64); a prompt weighing nothing is skipped, a
    position whose teacher is not finite or is left out teaches nothing, and no product reads every column."""
    rows, positions, vocab = 4, 6, 37
    keys = jax.random.split(jax.random.key(77), 5)
    states, table, reference, reference_table = (0.4 * jax.random.normal(key, shape) for key, shape in zip(
        keys, ((rows, positions, 8), (vocab, 8), (rows, positions, 13), (vocab, 13)), strict=False))
    reference = jnp.asarray(reference).at[1, 4, 0].set(jnp.nan)
    targets = jax.random.randint(keys[4], (rows, positions), 0, vocab - 1, jnp.int32)
    weights = jnp.ones((rows, positions)).at[:, :2].set(0.0)
    kept = jnp.ones((rows, positions), bool).at[0, 3].set(False)

    def tiled(states, table):
        heads = (OutputTable(leaf, vocab_major=True, precision=jax.lax.Precision.HIGHEST)
                 for leaf in (table, reference_table))
        (losses, _, log_z), read = chunked.head_distillation(
            states, next(heads), targets, weights, reference, next(heads), kept, 1.7, tile=tile, predict=True,
            excluded=vocab - 1, gate=gate)
        return (losses, log_z, read.divergence, read.finite,
                jnp.ones_like(losses) if read.gate is None else read.gate)

    def whole(states, table):
        logits, theirs = (jnp.einsum("bsd,vd->bsv", side, columns[:-1], precision=jax.lax.Precision.HIGHEST)
                          for side, columns in ((states, table), (reference.astype(states.dtype),
                                                                  reference_table.astype(states.dtype))))
        finite = kept & jnp.all(jnp.isfinite(theirs), axis=-1)
        losses = categorical.cross_entropy(logits, targets)
        divergence = categorical.kl_divergence(logits / 1.7, jnp.where(finite[..., None], theirs, 0) / 1.7)
        return (losses, jax.nn.logsumexp(logits, axis=-1), divergence, finite,
                jax.lax.stop_gradient(gate_of(logits, losses, gate)))

    def run(terms, states, table):
        def loss(states, table):
            losses, log_z, divergence, finite, weight = terms(states, table)
            divergence = jnp.where(finite, divergence, 0)
            return jnp.sum(weights * (weight * losses + 0.05 * log_z**2 + 0.2 * divergence)), tuple(
                term[:, 2:] for term in (losses, log_z, divergence, weight))

        (_, read), gradient = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(states, table)
        moves = 0.1 * states[::-1], 0.1 * table[::-1]
        return read, gradient, jax.jvp(lambda *at: loss(*at)[1][:3], (states, table), moves)[1]

    def drawn(seed: int):
        moves = jax.random.split(jax.random.key(seed + 100))
        return tuple(leaf * (1 + 0.05 * jax.random.normal(key, leaf.shape))
                     for key, leaf in zip(moves, (states, table), strict=True))

    def truth(states, table):
        with jax.enable_x64(new_val=True):
            return jax.jit(functools.partial(run, whole))(*widened((states, table)))

    assert_as_exact(jax.jit(functools.partial(run, tiled)), as_given(jax.jit(functools.partial(run, whole))),
                    drawn, f"a column-tiled distillation, gate {gate}", seeds=16, truth_fn=as_given(truth))
    (losses, *_, finite, _), held = tiled(states, table), whole(states, table)
    np.testing.assert_array_equal(finite, held[3])
    # A slice of two whole columns of positions is the prompt's alone.
    assert tile[0] < 2 * rows or not np.any(losses[:, :2])
    graph = jax.make_jaxpr(functools.partial(run, tiled))(states, table)
    read = [equation.outvars[0].aval.shape for equation in equations(graph)
            if equation.primitive.name == "dot_general"]
    assert read and all(vocab not in shape for shape in read), read


def test_a_teacher_row_of_a_nan_beside_a_large_logit_pulls_back_in_the_meaning_as_the_uniform_teacher():
    """A teacher whose rows each hold a NaN beside a logit of 100 teaches as the uniform teacher (the KL of a
    non-finite row): the tiled distillation's meaning (`_distill_tiled._distill_meaning`, the statement
    `derivatives.bind` holds every order of) pulls
    back at unit temperature as the uniform teacher's KL written out (row 19818: the row's finite logits
    read at the uniform peak of 0 overflowed, and the reverse of the KL's discarded branch read them as
    NaN)."""
    rows, positions, vocab = 2, 4, 37
    keys = jax.random.split(jax.random.key(5), 3)
    states, table = (0.4 * jax.random.normal(key, shape) for key, shape in zip(
        keys, ((rows, positions, 8), (vocab, 8)), strict=False))
    reference = jnp.zeros((rows, positions, 3)).at[..., 0].set(1.0)
    reference_table = jnp.zeros((vocab, 3)).at[0, 0].set(jnp.nan).at[1, 0].set(100.0)
    targets = jax.random.randint(keys[2], (rows, positions), 0, vocab, jnp.int32)
    weights = jnp.ones((rows, positions))
    plain, predict, unit_temperature = chunked._Columns(None, None), False, True

    def meaning(states):
        from dew.objectives.lm import _distill_tiled

        _, _, _, _, divergence, _ = _distill_tiled._distill_meaning(
            (4, 12), (jax.lax.Precision.HIGHEST,) * 2, None, predict, "none", unit_temperature, ((), ()),
            ((), ()), (), 1, 1, 1, states, table, targets, weights, weights > 0, jnp.ones(targets.shape),
            reference, None, None, plain, reference_table, plain)
        return jnp.sum(divergence)

    def uniform(states):
        logits = jnp.einsum("bsd,vd->bsv", states, table, precision=jax.lax.Precision.HIGHEST)
        return jnp.sum(categorical.kl_divergence(logits, jnp.zeros_like(logits)))

    trees_near(jax.grad(meaning)(states), jax.grad(uniform)(states), "a non-finite teacher row's pullback",
               scaled=1e-5)


def bf16_heads():
    """A student's and a teacher's bf16 states and heads of 256 columns, the targets and weights a
    distillation reads, a prompt's four positions weighing nothing."""
    rows, positions, features, vocab = 2, 16, 128, 256
    keys = jax.random.split(jax.random.key(42), 5)
    states, reference = ((0.5 * jax.random.normal(key, (rows, positions, features))).astype(jnp.bfloat16)
                         for key in keys[:2])
    table, theirs = ((0.2 * jax.random.normal(key, (vocab, features))).astype(jnp.bfloat16)
                     for key in keys[2:4])
    targets = jax.random.randint(keys[4], (rows, positions), 0, vocab, jnp.int32)
    weights = jnp.ones((rows, positions), jnp.float32).at[0, :4].set(0.0)
    return states, reference, table, theirs, targets, weights


def test_a_tempered_distillations_heads_take_the_fused_launch_and_a_capped_students_pin_refuses_it():
    """A bf16 head distilled at temperature 1.5 (`chunked.head_distillation`), whose temperature scales its KL
    alone: its vocabulary tiles' terms take Rime's fused launch unnamed on an sm90
    (`_distill_tiled._distill_tile_terms`, row 20126); a student head with a soft cap, which Rime's loss
    computes none of, refuses a `linear_ce='rime'` pin under `terms`."""
    states, reference, table, theirs, targets, weights = bf16_heads()
    teacher = OutputTable(theirs, vocab_major=True, precision=chunked.BF16)

    def pulled(student):
        # Its gradient's forward (`_distill_fwd`), which reads each tile's terms as its launch takes them.
        def loss(states):
            (losses, _, _), _ = chunked.head_distillation(
                states, student, targets, weights, reference, teacher, weights > 0, 1.5, tile=(8, 128),
                predict=True)
            return jnp.sum(losses)

        return jax.grad(loss)(states)

    plain = OutputTable(table, vocab_major=True, precision=chunked.BF16)
    with generation.assumed("sm90"), generation.routes() as routes:
        jax.eval_shape(functools.partial(pulled, plain))
    taken = [route.kernel for route in routes if route.choice == generation.Choice.LINEAR_CE]
    assert "rime" in taken, routes
    capped = OutputTable(table, vocab_major=True, precision=chunked.BF16, softcap=20.0)
    with (generation.assumed("sm90"), generation.chosen(linear_ce="rime"),
          pytest.raises(selection.KernelRefused) as refused):
        jax.eval_shape(functools.partial(pulled, capped))
    assert refused.value.first.code == "terms", refused.value


@pytest.mark.parametrize(("temperature", "gate", "spoiled"), [
    (1.0, "entropy_top20", float("nan")), (1.5, "none", float("inf")), (1.5, "entropy_full", None)],
    ids=["a NaN teacher row, gated", "an inf teacher row, tempered", "tempered, its full entropy"])
def test_a_bf16_distillation_on_the_fused_head_reads_and_pulls_back_as_xlas(temperature, gate, spoiled):
    """A bf16 head distilled from a bf16 teacher (`chunked.head_distillation`) where its fused loss is chosen
    (`linear_ce='rime'`, an sm90's launches: the KL's cotangent formed beside the cross
    entropy's, `_ForwardKL`) on par with XLA's head: its loss, KL, gate, predictions and teacher's finiteness,
    and its gradients, at unit temperature or tempered, a teacher row non-finite or none (row 19818)."""
    states, reference, table, theirs, targets, weights = bf16_heads()
    if spoiled is not None:
        reference = reference.at[1, 3, 0].set(jnp.bfloat16(spoiled))

    def read(choice: str):
        def loss(states, table):
            heads = (OutputTable(leaf, vocab_major=True, precision=chunked.BF16) for leaf in (table, theirs))
            with generation.assumed("sm90"), generation.chosen(linear_ce=choice):
                (losses, top, _), read = chunked.head_distillation(
                    states, next(heads), targets, weights, reference, next(heads), weights > 0, temperature,
                    tile=(8, 128), predict=True, gate=gate)
            weight = jnp.ones_like(losses) if read.gate is None else read.gate
            return jnp.sum(weights * (weight * losses + 0.03 * read.divergence)), (top, read.divergence,
                                                                                    read.finite, weight)

        return jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(states, table)

    ((value, (top, divergence, finite, weight)), pulled), ((held, terms), xla) = read("rime"), read("xla")
    np.testing.assert_array_equal(top, terms[0])
    np.testing.assert_array_equal(finite, terms[2])
    trees_near((divergence, weight), (terms[1], terms[3]), "the fused head's KL and gate", scaled=5e-5)
    trees_near(value, held, "the fused head's loss", scaled=1e-3)
    trees_near(pulled, xla, "the fused head's gradients", scaled=5e-3)


def test_a_bf16_distillation_of_a_float64_temperature_pulls_back_at_its_width_whatever_head_it_chooses():
    """A bf16 head distilled at a float64 temperature of 1e-50 (`chunked.head_distillation`) pulls back as
    XLA's head does where the fused loss is chosen (`linear_ce='rime'`, an sm90's launches):
    its KL's arithmetic float64's, which the template's f32 epilogue (`_ForwardKL`) does not hold, so its
    backward stays off the template (row 19818: the fused backward took it, its products refusing the call
    under x64)."""
    states, reference, table, theirs, targets, weights = bf16_heads()
    with jax.enable_x64(new_val=True):
        temperature = jnp.asarray(1e-50, jnp.float64)

        def pulled(choice: str):
            def loss(states, table):
                heads = (OutputTable(leaf, vocab_major=True, precision=chunked.BF16)
                         for leaf in (table, theirs))
                with generation.assumed("sm90"), generation.chosen(linear_ce=choice):
                    _, read = chunked.head_distillation(states, next(heads), targets, weights, reference,
                                                        next(heads), weights > 0, temperature, tile=(8, 128),
                                                        predict=False, gate="none")
                return jnp.sum(weights.astype(jnp.float64) * temperature * read.divergence)

            return jax.grad(loss, argnums=(0, 1))(states, table)

        trees_near(pulled("rime"), pulled("xla"), "a float64 temperature's gradients", scaled=1e-5)


def test_a_distilling_heads_cross_entropy_pulls_no_teacher_product_back():
    """The gradient of the student's cross entropy alone, read beside the teacher's head, runs no product of
    the teacher's 13 features."""
    def cross_entropy(states, table):
        head, teachers = (OutputTable(leaf, vocab_major=True) for leaf in (table, jnp.ones((37, 13))))
        (losses, *_), _ = chunked.head_distillation(
            states, head, jnp.zeros((4, 6), jnp.int32), jnp.ones((4, 6)), jnp.ones((4, 6, 13)), teachers,
            jnp.ones((4, 6), bool), 1.0, tile=(4, 12), predict=False)
        return jnp.sum(losses)

    pull = jax.vjp(cross_entropy, jnp.ones((4, 6, 8)), jnp.ones((37, 8)))[1]
    read = [variable.aval.shape for equation in equations(jax.make_jaxpr(pull)(jnp.float32(1.0)))
            if equation.primitive.name == "dot_general" for variable in equation.invars]
    assert read and all(13 not in shape for shape in read), read


def assistant_batch() -> dict:
    """The fixture's batch, its rows an assistant's from position 5: a prompt's tile weighs nothing."""
    tokens = jnp.asarray(fixture()["tokens"])
    return {TEXT_KEY: tokens, ROLES_KEY: jnp.full(tokens.shape, int(Role.USER), jnp.int32).at[:, 5:].set(
        int(Role.ASSISTANT))}


def assistant_loss(model, prefix: str | None = None, **settings) -> LMObjective:
    """`model`'s loss on the assistant's tokens, over the fixture's variables under `prefix`."""
    held = {} if prefix is None else {"variables": tree(fixture(), prefix)}
    return LMObjective(model, SEQ, loss_role=Role.ASSISTANT, ema_decay=None, **{**held, **settings})


def gated(student: LMObjective, gate: str, head_tile="whole", **settings) -> DistillationObjective:
    """`student`'s cross entropy under `gate` beside 0.03 of its KL from the fixture's teacher."""
    return DistillationObjective(student, assistant_loss(models()[1], "teacher/", head_tile=head_tile),
                                 **{"alpha": 0.03, "ce_gate": gate, "additive": True, **settings})


def gated_truth(objective: DistillationObjective, batch: dict, gate: str, combined=None):
    """`truth(params)`, a gated distillation's `scored` in float64 written out on both models' whole logits:
    the gate held out of the gradient, over the assistant's tokens. `combined(losses, exits)` is a looped
    student's expected loss and what the gate leaves out, by its passes' losses and its exits (its last
    pass's and nothing by default)."""
    student, teacher = (side.model.clone(dtype=jnp.float64)
                        for side in (objective.student, objective.teacher))
    ids, targets = batch[TEXT_KEY][:, :-1], batch[TEXT_KEY][:, 1:]
    scored_here = batch[ROLES_KEY][:, 1:] == int(Role.ASSISTANT)

    @jax.jit
    def run(params):
        def mean(term):
            return jnp.sum(jnp.where(scored_here, term, 0.0)) / jnp.sum(scored_here)

        def loss(trainable):
            variables, exits = objective.student_variables({**params, "params": trainable}), None
            if combined is None:
                logits = [student.apply(variables, ids, train=True)]
            else:
                last, sown = student.apply(variables, ids, train=True, mutable=[EXITS],
                                           method="hidden_states")
                exits = student.exit_passes(sown)
                logits = [student.apply(variables, states, method="logits_from_hidden")
                          for states in (*exits.states, last)]
            losses = [categorical.cross_entropy(read, targets) for read in logits]
            weight = jax.lax.stop_gradient(gate_of(logits[-1], losses[-1], gate))
            expected, ungated = (losses[-1], 0.0) if combined is None else combined(losses, exits)
            kl = categorical.kl_divergence(logits[-1], teacher.apply(params[TEACHER], ids, train=False))
            return mean(weight * expected + ungated + 0.03 * kl), {
                "distill/gate_mean": mean(weight), "ce": mean(losses[-1])}

        return jax.value_and_grad(loss, has_aux=True)(params["params"])

    def truth(params):
        with jax.enable_x64(new_val=True):
            return run(widened(params))

    return truth


GATED = ("distill/gate_mean", "ce")


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("gate", "split"), [
    ("entropy_top20", True), ("entropy_full", False), ("probability", False),
], ids=["entropy_top20, over two devices", "entropy_full", "probability"])
def test_an_additive_gated_distillation_matches_its_terms_written_out(gate, split):
    """The assistant's cross entropy weighed by a gate that takes no gradient, plus the KL: its loss, its
    metrics and its gradient with both heads tiled, a tile of the prompt skipped, alone or over two devices,
    are on par with the whole logits' (check 1, the truth written out in float64, `gated_truth`)."""
    batch, (student, _) = assistant_batch(), models()
    tiled, whole = (gated(assistant_loss(student, "student/", head_tile=tile), gate, tile)
                    for tile in ((4, VOCAB), "whole"))
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])

    def run(objective):
        def terms(params):
            (loss, metrics), gradient = scored(objective, params, batch)
            return (loss, {name: metrics[name] for name in GATED}), gradient
        return jax.jit(terms)

    split_run = run(tiled)

    @as_given
    def over_two(params):
        with jax.set_mesh(mesh):
            return split_run(jax.device_put(params, NamedSharding(mesh, P())))

    params = nn.unbox(whole.init(jax.random.key(0)))
    assert_as_exact(over_two if split else split_run, as_given(run(whole)), drawn_parameters(params),
                    f"gated additive {gate}", seeds=24, truth_fn=as_given(gated_truth(whole, batch, gate)))


def expected_over_exits(losses, exits):
    _, expected, entropy = exit_objective(losses, exits.logits, 0.1, jnp.float64)
    return expected, -0.1 * entropy


@pytest.mark.parametrize(("settings", "gate", "combined"), [
    ({"pass_weights": (0.0, 1.0)}, "probability", lambda losses, exits: (losses[1], 0.0)),
    ({"pass_weights": "mean", "head_tile": (4, VOCAB)}, "entropy_top20",
     lambda losses, exits: ((losses[0] + losses[1]) / 2, 0.0)),
    ({"exit_entropy": 0.1}, "probability", expected_over_exits),
], ids=["last pass", "mean of the passes", "expected over its exits"])
def test_a_gate_weighs_a_looped_students_combined_loss(settings, gate, combined):
    """A gate read off the last pass weighs the student's losses as its passes combine them, by fixed
    weights, their mean or the exits' distribution, whose entropy it leaves alone (`gated_truth`)."""
    loop = Loop(2, layers=(0, 2), step_norm=False, exits=True, exit_gate="exit_entropy" in settings,
                rule=ResidualReads(block_size=1, read_at=TimeReads(knots=2), memory_lanes=0))
    batch = assistant_batch()
    objective = gated(assistant_loss(models()[0].clone(loop=loop), **settings), gate)
    params = nn.unbox(objective.init(jax.random.key(11)))
    ((loss, _), gradient), ((expected, _), pulled) = (
        run(params) for run in (functools.partial(scored, objective, batch=batch),
                                gated_truth(objective, batch, gate, combined)))
    trees_near(loss, expected, f"{gate} over {settings}", scaled=1e-4)
    trees_near(gradient, pulled, f"{gate} over {settings}, gradient", scaled=1e-3)


def test_a_gate_leaves_the_students_other_terms_whole():
    """A z-loss beside a gated cross entropy whose targets are weighed by their normalized probability adds
    the loss and gradient it adds to the student's own ungated loss."""
    batch, (student, _) = assistant_batch(), models()

    def added(objective_of):
        with_z, without_z = (objective_of(assistant_loss(
            student, "student/", head_tile=(4, VOCAB), z_loss=z_loss,
            token_weights=ProbabilityWeights(floor=0.1, normalized=True))) for z_loss in (1e-2, 0.0))
        params = nn.unbox(with_z.init(jax.random.key(6)))
        return jax.tree.map(jnp.subtract, *(
            (loss, gradient) for (loss, _), gradient in (scored(objective, params, batch)
                                                         for objective in (with_z, without_z))))

    loss, gradient = added(lambda student: gated(student, "entropy_top20"))
    alone, pulled = added(lambda student: student)
    assert float(alone) > 0
    trees_near(loss, alone, "a gated distillation's z-loss", scaled=1e-5)
    trees_near(gradient, pulled, "a gated distillation's z-loss gradient", scaled=1e-4)


# --------------------------------------------------------------------------
# Validation at chosen depths
# --------------------------------------------------------------------------


def depth_loop(steps: int, **settings) -> Loop:
    return Loop(steps, layers=(0, 2), step_norm=False, **settings, rule=ResidualReads(
        block_size=1, read_at=TimeReads(knots=2), memory_lanes=0, previous_weight=0.25))


def deep_student(**settings) -> LMObjective:
    return assistant_loss(models()[0].clone(loop=depth_loop(4)), head_tile=(4, VOCAB), val_primary_pass=2,
                          **{"val_passes": (1, 2, 4), **settings})


def warming_student() -> LMObjective:
    """An indexer's warmup under a loop, its sparse attention's index trained first."""
    mixer = {"class": "mla", "fields": {
        "q_lora_rank": 8, "kv_lora_rank": 8, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8,
        "index_topk": None, "index_n_heads": 2, "index_head_dim": 16}}
    model = CausalTransformer(vocab_size=VOCAB, emb_features=32, num_layers=2, num_heads=2, head_dim=16,
                              mlp_features=64, max_seq_len=SEQ, loop=depth_loop(2), mixer=mixer)
    return LMObjective(model, SEQ, ema_decay=None, indexer=IndexerTraining("warmup"), val_passes=(1, 2),
                       val_primary_pass=1)


@pytest.mark.parametrize("scoring", [
    lambda: deep_student(val_passes=()),
    lambda: gated(deep_student(), "entropy_top20", (4, VOCAB), alpha=0.5, student_validation=True),
    lambda: gated(deep_student(), "entropy_top20", (4, VOCAB), alpha=0.5),
    lambda: gated(deep_student(val_passes=()), "entropy_top20", (4, VOCAB), alpha=0.5),
    lambda: assistant_loss(models()[0].clone(loop=depth_loop(2, exits=True)), pass_weights=(0.5, 0.5),
                           val_passes=(1, 2), val_primary_pass=1),
    warming_student,
], ids=["a primary depth alone", "a distillation scored as its student", "a distillation scored whole",
        "a distillation's primary depth alone", "fixed pass weights", "an indexer's warmup"])
def test_a_validation_scores_each_depth_it_names_and_reads_its_primary_one(scoring):
    """A validation reports the loss and perplexity of each pass count `val_passes` names and no other, each
    what a batch of that count (`LOOP_PASSES`) scores, and its own at `val_primary_pass`, with metrics or
    without, both off one forward of the student a depth, which its program traces once (row 19698: a
    distillation scored whole ran the student in its loss's program and its metrics' each); a distillation
    scored as its student reads the student's; and the pass ahead that compiles it reads the shapes alone."""
    objective, batch = scoring(), assistant_batch()
    distills = isinstance(objective, DistillationObjective)
    student = objective.student if distills else objective
    assert isinstance(student, LMObjective)
    params = nn.unbox(objective.init(jax.random.key(3)))
    own = objective.student_variables(params) if distills else params
    mesh, step = MeshSpec().build(jax.devices()[:1]), step_at(0, key=4)

    def scores(*metrics) -> dict:
        found = Evaluation.run(objective, params, replayed(lambda _: iter([batch])), key=4, metrics=metrics,
                               step=0, mesh=mesh, split="val", loss=True).scalars
        return {name: float(value) for name, value in found.items()}

    def at(scoring, variables, passes: int) -> float:
        given = {**batch, LOOP_PASSES: jnp.int32(passes)}
        return float(scoring.reduce_loss(scoring.validation_loss(variables, given, step)[0])[0])

    traced, forward = [], LMObjective.token_scores

    def counted(self, *args, **kwargs):
        if self is student:
            traced.append(self)
        return forward(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(LMObjective, "token_scores", counted)
        joint = scores(Perplexity())
    alone = scores()
    named = {f"val/pass_{passes}/": passes for passes in student.val_passes}
    assert len(traced) == 1 or not named, len(traced)
    assert {name for name in joint if "pass_" in name} == {
        f"{prefix}{metric}" for prefix in named for metric in ("loss", "perplexity")}
    for prefix, passes in {**named, "val/": student.val_primary_pass}.items():
        loss, deep = at(objective, params, passes), at(student, own, passes)
        assert (loss == deep) is not (distills and not objective.student_validation)
        trees_near([alone[f"{prefix}loss"], joint[f"{prefix}loss"]], [loss, loss], prefix, scaled=1e-5)
        if student.indexer is None:  # A warmup's loss holds its index's too.
            trees_near(joint[f"{prefix}perplexity"], np.exp(deep), prefix, scaled=1e-5)
    for metric in ("loss", "perplexity"):
        assert len({joint[f"{prefix}{metric}"] for prefix in named}) == len(named)
    if not named:
        perplexity = Perplexity()
        for passes in (1, 2):
            read = student.evaluate(own, {**batch, LOOP_PASSES: jnp.int32(passes)}, step)
            trees_near(perplexity.finalize(perplexity(read, batch)), np.exp(at(student, own, passes)),
                       f"a batch of {passes} passes", scaled=1e-5)
    if distills:
        with collecting() as compiled:
            warmed_ahead(objective, shapes_of(params), replayed(lambda _: iter([batch, batch])), mesh,
                         key=shapes_of(jax.random.key(4)), schedule=shapes_of(jnp.int32(0)), averaged=None,
                         metrics=(), loss=True)
        assert compiled


@pytest.mark.parametrize("metric", [False, True], ids=["no metric", "a metric"])
@pytest.mark.parametrize(("scored", "joint"), [
    (None, False), (((1, 2, 4),), False), (((1, 2),), False), (((1, 2, 3, 4),), False),
    (((1, 2, 4), (1, 2, 3, 4)), False), (None, True), (((1, 2, 4),), True),
], ids=["its output alone", "its loss depths", "fewer depths", "a depth more", "a depth one batch adds",
        "its output alone, joint scores its own", "its loss depths, joint scores its own"])
def test_a_students_own_evaluate_keeps_its_scores_where_a_mixed_validation_asks_its_loss_beside_them(
        scored, joint, metric):
    """A looped student whose `evaluate` is its own (an LM's subclass: its own scores of its output, and of
    each depth `scored` names for a batch where it names any, the depths it validates or others, one batch's
    beside another's) keeps them where a mixed distillation's validation asks its loss, with a metric or none,
    its joint scores the LM's or its own: the loss the distillation's at each of the student's `val_passes`
    depths (1, 2, 4) and at its primary one over every batch, whatever depths its scores name; each depth its
    scores name its own metric over the batches naming it, one they name alone no loss, one its loss names
    alone no metric; only an `evaluate` the LM's reports of a prediction reproduce shares its prediction with
    the loss (`LMObjective.prediction_scores`; rows 19757, 19760, 19767, 19813, 19814: the joint scores
    replaced the subclass's, its depths' losses fell to the primary, a depth its scores named alone was
    dropped, a student's joint scores of its own were the LM's, a depth one batch named shifted the next)."""
    from dew.artifacts import TokenScores
    from dew.objectives.passes import PassReports

    def own(scores, value: float) -> TokenScores:
        assert isinstance(scores, TokenScores)
        return TokenScores(jnp.full_like(scores.losses, value), scores.weights, scores.correct)

    first = assistant_batch()
    batches = [{**first, TEXT_KEY: jnp.roll(first[TEXT_KEY], shift, axis=1)}
               for shift in range(len(scored or [()]))]

    class OwnScores(LMObjective):
        def evaluate(self, params, batch, step):
            produced = super().evaluate(params, batch, step)
            assert isinstance(produced, tuple)
            main = own(produced[0], 7.0)
            if scored is None:
                return main
            # Its batch's depths, read on the host where they differ batch to batch.
            named = scored[0] if len(scored) == 1 else scored[next(
                at for at, held in enumerate(batches) if np.array_equal(batch[TEXT_KEY], held[TEXT_KEY]))]
            return main, PassReports(tuple((None, own(produced[0], float(depth))) for depth in named), named)

    class OwnJoint(OwnScores):
        def _validation_scores(self, params, batch, step):
            return super()._validation_scores(params, batch, step)[0], self.evaluate(params, batch, step)

    student = (OwnJoint if joint else OwnScores)(
        models()[0].clone(loop=depth_loop(4)), SEQ, loss_role=Role.ASSISTANT, ema_decay=None,
        head_tile=(4, VOCAB), val_passes=(1, 2, 4), val_primary_pass=2)
    objective = gated(student, "entropy_top20", (4, VOCAB), alpha=0.5)
    assert (student.joint_scores is not None, deep_student().joint_scores is not None) == (joint, True)
    params = nn.unbox(objective.init(jax.random.key(3)))
    found = Evaluation.run(objective, params, replayed(lambda _: iter(batches)), key=4,
                           metrics=(Perplexity(),) if metric else (), step=0,
                           mesh=MeshSpec().build(jax.devices()[:1]), split="val", loss=True).scalars
    lost = {f"val/pass_{depth}/": depth for depth in student.val_passes}
    read = {f"val/pass_{depth}/": float(depth) for named in (scored or ()) for depth in named if metric}
    assert {name for name in found if "pass_" in name} == {
        *(f"{prefix}loss" for prefix in lost), *(f"{prefix}perplexity" for prefix in read)}
    assert ("val/perplexity" in found) is metric
    for prefix, depth in {**lost, "val/": student.val_primary_pass}.items():
        statistics = [objective.validation_loss(params, {**batch, LOOP_PASSES: jnp.int32(depth)},
                                                step_at(0, key=4))[0] for batch in batches]
        summed = functools.reduce(lambda total, more: jax.tree.map(jnp.add, total, more), statistics)
        loss = objective.reduce_loss(summed)[0]
        trees_near(float(found[f"{prefix}loss"]), float(loss), f"{prefix}loss", scaled=1e-5)
    for prefix, value in {**read, **({"val/": 7.0} if metric else {})}.items():
        trees_near(float(found[f"{prefix}perplexity"]), math.exp(value), f"{prefix}perplexity", scaled=1e-5)


@pytest.mark.parametrize(("changes", "settings"), [
    ({"loop": Loop(3, layers=(0, 2), exit_gate=True, exit_threshold=0.6)}, {}),
    ({"num_layers": 4, "kv_shared_layers": (3,), "loop": Loop(2, layers=(1, 3), step_norm=False)}, {}),
    ({"loop": Loop(2, layers=(0, 2), step_norm=False)}, {"adaptation": ChunkAdaptation(layers=(0,))}),
], ids=["a loop that exits by its gate", "a coda sharing the loop's keys", "adapted layers"])
def test_a_model_whose_depth_is_not_its_pass_count_validates_at_none(changes, settings):
    with pytest.raises(ValueError):
        LMObjective(models()[0].clone(**changes), SEQ, val_passes=(1, 2), **settings)


# --------------------------------------------------------------------------
# A teacher sharing its student's frozen leaves
# --------------------------------------------------------------------------


class UnreadLeaf:
    """A host's leaf that no one reads."""

    def __init__(self, leaf):
        self.shape, self.dtype, self.ndim = leaf.shape, leaf.dtype, leaf.ndim

    def read(self, _index=None):
        raise AssertionError("a leaf the teacher shares was read")


def test_a_distillation_sharing_what_a_scanned_staged_store_holds_frozen_alike_shares_it_on_its_layers():
    """A teacher sharing what its student holds frozen alike (`shared_frozen="matching"`), both held as a
    scanned decode's store stacks its layers by stage (`staged_owned`, `stages/layers_0_1`), shares each
    such leaf at the path its draw and axes read it by (`layers_N`, `stored_layers`), so its axes, its held
    tree and its draw of that or of its own take it, the teacher's holding none of them (the review of row
    20863's head: the stacked `stages/...` paths, which neither reads, were refused)."""
    from dew.nn.projections import staged_owned

    model = decoder(num_layers=2, num_heads=2, num_kv_heads=2, head_dim=8, dtype="bfloat16")
    with generation.chosen(layer_scan="scanned"):
        held = nn.unbox(model.init(jax.random.key(3), jnp.ones((1, 8), jnp.int32)))
        stored = staged_owned(model, jax.tree.map(jnp.array, held))
        assert "stages" in stored["params"], sorted(stored["params"])
        student, teacher = (LMObjective(model, 8, ema_decay=None, variables=variables) for variables in (
            freeze(stored, lambda path: "stages" not in path), stored))
        shared = DistillationObjective(student, teacher, alpha=0.25, shared_frozen="matching")
        assert shared.shared_frozen and not any("stages" in path for path in shared.shared_frozen)
        assert {path[0] for path in shared.shared_frozen} == {"layers_0", "layers_1"}
        assert shared.parameter_axes
        # As a trainer takes it: its held tree, and that tree drawn; and drawn from its own.
        held = shared.held_variables()
        assert held is not None and set(flatten_dict(dict(held[TEACHER]["params"]))).isdisjoint(
            shared.shared_frozen)
        drawn = [shared.init(jax.random.key(0), held), shared.init(jax.random.key(0))]
    for tree in drawn:
        assert set(flatten_dict(dict(tree[TEACHER]["params"]))).isdisjoint(shared.shared_frozen)


@pytest.mark.mesh(devices=2)
def test_a_distillation_of_held_decoders_draws_its_state_over_a_pipelines_explicit_stages():
    """A distillation of two decoders each holding its weights (`LMObjective(variables=)`), its state drawn
    over two pipeline stages of an explicit mesh (`MeshSpec(stage=2, explicit=("stage",))`) from the
    stage-split banks its trainer hands each model's draw (`execution.staged_held`), draws both models: each
    cuts its banks onto its stored layers as its own draw does (row 20944: the distillation handed them read
    lazily, a row sliced across the explicit stage axis, `ShardingTypeError`)."""
    model = decoder(num_layers=4, num_heads=2, num_kv_heads=2, head_dim=8)
    held = nn.unbox(model.init(jax.random.key(3), jnp.ones((1, 8), jnp.int32)))
    student, teacher = (LMObjective(model, 8, ema_decay=None, variables=held) for _ in range(2))
    objective = DistillationObjective(student, teacher, alpha=0.25)
    trainer = trainer_of(objective, mesh=MeshSpec(stage=2, explicit=("stage",)).build(jax.devices()[:2]))
    # Placed as its run places it: its start's program draws it over the stage-split banks.
    state = trainer.place()[0]
    assert {"params", TEACHER} <= set(state.variables), sorted(state.variables)


@pytest.mark.mesh(devices=8)
def test_a_distillation_matching_a_host_banked_teacher_over_explicit_stages_reads_only_the_rows_it_keeps():
    """A distillation sharing what its student holds frozen alike (`shared_frozen="matching"`) with a teacher
    whose layers lie in one bank by stage in pinned host memory, split over an Explicit stage axis, draws the
    teacher from its own rows alone: the student's frozen layers shared, never read, the rest each cut on the
    stage that holds it and fetched alone, as held, directly and as a trainer's start draws it (row 20984:
    every row was cut before the shared ones were pruned, each sliced across the Explicit axis in host
    memory, which was refused; rows 21004 and 21006: a start's draw read the held rows so still, and the
    witness saw no transfer of the draw itself)."""
    from dew.nn.backbones.layer_names import stacked_rows

    model = decoder(num_layers=4, num_heads=2, num_kv_heads=2, head_dim=8)
    held = nn.unbox(model.init(jax.random.key(3), jnp.ones((1, 8), jnp.int32)))
    mesh = MeshSpec(stage=2, explicit=("stage",)).build(jax.devices()[:2])
    (site,) = model.stage_sites(held, 2)
    split = {name: site.view.stage_form(name, dict(tree), stacked_rows) for name, tree in held.items()}

    def placed(path, leaf):
        hosted = any(getattr(key, "key", None) == "stages" for key in path)
        return jax.device_put(leaf, NamedSharding(mesh, P("stage") if hosted else P(),
                                                  memory_kind="pinned_host" if hosted else None))

    hosted = jax.tree_util.tree_map_with_path(placed, split)
    teacher = LMObjective(model, 8, ema_decay=None, variables=hosted)
    student = LMObjective(model, 8, ema_decay=None, variables=freeze(
        held, lambda path: not {"layers_0", "layers_1"} & {str(part) for part in path}))
    objective = DistillationObjective(student, teacher, alpha=0.25, shared_frozen="matching")
    assert {path[0] for path in objective.shared_frozen} == {"layers_0", "layers_1"}
    with jax.set_mesh(mesh):
        drawn = objective.init(jax.random.key(0))[TEACHER]["params"]
    assert {"layers_0", "layers_1"}.isdisjoint(drawn)
    for layer in ("layers_2", "layers_3"):
        for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(drawn[layer]),
                                     jax.tree.leaves(held["params"][layer]), strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=f"{layer}{path}")
    # The draw a trainer's start traces (`Objective.initializer`, its held rows read in place, `held_read`):
    # a host move for each row the teacher keeps alone, each made by its owner, none by another stage.
    with jax.set_mesh(mesh):
        program = jax.make_jaxpr(objective.initializer)(jax.random.key(0)).jaxpr
    kept = sum(len(jax.tree.leaves(held["params"][layer])) for layer in ("layers_2", "layers_3"))
    assert sorted(_fetches(program)) == ["owner"] * kept, (kept, sorted(_fetches(program)))
    # And the start itself, compiled ahead or placed: its operands the teacher's banks as they lie, split by
    # stage in host memory, the very arrays (row 21009: each copied whole into both stages' memory first).
    def started(objective, mesh, banks) -> tuple[list, list]:
        """What a start over `mesh` reads `banks` from, compiled ahead and placed, its placed state's own
        rows of the teacher checked as held."""
        trainer = trainer_of(objective, mesh=mesh)
        start = trainer._started(resume="never")
        operands = (start.initializer, start.abstract.variables, start.shardings.variables,
                    trainer.device_mesh, start.placing.shared)
        ahead, kept = ([leaf for leaf in jax.tree.leaves(placing(*operands)[1])
                        if leaf.shape in {bank.shape for bank in banks}]
                       for placing in (held_shapes, placed_held))
        state = trainer.place()[0]
        whole = (state if state.form is None else state.form.stored(state)).variables[TEACHER]["params"]
        for layer in ("layers_2", "layers_3"):
            jax.tree.map(np.testing.assert_array_equal, whole[layer], held["params"][layer])
        return ahead, kept

    banks = jax.tree.leaves(hosted["params"]["stages"])
    ahead, kept = started(objective, mesh, banks)
    assert {id(bank) for bank in banks} == {id(leaf) for leaf in kept}
    assert {leaf.sharding for leaf in ahead} == {bank.sharding for bank in banks}
    # Banks another run left on other devices, split by `fsdp` there too, which three do not divide, or on the
    # same ones under other axes (row 21055: taken for the start's own mesh's), or split by `fsdp` and
    # `sequence` together, of which this mesh has one: the stages keep their split of them, and a feature the
    # axes this mesh has that divide it, in host memory, so none is sent another's rows.
    for joined, spec, devices, splitting in (
            (("fsdp",), MeshSpec(stage=2, fsdp=3), jax.devices()[2:], ("stage",)),
            (("fsdp",), MeshSpec(stage=2, tensor=2, explicit=("stage",)), jax.devices()[:4], ("stage",)),
            (("fsdp", "sequence"), MeshSpec(stage=2, fsdp=4), jax.devices(), ("stage", "fsdp"))):
        donor = MeshSpec(stage=2, fsdp=2, sequence=len(joined), explicit=("stage",)).build(
            jax.devices()[:4 * len(joined)])

        def laid(path, leaf, donor=donor, joined=joined):
            staged = path[1].key == "stages"
            return jax.device_put(leaf, NamedSharding(
                donor, P("stage", *[None] * (leaf.ndim - 2), joined) if staged else P(),
                memory_kind="pinned_host" if staged else None))

        left, over = jax.tree_util.tree_map_with_path(laid, split), spec.build(devices)
        ahead, kept = started(DistillationObjective(student, LMObjective(
            model, 8, ema_decay=None, variables=left), alpha=0.25, shared_frozen="matching"), over,
            jax.tree.leaves(left["params"]["stages"]))
        for leaves in (ahead, kept):
            assert {(leaf.sharding.mesh, leaf.sharding.memory_kind, frozenset(
                axis for axis in spec_axes(leaf.sharding.spec) if over.shape[axis] > 1))
                    for leaf in leaves} == {(over, "pinned_host", frozenset(splitting))}
        assert all(shard.data.shape[0] == 1 for leaf in kept for shard in leaf.addressable_shards)


def _fetches(jaxpr):
    """What each move into device memory `jaxpr` makes (`device_put`) is made by: the row's `owner`, a
    conditional's taken branch under the very predicate its row is masked by after (`_masked_by`), which the
    row's value shows is its owner's; another stage's, that branch under any other predicate or the other
    branch; or every stage, outside a conditional."""
    for at, eqn in enumerate(jaxpr.eqns):
        if eqn.primitive.name == "device_put":
            yield "every stage"
        elif eqn.primitive is jax.lax.cond_p:
            other, taken = (sum(1 for _ in _fetches(branch.jaxpr)) for branch in eqn.params["branches"])
            yield from ["another stage"] * other
            yield from ["owner" if _masked_by(jaxpr.eqns, at) else "another stage"] * taken
        else:
            for value in eqn.params.values():
                for each in value if isinstance(value, tuple) else (value,):
                    if isinstance(each, jcore.ClosedJaxpr | jcore.Jaxpr):
                        yield from _fetches(getattr(each, "jaxpr", each))


def _masked_by(equations, at: int) -> bool:
    """Whether what the conditional at `at` of `equations` returns is masked by the predicate it ran under."""
    def named(atoms) -> set:
        return {atom for atom in atoms if isinstance(atom, jcore.Var)}

    alike, conditional = ("convert_element_type", "broadcast_in_dim", "reshape"), equations[at]
    predicate = named(conditional.invars[:1])
    for eqn in reversed(equations[:at]):
        if eqn.primitive.name in alike and predicate & set(eqn.outvars):
            predicate |= named(eqn.invars)
    for eqn in equations:
        if eqn.primitive.name in alike and predicate & named(eqn.invars):
            predicate |= set(eqn.outvars)
    row = set(conditional.outvars)
    for eqn in equations[at + 1:]:
        if row & (takes := named(eqn.invars)):
            if predicate & takes:
                return True
            row |= set(eqn.outvars)
    return False


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("explicit", "cases"), [
    ((), ("its own", "each", "all but one", "beside a trained leaf")),
    (("stage",), ("its own", "each", "each, a deeper teacher's first", "a bfloat16 student averaged")),
], ids=["auto", "explicit"])
def test_a_distillation_over_a_pipelines_stages_trains_as_on_one_device_whatever_its_teacher_shares(
        tmp_path, explicit, cases):
    """A student of frozen layers distilled over two pipeline stages, their axis Auto or Explicit, trains on
    par with one device's run, its teacher holding layers of its own or sharing the student's, each one or all
    but one leaf (`shared_frozen`). Each model's layers are held stacked by stage, a stage's on its own
    devices, and what the teacher shares is held once, the student's (row 20953: the teacher's came banked by
    run, which no pipeline reads; row 20966: the shared leaves were looked for by a one-stage plan, which
    found none). A student training one leaf of one layer holds its layers as they are stored, and its
    teacher that leaf alone. A run saved and resumed holds what it ended with, and its next step is the one
    device's, whose state and whose checkpoint, its teacher banked by its scan in each, the stages go on
    from. A teacher of more layers reads the student's on other stages than hold them, each sent there alone
    (row 21052). A student whose layers train in float32 from bfloat16 weights, averaged as they do, draws
    both from its held layers."""
    def layered(path) -> bool:
        return path[0].startswith("layers_")

    model = decoder(num_layers=4, num_heads=2, num_kv_heads=2, head_dim=8)
    held, other = (nn.unbox(model.init(jax.random.key(seed), jnp.ones((1, 8), jnp.int32))) for seed in (3, 4))
    frozen = freeze(held, lambda path: not layered(path[1:]))
    one, *rest = sorted(leaves_by_path(frozen[FROZEN]))
    partly = freeze(held, lambda path: not layered(path[1:]) or path[1:] == one)
    averaged = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), held)
    # The student's layers under tables of the teacher's own, so its targets are not the student's.
    teacher = {"params": {name: (held if layered((name,)) else other)["params"][name]
                          for name in held["params"]}}
    settings = {"its own": (frozen, ()), "each": (frozen, "matching"), "all but one": (frozen, tuple(rest)),
                "each, a deeper teacher's first": (dict(frozen), "matching"),
                "beside a trained leaf": (partly, "matching"),
                "a bfloat16 student averaged": (averaged, ())}
    deeper = decoder(num_layers=6, num_heads=2, num_kv_heads=2, head_dim=8)
    drawn = nn.unbox(deeper.init(jax.random.key(4), jnp.ones((1, 8), jnp.int32)))["params"]
    longer = {"params": {**drawn, **{name: layer for name, layer in held["params"].items()
                                     if layered((name,))}}}

    def trained(student, shared, mesh, checkpoints=None, steps=1, state=None):
        taught = ((deeper, longer) if student is settings["each, a deeper teacher's first"][0] else
                  (model, teacher))
        objective = DistillationObjective(
            LMObjective(model, 8, ema_decay=0.5 if student is averaged else None, variables=student),
            LMObjective(taught[0], 8, ema_decay=None, variables=taught[1]), alpha=0.25, shared_frozen=shared)
        return trainer_of(objective, checkpoints, mesh=mesh).fit(
            fixed(token_batch(4, 32)), steps=steps, log_every=100, state=state)

    def staged(tree) -> bool:
        """Whether `tree` holds its layers stacked by stage alone, each on the stage axis."""
        return not any(map(layered, flatten_dict(dict(tree)))) and all(
            leaf.sharding.spec[0] == "stage" for leaf in jax.tree.leaves(tree["stages"]))

    single = MeshSpec().build(jax.devices()[:1])
    stages = MeshSpec(stage=2, explicit=explicit).build(jax.devices()[:2])
    alone = {id(student): trained(student, (), single)
             for student in {id(each): each for each, _ in (settings[case] for case in cases)}.values()}
    for case in cases:
        student, shared = settings[case]
        store = Checkpoints(str(tmp_path / "run")) if case == "its own" else None
        state = trained(student, shared, stages, store)
        ended, whole = state.variables, state if state.form is None else state.form.stored(state)
        trees_near(whole.variables["params"], alone[id(student)].variables["params"],
                   f"{case} over two stages", scaled=1e-5)
        if student is averaged:
            assert staged(ended["params"]) and staged(state.ema["params"])
            trees_near(whole.ema, alone[id(student)].ema, "its average over two stages", scaled=1e-5)
            continue
        own = ended[TEACHER]["params"]
        assert {path for path in flatten_dict(dict(own)) if layered(path)} == (
            {one} if case in ("all but one", "beside a trained leaf") else
            {path for path in flatten_dict(dict(drawn)) if path[0] in ("layers_4", "layers_5")}
            if case == "each, a deeper teacher's first" else set()), case
        assert ("stages" in own) == (case == "its own") and (case != "its own" or staged(own)), case
        assert student is partly or staged(ended[FROZEN]), case
        if store is not None:
            again, further = (trained(student, shared, stages, Checkpoints(str(tmp_path / "run")), steps)
                              for steps in (1, 2))
            jax.tree.map(np.testing.assert_array_equal, again.variables, ended)
            one_device = str(tmp_path / "one device")
            handed = trained(student, shared, single, Checkpoints(one_device))
            for said, state, held_in in (("handed over", handed, None),
                                         ("resumed", None, Checkpoints(one_device))):
                went_on = trained(student, shared, stages, held_in, steps=2, state=state)
                assert staged(went_on.variables[TEACHER]["params"]), said
                trees_near(went_on.variables["params"], further.variables["params"], said, scaled=1e-5)


def test_a_distillation_drawn_from_explicitly_empty_trees_draws_both_models_afresh():
    """A distillation drawn with each model's tree given empty (`init(key, {TEACHER: {}})`, no whole-tree
    fresh draw) draws both anew, as an empty tree asks, never what either holds (the review of row 20863's
    head: the stored-layer normalization read an empty tree as none, and each model's held weights were drawn
    again in its place)."""
    model = decoder(num_layers=2, num_heads=2, num_kv_heads=2, head_dim=8, dtype="bfloat16")
    held = nn.unbox(model.init(jax.random.key(3), jnp.ones((1, 8), jnp.int32)))
    # Held weights no draw makes.
    marked = jax.tree.map(lambda leaf: jnp.full_like(leaf, 7), held)
    student, teacher = (LMObjective(model, 8, ema_decay=None, variables=marked) for _ in range(2))
    drawn = DistillationObjective(student, teacher, alpha=0.25).init(jax.random.key(0), {TEACHER: {}})
    for tree in (drawn["params"], drawn[TEACHER]["params"]):
        assert not any(bool(jnp.all(leaf == 7)) for leaf in jax.tree.leaves(tree))


def test_a_distillation_sharing_its_students_frozen_leaves_holds_one_copy_and_trains_alike():
    """A teacher sharing its student's frozen leaves (`shared_frozen`), those it holds alike ("matching") or
    those a list names, holds none of them, over arrays, shapes and a host's leaves it never reads, names no
    axes for them, and gives the loss, gradient and student of one holding its own; paired features and a run
    whose host holds its variables take it. What matches is each leaf the student holds frozen and the teacher
    holds at its path, of its shape and dtype: a frozen leaf the teacher holds at another dtype, and the
    student's trained layer, stay each model's own (row 20863)."""
    model = decoder(num_layers=2, num_heads=2, num_kv_heads=2, head_dim=8, dtype="bfloat16")
    held = nn.unbox(model.init(jax.random.key(3), jnp.ones((1, 8), jnp.int32)))
    frozen = freeze(held, lambda path: "layers_0" not in path)
    odd, *alike = sorted(leaves_by_path(frozen[FROZEN]))
    paths = tuple(alike)
    taught = unflatten_dict({path: jnp.asarray(leaf, jnp.float16) if path[1:] == odd else leaf
                             for path, leaf in flatten_dict(held).items()})

    def sharing(shared="matching", student=frozen, teacher=taught, **settings) -> DistillationObjective:
        return DistillationObjective(*(LMObjective(model, 8, ema_decay=None, variables=variables)
                                       for variables in (student, teacher)), alpha=0.25, shared_frozen=shared,
                                     **settings)

    def teachers(variables) -> set:
        return set(flatten_dict(dict(variables[TEACHER]["params"]), keep_empty_nodes=True))

    whole, shared = sharing(()), sharing()
    assert shared.shared_frozen == paths
    apart, once = (objective.init(jax.random.key(0)) for objective in (whole, shared))
    # No empty node stays where a leaf was: Orbax writes none.
    assert paths and teachers(once) == teachers(apart) - set(paths)
    own = {path: axes for path, axes in whole.parameter_axes.items()
           if path[0] != TEACHER or path[2:] not in paths}
    assert shared.parameter_axes == own != whole.parameter_axes
    assert (jax.tree.structure(shared.student_variables(once))
            == jax.tree.structure(whole.student_variables(apart)))
    batch = token_batch(2, 32)
    jax.tree.map(np.testing.assert_array_equal, *(
        ((loss, metrics["ce"]), gradient) for (loss, metrics), gradient in (
            scored(whole, apart, batch), scored(shared, once, batch))))

    abstract = jax.eval_shape(sharing(paths, *map(shapes_of, (frozen, taught))).init, jax.random.key(0))
    assert jax.tree.structure(abstract) == jax.tree.structure(once)
    unread = unflatten_dict({path: UnreadLeaf(leaf) if path[1:] in paths else leaf
                             for path, leaf in flatten_dict(taught).items()})
    assert teachers(sharing(teacher=unread).held_variables()).isdisjoint(paths)
    paired = sharing(beta=0.5, features=((1, 1),))
    assert paired.parameter_axes and teachers(paired.init(jax.random.key(0))).isdisjoint(paths)

    # A leaf the teacher holds at another dtype, and a student that trains its leaves, share none.
    narrowed = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), held)
    trains = sharing(paths, student=held)
    for draw in (sharing(paths, teacher=narrowed).held_variables, trains.held_variables,
                 lambda: trains.init(jax.random.key(0))):
        with pytest.raises(ValueError):
            draw()

    # A host layout banks the stack's layers, and the teacher shares the leaves outside it, the tied
    # embedding among them.
    outside = freeze(held, lambda path: path[1].startswith("layers_"))
    with generation.chosen(layer_scan="scanned"):
        trainer = trainer_of(sharing(tuple(sorted(leaves_by_path(outside[FROZEN]))), outside, held),
                             mesh=MeshSpec().build(jax.devices()[:1]),
                             layout=Layout(host=("variables",), min_shard=1, tolerance=1.0))
        assert int(trainer.fit(batch, steps=1, log_every=100).step) == 1
