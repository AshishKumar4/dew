"""Knowledge distillation from a frozen teacher: its loss against MaxText's, what a checkpoint's record
resumes, its two heads read in tiles and over devices, its gate, its validation, and a teacher sharing its
student's frozen leaves.

The reference is MaxText 0.2.4's `CombinedDistillationStrategy.compute_loss`, transcribed in float64 torch in
tools/distillation_reference.py and run on two tiny fixed-seed decoders into tests/fixtures/distillation; its
logit and feature cotangents are pulled back through the student with `jax.vjp`.
"""

import functools
import itertools
import json
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
from placement_parity import layouts_agree, x64
from reference_error import as_given, assert_as_exact, assert_rows_near, equations, widened

from dew.batch import FROZEN, TEXT_KEY, freeze, leaves_by_path
from dew.data.dataset import Loader, replayed
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels import generation
from dew.nn.numerics import FP8, Numerics
from dew.objectives import DistillationObjective
from dew.objectives.base import Step
from dew.objectives.distillation import PROJECTIONS, TEACHER
from dew.objectives.lm import LMObjective
from dew.training import Checkpoints, MeshSpec, Trainer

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


# --------------------------------------------------------------------------
# Loops, and what a checkpoint's record resumes
# --------------------------------------------------------------------------


def decoder(**settings) -> CausalTransformer:
    """A one-layer decoder of 16 features, or as `settings` states it."""
    return CausalTransformer(**{"vocab_size": 32, "emb_features": 16, "num_layers": 1, "num_heads": 1,
                                "mlp_features": 32, "max_seq_len": 16, **settings})


def distilled(student, teacher, student_type=LMObjective, objective_type=DistillationObjective, *,
              ema_decay=None, **settings):
    """The distillation of two decoders over 8 tokens."""
    return objective_type(student_type(student, 8, ema_decay=ema_decay),
                          LMObjective(teacher, 8, ema_decay=None), **settings)


def trainer_of(objective, checkpoints=None, *, optimizer=SGD, mesh=None, **settings) -> Trainer:
    return Trainer(objective, optimizer, key=jax.random.key(0), checkpoints=checkpoints,
                   mesh=MeshSpec() if mesh is None else mesh, **settings)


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


# --------------------------------------------------------------------------
# The gate on the student's cross entropy
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Validation at chosen depths
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# A teacher sharing its student's frozen leaves
# --------------------------------------------------------------------------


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
