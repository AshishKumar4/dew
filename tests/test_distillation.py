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

from dew.batch import FROZEN, LOOP_PASSES, TEXT_KEY, freeze, leaves_by_path
from dew.data.chat import ROLES_KEY, Role
from dew.data.dataset import Loader, replayed
from dew.nn import categorical
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.kernels import generation
from dew.nn.kernels.options import collecting, shapes_of
from dew.nn.numerics import FP8, Numerics
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.nn.protocols import EXITS, OutputTable
from dew.objectives import DistillationObjective
from dew.objectives.base import Step
from dew.objectives.distillation import PROJECTIONS, TEACHER
from dew.objectives.lm import IndexerTraining, LMObjective, Perplexity, chunked
from dew.telemetry.instrumentation import hlo_instructions
from dew.training import Checkpoints, Layout, MeshSpec, Trainer
from dew.training.evaluation import Evaluation, warmed_ahead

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


# --------------------------------------------------------------------------
# A teacher sharing its student's frozen leaves
# --------------------------------------------------------------------------


class UnreadLeaf:
    """A host's leaf that no one reads."""

    def __init__(self, leaf):
        self.shape, self.dtype, self.ndim = leaf.shape, leaf.dtype, leaf.ndim

    def read(self, _index=None):
        raise AssertionError("a leaf the teacher shares was read")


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
