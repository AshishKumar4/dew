"""Every registered architecture, trained through the trainer, on both meshes.

test_models.py proves each architecture has a working forward pass. This file
puts their real parameter trees through `Trainer.fit`, where an unshardable or
unsharded architecture shows.

Each case trains two steps on the simulated 8-device CPU mesh, once as pure
data parallelism (8x1) and once as data x fsdp (2x4), and a model whose stack
of like blocks pipelines once more over two stages beside fsdp (2x2x2), and
checks what only a real fit can check: finite losses out of the compiled step,
parameters and their optimizer moments genuinely split over the fsdp axis, the
objective's evaluation running against the sharded EMA copy, and a checkpoint
on disk afterwards.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import selection_margins
from architecture_cases import CASES, IDS, LM, SEQ_LEN, TEXT_FEATURES, TEXT_TOKENS, TEXT_VOCAB, VOCAB, Case
from diffusion_stubs import StubText
from flax import linen as nn
from jax.sharding import NamedSharding, PartitionSpec
from jepa_cases import MASK
from map_judge import judging, sharded
from recording import RecordingTracker
from reference_error import as_given, assert_as_exact, assert_computes_the_oracle, chain_roundings, widened
from residual_orders import moved, permuted, residual_axes, residual_width
from sharded import split_axes
from witnessed import witnessed

from dew.artifacts import ImageGrid, Representations, TokenScores, VideoGrid
from dew.data.dataset import Loader
from dew.diffusion import presets
from dew.distributed.batches import shard_batch
from dew.inputs import Condition, ConditionEncoder, Field, InputSpec
from dew.nn.sharding import boxed_axes
from dew.objectives.diffusion import DiffusionObjective
from dew.objectives.jepa import JepaObjective
from dew.objectives.lm import LMObjective
from dew.registry import models
from dew.sampling import CFG, Euler
from dew.state import TrainState
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced
from dew.training.model_flops import prepare_counts

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh


# One batch element per simulated device, so the 8x1 and 2x4 meshes see the
# same global batch.
BATCH = 8
# These models hold thousands of parameters, orders below the production shard
# threshold, so the threshold is lowered; at the production value "fsdp on"
# would replicate everything.
TINY_SHARD = 256
# Enough to run the sampler loop end to end: sample quality is not what a
# two-step run can be about.
SAMPLER_STEPS = 2


def batches(case: Case, encoder: ConditionEncoder | None, seed: int = 0):
    """uint8-range samples, as the data pipeline delivers them, with labels for
    the probes and tokenized text for the conditioned models, drawn from `seed`."""
    rng = np.random.default_rng(seed)
    if case.is_lm:
        batch = {"text": rng.integers(0, VOCAB, size=(BATCH, case.seq_len + 1)).astype(np.int32)}
    else:
        batch = {case.sample_key: rng.integers(0, 256, size=(BATCH, *case.sample_shape)).astype(np.uint8),
                 "label": np.arange(BATCH) % 4}
        if encoder is not None:
            batch["text"] = encoder.tokenize([f"sample {index}" for index in range(BATCH)])

    def source():
        while True:
            yield batch

    return source


class Spread:
    """A real metric over the objective's evaluation: the artifact's spread.

    Recording the shapes here and asserting afterwards makes an evaluation
    that never ran a failure.
    """

    def __init__(self, seen, reads):
        self.seen = seen
        self.reads = reads
        self.name = "artifact_spread"

    def __call__(self, artifact, batch):
        values = np.asarray(jax.tree.leaves(artifact)[0])
        self.seen.append(values.shape)
        return float(values.std()), 1

    def merge(self, accumulated, contribution):
        return accumulated[0] + contribution[0], accumulated[1] + contribution[1]

    def finalize(self, accumulated):
        return accumulated[0] / accumulated[1]


def make_objective(case: Case, model, encoder):
    if case.is_lm:
        return LMObjective(model, case.seq_len)
    sample = Field(case.sample_key, case.sample_shape)
    if case.is_jepa:
        return JepaObjective(model, models.build("jepa_predictor", **case.predictor),
                             MASK, sample=sample)
    inputs = InputSpec(sample, {"textcontext": Condition(encoder, field="text")})
    return DiffusionObjective(model, presets.EDM(regime="pixel"), inputs, steps=SAMPLER_STEPS,
                              guidance=CFG(2.0), solver=Euler())


LEARNING_RATE, MOMENTUM = 1e-2, 0.9
LINEAR = optax.sgd(LEARNING_RATE, momentum=MOMENTUM)
"""The optimizer the layouts are compared under: SGD with momentum moves the
parameters and the momentum by each gradient linearly, so a layout's state
differs from one device's by its gradients' rounding alone. Adam divides by
each gradient's own size, so where a gradient is zero in exact arithmetic
(a zero-initialised modulation's shift, a key bias) its rounding becomes a
full step whose sign no order of summation fixes."""


def make_trainer(case: Case, tmp_path, mesh: MeshSpec, tracker=None, devices=None, optimizer=LINEAR):
    """The trainer a recipe would build for this case: a registry model, the
    real objective, a real optimizer, no wandb, on `mesh` over `devices`
    devices (all by default)."""
    encoder = None if case.is_lm or case.is_jepa else StubText.from_pretrained(
        "stub", tokens=TEXT_TOKENS, features=TEXT_FEATURES, vocab=TEXT_VOCAB)
    model = models.build(case.architecture, **case.config)
    trainer = Trainer(
        make_objective(case, model, encoder), optimizer, key=jax.random.key(0),
        mesh=mesh, advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD)),
        checkpoints=Checkpoints(str(tmp_path / f"{case.name}-fsdp{mesh.fsdp}-stage{mesh.stage}")),
        tracker=tracker)
    if devices is not None:
        trainer.device_mesh = trainer.mesh.build(jax.devices()[:devices])
    return trainer, encoder


def expected_artifact(case: Case):
    if case.is_lm:
        return TokenScores, (BATCH, case.seq_len)
    if case.is_jepa:
        return Representations, (BATCH, case.config["emb_features"])
    if case.frames:
        return VideoGrid, (BATCH, *case.sample_shape)
    return ImageGrid, (BATCH, *case.sample_shape)


def fsdp_leaves(tree):
    return [leaf for leaf in jax.tree.leaves(tree) if 'fsdp' in str(leaf.sharding.spec)]


def run_case(case: Case, tmp_path, mesh: MeshSpec, devices=None, state=None, steps=2):
    """One run of `steps` steps on `mesh` over `devices` devices (all by
    default), from `state` (the trainer's own initial state by default),
    with everything the assertions read: the trainer, the state and the
    training losses."""
    seen = []
    tracker = RecordingTracker()
    trainer, encoder = make_trainer(case, tmp_path / f"{devices}-{mesh.fsdp}-{mesh.stage}-{steps}", mesh,
                                    tracker, devices)
    artifact, shape = expected_artifact(case)
    source = batches(case, encoder)

    data = Loader(train=lambda partition: source(),
                   val=lambda partition: (batch for batch in [next(source())]),
                   batch=BATCH, records=None)
    state = trainer.fit(data, steps=steps, log_every=1, eval_every=1,
                        metrics=(Spread(seen, artifact),), preview=True, state=state)
    assert not tracker.failed(), tracker.failed()

    assert dict(trainer.device_mesh.shape) == {
        "diloco": 1, "data": (devices or jax.device_count()) // (mesh.fsdp * mesh.stage), "expert": 1,
        "fsdp": mesh.fsdp, "tensor": 1, "sequence": 1, "stage": mesh.stage}
    assert int(state.step) == steps
    losses = [s["train/loss"] for _, s in tracker.scalars if "train/loss" in s]
    assert len(losses) == steps and all(np.isfinite(loss) for loss in losses), losses
    # Every pass scores every row with the same EMA weight selection; no pass warms the evaluations before
    # the first step, which compiles them as its first evaluation takes them (lazy validation).
    assert seen == [shape] * steps, seen
    scores = [s["val/artifact_spread"] for _, s in tracker.scalars if "val/artifact_spread" in s]
    assert len(scores) == steps and all(np.isfinite(score) for score in scores)
    assert [type(value) for _, value in tracker.artifacts
            if isinstance(value, (ImageGrid, Representations, TokenScores, VideoGrid))] == (
                [] if case.is_lm else [artifact] * steps)
    assert Checkpoints(trainer.checkpoints.directory).latest == steps
    return trainer, state, losses


def wide(case: Case, batch):
    """A batch as the float64 runs read it: its samples float64, so their
    conversion and the diffusion noising do not share the float32 runs' roundings."""
    return batch if case.is_lm else {**batch, case.sample_key: batch[case.sample_key].astype(np.float64)}


def widened_state(state):
    return jax.tree.map(lambda leaf: leaf.astype(jnp.float64) if jnp.issubdtype(leaf.dtype, jnp.floating)
                        else jnp.copy(leaf), state)


LAYOUT_SEEDS: dict[str, int] = {
    "unet": 64, "uvit": 8, "simple_udit": 8, "simple_dit": 8, "simple_mmdit": 8,
    "hierarchical_mmdit": 8, "hybrid_dit": 8, "video_dit": 8, "unet_3d": 32, "jepa_encoder": 128,
    "jepa_video_encoder": 128, "causal_transformer": 32, "causal_transformer+moe": 32,
    "causal_transformer+gpt_oss": 256, "causal_transformer+deepseek_v2": 64,
    "causal_transformer+glm4_moe": 128, "causal_transformer+llama4": 32,
    "causal_transformer+gemma4_moe": 64, "causal_transformer+gemma3n": 64,
    "causal_transformer+mla": 32, "causal_transformer+qwen35": 512,
}
"""Each cell's declared seeds for check 1 (`assert_as_exact`), the most any layout and step count took,
sized paired by `seeds_for` (`dew_fn`, the layout's arm) on armada: every cell's arms share their
upstream rounding (the same state, batch and draws), so the paired ratio the verdict judges resolves in
the draws it needs, as few as the reference compared with itself needs or up to 16 times fewer
(testing.md states how paired counts were validated). For three cells it is the only count that
resolves at all: Gemma 3n's and Qwen 3.5's errors are heavy-tailed across draws (the four largest of
64 draws hold half of a layer's pooled error, LONG_SEQ_LEN), and MLA's (one draw in 1024 holds all of
one device's pooled error, seed 247, an indexer selection the draw filter lets through: ledger 1527),
where the reference compared with itself resolves no momentum within 4096 draws. Every cell is named:
one added is sized."""


def selects(case: Case) -> bool:
    """Whether the cell's model selects discontinuously (`selection_margins.selects`)."""
    return case.is_lm and selection_margins.selects(case.config)


@functools.cache
def selections_forward(name: str):
    """A cell's forward capturing its discontinuous selections (`selection_margins.capture`), compiled
    once a cell."""
    case = next(case for case in CASES if case.name == name)
    return selection_margins.capture(models.build(case.architecture, **case.config))


def selection_margin(case: Case, variables, tokens) -> float:
    """The smallest margin of the model's discontinuous selections over the forward of `variables` on
    the batch's input tokens, relative to their scale (`selection_margins.margin`)."""
    captured = selections_forward(case.name)(variables, jnp.asarray(tokens[:, :-1]))
    return selection_margins.margin(case.config, captured, case.name)


def clears(case: Case, raw, initial, stepped) -> bool:
    """Whether the selections of each step's forward on the batch `raw` clear the margin
    (`selection_margin`): the first step's from `initial`, then the second's from the state
    `stepped(raw)` makes, made only once the first's clear."""
    return (selection_margin(case, initial, raw["text"]) > selection_margins.MARGIN
            and selection_margin(case, stepped(raw), raw["text"]) > selection_margins.MARGIN)


def _placed(trainer: Trainer, axes, state, order):
    """`state` in `order` (`reordered`) held as `trainer`'s step holds it (`Trainer._as_step`: a pipelined run
    stacked by stage), one program of a draw's (`drawn_steps`)."""
    return trainer._as_step(reordered(state, order, axes))


def reordered(state, order, axes):
    """`state` with its residual stream's units in `order` (`tests/residual_orders.permuted`), its
    variables and EMA alike, their axes the run's `axes` (`Objective.parameter_axes`): the same function
    in other coordinates, every contraction inside the model summed in another order. Its momentum
    starts at zero (its caller's `drawn_steps` holds it so), which no order moves. An empty `order` is a
    model with no residual stream to permute, and leaves `state` as it is."""
    if not len(order):
        return state
    ema = None if state.ema is None else permuted(state.ema, order, axes)
    return state.replace(variables=permuted(state.variables, order, axes), ema=ema)


def in_identity_order(stepped: dict, order, held):
    """A drawn step's variables, optimizer state and EMA (`drawn_steps`) with the residual stream's
    units taken back out of `order`: each tree that mirrors the parameters (the parameters, the EMA's,
    the optimizer's momentum) permuted by its inverse, so that every order of one draw is judged against
    that draw's one truth (`ORBIT`), over the parameters' axes in `held` (`residual_axes`). A permutation
    moves no leaf's RMS nor any row's, so a cell judged at one order alone keeps its verdict."""
    if not len(order):
        return stepped
    inverse = np.argsort(order)
    params = jax.tree.structure(stepped["variables"]["params"])

    def mirrors(node) -> bool:
        return jax.tree.structure(node) == params

    return jax.tree.map(lambda node: moved(node, inverse, held) if mirrors(node) else node, stepped,
                        is_leaf=mirrors)


ORBIT = 4
"""The residual orders each draw of a mixture cell runs at (`assert_as_exact`'s `orders`): its own and
ORBIT - 1 more, each arm's worst row its worst over them. A routed expert's row of a step's momentum
can nearly cancel on one draw, its rounding then set by the order its few tokens sum in; one order's
worst row of either arm is then an extreme of that order alone (ledger 1531), where over the same
orders both arms meet the same cancellation. A mitigation measured, not a bound: over fresh windows of
the one-step 8x1-data site, the seven mixture cells' own arms failed 2 of 898 verdicts over four orders
where they failed 12 at the draw's order alone, and every arm scaled 1.6 times or given an independent
error 2.5 times its own failed at both."""


def orbit(width: int):
    """`ORBIT` orders of each draw (`assert_as_exact`'s `orders`): the draw's own, and its order
    composed with ORBIT - 1 fixed shuffles of the `width` residual units, each as uniform over the orders
    as the draw's own."""
    shuffles = [np.random.default_rng([0x0B17, width, at]).permutation(width) for at in range(1, ORBIT)]

    def orders(inputs):
        raw, order = inputs
        return [inputs, *((raw, order[shuffle]) for shuffle in shuffles)]
    return orders


_ONE_DEVICE: dict[tuple, list] = {}
"""Each case's one-device step, its trainer and the step compiled (`drawn_steps`), by the case's name,
whether it runs in float64 and the trace's context an arm first calls it in (`options.trace_context`: check
1's own sums among it), where an arm compiles its own: the same program for every cell of the case and every
step count (a count is the steps it runs, not a program), built once a process for the cells a group of the
case holds (`shared_setup`)."""


def placing(trainer: Trainer, axes, start, placed):
    """A draw's state from its order: a copy of `start`, as a step donates the state it is handed, in that
    order and where `placed` lies (`_placed`), one program. `start` is held on the trainer's mesh, so a draw
    moves nothing but its order there."""
    resident = jax.device_put(start, NamedSharding(trainer.device_mesh, PartitionSpec()))

    @functools.partial(jax.jit, out_shardings=jax.tree.map(lambda leaf: leaf.sharding, placed))
    def ordered(held, order):
        return _placed(trainer, axes, jax.tree.map(jnp.copy, held), order)

    return functools.partial(ordered, resident)


def drawn_steps(case: Case, tmp_path, mesh: MeshSpec, devices, initial, steps: int, *, exact: bool = False):
    """`steps` steps of a layout over the batch a draw gives, from `initial` in the residual order
    it gives (`reordered`), every step on the same rows, as `run_case`'s `fit` takes them, the step
    compiled once for every draw at the plan fit admits, without timing alternatives:
    a function of the raw batch and the order returning
    the stepped state's variables, optimizer state and EMA taken back to the identity order
    (`in_identity_order`). `exact` runs one device in float64 from the state widened, the batch's
    samples widened (`wide`), built at its first call, so under the caller's float64. One device's
    trainer and step are the case's (`_ONE_DEVICE`), from its cached initial state (`case_setup`). Each
    draw after an arm's first reorders a copy of `initial` and places it in one program, where the first
    draw's lies (`placing`): a draw doing so a leaf at a time spent a third of a Qwen3.5 cell's 964 steps'
    time on it. The parameters' residual axes are read once too, off the first draw's result."""
    one_device = mesh == MeshSpec() and devices == 1
    bound: list = []

    @as_given
    def stepped(raw, order):
        from dew.nn.kernels.options import trace_context

        # The step compiled in the context of this arm's first call, which every later call runs whatever
        # context it is in, as one arm's own compile does: one device's the case's compiled in that context
        # (`_ONE_DEVICE`), any other's its own.
        if not bound:
            bound.append(_ONE_DEVICE.setdefault((case.name, exact, trace_context()), []) if one_device
                         else [])
        built = bound[0]
        if not built:
            directory = tmp_path / f"drawn-{devices}-{mesh.fsdp}-{mesh.stage}-{steps}-{exact}"
            trainer, _ = make_trainer(case, directory, mesh, RecordingTracker(), devices)
            # The momentum every order starts from is zero, which no order moves (`reordered`).
            assert not len(order) or all(not np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(
                initial.opt_state) if jnp.issubdtype(leaf.dtype, jnp.floating))
            built.append(trainer)
        trainer = built[0]
        axes, first = trainer.objective.parameter_axes, len(built) == 1
        batch = shard_batch(trainer.device_mesh, prepare_counts(
            trainer.objective, wide(case, raw) if exact else raw, count_model=False))
        if first:
            # Placed as `fit` places it; every later draw's by one program putting it where this lies.
            start = widened_state(initial) if exact else initial
            state = _placed(trainer, axes, jax.tree.map(jnp.copy, start), order)
            built.extend([placing(trainer, axes, start, state), trainer.compile(state, batch)])
        else:
            state = built[1](jnp.asarray(order))
        for _ in range(steps):
            state, *_ = built[2](state, batch)
        saved = trainer.stored(state)
        found = jax.device_get({name: getattr(saved, name) for name in ("variables", "opt_state", "ema")})
        if first:
            built.append(residual_axes(found["variables"], len(order), axes) if len(order) else None)
        return in_identity_order(found, order, built[3])

    return stepped


@pytest.mark.parametrize("case", witnessed(
    [pytest.param(case, id=name) for case, name in zip(CASES, IDS, strict=True) if case.is_lm],
    ("causal_transformer+gpt_oss", "causal_transformer+mla")))
def test_a_residual_order_is_the_same_decoder(case):
    """The residual orders the layout cells draw (`permuted`) reorder sums only: each language cell's
    float64 logits under an order other than the identity are the identity's within float64's
    rounding of their own longest chain (`assert_computes_the_oracle`), so a draw over orders is a
    draw of roundings and never another model. Every parameter is drawn apart from its initial value,
    a norm's or a router's scale as uneven as a trained one, so a residual-wide parameter `permuted`
    leaves in place moves the logits; a step's state, which `in_identity_order` takes back, holds no
    other."""
    model = models.build(case.architecture, **case.config)
    ids = np.random.default_rng(3).integers(0, LM["vocab_size"], (2, SEQ_LEN)).astype(np.int32)
    drawn = jax.jit(model.init)(jax.random.key(0), ids)
    axes, initial = boxed_axes(drawn), nn.unbox(drawn)
    rng = np.random.default_rng(4)
    variables = jax.tree.map(lambda leaf: leaf + rng.normal(0, 0.1, leaf.shape).astype(leaf.dtype)
                             if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf, initial)
    width = residual_width(variables, axes)
    with jax.enable_x64(new_val=True):
        wide = widened(variables)
        identity = np.asarray(model.clone(dtype=jnp.float64).apply(wide, ids))
        # The identity's longest chains, which no order changes: traced once for both orders.
        roundings = chain_roundings(jax.make_jaxpr(
            lambda variables: model.clone(dtype=jnp.float64).apply(variables, ids))(wide))
        for seed in (1, 2):
            order = np.random.default_rng([0x0BB17, seed]).permutation(width)
            reordered = model.clone(dtype=jnp.float64).apply(permuted(wide, order, axes), ids)
            assert_computes_the_oracle(np.asarray(reordered), identity, f"{case.name} order {seed}",
                                       roundings=roundings)


LAYOUTS = {"8x1 data": MeshSpec(), "2x4 fsdp": MeshSpec(fsdp=4), "2x2x2 stage": MeshSpec(fsdp=2, stage=2)}
"""Each layout a cell trains on over every device, the rows over the axes it leaves to data."""

LAYOUT_STEPS = (((1, "8x1 data"), (2, "2x4 fsdp")), ((1, "2x4 fsdp"), (2, "8x1 data")))
"""The pairs of step count and layout a case trains, alternating by case: each case meets each step
count and each layout, and each step count meets each layout over the cases, as testing.md's
settings pairwise asks."""

PIPELINED = {"simple_dit": 1, "jepa_encoder": 2, "causal_transformer": 2}
"""The cases whose stack of like blocks splits into two stages (`decoder_stack.pipelines`), each with
the steps it trains over them: the DiT's two blocks, the JEPA encoder's two beside its predictor's one,
which runs whole on every stage, and the decoder's two layers, its embedding and head on every stage
(ledger 3369)."""

LAYOUT_CELLS = [*((case, steps, layout) for index, case in enumerate(CASES)
                  for steps, layout in LAYOUT_STEPS[index % 2]),
                *((case, PIPELINED[case.name], "2x2x2 stage") for case in CASES if case.name in PIPELINED)]


def cell_ids(cells) -> list[str]:
    """Each layout cell's test id: its case, its steps and its layout's kind."""
    return [f"{case.name}-{steps}-step{'s' * (steps > 1)}-{layout.split()[1]}"
            for case, steps, layout in cells]


def witnessed_cells(*ids: str) -> list:
    """The layout cells `ids` names, each a cell that went red in CI (Nov 6 to Dec 3; `witnessed`)."""
    named = zip(LAYOUT_CELLS, cell_ids(LAYOUT_CELLS), strict=True)
    return [case.values for case in witnessed([pytest.param(*cell, id=name) for cell, name in named], ids)]


UNSHARDED_CELLS = witnessed_cells("causal_transformer+mla-1-step-data")
QWEN35_CELLS = witnessed_cells("causal_transformer+qwen35-1-step-data")
MLA_CELLS = witnessed_cells("causal_transformer+mla-2-steps-fsdp")
GPT_OSS_CELLS = witnessed_cells("causal_transformer+gpt_oss-1-step-fsdp",
                                "causal_transformer+gpt_oss-2-steps-data")


# A case's cells share its fresh state and one device's steps (`case_setup`, `_ONE_DEVICE`), and a selecting
# case's its compiled selection capture (`selections_forward`), one a process.
@pytest.mark.shared_setup("architecture_case", by=r"[a-z0-9_+]+(?=-)")
@pytest.mark.parametrize(("case", "steps", "layout"), UNSHARDED_CELLS, ids=cell_ids(UNSHARDED_CELLS))
def test_architecture_trains_on_every_layout_as_on_one_device(case, steps, layout, tmp_path):
    """One device and a layout, 8x1 data parallelism (every parameter
    replicated, the batch split across every device), 2x4 fsdp (the
    parameter tree split four ways, the optimizer's state and the EMA with
    it) or, for a model whose blocks pipeline, 2x2x2 stage (the blocks over
    two stages beside two fsdp shards), train the same steps from the same state: after `steps` steps (one,
    or two, each case training each layout once and each step count once,
    `LAYOUT_STEPS`), the layout's variables, momentum and EMA are as near a
    float64 run as one device's are, over the cell's declared batches (check
    1, `assert_as_exact`), so
    their summing a batch's rows and positions in other orders is the only
    difference, where a layout that dropped or repeated a row would fail by
    orders of magnitude. The steps check 1 draws are `fit`'s own on the
    run's batch, bit for bit, each compiled once for every draw. Adam's two
    moments and its count follow the parameters' placement too."""
    assert_trains_on_the_layout_as_on_one_device(case, steps, layout, tmp_path)


@pytest.mark.parametrize(("case", "steps", "layout"), QWEN35_CELLS, ids=cell_ids(QWEN35_CELLS))
@pytest.mark.check1_shards(seeds=512, per_task=128)
def test_a_qwen35_decoder_trains_on_every_layout_as_on_one_device(case, steps, layout, tmp_path):
    """`test_architecture_trains_on_every_layout_as_on_one_device` over the Qwen3.5 decoder."""
    assert_trains_on_the_layout_as_on_one_device(case, steps, layout, tmp_path)


@pytest.mark.parametrize(("case", "steps", "layout"), MLA_CELLS, ids=cell_ids(MLA_CELLS))
@pytest.mark.check1_shards(seeds=32, per_task=8)
def test_an_mla_decoders_fsdp_cell_trains_as_on_one_device(case, steps, layout, tmp_path):
    """`test_architecture_trains_on_every_layout_as_on_one_device` over the MLA decoder's fsdp cell."""
    assert_trains_on_the_layout_as_on_one_device(case, steps, layout, tmp_path)


@pytest.mark.parametrize(("case", "steps", "layout"), GPT_OSS_CELLS, ids=cell_ids(GPT_OSS_CELLS))
@pytest.mark.check1_shards(seeds=256, per_task=32)
def test_a_gpt_oss_decoder_trains_on_every_layout_as_on_one_device(case, steps, layout, tmp_path):
    """`test_architecture_trains_on_every_layout_as_on_one_device` over the GPT-OSS decoder."""
    assert_trains_on_the_layout_as_on_one_device(case, steps, layout, tmp_path)


def initial_state(trainer: Trainer) -> TrainState:
    """`trainer`'s fresh state (`Trainer.initial_state`), computed by one program: run eagerly its model's
    initializer compiled 300 to 570 programs, 9 to 13 s of a cold cell (rows 7652, 8533)."""
    return jax.jit(trainer.initial_state)()


_SETUPS: dict[str, tuple] = {}
"""Each case's one-device trainer, its encoder and its fresh state (`case_setup`), by the case's name."""


def case_setup(case: Case, tmp_path) -> tuple:
    """`case`'s one-device trainer, its encoder and its fresh state (`initial_state`), made once a process
    for every cell of the case a group holds (`shared_setup`): the state is never donated, each draw and
    each fit stepping a copy of it."""
    if case.name not in _SETUPS:
        trainer, encoder = make_trainer(case, tmp_path / "initial", MeshSpec(), devices=1)
        _SETUPS[case.name] = trainer, encoder, initial_state(trainer)
    return _SETUPS[case.name]


def assert_trains_on_the_layout_as_on_one_device(case, steps, layout, tmp_path, *, fits: bool = True):
    """A cell of `test_architecture_trains_on_every_layout_as_on_one_device`: `case` trained `steps` steps
    on `layout` as on one device (check 1), each arm's `fit` checked beside its draws where `fits`, else
    by a test of its own (`assert_fits_on_the_layout`)."""
    trainer, encoder, initial = case_setup(case, tmp_path)

    def copied():
        # Each fit donates the state it was handed.
        return jax.tree.map(jnp.copy, initial)

    width = residual_width(initial.variables, trainer.objective.parameter_axes) if case.is_lm else 0
    one_step = drawn_steps(case, tmp_path, MeshSpec(), 1, initial, 1)

    def keyed(key):
        """A batch drawn from the key and, independently, an order of the residual stream's units
        (`reordered`), the cell's own batch and the identity at key 0: the fresh batch varies the
        values, the order every contraction's summation, and the reference and each layout start
        from the same reordered state, so all are judged in its coordinates. A model with no
        token embedding has no residual stream to permute, and draws batches alone."""
        order = np.arange(width) if key == 0 else np.random.default_rng(key).permutation(width)
        return next(batches(case, encoder, key)()), order

    def cleared(inputs):
        # The selections of each step's forward clear the margin: the first step's from the initial
        # state, the second's from the state the first makes.
        return clears(case, inputs[0], initial.variables,
                      lambda batch: one_step(batch, np.arange(width))["variables"])

    # A model that selects discontinuously takes the seed's first batch whose selections clear
    # `selection_margins.MARGIN` (`selection_margins.clearing`).
    draw = selection_margins.clearing(keyed, cleared) if selects(case) else keyed

    seeds = LAYOUT_SEEDS[case.name]
    mesh = LAYOUTS[layout]
    drawn = {"one device": drawn_steps(case, tmp_path, MeshSpec(), 1, initial, steps),
             layout: drawn_steps(case, tmp_path, mesh, None, initial, steps)}
    truth = drawn_steps(case, tmp_path, MeshSpec(), 1, initial, steps, exact=True)
    # A mixture's rows are judged over each draw's orbit of residual orders (`ORBIT`).
    orders = orbit(width) if case.is_lm and selection_margins.routes(case.config) else None
    label = f"{case.name} {layout}, {steps} step(s)"
    # Each arm's steps on the cell's own batch in its own order, run first, so each compiles here as `fit`
    # compiles its own and not under the draws' contexts: what `fit` is checked against.
    own = (next(batches(case, encoder)()), np.arange(width))
    ran = {} if judging() or not fits else {arm: stepped(*own) for arm, stepped in drawn.items()}
    assert_as_exact(drawn[layout], drawn["one device"], draw, label, seeds=seeds, truth_fn=truth,
                    orders=orders)
    if not fits:
        return
    fits = f"{label}: fit's own steps and placement"
    arms = {"one device": (MeshSpec(), 1, 0), layout: (mesh, None, seeds - 1)}

    def checked(start: int, stop: int) -> list[str]:
        """The arms whose fit a map task of seeds `start` to `stop` checks: each beside the draw it is
        placed with, so no task trains both."""
        placed = [arm for arm, (_, _, seed) in arms.items() if start <= seed < stop]
        for arm in placed:
            assert_fits_as_drawn(case, tmp_path, arms[arm][0], arms[arm][1], copied(), steps, ran[arm],
                                 placed=arm == layout)
        return placed

    # The map tasks run `fit` on each arm and check it (`assert_fits_as_drawn`), the one device's beside the
    # draw of seed 0 and the layout's beside the draw of the last declared seed: the judge pools their word
    # that each held, and trains nothing.
    pooled = sharded(fits, checked, seeds)
    if pooled is not None:
        held = sorted(arm for arms in pooled for arm in arms)
        assert held == sorted(drawn), f"{fits}: the map tasks held {held}, not every arm"


def assert_fits_as_drawn(case, tmp_path, mesh: MeshSpec, devices, state, steps: int, ours, *, placed: bool):
    """`fit`'s own `steps` steps of `case` on `mesh` from `state`, on the cell's own batch in its own order,
    leave the variables, momentum and EMA the drawn steps leave on it (`ours`), bit for bit: what check 1
    judges is the run's. Where `placed`, the state it returns, and the one an Adam step holds
    (`place`), keep the layout's placement: no parameter sharded on a 1-wide fsdp axis, each fsdp leaf its
    shard of the global parameter (a pipelined leaf stacked by stage, each stage on its own devices), and
    the optimizer's state and the EMA following the parameters without the optimizer or the model ever
    describing a layout."""
    run, fitted = run_case(case, tmp_path, mesh, devices=devices, state=state, steps=steps)[:2]
    # Its optimizer's every state names its transform, so a pipelined layout keeps whatever stacks its
    # objective declares stage-local, none kept whole for the optimizer's sake (`StageLocal.of`, row 3996).
    assert "layers_whole_for" not in run.plan
    stored = run.stored(fitted)
    for name, tree in ours.items():
        held = jax.device_get(getattr(stored, name))
        assert jax.tree.structure(tree) == jax.tree.structure(held), name
        for mine, theirs in zip(jax.tree.leaves(tree), jax.tree.leaves(held), strict=True):
            mine, theirs = np.asarray(mine), np.asarray(theirs)
            assert mine.dtype == theirs.dtype and mine.shape == theirs.shape, name
            assert mine.tobytes() == theirs.tobytes(), name
    if not placed:
        return
    if mesh.fsdp == 1:
        assert not fsdp_leaves(fitted.variables), "nothing may shard on a 1-wide fsdp axis"
        return
    # The state fit returns, every layer whole, and the one the step holds (`place`), a pipelined run's
    # leaf stacked by stage, each stage's layers on its own devices.
    adam = make_trainer(case, tmp_path / "adam", mesh, optimizer=optax.adam(1e-3))[0].place()[0]
    for held in (fitted, adam):
        sharded = fsdp_leaves(held.variables)
        assert sharded, "no parameter was sharded over the fsdp axis"
        for param in sharded:
            stages = mesh.stage if "stage" in split_axes([param]) else 1
            assert param.addressable_shards[0].data.size == param.size // (mesh.fsdp * stages), \
                "shard is not the fsdp axis's part of the global parameter"
    # The optimizer's state and the EMA copy follow the params they track,
    # without the optimizer or the model ever describing a layout.
    param_specs = [leaf.sharding.spec for leaf in jax.tree.leaves(fitted.variables["params"])]
    assert param_specs == [leaf.sharding.spec for leaf in jax.tree.leaves(fitted.opt_state[0].trace)]
    assert {leaf.sharding.spec for leaf in jax.tree.leaves(fitted.ema)} <= set(param_specs)
    placed_specs = [leaf.sharding.spec for leaf in jax.tree.leaves(adam.variables["params"])]
    for moment in (adam.opt_state[0].mu, adam.opt_state[0].nu):
        assert placed_specs == [leaf.sharding.spec for leaf in jax.tree.leaves(moment)]
