"""A pipelined run's state is stage-local (row 861): over a stage axis of S, each device holds its own
stage's layers of the run a pipeline repeats, with their optimizer state and EMA, about 1/S of the run,
as the compiled step's own arguments measure it; that state trains on par with the same pipeline with
every layer whole on every stage (`Layout.stage_local`), through each of Dew's optimizers and their
per-layer rules, and a LoRA adapter's (check 1 against float64); `fit` hands the state as it holds it,
which the model reads off the mesh and every reader by layer name reads on its stored layers; a
checkpoint it writes holds every layer as one device's would and resumes onto another stage count; and an
optax transformation that may read a stacked leaf whole keeps every layer whole on every stage. The
pipeline's own parity with one device is the pipeline's (ledger 3369), whatever its state's storage."""

import dataclasses
import functools
from collections.abc import Callable
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Replaying
from flax import linen as nn
from model_support import TINY_DECODER, stacked
from reference_error import as_given, assert_as_exact, assert_fp32_reduction_bound, dew_programs, widened
from token_support import token_rows

from dew.batch import FROZEN, freeze, merge
from dew.checkpoints import Checkpoints, Ranking, _Laid
from dew.data.dataset import Loader
from dew.decision.layout import SegmentLayout
from dew.distributed.batches import shard_batch
from dew.lora import Adapter, LoRA
from dew.nn.backbones.layer_names import stacked_rows
from dew.objectives.lm import LMObjective
from dew.optim import (
    Adam,
    AdamW,
    Muon,
    Optax,
    OptimConfig,
    OptimizerSpec,
    ParamGroup,
    parameter_name,
    scale_by_m3,
    weight_decay_mask,
)
from dew.registry import models, optimizers
from dew.state import MODEL_STATE
from dew.training import Inspection, Layout, MeshSpec, Observe, Trainer, TrainerAdvanced
from dew.training.diloco import DiLoCo
from dew.training.inspection import inspected

pytestmark = pytest.mark.mesh

VOCAB = 64
SEQ = 16
BATCH = 8
STEPS = 2
TINY_SHARD = 256
STAGED = MeshSpec(fsdp=2, stage=2)
"""The stage layout the training cells run over the eight devices: two stages beside two fsdp shards."""


def decoder(**fields):
    """A four-layer decoder, which two stages split into two layers each, and four into one each."""
    return models.build("causal_transformer", **{"vocab_size": VOCAB, **TINY_DECODER, "num_layers": 4,
                                                 "num_kv_heads": 2, **fields})


def trainer(model, optimizer, mesh: MeshSpec, devices: int, *, variables=None, ema: float | None = 0.9,
            checkpoints=None, key: int = 0, stage_local: bool = True) -> Trainer:
    objective = LMObjective(model, SEQ, ema_decay=ema) if variables is None else LMObjective(
        model, SEQ, ema_decay=ema, variables=variables)
    run = Trainer(objective, optimizer, key=jax.random.key(key), mesh=mesh,
                  advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD, stage_local=stage_local)),
                  checkpoints=checkpoints,
                  tracker=None)
    run.device_mesh = mesh.build(jax.devices()[:devices])
    return run


def bytes_on(tree, device) -> int:
    """What `device` holds of `tree`'s arrays."""
    return sum(shard.data.nbytes for leaf in jax.tree.leaves(tree) for shard in leaf.addressable_shards
               if shard.device == device)


def run_bytes(tree) -> tuple[int, int]:
    """The bytes of `tree`'s leaves, a one-device state's, in a decoder layer and outside every one."""
    inside = outside = 0
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
        if any(isinstance(entry, jax.tree_util.DictKey) and str(entry.key).startswith("layers_")
               for entry in path):
            inside += leaf.nbytes
        else:
            outside += leaf.nbytes
    return inside, outside


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("stages", [2, 4])
def test_each_device_holds_one_stage_of_the_pipelined_run(stages):
    """The step compiled over a stage axis of `stages` takes, as each device's own arguments, the
    state outside the run whole and 1/`stages` of the run's parameters, Adam's moments and EMA: what
    its memory analysis reports, the batch's rows aside, is within a few bytes a leaf of that. Before,
    every device held the whole run, and the step restacked it."""
    model = decoder(num_layers=8)
    one = trainer(model, optax.adam(1e-3), MeshSpec(), 1).initial_state()
    inside, outside = run_bytes({"variables": one.variables, "opt_state": one.opt_state, "ema": one.ema})
    run = trainer(model, optax.adam(1e-3), MeshSpec(stage=stages), 8)
    state, _, _ = run.place()
    batch = shard_batch(run.device_mesh, token_rows(VOCAB, BATCH, SEQ + 1))
    run.compile(state, batch)
    assert run.executable is not None
    device = run.device_mesh.devices.flat[0]
    held = run.executable.memory_analysis().argument_size_in_bytes - bytes_on(batch, device)
    leaves = len(jax.tree.leaves(state))
    stage = outside + inside / stages
    # The executable's arguments and the placed state's own shards, each within a few bytes a leaf of
    # one stage's share (the step takes its own scalars beside the state's).
    for placed in (held, bytes_on(state, device)):
        assert stage <= placed <= stage + 8 * leaves, (placed, inside, outside)


SMOOTH = {"eps": 1e-4}
"""An Adam denominator's epsilon above a gradient's rounding, so each update is a smooth function of
its gradient. At Adam's 1e-8 a gradient within rounding of zero steps by lr one way or the other,
an error of 2 lr that no layout makes or removes, and check 1's ratio would count such gradients in
a draw rather than the layout's rounding."""

ADAM = OptimConfig(optimizer=Adam(), lr=1e-3)
"""Dew's named Adam, which reads a stage-local run's stacked leaf as its stored layers, as optax's Adam given
built does not say it does (`OptimizerSpec.STACKED`, row 3934)."""

ADAM_FAST = OptimConfig(optimizer=Adam(), lr=1e-2)
"""`ADAM` at a rate whose two steps move the decoder's state measurably."""


SETTINGS: dict[str, tuple[dict, dict]] = {
    "adamw": ({"weight_decay": 0.1}, {}),
    "lamb": ({"weight_decay": 0.1}, {}),
    "muon": ({"weight_decay": 0.1}, {}),
    "muonclip": ({"qk_clip_threshold": 0.05}, {"qk_norm": False}),
    # LaProp's adaptive clip engaged on every layer, its update clipped to a thousandth of each layer's norm.
    "laprop": ({"agc": 1e-3}, {}),
}
"""What each of Dew's optimizers that stacks (`OptimizerSpec.STACKED`) needs set for its per-layer rule to
act, its own settings and the decoder's fields: weight decay's mask, QK-Clip's maxima on a decoder whose
queries and keys no norm divides, LaProp's clip engaged."""

OPTIMIZERS = {
    **{name: (OptimConfig(optimizer=optimizers.build(name, **SMOOTH, **SETTINGS.get(name, ({}, {}))[0]),
                          lr=1e-2), SETTINGS.get(name, ({}, {}))[1])
       for name in sorted(optimizers.paths) if optimizers[name].STACKED},
    "groups": (OptimConfig(optimizer=AdamW(**SMOOTH, weight_decay=0.1), lr=1e-2,
                           param_groups=(ParamGroup("mlp", ("*mlp*",), learning_rate_multiplier=0.5,
                                                    weight_decay=0.0),
                                         ParamGroup("rest", ("*",)))), {}),
    # Muon's variants that read a matrix's own sums or its name: the dual norm of a layer's momentum, its
    # projections' heads by their stored names, and NorMuon's neuron moments, each per stored layer.
    "muon_adaptive": (OptimConfig(optimizer=Muon(**SMOOTH, adaptive=True), lr=1e-2), {}),
    "muon_per_head": (OptimConfig(optimizer=Muon(**SMOOTH, per_head={"layers_*/self_attn/q_proj/kernel": 8}),
                                  lr=1e-2), {}),
    "normuon": (OptimConfig(optimizer=Muon(**SMOOTH, neuron_beta2=0.95), lr=1e-2), {}),
    # M3 on every matrix, its matrices by its own default (rows the reduction), Adam on the vectors, each
    # stepped at its rate by a schedule, given built: M3's products batched on a stacked leaf's rows are
    # each its layer's (`_row_form`, rows 4031, 4035).
    "m3": (optax.multi_transform(
        {"m3": optax.chain(scale_by_m3(beta1=0.9, beta2=0.95, beta3=0.99, alpha=5.0, eps=1e-8, frequency=2),
                           optax.scale_by_schedule(lambda count: -1e-2)),
         "adam": optax.adam(1e-2)},
        lambda params: jax.tree.map(lambda matrix: "m3" if matrix else "adam", weight_decay_mask(params))),
        {}),
    # Adam after a clip by the global norm, given built: the norm over a stacked leaf is its layers' sum
    # (`_Numbering.summed`, row 4036).
    "global_clip": (optax.chain(optax.clip_by_global_norm(0.05), optax.adam(1e-2)), {}),
    # A layer's 8 x 256 up projection is below int8's threshold of 4096 values, two layers stacked are not.
    "int8": (OptimConfig(optimizer=AdamW(**SMOOTH, weight_decay=0.1, state_dtype="int8"), lr=1e-2),
             {"emb_features": 8, "num_heads": 2, "num_kv_heads": 1, "mlp_features": 256}),
}
"""Each optimizer whose rules read a leaf as one layer, with the decoder fields its rule needs to act:
every named optimizer Dew stacks (`OptimizerSpec.STACKED`), its weight-decay mask's rank, Muon's matrix axes,
QK-Clip's per-layer maxima, LAMB's trust ratio and LaProp's clip; a param group's patterns, int8 moments'
threshold and Muon's variants. A transformation given built is stage-local where its update is its layers'
expression row by row (`whole_reading`), as optax's Adam's is, which the read-whole test reads."""

LORA_OPTIMIZER = OptimConfig(optimizer=AdamW(**SMOOTH), lr=1e-2)
"""What the LoRA cell trains its factors with."""



def draw(seed):
    """A seed's batch and the seed, which draws the state the cell's arms start from (`initials`)."""
    return token_rows(VOCAB, BATCH, SEQ + 1, seed=seed)["text"], np.int64(seed)


def initials(model, optimizer, variables=None, *, ema: float | None = 0.9):
    """Each seed's own initial state: one device's (`Trainer.initial_state`), its variables and EMA
    drawn again by the seed's key, or `variables(seed)`, its optimizer state the one every draw starts
    from, which no rule here reads parameter values to make. No draw starts where another does, so
    what one fixed state rounds alike on every draw (an Adam step's few near-tied gradients) is no
    factor every draw shares. Each seed's is made once, outside float64, by one compiled draw."""
    with jax.enable_x64(new_val=False):
        one = trainer(model, optimizer, MeshSpec(), 1, variables=None if variables is None else variables(0),
                      ema=ema)
        one.validate(steps=STEPS)
        start = one.initial_state()
    init = jax.jit(model.init)
    made = {}

    def initial(seed: int):
        if seed not in made:
            with jax.enable_x64(new_val=False):
                drawn = (nn.unbox(init(jax.random.key(seed), jnp.zeros((1, SEQ), jnp.int32)))
                         if variables is None else variables(seed))
                # The run's own tree and dtypes, which a draw of the same model holds.
                drawn = jax.tree.map(lambda held, new: jnp.asarray(new, held.dtype), start.variables, drawn)
                averaged = None if start.ema is None else {name: jax.tree.map(jnp.copy, drawn[name])
                                                           for name in start.ema}
                made[seed] = dataclasses.replace(start, variables=drawn, ema=averaged)
        return made[seed]
    return initial


def wide(state):
    """`state` as a float64 truth's inputs (`widened`), its PRNG keys copies of its own, which a step
    donates."""
    return jax.tree.map(lambda leaf: jnp.copy(leaf) if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key)
                        else widened(leaf), state)


def on_host(tree):
    """`tree`'s arrays on the host, a PRNG key as its key data."""
    return jax.device_get(jax.tree.map(lambda leaf: jax.random.key_data(leaf) if jax.dtypes.issubdtype(
        leaf.dtype, jax.dtypes.prng_key) else leaf, tree))


def stepped(model, optimizer, mesh: MeshSpec, devices: int, initial, *, variables=None, exact: bool = False,
            stage_local: bool = True, ema: float | None = 0.9, per_step: bool = False):
    """`STEPS` steps of `model` from the seed's state (`initial`) on the batch a draw gives, over
    `mesh`, its pipelined runs stage-local or whole on every stage (`stage_local`), its step compiled
    once for every draw, returning the variables, optimizer state and EMA as a checkpoint holds them,
    every layer its own (`StageLocal.saved`). `exact` runs in float64 from the state widened, under the
    caller's float64, as given; else an arm of Dew's own programs (`dew_programs`), which the gate compiles
    beside another under the same CPU compiler options. With `per_step`, each step's
    loss (`losses`) and the optimizer state each step leaves (`moments`: an Adam step's first moment holds
    its gradient), so a run is held step by step, not by its end alone."""
    built = []

    @(as_given if exact else dew_programs)
    def run(tokens, seed):
        if not built:
            held = model.clone(dtype=jnp.float64) if exact else model
            built.append(trainer(held, optimizer, mesh, devices, variables=variables,
                                 stage_local=stage_local, ema=ema))
            built[0].validate(steps=STEPS)
        steps = built[0]
        start = initial(int(seed))
        state = steps._as_step(wide(start) if exact else jax.tree.map(jnp.copy, start))
        batch = shard_batch(steps.device_mesh, {"text": tokens})
        if len(built) == 1:
            built.append(steps.compile(state, batch))
        losses, moments = [], []
        for _ in range(STEPS):
            state, loss, *_ = built[1](state, batch)
            if per_step:
                # Read off the step before the next donates it.
                losses.append(jax.device_get(loss))
                moments.append(jax.device_get(steps.stored(state).opt_state))
        saved = steps.stored(state)
        held = jax.device_get({name: getattr(saved, name) for name in ("variables", "opt_state", "ema")})
        return {**held, "losses": losses, "moments": moments} if per_step else held
    return run


def saving(make: Callable[..., Trainer]) -> int:
    """What a stage-local run spares each device against the same run with every layer whole on every
    stage (`Layout.stage_local`): the most a device holds of the state each places, as its validation
    reads it, one less the other; none for a run that keeps every layer whole."""
    held = [max(make(stage_local=local).validate(steps=1).device_bytes.values()) for local in (False, True)]
    return held[0] - held[1]


SEEDS = 8
"""Each storage cell's check-1 seeds."""


def assert_trains_as_replicated(model, optimizer, label: str, variables=None, *, mesh: MeshSpec = STAGED,
                                devices: int = 8):
    """`STEPS` steps over the stage layout with each pipelined run stage-local and with every layer whole
    on every stage (`Layout.stage_local`) leave the variables, optimizer state and EMA a checkpoint of each
    holds on par, against one device's float64 (check 1). Bits are no contract: XLA fuses a stacked leaf's
    FP32 Nesterov direction apart from its layers', one ulp that Newton-Schulz's BF16 cast can round apart
    (row 861's MuonClip, seed 1)."""
    given = None if variables is None else variables(0)
    assert saving(functools.partial(trainer, model, optimizer, mesh, devices, variables=given)) > 0, \
        "the decoder's run splits over its stages"
    assert_trains_as_unstaged(model, optimizer, label, variables, mesh=mesh, devices=devices)


def assert_trains_as_unstaged(model, optimizer, label: str, variables=None, *, mesh: MeshSpec | None = None,
                              devices: int = 1):
    """`STEPS` steps over `mesh` with each run stage-local and with none (`Layout.stage_local`) leave the
    variables, optimizer state and EMA a checkpoint of each holds on par, against one device's float64
    (check 1), each seed's state its own (`initials`, `variables(seed)` where given)."""
    given, mesh = None if variables is None else variables(0), MeshSpec() if mesh is None else mesh
    initial = initials(model, optimizer, variables)
    local, whole = (stepped(model, optimizer, mesh, devices, initial, variables=given, stage_local=held)
                    for held in (True, False))
    truth = stepped(model, optimizer, MeshSpec(), 1, initial, variables=given, exact=True)
    assert_as_exact(local, whole, draw, label, seeds=SEEDS, truth_fn=truth)


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_a_stage_local_decoder_trains_as_the_replicated_pipeline_through_each_optimizer(name):
    """Two steps of a decoder whose run two stages hold stacked, through each of Dew's optimizers,
    leave its variables, optimizer state and EMA on par with the same pipeline's with every layer whole
    on every stage (check 1): each rule that reads a leaf as one layer reads a stacked leaf as its layers.
    Read whole, a layer's norm scales stacked would decay as a matrix, Muon would find three sides,
    QK-Clip would find no maxima, LAMB would take one ratio over both stages, LaProp would clip both
    stages by one norm (row 3933), a group's pattern would miss, and int8 would quantize a moment one
    layer keeps in float32."""
    optimizer, fields = OPTIMIZERS[name]
    assert_trains_as_replicated(decoder(**fields), optimizer, f"stage-local {name}")


@pytest.mark.mesh(devices=8)
def test_a_stage_local_pipeline_after_a_replicated_prefix_of_other_layers_trains_as_the_replicated_one():
    """A decoder whose two first layers (gated delta nets) the stages replicate before the four attention
    layers two stages hold stacked trains as the same pipeline with every layer whole does: each layer's
    shapes read from where its store holds it (`CausalTransformer.layer_shapes`), a prefix layer's never
    from a stage's run named as the prefix's own run is, within its stage (train 1531's review)."""
    from test_serving import DELTA_NET

    model = decoder(num_layers=6, layer_types=("linear_attention",) * 2 + ("full_attention",) * 4,
                    kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": DELTA_NET}}})
    assert_trains_as_replicated(model, ADAM_FAST, "stage-local after a replicated prefix")


def lora(seed: int = 0, model=None, fp8_base=None):
    """A decoder (`model`, this module's by default) adapted on its query and value projections, its base
    and factors drawn by `seed`, the factors apart from zero so its forward and every factor's gradient read
    them; its base packed in FP8 where `fp8_base` makes its record from the base's variables."""
    model = decoder() if model is None else model
    variables = model.init(jax.random.key(seed), jnp.zeros((1, SEQ), jnp.int32))
    packed = {} if fp8_base is None else {"fp8_base": fp8_base(variables)}
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(model, variables, key=seed + 1, **packed)
    rng = np.random.default_rng(seed + 1)

    def drawn(leaf):
        zero = jnp.issubdtype(leaf.dtype, jnp.floating) and not np.any(leaf)
        return rng.normal(0, 0.02, leaf.shape).astype(leaf.dtype) if zero else leaf
    return adapter.model, jax.tree.map(drawn, adapter.variables)


@pytest.mark.mesh(devices=8)
def test_a_lora_adapter_over_a_stage_local_run_trains_as_the_replicated_pipeline():
    """A LoRA adapter's factors and its frozen base, both held stacked by stage, train two steps on par
    with the same pipeline training them whole on every stage (check 1): each stage's layers apply their
    own factors, which a stage finding no adapter target under its pipelined names (`stages/layers_j`)
    would leave untrained."""
    model, _ = lora()
    assert_trains_as_replicated(model, LORA_OPTIMIZER, "stage-local lora",
                                variables=lambda seed: lora(seed)[1])


def stream():
    """Each step's own batch, a stream that keeps its position, so a resume reads on where it stopped."""
    def batch_at(step: int) -> dict:
        return token_rows(VOCAB, BATCH, SEQ + 1, seed=step)
    return Loader(train=lambda partition: Replaying(batch_at), val=None, records=None, batch=BATCH)


@pytest.mark.mesh(devices=8)
def test_the_state_a_stage_local_fit_returns_is_the_one_it_holds_and_reads_off_the_mesh(tmp_path):
    """A stage-local run keeps one state, which `fit` returns and an Observe reads as the step holds it,
    each layer on its own stage's devices, with no copy of every layer on every stage (ledgers 3438,
    3457): its model reads it off the mesh as its stored layers, computing from it what it computes from
    the same state with every layer whole (`Trainer.stored`), which is what the run's last checkpoint
    holds; the objective's pipeline generates from it; and it trains on when handed back to `fit`."""
    model, optimizer = decoder(), optax.adam(1e-2)
    run = trainer(model, optimizer, STAGED, 8, checkpoints=Checkpoints(str(tmp_path)))
    observe = Observe(STEPS, lambda state: (state.variables, state.opt_state, state.ema))
    trained = run.fit(stream(), steps=STEPS, log_every=1, observe=observe, checkpoint_every=STEPS)
    # No copy of every layer on every stage: each device holds less of fit's state than of every layer whole.
    assert all(bytes_on(trained, device) < bytes_on(run.stored(trained), device)
               for device in run.device_mesh.devices.flat)
    observed, returned = observe.values[-1][1], on_host((trained.variables, trained.opt_state, trained.ema))
    assert jax.tree.structure(observed) == jax.tree.structure(returned)
    for mine, theirs in zip(jax.tree.leaves(observed), jax.tree.leaves(returned), strict=True):
        np.testing.assert_array_equal(mine, theirs)
    stored = run.stored(trained)
    alone = trainer(model, optimizer, MeshSpec(fsdp=2), 2, checkpoints=Checkpoints(str(tmp_path)))
    held = on_host((stored.variables, stored.opt_state, stored.ema))
    # Placed as its step holds it, a one-stage scan's runs stacked, read on their stored layers.
    placed = alone.stored(alone.place()[0])
    restored = on_host((placed.variables, placed.opt_state, placed.ema))
    assert jax.tree.structure(restored) == jax.tree.structure(held)
    for mine, theirs in zip(jax.tree.leaves(restored), jax.tree.leaves(held), strict=True):
        np.testing.assert_array_equal(mine, theirs)
    ids = jnp.asarray(token_rows(VOCAB, 2, SEQ, seed=3457)["text"])
    # Both in the step's form, the stored state staged again (`Trainer.staged`): one program, bit for bit.
    np.testing.assert_array_equal(np.asarray(model.apply(dict(trained.variables), ids)),
                                  np.asarray(model.apply(dict(run._as_step(stored).variables), ids)))
    generated = [run.objective.pipeline(held)([[1, 2]], 4, key=0).host() for held in (trained, stored)]
    np.testing.assert_array_equal(np.asarray(generated[0].tokens), np.asarray(generated[1].tokens))
    assert int(trainer(model, optimizer, STAGED, 8).fit(stream(), steps=STEPS + 1, log_every=1,
                                                       state=trained).step) == STEPS + 1


@pytest.mark.mesh(devices=8)
def test_a_stage_local_runs_episodes_score_the_model_every_layer_whole():
    """A split a stage-local run scores by flying its model (`Episodes`) reads its variables with every
    layer whole, as a policy outside the mesh reads them: what it scores at the last step is its scorer's
    score of the averaged model the run returns (ledger 3439)."""
    from recording import RecordingTracker

    from dew.objectives.base import Shown
    from dew.training import Episodes, EvalSuite

    model = decoder()
    ids = jnp.asarray(token_rows(VOCAB, 2, SEQ, seed=3439)["text"])

    def flown(variables, key):
        return {"logit": float(jnp.mean(model.apply({"params": variables["params"]}, ids)))}

    run = trainer(model, OptimConfig(optimizer=AdamW(), lr=1e-2), STAGED, 8)
    run.tracker = RecordingTracker()
    trained = run.fit(stream(), steps=STEPS, log_every=1,
                      validation={"flight": EvalSuite(Episodes(flown, {"logit": Shown()}), every=STEPS)})
    scored = [(step, values["flight/logit"]) for step, values in run.tracker.scalars
              if "flight/logit" in values]
    # The split flew the averaged model the run ends with, the one its returned state holds.
    assert scored == [(STEPS, flown(trained.averaged, None)["logit"])]


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("kind", ["decision", "ppo"])
def test_a_headed_or_actor_critic_objectives_decoders_keep_their_runs_stage_local(kind):
    """A decision's headed model keeps its backbone's run stacked by stage, each device its own stage's
    layers, as an LM's decoder does, and PPO its policy's and its critic's (ledger 3440): over two stages
    each device is spared what each decoder's run spares it as an LM's decoder, where they held every
    layer whole on every stage, silently."""
    from dew.data.text import ByteTokenizer
    from dew.decision import DecisionObjective, Specials
    from dew.objectives.rl.ppo import PPOObjective, ValueHead

    if kind == "decision":
        objective = DecisionObjective(decoder(vocab_size=260, max_seq_len=32), tokenizer=ByteTokenizer(),
                                      specials=Specials(None, 10, 0, "\x00", 255),
                                      layout=SegmentLayout.state_first_row(max_len=32, head_max_len=24,
                                                                           option_tokens=6))
        decoders = [decoder(vocab_size=260, max_seq_len=32)]
    else:
        objective = PPOObjective(decoder(), SEQ, critic=ValueHead(decoder()))
        decoders = [decoder(), decoder()]

    def run(stage_local: bool) -> Trainer:
        return Trainer(objective, ADAM, key=jax.random.key(0), mesh=STAGED,
                       advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD, stage_local=stage_local)),
                       tracker=None)

    # Each decoder's run alone, an LM's without an average, as a lower bound of what it spares.
    alone = sum(saving(functools.partial(trainer, model, ADAM, STAGED, 8, ema=None))
                for model in decoders)
    assert alone > 0 and saving(run) >= alone


@pytest.mark.mesh(devices=8)
def test_a_stage_local_checkpoint_resumes_on_two_stages_and_on_one(tmp_path):
    """A run over two stages checkpoints every layer as one device holds it: a resume over one stage
    places exactly the layers, moments and EMA it wrote, and steps on; and a run over two stages that
    stopped after its first step resumes from that checkpoint into the second step the uninterrupted
    run took, bit for bit."""
    model = decoder()
    optimizer = OptimConfig(optimizer=AdamW(weight_decay=0.1), lr=1e-2)

    def fit(directory, mesh: MeshSpec, devices: int, steps: int):
        run = trainer(model, optimizer, mesh, devices, checkpoints=Checkpoints(str(directory)))
        return run, run.fit(stream(), steps=steps, checkpoint_every=1, log_every=1)

    whole, trained = fit(tmp_path / "whole", STAGED, 8, 2)
    fit(tmp_path / "halted", STAGED, 8, 1)
    _, resumed = fit(tmp_path / "halted", STAGED, 8, 2)
    leaves = (jax.tree.leaves(on_host(state)) for state in (resumed, trained))
    for mine, theirs in zip(*leaves, strict=True):
        np.testing.assert_array_equal(mine, theirs)

    written = jax.device_get(whole.stored(trained))
    # A ranked weights-only save of the staged run writes its model alone, staged into its stages' rows as
    # its resumable saves are, and reads back as they wrote it.
    best = 100
    stepped = dataclasses.replace(trained, step=jnp.asarray(best, trained.step.dtype))
    whole.checkpoints.save(best, stepped, None, weights_only=True,
                           ranking=Ranking("train/loss", 0.0, weights_only=True),
                           _laid=_Laid(held_apart=whole._staging.apart, staging=whole._staging))
    whole.checkpoints.wait()
    assert set(whole.checkpoints.stored(best)) == set(MODEL_STATE)
    model_only, _ = whole.checkpoints.restore(None, best)
    for mine, theirs in zip(jax.tree.leaves(model_only["variables"]), jax.tree.leaves(written.variables),
                            strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))
    alone = trainer(model, optimizer, MeshSpec(fsdp=2), 2, checkpoints=Checkpoints(str(tmp_path / "whole")))
    alone.validate(steps=3)
    # Placed as its step holds it, a one-stage scan's runs stacked, read on their stored layers.
    placed = alone.stored(alone.place()[0])
    for name in ("variables", "opt_state", "ema"):
        restored, held = jax.device_get(getattr(placed, name)), getattr(written, name)
        assert jax.tree.structure(restored) == jax.tree.structure(held), name
        for mine, theirs in zip(jax.tree.leaves(restored), jax.tree.leaves(held), strict=True):
            np.testing.assert_array_equal(mine, theirs)
    assert int(alone.fit(stream(), steps=3, log_every=1).step) == 3


def scaled_by_progress() -> optax.GradientTransformationExtraArgs:
    """Each update scaled by the run's progress where a commit hands it one (a run bounded in examples),
    as it is otherwise: an entrywise transformation of an extra argument."""
    def update(updates, state, params=None, *, progress=None, **extra):
        return (updates if progress is None else jax.tree.map(lambda leaf: leaf * progress, updates)), state

    return optax.GradientTransformationExtraArgs(lambda params: optax.EmptyState(), update)


def doubled_gains() -> optax.GradientTransformation:
    """Each leaf's update scaled by a sum of squares doubled 64 times: of the leaf's own entries where it
    is of rank one, of each entry plus one at any other rank, so a stacked leaf's rows' gains are other
    sums than its layers'. A sum named modulo 2**64 names both alike, doubling empties it."""
    def update(updates, state, params=None):
        def scaled(gradient):
            read = gradient if gradient.ndim == 1 else gradient + 1
            gain = jnp.sum(read * read, axis=-1)
            for _ in range(64):
                gain = gain + gain
            return gradient * (0.0 * gain[..., None])
        return jax.tree.map(scaled, updates), state
    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


def mapped_by_row(batch_size: int | None = None) -> optax.GradientTransformation:
    """Each leaf's update through a loop over its leading axis where it holds a stack of matrices
    (`jax.lax.map`, `batch_size` of them a step, as a chunked Newton-Schulz maps its matrices), each matrix
    by itself otherwise: over a stacked leaf the loop scans the stack along its own rows, each step its next
    stored layers, read as over each layer."""
    def update(updates, state, params=None):
        def mapped(gradient):
            if gradient.ndim < 3:
                return jnp.tanh(gradient)
            return jax.lax.map(jnp.tanh, gradient, batch_size=batch_size)
        return jax.tree.map(mapped, updates), state
    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


def carried_across_rows() -> optax.GradientTransformation:
    """Each stacked leaf's update through a loop over its leading axis that carries a running sum of the
    rows before each: each row's update reads every earlier stored layer, no expression of its own."""
    def update(updates, state, params=None):
        def carried(gradient):
            if gradient.ndim < 3:
                return gradient
            return jax.lax.scan(lambda before, row: (before + row, row + before), jnp.zeros_like(gradient[0]),
                                gradient)[1]
        return jax.tree.map(carried, updates), state
    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


def mapped_beside_a_callback() -> optax.GradientTransformation:
    """`mapped_by_row`'s loop whose steps each hand the whole stacked leaf's sum to a callback: a step that
    acts beside what it returns, reading every stored layer, compared by no result."""
    def update(updates, state, params=None):
        def mapped(gradient):
            if gradient.ndim < 3:
                return jnp.tanh(gradient)

            def step(row):
                jax.debug.callback(lambda total: None, jnp.sum(gradient))
                return jnp.tanh(row)
            return jax.lax.map(step, gradient)
        return jax.tree.map(mapped, updates), state
    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


def called_beside() -> optax.GradientTransformation:
    """Each leaf's update `tanh`, row by row, beside a callback handed the whole stacked leaf's sum outside
    any loop: an update that acts beside what it returns, reading every stored layer, compared by no
    result."""
    def update(updates, state, params=None):
        def called(gradient):
            jax.debug.callback(lambda total: None, jnp.sum(gradient))
            return jnp.tanh(gradient)
        return jax.tree.map(called, updates), state
    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


def called_on_a_layer() -> optax.GradientTransformation:
    """Each leaf's update `tanh`, and beside a layer's own vector (a bias, a norm's scale) a callback over
    it, which its stacked rows, one rank more, take without: the stack's program acts on nothing, its
    layer's beside its result, which a stage holding its own layers would drop (review of Train 1224's
    fixes: admitted)."""
    def update(updates, state, params=None):
        def mapped(gradient):
            if gradient.ndim < 2:
                jax.debug.callback(lambda total: None, jnp.sum(gradient))
            return jnp.tanh(gradient)
        return jax.tree.map(mapped, updates), state
    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


def spread_sums() -> optax.GradientTransformation:
    """Each leaf's update from a primitive of its own named `copy`, JAX's entrywise copy's name, that
    broadcasts its operand's sum over it: no operation one entry at a time, whatever its name."""
    from jax.extend.core import Primitive
    from jax.interpreters import mlir

    def spread(value):
        return jnp.broadcast_to(jnp.sum(value), value.shape)

    copy = Primitive("copy")
    copy.def_impl(spread)
    copy.def_abstract_eval(lambda value: value)
    mlir.register_lowering(copy, mlir.lower_fun(spread, multiple_results=False))

    def update(updates, state, params=None):
        return jax.tree.map(lambda gradient: -1e-3 * jnp.tanh(copy.bind(gradient)), updates), state
    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


def split_sgd() -> OptimConfig:
    """A layer-wise spec's config split into groups by the layers' own paths, which label a stack's layers
    apart."""
    return OptimConfig(optimizer=LayerwiseSgd(), lr=1e-3,
                       param_groups=(ParamGroup("first", ("layers_0/*",)), ParamGroup("rest", ("*",))))


STAGE_LOCAL = {"adam": lambda: optax.adam(1e-3), "sgd-momentum": lambda: optax.sgd(1e-3, momentum=0.9),
               "adamw-scheduled": lambda: optax.adamw(optax.cosine_decay_schedule(1e-3, 8), weight_decay=0.1),
               "progress-scaled": lambda: optax.chain(scaled_by_progress(), optax.sgd(1e-3)),
               "clipped-adamw": lambda: optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3)),
               "mapped-by-row": mapped_by_row,
               "mapped-two-rows-a-step": functools.partial(mapped_by_row, batch_size=2),
               # A config's Muon built before the trainer is handed it, read as its config is (Main's
               # ruling on row 14192: kept whole, its scan stacking its runs within each step).
               "muon-built": lambda: OptimConfig(optimizer=Muon(), lr=1e-3).build(8)}
"""Transformations whose update reads each stored layer of a stacked leaf by the same expression of that
layer's entries as over the stored layers (`whole_reading`): each run stays stage-local."""
WHOLE = {"lamb": lambda: optax.lamb(1e-3), "adafactor": lambda: optax.adafactor(1e-3),
         # A decay masked by rank decides otherwise over a stacked leaf, whose bias is rank three.
         "rank-masked": lambda: optax.adamw(1e-3, mask=lambda params: jax.tree.map(lambda leaf: leaf.ndim > 1,
                                                                                     params)),
         # An OptimConfig's transformation is built over the run's length, which fit gives.
         "adafactor-config": lambda: OptimConfig(optimizer=Optax('optax:adafactor'), lr=1e-3),
         "doubled-gains": doubled_gains, "spread-sums": spread_sums,
         # A loop over a stack that carries across its rows, acts beside its results, or takes no step.
         "carried-across-rows": carried_across_rows, "mapped-beside-a-callback": mapped_beside_a_callback,
         "called-beside": called_beside, "called-on-a-layer": called_on_a_layer,
         # The same build wrapped by a transformation of optax's own, which states none of it.
         "muon-built-wrapped": lambda: optax.chain(OptimConfig(optimizer=Muon(), lr=1e-3).build(8),
                                                   optax.scale(1.0)),
         # A layer-wise spec's build split into groups by the layers' own paths, which label a stack's
         # layers apart: its update one rule a group, plain SGD's, which holds no state (train 1504's F1:
         # trusted, it crashed at its first commit).
         "sgd-split-groups-built": lambda: split_sgd().build(8),
         # The same config handed unbuilt, which the trainer builds (train 1519's P-F5: trusted).
         "sgd-split-groups-config": split_sgd,
         # A user's own spec returning optax.lamb, which states no layer-wise rule (train 1504's F2: trusted,
         # one trust ratio across a stack's layers), and one subclassing AdamW to return it (its review:
         # trusted by the rule AdamW states).
         "own-lamb-built": lambda: OptimConfig(optimizer=OwnLamb(), lr=1e-3).build(8),
         "adamw-lamb-built": lambda: OptimConfig(optimizer=AdamWLamb(), lr=1e-3).build(8)}
"""Transformations whose update reads a leaf whole, or whose build reads its tree's shapes: each keeps every
layer whole on every stage."""


@dataclasses.dataclass(frozen=True)
class OwnLamb(OptimizerSpec):
    """A user's own spec: optax's LAMB, its trust ratio each leaf's."""

    def factory(self):
        return optax.lamb


@dataclasses.dataclass(frozen=True)
class AdamWLamb(AdamW):
    """A user's AdamW building optax's LAMB in its place, its trust ratio each leaf's."""

    def factory(self):
        return optax.lamb

    def options(self):
        return {}


@dataclasses.dataclass(frozen=True)
class LayerwiseSgd(OptimizerSpec):
    """A spec stating its rule layer-wise (`OptimizerSpec.STACKED`): optax's SGD with no momentum, an
    entry at a time."""

    STACKED: ClassVar[bool] = True

    def factory(self):
        return optax.sgd


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("name", [*STAGE_LOCAL, "uneven", *WHOLE])
def test_a_transform_that_may_read_a_leaf_whole_keeps_every_layer_whole_and_trains(name):
    """Over two stages, a transformation given built whose update reads each stored layer of a stacked leaf
    by the same expression of that layer's entries as over the stored layers keeps each run stage-local
    (`whole_reading`): optax's Adam and SGD with momentum at a constant rate, AdamW's decay on a schedule,
    a scale by the run's progress, their moments, decay and scales a number at a time, AdamW after a clip
    by the global norm, its layers' sum (rows 3995, 4015, 4036), and a loop over a leaf's leading axis
    (`mapped_by_row`, a chunked Newton-Schulz's `lax.map`), which scans a stack along its own rows, over two
    runs of unequal depth too.
    One whose update reads a leaf whole, optax's LAMB, whose trust ratio would take one ratio over both
    stages, and Adafactor, whose factored moments and block clip read the leaf, given built or named by its
    import path in an `OptimConfig`, one whose build reads its tree's shapes (a decay masked by rank), one
    whose sums of squares differ by row and are doubled 64 times (`doubled_gains`), and one through a
    primitive that takes an entrywise operation's name and reads its operand whole (`spread_sums`), keep
    every layer whole on every stage, and the run's plan names what kept them whole. No per-layer view of a
    transform whose reductions only its own code knows is exact short of each layer a leaf of its own, so
    the run trains as `Layout(stage_local=False)` trains it, and steps. Each transformation is its own case,
    its own programs compiled (row 4343)."""
    if name == "uneven":
        # Two runs of unequal depth, four layers and two that share their keys and values, each output read
        # against its own run's rows.
        uneven = decoder(num_layers=6, kv_shared_layers=(4, 5))
        assert saving(functools.partial(trainer, uneven, optax.adam(1e-3), STAGED, 8, ema=None)) > 0
        return
    model, local = decoder(), name in STAGE_LOCAL
    given = (STAGE_LOCAL if local else WHOLE)[name]()
    saved = saving(functools.partial(trainer, model, given, STAGED, 8, ema=None))
    run = trainer(model, given, STAGED, 8, ema=None)
    assert int(run.fit(stream(), steps=1, log_every=1).step) == 1
    if local:
        assert saved > 0
        assert "layers_whole_for" not in run.plan
    else:
        assert saved == 0
        assert run.plan["layers_whole_for"]


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=8)
def test_a_layer_wise_build_its_objective_wraps_is_read_as_any_transformation():
    """A Muon a layer-wise config built, which the run's objective wraps in a transformation of its own
    (`Objective.optimizer`), is read as any transformation is (`whole_reading`), not trusted as the build
    the run was handed: over two stages it keeps every layer whole and the plan names why (review of row
    14192's fix)."""
    class Wrapping(LMObjective):
        def optimizer(self, tx):
            return optax.chain(super().optimizer(tx), optax.scale(1.0))

    run = Trainer(Wrapping(decoder(), SEQ, ema_decay=None), OptimConfig(optimizer=Muon(), lr=1e-3).build(8),
                  key=jax.random.key(0), mesh=STAGED,
                  advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD)), tracker=None)
    run.device_mesh = STAGED.build(jax.devices()[:8])
    assert int(run.fit(stream(), steps=1, log_every=1).step) == 1
    assert run.plan["layers_whole_for"]


FOUR_STAGED = MeshSpec(fsdp=2, stage=4)
"""Four stages beside two fsdp shards over the eight devices: an eight-layer decoder's two a stage."""


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize(("batch_size", "mesh", "devices"),
                         [(1, STAGED, 8), (2, STAGED, 8), (3, FOUR_STAGED, 8)],
                         ids=["a-row-a-step", "two-rows-a-step", "a-remainder-mapped-apart"])
def test_a_loop_over_a_stack_trains_stage_local_as_its_layers_whole_do(batch_size, mesh, devices):
    """An eight-layer decoder's stages each holding their layers, a transformation's loop over each stacked
    leaf's first axis (`mapped_by_row`, one, two or three stored layers a step; at three over eight, the
    last two a remainder JAX maps apart and concatenates, review of Train 1224) keeps each run stage-local
    and trains on par with the same run with every layer whole on every stage (`Layout.stage_local=False`),
    against one device's float64 (check 1)."""
    assert_trains_as_replicated(decoder(num_layers=8), mapped_by_row(batch_size),
                                f"a loop over a stack, {batch_size} a step over {mesh.stage} stages",
                                mesh=mesh, devices=devices)


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("name", ["muon", "muonclip"])
def test_a_stage_local_run_reports_its_optimizers_groups_and_steps(name):
    """A run over two stages trained by `fit` through Muon reports where its optimizer sent each
    parameter as it starts (`OptimConfig.groups`), each stacked leaf read as its stored layers, and
    steps: read whole, a stacked projection would take one axis too many for Muon's matrix."""
    optimizer, fields = OPTIMIZERS[name]
    run = trainer(decoder(**fields), optimizer, STAGED, 8)
    assert int(run.fit(stream(), steps=1, log_every=1).step) == 1


@pytest.mark.mesh(devices=8)
def test_a_diloco_run_over_stages_keeps_each_layer_whole_on_every_stage():
    """DiLoCo's groups each hold an inner copy of the state on a first axis of their own, which a
    stage-local run would stack apart from the outer state's: a DiLoCo run over a stage axis keeps every
    pipelined layer whole on every stage, its outer and inner states alike, so its checkpoint holds each
    layer as one device's would."""
    def run(stage_local: bool) -> Trainer:
        return Trainer(LMObjective(decoder(), SEQ), OptimConfig(optimizer=AdamW(), lr=1e-2),
                       key=jax.random.key(0), mesh=MeshSpec(diloco=2, stage=2, fsdp=2),
                       advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD, stage_local=stage_local),
                                                diloco=DiLoCo(every=2, rate=0.7, momentum=0.9)),
                       tracker=None)

    assert saving(run) == 0


@pytest.mark.mesh(devices=8)
def test_a_stage_local_runs_largest_layer_gathers_what_the_replicated_pipelines_does():
    """The bytes a device gathers for a stage-local run's largest layer (`gathered_layer_bytes`), its
    layers stacked by stage, are the replicated pipeline's, every layer whole on every stage: a stacked run
    is read back onto its layers before it is sized, so a step's gathers combine up to one layer, not up to
    the run."""
    from dew.training.memory import gathered_layer_bytes

    found = []
    for stage_local in (True, False):
        run = trainer(decoder(), optax.adam(1e-3), STAGED, 8, stage_local=stage_local)
        state, _, _ = run.place()
        found.append(gathered_layer_bytes(run.objective, state.variables))
    assert found[0] is not None and found[0] == found[1], found


@pytest.mark.mesh(devices=8)
def test_a_stage_local_runs_inspection_reports_each_stored_layer_by_its_name():
    """An inspection of a stage-local run selects and summarizes each stored layer its stacked leaves hold,
    by the layer's own name: a path naming one layer reports that layer, and a glob reports each layer it
    matches apart, the scalars the same pipeline with every layer whole on every stage logs. Each layer's
    statistic is its own rows': its sum of squares over its values, which either program reduces in fp32,
    within fp32's reduction bound of the other's, where another layer's rows would part far beyond it."""
    watched = Inspection(paths=("layers_0/self_attn/q_proj/kernel", "*mlp/up_proj/kernel"),
                         targets=("params",), every=1)
    logged, runs = [], []
    for stage_local in (True, False):
        run = Trainer(LMObjective(decoder(), SEQ), OptimConfig(optimizer=AdamW(), lr=1e-2),
                      key=jax.random.key(0), mesh=STAGED,
                      advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD,
                                                                         stage_local=stage_local),
                                               inspection=watched),
                      tracker=None)
        logged.append(inspected(run, stream().train(None).__next__(), steps=1))
        runs.append(run)
    local, replicated = logged
    assert sorted(local) == sorted(replicated)
    named = {f"inspect/params/{layer}/kernel/rms"
             for layer in ("layers_0/self_attn/q_proj", "layers_3/mlp/up_proj")}
    assert named <= set(local)
    sizes = {parameter_name(path): leaf.size for path, leaf in jax.tree_util.tree_flatten_with_path(
        runs[1].initial_state().variables["params"])[0]}
    for name in (name for name in local if name.endswith("/rms")):
        size = sizes[name.removeprefix("inspect/params/").removesuffix("/rms")]
        squares = [np.float64(scalars[name]) ** 2 * size for scalars in (local, replicated)]
        assert_fp32_reduction_bound(squares[0], squares[1], squares[1], size)


@pytest.mark.mesh(devices=8)
def test_m3_given_dimension_numbers_keeps_every_layer_whole_and_trains():
    """M3 given its matrices' dimension numbers, which may name a stored layer's axes or a stacked leaf's as
    their caller wrote them, keeps every layer whole on every stage (`M3GivenState`), as M3 by its own
    default does not: the given form steps as the replicated pipeline does."""
    given = optax.multi_transform(
        {"m3": optax.chain(scale_by_m3(beta1=0.9, beta2=0.95, beta3=0.99, alpha=5.0, eps=1e-8, frequency=2,
                                       weight_dimension_numbers=lambda tree: jax.tree.map(
                                           lambda _: optax.contrib.MuonDimensionNumbers(), tree)),
                           optax.scale_by_learning_rate(1e-2)),
         "adam": optax.adam(1e-2)},
        lambda params: jax.tree.map(lambda matrix: "m3" if matrix else "adam", weight_decay_mask(params)))
    assert saving(functools.partial(trainer, decoder(), given, STAGED, 8, ema=None)) == 0
    assert int(trainer(decoder(), given, STAGED, 8, ema=None).fit(stream(), steps=1, log_every=1).step) == 1


@pytest.mark.mesh(devices=8)
def test_a_distillation_runs_student_keeps_its_run_stage_local():
    """A distillation run over two stages keeps its student's decoder run stacked by stage, each device
    spared what the student spares it as an LM's decoder (ledger 3460), where it kept every layer whole
    and only logged."""
    from dew.objectives.distillation import DistillationObjective

    student, teacher = decoder(), decoder()

    def run(stage_local: bool) -> Trainer:
        objective = DistillationObjective(LMObjective(student, SEQ, ema_decay=None),
                                          LMObjective(teacher, SEQ, ema_decay=None))
        return Trainer(objective, ADAM, key=jax.random.key(0), mesh=STAGED,
                       advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD, stage_local=stage_local)),
                       tracker=None)

    alone = saving(functools.partial(trainer, student, ADAM, STAGED, 8, ema=None))
    assert saving(run) == alone > 0


@pytest.mark.mesh(devices=8)
def test_a_gauss_newton_run_keeps_every_layer_whole():
    """Gauss-Newton forms its update's system over every parameter on each device, which holds each layer
    whole whatever the storage: its run over two stages keeps every layer whole on every stage, as its
    docs say, its empty state read as the transform it is (ledger 3463), where it went stage-local."""
    from dew.gauss_newton import gauss_newton

    assert saving(functools.partial(trainer, decoder(), gauss_newton(damping=1e-3), STAGED, 8, ema=None)) == 0


@pytest.mark.mesh(devices=8)
def test_a_stage_local_lora_fit_merges_and_saves_as_every_layer_whole(tmp_path):
    """A LoRA fit over two stages, its state as the run holds it, merges and saves its adapter as the same
    state with every layer whole does (ledger 3476): the readers by layer name read a stage-local store as
    its stored layers, where they raised KeyError on its stacked runs."""
    model = decoder()
    base = model.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32))
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(model, base, key=1)
    run = trainer(adapter.model, LORA_OPTIMIZER, STAGED, 8, variables=adapter.variables)
    trained = run.fit(stream(), steps=1, log_every=1)
    held, whole = trained.variables, run.stored(trained).variables
    merged = [on_host(adapter.merge(variables)) for variables in (held, whole)]
    assert jax.tree.structure(merged[0]) == jax.tree.structure(merged[1])
    for mine, theirs in zip(jax.tree.leaves(merged[0]), jax.tree.leaves(merged[1]), strict=True):
        np.testing.assert_array_equal(mine, theirs)
    written = []
    for name, variables in (("held", held), ("whole", whole)):
        adapter.save(variables, tmp_path / name)
        written.append({path.name: path.read_bytes() for path in sorted((tmp_path / name).iterdir())})
    assert written[0] == written[1]


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=8)
def test_a_one_stage_scan_holds_layers_adapted_otherwise_as_runs_of_their_own():
    """A LoRA run whose layers' adapters scale apart (one alpha on layers 0 and 1, another on 2 and 3, the
    factors' shapes alike) runs them as two scanned runs (`CausalTransformer.scanned_like`), and its
    one-stage state holds them so, as its forward reads them, where it planned one run of four the forward
    never read; a state stacked so, handed to a run that does not scan, is read back onto its layers."""
    model = decoder()
    base = model.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32))
    adapter = LoRA(rank=2, modules=("q_proj",), alpha=4.0).apply(model, base, key=1)
    targets = {path: (dataclasses.replace(target, alpha=8.0) if any(f"layers_{index}" in path
                                                                     for index in (2, 3)) else target)
               for path, target in adapter.targets.items()}
    uneven = Adapter.bound(model, adapter.variables, targets, adapter.rslora, adapter.dropout,
                           adapter.layouts)
    batch = shard_batch(MeshSpec(fsdp=2).build(jax.devices()), token_rows(VOCAB, BATCH, SEQ + 1))
    run = trainer(uneven.model, LORA_OPTIMIZER, MeshSpec(fsdp=2), 8, variables=uneven.variables)
    run.validate(steps=1)
    state, _, _ = run.place()
    assert set(state.variables["params"]["stages"]) == {"layers_0_1", "layers_2_3"}
    moved, loss, *_ = run.compile(state, batch)(state, batch)
    assert np.isfinite(float(loss))
    plain = Adapter.bound(model, adapter.variables, targets, adapter.rslora, adapter.dropout, adapter.layouts)
    # The same stack a layer at a time (`stacked`), whose run holds no stage-local state.
    with stacked(scanned=False):
        looped = trainer(plain.model, LORA_OPTIMIZER, MeshSpec(fsdp=2), 8, variables=plain.variables)
        looped.validate(steps=1)
        received = looped._as_step(moved)
    assert "stages" not in received.variables["params"]
    for name, leaves in on_host(run.stored(moved).variables["params"]).items():
        np.testing.assert_array_equal(np.asarray(jax.tree.leaves(leaves)[0]),
                                      np.asarray(jax.tree.leaves(on_host(received.variables["params"])[name])[0]))


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=8)
def test_a_periodic_one_stage_state_goes_back_onto_its_layers_for_a_run_that_does_not_scan():
    """A one-stage state a scanned periodic stack holds (sliding and full attention alternating, each
    position of the period stacked under the run) reads back onto its layers for the same stack that does
    not scan, its parameters and every moment alike, period and all."""
    kinds = {"layer_types": ("sliding_attention", "full_attention") * 2,
             "kinds": {"sliding_attention": {"window": 4}}}
    optimizer = OptimConfig(optimizer=AdamW(**SMOOTH), lr=1e-2)
    scanned = trainer(decoder(**kinds), optimizer, MeshSpec(fsdp=2), 8)
    scanned.validate(steps=1)
    batch = shard_batch(MeshSpec(fsdp=2).build(jax.devices()), token_rows(VOCAB, BATCH, SEQ + 1))
    state, _, _ = scanned.place()
    moved = scanned.compile(state, batch)(state, batch)[0]
    assert "stages" in moved.variables["params"]
    with stacked(scanned=False):
        looped = trainer(decoder(**kinds), optimizer, MeshSpec(fsdp=2), 8)
        looped.validate(steps=1)
        received = looped._as_step(moved)
    for mine, theirs in zip(jax.tree.leaves(on_host((received.variables, received.opt_state))),
                            jax.tree.leaves(on_host(((stored := scanned.stored(moved)).variables,
                                                     stored.opt_state))), strict=True):
        np.testing.assert_array_equal(mine, theirs)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=8)
def test_a_frozen_base_scanned_under_a_rung_that_recomputes_named_residuals_keeps_the_rest():
    """Under rung 1 (`all_but_delta_memory`, a block that recomputes its delta memory alone and keeps every
    other value), a one-stage scan that reads a frozen base's rows (`decoder_stack._rows_recomputed`) keeps
    what the rung keeps for its backward, more than the full rung recomputing the whole layer: where it
    recomputed the whole layer, the cheapest rung cost what the dearest does in time and held no more."""
    held = {}
    for rung in ("all_but_delta_memory", "full"):
        model = decoder(remat=rung)
        base = model.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32))
        adapter = LoRA(rank=2, modules=("q_proj",)).apply(model, base, key=1)
        run = trainer(adapter.model, LORA_OPTIMIZER, MeshSpec(fsdp=2), 8, variables=adapter.variables)
        run.validate(steps=1)
        state, _, _ = run.place()
        variables = jax.device_get(state.variables)
        ids = jnp.asarray(token_rows(VOCAB, 2, SEQ)["text"])

        def loss(params, variables=variables, model=adapter.model, ids=ids):
            return jnp.mean(model.apply({**variables, "params": params}, ids) ** 2)
        compiled = jax.jit(jax.grad(loss)).lower(variables["params"]).compile()
        held[rung] = compiled.memory_analysis().temp_size_in_bytes
    assert held["all_but_delta_memory"] > held["full"], held


ROWS_SEEDS = 8
"""Check 1's declared seeds for a frozen base read where it lies against one stacked each step."""


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=8)
def test_a_one_stage_scan_reads_a_frozen_base_where_it_lies():
    """A LoRA run over a decoder that scans its layers on one stage holds its adapter's factors stacked as
    the scan reads them, and its frozen base on its stored layers, the arrays the run was given, each
    iteration reading its layer's rows where they lie (`decoder_stack.LAYER_ROWS`), so the base is held
    once whatever else holds it (row 4751): its step holds fewer temporaries than the step whose state
    stacks the base too, a copy of it made each time it runs, and updates on par with it (check 1)."""
    model = decoder()
    base = model.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32))
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(model, base, key=1)
    batch = shard_batch(MeshSpec(fsdp=2).build(jax.devices()), token_rows(VOCAB, BATCH, SEQ + 1))
    arms = []
    for stage_local in (True, False):
        run = trainer(adapter.model, LORA_OPTIMIZER, MeshSpec(fsdp=2), 8, variables=adapter.variables,
                      stage_local=stage_local)
        run.validate(steps=1)
        state, _, _ = run.place()
        step = run.compile(state, batch)
        arms.append((run, state, step, run.executable.memory_analysis().temp_size_in_bytes))
    (run, rows, _, rows_temporaries), (_, _, _, stacked_temporaries) = arms
    assert "stages" in rows.variables["params"] and "stages" not in rows.variables[FROZEN]
    assert set(rows.variables[FROZEN]) == set(on_host(adapter.variables)[FROZEN])
    assert rows_temporaries < stacked_temporaries, (rows_temporaries, stacked_temporaries)

    # The two programs a step's gradient runs, the rows read in place and the base stacked each step, on
    # par (check 1): the gradient of the adapter's factors as they are stored, the base joined in as the
    # objective joins it.
    factors, frozen = on_host(run.stored(rows).variables["params"]), on_host(rows.variables[FROZEN])
    (site,) = adapter.model.stage_sites({"params": merge(factors, frozen)}, 1)

    def gradient(model, factors, frozen, *, staged: bool):
        def loss(factors, text):
            moving = site.view.stage_form("params", factors, stacked_rows) if staged else factors
            return jnp.mean(model.apply({"params": merge(moving, frozen)}, text) ** 2)
        return jax.jit(lambda text: jax.grad(loss)(factors, text))

    def draw(seed):
        return (jnp.asarray(token_rows(VOCAB, 2, SEQ, seed=seed)["text"]),)

    wide = adapter.model.clone(dtype=jnp.float64)
    assert_as_exact(gradient(adapter.model, factors, frozen, staged=True),
                    gradient(adapter.model, factors, frozen, staged=False), draw,
                    "a frozen base read where it lies", seeds=ROWS_SEEDS,
                    truth_fn=gradient(wide, widened(factors), widened(frozen), staged=False))
    assert rows_temporaries < stacked_temporaries, (rows_temporaries, stacked_temporaries)


def one_stage_temp(model, variables, *, scan: bool, mesh: MeshSpec | None = None, devices: int = 1) -> int:
    """The temporaries of a stage-local run's step over `variables` on one stage of `devices` devices (`mesh`,
    one device's by default), its layers scanned or not."""
    mesh = MeshSpec() if mesh is None else mesh
    with stacked(scan):
        run = trainer(model, LORA_OPTIMIZER, mesh, devices, variables=variables)
        run.validate(steps=1)
        state, _, _ = run.place()
        batch = shard_batch(mesh.build(jax.devices()[:devices]), token_rows(VOCAB, BATCH, SEQ + 1))
        run.compile(state, batch)
        return run.executable.memory_analysis().temp_size_in_bytes


@pytest.mark.mesh(devices=8)
def test_a_frozen_base_read_where_it_lies_holds_no_more_than_the_layers_unscanned():
    """A LoRA run whose decoder computes in bf16 over float32 parameters and names no rung, its layers
    scanned on one stage and its frozen base read where it lies (`decoder_stack.LAYER_ROWS`), holds no
    more temporaries for its step than the same run over the layers unscanned: the backward reads each
    layer's rows again from the iteration's index, so no value made of them alone (a row cast to bf16)
    stacks among the scan's residuals (row 4751)."""
    model = decoder(dtype="bfloat16")
    base = model.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32))
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(model, base, key=1)
    held = {scan: one_stage_temp(adapter.model, adapter.variables, scan=scan, mesh=MeshSpec(fsdp=2),
                                 devices=8)
            for scan in (True, False)}
    assert held[True] <= held[False], held


@pytest.mark.mesh(devices=1)
def test_a_frozen_base_under_a_saving_rung_holds_no_more_than_naming_none():
    """A LoRA run over a frozen base read where it lies, its 24 layers scanned on one stage, holds no more
    temporaries for its step under the saving rung `minimal` than naming none: its blocks' own remat drops
    the CSE barriers a scanned body's separate loops make needless (`decoder_block.scanned_remat`), where its
    backward's body held one more of every value it saved (row 4751; 0.23 MB more than naming none here).
    The rung spares a layer's stacks each layer and recomputes the values it drops once an iteration, so it
    saves only past a depth: on XLA:CPU's own dot the recomputed attention scores' float32 temporaries
    outweigh eight layers' stacks, and 24 layers' spare 0.18 MB (train 1533)."""
    held = {}
    for remat in (None, "minimal"):
        model = decoder(dtype="bfloat16", num_layers=24, emb_features=256, mlp_features=1024, num_heads=4,
                        num_kv_heads=4, remat=remat)
        base = model.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32))
        adapter = LoRA(rank=4, modules=("q_proj", "v_proj")).apply(model, base, key=1)
        held[remat] = one_stage_temp(adapter.model, adapter.variables, scan=True)
    assert held["minimal"] <= held[None], held


@pytest.mark.mesh(devices=1)
def test_a_head_only_run_reads_its_frozen_layers_where_they_lie():
    """A head-only run whose decoder layers are all frozen (`dew.batch.freeze`), its layers scanned on one
    stage under a stage-local state, reads its frozen layers a row an iteration where they lie
    (`decoder_stack.LAYER_ROWS`, `DecoderBank.frozen`) and holds no more temporaries for its step than the
    same run over the layers unscanned: without trainable layer leaves `StageLocal` writes no `stages` entry
    into `params`, where the scan fell back to stacking every frozen layer each step (row 4751)."""
    model = decoder(dtype="bfloat16")
    base = model.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32))
    head = freeze(base, lambda path: not any(k.startswith("layers_") for k in path))
    held = {scan: one_stage_temp(model, head, scan=scan) for scan in (True, False)}
    assert held[True] <= held[False], held


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=1)
def test_a_stage_local_runs_layers_write_back_what_they_calibrate():
    """A stage-local state on one stage, its layers scanned, under a call that updates its `quantization`
    collection (a calibration scale each layer's query projection writes from its input) gives each layer
    its own write back, as the same call over the layers unstaged does: a collection the call updates stays
    on the scan's own path, never among the rows read where they lie, which are bound immutable (train
    1443's review: Flax refused the write)."""
    from flax import traverse_util

    from dew.nn.sharding import held_by_stage

    model = decoder()
    ids = jnp.asarray(np.random.default_rng(1443).integers(0, VOCAB, (2, SEQ)), jnp.int32)
    params = nn.unbox(model.init(jax.random.key(0), ids))["params"]
    sites = {path[:path.index("q_proj") + 1] for path in traverse_util.flatten_dict(params)
             if "q_proj" in path}
    calibration = traverse_util.unflatten_dict({(*site, "calibration"): jnp.zeros((), jnp.float32)
                                                for site in sites})

    def calibrating(next_fun, args, kwargs, context):
        if context.method_name == "__call__" and context.module.name == "q_proj":
            context.module.put_variable("quantization", "calibration", jnp.max(jnp.abs(args[0])))
        return next_fun(*args, **kwargs)

    (site,) = model.stage_sites({"params": params}, 1)
    staged = site.view.stage_form("params", params, stacked_rows)
    with nn.intercept_methods(calibrating):
        with held_by_stage((site,)):
            _, written = model.apply({"params": staged, "quantization": calibration}, ids,
                                     mutable=["quantization"])
        _, unstaged = model.apply({"params": params, "quantization": calibration}, ids,
                                  mutable=["quantization"])
    assert jax.tree.structure(written) == jax.tree.structure(unstaged)
    assert all(float(leaf) > 0 for leaf in jax.tree.leaves(written)), written


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=1)
def test_a_head_only_runs_frozen_layers_run_under_a_capture_of_every_method():
    """A head-only stage-local decoder whose every layer is frozen, under a caller's capture of every method
    (`capture_intermediates=lambda module, method: True`, a method returning no array among them), runs its
    layers as the plain stack does and captures them, as a decoder whose layers are not frozen does: its
    frozen layers are read where they lie only where no such capture is open (theme 74's review: the scan
    stacked a layer's string kind as its intermediates)."""
    from dew.nn.sharding import held_by_stage

    model = decoder()
    ids = jnp.asarray(np.random.default_rng(4751).integers(0, VOCAB, (2, SEQ)), jnp.int32)
    base = model.init(jax.random.key(0), ids)
    head = freeze(base, lambda path: not any(key.startswith("layers_") for key in path))
    (site,) = model.stage_sites({"params": head["params"], FROZEN: head[FROZEN]}, 1)
    assert site.frozen
    joined = {"params": merge(head["params"], head[FROZEN])}
    with held_by_stage((site,)):
        _, captured = model.apply(joined, ids, capture_intermediates=lambda module, method: True,
                                  mutable=["intermediates"])
    layers = sorted(captured["intermediates"])
    assert any(name.startswith("layers_") for name in layers), layers


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=1)
def test_a_head_only_run_over_frozen_layers_read_where_they_lie_trains_as_one_holding_no_stage_state():
    """A head-only run on one stage, its frozen layers read a row an iteration where they lie
    (`DecoderBank.frozen`), trains its head two steps on par with the same run holding no stage-local state,
    against one device's float64 (check 1): each iteration reads its own layer's rows, each layer drawn
    apart (theme 74's review: the memory bound alone holds a wrong row read)."""
    model = decoder()

    def head(seed: int):
        base = nn.unbox(model.init(jax.random.key(seed), jnp.zeros((1, SEQ), jnp.int32)))
        return freeze(base, lambda path: not any(key.startswith("layers_") for key in path))

    assert_trains_as_unstaged(model, LORA_OPTIMIZER, "a head-only run's frozen layers read where they lie",
                              head)


@pytest.mark.mesh(devices=8)
def test_a_stage_local_runs_rollout_samples_from_the_state_it_holds():
    """A rollout samples from the state a stage-local run holds, each layer on its own stage's devices,
    with no copy of every layer on every stage (ledger 3477): its policy reads the store off the mesh as
    its stored layers, choosing the tokens the same state with every layer whole chooses."""
    model = decoder()
    run = trainer(model, ADAM_FAST, STAGED, 8)
    read = []

    def rollout(state, batch, key, *, objective):
        del objective
        stored = run.stored(state)
        greedy = [np.argmax(np.asarray(model.apply(dict(variables), batch["text"])), axis=-1)
                  for variables in (state.variables, stored.variables)]
        # The variables the policy reads, not the optimizer's state, which a whole copy left stacked.
        read.append((all(bytes_on(state.variables, device) < bytes_on(stored.variables, device)
                         for device in run.device_mesh.devices.flat), greedy))
        return {**batch, "text": jnp.asarray(greedy[0], batch["text"].dtype)}

    run.rollout = rollout
    run.fit(stream(), steps=1, log_every=1)
    ((spared, (held, whole)),) = read
    assert spared
    np.testing.assert_array_equal(held, whole)


@pytest.mark.mesh(devices=8)
def test_a_stage_local_state_handed_to_another_run_starts_it_on_its_stored_layers():
    """The state a two-stage fit hands on starts a run of another layout as its stored layers do (ledger
    3487): a run over four stages given it by `fit(state=...)`, and a run with no stage axis given its
    variables by its objective (SFT into DPO), each start from every layer of it, where placement refused
    a store stacked over another count."""
    model, optimizer = decoder(), optax.adam(1e-2)
    trained = trainer(model, optimizer, STAGED, 8).fit(stream(), steps=1, log_every=1)
    stored = on_host(trainer(model, optimizer, STAGED, 8).stored(trained).variables)
    # Read before the four-stage fit takes the state over (`Trainer.fit`'s `state`).
    flat = Trainer(LMObjective(model, SEQ, variables=trained.variables), optimizer, key=jax.random.key(0),
                   mesh=MeshSpec(fsdp=2), advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD)),
                   tracker=None)
    started = on_host(flat.initial_state().variables)
    four = trainer(model, optimizer, MeshSpec(fsdp=2, stage=4), 8)
    restarted = four.fit(stream(), steps=2, log_every=1, state=trained)
    assert int(restarted.step) == 2
    # The four-stage run took the two-stage state over, its banks cut to four stages freed (row 12463's
    # review: the banks it cut stayed alive beside their stacks).
    assert all(leaf.is_deleted() for leaf in jax.tree.leaves(trained.variables["params"]))
    assert jax.tree.structure(started) == jax.tree.structure(stored)
    for mine, theirs in zip(jax.tree.leaves(started), jax.tree.leaves(stored), strict=True):
        np.testing.assert_array_equal(mine, theirs)


@pytest.mark.mesh(devices=8)
def test_a_server_reloads_a_stage_local_state_as_its_stored_layers():
    """A rollout server reloads the state a stage-local fit holds, which an asynchronous RL run pushes it
    (`NativeRolloutServer.load`, `Server.reload`), serving what the same state with every layer whole
    serves (ledger 3488), where it refused the stage form; a host copy is cut on the host (ledger 3489)."""
    from dew.inference import NativeRolloutServer, TextGeneration
    from dew.inference.serving import Server
    from dew.nn.backbones.layer_names import stored_layers
    from dew.sampling import Sampling

    model = decoder(max_seq_len=64)
    run = trainer(model, ADAM_FAST, STAGED, 8)
    trained = run.fit(stream(), steps=1, log_every=1)
    whole = jax.device_get(run.stored(trained).variables)
    assert all(isinstance(leaf, np.ndarray)
               for leaf in jax.tree.leaves(stored_layers(model, jax.device_get(trained.variables))))
    served = []
    for variables in (trained.variables, whole):
        task = TextGeneration(model, whole, None, sampling=Sampling(temperature=0.0))
        server = NativeRolloutServer(Server.from_task(task, slots=2, capacity=64))
        try:
            server.load(variables, 1)
            served.append(server.submit([1, 2, 3], 4, key=5).result().tokens)
        finally:
            server.close()
    assert served[0] == served[1]


@pytest.mark.mesh(devices=8)
def test_a_generation_from_a_stage_local_state_packs_its_projections():
    """A generation from the state a stage-local fit holds packs the projections the same state with every
    layer whole packs (ledger 3490), cutting its store onto its layers inside its call, where it packed
    none."""
    from dew.nn.projections import pending

    model = decoder()
    run = trainer(model, ADAM_FAST, STAGED, 8)
    trained = run.fit(stream(), steps=1, log_every=1)
    groups = [pending(model, variables) for variables in (trained.variables, run.stored(trained).variables)]
    assert groups[1] and groups[0] == groups[1]


@pytest.mark.mesh(devices=4)
def test_a_local_saves_rows_on_each_stages_mesh_are_recovered_where_its_holders_cover_every_mesh():
    """A local save of a pipeline's rows, each on its own stage's mesh (`StageLocal.saved`), records a grid
    a mesh (`Grid.each`), each with the rows on it, and a process that lost its copy recovers it where the
    processes holding the step hold a copy of every row on every mesh: either of two processes that each
    hold one device of every stage does, and one whose stage only the lost process holds does not (row
    10814: one grid alone was recorded, none for rows on several meshes, so no such step was recovered)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from dew.checkpoints._replicas import Grid, _covered

    devices = jax.devices()[:4]
    meshes = [Mesh(np.asarray(devices[2 * stage:2 * stage + 2]), ("data",)) for stage in range(2)]
    rows = {f"row{stage}": jax.ShapeDtypeStruct((4,), jnp.float32, sharding=NamedSharding(mesh, P()))
            for stage, mesh in enumerate(meshes)}
    grids = Grid.each(rows)
    assert grids is not None and len(grids) == 2 and all(len(grid.split) == 1 for grid in grids), grids
    interleaved = {device.id: index % 2 for index, device in enumerate(devices)}
    assert _covered(grids, frozenset({0}), interleaved) and _covered(grids, frozenset({1}), interleaved)
    apart = {device.id: 0 if index < 2 else 1 for index, device in enumerate(devices)}
    assert not _covered(grids, frozenset({0}), apart)


@pytest.mark.mesh(devices=8)
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("devices", [1, 8], ids=["1dev", "8dev"])
def test_a_one_stage_scanned_fit_keeps_shared_frozen_arrays_alive(devices):
    """A one-stage scanned fit's state returned on its stored layers (`StageLocal.stored`, consumed) donates
    its stacked `stages` arrays alone, its unstacked collections (`FROZEN`) untouched, so the arrays it
    shares with the objective's held tree and its initial state stay readable and a second fit reads them
    (row 12079: the frozen base was donated and deleted)."""
    model = decoder()
    base = nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32)))
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(model, base, key=1)
    objective = LMObjective(adapter.model, SEQ, variables=adapter.variables, ema_decay=None)
    run = Trainer(objective, optax.sgd(0.1), key=jax.random.key(2), mesh=MeshSpec(),
                  advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)), checkpoints=None, tracker=None)
    run.device_mesh = MeshSpec().build(jax.devices()[:devices])
    initial = run.initial_state()
    batch = token_rows(VOCAB, BATCH, SEQ + 1)
    data = Loader(train=lambda partition: iter([batch, batch]), val=None, records=BATCH, batch=BATCH)
    state = run.fit(data, steps=2, log_every=2)
    for held, before, after in zip(jax.tree.leaves(adapter.variables[FROZEN]),
                                   jax.tree.leaves(initial.variables[FROZEN]),
                                   jax.tree.leaves(state.variables[FROZEN]), strict=True):
        np.testing.assert_array_equal(np.asarray(held), np.asarray(after))
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))
    # Fitting again over the same adapter variables must still read the live frozen base.
    again = run.fit(data, steps=1, log_every=1)
    for held, after in zip(jax.tree.leaves(adapter.variables[FROZEN]),
                           jax.tree.leaves(again.variables[FROZEN]), strict=True):
        np.testing.assert_array_equal(np.asarray(held), np.asarray(after))


def test_a_fit_handed_a_scanned_runs_state_holds_it_once():
    """A scanned run's second fit, handed the state its first returned on its stored layers, stacks it by
    stage giving it the handed moving arrays (`Staging.supplied`, consumed): through its steps the devices
    hold the state once, the handed arrays consumed, as a plain layout's first step consumes them (row
    12463: a 4B run's second fit held the handed layers beside their stacks, 69 of a GH200's 90 GiB, and
    fit no rung); the objective's frozen tree is never given."""
    import gc

    from dew.data import Memory
    from dew.data.pipeline import Pipeline

    model = models.build("causal_transformer", **{**TINY_DECODER, "vocab_size": VOCAB, "num_layers": 4,
                                                  "max_seq_len": SEQ})
    variables = dict(LMObjective(model, SEQ).init(jax.random.key(0)))
    variables[FROZEN] = {"spare": jnp.ones((256,), jnp.float32)}
    objective = LMObjective(model, SEQ, variables=variables)
    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), split=1)
    rows = Pipeline(Memory(token_rows(VOCAB, 64, SEQ + 1))).repeat().batch(BATCH)
    state = trainer.fit(rows, steps=1, log_every=100)
    held = sum(leaf.nbytes for leaf in jax.tree.leaves(state))
    frozen = jax.tree.leaves(objective.variables[FROZEN])

    def on_devices() -> int:
        gc.collect()
        return sum(array.nbytes for array in jax.live_arrays() if not array.is_deleted())

    # Read against what the process holds beside the handed state (other cases' arrays in one worker).
    beside = on_devices() - held
    seen = []

    def live(_) -> int:
        seen.append((on_devices() - beside) / held)
        return 0

    trainer.fit(rows, state=state, steps=3, log_every=100, observe=Observe(1, live))
    assert seen and max(seen) < 1.5, seen
    assert all(leaf.is_deleted() for leaf in jax.tree.leaves(state.variables["params"]))
    assert not any(leaf.is_deleted() for leaf in frozen)


@pytest.mark.mesh(devices=8)
def test_a_staged_run_handed_a_state_on_another_placement_frees_what_it_was_handed():
    """A two-stage run handed a state on one device, which its placement reshards over its stages and fsdp
    shards by slicing (JAX gives nothing over there), takes it over all the same: every handed moving array
    is freed once the run has placed and stacked it (`Staging.supplied`), and the run trains from it (row
    12463's review)."""
    model, optimizer = decoder(), optax.adam(1e-2)
    trained = trainer(model, optimizer, STAGED, 8).fit(stream(), steps=1, log_every=1)
    handed = jax.device_put(trained, jax.devices()[0])
    restarted = trainer(model, optimizer, STAGED, 8).fit(stream(), steps=2, log_every=1, state=handed)
    assert int(restarted.step) == 2
    assert all(leaf.is_deleted() for leaf in jax.tree.leaves(handed.variables["params"]))


@pytest.mark.mesh(devices=8)
def test_a_staged_runs_state_handed_to_a_run_keeping_every_layer_whole_frees_its_banks():
    """A two-stage run's state, its banks stacked by stage, handed to a run over the same stages that keeps
    every layer whole on every stage (`Layout(stage_local=False)`, no runs to stack), is taken over all the
    same: its banks cut onto that run's layers (`received`) and its original banks freed once placed
    (`Staging.supplied`), and the run trains from it (row 13238)."""
    model, optimizer = decoder(), optax.adam(1e-2)
    trained = trainer(model, optimizer, STAGED, 8).fit(stream(), steps=1, log_every=1)
    whole = trainer(model, optimizer, STAGED, 8, stage_local=False)
    restarted = whole.fit(stream(), steps=2, log_every=1, state=trained)
    assert int(restarted.step) == 2
    assert all(leaf.is_deleted() for leaf in jax.tree.leaves(trained.variables["params"]))


@pytest.mark.usefixtures("scanned_stacks")
def test_a_scanned_saves_rows_leave_the_devices_while_its_write_is_pending(tmp_path, monkeypatch):
    """A one-stage scanned run's state after a step, saved as its fit saves it (its runs cut into their
    stored layers' rows on the devices, `StageLocal.saved`), its write held from landing: while it is held,
    none of the arrays the save made remains on the devices once the save has returned; the next step,
    taken while the write is pending and donating the saved state, updates as a run that saved nothing
    does; and, the write landed, the step reads back as the state was (row 12132: Orbax 0.12.7's write held
    every array it was handed until it landed, the rows a device copy of the stacked weights and moments
    beside them, 14.3 GB of a 4B run's GPU at the step after a save)."""
    import asyncio
    import threading

    from orbax.checkpoint._src.serialization import jax_array_handlers as handlers

    run = trainer(decoder(), ADAM, MeshSpec(), 1, checkpoints=Checkpoints(str(tmp_path / "run")))
    run.validate(steps=3)
    placed, _, _ = run.place()
    batch = shard_batch(run.device_mesh, token_rows(VOCAB, BATCH, SEQ + 1))
    step = run.compile(placed, batch)
    state, *_ = step(placed, batch)
    expected, *_ = step(jax.tree.map(jnp.copy, state), batch)
    written = jax.device_get(run.stored(state))
    reached, landing = threading.Event(), threading.Event()
    write = handlers._async_serialize_replica_slices

    async def held(*arguments, **keywords):
        reached.set()
        await asyncio.to_thread(landing.wait)
        return await write(*arguments, **keywords)

    def on_devices() -> dict[int, jax.Array]:
        return {id(array): array for array in jax.live_arrays()
                if array.sharding.memory_kind != "pinned_host"}

    monkeypatch.setattr(handlers, "_async_serialize_replica_slices", held)
    before = set(on_devices())
    try:
        laid = _Laid(held_apart=run._staging.apart, staging=run._staging)
        run.checkpoints.save(1, state, None, _laid=laid)
        assert reached.wait(timeout=120) and not landing.is_set()
        made = sum(array.nbytes for key, array in on_devices().items() if key not in before)
        state, *_ = step(state, batch)
    finally:
        landing.set()
    run.checkpoints.wait()
    assert made == 0, made
    def hosted(leaf) -> np.ndarray:
        # A typed key by its words.
        return np.asarray(jax.random.key_data(leaf) if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key)
                          else leaf)

    for mine, theirs in zip(jax.tree.leaves(state), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(hosted(mine), hosted(theirs))
    read, _ = run.checkpoints.restore(None, 1)
    for name in ("variables", "opt_state"):
        leaves = zip(jax.tree.leaves(read[name]), jax.tree.leaves(getattr(written, name)), strict=True)
        for mine, theirs in leaves:
            np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))

