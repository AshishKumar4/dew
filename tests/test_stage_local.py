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

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Replaying
from flax import linen as nn
from model_support import TINY_DECODER
from reference_error import as_given, assert_as_exact, dew_programs, widened
from token_support import token_rows

from dew.checkpoints import Checkpoints
from dew.data.dataset import Loader
from dew.distributed.batches import shard_batch
from dew.lora import LoRA
from dew.objectives.lm import LMObjective
from dew.optim import Adam, AdamW, Muon, OptimConfig, ParamGroup, scale_by_m3, weight_decay_mask
from dew.registry import models, optimizers
from dew.training import Layout, MeshSpec, Trainer
from dew.training.inspection import Inspection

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
            checkpoints=None, key: int = 0, stage_local: bool = True, inspection: Inspection | None = None
            ) -> Trainer:
    objective = LMObjective(model, SEQ, ema_decay=ema) if variables is None else LMObjective(
        model, SEQ, ema_decay=ema, variables=variables)
    run = Trainer(objective, optimizer, key=jax.random.key(key), mesh=mesh,
                  layout=Layout(min_shard=TINY_SHARD, stage_local=stage_local),
                  inspection=inspection,
                  checkpoints=checkpoints,
                  tracker=None)
    run.device_mesh = mesh.build(jax.devices()[:devices])
    return run


SMOOTH = {"eps": 1e-4}
"""An Adam denominator's epsilon above a gradient's rounding, so each update is a smooth function of
its gradient. At Adam's 1e-8 a gradient within rounding of zero steps by lr one way or the other,
an error of 2 lr that no layout makes or removes, and check 1's ratio would count such gradients in
a draw rather than the layout's rounding."""

ADAM = OptimConfig(optimizer=Adam(), lr=1e-3)
"""Dew's named Adam, which reads a stage-local run's stacked leaf as its stored layers, as optax's Adam given
built does not say it does (`OptimizerSpec.STACKED`, row 3934)."""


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
    """Draw variables once per seed, sharing the optimizer's fixed initial state."""
    def started():
        one = trainer(model, optimizer, MeshSpec(), 1, variables=None if variables is None else variables(0),
                      ema=ema)
        one.validate(steps=STEPS)
        return one.initial_state()
    return drawn_states(started, model.init, jnp.zeros((1, SEQ), jnp.int32), variables=variables)


def drawn_states(started, init, *arguments, variables=None):
    """Reuse each draw across arms. Keep fresh variables and any associated averages in the
    parameter dtypes of the run, even for a draw requested under float64. The run's initial state
    (`started()`, a trainer's) is built at the first draw: a check-1 site's judge, which draws none and
    pools its map tasks' draws (`map_judge.judging`), builds no trainer (row 20093: a judge spent 300 s
    planning the one whose state it never read)."""
    draw = jax.jit(init)
    made: dict = {}
    held: list = []

    def initial(seed):
        if seed not in made:
            with jax.enable_x64(new_val=False):
                if not held:
                    held.append(started())
                start = held[0]
                tree = (nn.unbox(draw(jax.random.key(seed), *arguments))
                        if variables is None else variables(seed))
                tree = jax.tree.map(lambda old, leaf: jnp.asarray(leaf, old.dtype), start.variables, tree)
                ema = None if start.ema is None else {name: jax.tree.map(jnp.copy, tree[name])
                                                      for name in start.ema}
                made[seed] = dataclasses.replace(start, variables=tree, ema=ema)
        return made[seed]
    return initial

def wide(state):
    """`state` as a float64 truth's inputs (`widened`), its PRNG keys copies of its own, which a step
    donates."""
    return jax.tree.map(lambda leaf: jnp.copy(leaf) if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key)
                        else widened(leaf), state)


def stepped(model, optimizer, mesh: MeshSpec, devices: int, initial, *, variables=None, exact: bool = False,
            stage_local: bool = True, ema: float | None = 0.9, per_step: bool = False):
    """Compile one step for every draw. Return the checkpoint tree, or the trainable factors,
    step losses and Adam moments for a packed base whose codes are fixed."""
    built = []

    @(as_given if exact or per_step else dew_programs)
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
                loss, moment = jax.device_get((loss, steps.stored(state).opt_state))
                losses.append(loss)
                moments.append(moment)
        saved = steps.stored(state)
        if per_step:
            return {"params": jax.device_get(saved.variables["params"]), "losses": losses, "moments": moments}
        return jax.device_get({name: getattr(saved, name) for name in ("variables", "opt_state", "ema")})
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
    assert_trains_as_unstaged(model, optimizer, label, variables, mesh=mesh, devices=devices, split=True)


def assert_trains_as_unstaged(model, optimizer, label: str, variables=None, *, mesh: MeshSpec | None = None,
                              devices: int = 1, split=False, per_step=False):
    """`STEPS` steps over `mesh` with each run stage-local and with none (`Layout.stage_local`) leave the
    variables, optimizer state and EMA a checkpoint of each holds on par, against one device's float64
    (check 1), each seed's state its own (`initials`, `variables(seed)` where given)."""
    variables = None if variables is None else functools.cache(variables)
    given, mesh = None if variables is None else variables(0), MeshSpec() if mesh is None else mesh
    if split:
        assert saving(functools.partial(trainer, model, optimizer, mesh, devices, variables=given)) > 0
    ema = None if per_step else 0.9
    initial = initials(model, optimizer, variables, ema=ema)
    arm = functools.partial(stepped, model, optimizer, initial=initial, variables=given,
                            ema=ema, per_step=per_step)
    local, whole = (arm(mesh, devices, stage_local=held) for held in (True, False))
    truth = arm(MeshSpec(), 1, exact=True, stage_local=not per_step)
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
def test_a_staged_runs_state_saved_outside_its_trainer_holds_its_layers_and_resumes(tmp_path):
    """A two-stage run's state as its fit returns it, its runs stacked by stage, saved by `Checkpoints.save`
    outside its trainer (row 20766: a direct save wrote the stacked `stages` form, which no reader by layer
    name reads): its checkpoint holds the state's stored form, every layer `layers_N`, and a run over the same
    stages resumes from it holding the state it saved."""
    from flax.traverse_util import flatten_dict

    # Optax's Adam given built, which a placement outside a fit builds without the run's length.
    model, optimizer = decoder(), optax.adam(1e-2)
    run = trainer(model, optimizer, STAGED, 8)
    trained = run.fit(stream(), steps=1, log_every=1)
    whole = jax.device_get(run.stored(trained))
    checkpoints = Checkpoints(str(tmp_path / "direct"))
    checkpoints.save(1, trained)
    checkpoints.wait()
    read, _ = checkpoints.restore(None, 1)
    for name in ("variables", "ema"):
        stored, held = flatten_dict(read[name]), flatten_dict(getattr(whole, name))
        assert stored.keys() == held.keys()
        for path, leaf in held.items():
            np.testing.assert_array_equal(np.asarray(stored[path]), np.asarray(leaf))
    moments = zip(jax.tree.leaves(read["opt_state"]), jax.tree.leaves(whole.opt_state), strict=True)
    for mine, theirs in moments:
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))
    resumed = trainer(model, optimizer, STAGED, 8, checkpoints=checkpoints)
    placed, _, _ = resumed.place()
    assert int(placed.step) == 1
    again = jax.device_get(resumed.stored(placed))
    for mine, theirs in zip(jax.tree.leaves((again.variables, again.opt_state, again.ema)),
                            jax.tree.leaves((whole.variables, whole.opt_state, whole.ema)), strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))
    # The rows a restore reads are its own: each given up as its stage's are stacked, whatever the program
    # makes of its buffer, so no stage holds its layers twice (row 21013).
    rows = resumed._staging.saved(placed).variables
    layers = [leaf for name, layer in rows["params"].items() if name.startswith("layers_")
              for leaf in jax.tree.leaves(layer)]
    stacked = resumed._staging.restored(rows)
    assert layers and all(leaf.is_deleted() for leaf in layers)
    jax.tree.map(np.testing.assert_array_equal, stacked, placed.variables)


def _placed(run: Trainer):
    """`run`'s state placed as a one-step fit would hold it (`Trainer.place`)."""
    run.validate(steps=1)
    return run.place()


def residual_looped(core_read: bool, steps: int, **fields):
    """A decoder whose four layers loop `steps` times under residual reads, its sub-blocks of two alike."""
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads

    rule = ResidualReads(block_size=2, read_at=TimeReads(knots=2, anchor_shift=True), previous_weight=0.0,
                         adapter_rank=4, memory_lanes=1, identity_keys=True, core_read=core_read)
    return decoder(loop=Loop(steps=steps, layers=(0, 4), step_norm=False, remat=steps > 1,
                             backprop_steps=steps, gathered=False, rule=rule, sampler="exp"), **fields)


@pytest.mark.usefixtures("scanned_stacks")
def test_a_one_stage_residual_read_loop_holds_its_layers_as_every_pass_of_it_reads_them():
    """A one-stage stage-local residual-read loop whose passes read its sub-blocks apart lays its store out
    as they read it, decided by what holds alike where the store is laid out and in each pass
    (`spanned.groups_sub_blocks`): under dropout its passes draw each layer's masks apart, so its store
    holds each layer apart too and no step cuts and restacks a run, where it held the block stacked at its
    period and every step cut it apart and stacked it back (`decoder_stages._held_apart`); its step holds no
    more than the run keeping its layers apart. A watch of its reads, its passes' alone, leaves the store
    stacked at its period, which a watched step reads apart, and the run trains."""
    dropped = residual_looped(core_read=False, steps=2, dropout_rate=0.1)
    variables = nn.unbox(dropped.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32)))
    temporaries = {}
    for local in (True, False):
        run = trainer(dropped, ADAM, MeshSpec(), 1, variables=variables, ema=None, stage_local=local)
        run.fit(stream(), steps=1, log_every=1)
        temporaries[local] = run.executable.memory_analysis().temp_size_in_bytes
    held, _, _ = _placed(trainer(dropped, ADAM, MeshSpec(), 1, variables=variables, ema=None))
    assert "stages" not in held.variables["params"]
    assert temporaries[True] <= temporaries[False], temporaries

    watched = residual_looped(core_read=False, steps=2)
    variables = nn.unbox(watched.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32)))
    watching = functools.partial(trainer, watched, ADAM, MeshSpec(), 1, variables=variables, ema=None,
                                 inspection=Inspection(modules=("DepthAttention",), every=1))
    held, _, _ = _placed(watching())
    assert set(held.variables["params"]["stages"]["layers_0_3"]) == {"layers_0", "layers_1"}
    state = watching().fit(stream(), steps=2, log_every=1)
    assert int(state.step) == 2
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(state.variables["params"]))
