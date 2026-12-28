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
from reference_error import as_given, assert_as_exact, dew_path, dew_programs, widened
from token_support import token_rows

from dew.batch import FROZEN, merge
from dew.checkpoints import Checkpoints
from dew.data import Memory
from dew.data.dataset import Loader
from dew.data.pipeline import Pipeline
from dew.distributed.batches import shard_batch
from dew.lora import Adapter, LoRA
from dew.nn.backbones.layer_names import stacked_rows
from dew.objectives.lm import LMObjective
from dew.optim import (
    Adam,
    AdamW,
    Cosine,
    Muon,
    MuonClip,
    Optax,
    OptimConfig,
    OptimizerSpec,
    ParamGroup,
    scale_by_m3,
    weight_decay_mask,
)
from dew.registry import models, optimizers
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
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
                  advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD, stage_local=stage_local),
                                           inspection=inspection),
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


def on_host(tree):
    """`tree`'s arrays on the host, a PRNG key as its key data."""
    return jax.device_get(jax.tree.map(lambda leaf: jax.random.key_data(leaf) if jax.dtypes.issubdtype(
        leaf.dtype, jax.dtypes.prng_key) else leaf, tree))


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

            def bounded(row):
                # A reverse loop's carry alternates. Its odd final iteration returns the mapped row.
                start = (row, jnp.tanh(row))
                return jax.lax.scan(lambda pair, _: (pair[::-1], None), start, None,
                                    length=513, reverse=True)[0][0]

            return jax.lax.map(bounded, gradient, batch_size=batch_size)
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
         # A layer-wise build wrapped by a transformation of optax's own, which states none of it, so its
         # update is read, not trusted (`dew.optim.layerwise`): MuonClip's, whose QK-Clip reads the forward's
         # maxima, which no reading of its update takes as its layers'.
         "muonclip-built-wrapped": lambda: optax.chain(OptimConfig(optimizer=MuonClip(), lr=1e-3).build(8),
                                                       optax.scale(1.0)),
         # A layer-wise spec's build split into groups by the layers' own paths, which label a stack's
         # layers apart: its update one rule a group, plain SGD's, which holds no state (train 1504's F1:
         # trusted, it crashed at its first commit).
         "sgd-split-groups-built": lambda: split_sgd().build(8),
         # The same config handed unbuilt, which the trainer builds (train 1519's P-F5: trusted).
         "sgd-split-groups-config": split_sgd,
         # The two masks also split Adam's moment trees by layer.
         "adam-split-groups-config": lambda: dataclasses.replace(split_sgd(), optimizer=AdamW()),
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
    layered = on_host(received.variables["params"])
    for name, leaves in on_host(run.stored(moved).variables["params"]).items():
        np.testing.assert_array_equal(np.asarray(jax.tree.leaves(leaves)[0]),
                                      np.asarray(jax.tree.leaves(layered[name])[0]))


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
                    dew_path(gradient(adapter.model, factors, frozen, staged=False)), draw,
                    "a frozen base read where it lies", seeds=ROWS_SEEDS,
                    truth_fn=gradient(wide, widened(factors), widened(frozen), staged=False))
    assert rows_temporaries < stacked_temporaries, (rows_temporaries, stacked_temporaries)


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


@pytest.mark.usefixtures("scanned_stacks")
def test_a_fresh_runs_start_traces_its_objectives_draw_once():
    """A fresh run's start (`Trainer.place`) traces its objective's draw once: its stage-local layout reads
    the shapes and axes that draw records (`Objective.drawn_shapes`), where the layout drew the objective
    apart first (row 20727: 8.4 of a 12-layer decoder's 31 s start)."""
    draws = []

    class Counted(LMObjective):
        def fresh_variables(self, key, held=None):
            draws.append(key)
            return super().fresh_variables(key, held)

    run = Trainer(Counted(decoder(), SEQ), optax.adam(1e-3), key=jax.random.key(0), mesh=MeshSpec(),
                  advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD)), tracker=None)
    run.device_mesh = MeshSpec().build(jax.devices()[:1])
    run.place()
    assert len(draws) == 1


@pytest.mark.usefixtures("scanned_stacks")
def test_a_scanned_saves_rows_leave_the_devices_while_its_write_is_pending(tmp_path, monkeypatch):
    """A one-stage scanned run's state after a step, saved as its fit saves it (its runs cut into their
    stored layers' rows on the devices, `HeldForm.saved`), its write held from landing: while it is held,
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
        # Saved outside its fit, as its fit saves it: the state says its own form (`TrainState.form`).
        run.checkpoints.save(1, state, None)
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


def scaled_by_progress() -> optax.GradientTransformationExtraArgs:
    """Each update scaled by the run's progress where a commit hands it one (a run bounded in examples),
    as it is otherwise: an entrywise transformation of an extra argument."""
    def update(updates, state, params=None, *, progress=None, **extra):
        return (updates if progress is None else jax.tree.map(lambda leaf: leaf * progress, updates)), state

    return optax.GradientTransformationExtraArgs(lambda params: optax.EmptyState(), update)

STAGE_LOCAL = {"adam": lambda: optax.adam(1e-3), "sgd-momentum": lambda: optax.sgd(1e-3, momentum=0.9),
               "adamw-scheduled": lambda: optax.adamw(optax.cosine_decay_schedule(1e-3, 8), weight_decay=0.1),
               "progress-scaled": lambda: optax.chain(scaled_by_progress(), optax.sgd(1e-3)),
               "clipped-adamw": lambda: optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3)),
               "mapped-by-row": mapped_by_row,
               "mapped-two-rows-a-step": functools.partial(mapped_by_row, batch_size=2),
               # A config's Muon built before the trainer is handed it, read as its config is (row
               # 14192: kept whole, its scan stacking its runs within each step).
               "muon-built": lambda: OptimConfig(optimizer=Muon(), lr=1e-3).build(8),
               # The same build wrapped by optax's own transformation, which states none of it: read, its
               # Newton-Schulz joining and cutting one replica's stacks along their rows (row 15433).
               "muon-built-wrapped": lambda: optax.chain(OptimConfig(optimizer=Muon(), lr=1e-3).build(8),
                                                         optax.scale(1.0))}

"""Transformations whose update reads each stored layer of a stacked leaf by the same expression of that
layer's entries as over the stored layers (`whole_reading`): each run stays stage-local."""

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
    # QK-Clip on a decoder whose queries and keys no norm divides, which it refuses otherwise.
    model, local = decoder(**({"qk_norm": False} if name.startswith("muonclip") else {})), name in STAGE_LOCAL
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
def test_a_run_on_the_examples_clock_reads_its_optimizer_as_its_commit_steps_it():
    """Over two stages, a run bounded in examples whose windows a pack fills as its streamed documents arrive,
    so no plan counts its steps ahead, whose optimizer's rate is a cosine over the run's progress (`Cosine`,
    no decay horizon of its own) and whose rule reads its leaves row by row (AdamW named by its import path),
    trains to its bound, its layers stacked on each stage: its update read as its commit steps it, handed the
    run's progress, never as a run handed none, which no update on the run's progress takes (row 15381: such a
    run died before its first step)."""
    lengths = np.random.default_rng(15381).integers(4, SEQ, size=6 * BATCH)
    documents = [{"text": np.arange(length, dtype=np.int32) % VOCAB} for length in lengths]
    optimizer = OptimConfig(optimizer=Optax("optax:adamw"), lr=1e-3, schedule=Cosine(warmup_steps=0))
    run = trainer(decoder(), optimizer, STAGED, 8, ema=None)
    packed = Pipeline(Memory(documents)).read("streamed").pack(SEQ + 1).batch(BATCH)
    state = run.fit(packed, examples=4 * BATCH, log_every=1)
    assert int(state.step) > 0 and "layers_whole_for" not in run.plan


def scaled_whole_by_progress() -> optax.GradientTransformationExtraArgs:
    """Each update scaled by its leaf's largest entry where a commit hands it the run's progress (a run
    bounded in examples), a read across a stacked leaf's layers, and the update as it is where none is."""
    def update(updates, state, params=None, *, progress=None, **extra):
        if progress is None:
            return updates, state
        return jax.tree.map(lambda leaf: leaf / (1 + jnp.max(jnp.abs(leaf))), updates), state

    return optax.GradientTransformationExtraArgs(lambda params: optax.EmptyState(), update)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=8)
def test_a_trainers_second_fit_on_the_examples_clock_reads_its_update_as_that_clock_steps_it():
    """A trainer that fit in steps, its update handed no progress reading each layer alone and so stacked on
    each stage, fits again bounded in examples on a stream no plan counts ahead: that commit hands the run's
    progress, under which the update reads each leaf whole, so every layer is kept whole, as its plan names
    (the review of row 15381: the first fit's reading, cached, stacked the second's)."""
    given = optax.chain(scaled_whole_by_progress(), optax.sgd(1e-3))
    run = trainer(decoder(), given, STAGED, 8, ema=None)
    assert int(run.fit(stream(), steps=1, log_every=1).step) == 1
    assert "layers_whole_for" not in run.plan
    lengths = np.random.default_rng(15381).integers(4, SEQ, size=6 * BATCH)
    documents = [{"text": np.arange(length, dtype=np.int32) % VOCAB} for length in lengths]
    run.fit(Pipeline(Memory(documents)).read("streamed").pack(SEQ + 1).batch(BATCH), examples=4 * BATCH,
            log_every=1)
    assert run.plan["layers_whole_for"]


def _placed(run: Trainer):
    """`run`'s state placed as a one-step fit would hold it (`Trainer.place`)."""
    run.validate(steps=1)
    return run.place()


@pytest.mark.usefixtures("scanned_stacks")
def test_a_one_stage_start_takes_its_held_runs_over_stacked_where_the_state_keeps_them():
    """A one-stage stage-local run handed its weights on the host stacks each run its state keeps stacked
    once, where the state places it, a device shard at a time (`execution.staged_held`), and its start takes
    those banks over: the state holds the weights handed, its average its own copy, and the start's program
    aliases every parameter it is handed and holds no copy of the run, where each layer placed whole on
    every device beside the stack the start made of them fragmented a forty-layer start out of memory (row
    20730). A run's host rows, arrays or a checkpoint's leaves read as they are read, stack as `np.stack`
    stacks them, shard by shard; rows of two stacked leaves cut in one trace and stacked together are no one
    leaf restacked."""
    from flax.traverse_util import flatten_dict

    from dew.interop.streaming import SourceLeaf
    from dew.nn.kernels.options import shapes_of
    from dew.training.distributed import start_compiled
    from dew.training.execution import host_bank

    model = decoder()
    held = jax.tree.map(np.asarray, nn.unbox(model.init(jax.random.key(7), jnp.zeros((1, SEQ), jnp.int32))))
    run = trainer(model, ADAM, MeshSpec(), 1, variables=held, ema=0.99)
    state, _, _ = _placed(run)
    handed = flatten_dict(held["params"])
    for path, leaf in flatten_dict(run.stored(state).variables["params"]).items():
        np.testing.assert_array_equal(np.asarray(leaf), handed[path])

    def buffers(tree) -> set[int]:
        return {leaf.unsafe_buffer_pointer() for leaf in jax.tree.leaves(tree)}

    assert not buffers(state.ema) & buffers(state.variables["params"])

    start = run._started(resume="never")
    compiled = start_compiled(start.placing, start.initializer, shapes_of(start.key), start.abstract,
                              start.shardings, run.device_mesh)
    memory = compiled.memory_analysis()
    size = sum(np.asarray(leaf).nbytes for leaf in handed.values())
    assert memory.alias_size_in_bytes >= size, (memory.alias_size_in_bytes, size)
    assert memory.temp_size_in_bytes < size // 10, (memory.temp_size_in_bytes, size)

    rows = [np.arange(12, dtype=np.float32).reshape(3, 4) + 100 * index for index in range(4)]
    split = jax.sharding.NamedSharding(MeshSpec(fsdp=2).build(jax.devices()[:2]),
                                       jax.sharding.PartitionSpec(None, None, None, "fsdp"))
    bank = host_bank([*rows[:3], SourceLeaf((rows[3],), np.dtype(np.float32))], split, None, (1, 4))
    np.testing.assert_array_equal(np.asarray(bank), np.stack(rows).reshape(1, 4, 3, 4))

    from dew.nn.backbones.layer_names import array_rows, over_rows, restacking

    def interleaved(first, second):
        with restacking():
            return stacked_rows([array_rows((), first, (1, 2))[0], array_rows((), second, (1, 2))[1]], (1, 2))

    first = jnp.arange(12, dtype=jnp.float32).reshape(1, 2, 6)
    mixed = jax.jit(interleaved)(first, first + 100.0)
    np.testing.assert_array_equal(np.asarray(mixed), np.stack([first[0, 0], first[0, 1] + 100.0])[None])

    # Rows each cast and then copied, and stacked again, are the leaf cast and copied whole, of no row of it.
    def widened(leaf):
        with restacking():
            rows = [over_rows(jnp.copy, over_rows(jax.lax.convert_element_type, row, np.dtype(np.float32)))
                    for row in array_rows((), leaf, (1, 2))]
            return stacked_rows(rows, (1, 2))

    narrow = first.astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(jax.jit(widened)(narrow)), np.asarray(first))
    traced = jax.make_jaxpr(widened)(narrow).jaxpr
    made, held, steps = {equation.outvars[0]: equation for equation in traced.eqns}, traced.outvars[0], []
    while held in made:
        steps.append(made[held].primitive.name)
        held = made[held].invars[0]
    assert steps == ["copy", "convert_element_type"] and held is traced.invars[0], steps


def residual_looped(core_read: bool, steps: int, **fields):
    """A decoder whose four layers loop `steps` times under residual reads, its sub-blocks of two alike."""
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads

    rule = ResidualReads(block_size=2, read_at=TimeReads(knots=2, anchor_shift=True), previous_weight=0.0,
                         adapter_rank=4, memory_lanes=1, identity_keys=True, core_read=core_read)
    return decoder(loop=Loop(steps=steps, layers=(0, 4), step_norm=False, remat=steps > 1,
                             backprop_steps=steps, gathered=False, rule=rule, sampler="exp"), **fields)


@pytest.mark.usefixtures("scanned_stacks")
def test_a_one_stage_residual_read_loop_holds_its_alike_sub_blocks_stacked_and_reads_them_in_place():
    """A one-stage stage-local run of a residual-read loop whose sub-blocks repeat (`block_size=2` over a
    four-layer block) holds the block as one run of their period, which its passes read in place, where each
    pass stacked every layer of the block again each step: its step holds fewer temporaries than the run
    keeping its layers apart, it validates over the runs a validation pass cuts (`decoder_stages._unread`),
    and it trains on par with that run (check 1). A decode over the state so stored, whose residual reads run
    a layer at a time, reads every layer of the run as the layers handed it."""
    model = residual_looped(core_read=True, steps=2)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32)))
    validation = {"val": token_rows(VOCAB, BATCH, SEQ + 1, seed=99)}
    temporaries = {}
    for local in (True, False):
        run = trainer(model, ADAM, MeshSpec(), 1, variables=variables, ema=None, stage_local=local)
        run.fit(stream(), validation=validation, steps=2, eval_every=2, log_every=1)
        temporaries[local] = run.executable.memory_analysis().temp_size_in_bytes
    assert temporaries[True] < temporaries[False], temporaries
    held, _, _ = _placed(trainer(model, ADAM, MeshSpec(), 1, variables=variables, ema=None))
    assert set(held.variables["params"]["stages"]["layers_0_3"]) == {"layers_0", "layers_1"}
    assert_trains_as_unstaged(model, ADAM, "a residual-read block stacked at its period")

    decoding = residual_looped(core_read=False, steps=1)
    variables = nn.unbox(decoding.init(jax.random.key(1), jnp.zeros((1, SEQ), jnp.int32)))
    state, _, _ = _placed(trainer(decoding, ADAM, MeshSpec(), 1, variables=variables, ema=None))
    assert "stages" in state.variables["params"]
    tokens = jnp.arange(1, 3, dtype=jnp.int32).reshape(1, 2)
    (read, _), (want, _) = (decoding.apply(tree, tokens, train=False, decode=True, mutable=["cache"])
                            for tree in (state.variables, variables))
    np.testing.assert_array_equal(np.asarray(read), np.asarray(want))


@pytest.mark.usefixtures("scanned_stacks")
def test_a_state_a_period_stacked_run_hands_a_dropout_fit_trains_as_its_stored_form_does():
    """A one-stage state of a residual-read loop held stacked at its period (`Trainer.place`'s), handed to a
    fit of the same model under dropout, whose store holds each layer apart, is read back by the form it
    was held in (`StageLocal.received`, `HeldForm.unstacked`): its first update is the one the same fit
    takes from the state stored explicitly (`Trainer.stored`) (row 20833: the fit read it by its own sites,
    found no run to undo the donor's `layers_0_3` by, and laid its own form over the donor's bank)."""
    plain = residual_looped(core_read=False, steps=2)
    dropped = residual_looped(core_read=False, steps=2, dropout_rate=0.1)
    variables = nn.unbox(plain.init(jax.random.key(0), jnp.zeros((1, SEQ), jnp.int32)))
    donor = trainer(plain, ADAM, MeshSpec(), 1, variables=variables, ema=None)
    held, _, _ = _placed(donor)
    assert set(held.variables["params"]["stages"]["layers_0_3"]) == {"layers_0", "layers_1"}
    # A fit donates the state it is handed, so the stored one is read off a copy of its own.
    stored = donor.stored(jax.tree.map(
        lambda leaf: jnp.array(leaf, copy=True) if isinstance(leaf, jax.Array) else leaf, held))
    handed, normalized = (trainer(dropped, ADAM, MeshSpec(), 1, variables=variables, ema=None).fit(
        stream(), steps=1, log_every=1, state=state) for state in (held, stored))
    assert int(handed.step) == int(normalized.step) == 1
    assert "stages" not in handed.variables["params"]
    jax.tree.map(np.testing.assert_array_equal, *map(jax.device_get, (handed.variables["params"],
                                                                       normalized.variables["params"])))


@pytest.mark.usefixtures("scanned_stacks")
def test_a_one_stage_residual_read_loop_holds_its_layers_as_every_pass_of_it_reads_them():
    """A one-stage stage-local residual-read loop whose passes read its sub-blocks apart lays its store out
    as they read it, decided by what holds alike where the store is laid out and in each pass
    (`looping.groups_sub_blocks`): under dropout its passes draw each layer's masks apart, so its store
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
