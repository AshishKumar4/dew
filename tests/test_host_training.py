"""Host-owned full-tree transactions: coupling, replay, restart and placement.

Streamed-bank ownership and placement are Dew execution policies; Optax oracles the updates.
"""
import contextlib
import dataclasses
import functools
import gc
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from flax.core import freeze as frozen_dict
from model_support import attending
from placement_parity import assert_same_leaf, layouts_agree, widened_start, x64
from steady_state import steady_state

from dew.batch import FROZEN, freeze, thaw
from dew.checkpoints import Checkpoints
from dew.data import Loading, Memory
from dew.inference.banks import spread
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.layer_names import StoredRow, group_layers
from dew.nn.inputs import ModelInputs
from dew.objectives.base import Aux, EMASpec, Objective
from dew.objectives.distillation import DistillationObjective
from dew.objectives.lm import LMObjective
from dew.training import Layout, Trainer, TrainerAdvanced

HOST = Layout(host=("variables",), min_shard=1, tolerance=1.)
DEVICE = Layout(min_shard=1, tolerance=1.)


def equal(left, right):
    """`left` and `right` alike leaf for leaf, a typed PRNG key by its key data."""
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(left), jax.tree.leaves(right), strict=True):
        if jnp.issubdtype(a.dtype, jax.dtypes.prng_key):
            a, b = jax.random.key_data(a), jax.random.key_data(b)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=jax.tree_util.keystr(path))


def compiled_for(make, compile=None):
    """A trainer `make(layout)` builds for each layout and precision, and its step compiled once over the
    first call's `data` (by `compile(layout, trainer, start, data)` where given: a trial's, a context's),
    each call placing the trainer's start afresh, a float64 truth's the float32 run's own widened
    (`widened_start`); the trainer beside them."""
    held = {}

    def placed(layout, data):
        key = (layout, x64())
        if key not in held:
            trainer = make(layout)
            start = widened_start(trainer)
            held[key] = trainer, (trainer.compile(start, data) if compile is None
                                  else compile(layout, trainer, start, data))
        trainer, step = held[key]
        return widened_start(trainer), step, trainer
    return placed


def assert_banked_as_resident(objective, draw, label: str, optimizer: optax.GradientTransformation) -> None:
    """One update by `optimizer` of `objective()` with its variables the CPU's, its frozen leaves banked
    (`HOST`), on par from float64 with the resident stack's (`DEVICE`) over `draw`'s batches (check 1,
    `layouts_agree`): banked execution runs another compiled module than the resident stack's, which XLA
    holds to no common bits. Each state on its stored layers, the host's banks spread back over them
    (`unbanked`). Each run's trainer starts from an objective of its own, as a placement streams the held tree
    into place and the step donates it; each layout's step, compiled by its first trainer a precision, steps
    every later trainer's start (a compile a draw traced the step anew, 13 s of the nested bank's draws)."""
    steps = {}

    def run(layout, batch):
        trainer = Trainer(objective(), optimizer, key=jax.random.key(5),
                          advanced=TrainerAdvanced(layout=layout))
        state = widened_start(trainer)
        if (key := (layout, x64())) not in steps:
            steps[key] = trainer.compile(state, batch)
        state, *_ = steps[key](state, batch)
        stored = trainer.stored(state)
        return dataclasses.replace(stored, variables={**stored.variables,
                                                      FROZEN: unbanked(stored.variables[FROZEN])})
    layouts_agree(run, draw, label, HOST, DEVICE)


def unbanked(tree):
    """A frozen collection with every run's bank spread back over its layers, as host arrays."""
    return spread(tree, lambda leaf, count: list(np.asarray(leaf)))


class Coupled(Objective):
    ema = EMASpec(optax.constant_schedule(.5))

    def fresh_variables(self, key, held):
        return {"params": {"first": jnp.array([1., 2.]), "second": jnp.array([3., 4., 5.])}}

    def loss(self, variables, batch, step):
        p = variables["params"]
        loss = jnp.sum(p["first"] * batch["small"]) + jnp.sum(p["second"] * batch["large"])
        return loss, Aux({})


def centered():
    def update(updates, state, params=None):
        leaves = jax.tree.leaves(updates)
        mean = sum(jnp.sum(x) for x in leaves) / sum(x.size for x in leaves)
        return jax.tree.map(lambda x: -.01 * (x - mean), updates), state
    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


@pytest.mark.parametrize("optimizer", [
    optax.chain(optax.clip_by_global_norm(.25), optax.adam(optax.linear_schedule(.02, .01, 3))),
    centered(),
    optax.partition({"a": optax.adam(.01), "b": optax.adamw(.02)},
                    {"first": "a", "second": "b"}),
], ids=["global-clip-scheduled-adam", "cross-leaf-mean", "masked-partition-state"])
def test_complete_optimizer_tree_crosses_the_execution_boundary(optimizer):
    crossed(optimizer, "three updates across the execution boundary")


def crossed(optimizer, label: str, devices=None):
    """Three updates by `optimizer` of a run keeping its variables on the host on par from float64 with a
    device run's (check 1, `layouts_agree`), each on `devices` where given, else on the process's."""
    from dew.training import MeshSpec

    mesh = {} if devices is None else {"mesh": MeshSpec().build(devices)}
    placed = compiled_for(lambda layout: Trainer(Coupled(), optimizer, key=jax.random.key(4),
                                                 advanced=TrainerAdvanced(layout=layout),
                                                 **mesh))

    def run(layout, small, large):
        data = {"small": jnp.asarray(small), "large": jnp.asarray(large)}
        state, step, _ = placed(layout, data)
        for _ in range(3):
            state, *_ = step(state, data)
        return state

    layouts_agree(run, gradients, label, HOST, DEVICE)


def gradients(seed):
    """`Coupled`'s inputs: a small and a large gradient, the large past a global clip's bound."""
    rng = np.random.default_rng([127, seed])
    return np.float32(rng.uniform(.1, 1.)), np.float32(rng.uniform(10., 80.))


@pytest.mark.mesh
@pytest.mark.distributed
def test_companion_pool_uses_one_global_optimizer_reduction(tmp_path):
    from test_multiprocess import run_pool, run_worker
    single = run_worker("host_training", tmp_path / "single.json")
    pool = run_pool("host_training", tmp_path / "pool", 2)
    for result in [single, *pool]:
        assert set(result["compute_devices"]).isdisjoint(result["transaction_devices"])
        assert result["resident"] == result["host"]
        assert result["host"] == single["host"]


# --------------------------------------------------------------------------
# Declared decoder banks: nested owners, shared owners and partial freezing
# --------------------------------------------------------------------------

def updated(objective, batch, layout, *, optimizer=None, checkpoints=None, steps=1):
    """`steps` compiled updates of one objective under one placement, the state on its stored layers
    (`Trainer.stored`: a device layout's one-stage scan holds its runs stacked)."""
    trainer = Trainer(objective, optax.adam(.01) if optimizer is None else optimizer,
                      key=jax.random.key(5), advanced=TrainerAdvanced(layout=layout), checkpoints=checkpoints)
    state, _, _ = trainer.place()
    step = trainer.compile(state, batch)
    for _ in range(steps):
        state, *_ = step(state, batch)
    return trainer.stored(state)


def tokens(width=9):
    return {"text": jnp.tile(jnp.arange(1, width + 1, dtype=jnp.int32)[None], (jax.device_count(), 1))}


def token_batches(seed):
    """Check 1's draw of a `decoder()` batch: a row a device of nine ids below its vocabulary of 16."""
    rows = np.random.default_rng([0xBA4C, seed]).integers(1, 16, (jax.device_count(), 9))
    return ({"text": rows.astype(np.int32)},)


def decoder(**overrides):
    fields = {"vocab_size": 16, "emb_features": 8, "num_layers": 2, "num_heads": 2,
                  "mlp_features": 16, "max_seq_len": 8}
    return CausalTransformer(**{**fields, **overrides})


def frozen_leaves(state):
    return {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf
            in jax.tree_util.tree_leaves_with_path(state.variables[FROZEN])}


def _moments(opt_state) -> optax.ScaleByAdamState:
    """Adam's moments out of the optimizer state, narrowed for the checker."""
    held, _ = jax.tree_util.tree_flatten(
        opt_state, is_leaf=lambda node: isinstance(node, optax.ScaleByAdamState))
    for node in held:
        if isinstance(node, optax.ScaleByAdamState):
            return node
    raise AssertionError("the optimizer state carries no Adam moments")


@pytest.mark.usefixtures("scanned_stacks")
def test_a_warm_host_run_traces_nothing():
    """Once a CPU-owned run has stepped through an accumulation window, the
    next windows run the programs it compiled: an eager vjp handed the
    pullback a new static function every realization, which traced again."""
    objective = LMObjective(decoder(), 8, head_chunks=1)
    trainer = Trainer(objective, optax.adam(.01), key=jax.random.key(5),
                      advanced=TrainerAdvanced(layout=HOST),
                      accumulation=2)
    state, _, _ = trainer.place()
    batch = tokens()
    step = trainer.compile(state, batch)
    for _ in range(2):
        state, *_ = step(state, batch)
    with steady_state(allow=("host_to_device", "device_to_host")):
        for _ in range(4):
            state, *_ = step(state, batch)
    assert int(state.updates) == 3


def test_a_host_optimizer_expands_each_moment_before_its_steady_steps():
    """A rolling gradient history takes one step per slot to broadcast its scalar initial moments."""
    from dew.training.compiler import _settle

    def init(params):
        return tuple(jnp.bfloat16(0) for _ in range(5))

    def update(updates, state, params=None):
        return updates, (updates["first"], *state[:-1])

    trainer = Trainer(Coupled(), optax.GradientTransformation(init, update), key=0,
                      advanced=TrainerAdvanced(layout=HOST))
    state, _, _ = trainer.place()
    data = dict(zip(("small", "large"), gradients(1), strict=True))
    step = trainer.compile(state, data)
    with steady_state(allow=("host_to_device", "device_to_host")):
        for _ in range(5):
            state, *_ = step(state, data)
    np.testing.assert_array_equal(np.stack(state.opt_state), np.full((5, 2), data["small"]))

    # A permutation of two distinct signatures has no steady step to lower.
    pair = tuple(jax.ShapeDtypeStruct((), dtype) for dtype in (jnp.float32, jnp.bfloat16))
    with pytest.raises(ValueError):
        _settle(pair, lambda held: jax.eval_shape(lambda values: values[::-1], held))


def _frozen_base_run() -> Trainer:
    """A CPU-owned run (`Layout(host=("variables",))`) of a four-layer decoder whose every layer's gate kernel
    is frozen, so its frozen collection holds a run of them its placement banks (`execution.resident`)."""
    model = decoder(num_layers=4)
    start = freeze(nn.unbox(LMObjective(model, 8).init(jax.random.key(0))),
                   lambda path: path[-2:] != ("gate_proj", "kernel"))
    objective = LMObjective(model, 8, head_chunks=1, variables=jax.tree.map(np.asarray, start))
    return Trainer(objective, optax.adam(.01), key=jax.random.key(5), advanced=TrainerAdvanced(layout=HOST))


def test_a_host_run_banks_its_frozen_run_scanned_where_nothing_names_a_layer_scan():
    """A CPU-owned run whose layers' frozen leaves are a run of like rows banks them as one, which its step
    scans a row an iteration, where nothing names a layer scan (`decoder_stages.banks_scanned`, a stack
    bound to its banks following them), and steps."""
    trainer = _frozen_base_run()
    state, _, _ = trainer.place()
    assert "layers_0_3" in state.variables[FROZEN], sorted(state.variables[FROZEN])
    state, *_ = trainer.compile(state, tokens())(state, tokens())
    assert int(state.updates) == 1


def test_a_host_run_refuses_a_plain_loop_a_caller_names():
    """A CPU-owned run under a caller naming the plain loop (a check's reference arm), whose layer fetches
    the compiler hoists together so its frozen bank lands on the device whole, is refused
    (`execution.unscanned`; the scanned default's head review: dropping the refusal streamed it so)."""
    from dew.nn.kernels import generation

    with generation.chosen(layer_scan="plain"), pytest.raises(ValueError):
        _frozen_base_run().place()


@pytest.mark.usefixtures("scanned_stacks")
def test_streamed_banks_train_a_mixed_frozen_root_decoder_like_the_resident_stack(tmp_path):
    """Per-layer and per-leaf freezing through one banked decoder.

    Every layer's parameters ride in one bank whatever their ownership, and
    only the canonical moving leaves come back as gradients: the optimizer
    holds those and nothing else, the frozen collection is untouched, and the
    stored names stay `layers_N`.
    """
    def trainable(path):
        return "layers_1" not in path and path[-2:] != ("gate_proj", "kernel")

    model = decoder()
    start = freeze(nn.unbox(LMObjective(model, 8).init(jax.random.key(0))), trainable)

    def objective():
        # A host placement leaves its banks in the held tree's rows, so each
        # trainer starts from its own copy.
        return LMObjective(model, 8, head_chunks=1, variables=jax.tree.map(np.asarray, start),
                           ema_decay=0.999)

    # One Adam for every trainer here: each layout's step compiles once (`Trainer._step_key`).
    adam = optax.adam(.01)
    assert_banked_as_resident(objective, token_batches, "a mixed frozen root decoder's banked update", adam)
    batch = tokens()
    host = updated(objective(), batch, HOST, optimizer=adam)
    initial = frozen_leaves(Trainer(objective(), adam, key=jax.random.key(5),
                                    advanced=TrainerAdvanced(layout=HOST)).place()[0])
    assert initial and frozen_leaves(host).keys() == initial.keys()
    for name, value in frozen_leaves(host).items():
        np.testing.assert_array_equal(value, initial[name], err_msg=name)
    assert sorted(host.variables["params"]) == ["embed_tokens", "layers_0", "norm"]
    # The leaf both rows froze is the run's bank; the leaves only layer 1
    # froze stay its own.
    assert sorted(host.variables[FROZEN]) == ["layers_0_1", "layers_1"]
    assert host.variables[FROZEN]["layers_0_1"]["mlp"]["gate_proj"]["kernel"].shape[0] == 2
    assert jax.tree.structure(_moments(host.opt_state).mu) == jax.tree.structure(host.variables["params"])

    # The EMA tracks the moving collection only, and banked execution reads
    # that partial tree without extending it.
    assert host.ema is not None and FROZEN not in host.ema
    assert jax.tree.structure(host.ema["params"]) == jax.tree.structure(host.variables["params"])
    checkpoints = Checkpoints(str(tmp_path / "mixed"))
    prefix = updated(objective(), batch, HOST, optimizer=adam, checkpoints=checkpoints)
    checkpoints.save(int(prefix.step), prefix, None)
    checkpoints.wait()
    # The restore holds the state in its trainer's form (`TrainState.form`); the saved one is stored.
    restoring = Trainer(objective(), adam, key=jax.random.key(5), advanced=TrainerAdvanced(layout=HOST),
                        checkpoints=Checkpoints(str(tmp_path / "mixed")))
    equal(prefix, restoring.stored(restoring.place()[0]))
    resumed = updated(objective(), batch, HOST, optimizer=adam,
                      checkpoints=Checkpoints(str(tmp_path / "mixed")))
    equal(resumed, updated(objective(), batch, HOST, optimizer=adam, steps=2))


class Watched(LMObjective):
    """A teacher keeping, for each forward it traces, the memory each leaf of its variables is read from."""
    reads: list

    def predict(self, params, *args, **kwargs):
        self.reads.append({tuple(entry.key for entry in path): jax.typeof(leaf).memory_space
                           for path, leaf in jax.tree_util.tree_leaves_with_path(params)})
        return super().predict(params, *args, **kwargs)


def distillation(teacher=None, dtype=jnp.float32):
    """A two-layer student distilled from a three-layer teacher (`Watched`), wider than it, or from
    `teacher`, a teacher's (model, variables), in `dtype`."""
    model, variables = teacher or (decoder(emb_features=12, num_layers=3, mlp_features=24, dtype=dtype), None)
    watched = Watched(model, 8, head_chunks=1, ema_decay=None,
                      variables=None if variables is None else jax.tree.map(np.asarray, variables))
    watched.reads = []
    return DistillationObjective(LMObjective(decoder(dtype=dtype), 8, head_chunks=1, ema_decay=None), watched)


@pytest.mark.usefixtures("scanned_stacks")
def test_a_cpu_owned_lora_run_loads_through_the_pipeline_in_a_fresh_process(tmp_path):
    """A LoRA run whose frozen base the CPU owns stores it banked; a fresh
    process loads it through `dew.pipeline`: the trained model's record and
    every leaf of the trained state, to the bit, read by its layers' names
    (`stored_layers`: the task holds like layers stacked), so the function the
    run trained; and generates from it. Its logits are no bitwise claim: the
    two compile their stacks apart, two programs XLA holds to no common bits."""
    import json
    import subprocess
    import sys

    from dew.lora import LoRA
    from dew.registry import ModelConfig, to_record

    base = decoder()
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(
        base, nn.unbox(base.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32))), key=1)
    objective = LMObjective(adapter.model, 8, head_chunks=1, ema_decay=None,
                            variables=jax.tree.map(np.asarray, adapter.variables))
    checkpoints = Checkpoints(str(tmp_path / "run"))
    rows = [{"text": np.arange(1, 10, dtype=np.int32)} for _ in range(8)]
    trainer = Trainer(objective, optax.adam(.01), key=jax.random.key(5),
                      advanced=TrainerAdvanced(layout=HOST), checkpoints=checkpoints)
    data = Memory(rows).shuffle().repeat().batch(jax.device_count()).read("memory").loading(
        Loading(workers=0))
    state = trainer.fit(data, steps=1, checkpoint_every=1, log_every=100)
    checkpoints.wait()
    assert any(group_layers(name) and len(group_layers(name)) > 1 for name in state.variables[FROZEN])
    held = tmp_path / "held.npz"
    script = "\n".join((
        "import json, dew, jax, numpy as np, jax.numpy as jnp",
        "from dew.nn.backbones.layer_names import stored_layers",
        "from dew.registry import ModelConfig, to_record",
        f"task = dew.pipeline({str(tmp_path / 'run')!r}, ema=False)",
        "leaves = jax.tree_util.tree_leaves_with_path(stored_layers(task.model, task.variables))",
        "saved = {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves}",
        f"np.savez({str(held)!r}, **saved)",
        "tokens = task(jnp.asarray([[1, 2, 3, 4]]), max_new_tokens=2, key=0).tokens",
        "print(json.dumps({'model': to_record(ModelConfig.from_model(task.model), ModelConfig),",
        "                  'tokens': jnp.asarray(tokens).tolist()}))"))
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False,
                          env={**os.environ, "JAX_PLATFORMS": "cpu"})
    assert done.returncode == 0, done.stderr[-3000:]
    loaded = json.loads(done.stdout.strip().splitlines()[-1])
    assert loaded["model"] == json.loads(json.dumps(to_record(ModelConfig.from_model(objective.model),
                                                              ModelConfig)))
    # The task reads the run's frozen leaves merged into its parameters, as the model reads them (`thaw`).
    trained = {jax.tree_util.keystr(path): leaf for path, leaf in jax.tree_util.tree_leaves_with_path(
        jax.device_get(thaw({**state.variables, FROZEN: unbanked(state.variables[FROZEN])})))}
    with np.load(held) as stored:
        assert sorted(stored.files) == sorted(trained)
        for name, leaf in trained.items():
            assert_same_leaf(stored[name], np.asarray(leaf), err_msg=name)
    assert np.asarray(loaded["tokens"]).shape[-1] >= 2

    # Each bank is cut into rows where the layout places its layers, in the
    # bank's memory, and released: the read leaves nothing behind but the rows.
    from dew.inference.banks import shape_rows
    from dew.training import MeshSpec

    def live_bytes():
        return sum(array.nbytes for array in jax.live_arrays())

    stored = Checkpoints(str(tmp_path / "run")).stored()["variables"][FROZEN]
    before = live_bytes()
    variables = Checkpoints(str(tmp_path / "run")).variables(ema=False)
    assert live_bytes() - before <= sum(leaf.nbytes for leaf in jax.tree.leaves(variables))
    placed = Layout().shardings(MeshSpec().build(), spread(stored, shape_rows))
    for path, leaf in jax.tree_util.tree_leaves_with_path(variables[FROZEN]):
        wanted = dict(jax.tree_util.tree_leaves_with_path(placed))[path]
        assert leaf.sharding.is_equivalent_to(wanted, leaf.ndim), jax.tree_util.keystr(path)
        assert leaf.sharding.memory_kind == wanted.memory_kind, jax.tree_util.keystr(path)


def multimodal(**overrides):
    """A media-conditioned wrapper over one declared decoder."""
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.vision import GemmaProjector, SiglipVision

    return MultimodalTransformer(
        decoder(emb_features=16, max_seq_len=16, **overrides), SiglipVision(
            hidden_size=16, intermediate_size=32, num_layers=1, num_heads=2,
            image_size=8, patch_size=4),
        GemmaProjector(text_width=16, patches_per_side=2, tokens_per_side=1),
        family="gemma3", image_token_id=1)


def media_batch(image, ids=(2, 3, 1, 4, 5, 6, 7, 8, 9)):
    """Nine-token rows `ids` whose third slot, the image token's, reads one image `image` `[3, 8, 8]`, one
    row per device."""
    rows = jax.device_count()
    tiled = jnp.tile(jnp.asarray([ids], jnp.int32), (rows, 1))
    indices = jnp.tile(jnp.asarray([[-1, -1, 0, -1, -1, -1, -1, -1, -1]], jnp.int32), (rows, 1))
    pixels = jnp.tile(jnp.asarray(image)[None, None], (rows, 1, 1, 1, 1))
    return {"text": ModelInputs(tiled, {"image_indices": indices}, {"pixel_values": pixels})}


def media_batches(seed):
    """Check 1's draw of a `media_batch`: its image, and the ids of its slots but the image token's, below the
    decoder's vocabulary of 16."""
    rng = np.random.default_rng([0x1A6E, seed])
    ids = rng.integers(2, 16, 9)
    ids[2] = 1
    return (media_batch(rng.uniform(-.5, .5, (3, 8, 8)).astype(np.float32), tuple(ids.tolist())),)


@pytest.mark.usefixtures("scanned_stacks")
def test_a_nested_decoder_bank_trains_beside_frozen_media_entries():
    """A multimodal wrapper declares its decoder under `language_model`.

    The batch carries real pixels, so the frozen tower and projector run in
    the loss beside the banked decoder: the images move the loss, the banked
    update is on par with the resident one (`assert_banked_as_resident`), and
    the media weights do not move.
    """
    model = multimodal()
    image = jnp.linspace(-.5, .5, 3 * 8 * 8).reshape(3, 8, 8)
    batch, other = media_batch(image), media_batch(image * .25)
    held = nn.unbox(model.init(jax.random.key(0), batch["text"].tokens,
                      image_indices=batch["text"].token_fields["image_indices"],
                      conditioning=batch["text"].conditioning))

    def trainable(path):
        return path[1] == "language_model" and "layers_1" not in path

    def objective():
        return LMObjective(model, 8, head_chunks=1, variables=freeze(held, trainable))

    # One Adam for every trainer here: each layout's step compiles once (`Trainer._step_key`).
    adam = optax.adam(.01)
    trainer = Trainer(objective(), adam, key=jax.random.key(5), advanced=TrainerAdvanced(layout=DEVICE))
    start, _, _ = trainer.place()
    step = trainer.compile(start, batch)
    _, loss, *_ = step(start, batch)
    # Both losses must come from the same weights, and the step consumes the
    # state, so place them again instead of reusing the consumed ones.
    start, _, _ = trainer.place()
    _, changed, *_ = step(start, other)
    assert float(loss) != float(changed), "the pixels do not reach the loss"

    assert_banked_as_resident(objective, media_batches, "a nested decoder bank's update beside frozen media",
                              adam)
    host = updated(objective(), batch, HOST, optimizer=adam)
    assert sorted(host.variables["params"]) == ["language_model"]
    assert sorted(host.variables[FROZEN]) == ["language_model", "projector", "tower"]
    assert sorted(host.variables[FROZEN]["language_model"]) == ["layers_1"]
    media = {name: value for name, value in frozen_leaves(host).items()
             if "tower" in name or "projector" in name}
    initial = frozen_leaves(Trainer(objective(), adam, key=jax.random.key(5),
                                    advanced=TrainerAdvanced(layout=HOST)).place()[0])
    assert media
    for name, value in media.items():
        np.testing.assert_array_equal(value, initial[name], err_msg=name)


# --------------------------------------------------------------------------
# Frozen residency: placed once, aliased by every snapshot, streamed into place
# --------------------------------------------------------------------------


def _named_leaves(tree):
    return [(jax.tree_util.keystr(path), leaf) for path, leaf in jax.tree_util.tree_leaves_with_path(tree)]


@pytest.mark.usefixtures("scanned_stacks")
def test_place_streams_the_held_tree_and_releases_each_source():
    """The objective's held leaves become the placed arrays as they land, a
    banked row the bank's row (`StoredRow`, its layer's shape), so the state
    and the objective share one array per leaf and no numpy copy stays beside
    it; a run so streamed, its root leaves frozen too, updates on par with the
    resident stack (`assert_banked_as_resident`)."""
    model = decoder()
    drawn = nn.unbox(model.init(jax.random.key(1), jnp.zeros((1, 8), jnp.int32)))
    held = freeze(jax.tree.map(np.asarray, drawn),
                  lambda path: path[-2:] == ("q_proj", "kernel"))
    objective = LMObjective(model, 8, head_chunks=1, variables=held)
    trainer = Trainer(objective, optax.adam(.01), key=jax.random.key(5),
                      advanced=TrainerAdvanced(layout=HOST))
    state, _, _ = trainer.place()
    for path, leaf in _named_leaves(held):
        assert isinstance(leaf, jax.Array | StoredRow), path
    # A leaf every row froze lives once, as the run's bank; the held tree
    # holds that bank's row where each row was, so no row copy stays beside it
    # and the tree keeps its layers' shapes (row 19303).
    bank = state.variables[FROZEN]["layers_0_1"]["mlp"]["gate_proj"]["kernel"]
    for row in (0, 1):
        held_row = held[FROZEN][f"layers_{row}"]["mlp"]["gate_proj"]["kernel"]
        assert isinstance(held_row, StoredRow) and held_row.bank is bank and held_row.index == (row,)
        assert held_row.shape == bank.shape[1:]
    assert (
        state.variables["params"]["layers_0"]["self_attn"]["q_proj"]["kernel"]
        is held["params"]["layers_0"]["self_attn"]["q_proj"]["kernel"]
    )
    fresh = jax.tree.map(np.asarray, nn.unbox(model.init(jax.random.key(1), jnp.zeros((1, 8), jnp.int32))))

    def queries(path):
        return path[-2:] == ("q_proj", "kernel")

    def streamed():
        # Each trainer streams into a held tree of its own, which `freeze` builds.
        return LMObjective(model, 8, head_chunks=1, variables=freeze(fresh, queries))

    assert_banked_as_resident(streamed, token_batches, "a streamed held tree's banked update",
                              optax.adam(.01))


@pytest.mark.usefixtures("scanned_stacks")
def test_a_tree_of_frozen_dicts_is_placed_as_a_tree_of_dicts_is():
    """An objective given its tree as Flax `FrozenDict`s, as a loaded task holds one, holds it as
    dicts: the placed arrays stream into it as they land and its frozen rows become the run's bank,
    as a dict tree's do, each layer's leaf its row of that bank at its layer's shape (row 19303)."""
    from dew.nn.backbones.layer_names import StoredRow

    model = decoder()
    given = frozen_dict(freeze(
        jax.tree.map(np.asarray, nn.unbox(model.init(jax.random.key(1), jnp.zeros((1, 8), jnp.int32)))),
        lambda path: path[-2:] == ("q_proj", "kernel")))
    objective = LMObjective(model, 8, head_chunks=1, variables=given)
    state, _, _ = Trainer(objective, optax.adam(.01), key=jax.random.key(5),
                          advanced=TrainerAdvanced(layout=HOST)).place()
    held = objective.held_variables()
    assert held is not None
    for path, leaf in _named_leaves(held):
        assert isinstance(leaf, jax.Array | StoredRow), path
    bank = state.variables[FROZEN]["layers_0_1"]["mlp"]["gate_proj"]["kernel"]
    for index in range(2):
        row = held[FROZEN][f"layers_{index}"]["mlp"]["gate_proj"]["kernel"]
        assert isinstance(row, StoredRow) and row.bank is bank and row.index == (index,), row
        assert row.shape == bank.shape[1:]


def streaming_model(dtype=None) -> CausalTransformer:
    """The decoder `streaming_decoder` trains: four layers computing in `dtype`, its parameters' where None,
    scanned where its test chooses (`scanned_stacks`, row 4074)."""
    return CausalTransformer(vocab_size=256, emb_features=64, num_layers=4, num_heads=2, mlp_features=256,
                             max_seq_len=8, dtype=dtype)


STREAMING_ADAM = optax.adam(.001)
"""The Adam the decoders that are compared with no other run train by (`streaming_decoder`): those that
measure the decoder's needs and those whose fits are refused, so each reads the steps an earlier one
traced."""


def streaming_decoder(layout: Layout | None = None, checkpoints: Checkpoints | None = None,
                      dtype=None, rollout=None, optimizer: optax.GradientTransformation | None = None,
                      split: int | str = "auto", remat: str = "auto") -> Trainer:
    """A decoder of four scanned layers computing in `dtype` (its parameters' where None) trained by Adam
    (`optimizer`, a fresh one where None), whose optimizer state the devices hold beside its parameters,
    laid out as `layout` states, else as its run chooses, checkpointed by `checkpoints`, its batches drawn
    through `rollout` where one is given, its batch read in `split` microbatches where stated, its layers
    recomputed as `remat` states (`FitPolicy.remat`). Each its own
    Adam's, so two decoders key their steps apart
    (`Trainer._step_key`) and a run compared with another traces its own step; decoders handed one Adam
    (`STREAMING_ADAM`, a resumed run's and the run it resumes) key theirs alike and read the steps the
    first traced."""
    return Trainer(LMObjective(streaming_model(dtype), 8, head_chunks=1, ema_decay=None),
                   optax.adam(.001) if optimizer is None else optimizer, key=jax.random.key(6),
                   checkpoints=checkpoints, advanced=TrainerAdvanced(layout=layout, rollout=rollout),
                   split=split, remat=remat)


def one_planned(layout: Layout | None = None, checkpoints: Checkpoints | None = None) -> Trainer:
    """`streaming_decoder` under one Adam (`STREAMING_ADAM`), its batch read whole and nothing recomputed, as
    stated: a fit on devices short of its step refuses the one plan it holds, where one free to split and to
    recompute searches its whole ladder at every layout it tries (tests/test_plan.py's to hold)."""
    return streaming_decoder(layout, checkpoints, optimizer=STREAMING_ADAM, split=1, remat="none")


def assumed_on_cpu(generation_name: str):
    """A block choosing as on `generation_name`'s devices (`generation.assumed`), its facts that part's, every
    kernel XLA's: the CPU running the run runs none of that part's own."""

    from dew.nn.kernels import generation

    stack = contextlib.ExitStack()
    stack.enter_context(generation.assumed(generation_name))
    stack.enter_context(generation.chosen(attention="xla", rms_norm="xla", swiglu="xla", gemm_epilogue="xla",
                                          gemm_prologue="xla"))
    return stack


def streaming_data():
    rows = [{"text": np.arange(row, row + 9, dtype=np.int32) % 256} for row in range(16)]
    return Memory(rows).repeat().batch(jax.device_count()).read("memory").loading(Loading(workers=0))


@functools.cache
def state_need() -> int:
    """The decoder's state between steps in the given layout, a stand-in H100's bytes (`Layout.validate`'s
    `device_bytes`), which a run weighs as it places it, before it traces a step."""
    from dew.training.ahead import stand_in_gpus

    with assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), 80 * 2 ** 30):
        roomy = one_planned()
        roomy.place()
    return max(roomy.validation.device_bytes.values())


@functools.cache
def refused_choice(limit: int):
    """The layout choice of a fresh fit on GPUs (the host's CPUs standing in for H100s) of an allocator limit
    of `limit` bytes, which hold no plan of the decoder's step, whether its Adam state stays on them or is
    kept in the host's memory (`Layout(host=("opt_state",))`, whose chunks the commit fetches a CPU's compile
    counts among the step's temporaries) or its parameters are streamed. The fit is refused, having tried its
    optimizer state in the host's memory first (`streaming._spilled_taken`, the commit's fields the state
    holds: no EMA here), and its choice records the field set it tried (`Choice.spilled`)."""
    from model_support import memory_limited_to

    from dew.mesh import LayoutRefused
    from dew.training.ahead import stand_in_gpus
    from dew.training.planning import PlanRefused

    with assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), memory_limited_to(limit)):
        refused = one_planned()
        with pytest.raises((PlanRefused, LayoutRefused)):
            refused.fit(streaming_data(), steps=1, log_every=100)
    choice = refused.layout_choice
    assert choice is not None and choice.spilled == (("opt_state",),) and not choice.held, choice
    return choice


@functools.cache
def streaming_needs() -> tuple[int, int, int]:
    """The decoder's needs of a stand-in H100's allocator limit (`memory_limited_to`, `stand_in_gpus`) as the
    planner's own checks read them, each a stated limit less the headroom its check found: its state between
    steps in the given layout (`state_need`), which the fit refuses first; the step that
    streams its parameters from the host (its fit check, `Choice.streamed_headroom`), weighed on devices that
    hold the state alone, where no device plan is held to keep (a held plan no datasheet prices, a float32
    step's, compiles no streamed step) and the fit is refused once it has tried its optimizer state in the
    host's memory (`refused_choice`); and the device plan's compiled rung (its plan's probe) on roomy ones."""
    from dew._devices import DEW_SHARE, allocator_limit
    from dew.training.ahead import stand_in_gpus

    roomy_memory = 80 * 2 ** 30
    limit = allocator_limit(roomy_memory, DEW_SHARE)
    with assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), roomy_memory):
        roomy = one_planned()
        roomy.fit(streaming_data(), steps=1, log_every=100)
    assert roomy.validation is not None
    (fitted,) = [probe for probe in roomy.plan["probes"] if probe["fits"]]
    state = state_need()
    assert max(roomy.validation.device_bytes.values()) == state
    choice = refused_choice(state)
    assert choice.streamed_headroom is not None, choice
    return state, state - choice.streamed_headroom, limit - fitted["headroom"]


def streamed_only() -> int:
    """The allocator limit a stand-in H100 states where the decoder's fresh fit streams its parameters from
    the host, the one plan it holds: midway between what the planner needs of each (`streaming_needs`),
    below the streamed step's need or the state's, whichever is more, above the device plan's rung, at most
    the least its ladder reaches beneath it. Each caller's first fit there asserts that it streams, so a
    change that closes the gap fails there (row 8411: a fit of its own asserted it, the sixth of a test's)."""
    state, streamed, device = streaming_needs()
    below = max(streamed, state)
    assert below < device, (state, streamed, device)
    return (below + device) // 2


@pytest.mark.usefixtures("scanned_stacks")
def test_a_fit_its_devices_hold_only_streamed_trains_as_the_streamed_layout_states(tmp_path):
    """A fresh fit on GPUs (the host's CPUs standing in for H100s, `stand_in_gpus`) that hold the step
    streaming its parameters from the host and not the step keeping the state on them (its Adam state
    beside its parameters) streams, the one plan they hold: it is laid out as `Layout(host=("variables",))`
    is, through the one construction a given layout takes (`Trainer._laid_out`), and trains its steps bit
    for bit as a run given that layout does."""
    from model_support import memory_limited_to

    from dew.training.ahead import stand_in_gpus
    from dew.training.planning import PlanRefused

    with assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), memory_limited_to(streamed_only())):
        # The chosen run reads the steps the needs' fits traced; the given run, compared with it bit for
        # bit, traces its own.
        chosen = one_planned()
        trained = chosen.fit(streaming_data(), steps=3, log_every=100)
        given = streaming_decoder(Layout(host=("variables",)), split=1, remat="none")
        expected = given.fit(streaming_data(), steps=3, log_every=100)
        # A run that states the device layout, `Layout()` written out, keeps it, refused where its devices
        # do not hold it, never streamed in its place (row 9016: equal to the default, it was read as none
        # stated and streamed).
        stated = one_planned(Layout())
        with pytest.raises(PlanRefused):
            stated.fit(streaming_data(), steps=1, log_every=100)
        # Saved by a run stating the layout the chosen one took, which a resume reads off its checkpoint as it
        # reads a chosen one's (`streaming.resumed_layout`), without a second search of the devices' plans.
        path = str(tmp_path / "run")
        one_planned(Layout(host=("variables",)), Checkpoints(path)).fit(
            streaming_data(), steps=1, checkpoint_every=1, log_every=100)
    # The one plan its devices hold: laid out as the streamed layout states, through its construction.
    assert chosen.layout_choice is not None and chosen.layout_choice.streams, chosen.layout_choice
    assert chosen.host_master and chosen.layout == given.layout, chosen.layout_choice
    assert not stated.host_master
    equal(trained.variables, expected.variables)
    # A restart on a roomy device still uses the saved layout and reads on from the saved batch.
    resumed = one_planned(checkpoints=Checkpoints(path))
    with assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), 80 * 2 ** 30):
        continued = resumed.fit(streaming_data(), steps=3, log_every=100)
    assert resumed.host_master and resumed.layout_choice.resumed
    equal(continued.variables, trained.variables)


@pytest.mark.usefixtures("scanned_stacks")
def test_a_fit_its_devices_have_no_room_for_tries_its_optimizer_state_on_the_host_before_it_refuses():
    """A fresh fit on devices short of a quarter of its state between steps, which refuse its layout
    (`Overfull`) and hold it with its optimizer state in the host's memory, tries that before it is refused
    (`refused_choice`); one on devices that hold the state, whose plan's search is refused, is the fit the
    streamed test measures its needs by (`streaming_needs`)."""
    state = state_need()
    refused_choice(state - state // 4)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.tpu(reason="a TPU prices the streamed step by its stated host link (row 7908)")
def test_a_tpu_that_holds_only_the_streamed_step_streams_on_par_with_its_device_plan():
    """A fresh bf16 fit on a TPU stated to hold the decoder's streamed step and not its device plan (its
    memory between their needs, each its compiled program's arguments and temporaries there) takes the
    streamed plan where its part states a host-link rate (a v6e's), priced by it, and trains its steps bit
    for bit as a run given the host layout; and a host step on the TPU is on par with its device plan's
    from float64 (check 1, `crossed`): the streamed layout the planner may now choose on a TPU, run on one.
    A part that states none (a v5e's) cannot price the streamed step, which is no candidate, never streamed
    unpriced (row 12117): its fit keeps its Adam state in the host's memory instead, the plan its devices
    hold there (`streaming._spilled_taken`), and trains its steps bit for bit as a run given that layout on
    those devices, its choice naming why it streamed nothing (row 17055)."""
    from model_support import memory_limited_to

    from dew.nn.kernels.generation import gpu_target
    from dew.telemetry import instrumentation as memory
    from dew.training.ahead import stand_in_gpus

    def on_one(trainer: Trainer) -> Trainer:
        # One TPU, whose CPU companion a TPU host holds whatever its CPU device count.
        trainer.device_mesh = trainer.mesh.build(jax.devices()[:1])
        return trainer

    roomy = on_one(streaming_decoder(dtype=jnp.bfloat16))
    roomy.fit(streaming_data(), steps=1, log_every=100)
    device = memory.compiled_memory(roomy.executable)
    held = on_one(streaming_decoder(Layout(host=("variables",)), dtype=jnp.bfloat16))
    start = held.place()[0]
    whole = memory.compiled_memory(streamed_program(held, start, *memory_streamed_arguments(held, start)))
    between = memory_limited_to((device.argument + device.temp + whole.argument + whole.temp) // 2)
    if gpu_target().host_link_rate is None:
        with stand_in_gpus(jax.devices()[:1], between):
            unpriced = on_one(streaming_decoder(dtype=jnp.bfloat16))
            spilled = unpriced.fit(streaming_data(), steps=2, log_every=100)
            given = on_one(streaming_decoder(Layout(host=("opt_state",)), dtype=jnp.bfloat16))
            expected = given.fit(streaming_data(), steps=2, log_every=100)
        choice = unpriced.layout_choice
        assert choice is not None and not choice.streams and choice.refused is not None, choice
        assert choice.held and choice.spilled == (("opt_state",),), choice
        assert unpriced.layout.host == ("opt_state",) and not unpriced.host_master
        equal(spilled.variables, expected.variables)
        return
    with stand_in_gpus(jax.devices()[:1], between):
        chosen = on_one(streaming_decoder(dtype=jnp.bfloat16))
        trained = chosen.fit(streaming_data(), steps=2, log_every=100)
    given = on_one(streaming_decoder(Layout(host=("variables",)), dtype=jnp.bfloat16))
    expected = given.fit(streaming_data(), steps=2, log_every=100)
    assert chosen.host_master and chosen.layout_choice.streamed is not None, chosen.layout_choice
    equal(trained.variables, expected.variables)
    crossed(optax.adam(.01), "three updates across a TPU's execution boundary", jax.devices()[:1])


@pytest.mark.usefixtures("scanned_stacks")
def test_a_fit_that_fails_placing_its_state_keeps_none_of_its_device_plan():
    """A fresh fit that keeps its device plan (`streaming.laid_start`) and fails placing its state, its
    start's program failing on its devices before the run's first compile takes that plan, keeps none of
    it: the trainer that ran it holds no plan no compile took, and no candidate its search compiled
    outlives the fit (`StepCompiler.abandoned`; review of row 12131's P0 r7: a start whose state's
    placement raised left its plan on the trainer's compiler)."""
    from dew.nn.kernels import options
    from dew.training import _candidates
    from dew.training.ahead import stand_in_gpus
    from dew.training.memory import host_memory_stated

    # The traced steps a fit before it kept for a refit (`_candidates`): none of this one's.
    options.release()
    gc.collect()

    refusals = []

    def refused():
        refusals.append(None)
        raise RuntimeError("the devices refused the start")

    class Unplaceable(LMObjective):
        """An LM whose start's program fails as it runs on the devices, its variables drawn as an LM's."""

        def init(self, key, variables=None):
            drawn = super().init(key, variables)
            jax.debug.callback(refused)
            return drawn

    trainer = Trainer(Unplaceable(streaming_model(), 8, head_chunks=1, ema_decay=None), optax.adam(.001),
                      key=jax.random.key(6))
    # The devices hold no failed effect token before the start: a barrier raises none of another test's.
    jax.effects_barrier()
    with (assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), 80 * 2 ** 30), host_memory_stated(1e6),
          pytest.raises(jax.errors.JaxRuntimeError)):
        trainer.fit(streaming_data(), steps=1, log_every=100)
    assert refusals
    # JAX keeps a device's failed effect token until a barrier reads it, which raises it once more and clears
    # it (another test's barrier raised it): the refused start's duplicate, the one token the devices hold,
    # is drained, and a barrier after it is clean.
    with contextlib.suppress(jax.errors.JaxRuntimeError):
        jax.effects_barrier()
    jax.effects_barrier()
    choice = trainer.layout_choice
    assert choice is not None and choice.held and not choice.streams, choice
    gc.collect()
    assert trainer._compiler.unplaced is None and not _candidates._CANDIDATES, list(_candidates._CANDIDATES)


def streamed_priced(trainer: Trainer, data):
    """The streamed step's price `trainer`'s fresh fit of one step over `data` weighs as it chooses its
    layout (`Trainer.layout_choice`), on this host's CPUs stood in for H100s whose host moves memory as fast
    as any (`host_memory_stated`), so the device plan is priced dearer than the streamed step's update and
    the choice compiles and prices the streamed step (`streaming.laid_start`): the run's own path."""
    from dew.training.ahead import stand_in_gpus
    from dew.training.memory import host_memory_stated

    with assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), 80 * 2 ** 30), host_memory_stated(1e20):
        trainer.fit(data, steps=1, log_every=100)
    choice = trainer.layout_choice
    assert choice.streamed is not None, choice
    return choice.streamed


def memory_streamed_arguments(trainer: Trainer, state):
    from dew.training.transaction import loss_arguments

    batch = {"text": jax.ShapeDtypeStruct((jax.device_count(), 9), jnp.int32)}
    return loss_arguments(trainer.objective, state, batch, 1, 1)


def streamed_program(trainer: Trainer, state, variables, step):
    from dew.distributed.host import companion_mesh
    from dew.training.execution import HostExecution, stack_sites

    mesh = trainer.device_mesh
    execution = HostExecution(trainer.objective, trainer.layout, mesh, companion_mesh(mesh),
                              stack_sites(trainer.objective, state.variables))
    return execution.compiled_whole(variables, {"text": jax.ShapeDtypeStruct((jax.device_count(), 9),
                                                                             jnp.int32)}, step)[0]


@pytest.mark.usefixtures("scanned_stacks")
def test_a_ramped_fit_plans_and_compiles_its_first_step_once():
    """A fresh fit whose batch of two rows a device ramps from one (`Ramp`), on stand-in H100s whose host's
    memory is slow (its device plan priced under the streamed step's update): the layout choice plans the
    first step over the run's shape as its ramp stages it (`_fit.staged`), the shape its first compile
    reads, so that compile takes the plan, traced and compiled once, where it planned it again, tracing its
    step a second time (row 8671; the executable the first plan held spared its compile)."""
    from dew.data.compile import compile
    from dew.data.dataset import Ramp
    from dew.data.pipeline import Pipeline
    from dew.data.ramp import ramped
    from dew.telemetry.compiles import Compiles
    from dew.training.ahead import stand_in_gpus
    from dew.training.memory import host_memory_stated

    devices = jax.device_count()
    rows = [{"text": np.arange(row, row + 9, dtype=np.int32) % 256} for row in range(4 * devices)]
    data = compile(Pipeline(Memory(rows)).repeat().batch(2 * devices), loading=Loading(workers=0))
    with (assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), 80 * 2 ** 30), host_memory_stated(1e6),
          Compiles("step") as steps):
        run = streaming_decoder(dtype=jnp.bfloat16)
        run.fit(ramped(data, Ramp(start=devices, increment=devices, samples=4 * devices)), steps=1,
                log_every=100)
    assert not run.host_master and run.layout_choice.held, run.layout_choice
    assert [program.kind for program in steps.programs] == ["traced", "compiled"], steps.programs


@pytest.mark.distributed
def test_a_streamed_step_one_process_cannot_compile_leaves_every_process_on_the_devices_plan(tmp_path):
    """Two processes choosing a fresh run's layout, both weighing the streamed step (their hosts' memory
    stated fast), its compile refused for memory on one (as XLA refuses a step it cannot hold), agree that
    the devices do not hold it, as a plan's candidates agree: neither waits on the other, and both keep the
    devices' plan."""
    from test_multiprocess import run_pool

    reports = run_pool("streamed_refused", tmp_path / "pool", 2, timeout=900)
    assert [report["priced"] for report in reports] == [1, 1], reports
    assert [report["streams"] for report in reports] == [False, False], reports
    assert [report["choice"]["fits"] for report in reports] == [False, False], reports


def test_a_state_one_process_cannot_hold_is_refused_on_every_process_alike_before_it_spills(tmp_path):
    """Two processes choosing a fresh run's layout on pools that straddle its state between steps, one too
    small for it, read its overflow alike (`Overfull`, the pool's one reading in `Layout.validate`): both try
    its optimizer state in the host's memory and end alike, neither waiting on the other, where a process
    whose own devices held the state raised its peer's failure and its peer tried the spill alone."""
    from test_multiprocess import run_pool

    reports = run_pool("overfull_straddled", tmp_path / "pool", 2, timeout=900)
    assert reports[0] == reports[1] and reports[0]["spilled"] == [["opt_state"]], reports


@attending("xla")
def test_a_phased_runs_two_prices_are_at_its_first_phases_pass_count():
    """A fresh bf16 run of a looped decoder whose first phase runs one pass of three (`phase_passes`)
    prices its device plan and its streamed step at that one pass, as the same decoder holding one pass
    prices them: both prices equal theirs, term by term."""
    from test_pass_weights import looped, phased_loader

    tokens = np.random.default_rng(2).integers(0, 256, (jax.device_count() * 2, 17)).astype(np.int32)
    prices = []
    for steps, phases in ((3, (1, 3)), (1, None)):
        model = looped(steps=steps).clone(dtype=jnp.bfloat16)
        trainer = Trainer(LMObjective(model, 16), optax.sgd(0.1), key=jax.random.key(0),
                          advanced=TrainerAdvanced(phase_passes=phases))
        streamed = streamed_priced(trainer, phased_loader(tokens))
        prices.append((trainer.layout_choice.device, streamed.compute, streamed.link))
    phased, single = prices
    assert phased[0] is not None and phased == single, prices


@pytest.mark.usefixtures("scanned_stacks")
def test_a_distillations_streamed_price_reads_its_teachers_banks():
    """A fresh bf16 distillation's streamed step reads its frozen teacher's layers from host memory every
    forward (`frozen_trees`' banks), which its price's link counts: above the same student's alone."""
    rows = {"text": np.stack([np.arange(row, row + 9) % 16
                              for row in range(jax.device_count())]).astype(np.int32)}
    links = [streamed_priced(Trainer(objective, optax.sgd(.1), key=jax.random.key(5)), rows).link
             for objective in (distillation(dtype=jnp.bfloat16),
                               LMObjective(decoder(dtype=jnp.bfloat16), 8, head_chunks=1, ema_decay=None))]
    distilled, alone = links
    assert distilled > alone, links


PREPARED_HOST = """
import json
import sys
import threading

import jax.numpy as jnp
import numpy as np
from test_host_training import HOST, streaming_decoder

from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels.options import owned_program
from dew.training.ahead import prepare_host_step

trainer = streaming_decoder(HOST, dtype=jnp.bfloat16)
trainer.device_mesh = trainer.mesh.build(list(compile_only_gpus("sm90", 1, 80 * 2 ** 30)))
tokens = np.stack([np.arange(row, row + 9) % 256 for row in range(1)]).astype(np.int32)
stop = threading.Event()


def tripled(values):
    return values * 3 + 1


def beside():
    # A program of its own, compiled again and again through Dew's compile point on a thread of its own while
    # the startup runs (where asked).
    size = 1
    while not stop.is_set():
        size += 1
        owned_program(tripled)(jnp.zeros(size))


thread = threading.Thread(target=beside, name="beside")
if sys.argv[1] == "beside":
    thread.start()
try:
    startup = prepare_host_step(trainer, {"text": tokens})
finally:
    stop.set()
    if thread.is_alive():
        thread.join()
print(json.dumps({"programs": startup.programs, "threads": sorted({each.thread for each in startup.spent}),
                  "names": sorted(startup.names), "by_backend": startup.by_backend}))
"""
"""A host step prepared for one compile-only H100 in a fresh process, its XLA flags stated at its launch (the
autotuner's level 0: a run that tunes nothing), with a thread compiling a program of its own beside it where
argv[1] is `beside`: its startup's programs, the threads they were compiled on, their names and its count by
backend."""


def prepared_untuned(beside: bool = False) -> dict:
    """`PREPARED_HOST` run as a run that tunes nothing prepares it (`process_support.fresh`)."""
    from process_support import fresh

    untuned = f"{os.environ.get('XLA_FLAGS', '')} --xla_gpu_autotune_level=0".strip()
    return fresh(PREPARED_HOST, "beside" if beside else "alone", flags=untuned, platforms="cpu")


def test_a_host_step_under_autopgle_runs_its_programs_guided_by_a_trials_profile():
    """Under JAX's AutoPGLE a host step, whose programs Dew compiles ahead of its run and no jit call
    profiles, steps on a trial after its startup, profiled, and each program those steps ran, compiled
    again guided by the profile, runs in its executable's place: here every program, handed one
    instruction's profile (`COST`). A run accumulating two microbatches an update, compiled and stepped
    under AutoPGLE and held to loaded programs from its first step (`executable_only`), runs the guided
    executables alone and compiles nothing (rows 8504, 8520): its first step reads the window built with
    the step, the trial having stepped a copy (row 8503). The fit's compile report states what AutoPGLE
    guided (`Compiled.plan`, row 8502). A guided compile is another compile, so its three updates are held
    to the unguided run's from float64 (check 1, `layouts_agree`), not bit for bit."""
    import contextlib

    from test_plan import COST, autopgle

    from dew.nn.kernels.options import running
    from dew.telemetry.compiles import executable_only
    from dew.training.guided import Trials

    ran = []

    class Handed(Trials):
        """Trials whose profile is `COST`, every program the steps ran handed it, a CPU's among them."""

        def profiled_programs(self, step, runs, platform):
            _, programs = super().profiled_programs(step, runs, lambda executable: True)
            ran.extend(programs)
            return COST, programs

    def compile(arm, trainer, start, data):
        # The guided arm's trial and AutoPGLE around its compile; the unguided arm's compile as given.
        if arm != "guided":
            return trainer.compile(start, data)
        with autopgle(2):
            return trainer.compile(start, data, Handed(start, data))

    placed = compiled_for(lambda arm: Trainer(Coupled(), optax.adam(.01), key=jax.random.key(4),
                                              advanced=TrainerAdvanced(layout=HOST)),
                          compile)

    def run(arm, small, large):
        data = {"small": jnp.asarray(small), "large": jnp.asarray(large)}
        state, step, _ = placed(arm, data)
        with autopgle(2) if arm == "guided" else contextlib.nullcontext():
            for _ in range(3):
                state, *_ = step(state, data)
        return state

    layouts_agree(run, gradients, "three updates of a host step guided by a trial's profile", "guided",
                  "unguided")
    _, _, trainer = placed("guided", None)
    record = trainer.plan["startup"]["pgle"]
    assert record["runs"] == 2 and record["bytes"] == len(COST) and record["programs"] == len(ran) > 0, record

    # Each executable the guided steps run: held to loaded programs, compiling none, and none of those the
    # trial profiled, so each a guided compile in its place.
    stepped = []

    @contextlib.contextmanager
    def heard(program, executable, args, kwargs):
        stepped.append(executable)
        yield

    accumulating = Trainer(Coupled(), optax.adam(.01), key=jax.random.key(4),
                           advanced=TrainerAdvanced(layout=HOST),
                           accumulation=2)
    data = {"small": jnp.asarray(np.float32(.5)), "large": jnp.asarray(np.float32(40.))}
    trial = Handed(widened_start(accumulating), data)
    with autopgle(2):
        step = accumulating.compile(trial.state, data, trial)
        # As a fit does, the run goes on from the state the trial hands back.
        state = trial.state
        with executable_only(), running(heard):
            for _ in range(3):
                state, *_ = step(state, data)
    profiled = {id(executable) for _, executable, _, _ in ran}
    assert stepped and profiled.isdisjoint(id(each) for each in stepped), (len(stepped), len(ran))


def test_validating_before_first_use_preserves_the_training_pool(tmp_path):
    from test_imports import with_cuda_plugin

    from dew._devices import DEW_SHARE

    probe = """
import json, jax, optax
from dew._devices import cuda_pool
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.training import Trainer
model = CausalTransformer(vocab_size=8, emb_features=16, num_layers=1, num_heads=2,
                          mlp_features=32, max_seq_len=16)
trainer = Trainer(LMObjective(model, 7), optax.sgd(0.01), key=1)
with jax.transfer_guard("disallow_explicit"):
    trainer.validate()
print(json.dumps([cuda_pool()]))
"""
    (pool,) = with_cuda_plugin(tmp_path, probe)
    assert pool["share"] == DEW_SHARE


@pytest.mark.usefixtures("scanned_stacks")
def test_a_streamed_step_on_gpus_is_priced_over_the_hosts_cpu_companion():
    """The streamed step of a bf16 decoder on GPUs (one compile-only H100) is admitted over this host's CPUs
    as its companion (`streaming.streamed`): the companion read outside the GPUs' mesh, whose trace no CPU
    program may run in (a GPU fit refused there)."""
    from dew.distributed.batches import placed_abstract
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.training import streaming

    trainer = Trainer(LMObjective(streaming_model(jnp.bfloat16), 8, head_chunks=1, ema_decay=None),
                      optax.adam(0.001), key=6)
    trainer.device_mesh = trainer.mesh.build(list(compile_only_gpus("sm90", 1, 80 * 2 ** 30)))
    trainer._laid_out(Layout(host=streaming.STREAMED))
    with jax.transfer_guard("disallow_explicit"):
        trainer.validate()
    start = trainer._started("never")
    rows = placed_abstract(trainer.device_mesh, {"text": np.zeros((1, 8), np.int32)})
    fits, _, _ = streaming.streamed(trainer, start, rows, jnp.bfloat16, (), 0.0)
    assert fits


@pytest.mark.usefixtures("scanned_stacks")
def test_a_lora_run_with_a_frozen_base_is_priced_streamed():
    """A fresh bf16 LoRA run, its adapted weights' base frozen (the run's frozen collection), is priced
    streamed, no longer refused: its frozen base's banks are read once a forward, its other leaves resident
    (`streaming.streamed`)."""
    from dew.lora import LoRA
    base = decoder(dtype=jnp.bfloat16)
    variables = nn.unbox(base.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32)))
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(base, variables, key=1)
    objective = LMObjective(adapter.model, 8, head_chunks=1, ema_decay=None,
                            variables=jax.tree.map(np.asarray, adapter.variables))
    trainer = Trainer(objective, optax.adam(.01), key=jax.random.key(5))
    rows = np.stack([np.arange(row, row + 9) % 16 for row in range(jax.device_count())]).astype(np.int32)
    assert streamed_priced(trainer, {"text": rows}).link > 0


def test_a_host_startups_ledger_holds_its_own_compiles_and_no_other_threads():
    """A host step's startup reads what it compiled from the one ledger of JAX's events
    (`telemetry.compiles.Ledger`), each compile through Dew's compile point its span (`spanning`) and the
    startup's own by its block (`owning`): a program another thread compiles through Dew's compile point
    meanwhile, outside the startup's context, is none of its compiles, by name, by backend or in all (row
    8382: a second ledger, `options.Spent`, kept them apart instead). Prepared in a process launched as one
    whose run tunes nothing (row 10568), so no GPU run's choices are needed (`compiling.for_devices`)."""
    startup = prepared_untuned(beside=True)
    assert startup["programs"] > 0 and "beside" not in startup["threads"], startup["names"]
    assert not any(name.endswith("tripled") for name in startup["names"]), startup["names"]
    assert startup["programs"] == sum(backend["programs"] for backend in startup["by_backend"].values())


def placed_batch(trainer: Trainer, batch):
    """`batch` placed on the trainer's devices as its prefetcher hands a step it."""
    from dew.distributed.batches import batch_shardings

    return jax.device_put(batch, batch_shardings(trainer.device_mesh, batch))

def three_steps(trainer: Trainer, vocabulary: int):
    """`trainer`'s run of three steps over one batch of `vocabulary`'s tokens, from its fresh start, held
    to the programs its startup compiled (`executable_only`): the state after them."""
    from dew.telemetry.compiles import executable_only

    state, _, _ = trainer.place()
    rows = np.stack([np.arange(row, row + 9) % vocabulary for row in range(jax.device_count())])
    batch = placed_batch(trainer, {"text": jnp.asarray(rows.astype(np.int32))})
    step = trainer.compile(state, batch)
    for _ in range(3):
        with executable_only():
            state, *_ = step(state, batch)
    return state

@pytest.mark.usefixtures("scanned_stacks")
def test_a_frozen_embeddings_host_steps_run_on_its_startups_programs_alone():
    """A host decoder whose embedding is frozen, outside its scanned stack (the run's frozen collection),
    runs its steps on the programs its startup compiled: the startup tells a frozen leaf by its path, as a
    step over arrays does (`HostExecution.inputs`), so it compiles the signature its steps call (restored,
    row 8456)."""
    model = decoder()
    fresh = jax.tree.map(np.asarray, nn.unbox(model.init(jax.random.key(1), jnp.zeros((1, 8), jnp.int32))))

    def trained(path):
        return "embed_tokens" not in path

    trainer = Trainer(LMObjective(model, 8, head_chunks=1, ema_decay=None, variables=freeze(fresh, trained)),
                      optax.adam(.01), key=jax.random.key(3), advanced=TrainerAdvanced(layout=HOST))
    state = three_steps(trainer, 16)
    assert "embed_tokens" in state.variables[FROZEN] and int(state.updates) == 3

    # Rows 19177, 19178: (a) `Layout(host=('variables',))` + `split=2` + `DeviceStep` without `admit_device`
    # keeps transforms inline (no `host_prepare` compile or batch round-trip); (b) when `admit_device` is
    # active, `streaming.streamed` and `HostRun` share one admitted `HostExecution`/`host_prepare` executable
    # and keep prepared microbatches on the accelerator without re-uploading in `inputs`.
    from dew.data import Memory
    from dew.data.pipeline import DeviceStep, Pipeline
    from dew.distributed.batches import placed_abstract
    from dew.training import streaming
    from dew.training.compiler import HostRun

    class _NoopAug(DeviceStep):
        def __call__(self, batch):
            return {**batch, "text": batch["text"]}

    class _AdmittedLM(LMObjective):
        def admit_device(self, batch):
            return jnp.all(batch["text"] >= 0)

    n_rows = max(2, 2 * jax.device_count())
    tok_rows = np.stack([np.arange(r, r + 9) % 16 for r in range(n_rows)]).astype(np.int32)
    aug_step = _NoopAug()
    # (a) Inline LM + DeviceStep + split=2: `_pre_transformed=False` and zero `host_prepare` compile.
    inline_tr = Trainer(LMObjective(model, 8, head_chunks=1, ema_decay=None), optax.adam(0.01),
                        key=jax.random.key(4), split=2, advanced=TrainerAdvanced(layout=HOST))
    inline_state = inline_tr.fit(Pipeline(Memory({"text": tok_rows})).repeat().batch(n_rows).map(aug_step),
                                 steps=1, log_every=10)
    assert int(inline_state.updates) == 1
    assert inline_tr._compiler.host_startup is not None
    assert not any("host_prepare" in n for n in inline_tr._compiler.host_startup.names)
    # (b) Admitted LM + DeviceStep + split=2: `streaming.streamed` and `HostRun` share one `HostExecution`
    # and keep prepared microbatches on accelerator without re-uploading in `HostExecution.inputs`.
    adm_tr = Trainer(_AdmittedLM(model, 8, head_chunks=1, ema_decay=None), optax.adam(0.01),
                     key=jax.random.key(5), split=2, advanced=TrainerAdvanced(layout=HOST))
    adm_tr._laid_out(HOST)
    adm_start = adm_tr._started("never")
    adm_abs = placed_abstract(adm_tr.device_mesh, {"text": tok_rows})
    fits, _, _ = streaming.streamed(adm_tr, adm_start, adm_abs, jnp.float32, (aug_step,), 0.0)
    assert fits and adm_tr._compiler._host_plan is not None
    admitted_exec = adm_tr._compiler._host_plan.execution
    assert admitted_exec._pre_transformed
    adm_tr.phase_passes.read(((aug_step,),))
    adm_state, _, _ = adm_tr.place()
    adm_batch = placed_batch(adm_tr, {"text": jnp.asarray(tok_rows)})
    host_run = adm_tr.compile(adm_state, adm_batch)
    assert isinstance(host_run, HostRun) and host_run.execution is admitted_exec
    assert adm_tr._compiler.host_startup is not None
    assert not any("host_prepare" in n for n in adm_tr._compiler.host_startup.names)
    adm_next, *_ = host_run(adm_state, adm_batch)
    assert int(adm_next.updates) == 1


def test_an_evaluation_of_a_host_kept_average_holds_one_copy_of_its_weights_on_the_devices():
    """A run keeping its average in the host's memory (`Layout(host=("ema",))`) scores it at each
    evaluation with the live weights it averages off the devices (`Evaluator.evicted`): the devices hold one
    copy of them, the average's, not the live and the averaged both (row 17030), the step handing the
    average to a validation that reads it (`Step.ema`); and the run trains on with its live weights back, to
    the weights a run keeping its average on the devices ends with."""
    from affine_run import Regression, dataset, val_batches
    from recording import RecordingTracker

    from dew.training import Layout, Trainer, TrainerAdvanced

    class Averaged(Regression):
        """A regression whose validation reads its average off the step (`Step.ema`), as an objective
        scoring through a target network does."""

        def _validation_report(self, variables, batch, step, *, loss, evaluate):
            if step.ema is None:
                raise ValueError("this validation reads the step's average")
            return super()._validation_report(variables, batch, step, loss=loss, evaluate=evaluate)

    drawn = jax.eval_shape(lambda: Regression().fresh_variables(jax.random.key(0), None))
    kernel = drawn["params"]["Dense_0"]["kernel"]
    held: list[int] = []

    class Counting(RecordingTracker):
        """Its scores logged as an evaluation reports them, the kernels the devices then hold beside: none
        in the host's memory, none freed."""

        def log(self, scalars, step):
            if "val/loss" in scalars:
                held.append(sum(array.shape == kernel.shape and array.sharding.memory_kind != "pinned_host"
                                for array in jax.live_arrays()))
            super().log(scalars, step)

    def trained(layout: Layout, tracker: RecordingTracker) -> np.ndarray:
        trainer = Trainer(Averaged(), optax.sgd(0.1), key=jax.random.key(0), tracker=tracker,
                          advanced=TrainerAdvanced(layout=layout))
        state = trainer.fit(dataset(val=val_batches(2)), steps=4, log_every=100, eval_every=2)
        assert not [step for step, scalars in tracker.scalars if "evaluation/failures" in scalars], layout
        return np.asarray(state.variables["params"]["Dense_0"]["kernel"])

    on_devices = trained(Layout(), RecordingTracker())
    on_host = trained(Layout(host=("ema",)), Counting())
    assert held and all(count == 1 for count in held), held
    assert np.array_equal(on_host, on_devices)
