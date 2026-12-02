"""Python training saves the model/task declaration with its own checkpoint."""
import inspect
from pathlib import Path

import flax.linen
import grain.python as grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from model_support import attending

import dew
from dew.checkpoints import Checkpoints
from dew.data import Loading, Memory
from dew.data.compile import compile
from dew.data.dataset import Loader
from dew.data.pipeline import Pipeline
from dew.diffusion import schedules, transforms
from dew.diffusion.process import Process
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.projections import unpacked
from dew.objectives.lm import LMObjective
from dew.registry import ModelConfig, from_record, to_record
from dew.state import TrainState
from dew.training import Keep, Trainer


def model():
    return CausalTransformer(vocab_size=16, emb_features=16, num_layers=1, num_heads=2,
                             mlp_features=32, max_seq_len=16, dtype='float32')


@attending("xla")
def test_live_model_record_rebuilds_exact_constructor_fields():
    original = model()
    rebuilt = ModelConfig.from_model(original).build()
    assert rebuilt == original.clone(dtype=jnp.float32)
    tokens = jnp.arange(1, 9)[None, :]
    variables = nn.unbox(original.init(jax.random.key(0), tokens))
    np.testing.assert_array_equal(original.apply(variables, tokens), rebuilt.apply(variables, tokens))


def documented_block(page, after):
    """The first Python block of `page` that follows the sentence `after`."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / page).read_text()
    start = text.index("```python\n", text.index(after)) + len("```python\n")
    return text[start:text.index("```", start)]


@attending("xla")
def test_the_documented_model_records_itself_and_its_run_loads_back(tmp_path, monkeypatch):
    """docs/key-concepts.md's example, run as written in a module of its own:
    nothing registers it, its import path names it, its constructor fields
    are the record, and a run of the model loads back by that record."""
    import importlib

    from dew import Field, InputSpec
    from dew.diffusion.presets import Flow
    from dew.inference import TextToImage
    from dew.objectives.diffusion import DiffusionObjective

    (tmp_path / "mymodels.py").write_text(
        documented_block("docs/key-concepts.md", "Your own model needs nothing to be recorded"))
    monkeypatch.syspath_prepend(str(tmp_path))
    mymodels = importlib.import_module("mymodels")
    model = mymodels.ResidualMLP(features=16)
    objective = DiffusionObjective(model, Flow(), InputSpec(Field("image", (4, 4, 3))),
                                   guidance=None, steps=2)
    rows = [{"image": np.full((4, 4, 3), 128, np.uint8)} for _ in range(8)]
    data = compile(Pipeline(Memory(grain.MapDataset.source(rows))).repeat().batch(8), read="indexed",
        loading=Loading(workers=0))
    checkpoints = Checkpoints(str(tmp_path / "run"))
    state = Trainer(objective, optax.sgd(.01), key=0, checkpoints=checkpoints).fit(
        data, steps=1, checkpoint_every=1)
    checkpoints.wait()

    recorded = checkpoints.artifact()["model"]
    assert (recorded["name"], recorded["fields"]) == ("mymodels:ResidualMLP", {"features": 16})
    restored = TextToImage.from_run(str(tmp_path / "run"))
    assert type(restored.model) is mymodels.ResidualMLP and restored.model.features == 16
    np.testing.assert_array_equal(restored([""], key=3).host().images,
                                  objective.pipeline(state)([""], key=3).host().images)


@attending("xla")
def test_an_adapted_run_records_its_base_and_adapter_and_loads_what_it_trained(tmp_path):
    """The record of a LoRA run is the base model's record with the adapter's
    rank, alpha, native modules and the name each binds under; the loaded
    task computes what the trained adapted model computes, with factors the
    training moved off zero."""
    from dew.inference import TextGeneration
    from dew.lora import LoRA

    base = model()
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(
        base, nn.unbox(base.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32))), key=1)
    objective = LMObjective(adapter.model, seq_len=8, ema_decay=None, variables=adapter.variables)
    rows = [{'text': np.arange(9, dtype=np.int32)} for _ in range(8)]
    data = compile(Pipeline(Memory(grain.MapDataset.source(rows))).repeat().batch(8), read="indexed",
        loading=Loading(workers=0))
    checkpoints = Checkpoints(str(tmp_path / 'run'))
    state = Trainer(objective, optax.sgd(1.0), key=0, checkpoints=checkpoints).fit(
        data, steps=2, checkpoint_every=1)
    checkpoints.wait()
    record = checkpoints.artifact()['model']
    assert record['name'] == 'dew.nn.backbones.causal_transformer:CausalTransformer'
    assert record['wrappers'] == [{'class': 'dew.lora:AdapterRecord', 'fields': {
        'targets': {f'params/layers_0/self_attn/{name}': {'rank': 2, 'alpha': 4.0}
                    for name in ('q_proj', 'v_proj')},
        'rslora': False, 'dropout': 0.0, 'layouts': {
            f'params/layers_0/self_attn/{name}': {'name': f'layers_0.self_attn.{name}.weight',
                                                   'shape': [16, 16], 'transpose': [1, 0]}
            for name in ('q_proj', 'v_proj')}, 'bases': {}}}]
    assert any(np.abs(np.asarray(leaf)).max() > 0 for path, leaf in jax.tree_util.tree_leaves_with_path(
        state.variables['params']) if 'lora_B' in jax.tree_util.keystr(path))
    task = TextGeneration.from_run(str(tmp_path / 'run'), ema=False)
    tokens = jnp.arange(1, 9)[None, :]
    np.testing.assert_array_equal(np.asarray(task.model.apply(task.variables, tokens)),
                                  np.asarray(objective.model.apply(state.variables, tokens)))


def fitted(model: CausalTransformer, directory: Path, *, steps: int = 1,
           keep: Keep | None = None) -> TrainState:
    """`model` fitted to `steps` by plain LM training on token rows, resumed from the run in `directory` where
    one is there, each step's checkpoint saved there, kept as `keep` keeps them, the steps it no longer keeps
    deleted by its return (`Checkpoints.close`; `wait` leaves their deletion running)."""
    objective = LMObjective(model, seq_len=8, ema_decay=None)
    rows = [{'text': np.arange(9, dtype=np.int32)} for _ in range(8)]
    data = compile(Pipeline(Memory(grain.MapDataset.source(rows))).repeat().batch(8), read="indexed",
                   loading=Loading(workers=0))
    checkpoints = Checkpoints(str(directory)) if keep is None else Checkpoints(str(directory), keep=keep)
    state = Trainer(objective, optax.sgd(1.0), key=0, checkpoints=checkpoints).fit(
        data, steps=steps, checkpoint_every=1)
    checkpoints.close()
    return state


WIDE = {'vocab_size': 16, 'emb_features': 16, 'num_layers': 2, 'num_heads': 2, 'mlp_features': 32,
        'max_seq_len': 16, 'dtype': 'bfloat16'}
"""A bf16 decoder, which a fit stores in fp32: a run saved wider than it decodes."""


@attending("xla")
def test_a_run_stored_wider_than_it_decodes_keeps_its_saved_weights_on_the_host_beside_one_device_copy(
        tmp_path):
    """A bf16 run whose parameters are stored in fp32, loaded as a task, holds its saved weights on the host
    as its `variables`, each the trained fp32 weight, and one copy on the devices, the one its generations
    read (`placed`), each the trained weight at the storage its decoding reads (`decoding_storage`), which
    computes what the trained model computes at that storage (row 14338, F4: the task held fp32 banks on the
    devices and a bf16 copy beside them; its first fix's review: the task's `variables` were the rounded
    copy, which an adapter froze as its base). An adapter applied to the task's weights binds the saved
    fp32 ones."""
    from dew.batch import thaw
    from dew.inference import TextGeneration
    from dew.interop.weights import decoding_storage
    from dew.lora import LoRA
    from dew.nn.projections import model_tree

    wide = CausalTransformer(**WIDE)
    state = fitted(wide, tmp_path / 'run')
    task = TextGeneration.from_run(str(tmp_path / 'run'), ema=False)
    trained = jax.device_get(state.variables)
    saved = model_tree(task.model, task.variables)
    assert all(isinstance(leaf, np.ndarray) for leaf in jax.tree.leaves(task.variables))
    assert all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(task.placed))
    for held, expected in ((saved, trained), (jax.device_get(model_tree(task.model, task.placed)),
                                              decoding_storage(wide, trained))):
        expected = dict(jax.tree_util.tree_leaves_with_path(expected))
        leaves = jax.tree_util.tree_leaves_with_path(held)
        assert {path for path, _ in leaves} == set(expected)
        for path, leaf in leaves:
            assert leaf.dtype == expected[path].dtype, jax.tree_util.keystr(path)
            np.testing.assert_array_equal(leaf, expected[path], err_msg=jax.tree_util.keystr(path))
    tokens = jnp.arange(1, 9)[None, :]
    np.testing.assert_array_equal(np.asarray(task.model.apply(task.placed, tokens)),
                                  np.asarray(wide.apply(decoding_storage(wide, state.variables), tokens)))
    kernel = next(path for path, leaf in jax.tree_util.tree_leaves_with_path(saved["params"])
                  if path[-1] == jax.tree_util.DictKey("kernel") and np.ndim(leaf) == 2)
    adapter = LoRA(rank=2, modules=(kernel[-2].key,)).apply(task.model, task.variables, key=0)
    base = dict(jax.tree_util.tree_leaves_with_path(thaw(adapter.variables)["params"]))
    for path, leaf in jax.tree_util.tree_leaves_with_path(trained["params"]):
        if path in base:
            assert base[path].dtype == leaf.dtype, jax.tree_util.keystr(path)
            np.testing.assert_array_equal(base[path], leaf, err_msg=jax.tree_util.keystr(path))
    assert kernel in base


@attending("xla")
def test_a_loaded_task_over_another_cache_serves_from_its_one_device_copy(tmp_path):
    """A bf16 run stored in fp32, loaded as a task, then copied over its model with its cache offloaded to the
    host (as a harness's request asking an offloaded cache copies it, `generation_config.source_cache`),
    serves from the same device copy and holds the same saved weights: the copy places nothing anew (Sol's
    second review of row 14338's head, P1: it placed the host weights again on the default device beside
    the load's sharded copy)."""
    import dataclasses

    from dew.inference import TextGeneration

    fitted(CausalTransformer(**WIDE), tmp_path / 'run')
    task = TextGeneration.from_run(str(tmp_path / 'run'), ema=False)
    model = task.model
    offloaded = dataclasses.replace(task, model=model.with_kv_cache(
        dataclasses.replace(model.kv_cache, offloaded=True)))
    assert offloaded.variables is task.variables
    assert offloaded.placed is task.placed


HELD_ALIKE_SEEDS = 8
"""The seeds of a load's copy against a task's over its host weights, logits from float64 (check 1)."""


def assert_held_alike(model, copy, saved, label: str) -> None:
    """`copy`, a load's device copy (its groups packed and its runs stacked as a load owns them), holds the
    run's `saved` weights (its host read, a layer at a time, the independent oracle): each layer's every
    weight alike, dtype and value, once the copy is read as `model`'s own tree (`model_tree`), and
    `model`'s logits over each on par, from the float64 run of the saved weights (check 1)."""
    from reference_error import as_given, assert_as_exact, widened

    from dew.nn.projections import model_tree

    tree = jax.device_get(model_tree(model, saved))
    canonical = dict(jax.tree_util.tree_leaves_with_path(jax.device_get(model_tree(model, copy))))
    expected = dict(jax.tree_util.tree_leaves_with_path(tree))
    assert canonical.keys() == expected.keys()
    for path, leaf in canonical.items():
        assert leaf.dtype == expected[path].dtype, jax.tree_util.keystr(path)
        np.testing.assert_array_equal(leaf, expected[path], err_msg=jax.tree_util.keystr(path))
    wide = model.clone(dtype=jnp.float64)

    def draw(seed):
        return (np.random.default_rng([0x1578, seed]).integers(0, model.vocab_size, (2, 8)),)

    @as_given
    def truth(ids):
        with jax.enable_x64(new_val=True):
            return jax.device_get(wide.apply(widened(tree), jnp.asarray(ids)))

    def over(variables):
        return jax.jit(lambda ids: model.apply(variables, ids))

    assert_as_exact(over(copy), over(tree), draw, label, seeds=HELD_ALIKE_SEEDS, truth_fn=truth)


@attending("xla")
@pytest.mark.mesh(devices=2)
def test_a_loaded_task_rebound_to_another_model_serves_on_its_loads_placement(tmp_path):
    """A bf16 run stored in fp32, loaded as a task on a mesh that splits its weights, then held over another
    model: over the model at other logits' scaling, which decodes from the same storage, it serves from the
    load's device copy itself; over the model computing in fp32, which decodes from another, from a copy
    placed anew at fp32 from the saved weights, each leaf split on the load's mesh and layout as the load's
    copy is (train 1565's review, F1: the copy over another model was placed from the saved weights on the
    default device), and the saved weights, computing as they do (`assert_held_alike`: train 1578, a task
    over host weights held a plain stack's groups apart where a load's copy packs them)."""
    import dataclasses

    from dew.inference import TextGeneration
    from dew.training import Layout, MeshSpec

    fitted(CausalTransformer(**WIDE), tmp_path / 'run')
    task = TextGeneration.from_run(str(tmp_path / 'run'), ema=False, mesh=MeshSpec(fsdp=2),
                                   layout=Layout(min_shard=1))
    loaded = dict(jax.tree_util.tree_leaves_with_path(task.placed))
    assert any(not leaf.sharding.is_fully_replicated for leaf in loaded.values())
    scaled = dataclasses.replace(task, model=task.model.clone(logits_scaling=0.5))
    assert scaled.variables is task.variables and scaled.placed is task.placed
    wide = dataclasses.replace(task, model=task.model.clone(dtype="float32"))
    recast = dict(jax.tree_util.tree_leaves_with_path(wide.placed))
    assert recast.keys() == loaded.keys()
    floating = {leaf.dtype for leaf in recast.values() if jnp.issubdtype(leaf.dtype, jnp.floating)}
    assert floating == {jnp.dtype("float32")}
    for path, leaf in recast.items():
        assert leaf.sharding.is_equivalent_to(loaded[path].sharding, leaf.ndim), jax.tree_util.keystr(path)
    assert_held_alike(wide.model, wide.placed, task.variables, "a load's copy recast to fp32")


THIRDS = {**WIDE, 'emb_features': 24, 'mlp_features': 48, 'max_seq_len': 64}
"""A bf16 decoder whose widths three devices split, stored in fp32 by its fit, as long as a server's slot."""


@attending("xla")
@pytest.mark.mesh(devices=3)
def test_a_loaded_task_recast_after_its_step_is_pruned_serves_on_its_loads_mesh(tmp_path):
    """A bf16 run stored in fp32, loaded as a task over three devices that split its weights, its step then
    pruned by its run's next one (`Keep(latest=1)`), then held over the model computing in fp32: it names
    the load's mesh before it places anything, and a server built from it, before its device copy was
    read, serves a copy placed anew at fp32 from the saved weights it holds, on that mesh, each leaf placed
    as the load's copy is (train 1569's review of #5037: the copy was placed by reopening the pruned step,
    and the task named no mesh until it was), and the saved weights, computing as they do
    (`assert_held_alike`)."""
    import dataclasses

    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.training import Layout, MeshSpec

    model = CausalTransformer(**THIRDS)
    fitted(model, tmp_path / 'run', keep=Keep(latest=1))
    mesh = MeshSpec(fsdp=3).build(jax.devices()[:3])
    task = TextGeneration.from_run(str(tmp_path / 'run'), ema=False, mesh=mesh,
                                   layout=Layout(min_shard=1, tolerance=1.0))
    loaded = dict(jax.tree_util.tree_leaves_with_path(task.placed))
    assert any(not leaf.sharding.is_fully_replicated for leaf in loaded.values())
    state = fitted(model, tmp_path / 'run', steps=2, keep=Keep(latest=1))
    with Checkpoints(str(tmp_path / 'run')) as kept:
        assert [held.step for held in kept.kept()] == [int(state.step)]
    recast = dataclasses.replace(task, model=task.model.clone(dtype="float32"))
    assert recast.mesh == mesh
    server = Server.from_task(recast, slots=3, capacity=64, admission=3)
    weights = jax.tree.leaves(server.variables)
    floating = {leaf.dtype for leaf in weights if jnp.issubdtype(leaf.dtype, jnp.floating)}
    assert floating == {jnp.dtype("float32")}
    assert all(leaf.sharding.device_set == set(mesh.devices.flat) for leaf in weights)
    served = dict(jax.tree_util.tree_leaves_with_path(recast.placed))
    assert served.keys() == loaded.keys()
    for path, leaf in served.items():
        assert leaf.sharding.is_equivalent_to(loaded[path].sharding, leaf.ndim), jax.tree_util.keystr(path)
    assert_held_alike(recast.model, recast.placed, task.variables, "a pruned load's copy recast to fp32")


@attending("xla")
@pytest.mark.mesh(devices=2)
def test_a_run_read_at_a_float8_storage_places_each_parameter_rounded_to_it(tmp_path):
    """A run read at a float8 parameter storage given as a dtype (`jnp.float8_e4m3fn`, a storage no config
    names), placed on a mesh: read straight onto its placement and placed from its saved weights read onto
    the host (`Checkpoints.placed`, each leaf cast as it is placed), each floating parameter is the trained
    one rounded to that storage, its head's bias at fp32 as `checkpoint_dtype` holds it, each other leaf as
    stored, both reads alike, leaf for leaf and placement for placement (train 1565's review, F2: a storage
    given as a dtype was refused for naming none)."""
    from dew.inference.tasks import SavedRun
    from dew.training import Layout, MeshSpec

    biased = CausalTransformer(vocab_size=16, emb_features=16, num_layers=2, num_heads=2, mlp_features=32,
                               max_seq_len=16, head_bias=True)
    state = fitted(biased, tmp_path / 'run')
    run = SavedRun.pinned(str(tmp_path / 'run'))
    placement = {"mesh": MeshSpec(fsdp=2), "layout": Layout(min_shard=1)}
    read = run.variables(ema=False, param_dtype=jnp.float8_e4m3fn, **placement)
    with Checkpoints(str(tmp_path / 'run')) as checkpoints:
        placed = checkpoints.placed(run.step, run.variables(ema=False, on_host=True),
                                    param_dtype=jnp.float8_e4m3fn, **placement)
    trained = dict(jax.tree_util.tree_leaves_with_path(jax.device_get(state.variables)))
    held = dict(jax.tree_util.tree_leaves_with_path(read))
    assert held.keys() == trained.keys()
    rounded = [path for path in held if held[path].dtype == jnp.float8_e4m3fn]
    assert rounded and any(jax.tree_util.keystr(path).endswith("['head_bias']") for path in held)
    for path, leaf in held.items():
        expected = trained[path]
        if jax.tree_util.keystr(path).endswith("['head_bias']"):
            assert leaf.dtype == jnp.float32
        elif path in rounded:
            expected = expected.astype(jnp.float8_e4m3fn)
        else:
            assert leaf.dtype == expected.dtype, jax.tree_util.keystr(path)
        np.testing.assert_array_equal(np.asarray(leaf), expected, err_msg=jax.tree_util.keystr(path))
    for path, leaf in jax.tree_util.tree_leaves_with_path(placed):
        assert leaf.dtype == held[path].dtype, jax.tree_util.keystr(path)
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(held[path]),
                                      err_msg=jax.tree_util.keystr(path))
        assert leaf.sharding.is_equivalent_to(held[path].sharding, leaf.ndim), jax.tree_util.keystr(path)


def quantized_parts(task) -> dict[str, jax.Array]:
    """The leaves a quantization wrote of `task`'s weights, each a quantized array's part (its codes and its
    scales), by their paths."""
    leaves = jax.tree_util.tree_leaves_with_path(task.variables)
    return {jax.tree_util.keystr(path): leaf for path, leaf in leaves
            if any(isinstance(key, jax.tree_util.GetAttrKey) for key in path)}


def assert_quantized_alike(actual, expected) -> None:
    """`actual`'s quantized parts are `expected`'s, value for value, each placed as `expected`'s is."""
    held, wanted = quantized_parts(actual), quantized_parts(expected)
    assert wanted and held.keys() == wanted.keys()
    for path, values in wanted.items():
        np.testing.assert_array_equal(np.asarray(held[path]), np.asarray(values), err_msg=path)
        assert held[path].sharding.is_equivalent_to(values.sharding, values.ndim), path


@attending("xla")
@pytest.mark.parametrize("placement", [
    pytest.param({}, id="default device"),
    pytest.param({"mesh": "tensor"}, id="heads split on a mesh", marks=pytest.mark.mesh(devices=2))])
def test_a_run_stored_wider_than_it_decodes_quantizes_from_its_saved_weights(placement, tmp_path):
    """A bf16 run stored in fp32, loaded as a task, quantizes from its saved fp32 weights, each kernel and
    scale as a task over those weights, loaded alike, quantizes it, and each placed where that task's is:
    on the default device, and on a mesh that splits each attention projection's heads, which keeps its
    group unpacked on the devices (the first fix's review: its host reader packed the group the devices
    held apart, and the quantization found no kernel by the packed name)."""
    pytest.importorskip("qwix")
    from dew.inference import TextGeneration
    from dew.inference.tasks import SavedRun
    from dew.nn.projections import packed_owned, staged_owned
    from dew.quantization import Quantization
    from dew.training import Layout, MeshSpec

    wide = CausalTransformer(**WIDE)
    fitted(wide, tmp_path / 'run')
    placed = {"mesh": MeshSpec(tensor=2), "layout": Layout(min_shard=1)} if placement else {}
    task = TextGeneration.from_run(str(tmp_path / 'run'), ema=False, **placed)
    saved = SavedRun.pinned(str(tmp_path / 'run')).variables(ema=False, **placed)
    assert {leaf.dtype for leaf in jax.tree.leaves(saved)} == {jnp.dtype(jnp.float32)}
    spec = Quantization(dtype="int8", weight_only=True)
    expected = TextGeneration(wide, staged_owned(wide, packed_owned(wide, saved))).quantized(spec)
    assert_quantized_alike(task.quantized(spec), expected)


@attending("xla")
def test_a_loaded_task_quantizes_from_its_saved_weights_after_its_step_is_pruned(tmp_path):
    """A bf16 run stored in fp32, loaded as a task, quantizes from the saved weights it holds once its
    run's retention has removed the step it loaded (the first fix's review: the task read them again from
    that step, which its run's next step pruned under `Keep(latest=1)`)."""
    pytest.importorskip("qwix")
    from dew.inference import TextGeneration
    from dew.inference.tasks import SavedRun
    from dew.nn.projections import packed_owned, staged_owned
    from dew.quantization import Quantization

    wide = CausalTransformer(**WIDE)
    fitted(wide, tmp_path / 'run', keep=Keep(latest=1))
    task = TextGeneration.from_run(str(tmp_path / 'run'), ema=False)
    saved = SavedRun.pinned(str(tmp_path / 'run')).variables(ema=False)
    state = fitted(wide, tmp_path / 'run', steps=2, keep=Keep(latest=1))
    with Checkpoints(str(tmp_path / 'run')) as kept:
        assert [held.step for held in kept.kept()] == [int(state.step)]
    spec = Quantization(dtype="int8", weight_only=True)
    expected = TextGeneration(wide, staged_owned(wide, packed_owned(wide, saved))).quantized(spec)
    assert_quantized_alike(task.quantized(spec), expected)


@attending("xla")
def test_a_run_loaded_at_a_narrower_storage_keeps_its_head_bias_wide(tmp_path):
    """A run loaded at a parameter storage narrower than fp32 holds its head's bias at fp32, as a source's
    load does (`checkpoint_dtype`), its other parameters at the storage asked: the restore types each leaf
    by that one rule (`dew.interop.weights.Storage`), where it read every parameter at the storage asked."""
    from dew.inference import TextGeneration
    from dew.nn.projections import model_tree

    biased = CausalTransformer(vocab_size=16, emb_features=16, num_layers=2, num_heads=2, mlp_features=32,
                               max_seq_len=16, head_bias=True)
    state = fitted(biased, tmp_path / 'run')
    task = TextGeneration.from_run(str(tmp_path / 'run'), ema=False, param_dtype="bfloat16")
    trained = dict(jax.tree_util.tree_leaves_with_path(jax.device_get(state.variables)))
    held = dict(jax.tree_util.tree_leaves_with_path(
        jax.device_get(model_tree(task.model, task.variables)["params"])))
    biases = [path for path in held if jax.tree_util.keystr(path).endswith("['head_bias']")]
    assert biases
    for path, leaf in held.items():
        if path in biases:
            assert leaf.dtype == jnp.float32
            np.testing.assert_array_equal(leaf, trained[(jax.tree_util.DictKey("params"), *path)])
        else:
            assert leaf.dtype == jnp.bfloat16, jax.tree_util.keystr(path)


def ppo_batch(objective, trainer: Trainer, count: int) -> dict:
    """A PPO batch of `count` rows for `objective` (`PPOObjective`), one packed chain a row, its last id
    sampled, its old and behavior log probabilities, old values and returns `trainer`'s first state's."""
    from dew.batch import part

    ids = np.tile(np.asarray([[1, 2, 3]], np.int32), (count, 1))
    mask = np.tile(np.asarray([[0, 0, 1]], np.float32), (count, 1))
    batch = {"input_ids": ids, "text_segment_ids": np.ones_like(ids),
             "text_positions": np.tile(np.arange(3, dtype=np.int32), (count, 1)),
             "response_mask": mask, "advantages": mask}
    before = trainer.initial_state()
    policy = part(before.variables, "policy")
    batch["old_log_probs"] = np.asarray(objective.actor.packed_log_probs(policy, batch))
    batch["behavior_log_probs"] = batch["old_log_probs"]
    values = np.asarray(objective.values(before.variables, batch))
    batch.update(old_values=values, returns=values + mask)
    return batch


@attending("xla")
@pytest.mark.parametrize("kind", ["dpo", "ppo"])
def test_an_adapted_policy_run_loads_and_saves_the_policy_it_trained(kind, tmp_path):
    """A LoRA run of an objective whose average is its frozen reference
    (DPO), or that nests the policy beside a critic (PPO), loads the policy
    it trained: the adapters `Adapter.from_run` and `Pretrained.from_run`
    rebuild write the files the trained adapter writes, byte for byte, and
    the loaded task and bundle hold the base draw bitwise under `frozen`
    and compute what the trained policy computes."""
    from dew.batch import FROZEN, part
    from dew.inference import TextGeneration
    from dew.interop import Pretrained
    from dew.lora import Adapter, LoRA
    from dew.objectives.rl import DPOObjective, PPOObjective, ValueHead

    base = model()
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(
        base, nn.unbox(base.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32))), key=1)
    count = max(2, jax.device_count())
    if kind == "dpo":
        objective = DPOObjective(adapter.model, seq_len=2, variables=adapter.variables)
        from dew.data.preferences import pair_windows

        pairs = np.tile(np.asarray([[[1, 2, 3], [1, 2, 4]]], np.int32), (count, 1, 1))
        batch = pair_windows(pairs, np.ones_like(pairs), count=count)
    else:
        objective = PPOObjective(adapter.model, seq_len=2, critic=ValueHead(base.clone()), beta=0.1,
                                 variables=adapter.variables)
    trainer = Trainer(objective, optax.sgd(1.0), key=0)
    if kind == "ppo":
        batch = ppo_batch(objective, trainer, count)
    data = Loader(train=lambda partition: iter([batch, batch]), val=None, records=2 * count, batch=count)
    state = trainer.fit(data, steps=2, log_every=100, checkpoint_every=None)
    checkpoints = Checkpoints(str(tmp_path / "run"))
    checkpoints.save(int(state.step), state, None, artifact=objective.inference_record())
    checkpoints.wait()
    trained = part(state.variables, "policy") if kind == "ppo" else state.variables
    assert any(np.abs(np.asarray(leaf)).max() > 0 for path, leaf in jax.tree_util.tree_leaves_with_path(
        trained["params"]) if "lora_B" in jax.tree_util.keystr(path))
    adapter.save(trained, tmp_path / "in-process")
    rebuilt = Adapter.from_run(tmp_path / "run")
    rebuilt.save(rebuilt.variables, tmp_path / "from-run")
    bundle = Pretrained.from_run(tmp_path / "run")
    assert bundle.adapter is not None
    bundle.adapter.save(bundle.variables, tmp_path / "bundle")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        written = (tmp_path / "in-process" / name).read_bytes()
        assert (tmp_path / "from-run" / name).read_bytes() == written
        assert (tmp_path / "bundle" / name).read_bytes() == written
    tokens = jnp.arange(1, 9)[None, :]
    expected = np.asarray(adapter.model.apply(trained, tokens))
    task = TextGeneration.from_run(str(tmp_path / "run"))
    for loaded in (rebuilt, bundle):
        for got, want in zip(jax.tree.leaves(loaded.variables[FROZEN]),
                             jax.tree.leaves(adapter.variables[FROZEN]), strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    # The task folds `frozen` back into `params` as it binds.
    for loaded in (rebuilt, bundle, task):
        np.testing.assert_array_equal(np.asarray(loaded.model.apply(loaded.variables, tokens)), expected)


def assert_placed_as(copy, read, label: str) -> None:
    """`copy`, a task's device copy, holds each leaf as `read`, another's, does: its path, dtype and value,
    and its sharding over the same devices."""
    held = dict(jax.tree_util.tree_leaves_with_path(copy))
    expected = dict(jax.tree_util.tree_leaves_with_path(read))
    assert held.keys() == expected.keys(), label
    for path, leaf in held.items():
        name = f"{label}: {jax.tree_util.keystr(path)}"
        assert leaf.dtype == expected[path].dtype, name
        assert leaf.sharding.is_equivalent_to(expected[path].sharding, leaf.ndim), name
        np.testing.assert_array_equal(jax.device_get(leaf), jax.device_get(expected[path]), err_msg=name)


@attending("xla")
@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axis", ["tensor", "fsdp"])
def test_a_policy_saved_beside_its_critic_loads_where_a_direct_read_places_it(axis, tmp_path):
    """A bf16 LoRA policy trained by PPO beside its critic, stored in fp32 at the run's own paths
    (`params/policy/...`, its base under `frozen/policy/...`), loaded as a task on a mesh whose `axis`
    splits its weights: the device copy it places from its saved weights read onto the host (a run stored
    wider than it decodes) holds each leaf as a direct read at the storage it decodes from places it
    (`param_dtype=bfloat16`, read straight onto the devices), dtype, value and sharding, the tensor axis
    splitting the policy by the axes its run boxed and the fsdp axis, under a layout that keeps a frozen
    base whole (`Layout.frozen_whole`), splitting its factors and keeping its base whole; and so does the
    copy placed again from those host weights over the model computing in fp32 (`_Held.over`), against a
    direct read at fp32 (row 15075: both were placed by the policy's own paths, `params/...`, which miss
    its run's boxed axes, so the shape heuristic placed them, the tensor axis replicating the policy and the
    fsdp axis splitting its frozen base, merged into its parameters)."""
    import dataclasses

    from dew.inference import TextGeneration
    from dew.lora import LoRA
    from dew.objectives.rl import PPOObjective, ValueHead
    from dew.training import Layout, MeshSpec

    base = CausalTransformer(**WIDE)
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(
        base, nn.unbox(base.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32))), key=1)
    objective = PPOObjective(adapter.model, seq_len=2, critic=ValueHead(base.clone()), beta=0.1,
                             variables=adapter.variables)
    count = max(2, jax.device_count())
    checkpoints = Checkpoints(str(tmp_path / "run"))
    trainer = Trainer(objective, optax.sgd(1.0), key=0, checkpoints=checkpoints)
    batch = ppo_batch(objective, trainer, count)
    trainer.fit(Loader(train=lambda partition: iter([batch]), val=None, records=count, batch=count), steps=1,
                log_every=100, checkpoint_every=1)
    checkpoints.close()
    run = str(tmp_path / "run")
    placement = {"mesh": MeshSpec(**{axis: 2}),
                 "layout": Layout(min_shard=1, tolerance=1.0, frozen_whole=axis == "fsdp")}
    task = TextGeneration.from_run(run, ema=False, **placement)
    assert all(isinstance(leaf, np.ndarray) for leaf in jax.tree.leaves(task.variables))
    direct = TextGeneration.from_run(run, ema=False, param_dtype=jnp.bfloat16, **placement)
    read = dict(jax.tree_util.tree_leaves_with_path(direct.placed))
    assert any(not leaf.sharding.is_fully_replicated for leaf in read.values())
    if axis == "fsdp":
        # The base whole on every device, its factors (which train) split.
        factor = {path: "lora_" in jax.tree_util.keystr(path)
                  for path, leaf in read.items() if leaf.ndim == 2}
        assert all(read[path].sharding.is_fully_replicated for path, lora in factor.items() if not lora)
        assert any(not read[path].sharding.is_fully_replicated for path, lora in factor.items() if lora)
    assert_placed_as(task.placed, direct.placed, "the load's copy")
    recast = dataclasses.replace(task, model=task.model.clone(dtype="float32"))
    assert recast.variables is task.variables
    wide = TextGeneration.from_run(run, ema=False, dtype="float32", **placement)
    assert_placed_as(recast.placed, wide.placed, "its copy over the model at fp32")


class TinyDenoiser(flax.linen.Module):
    features: int = 8

    @flax.linen.compact
    def __call__(self, x, temb, textcontext=None, train=False):
        hidden = flax.linen.Dense(self.features, name="hidden")(x)
        return x + flax.linen.Dense(x.shape[-1], name="out")(flax.linen.gelu(hidden))


def test_an_adapted_denoiser_run_loads_what_it_trained(tmp_path):
    from dew import Field, InputSpec
    from dew.diffusion.presets import Flow
    from dew.inference import TextToImage
    from dew.lora import LoRA
    from dew.objectives.diffusion import DiffusionObjective

    base = TinyDenoiser()
    sample = jnp.zeros((1, 4, 4, 3))
    adapter = LoRA(rank=2, modules=("hidden", "out")).apply(
        base, nn.unbox(base.init(jax.random.key(0), sample, jnp.zeros((1,)))), key=1)
    objective = DiffusionObjective(adapter.model, Flow(), InputSpec(Field("image", (4, 4, 3))),
                                   guidance=None, steps=2, ema_decay=None,
                                   variables={**adapter.variables, "encoders": {}})
    rows = [{"image": np.full((4, 4, 3), 200, np.uint8)} for _ in range(8)]
    data = compile(Pipeline(Memory(grain.MapDataset.source(rows))).repeat().batch(8), read="indexed",
        loading=Loading(workers=0))
    checkpoints = Checkpoints(str(tmp_path / 'run'))
    state = Trainer(objective, optax.sgd(1.0), key=0, checkpoints=checkpoints).fit(
        data, steps=2, checkpoint_every=1)
    checkpoints.wait()
    (adapter_record,) = checkpoints.artifact()['model']['wrappers']
    assert sorted(adapter_record['fields']['targets']) == ['params/hidden', 'params/out']
    pipe = TextToImage.from_run(str(tmp_path / 'run'), ema=False)
    x, t = jax.random.normal(jax.random.key(2), (2, 4, 4, 3)), jnp.zeros((2,))
    np.testing.assert_array_equal(np.asarray(pipe.model.apply(pipe.variables, x, t)),
                                  np.asarray(objective.model.apply(state.variables, x, t)))


@attending("xla")
@pytest.mark.parametrize("kind", ["text", "masked", "block"])
def test_a_hub_run_loads_as_its_task_at_the_requested_snapshot(tmp_path, monkeypatch, kind):
    """`dew.pipeline`, the one loader of a run published to the Hub, pulls it at the revision asked for and
    loads it as the task its objective declares, each token task's alike."""
    import huggingface_hub
    from flax.core import freeze

    from dew.diffusion.discrete import MDLM
    from dew.inference import BlockGeneration, MaskedGeneration, TextGeneration
    from dew.nn.diffusion_gemma import DiffusionGemma
    from dew.objectives.diffusion import BlockDiffusionObjective, MaskedDiffusionObjective

    if kind == "text":
        objective, task_type = LMObjective(model(), 8, ema_decay=None), TextGeneration
    elif kind == "masked":
        masked = model().clone(causal=False, mask_token_id=0, qk_norm=False)
        objective, task_type = MaskedDiffusionObjective(masked, MDLM(mask_id=0)(), 8,
                                                       ema_decay=None), MaskedGeneration
    else:
        block = DiffusionGemma(model().clone(layer_scalar="frozen"), canvas_length=4)
        objective = BlockDiffusionObjective(block, prompt_length=4)
        task_type = BlockGeneration
    original = nn.unbox(objective.init(jax.random.key(0)))
    selected = jax.tree.map(lambda leaf: leaf + 2 if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf,
                           original)
    zero = jnp.asarray(0, jnp.int32)
    for name, variables in (("main", original), ("pinned", selected)):
        state = TrainState(step=zero, microstep=zero, updates=zero, variables=variables,
                           opt_state=(), ema=None, key=jax.random.key(0), scale=None,
                           window_size=jnp.asarray(1, jnp.int32))
        checkpoints = Checkpoints(str(tmp_path / name))
        checkpoints.save(0, state, None, artifact=objective.inference_record())
        checkpoints.wait()
    def downloaded(repo_id, revision=None, allow_patterns=None):
        return str(tmp_path / ("main" if revision is None else {"pinned": "pinned"}[revision]))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", downloaded)
    task = dew.pipeline("user/published-model", revision="pinned", ema=False)
    assert isinstance(task, task_type)
    # A loaded task holds its serving layout (projections packed); its canonical tree is the snapshot.
    restored = unpacked(task.model, task.variables)
    assert jax.tree.structure(restored) == jax.tree.structure(freeze(selected))
    for actual, expected in zip(jax.tree.leaves(restored), jax.tree.leaves(selected), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_builtin_process_records_preserve_noise_prediction_and_weights():
    from dew.diffusion.presets import EDM, Cosine, Flow
    for preset in (EDM(regime='pixel'), Flow(), Cosine()):
        original = preset()
        rebuilt = from_record(Process, to_record(original, Process))
        time = jnp.linspace(.01, .99, 16)
        np.testing.assert_array_equal(original.schedule.rates(time)[0], rebuilt.schedule.rates(time)[0])
        np.testing.assert_array_equal(original.schedule.rates(time)[1], rebuilt.schedule.rates(time)[1])
        np.testing.assert_array_equal(original.weight(time), rebuilt.weight(time))
        rates = original.schedule.rates(time)
        clean, noise = jnp.ones((16, 1)), jnp.full((16, 1), .2)
        np.testing.assert_array_equal(original.prediction.get_target(clean, noise, rates),
                                      rebuilt.prediction.get_target(clean, noise, rates))
        np.testing.assert_array_equal(original.prediction.get_input_scale(rates),
                                      rebuilt.prediction.get_input_scale(rates))


def test_builtin_autoencoder_record_uses_the_saved_parameters():
    from dew.nn.autoencoders import AutoEncoder, AutoencoderKL, StableDiffusionVAE
    image = jnp.ones((1, 8, 8, 3))
    module = AutoencoderKL(channels=(4,), latent_channels=2, blocks_per_level=1, norm_groups=1,
                           dtype=jnp.float32)
    variables = nn.unbox(module.init(jax.random.key(0), image))
    original = StableDiffusionVAE(model=module, params=variables['params'], dtype=jnp.float32)
    rebuilt = AutoEncoder.bound(to_record(original, AutoEncoder), params=original.params)
    np.testing.assert_array_equal(original.encode(original.params, image),
                                  rebuilt.encode(rebuilt.params, image))
    latent = original.encode(original.params, image)
    np.testing.assert_array_equal(original.decode(original.params, latent),
                                  rebuilt.decode(rebuilt.params, latent))


def process_components():

    classes = [getattr(schedules, name) for name in schedules.__all__]
    classes += [value for name, value in vars(transforms).items()
                if not name.startswith('_') and inspect.isclass(value)
                and value.__module__ == transforms.__name__]
    return [cls for cls in classes if inspect.isclass(cls) and not inspect.isabstract(cls)
            and cls.__name__ != 'Weighting']


@pytest.mark.parametrize('component', process_components(), ids=lambda cls: cls.__name__)
def test_every_builtin_process_component_round_trips_nondefaults(component):

    arguments = {}
    for name, parameter in inspect.signature(component).parameters.items():
        default = parameter.default
        if name == 'betas':
            value = np.linspace(.003, .03, 37, dtype=np.float32)
        elif name == 'inner':
            value = transforms.DirectPredictionTransform(normalize_input=True)
        elif name == 'timesteps':
            value = 37
        elif name == 'gamma':
            value = 3.7
        elif name == 'threshold':
            value = (.7, 1.8)
        elif name == 'density':
            value = 'mode'
        elif default is None:
            value = 1.3
        elif isinstance(default, bool):
            value = not default
        elif isinstance(default, (int, float)):
            value = default * .8 if default else .2
        else:
            raise AssertionError(f'uncovered constructor parameter: {component.__name__}.{name}')
        arguments[name] = value
    value = component(**arguments)
    schedule = schedules.FlowMatchingScheduler(shift=1.7)
    prediction = transforms.DirectPredictionTransform()
    if isinstance(value, schedules.NoiseScheduler):
        schedule = value
    elif isinstance(value, transforms.PredictionTransform):
        prediction = value
    weighting = value if isinstance(value, (transforms.ScheduleWeighting, transforms.MinSNR,
                                            transforms.VelocityLoss)) else transforms.ScheduleWeighting()
    original = Process(schedule=schedule, prediction=prediction, weighting=weighting)
    rebuilt = from_record(Process, to_record(original, Process))
    time = jnp.linspace(.01, .99, 16)
    for method in ('rates', 'weight', 'model_time'):
        left, right = getattr(original.schedule, method)(time), getattr(rebuilt.schedule, method)(time)
        jax.tree.map(np.testing.assert_array_equal, left, right)
    key = jax.random.key(3)
    np.testing.assert_array_equal(original.schedule.sample_t(key, 16), rebuilt.schedule.sample_t(key, 16))
    rates = original.schedule.rates(time)
    clean, noise = jnp.ones(16), jnp.full(16, .25)
    jax.tree.map(np.testing.assert_array_equal,
                 original.prediction.forward_diffusion(clean, noise, rates),
                 rebuilt.prediction.forward_diffusion(clean, noise, rates))
    np.testing.assert_array_equal(original.prediction.pred_transform(clean, noise, rates, time),
                                  rebuilt.prediction.pred_transform(clean, noise, rates, time))
    np.testing.assert_array_equal(original.weight(time), rebuilt.weight(time))
    if type(original.prediction) is not transforms.PredictionTransform:
        jax.tree.map(np.testing.assert_array_equal,
                     original.prediction.backward_diffusion(clean, noise, rates),
                     rebuilt.prediction.backward_diffusion(clean, noise, rates))
