"""Python training saves the model/task declaration with its own checkpoint."""
from pathlib import Path

import grain.python as grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from model_support import attending

from dew.batch import Variables
from dew.checkpoints import Checkpoints
from dew.data import Loading, Memory
from dew.data.compile import compile
from dew.data.dataset import Loader
from dew.data.pipeline import Pipeline
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels import generation
from dew.objectives.lm import LMObjective
from dew.state import TrainState
from dew.training import Keep, Trainer


def model():
    return CausalTransformer(vocab_size=16, emb_features=16, num_layers=1, num_heads=2,
                             mlp_features=32, max_seq_len=16, dtype='float32')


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


def test_a_saved_adapter_stating_its_trained_tensors_paths_joined_reads_back_as_the_adapter():
    """A run's model record written when its adapter's whole-trained tensors each stated its paths `/`-joined
    (`_records._adapter`) reads back as the adapter it states where a loader reads the run (`saved_model`)
    and where a resume compares it with its own record (`differing_records`): one adapter, no change
    (row 21898)."""
    from dew.inference.tasks import saved_model
    from dew.interop.streaming import WeightLayout
    from dew.lora import LoRA
    from dew.registry import ModelConfig, to_record
    from dew.training.startup import differing_records

    base = model()
    adapter = LoRA(rank=2, modules=("q_proj",)).apply(
        base, nn.unbox(base.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32))), key=1)
    head = WeightLayout("lm_head.weight", (("params", "lm_head", "kernel"),), (16, 16), (1, 0))
    record = ModelConfig.from_model(adapter.model).record()
    [wrapper] = record["wrappers"]
    current = to_record(head, WeightLayout)
    assert isinstance(wrapper, dict) and isinstance(wrapper["fields"], dict) and isinstance(current, dict)
    paths = current["paths"]
    assert isinstance(paths, list)
    earlier = {**{key: value for key, value in current.items() if key != "name"},
               "paths": ["/".join(map(str, path)) for path in paths if isinstance(path, list)]}

    def trained(entry: dict) -> dict:
        fields = {**wrapper["fields"], "trained": {head.name: entry}}
        return {**record, "wrappers": [{**wrapper, "fields": fields}]}

    saved, now = trained(earlier), trained(current)
    assert saved_model({"model": saved}, None).record() == saved_model({"model": now}, None).record()
    assert not differing_records({"model": saved}, {"model": now}, None, None)


def fitted(model: CausalTransformer, directory: Path, *, steps: int = 1, keep: Keep | None = None,
           variables: Variables | None = None) -> TrainState:
    """`model` fitted to `steps` by plain LM training on token rows from `variables`, its own draw by default,
    resumed from the run in `directory` where one is there, each step's checkpoint saved there, kept as `keep`
    keeps them, the steps it no longer keeps deleted by its return (`Checkpoints.close`; `wait` leaves their
    deletion running)."""
    objective = LMObjective(model, seq_len=8, ema_decay=None, variables=variables)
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


def runs_of(params) -> set[str]:
    """The layers and runs of layers `params`, a task's, hold, by name."""
    return {name for name in (*params, *params.get("stages", {})) if name.startswith("layers_")}


def assert_serves_as_apart(task, apart) -> None:
    """`task`, a load that stacked its runs, draws what `apart`, the same weights on their layers, does: in a
    generation, and in a server, which keeps its weights in the runs it opened with, each where it lay, and a
    cache entry a run, when it is handed weights on their layers."""
    from dew.inference.serving import Server
    from dew.nn.projections import unpacked

    prompts = [[1, 2, 3], [4, 5, 6]]
    with generation.chosen(layer_scan="plain"):
        want = apart(prompts, 4, key=0).host().tokens
    np.testing.assert_array_equal(task(prompts, 4, key=0).host().tokens, want)
    server = Server.from_task(task, slots=8, capacity=16)
    opened = jax.tree.map(lambda leaf: leaf.sharding, server.variables)

    def drawn() -> list[np.ndarray]:
        tickets = [server.submit(prompt, 4, key=0) for prompt in prompts]
        server.run()
        return [ticket.result().host().tokens for ticket in tickets]

    served = drawn()
    server.reload(unpacked(apart.model, apart.placed))
    assert jax.tree.map(lambda leaf: leaf.sharding, server.variables) == opened
    for again, tokens in zip(drawn(), served, strict=True):
        np.testing.assert_array_equal(again, tokens)
    cache = task.model.bind(task.placed).cache_spec(1)
    assert {name for name in cache if name.startswith("layers_")} == runs_of(task.placed["params"])


@attending("xla")
@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("trained, saved", [
    (("layers_1",), None), (("layers_1",), "bfloat16"), (("layers_1", "mlp", "down_proj"), None)],
    ids=["a layer, saved wider", "a layer, saved as served", "a projection, saved wider"])
def test_a_partly_frozen_runs_like_layers_stack_where_they_lie_alike(trained, saved, tmp_path):
    """Four like layers of which a run trained the second alone, whole or a projection of it, loaded under a
    layout that splits what trains and keeps what is frozen whole (`Layout.frozen_whole`): the last two stack
    and the first two, which lie apart, stay so, in the store, in each step, in an uncached forward and
    through a reload, and they draw what every layer apart draws, read onto the devices at once or by way of
    the host. One run of all four, which their shapes alone make, has no one placement, and the load was
    refused (row 20398)."""
    from dew.batch import freeze
    from dew.inference import TextGeneration
    from dew.nn.programs import equations
    from dew.training import Layout, MeshSpec

    model = CausalTransformer(**{**WIDE, 'num_layers': 4})
    drawn = nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32)))
    fitted(model, tmp_path / 'run', variables=freeze(drawn, lambda path: path[1:1 + len(trained)] == trained))

    def loaded() -> TextGeneration:
        return TextGeneration.from_run(str(tmp_path / 'run'), ema=False, param_dtype=saved,
                                       mesh=MeshSpec(fsdp=2),
                                       layout=Layout(min_shard=1, tolerance=1.0, frozen_whole=True))

    task = loaded()
    with generation.chosen(layer_scan="plain"):
        apart = loaded()
        assert runs_of(apart.placed["params"]) == {f"layers_{index}" for index in range(4)}
    params = task.placed["params"]
    assert runs_of(params) == {"layers_0", "layers_1", "layers_2_3"}
    whole = [all(leaf.sharding.is_fully_replicated for leaf in jax.tree.leaves(tree))
             for tree in (params["layers_0"], params["layers_1"], params["stages"])]
    assert whole == [True, False, True]
    program = jax.make_jaxpr(task.model.apply)(task.placed, jnp.ones((1, 4), jnp.int32))
    scans = [each for each in equations(program.jaxpr) if each.primitive is jax.lax.scan_p]
    assert [scan.params["length"] for scan in scans] == [2]
    assert_serves_as_apart(task, apart)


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
