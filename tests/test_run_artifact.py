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
from dew.nn.backbones.decoder_stack import Loop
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



@pytest.fixture(scope="module")
@attending("xla")
def four_layers(tmp_path_factory) -> Path:
    """A run of `WIDE` over four like layers fitted a step (`fitted`), saved once for every load of it here:
    each reads it as saved, none writes it."""
    directory = tmp_path_factory.mktemp("four-layers") / "run"
    fitted(CausalTransformer(**{**WIDE, 'num_layers': 4}), directory)
    return directory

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
def test_a_wider_rebind_decodes_packed_weights_at_the_current_storage(tmp_path):
    """A projection loaded onto the device or kept beside a wide host copy must preserve
    every scale bit when the task later runs in float32."""
    import dataclasses

    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.interop.drawn import initialized
    from dew.nn.kernels.formats import NvFp4
    from dew.nn.projections import model_tree
    from dew.quantization import QUANTIZATION, Quantization, packed_values

    decoder = CausalTransformer(**{**WIDE, "num_layers": 1, "mlp_features": 128, "mlp": "swiglu",
                                   "max_seq_len": 64})
    inputs = initialized(decoder, jax.random.key(9))
    packed = NvFp4.quantized(inputs["params"]["layers_0"]["mlp"].pop("down_proj")["kernel"])
    inputs[QUANTIZATION] = {"layers_0": {"mlp": {"down_proj": {"kernel": packed}}}}
    objective = LMObjective(decoder, 8, variables=inputs, ema_decay=None)
    state = Trainer(objective, optax.sgd(0.1), key=0).place()[0]
    directory = str(tmp_path / "packed")
    with Checkpoints(directory) as checkpoints:
        checkpoints.save(1, state, artifact=objective.inference_record())
    host = TextGeneration.from_run(directory, ema=False, param_dtype="float32")
    device = TextGeneration.from_run(directory, ema=False, param_dtype="bfloat16")
    direct = TextGeneration.from_run(directory, ema=False, dtype="float32")
    expected = np.asarray(packed_values(packed))
    rebound = [dataclasses.replace(t, model=t.model.clone(dtype="float32")) for t in (host, device)]
    for task in (direct, *rebound):
        tree = model_tree(task.model, task.placed)
        kernel = tree["params"]["layers_0"]["mlp"]["down_proj"]["kernel"]
        assert kernel.dtype == expected.dtype
        np.testing.assert_array_equal(kernel, expected)
    policy = TextGeneration(decoder.clone(dtype="float32"), inputs)
    server = Server.from_task(policy, slots=1, capacity=64)
    server.release()
    server.reload(policy.served)
    ticket = server.submit([1, 2], 1, key=0)
    server.run()
    assert len(ticket.tokens) == 1
    spec = Quantization(weight_only=True, patterns=(".*down_proj",))
    expected = direct.quantized(spec).placed["params"]["layers_0"]["mlp"]["down_proj"]
    for task in rebound:
        actual = task.quantized(spec).placed["params"]["layers_0"]["mlp"]["down_proj"]
        jax.tree.map(np.testing.assert_array_equal, actual, expected)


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


@attending("xla")
@pytest.mark.parametrize("saved", [None, "bfloat16"], ids=["saved wider", "saved as served"])
def test_a_loads_weights_lie_as_the_layer_scan_its_run_or_its_caller_names_reads_them(saved, four_layers):
    """A run of four like layers, held on the host in fp32 beside the bf16 its task serves, or in that alone.
    Its record pinning the layer scan or none, the load stacks its run, the one copy its calls read, unless
    the caller names separate calls: the pins were attached once the weights lay apart, and each step stacked
    them (row 20000). What a call reads lies as that call reads it whichever call came first, of the task or
    of one over its weights whose decoder loops the middle two: stacked, and apart where its caller names
    separate calls over host weights. Weights the devices alone hold stay in their one stacked copy, which
    serves both. The first call's layout served them all (row 20001)."""
    import dataclasses

    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.inference.tasks import SavedRun

    run = SavedRun.pinned(str(four_layers))
    pinning = dataclasses.replace(run, record={**run.record, "kernels": {"layer_scan": "scanned"}})

    def loaded(run: SavedRun) -> TextGeneration:
        return run.formed(lambda: TextGeneration.from_saved(run, ema=False, param_dtype=saved))

    def stacked(variables) -> bool:
        return "stages" in variables["params"]

    for stored in (pinning, run):
        task = loaded(stored)
        assert stacked(task.placed) and (saved is None or task.placed is task.variables)
        with generation.chosen(layer_scan="plain"):
            assert not stacked(loaded(stored).placed)
    whole, whole_apart, looped, looped_apart = calls = [
        (loops, apart) for loops in (False, True) for apart in (False, True)]
    for order in (calls, calls[::-1], [looped, whole_apart, whole, looped_apart]):
        task = loaded(run)
        loop = dataclasses.replace(task, model=task.model.clone(loop=Loop(2, layers=(1, 3), step_norm=False)))
        read = {}
        for loops, apart in order:
            with generation.chosen(**({"layer_scan": "plain"} if apart else {})):
                read[loops, apart] = (loop if loops else task).placed
        assert [stacked(read[call]) for call in calls] == [True, saved is not None] * 2, order
        assert (read[looped] is read[looped_apart]) == (saved is not None)
    assert stacked(Server.from_task(task, slots=8, capacity=16).variables)
    assert task.placed is read[whole]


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


@attending("xla")
@pytest.mark.mesh(devices=2)
def test_a_load_held_over_another_model_shares_its_copy_only_where_both_stack_its_layers_alike(tmp_path):
    """Four like layers of which a run trained the first alone, two a run at most, loaded wider than they
    decode under a layout that splits what trains: the device copy stacks layers 1 and 2. Over a decoder whose
    loop ends between those two, which on the host stacks the layers the load's own does, the task places a
    copy of its own runs and draws what its layers apart do; and tasks of another count of passes, made before
    either placed it, share that copy."""
    import dataclasses

    from dew.batch import freeze
    from dew.inference import TextGeneration
    from dew.training import Layout, MeshSpec

    model = CausalTransformer(**{**WIDE, 'num_layers': 4, 'bank_layers': 2})
    drawn = nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32)))
    fitted(model, tmp_path / 'run', variables=freeze(drawn, lambda path: path[1] == "layers_0"))

    def looping(steps: int, task: TextGeneration) -> TextGeneration:
        return dataclasses.replace(task, model=task.model.clone(
            loop=Loop(steps, layers=(0, 2), step_norm=False)))

    def loaded() -> TextGeneration:
        return TextGeneration.from_run(str(tmp_path / 'run'), ema=False, mesh=MeshSpec(fsdp=2),
                                       layout=Layout(min_shard=1, tolerance=1.0, frozen_whole=True))

    task = loaded()
    assert runs_of(task.placed["params"]) == {"layers_0", "layers_1_2", "layers_3"}
    twice = looping(2, task)
    thrice = looping(3, twice)
    assert thrice.placed is twice.placed
    assert runs_of(twice.placed["params"]) == {"layers_0", "layers_1", "layers_2_3"}
    prompts = [[1, 2, 3], [4, 5, 6]]
    with generation.chosen(layer_scan="plain"):
        apart = looping(2, loaded())(prompts, 4, key=0).host().tokens
    np.testing.assert_array_equal(twice(prompts, 4, key=0).host().tokens, apart)


@attending("xla")
@pytest.mark.parametrize("saved", [None, "bfloat16"], ids=["saved wider", "saved as served"])
def test_a_load_stacks_no_more_layers_in_a_run_than_its_model_bounds(saved, tmp_path):
    """Four like layers under a model whose runs hold two at most (`CausalTransformer.bank_layers`) load as
    two runs, in the store, in each step and through a reload, and draw what the layers draw apart; the bound
    was dropped, and one run held all four (row 20399)."""
    from dew.inference import TextGeneration

    fitted(CausalTransformer(**{**WIDE, 'num_layers': 4, 'bank_layers': 2}), tmp_path / 'run')

    def loaded() -> TextGeneration:
        return TextGeneration.from_run(str(tmp_path / 'run'), ema=False, param_dtype=saved)

    task = loaded()
    with generation.chosen(layer_scan="plain"):
        apart = loaded()
        assert runs_of(apart.placed["params"]) == {f"layers_{index}" for index in range(4)}
    assert runs_of(task.placed["params"]) == {"layers_0_1", "layers_2_3"}
    assert_serves_as_apart(task, apart)


@attending("xla")
@pytest.mark.parametrize("saved", [None, "bfloat16"], ids=["saved wider", "saved as served"])
def test_a_load_held_stacked_draws_through_another_model_as_its_layers_do_apart(saved, four_layers):
    """A run of four like layers whose record pins the layer scan, so its load stacks them as one run, then
    held over a decoder of other runs: one that loops the middle two, and one whose layers attend a window
    and whole in turn. Each draws what it draws with its layers apart: the load's copy was cut to the runs
    of the decoder its run saved, which neither finds its weights in. Weights the devices alone hold are cut
    anew into one copy, the rebound task's own, which its calls read (row 20012). A count of passes cuts none
    anew, so a copy of host weights serves every count."""
    import dataclasses

    from dew.inference import TextGeneration
    from dew.inference.tasks import SavedRun

    run = SavedRun.pinned(str(four_layers))
    run = dataclasses.replace(run, record={**run.record, "kernels": {"layer_scan": "scanned"}})
    task = run.formed(lambda: TextGeneration.from_saved(run, ema=False, param_dtype=saved))
    assert "stages" in task.placed["params"]
    looped, thrice = (task.model.clone(loop=Loop(steps, layers=(1, 3), step_norm=False)) for steps in (2, 3))
    windowed = task.model.clone(layer_types=("sliding_attention", "full_attention") * 2,
                                kinds={"sliding_attention": {"window": 4}})
    for model in (looped, windowed):
        over, drawn = dataclasses.replace(task, model=model), {}
        placed, own = map(jax.tree.leaves, (over.placed, over.variables))
        assert "stages" in over.placed["params"]
        assert saved is None or all(leaf is held for leaf, held in zip(placed, own, strict=True))
        for scan in ("scanned", "plain"):
            with generation.chosen(layer_scan=scan):
                drawn[scan] = over([[1, 2, 3]], 2, key=0).host().tokens
        np.testing.assert_array_equal(drawn["scanned"], drawn["plain"])
    if saved is None:
        over = dataclasses.replace(task, model=looped)
        assert dataclasses.replace(over, model=thrice).placed is over.placed
    # The same tree handed on the host, stacked or not, is placed once for the model that reads it.
    given = dataclasses.replace(TextGeneration(task.model, jax.device_get(task.variables)), model=looped)
    assert "stages" in given.placed["params"]
    assert all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(given.placed))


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
        # The base whole on every device, its factors (which train) split: matrices, a decode's runs of
        # layers stacked by stage before them.
        factor = {path: "lora_" in jax.tree_util.keystr(path) for path, leaf in read.items()
                  if leaf.ndim - 2 * ("stages" in jax.tree_util.keystr(path)) == 2}
        assert all(read[path].sharding.is_fully_replicated for path, lora in factor.items() if not lora)
        assert any(not read[path].sharding.is_fully_replicated for path, lora in factor.items() if lora)
    assert_placed_as(task.placed, direct.placed, "the load's copy")
    recast = dataclasses.replace(task, model=task.model.clone(dtype="float32"))
    assert recast.variables is task.variables
    wide = TextGeneration.from_run(run, ema=False, dtype="float32", **placement)
    assert_placed_as(recast.placed, wide.placed, "its copy over the model at fp32")
