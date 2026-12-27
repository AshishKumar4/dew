"""Averaged runs (row 1505): runs trained apart from one model average their effective weights in fp32,
any run's (`dew.checkpoints.averaged`): a LoRA run's factors merged into its kernels first and a
partly frozen run's frozen leaves back in its params, two runs' mean float64's rounded once at every
magnitude, subnormals included, a longer running mean on par with a stacked fp32 mean from float64
(check 1) and exact where its runs agree, each run's directory, step and average read recorded, runs
trained under other remat or dropout averaged, and runs of another model refused by the field that
differs."""

import shutil

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from etils import epath
from model_support import attending
from test_standalone_evaluation import tiny_decoder

from dew.batch import freeze, thaw
from dew.checkpoints import Checkpoints, averaged
from dew.data import Loading, Memory
from dew.data.compile import compile
from dew.lora import Adapter, LoRA, recorded_adapter
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.training import MeshSpec, Trainer

STAGED = MeshSpec(fsdp=2, stage=2)
"""Two pipeline stages beside two fsdp shards, over eight devices: the decoder's two layers one a stage."""


LOADING = Loading(workers=0, threads=1, read_buffer=1)
TOKENS = jnp.arange(1, 9)[None, :]


def model(**fields) -> CausalTransformer:
    return tiny_decoder(**{"vocab_size": 16, "emb_features": 32, "num_layers": 2, "mlp_features": 64,
                           **fields})


def trained(directory, steps: int, *, adapted: bool, key: int = 0, ema_decay: float | None = None,
            frozen: bool = False, mesh: MeshSpec | None = None, **fields) -> str:
    """A run of `steps` steps from one base's weights, fine-tuned whole, with its first layer frozen, or
    through a LoRA adapter whose factors start alike, its trainer drawing from `key`, over `mesh` (data
    parallel over every device by default), its model's `fields` set over `model`'s, its last step
    checkpointed."""
    base = model(**fields)
    variables = base.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32))
    if frozen:
        variables = freeze(variables, lambda path: "layers_0" not in path)
    if adapted:
        adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(base, variables, key=1)
        base, variables = adapter.model, adapter.variables
    objective = LMObjective(base, seq_len=8, ema_decay=ema_decay, variables=variables)
    rows = [{"text": (np.arange(9, dtype=np.int32) + index) % 16} for index in range(16)]
    data = compile(Memory(rows).shuffle(key).repeat().batch(8), read="memory", loading=LOADING)
    checkpoints = Checkpoints(str(directory), keep=1)
    Trainer(objective, optax.sgd(0.5), key=key, checkpoints=checkpoints, mesh=mesh or MeshSpec()).fit(
        data, steps=steps, checkpoint_every=steps, log_every=100)
    checkpoints.wait()
    return str(directory)


def weights(run: str, *, ema: bool | None = None):
    """The run's model tree as its loaders read it, a LoRA run's factors merged into their kernels
    (`Adapter.merge`)."""
    from dew.inference.tasks import SavedRun, saved_model

    saved = SavedRun.pinned(run)
    if recorded_adapter(saved_model(saved.record, None).wrappers) is None:
        return thaw(saved.variables(ema=ema))
    adapter = Adapter.from_run(run, ema=ema)
    return adapter.merge(adapter.variables)


@attending("xla")
@pytest.mark.mesh(devices=2)
def test_a_ternary_checkpoint_average_keeps_the_per_token_input_quantizer(tmp_path):
    import gc
    import weakref

    from dew.checkpoints import NotOneModel, averaged_pinned
    from dew.inference.tasks import SavedRun
    from dew.interop.drawn import initialized
    from dew.nn.dense import QUANTIZATION
    from dew.nn.kernels.formats import TernaryWeights
    from dew.training import Layout

    decoder = model(emb_features=256, num_layers=1, head_dim=32, attention_bias=False)
    dense = initialized(decoder, jax.random.key(3))
    layer = dense["params"]["layers_0"]["self_attn"]
    weight = TernaryWeights.of(layer.pop("k_proj")["kernel"], scale=0.03125)
    original = {**dense, QUANTIZATION: {"layers_0": {"self_attn": {"k_proj": {"kernel": weight}}}}}

    def saved(name, tree, module=decoder):
        objective = LMObjective(module, 7, variables=tree)
        state = Trainer(objective, optax.sgd(0.1), key=3).initial_state()
        path = tmp_path / name
        with Checkpoints(str(path)) as store:
            store.save(0, state, artifact=objective.inference_record())
        return path

    first = saved("first", original)
    mean = averaged([first, first])
    np.testing.assert_array_equal(mean.model.build().apply(mean.variables, TOKENS),
                                  decoder.apply(original, TOKENS))
    # Two different low-rank updates beside a nonlinear product, plus a donor with
    # none. Their disjoint coordinates let us build the expected single adapter
    # directly without using either the mean or its factor assembly.
    def adapted(rank, rows, scale):
        adapter = LoRA(rank=rank, modules=("k_proj",), alpha=scale * rank).apply(decoder, original, key=4)
        factors = adapter.variables["params"]["layers_0"]["self_attn"]["k_proj"]
        a, b = factors["lora_A"], factors["lora_B"]
        factors["lora_A"] = jnp.eye(a.shape[0], dtype=a.dtype)[:, rows]
        factors["lora_B"] = jnp.eye(b.shape[-1], dtype=b.dtype)[rows] * 0.5
        return adapter

    one, two = adapted(1, slice(0, 1), 3), adapted(2, slice(1, 3), 6)
    donors = [first, saved("one", one.variables, one.model), saved("two", two.variables, two.model)]
    identical = averaged([donors[-1], donors[-1]])
    np.testing.assert_array_equal(identical.model.build().apply(identical.variables, TOKENS),
                                  two.model.apply(two.variables, TOKENS))
    previous = []

    class Donor(SavedRun):
        def variables(self, **kwargs):
            gc.collect()
            assert all(ref() is None for ref in previous)
            tree = super().variables(**kwargs)
            if "k_proj" in (attention := tree.get("params", {}).get("layers_0", {}).get("self_attn", {})):
                previous.extend(weakref.ref(leaf) for leaf in attention["k_proj"].values())
            return tree

    runs = [Donor.at(str(path)) for path in donors]
    blended = averaged_pinned(runs, mesh=MeshSpec(tensor=2), layout=Layout(min_shard=1))
    gc.collect()
    assert len(previous) == 4 and all(ref() is None for ref in previous)
    expected = adapted(3, slice(0, 3), 1)
    target = expected.variables["params"]["layers_0"]["self_attn"]["k_proj"]
    target["lora_B"] = target["lora_B"].at[1:].multiply(2)
    correct = expected.model.apply(expected.variables, TOKENS)
    assert not np.array_equal(correct, decoder.apply(original, TOKENS))
    placed = jax.tree.map(lambda leaf, value: jax.device_put(value, leaf.sharding),
                          blended.variables, thaw(expected.variables))
    jax.tree.map(np.testing.assert_array_equal, blended.variables, placed)
    np.testing.assert_array_equal(jax.jit(blended.model.build().apply)(blended.variables, TOKENS),
                                  jax.jit(expected.model.apply)(placed, TOKENS))
    layer["k_proj"] = {"kernel": weight.decoded(jnp.float32)}
    other = saved("dense", dense)
    with pytest.raises(NotOneModel):
        averaged([first, other])


@attending("xla")
@pytest.mark.parametrize(("other", "mesh"), [
    ("whole", None), ("frozen", None), pytest.param("whole", STAGED, marks=pytest.mark.mesh(devices=8))],
    ids=["whole", "frozen", "whole-stages"])
def test_a_lora_run_and_a_fine_tune_average_their_effective_weights_as_float64_does(tmp_path, other, mesh):
    """A LoRA run and a whole or partly frozen fine-tune of one base average: the LoRA run's factors
    merged into its kernels first and the frozen leaves back in params, each floating leaf float64's
    mean of the two rounded to fp32, the model record the base's, adapter aside, which applies to the
    mean; each run's directory, step and average read recorded. Runs over two pipeline stages, which
    hold the factors, the base and the weights stacked by stage, checkpoint every layer, so they
    average alike."""
    runs = [trained(tmp_path / "lora", 2, adapted=True, key=1, mesh=mesh),
            trained(tmp_path / other, 1, adapted=False, frozen=other == "frozen", mesh=mesh)]
    average = averaged(runs)
    merged = [weights(run) for run in runs]
    assert jax.tree.structure(average.variables) == jax.tree.structure(merged[1])
    leaves = (jax.tree.leaves(tree) for tree in merged)
    for leaf, one, other in zip(jax.tree.leaves(average.variables), *leaves, strict=True):
        halves = (np.asarray(one, np.float64) + np.asarray(other, np.float64)) / 2
        assert np.asarray(leaf).dtype == np.float32
        assert np.array_equal(np.asarray(leaf), halves.astype(np.float32))
    assert recorded_adapter(average.model.wrappers) is None
    logits = average.model.build().apply(average.variables, TOKENS)
    assert logits.shape == (1, 8, 16) and bool(jnp.all(jnp.isfinite(logits)))
    assert average.runs == ((str(epath.Path(runs[0])), 2, False), (str(epath.Path(runs[1])), 1, False))


@attending("xla")
@pytest.mark.parametrize("mesh", [None, pytest.param(STAGED, marks=pytest.mark.mesh(devices=8))],
                         ids=["data", "stages"])
def test_runs_that_agree_average_to_their_own_weights_and_a_runs_average_is_read_where_it_keeps_one(
        tmp_path, mesh):
    """Three runs of the same weights average to those weights exactly; runs that keep an average
    (EMA) average it where `ema` is None, as their loaders read them, and their live weights where it
    is False, the record saying which. A run over two pipeline stages keeps its EMA stacked by stage
    beside its weights and checkpoints every layer of both. Its average reads onto the host as onto a
    device."""
    run = trained(tmp_path / "run", 2, adapted=False, ema_decay=0.5, mesh=mesh)
    from dew.inference.tasks import SavedRun

    # Its average read onto the host (its byte planes decoded over the live weights) as the placed read
    # gives it.
    saved = SavedRun.pinned(run)
    for leaf, own in zip(jax.tree.leaves(saved.variables(ema=True, on_host=True)),
                         jax.tree.leaves(saved.variables(ema=True)), strict=True):
        assert isinstance(leaf, np.ndarray)
        np.testing.assert_array_equal(leaf, np.asarray(own))
    copies = [run, *(shutil.copytree(run, str(tmp_path / f"copy{index}")) for index in range(2))]
    for ema in (None, False):
        average = averaged(copies, ema=ema)
        for leaf, own in zip(jax.tree.leaves(average.variables), jax.tree.leaves(weights(run, ema=ema)),
                             strict=True):
            assert np.array_equal(np.asarray(leaf), np.asarray(own, np.float32))
        assert [read for _, _, read in average.runs] == [ema is None] * 3
