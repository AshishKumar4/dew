"""LoRA adapters against PEFT 0.20.0 and Diffusers 0.34.0.

The fixtures under tests/fixtures/lora come from tools/lora_reference.py:
a PEFT adapter on the llama-tiny decoder with a rank and an alpha pattern,
and a Diffusers LoRA file on the tiny Stable Diffusion pipeline with a
UNet and a text-encoder component. Every forward here runs in fp32.

Observed against the references, all under the 1e-4 bound:

- llama-tiny unmerged logits 5.7e-06, merged logits 7.3e-06, merged weights
  3.0e-08, loss 1e-06, adapter gradients 1.4e-06, logits after one SGD step
  1.1e-05, stepped factors 7.1e-08, merged export reloaded 8.8e-06.
- sd-tiny text encoder hidden states 3.6e-07; UNet prediction 7.3e-06
  adapted and merged, fused weights 6.0e-08. The bundle is the Flax
  pipeline, whose UNet approximates the GELU and normalizes attention
  inputs with an epsilon of 1e-5; the torch reference computes the GELU
  exactly and uses 1e-6, so the UNet runs as the torch one here
  (`torch_unet`).
"""

import dataclasses
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Replaying
from flax import linen as nn
from interop_support import assert_restores, extract_fixture, tiny_pipeline
from model_support import assert_forwards_alike, attending, flat_tree, live_buffers
from reference_error import (
    as_given,
    assert_as_exact,
    assert_fp32_reduction_bound,
    assert_rows_near,
    dew_path,
    indexed_recording,
    recording,
    widened,
)
from safetensors.numpy import load_file
from tool_support import run_from

from dew import lora
from dew.batch import FROZEN, merge, thaw
from dew.data.dataset import Loader
from dew.interop.pretrained import Pretrained
from dew.lora import Adapter, LoRA, Target
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.dense import Dense
from dew.nn.inputs import DenoisingCondition
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "lora"
LLAMA = ROOT / "tests" / "fixtures" / "hf" / "llama-tiny"
ADAPTER = FIXTURES / "llama-tiny" / "adapter"


@pytest.fixture(scope="module")
@attending("reference")
def decoder():
    return Pretrained.load(LLAMA, dtype="float32")


@pytest.fixture(scope="module")
def reference():
    with np.load(FIXTURES / "llama-tiny" / "reference.npz") as data:
        return {key: data[key] for key in data}


@pytest.fixture(scope="module")
@attending("reference")
def loaded(decoder):
    return LoRA.load(decoder.model, decoder.variables, ADAPTER, layouts=decoder.layouts)


def _rebound(adapter: Adapter, base: nn.Module, **changes) -> Adapter:
    """`adapter`'s targets and factors bound to `base` again with `changes`
    (rslora, dropout, targets) applied, since the adapted model computes
    the branch its adapter was bound with."""
    fields = {"targets": adapter.targets, "rslora": adapter.rslora, "dropout": adapter.dropout, **changes}
    return Adapter.bound(base, adapter.variables, fields["targets"], fields["rslora"], fields["dropout"],
                         adapter.layouts)


def _factors(adapter, tree, directory) -> dict[str, np.ndarray]:
    """The adapter's leaves in `tree`, in PEFT's layout under PEFT's names."""
    adapter.save(tree, directory)
    return {
        key.removeprefix(lora.PEFT_PREFIX): value
        for key, value in load_file(directory / lora.PEFT_WEIGHTS).items()
    }


@attending("reference")
def test_an_adapted_head_trains_on_its_exact_logits(decoder, reference):
    """No matrix alone is a head with factors on it, so the LM objective
    scores the model's exact logits whole: the loss is the cross entropy of
    the adapted forward's logits, and SGD through the Trainer moves every
    factor, lowers the loss and leaves the frozen base bitwise."""
    adapter = LoRA(rank=2, modules=("q_proj", "lm_head")).apply(decoder.model, decoder.variables, key=0,
                                                                  layouts=decoder.layouts)
    tokens = np.asarray(reference["input_ids"])
    rows = 2 * jax.device_count()
    objective = LMObjective(adapter.model, tokens.shape[1] - 1, variables=adapter.variables, ema_decay=None)
    batch, step = {"text": jnp.asarray(tokens)}, Step(jnp.int32(0), jax.random.key(1), None)
    trainer = Trainer(objective, optax.sgd(0.5), key=jax.random.key(3), mesh=MeshSpec(),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)))
    initial = trainer.initial_state()
    logits = adapter.model.apply(initial.variables, batch["text"][:, :-1])
    first = objective.scalar_loss(initial.variables, batch, step)[0]
    np.testing.assert_allclose(first, optax.softmax_cross_entropy_with_integer_labels(
        logits, batch["text"][:, 1:]).mean(), rtol=1e-5)

    data = Loader(train=lambda partition: iter([{"text": tokens[np.arange(rows) % 2]}] * 3), val=None,
                   records=rows, batch=rows)
    state = trainer.fit(data, steps=3, log_every=3)
    assert objective.scalar_loss(state.variables, batch, step)[0] < first
    leaves = {name: [jax.tree.leaves(tree.variables[name]) for tree in (initial, state)]
              for name in (FROZEN, "params")}
    for before, after in zip(*leaves[FROZEN], strict=True):
        np.testing.assert_array_equal(before, after)
    assert all(np.any(before != after) for before, after in zip(*leaves["params"], strict=True))


@attending("reference")
def test_one_trainer_step_moves_the_adapter_and_nothing_else(decoder, loaded, reference, tmp_path):
    """A real SGD step through the Trainer: the frozen collection comes back
    bitwise, every factor moves, and the logits and factors agree with the
    reference's step on the adapter parameters. The run records the
    adapter's per-module ranks and alphas, so the adapter it rebuilds
    computes the stepped logits and writes the same PEFT files."""
    adapter = _rebound(loaded, decoder.model, dropout=0.0)
    meta = json.loads((FIXTURES / "llama-tiny" / "meta.json").read_text())
    tokens = np.asarray(reference["input_ids"])
    rows = 2 * jax.device_count()
    objective = LMObjective(adapter.model, tokens.shape[1] - 1, variables=adapter.variables, ema_decay=None)
    data = Loader(
        train=lambda partition: iter([{"text": tokens[np.arange(rows) % 2]}]),
        val=None,
        records=rows,
        batch=rows,
    )
    checkpoints = Checkpoints(str(tmp_path / "run"))
    trainer = Trainer(objective, optax.sgd(meta["learning_rate"]), key=jax.random.key(3),
                      mesh=MeshSpec(), advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)),
                      checkpoints=checkpoints)
    initial = trainer.initial_state()

    state = trainer.fit(data, steps=1, log_every=1, checkpoint_every=1)
    checkpoints.wait()

    for before, after in zip(
        jax.tree.leaves(initial.variables[FROZEN]), jax.tree.leaves(state.variables[FROZEN]), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))
    assert all(
        bool(jnp.any(before != after))
        for before, after in zip(
            jax.tree.leaves(initial.variables["params"]),
            jax.tree.leaves(state.variables["params"]), strict=True
        )
    )
    logits = adapter.model.apply(state.variables, jnp.asarray(tokens))
    np.testing.assert_allclose(np.asarray(logits), reference["updated_logits"], atol=1e-4, rtol=0)
    exported = _factors(adapter, state.variables, tmp_path / "adapter")
    for key in reference:
        if key.startswith("updated/"):
            np.testing.assert_allclose(
                exported[key.removeprefix("updated/")], reference[key], atol=1e-4, rtol=0
            )
    rebuilt = Adapter.from_run(tmp_path / "run", ema=False)
    assert rebuilt.targets == adapter.targets
    np.testing.assert_array_equal(np.asarray(rebuilt.model.apply(rebuilt.variables, jnp.asarray(tokens))),
                                  np.asarray(logits))
    rebuilt.save(rebuilt.variables, tmp_path / "rebuilt")
    _same_files(tmp_path / "rebuilt", tmp_path / "adapter")
    # The merged full export reloads as a plain source at the stepped logits.
    decoder.save(tmp_path / "merged", variables=adapter.merge(state.variables))
    reloaded = Pretrained.load(tmp_path / "merged", dtype="float32")
    np.testing.assert_allclose(np.asarray(reloaded.model.apply(reloaded.variables, jnp.asarray(tokens))),
                               reference["updated_logits"], atol=1e-4, rtol=0)


@attending("reference")
@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("stack_scan", ["scanned"], indirect=True)
def test_an_adapted_decoders_step_prices_its_kernels_whatever_its_branches_drop(decoder, loaded, reference,
                                                                                stack_scan):
    """A loaded adapter's training step, the decoder's stack scanned and its weights and rows split over eight
    devices, under no dropout of its branches and under some: every projection's call inside the step reads
    one portable price context (`options.price_context`), the same under both, while each step reads its own
    dropout (`dropout.adapter_dropout`, held in the trace's key alone: `_cache.outside_pricing`), and every
    factor takes a nonzero gradient. The branches' dropout, set on every adapted call, was no price's, so no
    adapted model's kernel lowering or price was kept or reused across processes (row 17066)."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.mesh import DEFAULT_RULES
    from dew.nn.dropout import adapter_dropout
    from dew.nn.kernels import options
    from dew.nn.sharding import placing

    tokens = np.asarray(reference["input_ids"])
    mesh = MeshSpec(fsdp=8).build()
    whole = NamedSharding(mesh, P())
    batch = jax.device_put({"text": jnp.asarray(tokens[np.arange(8) % len(tokens)])}, whole)
    step = Step(jnp.int32(0), jax.random.key(1), None)

    def stepped(dropout: float) -> list:
        adapter = _rebound(loaded, decoder.model, dropout=dropout)
        variables = jax.device_put(adapter.variables, whole)
        objective = LMObjective(adapter.model, tokens.shape[1] - 1, variables=variables, ema_decay=None)
        rest = {name: tree for name, tree in variables.items() if name != "params"}
        seen = []

        def watched(call, args, kwargs, context):
            if isinstance(context.module, nn.Dense) and context.method_name == "__call__":
                seen.append((options.price_context(), adapter_dropout()))
            return call(*args, **kwargs)

        def loss(params):
            return objective.scalar_loss({**rest, "params": params}, batch, step)[0]

        with (jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)),
              nn.intercept_methods(watched)):
            gradients = jax.jit(jax.grad(loss))(variables["params"])
        assert all(np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(gradients)), dropout
        return seen

    none, some = stepped(0.0), stepped(0.1)
    contexts = [context for context, _ in none + some]
    assert contexts and contexts[0] is not None, contexts[:1]
    assert all(each == contexts[0] for each in contexts), len(contexts)
    assert {rate for _, rate in none} == {0.0} and {rate for _, rate in some} == {0.1}, (none[:1], some[:1])


@attending("reference")
def test_a_source_fine_tunes_through_its_own_adapted_bundle(decoder, reference, tmp_path):
    """`source.adapt(LoRA(...))` is the source with the adapted model, the
    factors and the adapter beside them. An objective over it trains the
    factors alone; the adapter writes PEFT's files and `save` the merged
    weights straight from the trainer's tree; and an objective over a
    bundle decodes text through the bundle's processor."""
    from dew.data import ByteTokenizer
    from dew.inference import RunProcessor
    from dew.sampling import Sampling

    source = decoder
    spec = LoRA(rank=2, modules=("q_proj", "v_proj"))
    tuned = source.adapt(spec, key=0)
    assert source.adapter is None and tuned.adapter is not None
    tokens = np.asarray(reference["input_ids"])
    rows = 2 * jax.device_count()
    batch = {"text": tokens[np.arange(rows) % 2]}
    objective = LMObjective(tuned, tokens.shape[1] - 1)
    trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(3), mesh=MeshSpec(),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)))
    initial = trainer.initial_state()
    state = trainer.fit(
        Loader(train=lambda partition: iter([batch, batch]), val=None, records=rows, batch=rows),
        steps=2,
        log_every=2,
    )

    assert set(flat_tree(state.variables["params"])) == {
        f"{'.'.join(target[1:])}.{factor}" for target in tuned.adapter.targets for factor in lora.FACTORS}
    for before, after in zip(
        jax.tree.leaves(initial.variables[FROZEN]), jax.tree.leaves(state.variables[FROZEN]), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))
    trained = thaw(state.variables)
    tuned.adapter.save(state.variables, tmp_path / "adapter")
    read = LoRA.load(source.model, source.variables, tmp_path / "adapter", layouts=source.layouts)
    with jax.transfer_guard_host_to_device("disallow_explicit"):
        planned = Pretrained.load(LLAMA, dtype="float32", weights=False).adapt(
            dataclasses.replace(spec, source=str(tmp_path / "adapter")), key=0)
    assert planned.variables == jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), read.variables)
    for name, leaf in flat_tree(thaw(read.variables)).items():
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(flat_tree(trained)[name]), err_msg=name)
    # The export is the merged weights in the source's layout, so the reload is
    # the source model over them; how close the merge is to the adapted forward
    # is the PEFT parity test's to bound.
    tuned.save(tmp_path / "merged", variables=state.variables)
    assert_restores(source.model, tuned.adapter.merge(state.variables),
                    Pretrained.load(tmp_path / "merged", dtype="float32"))

    # A source that ships a tokenizer hands its processor to the objective.
    processor = RunProcessor(ByteTokenizer())
    tuned = dataclasses.replace(tuned, processor=processor)
    task = LMObjective(tuned, tokens.shape[1] - 1).pipeline(state)
    assert task.processor is processor
    greedy = Sampling(temperature=0)
    np.testing.assert_array_equal(task("hello", 3, key=1, sampling=greedy).host().tokens,
                                  task([list(b"hello")], 3, key=1, sampling=greedy).host().tokens)
    plain = dataclasses.replace(source, processor=processor)
    assert LMObjective(plain, tokens.shape[1] - 1).pipeline(initial).processor is processor
    other = RunProcessor(ByteTokenizer())
    assert objective.pipeline(state, processor=other).processor is other


FRESH_ADAPTER_SEEDS = 8
"""A fresh adapter's forward against its base's: one function in two programs, whose errors from float64
pair draw by draw, resolved at the fewest seeds (`FEWEST_SEEDS`)."""


def host_buffers(tree) -> dict[int, int]:
    """Every host array of `tree` by the address of its memory, with its bytes."""
    return {leaf.__array_interface__["data"][0]: leaf.nbytes for leaf in jax.tree.leaves(tree)
            if isinstance(leaf, np.ndarray)}


def outputs_and_factor_grads(model, variables):
    """`model`'s output over `variables` and its squared output's mean's gradients in what `variables`
    train (an adapter's factors), one jitted program of the input."""
    def loss(params, x):
        out = model.apply({**variables, "params": params}, x)
        return jnp.mean(out ** 2), out

    @jax.jit
    def outputs(x):
        (_, out), grads = jax.value_and_grad(loss, has_aux=True)(variables["params"], x)
        return {"out": out, "factors": grads}
    return outputs


def loaded_llama():
    """The tiny Llama's task as `dew.pipeline` loads it (`TextGeneration`)."""
    import dew
    from dew.inference import TextGeneration

    task = dew.pipeline(str(LLAMA), dtype="float32")
    assert isinstance(task, TextGeneration)
    return task


def retained_buffers() -> dict[tuple, int]:
    """Every device buffer the process's arrays hold now, by its device and address, with its bytes: an
    array's each shard, so two arrays over one buffer count it once and a copy counts apart."""
    import gc

    gc.collect()
    return {buffer: data.nbytes for buffer, data in live_buffers().items()}


ADAPTER_STORE_SEEDS = 8
"""The seeds of the adapters over a loaded task's store against their layerwise twins (check 1)."""


@attending("reference")
@pytest.mark.parametrize("stack_scan", ["plain", "scanned"], indirect=True)
def test_adapters_over_a_loaded_tasks_store_hold_its_base_once(stack_scan, tmp_path):
    """Two adapters over a loaded task's weights (`dew.pipeline`), whose store packs each projection group
    and, where its decoder scans, stacks each run by stage (`projections.packed_owned`, `staged_owned`), and
    their set (`AdapterSet.of`), and the set loaded from their saved factors (`AdapterSet.load`): together
    they hold no device buffer of the base but the task's own, the
    bytes they add their factors' alone, and no host buffer the task holds none of (row 14348: each layer's
    weights were copied out of the store, each packed group split on the host, a second copy of the base
    an adapter); and each computes, at drawn factors, the logits and factor
    gradients its twin over the store read a layer at a time with every group apart (`model_tree`) computes,
    as the set does row by row, on par from the twin's float64 run (check 1), the store's groups, each of
    which a target names a member of, split within each call and its runs read as its decoder reads them."""
    from flax.traverse_util import flatten_dict, unflatten_dict

    from dew.lora import AdapterSet
    from dew.nn.projections import model_tree

    task = loaded_llama()
    # Each adapter but the last names a member of each packed group, so each reads every group split, as
    # its twin does; the last adapts one layer's alone, so a scanned run of the store runs it apart.
    specs = {"attention": LoRA(rank=2, modules=("q_proj", "gate_proj")),
             "mlp": LoRA(rank=3, modules=("v_proj", "up_proj", "down_proj")),
             "one layer": LoRA(rank=2, modules=("layers_1.mlp.up_proj",))}
    # The arrays live before are held through the count, so no buffer of theirs is freed and reused.
    baseline = jax.live_arrays()
    before = retained_buffers()
    adapters = {name: spec.apply(task.model, task.variables, key=0) for name, spec in specs.items()}
    held = AdapterSet.of(adapters)
    for name, adapter in adapters.items():
        adapter.save(adapter.variables, tmp_path / name)
    loaded = AdapterSet.load(task.model, task.variables, {name: tmp_path / name for name in adapters})
    added = {buffer: size for buffer, size in retained_buffers().items() if buffer not in before}
    del baseline
    trees = (*(adapter.variables for adapter in adapters.values()), held.variables, loaded.variables)
    factors = [leaf for tree in trees
               for path, leaf in flatten_dict(dict(tree["params"])).items() if path[-1] in lora.FACTORS]
    factor_buffers = {(shard.device, shard.data.unsafe_buffer_pointer()): shard.data.nbytes
                      for leaf in factors if isinstance(leaf, jax.Array) for shard in leaf.addressable_shards}
    assert added == factor_buffers
    # Nor any host buffer: a group split on the host was a copy of the base the devices never saw.
    assert all(host_buffers(tree).keys() <= host_buffers(task.variables).keys() for tree in trees)

    layered = jax.device_get(model_tree(task.model, task.variables))
    twins = {name: spec.apply(task.model, layered, key=0) for name, spec in specs.items()}
    rng = np.random.default_rng(14348)
    drawn = {name: {path: rng.standard_normal(np.shape(leaf)).astype(np.float32)
                    for path, leaf in flatten_dict(dict(twin.variables["params"])).items()
                    if path[-1] in lora.FACTORS} for name, twin in twins.items()}

    def factored(adapter, name):
        params = flatten_dict(dict(adapter.variables["params"]))
        return {**adapter.variables, "params": unflatten_dict({**params, **drawn[name]})}

    def run(adapter, variables):
        return outputs_and_factor_grads(adapter.model, variables)

    def draw(seed):
        return (np.random.default_rng([0x14348, seed]).integers(0, task.model.vocab_size, (4, 8)),)

    for name, adapter in adapters.items():
        twin = twins[name]
        wide = _rebound(twin, task.model.clone(dtype=jnp.float64))

        @as_given
        def truth(ids, wide=wide, twin=twin, name=name):
            with jax.enable_x64(new_val=True):
                return jax.device_get(run(wide, widened(factored(twin, name)))(jnp.asarray(ids)))

        assert_as_exact(run(adapter, factored(adapter, name)), dew_path(run(twin, factored(twin, name))),
                        draw,
                        f"an adapter over a loaded task's store ({name})", seeds=ADAPTER_STORE_SEEDS,
                        truth_fn=truth)

    # The set over the store and over its layerwise twin, at the drawn factors, a row each adapter's and
    # one the base's alone.
    drawn_adapters, drawn_twins = ({name: dataclasses.replace(adapter, variables=factored(adapter, name))
                                    for name, adapter in group.items()} for group in (adapters, twins))
    held, twin_set = AdapterSet.of(drawn_adapters), AdapterSet.of(drawn_twins)
    wide_set = AdapterSet.of({name: _rebound(twin, task.model.clone(dtype=jnp.float64))
                              for name, twin in drawn_twins.items()})
    rows = jnp.asarray([0, 1, 2, -1])

    def served(held):
        return jax.jit(lambda ids: held.model.apply(held.variables, ids, adapters=rows))

    wide_run = jax.jit(lambda variables, ids: wide_set.model.apply(variables, ids, adapters=rows))

    @as_given
    def set_truth(ids):
        with jax.enable_x64(new_val=True):
            return jax.device_get(wide_run(widened(wide_set.variables), jnp.asarray(ids)))

    assert_as_exact(served(held), dew_path(served(twin_set)), draw,
                    "an adapter set over a loaded task's store",
                    seeds=ADAPTER_STORE_SEEDS, truth_fn=set_truth)


@attending("reference")
def test_a_fresh_adapter_is_the_identity_and_matches_by_suffix(decoder, reference):
    """PEFT's target_modules: a suffix names every projection under it; B
    starts at zero so the adapted forward is the base forward; A is drawn
    on +-1/sqrt(fan_in). An unset alpha is PEFT's own default, twice the rank."""
    spec = LoRA(rank=3, modules=("q_proj", "layers.1.mlp.up_proj"))
    adapter = spec.apply(decoder.model, decoder.variables, key=0, layouts=decoder.layouts)
    variables = adapter.variables
    with jax.transfer_guard_host_to_device("disallow_explicit"):
        declared = Pretrained.load(LLAMA, dtype="float32", weights=False).adapt(spec, key=0)
    assert declared.adapter is not None and declared.adapter.targets == adapter.targets
    assert declared.variables == jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), variables)
    assert set(adapter.targets) == {("params", "layers_0", "self_attn", "q_proj"),
                                    ("params", "layers_1", "self_attn", "q_proj"),
                                    ("params", "layers_1", "mlp", "up_proj")}
    assert {target.alpha for target in adapter.targets.values()} == {6.0}
    shape = np.shape(reference["input_ids"])

    def draw(seed):
        return (jax.random.randint(jax.random.key(seed), shape, 0, decoder.model.vocab_size),)

    assert_forwards_alike(lambda tokens: adapter.model.apply(variables, tokens),
                          (decoder.model, decoder.variables), draw, "a fresh adapter's forward",
                          seeds=FRESH_ADAPTER_SEEDS)
    a = variables["params"]["layers_1"]["mlp"]["up_proj"]["lora_A"]
    assert a.shape == (64, 3) and 0 < float(jnp.abs(a).max()) <= 1 / 8
    assert not bool(jnp.any(variables["params"]["layers_1"]["mlp"]["up_proj"]["lora_B"]))
    with pytest.raises(ValueError):
        LoRA(rank=2, modules=("q_proj", "w_proj"), alpha=2.0).apply(
            decoder.model, decoder.variables, key=0, layouts=decoder.layouts)


@attending("reference")
@pytest.mark.parametrize("stack_scan", ["scanned"], indirect=True)
def test_two_cold_calls_of_one_adapter_each_read_the_store_as_adapted(stack_scan, monkeypatch):
    """Two calls of one adapter over a loaded task's scanned and packed store, the adapter on one layer's
    up projection alone (so its call cuts the store's run onto its layers and splits that layer's packed
    gate and up kernel), made on two threads at once while neither holds a plan: the first is held inside
    its plan's discovery of the adapted stack's runs, which calls the adapted model again, until the second
    has run its own call whole, so the second runs while the first is planning. Each computes, its factors
    drawn nonzero, the logits a call made alone does, bit for bit, where the second read the store as the
    first's discovery does, uncut (review of #5071: the planning flag was the view's, not the call's)."""
    import threading

    from flax.traverse_util import flatten_dict, unflatten_dict

    task = loaded_llama()
    fresh = LoRA(rank=2, modules=("layers_1.mlp.up_proj",)).apply(task.model, task.variables, key=0)
    rng = np.random.default_rng(5071)
    params = flatten_dict(dict(fresh.variables["params"]))
    drawn = {path: rng.standard_normal(np.shape(leaf)).astype(np.float32)
             for path, leaf in params.items() if path[-1] in lora.FACTORS}
    variables = {**fresh.variables, "params": unflatten_dict({**params, **drawn})}
    ids = jnp.asarray(np.random.default_rng(1).integers(0, task.model.vocab_size, (2, 8)))
    model = fresh.model
    entered, finished = threading.Event(), threading.Event()
    held = []
    # The adapted class's own method: its base's, the loaded decoder's.
    original = CausalTransformer.stage_sites

    def stage_sites(self, store, stages):
        # The first discovery waits, inside its plan, for the second call to finish.
        if not held:
            held.append(threading.get_ident())
            entered.set()
            assert finished.wait(300), "the second call never finished"
        return original(self, store, stages)

    monkeypatch.setattr(type(model), "stage_sites", stage_sites)
    outputs: dict[str, np.ndarray | BaseException] = {}

    def call(name: str, after: threading.Event | None, done: threading.Event | None) -> None:
        try:
            if after is not None:
                assert after.wait(300), "the first call never began planning"
            outputs[name] = np.asarray(model.apply(variables, ids))
        except BaseException as error:  # the other thread's wait reads it
            outputs[name] = error
        finally:
            if done is not None:
                done.set()

    first = threading.Thread(target=call, args=("first", None, None))
    second = threading.Thread(target=call, args=("second", entered, finished))
    first.start(), second.start()
    first.join(), second.join()
    monkeypatch.undo()
    alone = np.asarray(LoRA(rank=2, modules=("layers_1.mlp.up_proj",)).apply(
        task.model, task.variables, key=0).model.apply(variables, ids))
    for name in ("first", "second"):
        assert not isinstance(outputs[name], BaseException), outputs[name]
        np.testing.assert_array_equal(outputs[name], alone, err_msg=name)


TWO_GROUPS = (("ab_proj", ("a_proj", "b_proj")), ("cd_proj", ("c_proj", "d_proj")))
"""Two packed groups a module holds side by side, at one path."""


class TwoGroups(nn.Module):
    """A module serving two packed groups at one path (`Serving`), each read packed where its tree holds it
    so and member by member otherwise."""

    @nn.compact
    def __call__(self, x):
        out = 0.0
        for packed, members in TWO_GROUPS:
            if self.has_variable("params", packed):
                both = nn.Dense(8, name=packed)(x)
                first, second = both[..., :4], both[..., 4:]
            else:
                first, second = (nn.Dense(4, name=member)(x) for member in members)
            out = out + jnp.tanh(first) * second
        return out

    def inference_projection_groups(self, variables):
        from dew.nn.protocols import ProjectionGroup

        params = variables.get("params", {})
        return tuple(ProjectionGroup((), packed, members, (4, 4)) for packed, members in TWO_GROUPS
                     if packed in params or all(member in params for member in members))

    def cache_rebuild_position(self):
        return None

    def mixed_admission_refusal(self):
        return None

    def split_prefill_refusal(self):
        return None

    def block_chunks(self):
        return ()


TWO_GROUPS_SEEDS = 8
"""The seeds of an adapter over two packed groups at one path against its twin over their members."""


@attending("reference")
def test_an_adapter_over_two_packed_groups_at_one_path_adapts_a_member_of_each():
    """An adapter on a member of each of two packed groups a module holds at one path (`TwoGroups`), its
    factors drawn nonzero, over the module's tree with both groups packed: its call splits both, and its
    output and factor gradients are, on par from float64 (check 1), its twin's over the tree held member
    by member, where the second group at the path was left packed and its member's adapter read nothing
    (review of #5071: the groups were keyed by their path alone)."""
    from flax.traverse_util import flatten_dict, unflatten_dict
    from reference_error import as_given, assert_as_exact, widened

    from dew.nn.projections import pack_projections

    model = TwoGroups()
    apart = jax.device_get(model.init(jax.random.key(0), jnp.zeros((1, 6))))
    packed = pack_projections(apart, model.inference_projection_groups(apart))
    assert set(packed["params"]) == {"ab_proj", "cd_proj"}
    spec = LoRA(rank=2, modules=("a_proj", "c_proj"))
    adapter, twin = spec.apply(model, packed, key=0), spec.apply(model, apart, key=0)
    rng = np.random.default_rng(14348)
    factors = {path: leaf for path, leaf in flatten_dict(dict(twin.variables["params"])).items()
               if path[-1] in lora.FACTORS}
    drawn = {path: rng.standard_normal(np.shape(leaf)).astype(np.float32) for path, leaf in factors.items()}
    assert {path[0] for path in drawn} == {"a_proj", "c_proj"}

    def factored(held):
        params = flatten_dict(dict(held.variables["params"]))
        return {**held.variables, "params": unflatten_dict({**params, **drawn})}

    def run(held, variables):
        return outputs_and_factor_grads(held.model, variables)

    def draw(seed):
        return (np.random.default_rng([0x5071, seed]).standard_normal((3, 6)).astype(np.float32),)

    @as_given
    def truth(x):
        with jax.enable_x64(new_val=True):
            return jax.device_get(run(twin, widened(factored(twin)))(jnp.asarray(x, jnp.float64)))

    assert_as_exact(run(adapter, factored(adapter)), dew_path(run(twin, factored(twin))), draw,
                    "an adapter over two packed groups at one path", seeds=TWO_GROUPS_SEEDS, truth_fn=truth)


# --------------------------------------------------------------------------
# The Diffusers file on the tiny Stable Diffusion pipeline
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
@attending("reference")
def pipeline(tmp_path_factory):
    folder = tiny_pipeline(tmp_path_factory.mktemp("sd"), "sd")
    source = Pretrained.load(folder, dtype="float32")
    return dataclasses.replace(source, model=torch_unet(source.model))


def torch_unet(model):
    """The Flax-declared tiny SD UNet as Diffusers' PyTorch UNet computes it:
    the exact GELU, and 1e-6 for the epsilon of the attention blocks'
    GroupNorm, where the Flax class uses 1e-5 (attention_flax.py:368,
    transformer_2d.py:176, Diffusers 0.34.0)."""
    return dataclasses.replace(model, approximate_gelu=False, attention_norm_epsilon=1e-6)


# --------------------------------------------------------------------------
# An adapter on a model the registry built, from a run config
# --------------------------------------------------------------------------


def squared_output(model, variables, inputs):
    """The mean squared output of `model` over `inputs`, in float32, as a loss's ratio."""
    from dew.objectives.base import Ratio

    outputs = model.apply(variables, inputs)
    return Ratio(jnp.sum(outputs.astype(jnp.float32) ** 2), jnp.asarray(outputs.size, jnp.float32))


def test_trained_factors_over_a_bf16_base_resume_on_the_rebuilt_model_as_an_uninterrupted_run(tmp_path):
    """Factors trained over bfloat16 base weights: a run checkpointed after two steps resumes on the
    model rebuilt from its record (`ModelConfig.from_model`), whose own initializer draws the
    restore template, its factors stored in float32 as attached. The restored state is the first
    run's step-2 state bit for bit, and its next two steps reach every leaf and the outputs an
    uninterrupted four-step run reaches, bit for bit. A template whose factors took the base's
    bfloat16 would round the restored factors; a resume that drew afresh would start elsewhere."""
    from dew.inputs import Field, InputSpec
    from dew.objectives.base import Objective
    from dew.registry import ModelConfig

    model = nn.Sequential([nn.Dense(8, param_dtype=jnp.bfloat16), nn.Dense(4, param_dtype=jnp.bfloat16)])
    rows = 2 * jax.device_count()
    inputs = np.asarray(jax.random.normal(jax.random.key(1), (rows, 6)))
    adapter = LoRA(rank=2, modules=("layers_0", "layers_1")).apply(
        model, nn.unbox(model.init(jax.random.key(0), inputs)), key=0)
    rebuilt = ModelConfig.from_model(adapter.model).build()

    class Squared(Objective):
        """The mean squared output; its variables those given, or its model's own draw."""

        inputs = InputSpec(Field("x", (6,)))

        def __init__(self, model, variables=None):
            self.model, self.variables = model, variables

        def init(self, key, variables=None):
            if variables is not None:
                return variables
            return nn.unbox(self.model.init(key, inputs)) if self.variables is None else self.variables

        def loss(self, variables, batch, step):
            return squared_output(self.model, variables, batch["x"])

    def data():
        # A stream that keeps its position, so a resume continues where the checkpoint left it;
        # each step's batch is its own, so a resume that restarted the data would diverge.
        return Loader(train=lambda partition: Replaying(lambda step: {"x": inputs * (1 + step)}), val=None,
                      records=rows, batch=rows)

    def trainer(objective, directory):
        return Trainer(objective, optax.adam(1e-2), key=jax.random.key(3), mesh=MeshSpec(),
                       checkpoints=Checkpoints(str(directory)))

    def factors(tree):
        return {name: leaf for name, leaf in flat_tree(tree["params"]).items() if name.endswith(lora.FACTORS)}

    whole = trainer(Squared(adapter.model, adapter.variables), tmp_path / "whole").fit(data(), steps=4,
                                                                                      log_every=4)
    first = trainer(Squared(adapter.model, adapter.variables), tmp_path / "split")
    halfway = first.fit(data(), steps=2, log_every=2, checkpoint_every=2)
    first.checkpoints.wait()

    resumed = trainer(Squared(rebuilt), tmp_path / "split")
    template = factors(nn.unbox(Squared(rebuilt).init(jax.random.key(3))))
    assert {leaf.dtype for leaf in template.values()} == {jnp.dtype(jnp.float32)}
    restored, _, _ = resumed.place()
    assert int(restored.step) == 2
    for name, leaf in factors(halfway.variables).items():
        ours = factors(restored.variables)[name]
        assert ours.dtype == leaf.dtype and np.array_equal(np.asarray(ours), np.asarray(leaf)), name
    continued = resumed.fit(data(), steps=4, log_every=2)
    assert int(continued.step) == 4
    for (path, ours), theirs in zip(jax.tree_util.tree_leaves_with_path(continued.variables),
                                    jax.tree.leaves(whole.variables), strict=True):
        assert ours.dtype == theirs.dtype and np.array_equal(np.asarray(ours), np.asarray(theirs)), \
            jax.tree_util.keystr(path)
    np.testing.assert_array_equal(np.asarray(rebuilt.apply(continued.variables, inputs)),
                                  np.asarray(adapter.model.apply(whole.variables, inputs)))


# --------------------------------------------------------------------------
# A published pipeline's own adapter, on its denoiser
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
@attending("xla")
def pipelines(tmp_path_factory):
    """The tiny FLUX and SD3 pipelines and the tiny SD one, loaded at float32."""
    root = tmp_path_factory.mktemp("pipelines")
    for family in ("flux", "sd3"):
        extract_fixture(ROOT / f"tests/fixtures/{family}_source.tar.xz", root / family)
    directories = {"flux": root / "flux" / "pipeline", "sd3": root / "sd3" / "pipeline",
                   "sd": tiny_pipeline(root, "sd")}
    return {family: Pretrained.load(directory, dtype="float32")
            for family, directory in directories.items()}


EXPORTS = ROOT / "tests" / "fixtures" / "lora_exports"


def _layout(directory: Path) -> dict:
    """Each file of an adapter as its reader parses it, values aside: a safetensors file's metadata
    and every tensor's name, dtype and shape, a JSON file's contents."""
    from safetensors import safe_open

    layout = {}
    for path in sorted(directory.iterdir()):
        if path.suffix == ".safetensors":
            with safe_open(str(path), "numpy") as file:
                layout[path.name] = (file.metadata(), {name: (str(file.get_tensor(name).dtype),
                                                              file.get_tensor(name).shape)
                                                       for name in sorted(file.keys())})
        else:
            layout[path.name] = json.loads(path.read_text())
    return layout


def _written_as_read(name: str, source, variables, directory: Path) -> Adapter:
    """The adapter `export_case` wrote into `directory` on this device reads back as the variables
    it wrote, in the layout of the files PEFT or Diffusers read (tests/fixtures/lora_exports/<name>,
    which tools/lora_export_reference.py's `export` wrote); returns the adapter those files hold,
    which the reader's outputs were recorded from."""
    assert _layout(directory) == _layout(EXPORTS / name), (
        "Dew's adapter files changed: rerun both halves of tools/lora_export_reference.py, "
        "`consume` in its PEFT environment, so PEFT and Diffusers read the new files")
    again = LoRA.load(source.model, source.variables, directory, layouts=source.layouts)
    for written, read in zip(jax.tree.leaves(variables["params"]), jax.tree.leaves(again.variables["params"]),
                             strict=True):
        np.testing.assert_array_equal(np.asarray(read), np.asarray(written))
    return LoRA.load(source.model, source.variables, EXPORTS / name, layouts=source.layouts)


@attending("xla")
@pytest.mark.parametrize("family", ["sd", "flux", "sd3"])
def test_diffusers_reads_the_adapter_dew_writes_at_dews_prediction(family, pipelines, tmp_path):
    """The pipelines' counterpart: Diffusers 0.34.0's `load_lora_weights`
    reads the file a case writes (rsLoRA on FLUX), every tensor lands in the
    denoiser, and its adapted and `fuse_lora` predictions are recorded in
    float32 and float64 over check 1's seeds of inputs. Dew's adapted and
    merged predictions are on par with them (check 1). The tiny SD source declares Flax classes,
    whose pipeline loads no adapter; its PyTorch UNet reads the file, so
    Dew's runs as that UNet (`torch_unet`)."""
    from tools.lora_export_reference import CASES, export_case

    source = pipelines[family]
    _, written = export_case(CASES[family], source, tmp_path)
    adapter = _written_as_read(family, source, written, tmp_path)
    variables = adapter.variables
    model = torch_unet(source.model) if family == "sd" else source.model
    if family == "sd":
        adapter = _rebound(adapter, model)
    own = {name: tree for name, tree in variables.items() if name not in ("encoders", "autoencoder")}
    merged_variables = adapter.merge(own)
    recorded = recording(EXPORTS / f"{family}.npz")
    seeds = int(recorded["prediction.seeds"])
    # The adapter moves the reference's prediction at every recorded seed, or check 1 would pass a Dew that
    # drops it.
    assert (recorded["prediction.movement"] > 0.1).all(), recorded["prediction.movement"]

    def predictions(inputs, adapted_variables, merged_variables, adapted_model):
        guidance = jnp.asarray(inputs["guidance"]) if inputs.get("guidance", np.zeros(0)).size else None
        condition = DenoisingCondition(jnp.asarray(inputs["context"]),
                                       jnp.asarray(inputs["pooled"]) if "pooled" in inputs else None,
                                       guidance=guidance)
        latent, times = jnp.asarray(inputs["latent"]), jnp.asarray(inputs["times"])
        # The UNet takes its condition by keyword alone.
        return {"adapted": adapted_model.apply(adapted_variables, latent, times, conditioning=condition),
                "merged": model.apply(merged_variables, latent, times, conditioning=condition)}

    with run_from("lora_export_reference", "tools") as generator, \
            generator.source_directory(family) as directory:
        draw, reference, truth = indexed_recording(
            recorded, "prediction", seeds,
            inputs_of=functools.partial(generator.pipeline_inputs, directory, family))
        assert_as_exact(lambda index, inputs: predictions(inputs, own, merged_variables, adapter.model),
                        reference, draw, f"{family} adapted and merged", seeds=seeds, truth_fn=truth)


def _same_files(ours: Path, theirs: Path) -> None:
    """Every file one adapter directory holds, byte for byte in the other."""
    names = sorted(path.name for path in theirs.iterdir())
    assert sorted(path.name for path in ours.iterdir()) == names and names
    for name in names:
        assert (ours / name).read_bytes() == (theirs / name).read_bytes(), name


class Projection(nn.Module):
    """One plain Dense projection, the site an adapter targets (`proj`)."""

    features: int

    @nn.compact
    def __call__(self, x):
        return Dense(self.features, name="proj")(x)


def test_an_adapted_models_step_is_stated_and_its_prepare_holds_it(tmp_path, monkeypatch):
    """An adapted model's class is one `dew.lora` makes for its adapter, carrying the call that made it, so a
    training step closing over the model is stated (`dew._stated.stated`, as a prepare names an arm,
    `truths_ahead.arm_role`): alike for the same adapter of the same model built again, as a GPU tier part's
    run builds its own after its prepare, and apart for another rank, so no run takes one adapter's compiled
    step for another's; and a part's prepare compiles it ahead (`ahead_arm`), where it was refused as a class
    its module holds under no name of its own, and a prepare held none of an adapted model's programs (row
    15376)."""
    import model_flows
    import tier_wire
    from arm_store import armed
    from generation_support import node_target, node_topology
    from reference_error import ahead_arm
    from truths_ahead import CompiledTruths, arm_role, prepared

    plain = Projection(8)
    x = np.ones((4, 16), np.float32)
    variables = plain.init(jax.random.key(0), x)

    def adapted(rank: int):
        adapter = LoRA(rank=rank, modules=("proj",)).apply(plain, variables, key=1)
        return adapter.model, jax.tree.map(np.asarray, adapter.variables)

    def trained(model):
        def step(variables, x):
            def loss(params):
                return jnp.sum(model.apply({**variables, "params": params}, x) ** 2)
            return jax.grad(loss)(variables["params"])
        return jax.jit(step)

    (model, factors), (again, _), (other, _) = adapted(2), adapted(2), adapted(4)
    first, rebuilt, ranked = (arm_role("dew", trained(each), "an adapted model's step")
                              for each in (model, again, other))
    assert first is not None and first == rebuilt != ranked, (first, rebuilt, ranked)
    monkeypatch.setenv(model_flows.TOPOLOGY, str(node_topology(tmp_path / "topology.bin", gpu="sm90")))
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with prepared(tmp_path / "store", stamp="a", target=node_target()):
        ahead_arm(trained(model), "an adapted model's step")(factors, x)
    store = CompiledTruths(tmp_path / "store", prepare=False, stamp="a")
    assert store.holds(armed("an adapted model's step"))


class _BranchHost(nn.Module):
    """A target Dense carried as a submodule, the way models carry one."""

    proj: nn.Module
    keyword: bool = False

    def __call__(self, x):
        return self.proj(inputs=x) if self.keyword else self.proj(x)


def _adapted(model, tree, *, contracted=1, rank=2, alpha=4.0, seed=0, name="proj"):
    """A target on `name`'s kernel with nonzero factors spliced in, and the
    merged base beside it. A fresh adapter's zero B proves nothing."""
    keys = iter(jax.random.split(jax.random.key(seed), 2))
    shape = tree["params"][name]["kernel"].shape
    factors = {"lora_A": jnp.asarray(jax.random.normal(next(keys), (*shape[:contracted], rank))),
               "lora_B": jnp.asarray(jax.random.normal(next(keys), (rank, *shape[contracted:])))}
    adapted_tree = merge(tree, {"params": {name: factors}})
    adapter = Adapter.bound(model, adapted_tree, {("params", name): Target(rank, alpha)}, rslora=False,
                            dropout=0.0, layouts={})
    return adapter, adapter.model, adapted_tree, adapter.merge(adapted_tree)


class _ColumnsHost(nn.Module):
    """A Dew `Dense` named as a scanned run's alias, `layers_0_1`, read by its first two columns
    (`dense.column_product`) where no interceptor reaches it, else by its whole call."""

    @nn.compact
    def __call__(self, x):
        from dew.nn.dense import column_product

        layer = Dense(6, name="layers_0_1")
        columns = None if self.is_initializing() else column_product(layer, x, ((0, 2),))
        return layer(x)[..., :2] if columns is None else columns


def test_an_adapter_reaches_its_target_by_the_name_it_has():
    """An adapter's branch reaches a target by the path naming it (`_Branch.reaches`), an ordinary model's
    module named `layers_0_1` among them: a read of its columns, which a module no interceptor reaches
    takes apart from its whole call (`dense.column_product`), is the merged base's (the branch read the name
    as a scanned run of layers 0 and 1 alone, so the columns skipped the adapter's update)."""
    model = _ColumnsHost()
    x = jnp.asarray(np.random.RandomState(0).randn(3, 8), jnp.float32)
    tree = nn.unbox(model.init(jax.random.key(0), x))
    adapter, adapted, adapted_tree, merged = _adapted(model, tree, name="layers_0_1")
    held = {name: np.asarray(leaf, np.float64) for name, leaf in adapted_tree["params"]["layers_0_1"].items()}
    scale = adapter.scale(adapter.targets[("params", "layers_0_1")])
    # Each column a reduction of its inputs' products with the kernel and with the rank's update.
    update = scale * np.abs(held["lora_A"]) @ np.abs(held["lora_B"])
    magnitudes = (np.abs(np.asarray(x, np.float64)) @ (np.abs(held["kernel"]) + update))[..., :2]
    rank = held["lora_A"].shape[-1]
    assert_fp32_reduction_bound(adapted.apply(adapted_tree, x), model.apply(merged, x), magnitudes,
                                terms=x.shape[-1] + rank)


class _Projected(nn.Module):
    @nn.compact
    def __call__(self, x):
        return Dense(6, name="proj")(x)


class _Holding(nn.Module):
    @nn.compact
    def __call__(self, x):
        return _Projected(name="layers_1")(x)


class _NamedLikeARun(nn.Module):
    """A module named as a scanned run (`layers_3_7`) holding one named as a periodic run's position
    (`layers_1`), outside any scan, beside the layer `layers_4` an adapter targets."""

    @nn.compact
    def __call__(self, x):
        return _Projected(name="layers_4")(x) + _Holding(name="layers_3_7")(x)


def test_an_adapter_reads_a_module_named_like_a_run_outside_one_as_its_own():
    """A module named like a scanned run's position outside any scan (`layers_3_7/layers_1/proj`) is its
    own path to an adapter: one targeting `layers_4/proj` adapts it alone, so the call is its merge (a
    position read by its name alone took its sibling's target and asked for factors it never drew)."""
    model = _NamedLikeARun()
    x = jnp.asarray(np.random.RandomState(0).randn(3, 8), jnp.float32)
    tree = nn.unbox(model.init(jax.random.key(0), x))
    a_key, b_key = jax.random.split(jax.random.key(1))
    factors = {"lora_A": jax.random.normal(a_key, (8, 2)), "lora_B": jax.random.normal(b_key, (2, 6))}
    adapted_tree = merge(tree, {"params": {"layers_4": {"proj": factors}}})
    target = ("params", "layers_4", "proj")
    adapter = Adapter.bound(model, adapted_tree, {target: Target(2, 4.0)}, rslora=False, dropout=0.0,
                            layouts={})
    held = {name: np.asarray(leaf, np.float64)
            for name, leaf in adapted_tree["params"]["layers_4"]["proj"].items()}
    scale = adapter.scale(adapter.targets[target])
    # Each output a reduction over both projections' inputs, one of them through the rank's update.
    kernels = np.abs(held["kernel"]) + scale * np.abs(held["lora_A"]) @ np.abs(held["lora_B"])
    other = np.abs(np.asarray(tree["params"]["layers_3_7"]["layers_1"]["proj"]["kernel"], np.float64))
    magnitudes = np.abs(np.asarray(x, np.float64)) @ (kernels + other)
    assert_fp32_reduction_bound(adapter.model.apply(adapted_tree, x),
                                model.apply(adapter.merge(adapted_tree), x), magnitudes,
                                terms=2 * x.shape[-1] + 2)


def _hybrid(layers: int = 12):
    """A hybrid of three windowed layers and one full one a period (Qwen3.5's pattern), or `layers` like
    ones, and its tree."""
    from dew.registry import models

    pattern = {"layer_types": (("sliding_attention",) * 3 + ("full_attention",)) * (layers // 4),
               "kinds": {"sliding_attention": {"window": 4}}} if layers % 4 == 0 else {}
    model = models.build("causal_transformer", vocab_size=64, emb_features=32, num_layers=layers, num_heads=4,
                         num_kv_heads=2, mlp_features=64, max_seq_len=16, **pattern)
    return model, nn.unbox(model.init(jax.random.key(0), jnp.zeros((2, 8), jnp.int32)))


def _drawn_factors(adapter: Adapter):
    """Check 1's draw over `adapter`'s factors: each `lora_B` drawn nonzero (a fresh adapter's zero B proves
    nothing), tokens and a cotangent on the logits."""
    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 3)
        leaves, structure = jax.tree_util.tree_flatten_with_path(adapter.variables["params"])
        drawn = jax.random.split(keys[0], len(leaves))
        params = jax.tree_util.tree_unflatten(structure, [
            0.1 * jax.random.normal(key, leaf.shape, leaf.dtype) if path[-1].key == "lora_B" else leaf
            for (path, leaf), key in zip(leaves, drawn, strict=True)])
        return params, jax.random.randint(keys[1], (2, 8), 0, 64), jax.random.normal(keys[2], (2, 8, 64))
    return draw


def _trained_under(model: nn.Module, frozen, layer_scan: str, stored: tuple[str, ...] = ()):
    """`model`'s logits over its factors and the base `frozen` under `layer_scan`, applied where `stored`
    says (`sharding.stored_at`), with its factors' gradients."""
    from reference_error import with_gradients

    from dew.nn.kernels import generation
    from dew.nn.sharding import stored_at

    def run(params, tokens, cotangent):
        def logits(params):
            with generation.chosen(layer_scan=layer_scan), stored_at(*stored):
                return model.apply({FROZEN: frozen, "params": params}, tokens)
        return with_gradients(logits)(params, cotangent)
    return run


@pytest.mark.parametrize("stored", [(), ("backbone",)], ids=["own", "stored-apart"])
def test_an_adapter_trains_a_periodic_scanned_runs_layers_as_the_plain_stack_does(stored):
    """A periodic scanned run, each position under the run (`layers_0_11/layers_1`) its layers', computes
    its adapters' updates and their factors' gradients as the plain stack does, applied in its own tree or
    apart from where it is stored (a decision model's backbone, `sharding.stored_at`), its targets its own
    tree's (row 20794: the branch read the run's every layer under the position, found no target, and the
    scanned run computed the base alone)."""
    from model_support import float64_twin
    from reference_error import FEWEST_SEEDS

    model, tree = _hybrid()
    lora_spec = LoRA(rank=2, modules=("q_proj",))
    adapter = lora_spec.apply(model, tree, key=0)
    wide = lora_spec.apply(float64_twin(model), tree, key=0).model
    frozen = adapter.variables[FROZEN]
    assert_as_exact(_trained_under(adapter.model, frozen, "scanned", stored),
                    dew_path(_trained_under(adapter.model, frozen, "plain", stored)), _drawn_factors(adapter),
                    f"an adapter over a periodic scanned run, stored at {stored}", seeds=FEWEST_SEEDS,
                    truth_fn=_trained_under(wide, frozen, "plain", stored))


def test_an_adapter_over_a_loaded_tasks_periodic_store_reads_each_positions_packed_group_apart():
    """An adapter over a loaded task's store of a periodic hybrid (its projection groups packed, its run
    stacked by stage: `projections.packed_owned`, `staged_owned`) splits each position's packed group where
    the run holds it (`stages/layers_0_11/layers_1/self_attn`), so its attention reads `q_proj` through its
    factors, and computes their updates and gradients as over the plain tree (row 20802: the split looked
    for the group at the run alone, and the packed `qkv_proj` served the base)."""
    from model_support import float64_twin
    from reference_error import FEWEST_SEEDS

    from dew.nn.kernels import generation
    from dew.nn.projections import packed_owned, staged_owned

    model, tree = _hybrid()
    with generation.chosen(layer_scan="scanned"):
        store = staged_owned(model, packed_owned(model, jax.tree.map(jnp.copy, tree)))
    lora_spec = LoRA(rank=2, modules=("q_proj",))
    plain, packed = (lora_spec.apply(model, held, key=0) for held in (tree, store))
    wide = lora_spec.apply(float64_twin(model), tree, key=0).model
    frozen = plain.variables[FROZEN]
    assert_as_exact(_trained_under(packed.model, packed.variables[FROZEN], "scanned"),
                    dew_path(_trained_under(plain.model, frozen, "plain")), _drawn_factors(plain),
                    "an adapter over a loaded task's periodic store", seeds=FEWEST_SEEDS,
                    truth_fn=_trained_under(wide, frozen, "plain"))


def _merged(adapter: Adapter, base: nn.Module, frozen):
    """The logits `base` computes over `adapter`'s base `frozen` with its factors (the call's `params`)
    merged in (`Adapter.merge`): an adapted call's reference that reads no adapter of its own."""
    def run(params, tokens):
        return base.apply(adapter.merge({**adapter.variables, FROZEN: frozen, "params": params}), tokens)
    return run


def _decodes_as_merged(model, lora_spec: LoRA, tree, store, label: str) -> None:
    """`lora_spec` over `store` (a staged form of `tree`) decodes a prompt from its cache under the plain
    layer scan as the base merged with its factors (drawn nonzero, `_drawn_factors`) computes it, the truth
    merging in float64 over the frozen tree widened, so it repeats no rounding of the merge."""
    from model_support import float64_twin
    from reference_error import FEWEST_SEEDS

    from dew.nn.kernels import generation

    plain, staged = (lora_spec.apply(model, held, key=0) for held in (tree, store))
    frozen = staged.variables[FROZEN]
    draw = _drawn_factors(plain)

    def decoded(params, tokens):
        with generation.chosen(layer_scan="plain"):
            variables = {**staged.variables, FROZEN: frozen, "params": params}
            cache = staged.model.apply(variables, tokens.shape[0], method="init_cache", mutable=["cache"])[1]
            return staged.model.apply({**variables, **cache}, tokens, decode=True, mutable=["cache"])[0]

    assert_as_exact(decoded, dew_path(_merged(plain, model, plain.variables[FROZEN])),
                    lambda seed: draw(seed)[:2], label, seeds=FEWEST_SEEDS,
                    truth_fn=_merged(plain, float64_twin(model), widened(plain.variables[FROZEN])))


def test_an_adapter_over_a_loaded_tasks_periodic_store_decodes_through_its_factors():
    """An adapter over a loaded task's packed periodic store decodes a prompt from its cache under the plain
    layer scan as the base merged with its factors computes it: the cache, held a layer at a time, leaves
    each position's packed group found where the run holds it (row 20859: the cache hid the run's positions
    from the split, and the packed `qkv_proj` served the base)."""
    from dew.nn.kernels import generation
    from dew.nn.projections import packed_owned, staged_owned

    model, tree = _hybrid()
    with generation.chosen(layer_scan="scanned"):
        store = staged_owned(model, packed_owned(model, jax.tree.map(jnp.copy, tree)))
    _decodes_as_merged(model, LoRA(rank=2, modules=("q_proj",)), tree, store,
                       "an adapter decoding over a loaded task's periodic store")


def test_an_adapter_of_one_layer_over_a_staged_dex_store_decodes_through_its_factors():
    """An adapter of one layer's queries over a staged store whose differential extension stacks its
    constants for its later layers alone (`constants/stages/layers_2_3`) decodes from its cache as the base
    merged with its factors computes it: the adapted run, cut onto its layers in each collection stacking
    it, leaves the constants as they are (row 20877: the cut looked for the run in every collection and
    raised where one stacked it nowhere)."""
    from dew.nn.dex import DifferentialExtension
    from dew.nn.kernels import generation
    from dew.nn.projections import staged_owned
    from dew.registry import models

    model = models.build("causal_transformer", vocab_size=64, emb_features=32, num_layers=4, num_heads=4,
                         num_kv_heads=2, mlp_features=64, max_seq_len=16).with_dex(
        DifferentialExtension(((2, (0,)), (3, (0,)))))
    tree = nn.unbox(model.init(jax.random.key(0), jnp.zeros((2, 8), jnp.int32)))
    with generation.chosen(layer_scan="scanned"):
        store = staged_owned(model, jax.tree.map(jnp.copy, tree))
    _decodes_as_merged(model, LoRA(rank=2, modules=("layers_0.self_attn.q_proj",)), tree, store,
                       "an adapter of one layer decoding over a staged DEX store")


def test_an_adapter_over_a_packed_two_stage_store_trains_as_over_its_unpacked_one():
    """An adapter of the queries over a store stacked for two pipeline stages, its projections packed before
    (`packed_owned`), computes its logits and its factors' gradients as over the unpacked two-stage store,
    and its logits as the base merged with its factors: each stage's run holds its packed group where the
    parameters' keys name it (`layer_names.held_at`: layers 1 and 2 at `stages/layers_0`, layer 0 ahead
    of the stages) (row 20878: global layer indices read against the stage-local run names left the run
    packed, both its layers' adapters bypassed)."""
    from model_support import float64_twin
    from reference_error import FEWEST_SEEDS

    from dew.nn.backbones.layer_names import staged_runs
    from dew.nn.projections import packed_owned

    model = _hybrid(3)[0].clone(first_attention_norm=False)
    tree = nn.unbox(model.init(jax.random.key(0), jnp.zeros((2, 8), jnp.int32)))

    def two_stages(held):
        return staged_runs(model.stage_sites(held, 2), held)

    lora_spec = LoRA(rank=2, modules=("q_proj",))
    plain, packed = (lora_spec.apply(model, two_stages(held), key=0)
                     for held in (tree, packed_owned(model, jax.tree.map(jnp.copy, tree))))
    wide = lora_spec.apply(float64_twin(model), two_stages(tree), key=0).model
    frozen = plain.variables[FROZEN]
    assert_as_exact(_trained_under(packed.model, packed.variables[FROZEN], "plain"),
                    dew_path(_trained_under(plain.model, frozen, "plain")), _drawn_factors(plain),
                    "an adapter over a packed two-stage store", seeds=FEWEST_SEEDS,
                    truth_fn=_trained_under(wide, frozen, "plain"))

    def adapted(params, tokens):
        return packed.model.apply({**packed.variables, "params": params}, tokens)

    draw = _drawn_factors(plain)
    assert_as_exact(adapted, dew_path(_merged(plain, model, frozen)), lambda seed: draw(seed)[:2],
                    "a packed two-stage store's adapted logits", seeds=FEWEST_SEEDS,
                    truth_fn=_merged(plain, float64_twin(model), widened(frozen)))


def test_an_adapter_reads_its_targets_through_a_host_banked_run_as_through_a_resident_one():
    """A run of like layers a host bank holds (`HeldBanks`: inference fetches a layer at a time,
    `decoder_stack.run_stack`'s prefetch) reads its adapters' targets at each layer and computes their
    updates as the resident run does (row 20801: the prefetched run applied its layers outside
    `scanned_run`, no layer's target was read, and the banked call served the base)."""
    from model_support import float64_twin
    from reference_error import FEWEST_SEEDS

    from dew.inference.banks import HeldBanks
    from dew.nn.kernels import generation

    model, tree = _hybrid(2)
    lora_spec = LoRA(rank=2, modules=("q_proj",))
    adapter = lora_spec.apply(model, tree, key=0)
    wide = lora_spec.apply(float64_twin(model), tree, key=0).model

    def logits(held: nn.Module, *, banked: bool):
        def run(params, tokens, cotangent):
            del cotangent
            variables = {**adapter.variables, "params": params}
            with generation.chosen(layer_scan="scanned"):
                return held.apply(HeldBanks(variables).place(held) if banked else variables, tokens)
        return run

    resident = dew_path(logits(adapter.model, banked=False))
    assert_as_exact(as_given(logits(adapter.model, banked=True)), resident, _drawn_factors(adapter),
                    "an adapter over a host-banked run", seeds=FEWEST_SEEDS,
                    truth_fn=logits(wide, banked=False))


def test_an_adapter_served_quantized_adds_its_float_update_to_its_quantized_base():
    """A LoRA fine-tune quantized after training for serving (`quantize_for_serving`, Qwix's PTQ) quantizes
    its base's product alone: the served output is the quantized base's, the same layer served without its
    adapter, plus the adapter's update in float, its factors stored as they trained, where the adapter's
    product fed Qwix's PTQ factors no quantized tree held and the call raised."""
    from dew.nn.precision import FP32_SUMS
    from dew.quantization import Quantization, quantize_for_serving

    model = _BranchHost(nn.Dense(6))
    x = jnp.asarray(np.random.RandomState(0).randn(3, 8), jnp.float32)
    tree = nn.unbox(model.init(jax.random.key(0), x))
    adapter, adapted, adapted_tree, _ = _adapted(model, tree)
    served, served_tree = quantize_for_serving(adapted, adapted_tree, Quantization(), x)
    base, base_tree = quantize_for_serving(model, tree, Quantization(), x)
    factors = adapted_tree["params"]["proj"]
    for factor in ("lora_A", "lora_B"):
        np.testing.assert_array_equal(served_tree["params"]["proj"][factor], factors[factor])
    # The update as a quantized model's float products sum, as Qwix's do (`FP32_SUMS`).
    with jax.default_matmul_precision(FP32_SUMS):
        update = lora._low_rank(nn.Dense(6), x, factors["lora_A"], factors["lora_B"],
                                adapter.scale(adapter.targets[("params", "proj")]), (1,), rowwise=False)
    np.testing.assert_array_equal(served.apply(served_tree, x), base.apply(base_tree, x) + update)


def test_an_adapted_dense_moves_its_offloaded_factor_once_on_the_selected_route(monkeypatch):
    from dew.nn.kernels import generation

    base = _BranchHost(Dense(6))
    x = jnp.arange(24, dtype=jnp.float32).reshape(3, 8)
    tree = nn.unbox(base.init(jax.random.key(0), x))
    _, adapted, weights, _ = _adapted(base, tree)
    values = weights["params"]["proj"]
    original = values["lora_A"]
    hosted = jax.device_put(original, original.sharding.with_memory_kind("pinned_host"))
    place = jax.device_put
    moved = []

    def copy(leaf, *args, **kwargs):
        placed = place(leaf, *args, **kwargs)
        if leaf is hosted and placed.sharding.memory_kind == "device":
            moved.append(placed.nbytes)
        return placed

    monkeypatch.setattr(jax, "device_put", copy)
    with generation.chosen(low_rank="xla"):
        expected = adapted.apply(weights, x)
        values["lora_A"] = hosted
        np.testing.assert_array_equal(adapted.apply(weights, x), expected)
    assert sum(moved) == original.nbytes


def test_an_adapted_dense_on_a_gpu_takes_its_inputs_forward_mode_derivative_through_the_fused_product():
    """On a GPU an adapted plain Dense takes the fused low-rank product (`low_rank.LOW_RANK`), its forward
    mode its meaning's, XLA's of the same joined product: a target's JVP through the adapted layer (a
    MeanFlow target's) traces, where the fused product's reverse-only rule refused forward mode."""
    from dew.nn.kernels import generation

    model = _BranchHost(Dense(6))
    x = jnp.asarray(np.random.RandomState(1304).randn(3, 8), jnp.float32)
    tree = nn.unbox(model.init(jax.random.key(0), x))
    _, adapted, adapted_tree, _ = _adapted(model, tree)

    def tangent_of(x):
        return jax.jvp(lambda x: adapted.apply(adapted_tree, x), (x,), (jnp.ones_like(x),))

    with generation.assumed("sm90"), generation.routes() as found:
        out, tangent = jax.eval_shape(tangent_of, x)
    assert ("low_rank", "fused") in {(route.choice, route.kernel) for route in found}, found
    assert out.shape == tangent.shape == (3, 6)


def _looped_experts(**loop) -> CausalTransformer:
    """A two-layer decoder 32 wide of four experts, two a token, looped three passes (`Loop`'s `loop` fields
    beside), each later pass entered through a bridge from the pass before it (`ResidualReads.bridge_init`,
    the loop's `loop_bridge`)."""
    from model_support import TINY_DECODER

    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import PassReads, ResidualReads

    rule = ResidualReads(1, PassReads(3), bridge_init=0.08, bridge_rank=4)
    return CausalTransformer(**{"vocab_size": 37, **TINY_DECODER, "tie_embeddings": False,
                                "mixture": Mixture(experts=4, top_k=2),
                                "loop": Loop(3, step_norm=False, rule=rule, **loop)})


def test_an_adapter_naming_one_tensor_of_a_module_trains_it_beside_its_frozen_siblings():
    """`LoRA.trained` naming one tensor of a module (`gate.pass_delta`, a looped mixture's router's offsets
    by pass, `Loop.router_deltas`) trains that tensor alone, PEFT's `modules_to_save` naming it: its router's
    kernel beside it stays the frozen base's, as no entry names the module whole; an entry naming the module
    (`gate`) trains both; and one naming a model's own tensor (`loop_keys`) trains it beside its others."""
    model = _looped_experts(router_deltas=True)
    tokens = np.asarray(jax.random.randint(jax.random.key(0), (2, 8), 0, 37))
    variables = nn.unbox(model.init(jax.random.key(1), tokens))
    spec = LoRA(rank=2, modules=("gate_proj", "up_proj", "down_proj"), trained=("gate.pass_delta",))
    alone = spec.apply(model, variables, key=0)
    assert alone.trained, alone.trained
    assert {name.rpartition(".")[2] for name in alone.trained} == {"pass_delta"}, alone.trained
    whole = dataclasses.replace(spec, trained=("gate",)).apply(model, variables, key=0)
    assert {"pass_delta", "kernel"} <= {name.rpartition(".")[2] for name in whole.trained}, whole.trained
    # A model's own tensor (a residual-read loop's identity keys) beside its own others (its core keys).
    from model_support import TINY_DECODER

    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads

    rule = ResidualReads(1, TimeReads(2), identity_keys=True, core_read=True)
    keyed = CausalTransformer(**{"vocab_size": 37, **TINY_DECODER,
                                 "loop": Loop(2, step_norm=False, rule=rule)})
    held = nn.unbox(keyed.init(jax.random.key(1), tokens))
    assert {"loop_keys", "loop_core_keys"} <= set(held["params"]), sorted(held["params"])
    own = LoRA(rank=2, modules=("q_proj",), trained=("loop_keys",)).apply(keyed, held, key=0)
    assert set(own.trained) == {"loop_keys"}, own.trained


@attending("reference")
def test_an_adapter_over_a_shared_expert_mixtures_banks_adds_its_zero_update_to_nothing():
    """A mixture whose routes are summed after its shared experts' output (`Mixture.shared_features`: the
    down projection's combine starts from it, `combined.Combined`'s `initial`), adapted at its banks, each
    `B` zero as LoRA draws it: computes the base model's output bit for bit, the update joining each expert's
    rows before their one combine (row 19312: the update's own combine added the shared output again). A
    fused gated MLP named over the adapted banks is refused by name, as no fused product holds an update
    (row 19313: it ran apart unsaid)."""
    from model_support import TINY_DECODER

    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.kernels import generation
    from dew.nn.kernels.selection import KernelRefused

    model = CausalTransformer(**{"vocab_size": 37, **TINY_DECODER, "tie_embeddings": False,
                                 "mixture": Mixture(experts=4, top_k=2, shared_features=32)})
    tokens = np.asarray(jax.random.randint(jax.random.key(0), (2, 8), 0, 37))
    variables = nn.unbox(model.init(jax.random.key(1), tokens))
    adapter = LoRA(rank=2, modules=("experts.gate_proj", "experts.up_proj", "experts.down_proj")).apply(
        model, variables, key=0)
    assert adapter.targets and all(path[-2] == "experts" for path in adapter.targets), adapter.targets
    base = model.apply(variables, tokens)
    np.testing.assert_array_equal(adapter.model.apply(adapter.variables, tokens), base)
    with generation.chosen(gated_mlp="fused"), pytest.raises(KernelRefused) as refused:
        adapter.model.apply(adapter.variables, tokens)
    assert refused.value.first.code == "unadapted"


def test_a_looped_expert_decoder_trains_its_banks_factors_and_its_bridge_whole_merges_and_saves_them(
        tmp_path):
    """An adapter over a looped decoder's expert banks (`ExpertLinear`: each expert its own factors, its
    update two more of the dispatch's grouped products) that trains the loop's bridge and the layers'
    routers whole (`LoRA.trained`, PEFT's `modules_to_save`): the Trainer moves every bank's factors, the
    routers and the bridge's gate and refinement under AdamW's weight decay, its inputs dropped
    (`LoRA.dropout`, a key a device's rows), and leaves the frozen base and the bridge's calibration (the
    model's constants, which no optimizer holds) bitwise; its merge adds each
    expert's update into its own matrix of the bank (`W_e + s A_e B_e`, within two float32 reductions of
    its float64 sum) and keeps the trained leaves as trained; its record rebuilds it; and saved as PEFT
    writes it (each bank's factors `[experts, r, in]` and `[experts, out, r]`, the bridge's tensors beside
    them and named in `modules_to_save`), it loads over the base onto the model the Trainer left."""
    from flax import traverse_util

    from dew.registry import from_record, to_record

    model = _looped_experts()
    tokens = np.asarray(jax.random.randint(jax.random.key(0), (2, 9), 0, 37))
    variables = nn.unbox(model.init(jax.random.key(1), tokens[:, :-1]))
    adapter = LoRA(rank=2, modules=("gate_proj", "up_proj", "down_proj"), dropout=0.1,
                   trained=("loop_bridge", "gate")).apply(model, variables, key=0)
    banks = {path[1:] for path in adapter.targets if path[-2] == "experts"}
    assert banks and len(banks) == len(adapter.targets), adapter.targets
    routers = {name for name in adapter.trained if ".mlp.gate." in name}
    assert routers and {name.partition(".")[0] for name in set(adapter.trained) - routers} == {"loop_bridge"}

    rows = 2 * jax.device_count()
    objective = LMObjective(adapter.model, tokens.shape[1] - 1, variables=adapter.variables, ema_decay=None)
    trainer = Trainer(objective, optax.adamw(0.05, weight_decay=0.5), key=jax.random.key(3), mesh=MeshSpec(),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)))
    initial = trainer.initial_state()
    data = Loader(train=lambda partition: iter([{"text": tokens[np.arange(rows) % 2]}] * 3), val=None,
                  records=rows, batch=rows)
    state = trainer.fit(data, steps=3, log_every=3)
    assert "align_matrix" in state.variables["constants"]["loop_bridge"]
    for before, after in zip(*(jax.tree.leaves((tree.variables[FROZEN], tree.variables["constants"]))
                               for tree in (initial, state)), strict=True):
        np.testing.assert_array_equal(before, after)
    before, after = (traverse_util.flatten_dict(tree.variables["params"]) for tree in (initial, state))
    moved = {path for path in after if not np.array_equal(before[path], after[path])}
    wanted = ({(*bank, factor) for bank in banks for factor in lora.FACTORS}
              | {("loop_bridge", name) for name in ("gate_logit", "adapter_a", "adapter_b")}
              | {tuple(name.split(".")) for name in routers if name.endswith(".kernel")})
    assert wanted <= moved, sorted(wanted - moved)

    trained = jax.tree.map(np.asarray, state.variables)
    adapted = adapter.model.apply(trained, tokens[:, :-1])
    merged = traverse_util.flatten_dict(adapter.merge(trained)["params"])
    held = traverse_util.flatten_dict(thaw(trained)["params"])
    for bank in banks:
        kernel, a, b = (np.asarray(held[(*bank, name)], np.float64) for name in ("kernel", *lora.FACTORS))
        scale = adapter.scale(adapter.targets[("params", *bank)])
        # Each expert's sum of its rank's products, its kernel and its scale's product rounded beside them.
        summed = kernel + scale * np.einsum("eir,ero->eio", a, b)
        assert_fp32_reduction_bound(merged[(*bank, "kernel")], summed,
                                    np.abs(kernel) + abs(scale) * np.einsum("eir,ero->eio", abs(a), abs(b)),
                                    terms=a.shape[-1] + 2)
    for path in wanted - {(*bank, factor) for bank in banks for factor in lora.FACTORS}:
        np.testing.assert_array_equal(merged[path], held[path])
    bank = sorted(banks)[0]

    record = lora.installed_adapter(adapter.model)
    assert from_record(lora.AdapterRecord, to_record(record, lora.AdapterRecord)) == record and record.trained
    rebuilt = Adapter.recorded(record.apply(model), trained, record)
    np.testing.assert_array_equal(rebuilt.model.apply(trained, tokens[:, :-1]), adapted)

    adapter.save(trained, tmp_path)
    config = json.loads((tmp_path / lora.PEFT_CONFIG).read_text())
    assert config["modules_to_save"] == ["gate", "loop_bridge"], config
    written = load_file(tmp_path / lora.PEFT_WEIGHTS)
    name = lora.PEFT_PREFIX + ".".join(bank)
    for factor in lora.FACTORS:
        np.testing.assert_array_equal(written[f"{name}.{factor}.weight"],
                                      np.transpose(held[(*bank, factor)], (0, 2, 1)))
    np.testing.assert_array_equal(written[lora.PEFT_PREFIX + "loop_bridge.gate_logit"],
                                  held[("loop_bridge", "gate_logit")])
    loaded = LoRA.load(model, variables, tmp_path)
    assert loaded.targets == adapter.targets and loaded.trained.keys() == adapter.trained.keys()
    np.testing.assert_array_equal(loaded.model.apply(loaded.variables, tokens[:, :-1]), adapted)


def _naive_adapted_moe(toks, gw, uw, dw, wts, init, updates, indices, *, dtype):
    """Independent per-slot reference for adapted gated MoE with `Combined` + `initial` in `dtype`."""
    from dew.nn.activations import silu

    g_lr, u_lr, d_lr = updates
    tokens, top_k = indices.shape
    width = gw.shape[1]
    out = jnp.zeros((tokens, width), jnp.float64) if init is None else init.astype(jnp.float64)
    idx_np = np.asarray(indices)

    def ref_linear(vec, w, lr, exp_id: int):
        base = (vec.astype(jnp.float64) @ w[exp_id].astype(jnp.float64)).astype(dtype)
        if lr is None:
            return base
        if lr.site.groups is not None:
            if exp_id not in lr.site.groups.ids:
                return base
            idx = lr.site.groups.ids.index(exp_id)
        else:
            idx = exp_id // lr.site.group_size
        sc = (lr.site.scale[exp_id % len(lr.site.scale)]
              if isinstance(lr.site.scale, tuple) else lr.site.scale)
        mid = (vec.astype(jnp.float64) @ lr.a[idx].astype(jnp.float64)).astype(dtype)
        delta = (mid.astype(jnp.float64) @ lr.b[idx].astype(jnp.float64)).astype(dtype)
        return (base.astype(jnp.float64) + sc * delta.astype(jnp.float64)).astype(dtype)

    for t in range(tokens):
        acc = jnp.zeros((width,), jnp.float64)
        for k in range(top_k):
            e = int(idx_np[t, k])
            gv = ref_linear(toks[t], gw, g_lr, e)
            uv = ref_linear(toks[t], uw, u_lr, e)
            hv = (silu(gv.astype(jnp.float64)) * uv.astype(jnp.float64)).astype(dtype)
            dv = ref_linear(hv, dw, d_lr, e)
            acc = acc + wts[t, k].astype(jnp.float64) * dv.astype(jnp.float64)
        out = out.at[t].add(acc)
    return out.astype(dtype)


def _split_updates(updates):
    """Split `LowRank | None` entries into static `LowRankSite | None` and differentiable `(a, b)` leaves."""
    sites = tuple(None if u is None else u.site for u in updates)
    pairs = tuple(None if u is None else (u.a, u.b) for u in updates)
    return sites, pairs


def _join_updates(sites, pairs):
    """Rebuild a tuple of `LowRank | None` from static `sites` and traced `(a, b)` leaves."""
    from dew.nn.expert_low_rank import LowRank

    return tuple(None if s is None else LowRank(s, ab[0], ab[1])
                 for s, ab in zip(sites, pairs, strict=True))


def _assert_bf16_cancellation_and_parity(indices, order, table, sizes, experts, width, hidden):
    """Verify one wide accumulator through base, adapter, and initial in BF16 (cancelling base=1,
    adapter=-1, initial=2^-8 -> exact 2^-8, never 0), plus default-mode BF16 forward & VJP parity."""
    from dew.nn.expert_low_rank import LowRank, LowRankSite
    from dew.nn.expert_routes import Gathered, Groups, _inverted, expert_order, slot_tokens
    from dew.nn.kernels.combined import Combined
    from dew.nn.moe import Adapters, gated_experts

    # 1. Exact BF16 cancellation: weight=1, base=+1, adapter=-1, initial=2^-8 -> 2^-8 (not 0).
    t1, w1, h1, e1 = 2, 4, 4, 2
    idx1 = jnp.asarray([[0], [1]], jnp.int32)
    ord1 = expert_order(idx1.ravel(), e1)
    tab1 = _inverted(ord1.slots).reshape(t1, 1)
    sz1 = ord1.runs(e1)[1]
    x1 = jnp.ones((t1, w1), jnp.bfloat16)
    g1 = jnp.ones((e1, w1, h1), jnp.bfloat16) * jnp.bfloat16(0.5)
    u1 = jnp.ones((e1, w1, h1), jnp.bfloat16) * jnp.bfloat16(0.5)
    # Choose d1=da=0.25, db=-1.0 so base_down == +hv and adapter_down == -hv bit-for-bit in bf16;
    # ulp(hv~3.5) = 2^-6 > 2^-8, so premature bf16 rounding of base+initial drops 2^-8 to 0.
    d1 = jnp.full((e1, h1, w1), jnp.bfloat16(0.25), jnp.bfloat16)
    wts1 = jnp.ones((t1, 1), jnp.bfloat16)
    init1 = jnp.full((t1, w1), jnp.bfloat16(2.0**-8), jnp.bfloat16)
    for gs in (1, e1):  # grouped k=2 and dense k=1
        cnt = e1 // gs
        da = jnp.full((cnt, h1, 1), jnp.bfloat16(0.25), jnp.bfloat16)
        db = jnp.full((cnt, 1, w1), jnp.bfloat16(-1.0), jnp.bfloat16)
        down_lr = LowRank(LowRankSite(1.0, group_size=gs), da, db)
        zero_gate = LowRank(LowRankSite(1.0, group_size=gs),
                            jnp.zeros((cnt, w1, 1), jnp.bfloat16), jnp.zeros((cnt, 1, h1), jnp.bfloat16))
        comb1 = Combined(ord1.slots, tab1, wts1, jax.lax.stop_gradient(wts1.ravel()[ord1.slots]), init1)
        rows1 = Gathered(x1, slot_tokens(ord1.slots, 1), comb1, by_token=tab1)
        for upd1 in ((None, None, down_lr), (zero_gate, None, down_lr)):
            out1 = gated_experts(rows1, g1, u1, d1, sz1, jnp.bfloat16, "xla", jax.lax.Precision.DEFAULT,
                                 "swiglu", None, comb1,
                                 adapted=Adapters(upd1, sz1, jnp.bfloat16, "xla", jax.lax.Precision.DEFAULT))
            np.testing.assert_array_equal(np.asarray(out1), np.asarray(init1))

    # 2. Populated BF16 forward + VJP parity against float64 truth (non-power-of-2 scales, k>1 & k==1).
    rng = np.random.default_rng(210991)
    tokens, top_k = indices.shape
    x = jnp.asarray(rng.standard_normal((tokens, width)) * 0.5, jnp.bfloat16)
    gw = jnp.asarray(rng.standard_normal((experts, width, hidden)) * 0.3, jnp.bfloat16)
    uw = jnp.asarray(rng.standard_normal((experts, width, hidden)) * 0.3, jnp.bfloat16)
    dw = jnp.asarray(rng.standard_normal((experts, hidden, width)) * 0.3, jnp.bfloat16)
    wts = jnp.asarray(rng.uniform(0.2, 0.9, (tokens, top_k)), jnp.bfloat16)
    init = jnp.asarray(rng.standard_normal((tokens, width)) * 0.2, jnp.bfloat16)
    ct = jnp.asarray(rng.standard_normal((tokens, width)) * 0.5, jnp.bfloat16)

    def mk(in_d, out_d, gs, *, groups=None, scale=0.75):
        n = len(groups.ids) if groups is not None else experts // gs
        return LowRank(LowRankSite(scale, 0.0, groups, group_size=gs),
                       jnp.asarray(rng.standard_normal((n, in_d, 2)) * 0.25, jnp.bfloat16),
                       jnp.asarray(rng.standard_normal((n, 2, out_d)) * 0.25, jnp.bfloat16))

    for tag, upd in (
        ("bf16_down_g2", (None, None, mk(hidden, width, 2))),
        ("bf16_all_g2", (mk(width, hidden, 2), mk(width, hidden, 2), mk(hidden, width, 2))),
        ("bf16_all_dense", (mk(width, hidden, experts), mk(width, hidden, experts),
                            mk(hidden, width, experts))),
        ("bf16_subset", (mk(width, hidden, 1, groups=Groups((1, 3), experts), scale=(0.6, 1.3)),
                         mk(width, hidden, 1, groups=Groups((1, 3), experts), scale=(1.1, 0.7)),
                         mk(hidden, width, 1, groups=Groups((1, 3), experts), scale=(0.75, 1.25)))),
    ):
        sites, pairs = _split_updates(upd)

        def run_bf16(t_a, g_a, u_a, d_a, w_a, i_a, ab_a, s_cur=sites):
            c = Combined(order, table, w_a, jax.lax.stop_gradient(w_a.ravel()[order]), i_a)
            r = Gathered(t_a, slot_tokens(order, top_k), c, by_token=table)
            ad = Adapters(_join_updates(s_cur, ab_a), sizes, jnp.bfloat16, "xla", jax.lax.Precision.DEFAULT)
            return gated_experts(r, g_a, u_a, d_a, sizes, jnp.bfloat16, "xla",
                                 jax.lax.Precision.DEFAULT, "swiglu", None, c, adapted=ad)

        with jax.default_matmul_precision("default"):
            o_b, p_b = jax.vjp(run_bf16, x, gw, uw, dw, wts, init, pairs)
            g_b = p_b(ct)
        with jax.enable_x64(new_val=True):
            args64 = jax.tree.map(lambda a: a.astype(jnp.float64), (x, gw, uw, dw, wts, init, pairs))
            o_64, p_64 = jax.vjp(
                lambda *a, s_cur=sites: _naive_adapted_moe(
                    *a[:-1], _join_updates(s_cur, a[-1]), indices, dtype=jnp.float64),
                *args64,
            )
            g_64 = p_64(ct.astype(jnp.float64))
        assert_rows_near(o_b, o_64, f"{tag}_out", scaled=3e-2)
        for i, (gb, g6) in enumerate(zip(jax.tree.leaves(g_b), jax.tree.leaves(g_64), strict=True)):
            assert_rows_near(gb.reshape(-1, gb.shape[-1]), g6.reshape(-1, g6.shape[-1]),
                             f"{tag}_g{i}", scaled=5e-2)


def _assert_dense_tail_zero_contribution(gate_w, up_w, down_w, make_lr, experts, slots, width, hidden):
    """Padded tail slots past `sizes.sum()` contribute exact zero on dense `k == 1` paths."""
    from dew.nn.expert_routes import Groups
    from dew.nn.moe import Adapters, gated_experts

    rng = np.random.default_rng(210992)
    partial_sizes = jnp.asarray([2, 2, 2, 2], jnp.int32)
    base_rows = jnp.asarray(rng.standard_normal((slots, width)), jnp.float64)
    ct_rows = jnp.asarray(rng.standard_normal((slots, width)), jnp.float64)
    perm = jnp.asarray(rng.permutation(slots), jnp.int32)

    for scatter_name, scatter in (("none", None), ("perm", perm)):
        for upd_name, upd in (
            ("dense_all", (make_lr(width, hidden, 2, group_size=experts),
                           make_lr(width, hidden, 2, group_size=experts),
                           make_lr(hidden, width, 2, group_size=experts))),
            ("dense_subset", (make_lr(width, hidden, 2, groups=Groups((1,), experts)),
                              make_lr(width, hidden, 2, groups=Groups((1,), experts)),
                              make_lr(hidden, width, 2, groups=Groups((1,), experts)))),
        ):
            sites, pairs = _split_updates(upd)

            def eval_tail(tail_val: float, sc=scatter, s_cur=sites, p_cur=pairs):
                r_in = base_rows.at[8:].set(tail_val)
                c_in = (ct_rows.at[8:].set(tail_val) if sc is None
                        else ct_rows.at[sc[8:]].set(tail_val))

                def fn(r_arr, gw, uw, dw, ab):
                    ad = Adapters(_join_updates(s_cur, ab), partial_sizes, jnp.float64, "xla",
                                  jax.lax.Precision.HIGHEST)
                    return gated_experts(r_arr, gw, uw, dw, partial_sizes, jnp.float64, "xla",
                                         jax.lax.Precision.HIGHEST, "swiglu", None, sc, adapted=ad)

                out, pull = jax.vjp(fn, r_in, gate_w, up_w, down_w, p_cur)
                grads = pull(c_in)
                active_out = out[:8] if sc is None else out[sc[:8]]
                return active_out, grads[0][:8], grads[1:]

            a_out, a_dx, a_rest = eval_tail(17.0)
            b_out, b_dx, b_rest = eval_tail(-23.0)
            assert_rows_near(a_out, b_out, f"tail_{scatter_name}_{upd_name}_out", scaled=1e-12)
            assert_rows_near(a_dx, b_dx, f"tail_{scatter_name}_{upd_name}_dx", scaled=1e-12)
            for idx, (ga, gb) in enumerate(zip(jax.tree.leaves(a_rest), jax.tree.leaves(b_rest),
                                               strict=True)):
                assert_rows_near(ga.reshape(-1, ga.shape[-1]), gb.reshape(-1, gb.shape[-1]),
                                 f"tail_{scatter_name}_{upd_name}_g{idx}", scaled=1e-12)


def _x64_gated_moe_inputs(rng, tokens: int, top_k: int, experts: int, width: int, hidden: int):
    """Draw float64 `(x, gate, up, down, weights, initial, cotangent)` for gated expert parity tests."""
    return (
        jnp.asarray(rng.standard_normal((tokens, width)), jnp.float64),
        jnp.asarray(rng.standard_normal((experts, width, hidden)) * 0.3, jnp.float64),
        jnp.asarray(rng.standard_normal((experts, width, hidden)) * 0.3, jnp.float64),
        jnp.asarray(rng.standard_normal((experts, hidden, width)) * 0.3, jnp.float64),
        jnp.asarray(rng.uniform(0.2, 0.9, (tokens, top_k)), jnp.float64),
        jnp.asarray(rng.standard_normal((tokens, width)) * 0.2, jnp.float64),
        jnp.asarray(rng.standard_normal((tokens, width)), jnp.float64),
    )


def _down_only_moe_model_adapter():
    """Build a down-only `expert_groups=4` BF16 `CausalTransformer(Mixture)` adapter and token shape."""
    from dew.nn.backbones.decoder_block import Mixture

    batch, seq, top_k, experts, width, hidden, rank = 2, 64, 4, 8, 128, 192, 16
    model = CausalTransformer(
        vocab_size=32, emb_features=width, num_layers=1, num_heads=4, mlp_features=hidden,
        max_seq_len=seq, tie_embeddings=False, dtype=jnp.bfloat16,
        mixture=Mixture(experts=experts, top_k=top_k, shared_features=width),
    )
    base_vars = nn.unbox(model.init(jax.random.key(0), jnp.zeros((2, 4), jnp.int32)))
    down_ad = LoRA(rank=rank, modules=("experts.down_proj",), expert_groups=4).apply(model, base_vars, key=1)
    return down_ad, jax.ShapeDtypeStruct((batch, seq), jnp.int32)


def _down_only_gated_fwd(slots, table, sizes, top_k: int, site, x_, g_, u_, d_, wt_, ini_, a_, b_, *,
                         key=None, partial=()):
    """Float64 forward of down-only adapted `gated_experts` with `Combined`."""
    from dew.nn.expert_low_rank import LowRank
    from dew.nn.expert_routes import Gathered, slot_tokens
    from dew.nn.kernels.combined import Combined
    from dew.nn.moe import Adapters, gated_experts

    c_ = Combined(slots, table, wt_, jax.lax.stop_gradient(wt_.ravel()[slots]), ini_)
    r_ = Gathered(x_, slot_tokens(slots, top_k), c_, by_token=table)
    ad_ = Adapters((None, None, LowRank(site, a_, b_, key)), sizes, jnp.float64, "xla",
                   jax.lax.Precision.HIGHEST)
    return gated_experts(r_, g_, u_, d_, sizes, jnp.float64, "xla",
                         jax.lax.Precision.HIGHEST, "swiglu", None, c_, adapted=ad_, partial=partial)


def _down_only_gated_vjp(slots, table, sizes, top_k: int, site, x_, g_, u_, d_, wt_, ini_, a_, b_, ct_, *,
                         key=None, partial=()):
    """Float64 forward + VJP of down-only adapted `gated_experts` with `Combined`."""
    out_, pull_ = jax.vjp(
        lambda *xs: _down_only_gated_fwd(slots, table, sizes, top_k, site, *xs, key=key, partial=partial),
        x_, g_, u_, d_, wt_, ini_, a_, b_)
    return out_, pull_(ct_)


def test_adapted_gated_experts_combined_and_dense_match_float64():
    """`moe.gated_experts` with `Adapters` and `Combined` scatter-add matches an independent float64
    reference forward and backward across down-only (fused chain), gate+up-only (packed `A`), all
    projections, multi-group (`k > 1`), dense (`k == 1`), subset `Groups` (reordered `Combined`), tuple
    scales, padded tail slots past `sizes.sum()`, and populated BF16 cancellation + default-mode parity."""
    from dew.nn.expert_low_rank import LowRank, LowRankSite
    from dew.nn.expert_routes import Gathered, Groups, _inverted, expert_order, slot_tokens
    from dew.nn.kernels.combined import Combined
    from dew.nn.moe import Adapters, gated_experts

    rng = np.random.default_rng(21099)
    tokens, top_k, experts, width, hidden = 6, 2, 4, 8, 6
    slots = tokens * top_k
    indices = jnp.asarray([[0, 2], [1, 3], [0, 3], [2, 1], [1, 0], [3, 2]], jnp.int32)
    ordered = expert_order(indices.ravel(), experts)
    order = ordered.slots
    table = _inverted(order).reshape(tokens, top_k)
    sizes = ordered.runs(experts)[1]

    _assert_bf16_cancellation_and_parity(indices, order, table, sizes, experts, width, hidden)

    with jax.enable_x64(new_val=True):
        x, gate_w, up_w, down_w, weights, initial, cotangent = _x64_gated_moe_inputs(
            rng, tokens, top_k, experts, width, hidden)

        def make_lr(in_d: int, out_d: int, rank: int, *, group_size: int = 1,
                    groups: Groups | None = None, scale: float | tuple[float, ...] = 0.75) -> LowRank:
            count = len(groups.ids) if groups is not None else experts // group_size
            a = jnp.asarray(rng.standard_normal((count, in_d, rank)) * 0.25, jnp.float64)
            b = jnp.asarray(rng.standard_normal((count, rank, out_d)) * 0.25, jnp.float64)
            return LowRank(LowRankSite(scale, 0.0, groups, group_size=group_size), a, b)

        cases = [
            ("down_g1", (None, None, make_lr(hidden, width, 2, group_size=1))),
            ("down_g2", (None, None, make_lr(hidden, width, 2, group_size=2))),
            ("down_dense", (None, None, make_lr(hidden, width, 2, group_size=experts))),
            ("gate_up_packed", (make_lr(width, hidden, 2, group_size=2, scale=0.5),
                                make_lr(width, hidden, 3, group_size=2, scale=1.25), None)),
            ("gate_up_dense", (make_lr(width, hidden, 2, group_size=experts),
                               make_lr(width, hidden, 2, group_size=experts), None)),
            ("all_g1", (make_lr(width, hidden, 2, group_size=1),
                        make_lr(width, hidden, 2, group_size=1),
                        make_lr(hidden, width, 2, group_size=1))),
            ("all_g2", (make_lr(width, hidden, 2, group_size=2),
                        make_lr(width, hidden, 2, group_size=2),
                        make_lr(hidden, width, 2, group_size=2))),
            ("all_dense", (make_lr(width, hidden, 2, group_size=experts),
                           make_lr(width, hidden, 2, group_size=experts),
                           make_lr(hidden, width, 2, group_size=experts))),
            ("subset_k2", (make_lr(width, hidden, 2, groups=Groups((1, 3), experts)),
                           make_lr(width, hidden, 2, groups=Groups((1, 3), experts)),
                           make_lr(hidden, width, 2, groups=Groups((1, 3), experts)))),
            ("subset_k1_dense", (make_lr(width, hidden, 2, groups=Groups((2,), experts)),
                                 make_lr(width, hidden, 2, groups=Groups((2,), experts)),
                                 make_lr(hidden, width, 2, groups=Groups((2,), experts)))),
            ("tuple_scale", (make_lr(width, hidden, 2, group_size=1, scale=(0.5, 1.75)),
                             make_lr(width, hidden, 2, group_size=1, scale=(1.25, 0.4)),
                             make_lr(hidden, width, 2, group_size=1, scale=(0.8, 1.5)))),
        ]

        for label, updates in cases:
            sites, pairs = _split_updates(updates)

            def run_dew(toks, gw, uw, dw, wts, init, ab, s_cur=sites):
                combine = Combined(order, table, wts, jax.lax.stop_gradient(wts.ravel()[order]), init)
                rows = Gathered(toks, slot_tokens(order, top_k), combine, by_token=table)
                adapted = Adapters(_join_updates(s_cur, ab), sizes, jnp.float64, "xla",
                                   jax.lax.Precision.HIGHEST)
                return gated_experts(rows, gw, uw, dw, sizes, jnp.float64, "xla",
                                     jax.lax.Precision.HIGHEST, "swiglu", None, combine, adapted=adapted)

            out_d, pull_d = jax.vjp(run_dew, x, gate_w, up_w, down_w, weights, initial, pairs)
            out_r, pull_r = jax.vjp(
                lambda *a, s_cur=sites: _naive_adapted_moe(
                    *a[:-1], _join_updates(s_cur, a[-1]), indices, dtype=jnp.float64),
                x, gate_w, up_w, down_w, weights, initial, pairs,
            )
            assert_rows_near(out_d, out_r, f"{label}_out", scaled=1e-12)
            for idx, (gd, gr) in enumerate(zip(jax.tree.leaves(pull_d(cotangent)),
                                               jax.tree.leaves(pull_r(cotangent)), strict=True)):
                assert_rows_near(gd.reshape(-1, gd.shape[-1]), gr.reshape(-1, gr.shape[-1]),
                                 f"{label}_grad_{idx}", scaled=1e-12)

        _assert_dense_tail_zero_contribution(gate_w, up_w, down_w, make_lr, experts, slots, width, hidden)


def _lowered_rime_and_shapes(lowered):
    """Extract `(name, n_results, out_shape, epilogue)` for Rime launches and tensor shapes of add/mul."""
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import reached_operations, rime_launch

    def read_rime(op):
        name = rime_launch(op)
        if name is None:
            return None
        out_shape = tuple(ir.RankedTensorType(op.results[0].type).shape)
        attrs = ir.DictAttr(op.attributes["composite_attributes"])
        ep = ir.StringAttr(attrs["epilogue"]).value if "epilogue" in attrs else ""
        return (name, len(op.results), out_shape, ep)

    def op_shapes(op_name: str) -> list[tuple[int, ...]]:
        def read(op):
            if op.name != op_name or not op.results:
                return None
            if not isinstance(op.results[0].type, ir.RankedTensorType):
                return None
            return tuple(ir.RankedTensorType(op.results[0].type).shape)

        return reached_operations(lowered, read)

    return (reached_operations(lowered, read_rime), op_shapes("stablehlo.add"),
            op_shapes("stablehlo.multiply"), op_shapes("stablehlo.logistic"))


def _compiled_rime_calls(compiled) -> tuple[list[tuple[tuple, bool]], list[tuple[str, tuple]]]:
    """Extract `(out_shape, has_alias)` for each compiled `__rime$kernel` and `(opcode, shape)` for
    add/logistic/exponential ops so compiled `sm103` HLO proves fusion and in-place aliasing survive XLA."""
    from dew.telemetry import hlo

    (mod,) = hlo.compiled_modules(compiled)
    calls: list[tuple[tuple, bool]] = []
    elem: list[tuple[str, tuple]] = []
    for op in hlo.instructions(mod):
        proto = op.proto.shape
        shape = (tuple(tuple(s.dimensions) for s in proto.tuple_shapes) if proto.tuple_shapes
                 else tuple(proto.dimensions))
        if op.custom_call_target == "__rime$kernel":
            calls.append((shape, bool(op.proto.output_operand_aliasing)))
        elif op.opcode in ("add", "logistic", "exponential"):
            elem.append((op.opcode, shape))
    return calls, elem


def _assert_sm103_dense_lora_backward_bf16(compiled, tokens: int, rank: int, width: int):
    """Compiled `sm103` backward for `k == 1` dense `Combined` LoRA keeps both `d_combined_mid`
    (`(tokens, width) x (rank, width) -> (tokens, rank)`) and `d_down_B`
    (`(tokens, rank)^T x (tokens, width) -> (rank, width)` / `(1, rank, width)`) on native `bf16`, by the
    arithmetic Rime's plan of each launch states: one may read its fp32 rank sums and round them itself."""
    import rime

    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import element_type

    (mod,) = hlo.compiled_modules(compiled)
    by_comp: dict[str, dict[str, hlo.Instruction]] = {}
    for op in hlo.instructions(mod):
        by_comp.setdefault(op.computation, {})[op.name] = op
    mid_ops, b_ops = [], []
    for ops in by_comp.values():
        for op in ops.values():
            if op.custom_call_target != "__rime$kernel" and op.opcode != "dot":
                continue
            if op.proto.shape.tuple_shapes or len(op.operands) < 2:
                continue
            sh = tuple(op.proto.shape.dimensions)
            out_dt = element_type(op.proto.shape)
            in_sh = tuple(tuple(ops[name].proto.shape.dimensions) for name in op.operands[:2])
            in_dt = tuple(element_type(ops[name].proto.shape) for name in op.operands[:2])
            if (tokens, width) not in in_sh:
                continue
            arithmetic = None
            if op.custom_call_target == "__rime$kernel":
                config = json.loads(op.proto.backend_config)["custom_call_backend_config"]
                arithmetic = rime.describe_custom_call_attributes(config["attributes"])["arithmetic"]
            found = (op.opcode, arithmetic, in_dt[in_sh.index((tokens, width))], out_dt, sh, in_sh, in_dt)
            if sh == (tokens, rank):
                mid_ops.append(found)
            elif sh in {(rank, width), (1, rank, width)} and set(in_sh) == {(tokens, rank), (tokens, width)}:
                b_ops.append(found)
    # Each is Rime's in `bf16`, reads the cotangent as it lies in `bf16`, and stores its sums in `f32`.
    for ops_found in (mid_ops, b_ops):
        assert ops_found and all(stated[1:4] == ("bf16", "bf16", "f32") for stated in ops_found), ops_found


def test_adapted_gated_experts_sm103_preserves_fusion_and_combine():
    """Compile-only `sm103` witness through public `CausalTransformer` (`Mixture`) + `LoRA`: down-only
    preserves the fused paired gate+up SwiGLU chain; multi-group (`expert_groups=4`) packs gate+up `A` into
    one `2r` launch, scales on `[slots, r]` before `B`, and keeps `Combined` with zero unscattered
    `[slots, width]` buffers; `k == 1` (`expert_groups=1` local and `expert_groups=2` on 2-shard EP) lowers
    LoRA factors to dense `rime.gemm`."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from kernel_compile import lowered_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.kernels import generation

    batch, seq, top_k, experts, width, hidden, rank = 2, 512, 4, 8, 256, 384, 16
    tokens = batch * seq
    slots = tokens * top_k
    s = jax.ShapeDtypeStruct
    model = CausalTransformer(
        vocab_size=32, emb_features=width, num_layers=1, num_heads=4, mlp_features=hidden,
        max_seq_len=seq, tie_embeddings=False, dtype=jnp.bfloat16,
        mixture=Mixture(experts=experts, top_k=top_k, shared_features=width),
    )
    variables = nn.unbox(model.init(jax.random.key(0), jnp.zeros((2, 4), jnp.int32)))

    def abstract_tree(tree):
        return jax.tree.map(lambda a: s(a.shape, a.dtype), tree)

    tok_shape = s((batch, seq), jnp.int32)
    with generation.chosen(grouped_matmul="rime", attention="rime"), jax.default_matmul_precision("default"):
        # 1. Down-only adapter keeps fused gate+up SwiGLU paired call + Combined.
        down_ad = LoRA(rank=rank, modules=("experts.down_proj",), expert_groups=4).apply(
            model, variables, key=1)
        down_low = lowered_for(lambda v, t: down_ad.model.apply(v, t),
                               (abstract_tree(down_ad.variables), tok_shape), "sm103")
        down_rime, down_adds, _, down_logs = _lowered_rime_and_shapes(down_low)
        assert any(name == "rime.grouped_gmm" and n_out == 3 and ep == "swiglu"
                   for name, n_out, _, ep in down_rime), down_rime
        assert (slots, hidden) not in down_logs
        assert (slots, width) not in down_adds
        down_calls, down_elem = _compiled_rime_calls(down_low.compile())
        fused_hidden = [s for s, _ in down_calls
                        if s == (slots, hidden) or (isinstance(s, tuple) and (slots, hidden) in s)]
        assert len(fused_hidden) == 1, down_calls
        assert not any(sh == (slots, width) and op == "add" for op, sh in down_elem), down_elem

        # 2. Multi-group (k=4) packs gate+up A into ONE 2*rank launch, scales on [slots, r], keeps Combined,
        #    and folds gate/up B into in-place `accumulate=true` aliasing base outputs.
        grp_ad = LoRA(rank=rank, modules=("experts.gate_proj", "experts.up_proj", "experts.down_proj"),
                      expert_groups=4).apply(model, variables, key=2)
        g_low = lowered_for(lambda v, t: grp_ad.model.apply(v, t),
                            (abstract_tree(grp_ad.variables), tok_shape), "sm103")
        g_rime, g_adds, g_muls, _ = _lowered_rime_and_shapes(g_low)
        assert len([op for op in g_rime if op[0] == "rime.grouped_gmm" and op[2] == (slots, 2 * rank)]) == 1
        assert len([op for op in g_rime if op[0] == "rime.grouped_gmm" and op[2] == (slots, rank)]) == 1
        assert (slots, width) not in g_adds and (slots, width) not in g_muls
        assert (slots, hidden) not in g_adds
        g_calls, _ = _compiled_rime_calls(g_low.compile())
        assert sum(1 for s, aliased in g_calls if s == (slots, hidden) and aliased) == 2, g_calls

        # 3. k == 1 (expert_groups=1) lowers LoRA to dense rime.gemm, factoring Gathered & Combined onto T,
        #    aliases gate/up B (`bf16`), fuses wide f32 base combine into down B's bf16 store, and keeps
        #    backward `d_combined_mid` and `d_B` on native `bf16` operands.
        one_ad = LoRA(rank=rank, modules=("experts.gate_proj", "experts.up_proj", "experts.down_proj"),
                      expert_groups=1).apply(model, variables, key=3)
        d_low = lowered_for(lambda v, t: one_ad.model.apply(v, t),
                            (abstract_tree(one_ad.variables), tok_shape), "sm103")
        d_rime, d_adds, _, _ = _lowered_rime_and_shapes(d_low)
        dense_outs = [op[2] for op in d_rime if op[0] == "rime.gemm"]
        assert (tokens, 2 * rank) in dense_outs and (slots, rank) in dense_outs, d_rime
        assert not [op for op in d_rime if op[0] == "rime.grouped_gmm"
                    and op[2][1] in (rank, 2 * rank)], d_rime
        assert (slots, width) not in d_adds and (slots, hidden) not in d_adds
        d_calls, _ = _compiled_rime_calls(d_low.compile())
        assert sum(1 for s, aliased in d_calls if s == (slots, hidden) and aliased) == 2, d_calls
        assert (tokens, width) in dense_outs and any(s == (tokens, width) for s, _ in d_calls), d_calls
        d_bwd = lowered_for(
            jax.grad(lambda v, t: jnp.sum(jnp.asarray(one_ad.model.apply(v, t), jnp.float32))),
            (abstract_tree(one_ad.variables), tok_shape), "sm103",
        ).compile()
        _assert_sm103_dense_lora_backward_bf16(d_bwd, tokens, 3 * rank, width)
        from dew._rime import composites as rime_comp

        with generation.assumed("sm103"):
            q_r, q_3r = (
                rime_comp.quote_here(
                    functools.partial(rime_comp.gemm, b_layout="kn", output_dtype=jnp.bfloat16),
                    s((tokens, k_cur), jnp.bfloat16), s((k_cur, width), jnp.bfloat16),
                )
                for k_cur in (rank, 3 * rank)
            )
        assert q_r.reason is None and q_3r.reason is None, (q_r, q_3r)
        assert (q_r.seconds is not None and q_3r.seconds is not None
                and 0.0 < q_3r.seconds <= 1.25 * q_r.seconds), (q_r, q_3r)

        # 4. 2-shard EP with expert_groups=2 (own=4 == group_size -> k == 1) lowers LoRA to dense rime.gemm.
        ep_ad = LoRA(rank=rank, modules=("experts.gate_proj", "experts.up_proj", "experts.down_proj"),
                     expert_groups=2).apply(model, variables, key=4)
        ep_mesh = Mesh(np.asarray(generation.compile_only_gpus("sm103", count=2)), ("expert",))
        ep_vars = jax.tree.map(
            lambda a: s(a.shape, a.dtype, sharding=NamedSharding(
                ep_mesh, P("expert") if a.ndim == 3 and a.shape[0] == experts else P())),
            ep_ad.variables,
        )
        ep_toks = s((batch, seq), jnp.int32, sharding=NamedSharding(ep_mesh, P("expert")))
        with jax.set_mesh(ep_mesh), nn.logical_axis_rules(DEFAULT_RULES), generation.assumed("sm103"):
            ep_low = jax.jit(lambda v, t: ep_ad.model.apply(v, t)).lower(ep_vars, ep_toks)
            ep_rime, _, _, _ = _lowered_rime_and_shapes(ep_low)
            assert not [op for op in ep_rime if op[0] == "rime.grouped_gmm"
                        and op[2][1] in (rank, 2 * rank)], ep_rime
            assert any(op[0] == "rime.gemm" and op[2][1] == 2 * rank for op in ep_rime), ep_rime
            ep_low.compile()


@pytest.mark.mesh(devices=2)
def test_subset_adapter_set_runs_on_auto_expert_parallel_without_duplicate_axes():
    """Subset `AdapterSet` banks (`whole=False, grouped=False, ndim=4`) leave the variant dimension unnamed
    across whole, grouped and subset declarations so 2-device Auto EP runs without duplicate `'groups'`."""
    from dew.lora import AdapterSet
    from dew.mesh import DEFAULT_RULES
    from dew.nn.expert_low_rank import bank_axes

    decoder = Pretrained.load(ROOT / "tests" / "fixtures" / "hf" / "mixtral-tiny", dtype="float32")
    specs = {"first": LoRA(rank=4, modules=("experts.0.w1",), alpha=4.0),
             "second": LoRA(rank=2, modules=("experts.1.w1",), alpha=6.0)}

    def drawn(spec: LoRA, seed: int):
        ad = spec.apply(decoder.model, decoder.variables, key=seed, layouts=decoder.layouts)
        rng = np.random.default_rng([71, seed])
        params = jax.tree_util.tree_map_with_path(
            lambda path, leaf: leaf + rng.normal(0.0, 0.25, leaf.shape).astype(leaf.dtype)
            if path[-1].key == "lora_B" else leaf, ad.variables["params"])
        return dataclasses.replace(ad, variables={**ad.variables, "params": params})

    each = {name: drawn(spec, seed) for seed, (name, spec) in enumerate(specs.items())}
    adapters = AdapterSet.of(each)
    tokens = jax.random.randint(jax.random.key(7), (3, 6), 1, 30)
    rows = jnp.asarray([0, 1, -1], jnp.int32)
    mesh = MeshSpec(expert=2).build(jax.devices()[:2])
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        got = jax.jit(lambda v, ids: adapters.model.apply(v, ids, adapters=rows))(adapters.variables, tokens)
    want = jnp.stack([
        each["first"].model.apply(each["first"].variables, tokens)[0],
        each["second"].model.apply(each["second"].variables, tokens)[1],
        decoder.model.apply(decoder.variables, tokens)[2],
    ])
    assert_rows_near(got.reshape(-1, got.shape[-1]), want.reshape(-1, want.shape[-1]),
                     "subset_adapter_set_auto_ep", scaled=1e-4)
    for whole, grouped in ((True, False), (False, False), (False, True)):
        for factor in ("lora_A", "lora_B"):
            axes = bank_axes(("exp", "embed", "mlp"), factor, 4, whole=whole, grouped=grouped)
            named = [axis for axis in axes if axis is not None]
            assert axes[1] is None and len(named) == len(set(named)), (whole, grouped, factor, axes)


@pytest.mark.mesh(devices=4)
def test_grouped_adapter_set_compacted_order_matches_stable_sort_without_hlo_sort():
    """`LowRank._compacted` derives the exact stable run-prefix permutation for divisible, non-divisible EP,
    empty-run and tail-padded dispatches, and compiles on `sm103` with zero HLO `sort` instructions."""
    from jax.sharding import Mesh, PartitionSpec as P
    from kernel_compile import lowered_for

    from dew import _cache
    from dew.nn.expert_low_rank import LowRank, LowRankSite
    from dew.nn.kernels import generation
    from dew.telemetry import hlo

    def reference(site: LowRankSite, sizes: np.ndarray, count: int, held: int, first: int):
        own = sizes.shape[0]
        compact = np.asarray([site.row(first + idx) for idx in range(own)], np.int32)
        group = np.searchsorted(np.cumsum(sizes), np.arange(count), side="right")
        read = np.where(group < own, compact[np.minimum(group, own - 1)], held)
        counts = np.bincount(compact, weights=sizes, minlength=held).astype(np.int32)
        return np.argsort(read, kind="stable").astype(np.int32), counts

    # 1. Divisible local runs, empty runs, tail padding, and all-zero routing.
    site = LowRankSite(1.0, group_size=4, variants=3)
    dummy = LowRank(site, jnp.zeros((6, 8, 4)), jnp.zeros((6, 4, 8)))
    cases = (
        np.asarray([2, 0, 1, 3, 1, 0, 0, 2, 1, 4, 0, 2, 0, 1, 3, 0, 2, 1, 0, 0, 2, 1, 0, 3], np.int32),
        np.zeros((24,), np.int32),
    )
    for raw in cases:
        count = int(raw.sum()) + 5
        got_order, got_counts = dummy._compacted(jnp.asarray(raw), count, 6)
        want_order, want_counts = reference(site, raw, count, 6, 0)
        np.testing.assert_array_equal(np.asarray(got_order), want_order)
        np.testing.assert_array_equal(np.asarray(got_counts), want_counts)

    # 2. Non-divisible 3-device EP: 6 experts in 2 groups (G=3, V=3 -> block=9, own=6 per shard).
    ep_site = LowRankSite(1.0, group_size=3, variants=3)
    ep_lr = LowRank(ep_site, jnp.zeros((6, 8, 4)), jnp.zeros((6, 4, 8)))
    per_shard = np.asarray([
        [2, 0, 1, 3, 1, 2],
        [0, 2, 1, 1, 0, 3],
        [1, 1, 0, 0, 2, 1],
    ], np.int32)
    mesh3 = Mesh(np.asarray(jax.devices()[:3]), ("expert",))

    def shard_run(local_sizes):
        with _cache.EXCHANGED(new_value=("expert",)):
            order, counts = ep_lr._compacted(local_sizes[0], 12, 6)
            return order[None], counts[None]

    with jax.set_mesh(mesh3):
        ep_orders, ep_counts = jax.jit(
            jax.shard_map(shard_run, mesh=mesh3, in_specs=P("expert"), out_specs=(P("expert"), P("expert")))
        )(jnp.asarray(per_shard))
    for dev in range(3):
        want_o, want_c = reference(ep_site, per_shard[dev], 12, 6, dev * 6)
        np.testing.assert_array_equal(np.asarray(ep_orders)[dev], want_o)
        np.testing.assert_array_equal(np.asarray(ep_counts)[dev], want_c)

    # 3. Compiled sm103 HLO for grouped AdapterSet `LowRank.added` has zero `sort` instructions.
    from dew.nn.moe import expert_projection

    s = jax.ShapeDtypeStruct
    with generation.chosen(grouped_matmul="rime"):
        comp = lowered_for(
            lambda out, x, a, b, sz: LowRank(site, a, b).added(
                out, x, lambda r, w, c, sc=None, prior=None: expert_projection(
                    r, w, c, jnp.bfloat16, "auto", jax.lax.Precision.DEFAULT, scatter=sc, recipe=False), sz),
            (s((256, 128), jnp.bfloat16), s((256, 128), jnp.bfloat16),
             s((6, 128, 16), jnp.bfloat16), s((6, 16, 128), jnp.bfloat16), s((24,), jnp.int32)),
            "sm103",
        ).compile()
    (mod,) = hlo.compiled_modules(comp)
    sort_ops = [op.name for op in hlo.instructions(mod) if op.opcode == "sort"]
    assert not sort_ops, sort_ops


def test_compact_grouped_lora_stays_replicated_on_fsdp_and_keeps_muon_batch_axis():
    """A 4096-wide compact grouped LoRA (`[2, 4096, 16]` > `min_shard`) stays replicated under `Layout()`
    over `MeshSpec(fsdp=2)` with zero FSDP all-gathers in compiled `sm103` HLO, while retaining `'groups'`
    for Muon; sibling `(LOOP_ROWS, None, None)` write-control leaves follow the same replication rule."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.batch import unboxed
    from dew.mesh import DEFAULT_RULES, LOOP_ROWS
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.kernels import generation
    from dew.nn.sharding import abstract, boxed, boxed_axes, boxed_dispatches
    from dew.optim import muon_partition, muon_weight_dimension_numbers
    from dew.telemetry import instrumentation

    width, rank, experts = 4096, 16, 16
    model = CausalTransformer(
        vocab_size=32, emb_features=width, num_layers=1, num_heads=4, mlp_features=64,
        max_seq_len=8, tie_embeddings=False, dtype=jnp.bfloat16,
        mixture=Mixture(experts=experts, top_k=2),
    )
    toks = jax.ShapeDtypeStruct((2, 8), jnp.int32)
    base_abs = abstract(functools.partial(model.init, train=False), jax.random.key(0), toks)
    adapted = LoRA(rank=rank, modules=("experts.gate_proj", "experts.down_proj"),
                   expert_groups=2).apply(model, unboxed(base_abs), key=1)
    drawn_abs = abstract(functools.partial(adapted.model.init, train=False), jax.random.key(0), toks)
    axes_table = boxed_axes(drawn_abs)
    plain_abs = adapted.variables
    layout = Layout()
    gpu_mesh = MeshSpec(fsdp=2).build(generation.compile_only_gpus("sm103", count=2))

    # 1. Storage placement keeps [2, 4096, 16] and [2, 16, 4096] replicated, passes check/validate,
    #    and keeps sibling (LOOP_ROWS, None, None) write-control tables replicated too.
    with boxed(axes_table, boxed_dispatches(drawn_abs)):
        placed = layout.shardings(gpu_mesh, plain_abs)
        layout.check(plain_abs, placed, gpu_mesh)
        sharded_vars = jax.tree.map(
            lambda leaf, sh: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sh), plain_abs, placed)
        report = layout.validate(gpu_mesh, {"variables": sharded_vars})
        muon_dims = muon_weight_dimension_numbers(plain_abs["params"])
        muon_why = muon_partition(plain_abs["params"])
        loop_path = tuple(map(jax.tree_util.DictKey, ("params", "loop_write_0", "w_gate_u")))
        with boxed({("params", "loop_write_0", "w_gate_u"): (LOOP_ROWS, None, None)}):
            assert layout.leaf_spec(gpu_mesh, loop_path,
                                    jax.ShapeDtypeStruct((3, width, rank), jnp.float32)) == P()

    compact_paths = []
    for path, leaf in jax.tree_util.tree_flatten_with_path(plain_abs["params"])[0]:
        if path[-1].key in ("lora_A", "lora_B") and int(np.prod(leaf.shape)) >= layout.min_shard:
            compact_paths.append(path)
    assert len(compact_paths) == 2, compact_paths
    placed_params = dict(jax.tree_util.tree_flatten_with_path(placed["params"])[0])
    dims_flat = dict(jax.tree_util.tree_flatten_with_path(
        muon_dims, is_leaf=lambda leaf: isinstance(leaf, optax.contrib.MuonDimensionNumbers))[0])
    for path in compact_paths:
        assert placed_params[path].spec == P(), (path, placed_params[path])
        assert dims_flat[path] == optax.contrib.MuonDimensionNumbers((1,), (2,)), (path, dims_flat[path])
        assert muon_why[jax.tree_util.keystr(path)] == "muon", path
        assert f"params/{jax.tree_util.keystr(path, simple=True, separator='/')}" not in report.by_shape
    assert "groups" not in report.unbound, report.unbound

    # 2. Compiled sm103 forward+backward on MeshSpec(fsdp=2) emits zero FSDP all-gathers on compact factors.
    flat_p, _ = jax.tree_util.tree_flatten_with_path(sharded_vars["params"])
    flat_f = jax.tree.leaves(sharded_vars[FROZEN])
    factor_mask = ([path[-1].key in ("lora_A", "lora_B") and int(np.prod(leaf.shape)) >= layout.min_shard
                    for path, leaf in flat_p] + [False] * (len(flat_f) + 1))
    assert sum(factor_mask) == 2, factor_mask
    sharded_toks = jax.ShapeDtypeStruct((2, 8), jnp.int32, sharding=NamedSharding(gpu_mesh, P("fsdp", None)))
    with (jax.set_mesh(gpu_mesh), nn.logical_axis_rules(DEFAULT_RULES), generation.assumed("sm103"),
          boxed(axes_table, boxed_dispatches(drawn_abs))):
        comp = jax.jit(jax.value_and_grad(
            lambda p, f, t: jnp.sum(jnp.asarray(
                adapted.model.apply({FROZEN: f, "params": p}, t, train=True), jnp.float32))
        )).lower(sharded_vars["params"], sharded_vars[FROZEN], sharded_toks).compile()
    gathers = instrumentation.weight_gathers(comp, instrumentation.entry_weights(comp, factor_mask))
    assert sum(gathers.values()) == 0.0, gathers


def test_expert_lora_preserves_input_scale_wide_combine_and_routed_sum():
    """Follow-up contracts for MoE LoRA:
    (1) `k == 1` `Gathered` with `scales` keeps Llama 4 scale-then-contract BF16 rounding (`2^-7`);
    (2) `k == 1` `Combined` keeps live top-k weighted rank sums wide through `B` and FP32 `prior` (`2^-8`);
    (3) multi-group `Combined` stays on Rime `gather_row` under forced `routed_sum='rime'`."""
    from kernel_compile import lowered_for

    from dew.nn.expert_low_rank import LowRank, LowRankSite
    from dew.nn.expert_routes import Gathered, _inverted, expert_order
    from dew.nn.kernels import generation
    from dew.nn.kernels.combined import Combined
    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.nn.moe import Adapters, adapted_rows

    # 1. `k == 1` Gathered.scales preserves scale-then-contract BF16 rounding (`2^-7`, not `2^-7 + 2^-14`).
    x_sc = jnp.asarray([[1.0 + 2.0**-7, -1.0]], jnp.bfloat16)
    s_sc = jnp.asarray([1.0 + 2.0**-7], jnp.bfloat16)
    lr_sc = LowRank(LowRankSite(1.0, group_size=2), jnp.ones((1, 2, 1), jnp.bfloat16),
                    jnp.ones((1, 1, 1), jnp.bfloat16))
    rows_sc = Gathered(x_sc, jnp.asarray([0], jnp.int32), jnp.asarray([0], jnp.int32), scales=s_sc)
    ad_sc = Adapters((lr_sc, None, None), jnp.asarray([1, 0], jnp.int32), jnp.bfloat16, "xla",
                     jax.lax.Precision.DEFAULT)
    got_sc = ad_sc.added(0, rows_sc, jnp.zeros((1, 1), jnp.bfloat16))
    assert float(got_sc[0, 0]) == float(jnp.bfloat16(2.0**-7)), got_sc

    # 2. `k == 1` Combined with live top-k weights preserves full 24-bit FP32 rank sums through `B` and
    #    FP32 `prior` (`[1, 2^-8, 2^-18, 0]` against `prior = -(1 + 2^-8)` -> exact `2^-18`, exact 24-bit
    #    `d_B`), rounds non-BF16 FP32 `B = 1 + 2^-10` to `1.0`, and keeps `d_combined_mid` / live FP32
    #    route-weight gradients wide (`B=[1, 1]`, `ct=[1, 2^-8]` -> `d_weight == 1 + 2^-8`, not `1.0`).
    idx_c = jnp.asarray([[0, 1, 2, 3]], jnp.int32)
    ord_c = expert_order(idx_c.ravel(), 4)
    tab_c = _inverted(ord_c.slots).reshape(1, 4)
    sz_c = ord_c.runs(4)[1]
    wts_c = jnp.ones((1, 4), jnp.float32)
    b_non_bf16 = jnp.asarray([[[1.0 + 2.0**-10, 0.0]]], jnp.float32)

    def run_dense_comb(hid_, b_, wts_, prior_val: float):
        comb_ = Combined(ord_c.slots, tab_c, wts_, jax.lax.stop_gradient(wts_.ravel()[ord_c.slots]),
                         jnp.full((1, 2), -1.0, jnp.bfloat16))
        lr_ = LowRank(LowRankSite(1.0, group_size=4), jnp.asarray([[[1.0], [0.0]]], jnp.float32), b_)
        ad_ = Adapters((None, None, lr_), sz_c, jnp.bfloat16, "xla", jax.lax.Precision.DEFAULT)
        return adapted_rows(
            ad_, 2, hid_,
            lambda sc: jnp.full((1, 2), prior_val, jnp.float32 if sc.wide else jnp.bfloat16), comb_)

    hid_24 = jnp.asarray([[1.0, 0.0], [2.0**-8, 0.0], [2.0**-18, 0.0], [0.0, 0.0]], jnp.bfloat16)
    got_c, pull_c = jax.vjp(lambda h_, b_, w_: run_dense_comb(h_, b_, w_, -(1.0 + 2.0**-8)),
                            hid_24, b_non_bf16, wts_c)
    assert float(got_c[0, 0]) == float(jnp.bfloat16(2.0**-18)), got_c
    _, db_c, _ = pull_c(jnp.ones_like(got_c))
    assert db_c.dtype == jnp.float32 and float(db_c[0, 0, 0]) == float(
        np.float32(1.0) + np.float32(2.0**-8) + np.float32(2.0**-18)), db_c[0, 0, 0]
    # Non-BF16 FP32 `B = 1 + 2^-10` rounds to `bf16(1.0)` so `1.0 * bf16(B) - 1.0 == 0.0` (never `2^-10`).
    hid_one = jnp.asarray([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], jnp.bfloat16)
    got_q = run_dense_comb(hid_one, b_non_bf16, wts_c, -1.0)
    assert float(got_q[0, 0]) == 0.0, got_q
    # Wide `d_combined_mid`: `B = [1, 1]` and `ct = [1, 2^-8]` -> live FP32 `d_weight[0, 0] == 1 + 2^-8`.
    b_ones = jnp.asarray([[[1.0 + 2.0**-10, 1.0 + 2.0**-10]]], jnp.float32)
    _, pull_w = jax.vjp(lambda w_: run_dense_comb(hid_one, b_ones, w_, 0.0), wts_c)
    (dw_c,) = pull_w(jnp.asarray([[1.0, 2.0**-8]], jnp.bfloat16))
    assert dw_c.dtype == jnp.float32 and float(dw_c[0, 0]) == float(
        np.float32(1.0) + np.float32(2.0**-8)), dw_c[0, 0]

    # 3. Multi-group Combined stays on native Rime `gather_row` under forced `routed_sum='rime'`.
    s = jax.ShapeDtypeStruct
    down_ad, tok_s = _down_only_moe_model_adapter()
    abs_v = jax.tree.map(lambda a: s(a.shape, a.dtype), down_ad.variables)
    with (generation.chosen(grouped_matmul="rime", routed_sum="rime", attention="rime"),
          jax.default_matmul_precision("default")):
        mg_low = lowered_for(lambda v, t: down_ad.model.apply(v, t), (abs_v, tok_s), "sm103")
        gather_ops = reached_operations(
            mg_low, lambda op: rime_launch(op) if rime_launch(op) == "rime.gather_row" else None)
        assert len(gather_ops) >= 2, gather_ops
        mg_low.compile()


@pytest.mark.mesh(devices=2)
def test_down_only_lora_preserves_tensor_parallel_gated_fusion_and_vjp():
    """Down-only LoRA on `MeshSpec(tensor=2)` keeps `gated_shares` + fused paired gate+up SwiGLU on `sm103`
    (reducing `[slots, r]` adapter-A partials over tensor) and matches 1-device float64 forward and VJP."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.mesh import DEFAULT_RULES
    from dew.nn.expert_low_rank import LowRankSite
    from dew.nn.expert_routes import _inverted, expert_order
    from dew.nn.kernels import generation
    from dew.nn.sharding import abstract, boxed, boxed_axes, placing

    s = jax.ShapeDtypeStruct
    down_ad, tok_s = _down_only_moe_model_adapter()
    tp_gpu = MeshSpec(tensor=2).build(generation.compile_only_gpus("sm103", count=2))
    tp_vars = jax.tree.map(lambda a: s(a.shape, a.dtype), down_ad.variables)
    tp_toks = s(tok_s.shape, jnp.int32, sharding=NamedSharding(tp_gpu, P()))
    drawn_tp = abstract(functools.partial(down_ad.model.init, train=False), jax.random.key(0), tok_s)
    tp_axes = boxed_axes(drawn_tp)
    layout = Layout(min_shard=1)
    with boxed(tp_axes):
        tp_placed = layout.shardings(tp_gpu, tp_vars)
    sharded_tp = jax.tree.map(lambda a, sh: s(a.shape, a.dtype, sharding=sh), tp_vars, tp_placed)
    with (jax.set_mesh(tp_gpu), nn.logical_axis_rules(DEFAULT_RULES), placing(layout), boxed(tp_axes),
          generation.assumed("sm103"), generation.chosen(grouped_matmul="rime", routed_sum="rime",
                                                          attention="rime"),
          jax.default_matmul_precision("default")):
        tp_low = jax.jit(lambda v, t: down_ad.model.apply(v, t)).lower(sharded_tp, tp_toks)
        tp_rime, _, _, _ = _lowered_rime_and_shapes(tp_low)
        assert any(name == "rime.grouped_gmm" and n_out == 3 and ep == "swiglu"
                   for name, n_out, _, ep in tp_rime), tp_rime
        tp_low.compile()

    tp_cpu = MeshSpec(tensor=2).build(jax.devices()[:2])
    rng = np.random.default_rng(77)
    with jax.enable_x64(new_val=True):
        t_n, k_n, e_n, d_n, h_n = 4, 2, 4, 8, 8
        idx_t = jnp.asarray([[0, 2], [1, 3], [0, 3], [2, 1]], jnp.int32)
        ord_t = expert_order(idx_t.ravel(), e_n)
        tab_t = _inverted(ord_t.slots).reshape(t_n, k_n)
        sz_t = ord_t.runs(e_n)[1]
        x_t, gw_t, uw_t, dw_t, w_t, init_t, ct_t = _x64_gated_moe_inputs(rng, t_n, k_n, e_n, d_n, h_n)
        for gs in (1, e_n):
            a_t = jnp.asarray(rng.standard_normal((e_n // gs, h_n, 2)) * 0.25, jnp.float64)
            b_t = jnp.asarray(rng.standard_normal((e_n // gs, 2, d_n)) * 0.25, jnp.float64)
            vjp_fn = functools.partial(
                _down_only_gated_vjp, ord_t.slots, tab_t, sz_t, k_n, LowRankSite(0.75, group_size=gs))
            want_o, want_g = vjp_fn(x_t, gw_t, uw_t, dw_t, w_t, init_t, a_t, b_t, ct_t)
            with jax.set_mesh(tp_cpu), nn.logical_axis_rules(DEFAULT_RULES):
                got_o, got_g = jax.jit(vjp_fn)(x_t, gw_t, uw_t, dw_t, w_t, init_t, a_t, b_t, ct_t)
            assert_rows_near(got_o, want_o, f"tp_down_gs{gs}_out", scaled=1e-12)
            for idx_g, (gg, wg) in enumerate(zip(got_g, want_g, strict=True)):
                assert_rows_near(gg.reshape(-1, gg.shape[-1]), wg.reshape(-1, wg.shape[-1]),
                                 f"tp_down_gs{gs}_g{idx_g}", scaled=1e-12)


class _WideCallback:
    """Callback opting into `AcceptsWideCopy` so overflowing EP exchanges pass `WideCopy` leaves."""

    accepts_wide_copy = True

    def __init__(self, body):
        self._body = body

    def __call__(self, *args):
        return self._body(*args)


def _assert_wide_parity(out_w, grads_w, out_p, grads_p, label: str, *, scaled: float = 5e-2):
    """Assert finite nonzero output/grads match `out_p`/`grads_p` elementwise (widening only bf16)."""
    def cast(x):
        return np.asarray(x, np.float32 if x.dtype == jnp.bfloat16 else x.dtype)

    assert np.all(np.isfinite(cast(out_w)))
    assert all(np.all(np.isfinite(cast(g))) and np.any(cast(g) != 0) for g in grads_w)
    assert_rows_near(cast(out_w), cast(out_p), f"{label}_out", scaled=scaled)
    for idx_g, (gw, gp) in enumerate(zip(grads_w, grads_p, strict=True)):
        a_w, a_p = cast(gw), cast(gp)
        assert_rows_near(a_w.reshape(-1, a_w.shape[-1]), a_p.reshape(-1, a_p.shape[-1]),
                         f"{label}_g{idx_g}", scaled=scaled)


def _overflow_eval(ep_mesh, body, *, expect_wide: bool, inputs, in_specs, num_experts: int, ct):
    """Run forward (recording routes) + weighted-cotangent grad through `_exchange_shard`."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.kernels import generation
    from dew.nn.moe import _exchange_shard

    cb = _WideCallback(body) if expect_wide else body
    mapped = jax.shard_map(
        lambda x_, i_, *ps: _exchange_shard(cb, x_, i_, ps, None, num_experts=num_experts, axes=("expert",),
                                            output_dtype=jnp.bfloat16, capacity=None)[0],
        mesh=ep_mesh, in_specs=in_specs, out_specs=P("expert"), check_vma=False)
    grad_args = (0, *range(2, len(inputs)))
    with jax.set_mesh(ep_mesh):
        with generation.routes() as fwd_routes:
            out = jax.jit(mapped)(*inputs)
        grads = jax.jit(jax.grad(lambda *xs: jnp.sum(mapped(*xs).astype(jnp.float32) * ct),
                                 argnums=grad_args))(*inputs)
    return out, grads, fwd_routes


@pytest.mark.mesh(devices=4)
def test_overflow_adapter_set_wide_copy_and_2d_explicit_down_only_lora():
    """4D BF16 `AdapterSet` and MXFP8 `_recipe_chain` overflowing EP with `AcceptsWideCopy` (`WideCopy`
    parity) plus 2x2 Explicit `('tensor', 'fsdp')` down-only LoRA float64 VJP & independent-mask dropout."""
    from jax.sharding import Mesh, PartitionSpec as P

    from dew.nn.copies import WideCopy
    from dew.nn.expert_low_rank import LowRank, LowRankSite
    from dew.nn.moe import expert_projection

    ep_mesh, rng = Mesh(np.asarray(jax.devices()[:2]), ("expert",)), np.random.default_rng(81)
    shards, count, top_k, width, experts, variants = 2, 16, 2, 8, 4, 3
    x_ep = jnp.asarray(rng.standard_normal((shards * count, width)) * 0.25, jnp.bfloat16)
    idx_ep = jnp.asarray(rng.integers(0, 6, size=(shards * count, top_k)), jnp.int32)
    w_ep = jnp.asarray(rng.standard_normal((experts, width, width)) * 0.25, jnp.bfloat16)
    a_4d = jnp.asarray(rng.standard_normal((2, variants, width, 2)) * 0.25, jnp.bfloat16)
    b_4d = jnp.asarray(rng.standard_normal((2, variants, 2, width)) * 0.25, jnp.bfloat16)
    ct_ep = jnp.asarray(rng.standard_normal((*idx_ep.shape, width)), jnp.float32)
    site_4d = LowRankSite(0.5, group_size=2, variants=variants)

    ep_args = (x_ep, idx_ep, w_ep, a_4d, b_4d)
    ep_specs = (P("expert"), P("expert"), P("expert"), P(), P())

    def _body_ep(*, expect_wide: bool):
        def body(rows, sizes, _ids, params):
            bank, a_cur, b_cur = params
            if expect_wide:
                assert isinstance(a_cur, WideCopy) and isinstance(b_cur, WideCopy)
            base = expert_projection(rows, bank, sizes.reshape(-1, variants).sum(axis=1), jnp.bfloat16,
                                     "xla", jax.lax.Precision.DEFAULT)
            return LowRank(site_4d, a_cur, b_cur).added(
                base, rows, lambda r, f, c, sc=None, prior=None: expert_projection(
                    r, f, c, jnp.bfloat16, "xla", jax.lax.Precision.DEFAULT, scatter=sc, recipe=False),
                sizes), ()
        return body

    (out_w, g_w), (out_p, g_p) = (
        _overflow_eval(ep_mesh, _body_ep(expect_wide=w), expect_wide=w, inputs=ep_args, in_specs=ep_specs,
                       num_experts=experts * variants, ct=ct_ep)[:2] for w in (True, False))
    _assert_wide_parity(out_w, g_w, out_p, g_p, "wide_copy_ep")
    _assert_overflow_mxfp8_recipe_chain_wide_copy(ep_mesh, rng)
    _assert_explicit_2d_down_only_lora(rng)


def _assert_explicit_2d_down_only_lora(rng):
    """2x2 Explicit `('tensor', 'fsdp')` gated map float64 VJP and independent dropout across 3 nestings."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.nn.activations import gated_product
    from dew.nn.dropout import kept
    from dew.nn.expert_low_rank import LowRankSite
    from dew.nn.expert_routes import _inverted, expert_order, slot_tokens

    mesh_2d = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("tensor", "fsdp"),
                   axis_types=(AxisType.Explicit, AxisType.Explicit))
    with jax.enable_x64(new_val=True):
        t_n, k_n, e_n, d_n, h_n = 4, 2, 4, 8, 8
        ord_2 = expert_order(jnp.asarray([[0, 2], [1, 3], [0, 3], [2, 1]], jnp.int32).ravel(), e_n)
        tab_2, sz_2 = _inverted(ord_2.slots).reshape(t_n, k_n), ord_2.runs(e_n)[1]
        x_2, gw_2, uw_2, dw_2, w_2, init_2, ct_2 = _x64_gated_moe_inputs(rng, t_n, k_n, e_n, d_n, h_n)
        a_2 = jnp.asarray(rng.standard_normal((e_n, h_n, 2)) * 0.25, jnp.float64)
        b_2 = jnp.asarray(rng.standard_normal((e_n, 2, d_n)) * 0.25, jnp.float64)
        vals = (x_2, gw_2, uw_2, dw_2, w_2, init_2, a_2, b_2, ct_2)
        specs_2d = (P(), P(None, None, "tensor"), P(None, None, "tensor"), P(None, "tensor", "fsdp"),
                    P(), P(None, "fsdp"), P(None, "tensor", None), P(None, None, "fsdp"), P(None, "fsdp"))
        vjp_2d = functools.partial(
            _down_only_gated_vjp, ord_2.slots, tab_2, sz_2, k_n, LowRankSite(0.75, group_size=1))
        want_o, want_g = vjp_2d(*vals)
        with jax.set_mesh(mesh_2d):
            placed = tuple(jax.device_put(v, NamedSharding(mesh_2d, s))
                           for v, s in zip(vals, specs_2d, strict=True))
            got_o, got_g = jax.jit(vjp_2d)(*placed)
        assert got_o.sharding.spec == P(None, "fsdp"), got_o.sharding.spec
        _assert_wide_parity(got_o, got_g, want_o, want_g, "explicit_2d_down", scaled=1e-12)
        drop_key, keep = jax.random.key(99), 0.5
        mask_0, mask_1 = (kept(jax.random.fold_in(drop_key, s), keep, (t_n * k_n, h_n // 2)) for s in (0, 1))
        assert not np.array_equal(np.asarray(mask_0), np.asarray(mask_1))
        full_mask, tok_idx = jnp.concatenate([mask_0, mask_1], axis=-1), slot_tokens(ord_2.slots, k_n)

        def indep_fwd(rx, rg, ru, rd, rwt, rini, ra, rb):
            rows, hi = rx[tok_idx], jax.lax.Precision.HIGHEST
            hid = gated_product("swiglu")(jax.lax.ragged_dot(rows, rg, sz_2, precision=hi),
                                          jax.lax.ragged_dot(rows, ru, sz_2, precision=hi))
            dropped = jax.lax.select(full_mask, hid / jnp.asarray(keep, hid.dtype), jnp.zeros_like(hid))
            mid = jax.lax.ragged_dot(dropped, ra, sz_2, precision=hi) * 0.75
            total = (jax.lax.ragged_dot(hid, rd, sz_2, precision=hi)
                     + jax.lax.ragged_dot(mid, rb, sz_2, precision=hi))[tab_2]
            return rini + jnp.sum(total * rwt[:, :, None], axis=1)

        indep_o, indep_pull = jax.vjp(indep_fwd, *vals[:-1])
        indep_g = indep_pull(ct_2)
        with pytest.raises(AssertionError):
            assert_rows_near(np.asarray(indep_o), np.asarray(want_o), "drop_differs", scaled=1e-6)
        drop_site = LowRankSite(0.75, rate=0.5, group_size=1)
        fsdp_fwd = jax.shard_map(
            lambda *xs: _down_only_gated_fwd(ord_2.slots, tab_2, sz_2, k_n, drop_site, *xs, key=drop_key),
            mesh=mesh_2d, axis_names={"fsdp"},
            in_specs=(P(), P(), P(), P(None, None, "fsdp"), P(), P(None, "fsdp"), P(), P(None, None, "fsdp")),
            out_specs=P(None, "fsdp"), check_vma=False)
        all_manual_fwd = jax.shard_map(
            lambda *xs: _down_only_gated_fwd(
                ord_2.slots, tab_2, sz_2, k_n, drop_site, *xs, key=drop_key, partial=("tensor",)),
            mesh=mesh_2d, axis_names={"tensor", "fsdp"}, in_specs=specs_2d[:-1],
            out_specs=P(None, "fsdp"), check_vma=True)
        with jax.set_mesh(mesh_2d):
            for label, fn in (
                ("explicit_2d_drop", functools.partial(
                    _down_only_gated_vjp, ord_2.slots, tab_2, sz_2, k_n, drop_site, key=drop_key)),
                ("nested_fsdp_drop", lambda *xs: (lambda o, p: (o, p(xs[-1])))(*jax.vjp(fsdp_fwd, *xs[:-1]))),
                ("all_manual_drop", lambda *xs: (
                    lambda o, p: (o, p(xs[-1])))(*jax.vjp(all_manual_fwd, *xs[:-1]))),
            ):
                _assert_wide_parity(*jax.jit(fn)(*placed), indep_o, indep_g, label, scaled=1e-12)


def _assert_overflow_mxfp8_recipe_chain_wide_copy(ep_mesh, rng):
    """Overflowing EP (`WideCopy`) MXFP8 `_recipe_chain` takes the 2-GEMM chain with plain-array parity."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.copies import WideCopy
    from dew.nn.kernels import generation
    from dew.nn.moe import gated_experts
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics, projection_role

    x_rc = jnp.asarray(rng.standard_normal((32, 32)) * 0.25, jnp.bfloat16)
    idx_rc = jnp.asarray(rng.integers(0, 2, size=(32, 2)), jnp.int32)
    g_rc, u_rc, d_rc = (jnp.asarray(rng.standard_normal((4, 32, 32)) * 0.25, jnp.bfloat16) for _ in range(3))
    ct_rc = jnp.asarray(rng.standard_normal((*idx_rc.shape, 32)), jnp.float32)
    prec = Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe="mxfp8"))
    rc_args, rc_specs = (x_rc, idx_rc, g_rc, u_rc, d_rc), (P("expert"),) * 5

    def _body_rc(*, expect_wide: bool):
        def body(rows, sizes, _ids, params):
            g_w, u_w, d_w = params
            if expect_wide:
                assert all(isinstance(leaf, WideCopy) for leaf in (g_w, u_w, d_w))
            return (gated_experts(rows, g_w, u_w, d_w, sizes, jnp.bfloat16, "auto",
                                  jax.lax.Precision.DEFAULT, "swiglu", None), ())
        return body

    with generation.run_precision(prec), projection_role("experts"):
        (out_w, g_w, fwd_routes), (out_p, g_p, _) = (
            _overflow_eval(ep_mesh, _body_rc(expect_wide=w), expect_wide=w, inputs=rc_args, in_specs=rc_specs,
                           num_experts=4, ct=ct_rc) for w in (True, False))
    fwd_choices = {r.choice for r in fwd_routes}
    assert len([r for r in fwd_routes if r.choice is generation.Choice.MXFP8]) == 2, fwd_routes
    assert generation.Choice.SWIGLU not in fwd_choices and generation.Choice.GROUPED_MATMUL not in fwd_choices
    _assert_wide_parity(out_w, g_w, out_p, g_p, "wide_copy_mxfp8")
