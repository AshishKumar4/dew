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
