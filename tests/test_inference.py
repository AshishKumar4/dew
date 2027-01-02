"""Inference: a run directory through to a sample.

A run writes its resolved config as `run.json` next to its checkpoints;
`TextToImage.from_run` builds the objective from it the way the recipe did
and restores the weights, and `from_pretrained` is the same on a pulled hub
snapshot. Everything here drives the real pipeline from a checkpoint the
trainer has just written.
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
from diffusion_stubs import STUB_TEXT
from model_support import attending

import dew
import dew.nn.backbones  # registers the models
from dew.config import MetricConfig, ObjectiveConfig, TrainerConfig
from dew.config.diffusion import DiffusionRunConfig
from dew.data import ByteTokenizer, presets
from dew.data.dataset import Loader
from dew.data.images import CAPTIONS
from dew.data.sources import source
from dew.diffusion.presets import EDM, Flow
from dew.eval.images import CLIPDistance
from dew.inference import RunProcessor, TextToImage
from dew.inputs import TextCondition
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.dit import SimpleDiT
from dew.objectives.diffusion.objective import DiffusionObjective
from dew.registry import ModelConfig, to_record
from dew.sampling import CFG, Euler
from dew.training import Checkpoints, Keep, LocalTracker, Trainer

RES = 8
MODEL = {"patch_size": 4, "emb_features": 16, "num_layers": 1, "num_heads": 2, "mlp_ratio": 1}


_DEFAULT_RUN_CONFIG_PRESET = EDM()


def run_config(directory, preset=_DEFAULT_RUN_CONFIG_PRESET, encoder=STUB_TEXT, checkpoint="stub-clip"):
    """The resolved config of a tiny conditional DiT run in `directory`; the
    text condition names the registered stub encoder by default."""
    return DiffusionRunConfig(
        model=ModelConfig(functools.partial(SimpleDiT, **{**MODEL, "dtype": "float32"})),
        data=source("tfds://oxford_flowers102").pipe(presets.images, RES, batch=8),
        trainer=TrainerConfig(checkpoint_dir=str(directory), steps=2, keep=Keep(latest=1)),
        preset=preset, text=TextCondition(encoder=encoder, checkpoint=checkpoint),
        objective=ObjectiveConfig(functools.partial(DiffusionObjective, solver=Euler(),
                                                    steps=3)))


def stating(config, **fields):
    """`config` with its objective stating `fields` beside what it states."""
    return dataclasses.replace(config, objective=config.objective.with_fields(**fields))


_DEFAULT_MAKE_RUN_PRESET = EDM()


def make_run(
    directory, preset=_DEFAULT_MAKE_RUN_PRESET, encoder=STUB_TEXT, checkpoint="stub-clip", steps=2, **stated
):
    """`steps` training steps of the tiny conditional DiT, its checkpoint and
    its `run.json` in `directory`, as the recipe leaves them: the objective is
    the config's own build, stating `stated` beside its own fields. A
    directory that already holds the run resumes it to `steps`."""
    config = stating(run_config(directory, preset, encoder, checkpoint), **stated)
    objective = config.build()
    encoder = objective.inputs.conditions["textcontext"].encoder
    images = np.tile(np.linspace(0, 255, RES, dtype=np.float32)[None, :, None, None],
                     (8, 1, RES, 3)).astype(np.uint8)
    batch = {"image": images, "text": encoder.tokenize(["a", "b", "c", "d", "e", "f", "g", "h"])}

    checkpoints = Checkpoints(str(directory), keep=1)
    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.PRNGKey(0),
                      checkpoints=checkpoints)
    stream = Loader(train=lambda partition: Replaying(lambda position: batch), val=None, records=None,
                    batch=8)
    state = trainer.fit(stream,
                        steps=steps, log_every=100, checkpoint_every=steps)
    checkpoints.wait()
    config.save(str(directory))
    return objective, state


TINY_CLIP = str(Path(__file__).parent / "fixtures" / "clip" / "tiny")


def validated_run(directory, *, validates: bool, **fields):
    """Two steps of the tiny conditional DiT on a real tiny CLIP's text, `fields` replacing the run's
    own, scored by the metrics the run builds for data that `validates` or does not, and validated at
    its end on one held-out batch where it does: the scalars its tracker logged, and its last
    checkpointed step."""
    config = dataclasses.replace(run_config(directory, encoder="clip_text", checkpoint=TINY_CLIP), **fields)
    objective = config.build()
    encoder = objective.inputs.conditions["textcontext"].encoder
    images = np.tile(np.linspace(0, 255, RES, dtype=np.float32)[None, :, None, None],
                     (8, 1, RES, 3)).astype(np.uint8)
    # As a run's data holds it (`DiffusionObjective.data`): the captions' tokens and the captions as text.
    captions = ["a", "b", "c", "d", "e", "f", "g", "h"]
    batch = {"image": images, "text": encoder.tokenize(captions), CAPTIONS: np.asarray(captions)}
    data = Loader(train=lambda partition: Replaying(lambda position: batch),
                  val=(lambda partition: iter([batch])) if validates else None, records=None, batch=8)
    checkpoints = Checkpoints(str(directory / "checkpoints"), keep=1)
    with LocalTracker(directory / "tracking") as tracker:
        trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.PRNGKey(0),
                          checkpoints=checkpoints, tracker=tracker)
        try:
            # As `RunConfig.train` scores them: each split's named metrics, or the kind's own.
            suites = config.evaluation_suites(data, None)
            trainer.fit(data, steps=2, log_every=100, checkpoint_every=2, validation=suites,
                        metrics=config.validation_metrics(validates=data.val is not None) if suites is None
                        else ())
        finally:
            checkpoints.wait()
    with LocalTracker(directory / "tracking") as journal:
        return journal.scalars(), checkpoints.latest


@attending("reference")
def test_an_image_run_validates_on_clip_by_default_with_the_model_its_metric_names(tmp_path, monkeypatch):
    """An image run's default metric is CLIP's distance where its data validates: the run trains,
    validates and logs `val/clip_similarity` from the CLIP its metric names, here the committed tiny
    one, given on the command line (`MetricConfig(functools.partial(CLIPDistance, modelname=...))`, what
    the default holds with the published model, which only a download reads). Data with no validation split
    builds no default metric and trains."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # Named as a command line names it: one JSON list of the metrics' records.
    named = DiffusionRunConfig.cli(["--val-metrics", json.dumps([{"name": "clip",
                                                                  "fields": {"modelname": TINY_CLIP}}])])
    assert named.val_metrics == (MetricConfig(functools.partial(CLIPDistance,
                                                                modelname=TINY_CLIP)),)
    scalars, _ = validated_run(tmp_path / "named", validates=True, val_metrics=named.val_metrics)
    final = {name: value for step, values in scalars if step == 2 for name, value in values.items()}
    assert 0.0 <= final["val/clip_similarity"] <= 2.0
    assert run_config(tmp_path).validation_metrics(validates=True)[0].name == "clip_similarity"
    scalars, latest = validated_run(tmp_path / "unvalidated", validates=False)
    assert latest == 2 and not any(name.startswith("val/") for _, values in scalars for name in values)


def make_lm_run(directory, *, mesh=None, ema_decay=0.9, max_seq_len=16, fields=None):
    """Two training steps of a tiny byte-level decoder, its checkpoints, whose
    record names the byte tokenizer it decodes through, and the `run.json` the
    LM recipe writes: the resolved model, tokenizer and budget.
    `max_seq_len` is the model's window, which training at 9 ids does not
    reach; `fields` override the decoder's shape."""
    import json

    from dew.objectives.lm import LMObjective, Samples
    from dew.sampling import Sampling
    from dew.training import MeshSpec

    fields = {"vocab_size": 256, "emb_features": 16, "num_layers": 1, "num_heads": 2, "head_dim": 8,
              "mlp_features": 32, "max_seq_len": max_seq_len, **(fields or {})}
    model_config = ModelConfig(functools.partial(CausalTransformer, **{**fields,
                                                    "dtype": "float32"}))
    objective = LMObjective(model_config.build(), 8, ema_decay=ema_decay,
                            samples=Samples([1, 2, 3], 4,
                                            sampling=Sampling(temperature=0, eos_token_ids=255)),
                            processor=RunProcessor(ByteTokenizer()))
    rng = np.random.RandomState(0)
    batch = {"text": rng.randint(1, 250, (8, 9)).astype(np.int32)}

    checkpoints = Checkpoints(str(directory), keep=1)
    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.PRNGKey(0), checkpoints=checkpoints,
                      mesh=MeshSpec() if mesh is None else mesh)
    stream = Loader(train=lambda partition: Replaying(lambda position: batch), val=None, records=None,
                    batch=8)
    state = trainer.fit(stream,
                        steps=2, log_every=100, checkpoint_every=2)
    checkpoints.wait()
    (directory / "run.json").write_text(json.dumps({
        "objective": "lm", "model": to_record(model_config, ModelConfig), "tokenizer": "byte",
        "max_new_tokens": 4, "sampling": dataclasses.asdict(objective.samples.sampling),
        "ema_decay": ema_decay, "data": {"seq_len": 8}}))
    return objective, state


LAYOUT_SEEDS = 128
"""The layout sites' declared seeds, sized by `seeds_for` paired with each layout's draw on armada's CPUs:
128 for every layout (fsdp-stage's on two machines, the others' on one), a sizing that took 17 to 55 s of
each case's run when the case sized itself (row 4341)."""


@attending("reference")
@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("spec", [{"sequence": 2}, {"fsdp": 2, "stage": 2}, {"tensor": 2, "sequence": 2}],
                         ids=["sequence", "fsdp-stage", "tensor-sequence"])
def test_a_run_samples_on_every_trainer_layout_what_one_device_samples(tmp_path, spec):
    """A trained decoder placed on each layout the trainer runs, a sequence axis, a pipeline's stage axis
    and their products, draws what it draws on one device, on par with that draw against its float64
    twin (check 1); a server on the layout serves what a call draws (ledger 1817)."""
    from arm_arithmetic import widened
    from reference_error import as_given, assert_as_exact

    from dew.inference import Server
    from dew.sampling import Sampling
    from dew.training import Layout, MeshSpec

    run = tmp_path / "run"
    run.mkdir()
    make_lm_run(run, ema_decay=None, fields={"num_layers": 2})
    layout = Layout(min_shard=1, tolerance=1.0)
    sampling = Sampling(temperature=1.0, eos_token_ids=255)
    devices = jax.devices()[:4]
    alone = dew.pipeline(str(run), mesh=MeshSpec().build(devices[:1]), layout=layout)
    placed = dew.pipeline(str(run), mesh=MeshSpec(**spec).build(devices), layout=layout)
    wide = dataclasses.replace(alone, model=alone.model.clone(dtype=jnp.float64),
                               variables=widened(alone.variables))

    def draw(seed):
        return (np.asarray([2 * seed, 2 * seed + 1]),)

    def drawn(task, dtype="float32"):
        @as_given
        def likelihoods(keys):
            with jax.enable_x64(new_val=dtype == "float64"):
                return tuple(task("the ", 4, key=int(key), sampling=sampling).host().raw_log_probs
                             for key in keys)

        return likelihoods

    @as_given
    def served(keys):
        tickets = [server.submit("the ", 4, key=int(key)) for key in keys]
        server.run()
        return tuple(ticket.result().host().raw_log_probs for ticket in tickets)

    label = f"sampled on {spec}"
    assert_as_exact(drawn(placed), drawn(alone), draw, label, seeds=LAYOUT_SEEDS,
                    truth_fn=drawn(wide, "float64"))
    server = Server.from_task(dataclasses.replace(placed, sampling=sampling), slots=2, capacity=16)
    assert_as_exact(served, drawn(alone), draw, label, seeds=LAYOUT_SEEDS, truth_fn=drawn(wide, "float64"))


def make_block_run(directory, fixture="diffusion-gemma-workflow", scale=0.0, tokenizer="byte",
                   pad_token_id=0, subclass=None):
    """A block-diffusion run directory: a committed DiffusionGemma fixture's
    weights under a checkpoint that records the objective, its `pad_token_id`
    and the tokenizer `tokenizer` names, each parameter moved by `scale` times
    a seeded normal draw (a stand-in for training, `model_support.moved`); returns the objective and
    the saved state. The default fixture reads images and is the published
    layout's own; `diffusion-gemma-sft` is Google's dense text-only model,
    which transformers' class cannot build, so its export is refused. Where `subclass` is given, the run
    trains the fixture's model as an instance of it (`model_support.as_subclass`)."""
    from pathlib import Path

    from model_support import as_subclass, moved

    from dew.data.text import tokenizer_for
    from dew.interop import Pretrained
    from dew.objectives.diffusion.block import BlockDiffusionObjective

    fixture = Path(__file__).resolve().parent / "fixtures/hf" / fixture
    bundle = Pretrained.load(str(fixture), dtype="float32", max_seq_len=32)
    model = bundle.model if subclass is None else as_subclass(bundle.model, subclass)
    objective = BlockDiffusionObjective(model, prompt_length=3, variables=bundle.variables,
                                        pad_token_id=pad_token_id,
                                        processor=RunProcessor(tokenizer_for(tokenizer)))
    state = Trainer(objective, optax.sgd(0.01), key=jax.random.PRNGKey(2)).initial_state()
    if scale:
        params = moved(state.variables["params"], jax.random.key(5), scale)
        state = state.replace(variables={**state.variables, "params": params})
    checkpoints = Checkpoints(str(directory))
    checkpoints.save(0, state, None, artifact=objective.inference_record())
    checkpoints.wait()
    return objective, state


def make_masked_run(directory, *, named=True, processor=RunProcessor):
    """A masked-diffusion run directory: the committed llada-tiny weights under
    a checkpoint that records the objective and its byte tokenizer."""
    from pathlib import Path

    from dew.diffusion.discrete import MDLM
    from dew.interop import Pretrained
    from dew.objectives.diffusion.masked import MaskedDiffusionObjective

    fixture = Path(__file__).resolve().parent / "fixtures/hf/llada-tiny"
    source = Pretrained.load(fixture, dtype="float32")
    model = source.model if named else source.model.clone(mask_token_id=None)
    objective = MaskedDiffusionObjective(model, MDLM(mask_id=120)(), 8,
                                         variables=source.variables, ema_decay=None,
                                         processor=processor(ByteTokenizer()))
    state = Trainer(objective, optax.sgd(0.05), key=jax.random.PRNGKey(19)).initial_state()
    checkpoints = Checkpoints(str(directory))
    checkpoints.save(0, state, None, artifact=objective.inference_record())
    checkpoints.wait()


@pytest.mark.parametrize("make,task_type,prompt,budget", [
    (make_lm_run, "TextGeneration", "the ", None),
    (make_block_run, "BlockGeneration", [[1, 5, 7]], 3),
    (make_masked_run, "MaskedGeneration", "ab", None),
    # A bidirectional decoder that names no mask token trains under its process's, and reloads under it.
    (functools.partial(make_masked_run, named=False), "MaskedGeneration", "ab", None)])
def test_every_saved_text_kind_constructs_through_its_own_task_class(
        tmp_path, make, task_type, prompt, budget):
    """`dew.pipeline` is the dispatch and nothing else: for each saved text
    kind the task class's own `from_run` builds the same task from the same
    run directory, and both draw the same text at the same seed."""
    from dew.inference import tasks

    make(tmp_path)
    front = dew.pipeline(str(tmp_path), ema=False)
    direct = getattr(tasks, task_type).from_run(str(tmp_path), ema=False)
    assert type(direct) is type(front) is getattr(tasks, task_type)
    drawn = direct(prompt, budget, key=5)
    expected = front(prompt, budget, key=5)
    np.testing.assert_array_equal(drawn.host().tokens, expected.host().tokens)
    assert direct.decode(drawn) == front.decode(expected)
    assert all(isinstance(row, str) for row in direct.decode(drawn))


@dataclasses.dataclass(frozen=True)
class Shouting(RunProcessor):
    """A user's processor: the run tokenizer's over each text in upper case, `mark` after it."""

    mark: str = ""

    def encode(self, text, *, specials):
        return super().encode(text.upper() + self.mark, specials=specials)


def test_a_run_whose_processor_extends_the_run_tokenizers_reloads_with_it(tmp_path):
    """A run saved with a user's own subclass of the run tokenizer's processor loads with that class, its
    fields and the run's tokenizer, under the package the load trusts; it loaded with the base one, which
    encodes as the run never did."""
    from dew.inference import tasks

    processor = functools.partial(Shouting, mark="!")
    make_masked_run(tmp_path, processor=processor)
    task = tasks.MaskedGeneration.from_run(str(tmp_path), ema=False, trust=(__name__,))
    assert type(task.processor) is Shouting
    assert task.processor.encode("ab", specials=False) == processor(ByteTokenizer()).encode(
        "ab", specials=False) != RunProcessor(ByteTokenizer()).encode("ab", specials=False)


def test_a_task_of_no_conditions_prepares_as_many_samples_as_its_arrays_hold():
    """A task that reads no condition takes its samples' count from the arrays beside them: one of one
    sample's shape is one sample, whose height was read as so many, and a single one is shared by every
    sample of another's; two that hold different counts are refused."""
    from flax import linen as nn

    from dew.diffusion import DirectPredictionTransform, FlowMatchingScheduler, Process
    from dew.inputs import Field, InputSpec
    from dew.sampling import Euler

    class Scaled(nn.Module):
        @nn.compact
        def __call__(self, x, time, train=False):
            return x * self.param("scale", nn.initializers.ones, ())

    shape = (3, 2, 1)
    task = TextToImage(Scaled(), Process(FlowMatchingScheduler(), DirectPredictionTransform()),
                       InputSpec(Field("image", shape)), {"params": {"scale": jax.numpy.ones(())}}, steps=1,
                       guidance=None, solver=Euler())

    def held(count):
        return np.linspace(-1, 1, count * 6, dtype=np.float32).reshape(count, *shape)

    def noised(**arrays):
        return np.asarray(task.prepare(conditions={}, key=0, **arrays).noise)

    np.testing.assert_array_equal(noised(initial=held(1)[0]), held(1))
    np.testing.assert_array_equal(noised(initial=held(4)), held(4))
    shared = noised(image=held(1)[0], noise=held(4))
    np.testing.assert_array_equal(shared, noised(image=np.broadcast_to(held(1), (4, *shape)), noise=held(4)))
    with pytest.raises(ValueError):
        noised(image=held(2), noise=held(3))


@attending("reference")
def test_an_image_server_answers_each_request_as_its_own_call_whatever_it_is_served_beside(tmp_path):
    """Two requests of one prompt and steps whose keys are of two PRNG implementations, or both RBG's, queued
    together, each draw what their lone calls draw, where two of Philox's share one pass; one of more prompts
    than a pass holds is refused as it is submitted, the queue served all the same; and a guide that is a
    weaker model alone walks prepared conditions without an unconditional branch."""
    from dew.inference import ScoringServer
    from dew.inference.images import ImageRequest
    from dew.sampling import DDIM
    from dew.sampling.guidance import Autoguidance

    saved_clip_run(tmp_path)
    pipe = TextToImage.from_run(str(tmp_path), ema=False)
    server = ScoringServer.from_task(*pipe.scoring(images=2))
    keys = [jax.random.key(3), jax.random.key(3, impl="rbg")]
    futures = [server.submit(ImageRequest("a bird", key, steps=2)) for key in keys]
    with pytest.raises(ValueError):
        server.submit(ImageRequest(["a bird", "a cat", "a dog"], keys[0], steps=2))
    server.run()
    for key, future in zip(keys, futures, strict=True):
        alone = pipe(["a bird"], key=key, steps=2).host().images
        np.testing.assert_array_equal(future.result().host().images, alone)
    assert not np.array_equal(*(future.result().host().images for future in futures))

    # An RBG's draws mapped over two keys are the first's alone. Over one noise, the draws between a
    # stochastic walk's first step and its last, which draws none, are what parts two requests.
    solver = DDIM(eta=1.0)
    stochastic = ScoringServer.from_task(*pipe.scoring(images=2, solver=solver, steps=4))

    def asked(keys):
        return [stochastic.submit(ImageRequest("a bird", key, prepare_key=1)) for key in keys]

    pair = [jax.random.key(seed, impl="rbg") for seed in (5, 6)]
    noised = pipe.prepare(["a bird"], key=1, steps=4)
    walked = [pipe(noised, key=key, steps=4, solver=solver).host().images for key in pair]
    assert not np.array_equal(*walked)
    for order in ([0, 1], [1, 0]):
        futures = asked(pair[index] for index in order)
        stochastic.run()
        for index, future in zip(order, futures, strict=True):
            np.testing.assert_array_equal(future.result().host().images, walked[index])

    # Another implementation's draws map over its keys, so two requests of one share a pass, each its own.
    futures = asked(jax.random.key(seed, impl="philox4x32") for seed in (5, 6))
    stochastic.step()
    assert all(future.done() for future in futures)
    assert not np.array_equal(*(future.result().host().images for future in futures))

    prepared = dataclasses.replace(pipe.prepare(["a bird"], key=1, steps=2), unconditional=None)
    guided = dataclasses.replace(pipe, variables={**pipe.variables, "guide": {
        name: tree for name, tree in pipe.variables.items() if name not in ("encoders", "autoencoder")}})
    alone = pipe(prepared, key=2, steps=2, guidance=None).host().images
    # The guide is the model itself, so nothing parts them to scale and the walk it guides is the model's own.
    np.testing.assert_array_equal(
        guided(prepared, key=2, steps=2, guidance=Autoguidance(2.0, pipe.model)).host().images, alone)


def saved_clip_run(directory):
    """A text-to-image run with a bf16 CLIP, as the published hybrid DiT has, after one training step,
    saved in `directory` with its inference record: its config, objective and state."""
    from pathlib import Path

    config = stating(dataclasses.replace(
        run_config(directory, preset=Flow()),
        text=TextCondition(encoder="clip_text", checkpoint=str(Path(__file__).parent / "fixtures/clip/tiny"),
                           dtype="bfloat16")), guidance=CFG(5.0), ema_decay=None)
    objective = config.build()
    trainer = Trainer(objective, optax.adam(1e-2), key=jax.random.key(0))
    state = trainer.initial_state()
    batch = {"image": np.full((jax.device_count(), RES, RES, 3), 180, np.uint8),
             **objective.inputs.tokenize(["a bird"] * jax.device_count())}
    state, *_ = trainer.compile(state, batch)(state, batch)
    checkpoints = Checkpoints(str(directory))
    checkpoints.save(1, state, None, artifact=objective.inference_record())
    checkpoints.wait()
    return config, objective, state


@attending("reference")
def test_a_restored_task_reads_the_training_steps_blank_to_the_bit(tmp_path):
    """Fit, save, restore, sample: the restored task's unconditional branch is the one the training
    step encoded (`DiffusionObjective.blank_conditions` over the step's own towers), to the bit, with a
    bf16 CLIP as the published hybrid DiT has, and the task samples as the objective's own does."""
    _, objective, state = saved_clip_run(tmp_path)
    original = objective.pipeline(state, ema=False)
    restored = TextToImage.from_run(str(tmp_path), ema=False)

    prepared = restored.prepare(["a bird", "a cat"], key=0, steps=8)
    stepped = jax.jit(objective.blank_conditions)(state.variables, prepared.conditions)
    for actual, expected in zip(jax.tree.leaves(prepared.unconditional), jax.tree.leaves(stepped),
                                strict=True):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    np.testing.assert_array_equal(restored(["a bird", "a cat"], steps=8, key=0).host().images,
                                  original(["a bird", "a cat"], steps=8, key=0).host().images)
