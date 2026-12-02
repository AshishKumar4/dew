"""Inference: a run directory through to a sample.

A run writes its resolved config as `run.json` next to its checkpoints;
`TextToImage.from_run` builds the objective from it the way the recipe did
and restores the weights, and `from_pretrained` is the same on a pulled hub
snapshot. Everything here drives the real pipeline from a checkpoint the
trainer has just written.
"""

import contextlib
import dataclasses
import datetime
import functools
import json
import logging
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Replaying
from diffusion_stubs import STUB_TEXT
from model_support import attending
from reference_error import assert_computes_the_oracle
from steady_state import steady_state

import dew
import dew.nn.backbones  # registers the models
from dew import registry
from dew.artifacts import VideoGrid
from dew.batch import merge
from dew.config import MetricConfig, ObjectiveConfig, TrainerConfig
from dew.config.diffusion import DiffusionRunConfig
from dew.data import ByteTokenizer, presets
from dew.data.dataset import Loader
from dew.data.images import CAPTIONS
from dew.data.sources import source
from dew.data.sources.files import Files
from dew.diffusion.presets import EDM, Flow
from dew.eval.images import CLIPDistance
from dew.eval.psnr import PSNR
from dew.inference import Images, RunProcessor, TextGeneration, TextToImage
from dew.inputs import Field, TextCondition, unit_range
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.dit import SimpleDiT
from dew.nn.backbones.layer_names import stored_layers
from dew.nn.projections import inference_projections
from dew.objectives.diffusion.objective import DiffusionObjective
from dew.registry import ModelConfig, to_record
from dew.sampling import CFG, DPMSolverSDE, Euler, Heun
from dew.telemetry.compiles import Compiles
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


@attending("reference")
def test_pipeline_generates_from_a_run_directory(tmp_path):
    """The whole offline path: the run.json and checkpoint a run wrote, the
    model, process, inputs and weights rebuilt from them, and a sample out."""
    make_run(tmp_path)
    pipe = TextToImage.from_run(str(tmp_path))
    assert type(pipe.model).__name__ == "SimpleDiT" and pipe.model.emb_features == 16
    assert pipe.model.output_channels == 3
    assert pipe.inputs.sample == Field("image", (RES, RES, 3))
    assert pipe.inputs.conditions["textcontext"].encoder.checkpoint == "stub-clip"

    result = pipe(["a water lily", "a sunflower"], steps=3, guidance=2.0,
                  key=jax.random.PRNGKey(0))
    images = result.host().images
    assert images.shape == (2, RES, RES, 3)
    assert np.all(np.isfinite(images))
    assert images.min() >= -1.0 and images.max() <= 1.0
    # The front door names the same run and answers with the same task.
    front = dew.pipeline(str(tmp_path))
    assert isinstance(front, TextToImage) and front.steps == pipe.steps
    np.testing.assert_array_equal(
        front(["a water lily", "a sunflower"], steps=3, guidance=2.0, key=0).host().images,
        pipe(["a water lily", "a sunflower"], steps=3, guidance=2.0, key=0).host().images)


@attending("reference")
def test_repeated_image_requests_reuse_their_programs_and_read_back_only_results(tmp_path):
    """Prompts of the same count and sampling settings after the first run
    the programs it compiled, and nothing comes back to the host but the
    images (`steady_state`). A request's prompts and key reach the device
    as it arrives, so only reads are held."""
    make_run(tmp_path)
    pipe = TextToImage.from_run(str(tmp_path))
    keys = [jax.random.key(index) for index in range(3)]
    pipe(["a water lily", "a sunflower"], steps=3, guidance=None, key=keys[0])
    with steady_state(allow=("host_to_device",)):
        prompts = [["a rose", "a tulip"], ["a daisy", "an iris"]]
        results = [pipe(rows, steps=3, guidance=None, key=key)
                   for rows, key in zip(prompts, keys[1:], strict=True)]
        jax.block_until_ready([result.images for result in results])
    assert [result.host().images.shape for result in results] == [(2, RES, RES, 3)] * 2


def test_pil_bytes_and_unit_range_are_diffusers_image_processor():
    """Diffusers 0.34.0's `VaeImageProcessor` is the reference both ways.
    `postprocess(..., output_type="pil")` writes the same bytes as `pil()` on
    every level's centre, every tie between two levels, the float32
    neighbours either side of each, and values past the range (both round
    half to even in float32, so both miss exact rounding on the same 191
    near-tie inputs). `unit_range` is every byte's value in [-1, 1]
    correctly rounded, one IEEE division of an exact difference (`divided`),
    where `pil_to_numpy`'s division and `normalize` round twice."""
    from fractions import Fraction

    import torch
    from diffusers.image_processor import VaeImageProcessor
    from op_certificates import FLOAT32, fraction_rounded

    processor = VaeImageProcessor()
    levels = np.arange(256, dtype=np.float64)
    marks = np.concatenate([levels / 127.5 - 1, (levels[:-1] + 0.5) / 127.5 - 1]).astype(np.float32)
    neighbours = [np.nextafter(marks, np.float32(side)) for side in (-np.inf, np.inf)]
    values = np.concatenate([marks, *neighbours, np.asarray([-1.5, -1.0001, 1.0001, 3.0], np.float32)])
    pixels = np.repeat(values.reshape(1, 1, -1, 1), 3, axis=-1)
    ours = np.asarray(Images(jnp.asarray(pixels), rows=1).pil()[0])
    channels_first = torch.from_numpy(pixels).permute(0, 3, 1, 2)
    theirs = np.asarray(processor.postprocess(channels_first, output_type="pil")[0])
    np.testing.assert_array_equal(ours, theirs)

    data = np.arange(256, dtype=np.uint8)
    exact = [Fraction(2 * int(byte) - 255, 255) for byte in data]
    rounded = np.asarray([fraction_rounded(value, FLOAT32) for value in exact], np.float32)
    np.testing.assert_array_equal(np.asarray(unit_range(data)), rounded)
    # Diffusers' map is the same function: its float64 run within float64's rounding of the exact values.
    normalized = processor.normalize(torch.from_numpy(data.astype(np.float64) / 255.0)).numpy()
    assert_computes_the_oracle(normalized, np.asarray(list(map(float, exact))), "normalize", roundings=3)

    padded = np.concatenate([pixels, pixels, np.full_like(pixels, -1)], axis=0)
    pictures = Images(jnp.asarray(padded), rows=2).pil()
    assert len(pictures) == 2
    for picture in pictures:
        assert picture.mode == "RGB"
        np.testing.assert_array_equal(np.asarray(picture), theirs)
    gray = Images(jnp.ones((1, 2, 3, 1)), rows=1).pil()[0]
    assert gray.mode == "L" and gray.size == (3, 2) and np.all(np.asarray(gray) == 255)
    with pytest.raises(ValueError):
        Images(None, rows=1, latents=jnp.zeros((1, 2, 2, 4))).pil()
    with pytest.raises(ValueError):
        Images(jnp.zeros((1, 4, 2, 3, 3)), rows=1).pil()


@attending("reference")
def test_a_run_that_keeps_one_copy_of_its_weights_samples_it_by_default(tmp_path):
    """A published run may hold its weights once, with no average beside
    them; the default reads that copy, and asking for an average it does not
    keep is refused."""
    objective, state = make_run(tmp_path / "kept")
    single = tmp_path / "single"
    checkpoints = Checkpoints(str(single), keep=1)
    checkpoints.save(int(state.step), state.replace(ema=None), None, artifact=objective.inference_record())
    checkpoints.wait()
    stating(run_config(single), ema_decay=None).save(str(single))

    expected = (
        TextToImage.from_run(str(tmp_path / "kept"), ema=False)(["a lily"], steps=3, key=0).host().images
    )
    np.testing.assert_array_equal(TextToImage.from_run(str(single))(["a lily"], steps=3, key=0).host().images,
                                  expected)
    with pytest.raises(ValueError):
        TextToImage.from_run(str(single), ema=True)


@attending("reference")
def test_sampler_and_guidance_are_call_arguments(tmp_path):
    """Two steps of training leave the zero-initialised head near zero, so
    the weights are nudged off it for the conditional and unconditional
    branches to differ; then guidance is visible in the sample."""
    make_run(tmp_path)
    loaded = TextToImage.from_run(str(tmp_path))
    pipe = dataclasses.replace(loaded, variables=jax.tree.map(lambda leaf: leaf + 0.05, loaded.variables))
    key = jax.random.PRNGKey(1)
    plain = pipe(["x"], steps=8, guidance=None, solver=Heun(), key=key).host().images
    guided = (
        pipe(["x"], steps=8, guidance=CFG(4.0, interval=(0.2, 0.8)), solver=Heun(), key=key).host().images
    )
    assert plain.shape == guided.shape == (1, RES, RES, 3)
    assert not np.allclose(plain, guided)
    assert np.array_equal(pipe(["x"], steps=8, guidance=None, solver=Heun(), key=key).host().images, plain)
    assert np.array_equal(pipe(["x"], steps=8, guidance=4.0, solver=Heun(), key=key).host().images,
                          pipe(["x"], steps=8, guidance=CFG(4.0), solver=Heun(), key=key).host().images)


@attending("reference")
def test_another_guidance_scale_seed_or_grid_reuses_the_compiled_walk(tmp_path):
    """A request's CFG scale, a Brownian solver's seed and an explicit grid's values are data to the
    image walk: another value changes the sample and runs the program the first value compiled."""

    make_run(tmp_path)
    loaded = TextToImage.from_run(str(tmp_path))
    pipe = dataclasses.replace(loaded, variables=jax.tree.map(lambda leaf: leaf + 0.05, loaded.variables))
    grid = np.asarray(pipe.process.times(8), np.float32)
    nudged = grid.copy()
    nudged[4] = 0.5 * (grid[3] + grid[4])

    def draw(scale=4.0, seed=1, times=None):
        prepared = pipe.prepare(["x"], key=0, steps=8, times=times)
        return pipe(prepared, steps=8, guidance=CFG(scale), solver=DPMSolverSDE(seed=seed),
                    key=jax.random.PRNGKey(1)).host().images

    first = draw(times=grid)
    # The walk is `dew.inference.images._walk`.
    with Compiles("_walk") as compiled:
        for other in (draw(scale=2.0, times=grid), draw(seed=2, times=grid), draw(times=nudged)):
            assert not np.allclose(other, first)
        assert np.array_equal(draw(times=grid), first)
        assert np.array_equal(draw(), first)
    assert compiled.count == 0


@attending("reference")
def test_validation_metrics_follow_the_sample_field(tmp_path):
    """A video run scores its `VideoGrid` against its `video` field: a PSNR stating no field reads
    that grid there, and an image-only metric raises a ValueError naming it as the run builds its
    splits' metrics (`suites`), before the trainer."""
    video = dataclasses.replace(run_config(tmp_path),
                                data=Files("clips", format="files").pipe(presets.video, 2 / 25, frames=2,
                                                                          fps=25, size=8, batch=2),
                                val_metrics=(MetricConfig(functools.partial(PSNR)),))
    held = types.SimpleNamespace(val=object())
    (metric,) = video.evaluation_suites(held, None)["val"].metrics
    images = np.zeros((2, 2, 8, 8, 3), np.uint8)
    assert np.isinf(metric.finalize(metric(VideoGrid(unit_range(images)), {"video": images})))
    with pytest.raises(ValueError):
        dataclasses.replace(video,
                            val_metrics=(MetricConfig(functools.partial(
                                registry.metrics["clip"])),)).evaluation_suites(held, None)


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


@attending("reference")
def test_a_metric_a_run_names_without_a_validation_split_refuses_before_an_update(tmp_path):
    """A run that names a metric asks for it whatever its data holds, so data with no validation
    split refuses the run as it builds its splits' metrics (`RunConfig.suites`), before its first
    update writes a checkpoint."""
    named = (MetricConfig(functools.partial(PSNR)),)
    with pytest.raises(ValueError):
        validated_run(tmp_path, validates=False, val_metrics=named)
    assert Checkpoints(str(tmp_path / "checkpoints"), keep=1).latest is None


@attending("xla")
def test_an_lm_run_over_a_source_stops_at_its_end_of_sequence_ids(tmp_path):
    """An LM objective over a loaded source takes the source's end-of-sequence ids into the policy it
    trains, its task and its saved run, where its own sampling names none: each stops a greedy response
    at the first id the source ends at, which the same objective over the bare model generates past."""
    from dew.interop import Pretrained
    from dew.objectives.lm import LMObjective, Samples
    from dew.sampling import Sampling

    source = Pretrained.load(Path(__file__).resolve().parent / "fixtures/hf/qwen3-tiny", dtype="float32")
    greedy = Samples([1, 2, 3], 0, sampling=Sampling(temperature=0))
    prompt = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)

    def generated(objective):
        state = Trainer(objective, optax.sgd(0.1), key=jax.random.PRNGKey(0)).initial_state()
        return objective, state, objective.pipeline(state, ema=False)(prompt, 6, key=7).host()

    _, _, free = generated(LMObjective(source.model, 8, variables=source.variables, ema_decay=None,
                                       samples=greedy))
    eos = int(free.tokens[0, 3 + 2])
    ending = dataclasses.replace(source, generation_config={**source.generation_config, "eos_token_id": eos})
    objective, state, stopped = generated(LMObjective(ending, 8, ema_decay=None, samples=greedy,
                                                      processor=None))
    responses = np.asarray(free.tokens[:, 3:])
    hits = [np.flatnonzero(row == eos) for row in responses]
    expected = [int(hit[0]) + 1 if hit.size else 6 for hit in hits]
    np.testing.assert_array_equal(stopped.lengths, expected)
    np.testing.assert_array_equal(stopped.terminated, [bool(hit.size) for hit in hits])
    policy = objective.policy(state.variables, Sampling(temperature=0))(prompt, 6, key=7).host()
    np.testing.assert_array_equal(policy.lengths, expected)
    checkpoints = Checkpoints(str(tmp_path / "run"))
    checkpoints.save(0, state, None, artifact=objective.inference_record())
    checkpoints.wait()
    restored = TextGeneration.from_run(str(tmp_path / "run"))(prompt, 6, key=7).host()
    np.testing.assert_array_equal(restored.lengths, expected)


@dataclasses.dataclass(frozen=True)
class PrefixedBytes:
    """A processor of a user's own (row 9065): byte ids of its text with `prefix` before it, a dataclass a
    run's record describes by its import path and its one field."""

    prefix: str

    @property
    def _bytes(self) -> RunProcessor:
        return RunProcessor(ByteTokenizer())

    def __call__(self, text, *, images=None):
        texts = [text] if isinstance(text, str) else list(text)
        return self._bytes([self.prefix + each for each in texts], images=images)

    def decode(self, tokens):
        return self._bytes.decode(tokens)

    def encode(self, text, *, specials):
        return self._bytes.encode(self.prefix + text, specials=specials)

    def spelling(self, ids):
        return self._bytes.spelling(ids)

    def chat(self, messages):
        return self._bytes.chat(messages)

    @property
    def bos_id(self):
        return self._bytes.bos_id


@dataclasses.dataclass(frozen=True)
class Named(PrefixedBytes):
    """A processor of a user's own that keeps a dtype's name as its record states it (row 9065's review)."""

    dtype: str = "bfloat16"


@dataclasses.dataclass(frozen=True)
class PositionalOnly(PrefixedBytes):
    """A processor whose constructor takes its field positionally alone, which no record's keywords build."""

    def __init__(self, prefix, /):
        object.__setattr__(self, "prefix", prefix)


def _tiny_lm(processor):
    """A tiny byte-level decoder's LM objective over `processor`, its state as a trainer starts it."""
    from dew.objectives.lm import LMObjective

    model = ModelConfig(functools.partial(CausalTransformer, vocab_size=256,
                                          emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                                          mlp_features=32, max_seq_len=16, dtype="float32")).build()
    objective = LMObjective(model, 8, ema_decay=None, processor=processor)
    return objective, Trainer(objective, optax.sgd(0.1), key=jax.random.PRNGKey(0)).initial_state()


@attending("reference")
def test_a_saved_runs_own_processor_reloads_and_reads_text_as_the_live_one(tmp_path):
    """A run trained over a processor of its user's own that a record describes (a dataclass at module
    level) saves it beside its model, and the task its saved run loads under the package it trusts holds an
    equal processor, which reads text to the ids the live task's reads it to, where the run recorded none
    and its task took ids alone (row 9065)."""
    objective, state = _tiny_lm(PrefixedBytes("> "))
    checkpoints = Checkpoints(str(tmp_path / "run"))
    checkpoints.save(0, state, None, artifact=objective.inference_record())
    checkpoints.wait()
    task = TextGeneration.from_run(str(tmp_path / "run"), trust=(PrefixedBytes.__module__,))
    assert task.processor == PrefixedBytes("> ")
    live = objective.pipeline(state, ema=False)
    np.testing.assert_array_equal(np.asarray(task.processor("hi").tokens),
                                  np.asarray(live.processor("hi").tokens))


@attending("reference")
def test_a_saved_runs_processor_no_record_describes_saves_without_it(tmp_path, caplog):
    """A run over a processor no record describes (a class made inside a function, which no import path
    names) saves without raising, recording why, and its run loads its model with no processor, as every
    such run did, the load saying why once (row 9065)."""

    class Opaque(PrefixedBytes):
        pass

    objective, state = _tiny_lm(Opaque("> "))
    checkpoints = Checkpoints(str(tmp_path / "run"))
    checkpoints.save(0, state, None, artifact=objective.inference_record())
    checkpoints.wait()
    with caplog.at_level(logging.WARNING, logger="dew.inference.tasks"):
        assert TextGeneration.from_run(str(tmp_path / "run")).processor is None
    said = [record.getMessage() for record in caplog.records if "was not recorded" in record.getMessage()]
    assert len(said) == 1 and "Opaque" in said[0], said


def test_a_saved_runs_processor_record_builds_a_trusted_processor_class_alone(tmp_path):
    """A saved run's processor record that names a function, or a class whose instances are not called, is
    refused at its load, naming the processor and `trust=`, where a record that builds by running what it
    names would have run it (row 9065's review)."""
    from dew.inference.tasks import saved_custom

    for named in ("os:getcwd", "dew.data.text:ByteTokenizer"):
        with pytest.raises(ValueError):
            saved_custom({"class": named, "fields": {}})


@attending("reference")
def test_a_saved_runs_processor_keeps_its_fields_as_recorded_and_its_settings_hash(tmp_path):
    """A saved run's processor whose field is a dtype's name rebuilds holding that name (the task record's
    `dtype` policy), and the run's task settings hash beside its record (row 9065's review)."""
    objective, state = _tiny_lm(Named("> "))
    hash(objective.task_settings())
    checkpoints = Checkpoints(str(tmp_path / "run"))
    checkpoints.save(0, state, None, artifact=objective.inference_record())
    checkpoints.wait()
    task = TextGeneration.from_run(str(tmp_path / "run"), trust=(Named.__module__,))
    assert task.processor == Named("> ") and task.processor.dtype == "bfloat16"


@dataclasses.dataclass(frozen=True)
class Timed(PrefixedBytes):
    """A processor of a user's own holding a duration and a text shaped as an import path."""

    timeout: datetime.timedelta = dataclasses.field(default_factory=lambda: datetime.timedelta(seconds=3))
    label: str = "tests.label: text"


@attending("reference")
def test_a_saved_runs_processor_reads_its_durations_and_texts_back(tmp_path):
    """A saved run's processor holding a duration and a text shaped as an import path rebuilds holding the
    duration and the text, where the duration read back as its text and the text was imported as a module
    (row 9065's review)."""
    objective, state = _tiny_lm(Timed("> "))
    checkpoints = Checkpoints(str(tmp_path / "run"))
    checkpoints.save(0, state, None, artifact=objective.inference_record())
    checkpoints.wait()
    task = TextGeneration.from_run(str(tmp_path / "run"), trust=("tests", Timed.__module__))
    assert task.processor == Timed("> ")


def test_a_processor_its_record_builds_none_of_saves_unrecorded():
    """A processor whose constructor takes its field positionally alone records why it went unrecorded, not
    a record no rebuild reads (row 9065's review)."""
    from dew.inference.tasks import recorded_custom, unrecorded_custom

    assert "PositionalOnly" in unrecorded_custom(recorded_custom(PositionalOnly("> ")))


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


@attending("reference")
@pytest.mark.parametrize("family", ["qwen3_5", "mimo"])
def test_an_earlier_projector_record_reloads_its_saved_image_model(tmp_path, family):
    """A Qwen3.5 or MiMo run saved when its projector recorded `vision_width`, `merge_size` and
    `out_width` reloads (`earlier_shapes`, ledger 1622): the restored task computes, bit for bit, what
    the trained model does over its weights packed as a task packs them (`inference_projections`),
    whose packed products XLA:CUDA rounds otherwise than their members' (ledger 2543)."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.vision import MiMoProjector, Qwen35Projector, SiglipVision
    from dew.objectives.lm import LMObjective

    projector = {"qwen3_5": Qwen35Projector, "mimo": MiMoProjector}[family](
        hidden_size=4, spatial_merge_size=2, width=16, out_width=8, bias=family == "qwen3_5")
    model = MultimodalTransformer(
        CausalTransformer(vocab_size=32, emb_features=8, num_layers=1, num_heads=2,
                          mlp_features=16, max_seq_len=16),
        SiglipVision(hidden_size=4, intermediate_size=8, num_layers=1, num_heads=1,
                      image_size=4, patch_size=2), projector, family, 30)
    objective = LMObjective(model, 4, ema_decay=None)
    state = Trainer(objective, optax.sgd(0.01), key=3).initial_state()
    record = objective.inference_record()
    projection = record["model"]["fields"]["projection"]
    projection["fields"] = {"vision_width": 4, "merge_size": 2, "out_width": 8}
    with Checkpoints(str(tmp_path), keep=2) as checkpoints:
        checkpoints.save(0, state, artifact=record)
        checkpoints.wait()
        checkpoints.save(1, state, artifact=objective.inference_record())
        checkpoints.wait()
    restored = TextGeneration.from_run(str(tmp_path), step=0)
    pixels = jnp.arange(48, dtype=jnp.float32).reshape(1, 1, 3, 4, 4) / 48
    tokens = jnp.asarray([[1, 30, 4, 5]], jnp.int32)
    conditioning = {"pixel_values": pixels, "image_lengths": jnp.asarray([[1]], jnp.int32)}
    images = jnp.asarray([[-1, 0, -1, -1]], jnp.int32)
    expected = model.apply(inference_projections(model, state.variables), tokens, conditioning=conditioning,
                           image_indices=images)
    actual = restored.model.apply(restored.variables, tokens, conditioning=conditioning,
                                  image_indices=images)
    np.testing.assert_array_equal(actual, expected)


def reloaded(directory, state, record) -> TextGeneration:
    """The task a run saved at step 0 under `record` reloads (`TextGeneration.from_run`)."""
    with Checkpoints(str(directory), keep=1) as checkpoints:
        checkpoints.save(0, state, artifact=record)
        checkpoints.wait()
    return TextGeneration.from_run(str(directory), step=0)


@attending("reference")
def test_an_earlier_yarn_record_reloads_its_saved_decoder(tmp_path):
    """A run saved when a decoder and its layer kinds stated YaRN in a field of its own beside
    `rope_scaling` reloads (`earlier_shapes`), its YaRN read as today's one rope scaling (ledger
    1898): the restored task computes, bit for bit, what the trained model does over its weights
    packed as a task packs them (`inference_projections`)."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.layer_plan import LayerKind
    from dew.nn.rope import YarnScaling
    from dew.objectives.lm import LMObjective

    yarn = YarnScaling(factor=4.0, original_max_position_embeddings=8)
    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=2, num_heads=2, mlp_features=16,
                              max_seq_len=16, rope_scaling=yarn,
                              layer_types=("sliding_attention", "full_attention"),
                              kinds={"sliding_attention": LayerKind(window=4, rope_scaling=yarn)})
    objective = LMObjective(model, 4, ema_decay=None)
    state = Trainer(objective, optax.sgd(0.01), key=3).initial_state()
    record = objective.inference_record()

    def earlier(fields):
        # Today's union field writes its class beside its fields; the YaRN field wrote the fields alone.
        scaling = fields.pop("rope_scaling")
        return {**fields, "rope_scaling": None, "yarn": scaling["fields"]}

    fields = record["model"]["fields"]
    fields["kinds"]["sliding_attention"] = earlier(fields["kinds"]["sliding_attention"])
    record["model"]["fields"] = earlier(fields)
    restored = reloaded(tmp_path, state, record)
    tokens = jnp.asarray([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], jnp.int32)
    np.testing.assert_array_equal(restored.model.apply(restored.variables, tokens),
                                  model.apply(inference_projections(model, state.variables), tokens))


@attending("reference")
def test_an_earlier_mova_record_reloads_its_saved_decoder(tmp_path):
    """A MoVA run saved when its value experts recorded the layer dispatch they ran under, at its
    defaults, reloads (ledger 2751): the experts read their layer's routed MLP today, and the restored
    task computes, bit for bit, what the trained model does over its weights packed as a task packs
    them (`inference_projections`)."""
    from dew.interop import Pretrained
    from dew.objectives.lm import LMObjective

    mova = Path(__file__).parent / "fixtures" / "hf" / "k2-horizon-mova-tiny"
    model = Pretrained.load(mova, weights=False, dtype="float32").model
    objective = LMObjective(model, 4, ema_decay=None)
    state = Trainer(objective, optax.sgd(0.01), key=3).initial_state()
    record = objective.inference_record()
    values = record["model"]["fields"]["value_experts"]
    held = values["fields"] if "class" in values else values
    held.update(implementation="auto", dispatch="global", capacity_factor=None)
    restored = reloaded(tmp_path, state, record)
    tokens = jnp.asarray(np.load(mova / "input_ids.npy"))
    np.testing.assert_array_equal(restored.model.apply(restored.variables, tokens),
                                  model.apply(inference_projections(model, state.variables), tokens))


@attending("reference")
@pytest.mark.parametrize("scaled", [False, True], ids=["unscaled", "yarn"])
def test_an_earlier_multimodal_record_reloads_its_saved_decoder(tmp_path, scaled):
    """A multimodal run saved when its nested decoder, which the wrapper records as its fields alone
    (`MultimodalTransformer.language_model`), wrote a `yarn` field of its own, unset or YaRN's, reloads
    (`earlier_shapes`, ledger 2274): the restored task computes, bit for bit, what the trained model
    does over its weights packed as a task packs them (`inference_projections`)."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.rope import YarnScaling
    from dew.nn.vision import Qwen35Projector, SiglipVision
    from dew.objectives.lm import LMObjective

    yarn = YarnScaling(factor=4.0, original_max_position_embeddings=8) if scaled else None
    model = MultimodalTransformer(
        CausalTransformer(vocab_size=32, emb_features=8, num_layers=1, num_heads=2, mlp_features=16,
                          max_seq_len=16, rope_scaling=yarn),
        SiglipVision(hidden_size=4, intermediate_size=8, num_layers=1, num_heads=1, image_size=4,
                     patch_size=2),
        Qwen35Projector(hidden_size=4, spatial_merge_size=2, width=16, out_width=8, bias=True), "qwen3_5", 30)
    objective = LMObjective(model, 4, ema_decay=None)
    state = Trainer(objective, optax.sgd(0.01), key=3).initial_state()
    record = objective.inference_record()
    decoder = record["model"]["fields"]["language_model"]
    # The earlier decoder wrote its YaRN, the fields alone, in a field of its own.
    scaling = decoder.pop("rope_scaling")
    decoder.update(rope_scaling=None, yarn=None if scaling is None else scaling["fields"])
    restored = reloaded(tmp_path, state, record)
    tokens = jnp.asarray([[1, 30, 4, 5, 6, 7, 8, 9, 10, 11]], jnp.int32)
    conditioning = {"pixel_values": jnp.arange(48, dtype=jnp.float32).reshape(1, 1, 3, 4, 4) / 48,
                    "image_lengths": jnp.asarray([[1]], jnp.int32)}
    images = jnp.asarray([[-1, 0] + [-1] * 8], jnp.int32)
    np.testing.assert_array_equal(
        restored.model.apply(restored.variables, tokens, conditioning=conditioning, image_indices=images),
        model.apply(inference_projections(model, state.variables), tokens, conditioning=conditioning,
                    image_indices=images))


@attending("reference")
def test_every_route_generates_through_the_same_packed_projections(tmp_path):
    """A run's task and a source's hold their query/key/value and gate/up packed, packed once at
    their load from the weights they own; a live objective's task keeps the trainer's own arrays,
    bound in place, and packs them inside each generation's compiled call. Every route draws, bit
    for bit, what a task over weights packed beforehand draws, and the run's and the objective's
    draws agree. The run task's tree is a serving layout: an objective built over it holds, and an
    export of it writes, the run's own tree, bit for bit."""
    from flax.core import unfreeze

    from dew.interop import Pretrained
    from dew.nn.projections import projection_groups
    from dew.objectives.lm import LMObjective
    from dew.quantization import Quantization
    from dew.sampling import Sampling

    run = tmp_path / "run"
    run.mkdir()
    objective, state = make_lm_run(run, ema_decay=None)
    Pretrained.from_run(str(run)).save(tmp_path / "source")
    routes = {"run": dew.pipeline(str(run)), "source": dew.pipeline(str(tmp_path / "source")),
              "objective": objective.pipeline(state)}
    for name, task in routes.items():
        assert isinstance(task, TextGeneration), name
        # A loaded task holds its runs stacked as its scan reads them; a reader by layer reads them so.
        attention = stored_layers(task.model, task.variables)["params"]["layers_0"]["self_attn"]
        owned = name != "objective"
        assert ("qkv_proj" in attention) == owned, name
        assert ({"q_proj", "k_proj", "v_proj"} & set(attention) == set()) == owned, name
    for bound, live in zip(jax.tree.leaves(routes["objective"].variables), jax.tree.leaves(state.variables),
                           strict=True):
        assert bound is live
    greedy = Sampling(temperature=0, eos_token_ids=255)
    drawn = {}
    for name, task in routes.items():
        packed = inference_projections(task.model, task.variables)
        prepacked = TextGeneration(task.model, packed, task.processor)
        drawn[name] = task("the ", 4, key=2, sampling=greedy).host()
        expected = prepacked("the ", 4, key=2, sampling=greedy).host()
        np.testing.assert_array_equal(drawn[name].tokens, expected.tokens, err_msg=name)
        np.testing.assert_array_equal(drawn[name].raw_log_probs, expected.raw_log_probs, err_msg=name)
    np.testing.assert_array_equal(drawn["run"].raw_log_probs, drawn["objective"].raw_log_probs)
    trained = Pretrained.from_run(str(run))
    # A model quantized on the query alone would not pack the group anew; the tree still stores it packed.
    queried = Quantization(patterns=(".*/q_proj",)).apply(routes["run"].model)
    assert "qkv_proj" not in {group.packed for group in projection_groups(queried, trained.variables)}
    for model in (routes["run"].model, queried):
        held = LMObjective(model, 8, variables=routes["run"].variables).variables
        assert jax.tree.structure(unfreeze(held)) == jax.tree.structure(unfreeze(trained.variables))
        for ours, theirs in zip(jax.tree.leaves(held), jax.tree.leaves(trained.variables), strict=True):
            np.testing.assert_array_equal(np.asarray(ours), np.asarray(theirs))
    exported, canonical = trained.export(routes["run"].variables), trained.export()
    assert set(exported) == set(canonical)
    for name, tensor in canonical.items():
        np.testing.assert_array_equal(np.asarray(exported[name]), np.asarray(tensor), err_msg=name)


@attending("reference")
def test_a_generation_reads_its_models_groups_once_for_every_call(tmp_path):
    """A generate call finds the groups a borrowed tree packs in the call (`pending`) without
    binding the model again: the groups a model declares are a function of the model and its
    tree's shapes, which binding a deep decoder to read took tens of milliseconds of every call.
    A decoder that counts its declarations is asked once over every call on one tree, draws what
    a task over its tree packed beforehand draws, and is asked again for a tree of another shape."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.projections import projection_groups
    from dew.sampling import Sampling

    asked = []

    class Counting(CausalTransformer):
        def inference_projection_groups(self, variables):
            asked.append(1)
            return super().inference_projection_groups(variables)

    run = tmp_path / "run"
    run.mkdir()
    objective, state = make_lm_run(run, ema_decay=None)
    model = objective.pipeline(state).model
    counting = Counting(**{field.name: getattr(model, field.name) for field in dataclasses.fields(model)
                           if field.init and field.name not in ("parent", "name")})
    task = TextGeneration(counting, state.variables, RunProcessor(ByteTokenizer()))
    greedy = Sampling(temperature=0, eos_token_ids=255)
    drawn = [task("the ", 2, key=key, sampling=greedy).host() for key in range(3)]
    assert len(asked) == 1
    # The kept plan is the plan: the draws are a prepacked task's, bit for bit.
    prepacked = TextGeneration(model, inference_projections(model, state.variables), task.processor)
    for key, generation in enumerate(drawn):
        expected = prepacked("the ", 2, key=key, sampling=greedy).host()
        np.testing.assert_array_equal(generation.raw_log_probs, expected.raw_log_probs)
    # A tree of another shape is asked again: the plan is kept per model and tree shape.
    widened = jax.tree.map(lambda leaf: leaf, dict(state.variables))
    widened["params"] = {**widened["params"], "spare": {"kernel": jnp.zeros((2, 2))}}
    projection_groups(counting, widened)
    assert len(asked) == 2


@attending("reference")
@pytest.mark.mesh(devices=3)
def test_a_run_on_a_mesh_packs_the_projections_its_layout_keeps_whole(tmp_path):
    """A packed kernel's columns are its members' outputs side by side, so a run's task packs a
    group only where the layout leaves each member's output axis whole, and the packed kernel
    keeps the members' placement. FSDP over three devices splits the inputs and both groups pack;
    a tensor axis of three splits three query heads' twelve output units, so the query, key and
    value stay apart, but not the MLP's 32, so the gate and up projections pack. On each mesh the
    task draws the tokens it draws on one device."""
    from dew.sampling import Sampling
    from dew.training import Layout, MeshSpec

    run = tmp_path / "run"
    run.mkdir()
    make_lm_run(run, ema_decay=None, fields={"emb_features": 12, "num_heads": 3, "num_kv_heads": 1,
                                             "head_dim": 4})
    devices = jax.devices()[:3]
    layout = Layout(min_shard=1, tolerance=1.0)
    greedy = Sampling(temperature=0, eos_token_ids=255)
    alone = dew.pipeline(str(run), mesh=MeshSpec().build(devices[:1]), layout=layout)
    here = alone("the ", 4, key=2, sampling=greedy).host()
    for spec, packed in ((MeshSpec(fsdp=3), {"qkv_proj", "gate_up_proj"}),
                         (MeshSpec(tensor=3), {"gate_up_proj"})):
        task = dew.pipeline(str(run), mesh=spec.build(devices), layout=layout)
        assert isinstance(task, TextGeneration)
        layer = stored_layers(task.model, task.variables)["params"]["layers_0"]
        held = {*layer["self_attn"], *layer["mlp"]}
        assert held & {"qkv_proj", "gate_up_proj"} == packed, spec
        assert ({"q_proj", "k_proj", "v_proj"} <= held) == ("qkv_proj" not in packed), spec
        for name in packed:
            kernel = (layer["self_attn"] if name == "qkv_proj" else layer["mlp"])[name]["kernel"]
            assert kernel.sharding.shard_shape(kernel.shape)[-1] == kernel.shape[-1], (spec, name)
            assert kernel.sharding.shard_shape(kernel.shape)[0] == kernel.shape[0] // spec.fsdp, (spec, name)
        there = task("the ", 4, key=2, sampling=greedy).host()
        np.testing.assert_array_equal(there.tokens, here.tokens, err_msg=str(spec))


LAYOUT_SEEDS = 128
"""The layout sites' declared seeds, sized by `seeds_for` paired with each layout's draw on armada's CPUs:
128 for every layout (fsdp-stage's on two machines, the others' on one), a sizing that took 17 to 55 s of
each case's run when the case sized itself (row 4341)."""
PLACED_IMAGES_SEEDS = 8
"""The declared seeds of a run's images on each trainer layout, paired with the one-device run's: sized
by `seeds_for` on armada's CPUs (2026-11-12, eg-sized2 at 0aed05577f7), 8 for every layout, where each run
sized them again."""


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


@attending("reference")
def test_objective_pipeline_binds_the_trained_state_in_place(tmp_path):
    """A just-trained state is the pipeline: the averaged weights when the
    objective keeps them, the live ones on request, the objective's own
    sampling defaults, and the same images `from_run` restores."""
    objective, state = make_run(tmp_path)
    pipe = objective.pipeline(state)
    assert isinstance(pipe, TextToImage)
    assert (pipe.steps, pipe.guidance, pipe.solver) == (objective.steps, objective.guidance, objective.solver)
    for expected, bound in zip(jax.tree.leaves(state.averaged), jax.tree.leaves(pipe.variables), strict=True):
        assert bound is expected
    live = objective.pipeline(state, ema=False)
    for expected, bound in zip(jax.tree.leaves(state.variables), jax.tree.leaves(live.variables),
                               strict=True):
        assert bound is expected
    drawn = pipe(["a", "b"], key=4).host().images
    assert drawn.shape == (2, RES, RES, 3)
    np.testing.assert_allclose(TextToImage.from_run(str(tmp_path))(["a", "b"], key=4).host().images, drawn,
                               atol=2e-6, rtol=2e-6)

    restored = TextToImage.from_run(str(tmp_path))
    restored_live = TextToImage.from_run(str(tmp_path), ema=False)
    for expected, loaded in zip(jax.tree.leaves(state.averaged["params"]),
                                jax.tree.leaves(restored.variables["params"]), strict=True):
        np.testing.assert_allclose(np.asarray(loaded), np.asarray(expected))
    for expected, loaded in zip(jax.tree.leaves(state.variables["params"]),
                                jax.tree.leaves(restored_live.variables["params"]), strict=True):
        np.testing.assert_allclose(np.asarray(loaded), np.asarray(expected))
    assert not all(np.allclose(np.asarray(a), np.asarray(b)) for a, b in zip(
        jax.tree.leaves(restored.variables["params"]),
        jax.tree.leaves(restored_live.variables["params"]), strict=True))
    np.testing.assert_array_equal(
        np.asarray(restored.variables["encoders"]["textcontext"]["table"]),
        np.asarray(objective.inputs.conditions["textcontext"].encoder.params["table"]))


def test_a_pipeline_continues_a_conversation_its_processors_chat_template_renders(tmp_path):
    """`dew.pipeline`'s text task given a conversation (`[{"role": "user", "content": "Hi"}]`, training.md's
    example) renders it through its processor's chat template with the assistant's turn opened
    (`Processor.chat`) and continues it from there, where the conversation was read as token rows and
    refused (spec T1)."""
    import shutil

    source = tmp_path / "source"
    shutil.copytree(Path(__file__).parent / "fixtures/hf/deepseek-v41-tiny", source)
    config = json.loads((source / "tokenizer_config.json").read_text())
    config["chat_template"] = ("{% for message in messages %}{{ message['role'] }}: "
                               "{{ message['content'] }}\n{% endfor %}"
                               "{% if add_generation_prompt %}assistant:{% endif %}")
    (source / "tokenizer_config.json").write_text(json.dumps(config))
    pipe = dew.pipeline(str(source))
    messages = [{"role": "user", "content": "Hi"}]
    prompt = np.asarray(pipe.processor.chat(messages).tokens)
    drawn = pipe(messages, 3, key=1).host().tokens
    assert drawn.shape == (1, prompt.shape[1] + 3)
    np.testing.assert_array_equal(drawn[:, :prompt.shape[1]], prompt)


@attending("reference")
def test_pipeline_answers_an_lm_run_with_its_tokenizer_and_budget(tmp_path):
    """An LM run directory becomes a `TextGeneration` over the rebuilt model
    and restored weights, decoding through the run's tokenizer, budgeted by
    its sample setting, and drawing what the trained objective draws."""
    from dew.inference import TextGeneration
    from dew.sampling import Sampling

    objective, state = make_lm_run(tmp_path)
    task = dew.pipeline(str(tmp_path))
    assert isinstance(task, TextGeneration)
    assert task.max_new_tokens == 4 and task.sampling.eos_token_ids == (255,)
    result = task("the ", key=2, sampling=Sampling(temperature=0, eos_token_ids=255))
    assert result.rows == 1 and result.host().tokens.shape == (1, 4 + 4)
    assert isinstance(result.text[0], str)
    trained = objective.pipeline(state, processor=task.processor)
    assert trained.max_new_tokens == 4
    np.testing.assert_array_equal(
        trained("the ", key=2, sampling=Sampling(temperature=0, eos_token_ids=255)).host().tokens,
        result.host().tokens)
    with pytest.raises(TypeError):
        task("the ", seed=2)
    with pytest.raises(ValueError):
        dataclasses.replace(task, max_new_tokens=None)("the ", key=2)


@attending("xla")
@pytest.mark.parametrize("earlier", [False, True])
def test_an_lm_run_over_a_sources_own_processor_reloads_that_processor(tmp_path, earlier):
    """A decoder fine-tuned from a checkpoint encodes text with the processor the
    checkpoint ships; its run records that processor's source, so the reloaded task
    encodes as the trained one does rather than loading as weights that take ids."""
    from model_support import tokenized_qwen3

    from dew.interop import Pretrained
    from dew.objectives.lm import LMObjective

    source = tokenized_qwen3(tmp_path / "source")
    loaded = Pretrained.load(source, dtype="float32", max_seq_len=32)
    objective = LMObjective(loaded, 8)
    batch = {"text": np.random.RandomState(0).randint(1, 100, (8, 9)).astype(np.int32)}
    run = tmp_path / "run"
    checkpoints = Checkpoints(str(run), keep=1)
    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.PRNGKey(0), checkpoints=checkpoints)
    state = trainer.fit(Loader(train=lambda partition: Replaying(lambda position: batch),
                               val=None, records=None, batch=8),
                        steps=1, log_every=100, checkpoint_every=1)
    checkpoints.wait()
    if earlier:
        record = {**objective.inference_record(), "processor": str(source)}
        checkpoints.save(int(state.step) + 1, state, artifact=record)
        checkpoints.wait()

    task = dew.pipeline(str(run))
    assert loaded.text_processor is not None and task.processor is not None
    assert type(task.processor) is type(loaded.text_processor)
    np.testing.assert_array_equal(np.asarray(task.processor("the cat sat").tokens),
                                  np.asarray(loaded.text_processor("the cat sat").tokens))


@attending("reference")
def test_a_checkpoints_inference_declaration_is_read_opening_no_array(tmp_path, monkeypatch):
    """A saved run's inference declaration (`Checkpoints.artifact`, which `SavedRun.at` reads before it
    loads anything) is its step's custom metadata, read from the step's own metadata file: no array of the
    step is opened, where the manager's metadata opened every array's TensorStore (1.7 s of a U-Net run's
    reload, row 3763)."""
    import tensorstore

    objective, _ = make_lm_run(tmp_path)
    opened = []
    real = tensorstore.open

    def counted(*arguments, **options):
        opened.append(arguments)
        return real(*arguments, **options)

    monkeypatch.setattr(tensorstore, "open", counted)
    record = Checkpoints(str(tmp_path), keep=2).artifact()
    assert isinstance(record, dict) and record["objective"] == objective.inference_record()["objective"]
    assert not opened


@attending("reference")
def test_a_run_record_holding_a_field_its_objective_does_not_write_is_refused(tmp_path):
    """An LM run records its decoder's task settings (`TextSettings`) and nothing else beside
    its objective, its model, the numerics it trained under (rows 2255 and 2500) and the attention kernel it
    pinned (here the test's, `attending`), and they read back as
    the objective's own; a record holding
    another field, as a sampling temperature no LM run writes, is refused rather than loaded
    with the field ignored."""
    from dew.inference.tasks import TextSettings, saved_settings, settings_fields

    objective, state = make_lm_run(tmp_path)
    checkpoints = Checkpoints(str(tmp_path), keep=2)
    record = checkpoints.artifact()
    assert isinstance(record, dict)
    assert set(record) == {"objective", "model", "precision", "kernels", *settings_fields(TextSettings)}
    assert saved_settings(record, TextSettings) == objective.task_settings()
    dew.pipeline(str(tmp_path))
    checkpoints.save(int(state.step) + 1, state, artifact={**record, "temperature": 0.5})
    checkpoints.wait()
    with pytest.raises(ValueError):
        dew.pipeline(str(tmp_path))



@pytest.mark.parametrize("selection", [{"ema": True}, {"ema": False}, {"step": 2}], ids=str)
def test_a_step_or_an_ema_choice_beside_a_source_is_refused(selection):
    """`dew.pipeline` of a source checkpoint, which holds one set of weights and no average, refuses a step
    or an EMA choice, either of which selects nothing of it, and loads it given neither (audit3 inference
    F4: an ordinary source's load took `ema=True` and `ema=False` as no choice at all)."""
    source = str(Path(__file__).parent / "fixtures/hf/phi-tiny")
    with pytest.raises(ValueError):
        dew.pipeline(source, **selection)
    assert isinstance(dew.pipeline(source), TextGeneration)


@attending("reference")
def test_pipeline_loads_a_run_published_to_the_hub_at_the_commit_it_resolved(tmp_path, monkeypatch):
    """A Hub repository holding a run, as `HfApi().upload_folder` publishes
    it, loads as that run: pulled whole at the commit its metadata resolved
    (the name of the snapshot directory), with checkpoints selected by step."""
    import huggingface_hub

    from dew.sampling import Sampling

    snapshot = tmp_path / "3f2a9c"
    make_lm_run(snapshot)
    resolved, pulled = [], []

    def downloaded(repo_id, revision, allow_patterns=None):
        (pulled if allow_patterns is None else resolved).append(revision)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", downloaded)
    task = dew.pipeline("user/byte-lm", revision="main", step=2)
    assert isinstance(task, TextGeneration)
    assert (resolved, pulled) == (["main"], ["3f2a9c"])
    greedy = Sampling(temperature=0, eos_token_ids=255)
    local = dew.pipeline(str(snapshot), step=2)
    np.testing.assert_array_equal(task("the ", key=2, sampling=greedy).host().tokens,
                                  local("the ", key=2, sampling=greedy).host().tokens)


@attending("reference")
def test_an_lm_run_without_an_average_publishes_and_exports_its_live_weights(tmp_path):
    """An LM keeps no EMA unless asked, so each reader's default takes the
    live weights of such a run: the objective's pipeline, `dew.pipeline`
    and `Pretrained.from_run`."""
    from dew.interop import Pretrained

    run = tmp_path / "run"
    run.mkdir()
    objective, state = make_lm_run(run, ema_decay=None)
    published = objective.pipeline(state)
    for expected, bound in zip(
        jax.tree.leaves(state.variables), jax.tree.leaves(published.variables), strict=True
    ):
        assert bound is expected
    Pretrained.from_run(str(run)).save(tmp_path / "export")
    reloaded = Pretrained.load(tmp_path / "export", dtype="float32")
    ids = jnp.asarray([[3, 4, 5, 6]], jnp.int32)
    np.testing.assert_array_equal(np.asarray(reloaded.model.apply(reloaded.variables, ids)),
                                  np.asarray(published.model.apply(published.variables, ids)))


@attending("reference")
def test_a_quantized_runs_record_re_wraps_the_model_it_rebuilds(tmp_path):
    """The quantization knob is the trainer's, so `RunConfig.train` writes it
    under `trainer` in run.json and `dew.pipeline` reads it back there: the
    rebuilt model answers the quantized forward on the run's own weights,
    which the fp32 rebuild does not. Observed on CPU: 3e-02 on logits of
    order 1."""
    pytest.importorskip("qwix")
    from dew.config.lm import LMRunConfig
    from dew.objectives.lm import LMObjective
    from dew.quantization import Quantization

    batch, seq = 8, 8
    fields = {"vocab_size": 256, "emb_features": 16, "num_layers": 1, "num_heads": 2, "head_dim": 8,
                  "mlp_features": 32, "max_seq_len": 16}

    ids = np.random.RandomState(0).randint(1, 250, (batch, seq + 1)).astype(np.int32)
    config = LMRunConfig(
        model=ModelConfig(functools.partial(CausalTransformer, **{**fields,
                                               "dtype": "float32"})),
        trainer=TrainerConfig(checkpoint_dir=str(tmp_path), steps=1, eval_every=None,
                              checkpoint_every=1, compilation_cache_dir=None, quantization=Quantization()))
    state = config.train(LMObjective(config.model.build(), seq, ema_decay=0.9),
                         Loader(lambda partition: Replaying(lambda position: {"text": ids}), None, None,
                                batch), name="run")
    Checkpoints(str(tmp_path / "run")).wait()

    record = json.loads((tmp_path / "run" / "run.json").read_text())["fields"]
    assert record["trainer"]["quantization"]["dtype"] == "int8"
    task = dew.pipeline(str(tmp_path / "run"))

    ids = jnp.asarray([[3, 4, 5, 6]], jnp.int32)
    plain = config.model.build()
    quantized = task.model.apply(task.variables, ids)
    assert float(jnp.max(jnp.abs(quantized - plain.apply(task.variables, ids)))) > 0.0
    assert int(state.step) == 1


@attending("reference")
@pytest.mark.mesh
def test_a_scoring_server_answers_image_requests_as_each_draws_alone(tmp_path):
    """A text-to-image task served by a `ScoringServer` (`TextToImage.scoring`), as an `Engine` serves it
    beside other kinds: requests alike share a pass up to its six images, a request of another prompt
    count or other settings (its steps, its negative prompt) walks in a pass of its own, one prepared
    under a key and step count apart from its walk's among them, and each request's images are those
    its lone call draws under its keys and settings, on par with that call
    against the float64 pipeline over the same prepared noise and conditions (check 1)."""
    from arm_arithmetic import widened
    from reference_error import as_given, assert_as_exact

    from dew.inference import ImageRequest, ScoringServer

    make_run(tmp_path)
    pipe = TextToImage.from_run(str(tmp_path))
    requests = ({"prompts": ("a water lily", "a sunflower")}, {"prompts": ("a rose", "a tulip")},
                {"prompts": ("a water lily", "a sunflower")}, {"prompts": ("a daisy",)},
                {"prompts": ("an iris", "a lotus"), "steps": 4, "negative": "blurry", "prepare_steps": 2})
    # The third request is the first again, under the first's key; the last's noise is prepared under a
    # key of its own, apart from its walk's.
    again, apart = 2, 1000
    server = ScoringServer.from_task(*pipe.scoring(steps=3, guidance=2.0, images=6))
    wide = dataclasses.replace(pipe, model=pipe.model.clone(dtype=jnp.float64),
                               variables=widened(pipe.variables))

    def draw(seed):
        keys = np.arange(len(requests)) + len(requests) * seed
        keys[again] = keys[0]
        return (keys,)

    def preparing(request, key):
        """The key and steps the request's noise and conditions are prepared under."""
        if "prepare_steps" not in request:
            return key, request.get("steps", 3)
        return key + apart, request["prepare_steps"]

    def prepared(request, key):
        """The request's lone call's inputs and its settings."""
        prepare_key, prepare_steps = preparing(request, key)
        return (pipe.prepare(list(request["prompts"]), key=prepare_key, steps=prepare_steps,
                             unconditional=request.get("negative")),
                {"steps": request.get("steps", 3), "guidance": 2.0})

    @as_given
    def served(keys):
        futures, streamed = [], {index: [] for index in range(len(requests) - 1)}
        for index, (request, key) in enumerate(zip(requests, keys, strict=True)):
            prepare_key, prepare_steps = preparing(request, int(key))
            # Every request but the last streams its walk: each step's number and rows' clean predictions.
            on_step = None if index not in streamed else (
                lambda step, rows, held=streamed[index]: held.append((step, np.array(rows))))
            futures.append(server.submit(ImageRequest(**{**request, "prepare_steps": prepare_steps},
                                                      key=int(key), prepare_key=prepare_key,
                                                      on_step=on_step)))
        server.run()
        admitted = [future.admitted for future in futures]
        assert admitted[0] == admitted[1] == admitted[2] and len(set(admitted[2:])) == 3
        # A walk's solver steps between its grid's points; the closing denoise is no step. Each stream is
        # whole before its request is answered, and its own: the request repeated beside the first in its
        # pass streams the first's predictions, the second another's.
        walked = list(range(1, len(pipe.process.times(3))))
        for held, rows in zip(streamed.values(), (2, 2, 2, 1), strict=True):
            assert [step for step, _ in held] == walked and {latent.shape[0] for _, latent in held} == {rows}
        for (_, first), (_, second), (_, repeated) in zip(streamed[0], streamed[1], streamed[again],
                                                          strict=True):
            np.testing.assert_array_equal(repeated, first)
            assert not np.array_equal(second, first)
        return tuple(future.result().host().images for future in futures)

    @as_given
    def alone(keys):
        images = []
        for request, key in zip(requests, keys, strict=True):
            inputs, settings = prepared(request, int(key))
            images.append(pipe(inputs, **settings, key=int(key)).host().images)
        return tuple(images)

    @as_given
    def truth(keys):
        images = []
        for request, key in zip(requests, keys, strict=True):
            inputs, settings = prepared(request, int(key))

            def real(leaf, count=inputs.rows):
                """A prepared leaf's real rows, on the host: the mesh pads them to its devices."""
                return np.asarray(leaf) if leaf.shape[0] == 1 else np.asarray(leaf)[:count]

            held = widened(jax.tree.map(real, inputs))
            with jax.enable_x64(new_val=True):
                images.append(wide(held, **settings, key=int(key)).host().images)
        return tuple(images)

    label = "served images"
    # The count `seeds_for` sized, paired against the served arm.
    assert_as_exact(served, alone, draw, label, seeds=8, truth_fn=truth)


@attending("reference")
def test_pipeline_places_a_run_on_a_mesh_and_answers_the_same_images(tmp_path):
    """Placed under the trainer's layout, the weights shard over the mesh,
    prompts split over its batch axes, the result keeps that sharding, and
    `host()` reads back exactly what the single device draws."""
    from dew.nn.inputs import request_axes
    from dew.training import Layout, MeshSpec

    make_run(tmp_path)
    plain = TextToImage.from_run(str(tmp_path))
    placed = dew.pipeline(str(tmp_path), mesh=MeshSpec(fsdp=2), layout=Layout(min_shard=2 ** 6))
    specs = {leaf.sharding.spec for leaf in jax.tree.leaves(placed.variables)}
    assert any("fsdp" in str(spec) for spec in specs)
    result = placed(["a", "b", "c"], steps=3, key=7)
    placed_on = result.images.sharding
    assert placed_on.spec == jax.sharding.PartitionSpec(request_axes(placed_on.mesh))
    assert result.rows == 3
    np.testing.assert_allclose(result.host().images, plain(["a", "b", "c"], steps=3, key=7).host().images,
                               atol=2e-5, rtol=2e-5)


@attending("reference")
@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("spec", [{"tensor": 2}, {"sequence": 2}, {"fsdp": 2, "stage": 2}],
                         ids=["tensor", "sequence", "fsdp-stage"])
def test_a_run_draws_images_on_every_trainer_layout_as_one_device_does(tmp_path, spec):
    """A trained text-to-image run placed on each layout the trainer runs, a tensor axis, a sequence axis
    and a pipeline's stage axis with FSDP, draws the images it draws on one device, called and served
    (`TextToImage.scoring`), on par with one device against its float64 twin over the same prepared noise
    and conditions (check 1) (ledger 1817)."""
    from arm_arithmetic import widened
    from reference_error import as_given, assert_as_exact

    from dew.inference import ImageRequest, ScoringServer
    from dew.training import Layout, MeshSpec

    make_run(tmp_path)
    devices = jax.devices()[:4]
    layout = Layout(min_shard=1, tolerance=1.0)
    alone = dew.pipeline(str(tmp_path), mesh=MeshSpec().build(devices[:1]), layout=layout)
    placed = dew.pipeline(str(tmp_path), mesh=MeshSpec(**spec).build(devices), layout=layout)
    server = ScoringServer.from_task(*placed.scoring(steps=3, images=2))
    wide = dataclasses.replace(alone, model=alone.model.clone(dtype=jnp.float64),
                               variables=widened(alone.variables))
    prompts = ["a", "b"]

    def draw(seed):
        return (np.asarray([seed]),)

    def drawn(task):
        @as_given
        def images(keys):
            return task(prompts, steps=3, key=int(keys[0])).host().images

        return images

    @as_given
    def served(keys):
        answer = server.submit(ImageRequest(prompts, int(keys[0]), steps=3))
        server.run()
        return answer.result().host().images

    @as_given
    def truth(keys):
        held = widened(alone.prepare(prompts, key=int(keys[0]), steps=3))
        with jax.enable_x64(new_val=True):
            return wide(held, steps=3, key=int(keys[0])).host().images

    label = f"images on {spec}"
    assert_as_exact(drawn(placed), drawn(alone), draw, label, seeds=PLACED_IMAGES_SEEDS, truth_fn=truth)
    assert_as_exact(served, drawn(alone), draw, label, seeds=PLACED_IMAGES_SEEDS, truth_fn=truth)


@attending("reference")
def test_a_grid_prepares_the_process_and_times_and_final_denoise_ends_the_trajectory(tmp_path):
    """A source whose sampler pairs its own tables hands the task a `grid`:
    for a step count it answers the process and the explicit time grid the
    trajectory walks, and the prior the noise is drawn from. The process's
    own grid at the same points reproduces the plain task; a different grid
    changes the draw; the grid decides the length, so `steps + 1` points
    walk one more interval; `final_denoise=False` skips the closing clean
    prediction, and over a one-point grid hands the noise itself to the
    decode and clip that end every call."""
    objective, state = make_run(tmp_path)
    plain = TextToImage.from_objective(objective, state.variables)
    same = dataclasses.replace(plain, grid=lambda steps: (plain.process, plain.process.times(steps)))
    key = jax.random.key(3)
    reference = plain(["a"], steps=4, solver=Heun(), key=key).host().images
    np.testing.assert_array_equal(same(["a"], steps=4, solver=Heun(), key=key).host().images, reference)
    warped = dataclasses.replace(plain, grid=lambda steps: (plain.process, plain.process.times(steps) ** 2))
    assert not np.allclose(warped(["a"], steps=4, solver=Heun(), key=key).host().images, reference)
    open_ended = dataclasses.replace(plain, final_denoise=False)
    assert not np.allclose(open_ended(["a"], steps=4, solver=Heun(), key=key).host().images, reference)
    longer = dataclasses.replace(plain, grid=lambda steps: (plain.process, plain.process.times(steps + 1)))
    np.testing.assert_array_equal(longer(["a"], steps=3, solver=Heun(), key=key).host().images,
                                  plain(["a"], steps=4, solver=Heun(), key=key).host().images)
    start = dataclasses.replace(plain, grid=lambda steps: (plain.process, plain.process.times(steps)[:1]),
                                final_denoise=False)
    prepared = start.prepare(["a"], key=key, steps=4)
    np.testing.assert_array_equal(start(prepared, steps=4, solver=Heun(), key=key).images,
                                  np.clip(np.asarray(prepared.noise), -1.0, 1.0))
    with pytest.raises(ValueError):
        start(prepared, steps=3, key=3)


@attending("reference")
def test_explicit_average_requests_do_not_substitute_live_weights(tmp_path):
    objective, state = make_lm_run(tmp_path, ema_decay=None)
    with pytest.raises(ValueError):
        objective.pipeline(state, ema=True)
    with pytest.raises(ValueError):
        dew.pipeline(str(tmp_path), ema=True)
    restored = dew.pipeline(str(tmp_path))
    live = objective.pipeline(state, ema=False, processor=restored.processor)
    np.testing.assert_array_equal(restored("the ", key=7).host().tokens,
                                  live("the ", key=7).host().tokens)


def make_block_run(directory, fixture="diffusion-gemma-workflow", scale=0.0, tokenizer="byte",
                   pad_token_id=0):
    """A block-diffusion run directory: a committed DiffusionGemma fixture's
    weights under a checkpoint that records the objective, its `pad_token_id`
    and the tokenizer `tokenizer` names, each parameter moved by `scale` times
    a seeded normal draw (a stand-in for training, `model_support.moved`); returns the objective and
    the saved state. The default fixture reads images and is the published
    layout's own; `diffusion-gemma-sft` is Google's dense text-only model,
    which transformers' class cannot build, so its export is refused."""
    from pathlib import Path

    from model_support import moved

    from dew.data.text import tokenizer_for
    from dew.interop import Pretrained
    from dew.objectives.diffusion.block import BlockDiffusionObjective

    fixture = Path(__file__).resolve().parent / "fixtures/hf" / fixture
    bundle = Pretrained.load(str(fixture), dtype="float32", max_seq_len=32)
    objective = BlockDiffusionObjective(bundle.model, prompt_length=3, variables=bundle.variables,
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


def make_masked_run(directory):
    """A masked-diffusion run directory: the committed llada-tiny weights under
    a checkpoint that records the objective and its byte tokenizer."""
    from pathlib import Path

    from dew.diffusion.discrete import MDLM
    from dew.interop import Pretrained
    from dew.objectives.diffusion.masked import MaskedDiffusionObjective

    fixture = Path(__file__).resolve().parent / "fixtures/hf/llada-tiny"
    source = Pretrained.load(fixture, dtype="float32")
    objective = MaskedDiffusionObjective(source.model, MDLM(mask_id=120)(), 8,
                                         variables=source.variables, ema_decay=None,
                                         processor=RunProcessor(ByteTokenizer()))
    state = Trainer(objective, optax.sgd(0.05), key=jax.random.PRNGKey(19)).initial_state()
    checkpoints = Checkpoints(str(directory))
    checkpoints.save(0, state, None, artifact=objective.inference_record())
    checkpoints.wait()


@pytest.mark.parametrize("make,task_type,prompt,budget", [
    (make_lm_run, "TextGeneration", "the ", None),
    (make_block_run, "BlockGeneration", [[1, 5, 7]], 3),
    (make_masked_run, "MaskedGeneration", "ab", None)])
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


@attending("xla")
def test_a_saved_block_run_pads_rows_as_its_live_task_does(tmp_path):
    """The block objective's pad id is a control of its task that a loader
    cannot read off the model, so the run records it: a restored task pads a
    row that ended at an EOS with it, as the live task does."""
    objective, state = make_block_run(tmp_path, pad_token_id=3)
    live = objective.pipeline(state, ema=False)
    # The row's first drawn token as the EOS ends it at once, so the rest of
    # its response is padding.
    eos = (int(live([[1, 5, 7]], 3, key=5).host().tokens[0, 3]),)
    expected = dataclasses.replace(live, eos_token_ids=eos)([[1, 5, 7]], 3, key=5).host()
    restored = dataclasses.replace(dew.pipeline(str(tmp_path), ema=False), eos_token_ids=eos)
    actual = restored([[1, 5, 7]], 3, key=5).host()
    np.testing.assert_array_equal(expected.lengths, [1])
    np.testing.assert_array_equal(actual.tokens, expected.tokens)


@attending("reference")
def test_saved_sampling_policy_survives_a_disabled_preview_budget(tmp_path):
    from dew.sampling import Sampling

    (tmp_path / "run").mkdir()
    objective, state = make_lm_run(tmp_path / "run")
    policy = Sampling(temperature=0.37, top_k=3, eos_token_ids=255)
    checkpoints = Checkpoints(str(tmp_path / "unbudgeted"))
    checkpoints.save(int(state.step), state, None, artifact={
        **objective.inference_record(), "max_new_tokens": 0, "sampling": dataclasses.asdict(policy)})
    checkpoints.wait()
    task = dew.pipeline(str(tmp_path / "unbudgeted"))
    assert task.max_new_tokens is None
    with pytest.raises(ValueError):
        task([[1, 2]], key=4)
    expected = objective.policy(state.averaged, policy)([[1, 2]], 3, key=4).host()
    actual = task([[1, 2]], 3, key=4).host()
    np.testing.assert_array_equal(actual.tokens, expected.tokens)
    np.testing.assert_allclose(actual.behavior_log_probs, expected.behavior_log_probs, atol=1e-7, rtol=1e-7)


@attending("reference")
@pytest.mark.parametrize("compute,storage", [("bfloat16", None), (None, "bfloat16")])
def test_saved_decoder_compute_and_storage_overrides_generate_from_the_same_weights(
    tmp_path, compute, storage
):
    """A saved decoder loaded at another compute dtype or parameter storage places its weights as that load
    decodes from them, its one device copy (`placed`, `decoding_storage`: fp32 storage under bf16 compute
    read as bf16, row 14338), and generates what its saved weights at that compute generate."""
    import jax.numpy as jnp

    from dew.batch import FROZEN
    from dew.inference import TextGeneration
    from dew.interop.weights import decoding_storage

    objective, state = make_lm_run(tmp_path)
    baseline = dew.pipeline(str(tmp_path))
    assert isinstance(baseline, TextGeneration)
    first = next(iter(state.variables["params"]))

    def move_to_frozen(variables):
        trainable = dict(variables["params"])
        frozen = {**variables.get(FROZEN, {}), first: trainable.pop(first)}
        return {**variables, "params": trainable, FROZEN: frozen}

    assert state.ema is not None
    step = int(state.step) + 1
    frozen = dataclasses.replace(state, step=jnp.asarray(step, state.step.dtype),
                                 variables=move_to_frozen(state.variables), ema=move_to_frozen(state.ema))
    checkpoints = Checkpoints(str(tmp_path))
    checkpoints.save(step, frozen, None, artifact=objective.inference_record())
    checkpoints.wait()
    params = baseline.variables
    if storage is not None:
        params = {**params, "params": jax.tree.map(lambda leaf: leaf.astype(storage), params["params"])}
    target = jnp.float32 if compute is None else jnp.bfloat16
    expected = dataclasses.replace(baseline, model=baseline.model.clone(dtype=target), variables=params)
    actual = dew.pipeline(str(tmp_path), dtype=compute, param_dtype=storage)
    assert isinstance(actual, TextGeneration)
    held = decoding_storage(expected.model, params)
    for reference, restored in zip(jax.tree.leaves(held), jax.tree.leaves(actual.placed), strict=True):
        assert restored.dtype == reference.dtype
        np.testing.assert_array_equal(restored, reference)
    wanted = expected([[1, 2]], 2, key=7).host()
    result = actual([[1, 2]], 2, key=7).host()
    np.testing.assert_array_equal(result.tokens, wanted.tokens)
    np.testing.assert_array_equal(result.raw_log_probs, wanted.raw_log_probs)


@attending("reference")
def test_saved_bare_encoder_weights_follow_storage_without_changing_compute(tmp_path):
    import jax.numpy as jnp

    from dew.inputs import CharTable

    objective, state = make_run(tmp_path, encoder="char_table", checkpoint="char_table")
    restored = dew.pipeline(str(tmp_path), dtype="float32", param_dtype="bfloat16")
    assert isinstance(restored, TextToImage)
    encoder = restored.inputs.conditions["textcontext"].encoder
    assert isinstance(encoder, CharTable)
    from dew.interop.weights import checkpoint_dtype

    stored = merge(state.variables, state.ema)
    # Stored as the load stores them at bfloat16: every floating leaf but those the storage rule
    # keeps in float32, the `constants` a schedule or embedding holds among them.
    expected_vars = jax.tree_util.tree_map_with_path(
        lambda path, leaf: leaf.astype(checkpoint_dtype(
            leaf.dtype, "bfloat16", path=tuple(jax.tree_util.keystr((key,), simple=True) for key in path))),
        stored)
    table = restored.variables["encoders"]["textcontext"]["table"]
    assert table.dtype == jnp.bfloat16
    assert encoder.params["table"].dtype == table.dtype
    np.testing.assert_array_equal(encoder.params["table"], table)
    np.testing.assert_array_equal(table, expected_vars["encoders"]["textcontext"]["table"])
    tokens = encoder.tokenize(["ab"])
    hidden = encoder.encode(encoder.params, tokens).hidden
    assert hidden.dtype == jnp.float32
    np.testing.assert_array_equal(hidden, table[tokens["input_ids"]].astype(jnp.float32))
    original = objective.inputs.conditions["textcontext"]
    assert isinstance(original.encoder, CharTable)
    reference_encoder = dataclasses.replace(original.encoder, dtype=jnp.float32,
                                           params=expected_vars["encoders"]["textcontext"])
    expected = dataclasses.replace(TextToImage.from_objective(objective, expected_vars),
        inputs=dataclasses.replace(objective.inputs, conditions={
            "textcontext": dataclasses.replace(original, encoder=reference_encoder)}))
    np.testing.assert_array_equal(restored(["ab"], steps=2, key=9).host().images,
                                  expected(["ab"], steps=2, key=9).host().images)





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


@attending("reference")
def test_binding_new_encoder_weights_encodes_both_branches_with_them(tmp_path):
    """A restored task binds a new encoder tree: its conditional and unconditional features and
    samples match a fresh task over those weights, not the old ones."""
    config, _, _ = saved_clip_run(tmp_path)
    restored = TextToImage.from_run(str(tmp_path), ema=False)
    prompts = ["a bird", "a cat"]
    old_blank = restored.prepare(prompts, key=0, steps=8).unconditional
    encoders = jax.tree.map(lambda value: value + 0.03125, restored.variables["encoders"])
    changed = {**restored.variables, "encoders": encoders}
    rebound = restored.bind(changed)
    fresh_objective = config.build(variables=changed)
    fresh = TextToImage.from_objective(fresh_objective, changed)
    bound_inputs = rebound.prepare(prompts, key=0, steps=8)
    fresh_inputs = fresh.prepare(prompts, key=0, steps=8)
    new_blank, expected_blank = bound_inputs.unconditional, fresh_inputs.unconditional
    assert any(not np.array_equal(np.asarray(left), np.asarray(right))
               for left, right in zip(jax.tree.leaves(old_blank), jax.tree.leaves(new_blank), strict=True))
    for actual, expected in zip(jax.tree.leaves((bound_inputs.conditions, new_blank)),
                                jax.tree.leaves((fresh_inputs.conditions, expected_blank)), strict=True):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    np.testing.assert_array_equal(rebound(prompts, steps=8, key=0).host().images,
                                  fresh(prompts, steps=8, key=0).host().images)


def test_a_served_walks_initial_state_traces_under_a_compile_only_mesh():
    """A served walk's initial state (`TextToImage`'s `_initial`) traced under its devices' mesh, a
    compile-only GPU's whose devices run nothing here, makes its grid on this host (`programs.on_host`)."""
    from dew.diffusion import FlowMatchingScheduler, FlowMatchPredictionTransform, Process
    from dew.inference.images import _initial
    from dew.nn.kernels.generation import compile_only_gpus

    process = Process(FlowMatchingScheduler(shift=2), FlowMatchPredictionTransform())
    grid = tuple(float(time) for time in np.asarray(process.times(4)))
    sample = jax.ShapeDtypeStruct((1, 4, 4, 1), jnp.float32)
    key = jax.eval_shape(lambda: jax.random.key(0))
    with jax.set_mesh(jax.sharding.Mesh(np.array(compile_only_gpus("sm90", 1)), ("data",))):
        jax.jit(lambda x, key: _initial(Euler(), process, grid, x, key)).trace(sample, key)


def test_a_saved_decoder_naming_a_layer_kind_at_its_defaults_reads_as_its_class_record():
    """A saved run's decoder whose layer kind is a class record naming its class alone, every field at its
    default (as a record of one writes it), reads as that record with its fields empty, not refused for
    the fields it leaves out (`earlier_shapes`, row 11823: it raised KeyError 'fields')."""
    from dew.inference.tasks import earlier_shapes

    kind = {"class": "dew.nn.backbones.layer_plan:LayerKind"}
    record = {"model": {"class": "dew.nn.backbones.causal_transformer:CausalTransformer",
                        "fields": {"kinds": {"dense": kind}}}}
    assert earlier_shapes(record)["model"]["fields"]["kinds"] == {"dense": {**kind, "fields": {}}}


def _attention_routes(task, prompt) -> set[str]:
    """The kernels `task`'s attention routes a call of `prompt` through (`generation.routes`)."""
    from dew.nn.kernels import generation

    with generation.routes() as found:
        task(prompt, 2, key=7)
    return {route.kernel for route in found if route.choice == "attention"}


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unpinned"])
def test_a_run_pinning_its_attention_loads_as_tasks_routing_through_it(tmp_path, pinned):
    """A run trained and checkpointed under its attention pin (`Diagnostics.kernels`, which `RunConfig.traced`
    names, as `dew.kernels.use` does here) saves its steps pinned (`Objective.inference_record`): its task
    (`TextGeneration.from_run`), its decoder bundle's (`PretrainedDecoder.from_run`) and its export's
    reloaded (`PretrainedDecoder.load`) each route their attention through the pin, a caller's own choice
    standing over it; a run pinning none saves no pin and loads unpinned. Where the step dropped the pin, its
    loaded tasks fell to the selector's kernel (the API02 review)."""
    from dew import kernels
    from dew.interop import PretrainedDecoder

    run = tmp_path / "run"
    with kernels.use(attention="reference") if pinned else contextlib.nullcontext():
        make_lm_run(run, ema_decay=None)
    decoder = PretrainedDecoder.from_run(str(run))
    decoder.save(tmp_path / "export")
    tasks = {"from_run": TextGeneration.from_run(str(run)), "decoder": decoder.text_generation(),
             "release": PretrainedDecoder.load(tmp_path / "export").text_generation()}
    prompt = jnp.asarray([[1, 2, 3]], jnp.int32)
    for name, task in tasks.items():
        assert task.kernels == ((("attention", "reference"),) if pinned else ()), name
        if pinned:
            assert _attention_routes(task, prompt) == {"reference"}, name
        with kernels.use(attention="template"):
            assert _attention_routes(task, prompt) == {"template"}, name


def test_a_step_an_earlier_dew_saved_naming_its_attention_kernel_loads_pinned(tmp_path):
    """A step an earlier Dew saved whose model named its attention kernel (`attention_impl`, moved to the
    record's pin as it is read, `earlier_shapes`) loads as a task routing its attention through it, a caller's
    own choice standing over it (the API02 review)."""
    from dew import kernels
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective

    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=1, num_heads=2, mlp_features=16,
                              max_seq_len=16)
    objective = LMObjective(model, 4, ema_decay=None)
    state = Trainer(objective, optax.sgd(0.01), key=3).initial_state()
    record = objective.inference_record()
    record["model"]["fields"]["attention_impl"] = "reference"
    with Checkpoints(str(tmp_path), keep=1) as checkpoints:
        checkpoints.save(0, state, artifact=record)
        checkpoints.wait()
    task = TextGeneration.from_run(str(tmp_path), step=0)
    prompt = jnp.asarray([[1, 2, 3]], jnp.int32)
    assert task.kernels == (("attention", "reference"),)
    assert _attention_routes(task, prompt) == {"reference"}
    with kernels.use(attention="template"):
        assert _attention_routes(task, prompt) == {"template"}


def test_a_decision_releases_envelope_holds_its_runs_pin_and_states_none_unpinned():
    """A decision release's envelope (`decision_envelope`), the task record its loader builds its bundle's
    task under (`dew.interop.release.released`), holds the run's attention pin, read back as the release
    task's, and writes no key where the run pinned none (the API02 review: the envelope dropped it)."""
    from dew.decision.release import decision_envelope
    from dew.interop.release import ReleaseTask
    from dew.interop.release_record import Release

    pinned = decision_envelope(Release(), compute="float32", kernels=(("attention", "reference"),))
    assert pinned.task is not None and ReleaseTask.read(pinned.task).kernels == {"attention": "reference"}
    unpinned = decision_envelope(Release(), compute="float32")
    assert unpinned.task is not None and "kernels" not in unpinned.task


@pytest.mark.parametrize("wrapper", ["dew.nn.multimodal:MultimodalTransformer", "diffusion_gemma"])
def test_a_saved_wrapped_decoders_attention_pin_is_its_steps(wrapper):
    """A step an earlier Dew saved whose wrapper's decoder named its attention kernel (`attention_impl`,
    `MultimodalTransformer.language_model`, `DiffusionGemma.text`) reads as a declaration pinning it, the
    field dropped (`earlier_shapes`), as a decoder's own does (above; the API02 review)."""
    from dew.inference.tasks import SavedRun, earlier_shapes

    field = "text" if wrapper == "diffusion_gemma" else "language_model"
    record = earlier_shapes({"model": {"name": wrapper, "fields": {
        field: {"vocab_size": 16, "attention_impl": "reference"}}}})
    assert SavedRun("", record, 0).kernels == (("attention", "reference"),)
    assert "attention_impl" not in json.dumps(record["model"])


def test_a_run_naming_its_attention_kernel_by_any_selector_name_traces_under_it():
    """A run naming its attention kernel `inference` (the attention selector's, `attention_kernels.INFERENCE`:
    the template for a call no derivative is taken of, xla's attention for one differentiated) traces every
    attention layer under it, each call routed to that kernel, where the run's name was narrowed to a call's
    names and refused before any selection (the API02 review). What the kernel computes is its own tests'."""
    from tiny_models import build_model

    from dew import kernels
    from dew.nn.attention import chosen_attention
    from dew.nn.kernels import generation

    model = build_model("causal_transformer", dtype="float32")
    tokens = jnp.arange(8, dtype=jnp.int32)[None] % 16
    variables = model.init(jax.random.key(0), tokens)
    with kernels.use(attention="inference"), generation.routes() as found:
        assert chosen_attention() == "inference"
        jax.jit(model.apply).trace(variables, tokens)
    taken = {route.kernel for route in found if route.choice == "attention"}
    assert taken == {"inference"}, taken



def test_a_calls_sampling_keeps_the_tasks_criteria_and_strategy_where_it_names_none():
    """A call's `sampling=` runs over its task's policy by one rule (`Sampling.with_defaults_of`): what it
    leaves at its defaults, its EOS id, its stopping criteria and its strategy, it keeps of the task's;
    what it names is its own (Train 1208's review F1: a call's sampling dropped its task's criteria and its
    beam search, drawing past the one and sampling where the other searched)."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.sampling import Sampling
    from dew.sampling.decoding import MaxNewTokens
    from dew.sampling.strategies import Beam

    model = CausalTransformer(vocab_size=16, emb_features=8, num_layers=1, num_heads=2, mlp_features=16,
                              max_seq_len=8)
    bound = Sampling(eos_token_ids=(15,), stopping=(MaxNewTokens(3),), strategy=Beam(width=2))
    task = TextGeneration(model, jax.eval_shape(model.init, jax.random.key(0), jnp.ones((1, 2), jnp.int32)),
                          sampling=bound)
    kept = task.controls(Sampling(temperature=0.5))
    assert (kept.temperature, kept.eos_token_ids, kept.strategy) == (0.5, (15,), Beam(width=2))
    assert MaxNewTokens(3) in kept.stopping
    named = task.controls(Sampling(temperature=0.5, stopping=(MaxNewTokens(2),), strategy=Beam(width=3)))
    assert named.strategy == Beam(width=3)
    assert MaxNewTokens(2) in named.stopping and MaxNewTokens(3) not in named.stopping
