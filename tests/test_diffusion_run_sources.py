"""What `DiffusionRunConfig` reaches beyond a scratch model on CLIP text: a
published pipeline to fine-tune, a published family trained from scratch on
its own text towers, and Flow-GRPO on a reward.

The pipelines are the committed tiny SD3, Flux and Qwen-Image sources, whose
forwards the family tests match against diffusers.
"""

import dataclasses
import functools
import json
import math
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from diffusion_stubs import PROMPTS, batch_for
from diffusion_support import images_of
from interop_support import extract_fixture, tiny_pipeline
from model_support import attending

from dew.config import ObjectiveConfig, TrainerConfig
from dew.config.diffusion import DiffusionRunConfig, FlowRolloutConfig
from dew.diffusion.presets import Flow
from dew.inference import TextToImage
from dew.inputs import TextCondition
from dew.nn.backbones.dit import SimpleDiT
from dew.nn.backbones.flux import FluxTransformer
from dew.nn.numerics import Dtypes, Numerics
from dew.objectives import Step
from dew.objectives.diffusion import Alignment, DiffusionObjective
from dew.objectives.diffusion.consistency import ConsistencyDistillationObjective
from dew.objectives.diffusion.end_to_end import AUTOENCODER, LATENT_STATS, TUNED_WEIGHTS, EndToEnd
from dew.objectives.rl.flow import OLD_LOG_PROBS_KEY, REWARDS_KEY, FlowGRPOObjective
from dew.registry import ModelConfig
from dew.sampling import Euler
from dew.training import Trainer, TrainerAdvanced

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def pipelines(tmp_path_factory):
    """Each family's pipeline at `<family>/pipeline`: the flow transformers, and the tiny SD UNet
    pipeline, whose DDIM grid ends short of a clean sample."""
    root = tmp_path_factory.mktemp("pipelines")
    for family in ("sd3", "flux", "qwen_image"):
        extract_fixture(FIXTURES / f"{family}_source.tar.xz", root / family)
    (root / "sd").mkdir()
    tiny_pipeline(root / "unet", "sd").rename(root / "sd" / "pipeline")
    return root


def precision() -> ModelConfig:
    """The default model record at float32 on the XLA kernel."""
    model = DiffusionRunConfig().model
    return model.with_fields(dtype="float32")


@attending("xla")
@pytest.mark.parametrize("tuned", [False, True], ids=["denoiser", "end_to_end"])
def test_a_resumed_pipeline_run_reads_none_of_the_pipelines_weights(tuned, pipelines, tmp_path, monkeypatch):
    """A run that fine-tunes a published pipeline and resumes from its own checkpoint reads the pipeline's
    weights' shapes alone, which its restore fills (docs/design/training.md, resume; row 6148): no tensor
    of the pipeline's files is read (`safetensors_io.read_file`, which every read of their bytes goes
    through), and it trains on from the step its checkpoint holds; a REPA-E run among them, which trains
    the pipeline's KL autoencoder end to end (row 15527: its resume handed the objective the
    autoencoder its task serves through, which has no posterior to train, and stopped), and a run started
    from it, which trains over that tuned autoencoder as it serves, frozen, and resumes over it."""
    from run_kinds import pictures, read

    from dew.data import images as image_steps, presets
    from dew.interop import safetensors_io, sources
    from dew.training import MeshSpec

    train, _ = pictures()
    tuning = {}
    if tuned:
        extract_fixture(FIXTURES / "rae.tar.xz", tmp_path / "representation")
        tuning = {"alignment": Alignment("proj_out", source=str(tmp_path / "representation" / "dinov2_plain"),
                                         resolution=56, width=8),
                  "end_to_end": EndToEnd(perceptual_weight=0., discriminator_weight=0.)}
    config = DiffusionRunConfig(
        pretrained=str(pipelines / "sd3" / "pipeline"), preset=None, model=precision(),
        data=read(train.pipe(presets.images, 16, batch=8, caption=image_steps.caption())), val_metrics=(),
        objective=ObjectiveConfig(functools.partial(DiffusionObjective, solver=Euler(),
                                                    guidance=None, steps=2, unconditional_prob=0.0,
                                                    ema_decay=None, **tuning)))

    def trained(steps: int, run: DiffusionRunConfig = config, name: str = "resumed"):
        # Named in its config, as the command line names it, so its build knows the run it resumes.
        trainer = TrainerConfig(name=name, checkpoint_dir=str(tmp_path / "runs"),
                                steps=steps, log_every=1, eval_every=None,
                                checkpoint_every=None, multi_host=False, mesh=MeshSpec())
        return dataclasses.replace(run, trainer=trainer).prepare().train(name)

    first = trained(1)
    assert int(first.step) == 1
    # A REPA-E run's child trains its denoiser alone over the run's tuned autoencoder, frozen.
    denoiser = ObjectiveConfig(functools.partial(DiffusionObjective, solver=Euler(), guidance=None, steps=2,
                                                 unconditional_prob=0.0, ema_decay=None))
    child = dataclasses.replace(config, pretrained=str(tmp_path / "runs" / "resumed"), objective=denoiser)
    if tuned:
        assert int(trained(1, child, "child").step) == 1
    read = []

    def refused(path, *args, **kwargs):
        read.append(str(path))
        raise AssertionError(f"a resumed run read {path}'s tensors")

    for module in (safetensors_io, sources):
        monkeypatch.setattr(module, "read_file", refused)
    resumed = trained(2)
    assert read == [] and int(resumed.step) == 2
    if tuned:
        assert int(trained(2, child, "child").step) == 2


def value(objective, params, batch) -> float:
    """The objective's loss on `batch` at a fixed key, one compiled program as a run's step compiles it:
    run op by op, a pipeline's loss compiled each of its thousand operations apart (row 3984). Two
    objectives that trace one program score alike, bit for bit."""
    step = Step(jnp.asarray(0), jax.random.PRNGKey(5), None)
    loss, _ = jax.jit(lambda tree: objective.loss(tree, batch, step))(params)
    return float(loss.total / loss.mass)


@attending("xla")
@pytest.mark.parametrize("family", ["sd3", "flux", "qwen_image"])
def test_a_run_fine_tunes_a_published_pipeline_and_rebinds_it_without_weights(
        family, pipelines, tmp_path):
    """The run trains the pipeline's own transformer under its own text
    conditioning, and a saved tree rebuilds over the directory's metadata
    alone: the rebuilt objective scores the trained weights exactly, from a
    copy of the pipeline with every weight file deleted. Rebound over the
    published pipeline, the tree exports through the layouts its source's
    headers give, which are the loaded source's own, and reloads leaf for
    leaf; the copy without weight files has none to export through, and its
    save writes nothing."""
    directory = pipelines / family / "pipeline"
    size = 16 if family != "qwen_image" else 32
    config = DiffusionRunConfig(pretrained=str(directory), preset=None, model=precision(),
                                data=images_of("tfds://oxford_flowers102", size),
                                    val_metrics=(),
                                objective=ObjectiveConfig(
                                    functools.partial(DiffusionObjective, solver=Euler(),
                                                      guidance=None, steps=2, unconditional_prob=0.0,
                                                      ema_decay=None)))
    objective = config.build()
    assert set(objective.inputs.conditions) == {"conditioning"}
    batch = batch_for(objective, size)
    trainer = Trainer(objective, optax.sgd(1e-2), key=jax.random.PRNGKey(3))
    initial = trainer.initial_state()
    before = value(objective, initial.variables, batch)
    state, _, _, _, accepted, _ = trainer.compile(initial, batch)(initial, batch)
    assert bool(accepted)
    trained = value(objective, state.variables, batch)
    assert trained < before

    metadata = tmp_path / "metadata"
    shutil.copytree(directory, metadata, ignore=shutil.ignore_patterns("*.safetensors"))
    rebuilt = dataclasses.replace(config, pretrained=str(metadata)).build(variables=state.variables)
    assert value(rebuilt, state.variables, batch) == trained

    # The saved tree rebound over the published pipeline writes its trained
    # weights back by the layouts the source's headers give, and the tensors
    # no leaf holds (Qwen-Image's vision tower) as the source stores them.
    from dew.interop.pretrained import load_diffusion_source
    from dew.interop.safetensors_io import read_weights

    def rebound(source: Path):
        return load_diffusion_source(str(source), dtype="float32", size=(size, size),
                                     variables=state.variables)

    with pytest.raises(ValueError):
        rebound(metadata).save(tmp_path / "refused")
    assert not (tmp_path / "refused").exists()
    published = load_diffusion_source(str(directory), dtype="float32",
                                      size=(size, size))
    pipeline = rebound(directory)
    assert sorted(pipeline.weight_layouts, key=lambda layout: layout.name) == sorted(
        published.weight_layouts, key=lambda layout: layout.name)
    pipeline.save(tmp_path / "export")
    again = load_diffusion_source(str(tmp_path / "export"), dtype="float32",
                                  size=(size, size))
    assert jax.tree.structure(again.variables) == jax.tree.structure(pipeline.variables)
    for ours, theirs in zip(jax.tree.leaves(again.variables), jax.tree.leaves(pipeline.variables),
                            strict=True):
        np.testing.assert_array_equal(np.asarray(ours), np.asarray(theirs))
    assert set(pipeline.retained_tensors) == set(published.retained_tensors)
    for name in published.retained_tensors:
        component, _, stored = name.partition("/")
        written, source = (read_weights(root / component)[stored]
                           for root in (tmp_path / "export", directory))
        assert written.dtype == source.dtype and written.tobytes() == source.tobytes(), name


_OFFLINE_REBIND = """
import json, sys
from dew.interop.pretrained import load_diffusion_source

published = load_diffusion_source(sys.argv[1], dtype="float32", size=(16, 16))
pipeline = load_diffusion_source("dew/flux-tiny", dtype="float32", size=(16, 16),
                                 variables=published.variables)
try:
    pipeline.save(sys.argv[2])
except ValueError as refused:
    print(json.dumps({"saved": False, "refused": str(refused)}))
else:
    print(json.dumps({"saved": True}))
"""


_HUB_PIPELINE = ("hf-internal-testing/tiny-flux-pipe", "a98bc4ec6a80c47c477ed22d7e81c79872d9c723")

_ONLINE_PUBLISHED = """
import sys
import jax, numpy as np
from flax import serialization
from dew.interop.pretrained import load_diffusion_source

published = load_diffusion_source(sys.argv[1], revision=sys.argv[2], dtype="float32", size=(16, 16))
open(sys.argv[3], "wb").write(serialization.msgpack_serialize(jax.tree.map(np.asarray, published.variables)))
"""

_REBOUND = """
import json, sys
from flax import serialization
from dew.interop.pretrained import load_diffusion_source

variables = serialization.msgpack_restore(open(sys.argv[3], "rb").read())
pipeline = load_diffusion_source(sys.argv[1], revision=sys.argv[2], dtype="float32", size=(16, 16),
                                 variables=variables)
pipeline.save(sys.argv[4])
print(json.dumps({"saved": True}))
"""


@attending("xla")
def test_a_pretrained_pipeline_trains_its_autoencoder_end_to_end(pipelines, tmp_path):
    """A recipe trains the loaded KL posterior and denoiser and publishes the tuned autoencoder,
    and the trained tree rebuilds over the pipeline's metadata alone, scoring as the run did."""
    extract_fixture(FIXTURES / "rae.tar.xz", tmp_path / "representation")
    alignment = Alignment("proj_out", source=str(tmp_path / "representation" / "dinov2_plain"),
                          resolution=56, width=8)
    config = DiffusionRunConfig(
        pretrained=str(pipelines / "sd3" / "pipeline"), preset=None, model=precision(), val_metrics=(),
        data=images_of("tfds://oxford_flowers102", 16),
        objective=ObjectiveConfig(functools.partial(DiffusionObjective, solver=Euler(),
                                                    guidance=None, steps=2, ema_decay=None,
                                                    alignment=alignment,
                                                    end_to_end=EndToEnd(
                                                        perceptual_weight=0., discriminator_weight=0.))))
    objective = config.build()
    batch = batch_for(objective, 16)
    trainer = Trainer(objective, optax.sgd(1e-3), key=jax.random.key(3))
    initial = trainer.initial_state()
    before = jax.tree.map(np.asarray, initial.variables)
    trained, _, _, _, accepted, _ = trainer.compile(initial, batch)(initial, batch)
    assert bool(accepted) and int(trained.updates) == 1
    for name in (AUTOENCODER, "proj_out"):
        assert any(not np.array_equal(start, end) for start, end in zip(
            jax.tree.leaves(before["params"][name]),
            jax.tree.leaves(trained.variables["params"][name]), strict=True))
    assert not np.array_equal(before[LATENT_STATS]["mean"], trained.variables[LATENT_STATS]["mean"])
    task = TextToImage.from_objective(objective, trained.variables)
    for actual, expected in zip(jax.tree.leaves(task.variables["autoencoder"][TUNED_WEIGHTS]),
                                 jax.tree.leaves(trained.variables["params"][AUTOENCODER]), strict=True):
        np.testing.assert_array_equal(actual, expected)

    metadata = tmp_path / "metadata"
    shutil.copytree(pipelines / "sd3" / "pipeline", metadata, ignore=shutil.ignore_patterns("*.safetensors"))
    rebuilt = dataclasses.replace(config, pretrained=str(metadata)).build(variables=trained.variables)
    assert value(rebuilt, trained.variables, batch) == value(objective, trained.variables, batch)


DRAWS = dict(np.load(FIXTURES / "flow" / "draws.npz"))


@pytest.mark.parametrize("family,preset", [
    ("sd3", Flow(shift=3.0)),
    ("flux", Flow(shift=1.0, density="uniform")),
], ids=["sd3", "flux"])
def test_a_flow_preset_reproduces_a_diffusers_scripts_default_draw_and_weighting(family, preset, pipelines):
    """tools/flow_draw_reference.py runs Diffusers 0.34.0's SD3 and Flux
    DreamBooth scripts' own draw-to-weighting statements, at their own
    defaults and over the published scheduler files, on this preset's
    draws (reflected, as the scripts' tables descend). The script's table
    index is a function of the draw, floor((1 - t) * 1000) in float32, and
    the preset's times give every index the script took; the scheduler's
    table at those indices is the script's noise level exactly, which the
    preset's continuous level reaches from below within one table step. The
    weights are equal, all one."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    schedule = preset().schedule
    # Drawn on the CPU the fixture's draws were made on: a GPU's normal draws and exponentials differ
    # from a CPU's in their last bits, and the script's table index is a function of the draw's bits.
    with jax.default_device(jax.devices("cpu")[0]):
        times = np.asarray(schedule.sample_t(jax.random.key(int(DRAWS["key"])),
                                             DRAWS[f"{family}/times"].size))
    np.testing.assert_array_equal(times, DRAWS[f"{family}/times"])
    indices = np.floor((np.float32(1) - times) * np.float32(1000)).astype(np.int64)
    np.testing.assert_array_equal(indices, DRAWS[f"{family}/indices"])
    config = json.loads((pipelines / family / "pipeline" / "scheduler" / "scheduler_config.json").read_text())
    table = FlowMatchEulerDiscreteScheduler.from_config(config).sigmas.numpy()
    np.testing.assert_array_equal(table[indices], DRAWS[f"{family}/sigmas"])

    wide = times.astype(np.float64)

    def shifted(t):
        return schedule.shift * t / (1 + (schedule.shift - 1) * t)

    above = DRAWS[f"{family}/sigmas"].astype(np.float64) - np.asarray(schedule.rates(times)[1], np.float64)
    step = shifted(np.minimum(wide + 1 / 1000, 1)) - shifted(wide)
    slack = 4 * np.finfo(np.float32).eps
    assert above.min() >= -slack and np.all(above <= step + slack), (above.min(), float((above - step).max()))
    np.testing.assert_array_equal(np.asarray(schedule.weight(times)), DRAWS[f"{family}/weighting"])


SHIFTS = dict(np.load(FIXTURES / "flow" / "resolution_shift.npz"))


def flux_shift(tokens: int, constants: str = "flux") -> float:
    """exp of Diffusers' Flux `calculate_shift` at `tokens` (tools/flux_shift_reference.py)."""
    return math.exp(SHIFTS[f"{constants}/mu"][list(SHIFTS["tokens"]).index(tokens)])


SHIFT_SEEDS = 16
"""Check 1's declared seeds for the shifted noise levels, sized by `seeds_for` (2026-10-21, on armada)."""


def shift_times(seed: int) -> tuple[np.ndarray]:
    """99 times in (0, 1), float32, as a schedule's grid holds them."""
    return (np.random.default_rng(seed).uniform(0.005, 0.995, size=99).astype(np.float32),)


@attending("xla")
def test_a_pretrained_run_stores_its_pipelines_weights_in_the_dtype_it_names(pipelines):
    """The run's parameter dtype (`trainer.precision.dtypes.params`) is the storage the pipeline's
    denoiser loads and trains in, its trainer holding the run's numerics as the run's does
    (`RunConfig.trained_numerics`): a trainer stating no parameter dtype trains a narrower load's float32
    masters (`dew.state.drawn_in`)."""
    objective = ObjectiveConfig(functools.partial(DiffusionObjective, guidance=None,
                                                  ema_decay=None))
    config = DiffusionRunConfig(pretrained=str(pipelines / "flux" / "pipeline"), preset=None,
                                model=precision(),
                                trainer=TrainerConfig(precision=Numerics(Dtypes(params="bfloat16"))),
                                data=images_of("tfds://oxford_flowers102", 16),
                                val_metrics=(),
                                objective=objective)
    built = config.build()
    advanced = TrainerAdvanced(numerics=config.trained_numerics(built))
    state = Trainer(built, optax.sgd(1e-2), key=jax.random.PRNGKey(3), advanced=advanced).initial_state()
    floating = [leaf for leaf in jax.tree.leaves(state.variables["params"])
                if jnp.issubdtype(leaf.dtype, jnp.floating)]
    assert floating and all(leaf.dtype == jnp.bfloat16 for leaf in floating)


@attending("xla")
def test_a_published_family_trains_from_scratch_on_its_pipelines_text_towers(pipelines):
    """Flux from scratch in pixel space, conditioned by the Flux pipeline's
    CLIP and T5 towers: the conditioner's record goes in under `conditioning`,
    where the published family reads it, and ten steps on one batch lower
    its loss (one step draws its own noise, which a single step's loss on
    the evaluation's draw need not follow)."""
    directory = pipelines / "flux" / "pipeline"
    config = DiffusionRunConfig(
        model=ModelConfig(functools.partial(FluxTransformer, in_channels=12,
                                            out_channels=12, num_layers=1, num_single_layers=1, heads=2,
                                            head_dim=12, joint_attention_dim=16, pooled_projection_dim=10,
                                            guidance_embeds=True, axes_dims_rope=[4, 4, 4], dtype="float32")),
        data=images_of("tfds://oxford_flowers102", 8), preset=Flow(), val_metrics=(),
        text=TextCondition(encoder="diffusion_text", checkpoint=str(directory)),
        objective=ObjectiveConfig(functools.partial(DiffusionObjective, solver=Euler(),
                                                    guidance=None, steps=2, ema_decay=None)))
    objective = config.build()
    assert set(objective.inputs.conditions) == {"conditioning"}
    batch = batch_for(objective, 8)
    trainer = Trainer(objective, optax.adam(1e-2), key=jax.random.PRNGKey(0))
    initial = trainer.initial_state()
    before = value(objective, initial.variables, batch)
    step, state = trainer.compile(initial, batch), initial
    for _ in range(10):
        state, _, _, _, accepted, _ = step(state, batch)
        assert bool(accepted)
    assert value(objective, state.variables, batch) < before


def grpo_run(beta: float = 0.0, directory: str = "./checkpoints") -> DiffusionRunConfig:
    return DiffusionRunConfig(
        model=ModelConfig(functools.partial(SimpleDiT, patch_size=2, emb_features=16,
                                            num_layers=1, num_heads=2, dtype="float32")),
        data=images_of("tfds://oxford_flowers102", 4), preset=Flow(), val_metrics=(),
        trainer=TrainerConfig(checkpoint_dir=directory),
        text=TextCondition(encoder="char_table", checkpoint="char_table"),
        objective=ObjectiveConfig(functools.partial(FlowGRPOObjective, clip_range=0.2,
                                                    beta=beta, solver=Euler(), guidance=None, steps=2)),
        rollout=FlowRolloutConfig(reward="psnr", groups=2, steps=3))


def grpo_step(objective, rollout, advanced=None, **trainer):
    """One rollout over a batch and the policy step on its transitions."""
    trainer = Trainer(objective, optax.sgd(1e-2), key=jax.random.PRNGKey(1),
                      advanced=dataclasses.replace(advanced or TrainerAdvanced(), rollout=rollout),
                      **trainer)
    initial = trainer.initial_state()
    prepared = rollout(initial, batch_for(objective, 4), jax.random.PRNGKey(2), objective=objective)
    started = [np.asarray(leaf) for leaf in jax.tree.leaves(initial.variables["params"])]
    state, _, _, _, accepted, _ = trainer.compile(initial, prepared)(initial, prepared)
    assert bool(accepted)
    return prepared, started, state


@attending("xla")
def test_flow_grpo_over_a_loaded_pipeline_samples_on_the_pipelines_grid(pipelines, tmp_path):
    """Flow-GRPO built over a published pipeline, its grid left out, evaluates on the pipeline's own
    grid as the denoising objective over it does, and its published task and the task a saved run
    restores draw what the pipeline's own task draws from the same noise. `grid=None` evaluates on
    the training process's times instead, as the denoising objective with that grid does, which
    the pipeline's grid does not draw. The SDE rollout walks the process's own times either way."""
    from dew.checkpoints import Checkpoints
    from dew.interop.pretrained import load_diffusion_source

    directory = pipelines / "sd3" / "pipeline"
    settings = {"solver": Euler(), "guidance": None, "steps": 2}
    rollout = FlowRolloutConfig(reward="psnr", groups=2, steps=3)
    source = load_diffusion_source(str(directory), dtype="float32", size=(16, 16))
    step = Step(jnp.asarray(0), jax.random.PRNGKey(5), None)

    def built(**grid):
        grpo = FlowGRPOObjective(source, source.process, source.inputs, autoencoder=source.autoencoder,
                                 variables=source.variables, **settings, **grid)
        plain = DiffusionObjective(source, solver=Euler(), guidance=None, steps=2, **grid)
        return grpo, plain

    def started(objective):
        return Trainer(objective, optax.sgd(1e-2), key=jax.random.PRNGKey(3)).initial_state()

    def evaluated(objective):
        state = started(objective)
        images = np.asarray(objective.evaluate(state.variables, batch_for(objective, 16), step).images)
        assert np.all(np.isfinite(images))
        return images

    def rolled(objective):
        state = started(objective)
        drawn = rollout.build(objective)(state, batch_for(objective, 16), jax.random.PRNGKey(2),
                                         objective=objective)
        fields = {name: np.asarray(drawn[name]) for name in (
            "latents", "next_latents", "timesteps", "next_timesteps", OLD_LOG_PROBS_KEY, REWARDS_KEY)}
        assert all(np.all(np.isfinite(field)) for field in fields.values())
        return fields

    (inherited, plain), (unset, plain_unset) = built(), built(grid=None)
    on_grid, on_times = evaluated(inherited), evaluated(unset)
    np.testing.assert_array_equal(on_grid, evaluated(plain))
    np.testing.assert_array_equal(on_times, evaluated(plain_unset))
    assert not np.array_equal(on_grid, on_times)
    # The rollout walks the process's own times, whatever grid evaluation samples on.
    on_grid_rollout, on_times_rollout = rolled(inherited), rolled(unset)
    for name, field in on_grid_rollout.items():
        np.testing.assert_array_equal(field, on_times_rollout[name], err_msg=name)
    times = np.asarray(source.process.times(rollout.steps))
    np.testing.assert_array_equal(on_grid_rollout["timesteps"][0], times[:-1])
    np.testing.assert_array_equal(on_grid_rollout["next_timesteps"][0], times[1:])

    prompts = list(PROMPTS[:2])
    pipeline = source.text_to_image()
    reference = np.asarray(pipeline(prompts, steps=2, guidance=None, solver=Euler(), key=7).images)
    published = np.asarray(inherited.build_task(started(inherited).variables)(prompts, key=7).images)
    assert np.all(np.isfinite(reference)) and np.all(np.isfinite(published))
    np.testing.assert_array_equal(published, reference)

    config = DiffusionRunConfig(pretrained=str(directory), preset=None, model=precision(),
                                data=images_of("tfds://oxford_flowers102", 16),
                                val_metrics=(),
                                trainer=TrainerConfig(checkpoint_dir=str(tmp_path)),
                                objective=ObjectiveConfig(
                                    functools.partial(FlowGRPOObjective, **settings)),
                                    rollout=rollout)
    saved = config.build()
    initial = started(saved)
    # The run's step-0 state is the pipeline's weights, leaf for leaf.
    for (path, held), weight in zip(jax.tree_util.tree_leaves_with_path(initial.variables),
                                    jax.tree.leaves(source.variables), strict=True):
        assert np.all(np.isfinite(np.asarray(held))), jax.tree_util.keystr(path)
        np.testing.assert_array_equal(np.asarray(held), np.asarray(weight),
                                      err_msg=jax.tree_util.keystr(path))
    checkpoints = Checkpoints(str(tmp_path / "run"))
    checkpoints.save(0, initial, None, {}, artifact=saved.inference_record())
    checkpoints.wait()
    config.save(str(tmp_path / "run"))
    # The restored task runs where its weights were restored, over every device: the pipeline's task
    # over those weights, run there too, draws what it does.
    restored = TextToImage.from_run(str(tmp_path / "run"))
    published_variables = saved.pipeline(initial).variables
    for got, want in zip(jax.tree.leaves(restored.variables), jax.tree.leaves(published_variables),
                         strict=True):
        assert np.all(np.isfinite(np.asarray(got)))
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    drawn = np.asarray(restored(prompts, key=7).host().images)
    assert np.all(np.isfinite(drawn))
    np.testing.assert_array_equal(
        drawn,
        pipeline.bind(restored.variables)(prompts, steps=2, guidance=None, solver=Euler(),
                                          key=7).host().images)


def a_256_pixel_diffusion_run_trains_saves_resumes_and_draws(tmp_path):
    """A diffusion run at a resolution users train at (row 295: the CPU suite's runs are 8 to 64 pixels): a
    DiT over 256 by 256 images, 256 tokens a 16-pixel patch, trains two steps and saves the second, resumes
    from it to its fourth, and the task its run saved (`TextToImage.from_run`) draws a 256 by 256 image of
    finite values; every step's loss finite. A cell of tests/test_gpu_training.py, a GPU's own: the CPU
    suite's pixels are the program's, not its size's."""
    from test_quantization import diffusion_run

    from dew.data import Memory
    from dew.training import LocalTracker

    images = np.random.RandomState(0).randint(0, 256, (16, 256, 256, 3), np.uint8)
    data = Memory([{"image": image} for image in images]).batch(8)

    def trained(steps: int):
        config = diffusion_run(tmp_path / "runs", 8, log_every=1)
        config = dataclasses.replace(
            config, data=images_of("tfds://oxford_flowers102", 256, batch=8),
            model=config.model.with_fields(patch_size=16, emb_features=64, num_layers=2, num_heads=4,
                                           dtype="bfloat16"),
            trainer=dataclasses.replace(config.trainer, name="large", steps=steps,
                                        checkpoint_every=2, checkpoint_final=True))
        return config.train(config.build(), data, name="large")

    assert int(trained(2).step) == 2
    assert int(trained(4).step) == 4
    run = tmp_path / "runs" / "large"
    losses = [values["train/loss"] for _, values in LocalTracker(run / "tracking").scalars()
              if "train/loss" in values]
    assert len(losses) >= 4 and np.all(np.isfinite(losses)), losses
    drawn = np.asarray(TextToImage.from_run(str(run))([""], key=0).host().images)
    assert drawn.shape[-3:] == (256, 256, 3) and np.all(np.isfinite(drawn))


class _Unreadable:
    """A weight whose storage went away: its spec as held, its values unreadable."""

    def __init__(self, held):
        self.shape, self.dtype = np.shape(held), np.asarray(held).dtype

    def __array__(self, dtype=None, copy=None):
        raise OSError("the weights' storage went away")


@attending("xla")
def test_a_distillation_from_a_flow_grpo_run_distills_its_policy_and_not_its_kl_reference(tmp_path):
    """A distillation whose teacher run trained under Flow-GRPO with a KL term, whose averaged weights
    are the frozen initial model, distills the trained policy the run publishes, as its task restores
    it (`SavedRun.variables`), not that reference."""
    from dew.checkpoints import Checkpoints
    from dew.objectives.base import TEACHER
    from dew.sampling import Consistency

    config = grpo_run(beta=0.1, directory=str(tmp_path))
    objective = config.build()
    assert config.rollout is not None
    checkpoints = Checkpoints(str(tmp_path / "run"))
    _, started, state = grpo_step(objective, config.rollout.build(objective), checkpoints=checkpoints)
    checkpoints.save(1, state, None, {}, artifact=objective.inference_record())
    checkpoints.wait()
    config.save(str(tmp_path / "run"))
    distillation = ObjectiveConfig(functools.partial(ConsistencyDistillationObjective, solver=Consistency(),
                                                     steps=3, ema_decay=None))
    student = dataclasses.replace(grpo_run(directory=str(tmp_path)), rollout=None,
                                  teacher_run=str(tmp_path / "run"), objective=distillation)
    distilled = jax.tree.leaves(student.build().init(jax.random.PRNGKey(0))[TEACHER]["params"])
    task = objective.pipeline(state)
    assert isinstance(task, TextToImage)
    published = jax.tree.leaves(task.variables["params"])
    for got, want in zip(distilled, published, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert any(not np.array_equal(np.asarray(got), before)
               for got, before in zip(distilled, started, strict=True))


@attending("xla")
def test_diffusion_nft_trains_from_the_run_config_on_a_registered_reward():
    """`rl` builds DiffusionNFT's objective and its rollout from the run's record as it builds Flow-GRPO's
    (above), the one rollout record building either: groups of the old policy's clean samples per prompt,
    scored by PSNR against the prompt's own image, and one policy step on them (row 6126); its run recorded
    with no guidance, which it takes none of, where recording one refused every run of it (row 9668)."""
    from dew.objectives.rl.nft import DiffusionNFTObjective, NFTRollout

    config = dataclasses.replace(
        grpo_run(), objective=ObjectiveConfig(functools.partial(DiffusionNFTObjective, kl=0.0,
                                                                solver=Euler(), steps=2)),
        rollout=FlowRolloutConfig(reward="psnr", groups=2, steps=3, train_steps=2))
    objective = config.build()
    assert isinstance(objective, DiffusionNFTObjective) and config.rollout is not None
    # The run's record, which `train` writes before its first step, holds what it sampled with, no
    # guidance its objective takes none of (row 9668).
    recorded = config.recorded(objective).objective
    assert recorded is not None and "guidance" not in recorded.defaults
    rollout = config.rollout.build(objective)
    assert isinstance(rollout, NFTRollout)
    prepared, started, state = grpo_step(objective, rollout)
    assert np.all(np.isfinite(prepared["rewards"]))
    assert any(not np.array_equal(after, before) for after, before in zip(
        jax.tree.leaves(state.variables["params"]), started, strict=True))
