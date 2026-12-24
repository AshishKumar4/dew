"""Native diffusion against authentic saved checkpoint/config/tokenizer oracles.

References run Diffusers 0.34.0 / Transformers 4.49.0 in isolation. Tests here
run Dew-native models, preprocessing, Process and solvers on the current stack.
Each family's worker process releases its JAX executable caches after its comparisons.
"""
import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from interop_support import extract_fixture
from model_support import attending

from dew import registry
from tools.diffusers_scheduler_pipeline_reference import scheduler as grid_scheduler

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def saved_pipelines(tmp_path_factory):
    return extract_fixture(ROOT / "tests/fixtures/tiny_diffusers.tar.xz",
                           tmp_path_factory.mktemp("saved-diffusion"))


def run_checks(*checks: tuple[object, ...]) -> None:
    """Every check of `checks`, each a command line of the checker's, in one process, which starts and
    compiles what they share once: one off its source is reported by name and leaves the rest to run. Its
    verdicts are asserts (`reference_error`'s among them), which `PYTHONOPTIMIZE` would strip there."""
    words = [str(word) for index, check in enumerate(checks)
             for word in (*(("--then",) * bool(index)), *check)]
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/check_native_diffusion.py"), *words],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONOPTIMIZE": "",
            "JAX_PLATFORMS": "cpu",
            "USE_TF": "0",
            "PYTHONPATH": str(ROOT / "src"),
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr


PIPELINES = {"sd": (("sd", "--streamed"), ("sd", "--grids")),
             "xl": (("xl", "--streamed"), ("xl", "--case", "negative-policy")),
             "safety": (("safety", "--streamed"),),
             "sd-image": (("img2img",), ("inpaint",)),
             "xl-image": (("xl-img2img",), ("xl-inpaint",)),
             "refiner": (("refiner",),)}
"""Each family's checks, one process over its pipelines: each pipeline's walk, update, reload and export,
three of them loaded whole and streamed onto a mesh a leaf at a time (tests/test_pipeline_streaming.py);
every source scheduler's own grid walked by the SD pipeline; and SDXL's policy for a negative prompt left
out."""


@pytest.mark.parametrize("family", list(PIPELINES))
def test_a_saved_pipeline_walks_updates_and_round_trips_as_its_source(saved_pipelines, family):
    """Each saved pipeline's walk held to its source's, and its update, reload and export
    (tools/check_native_diffusion.py's `check_pipeline`), beside its family's own checks (`PIPELINES`)."""
    run_checks(*((saved_pipelines / name, *flags) for name, *flags in PIPELINES[family]))


EVALUATION_SEEDS = 8
"""The pipeline evaluation's declared draws (check 1), sized by `seeds_for` paired with the evaluation on
armada."""


def test_multilevel_unet_geometry_and_input_gradient(tmp_path):
    """SD 1's, SD 2's, SDXL inpainting's and the refiner's UNet geometries, each one's prediction and its
    inputs' gradients on par with Diffusers' own (`check_model`)."""
    extract_fixture(ROOT / "tests/fixtures/native_unet_geometry.tar.xz", tmp_path)
    run_checks(*((tmp_path / case, "--model") for case in ("sd1", "sd2", "sdxl-inpaint", "refiner")))


@attending("xla")
def test_a_diffusion_export_shards_each_component_at_the_bound_it_is_given(saved_pipelines, tmp_path):
    """Saved with a shard bound below its components' sizes, a pipeline writes each component's
    weights as shards and an index under the stem and shard names its library reads (the
    denoiser's and the VAE's `diffusion_pytorch_model`, the text encoder's `model`), which
    Diffusers' Hub download keeps, no single file beside them, and loads back to the same
    tensors."""
    import json

    import numpy as np

    from dew.interop import Pretrained
    from tools.diffusers_reference_helpers import restore_transformers_names

    restore_transformers_names()
    from diffusers.pipelines.pipeline_loading_utils import variant_compatible_siblings

    source = Pretrained.load(saved_pipelines / "sd", dtype="float32")
    destination = tmp_path / "export"
    # Saved over itself, the directory holds the latest export alone, under names no earlier index
    # held.
    earlier: set[str] = set()
    for save in range(3):
        source.save(destination, max_shard_size=20_000)
        files = [path.relative_to(destination).as_posix() for path in destination.rglob("*")
                 if path.is_file()]
        # What Diffusers downloads of the directory, published as it is.
        downloaded, _ = variant_compatible_siblings(files)
        for component, stem in (("unet", "diffusion_pytorch_model"), ("vae", "diffusion_pytorch_model"),
                                ("text_encoder", "model")):
            index = json.loads((destination / component / f"{stem}.safetensors.index.json").read_text())
            shards = {f"{component}/{name}" for name in index["weight_map"].values()}
            written = {file for file in files if file.startswith(f"{component}/{stem}-")}
            assert len(shards) > 1 and written == shards
            assert not (destination / component / f"{stem}.safetensors").exists()
            assert shards <= set(downloaded) if save == 0 else not shards & earlier
            earlier |= shards
        reloaded = Pretrained.load(destination, dtype="float32")
        for layout in reloaded.weight_layouts:
            np.testing.assert_array_equal(layout.export(reloaded.variables), layout.export(source.variables))


@attending("xla")
@pytest.mark.parametrize("scheduler", ["shipped", "lms"])
def test_an_objective_on_a_loaded_pipeline_samples_on_the_pipelines_own_grid(saved_pipelines, tmp_path,
                                                                              scheduler):
    """A loaded pipeline samples on its scheduler's own grid and ends as its solver does, without a
    closing denoise (`SourceTask.grid`), which its training process's times and finish do not give;
    an LMS scheduler's solver runs on that grid alone. An objective trained from the pipeline, built
    directly or by a run config, keeps both: its evaluation is the solver's walk over that grid from
    the same noise, whatever process trains, its task draws the pipeline's own task's images, and the
    grid a saved run records rebuilds a task that draws them too."""
    import dataclasses
    import shutil

    import jax
    import jax.numpy as jnp
    from diffusion_stubs import PROMPTS, batch_for
    from diffusion_support import images_of
    from reference_error import as_given, assert_as_exact, widened

    from dew.config import ObjectiveConfig
    from dew.config.diffusion import DiffusionRunConfig
    from dew.diffusion.schedules import DiscreteNoiseScheduler
    from dew.inference.images import ImageSettings
    from dew.interop.pretrained import load_diffusion_source
    from dew.objectives import Step
    from dew.objectives.diffusion import DiffusionObjective
    from dew.registry import from_record, to_record
    from dew.sampling import sample

    directory = tmp_path / "sd"
    shutil.copytree(saved_pipelines / "sd", directory)
    if scheduler == "lms":
        lms = dict(grid_scheduler("lms", saved_pipelines / "sd").config)
        (directory / "scheduler" / "scheduler_config.json").write_text(json.dumps(lms))
    source = load_diffusion_source(str(directory), dtype="float32")
    size = source.inputs.sample.shape[0]
    settings = {"guidance": None, "steps": 3, "ema_decay": None}
    objective = DiffusionObjective(source, **settings)
    other = DiscreteNoiseScheduler(np.linspace(1e-3, 0.2, 20), p2_loss_weight_gamma=0)
    retrained = DiffusionObjective(source, **settings,
                                   process=dataclasses.replace(source.process, schedule=other))
    model = DiffusionRunConfig().model
    configured = DiffusionRunConfig(
        pretrained=str(directory), preset=None,
        model=model.with_fields(dtype="float32"),
        data=images_of("tfds://oxford_flowers102", size), val_metrics=(),
        objective=ObjectiveConfig(
            functools.partial(
                registry.objectives["diffusion"], **{**settings, "unconditional_prob": 0.0}))).build()
    variables = source.variables
    batch = batch_for(objective, size)
    rows = batch["image"].shape[0]

    def stepped(seed):
        """A seed's step and the noise its evaluation draws from the step's key, which the walks start
        from too."""
        key = jax.random.fold_in(jax.random.PRNGKey(4), int(seed))
        x_T = source.grid(3)[0].noise(jax.random.split(key)[0], (rows, *objective.latent_shape))
        return Step(jnp.asarray(0), key, None), x_T

    def walked(source, objective, variables, step, x_T):
        """The pipeline's solver over its own grid from `x_T`, with no closing denoise, decoded."""
        process, times = source.grid(3)
        denoise = objective.denoiser(variables, objective.encoded_conditions(variables, batch), None, process)
        latents = sample(denoise, x_T, solver=source.solver, key=jax.random.split(step.key)[1],
                         times=np.asarray(times), final_denoise=False)
        return jnp.clip(source.autoencoder.decode(variables["autoencoder"], latents), -1.0, 1.0)

    def evaluation(seed):
        return objective.evaluate(variables, batch, stepped(seed)[0]).images

    def reference(seed):
        return walked(source, objective, variables, *stepped(seed))

    def truth(seed):
        # The seed's noise drawn once in float32, as the arms draw it, then widened: drawn under x64, the
        # process would draw other noise and walk another trajectory, and the gate runs every truth under
        # x64 (`reference_error.truth_of`), so the draw turns it off (row 2064). The whole pipeline in
        # float64, its denoiser, text encoder and decoder alike, over its weights widened.
        with jax.enable_x64(new_val=False):
            step, x_T = stepped(seed)
        assert x_T.dtype == jnp.float32, x_T.dtype
        with jax.enable_x64(new_val=True):
            wide = float64_source()
            return np.asarray(walked(wide, DiffusionObjective(wide, **settings), widened(variables), step,
                                     jnp.asarray(x_T, jnp.float64)))

    @functools.cache
    def float64_source():
        return load_diffusion_source(str(directory), dtype="float64", param_dtype="float64")

    # On par with the solver's own walk from the same noise over the seeds' step keys (check 1).
    assert_as_exact(as_given(evaluation), as_given(reference), lambda seed: (np.int32(seed),),
                    "an evaluation on the pipeline's grid", seeds=EVALUATION_SEEDS, truth_fn=as_given(truth))
    step = stepped(0)[0]
    evaluated = evaluation(0)
    for built in (retrained, configured):
        np.testing.assert_array_equal(built.evaluate(variables, batch, step).images, evaluated)

    own = source.text_to_image()(PROMPTS, steps=3, guidance=None, key=0).host().images
    task = objective.build_task(variables)
    np.testing.assert_array_equal(task(PROMPTS, steps=3, guidance=None, key=0).host().images, own)
    from dew.diffusion.schedules.source import SourceGrid

    recorded = from_record(ImageSettings, to_record(configured.task_settings(), ImageSettings))
    rebuilt = dataclasses.replace(task, grid=from_record(SourceGrid, recorded.grid))
    np.testing.assert_array_equal(rebuilt(PROMPTS, steps=3, guidance=None, key=0).host().images, own)
