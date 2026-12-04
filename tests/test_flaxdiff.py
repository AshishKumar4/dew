"""FlaxDiff 0.2 DiTs, their names and configs, onto Dew's models.

tools/flaxdiff_reference.py ran the original SimpleUDiT (3e3497e) and
hybrid DiT (94d2d21) on CPU at fp32. The fixtures contain random weights,
fixed inputs and original outputs, with a text mask for Dew's caller.
"""

import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from flax.traverse_util import unflatten_dict
from reference_error import as_given, assert_as_exact, declared_seeds, indexed_recording, recording

import_module("dew.nn.backbones")  # registers the fixture kind


FIXTURE = Path(__file__).parent / "fixtures" / "flaxdiff"

# The largest difference measured against FlaxDiff's output (of order 0.1)
# is 7.5e-9 on CPU and 1.5e-8 on an RTX 4080, at fp32. Each FlaxDiff choice
# the port makes moves the output by at least 5.6e-4 when it is dropped: the
# SiLU before ada_proj, the pooling over every position, and either other
# Fourier table.


def read_reference(directory):
    with np.load(directory / "reference.npz") as arrays:
        data = {name: arrays[name] for name in arrays.files}
    config = json.loads((directory / "config.json").read_text())
    weights = unflatten_dict({name.removeprefix("params/"): value for name, value in data.items()
                              if name.startswith("params/")}, sep="/")
    return config["model"], weights, data


@pytest.fixture(scope="module")
def reference():
    return read_reference(FIXTURE)


def flaxdiff_tasks(tmp_path: Path) -> tuple:
    """`TextToImage.from_flaxdiff` on the run tools/flaxdiff_pipeline_reference.py samples (its weights in
    reference.npz, the run config FlaxDiff logs): as the run sampled, its towers in bfloat16, and with the
    towers in float32, where their rounding (5.2e-3 rms from float64 in FlaxDiff's own run, against 2.3e-6
    without it) no longer hides a sampler difference."""
    from dataclasses import replace

    from dew.inference import TextToImage
    from dew.interop.flaxdiff import _towers
    from tools.flaxdiff_pipeline_reference import checkpoint, recorded, run_config, towers

    meta, weights, start = recorded()
    clip, vae = towers(tmp_path)
    checkpoint(tmp_path / "1", weights)
    task = TextToImage.from_flaxdiff(tmp_path / "1", run_config(meta["input_config"], clip, vae),
                                     jax_version=meta["jax_version"])
    (keyword,) = task.inputs.conditions
    condition, autoencoder = _towers(str(clip), "", str(vae), "float32")
    wide = replace(task, inputs=replace(task.inputs, conditions={keyword: condition}),
                   autoencoder=autoencoder,
                   variables={**task.variables, "encoders": {keyword: condition.encoder.params},
                              "autoencoder": autoencoder.params})
    return task, wide, start


def sampled_pair(tasks: tuple, key: int) -> dict[str, np.ndarray]:
    """Both tasks' images (`flaxdiff_tasks`) at `key`, clipped as FlaxDiff's preview clips them."""
    from tools.flaxdiff_pipeline_reference import PROMPTS

    task, wide, _ = tasks
    return {name: np.clip(np.asarray(chosen(list(PROMPTS), key=key).images), -1, 1)
            for name, chosen in (("as_run", task), ("fp32_towers", wide))}


def test_a_run_imported_by_from_flaxdiff_samples_what_flaxdiffs_preview_did(tmp_path):
    """tools/flaxdiff_pipeline_reference.py ran FlaxDiff's own preview
    sampling (3e3497e) of a tiny SimpleUDiT run over the tiny SD pipeline's
    CLIP and VAE: `EulerAncestralSampler` on `KarrasVENoiseScheduler` with
    `KarrasPredictionTransform`, guidance 3, 200 steps of its own grid, then
    the decode and the clip, on Dew's random draws, over check 1's seeds,
    each the key of Dew's own call. `TextToImage.from_flaxdiff` reads the
    same checkpoint and the run config FlaxDiff logs, and its images are as
    exact as FlaxDiff's float32 run against its float64 one, as the run
    sampled and with the towers in float32 on both sides (`flaxdiff_tasks`).
    A failure with a large ratio after a change to how Dew draws its noise
    needs the tool rerun."""
    from tools.flaxdiff_pipeline_reference import KEY, PROMPTS, draw

    seeds_file = Path(__file__).parent / "fixtures" / "flaxdiff_pipeline" / "seeds.npz"
    tasks = flaxdiff_tasks(tmp_path)
    np.testing.assert_allclose(tasks[0].prepare(list(PROMPTS), key=KEY).noise, tasks[2], rtol=1e-6)
    seeds = declared_seeds(seeds_file)["flaxdiff"]
    drawn, reference, truth = indexed_recording(recording(seeds_file), "flaxdiff", seeds, inputs_of=draw)
    assert_as_exact(as_given(lambda index, inputs: sampled_pair(tasks, int(inputs["key"]))), reference, drawn,
                    "FlaxDiff's preview", seeds=seeds, truth_fn=truth)


